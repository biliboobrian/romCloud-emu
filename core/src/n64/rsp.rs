//! RSP de la Nintendo 64 : processeur MIPS de 32 bits sans multiplication ni exception, qui exécute le
//! microcode du jeu (graphisme, son) depuis sa mémoire de code (IMEM, 4 Ko) sur sa mémoire de données
//! (DMEM, 4 Ko), avec une unité vectorielle (COP2 : 32 registres de 8 × 16 bits, accumulateurs de 48 bits,
//! drapeaux VCO, VCC, VCE, unité de division).
//!
//! État lu et écrit par le code recompilé, et interpréteur de référence qui ne sert qu'aux essais. Les
//! opérations vectorielles sont des fonctions partagées (`vu_op`, chargements et rangements).
use super::bus::{N64Bus, MI_SP, SP_BROKE, SP_HALT, SP_INTR_BREAK};

#[repr(C)]
#[derive(Clone)]
pub struct Rsp {
    pub r: [u32; 32],
    pub pc: u32,
    pub next_pc: u32,
    pub delay_slot: u8,
    /// Registres vectoriels : 8 éléments de 16 bits, l'élément 0 en tête (ordre de la mémoire).
    pub vr: [[u16; 8]; 32],
    /// Accumulateurs de 48 bits, en deux parties par élément (forme commode pour le SIMD) : bits 47-16
    /// (haut et milieu, signés) et bits 15-0 (bas, 0 à 65535).
    pub acc_hm: [i32; 8],
    pub acc_l: [i32; 8],
    /// Drapeaux : bit i = élément i. VCO : retenue (bas), différent (haut) ; VCC : comparaison (bas),
    /// découpe (haut) ; VCE.
    pub vco_c: u8,
    pub vco_ne: u8,
    pub vcc_lo: u8,
    pub vcc_hi: u8,
    pub vce: u8,
    pub div_in: i32,
    pub div_out: u16,
    pub div_dp: bool,
    /// Fonctions du runtime : 0-15 générales, 16-79 une par opération vectorielle.
    pub helpers: [usize; 80],
    /// Adresse de la DMEM (accès directs du code recompilé), mise à jour avant chaque bloc.
    pub dmem_ptr: usize,
    /// Table rapide des blocs du microcode courant (une adresse par mot d'IMEM, 0 : pas traduit) : un
    /// bloc y trouve son suivant et l'enchaîne sans repasser par la boucle.
    pub fast_ptr: usize,
}

impl Default for Rsp {
    fn default() -> Self {
        Rsp {
            r: [0; 32],
            pc: 0,
            next_pc: 4,
            delay_slot: 0,
            vr: [[0; 8]; 32],
            acc_hm: [0; 8],
            acc_l: [0; 8],
            vco_c: 0,
            vco_ne: 0,
            vcc_lo: 0,
            vcc_hi: 0,
            vce: 0,
            div_in: 0,
            div_out: 0,
            div_dp: false,
            helpers: [0; 80],
            dmem_ptr: 0,
            fast_ptr: 0,
        }
    }
}

pub mod offsets {
    use super::Rsp;
    use std::mem::offset_of;
    pub const R: i32 = offset_of!(Rsp, r) as i32;
    pub const PC: i32 = offset_of!(Rsp, pc) as i32;
    pub const NEXT_PC: i32 = offset_of!(Rsp, next_pc) as i32;
    pub const DELAY_SLOT: i32 = offset_of!(Rsp, delay_slot) as i32;
    pub const VR: i32 = offset_of!(Rsp, vr) as i32;
    pub const HELPERS: i32 = offset_of!(Rsp, helpers) as i32;
    pub const DMEM_PTR: i32 = offset_of!(Rsp, dmem_ptr) as i32;
    pub const FAST_PTR: i32 = offset_of!(Rsp, fast_ptr) as i32;
    pub const ACC_HM: i32 = offset_of!(Rsp, acc_hm) as i32;
    pub const ACC_L: i32 = offset_of!(Rsp, acc_l) as i32;
    pub const VCO_C: i32 = offset_of!(Rsp, vco_c) as i32;
    pub const VCO_NE: i32 = offset_of!(Rsp, vco_ne) as i32;
    pub const VCC_LO: i32 = offset_of!(Rsp, vcc_lo) as i32;
    pub const VCC_HI: i32 = offset_of!(Rsp, vcc_hi) as i32;
    pub const VCE: i32 = offset_of!(Rsp, vce) as i32;
    pub const DIV_IN: i32 = offset_of!(Rsp, div_in) as i32;
    pub const DIV_OUT: i32 = offset_of!(Rsp, div_out) as i32;
    pub const DIV_DP: i32 = offset_of!(Rsp, div_dp) as i32;
}

// --- Tables de l'unité de division (calculées) ---

struct DivTables {
    rcp: [u16; 512],
    rsq: [u16; 512],
}

fn div_tables() -> &'static DivTables {
    static T: std::sync::OnceLock<DivTables> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut rcp = [0u16; 512];
        let mut rsq = [0u16; 512];
        for i in 0..512u64 {
            // La première entrée (0x10000 en théorie) vaut 0xFFFF dans la table du RSP : tronquée à 0,
            // l'inverse d'une puissance de deux sortait divisé par deux (pentes de triangles fausses).
            rcp[i as usize] = ((((1u64 << 34) / (i + 512)) + 1) >> 8).min(0x1FFFF) as u16;
            // Indice : bit 8 = parité du décalage de normalisation, bits 7-0 = mantisse (bits 30-23).
            // Décalage pair : 1/√(2M) ; impair : 1/√M (M = 1 + mantisse/256).
            let a: u64 = if i < 256 { 512 + 2 * i } else { i };
            // Plus petit b ≥ 2^17 tel que a (b + 1)² ≥ 2^44 (recherche par dichotomie : la recherche pas à
            // pas faisait ~10^8 tours au démarrage).
            let ok = |b: u64| a * (b + 1) * (b + 1) >= (1u64 << 44);
            let (mut lo, mut hi) = (1u64 << 17, 1u64 << 20);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if ok(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            let b = lo;
            rsq[i as usize] = (b >> 1).min(0x1FFFF) as u16;
        }
        DivTables { rcp, rsq }
    })
}

/// Valeur absolue de l'unité de division : complément à un pour les négatifs ≤ −32768 (comme le RSP).
fn div_abs(input: i32) -> u32 {
    if input < 0 && input <= -32768 {
        !input as u32
    } else {
        input.unsigned_abs()
    }
}

fn rcp(input: i32) -> i32 {
    if input == 0 {
        return 0x7FFF_FFFF;
    }
    if input == -32768 {
        return 0xFFFF_0000u32 as i32;
    }
    let x = div_abs(input);
    if x == 0 {
        return 0x7FFF_FFFF;
    }
    let shift = x.leading_zeros();
    let idx = ((x << shift) >> 22) as usize & 0x1FF;
    let r = ((((0x10000 | div_tables().rcp[idx] as u64) << 14) >> (31 - shift)) as u32) as i32;
    if input < 0 {
        !r
    } else {
        r
    }
}

fn rsq(input: i32) -> i32 {
    if input == 0 {
        return 0x7FFF_FFFF;
    }
    if input == -32768 {
        return 0xFFFF_0000u32 as i32;
    }
    let x = div_abs(input);
    if x == 0 {
        return 0x7FFF_FFFF;
    }
    let shift = x.leading_zeros();
    let idx = (((x << shift) >> 23) as usize & 0xFF) | (((shift & 1) as usize) << 8);
    debug_assert!(idx < 512);
    let r = ((((0x10000 | div_tables().rsq[idx] as u64) << 14) >> ((31 - shift) >> 1)) as u32) as i32;
    if input < 0 {
        !r
    } else {
        r
    }
}

#[inline]
fn wrap48(v: i64) -> i64 {
    (v << 16) >> 16
}
#[inline]
fn clamp_s(acc: i64) -> u16 {
    (acc >> 16).clamp(-32768, 32767) as i16 as u16
}
#[inline]
fn clamp_u(acc: i64) -> u16 {
    let v = acc >> 16;
    if v < 0 {
        0
    } else if v > 0x7FFF {
        0xFFFF
    } else {
        v as u16
    }
}
#[inline]
fn clamp_lo(acc: i64) -> u16 {
    let v = acc >> 16;
    if v < -32768 {
        0
    } else if v > 32767 {
        0xFFFF
    } else {
        acc as u16
    }
}

/// Sélecteurs d'éléments précalculés : SEL[e][i].
const SEL: [[usize; 8]; 16] = {
    let mut t = [[0usize; 8]; 16];
    let mut e = 0;
    while e < 16 {
        let mut i = 0;
        while i < 8 {
            t[e][i] = match e {
                0 | 1 => i,
                2 | 3 => (i & !1) | (e & 1),
                4..=7 => (i & !3) | (e & 3),
                _ => e & 7,
            };
            i += 1;
        }
        e += 1;
    }
    t
};

/// Runtime du code recompilé : réciproque et inverse de la racine (VRCP, VRSQ), sans effet sur l'état.
pub extern "C" fn rcp_fn(_r: *mut Rsp, input: u32) -> u32 {
    rcp(input as i32) as u32
}
pub extern "C" fn rsq_fn(_r: *mut Rsp, input: u32) -> u32 {
    rsq(input as i32) as u32
}

/// Runtime du code recompilé : une fonction par opération vectorielle (registres et sélecteur déjà
/// décodés), spécialisée par le compilateur.
pub extern "C" fn vu_fn<const F: u32>(r: *mut Rsp, e: u32, vt: u32, vs: u32, vd: u32) -> u32 {
    #[cfg(feature = "vu_count")]
    super::VU_OPS[F as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY : état du RSP reçu du code recompilé.
    unsafe { (*r).vu_exec(F, e & 15, vt as usize & 31, vs as usize & 31, vd as usize & 31) };
    0
}

macro_rules! vu_table {
    ($($f:literal)*) => { [$(vu_fn::<$f> as *const () as usize),*] };
}

/// Table des 64 fonctions vectorielles (indice : champ de fonction de l'instruction).
pub fn vu_functions() -> [usize; 64] {
    vu_table!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
              32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
}

/// Élément de `vt` vu par l'élément `i` selon le sélecteur `e`.
#[inline]
pub fn sel(e: u32, i: usize) -> usize {
    match e {
        0 | 1 => i,
        2 | 3 => (i & !1) | (e as usize & 1),
        4..=7 => (i & !3) | (e as usize & 3),
        _ => e as usize & 7,
    }
}

impl Rsp {
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc & 0xFFC;
        self.next_pc = (pc + 4) & 0xFFC;
        self.delay_slot = 0;
    }

    fn byte(&self, v: usize, i: usize) -> u8 {
        let w = self.vr[v][(i & 15) >> 1];
        if i & 1 == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }
    fn set_byte(&mut self, v: usize, i: usize, b: u8) {
        let w = &mut self.vr[v][(i & 15) >> 1];
        *w = if i & 1 == 0 { (*w & 0x00FF) | ((b as u16) << 8) } else { (*w & 0xFF00) | b as u16 };
    }

    /// Un élément des multiplications-accumulations (VMULF … VMADH) : (accumulateur, résultat).
    #[inline(always)]
    fn mul_lane(f: u32, s: u16, t: u16, a: i64, vs: usize) -> (i64, u16) {
        let (si, ti) = (s as i16 as i64, t as i16 as i64);
        let (su, tu) = (s as i64, t as i64);
        match f {
            0 | 1 => {
                let acc = wrap48(si * ti * 2 + 0x8000);
                (acc, if f == 0 { clamp_s(acc) } else { clamp_u(acc) })
            }
            2 | 10 => {
                let v = if vs & 1 != 0 { ti << 16 } else { ti };
                let acc = if (f == 2 && a >= 0) || (f == 10 && a < 0) { wrap48(a + v) } else { a };
                (acc, clamp_s(acc))
            }
            3 => {
                let mut acc = wrap48((si * ti) << 16);
                if acc < 0 {
                    acc = wrap48(acc + 0x1F_0000);
                }
                (acc, (((acc >> 17).clamp(-32768, 32767)) as u16) & !0xF)
            }
            11 => {
                let mut acc = a;
                if acc >> 21 & 1 == 0 && acc & 0x20_0000 == 0 {
                    acc = if acc < 0 { wrap48(acc + 0x20_0000) } else { wrap48(acc - 0x20_0000) };
                }
                (acc, (((acc >> 17).clamp(-32768, 32767)) as u16) & !0xF)
            }
            4 => {
                let acc = (su * tu) >> 16;
                (acc, acc as u16)
            }
            5 => {
                let acc = wrap48(si * tu);
                (acc, (acc >> 16) as u16)
            }
            6 => {
                let acc = wrap48(su * ti);
                (acc, acc as u16)
            }
            7 => {
                let acc = wrap48((si * ti) << 16);
                (acc, clamp_s(acc))
            }
            8 | 9 => {
                let acc = wrap48(a + si * ti * 2);
                (acc, if f == 8 { clamp_s(acc) } else { clamp_u(acc) })
            }
            12 => {
                let acc = wrap48(a + ((su * tu) >> 16));
                (acc, clamp_lo(acc))
            }
            13 => {
                let acc = wrap48(a + si * tu);
                (acc, clamp_s(acc))
            }
            14 => {
                let acc = wrap48(a + su * ti);
                (acc, clamp_lo(acc))
            }
            _ => {
                let acc = wrap48(a + ((si * ti) << 16));
                (acc, clamp_s(acc))
            }
        }
    }

    /// Une opération de l'unité vectorielle (instruction COP2 complète). Partagée avec le recompilateur.
    pub fn vu_op(&mut self, op: u32) {
        self.vu_exec(op & 63, (op >> 21) & 15, ((op >> 16) & 31) as usize, ((op >> 11) & 31) as usize, ((op >> 6) & 31) as usize);
    }

    /// Opération vectorielle `f` décodée (sélecteur `e`, registres vt, vs, vd).
    #[inline(always)]
    pub fn vu_exec(&mut self, f: u32, e: u32, vt: usize, vs: usize, vd: usize) {
        let s = self.vr[vs];
        let tv = self.vr[vt];
        let sl = &SEL[e as usize];
        let t: [u16; 8] = std::array::from_fn(|i| tv[sl[i]]);
        let mut out = [0u16; 8];
        match f {
            0..=15 => {
                // L'opération choisie une fois : chaque branche est spécialisée par le compilateur.
                macro_rules! run {
                    ($f:expr) => {
                        for i in 0..8 {
                            let (acc, res) = Self::mul_lane($f, s[i], t[i], self.acc(i), vs);
                            self.set_acc(i, acc);
                            out[i] = res;
                        }
                    };
                }
                match f {
                    0 => run!(0),
                    1 => run!(1),
                    2 => run!(2),
                    3 => run!(3),
                    4 => run!(4),
                    5 => run!(5),
                    6 => run!(6),
                    7 => run!(7),
                    8 => run!(8),
                    9 => run!(9),
                    10 => run!(10),
                    11 => run!(11),
                    12 => run!(12),
                    13 => run!(13),
                    14 => run!(14),
                    _ => run!(15),
                }
            }
            16 | 17 => {
                for i in 0..8 {
                    let c = (self.vco_c >> i) & 1;
                    let r = if f == 16 { s[i] as i16 as i32 + t[i] as i16 as i32 + c as i32 } else { s[i] as i16 as i32 - t[i] as i16 as i32 - c as i32 };
                    self.set_acc_lo(i, r as u16);
                    out[i] = r.clamp(-32768, 32767) as i16 as u16;
                }
                self.vco_c = 0;
                self.vco_ne = 0;
            }
            19 => {
                for i in 0..8 {
                    let (si, ti) = (s[i] as i16, t[i] as i16);
                    let r = if si < 0 {
                        if ti == i16::MIN {
                            self.set_acc_lo(i, 0x8000);
                            out[i] = 0x7FFF;
                            continue;
                        }
                        (-ti) as u16
                    } else if si == 0 {
                        0
                    } else {
                        ti as u16
                    };
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
            }
            20 | 21 => {
                let (mut c, mut ne) = (0u8, 0u8);
                for i in 0..8 {
                    let (su, tu) = (s[i] as u32, t[i] as u32);
                    let r = if f == 20 { su + tu } else { su.wrapping_sub(tu) };
                    self.set_acc_lo(i, r as u16);
                    out[i] = r as u16;
                    if f == 20 {
                        c |= ((r > 0xFFFF) as u8) << i;
                    } else {
                        c |= ((su < tu) as u8) << i;
                        ne |= ((su != tu) as u8) << i;
                    }
                }
                self.vco_c = c;
                self.vco_ne = ne;
            }
            29 => {
                for (i, o) in out.iter_mut().enumerate() {
                    let a = self.acc(i);
                    *o = match e {
                        8 => (a >> 32) as u16,
                        9 => (a >> 16) as u16,
                        10 => a as u16,
                        _ => 0,
                    };
                }
            }
            32..=35 => {
                let mut lo = 0u8;
                for i in 0..8 {
                    let (si, ti) = (s[i] as i16, t[i] as i16);
                    let (c, ne) = ((self.vco_c >> i) & 1 != 0, (self.vco_ne >> i) & 1 != 0);
                    let flag = match f {
                        32 => si < ti || (si == ti && ne && c),
                        33 => si == ti && !ne,
                        34 => si != ti || ne,
                        _ => si > ti || (si == ti && !(ne && c)),
                    };
                    lo |= (flag as u8) << i;
                    let r = if flag { s[i] } else { t[i] };
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
                self.vcc_lo = lo;
                self.vcc_hi = 0;
                self.vco_c = 0;
                self.vco_ne = 0;
            }
            36 => {
                // VCL : découpe (partie basse), d'après les drapeaux laissés par VCH.
                let (mut lo, mut hi) = (self.vcc_lo, self.vcc_hi);
                for i in 0..8 {
                    let (su, tu) = (s[i] as u32, t[i] as u32);
                    let sign = (self.vco_c >> i) & 1 != 0;
                    let ne = (self.vco_ne >> i) & 1 != 0;
                    let vce = (self.vce >> i) & 1 != 0;
                    let mut le = (lo >> i) & 1 != 0;
                    let mut ge = (hi >> i) & 1 != 0;
                    let r = if sign {
                        if !ne {
                            let sum = su + tu;
                            let carry = sum > 0xFFFF;
                            let z = sum & 0xFFFF == 0;
                            le = if vce { z || !carry } else { z && !carry };
                        }
                        if le {
                            (tu as u16).wrapping_neg()
                        } else {
                            su as u16
                        }
                    } else {
                        if !ne {
                            ge = su >= tu;
                        }
                        if ge {
                            tu as u16
                        } else {
                            su as u16
                        }
                    };
                    lo = (lo & !(1 << i)) | ((le as u8) << i);
                    hi = (hi & !(1 << i)) | ((ge as u8) << i);
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
                self.vcc_lo = lo;
                self.vcc_hi = hi;
                self.vco_c = 0;
                self.vco_ne = 0;
                self.vce = 0;
            }
            37 | 38 => {
                // VCH (découpe, complément à deux) et VCR (complément à un).
                let (mut lo, mut hi, mut c, mut ne, mut ce) = (0u8, 0u8, 0u8, 0u8, 0u8);
                for i in 0..8 {
                    let (si, ti) = (s[i] as i16 as i32, t[i] as i16 as i32);
                    let sign = (si ^ ti) < 0;
                    let (le, ge, r) = if f == 37 {
                        if sign {
                            let sum = si + ti;
                            let vce = sum == -1;
                            let le = sum <= 0;
                            let ge = ti < 0;
                            ne |= ((!(sum == 0 || vce)) as u8) << i;
                            ce |= (vce as u8) << i;
                            (le, ge, if le { (-ti) as u16 } else { si as u16 })
                        } else {
                            let diff = si - ti;
                            let le = ti < 0;
                            let ge = diff >= 0;
                            ne |= ((diff != 0) as u8) << i;
                            (le, ge, if ge { ti as u16 } else { si as u16 })
                        }
                    } else if sign {
                        let le = si + ti + 1 <= 0;
                        let ge = ti < 0;
                        (le, ge, if le { !(ti as u16) } else { si as u16 })
                    } else {
                        let le = ti < 0;
                        let ge = si - ti >= 0;
                        (le, ge, if ge { ti as u16 } else { si as u16 })
                    };
                    if f == 37 {
                        c |= (sign as u8) << i;
                    }
                    lo |= (le as u8) << i;
                    hi |= (ge as u8) << i;
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
                self.vcc_lo = lo;
                self.vcc_hi = hi;
                self.vco_c = c;
                self.vco_ne = ne;
                self.vce = ce;
            }
            39 => {
                for i in 0..8 {
                    let r = if (self.vcc_lo >> i) & 1 != 0 { s[i] } else { t[i] };
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
                self.vco_c = 0;
                self.vco_ne = 0;
            }
            40..=45 => {
                for i in 0..8 {
                    let r = match f {
                        40 => s[i] & t[i],
                        41 => !(s[i] & t[i]),
                        42 => s[i] | t[i],
                        43 => !(s[i] | t[i]),
                        44 => s[i] ^ t[i],
                        _ => !(s[i] ^ t[i]),
                    };
                    self.set_acc_lo(i, r);
                    out[i] = r;
                }
            }
            48..=54 => {
                // Division (VRCP, VRSQ et leurs moitiés) et VMOV : un seul élément de vd écrit.
                let de = vs & 7;
                let x = tv[e as usize & 7];
                for i in 0..8 {
                    self.set_acc_lo(i, t[i]);
                }
                let mut d = self.vr[vd];
                match f {
                    51 => d[de] = t[de],
                    50 | 54 => {
                        self.div_in = (x as i32) << 16;
                        self.div_dp = true;
                        d[de] = self.div_out;
                    }
                    _ => {
                        let input = if (f == 49 || f == 53) && self.div_dp { self.div_in | x as i32 } else { x as i16 as i32 };
                        self.div_dp = false;
                        let r = if f == 48 || f == 49 { rcp(input) } else { rsq(input) };
                        self.div_out = (r >> 16) as u16;
                        d[de] = r as u16;
                    }
                }
                self.vr[vd] = d;
                return;
            }
            _ => return,
        }
        self.vr[vd] = out;
    }

    /// Instruction du COP2 : opération vectorielle, ou transfert avec un registre scalaire (MFC2, CFC2,
    /// MTC2, CTC2). Partagée avec le recompilateur.
    pub fn cop2(&mut self, op: u32) {
        if op & (1 << 25) != 0 {
            self.vu_op(op);
            return;
        }
        let rs = (op >> 21) & 31;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let e = ((op >> 7) & 15) as usize;
        let t = self.r[rt];
        match rs {
            0 => {
                let v = ((self.byte(rd, e) as u16) << 8) | self.byte(rd, e + 1) as u16;
                if rt != 0 {
                    self.r[rt] = v as i16 as i32 as u32;
                }
            }
            2 => {
                let v = match rd & 3 {
                    0 => ((self.vco_ne as u16) << 8) | self.vco_c as u16,
                    1 => ((self.vcc_hi as u16) << 8) | self.vcc_lo as u16,
                    _ => self.vce as u16,
                };
                if rt != 0 {
                    self.r[rt] = v as i16 as i32 as u32;
                }
            }
            4 => {
                self.set_byte(rd, e, (t >> 8) as u8);
                if e + 1 < 16 {
                    self.set_byte(rd, e + 1, t as u8);
                }
            }
            6 => match rd & 3 {
                0 => {
                    self.vco_c = t as u8;
                    self.vco_ne = (t >> 8) as u8;
                }
                1 => {
                    self.vcc_lo = t as u8;
                    self.vcc_hi = (t >> 8) as u8;
                }
                _ => self.vce = t as u8,
            },
            _ => {}
        }
    }

    /// Accumulateur de l'élément `i` (48 bits signés).
    #[inline]
    pub fn acc(&self, i: usize) -> i64 {
        ((self.acc_hm[i] as i64) << 16) | self.acc_l[i] as i64
    }

    #[inline]
    fn set_acc(&mut self, i: usize, v: i64) {
        self.acc_hm[i] = (v >> 16) as i32;
        self.acc_l[i] = (v & 0xFFFF) as i32;
    }

    #[inline]
    fn set_acc_lo(&mut self, i: usize, v: u16) {
        self.acc_l[i] = v as i32;
    }

    /// Chargement vectoriel (LWC2) depuis la DMEM. Partagé avec le recompilateur.
    pub fn vload(&mut self, dmem: &[u8], op: u32, base_val: u32) {
        let vt = ((op >> 16) & 31) as usize;
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as usize;
        let off = ((op & 0x7F) as i32) << 25 >> 25;
        let scale = match kind {
            0 => 1,
            1 => 2,
            2 => 4,
            3 | 6 | 7 => 8,
            _ => 16,
        };
        let addr = base_val.wrapping_add((off * scale) as u32) as usize;
        let m = |a: usize| dmem[a & 0xFFF];
        match kind {
            0..=3 => {
                for i in 0..scale as usize {
                    if e + i < 16 {
                        self.set_byte(vt, e + i, m(addr + i));
                    }
                }
            }
            4 => {
                let end = (addr & !15) + 16;
                for i in 0..end - addr {
                    if e + i < 16 {
                        self.set_byte(vt, e + i, m(addr + i));
                    }
                }
            }
            5 => {
                let start = addr & !15;
                let n = addr & 15;
                let first = 16 - n + e;
                for i in 0..n {
                    if first + i < 16 {
                        self.set_byte(vt, first + i, m(start + i));
                    }
                }
            }
            6 | 7 => {
                let aligned = addr & !7;
                let o = addr & 7;
                let sh = if kind == 6 { 8 } else { 7 };
                for i in 0..8 {
                    let b = m(aligned + ((o + 16 - e + i) & 15));
                    self.vr[vt][i] = (b as u16) << sh;
                }
            }
            8 => {
                let aligned = addr & !7;
                let o = addr & 7;
                for i in 0..8 {
                    let b = m(aligned + ((o + 16 - e + i * 2) & 15));
                    self.vr[vt][i] = (b as u16) << 7;
                }
            }
            9 => {
                // LFV : quatre octets sur deux demi-vecteurs, seuls les éléments e/2 … e/2+3 écrits.
                let aligned = addr & !7;
                let o = addr & 7;
                let mut tmp = [0u16; 8];
                for i in 0..4 {
                    tmp[i] = (m(aligned + ((o + 16 - e + i * 4) & 15)) as u16) << 7;
                    tmp[i + 4] = (m(aligned + ((o + 16 - e + i * 4 + 8) & 15)) as u16) << 7;
                }
                for lane in (e >> 1)..((e >> 1) + 4).min(8) {
                    self.vr[vt][lane] = tmp[lane];
                }
            }
            11 => {
                let aligned = addr & !15;
                let o = addr & 8;
                for i in 0..8 {
                    let reg = (vt & 0x18) | ((i + (e >> 1)) & 7);
                    let a = aligned + ((o + i * 2 + e) & 15);
                    let w = ((m(a) as u16) << 8) | m(a + 1) as u16;
                    self.vr[reg][i] = w;
                }
            }
            _ => {}
        }
    }

    /// Rangement vectoriel (SWC2) dans la DMEM. Partagé avec le recompilateur.
    pub fn vstore(&self, dmem: &mut [u8], op: u32, base_val: u32) {
        let vt = ((op >> 16) & 31) as usize;
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as usize;
        let off = ((op & 0x7F) as i32) << 25 >> 25;
        let scale = match kind {
            0 => 1,
            1 => 2,
            2 => 4,
            3 | 6 | 7 => 8,
            _ => 16,
        };
        let addr = base_val.wrapping_add((off * scale) as u32) as usize;
        let mut w = |a: usize, b: u8| dmem[a & 0xFFF] = b;
        match kind {
            0..=3 => {
                for i in 0..scale as usize {
                    w(addr + i, self.byte(vt, e + i));
                }
            }
            4 => {
                let end = (addr & !15) + 16;
                for i in 0..end - addr {
                    w(addr + i, self.byte(vt, e + i));
                }
            }
            5 => {
                let start = addr & !15;
                let n = addr & 15;
                for i in 0..n {
                    w(start + i, self.byte(vt, 16 - n + e + i));
                }
            }
            6 | 7 => {
                for i in 0..8 {
                    let idx = (e + i) & 15;
                    let v = self.vr[vt][idx & 7];
                    let b = if (idx < 8) == (kind == 6) { (v >> 8) as u8 } else { (v >> 7) as u8 };
                    w(addr + i, b);
                }
            }
            8 => {
                let aligned = addr & !7;
                let o = addr & 7;
                for i in 0..8 {
                    let v = self.vr[vt][((e >> 1) + i) & 7];
                    w(aligned + ((o + i * 2) & 15), (v >> 7) as u8);
                }
            }
            9 => {
                // SFV : ordre des éléments propre à chaque sélecteur ; zéros pour les autres.
                let aligned = addr & !7;
                let o = addr & 7;
                let order: Option<[usize; 4]> = match e {
                    0 | 15 => Some([0, 1, 2, 3]),
                    1 => Some([6, 7, 4, 5]),
                    4 => Some([1, 2, 3, 0]),
                    5 => Some([7, 4, 5, 6]),
                    8 => Some([4, 5, 6, 7]),
                    11 => Some([3, 0, 1, 2]),
                    12 => Some([5, 6, 7, 4]),
                    _ => None,
                };
                for i in 0..4 {
                    let b = order.map(|ord| (self.vr[vt][ord[i]] >> 7) as u8).unwrap_or(0);
                    w(aligned + ((o + i * 4) & 15), b);
                }
            }
            10 => {
                let aligned = addr & !7;
                let o = addr & 7;
                for i in 0..16 {
                    w(aligned + ((o + i) & 15), self.byte(vt, e + i));
                }
            }
            11 => {
                let aligned = addr & !7;
                let o = addr & 7;
                for i in 0..8 {
                    let reg = (vt & 0x18) | ((i + (e >> 1)) & 7);
                    let v = self.vr[reg][i];
                    let a = aligned + ((o + i * 2) & 15);
                    w(a, (v >> 8) as u8);
                    w(a + 1, v as u8);
                }
            }
            _ => {}
        }
    }

    /// Registres du COP0 du RSP : 0-7 ceux du RSP, 8-15 ceux du RDP.
    pub fn cop0_read(bus: &mut N64Bus, r: usize) -> u32 {
        let a = if r < 8 { 0x0404_0000 + (r as u32) * 4 } else { 0x0410_0000 + (r as u32 - 8) * 4 };
        super::vr4300::Bus::read32(bus, a)
    }
    pub fn cop0_write(bus: &mut N64Bus, r: usize, v: u32) {
        let a = if r < 8 { 0x0404_0000 + (r as u32) * 4 } else { 0x0410_0000 + (r as u32 - 8) * 4 };
        super::vr4300::Bus::write32(bus, a, v);
    }

    fn rd32(dmem: &[u8], a: u32) -> u32 {
        let a = a as usize;
        u32::from_be_bytes([dmem[a & 0xFFF], dmem[(a + 1) & 0xFFF], dmem[(a + 2) & 0xFFF], dmem[(a + 3) & 0xFFF]])
    }

    /// Interpréteur de référence : une instruction ; faux si le RSP s'est arrêté (BREAK ou HALT).
    pub fn step(&mut self, bus: &mut N64Bus) -> bool {
        let pc = self.pc;
        let op = Self::rd32(&bus.imem, pc);
        let mut target: Option<u32> = None;
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as i16 as i32 as u32;
        let (s, t) = (self.r[rs], self.r[rt]);
        let bt = pc.wrapping_add(4).wrapping_add(simm << 2) & 0xFFC;
        let link = (pc + 8) & 0xFFC;
        let wr = |r: &mut [u32; 32], i: usize, v: u32| {
            if i != 0 {
                r[i] = v;
            }
        };
        let mut halt = false;
        match op >> 26 {
            0 => match op & 63 {
                0 => wr(&mut self.r, rd, t << sa),
                2 => wr(&mut self.r, rd, t >> sa),
                3 => wr(&mut self.r, rd, ((t as i32) >> sa) as u32),
                4 => wr(&mut self.r, rd, t << (s & 31)),
                6 => wr(&mut self.r, rd, t >> (s & 31)),
                7 => wr(&mut self.r, rd, ((t as i32) >> (s & 31)) as u32),
                8 => target = Some(s & 0xFFC),
                9 => {
                    target = Some(s & 0xFFC);
                    wr(&mut self.r, rd, link);
                }
                13 => {
                    bus.sp_status |= SP_HALT | SP_BROKE;
                    if bus.sp_status & SP_INTR_BREAK != 0 {
                        bus.raise(MI_SP);
                    }
                    halt = true;
                }
                32 | 33 => wr(&mut self.r, rd, s.wrapping_add(t)),
                34 | 35 => wr(&mut self.r, rd, s.wrapping_sub(t)),
                36 => wr(&mut self.r, rd, s & t),
                37 => wr(&mut self.r, rd, s | t),
                38 => wr(&mut self.r, rd, s ^ t),
                39 => wr(&mut self.r, rd, !(s | t)),
                42 => wr(&mut self.r, rd, ((s as i32) < (t as i32)) as u32),
                43 => wr(&mut self.r, rd, (s < t) as u32),
                _ => {}
            },
            1 => {
                let cond = if rt & 1 == 0 { (s as i32) < 0 } else { (s as i32) >= 0 };
                if rt & 16 != 0 {
                    wr(&mut self.r, 31, link);
                }
                target = Some(if cond { bt } else { link });
            }
            2 | 3 => {
                if op >> 26 == 3 {
                    wr(&mut self.r, 31, link);
                }
                target = Some((op << 2) & 0xFFC);
            }
            4 => target = Some(if s == t { bt } else { link }),
            5 => target = Some(if s != t { bt } else { link }),
            6 => target = Some(if (s as i32) <= 0 { bt } else { link }),
            7 => target = Some(if (s as i32) > 0 { bt } else { link }),
            8 | 9 => wr(&mut self.r, rt, s.wrapping_add(simm)),
            10 => wr(&mut self.r, rt, ((s as i32) < (simm as i32)) as u32),
            11 => wr(&mut self.r, rt, (s < simm) as u32),
            12 => wr(&mut self.r, rt, s & imm),
            13 => wr(&mut self.r, rt, s | imm),
            14 => wr(&mut self.r, rt, s ^ imm),
            15 => wr(&mut self.r, rt, imm << 16),
            16 => match rs {
                0 => {
                    let v = Self::cop0_read(bus, rd & 15);
                    wr(&mut self.r, rt, v);
                }
                4 => {
                    Self::cop0_write(bus, rd & 15, t);
                    if bus.sp_status & SP_HALT != 0 {
                        halt = true;
                    }
                }
                _ => {}
            },
            18 => self.cop2(op),
            32 | 36 => {
                let b = bus.dmem[(s.wrapping_add(simm) & 0xFFF) as usize];
                wr(&mut self.r, rt, if op >> 26 == 32 { b as i8 as i32 as u32 } else { b as u32 });
            }
            33 | 37 => {
                let a = s.wrapping_add(simm) as usize;
                let h = ((bus.dmem[a & 0xFFF] as u16) << 8) | bus.dmem[(a + 1) & 0xFFF] as u16;
                wr(&mut self.r, rt, if op >> 26 == 33 { h as i16 as i32 as u32 } else { h as u32 });
            }
            35 | 39 => {
                let v = Self::rd32(&bus.dmem, s.wrapping_add(simm));
                wr(&mut self.r, rt, v);
            }
            40 => bus.dmem[(s.wrapping_add(simm) & 0xFFF) as usize] = t as u8,
            41 => {
                let a = s.wrapping_add(simm) as usize;
                bus.dmem[a & 0xFFF] = (t >> 8) as u8;
                bus.dmem[(a + 1) & 0xFFF] = t as u8;
            }
            43 => {
                let a = s.wrapping_add(simm) as usize;
                for k in 0..4 {
                    bus.dmem[(a + k) & 0xFFF] = (t >> (24 - 8 * k)) as u8;
                }
            }
            50 => self.vload(&bus.dmem, op, s),
            58 => self.vstore(&mut bus.dmem, op, s),
            _ => {}
        }
        let nxt = self.next_pc;
        self.pc = nxt;
        match target {
            Some(t) => {
                self.next_pc = t;
                self.delay_slot = 1;
            }
            None => {
                self.next_pc = (nxt + 4) & 0xFFC;
                self.delay_slot = 0;
            }
        }
        !halt
    }
}

#[cfg(test)]
mod div_tests {
    use super::{rcp, rsq};

    #[test]
    fn reciprocal_powers_of_two() {
        // 2^31 / x, à la précision de la table.
        for k in 0..15 {
            let x = 1i32 << k;
            let r = rcp(x) as i64;
            let want = (1i64 << 31) / x as i64;
            assert!((r - want).abs() * 1000 < want, "rcp({x}) = {r:#x}, attendu ≈ {want:#x}");
        }
    }

    #[test]
    fn inverse_sqrt() {
        for x in [1i32, 2, 3, 4, 7, 100, 1000, 12345, 30000] {
            let r = rsq(x) as f64;
            let want = 2f64.powi(31) / (x as f64).sqrt();
            assert!((r - want).abs() / want < 0.002, "rsq({x}) = {r}, attendu ≈ {want}");
        }
    }
}
