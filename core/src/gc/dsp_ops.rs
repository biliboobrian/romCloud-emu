//! Jeu d'instructions du DSP de la GameCube (16 bits, accumulateurs de 40 bits), décrit une seule fois : la description
//! est exécutée telle quelle par l'interpréteur de référence (essais) et traduite en code machine par `dsp_lle`.

/// État du DSP : registres à leur numéro, sauf accumulateurs.
#[repr(C)]
#[derive(Clone, PartialEq, Debug)]
pub struct State {
    /// 0-3 ar, 4-7 ix, 8-11 wr, 12-15 sommets des piles, 18 cr, 19 sr, 20-23 produit (l, m, h, m2), 24-27 ax.
    pub r: [u64; 32],
    /// Accumulateurs (40 bits étendus en signe).
    pub ac: [i64; 2],
    pub pc: u64,
    pub stacks: [[u16; 32]; 4],
    pub sp: [u8; 4],
    pub halt: u64,
}
impl Default for State {
    fn default() -> State {
        State { r: [0; 32], ac: [0; 2], pc: 0, stacks: [[0; 32]; 4], sp: [0; 4], halt: 0 }
    }
}
impl State {
    pub fn push(&mut self, s: usize, v: u16) {
        self.sp[s] = (self.sp[s] + 1) & 31;
        self.stacks[s][self.sp[s] as usize] = self.r[12 + s] as u16;
        self.r[12 + s] = v as u64;
    }
    pub fn pop(&mut self, s: usize) -> u16 {
        let v = self.r[12 + s] as u16;
        self.r[12 + s] = self.stacks[s][self.sp[s] as usize] as u64;
        self.sp[s] = (self.sp[s].wrapping_sub(1)) & 31;
        v
    }
}

pub const SR_LZ: u64 = 0x40;
pub const SR_STICKY: u64 = 0x80;
pub const SR_INT: u64 = 0x200;
pub const SR_EXT: u64 = 0x800;
pub const SR_M0: u64 = 0x2000;
pub const SR_40: u64 = 0x4000;
pub const SR_UNS: u64 = 0x8000;

/// Place d'une valeur de l'état.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum At {
    R(usize),
    Ac(usize),
    Pc,
    Halt,
}

/// Ce que sait faire une machine qui exécute (ou traduit) la description. Valeurs de 64 bits.
pub trait M {
    type V: Copy;
    fn k(&mut self, v: i64) -> Self::V;
    fn get(&mut self, a: At) -> Self::V;
    fn set(&mut self, a: At, v: Self::V);
    fn add(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn mul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn and(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn or(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// Décalages (quantité de 0 à 63).
    fn shl(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn shr(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sar(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// Comparaisons : 0 ou 1.
    fn eq(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn lt(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn ltu(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sel(&mut self, c: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn read(&mut self, addr: Self::V) -> Self::V;
    fn write(&mut self, addr: Self::V, v: Self::V);
    fn iread(&mut self, addr: Self::V) -> Self::V;
    fn push(&mut self, s: usize, v: Self::V);
    fn pop(&mut self, s: usize) -> Self::V;
    /// Corps exécuté si la condition n'est pas nulle.
    fn when(&mut self, c: Self::V, f: &mut dyn FnMut(&mut Self));
}

/// Mots d'une instruction.
pub fn size(op: u16) -> u16 {
    match op {
        0x0060..=0x007F | 0x0080..=0x009F | 0x00C0..=0x00FF | 0x1100..=0x11FF | 0x1600..=0x16FF => 2,
        _ if op & 0xFEFF == 0x0200 || matches!(op & 0xFEFF, 0x0220 | 0x0240 | 0x0260 | 0x0280 | 0x02A0 | 0x02C0) => 2,
        _ if op & 0xFFF0 == 0x0290 || op & 0xFFF0 == 0x02B0 => 2,
        _ => 1,
    }
}

/// Instruction qui finit un bloc traduit.
pub fn ends(op: u16) -> bool {
    matches!(op, 0x0021 | 0x0040..=0x007F | 0x1000..=0x11FF | 0x1700..=0x17FF) || (op & 0xFF00 == 0x0200 && matches!(op & 0xF0, 0x70 | 0x90 | 0xB0 | 0xD0 | 0xF0))
}

/// Codes connus (les autres sont sans effet).
pub fn known(op: u16) -> bool {
    match op >> 12 {
        0 => match op {
            0x0000 | 0x0004..=0x001F | 0x0021 | 0x0040..=0x009F | 0x00C0..=0x00FF => true,
            0x0200..=0x03FF => match op & 0xFF {
                0x00 | 0x20 | 0x40 | 0x60 | 0x80 | 0xA0 | 0xC0 | 0x10..=0x1F => true,
                0xCA | 0xCB => op & 0x100 == 0,
                0x70..=0x7F | 0x90..=0x9F | 0xB0..=0xBF | 0xD0..=0xDF | 0xF0..=0xFF => op & 0x100 == 0,
                _ => false,
            },
            0x0400..=0x0FFF => true,
            _ => false,
        },
        1 => !matches!(op, 0x1500..=0x15FF),
        _ => !matches!(op & 0xFF00, 0x8800 | 0x8900 | 0xB000 | 0xB800),
    }
}

struct X<'a, T: M> {
    m: &'a mut T,
    /// Écritures retardées de l'extension (registre, valeur).
    log: Vec<(usize, T::V)>,
}

impl<T: M> X<'_, T> {
    fn k(&mut self, v: i64) -> T::V {
        self.m.k(v)
    }
    fn sx(&mut self, v: T::V, bits: i64) -> T::V {
        let s = self.k(64 - bits);
        let t = self.m.shl(v, s);
        self.m.sar(t, s)
    }
    fn m16(&mut self, v: T::V) -> T::V {
        let k = self.k(0xFFFF);
        self.m.and(v, k)
    }
    fn shl_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.shl(v, k)
    }
    fn shr_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.shr(v, k)
    }
    fn sar_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.sar(v, k)
    }
    fn and_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.and(v, k)
    }
    fn or_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.or(v, k)
    }
    fn add_k(&mut self, v: T::V, n: i64) -> T::V {
        let k = self.k(n);
        self.m.add(v, k)
    }
    fn not(&mut self, v: T::V) -> T::V {
        let z = self.k(0);
        self.m.eq(v, z)
    }
    fn reg(&mut self, i: usize) -> T::V {
        self.m.get(At::R(i))
    }
    fn ac(&mut self, i: usize) -> T::V {
        self.m.get(At::Ac(i))
    }
    fn set_ac(&mut self, i: usize, v: T::V) {
        let v = self.sx(v, 40);
        self.m.set(At::Ac(i), v);
    }
    fn sr(&mut self) -> T::V {
        self.reg(19)
    }
    /// 1 si le bit de SR est posé.
    fn flag(&mut self, bit: u64) -> T::V {
        let s = self.sr();
        let t = self.shr_k(s, bit.trailing_zeros() as i64);
        self.and_k(t, 1)
    }
    /// Partie d'un accumulateur (0 l, 1 m, 2 h étendu).
    fn part(&mut self, i: usize, p: usize) -> T::V {
        let a = self.ac(i);
        match p {
            0 => self.m16(a),
            1 => {
                let t = self.shr_k(a, 16);
                self.m16(t)
            }
            _ => {
                let t = self.sar_k(a, 32);
                self.m16(t)
            }
        }
    }
    fn set_part(&mut self, i: usize, p: usize, v: T::V) {
        let a = self.ac(i);
        let n = match p {
            0 => {
                let t = self.and_k(a, !0xFFFF);
                let v = self.m16(v);
                self.m.or(t, v)
            }
            1 => {
                let t = self.and_k(a, !0xFFFF_0000);
                let v = self.m16(v);
                let v = self.shl_k(v, 16);
                self.m.or(t, v)
            }
            _ => {
                let t = self.and_k(a, 0xFFFF_FFFF);
                let v = self.shl_k(v, 32);
                let t = self.m.or(t, v);
                self.sx(t, 40)
            }
        };
        self.m.set(At::Ac(i), n);
    }

    /// Lecture d'un registre par son numéro.
    fn rd(&mut self, r: usize) -> T::V {
        match r {
            12..=15 => self.m.pop(r - 12),
            16 | 17 => self.part(r - 16, 2),
            28 | 29 => self.part(r - 28, 0),
            30 | 31 => {
                // Mode 40 bits : lecture saturée.
                let v = self.part(r - 30, 1);
                let a = self.ac(r - 30);
                let s = self.sx(a, 32);
                let same = self.m.eq(a, s);
                let z = self.k(0);
                let neg = self.m.lt(a, z);
                let (hi, lo) = (self.k(0x7FFF), self.k(0x8000));
                let sat = self.m.sel(neg, lo, hi);
                let t = self.m.sel(same, v, sat);
                let f = self.flag(SR_40);
                self.m.sel(f, t, v)
            }
            _ => self.reg(r),
        }
    }
    fn wr(&mut self, r: usize, v: T::V) {
        match r {
            12..=15 => self.m.push(r - 12, v),
            16 | 17 => self.set_part(r - 16, 2, v),
            28 | 29 => self.set_part(r - 28, 0, v),
            30 | 31 => self.set_part(r - 30, 1, v),
            18 | 22 => {
                let t = self.and_k(v, 0xFF);
                self.m.set(At::R(r), t);
            }
            19 => {
                let t = self.and_k(v, 0xFEFF);
                self.m.set(At::R(r), t);
            }
            _ => {
                let t = self.m16(v);
                self.m.set(At::R(r), t);
            }
        }
    }
    /// Chargement : en mode 40 bits, la partie médiane s'étend à tout l'accumulateur.
    fn wr_ext(&mut self, r: usize, v: T::V) {
        self.wr(r, v);
        if r >= 30 {
            let i = r - 30;
            let f = self.flag(SR_40);
            let a = self.ac(i);
            let m = self.shr_k(a, 16);
            let m = self.sx(m, 16);
            let e = self.shl_k(m, 16);
            let n = self.m.sel(f, e, a);
            self.m.set(At::Ac(i), n);
        }
    }

    // --- Registres d'adresse ---

    fn ar_inc(&mut self, i: usize) -> T::V {
        let (ar, wr) = (self.reg(i), self.reg(8 + i));
        let n = self.add_k(ar, 1);
        let x = self.m.xor(n, ar);
        let o = self.or_k(wr, 1);
        let lim = self.shl_k(o, 1);
        let c = self.m.ltu(lim, x);
        let w = self.add_k(wr, 1);
        let z = self.k(0);
        let d = self.m.sel(c, w, z);
        let n = self.m.sub(n, d);
        self.m16(n)
    }
    fn ar_dec(&mut self, i: usize) -> T::V {
        let (ar, wr) = (self.reg(i), self.reg(8 + i));
        let n = self.m.add(ar, wr);
        let x = self.m.xor(n, ar);
        let o = self.or_k(wr, 1);
        let mx = self.shl_k(o, 1);
        let x = self.m.and(x, mx);
        let c = self.m.ltu(wr, x);
        let w = self.add_k(wr, 1);
        let z = self.k(0);
        let d = self.m.sel(c, w, z);
        let n = self.m.sub(n, d);
        self.m16(n)
    }
    /// ar + ix (ou − ix) avec repli.
    fn ar_add(&mut self, i: usize, ix: T::V, neg: bool) -> T::V {
        let (ar, wr) = (self.reg(i), self.reg(8 + i));
        let ix = self.sx(ix, 16);
        let o = self.or_k(wr, 1);
        let mx = self.shl_k(o, 1);
        let n = if neg { self.m.sub(ar, ix) } else { self.m.add(ar, ix) };
        let ones = self.k(-1);
        let t = if neg { self.m.xor(ix, ones) } else { ix };
        let d = self.m.xor(n, ar);
        let d = self.m.xor(d, t);
        let d = self.m.and(d, mx);
        let w1 = self.add_k(wr, 1);
        let z = self.k(0);
        // Débordement par le haut.
        let up = self.m.ltu(wr, d);
        let su = self.m.sub(n, w1);
        let su = self.m.sel(up, su, n);
        // Par le bas.
        let a = self.m.add(n, w1);
        let x = self.m.xor(a, n);
        let x = self.m.and(x, d);
        let gt = self.m.ltu(wr, x);
        let sd = self.m.sel(gt, n, a);
        let c = if neg {
            // ix strictement négatif, sauf −0x8000.
            let l = self.m.lt(ix, z);
            let k = self.k(-0x8000);
            let e = self.m.eq(ix, k);
            let ne = self.not(e);
            self.m.and(l, ne)
        } else {
            let l = self.m.lt(ix, z);
            self.not(l)
        };
        let r = self.m.sel(c, su, sd);
        self.m16(r)
    }
    fn ar_ix(&mut self, i: usize) -> T::V {
        let ix = self.reg(4 + i);
        self.ar_add(i, ix, false)
    }

    // --- Drapeaux ---

    fn set_flags(&mut self, v: T::V, top: T::V, carry: Option<T::V>, over: Option<T::V>, s32: T::V) {
        let sr = self.sr();
        let mut s = self.and_k(sr, !0x3F);
        let z = self.k(0);
        let zero = self.m.eq(v, z);
        let neg = self.m.lt(v, z);
        for (b, n) in [(zero, 2), (neg, 3), (s32, 4), (top, 5)] {
            let t = self.shl_k(b, n);
            s = self.m.or(s, t);
        }
        if let Some(c) = carry {
            s = self.m.or(s, c);
        }
        if let Some(o) = over {
            let t = self.shl_k(o, 1);
            let u = self.shl_k(o, 7);
            let t = self.m.or(t, u);
            s = self.m.or(s, t);
        }
        self.m.set(At::R(19), s);
    }
    fn over32(&mut self, v: T::V) -> T::V {
        let s = self.sx(v, 32);
        let e = self.m.eq(v, s);
        self.not(e)
    }
    /// Les deux bits de poids fort du mot médian sont égaux.
    fn top2(&mut self, v: T::V, at: i64) -> T::V {
        let t = self.shr_k(v, at);
        let t = self.and_k(t, 3);
        let z = self.k(0);
        let a = self.m.eq(t, z);
        let k = self.k(3);
        let b = self.m.eq(t, k);
        self.m.or(a, b)
    }
    fn sr64(&mut self, v: T::V) {
        let (t, o) = (self.top2(v, 30), self.over32(v));
        self.set_flags(v, t, None, None, o);
    }
    fn overflow(&mut self, a: T::V, b: T::V, r: T::V) -> T::V {
        let x = self.m.xor(a, r);
        let y = self.m.xor(b, r);
        let t = self.m.and(x, y);
        self.shr_k(t, 63)
    }
    fn sr_add(&mut self, a: T::V, b: T::V, r: T::V) {
        let c = self.m.ltu(r, a);
        let v = self.overflow(a, b, r);
        let (t, o) = (self.top2(r, 30), self.over32(r));
        self.set_flags(r, t, Some(c), Some(v), o);
    }
    fn sr_sub(&mut self, a: T::V, b: T::V, r: T::V) {
        let l = self.m.ltu(a, r);
        let c = self.not(l);
        let z = self.k(0);
        let nb = self.m.sub(z, b);
        let v = self.overflow(a, nb, r);
        let (t, o) = (self.top2(r, 30), self.over32(r));
        self.set_flags(r, t, Some(c), Some(v), o);
    }
    fn sr16(&mut self, v: T::V, d: usize) {
        let s = self.sx(v, 16);
        let a = self.ac(d);
        let (t, o) = (self.top2(v, 14), self.over32(a));
        self.set_flags(s, t, None, None, o);
    }
    fn lz(&mut self, b: T::V) {
        let sr = self.sr();
        let s = self.and_k(sr, !(SR_LZ as i64));
        let t = self.shl_k(b, 6);
        let s = self.m.or(s, t);
        self.m.set(At::R(19), s);
    }
    fn cond(&mut self, c: u16) -> T::V {
        match c & 15 {
            0 | 1 => {
                let (o, s) = (self.flag(2), self.flag(8));
                let l = self.m.xor(o, s);
                if c & 1 == 0 {
                    self.not(l)
                } else {
                    l
                }
            }
            2 | 3 => {
                let (o, s, z) = (self.flag(2), self.flag(8), self.flag(4));
                let l = self.m.xor(o, s);
                let le = self.m.or(l, z);
                if c & 1 == 0 {
                    self.not(le)
                } else {
                    le
                }
            }
            4 | 5 => {
                let z = self.flag(4);
                if c & 1 == 0 {
                    self.not(z)
                } else {
                    z
                }
            }
            6 | 7 => {
                let z = self.flag(1);
                if c & 1 == 0 {
                    self.not(z)
                } else {
                    z
                }
            }
            8 | 9 => {
                let z = self.flag(0x10);
                if c & 1 == 0 {
                    self.not(z)
                } else {
                    z
                }
            }
            10 | 11 => {
                let (o, t, z) = (self.flag(0x10), self.flag(0x20), self.flag(4));
                let x = self.m.or(o, t);
                let x = self.not(x);
                let b = self.m.or(x, z);
                if c & 1 == 0 {
                    self.not(b)
                } else {
                    b
                }
            }
            12 | 13 => {
                let z = self.flag(SR_LZ);
                if c & 1 == 0 {
                    self.not(z)
                } else {
                    z
                }
            }
            14 => self.flag(2),
            _ => self.k(1),
        }
    }

    // --- Produit ---

    fn prod(&mut self) -> T::V {
        let (l, m, h, m2) = (self.reg(20), self.reg(21), self.reg(22), self.reg(23));
        let h = self.sx(h, 8);
        let h = self.shl_k(h, 32);
        let s = self.m.add(m, m2);
        let s = self.shl_k(s, 16);
        let s = self.m.or(s, l);
        self.m.add(h, s)
    }
    fn rounded(&mut self, p: T::V) -> T::V {
        let b = self.shr_k(p, 16);
        let b = self.and_k(b, 1);
        let t = self.add_k(p, 0x7FFF);
        let t = self.m.add(t, b);
        self.and_k(t, !0xFFFF)
    }
    fn set_prod(&mut self, v: T::V) {
        let l = self.m16(v);
        let t = self.shr_k(v, 16);
        let m = self.m16(t);
        let t = self.shr_k(v, 32);
        let h = self.and_k(t, 0xFF);
        let z = self.k(0);
        for (i, x) in [(20, l), (21, m), (22, h), (23, z)] {
            self.m.set(At::R(i), x);
        }
    }
    /// Produit de deux mots : `sign` 0 signé, 1 deux non signés si SR le demande, 2 mixte (a non signé).
    fn mult(&mut self, a: T::V, b: T::V, sign: u32) -> T::V {
        let (sa, sb) = (self.sx(a, 16), self.sx(b, 16));
        let mut p = self.m.mul(sa, sb);
        if sign != 0 {
            let u = if sign == 1 { self.m.mul(a, b) } else { self.m.mul(a, sb) };
            let f = self.flag(SR_UNS);
            // Le produit non signé tient sur 32 bits (le mixte est signé).
            p = self.m.sel(f, u, p);
        }
        let d = self.shl_k(p, 1);
        let f = self.flag(SR_M0);
        self.m.sel(f, p, d)
    }
    fn mulx(&mut self, s: usize, t: usize) -> T::V {
        let (a, b) = (self.reg(24 + 2 * s), self.reg(25 + 2 * t));
        match (s, t) {
            (0, 0) => self.mult(a, b, 1),
            (0, _) => self.mult(a, b, 2),
            (_, 0) => self.mult(b, a, 2),
            _ => self.mult(a, b, 0),
        }
    }

    // --- Extensions ---

    fn ext(&mut self, e: u16) {
        let r = (e & 3) as usize;
        match e >> 2 & 0x3F {
            1 if e < 0x10 => {
                let v = self.ar_dec(r);
                self.log.push((r, v));
            }
            2 if e < 0x10 => {
                let v = self.ar_inc(r);
                self.log.push((r, v));
            }
            3 if e < 0x10 => {
                let v = self.ar_ix(r);
                self.log.push((r, v));
            }
            _ if e & 0xF0 == 0x10 => {
                let v = self.rd(28 + r);
                self.log.push((24 + (e >> 2 & 3) as usize, v));
            }
            _ if e & 0xE0 == 0x20 => {
                let a = self.reg(r);
                let v = self.rd(28 + (e >> 3 & 3) as usize);
                self.m.write(a, v);
                let n = if e & 4 != 0 { self.ar_ix(r) } else { self.ar_inc(r) };
                self.log.push((r, n));
            }
            _ if e & 0xC0 == 0x40 => {
                let d = 24 + (e >> 3 & 7) as usize;
                let a = self.reg(r);
                let v = self.m.read(a);
                if d >= 30 {
                    // Mode 40 bits : accumulateur entier ; sinon seule la partie médiane.
                    let f = self.flag(SR_40);
                    let i = d - 30;
                    let s = self.sx(v, 16);
                    let h = self.sar_k(s, 16);
                    let h = self.m16(h);
                    let z = self.k(0);
                    let (oh, ol) = (self.part(i, 2), self.part(i, 0));
                    let nh = self.m.sel(f, h, oh);
                    let nl = self.m.sel(f, z, ol);
                    self.log.push((100 + i, nh));
                    self.log.push((d, v));
                    self.log.push((102 + i, nl));
                } else {
                    self.log.push((d, v));
                }
                let n = if e & 4 != 0 { self.ar_ix(r) } else { self.ar_inc(r) };
                self.log.push((r, n));
            }
            _ if e & 0xC0 == 0x80 => {
                // LS, SL et variantes.
                let d = 24 + (e >> 4 & 3) as usize;
                let (rd, wr) = if e & 2 == 0 { (0, 3) } else { (3, 0) };
                let a = self.reg(wr);
                let v = self.rd(30 + (e & 1) as usize);
                self.m.write(a, v);
                let a = self.reg(rd);
                let v = self.m.read(a);
                self.log.push((d, v));
                let n3 = if e & 8 != 0 { self.ar_ix(3) } else { self.ar_inc(3) };
                let n0 = if e & 4 != 0 { self.ar_ix(0) } else { self.ar_inc(0) };
                self.log.push((3, n3));
                self.log.push((0, n0));
            }
            _ if e & 0xC0 == 0xC0 => {
                let (s, d0, d1) = if r == 3 {
                    // LDAX : axR.h par arS, axR.l par ar3.
                    let rr = (e >> 4 & 1) as usize;
                    ((e >> 5 & 1) as usize, 26 + rr, 24 + rr)
                } else {
                    (r, 24 + 2 * (e >> 5 & 1) as usize, 25 + 2 * (e >> 4 & 1) as usize)
                };
                let (a, b) = (self.reg(s), self.reg(3));
                let v = self.m.read(a);
                // Même page : les deux registres reçoivent la même valeur.
                let (pa, pb) = (self.shr_k(a, 10), self.shr_k(b, 10));
                let same = self.m.eq(pa, pb);
                let at = self.m.sel(same, a, b);
                let w = self.m.read(at);
                self.log.push((d0, v));
                self.log.push((d1, w));
                let n = if e & 4 != 0 { self.ar_ix(s) } else { self.ar_inc(s) };
                let n3 = if e & 8 != 0 { self.ar_ix(3) } else { self.ar_inc(3) };
                self.log.push((s, n));
                self.log.push((3, n3));
            }
            _ => {}
        }
    }
    /// Registres de l'extension mis à zéro avant le résultat principal (sauf l'accumulateur `keep`).
    fn zero(&mut self, keep: Option<usize>) {
        let z = self.k(0);
        for i in 0..self.log.len() {
            let r = self.log[i].0;
            let own = |a: usize| matches!(r, 16 | 28 | 30 if a == 0) || matches!(r, 17 | 29 | 31 if a == 1) || (r >= 100 && r & 1 == a);
            if keep.is_some_and(own) {
                continue;
            }
            match r {
                100..=103 => {
                    // Parties haute et basse d'un chargement en mode 40 bits : effacées seulement dans ce mode.
                    let f = self.flag(SR_40);
                    let i = r & 1;
                    let p = if r < 102 { 2 } else { 0 };
                    let o = self.part(i, p);
                    let v = self.m.sel(f, z, o);
                    self.set_part(i, p, v);
                }
                _ => self.wr(r, z),
            }
        }
    }
    fn apply(&mut self) {
        for i in 0..self.log.len() {
            let (r, v) = self.log[i];
            match r {
                100..=103 => {
                    let f = self.flag(SR_40);
                    let a = r & 1;
                    let p = if r < 102 { 2 } else { 0 };
                    let o = self.part(a, p);
                    let n = self.m.or(o, v);
                    let n = self.m.sel(f, n, o);
                    self.set_part(a, p, n);
                }
                _ => {
                    let o = self.rd(r);
                    let n = self.m.or(o, v);
                    self.wr(r, n);
                }
            }
        }
    }

    fn result(&mut self, d: usize, v: T::V) -> T::V {
        self.zero(None);
        self.set_ac(d, v);
        self.ac(d)
    }
    /// Décalage variable : `n` sur 7 bits signés ; `right` : positif vers la droite.
    fn shift(&mut self, d: usize, n: T::V, arith: bool, right: bool) -> T::V {
        let a = self.ac(d);
        let a = if arith { a } else { self.and_k(a, 0xFF_FFFF_FFFF) };
        let low = self.and_k(n, 0x3F);
        let z = self.k(0);
        let nz = self.m.eq(low, z);
        let neg = self.shr_k(n, 6);
        let neg = self.and_k(neg, 1);
        let k = self.k(64);
        let back = self.m.sub(k, low);
        let back = self.and_k(back, 63);
        // Vers la gauche ; vers la droite.
        let (pl, nl) = if right { (back, low) } else { (low, back) };
        let l = self.m.shl(a, pl);
        let r = if arith { self.m.sar(a, nl) } else { self.m.shr(a, nl) };
        let go_left = if right { neg } else { self.not(neg) };
        let v = self.m.sel(go_left, l, r);
        self.m.sel(nz, a, v)
    }
}

/// Exécute (ou traduit) l'instruction `op`, dont le second mot est `imm` ; `pc` : adresse de la suivante ; `skip` : mots
/// de l'instruction qui suit (sautée par IF, LOOP nul).
pub fn exec<T: M>(m: &mut T, op: u16, imm: u16, pc: u16, skip: u16) {
    let mut x = X { m, log: Vec::new() };
    let d = (op >> 8 & 1) as usize;
    let s = (op >> 9 & 1) as usize;
    let r3 = (op & 3) as usize;
    let r5 = (op & 31) as usize;
    let simm = imm as i16 as i64;
    match op >> 12 {
        0 => match op {
            0x0004..=0x0007 => {
                let v = x.ar_dec(r3);
                x.m.set(At::R(r3), v);
            }
            0x0008..=0x000B => {
                let v = x.ar_inc(r3);
                x.m.set(At::R(r3), v);
            }
            0x000C..=0x000F => {
                let ix = x.reg(4 + r3);
                let v = x.ar_add(r3, ix, true);
                x.m.set(At::R(r3), v);
            }
            0x0010..=0x001F => {
                let ix = x.reg(4 + (op >> 2 & 3) as usize);
                let v = x.ar_add(r3, ix, false);
                x.m.set(At::R(r3), v);
            }
            0x0021 => {
                let (o, p) = (x.k(1), x.k(pc.wrapping_sub(1) as i64));
                x.m.set(At::Halt, o);
                x.m.set(At::Pc, p);
            }
            0x0040..=0x007F => {
                // LOOP, BLOOP.
                let c = x.rd(r5);
                let block = op & 0x20 != 0;
                let end = if block { imm } else { pc };
                loop_start(&mut x, c, pc, end, if block { end.wrapping_add(skip) } else { pc.wrapping_add(skip) });
            }
            0x0080..=0x009F => {
                let v = x.k(imm as i64);
                x.wr_ext(r5, v);
            }
            0x00C0..=0x00DF => {
                let a = x.k(imm as i64);
                let v = x.m.read(a);
                x.wr_ext(r5, v);
            }
            0x00E0..=0x00FF => {
                let v = x.rd(r5);
                let a = x.k(imm as i64);
                x.m.write(a, v);
            }
            0x0200..=0x03FF => match op & 0xFF {
                0x00 => {
                    let (a, b) = (x.ac(d), x.k(simm << 16));
                    let v = x.m.add(a, b);
                    x.set_ac(d, v);
                    let r = x.ac(d);
                    x.sr_add(a, b, r);
                }
                0x80 => {
                    let (a, b) = (x.ac(d), x.k(simm << 16));
                    let v = x.m.sub(a, b);
                    let r = x.sx(v, 40);
                    x.sr_sub(a, b, r);
                }
                o @ (0x20 | 0x40 | 0x60) => {
                    let (a, b) = (x.part(d, 1), x.k(imm as i64));
                    let v = match o {
                        0x20 => x.m.xor(a, b),
                        0x40 => x.m.and(a, b),
                        _ => x.m.or(a, b),
                    };
                    x.set_part(d, 1, v);
                    x.sr16(v, d);
                }
                o @ (0xA0 | 0xC0) => {
                    let (a, b) = (x.part(d, 1), x.k(imm as i64));
                    let v = x.m.and(a, b);
                    let z = if o == 0xA0 { x.k(0) } else { b };
                    let e = x.m.eq(v, z);
                    x.lz(e);
                }
                0x10..=0x1F => {
                    let a = x.reg(r3);
                    let v = x.m.iread(a);
                    x.wr_ext(30 + d, v);
                    let n = match op >> 2 & 3 {
                        0 => return,
                        1 => x.ar_dec(r3),
                        2 => x.ar_inc(r3),
                        _ => x.ar_ix(r3),
                    };
                    x.m.set(At::R(r3), n);
                }
                0xCA | 0xCB if d == 0 => {
                    let n = x.part(1, 1);
                    let v = x.shift(0, n, op & 1 != 0, true);
                    x.set_ac(0, v);
                    let r = x.ac(0);
                    x.sr64(r);
                }
                o if d == 0 && matches!(o & 0xF0, 0x70 | 0x90 | 0xB0 | 0xD0 | 0xF0) => {
                    let c = x.cond(op);
                    match o & 0xF0 {
                        0x70 => {
                            let (a, b) = (x.k(pc as i64), x.k(pc.wrapping_add(skip) as i64));
                            let t = x.m.sel(c, a, b);
                            x.m.set(At::Pc, t);
                        }
                        0x90 => {
                            let (a, b) = (x.k(imm as i64), x.k(pc as i64));
                            let t = x.m.sel(c, a, b);
                            x.m.set(At::Pc, t);
                        }
                        k => {
                            let n = x.k(pc as i64);
                            x.m.set(At::Pc, n);
                            x.m.when(c, &mut |m| match k {
                                0xB0 => {
                                    let n = m.k(pc as i64);
                                    m.push(0, n);
                                    let t = m.k(imm as i64);
                                    m.set(At::Pc, t);
                                }
                                0xD0 => {
                                    let t = m.pop(0);
                                    m.set(At::Pc, t);
                                }
                                _ => {
                                    let s = m.pop(1);
                                    m.set(At::R(19), s);
                                    let t = m.pop(0);
                                    m.set(At::Pc, t);
                                }
                            });
                        }
                    }
                }
                _ => {}
            },
            0x0400..=0x07FF => {
                let (a, b) = (x.ac(d), x.k((op as i8 as i64) << 16));
                if op & 0x200 == 0 {
                    let v = x.m.add(a, b);
                    x.set_ac(d, v);
                    let r = x.ac(d);
                    x.sr_add(a, b, r);
                } else {
                    let v = x.m.sub(a, b);
                    let r = x.sx(v, 40);
                    x.sr_sub(a, b, r);
                }
            }
            0x0800..=0x0FFF => {
                let v = x.k(op as i8 as u16 as i64);
                x.wr_ext(24 + (op >> 8 & 7) as usize, v);
            }
            _ => {}
        },
        1 => match op >> 8 & 15 {
            0 | 1 => {
                let c = x.k((op & 0xFF) as i64);
                let block = op & 0x100 != 0;
                let end = if block { imm } else { pc };
                loop_start(&mut x, c, pc, end, if block { end.wrapping_add(skip) } else { pc.wrapping_add(skip) });
            }
            2 | 3 => {
                let sr = x.sr();
                let b = 1i64 << ((op & 7) + 6);
                let v = if op & 0x100 == 0 { x.and_k(sr, !b) } else { x.or_k(sr, b) };
                x.m.set(At::R(19), v);
            }
            4 | 5 => {
                let n = (op & 0x3F) as i64;
                let a = x.ac(d);
                let right = if n == 0 { 0 } else { 64 - n };
                let v = match op >> 6 & 3 {
                    0 | 2 => x.shl_k(a, n),
                    1 => {
                        let t = x.and_k(a, 0xFF_FFFF_FFFF);
                        x.shr_k(t, right)
                    }
                    _ => x.sar_k(a, right),
                };
                x.set_ac(d, v);
                let r = x.ac(d);
                x.sr64(r);
            }
            6 => {
                let (a, v) = (x.k(op as i8 as u16 as i64), x.k(imm as i64));
                x.m.write(a, v);
            }
            7 => {
                let c = x.cond(op);
                let r = (op >> 5 & 7) as usize;
                let t = x.reg(r);
                let n = x.k(pc as i64);
                x.m.set(At::Pc, n);
                let call = op & 0x10 != 0;
                x.m.when(c, &mut |m| {
                    if call {
                        let n = m.k(pc as i64);
                        m.push(0, n);
                    }
                    m.set(At::Pc, t);
                });
            }
            8..=11 => {
                let a = (op >> 5 & 3) as usize;
                let addr = x.reg(a);
                if op & 0x200 == 0 {
                    let v = x.m.read(addr);
                    x.wr_ext(r5, v);
                } else {
                    let v = x.rd(r5);
                    x.m.write(addr, v);
                }
                let n = match op >> 7 & 3 {
                    0 => return,
                    1 => x.ar_dec(a),
                    2 => x.ar_inc(a),
                    _ => x.ar_ix(a),
                };
                x.m.set(At::R(a), n);
            }
            _ => {
                let v = x.rd(r5);
                x.wr_ext((op >> 5 & 31) as usize, v);
            }
        },
        2 => {
            let cr = x.reg(18);
            let a = x.shl_k(cr, 8);
            let a = x.or_k(a, (op & 0xFF) as i64);
            if op & 0x800 == 0 {
                let v = x.m.read(a);
                x.wr_ext(24 + (op >> 8 & 7) as usize, v);
            } else {
                let r = if op & 0x400 == 0 { 16 + d } else { 28 + (op >> 8 & 3) as usize };
                let v = x.rd(r);
                x.m.write(a, v);
            }
        }
        3 => {
            x.ext(op & 0x7F);
            let other = 1 - d;
            let high = op & 0x80 != 0;
            match (op >> 10 & 3, high) {
                (1, true) | (2, true) => {
                    let n = x.reg(26 + s);
                    let v = x.shift(d, n, op >> 10 & 3 == 2, false);
                    let r = x.result(d, v);
                    x.sr64(r);
                }
                (3, true) => {
                    let n = x.part(other, 1);
                    let v = x.shift(d, n, s == 1, false);
                    let r = x.result(d, v);
                    x.sr64(r);
                }
                (k, _) => {
                    let a = x.part(d, 1);
                    let b = match (k, high) {
                        (3, _) => x.part(other, 1),
                        // XORC et NOT.
                        (0, true) if s == 0 => x.part(other, 1),
                        (0, true) => x.k(0xFFFF),
                        _ => x.reg(26 + s),
                    };
                    let v = match (k, s) {
                        (0, _) => x.m.xor(a, b),
                        (1, _) | (3, 0) => x.m.and(a, b),
                        _ => x.m.or(a, b),
                    };
                    x.zero(Some(d));
                    x.set_part(d, 1, v);
                    x.sr16(v, d);
                }
            }
            x.apply();
        }
        4..=6 => {
            x.ext(op & 0xFF);
            let a = x.ac(d);
            let b = match op >> 9 & 7 {
                k @ 0..=3 => {
                    let v = x.reg(24 + k as usize);
                    let v = x.sx(v, 16);
                    x.shl_k(v, 16)
                }
                k @ (4 | 5) => {
                    let (l, h) = (x.reg(24 + k as usize - 4), x.reg(26 + k as usize - 4));
                    let h = x.sx(h, 16);
                    let h = x.shl_k(h, 16);
                    x.m.or(h, l)
                }
                6 => x.ac(1 - d),
                _ => x.prod(),
            };
            match op >> 12 {
                4 => {
                    let v = x.m.add(a, b);
                    let r = x.result(d, v);
                    x.sr_add(a, b, r);
                }
                5 => {
                    let v = x.m.sub(a, b);
                    let r = x.result(d, v);
                    x.sr_sub(a, b, r);
                }
                _ => {
                    x.result(d, b);
                    x.sr64(b);
                }
            }
            x.apply();
        }
        7 => {
            x.ext(op & 0xFF);
            let a = x.ac(d);
            match op >> 9 & 7 {
                k @ (0 | 1) => {
                    let b = x.reg(24 + k as usize);
                    let v = x.m.add(a, b);
                    let r = x.result(d, v);
                    x.sr_add(a, b, r);
                }
                k @ (2 | 3) => {
                    let b = x.k(if k == 2 { 0x1_0000 } else { 1 });
                    let v = x.m.add(a, b);
                    let r = x.result(d, v);
                    x.sr_add(a, b, r);
                }
                k @ (4 | 5) => {
                    let b = x.k(if k == 4 { 0x1_0000 } else { 1 });
                    let v = x.m.sub(a, b);
                    let r = x.result(d, v);
                    x.sr_sub(a, b, r);
                }
                6 => {
                    let z = x.k(0);
                    let v = x.m.sub(z, a);
                    let r = x.result(d, v);
                    x.sr_sub(z, a, r);
                }
                _ => {
                    let p = x.prod();
                    let z = x.k(0);
                    let v = x.m.sub(z, p);
                    x.result(d, v);
                    x.sr64(v);
                }
            }
            x.apply();
        }
        8..=13 | 14 | 15 => {
            x.ext(op & 0xFF);
            wide(&mut x, op, d, s);
            x.apply();
        }
        _ => {}
    }
}

/// LOOP et BLOOP : piles posées, ou corps sauté si le compte est nul.
fn loop_start<T: M>(x: &mut X<T>, c: T::V, pc: u16, end: u16, after: u16) {
    let z = x.k(0);
    let nul = x.m.eq(c, z);
    let go = x.not(nul);
    let (a, b) = (x.k(after as i64), x.k(pc as i64));
    let t = x.m.sel(go, b, a);
    x.m.set(At::Pc, t);
    x.m.when(go, &mut |m| {
        let p = m.k(pc as i64);
        m.push(0, p);
        let e = m.k(end as i64);
        m.push(2, e);
        m.push(3, c);
    });
}

/// Codes 8xxx à Fxxx (multiplications et divers), extension déjà lue.
fn wide<T: M>(x: &mut X<T>, op: u16, d: usize, s: usize) {
    let hi = (op >> 11 & 1) as usize;
    let sreg = (op >> 12 & 1) as usize;
    match op >> 8 & 0xFF {
        0x81 | 0x89 => {
            let z = x.k(0);
            x.zero(None);
            x.set_ac(hi, z);
            x.sr64(z);
        }
        0x82 => {
            let (a, b) = (x.ac(0), x.ac(1));
            let v = x.m.sub(a, b);
            let r = x.sx(v, 40);
            x.sr_sub(a, b, r);
            x.zero(None);
        }
        0x83 => {
            let a = x.reg(26);
            let p = x.mult(a, a, 0);
            x.zero(None);
            x.set_prod(p);
        }
        0x84 => {
            x.zero(None);
            for (i, v) in [(20, 0), (21, 0xFFF0), (22, 0xFF), (23, 0x10)] {
                let v = x.k(v);
                x.m.set(At::R(i), v);
            }
        }
        0x85 => {
            let p = x.prod();
            x.sr64(p);
            x.zero(None);
        }
        0x86 | 0x87 => {
            let v = x.reg(26 + d);
            let t = x.top2(v, 14);
            let w = x.sx(v, 16);
            let z = x.k(0);
            x.set_flags(w, t, None, None, z);
            x.zero(None);
        }
        0x8A..=0x8F => {
            x.zero(None);
            let sr = x.sr();
            let (b, on) = match op >> 8 & 7 {
                2 => (SR_M0, false),
                3 => (SR_M0, true),
                4 => (SR_UNS, false),
                5 => (SR_UNS, true),
                6 => (SR_40, false),
                _ => (SR_40, true),
            };
            let v = if on { x.or_k(sr, b as i64) } else { x.and_k(sr, !(b as i64)) };
            x.m.set(At::R(19), v);
        }
        0x80 | 0x88 => x.zero(None),
        0x91 | 0x99 => {
            let a = x.ac(hi);
            let v = x.sar_k(a, 16);
            let r = x.result(hi, v);
            x.sr64(r);
        }
        0x90..=0x9F => {
            // MUL, MULMVZ, MULAC, MULMV.
            let (l, h) = (x.reg(24 + hi), x.reg(26 + hi));
            let acc = acc_for(x, op, d);
            let p = x.mult(l, h, 0);
            x.zero(None);
            x.set_prod(p);
            finish(x, acc, d);
        }
        0xA1 | 0xA9 => {
            let a = x.ac(hi);
            let z = x.k(0);
            let n = x.m.sub(z, a);
            let c = x.m.lt(a, z);
            let v = x.m.sel(c, n, a);
            let r = x.result(hi, v);
            x.sr64(r);
        }
        0xB1 | 0xB9 => {
            let a = x.ac(hi);
            x.sr64(a);
            x.zero(None);
        }
        0xA0..=0xBF => {
            if matches!(op & 0xF700, 0xB000) {
                return x.zero(None);
            }
            let acc = acc_for(x, op, d);
            let p = x.mulx(sreg, hi);
            x.zero(None);
            x.set_prod(p);
            finish(x, acc, d);
        }
        0xC1 | 0xC9 | 0xD1 | 0xD9 => {
            let a = x.ac(hi);
            let b = x.reg(26 + sreg);
            let b = x.sx(b, 16);
            let b = x.shl_k(b, 16);
            let v = x.m.sub(a, b);
            let r = x.sx(v, 40);
            x.sr_sub(a, b, r);
            x.zero(None);
        }
        0xC0..=0xDF => {
            let acc = acc_for(x, op, d);
            let (m, h) = (x.part(sreg, 1), x.reg(26 + hi));
            let p = x.mult(m, h, 0);
            x.zero(None);
            x.set_prod(p);
            finish(x, acc, d);
        }
        0xE0..=0xEF => {
            let (a, b) = if op & 0x800 == 0 { (x.reg(24 + 2 * s), x.reg(25 + 2 * d)) } else { (x.part(s, 1), x.reg(26 + d)) };
            let p = x.mult(a, b, 0);
            let o = x.prod();
            let v = if op & 0x400 == 0 { x.m.add(o, p) } else { x.m.sub(o, p) };
            x.zero(None);
            x.set_prod(v);
        }
        0xF0 | 0xF1 => {
            let a = x.ac(d);
            let v = x.shl_k(a, 16);
            let r = x.result(d, v);
            x.sr64(r);
        }
        0xF2 | 0xF3 | 0xF6 | 0xF7 => {
            let (a, b) = (x.reg(24 + d), x.reg(26 + d));
            let p = x.mult(a, b, 0);
            let o = x.prod();
            let v = if op & 0x400 == 0 { x.m.add(o, p) } else { x.m.sub(o, p) };
            x.zero(None);
            x.set_prod(v);
        }
        0xF4 | 0xF5 => {
            let a = x.ac(d);
            let a = x.and_k(a, 0xFF_FFFF_FFFF);
            let v = x.shr_k(a, 16);
            let r = x.result(d, v);
            x.sr64(r);
        }
        0xF8..=0xFB => {
            // ADDPAXZ : produit arrondi + axS (partie basse nulle).
            let old = x.prod();
            let p = x.rounded(old);
            let h = x.reg(26 + s);
            let h = x.sx(h, 16);
            let ax = x.shl_k(h, 16);
            let v = x.m.add(p, ax);
            let r = x.result(d, v);
            let c = x.m.ltu(r, old);
            let (t, o32) = (x.top2(r, 30), x.over32(r));
            x.set_flags(r, t, Some(c), None, o32);
        }
        0xFC | 0xFD => {
            let a = x.ac(d);
            let v = x.rounded(a);
            let r = x.result(d, v);
            x.sr64(r);
        }
        0xFE | 0xFF => {
            let p = x.prod();
            let v = x.rounded(p);
            let r = x.result(d, v);
            x.sr64(r);
        }
        _ => x.zero(None),
    }
}

/// Accumulateur calculé avec le produit précédent (variantes AC, MV, MVZ) ; None : variante simple.
fn acc_for<T: M>(x: &mut X<T>, op: u16, d: usize) -> Option<T::V> {
    let p = x.prod();
    match op >> 9 & 3 {
        0 => None,
        1 => Some(x.rounded(p)),
        2 => {
            let a = x.ac(d);
            Some(x.m.add(a, p))
        }
        _ => Some(p),
    }
}
fn finish<T: M>(x: &mut X<T>, acc: Option<T::V>, d: usize) {
    if let Some(v) = acc {
        x.set_ac(d, v);
        let r = x.ac(d);
        x.sr64(r);
    }
}
