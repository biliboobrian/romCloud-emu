//! VFPU de l'Allegrex : routines partagées par l'interpréteur de référence et le traducteur.
//!
//! Règles relevées sur la console (pspautotests) : dénormalisés à zéro en entrée et en sortie des calculs,
//! NaN produits 7F800001 (signe = produit des signes pour vmul et vdiv), fonctions transcendantes sur 22
//! bits de mantisse, une voie à la fois pour vdiv et les fonctions d'une voie (le préfixe ne porte alors
//! que sur la dernière).
use super::cpu::{Mem, Regs};

const QNAN: u32 = 0x7F80_0001;

/// Position dans l'état du registre simple `v` (0-127).
#[inline]
pub fn reg(v: usize) -> usize {
    ((v >> 2) & 7) * 16 + (v & 3) * 4 + (v >> 5)
}

/// Registres (positions dans l'état) du vecteur `v` de `n` éléments.
pub fn vec(v: usize, n: usize) -> [usize; 4] {
    let m = ((v >> 2) & 7) * 16;
    let c = v & 3;
    let (row, tr) = match n {
        1 => return [m + c * 4 + (v >> 5), 0, 0, 0],
        3 => ((v >> 6) & 1, v & 0x20 != 0),
        _ => ((v >> 5) & 2, v & 0x20 != 0),
    };
    let mut out = [0; 4];
    for (i, o) in out.iter_mut().enumerate().take(n) {
        *o = if tr { m + ((row + i) & 3) * 4 + c } else { m + c * 4 + ((row + i) & 3) };
    }
    out
}

/// Registres de la matrice `v` de côté `n` : out[colonne * 4 + ligne].
pub fn mtx(v: usize, n: usize) -> [usize; 16] {
    let m = ((v >> 2) & 7) * 16;
    let c = v & 3;
    let (row, tr) = match n {
        1 => ((v >> 5) & 3, false),
        3 => ((v >> 6) & 1, v & 0x20 != 0),
        _ => ((v >> 5) & 2, v & 0x20 != 0),
    };
    let mut out = [0; 16];
    for j in 0..n {
        for i in 0..n {
            out[j * 4 + i] = if tr { m + ((row + i) & 3) * 4 + ((c + j) & 3) } else { m + ((c + j) & 3) * 4 + ((row + i) & 3) };
        }
    }
    out
}

pub fn size(op: u32) -> usize {
    ((op >> 7) & 1) as usize + ((op >> 15) & 1) as usize * 2 + 1
}

pub fn read_mfv(s: &Regs, i: usize) -> u32 {
    if i < 128 {
        s.v[reg(i)]
    } else if i < 144 {
        s.vc[i - 128]
    } else {
        0
    }
}

pub fn write_mtv(s: &mut Regs, i: usize, v: u32) {
    if i < 128 {
        s.v[reg(i)] = v;
    } else if i < 144 {
        match i - 128 {
            0 | 1 => s.vc[i - 128] = v & 0xF_FFFF,
            2 => s.vc[2] = v & 0xFFF,
            3 => s.vc[3] = v & 0x3F,
            7 => {}
            k @ 8..=15 => s.vc[k] = v & 0x3F_FFFF & !0x30_0000 | 0x3F80_0000,
            k => s.vc[k] = v,
        }
        mark(s);
    }
}

fn mark(s: &mut Regs) {
    s.pfx = (s.vc[0] != 0xE4 || s.vc[1] != 0xE4 || s.vc[2] != 0) as u32;
}

/// lv.s, lv.q, lvl.q, lvr.q, sv.s, sv.q, svl.q, svr.q.
pub fn load_store(s: &mut Regs, mem: &Mem, op: u32) {
    let base = s.r[((op >> 21) & 31) as usize];
    load_store_at(s, mem, op, base.wrapping_add((op & 0xFFFC) as u16 as i16 as i32 as u32));
}

/// Même chose, adresse déjà calculée.
pub fn load_store_at(s: &mut Regs, mem: &Mem, op: u32, addr: u32) {
    let vt5 = ((op >> 16) & 31) as usize;
    let vq = vt5 | ((op & 1) << 5) as usize;
    match op >> 26 {
        50 => s.v[reg(vt5 | ((op & 3) << 5) as usize)] = mem.r32(addr),
        58 => mem.w32(addr, s.v[reg(vt5 | ((op & 3) << 5) as usize)]),
        54 => {
            for (i, r) in vec(vq, 4).into_iter().enumerate() {
                s.v[r] = mem.r32(addr.wrapping_add(4 * i as u32));
            }
        }
        62 => {
            for (i, r) in vec(vq, 4).into_iter().enumerate() {
                mem.w32(addr.wrapping_add(4 * i as u32), s.v[r]);
            }
        }
        o => {
            let r = vec(vq, 4);
            let k = ((addr >> 2) & 3) as usize;
            let left = op & 2 == 0;
            let n = if left { k + 1 } else { 4 - k };
            for i in 0..n {
                let (lane, a) = if left { (3 - i, addr.wrapping_sub(4 * i as u32)) } else { (i, addr.wrapping_add(4 * i as u32)) };
                if o == 53 {
                    s.v[r[lane]] = mem.r32(a);
                } else {
                    mem.w32(a, s.v[r[lane]]);
                }
            }
        }
    }
}

// --- Calcul ---

#[inline]
fn is_nan(v: u32) -> bool {
    v & 0x7FFF_FFFF > 0x7F80_0000
}
#[inline]
fn flush(v: u32) -> u32 {
    if v & 0x7F80_0000 == 0 {
        v & 0x8000_0000
    } else {
        v
    }
}
#[inline]
fn fl(v: u32) -> f32 {
    f32::from_bits(flush(v))
}
#[inline]
fn out(v: f32) -> u32 {
    let b = v.to_bits();
    if is_nan(b) {
        QNAN
    } else {
        flush(b)
    }
}
#[inline]
pub fn add(a: u32, b: u32) -> u32 {
    out(fl(a) + fl(b))
}
#[inline]
fn sub(a: u32, b: u32) -> u32 {
    out(fl(a) - fl(b))
}
#[inline]
fn signed_nan(a: u32, b: u32, r: f32) -> u32 {
    let v = r.to_bits();
    if is_nan(v) {
        QNAN | (a ^ b) & 0x8000_0000
    } else {
        flush(v)
    }
}
#[inline]
pub fn mul(a: u32, b: u32) -> u32 {
    let r = fl(a) * fl(b);
    // Trop petit avant l'arrondi : zéro (même règle que la division).
    if r.to_bits() & 0x7FFF_FFFF == 0x0080_0000 && (fl(a) as f64 * fl(b) as f64).abs() < f32::MIN_POSITIVE as f64 {
        return (a ^ b) & 0x8000_0000;
    }
    signed_nan(a, b, r)
}
/// Quotient ; celui qui est trop petit avant l'arrondi est mis à zéro.
#[inline]
pub fn div(a: u32, b: u32) -> u32 {
    let r = fl(a) / fl(b);
    if r.to_bits() & 0x7FFF_FFFF == 0x0080_0000 && (fl(a) as f64 / fl(b) as f64).abs() < f32::MIN_POSITIVE as f64 {
        return (a ^ b) & 0x8000_0000;
    }
    signed_nan(a, b, r)
}

/// Somme de quatre produits au plus : chaque produit est tronqué à 24 bits, puis aligné par troncature sur
/// le plus grand ; la somme est exacte, et arrondie au plus proche (pair).
pub fn dot(s: &[u32; 4], t: &[u32; 4]) -> u32 {
    dot_n(s, t, 4)
}

fn dot_n(a: &[u32], b: &[u32], n: usize) -> u32 {
    let mut exp = [0i32; 4];
    let mut man = [0i64; 4];
    let mut max = i32::MIN;
    let mut inf = 0u32;
    for i in 0..n {
        let (x, y) = (a[i], b[i]);
        if is_nan(x) || is_nan(y) {
            return QNAN;
        }
        let (ex, ey) = (((x >> 23) & 255) as i32, ((y >> 23) & 255) as i32);
        let neg = (x ^ y) >> 31;
        if ex == 255 || ey == 255 {
            if ex == 0 || ey == 0 {
                return QNAN;
            }
            inf |= 1 << neg;
            continue;
        }
        if ex == 0 || ey == 0 {
            continue;
        }
        let m = (x & 0x7F_FFFF | 0x80_0000) as u64 * (y & 0x7F_FFFF | 0x80_0000) as u64;
        let mut m = (m >> 23) as i64;
        let mut e = ex + ey - 127;
        if m >= 1 << 24 {
            // Produit tronqué à 24 bits.
            m >>= 1;
            e += 1;
        }
        man[i] = if neg != 0 { -m } else { m };
        exp[i] = e;
        max = max.max(e);
    }
    match inf {
        1 => return 0x7F80_0000,
        2 => return 0xFF80_0000,
        3 => return QNAN,
        _ => {}
    }
    if max >= 255 {
        // Un produit déborde : il vaut l'infini de son signe.
        let mut f = 0;
        for i in 0..n {
            if exp[i] >= 255 {
                f |= if man[i] < 0 { 2 } else { 1 };
            }
        }
        match f {
            1 => return 0x7F80_0000,
            2 => return 0xFF80_0000,
            3 => return QNAN,
            _ => {}
        }
    }
    // Aucun bit de garde : ce qui dépasse à droite est perdu.
    let mut sum = 0i64;
    for i in 0..n {
        if man[i] != 0 {
            let d = (max - exp[i]) as u32;
            let m = man[i].unsigned_abs();
            let m = if d >= 40 { 0 } else { m >> d } as i64;
            sum += if man[i] < 0 { -m } else { m };
        }
    }
    if sum == 0 {
        return 0;
    }
    let neg = sum < 0;
    let m = sum.unsigned_abs();
    let top = 63 - m.leading_zeros() as i32;
    let mut e = max + top - 23;
    let shift = top - 23;
    let mut frac = if shift > 0 {
        let q = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1u64 << (shift - 1);
        q + (rem > half || (rem == half && q & 1 != 0)) as u64
    } else {
        m << -shift
    };
    if frac >> 24 != 0 {
        frac >>= 1;
        e += 1;
    }
    let sign = if neg { 0x8000_0000 } else { 0 };
    if e <= 0 {
        return sign;
    }
    if e >= 255 {
        return sign | 0x7F80_0000;
    }
    sign | (e as u32) << 23 | (frac as u32) & 0x7F_FFFF
}

/// Ordre des comparaisons : dénormalisés égaux à zéro.
#[inline]
fn key(v: u32) -> i32 {
    let v = flush(v);
    if v >> 31 != 0 {
        -((v & 0x7FFF_FFFF) as i32)
    } else {
        v as i32
    }
}
#[inline]
pub fn min(a: u32, b: u32) -> u32 {
    if key(a) < key(b) {
        a
    } else {
        b
    }
}
#[inline]
pub fn max(a: u32, b: u32) -> u32 {
    if key(a) > key(b) {
        a
    } else {
        b
    }
}
fn neg(v: u32) -> u32 {
    v ^ 0x8000_0000
}

fn sat0(v: u32) -> u32 {
    if is_nan(v) {
        v
    } else if v >> 31 != 0 {
        0
    } else if v > 0x3F80_0000 {
        0x3F80_0000
    } else {
        v
    }
}
fn sat1(v: u32) -> u32 {
    if is_nan(v) {
        v
    } else if v & 0x7FFF_FFFF > 0x3F80_0000 {
        v & 0x8000_0000 | 0x3F80_0000
    } else {
        v
    }
}

/// 22 bits de mantisse, par troncature.
fn trunc22(v: f64) -> u32 {
    let a = v.abs();
    let mut f = (a as f32).to_bits();
    if f32::from_bits(f) as f64 > a && f > 0 {
        f -= 1;
    }
    if v < 0.0 {
        f |= 0x8000_0000;
    }
    flush(f & !3)
}

/// Même chose, un bit d'arrondi en plus (inverses).
fn trunc22_bias(v: f64) -> u32 {
    let a = v.abs();
    let mut f = (a as f32).to_bits();
    if f32::from_bits(f) as f64 > a && f > 0 {
        f -= 1;
    }
    flush((f + 1) & !3) | if v < 0.0 { 0x8000_0000 } else { 0 }
}

/// Quart de tour de l'angle `v` (en quarts de tour), reste en virgule fixe sur 23 bits et parité.
fn quarter(v: u32) -> (u32, u64) {
    // |v| modulo 4, en 2^-23.
    let e = ((v >> 23) & 255) as i32;
    if e == 0 {
        return (0, 0);
    }
    let m = (v & 0x7F_FFFF | 0x80_0000) as u64;
    let sh = e - 127;
    let x = if sh >= 0 {
        if sh > 30 {
            0
        } else {
            (m << sh) & 0x1FF_FFFF
        }
    } else if sh < -40 {
        0
    } else {
        m >> -sh
    };
    ((x >> 23) as u32, x & 0x7F_FFFF)
}

/// sin(reste · π/2), sur 22 bits.
fn sin_fixed(f: u64) -> f64 {
    f32::from_bits(trunc22((f as f64 / 8388608.0 * std::f64::consts::FRAC_PI_2).sin())) as f64
}

pub fn sin(v: u32) -> u32 {
    let s = v & 0x8000_0000;
    if v & 0x7F80_0000 == 0x7F80_0000 {
        return QNAN | s;
    }
    let (q, f) = quarter(v);
    let r = sin_fixed(if q & 1 != 0 { 0x80_0000 - f } else { f });
    let r = (r as f32).to_bits();
    r ^ s ^ if q & 2 != 0 { 0x8000_0000 } else { 0 }
}

pub fn cos(v: u32) -> u32 {
    if v & 0x7F80_0000 == 0x7F80_0000 {
        return QNAN;
    }
    let (q, f) = quarter(v);
    let r = sin_fixed(if q & 1 != 0 { f } else { 0x80_0000 - f });
    let r = (r as f32).to_bits();
    r ^ if (q + 1) & 2 != 0 { 0x8000_0000 } else { 0 }
}

pub fn rcp(v: u32) -> u32 {
    if is_nan(v) {
        return QNAN | v & 0x8000_0000;
    }
    let e = v & 0x7F80_0000;
    if e == 0 {
        return v & 0x8000_0000 | 0x7F80_0000;
    }
    if e == 0x7F80_0000 {
        return v & 0x8000_0000;
    }
    trunc22_bias(1.0 / f32::from_bits(v) as f64)
}

pub fn rsq(v: u32) -> u32 {
    let s = v & 0x8000_0000;
    if v & 0x7F80_0000 == 0 {
        return s | 0x7F80_0000;
    }
    if is_nan(v) || s != 0 {
        return QNAN | s;
    }
    if v == 0x7F80_0000 {
        return 0;
    }
    trunc22_bias(1.0 / (f32::from_bits(v) as f64).sqrt())
}

pub fn sqrt(v: u32) -> u32 {
    if v & 0x7F80_0000 == 0 {
        return 0;
    }
    if is_nan(v) || v >> 31 != 0 {
        return QNAN;
    }
    if v == 0x7F80_0000 {
        return v;
    }
    trunc22((f32::from_bits(v) as f64).sqrt())
}

pub fn asin(v: u32) -> u32 {
    let s = v & 0x8000_0000;
    let a = v & 0x7FFF_FFFF;
    if a > 0x3F80_0000 {
        return QNAN | s;
    }
    if a < 0x0080_0000 {
        return s;
    }
    let r = (f32::from_bits(a) as f64).asin() / std::f64::consts::FRAC_PI_2;
    let r = ((r * 8388608.0).round() / 8388608.0) as f32;
    let b = r.to_bits();
    s | if a == 0x3F80_0000 { 0x3F80_0000 } else { b & !3 }
}

/// 2^x ; x en virgule fixe (2^-23), tronqué vers moins l'infini.
pub fn exp2(v: u32) -> u32 {
    if is_nan(v) {
        return QNAN;
    }
    let neg = v >> 31 != 0;
    let e = ((v >> 23) & 255) as i32;
    if e < 64 {
        return if neg && v & 0x7F80_0000 != 0 { 0x3F7F_FFFC } else { 0x3F80_0000 };
    }
    if e >= 127 + 8 {
        return if neg { 0 } else { 0x7F80_0000 };
    }
    let m = (v & 0x7F_FFFF | 0x80_0000) as i64;
    let sh = e - 127;
    let x = if sh >= 0 {
        m << sh
    } else if sh < -40 {
        0
    } else {
        m >> -sh
    };
    let x = if neg { -x - 1 } else { x };
    let i = x >> 23;
    let f = (x & 0x7F_FFFF) as f64 / 8388608.0;
    if i >= 128 {
        return 0x7F80_0000;
    }
    if i < -126 {
        return 0;
    }
    let r = (f.exp2() - 1.0) * 8388608.0;
    ((i + 127) as u32) << 23 | (r as u32) & 0x7F_FFFC
}

pub fn log2(v: u32) -> u32 {
    if v & 0x7F80_0000 == 0 {
        return 0xFF80_0000;
    }
    if is_nan(v) || v >> 31 != 0 {
        return QNAN;
    }
    if v == 0x7F80_0000 {
        return v;
    }
    let e = ((v >> 23) & 255) as i64 - 127;
    let f = (1.0 + (v & 0x7F_FFFF) as f64 / 8388608.0).log2();
    let r = e as f64 + f;
    trunc22(r)
}

fn nan_neg(v: u32) -> u32 {
    v ^ 0x8000_0000
}

/// Fonction d'une voie, selon le champ de l'instruction.
pub fn unary(k: u32, v: u32) -> u32 {
    match k {
        16 => rcp(v),
        17 => rsq(v),
        18 => sin(v),
        19 => cos(v),
        20 => exp2(v),
        21 => log2(v),
        22 => sqrt(v),
        23 => asin(v),
        24 => nan_neg(rcp(v)),
        26 => nan_neg(sin(v)),
        _ => {
            if is_nan(v) {
                QNAN
            } else {
                exp2(v ^ 0x8000_0000)
            }
        }
    }
}

/// Conversions : nombre à virgule, puissance et arrondi (0 proche, 1 zéro, 2 haut, 3 bas).
pub fn f2i(v: u32, imm: u32, mode: u32) -> u32 {
    if is_nan(v) {
        return 0x7FFF_FFFF;
    }
    let x = f32::from_bits(flush_keep(v)) as f64 * (1u64 << imm) as f64;
    let r = match mode {
        0 => x.round_ties_even(),
        1 => x.trunc(),
        2 => x.ceil(),
        _ => x.floor(),
    };
    if r >= 2147483647.0 {
        0x7FFF_FFFF
    } else if r <= -2147483648.0 {
        0x8000_0000
    } else {
        r as i32 as u32
    }
}
fn flush_keep(v: u32) -> u32 {
    flush(v)
}

/// Entier en flottant, au plus proche (pair).
pub fn i2f(v: u32, imm: u32) -> u32 {
    // Conversion à la main : indépendante du mode de l'appareil.
    let x = v as i32 as f64 / (1u64 << imm) as f64;
    (x as f32).to_bits()
}

pub fn f2h(v: u32) -> u32 {
    let s = (v >> 16) & 0x8000;
    let e = ((v >> 23) & 255) as i32;
    let m = v & 0x7F_FFFF;
    if e == 255 {
        return s | 0x7C00 | m & 0x3FF;
    }
    let e = e - 112;
    if e >= 31 {
        return s | 0x7C00;
    }
    if e <= 0 {
        return s;
    }
    s | (e as u32) << 10 | m >> 13
}

/// Constante de vfim : demi-flottant dénormalisé mis à zéro.
pub fn vfim(v: u32) -> u32 {
    if v & 0x7C00 == 0 {
        (v & 0x8000) << 16
    } else {
        h2f(v)
    }
}

pub fn h2f(v: u32) -> u32 {
    let s = (v & 0x8000) << 16;
    let e = (v >> 10) & 31;
    let m = v & 0x3FF;
    if e == 31 {
        s | 0x7F80_0000 | m
    } else if e == 0 {
        // Dénormalisés mis à zéro.
        s
    } else {
        s | (e + 112) << 23 | m << 13
    }
}

pub const CONST_PFX: [u32; 8] = [0, 0x3F80_0000, 0x4000_0000, 0x3F00_0000, 0x4040_0000, 0x3EAA_AAAB, 0x3E80_0000, 0x3E2A_AAAB];

/// Constantes de vcst.
pub const VCST: [u32; 20] = [
    0, 0x7F7F_FFFF, 0x3FB5_04F3, 0x3F35_04F3, 0x3F90_6EBB, 0x3F22_F983, 0x3EA2_F983, 0x3F49_0FDB, 0x3FC9_0FDB, 0x4049_0FDB, 0x402D_F854, 0x3FB8_AA3B, 0x3EDE_5BD9,
    0x3F31_7218, 0x4013_5D8E, 0x40C9_0FDB, 0x3F06_0A92, 0x3E9A_209B, 0x4054_9A78, 0x3F5D_B3D7,
];

/// Préfixe source appliqué sur quatre voies ; une voie hors du vecteur vaut zéro.
fn apply(pfx: u32, r: [u32; 4], n: usize) -> [u32; 4] {
    if pfx == 0xE4 {
        let mut o = r;
        for x in o.iter_mut().skip(n) {
            *x = 0;
        }
        return o;
    }
    let mut o = [0; 4];
    for (i, x) in o.iter_mut().enumerate() {
        let k = (pfx >> (2 * i)) & 3;
        let abs = (pfx >> (8 + i)) & 1;
        let mut v = if (pfx >> (12 + i)) & 1 != 0 {
            CONST_PFX[(k + 4 * abs) as usize]
        } else {
            let v = if (k as usize) < n { r[k as usize] } else { 0 };
            if abs != 0 {
                v & 0x7FFF_FFFF
            } else {
                v
            }
        };
        if (pfx >> (16 + i)) & 1 != 0 {
            v ^= 0x8000_0000;
        }
        *x = v;
    }
    o
}

/// Voies dont le préfixe désigne un élément hors du vecteur : le résultat y vaut zéro.
pub fn invalid(pfx: u32, n: usize) -> u32 {
    if pfx == 0xE4 {
        return 0;
    }
    (0..n).filter(|&i| (pfx >> (12 + i)) & 1 == 0 && (pfx >> (2 * i)) & 3 >= n as u32).map(|i| 1 << i).sum()
}

struct Op<'a> {
    s: &'a mut Regs,
    n: usize,
    vd: usize,
    vs: usize,
    vt: usize,
}

impl Op<'_> {
    fn raw(&self, v: usize, n: usize) -> [u32; 4] {
        let r = vec(v, n);
        let mut o = [0; 4];
        for i in 0..n {
            o[i] = self.s.v[r[i]];
        }
        o
    }
    fn src(&self, n: usize) -> [u32; 4] {
        apply(self.s.vc[0], self.raw(self.vs, n), n)
    }
    fn tgt(&self, n: usize) -> [u32; 4] {
        apply(self.s.vc[1], self.raw(self.vt, n), n)
    }
    /// Préfixe S ramené à une voie (position 0).
    fn s1(&self, v: u32) -> u32 {
        apply(self.s.vc[0], [v, 0, 0, 0], 1)[0]
    }
    fn t1(&self, v: u32) -> u32 {
        apply(self.s.vc[1], [v, 0, 0, 0], 1)[0]
    }
    fn sat(&self, i: usize, v: u32) -> u32 {
        match (self.s.vc[2] >> (2 * i)) & 3 {
            1 => sat0(v),
            3 => sat1(v),
            _ => v,
        }
    }
    fn masked(&self, i: usize) -> bool {
        (self.s.vc[2] >> (8 + i)) & 1 != 0
    }
    fn dst(&mut self, n: usize, o: &[u32; 4]) {
        let r = vec(self.vd, n);
        for i in 0..n {
            if !self.masked(i) {
                self.s.v[r[i]] = self.sat(i, o[i]);
            }
        }
    }
    /// Écriture d'une opération voie par voie : préfixe D (position 0) sur la dernière seulement.
    fn dst_serial(&mut self, n: usize, o: &[u32; 4]) {
        let r = vec(self.vd, n);
        for i in 0..n {
            if i + 1 < n {
                self.s.v[r[i]] = o[i];
            } else if !self.masked(0) {
                self.s.v[r[i]] = self.sat(0, o[i]);
            }
        }
    }
    /// Préfixe forcé : rotation des voies imposée, reste du préfixe gardé.
    fn with_s(&self, swz: u32, r: [u32; 4]) -> [u32; 4] {
        apply(self.s.vc[0] & !0xFF | swz, r, 4)
    }
    fn zap(&self, o: &mut [u32; 4], m: u32) {
        for (i, x) in o.iter_mut().enumerate() {
            if m >> i & 1 != 0 {
                *x = 0;
            }
        }
    }
    fn map1(&mut self, f: impl Fn(u32) -> u32) {
        let s = self.src(self.n);
        let mut o = [0; 4];
        for i in 0..self.n {
            o[i] = f(s[i]);
        }
        self.zap(&mut o, invalid(self.s.vc[0], self.n));
        self.dst(self.n, &o);
    }
    fn map2(&mut self, f: impl Fn(u32, u32) -> u32) {
        let (s, t) = (self.src(self.n), self.tgt(self.n));
        let mut o = [0; 4];
        for i in 0..self.n {
            o[i] = f(s[i], t[i]);
        }
        self.zap(&mut o, invalid(self.s.vc[0], self.n) | invalid(self.s.vc[1], self.n));
        self.dst(self.n, &o);
    }
    /// Colonnes d'une matrice : out[colonne][ligne].
    fn matrix(&self, v: usize, n: usize) -> [[u32; 4]; 4] {
        let r = mtx(v, n);
        let mut o = [[0; 4]; 4];
        for j in 0..n {
            for i in 0..n {
                o[j][i] = self.s.v[r[j * 4 + i]];
            }
        }
        o
    }
    fn put_matrix(&mut self, n: usize, m: &[[u32; 4]; 4]) {
        let r = mtx(self.vd, n);
        for j in 0..n {
            for i in 0..n {
                // Le préfixe D ne porte que sur la dernière colonne.
                if j + 1 < n {
                    self.s.v[r[j * 4 + i]] = m[j][i];
                } else if !self.masked(i) {
                    self.s.v[r[j * 4 + i]] = self.sat(i, m[j][i]);
                }
            }
        }
    }
}

pub fn exec(s: &mut Regs, op: u32) {
    let (vd, vs, vt) = ((op & 127) as usize, ((op >> 8) & 127) as usize, ((op >> 16) & 127) as usize);
    let major = op >> 26;
    if major == 55 {
        let k = (op >> 24) & 3;
        if k < 3 {
            s.vc[k as usize] = op & if k == 2 { 0xFFF } else { 0xF_FFFF };
            mark(s);
            return;
        }
    }
    let n = size(op);
    let mut o = Op { s, n, vd, vs, vt };
    match major {
        24 => match (op >> 23) & 7 {
            0 => o.map2(add),
            1 => o.map2(sub),
            2 => o.map2(|s, t| {
                if is_nan(s) || s & 0x7F80_0000 == 0x7F80_0000 || s & 0x7F80_0000 == 0 {
                    s
                } else {
                    s & !0x7F80_0000 | ((127u32.wrapping_add(t)) & 255) << 23
                }
            }),
            7 => {
                let (a, b) = (o.raw(vs, n), o.raw(vt, n));
                let mut r = [0; 4];
                for i in 0..n {
                    let (x, y) = if i + 1 < n { (a[i], b[i]) } else { (o.s1(a[i]), o.t1(b[i])) };
                    r[i] = div(x, y);
                }
                if (invalid(o.s.vc[0], 1) | invalid(o.s.vc[1], 1)) != 0 {
                    r[n - 1] = 0;
                }
                o.dst_serial(n, &r);
            }
            _ => {}
        },
        25 => match (op >> 23) & 7 {
            0 => o.map2(mul),
            1 => {
                let (a, b) = (o.src(n), o.tgt(n));
                o.dst(1, &[dot(&a, &b), 0, 0, 0]);
            }
            2 => {
                let a = o.src(n);
                let p = o.s.vc[1] & !0xFF;
                let t = apply(p, [o.s.v[reg(vt)], 0, 0, 0], 1);
                let mut r = [0; 4];
                for i in 0..n {
                    r[i] = mul(a[i], t[i]);
                }
                o.dst(n, &r);
            }
            4 => {
                let mut a = o.src(n);
                let b = o.tgt(n);
                // Dernière voie de S : constante 1 (le signe du préfixe reste).
                let pfx = o.s.vc[0];
                a[n - 1] = 0x3F80_0000 ^ if (pfx >> (15 + n)) & 1 != 0 { 0x8000_0000 } else { 0 };
                o.dst(1, &[dot(&a, &b), 0, 0, 0]);
            }
            5 => {
                // vcrs : produits croisés (s.yzx · t.zxy).
                let (a, b) = (o.raw(vs, n), o.raw(vt, n));
                let sw = |p: u32, k: u32| p & !0x3F | k;
                let a = apply(sw(o.s.vc[0], 0x09), a, n);
                let b = apply(sw(o.s.vc[1], 0x12), b, n);
                let mut r = [0; 4];
                for i in 0..n {
                    r[i] = mul(a[i], b[i]);
                }
                o.dst(n, &r);
            }
            6 => {
                // vdet : produit scalaire avec t = [y, -x].
                let a = o.src(n);
                let b = o.raw(vt, n);
                let p = o.s.vc[1] & !0xF | 1;
                let p = p ^ 0x2_0000;
                let b = apply(p, b, n);
                o.dst(1, &[dot(&a, &b), 0, 0, 0]);
            }
            _ => {}
        },
        27 => match (op >> 23) & 7 {
            0 => {
                let (a, b) = (o.src(n), o.tgt(n));
                let c = op & 15;
                let (mut cc, mut any, mut all) = (o.s.vc[3], false, true);
                for i in 0..n {
                    let (x, y) = (a[i], b[i]);
                    let nan = is_nan(x) || is_nan(y);
                    let e = x & 0x7F80_0000 == 0x7F80_0000;
                    let r = match c {
                        0 => false,
                        1 => !nan && key(x) == key(y),
                        2 => !nan && key(x) < key(y),
                        3 => !nan && key(x) <= key(y),
                        4 => true,
                        5 => nan || key(x) != key(y),
                        6 => !nan && key(x) >= key(y),
                        7 => !nan && key(x) > key(y),
                        8 => flush(x) << 1 == 0,
                        9 => is_nan(x),
                        10 => e && !is_nan(x),
                        11 => e,
                        12 => flush(x) << 1 != 0,
                        13 => !is_nan(x),
                        14 => !(e && !is_nan(x)),
                        _ => !e,
                    };
                    cc = cc & !(1 << i) | (r as u32) << i;
                    any |= r;
                    all &= r;
                }
                o.s.vc[3] = cc & !0x30 | (any as u32) << 4 | (all as u32) << 5;
            }
            2 => o.map2(min),
            3 => o.map2(max),
            5 => o.map2(|a, b| match key(a).cmp(&key(b)) {
                std::cmp::Ordering::Less => 0xBF80_0000,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 0x3F80_0000,
            }),
            6 => o.map2(|a, b| if !is_nan(a) && !is_nan(b) && key(a) >= key(b) { 0x3F80_0000 } else { 0 }),
            7 => o.map2(|a, b| if !is_nan(a) && !is_nan(b) && key(a) < key(b) { 0x3F80_0000 } else { 0 }),
            _ => {}
        },
        52 => match (op >> 21) & 31 {
            0 => group0(&mut o, op),
            1 => group1(&mut o, op),
            2 => group2(&mut o, op),
            3 => {
                let v = *VCST.get(((op >> 16) & 31) as usize).unwrap_or(&0);
                o.dst(n, &[v; 4]);
            }
            k @ 16..=19 => {
                let imm = (op >> 16) & 31;
                o.map1(|v| f2i(v, imm, k - 16));
            }
            20 => {
                let imm = (op >> 16) & 31;
                o.map1(|v| i2f(v, imm));
            }
            21 => {
                let a = o.src(n);
                let old = apply(o.s.vc[1], o.raw(vd, n), n);
                let tf = (op >> 19) & 1;
                let imm = (op >> 16) & 7;
                let cc = o.s.vc[3];
                let mut r = old;
                for i in 0..n {
                    let c = match imm {
                        0..=5 => (cc >> imm) & 1,
                        6 => (cc >> i) & 1,
                        _ => 0,
                    };
                    if c != tf {
                        r[i] = a[i];
                    }
                }
                o.dst(n, &r);
            }
            24..=31 => {
                // vwbn.s
                let exp = (op >> 16) & 255;
                let v = o.src(1)[0];
                let pe = (v >> 23) & 255;
                let r = if pe != 0 && pe != 255 {
                    let m = v & 0x7F_FFFF | 0x80_0000;
                    let m = if exp > pe { m >> ((exp - pe) & 15) } else { m << ((pe - exp) & 15) };
                    v & 0x8000_0000 | m & 0x7F_FFFF | exp << 23
                } else {
                    v | exp << 23
                };
                o.dst(1, &[r, 0, 0, 0]);
            }
            _ => {}
        },
        55 => {
            let v = if op & 0x80_0000 != 0 { vfim(op & 0xFFFF) } else { ((op & 0xFFFF) as i16 as f32).to_bits() };
            o.vd = vt;
            o.dst(1, &[v, 0, 0, 0]);
        }
        60 => group6(&mut o, op),
        _ => {}
    }
    s.vc[0] = 0xE4;
    s.vc[1] = 0xE4;
    s.vc[2] = 0;
    s.pfx = 0;
}

fn group0(o: &mut Op, op: u32) {
    let n = o.n;
    let k = (op >> 16) & 31;
    match k {
        0 => o.map1(|v| v),
        1 => {
            // vabs, vneg : le préfixe impose abs (ou le signe).
            let p = o.s.vc[0];
            let r = apply(p & !0xF_0000 | 0xF00, o.raw(o.vs, n), n);
            let mut r = r;
            for (i, x) in r.iter_mut().enumerate() {
                if (p >> (16 + i)) & 1 != 0 {
                    *x ^= 0x8000_0000;
                }
            }
            o.dst(n, &r);
        }
        2 => {
            let p = o.s.vc[0] | 0xF_0000;
            let r = apply(p, o.raw(o.vs, n), n);
            o.dst(n, &r);
        }
        3 => {
            // vidt : constantes 0 et 1 selon la colonne de destination.
            let mut r = [0; 4];
            let m = if n == 2 { 1 } else { 3 };
            let p = o.s.vc[0];
            for (i, x) in r.iter_mut().enumerate().take(n) {
                *x = if i == o.vd & m { 0x3F80_0000 } else { 0 };
                if (p >> (16 + i)) & 1 != 0 {
                    *x ^= 0x8000_0000;
                }
            }
            o.dst(n, &r);
        }
        4 => {
            let r = o.src(n).map(sat0);
            o.dst(n, &r);
        }
        5 => {
            let r = o.src(n).map(sat1);
            o.s.vc[2] &= 0xF00;
            o.dst(n, &r);
        }
        6 | 7 => {
            let p = o.s.vc[0] & 0xF_0F00 | 0xF000 | if k == 7 { 0x55 } else { 0 };
            let r = apply(p, [0; 4], n);
            o.dst(n, &r);
        }
        16..=31 => {
            let s = o.raw(o.vs, n);
            let mut r = [0; 4];
            for i in 0..n {
                let v = if i + 1 < n { s[i] } else { o.s1(s[i]) };
                r[i] = unary(k, v);
            }
            if invalid(o.s.vc[0], 1) != 0 {
                r[n - 1] = 0;
            }
            o.dst_serial(n, &r);
        }
        _ => {}
    }
}

/// Tirage suivant du générateur (KISS : congruentiel, décalages et addition avec retenue).
fn rnd(vc: &mut [u32; 16]) -> u32 {
    let g = |i: usize| vc[8 + i] & 0xFFFF | (vc[12 + i] & 0xFFFF) << 16;
    let (a, b, c, d) = (g(0), g(1), g(2), g(3));
    let mut e = 0;
    for i in 0..8 {
        e |= ((vc[8 + i] >> 16) & 15) << (4 * i);
    }
    let a = a.wrapping_mul(69069).wrapping_add(1);
    let mut b = b;
    b ^= b << 13;
    b ^= b >> 17;
    b ^= b << 5;
    // Addition avec retenue ; la retenue est estimée comme dans KISS (Marsaglia).
    let k = (c >> 2).wrapping_add(d >> 3).wrapping_add(e >> 2);
    let m = d.wrapping_add(d).wrapping_add(c).wrapping_add(e);
    let (c, d, e) = (d, m, k >> 30);
    for (i, v) in [a, b, c, d].into_iter().enumerate() {
        vc[8 + i] = v & 0xFFFF;
        vc[12 + i] = v >> 16;
    }
    for i in 0..8 {
        vc[8 + i] |= 0x3F80_0000 | ((e >> (4 * i)) & 15) << 16;
    }
    a.wrapping_add(b).wrapping_add(d)
}

fn group1(o: &mut Op, op: u32) {
    let n = o.n;
    match (op >> 16) & 31 {
        0 => {
            let seed = o.s.v[reg(o.vs)];
            for i in 0..8 {
                let half = if i < 4 { seed & 0xFFFF } else { seed >> 16 };
                o.s.vc[8 + i] = 0x3F80_0000 | ((seed >> (4 * i)) & 15) << 16 | half;
            }
        }
        k @ 1..=3 => {
            let mut r = [0; 4];
            // Une voie à la fois, de la dernière à la première.
            for x in r[..n].iter_mut().rev() {
                let v = rnd(&mut o.s.vc);
                *x = match k {
                    1 => v,
                    2 => 0x3F80_0000 | v & 0x7F_FFFF,
                    _ => 0x4000_0000 | v & 0x7F_FFFF,
                };
            }
            o.dst_serial(n, &r);
        }
        18 => {
            let s = o.src(n);
            let r = [f2h(s[0]) | f2h(s[1]) << 16, f2h(s[2]) | f2h(s[3]) << 16, 0, 0];
            o.dst(n.div_ceil(2), &r);
        }
        19 => {
            let s = o.src(n);
            let mut r = [0; 4];
            let m = (n * 2).min(4);
            for i in 0..m / 2 {
                r[2 * i] = h2f(s[i] & 0xFFFF);
                r[2 * i + 1] = h2f(s[i] >> 16);
            }
            o.dst(m, &r);
        }
        22 => o.map1(|v| {
            let e = (v >> 23) & 255;
            if e == 0 {
                if v << 1 == 0 {
                    v
                } else {
                    v & 0x8000_0000
                }
            } else if e == 255 {
                v
            } else {
                v & 0x807F_FFFF | 0x3F80_0000
            }
        }),
        23 => o.map1(|v| {
            let e = (v >> 23) & 255;
            if e == 255 {
                if is_nan(v) {
                    QNAN
                } else {
                    0x7F80_0000
                }
            } else if e == 0 {
                0xFF80_0000
            } else {
                ((e as i32 - 127) as f32).to_bits()
            }
        }),
        24 => {
            let v = o.src(1)[0];
            let r = [0, 8, 16, 24].map(|k| ((v >> k) & 255) * 0x0101_0101 >> 1);
            o.dst(4, &r);
        }
        25 => {
            let v = o.src(1)[0];
            let r = [0, 8, 16, 24].map(|k| (v >> k) << 24);
            o.dst(4, &r);
        }
        k @ (26 | 27) => {
            let s = o.src(n);
            let m = (n * 2).min(4);
            let f = |h: u32| if k == 26 { h << 15 } else { h << 16 };
            let mut r = [0; 4];
            for i in 0..m / 2 {
                r[2 * i] = f(s[i] & 0xFFFF);
                r[2 * i + 1] = f(s[i] >> 16);
            }
            o.dst(m, &r);
        }
        k @ (28 | 29) => {
            let s = o.src(n);
            let mut v = 0;
            for (i, &x) in s.iter().enumerate().take(n) {
                let b = if k == 29 {
                    x >> 24
                } else if (x as i32) < 0 {
                    0
                } else {
                    x >> 23
                };
                v |= (b & 255) << (8 * i);
            }
            o.dst(1, &[v, 0, 0, 0]);
        }
        k @ (30 | 31) => {
            let s = o.src(n);
            let f = |x: u32| {
                if k == 31 {
                    x >> 16
                } else if (x as i32) < 0 {
                    0
                } else {
                    x >> 15
                }
            };
            let r = [f(s[0]) | f(s[1]) << 16, f(s[2]) | f(s[3]) << 16, 0, 0];
            o.dst(n.div_ceil(2), &r);
        }
        _ => {}
    }
}

fn group2(o: &mut Op, op: u32) {
    let n = o.n;
    match (op >> 16) & 31 {
        k @ (0 | 1 | 8 | 9) => {
            let a = o.src(n);
            let r = match k {
                0 => [min(a[1], a[0]), max(a[1], a[0]), min(a[3], a[2]), max(a[3], a[2])],
                1 => [min(a[3], a[0]), min(a[2], a[1]), max(a[2], a[1]), max(a[3], a[0])],
                8 => [max(a[0], a[1]), min(a[0], a[1]), max(a[2], a[3]), min(a[2], a[3])],
                _ => [max(a[0], a[3]), max(a[1], a[2]), min(a[1], a[2]), min(a[0], a[3])],
            };
            o.dst(n, &r);
        }
        k @ (2 | 3) => {
            // Papillons : S avec signes imposés, T avec rotation imposée.
            let raw = o.raw(o.vs, n);
            let (neg_s, swz) = if k == 2 { (0xA_0000, 0xB1) } else { (0xC_0000, 0x4E) };
            let ps = o.s.vc[0] | neg_s;
            let a = if n == 4 || k == 2 { apply(ps, raw, n) } else { apply(o.s.vc[0], raw, n) };
            let b = apply(o.s.vc[1] & !0xFF | swz, raw, n);
            let mut r = [0; 4];
            for i in 0..n {
                r[i] = add(a[i], b[i]);
            }
            o.dst(n, &r);
        }
        4 => {
            let a = apply(o.s.vc[0] | 0xF_0000, o.raw(o.vs, n), n);
            let one = apply(o.s.vc[1] & !0xFF | 0xF055, [0; 4], 4);
            let mut r = [0; 4];
            for i in 0..n {
                r[i] = add(one[i], a[i]);
            }
            o.dst(n, &r);
        }
        5 => {
            let a = o.src(n);
            let one = 0x3F80_0000;
            let r = [sat0(sub(one, a[0])), sat0(add(0, a[0])), sat0(sub(one, a[1])), sat0(add(0, a[1]))];
            o.dst((n * 2).min(4), &r);
        }
        k @ (6 | 7) => {
            let a = o.src(n);
            let f = match (k, n) {
                (6, _) => 0xF055,
                (_, 1) => 0xF000,
                (_, 2) => 0xF0FF,
                (_, 3) => 0xFF55,
                _ => 0xFFAA,
            };
            let t = apply(o.s.vc[1] & 0xF_0F00 | f, [0; 4], 4);
            o.dst(1, &[dot(&a, &t), 0, 0, 0]);
        }
        10 => o.map1(|v| if flush(v) << 1 == 0 { 0 } else { v & 0x8000_0000 | 0x3F80_0000 }),
        16 => {
            let i = (op >> 8) & 127;
            let v = if i < 16 { o.s.vc[i as usize] } else { 0 };
            o.s.v[reg(o.vd)] = v;
        }
        17 => {
            let v = o.s.v[reg(o.vs)];
            let i = (op & 127) as usize;
            if i < 16 {
                write_mtv(o.s, 128 + i, v);
            }
        }
        k @ 25..=27 => {
            let s = o.src(4);
            let f = |c: u32| {
                let (r, g, b, a) = (c & 255, (c >> 8) & 255, (c >> 16) & 255, c >> 24);
                match k {
                    25 => r >> 4 | g >> 4 << 4 | b >> 4 << 8 | a >> 4 << 12,
                    26 => r >> 3 | g >> 3 << 5 | b >> 3 << 10 | a >> 7 << 15,
                    _ => r >> 3 | g >> 2 << 5 | b >> 3 << 11,
                }
            };
            let r = [f(s[0]) | f(s[1]) << 16, f(s[2]) | f(s[3]) << 16, 0, 0];
            o.dst(2, &r);
        }
        _ => {}
    }
}

fn group6(o: &mut Op, op: u32) {
    let n = o.n;
    match (op >> 21) & 31 {
        0..=3 => {
            // vmmul : préfixes S, T et D sur le dernier produit seulement.
            let (a, b) = (o.matrix(o.vs, n), o.matrix(o.vt, n));
            let mut r = [[0; 4]; 4];
            for (j, col) in r.iter_mut().enumerate().take(n) {
                for (i, x) in col.iter_mut().enumerate().take(n) {
                    let (p, q) = if i + 1 == n && j + 1 == n { (apply(o.s.vc[0], a[i], n), apply(o.s.vc[1], b[j], n)) } else { (a[i], b[j]) };
                    *x = dot(&p, &q);
                }
            }
            o.put_last(n, &r);
        }
        k @ 4..=15 => {
            let side = (k >> 2) as usize + 1;
            let m = o.matrix(o.vs, side);
            // Taille plus petite que la matrice : éléments absents nuls, le dernier vaut 1.
            let homog = n < side;
            let mut t = o.raw(o.vt, n.min(side));
            if homog {
                t[side - 1] = 0x3F80_0000;
            }
            let mut r = [0; 4];
            for (i, x) in r.iter_mut().enumerate().take(side) {
                if i + 1 == side {
                    let p = apply(o.s.vc[0], m[i], side);
                    let pt = if homog { o.s.vc[1] & !(3 << (2 * (side - 1))) & !(1 << (7 + side)) | 1 << (2 * (side - 1)) | 1 << (11 + side) } else { o.s.vc[1] };
                    *x = dot(&p, &apply(pt, t, side));
                } else {
                    *x = dot(&m[i], &t);
                }
            }
            let d = vec(o.vd, side);
            for i in 0..side {
                if i + 1 < side {
                    o.s.v[d[i]] = r[i];
                } else if !o.masked(0) {
                    o.s.v[d[i]] = o.sat(0, r[i]);
                }
            }
        }
        16..=19 => {
            let a = o.matrix(o.vs, n);
            let t = o.s.v[reg(o.vt)];
            let mut r = [[0; 4]; 4];
            for j in 0..n {
                let (c, f) = if j + 1 == n { (apply(o.s.vc[0], a[j], n), apply(o.s.vc[1] & !0xFF, [t, 0, 0, 0], 1)) } else { (a[j], [t; 4]) };
                for i in 0..n {
                    r[j][i] = mul(c[i], f[i]);
                }
            }
            o.put_matrix(n, &r);
        }
        20..=23 => {
            if n == 3 {
                // Produit vectoriel : voies écrites de la dernière à la première, sources relues à chacune.
                for i in [2usize, 1, 0] {
                    let (a, b) = (o.raw(o.vs, 3), o.raw(o.vt, 3));
                    let (x, y) = [(1, 2), (2, 0), (0, 1)][i];
                    let (mut p, mut q) = ([0; 4], [0; 4]);
                    if i == 2 {
                        (p[x], p[y]) = (o.s1(a[x]), a[y] ^ 0x8000_0000);
                        (q[x], q[y]) = (o.t1(b[y]), b[x]);
                        if o.s.pfx != 0 {
                            let sw = |p: u32, k: u32| p & !0x3F | k;
                            p = apply(o.s.vc[0] ^ 0x2_0000, a, 3);
                            q = apply(sw(o.s.vc[1], 0x21), b, 3);
                            if invalid(o.s.vc[0], 1) != 0 || o.s.vc[0] & 3 == 2 {
                                p[0] = 0;
                            }
                            p[2] = 0;
                        }
                    } else {
                        (p[x], p[y]) = (a[x], a[y] ^ 0x8000_0000);
                        (q[x], q[y]) = (b[y], b[x]);
                    }
                    let v = dot(&p, &q);
                    let r = vec(o.vd, 3)[i];
                    if i < 2 {
                        o.s.v[r] = v;
                    } else if !o.masked(0) {
                        o.s.v[r] = o.sat(0, v);
                    }
                }
                return;
            }
            let (a, b) = (o.raw(o.vs, n), o.raw(o.vt, n));
            let mut r = [0; 4];
            // Chaque voie est un produit scalaire de s par t permuté et signé.
            let (ops, m): ([(u32, u32); 4], usize) = if n == 4 {
                // (rotation de t, signes)
                ([(0x1B, 0x4), (0x4E, 0x1), (0xB1, 0x2), (0xE4, 0x7)], 4)
            } else {
                ([(0x26 | 0, 0x2), (0, 0), (0, 0), (0, 0)], 3)
            };
            if n == 4 {
                for i in 0..m {
                    let last = i + 1 == m;
                    let (sw, ng) = ops[i];
                    let ps = if last { o.s.vc[0] ^ ng << 16 } else { 0xE4 | ng << 16 };
                    let pt = if last { o.s.vc[1] & !0xFF | sw } else { sw };
                    r[i] = dot(&apply(ps, a, 4), &apply(pt, b, 4));
                }
                let _ = o.with_s(0xE4, a);
            } else {
                // Produit vectoriel ; les voies non citées restent nulles.
                let z = |x: usize, y: usize, sx: u32, i: usize| -> u32 {
                    let mut p = [0; 4];
                    let mut q = [0; 4];
                    p[x] = a[x];
                    q[x] = b[y];
                    p[y] = a[y] ^ sx;
                    q[y] = b[x];
                    if i == n.saturating_sub(1) && o.s.pfx != 0 {
                        let ps = o.s.vc[0];
                        let pa = apply(ps, a, n);
                        p = [0; 4];
                        p[x] = pa[x];
                        p[y] = pa[y] ^ sx;
                        let tb = [b[1], b[0], 0, 0];
                        q = apply(o.s.vc[1], tb, n);
                        q[2] = 0;
                        q[3] = 0;
                    }
                    dot(&p, &q)
                };
                let full = [z(1, 2, 0x8000_0000, 0), z(2, 0, 0x8000_0000, 1), z(0, 1, 0x8000_0000, 2)];
                if n == 3 {
                    r[..3].copy_from_slice(&full);
                }
            }
            let d = vec(o.vd, n);
            for i in 0..n {
                if i + 1 < n {
                    o.s.v[d[i]] = r[i];
                } else if !o.masked(0) {
                    o.s.v[d[i]] = o.sat(0, r[i]);
                }
            }
        }
        28 => match (op >> 16) & 15 {
            0 => {
                let mut a = o.matrix(o.vs, n);
                a[n - 1] = apply(o.s.vc[0], a[n - 1], n);
                o.put_matrix(n, &a);
            }
            k @ (3 | 6 | 7) => {
                let mut a = [[0; 4]; 4];
                for (j, c) in a.iter_mut().enumerate() {
                    for (i, x) in c.iter_mut().enumerate() {
                        *x = if k == 7 || (k == 3 && i == j) { 0x3F80_0000 } else { 0 };
                    }
                }
                let p = o.s.vc[0];
                for i in 0..n {
                    if (p >> (16 + i)) & 1 != 0 {
                        a[n - 1][i] ^= 0x8000_0000;
                    }
                }
                o.put_matrix(n, &a);
            }
            _ => {}
        },
        29 => {
            // vrot : le cosinus ignore les préfixes, le sinus les subit comme une opération simple.
            let imm = (op >> 16) & 31;
            let (sl, cl) = (((imm >> 2) & 3) as usize, (imm & 3) as usize);
            let v = o.s.v[reg(o.vs)];
            let mut sn = sin(o.s1(v));
            if imm & 16 != 0 {
                sn = neg(sn);
            }
            let mut r = [0; 4];
            if sl == cl {
                r = [sn; 4];
            } else {
                r[sl] = sn;
            }
            // Le sinus (ou zéro) est écrit partout d'abord : le cosinus relit l'angle.
            let d = vec(o.vd, n);
            for i in 0..n {
                let x = o.sat(i, r[i]);
                o.s.v[d[i]] = x;
            }
            if cl < n {
                o.s.v[d[cl]] = cos(o.s.v[reg(o.vs)]);
            }
        }
        _ => {}
    }
}

impl Op<'_> {
    /// Écriture d'un produit de matrices : préfixe D (position 0) sur le dernier élément.
    fn put_last(&mut self, n: usize, m: &[[u32; 4]; 4]) {
        let r = mtx(self.vd, n);
        for j in 0..n {
            for i in 0..n {
                if i + 1 < n || j + 1 < n {
                    self.s.v[r[j * 4 + i]] = m[j][i];
                } else if !self.masked(0) {
                    self.s.v[r[j * 4 + i]] = self.sat(0, m[j][i]);
                }
            }
        }
    }
}

// --- Produits scalaires rapides ---

const fn vec_table(n: usize) -> [[u8; 4]; 128] {
    let mut t = [[0u8; 4]; 128];
    let mut v = 0;
    while v < 128 {
        let (m, c) = (((v >> 2) & 7) * 16, v & 3);
        let tr = n > 1 && v & 0x20 != 0;
        let row = if n == 1 {
            v >> 5
        } else if n == 3 {
            v >> 6 & 1
        } else {
            (v >> 5) & 2
        };
        let mut i = 0;
        while i < n {
            t[v][i] = (if tr { m + ((row + i) & 3) * 4 + c } else { m + c * 4 + ((row + i) & 3) }) as u8;
            i += 1;
        }
        v += 1;
    }
    t
}
const fn mtx_table(n: usize) -> [[[u8; 4]; 4]; 128] {
    let mut t = [[[0u8; 4]; 4]; 128];
    let mut v = 0;
    while v < 128 {
        let (m, c) = (((v >> 2) & 7) * 16, v & 3);
        let tr = v & 0x20 != 0;
        let row = if n == 3 { v >> 6 & 1 } else { (v >> 5) & 2 };
        let mut j = 0;
        while j < n {
            let mut i = 0;
            while i < n {
                t[v][j][i] = (if tr { m + ((row + i) & 3) * 4 + ((c + j) & 3) } else { m + ((c + j) & 3) * 4 + ((row + i) & 3) }) as u8;
                i += 1;
            }
            j += 1;
        }
        v += 1;
    }
    t
}
static VEC: [[[u8; 4]; 128]; 4] = [vec_table(1), vec_table(2), vec_table(3), vec_table(4)];
static MTX: [[[[u8; 4]; 4]; 128]; 3] = [mtx_table(2), mtx_table(3), mtx_table(4)];

/// Même résultat que `dot`, par des doubles ; cas rares (infinis, NaN, débordements) par `dot`.
#[inline(always)]
pub fn dot_fast(a: &[u32; 4], b: &[u32; 4], n: usize) -> u32 {
    let mut p = [0f64; 4];
    let mut max = 0u64;
    let mut special = 0;
    for i in 0..n {
        let (x, y) = (a[i], b[i]);
        let (ex, ey) = (x >> 23 & 255, y >> 23 & 255);
        special |= (ex == 255) as u32 | (ey == 255) as u32;
        // Produit exact sur 48 bits ; l'alignement sur le plus grand, plus bas, le tronque à 24 bits au plus.
        let (fx, fy) = (if ex == 0 { 0.0 } else { f32::from_bits(x) }, if ey == 0 { 0.0 } else { f32::from_bits(y) });
        let m = (fx as f64 * fy as f64).to_bits();
        max = max.max(m >> 52 & 0x7FF);
        p[i] = f64::from_bits(m);
    }
    if special != 0 || max >= 1023 + 128 {
        return dot(a, b);
    }
    if max == 0 {
        return 0;
    }
    let inv = f64::from_bits((2069 - max) << 52);
    let mut sum = 0i32;
    for x in &p[..n] {
        // SAFETY : au plus 24 bits.
        sum += unsafe { (x * inv).to_int_unchecked::<i32>() };
    }
    if sum == 0 {
        return 0;
    }
    let r = sum as f64 * f64::from_bits((max - 23) << 52);
    if r.abs() < f32::MIN_POSITIVE as f64 {
        return dot(a, b);
    }
    (r as f32).to_bits()
}

/// Famille des produits scalaires, préfixes par défaut : vdot, vhdp, vfad, vavg, vdet.p, vcrsp, vqmul,
/// vmmul, vtfm et vhtfm. Le reste par `exec`.
pub fn exec_dot(s: &mut Regs, op: u32) {
    let n = size(op);
    if s.pfx != 0 || n == 1 {
        return exec(s, op);
    }
    let (vd, vs, vt) = ((op & 127) as usize, ((op >> 8) & 127) as usize, ((op >> 16) & 127) as usize);
    const ONE: u32 = 0x3F80_0000;
    let get = |s: &Regs, v: usize, n: usize| -> [u32; 4] {
        let r = &VEC[n - 1][v];
        let mut o = [0; 4];
        for i in 0..n {
            o[i] = s.v[(r[i] & 127) as usize];
        }
        o
    };
    let d1 = reg(vd) & 127;
    match op >> 26 {
        25 => match (op >> 23) & 7 {
            1 => {
                let (a, b) = (get(s, vs, n), get(s, vt, n));
                s.v[d1] = dot_fast(&a, &b, n);
            }
            4 => {
                let (mut a, b) = (get(s, vs, n), get(s, vt, n));
                a[n - 1] = ONE;
                s.v[d1] = dot_fast(&a, &b, n);
            }
            _ => exec(s, op),
        },
        52 if (op >> 21) & 31 == 2 => {
            let a = get(s, vs, n);
            let c = match ((op >> 16) & 31, n) {
                (6, _) => ONE,
                (7, 2) => 0x3F00_0000,
                (7, 3) => 0x3EAA_AAAB,
                (7, _) => 0x3E80_0000,
                _ => return exec(s, op),
            };
            s.v[d1] = dot_fast(&a, &[c; 4], n);
        }
        60 => match (op >> 21) & 31 {
            0..=3 => {
                let (ms, mt, md) = (&MTX[n - 2][vs], &MTX[n - 2][vt], &MTX[n - 2][vd]);
                let mut o = [[0u32; 4]; 4];
                let mut a = [[0u32; 4]; 4];
                for i in 0..n {
                    for k in 0..n {
                        a[i][k] = s.v[(ms[i][k] & 127) as usize];
                    }
                }
                for j in 0..n {
                    let mut b = [0u32; 4];
                    for k in 0..n {
                        b[k] = s.v[(mt[j][k] & 127) as usize];
                    }
                    for i in 0..n {
                        o[j][i] = dot_fast(&a[i], &b, n);
                    }
                }
                for j in 0..n {
                    for i in 0..n {
                        s.v[(md[j][i] & 127) as usize] = o[j][i];
                    }
                }
            }
            k @ 4..=15 => {
                let side = (k >> 2) as usize + 1;
                if n > side {
                    return exec(s, op);
                }
                let m = &MTX[side - 2][vs];
                let mut t = get(s, vt, n);
                if n < side {
                    t[side - 1] = ONE;
                }
                let mut o = [0u32; 4];
                for i in 0..side {
                    let mut a = [0u32; 4];
                    for k in 0..side {
                        a[k] = s.v[(m[i][k] & 127) as usize];
                    }
                    o[i] = dot_fast(&a, &t, side);
                }
                let d = &VEC[side - 1][vd];
                for i in 0..side {
                    s.v[(d[i] & 127) as usize] = o[i];
                }
            }
            20..=23 if n == 4 => {
                let (a, b) = (get(s, vs, 4), get(s, vt, 4));
                const N: u32 = 0x8000_0000;
                let o = [
                    dot_fast(&[a[0], a[1], a[2] ^ N, a[3]], &[b[3], b[2], b[1], b[0]], 4),
                    dot_fast(&[a[0] ^ N, a[1], a[2], a[3]], &[b[2], b[3], b[0], b[1]], 4),
                    dot_fast(&[a[0], a[1] ^ N, a[2], a[3]], &[b[1], b[0], b[3], b[2]], 4),
                    dot_fast(&[a[0] ^ N, a[1] ^ N, a[2] ^ N, a[3]], &b, 4),
                ];
                let d = &VEC[3][vd];
                for i in 0..4 {
                    s.v[(d[i] & 127) as usize] = o[i];
                }
            }
            20..=23 if n == 3 => {
                // Voies écrites de la dernière à la première, sources relues à chacune.
                let d = &VEC[2][vd];
                for i in [2usize, 1, 0] {
                    let (a, b) = (get(s, vs, 3), get(s, vt, 3));
                    let (x, y) = [(1, 2), (2, 0), (0, 1)][i];
                    s.v[(d[i] & 127) as usize] = dot_fast(&[a[x], a[y] ^ 0x8000_0000, 0, 0], &[b[y], b[x], 0, 0], 2);
                }
            }
            _ => exec(s, op),
        },
        _ => exec(s, op),
    }
}
