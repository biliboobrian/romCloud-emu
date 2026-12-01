//! Virgule flottante du PowerPC en entiers (sans la FPU de l'appareil) : un seul arrondi par opération, quatre
//! modes d'arrondi, FPSCR complet (drapeaux collants, FR, FI, FPRF, exceptions permises), tables de fres et frsqrte.
//! Référence du traducteur, et chemin lent de celui-ci (NaN, infinis, arrondis spéciaux).

pub const FX: u32 = 1 << 31;
pub const FEX: u32 = 1 << 30;
pub const VX: u32 = 1 << 29;
pub const OX: u32 = 1 << 28;
pub const UX: u32 = 1 << 27;
pub const ZX: u32 = 1 << 26;
pub const XX: u32 = 1 << 25;
pub const VXSNAN: u32 = 1 << 24;
pub const VXISI: u32 = 1 << 23;
pub const VXIDI: u32 = 1 << 22;
pub const VXZDZ: u32 = 1 << 21;
pub const VXIMZ: u32 = 1 << 20;
pub const VXVC: u32 = 1 << 19;
pub const FR: u32 = 1 << 18;
pub const FI: u32 = 1 << 17;
pub const VXSOFT: u32 = 1 << 10;
pub const VXSQRT: u32 = 1 << 9;
pub const VXCVI: u32 = 1 << 8;
pub const VE: u32 = 1 << 7;
pub const OE: u32 = 1 << 6;
pub const UE: u32 = 1 << 5;
pub const ZE: u32 = 1 << 4;
pub const XE: u32 = 1 << 3;
pub const NI: u32 = 1 << 2;
pub const VX_ALL: u32 = VXSNAN | VXISI | VXIDI | VXZDZ | VXIMZ | VXVC | VXSOFT | VXSQRT | VXCVI;
const STICKY: u32 = OX | UX | ZX | XX | VX_ALL;

pub const DNAN: u64 = 0x7FF8_0000_0000_0000;
const SIGN: u64 = 1 << 63;
const QUIET: u64 = 1 << 51;

pub fn is_nan(x: u64) -> bool {
    x & !SIGN > 0x7FF0_0000_0000_0000
}
pub fn is_snan(x: u64) -> bool {
    is_nan(x) && x & QUIET == 0
}
fn is_inf(x: u64) -> bool {
    x & !SIGN == 0x7FF0_0000_0000_0000
}
fn is_zero(x: u64) -> bool {
    x & !SIGN == 0
}

/// Bits VX et FEX d'après les autres.
pub fn summary(f: &mut u32) {
    *f &= !(VX | FEX);
    if *f & VX_ALL != 0 {
        *f |= VX;
    }
    if (*f >> 22 & *f & 0xF8) != 0 {
        *f |= FEX;
    }
}

/// Drapeaux levés (FX si l'un d'eux ne l'était pas).
pub fn raise(f: &mut u32, bits: u32) {
    if bits & STICKY & !*f != 0 {
        *f |= FX;
    }
    *f |= bits;
    summary(f);
}

/// Classe d'un résultat (champ FPRF, 5 bits) ; `single` : dénormalisé au sens de la simple précision.
pub fn class(x: u64, single: bool) -> u32 {
    let neg = x & SIGN != 0;
    let e = (x >> 52 & 0x7FF) as u32;
    let pick = |p, n| if neg { n } else { p };
    if is_nan(x) {
        0x11
    } else if e == 0x7FF {
        pick(0x05, 0x09)
    } else if is_zero(x) {
        pick(0x02, 0x12)
    } else if e == 0 || (single && e < 897) {
        pick(0x14, 0x18)
    } else {
        pick(0x04, 0x08)
    }
}
pub fn set_fprf(f: &mut u32, x: u64, single: bool) {
    *f = *f & !0x1_F000 | class(x, single) << 12;
}

/// Valeur non nulle : (signe, exposant e, mantisse m) tels que |x| = m × 2^e, m sur 53 bits (bit 52 à 1).
fn unpack(x: u64) -> (bool, i32, u64) {
    let s = x & SIGN != 0;
    let e = (x >> 52 & 0x7FF) as i32;
    let m = x & 0xF_FFFF_FFFF_FFFF;
    if e == 0 {
        let sh = m.leading_zeros() as i32 - 11;
        (s, -1074 - sh, m << sh)
    } else {
        (s, e - 1075, m | 1 << 52)
    }
}

/// Assemble m × 2^e (exact, m < 2^53) en double.
fn pack(s: bool, m: u64, e: i32) -> u64 {
    let sg = if s { SIGN } else { 0 };
    if m == 0 {
        return sg;
    }
    let top = 63 - m.leading_zeros() as i32;
    let ex = e + top;
    if ex >= -1022 {
        sg | ((ex + 1023) as u64) << 52 | (m << (52 - top)) & 0xF_FFFF_FFFF_FFFF
    } else {
        // Dénormalisé double : unité 2^-1074.
        sg | if e >= -1074 { m << (e + 1074) } else { m >> (-1074 - e) }
    }
}

/// Décalage à droite, bits perdus gardés dans le bit 0.
fn jam(m: u128, n: u32) -> u128 {
    if n == 0 {
        m
    } else if n > 127 {
        (m != 0) as u128
    } else {
        m >> n | (m << (128 - n) != 0) as u128
    }
}

fn round_up(rn: u32, s: bool, odd: bool, rem: u128, half: u128) -> bool {
    match rn {
        0 => rem > half || (rem == half && odd),
        1 => false,
        2 => rem != 0 && !s,
        _ => rem != 0 && s,
    }
}

/// Arrondit m × 2^e (bit 0 de m collant) ; met à jour FR, FI et les drapeaux. Rend le double.
fn round(f: &mut u32, s: bool, e: i32, m: u128, single: bool) -> u64 {
    let (p, emin, emax, adj) = if single { (24u32, -126, 127, 192) } else { (53, -1022, 1023, 1536) };
    *f &= !(FR | FI);
    let lz = m.leading_zeros();
    let mut m = m << lz;
    let mut ex = e + 127 - lz as i32;
    let tiny = ex < emin;
    let rn = *f & 3;
    if tiny && *f & UE == 0 {
        if *f & NI != 0 {
            raise(f, UX | XX);
            *f |= FI;
            return if s { SIGN } else { 0 };
        }
        m = jam(m, (emin - ex) as u32);
        ex = emin;
    } else if tiny {
        ex += adj;
    }
    let sh = 128 - p;
    let mut k = (m >> sh) as u64;
    let rem = m & ((1u128 << sh) - 1);
    let up = round_up(rn, s, k & 1 != 0, rem, 1u128 << (sh - 1));
    k += up as u64;
    if k >> p != 0 {
        k >>= 1;
        ex += 1;
    }
    let inexact = rem != 0;
    let mut flags = 0;
    if inexact {
        flags |= XX;
        *f |= FI;
        if up {
            *f |= FR;
        }
    }
    if tiny && (*f & UE != 0 || inexact) {
        flags |= UX;
    }
    if ex > emax {
        flags |= OX;
        if *f & OE != 0 {
            ex -= adj;
        } else {
            flags |= XX;
            *f |= FI;
            raise(f, flags);
            let to_inf = match rn {
                0 => true,
                1 => false,
                2 => !s,
                _ => s,
            };
            let sg = if s { SIGN } else { 0 };
            // FR : arrondi de la mantisse seule (vecteurs relevés sur la machine).
            if to_inf {
                return sg | 0x7FF0_0000_0000_0000;
            }
            return sg | if single { 0x47EF_FFFF_E000_0000 } else { 0x7FEF_FFFF_FFFF_FFFF };
        }
    }
    raise(f, flags);
    pack(s, k, ex - (p as i32 - 1))
}

/// Opération invalide : drapeaux levés, NaN par défaut, ou rien si VE.
fn invalid(f: &mut u32, bits: u32, r: u64) -> Option<u64> {
    *f &= !(FR | FI);
    raise(f, bits);
    if *f & VE != 0 {
        None
    } else {
        Some(r)
    }
}

/// NaN parmi les opérandes (dans l'ordre de priorité) : résultat silencieux. None : aucun NaN.
fn nans(f: &mut u32, ops: &[u64], single: bool) -> Option<Option<u64>> {
    let n = *ops.iter().find(|x| is_nan(**x))?;
    let mut r = n | QUIET;
    if single {
        r &= !0x1FFF_FFFF;
    }
    Some(if ops.iter().any(|x| is_snan(*x)) {
        invalid(f, VXSNAN, r)
    } else {
        *f &= !(FR | FI);
        Some(r)
    })
}

/// Mantisse de C ramenée à 25 bits (multiplications en simple précision).
pub fn force25(d: u64) -> u64 {
    let e = d & 0x7FF0_0000_0000_0000;
    let m = d & 0xF_FFFF_FFFF_FFFF;
    if e == 0 && m != 0 {
        let sh = 52 - (63 - m.leading_zeros());
        let keep = 0xFFFF_FFFF_F800_0000u64;
        let k = ((keep as i64) >> sh) as u64;
        let r = 0x800_0000u64 >> sh;
        (d & k).wrapping_add(d & r)
    } else {
        (d & 0xFFFF_FFFF_F800_0000).wrapping_add(d & 0x800_0000)
    }
}

/// a × c + b (fusionné) ; `mul_only` : b ignoré. Sans FPRF. None : résultat non écrit.
#[allow(clippy::too_many_arguments)]
fn muladd(f: &mut u32, a: u64, c: u64, b: u64, sub: bool, mul_only: bool, single: bool) -> Option<u64> {
    let n = if mul_only { nans(f, &[a, c], single) } else { nans(f, &[a, b, c], single) };
    if let Some(r) = n {
        return r;
    }
    if (is_inf(a) && is_zero(c)) || (is_zero(a) && is_inf(c)) {
        return invalid(f, VXIMZ, DNAN);
    }
    let c = if single { force25(c) } else { c };
    let sp = (a ^ c) & SIGN;
    let b = if sub { b ^ SIGN } else { b };
    if is_inf(a) || is_inf(c) {
        if !mul_only && is_inf(b) && (b & SIGN) != sp {
            return invalid(f, VXISI, DNAN);
        }
        *f &= !(FR | FI);
        return Some(sp | 0x7FF0_0000_0000_0000);
    }
    if !mul_only && is_inf(b) {
        *f &= !(FR | FI);
        return Some(b);
    }
    let pz = is_zero(a) || is_zero(c);
    if mul_only {
        if pz {
            *f &= !(FR | FI);
            return Some(sp);
        }
        let ((_, ea, ma), (_, ec, mc)) = (unpack(a), unpack(c));
        return Some(round(f, sp != 0, ea + ec, ma as u128 * mc as u128, single));
    }
    if pz && is_zero(b) {
        *f &= !(FR | FI);
        return Some(if sp == b & SIGN {
            sp
        } else if *f & 3 == 3 {
            SIGN
        } else {
            0
        });
    }
    if pz {
        let (s, e, m) = unpack(b);
        return Some(round(f, s, e, m as u128, single));
    }
    let ((_, ea, ma), (_, ec, mc)) = (unpack(a), unpack(c));
    let (mut e1, mut m1) = (ea + ec, ma as u128 * mc as u128);
    let s1 = sp != 0;
    if is_zero(b) {
        return Some(round(f, s1, e1, m1, single));
    }
    let (s2, mut e2, m2) = unpack(b);
    let mut m2 = m2 as u128;
    // Bits de tête en 125, puis alignement du plus petit.
    let l1 = m1.leading_zeros() - 2;
    m1 <<= l1;
    e1 -= l1 as i32;
    let l2 = m2.leading_zeros() - 2;
    m2 <<= l2;
    e2 -= l2 as i32;
    let e = e1.max(e2);
    m1 = jam(m1, (e - e1).min(200) as u32);
    m2 = jam(m2, (e - e2).min(200) as u32);
    let (s, m) = if s1 == s2 {
        (s1, m1 + m2)
    } else if m1 >= m2 {
        (s1, m1 - m2)
    } else {
        (s2, m2 - m1)
    };
    if m == 0 {
        *f &= !(FR | FI);
        return Some(if *f & 3 == 3 { SIGN } else { 0 });
    }
    Some(round(f, s, e, m, single))
}

const ONE: u64 = 0x3FF0_0000_0000_0000;

pub fn add(f: &mut u32, a: u64, b: u64, sub: bool, single: bool) -> Option<u64> {
    muladd(f, a, ONE, b, sub, false, single)
}
pub fn mul(f: &mut u32, a: u64, c: u64, single: bool) -> Option<u64> {
    muladd(f, a, c, 0, false, true, single)
}
/// `sub` : − b ; `neg` : résultat opposé (sauf NaN).
pub fn madd(f: &mut u32, a: u64, c: u64, b: u64, sub: bool, neg: bool, single: bool) -> Option<u64> {
    match muladd(f, a, c, b, sub, false, single) {
        Some(r) if neg && !is_nan(r) => Some(r ^ SIGN),
        r => r,
    }
}
pub fn div(f: &mut u32, a: u64, b: u64, single: bool) -> Option<u64> {
    if let Some(r) = nans(f, &[a, b], single) {
        return r;
    }
    let s = (a ^ b) & SIGN;
    if is_inf(a) {
        if is_inf(b) {
            return invalid(f, VXIDI, DNAN);
        }
        *f &= !(FR | FI);
        return Some(s | 0x7FF0_0000_0000_0000);
    }
    if is_zero(b) {
        if is_zero(a) {
            return invalid(f, VXZDZ, DNAN);
        }
        *f &= !(FR | FI);
        raise(f, ZX);
        return if *f & ZE != 0 { None } else { Some(s | 0x7FF0_0000_0000_0000) };
    }
    if is_inf(b) || is_zero(a) {
        *f &= !(FR | FI);
        return Some(s);
    }
    let ((_, ea, ma), (_, eb, mb)) = (unpack(a), unpack(b));
    let n = (ma as u128) << 74;
    let (q, r) = (n / mb as u128, n % mb as u128);
    Some(round(f, s != 0, ea - eb - 74 - 1, q << 1 | (r != 0) as u128, single))
}

/// frsp (arrondi à la simple précision).
pub fn rsp(f: &mut u32, b: u64) -> Option<u64> {
    if let Some(r) = nans(f, &[b], true) {
        return r;
    }
    if is_inf(b) || is_zero(b) {
        *f &= !(FR | FI);
        return Some(b);
    }
    let (s, e, m) = unpack(b);
    Some(round(f, s, e, m as u128, true))
}

/// fctiw, fctiwz. None : résultat non écrit.
pub fn ctiw(f: &mut u32, b: u64, rn: u32) -> Option<u64> {
    let hi = 0xFFF8_0000_0000_0000u64;
    if is_nan(b) {
        let x = VXCVI | if is_snan(b) { VXSNAN } else { 0 };
        return invalid(f, x, hi | 0x8000_0000);
    }
    let s = b & SIGN != 0;
    let sat = hi | if s { 0x8000_0000 } else { 0x7FFF_FFFF };
    if is_inf(b) {
        return invalid(f, VXCVI, sat);
    }
    if is_zero(b) {
        *f &= !(FR | FI);
        return Some(hi | (s as u64) << 32);
    }
    let (_, e, m) = unpack(b);
    if e > 10 {
        return invalid(f, VXCVI, sat);
    }
    // m × 2^e en 64.64.
    let fx = if e >= 0 { (m as u128) << (64 + e).min(74) } else { jam((m as u128) << 64, (-e) as u32) };
    let (int, rem) = ((fx >> 64) as u64, fx & (u64::MAX as u128));
    let up = round_up(rn, s, int & 1 != 0, rem, 1u128 << 63);
    let v = int + up as u64;
    if v > if s { 0x8000_0000 } else { 0x7FFF_FFFF } {
        return invalid(f, VXCVI, sat);
    }
    *f &= !(FR | FI);
    if rem != 0 {
        *f |= FI;
        if up {
            *f |= FR;
        }
        raise(f, XX);
    }
    let lo = if s { (v as u32).wrapping_neg() } else { v as u32 };
    Some(hi | lo as u64 | if v == 0 && s { 1 << 32 } else { 0 })
}

/// Comparaison : champ CR (LT 8, GT 4, EQ 2, non ordonné 1) ; drapeaux et FPCC mis à jour.
pub fn compare(f: &mut u32, a: u64, b: u64, ordered: bool) -> u32 {
    let c = if is_nan(a) || is_nan(b) {
        let mut x = 0;
        if is_snan(a) || is_snan(b) {
            x |= VXSNAN;
            if ordered && *f & VE == 0 {
                x |= VXVC;
            }
        } else if ordered {
            x |= VXVC;
        }
        raise(f, x);
        1
    } else {
        let (x, y) = (f64::from_bits(a), f64::from_bits(b));
        if x < y {
            8
        } else if x > y {
            4
        } else {
            2
        }
    };
    *f = *f & !0xF000 | c << 12;
    c
}

static RSQRTE: [(i32, i32); 32] = [
    (0x1a7e800, -0x568), (0x17cb800, -0x4f3), (0x1552800, -0x48d), (0x130c000, -0x435),
    (0x10f2000, -0x3e7), (0x0eff000, -0x3a2), (0x0d2e000, -0x365), (0x0b7c000, -0x32e),
    (0x09e5000, -0x2fc), (0x0867000, -0x2d0), (0x06ff000, -0x2a8), (0x05ab800, -0x283),
    (0x046a000, -0x261), (0x0339800, -0x243), (0x0218800, -0x226), (0x0105800, -0x20b),
    (0x3ffa000, -0x7a4), (0x3c29000, -0x700), (0x38aa000, -0x670), (0x3572000, -0x5f2),
    (0x3279000, -0x584), (0x2fb7000, -0x524), (0x2d26000, -0x4cc), (0x2ac0000, -0x47e),
    (0x2881000, -0x43a), (0x2665000, -0x3fa), (0x2468000, -0x3c2), (0x2287000, -0x38e),
    (0x20c1000, -0x35e), (0x1f12000, -0x332), (0x1d79000, -0x30a), (0x1bf4000, -0x2e6),
];
static RES: [(i32, i32); 32] = [
    (0x7ff800, 0x3e1), (0x783800, 0x3a7), (0x70ea00, 0x371), (0x6a0800, 0x340), (0x638800, 0x313),
    (0x5d6200, 0x2ea), (0x579000, 0x2c4), (0x520800, 0x2a0), (0x4cc800, 0x27f), (0x47ca00, 0x261),
    (0x430800, 0x245), (0x3e8000, 0x22a), (0x3a2c00, 0x212), (0x360800, 0x1fb), (0x321400, 0x1e5),
    (0x2e4a00, 0x1d1), (0x2aa800, 0x1be), (0x272c00, 0x1ac), (0x23d600, 0x19b), (0x209e00, 0x18b),
    (0x1d8800, 0x17c), (0x1a9000, 0x16e), (0x17ae00, 0x15b), (0x14f800, 0x15b), (0x124400, 0x143),
    (0x0fbe00, 0x143), (0x0d3800, 0x12d), (0x0ade00, 0x12d), (0x088400, 0x11a), (0x065000, 0x11a),
    (0x041c00, 0x108), (0x020c00, 0x106),
];

/// frsqrte : estimation par table (interpolation linéaire entre 32 points).
pub fn rsqrte(f: &mut u32, b: u64) -> Option<u64> {
    if let Some(r) = nans(f, &[b], false) {
        return r;
    }
    *f &= !(FR | FI);
    let s = b & SIGN;
    if is_zero(b) {
        raise(f, ZX);
        return if *f & ZE != 0 { None } else { Some(s | 0x7FF0_0000_0000_0000) };
    }
    if s != 0 {
        return invalid(f, VXSQRT, DNAN);
    }
    if is_inf(b) {
        return Some(0);
    }
    let (_, e, m) = unpack(b);
    // Exposant biaisé (négatif ou nul pour un dénormalisé) et mantisse sans son bit de tête.
    let be = e + 1075;
    let m = m & 0xF_FFFF_FFFF_FFFF;
    let i = (((be & 1) as u64) << 52 | m) >> 37;
    let ne = 0x3FF - (be - 0x3FE + 1).div_euclid(2);
    let t = RSQRTE[(i / 2048) as usize];
    let r = (t.0 + t.1 * (i % 2048) as i32) as i64;
    Some((((ne as u64) & 0x7FF) << 52) | ((r << 26) as u64))
}

/// fres.
pub fn res(f: &mut u32, b: u64) -> Option<u64> {
    if let Some(r) = nans(f, &[b], false) {
        return r;
    }
    *f &= !(FR | FI);
    let s = b & SIGN;
    if is_zero(b) {
        raise(f, ZX);
        return if *f & ZE != 0 { None } else { Some(s | 0x7FF0_0000_0000_0000) };
    }
    if is_inf(b) {
        return Some(s);
    }
    let e = (b >> 52 & 0x7FF) as i64;
    if e < 895 {
        return Some(s | 0x47EF_FFFF_E000_0000);
    }
    if e >= 1149 {
        return Some(s);
    }
    let m = b & 0xF_FFFF_FFFF_FFFF;
    let i = (m >> 37) as i32;
    let t = RES[(i / 1024) as usize];
    let k = (t.0 - (t.1 * (i % 1024) + 1) / 2) as u64;
    Some(s | ((0x7FD - e) as u64) << 52 | k << 29)
}

/// lfs : simple → double sans arrondi (les NaN signalants le restent).
pub fn to_double(x: u32) -> u64 {
    let s = ((x >> 31) as u64) << 63;
    let e = x >> 23 & 0xFF;
    let m = (x & 0x7F_FFFF) as u64;
    if e == 0xFF {
        s | 0x7FF << 52 | m << 29
    } else if e == 0 {
        pack(s != 0, m, -149)
    } else {
        s | ((e + 896) as u64) << 52 | m << 29
    }
}
/// stfs : double → simple (dénormalisé par décalage, sans arrondi).
pub fn to_single(x: u64) -> u32 {
    let e = (x >> 52 & 0x7FF) as u32;
    if e > 896 || x & !SIGN == 0 {
        ((x >> 32) & 0xC000_0000) as u32 | ((x >> 29) & 0x3FFF_FFFF) as u32
    } else if e >= 874 {
        let m = (x & 0xF_FFFF_FFFF_FFFF) | 1 << 52;
        ((x >> 32) as u32 & 0x8000_0000) | (m >> (29 + 897 - e)) as u32
    } else {
        (x >> 32) as u32 & 0x8000_0000
    }
}
/// psq_st : comme stfs, dénormalisés ramenés à zéro.
pub fn to_single_ftz(x: u64) -> u32 {
    let e = (x >> 52 & 0x7FF) as u32;
    if e > 896 || x & !SIGN == 0 {
        ((x >> 32) & 0xC000_0000) as u32 | ((x >> 29) & 0x3FFF_FFFF) as u32
    } else {
        (x >> 32) as u32 & 0x8000_0000
    }
}
/// Simple précision dénormalisée ramenée à zéro (mode NI).
pub fn flush_single(f: u32, x: u64) -> u64 {
    if f & NI != 0 && (x >> 52 & 0x7FF) < 897 {
        x & SIGN
    } else {
        x
    }
}
