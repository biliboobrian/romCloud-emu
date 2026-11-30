//! Virgule flottante logicielle : format étendu de 80 bits du x87 (arithmétique exacte, arrondi à 24, 53 ou
//! 64 bits dans les quatre modes, drapeaux d'exception) ; sert aussi au SSE (arrondi à 24 bits).

pub const IE: u32 = 1;
pub const DE: u32 = 2;
pub const ZE: u32 = 4;
pub const OE: u32 = 8;
pub const UE: u32 = 0x10;
pub const PE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct F80 {
    pub m: u64,
    /// Signe (bit 15) et exposant biaisé de 16383.
    pub e: u16,
}

/// Réglages et drapeaux d'une opération.
#[derive(Clone, Copy, Debug, Default)]
pub struct Env {
    /// Arrondi : 0 au plus près, 1 vers −∞, 2 vers +∞, 3 vers 0.
    pub rc: u32,
    /// Bits de précision : 24, 53, 64.
    pub prec: u32,
    /// Exceptions masquées (bits IE…PE).
    pub masks: u32,
    pub flags: u32,
    /// Dernier arrondi vers l'extérieur (C1).
    pub up: bool,
}

impl Env {
    pub fn from_cw(cw: u32) -> Env {
        Env { rc: cw >> 10 & 3, prec: [24, 24, 53, 64][(cw >> 8 & 3) as usize], masks: cw & 0x3F, flags: 0, up: false }
    }
    pub fn exact() -> Env {
        Env { rc: 0, prec: 64, masks: 0x3F, flags: 0, up: false }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Zero,
    Denormal,
    Normal,
    Inf,
    QNan,
    SNan,
    /// Encodage refusé depuis le 387 (unnormal, pseudo-infini, pseudo-NaN).
    Invalid,
}

pub const ZERO: F80 = F80 { m: 0, e: 0 };
pub const ONE: F80 = F80 { m: 1 << 63, e: 0x3FFF };
pub const INDEF: F80 = F80 { m: 3 << 62, e: 0xFFFF };

impl F80 {
    pub fn sign(self) -> bool {
        self.e & 0x8000 != 0
    }
    pub fn exp(self) -> i32 {
        (self.e & 0x7FFF) as i32
    }
    pub fn zero(sign: bool) -> F80 {
        F80 { m: 0, e: (sign as u16) << 15 }
    }
    pub fn inf(sign: bool) -> F80 {
        F80 { m: 1 << 63, e: 0x7FFF | (sign as u16) << 15 }
    }
    pub fn neg(self) -> F80 {
        F80 { m: self.m, e: self.e ^ 0x8000 }
    }
    pub fn abs(self) -> F80 {
        F80 { m: self.m, e: self.e & 0x7FFF }
    }
    pub fn class(self) -> Class {
        let e = self.exp();
        if e == 0 {
            return if self.m == 0 { Class::Zero } else { Class::Denormal };
        }
        if self.m >> 63 == 0 {
            return Class::Invalid;
        }
        if e != 0x7FFF {
            Class::Normal
        } else if self.m << 1 == 0 {
            Class::Inf
        } else if self.m & (1 << 62) != 0 {
            Class::QNan
        } else {
            Class::SNan
        }
    }
    pub fn is_nan(self) -> bool {
        matches!(self.class(), Class::QNan | Class::SNan)
    }
    /// Mantisse normalisée et exposant (dénormaux compris) d'une valeur finie non nulle.
    pub fn norm(self) -> (i32, u64) {
        let mut e = self.exp();
        if e == 0 {
            e = 1;
        }
        let lz = self.m.leading_zeros();
        (e - lz as i32, self.m << lz)
    }
    pub fn from_i64(v: i64) -> F80 {
        if v == 0 {
            return ZERO;
        }
        let a = v.unsigned_abs();
        let lz = a.leading_zeros();
        F80 { m: a << lz, e: ((v < 0) as u16) << 15 | (16383 + 63 - lz) as u16 }
    }
    pub fn from_f64_raw(b: u64, env: &mut Env) -> F80 {
        let sign = (b >> 63) as u16;
        let e = (b >> 52 & 0x7FF) as i32;
        let f = b & ((1 << 52) - 1);
        match e {
            0 if f == 0 => F80 { m: 0, e: sign << 15 },
            0 => {
                env.flags |= DE;
                let lz = f.leading_zeros();
                F80 { m: f << lz, e: sign << 15 | (16383 - 1022 + 11 - lz as i32) as u16 }
            }
            0x7FF => {
                let mut m = 1 << 63 | f << 11;
                if f != 0 && f >> 51 == 0 {
                    env.flags |= IE;
                    m |= 1 << 62;
                }
                F80 { m, e: sign << 15 | 0x7FFF }
            }
            _ => F80 { m: 1 << 63 | f << 11, e: sign << 15 | (e - 1023 + 16383) as u16 },
        }
    }
    pub fn from_f32_raw(b: u32, env: &mut Env) -> F80 {
        let sign = (b >> 31) as u16;
        let e = (b >> 23 & 0xFF) as i32;
        let f = (b & 0x7F_FFFF) as u64;
        match e {
            0 if f == 0 => F80 { m: 0, e: sign << 15 },
            0 => {
                env.flags |= DE;
                let lz = f.leading_zeros();
                F80 { m: f << lz, e: sign << 15 | (16383 - 126 + 40 - lz as i32) as u16 }
            }
            0xFF => {
                let mut m = 1 << 63 | f << 40;
                if f != 0 && f >> 22 == 0 {
                    env.flags |= IE;
                    m |= 1 << 62;
                }
                F80 { m, e: sign << 15 | 0x7FFF }
            }
            _ => F80 { m: 1 << 63 | f << 40, e: sign << 15 | (e - 127 + 16383) as u16 },
        }
    }
    /// Valeur exactement représentable (nulle ou finie, dénormaux du double compris) en double.
    pub fn from_f64(v: f64) -> F80 {
        F80::from_f64_raw(v.to_bits(), &mut Env::exact())
    }
    /// Le double égal, s'il existe et n'est ni infini ni NaN ni dénormal.
    pub fn to_f64_exact(self) -> Option<f64> {
        let e = self.exp();
        if e == 0 && self.m == 0 {
            return Some(if self.sign() { -0.0 } else { 0.0 });
        }
        let d = e - 16383 + 1023;
        if self.m >> 63 == 0 || self.m & 0x7FF != 0 || d <= 0 || d >= 0x7FF {
            return None;
        }
        Some(f64::from_bits((self.sign() as u64) << 63 | (d as u64) << 52 | (self.m >> 11 & ((1 << 52) - 1))))
    }
}

/// Décide l'arrondi de `v` (128 bits) gardé sur `keep` bits hauts ; rend (valeur arrondie, débordement,
/// inexact, vers l'extérieur).
fn round_bits(sign: bool, v: u128, keep: u32, rc: u32) -> (u128, bool, bool, bool) {
    if keep == 0 {
        let inexact = v != 0;
        let up = match rc {
            0 => v > 1 << 127,
            1 => sign && inexact,
            2 => !sign && inexact,
            _ => false,
        };
        return (if up { 1 } else { 0 }, false, inexact, up);
    }
    let drop = 128 - keep;
    let mask = (1u128 << drop) - 1;
    let rem = v & mask;
    let half = 1u128 << (drop - 1);
    let inexact = rem != 0;
    let up = match rc {
        0 => rem > half || (rem == half && v >> drop & 1 != 0),
        1 => sign && inexact,
        2 => !sign && inexact,
        _ => false,
    };
    let mut r = v & !mask;
    let mut carry = false;
    if up {
        let (s, c) = r.overflowing_add(1 << drop);
        r = s;
        carry = c;
    }
    (r, carry, inexact, up)
}

fn shr_jam(v: u128, n: u32) -> u128 {
    if n == 0 {
        v
    } else if n >= 128 {
        (v != 0) as u128
    } else {
        v >> n | (v & ((1 << n) - 1) != 0) as u128
    }
}

/// Arrondit `v` (normalisé, bit 127 à 1) × 2^(exp − 16383) au format étendu.
pub fn round80(sign: bool, mut exp: i32, v: u128, env: &mut Env) -> F80 {
    let s = (sign as u16) << 15;
    if v == 0 {
        return F80 { m: 0, e: s };
    }
    if exp <= 0 {
        let (_, carry, _, _) = round_bits(sign, v, env.prec, env.rc);
        let tiny = exp < 0 || !carry;
        if tiny && env.masks & UE == 0 && exp + 24576 > 0 {
            // Sous-dépassement non masqué : exposant décalé de 24576.
            env.flags |= UE;
            exp += 24576;
        } else {
            let n = (1 - exp) as u32;
            let d = shr_jam(v, n);
            let (r, carry, inexact, up) = round_bits(sign, d, env.prec, env.rc);
            env.up = up;
            if inexact {
                env.flags |= PE;
                if tiny {
                    env.flags |= UE;
                }
            }
            debug_assert!(!carry);
            let m = (r >> 64) as u64;
            return F80 { m, e: s | (m >> 63) as u16 };
        }
    }
    let (mut r, carry, inexact, up) = round_bits(sign, v, env.prec, env.rc);
    if carry {
        r = 1 << 127;
        exp += 1;
    }
    if exp >= 0x7FFF {
        env.flags |= OE;
        if env.masks & OE == 0 && exp - 24576 < 0x7FFF {
            env.up = up;
            if inexact {
                env.flags |= PE;
            }
            return F80 { m: (r >> 64) as u64, e: s | (exp - 24576) as u16 };
        }
        env.flags |= PE;
        let to_inf = match env.rc {
            0 => true,
            1 => sign,
            2 => !sign,
            _ => false,
        };
        env.up = to_inf;
        return if to_inf { F80::inf(sign) } else { F80 { m: !0 << (64 - env.prec), e: s | 0x7FFE } };
    }
    env.up = up;
    if inexact {
        env.flags |= PE;
    }
    F80 { m: (r >> 64) as u64, e: s | exp as u16 }
}

fn quiet(a: F80) -> F80 {
    F80 { m: a.m | 1 << 62, e: a.e }
}

/// Résultat quand un opérande au moins est un NaN ou un encodage invalide ; None sinon.
fn nan2(a: F80, b: F80, env: &mut Env) -> Option<F80> {
    use Class::*;
    let (ca, cb) = (a.class(), b.class());
    if ca == Invalid || cb == Invalid {
        env.flags |= IE;
        return Some(INDEF);
    }
    let (na, nb) = (matches!(ca, QNan | SNan), matches!(cb, QNan | SNan));
    if !na && !nb {
        return None;
    }
    if ca == SNan || cb == SNan {
        env.flags |= IE;
    }
    Some(match (na, nb) {
        (true, false) => quiet(a),
        (false, true) => quiet(b),
        _ => {
            // SNaN et QNaN : le QNaN ; sinon la plus grande mantisse (à égalité, le positif).
            if ca == SNan && cb == QNan {
                b
            } else if ca == QNan && cb == SNan {
                a
            } else if a.m > b.m || (a.m == b.m && a.e < b.e) {
                quiet(a)
            } else {
                quiet(b)
            }
        }
    })
}

fn denorm_flag(a: F80, b: F80, env: &mut Env) {
    if a.class() == Class::Denormal || b.class() == Class::Denormal {
        env.flags |= DE;
    }
}

fn invalid(env: &mut Env) -> F80 {
    env.flags |= IE;
    INDEF
}

pub fn add(a: F80, b: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan2(a, b, env) {
        return n;
    }
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Inf || cb == Class::Inf {
        if ca == cb && a.sign() != b.sign() {
            return invalid(env);
        }
        denorm_flag(a, b, env);
        return if ca == Class::Inf { a } else { b };
    }
    denorm_flag(a, b, env);
    if ca == Class::Zero && cb == Class::Zero {
        return if a.sign() == b.sign() { a } else { F80::zero(env.rc == 1) };
    }
    if cb == Class::Zero {
        let (e, m) = a.norm();
        return round80(a.sign(), e, (m as u128) << 64, env);
    }
    if ca == Class::Zero {
        let (e, m) = b.norm();
        return round80(b.sign(), e, (m as u128) << 64, env);
    }
    let ((mut ea, ma), (mut eb, mb)) = (a.norm(), b.norm());
    let (mut x, mut y, mut sx, mut sy) = ((ma as u128) << 62, (mb as u128) << 62, a.sign(), b.sign());
    if ea < eb || (ea == eb && x < y) {
        std::mem::swap(&mut ea, &mut eb);
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut sx, &mut sy);
    }
    y = shr_jam(y, (ea - eb) as u32);
    let r = if sx == sy { x + y } else { x - y };
    if r == 0 {
        return F80::zero(env.rc == 1);
    }
    let lz = r.leading_zeros();
    round80(sx, ea + 2 - lz as i32, r << lz, env)
}

pub fn sub(a: F80, b: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan2(a, b, env) {
        return n;
    }
    add(a, b.neg(), env)
}

pub fn mul(a: F80, b: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan2(a, b, env) {
        return n;
    }
    let (ca, cb) = (a.class(), b.class());
    let s = a.sign() != b.sign();
    if ca == Class::Inf || cb == Class::Inf {
        if ca == Class::Zero || cb == Class::Zero {
            return invalid(env);
        }
        denorm_flag(a, b, env);
        return F80::inf(s);
    }
    denorm_flag(a, b, env);
    if ca == Class::Zero || cb == Class::Zero {
        return F80::zero(s);
    }
    let ((ea, ma), (eb, mb)) = (a.norm(), b.norm());
    let p = ma as u128 * mb as u128;
    let lz = p.leading_zeros();
    round80(s, ea + eb - 16383 + 1 - lz as i32, p << lz, env)
}

pub fn div(a: F80, b: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan2(a, b, env) {
        return n;
    }
    let (ca, cb) = (a.class(), b.class());
    let s = a.sign() != b.sign();
    if ca == Class::Inf {
        if cb == Class::Inf {
            return invalid(env);
        }
        denorm_flag(a, b, env);
        return F80::inf(s);
    }
    if cb == Class::Inf {
        denorm_flag(a, b, env);
        return F80::zero(s);
    }
    if cb == Class::Zero {
        if ca == Class::Zero {
            return invalid(env);
        }
        // Division par zéro signalée avant l'opérande dénormal.
        env.flags |= ZE;
        return F80::inf(s);
    }
    denorm_flag(a, b, env);
    if ca == Class::Zero {
        return F80::zero(s);
    }
    let ((ea, ma), (eb, mb)) = (a.norm(), b.norm());
    let (v, adj) = div_bits(ma, mb);
    round80(s, ea - eb + 16383 - adj, v, env)
}

/// Quotient normalisé sur 128 bits (dernier bit collant) et correction de l'exposant.
fn div_bits(ma: u64, mb: u64) -> (u128, i32) {
    let (n, adj) = if ma >= mb { ((ma as u128) << 63, 0) } else { ((ma as u128) << 64, 1) };
    let q = n / mb as u128;
    let r = n % mb as u128;
    let n2 = r << 64;
    let q2 = n2 / mb as u128;
    let r2 = n2 % mb as u128;
    (q << 64 | q2 | (r2 != 0) as u128, adj)
}

pub fn sqrt(a: F80, env: &mut Env) -> F80 {
    match a.class() {
        Class::Invalid => return invalid(env),
        Class::SNan => {
            env.flags |= IE;
            return quiet(a);
        }
        Class::QNan | Class::Zero => return a,
        _ => {}
    }
    if a.sign() {
        return invalid(env);
    }
    if a.class() == Class::Inf {
        return a;
    }
    if a.class() == Class::Denormal {
        env.flags |= DE;
    }
    let (e, m) = a.norm();
    let x = e - 16383;
    let n = if x & 1 == 0 { (m as u128) << 63 } else { (m as u128) << 64 };
    let r = n.isqrt();
    let rem = n - r * r;
    let lo: u128 = if rem == 0 {
        0
    } else if rem > r {
        3 << 62
    } else {
        1 << 62
    };
    round80(false, (x >> 1) + 16383, r << 64 | lo, env)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cmp {
    Less,
    Equal,
    Greater,
    Unordered,
}

/// Comparaison ; `quiet_ok` : un QNaN ne signale pas (FUCOM).
pub fn compare(a: F80, b: F80, quiet_ok: bool, env: &mut Env) -> Cmp {
    use Class::*;
    let (ca, cb) = (a.class(), b.class());
    if ca == Invalid || cb == Invalid || ca == SNan || cb == SNan {
        env.flags |= IE;
        return Cmp::Unordered;
    }
    if ca == QNan || cb == QNan {
        if !quiet_ok {
            env.flags |= IE;
        }
        return Cmp::Unordered;
    }
    denorm_flag(a, b, env);
    if ca == Zero && cb == Zero {
        return Cmp::Equal;
    }
    let (sa, sb) = (a.sign(), b.sign());
    if sa != sb {
        return if sa { Cmp::Less } else { Cmp::Greater };
    }
    let key = |x: F80, c: Class| -> (i32, u64) {
        match c {
            Zero => (-100_000, 0),
            Inf => (100_000, 0),
            _ => x.norm(),
        }
    };
    match key(a, ca).cmp(&key(b, cb)) {
        std::cmp::Ordering::Equal => Cmp::Equal,
        std::cmp::Ordering::Less if sa => Cmp::Greater,
        std::cmp::Ordering::Less => Cmp::Less,
        _ if sa => Cmp::Less,
        _ => Cmp::Greater,
    }
}

/// Conversion vers un format IEEE de `p` bits de mantisse et `eb` bits d'exposant ; rend ses bits.
pub fn to_ieee(a: F80, p: u32, eb: u32, env: &mut Env) -> u64 {
    let bias = (1i32 << (eb - 1)) - 1;
    let emax = (1i32 << eb) - 1;
    let sbit = (a.sign() as u64) << (p - 1 + eb);
    let inf = (emax as u64) << (p - 1);
    match a.class() {
        Class::Zero => return sbit,
        Class::Inf => return sbit | inf,
        Class::Invalid => {
            env.flags |= IE;
            return 1 << (p - 1 + eb) | inf | 1 << (p - 2);
        }
        Class::QNan | Class::SNan => {
            if a.class() == Class::SNan {
                env.flags |= IE;
            }
            return sbit | inf | 1 << (p - 2) | (a.m << 1) >> (64 - (p - 1));
        }
        _ => {}
    }
    let (e, m) = a.norm();
    let mut exp = e - 16383 + bias;
    let v = (m as u128) << 64;
    let s = a.sign();
    if exp <= 0 {
        let (_, carry, _, _) = round_bits(s, v, p, env.rc);
        let tiny = exp < 0 || !carry;
        let d = shr_jam(v, (1 - exp) as u32);
        let (r, carry, inexact, up) = round_bits(s, d, p, env.rc);
        debug_assert!(!carry);
        env.up = up;
        if inexact {
            env.flags |= PE;
        }
        if tiny && (inexact || env.masks & UE == 0) {
            env.flags |= UE;
        }
        // La retenue d'un dénormal vers le premier normal tombe naturellement dans l'exposant.
        return sbit | (r >> (128 - p)) as u64;
    }
    let (mut r, carry, inexact, up) = round_bits(s, v, p, env.rc);
    if carry {
        r = 1 << 127;
        exp += 1;
    }
    if exp >= emax {
        env.flags |= OE | PE;
        let to_inf = match env.rc {
            0 => true,
            1 => s,
            2 => !s,
            _ => false,
        };
        env.up = to_inf;
        return sbit | if to_inf { inf } else { inf - 1 };
    }
    env.up = up;
    if inexact {
        env.flags |= PE;
    }
    sbit | (exp as u64) << (p - 1) | ((r >> (128 - p)) as u64 & ((1 << (p - 1)) - 1))
}

pub fn to_f64(a: F80, env: &mut Env) -> u64 {
    to_ieee(a, 53, 11, env)
}
pub fn to_f32(a: F80, env: &mut Env) -> u32 {
    to_ieee(a, 24, 8, env) as u32
}

/// Partie entière arrondie selon le mode : (valeur absolue, inexact, vers l'extérieur) ; None : trop grand.
fn round_abs(a: F80, rc: u32) -> Option<(u64, bool, bool)> {
    let (e, m) = a.norm();
    let x = e - 16383;
    if x >= 64 {
        return None;
    }
    if x == 63 {
        return Some((m, false, false));
    }
    let v = (m as u128) << 64;
    let keep = x + 1;
    let s = a.sign();
    if keep <= 0 {
        let d = shr_jam(v, (-keep) as u32);
        let (r, _, inexact, up) = round_bits(s, d, 0, rc);
        return Some((r as u64, inexact, up));
    }
    let (r, carry, inexact, up) = round_bits(s, v, keep as u32, rc);
    let n = if carry { 1u128 << keep } else { r >> (128 - keep) };
    if n >> 64 != 0 {
        return None;
    }
    Some((n as u64, inexact, up))
}

/// Entier signé de `bits` bits (16, 32, 64) ; hors limites : IE et l'entier indéfini.
pub fn to_int(a: F80, bits: u32, env: &mut Env) -> i64 {
    let indef = i64::MIN >> (64 - bits);
    match a.class() {
        Class::Zero => return 0,
        Class::Inf | Class::QNan | Class::SNan | Class::Invalid => {
            env.flags |= IE;
            return indef;
        }
        _ => {}
    }
    match round_abs(a, env.rc) {
        Some((n, inexact, up)) => {
            let limit = 1u64 << (bits - 1);
            if n > limit || (n == limit && !a.sign()) {
                env.flags |= IE;
                return indef;
            }
            if inexact {
                env.flags |= PE;
                env.up = up;
            }
            if a.sign() {
                (n as i64).wrapping_neg()
            } else {
                n as i64
            }
        }
        None => {
            env.flags |= IE;
            indef
        }
    }
}

pub fn rndint(a: F80, env: &mut Env) -> F80 {
    match a.class() {
        Class::Zero | Class::Inf | Class::QNan => return a,
        Class::SNan => {
            env.flags |= IE;
            return quiet(a);
        }
        Class::Invalid => return invalid(env),
        Class::Denormal => env.flags |= DE,
        _ => {}
    }
    match round_abs(a, env.rc) {
        Some((n, inexact, up)) => {
            if inexact {
                env.flags |= PE;
                env.up = up;
            }
            let r = if n == 0 {
                ZERO
            } else {
                let lz = n.leading_zeros();
                F80 { m: n << lz, e: (16383 + 63 - lz) as u16 }
            };
            F80 { m: r.m, e: r.e | a.e & 0x8000 }
        }
        None => a,
    }
}

/// FPREM (tronqué) et FPREM1 (au plus près) : (reste, quotient modulo 8, réduction finie).
pub fn prem(a: F80, b: F80, nearest: bool, env: &mut Env) -> (F80, u32, bool) {
    if let Some(n) = nan2(a, b, env) {
        return (n, 0, true);
    }
    let (ca, cb) = (a.class(), b.class());
    if ca == Class::Inf || cb == Class::Zero {
        return (invalid(env), 0, true);
    }
    denorm_flag(a, b, env);
    if ca == Class::Zero {
        return (a, 0, true);
    }
    if cb == Class::Inf {
        let mut x = *env;
        x.prec = 64;
        let (e, m) = a.norm();
        let r = round80(a.sign(), e, (m as u128) << 64, &mut x);
        env.flags |= x.flags & UE;
        return (r, 0, true);
    }
    let ((ea, ma), (eb, mb)) = (a.norm(), b.norm());
    let d = ea - eb;
    let mut s = a.sign();
    if d >= 64 {
        // Réduction partielle de 32 à 63 bits.
        let n = (d & 31) | 32;
        let (r, _) = mod_shift(ma as u128 % mb as u128, n as u32, mb);
        let r = pack_rem(s, ea - n, r, d - n, eb, mb);
        return (r, 0, false);
    }
    // Reste entier : a = ma·2^d (unités de b).
    let (mut q, mut r, unit_e);
    if d >= 0 {
        let (x, y) = {
            let q0 = ma / mb;
            let r0 = ma % mb;
            let (r1, q1) = mod_shift(r0 as u128, d as u32, mb);
            (((q0 as u128) << d) + q1, r1)
        };
        q = x;
        r = y;
        unit_e = eb;
        if nearest {
            let twice = r << 1;
            if twice > mb as u128 || (twice == mb as u128 && q & 1 != 0) {
                r = mb as u128 - r;
                q += 1;
                s = !s;
            }
        }
    } else if d == -1 && nearest {
        // |a| < |b| ; au plus près, peut valoir a − b. Unités de 2^(ea).
        q = 0;
        r = ma as u128;
        unit_e = ea;
        let bb = (mb as u128) << 1;
        if (r << 1) > bb {
            r = bb - r;
            q = 1;
            s = !s;
        }
    } else {
        // Inchangé ; un dénormal garde son encodage normalisé.
        let mut x = *env;
        x.prec = 64;
        let r = round80(a.sign(), ea, (ma as u128) << 64, &mut x);
        env.flags |= x.flags & UE;
        return (r, 0, true);
    }
    if r == 0 {
        return (F80::zero(a.sign()), (q & 7) as u32, true);
    }
    let lz = (r as u64).leading_zeros();
    let mut x = *env;
    x.prec = 64;
    let res = round80(s, unit_e - lz as i32, (r << 64) << lz, &mut x);
    env.flags |= x.flags & UE;
    (res, (q & 7) as u32, true)
}

/// (r·2^n mod m, quotient) : n décalages d'un bit à la fois par paquets.
fn mod_shift(mut r: u128, mut n: u32, m: u64) -> (u128, u128) {
    let m = m as u128;
    let mut q = 0u128;
    while n > 0 {
        let k = n.min(63);
        r <<= k;
        q = q << k | r / m;
        r %= m;
        n -= k;
    }
    (r, q)
}

fn pack_rem(s: bool, _e: i32, r: u128, d: i32, eb: i32, _mb: u64) -> F80 {
    if r == 0 {
        return F80::zero(s);
    }
    let lz = (r as u64).leading_zeros();
    round80(s, eb + d - lz as i32, (r << 64) << lz, &mut Env::exact())
}

/// FSCALE : a × 2^trunc(b).
pub fn scale(a: F80, b: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan2(a, b, env) {
        return n;
    }
    let (ca, cb) = (a.class(), b.class());
    if cb == Class::Inf {
        if b.sign() {
            if ca == Class::Inf {
                return invalid(env);
            }
            denorm_flag(a, ONE, env);
            return F80::zero(a.sign());
        }
        if ca == Class::Zero {
            return invalid(env);
        }
        denorm_flag(a, ONE, env);
        return F80::inf(a.sign());
    }
    denorm_flag(a, b, env);
    if matches!(ca, Class::Zero | Class::Inf) {
        return a;
    }
    if cb == Class::Zero {
        let (e, m) = a.norm();
        let p = std::mem::replace(&mut env.prec, 64);
        let r = round80(a.sign(), e, (m as u128) << 64, env);
        env.prec = p;
        return r;
    }
    let (eb, mb) = b.norm();
    let x = eb - 16383;
    let n: i32 = if x < 0 {
        0
    } else if x > 16 {
        0x10000
    } else {
        (mb >> (63 - x)) as i32
    };
    let n = if b.sign() { -n } else { n };
    let (e, m) = a.norm();
    let p = std::mem::replace(&mut env.prec, 64);
    let r = round80(a.sign(), e + n, (m as u128) << 64, env);
    env.prec = p;
    r
}

/// FXTRACT : (exposant, mantisse).
pub fn xtract(a: F80, env: &mut Env) -> (F80, F80) {
    match a.class() {
        Class::Invalid => {
            env.flags |= IE;
            (INDEF, INDEF)
        }
        Class::SNan => {
            env.flags |= IE;
            (quiet(a), quiet(a))
        }
        Class::QNan => (a, a),
        Class::Inf => (F80::inf(false), a),
        Class::Zero => {
            env.flags |= ZE;
            (F80::inf(true), a)
        }
        c => {
            if c == Class::Denormal {
                env.flags |= DE;
            }
            let (e, m) = a.norm();
            (F80::from_i64((e - 16383) as i64), F80 { m, e: 0x3FFF | a.e & 0x8000 })
        }
    }
}

// Formes utiles au SSE (simple précision) : opérandes élargis exactement, arrondi unique.

/// Opération SSE sur des flottants de 32 bits ; `f` reçoit les opérandes étendus.
pub fn f32_round(v: F80, env: &mut Env) -> u32 {
    to_ieee(v, 24, 8, env) as u32
}

/// Valeur exacte (128 bits de mantisse) arrondie en simple précision : une seule fois.
pub fn add32(a: u32, b: u32, sub: bool, env: &mut Env) -> u32 {
    let x = F80::from_f32_raw(a, &mut Env::exact());
    let y = F80::from_f32_raw(b ^ (sub as u32) << 31, &mut Env::exact());
    // Somme exacte en 64 bits ? Non si les exposants diffèrent trop : arrondi « collant » vers zéro puis
    // bit bas forcé (arrondi impair), sans double arrondi.
    let mut e = Env { rc: 3, prec: 64, masks: 0x3F, flags: 0, up: false };
    let mut r = add(x, y, &mut e);
    if e.flags & PE != 0 {
        r.m |= 1;
    }
    if r.m == 0 {
        // Somme nulle : le signe dépend du mode d'arrondi.
        let mut e = Env { rc: env.rc, ..Env::exact() };
        r = add(x, y, &mut e);
    }
    f32_round(r, env)
}
pub fn mul32(a: u32, b: u32, env: &mut Env) -> u32 {
    let x = F80::from_f32_raw(a, &mut Env::exact());
    let y = F80::from_f32_raw(b, &mut Env::exact());
    let r = mul(x, y, &mut Env::exact()); // 48 bits : exact
    f32_round(r, env)
}
pub fn div32(a: u32, b: u32, env: &mut Env) -> u32 {
    let x = F80::from_f32_raw(a, &mut Env::exact());
    let y = F80::from_f32_raw(b, &mut Env::exact());
    let mut e = Env { rc: 3, prec: 64, masks: 0x3F, flags: 0, up: false };
    let mut r = div(x, y, &mut e);
    env.flags |= e.flags & (ZE | IE);
    if e.flags & PE != 0 {
        r.m |= 1;
    }
    f32_round(r, env)
}
pub fn sqrt32(a: u32, env: &mut Env) -> u32 {
    let x = F80::from_f32_raw(a, &mut Env::exact());
    let mut e = Env { rc: 3, prec: 64, masks: 0x3F, flags: 0, up: false };
    let mut r = sqrt(x, &mut e);
    env.flags |= e.flags & IE;
    if e.flags & PE != 0 {
        r.m |= 1;
    }
    f32_round(r, env)
}
