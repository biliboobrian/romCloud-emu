//! Fonctions transcendantes du x87 (FSIN, FCOS, FPTAN, FPATAN, F2XM1, FYL2X, FYL2XP1), calculées en
//! double-double (~104 bits) puis arrondies à 64 bits : l'erreur reste sous une unité du dernier rang. Le
//! processeur réel n'est exact qu'à une unité près ; les derniers bits peuvent donc différer des siens.
use super::soft::*;

#[derive(Clone, Copy, Debug)]
pub struct Dd {
    h: f64,
    l: f64,
}

fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd { h: s, l: (a - (s - bb)) + (b - bb) }
}
fn quick(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd { h: s, l: b - (s - a) }
}
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let split = |x: f64| {
        let t = 134217729.0 * x;
        let h = t - (t - x);
        (h, x - h)
    };
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    Dd { h: p, l: ((ah * bh - p) + ah * bl + al * bh) + al * bl }
}
const fn dd(h: f64, l: f64) -> Dd {
    Dd { h, l }
}
impl std::ops::Add for Dd {
    type Output = Dd;
    fn add(self, o: Dd) -> Dd {
        let s = two_sum(self.h, o.h);
        let t = two_sum(self.l, o.l);
        let q = quick(s.h, s.l + t.h);
        quick(q.h, q.l + t.l)
    }
}
impl std::ops::Neg for Dd {
    type Output = Dd;
    fn neg(self) -> Dd {
        Dd { h: -self.h, l: -self.l }
    }
}
impl std::ops::Sub for Dd {
    type Output = Dd;
    fn sub(self, o: Dd) -> Dd {
        self + -o
    }
}
impl std::ops::Mul for Dd {
    type Output = Dd;
    fn mul(self, o: Dd) -> Dd {
        let p = two_prod(self.h, o.h);
        quick(p.h, p.l + (self.h * o.l + self.l * o.h))
    }
}
impl std::ops::Div for Dd {
    type Output = Dd;
    fn div(self, o: Dd) -> Dd {
        let q1 = self.h / o.h;
        let r = self - o * dd(q1, 0.0);
        let q2 = r.h / o.h;
        let r = r - o * dd(q2, 0.0);
        let q3 = r.h / o.h;
        let q = quick(q1, q2);
        q + dd(q3, 0.0)
    }
}

const ONE_D: Dd = dd(1.0, 0.0);
const LN2: Dd = dd(0.6931471805599453, 2.319046813846299e-17);
const INV_LN2: Dd = dd(1.4426950408889634, 2.0355273740931033e-17);

/// Mantisse (dans [1, 2)) en double-double et exposant d'une valeur finie non nulle.
fn split(a: F80) -> (Dd, i32) {
    let (e, m) = a.norm();
    let h = (m >> 32) as f64 * (0.5f64).powi(31);
    let l = (m & 0xFFFF_FFFF) as f64 * (0.5f64).powi(63);
    let d = quick(h, l);
    (if a.sign() { -d } else { d }, e - 16383)
}
fn ldexp(v: Dd, e: i32) -> Dd {
    let p = (2.0f64).powi(e);
    dd(v.h * p, v.l * p)
}
/// Arrondit v × 2^e au format étendu (64 bits), toujours inexact.
fn pack(v: Dd, e: i32, env: &mut Env) -> F80 {
    if v.h == 0.0 {
        return F80::zero(false);
    }
    let sign = v.h < 0.0;
    let v = if sign { -v } else { v };
    // Somme exacte sur 128 bits : h (53 bits) + l.
    let hb = v.h.to_bits();
    let he = (hb >> 52 & 0x7FF) as i32 - 1023;
    let hm = (hb & ((1 << 52) - 1)) | 1 << 52;
    let mut acc = (hm as u128) << 74;
    if v.l != 0.0 {
        let lb = v.l.to_bits();
        let le = (lb >> 52 & 0x7FF) as i32 - 1023;
        let lm = (lb & ((1 << 52) - 1)) | 1 << 52;
        let sh = he - le;
        let t = if sh < 127 { ((lm as u128) << 74) >> sh } else { 0 };
        if lb >> 63 != 0 {
            acc -= t;
        } else {
            acc += t;
        }
    }
    acc |= 1;
    let lz = acc.leading_zeros();
    let mut x = *env;
    x.prec = 64;
    let r = round80(sign, he + e + 16383 + 1 - lz as i32, acc << lz, &mut x);
    env.flags |= x.flags | PE;
    env.up = x.up;
    r
}

fn inv(n: u32) -> Dd {
    ONE_D / dd(n as f64, 0.0)
}

/// sin et cos de r, |r| ≤ π/4.
fn sincos_small(r: Dd) -> (Dd, Dd) {
    let x2 = r * r;
    let mut term = r;
    let mut s = r;
    let mut n = 1;
    while n < 40 {
        term = -(term * x2 / dd(((n + 1) * (n + 2)) as f64, 0.0));
        s = s + term;
        n += 2;
        if term.h.abs() < s.h.abs() * 1e-33 {
            break;
        }
    }
    let mut term = ONE_D;
    let mut c = ONE_D;
    let mut n = 0;
    while n < 40 {
        term = -(term * x2 / dd(((n + 1) * (n + 2)) as f64, 0.0));
        c = c + term;
        n += 2;
        if term.h.abs() < 1e-33 {
            break;
        }
    }
    (s, c)
}

/// π/2 sur 66 bits, comme le processeur : P × 2^-67.
const P: u128 = 0xC_90FD_AA22_168C_234C;

/// Réduction modulo π/2 : (quadrant, reste dans [−π/4, π/4]). Valeur finie, |a| < 2^63.
fn reduce(a: F80) -> (u32, Dd) {
    let (e, m) = a.norm();
    let x = e - 16383 - 63; // a = m × 2^x
    let sh = x + 67;
    let (q, r, scale): (u32, u128, i32);
    if sh <= 0 {
        // a < P·2^-67 ou proche : unités de 2^x.
        let n = (-sh) as u32;
        if n >= 59 {
            let (d, e) = split(a.abs());
            return (0, if a.sign() { -ldexp(d, e) } else { ldexp(d, e) });
        }
        let p = P << n;
        q = (m as u128 / p) as u32;
        r = m as u128 % p;
        scale = x;
        let half = p >> 1;
        return finish(a.sign(), q, r, half, p, scale);
    }
    let mut rr = m as u128 % P;
    let mut qq = m as u128 / P;
    let mut n = sh as u32;
    while n > 0 {
        let k = n.min(56);
        let t = rr << k;
        qq = (qq << k).wrapping_add(t / P);
        rr = t % P;
        n -= k;
    }
    q = (qq & 3) as u32;
    r = rr;
    finish(a.sign(), q, r, P >> 1, P, -67)
}
fn finish(sign: bool, q: u32, r: u128, half: u128, p: u128, scale: i32) -> (u32, Dd) {
    let (neg, r, q) = if r > half { (true, p - r, q + 1) } else { (false, r, q) };
    let mut d = u128_dd(r);
    d = ldexp(d, scale);
    if neg {
        d = -d;
    }
    if sign {
        (q.wrapping_neg() & 3, -d)
    } else {
        (q & 3, d)
    }
}
fn u128_dd(r: u128) -> Dd {
    let hi = (r >> 96) as f64 * (2.0f64).powi(96);
    let a = (r >> 48 & 0xFFFF_FFFF_FFFF) as f64 * (2.0f64).powi(48);
    let b = (r & 0xFFFF_FFFF_FFFF) as f64;
    let t = two_sum(a, b);
    dd(hi, 0.0) + t
}

pub enum Trig {
    /// Hors limites (|x| ≥ 2^63) : C2 = 1, rien ne change.
    Range,
    Value(F80),
}

fn trig_special(a: F80, env: &mut Env) -> Option<F80> {
    match a.class() {
        Class::Invalid | Class::Inf => {
            env.flags |= IE;
            Some(INDEF)
        }
        Class::SNan => {
            env.flags |= IE;
            Some(F80 { m: a.m | 1 << 62, e: a.e })
        }
        Class::QNan => Some(a),
        _ => None,
    }
}

pub fn sin(a: F80, env: &mut Env) -> Trig {
    if let Some(r) = trig_special(a, env) {
        return Trig::Value(r);
    }
    if a.class() == Class::Zero {
        return Trig::Value(a);
    }
    if a.class() == Class::Denormal {
        env.flags |= DE;
    }
    if a.exp() >= 16383 + 63 {
        return Trig::Range;
    }
    if a.exp() < 16383 - 40 {
        return Trig::Value(tiny(a, true, env));
    }
    let (q, r) = reduce(a);
    let (s, c) = sincos_small(r);
    let v = match q & 3 {
        0 => s,
        1 => c,
        2 => -s,
        _ => -c,
    };
    Trig::Value(pack(v, 0, env))
}

pub fn cos(a: F80, env: &mut Env) -> Trig {
    if let Some(r) = trig_special(a, env) {
        return Trig::Value(r);
    }
    if a.class() == Class::Zero {
        return Trig::Value(ONE);
    }
    if a.class() == Class::Denormal {
        env.flags |= DE;
    }
    if a.exp() >= 16383 + 63 {
        return Trig::Range;
    }
    if a.exp() < 16383 - 40 {
        // 1 moins un infiniment petit.
        let mut x = *env;
        x.prec = 64;
        let r = round80(false, 16382, !0u128, &mut x);
        env.flags |= PE;
        env.up = x.up;
        return Trig::Value(r);
    }
    let (q, r) = reduce(a);
    let (s, c) = sincos_small(r);
    let v = match q & 3 {
        0 => c,
        1 => -s,
        2 => -c,
        _ => s,
    };
    Trig::Value(pack(v, 0, env))
}

/// a (1 − ε) ou a (1 + ε) arrondi à 64 bits.
fn tiny(a: F80, less: bool, env: &mut Env) -> F80 {
    let (e, m) = a.norm();
    let v = (m as u128) << 64;
    let (v, e) = if less {
        let w = v - 1;
        let lz = w.leading_zeros();
        (w << lz | if lz > 0 { 1 } else { 0 }, e - lz as i32)
    } else {
        (v | 1, e)
    };
    let mut x = *env;
    x.prec = 64;
    let r = round80(a.sign(), e, v, &mut x);
    env.flags |= x.flags | PE;
    env.up = x.up;
    r
}

pub fn tan(a: F80, env: &mut Env) -> Trig {
    if let Some(r) = trig_special(a, env) {
        return Trig::Value(r);
    }
    if a.class() == Class::Zero {
        return Trig::Value(a);
    }
    if a.class() == Class::Denormal {
        env.flags |= DE;
    }
    if a.exp() >= 16383 + 63 {
        return Trig::Range;
    }
    if a.exp() < 16383 - 40 {
        return Trig::Value(tiny(a, false, env));
    }
    let (q, r) = reduce(a);
    let (s, c) = sincos_small(r);
    let v = if q & 1 == 0 { s / c } else { -(c / s) };
    Trig::Value(pack(v, 0, env))
}

const PI: Dd = dd(std::f64::consts::PI, 1.2246467991473532e-16);

fn nan_of(a: F80, b: F80, env: &mut Env) -> Option<F80> {
    use Class::*;
    if !matches!(a.class(), QNan | SNan | Invalid) && !matches!(b.class(), QNan | SNan | Invalid) {
        return None;
    }
    // Même règle que les opérations ordinaires.
    Some(add(a, b, env))
}

/// FPATAN : arc tangente de y / x, dans le bon quadrant.
pub fn atan2(y: F80, x: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan_of(y, x, env) {
        return n;
    }
    let (cy, cx) = (y.class(), x.class());
    let (sy, sx) = (y.sign(), x.sign());
    let signed = |v: Dd, env: &mut Env| pack(if sy { -v } else { v }, 0, env);
    let half_pi = dd(PI.h / 2.0, PI.l / 2.0);
    if cx == Class::Denormal || cy == Class::Denormal {
        env.flags |= DE;
    }
    if cy == Class::Zero {
        return if sx { signed(PI, env) } else { F80::zero(sy) };
    }
    if cy == Class::Inf {
        return if cx != Class::Inf {
            signed(half_pi, env)
        } else if sx {
            signed(dd(half_pi.h, half_pi.l) + ldexp(half_pi, -1), env)
        } else {
            signed(ldexp(half_pi, -1), env)
        };
    }
    if cx == Class::Inf {
        return if sx { signed(PI, env) } else { F80::zero(sy) };
    }
    if cx == Class::Zero {
        return signed(half_pi, env);
    }
    let ((dy, ey), (dx, ex)) = (split(y.abs()), split(x.abs()));
    let diff = ey - ex;
    if diff > 70 {
        return signed(half_pi, env);
    }
    if diff < -70 {
        if sx {
            return signed(PI, env);
        }
        // Arc tangente d'un petit rapport : le rapport lui-même.
        let mut e = Env { rc: 3, prec: 64, masks: 0x3F, flags: 0, up: false };
        let q = div(y, x, &mut e);
        if e.flags & UE != 0 || q.exp() == 0 {
            let mut e = *env;
            e.prec = 64;
            let r = div(y, x, &mut e);
            env.flags |= e.flags | PE;
            env.up = e.up;
            return r;
        }
        return if e.flags & PE != 0 { pack(if sy { -(dy / dx) } else { dy / dx }, diff, env) } else { tiny(q, true, env) };
    }
    // Deux pas : estimation double, puis correction par sin/cos double-double.
    let (yy, xx) = if diff >= 0 { (dy, ldexp(dx, -diff)) } else { (ldexp(dy, diff), dx) };
    let t0 = yy.h.atan2(xx.h);
    let r: Dd;
    if t0 < std::f64::consts::FRAC_PI_4 {
        r = dd(t0, 0.0);
        let (s, c) = sincos_small(r);
        let d = (yy * c - xx * s) / (xx * c + yy * s);
        let v = r + d;
        return signed(if sx { PI - v } else { v }, env);
    }
    // Complément : atan(y/x) = π/2 − atan(x/y).
    let u0 = xx.h.atan2(yy.h);
    r = dd(u0, 0.0);
    let (s, c) = sincos_small(r);
    let d = (xx * c - yy * s) / (yy * c + xx * s);
    let v = half_pi - (r + d);
    signed(if sx { PI - v } else { v }, env)
}

/// 2·atanh(s) = ln((1+s)/(1−s)), |s| ≤ 0,18.
fn ln_ratio(s: Dd) -> Dd {
    let s2 = s * s;
    let mut p = s;
    let mut sum = s;
    let mut n = 3;
    while n < 60 {
        p = p * s2;
        let t = p * inv(n);
        sum = sum + t;
        if t.h.abs() < sum.h.abs() * 1e-33 {
            break;
        }
        n += 2;
    }
    dd(sum.h * 2.0, sum.l * 2.0)
}

/// FYL2X : y × log2(x).
pub fn yl2x(x: F80, y: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan_of(x, y, env) {
        return n;
    }
    let (cx, cy) = (x.class(), y.class());
    let s = y.sign();
    if cx == Class::Zero {
        return match cy {
            Class::Zero => {
                env.flags |= IE;
                INDEF
            }
            Class::Inf => F80::inf(!s),
            _ => {
                env.flags |= ZE;
                F80::inf(!s)
            }
        };
    }
    if x.sign() {
        env.flags |= IE;
        return INDEF;
    }
    if cx == Class::Inf {
        if cy == Class::Zero {
            env.flags |= IE;
            return INDEF;
        }
        if cy == Class::Denormal {
            env.flags |= DE;
        }
        return F80::inf(s);
    }
    let one = compare(x, ONE, true, &mut Env::exact());
    if cy == Class::Inf {
        if cx == Class::Denormal {
            env.flags |= DE;
        }
        return match one {
            Cmp::Equal => {
                env.flags |= IE;
                INDEF
            }
            Cmp::Less => F80::inf(!s),
            _ => F80::inf(s),
        };
    }
    if cx == Class::Denormal || cy == Class::Denormal {
        env.flags |= DE;
    }
    if one == Cmp::Equal {
        return F80::zero(s);
    }
    if cy == Class::Zero {
        return F80::zero(s != (one == Cmp::Less));
    }
    let (mut m, mut k) = split(x);
    if m.h > std::f64::consts::SQRT_2 {
        m = ldexp(m, -1);
        k += 1;
    }
    // Puissance de deux : résultat exact k × y.
    if m.h == 1.0 && m.l == 0.0 {
        let mut e = *env;
        e.prec = 64;
        let r = mul(F80::from_i64(k as i64), y, &mut e);
        env.flags |= e.flags | PE;
        env.up = e.up;
        return r;
    }
    let l = ln_ratio((m - ONE_D) / (m + ONE_D)) * INV_LN2 + dd(k as f64, 0.0);
    let (dy, ey) = split(y);
    pack(l * dy, ey, env)
}

/// FYL2XP1 : y × log2(x + 1), |x| < 1 − √2/2.
pub fn yl2xp1(x: F80, y: F80, env: &mut Env) -> F80 {
    if let Some(n) = nan_of(x, y, env) {
        return n;
    }
    let (cx, cy) = (x.class(), y.class());
    let s = x.sign() != y.sign();
    if cx == Class::Inf {
        // −∞ invalide ; +∞ : infini du signe de y.
        if x.sign() || cy == Class::Zero {
            env.flags |= IE;
            return INDEF;
        }
        if cy == Class::Denormal {
            env.flags |= DE;
        }
        return F80::inf(y.sign());
    }
    if cy == Class::Inf {
        if cx == Class::Zero {
            env.flags |= IE;
            return INDEF;
        }
        if cx == Class::Denormal {
            env.flags |= DE;
        }
        return F80::inf(s);
    }
    if cx == Class::Denormal || cy == Class::Denormal {
        env.flags |= DE;
    }
    if cx == Class::Zero || cy == Class::Zero {
        return F80::zero(s);
    }
    let (dx, ex) = split(x);
    let (dy, ey) = split(y);
    if ex < -70 {
        return pack(dx * INV_LN2 * dy, ex + ey, env);
    }
    if ex >= 1 || (x.sign() && ex >= 0) {
        // Hors du domaine défini : valeur de log2(x + 1) si elle existe.
        let mut e = Env::exact();
        let t = add(x, ONE, &mut e);
        return yl2x(t, y, env);
    }
    let xx = ldexp(dx, ex);
    let l = if xx.h.abs() < 0.35 {
        ln_ratio(xx / (xx + dd(2.0, 0.0))) * INV_LN2
    } else {
        let mut m = xx + ONE_D;
        let mut k = 0;
        while m.h > std::f64::consts::SQRT_2 {
            m = ldexp(m, -1);
            k += 1;
        }
        while m.h < std::f64::consts::FRAC_1_SQRT_2 {
            m = ldexp(m, 1);
            k -= 1;
        }
        ln_ratio((m - ONE_D) / (m + ONE_D)) * INV_LN2 + dd(k as f64, 0.0)
    };
    pack(l * dy, ey, env)
}

/// F2XM1 : 2^x − 1, |x| ≤ 1.
pub fn f2xm1(a: F80, env: &mut Env) -> F80 {
    match a.class() {
        Class::Invalid => {
            env.flags |= IE;
            return INDEF;
        }
        Class::SNan => {
            env.flags |= IE;
            return F80 { m: a.m | 1 << 62, e: a.e };
        }
        Class::QNan | Class::Zero => return a,
        Class::Inf => return if a.sign() { ONE.neg() } else { a },
        Class::Denormal => env.flags |= DE,
        Class::Normal => {}
    }
    let (d, e) = split(a);
    if e >= 0 {
        // ±1 exacts ; au-delà, indéfini : valeur inchangée.
        if a.m == 1 << 63 && e == 0 {
            env.flags |= PE;
            return if a.sign() { F80 { m: 1 << 63, e: 0xBFFE } } else { ONE };
        }
        return a;
    }
    if e < -70 {
        return pack(d * LN2, e, env);
    }
    let t = ldexp(d, e) * LN2;
    let h = ldexp(t, -1);
    let mut term = h;
    let mut s = h;
    for n in 2..30u32 {
        term = term * h / dd(n as f64, 0.0);
        s = s + term;
        if term.h.abs() < s.h.abs() * 1e-33 {
            break;
        }
    }
    // (e^h − 1)(e^h + 1)
    pack(s * (s + dd(2.0, 0.0)), 0, env)
}
