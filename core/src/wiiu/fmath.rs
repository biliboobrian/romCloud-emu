//! Fonctions transcendantes en additions, produits et divisions seulement : mêmes bits sur toutes les machines (celles
//! du système varient d'une bibliothèque à l'autre).
use std::f64::consts::{LN_2, PI};

/// Sinus et cosinus d'un angle ramené à ±π/4.
fn sc(x: f64) -> (f64, f64) {
    let k = (x / (PI / 2.0)).round_ties_even();
    let y = (x - k * 1.570_796_326_734_125_6) - k * 6.077_100_506_506_192e-11;
    let z = y * y;
    let (mut s, mut c) = (0.0, 0.0);
    for i in (1..=8).rev() {
        let n = 2 * i;
        s = (1.0 + s) * -z / (n as f64 * (n + 1) as f64);
        c = (1.0 + c) * -z / ((n - 1) as f64 * n as f64);
    }
    let (s, c) = (y * (1.0 + s), 1.0 + c);
    match (k as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}
pub fn sin(x: f64) -> f64 {
    if x.is_finite() && x.abs() < 1e9 {
        sc(x).0
    } else {
        f64::NAN
    }
}
pub fn cos(x: f64) -> f64 {
    if x.is_finite() && x.abs() < 1e9 {
        sc(x).1
    } else {
        f64::NAN
    }
}
/// 2ⁿ.
fn pow2(n: i32) -> f64 {
    if n < -1022 {
        0.0
    } else if n > 1023 {
        f64::INFINITY
    } else {
        f64::from_bits(((n + 1023) as u64) << 52)
    }
}
pub fn exp2(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 1024.0 {
        return f64::INFINITY;
    }
    if x < -1022.0 {
        return 0.0;
    }
    let n = x.round_ties_even();
    let r = (x - n) * LN_2;
    let mut s = 0.0;
    for i in (1..=14).rev() {
        s = (1.0 + s) * r / i as f64;
    }
    (1.0 + s) * pow2(n as i32)
}
pub fn log2(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let (x, off) = if x < f64::MIN_POSITIVE { (x * pow2(60), -60) } else { (x, 0) };
    let b = x.to_bits();
    let mut e = (b >> 52 & 0x7FF) as i32 - 1023;
    let mut m = f64::from_bits(b & 0x000F_FFFF_FFFF_FFFF | 0x3FF0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let z = t * t;
    let mut s = 0.0;
    for i in (0..=12).rev() {
        s = s * z + 1.0 / (2 * i + 1) as f64;
    }
    (e + off) as f64 + 2.0 * t * s / LN_2
}
pub fn powf(x: f32, y: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    exp2(log2(x as f64) * y as f64) as f32
}
