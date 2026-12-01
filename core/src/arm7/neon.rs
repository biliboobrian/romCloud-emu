//! Opérations NEON, voie par voie : interpréteur de référence, et routine appelée par le code traduit pour les
//! opérations qui ne sont pas traduites en ligne.
use super::decode::{Nl, Nn, N};
use super::vfp::{self, F32, STD};
use super::{Cpu, Regs};

pub type Q = [u8; 16];

pub fn rd(s: &Regs, d: u8, q: bool) -> Q {
    let mut v = [0; 16];
    v[..8].copy_from_slice(&s.d[d as usize].to_le_bytes());
    if q {
        v[8..].copy_from_slice(&s.d[d as usize + 1 & 31].to_le_bytes());
    }
    v
}
pub fn wr(s: &mut Regs, d: u8, q: bool, v: &Q) {
    s.d[d as usize] = u64::from_le_bytes(v[..8].try_into().unwrap());
    if q {
        s.d[d as usize + 1 & 31] = u64::from_le_bytes(v[8..].try_into().unwrap());
    }
}
/// Voie de 8 << sz bits.
fn g(v: &Q, sz: u8, i: usize) -> u64 {
    let n = 1 << sz;
    let mut r = 0u64;
    for k in 0..n {
        r |= (v[i * n + k] as u64) << (8 * k);
    }
    r
}
fn sg(v: &Q, sz: u8, i: usize) -> i64 {
    let sh = 64 - (8 << sz);
    ((g(v, sz, i) << sh) as i64) >> sh
}
/// Étendue selon le signe.
fn x(v: &Q, sz: u8, i: usize, u: bool) -> i128 {
    if u { g(v, sz, i) as i128 } else { sg(v, sz, i) as i128 }
}
fn p(v: &mut Q, sz: u8, i: usize, r: u64) {
    let n = 1 << sz;
    for k in 0..n {
        v[i * n + k] = (r >> (8 * k)) as u8;
    }
}
/// Saturation à 8 << sz bits.
fn sat(v: i128, sz: u8, u: bool, qc: &mut u32) -> u64 {
    let n = 8 << sz;
    let (lo, hi) = if u { (0, (1i128 << n) - 1) } else { (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1) };
    if v < lo {
        *qc = 1;
        lo as u64
    } else if v > hi {
        *qc = 1;
        hi as u64
    } else {
        v as u64
    }
}
fn f(v: &Q, i: usize) -> u64 {
    g(v, 2, i)
}
fn sh_right(v: i128, n: u32, round: bool) -> i128 {
    if n == 0 {
        return v;
    }
    let n = n.min(126);
    if round { (v + (1i128 << (n - 1))) >> n } else { v >> n }
}
fn pmul(a: u64, b: u64) -> u64 {
    let mut r = 0;
    for i in 0..8 {
        if b >> i & 1 != 0 {
            r ^= a << i;
        }
    }
    r
}

/// Estimation sur neuf bits de 1/a, 0,5 <= a < 1.
fn recip_est(a: f64) -> f64 {
    let q = (a * 512.0) as i32 as f64;
    let r = 1.0 / ((q + 0.5) / 512.0);
    ((256.0 * r + 0.5) as i32) as f64 / 256.0
}
fn rsqrt_est(a: f64) -> f64 {
    let r = if a < 0.5 {
        let q = (a * 512.0) as i32 as f64;
        1.0 / ((q + 0.5) / 512.0).sqrt()
    } else {
        let q = (a * 256.0) as i32 as f64;
        1.0 / ((q + 0.5) / 256.0).sqrt()
    };
    ((256.0 * r + 0.5) as i32) as f64 / 256.0
}
fn recpe_u(v: u32) -> u32 {
    if v >> 31 == 0 {
        return u32::MAX;
    }
    let e = recip_est(f64::from_bits(1022 << 52 | (v as u64 & 0x7FFF_FFFF) << 21));
    0x8000_0000 | (e.to_bits() >> 21 & 0x7FFF_FFFF) as u32
}
fn rsqrte_u(v: u32) -> u32 {
    if v >> 30 == 0 {
        return u32::MAX;
    }
    let d = if v >> 31 != 0 { 1022 << 52 | (v as u64 & 0x7FFF_FFFF) << 21 } else { 1021 << 52 | (v as u64 & 0x3FFF_FFFF) << 22 };
    0x8000_0000 | (rsqrt_est(f64::from_bits(d)).to_bits() >> 21 & 0x7FFF_FFFF) as u32
}
pub fn frecpe(v: u32) -> u32 {
    let (s, e, fr) = (v & 0x8000_0000, v >> 23 & 255, v & 0x7F_FFFF);
    if e == 255 {
        return if fr != 0 { 0x7FC0_0000 } else { s };
    }
    if e == 0 {
        return s | 0x7F80_0000;
    }
    if e >= 253 {
        return s;
    }
    let est = recip_est(f64::from_bits(1022 << 52 | (fr as u64) << 29));
    s | (253 - e) << 23 | (est.to_bits() >> 29 & 0x7F_FFFF) as u32
}
pub fn frsqrte(v: u32) -> u32 {
    let (s, e, fr) = (v & 0x8000_0000, v >> 23 & 255, v & 0x7F_FFFF);
    if e == 255 && fr != 0 {
        return 0x7FC0_0000;
    }
    if e == 0 {
        return s | 0x7F80_0000;
    }
    if s != 0 {
        return 0x7FC0_0000;
    }
    if e == 255 {
        return 0;
    }
    let d = (if e & 1 == 0 { 1022u64 } else { 1021 }) << 52 | (fr as u64) << 29;
    let est = rsqrt_est(f64::from_bits(d));
    (380 - e) / 2 << 23 | (est.to_bits() >> 29 & 0x7F_FFFF) as u32
}

fn zero(v: u64) -> bool {
    v & 0x7F80_0000 == 0
}
fn is_inf(v: u64) -> bool {
    v & 0x7FFF_FFFF == 0x7F80_0000
}
const TWO: u64 = 0x4000_0000;
/// Opération flottante à trois opérandes.
fn f3(op: N, d: u64, a: u64, b: u64) -> u64 {
    let add = |a, b| vfp::add(F32, a, b, STD);
    let sub = |a, b| vfp::sub(F32, a, b, STD);
    let mul = |a, b| vfp::mul(F32, a, b, STD);
    let fz = |v: u64| if zero(v) { v & 0x8000_0000 } else { v };
    let all = |c: bool| if c { 0xFFFF_FFFF } else { 0 };
    let abs = |v: u64| v & 0x7FFF_FFFF;
    match op {
        N::FAdd | N::FPadd => add(a, b),
        N::FSub => sub(a, b),
        N::FMul => mul(a, b),
        N::FAbd => abs(sub(a, b)),
        N::FMla => add(d, mul(a, b)),
        N::FMls => add(d, vfp::neg(F32, mul(a, b))),
        N::FMax | N::FMin | N::FPmax | N::FPmin => {
            if F32.is_nan(a) || F32.is_nan(b) {
                return 0x7FC0_0000;
            }
            let (a, b) = (fz(a), fz(b));
            let c = vfp::cmp(F32, a, b, STD);
            let max = matches!(op, N::FMax | N::FPmax);
            if c == 6 {
                // Égaux : seuls les zéros ont deux écritures.
                return if max { a & b } else { a | b };
            }
            if (c == 2) == max { a } else { b }
        }
        N::FCeq => all(vfp::cmp(F32, a, b, STD) == 6),
        N::FCge => all(matches!(vfp::cmp(F32, a, b, STD), 6 | 2)),
        N::FCgt => all(vfp::cmp(F32, a, b, STD) == 2),
        N::FAcge => all(matches!(vfp::cmp(F32, abs(a), abs(b), STD), 6 | 2)),
        N::FAcgt => all(vfp::cmp(F32, abs(a), abs(b), STD) == 2),
        N::FRecps => {
            if (is_inf(a) && zero(b)) || (zero(a) && is_inf(b)) {
                return TWO;
            }
            sub(TWO, mul(a, b))
        }
        N::FRsqrts => {
            if (is_inf(a) && zero(b)) || (zero(a) && is_inf(b)) {
                return 0x3FC0_0000;
            }
            vfp::div(F32, sub(0x4040_0000, mul(a, b)), TWO, STD)
        }
        _ => 0,
    }
}

/// Opération entière à trois opérandes de même taille (voies larges de 8 << sz bits, déjà étendues).
fn i3(op: N, sz: u8, u: bool, d: i128, a: i128, b: i128, qc: &mut u32) -> u64 {
    let n = 8u32 << sz;
    let all = |c: bool| if c { u64::MAX } else { 0 };
    match op {
        N::Hadd => ((a + b) >> 1) as u64,
        N::Rhadd => ((a + b + 1) >> 1) as u64,
        N::Hsub => ((a - b) >> 1) as u64,
        N::Qadd => sat(a + b, sz, u, qc),
        N::Qsub => sat(a - b, sz, u, qc),
        N::Cgt => all(a > b),
        N::Cge => all(a >= b),
        N::Ceq => all(a == b),
        N::Tst => all(a & b != 0),
        N::Max | N::Pmax => a.max(b) as u64,
        N::Min | N::Pmin => a.min(b) as u64,
        N::Abd => (a - b).unsigned_abs() as u64,
        N::Aba => (d + (a - b).abs()) as u64,
        N::Add | N::Padd => (a + b) as u64,
        N::Sub => (a - b) as u64,
        N::Mul => a.wrapping_mul(b) as u64,
        N::Mla => d.wrapping_add(a.wrapping_mul(b)) as u64,
        N::Mls => d.wrapping_sub(a.wrapping_mul(b)) as u64,
        N::MulP => pmul(a as u64 & 0xFF, b as u64 & 0xFF),
        N::Qdmulh => sat((2 * a * b) >> n, sz, false, qc),
        N::Qrdmulh => sat((2 * a * b + (1 << (n - 1))) >> n, sz, false, qc),
        N::ShlR | N::RshlR | N::QshlR | N::QrshlR => {
            let s = b as i8 as i32;
            let round = matches!(op, N::RshlR | N::QrshlR);
            if s < 0 {
                return sh_right(a, -s as u32, round) as u64;
            }
            let s = s as u32;
            if matches!(op, N::QshlR | N::QrshlR) {
                if s >= n {
                    return sat(a.signum() << 100, sz, u, qc);
                }
                return sat(a << s, sz, u, qc);
            }
            if s >= n { 0 } else { (a << s) as u64 }
        }
        _ => 0,
    }
}

/// Exécute une opération NEON sur l'état.
pub fn exec(s: &mut Regs, o: &Nn) {
    let sz = o.size;
    let lanes = (if o.q { 16 } else { 8 }) >> sz;
    let bits = 8u32 << sz;
    let mut qc = 0u32;
    let mut r: Q = [0; 16];
    let scalar = |s: &Regs, e: u8| -> Q {
        let v = rd(s, o.m, false);
        let mut r = [0; 16];
        for i in 0..16 >> e {
            p(&mut r, e, i, g(&v, e, o.imm as usize));
        }
        r
    };
    match o.op {
        // Logique.
        N::And | N::Bic | N::Orr | N::Orn | N::Eor | N::Bsl | N::Bit | N::Bif => {
            let (d, a, b) = (rd(s, o.d, o.q), rd(s, o.n, o.q), rd(s, o.m, o.q));
            for i in 0..16 {
                let (d, a, b) = (d[i], a[i], b[i]);
                r[i] = match o.op {
                    N::And => a & b,
                    N::Bic => a & !b,
                    N::Orr => a | b,
                    N::Orn => a | !b,
                    N::Eor => a ^ b,
                    N::Bsl => a & d | b & !d,
                    N::Bit => a & b | d & !b,
                    _ => a & !b | d & b,
                };
            }
            wr(s, o.d, o.q, &r);
        }
        N::ShlR | N::QshlR | N::RshlR | N::QrshlR => {
            // Valeur en m, décalage en n.
            let (v, sh) = (rd(s, o.m, o.q), rd(s, o.n, o.q));
            for i in 0..lanes {
                let c = i3(o.op, sz, o.u, 0, x(&v, sz, i, o.u), sg(&sh, sz, i) as i128, &mut qc);
                p(&mut r, sz, i, c);
            }
            wr(s, o.d, o.q, &r);
        }
        N::Hadd | N::Qadd | N::Rhadd | N::Hsub | N::Qsub | N::Cgt | N::Cge | N::Max | N::Min | N::Abd | N::Aba | N::Add | N::Sub | N::Tst | N::Ceq | N::Mla | N::Mls | N::Mul | N::MulP | N::Qdmulh | N::Qrdmulh => {
            let (d, a) = (rd(s, o.d, o.q), rd(s, o.n, o.q));
            let b = if o.scalar { scalar(s, sz) } else { rd(s, o.m, o.q) };
            let u = o.u && !matches!(o.op, N::Qdmulh | N::Qrdmulh | N::Add | N::Sub);
            for i in 0..lanes {
                let c = i3(o.op, sz, u, x(&d, sz, i, u), x(&a, sz, i, u), x(&b, sz, i, u), &mut qc);
                p(&mut r, sz, i, c);
            }
            wr(s, o.d, o.q, &r);
        }
        N::Pmax | N::Pmin | N::Padd => {
            let (a, b) = (rd(s, o.n, false), rd(s, o.m, false));
            for i in 0..lanes / 2 {
                p(&mut r, sz, i, i3(o.op, sz, o.u, 0, x(&a, sz, 2 * i, o.u), x(&a, sz, 2 * i + 1, o.u), &mut qc));
                p(&mut r, sz, i + lanes / 2, i3(o.op, sz, o.u, 0, x(&b, sz, 2 * i, o.u), x(&b, sz, 2 * i + 1, o.u), &mut qc));
            }
            wr(s, o.d, false, &r);
        }
        N::FAdd | N::FSub | N::FAbd | N::FMla | N::FMls | N::FMul | N::FCeq | N::FCge | N::FCgt | N::FAcge | N::FAcgt | N::FMax | N::FMin | N::FRecps | N::FRsqrts => {
            let (d, a) = (rd(s, o.d, o.q), rd(s, o.n, o.q));
            let b = if o.scalar { scalar(s, 2) } else { rd(s, o.m, o.q) };
            for i in 0..lanes {
                p(&mut r, 2, i, f3(o.op, f(&d, i), f(&a, i), f(&b, i)));
            }
            wr(s, o.d, o.q, &r);
        }
        N::FPadd | N::FPmax | N::FPmin => {
            let (a, b) = (rd(s, o.n, false), rd(s, o.m, false));
            p(&mut r, 2, 0, f3(o.op, 0, f(&a, 0), f(&a, 1)));
            p(&mut r, 2, 1, f3(o.op, 0, f(&b, 0), f(&b, 1)));
            wr(s, o.d, false, &r);
        }
        // Longues et larges.
        N::Addl | N::Addw | N::Subl | N::Subw | N::Abal | N::Abdl | N::Mlal | N::Mlsl | N::Qdmlal | N::Qdmlsl | N::Mull | N::Qdmull | N::MullP => {
            let d = rd(s, o.d, true);
            let wide = matches!(o.op, N::Addw | N::Subw);
            let a = rd(s, o.n, wide);
            let b = if o.scalar { scalar(s, sz) } else { rd(s, o.m, false) };
            for i in 0..8 >> sz {
                let av = if wide { x(&a, sz + 1, i, o.u) } else { x(&a, sz, i, o.u) };
                let bv = x(&b, sz, i, o.u);
                let dv = x(&d, sz + 1, i, o.u);
                let c = match o.op {
                    N::Addl | N::Addw => (av + bv) as u64,
                    N::Subl | N::Subw => (av - bv) as u64,
                    N::Abal => (dv + (av - bv).abs()) as u64,
                    N::Abdl => (av - bv).abs() as u64,
                    N::Mlal => (dv + av * bv) as u64,
                    N::Mlsl => (dv - av * bv) as u64,
                    N::Mull => (av * bv) as u64,
                    N::MullP => pmul(g(&a, 0, i), g(&b, 0, i)),
                    _ => {
                        let m = sat(2 * av * bv, sz + 1, false, &mut qc);
                        let sh = 64 - (16 << sz);
                        let m = ((m << sh) as i64 >> sh) as i128;
                        match o.op {
                            N::Qdmull => m as u64,
                            N::Qdmlal => sat(dv + m, sz + 1, false, &mut qc),
                            _ => sat(dv - m, sz + 1, false, &mut qc),
                        }
                    }
                };
                p(&mut r, sz + 1, i, c);
            }
            wr(s, o.d, true, &r);
        }
        // Moitié haute.
        N::Addhn | N::Raddhn | N::Subhn | N::Rsubhn => {
            let (a, b) = (rd(s, o.n, true), rd(s, o.m, true));
            for i in 0..8 >> sz {
                let (av, bv) = (g(&a, sz + 1, i), g(&b, sz + 1, i));
                let v = if matches!(o.op, N::Addhn | N::Raddhn) { av.wrapping_add(bv) } else { av.wrapping_sub(bv) };
                let v = if matches!(o.op, N::Raddhn | N::Rsubhn) { v.wrapping_add(1 << (bits - 1)) } else { v };
                p(&mut r, sz, i, v >> bits);
            }
            wr(s, o.d, false, &r);
        }
        // Décalages immédiats.
        N::Shr | N::Sra | N::Rshr | N::Rsra | N::Sri | N::Shl | N::Sli | N::Qshlu | N::Qshl => {
            let (d, m) = (rd(s, o.d, o.q), rd(s, o.m, o.q));
            let n = o.imm as u32;
            let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            for i in 0..lanes {
                let v = x(&m, sz, i, o.u);
                let (dv, mv) = (g(&d, sz, i), g(&m, sz, i));
                let c = match o.op {
                    N::Shr => (v >> n) as u64,
                    N::Rshr => sh_right(v, n, true) as u64,
                    N::Sra => dv.wrapping_add((v >> n) as u64),
                    N::Rsra => dv.wrapping_add(sh_right(v, n, true) as u64),
                    N::Sri => {
                        let keep = if n == 64 { u64::MAX } else { !(mask >> n) };
                        dv & keep | if n >= 64 { 0 } else { mv >> n }
                    }
                    N::Shl => mv << n,
                    N::Sli => dv & ((1u64 << n) - 1) | mv << n,
                    N::Qshlu => sat((sg(&m, sz, i) as i128) << n, sz, true, &mut qc),
                    _ => sat(v << n, sz, o.u, &mut qc),
                };
                p(&mut r, sz, i, c & mask);
            }
            wr(s, o.d, o.q, &r);
        }
        N::Shrn | N::Rshrn | N::Qshrun | N::Qrshrun | N::Qshrn | N::Qrshrn => {
            let m = rd(s, o.m, true);
            for i in 0..8 >> sz {
                let round = matches!(o.op, N::Rshrn | N::Qrshrun | N::Qrshrn);
                // Source signée, sauf VQ(R)SHRN.U.
                let unsigned = match o.op {
                    N::Qshrn | N::Qrshrn => o.u,
                    N::Shrn | N::Rshrn => true,
                    _ => false,
                };
                let v = sh_right(x(&m, sz + 1, i, unsigned), o.imm as u32, round);
                let c = match o.op {
                    N::Shrn | N::Rshrn => v as u64,
                    N::Qshrun | N::Qrshrun => sat(v, sz, true, &mut qc),
                    _ => sat(v, sz, o.u, &mut qc),
                };
                p(&mut r, sz, i, c);
            }
            wr(s, o.d, false, &r);
        }
        N::Shll | N::ShllMax => {
            let m = rd(s, o.m, false);
            for i in 0..8 >> sz {
                p(&mut r, sz + 1, i, (x(&m, sz, i, o.u) << o.imm) as u64);
            }
            wr(s, o.d, true, &r);
        }
        N::FixToF | N::FToFix | N::CvtSf | N::CvtUf | N::CvtFs | N::CvtFu => {
            let m = rd(s, o.m, o.q);
            for i in 0..lanes {
                let fb = if matches!(o.op, N::FixToF | N::FToFix) { o.imm as u32 } else { 0 };
                let u = match o.op {
                    N::FixToF | N::FToFix => o.u,
                    N::CvtUf | N::CvtFu => true,
                    _ => false,
                };
                let c = if matches!(o.op, N::FixToF | N::CvtSf | N::CvtUf) { vfp::from_int(F32, x(&m, 2, i, u) as i64, fb, STD) } else { vfp::to_int(F32, f(&m, i), fb, 32, !u, 3, STD) };
                p(&mut r, 2, i, c);
            }
            wr(s, o.d, o.q, &r);
        }
        // Deux registres.
        N::Rev64 | N::Rev32 | N::Rev16 => {
            let m = rd(s, o.m, o.q);
            let group = match o.op {
                N::Rev64 => 8usize,
                N::Rev32 => 4,
                _ => 2,
            } >> sz;
            for i in 0..lanes {
                p(&mut r, sz, i, g(&m, sz, i ^ (group - 1)));
            }
            wr(s, o.d, o.q, &r);
        }
        N::Paddl | N::Padal => {
            let (d, m) = (rd(s, o.d, o.q), rd(s, o.m, o.q));
            for i in 0..lanes / 2 {
                let v = x(&m, sz, 2 * i, o.u) + x(&m, sz, 2 * i + 1, o.u);
                let v = if o.op == N::Padal { v + g(&d, sz + 1, i) as i128 } else { v };
                p(&mut r, sz + 1, i, v as u64);
            }
            wr(s, o.d, o.q, &r);
        }
        N::Cls | N::Clz | N::Cnt | N::Mvn | N::Qabs | N::Qneg | N::Cgt0 | N::Cge0 | N::Ceq0 | N::Cle0 | N::Clt0 | N::Abs | N::Neg | N::Recpe | N::Rsqrte => {
            let m = rd(s, o.m, o.q);
            let all = |c: bool| if c { u64::MAX } else { 0 };
            for i in 0..lanes {
                let (v, uv) = (sg(&m, sz, i), g(&m, sz, i));
                let lz = |w: u64| (w << (64 - bits)).leading_zeros().min(bits) as u64;
                let c = match o.op {
                    N::Clz => lz(uv),
                    N::Cls => lz((if v < 0 { !v } else { v }) as u64) - 1,
                    N::Cnt => uv.count_ones() as u64,
                    N::Mvn => !uv,
                    N::Qabs => sat((v as i128).abs(), sz, false, &mut qc),
                    N::Qneg => sat(-(v as i128), sz, false, &mut qc),
                    N::Cgt0 => all(v > 0),
                    N::Cge0 => all(v >= 0),
                    N::Ceq0 => all(v == 0),
                    N::Cle0 => all(v <= 0),
                    N::Clt0 => all(v < 0),
                    N::Abs => v.wrapping_abs() as u64,
                    N::Neg => v.wrapping_neg() as u64,
                    N::Recpe => recpe_u(uv as u32) as u64,
                    _ => rsqrte_u(uv as u32) as u64,
                };
                p(&mut r, sz, i, c);
            }
            wr(s, o.d, o.q, &r);
        }
        N::FCgt0 | N::FCge0 | N::FCeq0 | N::FCle0 | N::FClt0 | N::FAbs | N::FNeg | N::FRecpe | N::FRsqrte => {
            let m = rd(s, o.m, o.q);
            let all = |c: bool| if c { u64::MAX } else { 0 };
            for i in 0..lanes {
                let v = f(&m, i);
                let k = vfp::cmp(F32, v, 0, STD);
                let c = match o.op {
                    N::FCgt0 => all(k == 2),
                    N::FCge0 => all(k == 2 || k == 6),
                    N::FCeq0 => all(k == 6),
                    N::FCle0 => all(k == 8 || k == 6),
                    N::FClt0 => all(k == 8),
                    N::FAbs => v & 0x7FFF_FFFF,
                    N::FNeg => v ^ 0x8000_0000,
                    N::FRecpe => frecpe(v as u32) as u64,
                    _ => frsqrte(v as u32) as u64,
                };
                p(&mut r, 2, i, c);
            }
            wr(s, o.d, o.q, &r);
        }
        N::Swp | N::Trn | N::Uzp | N::Zip => {
            let (a, b) = (rd(s, o.d, o.q), rd(s, o.m, o.q));
            let mut t: Q = [0; 16];
            match o.op {
                N::Swp => {
                    r = b;
                    t = a;
                }
                N::Trn => {
                    for i in 0..lanes / 2 {
                        p(&mut r, sz, 2 * i, g(&a, sz, 2 * i));
                        p(&mut r, sz, 2 * i + 1, g(&b, sz, 2 * i));
                        p(&mut t, sz, 2 * i, g(&a, sz, 2 * i + 1));
                        p(&mut t, sz, 2 * i + 1, g(&b, sz, 2 * i + 1));
                    }
                }
                _ => {
                    // Suite (a, b) de 2 × lanes voies.
                    let get = |i: usize| if i < lanes { g(&a, sz, i) } else { g(&b, sz, i - lanes) };
                    for i in 0..lanes {
                        if o.op == N::Uzp {
                            p(&mut r, sz, i, get(2 * i));
                            p(&mut t, sz, i, get(2 * i + 1));
                        } else {
                            let e = |k: usize| get(k / 2 + if k & 1 != 0 { lanes } else { 0 });
                            p(&mut r, sz, i, e(i));
                            p(&mut t, sz, i, e(i + lanes));
                        }
                    }
                }
            }
            // Même registre des deux côtés : résultat non prévisible, m écrit en dernier.
            wr(s, o.d, o.q, &r);
            wr(s, o.m, o.q, &t);
        }
        N::Movn | N::Qmovun | N::Qmovn => {
            let m = rd(s, o.m, true);
            for i in 0..8 >> sz {
                let c = match o.op {
                    N::Movn => g(&m, sz + 1, i),
                    N::Qmovun => sat(sg(&m, sz + 1, i) as i128, sz, true, &mut qc),
                    _ => sat(x(&m, sz + 1, i, o.u), sz, o.u, &mut qc),
                };
                p(&mut r, sz, i, c);
            }
            wr(s, o.d, false, &r);
        }
        N::CvtHs => {
            let fp = STD | s.fpscr & vfp::AHP;
            let m = rd(s, o.m, true);
            for i in 0..4 {
                p(&mut r, 1, i, vfp::to_half(f(&m, i), fp));
            }
            wr(s, o.d, false, &r);
        }
        N::CvtSh => {
            let fp = STD | s.fpscr & vfp::AHP;
            let m = rd(s, o.m, false);
            for i in 0..4 {
                p(&mut r, 2, i, vfp::half_to(g(&m, 1, i), fp));
            }
            wr(s, o.d, true, &r);
        }
        N::Ext => {
            let (a, b) = (rd(s, o.n, o.q), rd(s, o.m, o.q));
            let n = if o.q { 16 } else { 8 };
            for i in 0..n {
                let k = i + o.imm as usize;
                r[i] = if k < n { a[k] } else { b[k - n] };
            }
            wr(s, o.d, o.q, &r);
        }
        N::Tbl | N::Tbx => {
            let mut t = [0u8; 32];
            for k in 0..o.imm as usize {
                t[8 * k..8 * k + 8].copy_from_slice(&s.d[o.n as usize + k & 31].to_le_bytes());
            }
            let (d, m) = (rd(s, o.d, false), rd(s, o.m, false));
            for i in 0..8 {
                let k = m[i] as usize;
                r[i] = if k < 8 * o.imm as usize {
                    t[k]
                } else if o.op == N::Tbx {
                    d[i]
                } else {
                    0
                };
            }
            wr(s, o.d, false, &r);
        }
        N::DupS => {
            r = scalar(s, sz);
            wr(s, o.d, o.q, &r);
        }
    }
    s.qc |= qc;
}

/// Chargement ou rangement de structures à l'adresse `a` (sans la mise à jour de l'adresse).
pub fn load_store(c: &mut Cpu, o: &Nl, a: u32) {
    let n = o.bytes();
    if !c.check(a, n) {
        return;
    }
    if !o.load {
        c.note(a, n);
    }
    let sz = o.size;
    let eb = 1u32 << sz;
    let get = |s: &Regs, d: u8, i: usize| g(&rd(s, d & 31, false), sz, i);
    let put = |s: &mut Regs, d: u8, i: usize, v: u64| {
        let mut q = rd(s, d & 31, false);
        p(&mut q, sz, i, v);
        wr(s, d & 31, false, &q);
    };
    let rm = |c: &Cpu, a: u32| -> u64 {
        match sz {
            0 => c.mem.r8(a) as u64,
            1 => c.mem.r16(a) as u64,
            2 => c.mem.r32(a) as u64,
            _ => c.mem.r64(a),
        }
    };
    let wm = |c: &Cpu, a: u32, v: u64| match sz {
        0 => c.mem.w8(a, v as u8),
        1 => c.mem.w16(a, v as u16),
        2 => c.mem.w32(a, v as u32),
        _ => c.mem.w64(a, v),
    };
    let mut at = a;
    match o.kind {
        0 => {
            for r in 0..o.regs {
                for e in 0..(8usize >> sz) {
                    for k in 0..o.n {
                        let d = o.d + r + k * o.inc;
                        if o.load {
                            let v = rm(c, at);
                            put(&mut c.s, d, e, v);
                        } else {
                            wm(c, at, get(&c.s, d, e));
                        }
                        at = at.wrapping_add(eb);
                    }
                }
            }
        }
        1 => {
            for k in 0..o.n {
                let d = o.d + k * o.inc;
                if o.load {
                    let v = rm(c, at);
                    put(&mut c.s, d, o.idx as usize, v);
                } else {
                    wm(c, at, get(&c.s, d, o.idx as usize));
                }
                at = at.wrapping_add(eb);
            }
        }
        _ => {
            for k in 0..o.n {
                let v = rm(c, at);
                for r in 0..o.regs {
                    for e in 0..(8usize >> sz) {
                        put(&mut c.s, o.d + k * o.inc + r, e, v);
                    }
                }
                at = at.wrapping_add(eb);
            }
        }
    }
}
