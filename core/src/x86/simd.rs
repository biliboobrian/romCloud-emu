//! MMX et SSE (première version) : routines partagées par l'interpréteur et le code traduit.
use super::decode::Insn;
use super::fpu::SW_ES;
use super::soft::*;
use super::{Cpu, Stop, CF, EXC_GP, EXC_MF, EXC_XM, PF, R, ZF};

/// Instruction MMX ou SSE de la carte 0F ?
pub fn is_simd(op: u16) -> bool {
    matches!(op, 0x110..=0x117 | 0x128..=0x12F | 0x150..=0x177 | 0x17E | 0x17F | 0x1AE | 0x1C2 | 0x1C4..=0x1C6 | 0x1D0..=0x1FF)
}

impl Cpu {
    /// Entrée dans une instruction MMX : pile de la FPU à plat.
    pub fn mmx_enter(&mut self) -> R<()> {
        if self.fsw & SW_ES != 0 {
            return Err(Stop::Fault(EXC_MF));
        }
        Ok(())
    }
    pub fn mmx_flat(&mut self) {
        self.f_materialize();
        self.ftop = 0;
        self.fvalid = 0xFF;
    }
    fn set_mm(&mut self, r: usize, v: u64) {
        self.fm[r] = v;
        self.fe[r] = 0xFFFF;
    }
    fn mm(&self, r: usize) -> u64 {
        if self.fdbl >> r & 1 != 0 {
            F80::from_f64(self.fd[r]).m
        } else {
            self.fm[r]
        }
    }
    fn mm_rm(&mut self, i: &Insn, ea: u32) -> R<u64> {
        if i.is_mem() {
            self.rd64(ea)
        } else {
            Ok(self.mm(i.rm()))
        }
    }
    fn rd128(&mut self, ea: u32, aligned: bool) -> R<[u32; 4]> {
        if aligned && ea & 15 != 0 {
            return Err(Stop::Fault(EXC_GP));
        }
        let mut v = [0; 4];
        for (k, x) in v.iter_mut().enumerate() {
            *x = self.rd32(ea.wrapping_add(4 * k as u32))?;
        }
        Ok(v)
    }
    fn wr128(&mut self, ea: u32, v: [u32; 4], aligned: bool) -> R<()> {
        if aligned && ea & 15 != 0 {
            return Err(Stop::Fault(EXC_GP));
        }
        self.pre_write(ea, 16)?;
        for (k, x) in v.iter().enumerate() {
            self.wr32(ea.wrapping_add(4 * k as u32), *x)?;
        }
        Ok(())
    }
    fn xm_rm(&mut self, i: &Insn, ea: u32) -> R<[u32; 4]> {
        if i.is_mem() {
            self.rd128(ea, true)
        } else {
            Ok(self.xmm[i.rm()])
        }
    }
    fn xs_rm(&mut self, i: &Insn, ea: u32) -> R<u32> {
        if i.is_mem() {
            self.rd32(ea)
        } else {
            Ok(self.xmm[i.rm()][0])
        }
    }
    fn sse_env(&self) -> Env {
        Env { rc: self.mxcsr >> 13 & 3, prec: 24, masks: self.mxcsr >> 7 & 0x3F, flags: 0, up: false }
    }
    /// Drapeaux ajoutés à MXCSR ; exception non masquée : #XM.
    fn sse_commit(&mut self, flags: u32) -> R<()> {
        let flags = flags & 0x3F;
        let unmasked = flags & !(self.mxcsr >> 7) & 0x3F;
        // Une exception d'avant calcul (IE, DE, ZE) non masquée empêche d'annoncer les suivantes.
        self.mxcsr |= if unmasked & 7 != 0 { flags & 7 } else { flags };
        if unmasked != 0 {
            return Err(Stop::Fault(EXC_XM));
        }
        Ok(())
    }
}

fn nan(v: u32) -> bool {
    v & 0x7FFF_FFFF > 0x7F80_0000
}
fn snan(v: u32) -> bool {
    nan(v) && v & 0x40_0000 == 0
}
fn den(v: u32) -> bool {
    v & 0x7F80_0000 == 0 && v & 0x7F_FFFF != 0
}
const QNAN: u32 = 0xFFC0_0000;

/// ADDPS 58, MULPS 59, SUBPS 5C, MINPS 5D, DIVPS 5E, MAXPS 5F, SQRTPS 51 sur une voie.
pub fn lane(op: u8, a: u32, b: u32, mxcsr: u32, flags: &mut u32) -> u32 {
    if op == 0x51 {
        if nan(b) {
            *flags |= if snan(b) { IE } else { 0 };
            return b | 0x40_0000;
        }
        if b >> 31 != 0 && b << 1 != 0 {
            *flags |= IE;
            return QNAN;
        }
        if den(b) {
            *flags |= DE;
        }
    } else {
        if nan(a) || nan(b) {
            if op == 0x5D || op == 0x5F {
                *flags |= IE;
                return b;
            }
            if snan(a) || snan(b) {
                *flags |= IE;
            }
            return if nan(a) { a } else { b } | 0x40_0000;
        }
        if op == 0x5D || op == 0x5F {
            if den(a) || den(b) {
                *flags |= DE;
            }
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            let first = if op == 0x5D { x < y } else { x > y };
            return if first { a } else { b };
        }
    }
    let mut env = Env { rc: mxcsr >> 13 & 3, prec: 24, masks: 0x3F & !UE, flags: 0, up: false };
    let r = match op {
        0x58 => add32(a, b, false, &mut env),
        0x59 => mul32(a, b, &mut env),
        0x5C => add32(a, b, true, &mut env),
        0x5E => div32(a, b, &mut env),
        _ => sqrt32(b, &mut env),
    };
    let inf = |v: u32| v & 0x7FFF_FFFF == 0x7F80_0000;
    // Opération invalide (∞ − ∞, 0 × ∞, 0/0, ∞/∞).
    let invalid = match op {
        0x58 | 0x5C => inf(a) && inf(b) && (a ^ b ^ if op == 0x5C { 1 << 31 } else { 0 }) >> 31 != 0,
        0x59 => (inf(a) && b << 1 == 0) || (inf(b) && a << 1 == 0),
        0x5E => (inf(a) && inf(b)) || (a << 1 == 0 && b << 1 == 0),
        _ => false,
    };
    if invalid {
        *flags |= IE;
        return QNAN;
    }
    if op != 0x51 && (den(a) || den(b)) && env.flags & ZE == 0 {
        *flags |= DE;
    }
    let mut f = env.flags & (ZE | OE | UE | PE);
    let mut r = r;
    if f & UE != 0 && mxcsr & 0x800 != 0 {
        if mxcsr & 0x8000 != 0 {
            r &= 1 << 31;
            f |= PE;
        } else if f & PE == 0 {
            f &= !UE;
        }
    }
    *flags |= f;
    r
}

/// CMPPS : prédicat `p` (0 EQ, 1 LT, 2 LE, 3 UNORD, puis les inverses).
pub fn cmp_lane(p: u32, a: u32, b: u32, flags: &mut u32) -> u32 {
    let un = nan(a) || nan(b);
    if un {
        if snan(a) || snan(b) || matches!(p & 3, 1 | 2) {
            *flags |= IE;
        }
    } else if den(a) || den(b) {
        *flags |= DE;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    let t = match p & 3 {
        0 => x == y,
        1 => x < y,
        2 => x <= y,
        _ => un,
    };
    if t != (p & 4 != 0) {
        !0
    } else {
        0
    }
}

pub fn to_i32(b: u32, rc: u32, flags: &mut u32) -> u32 {
    let mut e = Env { rc, prec: 64, masks: 0x3F, flags: 0, up: false };
    let v = F80::from_f32_raw(b, &mut Env::exact());
    let r = to_int(v, 32, &mut e) as u32;
    *flags |= e.flags & (IE | PE);
    r
}
pub fn from_i32(v: u32, rc: u32, flags: &mut u32) -> u32 {
    let mut e = Env { rc, prec: 24, masks: 0x3F, flags: 0, up: false };
    let r = to_f32(F80::from_i64(v as i32 as i64), &mut e);
    *flags |= e.flags & PE;
    r
}

/// RCPPS / RSQRTPS : approximation à 12 bits (la table du Pentium III n'est pas publiée).
pub fn rcp(b: u32) -> u32 {
    if nan(b) {
        return b | 0x40_0000;
    }
    let s = b & 1 << 31;
    if b & 0x7F80_0000 == 0 {
        return s | 0x7F80_0000;
    }
    if b & 0x7FFF_FFFF == 0x7F80_0000 {
        return s;
    }
    let r = ((1.0 / f32::from_bits(b) as f64) as f32).to_bits();
    if r & 0x7F80_0000 == 0 {
        return s;
    }
    (r.wrapping_add(0x400)) & !0x7FF
}
pub fn rsqrt(b: u32) -> u32 {
    if nan(b) {
        return b | 0x40_0000;
    }
    if b & 0x7F80_0000 == 0 {
        return b & 1 << 31 | 0x7F80_0000;
    }
    if b >> 31 != 0 {
        return QNAN;
    }
    if b == 0x7F80_0000 {
        return 0;
    }
    let r = ((1.0 / (f32::from_bits(b) as f64).sqrt()) as f32).to_bits();
    (r.wrapping_add(0x400)) & !0x7FF
}

fn map8(a: u64, b: u64, f: impl Fn(u8, u8) -> u8) -> u64 {
    let (x, y) = (a.to_le_bytes(), b.to_le_bytes());
    u64::from_le_bytes(std::array::from_fn(|i| f(x[i], y[i])))
}
fn w(a: u64, i: usize) -> u16 {
    (a >> (16 * i)) as u16
}
fn map16(a: u64, b: u64, f: impl Fn(u16, u16) -> u16) -> u64 {
    (0..4).fold(0, |r, i| r | (f(w(a, i), w(b, i)) as u64) << (16 * i))
}
fn map32(a: u64, b: u64, f: impl Fn(u32, u32) -> u32) -> u64 {
    f(a as u32, b as u32) as u64 | (f((a >> 32) as u32, (b >> 32) as u32) as u64) << 32
}
fn sat8(v: i32) -> u8 {
    v.clamp(-128, 127) as u8
}
fn satu8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}
fn sat16(v: i32) -> u16 {
    v.clamp(-32768, 32767) as u16
}

/// Opération MMX entre deux registres de 64 bits.
pub fn mmx_op(op: u16, a: u64, b: u64) -> u64 {
    let s8 = |x: u8| x as i8 as i32;
    let s16 = |x: u16| x as i16 as i32;
    match op {
        0x160 => (0..4).fold(0, |r, i| r | (a >> (8 * i) & 0xFF) << (16 * i) | (b >> (8 * i) & 0xFF) << (16 * i + 8)),
        0x161 => (0..2).fold(0, |r, i| r | (a >> (16 * i) & 0xFFFF) << (32 * i) | (b >> (16 * i) & 0xFFFF) << (32 * i + 16)),
        0x162 => a & 0xFFFF_FFFF | b << 32,
        0x163 => (0..8).fold(0, |r, i| r | (sat8(s16(w(if i < 4 { a } else { b }, i & 3))) as u64) << (8 * i)),
        0x164 => map8(a, b, |x, y| if (x as i8) > y as i8 { 0xFF } else { 0 }),
        0x165 => map16(a, b, |x, y| if (x as i16) > y as i16 { 0xFFFF } else { 0 }),
        0x166 => map32(a, b, |x, y| if (x as i32) > y as i32 { !0 } else { 0 }),
        0x167 => (0..8).fold(0, |r, i| r | (satu8(s16(w(if i < 4 { a } else { b }, i & 3))) as u64) << (8 * i)),
        0x168 => (0..4).fold(0, |r, i| r | (a >> (8 * i + 32) & 0xFF) << (16 * i) | (b >> (8 * i + 32) & 0xFF) << (16 * i + 8)),
        0x169 => (0..2).fold(0, |r, i| r | (a >> (16 * i + 32) & 0xFFFF) << (32 * i) | (b >> (16 * i + 32) & 0xFFFF) << (32 * i + 16)),
        0x16A => a >> 32 | b & 0xFFFF_FFFF_0000_0000,
        0x16B => {
            let g = |v: u64, i: usize| sat16(((v >> (32 * i)) as i32).clamp(-32768, 32767)) as u64;
            g(a, 0) | g(a, 1) << 16 | g(b, 0) << 32 | g(b, 1) << 48
        }
        0x174 => map8(a, b, |x, y| if x == y { 0xFF } else { 0 }),
        0x175 => map16(a, b, |x, y| if x == y { 0xFFFF } else { 0 }),
        0x176 => map32(a, b, |x, y| if x == y { !0 } else { 0 }),
        0x1D1 => shift(a, b, 16, 0),
        0x1D2 => shift(a, b, 32, 0),
        0x1D3 => shift(a, b, 64, 0),
        0x1D5 => map16(a, b, |x, y| x.wrapping_mul(y)),
        0x1D8 => map8(a, b, |x, y| x.saturating_sub(y)),
        0x1D9 => map16(a, b, |x, y| x.saturating_sub(y)),
        0x1DA => map8(a, b, |x, y| x.min(y)),
        0x1DB => a & b,
        0x1DC => map8(a, b, |x, y| x.saturating_add(y)),
        0x1DD => map16(a, b, |x, y| x.saturating_add(y)),
        0x1DE => map8(a, b, |x, y| x.max(y)),
        0x1DF => !a & b,
        0x1E0 => map8(a, b, |x, y| ((x as u32 + y as u32 + 1) >> 1) as u8),
        0x1E1 => shift(a, b, 16, 1),
        0x1E2 => shift(a, b, 32, 1),
        0x1E3 => map16(a, b, |x, y| ((x as u32 + y as u32 + 1) >> 1) as u16),
        0x1E4 => map16(a, b, |x, y| ((x as u32 * y as u32) >> 16) as u16),
        0x1E5 => map16(a, b, |x, y| ((s16(x) * s16(y)) >> 16) as u16),
        0x1E8 => map8(a, b, |x, y| sat8(s8(x) - s8(y))),
        0x1E9 => map16(a, b, |x, y| sat16(s16(x) - s16(y))),
        0x1EA => map16(a, b, |x, y| (x as i16).min(y as i16) as u16),
        0x1EB => a | b,
        0x1EC => map8(a, b, |x, y| sat8(s8(x) + s8(y))),
        0x1ED => map16(a, b, |x, y| sat16(s16(x) + s16(y))),
        0x1EE => map16(a, b, |x, y| (x as i16).max(y as i16) as u16),
        0x1EF => a ^ b,
        0x1F1 => shift(a, b, 16, 2),
        0x1F2 => shift(a, b, 32, 2),
        0x1F3 => shift(a, b, 64, 2),
        0x1F5 => {
            let m = |i| (s16(w(a, i)) * s16(w(b, i))) as u32;
            m(0).wrapping_add(m(1)) as u64 | (m(2).wrapping_add(m(3)) as u64) << 32
        }
        0x1F6 => {
            let (x, y) = (a.to_le_bytes(), b.to_le_bytes());
            (0..8).map(|i| (x[i] as i32 - y[i] as i32).unsigned_abs() as u64).sum()
        }
        0x1F8 => map8(a, b, |x, y| x.wrapping_sub(y)),
        0x1F9 => map16(a, b, |x, y| x.wrapping_sub(y)),
        0x1FA => map32(a, b, |x, y| x.wrapping_sub(y)),
        0x1FC => map8(a, b, |x, y| x.wrapping_add(y)),
        0x1FD => map16(a, b, |x, y| x.wrapping_add(y)),
        _ => map32(a, b, |x, y| x.wrapping_add(y)),
    }
}

/// Décalage par voies de `n` bits ; genre 0 droite, 1 droite arithmétique, 2 gauche.
pub fn shift(a: u64, count: u64, n: u32, kind: u32) -> u64 {
    if kind == 1 {
        let c = count.min(n as u64 - 1) as u32;
        return match n {
            16 => map16(a, 0, |x, _| ((x as i16) >> c) as u16),
            _ => map32(a, 0, |x, _| ((x as i32) >> c) as u32),
        };
    }
    if count >= n as u64 {
        return 0;
    }
    let c = count as u32;
    match (n, kind) {
        (16, 0) => map16(a, 0, |x, _| x >> c),
        (16, _) => map16(a, 0, |x, _| x << c),
        (32, 0) => map32(a, 0, |x, _| x >> c),
        (32, _) => map32(a, 0, |x, _| x << c),
        (_, 0) => a >> c,
        _ => a << c,
    }
}

fn sse_arith(c: &mut Cpu, i: &Insn, ea: u32) -> R<()> {
    let op = i.op as u8;
    let mut f = 0;
    let d = i.reg();
    if i.rep == 0xF3 {
        let b = c.xs_rm(i, ea)?;
        let r = lane(op, c.xmm[d][0], b, c.mxcsr, &mut f);
        c.sse_commit(f)?;
        c.xmm[d][0] = r;
    } else {
        let b = c.xm_rm(i, ea)?;
        let a = c.xmm[d];
        let r = std::array::from_fn(|k| lane(op, a[k], b[k], c.mxcsr, &mut f));
        c.sse_commit(f)?;
        c.xmm[d] = r;
    }
    Ok(())
}

pub fn exec(c: &mut Cpu, i: &Insn, ea: u32) -> R<()> {
    let d = i.reg();
    let scalar = i.rep == 0xF3;
    match i.op {
        // MOVUPS, MOVSS
        0x110 if scalar => {
            if i.is_mem() {
                c.xmm[d] = [c.rd32(ea)?, 0, 0, 0];
            } else {
                c.xmm[d][0] = c.xmm[i.rm()][0];
            }
        }
        0x111 if scalar => {
            if i.is_mem() {
                c.wr32(ea, c.xmm[d][0])?;
            } else {
                c.xmm[i.rm()][0] = c.xmm[d][0];
            }
        }
        0x110 | 0x128 => {
            c.xmm[d] = if i.is_mem() { c.rd128(ea, i.op == 0x128)? } else { c.xmm[i.rm()] };
        }
        0x111 | 0x129 | 0x12B => {
            if i.is_mem() {
                c.wr128(ea, c.xmm[d], i.op != 0x111)?;
            } else {
                c.xmm[i.rm()] = c.xmm[d];
            }
        }
        // MOVLPS / MOVHLPS, MOVHPS / MOVLHPS
        0x112 | 0x116 => {
            let v = if i.is_mem() {
                let v = c.rd64(ea)?;
                [v as u32, (v >> 32) as u32]
            } else {
                let s = c.xmm[i.rm()];
                if i.op == 0x112 {
                    [s[2], s[3]]
                } else {
                    [s[0], s[1]]
                }
            };
            let o = if i.op == 0x112 { 0 } else { 2 };
            c.xmm[d][o] = v[0];
            c.xmm[d][o + 1] = v[1];
        }
        0x113 | 0x117 => {
            let o = if i.op == 0x113 { 0 } else { 2 };
            let v = c.xmm[d][o] as u64 | (c.xmm[d][o + 1] as u64) << 32;
            c.wr64(ea, v)?;
        }
        0x114 | 0x115 => {
            let (a, b) = (c.xmm[d], c.xm_rm(i, ea)?);
            let o = if i.op == 0x114 { 0 } else { 2 };
            c.xmm[d] = [a[o], b[o], a[o + 1], b[o + 1]];
        }
        // CVTPI2PS, CVTSI2SS
        0x12A => {
            let rc = c.sse_env().rc;
            let mut f = 0;
            if scalar {
                let v = if i.is_mem() { c.rd32(ea)? } else { c.r[i.rm()] };
                let r = from_i32(v, rc, &mut f);
                c.sse_commit(f)?;
                c.xmm[d][0] = r;
            } else {
                c.mmx_enter()?;
                let v = c.mm_rm(i, ea)?;
                let r = [from_i32(v as u32, rc, &mut f), from_i32((v >> 32) as u32, rc, &mut f)];
                c.sse_commit(f)?;
                // Un opérande en mémoire ne touche pas la pile x87.
                if !i.is_mem() {
                    c.mmx_flat();
                }
                c.xmm[d][0] = r[0];
                c.xmm[d][1] = r[1];
            }
        }
        // CVTT, CVT vers entier
        0x12C | 0x12D => {
            let rc = if i.op == 0x12C { 3 } else { c.sse_env().rc };
            let mut f = 0;
            if scalar {
                let v = c.xs_rm(i, ea)?;
                let r = to_i32(v, rc, &mut f);
                c.sse_commit(f)?;
                c.r[d] = r;
            } else {
                c.mmx_enter()?;
                let v = if i.is_mem() {
                    let v = c.rd64(ea)?;
                    [v as u32, (v >> 32) as u32]
                } else {
                    [c.xmm[i.rm()][0], c.xmm[i.rm()][1]]
                };
                let r = to_i32(v[0], rc, &mut f) as u64 | (to_i32(v[1], rc, &mut f) as u64) << 32;
                c.sse_commit(f)?;
                c.mmx_flat();
                c.set_mm(d, r);
            }
        }
        // UCOMISS, COMISS
        0x12E | 0x12F => {
            let (a, b) = (c.xmm[d][0], c.xs_rm(i, ea)?);
            let mut f = 0;
            let un = nan(a) || nan(b);
            if un {
                if snan(a) || snan(b) || i.op == 0x12F {
                    f |= IE;
                }
            } else if den(a) || den(b) {
                f |= DE;
            }
            c.sse_commit(f)?;
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            c.set_arith(if un {
                ZF | PF | CF
            } else if x < y {
                CF
            } else if x == y {
                ZF
            } else {
                0
            });
        }
        0x150 => c.r[d] = (0..4).fold(0, |r, k| r | (c.xmm[i.rm()][k] >> 31) << k),
        0x152 | 0x153 => {
            let g = if i.op == 0x152 { rsqrt } else { rcp };
            if scalar {
                c.xmm[d][0] = g(c.xs_rm(i, ea)?);
            } else {
                c.xmm[d] = c.xm_rm(i, ea)?.map(g);
            }
        }
        0x154..=0x157 => {
            let (a, b) = (c.xmm[d], c.xm_rm(i, ea)?);
            c.xmm[d] = std::array::from_fn(|k| match i.op {
                0x154 => a[k] & b[k],
                0x155 => !a[k] & b[k],
                0x156 => a[k] | b[k],
                _ => a[k] ^ b[k],
            });
        }
        0x151 | 0x158 | 0x159 | 0x15C..=0x15F => return sse_arith(c, i, ea),
        0x1C2 => {
            let mut f = 0;
            if scalar {
                let b = c.xs_rm(i, ea)?;
                let r = cmp_lane(i.imm, c.xmm[d][0], b, &mut f);
                c.sse_commit(f)?;
                c.xmm[d][0] = r;
            } else {
                let b = c.xm_rm(i, ea)?;
                let a = c.xmm[d];
                let r = std::array::from_fn(|k| cmp_lane(i.imm, a[k], b[k], &mut f));
                c.sse_commit(f)?;
                c.xmm[d] = r;
            }
        }
        0x1C6 => {
            let (a, b) = (c.xmm[d], c.xm_rm(i, ea)?);
            let k = i.imm as usize;
            c.xmm[d] = [a[k & 3], a[k >> 2 & 3], b[k >> 4 & 3], b[k >> 6 & 3]];
        }
        0x1AE => match i.reg() {
            0 => fxsave(c, ea)?,
            1 => fxrstor(c, ea)?,
            2 => {
                let v = c.rd32(ea)?;
                if v & !0xFFBF != 0 {
                    return Err(Stop::Fault(EXC_GP));
                }
                c.mxcsr = v;
            }
            3 => c.wr32(ea, c.mxcsr)?,
            _ => {}
        },
        _ => return mmx(c, i, ea),
    }
    Ok(())
}

fn mmx(c: &mut Cpu, i: &Insn, ea: u32) -> R<()> {
    c.mmx_enter()?;
    let d = i.reg();
    match i.op {
        0x16E => {
            let v = if i.is_mem() { c.rd32(ea)? } else { c.r[i.rm()] };
            c.mmx_flat();
            c.set_mm(d, v as u64);
        }
        0x17E => {
            let v = c.mm(d) as u32;
            if i.is_mem() {
                c.wr32(ea, v)?;
            } else {
                c.r[i.rm()] = v;
            }
            c.mmx_flat();
        }
        0x16F => {
            let v = c.mm_rm(i, ea)?;
            c.mmx_flat();
            c.set_mm(d, v);
        }
        0x17F | 0x1E7 => {
            let v = c.mm(d);
            if i.is_mem() {
                c.wr64(ea, v)?;
                c.mmx_flat();
            } else {
                c.mmx_flat();
                c.set_mm(i.rm(), v);
            }
        }
        0x177 => {
            c.f_materialize();
            c.ftop = 0;
            c.fvalid = 0;
        }
        0x170 => {
            let b = c.mm_rm(i, ea)?;
            c.mmx_flat();
            let k = i.imm;
            c.set_mm(d, (0..4).fold(0, |r, j| r | (w(b, (k >> (2 * j) & 3) as usize) as u64) << (16 * j)));
        }
        0x171..=0x173 => {
            let r = i.rm();
            let n = [16, 32, 64][(i.op - 0x171) as usize];
            let kind = match i.reg() {
                2 => 0,
                4 => 1,
                _ => 2,
            };
            c.mmx_flat();
            let v = shift(c.mm(r), i.imm as u64, n, kind);
            c.set_mm(r, v);
        }
        0x1C4 => {
            let v = if i.is_mem() { c.rd16(ea)? } else { c.r[i.rm()] } as u16;
            c.mmx_flat();
            let s = 16 * (i.imm & 3);
            let a = c.mm(d);
            c.set_mm(d, a & !(0xFFFF << s) | (v as u64) << s);
        }
        0x1C5 => {
            let v = w(c.mm(i.rm()), (i.imm & 3) as usize);
            c.mmx_flat();
            c.r[d] = v as u32;
        }
        0x1D7 => {
            let v = c.mm(i.rm());
            c.mmx_flat();
            c.r[d] = (0..8).fold(0, |r, k| r | ((v >> (8 * k + 7) & 1) as u32) << k);
        }
        0x1F7 => {
            // MASKMOVQ : octets de mm(d) choisis par mm(rm), vers DS:EDI (`ea`).
            let (v, m) = (c.mm(d), c.mm(i.rm()));
            c.pre_write(ea, 8)?;
            for k in 0..8 {
                if m >> (8 * k + 7) & 1 != 0 {
                    c.wr8(ea.wrapping_add(k), (v >> (8 * k)) as u32 & 0xFF)?;
                }
            }
            c.mmx_flat();
        }
        _ => {
            // PUNPCKL* : la source en mémoire n'a que 32 bits.
            let b = if i.is_mem() && matches!(i.op, 0x160..=0x162) { c.rd32(ea)? as u64 } else { c.mm_rm(i, ea)? };
            c.mmx_flat();
            let a = c.mm(d);
            c.set_mm(d, mmx_op(i.op, a, b));
        }
    }
    Ok(())
}

fn fxsave(c: &mut Cpu, ea: u32) -> R<()> {
    if ea & 15 != 0 {
        return Err(Stop::Fault(EXC_GP));
    }
    c.pre_write(ea, 512)?;
    c.f_materialize();
    c.wr16(ea, c.fcw)?;
    c.wr16(ea + 2, c.fsw_full())?;
    c.wr16(ea + 4, c.fvalid)?;
    c.wr16(ea + 6, 0)?;
    for k in 2..6 {
        c.wr32(ea + 4 * k, 0)?;
    }
    c.wr32(ea + 24, c.mxcsr)?;
    c.wr32(ea + 28, 0xFFBF)?;
    for k in 0..8 {
        let p = (c.ftop + k) as usize & 7;
        let a = ea + 32 + 16 * k;
        c.wr64(a, c.fm[p])?;
        c.wr32(a + 8, c.fe[p] as u32)?;
        c.wr32(a + 12, 0)?;
        for j in 0..4 {
            c.wr32(ea + 160 + 16 * k + 4 * j, c.xmm[k as usize][j as usize])?;
        }
    }
    Ok(())
}

fn fxrstor(c: &mut Cpu, ea: u32) -> R<()> {
    if ea & 15 != 0 {
        return Err(Stop::Fault(EXC_GP));
    }
    let d = c.rd_bytes(ea, 288)?;
    let u16_ = |o: usize| u16::from_le_bytes([d[o], d[o + 1]]) as u32;
    let u32_ = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    if u32_(24) & !0xFFBF != 0 {
        return Err(Stop::Fault(EXC_GP));
    }
    c.fdbl = 0;
    c.mxcsr = u32_(24);
    let sw = u16_(2);
    c.ftop = sw >> 11 & 7;
    c.fsw = sw & 0xC7FF & !0x8080;
    c.set_fcw(u16_(0));
    c.fvalid = u16_(4) & 0xFF;
    for k in 0..8usize {
        let p = (c.ftop as usize + k) & 7;
        c.fm[p] = u32_(32 + 16 * k) as u64 | (u32_(36 + 16 * k) as u64) << 32;
        c.fe[p] = u16_(40 + 16 * k) as u16;
        for j in 0..4 {
            c.xmm[k][j] = u32_(160 + 16 * k + 4 * j);
        }
    }
    Ok(())
}
