//! Interpréteur de référence (essais et `--verify` seulement) et routines entières partagées.
use super::decode::*;
use super::*;

/// (a, b, GE) → résultat | GE << 32 | Q << 36.
pub fn media(op: M, imm: u32, a: u32, b: u32, ge: u32) -> u64 {
    let sat = |v: i64, n: u32| -> (u32, bool) {
        let (lo, hi) = (-(1i64 << (n - 1)), (1i64 << (n - 1)) - 1);
        (v.clamp(lo, hi) as u32, v < lo || v > hi)
    };
    let usat = |v: i64, n: u32| -> (u32, bool) {
        let hi = (1i64 << n) - 1;
        (v.clamp(0, hi) as u32, v < 0 || v > hi)
    };
    let keep = |r: u32| r as u64 | (ge as u64) << 32;
    let withq = |(r, q): (u32, bool)| r as u64 | (ge as u64) << 32 | (q as u64) << 36;
    match op {
        M::Par => par(imm, a, b, ge),
        M::Sel => {
            let m = (0..4).fold(0u32, |m, i| if ge >> i & 1 != 0 { m | 0xFF << (8 * i) } else { m });
            keep(a & m | b & !m)
        }
        M::Usad8 => keep((0..4).map(|i| ((a >> (8 * i) & 255) as i32 - (b >> (8 * i) & 255) as i32).unsigned_abs()).sum()),
        // QADD Rd, Rm, Rn : a = Rn, b = Rm.
        M::Qadd => withq(sat(b as i32 as i64 + a as i32 as i64, 32)),
        M::Qsub => withq(sat(b as i32 as i64 - a as i32 as i64, 32)),
        M::Qdadd | M::Qdsub => {
            let (d, q1) = sat(2 * (a as i32 as i64), 32);
            let d = d as i32 as i64;
            let (r, q2) = sat(b as i32 as i64 + if op == M::Qdadd { d } else { -d }, 32);
            withq((r, q1 || q2))
        }
        M::Ssat => withq(sat(b as i32 as i64, imm)),
        M::Usat => withq(usat(b as i32 as i64, imm)),
        M::Ssat16 | M::Usat16 => {
            let one = |v: u32| {
                let v = v as u16 as i16 as i64;
                if op == M::Ssat16 { sat(v, imm) } else { usat(v, imm) }
            };
            let (l, h) = (one(b), one(b >> 16));
            withq((l.0 & 0xFFFF | h.0 << 16, l.1 || h.1))
        }
        M::PkhBt => keep(a & 0xFFFF | b & 0xFFFF_0000),
        M::PkhTb => keep(a & 0xFFFF_0000 | b & 0xFFFF),
        M::Clz => keep(b.leading_zeros()),
        M::Rev => keep(b.swap_bytes()),
        M::Rev16 => keep((b >> 8 & 0x00FF_00FF) | (b & 0x00FF_00FF) << 8),
        M::Revsh => keep((b as u16).swap_bytes() as i16 as i32 as u32),
        M::Rbit => keep(b.reverse_bits()),
        M::Sdiv => keep(if b == 0 { 0 } else { (a as i32).wrapping_div(b as i32) as u32 }),
        M::Udiv => keep(if b == 0 { 0 } else { a / b }),
    }
}

fn par(imm: u32, a: u32, b: u32, ge: u32) -> u64 {
    let (k, o) = (imm >> 3, imm & 7);
    let signed = k < 4;
    let half = |v: u32, hi: bool| -> i32 {
        let v = if hi { v >> 16 } else { v } as u16;
        if signed { v as i16 as i32 } else { v as i32 }
    };
    let byte = |v: u32, i: u32| -> i32 {
        let v = (v >> (8 * i)) as u8;
        if signed { v as i8 as i32 } else { v as i32 }
    };
    let fin = |v: i32, bits: u32| -> u32 {
        let m = (1u32 << bits) - 1;
        (match k & 3 {
            1 => v as u32,
            2 if signed => v.clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1) as u32,
            2 => v.clamp(0, m as i32) as u32,
            _ => (v >> 1) as u32,
        }) & m
    };
    // GE : somme signée >= 0 ; non signée : retenue, ou absence d'emprunt.
    let flag = |v: i32, sub: bool, bits: u32| -> bool {
        if signed || sub { v >= 0 } else { v >= 1 << bits }
    };
    let mut g = 0u32;
    let r = match o {
        4 | 7 => {
            let mut r = 0;
            for i in 0..4 {
                let (x, y) = (byte(a, i), byte(b, i));
                let v = if o == 4 { x + y } else { x - y };
                r |= fin(v, 8) << (8 * i);
                g |= (flag(v, o == 7, 8) as u32) << i;
            }
            r
        }
        _ => {
            let (lo, hi, slo, shi) = match o {
                0 => (half(a, false) + half(b, false), half(a, true) + half(b, true), false, false),
                1 => (half(a, false) - half(b, true), half(a, true) + half(b, false), true, false),
                2 => (half(a, false) + half(b, true), half(a, true) - half(b, false), false, true),
                _ => (half(a, false) - half(b, false), half(a, true) - half(b, true), true, true),
            };
            g = if flag(lo, slo, 16) { 3 } else { 0 } | if flag(hi, shi, 16) { 12 } else { 0 };
            fin(lo, 16) | fin(hi, 16) << 16
        }
    };
    r as u64 | (if k & 3 == 1 { g } else { ge } as u64) << 32
}

/// Décalage : (résultat, retenue).
pub fn shift(v: u32, ty: u8, n: u32, c: u32) -> (u32, u32) {
    match ty {
        0 => match n {
            0 => (v, c),
            1..=31 => (v << n, v >> (32 - n) & 1),
            32 => (0, v & 1),
            _ => (0, 0),
        },
        1 => match n {
            0 => (v, c),
            1..=31 => (v >> n, v >> (n - 1) & 1),
            32 => (0, v >> 31),
            _ => (0, 0),
        },
        2 => match n {
            0 => (v, c),
            1..=31 => (((v as i32) >> n) as u32, v >> (n - 1) & 1),
            _ => (((v as i32) >> 31) as u32, v >> 31),
        },
        3 => {
            if n == 0 {
                (v, c)
            } else {
                let r = v.rotate_right(n & 31);
                (r, r >> 31)
            }
        }
        _ => (v >> 1 | c << 31, v & 1),
    }
}

pub fn cond(s: &Regs, c: u8) -> bool {
    let n = s.nf >> 31 != 0;
    let z = s.zf == 0;
    let cf = s.cf != 0;
    let v = s.vf >> 31 != 0;
    let r = match c >> 1 {
        0 => z,
        1 => cf,
        2 => n,
        3 => v,
        4 => cf && !z,
        5 => n == v,
        6 => n == v && !z,
        _ => return true,
    };
    r != (c & 1 != 0)
}

impl Cpu {
    /// PC vu par une instruction (bit Thumb ôté).
    fn rr(&self, i: u8, pc: u32) -> u32 {
        if i == 15 { (pc & !1).wrapping_add(if pc & 1 != 0 { 4 } else { 8 }) } else { self.s.r[i as usize & 15] }
    }
    fn sh(&self, sh: Sh, pc: u32) -> (u32, u32) {
        let c = self.s.cf;
        match sh {
            Sh::Imm(v, k) => (v, if k == 2 { c } else { k as u32 }),
            Sh::Reg(m, t, n) => shift(self.rr(m, pc), t, n as u32, c),
            Sh::RegReg(m, t, r) => shift(self.rr(m, pc), t, self.rr(r, pc) & 255, c),
        }
    }
    /// Écriture de PC avec changement de jeu d'instructions.
    pub fn bx(&mut self, v: u32) {
        self.s.r[15] = if v & 1 != 0 { v } else { v & !3 };
    }
    fn nz(&mut self, v: u32) {
        self.s.nf = v;
        self.s.zf = v;
    }

    /// Une instruction.
    pub fn step(&mut self) {
        let pc = self.s.r[15];
        let it = self.s.it;
        if !self.mem.ok(pc & !1, 2) {
            self.event = EV_BAD;
            self.code = pc;
            return;
        }
        let m = self.mem;
        let i = decode(pc, it, &|a| m.r16(a));
        self.s.it = it_next(&i.op, it);
        let next = pc.wrapping_add(i.len as u32);
        self.s.r[15] = next;
        if i.cond != 14 && !cond(&self.s, i.cond) {
            return;
        }
        self.exec(&i.op, pc, next);
    }

    fn exec(&mut self, op: &Op, pc: u32, next: u32) {
        let t = pc & 1;
        match *op {
            Op::Dp { op, s, rd, rn, sh } => {
                let (b, sc) = self.sh(sh, pc);
                let a = self.rr(rn, pc);
                let c = self.s.cf;
                let add = |x: u32, y: u32, c: u32| -> (u32, u32, u32) {
                    let w = x as u64 + y as u64 + c as u64;
                    let r = w as u32;
                    (r, (w >> 32) as u32, (x ^ r) & (y ^ r))
                };
                let (r, cf, vf) = match op {
                    D::And | D::Tst => (a & b, sc, self.s.vf),
                    D::Eor | D::Teq => (a ^ b, sc, self.s.vf),
                    D::Orr => (a | b, sc, self.s.vf),
                    D::Mov => (b, sc, self.s.vf),
                    D::Bic => (a & !b, sc, self.s.vf),
                    D::Mvn => (!b, sc, self.s.vf),
                    D::Orn => (a | !b, sc, self.s.vf),
                    D::Add | D::Cmn => add(a, b, 0),
                    D::Adc => add(a, b, c),
                    D::Sub | D::Cmp => add(a, !b, 1),
                    D::Sbc => add(a, !b, c),
                    D::Rsb => add(b, !a, 1),
                    D::Rsc => add(b, !a, c),
                };
                if s {
                    self.nz(r);
                    self.s.cf = cf;
                    self.s.vf = vf;
                }
                if !op.no_rd() {
                    if rd == 15 {
                        // A32 : change de jeu ; T32 : reste en Thumb.
                        if t != 0 {
                            self.s.r[15] = r | 1
                        } else {
                            self.bx(r)
                        }
                    } else {
                        self.s.r[rd as usize] = r;
                    }
                }
            }
            Op::Movt { rd, imm } => self.s.r[rd as usize] = self.s.r[rd as usize] & 0xFFFF | (imm as u32) << 16,
            Op::Mul { s, rd, rn, rm } => {
                let r = self.rr(rn, pc).wrapping_mul(self.rr(rm, pc));
                self.s.r[rd as usize] = r;
                if s {
                    self.nz(r);
                }
            }
            Op::Mla { s, sub, rd, rn, rm, ra } => {
                let p = self.rr(rn, pc).wrapping_mul(self.rr(rm, pc));
                let a = self.rr(ra, pc);
                let r = if sub { a.wrapping_sub(p) } else { a.wrapping_add(p) };
                self.s.r[rd as usize] = r;
                if s {
                    self.nz(r);
                }
            }
            Op::Mull { k, s, lo, hi, rn, rm } => {
                let (a, b) = (self.rr(rn, pc), self.rr(rm, pc));
                let (l, h) = (self.s.r[lo as usize], self.s.r[hi as usize]);
                let acc = l as u64 | (h as u64) << 32;
                let r = match k {
                    0 => a as u64 * b as u64,
                    1 => (a as u64 * b as u64).wrapping_add(acc),
                    2 => (a as i32 as i64 * b as i32 as i64) as u64,
                    3 => ((a as i32 as i64 * b as i32 as i64) as u64).wrapping_add(acc),
                    _ => a as u64 * b as u64 + l as u64 + h as u64,
                };
                self.s.r[lo as usize] = r as u32;
                self.s.r[hi as usize] = (r >> 32) as u32;
                if s {
                    self.s.nf = (r >> 32) as u32;
                    self.s.zf = (r != 0) as u32;
                }
            }
            Op::SmlaXy { rd, rn, rm, ra, x, y } => {
                let h = |v: u32, t: bool| if t { v as i32 >> 16 } else { v as i16 as i32 };
                let p = h(self.rr(rn, pc), x) * h(self.rr(rm, pc), y);
                let r = self.acc(p, ra);
                self.s.r[rd as usize] = r;
            }
            Op::SmlaW { rd, rn, rm, ra, y } => {
                let b = self.rr(rm, pc);
                let h = if y { b as i32 >> 16 } else { b as i16 as i32 };
                let p = ((self.rr(rn, pc) as i32 as i64 * h as i64) >> 16) as i32;
                let r = self.acc(p, ra);
                self.s.r[rd as usize] = r;
            }
            Op::SmlalXy { lo, hi, rn, rm, x, y } => {
                let h = |v: u32, t: bool| if t { v as i32 >> 16 } else { v as i16 as i32 };
                let p = h(self.rr(rn, pc), x) * h(self.rr(rm, pc), y);
                self.acc64(p as i64, lo, hi);
            }
            Op::Smlad { sub, x, rd, rn, rm, ra } => {
                let (a, b) = (self.rr(rn, pc), self.rr(rm, pc));
                let (p1, p2) = dual(a, b, x);
                let w = if sub { p1 as i64 - p2 as i64 } else { p1 as i64 + p2 as i64 };
                let w = w + if ra == 16 { 0 } else { self.s.r[ra as usize] as i32 as i64 };
                if w != w as i32 as i64 {
                    self.s.q = 1;
                }
                self.s.r[rd as usize] = w as u32;
            }
            Op::Smlald { sub, x, lo, hi, rn, rm } => {
                let (p1, p2) = dual(self.rr(rn, pc), self.rr(rm, pc), x);
                let w = if sub { p1 as i64 - p2 as i64 } else { p1 as i64 + p2 as i64 };
                self.acc64(w, lo, hi);
            }
            Op::Smmla { sub, r, rd, rn, rm, ra } => {
                let p = self.rr(rn, pc) as i32 as i64 * self.rr(rm, pc) as i32 as i64;
                let a = if ra == 16 { 0 } else { (self.s.r[ra as usize] as i32 as i64) << 32 };
                let w = if sub { a.wrapping_sub(p) } else { a.wrapping_add(p) };
                let w = if r { w.wrapping_add(0x8000_0000) } else { w };
                self.s.r[rd as usize] = (w >> 32) as u32;
            }
            Op::Usada8 { rd, rn, rm, ra } => {
                let r = media(M::Usad8, 0, self.rr(rn, pc), self.rr(rm, pc), 0) as u32;
                self.s.r[rd as usize] = r.wrapping_add(if ra == 16 { 0 } else { self.s.r[ra as usize] });
            }
            Op::Media { op, imm, rd, rn, rm, ty, amt } => {
                let b = shift(self.rr(rm, pc), ty, amt as u32, self.s.cf).0;
                let r = media(op, imm as u32, self.rr(rn, pc), b, self.s.ge);
                self.s.r[rd as usize] = r as u32;
                self.s.ge = (r >> 32 & 15) as u32;
                self.s.q |= (r >> 36 & 1) as u32;
            }
            Op::Ext { k, rd, rn, rm, rot } => {
                let v = self.rr(rm, pc).rotate_right(rot as u32);
                let a = if rn == 15 { 0 } else { self.s.r[rn as usize] };
                let r = match k {
                    0 | 4 => {
                        let e = |v: u32| if k == 0 { v as u8 as i8 as i32 as u32 } else { v as u8 as u32 };
                        (a.wrapping_add(e(v)) & 0xFFFF) | (a >> 16).wrapping_add(e(v >> 16)) << 16
                    }
                    2 => a.wrapping_add(v as i8 as i32 as u32),
                    3 => a.wrapping_add(v as i16 as i32 as u32),
                    6 => a.wrapping_add(v & 0xFF),
                    _ => a.wrapping_add(v & 0xFFFF),
                };
                self.s.r[rd as usize] = r;
            }
            Op::Bf { rd, rn, lsb, w } => {
                let m = (if w == 32 { u32::MAX } else { (1u32 << w) - 1 }) << lsb;
                let v = if rn == 16 { 0 } else { self.s.r[rn as usize] } << lsb;
                let d = &mut self.s.r[rd as usize];
                *d = *d & !m | v & m;
            }
            Op::Bfx { signed, rd, rn, lsb, w } => {
                let v = self.rr(rn, pc);
                let w = w.min(32 - lsb);
                let up = v << (32 - lsb - w);
                self.s.r[rd as usize] = if signed { (up as i32 >> (32 - w)) as u32 } else { up >> (32 - w) };
            }
            Op::Mem { load, sz, rt, rt2, rn, off, pre, wb, pc: lit } => {
                let base = if rn == 15 { lit } else { self.s.r[rn as usize] };
                let o = match off {
                    Off::Imm(i) => i as u32,
                    Off::Reg(m, ty, n, sub) => {
                        let v = shift(self.rr(m, pc), ty, n as u32, self.s.cf).0;
                        if sub { v.wrapping_neg() } else { v }
                    }
                };
                let moved = base.wrapping_add(o);
                let a = if pre { moved } else { base };
                if !self.check(a, sz.bytes()) {
                    return;
                }
                if load {
                    let v = match sz {
                        Sz::B => self.mem.r8(a) as u32,
                        Sz::Sb => self.mem.r8(a) as i8 as i32 as u32,
                        Sz::H => self.mem.r16(a) as u32,
                        Sz::Sh => self.mem.r16(a) as i16 as i32 as u32,
                        _ => self.mem.r32(a),
                    };
                    let v2 = if sz == Sz::D { self.mem.r32(a.wrapping_add(4)) } else { 0 };
                    if wb && rn != 15 {
                        self.s.r[rn as usize] = moved;
                    }
                    if rt == 15 {
                        self.bx(v);
                    } else {
                        self.s.r[rt as usize] = v;
                    }
                    if sz == Sz::D && rt2 != 15 {
                        self.s.r[rt2 as usize] = v2;
                    }
                } else {
                    self.note(a, sz.bytes());
                    let v = self.rr(rt, pc);
                    match sz.bytes() {
                        1 => self.mem.w8(a, v as u8),
                        2 => self.mem.w16(a, v as u16),
                        4 => self.mem.w32(a, v),
                        _ => {
                            let v2 = self.rr(rt2, pc);
                            self.mem.w32(a, v);
                            self.mem.w32(a.wrapping_add(4), v2);
                        }
                    }
                    if wb && rn != 15 {
                        self.s.r[rn as usize] = moved;
                    }
                }
            }
            Op::Ldm { load, rn, list, inc, before, wb } => {
                let n = list.count_ones();
                let base = self.rr(rn, pc);
                let lo = if inc { base.wrapping_add(if before { 4 } else { 0 }) } else { base.wrapping_sub(4 * n).wrapping_add(if before { 0 } else { 4 }) };
                let moved = if inc { base.wrapping_add(4 * n) } else { base.wrapping_sub(4 * n) };
                if n == 0 {
                    return;
                }
                if !self.check(lo, 4 * n) {
                    return;
                }
                let mut a = lo;
                if load {
                    let keep = list >> rn & 1 != 0;
                    if wb && !keep {
                        self.s.r[rn as usize] = moved;
                    }
                    for i in 0..16 {
                        if list >> i & 1 != 0 {
                            let v = self.mem.r32(a);
                            if i == 15 {
                                self.bx(v);
                            } else {
                                self.s.r[i] = v;
                            }
                            a = a.wrapping_add(4);
                        }
                    }
                } else {
                    self.note(lo, 4 * n);
                    for i in 0..16u8 {
                        if list >> i & 1 != 0 {
                            let v = self.rr(i, pc);
                            self.mem.w32(a, v);
                            a = a.wrapping_add(4);
                        }
                    }
                    if wb {
                        self.s.r[rn as usize] = moved;
                    }
                }
            }
            Op::Ldrex { sz, rt, rt2, rn, imm } => {
                let a = self.rr(rn, pc).wrapping_add(imm as u32);
                if !self.check(a, sz.bytes()) {
                    return;
                }
                self.ex_on = 1;
                self.ex_addr = a;
                self.s.r[rt as usize] = match sz.bytes() {
                    1 => self.mem.r8(a) as u32,
                    2 => self.mem.r16(a) as u32,
                    _ => self.mem.r32(a),
                };
                if sz == Sz::D {
                    self.s.r[rt2 as usize] = self.mem.r32(a.wrapping_add(4));
                }
            }
            Op::Strex { sz, rd, rt, rt2, rn, imm } => {
                let a = self.rr(rn, pc).wrapping_add(imm as u32);
                if !self.check(a, sz.bytes()) {
                    return;
                }
                let ok = self.ex_on != 0 && self.ex_addr == a;
                if ok {
                    self.note(a, sz.bytes());
                    let v = self.s.r[rt as usize];
                    match sz.bytes() {
                        1 => self.mem.w8(a, v as u8),
                        2 => self.mem.w16(a, v as u16),
                        4 => self.mem.w32(a, v),
                        _ => {
                            self.mem.w32(a, v);
                            self.mem.w32(a.wrapping_add(4), self.s.r[rt2 as usize]);
                        }
                    }
                }
                self.ex_on = 0;
                self.s.r[rd as usize] = !ok as u32;
            }
            Op::Clrex => self.ex_on = 0,
            Op::Swp { b, rt, rm, rn } => {
                let a = self.s.r[rn as usize];
                let n = if b { 1 } else { 4 };
                if !self.check(a, n) {
                    return;
                }
                self.note(a, n);
                let v = self.s.r[rm as usize];
                if b {
                    let o = self.mem.r8(a);
                    self.mem.w8(a, v as u8);
                    self.s.r[rt as usize] = o as u32;
                } else {
                    let o = self.mem.r32(a);
                    self.mem.w32(a, v);
                    self.s.r[rt as usize] = o;
                }
            }
            Op::B { target, link } => {
                if link {
                    self.s.r[14] = next;
                }
                self.s.r[15] = target;
            }
            Op::Bx { rm, link } => {
                let v = self.rr(rm, pc);
                if link {
                    self.s.r[14] = next;
                }
                self.bx(v);
            }
            Op::Cbz { nz, rn, target } => {
                if (self.s.r[rn as usize] != 0) == nz {
                    self.s.r[15] = target;
                }
            }
            Op::Tb { h, rn, rm } => {
                let a = self.rr(rn, pc).wrapping_add(self.s.r[rm as usize] << h as u32);
                if !self.check(a, 1 + h as u32) {
                    return;
                }
                let o = if h { self.mem.r16(a) as u32 } else { self.mem.r8(a) as u32 };
                self.s.r[15] = pc.wrapping_add(4).wrapping_add(2 * o);
            }
            Op::Svc(n) => {
                self.event = EV_SVC;
                self.code = n;
            }
            Op::Bkpt(n) => {
                self.event = EV_BKPT;
                self.code = n;
            }
            Op::Udf => {
                self.event = EV_UDF;
                self.code = pc;
            }
            Op::Nop | Op::It(_) => {}
            Op::Mrs { rd } => self.s.r[rd as usize] = self.s.apsr() | 0x10,
            Op::Msr { mask, sh } => {
                let v = self.sh(sh, pc).0;
                if mask & 1 != 0 {
                    self.s.set_nzcv(v);
                    self.s.q = v >> 27 & 1;
                }
                if mask & 2 != 0 {
                    self.s.ge = v >> 16 & 15;
                }
            }
            Op::MrcTls { rd, rw } => {
                let v = if rw { self.s.tls_rw } else { self.s.tls_ro };
                if rd != 15 {
                    self.s.r[rd as usize] = v;
                }
            }
            Op::McrTls { rd } => self.s.tls_rw = self.s.r[rd as usize],
            Op::Vfp { op, dbl, d, n, m, imm } => vfp::exec(&mut self.s, op, dbl, d, n, m, imm),
            Op::VmovImm { dbl, d, bits } => vfp::set(&mut self.s, dbl, d, bits),
            Op::VmovS { to_core, rt, s } => {
                if to_core {
                    let v = self.s.s(s as usize);
                    self.s.r[rt as usize] = v;
                } else {
                    let v = self.rr(rt, pc);
                    self.s.set_s(s as usize, v);
                }
            }
            Op::Vmov2 { to_core, dbl, rt, rt2, m } => {
                let (a, b) = if dbl { (2 * m as usize, 2 * m as usize + 1) } else { (m as usize, (m as usize + 1) & 31) };
                if to_core {
                    let (x, y) = (self.s.s(a), self.s.s(b));
                    self.s.r[rt as usize] = x;
                    self.s.r[rt2 as usize] = y;
                } else {
                    let (x, y) = (self.s.r[rt as usize], self.s.r[rt2 as usize]);
                    self.s.set_s(a, x);
                    self.s.set_s(b, y);
                }
            }
            Op::VmovLane { to_core, u, size, rt, d, idx } => {
                let bits = 8u32 << size;
                let sh = bits * idx as u32;
                let mask = ((1u64 << bits) - 1) << sh;
                if to_core {
                    let v = ((self.s.d[d as usize] & mask) >> sh) as u32;
                    self.s.r[rt as usize] = if u || size == 2 { v } else { ((v << (32 - bits)) as i32 >> (32 - bits)) as u32 };
                } else {
                    let v = (self.s.r[rt as usize] as u64) << sh & mask;
                    let x = &mut self.s.d[d as usize];
                    *x = *x & !mask | v;
                }
            }
            Op::VdupR { q, size, rt, d } => {
                let v = self.s.r[rt as usize] as u64;
                let r = match size {
                    0 => (v & 0xFF) * 0x0101_0101_0101_0101,
                    1 => (v & 0xFFFF) * 0x0001_0001_0001_0001,
                    _ => v | v << 32,
                };
                self.s.d[d as usize] = r;
                if q {
                    self.s.d[d as usize + 1 & 31] = r;
                }
            }
            Op::Vmrs { rt, reg } => {
                let v = vmrs(&self.s, reg);
                if rt == 15 {
                    self.s.set_nzcv(v);
                } else {
                    self.s.r[rt as usize] = v;
                }
            }
            Op::Vmsr { rt, reg } => {
                let v = self.s.r[rt as usize];
                vmsr(&mut self.s, reg, v);
            }
            Op::Vldr { load, dbl, d, rn, off, pc: lit } => {
                let a = if rn == 15 { lit } else { self.s.r[rn as usize] }.wrapping_add(off as u32);
                let n = if dbl { 8 } else { 4 };
                if !self.check(a, n) {
                    return;
                }
                if load {
                    let v = if dbl { self.mem.r64(a) } else { self.mem.r32(a) as u64 };
                    vfp::set(&mut self.s, dbl, d, v);
                } else {
                    self.note(a, n);
                    let v = vfp::get(&self.s, dbl, d);
                    if dbl {
                        self.mem.w64(a, v)
                    } else {
                        self.mem.w32(a, v as u32)
                    }
                }
            }
            Op::Vldm { load, dbl, d, n, rn, inc, wb, words } => {
                let base = self.rr(rn, pc);
                let bytes = 4 * words as u32;
                let lo = if inc { base } else { base.wrapping_sub(bytes) };
                let eb = if dbl { 8 } else { 4 };
                if !self.check(lo, eb * n as u32) {
                    return;
                }
                if !load {
                    self.note(lo, eb * n as u32);
                }
                for k in 0..n {
                    let a = lo.wrapping_add(eb * k as u32);
                    if load {
                        let v = if dbl { self.mem.r64(a) } else { self.mem.r32(a) as u64 };
                        vfp::set(&mut self.s, dbl, d + k, v);
                    } else {
                        let v = vfp::get(&self.s, dbl, d + k);
                        if dbl {
                            self.mem.w64(a, v)
                        } else {
                            self.mem.w32(a, v as u32)
                        }
                    }
                }
                if wb && rn != 15 {
                    self.s.r[rn as usize] = if inc { base.wrapping_add(bytes) } else { lo };
                }
            }
            Op::Neon(n) => neon::exec(&mut self.s, &n),
            Op::NeonImm { k, q, d, imm } => {
                for i in 0..1 + q as usize {
                    let x = &mut self.s.d[d as usize + i & 31];
                    *x = match k {
                        0 | 1 => imm,
                        2 => *x | imm,
                        _ => *x & !imm,
                    };
                }
            }
            Op::NeonLd(n) => {
                let a = self.s.r[n.rn as usize];
                neon::load_store(self, &n, a);
                if n.rm != 15 && self.event != EV_FAULT {
                    let o = if n.rm == 13 { n.bytes() } else { self.s.r[n.rm as usize] };
                    self.s.r[n.rn as usize] = a.wrapping_add(o);
                }
            }
        }
    }

    fn acc(&mut self, p: i32, ra: u8) -> u32 {
        if ra == 16 {
            return p as u32;
        }
        let w = p as i64 + self.s.r[ra as usize] as i32 as i64;
        if w != w as i32 as i64 {
            self.s.q = 1;
        }
        w as u32
    }
    fn acc64(&mut self, p: i64, lo: u8, hi: u8) {
        let a = self.s.r[lo as usize] as u64 | (self.s.r[hi as usize] as u64) << 32;
        let r = a.wrapping_add(p as u64);
        self.s.r[lo as usize] = r as u32;
        self.s.r[hi as usize] = (r >> 32) as u32;
    }
}

fn dual(a: u32, b: u32, x: bool) -> (i32, i32) {
    let b = if x { b.rotate_right(16) } else { b };
    ((a as i16 as i32) * (b as i16 as i32), (a as i32 >> 16) * (b as i32 >> 16))
}

pub fn vmrs(s: &Regs, reg: u8) -> u32 {
    match reg {
        1 => s.fpscr | s.fnzcv | ((s.qc != 0) as u32) << 27,
        // Cortex-A9 : FPSID, MVFR1, MVFR0, FPEXC.
        0 => 0x4103_3094,
        6 => 0x0111_1111,
        7 => 0x1011_0222,
        8 => 0x4000_0000,
        _ => 0,
    }
}
pub fn vmsr(s: &mut Regs, reg: u8, v: u32) {
    if reg == 1 {
        s.fpscr = v & 0x07F7_9F9F;
        s.fnzcv = v & 0xF000_0000;
        s.qc = v >> 27 & 1;
    }
}
