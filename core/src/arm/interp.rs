//! Interpréteur de référence des ARM7TDMI et ARM946E-S (essais et `--verify` : jamais utilisé en jeu).
use super::decode::{self, Alu, Instr, Kind, Op2, Shift, Size, TAKEN};
use super::*;

/// Valeur et retenue d'un décalage constant.
fn shift_const(v: u32, ty: Shift, n: u32, c: u32) -> (u32, u32) {
    match ty {
        Shift::Lsl if n == 0 => (v, c),
        Shift::Lsl => (v << n, v >> (32 - n) & 1),
        Shift::Lsr if n == 32 => (0, v >> 31),
        Shift::Lsr => (v >> n, v >> (n - 1) & 1),
        Shift::Asr if n == 32 => ((v as i32 >> 31) as u32, v >> 31),
        Shift::Asr => ((v as i32 >> n) as u32, v >> (n - 1) & 1),
        Shift::Ror => (v.rotate_right(n), v >> (n - 1) & 1),
        Shift::Rrx => (v >> 1 | c << 31, v & 1),
    }
}
/// Décalage par un registre : 0 à 255.
fn shift_reg(v: u32, ty: Shift, n: u32, c: u32) -> (u32, u32) {
    if n == 0 {
        return (v, c);
    }
    match ty {
        Shift::Lsl if n < 32 => (v << n, v >> (32 - n) & 1),
        Shift::Lsl => (0, if n == 32 { v & 1 } else { 0 }),
        Shift::Lsr if n < 32 => (v >> n, v >> (n - 1) & 1),
        Shift::Lsr => (0, if n == 32 { v >> 31 } else { 0 }),
        Shift::Asr if n < 32 => ((v as i32 >> n) as u32, v >> (n - 1) & 1),
        Shift::Asr => ((v as i32 >> 31) as u32, v >> 31),
        _ => {
            let r = v.rotate_right(n & 31);
            (r, r >> 31)
        }
    }
}

impl Arm {
    pub fn cond(&self, c: u8) -> bool {
        let (n, z, cf, v) = (self.nf >> 31 != 0, self.zf == 0, self.c != 0, self.vf >> 31 != 0);
        match c {
            0 => z,
            1 => !z,
            2 => cf,
            3 => !cf,
            4 => n,
            5 => !n,
            6 => v,
            7 => !v,
            8 => cf && !z,
            9 => !cf || z,
            10 => n == v,
            11 => n != v,
            12 => !z && n == v,
            13 => z || n != v,
            14 => true,
            _ => false,
        }
    }
    fn nz(&mut self, v: u32) {
        self.nf = v;
        self.zf = v;
    }
    /// Addition avec retenue ; pose C et V si `s`.
    fn adc(&mut self, a: u32, b: u32, c: u32, s: bool) -> u32 {
        let t = a as u64 + b as u64 + c as u64;
        let r = t as u32;
        if s {
            self.c = (t >> 32) as u32;
            self.vf = (a ^ r) & (b ^ r);
        }
        r
    }

    /// Une instruction ; rend ses cycles. Les demandes (exceptions, CPSR) sont traitées aussitôt.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        let pc = self.r[15];
        let thumb = self.t != 0;
        let w = bus.fetch(pc, thumb);
        let i = if thumb { decode::thumb(w, self.v5) } else { decode::arm(w, self.v5) };
        self.exec(bus, i, pc)
    }

    pub fn exec<B: Bus>(&mut self, bus: &mut B, i: Instr, pc: u32) -> u32 {
        let thumb = self.t != 0;
        let size = if thumb { 2 } else { 4 };
        let next = pc.wrapping_add(size);
        let mut cost = decode::cost(&i.kind, self.v5);
        if i.cond != 14 && !self.cond(i.cond) {
            self.r[15] = next;
            return cost;
        }
        // Pendant l'instruction, r[15] porte l'avance du pipeline.
        self.r[15] = pc.wrapping_add(size * 2);
        let seq = self.r[15];
        let mut jump: Option<u32> = None;
        let v5 = self.v5;
        match i.kind {
            Kind::Nop => {}
            Kind::Alu { op, s, rd, rn, op2 } => {
                let (b, sc) = self.operand(op2);
                let a = match op2 {
                    Op2::RegSh(..) if rn == 15 => self.r[15].wrapping_add(4),
                    _ => self.r[rn as usize],
                };
                let restore = s && rd == 15 && !thumb;
                // Formes P obsolètes : le CPSR revient du SPSR (ARMv4).
                let fl = s && !(restore && !op.is_test());
                let c = self.c;
                let r = match op {
                    Alu::And | Alu::Tst => a & b,
                    Alu::Eor | Alu::Teq => a ^ b,
                    Alu::Sub | Alu::Cmp => self.adc(a, !b, 1, fl),
                    Alu::Rsb => self.adc(b, !a, 1, fl),
                    Alu::Add | Alu::Cmn => self.adc(a, b, 0, fl),
                    Alu::Adc => self.adc(a, b, c, fl),
                    Alu::Sbc => self.adc(a, !b, c, fl),
                    Alu::Rsc => self.adc(b, !a, c, fl),
                    Alu::Orr => a | b,
                    Alu::Mov => b,
                    Alu::Bic => a & !b,
                    Alu::Mvn => !b,
                };
                if fl {
                    self.nz(r);
                    if op.logical() {
                        self.c = sc;
                    }
                }
                if op.is_test() {
                    if restore && !v5 {
                        let sp = self.get_spsr();
                        self.r[15] = next;
                        let t = self.t;
                        self.set_cpsr(sp | 0x10);
                        self.t = t;
                        self.r[15] = next;
                        return cost;
                    }
                } else if rd == 15 {
                    jump = Some(if thumb { r & !1 } else { r & !3 });
                    if restore {
                        self.r[15] = r;
                        self.pending = P_RESTORE;
                        self.do_pending();
                        return cost + TAKEN;
                    }
                } else {
                    self.r[rd as usize] = r;
                }
            }
            Kind::AddPc { rd, imm } => self.r[rd as usize] = (self.r[15] & !3).wrapping_add(imm),
            Kind::Mul { acc, s, rd, rn, rs, rm } => {
                let mut r = self.r[rm as usize].wrapping_mul(self.r[rs as usize]);
                if acc {
                    r = r.wrapping_add(self.r[rn as usize]);
                }
                self.set(rd, r);
                if s {
                    self.nz(r);
                }
            }
            Kind::MulLong { signed, acc, s, lo, hi, rs, rm } => {
                let (a, b) = (self.r[rm as usize], self.r[rs as usize]);
                let mut r = if signed { (a as i32 as i64 * b as i32 as i64) as u64 } else { a as u64 * b as u64 };
                if acc {
                    r = r.wrapping_add((self.r[hi as usize] as u64) << 32 | self.r[lo as usize] as u64);
                }
                self.set(lo, r as u32);
                self.set(hi, (r >> 32) as u32);
                if s {
                    self.nf = (r >> 32) as u32;
                    self.zf = (r >> 32) as u32 | r as u32;
                }
            }
            Kind::SmlaXy { acc, rd, rn, rs, rm, x, y } => {
                let p = half(self.r[rm as usize], x) * half(self.r[rs as usize], y);
                let r = if acc { self.qacc(p, self.r[rn as usize]) } else { p as u32 };
                self.set(rd, r);
            }
            Kind::SmlaW { acc, rd, rn, rs, rm, y } => {
                let p = (self.r[rm as usize] as i32 as i64 * half(self.r[rs as usize], y) as i64 >> 16) as i32;
                let r = if acc { self.qacc(p, self.r[rn as usize]) } else { p as u32 };
                self.set(rd, r);
            }
            Kind::SmlalXy { lo, hi, rs, rm, x, y } => {
                let p = (half(self.r[rm as usize], x) * half(self.r[rs as usize], y)) as i64 as u64;
                let r = ((self.r[hi as usize] as u64) << 32 | self.r[lo as usize] as u64).wrapping_add(p);
                self.set(lo, r as u32);
                self.set(hi, (r >> 32) as u32);
            }
            Kind::Clz { rd, rm } => {
                let v = self.r[rm as usize].leading_zeros();
                self.set(rd, v);
            }
            Kind::Qadd { sub, double, rd, rm, rn } => {
                let mut b = self.r[rn as usize] as i32;
                if double {
                    b = self.sat(b as i64 * 2);
                }
                let a = self.r[rm as usize] as i32;
                let r = self.sat(if sub { a as i64 - b as i64 } else { a as i64 + b as i64 });
                self.set(rd, r as u32);
            }
            Kind::Mem { load, size, rd, rn, off, up, pre, wb } => {
                let (o, _) = self.operand(off);
                let base = if thumb && rn == 15 { self.r[15] & !3 } else { self.r[rn as usize] };
                let moved = if up { base.wrapping_add(o) } else { base.wrapping_sub(o) };
                let a = if pre { moved } else { base };
                if load {
                    let v = match size {
                        Size::B => bus.read(a, 1),
                        Size::Sb => bus.read(a, 1) as i8 as u32,
                        Size::H if v5 => bus.read(a & !1, 2),
                        Size::H => bus.read(a & !1, 2).rotate_right((a & 1) * 8),
                        Size::Sh if v5 || a & 1 == 0 => bus.read(a & !1, 2) as i16 as u32,
                        Size::Sh => (bus.read(a & !1, 2) >> 8) as u8 as i8 as u32,
                        Size::W | Size::D => rotate_read(bus.read(a & !3, 4), if size == Size::W { a } else { 0 }),
                    };
                    if wb && rn != 15 {
                        self.r[rn as usize] = moved;
                    }
                    if size == Size::D {
                        let v2 = bus.read((a & !3).wrapping_add(4), 4);
                        self.r[rd as usize] = v;
                        if rd == 14 {
                            jump = Some(v2 & !3);
                        } else {
                            self.r[rd as usize + 1] = v2;
                        }
                    } else if rd == 15 {
                        jump = Some(if size == Size::W { self.load_pc(v) } else { v & !3 });
                    } else {
                        self.r[rd as usize] = v;
                    }
                } else {
                    let v = if rd == 15 { self.r[15].wrapping_add(4) } else { self.r[rd as usize] };
                    match size {
                        Size::B | Size::Sb => bus.write(a, 1, v & 0xFF),
                        Size::H | Size::Sh => bus.write(a & !1, 2, v & 0xFFFF),
                        Size::W => bus.write(a & !3, 4, v),
                        Size::D => {
                            let v2 = if rd == 14 { self.r[15].wrapping_add(4) } else { self.r[rd as usize + 1] };
                            bus.write(a & !3, 4, v);
                            bus.write((a & !3).wrapping_add(4), 4, v2);
                        }
                    }
                    if wb && rn != 15 {
                        self.r[rn as usize] = moved;
                    }
                }
            }
            Kind::Multi { load, rn, list, up, pre, wb, s } => {
                let empty = list == 0;
                let list = if empty && !v5 { 0x8000 } else { list };
                let n = if empty { 16 } else { list.count_ones() };
                let base = self.r[rn as usize];
                let end = if up { base.wrapping_add(n * 4) } else { base.wrapping_sub(n * 4) };
                let mut a = match (up, pre) {
                    (true, false) => base,
                    (true, true) => base.wrapping_add(4),
                    (false, true) => end,
                    (false, false) => end.wrapping_add(4),
                };
                let inlist = list >> rn & 1 != 0;
                let user = s && !(load && list & 0x8000 != 0);
                if load {
                    let after = v5 && inlist && !thumb && (list == 1 << rn || list >> rn > 1);
                    if wb && rn != 15 && !after {
                        self.r[rn as usize] = end;
                    }
                    for r in 0..16 {
                        if list >> r & 1 == 0 {
                            continue;
                        }
                        let v = bus.read(a & !3, 4);
                        a = a.wrapping_add(4);
                        if r == 15 {
                            if s {
                                self.r[15] = v;
                                self.pending = P_RESTORE;
                            } else {
                                jump = Some(self.load_pc(v));
                            }
                        } else if user {
                            self.set_user(r, v);
                        } else {
                            self.r[r] = v;
                        }
                    }
                    if wb && rn != 15 && after {
                        self.r[rn as usize] = end;
                    }
                    if self.pending != 0 {
                        self.do_pending();
                        return cost + TAKEN;
                    }
                } else {
                    for r in 0..16usize {
                        if list >> r & 1 == 0 {
                            continue;
                        }
                        let v = if r == 15 {
                            self.r[15].wrapping_add(if thumb { 2 } else { 4 })
                        } else if r == rn as usize && !v5 && wb && list & ((1 << r) - 1) != 0 {
                            end
                        } else if user {
                            self.get_user(r)
                        } else {
                            self.r[r]
                        };
                        bus.write(a & !3, 4, v);
                        a = a.wrapping_add(4);
                    }
                    if wb && rn != 15 {
                        self.r[rn as usize] = end;
                    }
                }
            }
            Kind::Swp { byte, rd, rn, rm } => {
                let a = self.r[rn as usize];
                let src = if rm == 15 { self.r[15].wrapping_add(4) } else { self.r[rm as usize] };
                let v = if byte {
                    let v = bus.read(a, 1);
                    bus.write(a, 1, src & 0xFF);
                    v
                } else {
                    let v = rotate_read(bus.read(a & !3, 4), a);
                    bus.write(a & !3, 4, src);
                    v
                };
                if rd == 15 {
                    jump = Some(v & !3);
                } else {
                    self.r[rd as usize] = v;
                }
            }
            Kind::Mrs { spsr, rd } => {
                let v = if spsr { self.get_spsr() } else { self.cpsr() };
                self.set(rd, v);
            }
            Kind::Msr { spsr, mask, op2 } => {
                let (v, _) = self.operand(op2);
                if spsr {
                    let n = self.get_spsr() & !mask | v & mask;
                    self.set_spsr(n);
                } else {
                    self.r[15] = next;
                    self.msr_cpsr(v, mask);
                }
            }
            Kind::B { off, link } => {
                if link {
                    self.r[14] = next;
                }
                jump = Some(seq.wrapping_add(off as u32));
            }
            Kind::BlxImm { off } => {
                self.r[14] = next;
                self.t = 1;
                jump = Some(seq.wrapping_add(off as u32));
            }
            Kind::Bx { rm, link } => {
                let v = self.r[rm as usize];
                if link {
                    self.r[14] = next | thumb as u32;
                }
                self.t = v & 1;
                jump = Some(if v & 1 != 0 { v & !1 } else { v & !3 });
            }
            Kind::BlHi { off } => self.r[14] = seq.wrapping_add(off as u32),
            Kind::BlLo { off, blx } => {
                let t = self.r[14].wrapping_add(off);
                self.r[14] = next | 1;
                if blx {
                    self.t = 0;
                    jump = Some(t & !3);
                } else {
                    jump = Some(t & !1);
                }
            }
            Kind::Swi | Kind::Undef | Kind::Bkpt => {
                self.pending = match i.kind {
                    Kind::Swi => P_SWI,
                    Kind::Undef => P_UNDEF,
                    _ => P_PABT,
                };
                self.r[15] = next;
                self.do_pending();
                return cost + TAKEN;
            }
            Kind::Mrc { rd, reg } => {
                let v = bus.cp15_read(self, reg);
                if rd == 15 {
                    self.set_flags_nzcv(v);
                } else {
                    self.r[rd as usize] = v;
                }
            }
            Kind::Mcr { rd, reg } => {
                let v = self.r[rd as usize];
                self.r[15] = next;
                bus.cp15_write(self, reg, v);
            }
        }
        match jump {
            Some(t) => {
                cost += TAKEN;
                self.r[15] = t;
            }
            None => self.r[15] = next,
        }
        cost
    }

    pub fn set_flags_nzcv(&mut self, v: u32) {
        self.nf = v;
        self.zf = !v & 0x4000_0000;
        self.c = v >> 29 & 1;
        self.vf = v << 3;
    }
    /// Destination d'un calcul : r15 n'est pas une destination documentée (ignorée).
    fn set(&mut self, rd: u8, v: u32) {
        if rd != 15 {
            self.r[rd as usize] = v;
        }
    }
    fn load_pc(&mut self, v: u32) -> u32 {
        if self.interwork != 0 {
            self.t = v & 1;
        }
        if self.t != 0 {
            v & !1
        } else {
            v & !3
        }
    }
    fn operand(&self, o: Op2) -> (u32, u32) {
        match o {
            Op2::Imm(v, c) => (v, c.map_or(self.c, |c| c as u32)),
            Op2::Sh(rm, ty, n) => shift_const(self.r[rm as usize], ty, n as u32, self.c),
            Op2::RegSh(rm, ty, rs) => {
                let v = self.r[rm as usize].wrapping_add(if rm == 15 { 4 } else { 0 });
                let n = self.r[rs as usize];
                shift_reg(v, ty, n & 0xFF, self.c)
            }
        }
    }
    fn sat(&mut self, v: i64) -> i32 {
        let r = v.clamp(i32::MIN as i64, i32::MAX as i64);
        if r != v {
            self.q = 1;
        }
        r as i32
    }
    /// Accumulation des SMLA : Q en cas de dépassement, sans saturer.
    fn qacc(&mut self, p: i32, n: u32) -> u32 {
        let t = p as i64 + n as i32 as i64;
        if t as i32 as i64 != t {
            self.q = 1;
        }
        t as u32
    }
}

fn half(v: u32, top: bool) -> i32 {
    if top {
        v as i32 >> 16
    } else {
        v as i16 as i32
    }
}
