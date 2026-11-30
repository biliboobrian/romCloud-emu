//! Processeur 6502 de la NES (Ricoh 2A03, sans mode décimal) : décodage partagé avec le recompilateur et
//! interpréteur de référence, qui ne sert qu'aux essais (trace de nestest, comparaison bloc par bloc).
//! Instructions non officielles stables comprises ; les instables (XAA, SHA, SHX, SHY, TAS, LAS) ne font rien.

pub trait Bus6502 {
    fn read(&mut self, a: u16) -> u8;
    /// Vrai si le bloc en cours doit s'arrêter (code ou pages changés, DMA, interruption).
    fn write(&mut self, a: u16, v: u8) -> bool;
}

pub const CF: u8 = 1;
pub const ZF: u8 = 2;
pub const IF: u8 = 4;
pub const DF: u8 = 8;
pub const VF: u8 = 0x40;
pub const NF: u8 = 0x80;

#[repr(C)]
#[derive(Clone, Default)]
pub struct Cpu {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub s: u8,
    /// Drapeaux (bits 4 et 5 toujours nuls ici).
    pub p: u8,
    pub jammed: u8,
    pub pc: u16,
    /// Cycles écoulés depuis le début du bloc, à l'accès mémoire en cours.
    pub cyc: u32,
    pub helpers: [usize; 2],
    /// Mémoire interne (2 Ko), lue directement par le code recompilé.
    pub ram: usize,
}

pub mod offsets {
    use super::Cpu;
    use std::mem::offset_of;
    pub const A: i32 = offset_of!(Cpu, a) as i32;
    pub const X: i32 = offset_of!(Cpu, x) as i32;
    pub const Y: i32 = offset_of!(Cpu, y) as i32;
    pub const S: i32 = offset_of!(Cpu, s) as i32;
    pub const P: i32 = offset_of!(Cpu, p) as i32;
    pub const JAMMED: i32 = offset_of!(Cpu, jammed) as i32;
    pub const PC: i32 = offset_of!(Cpu, pc) as i32;
    pub const CYC: i32 = offset_of!(Cpu, cyc) as i32;
    pub const HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
    pub const RAM: i32 = offset_of!(Cpu, ram) as i32;
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Imp,
    Acc,
    Imm,
    Zp,
    Zpx,
    Zpy,
    Abs,
    Abx,
    Aby,
    Ind,
    Inx,
    Iny,
    Rel,
}

#[derive(Clone, Copy, PartialEq, Debug)]
#[rustfmt::skip]
pub enum Op {
    Ora, And, Eor, Adc, Sta, Lda, Cmp, Sbc,
    Asl, Rol, Lsr, Ror, Stx, Ldx, Dec, Inc,
    Bit, Sty, Ldy, Cpy, Cpx,
    Brk, Jsr, Rti, Rts, Jmp, Php, Plp, Pha, Pla,
    Dey, Tay, Iny, Inx, Txa, Txs, Tax, Tsx, Dex, Tya, Nop, Kil,
    /// Drapeau posé (vrai) ou retiré : C, I, D, V.
    Flag(u8, bool),
    /// Saut si le drapeau a cette valeur.
    Branch(u8, bool),
    Slo, Rla, Sre, Rra, Sax, Lax, Dcp, Isb, Anc, Alr, Arr, Sbx,
}

/// Instruction `op` : opération et mode d'adressage.
pub fn decode(op: u8) -> (Op, Mode) {
    use Mode::*;
    use Op::*;
    let (a, b, c) = ((op >> 5) as usize, ((op >> 2) & 7) as usize, op & 3);
    match c {
        1 => {
            let o = [Ora, And, Eor, Adc, Sta, Lda, Cmp, Sbc][a];
            (if op == 0x89 { Nop } else { o }, [Mode::Inx, Zp, Imm, Abs, Mode::Iny, Zpx, Aby, Abx][b])
        }
        2 => {
            let o = [Asl, Rol, Lsr, Ror, Stx, Ldx, Dec, Op::Inc][a];
            let y = a == 4 || a == 5;
            match b {
                0 => match a {
                    0..=3 => (Kil, Imp),
                    5 => (Ldx, Imm),
                    _ => (Nop, Imm),
                },
                1 => (o, Zp),
                2 => match a {
                    0..=3 => (o, Acc),
                    4 => (Txa, Imp),
                    5 => (Tax, Imp),
                    6 => (Dex, Imp),
                    _ => (Nop, Imp),
                },
                3 => (o, Abs),
                4 => (Kil, Imp),
                5 => (o, if y { Zpy } else { Zpx }),
                6 => match a {
                    4 => (Txs, Imp),
                    5 => (Tsx, Imp),
                    _ => (Nop, Imp),
                },
                _ => match a {
                    4 => (Nop, Aby),
                    5 => (o, Aby),
                    _ => (o, Abx),
                },
            }
        }
        3 => {
            let o = [Slo, Rla, Sre, Rra, Sax, Lax, Dcp, Isb][a];
            let y = a == 4 || a == 5;
            match b {
                0 => (o, Mode::Inx),
                1 => (o, Zp),
                2 => ([Anc, Anc, Alr, Arr, Nop, Lax, Sbx, Sbc][a], Imm),
                3 => (o, Abs),
                4 => (if a == 4 { Nop } else { o }, Mode::Iny),
                5 => (o, if y { Zpy } else { Zpx }),
                6 => (if y { Nop } else { o }, Aby),
                _ => match a {
                    4 => (Nop, Aby),
                    5 => (o, Aby),
                    _ => (o, Abx),
                },
            }
        }
        _ => match b {
            0 => match a {
                0 => (Brk, Imp),
                1 => (Jsr, Abs),
                2 => (Rti, Imp),
                3 => (Rts, Imp),
                4 => (Nop, Imm),
                5 => (Ldy, Imm),
                6 => (Cpy, Imm),
                _ => (Cpx, Imm),
            },
            2 => ([Php, Plp, Pha, Pla, Dey, Tay, Op::Iny, Op::Inx][a], Imp),
            4 => ([Branch(NF, false), Branch(NF, true), Branch(VF, false), Branch(VF, true), Branch(CF, false), Branch(CF, true), Branch(ZF, false), Branch(ZF, true)][a], Rel),
            6 => ([Flag(CF, false), Flag(CF, true), Flag(IF, false), Flag(IF, true), Tya, Flag(VF, false), Flag(DF, false), Flag(DF, true)][a], Imp),
            _ => {
                let o = match (a, b) {
                    (1, 1) | (1, 3) => Bit,
                    (2, 3) => Jmp,
                    (3, 3) => return (Jmp, Ind),
                    (4, 1) | (4, 3) | (4, 5) => Sty,
                    (5, _) => Ldy,
                    (6, 1) | (6, 3) => Cpy,
                    (7, 1) | (7, 3) => Cpx,
                    _ => Nop,
                };
                (o, [Imp, Zp, Imp, Abs, Imp, Zpx, Imp, Abx][b])
            }
        },
    }
}

pub fn len(m: Mode) -> u16 {
    match m {
        Mode::Imp | Mode::Acc => 1,
        Mode::Abs | Mode::Abx | Mode::Aby | Mode::Ind => 3,
        _ => 2,
    }
}

pub fn is_store(o: Op) -> bool {
    matches!(o, Op::Sta | Op::Stx | Op::Sty | Op::Sax)
}

pub fn is_rmw(o: Op) -> bool {
    use Op::*;
    matches!(o, Asl | Rol | Lsr | Ror | Dec | Inc | Slo | Rla | Sre | Rra | Dcp | Isb)
}

/// Cycles de base (hors page traversée et saut pris) ; vrai si une page traversée coûte un cycle.
pub fn cycles(o: Op, m: Mode) -> (u32, bool) {
    let c = match o {
        Op::Brk => 7,
        Op::Jsr | Op::Rts | Op::Rti => 6,
        Op::Jmp => return (if m == Mode::Ind { 5 } else { 3 }, false),
        Op::Php | Op::Pha => 3,
        Op::Plp | Op::Pla => 4,
        _ => 0,
    };
    if c != 0 {
        return (c, false);
    }
    let base = match m {
        Mode::Zp => 3,
        Mode::Zpx | Mode::Zpy | Mode::Abs | Mode::Abx | Mode::Aby => 4,
        Mode::Inx => 6,
        Mode::Iny => 5,
        _ => 2,
    };
    let indexed = matches!(m, Mode::Abx | Mode::Aby | Mode::Iny);
    if is_rmw(o) && m != Mode::Acc {
        (base + 2 + indexed as u32, false)
    } else if is_store(o) {
        (base + indexed as u32, false)
    } else {
        (base, indexed)
    }
}

impl Cpu {
    fn nz(&mut self, v: u8) -> u8 {
        self.p = (self.p & !(NF | ZF)) | (v & NF) | if v == 0 { ZF } else { 0 };
        v
    }
    fn set(&mut self, f: u8, on: bool) {
        self.p = if on { self.p | f } else { self.p & !f };
    }
    pub fn push<B: Bus6502>(&mut self, bus: &mut B, v: u8) {
        bus.write(0x100 | self.s as u16, v);
        self.s = self.s.wrapping_sub(1);
    }
    fn pull<B: Bus6502>(&mut self, bus: &mut B) -> u8 {
        self.s = self.s.wrapping_add(1);
        bus.read(0x100 | self.s as u16)
    }
    /// Interruption (vecteur FFFA : NMI, FFFE : IRQ) ; 7 cycles.
    pub fn interrupt<B: Bus6502>(&mut self, bus: &mut B, vector: u16) -> u32 {
        let pc = self.pc;
        self.push(bus, (pc >> 8) as u8);
        self.push(bus, pc as u8);
        let p = self.p | 0x20;
        self.push(bus, p);
        self.p |= IF;
        self.pc = bus.read(vector) as u16 | (bus.read(vector + 1) as u16) << 8;
        7
    }
    fn adc(&mut self, v: u8) {
        let r = self.a as u16 + v as u16 + (self.p & CF) as u16;
        self.set(CF, r > 0xFF);
        self.set(VF, (self.a ^ r as u8) & (v ^ r as u8) & 0x80 != 0);
        self.a = self.nz(r as u8);
    }
    fn cmp(&mut self, r: u8, v: u8) {
        self.set(CF, r >= v);
        self.nz(r.wrapping_sub(v));
    }
    fn shift(&mut self, o: Op, v: u8) -> u8 {
        let c = self.p & CF;
        let (r, co) = match o {
            Op::Asl | Op::Slo => (v << 1, v >> 7),
            Op::Rol | Op::Rla => (v << 1 | c, v >> 7),
            Op::Lsr | Op::Sre => (v >> 1, v & 1),
            _ => (v >> 1 | c << 7, v & 1),
        };
        self.set(CF, co != 0);
        self.nz(r)
    }

    /// Une instruction ; `cyc` : cycles déjà passés dans le bloc. Rend (cycles, fin de bloc demandée).
    pub fn step<B: Bus6502>(&mut self, bus: &mut B, at: u32) -> (u32, bool) {
        let code = bus.read(self.pc);
        let (o, m) = decode(code);
        let (mut cyc, penalty) = cycles(o, m);
        let next = self.pc.wrapping_add(len(m));
        let b1 = if len(m) > 1 { bus.read(self.pc.wrapping_add(1)) } else { 0 };
        let abs = b1 as u16 | if len(m) > 2 { (bus.read(self.pc.wrapping_add(2)) as u16) << 8 } else { 0 };
        let zp16 = |bus: &mut B, z: u8| bus.read(z as u16) as u16 | (bus.read(z.wrapping_add(1) as u16) as u16) << 8;
        let mut cross = false;
        let ea = match m {
            Mode::Zp => b1 as u16,
            Mode::Zpx => b1.wrapping_add(self.x) as u16,
            Mode::Zpy => b1.wrapping_add(self.y) as u16,
            Mode::Abs => abs,
            Mode::Abx | Mode::Aby => {
                let e = abs.wrapping_add(if m == Mode::Abx { self.x } else { self.y } as u16);
                cross = (e ^ abs) & 0xFF00 != 0;
                e
            }
            Mode::Ind => {
                let hi = (abs & 0xFF00) | (abs as u8).wrapping_add(1) as u16;
                bus.read(abs) as u16 | (bus.read(hi) as u16) << 8
            }
            Mode::Inx => zp16(bus, b1.wrapping_add(self.x)),
            Mode::Iny => {
                let base = zp16(bus, b1);
                let e = base.wrapping_add(self.y as u16);
                cross = (e ^ base) & 0xFF00 != 0;
                e
            }
            Mode::Rel => next.wrapping_add(b1 as i8 as u16),
            _ => 0,
        };
        if penalty && cross {
            cyc += 1;
        }
        self.cyc = at + cyc - 1;
        self.pc = next;
        let mut stop = false;
        let reads = !is_store(o) && !matches!(m, Mode::Imp | Mode::Acc | Mode::Imm | Mode::Rel) && !matches!(o, Op::Jmp | Op::Jsr);
        let v = if m == Mode::Imm { b1 } else if reads { bus.read(ea) } else { 0 };
        match o {
            Op::Ora => self.a = self.nz(self.a | v),
            Op::And => self.a = self.nz(self.a & v),
            Op::Eor => self.a = self.nz(self.a ^ v),
            Op::Adc => self.adc(v),
            Op::Sbc => self.adc(!v),
            Op::Cmp => self.cmp(self.a, v),
            Op::Cpx => self.cmp(self.x, v),
            Op::Cpy => self.cmp(self.y, v),
            Op::Lda => self.a = self.nz(v),
            Op::Ldx => self.x = self.nz(v),
            Op::Ldy => self.y = self.nz(v),
            Op::Lax => {
                self.a = self.nz(v);
                self.x = v;
            }
            Op::Sta => stop = bus.write(ea, self.a),
            Op::Stx => stop = bus.write(ea, self.x),
            Op::Sty => stop = bus.write(ea, self.y),
            Op::Sax => stop = bus.write(ea, self.a & self.x),
            Op::Bit => {
                self.set(ZF, self.a & v == 0);
                self.p = (self.p & !(NF | VF)) | (v & (NF | VF));
            }
            Op::Asl | Op::Rol | Op::Lsr | Op::Ror | Op::Slo | Op::Rla | Op::Sre | Op::Rra => {
                let r = self.shift(o, if m == Mode::Acc { self.a } else { v });
                if m == Mode::Acc {
                    self.a = r;
                } else {
                    stop = bus.write(ea, r);
                }
                match o {
                    Op::Slo => self.a = self.nz(self.a | r),
                    Op::Rla => self.a = self.nz(self.a & r),
                    Op::Sre => self.a = self.nz(self.a ^ r),
                    Op::Rra => self.adc(r),
                    _ => {}
                }
            }
            Op::Dec | Op::Inc | Op::Dcp | Op::Isb => {
                let r = v.wrapping_add(if matches!(o, Op::Dec | Op::Dcp) { 0xFF } else { 1 });
                stop = bus.write(ea, r);
                match o {
                    Op::Dcp => self.cmp(self.a, r),
                    Op::Isb => self.adc(!r),
                    _ => {
                        self.nz(r);
                    }
                }
            }
            Op::Anc => {
                self.a = self.nz(self.a & v);
                self.set(CF, self.a & 0x80 != 0);
            }
            Op::Alr => {
                self.a = self.shift(Op::Lsr, self.a & v);
            }
            Op::Arr => {
                let t = self.a & v;
                let r = t >> 1 | (self.p & CF) << 7;
                self.a = self.nz(r);
                self.set(CF, r & 0x40 != 0);
                self.set(VF, (r >> 6 ^ r >> 5) & 1 != 0);
            }
            Op::Sbx => {
                let t = self.a & self.x;
                self.cmp(t, v);
                self.x = t.wrapping_sub(v);
            }
            Op::Brk => {
                self.pc = next.wrapping_add(1);
                let pc = self.pc;
                self.push(bus, (pc >> 8) as u8);
                self.push(bus, pc as u8);
                let p = self.p | 0x30;
                self.push(bus, p);
                self.p |= IF;
                self.pc = bus.read(0xFFFE) as u16 | (bus.read(0xFFFF) as u16) << 8;
            }
            Op::Jsr => {
                let r = next.wrapping_sub(1);
                self.push(bus, (r >> 8) as u8);
                self.push(bus, r as u8);
                self.pc = ea;
            }
            Op::Rts => {
                let lo = self.pull(bus) as u16;
                self.pc = (lo | (self.pull(bus) as u16) << 8).wrapping_add(1);
            }
            Op::Rti => {
                self.p = self.pull(bus) & !0x30;
                let lo = self.pull(bus) as u16;
                self.pc = lo | (self.pull(bus) as u16) << 8;
            }
            Op::Jmp => self.pc = ea,
            Op::Php => {
                let p = self.p | 0x30;
                self.push(bus, p);
            }
            Op::Plp => self.p = self.pull(bus) & !0x30,
            Op::Pha => {
                let a = self.a;
                self.push(bus, a);
            }
            Op::Pla => {
                let v = self.pull(bus);
                self.a = self.nz(v);
            }
            Op::Dey => self.y = self.nz(self.y.wrapping_sub(1)),
            Op::Dex => self.x = self.nz(self.x.wrapping_sub(1)),
            Op::Iny => self.y = self.nz(self.y.wrapping_add(1)),
            Op::Inx => self.x = self.nz(self.x.wrapping_add(1)),
            Op::Tay => self.y = self.nz(self.a),
            Op::Tax => self.x = self.nz(self.a),
            Op::Tya => self.a = self.nz(self.y),
            Op::Txa => self.a = self.nz(self.x),
            Op::Tsx => self.x = self.nz(self.s),
            Op::Txs => self.s = self.x,
            Op::Nop => {}
            Op::Kil => {
                self.jammed = 1;
                self.pc = next.wrapping_sub(1);
            }
            Op::Flag(f, on) => self.set(f, on),
            Op::Branch(f, on) => {
                if (self.p & f != 0) == on {
                    cyc += 1 + ((ea ^ next) & 0xFF00 != 0) as u32;
                    self.pc = ea;
                }
            }
        }
        (cyc, stop)
    }
}
