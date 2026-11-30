//! Décodage des instructions ARM (ARMv4T, ARMv5TE) et Thumb vers une forme commune.

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
    /// Rotation d'un bit par la retenue.
    Rrx,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Op2 {
    /// Valeur, et retenue si la rotation la change.
    Imm(u32, Option<bool>),
    /// Registre décalé d'une constante (LSR et ASR : 1 à 32).
    Sh(u8, Shift, u8),
    /// Registre décalé par un registre (8 bits bas).
    RegSh(u8, Shift, u8),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Alu {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Tst,
    Teq,
    Cmp,
    Cmn,
    Orr,
    Mov,
    Bic,
    Mvn,
}
pub const ALU: [Alu; 16] = [
    Alu::And, Alu::Eor, Alu::Sub, Alu::Rsb, Alu::Add, Alu::Adc, Alu::Sbc, Alu::Rsc, Alu::Tst, Alu::Teq, Alu::Cmp, Alu::Cmn,
    Alu::Orr, Alu::Mov, Alu::Bic, Alu::Mvn,
];
impl Alu {
    pub fn is_test(self) -> bool {
        matches!(self, Alu::Tst | Alu::Teq | Alu::Cmp | Alu::Cmn)
    }
    pub fn logical(self) -> bool {
        matches!(self, Alu::And | Alu::Eor | Alu::Tst | Alu::Teq | Alu::Orr | Alu::Mov | Alu::Bic | Alu::Mvn)
    }
    pub fn unary(self) -> bool {
        matches!(self, Alu::Mov | Alu::Mvn)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Size {
    B,
    H,
    W,
    Sb,
    Sh,
    D,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Alu { op: Alu, s: bool, rd: u8, rn: u8, op2: Op2 },
    /// Thumb : rd ← (PC aligné) + imm.
    AddPc { rd: u8, imm: u32 },
    Mul { acc: bool, s: bool, rd: u8, rn: u8, rs: u8, rm: u8 },
    MulLong { signed: bool, acc: bool, s: bool, lo: u8, hi: u8, rs: u8, rm: u8 },
    /// SMULxy / SMLAxy : moitiés x (rm) et y (rs).
    SmlaXy { acc: bool, rd: u8, rn: u8, rs: u8, rm: u8, x: bool, y: bool },
    SmlaW { acc: bool, rd: u8, rn: u8, rs: u8, rm: u8, y: bool },
    SmlalXy { lo: u8, hi: u8, rs: u8, rm: u8, x: bool, y: bool },
    Clz { rd: u8, rm: u8 },
    Qadd { sub: bool, double: bool, rd: u8, rm: u8, rn: u8 },
    Mem { load: bool, size: Size, rd: u8, rn: u8, off: Op2, up: bool, pre: bool, wb: bool },
    Multi { load: bool, rn: u8, list: u16, up: bool, pre: bool, wb: bool, s: bool },
    Swp { byte: bool, rd: u8, rn: u8, rm: u8 },
    Mrs { spsr: bool, rd: u8 },
    Msr { spsr: bool, mask: u32, op2: Op2 },
    /// Décalage relatif au PC avancé.
    B { off: i32, link: bool },
    /// BLX immédiat (vers Thumb).
    BlxImm { off: i32 },
    Bx { rm: u8, link: bool },
    /// Thumb BL : LR ← PC + décalage, puis saut à LR + décalage.
    BlHi { off: i32 },
    BlLo { off: u32, blx: bool },
    Swi,
    Bkpt,
    Mrc { rd: u8, reg: u32 },
    Mcr { rd: u8, reg: u32 },
    Nop,
    Undef,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Instr {
    pub cond: u8,
    pub kind: Kind,
}

fn shift_imm(rm: u8, ty: u32, n: u32) -> Op2 {
    let n = n as u8;
    match (ty & 3, n) {
        (0, _) => Op2::Sh(rm, Shift::Lsl, n),
        (1, 0) => Op2::Sh(rm, Shift::Lsr, 32),
        (1, _) => Op2::Sh(rm, Shift::Lsr, n),
        (2, 0) => Op2::Sh(rm, Shift::Asr, 32),
        (2, _) => Op2::Sh(rm, Shift::Asr, n),
        (_, 0) => Op2::Sh(rm, Shift::Rrx, 1),
        _ => Op2::Sh(rm, Shift::Ror, n),
    }
}
fn shift_kind(ty: u32) -> Shift {
    [Shift::Lsl, Shift::Lsr, Shift::Asr, Shift::Ror][(ty & 3) as usize]
}

pub fn arm(op: u32, v5: bool) -> Instr {
    let cond = (op >> 28) as u8;
    if cond == 15 && v5 {
        return Instr { cond: 14, kind: arm_nv(op) };
    }
    Instr { cond, kind: arm_kind(op, v5) }
}

/// Espace « jamais » d'ARMv5 : BLX immédiat et PLD.
fn arm_nv(op: u32) -> Kind {
    match op >> 25 & 7 {
        5 => Kind::BlxImm { off: ((op << 8) as i32 >> 6) + (op >> 23 & 2) as i32 },
        2 | 3 if op >> 26 & 3 == 1 && op & 0x0070_F000 == 0x0050_F000 => Kind::Nop,
        _ => Kind::Undef,
    }
}

fn arm_kind(op: u32, v5: bool) -> Kind {
    let f = |s: u32| (op >> s & 15) as u8;
    let bit = |s: u32| op >> s & 1 != 0;
    match op >> 25 & 7 {
        0 | 1 => {
            let imm = bit(25);
            if !imm && op & 0x90 == 0x90 {
                return arm_ext(op, v5);
            }
            if op & 0x0190_0000 == 0x0100_0000 {
                return arm_misc(op, v5);
            }
            let op2 = if imm {
                let rot = (op >> 8 & 15) * 2;
                let v = (op & 0xFF).rotate_right(rot);
                Op2::Imm(v, (rot != 0).then_some(v >> 31 != 0))
            } else if bit(4) {
                Op2::RegSh(f(0), shift_kind(op >> 5), f(8))
            } else {
                shift_imm(f(0), op >> 5, op >> 7 & 31)
            };
            Kind::Alu { op: ALU[(op >> 21 & 15) as usize], s: bit(20), rd: f(12), rn: f(16), op2 }
        }
        2 | 3 => {
            let reg = bit(25);
            if reg && bit(4) {
                return Kind::Undef;
            }
            let off = if reg { shift_imm(f(0), op >> 5, op >> 7 & 31) } else { Op2::Imm(op & 0xFFF, None) };
            let pre = bit(24);
            Kind::Mem {
                load: bit(20),
                size: if bit(22) { Size::B } else { Size::W },
                rd: f(12),
                rn: f(16),
                off,
                up: bit(23),
                pre,
                wb: !pre || bit(21),
            }
        }
        4 => Kind::Multi { load: bit(20), rn: f(16), list: op as u16, up: bit(23), pre: bit(24), wb: bit(21), s: bit(22) },
        5 => Kind::B { off: (op << 8) as i32 >> 6, link: bit(24) },
        6 => Kind::Undef,
        _ => {
            if bit(24) {
                return Kind::Swi;
            }
            if bit(4) && f(8) == 15 && v5 {
                let reg = (f(16) as u32) << 8 | (f(0) as u32) << 4 | (op >> 5 & 7);
                if op >> 21 & 7 == 0 || f(16) == 15 {
                    return if bit(20) { Kind::Mrc { rd: f(12), reg } } else { Kind::Mcr { rd: f(12), reg } };
                }
            }
            Kind::Undef
        }
    }
}

/// Multiplications, échanges, accès 16 et 64 bits (bits 7 et 4 à 1).
fn arm_ext(op: u32, v5: bool) -> Kind {
    let f = |s: u32| (op >> s & 15) as u8;
    let bit = |s: u32| op >> s & 1 != 0;
    let sh = op >> 5 & 3;
    if sh == 0 {
        if bit(24) {
            return if op & 0x00B0_0000 == 0 { Kind::Swp { byte: bit(22), rd: f(12), rn: f(16), rm: f(0) } } else { Kind::Undef };
        }
        return match op >> 22 & 3 {
            0 => Kind::Mul { acc: bit(21), s: bit(20), rd: f(16), rn: f(12), rs: f(8), rm: f(0) },
            1 => Kind::Undef,
            _ => Kind::MulLong { signed: bit(22), acc: bit(21), s: bit(20), lo: f(12), hi: f(16), rs: f(8), rm: f(0) },
        };
    }
    let off = if bit(22) { Op2::Imm(op >> 4 & 0xF0 | op & 15, None) } else { Op2::Sh(f(0), Shift::Lsl, 0) };
    let (load, size) = match (bit(20), sh) {
        (true, 1) => (true, Size::H),
        (true, 2) => (true, Size::Sb),
        (true, _) => (true, Size::Sh),
        (false, 1) => (false, Size::H),
        (false, n) => {
            if !v5 || f(12) & 1 != 0 {
                return Kind::Undef;
            }
            (n == 2, Size::D)
        }
    };
    let pre = bit(24);
    Kind::Mem { load, size, rd: f(12), rn: f(16), off, up: bit(23), pre, wb: !pre || bit(21) }
}

/// Espace des tests sans drapeaux : MRS, MSR, BX, BLX, CLZ, additions saturées, multiplications DSP.
fn arm_misc(op: u32, v5: bool) -> Kind {
    let f = |s: u32| (op >> s & 15) as u8;
    let bit = |s: u32| op >> s & 1 != 0;
    if bit(25) {
        if !bit(21) {
            return Kind::Undef;
        }
        let v = (op & 0xFF).rotate_right((op >> 8 & 15) * 2);
        return Kind::Msr { spsr: bit(22), mask: psr_mask(op), op2: Op2::Imm(v, None) };
    }
    let opc = op >> 21 & 3;
    match op >> 4 & 15 {
        0 => {
            if bit(21) {
                Kind::Msr { spsr: bit(22), mask: psr_mask(op), op2: Op2::Sh(f(0), Shift::Lsl, 0) }
            } else {
                Kind::Mrs { spsr: bit(22), rd: f(12) }
            }
        }
        1 if opc == 1 => Kind::Bx { rm: f(0), link: false },
        1 if opc == 3 && v5 => Kind::Clz { rd: f(12), rm: f(0) },
        3 if opc == 1 && v5 => Kind::Bx { rm: f(0), link: true },
        5 if v5 => Kind::Qadd { sub: opc & 1 != 0, double: opc & 2 != 0, rd: f(12), rm: f(0), rn: f(16) },
        7 if v5 && opc == 1 => Kind::Bkpt,
        n if n & 9 == 8 && v5 => {
            let (x, y) = (bit(5), bit(6));
            match opc {
                0 => Kind::SmlaXy { acc: true, rd: f(16), rn: f(12), rs: f(8), rm: f(0), x, y },
                1 => Kind::SmlaW { acc: !x, rd: f(16), rn: f(12), rs: f(8), rm: f(0), y },
                2 => Kind::SmlalXy { lo: f(12), hi: f(16), rs: f(8), rm: f(0), x, y },
                _ => Kind::SmlaXy { acc: false, rd: f(16), rn: f(12), rs: f(8), rm: f(0), x, y },
            }
        }
        _ => Kind::Undef,
    }
}

fn psr_mask(op: u32) -> u32 {
    (0..4).filter(|i| op >> (16 + i) & 1 != 0).fold(0, |m, i| m | 0xFF << (8 * i))
}

pub fn thumb(op: u32, v5: bool) -> Instr {
    if op >> 12 == 13 {
        let cond = (op >> 8 & 15) as u8;
        let kind = match cond {
            14 => Kind::Undef,
            15 => Kind::Swi,
            _ => return Instr { cond, kind: Kind::B { off: (op as u8 as i8 as i32) * 2, link: false } },
        };
        return Instr { cond: 14, kind };
    }
    Instr { cond: 14, kind: thumb_kind(op, v5) }
}

fn thumb_kind(op: u32, v5: bool) -> Kind {
    let lo = |s: u32| (op >> s & 7) as u8;
    let bit = |s: u32| op >> s & 1 != 0;
    let imm8 = Op2::Imm(op & 0xFF, None);
    let reg = |r: u8| Op2::Sh(r, Shift::Lsl, 0);
    let mem = |load: bool, size: Size, rd: u8, rn: u8, off: Op2| Kind::Mem { load, size, rd, rn, off, up: true, pre: true, wb: false };
    match op >> 12 {
        0 | 1 => {
            if op >> 11 == 3 {
                let op2 = if bit(10) { Op2::Imm(op >> 6 & 7, None) } else { reg(lo(6)) };
                return Kind::Alu { op: if bit(9) { Alu::Sub } else { Alu::Add }, s: true, rd: lo(0), rn: lo(3), op2 };
            }
            Kind::Alu { op: Alu::Mov, s: true, rd: lo(0), rn: 0, op2: shift_imm(lo(3), op >> 11, op >> 6 & 31) }
        }
        2 | 3 => {
            let a = [Alu::Mov, Alu::Cmp, Alu::Add, Alu::Sub][(op >> 11 & 3) as usize];
            Kind::Alu { op: a, s: true, rd: lo(8), rn: lo(8), op2: imm8 }
        }
        4 => {
            if bit(11) {
                return mem(true, Size::W, lo(8), 15, Op2::Imm((op & 0xFF) * 4, None));
            }
            let (rd, rs) = (lo(0), lo(3));
            if !bit(10) {
                let alu = |a: Alu| Kind::Alu { op: a, s: true, rd, rn: rd, op2: reg(rs) };
                let shift = |s: Shift| Kind::Alu { op: Alu::Mov, s: true, rd, rn: 0, op2: Op2::RegSh(rd, s, rs) };
                return match op >> 6 & 15 {
                    0 => alu(Alu::And),
                    1 => alu(Alu::Eor),
                    2 => shift(Shift::Lsl),
                    3 => shift(Shift::Lsr),
                    4 => shift(Shift::Asr),
                    5 => alu(Alu::Adc),
                    6 => alu(Alu::Sbc),
                    7 => shift(Shift::Ror),
                    8 => alu(Alu::Tst),
                    9 => Kind::Alu { op: Alu::Rsb, s: true, rd, rn: rs, op2: Op2::Imm(0, None) },
                    10 => alu(Alu::Cmp),
                    11 => alu(Alu::Cmn),
                    12 => alu(Alu::Orr),
                    13 => Kind::Mul { acc: false, s: true, rd, rn: 0, rs: rd, rm: rs },
                    14 => alu(Alu::Bic),
                    _ => alu(Alu::Mvn),
                };
            }
            let rd = rd | (op >> 4 & 8) as u8;
            let rs = (op >> 3 & 15) as u8;
            match op >> 8 & 3 {
                0 => Kind::Alu { op: Alu::Add, s: false, rd, rn: rd, op2: reg(rs) },
                1 => Kind::Alu { op: Alu::Cmp, s: true, rd: 0, rn: rd, op2: reg(rs) },
                2 => Kind::Alu { op: Alu::Mov, s: false, rd, rn: 0, op2: reg(rs) },
                _ => Kind::Bx { rm: rs, link: v5 && bit(7) },
            }
        }
        5 => {
            let off = reg(lo(6));
            let (load, size) = [
                (false, Size::W),
                (false, Size::H),
                (false, Size::B),
                (true, Size::Sb),
                (true, Size::W),
                (true, Size::H),
                (true, Size::B),
                (true, Size::Sh),
            ][(op >> 9 & 7) as usize];
            mem(load, size, lo(0), lo(3), off)
        }
        6 => mem(bit(11), Size::W, lo(0), lo(3), Op2::Imm((op >> 6 & 31) * 4, None)),
        7 => mem(bit(11), Size::B, lo(0), lo(3), Op2::Imm(op >> 6 & 31, None)),
        8 => mem(bit(11), Size::H, lo(0), lo(3), Op2::Imm((op >> 6 & 31) * 2, None)),
        9 => mem(bit(11), Size::W, lo(8), 13, Op2::Imm((op & 0xFF) * 4, None)),
        10 => {
            let imm = (op & 0xFF) * 4;
            if bit(11) {
                Kind::Alu { op: Alu::Add, s: false, rd: lo(8), rn: 13, op2: Op2::Imm(imm, None) }
            } else {
                Kind::AddPc { rd: lo(8), imm }
            }
        }
        11 => match op >> 8 & 15 {
            0 => Kind::Alu { op: if bit(7) { Alu::Sub } else { Alu::Add }, s: false, rd: 13, rn: 13, op2: Op2::Imm((op & 0x7F) * 4, None) },
            4 | 5 => Kind::Multi { load: false, rn: 13, list: (op & 0xFF) as u16 | (op << 6 & 0x4000) as u16, up: false, pre: true, wb: true, s: false },
            12 | 13 => Kind::Multi { load: true, rn: 13, list: (op & 0xFF) as u16 | (op << 7 & 0x8000) as u16, up: true, pre: false, wb: true, s: false },
            14 if v5 => Kind::Bkpt,
            _ => Kind::Undef,
        },
        12 => Kind::Multi { load: bit(11), rn: lo(8), list: (op & 0xFF) as u16, up: true, pre: false, wb: true, s: false },
        14 => {
            if bit(11) {
                if v5 && op & 1 == 0 {
                    Kind::BlLo { off: (op & 0x7FF) * 2, blx: true }
                } else {
                    Kind::Undef
                }
            } else {
                Kind::B { off: (op << 21) as i32 >> 20, link: false }
            }
        }
        _ => {
            if bit(11) {
                Kind::BlLo { off: (op & 0x7FF) * 2, blx: false }
            } else {
                Kind::BlHi { off: (op << 21) as i32 >> 9 }
            }
        }
    }
}

/// Cycles d'une instruction (même valeur pour l'interpréteur et le code traduit ; un saut pris en ajoute
/// `TAKEN`).
pub fn cost(k: &Kind, v5: bool) -> u32 {
    match *k {
        Kind::Alu { op2: Op2::RegSh(..), .. } => 2,
        Kind::Mul { .. } => {
            if v5 {
                2
            } else {
                3
            }
        }
        Kind::MulLong { .. } => {
            if v5 {
                3
            } else {
                4
            }
        }
        Kind::Mem { load, .. } => 2 + (load && !v5) as u32,
        Kind::Multi { list, load, .. } => list.count_ones().max(1) + 1 + (load && !v5) as u32,
        Kind::Swp { .. } => 4,
        Kind::Mrc { .. } => 2,
        _ => 1,
    }
}
pub const TAKEN: u32 = 2;
