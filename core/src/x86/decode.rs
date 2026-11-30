//! Décodage IA-32 (code 32 bits) : préfixes, code opération, ModRM/SIB, déplacement, immédiats.

/// Code opération : 0x00-0xFF, 0x100 | octet pour la carte 0F, `OP_UD` si invalide.
pub const OP_UD: u16 = 0x200;
/// Appel d'une routine du système (HLE) : CALL d'une adresse de la page réservée (voir `Engine`).
pub const SEG_NONE: u8 = 7;
pub const NOREG: u8 = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Insn {
    pub op: u16,
    pub len: u8,
    /// Opérande de 16 bits (préfixe 66), adresse de 16 bits (préfixe 67).
    pub o16: bool,
    pub a16: bool,
    pub lock: bool,
    /// 0, 0xF2 ou 0xF3.
    pub rep: u8,
    /// Segment imposé (`SEG_NONE` : aucun).
    pub seg: u8,
    pub has_modrm: bool,
    pub modrm: u8,
    pub base: u8,
    pub index: u8,
    pub scale: u8,
    pub disp: u32,
    pub imm: u32,
    pub imm2: u16,
}

impl Insn {
    #[inline]
    pub fn reg(&self) -> usize {
        (self.modrm >> 3 & 7) as usize
    }
    #[inline]
    pub fn rm(&self) -> usize {
        (self.modrm & 7) as usize
    }
    #[inline]
    pub fn is_mem(&self) -> bool {
        self.modrm < 0xC0
    }
    /// Taille de l'opérande « v » (2 ou 4 octets).
    #[inline]
    pub fn vsize(&self) -> u32 {
        if self.o16 {
            2
        } else {
            4
        }
    }
    /// Champs utiles aux routines, rangés dans 32 bits (les opérandes sont décodés à la traduction).
    pub fn pack(&self) -> u32 {
        self.op as u32 | (self.modrm as u32) << 10 | (self.o16 as u32) << 18 | (self.a16 as u32) << 19 | (match self.rep { 0xF2 => 1, 0xF3 => 2, _ => 0 }) << 20 | (self.seg as u32) << 22 | (self.len as u32) << 25 | (self.lock as u32) << 29
    }
    pub fn unpack(p: u32, imm: u32, imm2: u16) -> Insn {
        Insn {
            op: (p & 0x3FF) as u16,
            modrm: (p >> 10) as u8,
            o16: p >> 18 & 1 != 0,
            a16: p >> 19 & 1 != 0,
            rep: match p >> 20 & 3 {
                1 => 0xF2,
                2 => 0xF3,
                _ => 0,
            },
            seg: (p >> 22 & 7) as u8,
            len: (p >> 25 & 15) as u8,
            lock: p >> 29 & 1 != 0,
            has_modrm: true,
            base: NOREG,
            index: NOREG,
            scale: 0,
            disp: 0,
            imm,
            imm2,
        }
    }
}

/// Octet ModRM présent ?
fn has_modrm(op: u16) -> bool {
    match op {
        0x00..=0x3F => op & 7 < 4,
        0x62 | 0x63 | 0x69 | 0x6B | 0x80..=0x8F | 0xC0 | 0xC1 | 0xC4..=0xC7 | 0xD0..=0xD3 | 0xD8..=0xDF | 0xF6 | 0xF7 | 0xFE | 0xFF => true,
        0x100..=0x103 | 0x10D | 0x110..=0x118 | 0x119..=0x123 | 0x128..=0x12F => true,
        0x140..=0x176 | 0x17E | 0x17F | 0x190..=0x19F | 0x1A3..=0x1A5 | 0x1AB..=0x1AF | 0x1B0..=0x1B8 | 0x1BA..=0x1C7 => true,
        0x1D0..=0x1FF => true,
        _ => false,
    }
}

/// Opération qui existe sur un Pentium III ?
fn valid(op: u16, m: u8, rep: u8) -> bool {
    let mem = m < 0xC0;
    let reg = m >> 3 & 7;
    match op {
        0x62 | 0xC4 | 0xC5 | 0x1B2 | 0x1B4 | 0x1B5 | 0x8D => mem,
        0x8C => reg < 6,
        0x8E => reg < 6 && reg != 1,
        0x8F | 0xC6 | 0xC7 => reg == 0,
        0x82 => true,
        0xFE => reg < 2,
        0xFF => reg < 7 && (mem || (reg != 3 && reg != 5)),
        0xD8..=0xDF => x87_valid(op, m),
        0x100 => reg < 6,
        0x101 => reg != 5 && (mem || reg == 4 || reg == 6),
        0x102 | 0x103 | 0x106 | 0x108 | 0x109 | 0x10B => op != 0x10B,
        0x10D => mem,
        0x110 | 0x111 => rep == 0 || rep == 0xF3,
        0x112 | 0x116 => rep == 0,
        0x113 | 0x117 => mem && rep == 0,
        0x114 | 0x115 | 0x128 | 0x150 | 0x152..=0x157 if op == 0x152 || op == 0x153 => rep == 0 || rep == 0xF3,
        0x114 | 0x115 | 0x128 | 0x154..=0x157 => rep == 0,
        0x129 => rep == 0,
        0x12B => mem && rep == 0,
        0x12E | 0x12F => rep == 0,
        0x150 => !mem && rep == 0,
        0x118 => mem,
        0x119..=0x11F => true,
        0x120..=0x123 => !mem,
        0x12A | 0x12C | 0x12D => rep == 0 || rep == 0xF3,
        0x130..=0x133 => true,
        0x140..=0x14F => true,
        0x151 | 0x158 | 0x159 | 0x15C..=0x15F | 0x1C2 => rep == 0 || rep == 0xF3,
        0x160..=0x16B | 0x16E | 0x16F => true,
        0x170 => rep == 0,
        0x171 | 0x172 => !mem && matches!(reg, 2 | 4 | 6),
        0x173 => !mem && matches!(reg, 2 | 6),
        0x174..=0x177 | 0x17E | 0x17F => true,
        0x180..=0x1A5 => true,
        0x1A8..=0x1AA => op != 0x1AA,
        0x1AB..=0x1AD => true,
        0x1AE => match reg {
            0..=3 => mem,
            7 => !mem,
            _ => false,
        },
        0x1AF..=0x1B7 => true,
        0x1BA => reg >= 4,
        0x1BB..=0x1C1 => true,
        0x1C4 => true,
        0x1C5 => !mem,
        0x1C6 => rep == 0,
        0x1C7 => mem && reg == 1,
        0x1C8..=0x1CF => true,
        0x1D0 | 0x1D4 | 0x1D6 | 0x1E6 | 0x1F0 | 0x1F4 | 0x1FB | 0x1FF => false,
        0x1D7 | 0x1F7 => !mem,
        0x1E7 => mem,
        0x1D1..=0x1FE => true,
        0x00..=0xFF => true,
        _ => false,
    }
}

fn x87_valid(op: u16, m: u8) -> bool {
    let reg = m >> 3 & 7;
    if m < 0xC0 {
        return match op {
            0xD9 => reg != 1,
            0xDB => matches!(reg, 0 | 2 | 3 | 5 | 7),
            0xDD => !matches!(reg, 1 | 5),
            0xDF => reg != 1,
            _ => true,
        };
    }
    match op {
        0xD9 => matches!(m, 0xC0..=0xD0 | 0xD8..=0xDF | 0xE0 | 0xE1 | 0xE4 | 0xE5 | 0xE8..=0xEE | 0xF0..=0xFF),
        0xDA => reg < 4 || m == 0xE9,
        0xDB => reg < 4 || (0xE0..=0xE4).contains(&m) || reg == 5 || reg == 6,
        0xDD => reg < 6,
        0xDE => reg != 3 || m == 0xD9,
        0xDF => reg < 4 || m == 0xE0 || reg == 5 || reg == 6,
        _ => true,
    }
}

/// Décode l'instruction en `pc`. `fetch` lit un octet ; Err(adresse) : octet illisible.
pub fn decode(pc: u32, fetch: &mut dyn FnMut(u32) -> Result<u8, u32>) -> Result<Insn, u32> {
    let mut i = Insn { seg: SEG_NONE, base: NOREG, index: NOREG, ..Default::default() };
    let mut at = pc;
    macro_rules! next8 {
        () => {{
            let v = fetch(at)?;
            at = at.wrapping_add(1);
            v as u32
        }};
    }
    macro_rules! next16 {
        () => {{
            let a = next8!();
            a | next8!() << 8
        }};
    }
    macro_rules! next32 {
        () => {{
            let a = next16!();
            a | next16!() << 16
        }};
    }
    let mut op;
    loop {
        op = next8!() as u16;
        match op {
            0x26 => i.seg = 0,
            0x2E => i.seg = 1,
            0x36 => i.seg = 2,
            0x3E => i.seg = 3,
            0x64 => i.seg = 4,
            0x65 => i.seg = 5,
            0x66 => i.o16 = true,
            0x67 => i.a16 = true,
            0xF0 => i.lock = true,
            0xF2 | 0xF3 => i.rep = op as u8,
            _ => break,
        }
        if at.wrapping_sub(pc) > 14 {
            i.op = OP_UD;
            i.len = 15;
            return Ok(i);
        }
    }
    if op == 0x0F {
        op = 0x100 | next8!() as u16;
    }
    i.op = op;
    i.has_modrm = has_modrm(op);
    if i.has_modrm {
        let m = next8!() as u8;
        i.modrm = m;
        // MOV CRx/DRx : toujours entre registres.
        if matches!(op, 0x120..=0x123) {
            i.modrm |= 0xC0;
        }
        let (md, rm) = (i.modrm >> 6, i.modrm & 7);
        if md != 3 && !i.a16 {
            if rm == 4 {
                let s = next8!() as u8;
                i.scale = s >> 6;
                if s >> 3 & 7 != 4 {
                    i.index = s >> 3 & 7;
                }
                i.base = s & 7;
                if i.base == 5 && md == 0 {
                    i.base = NOREG;
                    i.disp = next32!();
                }
            } else if rm == 5 && md == 0 {
                i.disp = next32!();
            } else {
                i.base = rm;
            }
            match md {
                1 => i.disp = next8!() as i8 as i32 as u32,
                2 => i.disp = next32!(),
                _ => {}
            }
        } else if md != 3 {
            let (b, x) = [(3, 6), (3, 7), (5, 6), (5, 7), (6, NOREG), (7, NOREG), (5, NOREG), (3, NOREG)][rm as usize];
            i.base = b;
            i.index = x;
            match md {
                0 if rm == 6 => {
                    i.base = NOREG;
                    i.disp = next16!();
                }
                1 => i.disp = next8!() as i8 as i32 as u32,
                2 => i.disp = next16!(),
                _ => {}
            }
        }
    }
    let s8 = |v: u32| v as i8 as i32 as u32;
    match op {
        0x00..=0x3F if op & 7 == 4 => i.imm = next8!(),
        0x00..=0x3F if op & 7 == 5 => i.imm = if i.o16 { next16!() } else { next32!() },
        0x68 | 0x69 | 0x81 | 0xA9 | 0xC7 | 0xE8 | 0xE9 | 0x180..=0x18F => {
            i.imm = if i.o16 { next16!() as i16 as i32 as u32 } else { next32!() }
        }
        0x6A | 0x6B | 0x70..=0x7F | 0x83 | 0xE0..=0xE3 | 0xEB => i.imm = s8(next8!()),
        0x80 | 0x82 | 0xA8 | 0xB0..=0xB7 | 0xC0 | 0xC1 | 0xC6 | 0xCD | 0xD4 | 0xD5 | 0xE4..=0xE7 => i.imm = next8!(),
        0x9A | 0xEA => {
            i.imm = if i.o16 { next16!() } else { next32!() };
            i.imm2 = next16!() as u16;
        }
        0xA0..=0xA3 => i.disp = if i.a16 { next16!() } else { next32!() },
        0xB8..=0xBF => i.imm = if i.o16 { next16!() } else { next32!() },
        0xC2 | 0xCA => i.imm = next16!(),
        0xC8 => {
            i.imm = next16!();
            i.imm2 = next8!() as u16;
        }
        0xF6 if i.reg() < 2 => i.imm = next8!(),
        0xF7 if i.reg() < 2 => i.imm = if i.o16 { next16!() } else { next32!() },
        0x170..=0x173 | 0x1A4 | 0x1AC | 0x1BA | 0x1C2 | 0x1C4..=0x1C6 => i.imm = next8!(),
        _ => {}
    }
    i.len = at.wrapping_sub(pc).min(15) as u8;
    if at.wrapping_sub(pc) > 15 || !valid(op, i.modrm, i.rep) {
        i.op = OP_UD;
    }
    if i.lock && !lockable(&i) {
        i.op = OP_UD;
    }
    Ok(i)
}

/// Instructions qui admettent LOCK (destination en mémoire).
fn lockable(i: &Insn) -> bool {
    i.is_mem()
        && match i.op {
            0x00..=0x37 => i.op & 7 < 2,
            0x80..=0x83 => i.reg() != 7,
            0x86 | 0x87 | 0x1B0 | 0x1B1 | 0x1C0 | 0x1C1 | 0x1AB | 0x1B3 | 0x1BB => true,
            0xF6 | 0xF7 => matches!(i.reg(), 2 | 3),
            0xFE | 0xFF => i.reg() < 2,
            0x1BA => i.reg() >= 5,
            0x1C7 => i.reg() == 1,
            _ => false,
        }
}

/// Saut, appel, retour : l'instruction finit le bloc.
pub fn ends_block(i: &Insn) -> bool {
    match i.op {
        0x70..=0x7F | 0x9A | 0xC2 | 0xC3 | 0xCA..=0xCF | 0xE0..=0xE3 | 0xE8..=0xEB | 0xF1 | 0xF4 | 0x180..=0x18F | 0x134 | 0x135 | OP_UD => true,
        0xFF => matches!(i.reg(), 2..=5),
        _ => false,
    }
}
