//! Processeur Z80 (le son de la Mega Drive) : état, interruptions IM 0 / 1 / 2, et interpréteur de référence
//! (préfixes CB, DD, FD, ED) qui ne sert qu'aux essais : le recompilateur (z80_recomp.rs) est comparé à lui
//! bloc par bloc. Le bus est fourni par la machine.

pub trait BusZ80 {
    fn read(&mut self, a: u16) -> u8;
    fn write(&mut self, a: u16, v: u8);
    fn port_in(&mut self, _p: u16) -> u8 {
        0xFF
    }
    fn port_out(&mut self, _p: u16, _v: u8) {}
}

const CF: u8 = 0x01;
const NF: u8 = 0x02;
const PF: u8 = 0x04;
const XF: u8 = 0x08;
const HF: u8 = 0x10;
const YF: u8 = 0x20;
const ZF: u8 = 0x40;
const SF: u8 = 0x80;

/// État lu et écrit par le code recompilé (positions dans `offsets`).
#[repr(C)]
#[derive(Clone, Default)]
pub struct Z80 {
    pub a: u8,
    pub f: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
    pub e: u8,
    pub h: u8,
    pub l: u8,
    pub alt: [u8; 8],
    pub ix: u16,
    pub iy: u16,
    pub sp: u16,
    pub pc: u16,
    pub i: u8,
    pub r: u8,
    pub iff1: bool,
    pub iff2: bool,
    pub im: u8,
    pub halted: bool,
    /// EI vient d'être exécuté : l'instruction suivante passe avant toute interruption.
    pub ei_delay: bool,
    /// Fonctions du runtime appelées par le code recompilé.
    pub helpers: [usize; 8],
    /// Registre interne WZ (MEMPTR) et F de l'instruction précédente si elle l'a modifié (0 sinon) : bits
    /// 3 et 5 non documentés.
    pub wz: u16,
    pub q: u8,
    /// Bornes d'arcade : durées et R exacts (Mega Drive et Master System : approchés).
    pub exact: bool,
    /// Cycles écoulés dans le bloc, notés avant les accès lents.
    pub cycles: u32,
    /// Accès directs du code recompilé : tables de 256 pages de 256 octets (0 : runtime).
    pub read_map: usize,
    pub write_map: usize,
    flags_set: bool,
    /// Durées étirées (`z80_recomp::Stretch`) : le bloc s'arrête après l'instruction qui atteint cette durée.
    pub limit: u32,
}

pub mod offsets {
    use super::Z80;
    use std::mem::offset_of;
    pub const A: i32 = offset_of!(Z80, a) as i32;
    pub const F: i32 = offset_of!(Z80, f) as i32;
    pub const B: i32 = offset_of!(Z80, b) as i32;
    pub const C: i32 = offset_of!(Z80, c) as i32;
    pub const D: i32 = offset_of!(Z80, d) as i32;
    pub const E: i32 = offset_of!(Z80, e) as i32;
    pub const H: i32 = offset_of!(Z80, h) as i32;
    pub const L: i32 = offset_of!(Z80, l) as i32;
    pub const ALT: i32 = offset_of!(Z80, alt) as i32;
    pub const IX: i32 = offset_of!(Z80, ix) as i32;
    pub const IY: i32 = offset_of!(Z80, iy) as i32;
    pub const SP: i32 = offset_of!(Z80, sp) as i32;
    pub const PC: i32 = offset_of!(Z80, pc) as i32;
    pub const I: i32 = offset_of!(Z80, i) as i32;
    pub const R: i32 = offset_of!(Z80, r) as i32;
    pub const IFF1: i32 = offset_of!(Z80, iff1) as i32;
    pub const IFF2: i32 = offset_of!(Z80, iff2) as i32;
    pub const IM: i32 = offset_of!(Z80, im) as i32;
    pub const HALTED: i32 = offset_of!(Z80, halted) as i32;
    pub const EI_DELAY: i32 = offset_of!(Z80, ei_delay) as i32;
    pub const HELPERS: i32 = offset_of!(Z80, helpers) as i32;
    pub const WZ: i32 = offset_of!(Z80, wz) as i32;
    pub const Q: i32 = offset_of!(Z80, q) as i32;
    pub const CYCLES: i32 = offset_of!(Z80, cycles) as i32;
    pub const READ_MAP: i32 = offset_of!(Z80, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(Z80, write_map) as i32;
    pub const LIMIT: i32 = offset_of!(Z80, limit) as i32;
}

/// DAA : (A, F) corrigés.
pub fn daa(a: u8, f: u8) -> (u8, u8) {
    let mut corr = 0u8;
    let mut carry = f & CF != 0;
    if f & HF != 0 || a & 0xF > 9 {
        corr |= 0x06;
    }
    if carry || a > 0x99 {
        corr |= 0x60;
        carry = true;
    }
    let r = if f & NF != 0 { a.wrapping_sub(corr) } else { a.wrapping_add(corr) };
    let h = if f & NF != 0 { f & HF != 0 && a & 0xF < 6 } else { a & 0xF > 9 };
    (r, szp(r) | (f & NF) | if carry { CF } else { 0 } | if h { HF } else { 0 })
}

fn parity(v: u8) -> bool {
    v.count_ones() % 2 == 0
}
fn szp(v: u8) -> u8 {
    (v & (SF | YF | XF)) | if v == 0 { ZF } else { 0 } | if parity(v) { PF } else { 0 }
}

/// Drapeaux d'INI, OUTI et variantes : octet transféré, somme interne, B décrémenté.
pub fn block_io_flags(v: u8, t: u16, b: u8) -> u8 {
    (b & (SF | YF | XF)) | if b == 0 { ZF } else { 0 } | if v & 0x80 != 0 { NF } else { 0 } | if t > 0xFF { HF | CF } else { 0 } | if parity((t as u8 & 7) ^ b) { PF } else { 0 }
}

/// Les mêmes quand l'instruction se répète : bits 3 et 5 de PC, parité et H retouchés.
pub fn block_io_again(f: u8, v: u8, b: u8, pc: u16) -> u8 {
    let mut f = (f & !(YF | XF)) | ((pc >> 8) as u8 & (YF | XF));
    let odd = |x: u8| if parity(x & 7) { 0 } else { PF };
    if f & CF != 0 {
        f &= !HF;
        if v & 0x80 != 0 {
            f ^= odd(b.wrapping_sub(1));
            f |= if b & 0xF == 0 { HF } else { 0 };
        } else {
            f ^= odd(b.wrapping_add(1));
            f |= if b & 0xF == 0xF { HF } else { 0 };
        }
    } else {
        f ^= odd(b);
    }
    f
}

/// Registre d'index courant (HL, IX ou IY) des instructions préfixées.
#[derive(Clone, Copy, PartialEq)]
enum Idx {
    Hl,
    Ix,
    Iy,
}

impl Z80 {
    pub fn reset(&mut self) {
        let (helpers, exact, read_map, write_map) = (self.helpers, self.exact, self.read_map, self.write_map);
        *self = Z80 { sp: 0xFFFF, a: 0xFF, f: 0xFF, helpers, exact, read_map, write_map, ..Default::default() };
    }

    fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }
    fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }
    fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }
    fn set_bc(&mut self, v: u16) {
        [self.b, self.c] = v.to_be_bytes();
    }
    fn set_de(&mut self, v: u16) {
        [self.d, self.e] = v.to_be_bytes();
    }
    fn set_hl(&mut self, v: u16) {
        [self.h, self.l] = v.to_be_bytes();
    }
    fn idx(&self, x: Idx) -> u16 {
        match x {
            Idx::Hl => self.hl(),
            Idx::Ix => self.ix,
            Idx::Iy => self.iy,
        }
    }
    fn set_idx(&mut self, x: Idx, v: u16) {
        match x {
            Idx::Hl => self.set_hl(v),
            Idx::Ix => self.ix = v,
            Idx::Iy => self.iy = v,
        }
    }

    fn fetch<B: BusZ80>(&mut self, bus: &mut B) -> u8 {
        let v = bus.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }
    fn fetch16<B: BusZ80>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch(bus) as u16;
        lo | ((self.fetch(bus) as u16) << 8)
    }
    fn read16<B: BusZ80>(bus: &mut B, a: u16) -> u16 {
        bus.read(a) as u16 | ((bus.read(a.wrapping_add(1)) as u16) << 8)
    }
    fn write16<B: BusZ80>(bus: &mut B, a: u16, v: u16) {
        bus.write(a, v as u8);
        bus.write(a.wrapping_add(1), (v >> 8) as u8);
    }
    fn push<B: BusZ80>(&mut self, bus: &mut B, v: u16) {
        self.sp = self.sp.wrapping_sub(2);
        Self::write16(bus, self.sp, v);
    }
    fn pop<B: BusZ80>(&mut self, bus: &mut B) -> u16 {
        let v = Self::read16(bus, self.sp);
        self.sp = self.sp.wrapping_add(2);
        v
    }

    /// Registre 8 bits d'index r (B, C, D, E, H, L, (HL), A) ; H et L remplacés par IXh / IXl sous préfixe,
    /// (HL) par (IX+d) dont l'adresse est `mem`.
    fn get_r<B: BusZ80>(&mut self, bus: &mut B, r: u8, x: Idx, mem: u16) -> u8 {
        match r {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => match x {
                Idx::Hl => self.h,
                Idx::Ix => (self.ix >> 8) as u8,
                Idx::Iy => (self.iy >> 8) as u8,
            },
            5 => match x {
                Idx::Hl => self.l,
                Idx::Ix => self.ix as u8,
                Idx::Iy => self.iy as u8,
            },
            6 => bus.read(mem),
            _ => self.a,
        }
    }
    fn set_r<B: BusZ80>(&mut self, bus: &mut B, r: u8, x: Idx, mem: u16, v: u8) {
        match r {
            0 => self.b = v,
            1 => self.c = v,
            2 => self.d = v,
            3 => self.e = v,
            4 => match x {
                Idx::Hl => self.h = v,
                Idx::Ix => self.ix = (self.ix & 0x00FF) | ((v as u16) << 8),
                Idx::Iy => self.iy = (self.iy & 0x00FF) | ((v as u16) << 8),
            },
            5 => match x {
                Idx::Hl => self.l = v,
                Idx::Ix => self.ix = (self.ix & 0xFF00) | v as u16,
                Idx::Iy => self.iy = (self.iy & 0xFF00) | v as u16,
            },
            6 => bus.write(mem, v),
            _ => self.a = v,
        }
    }
    /// Paire d'index p (BC, DE, HL/IX/IY, SP).
    fn get_rp(&self, p: u8, x: Idx) -> u16 {
        match p {
            0 => self.bc(),
            1 => self.de(),
            2 => self.idx(x),
            _ => self.sp,
        }
    }
    fn set_rp(&mut self, p: u8, x: Idx, v: u16) {
        match p {
            0 => self.set_bc(v),
            1 => self.set_de(v),
            2 => self.set_idx(x, v),
            _ => self.sp = v,
        }
    }

    fn cond(&self, c: u8) -> bool {
        match c {
            0 => self.f & ZF == 0,
            1 => self.f & ZF != 0,
            2 => self.f & CF == 0,
            3 => self.f & CF != 0,
            4 => self.f & PF == 0,
            5 => self.f & PF != 0,
            6 => self.f & SF == 0,
            _ => self.f & SF != 0,
        }
    }

    // --- Arithmétique ---

    fn alu(&mut self, op: u8, v: u8) {
        let a = self.a;
        match op {
            0 | 1 => {
                let c = if op == 1 { (self.f & CF) as u16 } else { 0 };
                let r = a as u16 + v as u16 + c;
                let r8 = r as u8;
                self.f = (r8 & (SF | YF | XF))
                    | if r8 == 0 { ZF } else { 0 }
                    | if (a & 0xF) + (v & 0xF) + c as u8 > 0xF { HF } else { 0 }
                    | if (!(a ^ v) & (a ^ r8)) & 0x80 != 0 { PF } else { 0 }
                    | if r > 0xFF { CF } else { 0 };
                self.flags_set = true;
                self.a = r8;
            }
            2 | 3 | 7 => {
                let c = if op == 3 { (self.f & CF) as u16 } else { 0 };
                let r = (a as u16).wrapping_sub(v as u16).wrapping_sub(c);
                let r8 = r as u8;
                let flags_xy = if op == 7 { v } else { r8 };
                self.f = (r8 & SF)
                    | (flags_xy & (YF | XF))
                    | if r8 == 0 { ZF } else { 0 }
                    | if (a & 0xF) < (v & 0xF) + c as u8 { HF } else { 0 }
                    | if ((a ^ v) & (a ^ r8)) & 0x80 != 0 { PF } else { 0 }
                    | NF
                    | if r > 0xFF { CF } else { 0 };
                self.flags_set = true;
                if op != 7 {
                    self.a = r8;
                }
            }
            4 => {
                self.a &= v;
                self.f = szp(self.a) | HF;
                self.flags_set = true;
            }
            5 => {
                self.a ^= v;
                self.f = szp(self.a);
                self.flags_set = true;
            }
            _ => {
                self.a |= v;
                self.f = szp(self.a);
                self.flags_set = true;
            }
        }
    }
    fn inc8(&mut self, v: u8) -> u8 {
        let r = v.wrapping_add(1);
        self.f = (self.f & CF) | (r & (SF | YF | XF)) | if r == 0 { ZF } else { 0 } | if v & 0xF == 0xF { HF } else { 0 } | if v == 0x7F { PF } else { 0 };
                self.flags_set = true;
        r
    }
    fn dec8(&mut self, v: u8) -> u8 {
        let r = v.wrapping_sub(1);
        self.f = (self.f & CF) | (r & (SF | YF | XF)) | if r == 0 { ZF } else { 0 } | if v & 0xF == 0 { HF } else { 0 } | if v == 0x80 { PF } else { 0 } | NF;
                self.flags_set = true;
        r
    }
    fn add16(&mut self, a: u16, b: u16) -> u16 {
        let r = a as u32 + b as u32;
        self.f = (self.f & (SF | ZF | PF)) | ((r >> 8) as u8 & (YF | XF)) | if (a & 0xFFF) + (b & 0xFFF) > 0xFFF { HF } else { 0 } | if r > 0xFFFF { CF } else { 0 };
                self.flags_set = true;
        r as u16
    }
    fn adc16(&mut self, a: u16, b: u16) -> u16 {
        let c = (self.f & CF) as u32;
        let r = a as u32 + b as u32 + c;
        let r16 = r as u16;
        self.f = ((r16 >> 8) as u8 & (SF | YF | XF))
            | if r16 == 0 { ZF } else { 0 }
            | if (a & 0xFFF) as u32 + (b & 0xFFF) as u32 + c > 0xFFF { HF } else { 0 }
            | if (!(a ^ b) & (a ^ r16)) & 0x8000 != 0 { PF } else { 0 }
            | if r > 0xFFFF { CF } else { 0 };
                self.flags_set = true;
        r16
    }
    fn sbc16(&mut self, a: u16, b: u16) -> u16 {
        let c = (self.f & CF) as u32;
        let r = (a as u32).wrapping_sub(b as u32).wrapping_sub(c);
        let r16 = r as u16;
        self.f = ((r16 >> 8) as u8 & (SF | YF | XF))
            | if r16 == 0 { ZF } else { 0 }
            | if ((a & 0xFFF) as u32) < (b & 0xFFF) as u32 + c { HF } else { 0 }
            | if ((a ^ b) & (a ^ r16)) & 0x8000 != 0 { PF } else { 0 }
            | NF
            | if r > 0xFFFF { CF } else { 0 };
                self.flags_set = true;
        r16
    }
    /// Rotations et décalages du préfixe CB.
    fn rot(&mut self, op: u8, v: u8) -> u8 {
        let c = self.f & CF;
        let (r, co) = match op {
            0 => (v.rotate_left(1), v >> 7),
            1 => (v.rotate_right(1), v & 1),
            2 => ((v << 1) | c, v >> 7),
            3 => ((v >> 1) | (c << 7), v & 1),
            4 => (v << 1, v >> 7),
            5 => ((v >> 1) | (v & 0x80), v & 1),
            6 => ((v << 1) | 1, v >> 7),
            _ => (v >> 1, v & 1),
        };
        self.f = szp(r) | co;
                self.flags_set = true;
        r
    }

    fn set_f(&mut self, f: u8) {
        self.f = f;
        self.flags_set = true;
    }
    /// LDIR, CPIR… recommencés : PC revient sur l'instruction, bits 3 et 5 pris dans PC.
    fn again(&mut self) -> u32 {
        self.pc = self.pc.wrapping_sub(2);
        self.wz = self.pc.wrapping_add(1);
        self.set_f((self.f & !(YF | XF)) | ((self.pc >> 8) as u8 & (YF | XF)));
        21
    }
    fn again_io(&mut self, v: u8) -> u32 {
        self.pc = self.pc.wrapping_sub(2);
        self.wz = self.pc.wrapping_add(1);
        self.set_f(block_io_again(self.f, v, self.b, self.pc));
        21
    }

    /// Interruption non masquable.
    pub fn nmi<B: BusZ80>(&mut self, bus: &mut B) -> u32 {
        self.halted = false;
        self.iff1 = false;
        self.q = 0;
        self.prefix();
        let pc = self.pc;
        self.push(bus, pc);
        self.pc = 0x66;
        self.wz = 0x66;
        11
    }

    /// Interruption masquable (mode 1 : RST 38h ; mode 2 : vecteur I:FF).
    pub fn irq<B: BusZ80>(&mut self, bus: &mut B) -> u32 {
        self.irq_vector(bus, 0xFF)
    }

    /// La même, l'octet du mode 2 étant fourni par le périphérique qui interrompt.
    pub fn irq_vector<B: BusZ80>(&mut self, bus: &mut B, vector: u8) -> u32 {
        if !self.iff1 || self.ei_delay {
            return 0;
        }
        self.halted = false;
        self.iff1 = false;
        self.iff2 = false;
        self.q = 0;
        self.prefix();
        let pc = self.pc;
        self.push(bus, pc);
        match self.im {
            2 => {
                let v = ((self.i as u16) << 8) | vector as u16;
                self.pc = Self::read16(bus, v);
                19
            }
            _ => {
                self.pc = 0x38;
                13
            }
        }
    }

    /// Une instruction ; rend ses cycles.
    pub fn step<B: BusZ80>(&mut self, bus: &mut B) -> u32 {
        self.ei_delay = false;
        if self.halted {
            return 4;
        }
        self.flags_set = false;
        let c = self.instr(bus);
        self.q = if self.flags_set { self.f } else { 0 };
        c
    }

    fn inc_r(&mut self) {
        self.r = (self.r & 0x80) | (self.r.wrapping_add(1) & 0x7F);
    }

    /// Lecture du second octet d'opération (R avance encore, en mode exact).
    fn prefix(&mut self) {
        if self.exact {
            self.inc_r();
        }
    }

    fn instr<B: BusZ80>(&mut self, bus: &mut B) -> u32 {
        self.inc_r();
        let op = self.fetch(bus);
        if matches!(op, 0xCB | 0xDD | 0xFD | 0xED) {
            self.prefix();
        }
        match op {
            0xCB => self.cb(bus, Idx::Hl, 0),
            0xDD => self.indexed(bus, Idx::Ix),
            0xFD => self.indexed(bus, Idx::Iy),
            0xED => self.ed(bus),
            _ => self.main(bus, op, Idx::Hl),
        }
    }

    fn indexed<B: BusZ80>(&mut self, bus: &mut B, x: Idx) -> u32 {
        // Le préfixe compte comme une instruction sans drapeaux.
        self.q = 0;
        let op = self.fetch(bus);
        match op {
            0xCB => {
                let d = self.fetch(bus) as i8 as u16;
                let base = self.idx(x).wrapping_add(d);
                self.wz = base;
                self.cb(bus, x, base) + 8
            }
            0xDD | 0xFD | 0xED => {
                self.prefix();
                let c = match op {
                    0xDD => self.indexed(bus, Idx::Ix),
                    0xFD => self.indexed(bus, Idx::Iy),
                    _ => self.ed(bus),
                };
                c + if self.exact { 4 } else { 0 }
            }
            _ => {
                let c = self.main(bus, op, x) + 4;
                // Opérande (IX+d) : lecture du déplacement et calcul de l'adresse.
                c + match op {
                    _ if !self.exact => 0,
                    0x36 => 5,
                    0x34 | 0x35 => 8,
                    0x76 => 0,
                    0x40..=0xBF if op & 7 == 6 || op & 0xF8 == 0x70 => 8,
                    _ => 0,
                }
            }
        }
    }

    /// Adresse (HL), ou (IX+d) / (IY+d) sous préfixe (déplacement lu ici).
    fn mem_addr<B: BusZ80>(&mut self, bus: &mut B, x: Idx) -> u16 {
        match x {
            Idx::Hl => self.hl(),
            _ => {
                let d = self.fetch(bus) as i8 as u16;
                self.wz = self.idx(x).wrapping_add(d);
                self.wz
            }
        }
    }

    fn main<B: BusZ80>(&mut self, bus: &mut B, op: u8, x: Idx) -> u32 {
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;
        match op >> 6 {
            1 => {
                if op == 0x76 {
                    self.halted = true;
                    return 4;
                }
                // LD r, r' : avec (IX+d), l'autre registre est le vrai H ou L.
                if z == 6 {
                    let m = self.mem_addr(bus, x);
                    let v = bus.read(m);
                    self.set_r(bus, y, Idx::Hl, m, v);
                    return 7;
                }
                if y == 6 {
                    let m = self.mem_addr(bus, x);
                    let v = self.get_r(bus, z, Idx::Hl, m);
                    bus.write(m, v);
                    return 7;
                }
                let v = self.get_r(bus, z, x, 0);
                self.set_r(bus, y, x, 0, v);
                return 4;
            }
            2 => {
                let m = if z == 6 { self.mem_addr(bus, x) } else { 0 };
                let v = self.get_r(bus, z, x, m);
                self.alu(y, v);
                return if z == 6 { 7 } else { 4 };
            }
            _ => {}
        }
        match op {
            0x00 => 4,
            0x08 => {
                std::mem::swap(&mut self.a, &mut self.alt[0]);
                std::mem::swap(&mut self.f, &mut self.alt[1]);
                4
            }
            0x10 => {
                let d = self.fetch(bus) as i8 as u16;
                self.b = self.b.wrapping_sub(1);
                if self.b != 0 {
                    self.pc = self.pc.wrapping_add(d);
                    self.wz = self.pc;
                    13
                } else {
                    8
                }
            }
            0x18 => {
                let d = self.fetch(bus) as i8 as u16;
                self.pc = self.pc.wrapping_add(d);
                self.wz = self.pc;
                12
            }
            0x20 | 0x28 | 0x30 | 0x38 => {
                let d = self.fetch(bus) as i8 as u16;
                if self.cond(y - 4) {
                    self.pc = self.pc.wrapping_add(d);
                    self.wz = self.pc;
                    12
                } else {
                    7
                }
            }
            _ if z == 1 && q == 0 && op < 0x40 => {
                let v = self.fetch16(bus);
                self.set_rp(p, x, v);
                10
            }
            _ if z == 1 && q == 1 && op < 0x40 => {
                let a = self.idx(x);
                let b = self.get_rp(p, x);
                self.wz = a.wrapping_add(1);
                let r = self.add16(a, b);
                self.set_idx(x, r);
                11
            }
            0x02 => {
                bus.write(self.bc(), self.a);
                self.wz = u16::from_be_bytes([self.a, self.c.wrapping_add(1)]);
                7
            }
            0x12 => {
                bus.write(self.de(), self.a);
                self.wz = u16::from_be_bytes([self.a, self.e.wrapping_add(1)]);
                7
            }
            0x0A => {
                self.a = bus.read(self.bc());
                self.wz = self.bc().wrapping_add(1);
                7
            }
            0x1A => {
                self.a = bus.read(self.de());
                self.wz = self.de().wrapping_add(1);
                7
            }
            0x22 => {
                let a = self.fetch16(bus);
                Self::write16(bus, a, self.idx(x));
                self.wz = a.wrapping_add(1);
                16
            }
            0x2A => {
                let a = self.fetch16(bus);
                let v = Self::read16(bus, a);
                self.set_idx(x, v);
                self.wz = a.wrapping_add(1);
                16
            }
            0x32 => {
                let a = self.fetch16(bus);
                bus.write(a, self.a);
                self.wz = u16::from_be_bytes([self.a, (a as u8).wrapping_add(1)]);
                13
            }
            0x3A => {
                let a = self.fetch16(bus);
                self.a = bus.read(a);
                self.wz = a.wrapping_add(1);
                13
            }
            _ if z == 3 && op < 0x40 => {
                let v = self.get_rp(p, x);
                let n = if q == 0 { v.wrapping_add(1) } else { v.wrapping_sub(1) };
                self.set_rp(p, x, n);
                6
            }
            _ if (z == 4 || z == 5) && op < 0x40 => {
                let m = if y == 6 { self.mem_addr(bus, x) } else { 0 };
                let v = self.get_r(bus, y, x, m);
                let r = if z == 4 { self.inc8(v) } else { self.dec8(v) };
                self.set_r(bus, y, x, m, r);
                if y == 6 {
                    11
                } else {
                    4
                }
            }
            _ if z == 6 && op < 0x40 => {
                let m = if y == 6 { self.mem_addr(bus, x) } else { 0 };
                let v = self.fetch(bus);
                self.set_r(bus, y, x, m, v);
                if y == 6 {
                    10
                } else {
                    7
                }
            }
            0x07 | 0x0F | 0x17 | 0x1F => {
                let flags = self.f & (SF | ZF | PF);
                let a = self.a;
                let r = self.rot(y, a);
                self.a = r;
                self.f = flags | (self.f & CF) | (r & (YF | XF));
                self.flags_set = true;
                4
            }
            0x27 => {
                (self.a, self.f) = daa(self.a, self.f);
                self.flags_set = true;
                4
            }
            0x2F => {
                self.a = !self.a;
                self.f = (self.f & (SF | ZF | PF | CF)) | HF | NF | (self.a & (YF | XF));
                self.flags_set = true;
                4
            }
            0x37 => {
                self.f = (self.f & (SF | ZF | PF)) | CF | (((self.q ^ self.f) | self.a) & (YF | XF));
                self.flags_set = true;
                4
            }
            0x3F => {
                let c = self.f & CF;
                self.f = (self.f & (SF | ZF | PF)) | (((self.q ^ self.f) | self.a) & (YF | XF)) | if c != 0 { HF } else { CF };
                self.flags_set = true;
                4
            }
            // --- Groupe 3 ---
            _ if op >> 6 == 3 && z == 0 => {
                if self.cond(y) {
                    self.pc = self.pop(bus);
                    self.wz = self.pc;
                    11
                } else {
                    5
                }
            }
            _ if op >> 6 == 3 && z == 1 && q == 0 => {
                let v = self.pop(bus);
                match p {
                    0 => self.set_bc(v),
                    1 => self.set_de(v),
                    2 => self.set_idx(x, v),
                    _ => {
                        self.a = (v >> 8) as u8;
                        self.f = v as u8;
                    }
                }
                10
            }
            0xC9 => {
                self.pc = self.pop(bus);
                self.wz = self.pc;
                10
            }
            0xD9 => {
                let (b, c, d, e, h, l) = (self.b, self.c, self.d, self.e, self.h, self.l);
                self.b = self.alt[2];
                self.c = self.alt[3];
                self.d = self.alt[4];
                self.e = self.alt[5];
                self.h = self.alt[6];
                self.l = self.alt[7];
                self.alt[2..8].copy_from_slice(&[b, c, d, e, h, l]);
                4
            }
            0xE9 => {
                self.pc = self.idx(x);
                4
            }
            0xF9 => {
                self.sp = self.idx(x);
                6
            }
            _ if op >> 6 == 3 && z == 2 => {
                let a = self.fetch16(bus);
                self.wz = a;
                if self.cond(y) {
                    self.pc = a;
                }
                10
            }
            0xC3 => {
                self.pc = self.fetch16(bus);
                self.wz = self.pc;
                10
            }
            0xD3 => {
                let n = self.fetch(bus) as u16 | ((self.a as u16) << 8);
                bus.port_out(n, self.a);
                self.wz = u16::from_be_bytes([self.a, (n as u8).wrapping_add(1)]);
                11
            }
            0xDB => {
                let n = self.fetch(bus) as u16 | ((self.a as u16) << 8);
                self.a = bus.port_in(n);
                self.wz = n.wrapping_add(1);
                11
            }
            0xE3 => {
                let v = Self::read16(bus, self.sp);
                Self::write16(bus, self.sp, self.idx(x));
                self.set_idx(x, v);
                self.wz = v;
                19
            }
            0xEB => {
                let (de, hl) = (self.de(), self.hl());
                self.set_de(hl);
                self.set_hl(de);
                4
            }
            0xF3 => {
                self.iff1 = false;
                self.iff2 = false;
                4
            }
            0xFB => {
                self.iff1 = true;
                self.iff2 = true;
                self.ei_delay = true;
                4
            }
            _ if op >> 6 == 3 && z == 4 => {
                let a = self.fetch16(bus);
                self.wz = a;
                if self.cond(y) {
                    let pc = self.pc;
                    self.push(bus, pc);
                    self.pc = a;
                    17
                } else {
                    10
                }
            }
            _ if op >> 6 == 3 && z == 5 && q == 0 => {
                let v = match p {
                    0 => self.bc(),
                    1 => self.de(),
                    2 => self.idx(x),
                    _ => ((self.a as u16) << 8) | self.f as u16,
                };
                self.push(bus, v);
                11
            }
            0xCD => {
                let a = self.fetch16(bus);
                let pc = self.pc;
                self.push(bus, pc);
                self.pc = a;
                self.wz = a;
                17
            }
            _ if op >> 6 == 3 && z == 6 => {
                let v = self.fetch(bus);
                self.alu(y, v);
                7
            }
            _ if op >> 6 == 3 && z == 7 => {
                let pc = self.pc;
                self.push(bus, pc);
                self.pc = (y as u16) * 8;
                self.wz = self.pc;
                11
            }
            _ => 4,
        }
    }

    fn cb<B: BusZ80>(&mut self, bus: &mut B, x: Idx, base: u16) -> u32 {
        let op = self.fetch(bus);
        let y = (op >> 3) & 7;
        let z = op & 7;
        let indexed = x != Idx::Hl;
        let m = if indexed { base } else { self.hl() };
        let v = if indexed { bus.read(m) } else { self.get_r(bus, z, Idx::Hl, m) };
        let r = match op >> 6 {
            0 => self.rot(y, v),
            1 => {
                let zero = v & (1 << y) == 0;
                // Bits 3 et 5 : ceux de WZ pour un opérande en mémoire.
                let xy = if z == 6 || indexed { (self.wz >> 8) as u8 } else { v };
                self.f = (self.f & CF) | HF | if zero { ZF | PF } else { 0 } | if y == 7 && !zero { SF } else { 0 } | (xy & (YF | XF));
                self.flags_set = true;
                return if z == 6 || indexed { 12 } else { 8 };
            }
            2 => v & !(1 << y),
            _ => v | (1 << y),
        };
        if indexed {
            bus.write(m, r);
            if z != 6 {
                self.set_r(bus, z, Idx::Hl, 0, r);
            }
        } else {
            self.set_r(bus, z, Idx::Hl, m, r);
        }
        if z == 6 || indexed {
            15
        } else {
            8
        }
    }

    fn ed<B: BusZ80>(&mut self, bus: &mut B) -> u32 {
        let op = self.fetch(bus);
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;
        match op {
            0x40..=0x7F => match z {
                0 => {
                    let v = bus.port_in(self.bc());
                    self.wz = self.bc().wrapping_add(1);
                    if y != 6 {
                        self.set_r(bus, y, Idx::Hl, 0, v);
                    }
                    self.f = (self.f & CF) | szp(v);
                self.flags_set = true;
                    12
                }
                1 => {
                    let v = if y == 6 { 0 } else { self.get_r(bus, y, Idx::Hl, 0) };
                    bus.port_out(self.bc(), v);
                    self.wz = self.bc().wrapping_add(1);
                    12
                }
                2 => {
                    let a = self.hl();
                    self.wz = a.wrapping_add(1);
                    let b = self.get_rp(p, Idx::Hl);
                    let r = if q == 0 { self.sbc16(a, b) } else { self.adc16(a, b) };
                    self.set_hl(r);
                    15
                }
                3 => {
                    let a = self.fetch16(bus);
                    if q == 0 {
                        Self::write16(bus, a, self.get_rp(p, Idx::Hl));
                    } else {
                        let v = Self::read16(bus, a);
                        self.set_rp(p, Idx::Hl, v);
                    }
                    self.wz = a.wrapping_add(1);
                    20
                }
                4 => {
                    let a = self.a;
                    self.a = 0;
                    self.alu(2, a);
                    8
                }
                5 => {
                    self.pc = self.pop(bus);
                    self.wz = self.pc;
                    self.iff1 = self.iff2;
                    14
                }
                6 => {
                    self.im = match y & 3 {
                        2 => 1,
                        3 => 2,
                        _ => 0,
                    };
                    8
                }
                _ => {
                    match y {
                        0 => self.i = self.a,
                        1 => self.r = self.a,
                        2 => {
                            self.a = self.i;
                            self.f = (self.f & CF) | (szp(self.a) & !PF) | if self.iff2 { PF } else { 0 };
                self.flags_set = true;
                        }
                        3 => {
                            self.a = self.r;
                            self.f = (self.f & CF) | (szp(self.a) & !PF) | if self.iff2 { PF } else { 0 };
                self.flags_set = true;
                        }
                        4 | 5 => {
                            // RRD, RLD
                            let hl = self.hl();
                            let m = bus.read(hl);
                            let (na, nm) = if y == 4 { ((self.a & 0xF0) | (m & 0x0F), (self.a << 4) | (m >> 4)) } else { ((self.a & 0xF0) | (m >> 4), (m << 4) | (self.a & 0x0F)) };
                            self.a = na;
                            self.wz = hl.wrapping_add(1);
                            bus.write(hl, nm);
                            self.f = (self.f & CF) | szp(na);
                self.flags_set = true;
                        }
                        _ => {}
                    }
                    if self.exact && y >= 4 {
                        return if y < 6 { 18 } else { 8 };
                    }
                    9
                }
            },
            0xA0..=0xBB if z <= 3 && y >= 4 => {
                // LDI, CPI, INI, OUTI et leurs variantes (D, IR, DR)
                let inc = y & 1 == 0;
                let repeat = y >= 6;
                let step = |v: u16| if inc { v.wrapping_add(1) } else { v.wrapping_sub(1) };
                match z {
                    0 => {
                        let v = bus.read(self.hl());
                        bus.write(self.de(), v);
                        let (hl, de) = (step(self.hl()), step(self.de()));
                        self.set_hl(hl);
                        self.set_de(de);
                        let bc = self.bc().wrapping_sub(1);
                        self.set_bc(bc);
                        let n = self.a.wrapping_add(v);
                        self.set_f((self.f & (SF | ZF | CF)) | (n << 4 & YF) | (n & XF) | if bc != 0 { PF } else { 0 });
                        if repeat && bc != 0 {
                            return self.again();
                        }
                        16
                    }
                    1 => {
                        let v = bus.read(self.hl());
                        let r = self.a.wrapping_sub(v);
                        let hl = step(self.hl());
                        self.set_hl(hl);
                        let bc = self.bc().wrapping_sub(1);
                        self.set_bc(bc);
                        let h = (self.a & 0xF) < (v & 0xF);
                        let n = r.wrapping_sub(h as u8);
                        self.wz = step(self.wz);
                        self.set_f((self.f & CF) | NF | (r & SF) | (n << 4 & YF) | (n & XF) | if r == 0 { ZF } else { 0 } | if h { HF } else { 0 } | if bc != 0 { PF } else { 0 });
                        if repeat && bc != 0 && r != 0 {
                            return self.again();
                        }
                        16
                    }
                    2 => {
                        let v = bus.port_in(self.bc());
                        self.wz = step(self.bc());
                        bus.write(self.hl(), v);
                        let hl = step(self.hl());
                        self.set_hl(hl);
                        self.b = self.b.wrapping_sub(1);
                        let t = v as u16 + if inc { self.c.wrapping_add(1) } else { self.c.wrapping_sub(1) } as u16;
                        self.set_f(block_io_flags(v, t, self.b));
                        if repeat && self.b != 0 {
                            return self.again_io(v);
                        }
                        16
                    }
                    _ => {
                        let v = bus.read(self.hl());
                        self.b = self.b.wrapping_sub(1);
                        self.wz = step(self.bc());
                        bus.port_out(self.bc(), v);
                        let hl = step(self.hl());
                        self.set_hl(hl);
                        self.set_f(block_io_flags(v, v as u16 + self.l as u16, self.b));
                        if repeat && self.b != 0 {
                            return self.again_io(v);
                        }
                        16
                    }
                }
            }
            _ => 8,
        }
    }
}
