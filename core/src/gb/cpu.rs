//! Processeur SM83 : état (partagé avec le code recompilé, à des positions fixes) et interpréteur de
//! référence. L'interpréteur exécute le code placé en mémoire vive et sert à vérifier le recompilateur.
use super::decode;
use super::Gb;

pub const FZ: u8 = 0x80;
pub const FN: u8 = 0x40;
pub const FH: u8 = 0x20;
pub const FC: u8 = 0x10;

/// Registres et état du processeur. Le code recompilé y lit et écrit aux positions de `offsets`.
#[repr(C)]
#[derive(Clone, Default)]
pub struct Cpu {
    pub a: u8,
    pub f: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
    pub e: u8,
    pub h: u8,
    pub l: u8,
    pub sp: u16,
    pub pc: u16,
    pub ime: u8,
    pub halted: u8,
    /// EI : interruptions permises après l'instruction suivante.
    pub ime_pending: u8,
    pub stopped: u8,
    /// Cycles (4,19 MHz) depuis le démarrage.
    pub cycles: u64,
    /// Fonctions du runtime appelées par le code recompilé (lecture, écriture, DAA…).
    pub helpers: [usize; 8],
}

pub mod offsets {
    pub const A: i32 = 0;
    pub const F: i32 = 1;
    pub const B: i32 = 2;
    pub const C: i32 = 3;
    pub const D: i32 = 4;
    pub const E: i32 = 5;
    pub const H: i32 = 6;
    pub const L: i32 = 7;
    pub const SP: i32 = 8;
    pub const PC: i32 = 10;
    pub const IME: i32 = 12;
    pub const HALTED: i32 = 13;
    pub const IME_PENDING: i32 = 14;
    pub const STOPPED: i32 = 15;
    pub const HELPERS: i32 = 24;
}

#[test]
fn layout() {
    let c = Cpu::default();
    let base = &c as *const Cpu as usize;
    assert_eq!(&c.sp as *const u16 as usize - base, offsets::SP as usize);
    assert_eq!(&c.pc as *const u16 as usize - base, offsets::PC as usize);
    assert_eq!(&c.ime as *const u8 as usize - base, offsets::IME as usize);
    assert_eq!(&c.helpers as *const usize as usize - base, offsets::HELPERS as usize);
}

impl Cpu {
    pub fn new(cgb: bool) -> Cpu {
        // État après la ROM de démarrage.
        let mut c = Cpu { a: if cgb { 0x11 } else { 0x01 }, f: 0xB0, b: 0, c: 0x13, d: 0, e: 0xD8, h: 0x01, l: 0x4D, sp: 0xFFFE, pc: 0x0100, ..Default::default() };
        if cgb {
            c.f = 0x80;
            c.c = 0;
            c.d = 0xFF;
            c.e = 0x56;
            c.h = 0;
            c.l = 0x0D;
        }
        c
    }
    #[inline]
    pub fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }
    #[inline]
    pub fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }
    #[inline]
    pub fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }
    #[inline]
    pub fn set_bc(&mut self, v: u16) {
        [self.b, self.c] = v.to_be_bytes();
    }
    #[inline]
    pub fn set_de(&mut self, v: u16) {
        [self.d, self.e] = v.to_be_bytes();
    }
    #[inline]
    pub fn set_hl(&mut self, v: u16) {
        [self.h, self.l] = v.to_be_bytes();
    }
}

// --- Opérations arithmétiques, partagées avec le recompilateur (aide DAA) et les essais ---

pub fn alu(op: u8, a: u8, v: u8, f: u8) -> (u8, u8) {
    let carry = (f & FC != 0) as u8;
    match op & 7 {
        0 | 1 => {
            let c = if op & 7 == 1 { carry } else { 0 };
            let r = a as u16 + v as u16 + c as u16;
            let h = (a & 0xF) + (v & 0xF) + c > 0xF;
            let res = r as u8;
            (res, z(res) | if h { FH } else { 0 } | if r > 0xFF { FC } else { 0 })
        }
        2 | 3 | 7 => {
            let c = if op & 7 == 3 { carry } else { 0 };
            let r = (a as i16) - (v as i16) - c as i16;
            let h = ((a & 0xF) as i16) - ((v & 0xF) as i16) - (c as i16) < 0;
            let res = r as u8;
            let flags = z(res) | FN | if h { FH } else { 0 } | if r < 0 { FC } else { 0 };
            (if op & 7 == 7 { a } else { res }, flags)
        }
        4 => {
            let r = a & v;
            (r, z(r) | FH)
        }
        5 => {
            let r = a ^ v;
            (r, z(r))
        }
        _ => {
            let r = a | v;
            (r, z(r))
        }
    }
}

#[inline]
fn z(v: u8) -> u8 {
    if v == 0 {
        FZ
    } else {
        0
    }
}

pub fn daa(a: u8, f: u8) -> (u8, u8) {
    let mut a = a;
    let mut carry = f & FC != 0;
    if f & FN == 0 {
        if carry || a > 0x99 {
            a = a.wrapping_add(0x60);
            carry = true;
        }
        if f & FH != 0 || (a & 0x0F) > 0x09 {
            a = a.wrapping_add(0x06);
        }
    } else {
        if carry {
            a = a.wrapping_sub(0x60);
        }
        if f & FH != 0 {
            a = a.wrapping_sub(0x06);
        }
    }
    (a, z(a) | (f & FN) | if carry { FC } else { 0 })
}

/// Préfixe CB : rotations, décalages, SWAP, BIT, RES, SET sur `v`. Rend (valeur, drapeaux).
pub fn cb(op: u8, v: u8, f: u8) -> (u8, u8) {
    let carry = (f & FC != 0) as u8;
    let bit = (op >> 3) & 7;
    match op >> 6 {
        0 => {
            let (r, c) = match bit {
                0 => (v.rotate_left(1), v >> 7),
                1 => (v.rotate_right(1), v & 1),
                2 => ((v << 1) | carry, v >> 7),
                3 => ((v >> 1) | (carry << 7), v & 1),
                4 => (v << 1, v >> 7),
                5 => ((v >> 1) | (v & 0x80), v & 1),
                6 => (v.rotate_left(4), 0),
                _ => (v >> 1, v & 1),
            };
            (r, z(r) | if c != 0 { FC } else { 0 })
        }
        1 => (v, (f & FC) | FH | if v & (1 << bit) == 0 { FZ } else { 0 }),
        2 => (v & !(1 << bit), f),
        _ => (v | (1 << bit), f),
    }
}

impl Gb {
    #[inline]
    fn fetch8(&mut self) -> u8 {
        let v = self.bus.read(self.cpu.pc);
        self.cpu.pc = self.cpu.pc.wrapping_add(1);
        v
    }
    #[inline]
    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        let hi = self.fetch8() as u16;
        lo | (hi << 8)
    }
    #[inline]
    pub(crate) fn push16(&mut self, v: u16) {
        self.cpu.sp = self.cpu.sp.wrapping_sub(1);
        self.bus.write(self.cpu.sp, (v >> 8) as u8);
        self.cpu.sp = self.cpu.sp.wrapping_sub(1);
        self.bus.write(self.cpu.sp, v as u8);
    }
    #[inline]
    fn pop16(&mut self) -> u16 {
        let lo = self.bus.read(self.cpu.sp) as u16;
        self.cpu.sp = self.cpu.sp.wrapping_add(1);
        let hi = self.bus.read(self.cpu.sp) as u16;
        self.cpu.sp = self.cpu.sp.wrapping_add(1);
        lo | (hi << 8)
    }
    /// Registre 8 bits d'index `r` (B, C, D, E, H, L, (HL), A).
    fn get_r(&mut self, r: u8) -> u8 {
        match r {
            0 => self.cpu.b,
            1 => self.cpu.c,
            2 => self.cpu.d,
            3 => self.cpu.e,
            4 => self.cpu.h,
            5 => self.cpu.l,
            6 => self.bus.read(self.cpu.hl()),
            _ => self.cpu.a,
        }
    }
    fn set_r(&mut self, r: u8, v: u8) {
        match r {
            0 => self.cpu.b = v,
            1 => self.cpu.c = v,
            2 => self.cpu.d = v,
            3 => self.cpu.e = v,
            4 => self.cpu.h = v,
            5 => self.cpu.l = v,
            6 => {
                self.bus.write(self.cpu.hl(), v);
            }
            _ => self.cpu.a = v,
        }
    }
    fn get_rr(&self, i: u8) -> u16 {
        match i {
            0 => self.cpu.bc(),
            1 => self.cpu.de(),
            2 => self.cpu.hl(),
            _ => self.cpu.sp,
        }
    }
    fn set_rr(&mut self, i: u8, v: u16) {
        match i {
            0 => self.cpu.set_bc(v),
            1 => self.cpu.set_de(v),
            2 => self.cpu.set_hl(v),
            _ => self.cpu.sp = v,
        }
    }
    fn cond(&self, op: u8) -> bool {
        match decode::cond_index(op) {
            0 => self.cpu.f & FZ == 0,
            1 => self.cpu.f & FZ != 0,
            2 => self.cpu.f & FC == 0,
            _ => self.cpu.f & FC != 0,
        }
    }

    /// Exécute une instruction ; rend sa durée en cycles.
    pub fn step(&mut self) -> u32 {
        let op = self.fetch8();
        let (base, taken) = decode::cycles(op, 0);
        match op {
            0x00 => {}
            0x01 | 0x11 | 0x21 | 0x31 => {
                let v = self.fetch16();
                self.set_rr(op >> 4, v);
            }
            0x02 => {
                self.bus.write(self.cpu.bc(), self.cpu.a);
            }
            0x12 => {
                self.bus.write(self.cpu.de(), self.cpu.a);
            }
            0x22 => {
                let hl = self.cpu.hl();
                self.bus.write(hl, self.cpu.a);
                self.cpu.set_hl(hl.wrapping_add(1));
            }
            0x32 => {
                let hl = self.cpu.hl();
                self.bus.write(hl, self.cpu.a);
                self.cpu.set_hl(hl.wrapping_sub(1));
            }
            0x0A => self.cpu.a = self.bus.read(self.cpu.bc()),
            0x1A => self.cpu.a = self.bus.read(self.cpu.de()),
            0x2A => {
                let hl = self.cpu.hl();
                self.cpu.a = self.bus.read(hl);
                self.cpu.set_hl(hl.wrapping_add(1));
            }
            0x3A => {
                let hl = self.cpu.hl();
                self.cpu.a = self.bus.read(hl);
                self.cpu.set_hl(hl.wrapping_sub(1));
            }
            0x03 | 0x13 | 0x23 | 0x33 => {
                let i = op >> 4;
                let v = self.get_rr(i).wrapping_add(1);
                self.set_rr(i, v);
            }
            0x0B | 0x1B | 0x2B | 0x3B => {
                let i = op >> 4;
                let v = self.get_rr(i).wrapping_sub(1);
                self.set_rr(i, v);
            }
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let r = op >> 3;
                let v = self.get_r(r);
                let n = v.wrapping_add(1);
                self.cpu.f = (self.cpu.f & FC) | z(n) | if v & 0xF == 0xF { FH } else { 0 };
                self.set_r(r, n);
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let r = op >> 3;
                let v = self.get_r(r);
                let n = v.wrapping_sub(1);
                self.cpu.f = (self.cpu.f & FC) | z(n) | FN | if v & 0xF == 0 { FH } else { 0 };
                self.set_r(r, n);
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let v = self.fetch8();
                self.set_r(op >> 3, v);
            }
            0x07 | 0x0F | 0x17 | 0x1F => {
                // RLCA, RRCA, RLA, RRA : comme CB, avec Z toujours à 0.
                let (r, f) = cb(op & 0x18, self.cpu.a, self.cpu.f);
                self.cpu.a = r;
                self.cpu.f = f & FC;
            }
            0x08 => {
                let a = self.fetch16();
                self.bus.write(a, self.cpu.sp as u8);
                self.bus.write(a.wrapping_add(1), (self.cpu.sp >> 8) as u8);
            }
            0x09 | 0x19 | 0x29 | 0x39 => {
                let hl = self.cpu.hl();
                let v = self.get_rr(op >> 4);
                let r = hl as u32 + v as u32;
                self.cpu.f = (self.cpu.f & FZ) | if (hl & 0xFFF) + (v & 0xFFF) > 0xFFF { FH } else { 0 } | if r > 0xFFFF { FC } else { 0 };
                self.cpu.set_hl(r as u16);
            }
            0x10 => {
                self.fetch8();
                self.stop();
            }
            0x18 => {
                let e = self.fetch8() as i8;
                self.cpu.pc = self.cpu.pc.wrapping_add(e as u16);
            }
            0x20 | 0x28 | 0x30 | 0x38 => {
                let e = self.fetch8() as i8;
                if self.cond(op) {
                    self.cpu.pc = self.cpu.pc.wrapping_add(e as u16);
                    return taken;
                }
            }
            0x27 => {
                let (a, f) = daa(self.cpu.a, self.cpu.f);
                self.cpu.a = a;
                self.cpu.f = f;
            }
            0x2F => {
                self.cpu.a = !self.cpu.a;
                self.cpu.f |= FN | FH;
            }
            0x37 => self.cpu.f = (self.cpu.f & FZ) | FC,
            0x3F => self.cpu.f = (self.cpu.f & FZ) | ((self.cpu.f & FC) ^ FC),
            0x76 => self.cpu.halted = 1,
            0x40..=0x7F => {
                let v = self.get_r(op & 7);
                self.set_r((op >> 3) & 7, v);
            }
            0x80..=0xBF => {
                let v = self.get_r(op & 7);
                let (a, f) = alu((op >> 3) & 7, self.cpu.a, v, self.cpu.f);
                self.cpu.a = a;
                self.cpu.f = f;
            }
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let v = self.fetch8();
                let (a, f) = alu((op >> 3) & 7, self.cpu.a, v, self.cpu.f);
                self.cpu.a = a;
                self.cpu.f = f;
            }
            0xC0 | 0xC8 | 0xD0 | 0xD8 => {
                if self.cond(op) {
                    self.cpu.pc = self.pop16();
                    return taken;
                }
            }
            0xC9 => self.cpu.pc = self.pop16(),
            0xD9 => {
                self.cpu.pc = self.pop16();
                self.cpu.ime = 1;
            }
            0xC1 | 0xD1 | 0xE1 => {
                let v = self.pop16();
                self.set_rr((op >> 4) & 3, v);
            }
            0xF1 => {
                let v = self.pop16();
                self.cpu.a = (v >> 8) as u8;
                self.cpu.f = v as u8 & 0xF0;
            }
            0xC5 | 0xD5 | 0xE5 => {
                let v = self.get_rr((op >> 4) & 3);
                self.push16(v);
            }
            0xF5 => {
                let v = ((self.cpu.a as u16) << 8) | self.cpu.f as u16;
                self.push16(v);
            }
            0xC3 => self.cpu.pc = self.fetch16(),
            0xC2 | 0xCA | 0xD2 | 0xDA => {
                let a = self.fetch16();
                if self.cond(op) {
                    self.cpu.pc = a;
                    return taken;
                }
            }
            0xCD => {
                let a = self.fetch16();
                self.push16(self.cpu.pc);
                self.cpu.pc = a;
            }
            0xC4 | 0xCC | 0xD4 | 0xDC => {
                let a = self.fetch16();
                if self.cond(op) {
                    self.push16(self.cpu.pc);
                    self.cpu.pc = a;
                    return taken;
                }
            }
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                self.push16(self.cpu.pc);
                self.cpu.pc = (op & 0x38) as u16;
            }
            0xCB => {
                let o = self.fetch8();
                let r = o & 7;
                let v = self.get_r(r);
                let (n, f) = cb(o, v, self.cpu.f);
                self.cpu.f = f;
                if o >> 6 != 1 {
                    self.set_r(r, n);
                }
                return decode::cycles(0xCB, o).0;
            }
            0xE0 => {
                let a = 0xFF00 | self.fetch8() as u16;
                self.bus.write(a, self.cpu.a);
            }
            0xF0 => {
                let a = 0xFF00 | self.fetch8() as u16;
                self.cpu.a = self.bus.read(a);
            }
            0xE2 => {
                self.bus.write(0xFF00 | self.cpu.c as u16, self.cpu.a);
            }
            0xF2 => self.cpu.a = self.bus.read(0xFF00 | self.cpu.c as u16),
            0xEA => {
                let a = self.fetch16();
                self.bus.write(a, self.cpu.a);
            }
            0xFA => {
                let a = self.fetch16();
                self.cpu.a = self.bus.read(a);
            }
            0xE8 | 0xF8 => {
                let e = self.fetch8();
                let sp = self.cpu.sp;
                let r = sp.wrapping_add(e as i8 as u16);
                self.cpu.f = if (sp & 0xF) + (e as u16 & 0xF) > 0xF { FH } else { 0 } | if (sp & 0xFF) + e as u16 > 0xFF { FC } else { 0 };
                if op == 0xE8 {
                    self.cpu.sp = r;
                } else {
                    self.cpu.set_hl(r);
                }
            }
            0xE9 => self.cpu.pc = self.cpu.hl(),
            0xF9 => self.cpu.sp = self.cpu.hl(),
            0xF3 => {
                self.cpu.ime = 0;
                self.cpu.ime_pending = 0;
            }
            0xFB => self.cpu.ime_pending = 1,
            _ => {
                // Code sans instruction : le processeur se bloque.
                self.cpu.pc = self.cpu.pc.wrapping_sub(1);
                self.cpu.halted = 2;
            }
        }
        base
    }

    /// STOP : changement de vitesse (Game Boy Color) s'il a été préparé, sinon rien.
    pub(crate) fn stop(&mut self) {
        if self.bus.cgb && self.bus.key1_prepare {
            self.bus.double_speed = !self.bus.double_speed;
            self.bus.key1_prepare = false;
            self.bus.timer.div = 0;
        }
    }
}
