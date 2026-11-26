//! Processeur 65816 (Ricoh 5A22) de la Super Nintendo : registres, routines partagées avec le recompilateur
//! (ADC, SBC, interruptions) et interpréteur de référence, qui ne sert qu'aux essais : le recompilateur
//! (recomp.rs) est comparé à lui bloc par bloc.
//!
//! Registres de 8 ou 16 bits selon les drapeaux M (accumulateur) et X (index) ; mode émulation 6502 (E) ;
//! adresses de 24 bits (banque de programme PB, banque de données DB). Chaque accès mémoire coûte au bus
//! sa durée (cycles de l'horloge maîtresse, selon la zone), les cycles internes 6.

pub const C: u8 = 0x01;
pub const Z: u8 = 0x02;
pub const I: u8 = 0x04;
pub const D: u8 = 0x08;
pub const X: u8 = 0x10;
pub const M: u8 = 0x20;
pub const V: u8 = 0x40;
pub const N: u8 = 0x80;

/// Accès mémoire du processeur ; le bus compte les cycles.
pub trait Bus65 {
    fn read(&mut self, addr: u32) -> u8;
    fn write(&mut self, addr: u32, v: u8);
    /// Cycle interne (sans accès mémoire).
    fn idle(&mut self);
}

#[repr(C)]
#[derive(Clone, Default)]
pub struct Cpu {
    pub a: u16,
    pub x: u16,
    pub y: u16,
    pub s: u16,
    pub d: u16,
    pub pc: u16,
    pub db: u8,
    pub pb: u8,
    pub p: u8,
    /// Mode émulation (6502).
    pub e: u8,
    /// WAI : attente d'une interruption ; STP : arrêt.
    pub wai: u8,
    pub stp: u8,
    /// Fonctions du runtime appelées par le code recompilé.
    pub helpers: [usize; 16],
}

pub mod offsets {
    use super::Cpu;
    use std::mem::offset_of;
    pub const A: i32 = offset_of!(Cpu, a) as i32;
    pub const X: i32 = offset_of!(Cpu, x) as i32;
    pub const Y: i32 = offset_of!(Cpu, y) as i32;
    pub const S: i32 = offset_of!(Cpu, s) as i32;
    pub const D: i32 = offset_of!(Cpu, d) as i32;
    pub const PC: i32 = offset_of!(Cpu, pc) as i32;
    pub const DB: i32 = offset_of!(Cpu, db) as i32;
    pub const PB: i32 = offset_of!(Cpu, pb) as i32;
    pub const P: i32 = offset_of!(Cpu, p) as i32;
    pub const E: i32 = offset_of!(Cpu, e) as i32;
    pub const WAI: i32 = offset_of!(Cpu, wai) as i32;
    pub const STP: i32 = offset_of!(Cpu, stp) as i32;
    pub const HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
}

impl Cpu {
    pub fn new() -> Cpu {
        Cpu { s: 0x01FF, p: M | X | I, e: 1, ..Default::default() }
    }

    /// ADC (`sbc` faux) ou SBC sur A et P, en binaire ou en décimal selon D, sur 8 ou 16 bits selon M.
    pub fn adc_sbc(a: u16, p: u8, v: u16, sbc: bool) -> (u16, u8) {
        let mut c = Cpu { a, p, ..Default::default() };
        if sbc {
            c.sbc(v);
        } else {
            c.adc(v);
        }
        (c.a, c.p)
    }
    #[inline]
    pub fn m8(&self) -> bool {
        self.p & M != 0
    }
    #[inline]
    pub fn x8(&self) -> bool {
        self.p & X != 0
    }
    #[inline]
    fn set_nz8(&mut self, v: u8) {
        self.p = (self.p & !(N | Z)) | (v & N) | if v == 0 { Z } else { 0 };
    }
    #[inline]
    fn set_nz16(&mut self, v: u16) {
        self.p = (self.p & !(N | Z)) | ((v >> 8) as u8 & N) | if v == 0 { Z } else { 0 };
    }
    #[inline]
    fn set_nz(&mut self, v: u16, eight: bool) {
        if eight {
            self.set_nz8(v as u8)
        } else {
            self.set_nz16(v)
        }
    }
    pub fn adc(&mut self, v: u16) {
        let c = (self.p & C) as u32;
        if self.m8() {
            let a = self.a & 0xFF;
            let v = v & 0xFF;
            let r = if self.p & D != 0 {
                let mut lo = (a & 0x0F) + (v & 0x0F) + c as u16;
                if lo > 9 {
                    lo += 6;
                }
                let mut r = (a & 0xF0) + (v & 0xF0) + if lo > 0x0F { 0x10 } else { 0 } + (lo & 0x0F);
                self.set_v(!(a ^ v) & (a ^ r) & 0x80 != 0);
                if r > 0x9F {
                    r += 0x60;
                }
                r
            } else {
                let r = a + v + c as u16;
                self.set_v(!(a ^ v) & (a ^ r) & 0x80 != 0);
                r
            };
            self.set_c(r > 0xFF);
            self.a = (self.a & 0xFF00) | (r & 0xFF);
            self.set_nz8(r as u8);
        } else {
            let a = self.a as u32;
            let v = v as u32;
            let r = if self.p & D != 0 {
                let mut r = (a & 0x000F) + (v & 0x000F) + c;
                if r > 0x0009 {
                    r += 0x0006;
                }
                r = (a & 0x00F0) + (v & 0x00F0) + if r > 0x000F { 0x0010 } else { 0 } + (r & 0x000F);
                if r > 0x009F {
                    r += 0x0060;
                }
                r = (a & 0x0F00) + (v & 0x0F00) + if r > 0x00FF { 0x0100 } else { 0 } + (r & 0x00FF);
                if r > 0x09FF {
                    r += 0x0600;
                }
                r = (a & 0xF000) + (v & 0xF000) + if r > 0x0FFF { 0x1000 } else { 0 } + (r & 0x0FFF);
                self.set_v(!(a ^ v) & (a ^ r) & 0x8000 != 0);
                if r > 0x9FFF {
                    r += 0x6000;
                }
                r
            } else {
                let r = a + v + c;
                self.set_v(!(a ^ v) & (a ^ r) & 0x8000 != 0);
                r
            };
            self.set_c(r > 0xFFFF);
            self.a = r as u16;
            self.set_nz16(r as u16);
        }
    }
    pub fn sbc(&mut self, v: u16) {
        if self.p & D == 0 {
            // Binaire : A + ~v + C.
            let inv = if self.m8() { !v & 0xFF } else { !v };
            self.adc(inv);
            return;
        }
        let c = (self.p & C) as i32;
        if self.m8() {
            let a = (self.a & 0xFF) as i32;
            let v = (v & 0xFF) as i32;
            let nv = !v & 0xFF;
            let mut lo = (a & 0x0F) + (nv & 0x0F) + c;
            if lo <= 0x0F {
                lo -= 6;
            }
            let mut r = (a & 0xF0) + (nv & 0xF0) + if lo > 0x0F { 0x10 } else { 0 } + (lo & 0x0F);
            self.set_v(!(a ^ nv) & (a ^ r) & 0x80 != 0);
            if r <= 0xFF {
                r -= 0x60;
            }
            self.set_c(r > 0xFF);
            self.a = (self.a & 0xFF00) | (r as u16 & 0xFF);
            self.set_nz8(r as u8);
        } else {
            let a = self.a as i32;
            let nv = !(v as i32) & 0xFFFF;
            let mut r = (a & 0x000F) + (nv & 0x000F) + c;
            if r <= 0x000F {
                r -= 0x0006;
            }
            r = (a & 0x00F0) + (nv & 0x00F0) + if r > 0x000F { 0x0010 } else { 0 } + (r & 0x000F);
            if r <= 0x00FF {
                r -= 0x0060;
            }
            r = (a & 0x0F00) + (nv & 0x0F00) + if r > 0x00FF { 0x0100 } else { 0 } + (r & 0x00FF);
            if r <= 0x0FFF {
                r -= 0x0600;
            }
            r = (a & 0xF000) + (nv & 0xF000) + if r > 0x0FFF { 0x1000 } else { 0 } + (r & 0x0FFF);
            self.set_v(!(a ^ nv) & (a ^ r) & 0x8000 != 0);
            if r <= 0xFFFF {
                r -= 0x6000;
            }
            self.set_c(r > 0xFFFF);
            self.a = r as u16;
            self.set_nz16(r as u16);
        }
    }
    #[inline]
    fn set_c(&mut self, c: bool) {
        self.p = (self.p & !C) | c as u8;
    }
    #[inline]
    fn set_v(&mut self, v: bool) {
        self.p = (self.p & !V) | if v { V } else { 0 };
    }

    /// P écrit (PLP, RTI, REP, SEP) : en mode émulation M et X restent à 1 ; X à 1 vide le haut des index.
    pub fn set_p(&mut self, v: u8) {
        self.p = v;
        if self.e != 0 {
            self.p |= M | X;
        }
        if self.p & X != 0 {
            self.x &= 0xFF;
            self.y &= 0xFF;
        }
    }
}

/// Interpréteur : le processeur et son bus.
pub struct Exec<'a, B: Bus65> {
    pub cpu: &'a mut Cpu,
    pub bus: &'a mut B,
}

impl<B: Bus65> Exec<'_, B> {
    #[inline]
    fn rd(&mut self, a: u32) -> u8 {
        self.bus.read(a & 0xFF_FFFF)
    }
    #[inline]
    fn wr(&mut self, a: u32, v: u8) {
        self.bus.write(a & 0xFF_FFFF, v)
    }
    #[inline]
    fn fetch8(&mut self) -> u8 {
        let v = self.rd(((self.cpu.pb as u32) << 16) | self.cpu.pc as u32);
        self.cpu.pc = self.cpu.pc.wrapping_add(1);
        v
    }
    #[inline]
    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch8() as u16;
        lo | ((self.fetch8() as u16) << 8)
    }
    #[inline]
    fn fetch24(&mut self) -> u32 {
        let lo = self.fetch16() as u32;
        lo | ((self.fetch8() as u32) << 16)
    }
    /// Lecture de 8 ou 16 bits ; `bank0` : la seconde lecture reste dans la banque 0 (page directe, pile).
    fn read_w(&mut self, a: u32, eight: bool, bank0: bool) -> u16 {
        let lo = self.rd(a) as u16;
        if eight {
            return lo;
        }
        let a2 = if bank0 { (a as u16).wrapping_add(1) as u32 } else { a.wrapping_add(1) };
        lo | ((self.rd(a2) as u16) << 8)
    }
    fn write_w(&mut self, a: u32, v: u16, eight: bool, bank0: bool) {
        self.wr(a, v as u8);
        if !eight {
            let a2 = if bank0 { (a as u16).wrapping_add(1) as u32 } else { a.wrapping_add(1) };
            self.wr(a2, (v >> 8) as u8);
        }
    }

    // --- Pile ---
    fn push8(&mut self, v: u8) {
        self.wr(self.cpu.s as u32, v);
        self.cpu.s = if self.cpu.e != 0 { 0x0100 | (self.cpu.s.wrapping_sub(1) & 0xFF) } else { self.cpu.s.wrapping_sub(1) };
    }
    fn pull8(&mut self) -> u8 {
        self.cpu.s = if self.cpu.e != 0 { 0x0100 | (self.cpu.s.wrapping_add(1) & 0xFF) } else { self.cpu.s.wrapping_add(1) };
        self.rd(self.cpu.s as u32)
    }
    fn push16(&mut self, v: u16) {
        self.push8((v >> 8) as u8);
        self.push8(v as u8);
    }
    fn pull16(&mut self) -> u16 {
        let lo = self.pull8() as u16;
        lo | ((self.pull8() as u16) << 8)
    }

    // --- Modes d'adressage (adresse effective, et vrai si l'accès reste en banque 0) ---
    fn dp(&mut self, off: u16) -> u32 {
        if self.cpu.d & 0xFF != 0 {
            self.bus.idle();
        }
        self.cpu.d.wrapping_add(off) as u32
    }
    fn dp_index(&mut self, idx: u16) -> u32 {
        let o = self.fetch8() as u16;
        self.bus.idle();
        if self.cpu.e != 0 && self.cpu.d & 0xFF == 0 {
            (self.cpu.d & 0xFF00) as u32 | ((o + idx) & 0xFF) as u32
        } else {
            self.dp(o.wrapping_add(idx))
        }
    }
    fn ptr16(&mut self, a: u32) -> u16 {
        self.read_w(a, false, true)
    }
    fn ptr24(&mut self, a: u32) -> u32 {
        let lo = self.ptr16(a) as u32;
        lo | ((self.rd((a as u16).wrapping_add(2) as u32) as u32) << 16)
    }
    fn db_addr(&self, a: u16) -> u32 {
        ((self.cpu.db as u32) << 16) | a as u32
    }
    /// Adresse de l'opérande selon le mode du code `op` (groupes ALU) ; (adresse, banque 0).
    fn addr(&mut self, mode: Mode) -> (u32, bool) {
        match mode {
            Mode::Dp => {
                let o = self.fetch8() as u16;
                (self.dp(o), true)
            }
            Mode::DpX => {
                let x = self.cpu.x;
                (self.dp_index(x), true)
            }
            Mode::DpY => {
                let y = self.cpu.y;
                (self.dp_index(y), true)
            }
            Mode::DpInd => {
                let o = self.fetch8() as u16;
                let p = self.dp(o);
                let a = self.ptr16(p);
                (self.db_addr(a), false)
            }
            Mode::DpIndLong => {
                let o = self.fetch8() as u16;
                let p = self.dp(o);
                (self.ptr24(p), false)
            }
            Mode::DpXInd => {
                let x = self.cpu.x;
                let p = self.dp_index(x);
                let a = self.ptr16(p);
                (self.db_addr(a), false)
            }
            Mode::DpIndY => {
                let o = self.fetch8() as u16;
                let p = self.dp(o);
                let a = self.ptr16(p);
                let base = self.db_addr(a);
                if !self.cpu.x8() || (a & 0xFF00) != (a.wrapping_add(self.cpu.y) & 0xFF00) {
                    self.bus.idle();
                }
                (base.wrapping_add(self.cpu.y as u32) & 0xFF_FFFF, false)
            }
            Mode::DpIndLongY => {
                let o = self.fetch8() as u16;
                let p = self.dp(o);
                (self.ptr24(p).wrapping_add(self.cpu.y as u32) & 0xFF_FFFF, false)
            }
            Mode::Abs => {
                let a = self.fetch16();
                (self.db_addr(a), false)
            }
            Mode::AbsX | Mode::AbsY => {
                let a = self.fetch16();
                let i = if mode == Mode::AbsX { self.cpu.x } else { self.cpu.y };
                if !self.cpu.x8() || (a & 0xFF00) != (a.wrapping_add(i) & 0xFF00) {
                    self.bus.idle();
                }
                (self.db_addr(a).wrapping_add(i as u32) & 0xFF_FFFF, false)
            }
            Mode::Long => (self.fetch24(), false),
            Mode::LongX => {
                let a = self.fetch24();
                (a.wrapping_add(self.cpu.x as u32) & 0xFF_FFFF, false)
            }
            Mode::Sr => {
                let o = self.fetch8() as u16;
                self.bus.idle();
                (self.cpu.s.wrapping_add(o) as u32, true)
            }
            Mode::SrIndY => {
                let o = self.fetch8() as u16;
                self.bus.idle();
                let p = self.cpu.s.wrapping_add(o) as u32;
                let a = self.ptr16(p);
                self.bus.idle();
                (self.db_addr(a).wrapping_add(self.cpu.y as u32) & 0xFF_FFFF, false)
            }
        }
    }

    // --- Opérations de l'accumulateur ---
    fn set_c(&mut self, c: bool) {
        self.cpu.set_c(c);
    }
    fn cmp(&mut self, reg: u16, v: u16, eight: bool) {
        let (r, mask) = if eight { ((reg & 0xFF).wrapping_sub(v & 0xFF), 0xFF) } else { (reg.wrapping_sub(v), 0xFFFF) };
        self.set_c((reg & mask) >= (v & mask));
        self.cpu.set_nz(r & mask, eight);
    }
    fn alu(&mut self, kind: u8, v: u16) {
        let m8 = self.cpu.m8();
        match kind {
            0 => {
                // ORA
                self.cpu.a |= if m8 { v & 0xFF } else { v };
                let a = self.cpu.a;
                self.cpu.set_nz(a, m8);
            }
            1 => {
                // AND
                self.cpu.a &= if m8 { v | 0xFF00 } else { v };
                let a = self.cpu.a;
                self.cpu.set_nz(a, m8);
            }
            2 => {
                // EOR
                self.cpu.a ^= if m8 { v & 0xFF } else { v };
                let a = self.cpu.a;
                self.cpu.set_nz(a, m8);
            }
            3 => self.cpu.adc(v),
            6 => {
                let a = self.cpu.a;
                self.cmp(a, v, m8)
            }
            _ => self.cpu.sbc(v),
        }
    }

    /// Opérations de lecture-modification-écriture : ASL, ROL, LSR, ROR, INC, DEC, TSB, TRB.
    fn rmw_op(&mut self, kind: u8, v: u16, eight: bool) -> u16 {
        let top = if eight { 0x80 } else { 0x8000 };
        let mask = if eight { 0xFF } else { 0xFFFF };
        let c = (self.cpu.p & C) as u16;
        let r = match kind {
            0 => {
                self.set_c(v & top != 0);
                (v << 1) & mask
            }
            1 => {
                self.set_c(v & top != 0);
                ((v << 1) | c) & mask
            }
            2 => {
                self.set_c(v & 1 != 0);
                v >> 1
            }
            3 => {
                self.set_c(v & 1 != 0);
                (v >> 1) | if c != 0 { top } else { 0 }
            }
            4 => v.wrapping_add(1) & mask,
            5 => v.wrapping_sub(1) & mask,
            6 => {
                // TSB
                let a = self.cpu.a & mask;
                self.cpu.p = (self.cpu.p & !Z) | if v & a == 0 { Z } else { 0 };
                return v | a;
            }
            _ => {
                // TRB
                let a = self.cpu.a & mask;
                self.cpu.p = (self.cpu.p & !Z) | if v & a == 0 { Z } else { 0 };
                return v & !a;
            }
        };
        self.cpu.set_nz(r, eight);
        r
    }
    fn rmw_mem(&mut self, kind: u8, mode: Mode) {
        let (a, b0) = self.addr(mode);
        let m8 = self.cpu.m8();
        let v = self.read_w(a, m8, b0);
        self.bus.idle();
        let r = self.rmw_op(kind, v, m8);
        // Écriture de 16 bits : octet haut d'abord.
        if m8 {
            self.wr(a, r as u8);
        } else {
            let a2 = if b0 { (a as u16).wrapping_add(1) as u32 } else { a.wrapping_add(1) };
            self.wr(a2, (r >> 8) as u8);
            self.wr(a, r as u8);
        }
    }
    fn rmw_acc(&mut self, kind: u8) {
        self.bus.idle();
        let m8 = self.cpu.m8();
        let v = if m8 { self.cpu.a & 0xFF } else { self.cpu.a };
        let r = self.rmw_op(kind, v, m8);
        self.cpu.a = if m8 { (self.cpu.a & 0xFF00) | r } else { r };
    }

    fn branch(&mut self, take: bool) {
        let o = self.fetch8() as i8 as u16;
        if take {
            self.bus.idle();
            let n = self.cpu.pc.wrapping_add(o);
            if self.cpu.e != 0 && (n & 0xFF00) != (self.cpu.pc & 0xFF00) {
                self.bus.idle();
            }
            self.cpu.pc = n;
        }
    }

    /// Interruption matérielle ou logicielle : vecteur en banque 0.
    pub fn interrupt(&mut self, native_vector: u16, emu_vector: u16, software: bool) {
        if self.cpu.e == 0 {
            self.push8(self.cpu.pb);
        }
        self.push16(self.cpu.pc);
        let p = if self.cpu.e != 0 && !software { self.cpu.p & !0x10 } else { self.cpu.p };
        self.push8(p);
        self.cpu.p = (self.cpu.p | I) & !D;
        self.cpu.pb = 0;
        let v = if self.cpu.e != 0 { emu_vector } else { native_vector };
        self.cpu.pc = self.read_w(v as u32, false, false);
    }

    /// Une instruction.
    pub fn step(&mut self) {
        let op = self.fetch8();
        let m8 = self.cpu.m8();
        let x8 = self.cpu.x8();
        // Groupes ALU (ORA, AND, EOR, ADC, STA, LDA, CMP, SBC) : bits 5-7 l'opération, bits 0-4 le mode.
        if op & 0x03 == 0x01 || op & 0x1F == 0x03 || op & 0x1F == 0x07 || op & 0x1F == 0x0F || op & 0x1F == 0x12 || op & 0x1F == 0x13 || op & 0x1F == 0x17 || op & 0x1F == 0x1F {
            let kind = op >> 5;
            let mode = match op & 0x1F {
                0x01 => Mode::DpXInd,
                0x03 => Mode::Sr,
                0x05 => Mode::Dp,
                0x07 => Mode::DpIndLong,
                0x09 => {
                    // Immédiat
                    if kind == 4 {
                        // 0x89 : BIT immédiat
                        let v = if m8 { self.fetch8() as u16 } else { self.fetch16() };
                        let a = if m8 { self.cpu.a & 0xFF } else { self.cpu.a };
                        self.cpu.p = (self.cpu.p & !Z) | if a & v == 0 { Z } else { 0 };
                        return;
                    }
                    let v = if m8 { self.fetch8() as u16 } else { self.fetch16() };
                    if kind == 5 {
                        self.cpu.a = if m8 { (self.cpu.a & 0xFF00) | v } else { v };
                        self.cpu.set_nz(v, m8);
                    } else {
                        self.alu(kind, v);
                    }
                    return;
                }
                0x0D => Mode::Abs,
                0x0F => Mode::Long,
                0x11 => Mode::DpIndY,
                0x12 => Mode::DpInd,
                0x13 => Mode::SrIndY,
                0x15 => Mode::DpX,
                0x17 => Mode::DpIndLongY,
                0x19 => Mode::AbsY,
                0x1D => Mode::AbsX,
                _ => Mode::LongX,
            };
            let (a, b0) = self.addr(mode);
            match kind {
                4 => {
                    let v = self.cpu.a;
                    self.write_w(a, v, m8, b0);
                }
                5 => {
                    let v = self.read_w(a, m8, b0);
                    self.cpu.a = if m8 { (self.cpu.a & 0xFF00) | v } else { v };
                    self.cpu.set_nz(v, m8);
                }
                k => {
                    let v = self.read_w(a, m8, b0);
                    self.alu(k, v);
                }
            }
            return;
        }
        match op {
            // --- Lecture-modification-écriture ---
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E | 0x46 | 0x4E | 0x56 | 0x5E | 0x66 | 0x6E | 0x76 | 0x7E => {
                let kind = op >> 5;
                let mode = match op & 0x1F {
                    0x06 => Mode::Dp,
                    0x0E => Mode::Abs,
                    0x16 => Mode::DpX,
                    _ => Mode::AbsX,
                };
                self.rmw_mem(kind, mode);
            }
            0xE6 | 0xEE | 0xF6 | 0xFE => self.rmw_mem(4, [Mode::Dp, Mode::Abs, Mode::DpX, Mode::AbsX][((op >> 3) & 3) as usize]),
            0xC6 | 0xCE | 0xD6 | 0xDE => self.rmw_mem(5, [Mode::Dp, Mode::Abs, Mode::DpX, Mode::AbsX][((op >> 3) & 3) as usize]),
            0x04 | 0x0C => self.rmw_mem(6, if op == 0x04 { Mode::Dp } else { Mode::Abs }),
            0x14 | 0x1C => self.rmw_mem(7, if op == 0x14 { Mode::Dp } else { Mode::Abs }),
            0x0A => self.rmw_acc(0),
            0x2A => self.rmw_acc(1),
            0x4A => self.rmw_acc(2),
            0x6A => self.rmw_acc(3),
            0x1A => self.rmw_acc(4),
            0x3A => self.rmw_acc(5),
            // --- BIT ---
            0x24 | 0x2C | 0x34 | 0x3C => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpX, Mode::AbsX][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.read_w(a, m8, b0);
                let acc = if m8 { self.cpu.a & 0xFF } else { self.cpu.a };
                let top = if m8 { v as u8 } else { (v >> 8) as u8 };
                self.cpu.p = (self.cpu.p & !(N | V | Z)) | (top & (N | V)) | if acc & v == 0 { Z } else { 0 };
            }
            // --- Chargements et rangements des index, STZ ---
            0xA2 | 0xA0 => {
                let v = if x8 { self.fetch8() as u16 } else { self.fetch16() };
                if op == 0xA2 {
                    self.cpu.x = v;
                } else {
                    self.cpu.y = v;
                }
                self.cpu.set_nz(v, x8);
            }
            0xA6 | 0xAE | 0xB6 | 0xBE => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpY, Mode::AbsY][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.read_w(a, x8, b0);
                self.cpu.x = v;
                self.cpu.set_nz(v, x8);
            }
            0xA4 | 0xAC | 0xB4 | 0xBC => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpX, Mode::AbsX][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.read_w(a, x8, b0);
                self.cpu.y = v;
                self.cpu.set_nz(v, x8);
            }
            0x86 | 0x8E | 0x96 => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpY][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.cpu.x;
                self.write_w(a, v, x8, b0);
            }
            0x84 | 0x8C | 0x94 => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpX][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.cpu.y;
                self.write_w(a, v, x8, b0);
            }
            0x64 | 0x74 | 0x9C | 0x9E => {
                let mode = match op {
                    0x64 => Mode::Dp,
                    0x74 => Mode::DpX,
                    0x9C => Mode::Abs,
                    _ => Mode::AbsX,
                };
                let (a, b0) = self.addr(mode);
                self.write_w(a, 0, m8, b0);
            }
            // --- Comparaisons des index ---
            0xE0 | 0xC0 => {
                let v = if x8 { self.fetch8() as u16 } else { self.fetch16() };
                let r = if op == 0xE0 { self.cpu.x } else { self.cpu.y };
                self.cmp(r, v, x8);
            }
            0xE4 | 0xEC | 0xC4 | 0xCC => {
                let (a, b0) = self.addr(if op & 0x08 == 0 { Mode::Dp } else { Mode::Abs });
                let v = self.read_w(a, x8, b0);
                let r = if op & 0x20 != 0 { self.cpu.x } else { self.cpu.y };
                self.cmp(r, v, x8);
            }
            // --- Index ---
            0xE8 | 0xC8 | 0xCA | 0x88 => {
                self.bus.idle();
                let mask = if x8 { 0xFF } else { 0xFFFF };
                let r = match op {
                    0xE8 => {
                        self.cpu.x = self.cpu.x.wrapping_add(1) & mask;
                        self.cpu.x
                    }
                    0xC8 => {
                        self.cpu.y = self.cpu.y.wrapping_add(1) & mask;
                        self.cpu.y
                    }
                    0xCA => {
                        self.cpu.x = self.cpu.x.wrapping_sub(1) & mask;
                        self.cpu.x
                    }
                    _ => {
                        self.cpu.y = self.cpu.y.wrapping_sub(1) & mask;
                        self.cpu.y
                    }
                };
                self.cpu.set_nz(r, x8);
            }
            // --- Transferts ---
            0xAA | 0xA8 => {
                self.bus.idle();
                let v = if x8 { self.cpu.a & 0xFF } else { self.cpu.a };
                if op == 0xAA {
                    self.cpu.x = v;
                } else {
                    self.cpu.y = v;
                }
                self.cpu.set_nz(v, x8);
            }
            0x8A | 0x98 => {
                self.bus.idle();
                let v = if op == 0x8A { self.cpu.x } else { self.cpu.y };
                self.cpu.a = if m8 { (self.cpu.a & 0xFF00) | (v & 0xFF) } else { v };
                let a = self.cpu.a;
                self.cpu.set_nz(a, m8);
            }
            0x9B => {
                self.bus.idle();
                self.cpu.y = self.cpu.x;
                let y = self.cpu.y;
                self.cpu.set_nz(y, x8);
            }
            0xBB => {
                self.bus.idle();
                self.cpu.x = self.cpu.y;
                let x = self.cpu.x;
                self.cpu.set_nz(x, x8);
            }
            0xBA => {
                self.bus.idle();
                self.cpu.x = if x8 { self.cpu.s & 0xFF } else { self.cpu.s };
                let x = self.cpu.x;
                self.cpu.set_nz(x, x8);
            }
            0x9A => {
                self.bus.idle();
                self.cpu.s = if self.cpu.e != 0 { 0x0100 | (self.cpu.x & 0xFF) } else { self.cpu.x };
            }
            0x5B => {
                self.bus.idle();
                self.cpu.d = self.cpu.a;
                let d = self.cpu.d;
                self.cpu.set_nz16(d);
            }
            0x7B => {
                self.bus.idle();
                self.cpu.a = self.cpu.d;
                let a = self.cpu.a;
                self.cpu.set_nz16(a);
            }
            0x1B => {
                self.bus.idle();
                self.cpu.s = if self.cpu.e != 0 { 0x0100 | (self.cpu.a & 0xFF) } else { self.cpu.a };
            }
            0x3B => {
                self.bus.idle();
                self.cpu.a = self.cpu.s;
                let a = self.cpu.a;
                self.cpu.set_nz16(a);
            }
            0xEB => {
                self.bus.idle();
                self.bus.idle();
                self.cpu.a = self.cpu.a.rotate_left(8);
                let a = self.cpu.a as u8;
                self.cpu.set_nz8(a);
            }
            // --- Pile ---
            0x48 => {
                self.bus.idle();
                let a = self.cpu.a;
                if m8 {
                    self.push8(a as u8)
                } else {
                    self.push16(a)
                }
            }
            0x68 => {
                self.bus.idle();
                self.bus.idle();
                let v = if m8 { self.pull8() as u16 } else { self.pull16() };
                self.cpu.a = if m8 { (self.cpu.a & 0xFF00) | v } else { v };
                self.cpu.set_nz(v, m8);
            }
            0xDA | 0x5A => {
                self.bus.idle();
                let v = if op == 0xDA { self.cpu.x } else { self.cpu.y };
                if x8 {
                    self.push8(v as u8)
                } else {
                    self.push16(v)
                }
            }
            0xFA | 0x7A => {
                self.bus.idle();
                self.bus.idle();
                let v = if x8 { self.pull8() as u16 } else { self.pull16() };
                if op == 0xFA {
                    self.cpu.x = v;
                } else {
                    self.cpu.y = v;
                }
                self.cpu.set_nz(v, x8);
            }
            0x08 => {
                self.bus.idle();
                let p = self.cpu.p;
                self.push8(p);
            }
            0x28 => {
                self.bus.idle();
                self.bus.idle();
                let p = self.pull8();
                self.cpu.set_p(p);
            }
            0x8B => {
                self.bus.idle();
                let v = self.cpu.db;
                self.push8(v);
            }
            0xAB => {
                self.bus.idle();
                self.bus.idle();
                let v = self.pull8();
                self.cpu.db = v;
                self.cpu.set_nz8(v);
            }
            0x0B => {
                self.bus.idle();
                let v = self.cpu.d;
                self.push16(v);
            }
            0x2B => {
                self.bus.idle();
                self.bus.idle();
                let v = self.pull16();
                self.cpu.d = v;
                self.cpu.set_nz16(v);
            }
            0x4B => {
                self.bus.idle();
                let v = self.cpu.pb;
                self.push8(v);
            }
            0xF4 => {
                let v = self.fetch16();
                self.push16(v);
            }
            0xD4 => {
                let o = self.fetch8() as u16;
                let p = self.dp(o);
                let v = self.ptr16(p);
                self.push16(v);
            }
            0x62 => {
                let o = self.fetch16();
                self.bus.idle();
                let v = self.cpu.pc.wrapping_add(o);
                self.push16(v);
            }
            // --- Drapeaux ---
            0x18 | 0x38 | 0x58 | 0x78 | 0xB8 | 0xD8 | 0xF8 => {
                self.bus.idle();
                match op {
                    0x18 => self.cpu.p &= !C,
                    0x38 => self.cpu.p |= C,
                    0x58 => self.cpu.p &= !I,
                    0x78 => self.cpu.p |= I,
                    0xB8 => self.cpu.p &= !V,
                    0xD8 => self.cpu.p &= !D,
                    _ => self.cpu.p |= D,
                }
            }
            0xC2 => {
                let v = self.fetch8();
                self.bus.idle();
                let p = self.cpu.p & !v;
                self.cpu.set_p(p);
            }
            0xE2 => {
                let v = self.fetch8();
                self.bus.idle();
                let p = self.cpu.p | v;
                self.cpu.set_p(p);
            }
            0xFB => {
                self.bus.idle();
                let c = self.cpu.p & C;
                self.cpu.p = (self.cpu.p & !C) | self.cpu.e;
                self.cpu.e = c;
                if self.cpu.e != 0 {
                    self.cpu.s = 0x0100 | (self.cpu.s & 0xFF);
                    let p = self.cpu.p;
                    self.cpu.set_p(p);
                }
            }
            // --- Branches ---
            0x10 => {
                let t = self.cpu.p & N == 0;
                self.branch(t)
            }
            0x30 => {
                let t = self.cpu.p & N != 0;
                self.branch(t)
            }
            0x50 => {
                let t = self.cpu.p & V == 0;
                self.branch(t)
            }
            0x70 => {
                let t = self.cpu.p & V != 0;
                self.branch(t)
            }
            0x90 => {
                let t = self.cpu.p & C == 0;
                self.branch(t)
            }
            0xB0 => {
                let t = self.cpu.p & C != 0;
                self.branch(t)
            }
            0xD0 => {
                let t = self.cpu.p & Z == 0;
                self.branch(t)
            }
            0xF0 => {
                let t = self.cpu.p & Z != 0;
                self.branch(t)
            }
            0x80 => self.branch(true),
            0x82 => {
                let o = self.fetch16();
                self.bus.idle();
                self.cpu.pc = self.cpu.pc.wrapping_add(o);
            }
            // --- Sauts ---
            0x4C => self.cpu.pc = self.fetch16(),
            0x5C => {
                let a = self.fetch24();
                self.cpu.pc = a as u16;
                self.cpu.pb = (a >> 16) as u8;
            }
            0x6C => {
                let a = self.fetch16() as u32;
                self.cpu.pc = self.read_w(a, false, true);
            }
            0x7C => {
                let a = self.fetch16();
                self.bus.idle();
                let p = ((self.cpu.pb as u32) << 16) | a.wrapping_add(self.cpu.x) as u32;
                self.cpu.pc = self.read_w(p, false, false);
            }
            0xDC => {
                let a = self.fetch16() as u32;
                let t = self.ptr24(a);
                self.cpu.pc = t as u16;
                self.cpu.pb = (t >> 16) as u8;
            }
            0x20 => {
                let a = self.fetch16();
                self.bus.idle();
                let r = self.cpu.pc.wrapping_sub(1);
                self.push16(r);
                self.cpu.pc = a;
            }
            0x22 => {
                let lo = self.fetch16();
                let pb = self.cpu.pb;
                self.push8(pb);
                self.bus.idle();
                let bank = self.fetch8();
                let r = self.cpu.pc.wrapping_sub(1);
                self.push16(r);
                self.cpu.pc = lo;
                self.cpu.pb = bank;
            }
            0xFC => {
                let a = self.fetch16();
                let r = self.cpu.pc.wrapping_sub(1);
                self.push16(r);
                self.bus.idle();
                let p = ((self.cpu.pb as u32) << 16) | a.wrapping_add(self.cpu.x) as u32;
                self.cpu.pc = self.read_w(p, false, false);
            }
            0x60 => {
                self.bus.idle();
                self.bus.idle();
                self.cpu.pc = self.pull16().wrapping_add(1);
                self.bus.idle();
            }
            0x6B => {
                self.bus.idle();
                self.bus.idle();
                self.cpu.pc = self.pull16().wrapping_add(1);
                self.cpu.pb = self.pull8();
            }
            0x40 => {
                self.bus.idle();
                self.bus.idle();
                let p = self.pull8();
                self.cpu.set_p(p);
                self.cpu.pc = self.pull16();
                if self.cpu.e == 0 {
                    self.cpu.pb = self.pull8();
                }
            }
            0x00 => {
                self.fetch8();
                self.interrupt(0xFFE6, 0xFFFE, true);
            }
            0x02 => {
                self.fetch8();
                self.interrupt(0xFFE4, 0xFFF4, true);
            }
            // --- Copies de blocs ---
            0x54 | 0x44 => {
                let dst = self.fetch8();
                let src = self.fetch8();
                self.cpu.db = dst;
                let v = self.rd(((src as u32) << 16) | self.cpu.x as u32);
                self.wr(((dst as u32) << 16) | self.cpu.y as u32, v);
                self.bus.idle();
                self.bus.idle();
                let mask = if x8 { 0xFF } else { 0xFFFF };
                if op == 0x54 {
                    self.cpu.x = self.cpu.x.wrapping_add(1) & mask;
                    self.cpu.y = self.cpu.y.wrapping_add(1) & mask;
                } else {
                    self.cpu.x = self.cpu.x.wrapping_sub(1) & mask;
                    self.cpu.y = self.cpu.y.wrapping_sub(1) & mask;
                }
                self.cpu.a = self.cpu.a.wrapping_sub(1);
                if self.cpu.a != 0xFFFF {
                    self.cpu.pc = self.cpu.pc.wrapping_sub(3);
                }
            }
            // --- Divers ---
            0xEA => self.bus.idle(),
            0x42 => {
                self.fetch8();
            }
            0xCB => {
                self.bus.idle();
                self.cpu.wai = 1;
            }
            0xDB => self.cpu.stp = 1,
            _ => unreachable!("code {op:02X} non traité"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Dp,
    DpX,
    DpY,
    DpInd,
    DpIndLong,
    DpXInd,
    DpIndY,
    DpIndLongY,
    Abs,
    AbsX,
    AbsY,
    Long,
    LongX,
    Sr,
    SrIndY,
}
