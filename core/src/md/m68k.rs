//! Processeur Motorola 68000 de la Mega Drive : registres, routines partagées avec le recompilateur
//! (décalages, BCD, division, exceptions) et interpréteur de référence, qui ne sert qu'aux essais : le
//! recompilateur (recomp.rs) est comparé à lui bloc par bloc. Durées approchées : 4 cycles par accès mémoire de 16 bits, plus le temps
//! interne des instructions longues (multiplications, divisions, décalages).

pub trait Bus68k {
    fn read8(&mut self, a: u32) -> u8;
    fn read16(&mut self, a: u32) -> u16;
    fn write8(&mut self, a: u32, v: u8);
    fn write16(&mut self, a: u32, v: u16);
}

pub const C: u16 = 0x01;
pub const V: u16 = 0x02;
pub const Z: u16 = 0x04;
pub const N: u16 = 0x08;
pub const X: u16 = 0x10;
pub const S: u16 = 0x2000;

/// État du processeur, lu et écrit par le code recompilé (positions dans `offsets`).
#[repr(C)]
#[derive(Clone, Default)]
pub struct M68k {
    pub d: [u32; 8],
    pub a: [u32; 8],
    /// Pile de l'autre mode (utilisateur si superviseur, et l'inverse).
    pub other_sp: u32,
    pub pc: u32,
    pub sr: u16,
    pub stopped: bool,
    pub cycles: u32,
    /// Fonctions du runtime appelées par le code recompilé.
    pub helpers: [usize; 16],
}

pub mod offsets {
    use super::M68k;
    use std::mem::offset_of;
    pub const D: i32 = offset_of!(M68k, d) as i32;
    pub const A: i32 = offset_of!(M68k, a) as i32;
    pub const OTHER_SP: i32 = offset_of!(M68k, other_sp) as i32;
    pub const PC: i32 = offset_of!(M68k, pc) as i32;
    pub const SR: i32 = offset_of!(M68k, sr) as i32;
    pub const HELPERS: i32 = offset_of!(M68k, helpers) as i32;
}

/// Décalage ou rotation `kind` (0 ASx, 1 LSx, 2 ROXx, 3 ROx) de `count` positions : valeur et SR.
pub fn shift_op(kind: u16, left: bool, size: u32, count: u32, v: u32, sr: u16) -> (u32, u16) {
    let m = mask(size);
    let top = msb(size);
    let mut v = v & m;
    let mut c = false;
    let mut overflow = false;
    let mut x = sr & X != 0;
    for _ in 0..count {
        match (kind, left) {
            (0, true) | (1, true) => {
                c = v & top != 0;
                let nv = (v << 1) & m;
                if kind == 0 && (nv & top != 0) != (v & top != 0) {
                    overflow = true;
                }
                v = nv;
                x = c;
            }
            (0, false) => {
                c = v & 1 != 0;
                v = (v >> 1) | (v & top);
                x = c;
            }
            (1, false) => {
                c = v & 1 != 0;
                v >>= 1;
                x = c;
            }
            (2, true) => {
                c = v & top != 0;
                v = ((v << 1) | x as u32) & m;
                x = c;
            }
            (2, false) => {
                c = v & 1 != 0;
                v = (v >> 1) | if x { top } else { 0 };
                x = c;
            }
            (3, true) => {
                c = v & top != 0;
                v = ((v << 1) | c as u32) & m;
            }
            _ => {
                c = v & 1 != 0;
                v = (v >> 1) | if c { top } else { 0 };
            }
        }
    }
    let keep_x = sr & X;
    let mut sr = (sr & !(N | Z | V | C)) | if v & top != 0 { N } else { 0 } | if v == 0 { Z } else { 0 };
    if count == 0 {
        // Aucun décalage : C vaut X pour ROXL/ROXR, 0 sinon ; X inchangé.
        if kind == 2 && keep_x != 0 {
            sr |= C;
        }
    } else {
        if c {
            sr |= C;
        }
        if kind != 3 {
            sr = (sr & !X) | if x { X } else { 0 };
        }
        if overflow {
            sr |= V;
        }
    }
    (v, sr)
}

/// ABCD (`add`) ou SBCD / NBCD : résultat et SR.
pub fn bcd_op(add: bool, d: u32, s: u32, sr: u16) -> (u32, u16) {
    let x = (sr & X != 0) as i32;
    let (r, c) = if add {
        let mut lo = (d & 0xF) as i32 + (s & 0xF) as i32 + x;
        let mut hi = (d >> 4) as i32 + (s >> 4) as i32;
        if lo > 9 {
            lo -= 10;
            hi += 1;
        }
        let c = hi > 9;
        if c {
            hi -= 10;
        }
        ((((hi << 4) | lo) & 0xFF) as u32, c)
    } else {
        let mut lo = (d & 0xF) as i32 - (s & 0xF) as i32 - x;
        let mut hi = (d >> 4) as i32 - (s >> 4) as i32;
        if lo < 0 {
            lo += 10;
            hi -= 1;
        }
        let c = hi < 0;
        if c {
            hi += 10;
        }
        ((((hi << 4) | lo) & 0xFF) as u32, c)
    };
    let mut sr = sr & !(C | X | N);
    if c {
        sr |= C | X;
    }
    if r != 0 {
        sr &= !Z;
    }
    if r & 0x80 != 0 {
        sr |= N;
    }
    (r, sr)
}

#[derive(Clone, Copy, Debug)]
enum Ea {
    D(usize),
    A(usize),
    Mem(u32),
    Imm(u32),
}

#[inline]
fn mask(size: u32) -> u32 {
    match size {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => 0xFFFF_FFFF,
    }
}
#[inline]
fn msb(size: u32) -> u32 {
    match size {
        1 => 0x80,
        2 => 0x8000,
        _ => 0x8000_0000,
    }
}
#[inline]
fn sext(v: u32, size: u32) -> u32 {
    match size {
        1 => v as u8 as i8 as i32 as u32,
        2 => v as u16 as i16 as i32 as u32,
        _ => v,
    }
}

impl M68k {
    pub fn reset<B: Bus68k>(&mut self, bus: &mut B) {
        self.sr = 0x2700;
        self.a[7] = ((bus.read16(0) as u32) << 16) | bus.read16(2) as u32;
        self.pc = ((bus.read16(4) as u32) << 16) | bus.read16(6) as u32;
        self.stopped = false;
    }

    #[inline]
    fn flag(&self, f: u16) -> bool {
        self.sr & f != 0
    }
    #[inline]
    fn set_flag(&mut self, f: u16, on: bool) {
        if on {
            self.sr |= f;
        } else {
            self.sr &= !f;
        }
    }
    /// SR écrit : changement de pile si le mode superviseur change.
    pub fn set_sr(&mut self, v: u16) {
        let v = v & 0xA71F;
        if (v ^ self.sr) & S != 0 {
            std::mem::swap(&mut self.a[7], &mut self.other_sp);
        }
        self.sr = v;
    }
    fn nz(&mut self, v: u32, size: u32) {
        let v = v & mask(size);
        self.sr = (self.sr & !(N | Z | V | C)) | if v & msb(size) != 0 { N } else { 0 } | if v == 0 { Z } else { 0 };
    }

    fn cond(&self, c: u16) -> bool {
        let (n, z, v, cf) = (self.flag(N), self.flag(Z), self.flag(V), self.flag(C));
        match c {
            0 => true,
            1 => false,
            2 => !cf && !z,
            3 => cf || z,
            4 => !cf,
            5 => cf,
            6 => !z,
            7 => z,
            8 => !v,
            9 => v,
            10 => !n,
            11 => n,
            12 => n == v,
            13 => n != v,
            14 => !z && n == v,
            _ => z || n != v,
        }
    }

    /// Interruption de niveau `level` (1 à 7) si le masque la permet ; vrai si prise.
    pub fn interrupt<B: Bus68k>(&mut self, bus: &mut B, level: u8) -> bool {
        let mask = ((self.sr >> 8) & 7) as u8;
        if level <= mask && level != 7 {
            return false;
        }
        self.stopped = false;
        self.exception(bus, 24 + level as u32);
        self.sr = (self.sr & !0x0700) | ((level as u16) << 8);
        self.cycles += 44;
        true
    }

    pub(crate) fn exception<B: Bus68k>(&mut self, bus: &mut B, vector: u32) {
        let old = self.sr;
        self.set_sr((self.sr | S) & !0x8000);
        self.push32(bus, self.pc);
        self.push16(bus, old);
        self.pc = ((bus.read16(vector * 4) as u32) << 16) | bus.read16(vector * 4 + 2) as u32;
        self.cycles += 34;
    }

    fn push16<B: Bus68k>(&mut self, bus: &mut B, v: u16) {
        self.a[7] = self.a[7].wrapping_sub(2);
        bus.write16(self.a[7], v);
    }
    fn push32<B: Bus68k>(&mut self, bus: &mut B, v: u32) {
        self.a[7] = self.a[7].wrapping_sub(4);
        bus.write16(self.a[7], (v >> 16) as u16);
        bus.write16(self.a[7].wrapping_add(2), v as u16);
    }
    pub(crate) fn pop16<B: Bus68k>(&mut self, bus: &mut B) -> u16 {
        let v = bus.read16(self.a[7]);
        self.a[7] = self.a[7].wrapping_add(2);
        v
    }
    pub(crate) fn pop32<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        let hi = bus.read16(self.a[7]) as u32;
        let lo = bus.read16(self.a[7].wrapping_add(2)) as u32;
        self.a[7] = self.a[7].wrapping_add(4);
        (hi << 16) | lo
    }

    fn fetch16<B: Bus68k>(&mut self, bus: &mut B) -> u16 {
        let v = bus.read16(self.pc);
        self.pc = self.pc.wrapping_add(2);
        self.cycles += 4;
        v
    }
    fn fetch32<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        let hi = self.fetch16(bus) as u32;
        (hi << 16) | self.fetch16(bus) as u32
    }

    /// Mot d'extension des modes indexés : d8(An,Xn) ou d8(PC,Xn).
    fn index<B: Bus68k>(&mut self, bus: &mut B, base: u32) -> u32 {
        let ext = self.fetch16(bus);
        let r = ((ext >> 12) & 7) as usize;
        let mut x = if ext & 0x8000 != 0 { self.a[r] } else { self.d[r] };
        if ext & 0x0800 == 0 {
            x = x as u16 as i16 as i32 as u32;
        }
        self.cycles += 2;
        base.wrapping_add(x).wrapping_add(ext as u8 as i8 as i32 as u32)
    }

    /// Opérande désigné par le mode `mode` et le registre `reg`.
    fn ea<B: Bus68k>(&mut self, bus: &mut B, mode: u16, reg: u16, size: u32) -> Ea {
        let r = reg as usize;
        match mode {
            0 => Ea::D(r),
            1 => Ea::A(r),
            2 => Ea::Mem(self.a[r]),
            3 => {
                let a = self.a[r];
                let step = if size == 1 && r == 7 { 2 } else { size };
                self.a[r] = a.wrapping_add(step);
                Ea::Mem(a)
            }
            4 => {
                let step = if size == 1 && r == 7 { 2 } else { size };
                self.a[r] = self.a[r].wrapping_sub(step);
                self.cycles += 2;
                Ea::Mem(self.a[r])
            }
            5 => {
                let d = self.fetch16(bus) as i16 as i32 as u32;
                Ea::Mem(self.a[r].wrapping_add(d))
            }
            6 => {
                let base = self.a[r];
                Ea::Mem(self.index(bus, base))
            }
            _ => match reg {
                0 => Ea::Mem(self.fetch16(bus) as i16 as i32 as u32),
                1 => Ea::Mem(self.fetch32(bus)),
                2 => {
                    let pc = self.pc;
                    let d = self.fetch16(bus) as i16 as i32 as u32;
                    Ea::Mem(pc.wrapping_add(d))
                }
                3 => {
                    let pc = self.pc;
                    Ea::Mem(self.index(bus, pc))
                }
                _ => {
                    let v = if size == 4 { self.fetch32(bus) } else { self.fetch16(bus) as u32 & mask(size) };
                    Ea::Imm(v)
                }
            },
        }
    }

    fn read<B: Bus68k>(&mut self, bus: &mut B, ea: Ea, size: u32) -> u32 {
        match ea {
            Ea::D(r) => self.d[r] & mask(size),
            Ea::A(r) => self.a[r] & mask(size),
            Ea::Imm(v) => v,
            Ea::Mem(a) => match size {
                1 => {
                    self.cycles += 4;
                    bus.read8(a) as u32
                }
                2 => {
                    self.cycles += 4;
                    bus.read16(a) as u32
                }
                _ => {
                    self.cycles += 8;
                    ((bus.read16(a) as u32) << 16) | bus.read16(a.wrapping_add(2)) as u32
                }
            },
        }
    }

    fn write<B: Bus68k>(&mut self, bus: &mut B, ea: Ea, size: u32, v: u32) {
        match ea {
            Ea::D(r) => self.d[r] = (self.d[r] & !mask(size)) | (v & mask(size)),
            Ea::A(r) => self.a[r] = sext(v, size),
            Ea::Imm(_) => {}
            Ea::Mem(a) => match size {
                1 => {
                    self.cycles += 4;
                    bus.write8(a, v as u8)
                }
                2 => {
                    self.cycles += 4;
                    bus.write16(a, v as u16)
                }
                _ => {
                    self.cycles += 8;
                    bus.write16(a, (v >> 16) as u16);
                    bus.write16(a.wrapping_add(2), v as u16);
                }
            },
        }
    }

    // --- Arithmétique ---

    fn add(&mut self, d: u32, s: u32, size: u32, x: bool, addx: bool) -> u32 {
        let m = mask(size);
        let (d, s) = (d & m, s & m);
        let r64 = d as u64 + s as u64 + x as u64;
        let r = r64 as u32 & m;
        let c = r64 > m as u64;
        let v = (s ^ r) & (d ^ r) & msb(size) != 0;
        let z = if addx { self.flag(Z) && r == 0 } else { r == 0 };
        self.sr = (self.sr & !(X | N | Z | V | C)) | if c { X | C } else { 0 } | if v { V } else { 0 } | if z { Z } else { 0 } | if r & msb(size) != 0 { N } else { 0 };
        r
    }
    fn sub(&mut self, d: u32, s: u32, size: u32, x: bool, subx: bool, cmp: bool) -> u32 {
        let m = mask(size);
        let (d, s) = (d & m, s & m);
        let r = d.wrapping_sub(s).wrapping_sub(x as u32) & m;
        let c = (s as u64 + x as u64) > d as u64;
        let v = (s ^ d) & (r ^ d) & msb(size) != 0;
        let z = if subx { self.flag(Z) && r == 0 } else { r == 0 };
        let keep_x = if cmp { self.sr & X } else if c { X } else { 0 };
        self.sr = (self.sr & !(X | N | Z | V | C)) | keep_x | if c { C } else { 0 } | if v { V } else { 0 } | if z { Z } else { 0 } | if r & msb(size) != 0 { N } else { 0 };
        r
    }

    fn size_bits(bits: u16) -> u32 {
        match bits {
            0 => 1,
            1 => 2,
            _ => 4,
        }
    }

    /// Une instruction (ou un cycle d'attente après STOP). Rend les cycles écoulés.
    pub fn step<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        self.cycles = 0;
        if self.stopped {
            return 4;
        }
        let op = self.fetch16(bus);
        let mode = (op >> 3) & 7;
        let reg = op & 7;
        let rx = ((op >> 9) & 7) as usize;
        match op >> 12 {
            0x0 => self.group0(bus, op, mode, reg, rx),
            0x1..=0x3 => {
                // MOVE / MOVEA
                let size = match op >> 12 {
                    1 => 1,
                    3 => 2,
                    _ => 4,
                };
                let src = self.ea(bus, mode, reg, size);
                let v = self.read(bus, src, size);
                let dmode = (op >> 6) & 7;
                if dmode == 1 {
                    self.a[rx] = sext(v, size);
                } else {
                    let dst = self.ea(bus, dmode, rx as u16, size);
                    self.write(bus, dst, size, v);
                    let c = self.sr & X;
                    self.nz(v, size);
                    self.sr |= c;
                }
            }
            0x4 => self.group4(bus, op, mode, reg, rx),
            0x5 => {
                if (op >> 6) & 3 == 3 {
                    let c = (op >> 8) & 0xF;
                    if mode == 1 {
                        // DBcc
                        let disp = self.fetch16(bus) as i16 as i32 as u32;
                        if !self.cond(c) {
                            let r = reg as usize;
                            let v = (self.d[r] as u16).wrapping_sub(1);
                            self.d[r] = (self.d[r] & 0xFFFF_0000) | v as u32;
                            if v != 0xFFFF {
                                self.pc = self.pc.wrapping_sub(2).wrapping_add(disp);
                                self.cycles += 6;
                            } else {
                                self.cycles += 10;
                            }
                        } else {
                            self.cycles += 8;
                        }
                    } else {
                        // Scc
                        let ea = self.ea(bus, mode, reg, 1);
                        let v = if self.cond(c) { 0xFF } else { 0 };
                        self.write(bus, ea, 1, v);
                    }
                } else {
                    // ADDQ / SUBQ
                    let size = Self::size_bits((op >> 6) & 3);
                    let q = if rx == 0 { 8 } else { rx as u32 };
                    if mode == 1 {
                        let r = reg as usize;
                        self.a[r] = if op & 0x100 == 0 { self.a[r].wrapping_add(q) } else { self.a[r].wrapping_sub(q) };
                        self.cycles += 4;
                    } else {
                        let ea = self.ea(bus, mode, reg, size);
                        let d = self.read(bus, ea, size);
                        let r = if op & 0x100 == 0 { self.add(d, q, size, false, false) } else { self.sub(d, q, size, false, false, false) };
                        self.write(bus, ea, size, r);
                    }
                }
            }
            0x6 => {
                // Bcc, BRA, BSR
                let c = (op >> 8) & 0xF;
                let base = self.pc;
                let disp = if op & 0xFF == 0 { self.fetch16(bus) as i16 as i32 as u32 } else { op as u8 as i8 as i32 as u32 };
                if c == 1 {
                    let pc = self.pc;
                    self.push32(bus, pc);
                    self.pc = base.wrapping_add(disp);
                    self.cycles += 10;
                } else if self.cond(c) {
                    self.pc = base.wrapping_add(disp);
                    self.cycles += 6;
                } else {
                    self.cycles += 4;
                }
            }
            0x7 => {
                let v = op as u8 as i8 as i32 as u32;
                self.d[rx] = v;
                self.nz(v, 4);
            }
            0x8 | 0xC => self.group8c(bus, op, mode, reg, rx),
            0x9 | 0xD => {
                let sub = op >> 12 == 0x9;
                let opmode = (op >> 6) & 7;
                if opmode == 3 || opmode == 7 {
                    // SUBA / ADDA
                    let size = if opmode == 3 { 2 } else { 4 };
                    let ea = self.ea(bus, mode, reg, size);
                    let s = sext(self.read(bus, ea, size), size);
                    self.a[rx] = if sub { self.a[rx].wrapping_sub(s) } else { self.a[rx].wrapping_add(s) };
                    self.cycles += 4;
                } else if opmode >= 4 && (mode == 0 || mode == 1) {
                    // SUBX / ADDX
                    let size = Self::size_bits(opmode - 4);
                    let x = self.flag(X);
                    if mode == 0 {
                        let (d, s) = (self.d[rx], self.d[reg as usize]);
                        let r = if sub { self.sub(d, s, size, x, true, false) } else { self.add(d, s, size, x, true) };
                        self.d[rx] = (self.d[rx] & !mask(size)) | r;
                    } else {
                        let src = self.ea(bus, 4, reg, size);
                        let s = self.read(bus, src, size);
                        let dst = self.ea(bus, 4, rx as u16, size);
                        let d = self.read(bus, dst, size);
                        let r = if sub { self.sub(d, s, size, x, true, false) } else { self.add(d, s, size, x, true) };
                        self.write(bus, dst, size, r);
                    }
                } else {
                    let size = Self::size_bits(opmode & 3);
                    let ea = self.ea(bus, mode, reg, size);
                    if opmode < 4 {
                        // <ea> op Dn → Dn
                        let s = self.read(bus, ea, size);
                        let d = self.d[rx];
                        let r = if sub { self.sub(d, s, size, false, false, false) } else { self.add(d, s, size, false, false) };
                        self.d[rx] = (self.d[rx] & !mask(size)) | r;
                    } else {
                        let d = self.read(bus, ea, size);
                        let s = self.d[rx];
                        let r = if sub { self.sub(d, s, size, false, false, false) } else { self.add(d, s, size, false, false) };
                        self.write(bus, ea, size, r);
                    }
                }
            }
            0xB => {
                let opmode = (op >> 6) & 7;
                if opmode == 3 || opmode == 7 {
                    // CMPA
                    let size = if opmode == 3 { 2 } else { 4 };
                    let ea = self.ea(bus, mode, reg, size);
                    let s = sext(self.read(bus, ea, size), size);
                    let d = self.a[rx];
                    self.sub(d, s, 4, false, false, true);
                } else if opmode >= 4 {
                    let size = Self::size_bits(opmode - 4);
                    if mode == 1 {
                        // CMPM
                        let src = self.ea(bus, 3, reg, size);
                        let s = self.read(bus, src, size);
                        let dst = self.ea(bus, 3, rx as u16, size);
                        let d = self.read(bus, dst, size);
                        self.sub(d, s, size, false, false, true);
                    } else {
                        // EOR Dn, <ea>
                        let ea = self.ea(bus, mode, reg, size);
                        let v = self.read(bus, ea, size) ^ self.d[rx];
                        let x = self.sr & X;
                        self.nz(v, size);
                        self.sr |= x;
                        self.write(bus, ea, size, v);
                    }
                } else {
                    let size = Self::size_bits(opmode);
                    let ea = self.ea(bus, mode, reg, size);
                    let s = self.read(bus, ea, size);
                    let d = self.d[rx];
                    self.sub(d, s, size, false, false, true);
                }
            }
            0xE => self.shifts(bus, op, mode, reg, rx),
            0xA => {
                self.pc = self.pc.wrapping_sub(2);
                self.exception(bus, 10);
            }
            _ => {
                self.pc = self.pc.wrapping_sub(2);
                self.exception(bus, 11);
            }
        }
        self.cycles.max(4)
    }

    /// Groupe 0 : opérations immédiates, bits, MOVEP.
    fn group0<B: Bus68k>(&mut self, bus: &mut B, op: u16, mode: u16, reg: u16, rx: usize) {
        if op & 0x100 != 0 || (op >> 8) & 0xF == 8 {
            if mode == 1 && op & 0x100 != 0 {
                // MOVEP
                let disp = self.fetch16(bus) as i16 as i32 as u32;
                let addr = self.a[reg as usize].wrapping_add(disp);
                let long = op & 0x40 != 0;
                let n = if long { 4 } else { 2 };
                if op & 0x80 == 0 {
                    let mut v = 0u32;
                    for i in 0..n {
                        v = (v << 8) | bus.read8(addr.wrapping_add(i * 2)) as u32;
                    }
                    self.d[rx] = if long { v } else { (self.d[rx] & 0xFFFF_0000) | v };
                } else {
                    let v = self.d[rx];
                    for i in 0..n {
                        bus.write8(addr.wrapping_add(i * 2), (v >> (8 * (n - 1 - i))) as u8);
                    }
                }
                self.cycles += 8 * n;
                return;
            }
            // BTST, BCHG, BCLR, BSET (numéro dans Dn, ou immédiat)
            let bit = if op & 0x100 != 0 { self.d[rx] } else { self.fetch16(bus) as u32 };
            let kind = (op >> 6) & 3;
            if mode == 0 {
                let r = reg as usize;
                let b = bit & 31;
                self.set_flag(Z, self.d[r] & (1 << b) == 0);
                match kind {
                    1 => self.d[r] ^= 1 << b,
                    2 => self.d[r] &= !(1 << b),
                    3 => self.d[r] |= 1 << b,
                    _ => {}
                }
                self.cycles += 2;
            } else {
                let ea = self.ea(bus, mode, reg, 1);
                let b = bit & 7;
                let v = self.read(bus, ea, 1);
                self.set_flag(Z, v & (1 << b) == 0);
                let nv = match kind {
                    1 => v ^ (1 << b),
                    2 => v & !(1 << b),
                    3 => v | (1 << b),
                    _ => return,
                };
                self.write(bus, ea, 1, nv);
            }
            return;
        }
        // ORI, ANDI, SUBI, ADDI, EORI, CMPI (et vers CCR / SR)
        let kind = (op >> 9) & 7;
        let size_bits = (op >> 6) & 3;
        if mode == 7 && reg == 4 {
            let imm = self.fetch16(bus);
            let target = if size_bits == 0 { 0x00FF } else { 0xFFFF };
            let cur = self.sr & target;
            let nv = match kind {
                0 => cur | imm,
                1 => cur & imm,
                5 => cur ^ imm,
                _ => cur,
            } & target;
            let full = (self.sr & !target) | nv;
            self.set_sr(full);
            return;
        }
        let size = Self::size_bits(size_bits);
        let imm = if size == 4 { self.fetch32(bus) } else { self.fetch16(bus) as u32 & mask(size) };
        let ea = self.ea(bus, mode, reg, size);
        let d = self.read(bus, ea, size);
        let x = self.sr & X;
        let r = match kind {
            0 => {
                let r = d | imm;
                self.nz(r, size);
                self.sr |= x;
                r
            }
            1 => {
                let r = d & imm;
                self.nz(r, size);
                self.sr |= x;
                r
            }
            2 => self.sub(d, imm, size, false, false, false),
            3 => self.add(d, imm, size, false, false),
            5 => {
                let r = d ^ imm;
                self.nz(r, size);
                self.sr |= x;
                r
            }
            6 => {
                self.sub(d, imm, size, false, false, true);
                return;
            }
            _ => return,
        };
        self.write(bus, ea, size, r);
    }

    /// Groupe 4 : instructions diverses.
    fn group4<B: Bus68k>(&mut self, bus: &mut B, op: u16, mode: u16, reg: u16, rx: usize) {
        if op & 0x1C0 == 0x1C0 {
            // LEA
            let ea = self.ea(bus, mode, reg, 4);
            if let Ea::Mem(a) = ea {
                self.a[rx] = a;
            }
            return;
        }
        if op & 0x1C0 == 0x180 {
            // CHK.W
            let ea = self.ea(bus, mode, reg, 2);
            let bound = self.read(bus, ea, 2) as i16;
            let v = self.d[rx] as i16;
            if v < 0 || v > bound {
                self.set_flag(N, v < 0);
                self.exception(bus, 6);
            }
            return;
        }
        match op {
            0x4E70 => {
                // RESET
                self.cycles += 128;
                return;
            }
            0x4E71 => return,
            0x4E72 => {
                let v = self.fetch16(bus);
                self.set_sr(v);
                self.stopped = true;
                return;
            }
            0x4E73 => {
                let sr = self.pop16(bus);
                self.pc = self.pop32(bus);
                self.set_sr(sr);
                return;
            }
            0x4E75 => {
                self.pc = self.pop32(bus);
                self.cycles += 8;
                return;
            }
            0x4E76 => {
                if self.flag(V) {
                    self.exception(bus, 7);
                }
                return;
            }
            0x4E77 => {
                let ccr = self.pop16(bus);
                self.sr = (self.sr & 0xFF00) | (ccr & 0x1F);
                self.pc = self.pop32(bus);
                return;
            }
            0x4AFC => {
                self.pc = self.pc.wrapping_sub(2);
                self.exception(bus, 4);
                return;
            }
            _ => {}
        }
        match op & 0xFFF0 {
            0x4E40 => {
                self.exception(bus, 32 + (op & 15) as u32);
                return;
            }
            0x4E50 if op & 8 == 0 => {
                // LINK
                let r = reg as usize;
                let disp = self.fetch16(bus) as i16 as i32 as u32;
                let v = self.a[r];
                self.push32(bus, v);
                self.a[r] = self.a[7];
                self.a[7] = self.a[7].wrapping_add(disp);
                return;
            }
            0x4E50 => {
                // UNLK
                let r = reg as usize;
                self.a[7] = self.a[r];
                self.a[r] = self.pop32(bus);
                return;
            }
            0x4E60 => {
                // MOVE USP
                if op & 8 == 0 {
                    self.other_sp = self.a[reg as usize];
                } else {
                    self.a[reg as usize] = self.other_sp;
                }
                return;
            }
            _ => {}
        }
        match op & 0xFFC0 {
            0x4E80 | 0x4EC0 => {
                // JSR, JMP
                let ea = self.ea(bus, mode, reg, 4);
                if let Ea::Mem(a) = ea {
                    if op & 0x40 == 0 {
                        let pc = self.pc;
                        self.push32(bus, pc);
                    }
                    self.pc = a;
                }
                self.cycles += 4;
                return;
            }
            0x40C0 => {
                // MOVE from SR
                let ea = self.ea(bus, mode, reg, 2);
                let v = self.sr as u32;
                self.write(bus, ea, 2, v);
                return;
            }
            0x44C0 => {
                // MOVE to CCR
                let ea = self.ea(bus, mode, reg, 2);
                let v = self.read(bus, ea, 2) as u16;
                self.sr = (self.sr & 0xFF00) | (v & 0x1F);
                return;
            }
            0x46C0 => {
                // MOVE to SR
                let ea = self.ea(bus, mode, reg, 2);
                let v = self.read(bus, ea, 2) as u16;
                self.set_sr(v);
                return;
            }
            0x4800 => {
                // NBCD
                let ea = self.ea(bus, mode, reg, 1);
                let d = self.read(bus, ea, 1);
                let r = self.bcd_sub(0, d);
                self.write(bus, ea, 1, r);
                return;
            }
            0x4840 => {
                if mode == 0 {
                    // SWAP
                    let r = reg as usize;
                    self.d[r] = self.d[r].rotate_left(16);
                    let v = self.d[r];
                    self.nz(v, 4);
                } else {
                    // PEA
                    let ea = self.ea(bus, mode, reg, 4);
                    if let Ea::Mem(a) = ea {
                        self.push32(bus, a);
                    }
                }
                return;
            }
            0x4AC0 => {
                // TAS
                let ea = self.ea(bus, mode, reg, 1);
                let v = self.read(bus, ea, 1);
                self.nz(v, 1);
                if !matches!(ea, Ea::Mem(_)) || true {
                    self.write(bus, ea, 1, v | 0x80);
                }
                return;
            }
            0x4880 | 0x48C0 if mode == 0 => {
                // EXT.W, EXT.L
                let r = reg as usize;
                if op & 0x40 == 0 {
                    let v = self.d[r] as u8 as i8 as i16 as u16 as u32;
                    self.d[r] = (self.d[r] & 0xFFFF_0000) | v;
                    self.nz(v, 2);
                } else {
                    self.d[r] = self.d[r] as u16 as i16 as i32 as u32;
                    let v = self.d[r];
                    self.nz(v, 4);
                }
                return;
            }
            0x4880 | 0x48C0 | 0x4C80 | 0x4CC0 => {
                self.movem(bus, op, mode, reg);
                return;
            }
            _ => {}
        }
        // NEGX, CLR, NEG, NOT, TST (taille dans les bits 6-7)
        let size = Self::size_bits((op >> 6) & 3);
        let ea = self.ea(bus, mode, reg, size);
        match op & 0xFF00 {
            0x4000 => {
                let d = self.read(bus, ea, size);
                let x = self.flag(X);
                let r = self.sub(0, d, size, x, true, false);
                self.write(bus, ea, size, r);
            }
            0x4200 => {
                self.read(bus, ea, size);
                self.write(bus, ea, size, 0);
                let x = self.sr & X;
                self.nz(0, size);
                self.sr |= x;
            }
            0x4400 => {
                let d = self.read(bus, ea, size);
                let r = self.sub(0, d, size, false, false, false);
                self.write(bus, ea, size, r);
            }
            0x4600 => {
                let d = !self.read(bus, ea, size) & mask(size);
                let x = self.sr & X;
                self.nz(d, size);
                self.sr |= x;
                self.write(bus, ea, size, d);
            }
            0x4A00 => {
                let d = self.read(bus, ea, size);
                let x = self.sr & X;
                self.nz(d, size);
                self.sr |= x;
            }
            _ => {
                self.pc = self.pc.wrapping_sub(2);
                self.exception(bus, 4);
            }
        }
    }

    fn movem<B: Bus68k>(&mut self, bus: &mut B, op: u16, mode: u16, reg: u16) {
        let list = self.fetch16(bus);
        let size = if op & 0x40 != 0 { 4 } else { 2 };
        let to_regs = op & 0x400 != 0;
        let r = reg as usize;
        if !to_regs && mode == 4 {
            // Prédécrémenté : liste inversée (A7 … D0).
            let mut a = self.a[r];
            for i in (0..16).rev() {
                if list & (1 << (15 - i)) != 0 {
                    a = a.wrapping_sub(size);
                    let v = if i < 8 { self.d[i] } else { self.a[i - 8] };
                    if size == 4 {
                        bus.write16(a, (v >> 16) as u16);
                        bus.write16(a.wrapping_add(2), v as u16);
                    } else {
                        bus.write16(a, v as u16);
                    }
                    self.cycles += size * 2;
                }
            }
            self.a[r] = a;
            return;
        }
        let mut a = match mode {
            3 => self.a[r],
            _ => match self.ea(bus, mode, reg, size) {
                Ea::Mem(a) => a,
                _ => return,
            },
        };
        for i in 0..16 {
            if list & (1 << i) == 0 {
                continue;
            }
            if to_regs {
                let v = if size == 4 { ((bus.read16(a) as u32) << 16) | bus.read16(a.wrapping_add(2)) as u32 } else { bus.read16(a) as i16 as i32 as u32 };
                if i < 8 {
                    self.d[i] = v;
                } else {
                    self.a[i - 8] = v;
                }
            } else {
                let v = if i < 8 { self.d[i] } else { self.a[i - 8] };
                if size == 4 {
                    bus.write16(a, (v >> 16) as u16);
                    bus.write16(a.wrapping_add(2), v as u16);
                } else {
                    bus.write16(a, v as u16);
                }
            }
            a = a.wrapping_add(size);
            self.cycles += size * 2;
        }
        if mode == 3 {
            self.a[r] = a;
        }
    }

    fn bcd_add(&mut self, d: u32, s: u32) -> u32 {
        let (r, sr) = bcd_op(true, d, s, self.sr);
        self.sr = sr;
        r
    }
    fn bcd_sub(&mut self, d: u32, s: u32) -> u32 {
        let (r, sr) = bcd_op(false, d, s, self.sr);
        self.sr = sr;
        r
    }

    /// DIVU / DIVS de Dn par `s` (16 bits) ; vrai si une exception (division par zéro) a été prise.
    pub(crate) fn divide<B: Bus68k>(&mut self, bus: &mut B, rx: usize, signed: bool, s: u32) -> bool {
        self.cycles += 136;
        if s == 0 {
            self.exception(bus, 5);
            return true;
        }
        let d = self.d[rx];
        if signed {
            let (q, rem) = ((d as i32).wrapping_div(s as i16 as i32), (d as i32).wrapping_rem(s as i16 as i32));
            if !(-32768..=32767).contains(&q) {
                self.sr = (self.sr & !(C | N | Z)) | V | N;
                return false;
            }
            self.d[rx] = ((rem as u32 & 0xFFFF) << 16) | (q as u32 & 0xFFFF);
            self.nz(q as u32, 2);
        } else {
            let (q, rem) = (d / s, d % s);
            if q > 0xFFFF {
                self.sr = (self.sr & !(C | N | Z)) | V | N;
                return false;
            }
            self.d[rx] = (rem << 16) | q;
            self.nz(q, 2);
        }
        false
    }

    /// Groupes 8 (OR, DIVU, DIVS, SBCD) et C (AND, MULU, MULS, ABCD, EXG).
    fn group8c<B: Bus68k>(&mut self, bus: &mut B, op: u16, mode: u16, reg: u16, rx: usize) {
        let is_and = op >> 12 == 0xC;
        let opmode = (op >> 6) & 7;
        if opmode == 3 || opmode == 7 {
            let ea = self.ea(bus, mode, reg, 2);
            let s = self.read(bus, ea, 2);
            let signed = opmode == 7;
            if is_and {
                let r = if signed { ((self.d[rx] as i16 as i32) * (s as i16 as i32)) as u32 } else { (self.d[rx] & 0xFFFF) * s };
                self.d[rx] = r;
                self.nz(r, 4);
                self.cycles += 66;
            } else {
                self.divide(bus, rx, signed, s);
            }
            return;
        }
        if opmode == 4 && (mode == 0 || mode == 1) {
            // ABCD / SBCD
            if mode == 0 {
                let (d, s) = (self.d[rx] & 0xFF, self.d[reg as usize] & 0xFF);
                let r = if is_and { self.bcd_add(d, s) } else { self.bcd_sub(d, s) };
                self.d[rx] = (self.d[rx] & !0xFF) | r;
            } else {
                let src = self.ea(bus, 4, reg, 1);
                let s = self.read(bus, src, 1);
                let dst = self.ea(bus, 4, rx as u16, 1);
                let d = self.read(bus, dst, 1);
                let r = if is_and { self.bcd_add(d, s) } else { self.bcd_sub(d, s) };
                self.write(bus, dst, 1, r);
            }
            return;
        }
        if is_and && (opmode == 5 || opmode == 6) && (mode == 0 || mode == 1) {
            // EXG
            let ry = reg as usize;
            match (opmode, mode) {
                (5, 0) => self.d.swap(rx, ry),
                (5, 1) => self.a.swap(rx, ry),
                _ => std::mem::swap(&mut self.d[rx], &mut self.a[ry]),
            }
            return;
        }
        let size = Self::size_bits(opmode & 3);
        let ea = self.ea(bus, mode, reg, size);
        let x = self.sr & X;
        if opmode < 4 {
            let s = self.read(bus, ea, size);
            let r = if is_and { self.d[rx] & s } else { self.d[rx] | s } & mask(size);
            self.d[rx] = (self.d[rx] & !mask(size)) | r;
            self.nz(r, size);
        } else {
            let d = self.read(bus, ea, size);
            let r = if is_and { d & self.d[rx] } else { d | self.d[rx] } & mask(size);
            self.nz(r, size);
            self.write(bus, ea, size, r);
        }
        self.sr |= x;
    }

    /// Décalages et rotations (registre ou mémoire).
    fn shifts<B: Bus68k>(&mut self, bus: &mut B, op: u16, mode: u16, reg: u16, rx: usize) {
        let (kind, left, size, count, target) = if (op >> 6) & 3 == 3 {
            // En mémoire, d'une position.
            let ea = self.ea(bus, mode, reg, 2);
            ((op >> 9) & 3, op & 0x100 != 0, 2, 1, Some(ea))
        } else {
            let count = if op & 0x20 != 0 { self.d[rx] & 63 } else if rx == 0 { 8 } else { rx as u32 };
            ((op >> 3) & 3, op & 0x100 != 0, Self::size_bits((op >> 6) & 3), count, None)
        };
        let v = match target {
            Some(ea) => self.read(bus, ea, 2),
            None => self.d[reg as usize] & mask(size),
        };
        let m = mask(size);
        self.cycles += 2 * count + 2;
        let (v, sr) = shift_op(kind, left, size, count, v, self.sr);
        self.sr = sr;
        match target {
            Some(ea) => self.write(bus, ea, 2, v),
            None => {
                let r = reg as usize;
                self.d[r] = (self.d[r] & !m) | v;
            }
        }
    }
}
