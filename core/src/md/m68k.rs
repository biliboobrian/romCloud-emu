//! Processeur Motorola 68000 de la Mega Drive : registres, routines partagées avec le recompilateur
//! (décalages, BCD, division, exceptions) et interpréteur de référence, qui ne sert qu'aux essais : le
//! recompilateur (recomp.rs) est comparé à lui bloc par bloc. Durées approchées : 4 cycles par accès mémoire de 16 bits, plus le temps
//! interne des instructions longues (multiplications, divisions, décalages) ; en mode `exact` (arcade),
//! durées et exceptions du manuel (m68k_info.rs).
use super::m68k_info as info;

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
    /// Bornes d'arcade : durées du manuel, erreurs d'adresse, privilèges, trace, instructions invalides.
    /// (Mega Drive : faux, durées approchées, adresses impaires tolérées.)
    pub exact: bool,
    /// Accès directs du code recompilé : tables de 4096 pages de 4 Ko (adresse de l'hôte, 0 : runtime).
    pub read_map: usize,
    pub write_map: usize,
    fault: Option<Box<Fault>>,
    program: bool,
    /// Double faute : arrêt définitif.
    pub halted: bool,
}

/// Accès à une adresse impaire : registres à ce moment (la suite de l'instruction est sans effet).
#[derive(Clone)]
struct Fault {
    addr: u32,
    read: bool,
    program: bool,
    d: [u32; 8],
    a: [u32; 8],
    other_sp: u32,
    sr: u16,
    pc: u32,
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
    pub const CYCLES: i32 = offset_of!(M68k, cycles) as i32;
    pub const READ_MAP: i32 = offset_of!(M68k, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(M68k, write_map) as i32;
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
    let x = (sr & X != 0) as u32;
    // Chiffres invalides et V compris, comme le circuit.
    let (r, c, v) = if add {
        let t = s + d + x;
        let bc = ((s & d) | (!t & (s | d))) & 0x88;
        let dc = (((t + 0x66) ^ t) & 0x110) >> 1;
        let corr = (bc | dc) - ((bc | dc) >> 2);
        let r = t.wrapping_add(corr);
        (r & 0xFF, (bc | (t & !r)) & 0x80 != 0, !t & r & 0x80 != 0)
    } else {
        let t = d.wrapping_sub(s).wrapping_sub(x);
        let bc = ((!d & s) | (t & (!d | s))) & 0x88;
        let r = t.wrapping_sub(bc - (bc >> 2));
        (r & 0xFF, (bc | (!t & r)) & 0x80 != 0, t & !r & 0x80 != 0)
    };
    let mut sr = sr & !(C | X | N | V);
    if c {
        sr |= C | X;
    }
    if v {
        sr |= V;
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
    /// Long prédécrémenté : le mot faible passe d'abord (mode exact).
    Dec(u32),
    /// Long postincrémenté : registre avancé après l'accès (mode exact).
    Inc(u32, usize),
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

    /// Cycles approchés (sans effet en mode exact : durées de `info::cycles` et `ex`).
    #[inline]
    fn cy(&mut self, n: u32) {
        if !self.exact {
            self.cycles += n;
        }
    }
    /// Cycles variables du mode exact.
    #[inline]
    fn ex(&mut self, n: u32) {
        if self.exact {
            self.cycles = self.cycles.wrapping_add(n);
        }
    }
    /// Mode exact : note un accès impair ; vrai si l'accès ne doit pas avoir lieu.
    fn bad(&mut self, a: u32, odd: bool, read: bool) -> bool {
        if !self.exact {
            return false;
        }
        if self.fault.is_none() && odd && a & 1 != 0 {
            let (d, r, other_sp, sr, pc) = (self.d, self.a, self.other_sp, self.sr, self.pc);
            self.fault = Some(Box::new(Fault { addr: a, read, program: self.program, d, a: r, other_sp, sr, pc }));
        }
        self.fault.is_some()
    }
    fn r8<B: Bus68k>(&mut self, bus: &mut B, a: u32) -> u8 {
        if self.bad(a, false, true) {
            return 0;
        }
        bus.read8(a)
    }
    fn r16<B: Bus68k>(&mut self, bus: &mut B, a: u32) -> u16 {
        if self.bad(a, true, true) {
            return 0;
        }
        bus.read16(a)
    }
    fn w8<B: Bus68k>(&mut self, bus: &mut B, a: u32, v: u8) {
        if !self.bad(a, false, false) {
            bus.write8(a, v)
        }
    }
    fn w16<B: Bus68k>(&mut self, bus: &mut B, a: u32, v: u16) {
        if !self.bad(a, true, false) {
            bus.write16(a, v)
        }
    }
    /// PC écrit par un saut : une cible impaire est une erreur d'adresse (lecture du programme).
    fn jump(&mut self, to: u32) {
        if self.exact && to & 1 != 0 {
            let p = std::mem::replace(&mut self.program, true);
            self.bad(to, true, true);
            self.program = p;
        }
        self.pc = to;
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
        if self.halted {
            return false;
        }
        self.stopped = false;
        self.exception(bus, 24 + level as u32);
        self.sr = (self.sr & !0x0700) | ((level as u16) << 8);
        self.cy(44);
        self.ex(10);
        self.finish_fault(bus, 0);
        true
    }

    /// Erreur d'adresse : exception 3 et sa pile de 14 octets.
    pub(crate) fn address_error<B: Bus68k>(&mut self, bus: &mut B, addr: u32, read: bool, program: bool, ir: u16) {
        let old = self.sr;
        self.set_sr((self.sr | S) & !0x8000);
        if self.a[7] & 1 != 0 {
            // Double faute : le processeur s'arrête.
            self.halted = true;
            self.stopped = true;
            self.cycles += 50;
            return;
        }
        let fc = if program { 2 } else { 1 } + if old & S != 0 { 4 } else { 0 };
        let pc = self.pc;
        self.push32(bus, pc);
        self.push16(bus, old);
        self.push16(bus, ir);
        self.push32(bus, addr);
        self.push16(bus, (ir & 0xFFE0) | (read as u16) << 4 | fc);
        self.pc = ((self.r16(bus, 12) as u32) << 16) | self.r16(bus, 14) as u32;
        self.cycles += 50;
    }

    pub(crate) fn exception<B: Bus68k>(&mut self, bus: &mut B, vector: u32) {
        let old = self.sr;
        self.set_sr((self.sr | S) & !0x8000);
        self.push32(bus, self.pc);
        self.push16(bus, old);
        let pc = ((self.r16(bus, vector * 4) as u32) << 16) | self.r16(bus, vector * 4 + 2) as u32;
        self.jump(pc);
        self.cycles += 34;
    }

    // --- Runtime du code recompilé (mode exact) ---

    /// Exception ; rend ses cycles (une pile ou un vecteur impairs donnent une erreur d'adresse).
    pub fn raise<B: Bus68k>(&mut self, bus: &mut B, vector: u32) -> u32 {
        self.cycles = 0;
        self.program = false;
        self.fault = None;
        self.exception(bus, vector);
        self.finish_fault(bus, 0);
        self.cycles
    }
    fn finish_fault<B: Bus68k>(&mut self, bus: &mut B, ir: u16) -> bool {
        match self.fault.take() {
            Some(f) => {
                (self.d, self.a, self.other_sp, self.sr, self.pc) = (f.d, f.a, f.other_sp, f.sr, f.pc);
                self.cycles = 0;
                self.address_error(bus, f.addr, f.read, f.program, ir);
                true
            }
            None => false,
        }
    }
    pub fn raise_address<B: Bus68k>(&mut self, bus: &mut B, addr: u32, info: u32) -> u32 {
        self.cycles = 0;
        self.fault = None;
        self.address_error(bus, addr, info & 0x1_0000 != 0, info & 0x2_0000 != 0, info as u16);
        self.cycles
    }
    /// RTE ; rend 0, ou les cycles d'une erreur d'adresse.
    pub fn rte<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        self.program = false;
        self.fault = None;
        let sr = self.pop16(bus);
        let pc = self.pop32(bus);
        if self.fault.is_none() {
            self.set_sr(sr);
        }
        self.jump(pc);
        if self.finish_fault(bus, 0x4E73) {
            self.cycles
        } else {
            0
        }
    }
    /// Division ; cycles | exception << 16.
    pub fn divide_rt<B: Bus68k>(&mut self, bus: &mut B, info: u32, s: u32) -> u32 {
        self.cycles = 0;
        self.fault = None;
        let exc = self.divide(bus, (info & 7) as usize, info & 0x100 != 0, s);
        self.finish_fault(bus, 0);
        self.cycles | (exc as u32) << 16
    }

    fn push16<B: Bus68k>(&mut self, bus: &mut B, v: u16) {
        self.a[7] = self.a[7].wrapping_sub(2);
        self.w16(bus, self.a[7], v);
    }
    fn push32<B: Bus68k>(&mut self, bus: &mut B, v: u32) {
        self.a[7] = self.a[7].wrapping_sub(4);
        self.w16(bus, self.a[7], (v >> 16) as u16);
        self.w16(bus, self.a[7].wrapping_add(2), v as u16);
    }
    pub(crate) fn pop16<B: Bus68k>(&mut self, bus: &mut B) -> u16 {
        let v = self.r16(bus, self.a[7]);
        self.a[7] = self.a[7].wrapping_add(2);
        v
    }
    pub(crate) fn pop32<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        let hi = self.r16(bus, self.a[7]) as u32;
        let lo = self.r16(bus, self.a[7].wrapping_add(2)) as u32;
        self.a[7] = self.a[7].wrapping_add(4);
        (hi << 16) | lo
    }

    fn fetch16<B: Bus68k>(&mut self, bus: &mut B) -> u16 {
        let v = self.r16(bus, self.pc);
        self.pc = self.pc.wrapping_add(2);
        self.cy(4);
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
        self.cy(2);
        base.wrapping_add(x).wrapping_add(ext as u8 as i8 as i32 as u32)
    }

    /// Opérande désigné par le mode `mode` et le registre `reg`.
    fn ea<B: Bus68k>(&mut self, bus: &mut B, mode: u16, reg: u16, size: u32) -> Ea {
        let r = reg as usize;
        self.program = mode == 7 && (reg == 2 || reg == 3);
        match mode {
            0 => Ea::D(r),
            1 => Ea::A(r),
            2 => Ea::Mem(self.a[r]),
            3 => {
                let a = self.a[r];
                if self.exact && size == 4 {
                    return Ea::Inc(a, r);
                }
                let step = if size == 1 && r == 7 { 2 } else { size };
                self.a[r] = a.wrapping_add(step);
                Ea::Mem(a)
            }
            4 => {
                let step = if size == 1 && r == 7 { 2 } else { size };
                self.a[r] = self.a[r].wrapping_sub(step);
                self.cy(2);
                if self.exact && size == 4 {
                    return Ea::Dec(self.a[r]);
                }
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

    /// -(An) lu par ADDX et SUBX : en long et en mode exact, mot faible d'abord, registre modifié après.
    fn read_dec<B: Bus68k>(&mut self, bus: &mut B, r: usize, size: u32) -> u32 {
        if size == 4 && self.exact {
            let a = self.a[r].wrapping_sub(4);
            let lo = self.r16(bus, a.wrapping_add(2)) as u32;
            let v = ((self.r16(bus, a) as u32) << 16) | lo;
            self.a[r] = a;
            return v;
        }
        let ea = self.ea(bus, 4, r as u16, size);
        self.read(bus, ea, size)
    }

    /// (An)+ lu par CMPM ; mode exact : sur une adresse impaire, An n'a avancé que de `partial`.
    fn read_inc<B: Bus68k>(&mut self, bus: &mut B, r: usize, size: u32, partial: u32) -> u32 {
        if size > 1 && self.exact {
            let a = self.a[r];
            self.a[r] = a.wrapping_add(partial);
            let hi = self.r16(bus, a) as u32;
            let v = if size == 4 { (hi << 16) | self.r16(bus, a.wrapping_add(2)) as u32 } else { hi };
            self.a[r] = a.wrapping_add(size);
            return v;
        }
        let ea = self.ea(bus, 3, r as u16, size);
        self.read(bus, ea, size)
    }

    fn read<B: Bus68k>(&mut self, bus: &mut B, ea: Ea, size: u32) -> u32 {
        match ea {
            Ea::D(r) => self.d[r] & mask(size),
            Ea::A(r) => self.a[r] & mask(size),
            Ea::Imm(v) => v,
            Ea::Mem(a) | Ea::Dec(a) | Ea::Inc(a, _) => match size {
                1 => {
                    self.cy(4);
                    self.r8(bus, a) as u32
                }
                2 => {
                    self.cy(4);
                    self.r16(bus, a) as u32
                }
                _ => {
                    self.cy(8);
                    let v = ((self.r16(bus, a) as u32) << 16) | self.r16(bus, a.wrapping_add(2)) as u32;
                    if let Ea::Inc(_, r) = ea {
                        self.a[r] = a.wrapping_add(4);
                    }
                    v
                }
            },
        }
    }

    fn write<B: Bus68k>(&mut self, bus: &mut B, ea: Ea, size: u32, v: u32) {
        match ea {
            Ea::D(r) => self.d[r] = (self.d[r] & !mask(size)) | (v & mask(size)),
            Ea::A(r) => self.a[r] = sext(v, size),
            Ea::Imm(_) => {}
            Ea::Mem(a) | Ea::Dec(a) | Ea::Inc(a, _) => match size {
                1 => {
                    self.cy(4);
                    self.w8(bus, a, v as u8)
                }
                2 => {
                    self.cy(4);
                    self.w16(bus, a, v as u16);
                    if let Ea::Inc(_, r) = ea {
                        self.a[r] = a.wrapping_add(2);
                    }
                }
                _ => {
                    self.cy(8);
                    if let Ea::Dec(_) = ea {
                        self.w16(bus, a.wrapping_add(2), v as u16);
                        self.w16(bus, a, (v >> 16) as u16);
                        return;
                    }
                    self.w16(bus, a, (v >> 16) as u16);
                    self.w16(bus, a.wrapping_add(2), v as u16);
                    if let Ea::Inc(_, r) = ea {
                        self.a[r] = a.wrapping_add(4);
                    }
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
        if self.exact {
            let trace = self.sr & 0x8000 != 0;
            let vector = self.step_exact(bus);
            if trace && vector == 0 {
                self.exception(bus, 9);
            }
            return self.cycles;
        }
        self.instr(bus);
        self.cycles.max(4)
    }

    /// Mode exact : une instruction (sans la trace) ; rend le vecteur d'une instruction refusée, ou 3 pour
    /// une erreur d'adresse.
    pub(crate) fn step_exact<B: Bus68k>(&mut self, bus: &mut B) -> u32 {
        self.cycles = 0;
        let start = self.pc;
        self.program = false;
        self.fault = None;
        let op = bus.read16(start);
        let vector = match op >> 12 {
            0xA => 10,
            0xF => 11,
            _ if !info::valid(op) => 4,
            _ if info::privileged(op) && self.sr & S == 0 => 8,
            _ => 0,
        };
        if vector != 0 {
            self.exception(bus, vector);
        } else {
            self.cycles = info::cycles(op);
            self.instr(bus);
        }
        if self.finish_fault(bus, if vector == 0 { op } else { 0 }) {
            return 3;
        }
        vector
    }

    /// Une instruction (mode exact : valide et permise).
    fn instr<B: Bus68k>(&mut self, bus: &mut B) {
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
                    if self.exact && size == 4 && dmode == 4 {
                        // Long prédécrémenté : mot faible d'abord, registre modifié après.
                        self.program = false;
                        let a = self.a[rx].wrapping_sub(4);
                        self.nz(v, size);
                        self.w16(bus, a.wrapping_add(2), v as u16);
                        self.w16(bus, a, (v >> 16) as u16);
                        self.a[rx] = a;
                        return;
                    }
                    self.program = false;
                    let dst = if self.exact && dmode == 3 && size == 2 { Ea::Inc(self.a[rx], rx) } else { self.ea(bus, dmode, rx as u16, size) };
                    // Drapeaux calculés avant l'écriture (visibles si elle échoue).
                    self.nz(v, size);
                    self.write(bus, dst, size, v);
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
                            let to = self.pc.wrapping_sub(2).wrapping_add(disp);
                            if v != 0xFFFF {
                                self.jump(to);
                            }
                            self.d[r] = (self.d[r] & 0xFFFF_0000) | v as u32;
                            if v != 0xFFFF {
                                self.cy(6);
                            } else {
                                self.cy(10);
                                self.ex(4);
                            }
                        } else {
                            self.cy(8);
                            self.ex(2);
                        }
                    } else {
                        // Scc
                        let ea = self.ea(bus, mode, reg, 1);
                        let v = if self.cond(c) { 0xFF } else { 0 };
                        if self.exact && mode != 0 {
                            self.read(bus, ea, 1);
                        } else if v != 0 {
                            self.ex(2);
                        }
                        self.write(bus, ea, 1, v);
                    }
                } else {
                    // ADDQ / SUBQ
                    let size = Self::size_bits((op >> 6) & 3);
                    let q = if rx == 0 { 8 } else { rx as u32 };
                    if mode == 1 {
                        let r = reg as usize;
                        self.a[r] = if op & 0x100 == 0 { self.a[r].wrapping_add(q) } else { self.a[r].wrapping_sub(q) };
                        self.cy(4);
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
                    self.jump(base.wrapping_add(disp));
                    self.cy(10);
                } else if self.cond(c) {
                    self.jump(base.wrapping_add(disp));
                    self.cy(6);
                } else {
                    self.cy(4);
                    self.ex(if op & 0xFF == 0 { 2 } else { u32::MAX - 1 });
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
                    self.cy(4);
                } else if opmode >= 4 && (mode == 0 || mode == 1) {
                    // SUBX / ADDX
                    let size = Self::size_bits(opmode - 4);
                    let x = self.flag(X);
                    if mode == 0 {
                        let (d, s) = (self.d[rx], self.d[reg as usize]);
                        let r = if sub { self.sub(d, s, size, x, true, false) } else { self.add(d, s, size, x, true) };
                        self.d[rx] = (self.d[rx] & !mask(size)) | r;
                    } else {
                        let s = self.read_dec(bus, reg as usize, size);
                        let d = self.read_dec(bus, rx, size);
                        let dst = if size == 4 && self.exact { Ea::Dec(self.a[rx]) } else { Ea::Mem(self.a[rx]) };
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
                        let s = self.read_inc(bus, reg as usize, size, 2);
                        let d = self.read_inc(bus, rx, size, 0);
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
                        v = (v << 8) | self.r8(bus, addr.wrapping_add(i * 2)) as u32;
                    }
                    self.d[rx] = if long { v } else { (self.d[rx] & 0xFFFF_0000) | v };
                } else {
                    let v = self.d[rx];
                    for i in 0..n {
                        self.w8(bus, addr.wrapping_add(i * 2), (v >> (8 * (n - 1 - i))) as u8);
                    }
                }
                self.cy(8 * n);
                return;
            }
            // BTST, BCHG, BCLR, BSET (numéro dans Dn, ou immédiat)
            let bit = if op & 0x100 != 0 { self.d[rx] } else { self.fetch16(bus) as u32 };
            let kind = (op >> 6) & 3;
            if mode == 0 {
                let r = reg as usize;
                let b = bit & 31;
                self.set_flag(Z, self.d[r] & (1 << b) == 0);
                if kind != 0 && b > 15 {
                    self.ex(2);
                }
                match kind {
                    1 => self.d[r] ^= 1 << b,
                    2 => self.d[r] &= !(1 << b),
                    3 => self.d[r] |= 1 << b,
                    _ => {}
                }
                self.cy(2);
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
            if self.exact {
                let x = self.sr & X;
                self.nz(v as u32, 2);
                self.sr = (self.sr & !N) | x;
            }
            if v < 0 || v > bound {
                self.set_flag(N, v < 0);
                self.ex(if v > bound || bound.wrapping_sub(v) < 0 { u32::MAX - 5 } else { u32::MAX - 3 });
                self.exception(bus, 6);
            }
            return;
        }
        match op {
            0x4E70 => {
                // RESET
                self.cy(128);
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
                let pc = self.pop32(bus);
                if self.fault.is_none() {
                    self.set_sr(sr);
                }
                self.jump(pc);
                return;
            }
            0x4E75 => {
                let pc = self.pop32(bus);
                self.jump(pc);
                self.cy(8);
                return;
            }
            0x4E76 => {
                if self.flag(V) {
                    self.cycles = 0;
                    self.exception(bus, 7);
                }
                return;
            }
            0x4E77 => {
                let ccr = self.pop16(bus);
                if self.fault.is_none() {
                    self.sr = (self.sr & 0xFF00) | (ccr & 0x1F);
                }
                let pc = self.pop32(bus);
                self.jump(pc);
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
                if self.exact {
                    self.cycles = 0;
                }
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
                let sp = self.a[r];
                let hi = self.r16(bus, sp) as u32;
                let v = (hi << 16) | self.r16(bus, sp.wrapping_add(2)) as u32;
                self.a[7] = sp.wrapping_add(4);
                self.a[r] = v;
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
                    // Cible impaire : l'erreur d'adresse passe avant l'empilement.
                    let pc = self.pc;
                    self.jump(a);
                    if op & 0x40 == 0 {
                        self.push32(bus, pc);
                    }
                }
                self.cy(4);
                return;
            }
            0x40C0 => {
                // MOVE from SR
                let ea = self.ea(bus, mode, reg, 2);
                if self.exact && mode != 0 {
                    self.read(bus, ea, 2);
                }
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
                    if size == 4 && self.exact {
                        self.w16(bus, a.wrapping_add(2), v as u16);
                        self.w16(bus, a, (v >> 16) as u16);
                    } else if size == 4 {
                        self.w16(bus, a, (v >> 16) as u16);
                        self.w16(bus, a.wrapping_add(2), v as u16);
                    } else {
                        self.w16(bus, a, v as u16);
                    }
                    self.cy(size * 2);
                    self.ex(size * 2);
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
                let v = if size == 4 { ((self.r16(bus, a) as u32) << 16) | self.r16(bus, a.wrapping_add(2)) as u32 } else { self.r16(bus, a) as i16 as i32 as u32 };
                if i < 8 {
                    self.d[i] = v;
                } else {
                    self.a[i - 8] = v;
                }
            } else {
                let v = if i < 8 { self.d[i] } else { self.a[i - 8] };
                if size == 4 {
                    self.w16(bus, a, (v >> 16) as u16);
                    self.w16(bus, a.wrapping_add(2), v as u16);
                } else {
                    self.w16(bus, a, v as u16);
                }
            }
            a = a.wrapping_add(size);
            self.cy(size * 2);
            self.ex(size * 2);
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
        self.cy(136);
        if s == 0 {
            if self.exact {
                let x = self.sr & X;
                self.nz(0, 2);
                self.sr = (self.sr & !Z) | x;
            }
            self.ex(4);
            self.exception(bus, 5);
            return true;
        }
        let d = self.d[rx];
        self.ex(info::div_cycles(d, s, signed));
        if signed {
            let (q, rem) = ((d as i32).wrapping_div(s as i16 as i32), (d as i32).wrapping_rem(s as i16 as i32));
            if !(-32768..=32767).contains(&q) {
                self.sr = (self.sr & !(C | N | Z)) | V | N;
                return false;
            }
            self.d[rx] = ((rem as u32 & 0xFFFF) << 16) | (q as u32 & 0xFFFF);
            let x = self.sr & X;
            self.nz(q as u32, 2);
            self.sr |= x;
        } else {
            let (q, rem) = (d / s, d % s);
            if q > 0xFFFF {
                self.sr = (self.sr & !(C | N | Z)) | V | N;
                return false;
            }
            self.d[rx] = (rem << 16) | q;
            let x = self.sr & X;
            self.nz(q, 2);
            self.sr |= x;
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
                self.cy(66);
                self.ex(info::mul_cycles(s, signed));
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
        self.cy(2 * count + 2);
        if target.is_none() {
            self.ex(2 * count);
        }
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
