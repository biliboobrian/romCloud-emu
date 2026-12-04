//! Son de la Super Nintendo : processeur SPC700 (1,024 MHz, 64 Ko de mémoire, 3 minuteries) qui exécute
//! le programme son du jeu, et DSP (8 voix d'échantillons compressés, voir dsp.rs). Le programme son est
//! recompilé (spc_recomp.rs) ; l'interpréteur ci-dessous ne sert qu'aux essais (comparaison bloc par bloc).
//!
//! Démarrage : la ROM de démarrage du SPC700 n'est pas reprise ; son protocole (poignée de main par les
//! ports, envoi de blocs, saut au programme envoyé) est refait ici, en Rust.
use super::dsp::Dsp;

const NN: u8 = 0x80;
const VV: u8 = 0x40;
const PP: u8 = 0x20;
const BB: u8 = 0x10;
const HH: u8 = 0x08;
const II: u8 = 0x04;
const ZZ: u8 = 0x02;
const CC: u8 = 0x01;

/// DIV YA, X : (A, Y, PSW).
pub fn div_op(a: u8, x: u8, y: u8, psw: u8) -> (u8, u8, u8) {
    let ya = ((y as u16) << 8) | a as u16;
    let xx = x as u16;
    let mut psw = psw;
    psw = if y >= x { psw | VV } else { psw & !VV };
    psw = if (y & 0x0F) >= (x & 0x0F) { psw | HH } else { psw & !HH };
    let (na, ny) = if (y as u16) < (xx << 1) {
        let na = if xx == 0 { 0xFF } else { (ya / xx) as u8 };
        let ny = if xx == 0 { na } else { (ya % xx) as u8 };
        (na, ny)
    } else {
        let na = 255 - (ya - (xx << 9)) / (256 - xx).max(1);
        let ny = xx + (ya - (xx << 9)) % (256 - xx).max(1);
        (na as u8, ny as u8)
    };
    psw = (psw & !(NN | ZZ)) | (na & NN) | if na == 0 { ZZ } else { 0 };
    (na, ny, psw)
}

/// DAA (`das` faux) ou DAS : (A, PSW).
pub fn daa_op(a: u8, psw: u8, das: bool) -> (u8, u8) {
    let mut a = a;
    let mut psw = psw;
    if !das {
        if psw & CC != 0 || a > 0x99 {
            a = a.wrapping_add(0x60);
            psw |= CC;
        }
        if psw & HH != 0 || (a & 0x0F) > 9 {
            a = a.wrapping_add(6);
        }
    } else {
        if psw & CC == 0 || a > 0x99 {
            a = a.wrapping_sub(0x60);
            psw &= !CC;
        }
        if psw & HH == 0 || (a & 0x0F) > 9 {
            a = a.wrapping_sub(6);
        }
    }
    psw = (psw & !(NN | ZZ)) | (a & NN) | if a == 0 { ZZ } else { 0 };
    (a, psw)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Boot {
    /// Programme du jeu en cours.
    Off,
    /// Attente de 0xCC sur le port 0.
    Wait,
    /// Bloc annoncé : attente de 0 sur le port 0 avant le premier octet.
    Zero,
    /// Envoi d'un bloc : prochain index attendu.
    Transfer(u8),
}

#[derive(Clone, Default)]
struct Timer {
    enabled: bool,
    target: u8,
    stage: u8,
    counter: u8,
    divider: u32,
}

/// État du SPC700 en tête (lu et écrit par le code recompilé, positions dans `offsets`).
#[repr(C)]
#[derive(Clone)]
pub struct Apu {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub pc: u16,
    pub psw: u8,
    pub(crate) halted: bool,
    /// Fonctions du runtime appelées par le code recompilé.
    pub helpers: [usize; 8],
    pub ram: Vec<u8>,
    /// Octets de la mémoire qui portent du code traduit ; une écriture dessus l'invalide.
    pub code_map: Vec<u8>,
    pub code_dirty: bool,
    /// Ports écrits par le processeur principal (lus par le SPC700) et l'inverse.
    pub port_in: [u8; 4],
    pub port_out: [u8; 4],
    pub(crate) control: u8,
    dsp_addr: u8,
    pub dsp: Dsp,
    timers: [Timer; 3],
    pub(crate) boot: Boot,
    boot_addr: u16,
    boot_last: u8,
    /// Cycles de l'horloge maîtresse pas encore rattrapés.
    pub pending: u64,
    /// Fréquence de l'horloge maîtresse de la console (celle du son est à part : même hauteur en PAL).
    pub master: u64,
    frac: u64,
    /// Cycles du SPC700 exécutés (mise au point).
    pub total: u64,
    /// Cycles du SPC700 disponibles (négatif : instruction en avance sur le temps).
    pub(crate) budget: i64,
}

pub mod offsets {
    use super::Apu;
    use std::mem::offset_of;
    pub const A: i32 = offset_of!(Apu, a) as i32;
    pub const X: i32 = offset_of!(Apu, x) as i32;
    pub const Y: i32 = offset_of!(Apu, y) as i32;
    pub const SP: i32 = offset_of!(Apu, sp) as i32;
    pub const PC: i32 = offset_of!(Apu, pc) as i32;
    pub const PSW: i32 = offset_of!(Apu, psw) as i32;
    pub const HALTED: i32 = offset_of!(Apu, halted) as i32;
    pub const HELPERS: i32 = offset_of!(Apu, helpers) as i32;
}

pub(crate) const SPC_CYCLES: [u8; 256] = [
    2, 8, 4, 5, 3, 4, 3, 6, 2, 6, 5, 4, 5, 4, 6, 8, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 6, 5, 2, 2, 4, 6, //
    2, 8, 4, 5, 3, 4, 3, 6, 2, 6, 5, 4, 5, 4, 5, 4, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 6, 5, 2, 2, 3, 8, //
    2, 8, 4, 5, 3, 4, 3, 6, 2, 6, 4, 4, 5, 4, 6, 6, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 4, 5, 2, 2, 4, 3, //
    2, 8, 4, 5, 3, 4, 3, 6, 2, 6, 4, 4, 5, 4, 5, 5, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 5, 5, 2, 2, 3, 6, //
    2, 8, 4, 5, 3, 4, 3, 6, 2, 6, 5, 4, 5, 2, 4, 5, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 5, 5, 2, 2, 12, 5, //
    3, 8, 4, 5, 3, 4, 3, 6, 2, 6, 4, 4, 5, 2, 4, 4, //
    2, 8, 4, 5, 4, 5, 5, 6, 5, 5, 5, 5, 2, 2, 3, 4, //
    3, 8, 4, 5, 4, 5, 4, 7, 2, 5, 6, 4, 5, 2, 4, 9, //
    2, 8, 4, 5, 5, 6, 6, 7, 4, 5, 5, 5, 2, 2, 6, 3, //
    2, 8, 4, 5, 3, 4, 3, 6, 2, 4, 5, 3, 4, 3, 4, 3, //
    2, 8, 4, 5, 4, 5, 5, 6, 3, 4, 5, 4, 2, 2, 4, 3, //
];

impl Apu {
    pub fn new() -> Apu {
        Apu {
            helpers: [0; 8],
            ram: vec![0; 0x10000],
            code_map: vec![0; 0x10000],
            code_dirty: false,
            a: 0,
            x: 0,
            y: 0,
            sp: 0xEF,
            pc: 0xFFC0,
            psw: 0x02,
            port_in: [0; 4],
            port_out: [0xAA, 0xBB, 0, 0],
            control: 0x80,
            dsp_addr: 0,
            dsp: Dsp::new(),
            timers: Default::default(),
            boot: Boot::Wait,
            boot_addr: 0,
            boot_last: 0,
            halted: false,
            pending: 0,
            master: 21_477_272,
            frac: 0,
            total: 0,
            budget: 0,
        }
    }

    pub fn cpu_read(&mut self, port: u8) -> u8 {
        self.port_out[port as usize]
    }
    pub fn cpu_write(&mut self, port: u8, v: u8) {
        self.port_in[port as usize] = v;
    }

    /// Temps à rattraper : `pending` cycles de l'horloge maîtresse (21,477 MHz, 21,281 en PAL) → 1,024 MHz, ajoutés à
    /// `budget` (la machine fait ensuite tourner le programme son, voir `Snes::run_apu`).
    pub fn catch_up(&mut self) {
        // 1 024 000 / 21 477 272 ≈ 1 / 20,97.
        let total = self.pending * 1_024_000 + self.frac;
        let cycles = total / self.master;
        self.frac = total % self.master;
        self.pending = 0;
        self.total += cycles;
        self.budget += cycles as i64;
    }

    /// Ce qui n'est pas du programme son : protocole de démarrage, arrêt (SLEEP, STOP), retour à la ROM
    /// de démarrage. Rend les cycles consommés, ou None si une instruction du programme est à exécuter.
    pub(crate) fn system_step(&mut self) -> Option<u32> {
        if self.boot != Boot::Off {
            self.boot_step();
            return Some(self.budget.max(1) as u32);
        }
        if self.halted {
            return Some(self.budget.max(1) as u32);
        }
        if self.pc >= 0xFFC0 && self.control & 0x80 != 0 {
            // Retour à la ROM de démarrage : nouveau protocole d'envoi.
            self.boot = Boot::Wait;
            self.port_out[0] = 0xAA;
            self.port_out[1] = 0xBB;
            return Some(2);
        }
        None
    }

    /// Essais : vrai si l'état n'est plus celui d'un programme en cours (arrêt, retour à la ROM).
    pub(crate) fn system_step_needed(&self) -> bool {
        self.halted || self.boot != Boot::Off || (self.pc >= 0xFFC0 && self.control & 0x80 != 0)
    }

    /// Le temps avance de `c` cycles pour les minuteries et le DSP.
    pub(crate) fn advance(&mut self, c: u32) {
        self.timers_tick(c);
        self.dsp.tick(c, &mut self.ram);
        self.budget -= c as i64;
    }

    /// Interpréteur de référence (essais) : une instruction ; rend ses cycles.
    pub(crate) fn step_reference(&mut self) -> u32 {
        self.step()
    }

    /// Protocole de démarrage (refait) : réagit au port 0 écrit par le processeur principal.
    fn boot_step(&mut self) {
        let p0 = self.port_in[0];
        match self.boot {
            Boot::Off => {}
            Boot::Wait => {
                if p0 == 0xCC {
                    self.boot_command(p0);
                }
            }
            Boot::Zero => {
                if p0 == 0 {
                    self.boot = Boot::Transfer(0);
                    self.boot_step();
                }
            }
            Boot::Transfer(i) => {
                if p0 == i {
                    let addr = self.boot_addr;
                    self.write(addr, self.port_in[1]);
                    self.boot_addr = addr.wrapping_add(1);
                    self.port_out[0] = i;
                    self.boot = Boot::Transfer(i.wrapping_add(1));
                } else if (i.wrapping_sub(p0) as i8) < 0 {
                    // Comme le programme de démarrage : une valeur « plus grande » que l'index attendu annonce un bloc.

                    self.boot_command(p0);
                }
            }
        }
    }

    fn boot_command(&mut self, p0: u8) {
        self.boot_addr = self.port_in[2] as u16 | ((self.port_in[3] as u16) << 8);
        self.port_out[0] = p0;
        self.boot_last = p0;
        if self.port_in[1] == 0 {
            // Saut au programme envoyé.
            self.boot = Boot::Off;
            self.pc = self.boot_addr;
            self.a = 0;
            self.x = 0;
            self.y = 0;
            self.sp = 0xEF;
            self.psw = 0x02;
        } else {
            self.boot = Boot::Zero;
        }
    }

    fn timers_tick(&mut self, cycles: u32) {
        for (i, t) in self.timers.iter_mut().enumerate() {
            if !t.enabled {
                continue;
            }
            let period = if i == 2 { 16 } else { 128 };
            t.divider += cycles;
            while t.divider >= period {
                t.divider -= period;
                t.stage = t.stage.wrapping_add(1);
                if t.stage == t.target {
                    t.stage = 0;
                    t.counter = (t.counter + 1) & 0x0F;
                }
            }
        }
    }

    // --- Mémoire ---

    pub(crate) fn read(&mut self, a: u16) -> u8 {
        match a {
            0x00F0..=0x00FF => match a {
                0xF2 => self.dsp_addr,
                0xF3 => self.dsp.read(self.dsp_addr & 0x7F),
                0xF4..=0xF7 => self.port_in[(a - 0xF4) as usize],
                0xFD..=0xFF => {
                    let t = &mut self.timers[(a - 0xFD) as usize];
                    let v = t.counter;
                    t.counter = 0;
                    v
                }
                _ => self.ram[a as usize],
            },
            _ => self.ram[a as usize],
        }
    }

    pub(crate) fn write(&mut self, a: u16, v: u8) {
        match a {
            0x00F1 => {
                for i in 0..3 {
                    let on = v & (1 << i) != 0;
                    if on && !self.timers[i].enabled {
                        self.timers[i].stage = 0;
                        self.timers[i].counter = 0;
                    }
                    self.timers[i].enabled = on;
                }
                if v & 0x10 != 0 {
                    self.port_in[0] = 0;
                    self.port_in[1] = 0;
                }
                if v & 0x20 != 0 {
                    self.port_in[2] = 0;
                    self.port_in[3] = 0;
                }
                self.control = v;
            }
            0x00F2 => self.dsp_addr = v,
            0x00F3 => {
                if self.dsp_addr < 0x80 {
                    self.dsp.write(self.dsp_addr, v);
                }
            }
            0x00F4..=0x00F7 => self.port_out[(a - 0xF4) as usize] = v,
            0x00FA..=0x00FC => self.timers[(a - 0xFA) as usize].target = v,
            0x00FD..=0x00FF => {}
            _ => {}
        }
        self.ram[a as usize] = v;
        if self.code_map[a as usize] != 0 {
            self.code_dirty = true;
        }
    }

    #[inline]
    fn fetch(&mut self) -> u8 {
        let v = self.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }
    #[inline]
    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch() as u16;
        lo | ((self.fetch() as u16) << 8)
    }
    #[inline]
    fn dp(&self, o: u8) -> u16 {
        if self.psw & PP != 0 {
            0x100 | o as u16
        } else {
            o as u16
        }
    }
    fn read16_dp(&mut self, o: u8) -> u16 {
        let lo = self.read(self.dp(o)) as u16;
        lo | ((self.read(self.dp(o.wrapping_add(1))) as u16) << 8)
    }
    fn push(&mut self, v: u8) {
        let a = 0x100 | self.sp as u16;
        self.write(a, v);
        self.sp = self.sp.wrapping_sub(1);
    }
    fn pop(&mut self) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        self.read(0x100 | self.sp as u16)
    }
    fn nz(&mut self, v: u8) {
        self.psw = (self.psw & !(NN | ZZ)) | (v & NN) | if v == 0 { ZZ } else { 0 };
    }
    fn set(&mut self, flag: u8, on: bool) {
        if on {
            self.psw |= flag;
        } else {
            self.psw &= !flag;
        }
    }

    fn adc(&mut self, a: u8, b: u8) -> u8 {
        let c = (self.psw & CC) as u16;
        let r = a as u16 + b as u16 + c;
        self.set(CC, r > 0xFF);
        self.set(VV, (!(a ^ b) & (a ^ r as u8)) & 0x80 != 0);
        self.set(HH, (a & 0x0F) + (b & 0x0F) + c as u8 > 0x0F);
        let r = r as u8;
        self.nz(r);
        r
    }
    fn sbc(&mut self, a: u8, b: u8) -> u8 {
        self.adc(a, !b)
    }
    fn cmp(&mut self, a: u8, b: u8) {
        let r = a as i16 - b as i16;
        self.set(CC, r >= 0);
        self.nz(r as u8);
    }
    fn alu(&mut self, op: u8, a: u8, b: u8) -> u8 {
        match op {
            0 => {
                let r = a | b;
                self.nz(r);
                r
            }
            1 => {
                let r = a & b;
                self.nz(r);
                r
            }
            2 => {
                let r = a ^ b;
                self.nz(r);
                r
            }
            3 => {
                self.cmp(a, b);
                a
            }
            4 => self.adc(a, b),
            _ => self.sbc(a, b),
        }
    }
    /// ASL, ROL, LSR, ROR, DEC, INC.
    fn shift(&mut self, kind: u8, v: u8) -> u8 {
        let c = self.psw & CC;
        let r = match kind {
            0 => {
                self.set(CC, v & 0x80 != 0);
                v << 1
            }
            1 => {
                self.set(CC, v & 0x80 != 0);
                (v << 1) | c
            }
            2 => {
                self.set(CC, v & 1 != 0);
                v >> 1
            }
            3 => {
                self.set(CC, v & 1 != 0);
                (v >> 1) | (c << 7)
            }
            4 => v.wrapping_sub(1),
            _ => v.wrapping_add(1),
        };
        self.nz(r);
        r
    }
    fn branch(&mut self, take: bool) -> u32 {
        let o = self.fetch() as i8;
        if take {
            self.pc = self.pc.wrapping_add(o as u16);
            2
        } else {
            0
        }
    }
    /// Adresse d'un bit absolu (m.b) : 13 bits d'adresse, 3 bits de numéro.
    fn mem_bit(&mut self) -> (u16, u8) {
        let v = self.fetch16();
        (v & 0x1FFF, (v >> 13) as u8)
    }

    /// Adresse de l'opérande des opérations ALU (colonnes 4 à 7 et rangée impaire).
    fn alu_operand(&mut self, op: u8) -> u8 {
        let row_odd = op & 0x10 != 0;
        match (op & 0x0F, row_odd) {
            (0x4, false) => {
                let o = self.fetch();
                let a = self.dp(o);
                self.read(a)
            }
            (0x5, false) => {
                let a = self.fetch16();
                self.read(a)
            }
            (0x6, false) => {
                let a = self.dp(self.x);
                self.read(a)
            }
            (0x7, false) => {
                let o = self.fetch().wrapping_add(self.x);
                let a = self.read16_dp(o);
                self.read(a)
            }
            (0x8, false) => self.fetch(),
            (0x4, true) => {
                let o = self.fetch().wrapping_add(self.x);
                let a = self.dp(o);
                self.read(a)
            }
            (0x5, true) => {
                let a = self.fetch16().wrapping_add(self.x as u16);
                self.read(a)
            }
            (0x6, true) => {
                let a = self.fetch16().wrapping_add(self.y as u16);
                self.read(a)
            }
            _ => {
                // (0x7, true) : [d]+Y
                let o = self.fetch();
                let a = self.read16_dp(o).wrapping_add(self.y as u16);
                self.read(a)
            }
        }
    }

    /// Une instruction ; rend ses cycles.
    fn step(&mut self) -> u32 {
        let op = self.fetch();
        let mut extra = 0;
        let hi = op >> 4;
        match op {
            // --- ALU : OR, AND, EOR, CMP, ADC, SBC ---
            _ if (op & 0x0F) >= 4 && (op & 0x0F) <= 9 && hi < 0xC && !matches!(op, 0x0A..=0x0F) => {
                let kind = hi >> 1;
                let odd = hi & 1 != 0;
                match (op & 0x0F, odd) {
                    (0x9, false) => {
                        // d, d : source puis destination
                        let s = self.fetch();
                        let d = self.fetch();
                        let sv = self.read(self.dp(s));
                        let da = self.dp(d);
                        let dv = self.read(da);
                        let r = self.alu(kind, dv, sv);
                        if kind != 3 {
                            self.write(da, r);
                        }
                    }
                    (0x8, true) => {
                        // d, #i
                        let i = self.fetch();
                        let d = self.fetch();
                        let da = self.dp(d);
                        let dv = self.read(da);
                        let r = self.alu(kind, dv, i);
                        if kind != 3 {
                            self.write(da, r);
                        }
                    }
                    (0x9, true) => {
                        // (X), (Y)
                        let sv = self.read(self.dp(self.y));
                        let da = self.dp(self.x);
                        let dv = self.read(da);
                        let r = self.alu(kind, dv, sv);
                        if kind != 3 {
                            self.write(da, r);
                        }
                    }
                    _ => {
                        let v = self.alu_operand(op);
                        let a = self.a;
                        self.a = self.alu(kind, a, v);
                    }
                }
            }
            // --- TCALL, SET1/CLR1, BBS/BBC ---
            _ if op & 0x0F == 0x01 => {
                let n = hi as u16;
                let pc = self.pc;
                self.push((pc >> 8) as u8);
                self.push(pc as u8);
                let v = 0xFFDE - n * 2;
                self.pc = self.ram[v as usize] as u16 | ((self.ram[v as usize + 1] as u16) << 8);
            }
            _ if op & 0x0F == 0x02 => {
                let o = self.fetch();
                let a = self.dp(o);
                let bit = op >> 5;
                let v = self.read(a);
                let v = if hi & 1 == 0 { v | (1 << bit) } else { v & !(1 << bit) };
                self.write(a, v);
            }
            _ if op & 0x0F == 0x03 => {
                let o = self.fetch();
                let v = self.read(self.dp(o));
                let bit = op >> 5;
                let set = v & (1 << bit) != 0;
                extra = self.branch(if hi & 1 == 0 { set } else { !set });
            }
            0x00 => {}
            0x0A | 0x2A | 0x4A | 0x6A | 0x8A | 0xAA => {
                let (a, b) = self.mem_bit();
                let bit = (self.read(a) >> b) & 1 != 0;
                let c = self.psw & CC != 0;
                let r = match op {
                    0x0A => c | bit,
                    0x2A => c | !bit,
                    0x4A => c & bit,
                    0x6A => c & !bit,
                    0x8A => c ^ bit,
                    _ => bit,
                };
                self.set(CC, r);
            }
            0xCA => {
                let (a, b) = self.mem_bit();
                let v = self.read(a);
                let v = if self.psw & CC != 0 { v | (1 << b) } else { v & !(1 << b) };
                self.write(a, v);
            }
            0xEA => {
                let (a, b) = self.mem_bit();
                let v = self.read(a) ^ (1 << b);
                self.write(a, v);
            }
            // --- Décalages, INC, DEC ---
            0x0B | 0x2B | 0x4B | 0x6B | 0x8B | 0xAB => {
                let kind = [0, 1, 2, 3, 4, 5][(hi / 2) as usize];
                let o = self.fetch();
                let a = self.dp(o);
                let v = self.read(a);
                let r = self.shift(kind, v);
                self.write(a, r);
            }
            0x0C | 0x2C | 0x4C | 0x6C | 0x8C | 0xAC => {
                let kind = (hi / 2) as u8;
                let a = self.fetch16();
                let v = self.read(a);
                let r = self.shift(kind, v);
                self.write(a, r);
            }
            0x1B | 0x3B | 0x5B | 0x7B | 0x9B | 0xBB => {
                let kind = (hi / 2) as u8;
                let o = self.fetch().wrapping_add(self.x);
                let a = self.dp(o);
                let v = self.read(a);
                let r = self.shift(kind, v);
                self.write(a, r);
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0x9C | 0xBC => {
                let kind = (hi / 2) as u8;
                let a = self.a;
                self.a = self.shift(kind, a);
            }
            0x1D => {
                self.x = self.x.wrapping_sub(1);
                let x = self.x;
                self.nz(x);
            }
            0x3D => {
                self.x = self.x.wrapping_add(1);
                let x = self.x;
                self.nz(x);
            }
            0xDC => {
                self.y = self.y.wrapping_sub(1);
                let y = self.y;
                self.nz(y);
            }
            0xFC => {
                self.y = self.y.wrapping_add(1);
                let y = self.y;
                self.nz(y);
            }
            0x1A | 0x3A => {
                let o = self.fetch();
                let v = self.read16_dp(o);
                let r = if op == 0x1A { v.wrapping_sub(1) } else { v.wrapping_add(1) };
                self.write(self.dp(o), r as u8);
                self.write(self.dp(o.wrapping_add(1)), (r >> 8) as u8);
                self.set(NN, r & 0x8000 != 0);
                self.set(ZZ, r == 0);
            }
            // --- Pile ---
            0x0D => {
                let p = self.psw;
                self.push(p)
            }
            0x2D => {
                let a = self.a;
                self.push(a)
            }
            0x4D => {
                let x = self.x;
                self.push(x)
            }
            0x6D => {
                let y = self.y;
                self.push(y)
            }
            0x8E => self.psw = self.pop(),
            0xAE => self.a = self.pop(),
            0xCE => self.x = self.pop(),
            0xEE => self.y = self.pop(),
            // --- TSET1, TCLR1 ---
            0x0E | 0x4E => {
                let a = self.fetch16();
                let v = self.read(a);
                let acc = self.a;
                self.nz(acc.wrapping_sub(v));
                self.write(a, if op == 0x0E { v | acc } else { v & !acc });
            }
            // --- Sauts, appels ---
            0x0F => {
                let pc = self.pc;
                self.push((pc >> 8) as u8);
                self.push(pc as u8);
                let p = self.psw;
                self.push(p);
                self.psw = (self.psw | BB) & !II;
                self.pc = self.ram[0xFFDE] as u16 | ((self.ram[0xFFDF] as u16) << 8);
            }
            0x10 => extra = self.branch(self.psw & NN == 0),
            0x30 => extra = self.branch(self.psw & NN != 0),
            0x50 => extra = self.branch(self.psw & VV == 0),
            0x70 => extra = self.branch(self.psw & VV != 0),
            0x90 => extra = self.branch(self.psw & CC == 0),
            0xB0 => extra = self.branch(self.psw & CC != 0),
            0xD0 => extra = self.branch(self.psw & ZZ == 0),
            0xF0 => extra = self.branch(self.psw & ZZ != 0),
            0x2F => {
                self.branch(true);
            }
            0x1F => {
                let a = self.fetch16().wrapping_add(self.x as u16);
                self.pc = self.read(a) as u16 | ((self.read(a.wrapping_add(1)) as u16) << 8);
            }
            0x5F => self.pc = self.fetch16(),
            0x3F => {
                let a = self.fetch16();
                let pc = self.pc;
                self.push((pc >> 8) as u8);
                self.push(pc as u8);
                self.pc = a;
            }
            0x4F => {
                let o = self.fetch();
                let pc = self.pc;
                self.push((pc >> 8) as u8);
                self.push(pc as u8);
                self.pc = 0xFF00 | o as u16;
            }
            0x6F => {
                let lo = self.pop() as u16;
                self.pc = lo | ((self.pop() as u16) << 8);
            }
            0x7F => {
                self.psw = self.pop();
                let lo = self.pop() as u16;
                self.pc = lo | ((self.pop() as u16) << 8);
            }
            0x2E | 0xDE => {
                let o = self.fetch();
                let o = if op == 0xDE { o.wrapping_add(self.x) } else { o };
                let v = self.read(self.dp(o));
                let a = self.a;
                extra = self.branch(a != v);
            }
            0x6E => {
                let o = self.fetch();
                let a = self.dp(o);
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v);
                extra = self.branch(v != 0);
            }
            0xFE => {
                self.y = self.y.wrapping_sub(1);
                let y = self.y;
                extra = self.branch(y != 0);
            }
            // --- Comparaisons de X, Y ---
            0x1E | 0x3E | 0xC8 | 0x5E | 0x7E | 0xAD => {
                let v = match op {
                    0x1E | 0x5E => {
                        let a = self.fetch16();
                        self.read(a)
                    }
                    0x3E | 0x7E => {
                        let o = self.fetch();
                        self.read(self.dp(o))
                    }
                    _ => self.fetch(),
                };
                let r = if matches!(op, 0x1E | 0x3E | 0xC8) { self.x } else { self.y };
                self.cmp(r, v);
            }
            // --- Mots de 16 bits ---
            0x5A => {
                let o = self.fetch();
                let v = self.read16_dp(o);
                let ya = ((self.y as u16) << 8) | self.a as u16;
                let r = ya as i32 - v as i32;
                self.set(CC, r >= 0);
                self.set(NN, r as u16 & 0x8000 != 0);
                self.set(ZZ, r as u16 == 0);
            }
            0x7A | 0x9A => {
                let o = self.fetch();
                let v = self.read16_dp(o);
                let ya = ((self.y as u16) << 8) | self.a as u16;
                let (r, c, h, ov) = if op == 0x7A {
                    let r = ya as u32 + v as u32;
                    (r as u16, r > 0xFFFF, (ya & 0x0FFF) + (v & 0x0FFF) > 0x0FFF, !(ya ^ v) & (ya ^ r as u16) & 0x8000 != 0)
                } else {
                    let r = ya as i32 - v as i32;
                    (r as u16, r >= 0, (ya & 0x0FFF) >= (v & 0x0FFF), (ya ^ v) & (ya ^ r as u16) & 0x8000 != 0)
                };
                self.set(CC, c);
                self.set(HH, h);
                self.set(VV, ov);
                self.set(NN, r & 0x8000 != 0);
                self.set(ZZ, r == 0);
                self.a = r as u8;
                self.y = (r >> 8) as u8;
            }
            0xBA => {
                let o = self.fetch();
                let v = self.read16_dp(o);
                self.a = v as u8;
                self.y = (v >> 8) as u8;
                self.set(NN, v & 0x8000 != 0);
                self.set(ZZ, v == 0);
            }
            0xDA => {
                let o = self.fetch();
                let (a, y) = (self.a, self.y);
                self.write(self.dp(o), a);
                self.write(self.dp(o.wrapping_add(1)), y);
            }
            0xCF => {
                let r = self.y as u16 * self.a as u16;
                self.a = r as u8;
                self.y = (r >> 8) as u8;
                let y = self.y;
                self.nz(y);
            }
            0x9E => {
                (self.a, self.y, self.psw) = div_op(self.a, self.x, self.y, self.psw);
            }
            0xDF | 0xBE => {
                // DAA, DAS
                (self.a, self.psw) = daa_op(self.a, self.psw, op == 0xBE);
            }
            0x9F => {
                self.a = self.a.rotate_left(4);
                let a = self.a;
                self.nz(a);
            }
            // --- Drapeaux ---
            0x20 => self.psw &= !PP,
            0x40 => self.psw |= PP,
            0x60 => self.psw &= !CC,
            0x80 => self.psw |= CC,
            0xA0 => self.psw |= II,
            0xC0 => self.psw &= !II,
            0xE0 => self.psw &= !(VV | HH),
            0xED => self.psw ^= CC,
            // --- Transferts et MOV ---
            0x5D => {
                self.x = self.a;
                let v = self.x;
                self.nz(v);
            }
            0x7D => {
                self.a = self.x;
                let v = self.a;
                self.nz(v);
            }
            0xDD => {
                self.a = self.y;
                let v = self.a;
                self.nz(v);
            }
            0xFD => {
                self.y = self.a;
                let v = self.y;
                self.nz(v);
            }
            0x9D => {
                self.x = self.sp;
                let v = self.x;
                self.nz(v);
            }
            0xBD => self.sp = self.x,
            0x8D | 0xCD | 0xE8 => {
                let v = self.fetch();
                match op {
                    0x8D => self.y = v,
                    0xCD => self.x = v,
                    _ => self.a = v,
                }
                self.nz(v);
            }
            0x8F => {
                let v = self.fetch();
                let o = self.fetch();
                self.write(self.dp(o), v);
            }
            0xFA => {
                let s = self.fetch();
                let d = self.fetch();
                let v = self.read(self.dp(s));
                self.write(self.dp(d), v);
            }
            0xAF => {
                let a = self.dp(self.x);
                let v = self.a;
                self.write(a, v);
                self.x = self.x.wrapping_add(1);
            }
            0xBF => {
                let a = self.dp(self.x);
                self.a = self.read(a);
                self.x = self.x.wrapping_add(1);
                let v = self.a;
                self.nz(v);
            }
            // MOV de A vers la mémoire
            0xC4 | 0xC5 | 0xC6 | 0xC7 | 0xD4 | 0xD5 | 0xD6 | 0xD7 => {
                let a = match op {
                    0xC4 => {
                        let o = self.fetch();
                        self.dp(o)
                    }
                    0xC5 => self.fetch16(),
                    0xC6 => self.dp(self.x),
                    0xC7 => {
                        let o = self.fetch().wrapping_add(self.x);
                        self.read16_dp(o)
                    }
                    0xD4 => {
                        let o = self.fetch().wrapping_add(self.x);
                        self.dp(o)
                    }
                    0xD5 => self.fetch16().wrapping_add(self.x as u16),
                    0xD6 => self.fetch16().wrapping_add(self.y as u16),
                    _ => {
                        let o = self.fetch();
                        self.read16_dp(o).wrapping_add(self.y as u16)
                    }
                };
                let v = self.a;
                self.write(a, v);
            }
            // MOV de X, Y vers la mémoire
            0xC9 | 0xD8 | 0xD9 | 0xCB | 0xCC | 0xDB => {
                let (a, v) = match op {
                    0xC9 => (self.fetch16(), self.x),
                    0xD8 => {
                        let o = self.fetch();
                        (self.dp(o), self.x)
                    }
                    0xD9 => {
                        let o = self.fetch().wrapping_add(self.y);
                        (self.dp(o), self.x)
                    }
                    0xCB => {
                        let o = self.fetch();
                        (self.dp(o), self.y)
                    }
                    0xCC => (self.fetch16(), self.y),
                    _ => {
                        let o = self.fetch().wrapping_add(self.x);
                        (self.dp(o), self.y)
                    }
                };
                self.write(a, v);
            }
            // MOV de la mémoire vers A
            0xE4 | 0xE5 | 0xE6 | 0xE7 | 0xF4 | 0xF5 | 0xF6 | 0xF7 => {
                let a = match op {
                    0xE4 => {
                        let o = self.fetch();
                        self.dp(o)
                    }
                    0xE5 => self.fetch16(),
                    0xE6 => self.dp(self.x),
                    0xE7 => {
                        let o = self.fetch().wrapping_add(self.x);
                        self.read16_dp(o)
                    }
                    0xF4 => {
                        let o = self.fetch().wrapping_add(self.x);
                        self.dp(o)
                    }
                    0xF5 => self.fetch16().wrapping_add(self.x as u16),
                    0xF6 => self.fetch16().wrapping_add(self.y as u16),
                    _ => {
                        let o = self.fetch();
                        self.read16_dp(o).wrapping_add(self.y as u16)
                    }
                };
                self.a = self.read(a);
                let v = self.a;
                self.nz(v);
            }
            // MOV de la mémoire vers X, Y
            0xE9 | 0xF8 | 0xF9 | 0xEB | 0xEC | 0xFB => {
                let a = match op {
                    0xE9 | 0xEC => self.fetch16(),
                    0xF8 | 0xEB => {
                        let o = self.fetch();
                        self.dp(o)
                    }
                    0xF9 => {
                        let o = self.fetch().wrapping_add(self.y);
                        self.dp(o)
                    }
                    _ => {
                        let o = self.fetch().wrapping_add(self.x);
                        self.dp(o)
                    }
                };
                let v = self.read(a);
                if matches!(op, 0xE9 | 0xF8 | 0xF9) {
                    self.x = v;
                } else {
                    self.y = v;
                }
                self.nz(v);
            }
            0xEF | 0xFF => self.halted = true,
            _ => {}
        }
        SPC_CYCLES[op as usize] as u32 + extra
    }
}

impl Default for Apu {
    fn default() -> Self {
        Apu::new()
    }
}
