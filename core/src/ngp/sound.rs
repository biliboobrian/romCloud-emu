//! Son : T6W28 (trois voies carrées et un bruit, volumes gauche et droit séparés), deux convertisseurs de
//! 8 bits, et le bus du Z80 (4 Ko partagés avec le processeur principal).
use crate::arcade::cpu::z80::HostZ80;
use crate::arcade::cpu::Span;
use crate::md::z80::BusZ80;

pub const RATE: u32 = 44_100;
/// Horloge du Z80 et du T6W28.
pub const CLOCK: u32 = 3_072_000;

#[derive(Clone)]
pub struct T6w28 {
    /// Périodes des trois voies carrées (port gauche), et troisième période du port droit (bruit).
    period: [u16; 3],
    noise_period: u16,
    noise_ctl: u8,
    vol: [[i32; 4]; 2],
    latch: [u8; 2],
    count: [u32; 4],
    high: [bool; 3],
    lfsr: u16,
    pub enabled: bool,
    /// Convertisseurs : droit, gauche.
    pub dac: [u8; 2],
    /// Instant atteint, en cycles du Z80.
    time: u64,
    frac: u32,
    /// Somme des pas depuis le dernier échantillon.
    acc: [i32; 2],
    steps: i32,
    pub out: Vec<i16>,
}

/// Pas de 2 dB ; quatre voies au maximum tiennent dans la moitié de la plage.
const VOLUMES: [i32; 16] = [4096, 3254, 2584, 2053, 1631, 1295, 1029, 817, 649, 516, 410, 325, 258, 205, 163, 0];

impl T6w28 {
    pub fn new() -> T6w28 {
        T6w28 { period: [0; 3], noise_period: 0, noise_ctl: 0, vol: [[0; 4]; 2], latch: [0; 2], count: [1; 4], high: [false; 3], lfsr: 0x4000, enabled: false, dac: [0x80; 2], time: 0, frac: 0, acc: [0; 2], steps: 0, out: Vec::new() }
    }
    /// `side` : 0 droite (4000), 1 gauche (4001).
    pub fn write(&mut self, side: usize, v: u8) {
        if v & 0x80 != 0 {
            self.latch[side] = v;
        }
        let l = self.latch[side];
        let ch = (l >> 5 & 3) as usize;
        if l & 0x10 != 0 {
            self.vol[side][ch] = VOLUMES[(v & 15) as usize];
            return;
        }
        let merge = |p: u16| if v & 0x80 != 0 { p & 0x3F0 | (v & 15) as u16 } else { p & 0x0F | ((v & 0x3F) as u16) << 4 };
        match (side, ch) {
            (1, 0..=2) => self.period[ch] = merge(self.period[ch]),
            (0, 2) => self.noise_period = merge(self.noise_period),
            (0, 3) => {
                self.noise_ctl = v & 7;
                self.lfsr = 0x4000;
            }
            _ => {}
        }
    }
    /// Un pas : 16 cycles du Z80.
    fn step(&mut self) {
        for i in 0..3 {
            self.count[i] -= 1;
            if self.count[i] == 0 {
                self.count[i] = (self.period[i] as u32).max(1);
                self.high[i] = !self.high[i];
            }
        }
        self.count[3] -= 1;
        if self.count[3] == 0 {
            self.count[3] = match self.noise_ctl & 3 {
                3 => (self.noise_period as u32).max(1) * 2,
                n => 0x20 << n,
            };
            let fb = if self.noise_ctl & 4 != 0 { (self.lfsr ^ self.lfsr >> 1) & 1 } else { self.lfsr & 1 };
            self.lfsr = self.lfsr >> 1 | fb << 14;
        }
        let mut s = [0i32; 2];
        if self.enabled {
            for (side, o) in s.iter_mut().enumerate() {
                for i in 0..3 {
                    let v = self.vol[side][i];
                    // Au-delà de l'audible (période de 0 à 5) : valeur moyenne.
                    *o += if self.period[i] <= 5 { 0 } else if self.high[i] { v } else { -v };
                }
                let v = self.vol[side][3];
                *o += if self.lfsr & 1 != 0 { v } else { -v };
            }
        }
        for side in 0..2 {
            self.acc[side] += s[side] / 2 + (self.dac[side] as i32 - 0x80) * 64;
        }
        self.steps += 1;
        self.frac += RATE * 16;
        if self.frac >= CLOCK {
            self.frac -= CLOCK;
            for side in [1, 0] {
                self.out.push((self.acc[side] / self.steps).clamp(-32768, 32767) as i16);
            }
            self.acc = [0; 2];
            self.steps = 0;
        }
    }
    pub fn run_to(&mut self, t: u64) {
        while self.time + 16 <= t {
            self.time += 16;
            self.step();
        }
    }
}

/// Bus du Z80.
#[derive(Clone)]
pub struct SoundBus {
    pub ram: Box<[u8; 0x1000]>,
    code: Box<[bool; 0x1000]>,
    code_dirty: bool,
    sync: bool,
    pub psg: T6w28,
    /// Octet échangé avec le processeur principal (BC, 8000H).
    pub comm: u8,
    /// Interruption INT5 demandée au processeur principal, ou retirée.
    pub int5: Option<bool>,
    pub irq: bool,
    /// Instant du début du bloc, et position dans le bloc (cycles du Z80).
    pub start: u64,
    now: u32,
}

impl SoundBus {
    pub fn new() -> SoundBus {
        SoundBus { ram: Box::new([0; 0x1000]), code: Box::new([false; 0x1000]), code_dirty: false, sync: false, psg: T6w28::new(), comm: 0, int5: None, irq: false, start: 0, now: 0 }
    }
    /// Écriture en RAM, des deux processeurs.
    pub fn poke(&mut self, a: usize, v: u8) {
        self.ram[a] = v;
        self.code_dirty |= self.code[a];
    }
}

impl BusZ80 for SoundBus {
    fn read(&mut self, a: u16) -> u8 {
        match a {
            0..=0xFFF => self.ram[a as usize],
            0x8000 => self.comm,
            _ => 0,
        }
    }
    fn write(&mut self, a: u16, v: u8) {
        match a {
            0..=0xFFF => {
                self.poke(a as usize, v);
                self.sync |= self.code_dirty;
            }
            0x4000 | 0x4001 => {
                self.psg.run_to(self.start + self.now as u64);
                self.psg.write((a & 1) as usize, v);
            }
            0x8000 => self.comm = v,
            0xC000 => self.int5 = Some(true),
            _ => {}
        }
    }
    fn port_in(&mut self, _: u16) -> u8 {
        0
    }
    fn port_out(&mut self, _: u16, _: u8) {
        self.irq = false;
        self.int5 = Some(false);
    }
}

impl HostZ80 for SoundBus {
    fn span(&self, pc: u16) -> Span {
        Span { key: pc as u32, keep: false, end: if pc < 0x1000 { 0x1000 } else { 0x1_0000 } }
    }
    fn code8(&self, a: u16) -> u8 {
        match a {
            0..=0xFFF => self.ram[a as usize],
            0x8000 => self.comm,
            _ => 0,
        }
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to.min(0x1000) {
            self.code[a as usize] = true;
        }
        // Programme exécuté hors de la RAM : jamais gardé.
        self.code_dirty |= to > 0x1000;
    }
    fn take_code_dirty(&mut self) -> bool {
        if self.code_dirty {
            self.code.fill(false);
        }
        std::mem::take(&mut self.code_dirty)
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.sync
    }
    fn set_block_cycles(&mut self, c: u32) {
        self.now = c;
    }
    fn differs(&self, o: &SoundBus) -> Option<String> {
        (self.ram != o.ram || self.comm != o.comm || self.int5 != o.int5 || self.irq != o.irq || self.psg.period != o.psg.period || self.psg.vol != o.psg.vol).then(|| "RAM ou son".into())
    }
}
