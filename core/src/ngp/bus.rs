//! Bus du processeur principal : mémoires, registres du TMP95C061 (temporisateurs, interruptions, convertisseur,
//! chien de garde, micro-DMA), registres de la console (horloge, manette, Z80, son), cartouche.
use super::cpu::Board;
use super::flash::{Chip, SIZE};
use super::sem::{Host, State};
use super::sound::SoundBus;
use super::video::{Video, H, LINES, LINE_CYCLES};
use super::z80::SoundCpu;

pub const CLOCK: u32 = 6_144_000;

/// Sources d'interruption : (registre, quartet haut, vecteur), de la plus à la moins prioritaire.
pub const SOURCES: [(usize, bool, u8); 22] = [
    (0x70, false, 0x28), // INT0 : alarme
    (0x71, false, 0x2C), // INT4 : trame
    (0x71, true, 0x30),  // INT5 : Z80
    (0x72, false, 0x34),
    (0x72, true, 0x38),
    (0x73, false, 0x40), // temporisateurs 0 à 3
    (0x73, true, 0x44),
    (0x74, false, 0x48),
    (0x74, true, 0x4C),
    (0x75, false, 0x50),
    (0x75, true, 0x54),
    (0x76, false, 0x58),
    (0x76, true, 0x5C),
    (0x77, false, 0x60), // liaison série
    (0x77, true, 0x64),
    (0x78, false, 0x68),
    (0x78, true, 0x6C),
    (0x70, true, 0x70), // convertisseur
    (0x79, false, 0x74), // fins de micro-DMA
    (0x79, true, 0x78),
    (0x7A, false, 0x7C),
    (0x7A, true, 0x80),
];
pub const INT0: usize = 0;
pub const INT4: usize = 1;
pub const INT5: usize = 2;
pub const INTT0: usize = 5;
const INTTX0: usize = 14;
const INTAD: usize = 17;
pub const INTTC0: usize = 18;

const NEVER: u64 = u64::MAX;

pub struct Bus {
    /// 0000-7FFF (la RAM du Z80, 7000-7FFF, est dans `sound`).
    pub ram: Vec<u8>,
    pub io: [u8; 256],
    pub video: Video,
    pub sound: Box<SoundBus>,
    pub z80: Box<SoundCpu>,
    z80_on: bool,
    z80_nmi: bool,
    /// Instant atteint par le Z80 (ses cycles).
    z80_time: u64,
    pub chips: [Chip; 2],
    /// Contenu ou mode de la cartouche changés : accès directs à refaire, blocs à oublier.
    pub cart_changed: bool,
    pub bios: Vec<u8>,
    pub hle: bool,
    // --- Temps ---
    /// Instant atteint par le matériel, et début du bloc en cours (cycles de 6,144 MHz).
    pub now: u64,
    pub start: u64,
    line_start: u64,
    /// Ralentissement du processeur (0 à 4 : fois 1, 2, 4, 8, 16).
    pub gear: u32,
    /// Cycles d'attente des accès du bloc en cours.
    pub extra: u32,
    /// Position dans le bloc (cycles du processeur).
    cycles: u32,
    quiet: bool,
    pub frame_done: bool,
    // --- TMP95C061 ---
    prescaler: u32,
    counter: [u32; 4],
    to3: bool,
    adc_end: u64,
    tx_end: u64,
    wdt: u64,
    pub nmi: bool,
    pub intwd: bool,
    /// Horloge : seconde suivante, et alarme (jour, heure, minute).
    rtc_next: u64,
    pub alarm: Option<[u8; 3]>,
    pub buttons: u32,
    pub power: bool,
    // --- Code ---
    code: Vec<bool>,
    code_dirty: bool,
    sync: bool,
    pub off: bool,
    pub saved: bool,
}

pub fn bcd(v: u32) -> u8 {
    (v / 10 * 16 + v % 10) as u8
}

impl Bus {
    pub fn new(rom: &[u8], bios: Vec<u8>, hle: bool, mono: bool) -> Result<Bus, String> {
        let mut sound = Box::new(SoundBus::new());
        let z80 = SoundCpu::new(&mut *sound)?;
        let cut = rom.len().min(SIZE);
        let mut b = Bus {
            ram: vec![0; 0x8000],
            io: [0; 256],
            video: Video::new(mono),
            sound,
            z80,
            z80_on: false,
            z80_nmi: false,
            z80_time: 0,
            chips: [Chip::new(&rom[..cut]), Chip::new(&rom[cut..])],
            cart_changed: true,
            bios,
            hle,
            now: 0,
            start: 0,
            line_start: 0,
            gear: 0,
            extra: 0,
            cycles: 0,
            quiet: false,
            frame_done: false,
            prescaler: 0,
            counter: [0; 4],
            to3: false,
            adc_end: NEVER,
            tx_end: NEVER,
            wdt: 0,
            nmi: false,
            intwd: false,
            rtc_next: CLOCK as u64,
            alarm: None,
            buttons: 0,
            power: false,
            code: vec![false; 0x1_0000],
            code_dirty: false,
            sync: false,
            off: false,
            saved: true,
        };
        b.reset();
        Ok(b)
    }
    /// Remise à zéro des registres (RAM gardée).
    pub fn reset(&mut self) {
        let rtc: [u8; 8] = self.io[0x90..0x98].try_into().unwrap();
        self.io = [0; 256];
        self.io[0x90..0x98].copy_from_slice(&rtc);
        for (a, v) in [(0x20, 0x80), (0x25, 0xCC), (0x38, 0x20), (0x48, 0x20), (0x60, 0xFF), (0x61, 0xFF), (0x6A, 0x10), (0x6E, 0x80), (0xB6, 0x05)] {
            self.io[a] = v;
        }
        for a in [0x06, 0x0D, 0x12, 0x13, 0x18, 0x1E, 0x1F] {
            self.io[a] = 0xFF;
        }
        self.video.reset();
        self.z80_on = false;
        self.counter = [0; 4];
        self.prescaler = 0;
        self.adc_end = NEVER;
        self.tx_end = NEVER;
        self.wdt = self.now;
        self.gear = 0;
    }
    /// Horloge (année, mois, jour, heure, minute, seconde, jour de la semaine).
    pub fn set_clock(&mut self, t: [u32; 7]) {
        for (i, &v) in t.iter().take(6).enumerate() {
            self.io[0x91 + i] = bcd(v);
        }
        self.io[0x97] = t[6] as u8;
        self.io[0x90] = 1;
    }

    // --- Interruptions ---
    pub fn raise(&mut self, src: usize) {
        let (r, high, _) = SOURCES[src];
        self.io[r] |= if high { 0x80 } else { 0x08 };
    }
    pub fn lower(&mut self, src: usize) {
        let (r, high, _) = SOURCES[src];
        self.io[r] &= !if high { 0x80 } else { 0x08 };
    }
    /// Demande en attente la plus prioritaire : (source, niveau).
    pub fn pending(&self) -> Option<(usize, u32)> {
        let mut best = None;
        for (i, &(r, high, v)) in SOURCES.iter().enumerate() {
            let n = if high { self.io[r] >> 4 } else { self.io[r] & 15 };
            if n & 8 == 0 || self.dma_channel(v).is_some() {
                continue;
            }
            let level = (n & 7) as u32;
            if level != 0 && level != 7 && best.is_none_or(|(_, l)| level > l) {
                best = Some((i, level));
            }
        }
        best
    }
    /// Canal de micro-DMA armé sur ce vecteur.
    fn dma_channel(&self, vector: u8) -> Option<usize> {
        ((0x28..0x74).contains(&vector)).then(|| (0..4).find(|&c| self.io[0x7C + c] & 0x1F == vector >> 2)).flatten()
    }
    /// Demande servie par le micro-DMA : (source, canal).
    pub fn dma_request(&self) -> Option<(usize, usize)> {
        (0..4).find_map(|c| {
            let v = (self.io[0x7C + c] & 0x1F) << 2;
            if v == 0 {
                return None;
            }
            let s = SOURCES.iter().position(|&(r, high, x)| x == v && v < 0x74 && self.io[r] & if high { 0x80 } else { 0x08 } != 0)?;
            (self.dma_channel(v) == Some(c)).then_some((s, c))
        })
    }

    // --- Temps ---
    /// Amène le matériel à l'instant courant du bloc.
    fn sync_now(&mut self) {
        let t = self.start + ((self.cycles as u64 + self.extra as u64) << self.gear);
        self.run_to(t);
    }
    pub fn run_to(&mut self, t: u64) {
        while self.now < t {
            let next = t.min(self.line_start + LINE_CYCLES as u64);
            self.tick((next - self.now) as u32);
            self.now = next;
            if self.now == self.line_start + LINE_CYCLES as u64 {
                self.line_start = self.now;
                self.next_line();
            }
        }
        if self.adc_end <= self.now {
            // Fin de conversion : pile pleine.
            self.adc_end = NEVER;
            self.io[0x6D] = self.io[0x6D] & !0x40 | 0x80;
            self.io[0x60] = 0xFF;
            self.io[0x61] = 0xFF;
            self.raise(INTAD);
            if self.io[0x6D] & 0x20 != 0 {
                self.start_adc();
            }
        }
        if self.tx_end <= self.now {
            self.tx_end = NEVER;
            self.raise(INTTX0);
        }
        self.run_z80();
        if self.io[0x6E] & 0x80 != 0 && self.now - self.wdt > CLOCK as u64 {
            self.wdt = self.now;
            self.intwd = true;
        }
        if self.now >= self.rtc_next {
            self.rtc_next += CLOCK as u64;
            if self.io[0x90] & 1 != 0 {
                self.second();
            }
        }
    }
    fn start_adc(&mut self) {
        self.adc_end = self.now + if self.io[0x6D] & 8 != 0 { 640 } else { 320 };
    }
    fn next_line(&mut self) {
        let v = &mut self.video;
        if v.line < H as u32 {
            v.draw(v.line as usize);
        }
        v.line += 1;
        if v.line == H as u32 {
            self.frame_done = true;
            if v.vblank_on() {
                self.raise(INT4);
            }
        } else if v.line >= LINES {
            v.line = 0;
        }
        self.video.begin_line();
        // Signal de ligne : une ligne d'avance, 152 fois par image (TI0 du temporisateur 0).
        let l = self.video.line;
        if (l < 151 || l == LINES - 1) && self.video.hblank_on() && self.io[0x24] & 3 == 0 {
            self.clock_timer(0);
        }
    }
    /// Prédiviseur et temporisateurs de 8 bits.
    fn tick(&mut self, n: u32) {
        if self.io[0x20] & 0x80 == 0 {
            self.prescaler = 0;
            return;
        }
        let old = self.prescaler;
        let new = old + n;
        self.prescaler = new & 0x7FFF;
        if old >> 7 == new >> 7 {
            return;
        }
        for t1 in (old >> 7) + 1..=new >> 7 {
            for i in 0..4 {
                let mode = self.io[if i < 2 { 0x24 } else { 0x28 }] >> (2 * (i & 1)) & 3;
                let every = match (i & 1, mode) {
                    (_, 1) => 1,
                    (0, 2) => 4,
                    (0, 3) => 16,
                    (1, 2) => 16,
                    (1, 3) => 256,
                    _ => continue,
                };
                if t1 % every == 0 {
                    self.clock_timer(i);
                }
            }
        }
    }
    fn clock_timer(&mut self, i: usize) {
        if self.io[0x20] & 1 << i == 0 {
            return;
        }
        self.counter[i] += 1;
        let pair = if i < 2 { 0x24 } else { 0x28 };
        let cmp = match self.io[[0x22, 0x23, 0x26, 0x27][i]] {
            0 => 256,
            v => v as u32,
        };
        // Mode 16 bits : la paire compte ensemble, le poids faible ne s'arrête pas seul.
        let wide = self.io[pair] & 0xC0 == 0x40;
        if wide && i & 1 == 0 {
            let low = self.io[[0x22, 0, 0x26, 0][i]] as u32;
            let high = self.io[[0x23, 0, 0x27, 0][i]] as u32;
            let mut v = self.counter[i + 1] << 8 | self.counter[i] & 0xFF;
            if self.counter[i] & 0x100 != 0 {
                self.counter[i] = 0;
                v = (v & 0xFF00) + 0x100;
            }
            self.counter[i + 1] = v >> 8 & 0xFF;
            let target = match high << 8 | low {
                0 => 0x1_0000,
                t => t,
            };
            if v == target || v == 0x1_0000 {
                self.counter[i] = 0;
                self.counter[i + 1] = 0;
                self.timer_match(i + 1);
            }
            return;
        }
        if self.counter[i] & 0x1FF >= cmp {
            self.counter[i] = 0;
            self.timer_match(i);
            if i & 1 == 0 && self.io[pair] >> 2 & 3 == 0 {
                self.clock_timer(i + 1);
            }
        }
    }
    fn timer_match(&mut self, i: usize) {
        self.raise(INTT0 + i);
        if i == 3 && self.io[0x25] & 0x20 != 0 {
            self.set_to3(!self.to3);
        }
    }
    /// TO3 : sa montée demande l'interruption du Z80.
    fn set_to3(&mut self, v: bool) {
        if v && !self.to3 {
            self.sound.irq = true;
        }
        self.to3 = v;
    }
    fn run_z80(&mut self) {
        let t = self.now / 2;
        if !self.z80_on {
            self.z80_time = t;
        }
        while self.z80_time < t {
            self.sound.start = self.z80_time;
            let mut c = 0;
            if self.z80_nmi {
                self.z80_nmi = false;
                c = self.z80.nmi();
            } else if self.sound.irq {
                c = self.z80.irq();
            }
            if c == 0 {
                c = self.z80.exec();
            }
            self.z80_time += c as u64;
            match self.sound.int5.take() {
                Some(true) => self.raise(INT5),
                Some(false) => {}
                None => {}
            }
        }
        self.sound.psg.run_to(t);
    }
    /// Une seconde : calendrier en BCD.
    fn second(&mut self) {
        let up = |v: u8| if v & 15 >= 9 { (v & 0xF0).wrapping_add(0x10) } else { v + 1 };
        let r = &mut self.io;
        r[0x96] = up(r[0x96]);
        if r[0x96] < 0x60 {
            return;
        }
        r[0x96] = 0;
        r[0x95] = up(r[0x95]);
        if r[0x95] >= 0x60 {
            r[0x95] = 0;
            r[0x94] = up(r[0x94]);
            if r[0x94] >= 0x24 {
                r[0x94] = 0;
                r[0x97] = (r[0x97] + 1) % 7;
                r[0x93] = up(r[0x93]);
                let year = (r[0x91] >> 4) as u32 * 10 + (r[0x91] & 15) as u32;
                let days = match r[0x92] {
                    0x02 if year % 4 == 0 => 0x29,
                    0x02 => 0x28,
                    0x04 | 0x06 | 0x09 | 0x11 => 0x30,
                    _ => 0x31,
                };
                if r[0x93] > days {
                    r[0x93] = 1;
                    r[0x92] = up(r[0x92]);
                    if r[0x92] > 0x12 {
                        r[0x92] = 1;
                        r[0x91] = if r[0x91] >= 0x99 { 0 } else { up(r[0x91]) };
                    }
                }
            }
        }
        // Alarme : à la minute près.
        let r = &self.io;
        if self.alarm == Some([r[0x93], r[0x94], r[0x95]]) {
            self.alarm = None;
            self.raise(INT0);
        }
    }

    // --- Octets ---
    fn io_read(&mut self, a: usize) -> u8 {
        self.sync_now();
        match a {
            0x50 => 0,
            0x60..=0x67 => {
                self.io[0x6D] &= !0x80;
                if a & 1 != 0 {
                    self.lower(INTAD);
                }
                self.io[a]
            }
            0xB0 => self.buttons as u8 & 0x7F,
            // Bit 0 : bouton POWER relâché ; bit 1 : pile de sauvegarde ; bit 2 : pas de câble.
            0xB1 => 0x06 | !self.power as u8,
            0xBC => self.sound.comm,
            // Années depuis une bissextile, jour de la semaine.
            0x97 => {
                let y = self.io[0x91];
                ((y >> 4) * 10 + (y & 15)) % 4 << 4 | self.io[0x97] & 15
            }
            _ => self.io[a],
        }
    }
    fn io_write(&mut self, a: usize, v: u8) {
        self.sync_now();
        match a {
            0x20 => {
                for i in 0..4 {
                    if v & 1 << i == 0 {
                        self.counter[i] = 0;
                    }
                }
                self.io[a] = v;
            }
            0x25 => {
                match v & 0xC0 {
                    0x00 => self.set_to3(!self.to3),
                    0x40 => self.set_to3(true),
                    0x80 => self.set_to3(false),
                    _ => {}
                }
                self.io[a] = v | 0xCC;
            }
            0x50 => self.tx_end = self.now + 3200,
            0x60..=0x67 => {}
            0x6D => {
                self.io[a] = self.io[a] & 0xC0 | v & 0x3B;
                if v & 4 != 0 {
                    self.io[a] |= 0x40;
                    self.start_adc();
                }
            }
            0x6E => {
                if v & 0x80 != 0 && self.io[a] & 0x80 == 0 {
                    self.wdt = self.now;
                }
                self.io[a] = v;
            }
            0x6F => match v {
                0x4E => self.wdt = self.now,
                0xB1 => self.io[0x6E] &= !0x80,
                _ => {}
            },
            // Écrire 0 dans un bit de demande l'efface, 1 le laisse.
            0x70..=0x7A => {
                let keep = self.io[a] & v & 0x88;
                self.io[a] = v & 0x77 | keep;
                self.sync = true;
            }
            0x7B => {
                self.io[a] = v;
                self.sync = true;
            }
            0x7C..=0x7F => {
                self.io[a] = v;
                self.sync = true;
            }
            0x80 => {
                self.gear = (v & 7).min(4) as u32;
                self.io[a] = v;
                self.sync = true;
            }
            0xA0 | 0xA1 if !self.z80_on => {
                self.sound.psg.run_to(self.now / 2);
                self.sound.psg.write(a & 1, v);
            }
            0xA0 | 0xA1 => {}
            0xA2 | 0xA3 => {
                self.sound.psg.run_to(self.now / 2);
                self.sound.psg.dac[a & 1] = v;
            }
            0xB0 | 0xB1 => {}
            0xB8 => {
                match v {
                    0x55 => self.sound.psg.enabled = true,
                    0xAA => self.sound.psg.enabled = false,
                    _ => {}
                }
                self.io[a] = v;
            }
            0xB9 => {
                match v {
                    0x55 => {
                        self.z80.reset();
                        self.sound.irq = false;
                        self.z80_nmi = false;
                        self.z80_on = true;
                        self.z80_time = self.now / 2;
                    }
                    0xAA => self.z80_on = false,
                    _ => {}
                }
                self.io[a] = v;
            }
            0xBA => self.z80_nmi = true,
            0xBC => self.sound.comm = v,
            _ => self.io[a] = v,
        }
    }
    /// Attente d'un accès à la mémoire vidéo pendant l'affichage (mesurée sur la console, par accès).
    fn video_wait(&mut self, a: u32, n: u32) {
        if a >= 0x8800 && !self.quiet && self.video.line < H as u32 {
            self.extra += n;
        }
    }
    pub fn byte(&mut self, a: u32) -> u8 {
        match a {
            0..=0xFF => self.io_read(a as usize),
            0x4000..=0x6FFF => self.ram[a as usize],
            0x7000..=0x7FFF => {
                self.sync_now();
                self.sound.ram[a as usize & 0xFFF]
            }
            0x8000..=0xBFFF => {
                if a < 0x8100 {
                    self.sync_now();
                }
                self.video.read(a, (self.now - self.line_start) as u32)
            }
            0x20_0000..=0x3F_FFFF => self.chips[0].read(a as usize - 0x20_0000),
            0x80_0000..=0x9F_FFFF if self.chips[1].present() => self.chips[1].read(a as usize - 0x80_0000),
            0xFF_0000.. => self.bios[a as usize & 0xFFFF],
            _ => 0,
        }
    }
    pub fn set_byte(&mut self, a: u32, v: u8) {
        match a {
            0..=0xFF => self.io_write(a as usize, v),
            0x4000..=0x6FFF => {
                self.ram[a as usize] = v;
                if self.code[a as usize] {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            0x7000..=0x7FFF => {
                self.sync_now();
                self.sound.poke(a as usize & 0xFFF, v);
                if self.code[a as usize] {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            0x8000..=0xBFFF => {
                self.sync_now();
                self.video.write(a, v);
                // Autorisations des interruptions : prises en compte au prochain signal.
                if self.code[a as usize] {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            0x20_0000..=0x3F_FFFF => self.cart_write(0, a as usize - 0x20_0000, v),
            0x80_0000..=0x9F_FFFF => self.cart_write(1, a as usize - 0x80_0000, v),
            _ => {}
        }
    }
    fn cart_write(&mut self, c: usize, a: usize, v: u8) {
        let plain = self.chips[c].plain();
        let change = self.chips[c].write(a, v);
        if change || plain != self.chips[c].plain() {
            self.cart_changed = true;
            self.sync = true;
        }
        if change {
            self.saved = false;
        }
    }
    /// Contenu de la sauvegarde.
    pub fn save(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, c) in self.chips.iter().enumerate() {
            c.save(i as u32, &mut out);
        }
        out
    }
    pub fn load(&mut self, d: &[u8]) {
        let mut at = 0;
        while at + 8 <= d.len() {
            let w = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap()) as usize;
            let (o, n) = (w(at), w(at + 4));
            at += 8;
            let Some(bytes) = d.get(at..at.saturating_add(n)) else { break };
            if let Some(c) = self.chips.get_mut(o / SIZE) {
                c.load(o % SIZE, bytes);
            }
            at += n;
        }
        self.cart_changed = true;
    }
    /// Tous les blocs de code non gardés sont à oublier.
    pub fn forget_code(&mut self) {
        self.code_dirty = true;
    }
    pub fn set_cycles(&mut self, c: u32) {
        self.cycles = c;
    }
}

impl Host for Bus {
    fn read(&mut self, a: u32, n: u32) -> u32 {
        let plain = self.chips[0].plain() && self.chips[1].plain();
        let v = (0..n).fold(0, |v, i| v | (self.byte(a.wrapping_add(i) & 0xFF_FFFF) as u32) << (8 * i));
        if a >= 0x8000 && a < 0xC000 {
            self.video_wait(a, 4);
        } else if a >= 0x20_0000 && plain != (self.chips[0].plain() && self.chips[1].plain()) {
            self.cart_changed = true;
        }
        v
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        for i in 0..n {
            self.set_byte(a.wrapping_add(i) & 0xFF_FFFF, (v >> (8 * i)) as u8);
        }
        if a >= 0x8000 && a < 0xC000 {
            self.video_wait(a, 3);
        }
    }
    fn code8(&self, a: u32) -> u8 {
        match a {
            0..=0xFF => self.io[a as usize],
            0x4000..=0x6FFF => self.ram[a as usize],
            0x7000..=0x7FFF => self.sound.ram[a as usize & 0xFFF],
            0x8000..=0xBFFF => self.video.mem[a as usize & 0x3FFF],
            0x20_0000..=0x3F_FFFF => self.chips[0].data[a as usize - 0x20_0000],
            0x80_0000..=0x9F_FFFF if self.chips[1].present() => self.chips[1].data[a as usize - 0x80_0000],
            0xFF_0000.. => self.bios[a as usize & 0xFFFF],
            _ => 0,
        }
    }
    fn set_block_cycles(&mut self, c: u32) {
        self.cycles = c;
    }
}

impl Board for Bus {
    fn span(&self, pc: u32) -> (bool, u32) {
        match pc {
            0x20_0000..=0x3F_FFFF => {
                let (k, e) = self.chips[0].constant(pc as usize - 0x20_0000);
                (k, 0x20_0000 + e as u32)
            }
            0x80_0000..=0x9F_FFFF => {
                let (k, e) = self.chips[1].constant(pc as usize - 0x80_0000);
                (k, 0x80_0000 + e as u32)
            }
            0xFF_0000.. => (true, 0x100_0000),
            _ => (false, 0x1_0000),
        }
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to.min(0x1_0000) {
            self.code[a as usize] = true;
        }
        // Programme hors des mémoires : jamais gardé.
        self.code_dirty |= from < 0x4000 || (from >= 0xC000 && from < 0x20_0000);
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
    fn set_quiet(&mut self, on: bool) {
        self.quiet = on;
    }
    fn hle(&mut self, st: &mut State, n: u32) {
        super::bios::call(self, st, n);
    }
}
