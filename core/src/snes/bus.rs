//! Bus de la Super Nintendo : cartouche (LoROM, HiROM, puces S-DD1 et SA-1), mémoire de travail, registres
//! du processeur (interruptions, minuteries H/V, lecture des manettes, multiplication et division), DMA et
//! HDMA, et cadence de l'image (lignes de 1364 cycles de l'horloge maîtresse, 262 lignes en NTSC, 312 en PAL).
use std::sync::Arc;

use super::cpu::Bus65;
use super::ppu::Ppu;
use super::spc::Apu;

pub const LINE_CYCLES: u32 = 1364;
/// Début de l'HBlank (rendu de la ligne, HDMA).
const HBLANK_START: u32 = 1104;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mapping {
    LoRom,
    HiRom,
}

#[derive(Clone, Default)]
pub struct Dma {
    pub ctrl: u8,
    pub dest: u8,
    pub src: u16,
    pub src_bank: u8,
    /// Nombre d'octets (DMA) ; HDMA : adresse indirecte.
    pub size: u16,
    pub ind_bank: u8,
    pub table: u16,
    pub line: u8,
    pub unused: u8,
    // HDMA
    do_transfer: bool,
    terminated: bool,
}

#[derive(Clone)]
pub struct Bus {
    pub rom: Arc<Vec<u8>>,
    pub mapping: Mapping,
    /// Puce S-DD1 de la cartouche.
    pub sdd1: Option<crate::snes::sdd1::Sdd1>,
    pub sram: Vec<u8>,
    pub sram_dirty: bool,
    /// Du code traduit vient de la mémoire de la cartouche (sans SA-1).
    pub sram_code: bool,
    pub wram: Vec<u8>,
    pub wram_addr: u32,
    pub ppu: Ppu,
    pub apu: Apu,
    pub pal: bool,
    /// Horloge maîtresse depuis le démarrage.
    pub clock: u64,
    pub hpos: u32,
    pub vpos: u32,
    pub frame_ready: bool,
    // Registres du processeur
    pub nmitimen: u8,
    pub nmi_flag: bool,
    pub nmi_pending: bool,
    pub irq_flag: bool,
    pub htime: u16,
    pub vtime: u16,
    pub wrio: u8,
    pub wrmpya: u8,
    pub wrdiv: u16,
    pub rddiv: u16,
    pub rdmpy: u16,
    pub fastrom: bool,
    pub hdmaen: u8,
    pub dma: [Dma; 8],
    pub open_bus: u8,
    /// Manettes : boutons enfoncés (format de l'application) et registres de lecture automatique.
    pub buttons: [u16; 2],
    pub joy_auto: [u16; 4],
    pub joy_latch: bool,
    pub joy_serial: [u16; 2],
    /// Le code recompilé doit rendre la main (interruption devenue possible, code réécrit).
    pub sync: bool,
    /// Octets de la mémoire de travail qui portent du code traduit ; une écriture dessus l'invalide.
    pub code_map: Vec<u8>,
    pub code_dirty: bool,
    /// Puce SA-1 de la cartouche (sa BW-RAM est `sram`) ; son code recompilé doit rendre la main ; elle
    /// tient la ligne IRQ de la console.
    pub sa1: Option<Box<crate::snes::sa1::Sa1>>,
    pub sa1_sync: bool,
    pub sa1_irq: bool,
}

/// Boutons, dans l'ordre de lecture de la manette : B, Y, Select, Start, haut, bas, gauche, droite, A, X, L, R.
pub fn joypad_word(buttons: u16) -> u16 {
    // Masque de l'application : bit i = bouton i dans l'ordre ci-dessus ; mot de la manette : bit 15 = B.
    let mut w = 0u16;
    for i in 0..12 {
        if buttons & (1 << i) != 0 {
            w |= 0x8000 >> i;
        }
    }
    w
}

impl Bus {
    pub fn new(rom: Vec<u8>) -> Result<Bus, String> {
        let mut rom = rom;
        if rom.len() % 1024 == 512 {
            rom.drain(..512); // en-tête de copieur
        }
        if rom.len() < 0x8000 {
            return Err("fichier trop court pour une cartouche de Super Nintendo".into());
        }
        let (mapping, header) = detect(&rom);
        // Puce S-DD1 : disposition 32, type 43 à 45.
        let sdd1 = (rom.get(header + 0x15) == Some(&0x32) && matches!(rom.get(header + 0x16), Some(0x43..=0x45))).then(crate::snes::sdd1::Sdd1::new);
        let sram_kb = rom.get(header + 0x18).copied().unwrap_or(0);
        // Puce SA-1 : disposition 23, type 32 à 35 (pile de sauvegarde : 32 et 35) ; BW-RAM d'au moins 8 Kio.
        let chip = rom[header + 0x16];
        let bw_len = 1024usize << sram_kb.clamp(3, 8);
        let sa1 = (rom[header + 0x15] == 0x23 && matches!(chip, 0x32..=0x35)).then(|| Box::new(crate::snes::sa1::Sa1::new(matches!(chip, 0x32 | 0x35), bw_len)));
        let sram = if sa1.is_some() {
            vec![0; bw_len]
        } else if (1..=8).contains(&sram_kb) {
            vec![0; 1024 << sram_kb]
        } else {
            Vec::new()
        };
        let country = rom.get(header + 0x19).copied().unwrap_or(0);
        let pal = (2..=12).contains(&country);
        Ok(Bus {
            rom: Arc::new(rom),
            mapping,
            sdd1,
            sram,
            sram_dirty: false,
            sram_code: false,
            wram: vec![0; 0x20000],
            wram_addr: 0,
            ppu: Ppu::new(pal),
            apu: { let mut a = Apu::new(); if pal { a.master = 21_281_370; } a },
            pal,
            clock: 0,
            hpos: 0,
            vpos: 0,
            frame_ready: false,
            nmitimen: 0,
            nmi_flag: false,
            nmi_pending: false,
            irq_flag: false,
            htime: 0x1FF,
            vtime: 0x1FF,
            wrio: 0xFF,
            wrmpya: 0xFF,
            wrdiv: 0xFFFF,
            rddiv: 0,
            rdmpy: 0,
            fastrom: false,
            hdmaen: 0,
            dma: Default::default(),
            open_bus: 0,
            buttons: [0; 2],
            joy_auto: [0; 4],
            joy_latch: false,
            joy_serial: [0; 2],
            sync: false,
            code_map: vec![0; 0x20000],
            code_dirty: false,
            sa1,
            sa1_sync: false,
            sa1_irq: false,
        })
    }

    pub fn lines(&self) -> u32 {
        if self.pal {
            312
        } else {
            262
        }
    }

    /// Titre de l'en-tête.
    pub fn title(&self) -> String {
        let h = detect(&self.rom).1;
        self.rom[h..h + 21].iter().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { ' ' }).collect::<String>().trim().to_string()
    }

    /// Octet de la cartouche à l'adresse `addr` (24 bits) ; None hors de la mémoire morte.
    #[inline]
    fn rom_offset(&self, bank: u8, a: u16) -> Option<usize> {
        let len = self.rom.len();
        if let Some(s) = &self.sa1 {
            return s.rom_offset(bank, a).map(|o| if o < len { o } else { o % len });
        }
        if let Some(s) = &self.sdd1 {
            if bank >= 0xC0 {
                return Some(((s.mmc[(bank as usize >> 4) & 3] as usize) << 20 | (bank as usize & 15) << 16 | a as usize) % len);
            }
            if (0x60..0x7E).contains(&bank) {
                // Première moitié de la cartouche, vue aussi d'un bloc.
                return Some(((bank as usize & 0x1F) << 16 | a as usize) % len);
            }
            return (bank & 0x7F < 0x40 && a >= 0x8000).then(|| (((bank as usize & 0x7F) << 15) | (a as usize & 0x7FFF)) % len);
        }
        match self.mapping {
            Mapping::LoRom => {
                if a >= 0x8000 || (bank & 0x7F >= 0x40 && bank & 0x7F < 0x70 && bank < 0x7E) || bank >= 0xC0 {
                    let o = ((bank as usize & 0x7F) << 15) | (a as usize & 0x7FFF);
                    Some(if o < len { o } else { o % len })
                } else {
                    None
                }
            }
            Mapping::HiRom => {
                if bank & 0x7F >= 0x40 || a >= 0x8000 {
                    let o = ((bank as usize & 0x3F) << 16) | a as usize;
                    Some(if o < len { o } else { o % len })
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    pub(super) fn sram_offset(&self, bank: u8, a: u16) -> Option<usize> {
        if self.sram.is_empty() {
            return None;
        }
        if self.sa1.is_some() {
            return self.bw_offset(bank, a);
        }
        let b = bank & 0x7F;
        match self.mapping {
            Mapping::LoRom => {
                if (0x70..0x7E).contains(&b) && a < 0x8000 {
                    Some((((b as usize - 0x70) << 15) | a as usize) % self.sram.len())
                } else {
                    None
                }
            }
            Mapping::HiRom => {
                if (0x20..0x40).contains(&b) && (0x6000..0x8000).contains(&a) {
                    Some((((b as usize - 0x20) << 13) | (a as usize - 0x6000)) % self.sram.len())
                } else {
                    None
                }
            }
        }
    }

    /// Durée d'un accès (cycles de l'horloge maîtresse).
    #[inline]
    fn speed(&self, addr: u32) -> u32 {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x1FFF => 8,
                0x2000..=0x3FFF => 6,
                0x4000..=0x41FF => 12,
                0x4200..=0x5FFF => 6,
                0x6000..=0x7FFF => 8,
                _ => {
                    if bank & 0x80 != 0 && self.fastrom {
                        6
                    } else {
                        8
                    }
                }
            }
        } else if bank & 0x80 != 0 && self.fastrom {
            6
        } else {
            8
        }
    }

    /// Écriture dans la mémoire de travail (repère le code traduit qui y est réécrit).
    #[inline]
    fn wram_set(&mut self, i: usize, v: u8) {
        self.wram[i] = v;
        if self.code_map[i] != 0 {
            self.code_dirty = true;
            self.sync = true;
        }
    }

    /// Octet de code pour le recompilateur : mémoire morte, mémoire de travail ou de sauvegarde, sans
    /// aucun effet.
    pub fn code_byte(&self, addr: u32) -> u8 {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank == 0x7E || bank == 0x7F {
            return self.wram[(addr & 0x1FFFF) as usize];
        }
        if bank & 0x40 == 0 && a < 0x2000 {
            return self.wram[a as usize];
        }
        if let Some(o) = self.sram_offset(bank, a) {
            return self.sram[o];
        }
        if let (Some(s), true) = (&self.sa1, bank & 0x40 == 0 && (0x3000..0x3800).contains(&a)) {
            return s.iram[a as usize & 0x7FF];
        }
        self.rom_offset(bank, a).map(|o| self.rom[o]).unwrap_or(0xFF)
    }

    /// Position dans la mémoire de travail d'une adresse du processeur, s'il y en a une.
    pub fn wram_index(addr: u32) -> Option<usize> {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank == 0x7E || bank == 0x7F {
            Some((addr & 0x1FFFF) as usize)
        } else if bank & 0x40 == 0 && a < 0x2000 {
            Some(a as usize)
        } else {
            None
        }
    }

    /// Lecture de `n` octets de code à la suite : le temps de chacun, le dernier reste sur le bus.
    pub fn fetch(&mut self, first: u32, n: u32) {
        let a = first & 0xFFFF;
        // Même vitesse pour tous (cartouche ou mémoire), sans passer de repère de la ligne : un seul pas.
        if (a >= 0x8000 || first & 0x40_0000 != 0) && a + n <= 0x1_0000 {
            let t = self.speed(first) * n;
            let (h, to) = (self.hpos, self.hpos + t);
            if to < LINE_CYCLES && (h < HBLANK_START) == (to < HBLANK_START) {
                self.tick(t);
                self.open_bus = self.peek(first + n - 1);
                return;
            }
        }
        for i in 0..n {
            let a = (first & 0xFF_0000) | (first.wrapping_add(i) & 0xFFFF);
            let s = self.speed(a);
            self.tick(s);
            self.open_bus = self.peek(a);
        }
    }

    /// Lecture sans effet sur le temps (DMA, recompilateur).
    pub fn peek(&mut self, addr: u32) -> u8 {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank == 0x7E || bank == 0x7F {
            return self.wram[(addr & 0x1FFFF) as usize];
        }
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x1FFF => return self.wram[a as usize],
                0x2100..=0x21FF => return self.read_b(a as u8),
                0x4000..=0x43FF => return self.read_cpu_reg(a),
                0x4800..=0x4807 if self.sdd1.is_some() => {
                    let s = self.sdd1.as_ref().unwrap();
                    return match a & 7 {
                        0 => s.enable,
                        1 => s.pending,
                        4..=7 => s.mmc[a as usize & 3],
                        _ => 0,
                    };
                }
                0x2200..=0x23FF if self.sa1.is_some() => return self.sa1_reg_read(a),
                0x3000..=0x37FF if self.sa1.is_some() => return self.sa1.as_ref().unwrap().iram[a as usize & 0x7FF],
                0xFFEA..=0xFFEF if bank == 0 && self.sa1.is_some() => {
                    if let Some(v) = self.sa1_vector(a) {
                        return v;
                    }
                }
                _ => {}
            }
        }
        if let Some(o) = self.sram_offset(bank, a) {
            return match &self.sa1 {
                Some(s) if s.cc1 => self.cc1_read(o),
                _ => self.sram[o],
            };
        }
        match self.rom_offset(bank, a) {
            Some(o) => self.rom[o],
            None => self.open_bus,
        }
    }

    pub fn poke(&mut self, addr: u32, v: u8) {
        let bank = (addr >> 16) as u8;
        let a = addr as u16;
        if bank == 0x7E || bank == 0x7F {
            self.wram_set((addr & 0x1FFFF) as usize, v);
            return;
        }
        if bank & 0x40 == 0 {
            match a {
                0x0000..=0x1FFF => {
                    self.wram_set(a as usize, v);
                    return;
                }
                0x2100..=0x21FF => {
                    self.write_b(a as u8, v);
                    return;
                }
                0x4000..=0x43FF => {
                    self.write_cpu_reg(a, v);
                    return;
                }
                0x4800..=0x4807 if self.sdd1.is_some() => {
                    let s = self.sdd1.as_mut().unwrap();
                    match a & 7 {
                        0 => s.enable = v,
                        1 => s.pending = v,
                        4..=7 => s.mmc[a as usize & 3] = v & 0x7F,
                        _ => {}
                    }
                    return;
                }
                0x2200..=0x23FF if self.sa1.is_some() => return self.sa1_reg_write(a, v),
                0x3000..=0x37FF if self.sa1.is_some() => return self.iram_write(a as usize & 0x7FF, v, false),
                _ => {}
            }
        }
        if let Some(o) = self.sram_offset(bank, a) {
            if self.sa1.is_some() {
                return self.bw_write(o, v, false);
            }
            self.sram[o] = v;
            self.sram_dirty = true;
            self.code_dirty |= self.sram_code;
        }
    }

    /// Registres du bus B (0x2100-0x21FF) : vidéo, son, mémoire de travail.
    fn read_b(&mut self, r: u8) -> u8 {
        match r {
            0x34..=0x3F => {
                let (h, v) = (self.hpos / 4, self.vpos);
                self.ppu.read(r, h as u16, v as u16)
            }
            0x40..=0x7F => self.apu.cpu_read(r & 3),
            0x80 => {
                let v = self.wram[self.wram_addr as usize];
                self.wram_addr = (self.wram_addr + 1) & 0x1FFFF;
                v
            }
            _ => self.open_bus,
        }
    }

    fn write_b(&mut self, r: u8, v: u8) {
        // Mise au point : RCN_SNES_TRACE=<registre du bus B en hexadécimal> note chaque écriture.
        static TRACE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
        if let Some(t) = *TRACE.get_or_init(|| std::env::var("RCN_SNES_TRACE").ok().and_then(|v| u8::from_str_radix(&v, 16).ok())) {
            if t == r {
                eprintln!("[{}] ligne {} point {} : 21{r:02X} = {v:02X}", self.clock / (LINE_CYCLES as u64 * self.lines() as u64), self.vpos, self.hpos);
            }
        }
        match r {
            0x00..=0x33 => self.ppu.write(r, v),
            0x40..=0x7F => self.apu.cpu_write(r & 3, v),
            0x80 => {
                self.wram_set(self.wram_addr as usize, v);
                self.wram_addr = (self.wram_addr + 1) & 0x1FFFF;
            }
            0x81 => self.wram_addr = (self.wram_addr & 0x1FF00) | v as u32,
            0x82 => self.wram_addr = (self.wram_addr & 0x100FF) | ((v as u32) << 8),
            0x83 => self.wram_addr = (self.wram_addr & 0x0FFFF) | (((v & 1) as u32) << 16),
            _ => {}
        }
    }

    fn read_cpu_reg(&mut self, a: u16) -> u8 {
        match a {
            0x4016 => {
                let bit = (self.joy_serial[0] >> 15) as u8;
                self.joy_serial[0] = (self.joy_serial[0] << 1) | 1;
                (self.open_bus & 0xFC) | bit
            }
            0x4017 => {
                let bit = (self.joy_serial[1] >> 15) as u8;
                self.joy_serial[1] = (self.joy_serial[1] << 1) | 1;
                (self.open_bus & 0xE0) | 0x1C | bit
            }
            0x4210 => {
                let v = ((self.nmi_flag as u8) << 7) | 0x02 | (self.open_bus & 0x70);
                self.nmi_flag = false;
                v
            }
            0x4211 => {
                let v = ((self.irq_flag as u8) << 7) | (self.open_bus & 0x7F);
                self.irq_flag = false;
                v
            }
            0x4212 => {
                let vis = if self.ppu.overscan { 240 } else { 225 };
                let vblank = self.vpos >= vis;
                let hblank = self.hpos < 4 || self.hpos >= HBLANK_START;
                let auto = vblank && self.vpos < vis + 3 && self.nmitimen & 1 != 0;
                ((vblank as u8) << 7) | ((hblank as u8) << 6) | auto as u8 | (self.open_bus & 0x3E)
            }
            0x4213 => self.wrio,
            0x4214 => self.rddiv as u8,
            0x4215 => (self.rddiv >> 8) as u8,
            0x4216 => self.rdmpy as u8,
            0x4217 => (self.rdmpy >> 8) as u8,
            0x4218..=0x421F => {
                let i = ((a - 0x4218) / 2) as usize;
                let w = self.joy_auto[i];
                if a & 1 == 0 {
                    w as u8
                } else {
                    (w >> 8) as u8
                }
            }
            0x4300..=0x437F => {
                let d = &self.dma[((a >> 4) & 7) as usize];
                match a & 0x0F {
                    0 => d.ctrl,
                    1 => d.dest,
                    2 => d.src as u8,
                    3 => (d.src >> 8) as u8,
                    4 => d.src_bank,
                    5 => d.size as u8,
                    6 => (d.size >> 8) as u8,
                    7 => d.ind_bank,
                    8 => d.table as u8,
                    9 => (d.table >> 8) as u8,
                    0xA => d.line,
                    _ => d.unused,
                }
            }
            _ => self.open_bus,
        }
    }

    fn write_cpu_reg(&mut self, a: u16, v: u8) {
        match a {
            0x4016 => {
                let latch = v & 1 != 0;
                if latch {
                    self.joy_serial = [joypad_word(self.buttons[0]), joypad_word(self.buttons[1])];
                }
                self.joy_latch = latch;
            }
            0x4200 => {
                // NMI activée pendant la VBlank, drapeau levé : interruption tout de suite.
                if v & 0x80 != 0 && self.nmitimen & 0x80 == 0 && self.nmi_flag {
                    self.nmi_pending = true;
                }
                self.nmitimen = v;
                if v & 0x30 == 0 {
                    self.irq_flag = false;
                }
                self.sync = true;
            }
            0x4201 => self.wrio = v,
            0x4202 => self.wrmpya = v,
            0x4203 => self.rdmpy = self.wrmpya as u16 * v as u16,
            0x4204 => self.wrdiv = (self.wrdiv & 0xFF00) | v as u16,
            0x4205 => self.wrdiv = (self.wrdiv & 0x00FF) | ((v as u16) << 8),
            0x4206 => {
                if v == 0 {
                    self.rddiv = 0xFFFF;
                    self.rdmpy = self.wrdiv;
                } else {
                    self.rddiv = self.wrdiv / v as u16;
                    self.rdmpy = self.wrdiv % v as u16;
                }
            }
            0x4207 => self.htime = (self.htime & 0x100) | v as u16,
            0x4208 => self.htime = (self.htime & 0xFF) | (((v & 1) as u16) << 8),
            0x4209 => self.vtime = (self.vtime & 0x100) | v as u16,
            0x420A => self.vtime = (self.vtime & 0xFF) | (((v & 1) as u16) << 8),
            0x420B => self.run_dma(v),
            0x420C => self.hdmaen = v,
            0x420D => self.fastrom = v & 1 != 0,
            0x4300..=0x437F => {
                let d = &mut self.dma[((a >> 4) & 7) as usize];
                match a & 0x0F {
                    0 => d.ctrl = v,
                    1 => d.dest = v,
                    2 => d.src = (d.src & 0xFF00) | v as u16,
                    3 => d.src = (d.src & 0x00FF) | ((v as u16) << 8),
                    4 => d.src_bank = v,
                    5 => d.size = (d.size & 0xFF00) | v as u16,
                    6 => d.size = (d.size & 0x00FF) | ((v as u16) << 8),
                    7 => d.ind_bank = v,
                    8 => d.table = (d.table & 0xFF00) | v as u16,
                    9 => d.table = (d.table & 0x00FF) | ((v as u16) << 8),
                    0xA => d.line = v,
                    _ => d.unused = v,
                }
            }
            _ => {}
        }
    }

    /// Décalages du bus B selon le mode de transfert (0 à 7).
    fn b_offset(mode: u8, i: u32) -> u8 {
        match mode & 7 {
            0 | 2 | 6 => 0,
            1 => (i & 1) as u8,
            3 | 7 => ((i >> 1) & 1) as u8,
            4 => (i & 3) as u8,
            _ => (i & 1) as u8,
        }
    }

    fn run_dma(&mut self, channels: u8) {
        for c in 0..8 {
            if channels & (1 << c) == 0 {
                continue;
            }
            self.tick(8);
            let mut i: u32 = 0;
            // S-DD1 : la source est une image compressée, décompressée pour ce transfert seulement.
            let mut packed = Vec::new();
            if self.sdd1.as_ref().is_some_and(|s| s.pending & s.enable & (1 << c) != 0) {
                self.sdd1.as_mut().unwrap().pending &= !(1 << c);
                let d = &self.dma[c];
                if d.ctrl & 0x80 == 0 {
                    if let Some(o) = self.rom_offset(d.src_bank, d.src) {
                        let n = if d.size == 0 { 0x10000 } else { d.size as usize };
                        packed = crate::snes::sdd1::decompress(&self.rom, o, n);
                    }
                }
            }
            loop {
                let d = self.dma[c].clone();
                let b = 0x2100 | d.dest.wrapping_add(Self::b_offset(d.ctrl, i)) as u32;
                let a = ((d.src_bank as u32) << 16) | d.src as u32;
                if let Some(&v) = packed.get(i as usize) {
                    self.poke(b, v);
                } else if d.ctrl & 0x80 == 0 {
                    let v = self.peek(a);
                    self.poke(b, v);
                } else {
                    let v = self.peek(b);
                    self.poke(a, v);
                }
                self.tick(8);
                let step = d.ctrl & 0x18;
                let d = &mut self.dma[c];
                if step == 0x00 {
                    d.src = d.src.wrapping_add(1);
                } else if step == 0x10 {
                    d.src = d.src.wrapping_sub(1);
                }
                d.size = d.size.wrapping_sub(1);
                i += 1;
                if d.size == 0 {
                    break;
                }
            }
        }
    }

    // --- HDMA ---

    fn hdma_init(&mut self) {
        for c in 0..8 {
            let d = &mut self.dma[c];
            d.do_transfer = false;
            d.terminated = false;
            if self.hdmaen & (1 << c) == 0 {
                continue;
            }
            d.table = d.src;
            d.line = 0;
        }
        for c in 0..8 {
            if self.hdmaen & (1 << c) != 0 {
                self.hdma_load_line(c);
            }
        }
    }

    fn hdma_load_line(&mut self, c: usize) {
        let d = self.dma[c].clone();
        let a = ((d.src_bank as u32) << 16) | d.table as u32;
        let line = self.peek(a);
        let mut d = d;
        d.table = d.table.wrapping_add(1);
        if line == 0 {
            d.terminated = true;
        } else {
            d.line = line;
            d.do_transfer = true;
            if d.ctrl & 0x40 != 0 {
                let lo = self.peek(((d.src_bank as u32) << 16) | d.table as u32) as u16;
                let hi = self.peek(((d.src_bank as u32) << 16) | d.table.wrapping_add(1) as u32) as u16;
                d.size = lo | (hi << 8);
                d.table = d.table.wrapping_add(2);
            }
        }
        self.dma[c] = d;
    }

    fn hdma_run(&mut self) {
        for c in 0..8 {
            if self.hdmaen & (1 << c) == 0 || self.dma[c].terminated {
                continue;
            }
            if self.dma[c].do_transfer {
                let d = self.dma[c].clone();
                let count = match d.ctrl & 7 {
                    0 => 1,
                    1 | 2 | 6 => 2,
                    _ => 4,
                };
                for i in 0..count {
                    let b = 0x2100 | d.dest.wrapping_add(Self::b_offset(d.ctrl, i)) as u32;
                    let a = if d.ctrl & 0x40 != 0 {
                        ((d.ind_bank as u32) << 16) | self.dma[c].size as u32
                    } else {
                        ((d.src_bank as u32) << 16) | self.dma[c].table as u32
                    };
                    let v = self.peek(a);
                    self.poke(b, v);
                    if d.ctrl & 0x40 != 0 {
                        self.dma[c].size = self.dma[c].size.wrapping_add(1);
                    } else {
                        self.dma[c].table = self.dma[c].table.wrapping_add(1);
                    }
                }
            }
            let d = &mut self.dma[c];
            d.line = d.line.wrapping_sub(1);
            d.do_transfer = d.line & 0x80 != 0;
            if d.line & 0x7F == 0 {
                self.hdma_load_line(c);
            }
        }
    }

    /// Le temps avance de `cycles` : lignes, rendu, HDMA, VBlank, NMI, IRQ, son.
    pub fn tick(&mut self, cycles: u32) {
        self.clock += cycles as u64;
        self.apu.pending += cycles as u64;
        let old = self.hpos;
        self.hpos += cycles;
        // Minuterie H (seule, ou avec V) : IRQ quand le point HTIME de la ligne est franchi.
        if self.nmitimen & 0x10 != 0 {
            let target = self.htime as u32 * 4;
            let v_ok = self.nmitimen & 0x20 == 0 || self.vpos == self.vtime as u32;
            if v_ok && old <= target && target < self.hpos {
                self.irq_flag = true;
                self.sync = true;
            }
        }
        if old < HBLANK_START && self.hpos >= HBLANK_START {
            let vis = if self.ppu.overscan { 240 } else { 225 };
            if self.vpos >= 1 && self.vpos < vis {
                self.ppu.render_line(self.vpos as u16);
                self.hdma_run();
            }
        }
        if self.hpos >= LINE_CYCLES {
            self.hpos -= LINE_CYCLES;
            self.vpos += 1;
            if self.vpos >= self.lines() {
                self.vpos = 0;
            }
            // Minuterie V seule : IRQ au début de la ligne VTIME.
            if self.nmitimen & 0x30 == 0x20 && self.vpos == self.vtime as u32 {
                self.irq_flag = true;
                self.sync = true;
            }
            let vis = if self.ppu.overscan { 240 } else { 225 };
            if self.vpos == vis {
                // VBlank : NMI, lecture automatique des manettes, image terminée.
                self.nmi_flag = true;
                if self.nmitimen & 0x80 != 0 {
                    self.nmi_pending = true;
                    self.sync = true;
                }
                self.sync = true;
                if self.nmitimen & 1 != 0 {
                    self.joy_auto[0] = joypad_word(self.buttons[0]);
                    self.joy_auto[1] = joypad_word(self.buttons[1]);
                }
                self.ppu.vblank_start();
                self.frame_ready = true;
            }
            if self.vpos == 0 {
                self.nmi_flag = false;
                self.ppu.frame_start();
                self.hdma_init();
            }
        }
    }

    pub fn set_buttons(&mut self, b: u32) {
        self.buttons[0] = (b & 0xFFF) as u16;
    }
}

impl Bus65 for Bus {
    #[inline]
    fn read(&mut self, addr: u32) -> u8 {
        let s = self.speed(addr);
        self.tick(s);
        let v = self.peek(addr);
        self.open_bus = v;
        v
    }
    #[inline]
    fn write(&mut self, addr: u32, v: u8) {
        let s = self.speed(addr);
        self.tick(s);
        self.open_bus = v;
        self.poke(addr, v);
    }
    #[inline]
    fn idle(&mut self) {
        self.tick(6);
    }
}

/// Organisation de la cartouche d'après l'en-tête le plus plausible : (organisation, position de l'en-tête).
fn detect(rom: &[u8]) -> (Mapping, usize) {
    let score = |h: usize, lo: bool| -> i32 {
        if h + 0x40 > rom.len() {
            return -100;
        }
        let mut s = 0;
        let mode = rom[h + 0x15];
        if lo && (mode & 0xEF == 0x20 || mode == 0x23) || !lo && mode & 0xEF == 0x21 {
            s += 4;
        }
        let chk = u16::from_le_bytes([rom[h + 0x1E], rom[h + 0x1F]]);
        let inv = u16::from_le_bytes([rom[h + 0x1C], rom[h + 0x1D]]);
        if chk ^ inv == 0xFFFF {
            s += 4;
        }
        let reset = u16::from_le_bytes([rom[h + 0x3C], rom[h + 0x3D]]);
        if reset >= 0x8000 {
            s += 2;
        }
        if rom[h..h + 21].iter().all(|&c| (0x20..0x7F).contains(&c)) {
            s += 2;
        }
        s
    };
    let lo = score(0x7FC0, true);
    let hi = score(0xFFC0, false);
    if hi > lo {
        (Mapping::HiRom, 0xFFC0)
    } else {
        (Mapping::LoRom, 0x7FC0)
    }
}
