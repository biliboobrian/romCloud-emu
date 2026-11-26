//! Bus mémoire du Game Boy : cartouche (contrôleurs MBC1, MBC2, MBC3, MBC5), mémoire de travail,
//! registres d'entrées-sorties, minuterie, manette, DMA ; et ce qu'ajoute le Game Boy Color (banques de
//! mémoire, double vitesse, HDMA).
use std::sync::Arc;

use super::apu::Apu;
use super::ppu::Ppu;

pub const INT_VBLANK: u8 = 0x01;
pub const INT_STAT: u8 = 0x02;
pub const INT_TIMER: u8 = 0x04;
pub const INT_SERIAL: u8 = 0x08;
pub const INT_JOYPAD: u8 = 0x10;

/// Boutons (masque des boutons enfoncés) : A, B, Select, Start, droite, gauche, haut, bas.
pub const BTN_A: u8 = 0x01;
pub const BTN_B: u8 = 0x02;
pub const BTN_SELECT: u8 = 0x04;
pub const BTN_START: u8 = 0x08;
pub const BTN_RIGHT: u8 = 0x10;
pub const BTN_LEFT: u8 = 0x20;
pub const BTN_UP: u8 = 0x40;
pub const BTN_DOWN: u8 = 0x80;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MbcKind {
    None,
    Mbc1,
    Mbc2,
    Mbc3,
    Mbc5,
}

#[derive(Clone)]
pub struct Mbc {
    pub kind: MbcKind,
    pub rom_bank: u16,
    pub ram_bank: u8,
    /// MBC1 : 2 bits hauts (banque de mémoire vive, ou bits 5-6 de la banque de mémoire morte).
    pub upper: u8,
    pub mode: u8,
    pub ram_enabled: bool,
    /// MBC3 : horloge (secondes, minutes, heures, jour bas, jour haut) et sa copie figée.
    pub rtc: [u8; 5],
    pub rtc_latched: [u8; 5],
    pub latch_prev: u8,
}

#[derive(Clone, Default)]
pub struct Timer {
    /// Compteur interne (DIV en est l'octet haut), en cycles de 4,19 MHz.
    pub div: u32,
    pub tima: u8,
    pub tma: u8,
    pub tac: u8,
}

impl Timer {
    /// Avance de `cycles` : TIMA compte les fronts descendants du bit du diviseur choisi par TAC.
    fn tick(&mut self, cycles: u32, iflag: &mut u8) {
        let old = self.div;
        self.div = self.div.wrapping_add(cycles);
        if self.tac & 4 == 0 {
            return;
        }
        let shift = match self.tac & 3 {
            0 => 10,
            1 => 4,
            2 => 6,
            _ => 8,
        };
        let edges = (self.div >> shift).wrapping_sub(old >> shift);
        for _ in 0..edges {
            let (v, over) = self.tima.overflowing_add(1);
            if over {
                self.tima = self.tma;
                *iflag |= INT_TIMER;
            } else {
                self.tima = v;
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct Hdma {
    pub src: u16,
    pub dst: u16,
    /// Copie pendant les HBlank en cours : blocs de 16 octets restants.
    pub hblank_left: u16,
    pub active: bool,
}

#[derive(Clone)]
pub struct Bus {
    pub rom: Arc<Vec<u8>>,
    pub mbc: Mbc,
    pub eram: Vec<u8>,
    pub battery: bool,
    /// Mémoire vive de la cartouche modifiée depuis la dernière sauvegarde.
    pub eram_dirty: bool,
    pub wram: Vec<u8>,
    pub wram_bank: usize,
    /// Adresses 0x8000-0xFFFF qui portent du code traduit ; une écriture dessus l'invalide.
    pub code_map: Vec<u8>,
    pub code_dirty: bool,
    pub hram: [u8; 127],
    pub ie: u8,
    pub iflag: u8,
    pub ppu: Ppu,
    pub apu: Apu,
    pub timer: Timer,
    pub joyp_select: u8,
    pub buttons: u8,
    pub cgb: bool,
    pub double_speed: bool,
    pub key1_prepare: bool,
    pub sb: u8,
    pub sc: u8,
    /// Octets envoyés par le port série (sortie des programmes de test).
    pub serial_out: Vec<u8>,
    pub hdma: Hdma,
}

/// Case du repère de code d'une adresse de 0x8000-0xFFFF (la copie 0xE000-0xFDFF ramenée à 0xC000).
pub fn code_index(addr: u16) -> usize {
    let a = if (0xE000..=0xFDFF).contains(&addr) { addr - 0x2000 } else { addr };
    a as usize - 0x8000
}

impl Bus {
    pub fn new(rom: Arc<Vec<u8>>, cgb: bool) -> Bus {
        let kind = match rom.get(0x147).copied().unwrap_or(0) {
            0x01..=0x03 => MbcKind::Mbc1,
            0x05 | 0x06 => MbcKind::Mbc2,
            0x0F..=0x13 => MbcKind::Mbc3,
            0x19..=0x1E => MbcKind::Mbc5,
            _ => MbcKind::None,
        };
        let battery = matches!(rom.get(0x147).copied().unwrap_or(0), 0x03 | 0x06 | 0x09 | 0x0D | 0x0F | 0x10 | 0x13 | 0x1B | 0x1E | 0x22 | 0xFF);
        let ram_size = match kind {
            MbcKind::Mbc2 => 512,
            _ => match rom.get(0x149).copied().unwrap_or(0) {
                1 => 2 * 1024,
                2 => 8 * 1024,
                3 => 32 * 1024,
                4 => 128 * 1024,
                5 => 64 * 1024,
                _ => 0,
            },
        };
        Bus {
            rom,
            mbc: Mbc { kind, rom_bank: 1, ram_bank: 0, upper: 0, mode: 0, ram_enabled: false, rtc: [0; 5], rtc_latched: [0; 5], latch_prev: 0xFF },
            eram: vec![0; ram_size],
            battery,
            eram_dirty: false,
            wram: vec![0; 0x8000],
            wram_bank: 1,
            code_map: vec![0; 0x8000],
            code_dirty: false,
            hram: [0; 127],
            ie: 0,
            iflag: 0xE1,
            ppu: Ppu::new(cgb),
            apu: Apu::new(),
            timer: Timer { div: 0xABCC, ..Default::default() },
            joyp_select: 0x30,
            buttons: 0,
            cgb,
            double_speed: false,
            key1_prepare: false,
            sb: 0,
            sc: 0,
            serial_out: Vec::new(),
            hdma: Hdma::default(),
        }
    }

    /// Banque de la mémoire morte vue en 0x0000-0x3FFF (MBC1 en mode 1 : bits hauts).
    #[inline]
    pub fn rom_bank_low(&self) -> usize {
        if self.mbc.kind == MbcKind::Mbc1 && self.mbc.mode == 1 {
            ((self.mbc.upper as usize) << 5) % self.rom_banks()
        } else {
            0
        }
    }

    /// Banque de la mémoire morte vue en 0x4000-0x7FFF.
    #[inline]
    pub fn rom_bank_high(&self) -> usize {
        let bank = match self.mbc.kind {
            MbcKind::None => 1,
            MbcKind::Mbc1 => {
                let low = (self.mbc.rom_bank & 0x1F) as usize;
                let low = if low == 0 { 1 } else { low };
                ((self.mbc.upper as usize) << 5) | low
            }
            MbcKind::Mbc2 | MbcKind::Mbc3 => {
                let b = self.mbc.rom_bank as usize;
                if b == 0 {
                    1
                } else {
                    b
                }
            }
            MbcKind::Mbc5 => self.mbc.rom_bank as usize,
        };
        bank % self.rom_banks()
    }

    #[inline]
    pub fn rom_banks(&self) -> usize {
        (self.rom.len() / 0x4000).max(2)
    }

    fn rom_byte(&self, offset: usize) -> u8 {
        self.rom.get(offset % self.rom.len().max(1)).copied().unwrap_or(0xFF)
    }

    fn eram_index(&self, addr: u16) -> Option<usize> {
        if !self.mbc.ram_enabled || self.eram.is_empty() {
            return None;
        }
        let a = (addr - 0xA000) as usize;
        let index = match self.mbc.kind {
            MbcKind::Mbc1 => {
                let bank = if self.mbc.mode == 1 { self.mbc.upper as usize } else { 0 };
                bank * 0x2000 + a
            }
            MbcKind::Mbc2 => a & 0x1FF,
            MbcKind::Mbc3 | MbcKind::Mbc5 => (self.mbc.ram_bank as usize & 0x0F) * 0x2000 + a,
            MbcKind::None => a,
        };
        Some(index % self.eram.len())
    }

    pub fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x3FFF => self.rom_byte(self.rom_bank_low() * 0x4000 + addr as usize),
            0x4000..=0x7FFF => self.rom_byte(self.rom_bank_high() * 0x4000 + (addr as usize - 0x4000)),
            0x8000..=0x9FFF => self.ppu.read_vram(addr),
            0xA000..=0xBFFF => {
                if self.mbc.kind == MbcKind::Mbc3 && self.mbc.ram_bank >= 8 {
                    let r = (self.mbc.ram_bank - 8) as usize;
                    return if self.mbc.ram_enabled && r < 5 { self.mbc.rtc_latched[r] } else { 0xFF };
                }
                match self.eram_index(addr) {
                    Some(i) => {
                        let v = self.eram[i];
                        if self.mbc.kind == MbcKind::Mbc2 {
                            v | 0xF0
                        } else {
                            v
                        }
                    }
                    None => 0xFF,
                }
            }
            0xC000..=0xCFFF => self.wram[addr as usize - 0xC000],
            0xD000..=0xDFFF => self.wram[self.wram_bank * 0x1000 + addr as usize - 0xD000],
            0xE000..=0xFDFF => self.read(addr - 0x2000),
            0xFE00..=0xFE9F => self.ppu.oam[addr as usize - 0xFE00],
            0xFEA0..=0xFEFF => 0x00,
            0xFF00..=0xFF7F => self.read_io(addr),
            0xFF80..=0xFFFE => self.hram[addr as usize - 0xFF80],
            0xFFFF => self.ie,
        }
    }

    /// Écriture ; vrai si le code traduit doit s'arrêter : banque de mémoire morte changée, ou code
    /// traduit depuis la mémoire vive réécrit.
    pub fn write(&mut self, addr: u16, v: u8) -> bool {
        let stop = self.write_inner(addr, v);
        if addr >= 0x8000 && self.code_map[code_index(addr)] != 0 {
            self.code_dirty = true;
            return true;
        }
        stop
    }

    /// Octet de code pour le recompilateur (mémoire vive, cartouche), sans effet ; 0xFF sur les registres.
    pub fn code_byte(&mut self, addr: u16) -> u8 {
        match addr {
            0xFF00..=0xFF7F | 0xFFFF => 0xFF,
            _ => self.read(addr),
        }
    }

    fn write_inner(&mut self, addr: u16, v: u8) -> bool {
        match addr {
            0x0000..=0x7FFF => {
                self.write_mbc(addr, v);
                return true;
            }
            0x8000..=0x9FFF => self.ppu.write_vram(addr, v),
            0xA000..=0xBFFF => {
                if self.mbc.kind == MbcKind::Mbc3 && self.mbc.ram_bank >= 8 {
                    let r = (self.mbc.ram_bank - 8) as usize;
                    if self.mbc.ram_enabled && r < 5 {
                        self.mbc.rtc[r] = v;
                    }
                } else if let Some(i) = self.eram_index(addr) {
                    self.eram[i] = if self.mbc.kind == MbcKind::Mbc2 { v & 0x0F } else { v };
                    self.eram_dirty = true;
                }
            }
            0xC000..=0xCFFF => self.wram[addr as usize - 0xC000] = v,
            0xD000..=0xDFFF => self.wram[self.wram_bank * 0x1000 + addr as usize - 0xD000] = v,
            0xE000..=0xFDFF => return self.write_inner(addr - 0x2000, v),
            0xFE00..=0xFE9F => self.ppu.oam[addr as usize - 0xFE00] = v,
            0xFEA0..=0xFEFF => {}
            0xFF00..=0xFF7F => self.write_io(addr, v),
            0xFF80..=0xFFFE => self.hram[addr as usize - 0xFF80] = v,
            0xFFFF => self.ie = v,
        }
        false
    }

    fn write_mbc(&mut self, addr: u16, v: u8) {
        let m = &mut self.mbc;
        match m.kind {
            MbcKind::None => {}
            MbcKind::Mbc1 => match addr {
                0x0000..=0x1FFF => m.ram_enabled = v & 0x0F == 0x0A,
                0x2000..=0x3FFF => m.rom_bank = (v & 0x1F) as u16,
                0x4000..=0x5FFF => m.upper = v & 3,
                _ => m.mode = v & 1,
            },
            MbcKind::Mbc2 => {
                if addr < 0x4000 {
                    if addr & 0x100 == 0 {
                        m.ram_enabled = v & 0x0F == 0x0A;
                    } else {
                        m.rom_bank = (v & 0x0F) as u16;
                    }
                }
            }
            MbcKind::Mbc3 => match addr {
                0x0000..=0x1FFF => m.ram_enabled = v & 0x0F == 0x0A,
                0x2000..=0x3FFF => m.rom_bank = (v & 0x7F) as u16,
                0x4000..=0x5FFF => m.ram_bank = v,
                _ => {
                    if m.latch_prev == 0 && v == 1 {
                        m.rtc_latched = m.rtc;
                    }
                    m.latch_prev = v;
                }
            },
            MbcKind::Mbc5 => match addr {
                0x0000..=0x1FFF => m.ram_enabled = v & 0x0F == 0x0A,
                0x2000..=0x2FFF => m.rom_bank = (m.rom_bank & 0x100) | v as u16,
                0x3000..=0x3FFF => m.rom_bank = (m.rom_bank & 0xFF) | ((v as u16 & 1) << 8),
                0x4000..=0x5FFF => m.ram_bank = v & 0x0F,
                _ => {}
            },
        }
    }

    fn read_io(&mut self, addr: u16) -> u8 {
        match addr {
            0xFF00 => {
                let mut low = 0x0F;
                if self.joyp_select & 0x10 == 0 {
                    low &= !(self.buttons >> 4) & 0x0F;
                }
                if self.joyp_select & 0x20 == 0 {
                    low &= !self.buttons & 0x0F;
                }
                0xC0 | (self.joyp_select & 0x30) | low
            }
            0xFF01 => self.sb,
            0xFF02 => self.sc | 0x7E,
            0xFF04 => (self.timer.div >> 8) as u8,
            0xFF05 => self.timer.tima,
            0xFF06 => self.timer.tma,
            0xFF07 => self.timer.tac | 0xF8,
            0xFF0F => self.iflag | 0xE0,
            0xFF10..=0xFF3F => self.apu.read(addr),
            0xFF4D if self.cgb => (if self.double_speed { 0x80 } else { 0 }) | (self.key1_prepare as u8) | 0x7E,
            0xFF4F if self.cgb => self.ppu.vram_bank as u8 | 0xFE,
            0xFF55 if self.cgb => {
                if self.hdma.active {
                    (self.hdma.hblank_left.saturating_sub(1) & 0x7F) as u8
                } else {
                    0xFF
                }
            }
            0xFF70 if self.cgb => self.wram_bank as u8 | 0xF8,
            0xFF40..=0xFF4B | 0xFF68..=0xFF6B => self.ppu.read_reg(addr),
            _ => 0xFF,
        }
    }

    fn write_io(&mut self, addr: u16, v: u8) {
        match addr {
            0xFF00 => self.joyp_select = v & 0x30,
            0xFF01 => self.sb = v,
            0xFF02 => {
                self.sc = v;
                // Pas de partenaire : l'envoi (horloge interne) se termine aussitôt et reçoit 0xFF.
                if v & 0x81 == 0x81 {
                    self.serial_out.push(self.sb);
                    self.sb = 0xFF;
                    self.sc &= 0x7F;
                    self.iflag |= INT_SERIAL;
                }
            }
            0xFF04 => self.timer.div = 0,
            0xFF05 => self.timer.tima = v,
            0xFF06 => self.timer.tma = v,
            0xFF07 => self.timer.tac = v & 7,
            0xFF0F => self.iflag = v & 0x1F,
            0xFF10..=0xFF3F => self.apu.write(addr, v),
            0xFF46 => {
                // DMA vers l'OAM : copie immédiate des 160 octets.
                let src = (v as u16) << 8;
                for i in 0..0xA0u16 {
                    let b = self.read(src.wrapping_add(i));
                    self.ppu.oam[i as usize] = b;
                }
                self.ppu.dma = v;
            }
            0xFF4D if self.cgb => self.key1_prepare = v & 1 != 0,
            0xFF4F if self.cgb => self.ppu.vram_bank = (v & 1) as usize,
            0xFF51 if self.cgb => self.hdma.src = (self.hdma.src & 0x00FF) | ((v as u16) << 8),
            0xFF52 if self.cgb => self.hdma.src = (self.hdma.src & 0xFF00) | (v & 0xF0) as u16,
            0xFF53 if self.cgb => self.hdma.dst = (self.hdma.dst & 0x00FF) | (((v & 0x1F) as u16) << 8),
            0xFF54 if self.cgb => self.hdma.dst = (self.hdma.dst & 0xFF00) | (v & 0xF0) as u16,
            0xFF55 if self.cgb => {
                let blocks = (v & 0x7F) as u16 + 1;
                if self.hdma.active && v & 0x80 == 0 {
                    // Arrêt d'une copie HBlank en cours.
                    self.hdma.active = false;
                } else if v & 0x80 == 0 {
                    // Copie générale, tout de suite.
                    for _ in 0..blocks {
                        self.hdma_block();
                    }
                } else {
                    self.hdma.active = true;
                    self.hdma.hblank_left = blocks;
                }
            }
            0xFF70 if self.cgb => {
                let b = (v & 7) as usize;
                self.wram_bank = if b == 0 { 1 } else { b };
            }
            0xFF40..=0xFF4B | 0xFF68..=0xFF6B => {
                let mut iflag = self.iflag;
                self.ppu.write_reg(addr, v, &mut iflag);
                self.iflag = iflag;
            }
            _ => {}
        }
    }

    /// HDMA : 16 octets de la source vers la mémoire vidéo.
    fn hdma_block(&mut self) {
        for i in 0..16u16 {
            let b = self.read(self.hdma.src.wrapping_add(i));
            self.ppu.write_vram(0x8000 | ((self.hdma.dst.wrapping_add(i)) & 0x1FFF), b);
        }
        self.hdma.src = self.hdma.src.wrapping_add(16);
        self.hdma.dst = self.hdma.dst.wrapping_add(16) & 0x1FFF;
    }

    /// Matériel avancé de `cycles` cycles du processeur (vidéo et son à la moitié en double vitesse).
    pub fn tick(&mut self, cycles: u32) {
        let mut iflag = self.iflag;
        self.timer.tick(cycles, &mut iflag);
        let dots = if self.double_speed { cycles / 2 } else { cycles };
        let hblank = self.ppu.tick(dots, &mut iflag);
        self.iflag = iflag;
        if hblank && self.hdma.active {
            self.hdma_block();
            self.hdma.hblank_left -= 1;
            if self.hdma.hblank_left == 0 {
                self.hdma.active = false;
            }
        }
        self.apu.tick(dots);
    }

    /// Bouton nouvellement enfoncé : interruption de la manette.
    pub fn set_buttons(&mut self, buttons: u8) {
        if buttons & !self.buttons != 0 {
            self.iflag |= INT_JOYPAD;
        }
        self.buttons = buttons;
    }
}
