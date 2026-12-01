//! Matériel hors processeur : mémoire, registres, DMA, minuteries, interruptions, port série, temps.
use super::apu::Apu;
use super::ppu::{Ppu, H};
use super::save::{Kind, Rtc, Save};
use crate::arm::SLOW;

// Arène : mémoires lues en direct par le code traduit (pages de 16 Ko).
pub const VRAM: u32 = 0x4000;
pub const EWRAM: u32 = 0x2_0000;
pub const IWRAM: u32 = 0x6_0000;
pub const ROM: u32 = 0x8_0000;

pub const NEVER: u64 = u64::MAX;
pub const LINE: u64 = 1232;
/// Début du retour de ligne (bit 1 de DISPSTAT, interruption, DMA).
const HBLANK: u64 = 1007;
/// Cycle du premier pixel d'une ligne.
const FIRST: u64 = 46;
const LINES: u16 = 228;

pub const IRQ_VBLANK: u16 = 1;
pub const IRQ_HBLANK: u16 = 2;
pub const IRQ_VCOUNT: u16 = 4;
pub const IRQ_SIO: u16 = 0x80;
pub const IRQ_KEYS: u16 = 0x1000;

/// De la demande d'interruption à son effet sur le processeur.
const IRQ_DELAY: u64 = 3;

#[derive(Default, Clone)]
struct Timer {
    reload: u16,
    ctl: u16,
    /// Valeur à l'instant `base`.
    value: u32,
    base: u64,
    /// Prochain débordement.
    at: u64,
}
impl Timer {
    fn shift(&self) -> u32 {
        [0, 6, 8, 10][self.ctl as usize & 3]
    }
    fn on(&self) -> bool {
        self.ctl & 0x80 != 0
    }
}

#[derive(Default, Clone)]
struct Dma {
    sad: u32,
    dad: u32,
    count: u16,
    ctl: u16,
    src: u32,
    dst: u32,
    left: u32,
    /// Départ demandé.
    at: u64,
    running: bool,
    latch: u32,
}

pub struct Sys {
    arena: Vec<u8>,
    pub base: *mut u8,
    /// Tables de pages : lecture, écriture, écriture 8 bits, code.
    pub maps: [Vec<u32>; 4],
    pub code_map: Vec<u8>,
    rom_len: u32,
    pub ppu: Ppu,
    pub apu: Apu,
    pub save: Save,
    pub rtc: Rtc,
    pub t: u64,
    /// Registres tels qu'écrits.
    raw: [u16; 0x200],
    pub ie: u16,
    pub iff: u16,
    pub ime: bool,
    pub irq_at: u64,
    pub halted: bool,
    pub stopped: bool,
    /// Cycles du réveil après un arrêt.
    pub woken: u64,
    /// Interruptions masquées par le processeur.
    pub masked: bool,
    pub keys: u16,
    dispstat: u16,
    pub vcount: u16,
    line_start: u64,
    in_hblank: bool,
    timers: [Timer; 4],
    dma: [Dma; 4],
    in_dma: bool,
    /// Canal en cours : sa valeur est celle du bus.
    bus_dma: usize,
    /// Le dernier DMA a touché la cartouche ; cycles pris au processeur.
    pub dma_cart: bool,
    /// Cycles du DMA avant son premier accès à la cartouche.
    pub dma_lead: u64,
    dma_start: u64,
    /// Dernière valeur passée sur le bus.
    bus: u32,
    /// Un DMA est passé entre la lecture du code et l'accès en cours.
    pub dma_first: bool,
    pub stolen: u64,
    sio_at: u64,
    pub next: u64,
    pub wait: [[u8; 4]; 256],
    pub wait_dirty: bool,
    pub waitcnt: u16,
    memctl: u32,
    postflg: u8,
    /// Le bloc doit sortir après cette écriture.
    pub stop: bool,
    /// Mots de code lus avant d'être réécrits (adresse, mot), et instructions où ils valent encore.
    pub pipe: Vec<(u32, u32)>,
    pub pipe_left: u32,
    pub dirty_code: Vec<(u32, u32)>,
    pub frame_done: bool,
    // Bus ouvert : instruction en cours, état Thumb, dernière lecture de code du BIOS.
    pub at: u32,
    pub thumb: bool,
    pub bios_latch: u32,
    eeprom_mask: u32,
    log: Option<Vec<u8>>,
    log_on: bool,
    /// Temps passé à dessiner (GBA_PROFILE).
    pub prof: u64,
}

impl Sys {
    pub fn new(rom: &[u8], save: Save, rtc: bool) -> Sys {
        let rom_len = rom.len() as u32;
        let size = (ROM as usize + rom.len()).next_multiple_of(0x4000);
        let mut arena = vec![0u8; size + 64];
        arena[ROM as usize..ROM as usize + rom.len()].copy_from_slice(rom);
        // Après le jeu, la cartouche rend l'adresse du demi-mot.
        for a in (rom.len().next_multiple_of(2)..rom.len().next_multiple_of(0x4000)).step_by(2) {
            let v = (a >> 1) as u16;
            arena[ROM as usize + a..ROM as usize + a + 2].copy_from_slice(&v.to_le_bytes());
        }
        let base = arena.as_mut_ptr();
        let eeprom_mask = if save.kind == Kind::Eeprom { if rom.len() > 0x100_0000 { 0x01FF_FF00 } else { 0x0100_0000 } } else { 0 };
        let mut s = Sys {
            code_map: vec![0; arena.len() / 16 + 64],
            arena,
            base,
            maps: std::array::from_fn(|_| vec![SLOW; 1 << 18]),
            rom_len,
            ppu: Ppu::new(),
            apu: Apu::new(),
            save,
            rtc: Rtc::new(rtc),
            t: 0,
            raw: [0; 0x200],
            ie: 0,
            iff: 0,
            ime: false,
            irq_at: NEVER,
            halted: false,
            stopped: false,
            woken: 0,
            masked: true,
            keys: 0x3FF,
            dispstat: 0,
            vcount: 0,
            line_start: 0,
            in_hblank: false,
            timers: std::array::from_fn(|_| Timer { at: NEVER, ..Timer::default() }),
            dma: std::array::from_fn(|_| Dma { at: NEVER, ..Dma::default() }),
            in_dma: false,
            bus_dma: 4,
            dma_cart: false,
            dma_lead: 0,
            dma_start: 0,
            bus: 0,
            dma_first: false,
            stolen: 0,
            sio_at: NEVER,
            next: 0,
            wait: [[1; 4]; 256],
            wait_dirty: true,
            waitcnt: 0,
            memctl: 0x0D00_0020,
            postflg: 0,
            stop: false,
            pipe: Vec::new(),
            pipe_left: 0,
            dirty_code: Vec::new(),
            frame_done: false,
            at: 0,
            thumb: false,
            bios_latch: 0xE129_F000,
            eeprom_mask,
            log: std::env::var("GBA_LOG").is_ok().then(|| vec![0; 256]),
            log_on: false,
            prof: 0,
        };
        s.ppu.start_line(0);
        s.map();
        s.set_waits();
        s.update();
        s
    }

    fn map(&mut self) {
        for p in 0..1usize << 18 {
            let a = (p as u32) << 14;
            let e = match a >> 24 {
                0 if a < 0x4000 => Some((0, true, false)),
                2 => Some((EWRAM + (a & 0x3_FFFF), false, true)),
                3 => Some((IWRAM + (a & 0x7FFF), false, true)),
                6 => {
                    let o = a & 0x1_FFFF;
                    Some((VRAM + if o >= 0x1_8000 { o - 0x8000 } else { o }, false, false))
                }
                8..=13 if a & 0x1FF_FFFF < self.rom_len.next_multiple_of(0x4000) => Some((ROM + (a & 0x1FF_FFFF), true, false)),
                _ => None,
            };
            let Some((e, ro, bytes)) = e else { continue };
            if a >> 24 == 13 && self.eeprom_mask != 0 && a & 0x100_0000 != 0 && (self.eeprom_mask == 0x100_0000 || a & 0x1FF_C000 == 0x1FF_C000) {
                continue;
            }
            self.maps[3][p] = e;
            if a >> 24 != 0 {
                self.maps[0][p] = e;
            }
            if !ro {
                self.maps[1][p] = e;
                if bytes {
                    self.maps[2][p] = e;
                }
            }
        }
        self.gpio_map();
    }
    /// Modes à image : le miroir des objets (18000 à 1BFFF) ne répond plus.
    fn vram_map(&mut self, bitmap: bool) {
        for k in 0..128u32 {
            let p = ((0x0600_0000 + k * 0x2_0000 + 0x1_8000) >> 14) as usize;
            let e = if bitmap { SLOW } else { VRAM + 0x1_0000 };
            self.maps[0][p] = e;
            self.maps[1][p] = e;
        }
    }
    /// Broches de la cartouche lisibles : la première page du jeu n'est plus lue en direct.
    fn gpio_map(&mut self) {
        for r in [0x0800_0000u32, 0x0A00_0000, 0x0C00_0000] {
            self.maps[0][(r >> 14) as usize] = if self.rtc.present && self.rtc.readable { SLOW } else { ROM };
        }
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY : arène de la machine ; le code traduit n'y écrit pas pendant une routine.
        unsafe { std::slice::from_raw_parts(self.base, self.arena.len()) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY : voir `bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.base, self.arena.len()) }
    }
    fn vram(&self) -> &'static [u8] {
        // SAFETY : l'arène vit autant que la machine ; tranche jamais gardée.
        unsafe { std::slice::from_raw_parts(self.base.add(VRAM as usize), 0x1_8000) }
    }
    #[inline]
    pub fn rd(&self, o: usize, size: u32) -> u32 {
        // SAFETY : positions tirées des tables de pages.
        unsafe {
            let p = self.base.add(o);
            match size {
                1 => *p as u32,
                2 => (p as *const u16).read_unaligned() as u32,
                _ => (p as *const u32).read_unaligned(),
            }
        }
    }
    #[inline]
    fn wr(&mut self, o: usize, size: u32, v: u32) {
        if self.code_map[o >> 4] | self.code_map[(o + size as usize - 1) >> 4] != 0 && !self.in_dma {
            self.keep_pipe(o as u32, size);
        }
        // SAFETY : voir `rd`.
        unsafe {
            let p = self.base.add(o);
            match size {
                1 => *p = v as u8,
                2 => (p as *mut u16).write_unaligned(v as u16),
                _ => (p as *mut u32).write_unaligned(v),
            }
        }
        for g in o >> 4..=(o + size as usize - 1) >> 4 {
            if self.code_map[g] != 0 {
                self.dirty_code.push((o as u32, size));
                self.stop = true;
            }
        }
    }

    /// Code réécrit juste devant l'instruction en cours : le processeur a déjà lu les deux suivantes.
    #[cold]
    fn keep_pipe(&mut self, o: u32, size: u32) {
        let w = if self.thumb { 2 } else { 4 };
        let e = self.maps[3][(self.at >> 14) as usize];
        if e == SLOW {
            return;
        }
        for k in 1..3 {
            let a = e + (self.at & 0x3FFF) + k * w;
            let pc = self.at.wrapping_add(k * w);
            if o < a + w && a < o + size && !self.pipe.iter().any(|p| p.0 == pc) {
                self.pipe.push((pc, self.rd(a as usize, w)));
                self.pipe_left = 3;
            }
        }
    }

    // --- Temps d'attente ---

    fn set_waits(&mut self) {
        let w = self.waitcnt;
        let ns = |v: u16| [5u8, 4, 3, 9][v as usize & 3];
        let mut t = [[1u8; 4]; 256];
        let e = (16 - (self.memctl >> 24 & 15)) as u8;
        t[2] = [e, e, 2 * e, 2 * e];
        t[5] = [1, 1, 2, 2];
        t[6] = [1, 1, 2, 2];
        for (k, s2, s1) in [(0u16, 3, 2), (1, 5, 2), (2, 9, 2)] {
            let _ = s1;
            let n = ns(w >> (2 + 3 * k));
            let s = if w >> (4 + 3 * k) & 1 != 0 { 2 } else { s2 };
            let r = [n, s, n + s, 2 * s];
            t[8 + 2 * k as usize] = r;
            t[9 + 2 * k as usize] = r;
        }
        let s = ns(w);
        t[14] = [s; 4];
        t[15] = [s; 4];
        self.wait = t;
        self.wait_dirty = true;
        self.stop = true;
    }
    pub fn prefetch(&self) -> bool {
        self.waitcnt & 0x4000 != 0
    }

    // --- Lecture ---

    /// Valeur laissée sur le bus par la dernière lecture de code.
    fn open_bus(&self) -> u32 {
        if self.in_dma || self.dma_first {
            return self.bus;
        }
        let pc = self.at;
        let code = |a: u32, size: u32| {
            let e = self.maps[3][(a >> 14) as usize];
            if e == SLOW {
                0
            } else {
                self.rd((e + (a & 0x3FFF)) as usize, size)
            }
        };
        if !self.thumb {
            return code(pc.wrapping_add(8), 4);
        }
        let h = |a: u32| code(a, 2);
        let p = pc.wrapping_add(4);
        match pc >> 24 {
            0 | 7 => {
                if p & 2 == 0 {
                    h(p) | h(p + 2) << 16
                } else {
                    h(p - 2) | h(p) << 16
                }
            }
            3 => {
                if p & 2 == 0 {
                    h(p) | h(p - 2) << 16
                } else {
                    h(p - 2) | h(p) << 16
                }
            }
            _ => h(p) * 0x1_0001,
        }
    }

    /// Lecture ; l'adresse peut être non alignée (elle l'est ici, sauf pour la mémoire de sauvegarde).
    pub fn read(&mut self, a: u32, size: u32) -> u32 {
        let al = a & !(size - 1);
        let e = self.maps[0][(al >> 14) as usize];
        if e != SLOW {
            return self.rd((e + (al & 0x3FFF)) as usize, size);
        }
        let cut = |v: u32| {
            let v = v >> (8 * (al & 3));
            if size == 4 {
                v
            } else {
                v & ((1 << (8 * size)) - 1)
            }
        };
        match a >> 24 {
            0 if a < 0x4000 => {
                if self.at < 0x4000 && !self.in_dma {
                    self.bios_latch = self.rd((self.at + 8 & 0x3FFC) as usize, 4);
                    self.rd(al as usize, size)
                } else if self.in_dma {
                    cut(self.open_bus())
                } else {
                    cut(self.bios_latch)
                }
            }
            4 => self.io(al, size),
            6 => 0,
            5 => {
                let p = |o: u32| self.ppu.pal[(o >> 1 & 511) as usize] as u32;
                match size {
                    1 => p(al) >> (8 * (al & 1)) & 0xFF,
                    2 => p(al),
                    _ => p(al) | p(al + 2) << 16,
                }
            }
            7 => {
                let p = |o: u32| self.ppu.oam[(o >> 1 & 511) as usize] as u32;
                match size {
                    1 => p(al) >> (8 * (al & 1)) & 0xFF,
                    2 => p(al),
                    _ => p(al) | p(al + 2) << 16,
                }
            }
            8..=13 => {
                if self.is_eeprom(a) {
                    return self.save.eeprom_read(self.t);
                }
                let o = al & 0x1FF_FFFF;
                if self.rtc.present && self.rtc.readable && (0xC4..0xCA).contains(&o) {
                    let v = self.rtc.read(o & !1) as u32;
                    return match size {
                        1 => v >> (8 * (al & 1)) & 0xFF,
                        2 => v,
                        _ => v | (self.rtc.read((o & !1) + 2) as u32) << 16,
                    };
                }
                if o < self.rom_len.next_multiple_of(0x4000) {
                    return self.rd((ROM + o) as usize, size);
                }
                let h = o >> 1 & 0xFFFF;
                match size {
                    1 => h >> (8 * (o & 1)) & 0xFF,
                    2 => h,
                    _ => h | (h + 1 & 0xFFFF) << 16,
                }
            }
            14 | 15 => {
                let v = self.save.read(a) as u32;
                match size {
                    1 => v,
                    2 => v * 0x101,
                    _ => v * 0x0101_0101,
                }
            }
            _ => cut(self.open_bus()),
        }
    }
    fn is_eeprom(&self, a: u32) -> bool {
        self.eeprom_mask != 0 && a >> 24 == 13 && a & self.eeprom_mask == self.eeprom_mask
    }

    // --- Écriture ---

    pub fn write(&mut self, a: u32, size: u32, v: u32) {
        let al = a & !(size - 1);
        match a >> 24 {
            2 => self.wr((EWRAM + (al & 0x3_FFFF)) as usize, size, v),
            3 => self.wr((IWRAM + (al & 0x7FFF)) as usize, size, v),
            4 => self.io_write(al, size, v),
            5 => {
                self.catch_up();
                let o = (al >> 1 & 511) as usize;
                match size {
                    1 => self.ppu.pal[o] = (v & 0xFF) as u16 * 0x101,
                    2 => self.ppu.pal[o] = v as u16,
                    _ => {
                        self.ppu.pal[o] = v as u16;
                        self.ppu.pal[o | 1] = (v >> 16) as u16;
                    }
                }
            }
            6 => {
                let mut o = al & 0x1_FFFF;
                if o >= 0x1_8000 {
                    // Miroir des objets, absent dans les modes à image.
                    if self.ppu.dispcnt & 7 >= 3 && o < 0x1_C000 {
                        return;
                    }
                    o -= 0x8000;
                }
                if size == 1 {
                    let end = if self.ppu.dispcnt & 7 >= 3 { 0x1_4000 } else { 0x1_0000 };
                    if o < end {
                        self.wr((VRAM + (o & !1)) as usize, 2, (v & 0xFF) * 0x101);
                    }
                } else {
                    self.wr((VRAM + o) as usize, size, v);
                }
            }
            7 => {
                let o = (al >> 1 & 511) as usize;
                match size {
                    1 => {}
                    2 => self.ppu.oam[o] = v as u16,
                    _ => {
                        self.ppu.oam[o] = v as u16;
                        self.ppu.oam[o | 1] = (v >> 16) as u16;
                    }
                }
            }
            8..=13 => {
                if self.is_eeprom(a) {
                    self.save.eeprom_write(v, self.t);
                } else if self.rtc.present && a >> 24 == 8 && (0xC4..0xCA).contains(&(al & 0x1FF_FFFF)) {
                    let mut change = self.rtc.write(al & 0xFE, v as u16);
                    if size == 4 {
                        change |= self.rtc.write((al & 0xFE) + 2, (v >> 16) as u16);
                    }
                    if change {
                        self.gpio_map();
                        self.stop = true;
                    }
                }
            }
            14 | 15 => self.save.write(a, (v >> (8 * (a & (size - 1)))) as u8),
            _ => {}
        }
    }

    /// Ligne en cours dessinée jusqu'à l'instant présent (avant un changement de registre).
    fn catch_up(&mut self) {
        if self.vcount < H as u16 && !self.in_hblank {
            let d = self.t.saturating_sub(self.line_start);
            if d > FIRST {
                let vram = self.vram();
                self.ppu.draw_to(((d - FIRST) / 4) as usize, vram);
            }
        }
    }

    // --- Registres ---

    fn io(&mut self, a: u32, size: u32) -> u32 {
        let o = a & 0xFF_FFFF;
        if o >= 0x400 {
            if o & 0xFFFC == 0x800 {
                return match size {
                    4 => self.memctl,
                    n => self.memctl >> (8 * (o & 3)) & ((1 << (8 * n)) - 1),
                };
            }
            if o == 0xFFF780 && self.log.is_some() && self.log_on {
                return 0x1DEA;
            }
            let v = self.open_bus() >> (8 * (a & 3));
            return if size == 4 { v } else { v & ((1 << (8 * size)) - 1) };
        }
        match size {
            4 => {
                let (l, h) = (self.io16(o), self.io16(o + 2));
                if l.is_none() && h.is_none() {
                    return self.open_bus();
                }
                l.unwrap_or(0) as u32 | (h.unwrap_or(0) as u32) << 16
            }
            2 => match self.io16(o) {
                Some(v) => v as u32,
                None => self.open_bus() >> (8 * (a & 2)) & 0xFFFF,
            },
            _ => match self.io16(o & !1) {
                Some(v) => v as u32 >> (8 * (o & 1)) & 0xFF,
                None => self.open_bus() >> (8 * (a & 3)) & 0xFF,
            },
        }
    }
    /// Registre de 16 bits ; None : rien ne répond.
    fn io16(&mut self, o: u32) -> Option<u16> {
        let raw = self.raw[o as usize >> 1];
        Some(match o {
            0x00 => self.ppu.dispcnt,
            0x02 => self.ppu.greenswap,
            0x04 => {
                let v = self.vcount;
                let match_ = self.dispstat >> 8 == v;
                let hb = self.in_hblank;
                let vb = (160..227).contains(&v);
                self.dispstat & 0xFF38 | vb as u16 | (hb as u16) << 1 | (match_ as u16) << 2
            }
            0x06 => self.vcount,
            0x08 | 0x0A => raw & 0xDFFF,
            0x0C | 0x0E => raw,
            0x48 | 0x4A => raw & 0x3F3F,
            0x50 => raw & 0x3FFF,
            0x52 => raw & 0x1F1F,
            0x60..=0x88 => {
                match o {
                    0x66 | 0x6A | 0x6E | 0x76 | 0x7A | 0x7E | 0x86 | 0x8A => return Some(0),
                    _ => {}
                }
                self.apu.sync(self.t);
                let o = o as usize;
                self.apu.read(o) as u16 | (self.apu.read(o + 1) as u16) << 8
            }
            0x8A => 0,
            0x90..=0x9E => {
                let o = o as usize;
                self.apu.read(o) as u16 | (self.apu.read(o + 1) as u16) << 8
            }
            0xB8 | 0xC4 | 0xD0 | 0xDC => 0,
            0xBA | 0xC6 | 0xD2 | 0xDE => self.dma[(o as usize - 0xBA) / 12].ctl,
            0x100 | 0x104 | 0x108 | 0x10C => self.counter((o as usize - 0x100) / 4),
            0x102 | 0x106 | 0x10A | 0x10E => self.timers[(o as usize - 0x102) / 4].ctl,
            0x120 | 0x122 | 0x124 | 0x126 | 0x128 | 0x12A | 0x134 | 0x140 | 0x150 | 0x152 | 0x154 | 0x156 | 0x158 => self.sio_read(o),
            0x136 | 0x142 | 0x15A => 0,
            0x130 => self.keys,
            0x132 => raw & 0xC3FF,
            0x200 => self.ie,
            0x202 => self.iff,
            0x204 => self.waitcnt,
            0x206 => 0,
            0x208 => self.ime as u16,
            0x20A => 0,
            0x300 => self.postflg as u16,
            0x302 => 0,
            _ => return None,
        })
    }

    fn io_write(&mut self, a: u32, size: u32, v: u32) {
        let o = a & 0xFF_FFFF;
        if o >= 0x400 {
            if o & 0xFFFC == 0x800 {
                let s = 8 * (o & 3);
                let m = if size == 4 { !0 } else { ((1u32 << (8 * size)) - 1) << s };
                self.memctl = self.memctl & !m | v << s & m;
                self.set_waits();
            } else if o >= 0xFF_F600 {
                self.log_write(o, size, v);
            }
            return;
        }
        match size {
            4 => {
                if o == 0xA0 || o == 0xA4 {
                    self.apu.fifo_write((o == 0xA4) as usize, v);
                    return;
                }
                self.io16_write(o, v as u16, 0xFFFF);
                self.io16_write(o + 2, (v >> 16) as u16, 0xFFFF);
            }
            2 => self.io16_write(o, v as u16, 0xFFFF),
            _ => {
                if o & 1 != 0 {
                    self.io16_write(o & !1, (v as u16) << 8, 0xFF00);
                } else {
                    self.io16_write(o, v as u16 & 0xFF, 0xFF);
                }
            }
        }
    }
    fn io16_write(&mut self, o: u32, v: u16, mask: u16) {
        let i = o as usize >> 1;
        let full = self.raw[i] & !mask | v & mask;
        match o {
            0x60..=0xA6 => {
                if (0xA0..0xA8).contains(&o) {
                    // Écriture partielle : complétée par l'état précédent du mot.
                    self.raw[i] = full;
                    let f = (o >= 0xA4) as usize;
                    let w = 0x50 + 2 * f;
                    self.apu.fifo_write(f, self.raw[w] as u32 | (self.raw[w + 1] as u32) << 16);
                    return;
                }
                self.apu.sync(self.t);
                if mask & 0xFF != 0 {
                    self.apu.write(o as usize, v as u8);
                }
                if mask & 0xFF00 != 0 {
                    self.apu.write(o as usize + 1, (v >> 8) as u8);
                }
                return;
            }
            _ => {}
        }
        self.raw[i] = full;
        if o < 0x60 {
            if o != 4 {
                self.catch_up();
            }
            self.ppu_write(o, full);
            return;
        }
        self.stop = true;
        match o {
            0xB0..=0xDE => {
                let n = (o as usize - 0xB0) / 12;
                let d = &mut self.dma[n];
                match (o as usize - 0xB0) % 12 {
                    0 => d.sad = d.sad & 0xFFFF_0000 | full as u32,
                    2 => d.sad = d.sad & 0xFFFF | (full as u32) << 16,
                    4 => d.dad = d.dad & 0xFFFF_0000 | full as u32,
                    6 => d.dad = d.dad & 0xFFFF | (full as u32) << 16,
                    8 => d.count = full,
                    _ => self.dma_control(n, full),
                }
            }
            0x100..=0x10E => {
                let n = (o as usize - 0x100) / 4;
                if o & 2 == 0 {
                    // La nouvelle valeur ne vaut qu'au cycle suivant.
                    self.timer_flush(n, self.t + 1);
                    self.timers[n].reload = full;
                } else {
                    self.timer_control(n, full);
                }
            }
            0x120..=0x15E if o != 0x130 && o != 0x132 => self.sio_write(o, full),
            0x132 => self.check_keys(),
            0x200 => {
                self.ie = full & 0x3FFF;
                self.update_irq();
            }
            0x202 => {
                self.iff &= !(v & mask);
                self.update_irq();
            }
            0x204 => {
                self.waitcnt = full & 0x5FFF;
                self.set_waits();
            }
            0x208 => {
                self.ime = full & 1 != 0;
                // Interruption déjà en route : elle passe malgré tout.
                if self.ime || self.masked || self.irq_at > self.t + 2 {
                    self.update_irq();
                }
            }
            0x300 => {
                if mask & 0xFF != 0 {
                    self.postflg |= v as u8 & 1;
                }
                if mask & 0xFF00 != 0 && (self.at < 0x4000 || self.in_dma) {
                    if v & 0x8000 == 0 {
                        self.halt();
                    } else {
                        self.halt();
                        self.stopped = true;
                    }
                }
            }
            _ => {}
        }
        self.update();
    }
    pub fn halt(&mut self) {
        self.halted = true;
        self.stop = true;
        // Interruption déjà demandée : réveil aussitôt, un cycle plus tôt.
        if self.ie & self.iff != 0 {
            self.halted = false;
            self.woken = 0;
        }
    }

    fn ppu_write(&mut self, o: u32, v: u16) {
        let p = &mut self.ppu;
        match o {
            0x00 => {
                let old = p.dispcnt & 7 >= 3;
                p.dispcnt = v & 0xFFF7 | p.dispcnt & 8;
                let new = p.dispcnt & 7 >= 3;
                if new != old {
                    self.vram_map(new);
                    self.stop = true;
                }
            }
            0x02 => p.greenswap = v,
            0x04 => {
                let old = self.dispstat;
                self.dispstat = v & 0xFF38;
                // Nouvelle ligne cherchée égale à la ligne en cours : interruption aussitôt.
                let m = |d: u16| d >> 8 == self.vcount;
                if v & 0x20 != 0 && m(v) && !m(old) {
                    self.raise(IRQ_VCOUNT);
                    self.update();
                    self.stop = true;
                }
            }
            0x08..=0x0E => p.bgcnt[(o as usize - 8) / 2] = v,
            0x10..=0x1E => {
                let b = (o as usize - 0x10) / 4;
                if o & 2 == 0 {
                    p.hofs[b] = v & 511;
                } else {
                    p.vofs[b] = v & 511;
                }
            }
            0x20..=0x3E => {
                let b = (o as usize - 0x20) / 16;
                let k = (o as usize & 15) / 2;
                if k < 4 {
                    p.mat[b][k] = v as i16;
                } else {
                    let r = (k - 4) / 2;
                    let old = p.refp[b][r];
                    let n = if k & 1 == 0 { old & 0xFFFF_0000 | v as u32 } else { old & 0xFFFF | (v as u32) << 16 };
                    p.set_ref(b, r, n);
                }
            }
            0x40 | 0x42 => p.winh[(o as usize - 0x40) / 2] = v,
            0x44 | 0x46 => p.winv[(o as usize - 0x44) / 2] = v,
            0x48 => p.winin = v & 0x3F3F,
            0x4A => p.winout = v & 0x3F3F,
            0x4C => p.mosaic = v,
            0x50 => p.bldcnt = v & 0x3FFF,
            0x52 => p.bldalpha = v & 0x1F1F,
            0x54 => p.bldy = v & 0x1F,
            _ => {}
        }
    }

    /// Journal de mGBA (programmes d'essai), si GBA_LOG est posé.
    fn log_write(&mut self, o: u32, size: u32, v: u32) {
        let Some(buf) = &mut self.log else { return };
        match o {
            0xFF_F600..=0xFF_F6FF => {
                for k in 0..size {
                    if let Some(b) = buf.get_mut((o - 0xFF_F600 + k) as usize) {
                        *b = (v >> (8 * k)) as u8;
                    }
                }
            }
            0xFF_F700 if v & 0x100 != 0 => {
                let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                println!("[jeu] {}", String::from_utf8_lossy(&buf[..n]));
                buf.fill(0);
            }
            0xFF_F780 => self.log_on = v & 0xFFFF == 0xC0DE,
            _ => {}
        }
    }

    // --- Interruptions ---

    fn raise(&mut self, bits: u16) {
        self.iff |= bits;
        self.update_irq();
    }
    pub fn update_irq(&mut self) {
        let p = self.ie & self.iff != 0;
        if self.halted && p && !self.stopped {
            self.halted = false;
            self.woken = 3;
        }
        if self.stopped && self.ie & self.iff & (IRQ_KEYS | IRQ_SIO | 0x2000) != 0 {
            self.stopped = false;
            self.halted = false;
            self.woken = 2;
        }
        if p && self.ime {
            if self.irq_at == NEVER {
                self.irq_at = self.t + IRQ_DELAY;
            }
        } else {
            self.irq_at = NEVER;
        }
        self.update();
    }
    pub fn check_keys(&mut self) {
        let c = self.raw[0x132 >> 1];
        if c & 0x4000 == 0 {
            return;
        }
        let down = !self.keys & 0x3FF;
        let want = c & 0x3FF;
        let hit = if c & 0x8000 != 0 { down & want == want && want != 0 } else { down & want != 0 };
        if hit {
            self.raise(IRQ_KEYS);
        }
    }

    // --- Minuteries ---

    fn counter(&self, n: usize) -> u16 {
        let t = &self.timers[n];
        if !t.on() || n > 0 && t.ctl & 4 != 0 || self.t <= t.base {
            return t.value as u16;
        }
        let s = t.shift();
        let v = t.value as u64 + ((self.t >> s) - (t.base >> s));
        if v < 0x1_0000 {
            v as u16
        } else {
            let r = t.reload as u64;
            (r + (v - 0x1_0000) % (0x1_0000 - r)) as u16
        }
    }
    /// Valeur fixée à l'instant `t`.
    fn timer_flush(&mut self, n: usize, t: u64) {
        let now = self.t;
        while self.timers[n].at <= t {
            self.t = self.timers[n].at;
            self.timer_overflow(n);
        }
        self.t = now;
        if self.timers[n].on() && t > self.timers[n].base {
            self.t = t;
            let v = self.counter(n);
            self.t = now;
            self.timers[n].value = v as u32;
            self.timers[n].base = t;
        }
        self.timer_plan(n);
    }
    fn timer_plan(&mut self, n: usize) {
        let t = &mut self.timers[n];
        t.at = if !t.on() || n > 0 && t.ctl & 4 != 0 {
            NEVER
        } else {
            let s = t.shift();
            (t.base >> s) + (0x1_0000 - t.value as u64) << s
        };
    }
    fn timer_control(&mut self, n: usize, v: u16) {
        let now = self.t;
        self.timer_flush(n, now + 1);
        let t = &mut self.timers[n];
        let was = t.on();
        t.ctl = v & 0xC7;
        if t.on() && !was {
            t.value = t.reload as u32;
            t.base = now + 2;
        } else if t.on() {
            t.base = t.base.max(now);
        }
        self.timer_plan(n);
        self.update();
    }
    fn timer_overflow(&mut self, n: usize) {
        let at = self.timers[n].at;
        let t = &mut self.timers[n];
        t.value = t.reload as u32;
        t.base = at;
        self.timer_plan(n);
        self.timer_effects(n, at);
    }
    fn timer_effects(&mut self, n: usize, at: u64) {
        if self.timers[n].ctl & 0x40 != 0 {
            self.raise(8 << n);
        }
        if n < 2 && self.apu.on {
            let want = self.apu.timer(n as u32, at);
            for f in 0..2 {
                if want >> f & 1 != 0 {
                    self.fifo_dma(f);
                }
            }
        }
        if n < 3 && self.timers[n + 1].on() && self.timers[n + 1].ctl & 4 != 0 {
            let c = &mut self.timers[n + 1];
            c.value += 1;
            if c.value > 0xFFFF {
                c.value = c.reload as u32;
                self.timer_effects(n + 1, at);
            }
        }
    }

    // --- DMA ---

    fn dma_control(&mut self, n: usize, v: u16) {
        let mask = if n == 3 { 0xFFE0 } else { 0xF7E0 };
        let d = &mut self.dma[n];
        let was = d.ctl & 0x8000 != 0;
        d.ctl = v & mask;
        if d.ctl & 0x8000 == 0 {
            d.at = NEVER;
            d.running = false;
            return;
        }
        if was {
            return;
        }
        let wide = d.ctl & 0x400 != 0;
        let al = if wide { !3 } else { !1 };
        d.src = d.sad & if n == 0 { 0x07FF_FFFF } else { 0x0FFF_FFFF } & al;
        d.dst = d.dad & if n == 3 { 0x0FFF_FFFF } else { 0x07FF_FFFF } & al;
        d.left = Self::dma_count(n, d.count);
        d.running = false;
        d.at = NEVER;
        match d.ctl >> 12 & 3 {
            0 => self.dma_request(n),
            _ => {}
        }
    }
    fn dma_count(n: usize, c: u16) -> u32 {
        let c = if n == 3 { c as u32 } else { c as u32 & 0x3FFF };
        match c {
            0 if n == 3 => 0x1_0000,
            0 => 0x4000,
            c => c,
        }
    }
    fn dma_request(&mut self, n: usize) {
        if self.dma[n].at == NEVER {
            self.dma[n].at = self.t + 2;
            self.stop = true;
        }
    }
    fn dma_trigger(&mut self, when: u16) {
        for n in 0..4 {
            if self.dma[n].ctl & 0xB000 == 0x8000 | when << 12 {
                self.dma_request(n);
            }
        }
    }
    fn fifo_dma(&mut self, f: usize) {
        for n in 1..3 {
            if self.dma[n].ctl & 0xB000 == 0xB000 && self.dma[n].dad & 0x0FFF_FFFC == 0x0400_00A0 + 4 * f as u32 {
                self.dma_request(n);
            }
        }
    }
    pub fn dma_next(&self) -> u64 {
        self.dma.iter().map(|d| d.at).min().unwrap()
    }
    fn access(&mut self, a: u32, wide: bool, seq: bool) {
        if (8..16).contains(&(a >> 24)) && !self.dma_cart {
            self.dma_cart = true;
            self.dma_lead = self.t - self.dma_start;
        }
        self.t += self.wait[(a >> 24) as usize & 0xFF][(wide as usize) * 2 + seq as usize] as u64;
    }
    fn run_dma(&mut self) {
        let start = self.t;
        self.dma_start = start;
        self.bus = self.open_bus();
        self.in_dma = true;
        self.t += 1;
        loop {
            let Some(n) = (0..4).find(|&n| self.dma[n].at <= self.t) else { break };
            self.dma_unit(n);
            while self.other_next() <= self.t {
                self.other_event();
            }
        }
        self.t += 1;
        self.in_dma = false;
        self.stolen += self.t - start;
    }
    fn dma_unit(&mut self, n: usize) {
        let d = &self.dma[n];
        let fifo = (n == 1 || n == 2) && d.ctl & 0x3000 == 0x3000;
        let wide = d.ctl & 0x400 != 0 || fifo;
        let first = !d.running;
        let (src, dst) = (d.src, d.dst);
        self.bus_dma = n;
        if first {
            self.dma[n].running = true;
            if fifo {
                self.dma[n].left = 4;
            }
            if n == 3 && self.is_eeprom(dst) {
                self.save.eeprom_size(self.dma[n].left);
            }
        }
        let size = if wide { 4 } else { 2 };
        let cart = |a: u32| (8..14).contains(&(a >> 24));
        let both = cart(src) && cart(dst);
        self.access(src, wide, !first);
        if src >= 0x0200_0000 {
            let v = self.read(src & !(size - 1), size);
            self.dma[n].latch = if wide { v } else { v * 0x1_0001 };
        }
        self.bus = self.dma[n].latch;
        let v = if wide { self.dma[n].latch } else { self.dma[n].latch >> (8 * (dst & 2)) & 0xFFFF };
        self.access(dst, wide, !first || both);
        self.write(dst & !(size - 1), size, v);
        let d = &mut self.dma[n];
        if d.ctl & 0x8000 == 0 {
            return;
        }
        let step = |a: u32, c: u16| match c & 3 {
            1 => a.wrapping_sub(size),
            2 => a,
            _ => a.wrapping_add(size),
        };
        d.src = step(src, if cart(src) { 0 } else { d.ctl >> 7 });
        if !fifo {
            d.dst = step(dst, d.ctl >> 5);
        }
        d.left -= 1;
        if d.left > 0 {
            return;
        }
        // Fin.
        d.running = false;
        d.at = NEVER;
        let video = n == 3 && d.ctl & 0x3000 == 0x3000;
        if d.ctl & 0x200 != 0 && d.ctl & 0x3000 != 0 && !(video && self.vcount == 161) {
            d.left = Self::dma_count(n, d.count);
            if d.ctl >> 5 & 3 == 3 && !fifo {
                d.dst = d.dad & if n == 3 { 0x0FFF_FFFF } else { 0x07FF_FFFF } & !(size - 1);
            }
        } else {
            d.ctl &= !0x8000;
        }
        let irq = d.ctl & 0x4000 != 0;
        self.raw[(0xBA + 12 * n) >> 1] = self.dma[n].ctl;
        if irq {
            self.raise(0x100 << n);
        }
    }

    // --- Port série (aucune autre console) ---

    fn sio_read(&mut self, o: u32) -> u16 {
        let raw = self.raw[o as usize >> 1];
        // 0 et 1 : normal 8 et 32 bits, 2 : plusieurs consoles, 3 : UART, 4 : broches, 5 : JOY.
        let mode = match self.raw[0x134 >> 1] >> 14 {
            2 => 4,
            3 => 5,
            _ => self.raw[0x128 >> 1] >> 12 & 3,
        };
        match o {
            0x120 | 0x122 if mode == 1 => raw,
            0x128 => raw & if mode == 3 { 0x7FAF } else { 0x7F8F },
            0x12A if mode != 3 => raw,
            0x134 => {
                raw & match mode {
                    0 | 1 => 0xC1F5,
                    5 => 0xC1FC,
                    _ => 0xC1FF,
                }
            }
            0x140 => raw & 0x40,
            _ => 0,
        }
    }
    fn sio_write(&mut self, o: u32, v: u16) {
        match o {
            0x128 => {
                let rcnt = self.raw[0x134 >> 1];
                let mode = v >> 12 & 3;
                if rcnt & 0x8000 == 0 && mode < 2 && v & 0x81 == 0x81 && self.sio_at == NEVER {
                    let bits = if mode == 0 { 8 } else { 32 };
                    self.sio_at = self.t + 6 + bits * if v & 2 != 0 { 8 } else { 64 };
                }
                if v & 0x80 == 0 {
                    self.sio_at = NEVER;
                }
            }
            _ => {}
        }
    }
    fn sio_done(&mut self) {
        self.sio_at = NEVER;
        let c = self.raw[0x128 >> 1];
        self.raw[0x128 >> 1] = c & !0x80;
        if c >> 12 & 3 == 1 {
            self.raw[0x120 >> 1] = 0xFFFF;
            self.raw[0x122 >> 1] = 0xFFFF;
        } else {
            self.raw[0x12A >> 1] = self.raw[0x12A >> 1] & 0xFF00 | 0xFF;
        }
        if c & 0x4000 != 0 {
            self.raise(IRQ_SIO);
        }
    }

    // --- Temps ---

    fn ppu_next(&self) -> u64 {
        self.line_start + if self.in_hblank { LINE } else { HBLANK }
    }
    fn other_next(&self) -> u64 {
        let t = &self.timers;
        self.ppu_next().min(t[0].at).min(t[1].at).min(t[2].at).min(t[3].at).min(self.sio_at)
    }
    pub fn update(&mut self) {
        self.next = self.other_next().min(self.dma_next());
    }
    /// Prochain événement qui peut agir sur le processeur : interruption permise, DMA autre que celui du son.
    pub fn hard(&self) -> u64 {
        let mut h = self.sio_at;
        for (n, t) in self.timers.iter().enumerate() {
            if t.at < h && (t.ctl & 0x40 != 0 || n < 3 && self.timers[n + 1].ctl & 4 != 0) {
                h = t.at;
            }
        }
        for (n, d) in self.dma.iter().enumerate() {
            if d.at < h && !((n == 1 || n == 2) && d.ctl & 0x7000 == 0x3000) {
                h = d.at;
            }
        }
        let p = self.ppu_next();
        if p < h {
            let when = |w: u16| self.dma.iter().any(|d| d.ctl & 0xB000 == 0x8000 | w << 12);
            let acts = if !self.in_hblank {
                self.dispstat & 0x10 != 0 || when(2) || self.dma[3].ctl & 0xB000 == 0xB000
            } else {
                let v = (self.vcount + 1) % LINES;
                self.dispstat & 0x20 != 0 && self.dispstat >> 8 == v || v == H as u16 && (self.dispstat & 8 != 0 || when(1))
            };
            if acts {
                return p;
            }
        }
        h
    }
    /// Plus ancien événement échu, hors DMA.
    fn other_event(&mut self) {
        let e = self.other_next();
        let now = std::mem::replace(&mut self.t, e);
        if self.ppu_next() == e {
            self.ppu_event();
        } else if let Some(n) = (0..4).find(|&n| self.timers[n].at == e) {
            self.timer_overflow(n);
        } else {
            self.sio_done();
        }
        self.t = now.max(self.t);
    }
    /// Événements échus ; les DMA font avancer le temps.
    pub fn events(&mut self) {
        loop {
            let (o, d) = (self.other_next(), self.dma_next());
            if o.min(d) > self.t {
                break;
            }
            if o <= d {
                self.other_event();
            } else {
                self.run_dma();
            }
        }
        self.update();
    }

    fn ppu_event(&mut self) {
        let vram = self.vram();
        if !self.in_hblank {
            self.in_hblank = true;
            let v = self.vcount;
            let start = std::env::var("GBA_PROFILE").is_ok().then(std::time::Instant::now);
            if v < H as u16 {
                self.ppu.end_line(vram);
            }
            if v < H as u16 - 1 || v == LINES - 1 {
                self.ppu.objects(if v == LINES - 1 { 0 } else { v as usize + 1 }, vram);
            }
            if let Some(s) = start {
                self.prof += s.elapsed().as_nanos() as u64;
            }
            if self.dispstat & 0x10 != 0 {
                self.raise(IRQ_HBLANK);
            }
            if v < H as u16 {
                self.dma_trigger(2);
            }
            // Capture vidéo : lignes 2 à 161.
            if (2..162).contains(&v) && self.dma[3].ctl & 0xB000 == 0xB000 {
                self.dma_request(3);
            }
            return;
        }
        self.in_hblank = false;
        self.line_start += LINE;
        self.vcount = (self.vcount + 1) % LINES;
        let v = self.vcount;
        self.ppu.start_line(v as usize);
        if v == H as u16 {
            if self.dispstat & 8 != 0 {
                self.raise(IRQ_VBLANK);
            }
            self.dma_trigger(1);
            self.frame_done = true;
        }
        if self.dispstat & 0x20 != 0 && self.dispstat >> 8 == v {
            self.raise(IRQ_VCOUNT);
        }
        self.apu.sync(self.t);
    }
}
