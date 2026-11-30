//! Neo Geo MVS : 68000 (12 MHz) et Z80 (4 MHz) recompilés, LSPC (video.rs), YM2610, horloge uPD4990A, RAM
//! sauvegardée, carte mémoire, deux joueurs. ROM du système : neogeo.zip.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::cpu::m68000::{Host68k, M68kCore};
use super::cpu::z80::{HostZ80, Z80Core};
use super::cpu::{translators_hash, Span};
use super::romset::RomSet;
use super::ym2610::Ym2610;
use crate::md::m68k::Bus68k;
use crate::md::z80::BusZ80;
use crate::system::{Machine, SystemInfo};

pub mod loader;
mod rtc;
mod video;
use rtc::Rtc;
use video::Video;

/// Cycles du 68000 par ligne (384 points à 6 MHz) et lignes par image.
const LINE_CYCLES: u64 = 768;
const LINES: u32 = 264;
/// Cycles du 68000 par échantillon du YM2610 (8 MHz / 144) ; 72 du Z80.
const SAMPLE_CYCLES: i32 = 216;
/// Ligne où commence le retour de trame.
const VBLANK: u32 = 240;

/// Adresse d'une table de pages du code recompilé ; jamais recopiée (les copies du bus servent aux essais).
struct Map(*mut usize);
impl Clone for Map {
    fn clone(&self) -> Map {
        Map(std::ptr::null_mut())
    }
}
impl Map {
    fn set(&self, page: usize, p: *const u8) {
        if !self.0.is_null() {
            // SAFETY : table du processeur, qui vit autant que le bus.
            unsafe { *self.0.add(page) = p as usize };
        }
    }
}

#[derive(Clone)]
pub struct Bus {
    prom: Arc<Vec<u8>>,
    bios: Arc<Vec<u8>>,
    /// Quatre premiers Ko avec les vecteurs du système ou ceux du jeu.
    page0: [Arc<Vec<u8>>; 2],
    vectors_cart: bool,
    bank: usize,
    ram: Vec<u8>,
    sram: Vec<u8>,
    sram_locked: bool,
    sram_dirty: bool,
    card: Vec<u8>,
    card_dirty: bool,
    video: Video,
    rtc: Rtc,
    ym: Ym2610,
    buttons: u32,
    dip: u8,
    // LSPC : ligne courante, interruptions, minuterie (en points, 6 MHz).
    pending: u8,
    timer_reload: u32,
    lspc_mode: u16,
    /// Instant (cycles du 68000) où la minuterie expire.
    timer_due: u64,
    /// Instant du début du bloc en cours, cycles écoulés dedans, début de l'image.
    time: u64,
    block: u32,
    frame_start: u64,
    watchdog: u32,
    // Son.
    command: u8,
    reply: u8,
    nmi_pending: bool,
    nmi_enabled: bool,
    nmi_line: bool,
    m1: Arc<Vec<u8>>,
    sm1: Arc<Vec<u8>>,
    m1_cart: bool,
    zram: Vec<u8>,
    zbank: [u8; 4],
    // Code recompilé.
    sync: bool,
    code_map: Vec<u8>,
    code_dirty: bool,
    zsync: bool,
    zcode_map: Vec<u8>,
    zcode_dirty: bool,
    map: Map,
    zmap: Map,
}

impl Bus {
    fn now(&self) -> u64 {
        self.time + self.block as u64
    }
    /// Compteur de lignes lu par le 68000 (0xF8 à 0x1FF, 0x100 en haut de l'image du circuit).
    fn raster(&self) -> u16 {
        let line = (((self.now() - self.frame_start) / LINE_CYCLES) % LINES as u64) as u32;
        let v = line + 0x100;
        (if v >= 0x200 { v - LINES } else { v }) as u16
    }
    /// Minuterie relancée avec sa valeur de rechargement.
    fn start_timer(&mut self, from: u64) {
        self.timer_due = if self.timer_reload == u32::MAX { u64::MAX } else { from + (self.timer_reload as u64 + 1) * 2 };
    }

    fn bank_base(&self) -> usize {
        // Au-delà de la ROM : les banques se répètent.
        let banks = (self.prom.len().saturating_sub(0x10_0000) >> 20).max(1);
        if self.prom.len() > 0x10_0000 {
            0x10_0000 + (self.bank % banks << 20)
        } else {
            0
        }
    }
    fn set_bank(&mut self, b: usize) {
        self.bank = b;
        let base = self.bank_base();
        for p in 0..0x100 {
            self.map.set(0x200 + p, match self.prom.get(base + p * 0x1000..base + (p + 1) * 0x1000) {
                Some(s) => s.as_ptr(),
                None => std::ptr::null(),
            });
        }
        self.sync = true;
    }
    fn set_vectors(&mut self, cart: bool) {
        self.vectors_cart = cart;
        self.map.set(0, self.page0[cart as usize].as_ptr());
        self.sync = true;
    }

    fn port16(&mut self, a: u32) -> u16 {
        let b = !self.buttons;
        match a & 0xFE_0000 {
            0x30_0000 => (b & 0xFF) as u16 * 0x100 | if a & 0x80 != 0 { if self.buttons & 0x800 != 0 { 0x3F } else { 0xBF } } else { self.dip as u16 },
            0x32_0000 => {
                // Pièces 1 et 2, service ; horloge.
                let coins = (b >> 9 & 1) | (b >> 25 & 1) << 1 | (b >> 10 & 1) << 2 | 0x38;
                (self.reply as u16) << 8 | coins as u16 | self.rtc.read(self.now())
            }
            0x34_0000 => (b >> 16 & 0xFF) as u16 * 0x100 | 0xFF,
            0x38_0000 => {
                let start = (b >> 8 & 1) | 2 | (b >> 24 & 1) << 2 | 8;
                (0x80 | start as u16) << 8 | 0xFF
            }
            0x3C_0000 => match a & 6 {
                0 | 2 => self.video.read(),
                4 => self.video.modulo(),
                _ => self.raster() << 7 | self.video.auto_counter as u16,
            },
            _ => 0xFFFF,
        }
    }

    fn port_w8(&mut self, a: u32, v: u8) {
        match a & 0xFE_0000 {
            0x30_0000 if a & 1 != 0 => self.watchdog = 0,
            0x32_0000 if a & 1 == 0 => {
                self.command = v;
                self.nmi_pending = true;
                self.sync = true;
            }
            0x38_0000 if a & 0x70 == 0x50 && a & 1 != 0 => {
                let now = self.now();
                self.rtc.write(v, now);
            }
            0x3A_0000 if a & 1 != 0 => {
                let on = a & 0x10 != 0;
                match a >> 1 & 7 {
                    0 => self.video.shadow = on,
                    1 => self.set_vectors(on),
                    5 => {
                        self.video.fix_from_cart = on;
                        if self.m1_cart != on {
                            self.m1_cart = on;
                            self.map_z80();
                        }
                    }
                    6 => self.sram_locked = !on,
                    7 => self.video.pal_bank = !on as usize,
                    _ => {}
                }
            }
            0x3C_0000 if a & 1 == 0 => self.lspc(a, v as u16 * 0x101),
            _ => {}
        }
    }

    fn lspc(&mut self, a: u32, v: u16) {
        match a & 0xE {
            0x0 => self.video.set_addr(v),
            0x2 => self.video.write(v),
            0x4 => self.video.set_modulo(v),
            0x6 => {
                self.video.auto_speed = (v >> 8) as u8;
                self.video.auto_off = v & 8 != 0;
                self.lspc_mode = v;
                self.sync = true;
            }
            0x8 => self.timer_reload = self.timer_reload & 0xFFFF | (v as u32) << 16,
            0xA => {
                self.timer_reload = self.timer_reload & 0xFFFF_0000 | v as u32;
                if self.lspc_mode & 0x20 != 0 {
                    let now = self.now();
                    self.start_timer(now);
                    self.sync = true;
                }
            }
            0xC => {
                // Acquittements : bit 0 démarrage, 1 minuterie, 2 retour de trame.
                self.pending &= !(v as u8 & 7);
                self.sync = true;
            }
            _ => {}
        }
    }

    /// Niveau d'interruption demandé (1 retour de trame, 2 minuterie, 3 démarrage).
    fn irq_level(&self) -> u8 {
        if self.pending & 1 != 0 {
            3
        } else if self.pending & 2 != 0 {
            2
        } else if self.pending & 4 != 0 {
            1
        } else {
            0
        }
    }

    // --- Z80 ---

    fn zrom(&self) -> &Arc<Vec<u8>> {
        if self.m1_cart {
            &self.m1
        } else {
            &self.sm1
        }
    }
    /// Fenêtre de `a` : (numéro, première adresse, taille en bits).
    fn zwindow(a: u16) -> (usize, u32, u32) {
        match a {
            0x8000..=0xBFFF => (3, 0x8000, 14),
            0xC000..=0xDFFF => (2, 0xC000, 13),
            0xE000..=0xEFFF => (1, 0xE000, 12),
            _ => (0, 0xF000, 11),
        }
    }
    fn zaddr(&self, a: u16) -> usize {
        if a < 0x8000 {
            return a as usize;
        }
        let (w, base, bits) = Self::zwindow(a);
        (self.zbank[w] as usize) << bits | (a as usize - base as usize)
    }
    fn zbyte(&self, a: u16) -> u8 {
        if a >= 0xF800 {
            return self.zram[a as usize & 0x7FF];
        }
        let r = self.zrom();
        r.get(self.zaddr(a) & (r.len().next_power_of_two() - 1)).copied().unwrap_or(0xFF)
    }
    fn map_z80(&mut self) {
        for p in 0..0xF8u16 {
            let r = self.zrom();
            let at = self.zaddr(p << 8) & (r.len().next_power_of_two() - 1);
            self.zmap.set(p as usize, r.get(at..at + 0x100).map_or(std::ptr::null(), |s| s.as_ptr()));
        }
        self.zcode_dirty = true;
    }
}

fn be(d: &[u8], i: usize) -> u16 {
    (d[i] as u16) << 8 | d[i + 1] as u16
}

impl Bus68k for Bus {
    fn read16(&mut self, a: u32) -> u16 {
        let a = (a & 0xFF_FFFE) as usize;
        match a >> 20 {
            0 if a < 0x1000 => be(&self.page0[self.vectors_cart as usize], a),
            0 if a + 1 < self.prom.len() => be(&self.prom, a),
            1 => be(&self.ram, a & 0xFFFF),
            2 => {
                let i = self.bank_base() + (a & 0xF_FFFF);
                if i + 1 < self.prom.len() {
                    be(&self.prom, i)
                } else {
                    0xFFFF
                }
            }
            3 => self.port16(a as u32),
            4..=7 => self.video.read_pal(a >> 1 & 0xFFF),
            8..=0xB => 0xFF00 | self.card[a >> 1 & 0x7FF] as u16,
            0xC => be(&self.bios, a & 0x1_FFFF),
            0xD => be(&self.sram, a & 0xFFFF),
            _ => 0xFFFF,
        }
    }
    fn read8(&mut self, a: u32) -> u8 {
        let w = Bus68k::read16(self, a);
        (if a & 1 == 0 { w >> 8 } else { w }) as u8
    }
    fn write16(&mut self, a: u32, v: u16) {
        let at = (a & 0xFF_FFFE) as usize;
        match at >> 20 {
            1 => {
                let i = at & 0xFFFF;
                self.ram[i..i + 2].copy_from_slice(&v.to_be_bytes());
                if self.code_map[i] | self.code_map[i + 1] != 0 {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            2 if at >= 0x2F_FFF0 => self.set_bank((v & 0xFF) as usize),
            3 if at & 0xFE_0000 == 0x3C_0000 => self.lspc(a, v),
            3 => {
                self.port_w8(at as u32, (v >> 8) as u8);
                self.port_w8(at as u32 | 1, v as u8);
            }
            4..=7 => self.video.write_pal(at >> 1 & 0xFFF, v),
            8..=0xB => {
                self.card[at >> 1 & 0x7FF] = v as u8;
                self.card_dirty = true;
            }
            0xD if !self.sram_locked => {
                let i = at & 0xFFFF;
                self.sram[i..i + 2].copy_from_slice(&v.to_be_bytes());
                self.sram_dirty = true;
            }
            _ => {}
        }
    }
    fn write8(&mut self, a: u32, v: u8) {
        let at = (a & 0xFF_FFFF) as usize;
        match at >> 20 {
            1 => {
                let i = at & 0xFFFF;
                self.ram[i] = v;
                if self.code_map[i] != 0 {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            2 if at >= 0x2F_FFF0 => self.set_bank(v as usize),
            3 => self.port_w8(at as u32, v),
            4..=7 => self.video.write_pal(at >> 1 & 0xFFF, v as u16 * 0x101),
            8..=0xB if at & 1 != 0 => {
                self.card[at >> 1 & 0x7FF] = v;
                self.card_dirty = true;
            }
            0xD if !self.sram_locked => {
                self.sram[at & 0xFFFF] = v;
                self.sram_dirty = true;
            }
            _ => {}
        }
    }
}

impl Host68k for Bus {
    fn span(&self, pc: u32) -> Span {
        match pc >> 20 {
            0 if pc >= 0x100 => Span { key: pc, keep: true, end: 0x10_0000 },
            2 => Span { key: (self.bank as u32 & 0x3F) + 1 << 24 | pc, keep: true, end: 0x30_0000 },
            0xC if pc < 0xC2_0000 => Span { key: pc, keep: true, end: 0xC2_0000 },
            _ => Span { key: pc, keep: false, end: 0x100_0000 },
        }
    }
    fn code16(&self, a: u32) -> u16 {
        let i = (a & 0xFF_FFFE) as usize;
        match i >> 20 {
            0 if i < 0x1000 => be(&self.page0[self.vectors_cart as usize], i),
            0 if i + 1 < self.prom.len() => be(&self.prom, i),
            1 => be(&self.ram, i & 0xFFFF),
            2 => {
                let i = self.bank_base() + (i & 0xF_FFFF);
                if i + 1 < self.prom.len() {
                    be(&self.prom, i)
                } else {
                    0xFFFF
                }
            }
            0xC => be(&self.bios, i & 0x1_FFFF),
            0xD => be(&self.sram, i & 0xFFFF),
            _ => 0xFFFF,
        }
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to {
            if a >> 20 == 1 {
                self.code_map[(a & 0xFFFF) as usize] = 1;
            }
        }
    }
    fn take_code_dirty(&mut self) -> bool {
        if self.code_dirty {
            self.code_dirty = false;
            self.code_map.fill(0);
            return true;
        }
        false
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.sync
    }
    fn set_block_cycles(&mut self, c: u32) {
        self.block = c;
    }
    fn differs(&self, o: &Bus) -> Option<String> {
        if let Some(i) = self.ram.iter().zip(&o.ram).position(|(a, b)| a != b) {
            return Some(format!("RAM[{i:04X}]"));
        }
        if let Some(i) = self.video.vram.iter().zip(&o.video.vram).position(|(a, b)| a != b) {
            return Some(format!("VRAM[{i:04X}]"));
        }
        (self.video.pal != o.video.pal).then(|| "palette".to_string()).or_else(|| (self.sram != o.sram).then(|| "SRAM".to_string())).or_else(|| (self.bank != o.bank || self.pending != o.pending || self.timer_reload != o.timer_reload).then(|| "registres".to_string()))
    }
}

impl BusZ80 for Bus {
    fn read(&mut self, a: u16) -> u8 {
        self.zbyte(a)
    }
    fn write(&mut self, a: u16, v: u8) {
        if a >= 0xF800 {
            let i = a as usize & 0x7FF;
            self.zram[i] = v;
            if self.zcode_map[i] != 0 {
                self.zcode_dirty = true;
                self.zsync = true;
            }
        }
    }
    fn port_in(&mut self, p: u16) -> u8 {
        match p & 0x0C {
            0x00 => {
                self.nmi_pending = false;
                self.command
            }
            0x04 => self.ym.read(p as u8 & 3),
            0x08 => {
                let w = p as usize & 3;
                let b = (p >> 8) as u8;
                if self.zbank[w] != b {
                    self.zbank[w] = b;
                    self.map_z80();
                }
                0
            }
            _ => 0xFF,
        }
    }
    fn port_out(&mut self, p: u16, v: u8) {
        match p & 0x0C {
            0x00 => self.command = 0,
            0x04 => {
                self.ym.write(p as u8 & 3, v);
                // La ligne d'interruption a pu retomber.
                self.zsync = true;
            }
            0x08 => {
                self.nmi_enabled = p & 0x10 == 0;
                self.zsync = true;
            }
            _ => self.reply = v,
        }
    }
}

impl HostZ80 for Bus {
    fn span(&self, pc: u16) -> Span {
        let rom = (self.m1_cart as u32) << 30;
        if pc < 0x8000 {
            return Span { key: rom | pc as u32, keep: true, end: 0x8000 };
        }
        if pc >= 0xF800 {
            return Span { key: pc as u32, keep: false, end: 0x1_0000 };
        }
        let (w, base, bits) = Self::zwindow(pc);
        Span { key: rom | (w as u32 + 1) << 24 | (self.zbank[w] as u32) << 16 | pc as u32, keep: true, end: base + (1 << bits) }
    }
    fn code8(&self, a: u16) -> u8 {
        self.zbyte(a)
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to {
            if a >= 0xF800 {
                self.zcode_map[(a & 0x7FF) as usize] = 1;
            }
        }
    }
    fn take_code_dirty(&mut self) -> bool {
        if self.zcode_dirty {
            self.zcode_dirty = false;
            self.zcode_map.fill(0);
            return true;
        }
        false
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.zsync
    }
    fn set_block_cycles(&mut self, _: u32) {}
    fn differs(&self, o: &Bus) -> Option<String> {
        (self.zram != o.zram || self.zbank != o.zbank || self.reply != o.reply || self.nmi_enabled != o.nmi_enabled || self.ym.status != o.ym.status).then(|| "mémoire ou ports du Z80".to_string())
    }
}

/// ROM d'un jeu, dans leur forme de la borne.
pub struct Roms {
    pub title: String,
    /// Programme en octets du 68000 : 1 Mo fixe, puis les banques.
    pub p: Vec<u8>,
    pub s: Vec<u8>,
    pub m: Vec<u8>,
    pub va: Vec<u8>,
    /// Échantillons ADPCM-B à part (premiers jeux) ; vide : les mêmes que l'ADPCM-A.
    pub vb: Vec<u8>,
    pub c: Vec<u8>,
}

pub struct NeoGeo {
    bus: Box<Bus>,
    cpu: Box<M68kCore<Bus>>,
    snd: Box<Z80Core<Bus>>,
    title: String,
    dir: Option<PathBuf>,
    frames: u64,
    sound_cycles: i32,
    z80_budget: i32,
    audio: Vec<i16>,
    /// Filtre passe-haut de la sortie (composante continue du SSG).
    dc: [f32; 2],
    notes: Vec<String>,
    verify: bool,
    verify_from: u64,
}

fn swap16(d: &mut [u8]) {
    for w in d.chunks_exact_mut(2) {
        w.swap(0, 1);
    }
}

impl NeoGeo {
    pub fn new(set: &mut RomSet, roms: Roms, dir: Option<&Path>) -> Result<Box<NeoGeo>, String> {
        let mut bios = None;
        for (name, crc) in [("sp-s2.sp1", 0x9036_D879u32), ("sp-s.sp1", 0xC7F2_FA45), ("sp-e.sp1", 0x2723_A5B5), ("sp-u2.sp1", 0xE72_943DE), ("sp1-u2", 0xE729_43DE)] {
            if let Ok(b) = set.rom(name, 0x2_0000, crc) {
                bios = Some(b);
                break;
            }
        }
        let mut bios = bios.ok_or("ROM du système absentes : neogeo.zip doit être à côté du jeu ou dans le dossier des BIOS (sp-s2.sp1, 000-lo.lo, sfix.sfix, sm1.sm1)")?;
        swap16(&mut bios);
        let lo = set.rom("000-lo.lo", 0x2_0000, 0x5A86_CFF2)?;
        let sfix = set.rom("sfix.sfix", 0x2_0000, 0xC2EA_0CFD)?;
        let sm1 = set.rom("sm1.sm1", 0x2_0000, 0x94416D67)?;
        let hash = crate::jit::hash(&roms.p) ^ crate::jit::hash(&bios).rotate_left(1) ^ crate::jit::hash(&roms.m).rotate_left(2) ^ translators_hash() ^ crate::jit::hash(include_str!("mod.rs").as_bytes());
        let mut page0 = [bios[..0x80].to_vec(), roms.p[..0x1000].to_vec()];
        page0[0].extend_from_slice(&roms.p[0x80..0x1000]);
        let va = Arc::new(roms.va);
        let vb = if roms.vb.is_empty() { va.clone() } else { Arc::new(roms.vb) };
        let video = Video::new(Arc::new(video::decode_tiles(&roms.c)), Arc::new(lo), Arc::new(video::decode_fix(&roms.s)), Arc::new(video::decode_fix(&sfix)));
        let mut bus = Box::new(Bus {
            prom: Arc::new(roms.p),
            bios: Arc::new(bios),
            page0: page0.map(Arc::new),
            vectors_cart: false,
            bank: 0,
            ram: vec![0; 0x1_0000],
            sram: vec![0; 0x1_0000],
            sram_locked: false,
            sram_dirty: false,
            card: vec![0xFF; 0x800],
            card_dirty: false,
            video,
            rtc: Rtc::default(),
            ym: Ym2610::new(va, vb),
            buttons: 0,
            dip: 0xFF,
            pending: 1,
            timer_reload: u32::MAX,
            lspc_mode: 0,
            timer_due: u64::MAX,
            time: 0,
            block: 0,
            frame_start: 0,
            watchdog: 0,
            command: 0,
            reply: 0,
            nmi_pending: false,
            nmi_enabled: false,
            nmi_line: false,
            m1: Arc::new(roms.m),
            sm1: Arc::new(sm1),
            m1_cart: false,
            zram: vec![0; 0x800],
            zbank: [0x1E, 0x0E, 0x06, 0x02],
            sync: false,
            code_map: vec![0; 0x1_0000],
            code_dirty: false,
            zsync: false,
            zcode_map: vec![0; 0x800],
            zcode_dirty: false,
            map: Map(std::ptr::null_mut()),
            zmap: Map(std::ptr::null_mut()),
        });
        let p: *mut Bus = &mut *bus;
        let mut cpu = M68kCore::new(p, dir, "68000", hash)?;
        let mut snd = Z80Core::new(p, dir, "z80", hash)?;
        // Accès directs : programme, système, RAM ; RAM du Z80.
        for page in 1..bus.prom.len().min(0x10_0000) / 0x1000 {
            cpu.map(page, Some(bus.prom[page * 0x1000..].as_ptr()), None);
        }
        for page in 0..16 {
            let r = bus.ram[page * 0x1000..].as_mut_ptr();
            cpu.map(0x100 + page, Some(r), Some(r));
        }
        for page in 0..0x20 {
            cpu.map(0xC00 + page, Some(bus.bios[page * 0x1000..].as_ptr()), None);
        }
        for page in 0..8 {
            let r = bus.zram[page * 0x100..].as_mut_ptr();
            snd.map(0xF8 + page, Some(r), Some(r));
        }
        bus.map = Map(cpu.cpu.read_map as *mut usize);
        bus.zmap = Map(snd.cpu.read_map as *mut usize);
        let mut m = Box::new(NeoGeo { bus, cpu, snd, title: roms.title, dir: dir.map(Path::to_path_buf), frames: 0, sound_cycles: 0, z80_budget: 0, audio: Vec::new(), dc: [0.0; 2], notes: set.notes.clone(), verify: false, verify_from: 0 });
        m.reset();
        for (file, card) in [("sauvegarde.srm", false), ("carte.mem", true)] {
            if let Some(d) = m.dir.as_ref().and_then(|d| std::fs::read(d.join(file)).ok()) {
                let to = if card { &mut m.bus.card } else { &mut m.bus.sram };
                let n = d.len().min(to.len());
                to[..n].copy_from_slice(&d[..n]);
            }
        }
        Ok(m)
    }

    /// Mise sous tension, ou chien de garde.
    fn reset(&mut self) {
        let b = &mut self.bus;
        b.video.reset();
        b.ym.reset();
        b.set_vectors(false);
        b.set_bank(0);
        b.m1_cart = false;
        b.map_z80();
        b.sram_locked = true;
        b.nmi_enabled = false;
        b.nmi_pending = false;
        b.timer_due = u64::MAX;
        b.watchdog = 0;
        self.cpu.reset();
        self.snd.reset();
    }

    /// Z80 et YM2610 rattrapent le 68000.
    fn run_sound(&mut self) {
        while self.sound_cycles >= SAMPLE_CYCLES {
            self.sound_cycles -= SAMPLE_CYCLES;
            self.z80_budget += SAMPLE_CYCLES / 3;
            while self.z80_budget > 0 {
                let b = &mut self.bus;
                let line = b.nmi_pending && b.nmi_enabled;
                let edge = line && !b.nmi_line;
                b.nmi_line = line;
                let mut c = 0;
                if edge {
                    c = self.snd.nmi();
                } else if b.ym.irq() {
                    c = self.snd.irq();
                }
                if c == 0 {
                    c = if self.snd.cpu.halted {
                        // Attente : rien ne se passe avant l'échantillon suivant.
                        self.snd.cpu.ei_delay = false;
                        self.z80_budget.max(4) as u32
                    } else {
                        self.snd.exec()
                    };
                }
                self.z80_budget -= c as i32;
            }
            let (l, r) = self.bus.ym.sample();
            for (i, v) in [l, r].into_iter().enumerate() {
                self.dc[i] += (v as f32 - self.dc[i]) * 0.0005;
                self.audio.push((v as f32 - self.dc[i]).clamp(-32768.0, 32767.0) as i16);
            }
        }
    }

    /// 68000 jusqu'à l'instant `target`, minuterie comprise.
    fn run_until(&mut self, target: u64) {
        while self.bus.time < target {
            let level = self.bus.irq_level();
            let mut c = if level > 0 { self.cpu.interrupt(level) } else { 0 };
            if c == 0 {
                c = if self.cpu.cpu.stopped {
                    // STOP : jusqu'au prochain événement.
                    (target.min(self.bus.timer_due.max(self.bus.time + 4)) - self.bus.time).clamp(4, 768) as u32
                } else {
                    self.cpu.exec()
                };
            }
            self.bus.time += c as u64;
            self.bus.block = 0;
            if self.bus.timer_due <= self.bus.time {
                if self.bus.lspc_mode & 0x10 != 0 {
                    self.bus.pending |= 2;
                }
                if self.bus.lspc_mode & 0x80 != 0 {
                    let due = self.bus.timer_due;
                    self.bus.start_timer(due);
                    // Période plus courte qu'un bloc : pas d'interruptions en rafale.
                    self.bus.timer_due = self.bus.timer_due.max(self.bus.time);
                } else {
                    self.bus.timer_due = u64::MAX;
                }
            }
            self.sound_cycles += c as i32;
            if self.sound_cycles >= SAMPLE_CYCLES {
                self.run_sound();
            }
        }
    }
}

impl Machine for NeoGeo {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: video::W as u32, height: video::H as u32, fps: 6_000_000.0 / (384.0 * 264.0), sample_rate: 55_556 }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.buttons = buttons;
        let check = self.verify && self.frames >= self.verify_from;
        (self.cpu.check.on, self.snd.check.on) = (check, check);
        let start = self.bus.frame_start;
        for line in 0..LINES {
            if line == VBLANK {
                self.bus.video.vblank();
                if self.bus.lspc_mode & 0x40 != 0 {
                    let now = start + line as u64 * LINE_CYCLES;
                    self.bus.start_timer(now);
                }
                self.bus.pending |= 4;
            }
            self.run_until(start + (line as u64 + 1) * LINE_CYCLES);
            if (video::TOP..video::TOP + video::H as u32).contains(&line) {
                self.bus.video.draw_line(line);
            }
        }
        self.bus.frame_start = start + LINES as u64 * LINE_CYCLES;
        self.bus.watchdog += 1;
        if self.bus.watchdog > 8 || self.cpu.cpu.halted {
            self.reset();
            self.bus.pending = 1;
        }
        self.frames += 1;
    }

    fn frame(&self) -> &[u32] {
        &self.bus.video.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        Some(self.bus.sram.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.sram.len());
        self.bus.sram[..n].copy_from_slice(&data[..n]);
    }
    fn precompile(&mut self) -> usize {
        // Vecteurs du système et du jeu, et points d'entrée de l'en-tête de la cartouche.
        let long = |d: &[u8], i: usize| u32::from_be_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
        let mut e: Vec<u32> = (1..32).flat_map(|v| [long(&self.bus.page0[0], v * 4), long(&self.bus.page0[1], v * 4)]).collect();
        e.extend([0x122, 0x128, 0x12E, 0x134]);
        let n = self.cpu.precompile(&e, 20_000);
        self.cpu.blocks.jit.save_cache();
        n
    }
    fn flush(&mut self) {
        self.cpu.blocks.jit.save_cache();
        self.snd.blocks.jit.save_cache();
        if let Some(d) = &self.dir {
            if self.bus.sram_dirty {
                self.bus.sram_dirty = std::fs::write(d.join("sauvegarde.srm"), &self.bus.sram).is_err();
            }
            if self.bus.card_dirty {
                self.bus.card_dirty = std::fs::write(d.join("carte.mem"), &self.bus.card).is_err();
            }
        }
    }
    fn stats(&self) -> String {
        let mut s = format!(
            "{} : {} images ; 68000 : {} ; Z80 : {} ; PC {:06X} SR {:04X}, Z80 PC {:04X}",
            self.title,
            self.frames,
            self.cpu.blocks.stats(),
            self.snd.blocks.stats(),
            self.cpu.cpu.pc,
            self.cpu.cpu.sr,
            self.snd.cpu.pc
        );
        for n in &self.notes {
            s += &format!("\n  {n}");
        }
        s
    }
    fn set_verify(&mut self, on: bool) {
        self.verify = on;
        // Essais : première image vérifiée (chaque bloc vérifié recopie toute la machine).
        self.verify_from = std::env::var("ARCADE_VERIFY_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = self.cpu.check.report("68000");
        v.extend(self.snd.check.report("Z80"));
        v
    }
}
