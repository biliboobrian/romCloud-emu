//! Sega Saturn : deux SH-2, le 68EC000 du son, les DSP de la SCU et du SCSP, tous recompilés ; VDP1, VDP2, SCSP,
//! SMPC et bloc CD simulés.
//!
//! Le temps avance par tranches de `SLICE` cycles : maître, esclave, puis SCU, DSP, bloc CD et son.
use std::path::{Path, PathBuf};

use crate::jit::Jit;
use crate::psx::disc::{self, Disc};
use crate::system::{Machine, SystemInfo};

pub mod ahead;
pub mod cdb;
pub mod code;
pub mod gpu;
pub mod pool;
pub mod scsp;
pub mod scsp_dsp;
pub mod scu;
pub mod scu_dsp;
pub mod sh2;
pub mod sh2_recomp;
pub mod smpc;
pub mod sound;
#[cfg(test)]
mod tests;
pub mod vdp1;
pub mod vdp2;

use sh2::Sh2;

const SLICE: i64 = 120;

pub struct Sys {
    pub cpus: [Box<Sh2>; 2],
    pub code: code::Code,
    pub bios: Box<[u8]>,
    pub lwram: Box<[u8]>,
    pub hwram: Box<[u8]>,
    pub backup: Box<[u8]>,
    /// RAM de la cartouche (4 Mo) et son identifiant.
    pub cart: Box<[u8]>,
    pub cart_id: u8,
    pub scu: scu::Scu,
    pub smpc: smpc::Smpc,
    pub vdp1: vdp1::Vdp1,
    pub vdp2: vdp2::Vdp2,
    pub scsp: Box<scsp::Scsp>,
    pub sound: Box<sound::Core>,
    sound_bus: Box<sound::SoundBus>,
    sound_known: sound::Known,
    sound_debt: i32,
    pub cd: cdb::CdBlock,
    /// Avance des échantillons du son (cycles × 44100).
    sample_acc: i64,
    cd_irq: bool,
    sound_irq: bool,
    cd_started: bool,
    draw_end: Option<i64>,
    pub frames: u64,
    pub time: i64,
    line_start: i64,
    line: usize,
    vblank: bool,
    hblank: bool,
    pal: bool,
    pub reset_asked: bool,
    pub verify: bool,
    /// Vérification : blocs, non comparés, différents, journal.
    pub check: (u64, u64, u64, Vec<String>),
    seen: std::collections::HashMap<u32, u32>,
    unknown: std::collections::HashMap<u32, u32>,
    trace: bool,
}

impl Sys {
    fn new(bios: Vec<u8>, disc: Option<Disc>, area: u8, dir: Option<&Path>, hash: u64) -> Result<Box<Sys>, String> {
        let mem = |n: usize| vec![0u8; n + 16].into_boxed_slice();
        let mut rom = mem(0x8_0000);
        let n = bios.len().min(0x8_0000);
        rom[..n].copy_from_slice(&bios[..n]);
        let cpus = [Sh2::new(0), Sh2::new(1)];
        let jit = Jit::with_opt(None, 0, &std::env::var("SATURN_OPT").unwrap_or("none".into()))?;
        let code = code::Code::new(jit, code::file(dir), hash);
        let mut scsp = Box::new(scsp::Scsp::new());
        let mut sound_bus = Box::new(sound::SoundBus::new(&mut *scsp));
        let mut snd = sound::Core::new(&mut *sound_bus, None, "son", hash)?;
        sound::map(&mut snd, &mut scsp);
        let mut s = Box::new(Sys {
            cpus,
            code,
            bios: rom,
            lwram: mem(0x10_0000),
            hwram: mem(0x10_0000),
            backup: mem(0x8000),
            cart: mem(0x40_0000),
            cart_id: 0x5C,
            scu: scu::Scu::new(),
            smpc: smpc::Smpc::new(area),
            vdp1: vdp1::Vdp1::new(),
            vdp2: vdp2::Vdp2::new(),
            scsp,
            sound: snd,
            sound_bus,
            sound_known: Default::default(),
            sound_debt: 0,
            cd: cdb::CdBlock::new(disc),
            sample_acc: 0,
            cd_irq: false,
            sound_irq: false,
            cd_started: false,
            draw_end: None,
            frames: 0,
            time: 0,
            line_start: 0,
            line: 0,
            vblank: false,
            hblank: false,
            pal: area >= 0x0A,
            reset_asked: false,
            verify: false,
            check: (0, 0, 0, Vec::new()),
            seen: Default::default(),
            unknown: Default::default(),
            trace: std::env::var_os("SATURN_BUS").is_some(),
        });
        match std::env::var("SATURN_CART").as_deref() {
            Ok("0") => s.cart_id = 0xFF,
            Ok("1") => s.cart_id = 0x5A,
            _ => {}
        }
        // Dessin : processeur graphique s'il y en a un (SATURN_GPU=0 : logiciel) ; les essais restent en logiciel.
        if !cfg!(test) && std::env::var("SATURN_GPU").as_deref() != Ok("0") {
            match gpu::Gpu::new(dir, &gpu::Opts::from_env()) {
                Ok(g) => {
                    gpu::log(&format!("[saturn] dessin sur le processeur graphique : {}", g.name));
                    s.vdp1.gpu = Some(g);
                }
                Err(e) => gpu::log(&format!("[saturn] dessin logiciel : {e}")),
            }
        }
        s.format_backup();
        let p = &mut *s as *mut Sys;
        for c in &mut s.cpus {
            c.sys = p;
        }
        s.scu.dsp.d.owner = p as usize;
        s.scu.dsp.d.dma_fn = scu::dsp_dma as *const () as usize;
        s.map();
        s.cpus[0].on = true;
        s.cpus[0].power();
        s.sound_reset_state();
        Ok(s)
    }
    /// Mémoire de sauvegarde interne vide, avec l'en-tête que le BIOS attend.
    fn format_backup(&mut self) {
        for i in 0..4 {
            self.backup[i * 16..i * 16 + 16].copy_from_slice(b"BackUpRam Format");
        }
    }
    fn sound_reset_state(&mut self) {
        self.smpc.sound_on = false;
    }
    /// Pages en accès direct des deux processeurs (partitions avec et sans cache).
    fn map(&mut self) {
        let (bios, lw, hw, cart) = (self.bios.as_mut_ptr() as usize, self.lwram.as_mut_ptr() as usize, self.hwram.as_mut_ptr() as usize, self.cart.as_mut_ptr() as usize);
        let (v1, v2, snd) = (self.vdp1.vram.as_mut_ptr() as usize, self.vdp2.vram.as_mut_ptr() as usize, self.scsp.ram.as_mut_ptr() as usize);
        let has_cart = self.cart_id;
        for c in &mut self.cpus {
            let mut put = |at: u32, size: u32, host: usize, write: bool| {
                for i in 0..size >> 12 {
                    for part in [0u32, 0x2000_0000] {
                        let page = ((at | part) >> 12) + i;
                        let e = (host + ((i as usize) << 12)).wrapping_sub((page as usize) << 12);
                        c.reads[page as usize] = e;
                        if write {
                            c.writes[page as usize] = e;
                        }
                    }
                }
            };
            put(0, 0x8_0000, bios, false);
            put(0x20_0000, 0x10_0000, lw, true);
            put(0x600_0000, 0x10_0000, hw, true);
            if has_cart == 0x5C {
                put(0x240_0000, 0x40_0000, cart, true);
            }
            put(0x5A0_0000, 0x8_0000, snd, false);
            put(0x5C0_0000, 0x8_0000, v1, true);
            put(0x5E0_0000, 0x8_0000, v2, false);
        }
    }
    /// Instant courant (cycles) vu du maître.
    pub fn clock(&self) -> i64 {
        self.cpus[0].now().max(self.time)
    }

    // --- Bus ---

    /// Lecture sans effet (code placé hors des pages directes).
    pub fn peek8(&self, a: u32) -> u8 {
        if a >> 29 == 6 {
            return 0;
        }
        let p = a & 0x07FF_FFFF;
        match p >> 20 {
            0 if p < 0x10_0000 => self.bios[(p & 0x7_FFFF) as usize],
            2 => self.lwram[(p & 0xF_FFFF) as usize],
            0x60..=0x7F => self.hwram[(p & 0xF_FFFF) as usize],
            0x5C if p < 0x5C8_0000 => self.vdp1.vram[(p & 0x7_FFFF) as usize],
            0x5C => self.vdp1.fb_peek(p & 0x3_FFFF),
            _ => 0xFF,
        }
    }
    fn be(m: &[u8], a: u32, n: u32) -> u32 {
        let a = a as usize;
        match n {
            1 => m[a] as u32,
            2 => (m[a] as u32) << 8 | m[a + 1] as u32,
            _ => u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]]),
        }
    }
    fn set(m: &mut [u8], a: u32, v: u32, n: u32) {
        let a = a as usize;
        match n {
            1 => m[a] = v as u8,
            2 => m[a..a + 2].copy_from_slice(&(v as u16).to_be_bytes()),
            _ => m[a..a + 4].copy_from_slice(&v.to_be_bytes()),
        }
    }
    /// Lecture par le processeur `cpu` (2 : DMA).
    pub fn read(&mut self, cpu: usize, a: u32, n: u32) -> u32 {
        if a >> 29 > 1 {
            return if cpu < 2 { self.cpus[cpu].read_chip(a, n) } else { 0 };
        }
        let p = a & 0x07FF_FFFF;
        match p >> 20 {
            0x60..=0x7F => return Self::be(&self.hwram, p & 0xF_FFFF, n),
            2 => return Self::be(&self.lwram, p & 0xF_FFFF, n),
            0 => return Self::be(&self.bios, p & 0x7_FFFF, n),
            _ => {}
        }
        if cpu < 2 {
            self.cpus[cpu].stall += 8;
        }
        match p >> 20 {
            1 if p < 0x18_0000 => (0..n).fold(0, |v, i| v << 8 | self.smpc.read(p + i) as u32),
            1 => (0..n).fold(0, |v, i| v << 8 | if p + i & 1 != 0 { self.backup[(p + i >> 1 & 0x7FFF) as usize] as u32 } else { 0xFF }),
            0x24..=0x27 => match self.cart_id {
                0x5C => Self::be(&self.cart, p & 0x3F_FFFF, n),
                0x5A => Self::be(&self.cart, p & 0x7_FFFF | p & 0x20_0000, n),
                _ => u32::MAX >> (32 - 8 * n),
            },
            0x40..=0x4F => (0..n).fold(0, |v, i| v << 8 | if p + i & 0xFF_FFFF == 0xFF_FFFF { self.cart_id as u32 } else { 0xFF }),
            0x58 => match n {
                4 => self.cd.read32(p & 0xF_FFFF),
                2 => self.cd.read16(p & 0xF_FFFF) as u32,
                _ => (self.cd.read16(p & 0xF_FFFE) as u32) >> (8 * (!p & 1)) & 0xFF,
            },
            0x5A => Self::be(&self.scsp.ram, p & 0x7_FFFF, n),
            0x5B => match n {
                1 => (self.scsp.read16(p & 0xFFE) as u32) >> (8 * (!p & 1)) & 0xFF,
                2 => self.scsp.read16(p & 0xFFE) as u32,
                _ => (self.scsp.read16(p & 0xFFE) as u32) << 16 | self.scsp.read16(p + 2 & 0xFFE) as u32,
            },
            0x5C if p < 0x5C8_0000 => Self::be(&self.vdp1.vram, p & 0x7_FFFF, n),
            0x5C => (0..n).fold(0, |v, i| v << 8 | self.vdp1.fb_read(p + i & 0x3_FFFF) as u32),
            0x5D => {
                // Dessin fini depuis le début de la tranche : EDSR le montre déjà.
                if self.draw_end.is_some_and(|d| self.clock() >= d) {
                    self.draw_end = None;
                    self.vdp1.finish();
                    self.scu_raise(scu::DRAW_END);
                }
                match n {
                1 => (self.vdp1.read_reg(p) as u32) >> (8 * (!p & 1)) & 0xFF,
                2 => self.vdp1.read_reg(p) as u32,
                _ => (self.vdp1.read_reg(p) as u32) << 16 | self.vdp1.read_reg(p + 2) as u32,
                }
            }
            0x5E => Self::be(&self.vdp2.vram, p & 0x7_FFFF, n),
            0x5F if p < 0x5F8_0000 => self.vdp2.read_cram(p, n),
            0x5F if p < 0x5FE_0000 => match n {
                1 => (self.vdp2_reg(p & 0x1FE) as u32) >> (8 * (!p & 1)) & 0xFF,
                2 => self.vdp2_reg(p & 0x1FE) as u32,
                _ => (self.vdp2_reg(p & 0x1FE) as u32) << 16 | self.vdp2_reg(p + 2 & 0x1FE) as u32,
            },
            0x5F => {
                let v = self.scu.read(p & 0xFC);
                match n {
                    4 => v,
                    2 => v >> (16 - (p & 2) * 8) & 0xFFFF,
                    _ => v >> (24 - (p & 3) * 8) & 0xFF,
                }
            }
            _ => {
                self.note(a, "lecture");
                if p >> 24 == 2 || p >> 24 == 4 {
                    u32::MAX >> (32 - 8 * n)
                } else {
                    0
                }
            }
        }
    }
    fn note(&mut self, a: u32, what: &str) {
        if self.trace {
            let e = self.unknown.entry(a >> 12).or_insert(0);
            *e += 1;
            if *e <= 2 {
                println!("bus : {what} en {a:08X}, PC {:08X} {:08X}", self.cpus[0].pc, self.cpus[1].pc);
            }
        }
    }
    pub fn write(&mut self, cpu: usize, a: u32, v: u32, n: u32) {
        if a >> 29 > 1 {
            if cpu < 2 {
                self.cpus[cpu].write_chip(a, v, n);
            }
            return;
        }
        let p = a & 0x07FF_FFFF;
        match p >> 20 {
            0x60..=0x7F => {
                let o = p & 0xF_FFFF;
                Self::set(&mut self.hwram, o, v, n);
                if self.code.touches(0, o, n) {
                    self.invalidate(p);
                }
                return;
            }
            2 => {
                let o = p & 0xF_FFFF;
                Self::set(&mut self.lwram, o, v, n);
                if self.code.touches(1, o, n) {
                    self.invalidate(p);
                }
                return;
            }
            _ => {}
        }
        if cpu < 2 {
            self.cpus[cpu].stall += 2;
        }
        match p >> 20 {
            1 if p < 0x18_0000 => {
                for i in 0..n {
                    self.smpc_write(p + i, (v >> (8 * (n - 1 - i))) as u8);
                }
            }
            1 => {
                for i in 0..n {
                    if p + i & 1 != 0 {
                        self.backup[(p + i >> 1 & 0x7FFF) as usize] = (v >> (8 * (n - 1 - i))) as u8;
                    }
                }
            }
            0x10..=0x17 => self.cpus[1].input_capture(),
            0x18..=0x1F => self.cpus[0].input_capture(),
            0x24..=0x27 => match self.cart_id {
                0x5C => {
                    let o = p & 0x3F_FFFF;
                    Self::set(&mut self.cart, o, v, n);
                    if self.code.touches(2, o, n) {
                        self.invalidate(p);
                    }
                }
                0x5A => Self::set(&mut self.cart, p & 0x7_FFFF | p & 0x20_0000, v, n),
                _ => {}
            },
            0x58 => {
                let now = self.clock();
                match n {
                    4 => {
                        self.cd.write16(p & 0xF_FFFF, (v >> 16) as u16, now);
                        self.cd.write16((p & 0xF_FFFF) + 2, v as u16, now);
                    }
                    2 => self.cd.write16(p & 0xF_FFFF, v as u16, now),
                    _ => {}
                }
                self.cd_update();
            }
            0x5A => {
                let o = p & 0x7_FFFF;
                Self::set(&mut self.scsp.ram, o, v, n);
                self.sound_bus.wrote(o, n);
            }
            0x5B => {
                match n {
                    1 => self.scsp.write8(p & 0xFFF, v as u8),
                    2 => self.scsp.write16(p & 0xFFE, v as u16),
                    _ => {
                        self.scsp.write16(p & 0xFFE, (v >> 16) as u16);
                        self.scsp.write16(p + 2 & 0xFFE, v as u16);
                    }
                }
                if let Some((a, b)) = self.scsp.dma_wrote.take() {
                    self.sound_bus.wrote(a, b - a);
                }
            }
            0x5C if p < 0x5C8_0000 => Self::set(&mut self.vdp1.vram, p & 0x7_FFFF, v, n),
            0x5C => {
                for i in 0..n {
                    self.vdp1.fb_write(p + i & 0x3_FFFF, (v >> (8 * (n - 1 - i))) as u8);
                }
            }
            0x5D => match n {
                4 => {
                    self.vdp1.write_reg(p, (v >> 16) as u16);
                    self.vdp1.write_reg(p + 2, v as u16);
                    self.vdp1_started();
                }
                2 => {
                    self.vdp1.write_reg(p, v as u16);
                    self.vdp1_started();
                }
                _ => {}
            },
            0x5E => self.vdp2.write_vram(p, v, n, &mut self.vdp1),
            0x5F if p < 0x5F8_0000 => self.vdp2.write_cram(p, v, n, &mut self.vdp1),
            0x5F if p < 0x5FE_0000 => {
                let o = (p & 0x1FF) as usize;
                match n {
                    4 => {
                        self.vdp2.write_reg(o & !1, (v >> 16) as u16);
                        self.vdp2.write_reg((o & !1) + 2, v as u16);
                    }
                    2 => self.vdp2.write_reg(o & !1, v as u16),
                    _ => {
                        let old = if o < 288 { self.vdp2.reg(o & !1) } else { 0 };
                        let w = if o & 1 == 0 { old & 0xFF | (v as u16) << 8 } else { old & 0xFF00 | v as u16 & 0xFF };
                        self.vdp2.write_reg(o & !1, w);
                    }
                }
            }
            0x5F => {
                if n == 4 {
                    self.scu_write(cpu, p & 0xFC, v);
                } else {
                    let old = self.scu.regs[(p >> 2 & 63) as usize];
                    let sh = 32 - 8 * n - 8 * (p & 3);
                    let m = (u32::MAX >> (32 - 8 * n)) << sh;
                    self.scu_write(cpu, p & 0xFC, old & !m | v << sh & m);
                }
            }
            0 => {}
            _ => self.note(a, "écriture"),
        }
    }
    fn vdp2_reg(&mut self, o: u32) -> u16 {
        let line = self.line;
        match o {
            4 => {
                // TVSTAT : VBLANK, HBLANK, trame, PAL ; compteurs retenus par EXTEN.
                let disp = self.vdp2.reg(0) & 0x8000 != 0;
                let odd = !self.vdp2.interlaced() || self.vdp2.field == 1;
                (self.vblank || !disp) as u16 * 8 | (self.hblank as u16) << 2 | (odd as u16) << 1 | self.pal as u16 | 0x200
            }
            2 => {
                let at = self.clock() - self.line_start;
                self.vdp2.vcnt_latch = line as u16;
                self.vdp2.hcnt_latch = (at / 2) as u16 & 0x3FF;
                self.vdp2.reg(2)
            }
            6 => self.vdp2.reg(6) & 0x8000,
            8 => self.vdp2.hcnt_latch,
            0x0A => self.vdp2.vcnt_latch,
            _ if o < 288 => self.vdp2.reg(o as usize),
            _ => 0,
        }
    }
    fn vdp1_started(&mut self) {
        if let Some(c) = self.vdp1.busy.take() {
            self.draw_end = Some(self.clock() + c as i64);
        }
    }
    fn cd_update(&mut self) {
        let on = self.cd.irq();
        if on && !self.cd_irq {
            self.scu_raise(scu::CD);
        }
        self.cd_irq = on;
    }

    // --- Temps ---

    fn clock_hz(&self) -> i64 {
        match (self.pal, self.smpc.dot352) {
            (false, false) => 26_874_100,
            (false, true) => 28_636_360,
            (true, false) => 26_687_500,
            (true, true) => 28_437_500,
        }
    }
    /// Avance de tranche en tranche jusqu'à `until`.
    fn run_to(&mut self, until: i64) {
        while self.time < until {
            let t = (self.time + SLICE).min(until);
            let p = self as *mut Sys;
            // SAFETY : les processeurs n'ont pas d'autre emprunt ; le runtime repasse par `sys`.
            unsafe {
                (*p).cpus[0].run(t);
                (*p).cpus[1].run(t);
            }
            let dt = t - self.time;
            self.time = t;
            self.scu_tick(t);
            if self.scu.dsp.d.ex != 0 && !self.scu.dsp.d.pause {
                let p = self as *mut Sys;
                // SAFETY : la DMA du DSP repasse par `owner`.
                unsafe { (*p).scu.dsp.run(&mut (*p).code.jit, (dt / 2) as i32) };
                self.scu_tick(t);
            }
            if self.draw_end.is_some_and(|d| t >= d) {
                self.draw_end = None;
                self.vdp1.finish();
                self.scu_raise(scu::DRAW_END);
            }
            self.smpc_tick(t);
            self.cd.tick(t);
            self.cd_update();
            self.sample_acc += dt * 44_100;
            let hz = self.clock_hz();
            while self.sample_acc >= hz {
                self.sample_acc -= hz;
                self.sound_sample();
            }
            if let Some(c) = self.smpc.clock_change.take() {
                self.change_clock(c);
            }
        }
    }
    fn change_clock(&mut self, fast: bool) {
        self.smpc.dot352 = fast;
        self.cd.clock = self.clock_hz();
        self.cpus[1].on = false;
        self.vdp1.tvmr = 0;
        self.vdp1.ptmr = 0;
        self.vdp1.fbcr = 0;
        self.vdp2.r = [0; 144];
        self.cpus[0].onchip.nmi = true;
        self.cpus[0].recalc();
    }
    fn sound_sample(&mut self) {
        if self.smpc.sound_on {
            self.sound_debt += 256;
            while self.sound_debt > 0 {
                let l = self.scsp.level;
                if l > 0 {
                    let c = self.sound.interrupt(l);
                    self.sound_debt -= c as i32;
                }
                if self.sound.cpu.stopped {
                    self.sound_debt = 0;
                    break;
                }
                self.sound_debt -= self.sound_known.exec(&mut self.sound, &mut self.sound_bus) as i32;
            }
        }
        // Le CD joue : deux secteurs d'avance avant de commencer.
        if !self.cd_started && self.cd.audio.len() >= 1176 {
            self.cd_started = true;
        }
        self.scsp.cd = [0; 2];
        if self.cd_started {
            match self.cd.audio.pop_front() {
                Some(s) => self.scsp.cd = s,
                None => self.cd_started = false,
            }
        }
        self.scsp.sample(&mut self.code.jit);
        if self.scsp.main_irq && !self.sound_irq {
            self.scu_raise(scu::SOUND);
        }
        self.sound_irq = self.scsp.main_irq;
    }
    fn frame(&mut self) {
        if self.reset_asked {
            self.reset_asked = false;
            for c in &mut self.cpus {
                c.on = c.id == 0;
                c.power();
            }
        }
        let lines = if self.pal { 313 } else { 263 };
        let h = self.vdp2.height();
        for y in 0..lines {
            self.line = y;
            let len = if self.smpc.dot352 { 1820 } else { 1708 };
            self.line_start = self.time;
            if y == 0 {
                self.vdp2.flush(&mut self.vdp1);
                self.vdp1.start_display();
                self.vdp1_started();
                self.scu.t0 = 0;
            }
            // Le retour vertical finit une ligne avant l'affichage : l'interruption passe avant l'échange des
            // images du VDP1. Les jeux y lisent la fin du dessin précédent et y demandent l'échange (Radiant
            // Silvergun : 30 images par seconde au lieu de 60 si l'échange est déjà fait).
            if y == lines - 1 {
                self.vblank = false;
                self.vdp2.flush(&mut self.vdp1);
                self.vdp2.field = if self.vdp2.interlaced() { self.vdp2.field ^ 1 } else { 0 };
                self.scu_raise(scu::VBO);
            }
            if y == h {
                self.vblank = true;
                self.vdp2.flush(&mut self.vdp1);
                self.vdp1.end_display();
                self.cpus[1].onchip.vint = true;
                self.cpus[1].recalc();
                self.scu_raise(scu::VBI);
            }
            if y < h {
                let (fb, tvm, die) = (self.vdp1.shown, self.vdp1.tvmr, self.vdp1.fbcr & 8 != 0);
                self.vdp2.line(y, fb, tvm, die);
            }
            let start = self.line_start;
            self.hblank = false;
            self.run_to(start + len * 4 / 5);
            self.hblank = true;
            self.cpus[1].onchip.hint = true;
            self.cpus[1].recalc();
            self.scu_hblank(start + len * 4 / 5);
            self.run_to(start + len);
            self.cpus[1].onchip.hint = false;
        }
        self.cpus[1].onchip.vint = false;
        self.cpus[1].recalc();
        self.vdp2.flush(&mut self.vdp1);
        self.frames += 1;
    }
}

pub struct Saturn {
    sys: Box<Sys>,
    dir: Option<PathBuf>,
    discs: Vec<PathBuf>,
    current: usize,
    shot: Vec<u32>,
    size: (usize, usize),
    title: String,
}

/// Extensions des images de disque.
pub const EXTENSIONS: &[&str] = &["chd", "cue", "m3u", "iso"];

fn find_bios(japan: bool) -> Result<Vec<u8>, String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(f) = std::env::var_os("SATURN_BIOS") {
        let p = PathBuf::from(f);
        if p.is_file() {
            return std::fs::read(&p).map_err(|e| format!("{} : {e}", p.display()));
        }
        dirs.push(p);
    }
    dirs.extend(crate::system::bios_dir());
    dirs.push(PathBuf::from("D:/Documents/RomCloud/_bios"));
    let names: &[&str] = if japan { &["sega_101.bin", "sega1003.bin", "saturn_bios.bin", "mpr-17933.bin"] } else { &["mpr-17933.bin", "sega_101.bin", "saturn_bios.bin"] };
    for n in names {
        for d in &dirs {
            for p in [d.join(n), d.join("kronos").join(n)] {
                if let Ok(b) = std::fs::read(&p) {
                    if b.len() == 0x8_0000 {
                        return Ok(b);
                    }
                }
            }
        }
    }
    Err("BIOS de la Saturn absent (saturn_bios.bin, sega_101.bin ou mpr-17933.bin)".into())
}

/// En-tête Saturn au début d'un disque (reconnaissance d'un fichier).
pub fn is_saturn(path: &Path) -> bool {
    let Ok(list) = disc::list(path) else { return false };
    let Ok(mut d) = Disc::open(&list[0]) else { return false };
    if d.tracks[0].audio {
        return false;
    }
    let s = d.read(0);
    s[16..].starts_with(b"SEGA SEGASATURN") || s[24..].starts_with(b"SEGA SEGASATURN")
}

impl Saturn {
    pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
        let discs = disc::list(path)?;
        let mut d = Disc::open(&discs[0])?;
        let s = *d.read(0);
        let head = if s[24..].starts_with(b"SEGA SEGASATURN") { &s[24..] } else { &s[16..] };
        if !head.starts_with(b"SEGA SEGASATURN") {
            return Err("ce disque n'est pas un disque Saturn".into());
        }
        let text = |a: usize, n: usize| String::from_utf8_lossy(&head[a..a + n]).trim().to_string();
        let region = std::env::var("SATURN_REGION").unwrap_or_else(|_| text(0x40, 16));
        // Région : Japon, Amérique du Nord, Europe, dans cet ordre de préférence.
        let (area, japan) = if region.contains('J') {
            (1, true)
        } else if region.contains('U') {
            (4, false)
        } else if region.contains('E') {
            (0xC, false)
        } else if region.contains('T') {
            (2, true)
        } else {
            (4, false)
        };
        let title = format!("{} ({} {})", text(0x60, 112), text(0x20, 10), text(0x40, 16));
        let bios = find_bios(japan)?;
        let sources = concat!(include_str!("sh2_recomp.rs"), include_str!("sh2.rs"), include_str!("code.rs"));
        let hash = d.fingerprint() ^ crate::jit::hash(sources.as_bytes()).rotate_left(17) ^ crate::jit::hash(&bios).rotate_left(31);
        let mut sys = Sys::new(bios, Some(d), area, dir, hash)?;
        if let Some(b) = dir.and_then(|d| std::fs::read(d.join("backup.bin")).ok()) {
            if b.len() == 0x8000 {
                sys.backup[..0x8000].copy_from_slice(&b);
            }
        }
        sys.start_ahead();
        Ok(Box::new(Saturn { sys, dir: dir.map(Path::to_path_buf), discs, current: 0, shot: vec![0xFF00_0000; 320 * 224], size: (320, 224), title }))
    }
}

impl Machine for Saturn {
    fn info(&self) -> SystemInfo {
        let fps = if self.sys.pal { 50.0 } else { 59.83 };
        SystemInfo { width: self.size.0 as u32, height: self.size.1 as u32, fps, sample_rate: 44100 }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.sys.smpc.buttons = buttons;
        self.sys.frame();
        if let Some(g) = &mut self.sys.vdp1.gpu {
            // L'image reste sur le processeur graphique (vue) ou en est relue.
            g.present(&mut self.shot);
            self.size = g.out_size();
            self.shot.resize(self.size.0 * self.size.1, 0xFF00_0000);
            return;
        }
        let (w, h) = self.sys.vdp2.size;
        self.size = (w, h);
        self.shot.clear();
        for y in 0..h {
            self.shot.extend_from_slice(&self.sys.vdp2.frame[y * vdp2::MAX_W..][..w]);
        }
    }
    fn frame(&self) -> &[u32] {
        &self.shot
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.sys.scsp.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        Some(self.sys.backup[..0x8000].to_vec())
    }
    fn load_ram(&mut self, data: &[u8]) {
        if data.len() == 0x8000 {
            self.sys.backup[..0x8000].copy_from_slice(data);
        }
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.sys.code.save();
        if let Some(d) = &self.dir {
            let _ = std::fs::write(d.join("backup.bin"), &self.sys.backup[..0x8000]);
        }
        if let Some(p) = std::env::var_os("SATURN_DUMP") {
            let p = PathBuf::from(p);
            let s = &self.sys;
            let regs: Vec<u8> = s.vdp2.r.iter().flat_map(|r| r.to_be_bytes()).collect();
            let fb: Vec<u8> = s.vdp1.fb[s.vdp1.shown].iter().flat_map(|r| r.to_be_bytes()).collect();
            let list: [(&str, &[u8]); 8] = [("hwram", &s.hwram), ("lwram", &s.lwram), ("vdp1", &s.vdp1.vram), ("vdp2", &s.vdp2.vram), ("cram", &s.vdp2.cram), ("regs", &regs), ("fb", &fb), ("sound", &s.scsp.ram)];
            for (n, d) in list {
                let _ = std::fs::write(p.join(format!("{n}.bin")), d);
            }
        }
    }
    fn stats(&self) -> String {
        let s = &self.sys;
        if s.trace {
            for c in &s.cpus {
                let o = &c.onchip;
                println!("SH-2 {} : PC {:08X} {:X?} TIER {:02X} FTCSR {:02X} TCR {:02X} OCR {:04X?} IPR {:04X} {:04X} VCR {:04X} {:04X} DMA {:X?} {:X}", c.id, c.pc, &c.r[..26], o.tier, o.ftcsr, o.tcr, o.ocr, o.ipra, o.iprb, o.vcrc, o.vcrd, o.dma, o.dmaor);
            }
            println!("SCU IMS {:08X} IST {:08X} DMA {:X?} T0 {} T1 {} mode {:X}", s.scu.ims, s.scu.ist, s.scu.dma, s.scu.t0c, s.scu.t1s, s.scu.t1md);
        }
        format!(
            "{} : SH-2 {} et {} blocs exécutés, {} traduits, d'avance {:?}, {} relus, {} oublis ; maître {:08X}, esclave {:08X} ({}), 68000 {:06X} {} ; VDP1 {} dessins {} commandes {} points ; VDP2 {} lignes en {} fois ; DMA {} ; {} secteurs{}",
            self.title,
            s.cpus[0].blocks_run,
            s.cpus[1].blocks_run,
            s.code.jit.compiled,
            s.code.ahead.as_ref().map(|a| a.stats),
            s.code.loaded,
            s.code.invalidations,
            s.cpus[0].pc,
            s.cpus[1].pc,
            if s.cpus[1].on { "en marche" } else { "arrêté" },
            s.sound.cpu.pc,
            s.sound.blocks.stats(),
            s.vdp1.draws,
            s.vdp1.commands,
            s.vdp1.pixels,
            s.vdp2.line_count,
            s.vdp2.flushes,
            s.scu.dmas,
            s.cd.sectors,
            match &s.vdp1.gpu {
                Some(g) => format!(" ; {}", g.stats_line()),
                None => String::new(),
            }
        )
    }
    fn set_internal_scale(&mut self, k: u32) {
        let v = &mut self.sys.vdp1;
        if let Some(g) = &mut v.gpu {
            g.set_scale(k, &mut v.fb);
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.sys.vdp1.gpu.as_mut().map(|g| g.view())
    }
    fn set_verify(&mut self, on: bool) {
        self.sys.verify = on;
        self.sys.scu.dsp.verify = on;
    }
    fn verify_report(&self) -> Vec<String> {
        let c = &self.sys.check;
        let d = &self.sys.scu.dsp;
        let mut v = vec![format!("SH-2 : {} blocs, {} sans comparaison (matériel), {} différents", c.0, c.1, c.2), format!("DSP de la SCU : {} blocs comparés, {} différents", d.checked, d.bad)];
        v.extend(c.3.clone());
        v
    }
    fn disc_count(&self) -> usize {
        self.discs.len()
    }
    fn set_disc(&mut self, i: usize) {
        if i < self.discs.len() && i != self.current {
            self.current = i;
            self.sys.cd.swap(Disc::open(&self.discs[i]).ok());
        }
    }
}
