//! Système de la DS autour des deux processeurs : accès mémoire lents, registres d'entrée-sortie, DMA,
//! minuteries, FIFO entre processeurs, interruptions, division et racine carrée.
//! Indices : processeur 0 = ARM9, 1 = ARM7. Temps en cycles du bus (33,51 MHz).
use std::collections::VecDeque;

use super::cart::Cart;
use super::geom::Geometry;
use super::gpu2d::Gpu;
use super::mem::{self, Mem};
use super::spi::{Rtc, Spi};
use super::spu::Spu;
use crate::arm::SLOW;

pub const IRQ_VBLANK: u32 = 0;
pub const IRQ_HBLANK: u32 = 1;
pub const IRQ_VCOUNT: u32 = 2;
pub const IRQ_TIMER0: u32 = 3;
pub const IRQ_DMA0: u32 = 8;
pub const IRQ_KEYPAD: u32 = 12;
pub const IRQ_IPCSYNC: u32 = 16;
pub const IRQ_FIFO_EMPTY: u32 = 17;
pub const IRQ_FIFO_RECV: u32 = 18;
pub const IRQ_CART: u32 = 19;
pub const IRQ_GXFIFO: u32 = 21;
pub const IRQ_SPI: u32 = 23;

pub const NEVER: u64 = u64::MAX;

#[derive(Clone, Copy, Default)]
pub struct Timer {
    pub reload: u16,
    pub ctl: u16,
    /// Valeur à l'instant `since`.
    value: u32,
    since: u64,
    /// Instant du prochain débordement (NEVER : arrêtée ou en cascade).
    pub next: u64,
}

#[derive(Clone, Copy, Default)]
pub struct Dma {
    sad: u32,
    dad: u32,
    pub cnt: u32,
    src: u32,
    dst: u32,
    left: u32,
}

pub struct Sys {
    pub mem: Mem,
    pub pal: Vec<u8>,
    pub pal_dirty: bool,
    pub oam: Vec<u8>,
    pub gpu: Gpu,
    pub gx: Geometry,
    pub spu: Spu,
    pub cart: Cart,
    pub spi: Spi,
    pub rtc: Rtc,
    /// Instant de l'accès en cours.
    pub t: u64,
    pub ime: [bool; 2],
    pub ie: [u32; 2],
    pub iflag: [u32; 2],
    pub halted: [bool; 2],
    /// Le bloc en cours doit sortir (interruption, arrêt, code réécrit, tables changées…).
    pub stop: [bool; 2],
    /// Cycles de bus pris par les DMA, à ajouter au temps du processeur.
    pub stolen: [u64; 2],
    pub timers: [[Timer; 4]; 2],
    pub next_timer: u64,
    pub dma: [[Dma; 4]; 2],
    dma_fill: [u32; 4],
    dma_busy: [bool; 2],
    fifo: [VecDeque<u32>; 2],
    fifo_cnt: [u16; 2],
    fifo_last: [u32; 2],
    fifo_err: [bool; 2],
    sync: [u16; 2],
    pub keys: u16,
    pub extkeys: u16,
    keycnt: [u16; 2],
    exmem: [u16; 2],
    pub postflg: [u8; 2],
    powcnt2: u16,
    biosprot: u32,
    rcnt: u16,
    div: [u32; 8],
    divcnt: u16,
    sqrt: [u32; 3],
    sqrtcnt: u16,
    pub cart_ready: u64,
    cart_go: bool,
    pub vcount: u16,
    pub dispstat: [u16; 2],
    /// Écritures sur du code traduit (position dans l'arène, taille).
    pub dirty_code: Vec<(u32, u32)>,
    wifi: Vec<u16>,
    pub log_io: bool,
    log_seen: std::collections::HashSet<u32>,
}

impl Sys {
    pub fn new(rom: Vec<u8>) -> Sys {
        Sys {
            mem: Mem::new(),
            pal: vec![0; 0x800],
            pal_dirty: true,
            oam: vec![0; 0x800],
            gpu: Gpu::new(),
            gx: Geometry::new(),
            spu: Spu::new(),
            cart: Cart::new(rom),
            spi: Spi::new(),
            rtc: Rtc::new(),
            t: 0,
            ime: [false; 2],
            ie: [0; 2],
            iflag: [0; 2],
            halted: [false; 2],
            stop: [false; 2],
            stolen: [0; 2],
            timers: [[Timer { next: NEVER, ..Default::default() }; 4]; 2],
            next_timer: NEVER,
            dma: Default::default(),
            dma_fill: [0; 4],
            dma_busy: [false; 2],
            fifo: Default::default(),
            fifo_cnt: [0; 2],
            fifo_last: [0; 2],
            fifo_err: [false; 2],
            sync: [0; 2],
            keys: 0x3FF,
            extkeys: 0x7F,
            keycnt: [0; 2],
            exmem: [0x6000; 2],
            postflg: [0; 2],
            powcnt2: 1,
            biosprot: 0x1204,
            rcnt: 0x8000,
            div: [0; 8],
            divcnt: 0,
            sqrt: [0; 3],
            sqrtcnt: 0,
            cart_ready: NEVER,
            cart_go: false,
            vcount: 0,
            dispstat: [0; 2],
            dirty_code: Vec::new(),
            wifi: vec![0; 0x4000],
            log_io: std::env::var("NDS_LOG_IO").is_ok(),
            log_seen: Default::default(),
        }
    }

    // --- Interruptions ---

    pub fn irq(&mut self, cpu: usize, bit: u32) {
        self.iflag[cpu] |= 1 << bit;
        self.check_irq(cpu);
    }
    pub fn irq_pending(&self, cpu: usize) -> bool {
        self.ime[cpu] && self.ie[cpu] & self.iflag[cpu] != 0
    }
    fn check_irq(&mut self, cpu: usize) {
        if self.ie[cpu] & self.iflag[cpu] != 0 {
            // L'ARM9 ne se réveille que si IME est levé ; l'ARM7 toujours.
            if cpu == 1 || self.ime[0] {
                self.halted[cpu] = false;
            }
            if self.ime[cpu] {
                self.stop[cpu] = true;
            }
        }
    }

    // --- Accès ---

    /// Accès d'un processeur par le chemin lent (adresse alignée sur la taille).
    pub fn read(&mut self, cpu: usize, a: u32, size: u32) -> u32 {
        if cpu == 0 {
            if self.mem.itcm_hit(a) && self.mem.cp15_ctl & 1 << 19 == 0 {
                return self.mem.rd((mem::ITCM + (a & 0x7FFF)) as usize, size);
            }
            if self.mem.dtcm_hit(a) && self.mem.cp15_ctl & 1 << 17 == 0 {
                return self.mem.rd((mem::DTCM + (a & 0x3FFF)) as usize, size);
            }
        }
        let e = self.mem.maps[cpu][0][(a >> 14) as usize];
        if e != SLOW {
            return self.mem.rd((e + (a & 0x3FFF)) as usize, size);
        }
        self.read_ext(cpu, a, size)
    }
    pub fn write(&mut self, cpu: usize, a: u32, size: u32, v: u32) {
        if cpu == 0 {
            if self.mem.itcm_hit(a) {
                return self.store((mem::ITCM + (a & 0x7FFF)) as usize, size, v);
            }
            if self.mem.dtcm_hit(a) {
                return self.store((mem::DTCM + (a & 0x3FFF)) as usize, size, v);
            }
        }
        self.write_ext(cpu, a, size, v)
    }
    /// Écriture en mémoire, avec suivi du code traduit (un bit par demi-mot de la tranche de 16 octets).
    fn store(&mut self, off: usize, size: u32, v: u32) {
        let m = self.mem.code_map[off >> 4];
        if m != 0 {
            let bits = match size {
                4 => 3u32 << ((off >> 1) & 6),
                _ => 1 << ((off >> 1) & 7),
            };
            if m as u32 & bits != 0 {
                self.dirty_code.push((off as u32, size));
                self.stop = [true; 2];
            }
        }
        self.mem.wr(off, size, v);
    }
    /// Accès hors TCM (DMA compris).
    fn read_ext(&mut self, cpu: usize, a: u32, size: u32) -> u32 {
        match a >> 24 {
            2 => self.mem.rd((a & (mem::MAIN_SIZE - 1)) as usize, size),
            3 => {
                let o = self.wram(cpu, a);
                o.map_or(0, |o| self.mem.rd(o, size))
            }
            4 => self.io_read(cpu, a, size),
            5 if cpu == 0 => get(&self.pal, (a & 0x7FF) as usize, size),
            6 => {
                let (z, p) = if cpu == 0 { self.mem.vram9(a) } else { (&self.mem.arm7, (a >> 14 & 15) as usize) };
                let m = z.masks[p];
                self.mem.zone_read(m, p, a, size)
            }
            7 if cpu == 0 => get(&self.oam, (a & 0x7FF) as usize, size),
            8..=0xA => [0xFF, 0xFFFF, 0xFFFF_FFFF][(size / 2) as usize],
            0 if cpu == 1 && a < 0x4000 => self.mem.rd((mem::BIOS7 + a) as usize, size),
            0xFF if cpu == 0 && a >= 0xFFFF_0000 && a & 0xFFFF < 0x4000 => self.mem.rd((mem::BIOS9 + (a & 0x3FFF)) as usize, size),
            _ => 0,
        }
    }
    fn wram(&self, cpu: usize, a: u32) -> Option<usize> {
        let w = self.mem.wramcnt & 3;
        Some(if cpu == 0 {
            match w {
                0 => mem::SWRAM + (a & 0x7FFF),
                1 => mem::SWRAM + 0x4000 + (a & 0x3FFF),
                2 => mem::SWRAM + (a & 0x3FFF),
                _ => return None,
            }
        } else if a & 0x80_0000 != 0 {
            mem::WRAM7 + (a & 0xFFFF)
        } else {
            match w {
                0 => mem::WRAM7 + (a & 0xFFFF),
                1 => mem::SWRAM + (a & 0x3FFF),
                2 => mem::SWRAM + 0x4000 + (a & 0x3FFF),
                _ => mem::SWRAM + (a & 0x7FFF),
            }
        } as usize)
    }
    fn write_ext(&mut self, cpu: usize, a: u32, size: u32, v: u32) {
        match a >> 24 {
            2 => self.store((a & (mem::MAIN_SIZE - 1)) as usize, size, v),
            3 => {
                if let Some(o) = self.wram(cpu, a) {
                    self.store(o, size, v);
                }
            }
            4 => self.io_write(cpu, a, size, v),
            5 if cpu == 0 && size > 1 => {
                self.pal_dirty = true;
                put(&mut self.pal, (a & 0x7FF) as usize, size, v);
            }
            6 => {
                if cpu == 0 && size == 1 {
                    return;
                }
                let (z, p) = if cpu == 0 { self.mem.vram9(a) } else { (&self.mem.arm7, (a >> 14 & 15) as usize) };
                for off in Mem::zone_targets(z.masks[p], p, a) {
                    self.store(off, size, v);
                }
            }
            7 if cpu == 0 && size > 1 => put(&mut self.oam, (a & 0x7FF) as usize, size, v),
            _ => {}
        }
    }

    // --- Entrées-sorties ---

    fn note(&mut self, cpu: usize, a: u32, w: bool, v: u32) {
        if self.log_io && self.log_seen.insert(a | (cpu as u32) << 31 | (w as u32) << 30) {
            eprintln!("E/S inconnue : ARM{} {} {a:08X} {v:08X}", [9, 7][cpu], if w { "écrit" } else { "lit" });
        }
    }
    pub fn io_read(&mut self, cpu: usize, a: u32, size: u32) -> u32 {
        if a & 0x00F0_0000 != 0 {
            return match a {
                0x0410_0000..=0x0410_0003 => self.fifo_read(cpu),
                0x0410_0010..=0x0410_0013 => self.cart_read(),
                0x0480_0000..=0x048F_FFFF if cpu == 1 => self.wifi_read(a, size),
                _ => 0,
            };
        }
        if cpu == 1 && a & 0xFFFF_FF00 == 0x0400_0400 || cpu == 1 && a & 0xFFFF_FF00 == 0x0400_0500 {
            return self.spu.read(a & 0x1FF, size);
        }
        if cpu == 0 && (0x0400_0320..0x0400_06A4).contains(&a) {
            return self.gx.read(a & !3) >> ((a & 3) * 8) & mask(size);
        }
        let v = match size {
            4 => self.io16(cpu, a) as u32 | (self.io16(cpu, a + 2) as u32) << 16,
            2 => self.io16(cpu, a) as u32,
            _ => self.io16(cpu, a & !1) as u32 >> ((a & 1) * 8) & 0xFF,
        };
        v
    }
    fn io16(&mut self, cpu: usize, a: u32) -> u16 {
        let hi = a & 2 != 0;
        let part = |v: u32| if hi { (v >> 16) as u16 } else { v as u16 };
        match a & 0xFFFFFF {
            0x004 => self.dispstat[cpu] | (self.vcount & 0x100) >> 1 & 0,
            0x006 => self.vcount,
            o @ (0x000..=0x06F | 0x1000..=0x106F) if cpu == 0 => {
                let (e, r) = ((o >> 12) as usize, (o & 0xFFF) as usize);
                self.gpu.read_reg(e, r)
            }
            o @ 0x0B0..=0x0DF => {
                let d = &self.dma[cpu][((o - 0xB0) / 12) as usize];
                let v = [d.sad, d.dad, d.cnt][((o - 0xB0) % 12 / 4) as usize];
                if (o - 0xB0) % 12 < 8 && cpu == 1 {
                    0
                } else {
                    part(v >> if (o - 0xB0) % 4 >= 2 && !hi { 16 } else { 0 })
                }
            }
            o @ 0x0E0..=0x0EF if cpu == 0 => part(self.dma_fill[((o - 0xE0) / 4) as usize]),
            o @ 0x100..=0x10F => {
                let i = ((o - 0x100) / 4) as usize;
                if hi {
                    self.timers[cpu][i].ctl
                } else {
                    self.timer_value(cpu, i)
                }
            }
            0x130 => self.keys,
            0x132 => self.keycnt[cpu],
            0x134 if cpu == 1 => self.rcnt,
            0x136 if cpu == 1 => self.extkeys,
            0x138 if cpu == 1 => self.rtc.io,
            0x180 => self.sync[cpu] & 0x4F00 | self.sync[1 - cpu] >> 8 & 15,
            0x184 => self.fifo_status(cpu),
            0x1A0 => self.cart.auxcnt,
            0x1A2 => self.cart.auxdata as u16,
            0x1A4 => self.cart.romctrl as u16,
            0x1A6 => (self.cart.romctrl >> 16) as u16,
            o @ 0x1A8..=0x1AF => u16::from_le_bytes([self.cart.cmd[(o - 0x1A8) as usize], self.cart.cmd[(o - 0x1A7) as usize]]),
            0x1C0 if cpu == 1 => self.spi.cnt,
            0x1C2 if cpu == 1 => self.spi.data as u16,
            0x204 => self.exmem[cpu] & if cpu == 1 { 0x7F } else { 0xFFFF } | if cpu == 1 { self.exmem[0] & 0xFF80 } else { 0 },
            0x208 => self.ime[cpu] as u16,
            0x20A => 0,
            0x210 | 0x212 => part(self.ie[cpu]),
            0x214 | 0x216 => part(self.iflag[cpu]),
            0x240 if cpu == 1 => {
                let m = |b: usize| (self.mem.vramcnt[b] & 0x87 == 0x82) as u16;
                m(2) | m(3) << 1 | (self.mem.wramcnt as u16) << 8
            }
            0x246 if cpu == 0 => (self.mem.wramcnt as u16) << 8,
            o @ 0x240..=0x249 if cpu == 0 => {
                let i = (o - 0x240) as usize;
                let g = |i: usize| match i {
                    0..=6 => self.mem.vramcnt[i],
                    7 => self.mem.wramcnt,
                    8 | 9 => self.mem.vramcnt[i - 1],
                    _ => 0,
                };
                u16::from_le_bytes([g(i), g(i + 1)])
            }
            0x280 if cpu == 0 => self.divcnt & 3 | if self.div[2] | self.div[3] == 0 { 0x4000 } else { 0 },
            0x282 => 0,
            o @ 0x290..=0x2AF if cpu == 0 => part(self.div[((o - 0x290) / 4) as usize]),
            0x2B0 if cpu == 0 => self.sqrtcnt & 1,
            0x2B2 => 0,
            o @ 0x2B4..=0x2BF if cpu == 0 => part(self.sqrt[((o - 0x2B4) / 4) as usize]),
            0x300 => self.postflg[cpu] as u16,
            0x304 if cpu == 0 => self.gpu.powcnt,
            0x304 => self.powcnt2,
            0x308 if cpu == 1 => self.biosprot as u16,
            o => {
                self.note(cpu, o | 0x0400_0000, false, 0);
                0
            }
        }
    }
    pub fn io_write(&mut self, cpu: usize, a: u32, size: u32, v: u32) {
        if a & 0x00F0_0000 != 0 {
            if (0x0480_0000..0x0490_0000).contains(&a) && cpu == 1 {
                self.wifi_write(a, v, size);
            }
            return;
        }
        if cpu == 1 && (0x0400_0400..0x0400_0520).contains(&a) {
            self.sync_sound();
            self.spu.write(a & 0x1FF, size, v, self.t);
            return;
        }
        let o = a & 0xFFFFFF;
        if cpu == 0 && (0x320..0x6A4).contains(&o) {
            self.gx_write(o, size, v);
            return;
        }
        if size == 4 && o == 0x188 {
            self.fifo_write(cpu, v);
            return;
        }
        match size {
            4 => {
                self.io_w16(cpu, o, v as u16, 0xFFFF);
                self.io_w16(cpu, o + 2, (v >> 16) as u16, 0xFFFF);
            }
            2 => self.io_w16(cpu, o, v as u16, 0xFFFF),
            _ if o & 1 == 0 => self.io_w16(cpu, o, v as u16 & 0xFF, 0xFF),
            _ => self.io_w16(cpu, o & !1, (v as u16 & 0xFF) << 8, 0xFF00),
        }
    }
    fn io_w16(&mut self, cpu: usize, o: u32, v: u16, m: u16) {
        let mix = |old: u16| old & !m | v & m;
        let mix32 = |old: u32| if o & 2 != 0 { old & !((m as u32) << 16) | ((v & m) as u32) << 16 } else { old & !(m as u32) | (v & m) as u32 };
        match o {
            0x004 => self.dispstat[cpu] = self.dispstat[cpu] & 7 | mix(self.dispstat[cpu]) & 0xFFB8,
            0x000..=0x06F | 0x1000..=0x106F if cpu == 0 => {
                let e = (o >> 12) as usize;
                if o & 0xFFF == 0x6C || o & 0xFFF < 0x58 || o & 0xFFF == 0x60 || o & 0xFFF >= 0x64 {
                    self.gpu.write_reg(e, (o & 0xFFF) as usize, v, m);
                    if o == 0x60 {
                        self.gx.disp3dcnt = self.gpu.reg16(0, 0x60);
                    }
                }
            }
            0x0B0..=0x0DF => {
                let i = ((o - 0xB0) / 12) as usize;
                let r = (o - 0xB0) % 12;
                let sh = if r & 2 != 0 { 16 } else { 0 };
                let set = |old: u32| old & !((m as u32) << sh) | ((v & m) as u32) << sh;
                let d = &mut self.dma[cpu][i];
                match r / 4 {
                    0 => d.sad = set(d.sad),
                    1 => d.dad = set(d.dad),
                    _ => {
                        let old = d.cnt;
                        d.cnt = set(d.cnt);
                        if r & 2 != 0 {
                            self.dma_control(cpu, i, old);
                        }
                    }
                }
            }
            0x0E0..=0x0EF if cpu == 0 => {
                let i = ((o - 0xE0) / 4) as usize;
                self.dma_fill[i] = mix32(self.dma_fill[i]);
            }
            0x100..=0x10F => {
                let i = ((o - 0x100) / 4) as usize;
                if o & 2 == 0 {
                    self.timers[cpu][i].reload = mix(self.timers[cpu][i].reload);
                } else if m & 0xFF != 0 {
                    self.timer_control(cpu, i, v & 0xC7);
                }
            }
            0x132 => {
                self.keycnt[cpu] = mix(self.keycnt[cpu]);
                self.check_keys();
            }
            0x134 if cpu == 1 => self.rcnt = mix(self.rcnt),
            0x138 if cpu == 1 => {
                let n = mix(self.rtc.io);
                self.rtc.write(n);
            }
            0x180 => {
                let n = mix(self.sync[cpu]);
                self.sync[cpu] = n & 0x4F00;
                if n & 0x2000 != 0 && self.sync[1 - cpu] & 0x4000 != 0 {
                    self.irq(1 - cpu, IRQ_IPCSYNC);
                }
            }
            0x184 => {
                let old = self.fifo_cnt[cpu];
                let n = mix(old & !0x4008);
                if n & 8 != 0 {
                    self.fifo[cpu].clear();
                    self.fifo_last[cpu] = 0;
                }
                if n & 0x4000 != 0 && m & 0x4000 != 0 {
                    self.fifo_err[cpu] = false;
                }
                self.fifo_cnt[cpu] = n & 0x8404;
                if n & 4 != 0 && old & 4 == 0 && self.fifo[cpu].is_empty() {
                    self.irq(cpu, IRQ_FIFO_EMPTY);
                }
                if n & 0x400 != 0 && old & 0x400 == 0 && !self.fifo[1 - cpu].is_empty() {
                    self.irq(cpu, IRQ_FIFO_RECV);
                }
            }
            0x188 => self.fifo_write(cpu, v as u32),
            0x1A0 => {
                let old = self.cart.auxcnt;
                self.cart.auxcnt = mix(old) & 0xE043;
                // Port ou mode changé : la puce de sauvegarde est relâchée.
                if old & 0x2000 != 0 && self.cart.auxcnt & 0x2000 == 0 {
                    self.cart.backup.deselect();
                }
            }
            0x1A2 => {
                if m & 0xFF != 0 && self.cart.auxcnt & 0xA000 == 0xA000 {
                    self.cart.auxdata = self.cart.backup.transfer(v as u8, self.cart.auxcnt & 0x40 != 0);
                }
            }
            0x1A4 => self.cart.romctrl = self.cart.romctrl & 0xFFFF_0000 | mix(self.cart.romctrl as u16) as u32 & 0x7FFF,
            0x1A6 => {
                let old = self.cart.romctrl;
                let n = old & 0x80FF_FFFF & !0x5F00_0000 | (mix((old >> 16) as u16) as u32) << 16;
                self.cart.romctrl = n & !0x0080_0000 | old & 0x0080_0000 | old & 0x2000_0000;
                if n & 0x8000_0000 != 0 && old & 0x8000_0000 == 0 {
                    self.cart_start();
                } else {
                    self.cart.romctrl = self.cart.romctrl & 0x7FFF_FFFF | old & 0x8000_0000;
                }
            }
            0x1A8..=0x1AF => {
                let i = (o - 0x1A8) as usize;
                if m & 0xFF != 0 {
                    self.cart.cmd[i] = v as u8;
                }
                if m & 0xFF00 != 0 {
                    self.cart.cmd[i + 1] = (v >> 8) as u8;
                }
            }
            0x1C0 if cpu == 1 => {
                let n = mix(self.spi.cnt);
                self.spi.write_cnt(n);
            }
            0x1C2 if cpu == 1 => {
                if m & 0xFF != 0 {
                    self.spi.write(v as u8);
                    if self.spi.cnt & 0x4000 != 0 {
                        self.irq(1, IRQ_SPI);
                    }
                }
            }
            0x204 => self.exmem[cpu] = mix(self.exmem[cpu]),
            0x208 => {
                if m & 0xFF != 0 {
                    self.ime[cpu] = v & 1 != 0;
                    self.check_irq(cpu);
                }
            }
            0x210 | 0x212 => {
                self.ie[cpu] = mix32(self.ie[cpu]);
                self.check_irq(cpu);
            }
            0x214 | 0x216 => {
                let clear = ((v & m) as u32) << if o & 2 != 0 { 16 } else { 0 };
                self.iflag[cpu] &= !clear;
                if cpu == 0 && clear & 1 << IRQ_GXFIFO != 0 {
                    self.gx_irq();
                }
            }
            0x240..=0x249 if cpu == 0 => {
                for k in 0..2 {
                    if m >> (8 * k) & 0xFF != 0 {
                        let b = (v >> (8 * k)) as u8;
                        match (o - 0x240 + k) as usize {
                            i @ 0..=6 => self.mem.set_vramcnt(i, b),
                            7 => self.mem.set_wramcnt(b),
                            i @ (8 | 9) => self.mem.set_vramcnt(i - 1, b),
                            _ => {}
                        }
                    }
                }
                self.stop[0] |= self.mem.remapped;
            }
            0x280 if cpu == 0 => {
                self.divcnt = mix(self.divcnt);
                self.divide();
            }
            0x290..=0x29F if cpu == 0 => {
                let i = ((o - 0x290) / 4) as usize;
                self.div[i] = mix32(self.div[i]);
                self.divide();
            }
            0x2B0 if cpu == 0 => {
                self.sqrtcnt = mix(self.sqrtcnt);
                self.square_root();
            }
            0x2B8..=0x2BF if cpu == 0 => {
                let i = ((o - 0x2B4) / 4) as usize;
                self.sqrt[i] = mix32(self.sqrt[i]);
                self.square_root();
            }
            0x300 => {
                if m & 0xFF != 0 {
                    self.postflg[cpu] |= v as u8 & 1;
                }
                // HALTCNT : 2 arrêt, 3 sommeil.
                if cpu == 1 && m & 0xFF00 != 0 {
                    match v >> 14 {
                        2 | 3 => {
                            self.halted[1] = true;
                            self.stop[1] = true;
                            self.check_irq(1);
                        }
                        _ => {}
                    }
                }
            }
            0x304 if cpu == 0 => self.gpu.powcnt = mix(self.gpu.powcnt),
            0x304 => self.powcnt2 = mix(self.powcnt2),
            0x308 if cpu == 1 => {}
            0x006 | 0x130 | 0x136 | 0x20A | 0x282 | 0x306 | 0x2A0..=0x2AF | 0x2B2..=0x2B7 => {}
            _ => self.note(cpu, o | 0x0400_0000, true, v as u32),
        }
    }

    // --- FIFO entre processeurs (fifo[c] : envoyé par c) ---

    fn fifo_status(&self, cpu: usize) -> u16 {
        let (tx, rx) = (&self.fifo[cpu], &self.fifo[1 - cpu]);
        self.fifo_cnt[cpu]
            | tx.is_empty() as u16
            | ((tx.len() >= 16) as u16) << 1
            | (rx.is_empty() as u16) << 8
            | ((rx.len() >= 16) as u16) << 9
            | (self.fifo_err[cpu] as u16) << 14
    }
    fn fifo_write(&mut self, cpu: usize, v: u32) {
        if self.fifo_cnt[cpu] & 0x8000 == 0 {
            return;
        }
        if self.fifo[cpu].len() >= 16 {
            self.fifo_err[cpu] = true;
            return;
        }
        self.fifo[cpu].push_back(v);
        if self.fifo[cpu].len() == 1 && self.fifo_cnt[1 - cpu] & 0x400 != 0 {
            self.irq(1 - cpu, IRQ_FIFO_RECV);
        }
        // L'autre processeur répond souvent aussitôt : la tranche en cours s'arrête là.
        self.stop[cpu] = true;
    }
    fn fifo_read(&mut self, cpu: usize) -> u32 {
        let other = 1 - cpu;
        if self.fifo_cnt[cpu] & 0x8000 == 0 {
            return self.fifo[other].front().copied().unwrap_or(self.fifo_last[other]);
        }
        match self.fifo[other].pop_front() {
            Some(v) => {
                self.fifo_last[other] = v;
                if self.fifo[other].is_empty() && self.fifo_cnt[other] & 4 != 0 {
                    self.irq(other, IRQ_FIFO_EMPTY);
                }
                v
            }
            None => {
                self.fifo_err[cpu] = true;
                self.fifo_last[other]
            }
        }
    }

    // --- Division et racine carrée (résultat immédiat) ---

    fn divide(&mut self) {
        let d = &mut self.div;
        let n64 = (d[0] as u64 | (d[1] as u64) << 32) as i64;
        let d64 = (d[2] as u64 | (d[3] as u64) << 32) as i64;
        let (num, den) = match self.divcnt & 3 {
            0 => (d[0] as i32 as i64, d[2] as i32 as i64),
            1 | 3 => (n64, d[2] as i32 as i64),
            _ => (n64, d64),
        };
        let (mut q, r) = if den == 0 {
            (if num < 0 { 1 } else { -1 }, num)
        } else {
            (num.wrapping_div(den), num.wrapping_rem(den))
        };
        if self.divcnt & 3 == 0 {
            if den == 0 {
                // Le mot haut du quotient est inversé.
                q ^= -1i64 << 32;
            } else if num == i32::MIN as i64 && den == -1 {
                q = 0x8000_0000;
            }
        }
        for (i, v) in [q as u64, r as u64].into_iter().enumerate() {
            d[4 + 2 * i] = v as u32;
            d[5 + 2 * i] = (v >> 32) as u32;
        }
    }
    fn square_root(&mut self) {
        let v = if self.sqrtcnt & 1 != 0 { self.sqrt[1] as u64 | (self.sqrt[2] as u64) << 32 } else { self.sqrt[1] as u64 };
        let mut r = (v as f64).sqrt() as u64;
        while r.checked_mul(r).is_none_or(|s| s > v) {
            r -= 1;
        }
        while (r + 1).checked_mul(r + 1).is_some_and(|s| s <= v) {
            r += 1;
        }
        self.sqrt[0] = r as u32;
    }

    // --- Minuteries ---

    fn timer_shift(ctl: u16) -> u32 {
        [0, 6, 8, 10][(ctl & 3) as usize]
    }
    fn counts(t: &Timer, i: usize) -> bool {
        t.ctl & 0x80 != 0 && (i == 0 || t.ctl & 4 == 0)
    }
    fn timer_value(&self, cpu: usize, i: usize) -> u16 {
        let t = &self.timers[cpu][i];
        if Self::counts(t, i) {
            (t.value as u64 + (self.t.saturating_sub(t.since) >> Self::timer_shift(t.ctl))).min(0xFFFF) as u16
        } else {
            t.value as u16
        }
    }
    fn timer_control(&mut self, cpu: usize, i: usize, ctl: u16) {
        let v = self.timer_value(cpu, i);
        let now = self.t;
        let t = &mut self.timers[cpu][i];
        let started = ctl & 0x80 != 0 && t.ctl & 0x80 == 0;
        t.ctl = ctl;
        t.value = if started { t.reload as u32 } else { v as u32 };
        t.since = now;
        self.schedule_timer(cpu, i);
    }
    fn schedule_timer(&mut self, cpu: usize, i: usize) {
        let t = &mut self.timers[cpu][i];
        t.next = if Self::counts(t, i) { t.since + ((0x1_0000 - t.value as u64) << Self::timer_shift(t.ctl)) } else { NEVER };
        self.next_timer = self.timers.iter().flatten().map(|t| t.next).min().unwrap();
        // Échéance peut-être plus proche que la fin de la tranche.
        self.stop[cpu] = true;
    }
    /// Débordements arrivés à `now`.
    pub fn run_timers(&mut self, now: u64) {
        while self.next_timer <= now {
            for cpu in 0..2 {
                for i in 0..4 {
                    if self.timers[cpu][i].next <= now {
                        let t = &mut self.timers[cpu][i];
                        t.since = t.next;
                        t.value = t.reload as u32;
                        t.next += (0x1_0000 - t.value as u64) << Self::timer_shift(t.ctl);
                        self.overflow(cpu, i);
                    }
                }
            }
            self.next_timer = self.timers.iter().flatten().map(|t| t.next).min().unwrap();
        }
    }
    fn overflow(&mut self, cpu: usize, i: usize) {
        if self.timers[cpu][i].ctl & 0x40 != 0 {
            self.irq(cpu, IRQ_TIMER0 + i as u32);
        }
        if i < 3 {
            let n = &mut self.timers[cpu][i + 1];
            if n.ctl & 0x84 == 0x84 {
                n.value += 1;
                if n.value > 0xFFFF {
                    n.value = n.reload as u32;
                    self.overflow(cpu, i + 1);
                }
            }
        }
    }

    // --- DMA ---

    fn dma_mode(&self, cpu: usize, i: usize) -> u32 {
        let c = self.dma[cpu][i].cnt;
        if cpu == 0 {
            c >> 27 & 7
        } else {
            // Modes de l'ARM7 ramenés à ceux de l'ARM9 (cartouche = 5).
            [0, 1, 5, 8][(c >> 28 & 3) as usize]
        }
    }
    fn dma_count(&self, cpu: usize, i: usize) -> u32 {
        let c = self.dma[cpu][i].cnt;
        let (m, max) = if cpu == 0 {
            (0x1F_FFFF, 0x20_0000)
        } else if i == 3 {
            (0xFFFF, 0x1_0000)
        } else {
            (0x3FFF, 0x4000)
        };
        if c & m == 0 {
            max
        } else {
            c & m
        }
    }
    fn dma_control(&mut self, cpu: usize, i: usize, old: u32) {
        let d = &mut self.dma[cpu][i];
        if d.cnt & 0x8000_0000 == 0 || old & 0x8000_0000 != 0 {
            return;
        }
        let size = if d.cnt & 1 << 26 != 0 { 4 } else { 2 };
        d.src = d.sad & 0x0FFF_FFFF & !(size - 1);
        d.dst = d.dad & 0x0FFF_FFFF & !(size - 1);
        self.dma[cpu][i].left = self.dma_count(cpu, i);
        match self.dma_mode(cpu, i) {
            0 => self.dma_run(cpu, i),
            7 => self.dma_gx(),
            _ => {}
        }
    }
    /// Canaux en attente du signal `mode`.
    pub fn dma_trigger(&mut self, cpu: usize, mode: u32) {
        for i in 0..4 {
            if self.dma[cpu][i].cnt & 0x8000_0000 != 0 && self.dma_mode(cpu, i) == mode {
                self.dma_run(cpu, i);
            }
        }
    }
    fn dma_gx(&mut self) {
        for i in 0..4 {
            if self.dma[0][i].cnt & 0x8000_0000 != 0 && self.dma_mode(0, i) == 7 {
                self.dma_run(0, i);
            }
        }
    }
    pub fn gx_resume(&mut self) {
        self.dma_gx();
        self.gx_irq();
    }
    fn dma_run(&mut self, cpu: usize, i: usize) {
        if self.dma_busy[cpu] && self.dma_mode(cpu, i) == 7 {
            return;
        }
        let busy = std::mem::replace(&mut self.dma_busy[cpu], true);
        let c = self.dma[cpu][i].cnt;
        let mode = self.dma_mode(cpu, i);
        let size: u32 = if c & 1 << 26 != 0 { 4 } else { 2 };
        let step = |m: u32| match m {
            0 | 3 => size,
            1 => size.wrapping_neg(),
            _ => 0,
        };
        let (ds, ss) = (step(c >> 21 & 3), step(c >> 23 & 3));
        let mut n = self.dma[cpu][i].left;
        // Affichage depuis la mémoire : 4 mots à la fois, une ligne entière ici.
        let chunk = if mode == 4 { n.min(128) } else { n };
        let mut moved = 0;
        let (mut s, mut d) = (self.dma[cpu][i].src, self.dma[cpu][i].dst);
        if mode == 7 {
            while n > 0 && !self.gx.stalled() {
                let v = self.read_ext(cpu, s, 4);
                self.write_ext(cpu, d, 4, v);
                s = s.wrapping_add(ss);
                d = d.wrapping_add(ds);
                n -= 1;
                moved += 1;
            }
        } else {
            // Copie directe quand les deux côtés sont en mémoire.
            while moved < chunk {
                let left = chunk - moved;
                let k = self.dma_fast(cpu, s, d, size, ss, ds, left);
                if k > 0 {
                    moved += k;
                    n -= k;
                    s = s.wrapping_add(ss.wrapping_mul(k));
                    d = d.wrapping_add(ds.wrapping_mul(k));
                    continue;
                }
                let v = self.read_ext(cpu, s, size);
                self.write_ext(cpu, d, size, v);
                s = s.wrapping_add(ss);
                d = d.wrapping_add(ds);
                moved += 1;
                n -= 1;
            }
        }
        self.dma_busy[cpu] = busy;
        self.dma[cpu][i].src = s;
        self.dma[cpu][i].dst = d;
        self.dma[cpu][i].left = n;
        // Environ deux cycles par élément (mémoire principale à 16 bits).
        self.stolen[cpu] += moved as u64 * 2;
        self.stop[cpu] = true;
        if n == 0 {
            let c = self.dma[cpu][i].cnt;
            if c & 1 << 30 != 0 {
                self.irq(cpu, IRQ_DMA0 + i as u32);
            }
            if c & 1 << 25 != 0 && mode != 0 {
                self.dma[cpu][i].left = self.dma_count(cpu, i);
                if c >> 21 & 3 == 3 {
                    self.dma[cpu][i].dst = self.dma[cpu][i].dad & 0x0FFF_FFFF & !(size - 1);
                }
            } else {
                self.dma[cpu][i].cnt &= 0x7FFF_FFFF;
            }
        }
    }
    /// Copie d'un tronçon entre deux pages directes sans code traduit ; rend le nombre d'éléments copiés.
    #[allow(clippy::too_many_arguments)]
    fn dma_fast(&mut self, cpu: usize, s: u32, d: u32, size: u32, ss: u32, ds: u32, n: u32) -> u32 {
        if ss != size || ds != size {
            return 0;
        }
        let place = |m: &Mem, a: u32, w: usize| match a >> 24 {
            // Hors TCM : mémoire principale et VRAM seulement.
            2 => a & (mem::MAIN_SIZE - 1) & !0x3FFF,
            6 => m.maps[cpu][w][(a >> 14) as usize],
            _ => SLOW,
        };
        let (es, ed) = (place(&self.mem, s, 0), place(&self.mem, d, 1));
        if es == SLOW || ed == SLOW {
            return 0;
        }
        let k = n.min((0x4000 - (s & 0x3FFF)) / size).min((0x4000 - (d & 0x3FFF)) / size);
        let (os, od, len) = ((es + (s & 0x3FFF)) as usize, (ed + (d & 0x3FFF)) as usize, (k * size) as usize);
        // Recouvrement vers l'avant : mot à mot.
        if od > os && od < os + len || self.mem.code_map[od >> 4..(od + len).div_ceil(16)].iter().any(|&c| c != 0) {
            return 0;
        }
        self.mem.bytes_mut().copy_within(os..os + len, od);
        k
    }

    // --- Cartouche ---

    fn cart_start(&mut self) {
        let len = self.cart.start();
        self.cart.romctrl |= 0x8000_0000;
        self.cart.romctrl &= !0x0080_0000;
        self.cart_go = true;
        // Environ 5 cycles par octet, plus la commande et la latence.
        self.cart_ready = self.t + if len == 0 { 40 } else { 160 + len as u64 * 5 };
        self.stop = [true; 2];
    }
    /// Données prêtes : DMA éventuelle, sinon le processeur lit.
    pub fn cart_event(&mut self) {
        self.cart_ready = NEVER;
        if !std::mem::take(&mut self.cart_go) {
            return;
        }
        if self.cart.transfer.len == 0 {
            self.cart_end();
            return;
        }
        self.cart.romctrl |= 0x0080_0000;
        let cpu = (self.exmem[0] >> 11 & 1) as usize;
        loop {
            let before = self.cart.transfer.pos;
            self.dma_trigger(cpu, 5);
            if self.cart.romctrl & 0x0080_0000 == 0 || self.cart.transfer.pos == before || self.cart_go {
                break;
            }
        }
    }
    fn cart_end(&mut self) {
        self.cart.romctrl &= !0x8080_0000;
        if self.cart.auxcnt & 0x4000 != 0 {
            let cpu = (self.exmem[0] >> 11 & 1) as usize;
            self.irq(cpu, IRQ_CART);
        }
    }
    fn cart_read(&mut self) -> u32 {
        if self.cart.romctrl & 0x0080_0000 == 0 {
            return 0;
        }
        let v = self.cart.word();
        if self.cart.done() {
            self.cart_end();
        }
        v
    }

    // --- 3D ---

    fn gx_write(&mut self, o: u32, size: u32, v: u32) {
        if size < 4 {
            // Registres de 8 et 16 bits (fond, brouillard, contours, table de tons).
            self.gx.write_small(o, size, v);
            return;
        }
        self.gx.write(o, v);
        self.gx_irq();
        if self.gx.stalled() {
            self.stop[0] = true;
        }
    }
    pub fn gx_irq(&mut self) {
        if self.gx.irq_wanted() {
            self.irq(0, IRQ_GXFIFO);
        }
    }

    // --- Son ---

    pub fn sync_sound(&mut self) {
        self.spu.run(self.t, &mut self.mem);
    }

    // --- Divers ---

    pub fn check_keys(&mut self) {
        for cpu in 0..2 {
            let c = self.keycnt[cpu];
            if c & 0x4000 != 0 {
                let (sel, down) = (c & 0x3FF, !self.keys & 0x3FF);
                let hit = if c & 0x8000 != 0 { sel != 0 && down & sel == sel } else { down & sel != 0 };
                if hit {
                    self.irq(cpu, IRQ_KEYPAD);
                }
            }
        }
    }
    /// Sans-fil absent : registres inertes (état relu, jamais d'activité).
    fn wifi_read(&mut self, a: u32, size: u32) -> u32 {
        let i = (a & 0x7FFF) as usize / 2;
        let v = match a & 0xFFFE {
            0x8000 => 0x1440,
            0x803C => 0x0200,
            0x815E | 0x8180 => 0,
            _ => *self.wifi.get(i).unwrap_or(&0),
        };
        if size == 4 {
            v as u32 | (*self.wifi.get(i + 1).unwrap_or(&0) as u32) << 16
        } else {
            v as u32
        }
    }
    fn wifi_write(&mut self, a: u32, v: u32, size: u32) {
        let i = (a & 0x7FFF) as usize / 2;
        if let Some(x) = self.wifi.get_mut(i) {
            *x = v as u16;
        }
        if size == 4 {
            if let Some(x) = self.wifi.get_mut(i + 1) {
                *x = (v >> 16) as u16;
            }
        }
    }
}

pub fn mask(size: u32) -> u32 {
    [0xFF, 0xFFFF, 0xFFFF_FFFF][(size / 2) as usize]
}
pub fn get(b: &[u8], i: usize, size: u32) -> u32 {
    (0..size as usize).fold(0, |v, k| v | (b[i + k] as u32) << (8 * k))
}
fn put(b: &mut [u8], i: usize, size: u32, v: u32) {
    for k in 0..size as usize {
        b[i + k] = (v >> (8 * k)) as u8;
    }
}
