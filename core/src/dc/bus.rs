//! Plan mémoire, Holly (interruptions, DMA), périphériques internes du SH-4 (minuteries, DMAC, INTC, SCIF).
use super::disc::SECTOR;
use super::pvr;
use super::tex::VRAM;
use super::{Dc, Ev};
use crate::sh4::cpu::Cpu;

pub const CLOCK: u64 = 200_000_000;

// Interruptions normales de Holly.
pub const I_RENDER_VIDEO: u32 = 0;
pub const I_RENDER_ISP: u32 = 1;
pub const I_RENDER_TSP: u32 = 2;
pub const I_VBLANK_IN: u32 = 3;
pub const I_VBLANK_OUT: u32 = 4;
pub const I_HBLANK: u32 = 5;
pub const I_PVR_DMA: u32 = 11;
pub const I_MAPLE: u32 = 12;
pub const I_GD_DMA: u32 = 14;
pub const I_AICA_DMA: u32 = 15;
pub const I_CH2: u32 = 19;
pub const I_SORT: u32 = 20;

/// Canal du DMAC.
#[derive(Clone, Copy, Default)]
pub struct Chan {
    pub sar: u32,
    pub dar: u32,
    pub tcr: u32,
    pub chcr: u32,
}

#[derive(Clone, Copy, Default)]
pub struct Timer {
    pub cor: u32,
    /// Valeur à la date `base` (ou valeur arrêtée).
    pub val: u32,
    pub base: u64,
    pub cr: u32,
    pub on: bool,
}

pub struct OnChip {
    pub timers: [Timer; 3],
    pub tstr: u32,
    pub tocr: u32,
    pub dma: [Chan; 4],
    pub dmaor: u32,
    pub ipr: [u32; 4],
    pub icr: u32,
    pub pctra: u32,
    pub pdtra: u32,
    pub scscr: u32,
    pub scfcr: u32,
    /// Autres registres, gardés tels quels.
    pub other: std::collections::HashMap<u32, u32>,
    pub serial: Vec<u8>,
}

impl OnChip {
    pub fn new() -> OnChip {
        OnChip { timers: [Timer { cor: !0, val: !0, ..Default::default() }; 3], tstr: 0, tocr: 0, dma: [Chan::default(); 4], dmaor: 0, ipr: [0, 0, 0, 0xDA74], icr: 0, pctra: 0, pdtra: 0, scscr: 0, scfcr: 0, other: Default::default(), serial: Vec::new() }
    }
}

pub unsafe extern "C" fn h_read(c: *mut Cpu, a: u32, size: u32) -> u32 {
    let d = unsafe { &mut *((*c).owner as *mut Dc) };
    d.read(a, size)
}
pub unsafe extern "C" fn h_write(c: *mut Cpu, a: u32, v: u32, size: u32) {
    let d = unsafe { &mut *((*c).owner as *mut Dc) };
    d.write(a, v, size)
}
pub unsafe extern "C" fn h_burst(c: *mut Cpu, a: u32, q: *const u32) {
    let d = unsafe { &mut *((*c).owner as *mut Dc) };
    let w: [u32; 8] = std::array::from_fn(|i| unsafe { *q.add(i) });
    d.burst(a, &w)
}

fn bytes(w: &[u32; 8]) -> [u8; 32] {
    let mut b = [0; 32];
    for (i, v) in w.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

impl Dc {
    // --- RAM ---

    pub fn ram(&self) -> &[u8] {
        &self.ram
    }
    pub fn ram_slice(&self, a: u32, n: usize) -> &[u8] {
        let p = a as usize & 0xFF_FFFF;
        &self.ram[p..(p + n).min(0x100_0000)]
    }
    /// Écriture en RAM hors du code traduit : celui qui en dépendait est oublié.
    pub fn ram_put(&mut self, a: u32, d: &[u8]) {
        let p = a as usize & 0xFF_FFFF;
        let n = d.len().min(0x100_0000 - p);
        self.ram[p..p + n].copy_from_slice(&d[..n]);
        self.e.invalidate(p as u32, n as u32);
    }
    pub fn mem32(&mut self, a: u32) -> u32 {
        if a & 0x1C00_0000 == 0x0C00_0000 {
            let p = a as usize & 0xFF_FFFC;
            u32::from_le_bytes(self.ram[p..p + 4].try_into().unwrap())
        } else {
            self.read(a & 0x1FFF_FFFF, 4)
        }
    }
    pub fn set_mem32(&mut self, a: u32, v: u32) {
        if a & 0x1C00_0000 == 0x0C00_0000 {
            self.ram_put(a, &v.to_le_bytes())
        } else {
            self.write(a & 0x1FFF_FFFF, v, 4)
        }
    }

    // --- Accès du processeur ---

    pub fn read(&mut self, a: u32, size: u32) -> u32 {
        if a >= 0xE000_0000 {
            return self.p4_read(a, size);
        }
        if (0x7C00_0000..0x8000_0000).contains(&a) {
            let p = self.ocram(a);
            return (0..size as usize).fold(0, |v, i| v | (self.oc[p + i & 0x1FFF] as u32) << (8 * i));
        }
        let p = a & 0x1FFF_FFFF;
        match p >> 26 {
            0 => self.area0_read(p & 0x01FF_FFFF, size),
            1 => {
                let p = p & 0x1FF_FFFF;
                (0..size).fold(0, |v, i| {
                    let at = if p & 0x100_0000 == 0 { (p + i) as usize & (VRAM - 1) } else { pvr::map32(p + i) };
                    self.pvr.fb_read(at);
                    v | (self.pvr.vram[at] as u32) << (8 * i)
                })
            }
            3 => {
                let p = p as usize & 0xFF_FFFF;
                (0..size as usize).fold(0, |v, i| v | (self.ram[p + i] as u32) << (8 * i))
            }
            7 => self.p4_read(p | 0xE000_0000, size),
            _ => 0,
        }
    }
    pub fn write(&mut self, a: u32, v: u32, size: u32) {
        if a >= 0xE000_0000 {
            return self.p4_write(a, v, size);
        }
        if (0x7C00_0000..0x8000_0000).contains(&a) {
            let p = self.ocram(a);
            for i in 0..size as usize {
                self.oc[p + i & 0x1FFF] = (v >> (8 * i)) as u8;
            }
            return;
        }
        let p = a & 0x1FFF_FFFF;
        let d = v.to_le_bytes();
        match p >> 26 {
            0 => self.area0_write(p & 0x01FF_FFFF, v, size),
            1 => {
                let p = p & 0x1FF_FFFF;
                if p & 0x100_0000 == 0 {
                    self.pvr.write64(p, &d[..size as usize]);
                } else {
                    self.pvr.write32(p, &d[..size as usize]);
                }
            }
            3 => self.ram_put(p, &d[..size as usize]),
            4 => self.area4(p, &d[..size as usize]),
            7 => self.p4_write(p | 0xE000_0000, v, size),
            _ => {}
        }
    }
    /// Mémoire vive du cache d'opérandes : 8 Ko, choisis par le bit 13 ou 25.
    fn ocram(&self, a: u32) -> usize {
        let oix = self.e.cpu.mmu.ccr >> 7 & 1 != 0;
        let k = if oix { a >> 25 & 1 } else { a >> 13 & 1 };
        ((k << 12) | (a & 0xFFF)) as usize
    }
    /// 32 octets d'une file d'attente.
    pub fn burst(&mut self, a: u32, w: &[u32; 8]) {
        let p = a & 0x1FFF_FFE0;
        match p >> 26 {
            4 if p & 0x0180_0000 == 0 => {
                self.pvr.ta_input(w);
                self.pvr_ints();
            }
            3 => self.ram_put(p, &bytes(w)),
            4 => self.area4(p, &bytes(w)),
            _ => {
                for (i, v) in w.iter().enumerate() {
                    self.write(p + 4 * i as u32, *v, 4);
                }
            }
        }
    }
    /// Zone 4 : TA, convertisseur YUV, textures.
    fn area4(&mut self, p: u32, d: &[u8]) {
        match p >> 23 & 7 {
            0 | 4 => {
                for c in d.chunks_exact(32) {
                    let w: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()));
                    self.pvr.ta_input(&w);
                }
            }
            1 | 5 => self.pvr.yuv_input(d),
            k => {
                // Chemin direct : 64 ou 32 bits selon SB_LMMODE0 et 1.
                let mode = self.sb[if k < 4 { 0x884 } else { 0x888 } / 4] & 1;
                if mode == 0 {
                    self.pvr.write64(p & 0x7F_FFFF, d);
                } else {
                    self.pvr.write32(p & 0x7F_FFFF, d);
                }
            }
        }
        self.pvr_ints();
    }
    fn pvr_ints(&mut self) {
        let i = std::mem::take(&mut self.pvr.ints);
        if i != 0 {
            self.list_ints |= i;
            // Fin de liste : signalée peu après.
            let t = self.now() + 1000;
            self.schedule(Ev::List, t);
        }
    }

    // --- Zone 0 ---

    fn area0_read(&mut self, p: u32, size: u32) -> u32 {
        match p {
            0..=0x1F_FFFF => (0..size).fold(0, |v, i| v | (*self.bios.get((p + i) as usize).unwrap_or(&0) as u32) << (8 * i)),
            0x20_0000..=0x3F_FFFF => (0..size).fold(0, |v, i| v | (self.flash[(p + i) as usize & 0x1_FFFF] as u32) << (8 * i)),
            0x5F_7000..=0x5F_70FF => {
                let v = self.gd.read(p, size);
                self.gd_irq();
                v
            }
            0x5F_6800..=0x5F_6FFF => self.sb_read(p & 0xFFC),
            0x5F_7000..=0x5F_7FFF => self.g_read(p),
            0x5F_8000..=0x5F_9FFF => {
                let a = (p & 0x1FFC) as usize;
                if a == 0x10C {
                    return self.spg_status();
                }
                self.pvr.read_reg(a) >> (8 * (p & 3))
            }
            0x70_0000..=0x70_7FFF => {
                let v = self.aica.read_reg(p & 0x7FFC);
                v >> (8 * (p & 3)) & if size == 1 { 0xFF } else { 0xFFFF }
            }
            0x71_0000..=0x71_000F => self.aica.rtc_read(p),
            0x80_0000..=0xFF_FFFF => {
                let a = p & 0x1F_FFFF;
                (0..size).fold(0, |v, i| v | (self.aica.ram[(a + i) as usize] as u32) << (8 * i))
            }
            _ => 0,
        }
    }
    fn area0_write(&mut self, p: u32, v: u32, size: u32) {
        match p {
            0x20_0000..=0x3F_FFFF => self.flash_write(p & 0x1_FFFF, v),
            0x5F_7000..=0x5F_70FF => {
                let now = self.now();
                self.gd.write(p, v, now);
                self.gd_irq();
                if let Some(t) = self.gd.busy {
                    self.schedule(Ev::Gd, t);
                }
            }
            0x5F_6800..=0x5F_6FFF => self.sb_write(p & 0xFFC, v),
            0x5F_7000..=0x5F_7FFF => self.g_write(p, v),
            0x5F_8000..=0x5F_9FFF => {
                if self.pvr.write_reg((p & 0x1FFC) as usize, v) {
                    self.start_render();
                }
                if p & 0x1FFC == 0xD8 || p & 0x1FFC == 0xD0 {
                    self.spg_setup();
                }
            }
            0x70_0000..=0x70_7FFF => {
                if self.log_aica {
                    println!("[aica] {} pc {:08x} reg {:04x} <- {v:x} ({size})", self.frames, self.e.cpu.s.pc, p & 0x7FFF);
                }
                // Accès de 32 bits : un registre de 16 bits par mot.
                self.aica.write_reg(p & 0x7FFF, size.min(2), v);
                self.aica_irq();
            }
            0x71_0000..=0x71_000F => self.aica.rtc_write(p, v),
            0x80_0000..=0xFF_FFFF => self.aica.ram_write(p & 0x1F_FFFF, size, v),
            _ => {}
        }
    }

    /// Flash : séquences de commandes (écriture d'un octet, effacement d'un secteur).
    fn flash_write(&mut self, a: u32, v: u32) {
        let v = v as u8;
        match self.flash_state {
            4 => {
                self.flash[a as usize] &= v;
                self.flash_state = 0;
                self.flash_dirty = true;
            }
            0 if v == 0xAA && a & 0xFFF == 0x555 => self.flash_state = 1,
            1 if v == 0x55 && a & 0xFFF == 0xAAA => self.flash_state = 2,
            2 if v == 0xA0 => self.flash_state = 4,
            2 if v == 0x80 => self.flash_state = 5,
            5 if v == 0xAA => self.flash_state = 6,
            6 if v == 0x55 => self.flash_state = 7,
            7 => {
                if v == 0x30 {
                    let s = match a {
                        0..=0xFFFF => (0, 0x10000),
                        0x1_0000..=0x1_7FFF => (0x1_0000, 0x8000),
                        0x1_8000..=0x1_9FFF => (0x1_8000, 0x2000),
                        // Réglages d'usine : jamais effacés.
                        0x1_A000..=0x1_BFFF => (0x1_A000, 0),
                        _ => (0x1_C000, 0x4000),
                    };
                    self.flash[s.0..s.0 + s.1].fill(0xFF);
                    self.flash_dirty = true;
                }
                self.flash_state = 0;
            }
            _ => self.flash_state = 0,
        }
    }

    // --- Interruptions ---

    pub fn raise(&mut self, bit: u32) {
        self.istnrm |= 1 << bit;
        self.update_irq();
        // Déclenchement de DMA par interruption : seul le Maple au retour de trame est employé.
    }
    pub fn gd_irq(&mut self) {
        self.set_ext(0, self.gd.irq);
    }
    pub fn aica_irq(&mut self) {
        self.set_ext(1, self.aica.main_irq);
    }
    fn set_ext(&mut self, bit: u32, on: bool) {
        let v = self.istext & !(1 << bit) | (on as u32) << bit;
        if v != self.istext {
            self.istext = v;
            self.update_irq();
        }
    }
    /// Demande la plus prioritaire pour le processeur.
    pub fn update_irq(&mut self) {
        let mut best = (0u32, 0u32);
        for (k, (level, code)) in [(6, 0x320), (4, 0x360), (2, 0x3A0)].into_iter().enumerate() {
            let m = 0x930 - 0x10 * k;
            let on = self.istnrm & self.sb[m / 4] & 0x3F_FFFF | self.istext & self.sb[(m + 4) / 4] & 15 | self.isterr & self.sb[(m + 8) / 4];
            if on != 0 && level > best.0 {
                best = (level, code);
            }
        }
        let o = &self.on;
        let mut add = |level: u32, code: u32| {
            if level > best.0 {
                best = (level, code);
            }
        };
        for (i, t) in o.timers.iter().enumerate() {
            if t.cr & 0x120 == 0x120 {
                add(o.ipr[0] >> (12 - 4 * i) & 15, 0x400 + 0x20 * i as u32);
            }
        }
        for (i, d) in o.dma.iter().enumerate() {
            if d.chcr & 6 == 6 {
                add(o.ipr[2] >> 8 & 15, 0x640 + 0x20 * i as u32);
            }
        }
        if o.scscr & 0x80 != 0 {
            add(o.ipr[2] >> 4 & 15, 0x760);
        }
        self.e.cpu.irq_level = best.0;
        self.e.cpu.irq_code = best.1;
        if self.e.cpu.irq_ready() {
            self.break_slice();
        }
    }

    // --- Bus système (Holly) ---

    fn sb_read(&mut self, a: u32) -> u32 {
        let i = (a / 4) as usize;
        // a : position depuis 5F6000 (bits 11-2), 5F6800-5F6FFF puis 5F7000-5F7FFF repliés plus haut.
        match a {
            0x900 => self.istnrm | (self.istext != 0) as u32 * 1 << 30 | (self.isterr != 0) as u32 * 1 << 31,
            0x904 => self.istext,
            0x908 => self.isterr,
            0x88C => 0,
            0x89C => 0xB,
            _ => self.sb[i],
        }
    }
    fn sb_write(&mut self, a: u32, v: u32) {
        let i = (a / 4) as usize;
        match a {
            0x900 => {
                self.istnrm &= !v;
                self.update_irq();
                return;
            }
            0x904 => return,
            0x908 => {
                self.isterr &= !v;
                self.update_irq();
                return;
            }
            0x910..=0x938 => {
                self.sb[i] = v;
                self.update_irq();
                return;
            }
            _ => {}
        }
        self.sb[i] = v;
        match a {
            0x808 if v & 1 != 0 => self.ch2_dma(),
            0x820 if v & 1 != 0 => self.sort_dma(),
            0x890 if v & 0xFFFF == 0x7611 => self.reset_wanted = true,
            0xC18 => {
                if v & 1 != 0 && self.sb[0xC14 / 4] & 1 != 0 {
                    self.maple_dma();
                } else {
                    self.sb[i] = 0;
                }
            }
            _ => {}
        }
    }
    /// Registres de 5F7000 à 5F7FFF (hors lecteur).
    pub fn g_read(&mut self, p: u32) -> u32 {
        self.g[((p & 0xFFF) / 4) as usize]
    }
    pub fn g_write(&mut self, p: u32, v: u32) {
        let a = p & 0xFFC;
        self.g[(a / 4) as usize] = v;
        match a {
            0x418 => {
                if v & 1 != 0 && self.g[0x414 / 4] & 1 != 0 {
                    let n = self.g[0x408 / 4] as u64;
                    self.g[0x4F8 / 4] = 0;
                    self.g[0x4F4 / 4] = self.g[0x404 / 4];
                    // Environ 8 Mo/s : plus vif que le lecteur, qui lit à 1,8 Mo/s.
                    let t = self.now() + 2000 + n * 25;
                    self.schedule(Ev::GdDma, t);
                } else {
                    self.g[(a / 4) as usize] = 0;
                }
            }
            0x818 | 0x838 | 0x858 | 0x878 => {
                let k = (a - 0x818) / 0x20;
                let en = self.g[((a - 4) / 4) as usize] & 1;
                if v & 1 != 0 && en != 0 {
                    self.g2_dma(k);
                } else {
                    self.g[(a / 4) as usize] = 0;
                }
            }
            0xC18 => {
                if v & 1 != 0 && self.g[0xC14 / 4] & 1 != 0 {
                    self.pvr_dma();
                } else {
                    self.g[(a / 4) as usize] = 0;
                }
            }
            _ => {}
        }
    }

    /// Données d'un DMA, prises à une adresse physique.
    fn take(&mut self, a: u32, n: usize) -> Vec<u8> {
        if a & 0x1C00_0000 == 0x0C00_0000 && (a as usize & 0xFF_FFFF) + n <= 0x100_0000 {
            return self.ram_slice(a, n).to_vec();
        }
        (0..n as u32).step_by(4).flat_map(|i| self.mem32(a.wrapping_add(i)).to_le_bytes()).take(n).collect()
    }
    fn put(&mut self, a: u32, d: &[u8]) {
        match a >> 26 & 7 {
            3 if (a as usize & 0xFF_FFFF) + d.len() <= 0x100_0000 => self.ram_put(a, d),
            1 if a & 0x100_0000 == 0 => self.pvr.write64(a & 0x7F_FFFF, d),
            1 => self.pvr.write32(a & 0x7F_FFFF, d),
            4 => {
                for c in d.chunks(32) {
                    self.area4(a & 0x1FFF_FFFF, c);
                }
            }
            0 if a & 0x1FF_FFFF >= 0x80_0000 && a & 0x1FF_FFFF < 0x100_0000 => self.aica.ram_copy(a & 0x1F_FFFF, d),
            _ => {
                for (i, c) in d.chunks(4).enumerate() {
                    let mut w = [0; 4];
                    w[..c.len()].copy_from_slice(c);
                    self.write((a & 0x1FFF_FFFF) + 4 * i as u32, u32::from_le_bytes(w), 4);
                }
            }
        }
    }

    fn ch2_dma(&mut self) {
        let src = self.on.dma[2].sar & 0x1FFF_FFFF;
        let dst = self.sb[0x800 / 4] & 0x13FF_FFE0 | 0x1000_0000;
        let n = match self.sb[0x804 / 4] & 0xFF_FFE0 {
            0 => 0x100_0000,
            n => n,
        } as usize;
        let d = self.take(src, n);
        if dst & 0x0180_0000 == 0 || dst & 0x0180_0000 == 0x0080_0000 {
            self.area4(dst, &d);
        } else {
            // Textures : par tranches, l'adresse avance.
            self.area4(dst, &d);
            self.sb[0x800 / 4] = self.sb[0x800 / 4].wrapping_add(n as u32);
        }
        let c = &mut self.on.dma[2];
        c.sar = c.sar.wrapping_add(n as u32);
        c.tcr = 0;
        let t = self.now() + 300 + n as u64 / 4;
        self.schedule(Ev::Ch2, t);
    }
    pub fn ch2_end(&mut self) {
        self.sb[0x808 / 4] = 0;
        self.sb[0x804 / 4] = 0;
        self.on.dma[2].chcr |= 2;
        self.raise(I_CH2);
    }
    fn sort_dma(&mut self) {
        let (mut table, base) = (self.sb[0x810 / 4] & 0x0FFF_FFE0, self.sb[0x814 / 4] & 0x0FFF_FFE0);
        let (wide, scale) = (self.sb[0x818 / 4] & 1 != 0, if self.sb[0x81C / 4] & 1 != 0 { 32 } else { 1 });
        let mut total = 0;
        'all: for _ in 0..100_000 {
            let mut link = if wide { self.mem32(table) } else { self.read(table, 2) };
            table += if wide { 4 } else { 2 };
            while link != 1 {
                if link == 2 || total > 200_000 {
                    break 'all;
                }
                let a = base.wrapping_add(link * scale) & 0x1FFF_FFE0;
                let (n, next) = (self.mem32(a + 0x18) & 255, self.mem32(a + 0x1C));
                let n = if n == 0 { 256 } else { n };
                let d = self.take(a, n as usize * 32);
                self.area4(0x1000_0000, &d);
                total += n;
                link = next;
            }
        }
        let t = self.now() + 1000 + total as u64 * 8;
        self.schedule(Ev::Sort, t);
    }
    fn maple_dma(&mut self) {
        let mut a = self.sb[0xC04 / 4] & 0x1FFF_FFE0;
        let mut words = 0u64;
        for _ in 0..1024 {
            let h = self.mem32(a);
            let n = (h & 255) + 1;
            match h >> 8 & 7 {
                0 => {
                    let dst = self.mem32(a + 4) & 0x1FFF_FFE0;
                    let header = self.mem32(a + 8);
                    let data: Vec<u32> = (1..n).map(|i| self.mem32(a + 8 + 4 * i)).collect();
                    match self.maple.frame(h >> 16 & 3, header, &data) {
                        Some(r) => {
                            words += r.len() as u64 + n as u64;
                            let b: Vec<u8> = r.iter().flat_map(|w| w.to_le_bytes()).collect();
                            self.maple_out.push((dst, b));
                        }
                        None => self.maple_out.push((dst, vec![0xFF; 4])),
                    }
                    a += 8 + 4 * n;
                }
                // Remise à zéro, rien, pistolet : un mot.
                _ => a += 4,
            }
            if h >> 31 != 0 {
                break;
            }
        }
        // 2 Mbit/s.
        let t = self.now() + 5000 + words * 3200;
        self.schedule(Ev::Maple, t);
    }
    pub fn maple_end(&mut self) {
        for (a, d) in std::mem::take(&mut self.maple_out) {
            self.put(a, &d);
        }
        self.sb[0xC18 / 4] = 0;
        self.raise(I_MAPLE);
    }
    pub fn maple_vblank(&mut self) {
        if self.sb[0xC10 / 4] & 1 != 0 && self.sb[0xC14 / 4] & 1 != 0 && self.sb[0xC18 / 4] & 1 == 0 {
            self.sb[0xC18 / 4] = 1;
            self.maple_dma();
        }
    }

    pub fn gd_dma(&mut self) {
        if !self.gd.dma_ready() {
            // Le lecteur n'a pas encore les données.
            let t = self.now() + 20_000;
            self.schedule(Ev::GdDma, t);
            return;
        }
        let (a, n) = (self.g[0x404 / 4] & 0x1FFF_FFE0, self.g[0x408 / 4] as usize & 0x1FF_FFE0);
        let mut d = self.gd.dma_read(n);
        self.gd_bytes += d.len() as u64;
        d.resize(n, 0);
        self.put(a, &d);
        self.g[0x4F4 / 4] = a + n as u32;
        self.g[0x4F8 / 4] = n as u32;
        self.g[0x418 / 4] = 0;
        let _ = SECTOR;
        self.gd_irq();
        self.raise(I_GD_DMA);
    }
    fn g2_dma(&mut self, k: u32) {
        let b = (0x800 + 0x20 * k) as usize / 4;
        let (g2, sys, len, dir) = (self.g[b] & 0x1FFF_FFE0, self.g[b + 1] & 0x1FFF_FFE0, self.g[b + 2], self.g[b + 3]);
        let n = (len & 0x1FF_FFE0) as usize;
        if self.log_aica {
            println!("[aica] {} dma {k} g2 {g2:08x} sys {sys:08x} len {len:x} dir {dir}", self.frames);
        }
        if dir & 1 == 0 {
            let d = self.take(sys, n);
            self.put(g2, &d);
        } else {
            let d = self.take(g2, n);
            self.put(sys, &d);
        }
        self.g[b] = g2 + n as u32;
        self.g[b + 1] = sys + n as u32;
        if len >> 31 != 0 {
            self.g[b + 5] = 0;
        }
        self.g[b + 2] = 0;
        let t = self.now() + 1000 + n as u64 * 8;
        self.schedule([Ev::G2a, Ev::G2b, Ev::G2c, Ev::G2d][k as usize & 3], t);
    }
    pub fn g2_end(&mut self, k: u32) {
        self.g[(0x818 + 0x20 * k) as usize / 4] = 0;
        self.raise(I_AICA_DMA + k);
    }
    fn pvr_dma(&mut self) {
        let (p, sys, n, dir) = (self.g[0xC00 / 4] & 0x1FFF_FFE0, self.g[0xC04 / 4] & 0x1FFF_FFE0, self.g[0xC08 / 4] as usize & 0xFF_FFE0, self.g[0xC0C / 4]);
        if dir & 1 == 0 {
            let d = self.take(sys, n);
            self.put(p, &d);
        } else {
            let d = self.take(p, n);
            self.put(sys, &d);
        }
        self.g[0xC18 / 4] = 0;
        self.raise(I_PVR_DMA);
    }

    // --- Périphériques internes du SH-4 ---

    fn p4_read(&mut self, a: u32, size: u32) -> u32 {
        match a >> 24 {
            0xE0..=0xE3 => {
                let v = self.e.cpu.sq[(a >> 2 & 15) as usize];
                v >> (8 * (a & 3)) & if size == 4 { !0 } else { (1 << (8 * size)) - 1 }
            }
            // Tableaux d'adresses : ITLB et UTLB.
            0xF2 => {
                let e = &self.e.cpu.mmu.itlb[(a >> 8 & 3) as usize];
                e.hi & 0xFFFF_FCFF | e.lo & 0x100
            }
            0xF3 => {
                let e = &self.e.cpu.mmu.itlb[(a >> 8 & 3) as usize];
                if a & 0x80_0000 == 0 {
                    e.lo
                } else {
                    e.assist
                }
            }
            0xF6 => {
                let e = &self.e.cpu.mmu.utlb[(a >> 8 & 63) as usize];
                e.hi & 0xFFFF_FCFF | e.lo & 0x100 | (e.lo & 4) << 7
            }
            0xF7 => {
                let e = &self.e.cpu.mmu.utlb[(a >> 8 & 63) as usize];
                if a & 0x80_0000 == 0 {
                    e.lo
                } else {
                    e.assist
                }
            }
            0xFF => self.reg_read(a & 0xFF_FFFF),
            _ => 0,
        }
    }
    fn p4_write(&mut self, a: u32, v: u32, size: u32) {
        match a >> 24 {
            0xE0..=0xE3 => {
                let q = &mut self.e.cpu.sq[(a >> 2 & 15) as usize];
                let s = 8 * (a & 3);
                let m = if size == 4 { !0 } else { ((1u32 << (8 * size)) - 1) << s };
                *q = *q & !m | v << s & m;
            }
            0xF2 => {
                let e = &mut self.e.cpu.mmu.itlb[(a >> 8 & 3) as usize];
                e.hi = v & 0xFFFF_FCFF;
                e.lo = e.lo & !0x100 | v & 0x100;
            }
            0xF3 => {
                let e = &mut self.e.cpu.mmu.itlb[(a >> 8 & 3) as usize];
                if a & 0x80_0000 == 0 {
                    e.lo = v;
                } else {
                    e.assist = v;
                }
            }
            0xF6 => {
                let m = &mut self.e.cpu.mmu;
                if a & 0x80 != 0 {
                    // Association : l'entrée qui répond à l'adresse.
                    let asid = v & 0xFF;
                    for e in m.utlb.iter_mut() {
                        if e.lo & 0x100 != 0 && (e.hi ^ v) & !(e.size() - 1) & 0xFFFF_FC00 == 0 && (e.lo & 2 != 0 || e.hi & 255 == asid) {
                            e.lo = e.lo & !0x104 | v & 0x100 | v >> 7 & 4;
                        }
                    }
                } else {
                    let e = &mut m.utlb[(a >> 8 & 63) as usize];
                    e.hi = v & 0xFFFF_FCFF;
                    e.lo = e.lo & !0x104 | v & 0x100 | v >> 7 & 4;
                }
                self.e.cpu.flush_code = true;
                self.break_slice();
            }
            0xF7 => {
                let e = &mut self.e.cpu.mmu.utlb[(a >> 8 & 63) as usize];
                if a & 0x80_0000 == 0 {
                    e.lo = v;
                } else {
                    e.assist = v;
                }
                self.e.cpu.flush_code = true;
                self.break_slice();
            }
            0xFF => self.reg_write(a & 0xFF_FFFF, v),
            _ => {}
        }
    }

    fn timer_shift(t: &Timer) -> u32 {
        match t.cr & 7 {
            k @ 0..=4 => 4 + 2 * k,
            // Horloges externes ou de la RTC : jamais employées sur la console.
            _ => 12,
        }
    }
    fn timer_now(&self, i: usize) -> u32 {
        let t = &self.on.timers[i];
        if !t.on {
            return t.val;
        }
        let ticks = (self.now() - t.base) >> Self::timer_shift(t);
        // Le rebouclage est fait par l'événement ; s'il est en retard, la valeur reste celle d'après.
        if ticks <= t.val as u64 {
            t.val - ticks as u32
        } else {
            let over = ticks - t.val as u64 - 1;
            t.cor.wrapping_sub((over % (t.cor as u64 + 1)) as u32)
        }
    }
    fn timer_sync(&mut self, i: usize) {
        let v = self.timer_now(i);
        let now = self.now();
        let t = &mut self.on.timers[i];
        let sh = Self::timer_shift(t);
        // Fraction de tic gardée.
        t.base = if t.on { now - ((now - t.base) & ((1 << sh) - 1)) } else { now };
        t.val = v;
    }
    fn timer_plan(&mut self, i: usize) {
        let t = self.on.timers[i];
        let ev = [Ev::T0, Ev::T1, Ev::T2][i];
        if t.on {
            let at = t.base + ((t.val as u64 + 1) << Self::timer_shift(&t));
            self.schedule(ev, at);
        } else {
            self.cancel(ev);
        }
    }
    pub fn timer_fire(&mut self, i: usize, at: u64) {
        let t = &mut self.on.timers[i];
        t.base = at;
        t.val = t.cor;
        t.cr |= 0x100;
        self.timer_plan(i);
        self.update_irq();
    }

    fn reg_read(&mut self, a: u32) -> u32 {
        let m = &self.e.cpu.mmu;
        match a {
            0 => m.pteh,
            4 => m.ptel,
            8 => m.ttb,
            0xC => m.tea,
            0x10 => m.mmucr,
            0x1C => m.ccr,
            0x20 => m.tra,
            0x24 => m.expevt,
            0x28 => m.intevt,
            // Version du processeur (SH7091).
            0x30 => 0x0402_05C1,
            0x34 => m.ptea,
            0x38 => m.qacr[0],
            0x3C => m.qacr[1],
            0x44 => 0,
            0x80_0028 => {
                // Compteur de rafraîchissement : avance avec le temps.
                (self.now() >> 4) as u32 & 0x3FF
            }
            0x80_002C => self.on.pctra,
            0x80_0030 => self.pdtra(),
            0xA0_0000..=0xA0_003F => {
                let c = &self.on.dma[(a >> 4 & 3) as usize];
                match a & 15 {
                    0 => c.sar,
                    4 => c.dar,
                    8 => c.tcr,
                    _ => c.chcr,
                }
            }
            0xA0_0040 => self.on.dmaor,
            0xD0_0000 => self.on.icr,
            0xD0_0004 | 0xD0_0008 | 0xD0_000C | 0xD0_0010 => self.on.ipr[((a - 0xD0_0004) / 4) as usize],
            0xD8_0000 => self.on.tocr,
            0xD8_0004 => self.on.tstr,
            0xD8_0008..=0xD8_002B => {
                let k = ((a - 0xD8_0008) / 4) as usize;
                let (i, r) = (k / 3, k % 3);
                match r {
                    0 => self.on.timers[i].cor,
                    1 => self.timer_now(i),
                    _ => self.on.timers[i].cr,
                }
            }
            0xE8_0008 => self.on.scscr,
            0xE8_0010 => 0x60,
            0xE8_0018 => self.on.scfcr,
            _ => *self.on.other.get(&a).unwrap_or(&0),
        }
    }
    fn reg_write(&mut self, a: u32, v: u32) {
        match a {
            0 => {
                self.e.cpu.mmu.pteh = v & 0xFFFF_FCFF;
                self.e.cpu.flush_code = true;
            }
            4 => self.e.cpu.mmu.ptel = v & 0x1FFF_FDFF,
            8 => self.e.cpu.mmu.ttb = v,
            0xC => self.e.cpu.mmu.tea = v,
            0x10 => {
                self.break_slice();
                self.e.cpu.write_mmucr(v);
            }
            0x1C => self.e.cpu.mmu.ccr = v & 0x89AF & !0x808,
            0x20 => self.e.cpu.mmu.tra = v & 0x3FC,
            0x24 => self.e.cpu.mmu.expevt = v & 0xFFF,
            0x28 => self.e.cpu.mmu.intevt = v & 0xFFF,
            0x34 => self.e.cpu.mmu.ptea = v & 15,
            0x38 => self.e.cpu.mmu.qacr[0] = v & 0x1C,
            0x3C => self.e.cpu.mmu.qacr[1] = v & 0x1C,
            0x80_002C => self.on.pctra = v,
            0x80_0030 => self.on.pdtra = v & 0xFFFF,
            0xA0_0000..=0xA0_003F => {
                let i = (a >> 4 & 3) as usize;
                let c = &mut self.on.dma[i];
                match a & 15 {
                    0 => c.sar = v & 0x1FFF_FFFF,
                    4 => c.dar = v & 0x1FFF_FFFF,
                    8 => c.tcr = v & 0xFF_FFFF,
                    _ => {
                        // TE ne s'efface qu'en y écrivant 0.
                        let te = c.chcr & v & 2;
                        c.chcr = v & !2 | te;
                        self.dmac(i);
                    }
                }
                self.update_irq();
            }
            0xA0_0040 => {
                self.on.dmaor = v;
                for i in 0..4 {
                    self.dmac(i);
                }
            }
            0xD0_0000 => self.on.icr = v & 0x4380,
            0xD0_0004 | 0xD0_0008 | 0xD0_000C | 0xD0_0010 => {
                self.on.ipr[((a - 0xD0_0004) / 4) as usize] = v & 0xFFFF;
                self.update_irq();
            }
            0xD8_0000 => self.on.tocr = v & 1,
            0xD8_0004 => {
                for i in 0..3 {
                    self.timer_sync(i);
                    self.on.timers[i].on = v >> i & 1 != 0;
                    self.timer_plan(i);
                }
                self.on.tstr = v & 7;
            }
            0xD8_0008..=0xD8_002B => {
                let k = ((a - 0xD8_0008) / 4) as usize;
                let (i, r) = (k / 3, k % 3);
                self.timer_sync(i);
                let t = &mut self.on.timers[i];
                match r {
                    0 => t.cor = v,
                    1 => t.val = v,
                    // UNF ne s'efface qu'en y écrivant 0.
                    _ => t.cr = v & 0x3FF & !0x100 | t.cr & v & 0x100,
                }
                self.timer_plan(i);
                self.update_irq();
            }
            0xE8_0008 => {
                self.on.scscr = v & 0xFA;
                self.update_irq();
            }
            0xE8_000C => {
                let c = v as u8;
                self.on.serial.push(c);
                if self.echo {
                    use std::io::Write;
                    let _ = std::io::stdout().write_all(&[c]);
                }
            }
            0xE8_0018 => self.on.scfcr = v,
            _ => {
                self.on.other.insert(a, v);
            }
        }
    }
    /// Transfert demandé par le logiciel (RS = 4 à 7) : fait d'un coup.
    fn dmac(&mut self, i: usize) {
        let c = self.on.dma[i];
        if self.on.dmaor & 1 == 0 || c.chcr & 3 != 1 || !(4..8).contains(&(c.chcr >> 8 & 15)) {
            return;
        }
        let size = [8u32, 1, 2, 4, 32, 4, 4, 4][(c.chcr >> 4 & 7) as usize];
        let n = if c.tcr == 0 { 0x100_0000 } else { c.tcr };
        let step = |m: u32| match m {
            1 => size,
            2 => size.wrapping_neg(),
            _ => 0,
        };
        let (ds, dd) = (step(c.chcr >> 12 & 3), step(c.chcr >> 14 & 3));
        let (mut s, mut d) = (c.sar, c.dar);
        if ds == size && dd == size && d >> 26 & 7 == 3 {
            let data = self.take(s, (n * size) as usize);
            self.put(d, &data);
            s = s.wrapping_add(n * size);
            d = d.wrapping_add(n * size);
        } else {
            for _ in 0..n {
                let data = self.take(s, size as usize);
                if size < 4 {
                    let v = data.iter().enumerate().fold(0, |v, (i, b)| v | (*b as u32) << (8 * i));
                    self.write(d, v, size);
                } else {
                    self.put(d, &data);
                }
                s = s.wrapping_add(ds);
                d = d.wrapping_add(dd);
            }
        }
        let c = &mut self.on.dma[i];
        (c.sar, c.dar, c.tcr) = (s, d, 0);
        c.chcr |= 2;
        self.update_irq();
    }

    /// Port A : type de câble vidéo (et réponses qu'attend le programme d'amorçage).
    fn pdtra(&self) -> u32 {
        let (c, d) = (self.on.pctra & 15, self.on.pdtra & 15);
        let low = match (c, d) {
            (0xB, 2) => 0,
            (0xC, 2) => 3,
            (8 | 0xB, _) => 3,
            _ => 0,
        };
        low | self.cable << 8
    }
}
