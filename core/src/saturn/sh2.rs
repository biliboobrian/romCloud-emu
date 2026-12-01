//! SH-2 de la Saturn (maître et esclave) : état, périphériques internes (DMAC, DIVU, FRT, WDT, INTC, cache) et
//! interpréteur de référence, fait de la description de `arcade/cpu/sh2.rs` (essais et `--verify` seulement).
use super::sh2_recomp as recomp;
use super::Sys;
use crate::arcade::cpu::sem::{Isa, Sem, State};
use crate::arcade::cpu::sh2 as desc;
use crate::jit::BlockFn;

pub use desc::{GBR, IMASK, M, MACH, MACL, PR, Q, S, T, VBR};

pub const TABLE: usize = 1 << 14;

#[repr(C)]
pub struct Sh2 {
    pub r: [u32; 32],
    pub pc: u32,
    /// Cycles écoulés dans le bloc, notés avant les accès lents.
    pub cycles: u32,
    pub halted: u32,
    /// Cycles restants de la tranche (boucles internes d'un bloc).
    pub limit: i32,
    pub helpers: [usize; 8],
    read_map: usize,
    write_map: usize,
    pub sys: *mut Sys,
    pub id: usize,
    /// Niveau de l'interruption la plus forte en attente (0 : aucune), 16 pour NMI.
    pub irq: u32,
    /// Début du bloc en cours (cycles depuis la mise en marche).
    pub time: i64,
    /// Cycles d'attente ajoutés après le bloc (accès lents, division).
    pub stall: u32,
    pub on: bool,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
    pub table: Vec<(u32, Option<BlockFn>)>,
    pub blocks_run: u64,
    pub onchip: OnChip,
    pub data_array: Box<[u8; 4104]>,
    pub addr_array: Box<[u32; 256]>,
    /// Rangs de 32 octets du tableau de données qui portent du code traduit, et ses blocs.
    pub own_lines: [bool; 128],
    pub own_blocks: Vec<u32>,
}

pub mod offsets {
    use super::Sh2;
    use std::mem::offset_of;
    pub const R: i32 = offset_of!(Sh2, r) as i32;
    pub const PC: i32 = offset_of!(Sh2, pc) as i32;
    pub const CYCLES: i32 = offset_of!(Sh2, cycles) as i32;
    pub const HALTED: i32 = offset_of!(Sh2, halted) as i32;
    pub const LIMIT: i32 = offset_of!(Sh2, limit) as i32;
    pub const HELPERS: i32 = offset_of!(Sh2, helpers) as i32;
    pub const READ_MAP: i32 = offset_of!(Sh2, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(Sh2, write_map) as i32;
}

#[derive(Clone, Copy, Default, Debug)]
pub struct DmaCh {
    pub sar: u32,
    pub dar: u32,
    pub tcr: u32,
    pub chcr: u32,
    pub vcr: u32,
    /// Fin du transfert (cycles), tant qu'il n'est pas signalé.
    pub done_at: i64,
    pub busy: bool,
}

#[derive(Clone, Default)]
pub struct OnChip {
    pub raw: Vec<u8>,
    // FRT.
    pub tier: u8,
    pub ftcsr: u8,
    pub frc: u16,
    pub ocr: [u16; 2],
    pub tcr: u8,
    pub tocr: u8,
    pub ficr: u16,
    frt_rest: i64,
    frt_time: i64,
    tmp: u8,
    // WDT.
    pub wtcsr: u8,
    pub wtcnt: u8,
    pub rstcsr: u8,
    wdt_rest: i64,
    wdt_time: i64,
    // INTC.
    pub ipra: u16,
    pub iprb: u16,
    pub vcra: u16,
    pub vcrb: u16,
    pub vcrc: u16,
    pub vcrd: u16,
    pub vcrwdt: u16,
    pub icr: u16,
    // Cache.
    pub ccr: u8,
    // DIVU.
    pub dvsr: u32,
    pub dvdnt: u32,
    pub dvcr: u32,
    pub vcrdiv: u32,
    pub dvdnth: u32,
    pub dvdntl: u32,
    pub dvdntuh: u32,
    pub dvdntul: u32,
    div_ready: i64,
    // DMAC.
    pub dma: [DmaCh; 2],
    pub dmaor: u32,
    pub drcr: [u8; 2],
    // BSC.
    pub bsc: [u32; 8],
    /// Interruption externe présentée au maître par la SCU (niveau), NMI.
    pub irl: u32,
    pub nmi: bool,
    /// Entrées à vecteur automatique (esclave).
    pub hint: bool,
    pub vint: bool,
}

/// Instructions de saut (interdites dans un créneau de retard).
pub fn branches(op: u32) -> bool {
    matches!(op >> 12, 0xA | 0xB) || matches!(op & 0xFF00, 0x8900 | 0x8B00 | 0x8D00 | 0x8F00 | 0xC300) || matches!(op & 0xF0FF, 0x0003 | 0x0023 | 0x400B | 0x402B) || matches!(op, 0x000B | 0x002B)
}
pub fn delayed(op: u32) -> bool {
    branches(op) && !matches!(op & 0xFF00, 0x8900 | 0x8B00 | 0xC300)
}
/// Instructions définies.
pub fn legal(op: u32) -> bool {
    let (n, m, k) = (op >> 8 & 15, op >> 4 & 15, op & 15);
    match op >> 12 {
        0 => match k {
            2 => m < 3,
            3 => matches!(m, 0 | 2),
            4..=7 | 12..=15 => true,
            8 => n == 0 && m < 3,
            9 => n == 0 && m < 2 || m == 2,
            10 => m < 3,
            11 => n == 0 && m < 3,
            _ => false,
        },
        1 | 5 | 6 | 7 | 9 | 0xA | 0xB | 0xC | 0xD | 0xE => true,
        2 => k != 3,
        3 => !matches!(k, 1 | 9),
        4 => match op & 0xFF {
            0x00..=0x0B | 0x0E | 0x10..=0x13 | 0x15..=0x1B | 0x1E | 0x20..=0x2B | 0x2E => true,
            _ => k == 15,
        },
        8 => matches!(n, 0 | 1 | 4 | 5 | 8 | 9 | 11 | 13 | 15),
        _ => false,
    }
}

/// MAC avec saturation : accumulateur MACH:MACL.
pub fn mac_sat(acc: u64, x: u32, y: u32, size: u32) -> u64 {
    let p = x as i32 as i64 * y as i32 as i64;
    if size == 4 {
        let m = ((acc as i64) << 16) >> 16;
        (m as i128 + p as i128).clamp(-(1i128 << 47), (1i128 << 47) - 1) as i64 as u64
    } else {
        let s = acc as u32 as i32 as i64 + p;
        let c = s.clamp(i32::MIN as i64, i32::MAX as i64);
        let h = (acc >> 32) as u32 | (c != s) as u32;
        (h as u64) << 32 | c as u32 as u64
    }
}

/// Diviseur : (reste, quotient, débordement). Au débordement, trois tours de division sont faits ; le quotient est
/// saturé si l'interruption de débordement n'est pas demandée.
pub fn divide(n: i64, d: i32, irq: bool) -> (u32, u32, bool) {
    let dd = d as i64;
    if d != 0 {
        if let Some(q) = n.checked_div(dd) {
            if q as i32 as i64 == q {
                return ((n % dd) as u32, q as u32, false);
            }
        }
    }
    let (mut h, mut l) = ((n >> 32) as i32, n as u32);
    let neg = (h < 0) != (d < 0);
    let m = d < 0;
    let mut q = h < 0;
    for _ in 0..3 {
        // Un pas de DIV1 : soustraction si Q = M.
        let top = h < 0;
        let x = (h as u32) << 1 | l >> 31;
        let (r, carry) = if q == m { x.overflowing_sub(d as u32) } else { x.overflowing_add(d as u32) };
        q = top ^ m ^ carry;
        let t = q == m;
        l = l << 1 | t as u32;
        h = r as i32;
    }
    let l = if irq { l } else if neg { 0x8000_0000 } else { 0x7FFF_FFFF };
    (h as u32, l, true)
}

impl Sh2 {
    pub fn new(id: usize) -> Box<Sh2> {
        let mut c = Box::new(Sh2 {
            r: [0; 32],
            pc: 0,
            cycles: 0,
            halted: 0,
            limit: 0,
            helpers: [h_read as *const () as usize, h_write8 as *const () as usize, h_write16 as *const () as usize, h_write32 as *const () as usize, h_exception as *const () as usize, h_mac as *const () as usize, 0, 0],
            read_map: 0,
            write_map: 0,
            sys: std::ptr::null_mut(),
            id,
            irq: 0,
            time: 0,
            stall: 0,
            on: id == 0,
            reads: vec![0; 1 << 20],
            writes: vec![0; 1 << 20],
            table: vec![(1, None); TABLE],
            blocks_run: 0,
            onchip: OnChip::default(),
            data_array: Box::new([0; 4104]),
            addr_array: Box::new([0; 256]),
            own_lines: [false; 128],
            own_blocks: Vec::new(),
        });
        c.read_map = c.reads.as_ptr() as usize;
        c.write_map = c.writes.as_ptr() as usize;
        let p = c.data_array.as_mut_ptr() as usize;
        // Tableau de données du cache (mémoire rapide privée).
        for page in 0xC_0000..0xC_0010usize {
            let e = p.wrapping_sub(page << 12);
            c.reads[page] = e;
            c.writes[page] = e;
        }
        c.reset_chip();
        c
    }
    /// Code placé dans le tableau de données : écritures surveillées.
    pub fn own_code(&mut self, pc: u32, ranges: &[(u32, u32)]) {
        for &(a, b) in ranges {
            for k in (a & 0xFFF) >> 5..=((a & 0xFFF) + (b - a).max(1) - 1) >> 5 {
                self.own_lines[(k & 127) as usize] = true;
            }
        }
        if self.own_blocks.is_empty() {
            self.writes[0xC_0000..0xC_0010].fill(0);
        }
        self.own_blocks.push(pc);
    }
    fn own_changed(&mut self) {
        for pc in self.own_blocks.drain(..) {
            let s = (pc >> 1 ^ pc >> 17) as usize & (TABLE - 1);
            if self.table[s].0 == pc {
                self.table[s] = (1, None);
            }
        }
        self.own_lines = [false; 128];
        self.limit = 0;
        for page in 0xC_0000..0xC_0010usize {
            self.writes[page] = self.reads[page];
        }
    }
    fn reset_chip(&mut self) {
        let t = self.time;
        self.onchip = OnChip { raw: vec![0; 512], tier: 1, tocr: 0xE0, wtcsr: 0x18, rstcsr: 0x1F, ocr: [0xFFFF; 2], frt_time: t, wdt_time: t, ..Default::default() };
        self.onchip.bsc = [0x03F0, 0xFC, 0xAAFF, 0, 0, 0, 0, 0];
    }
    /// Mise en marche : PC et pile lus en 0.
    pub fn power(&mut self) {
        self.r = [0; 32];
        self.r[IMASK] = 15;
        self.halted = 0;
        self.irq = 0;
        self.reset_chip();
        // SAFETY : la machine vit aussi longtemps que ses processeurs.
        let s = unsafe { &mut *self.sys };
        self.pc = s.read(self.id, 0, 4);
        self.r[15] = s.read(self.id, 4, 4);
    }

    #[inline]
    pub fn slot(pc: u32) -> usize {
        (pc >> 1 ^ pc >> 17) as usize & (TABLE - 1)
    }
    pub fn now(&self) -> i64 {
        self.time + self.cycles as i64
    }

    /// Exécute jusqu'à l'instant `until`.
    pub fn run(&mut self, until: i64) {
        if !self.on {
            self.time = until;
            return;
        }
        self.cycles = 0;
        // SAFETY : voir `power`.
        let verify = unsafe { (*self.sys).verify };
        while self.time < until {
            if self.irq > self.r[IMASK] {
                self.accept();
            }
            if self.halted != 0 {
                self.time = until;
                break;
            }
            let (k, f) = self.table[Self::slot(self.pc)];
            let f = match f {
                Some(f) if k == self.pc => f,
                _ => unsafe { (*self.sys).block(self) },
            };
            self.limit = (until - self.time).min(1 << 20) as i32;
            self.stall = 0;
            self.blocks_run += 1;
            let c = if verify {
                // SAFETY : voir `power`.
                unsafe { (*self.sys).checked(self, f) }
            } else {
                // SAFETY : bloc traduit pour ce processeur, dont les tables sont valides.
                unsafe { f(self as *mut Sh2 as *mut u8) }
            };
            self.cycles = 0;
            let n = (c & !recomp::IDLE) as i64;
            if c & recomp::IDLE != 0 && self.irq <= self.r[IMASK] {
                self.time = until.max(self.time + n);
            } else {
                self.time += n + self.stall as i64;
            }
        }
        self.tick();
    }

    /// Entrée d'exception : SR et PC empilés, PC lu dans la table.
    pub fn enter(&mut self, vector: u32, pc: u32) {
        // SAFETY : voir `power`.
        let sys = unsafe { &mut *self.sys };
        let sr = self.sr();
        if sys.trace && vector < 16 {
            println!("SH-2 {} : exception {vector}, PC {pc:08X} (bloc {:08X}), PR {:08X}, {:X?}", self.id, self.pc, self.r[PR], &self.r[..16]);
        }
        let sp = self.r[15].wrapping_sub(8);
        sys.write(self.id, sp.wrapping_add(4), sr, 4);
        sys.write(self.id, sp, pc, 4);
        self.r[15] = sp;
        self.pc = sys.read(self.id, self.r[VBR].wrapping_add(vector * 4), 4);
    }
    pub fn sr(&self) -> u32 {
        self.r[T] | self.r[S] << 1 | self.r[IMASK] << 4 | self.r[Q] << 8 | self.r[M] << 9
    }

    // --- Interruptions ---

    /// Interruption la plus forte : (niveau, vecteur, source).
    fn pending(&self) -> (u32, u32, u32) {
        let o = &self.onchip;
        let mut best = (0, 0, 0);
        let mut add = |level: u32, vec: u32, src: u32| {
            if level > best.0 {
                best = (level, vec, src);
            }
        };
        if o.nmi {
            add(16, 11, 1);
        }
        add(o.irl, 0, 2);
        if o.vint {
            add(6, 0x43, 3);
        }
        if o.hint {
            add(2, 0x41, 4);
        }
        if o.dvcr & 3 == 3 {
            add(o.ipra as u32 >> 12, o.vcrdiv & 0x7F, 0);
        }
        for c in &o.dma {
            if c.chcr & 6 == 6 && !c.busy {
                add(o.ipra as u32 >> 8 & 15, c.vcr & 0x7F, 0);
            }
        }
        if o.wtcsr & 0xC0 == 0x80 {
            add(o.ipra as u32 >> 4 & 15, o.vcrwdt as u32 >> 8 & 0x7F, 0);
        }
        let l = o.iprb as u32 >> 8 & 15;
        if o.ftcsr & o.tier & 0x80 != 0 {
            add(l, o.vcrc as u32 >> 8 & 0x7F, 0);
        }
        if o.ftcsr & o.tier & 0x0C != 0 {
            add(l, o.vcrc as u32 & 0x7F, 0);
        }
        if o.ftcsr & o.tier & 0x02 != 0 {
            add(l, o.vcrd as u32 >> 8 & 0x7F, 0);
        }
        best
    }
    pub fn recalc(&mut self) {
        self.irq = self.pending().0;
        if self.irq > 0 {
            // Les boucles internes s'arrêtent pour prendre l'interruption.
            self.limit = 0;
        }
    }
    fn accept(&mut self) {
        let (level, mut vec, src) = self.pending();
        self.irq = level;
        if level <= self.r[IMASK] {
            return;
        }
        match src {
            1 => self.onchip.nmi = false,
            2 => {
                // SAFETY : voir `power`.
                vec = unsafe { (*self.sys).irl_taken() };
                if vec == 0 {
                    self.recalc();
                    return;
                }
            }
            3 => self.onchip.vint = false,
            4 => self.onchip.hint = false,
            _ => {}
        }
        self.halted = 0;
        let pc = self.pc;
        self.enter(vec, pc);
        self.r[IMASK] = level.min(15);
        // Vecteur lu, SR et PC empilés, premières instructions absentes du cache.
        self.time += if src == 2 { 60 } else { 30 };
        self.recalc();
    }

    // --- Temps : FRT, WDT, fin des DMA ---

    pub fn tick(&mut self) {
        let now = self.now();
        self.frt_to(now);
        self.wdt_to(now);
        self.dma_to(now);
    }
    fn dma_to(&mut self, now: i64) {
        let mut done = false;
        for c in &mut self.onchip.dma {
            if c.busy && now >= c.done_at {
                c.busy = false;
                c.chcr |= 2;
                done = true;
            }
        }
        if done {
            self.recalc();
        }
    }
    fn frt_to(&mut self, now: i64) {
        let o = &mut self.onchip;
        let sh = match o.tcr & 3 {
            0 => 3,
            1 => 5,
            2 => 7,
            _ => {
                o.frt_time = now;
                return;
            }
        };
        let total = now - o.frt_time + o.frt_rest;
        o.frt_time = now;
        o.frt_rest = total & ((1 << sh) - 1);
        let mut n = (total >> sh).max(0) as u64;
        let before = o.ftcsr;
        while n > 0 {
            // Jusqu'au prochain événement.
            let cur = o.frc as u64;
            let mut step = 0x1_0000 - cur;
            for t in o.ocr {
                let t = t as u64;
                step = step.min(if t > cur { t - cur } else { t + 0x1_0000 - cur });
            }
            let s = step.min(n);
            n -= s;
            o.frc = (cur + s) as u16;
            if cur + s >= 0x1_0000 {
                o.ftcsr |= 0x02;
            }
            if s == step {
                if o.frc == o.ocr[1] {
                    o.ftcsr |= 0x04;
                }
                if o.frc == o.ocr[0] {
                    o.ftcsr |= 0x08;
                    if o.ftcsr & 1 != 0 {
                        o.frc = 0;
                    }
                }
            }
        }
        if o.ftcsr != before {
            self.recalc();
        }
    }
    fn wdt_to(&mut self, now: i64) {
        let o = &mut self.onchip;
        let sh = [1, 6, 7, 8, 9, 10, 12, 13][(o.wtcsr & 7) as usize];
        let total = now - o.wdt_time + o.wdt_rest;
        o.wdt_time = now;
        if o.wtcsr & 0x20 == 0 || total < 0 {
            o.wdt_rest = 0;
            return;
        }
        o.wdt_rest = total & ((1 << sh) - 1);
        let n = o.wtcnt as i64 + (total >> sh);
        o.wtcnt = n as u8;
        if n > 0xFF && o.wtcsr & 0x40 == 0 {
            o.wtcsr |= 0x80;
            self.recalc();
        }
    }
    /// Entrée de capture du FRT (écriture de l'autre processeur).
    pub fn input_capture(&mut self) {
        let now = self.now();
        self.frt_to(now);
        self.onchip.ficr = self.onchip.frc;
        self.onchip.ftcsr |= 0x80;
        self.recalc();
    }

    // --- Registres internes ---

    /// Accès aux registres internes et au cache (adresses ≥ 0x40000000).
    pub fn read_chip(&mut self, a: u32, n: u32) -> u32 {
        match a >> 29 {
            7 if a >= 0xFFFF_FE00 => self.read_reg(a & 0x1FF, n),
            6 => (0..n).fold(0, |v, i| v << 8 | self.data_array[(a + i & 0xFFF) as usize] as u32),
            3 => self.addr_array[(a >> 4 & 63) as usize | ((self.onchip.ccr >> 6) as usize) << 6],
            _ => 0,
        }
    }
    pub fn write_chip(&mut self, a: u32, v: u32, n: u32) {
        match a >> 29 {
            7 if a >= 0xFFFF_FE00 => self.write_reg(a & 0x1FF, v, n),
            6 => {
                for i in 0..n {
                    self.data_array[(a + i & 0xFFF) as usize] = (v >> (8 * (n - 1 - i))) as u8;
                }
                if self.own_lines[((a & 0xFFF) >> 5) as usize] {
                    self.own_changed();
                }
            }
            3 => {
                // Tableau d'adresses : étiquette, bit de validité et ordre d'usage.
                self.addr_array[(a >> 4 & 63) as usize | ((self.onchip.ccr >> 6) as usize) << 6] = a & 0x1FFF_FC04 | v & 0x3F0;
            }
            _ => {}
        }
    }
    fn read_reg(&mut self, a: u32, n: u32) -> u32 {
        let now = self.now();
        match a {
            0x100..=0x13F => {
                let v = self.read_div(a);
                part32(v, a, n)
            }
            0x180..=0x1B3 => {
                self.dma_to(now);
                let o = &self.onchip;
                let v = match a & 0x1FC {
                    0x1A0 => o.dma[0].vcr,
                    0x1A8 => o.dma[1].vcr,
                    0x1B0 => o.dmaor,
                    x => {
                        let c = &o.dma[(x >> 4 & 1) as usize];
                        match x & 12 {
                            0 => c.sar,
                            4 => c.dar,
                            8 => c.tcr,
                            _ => c.chcr,
                        }
                    }
                };
                part32(v, a, n)
            }
            0x1E0..=0x1FF => {
                let mut v = self.onchip.bsc[(a >> 2 & 7) as usize];
                if a & !3 == 0x1E0 {
                    v = v & 0x7FFF | (self.id as u32) << 15;
                }
                part32(v, a, n)
            }
            _ => {
                if (0x10..0x1A).contains(&a) {
                    self.frt_to(now);
                }
                if (0x80..0x84).contains(&a) {
                    self.wdt_to(now);
                }
                (0..n).fold(0, |v, i| v << 8 | self.read_reg8(a + i) as u32)
            }
        }
    }
    fn read_reg8(&mut self, a: u32) -> u8 {
        let o = &mut self.onchip;
        let h = |v: u16| if a & 1 == 0 { (v >> 8) as u8 } else { v as u8 };
        match a {
            0x04 => 0x84,
            0x10 => o.tier | 1,
            0x11 => o.ftcsr,
            0x12 => {
                o.tmp = o.frc as u8;
                (o.frc >> 8) as u8
            }
            0x13 => o.tmp,
            0x14 | 0x15 => h(o.ocr[(o.tocr >> 4 & 1) as usize]),
            0x16 => o.tcr,
            0x17 => o.tocr | 0xE0,
            0x18 => {
                o.tmp = o.ficr as u8;
                (o.ficr >> 8) as u8
            }
            0x19 => o.tmp,
            0x60 | 0x61 => h(o.iprb),
            0x62 | 0x63 => h(o.vcra),
            0x64 | 0x65 => h(o.vcrb),
            0x66 | 0x67 => h(o.vcrc),
            0x68 | 0x69 => h(o.vcrd),
            0x71 | 0x72 => o.drcr[(a - 0x71) as usize],
            0x80 => o.wtcsr | 0x18,
            0x81 => o.wtcnt,
            0x83 => o.rstcsr | 0x1F,
            0x92 => o.ccr,
            0xE0 | 0xE1 => h(o.icr | 0x8000),
            0xE2 | 0xE3 => h(o.ipra),
            0xE4 | 0xE5 => h(o.vcrwdt),
            _ => o.raw[(a & 0x1FF) as usize],
        }
    }
    fn write_reg(&mut self, a: u32, v: u32, n: u32) {
        let now = self.now();
        match a {
            0x100..=0x13F => return self.write_div(a, v),
            0x180..=0x1B3 => return self.write_dma(a, v),
            0x1E0..=0x1FF => {
                if n == 4 && v >> 16 == 0xA55A {
                    self.onchip.bsc[(a >> 2 & 7) as usize] = v & 0xFFFF;
                }
                return;
            }
            0x80..=0x83 => {
                if n == 2 {
                    self.write_wdt(a, v);
                }
                return;
            }
            0x10..=0x19 => self.frt_to(now),
            _ => {}
        }
        for i in 0..n {
            self.write_reg8(a + i, (v >> (8 * (n - 1 - i))) as u8);
        }
        self.recalc();
    }
    fn write_reg8(&mut self, a: u32, v: u8) {
        let o = &mut self.onchip;
        let put = |r: &mut u16| *r = if a & 1 == 0 { *r & 0xFF | (v as u16) << 8 } else { *r & 0xFF00 | v as u16 };
        match a {
            0x10 => o.tier = v,
            // Les indicateurs ne s'effacent qu'en y écrivant 0.
            0x11 => o.ftcsr = o.ftcsr & v & 0x8E | v & 1,
            0x12 | 0x14 => o.tmp = v,
            0x13 => {
                o.frc = (o.tmp as u16) << 8 | v as u16;
                o.frt_rest = 0;
            }
            0x15 => o.ocr[(o.tocr >> 4 & 1) as usize] = (o.tmp as u16) << 8 | v as u16,
            0x16 => o.tcr = v & 0x83,
            0x17 => o.tocr = v & 0x13,
            0x60 | 0x61 => put(&mut o.iprb),
            0x62 | 0x63 => put(&mut o.vcra),
            0x64 | 0x65 => put(&mut o.vcrb),
            0x66 | 0x67 => put(&mut o.vcrc),
            0x68 | 0x69 => put(&mut o.vcrd),
            0x71 | 0x72 => o.drcr[(a - 0x71) as usize] = v & 3,
            0x92 => o.ccr = v & 0xCF,
            0xE0 | 0xE1 => {
                put(&mut o.icr);
                o.icr &= 0x0101;
            }
            0xE2 | 0xE3 => put(&mut o.ipra),
            0xE4 | 0xE5 => put(&mut o.vcrwdt),
            _ => o.raw[(a & 0x1FF) as usize] = v,
        }
    }
    fn write_wdt(&mut self, a: u32, v: u32) {
        let now = self.now();
        self.wdt_to(now);
        let o = &mut self.onchip;
        match (a, v >> 8 & 0xFF) {
            (0x80, 0x5A) => o.wtcnt = v as u8,
            (0x80, 0xA5) => {
                o.wtcsr = (v as u8) & (o.wtcsr | 0x7F);
                if v & 0x20 == 0 {
                    o.wtcnt = 0;
                }
            }
            (0x82, 0x5A) => o.rstcsr = o.rstcsr & 0x80 | v as u8 & 0x60,
            (0x82, 0xA5) => o.rstcsr &= v as u8 | 0x7F,
            _ => {}
        }
        self.recalc();
    }

    // --- Division ---

    fn read_div(&mut self, a: u32) -> u32 {
        // Le processeur attend la fin de la division (39 cycles).
        let wait = self.onchip.div_ready - self.now();
        if wait > 0 {
            self.stall += wait as u32;
            self.onchip.div_ready = 0;
        }
        let o = &self.onchip;
        match a & 0x1C {
            0x00 => o.dvsr,
            0x04 => o.dvdnt,
            0x08 => o.dvcr,
            0x0C => o.vcrdiv,
            0x10 => o.dvdnth,
            0x14 => o.dvdntl,
            0x18 => o.dvdntuh,
            _ => o.dvdntul,
        }
    }
    fn write_div(&mut self, a: u32, v: u32) {
        let o = &mut self.onchip;
        match a & 0x1C {
            0x00 => o.dvsr = v,
            0x04 => {
                let n = v as i32 as i64;
                self.start_div(n);
            }
            0x08 => o.dvcr = v & 3,
            0x0C => o.vcrdiv = v & 0xFFFF,
            0x10 => o.dvdnth = v,
            0x14 => {
                let n = ((o.dvdnth as u64) << 32 | v as u64) as i64;
                self.start_div(n);
            }
            0x18 => o.dvdntuh = v,
            _ => o.dvdntul = v,
        }
        self.recalc();
    }
    fn start_div(&mut self, n: i64) {
        let now = self.now();
        let o = &mut self.onchip;
        let (h, l, over) = divide(n, o.dvsr as i32, o.dvcr & 2 != 0);
        o.dvcr |= over as u32;
        (o.dvdnth, o.dvdntl, o.dvdnt, o.dvdntuh, o.dvdntul) = (h, l, l, h, l);
        o.div_ready = now + if over { 6 } else { 39 };
    }

    // --- DMAC ---

    fn write_dma(&mut self, a: u32, v: u32) {
        let o = &mut self.onchip;
        match a & 0x1FC {
            0x1A0 => o.dma[0].vcr = v & 0xFFFF,
            0x1A8 => o.dma[1].vcr = v & 0xFFFF,
            0x1B0 => o.dmaor = o.dmaor & v & 6 | v & 9,
            x => {
                let c = &mut o.dma[(x >> 4 & 1) as usize];
                match x & 12 {
                    0 => c.sar = v,
                    4 => c.dar = v,
                    8 => c.tcr = v & 0xFF_FFFF,
                    _ => c.chcr = c.chcr & v & 2 | v & 0xFFFD,
                }
            }
        }
        for i in 0..2 {
            let c = &self.onchip.dma[i];
            if c.chcr & 3 == 1 && self.onchip.dmaor & 7 == 1 && !c.busy {
                self.run_dma(i);
            }
        }
        self.recalc();
    }
    /// Transfert fait d'un coup ; sa fin est signalée après sa durée.
    fn run_dma(&mut self, i: usize) {
        // SAFETY : voir `power`.
        let sys = unsafe { &mut *self.sys };
        let c = self.onchip.dma[i];
        let (mut s, mut d) = (c.sar, c.dar);
        let units = if c.tcr == 0 { 0x100_0000 } else { c.tcr };
        let kind = c.chcr >> 10 & 3;
        let size = [1u32, 2, 4, 4][kind as usize];
        let step = |m: u32| match m & 3 {
            1 => size,
            2 => size.wrapping_neg(),
            _ => 0,
        };
        // Blocs de 16 octets : la source avance toujours.
        let ds = if kind == 3 { 4 } else { step(c.chcr >> 12) };
        let dd = step(c.chcr >> 14);
        let units = if kind == 3 { units & !3 } else { units };
        for _ in 0..units {
            let v = sys.read(self.id, s, size);
            sys.write(self.id, d, v, size);
            s = s.wrapping_add(ds);
            d = d.wrapping_add(dd);
        }
        let now = self.now();
        let c = &mut self.onchip.dma[i];
        (c.sar, c.dar, c.tcr) = (s, d, 0);
        c.busy = true;
        c.done_at = now + units as i64 * if size == 4 { 4 } else { 3 } + 10;
    }
}

fn part32(v: u32, a: u32, n: u32) -> u32 {
    match n {
        4 => v,
        2 => v >> (16 - (a & 2) * 8) & 0xFFFF,
        _ => v >> (24 - (a & 3) * 8) & 0xFF,
    }
}

// --- Runtime du code recompilé ---

fn cpu<'a>(c: *mut Sh2) -> (&'a mut Sh2, &'a mut Sys) {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    unsafe { (&mut *c, &mut *(*c).sys) }
}
extern "C" fn h_read(c: *mut Sh2, a: u32, n: u32) -> u32 {
    let (c, s) = cpu(c);
    s.read(c.id, a, n)
}
extern "C" fn h_write8(c: *mut Sh2, a: u32, v: u32) {
    let (c, s) = cpu(c);
    s.write(c.id, a, v & 0xFF, 1)
}
extern "C" fn h_write16(c: *mut Sh2, a: u32, v: u32) {
    let (c, s) = cpu(c);
    s.write(c.id, a, v & 0xFFFF, 2)
}
extern "C" fn h_write32(c: *mut Sh2, a: u32, v: u32) {
    let (c, s) = cpu(c);
    s.write(c.id, a, v, 4)
}
extern "C" fn h_exception(c: *mut Sh2, vector: u32, pc: u32) {
    cpu(c).0.enter(vector, pc)
}
extern "C" fn h_mac(acc: u64, x: u32, y: u32, size: u32) -> u64 {
    mac_sat(acc, x, y, size)
}

// --- Interpréteur de référence ---

pub trait RefBus {
    fn read(&mut self, a: u32, n: u32) -> u32;
    fn write(&mut self, a: u32, v: u32, n: u32);
    fn code(&mut self, a: u32) -> u8;
}

/// La description commune, sur l'adresse entière (elle masque les 3 bits hauts, qui comptent ici).
pub struct Ref<'a, B> {
    pub st: State,
    pub bus: &'a mut B,
    next: Option<u32>,
    pub halted: bool,
    pub cycles: u32,
}

impl<'a, B: RefBus> Ref<'a, B> {
    pub fn new(r: &[u32; 32], pc: u32, bus: &'a mut B) -> Self {
        let mut st = State::default();
        st.r = *r;
        st.pc = pc;
        Ref { st, bus, next: None, halted: false, cycles: 0 }
    }
    /// Une instruction (avec son créneau) ; cycles comptés comme le recompilateur.
    pub fn step(&mut self) {
        let pc = self.st.pc;
        let at = |b: &mut B, a: u32| (b.code(a) as u32) << 8 | b.code(a.wrapping_add(1)) as u32;
        let op = at(self.bus, pc);
        self.cycles += recomp::cost(op);
        if delayed(op) {
            let s = at(self.bus, pc.wrapping_add(2));
            self.cycles += recomp::cost(s);
        }
        self.next = None;
        let cond = matches!(op & 0xFF00, 0x8900 | 0x8B00 | 0x8D00 | 0x8F00);
        if cond && (self.st.r[T] != 0) == (op & 0x0200 == 0) {
            self.cycles += recomp::taken(op);
        }
        let (n, _) = desc::Sh2::step(self, pc);
        self.st.pc = self.next.unwrap_or(n);
    }
}

impl<B: RefBus> Sem for Ref<'_, B> {
    type V = u32;
    fn k(&mut self, v: u32) -> u32 {
        v
    }
    fn add(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }
    fn sub(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_sub(b)
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_mul(b)
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        a & b
    }
    fn andk(&mut self, a: u32, n: u32) -> u32 {
        // Masque d'adresse de la description : jamais un opérande (les immédiats ont 8 ou 16 bits).
        if n == desc::ADDR_MASK {
            a
        } else {
            a & n
        }
    }
    fn or(&mut self, a: u32, b: u32) -> u32 {
        a | b
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        a ^ b
    }
    fn shl(&mut self, a: u32, b: u32) -> u32 {
        a << (b & 31)
    }
    fn shr(&mut self, a: u32, b: u32) -> u32 {
        a >> (b & 31)
    }
    fn sar(&mut self, a: u32, b: u32) -> u32 {
        ((a as i32) >> (b & 31)) as u32
    }
    fn mul_wide(&mut self, a: u32, b: u32, signed: bool) -> (u32, u32) {
        let p = if signed { (a as i32 as i64 * b as i32 as i64) as u64 } else { a as u64 * b as u64 };
        ((p >> 32) as u32, p as u32)
    }
    fn eq(&mut self, a: u32, b: u32) -> u32 {
        (a == b) as u32
    }
    fn ltu(&mut self, a: u32, b: u32) -> u32 {
        (a < b) as u32
    }
    fn lts(&mut self, a: u32, b: u32) -> u32 {
        ((a as i32) < b as i32) as u32
    }
    fn popcnt(&mut self, a: u32) -> u32 {
        a.count_ones()
    }
    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        if c != 0 {
            a
        } else {
            b
        }
    }
    fn get(&mut self, r: usize) -> u32 {
        self.st.r[r]
    }
    fn set(&mut self, r: usize, v: u32) {
        if self.next.is_none() {
            self.st.r[r] = v;
        }
    }
    fn read8(&mut self, a: u32) -> u32 {
        self.bus.read(a, 1)
    }
    fn write8(&mut self, a: u32, v: u32) {
        self.bus.write(a, v & 0xFF, 1)
    }
    fn read_be(&mut self, a: u32, n: u32) -> u32 {
        self.bus.read(a, n)
    }
    fn write_be(&mut self, a: u32, v: u32, n: u32) {
        let v = match n {
            1 => v & 0xFF,
            2 => v & 0xFFFF,
            _ => v,
        };
        self.bus.write(a, v, n)
    }
    fn port_in(&mut self, a: u32) -> u32 {
        self.read8(a)
    }
    fn port_out(&mut self, a: u32, v: u32) {
        self.write8(a, v)
    }
    fn cycles(&mut self, _: u32) {}
    fn cycles_v(&mut self, _: u32) {}
    fn call(&mut self, f: u32, a: u32, b: u32) -> u32 {
        desc::Sh2::call(f, &mut self.st, a, b)
    }
    fn branch(&mut self, c: u32, _: u32, to: u32) {
        if c != 0 && self.next.is_none() {
            self.next = Some(to);
        }
    }
    fn jump(&mut self, to: u32) {
        if self.next.is_none() {
            self.next = Some(to);
        }
    }
    fn halt(&mut self) {
        self.halted = true;
    }
    fn code(&mut self, a: u32) -> u8 {
        self.bus.code(a)
    }
    fn mode(&self) -> u32 {
        0
    }
}
