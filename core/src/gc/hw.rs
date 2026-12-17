//! Matériel de la GameCube vu du processeur : interfaces PI, MI, VI, SI, EXI, AI, DI, CP, PE et DSP, échéances.
use super::disc::Disc;
use super::dsp::Dsp;
use super::exi::Exi;
use super::gx::Gx;
use super::si::Si;
use crate::ppc::Cpu;

pub const RAM_SIZE: u32 = 24 << 20;
pub const ARAM_SIZE: u32 = 16 << 20;
/// Fréquence du processeur.
pub const CLOCK: u64 = 486_000_000;
/// Cache verrouillé (adresse effective et physique).
pub const LC_BASE: u32 = 0xE000_0000;

pub const INT_DI: u32 = 1 << 2;
pub const INT_SI: u32 = 1 << 3;
pub const INT_EXI: u32 = 1 << 4;
pub const INT_AI: u32 = 1 << 5;
pub const INT_DSP: u32 = 1 << 6;
pub const INT_VI: u32 = 1 << 8;
pub const INT_TOKEN: u32 = 1 << 9;
pub const INT_FINISH: u32 = 1 << 10;
pub const INT_CP: u32 = 1 << 11;

pub fn be16(b: &[u8], o: usize) -> u32 {
    u16::from_be_bytes([b[o], b[o + 1]]) as u32
}
pub fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
pub fn put16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_be_bytes());
}
pub fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_be_bytes());
}

/// Échéances (une seule de chaque sorte à la fois).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Ev {
    Vi,
    Di,
    Si,
    Exi0,
    Exi1,
    Exi2,
    Audio,
    AiCount,
    Aram,
    DspMail,
    Token,
    Finish,
    Dsp,
}
const EVENTS: [Ev; 13] = [Ev::Vi, Ev::Di, Ev::Si, Ev::Exi0, Ev::Exi1, Ev::Exi2, Ev::Audio, Ev::AiCount, Ev::Aram, Ev::DspMail, Ev::Token, Ev::Finish, Ev::Dsp];
pub const NEVER: u64 = u64::MAX;

/// Interface vidéo.
pub struct Vi {
    pub r: [u16; 0x80],
    /// Demi-ligne courante dans la trame double.
    pub half: u32,
    /// Instant du début de la demi-ligne courante.
    pub at: u64,
    /// Demi-lignes jusqu'à la prochaine échéance.
    step: u32,
    pub fields: u64,
}

pub struct Hw {
    pub ram: Vec<u8>,
    pub aram: Vec<u8>,
    pub lc: Vec<u8>,
    pub cpu: *mut Cpu,
    pub when: [u64; 13],
    pub next: u64,
    /// Registres de PI.
    pub intsr: u32,
    pub intmr: u32,
    pub fifo: [u32; 3],
    pub vi: Vi,
    pub mi: [u16; 64],
    pub di: [u32; 10],
    di_done: u32,
    /// Lecture en cours : place en mémoire, position sur le disque, octets.
    di_read: Option<(usize, u64, usize)>,
    pub disc: Option<Disc>,
    pub exi: Exi,
    pub si: Si,
    pub dsp: Dsp,
    pub gx: Gx,
    /// AI : contrôle, volume, seuil d'interruption, compte d'échantillons et instant de départ.
    pub ai: [u32; 4],
    ai_at: u64,
    /// File du processeur graphique (CP).
    pub cp: [u16; 0x40],
    pub pe: [u16; 16],
    pub token: u16,
    pub stream: super::dtk::Stream,
    /// Image demandée : champ terminé.
    pub field: bool,
    pub unknown: std::collections::BTreeMap<u32, u32>,
    pub trace: bool,
    trace_di: bool,
    /// Lettres du port série de débogage (IPL).
    pub uart: Vec<u8>,
    pub out: Vec<i16>,
}

unsafe impl Send for Hw {}

impl Hw {
    pub fn new(disc: Option<Disc>, pal: bool) -> Box<Hw> {
        let mut vi = Vi { r: [0; 0x80], half: 0, at: 0, step: 1, fields: 0 };
        // Valeurs de démarrage : NTSC ou PAL entrelacé.
        let init: &[(usize, u32)] = if pal {
            &[(0x00, 0x11F5_0101), (0x04, 0x4B6A_01B0), (0x08, 0x02F8_5640), (0x0C, 0x0001_0023), (0x10, 0x0000_0024), (0x30, 0x1139_01B1), (0x34, 0x1001_0001)]
        } else {
            &[(0x00, 0x0F06_0001), (0x04, 0x4769_01AD), (0x08, 0x02EA_5140), (0x0C, 0x0003_0018), (0x10, 0x0002_0019), (0x30, 0x1107_01AE), (0x34, 0x1001_0001)]
        };
        for &(o, v) in init {
            vi.r[o / 2] = (v >> 16) as u16;
            vi.r[o / 2 + 1] = v as u16;
        }
        let mut h = Box::new(Hw {
            ram: vec![0; RAM_SIZE as usize + 64],
            aram: vec![0; ARAM_SIZE as usize],
            lc: vec![0; 0x2_0000 + 64],
            cpu: std::ptr::null_mut(),
            when: [NEVER; 13],
            next: NEVER,
            intsr: 0x1_0000,
            intmr: 0,
            fifo: [0; 3],
            vi,
            mi: [0; 64],
            di: [0; 10],
            di_done: 0,
            di_read: None,
            disc,
            exi: Exi::new(pal),
            si: Si::new(),
            dsp: Dsp::new(),
            gx: Gx::new(),
            ai: [0; 4],
            ai_at: 0,
            cp: [0; 0x40],
            pe: [0; 16],
            token: 0,
            stream: super::dtk::Stream::default(),
            field: false,
            unknown: Default::default(),
            trace_di: std::env::var("GC_DI").is_ok(),
            trace: std::env::var("GC_TRACE").is_ok(),
            uart: Vec::new(),
            out: Vec::new(),
        });
        h.at(Ev::Vi, 1000);
        h
    }

    pub fn cpu(&mut self) -> &mut Cpu {
        // SAFETY : posé par la machine, qui possède les deux.
        unsafe { &mut *self.cpu }
    }
    pub fn now(&self) -> u64 {
        unsafe { (*self.cpu).now() }
    }
    /// Échéance dans `d` cycles.
    pub fn after(&mut self, e: Ev, d: u64) {
        let t = self.now() + d;
        self.at(e, t);
    }
    pub fn at(&mut self, e: Ev, t: u64) {
        self.when[e as usize] = t;
        let n = *self.when.iter().min().unwrap();
        if n < self.next && !self.cpu.is_null() {
            // Plus proche que la fin de la tranche : le processeur rend la main.
            let c = self.cpu();
            c.stop = true;
            c.yield_now();
        }
        self.next = n;
    }
    pub fn cancel(&mut self, e: Ev) {
        self.when[e as usize] = NEVER;
        self.next = *self.when.iter().min().unwrap();
    }

    /// Échéances arrivées à l'instant `t`.
    pub fn run_events(&mut self, t: u64) {
        loop {
            let Some((i, &w)) = self.when.iter().enumerate().min_by_key(|(_, &w)| w) else { return };
            if w > t {
                break;
            }
            self.when[i] = NEVER;
            match EVENTS[i] {
                Ev::Vi => self.vi_half(w),
                Ev::Di => self.di_complete(),
                Ev::Si => self.si_complete(),
                Ev::Exi0 => self.exi_complete(0),
                Ev::Exi1 => self.exi_complete(1),
                Ev::Exi2 => self.exi_complete(2),
                Ev::Audio => self.dsp_audio(w),
                Ev::AiCount => self.ai_irq(),
                Ev::Aram => self.dsp_aram_done(),
                Ev::DspMail => self.dsp_mail(),
                Ev::Token => {
                    self.pe[5] |= 4;
                    self.pe[7] = self.token;
                    self.pe_irq();
                }
                Ev::Finish => {
                    self.pe[5] |= 8;
                    self.pe_irq();
                }
                Ev::Dsp => self.dsp_slice(),
            }
        }
        self.next = *self.when.iter().min().unwrap();
    }

    pub fn irq(&mut self, bit: u32, on: bool) {
        if on {
            self.intsr |= bit;
        } else {
            self.intsr &= !bit;
        }
        let e = self.intsr & self.intmr != 0;
        let c = self.cpu();
        if c.ext != e {
            c.ext = e;
            if e {
                c.yield_now();
            }
        }
    }

    // --- Accès du processeur ---

    pub fn read(&mut self, pa: u32, n: u32) -> u64 {
        match pa >> 16 {
            0x0C00 => {}
            0x0800..=0x09FF => return self.efb_peek(pa) as u64,
            _ => {
                *self.unknown.entry(pa & !3).or_default() += 1;
                return 0;
            }
        }
        match (pa >> 8 & 0xFF, n) {
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, 4) => (self.read16(pa) as u64) << 16 | self.read16(pa + 2) as u64,
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, 2) => self.read16(pa) as u64,
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, 1) => (self.read16(pa & !1) >> if pa & 1 == 0 { 8 } else { 0 }) as u64 & 0xFF,
            (_, 4) => self.read32(pa) as u64,
            (_, 2) => (self.read32(pa & !3) >> if pa & 2 == 0 { 16 } else { 0 }) as u64 & 0xFFFF,
            (_, 1) => (self.read32(pa & !3) >> (24 - 8 * (pa & 3))) as u64 & 0xFF,
            _ => (self.read32(pa) as u64) << 32 | self.read32(pa + 4) as u64,
        }
    }

    pub fn write(&mut self, pa: u32, n: u32, v: u64) {
        match pa >> 16 {
            0x0C00 => {}
            0x0800..=0x09FF => return self.efb_poke(pa, v as u32),
            _ => {
                *self.unknown.entry(pa & !3 | 1).or_default() += 1;
                return;
            }
        }
        if n == 8 {
            self.write(pa, 4, v >> 32);
            self.write(pa + 4, 4, v & 0xFFFF_FFFF);
            return;
        }
        match (pa >> 8 & 0xFF, n) {
            (0x80, _) => {
                // Écriture directe dans la file, sans paquet de 32 octets.
                let b = v.to_be_bytes();
                self.gather(&b[8 - n as usize..]);
            }
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, 4) => {
                self.write16(pa, (v >> 16) as u16);
                self.write16(pa + 2, v as u16);
            }
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, 2) => self.write16(pa, v as u16),
            (0x00 | 0x10 | 0x20..=0x23 | 0x40 | 0x50, _) => {
                let o = self.read16(pa & !1);
                let w = if pa & 1 == 0 { o & 0xFF | (v as u16) << 8 } else { o & 0xFF00 | v as u16 & 0xFF };
                self.write16(pa & !1, w);
            }
            (_, 4) => self.write32(pa, v as u32),
            (_, 2) => {
                let o = self.read32(pa & !3);
                let sh = if pa & 2 == 0 { 16 } else { 0 };
                self.write32(pa & !3, o & !(0xFFFF << sh) | (v as u32 & 0xFFFF) << sh);
            }
            _ => {
                let o = self.read32(pa & !3);
                let sh = 24 - 8 * (pa & 3);
                self.write32(pa & !3, o & !(0xFF << sh) | (v as u32 & 0xFF) << sh);
            }
        }
    }

    fn read16(&mut self, pa: u32) -> u16 {
        let o = (pa & 0xFFF) as usize;
        match pa >> 8 & 0xFF {
            0x00 => self.cp_read(o),
            0x10 => match o {
                0x10..=0x17 => self.gx.bbox(o / 2 - 8),
                _ => self.pe.get(o / 2).copied().unwrap_or(0),
            },
            0x20..=0x23 => match o {
                0x2C => (self.vi_pos().0 + 1) as u16,
                0x2E => self.vi_pos().1 as u16,
                _ => self.vi.r.get(o / 2).copied().unwrap_or(0),
            },
            0x40 => self.mi[(o / 2) & 63],
            _ => self.dsp_read(o),
        }
    }

    fn write16(&mut self, pa: u32, v: u16) {
        let o = (pa & 0xFFF) as usize;
        match pa >> 8 & 0xFF {
            0x00 => self.cp_write(o, v),
            0x10 => match o {
                0x0A => {
                    // Bits 2 et 3 : accusés de réception.
                    self.pe[5] = self.pe[5] & !(v & 12) & !3 | v & 3;
                    self.pe_irq();
                }
                0x0E => {}
                _ => {
                    if let Some(r) = self.pe.get_mut(o / 2) {
                        *r = v;
                    }
                }
            },
            0x20..=0x23 => {
                if let Some(r) = self.vi.r.get_mut(o / 2) {
                    *r = v;
                }
                if (0x30..0x40).contains(&o) {
                    self.vi_irq();
                }
            }
            0x40 => self.mi[(o / 2) & 63] = v,
            _ => self.dsp_write(o, v),
        }
    }

    fn read32(&mut self, pa: u32) -> u32 {
        let o = pa & 0xFFF;
        match pa >> 8 & 0xFF {
            0x30 => match o {
                0 => self.intsr,
                4 => self.intmr,
                0xC => self.fifo[0],
                0x10 => self.fifo[1],
                0x14 => self.fifo[2],
                0x2C => 0x2465_00B1,
                _ => 0,
            },
            0x60 => match o {
                0x1C => self.di[7],
                0x24 => 1,
                _ => self.di.get(o as usize / 4).copied().unwrap_or(0),
            },
            0x64 => self.si_read(o & 0xFF),
            0x68 => self.exi_read(o & 0xFF),
            0x6C => match o & 0xFF {
                8 => self.ai_count(),
                k => self.ai.get(k as usize / 4).copied().unwrap_or(0),
            },
            _ => {
                *self.unknown.entry(pa).or_default() += 1;
                0
            }
        }
    }

    fn write32(&mut self, pa: u32, v: u32) {
        let o = pa & 0xFFF;
        match pa >> 8 & 0xFF {
            0x30 => match o {
                0 => {
                    self.intsr &= !(v & 3);
                    self.irq(0, false);
                }
                4 => {
                    self.intmr = v;
                    self.irq(0, false);
                }
                0xC => self.fifo[0] = v & 0x03FF_FFE0,
                0x10 => self.fifo[1] = v & 0x03FF_FFE0,
                0x14 => self.fifo[2] = v & 0x03FF_FFE0,
                _ => {}
            },
            0x60 => self.di_write(o as usize / 4, v),
            0x64 => self.si_write(o & 0xFF, v),
            0x68 => self.exi_write(o & 0xFF, v),
            0x6C => self.ai_write(o & 0xFF, v),
            _ => {
                *self.unknown.entry(pa | 1).or_default() += 1;
            }
        }
    }

    // --- VI ---

    /// Demi-lignes d'un champ.
    pub fn vi_field_halves(&self) -> u32 {
        let r = &self.vi.r;
        let equ = (r[0] & 15) as u32;
        let acv = (r[0] >> 4) as u32 & 0x3FF;
        let (psb, prb) = ((r[6] & 0x3FF) as u32, (r[7] & 0x3FF) as u32);
        (equ * 3 + acv * 2 + psb + prb).clamp(200, 2000)
    }
    pub fn vi_acv(&self) -> u32 {
        (self.vi.r[0] >> 4) as u32 & 0x3FF
    }
    pub fn vi_interlaced(&self) -> bool {
        self.vi.r[1] & 4 == 0 && self.vi.r[0x6C / 2] & 1 == 0
    }
    fn vi_half_cycles(&self) -> u64 {
        // Demi-ligne : HLW échantillons à 13,5 MHz (27 MHz en balayage progressif).
        let hlw = (self.vi.r[3] & 0x1FF).max(1) as u64;
        hlw * if self.vi.r[0x6C / 2] & 1 != 0 { 18 } else { 36 }
    }
    pub fn fps(&self) -> f64 {
        CLOCK as f64 / (self.vi_field_halves() as u64 * self.vi_half_cycles()) as f64
    }
    /// Position (ligne de la trame, point).
    fn vi_pos(&self) -> (u32, u32) {
        let c = self.vi_half_cycles();
        let hlw = (self.vi.r[3] & 0x1FF).max(1) as u64;
        let d = self.now().saturating_sub(self.vi.at);
        let h = self.vi.half + (d / c) as u32;
        (h / 2, (d % c * hlw / c) as u32 + (h & 1) * hlw as u32 + 1)
    }
    fn vi_irq(&mut self) {
        let mut on = false;
        for i in 0..4 {
            let hi = self.vi.r[0x18 + 2 * i];
            on |= hi & 0x9000 == 0x9000;
        }
        self.irq(INT_VI, on);
    }
    fn vi_half(&mut self, w: u64) {
        let field = self.vi_field_halves();
        let inter = self.vi_interlaced();
        let total = if inter { 2 * field } else { field };
        let h = (self.vi.half + self.vi.step) % total;
        self.vi.half = h;
        self.vi.at = w;
        if h == 0 || h == field {
            self.vi.fields += 1;
            self.field = true;
            self.si_poll();
        }
        let hlw = self.vi.r[3] & 0x1FF;
        // Prochaine demi-ligne utile : interruption ou fin de champ, huit au plus.
        let mut step = total - h;
        if inter && h < field {
            step = field - h;
        }
        let mut hit = false;
        for i in 0..4 {
            let (hi, lo) = (self.vi.r[0x18 + 2 * i], self.vi.r[0x19 + 2 * i]);
            let at = ((hi & 0x3FF) as u32).wrapping_sub(1).wrapping_mul(2).wrapping_add((lo & 0x3FF > hlw) as u32);
            if hi & 0x1000 == 0 || at >= total {
                continue;
            }
            if at == h {
                self.vi.r[0x18 + 2 * i] |= 0x8000;
                hit = true;
            } else if at > h {
                step = step.min(at - h);
            }
        }
        if hit {
            self.vi_irq();
        }
        self.vi.step = step.min(8);
        let t = w + self.vi.step as u64 * self.vi_half_cycles();
        self.at(Ev::Vi, t);
    }

    // --- AI ---

    fn ai_rate(&self) -> u64 {
        if self.ai[0] & 2 != 0 {
            48000
        } else {
            32000
        }
    }
    fn ai_count(&self) -> u32 {
        if self.ai[0] & 1 == 0 {
            return self.ai[2];
        }
        self.ai[2].wrapping_add(((self.now() - self.ai_at) * self.ai_rate() / CLOCK) as u32)
    }
    fn ai_write(&mut self, o: u32, v: u32) {
        match o {
            0 => {
                let n = self.ai_count();
                self.ai[2] = n;
                self.ai_at = self.now();
                let int = self.ai[0] & 8 & !(v & 8);
                if v & 0x20 != 0 {
                    self.ai[2] = 0;
                }
                self.ai[0] = v & !0x28 | int;
                self.stream.playing = v & 1 != 0;
                self.ai_sched();
            }
            4 => self.ai[1] = v & 0xFFFF,
            8 => {
                self.ai[2] = v;
                self.ai_at = self.now();
                self.ai_sched();
            }
            0xC => {
                self.ai[3] = v;
                self.ai_sched();
            }
            _ => {}
        }
        let on = self.ai[0] & 12 == 12;
        self.irq(INT_AI, on);
    }
    fn ai_sched(&mut self) {
        if self.ai[0] & 1 == 0 {
            return self.cancel(Ev::AiCount);
        }
        let n = self.ai[3].wrapping_sub(self.ai_count()) as u64;
        let n = if n == 0 { 1 << 32 } else { n };
        let t = self.now() + n * CLOCK / self.ai_rate() + 1;
        self.at(Ev::AiCount, t);
    }
    fn ai_irq(&mut self) {
        if self.ai[0] & 0x10 == 0 {
            self.ai[0] |= 8;
        }
        let on = self.ai[0] & 12 == 12;
        self.irq(INT_AI, on);
        self.ai_sched();
    }

    // --- DI ---

    fn di_write(&mut self, i: usize, v: u32) {
        match i {
            0 => {
                // Accusés : bits 2 (DEINT), 4 (TCINT), 6 (BRKINT).
                let s = self.di[0];
                self.di[0] = s & !(v & 0x54) & !0x2A | v & 0x2A;
                self.di_irq();
            }
            1 => self.di[1] = self.di[1] & !(v & 4) & !2 | v & 2,
            7 => {
                self.di[7] = v & 7;
                if v & 1 != 0 {
                    self.di_command();
                }
            }
            9 => {}
            2..=8 => self.di[i] = v,
            _ => {}
        }
    }
    fn di_irq(&mut self) {
        let s = self.di[0];
        self.irq(INT_DI, s & s >> 1 & 0x2A != 0);
    }
    fn di_command(&mut self) {
        let (c, off, len) = (self.di[2], (self.di[3] as u64) << 2, self.di[6] & 0x03FF_FFE0);
        let mar = self.di[5] & 0x03FF_FFE0;
        self.di_done = 0x10;
        let mut t = 100_000u64;
        if self.trace || self.trace_di {
            eprintln!("[{}] DI {c:08x} {off:x} {len:x} -> {mar:x}", self.vi.fields);
        }
        match c >> 24 {
            0x12 => {
                let a = mar as usize;
                if a + 32 <= RAM_SIZE as usize {
                    self.ram[a..a + 32].fill(0);
                    put32(&mut self.ram, a + 4, 0x2002_0402);
                    put32(&mut self.ram, a + 8, 0x6100_0000);
                }
            }
            0xA8 => {
                let off = if c & 0x40 != 0 { 0 } else { off };
                let a = mar as usize;
                let n = (len as usize).min(RAM_SIZE as usize - a.min(RAM_SIZE as usize));
                // Les données arrivent à la fin de la commande : d'ici là, d'autres fils les décompressent.
                match &mut self.disc {
                    Some(d) => d.prefetch(off, n as u64),
                    None => self.di_done = 4,
                }
                self.di_read = Some((a, off, n));
                // Environ 0,3 ms de recherche, 12 Mo/s (lecteur plus rapide que l'original).
                t = 150_000 + n as u64 * 40;
            }
            0xE1 => match c >> 16 & 0xFF {
                0 => {
                    if off == 0 && len == 0 && self.di[4] == 0 {
                        self.stream.stop_at_end();
                    } else {
                        self.stream.queue(off, self.di[4]);
                    }
                }
                _ => self.stream.cancel(),
            },
            0xE2 => {
                self.di[8] = match c >> 16 & 0xFF {
                    0 => self.stream.on as u32,
                    1 => (self.stream.pos >> 2) as u32,
                    2 => (self.stream.start >> 2) as u32,
                    _ => self.stream.len,
                };
            }
            0xE0 => self.di[8] = 0,
            0xE4 | 0xE3 | 0xAB => {}
            _ => {}
        }
        self.after(Ev::Di, t);
    }
    fn di_complete(&mut self) {
        if let (Some((a, off, n)), Some(d)) = (self.di_read.take(), &mut self.disc) {
            if d.read(off, &mut self.ram[a..a + n]).is_err() {
                self.di_done = 4;
            }
        }
        self.di[7] &= !1;
        if self.di_done == 0x10 {
            self.di[5] = self.di[5].wrapping_add(self.di[6]);
            self.di[6] = 0;
        }
        self.di[0] |= self.di_done;
        self.di_irq();
    }

    // --- PE et CP ---

    fn pe_irq(&mut self) {
        let c = self.pe[5];
        self.irq(INT_TOKEN, c & 5 == 5);
        self.irq(INT_FINISH, c & 10 == 10);
    }

    fn cp32(&self, o: usize) -> u32 {
        (self.cp[o / 2] as u32 | (self.cp[o / 2 + 1] as u32) << 16) & 0x03FF_FFFF
    }
    fn set_cp32(&mut self, o: usize, v: u32) {
        self.cp[o / 2] = v as u16;
        self.cp[o / 2 + 1] = (v >> 16) as u16;
    }
    fn cp_read(&mut self, o: usize) -> u16 {
        match o {
            0 => {
                // Toujours en avance : lecture et commandes au repos ; point d'arrêt atteint.
                let idle = if self.cp_distance() == 0 || self.cp[1] & 1 == 0 || self.cp_break() { 0xC } else { 0 };
                idle | if self.cp_break() { 0x10 } else { 0 }
            }
            _ => self.cp.get(o / 2).copied().unwrap_or(0),
        }
    }
    fn cp_distance(&self) -> u32 {
        self.cp32(0x30)
    }
    fn cp_break(&self) -> bool {
        self.cp[1] & 2 != 0 && self.cp32(0x38) == self.cp32(0x3C)
    }
    fn cp_write(&mut self, o: usize, v: u16) {
        match o {
            0 => {}
            4 => {}
            _ => {
                let mask = if o >= 0x20 && o & 2 == 0 { 0xFFE0 } else { 0xFFFF };
                if let Some(r) = self.cp.get_mut(o / 2) {
                    *r = v & mask;
                }
            }
        }
        self.cp_run();
    }
    fn cp_irq(&mut self) {
        let on = self.cp[1] & 0x20 != 0 && self.cp_break();
        self.irq(INT_CP, on);
    }

    /// 32 octets de la file d'écriture du processeur.
    pub fn gather(&mut self, b: &[u8]) {
        let w = self.fifo[2] as usize & 0x03FF_FFFF;
        if w + b.len() <= RAM_SIZE as usize {
            self.ram[w..w + b.len()].copy_from_slice(b);
        }
        self.fifo[2] = if w as u32 == self.fifo[1] { self.fifo[0] } else { w as u32 + b.len() as u32 };
        if self.cp[1] & 0x10 != 0 {
            // File liée : le CP suit l'écriture.
            let p = self.fifo[2];
            self.set_cp32(0x34, p);
            let d = self.cp_distance() + b.len() as u32;
            self.set_cp32(0x30, d);
            self.cp_run();
        }
    }

    fn cp_run(&mut self) {
        if self.cp[1] & 1 != 0 {
            while self.cp_distance() >= 32 && !self.cp_break() {
                let r = self.cp32(0x38);
                let a = r as usize;
                if a + 32 <= RAM_SIZE as usize {
                    let mut b = [0u8; 32];
                    b.copy_from_slice(&self.ram[a..a + 32]);
                    self.gx.feed(&b);
                    self.gx_run();
                }
                let end = self.cp32(0x24);
                let n = if r >= end { self.cp32(0x20) } else { r + 32 };
                self.set_cp32(0x38, n);
                let d = self.cp_distance() - 32;
                self.set_cp32(0x30, d);
            }
        }
        self.cp_irq();
    }

    /// Commandes arrivées dans l'analyseur.
    fn gx_run(&mut self) {
        let f = self.gx.run(&mut self.ram);
        if f.finish {
            self.after(Ev::Finish, 2000);
        }
        if let Some(t) = f.token {
            self.token = t;
            self.pe[7] = t;
        }
        if f.token_int {
            self.after(Ev::Token, 2000);
        }
    }

    fn efb_peek(&mut self, pa: u32) -> u32 {
        let (x, y) = (pa >> 2 & 0x3FF, pa >> 12 & 0x3FF);
        self.gx.peek(x, y, pa >> 22 & 1 != 0, &mut self.ram)
    }
    fn efb_poke(&mut self, pa: u32, v: u32) {
        let (x, y) = (pa >> 2 & 0x3FF, pa >> 12 & 0x3FF);
        self.gx.poke(x, y, pa >> 22 & 1 != 0, v);
    }
}

/// # Safety
/// `ctx` est le `Hw` de la machine.
pub unsafe fn bus_read(ctx: *mut std::ffi::c_void, pa: u32, n: u32) -> u64 {
    let h = unsafe { &mut *(ctx as *mut Hw) };
    let v = h.read(pa, n);
    // Durée d'une lecture hors cache.
    unsafe { (*h.cpu).left -= 50 };
    if h.trace && pa >> 16 == 0x0C00 && !matches!(pa >> 8 & 0xFF, 0x20 | 0x00) {
        eprintln!("[{:08x}] lit {pa:08x} = {v:x}", unsafe { (*h.cpu).s.pc });
    }
    v
}
/// # Safety
/// `ctx` est le `Hw` de la machine.
pub unsafe fn bus_write(ctx: *mut std::ffi::c_void, pa: u32, n: u32, v: u64) {
    let h = unsafe { &mut *(ctx as *mut Hw) };
    if h.trace && pa >> 16 == 0x0C00 {
        eprintln!("[{:08x}] écrit {pa:08x} = {v:x}", unsafe { (*h.cpu).s.pc });
    }
    h.write(pa, n, v);
}
/// # Safety
/// `ctx` est le `Hw` de la machine, `p` couvre `n` octets.
pub unsafe fn bus_gather(ctx: *mut std::ffi::c_void, _pa: u32, p: *const u8, n: u32) {
    let h = unsafe { &mut *(ctx as *mut Hw) };
    let b = unsafe { std::slice::from_raw_parts(p, n as usize) };
    h.gather(b);
}
