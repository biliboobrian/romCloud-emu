//! SCU : interruptions, DMA à trois niveaux, horloges et accès au DSP.
use super::scu_dsp::{Core as DspCore, Dsp};
use super::Sys;

pub const VBI: u32 = 0;
pub const VBO: u32 = 1;
pub const HBI: u32 = 2;
pub const T0: u32 = 3;
pub const T1: u32 = 4;
pub const DSP_END: u32 = 5;
pub const SOUND: u32 = 6;
pub const SMPC: u32 = 7;
pub const DRAW_END: u32 = 13;
pub const CD: u32 = 16;

const LEVELS: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 8, 6, 6, 5, 3, 2, 0, 0];

#[derive(Clone, Copy, Default, Debug)]
pub struct Level {
    pub src: u32,
    pub dst: u32,
    pub count: u32,
    pub add: u32,
    pub enable: bool,
    pub mode: u32,
    /// Fin du transfert en cours.
    pub end: Option<i64>,
}

pub struct Scu {
    pub dma: [Level; 3],
    pub t0c: u32,
    pub t1s: u32,
    pub t1md: u32,
    pub ims: u32,
    pub ist: u32,
    pub regs: [u32; 64],
    pub dsp: DspCore,
    pub t0: u32,
    /// Échéance de l'horloge 1.
    pub t1_at: Option<i64>,
    pub t0_hit: bool,
    pub dmas: u64,
}

impl Scu {
    pub fn new() -> Scu {
        Scu { dma: [Level { mode: 7, ..Default::default() }; 3], t0c: 0, t1s: 0, t1md: 0, ims: 0xBFFF, ist: 0, regs: [0; 64], dsp: DspCore::new(), t0: 0, t1_at: None, t0_hit: false, dmas: 0 }
    }
    /// Interruption permise la plus forte : (niveau, bit).
    fn best(&self) -> Option<(u32, u32)> {
        let ext = if self.ims & 0x8000 != 0 { 0 } else { 0xFFFF_0000 };
        let p = self.ist & (!self.ims & 0x3FFF | ext);
        if p == 0 {
            return None;
        }
        let mut best = None;
        let mut top = 0;
        for b in 0..32 {
            if p & 1 << b != 0 {
                let l = match b {
                    0..=15 => LEVELS[b as usize] as u32,
                    16..=19 => 7,
                    20..=23 => 4,
                    _ => 1,
                };
                if l > top {
                    top = l;
                    best = Some((l, b));
                }
            }
        }
        best
    }
    pub fn read(&mut self, a: u32) -> u32 {
        match a & 0xFC {
            o @ 0..=0x5C => {
                let l = &self.dma[(o >> 5) as usize];
                match o & 0x1C {
                    0 => l.src,
                    4 => l.dst,
                    8 => l.count,
                    _ => 0,
                }
            }
            0x7C => {
                let mut v = 0;
                for (i, l) in self.dma.iter().enumerate() {
                    if l.end.is_some() {
                        v |= 0x10 << (4 * i);
                    }
                }
                v
            }
            0x80 => {
                let d = &mut self.dsp.d;
                let v = d.pc & 0xFF | d.ex << 16 | d.e << 18 | d.v << 19 | d.c << 20 | d.z << 21 | d.s << 22 | ((d.t0 > 0) as u32) << 23;
                d.v = 0;
                d.e = 0;
                v
            }
            0x8C => {
                let d = &mut self.dsp.d;
                let v = d.ram[d.data_addr as usize & 255];
                d.data_addr = d.data_addr + 1 & 255;
                v
            }
            0xA4 => self.ist,
            0xC8 => 4,
            o => self.regs[(o >> 2) as usize],
        }
    }
}

impl Sys {
    pub fn scu_write(&mut self, cpu: usize, a: u32, v: u32) {
        let _ = cpu;
        let s = &mut self.scu;
        match a & 0xFC {
            o @ 0..=0x5C => {
                let i = (o >> 5) as usize;
                let l = &mut s.dma[i];
                match o & 0x1C {
                    0 => l.src = v & 0x07FF_FFFF,
                    4 => l.dst = v & 0x07FF_FFFF,
                    8 => l.count = v & if i == 0 { 0xF_FFFF } else { 0xFFF },
                    0xC => l.add = v & 0x107,
                    0x10 => {
                        l.enable = v & 0x100 != 0;
                        if v & 1 != 0 && l.enable && l.mode & 7 == 7 {
                            self.scu_dma(i);
                        }
                    }
                    0x14 => l.mode = v,
                    _ => {}
                }
            }
            0x80 => {
                let d = &mut s.dsp.d;
                if v & 0x400_0000 != 0 {
                    d.pause = false;
                } else if v & 0x200_0000 != 0 {
                    d.pause = true;
                } else {
                    if v & 0x8000 != 0 {
                        d.pc = v & 0xFF;
                    }
                    d.ex = v >> 16 & 1;
                }
            }
            0x84 => {
                let d = &mut s.dsp.d;
                let p = d.pc as usize & 255;
                d.prog[p] = v;
                d.pc = d.pc + 1 & 255;
                d.changed = true;
            }
            0x88 => s.dsp.d.data_addr = v & 255,
            0x8C => {
                let d = &mut s.dsp.d;
                d.ram[d.data_addr as usize & 255] = v;
                d.data_addr = d.data_addr + 1 & 255;
            }
            0x90 => s.t0c = v & 0x3FF,
            0x94 => s.t1s = v & 0x1FF,
            0x98 => s.t1md = v & 0x101,
            0xA0 => {
                s.ims = v & 0xBFFF;
                self.scu_update();
            }
            0xA4 => {
                s.ist &= v;
                self.scu_update();
            }
            o => s.regs[(o >> 2) as usize] = v,
        }
    }
    pub fn scu_raise(&mut self, bit: u32) {
        self.scu.ist |= 1 << bit;
        self.scu_update();
        // Déclenchement des DMA.
        let factor = match bit {
            VBI => 0,
            VBO => 1,
            HBI => 2,
            T0 => 3,
            T1 => 4,
            SOUND => 5,
            DRAW_END => 6,
            _ => return,
        };
        for i in 0..3 {
            if self.scu.dma[i].enable && self.scu.dma[i].mode & 7 == factor {
                self.scu_dma(i);
            }
        }
    }
    pub fn scu_update(&mut self) {
        let l = self.scu.best().map_or(0, |b| b.0);
        let m = &mut self.cpus[0];
        if m.onchip.irl != l {
            m.onchip.irl = l;
            m.recalc();
        }
    }
    /// Le maître prend l'interruption : son vecteur (0 : plus aucune).
    pub fn irl_taken(&mut self) -> u32 {
        let Some((_, b)) = self.scu.best() else {
            self.cpus[0].onchip.irl = 0;
            return 0;
        };
        self.scu.ist &= !(1 << b);
        let l = self.scu.best().map_or(0, |b| b.0);
        self.cpus[0].onchip.irl = l;
        match b {
            0..=15 => 0x40 + b,
            _ => 0x50 + b - 16,
        }
    }

    /// Transfert fait d'un coup ; fin signalée après sa durée.
    fn scu_dma(&mut self, i: usize) {
        self.scu.dmas += 1;
        let l = self.scu.dma[i];
        let ra = if l.add & 0x100 != 0 { 4 } else { 0 };
        let wa = [0, 2, 4, 8, 16, 32, 64, 128][(l.add & 7) as usize];
        let max = if i == 0 { 0x10_0000 } else { 0x1000 };
        let mut total = 0u32;
        if l.mode >> 24 & 1 != 0 {
            let mut t = l.dst;
            for _ in 0..4096 {
                let n = self.read(2, t, 4);
                let d = self.read(2, t.wrapping_add(4), 4);
                let s = self.read(2, t.wrapping_add(8), 4);
                t = t.wrapping_add(12);
                let n = n & if i == 0 { 0xF_FFFF } else { 0xFFF };
                let n = if n == 0 { max } else { n };
                self.scu_copy(s & 0x07FF_FFFF, d & 0x07FF_FFFF, n, ra, wa);
                total += n;
                if s >> 31 != 0 {
                    break;
                }
            }
            if l.mode & 0x100 != 0 {
                self.scu.dma[i].dst = t;
            }
        } else {
            let n = if l.count == 0 { max } else { l.count };
            let (s, d) = self.scu_copy(l.src, l.dst, n, ra, wa);
            total = n;
            if l.mode & 0x1_0000 != 0 {
                self.scu.dma[i].src = s;
            }
            if l.mode & 0x100 != 0 {
                self.scu.dma[i].dst = d;
            }
        }
        let now = self.clock();
        self.scu.dma[i].end = Some(now + 20 + total as i64 * 3 / 4);
    }
    fn scu_copy(&mut self, src: u32, dst: u32, n: u32, ra: u32, wa: u32) -> (u32, u32) {
        let (mut s, mut d) = (src, dst);
        let b_bus = (0x05A0_0000..0x05FE_0000).contains(&d);
        if b_bus {
            // Mots de 16 bits, l'adresse d'écriture avance à chacun.
            let mut left = n;
            let mut hold = [0u8; 4];
            let mut k = 4u32;
            let mut next = |sys: &mut Sys, s: &mut u32| -> u8 {
                if ra == 0 {
                    if k == 4 {
                        hold = sys.read(2, *s & !3, 4).to_be_bytes();
                        k = 0;
                    }
                    k += 1;
                    hold[k as usize - 1]
                } else {
                    if k == 4 {
                        hold = sys.read(2, *s & !3, 4).to_be_bytes();
                        k = *s & 3;
                    }
                    let v = hold[k as usize];
                    k += 1;
                    *s += 1;
                    v
                }
            };
            if d & 1 != 0 && left > 0 {
                let v = next(self, &mut s);
                self.write(2, d, v as u32, 1);
                d = (d & !1) + wa;
                left -= 1;
            }
            while left >= 2 {
                let v = (next(self, &mut s) as u32) << 8 | next(self, &mut s) as u32;
                self.write(2, d, v, 2);
                d = d.wrapping_add(wa);
                left -= 2;
            }
            if left > 0 {
                let v = next(self, &mut s);
                self.write(2, d, v as u32, 1);
                d += 1;
            }
        } else if s & 3 == 0 && d & 3 == 0 {
            let wa = if wa == 2 { 4 } else { wa };
            let mut left = n;
            while left >= 4 {
                let v = self.read(2, s, 4);
                self.write(2, d, v, 4);
                s = s.wrapping_add(ra);
                d = d.wrapping_add(wa);
                left -= 4;
            }
            if left > 0 {
                let v = self.read(2, s, 4).to_be_bytes();
                for (k, b) in v.iter().enumerate().take(left as usize) {
                    self.write(2, d + k as u32, *b as u32, 1);
                }
                s += left;
                d += left;
            }
        } else {
            for k in 0..n {
                let from = if ra == 0 { (s & !3) + (s + k & 3) } else { s + k };
                let v = self.read(2, from, 1);
                let to = if wa == 0 { (d & !3) + (d + k & 3) } else { d + k };
                self.write(2, to, v, 1);
            }
            s += if ra == 0 { 0 } else { n };
            d += if wa == 0 { 0 } else { n };
        }
        (s, d)
    }
    /// Échéances de la SCU.
    pub fn scu_tick(&mut self, now: i64) {
        for i in 0..3 {
            if self.scu.dma[i].end.is_some_and(|e| now >= e) {
                self.scu.dma[i].end = None;
                self.scu_raise(11 - i as u32);
            }
        }
        if self.scu.t1_at.is_some_and(|t| now >= t) {
            self.scu.t1_at = None;
            if self.scu.t1md & 1 != 0 && (self.scu.t1md & 0x100 == 0 || self.scu.t0_hit) {
                self.scu_raise(T1);
            }
        }
        if self.scu.dsp.d.int != 0 {
            self.scu.dsp.d.int = 0;
            self.scu_raise(DSP_END);
        }
    }
    /// Début du retour de ligne.
    pub fn scu_hblank(&mut self, now: i64) {
        self.scu_raise(HBI);
        self.scu.t0_hit = self.scu.t0 == self.scu.t0c;
        if self.scu.t1md & 1 != 0 && self.scu.t0_hit {
            self.scu_raise(T0);
        }
        self.scu.t0 += 1;
        self.scu.t1_at = Some(now + self.scu.t1s as i64 * 4);
    }
}

/// DMA du DSP : entre le bus et sa RAM (ou son programme).
pub extern "C" fn dsp_dma(d: *mut Dsp, op: u32, n: u32) {
    // SAFETY : le DSP appartient à la machine, dont il tient l'adresse.
    let (d, sys) = unsafe { (&mut *d, &mut *((*d).owner as *mut Sys)) };
    let n = if n == 0 { 256 } else { n };
    let hold = op >> 14 & 1 != 0;
    let bank = (op >> 8 & 7) as usize;
    let code = op >> 15 & 7;
    if op >> 12 & 1 == 0 {
        // Bus → DSP.
        let add = if code & 1 != 0 { 4 } else { 0 };
        let mut a = d.ra << 2 & 0x07FF_FFFF;
        for i in 0..n {
            let v = sys.read(2, a, 4);
            a = a.wrapping_add(add);
            if bank >= 4 {
                d.prog[i as usize & 255] = v;
                d.changed = true;
            } else {
                d.ram[bank * 64 + d.ct[bank] as usize] = v;
                d.ct[bank] = d.ct[bank] + 1 & 63;
            }
        }
        if !hold {
            d.ra = a >> 2;
        }
    } else {
        let add = [0, 2, 4, 8, 16, 32, 64, 128][code as usize];
        let mut a = d.wa << 2 & 0x07FF_FFFF;
        for _ in 0..n {
            let b = bank & 3;
            let v = d.ram[b * 64 + d.ct[b] as usize];
            d.ct[b] = d.ct[b] + 1 & 63;
            if (0x05A0_0000..0x05FE_0000).contains(&a) {
                sys.write(2, a, v >> 16, 2);
                a = a.wrapping_add(add);
                sys.write(2, a, v & 0xFFFF, 2);
                a = a.wrapping_add(add);
            } else {
                sys.write(2, a, v, 4);
                a = a.wrapping_add(add);
            }
        }
        if !hold {
            d.wa = a >> 2;
        }
    }
    d.t0 = n as i32 + 4;
}
