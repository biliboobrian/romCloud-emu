//! SCSP : 32 voies (échantillons ou FM), enveloppes, LFO, horloges, DMA, interruptions et DSP. Un échantillon
//! stéréo toutes les 256 périodes du 68000. La RAM du son est rangée gros-boutiste.
use super::scsp_dsp::Core as DspCore;
use crate::jit::Jit;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Eg {
    Attack,
    Decay1,
    Decay2,
    Release,
}

#[derive(Clone)]
struct Slot {
    r: [u16; 16],
    on: bool,
    key: bool,
    eg: Eg,
    level: i32,
    /// Position (18 bits de fraction), sens, boucle déjà atteinte.
    pos: u64,
    back: bool,
    looped: bool,
    lfo_phase: u8,
    lfo_count: i32,
    out: i32,
}

impl Slot {
    fn lfo_period(&self) -> i32 {
        let f = (self.r[9] >> 10 & 31) as i32;
        let b = 7 - (f >> 2);
        ((4 - (f & 3)) << b) + ((1 << b) - 1) * 4
    }
    fn rate(&self, r: u16) -> i32 {
        if r == 0 {
            return 0;
        }
        let krs = (self.r[5] >> 10 & 15) as i32;
        let mut v = r as i32 * 2;
        if krs != 15 {
            let oct = ((self.r[8] as i32) << 17 >> 28) as i32;
            v += (krs + oct).clamp(0, 15) * 2 + (self.r[8] >> 9 & 1) as i32;
        }
        v.clamp(0, 63)
    }
}

/// Progression d'une enveloppe de vitesse `rate` à l'échantillon `n`.
fn eg_step(rate: i32, n: u32) -> i32 {
    if rate < 2 {
        return 0;
    }
    const PATTERN: [[i32; 8]; 4] = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 1, 1, 1, 2], [1, 2, 1, 2, 1, 2, 1, 2], [1, 2, 2, 2, 1, 2, 2, 2]];
    let sh = 13 - (rate >> 2);
    let p = &PATTERN[(rate & 3) as usize];
    if sh > 0 {
        if n & ((1 << sh) - 1) != 0 {
            return 0;
        }
        p[(n >> sh & 7) as usize]
    } else {
        p[(n & 7) as usize] << -sh
    }
}

pub struct Scsp {
    pub ram: Box<[u8]>,
    slots: Vec<Slot>,
    pub regs: [u16; 0x18],
    stack: [i32; 64],
    pub dsp: DspCore,
    /// Atténuation : 2^(-n/64), 16 bits de fraction.
    att: Vec<i32>,
    samples: u32,
    timer: [u32; 3],
    noise: u32,
    /// Niveau d'interruption présenté au 68000, demande vers la SCU.
    pub level: u8,
    pub main_irq: bool,
    pub out: Vec<i16>,
    /// Échantillon du CD pour l'échantillon en cours.
    pub cd: [i16; 2],
    /// La RAM du son a été écrite par la DMA : `from..to`.
    pub dma_wrote: Option<(u32, u32)>,
}

const TIMA: usize = 0x0C;
const SCIEB: usize = 0x0F;
const SCIPD: usize = 0x10;
const SCILV: usize = 0x12;
const MCIEB: usize = 0x15;
const MCIPD: usize = 0x16;

impl Scsp {
    pub fn new() -> Scsp {
        let mut s = Scsp {
            ram: vec![0; 0x8_0010].into_boxed_slice(),
            slots: vec![Slot { r: [0; 16], on: false, key: false, eg: Eg::Release, level: 0x3FF, pos: 0, back: false, looped: false, lfo_phase: 0, lfo_count: 0, out: 0 }; 32],
            regs: [0; 0x18],
            stack: [0; 64],
            dsp: DspCore::new(),
            att: (0..0x800).map(|n| if n >= 0x400 { 0 } else { (65536.0 * 2f64.powf(-(n as f64) / 64.0)).round() as i32 }).collect(),
            samples: 0,
            timer: [0; 3],
            noise: 0x1_2345,
            level: 0,
            main_irq: false,
            out: Vec::new(),
            cd: [0; 2],
            dma_wrote: None,
        };
        s.dsp.d.ram = s.ram.as_mut_ptr() as usize;
        s
    }
    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.r = [0; 16];
            s.on = false;
            s.key = false;
            s.level = 0x3FF;
        }
        self.regs = [0; 0x18];
        self.level = 0;
        self.main_irq = false;
    }

    // --- Registres ---

    pub fn read16(&mut self, a: u32) -> u16 {
        let a = a & 0xFFE;
        match a {
            0..=0x3FF => {
                let s = &self.slots[(a >> 5) as usize];
                let r = (a >> 1 & 15) as usize;
                if r == 0 {
                    s.r[0] & 0xEFFF
                } else {
                    s.r[r]
                }
            }
            0x400..=0x42F => self.read_common((a - 0x400 >> 1) as usize),
            0x600..=0x67F => self.stack[(a >> 1 & 63) as usize] as u16,
            0x700..=0x77F => (self.dsp.d.coef[(a >> 1 & 63) as usize] << 3) as u16,
            0x780..=0x7BF => self.dsp.d.madrs[(a >> 1 & 31) as usize] as u16,
            0x800..=0xBFF => (self.dsp.d.mpro[(a >> 3 & 127) as usize] >> (48 - 16 * (a >> 1 & 3))) as u16,
            0xC00..=0xDFF => part24(self.dsp.d.temp[(a >> 2 & 127) as usize], a),
            0xE00..=0xE7F => part24(self.dsp.d.mems[(a >> 2 & 31) as usize], a),
            0xE80..=0xEBF => {
                let v = self.dsp.d.mixs[(a >> 2 & 15) as usize];
                if a & 2 == 0 {
                    (v & 15) as u16
                } else {
                    (v >> 4) as u16
                }
            }
            0xEC0..=0xEDF => self.dsp.d.efreg[(a >> 1 & 15) as usize].clamp(-32768, 32767) as u16,
            0xEE0..=0xEE3 => self.dsp.d.exts[(a >> 1 & 1) as usize] as u16,
            _ => 0,
        }
    }
    fn read_common(&mut self, r: usize) -> u16 {
        match r {
            0 => self.regs[0] & 0xFF0F | 0x10,
            // MIDI : tampons vides.
            2 => 0x0900,
            4 => {
                let s = &self.slots[(self.regs[4] >> 11) as usize];
                let ca = (s.pos >> 18 >> 12) as u16 & 15;
                let eg = if s.on { (s.level >> 5) as u16 & 31 } else { 31 };
                let sg = match s.eg {
                    Eg::Attack => 0,
                    Eg::Decay1 => 1,
                    Eg::Decay2 => 2,
                    Eg::Release => 3,
                };
                self.regs[4] & 0xF800 | ca << 7 | sg << 5 | eg
            }
            _ => self.regs[r],
        }
    }
    pub fn write8(&mut self, a: u32, v: u8) {
        let word = a & 0xFFE;
        // Registres déclenchés à l'écriture : l'autre octet ne compte pas comme écrit.
        let old = match word {
            0x420 | 0x422 | 0x42C | 0x42E => 0,
            0x416 => self.regs[0x0B] & 0xEFFF,
            0..=0x3FF => self.slots[(word >> 5) as usize].r[(word >> 1 & 15) as usize],
            0x400..=0x42F => self.regs[(word - 0x400 >> 1) as usize],
            _ => self.read16(word),
        };
        let n = if a & 1 == 0 { old & 0xFF | (v as u16) << 8 } else { old & 0xFF00 | v as u16 };
        self.write16(word, n);
    }
    pub fn write16(&mut self, a: u32, v: u16) {
        let a = a & 0xFFE;
        match a {
            0..=0x3FF => {
                let i = (a >> 5) as usize;
                let r = (a >> 1 & 15) as usize;
                self.slots[i].r[r] = v;
                if r == 0 {
                    self.slots[i].r[0] &= 0xEFFF;
                    if v & 0x1000 != 0 {
                        self.key_all();
                    }
                }
                if r == 9 && v & 0x8000 != 0 {
                    self.slots[i].lfo_phase = 0;
                    self.slots[i].lfo_count = 0;
                }
            }
            0x400..=0x42F => self.write_common((a - 0x400 >> 1) as usize, v),
            0x600..=0x67F => self.stack[(a >> 1 & 63) as usize] = v as i16 as i32,
            0x700..=0x77F => self.dsp.d.coef[(a >> 1 & 63) as usize] = v as i16 as i32 >> 3,
            0x780..=0x7BF => self.dsp.d.madrs[(a >> 1 & 31) as usize] = v as u32,
            0x800..=0xBFF => {
                let m = &mut self.dsp.d.mpro[(a >> 3 & 127) as usize];
                let sh = 48 - 16 * (a >> 1 & 3);
                let n = *m & !(0xFFFF << sh) | (v as u64) << sh;
                if n != *m {
                    *m = n;
                    self.dsp.d.changed = true;
                }
            }
            0xC00..=0xDFF => set24(&mut self.dsp.d.temp[(a >> 2 & 127) as usize], a, v),
            0xE00..=0xE7F => set24(&mut self.dsp.d.mems[(a >> 2 & 31) as usize], a, v),
            _ => {}
        }
    }
    fn write_common(&mut self, r: usize, v: u16) {
        match r {
            0x00 => self.regs[0] = v & 0x030F,
            0x01 => {
                self.regs[1] = v;
                self.dsp.d.ring_mask = (0x2000 << (v >> 7 & 3)) - 1;
                self.dsp.d.ring_base = (v as u32 & 0x7F) << 12;
            }
            0x04 => self.regs[4] = v & 0xF800,
            0x0B => {
                self.regs[r] = v;
                if v & 0x1000 != 0 {
                    self.dma();
                }
            }
            0x0C..=0x0E => {
                self.regs[r] = v;
                self.timer[r - TIMA] = (v as u32 & 0xFF) << 8;
            }
            SCIPD => {
                self.regs[r] |= v & 0x20;
                self.update();
            }
            0x11 => {
                self.regs[SCIPD] &= !v;
                self.update();
            }
            MCIPD => {
                self.regs[r] |= v & 0x20;
                self.update();
            }
            0x17 => {
                self.regs[MCIPD] &= !v;
                self.update();
            }
            _ => {
                self.regs[r] = v;
                if r >= SCIEB {
                    self.update();
                }
            }
        }
    }
    fn raise(&mut self, bit: u32) {
        self.regs[SCIPD] |= 1 << bit;
        self.regs[MCIPD] |= 1 << bit;
        self.update();
    }
    fn update(&mut self) {
        let p = self.regs[SCIPD] & self.regs[SCIEB] & 0x7FF;
        let mut best = 0;
        for i in 0..11 {
            if p & 1 << i != 0 {
                let b = i.min(7);
                let l = (0..3).fold(0, |l, k| l | (self.regs[SCILV + k] >> b & 1) << k);
                best = best.max(l);
            }
        }
        self.level = best as u8;
        self.main_irq = self.regs[MCIPD] & self.regs[MCIEB] & 0x7FF != 0;
    }
    fn dma(&mut self) {
        let mem = (self.regs[0x0A] as u32 & 0xF000) << 4 | self.regs[0x09] as u32 & 0xFFFE;
        let reg = self.regs[0x0A] as u32 & 0xFFE;
        let len = self.regs[0x0B] as u32 & 0xFFE;
        let gate = self.regs[0x0B] & 0x4000 != 0;
        let to_mem = self.regs[0x0B] & 0x2000 != 0;
        for i in (0..len).step_by(2) {
            let m = (mem + i & 0x7FFFE) as usize;
            if to_mem {
                let v = if gate { 0 } else { self.read16(reg + i) };
                self.ram[m..m + 2].copy_from_slice(&v.to_be_bytes());
            } else {
                let v = if gate { 0 } else { u16::from_be_bytes([self.ram[m], self.ram[m + 1]]) };
                if reg + i != 0x416 {
                    self.write16(reg + i, v);
                }
            }
        }
        if to_mem {
            self.dma_wrote = Some((mem & 0x7FFFF, (mem & 0x7FFFF) + len));
        }
        self.regs[0x0B] &= 0x0FFF;
        self.raise(4);
    }
    fn key_all(&mut self) {
        for s in &mut self.slots {
            let k = s.r[0] & 0x800 != 0;
            if k && !s.key {
                s.on = true;
                s.eg = Eg::Attack;
                s.level = 0x280;
                s.pos = 0;
                s.back = false;
                s.looped = false;
                if s.rate(s.r[4] & 31) >= 62 {
                    s.level = 0;
                }
            } else if !k && s.key {
                s.eg = Eg::Release;
            }
            s.key = k;
        }
    }

    // --- Un échantillon ---

    pub fn sample(&mut self, jit: &mut Jit) {
        self.samples = self.samples.wrapping_add(1);
        for i in 0..3 {
            let step = 256 >> (self.regs[TIMA + i] >> 8 & 7);
            self.timer[i] += step;
            if self.timer[i] > 0xFFFF {
                self.timer[i] &= 0xFFFF;
                self.raise(6 + i as u32);
            }
        }
        self.raise(10);
        let (mut left, mut right) = (0i32, 0i32);
        self.dsp.d.mixs = [0; 16];
        let bank = (self.samples & 1) << 5;
        for i in 0..32 {
            let v = self.slot(i, bank);
            let r = &self.slots[i].r;
            let out = r[11];
            if v != 0 {
                let imxl = r[10] & 7;
                if imxl != 0 {
                    self.dsp.d.mixs[(r[10] >> 3 & 15) as usize] += v << 4 >> (7 - imxl);
                }
                pan(v, out >> 13, out >> 8 & 31, &mut left, &mut right);
            }
        }
        for m in &mut self.dsp.d.mixs {
            *m = (*m).clamp(-0x8_0000, 0x7_FFFF);
        }
        self.dsp.d.exts = [self.cd[0] as i32, self.cd[1] as i32];
        self.dsp.run(jit);
        for i in 0..18 {
            let v = if i < 16 { self.dsp.d.efreg[i].clamp(-32768, 32767) } else { self.cd[i - 16] as i32 };
            if v != 0 {
                let out = self.slots[i].r[11];
                pan(v, out >> 5 & 7, out & 31, &mut left, &mut right);
            }
        }
        let vol = self.regs[0] & 15;
        let m = |v: i32| if vol == 0 { 0 } else { attenuate3(v, 15 - vol as u32).clamp(-32768, 32767) as i16 };
        let (l, r) = (m(left), m(right));
        self.out.push(l);
        self.out.push(r);
    }

    fn slot(&mut self, i: usize, bank: u32) -> i32 {
        self.noise = self.noise >> 1 ^ if self.noise & 1 != 0 { 0x1_2000 } else { 0 };
        let noise = self.noise as i32;
        if !self.slots[i].on {
            if self.slots[i].r[6] & 0x200 == 0 {
                self.stack[i | bank as usize] = 0;
            }
            return 0;
        }
        let s = &mut self.slots[i];
        // LFO.
        s.lfo_count -= 1;
        if s.lfo_count <= 0 {
            s.lfo_count = s.lfo_period();
            s.lfo_phase = s.lfo_phase.wrapping_add(1);
        }
        let ph = s.lfo_phase as i32;
        let (plfos, alfos) = (s.r[9] >> 5 & 7, s.r[9] & 7);
        let pl = match s.r[9] >> 8 & 3 {
            0 => ph as u8 as i8 as i32,
            1 => {
                if ph < 128 {
                    127
                } else {
                    -128
                }
            }
            2 => {
                let t = if ph & 0x40 != 0 { 127 - (ph & 127) } else { ph & 127 };
                if ph & 0x80 != 0 {
                    -(t * 2) - 1
                } else {
                    t * 2
                }
            }
            _ => noise as u8 as i8 as i32,
        };
        let al = match s.r[9] >> 3 & 3 {
            0 => ph,
            1 => {
                if ph < 128 {
                    0
                } else {
                    255
                }
            }
            2 => {
                if ph < 128 {
                    ph * 2
                } else {
                    255 - (ph & 127) * 2
                }
            }
            _ => noise & 255,
        };
        let al = if alfos == 0 { 0 } else { al >> (7 - alfos) };
        let oct = (s.r[8] as i32) << 17 >> 28;
        let mut inc = (0x400 | (s.r[8] & 0x3FF) as i64) << (oct + 8);
        if plfos != 0 {
            inc += inc * ((pl << plfos) as i64) >> 16;
        }
        let r = s.r;
        let pcm8 = r[0] & 0x10 != 0;
        let sa = (r[0] as u32 & 15) << 16 | r[1] as u32;
        let mut at = (s.pos >> 18) as i32;
        let frac = (s.pos >> 12 & 63) as i32;
        // Modulation par d'autres voies.
        let mdl = r[7] >> 12;
        if mdl >= 5 {
            let x = self.stack[(i as u32 + bank + (r[7] >> 6 & 63) as u32 & 63) as usize];
            let y = self.stack[(i as u32 + bank + (r[7] & 63) as u32 & 63) as usize];
            at += (x + y) / 2 * 2 >> (16 - mdl);
        }
        let ram = &self.ram;
        let get = |at: i32| -> i32 {
            if pcm8 {
                (ram[(sa.wrapping_add(at as u32) & 0x7FFFF) as usize] as i8 as i32) << 8
            } else {
                let a = (sa.wrapping_add((at as u32).wrapping_mul(2)) & 0x7FFFE) as usize;
                i16::from_be_bytes([ram[a], ram[a + 1]]) as i32
            }
        };
        let inv = |mut v: i32| {
            if r[0] & 0x200 != 0 {
                v ^= 0x7FFF;
            }
            if r[0] & 0x400 != 0 {
                v = (v ^ 0x8000) as i16 as i32;
            }
            v
        };
        let v = match r[0] >> 7 & 3 {
            0 => {
                let a = inv(get(at));
                let next = if s.back { at - 1 } else { at + 1 };
                let b = inv(get(next));
                a + ((b - a) * frac >> 6)
            }
            1 => inv(noise as i16 as i32),
            _ => inv(0),
        };
        // Enveloppe.
        let level = if s.eg == Eg::Attack && r[4] & 0x20 != 0 { 0 } else { s.level };
        let out = if r[6] & 0x100 != 0 {
            v
        } else {
            let n = level + ((r[6] & 0xFF) as i32) * 4 + al;
            (v as i64 * self.att[n.min(0x7FF) as usize] as i64 >> 16) as i32
        };
        let n = self.samples;
        match s.eg {
            Eg::Attack => {
                let rate = s.rate(r[4] & 31);
                if rate >= 62 {
                    s.level = 0;
                } else {
                    let st = eg_step(rate, n);
                    if st != 0 {
                        s.level += !s.level * st >> 4;
                    }
                }
                if s.level <= 0 {
                    s.level = 0;
                    if r[5] & 0x4000 == 0 {
                        s.eg = Eg::Decay1;
                    }
                }
            }
            Eg::Decay1 => {
                if s.level >> 5 >= (r[5] >> 5 & 31) as i32 {
                    s.eg = Eg::Decay2;
                } else {
                    s.level += eg_step(s.rate(r[4] >> 6 & 31), n);
                }
            }
            Eg::Decay2 => s.level += eg_step(s.rate(r[4] >> 11), n),
            Eg::Release => s.level += eg_step(s.rate(r[5] & 31), n),
        }
        if s.level >= 0x3C0 {
            s.level = 0x3FF;
            if s.eg == Eg::Release {
                s.on = false;
            }
        }
        // Position suivante.
        let one = 1u64 << 18;
        let (lsa, lea) = ((r[2] as u64) * one, (r[3] as u64) * one);
        let inc = inc.max(0) as u64;
        let mode = r[0] >> 5 & 3;
        if s.back {
            let low = s.pos < lsa + inc;
            if low && s.looped {
                match mode {
                    2 => s.pos = s.pos.wrapping_sub(inc).wrapping_add(lea.saturating_sub(lsa)),
                    _ => {
                        s.pos = (2 * lsa + inc).saturating_sub(s.pos);
                        s.back = false;
                    }
                }
                if s.pos > lea.max(lsa) {
                    s.pos = lea;
                }
            } else {
                s.pos = s.pos.saturating_sub(inc);
            }
        } else {
            s.pos += inc;
            match mode {
                0 => {
                    if s.pos >= lea {
                        s.on = false;
                        s.level = 0x3FF;
                    }
                }
                1 => {
                    if s.pos >= lsa && r[5] & 0x4000 != 0 && s.eg == Eg::Attack && s.level == 0 {
                        s.eg = Eg::Decay1;
                    }
                    if s.pos >= lea {
                        s.pos -= lea.saturating_sub(lsa).min(s.pos);
                        if s.pos >= lea {
                            s.pos = lsa;
                        }
                        s.looped = true;
                    }
                }
                2 => {
                    if s.pos >= lsa {
                        // Joué à l'envers depuis la fin.
                        s.pos = (lea + lsa).saturating_sub(s.pos);
                        s.back = true;
                        s.looped = true;
                    }
                }
                _ => {
                    if s.pos >= lea {
                        s.pos = (2 * lea).saturating_sub(s.pos);
                        s.back = true;
                        s.looped = true;
                    }
                }
            }
        }
        s.out = out;
        if r[6] & 0x200 == 0 {
            self.stack[i | bank as usize] = out;
        }
        out
    }
}

/// Atténuation par pas de 3 dB.
fn attenuate3(v: i32, n: u32) -> i32 {
    let v = if n & 1 != 0 { v * 181 >> 8 } else { v };
    v >> (n >> 1)
}

/// Ajoute une voie à la sortie : niveau (pas de 6 dB, 0 : muet) et position (pas de 3 dB).
fn pan(v: i32, level: u16, pan: u16, left: &mut i32, right: &mut i32) {
    if level & 7 == 0 {
        return;
    }
    let v = v >> (7 - (level & 7));
    let n = pan & 15;
    let w = if n == 15 { 0 } else { attenuate3(v, n as u32) };
    if pan & 0x10 == 0 {
        *left += w;
        *right += v;
    } else {
        *left += v;
        *right += w;
    }
}

fn part24(v: i32, a: u32) -> u16 {
    if a & 2 == 0 {
        (v & 0xFF) as u16
    } else {
        (v >> 8) as u16
    }
}
fn set24(p: &mut i32, a: u32, v: u16) {
    let x = if a & 2 == 0 { *p & !0xFF | (v & 0xFF) as i32 } else { *p & 0xFF | (v as i32) << 8 };
    *p = x << 8 >> 8;
}
