//! Son : seize canaux (PCM 8 et 16 bits, ADPCM, carré, bruit), mélangeur et deux captures. Un échantillon
//! stéréo tous les 1024 cycles de bus (32 728 Hz).
use super::mem::Mem;
use crate::arm::SLOW;

pub const RATE: u32 = 32_728;
const STEP: u64 = 1024;

#[derive(Clone, Copy, Default)]
struct Channel {
    on: bool,
    /// Position en échantillons depuis le début des données (négative : délai de départ).
    pos: i32,
    count: u32,
    sample: i32,
    // ADPCM.
    value: i32,
    index: i32,
    loop_value: i32,
    loop_index: i32,
    lfsr: u16,
}

#[derive(Clone, Copy, Default)]
struct Capture {
    on: bool,
    count: u32,
    pos: u32,
}

pub struct Spu {
    regs: [u8; 0x120],
    ch: [Channel; 16],
    cap: [Capture; 2],
    next: u64,
    pub out: Vec<i16>,
}

const INDEX: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];
const ADPCM: [i32; 89] = [
    0x0007, 0x0008, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x000E, 0x0010, 0x0011, 0x0013, 0x0015, 0x0017, 0x0019, 0x001C, 0x001F,
    0x0022, 0x0025, 0x0029, 0x002D, 0x0032, 0x0037, 0x003C, 0x0042, 0x0049, 0x0050, 0x0058, 0x0061, 0x006B, 0x0076, 0x0082, 0x008F,
    0x009D, 0x00AD, 0x00BE, 0x00D1, 0x00E6, 0x00FD, 0x0117, 0x0133, 0x0151, 0x0173, 0x0198, 0x01C1, 0x01EE, 0x0220, 0x0256, 0x0292,
    0x02D4, 0x031C, 0x036C, 0x03C3, 0x0424, 0x048E, 0x0502, 0x0583, 0x0610, 0x06AB, 0x0756, 0x0812, 0x08E0, 0x09C3, 0x0ABD, 0x0BD0,
    0x0CFF, 0x0E4C, 0x0FBA, 0x114C, 0x1307, 0x14EE, 0x1706, 0x1954, 0x1BDC, 0x1EA5, 0x21B6, 0x2515, 0x28CA, 0x2CDF, 0x315B, 0x364B,
    0x3BB9, 0x41B2, 0x4844, 0x4F7E, 0x5771, 0x602F, 0x69CE, 0x7462, 0x7FFF,
];

fn rd(m: &Mem, a: u32, size: u32) -> u32 {
    let e = m.maps[1][0][(a >> 14) as usize];
    if e == SLOW {
        0
    } else {
        m.rd((e + (a & 0x3FFF)) as usize, size)
    }
}

impl Spu {
    pub fn new() -> Spu {
        let mut s = Spu { regs: [0; 0x120], ch: Default::default(), cap: Default::default(), next: STEP, out: Vec::new() };
        s.regs[0x100] = 0x7F;
        s.regs[0x101] = 0x80;
        s
    }
    fn r16(&self, a: usize) -> u32 {
        u16::from_le_bytes([self.regs[a], self.regs[a + 1]]) as u32
    }
    fn r32(&self, a: usize) -> u32 {
        self.r16(a) | self.r16(a + 2) << 16
    }
    pub fn read(&self, o: u32, size: u32) -> u32 {
        (0..size as usize).fold(0, |v, k| {
            let i = o as usize + k;
            let b = match i {
                // Adresses, minuteries et longueurs : écriture seule.
                0..=0xFF if i & 15 > 3 => 0,
                0..=0xFF if i & 15 == 3 => self.regs[i] & 0x7F | (self.ch[i >> 4].on as u8) << 7,
                0x108 | 0x109 => self.regs[i] & 0x7F | (self.cap[i - 0x108].on as u8) << 7,
                _ => *self.regs.get(i).unwrap_or(&0),
            };
            v | (b as u32) << (8 * k)
        })
    }
    pub fn write(&mut self, o: u32, size: u32, v: u32, _t: u64) {
        for k in 0..size {
            let i = (o + k) as usize;
            let b = (v >> (8 * k)) as u8;
            if i >= 0x120 {
                return;
            }
            let old = self.regs[i];
            self.regs[i] = b;
            match i {
                0..=0xFF if i & 15 == 3 => {
                    let c = &mut self.ch[i >> 4];
                    if b & 0x80 != 0 && old & 0x80 == 0 {
                        *c = Channel { on: true, pos: if b >> 5 & 3 == 3 { -1 } else { -3 }, lfsr: 0x7FFF, ..Default::default() };
                    } else if b & 0x80 == 0 {
                        c.on = false;
                    }
                }
                0x108 | 0x109 => {
                    let c = &mut self.cap[i - 0x108];
                    if b & 0x80 != 0 && old & 0x80 == 0 {
                        *c = Capture { on: true, ..Default::default() };
                    } else if b & 0x80 == 0 {
                        c.on = false;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn run(&mut self, t: u64, m: &mut Mem) {
        while self.next <= t {
            self.next += STEP;
            self.sample(m);
        }
    }

    /// Échantillon suivant d'un canal.
    fn advance(&mut self, n: usize, m: &Mem) {
        let r = n * 16;
        let sad = self.r32(r + 4) & 0x07FF_FFFC;
        let (pnt, len) = (self.r16(r + 10) as i32, (self.r32(r + 12) & 0x3F_FFFF) as i32);
        let cnt = self.regs[r + 3];
        let fmt = cnt >> 5 & 3;
        let repeat = cnt >> 3 & 3;
        let c = &mut self.ch[n];
        c.pos += 1;
        match fmt {
            0 | 1 => {
                let per = if fmt == 0 { 4 } else { 2 };
                let end = (pnt + len) * per;
                if c.pos >= end {
                    if repeat == 1 && len > 0 {
                        c.pos = pnt * per;
                    } else {
                        self.stop(n);
                        return;
                    }
                }
                if c.pos >= 0 {
                    let p = c.pos as u32;
                    c.sample = if fmt == 0 { (rd(m, sad + p, 1) as u8 as i8 as i32) << 8 } else { rd(m, sad + p * 2, 2) as u16 as i16 as i32 };
                }
            }
            2 => {
                // Mot d'en-tête (8 quartets), puis un échantillon par quartet.
                if c.pos < 0 {
                    return;
                }
                if c.pos == 0 {
                    let h = rd(m, sad, 4);
                    c.value = h as u16 as i16 as i32;
                    c.index = (h >> 16 & 0x7F).min(88) as i32;
                    c.sample = c.value;
                    return;
                }
                let p = c.pos + 7;
                if p >= (pnt + len) * 8 {
                    if repeat == 1 && len > 0 {
                        c.pos = pnt * 8 - 7;
                        c.value = c.loop_value;
                        c.index = c.loop_index;
                        c.pos = c.pos.max(1);
                    } else {
                        self.stop(n);
                        return;
                    }
                }
                let p = c.pos + 7;
                if p == pnt * 8 {
                    c.loop_value = c.value;
                    c.loop_index = c.index;
                }
                let b = rd(m, sad + (p as u32 >> 1), 1);
                let v = (b >> ((p & 1) * 4) & 15) as i32;
                let s = ADPCM[c.index as usize];
                let mut d = s >> 3;
                for (bit, sh) in [(1, 2), (2, 1), (4, 0)] {
                    if v & bit != 0 {
                        d += s >> sh;
                    }
                }
                c.value = if v & 8 != 0 { (c.value - d).max(-0x7FFF) } else { (c.value + d).min(0x7FFF) };
                c.index = (c.index + INDEX[(v & 7) as usize]).clamp(0, 88);
                c.sample = c.value;
            }
            _ if n >= 14 => {
                let carry = c.lfsr & 1;
                c.lfsr >>= 1;
                if carry != 0 {
                    c.lfsr ^= 0x6000;
                    c.sample = -0x7FFF;
                } else {
                    c.sample = 0x7FFF;
                }
            }
            _ if n >= 8 => {
                let duty = cnt & 7;
                c.sample = if (c.pos & 7) as u8 >= 7 - duty && duty != 7 { 0x7FFF } else { -0x7FFF };
            }
            _ => c.sample = 0,
        }
    }
    fn stop(&mut self, n: usize) {
        let r = n * 16;
        self.ch[n].on = false;
        // Bit de maintien : le dernier échantillon reste.
        if self.regs[r + 1] & 0x80 == 0 {
            self.ch[n].sample = 0;
        }
        self.regs[r + 3] &= 0x7F;
    }

    fn sample(&mut self, m: &mut Mem) {
        let master = self.regs[0x100] as i32 & 0x7F;
        let cnt = self.regs[0x101];
        if cnt & 0x80 == 0 {
            self.out.extend([0, 0]);
            return;
        }
        let (mut l, mut r) = (0i64, 0i64);
        let mut mono = [0i64; 4];
        let mut side = [(0i64, 0i64); 4];
        for n in 0..16 {
            if !self.ch[n].on && self.ch[n].sample == 0 {
                continue;
            }
            if self.ch[n].on {
                let period = 0x1_0000 - self.r16(n * 16 + 8);
                self.ch[n].count += 512;
                let mut guard = 0;
                while self.ch[n].on && self.ch[n].count >= period && guard < 600 {
                    self.ch[n].count -= period;
                    self.advance(n, m);
                    guard += 1;
                }
            }
            let reg = n * 16;
            let vol = self.regs[reg] as i64 & 0x7F;
            let shift = [0, 1, 2, 4][(self.regs[reg + 1] & 3) as usize];
            let pan = self.regs[reg + 2] as i64 & 0x7F;
            let v = ((self.ch[n].sample as i64) << 8 >> shift) * vol / 128;
            let (cl, cr) = (v * (127 - pan) / 128, v * pan / 128);
            if n < 4 {
                mono[n] = v;
                side[n] = (cl, cr);
            }
            // Canaux 1 et 3 : peuvent être retirés du mélange.
            if (n == 1 && cnt & 0x10 != 0) || (n == 3 && cnt & 0x20 != 0) {
                continue;
            }
            l += cl;
            r += cr;
        }
        for n in 0..2 {
            self.capture(n, [l, r][n], mono[n * 2], mono[n * 2 + 1], m);
        }
        // Sorties : mélangeur ou canaux 1 et 3 seuls.
        let pick = |sel: u8, mix: i64, a: i64, b: i64| match sel & 3 {
            0 => mix,
            1 => a,
            2 => b,
            _ => a + b,
        };
        let ol = pick(cnt, l, side[1].0, side[3].0);
        let or = pick(cnt >> 2, r, side[1].1, side[3].1);
        // Biais et 10 bits de la console : seule l'écrêtage est repris.
        let f = |v: i64| ((v * master as i64 / 128) >> 8).clamp(-0x8000, 0x7FFF) as i16;
        self.out.extend([f(ol), f(or)]);
    }

    fn capture(&mut self, n: usize, mixed: i64, own: i64, next: i64, m: &mut Mem) {
        if !self.cap[n].on {
            return;
        }
        let ctl = self.regs[0x108 + n];
        // La capture suit la minuterie du canal 1 ou 3.
        let period = 0x1_0000 - self.r16((n * 2 + 1) * 16 + 8);
        self.cap[n].count += 512;
        let mut v = if ctl & 2 != 0 { own } else { mixed };
        if ctl & 1 != 0 && ctl & 2 != 0 {
            v += next;
        }
        let v = (v >> 8).clamp(-0x8000, 0x7FFF);
        let dad = self.r32(0x110 + n * 8) & 0x07FF_FFFC;
        let len = (self.r16(0x114 + n * 8)).max(1) * 4;
        let mut guard = 0;
        while self.cap[n].on && self.cap[n].count >= period && guard < 600 {
            guard += 1;
            self.cap[n].count -= period;
            let (size, val) = if ctl & 8 != 0 { (1, (v >> 8) as u32 & 0xFF) } else { (2, v as u32 & 0xFFFF) };
            let a = dad + self.cap[n].pos;
            let e = m.maps[1][1][(a >> 14) as usize];
            if e != SLOW {
                m.wr((e + (a & 0x3FFF)) as usize, size, val);
            }
            self.cap[n].pos += size;
            if self.cap[n].pos >= len {
                if ctl & 4 != 0 {
                    self.cap[n].on = false;
                    self.regs[0x108 + n] &= 0x7F;
                } else {
                    self.cap[n].pos = 0;
                }
            }
        }
    }
}
