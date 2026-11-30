//! SPU : 24 voix ADPCM (interpolation, enveloppes, balayages, bruit, modulation), réverbération, son du CD,
//! tampons de capture, interruption. Un échantillon stéréo par appel de `tick` (44100 Hz).
use super::gauss::GAUSS;

const RAM: usize = 0x8_0000;

#[derive(Clone, Copy, Default)]
struct Env {
    rate: u8,
    down: bool,
    exp: bool,
    neg: bool,
    /// Accumulateur : un pas quand le bit 15 est atteint.
    count: u32,
}

impl Env {
    /// Un échantillon ; rend le nouveau niveau.
    #[inline]
    fn tick(&mut self, level: i32, mask: u8) -> i32 {
        let shift = (self.rate >> 2) as i32;
        let st = (self.rate & 3) as i32;
        let mut step = 7 - st;
        if self.down != self.neg {
            step = !step;
        }
        step <<= (11 - shift).max(0);
        let mut inc = 0x8000u32 >> (shift - 11).max(0);
        if self.exp && !self.down && level.abs() > 0x6000 {
            if shift < 10 {
                step >>= 2;
            } else if shift >= 11 {
                inc >>= 2;
            } else {
                step >>= 1;
                inc >>= 1;
            }
        } else if self.exp && self.down {
            step = (step * level) >> 15;
        }
        if self.rate != mask {
            inc = inc.max(1);
        }
        self.count += inc;
        if self.count & 0x8000 == 0 {
            return level;
        }
        self.count = 0;
        let v = level + step;
        if !self.down {
            v.clamp(-0x8000, 0x7FFF)
        } else if self.neg {
            v.clamp(-0x8000, 0)
        } else {
            v.max(0)
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Vol {
    reg: u16,
    cur: i16,
    env: Env,
    sweep: bool,
}

impl Vol {
    fn set(&mut self, v: u16) {
        self.reg = v;
        self.sweep = v & 0x8000 != 0;
        if self.sweep {
            self.env = Env { rate: v as u8 & 0x7F, down: v & 0x2000 != 0, exp: v & 0x4000 != 0, neg: v & 0x1000 != 0, count: 0 };
        } else {
            self.cur = (v << 1) as i16;
        }
    }
    #[inline]
    fn tick(&mut self) {
        if self.sweep {
            let mut e = self.env;
            self.cur = e.tick(self.cur as i32, 0x7F).clamp(-0x8000, 0x7FFF) as i16;
            self.env = e;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Default, Debug)]
enum Phase {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Clone, Copy, Default)]
struct Voice {
    vol: [Vol; 2],
    pitch: u16,
    start: u16,
    adsr: [u16; 2],
    level: i32,
    repeat: u16,
    phase: Phase,
    env: Env,
    /// Échantillons avant le départ (latence du Key On).
    delay: u8,
    addr: u32,
    counter: u32,
    /// Bloc décodé : 3 derniers du précédent, puis 28.
    buf: [i16; 31],
    flags: u8,
    hist: [i32; 2],
    loaded: bool,
    ignore_repeat: bool,
    out: i32,
}

pub struct Spu {
    pub ram: Vec<u8>,
    v: [Voice; 24],
    regs: [u16; 0x100],
    main: [Vol; 2],
    kon: u32,
    koff: u32,
    endx: u32,
    pub cnt: u16,
    stat: u16,
    irq_flag: bool,
    pub irq: bool,
    addr: u32,
    fifo: Vec<u16>,
    noise: u16,
    noise_count: u32,
    capture: u32,
    // Réverbération.
    rv_cur: u32,
    rv_in: [[i16; 64]; 2],
    rv_out: [[i16; 64]; 2],
    rv_pos: usize,
    pub out: Vec<i16>,
}

const FIR: [i32; 20] = [-1, 2, -10, 0x23, -0x67, 0x10A, -0x268, 0x534, -0xB90, 0x2806, 0x2806, -0xB90, 0x534, -0x268, 0x10A, -0x67, 0x23, -10, 2, -1];

fn sat(v: i32) -> i32 {
    v.clamp(-0x8000, 0x7FFF)
}

impl Spu {
    pub fn new() -> Spu {
        Spu {
            ram: vec![0; RAM],
            v: [Voice::default(); 24],
            regs: [0; 0x100],
            main: [Vol::default(); 2],
            kon: 0,
            koff: 0,
            endx: 0,
            cnt: 0,
            stat: 0,
            irq_flag: false,
            irq: false,
            addr: 0,
            fifo: Vec::new(),
            noise: 1,
            noise_count: 0,
            capture: 0,
            rv_cur: 0,
            rv_in: [[0; 64]; 2],
            rv_out: [[0; 64]; 2],
            rv_pos: 0,
            out: Vec::new(),
        }
    }

    fn check_irq(&mut self, a: u32, len: u32) {
        if self.cnt & 0x8040 == 0x8040 && !self.irq_flag {
            let t = (self.regs[0xD2] as u32) << 3;
            if t >= a && t < a + len {
                self.irq_flag = true;
                self.irq = true;
            }
        }
    }
    pub fn irq_enabled(&self) -> bool {
        self.cnt & 0x8040 == 0x8040 && !self.irq_flag
    }

    /// Registre (décalage à partir de 1F801C00).
    pub fn read(&mut self, off: u32) -> u16 {
        let off = off & 0x3FE;
        match off {
            0..=0x17F => {
                let v = &self.v[(off >> 4) as usize];
                match off & 15 {
                    0 => v.vol[0].reg,
                    2 => v.vol[1].reg,
                    4 => v.pitch,
                    6 => v.start,
                    8 => v.adsr[0],
                    10 => v.adsr[1],
                    12 => v.level as u16,
                    _ => v.repeat,
                }
            }
            0x180 => self.main[0].reg,
            0x182 => self.main[1].reg,
            0x19C => self.endx as u16,
            0x19E => (self.endx >> 16) as u16,
            0x1AA => self.cnt,
            0x1AE => {
                let mut s = self.stat & 0x3F;
                s |= (self.irq_flag as u16) << 6;
                s |= (self.cnt & 0x20) << 2;
                match self.cnt >> 4 & 3 {
                    2 => s |= 1 << 9,
                    3 => s |= 1 << 8,
                    _ => {}
                }
                if self.capture >= 0x200 {
                    s |= 1 << 11;
                }
                s
            }
            0x1B8 => self.main[0].cur as u16,
            0x1BA => self.main[1].cur as u16,
            0x200..=0x25F => self.v[((off - 0x200) >> 2) as usize].vol[(off >> 1 & 1) as usize].cur as u16,
            _ => self.regs[(off >> 1 & 0xFF) as usize],
        }
    }

    pub fn write(&mut self, off: u32, d: u16) {
        let off = off & 0x3FE;
        if off < 0x200 {
            self.regs[(off >> 1) as usize] = d;
        }
        match off {
            0..=0x17F => {
                let v = &mut self.v[(off >> 4) as usize];
                match off & 15 {
                    0 => v.vol[0].set(d),
                    2 => v.vol[1].set(d),
                    4 => v.pitch = d,
                    6 => v.start = d,
                    8 | 10 => {
                        v.adsr[(off >> 1 & 1) as usize] = d;
                        let p = v.phase;
                        let c = v.env.count;
                        v.set_phase(p);
                        v.env.count = c;
                    }
                    12 => v.level = d as i16 as i32,
                    _ => {
                        v.repeat = d;
                        v.ignore_repeat = true;
                    }
                }
            }
            0x180 => self.main[0].set(d),
            0x182 => self.main[1].set(d),
            0x188 => self.kon |= d as u32,
            0x18A => self.kon |= (d as u32 & 0xFF) << 16,
            0x18C => self.koff |= d as u32,
            0x18E => self.koff |= (d as u32 & 0xFF) << 16,
            0x1A2 => self.rv_cur = (d as u32) << 2,
            0x1A4 => {}
            0x1A6 => {
                self.addr = (d as u32) << 3;
            }
            0x1A8 => {
                if self.fifo.len() < 32 {
                    self.fifo.push(d);
                }
            }
            0x1AA => {
                let old = self.cnt;
                self.cnt = d;
                self.stat = d & 0x3F;
                if d & 0x40 == 0 {
                    self.irq_flag = false;
                }
                if d & 0x8000 == 0 && old & 0x8000 != 0 {
                    for v in &mut self.v {
                        v.phase = Phase::Off;
                        v.level = 0;
                    }
                }
                if d >> 4 & 3 == 1 {
                    for v in std::mem::take(&mut self.fifo) {
                        self.put(v);
                    }
                }
            }
            0x200..=0x25F => self.v[((off - 0x200) >> 2) as usize].vol[(off >> 1 & 1) as usize].cur = d as i16,
            _ => {}
        }
    }

    fn put(&mut self, v: u16) {
        self.check_irq(self.addr, 2);
        let a = self.addr as usize & 0x7FFFE;
        self.ram[a..a + 2].copy_from_slice(&v.to_le_bytes());
        self.addr = (self.addr + 2) & 0x7FFFF;
    }
    pub fn dma_write(&mut self, w: u32) {
        self.put(w as u16);
        self.put((w >> 16) as u16);
    }
    pub fn dma_read(&mut self) -> u32 {
        let mut r = 0;
        for s in [0, 16] {
            self.check_irq(self.addr, 2);
            let a = self.addr as usize & 0x7FFFE;
            r |= (u16::from_le_bytes([self.ram[a], self.ram[a + 1]]) as u32) << s;
            self.addr = (self.addr + 2) & 0x7FFFF;
        }
        r
    }

    fn flag(&self, reg: usize) -> u32 {
        self.regs[reg] as u32 | (self.regs[reg + 1] as u32) << 16
    }

    fn capture_write(&mut self, buf: u32, v: i32) {
        let a = buf * 0x400 + self.capture;
        self.check_irq(a, 2);
        self.ram[a as usize..a as usize + 2].copy_from_slice(&(v as i16).to_le_bytes());
    }

    fn noise_tick(&mut self) {
        // Horloge du bruit (décalage et pas de SPUCNT).
        let shift = (self.cnt >> 10 & 15) as u32;
        let step = (self.cnt >> 8 & 3) as u32;
        let period = 0x20000u32 >> shift;
        let eighth = (period >> 3).max(1);
        self.noise_count += 1;
        if self.noise_count >= period.max(1) {
            self.noise_count = 0;
        }
        let pos = self.noise_count;
        let clock = if period <= 4 {
            true
        } else {
            pos % eighth == 0 && {
                let k = pos / eighth;
                k & 1 == 0 || (k >> 1) < step
            }
        };
        if clock {
            let n = self.noise;
            let p = (n >> 15 ^ n >> 12 ^ n >> 11 ^ n >> 10 ^ 1) & 1;
            self.noise = n << 1 | p;
        }
    }

    /// Un échantillon ; `cd` : son du lecteur.
    pub fn tick(&mut self, cd: (i16, i16)) {
        self.noise_tick();
        if self.koff != 0 || self.kon != 0 {
            for i in 0..24 {
                if self.koff & 1 << i != 0 && !matches!(self.v[i].phase, Phase::Off) {
                    self.v[i].set_phase(Phase::Release);
                }
                if self.kon & 1 << i != 0 {
                    let v = &mut self.v[i];
                    v.delay = 4;
                    v.addr = (v.start as u32) << 3;
                    v.counter = 0;
                    v.loaded = false;
                    v.hist = [0; 2];
                    v.buf = [0; 31];
                    v.level = 0;
                    v.ignore_repeat = false;
                    v.set_phase(Phase::Attack);
                    self.endx &= !(1 << i);
                }
            }
            self.kon = 0;
            self.koff = 0;
        }
        let pmon = self.flag(0xC8) & !1;
        let non = self.flag(0xCA);
        let eon = self.flag(0xCC);
        let enabled = self.cnt & 0x8000 != 0;
        let watch = self.irq_enabled();
        let (mut l, mut r, mut rl, mut rr) = (0i32, 0i32, 0i32, 0i32);
        for i in 0..24 {
            if self.v[i].phase == Phase::Off && !watch {
                self.v[i].out = 0;
                continue;
            }
            if self.v[i].delay > 0 {
                self.v[i].delay -= 1;
                self.v[i].out = 0;
                continue;
            }
            if !self.v[i].loaded {
                self.load_block(i);
            }
            let prev = if i > 0 { self.v[i - 1].out } else { 0 };
            let v = &mut self.v[i];
            let s = if non & 1 << i != 0 {
                self.noise as i16 as i32
            } else {
                let g = (v.counter >> 4 & 255) as usize;
                let k = (v.counter >> 12) as usize;
                // buf[k + 3] : échantillon le plus récent.
                let b = &v.buf[k..k + 4];
                (GAUSS[255 - g] as i32 * b[0] as i32 >> 15) + (GAUSS[511 - g] as i32 * b[1] as i32 >> 15) + (GAUSS[256 + g] as i32 * b[2] as i32 >> 15) + (GAUSS[g] as i32 * b[3] as i32 >> 15)
            };
            let amp = s * v.level >> 15;
            v.out = amp;
            v.envelope();
            let (al, ar) = (amp * v.vol[0].cur as i32 >> 15, amp * v.vol[1].cur as i32 >> 15);
            v.vol[0].tick();
            v.vol[1].tick();
            let mut step = v.pitch as i32;
            if pmon & 1 << i != 0 {
                step = (v.pitch as i16 as i32 * (prev + 0x8000)) >> 15;
                step &= 0xFFFF;
            }
            v.counter += step.min(0x3FFF) as u32;
            let done = v.counter >> 12 >= 28;
            if done {
                v.counter -= 28 << 12;
            }
            l += al;
            r += ar;
            if eon & 1 << i != 0 {
                rl += al;
                rr += ar;
            }
            if done {
                self.next_block(i);
            }
        }
        if !enabled || self.cnt & 0x4000 == 0 {
            l = 0;
            r = 0;
        }
        self.capture_write(0, cd.0 as i32);
        self.capture_write(1, cd.1 as i32);
        self.capture_write(2, self.v[1].out);
        self.capture_write(3, self.v[3].out);
        self.capture = (self.capture + 2) & 0x3FF;
        if self.cnt & 1 != 0 {
            let (cl, cr) = (cd.0 as i32 * self.regs[0xD8] as i16 as i32 >> 15, cd.1 as i32 * self.regs[0xD9] as i16 as i32 >> 15);
            l += cl;
            r += cr;
            if self.cnt & 4 != 0 {
                rl += cl;
                rr += cr;
            }
        }
        let (wl, wr) = self.reverb(sat(rl), sat(rr));
        l += wl;
        r += wr;
        let ol = sat(l) * self.main[0].cur as i32 >> 15;
        let or = sat(r) * self.main[1].cur as i32 >> 15;
        self.main[0].tick();
        self.main[1].tick();
        self.out.push(sat(ol) as i16);
        self.out.push(sat(or) as i16);
    }

    /// Décode le bloc courant de la voix.
    fn load_block(&mut self, i: usize) {
        let a = self.v[i].addr & 0x7FFF0;
        self.check_irq(self.v[i].addr, 16);
        let d: [u8; 16] = self.ram[a as usize..a as usize + 16].try_into().unwrap();
        let v = &mut self.v[i];
        v.flags = d[1];
        if d[1] & 4 != 0 && !v.ignore_repeat {
            v.repeat = (v.addr >> 3) as u16;
        }
        const F0: [i32; 8] = [0, 60, 115, 98, 122, 0, 0, 0];
        const F1: [i32; 8] = [0, 0, -52, -55, -60, 0, 0, 0];
        let shift = match d[0] & 15 {
            s if s > 12 => 9,
            s => s,
        } as i32;
        let f = (d[0] >> 4 & 7) as usize;
        v.buf.copy_within(28..31, 0);
        let [mut o, mut oo] = v.hist;
        for k in 0..28 {
            let n = (d[2 + k / 2] >> ((k & 1) * 4) & 15) as i32;
            let s = ((n << 28) >> 16) >> shift;
            let x = sat(s + ((o * F0[f] + oo * F1[f] + 32) >> 6));
            oo = o;
            o = x;
            v.buf[3 + k] = x as i16;
        }
        v.hist = [o, oo];
        v.loaded = true;
    }

    fn next_block(&mut self, i: usize) {
        let noise = self.flag(0xCA) & 1 << i != 0;
        let v = &mut self.v[i];
        if v.flags & 1 != 0 {
            self.endx |= 1 << i;
            v.addr = (v.repeat as u32) << 3;
            if v.flags & 2 == 0 && !noise {
                v.level = 0;
                v.set_phase(Phase::Off);
            }
        } else {
            v.addr = (v.addr + 16) & 0x7FFFF;
        }
        v.loaded = false;
        if v.phase != Phase::Off || self.irq_enabled() {
            self.load_block(i);
        }
    }

    // --- Réverbération (22050 Hz, filtres à 39 points en entrée et en sortie) ---

    fn rv_addr(&self, off: u32) -> usize {
        let base = (self.regs[0xD1] as u32) << 2;
        let mut a = self.rv_cur + off;
        if a >= 0x40000 {
            a = base + (a - 0x40000) % (0x40000 - base).max(1);
        }
        (a & 0x3FFFF) as usize * 2
    }
    fn rv_read(&mut self, off: u32) -> i32 {
        let a = self.rv_addr(off);
        self.check_irq(a as u32, 2);
        i16::from_le_bytes([self.ram[a], self.ram[a + 1]]) as i32
    }
    fn rv_write(&mut self, off: u32, v: i32) {
        if self.cnt & 0x80 != 0 {
            let a = self.rv_addr(off);
            self.check_irq(a as u32, 2);
            self.ram[a..a + 2].copy_from_slice(&(sat(v) as i16).to_le_bytes());
        }
    }

    fn reverb(&mut self, l: i32, r: i32) -> (i32, i32) {
        let p = self.rv_pos;
        self.rv_in[0][p & 63] = l as i16;
        self.rv_in[1][p & 63] = r as i16;
        if p & 1 == 1 {
            // Filtre d'entrée (demi-bande : coefficient central 0x4000).
            let mut inp = [0i32; 2];
            for c in 0..2 {
                let b = &self.rv_in[c];
                let mut s = 0x4000 * b[(p.wrapping_sub(19)) & 63] as i32;
                for (k, f) in FIR.iter().enumerate() {
                    s += f * b[(p.wrapping_sub(k * 2)) & 63] as i32;
                }
                inp[c] = sat(s >> 15);
            }
            let out = self.reverb_step(inp);
            for c in 0..2 {
                self.rv_out[c][p & 63] = out[c] as i16;
            }
        } else {
            self.rv_out[0][p & 63] = 0;
            self.rv_out[1][p & 63] = 0;
        }
        let mut res = [0i32; 2];
        for c in 0..2 {
            let b = &self.rv_out[c];
            let s = if p & 1 == 0 {
                // Échantillons réels en positions impaires : coefficient central.
                0x4000 * b[(p.wrapping_sub(19)) & 63] as i32 * 2
            } else {
                let mut s = 0;
                for (k, f) in FIR.iter().enumerate() {
                    s += f * b[(p.wrapping_sub(k * 2)) & 63] as i32;
                }
                s * 2
            };
            res[c] = sat(s >> 15);
        }
        self.rv_pos = p.wrapping_add(1);
        let vol = |i: usize| self.regs[i] as i16 as i32;
        (res[0] * vol(0xC2) >> 15, res[1] * vol(0xC3) >> 15)
    }

    fn reverb_step(&mut self, inp: [i32; 2]) -> [i32; 2] {
        let g = |s: &Spu, i: usize| s.regs[0xE0 + i] as i16 as i32;
        let m = |s: &Spu, i: usize| (s.regs[0xE0 + i] as u32) << 2;
        let mul = |a: i32, b: i32| (a * b) >> 15;
        let (iir, wall) = (g(self, 2), g(self, 7));
        let mut out = [0; 2];
        for c in 0..2 {
            let x = mul(g(self, 30 + c), inp[c]);
            let same = m(self, 10 + c);
            let diff = m(self, 18 + c);
            let dsame = self.rv_read(m(self, 16 + c));
            let ddiff = self.rv_read(m(self, 24 + (1 - c)));
            let ps = self.rv_read(same.wrapping_sub(1) & 0x3FFFF);
            let v = sat(x + mul(dsame, wall));
            self.rv_write(same, sat(mul(sat(v - ps), iir) + ps));
            let pd = self.rv_read(diff.wrapping_sub(1) & 0x3FFFF);
            let v = sat(x + mul(ddiff, wall));
            self.rv_write(diff, sat(mul(sat(v - pd), iir) + pd));
            let mut o = 0;
            for (k, r) in [12, 14, 20, 22].into_iter().enumerate() {
                let s = self.rv_read(m(self, r + c));
                o = sat(o + mul(g(self, 3 + k), s));
            }
            for a in 0..2 {
                let d = m(self, a);
                let ma = m(self, 26 + a * 2 + c);
                let va = g(self, 8 + a);
                let s = self.rv_read(ma.wrapping_sub(d) & 0x3FFFF);
                o = sat(o - mul(va, s));
                self.rv_write(ma, o);
                o = sat(mul(o, va) + s);
            }
            out[c] = o;
        }
        let base = (self.regs[0xD1] as u32) << 2;
        self.rv_cur = (self.rv_cur + 1) & 0x3FFFF;
        if self.rv_cur < base {
            self.rv_cur = base;
        }
        out
    }
}

impl Voice {
    fn set_phase(&mut self, p: Phase) {
        self.phase = p;
        let (a, b) = (self.adsr[0], self.adsr[1]);
        self.env = match p {
            Phase::Attack => Env { rate: (a >> 8 & 0x7F) as u8, down: false, exp: a & 0x8000 != 0, neg: false, count: 0 },
            Phase::Decay => Env { rate: ((a >> 4 & 15) << 2) as u8, down: true, exp: true, neg: false, count: 0 },
            Phase::Sustain => Env { rate: (b >> 6 & 0x7F) as u8, down: b & 0x4000 != 0, exp: b & 0x8000 != 0, neg: false, count: 0 },
            Phase::Release => Env { rate: ((b & 31) << 2) as u8, down: true, exp: b & 0x20 != 0, neg: false, count: 0 },
            Phase::Off => Env::default(),
        };
    }

    #[inline]
    fn envelope(&mut self) {
        let mask = if matches!(self.phase, Phase::Release) { 0x7C } else { 0x7F };
        match self.phase {
            Phase::Off => return,
            Phase::Attack => {
                self.level = self.env.tick(self.level, mask).clamp(0, 0x7FFF);
                if self.level >= 0x7FFF {
                    self.set_phase(Phase::Decay);
                }
            }
            Phase::Decay => {
                self.level = self.env.tick(self.level, mask);
                let target = (((self.adsr[0] & 15) as i32 + 1) * 0x800).min(0x7FFF);
                if self.level <= target {
                    self.set_phase(Phase::Sustain);
                }
            }
            Phase::Sustain => self.level = self.env.tick(self.level, mask).clamp(0, 0x7FFF),
            Phase::Release => {
                self.level = self.env.tick(self.level, mask);
                if self.level <= 0 {
                    self.level = 0;
                    self.set_phase(Phase::Off);
                }
            }
        }
    }
}
