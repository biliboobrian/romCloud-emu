//! Son : quatre voies de la Game Boy (deux carrés, onde, bruit) et deux files d'échantillons remplies par DMA.
//! Le niveau de chaque voie est intégré sur la durée d'un échantillon de sortie.
pub const RATE: u32 = 65_536;
/// Cycles par échantillon de sortie.
const STEP: u64 = 256;
/// Cycles d'un pas du séquenceur (512 Hz).
const SEQ: u64 = 32_768;

const DUTY: [u8; 4] = [0b0000_0001, 0b0000_0011, 0b0000_1111, 0b1111_1100];

#[derive(Default, Clone)]
struct Envelope {
    vol: u32,
    up: bool,
    pace: u32,
    timer: u32,
    level: u32,
}
impl Envelope {
    fn write(&mut self, v: u8) {
        self.vol = v as u32 >> 4;
        self.up = v & 8 != 0;
        self.pace = v as u32 & 7;
    }
    fn dac(&self) -> bool {
        self.vol != 0 || self.up
    }
    fn start(&mut self) {
        self.level = self.vol;
        self.timer = self.pace;
    }
    fn tick(&mut self) {
        if self.pace == 0 {
            return;
        }
        self.timer = self.timer.saturating_sub(1);
        if self.timer == 0 {
            self.timer = self.pace;
            if self.up && self.level < 15 {
                self.level += 1;
            } else if !self.up && self.level > 0 {
                self.level -= 1;
            }
        }
    }
}

#[derive(Default, Clone)]
struct Square {
    on: bool,
    duty: usize,
    pos: u32,
    freq: u32,
    /// Cycles avant le pas suivant.
    left: u64,
    len: u32,
    len_on: bool,
    env: Envelope,
    sweep: u8,
    sweep_freq: u32,
    sweep_timer: u32,
    sweep_on: bool,
    sweep_neg: bool,
}
impl Square {
    fn period(&self) -> u64 {
        (2048 - self.freq as u64) * 16
    }
    /// Niveau intégré sur `dt` cycles.
    fn run(&mut self, mut dt: u64) -> i64 {
        if !self.on {
            return 0;
        }
        let v = self.env.level as i64;
        let mut sum = 0;
        while dt > 0 {
            let n = dt.min(self.left);
            sum += if DUTY[self.duty] >> self.pos & 1 != 0 { v } else { -v } * n as i64;
            dt -= n;
            self.left -= n;
            if self.left == 0 {
                self.left = self.period();
                self.pos = (self.pos + 1) & 7;
            }
        }
        sum
    }
    fn sweep_next(&mut self) -> u32 {
        let d = self.sweep_freq >> (self.sweep & 7);
        let f = if self.sweep & 8 != 0 {
            self.sweep_neg = true;
            self.sweep_freq.wrapping_sub(d) & 0xFFFF
        } else {
            self.sweep_freq + d
        };
        if f > 2047 && self.sweep & 8 == 0 {
            self.on = false;
        }
        f
    }
    fn sweep_tick(&mut self) {
        self.sweep_timer = self.sweep_timer.saturating_sub(1);
        if self.sweep_timer != 0 {
            return;
        }
        let pace = self.sweep as u32 >> 4 & 7;
        self.sweep_timer = if pace == 0 { 8 } else { pace };
        if self.sweep_on && pace != 0 {
            let f = self.sweep_next();
            if f <= 2047 && self.sweep & 7 != 0 {
                self.freq = f;
                self.sweep_freq = f;
                self.sweep_next();
            }
        }
    }
}

#[derive(Default, Clone)]
struct Wave {
    on: bool,
    dac: bool,
    /// Une banque de 64 échantillons, ou deux de 32 ; banque jouée.
    two: bool,
    bank: usize,
    ram: [[u8; 16]; 2],
    pos: usize,
    freq: u32,
    left: u64,
    vol: u8,
    len: u32,
    len_on: bool,
}
impl Wave {
    fn period(&self) -> u64 {
        (2048 - self.freq as u64) * 8
    }
    fn run(&mut self, mut dt: u64) -> i64 {
        if !self.on {
            return 0;
        }
        let mut sum = 0;
        while dt > 0 {
            let n = dt.min(self.left);
            let b = self.ram[if self.two { self.bank ^ self.pos >> 5 } else { self.bank }][self.pos >> 1 & 15];
            let s = (if self.pos & 1 == 0 { b >> 4 } else { b & 15 }) as i64 * 2 - 15;
            let s = match self.vol {
                v if v & 4 != 0 => s * 3,
                1 => s * 4,
                2 => s * 2,
                3 => s,
                _ => 0,
            };
            sum += s * n as i64;
            dt -= n;
            self.left -= n;
            if self.left == 0 {
                self.left = self.period();
                self.pos = (self.pos + 1) & if self.two { 63 } else { 31 };
            }
        }
        sum / 4
    }
}

#[derive(Default, Clone)]
struct Noise {
    on: bool,
    lfsr: u32,
    reg: u8,
    left: u64,
    len: u32,
    len_on: bool,
    env: Envelope,
}
impl Noise {
    fn period(&self) -> u64 {
        let r = (self.reg & 7) as u64;
        let base = if r == 0 { 32 } else { r * 64 };
        base << (self.reg >> 4)
    }
    fn run(&mut self, mut dt: u64) -> i64 {
        if !self.on {
            return 0;
        }
        let v = self.env.level as i64;
        let mut sum = 0;
        while dt > 0 {
            let n = dt.min(self.left);
            sum += if self.lfsr & 1 != 0 { v } else { -v } * n as i64;
            dt -= n;
            self.left -= n;
            if self.left == 0 {
                self.left = self.period();
                let c = self.lfsr & 1;
                self.lfsr >>= 1;
                if c != 0 {
                    self.lfsr ^= if self.reg & 8 != 0 { 0x60 } else { 0x6000 };
                }
            }
        }
        sum
    }
}

/// File d'échantillons : sept mots, plus le mot en cours de lecture.
#[derive(Default, Clone)]
pub struct Fifo {
    buf: [u32; 7],
    head: usize,
    pub count: usize,
    cur: u32,
    left: u32,
    pub sample: i8,
}
impl Fifo {
    fn clear(&mut self) {
        self.head = 0;
        self.count = 0;
        self.left = 0;
        self.cur = 0;
        self.sample = 0;
    }
    /// Écriture partielle d'un mot : le mot courant de la file est complété.
    pub fn write(&mut self, v: u32) {
        if self.count == 7 {
            self.head = 0;
            self.count = 0;
            return;
        }
        self.buf[(self.head + self.count) % 7] = v;
        self.count += 1;
    }
    /// Échantillon suivant.
    fn pop(&mut self) {
        if self.left == 0 && self.count > 0 {
            self.cur = self.buf[self.head];
            self.head = (self.head + 1) % 7;
            self.count -= 1;
            self.left = 4;
        }
        if self.left > 0 {
            self.sample = self.cur as i8;
            self.cur >>= 8;
            self.left -= 1;
        }
    }
}

pub struct Apu {
    /// Registres 0x60 à 0x8F tels qu'écrits.
    regs: [u8; 0x30],
    pub on: bool,
    sq: [Square; 2],
    wave: Wave,
    noise: Noise,
    pub fifo: [Fifo; 2],
    seq: u32,
    seq_at: u64,
    t: u64,
    end: u64,
    acc: [i64; 2],
    /// Composante continue de la sortie (× 65536), par voie.
    dc: [i64; 2],
    pub out: Vec<i16>,
}

impl Apu {
    pub fn new() -> Apu {
        Apu {
            regs: [0; 0x30],
            on: false,
            sq: Default::default(),
            wave: Wave::default(),
            noise: Noise::default(),
            fifo: Default::default(),
            seq: 0,
            seq_at: SEQ,
            t: 0,
            end: STEP,
            acc: [0; 2],
            dc: [0; 2],
            out: Vec::new(),
        }
    }
    fn r16(&self, a: usize) -> u32 {
        self.regs[a - 0x60] as u32 | (self.regs[a - 0x5F] as u32) << 8
    }
    /// SOUNDCNT_H.
    pub fn cnt_h(&self) -> u32 {
        self.r16(0x82)
    }
    pub fn bias(&self) -> u32 {
        self.r16(0x88)
    }
    pub fn set_bias(&mut self, v: u16) {
        self.regs[0x28] = v as u8;
        self.regs[0x29] = (v >> 8) as u8;
    }

    /// Son produit jusqu'à l'instant `t`.
    pub fn sync(&mut self, t: u64) {
        while self.t < t {
            let n = t.min(self.end).min(self.seq_at) - self.t;
            self.mix(n);
            self.t += n;
            if self.t == self.seq_at {
                self.seq_at += SEQ;
                self.sequencer();
            }
            if self.t == self.end {
                self.end += STEP;
                for k in 0..2 {
                    let v = std::mem::take(&mut self.acc[k]) / (STEP as i64 / 16) / 16;
                    // Sortie couplée par un condensateur : la composante continue (voies à un seul signe, biais
                    // des échantillons) est retirée, constante de temps d'un huitième de seconde.
                    self.dc[k] += ((v << 16) - self.dc[k]) >> 13;
                    self.out.push((v - (self.dc[k] >> 16)).clamp(-32768, 32767) as i16);
                }
            }
        }
    }
    fn mix(&mut self, dt: u64) {
        if !self.on {
            return;
        }
        let ch = [self.sq[0].run(dt), self.sq[1].run(dt), self.wave.run(dt), self.noise.run(dt)];
        let l = self.r16(0x80);
        let h = self.r16(0x82);
        let ratio = match h & 3 {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        for k in 0..2 {
            // k = 0 : gauche (bits hauts).
            let sh = if k == 0 { 12 } else { 8 };
            let vol = (if k == 0 { l >> 4 } else { l }) as i64 & 7;
            let mut s = 0;
            for (i, v) in ch.iter().enumerate() {
                if l >> (sh + i) & 1 != 0 {
                    s += v;
                }
            }
            // Unité : 1/64 d'un pas du convertisseur de 10 bits.
            let mut x = s * (vol + 1) * ratio * 16;
            for f in 0..2 {
                let en = h >> (8 + 4 * f) >> (1 - k) & 1;
                if en != 0 {
                    let g = if h >> (2 + f) & 1 != 0 { 4 } else { 2 };
                    x += self.fifo[f as usize].sample as i64 * g * 64 * dt as i64;
                }
            }
            let lim = 512 * 64 * dt as i64;
            self.acc[k as usize] += x.clamp(-lim, lim);
        }
    }
    fn sequencer(&mut self) {
        if !self.on {
            return;
        }
        let s = self.seq;
        self.seq = (s + 1) & 7;
        if s & 1 == 0 {
            for q in &mut self.sq {
                if q.len_on && q.len > 0 {
                    q.len -= 1;
                    q.on &= q.len > 0;
                }
            }
            for (on, len, en) in [(&mut self.wave.on, &mut self.wave.len, self.wave.len_on), (&mut self.noise.on, &mut self.noise.len, self.noise.len_on)] {
                if en && *len > 0 {
                    *len -= 1;
                    *on &= *len > 0;
                }
            }
        }
        if s & 3 == 2 {
            self.sq[0].sweep_tick();
        }
        if s == 7 {
            self.sq[0].env.tick();
            self.sq[1].env.tick();
            self.noise.env.tick();
        }
    }

    /// Une minuterie déborde : échantillon suivant des files qu'elle cadence ; rend celles à remplir.
    pub fn timer(&mut self, timer: u32, t: u64) -> u32 {
        let h = self.cnt_h();
        let mut want = 0;
        for f in 0..2 {
            if h >> (10 + 4 * f) & 1 == timer {
                self.sync(t);
                let q = &mut self.fifo[f as usize];
                q.pop();
                if q.count <= 3 {
                    want |= 1 << f;
                }
            }
        }
        want
    }
    /// Mot ou morceau de mot écrit dans une file.
    pub fn fifo_write(&mut self, f: usize, v: u32) {
        self.fifo[f].write(v);
    }

    pub fn read(&self, a: usize) -> u8 {
        let v = match a {
            0x90..=0x9F => return self.wave.ram[self.wave.bank ^ 1][a - 0x90],
            0x60..=0x8F => self.regs[a - 0x60],
            _ => return 0,
        };
        match a {
            0x60 => v & 0x7F,
            0x62 | 0x68 => v & 0xC0,
            0x63 | 0x69 | 0x79 => v,
            0x65 | 0x6D | 0x75 | 0x7D => v & 0x40,
            0x70 => v & 0xE0,
            0x73 => v & 0xE0,
            0x78 => 0,
            0x7C => v,
            0x80 => v & 0x77,
            0x81 => v,
            0x82 => v & 0x0F,
            0x83 => v & 0x77,
            0x84 => (self.on as u8) << 7 | self.sq[0].on as u8 | (self.sq[1].on as u8) << 1 | (self.wave.on as u8) << 2 | (self.noise.on as u8) << 3,
            0x88 => v & 0xFE,
            0x89 => v & 0xC3,
            _ => 0,
        }
    }

    /// Octet écrit (son déjà produit jusqu'à cet instant).
    pub fn write(&mut self, a: usize, v: u8) {
        if (0x90..0xA0).contains(&a) {
            self.wave.ram[self.wave.bank ^ 1][a - 0x90] = v;
            return;
        }
        if !self.on && a < 0x82 {
            return;
        }
        self.regs[a - 0x60] = v;
        let freq = |old: u32, hi: bool| if hi { old & 0xFF | (v as u32 & 7) << 8 } else { old & 0x700 | v as u32 };
        match a {
            0x60 => {
                let q = &mut self.sq[0];
                if q.sweep & 8 != 0 && v & 8 == 0 && q.sweep_neg {
                    q.on = false;
                }
                q.sweep = v;
            }
            0x62 | 0x68 => {
                let q = &mut self.sq[(a == 0x68) as usize];
                q.duty = v as usize >> 6;
                q.len = 64 - (v as u32 & 63);
            }
            0x63 | 0x69 => {
                let q = &mut self.sq[(a == 0x69) as usize];
                q.env.write(v);
                q.on &= q.env.dac();
            }
            0x64 | 0x6C => {
                let q = &mut self.sq[(a == 0x6C) as usize];
                q.freq = freq(q.freq, false);
            }
            0x65 | 0x6D => {
                let first = a == 0x65;
                let q = &mut self.sq[!first as usize];
                q.freq = freq(q.freq, true);
                q.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    if q.len == 0 {
                        q.len = 64;
                    }
                    q.env.start();
                    q.on = q.env.dac();
                    q.left = q.period();
                    if first {
                        q.sweep_freq = q.freq;
                        let pace = q.sweep as u32 >> 4 & 7;
                        q.sweep_timer = if pace == 0 { 8 } else { pace };
                        q.sweep_on = pace != 0 || q.sweep & 7 != 0;
                        q.sweep_neg = false;
                        if q.sweep & 7 != 0 {
                            q.sweep_next();
                        }
                    }
                }
            }
            0x70 => {
                let w = &mut self.wave;
                w.two = v & 0x20 != 0;
                w.bank = v as usize >> 6 & 1;
                w.dac = v & 0x80 != 0;
                w.on &= w.dac;
            }
            0x72 => self.wave.len = 256 - v as u32,
            0x73 => self.wave.vol = v >> 5,
            0x74 => self.wave.freq = freq(self.wave.freq, false),
            0x75 => {
                let w = &mut self.wave;
                w.freq = freq(w.freq, true);
                w.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    if w.len == 0 {
                        w.len = 256;
                    }
                    w.on = w.dac;
                    w.pos = 0;
                    w.left = w.period();
                }
            }
            0x78 => self.noise.len = 64 - (v as u32 & 63),
            0x79 => {
                self.noise.env.write(v);
                self.noise.on &= self.noise.env.dac();
            }
            0x7C => self.noise.reg = v,
            0x7D => {
                let n = &mut self.noise;
                n.len_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    if n.len == 0 {
                        n.len = 64;
                    }
                    n.env.start();
                    n.on = n.env.dac();
                    n.lfsr = if n.reg & 8 != 0 { 0x40 } else { 0x4000 };
                    n.left = n.period();
                }
            }
            0x83 => {
                if v & 8 != 0 {
                    self.fifo[0].clear();
                }
                if v & 0x80 != 0 {
                    self.fifo[1].clear();
                }
            }
            0x84 => {
                let on = v & 0x80 != 0;
                if self.on && !on {
                    self.regs[..0x22].fill(0);
                    let ram = self.wave.ram;
                    self.sq = Default::default();
                    self.wave = Wave { ram, ..Wave::default() };
                    self.noise = Noise::default();
                }
                if !self.on && on {
                    self.seq = 0;
                }
                self.on = on;
            }
            _ => {}
        }
        for q in &mut self.sq {
            q.left = q.left.max(1);
        }
        self.wave.left = self.wave.left.max(1);
        self.noise.left = self.noise.left.max(1);
    }
}
