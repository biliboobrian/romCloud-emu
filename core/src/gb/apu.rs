//! Son du Game Boy : deux voies carrées (la première avec glissement de fréquence), une voie
//! d'onde programmable, une voie de bruit ; séquenceur à 512 Hz (durée, enveloppe, glissement) ;
//! mélange gauche / droite, sortie à 48 kHz en stéréo 16 bits.

pub const SAMPLE_RATE: u32 = 48_000;
const CLOCK: u64 = 4_194_304;

const DUTY: [[u8; 8]; 4] = [[0, 0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 0]];

#[derive(Clone, Default)]
struct Square {
    on: bool,
    dac: bool,
    duty: u8,
    pos: u8,
    timer: i32,
    freq: u16,
    length: u16,
    length_on: bool,
    volume: u8,
    env_init: u8,
    env_up: bool,
    env_period: u8,
    env_timer: u8,
    // Glissement (voie 1).
    sweep_period: u8,
    sweep_down: bool,
    sweep_shift: u8,
    sweep_timer: u8,
    sweep_on: bool,
    shadow: u16,
}

impl Square {
    fn period(&self) -> i32 {
        (2048 - self.freq as i32) * 4
    }
    fn step(&mut self, cycles: i32) {
        self.timer -= cycles;
        while self.timer <= 0 {
            self.timer += self.period().max(4);
            self.pos = (self.pos + 1) & 7;
        }
    }
    fn output(&self) -> u8 {
        if self.on && self.dac && DUTY[self.duty as usize][self.pos as usize] != 0 {
            self.volume
        } else {
            0
        }
    }
    fn envelope(&mut self) {
        if self.env_period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = self.env_period;
            if self.env_up && self.volume < 15 {
                self.volume += 1;
            } else if !self.env_up && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }
    fn length_tick(&mut self) {
        if self.length_on && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.on = false;
            }
        }
    }
    fn sweep_calc(&mut self) -> u16 {
        let delta = self.shadow >> self.sweep_shift;
        let f = if self.sweep_down { self.shadow.wrapping_sub(delta) } else { self.shadow + delta };
        if f > 2047 {
            self.on = false;
        }
        f
    }
    fn sweep(&mut self) {
        if self.sweep_timer > 0 {
            self.sweep_timer -= 1;
        }
        if self.sweep_timer == 0 {
            self.sweep_timer = if self.sweep_period == 0 { 8 } else { self.sweep_period };
            if self.sweep_on && self.sweep_period != 0 {
                let f = self.sweep_calc();
                if f <= 2047 && self.sweep_shift != 0 {
                    self.freq = f;
                    self.shadow = f;
                    self.sweep_calc();
                }
            }
        }
    }
    fn trigger(&mut self) {
        self.on = self.dac;
        if self.length == 0 {
            self.length = 64;
        }
        self.timer = self.period();
        self.volume = self.env_init;
        self.env_timer = self.env_period;
        self.shadow = self.freq;
        self.sweep_timer = if self.sweep_period == 0 { 8 } else { self.sweep_period };
        self.sweep_on = self.sweep_period != 0 || self.sweep_shift != 0;
        if self.sweep_shift != 0 {
            self.sweep_calc();
        }
    }
}

#[derive(Clone, Default)]
struct Wave {
    on: bool,
    dac: bool,
    freq: u16,
    timer: i32,
    pos: u8,
    length: u16,
    length_on: bool,
    shift: u8,
    ram: [u8; 16],
}

impl Wave {
    fn step(&mut self, cycles: i32) {
        self.timer -= cycles;
        while self.timer <= 0 {
            self.timer += ((2048 - self.freq as i32) * 2).max(2);
            self.pos = (self.pos + 1) & 31;
        }
    }
    fn output(&self) -> u8 {
        if !self.on || !self.dac || self.shift == 0 {
            return 0;
        }
        let byte = self.ram[(self.pos / 2) as usize];
        let sample = if self.pos & 1 == 0 { byte >> 4 } else { byte & 0x0F };
        sample >> (self.shift - 1)
    }
}

#[derive(Clone, Default)]
struct Noise {
    on: bool,
    dac: bool,
    timer: i32,
    lfsr: u16,
    shift: u8,
    narrow: bool,
    divisor: u8,
    length: u16,
    length_on: bool,
    volume: u8,
    env_init: u8,
    env_up: bool,
    env_period: u8,
    env_timer: u8,
}

impl Noise {
    fn period(&self) -> i32 {
        let d = if self.divisor == 0 { 8 } else { self.divisor as i32 * 16 };
        d << self.shift
    }
    fn step(&mut self, cycles: i32) {
        self.timer -= cycles;
        while self.timer <= 0 {
            self.timer += self.period().max(8);
            let bit = (self.lfsr ^ (self.lfsr >> 1)) & 1;
            self.lfsr = (self.lfsr >> 1) | (bit << 14);
            if self.narrow {
                self.lfsr = (self.lfsr & !0x40) | (bit << 6);
            }
        }
    }
    fn output(&self) -> u8 {
        if self.on && self.dac && self.lfsr & 1 == 0 {
            self.volume
        } else {
            0
        }
    }
}

#[derive(Clone)]
pub struct Apu {
    power: bool,
    ch1: Square,
    ch2: Square,
    ch3: Wave,
    ch4: Noise,
    nr50: u8,
    nr51: u8,
    /// Registres tels qu'écrits (relecture, avec les bits toujours à 1).
    regs: [u8; 0x30],
    seq_timer: i32,
    seq_step: u8,
    /// Échantillons produits (gauche, droite entrelacés), lus par l'application.
    pub samples: Vec<i16>,
    sample_acc: u64,
    /// Sorties cumulées depuis le dernier échantillon (gauche, droite, cycles) : l'échantillon est leur moyenne, pas
    /// la sortie d'un seul instant (sons aigus sans repliement).
    acc: [i64; 3],
    /// Composante continue de la sortie (× 65536) : retirée, comme par le condensateur de sortie de la console.
    dc: [i64; 2],
}

impl Apu {
    pub fn new() -> Apu {
        Apu {
            power: true,
            ch1: Square::default(),
            ch2: Square::default(),
            ch3: Wave::default(),
            ch4: Noise { lfsr: 0x7FFF, ..Default::default() },
            nr50: 0x77,
            nr51: 0xF3,
            regs: [0; 0x30],
            seq_timer: 8192,
            seq_step: 0,
            samples: Vec::with_capacity(4096),
            sample_acc: 0,
            acc: [0; 3],
            dc: [0; 2],
        }
    }

    pub fn read(&self, addr: u16) -> u8 {
        const OR: [u8; 0x30] = [
            0x80, 0x3F, 0x00, 0xFF, 0xBF, 0xFF, 0x3F, 0x00, 0xFF, 0xBF, 0x7F, 0xFF, 0x9F, 0xFF, 0xBF, 0xFF, 0xFF, 0x00, 0x00,
            0xBF, 0x00, 0x00, 0x70, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0,
        ];
        let i = (addr - 0xFF10) as usize;
        match addr {
            0xFF26 => {
                0x70 | ((self.power as u8) << 7)
                    | (self.ch1.on as u8)
                    | ((self.ch2.on as u8) << 1)
                    | ((self.ch3.on as u8) << 2)
                    | ((self.ch4.on as u8) << 3)
            }
            0xFF30..=0xFF3F => self.ch3.ram[i - 0x20],
            _ => self.regs[i] | OR[i],
        }
    }

    pub fn write(&mut self, addr: u16, v: u8) {
        let i = (addr - 0xFF10) as usize;
        if addr >= 0xFF30 {
            self.ch3.ram[i - 0x20] = v;
            return;
        }
        if addr == 0xFF26 {
            let on = v & 0x80 != 0;
            if !on && self.power {
                let ram = self.ch3.ram;
                *self = Apu { power: false, samples: std::mem::take(&mut self.samples), sample_acc: self.sample_acc, acc: self.acc, dc: self.dc, ..Apu::new() };
                self.ch3.ram = ram;
            }
            self.power = on;
            return;
        }
        if !self.power {
            return;
        }
        self.regs[i] = v;
        match addr {
            0xFF10 => {
                self.ch1.sweep_period = (v >> 4) & 7;
                self.ch1.sweep_down = v & 8 != 0;
                self.ch1.sweep_shift = v & 7;
            }
            0xFF11 => {
                self.ch1.duty = v >> 6;
                self.ch1.length = 64 - (v & 0x3F) as u16;
            }
            0xFF12 => Self::envelope_reg(&mut self.ch1, v),
            0xFF13 => self.ch1.freq = (self.ch1.freq & 0x700) | v as u16,
            0xFF14 => {
                self.ch1.freq = (self.ch1.freq & 0xFF) | (((v & 7) as u16) << 8);
                self.ch1.length_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    self.ch1.trigger();
                }
            }
            0xFF16 => {
                self.ch2.duty = v >> 6;
                self.ch2.length = 64 - (v & 0x3F) as u16;
            }
            0xFF17 => Self::envelope_reg(&mut self.ch2, v),
            0xFF18 => self.ch2.freq = (self.ch2.freq & 0x700) | v as u16,
            0xFF19 => {
                self.ch2.freq = (self.ch2.freq & 0xFF) | (((v & 7) as u16) << 8);
                self.ch2.length_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    self.ch2.trigger();
                }
            }
            0xFF1A => {
                self.ch3.dac = v & 0x80 != 0;
                if !self.ch3.dac {
                    self.ch3.on = false;
                }
            }
            0xFF1B => self.ch3.length = 256 - v as u16,
            0xFF1C => self.ch3.shift = (v >> 5) & 3,
            0xFF1D => self.ch3.freq = (self.ch3.freq & 0x700) | v as u16,
            0xFF1E => {
                self.ch3.freq = (self.ch3.freq & 0xFF) | (((v & 7) as u16) << 8);
                self.ch3.length_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    self.ch3.on = self.ch3.dac;
                    if self.ch3.length == 0 {
                        self.ch3.length = 256;
                    }
                    self.ch3.timer = (2048 - self.ch3.freq as i32) * 2;
                    self.ch3.pos = 0;
                }
            }
            0xFF20 => self.ch4.length = 64 - (v & 0x3F) as u16,
            0xFF21 => {
                self.ch4.env_init = v >> 4;
                self.ch4.env_up = v & 8 != 0;
                self.ch4.env_period = v & 7;
                self.ch4.dac = v & 0xF8 != 0;
                if !self.ch4.dac {
                    self.ch4.on = false;
                }
            }
            0xFF22 => {
                self.ch4.shift = v >> 4;
                self.ch4.narrow = v & 8 != 0;
                self.ch4.divisor = v & 7;
            }
            0xFF23 => {
                self.ch4.length_on = v & 0x40 != 0;
                if v & 0x80 != 0 {
                    let n = &mut self.ch4;
                    n.on = n.dac;
                    if n.length == 0 {
                        n.length = 64;
                    }
                    n.timer = n.period();
                    n.lfsr = 0x7FFF;
                    n.volume = n.env_init;
                    n.env_timer = n.env_period;
                }
            }
            0xFF24 => self.nr50 = v,
            0xFF25 => self.nr51 = v,
            _ => {}
        }
    }

    fn envelope_reg(ch: &mut Square, v: u8) {
        ch.env_init = v >> 4;
        ch.env_up = v & 8 != 0;
        ch.env_period = v & 7;
        ch.dac = v & 0xF8 != 0;
        if !ch.dac {
            ch.on = false;
        }
    }

    fn sequencer(&mut self) {
        let step = self.seq_step;
        self.seq_step = (step + 1) & 7;
        if step % 2 == 0 {
            self.ch1.length_tick();
            self.ch2.length_tick();
            if self.ch3.length_on && self.ch3.length > 0 {
                self.ch3.length -= 1;
                if self.ch3.length == 0 {
                    self.ch3.on = false;
                }
            }
            if self.ch4.length_on && self.ch4.length > 0 {
                self.ch4.length -= 1;
                if self.ch4.length == 0 {
                    self.ch4.on = false;
                }
            }
        }
        if step == 2 || step == 6 {
            self.ch1.sweep();
        }
        if step == 7 {
            self.ch1.envelope();
            self.ch2.envelope();
            let n = &mut self.ch4;
            if n.env_period != 0 {
                if n.env_timer > 0 {
                    n.env_timer -= 1;
                }
                if n.env_timer == 0 {
                    n.env_timer = n.env_period;
                    if n.env_up && n.volume < 15 {
                        n.volume += 1;
                    } else if !n.env_up && n.volume > 0 {
                        n.volume -= 1;
                    }
                }
            }
        }
    }

    /// Avance de `dots` cycles à 4,19 MHz (vitesse normale), en produisant les échantillons de la période.
    pub fn tick(&mut self, dots: u32) {
        let mut left = dots as i32;
        while left > 0 {
            // Pas jusqu'au prochain échantillon ou au prochain pas du séquenceur.
            let to_sample = ((CLOCK - self.sample_acc % CLOCK).div_ceil(SAMPLE_RATE as u64)) as i32;
            let step = left.min(self.seq_timer).min(to_sample.max(1));
            if self.power {
                self.ch1.step(step);
                self.ch2.step(step);
                self.ch3.step(step);
                self.ch4.step(step);
            }
            let (l, r) = self.level();
            self.acc[0] += l as i64 * step as i64;
            self.acc[1] += r as i64 * step as i64;
            self.acc[2] += step as i64;
            left -= step;
            self.seq_timer -= step;
            if self.seq_timer <= 0 {
                self.seq_timer += 8192;
                if self.power {
                    self.sequencer();
                }
            }
            let before = self.sample_acc / CLOCK;
            self.sample_acc += step as u64 * SAMPLE_RATE as u64;
            if self.sample_acc / CLOCK != before {
                self.mix();
            }
        }
    }

    fn mix(&mut self) {
        let [l, r, n] = std::mem::take(&mut self.acc);
        if self.samples.len() >= 48_000 || n == 0 {
            return; // personne ne lit : pas d'accumulation sans fin
        }
        for (k, v) in [l, r].into_iter().enumerate() {
            let v = v / n;
            self.dc[k] += ((v << 16) - self.dc[k]) >> 11;
            self.samples.push((v - (self.dc[k] >> 16)).clamp(-32768, 32767) as i16);
        }
    }

    /// Niveau de sortie de l'instant (gauche, droite) : environ 16 000 au plus.
    fn level(&self) -> (i32, i32) {
        let outs = [self.ch1.output(), self.ch2.output(), self.ch3.output(), self.ch4.output()];
        let (mut l, mut r) = (0i32, 0i32);
        for (k, &o) in outs.iter().enumerate() {
            if self.nr51 & (0x10 << k) != 0 {
                l += o as i32;
            }
            if self.nr51 & (1 << k) != 0 {
                r += o as i32;
            }
        }
        let lv = ((self.nr50 >> 4) & 7) as i32 + 1;
        let rv = (self.nr50 & 7) as i32 + 1;
        // 4 voies × 15 × 8 = 480 au plus : environ 16 000 en sortie.
        (l * lv * 34, r * rv * 34)
    }
}

impl Default for Apu {
    fn default() -> Self {
        Apu::new()
    }
}
