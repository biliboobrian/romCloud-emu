//! Son de la NES (2A03) : deux carrés, triangle, bruit, échantillons (DMC), compteur de trame.

const LENGTHS: [u8; 32] = [10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22, 192, 24, 72, 26, 16, 28, 32, 30];
const DUTY: [u8; 4] = [0b0000_0010, 0b0000_0110, 0b0001_1110, 0b1111_1001];
const NOISE: [u16; 16] = [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068];
const DMC: [u16; 16] = [428, 380, 340, 320, 286, 254, 226, 214, 190, 160, 142, 128, 106, 84, 72, 54];

#[derive(Clone, Default)]
struct Voice {
    r: [u8; 4],
    period: u16,
    timer: u16,
    step: u8,
    length: u8,
    env: u8,
    env_div: u8,
    env_start: bool,
    sweep_div: u8,
    sweep_reload: bool,
    linear: u8,
    linear_reload: bool,
}

impl Voice {
    fn halt(&self) -> bool {
        self.r[0] & 0x20 != 0
    }
    fn volume(&self) -> u8 {
        if self.r[0] & 0x10 != 0 {
            self.r[0] & 15
        } else {
            self.env
        }
    }
    fn envelope(&mut self) {
        if self.env_start {
            self.env_start = false;
            self.env = 15;
            self.env_div = self.r[0] & 15;
        } else if self.env_div > 0 {
            self.env_div -= 1;
        } else {
            self.env_div = self.r[0] & 15;
            if self.env > 0 {
                self.env -= 1;
            } else if self.halt() {
                self.env = 15;
            }
        }
    }
    fn sweep_target(&self, first: bool) -> u16 {
        let d = self.period >> (self.r[1] & 7);
        if self.r[1] & 8 != 0 {
            self.period.saturating_sub(d + first as u16)
        } else {
            self.period + d
        }
    }
    fn sweep(&mut self, first: bool) {
        let target = self.sweep_target(first);
        if self.sweep_div == 0 && self.r[1] & 0x80 != 0 && self.r[1] & 7 != 0 && self.period >= 8 && target <= 0x7FF {
            self.period = target;
        }
        if self.sweep_div == 0 || self.sweep_reload {
            self.sweep_div = (self.r[1] >> 4) & 7;
            self.sweep_reload = false;
        } else {
            self.sweep_div -= 1;
        }
    }
    fn square(&self, first: bool) -> u8 {
        let muted = self.period < 8 || self.sweep_target(first) > 0x7FF;
        if self.length == 0 || muted || DUTY[(self.r[0] >> 6) as usize] >> self.step & 1 == 0 {
            0
        } else {
            self.volume()
        }
    }
}

#[derive(Clone)]
pub struct Apu {
    v: [Voice; 4],
    enabled: u8,
    lfsr: u16,
    odd: bool,
    frame_cycle: u32,
    five: bool,
    irq_off: bool,
    pub frame_irq: bool,
    // DMC
    dmc_ctrl: u8,
    dmc_out: u8,
    dmc_start: u8,
    dmc_len: u8,
    dmc_addr: u16,
    dmc_left: u16,
    dmc_timer: u16,
    dmc_shift: u8,
    dmc_bits: u8,
    dmc_buffer: Option<u8>,
    pub dmc_irq: bool,
    frac: f64,
    acc: f64,
    n: f64,
    hp: f64,
    /// Niveaux des voies à la dernière mesure, et sortie correspondante.
    levels: (u8, u8, u8, u8),
    level: f64,
    pub out: Vec<i16>,
}

impl Apu {
    pub fn new() -> Apu {
        Apu {
            v: Default::default(),
            enabled: 0,
            lfsr: 1,
            odd: false,
            frame_cycle: 0,
            five: false,
            irq_off: false,
            frame_irq: false,
            dmc_ctrl: 0,
            dmc_out: 0,
            dmc_start: 0,
            dmc_len: 0,
            dmc_addr: 0xC000,
            dmc_left: 0,
            dmc_timer: 428,
            dmc_shift: 0,
            dmc_bits: 8,
            dmc_buffer: None,
            dmc_irq: false,
            frac: 0.0,
            acc: 0.0,
            n: 0.0,
            hp: 0.0,
            levels: (0, 0, 0, 0),
            level: 0.0,
            out: Vec::new(),
        }
    }

    pub fn read_status(&mut self) -> u8 {
        let mut s = 0;
        for i in 0..4 {
            s |= ((self.v[i].length > 0) as u8) << i;
        }
        s |= ((self.dmc_left > 0) as u8) << 4 | (self.frame_irq as u8) << 6 | (self.dmc_irq as u8) << 7;
        self.frame_irq = false;
        s
    }

    pub fn write(&mut self, a: u16, d: u8) {
        let r = (a & 31) as usize;
        match r {
            0..=15 => {
                let (i, k) = (r >> 2, r & 3);
                let on = self.enabled >> i & 1 != 0;
                let v = &mut self.v[i];
                v.r[k] = d;
                match k {
                    1 => v.sweep_reload = true,
                    2 => v.period = (v.period & 0x700) | d as u16,
                    3 => {
                        v.period = (v.period & 0xFF) | (d as u16 & 7) << 8;
                        if on {
                            v.length = LENGTHS[(d >> 3) as usize];
                        }
                        v.env_start = true;
                        v.linear_reload = true;
                        if i < 2 {
                            v.step = 0;
                        }
                    }
                    _ => {}
                }
            }
            0x10 => {
                self.dmc_ctrl = d;
                if d & 0x80 == 0 {
                    self.dmc_irq = false;
                }
            }
            0x11 => self.dmc_out = d & 0x7F,
            0x12 => self.dmc_start = d,
            0x13 => self.dmc_len = d,
            0x15 => {
                self.enabled = d;
                for i in 0..4 {
                    if d >> i & 1 == 0 {
                        self.v[i].length = 0;
                    }
                }
                self.dmc_irq = false;
                if d & 0x10 == 0 {
                    self.dmc_left = 0;
                } else if self.dmc_left == 0 {
                    self.dmc_restart();
                }
            }
            0x17 => {
                self.five = d & 0x80 != 0;
                self.irq_off = d & 0x40 != 0;
                if self.irq_off {
                    self.frame_irq = false;
                }
                self.frame_cycle = 0;
                if self.five {
                    self.quarter();
                    self.half();
                }
            }
            _ => {}
        }
    }

    fn dmc_restart(&mut self) {
        self.dmc_addr = 0xC000 + self.dmc_start as u16 * 64;
        self.dmc_left = self.dmc_len as u16 * 16 + 1;
    }

    fn quarter(&mut self) {
        for i in [0, 1, 3] {
            self.v[i].envelope();
        }
        let t = &mut self.v[2];
        if t.linear_reload {
            t.linear = t.r[0] & 0x7F;
        } else {
            t.linear = t.linear.saturating_sub(1);
        }
        if t.r[0] & 0x80 == 0 {
            t.linear_reload = false;
        }
    }

    fn half(&mut self) {
        for i in 0..4 {
            let halt = if i == 2 { self.v[2].r[0] & 0x80 != 0 } else { self.v[i].halt() };
            if !halt {
                self.v[i].length = self.v[i].length.saturating_sub(1);
            }
        }
        self.v[0].sweep(true);
        self.v[1].sweep(false);
    }

    /// Un cycle du processeur ; `read` : mémoire du programme (échantillons).
    pub fn clock(&mut self, read: impl FnOnce(u16) -> u8) {
        self.frame_cycle += 1;
        match self.frame_cycle {
            7457 | 22371 => self.quarter(),
            14913 => {
                self.quarter();
                self.half();
            }
            29829 if !self.five => {
                self.quarter();
                self.half();
                self.frame_irq |= !self.irq_off;
                self.frame_cycle = 0;
            }
            37281 => {
                self.quarter();
                self.half();
                self.frame_cycle = 0;
            }
            _ => {}
        }
        self.odd = !self.odd;
        if self.odd {
            for v in &mut self.v[..2] {
                if v.timer == 0 {
                    v.timer = v.period;
                    v.step = (v.step + 1) & 7;
                } else {
                    v.timer -= 1;
                }
            }
        }
        let t = &mut self.v[2];
        if t.timer == 0 {
            t.timer = t.period;
            // Période trop courte : inaudible, la sortie reste en place.
            if t.length > 0 && t.linear > 0 && t.period > 1 {
                t.step = (t.step + 1) & 31;
            }
        } else {
            t.timer -= 1;
        }
        let nz = &mut self.v[3];
        if nz.timer == 0 {
            nz.timer = NOISE[(nz.r[2] & 15) as usize] - 1;
            let fb = (self.lfsr ^ (self.lfsr >> if nz.r[2] & 0x80 != 0 { 6 } else { 1 })) & 1;
            self.lfsr = self.lfsr >> 1 | fb << 14;
        } else {
            nz.timer -= 1;
        }
        if self.dmc_buffer.is_none() && self.dmc_left > 0 {
            self.dmc_buffer = Some(read(self.dmc_addr));
            self.dmc_addr = if self.dmc_addr == 0xFFFF { 0x8000 } else { self.dmc_addr + 1 };
            self.dmc_left -= 1;
            if self.dmc_left == 0 {
                if self.dmc_ctrl & 0x40 != 0 {
                    self.dmc_restart();
                } else {
                    self.dmc_irq |= self.dmc_ctrl & 0x80 != 0;
                }
            }
        }
        self.dmc_timer -= 1;
        if self.dmc_timer == 0 {
            self.dmc_timer = DMC[(self.dmc_ctrl & 15) as usize];
            if self.dmc_bits != 0 {
                if self.dmc_shift & 1 != 0 {
                    if self.dmc_out <= 125 {
                        self.dmc_out += 2;
                    }
                } else if self.dmc_out >= 2 {
                    self.dmc_out -= 2;
                }
                self.dmc_shift >>= 1;
                self.dmc_bits -= 1;
            }
            if self.dmc_bits == 0 {
                if let Some(b) = self.dmc_buffer.take() {
                    self.dmc_shift = b;
                    self.dmc_bits = 8;
                }
            }
        }
        self.mix();
    }

    fn mix(&mut self) {
        let s = self.v[2].step;
        let tri = if s < 16 { 15 - s } else { s - 16 };
        let noise = if self.v[3].length == 0 || self.lfsr & 1 != 0 { 0 } else { self.v[3].volume() };
        let levels = (self.v[0].square(true) + self.v[1].square(false), tri, noise, self.dmc_out);
        if levels != self.levels {
            self.levels = levels;
            let mut o = 0.0;
            if levels.0 > 0 {
                o += 95.88 / (8128.0 / levels.0 as f64 + 100.0);
            }
            let tnd = tri as f64 / 8227.0 + noise as f64 / 12241.0 + self.dmc_out as f64 / 22638.0;
            if tnd > 0.0 {
                o += 159.79 / (1.0 / tnd + 100.0);
            }
            self.level = o;
        }
        self.acc += self.level;
        self.n += 1.0;
        self.frac += 44_100.0 / super::CLOCK;
        if self.frac >= 1.0 {
            self.frac -= 1.0;
            let v = self.acc / self.n;
            self.acc = 0.0;
            self.n = 0.0;
            // Composante continue retirée, comme par la sortie de la console.
            self.hp += (v - self.hp) * 0.002;
            let x = ((v - self.hp) * 30_000.0).clamp(-32768.0, 32767.0) as i16;
            self.out.extend([x, x]);
        }
    }
}
