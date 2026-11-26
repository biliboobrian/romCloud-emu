//! DSP du son de la Super Nintendo : 8 voix d'échantillons compressés (BRR) lus dans la mémoire du SPC700,
//! hauteur (et modulation par la voix précédente), enveloppes ADSR et GAIN, bruit, écho (tampon en mémoire,
//! filtre à 8 coefficients, réinjection), volumes. 32 000 échantillons stéréo par seconde.
//! Interpolation linéaire entre les échantillons (la console emploie une gaussienne).
pub const SAMPLE_RATE: u32 = 32_000;

/// Périodes des taux d'enveloppe et du bruit (en échantillons) ; 0 : jamais.
const RATES: [u32; 32] = [0, 2048, 1536, 1280, 1024, 768, 640, 512, 384, 320, 256, 192, 160, 128, 96, 80, 64, 48, 40, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1];

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Env {
    #[default]
    Release,
    Attack,
    Decay,
    Sustain,
}

#[derive(Clone, Default)]
struct Voice {
    on: bool,
    addr: u16,
    pos: u32,
    /// Échantillons du bloc BRR courant (16) et les deux derniers du bloc précédent (filtres).
    buf: [i32; 16],
    prev: [i32; 2],
    block_header: u8,
    env: i32,
    stage: Env,
    env_counter: u32,
    out: i32,
    key_delay: u8,
}

#[derive(Clone)]
pub struct Dsp {
    pub regs: [u8; 128],
    voices: [Voice; 8],
    noise: i32,
    noise_counter: u32,
    echo_pos: usize,
    echo_hist: [[i32; 8]; 2],
    echo_hist_pos: usize,
    /// Échantillons produits (stéréo entrelacée, 32 kHz).
    pub samples: Vec<i16>,
    cycles: u32,
}

fn clamp16(v: i32) -> i32 {
    v.clamp(-32768, 32767)
}

impl Dsp {
    pub fn new() -> Dsp {
        let mut d = Dsp {
            regs: [0; 128],
            voices: Default::default(),
            noise: 0x4000,
            noise_counter: 0,
            echo_pos: 0,
            echo_hist: [[0; 8]; 2],
            echo_hist_pos: 0,
            samples: Vec::with_capacity(4096),
            cycles: 0,
        };
        d.regs[0x6C] = 0xE0;
        d
    }

    pub fn read(&self, r: u8) -> u8 {
        self.regs[r as usize]
    }

    pub fn write(&mut self, r: u8, v: u8) {
        match r {
            0x7C => self.regs[0x7C] = 0, // ENDX : effacé à l'écriture
            0x4C => {
                self.regs[0x4C] = v;
                for i in 0..8 {
                    if v & (1 << i) != 0 {
                        self.voices[i].key_delay = 5;
                        self.regs[0x7C] &= !(1 << i);
                    }
                }
            }
            _ => self.regs[r as usize] = v,
        }
    }

    #[inline]
    fn vreg(&self, v: usize, r: usize) -> u8 {
        self.regs[(v << 4) | r]
    }

    /// Avance de `cycles` du SPC700 (1,024 MHz) : un échantillon toutes les 32 périodes.
    pub fn tick(&mut self, cycles: u32, ram: &mut [u8]) {
        self.cycles += cycles;
        while self.cycles >= 32 {
            self.cycles -= 32;
            self.sample(ram);
        }
    }

    /// Décode le bloc BRR à l'adresse de la voix.
    fn decode_block(&mut self, v: usize, ram: &[u8]) {
        let voice = &mut self.voices[v];
        let a = voice.addr as usize;
        let header = ram[a];
        voice.block_header = header;
        let shift = (header >> 4) as i32;
        let filter = (header >> 2) & 3;
        let (mut p1, mut p2) = (voice.prev[0], voice.prev[1]);
        for i in 0..16 {
            let byte = ram[(a + 1 + i / 2) & 0xFFFF];
            let nib = if i & 1 == 0 { byte >> 4 } else { byte & 0x0F };
            let mut s = ((nib as i32) << 28) >> 28;
            s = if shift <= 12 { (s << shift) >> 1 } else if s < 0 { -2048 } else { 0 };
            s += match filter {
                0 => 0,
                1 => p1 + ((-p1) >> 4),
                2 => (p1 << 1) + ((-p1 * 3) >> 5) - p2 + (p2 >> 4),
                _ => (p1 << 1) + ((-p1 * 13) >> 6) - p2 + ((p2 * 3) >> 4),
            };
            s = clamp16(s);
            s = ((s << 1) as i16 as i32) >> 1;
            voice.buf[i] = s;
            p2 = p1;
            p1 = s;
        }
        voice.prev = [p1, p2];
    }

    fn key_on(&mut self, v: usize, ram: &[u8]) {
        let dir = (self.regs[0x5D] as usize) << 8;
        let srcn = self.vreg(v, 4) as usize;
        let e = (dir + srcn * 4) & 0xFFFF;
        let start = ram[e] as u16 | ((ram[(e + 1) & 0xFFFF] as u16) << 8);
        let voice = &mut self.voices[v];
        voice.addr = start;
        voice.pos = 0;
        voice.prev = [0, 0];
        voice.env = 0;
        voice.stage = Env::Attack;
        voice.env_counter = 0;
        voice.on = true;
        self.decode_block(v, ram);
    }

    fn envelope(&mut self, v: usize) {
        let adsr1 = self.vreg(v, 5);
        let adsr2 = self.vreg(v, 6);
        let gain = self.vreg(v, 7);
        let voice = &mut self.voices[v];
        if voice.stage == Env::Release {
            voice.env -= 8;
            if voice.env <= 0 {
                voice.env = 0;
                voice.on = false;
            }
            return;
        }
        let rate;
        let mut env = voice.env;
        if adsr1 & 0x80 != 0 {
            match voice.stage {
                Env::Attack => {
                    rate = ((adsr1 & 0x0F) as usize) * 2 + 1;
                    if Self::due(voice, rate) {
                        env += if rate == 31 { 1024 } else { 32 };
                    }
                    if env >= 0x7E0 {
                        voice.stage = Env::Decay;
                    }
                }
                Env::Decay => {
                    rate = (((adsr1 >> 4) & 7) as usize) * 2 + 16;
                    if Self::due(voice, rate) {
                        env -= ((env - 1) >> 8) + 1;
                    }
                    if (env >> 8) as u8 <= adsr2 >> 5 {
                        voice.stage = Env::Sustain;
                    }
                }
                _ => {
                    rate = (adsr2 & 0x1F) as usize;
                    if Self::due(voice, rate) {
                        env -= ((env - 1) >> 8) + 1;
                    }
                }
            }
        } else if gain & 0x80 == 0 {
            env = ((gain & 0x7F) as i32) << 4;
        } else {
            rate = (gain & 0x1F) as usize;
            if Self::due(voice, rate) {
                env += match (gain >> 5) & 3 {
                    0 => -32,
                    1 => -(((env - 1) >> 8) + 1),
                    2 => 32,
                    _ => {
                        if env < 0x600 {
                            32
                        } else {
                            8
                        }
                    }
                };
            }
        }
        voice.env = env.clamp(0, 0x7FF);
    }

    fn due(voice: &mut Voice, rate: usize) -> bool {
        let period = RATES[rate & 31];
        if period == 0 {
            return false;
        }
        voice.env_counter += 1;
        if voice.env_counter >= period {
            voice.env_counter = 0;
            true
        } else {
            false
        }
    }

    fn sample(&mut self, ram: &mut [u8]) {
        let flg = self.regs[0x6C];
        if flg & 0x80 != 0 {
            for v in &mut self.voices {
                v.on = false;
                v.env = 0;
                v.stage = Env::Release;
            }
        }
        // Bruit
        let nrate = RATES[(flg & 0x1F) as usize];
        if nrate != 0 {
            self.noise_counter += 1;
            if self.noise_counter >= nrate {
                self.noise_counter = 0;
                let fb = (self.noise ^ (self.noise >> 1)) & 1;
                self.noise = (self.noise >> 1) | (fb << 14);
            }
        }
        // KOFF
        let koff = self.regs[0x5C];
        let (mut main_l, mut main_r, mut echo_l, mut echo_r) = (0i32, 0i32, 0i32, 0i32);
        let mut prev_out = 0;
        for v in 0..8 {
            if self.voices[v].key_delay > 0 {
                self.voices[v].key_delay -= 1;
                if self.voices[v].key_delay == 0 {
                    self.key_on(v, ram);
                }
            }
            if koff & (1 << v) != 0 && self.voices[v].stage != Env::Release {
                self.voices[v].stage = Env::Release;
            }
            if !self.voices[v].on {
                self.voices[v].out = 0;
                self.regs[(v << 4) | 8] = 0;
                self.regs[(v << 4) | 9] = 0;
                prev_out = 0;
                continue;
            }
            self.envelope(v);
            let mut pitch = (self.vreg(v, 2) as i32 | ((self.vreg(v, 3) as i32 & 0x3F) << 8)) as i32;
            if v > 0 && self.regs[0x2D] & (1 << v) != 0 {
                pitch += ((prev_out >> 5) * pitch) >> 10;
                pitch = pitch.clamp(0, 0x3FFF);
            }
            let voice = &self.voices[v];
            let idx = (voice.pos >> 12) as usize;
            let frac = (voice.pos & 0xFFF) as i32;
            let s0 = voice.buf[idx.min(15)];
            let s1 = if idx + 1 < 16 { voice.buf[idx + 1] } else { s0 };
            let mut s = s0 + (((s1 - s0) * frac) >> 12);
            if self.regs[0x3D] & (1 << v) != 0 {
                s = ((self.noise << 1) as i16 as i32) >> 1;
            }
            let out = (s * voice.env) >> 11;
            let vol_l = self.vreg(v, 0) as i8 as i32;
            let vol_r = self.vreg(v, 1) as i8 as i32;
            let l = (out * vol_l) >> 7;
            let r = (out * vol_r) >> 7;
            main_l += l;
            main_r += r;
            if self.regs[0x4D] & (1 << v) != 0 {
                echo_l += l;
                echo_r += r;
            }
            prev_out = out;
            self.regs[(v << 4) | 8] = (voice.env >> 4) as u8;
            self.regs[(v << 4) | 9] = (out >> 7) as u8;
            // Avancée dans l'échantillon, blocs suivants.
            self.voices[v].out = out;
            self.voices[v].pos += pitch as u32;
            while self.voices[v].pos >= 16 << 12 {
                self.voices[v].pos -= 16 << 12;
                let header = self.voices[v].block_header;
                if header & 1 != 0 {
                    self.regs[0x7C] |= 1 << v;
                    if header & 2 != 0 {
                        let dir = (self.regs[0x5D] as usize) << 8;
                        let srcn = self.regs[(v << 4) | 4] as usize;
                        let e = (dir + srcn * 4 + 2) & 0xFFFF;
                        self.voices[v].addr = ram[e] as u16 | ((ram[(e + 1) & 0xFFFF] as u16) << 8);
                    } else {
                        self.voices[v].on = false;
                        self.voices[v].env = 0;
                        self.voices[v].stage = Env::Release;
                        break;
                    }
                } else {
                    self.voices[v].addr = self.voices[v].addr.wrapping_add(9);
                }
                self.decode_block(v, ram);
            }
        }
        // Écho : lecture du tampon, filtre, réinjection.
        let esa = (self.regs[0x6D] as usize) << 8;
        let edl = (self.regs[0x7D] & 0x0F) as usize;
        let len = if edl == 0 { 4 } else { edl * 2048 };
        let a = (esa + self.echo_pos) & 0xFFFF;
        let read16 = |ram: &[u8], a: usize| (ram[a] as u16 | ((ram[(a + 1) & 0xFFFF] as u16) << 8)) as i16 as i32 >> 1;
        let in_l = read16(ram, a);
        let in_r = read16(ram, (a + 2) & 0xFFFF);
        self.echo_hist_pos = (self.echo_hist_pos + 1) & 7;
        self.echo_hist[0][self.echo_hist_pos] = in_l;
        self.echo_hist[1][self.echo_hist_pos] = in_r;
        let mut fir = [0i32; 2];
        for ch in 0..2 {
            for i in 0..8 {
                let coef = self.regs[(i << 4) | 0x0F] as i8 as i32;
                let h = self.echo_hist[ch][(self.echo_hist_pos + 1 + i) & 7];
                fir[ch] += (h * coef) >> 6;
            }
            fir[ch] = clamp16(fir[ch]);
        }
        if flg & 0x20 == 0 {
            let efb = self.regs[0x0D] as i8 as i32;
            let wl = clamp16(echo_l + ((fir[0] * efb) >> 7)) & !1;
            let wr = clamp16(echo_r + ((fir[1] * efb) >> 7)) & !1;
            ram[a] = wl as u8;
            ram[(a + 1) & 0xFFFF] = (wl >> 8) as u8;
            ram[(a + 2) & 0xFFFF] = wr as u8;
            ram[(a + 3) & 0xFFFF] = (wr >> 8) as u8;
        }
        self.echo_pos += 4;
        if self.echo_pos >= len {
            self.echo_pos = 0;
        }
        let mvl = self.regs[0x0C] as i8 as i32;
        let mvr = self.regs[0x1C] as i8 as i32;
        let evl = self.regs[0x2C] as i8 as i32;
        let evr = self.regs[0x3C] as i8 as i32;
        let mut l = clamp16(((main_l * mvl) >> 7) + ((fir[0] * evl) >> 7));
        let mut r = clamp16(((main_r * mvr) >> 7) + ((fir[1] * evr) >> 7));
        if flg & 0x40 != 0 {
            l = 0;
            r = 0;
        }
        if self.samples.len() < 32_000 {
            self.samples.push(l as i16);
            self.samples.push(r as i16);
        }
    }
}

impl Default for Dsp {
    fn default() -> Self {
        Dsp::new()
    }
}
