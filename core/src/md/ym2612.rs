//! Synthétiseur FM (YM2612) : six voies de quatre opérateurs, huit algorithmes, enveloppes, LFO, minuteries
//! A et B, convertisseur de la voie 6 (échantillons). Une sortie par échantillon du circuit (horloge / 1008).
use std::sync::OnceLock;

struct Tables {
    /// −log2(sin) d'un quart d'onde, en 1/256.
    sin: [u16; 256],
    /// 2^(−i/256) sur 11 bits.
    exp: [u16; 256],
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut sin = [0u16; 256];
        let mut exp = [0u16; 256];
        for i in 0..256 {
            let s = (((2 * i + 1) as f64) * std::f64::consts::PI / 1024.0).sin();
            sin[i] = (-s.log2() * 256.0).round() as u16;
            exp[i] = ((2f64.powf(-(i as f64) / 256.0) * 2048.0).round() as u16).min(2047);
        }
        Tables { sin, exp }
    })
}

/// Désaccord (DT) selon le code de touche.
const DT: [[u8; 32]; 4] = [
    [0; 32],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8],
    [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 16, 16, 16],
    [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 22, 22, 22, 22],
];
/// Échantillons par pas du LFO (128 pas par période).
const LFO_PERIOD: [u16; 8] = [108, 77, 71, 67, 62, 44, 8, 5];
const FMS_CENTS: [f32; 8] = [0.0, 3.4, 6.7, 10.0, 14.0, 20.0, 40.0, 80.0];
const AMS_SHIFT: [u8; 4] = [8, 3, 1, 0];
/// Opérateur S1..S4 d'un décalage de registre (+0, +4, +8, +C).
const SLOT_OF: [usize; 4] = [0, 2, 1, 3];

#[derive(Clone, Copy, PartialEq, Default)]
enum Eg {
    Attack,
    Decay,
    Sustain,
    #[default]
    Release,
}

#[derive(Clone, Default)]
struct Op {
    dt: u8,
    mul: u8,
    tl: u8,
    ks: u8,
    ar: u8,
    am: bool,
    d1r: u8,
    d2r: u8,
    sl: u8,
    rr: u8,
    phase: u32,
    env: u16,
    state: Eg,
    key: bool,
}

#[derive(Clone, Default)]
struct Channel {
    fnum: u16,
    block: u8,
    latch: u8,
    fb: u8,
    alg: u8,
    left: bool,
    right: bool,
    ams: u8,
    fms: u8,
    ops: [Op; 4],
    fb_hist: [i32; 2],
}

#[derive(Clone)]
pub struct Ym2612 {
    ch: [Channel; 6],
    addr: [u8; 2],
    ch3_fnum: [u16; 3],
    ch3_block: [u8; 3],
    ch3_latch: u8,
    ch3_mode: u8,
    dac: u8,
    dac_en: bool,
    lfo_en: bool,
    lfo_freq: u8,
    lfo_cnt: u16,
    lfo_step: u8,
    timer_a: u16,
    timer_b: u8,
    ta_cnt: u16,
    tb_cnt: u16,
    tb_sub: u8,
    timer_ctrl: u8,
    status: u8,
    eg_counter: u32,
    eg_sub: u8,
}

fn key_code(fnum: u16, block: u8) -> usize {
    let f11 = (fnum >> 10) & 1;
    let rest = (fnum >> 7) & 7;
    let n3 = if f11 != 0 { (rest != 0) as u16 } else { (rest == 7) as u16 };
    (((block as u16) << 2) | (f11 << 1) | n3) as usize
}

fn eg_inc(rate: u32, idx: u32) -> u16 {
    const LOW: [[u8; 8]; 4] = [[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 1], [0, 1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]];
    const HIGH: [[u8; 8]; 4] = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 1, 1, 1, 2], [1, 2, 1, 2, 1, 2, 1, 2], [1, 2, 2, 2, 1, 2, 2, 2]];
    let (r, i) = ((rate & 3) as usize, idx as usize & 7);
    if rate < 2 {
        0
    } else if rate < 48 {
        LOW[r][i] as u16
    } else if rate >= 60 {
        8
    } else {
        (HIGH[r][i] as u16) << ((rate - 48) / 4)
    }
}

fn op_output(phase: i32, att: u32) -> i32 {
    let t = tables();
    let p = (phase & 0x3FF) as usize;
    let i = if p & 0x100 != 0 { 255 - (p & 0xFF) } else { p & 0xFF };
    let a = t.sin[i] as u32 + (att << 2);
    let v = if a >= 13 * 256 { 0 } else { (((t.exp[(a & 0xFF) as usize] as u32) << 2) >> (a >> 8)) as i32 };
    if p & 0x200 != 0 {
        -v
    } else {
        v
    }
}

impl Ym2612 {
    pub fn new() -> Ym2612 {
        let mut y = Ym2612 {
            ch: Default::default(),
            addr: [0; 2],
            ch3_fnum: [0; 3],
            ch3_block: [0; 3],
            ch3_latch: 0,
            ch3_mode: 0,
            dac: 0x80,
            dac_en: false,
            lfo_en: false,
            lfo_freq: 0,
            lfo_cnt: 0,
            lfo_step: 0,
            timer_a: 0,
            timer_b: 0,
            ta_cnt: 0,
            tb_cnt: 0,
            tb_sub: 0,
            timer_ctrl: 0,
            status: 0,
            eg_counter: 0,
            eg_sub: 0,
        };
        y.reset();
        y
    }

    pub fn reset(&mut self) {
        for c in self.ch.iter_mut() {
            *c = Channel { left: true, right: true, ..Default::default() };
            for o in c.ops.iter_mut() {
                o.env = 0x3FF;
            }
        }
        self.dac_en = false;
        self.timer_ctrl = 0;
        self.status = 0;
        self.lfo_en = false;
    }

    pub fn status(&self) -> u8 {
        self.status
    }

    /// Écriture sur le port 0..3 (adresse / donnée, partie I / II).
    pub fn write(&mut self, port: u8, v: u8) {
        let part = ((port >> 1) & 1) as usize;
        if port & 1 == 0 {
            self.addr[part] = v;
        } else {
            self.data(part, self.addr[part], v);
        }
    }

    fn data(&mut self, part: usize, r: u8, v: u8) {
        if r < 0x30 {
            if part != 0 {
                return;
            }
            match r {
                0x22 => {
                    self.lfo_en = v & 8 != 0;
                    self.lfo_freq = v & 7;
                    if !self.lfo_en {
                        self.lfo_step = 0;
                        self.lfo_cnt = 0;
                    }
                }
                0x24 => self.timer_a = (self.timer_a & 3) | ((v as u16) << 2),
                0x25 => self.timer_a = (self.timer_a & 0x3FC) | (v & 3) as u16,
                0x26 => self.timer_b = v,
                0x27 => {
                    if v & 1 != 0 && self.timer_ctrl & 1 == 0 {
                        self.ta_cnt = self.timer_a;
                    }
                    if v & 2 != 0 && self.timer_ctrl & 2 == 0 {
                        self.tb_cnt = self.timer_b as u16;
                        self.tb_sub = 0;
                    }
                    if v & 0x10 != 0 {
                        self.status &= !1;
                    }
                    if v & 0x20 != 0 {
                        self.status &= !2;
                    }
                    self.timer_ctrl = v & 0x0F;
                    self.ch3_mode = v >> 6;
                }
                0x28 => {
                    let c = (v & 3) as usize;
                    if c == 3 {
                        return;
                    }
                    let ch = c + if v & 4 != 0 { 3 } else { 0 };
                    for s in 0..4 {
                        let on = v & (0x10 << s) != 0;
                        let op = &mut self.ch[ch].ops[s];
                        if on && !op.key {
                            op.phase = 0;
                            op.key = true;
                            if op.ar >= 31 {
                                op.env = 0;
                                op.state = Eg::Decay;
                            } else {
                                op.state = Eg::Attack;
                            }
                        } else if !on && op.key {
                            op.key = false;
                            op.state = Eg::Release;
                        }
                    }
                }
                0x2A => self.dac = v,
                0x2B => self.dac_en = v & 0x80 != 0,
                _ => {}
            }
            return;
        }
        let c = (r & 3) as usize;
        if c == 3 {
            return;
        }
        let ch = c + part * 3;
        if r < 0xA0 {
            let op = &mut self.ch[ch].ops[SLOT_OF[((r >> 2) & 3) as usize]];
            match r & 0xF0 {
                0x30 => {
                    op.dt = (v >> 4) & 7;
                    op.mul = v & 15;
                }
                0x40 => op.tl = v & 0x7F,
                0x50 => {
                    op.ks = v >> 6;
                    op.ar = v & 31;
                }
                0x60 => {
                    op.am = v & 0x80 != 0;
                    op.d1r = v & 31;
                }
                0x70 => op.d2r = v & 31,
                0x80 => {
                    op.sl = v >> 4;
                    op.rr = v & 15;
                }
                _ => {} // SSG-EG : non géré
            }
            return;
        }
        match r & 0xFC {
            0xA0 => {
                let chn = &mut self.ch[ch];
                chn.fnum = (((chn.latch & 7) as u16) << 8) | v as u16;
                chn.block = (chn.latch >> 3) & 7;
            }
            0xA4 => self.ch[ch].latch = v,
            0xA8 if part == 0 => {
                self.ch3_fnum[c] = (((self.ch3_latch & 7) as u16) << 8) | v as u16;
                self.ch3_block[c] = (self.ch3_latch >> 3) & 7;
            }
            0xAC if part == 0 => self.ch3_latch = v,
            0xB0 => {
                self.ch[ch].fb = (v >> 3) & 7;
                self.ch[ch].alg = v & 7;
            }
            0xB4 => {
                let chn = &mut self.ch[ch];
                chn.left = v & 0x80 != 0;
                chn.right = v & 0x40 != 0;
                chn.ams = (v >> 4) & 3;
                chn.fms = v & 7;
            }
            _ => {}
        }
    }

    fn tick_timers(&mut self) {
        if self.timer_ctrl & 1 != 0 {
            self.ta_cnt += 1;
            if self.ta_cnt >= 1024 {
                self.ta_cnt = self.timer_a;
                if self.timer_ctrl & 4 != 0 {
                    self.status |= 1;
                }
            }
        }
        if self.timer_ctrl & 2 != 0 {
            self.tb_sub += 1;
            if self.tb_sub >= 16 {
                self.tb_sub = 0;
                self.tb_cnt += 1;
                if self.tb_cnt >= 256 {
                    self.tb_cnt = self.timer_b as u16;
                    if self.timer_ctrl & 8 != 0 {
                        self.status |= 2;
                    }
                }
            }
        }
    }

    fn envelopes(&mut self) {
        self.eg_counter = (self.eg_counter + 1) & 0xFFF;
        if self.eg_counter == 0 {
            self.eg_counter = 1;
        }
        let counter = self.eg_counter;
        for c in 0..6 {
            let kc = key_code(self.ch[c].fnum, self.ch[c].block);
            for s in 0..4 {
                let op = &mut self.ch[c].ops[s];
                let ksv = (kc >> (3 - op.ks)) as u32;
                let base = match op.state {
                    Eg::Attack => op.ar as u32 * 2,
                    Eg::Decay => op.d1r as u32 * 2,
                    Eg::Sustain => op.d2r as u32 * 2,
                    Eg::Release => op.rr as u32 * 4 + 2,
                };
                let rate = if base == 0 { 0 } else { (base + ksv).min(63) };
                let shift = if rate < 48 { 11 - rate / 4 } else { 0 };
                if counter & ((1 << shift) - 1) != 0 {
                    continue;
                }
                let inc = eg_inc(rate, counter >> shift);
                match op.state {
                    Eg::Attack => {
                        if rate >= 62 {
                            op.env = 0;
                        } else if inc > 0 {
                            let e = op.env as i32;
                            op.env = (e + (((-e - 1) * inc as i32) >> 4)).max(0) as u16;
                        }
                        if op.env == 0 {
                            op.state = Eg::Decay;
                        }
                    }
                    Eg::Decay => {
                        op.env = (op.env + inc).min(0x3FF);
                        let sl = if op.sl == 15 { 0x3E0 } else { (op.sl as u16) << 5 };
                        if op.env >= sl {
                            op.state = Eg::Sustain;
                        }
                    }
                    Eg::Sustain | Eg::Release => op.env = (op.env + inc).min(0x3FF),
                }
            }
        }
    }

    /// Un échantillon stéréo (chaque voie sur 14 bits signés, somme des six voies).
    pub fn sample(&mut self) -> (i32, i32) {
        self.tick_timers();
        if self.lfo_en {
            self.lfo_cnt += 1;
            if self.lfo_cnt >= LFO_PERIOD[self.lfo_freq as usize] {
                self.lfo_cnt = 0;
                self.lfo_step = (self.lfo_step + 1) & 127;
            }
        }
        self.eg_sub += 1;
        if self.eg_sub >= 3 {
            self.eg_sub = 0;
            self.envelopes();
        }
        let am_tri = if self.lfo_step < 64 { self.lfo_step as u32 * 2 } else { (127 - self.lfo_step as u32) * 2 };
        // Vibrato : triangle de −1 à 1.
        let s = self.lfo_step as i32;
        let pm_wave = match s {
            0..=31 => s as f32 / 32.0,
            32..=95 => (64 - s) as f32 / 32.0,
            _ => (s - 128) as f32 / 32.0,
        };
        let (mut l, mut r) = (0i32, 0i32);
        for c in 0..6 {
            let out = if c == 5 && self.dac_en { (self.dac as i32 - 128) << 6 } else { self.channel(c, am_tri, pm_wave) };
            let ch = &self.ch[c];
            if ch.left {
                l += out;
            }
            if ch.right {
                r += out;
            }
        }
        (l, r)
    }

    fn channel(&mut self, c: usize, am_tri: u32, pm_wave: f32) -> i32 {
        let special = c == 2 && self.ch3_mode != 0;
        let pm = if self.lfo_en && self.ch[c].fms != 0 { (2f32.powf(FMS_CENTS[self.ch[c].fms as usize] / 1200.0) - 1.0) * pm_wave } else { 0.0 };
        let am = if self.lfo_en { am_tri >> AMS_SHIFT[self.ch[c].ams as usize] } else { 0 };
        let mut att = [0u32; 4];
        let mut phase = [0i32; 4];
        {
            let ch = &mut self.ch[c];
            for s in 0..4 {
                let (fnum, block) = if special && s < 3 {
                    let i = [1, 2, 0][s];
                    (self.ch3_fnum[i], self.ch3_block[i])
                } else {
                    (ch.fnum, ch.block)
                };
                let op = &mut ch.ops[s];
                let a = op.env as u32 + ((op.tl as u32) << 3) + if op.am { am } else { 0 };
                att[s] = a.min(0x3FF);
                phase[s] = (op.phase >> 10) as i32;
                // Pas de phase : F-num décalé par l'octave, désaccord, multiplicateur.
                let f = if pm != 0.0 { ((fnum as f32) * (1.0 + pm)) as u32 } else { fnum as u32 };
                let kc = key_code(fnum, block);
                let mut base = ((f << block) >> 1) as i32;
                let d = DT[(op.dt & 3) as usize][kc] as i32;
                base += if op.dt & 4 != 0 { -d } else { d };
                let base = (base as u32) & 0x1FFFF;
                let inc = if op.mul == 0 { base >> 1 } else { base * op.mul as u32 };
                op.phase = (op.phase + inc) & 0xFFFFF;
            }
        }
        let ch = &mut self.ch[c];
        let fbm = if ch.fb > 0 { (ch.fb_hist[0] + ch.fb_hist[1]) >> (10 - ch.fb) } else { 0 };
        let o1 = op_output(phase[0] + fbm, att[0]);
        ch.fb_hist = [ch.fb_hist[1], o1];
        let op = |s: usize, m: i32| op_output(phase[s] + (m >> 1), att[s]);
        let out = match ch.alg {
            0 => {
                let o2 = op(1, o1);
                let o3 = op(2, o2);
                op(3, o3)
            }
            1 => {
                let o2 = op(1, 0);
                let o3 = op(2, o1 + o2);
                op(3, o3)
            }
            2 => {
                let o2 = op(1, 0);
                let o3 = op(2, o2);
                op(3, o1 + o3)
            }
            3 => {
                let o2 = op(1, o1);
                let o3 = op(2, 0);
                op(3, o2 + o3)
            }
            4 => op(1, o1) + op(3, op(2, 0)),
            5 => op(1, o1) + op(2, o1) + op(3, o1),
            6 => op(1, o1) + op(2, 0) + op(3, 0),
            _ => o1 + op(1, 0) + op(2, 0) + op(3, 0),
        };
        out.clamp(-8191, 8191)
    }
}
