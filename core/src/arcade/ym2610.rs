//! YM2610 (OPNB) : quatre voies FM (opérateurs, enveloppes, SSG-EG, LFO, voie 2 en mode spécial), trois voies
//! SSG (carré, bruit, enveloppe), six voies ADPCM-A, une voie ADPCM-B, minuteries A et B. Une sortie stéréo par
//! échantillon FM (horloge / 144). L'état des échantillons est dans les ROM V.
use std::sync::{Arc, OnceLock};

struct Tables {
    /// −log2(sin) d'un quart d'onde, en 1/256.
    sin: [u16; 256],
    /// 2^(−i/256), en 1/1024 (implicite : 1024 ajouté).
    exp: [u16; 256],
    /// ADPCM-A : écarts signés pour (pas, quartet).
    adpcm_a: Vec<i16>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let sin = std::array::from_fn(|i| (-(((2 * i + 1) as f64 * std::f64::consts::PI / 1024.0).sin()).log2() * 256.0).round() as u16);
        let exp = std::array::from_fn(|i| ((2f64.powf((255 - i) as f64 / 256.0) - 1.0) * 1024.0).round() as u16 + 1024);
        let mut adpcm_a = Vec::with_capacity(49 * 16);
        for step in 0..49 {
            let s = (16.0 * 1.1f64.powi(step)).floor() as i32;
            for n in 0..16 {
                let v = (2 * (n & 7) + 1) * s / 8;
                adpcm_a.push(if n & 8 != 0 { -v } else { v } as i16);
            }
        }
        Tables { sin, exp, adpcm_a }
    })
}

const DT: [[u8; 32]; 4] = [
    [0; 32],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8],
    [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 16, 16, 16],
    [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 22, 22, 22, 22],
];
const LFO_PERIOD: [u16; 8] = [108, 77, 71, 67, 62, 44, 8, 5];
const AMS_SHIFT: [u8; 4] = [8, 3, 1, 0];
/// Vibrato : décalages du F-num (deux termes, 7 : aucun) selon FMS et le pas du LFO (0 à 7).
const PM_A: [[u8; 8]; 8] = [[7, 7, 7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7, 1, 1], [7, 7, 7, 7, 1, 1, 1, 1], [7, 7, 7, 1, 1, 1, 1, 0], [7, 7, 1, 1, 0, 0, 0, 0], [7, 7, 1, 1, 0, 0, 0, 0], [7, 7, 1, 1, 0, 0, 0, 0]];
const PM_B: [[u8; 8]; 8] = [[7, 7, 7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 2, 2, 2, 2], [7, 7, 7, 2, 2, 2, 7, 7], [7, 7, 2, 2, 7, 7, 2, 2], [7, 7, 2, 7, 7, 7, 2, 7], [7, 7, 7, 2, 7, 7, 2, 1], [7, 7, 7, 2, 7, 7, 2, 1], [7, 7, 7, 2, 7, 7, 2, 1]];
const SLOT_OF: [usize; 4] = [0, 2, 1, 3];

#[derive(Clone, Copy, PartialEq, Default, Debug)]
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
    tl: u16,
    ks: u8,
    ar: u8,
    am: bool,
    d1r: u8,
    d2r: u8,
    sl: u16,
    rr: u8,
    ssg: u8,
    phase: u32,
    env: u16,
    state: Eg,
    key: bool,
    /// Sortie du SSG-EG inversée.
    inv: bool,
    /// Calculés : pas de phase et décalage de vitesse (touche).
    inc: u32,
    ksv: u8,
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
    hist: [i32; 2],
    dirty: bool,
}

fn key_code(fnum: u16, block: u8) -> usize {
    let f11 = (fnum >> 10) & 1;
    let rest = (fnum >> 7) & 7;
    let n3 = if f11 != 0 { (rest != 0) as u16 } else { (rest == 7) as u16 };
    ((block as u16) << 2 | f11 << 1 | n3) as usize
}

fn eg_inc(rate: u32, idx: u32) -> u16 {
    const LOW: [[u8; 8]; 4] = [[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 1], [0, 1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]];
    const HIGH: [[u8; 8]; 4] = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 2, 1, 1, 1, 2], [1, 2, 1, 2, 1, 2, 1, 2], [1, 2, 2, 2, 1, 2, 2, 2]];
    let (r, i) = ((rate & 3) as usize, idx as usize & 7);
    match rate {
        0 | 1 => 0,
        2..=47 => LOW[r][i] as u16,
        48..=59 => (HIGH[r][i] as u16) << ((rate - 48) / 4),
        _ => 8,
    }
}

#[inline]
fn op_out(t: &Tables, phase: i32, att: u32) -> i32 {
    let p = phase & 0x3FF;
    let i = (if p & 0x100 != 0 { !p } else { p } & 0xFF) as usize;
    let a = t.sin[i] as u32 + (att << 2);
    // Sortie sur 14 bits signés.
    let v = ((t.exp[(a & 0xFF) as usize] as u32) << 2).checked_shr(a >> 8).unwrap_or(0) as i32;
    if p & 0x200 != 0 {
        -v
    } else {
        v
    }
}

impl Channel {
    /// Pas de phase et vitesses des opérateurs (F-num de chacun en mode spécial), vibrato `pm` (0 à 31).
    fn refresh(&mut self, special: Option<([u16; 3], [u8; 3])>, pm: Option<u8>) {
        for s in 0..4 {
            let (fnum, block) = match special {
                Some((f, b)) if s < 3 => (f[[1, 2, 0][s]], b[[1, 2, 0][s]]),
                _ => (self.fnum, self.block),
            };
            let kc = key_code(fnum, block);
            let mut f2 = (fnum as i32) << 1;
            if let Some(step) = pm {
                if self.fms > 0 {
                    let st = (if step & 8 != 0 { 7 - (step & 7) } else { step & 7 }) as usize;
                    let fh = (fnum >> 4) as i32;
                    let (a, b) = (PM_A[self.fms as usize][st], PM_B[self.fms as usize][st]);
                    let mut d = (if a == 7 { 0 } else { fh >> a }) + (if b == 7 { 0 } else { fh >> b });
                    if self.fms > 5 {
                        d <<= self.fms - 5;
                    }
                    d >>= 2;
                    f2 = (f2 + if step & 16 != 0 { -d } else { d }) & 0xFFF;
                }
            }
            let op = &mut self.ops[s];
            let mut base = ((f2 << block) >> 2) & 0x1FFFF;
            let d = DT[(op.dt & 3) as usize][kc] as i32;
            base = (base + if op.dt & 4 != 0 { -d } else { d }) & 0x1FFFF;
            op.inc = if op.mul == 0 { base as u32 >> 1 } else { base as u32 * op.mul as u32 };
            op.ksv = (kc >> (3 - op.ks)) as u8;
        }
    }

    fn silent(&self) -> bool {
        self.ops.iter().all(|o| o.env >= 0x3FF && o.state == Eg::Release) && self.hist == [0, 0]
    }

    fn output(&mut self, t: &Tables, am: u32) -> i32 {
        let mut att = [0u32; 4];
        let mut ph = [0i32; 4];
        for s in 0..4 {
            let op = &mut self.ops[s];
            let mut e = op.env as u32;
            if op.ssg & 8 != 0 && op.state != Eg::Release && (op.inv != (op.ssg & 4 != 0)) {
                e = (0x200u32.wrapping_sub(e)) & 0x3FF;
            }
            e += (op.tl << 3) as u32 + if op.am { am } else { 0 };
            att[s] = e.min(0x3FF);
            ph[s] = (op.phase >> 10) as i32;
            op.phase = op.phase.wrapping_add(op.inc) & 0xF_FFFF;
        }
        let fb = if self.fb > 0 { (self.hist[0] + self.hist[1]) >> (10 - self.fb) } else { 0 };
        let o1 = op_out(t, ph[0] + fb, att[0]);
        // L'opérateur 1 module avec sa sortie de l'échantillon précédent (ordre de calcul du circuit).
        let prev = self.hist[1];
        self.hist = [self.hist[1], o1];
        let op = |s: usize, m: i32| op_out(t, ph[s] + (m >> 1), att[s]);
        let out = match self.alg {
            0 => op(3, op(2, op(1, o1))),
            1 => op(3, op(2, prev + op(1, 0))),
            2 => op(3, prev + op(2, op(1, 0))),
            3 => op(3, op(1, o1) + op(2, 0)),
            4 => op(1, o1) + op(3, op(2, 0)),
            5 => op(1, o1) + op(2, prev) + op(3, o1),
            6 => op(1, o1) + op(2, 0) + op(3, 0),
            _ => o1 + op(1, 0) + op(2, 0) + op(3, 0),
        };
        out.clamp(-8192, 8191)
    }
}

#[derive(Clone, Default)]
pub(crate) struct Ssg {
    pub(crate) r: [u8; 16],
    cnt: [u16; 3],
    out: [bool; 3],
    noise_cnt: u16,
    noise: u32,
    env_cnt: u32,
    env_step: i32,
    env_up: bool,
    env_hold: bool,
    sub: u8,
}

/// Volume logarithmique de l'AY (pas de 1,5 dB, 32 pas) ; maximum 4095.
fn ssg_volume(i: usize) -> i32 {
    static T: OnceLock<[i32; 32]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| if i == 0 { 0 } else { (4095.0 * 10f64.powf(-1.5 * (31 - i) as f64 / 20.0)) as i32 }))[i]
}

impl Ssg {
    pub(crate) fn write(&mut self, r: usize, v: u8) {
        self.r[r & 15] = v;
        if r == 13 {
            self.env_cnt = 0;
            self.env_up = v & 4 != 0;
            self.env_step = if self.env_up { 0 } else { 31 };
            self.env_hold = false;
        }
    }
    /// Un pas du générateur (horloge du SSG / 8 : 250 kHz).
    pub(crate) fn tick(&mut self) {
        for c in 0..3 {
            let p = (self.r[2 * c] as u16 | (self.r[2 * c + 1] as u16 & 15) << 8).max(1);
            self.cnt[c] += 1;
            if self.cnt[c] >= p {
                self.cnt[c] = 0;
                self.out[c] = !self.out[c];
            }
        }
        self.sub ^= 1;
        if self.sub == 0 {
            self.noise_cnt += 1;
            if self.noise_cnt >= (self.r[6] as u16 & 31).max(1) {
                self.noise_cnt = 0;
                if self.noise == 0 {
                    self.noise = 1;
                }
                self.noise = (self.noise >> 1) | ((self.noise ^ (self.noise >> 3)) & 1) << 16;
            }
        }
        let p = (self.r[11] as u32 | (self.r[12] as u32) << 8).max(1);
        self.env_cnt += 1;
        if self.env_cnt >= p {
            self.env_cnt = 0;
            if !self.env_hold {
                self.env_step += if self.env_up { 1 } else { -1 };
                if !(0..32).contains(&self.env_step) {
                    let shape = self.r[13] & 15;
                    let (cont, att, alt, hold) = (shape & 8 != 0, shape & 4 != 0, shape & 2 != 0, shape & 1 != 0);
                    if !cont {
                        self.env_step = 0;
                        self.env_hold = true;
                    } else if hold {
                        self.env_step = if att != alt { 31 } else { 0 };
                        self.env_hold = true;
                    } else {
                        if alt {
                            self.env_up = !self.env_up;
                        }
                        self.env_step = if self.env_up { 0 } else { 31 };
                    }
                }
            }
        }
    }
    fn output(&self) -> i32 {
        self.levels().iter().sum()
    }
    /// Sortie de chacune des trois voies (machines qui les placent à gauche, au centre et à droite).
    pub(crate) fn levels(&self) -> [i32; 3] {
        let mut v = [0; 3];
        for c in 0..3 {
            let tone = self.r[7] & (1 << c) != 0 || self.out[c];
            let noise = self.r[7] & (8 << c) != 0 || self.noise & 1 != 0;
            if tone && noise {
                let l = self.r[8 + c];
                v[c] = ssg_volume(if l & 16 != 0 { self.env_step as usize & 31 } else { (l as usize & 15) * 2 + (l & 15 != 0) as usize });
            }
        }
        v
    }
}

#[derive(Clone, Default)]
struct AdpcmA {
    on: bool,
    addr: u32,
    end: u32,
    nibble: bool,
    byte: u8,
    acc: i32,
    step: i32,
    start_reg: u16,
    end_reg: u16,
    pan: u8,
    level: u8,
    out: i32,
}

#[derive(Clone, Default)]
struct AdpcmB {
    on: bool,
    repeat: bool,
    addr: u32,
    start: u16,
    end: u16,
    nibble: bool,
    pos: u32,
    delta_n: u16,
    level: u8,
    pan: u8,
    acc: i32,
    prev: i32,
    step: i32,
    byte: u8,
}

#[derive(Clone)]
pub struct Ym2610 {
    ch: [Channel; 4],
    addr: [u8; 2],
    ch2_fnum: [u16; 3],
    ch2_block: [u8; 3],
    ch2_latch: u8,
    ch2_mode: u8,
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
    /// Drapeaux des minuteries (bits 0 et 1).
    pub status: u8,
    eg_counter: u32,
    eg_sub: u8,
    ssg: Ssg,
    ssg_frac: u32,
    a: [AdpcmA; 6],
    a_total: u8,
    a_sub: u8,
    b: AdpcmB,
    /// Fins d'échantillon (bits 0-5 : ADPCM-A, 7 : ADPCM-B) et celles masquées.
    ended: u8,
    end_mask: u8,
    rom_a: Arc<Vec<u8>>,
    rom_b: Arc<Vec<u8>>,
    /// Essais : voies coupées (bit 0 FM, 1 SSG, 2 ADPCM-A, 3 ADPCM-B).
    pub mute: u8,
}

impl Ym2610 {
    pub fn new(rom_a: Arc<Vec<u8>>, rom_b: Arc<Vec<u8>>) -> Ym2610 {
        let mut y = Ym2610 {
            ch: Default::default(),
            addr: [0; 2],
            ch2_fnum: [0; 3],
            ch2_block: [0; 3],
            ch2_latch: 0,
            ch2_mode: 0,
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
            ssg: Ssg::default(),
            ssg_frac: 0,
            a: Default::default(),
            a_total: 0,
            a_sub: 0,
            b: AdpcmB::default(),
            ended: 0,
            end_mask: 0,
            rom_a,
            rom_b,
            mute: std::env::var("YM_MUTE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        };
        y.reset();
        y
    }

    pub fn reset(&mut self) {
        for c in self.ch.iter_mut() {
            *c = Channel { left: true, right: true, dirty: true, ..Default::default() };
            for o in c.ops.iter_mut() {
                o.env = 0x3FF;
            }
        }
        self.timer_ctrl = 0;
        self.status = 0;
        self.lfo_en = false;
        self.ssg = Ssg::default();
        self.ssg.r[7] = 0x3F;
        self.a = Default::default();
        self.b = AdpcmB::default();
        self.ended = 0;
        self.end_mask = 0;
    }

    /// Ligne d'interruption (minuteries autorisées).
    pub fn irq(&self) -> bool {
        self.status & (self.timer_ctrl >> 2) & 3 != 0
    }

    pub fn read(&self, port: u8) -> u8 {
        match port & 3 {
            0 => self.status & 3,
            1 => match self.addr[0] {
                r @ 0..=15 => self.ssg.r[r as usize],
                0xFF => 1,
                _ => 0,
            },
            2 => self.ended & !self.end_mask,
            _ => 0,
        }
    }

    pub fn write(&mut self, port: u8, v: u8) {
        let part = ((port >> 1) & 1) as usize;
        if port & 1 == 0 {
            self.addr[part] = v;
            return;
        }
        let r = self.addr[part];
        match (part, r) {
            (0, 0x00..=0x0F) => self.ssg.write(r as usize, v),
            (0, 0x10..=0x1C) => self.write_b(r, v),
            (1, 0x00..=0x2F) => self.write_a(r, v),
            (0, 0x20..=0x2F) => self.write_mode(r, v),
            (_, 0x30..) => self.write_fm(part, r, v),
            _ => {}
        }
    }

    fn write_mode(&mut self, r: u8, v: u8) {
        match r {
            0x22 => {
                self.lfo_en = v & 8 != 0;
                self.lfo_freq = v & 7;
                if !self.lfo_en {
                    self.lfo_step = 0;
                    self.lfo_cnt = 0;
                }
                for c in self.ch.iter_mut() {
                    c.dirty = true;
                }
            }
            0x24 => self.timer_a = (self.timer_a & 3) | (v as u16) << 2,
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
                self.ch2_mode = v >> 6;
                self.ch[1].dirty = true;
            }
            0x28 => {
                // Voies 1, 2 (partie A), 5, 6 (partie B).
                let c = match v & 7 {
                    1 => 0,
                    2 => 1,
                    5 => 2,
                    6 => 3,
                    _ => return,
                };
                self.refresh(c);
                for s in 0..4 {
                    Self::key(&mut self.ch[c].ops[s], v & (0x10 << s) != 0);
                }
            }
            _ => {}
        }
    }

    fn key(op: &mut Op, on: bool) {
        if on && !op.key {
            op.phase = 0;
            op.key = true;
            op.inv = false;
            if op.ar as u32 * 2 + op.ksv as u32 >= 62 {
                op.env = 0;
                op.state = Eg::Decay;
            } else {
                op.state = Eg::Attack;
            }
        } else if !on && op.key {
            op.key = false;
            if op.ssg & 8 != 0 && op.state != Eg::Release && (op.inv != (op.ssg & 4 != 0)) {
                op.env = (0x200u16.wrapping_sub(op.env)) & 0x3FF;
            }
            op.state = Eg::Release;
        }
    }

    fn write_fm(&mut self, part: usize, r: u8, v: u8) {
        let c = match r & 3 {
            1 => part * 2,
            2 => part * 2 + 1,
            0 | 3 if r & 0xF8 != 0xA8 || part == 1 => return,
            _ => 1,
        };
        if r < 0xA0 {
            self.ch[c].dirty = true;
            let op = &mut self.ch[c].ops[SLOT_OF[((r >> 2) & 3) as usize]];
            match r & 0xF0 {
                0x30 => {
                    op.dt = (v >> 4) & 7;
                    op.mul = v & 15;
                }
                0x40 => op.tl = (v & 0x7F) as u16,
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
                    op.sl = if v >> 4 == 15 { 0x3E0 } else { (v as u16 >> 4) << 5 };
                    op.rr = v & 15;
                }
                _ => op.ssg = v & 15,
            }
            return;
        }
        let ch = &mut self.ch[c];
        match r & 0xFC {
            0xA0 => {
                ch.fnum = ((ch.latch & 7) as u16) << 8 | v as u16;
                ch.block = (ch.latch >> 3) & 7;
                ch.dirty = true;
            }
            0xA4 => ch.latch = v,
            0xA8 if part == 0 => {
                let i = (r & 3) as usize;
                if i < 3 {
                    self.ch2_fnum[i] = ((self.ch2_latch & 7) as u16) << 8 | v as u16;
                    self.ch2_block[i] = (self.ch2_latch >> 3) & 7;
                    self.ch[1].dirty = true;
                }
            }
            0xAC if part == 0 => self.ch2_latch = v,
            0xB0 => {
                ch.fb = (v >> 3) & 7;
                ch.alg = v & 7;
            }
            0xB4 => {
                ch.left = v & 0x80 != 0;
                ch.right = v & 0x40 != 0;
                ch.ams = (v >> 4) & 3;
                ch.fms = v & 7;
                ch.dirty = true;
            }
            _ => {}
        }
    }

    fn write_a(&mut self, r: u8, v: u8) {
        let c = (r & 7) as usize;
        match r {
            0x00 => {
                for i in 0..6 {
                    if v & (1 << i) == 0 {
                        continue;
                    }
                    let a = &mut self.a[i];
                    if v & 0x80 != 0 {
                        a.on = false;
                        a.out = 0;
                    } else {
                        *a = AdpcmA { on: true, addr: (a.start_reg as u32) << 8, end: ((a.end_reg as u32) << 8) | 0xFF, nibble: false, acc: 0, step: 0, out: 0, ..a.clone() };
                        self.ended &= !(1 << i);
                    }
                }
            }
            0x01 => self.a_total = v & 0x3F,
            0x08..=0x0D => {
                self.a[c].pan = v >> 6;
                self.a[c].level = v & 0x1F;
            }
            0x10..=0x15 => self.a[c].start_reg = (self.a[c].start_reg & 0xFF00) | v as u16,
            0x18..=0x1D => self.a[c].start_reg = (self.a[c].start_reg & 0x00FF) | (v as u16) << 8,
            0x20..=0x25 => self.a[c].end_reg = (self.a[c].end_reg & 0xFF00) | v as u16,
            0x28..=0x2D => self.a[c].end_reg = (self.a[c].end_reg & 0x00FF) | (v as u16) << 8,
            _ => {}
        }
    }

    fn write_b(&mut self, r: u8, v: u8) {
        let b = &mut self.b;
        match r {
            0x10 => {
                b.repeat = v & 0x10 != 0;
                if v & 0x80 != 0 {
                    b.on = true;
                    b.addr = (b.start as u32) << 8;
                    b.nibble = false;
                    b.pos = 0;
                    b.acc = 0;
                    b.prev = 0;
                    b.step = 127;
                    self.ended &= !0x80;
                }
                if v & 1 != 0 {
                    b.on = false;
                    b.acc = 0;
                    b.prev = 0;
                }
            }
            0x11 => b.pan = v >> 6,
            0x12 => b.start = (b.start & 0xFF00) | v as u16,
            0x13 => b.start = (b.start & 0x00FF) | (v as u16) << 8,
            0x14 => b.end = (b.end & 0xFF00) | v as u16,
            0x15 => b.end = (b.end & 0x00FF) | (v as u16) << 8,
            0x19 => b.delta_n = (b.delta_n & 0xFF00) | v as u16,
            0x1A => b.delta_n = (b.delta_n & 0x00FF) | (v as u16) << 8,
            0x1B => b.level = v,
            0x1C => {
                // Drapeaux de fin : effacés par un 1, qui les masque aussi.
                self.end_mask = v & 0xBF;
                self.ended &= !v;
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
                // Mode CSM : les quatre opérateurs de la voie 2 frappés.
                if self.ch2_mode == 2 {
                    for op in self.ch[1].ops.iter_mut() {
                        if !op.key {
                            Self::key(op, true);
                            Self::key(op, false);
                        }
                    }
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
        for ch in self.ch.iter_mut() {
            for op in ch.ops.iter_mut() {
                let ssg = op.ssg & 8 != 0;
                if op.state == Eg::Release && op.env >= 0x3FF {
                    continue;
                }
                // SSG-EG : à mi-course, la forme recommence, s'inverse ou s'arrête.
                if ssg && op.state != Eg::Release && op.env >= 0x200 {
                    if op.ssg & 1 != 0 {
                        // Maintien.
                        if op.ssg & 2 != 0 && !op.inv {
                            op.inv = true;
                        } else if op.ssg & 2 == 0 {
                            op.inv = false;
                        }
                        if op.state != Eg::Attack && !(op.inv != (op.ssg & 4 != 0)) {
                            op.env = 0x3FF;
                        }
                    } else {
                        if op.ssg & 2 != 0 {
                            op.inv = !op.inv;
                        } else {
                            op.phase = 0;
                        }
                        if op.state != Eg::Attack {
                            op.state = if op.ar as u32 * 2 + op.ksv as u32 >= 62 {
                                op.env = 0;
                                Eg::Decay
                            } else {
                                Eg::Attack
                            };
                        }
                    }
                }
                let base = match op.state {
                    Eg::Attack => op.ar as u32 * 2,
                    Eg::Decay => op.d1r as u32 * 2,
                    Eg::Sustain => op.d2r as u32 * 2,
                    Eg::Release => op.rr as u32 * 4 + 2,
                };
                let rate = if base == 0 { 0 } else { (base + op.ksv as u32).min(63) };
                let shift = if rate < 48 { 11 - rate / 4 } else { 0 };
                if counter & ((1 << shift) - 1) != 0 {
                    continue;
                }
                let inc = eg_inc(rate, counter >> shift);
                // Décroissances quatre fois plus rapides en SSG-EG, jusqu'à mi-course.
                let inc_ssg = if ssg { if op.env < 0x200 { inc * 4 } else { 0 } } else { inc };
                match op.state {
                    Eg::Attack => {
                        if rate >= 62 {
                            op.env = 0;
                        } else if inc > 0 {
                            let e = op.env as i32;
                            op.env = (e + ((!e * inc as i32) >> 4)).max(0) as u16;
                        }
                        if op.env == 0 {
                            op.state = Eg::Decay;
                        }
                    }
                    Eg::Decay => {
                        op.env = (op.env + inc_ssg).min(0x3FF);
                        if op.env >= op.sl {
                            op.state = Eg::Sustain;
                        }
                    }
                    Eg::Sustain => op.env = (op.env + inc_ssg).min(0x3FF),
                    Eg::Release => {
                        op.env = (op.env + if ssg { inc * 4 } else { inc }).min(0x3FF);
                        if ssg && op.env >= 0x200 {
                            op.env = 0x3FF;
                        }
                    }
                }
            }
        }
    }

    /// Six voies ADPCM-A, une avance tous les trois échantillons FM (18,5 kHz).
    fn tick_a(&mut self, t: &Tables) {
        const ADJ: [i32; 8] = [-1, -1, -1, -1, 2, 5, 7, 9];
        for i in 0..6 {
            let a = &mut self.a[i];
            if !a.on {
                continue;
            }
            if !a.nibble {
                // La fin se compare sur les 20 bits faibles.
                if a.addr & 0xF_FFFF == (a.end + 1) & 0xF_FFFF {
                    a.on = false;
                    a.out = 0;
                    self.ended |= 1 << i;
                    continue;
                }
                a.byte = self.rom_a.get(a.addr as usize).copied().unwrap_or(0x80);
                a.addr += 1;
            }
            let n = if a.nibble { a.byte & 15 } else { a.byte >> 4 } as usize;
            a.nibble = !a.nibble;
            a.acc += t.adpcm_a[a.step as usize * 16 + n] as i32;
            // Accumulateur de 12 bits qui déborde.
            a.acc = (a.acc << 20) >> 20;
            a.step = (a.step + ADJ[n & 7]).clamp(0, 48);
            let vol = (a.level as i32 ^ 31) + (self.a_total as i32 ^ 63);
            a.out = if vol >= 63 { 0 } else { ((a.acc * (15 - (vol & 7))) >> (1 + (vol >> 3))) & !3 };
        }
    }

    fn tick_b(&mut self) {
        const F: [i32; 8] = [57, 57, 57, 57, 77, 102, 128, 153];
        let b = &mut self.b;
        b.pos += b.delta_n as u32;
        while b.pos >= 0x1_0000 && b.on {
            b.pos -= 0x1_0000;
            if !b.nibble {
                if b.addr > ((b.end as u32) << 8 | 0xFF) {
                    if b.repeat {
                        b.addr = (b.start as u32) << 8;
                        b.acc = 0;
                        b.prev = 0;
                        b.step = 127;
                    } else {
                        b.on = false;
                        b.acc = 0;
                        b.prev = 0;
                        self.ended |= 0x80;
                        return;
                    }
                }
                b.byte = self.rom_b.get(b.addr as usize).copied().unwrap_or(0x80);
                b.addr += 1;
            }
            let n = if b.nibble { b.byte & 15 } else { b.byte >> 4 } as i32;
            b.nibble = !b.nibble;
            b.prev = b.acc;
            let d = (2 * (n & 7) + 1) * b.step / 8;
            b.acc = (b.acc + if n & 8 != 0 { -d } else { d }).clamp(-32768, 32767);
            b.step = (b.step * F[(n & 7) as usize] / 64).clamp(127, 24576);
        }
    }

    fn refresh(&mut self, i: usize) {
        if self.ch[i].dirty {
            self.ch[i].dirty = false;
            let special = (i == 1 && self.ch2_mode != 0).then_some((self.ch2_fnum, self.ch2_block));
            self.ch[i].refresh(special, self.lfo_en.then_some(self.lfo_step >> 2));
        }
    }

    /// Un échantillon stéréo (horloge / 144 : 55,6 kHz à 8 MHz).
    pub fn sample(&mut self) -> (i32, i32) {
        let t = tables();
        self.tick_timers();
        if self.lfo_en {
            self.lfo_cnt += 1;
            if self.lfo_cnt >= LFO_PERIOD[self.lfo_freq as usize] {
                self.lfo_cnt = 0;
                self.lfo_step = (self.lfo_step + 1) & 127;
                if self.lfo_step & 3 == 0 {
                    for c in self.ch.iter_mut() {
                        c.dirty |= c.fms > 0;
                    }
                }
            }
        }
        self.eg_sub += 1;
        if self.eg_sub >= 3 {
            self.eg_sub = 0;
            self.envelopes();
        }
        let am_tri = if self.lfo_en { if self.lfo_step < 64 { self.lfo_step as u32 * 2 } else { (127 - self.lfo_step as u32) * 2 } } else { 0 };
        let (mut l, mut r) = (0i32, 0i32);
        for i in 0..4 {
            self.refresh(i);
            let ch = &mut self.ch[i];
            if ch.silent() {
                continue;
            }
            let out = ch.output(t, am_tri >> AMS_SHIFT[ch.ams as usize]);
            if self.mute & 1 == 0 {
                if ch.left {
                    l += out;
                }
                if ch.right {
                    r += out;
                }
            }
        }
        self.a_sub += 1;
        if self.a_sub >= 3 {
            self.a_sub = 0;
            self.tick_a(t);
        }
        if self.mute & 4 == 0 {
            for a in &self.a {
                if a.pan & 2 != 0 {
                    l += a.out;
                }
                if a.pan & 1 != 0 {
                    r += a.out;
                }
            }
        }
        if self.b.on {
            self.tick_b();
            let b = &self.b;
            let f = b.pos as i64;
            let v = (b.prev as i64 * (0x1_0000 - f) + b.acc as i64 * f) >> 16;
            // ±32767 au niveau 255 → ±16383.
            let v = ((v * b.level as i64) >> 9) as i32;
            if self.mute & 8 == 0 {
                if b.pan & 2 != 0 {
                    l += v;
                }
                if b.pan & 1 != 0 {
                    r += v;
                }
            }
        }
        // SSG : générateur à 250 kHz (4,5 pas par échantillon), moyenné.
        self.ssg_frac += 9;
        let (mut sum, mut n) = (0, 0);
        while self.ssg_frac >= 2 {
            self.ssg_frac -= 2;
            self.ssg.tick();
            sum += self.ssg.output();
            n += 1;
        }
        if self.mute & 2 == 0 && n > 0 {
            let v = sum / n;
            l += v;
            r += v;
        }
        (l, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chip(rom: Vec<u8>) -> Ym2610 {
        let r = Arc::new(rom);
        Ym2610::new(r.clone(), r)
    }
    fn w(y: &mut Ym2610, part: u8, r: u8, v: u8) {
        y.write(part * 2, r);
        y.write(part * 2 + 1, v);
    }
    /// Fréquence mesurée aux passages par zéro montants, après stabilisation.
    fn pitch(s: &[f64], rate: f64) -> f64 {
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        let up: Vec<usize> = (1..s.len()).filter(|&i| s[i - 1] < mean && s[i] >= mean).collect();
        (up.len() - 1) as f64 * rate / (up[up.len() - 1] - up[0]) as f64
    }
    const RATE: f64 = 8_000_000.0 / 144.0;

    /// Hauteurs du manuel : FM F-num × 2^(bloc−1) × Fs / 2^20 ; SSG horloge / 64 / TP.
    #[test]
    fn pitches() {
        let mut y = chip(vec![]);
        for (part, r, key) in [(0u8, 1u8, 1u8), (0, 2, 2), (1, 1, 5), (1, 2, 6)] {
            let mut y = chip(vec![]);
            for s in 0..4 {
                w(&mut y, part, 0x30 + 4 * s + r, 1);
                w(&mut y, part, 0x40 + 4 * s + r, if s == 3 { 0 } else { 127 });
                w(&mut y, part, 0x50 + 4 * s + r, 31);
                w(&mut y, part, 0x80 + 4 * s + r, 15);
            }
            w(&mut y, part, 0xB0 + r, 7);
            w(&mut y, part, 0xB4 + r, 0xC0);
            let (fnum, block) = (1083u16, 4u8);
            w(&mut y, part, 0xA4 + r, block << 3 | (fnum >> 8) as u8);
            w(&mut y, part, 0xA0 + r, fnum as u8);
            w(&mut y, 0, 0x28, 0xF0 | key);
            let s: Vec<f64> = (0..20000).map(|_| y.sample().0 as f64).collect();
            let want = fnum as f64 * 8.0 * RATE / (1 << 20) as f64;
            let got = pitch(&s[200..], RATE);
            println!("FM {key} : {got:.2} Hz pour {want:.2}");
            assert!((got / want - 1.0).abs() < 0.002);
            assert!(s.iter().cloned().fold(0.0, f64::max) > 8000.0);
        }
        w(&mut y, 0, 0, 0x1C);
        w(&mut y, 0, 1, 0x01);
        w(&mut y, 0, 7, 0x3E);
        w(&mut y, 0, 8, 15);
        let s: Vec<f64> = (0..20000).map(|_| y.sample().0 as f64).collect();
        let want = 8_000_000.0 / 64.0 / 0x11C as f64;
        let got = pitch(&s[200..], RATE);
        println!("SSG : {got:.2} Hz pour {want:.2}");
        assert!((got / want - 1.0).abs() < 0.002);
    }

    /// Sinusoïdes codées ici (codeurs écrits d'après les tables publiées) puis décodées par le circuit.
    #[test]
    fn adpcm() {
        let t = tables();
        let signal = |i: usize, a: f64, p: f64| (i as f64 * 2.0 * std::f64::consts::PI / p).sin() * a;
        // ADPCM-A.
        let (mut acc, mut step, mut nibs) = (0i32, 0i32, Vec::new());
        for i in 0..8192 {
            let v = signal(i, 1500.0, 40.0) as i32;
            let n = (0..16).min_by_key(|&n| (acc + t.adpcm_a[step as usize * 16 + n] as i32 - v).abs()).unwrap();
            acc += t.adpcm_a[step as usize * 16 + n] as i32;
            step = (step + [-1, -1, -1, -1, 2, 5, 7, 9][n & 7]).clamp(0, 48);
            nibs.push(n as u8);
        }
        let rom: Vec<u8> = nibs.chunks(2).map(|c| c[0] << 4 | c[1]).collect();
        let mut y = chip(rom);
        w(&mut y, 1, 1, 0x3F);
        w(&mut y, 1, 8, 0xDF);
        w(&mut y, 1, 0x20, 0x0F);
        w(&mut y, 1, 0, 1);
        let s: Vec<f64> = (0..8192 * 3).map(|_| y.sample().0 as f64).collect();
        let got = pitch(&s[600..24000], RATE);
        println!("ADPCM-A : {got:.2} Hz pour {:.2}, crête {}", RATE / 120.0, s.iter().cloned().fold(0.0, f64::max));
        assert!((got / (RATE / 120.0) - 1.0).abs() < 0.005);
        for _ in 0..10 {
            y.sample();
        }
        assert_eq!(y.read(2), 1, "fin de l'échantillon");
        // ADPCM-B, à demi-vitesse (delta-N 0x8000).
        let (mut acc, mut step, mut nibs) = (0i32, 127i32, Vec::new());
        for i in 0..8192 {
            let v = signal(i, 12000.0, 40.0) as i32;
            let n = (0..16).min_by_key(|&n: &i32| (acc + (2 * (n & 7) + 1) * step / 8 * if n & 8 != 0 { -1 } else { 1 } - v).abs()).unwrap();
            acc = (acc + (2 * (n & 7) + 1) * step / 8 * if n & 8 != 0 { -1 } else { 1 }).clamp(-32768, 32767);
            step = (step * [57, 57, 57, 57, 77, 102, 128, 153][(n & 7) as usize] / 64).clamp(127, 24576);
            nibs.push(n as u8);
        }
        let mut y = chip(nibs.chunks(2).map(|c| c[0] << 4 | c[1]).collect());
        for (r, v) in [(0x11, 0xC0), (0x14, 0x0F), (0x1A, 0x80), (0x1B, 255), (0x10, 0x80)] {
            w(&mut y, 0, r, v);
        }
        let s: Vec<f64> = (0..16000).map(|_| y.sample().0 as f64).collect();
        let got = pitch(&s[600..], RATE);
        println!("ADPCM-B : {got:.2} Hz pour {:.2}, crête {}", RATE / 80.0, s.iter().cloned().fold(0.0, f64::max));
        assert!((got / (RATE / 80.0) - 1.0).abs() < 0.005);
    }
}
