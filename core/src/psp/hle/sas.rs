//! sceSasCore : 32 voix (VAG, PCM, bruit, ondes), enveloppes et mélange. La réverbération est ignorée.
use super::*;

const MAX: i32 = 0x4000_0000;

#[derive(Clone, Copy, PartialEq, Default)]
enum Src {
    #[default]
    None,
    Vag,
    Pcm,
    Noise,
    Triangle,
    Steep,
}

#[derive(Clone, Default)]
pub struct Voice {
    src: Src,
    addr: u32,
    size: u32,
    loops: i32,
    pitch: u32,
    vol: [i32; 4],
    on: bool,
    playing: bool,
    paused: bool,
    ended: bool,
    // Enveloppe
    rate: [i32; 4],
    curve: [u32; 4],
    sl: i32,
    phase: i32,
    height: i32,
    // Lecture
    pos: u32,
    frac: u32,
    block: Vec<i16>,
    bi: usize,
    h1: i32,
    h2: i32,
    loop_at: u32,
    at_end: bool,
    noise: u32,
    prev: i16,
    cur: i16,
    cur_valid: bool,
    /// Silence après le départ d'une voix (32 échantillons).
    delay: u32,
}

#[derive(Clone)]
pub struct Core {
    grain: u32,
    voices: u32,
    mode: u32,
    v: Vec<Voice>,
}

impl Voice {
    /// Sous-bloc VAG suivant (16 octets, 28 échantillons) ; faux à la fin.
    fn next_block(&mut self, m: &Mem) -> bool {
        const F: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];
        if self.at_end {
            return false;
        }
        let mut a = self.addr.wrapping_add(self.pos);
        if self.pos + 16 > self.size {
            return false;
        }
        let mut flags = m.r8(a + 1);
        if flags == 7 {
            return false;
        }
        if flags & 4 != 0 {
            self.loop_at = self.pos;
        }
        let pf = m.r8(a);
        let (shift, f) = ((pf & 15) as i32, F[(pf >> 4).min(4) as usize]);
        self.block.clear();
        for i in 0..28u32 {
            let b = m.r8(a + 2 + i / 2);
            let n = if i & 1 == 0 { b & 15 } else { b >> 4 };
            let s = (((n as i32) << 28) >> 16) >> shift;
            let s = s + ((self.h1 * f.0 + self.h2 * f.1) >> 6);
            let s = s.clamp(-32768, 32767);
            self.h2 = self.h1;
            self.h1 = s;
            self.block.push(s as i16);
        }
        self.bi = 0;
        self.pos += 16;
        if flags & 1 != 0 {
            if flags & 2 != 0 && self.loops != 0 {
                self.pos = self.loop_at;
            } else {
                self.at_end = true;
            }
        }
        a = a.wrapping_add(16);
        flags = 0;
        let _ = (a, flags);
        true
    }
    fn next_sample(&mut self, m: &Mem) -> Option<i16> {
        match self.src {
            Src::Vag => {
                if self.bi >= self.block.len() && !self.next_block(m) {
                    return None;
                }
                let s = self.block[self.bi];
                self.bi += 1;
                Some(s)
            }
            Src::Pcm => {
                if self.pos >= self.size {
                    if self.loops < 0 {
                        return None;
                    }
                    self.pos = self.loops as u32;
                    if self.pos >= self.size {
                        return None;
                    }
                }
                let s = m.r16(self.addr.wrapping_add(2 * self.pos)) as i16;
                self.pos += 1;
                Some(s)
            }
            Src::Noise => {
                self.noise = self.noise.wrapping_mul(1103515245).wrapping_add(12345);
                Some((self.noise >> 16) as i16)
            }
            Src::Triangle | Src::Steep => {
                self.pos = (self.pos + 1) % 100;
                let p = self.pos as i32;
                Some(if self.src == Src::Steep {
                    if p < self.size as i32 {
                        0x7FFF
                    } else {
                        -0x8000
                    }
                } else {
                    let t = if p < 50 { p } else { 100 - p };
                    (t * 1310 - 32768).clamp(-32768, 32767) as i16
                })
            }
            Src::None => None,
        }
    }
    fn key_on(&mut self) {
        self.on = true;
        self.playing = true;
        self.ended = false;
        self.phase = 0;
        self.height = 0;
        self.pos = 0;
        self.frac = 0;
        self.block.clear();
        self.bi = 0;
        self.h1 = 0;
        self.h2 = 0;
        self.loop_at = 0;
        self.at_end = false;
        self.noise = 1;
        self.cur_valid = false;
        self.delay = 32;
        self.prev = 0;
        self.cur = 0;
    }
    fn walk(&mut self, curve: u32, rate: i32) {
        let h = self.height as i64;
        let r = rate as i64;
        let n = match curve {
            0 => h + r,
            1 => h - r,
            2 => {
                if h <= 0x3000_0000 {
                    h + r
                } else {
                    h + r / 4
                }
            }
            3 => h - (((h * r) >> 32) + ((r + 3) >> 2)),
            4 => h + ((((MAX as i64 - h) * r) >> 32) + ((r + 3) >> 2)),
            _ => r,
        };
        self.height = n.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    fn step_env(&mut self) {
        match self.phase {
            0 => {
                self.walk(self.curve[0], self.rate[0]);
                if self.height >= MAX || self.height < 0 {
                    self.height = MAX;
                    self.phase = 1;
                }
            }
            1 => {
                self.walk(self.curve[1], self.rate[1]);
                if self.height < self.sl {
                    self.phase = 2;
                    self.height = self.height.max(0);
                }
            }
            2 => {
                self.walk(self.curve[2], self.rate[2]);
                self.height = self.height.clamp(0, MAX);
                if self.height == 0 {
                    self.phase = 4;
                    self.playing = false;
                    self.on = false;
                    self.ended = true;
                }
            }
            3 => {
                self.walk(self.curve[3], self.rate[3]);
                if self.height <= 0 {
                    self.height = 0;
                    self.phase = 4;
                    self.playing = false;
                    self.on = false;
                    self.ended = true;
                }
            }
            _ => {}
        }
    }
}

const BAD_ADDR: u32 = 0x8042_0005;
const BAD_VOICE: u32 = 0x8042_0010;

fn core(p: &mut Psp) -> Option<&mut Core> {
    let a = p.a(0);
    if a == 0 || a & 63 != 0 {
        p.ret(BAD_ADDR);
        return None;
    }
    if !p.k.sas.contains_key(&a) {
        p.ret(0x8042_0100);
        return None;
    }
    p.k.sas.get_mut(&a)
}
fn voice(p: &mut Psp) -> Option<&mut Voice> {
    let i = p.a(1);
    core(p)?;
    if i >= 32 {
        p.ret(BAD_VOICE);
        return None;
    }
    core(p).map(|c| &mut c.v[i as usize])
}

fn init(p: &mut Psp) {
    let (a, grain, n, mode, rate) = (p.a(0), p.a(1), p.a(2), p.a(3), p.a(4));
    if a == 0 || a & 63 != 0 {
        return p.ret(BAD_ADDR);
    }
    if !(1..=32).contains(&n) {
        return p.ret(0x8042_0002);
    }
    if !(0x40..=0x800).contains(&grain) || grain & 31 != 0 {
        return p.ret(0x8042_0001);
    }
    if mode > 1 {
        return p.ret(0x8042_0003);
    }
    if rate != 44100 {
        return p.ret(0x8042_0004);
    }
    let v = Voice { pitch: 0x1000, loops: 1, rate: [0; 4], curve: [0, 1, 0, 1], sl: 0x100, ended: true, phase: 4, ..Default::default() };
    p.k.sas.insert(a, Core { grain, voices: n, mode, v: vec![v; 32] });
    p.ret(0);
}

fn mix(p: &mut Psp, with: bool) {
    let (a, out) = (p.a(0), p.a(1));
    let (vl, vr) = (p.a(2) as i32, p.a(3) as i32);
    if a == 0 || a & 63 != 0 || !p.mem.valid(out) {
        return p.ret(BAD_ADDR);
    }
    let Some(mut c) = p.k.sas.remove(&a) else { return p.ret(0x8042_0100) };
    let n = c.grain as usize;
    let mut buf = vec![[0i32; 2]; n];
    let mem = p.mem;
    for v in c.v.iter_mut().take(c.voices as usize) {
        if !v.playing || v.paused {
            continue;
        }
        for b in buf.iter_mut() {
            if v.delay > 0 {
                v.delay -= 1;
                continue;
            }
            while !v.cur_valid || v.frac >= 0x1000 {
                let s = v.next_sample(&mem);
                let Some(s) = s else {
                    v.playing = false;
                    // Voix finie : elle peut être relancée sans passer par l'arrêt.
                    v.on = false;
                    v.ended = true;
                    v.phase = 4;
                    v.height = 0;
                    break;
                };
                v.prev = v.cur;
                v.cur = s;
                if !v.cur_valid {
                    v.cur_valid = true;
                    v.prev = s;
                    v.frac = 0;
                } else {
                    v.frac -= 0x1000;
                }
            }
            if !v.playing {
                break;
            }
            let s = v.prev as i32 + (((v.cur as i32 - v.prev as i32) * v.frac as i32) >> 12);
            let s = ((s as i64 * (v.height as i64 >> 15)) >> 15) as i32;
            b[0] += (s * v.vol[0]) >> 12;
            b[1] += (s * v.vol[1]) >> 12;
            v.frac += v.pitch;
            v.step_env();
            if !v.playing {
                break;
            }
        }
    }
    if c.mode == 0 {
        for (i, b) in buf.iter().enumerate() {
            let o = out + 4 * i as u32;
            let (mut l, mut r) = (b[0], b[1]);
            if with {
                l += (mem.r16(o) as i16 as i32 * vl) >> 12;
                r += (mem.r16(o + 2) as i16 as i32 * vr) >> 12;
            }
            mem.w16(o, l.clamp(-32768, 32767) as u16);
            mem.w16(o + 2, r.clamp(-32768, 32767) as u16);
        }
    } else {
        // Sorties séparées : gauche, droite, effets gauche et droite.
        for (i, b) in buf.iter().enumerate() {
            let o = out + 8 * i as u32;
            mem.w16(o, b[0].clamp(-32768, 32767) as u16);
            mem.w16(o + 2, b[1].clamp(-32768, 32767) as u16);
            mem.w32(o + 4, 0);
        }
    }
    let us = n as u64 / 4;
    p.k.sas.insert(a, c);
    p.ret(0);
    p.busy(us.min(300));
}

fn simple_rate(n: u32) -> i32 {
    let n = n & 0x7F;
    if n == 0x7F {
        return 0;
    }
    (((7 - (n & 3)) << 26) >> (n >> 2)).max(1) as i32
}
fn exp_rate(n: u32) -> i32 {
    let n = n & 0x7F;
    if n == 0x7F {
        return 0;
    }
    (((7 - (n & 3)) << 24) >> (n >> 2)).max(1) as i32
}
fn simple_adsr(p: &mut Psp) {
    let (a, b) = (p.a(2) & 0xFFFF, p.a(3) & 0xFFFF);
    let Some(v) = voice(p) else { return };
    v.rate[0] = simple_rate(a >> 8);
    v.curve[0] = if a & 0x8000 == 0 { 0 } else { 2 };
    let d = a >> 4 & 15;
    v.rate[1] = if d == 0 { 0x7FFF_FFFF } else { (0x8000_0000u32 >> d) as i32 };
    v.curve[1] = 3;
    v.sl = (((a & 15) + 1) << 26) as i32;
    let t = b >> 14;
    v.curve[2] = [0, 1, 2, 3][t as usize];
    v.rate[2] = if t == 3 { exp_rate(b >> 6) } else { simple_rate(b >> 6) };
    let n = b & 31;
    v.curve[3] = if b & 0x20 == 0 { 1 } else { 3 };
    v.rate[3] = if n == 31 {
        0
    } else if v.curve[3] == 1 {
        match n {
            30 => 0x4000_0000,
            29 => 1,
            n => 0x1000_0000 >> n,
        }
    } else if n == 0 {
        0x7FFF_FFFF
    } else {
        (0x8000_0000u32 >> n) as i32
    };
    p.ret(0);
}
fn set_adsr(p: &mut Psp) {
    let flags = p.a(2);
    let r = [p.a(3) as i32, p.a(4) as i32, p.a(5) as i32, p.a(6) as i32];
    if voice(p).is_none() {
        return;
    }
    let bad: u32 = (0..4).filter(|&i| flags >> i & 1 != 0 && r[i] < 0).map(|i| 1 << i).sum();
    if bad != 0 {
        return p.ret(0x8042_0019);
    }
    let v = voice(p).unwrap();
    for i in 0..4 {
        if flags >> i & 1 != 0 {
            v.rate[i] = r[i];
        }
    }
    p.ret(0);
}
fn set_mode(p: &mut Psp) {
    let flags = p.a(2);
    let m = [p.a(3), p.a(4), p.a(5), p.a(6)];
    if voice(p).is_none() {
        return;
    }
    // Montée : modes croissants ; descente et relâchement : décroissants ; maintien : les deux.
    let allowed = [[0, 2, 4, 5].as_slice(), &[1, 3, 5], &[0, 1, 2, 3, 4, 5], &[1, 3, 5]];
    for i in 0..4 {
        if flags >> i & 1 != 0 && !allowed[i].contains(&m[i]) {
            return p.ret(0x8042_0013);
        }
    }
    let v = voice(p).unwrap();
    for i in 0..4 {
        if flags >> i & 1 != 0 {
            v.curve[i] = m[i];
        }
    }
    p.ret(0);
}
fn set_vag(p: &mut Psp) {
    let (addr, size, l) = (p.a(2), p.a(3), p.a(4));
    if voice(p).is_none() {
        return;
    }
    if size == 0 || size & 15 != 0 {
        return p.ret(0x8042_0014);
    }
    if l > 1 {
        return p.ret(0x8042_0015);
    }
    let v = voice(p).unwrap();
    v.src = Src::Vag;
    v.addr = addr;
    v.size = size;
    v.loops = l as i32;
    v.block.clear();
    v.bi = 0;
    v.pos = 0;
    v.at_end = false;
    p.ret(0);
}
fn set_pcm(p: &mut Psp) {
    let (addr, n, l) = (p.a(2), p.a(3), p.a(4) as i32);
    if voice(p).is_none() {
        return;
    }
    if n == 0 || n > 0x10000 {
        return p.ret(0x8042_001A);
    }
    if l >= n as i32 || l < -1 {
        return p.ret(0x8042_0015);
    }
    let v = voice(p).unwrap();
    v.src = Src::Pcm;
    v.addr = addr;
    v.size = n;
    v.loops = l;
    v.pos = 0;
    v.key_on();
    v.on = false;
    v.playing = false;
    p.ret(0);
}
fn set_wave(p: &mut Psp, s: Src) {
    let n = p.a(2);
    let Some(v) = voice(p) else { return };
    if n > if s == Src::Noise { 63 } else { 100 } {
        return p.ret(if s == Src::Noise { 0x8042_0011 } else { 0x8042_001B });
    }
    v.src = s;
    v.size = n;
    p.ret(0);
}
fn key_on(p: &mut Psp) {
    let Some(v) = voice(p) else { return };
    if v.paused || v.on {
        return p.ret(0x8042_0016);
    }
    v.key_on();
    p.ret(0);
}
fn key_off(p: &mut Psp) {
    let Some(v) = voice(p) else { return };
    if v.paused || !v.on {
        return p.ret(0x8042_0016);
    }
    v.on = false;
    if v.playing {
        v.phase = 3;
    }
    p.ret(0);
}
fn volume(p: &mut Psp) {
    let vol = [p.a(2) as i32, p.a(3) as i32, p.a(4) as i32, p.a(5) as i32];
    let Some(v) = voice(p) else { return };
    if vol.iter().any(|x| x.abs() > 0x1000) {
        return p.ret(0x8042_0018);
    }
    v.vol = vol;
    p.ret(0);
}
fn pitch(p: &mut Psp) {
    let n = p.a(2);
    let Some(v) = voice(p) else { return };
    if n > 0x4000 {
        return p.ret(0x8042_0012);
    }
    v.pitch = n;
    p.ret(0);
}
fn flags(p: &mut Psp, f: impl Fn(&Voice) -> bool) {
    let Some(c) = core(p) else { return };
    let v = c.v.iter().enumerate().filter(|(_, v)| f(v)).map(|(i, _)| 1u32 << i).sum();
    p.ret(v);
}
fn pause(p: &mut Psp) {
    let (mask, on) = (p.a(1), p.a(2) != 0);
    let Some(c) = core(p) else { return };
    for i in 0..32 {
        if mask >> i & 1 != 0 {
            c.v[i].paused = on;
        }
    }
    p.ret(0);
}
fn ok(p: &mut Psp) {
    if core(p).is_some() {
        p.ret(0);
    }
}

pub const TABLE: &[(&str, F)] = &[
    ("0x42778A9F __sceSasInit", init),
    ("0xA3589D81 __sceSasCore", |p| mix(p, false)),
    ("0x50A14DFC __sceSasCoreWithMix", |p| mix(p, true)),
    ("0x68A46B95 __sceSasGetEndFlag", |p| flags(p, |v| !v.playing)),
    ("0x440CA7D8 __sceSasSetVolume", volume),
    ("0xAD84D37F __sceSasSetPitch", pitch),
    ("0x99944089 __sceSasSetVoice", set_vag),
    ("0xB7660A23 __sceSasSetNoise", |p| set_wave(p, Src::Noise)),
    ("0xA232CBE6 __sceSasSetTrianglarWave", |p| set_wave(p, Src::Triangle)),
    ("0xD5EBBBCD __sceSasSetSteepWave", |p| set_wave(p, Src::Steep)),
    ("0x019B25EB __sceSasSetADSR", set_adsr),
    ("0x9EC3676A __sceSasSetADSRmode", set_mode),
    ("0x5F9529F6 __sceSasSetSL", |p| {
        let n = p.a(2);
        let Some(v) = voice(p) else { return };
        v.sl = n as i32;
        p.ret(0)
    }),
    ("0xCBCD4F79 __sceSasSetSimpleADSR", simple_adsr),
    ("0x74AE582A __sceSasGetEnvelopeHeight", |p| {
        let Some(v) = voice(p) else { return };
        let h = v.height as u32;
        p.ret(h)
    }),
    ("0x07F58C24 __sceSasGetAllEnvelopeHeights", |p| {
        let o = p.a(1);
        let Some(c) = core(p) else { return };
        let h: Vec<u32> = c.v.iter().map(|v| v.height as u32).collect();
        for (i, v) in h.iter().enumerate() {
            p.mem.w32(o + 4 * i as u32, *v);
        }
        p.ret(0)
    }),
    ("0x76F01ACA __sceSasSetKeyOn", key_on),
    ("0xA0CF2FA4 __sceSasSetKeyOff", key_off),
    ("0xF983B186 __sceSasRevVON", ok),
    ("0xD5A229C9 __sceSasRevEVOL", ok),
    ("0x33D4AB37 __sceSasRevType", ok),
    ("0x267A6DD2 __sceSasRevParam", ok),
    ("0x2C8E6AB3 __sceSasGetPauseFlag", |p| flags(p, |v| v.paused)),
    ("0x787D04D5 __sceSasSetPause", pause),
    ("0xBD11B7C2 __sceSasGetGrain", |p| {
        let Some(c) = core(p) else { return };
        let g = c.grain;
        p.ret(g)
    }),
    ("0xD1E0A01E __sceSasSetGrain", |p| {
        let g = p.a(1);
        let Some(c) = core(p) else { return };
        if !(0x40..=0x800).contains(&g) || g & 31 != 0 {
            return p.ret(0x8042_0001);
        }
        c.grain = g;
        p.ret(0)
    }),
    ("0xE175EF66 __sceSasGetOutputmode", |p| {
        let Some(c) = core(p) else { return };
        let m = c.mode;
        p.ret(m)
    }),
    ("0xE855BF76 __sceSasSetOutputmode", |p| {
        let m = p.a(1);
        let Some(c) = core(p) else { return };
        if m > 1 {
            return p.ret(0x8042_0003);
        }
        c.mode = m;
        p.ret(0)
    }),
    ("0xE1CD9561 __sceSasSetVoicePCM", set_pcm),
];
