//! Manette, écran tactile, écran, son, horloge, énergie, modules système, boîtes de dialogue, sauvegardes, réseau.
use super::thread::Wait;
use super::F;
use crate::vita::{Vita, MHZ};
use std::collections::{BTreeMap, VecDeque};

pub struct Port {
    pub len: u32,
    pub freq: u32,
    pub stereo: bool,
    pub vol: [u32; 2],
    /// Instant où le son déjà donné sera joué (cycles).
    pub end: u64,
    pub queue: VecDeque<[i16; 2]>,
    /// Position dans la file, en échantillons du port (16 bits de fraction).
    pub frac: u64,
}
pub struct Audio {
    pub ports: BTreeMap<u32, Port>,
    pub produced: u64,
}
impl Audio {
    pub fn new() -> Audio {
        Audio { ports: BTreeMap::new(), produced: 0 }
    }
}

#[derive(Default)]
pub struct Dialogs {
    /// Boîte ouverte : (genre, état, image où elle se ferme, bouton).
    pub open: Option<(&'static str, u32, u64, u32)>,
    pub msg: Option<String>,
}

impl Vita {
    /// Retour de trame.
    pub fn vblank(&mut self) {
        if let Some([base, pitch, fmt, w, h]) = self.k.display.next.take() {
            let d = &mut self.k.display;
            d.base = base;
            d.pitch = pitch;
            d.format = fmt;
            d.w = w;
            d.h = h;
            d.flips += 1;
        }
        let n = self.vblanks;
        for t in self.waiters(|w| matches!(w, Wait::Vblank(x) if x <= n)) {
            let r = self.thread_mut(t).map_or(0, |t| std::mem::take(&mut t.pending));
            self.wake(t, r);
        }
        for t in self.waiters(|w| matches!(w, Wait::Flip(x) if x <= n)) {
            self.wake(t, 0);
        }
        for c in self.k.display.callbacks.clone() {
            self.notify(c, 0, n as u32);
        }
        self.dq_vblank();
    }
    pub fn audio_event(&mut self, _p: u32) {}
    /// Son de l'image écoulée, mêlé à 48 kHz.
    pub fn mix_audio(&mut self) {
        let due = (self.cycles as u128 * 48000 / (MHZ as u128 * 1_000_000)) as u64;
        let n = due.saturating_sub(self.k.audio.produced).min(48000) as usize;
        self.k.audio.produced = due;
        let mut mix = vec![[0i32; 2]; n];
        for p in self.k.audio.ports.values_mut() {
            let step = ((p.freq as u64) << 16) / 48000;
            for s in mix.iter_mut() {
                let i = (p.frac >> 16) as usize;
                let Some(&a) = p.queue.get(i) else { break };
                let b = p.queue.get(i + 1).copied().unwrap_or(a);
                let f = (p.frac & 0xFFFF) as i32;
                for c in 0..2 {
                    let x = a[c] as i32 + ((b[c] as i32 - a[c] as i32) * (f >> 1) >> 15);
                    s[c] += (x as i64 * p.vol[c] as i64 >> 15) as i32;
                }
                p.frac += step;
            }
            let k = ((p.frac >> 16) as usize).min(p.queue.len());
            p.queue.drain(..k);
            p.frac -= (k as u64) << 16;
            if p.queue.is_empty() {
                p.frac = 0;
            }
        }
        self.audio.extend(mix.into_iter().flat_map(|s| [s[0].clamp(-32768, 32767) as i16, s[1].clamp(-32768, 32767) as i16]));
    }
}

// --- Manette ---

/// Boutons de l'application vers ceux de la console.
fn pad(b: u32) -> u32 {
    const MAP: [u32; 12] = [0x1, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x1000, 0x2000, 0x4000, 0x8000];
    MAP.iter().enumerate().fold(0, |m, (i, &x)| if b >> i & 1 != 0 { m | x } else { m })
}
fn ctrl(v: &mut Vita, wait: bool, neg: bool, ext: bool) -> u32 {
    let (p, n) = (v.a(1), v.a(2).clamp(1, 64));
    let b = v.buttons;
    let m = v.mem;
    let t = v.now_us();
    let mut x = pad(b);
    if ext {
        // Gâchettes de la console : L1 et R1 pour les fonctions étendues.
        x = x & !0x300 | (x & 0x300) << 2;
    }
    if neg {
        x = !x;
    }
    let s = |sh: u32, bits: u32| -> u8 {
        if b & 1 << 12 != 0 {
            return 128;
        }
        let k = (b >> sh << (32 - bits)) as i32 >> (32 - bits);
        // Extrêmes : 0 et 255.
        if k == (1 << (bits - 1)) - 1 { 255 } else { (128 + k * (128 >> (bits - 1))) as u8 }
    };
    let sticks = if v.k.ctrl_mode == 0 { [128; 4] } else { [s(13, 5), s(18, 5), s(23, 4), s(27, 4)] };
    for i in 0..n {
        let d = p + 32 * i;
        m.slice_mut(d, 32).fill(0);
        m.w64(d, t);
        m.w32(d + 8, x);
        for (k, s) in sticks.iter().enumerate() {
            m.w8(d + 12 + k as u32, *s);
        }
    }
    if wait {
        // Lecture : au plus une par image.
        let n = v.vblanks + 1;
        let cur = v.cur;
        if let Some(t) = v.thread_mut(cur) {
            t.pending = 1;
        }
        v.wait(Wait::Vblank(n), 0, false);
        return 0;
    }
    1
}
fn ctrl_peek(v: &mut Vita) -> u32 {
    ctrl(v, false, false, false)
}
fn ctrl_read(v: &mut Vita) -> u32 {
    ctrl(v, true, false, false)
}
fn ctrl_peek_neg(v: &mut Vita) -> u32 {
    ctrl(v, false, true, false)
}
fn ctrl_read_neg(v: &mut Vita) -> u32 {
    ctrl(v, true, true, false)
}
fn ctrl_peek_ext(v: &mut Vita) -> u32 {
    ctrl(v, false, false, true)
}
fn ctrl_read_ext(v: &mut Vita) -> u32 {
    ctrl(v, true, false, true)
}
fn ctrl_mode(v: &mut Vita) -> u32 {
    std::mem::replace(&mut v.k.ctrl_mode, v.e.cpu.s.r[0])
}
fn ctrl_get_mode(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, v.k.ctrl_mode);
    0
}
fn ctrl_ports(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.slice_mut(p, 16).fill(0);
    v.mem.w8(p, 1);
    0
}

// --- Écran tactile ---

fn touch(v: &mut Vita) -> u32 {
    let (port, p, n) = (v.a(0), v.a(1), v.a(2).clamp(1, 64));
    let b = v.buttons;
    let (m, t) = (v.mem, v.now_us());
    let on = port == 0 && b & 1 << 12 != 0 && v.k.touch_on[0];
    for i in 0..n {
        let d = p + 0x90 * i;
        m.slice_mut(d, 0x90).fill(0);
        m.w64(d, t);
        if on {
            m.w32(d + 12, 1);
            m.w8(d + 16, 1);
            m.w8(d + 17, 128);
            // Coordonnées du panneau : deux fois celles de l'écran.
            m.w16(d + 18, ((b >> 13 & 1023) * 1920 / 1024) as u16);
            m.w16(d + 20, ((b >> 23) * 1088 / 512) as u16);
        }
    }
    1
}
fn touch_info(v: &mut Vita) -> u32 {
    let (port, p) = (v.a(0), v.a(1));
    v.mem.slice_mut(p, 48).fill(0);
    let (y0, y1) = if port == 0 { (0, 1087) } else { (108, 889) };
    for (i, w) in [0, y0, 1919, y1, 0, 0, 1919, 1087].into_iter().enumerate() {
        v.mem.w16(p + 2 * i as u32, w);
    }
    v.mem.w8(p + 16, 1);
    v.mem.w8(p + 17, 128);
    0
}
fn touch_state(v: &mut Vita) -> u32 {
    let (port, on) = (v.a(0) as usize & 1, v.a(1) != 0);
    v.k.touch_on[port] = on;
    0
}
fn touch_get_state(v: &mut Vita) -> u32 {
    let (port, p) = (v.a(0) as usize & 1, v.a(1));
    v.mem.w32(p, v.k.touch_on[port] as u32);
    0
}

// --- Écran ---

fn set_fb(v: &mut Vita) -> u32 {
    let (p, sync) = (v.a(0), v.a(1));
    if p == 0 {
        v.k.display.base = 0;
        v.k.display.next = None;
        return 0;
    }
    let r = |o: u32| v.mem.r32(p + o);
    let (base, pitch, fmt, w, h) = (r(4), r(8), r(12), r(16), r(20));
    if base == 0 {
        v.k.display.next = None;
        v.k.display.base = 0;
        return 0;
    }
    if pitch < w || pitch & 63 != 0 {
        return 0x8029_0004;
    }
    if fmt != 0 && fmt != 0x6080_0000 {
        return 0x8029_0003;
    }
    if !matches!((w, h), (480, 272) | (640, 368) | (720, 408) | (960, 544) | (1280, 725) | (1920, 1088)) {
        return 0x8029_0005;
    }
    if !v.mem.ok(base, pitch * h * 4) {
        return 0x8029_0002;
    }
    v.set_framebuf([base, pitch, fmt, w, h], sync);
    0
}
impl Vita {
    pub fn set_framebuf(&mut self, f: [u32; 5], sync: u32) {
        let d = &mut self.k.display;
        if sync == 0 || d.base == 0 {
            [d.base, d.pitch, d.format, d.w, d.h] = f;
            d.next = None;
            d.flips += 1;
        } else {
            d.next = Some(f);
        }
    }
}
fn get_fb(v: &mut Vita) -> u32 {
    let p = v.a(0);
    let d = &v.k.display;
    let f = d.next.unwrap_or([d.base, d.pitch, d.format, d.w, d.h]);
    for (i, w) in f.into_iter().enumerate() {
        v.mem.w32(p + 4 + 4 * i as u32, w);
    }
    0
}
fn vb_wait(v: &mut Vita, n: u64, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    let t = v.vblanks + n.max(1);
    v.wait(Wait::Vblank(t), 0, cb)
}
fn vb(v: &mut Vita) -> u32 {
    vb_wait(v, 1, false)
}
fn vb_cb(v: &mut Vita) -> u32 {
    vb_wait(v, 1, true)
}
fn vb_multi(v: &mut Vita) -> u32 {
    let n = v.a(0) as u64;
    vb_wait(v, n, false)
}
fn vb_multi_cb(v: &mut Vita) -> u32 {
    let n = v.a(0) as u64;
    vb_wait(v, n, true)
}
fn flip_wait(v: &mut Vita, n: u64, cb: bool) -> u32 {
    if cb && v.run_callback() {
        return 0;
    }
    if v.k.display.next.is_none() && n <= 1 {
        return 0;
    }
    let t = v.vblanks + n.max(1);
    v.wait(Wait::Flip(t), 0, cb)
}
fn flip(v: &mut Vita) -> u32 {
    flip_wait(v, 1, false)
}
fn flip_cb(v: &mut Vita) -> u32 {
    flip_wait(v, 1, true)
}
fn flip_multi(v: &mut Vita) -> u32 {
    let n = v.a(0) as u64;
    flip_wait(v, n, false)
}
fn vcount(v: &mut Vita) -> u32 {
    v.vblanks as u32 & 0xFFFF
}
fn refresh(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 59.940_06f32.to_bits());
    0
}
fn max_res(v: &mut Vita) -> u32 {
    let (w, h) = (v.a(0), v.a(1));
    v.mem.w32(w, 960);
    v.mem.w32(h, 544);
    0
}
fn vb_register(v: &mut Vita) -> u32 {
    let c = v.a(0);
    v.k.display.callbacks.push(c);
    0
}
fn vb_unregister(v: &mut Vita) -> u32 {
    let c = v.a(0);
    v.k.display.callbacks.retain(|&x| x != c);
    0
}

// --- Son ---

fn audio_open(v: &mut Vita) -> u32 {
    let (len, freq, mode) = (v.a(1), v.a(2), v.a(3));
    if len == 0 || len > 65472 || len & 63 != 0 {
        return 0x8026_0006;
    }
    if mode > 1 {
        return 0x8026_0007;
    }
    if !matches!(freq, 8000 | 11025 | 12000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000) {
        return 0x8026_0008;
    }
    let Some(id) = (1..=8).find(|i| !v.k.audio.ports.contains_key(i)) else { return 0x8026_0005 };
    v.k.audio.ports.insert(id, Port { len, freq, stereo: mode == 1, vol: [32768; 2], end: 0, queue: VecDeque::new(), frac: 0 });
    id
}
fn audio_release(v: &mut Vita) -> u32 {
    let id = v.a(0);
    if v.k.audio.ports.remove(&id).is_some() { 0 } else { 0x8026_0003 }
}
fn audio_output(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    let (now, m) = (v.now(), v.mem);
    let Some(x) = v.k.audio.ports.get_mut(&id) else { return 0x8026_0003 };
    let wait = x.end.saturating_sub(now);
    if p != 0 {
        for i in 0..x.len {
            let s = if x.stereo { [m.r16(p + 4 * i) as i16, m.r16(p + 4 * i + 2) as i16] } else { [m.r16(p + 2 * i) as i16; 2] };
            x.queue.push_back(s);
        }
        x.end = x.end.max(now) + x.len as u64 * MHZ * 1_000_000 / x.freq as u64;
    }
    // Rend la main quand le bloc précédent est joué.
    if wait > 0 {
        let cur = v.cur;
        v.wait_us(cur, Wait::Delay, Some(wait / MHZ + 1), 0, false);
    }
    0
}
fn audio_volume(v: &mut Vita) -> u32 {
    let (id, ch, p) = (v.a(0), v.a(1), v.a(2));
    let (l, r) = (v.mem.r32(p), v.mem.r32(p + 4));
    let Some(x) = v.k.audio.ports.get_mut(&id) else { return 0x8026_0003 };
    if ch & 1 != 0 {
        x.vol[0] = l.min(32768);
    }
    if ch & 2 != 0 {
        x.vol[1] = r.min(32768);
    }
    0
}
fn audio_config(v: &mut Vita) -> u32 {
    let (id, len, freq, mode) = (v.a(0), v.a(1), v.a(2), v.a(3));
    let Some(x) = v.k.audio.ports.get_mut(&id) else { return 0x8026_0003 };
    if len as i32 > 0 {
        x.len = len;
    }
    if freq as i32 > 0 {
        x.freq = freq.min(48000);
    }
    if mode < 2 {
        x.stereo = mode == 1;
    }
    0
}
fn audio_get_config(v: &mut Vita) -> u32 {
    let (id, k) = (v.a(0), v.a(1));
    v.k.audio.ports.get(&id).map_or(0x8026_0003, |x| match k {
        0 => x.len,
        1 => x.freq,
        _ => x.stereo as u32,
    })
}
fn audio_rest(v: &mut Vita) -> u32 {
    let (id, now) = (v.a(0), v.now());
    v.k.audio.ports.get(&id).map_or(0x8026_0003, |x| (x.end.saturating_sub(now) * x.freq as u64 / (MHZ * 1_000_000)) as u32)
}
fn one(_: &mut Vita) -> u32 {
    1
}
fn zero(_: &mut Vita) -> u32 {
    0
}

// --- Horloge ---

/// Microsecondes entre l'an 1 et 1970.
const EPOCH: u64 = 62_135_596_800_000_000;

/// Jours depuis 1970 → (année, mois, jour).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m as u32, (doy - (153 * mp + 2) / 5 + 1) as u32)
}
fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = y - (m <= 2) as i64;
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}
/// Date à partir de microsecondes depuis 1970.
pub fn put_date(v: &Vita, p: u32, us: i64) {
    let (d, t) = (us.div_euclid(86_400_000_000), us.rem_euclid(86_400_000_000));
    let (y, mo, da) = civil(d);
    let s = t / 1_000_000;
    for (i, w) in [y as u32, mo, da, (s / 3600) as u32, (s / 60 % 60) as u32, (s % 60) as u32].into_iter().enumerate() {
        v.mem.w16(p + 2 * i as u32, w as u16);
    }
    v.mem.w32(p + 12, (t % 1_000_000) as u32);
}
fn get_date(v: &Vita, p: u32) -> i64 {
    let f = |i: u32| v.mem.r16(p + 2 * i) as i64;
    (days(f(0), f(1), f(2)) * 86400 + f(3) * 3600 + f(4) * 60 + f(5)) * 1_000_000 + v.mem.r32(p + 12) as i64
}
fn rtc_res(_: &mut Vita) -> u32 {
    1_000_000
}
fn rtc_tick(v: &mut Vita) -> u32 {
    let (p, t) = (v.a(0), v.k.rtc + v.now_us() + EPOCH);
    v.mem.w64(p, t);
    0
}
fn rtc_clock(v: &mut Vita) -> u32 {
    let (p, tz) = (v.a(0), v.a(1) as i32 as i64);
    let t = (v.k.rtc + v.now_us()) as i64 + tz * 60_000_000;
    put_date(v, p, t);
    0
}
fn rtc_local(v: &mut Vita) -> u32 {
    let (p, t) = (v.a(0), (v.k.rtc + v.now_us()) as i64);
    put_date(v, p, t);
    0
}
fn rtc_copy(v: &mut Vita) -> u32 {
    let (a, b) = (v.a(0), v.a(1));
    let t = v.mem.r64(a);
    v.mem.w64(b, t);
    0
}
fn leap(y: u32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}
fn rtc_leap(v: &mut Vita) -> u32 {
    leap(v.a(0)) as u32
}
fn month_days(y: u32, m: u32) -> u32 {
    match m {
        2 => 28 + leap(y) as u32,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}
fn rtc_month(v: &mut Vita) -> u32 {
    month_days(v.a(0), v.a(1))
}
fn rtc_dow(v: &mut Vita) -> u32 {
    (days(v.a(0) as i64, v.a(1) as i64, v.a(2) as i64) + 4).rem_euclid(7) as u32
}
fn rtc_check(v: &mut Vita) -> u32 {
    let p = v.a(0);
    let f = |i: u32| v.mem.r16(p + 2 * i) as u32;
    let bad = [f(0) == 0 || f(0) > 9999, f(1) == 0 || f(1) > 12, f(2) == 0 || f(2) > month_days(f(0), f(1)), f(3) > 23, f(4) > 59, f(5) > 59, v.mem.r32(p + 12) > 999_999];
    // Erreur du premier champ faux.
    bad.iter().position(|&b| b).map_or(0, |i| 0x8025_1081 + i as u32)
}
fn rtc_set_tick(v: &mut Vita) -> u32 {
    let (d, p) = (v.a(0), v.a(1));
    let t = v.mem.r64(p).wrapping_sub(EPOCH) as i64;
    put_date(v, d, t);
    0
}
fn rtc_get_tick(v: &mut Vita) -> u32 {
    let (d, p) = (v.a(0), v.a(1));
    let t = (get_date(v, d) as u64).wrapping_add(EPOCH);
    v.mem.w64(p, t);
    0
}
fn rtc_set_time(v: &mut Vita) -> u32 {
    let (d, t) = (v.a(0), v.a(1) as u64);
    put_date(v, d, t as i64 * 1_000_000);
    0
}
fn rtc_set_time64(v: &mut Vita) -> u32 {
    let (d, t) = (v.a(0), v.a64(2));
    put_date(v, d, (t as i64).wrapping_mul(1_000_000));
    0
}
fn rtc_get_time(v: &mut Vita) -> u32 {
    let (d, p) = (v.a(0), v.a(1));
    let t = get_date(v, d) / 1_000_000;
    v.mem.w32(p, t as u32);
    0
}
fn rtc_get_time64(v: &mut Vita) -> u32 {
    let (d, p) = (v.a(0), v.a(1));
    let t = get_date(v, d) / 1_000_000;
    v.mem.w64(p, t as u64);
    0
}
fn rtc_cmp(v: &mut Vita) -> u32 {
    let (a, b) = (v.mem.r64(v.a(0)), v.mem.r64(v.a(1)));
    a.cmp(&b) as i32 as u32
}
fn tick_add(v: &mut Vita, unit: u64, wide: bool) -> u32 {
    let (d, s) = (v.a(0), v.a(1));
    let n = if wide { v.a64(2) as i64 } else { v.a(2) as i32 as i64 };
    let t = v.mem.r64(s).wrapping_add((n as u64).wrapping_mul(unit));
    v.mem.w64(d, t);
    0
}
fn add_us(v: &mut Vita) -> u32 {
    tick_add(v, 1, true)
}
fn add_s(v: &mut Vita) -> u32 {
    tick_add(v, 1_000_000, true)
}
fn add_min(v: &mut Vita) -> u32 {
    tick_add(v, 60_000_000, true)
}
fn add_h(v: &mut Vita) -> u32 {
    tick_add(v, 3_600_000_000, false)
}
fn add_d(v: &mut Vita) -> u32 {
    tick_add(v, 86_400_000_000, false)
}
fn add_w(v: &mut Vita) -> u32 {
    tick_add(v, 604_800_000_000, false)
}
fn add_months(v: &mut Vita, k: i64) -> u32 {
    let (d, s, n) = (v.a(0), v.a(1), v.a(2) as i32 as i64 * k);
    let us = v.mem.r64(s).wrapping_sub(EPOCH) as i64;
    let (y, m, da) = civil(us.div_euclid(86_400_000_000));
    let t = y * 12 + m as i64 - 1 + n;
    let (y, m) = (t.div_euclid(12), t.rem_euclid(12) as u32 + 1);
    let da = da.min(month_days(y as u32, m));
    let r = days(y, m as i64, da as i64) * 86_400_000_000 + us.rem_euclid(86_400_000_000);
    v.mem.w64(d, (r as u64).wrapping_add(EPOCH));
    0
}
fn add_mon(v: &mut Vita) -> u32 {
    add_months(v, 1)
}
fn add_y(v: &mut Vita) -> u32 {
    add_months(v, 12)
}

// --- Énergie ---

fn percent(_: &mut Vita) -> u32 {
    100
}
fn minutes(_: &mut Vita) -> u32 {
    300
}
fn arm_clock(_: &mut Vita) -> u32 {
    444
}
fn bus_clock(_: &mut Vita) -> u32 {
    222
}
fn gpu_clock(_: &mut Vita) -> u32 {
    111
}
fn temp(_: &mut Vita) -> u32 {
    3000
}

// --- Modules système ---

fn sys_load(v: &mut Vita) -> u32 {
    let id = v.a(0);
    v.k.sysmodules.insert(id);
    0
}
fn sys_unload(v: &mut Vita) -> u32 {
    let id = v.a(0);
    v.k.sysmodules.remove(&id);
    0
}
fn sys_loaded(v: &mut Vita) -> u32 {
    if v.k.sysmodules.contains(&v.a(0)) { 0 } else { 0x805A_1001 }
}

// --- Boîtes de dialogue : acceptées d'elles-mêmes après quelques images ---

fn dialog(v: &mut Vita, kind: &'static str, text: Option<String>) -> u32 {
    if v.k.dialogs.open.is_some() {
        return 0x8002_0401;
    }
    if let Some(t) = &text {
        v.warn(&format!("boîte de dialogue : {t}"));
    }
    v.k.dialogs.msg = text;
    v.k.dialogs.open = Some((kind, 1, v.vblanks + 30, 1));
    0
}
fn msg_init(v: &mut Vita) -> u32 {
    let p = v.a(0);
    let (mode, user, sys) = (v.mem.r32(p + 0x50), v.mem.r32(p + 0x54), v.mem.r32(p + 0x58));
    let t = match mode {
        1 if user != 0 => v.mem.cstr(v.mem.r32(user + 4)),
        2 if sys != 0 => format!("message système {}", v.mem.r32(sys)),
        m => format!("message de genre {m}"),
    };
    dialog(v, "msg", Some(t))
}
fn generic_init(v: &mut Vita) -> u32 {
    dialog(v, "autre", None)
}
fn dlg_status(v: &mut Vita) -> u32 {
    let n = v.vblanks;
    match &mut v.k.dialogs.open {
        Some(d) => {
            if d.1 == 1 && n >= d.2 {
                d.1 = 2;
            }
            d.1
        }
        None => 0,
    }
}
fn dlg_close(v: &mut Vita) -> u32 {
    if let Some(d) = &mut v.k.dialogs.open {
        d.1 = 2;
    }
    0
}
fn dlg_term(v: &mut Vita) -> u32 {
    if v.k.dialogs.open.take().is_some() { 0 } else { 0x8002_0411 }
}
fn msg_result(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p + 4, 0);
    v.mem.w32(p + 8, 1);
    0
}
fn generic_result(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 0);
    v.mem.w32(p + 4, 0);
    0
}
/// Réseau absent : la vérification est abandonnée.
fn net_result(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 1);
    0
}
/// Saisie de texte : rien n'est saisi, le texte de départ est rendu.
fn ime_result(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 0);
    v.mem.w32(p + 4, 2);
    0
}

// --- Paramètres, sauvegardes ---

fn sys_param(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    // Langue : français ; validation : croix ; date JJMMAAAA ; 24 heures.
    let x = match id {
        1 => 2,
        2 => 1,
        4 => 1,
        5 => 1,
        7 => 1,
        _ => 0,
    };
    v.mem.w32(p, x);
    0
}
fn sys_string(v: &mut Vita) -> u32 {
    let (p, n) = (v.a(1), v.a(2));
    let s = b"Joueur\0";
    let k = (n as usize).min(s.len());
    v.mem.slice_mut(p, k as u32).copy_from_slice(&s[..k]);
    0
}
fn app_init(v: &mut Vita) -> u32 {
    v.fs.create_dir_all("savedata0:");
    let p = v.a(1);
    if p != 0 {
        v.mem.slice_mut(p, 4).fill(0);
    }
    0
}
fn no_event(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 0);
    0x8010_0600
}
fn save_files(v: &mut Vita, write: bool) -> u32 {
    let (files, n, req) = (v.a(1), v.a(2).min(256), v.a(4));
    for i in 0..n {
        let f = files + 64 * i;
        let path = format!("savedata0:{}", v.mem.cstr(v.mem.r32(f)));
        let (buf, size, off, mode) = (v.mem.r32(f + 4), v.mem.r32(f + 8), v.mem.r64(f + 16), v.mem.r32(f + 24));
        if !write {
            let _ = v.fs.remove(&path, false);
            continue;
        }
        if mode == 2 {
            let _ = v.fs.mkdir(&path);
            continue;
        }
        if let Some((d, _)) = path.rsplit_once('/') {
            v.fs.create_dir_all(d);
        }
        let d = v.mem.slice(buf, size);
        let Ok(mut h) = v.fs.open(&path, 0x202) else { return 0x8010_0642 };
        if h.write_at(off, d).is_err() {
            return 0x8010_0643;
        }
    }
    if req != 0 {
        v.mem.w32(req, 0);
    }
    0
}
fn data_save(v: &mut Vita) -> u32 {
    let slot = v.a(0);
    if slot != 0 && v.mem.r32(slot + 4) != 0 {
        let (id, p) = (v.mem.r32(slot), v.mem.r32(slot + 4));
        slot_store(v, id, p);
    }
    save_files(v, true)
}
fn data_remove(v: &mut Vita) -> u32 {
    save_files(v, false)
}
const SLOT: u32 = 0x394;
fn slot_path(id: u32) -> String {
    format!("savedata0:sce_sys/sdslot{id}.bin")
}
fn slot_store(v: &mut Vita, id: u32, p: u32) -> u32 {
    v.fs.create_dir_all("savedata0:sce_sys");
    let d = v.mem.slice(p, SLOT);
    match v.fs.open(&slot_path(id), 0x602) {
        Ok(mut h) => h.write_at(0, d).err().unwrap_or(0),
        Err(e) => e,
    }
}
fn slot_create(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    if v.fs.stat(&slot_path(id)).is_ok() {
        return 0x8010_0640;
    }
    slot_store(v, id, p)
}
fn slot_set(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    if v.fs.stat(&slot_path(id)).is_err() {
        return 0x8010_0641;
    }
    slot_store(v, id, p)
}
fn slot_get(v: &mut Vita) -> u32 {
    let (id, p) = (v.a(0), v.a(1));
    match v.fs.slurp(&slot_path(id)) {
        Some(d) => {
            let n = d.len().min(SLOT as usize);
            v.mem.slice_mut(p, n as u32).copy_from_slice(&d[..n]);
            0
        }
        None => 0x8010_0641,
    }
}
fn slot_delete(v: &mut Vita) -> u32 {
    let id = v.a(0);
    if v.fs.remove(&slot_path(id), false).is_ok() { 0 } else { 0x8010_0641 }
}
fn safe(v: &mut Vita, write: bool) -> u32 {
    let (p, n, off) = (v.a(0), v.a(1), v.a64(2));
    v.fs.create_dir_all("savedata0:sce_sys");
    let path = "savedata0:sce_sys/safemem.dat";
    if off + n as u64 > 65536 {
        return 0x8010_0600;
    }
    let m = v.mem;
    if write {
        return match v.fs.open(path, 0x202) {
            Ok(mut h) => h.write_at(off, m.slice(p, n)).map(|_| 0).unwrap_or_else(|e| e),
            Err(e) => e,
        };
    }
    let b = m.slice_mut(p, n);
    b.fill(0);
    if let Ok(mut h) = v.fs.open(path, 1) {
        h.read_at(off, b);
    }
    0
}
fn safe_save(v: &mut Vita) -> u32 {
    safe(v, true)
}
fn safe_load(v: &mut Vita) -> u32 {
    safe(v, false)
}
fn app_state(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.slice_mut(p, 0x80).fill(0);
    0
}
fn app_param_string(v: &mut Vita) -> u32 {
    // (processus, paramètre, texte, taille)
    let (k, p, n) = (v.a(1), v.a(2), v.a(3));
    let s = match k {
        8 | 9 => v.title.clone(),
        12 => v.fs.title_id.clone(),
        _ => String::new(),
    };
    let b = s.as_bytes();
    let c = b.len().min((n as usize).saturating_sub(1));
    v.mem.slice_mut(p, c as u32).copy_from_slice(&b[..c]);
    v.mem.w8(p + c as u32, 0);
    0
}
fn app_param_int(v: &mut Vita) -> u32 {
    let p = v.a(1);
    v.mem.w32(p, 0);
    0
}
/// Réservé aux applications système.
fn no_budget(_: &mut Vita) -> u32 {
    0x8080_2002
}
/// Lancement d'un autre programme : fin de celui-ci.
fn load_exec(v: &mut Vita) -> u32 {
    let p = v.mem.cstr(v.a(0));
    v.warn(&format!("lancement de {p} demandé : non géré, programme arrêté"));
    v.stop = true;
    v.blocked = true;
    0
}

// --- Réseau : absent ---

fn net_error(_: &mut Vita) -> u32 {
    0x8041_0132
}
fn net_state(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.w32(p, 0);
    0
}
fn net_errno(v: &mut Vita) -> u32 {
    v.kalloc(16)
}
fn bswap32(v: &mut Vita) -> u32 {
    v.a(0).swap_bytes()
}
fn bswap16(v: &mut Vita) -> u32 {
    (v.a(0) as u16).swap_bytes() as u32
}
fn not_found(_: &mut Vita) -> u32 {
    0x8055_0005
}

// --- Mouvement ---

const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
fn format_date(v: &mut Vita, zone: i32, rfc2822: bool) -> u32 {
    let (p, t) = (v.a(0), v.mem.r64(v.a(1)));
    let us = t.wrapping_sub(EPOCH) as i64 + zone as i64 * 60_000_000;
    let (d, r) = (us.div_euclid(86_400_000_000), us.rem_euclid(86_400_000_000));
    let (y, mo, da) = civil(d);
    let s = r / 1_000_000;
    let (sign, z) = (if zone < 0 { '-' } else { '+' }, zone.unsigned_abs());
    let hms = format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
    let txt = if rfc2822 {
        let w = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][d.rem_euclid(7) as usize];
        format!("{w}, {da:02} {} {y:04} {hms} {sign}{:02}{:02}", MONTHS[mo as usize - 1], z / 60, z % 60)
    } else {
        let z = if zone == 0 { "Z".into() } else { format!("{sign}{:02}:{:02}", z / 60, z % 60) };
        format!("{y:04}-{mo:02}-{da:02}T{hms}.{:02}{z}", r % 1_000_000 / 10_000)
    };
    for (i, b) in txt.bytes().chain([0]).enumerate() {
        v.mem.w8(p.wrapping_add(i as u32), b);
    }
    0
}
fn fmt2822(v: &mut Vita) -> u32 {
    format_date(v, v.a(2) as i32, true)
}
fn fmt2822_local(v: &mut Vita) -> u32 {
    format_date(v, 0, true)
}
fn fmt3339(v: &mut Vita) -> u32 {
    format_date(v, v.a(2) as i32, false)
}
fn fmt3339_local(v: &mut Vita) -> u32 {
    format_date(v, 0, false)
}
/// Date RFC 3339, ou RFC 2822 : microsecondes depuis 1970, en temps universel.
pub fn parse_date(t: &str) -> Option<i64> {
    let zone = |z: &str| -> Option<i64> {
        if matches!(z, "Z" | "z" | "" | "GMT" | "UT") {
            return Some(0);
        }
        let d: String = z.get(1..)?.chars().filter(char::is_ascii_digit).collect();
        let m = d.get(..2)?.parse::<i64>().ok()? * 60 + d.get(2..4)?.parse::<i64>().ok()?;
        Some(if z.starts_with('-') { -m } else { m })
    };
    let hms = |h: &str| -> Option<i64> {
        let p: Vec<i64> = h.split(':').map(|x| x.parse().ok()).collect::<Option<_>>()?;
        Some(p.first()? * 3600 + p.get(1)? * 60 + p.get(2).unwrap_or(&0))
    };
    if t.as_bytes().get(4) == Some(&b'-') {
        let n = |a: usize, b: usize| t.get(a..b)?.parse::<i64>().ok();
        let (d, s) = (days(n(0, 4)?, n(5, 7)?, n(8, 10)?), hms(t.get(11..19)?)?);
        let mut r = t.get(19..)?;
        let mut us = 0;
        if let Some(x) = r.strip_prefix('.') {
            let k = x.find(|c: char| !c.is_ascii_digit()).unwrap_or(x.len());
            us = format!("{:0<6}", &x[..k]).get(..6)?.parse::<i64>().ok()?;
            r = &x[k..];
        }
        return Some((d * 86400 + s - zone(r)? * 60) * 1_000_000 + us);
    }
    let w: Vec<&str> = t.split_whitespace().filter(|x| !x.ends_with(',')).collect();
    let m = MONTHS.iter().position(|x| w.get(1).is_some_and(|y| y.eq_ignore_ascii_case(x)))? as i64 + 1;
    let d = days(w.get(2)?.parse().ok()?, m, w[0].parse().ok()?);
    Some((d * 86400 + hms(w.get(3)?)? - zone(w.get(4).unwrap_or(&""))? * 60) * 1_000_000)
}
fn rtc_parse(v: &mut Vita) -> u32 {
    let p = v.a(0);
    match parse_date(&v.mem.cstr(v.a(1))) {
        Some(t) => {
            v.mem.w64(p, (t as u64).wrapping_add(EPOCH));
            0
        }
        None => 0x8025_100D,
    }
}
/// Réglages des capteurs : 0 zone morte, 1 correction d'inclinaison, 2 magnétomètre ; puis l'angle.
fn deadband_set(v: &mut Vita) -> u32 {
    v.k.motion[0] = (v.a(0) != 0) as u32;
    0
}
fn deadband_get(v: &mut Vita) -> u32 {
    v.k.motion[0]
}
fn tilt_set(v: &mut Vita) -> u32 {
    v.k.motion[1] = (v.a(0) != 0) as u32;
    0
}
fn tilt_get(v: &mut Vita) -> u32 {
    v.k.motion[1]
}
fn magneto_on(v: &mut Vita) -> u32 {
    v.k.motion[2] = 1;
    0
}
fn magneto_off(v: &mut Vita) -> u32 {
    v.k.motion[2] = 0;
    0
}
fn magneto_get(v: &mut Vita) -> u32 {
    v.k.motion[2]
}
fn angle_set(v: &mut Vita) -> u32 {
    v.k.motion[3] = v.fa(0).to_bits();
    0
}
fn angle_get(v: &mut Vita) -> u32 {
    let x = v.k.motion[3];
    v.e.cpu.s.set_s(0, x);
    x
}
fn orientation(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.mem.slice_mut(p, 12).fill(0);
    v.mem.w32(p + 8, 1.0f32.to_bits());
    0
}
fn motion_sensor(v: &mut Vita) -> u32 {
    let (p, n) = (v.a(0), v.a(1).min(64));
    let t = v.now_us();
    v.mem.slice_mut(p, 64 * n).fill(0);
    for i in 0..n {
        let q = p + 64 * i;
        v.mem.w32(q + 8, (-1.0f32).to_bits());
        v.mem.w32(q + 36, t as u32);
        v.mem.w32(q + 40, i);
        v.mem.w64(q + 48, t);
    }
    0
}
fn motion_state(v: &mut Vita) -> u32 {
    let p = v.a(0);
    let t = v.now_us();
    v.mem.slice_mut(p, 0xE0).fill(0);
    v.mem.w32(p, t as u32);
    // Console posée à plat : gravité vers le bas.
    v.mem.w32(p + 4 + 8, (-1.0f32).to_bits());
    // Orientation : quaternion et matrices unités.
    v.mem.w32(p + 28 + 12, 1.0f32.to_bits());
    for k in 0..2u32 {
        for i in 0..4u32 {
            v.mem.w32(p + 44 + 64 * k + 20 * i, 1.0f32.to_bits());
        }
    }
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceCtrlPeekBufferPositive", ctrl_peek),
    ("sceCtrlPeekBufferPositive2", ctrl_peek),
    ("sceCtrlReadBufferPositive", ctrl_read),
    ("sceCtrlReadBufferPositive2", ctrl_read),
    ("sceCtrlPeekBufferNegative", ctrl_peek_neg),
    ("sceCtrlPeekBufferNegative2", ctrl_peek_neg),
    ("sceCtrlReadBufferNegative", ctrl_read_neg),
    ("sceCtrlReadBufferNegative2", ctrl_read_neg),
    ("sceCtrlPeekBufferPositiveExt", ctrl_peek_ext),
    ("sceCtrlPeekBufferPositiveExt2", ctrl_peek_ext),
    ("sceCtrlReadBufferPositiveExt", ctrl_read_ext),
    ("sceCtrlReadBufferPositiveExt2", ctrl_read_ext),
    ("sceCtrlSetSamplingMode", ctrl_mode),
    ("sceCtrlSetSamplingModeExt", ctrl_mode),
    ("sceCtrlGetSamplingMode", ctrl_get_mode),
    ("sceCtrlGetControllerPortInfo", ctrl_ports),
    ("sceCtrlSetActuator", zero),
    ("sceCtrlSetLightBar", zero),
    ("sceCtrlSetRapidFire", zero),
    ("sceCtrlClearRapidFire", zero),
    ("sceCtrlIsMultiControllerSupported", zero),
    ("sceTouchPeek", touch),
    ("sceTouchRead", touch),
    ("sceTouchPeekRegion", touch),
    ("sceTouchReadRegion", touch),
    ("sceTouchGetPanelInfo", touch_info),
    ("sceTouchSetSamplingState", touch_state),
    ("sceTouchGetSamplingState", touch_get_state),
    ("sceTouchEnableTouchForce", zero),
    ("sceTouchDisableTouchForce", zero),
    ("sceDisplaySetFrameBuf", set_fb),
    ("_sceDisplaySetFrameBuf", set_fb),
    ("sceDisplayGetFrameBuf", get_fb),
    ("_sceDisplayGetFrameBuf", get_fb),
    ("sceDisplayWaitVblankStart", vb),
    ("sceDisplayWaitVblankStartCB", vb_cb),
    ("sceDisplayWaitVblankStartMulti", vb_multi),
    ("sceDisplayWaitVblankStartMultiCB", vb_multi_cb),
    ("sceDisplayWaitSetFrameBuf", flip),
    ("sceDisplayWaitSetFrameBufCB", flip_cb),
    ("sceDisplayWaitSetFrameBufMulti", flip_multi),
    ("sceDisplayWaitSetFrameBufMultiCB", flip_multi),
    ("sceDisplayGetVcount", vcount),
    ("sceDisplayGetVcountInternal", vcount),
    ("sceDisplayGetRefreshRate", refresh),
    ("sceDisplayGetPrimaryHead", zero),
    ("sceDisplayGetMaximumFrameBufResolution", max_res),
    ("sceDisplayRegisterVblankStartCallback", vb_register),
    ("sceDisplayUnregisterVblankStartCallback", vb_unregister),
    ("sceAudioOutOpenPort", audio_open),
    ("sceAudioOutReleasePort", audio_release),
    ("sceAudioOutOutput", audio_output),
    ("sceAudioOutSetVolume", audio_volume),
    ("sceAudioOutSetConfig", audio_config),
    ("sceAudioOutGetConfig", audio_get_config),
    ("sceAudioOutGetRestSample", audio_rest),
    ("sceAudioOutGetAdopt", one),
    ("sceAudioOutSetAlcMode", zero),
    ("sceAudioOutSetEffectType", zero),
    ("sceAudioInOpenPort", audio_open),
    ("sceAudioInReleasePort", audio_release),
    ("sceRtcGetTickResolution", rtc_res),
    ("sceRtcGetCurrentTick", rtc_tick),
    ("_sceRtcGetCurrentTick", rtc_tick),
    ("sceRtcGetCurrentNetworkTick", rtc_tick),
    ("sceRtcGetCurrentAdNetworkTick", rtc_tick),
    ("sceRtcGetCurrentClock", rtc_clock),
    ("sceRtcGetCurrentClockLocalTime", rtc_local),
    ("sceRtcConvertUtcToLocalTime", rtc_copy),
    ("sceRtcConvertLocalTimeToUtc", rtc_copy),
    ("sceRtcIsLeapYear", rtc_leap),
    ("sceRtcGetDaysInMonth", rtc_month),
    ("sceRtcGetDayOfWeek", rtc_dow),
    ("sceRtcCheckValid", rtc_check),
    ("sceRtcSetTick", rtc_set_tick),
    ("sceRtcGetTick", rtc_get_tick),
    ("sceRtcSetTime_t", rtc_set_time),
    ("sceRtcSetTime64_t", rtc_set_time64),
    ("sceRtcGetTime_t", rtc_get_time),
    ("sceRtcGetTime64_t", rtc_get_time64),
    ("sceRtcCompareTick", rtc_cmp),
    ("sceRtcTickAddTicks", add_us),
    ("sceRtcTickAddMicroseconds", add_us),
    ("sceRtcTickAddSeconds", add_s),
    ("sceRtcTickAddMinutes", add_min),
    ("sceRtcTickAddHours", add_h),
    ("sceRtcTickAddDays", add_d),
    ("sceRtcTickAddWeeks", add_w),
    ("sceRtcTickAddMonths", add_mon),
    ("sceRtcTickAddYears", add_y),
    ("scePowerGetBatteryLifePercent", percent),
    ("scePowerGetBatteryLifeTime", minutes),
    ("scePowerGetBatteryRemainCapacity", minutes),
    ("scePowerGetBatteryFullCapacity", minutes),
    ("scePowerGetBatterySOH", percent),
    ("scePowerGetBatteryTemp", temp),
    ("scePowerIsBatteryCharging", zero),
    ("scePowerIsBatteryExist", one),
    ("scePowerIsLowBattery", zero),
    ("scePowerIsPowerOnline", one),
    ("scePowerIsSuspendRequired", zero),
    ("scePowerGetArmClockFrequency", arm_clock),
    ("scePowerGetBusClockFrequency", bus_clock),
    ("scePowerGetGpuClockFrequency", gpu_clock),
    ("scePowerGetGpuXbarClockFrequency", gpu_clock),
    ("scePowerSetArmClockFrequency", zero),
    ("scePowerSetBusClockFrequency", zero),
    ("scePowerSetGpuClockFrequency", zero),
    ("scePowerSetGpuXbarClockFrequency", zero),
    ("scePowerSetUsingWireless", zero),
    ("scePowerGetUsingWireless", zero),
    ("scePowerSetConfigurationMode", zero),
    ("scePowerRequestSuspend", zero),
    ("scePowerRequestColdReset", zero),
    ("scePowerRequestStandby", zero),
    ("scePowerRequestDisplayOn", zero),
    ("scePowerRequestDisplayOff", zero),
    ("scePowerRegisterCallback", zero),
    ("scePowerUnregisterCallback", zero),
    ("sceSysmoduleLoadModule", sys_load),
    ("sceSysmoduleUnloadModule", sys_unload),
    ("sceSysmoduleIsLoaded", sys_loaded),
    ("sceSysmoduleLoadModuleInternal", sys_load),
    ("sceSysmoduleUnloadModuleInternal", sys_unload),
    ("sceSysmoduleIsLoadedInternal", sys_loaded),
    ("sceSysmoduleLoadModuleInternalWithArg", sys_load),
    ("sceSysmoduleUnloadModuleInternalWithArg", sys_unload),
    ("sceCommonDialogUpdate", zero),
    ("sceCommonDialogSetConfigParam", zero),
    ("sceCommonDialogIsRunning", dlg_status),
    ("sceMsgDialogInit", msg_init),
    ("sceMsgDialogGetStatus", dlg_status),
    ("sceMsgDialogGetResult", msg_result),
    ("sceMsgDialogClose", dlg_close),
    ("sceMsgDialogAbort", dlg_close),
    ("sceMsgDialogTerm", dlg_term),
    ("sceMsgDialogProgressBarInc", zero),
    ("sceMsgDialogProgressBarSetValue", zero),
    ("sceMsgDialogProgressBarSetMsg", zero),
    ("sceImeDialogInit", generic_init),
    ("sceImeDialogGetStatus", dlg_status),
    ("sceImeDialogGetResult", ime_result),
    ("sceImeDialogAbort", dlg_close),
    ("sceImeDialogTerm", dlg_term),
    ("sceNetCheckDialogInit", generic_init),
    ("sceNetCheckDialogGetStatus", dlg_status),
    ("sceNetCheckDialogGetResult", net_result),
    ("sceNetCheckDialogAbort", dlg_close),
    ("sceNetCheckDialogTerm", dlg_term),
    ("sceSaveDataDialogInit", generic_init),
    ("sceSaveDataDialogGetStatus", dlg_status),
    ("sceSaveDataDialogGetResult", generic_result),
    ("sceSaveDataDialogAbort", dlg_close),
    ("sceSaveDataDialogTerm", dlg_term),
    ("sceAppUtilInit", app_init),
    ("sceAppUtilShutdown", zero),
    ("sceAppUtilSystemParamGetInt", sys_param),
    ("sceAppUtilSystemParamGetString", sys_string),
    ("sceAppUtilAppParamGetInt", app_param_int),
    ("sceAppUtilReceiveAppEvent", no_event),
    ("sceAppUtilMusicMount", zero),
    ("sceAppUtilPhotoMount", zero),
    ("sceAppUtilCacheMount", zero),
    ("sceAppUtilSaveDataDataSave", data_save),
    ("sceAppUtilSaveDataDataRemove", data_remove),
    ("sceAppUtilSaveDataSlotCreate", slot_create),
    ("sceAppUtilSaveDataSlotDelete", slot_delete),
    ("sceAppUtilSaveDataSlotSetParam", slot_set),
    ("sceAppUtilSaveDataSlotGetParam", slot_get),
    ("sceAppUtilSaveSafeMemory", safe_save),
    ("sceAppUtilLoadSafeMemory", safe_load),
    ("sceAppMgrGetAppState", app_state),
    ("_sceAppMgrGetAppState", app_state),
    ("sceAppMgrReceiveSystemEvent", no_event),
    ("sceAppMgrAppParamGetString", app_param_string),
    ("sceAppMgrAppParamGetInt", app_param_int),
    ("sceAppMgrGetBudgetInfo", no_budget),
    ("sceAppMgrLoadExec", load_exec),
    ("_sceAppMgrLoadExec", load_exec),
    ("sceAppMgrLaunchAppByUri", zero),
    ("sceAppMgrAcquireBgmPort", zero),
    ("sceAppMgrReleaseBgmPort", zero),
    ("sceAppMgrSetInfobarState", zero),
    ("sceAppMgrUmount", zero),
    ("sceShellUtilInitEvents", zero),
    ("sceShellUtilLock", zero),
    ("sceShellUtilUnlock", zero),
    ("sceShellUtilRegisterSdMountCallback", zero),
    ("sceNetInit", zero),
    ("sceNetTerm", zero),
    ("sceNetShowNetstat", net_error),
    ("sceNetSocket", net_error),
    ("sceNetConnect", net_error),
    ("sceNetBind", net_error),
    ("sceNetListen", net_error),
    ("sceNetAccept", net_error),
    ("sceNetSend", net_error),
    ("sceNetSendto", net_error),
    ("sceNetRecv", net_error),
    ("sceNetRecvfrom", net_error),
    ("sceNetSocketClose", net_error),
    ("sceNetSetsockopt", net_error),
    ("sceNetResolverCreate", net_error),
    ("sceNetErrnoLoc", net_errno),
    ("sceNetHtonl", bswap32),
    ("sceNetNtohl", bswap32),
    ("sceNetHtons", bswap16),
    ("sceNetNtohs", bswap16),
    ("sceNetCtlInit", zero),
    ("sceNetCtlTerm", zero),
    ("sceNetCtlInetGetState", net_state),
    ("sceNetCtlInetGetInfo", net_error),
    ("sceNetCtlInetRegisterCallback", zero),
    ("sceNetCtlInetUnregisterCallback", zero),
    ("sceNetCtlCheckCallback", zero),
    ("sceHttpInit", net_error),
    ("sceHttpTerm", zero),
    ("sceSslInit", net_error),
    ("sceNpInit", zero),
    ("sceNpTerm", zero),
    ("sceNpManagerGetNpId", not_found),
    ("sceMotionStartSampling", zero),
    ("sceMotionStopSampling", zero),
    ("sceMotionGetState", motion_state),
    ("sceMotionReset", zero),
    ("sceMotionSetAngleThreshold", angle_set),
    ("sceMotionGetAngleThreshold", angle_get),
    ("sceMotionSetDeadband", deadband_set),
    ("sceMotionGetDeadband", deadband_get),
    ("sceMotionSetTiltCorrection", tilt_set),
    ("sceMotionGetTiltCorrection", tilt_get),
    ("sceMotionMagnetometerOn", magneto_on),
    ("sceMotionMagnetometerOff", magneto_off),
    ("sceMotionGetMagnetometerState", magneto_get),
    ("sceMotionGetBasicOrientation", orientation),
    ("sceMotionGetSensorState", motion_sensor),
    ("sceRtcFormatRFC2822", fmt2822),
    ("sceRtcFormatRFC2822LocalTime", fmt2822_local),
    ("sceRtcFormatRFC3339", fmt3339),
    ("sceRtcFormatRFC3339LocalTime", fmt3339_local),
    ("sceRtcParseDateTime", rtc_parse),
    ("sceRtcParseRFC3339", rtc_parse),
    ("sceScreenShotDisable", zero),
    ("sceScreenShotEnable", zero),
    ("sceScreenShotSetOverlayImage", zero),
    ("sceScreenShotSetParam", zero),
];
