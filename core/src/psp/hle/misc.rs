//! Écran, manette, horloge, alimentation, UMD, modules, interruptions et divers.
use super::thread::{put_struct, Rec, W};
use super::*;

pub struct Ctrl {
    pub cycle: u32,
    pub mode: u32,
    pub last: u32,
    pub make: u32,
    pub brk: u32,
    pub press: u32,
    pub release: u32,
    pub latch_n: u32,
    /// Échantillons pas encore lus.
    pub fresh: u32,
    pub time: u32,
    pub x: u8,
    pub y: u8,
    pub buttons: u32,
    pub idle: (u32, u32),
    pub history: Vec<(u32, u32, u8, u8)>,
}
impl Ctrl {
    pub fn new() -> Ctrl {
        Ctrl { cycle: 0, mode: 0, last: 0, make: 0, brk: 0, press: 0, release: u32::MAX, latch_n: 0, fresh: 0, time: 0, x: 128, y: 128, buttons: 0, idle: (u32::MAX, u32::MAX), history: Vec::new() }
    }
}

/// Mersenne Twister 19937.
pub struct Mt {
    s: [u32; 624],
    i: usize,
}
impl Mt {
    pub fn new(seed: u32) -> Mt {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1812433253u32.wrapping_mul(s[i - 1] ^ s[i - 1] >> 30).wrapping_add(i as u32);
        }
        Mt { s, i: 624 }
    }
    pub fn next(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = self.s[k] & 0x8000_0000 | self.s[(k + 1) % 624] & 0x7FFF_FFFF;
                self.s[k] = self.s[(k + 397) % 624] ^ y >> 1 ^ if y & 1 != 0 { 0x9908_B0DF } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9D2C_5680;
        y ^= y << 15 & 0xEFC6_0000;
        y ^ y >> 18
    }
}

impl Psp {
    // --- Écran ---

    pub fn display_vblank(&mut self) {
        if let Some((a, s, f)) = self.k.display.next.take() {
            if a != self.k.display.addr {
                self.k.display.flips += 1;
            }
            let d = &mut self.k.display;
            d.addr = a;
            d.stride = s;
            d.fmt = f;
        }
        self.sample_pad();
        let l: Vec<(u32, u32, u32)> = self
            .objs
            .values()
            .filter_map(|o| match o {
                Obj::Thread(t) if t.wait.active && t.wait.kind == W::Vblank => Some((t.id, t.wait.d[0], t.prio)),
                _ => None,
            })
            .collect();
        let mut l = l;
        l.sort_by_key(|x| x.0);
        for (th, n, _) in l {
            if n <= 1 {
                self.wake(th, 0);
            } else if let Some(t) = self.thread_mut(th) {
                t.wait.d[0] -= 1;
            }
        }
        // Les attentes suspendues par un rappel comptent aussi les retours de trame.
        for o in self.objs.values_mut() {
            if let Obj::Thread(t) = o {
                for f in t.frames.iter_mut().filter(|f| f.wait.kind == W::Vblank) {
                    if f.wait.d[0] <= 1 {
                        f.wait.expired = true;
                    } else {
                        f.wait.d[0] -= 1;
                    }
                }
            }
        }
    }

    /// Image courante copiée depuis la mémoire vidéo.
    pub fn present(&mut self) {
        if self.k.display.addr == 0 {
            return;
        }
        if let Some(g) = self.ge.gpu.as_mut() {
            // Avec une vue, l'image reste sur le processeur graphique ; sinon elle revient en mémoire (accès surveillé).
            let d = &self.k.display;
            if g.present(d.addr, d.stride, d.fmt) {
                return;
            }
        }
        let f = self.grab_frame();
        if let Some(v) = self.ge.gpu.as_ref().and_then(|g| g.has_view()) {
            v.upload(&f, 480, 272);
        }
        self.frame = f;
    }
    pub fn grab_frame(&mut self) -> Vec<u32> {
        let (addr, stride, fmt) = match self.k.display.next {
            Some(n) if self.k.display.addr == 0 => n,
            _ => (self.k.display.addr, self.k.display.stride, self.k.display.fmt),
        };
        let mut out = vec![0xFF00_0000u32; 480 * 272];
        if addr == 0 {
            return out;
        }
        let bpp = if fmt == 3 { 4 } else { 2 };
        for y in 0..272u32 {
            let row = self.mem.slice(addr.wrapping_add(y * stride * bpp), 480 * bpp);
            let o = &mut out[(y * 480) as usize..(y as usize + 1) * 480];
            if fmt == 3 {
                for (d, s) in o.iter_mut().zip(row.chunks_exact(4)) {
                    *d = u32::from_le_bytes(s.try_into().unwrap()) | 0xFF00_0000;
                }
            } else {
                for (d, s) in o.iter_mut().zip(row.chunks_exact(2)) {
                    *d = crate::psp::ge::expand(u16::from_le_bytes(s.try_into().unwrap()) as u32, fmt) | 0xFF00_0000;
                }
            }
        }
        out
    }
    pub fn in_vblank(&self) -> bool {
        self.vblanks > 0 && (self.cycles - self.last_vblank) < self.us(731)
    }
    pub fn hcount(&self) -> u64 {
        // 286 lignes par image ; la ligne 0 suit le retour de trame.
        let line_us = FRAME_US / 286.0;
        let us = (self.cycles - self.last_vblank) as f64 / self.mhz as f64;
        let l = (us / line_us) as u64;
        (l + 272) % 286
    }

    // --- Manette ---

    pub fn sample_pad(&mut self) {
        let b = self.buttons;
        let now = self.now_us() as u32;
        // Bits 16-23 et 24-31 : stick (signés, 0 au centre).
        let (sx, sy) = ((b >> 16) as u8 as i8, (b >> 24) as u8 as i8);
        let c = &mut self.k.ctrl;
        let nb = b & 0xF3F9;
        c.make |= nb & !c.last;
        c.brk |= !nb & c.last;
        c.press |= nb;
        c.release |= !nb;
        c.last = nb;
        c.latch_n += 1;
        c.buttons = nb;
        c.x = (sx as i32 + 128).clamp(0, 255) as u8;
        c.y = (sy as i32 + 128).clamp(0, 255) as u8;
        c.time = now;
        c.fresh = (c.fresh + 1).min(64);
        let (x, y) = if c.mode == 0 { (128, 128) } else { (c.x, c.y) };
        c.history.push((now, nb, x, y));
        if c.history.len() > 64 {
            c.history.remove(0);
        }
        for th in self.waiters(W::Ctrl, 0, false) {
            let d = self.thread(th).unwrap().wait.d;
            if d[3] != 0 {
                let n = self.latch_write(d[1], d[2]);
                self.wake(th, n);
            } else {
                let n = self.ctrl_write(d[1], d[2], false);
                self.wake(th, n);
            }
        }
    }
    /// Échantillons écrits (du plus ancien au plus récent) ; rend leur nombre.
    fn ctrl_write(&mut self, at: u32, n: u32, neg: bool) -> u32 {
        let neg = neg || n >> 31 != 0;
        let n = n & 0x7FFF_FFFF;
        let k = (self.k.ctrl.fresh.max(1)).min(n);
        let len = self.k.ctrl.history.len();
        for i in 0..k as usize {
            let idx = len.wrapping_sub(k as usize).wrapping_add(i);
            let (t, b, x, y) = self.k.ctrl.history.get(idx).copied().unwrap_or((0, 0, 128, 128));
            let a = at + 16 * i as u32;
            self.mem.w32(a, t);
            self.mem.w32(a + 4, if neg { !b } else { b });
            self.mem.w8(a + 8, x);
            self.mem.w8(a + 9, y);
            for j in 10..16 {
                self.mem.w8(a + j, 0);
            }
        }
        self.k.ctrl.fresh = 0;
        k
    }
    fn latch_write(&mut self, at: u32, reset: u32) -> u32 {
        let c = &mut self.k.ctrl;
        for (i, v) in [c.make, c.brk, c.press, c.release].iter().enumerate() {
            self.mem.w32(at + 4 * i as u32, *v);
        }
        let n = c.latch_n;
        if reset != 0 {
            c.make = 0;
            c.brk = 0;
            c.press = 0;
            c.release = 0;
            c.latch_n = 0;
        }
        n
    }

    // --- UMD ---

    fn umd_state(&self) -> u32 {
        if self.k.disc.is_none() {
            return 1;
        }
        if self.k.umd_active {
            0x32
        } else {
            0x02 | 0x10
        }
    }
    pub fn umd_process(&mut self) {
        let st = self.umd_state();
        for th in self.waiters(W::Umd, 0, false) {
            let d = self.thread(th).unwrap().wait.d;
            if d[0] & st != 0 {
                self.wake(th, 0);
            }
        }
    }
    pub fn umd_event(&mut self) {
        let cb = self.k.umd_cb;
        let st = self.umd_state();
        if cb != 0 {
            self.notify_callback(cb, st);
        }
        self.umd_process();
    }
}

fn ok(p: &mut Psp) {
    p.ret(0);
}

// --- Écran ---

fn d_set_mode(p: &mut Psp) {
    let (m, w, h) = (p.a(0), p.a(1), p.a(2));
    if m != 0 {
        return p.ret(0x8000_0107);
    }
    if w != 480 || h != 272 {
        return p.ret(0x8000_0104);
    }
    p.k.display.mode = m;
    p.ret(0);
}
fn d_set_fb(p: &mut Psp) {
    let (addr, stride, fmt, sync) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if sync > 1 {
        return p.ret(0x8000_0107);
    }
    if addr != 0 && !p.mem.valid(addr) {
        return p.ret(0x8000_0103);
    }
    if addr & 15 != 0 {
        return p.ret(0x8000_0103);
    }
    if stride & 63 != 0 || (stride == 0 && addr != 0) {
        return p.ret(0x8000_0104);
    }
    if fmt > 3 {
        return p.ret(0x8000_0108);
    }
    if sync == 0 {
        // Immédiat : mêmes format et largeur seulement.
        if p.k.display.set && (fmt != p.k.display.fmt || stride != p.k.display.stride) {
            return p.ret(0x8000_0107);
        }
        if p.k.display.addr != addr {
            p.k.display.flips += 1;
        }
        p.k.display.addr = addr;
        p.k.display.stride = stride;
        p.k.display.fmt = fmt;
        p.k.display.set = true;
        p.k.display.next = None;
    } else {
        p.k.display.next = Some((addr, stride, fmt));
        if !p.k.display.set {
            p.k.display.set = true;
        }
    }
    p.ret(0);
}
fn d_get_fb(p: &mut Psp) {
    let (a, s, f, latch) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if latch > 1 {
        return p.ret(0x8000_0107);
    }
    let d = &p.k.display;
    let v = match (latch, d.next) {
        (1, Some(n)) => n,
        _ => (d.addr, d.stride, d.fmt),
    };
    if p.mem.valid(a) {
        p.mem.w32(a, v.0);
    }
    if p.mem.valid(s) {
        p.mem.w32(s, v.1);
    }
    if p.mem.valid(f) {
        p.mem.w32(f, v.2);
    }
    p.ret(0);
}
fn d_wait(p: &mut Psp, start: bool, n: u32, cb: bool) {
    if n == 0 {
        return p.ret(0x8000_01FE);
    }
    if !p.can_wait() {
        return;
    }
    if !start && p.in_vblank() {
        p.ret(1);
        p.eat_us(5);
        if cb {
            super::thread::after_cb(p);
        }
        return;
    }
    p.ret(0);
    p.wait(W::Vblank, 0, [n, 0, 0, 0], 0, cb);
}

// --- Manette ---

fn c_read(p: &mut Psp, peek: bool, neg: bool) {
    let (at, n) = (p.a(0), p.a(1));
    if n > 64 || n == 0 {
        return p.ret(if n > 64 { 0x8000_0104 } else if peek { 0 } else { 0x8000_0104 });
    }
    if !peek && p.in_intr.is_some() {
        return p.ret(err::ILLEGAL_CONTEXT);
    }
    if peek || p.k.ctrl.fresh > 0 {
        let fresh = p.k.ctrl.fresh;
        let k = p.ctrl_write(at, n, neg);
        if peek {
            p.k.ctrl.fresh = fresh;
        }
        p.ret(if peek { n.min(k.max(1)) } else { k });
        return;
    }
    if !p.can_wait() {
        return;
    }
    p.wait(W::Ctrl, 0, [0, at, n | (neg as u32) << 31, 0], 0, false);
}

// --- Horloge ---

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}
fn civil(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, doy - (153 * mp + 2) / 5 + 1)
}
/// Microsecondes entre le 1er janvier de l'an 1 et 1970.
const EPOCH: u64 = 62_135_596_800_000_000;

#[derive(Clone, Copy)]
struct Date {
    y: u16,
    mo: u16,
    d: u16,
    h: u16,
    mi: u16,
    s: u16,
    us: u32,
}
impl Date {
    fn read(p: &Psp, a: u32) -> Date {
        let m = &p.mem;
        Date { y: m.r16(a), mo: m.r16(a + 2), d: m.r16(a + 4), h: m.r16(a + 6), mi: m.r16(a + 8), s: m.r16(a + 10), us: m.r32(a + 12) }
    }
    fn bytes(&self) -> [u8; 16] {
        let mut b = [0; 16];
        for (i, v) in [self.y, self.mo, self.d, self.h, self.mi, self.s].iter().enumerate() {
            b[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        b[12..].copy_from_slice(&self.us.to_le_bytes());
        b
    }
    fn tick(&self) -> u64 {
        let days = days_from_civil(self.y as i64, self.mo as i64, self.d as i64);
        let s = days * 86400 + self.h as i64 * 3600 + self.mi as i64 * 60 + self.s as i64;
        (s as u64).wrapping_mul(1_000_000).wrapping_add(self.us as u64).wrapping_add(EPOCH)
    }
    fn from_tick(t: u64) -> Date {
        let us = (t % 1_000_000) as u32;
        let s = (t / 1_000_000) as i64 - (EPOCH / 1_000_000) as i64;
        let (y, m, d) = civil(s.div_euclid(86400));
        let r = s.rem_euclid(86400);
        Date { y: y as u16, mo: m as u16, d: d as u16, h: (r / 3600) as u16, mi: (r / 60 % 60) as u16, s: (r % 60) as u16, us }
    }
}
/// Date (16 octets) d'un nombre de secondes depuis 1970.
pub fn date_of(secs: i64) -> [u8; 16] {
    Date::from_tick((secs as u64).wrapping_mul(1_000_000).wrapping_add(EPOCH)).bytes()
}
fn leap(y: u32) -> bool {
    y % 4 == 0 && y % 100 != 0 || y % 400 == 0
}
fn days_in(y: u32, m: u32) -> u32 {
    match m {
        2 => 28 + leap(y) as u32,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}
fn now_tick(p: &Psp) -> u64 {
    EPOCH + p.k.rtc_offset + p.now_us()
}
fn rtc_add(p: &mut Psp, scale: i64, wide: bool) {
    let (d, s) = (p.a(0), p.a(1));
    let n = if wide { p.a64(2) as i64 } else { p.a(2) as i32 as i64 };
    if !p.mem.valid(d) || !p.mem.valid(s) {
        return p.ret(u32::MAX);
    }
    let t = p.mem.r64(s).wrapping_add(n.wrapping_mul(scale) as u64);
    p.mem.w64(d, t);
    p.ret(0);
}
fn rtc_add_months(p: &mut Psp, years: bool) {
    let (d, s, n) = (p.a(0), p.a(1), p.a(2) as i32 as i64);
    let t = p.mem.r64(s);
    let mut x = Date::from_tick(t);
    let m = x.y as i64 * 12 + x.mo as i64 - 1 + if years { n * 12 } else { n };
    let y = m.div_euclid(12).clamp(1, 9999);
    x.y = y as u16;
    x.mo = m.rem_euclid(12) as u16 + 1;
    x.d = x.d.min(days_in(x.y as u32, x.mo as u32) as u16);
    p.mem.w64(d, x.tick());
    p.ret(0);
}
fn rtc_check(x: &Date) -> u32 {
    if x.y == 0 || x.y > 9999 {
        0x8002_01A0u32.wrapping_neg()
    } else {
        0
    }
}
fn rtc_valid(p: &mut Psp) {
    let x = Date::read(p, p.a(0));
    let v: i32 = if x.y < 1 || x.y > 9999 {
        -1
    } else if x.mo < 1 || x.mo > 12 {
        -2
    } else if x.d < 1 || x.d as u32 > days_in(x.y as u32, x.mo as u32) {
        -3
    } else if x.h > 23 {
        -4
    } else if x.mi > 59 {
        -5
    } else if x.s > 59 {
        -6
    } else if x.us > 999_999 {
        -7
    } else {
        0
    };
    p.ret(v as u32);
}
fn rtc_set_tick(p: &mut Psp) {
    let (d, t) = (p.a(0), p.a(1));
    if !p.mem.valid(d) || !p.mem.valid(t) {
        return p.ret(0x8000_0103);
    }
    let x = Date::from_tick(p.mem.r64(t));
    p.mem.write(d, &x.bytes());
    p.ret(0);
}
fn rtc_get_tick(p: &mut Psp) {
    let (d, t) = (p.a(0), p.a(1));
    if !p.mem.valid(d) || !p.mem.valid(t) {
        return p.ret(0x8000_0103);
    }
    let x = Date::read(p, d);
    if x.y < 1 || x.y > 9999 || x.mo < 1 || x.mo > 12 || x.d < 1 || x.d as u32 > days_in(x.y as u32, x.mo as u32) || x.h > 23 || x.mi > 59 || x.s > 59 || x.us > 999_999 {
        return p.ret(0x8000_0107 - 0);
    }
    p.mem.w64(t, x.tick());
    p.ret(0);
}
fn rtc_format(p: &mut Psp, rfc3339: bool, tz: Option<i32>) {
    let (out, t) = (p.a(0), p.a(1));
    if !p.mem.valid(out) || !p.mem.valid(t) {
        return p.ret(0x8000_0103);
    }
    let tz = tz.unwrap_or(p.a(2) as i32);
    let tick = p.mem.r64(t).wrapping_add((tz as i64 * 60_000_000) as u64);
    let x = Date::from_tick(tick);
    let (sg, a) = if tz < 0 { ('-', -tz) } else { ('+', tz) };
    let s = if rfc3339 {
        let z = if tz == 0 { "Z".to_string() } else { format!("{sg}{:02}:{:02}", a / 60, a % 60) };
        format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:02}{z}", x.y, x.mo, x.d, x.h, x.mi, x.s, x.us / 10000)
    } else {
        let wd = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][(days_from_civil(x.y as i64, x.mo as i64, x.d as i64) + 4).rem_euclid(7) as usize];
        let mo = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][(x.mo as usize).clamp(1, 12) - 1];
        format!("{wd}, {:02} {mo} {:04} {:02}:{:02}:{:02} {sg}{:02}{:02}", x.d, x.y, x.h, x.mi, x.s, a / 60, a % 60)
    };
    p.mem.write(out, format!("{s}\0").as_bytes());
    p.ret(0);
}
fn rtc_unix(p: &mut Psp, set: bool, unit: u64, base: u64, wide: bool) {
    let d = p.a(0);
    if set {
        let t = if wide { if unit == 1 { p.a64(2) } else { p.a64(2) } } else { p.a(1) as u64 };
        let x = Date::from_tick(if unit == 0 { t / 10 } else { t.wrapping_mul(unit) }.wrapping_add(base));
        p.mem.write(d, &x.bytes());
    } else {
        let at = p.a(1);
        let x = Date::read(p, d);
        let t = x.tick().wrapping_sub(base);
        let v = if unit == 0 { t.wrapping_mul(10) } else { t / unit };
        if wide {
            p.mem.w64(at, v);
        } else {
            p.mem.w32(at, v as u32);
        }
    }
    p.ret(0);
}
/// Date de 1601 (fichiers Windows).
const WIN32: u64 = EPOCH - 11_644_473_600_000_000;

// --- Modules ---

fn m_load(p: &mut Psp) {
    let path = p.mem.cstr(p.a(0)).unwrap_or_default();
    let data = match p.locate(&path) {
        super::io::Loc::Host(f) => std::fs::read(f).ok(),
        super::io::Loc::Disc(f) => p.k.disc.as_mut().and_then(|d| d.read_file(&f)),
        _ => None,
    };
    load_data(p, data, &path);
}
fn load_data(p: &mut Psp, data: Option<Vec<u8>>, path: &str) {
    let Some(data) = data else { return p.ret(0x8002_0001) };
    match p.load_module(&data, path) {
        Ok(id) => p.ret(id),
        Err(e) => {
            // Bibliothèque chiffrée : ses fonctions sont simulées, un module vide suffit.
            p.warn(&format!("module {path} : {e}, module vide à la place"));
            let name = path.rsplit('/').next().unwrap_or(path).to_string();
            let m = Module {
                name,
                path: path.into(),
                attr: 0,
                version: 0x0101,
                gp: 0,
                base: 0,
                size: 0,
                entry: 0,
                start: 0,
                stop: 0,
                start_params: 0,
                stop_params: 0,
                status: 4,
                block: 0,
                segs: Vec::new(),
                fake: true,
                text: 0,
                data: 0,
                bss: 0,
            };
            let id = p.new_obj(Obj::Module(Box::new(m)));
            p.ret(id);
        }
    }
    p.eat_us(500);
}
fn m_load_id(p: &mut Psp) {
    let id = p.a(0);
    let Some(f) = p.k.io.fds.get(&id) else { return p.ret(0x8002_0323) };
    let path = f.path.clone();
    let mut data = Vec::new();
    let tmp = p.k.user.alloc(0x10000, 256, Where::High, "tmp");
    if let Some(t) = tmp {
        loop {
            let n = p.io_read(id, t, 0x10000) as i64;
            if n <= 0 {
                break;
            }
            data.extend_from_slice(p.mem.slice(t, n as u32));
        }
        p.k.user.free(t);
    }
    load_data(p, Some(data), &path);
}
fn m_start(p: &mut Psp) {
    let (id, len, argp, stat) = (p.a(0), p.a(1), p.a(2), p.a(3));
    let Some(Obj::Module(m)) = p.objs.get_mut(&id) else { return p.ret(0x8002_012E) };
    m.status = 1;
    if m.fake || (m.start == 0 && m.entry == 0) {
        if stat != 0 {
            p.mem.w32(stat, 0);
        }
        return p.ret(id);
    }
    let entry = if m.start != 0 { m.start } else { m.entry };
    let (gp, params) = (m.gp, m.start_params);
    let (mut prio, mut stack) = (0x20, 0x4_0000);
    if params != 0 {
        prio = p.mem.r32(params + 4);
        stack = p.mem.r32(params + 8).max(0x1000);
    }
    let Ok(t) = p.create_thread("SceModmgrStart", entry, prio.clamp(8, 0x77), stack, 0x8000_00FF, gp) else { return p.ret(err::NO_MEMORY) };
    let args = if argp != 0 { p.mem.slice(argp, len).to_vec() } else { Vec::new() };
    p.start_thread_raw(t, &args);
    p.thread_mut(t).unwrap().module = id;
    p.ret(id);
    // L'appelant attend la fin de module_start.
    if p.can_wait() {
        p.wait(W::ThreadEnd, t, [0; 4], 0, false);
        let th = p.cur;
        p.k.net.insert(format!("modstart{th}"), stat);
        if let Some(x) = p.thread_mut(th) {
            x.wait.kind = W::Module;
            x.wait.d = [id, t, stat, 0];
            x.wait.id = t;
        }
        // Réveil : fin du fil (voir thread_module_done), sondée par événement.
        p.schedule_us(50, Ev::Mpeg(0x8000_0000 | t));
    }
}
impl Psp {
    /// Fils de démarrage ou d'arrêt de modules terminés : leurs appelants reprennent.
    pub fn module_poll(&mut self, t: u32) {
        let done = self.thread(t).map(|x| x.status == super::thread::DORMANT).unwrap_or(true);
        if !done {
            self.schedule_us(50, Ev::Mpeg(0x8000_0000 | t));
            return;
        }
        let st = self.thread(t).map(|x| x.exit_status).unwrap_or(0);
        for th in self.waiters(W::Module, t, false) {
            let d = self.thread(th).unwrap().wait.d;
            if d[2] != 0 {
                self.mem.w32(d[2], st);
            }
            self.wake(th, d[0]);
        }
        self.delete_thread(t);
    }
}
fn m_stop(p: &mut Psp) {
    let (id, stat) = (p.a(0), p.a(3));
    let Some(Obj::Module(m)) = p.objs.get_mut(&id) else { return p.ret(0x8002_012E) };
    if m.status == 3 {
        return p.ret(0x8002_0135);
    }
    m.status = 3;
    if stat != 0 {
        p.mem.w32(stat, 0);
    }
    p.ret(0);
}
fn m_unload(p: &mut Psp) {
    let id = p.a(0);
    let Some(Obj::Module(m)) = p.objs.get(&id) else { return p.ret(0x8002_012E) };
    let b = m.block;
    if b != 0 {
        p.k.user.free(b);
    }
    p.objs.remove(&id);
    p.ret(id);
}
fn module_at(p: &Psp, a: u32) -> Option<u32> {
    let a = a & 0x3FFF_FFFF;
    p.objs.iter().find_map(|(&id, o)| match o {
        Obj::Module(m) if m.segs.iter().any(|s| a >= s.0 && a < s.0 + s.1) => Some(id),
        _ => None,
    })
}
fn m_id_by_addr(p: &mut Psp) {
    let v = module_at(p, p.a(0)).unwrap_or(0x8002_012E);
    p.ret(v);
}
fn m_id(p: &mut Psp) {
    let v = module_at(p, p.e.cpu.s.r[31]).unwrap_or(p.k.main_module);
    p.ret(v);
}
fn m_query(p: &mut Psp) {
    let (id, at) = (p.a(0), p.a(1));
    let Some(Obj::Module(m)) = p.objs.get(&id) else { return p.ret(0x8002_012E) };
    let mut r = Rec::new(96);
    r.0.extend_from_slice(&[m.segs.len() as u8, 0, 0, 0]);
    for i in 0..4 {
        r = r.u(m.segs.get(i).map(|s| s.0).unwrap_or(0));
    }
    for i in 0..4 {
        r = r.u(m.segs.get(i).map(|s| s.1).unwrap_or(0));
    }
    r = r.u(m.entry).u(m.gp).u(m.base).u(m.text).u(m.data).u(m.bss).u(m.attr | m.version << 16);
    let mut b = r.0;
    let mut n = [0u8; 28];
    for (i, c) in m.name.bytes().take(27).enumerate() {
        n[i] = c;
    }
    b.extend_from_slice(&n);
    put_struct(p, at, &b);
    p.ret(0);
}
fn m_id_list(p: &mut Psp) {
    let (at, size, out) = (p.a(0), p.a(1), p.a(2));
    let mut l: Vec<u32> = p.objs.iter().filter_map(|(&i, o)| matches!(o, Obj::Module(_)).then_some(i)).collect();
    l.sort();
    for (i, id) in l.iter().enumerate().take(size as usize / 4) {
        p.mem.w32(at + 4 * i as u32, *id);
    }
    p.mem.w32(out, l.len() as u32);
    p.ret(0);
}
fn m_self_stop(p: &mut Psp) {
    p.exit_thread(0, true);
}

fn exit_game(p: &mut Psp) {
    p.stop = true;
    p.ret(0);
}

// --- Interruptions ---

fn cpu_suspend(p: &mut Psp) {
    let v = p.intr_enabled as u32;
    p.intr_enabled = false;
    p.ret(v);
}
fn cpu_resume(p: &mut Psp) {
    let v = p.a(0);
    p.intr_enabled = v != 0;
    p.resched = true;
}
fn sub_register(p: &mut Psp) {
    let (n, sub, func, arg) = (p.a(0), p.a(1), p.a(2), p.a(3));
    if n >= 67 {
        return p.ret(0x8002_0065);
    }
    if sub >= 32 {
        return p.ret(0x8002_0065);
    }
    if p.k.subintr.get(&(n, sub)).is_some_and(|s| s.func != 0) {
        return p.ret(0x8002_0067);
    }
    let en = p.k.subintr.get(&(n, sub)).is_some_and(|s| s.enabled);
    let gp = p.gp();
    p.k.subintr.insert((n, sub), SubIntr { func, arg, enabled: en, gp });
    p.ret(0);
}
fn sub_release(p: &mut Psp) {
    let (n, sub) = (p.a(0), p.a(1));
    if n >= 67 || sub >= 32 {
        return p.ret(0x8002_0065);
    }
    match p.k.subintr.remove(&(n, sub)) {
        Some(_) => p.ret(0),
        None => p.ret(0x8002_0068),
    }
}
fn sub_enable(p: &mut Psp, on: bool) {
    let (n, sub) = (p.a(0), p.a(1));
    if n >= 67 || sub >= 32 {
        return p.ret(0x8002_0065);
    }
    let e = p.k.subintr.entry((n, sub)).or_insert(SubIntr { func: 0, arg: 0, enabled: false, gp: 0 });
    e.enabled = on;
    p.ret(0);
}

// --- Utilitaires ---

fn gettimeofday(p: &mut Psp) {
    let (tv, tz) = (p.a(0), p.a(1));
    let t = p.k.rtc_offset + p.now_us();
    if p.mem.valid(tv) {
        p.mem.w32(tv, (t / 1_000_000) as u32);
        p.mem.w32(tv + 4, (t % 1_000_000) as u32);
    }
    if p.mem.valid(tz) {
        p.mem.w32(tz, 0);
        p.mem.w32(tz + 4, 0);
    }
    p.ret(0);
}
fn libc_time(p: &mut Psp) {
    let a = p.a(0);
    let t = ((p.k.rtc_offset + p.now_us()) / 1_000_000) as u32;
    if p.mem.valid(a) {
        p.mem.w32(a, t);
    }
    p.ret(t);
}
fn mt_init(p: &mut Psp) {
    let (a, seed) = (p.a(0), p.a(1));
    p.k.mt.insert(a, Mt::new(seed));
    p.ret(0);
}
fn mt_next(p: &mut Psp) {
    let a = p.a(0);
    let v = p.k.mt.entry(a).or_insert_with(|| Mt::new(5489)).next();
    p.ret(v);
}
fn digest_sha1(p: &mut Psp) {
    let (a, n, out) = (p.a(0), p.a(1), p.a(2));
    let d = p.mem.slice(a, n).to_vec();
    p.mem.write(out, &sha1(&d));
    p.ret(0);
}
/// MD5 (RFC 1321).
pub fn md5(d: &[u8]) -> [u8; 16] {
    const R: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    let mut h = [0x6745_2301u32, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];
    let mut m = d.to_vec();
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&((d.len() as u64) * 8).to_le_bytes());
    for c in m.chunks_exact(64) {
        let w: Vec<u32> = c.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let [mut a, mut b, mut cc, mut dd] = h;
        for i in 0..64usize {
            let (f, g) = match i / 16 {
                0 => (b & cc | !b & dd, i),
                1 => (dd & b | !dd & cc, (5 * i + 1) % 16),
                2 => (b ^ cc ^ dd, (3 * i + 5) % 16),
                _ => (cc ^ (b | !dd), 7 * i % 16),
            };
            let k = (((i + 1) as f64).sin().abs() * 4294967296.0) as u32;
            let t = dd;
            dd = cc;
            cc = b;
            b = b.wrapping_add(a.wrapping_add(f).wrapping_add(k).wrapping_add(w[g]).rotate_left(R[i / 16 * 4 + i % 4]));
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, cc, dd]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut o = [0; 16];
    for (i, x) in h.iter().enumerate() {
        o[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    }
    o
}
fn digest_md5(p: &mut Psp) {
    let (a, n, out) = (p.a(0), p.a(1), p.a(2));
    let d = p.mem.slice(a, n).to_vec();
    p.mem.write(out, &md5(&d));
    p.ret(0);
}
fn memset(p: &mut Psp) {
    let (a, v, n) = (p.a(0), p.a(1), p.a(2));
    p.mem.slice(a, n).fill(v as u8);
    p.ret(a);
}
fn memcpy(p: &mut Psp) {
    let (d, s, n) = (p.a(0), p.a(1), p.a(2));
    let t = p.mem.slice(s, n).to_vec();
    p.mem.write(d, &t);
    p.e.invalidate(d, n);
    p.ret(d);
}
fn dma_copy(p: &mut Psp) {
    let (d, s, n) = (p.a(0), p.a(1), p.a(2));
    if n == 0 {
        return p.ret(0x8000_0104);
    }
    if n >= 0x8000_0000 || !p.mem.valid_range(d, n) || !p.mem.valid_range(s, n) {
        return p.ret(if n >= 0x8000_0000 { 0x8000_0103 } else { 0x8000_0103 });
    }
    let t = p.mem.slice(s, n).to_vec();
    p.mem.write(d, &t);
    p.e.invalidate(d, n);
    p.ret(0);
    p.eat_us(n as u64 / 250);
}
fn strings(p: &mut Psp, op: u32) {
    let (a, b, n) = (p.a(0), p.a(1), p.a(2) as usize);
    let s = p.mem.cstr(a).unwrap_or_default();
    match op {
        0 => p.ret(s.len() as u32),
        1 | 2 => {
            let t = p.mem.cstr(b).unwrap_or_default();
            let (x, y) = if op == 1 { (s.as_str(), t.as_str()) } else { (&s[..s.len().min(n)], &t[..t.len().min(n)]) };
            p.ret(match x.cmp(y) {
                std::cmp::Ordering::Less => u32::MAX,
                std::cmp::Ordering::Equal => 0,
                _ => 1,
            });
        }
        _ => {
            let t = p.mem.cstr(b).unwrap_or_default();
            if op == 3 {
                p.mem.write(a, format!("{t}\0").as_bytes());
            } else {
                let mut d = t.into_bytes();
                d.resize(n, 0);
                p.mem.write(a, &d);
            }
            p.ret(a);
        }
    }
}

// --- Alimentation ---

fn pw_register(p: &mut Psp) {
    let (slot, cb) = (p.a(0) as i32, p.a(1));
    if !(-1..=31).contains(&slot) {
        return p.ret(0x8000_0102);
    }
    if slot > 15 {
        return p.ret(0x8000_0023);
    }
    if slot < 0 {
        match p.k.power_cbs.iter().position(|&c| c == 0) {
            Some(i) => {
                p.k.power_cbs[i] = cb;
                p.ret(i as u32);
                p.notify_callback(cb, 0x1000 | 0x80 | 100);
            }
            None => p.ret(0x8000_0022),
        }
        return;
    }
    if p.k.power_cbs[slot as usize] != 0 {
        return p.ret(0x8000_0020);
    }
    p.k.power_cbs[slot as usize] = cb;
    p.ret(0);
    p.notify_callback(cb, 0x1000 | 0x80 | 100);
}
fn pw_unregister(p: &mut Psp) {
    let slot = p.a(0) as i32;
    if !(0..=31).contains(&slot) {
        return p.ret(0x8000_0102);
    }
    if slot > 15 {
        return p.ret(0x8000_0023);
    }
    if p.k.power_cbs[slot as usize] == 0 {
        return p.ret(0x8000_0025);
    }
    p.k.power_cbs[slot as usize] = 0;
    p.ret(0);
}
fn pw_set(p: &mut Psp) {
    let (pll, cpu, bus) = (p.a(0), p.a(1), p.a(2));
    if !(19..=333).contains(&pll) || !(1..=333).contains(&cpu) || !(1..=167).contains(&bus) {
        return p.ret(0x8000_01FE);
    }
    p.k.pll = pll;
    p.k.cpu_clk = cpu;
    p.k.bus = bus;
    p.set_mhz(cpu.max(1) as u64);
    p.ret(0);
}
fn volatile_lock(p: &mut Psp, try_: bool) {
    let (mode, addr, size) = (p.a(0), p.a(1), p.a(2));
    if mode != 0 {
        return p.ret(0x8000_0107);
    }
    if p.k.volatile_locked {
        return p.ret(if try_ { 0x8000_0802 } else { 0x802B_0200 });
    }
    p.k.volatile_locked = true;
    if p.mem.valid(addr) {
        p.mem.w32(addr, 0x0840_0000);
    }
    if p.mem.valid(size) {
        p.mem.w32(size, 0x40_0000);
    }
    p.ret(0);
}
fn volatile_unlock(p: &mut Psp) {
    if p.a(0) != 0 {
        return p.ret(0x8000_0107);
    }
    let v = if p.k.volatile_locked { 0 } else { 0x802B_0200 };
    p.k.volatile_locked = false;
    p.ret(v);
}

// --- UMD ---

fn umd_activate(p: &mut Psp) {
    let (mode, name) = (p.a(0), p.a(1));
    if !(1..=2).contains(&mode) || p.mem.cstr(name).as_deref() != Some("disc0:") {
        return p.ret(0x8001_0016);
    }
    p.k.umd_active = true;
    p.ret(0);
    p.schedule_us(4000, Ev::Umd);
}
fn umd_deactivate(p: &mut Psp) {
    let (mode, name) = (p.a(0), p.a(1));
    if mode > 18 || p.mem.cstr(name).as_deref() != Some("disc0:") {
        return p.ret(0x8001_0016);
    }
    p.k.umd_active = false;
    p.ret(0);
    p.schedule_us(100, Ev::Umd);
}
fn umd_wait(p: &mut Psp, timer: bool, cb: bool) {
    let (st, t) = (p.a(0), p.a(1));
    if st & 0x3F == 0 {
        return p.ret(0x8001_0016);
    }
    let _ = timer;
    if !p.can_wait() {
        return;
    }
    if p.umd_state() & st != 0 {
        p.ret(0);
        if cb {
            super::thread::after_cb(p);
        }
        return;
    }
    p.wait(W::Umd, 0, [st, 0, 0, 0], 0, cb);
    if timer {
        let th = p.cur;
        let seq = p.thread(th).map(|t| t.wait.seq).unwrap_or(0);
        p.schedule_us((t as u64).max(1), Ev::Wake(th, seq));
    }
}

fn const_ret<const V: u32>(p: &mut Psp) {
    p.ret(V);
}

pub const TABLE: &[(&str, F)] = &[
    // Écran
    ("sceDisplaySetMode", d_set_mode),
    ("sceDisplayGetMode", |p| {
        for (i, v) in [0, 480, 272].iter().enumerate() {
            let a = p.a(i);
            p.mem.w32(a, *v);
        }
        p.ret(0)
    }),
    ("sceDisplaySetFrameBuf", d_set_fb),
    ("0x289D82FE sceDisplaySetFrameBuf", d_set_fb),
    ("sceDisplayGetFrameBuf", d_get_fb),
    ("0xEEDA2E54 sceDisplayGetFrameBuf", d_get_fb),
    ("sceDisplayWaitVblank", |p| d_wait(p, false, 1, false)),
    ("sceDisplayWaitVblankCB", |p| d_wait(p, false, 1, true)),
    ("sceDisplayWaitVblankStart", |p| d_wait(p, true, 1, false)),
    ("sceDisplayWaitVblankStartCB", |p| d_wait(p, true, 1, true)),
    ("sceDisplayWaitVblankStartMulti", |p| d_wait(p, true, p.a(0), false)),
    ("sceDisplayWaitVblankStartMultiCB", |p| d_wait(p, true, p.a(0), true)),
    ("sceDisplayGetVcount", |p| {
        let v = p.vblanks as u32;
        p.ret(v)
    }),
    ("sceDisplayIsVblank", |p| {
        let v = p.in_vblank() as u32;
        p.ret(v)
    }),
    ("sceDisplayGetCurrentHcount", |p| {
        let v = p.hcount() as u32;
        p.ret(v)
    }),
    ("sceDisplayGetAccumulatedHcount", |p| {
        let v = (p.vblanks * 286 + p.hcount()).wrapping_add(p.k.hcount_base) as u32;
        p.ret(v)
    }),
    ("sceDisplayAdjustAccumulatedHcount", |p| {
        let n = p.a(0);
        if (n as i32) < 0 {
            return p.ret(0x8000_01FE);
        }
        p.k.hcount_base = (n as u64).wrapping_sub(p.vblanks * 286 + p.hcount());
        p.ret(0)
    }),
    ("sceDisplayGetFramePerSec", |p| p.fret(59.940_06)),
    ("sceDisplayIsForeground", |p| {
        let v = (p.k.display.addr != 0) as u32;
        p.ret(v)
    }),
    ("sceDisplaySetHoldMode", ok),
    ("sceDisplaySetResumeMode", ok),
    ("sceDisplayGetResumeMode", ok),
    ("sceDisplayGetBrightness", |p| {
        let (a, b) = (p.a(0), p.a(1));
        if p.mem.valid(a) {
            p.mem.w32(a, 64);
        }
        if p.mem.valid(b) {
            p.mem.w32(b, 0);
        }
        p.ret(0)
    }),
    ("sceDisplaySetBrightness", ok),
    ("sceDisplayWaitVblankStartInterlace", |p| d_wait(p, true, 1, false)),
    // Manette
    ("sceCtrlReadBufferPositive", |p| c_read(p, false, false)),
    ("sceCtrlReadBufferNegative", |p| c_read(p, false, true)),
    ("sceCtrlPeekBufferPositive", |p| c_read(p, true, false)),
    ("sceCtrlPeekBufferNegative", |p| c_read(p, true, true)),
    ("sceCtrlReadLatch", |p| {
        let a = p.a(0);
        if p.k.ctrl.latch_n == 0 && p.can_wait() {
            return p.wait(W::Ctrl, 0, [0, a, 1, 1], 0, false);
        }
        let v = p.latch_write(a, 1);
        p.ret(v)
    }),
    ("sceCtrlPeekLatch", |p| {
        let a = p.a(0);
        let v = p.latch_write(a, 0);
        p.ret(v)
    }),
    ("sceCtrlSetSamplingMode", |p| {
        let m = p.a(0);
        if m > 1 {
            return p.ret(0x8000_0107);
        }
        let old = p.k.ctrl.mode;
        p.k.ctrl.mode = m;
        p.ret(old)
    }),
    ("sceCtrlGetSamplingMode", |p| {
        let a = p.a(0);
        let m = p.k.ctrl.mode;
        p.mem.w32(a, m);
        p.ret(0)
    }),
    ("sceCtrlSetSamplingCycle", |p| {
        let c = p.a(0);
        if c > 0 && c < 5555 || c > 20000 {
            return p.ret(0x8000_01FE);
        }
        let old = p.k.ctrl.cycle;
        p.k.ctrl.cycle = c;
        p.ret(old)
    }),
    ("sceCtrlGetSamplingCycle", |p| {
        let a = p.a(0);
        let c = p.k.ctrl.cycle;
        p.mem.w32(a, c);
        p.ret(0)
    }),
    ("sceCtrlSetIdleCancelThreshold", |p| {
        let (a, b) = (p.a(0), p.a(1));
        for v in [a, b] {
            if v != u32::MAX && v > 128 {
                return p.ret(0x8000_01FE);
            }
        }
        p.k.ctrl.idle = (a, b);
        p.ret(0)
    }),
    ("sceCtrlGetIdleCancelThreshold", |p| {
        let (a, b) = (p.a(0), p.a(1));
        let v = p.k.ctrl.idle;
        if a != 0 {
            p.mem.w32(a, v.0);
        }
        if b != 0 {
            p.mem.w32(b, v.1);
        }
        p.ret(0)
    }),
    // Horloge
    ("sceRtcGetTickResolution", |p| p.ret(1_000_000)),
    ("sceRtcGetCurrentTick", |p| {
        let (a, t) = (p.a(0), now_tick(p));
        p.mem.w64(a, t);
        p.ret(0)
    }),
    ("sceRtcGetAccumulativeTime", |p| {
        let v = now_tick(p);
        p.ret64(v)
    }),
    ("sceRtcGetAccumlativeTime", |p| {
        let v = now_tick(p);
        p.ret64(v)
    }),
    ("sceRtcGetLastAdjustedTime", |p| {
        let (a, t) = (p.a(0), now_tick(p));
        p.mem.w64(a, t);
        p.ret(0)
    }),
    ("sceRtcGetLastReincarnatedTime", |p| {
        let (a, t) = (p.a(0), now_tick(p));
        p.mem.w64(a, t);
        p.ret(0)
    }),
    ("sceRtcGetCurrentClock", |p| {
        let (a, tz) = (p.a(0), p.a(1) as i32 as i64);
        let d = Date::from_tick(now_tick(p).wrapping_add((tz * 60_000_000) as u64));
        p.mem.write(a, &d.bytes());
        p.ret(0)
    }),
    ("sceRtcGetCurrentClockLocalTime", |p| {
        let a = p.a(0);
        let d = Date::from_tick(now_tick(p));
        p.mem.write(a, &d.bytes());
        p.ret(0)
    }),
    ("sceRtcConvertLocalTimeToUTC", |p| {
        let (a, b) = (p.a(0), p.a(1));
        let v = p.mem.r64(a);
        p.mem.w64(b, v);
        p.ret(0)
    }),
    ("sceRtcConvertUtcToLocalTime", |p| {
        let (a, b) = (p.a(0), p.a(1));
        let v = p.mem.r64(a);
        p.mem.w64(b, v);
        p.ret(0)
    }),
    ("sceRtcIsLeapYear", |p| {
        let y = p.a(0);
        p.ret(leap(y) as u32)
    }),
    ("sceRtcGetDaysInMonth", |p| {
        let (y, m) = (p.a(0), p.a(1));
        if (y as i32) < 0 || !(1..=12).contains(&m) || y == 0 {
            return p.ret(0x8000_0104);
        }
        p.ret(days_in(y, m))
    }),
    ("sceRtcGetDayOfWeek", |p| {
        let (y, m, d) = (p.a(0) as i32 as i64, p.a(1) as i32 as i64, p.a(2) as i32 as i64);
        // Mois débordants reportés sur l'année.
        let (y, m) = (y + (m - 1).div_euclid(12), (m - 1).rem_euclid(12) + 1);
        let v = (days_from_civil(y, m, 1) + d - 1 + 4).rem_euclid(7);
        p.ret(v as u32)
    }),
    ("sceRtcCheckValid", rtc_valid),
    ("sceRtcGetTick", rtc_get_tick),
    ("sceRtcSetTick", rtc_set_tick),
    ("sceRtcCompareTick", |p| {
        let (a, b) = (p.mem.r64(p.a(0)), p.mem.r64(p.a(1)));
        p.ret(match a.cmp(&b) {
            std::cmp::Ordering::Less => u32::MAX,
            std::cmp::Ordering::Equal => 0,
            _ => 1,
        })
    }),
    ("sceRtcTickAddTicks", |p| rtc_add(p, 1, true)),
    ("sceRtcTickAddMicroseconds", |p| rtc_add(p, 1, true)),
    ("sceRtcTickAddSeconds", |p| rtc_add(p, 1_000_000, true)),
    ("sceRtcTickAddMinutes", |p| rtc_add(p, 60_000_000, true)),
    ("sceRtcTickAddHours", |p| rtc_add(p, 3_600_000_000, false)),
    ("sceRtcTickAddDays", |p| rtc_add(p, 86_400_000_000, false)),
    ("sceRtcTickAddWeeks", |p| rtc_add(p, 604_800_000_000, false)),
    ("sceRtcTickAddMonths", |p| rtc_add_months(p, false)),
    ("sceRtcTickAddYears", |p| rtc_add_months(p, true)),
    ("sceRtcSetTime_t", |p| rtc_unix(p, true, 1_000_000, EPOCH, false)),
    ("sceRtcSetTime64_t", |p| rtc_unix(p, true, 1_000_000, EPOCH, true)),
    ("sceRtcGetTime_t", |p| rtc_unix(p, false, 1_000_000, EPOCH, false)),
    ("sceRtcGetTime64_t", |p| rtc_unix(p, false, 1_000_000, EPOCH, true)),
    ("sceRtcSetWin32FileTime", |p| rtc_unix(p, true, 0, WIN32, true)),
    ("sceRtcGetWin32FileTime", |p| rtc_unix(p, false, 0, WIN32, true)),
    ("sceRtcSetDosTime", |p| {
        let (a, t) = (p.a(0), p.a(1));
        let d = Date { y: (t >> 25) as u16 + 1980, mo: (t >> 21) as u16 & 15, d: (t >> 16) as u16 & 31, h: (t >> 11) as u16 & 31, mi: (t >> 5) as u16 & 63, s: (t as u16 & 31) * 2, us: 0 };
        p.mem.write(a, &d.bytes());
        p.ret(0)
    }),
    ("sceRtcGetDosTime", |p| {
        let (a, o) = (p.a(0), p.a(1));
        let d = Date::read(p, a);
        if d.y < 1980 {
            p.mem.w32(o, 0);
            return p.ret(u32::MAX);
        }
        if d.y >= 2108 {
            p.mem.w32(o, 0xFF9F_BF7D);
            return p.ret(u32::MAX);
        }
        let v = (d.y as u32 - 1980) << 25 | (d.mo as u32) << 21 | (d.d as u32) << 16 | (d.h as u32) << 11 | (d.mi as u32) << 5 | d.s as u32 / 2;
        p.mem.w32(o, v);
        p.ret(0)
    }),
    ("sceRtcFormatRFC2822", |p| rtc_format(p, false, None)),
    ("sceRtcFormatRFC2822LocalTime", |p| rtc_format(p, false, Some(0))),
    ("sceRtcFormatRFC3339", |p| rtc_format(p, true, None)),
    ("sceRtcFormatRFC3339LocalTime", |p| rtc_format(p, true, Some(0))),
    // Modules et programme
    ("sceKernelLoadModule", m_load),
    ("sceKernelLoadModuleByID", m_load_id),
    ("sceKernelStartModule", m_start),
    ("sceKernelStopModule", m_stop),
    ("sceKernelUnloadModule", m_unload),
    ("sceKernelGetModuleIdByAddress", m_id_by_addr),
    ("sceKernelGetModuleId", m_id),
    ("sceKernelQueryModuleInfo", m_query),
    ("sceKernelGetModuleIdList", m_id_list),
    ("sceKernelSelfStopUnloadModule", m_self_stop),
    ("sceKernelStopUnloadSelfModule", m_self_stop),
    ("sceKernelStopUnloadSelfModuleWithStatus", m_self_stop),
    ("sceKernelExitGame", exit_game),
    ("sceKernelExitGameWithStatus", exit_game),
    ("sceKernelRegisterExitCallback", |p| {
        p.k.exit_cb = p.a(0);
        p.ret(0)
    }),
    ("sceKernelLoadExec", exit_game),
    ("sceKernelGetGameInfo", ok),
    // Interruptions
    ("sceKernelCpuSuspendIntr", cpu_suspend),
    ("sceKernelCpuResumeIntr", cpu_resume),
    ("sceKernelCpuResumeIntrWithSync", cpu_resume),
    ("sceKernelIsCpuIntrEnable", |p| {
        let v = p.intr_enabled as u32;
        p.ret(v)
    }),
    ("sceKernelIsCpuIntrSuspended", |p| {
        let v = (p.a(0) == 0) as u32;
        p.ret(v)
    }),
    ("sceKernelRegisterSubIntrHandler", sub_register),
    ("sceKernelReleaseSubIntrHandler", sub_release),
    ("sceKernelEnableSubIntr", |p| sub_enable(p, true)),
    ("sceKernelDisableSubIntr", |p| sub_enable(p, false)),
    ("QueryIntrHandlerInfo", ok),
    ("sceKernelSuspendAllThreads", ok),
    // Utilitaires
    ("sceKernelLibcGettimeofday", gettimeofday),
    ("sceKernelLibcTime", libc_time),
    ("sceKernelLibcClock", |p| {
        let v = p.now_us() as u32;
        p.ret(v)
    }),
    ("sceKernelUtilsMt19937Init", mt_init),
    ("sceKernelUtilsMt19937UInt", mt_next),
    ("sceKernelUtilsSha1Digest", digest_sha1),
    ("sceKernelUtilsMd5Digest", digest_md5),
    ("sceMd5Digest", digest_md5),
    ("sceKernelMemset", memset),
    ("sceKernelMemcpy", memcpy),
    ("sceDmacMemcpy", dma_copy),
    ("sceDmacTryMemcpy", dma_copy),
    ("memset", memset),
    ("memcpy", memcpy),
    ("memmove", memcpy),
    ("strlen", |p| strings(p, 0)),
    ("strcmp", |p| strings(p, 1)),
    ("strncmp", |p| strings(p, 2)),
    ("strcpy", |p| strings(p, 3)),
    ("strncpy", |p| strings(p, 4)),
    ("sceKernelGetGPI", ok),
    ("sceKernelSetGPO", ok),
    ("sceKernelBitCount", |p| {
        let v = p.a(0).count_ones();
        p.ret(v)
    }),
    // Alimentation
    ("scePowerRegisterCallback", pw_register),
    ("scePowerUnregisterCallback", pw_unregister),
    ("scePowerUnregitserCallback", pw_unregister),
    ("0xDFA8BAF8 scePowerUnregisterCallback", pw_unregister),
    ("0xDB9D28DD scePowerUnregitserCallback", pw_unregister),
    ("scePowerIsPowerOnline", const_ret::<1>),
    ("scePowerIsBatteryExist", const_ret::<1>),
    ("scePowerIsBatteryCharging", ok),
    ("scePowerIsLowBattery", ok),
    ("scePowerGetBatteryChargingStatus", ok),
    ("scePowerGetBatteryLifePercent", const_ret::<100>),
    ("scePowerGetBatteryLifeTime", ok),
    ("scePowerGetBatteryTemp", const_ret::<28>),
    ("scePowerGetBatteryVolt", const_ret::<4135>),
    ("scePowerIsSuspendRequired", ok),
    ("scePowerGetLowBatteryCapacity", const_ret::<1800>),
    ("scePowerTick", ok),
    ("scePowerLock", ok),
    ("scePowerUnlock", ok),
    ("scePowerCancelRequest", ok),
    ("scePowerGetResumeCount", ok),
    ("scePowerRequestStandby", ok),
    ("scePowerRequestSuspend", ok),
    ("scePowerGetIdleTimer", ok),
    ("scePowerIdleTimerEnable", ok),
    ("scePowerIdleTimerDisable", ok),
    ("scePowerSetClockFrequency", pw_set),
    ("0x737486F2 scePowerSetClockFrequency", pw_set),
    ("0xEBD177D6 scePowerSetClockFrequency350", pw_set),
    ("0x469989AD scePower_469989AD", pw_set),
    ("0x545A7F3C scePower_545A7F3C", pw_set),
    ("0xA4E93389 scePower_A4E93389", pw_set),
    ("scePowerSetCpuClockFrequency", |p| {
        let c = p.a(0);
        if !(1..=333).contains(&c) {
            return p.ret(0x8000_01FE);
        }
        p.k.cpu_clk = c;
        p.set_mhz(c as u64);
        p.ret(0)
    }),
    ("scePowerSetBusClockFrequency", |p| {
        let c = p.a(0);
        if !(1..=167).contains(&c) {
            return p.ret(0x8000_01FE);
        }
        p.k.bus = c;
        p.ret(0)
    }),
    ("scePowerGetCpuClockFrequency", |p| {
        let v = p.k.cpu_clk;
        p.ret(v)
    }),
    ("scePowerGetCpuClockFrequencyInt", |p| {
        let v = p.k.cpu_clk;
        p.ret(v)
    }),
    ("scePowerGetCpuClockFrequencyFloat", |p| {
        let v = p.k.cpu_clk as f32;
        p.fret(v)
    }),
    ("scePowerGetBusClockFrequency", |p| {
        let v = p.k.bus;
        p.ret(v)
    }),
    ("scePowerGetBusClockFrequencyInt", |p| {
        let v = p.k.bus;
        p.ret(v)
    }),
    ("scePowerGetBusClockFrequencyFloat", |p| {
        let v = p.k.bus as f32;
        p.fret(v)
    }),
    ("scePowerGetPllClockFrequencyInt", |p| {
        let v = p.k.pll;
        p.ret(v)
    }),
    ("scePowerGetPllClockFrequencyFloat", |p| {
        let v = p.k.pll as f32;
        p.fret(v)
    }),
    ("sceKernelPowerTick", ok),
    ("sceKernelPowerLock", ok),
    ("sceKernelPowerUnlock", ok),
    ("sceKernelPowerLockForUser", ok),
    ("sceKernelVolatileMemLock", |p| volatile_lock(p, false)),
    ("sceKernelVolatileMemTryLock", |p| volatile_lock(p, true)),
    ("sceKernelVolatileMemUnlock", volatile_unlock),
    // UMD
    ("sceUmdCheckMedium", |p| {
        let v = p.k.disc.is_some() as u32;
        p.ret(v)
    }),
    ("sceUmdActivate", umd_activate),
    ("sceUmdDeactivate", umd_deactivate),
    ("sceUmdGetDriveStat", |p| {
        let v = p.umd_state();
        p.ret(v)
    }),
    ("sceUmdWaitDriveStat", |p| umd_wait(p, false, false)),
    ("sceUmdWaitDriveStatCB", |p| {
        // Même chose avec délai et rappels.
        umd_wait(p, p.a(1) != 0, true)
    }),
    ("sceUmdWaitDriveStatWithTimer", |p| umd_wait(p, true, false)),
    ("sceUmdCancelWaitDriveStat", |p| {
        for th in p.waiters(W::Umd, 0, false) {
            p.wake(th, err::WAIT_CANCEL);
        }
        p.ret(0)
    }),
    ("sceUmdRegisterUMDCallBack", |p| {
        let cb = p.a(0);
        if p.callback(cb).is_none() {
            return p.ret(0x8001_0016);
        }
        p.k.umd_cb = cb;
        p.ret(0)
    }),
    ("sceUmdUnRegisterUMDCallBack", |p| {
        let cb = p.a(0);
        if cb != p.k.umd_cb || cb == 0 {
            return p.ret(0x8001_0016);
        }
        p.k.umd_cb = 0;
        p.ret(cb)
    }),
    ("sceUmdGetErrorStat", |p| {
        let v = p.k.umd_err;
        p.ret(v)
    }),
    ("sceUmdGetDiscInfo", |p| {
        let a = p.a(0);
        if p.mem.r32(a) != 8 {
            return p.ret(0x8001_0016);
        }
        p.mem.w32(a + 4, 0x10);
        p.ret(0)
    }),
    ("sceUmdReplacePermit", ok),
    ("sceUmdReplaceProhibit", ok),
    // Divers
    ("sceImposeSetLanguageMode", |p| {
        p.k.lang = p.a(0);
        p.ret(0)
    }),
    ("sceImposeGetLanguageMode", |p| {
        let (a, b) = (p.a(0), p.a(1));
        let l = p.k.lang;
        p.mem.w32(a, l);
        p.mem.w32(b, 1);
        p.ret(0)
    }),
    ("sceImposeGetBatteryIconStatus", |p| {
        let (a, b) = (p.a(0), p.a(1));
        p.mem.w32(a, 0);
        p.mem.w32(b, 3);
        p.ret(0)
    }),
    ("sceImposeSetUMDPopup", ok),
    ("sceImposeGetUMDPopup", ok),
    ("sceImposeSetHomePopup", ok),
    ("sceImposeGetHomePopup", ok),
    ("sceSuspendForUser", ok),
    ("sceOpenPSIDGetOpenPSID", |p| {
        let a = p.a(0);
        p.mem.write(a, &[0x10, 0x02, 0xA3, 0x44, 0x13, 0xF5, 0x93, 0xB0, 0xCC, 0x6E, 0xD1, 0x32, 0x27, 0x85, 0x0F, 0x9D]);
        p.ret(0)
    }),
    ("sceHprmPeekCurrentKey", |p| {
        let a = p.a(0);
        p.mem.w32(a, 0);
        p.ret(0)
    }),
    ("sceHprmReadLatch", ok),
    ("sceHprmPeekLatch", ok),
    ("sceHprmIsHeadphoneExist", ok),
    ("sceHprmIsRemoteExist", ok),
    ("sceHprmIsMicrophoneExist", ok),
    ("sceHprmRegisterCallback", ok),
    ("sceHprmUnregisterCallback", ok),
    ("sceWlanDevIsPowerOn", ok),
    ("sceWlanGetSwitchState", ok),
    ("sceWlanGetEtherAddr", |p| {
        let a = p.a(0);
        p.mem.write(a, &[0, 1, 2, 3, 4, 5]);
        p.ret(0)
    }),
    ("sceUsbStart", ok),
    ("sceUsbStop", ok),
    ("sceUsbGetState", const_ret::<0x0041>),
    ("sceUsbActivate", ok),
    ("sceUsbDeactivate", ok),
    ("LoadExecForUser_362A956B", const_ret::<0x8002_0001>),
    ("0x362A956B LoadExecForUser_362A956B", |p| p.ret(err::UNKNOWN_CBID)),
];

#[allow(dead_code)]
fn unused(p: &Psp) -> u32 {
    rtc_check(&Date::read(p, 0))
}
