//! Dessin du GE sur le processeur, par bandes de 16 lignes réparties entre plusieurs fils.
//!
//! Les primitives d'un même tampon d'image sont accumulées avec leur état, puis dessinées d'un coup : chaque
//! bande les traite dans l'ordre, deux fils ne touchent jamais la même ligne.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::cpu::Mem;
use super::ge::tex::Image;
use super::ge::{expand, pack};

pub const BAND: i32 = 16;
const BANDS: usize = 64;

/// Sommet à l'écran : position en seizièmes de pixel.
#[derive(Clone, Copy, Default, Debug)]
pub struct SV {
    pub x: i32,
    pub y: i32,
    pub z: f32,
    /// 1/w (1 sans perspective), u/w et v/w en texels.
    pub q: f32,
    pub u: f32,
    pub v: f32,
    pub c: u32,
    pub s: u32,
    pub f: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Tri,
    Rect,
    Line,
    Point,
}

pub struct Prim {
    pub kind: Kind,
    pub v: [SV; 3],
    pub state: u32,
    /// Couleurs et brouillard constants (pas d'interpolation).
    pub flat: bool,
    /// Rectangle tourné (u et v échangés).
    pub swap: bool,
    pub lod: f32,
}

#[derive(Clone)]
pub struct State {
    pub fb: u32,
    pub fb_stride: u32,
    pub fmt: u32,
    pub zb: u32,
    pub zb_stride: u32,
    pub sc: (i32, i32, i32, i32),
    pub clear: bool,
    pub clear_color: bool,
    pub clear_alpha: bool,
    pub clear_depth: bool,
    pub tex: Option<Arc<Image>>,
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip: u32,
    pub clamp_u: bool,
    pub clamp_v: bool,
    pub func: u32,
    pub tex_alpha: bool,
    pub double: bool,
    pub env: u32,
    pub fog: bool,
    pub fog_col: u32,
    pub atest: Option<(u32, u32, u32)>,
    pub ctest: Option<(u32, u32, u32)>,
    pub stencil: Option<[u32; 6]>,
    pub ztest: bool,
    pub zfunc: u32,
    pub zwrite: bool,
    pub zmin: u32,
    pub zmax: u32,
    pub blend: Option<(u32, u32, u32)>,
    pub fix: (u32, u32),
    pub logic: Option<u32>,
    /// Bits protégés (format 8888).
    pub mask: u32,
    pub dither: Option<[i8; 16]>,
    pub through: bool,
}

struct Job {
    prims: Vec<Prim>,
    states: Vec<Arc<State>>,
    bins: Vec<Vec<u32>>,
    mem: Mem,
}
// SAFETY : les fils ne se partagent la mémoire vidéo que par bandes disjointes.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    job: Mutex<(u64, Option<Arc<Job>>)>,
    start: Condvar,
    next: AtomicUsize,
    active: AtomicUsize,
    stop: AtomicBool,
}

pub struct Raster {
    mem: Mem,
    prims: Vec<Prim>,
    states: Vec<Arc<State>>,
    bins: Vec<Vec<u32>>,
    target: Option<(u32, u32, u32, u32, u32)>,
    pixels: u64,
    /// Pixels dessinés (durée simulée).
    total: u64,
    shared: Option<Arc<Shared>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    seq: u64,
    /// Statistiques : temps de dessin, vidages, pixels estimés.
    pub time: f64,
    pub flushes: u64,
    pub drawn: u64,
    pub threads: usize,
    /// Dessin fait ailleurs (processeur graphique) : seuls les comptes sont tenus, pour que la durée simulée
    /// et les vidages soient ceux du dessin logiciel.
    pub virt: bool,
    vcount: usize,
}

impl Raster {
    pub fn new(mem: Mem) -> Raster {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let threads = std::env::var("PSP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(n.saturating_sub(2).clamp(1, 8));
        Raster { mem, prims: Vec::new(), states: Vec::new(), bins: (0..BANDS).map(|_| Vec::new()).collect(), target: None, pixels: 0, total: 0, shared: None, workers: Vec::new(), seq: 0, time: 0.0, flushes: 0, drawn: 0, threads, virt: false, vcount: 0 }
    }
    pub fn take_pixels(&mut self) -> u64 {
        std::mem::take(&mut self.total)
    }
    pub fn pending(&self) -> bool {
        !self.prims.is_empty() || self.vcount > 0
    }
    /// La zone [addr, addr + n) touche-t-elle l'image ou la profondeur en cours de dessin ?
    pub fn overlaps(&self, addr: u32, n: u32) -> bool {
        let Some((fb, fs, fmt, zb, zs)) = self.target else { return false };
        let a = addr & 0x0FFF_FFFF;
        if a.wrapping_sub(0x0400_0000) >= 0x80_0000 {
            let fa = fb & 0x0FFF_FFFF;
            return fa.wrapping_sub(0x0400_0000) >= 0x80_0000 && a < fa + fs * 272 * 4 && fa < a + n;
        }
        let a = a & 0x1F_FFFF;
        let bpp = if fmt == 3 { 4 } else { 2 };
        let (f, z) = (fb & 0x1F_FFFF, zb & 0x1F_FFFF);
        let hit = |s: u32, l: u32| a < s + l && s < a + n;
        hit(f, fs * 272 * bpp) || hit(z, zs * 272 * 2)
    }

    pub fn push(&mut self, st: &Arc<State>, mut p: Prim) {
        let t = (st.fb, st.fb_stride, st.fmt, st.zb, st.zb_stride);
        if self.target != Some(t) {
            self.flush();
            self.target = Some(t);
        }
        {
            if !self.states.last().is_some_and(|s| Arc::ptr_eq(s, st)) {
                self.states.push(st.clone());
            }
            p.state = self.states.len() as u32 - 1;
        }
        let Some((a, b)) = self.measure(st, &p) else { return };
        let i = self.prims.len() as u32;
        for k in a / BAND..=(b / BAND).min(BANDS as i32 - 1) {
            self.bins[k as usize].push(i);
        }
        self.prims.push(p);
        if self.prims.len() >= 16384 {
            self.flush();
        }
    }
    /// Primitive dessinée ailleurs (`virt`) : seuls les comptes sont tenus.
    #[inline]
    pub fn count(&mut self, st: &State, p: &Prim) {
        let t = (st.fb, st.fb_stride, st.fmt, st.zb, st.zb_stride);
        if self.target != Some(t) {
            self.flush();
            self.target = Some(t);
        }
        if self.measure(st, p).is_some() {
            self.vcount += 1;
            if self.vcount >= 16384 {
                self.flush();
            }
        }
    }
    /// Pixels de la primitive comptés ; rend ses lignes (None : hors du découpage).
    #[inline]
    fn measure(&mut self, st: &State, p: &Prim) -> Option<(i32, i32)> {
        let n = match p.kind {
            Kind::Tri => 3,
            Kind::Point => 1,
            _ => 2,
        };
        let (mut y0, mut y1) = (i32::MAX, i32::MIN);
        for v in &p.v[..n] {
            y0 = y0.min(v.y);
            y1 = y1.max(v.y);
        }
        let (a, b) = ((y0 >> 4).max(st.sc.1), (y1 >> 4).min(st.sc.3));
        if a > b {
            return None;
        }
        let (mut x0, mut x1) = (i32::MAX, i32::MIN);
        for v in &p.v[..n] {
            x0 = x0.min(v.x);
            x1 = x1.max(v.x);
        }
        let n = ((x1.min(16 * 480) - x0.max(0)).max(0) as u64 / 16 + 1) * (b - a + 1) as u64;
        self.pixels += n;
        // Durée simulée : surface du triangle (son rectangle en compte le double), plus un pixel de bord par ligne.
        self.total += if let Kind::Tri = p.kind {
            let [v0, v1, v2] = &p.v;
            let d = |a: i32, b: i32| a as i64 - b as i64;
            let cross = d(v1.x, v0.x) * d(v2.y, v0.y) - d(v2.x, v0.x) * d(v1.y, v0.y);
            n.min(cross.unsigned_abs() / 512 + (b - a + 1) as u64)
        } else {
            n
        };
        Some((a, b))
    }

    pub fn flush(&mut self) {
        if self.virt {
            self.vcount = 0;
            self.pixels = 0;
            self.target = None;
            return;
        }
        if self.prims.is_empty() {
            self.states.clear();
            self.target = None;
            return;
        }
        let t0 = std::time::Instant::now();
        self.flushes += 1;
        self.drawn += self.pixels;
        self.run_job();
        self.time += t0.elapsed().as_secs_f64();
    }
    fn run_job(&mut self) {
        let used = self.bins.iter().filter(|b| !b.is_empty()).count();
        let job = Job {
            prims: std::mem::take(&mut self.prims),
            states: std::mem::take(&mut self.states),
            bins: std::mem::replace(&mut self.bins, (0..BANDS).map(|_| Vec::new()).collect()),
            mem: self.mem,
        };
        let big = self.pixels > 6000 && used > 1 && self.threads > 1;
        self.pixels = 0;
        self.target = None;
        if !big {
            for (k, b) in job.bins.iter().enumerate() {
                draw_band(&job, k as i32, b);
            }
            return;
        }
        if self.shared.is_none() {
            let s = Arc::new(Shared { job: Mutex::new((0, None)), start: Condvar::new(), next: AtomicUsize::new(0), active: AtomicUsize::new(0), stop: AtomicBool::new(false) });
            for _ in 0..self.threads - 1 {
                let s = s.clone();
                self.workers.push(std::thread::spawn(move || worker(&s)));
            }
            self.shared = Some(s);
        }
        let s = self.shared.clone().unwrap();
        let job = Arc::new(job);
        self.seq += 1;
        s.next.store(0, Ordering::SeqCst);
        s.active.store(self.threads - 1, Ordering::SeqCst);
        {
            let mut g = s.job.lock().unwrap();
            *g = (self.seq, Some(job.clone()));
        }
        s.start.notify_all();
        take_bands(&s, &job);
        let mut spin = 0u32;
        while s.active.load(Ordering::Acquire) != 0 {
            spin += 1;
            if spin > 20000 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        s.job.lock().unwrap().1 = None;
    }
}

impl Drop for Raster {
    fn drop(&mut self) {
        if let Some(s) = &self.shared {
            s.stop.store(true, Ordering::SeqCst);
            s.job.lock().unwrap().0 = u64::MAX;
            s.start.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker(s: &Shared) {
    crate::pool::worker_thread();
    super::cpu::set_fp_mode(super::cpu::FP_JIT);
    let mut seen = 0;
    loop {
        let job = {
            let mut g = s.job.lock().unwrap();
            while g.0 == seen {
                g = s.start.wait(g).unwrap();
            }
            seen = g.0;
            if s.stop.load(Ordering::SeqCst) {
                return;
            }
            g.1.clone()
        };
        if let Some(j) = job {
            take_bands(s, &j);
        }
        s.active.fetch_sub(1, Ordering::AcqRel);
    }
}

fn take_bands(s: &Shared, job: &Job) {
    loop {
        let k = s.next.fetch_add(1, Ordering::Relaxed);
        if k >= BANDS {
            return;
        }
        draw_band(job, k as i32, &job.bins[k]);
    }
}

fn draw_band(job: &Job, k: i32, bin: &[u32]) {
    for &i in bin {
        let p = &job.prims[i as usize];
        let st = &*job.states[p.state as usize];
        let y0 = (k * BAND).max(st.sc.1);
        let y1 = (k * BAND + BAND - 1).min(st.sc.3);
        if y0 > y1 {
            continue;
        }
        match p.kind {
            Kind::Tri => tri(job, st, p, y0, y1),
            Kind::Rect => rect(job, st, p, y0, y1),
            Kind::Line => line(job, st, p, y0, y1),
            Kind::Point => point(job, st, p, y0, y1),
        }
    }
}

/// Accès à une ligne : image et profondeur.
struct Row {
    fb: *mut u8,
    zb: *mut u8,
    y: i32,
}

fn row(mem: &Mem, st: &State, y: i32) -> Row {
    let bpp = if st.fmt == 3 { 4 } else { 2 };
    let a = st.fb.wrapping_add(st.fb_stride * y as u32 * bpp);
    let n = (st.sc.2 as u32 + 1) * bpp;
    let fb = if mem.room(a) >= n { mem.ptr(a) } else { std::ptr::null_mut() };
    let z = st.zb.wrapping_add(st.zb_stride * y as u32 * 2);
    let zb = if mem.room(z) >= (st.sc.2 as u32 + 1) * 2 { mem.ptr(z) } else { std::ptr::null_mut() };
    Row { fb, zb, y }
}

#[inline]
fn cmp(f: u32, a: u32, b: u32) -> bool {
    match f {
        0 => false,
        1 => true,
        2 => a == b,
        3 => a != b,
        4 => a < b,
        5 => a <= b,
        6 => a > b,
        _ => a >= b,
    }
}

#[inline]
fn lerp_texel(a: u32, b: u32, c: u32, d: u32, fu: u32, fv: u32) -> u32 {
    // Poids sur 4 bits ; deux composantes à la fois.
    let (wu, wv) = (16 - fu, 16 - fv);
    let mix = |p: u32, q: u32, r: u32, s: u32| -> u32 {
        let t = p * wu + q * fu;
        let u = r * wu + s * fu;
        // Les sommes partielles tiennent sur 12 bits par composante, puis 16.
        let lo = ((t & 0xFFFF) * wv + (u & 0xFFFF) * fv) >> 8;
        let hi = ((t >> 16) * wv + (u >> 16) * fv) >> 8;
        lo & 0xFF | (hi & 0xFF) << 16
    };
    let e = mix(a & 0xFF_00FF, b & 0xFF_00FF, c & 0xFF_00FF, d & 0xFF_00FF);
    let o = mix(a >> 8 & 0xFF_00FF, b >> 8 & 0xFF_00FF, c >> 8 & 0xFF_00FF, d >> 8 & 0xFF_00FF);
    e | o << 8
}

/// Texel à (u, v) en texels du niveau 0.
#[inline]
fn sample(st: &State, img: &Image, u: f32, v: f32, lod: f32) -> u32 {
    let (linear, level) = if lod > 0.0 && img.levels.len() > 1 && st.mip != 0 {
        (st.min_linear, (lod + 0.5) as usize)
    } else {
        (if lod > 0.0 { st.min_linear } else { st.mag_linear }, 0)
    };
    if st.mip == 2 && lod > 0.0 && img.levels.len() > 1 {
        // Mélange de deux niveaux.
        let max = (img.levels.len() - 1) as f32;
        let l = lod.min(max);
        let (a, f) = (l as usize, ((l - l.floor()) * 16.0) as u32);
        let x = sample_level(st, img, u, v, a, linear);
        if f == 0 || a + 1 >= img.levels.len() {
            return x;
        }
        let y = sample_level(st, img, u, v, a + 1, linear);
        return lerp_texel(x, y, x, y, f, 0);
    }
    sample_level(st, img, u, v, level.min(img.levels.len() - 1), linear)
}

#[inline]
fn sample_level(st: &State, img: &Image, u: f32, v: f32, level: usize, linear: bool) -> u32 {
    let l = &img.levels[level];
    let (mut fu, mut fv) = (u, v);
    if level > 0 {
        fu *= l.w as f32 / img.levels[0].w as f32;
        fv *= l.h as f32 / img.levels[0].h as f32;
    }
    let (wm, hm) = (l.w as i32 - 1, l.h as i32 - 1);
    let wrap = |x: i32, m: i32, clamp: bool| if clamp { x.clamp(0, m) } else { x & m };
    if !linear {
        let (x, y) = (wrap(fu.floor() as i32, wm, st.clamp_u), wrap(fv.floor() as i32, hm, st.clamp_v));
        return l.px[(y * (wm + 1) + x) as usize];
    }
    let (iu, iv) = ((fu * 16.0).floor() as i32 - 8, (fv * 16.0).floor() as i32 - 8);
    let (x, y) = (iu >> 4, iv >> 4);
    let (x0, x1) = (wrap(x, wm, st.clamp_u), wrap(x.wrapping_add(1), wm, st.clamp_u));
    let (y0, y1) = (wrap(y, hm, st.clamp_v), wrap(y.wrapping_add(1), hm, st.clamp_v));
    let w = wm + 1;
    let px = &l.px;
    lerp_texel(px[(y0 * w + x0) as usize], px[(y0 * w + x1) as usize], px[(y1 * w + x0) as usize], px[(y1 * w + x1) as usize], (iu & 15) as u32, (iv & 15) as u32)
}

#[inline]
fn ch(c: u32, i: u32) -> u32 {
    (c >> (8 * i)) & 255
}

/// Fonction de texture.
#[inline]
fn texfunc(st: &State, p: u32, t: u32) -> u32 {
    let d = st.double as u32;
    let (pa, ta) = (p >> 24, t >> 24);
    let modulate_a = if st.tex_alpha { ((pa + 1) * ta) >> 8 } else { pa };
    let dbl = |v: u32| (v << d).min(255);
    let (mut out, a) = match st.func {
        0 => {
            let f = |i| dbl(((ch(p, i) + 1) * ch(t, i)) >> 8);
            let f2 = |i| ((((ch(p, i) + 1) * ch(t, i)) << d) >> 8).min(255);
            if d != 0 {
                (f2(0) | f2(1) << 8 | f2(2) << 16, modulate_a)
            } else {
                (f(0) | f(1) << 8 | f(2) << 16, modulate_a)
            }
        }
        1 => {
            if st.tex_alpha {
                let f = |i| ((((ch(p, i) + 1) * (255 - ta) + (ch(t, i) + 1) * ta) << d) >> 8).min(255);
                (f(0) | f(1) << 8 | f(2) << 16, pa)
            } else {
                let f = |i| dbl(ch(t, i));
                (f(0) | f(1) << 8 | f(2) << 16, pa)
            }
        }
        2 => {
            let f = |i| ((((255 - ch(t, i)) * ch(p, i) + ch(t, i) * ch(st.env, i) + 255) << d) >> 8).min(255);
            (f(0) | f(1) << 8 | f(2) << 16, modulate_a)
        }
        3 => {
            let f = |i| dbl(ch(t, i));
            (f(0) | f(1) << 8 | f(2) << 16, if st.tex_alpha { ta } else { pa })
        }
        _ => {
            let f = |i| ((ch(p, i) + ch(t, i)) << d).min(255);
            (f(0) | f(1) << 8 | f(2) << 16, modulate_a)
        }
    };
    out &= 0xFF_FFFF;
    out | a << 24
}

#[inline]
fn add_rgb(a: u32, b: u32) -> u32 {
    let f = |i| (ch(a, i) + ch(b, i)).min(255);
    f(0) | f(1) << 8 | f(2) << 16 | a & 0xFF00_0000
}

#[inline]
fn factor(f: u32, other: u32, src: u32, dst: u32, fix: u32) -> u32 {
    let g = |a: u32| a * 0x01_0101;
    let (sa, da) = (src >> 24, dst >> 24);
    match f {
        0 => other & 0xFF_FFFF,
        1 => !other & 0xFF_FFFF,
        2 => g(sa),
        3 => g(255 - sa),
        4 => g(da),
        5 => g(255 - da),
        6 => g((2 * sa).min(255)),
        7 => g(255 - (2 * sa).min(255)),
        8 => g((2 * da).min(255)),
        9 => g(255 - (2 * da).min(255)),
        _ => fix,
    }
}

#[inline]
fn blend(st: &State, (sf, df, eq): (u32, u32, u32), src: u32, dst: u32) -> u32 {
    let a = factor(sf, dst, src, dst, st.fix.0);
    let b = factor(df, src, src, dst, st.fix.1);
    let m = |c: u32, f: u32| ((c * 2 + 1) * (f * 2 + 1)) >> 10;
    let f = |i: u32| -> u32 {
        let (s, d) = (ch(src, i), ch(dst, i));
        match eq {
            0 => (m(s, ch(a, i)) + m(d, ch(b, i))).min(255),
            1 => m(s, ch(a, i)).saturating_sub(m(d, ch(b, i))),
            2 => m(d, ch(b, i)).saturating_sub(m(s, ch(a, i))),
            3 => s.min(d),
            4 => s.max(d),
            5 => s.abs_diff(d),
            _ => s,
        }
    };
    f(0) | f(1) << 8 | f(2) << 16 | src & 0xFF00_0000
}

#[inline]
fn stencil_op(op: u32, v: u32, r: u32, fmt: u32) -> u32 {
    match op {
        1 => 0,
        2 => r,
        3 => !v & 255,
        4 => match fmt {
            3 => (v + 1).min(255),
            2 => {
                if v < 0xF0 {
                    v + 0x10
                } else {
                    v
                }
            }
            1 => 255,
            _ => v,
        },
        5 => match fmt {
            3 => v.saturating_sub(1),
            2 => {
                if v >= 0x10 {
                    v - 0x10
                } else {
                    v
                }
            }
            1 => 0,
            _ => v,
        },
        _ => v,
    }
}

#[inline]
fn logic(op: u32, s: u32, d: u32) -> u32 {
    match op {
        0 => 0,
        1 => s & d,
        2 => s & !d,
        3 => s,
        4 => !s & d,
        5 => d,
        6 => s ^ d,
        7 => s | d,
        8 => !(s | d),
        9 => !(s ^ d),
        10 => !d,
        11 => s | !d,
        12 => !s,
        13 => !s | d,
        14 => !(s & d),
        _ => 0xFFFF_FFFF,
    }
}

/// Fin du pixel : tests, mélange, écriture.
#[inline]
fn put(st: &State, r: &Row, x: i32, z: u32, color: u32) {
    if r.fb.is_null() {
        return;
    }
    if z < st.zmin || z > st.zmax {
        return;
    }
    // SAFETY : x est dans la découpe, la ligne a été vérifiée par `row`.
    unsafe {
        let zp = if r.zb.is_null() { std::ptr::null_mut() } else { (r.zb as *mut u16).add(x as usize) };
        let load = || -> u32 {
            if st.fmt == 3 {
                (r.fb as *const u32).add(x as usize).read_unaligned()
            } else {
                expand((r.fb as *const u16).add(x as usize).read_unaligned() as u32, st.fmt)
            }
        };
        if st.clear {
            if st.clear_depth && !zp.is_null() {
                zp.write_unaligned(z as u16);
            }
            let mut keep = st.mask;
            if !st.clear_color {
                keep |= 0xFF_FFFF;
            }
            if !st.clear_alpha {
                keep |= 0xFF00_0000;
            }
            if keep == u32::MAX {
                return;
            }
            let out = if keep == 0 { color } else { load() & keep | color & !keep };
            if st.fmt == 3 {
                (r.fb as *mut u32).add(x as usize).write_unaligned(out);
            } else {
                (r.fb as *mut u16).add(x as usize).write_unaligned(pack(out, st.fmt) as u16);
            }
            return;
        }
        if let Some((f, rf, m)) = st.ctest {
            let (c, rf) = (color & m, rf & m);
            let ok = match f {
                0 => false,
                1 => true,
                2 => c == rf,
                _ => c != rf,
            };
            if !ok {
                return;
            }
        }
        if let Some((f, rf, m)) = st.atest {
            if !cmp(f, (color >> 24) & m, rf & m) {
                return;
            }
        }
        let mut stencil = color >> 24;
        let dst;
        let needs_dst = st.stencil.is_some() || st.blend.is_some() || st.logic.is_some() || st.mask != 0 || !matches!(st.stencil, Some(_));
        if let Some([f, rf, m, sf, zf, zs]) = st.stencil {
            dst = load();
            let old = dst >> 24;
            stencil = old;
            if !cmp(f, rf & m, old & m) {
                let n = stencil_op(sf, old, rf, st.fmt);
                write_stencil(st, r, x, dst, n);
                return;
            }
            if st.ztest && !zp.is_null() && !cmp(st.zfunc, z, zp.read_unaligned() as u32) {
                let n = stencil_op(zf, old, rf, st.fmt);
                write_stencil(st, r, x, dst, n);
                return;
            }
            stencil = stencil_op(zs, stencil, rf, st.fmt);
        } else {
            if st.ztest && !zp.is_null() && !cmp(st.zfunc, z, zp.read_unaligned() as u32) {
                return;
            }
            dst = if needs_dst { load() } else { 0 };
            // Sans test de stencil, l'alpha de l'image est conservé.
            stencil = {
                let _ = stencil;
                dst >> 24
            };
        }
        if st.ztest && st.zwrite && !zp.is_null() {
            zp.write_unaligned(z as u16);
        }
        let mut out = match st.blend {
            Some(b) => blend(st, b, color, dst),
            None => color,
        };
        if let Some(m) = &st.dither {
            let d = m[((r.y & 3) * 4 + (x & 3)) as usize] as i32;
            let f = |i| (ch(out, i) as i32 + d).clamp(0, 255) as u32;
            out = f(0) | f(1) << 8 | f(2) << 16;
        }
        if let Some(op) = st.logic {
            if op != 3 {
                // Sur les bits du format de l'image.
                let (s, d) = (pack(out, st.fmt), pack(dst, st.fmt));
                out = expand(logic(op, s, d) & if st.fmt == 3 { 0xFF_FFFF } else { 0xFFFF }, st.fmt);
                let _ = s;
            }
        }
        out = out & 0xFF_FFFF | stencil << 24;
        if st.mask != 0 {
            out = out & !st.mask | dst & st.mask;
        }
        if st.fmt == 3 {
            (r.fb as *mut u32).add(x as usize).write_unaligned(out);
        } else {
            (r.fb as *mut u16).add(x as usize).write_unaligned(pack(out, st.fmt) as u16);
        }
    }
}

#[inline]
unsafe fn write_stencil(st: &State, r: &Row, x: i32, dst: u32, n: u32) {
    let out = dst & 0xFF_FFFF | n << 24;
    let out = out & !st.mask | dst & st.mask;
    unsafe {
        if st.fmt == 3 {
            (r.fb as *mut u32).add(x as usize).write_unaligned(out);
        } else {
            (r.fb as *mut u16).add(x as usize).write_unaligned(pack(out, st.fmt) as u16);
        }
    }
}

/// Couleur finale d'un pixel (texture, spéculaire, brouillard).
#[inline]
fn shade(st: &State, c: u32, s: u32, fog: f32, u: f32, v: f32, lod: f32) -> u32 {
    let mut out = c;
    if let Some(img) = &st.tex {
        let t = sample(st, img, u, v, lod);
        out = texfunc(st, c, t);
    }
    if s != 0 {
        out = add_rgb(out, s);
    }
    if st.fog {
        let f = (fog * 255.0).clamp(0.0, 255.0) as u32;
        let g = |i| (ch(out, i) * f + ch(st.fog_col, i) * (255 - f) + 127) / 255;
        out = g(0) | g(1) << 8 | g(2) << 16 | out & 0xFF00_0000;
    }
    out
}

fn tri(job: &Job, st: &State, p: &Prim, y0: i32, y1: i32) {
    let [a, mut b, mut c] = p.v;
    let mut area = (b.x - a.x) as i64 * (c.y - a.y) as i64 - (b.y - a.y) as i64 * (c.x - a.x) as i64;
    if area == 0 {
        return;
    }
    if area < 0 {
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let v = [a, b, c];
    let lo = (v.iter().map(|v| v.y).min().unwrap() >> 4).max(y0);
    let hi = (v.iter().map(|v| v.y).max().unwrap() >> 4).min(y1);
    let xl = (v.iter().map(|v| v.x).min().unwrap() >> 4).max(st.sc.0);
    let xr = (v.iter().map(|v| v.x).max().unwrap() >> 4).min(st.sc.2);
    if lo > hi || xl > xr {
        return;
    }
    // Arêtes : E(x, y) = A·x + B·y + C ≥ 0 à l'intérieur (y vers le bas, sens horaire à l'écran).
    let mut e = [(0i64, 0i64, 0i64); 3];
    for i in 0..3 {
        let (p, q) = (v[i], v[(i + 1) % 3]);
        let (dx, dy) = ((q.x - p.x) as i64, (q.y - p.y) as i64);
        let (ea, eb) = (-dy, dx);
        let top_left = dy < 0 || (dy == 0 && dx > 0);
        let ec = -(ea * p.x as i64 + eb * p.y as i64) - if top_left { 0 } else { 1 };
        e[i] = (ea, eb, ec);
    }
    // Plans des attributs, relatifs au premier sommet.
    let inv = 1.0 / area as f64;
    let plane = |f: fn(&SV) -> f32| -> (f64, f64, f64) {
        let (f0, f1, f2) = (f(&v[0]) as f64, f(&v[1]) as f64, f(&v[2]) as f64);
        let (d1, d2) = (f1 - f0, f2 - f0);
        let (x1, y1) = ((v[1].x - v[0].x) as f64, (v[1].y - v[0].y) as f64);
        let (x2, y2) = ((v[2].x - v[0].x) as f64, (v[2].y - v[0].y) as f64);
        ((d1 * y2 - d2 * y1) * inv, (d2 * x1 - d1 * x2) * inv, f0)
    };
    let pz = plane(|v| v.z);
    let pq = plane(|v| v.q);
    let pu = plane(|v| v.u);
    let pv = plane(|v| v.v);
    let pf = plane(|v| v.f);
    let flat = p.flat || (v[0].c == v[1].c && v[0].c == v[2].c && v[0].s == v[1].s && v[0].s == v[2].s);
    // Couleurs : composantes en virgule flottante.
    let col = |g: fn(&SV) -> u32, i: u32| -> (f64, f64, f64) {
        let (f0, f1, f2) = (ch(g(&v[0]), i) as f64, ch(g(&v[1]), i) as f64, ch(g(&v[2]), i) as f64);
        let (d1, d2) = (f1 - f0, f2 - f0);
        let (x1, y1) = ((v[1].x - v[0].x) as f64, (v[1].y - v[0].y) as f64);
        let (x2, y2) = ((v[2].x - v[0].x) as f64, (v[2].y - v[0].y) as f64);
        ((d1 * y2 - d2 * y1) * inv, (d2 * x1 - d1 * x2) * inv, f0 + 0.5)
    };
    let cp = if flat { [(0.0, 0.0, 0.0); 4] } else { [col(|v| v.c, 0), col(|v| v.c, 1), col(|v| v.c, 2), col(|v| v.c, 3)] };
    let has_s = v.iter().any(|v| v.s != 0);
    let sp = if flat || !has_s { [(0.0, 0.0, 0.0); 3] } else { [col(|v| v.s, 0), col(|v| v.s, 1), col(|v| v.s, 2)] };
    let persp = v[0].q != v[1].q || v[0].q != v[2].q;
    // Voie rapide : pixel sans test rare, boucle spécialisée selon la texture et les couleurs.
    let simple = !st.clear && st.ctest.is_none() && st.stencil.is_none() && st.logic.is_none() && st.mask == 0 && st.dither.is_none() && st.fmt == 3;
    let set = Setup { lo, hi, xl, xr, e, v, pz, pq, pu, pv, pf, cp, sp, flat, has_s, persp, lod: p.lod };
    match (simple, st.tex.is_some(), flat) {
        (true, true, true) => spans::<true, true, true>(job, st, &set),
        (true, true, false) => spans::<true, true, false>(job, st, &set),
        (true, false, true) => spans::<true, false, true>(job, st, &set),
        (true, false, false) => spans::<true, false, false>(job, st, &set),
        (false, true, true) => spans::<false, true, true>(job, st, &set),
        (false, true, false) => spans::<false, true, false>(job, st, &set),
        (false, false, true) => spans::<false, false, true>(job, st, &set),
        (false, false, false) => spans::<false, false, false>(job, st, &set),
    }
}

type Plane = (f64, f64, f64);

struct Setup {
    lo: i32,
    hi: i32,
    xl: i32,
    xr: i32,
    e: [(i64, i64, i64); 3],
    v: [SV; 3],
    pz: Plane,
    pq: Plane,
    pu: Plane,
    pv: Plane,
    pf: Plane,
    cp: [Plane; 4],
    sp: [Plane; 3],
    flat: bool,
    has_s: bool,
    persp: bool,
    lod: f32,
}

/// Texel du premier niveau, sans vérification de bornes (coordonnées ramenées dans l'image).
#[inline(always)]
fn texel0(st: &State, l: &crate::psp::ge::tex::Level, u: f32, v: f32, linear: bool) -> u32 {
    let (wm, hm) = (l.w as i32 - 1, l.h as i32 - 1);
    let wrap = |x: i32, m: i32, clamp: bool| if clamp { x.max(0).min(m) } else { x & m };
    // SAFETY : indices bornés par `wrap`.
    unsafe {
        if !linear {
            let (x, y) = (wrap(floor(u), wm, st.clamp_u), wrap(floor(v), hm, st.clamp_v));
            return *l.px.get_unchecked((y * (wm + 1) + x) as usize);
        }
        let (iu, iv) = (floor(u * 16.0) - 8, floor(v * 16.0) - 8);
        let (x, y) = (iu >> 4, iv >> 4);
        let (x0, x1) = (wrap(x, wm, st.clamp_u), wrap(x.wrapping_add(1), wm, st.clamp_u));
        let (y0, y1) = (wrap(y, hm, st.clamp_v) * (wm + 1), wrap(y.wrapping_add(1), hm, st.clamp_v) * (wm + 1));
        let g = |i: i32| *l.px.get_unchecked(i as usize);
        lerp_texel(g(y0 + x0), g(y0 + x1), g(y1 + x0), g(y1 + x1), (iu & 15) as u32, (iv & 15) as u32)
    }
}

/// Partie entière inférieure (bornée aux entiers 32 bits).
#[inline(always)]
fn floor(x: f32) -> i32 {
    let i = x as i32;
    i.wrapping_sub((x < i as f32) as i32)
}

fn spans<const SIMPLE: bool, const TEX: bool, const FLAT: bool>(job: &Job, st: &State, t: &Setup) {
    let v = &t.v;
    let persp_w = 1.0 / v[0].q;
    let img = st.tex.as_deref();
    // Niveau et filtre fixes pour tout le triangle quand il n'y a qu'un niveau à lire.
    let one_level = img.is_some_and(|i| i.levels.len() == 1 || st.mip == 0 || t.lod <= 0.0);
    let linear = if t.lod > 0.0 { st.min_linear } else { st.mag_linear };
    let plain_mod = st.func == 0 && !st.double && st.tex_alpha;
    for y in t.lo..=t.hi {
        let py = (y * 16 + 8) as i64;
        // Intervalle de la ligne à l'intérieur des trois arêtes.
        let (mut l, mut r) = (t.xl as i64, t.xr as i64);
        for &(ea, eb, ec) in &t.e {
            let base = eb * py + ec + ea * 8;
            let s = ea * 16;
            if s == 0 {
                if base < 0 {
                    r = -1;
                }
            } else if s > 0 {
                if base < 0 {
                    l = l.max((-base + s - 1) / s);
                }
            } else if base < 0 {
                r = -1;
            } else {
                r = r.min(base / -s);
            }
        }
        if l > r {
            continue;
        }
        let rw = row(&job.mem, st, y);
        if rw.fb.is_null() {
            continue;
        }
        let dy = (py - v[0].y as i64) as f64;
        let dx = ((l * 16 + 8) - v[0].x as i64) as f64;
        let at = |p: &Plane| ((p.2 + p.0 * dx + p.1 * dy) as f32, (p.0 * 16.0) as f32);
        let (mut z, dz) = at(&t.pz);
        let (mut q, dq) = at(&t.pq);
        let (mut u, du) = at(&t.pu);
        let (mut w, dw) = at(&t.pv);
        let (mut f, df) = at(&t.pf);
        // Couleurs en virgule fixe (16 bits).
        let fx = |p: &Plane| {
            let (a, d) = at(p);
            let n = (r - l) as f32;
            let (b, c) = (a.clamp(0.0, 255.99), (a + d * n).clamp(0.0, 255.99));
            let step = if n > 0.0 { (c - b) / n } else { 0.0 };
            // Un bord hors de [0, 255] se lisse ainsi sans débordement.
            ((b * 65536.0) as i32, (step * 65536.0) as i32)
        };
        let mut c = [(0, 0); 4];
        let mut sp = [(0, 0); 3];
        if !FLAT {
            c = [fx(&t.cp[0]), fx(&t.cp[1]), fx(&t.cp[2]), fx(&t.cp[3])];
            if t.has_s {
                sp = [fx(&t.sp[0]), fx(&t.sp[1]), fx(&t.sp[2])];
            }
        }
        for x in l..=r {
            let zi = z.max(0.0).min(65535.0) as u32;
            let pass = if SIMPLE {
                zi >= st.zmin && zi <= st.zmax && (!st.ztest || rw.zb.is_null() || cmp(st.zfunc, zi, unsafe { (rw.zb as *const u16).add(x as usize).read_unaligned() } as u32))
            } else {
                true
            };
            if pass {
                let (col, s) = if FLAT {
                    (v[0].c, v[0].s)
                } else {
                    let g = |i: usize| ((c[i].0 >> 16) & 255) as u32;
                    let h = |i: usize| ((sp[i].0 >> 16) & 255) as u32;
                    (g(0) | g(1) << 8 | g(2) << 16 | g(3) << 24, if t.has_s { h(0) | h(1) << 8 | h(2) << 16 } else { 0 })
                };
                let mut out = col;
                if TEX {
                    let iq = if t.persp { 1.0 / q } else { persp_w };
                    let img = unsafe { img.unwrap_unchecked() };
                    let tx = if one_level { texel0(st, &img.levels[0], u * iq, w * iq, linear) } else { sample(st, img, u * iq, w * iq, t.lod) };
                    out = if plain_mod { modulate(col, tx) } else { texfunc(st, col, tx) };
                }
                if s != 0 {
                    out = add_rgb(out, s);
                }
                if st.fog {
                    out = fog(st, out, f);
                }
                if SIMPLE {
                    put_simple(st, &rw, x as usize, zi, out);
                } else {
                    put(st, &rw, x as i32, zi, out);
                }
            }
            z += dz;
            q += dq;
            u += du;
            w += dw;
            f += df;
            if !FLAT {
                for k in c.iter_mut() {
                    k.0 += k.1;
                }
                if t.has_s {
                    for k in sp.iter_mut() {
                        k.0 += k.1;
                    }
                }
            }
        }
    }
    let _ = t.flat;
}

/// Produit (couleur + 1) · texel / 256, quatre composantes.
#[inline(always)]
fn modulate(p: u32, t: u32) -> u32 {
    let f = |i: u32| (((ch(p, i) + 1) * ch(t, i)) >> 8) << (8 * i);
    f(0) | f(1) | f(2) | f(3)
}

#[inline(always)]
fn fog(st: &State, out: u32, f: f32) -> u32 {
    let f = (f * 255.0).max(0.0).min(255.0) as u32;
    if f == 255 {
        return out;
    }
    let g = |i| (ch(out, i) * f + ch(st.fog_col, i) * (255 - f) + 127) / 255;
    g(0) | g(1) << 8 | g(2) << 16 | out & 0xFF00_0000
}

/// Fin du pixel sans test rare (profondeur déjà testée) : test alpha, mélange, écriture en 8888.
#[inline(always)]
fn put_simple(st: &State, r: &Row, x: usize, z: u32, color: u32) {
    if let Some((f, rf, m)) = st.atest {
        if !cmp(f, (color >> 24) & m, rf & m) {
            return;
        }
    }
    // SAFETY : x est dans la découpe, la ligne a été vérifiée par `row`.
    unsafe {
        let p = (r.fb as *mut u32).add(x);
        let dst = p.read_unaligned();
        if st.ztest && st.zwrite && !r.zb.is_null() {
            (r.zb as *mut u16).add(x).write_unaligned(z as u16);
        }
        let out = match st.blend {
            // Mélange le plus courant : alpha, 1 - alpha.
            Some((2, 3, 0)) => {
                let a = (color >> 24) * 2 + 1;
                let b = (255 - (color >> 24)) * 2 + 1;
                let f = |i: u32| ((((ch(color, i) * 2 + 1) * a) >> 10) + (((ch(dst, i) * 2 + 1) * b) >> 10)).min(255) << (8 * i);
                f(0) | f(1) | f(2)
            }
            Some(b) => blend(st, b, color, dst),
            None => color,
        };
        p.write_unaligned(out & 0xFF_FFFF | dst & 0xFF00_0000);
    }
}

fn rect(job: &Job, st: &State, p: &Prim, y0: i32, y1: i32) {
    let (a, b) = (p.v[0], p.v[1]);
    // Coordonnées triées ; la texture suit chaque coin.
    let (xa, xb, ua, ub) = if a.x <= b.x { (a.x, b.x, a.u, b.u) } else { (b.x, a.x, b.u, a.u) };
    let (ya, yb, va, vb) = if a.y <= b.y { (a.y, b.y, a.v, b.v) } else { (b.y, a.y, b.v, a.v) };
    if xa == xb || ya == yb {
        return;
    }
    // Quart de tour : u suit y et v suit x, chacun depuis son propre sommet.
    let (ua, ub, va, vb) = if p.swap {
        let (u0, u1) = if a.y <= b.y { (a.u, b.u) } else { (b.u, a.u) };
        let (v0, v1) = if a.x <= b.x { (a.v, b.v) } else { (b.v, a.v) };
        (u0, u1, v0, v1)
    } else {
        (ua, ub, va, vb)
    };
    let (dx, dy) = ((xb - xa) as f32, (yb - ya) as f32);
    // Premier et dernier pixels dont le centre est couvert.
    let (l, r) = (((xa + 7) >> 4).max(st.sc.0), (((xb + 7) >> 4) - 1).min(st.sc.2));
    let (t, o) = (((ya + 7) >> 4).max(y0), (((yb + 7) >> 4) - 1).min(y1));
    let z = b.z.clamp(0.0, 65535.0) as u32;
    let q = if b.q != 0.0 { 1.0 / b.q } else { 1.0 };
    if st.clear && st.mask == 0 && st.clear_color && st.clear_alpha && t <= o && l <= r && z >= st.zmin && z <= st.zmax {
        for y in t..=o {
            let rw = row(&job.mem, st, y);
            if rw.fb.is_null() {
                continue;
            }
            unsafe {
                if st.fmt == 3 {
                    std::slice::from_raw_parts_mut((rw.fb as *mut u32).add(l as usize), (r - l + 1) as usize).fill(b.c);
                } else {
                    std::slice::from_raw_parts_mut((rw.fb as *mut u16).add(l as usize), (r - l + 1) as usize).fill(pack(b.c, st.fmt) as u16);
                }
                if st.clear_depth && !rw.zb.is_null() {
                    std::slice::from_raw_parts_mut((rw.zb as *mut u16).add(l as usize), (r - l + 1) as usize).fill(z as u16);
                }
            }
        }
        return;
    }
    let (du, dv) = if p.swap { ((ub - ua) / dy, (vb - va) / dx) } else { ((ub - ua) / dx, (vb - va) / dy) };
    for y in t..=o {
        let rw = row(&job.mem, st, y);
        let fy = (y * 16 + 8 - ya) as f32;
        for x in l..=r {
            let fx = (x * 16 + 8 - xa) as f32;
            let (u, v) = if p.swap { (ua + fy * du, va + fx * dv) } else { (ua + fx * du, va + fy * dv) };
            let c = shade(st, b.c, b.s, b.f, u * q, v * q, p.lod);
            put(st, &rw, x, z, c);
        }
    }
}

fn line(job: &Job, st: &State, p: &Prim, y0: i32, y1: i32) {
    let (a, b) = (p.v[0], p.v[1]);
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let n = (dx.abs().max(dy.abs()) >> 4).max(1);
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let (x, y) = ((a.x as f32 + dx as f32 * t) as i32 >> 4, (a.y as f32 + dy as f32 * t) as i32 >> 4);
        if i == n || y < y0 || y > y1 || x < st.sc.0 || x > st.sc.2 {
            continue;
        }
        let m = |p: f32, q: f32| p + (q - p) * t;
        let mc = |p: u32, q: u32| {
            let f = |i| m(ch(p, i) as f32, ch(q, i) as f32) as u32;
            f(0) | f(1) << 8 | f(2) << 16 | f(3) << 24
        };
        let (c, s) = if p.flat { (b.c, b.s) } else { (mc(a.c, b.c), mc(a.s, b.s)) };
        let q = 1.0 / m(a.q, b.q);
        let col = shade(st, c, s, m(a.f, b.f), m(a.u, b.u) * q, m(a.v, b.v) * q, 0.0);
        put(st, &row(&job.mem, st, y), x, m(a.z, b.z).clamp(0.0, 65535.0) as u32, col);
    }
}

fn point(job: &Job, st: &State, p: &Prim, y0: i32, y1: i32) {
    let a = p.v[0];
    let (x, y) = (a.x >> 4, a.y >> 4);
    if y < y0 || y > y1 || x < st.sc.0 || x > st.sc.2 {
        return;
    }
    let col = shade(st, a.c, a.s, a.f, a.u / a.q, a.v / a.q, 0.0);
    put(st, &row(&job.mem, st, y), x, a.z.clamp(0.0, 65535.0) as u32, col);
}
