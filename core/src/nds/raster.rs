//! Rastériseur 3D : image de 256 × 192 tirée de la liste de polygones, d'une copie de la VRAM de textures
//! et des réglages, par des fils à part (tranches de lignes) pendant la fin du VBlank.
//! Pixel : 6 bits par composante, opacité 0-31 en 24-28.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use super::geom::{Geometry, Point, Poly, RenderRegs};
use super::gpu2d::{H, W};
use super::mem::Mem;

pub(super) const TEX: usize = 32 << 14;
pub(super) const PAL: usize = 8 << 14;
/// Lignes prises à la fois par un fil.
const CHUNK: usize = 8;

struct Job {
    polys: Arc<Vec<Poly>>,
    regs: RenderRegs,
    /// Textures puis palettes.
    vram: Arc<Vec<u8>>,
    next: AtomicUsize,
    out: Shared,
}

/// Image partagée : chaque fil n'écrit que les lignes qu'il a prises.
struct Shared(std::cell::UnsafeCell<Vec<Line>>);
// SAFETY : les lignes sont distribuées par `Job::next`, chacune à un seul fil ; lues après la fin de tous.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Clone)]
struct Line {
    color: [u32; W],
    depth: [u32; W],
    /// Bits 0-5 : identifiant translucide, 6 : présent, 8 : contour, 15 : brouillard, 24-29 : identifiant.
    attr: [u32; W],
    stencil: [u8; W],
}

pub struct Raster {
    pub frame: Vec<u32>,
    workers: Vec<Sender<Arc<Job>>>,
    done_tx: Sender<()>,
    done: Receiver<()>,
    running: Option<(Arc<Job>, usize)>,
    pub(super) vram: Arc<Vec<u8>>,
    pub(super) polys: Arc<Vec<Poly>>,
    lines: Option<Vec<Line>>,
    pub(super) regs: Option<RenderRegs>,
    /// Pages de la copie de VRAM changées par le dernier `snapshot` (un bit par page de 16 Ko).
    pub(super) dirty: u64,
    pub rendered: u64,
    threads: usize,
}

impl Raster {
    pub fn new() -> Raster {
        let (done_tx, done) = channel();
        let threads = std::env::var("NDS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
            let n = std::thread::available_parallelism().map_or(2, |n| n.get());
            (n / 2).clamp(1, 4)
        });
        Raster { frame: vec![0; W * H], workers: Vec::new(), done_tx, done, running: None, vram: Arc::new(vec![0; TEX + PAL]), polys: Arc::new(Vec::new()), lines: None, regs: None, dirty: 0, rendered: 0, threads }
    }

    /// Lance le rendu de la liste courante (rien à faire si rien n'a changé).
    pub fn start(&mut self, g: &Geometry, m: &Mem) {
        self.wait();
        if self.snapshot(g, m) {
            self.launch();
        }
    }

    /// Copie de la scène (liste, réglages, VRAM de textures) ; faux si rien n'a changé depuis la dernière.
    pub(super) fn snapshot(&mut self, g: &Geometry, m: &Mem) -> bool {
        let mut regs = g.regs.clone();
        regs.disp3dcnt = g.disp3dcnt;
        let mut changed = self.regs.as_ref() != Some(&regs);
        if changed {
            self.regs = Some(regs.clone());
        }
        if *self.polys != g.ready {
            Arc::make_mut(&mut self.polys).clone_from(&g.ready);
            changed = true;
        }
        let vram = Arc::make_mut(&mut self.vram);
        self.dirty = 0;
        for (z, base) in [(&m.tex, 0), (&m.texpal, TEX)] {
            for (p, &at) in z.at.iter().enumerate() {
                let src = &m.bytes()[at as usize..at as usize + 0x4000];
                let dst = &mut vram[base + (p << 14)..base + ((p + 1) << 14)];
                if src != dst {
                    dst.copy_from_slice(src);
                    self.dirty |= 1 << ((base >> 14) + p);
                    changed = true;
                }
            }
        }
        if changed {
            self.rendered += 1;
        }
        changed
    }

    /// Rendu de la scène copiée, par les fils du dessin logiciel.
    pub(super) fn launch(&mut self) {
        let Some(regs) = self.regs.clone() else { return };
        let job = Arc::new(Job {
            polys: self.polys.clone(),
            regs,
            vram: self.vram.clone(),
            next: AtomicUsize::new(0),
            out: Shared(std::cell::UnsafeCell::new(self.lines.take().unwrap_or_else(|| vec![Line { color: [0; W], depth: [0; W], attr: [0; W], stencil: [0; W] }; H]))),
        });
        if self.workers.is_empty() {
            for _ in 0..self.threads {
                let (tx, rx) = channel::<Arc<Job>>();
                let done = self.done_tx.clone();
                std::thread::spawn(move || {
                    crate::pool::worker_thread();
                    while let Ok(j) = rx.recv() {
                        work(&j);
                        drop(j);
                        let _ = done.send(());
                    }
                });
                self.workers.push(tx);
            }
        }
        for w in &self.workers {
            let _ = w.send(job.clone());
        }
        let n = self.workers.len();
        self.running = Some((job, n));
    }

    /// Attend la fin du rendu et range l'image.
    pub fn wait(&mut self) {
        let Some((job, n)) = self.running.take() else { return };
        // Le fil de la machine aide, puis attend les autres.
        work(&job);
        for _ in 0..n {
            let _ = self.done.recv();
        }
        // SAFETY : tous les fils ont fini.
        let lines = unsafe { &mut *job.out.0.get() };
        if job.regs.disp3dcnt & 0x20 != 0 {
            edges(lines, &job.regs);
            for l in lines.iter_mut() {
                fog(l, &job.regs);
            }
        }
        for (y, l) in lines.iter().enumerate() {
            self.frame[y * W..(y + 1) * W].copy_from_slice(&l.color);
        }
        self.lines = Some(std::mem::take(lines));
    }
}

#[cfg(test)]
impl Raster {
    /// Essais : rendu d'une scène donnée ; rend l'image, la profondeur et les attributs.
    pub(super) fn render_scene(&mut self, polys: &[Poly], regs: &RenderRegs, vram: &[u8]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        self.wait();
        self.polys = Arc::new(polys.to_vec());
        self.regs = Some(regs.clone());
        self.vram = Arc::new(vram.to_vec());
        self.launch();
        self.wait();
        let l = self.lines.as_ref().unwrap();
        (self.frame.clone(), l.iter().flat_map(|l| l.depth).collect(), l.iter().flat_map(|l| l.attr).collect())
    }
}

fn work(j: &Job) {
    loop {
        let y0 = j.next.fetch_add(CHUNK, Ordering::Relaxed);
        if y0 >= H {
            return;
        }
        for y in y0..(y0 + CHUNK).min(H) {
            // SAFETY : ligne prise par ce fil seul.
            let line = unsafe { &mut (&mut *j.out.0.get())[y] };
            render_line(j, y, line);
        }
    }
}

fn rgb6(c: u32) -> u32 {
    let e = |v: u32| if v != 0 { v * 2 + 1 } else { 0 };
    e(c & 31) | e(c >> 5 & 31) << 8 | e(c >> 10 & 31) << 16
}

fn clear(j: &Job, y: usize, l: &mut Line) {
    let r = &j.regs;
    let cc = r.clear_color;
    let id = (cc >> 24 & 63) << 24;
    if r.disp3dcnt & 0x4000 != 0 {
        // Image de fond : emplacements de textures 2 (couleur) et 3 (profondeur).
        let (ox, oy) = (r.clear_offset as usize & 0xFF, r.clear_offset as usize >> 8);
        for x in 0..W {
            let i = ((y + oy & 255) * 256 + (x + ox & 255)) * 2;
            let c = u16::from_le_bytes([j.vram[0x40000 + i], j.vram[0x40001 + i]]) as u32;
            let d = u16::from_le_bytes([j.vram[0x60000 + i], j.vram[0x60001 + i]]) as u32;
            l.color[x] = rgb6(c) | if c & 0x8000 != 0 { 31 << 24 } else { 0 };
            l.depth[x] = (d & 0x7FFF) * 0x200 + 0x1FF;
            l.attr[x] = id | d & 0x8000;
        }
    } else {
        l.color.fill(rgb6(cc) | (cc >> 16 & 31) << 24);
        l.depth.fill((r.clear_depth as u32 & 0x7FFF) * 0x200 + 0x1FF);
        l.attr.fill(id | cc & 0x8000);
    }
    l.stencil.fill(0);
}

fn render_line(j: &Job, y: usize, l: &mut Line) {
    clear(j, y, l);
    let mut masking = false;
    for p in j.polys.iter() {
        let shadow = p.attr >> 4 & 3 == 3;
        let mask = shadow && p.attr >> 24 & 63 == 0;
        if mask && !masking {
            l.stencil.fill(0);
        }
        masking = mask;
        let flat = p.top == p.bottom;
        let y = y as i32;
        if y < p.top || (y >= p.bottom && !(flat && y == p.top)) {
            continue;
        }
        span(j, p, y, l, mask);
    }
    if j.regs.disp3dcnt & 0x20 == 0 {
        fog(l, &j.regs);
    }
}

/// Bout d'une ligne de polygone : x, 1/w, et attributs divisés par w.
#[derive(Clone, Copy)]
pub(super) struct End {
    pub x: i32,
    pub iw: f32,
    pub z: f64,
    pub a: [f32; 5],
}

fn edge_at(a: &Point, b: &Point, y: i32, wbuf: bool) -> End {
    let dy = b.y - a.y;
    let x = a.x + ((b.x - a.x) as i64 * (y - a.y) as i64).div_euclid(dy.max(1) as i64) as i32;
    let t = if dy > 0 { (y - a.y) as f32 / dy as f32 } else { 0.0 };
    mix(a, b, t, x, wbuf)
}
pub(super) fn mix(a: &Point, b: &Point, t: f32, x: i32, wbuf: bool) -> End {
    let (ia, ib) = (1.0 / a.w.max(1) as f32, 1.0 / b.w.max(1) as f32);
    let l = |p: f32, q: f32| p * ia + (q * ib - p * ia) * t;
    let z = if wbuf {
        // Profondeur W : avec la perspective.
        let iw = ia + (ib - ia) * t;
        ((a.z as f64 * ia as f64 + (b.z as f64 * ib as f64 - a.z as f64 * ia as f64) * t as f64) / iw as f64).max(0.0)
    } else {
        a.z as f64 + (b.z - a.z) as f64 * t as f64
    };
    End {
        x,
        iw: ia + (ib - ia) * t,
        z,
        a: [
            l(a.c[0] as f32, b.c[0] as f32),
            l(a.c[1] as f32, b.c[1] as f32),
            l(a.c[2] as f32, b.c[2] as f32),
            l(a.t[0] as f32, b.t[0] as f32),
            l(a.t[1] as f32, b.t[1] as f32),
        ],
    }
}

fn span(j: &Job, p: &Poly, y: i32, l: &mut Line, mask: bool) {
    let mut left: Option<End> = None;
    let mut right: Option<End> = None;
    for i in 0..p.n {
        let (mut a, mut b) = (&p.pts[i], &p.pts[(i + 1) % p.n]);
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        let ends: &[End] = if p.top == p.bottom {
            &[edge_at(a, a, y, p.wbuffer), edge_at(b, b, y, p.wbuffer)]
        } else if a.y <= y && y < b.y {
            &[edge_at(a, b, y, p.wbuffer)]
        } else {
            continue;
        };
        for e in ends {
            if left.is_none_or(|f| e.x < f.x) {
                left = Some(*e);
            }
            if right.is_none_or(|f| e.x > f.x || (e.x == f.x && false)) {
                right = Some(*e);
            }
        }
    }
    let (Some(a), Some(b)) = (left, right) else { return };
    let xs = a.x;
    let xe = b.x.max(xs + 1);
    let len = (b.x - a.x).max(1) as f32;
    let alpha = p.attr >> 16 & 31;
    let wire = alpha == 0;
    let mut tex = Tex::new(p, j);
    let persp = (a.iw - b.iw).abs() > a.iw.abs() * 1e-5;
    let (x0, x1) = (xs.max(0), xe.min(W as i32));
    if x0 >= x1 {
        return;
    }
    let inv = 1.0 / len;
    let d_iw = (b.iw - a.iw) * inv;
    let d: [f32; 5] = std::array::from_fn(|k| (b.a[k] - a.a[k]) * inv);
    let dz = (b.z - a.z) / len as f64;
    let w0 = 1.0 / a.iw;
    let equal = p.attr & 0x4000 != 0;
    let tol = if p.wbuffer { 0xFF } else { 0x200 };
    let mode = p.attr >> 4 & 3;
    let shadow = mode == 3;
    let id = p.attr >> 24 & 63;
    let last = p.bottom - 1;
    let texturing = tex.fmt != 0 && j.regs.disp3dcnt & 1 != 0;
    // Couleur unie sur la ligne : calculée une fois.
    let flat = (0..3).all(|k| (a.a[k] / a.iw - b.a[k] / b.iw).abs() < 0.5);
    let vc = |iw_w: f32, k: f32| -> [u32; 3] { std::array::from_fn(|c| (((a.a[c] + d[c] * k) * iw_w).clamp(0.0, 511.0) as u32) >> 3) };
    let fixed = vc(w0, 0.0);
    for x in x0..x1 {
        let k = (x - xs) as f32;
        if wire && !(x == xs || x == xe - 1 || y == p.top || y == last) {
            continue;
        }
        let xi = x as usize;
        let iw = a.iw + d_iw * k;
        let w = if persp { 1.0 / iw } else { w0 };
        let z = if p.wbuffer && persp {
            ((a.z * a.iw as f64 + (b.z * b.iw as f64 - a.z * a.iw as f64) * (k * inv) as f64) * w as f64) as i64
        } else {
            (a.z + dz * k as f64) as i64
        }
        .clamp(0, 0xFF_FFFF) as u32;
        let dst = l.depth[xi];
        let pass = if equal { z.abs_diff(dst) <= tol } else { z < dst };
        if mask {
            if !pass {
                l.stencil[xi] = 1;
            }
            continue;
        }
        if !pass {
            continue;
        }
        if shadow && (l.stencil[xi] == 0 || l.attr[xi] >> 24 & 63 == id) {
            continue;
        }
        let v = if flat { fixed } else { vc(w, k) };
        let (c, al) = if texturing {
            let s = ((a.a[3] + d[3] * k) * w).floor() as i32 >> 4;
            let t = ((a.a[4] + d[4] * k) * w).floor() as i32 >> 4;
            let (tc, ta) = tex.sample(s, t);
            shade(v, if wire { 31 } else { alpha }, tc, ta, mode, &j.regs)
        } else {
            let al = if wire { 31 } else { alpha };
            if mode == 2 {
                let toon = rgb6(j.regs.toon[(v[0] >> 1) as usize & 31] as u32);
                if j.regs.disp3dcnt & 2 != 0 {
                    let h: [u32; 3] = std::array::from_fn(|k| (v[0] + (toon >> (8 * k) & 63)).min(63));
                    (h[0] | h[1] << 8 | h[2] << 16, al)
                } else {
                    (toon, al)
                }
            } else {
                (v[0] | v[1] << 8 | v[2] << 16, al)
            }
        };
        let aref = if j.regs.disp3dcnt & 4 != 0 { j.regs.alpha_ref as u32 } else { 0 };
        if al <= aref {
            continue;
        }
        let at = l.attr[xi];
        let pfog = p.attr & 0x8000;
        if al == 31 {
            l.color[xi] = c | 31 << 24;
            l.depth[xi] = z;
            l.attr[xi] = id << 24 | pfog | 0x100;
        } else {
            if at & 0x40 != 0 && at & 63 == id {
                continue;
            }
            let old = l.color[xi];
            let da = old >> 24 & 31;
            l.color[xi] = if da != 0 && j.regs.disp3dcnt & 8 != 0 {
                let f = |s: u32| ((c >> s & 63) * (al + 1) + (old >> s & 63) * (31 - al)) >> 5 << s;
                f(0) | f(8) | f(16) | da.max(al) << 24
            } else {
                c | al << 24
            };
            if p.attr & 0x800 != 0 {
                l.depth[xi] = z;
            }
            l.attr[xi] = at & 0x3F00_0100 | id | 0x40 | at & pfog;
        }
    }
}

/// Couleur du sommet et texel combinés selon le mode du polygone.
fn shade(v: [u32; 3], va: u32, tc: u32, ta: u32, mode: u32, r: &RenderRegs) -> (u32, u32) {
    let t = [tc & 63, tc >> 8 & 63, tc >> 16 & 63];
    let pack = |f: &dyn Fn(usize) -> u32| f(0) | f(1) << 8 | f(2) << 16;
    match mode {
        1 => (pack(&|k| if ta == 31 { t[k] } else { (t[k] * ta + v[k] * (31 - ta)) >> 5 }), va),
        2 => {
            let toon = rgb6(r.toon[(v[0] >> 1) as usize & 31] as u32);
            let tn = [toon & 63, toon >> 8 & 63, toon >> 16 & 63];
            let al = ((ta + 1) * (va + 1) - 1) >> 5;
            if r.disp3dcnt & 2 != 0 {
                (pack(&|k| (((t[k] + 1) * (v[0] + 1) - 1 >> 6) + tn[k]).min(63)), al)
            } else {
                (pack(&|k| (t[k] + 1) * (tn[k] + 1) - 1 >> 6), al)
            }
        }
        _ => (pack(&|k| (t[k] + 1) * (v[k] + 1) - 1 >> 6), ((ta + 1) * (va + 1) - 1) >> 5),
    }
}

/// Texture d'un polygone.
struct Tex<'a> {
    vram: &'a [u8],
    fmt: u32,
    base: usize,
    pal: usize,
    w: i32,
    h: i32,
    param: u32,
    /// Dernier texel lu.
    last: (i32, i32),
    value: (u32, u32),
}

impl<'a> Tex<'a> {
    fn new(p: &Poly, j: &'a Job) -> Tex<'a> {
        let fmt = p.tex >> 26 & 7;
        Tex {
            vram: &j.vram,
            fmt,
            base: (p.tex as usize & 0xFFFF) << 3,
            pal: (p.pal as usize) << if fmt == 2 { 3 } else { 4 },
            w: 8 << (p.tex >> 20 & 7),
            h: 8 << (p.tex >> 23 & 7),
            param: p.tex,
            last: (i32::MIN, 0),
            value: (0, 0),
        }
    }
    fn wrap(v: i32, n: i32, repeat: bool, flip: bool) -> i32 {
        if !repeat {
            return v.clamp(0, n - 1);
        }
        if flip && v & n != 0 {
            n - 1 - (v & (n - 1))
        } else {
            v & (n - 1)
        }
    }
    #[inline]
    fn byte(&self, at: usize) -> u32 {
        self.vram[at & (TEX - 1)] as u32
    }
    #[inline]
    fn color(&self, i: usize) -> u32 {
        let at = TEX + ((self.pal + i * 2) & (PAL - 2));
        u16::from_le_bytes([self.vram[at], self.vram[at + 1]]) as u32
    }
    #[inline]
    fn sample(&mut self, s: i32, t: i32) -> (u32, u32) {
        if self.last == (s, t) {
            return self.value;
        }
        self.last = (s, t);
        let s = Self::wrap(s, self.w, self.param & 1 << 16 != 0, self.param & 1 << 18 != 0);
        let t = Self::wrap(t, self.h, self.param & 1 << 17 != 0, self.param & 1 << 19 != 0);
        let i = (t * self.w + s) as usize;
        let zero = self.param & 1 << 29 != 0;
        self.value = match self.fmt {
            1 => {
                let b = self.byte(self.base + i);
                let a = b >> 5;
                (rgb6(self.color(b as usize & 31)), a * 4 + a / 2)
            }
            2 => {
                let c = self.byte(self.base + i / 4) >> (i % 4 * 2) & 3;
                (rgb6(self.color(c as usize)), if c == 0 && zero { 0 } else { 31 })
            }
            3 => {
                let c = self.byte(self.base + i / 2) >> (i % 2 * 4) & 15;
                (rgb6(self.color(c as usize)), if c == 0 && zero { 0 } else { 31 })
            }
            4 => {
                let c = self.byte(self.base + i);
                (rgb6(self.color(c as usize)), if c == 0 && zero { 0 } else { 31 })
            }
            5 => self.compressed(s as usize, t as usize),
            6 => {
                let b = self.byte(self.base + i);
                (rgb6(self.color(b as usize & 7)), b >> 3)
            }
            _ => {
                let c = self.byte(self.base + i * 2) | self.byte(self.base + i * 2 + 1) << 8;
                (rgb6(c), if c & 0x8000 != 0 { 31 } else { 0 })
            }
        };
        self.value
    }
    fn compressed(&self, s: usize, t: usize) -> (u32, u32) {
        let at = self.base + ((t & !3) * (self.w as usize >> 2)) + (s & !3) + (t & 3);
        let c = self.byte(at) >> ((s & 3) * 2) & 3;
        // Informations de palette : emplacement 1, à mi-vitesse.
        let block = at & !3;
        let info_at = 0x20000 + ((block & 0x1FFFF) >> 1) + if block & 0x40000 != 0 { 0x10000 } else { 0 };
        let info = self.byte(info_at) | self.byte(info_at + 1) << 8;
        let p = (info & 0x3FFF) as usize * 2;
        let col = |k: usize| self.color(p + k);
        let mixc = |a: u32, b: u32, x: u32, y: u32, d: u32| {
            let f = |s: u32| ((a >> s & 31) * x + (b >> s & 31) * y) / d << s;
            f(0) | f(5) | f(10)
        };
        let v = match (info >> 14, c) {
            (_, 0) => col(0),
            (_, 1) => col(1),
            (0 | 2, 2) => col(2),
            (2, 3) => col(3),
            (1, 2) => mixc(col(0), col(1), 1, 1, 2),
            (0 | 1, 3) => return (0, 0),
            (3, 2) => mixc(col(0), col(1), 5, 3, 8),
            _ => mixc(col(0), col(1), 3, 5, 8),
        };
        (rgb6(v), 31)
    }
}

fn edges(lines: &mut [Line], r: &RenderRegs) {
    let cid = r.clear_color >> 24 & 63;
    let cz = (r.clear_depth as u32 & 0x7FFF) * 0x200 + 0x1FF;
    let mut marks = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let a = lines[y].attr[x];
            if a & 0x100 == 0 {
                continue;
            }
            let (id, z) = (a >> 24 & 63, lines[y].depth[x]);
            let at = |x: i32, y: i32| {
                if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
                    (cid, cz)
                } else {
                    (lines[y as usize].attr[x as usize] >> 24 & 63, lines[y as usize].depth[x as usize])
                }
            };
            let (xi, yi) = (x as i32, y as i32);
            if [at(xi - 1, yi), at(xi + 1, yi), at(xi, yi - 1), at(xi, yi + 1)].iter().any(|&(i, d)| i != id && z < d) {
                marks.push((x, y, rgb6(r.edge[(id >> 3) as usize] as u32)));
            }
        }
    }
    for (x, y, c) in marks {
        let p = &mut lines[y].color[x];
        *p = *p & 0xFF00_0000 | c;
    }
}

fn fog(l: &mut Line, r: &RenderRegs) {
    if r.disp3dcnt & 0x80 == 0 {
        return;
    }
    let shift = r.disp3dcnt as u32 >> 8 & 15;
    let off = (r.fog_offset as u32 & 0x7FFF) * 0x200;
    let fc = rgb6(r.fog_color);
    let fa = r.fog_color >> 16 & 31;
    let alpha_only = r.disp3dcnt & 0x40 != 0;
    let table = |i: usize| r.fog_table[if i == 0 { 0 } else { (i - 1).min(31) }] as u32;
    for x in 0..W {
        if l.attr[x] & 0x8000 == 0 {
            continue;
        }
        let z = l.depth[x];
        let (id, frac) = if z < off {
            (0, 0)
        } else {
            let v = ((z - off) as u64 >> 2) << shift;
            if v >> 17 >= 32 {
                (32, 0)
            } else {
                ((v >> 17) as usize, (v & 0x1FFFF) as u32)
            }
        };
        let mut d = ((table(id) as u64 * (0x20000 - frac) as u64 + table(id + 1) as u64 * frac as u64) >> 17) as u32;
        if d >= 127 {
            d = 128;
        }
        let c = l.color[x];
        let a = (fa * d + (c >> 24 & 31) * (128 - d)) >> 7;
        let rgb = if alpha_only {
            c & 0x3F3F3F
        } else {
            let f = |s: u32| ((fc >> s & 63) * d + (c >> s & 63) * (128 - d)) >> 7 << s;
            f(0) | f(8) | f(16)
        };
        l.color[x] = rgb | a << 24;
    }
}
