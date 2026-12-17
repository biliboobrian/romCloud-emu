//! Dessin logiciel : triangles découpés en quadruplets de pixels, nuanceur de pixels traduit, profondeur, gabarit,
//! mélange. Les dessins s'accumulent puis sont exécutés par bandes horizontales réparties entre plusieurs fils.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::latte::{Binds, Ctx, Shader, ONES, V};
use super::tex;

/// Cible de couleur ou de profondeur, rangée linéairement chez l'hôte.
pub struct Target {
    pub w: usize,
    pub h: usize,
    pub format: u32,
    pub num: u32,
    /// Octets par élément.
    pub bpp: usize,
    data: UnsafeCell<Vec<u8>>,
    /// Profondeur (simple) et gabarit.
    z: UnsafeCell<Vec<f32>>,
    s: UnsafeCell<Vec<u8>>,
    pub depth: bool,
}
// SAFETY : les bandes écrivent des lignes différentes ; hors dessin, un seul fil y accède.
unsafe impl Sync for Target {}
unsafe impl Send for Target {}

impl Target {
    pub fn new(w: usize, h: usize, format: u32, num: u32, depth: bool) -> Target {
        let bpp = (tex::bpp(format).0 / 8) as usize;
        let n = w * h;
        Target { w, h, format, num, bpp, data: UnsafeCell::new(vec![0; if depth { 0 } else { n * bpp }]), z: UnsafeCell::new(vec![0.0; if depth { n } else { 0 }]), s: UnsafeCell::new(vec![0; if depth { n } else { 0 }]), depth }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn bytes(&self) -> &mut Vec<u8> {
        unsafe { &mut *self.data.get() }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn zs(&self) -> (&mut Vec<f32>, &mut Vec<u8>) {
        unsafe { (&mut *self.z.get(), &mut *self.s.get()) }
    }
    /// Profondeur et gabarit → éléments de la mémoire.
    pub fn pack_depth(&self) -> Vec<u8> {
        let (z, s) = self.zs();
        let mut o = vec![0; self.w * self.h * self.bpp];
        for ((d, &z), &s) in o.chunks_exact_mut(self.bpp).zip(z.iter()).zip(s.iter()) {
            match self.format {
                5 => d.copy_from_slice(&((z * 65535.0 + 0.5) as u16).to_le_bytes()),
                17 | 18 => d.copy_from_slice(&((z as f64 * 16_777_215.0 + 0.5) as u32 | (s as u32) << 24).to_le_bytes()),
                28 => {
                    d[..4].copy_from_slice(&z.to_le_bytes());
                    d[4] = s;
                }
                _ => d.copy_from_slice(&z.to_le_bytes()),
            }
        }
        o
    }
    pub fn unpack_depth(&self, b: &[u8]) {
        let (z, s) = self.zs();
        for ((d, z), s) in b.chunks_exact(self.bpp).zip(z.iter_mut()).zip(s.iter_mut()) {
            match self.format {
                5 => *z = u16::from_le_bytes([d[0], d[1]]) as f32 / 65535.0,
                17 | 18 => {
                    let v = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                    *z = ((v & 0xFF_FFFF) as f64 / 16_777_215.0) as f32;
                    *s = (v >> 24) as u8;
                }
                28 => {
                    *z = f32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                    *s = d[4];
                }
                _ => *z = f32::from_le_bytes([d[0], d[1], d[2], d[3]]),
            }
        }
    }
}

/// Entrée interpolée du nuanceur de pixels (registre i).
#[derive(Clone, Copy, Debug)]
pub struct Input {
    /// Paramètre du nuanceur de sommets, ou valeur par défaut.
    pub param: Option<u8>,
    pub default: [f32; 4],
    pub flat: bool,
    pub linear: bool,
    /// Coordonnée de sprite.
    pub sprite: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Blend {
    pub on: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub asrc: u32,
    pub adst: u32,
    pub aop: u32,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct StencilSide {
    pub func: u32,
    pub fail: u32,
    pub zpass: u32,
    pub zfail: u32,
    pub mask: u8,
    pub write: u8,
    pub refv: u8,
}

pub struct State {
    pub ps: Option<Arc<Shader>>,
    pub binds: Binds,
    pub inputs: Vec<Input>,
    pub pos_gpr: Option<u32>,
    pub face: Option<(u32, u32)>,
    pub colors: Vec<Option<Arc<Target>>>,
    /// Sortie du nuanceur pour chaque cible, masque d'écriture, mélange, permutation des composantes.
    pub out: Vec<usize>,
    pub masks: Vec<u32>,
    pub blends: Vec<Blend>,
    pub swaps: Vec<u32>,
    pub blend_const: [f32; 4],
    pub rop: u32,
    pub alpha: Option<(u32, f32)>,
    pub depth: Option<Arc<Target>>,
    pub z_test: bool,
    pub z_write: bool,
    pub z_func: u32,
    pub z_export: bool,
    pub stencil: Option<[StencilSide; 2]>,
    pub scissor: [i32; 4],
    pub z_range: (f32, f32),
    /// Le nuanceur peut écarter des pixels.
    pub kills: bool,
    pub sample_mask: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Vertex {
    /// Écran : x, y, z, 1 / w.
    pub p: [f32; 4],
    /// x et y en 1/256 de pixel.
    pub q: [i64; 2],
}
impl Vertex {
    #[inline]
    pub fn new(p: [f32; 4]) -> Vertex {
        Vertex { p, q: [fix(p[0]), fix(p[1])] }
    }
}
/// Arrondi au 1/256 de pixel le plus proche (au pair quand il y a égalité).
#[inline]
fn fix(f: f32) -> i64 {
    // Sous 2^22, l'addition fait l'arrondi : sans l'appel de bibliothèque des processeurs x86 de base.
    const M: f32 = 12_582_912.0;
    let x = f * 256.0;
    if x.abs() < 4_194_304.0 { ((x + M) - M) as i32 as i64 } else { x.round_ties_even() as i64 }
}

pub struct Tri {
    pub v: [u32; 3],
    pub front: bool,
    y0: i32,
    y1: i32,
    x0: i32,
    x1: i32,
    /// Arêtes : a x + b y + c en 1/256 de pixel, valeur au centre du pixel (0, 0).
    a: [i64; 3],
    b: [i64; 3],
    c: [i64; 3],
    inv: f64,
    pub offset: f32,
}

/// Triangle pour le processeur graphique : sommets dans l'ordre d'envoi, décalage de profondeur.
#[derive(Clone, Copy)]
pub struct Flat {
    pub v: [u32; 3],
    pub offset: f32,
}
/// Mêmes choix que `setup` (aire nulle, faces cachées, hors du cadre), sans préparer les arêtes.
/// `offs` : décalages de profondeur de l'avant et de l'arrière.
#[inline]
pub fn setup_flat(st: &State, v: &[Vertex], i: [u32; 3], cull: (bool, bool, bool), offs: [(f32, f32, f32); 2]) -> Option<Flat> {
    let p = i.map(|k| v[k as usize].q);
    let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    if area == 0 {
        return None;
    }
    let front = (area > 0) == cull.2;
    if if front { cull.0 } else { cull.1 } {
        return None;
    }
    let (minx, maxx) = (p[0][0].min(p[1][0]).min(p[2][0]), p[0][0].max(p[1][0]).max(p[2][0]));
    let (miny, maxy) = (p[0][1].min(p[1][1]).min(p[2][1]), p[0][1].max(p[1][1]).max(p[2][1]));
    let s = st.scissor;
    if ((minx + 127 >> 8) as i32).max(s[0]) >= ((maxx - 128 >> 8) as i32 + 1).min(s[2]) || ((miny + 127 >> 8) as i32).max(s[1]) >= ((maxy - 128 >> 8) as i32 + 1).min(s[3]) {
        return None;
    }
    let o = offs[!front as usize];
    let offset = if o.0 != 0.0 || o.1 != 0.0 { setup(st, v, i, cull, o)?.offset } else { 0.0 };
    // Sens des aiguilles d'une montre pour une face avant, l'inverse pour une face arrière.
    Some(Flat { v: if (area < 0) == front { [i[0], i[2], i[1]] } else { i }, offset })
}

/// Dessin : état, sommets et triangles.
pub struct Draw {
    pub st: Arc<State>,
    pub verts: Vec<Vertex>,
    /// Paramètres : [sommet × n].
    pub params: Vec<[f32; 4]>,
    pub n: usize,
    pub tris: Vec<Tri>,
    /// Dessin par le processeur graphique : triangles gardés ici, sans leurs arêtes.
    pub flat: Option<Vec<Flat>>,
}

/// Prépare un triangle ; None s'il est vide, caché ou hors de la découpe.
pub fn setup(st: &State, v: &[Vertex], i: [u32; 3], cull: (bool, bool, bool), offset: (f32, f32, f32)) -> Option<Tri> {
    let p = i.map(|k| (v[k as usize].q[0], v[k as usize].q[1]));
    let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
    if area == 0 {
        return None;
    }
    // Écran (y vers le bas) : aire positive = sens des aiguilles d'une montre.
    let front = (area > 0) == cull.2;
    if if front { cull.0 } else { cull.1 } {
        return None;
    }
    let mut o = [0usize, 1, 2];
    if area < 0 {
        o.swap(1, 2);
    }
    let q = o.map(|k| p[k]);
    let (minx, maxx) = (q.iter().map(|a| a.0).min().unwrap(), q.iter().map(|a| a.0).max().unwrap());
    let (miny, maxy) = (q.iter().map(|a| a.1).min().unwrap(), q.iter().map(|a| a.1).max().unwrap());
    let s = st.scissor;
    let x0 = ((minx - 128 + 255).div_euclid(256) as i32).max(s[0]);
    let x1 = ((maxx - 128).div_euclid(256) as i32 + 1).min(s[2]);
    let y0 = ((miny - 128 + 255).div_euclid(256) as i32).max(s[1]);
    let y1 = ((maxy - 128).div_euclid(256) as i32 + 1).min(s[3]);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let (mut a, mut b, mut c) = ([0; 3], [0; 3], [0; 3]);
    // Arête k : opposée au sommet k.
    for k in 0..3 {
        let (s, t) = (q[(k + 1) % 3], q[(k + 2) % 3]);
        let (dx, dy) = (t.0 - s.0, t.1 - s.1);
        // Intérieur : dx (y - sy) - dy (x - sx) ≥ 0 ; règle du bord gauche et du haut.
        let top_left = dy < 0 || dy == 0 && dx > 0;
        a[k] = -dy * 256;
        b[k] = dx * 256;
        c[k] = dx * (128 - s.1) - dy * (128 - s.0) - if top_left { 0 } else { 1 };
    }
    let inv = 1.0 / area.abs() as f64;
    let vi = o.map(|k| i[k]);
    let mut off = 0.0;
    if offset.0 != 0.0 || offset.1 != 0.0 {
        let z = vi.map(|k| v[k as usize].p[2] as f64);
        let dx = (a[1] as f64 * (z[1] - z[0]) + a[2] as f64 * (z[2] - z[0])) * inv;
        let dy = (b[1] as f64 * (z[1] - z[0]) + b[2] as f64 * (z[2] - z[0])) * inv;
        off = (dx.abs().max(dy.abs()) * offset.0 as f64 + offset.1 as f64 * (1.0 / 16_777_216.0)) as f32;
        if offset.2 > 0.0 {
            off = off.min(offset.2);
        } else if offset.2 < 0.0 {
            off = off.max(offset.2);
        }
    }
    Some(Tri { v: vi, front, y0, y1, x0, x1, a, b, c, inv, offset: off })
}

fn factor(f: u32, s: [f32; 4], s1: [f32; 4], d: [f32; 4], k: [f32; 4], i: usize) -> f32 {
    match f {
        0 => 0.0,
        1 => 1.0,
        2 => s[i],
        3 => 1.0 - s[i],
        4 => s[3],
        5 => 1.0 - s[3],
        6 => d[3],
        7 => 1.0 - d[3],
        8 => d[i],
        9 => 1.0 - d[i],
        10 => if i == 3 { 1.0 } else { s[3].min(1.0 - d[3]) },
        13 => k[i],
        14 => 1.0 - k[i],
        15 => s1[i],
        16 => 1.0 - s1[i],
        17 => s1[3],
        18 => 1.0 - s1[3],
        19 => k[3],
        20 => 1.0 - k[3],
        _ => 1.0,
    }
}
fn combine(op: u32, s: f32, sf: f32, d: f32, df: f32) -> f32 {
    match op {
        0 => s * sf + d * df,
        1 => s * sf - d * df,
        2 => s.min(d),
        3 => s.max(d),
        _ => d * df - s * sf,
    }
}
pub fn blend(b: &Blend, s: [f32; 4], s1: [f32; 4], d: [f32; 4], k: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|i| {
        let (sf, df, op) = if i == 3 { (b.asrc, b.adst, b.aop) } else { (b.src, b.dst, b.op) };
        combine(op, s[i], factor(sf, s, s1, d, k, i), d[i], factor(df, s, s1, d, k, i))
    })
}
fn stencil_op(op: u32, v: u8, r: u8) -> u8 {
    match op {
        0 => v,
        1 => 0,
        2 => r,
        3 => v.saturating_add(1),
        4 => v.saturating_sub(1),
        5 => !v,
        6 => v.wrapping_add(1),
        _ => v.wrapping_sub(1),
    }
}
/// Permutation des composantes d'une cible (COMP_SWAP) : composante du nuanceur rangée en `i`.
pub fn swap_out(sw: u32, n: usize, c: [f32; 4]) -> [f32; 4] {
    match (sw, n) {
        (0, _) => c,
        (1, 4) => [c[2], c[1], c[0], c[3]],
        (2, 4) => [c[3], c[2], c[1], c[0]],
        (3, 4) => [c[3], c[0], c[1], c[2]],
        (1, 3) => [c[2], c[1], c[0], c[3]],
        (1, 2) => [c[0], c[3], 0.0, 0.0],
        (2, 2) => [c[1], c[0], 0.0, 0.0],
        (3, 2) => [c[3], c[0], 0.0, 0.0],
        (1, 1) => [c[1], 0.0, 0.0, 0.0],
        (2, 1) => [c[2], 0.0, 0.0, 0.0],
        (3, 1) => [c[3], 0.0, 0.0, 0.0],
        _ => c,
    }
}
pub fn swap_in(sw: u32, n: usize, c: [f32; 4]) -> [f32; 4] {
    match (sw, n) {
        (1, 4) | (1, 3) => [c[2], c[1], c[0], c[3]],
        (2, 4) => [c[3], c[2], c[1], c[0]],
        (3, 4) => [c[1], c[2], c[3], c[0]],
        (2, 2) => [c[1], c[0], c[2], c[3]],
        _ => c,
    }
}

/// Fils de dessin, gardés d'un dessin à l'autre (en créer coûte plus cher que beaucoup de dessins).
pub struct Pool {
    tx: Vec<std::sync::mpsc::Sender<Job>>,
    done: std::sync::mpsc::Receiver<()>,
}
/// Travail commun : pointeur vers une fermeture qui vit jusqu'à la fin de `Pool::run`.
struct Job(*const (dyn Fn() + Sync));
// SAFETY : `run` attend la fin de tous les fils avant de rendre la main.
unsafe impl Send for Job {}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let (dtx, done) = std::sync::mpsc::channel();
        let tx = (0..n)
            .map(|_| {
                let (tx, rx) = std::sync::mpsc::channel::<Job>();
                let d = dtx.clone();
                std::thread::spawn(move || {
                    crate::pool::worker_thread();
                    while let Ok(j) = rx.recv() {
                        // SAFETY : voir `Job`.
                        unsafe { (*j.0)() };
                        if d.send(()).is_err() {
                            return;
                        }
                    }
                });
                tx
            })
            .collect();
        Pool { tx, done }
    }
    /// Exécute `f` sur ce fil et sur `n` autres.
    fn run(&self, n: usize, f: &(dyn Fn() + Sync)) {
        let n = n.min(self.tx.len());
        // SAFETY : la durée de vie est étendue jusqu'à la fin de cette fonction, qui attend tous les fils.
        let p: *const (dyn Fn() + Sync) = unsafe { std::mem::transmute(f as *const (dyn Fn() + Sync)) };
        for t in &self.tx[..n] {
            t.send(Job(p)).expect("fil de dessin");
        }
        f();
        for _ in 0..n {
            self.done.recv().expect("fil de dessin");
        }
    }
}

/// Exécute les dessins ; rend le nombre de pixels écrits.
pub fn run(draws: &[Draw], pool: &Pool) -> u64 {
    if draws.is_empty() {
        return 0;
    }
    let y0 = draws.iter().flat_map(|d| &d.tris).map(|t| t.y0).min().unwrap_or(0).max(0) & !31;
    let y1 = draws.iter().flat_map(|d| &d.tris).map(|t| t.y1).max().unwrap_or(0);
    let area: i64 = draws.iter().flat_map(|d| &d.tris).map(|t| (t.x1 - t.x0) as i64 * (t.y1 - t.y0) as i64).sum();
    let bands = ((y1 - y0 + 31) / 32).max(0) as usize;
    let next = AtomicUsize::new(0);
    let total = std::sync::atomic::AtomicU64::new(0);
    let work = || {
        let mut ctx = Ctx::new();
        let mut n = 0;
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= bands {
                break;
            }
            let (a, b) = (y0 + 32 * k as i32, y0 + 32 * (k as i32 + 1));
            for d in draws {
                n += band(d, &mut ctx, a, b);
            }
        }
        total.fetch_add(n, Ordering::Relaxed);
    };
    // Petit dessin : sur ce fil seulement ; sinon un fil par tranche de 4000 pixels, au plus un par bande.
    let threads = pool.tx.len().min(bands.saturating_sub(1)).min((area / 4000) as usize);
    pool.run(threads, &work);
    total.load(Ordering::Relaxed)
}

fn band(d: &Draw, ctx: &mut Ctx, ya: i32, yb: i32) -> u64 {
    let st = &*d.st;
    let mut pixels = 0;
    let mut bound = false;
    for t in &d.tris {
        if t.y1 <= ya || t.y0 >= yb {
            continue;
        }
        if !bound {
            if let Some(s) = &st.ps {
                ctx.bind(&st.binds, &s.program);
            }
            ctx.mask = ONES;
            bound = true;
        }
        pixels += tri(d, st, t, ctx, t.y0.max(ya), t.y1.min(yb));
    }
    pixels
}

fn tri(d: &Draw, st: &State, t: &Tri, ctx: &mut Ctx, ya: i32, yb: i32) -> u64 {
    let v = t.v.map(|i| d.verts[i as usize]);
    let iw = v.map(|v| v.p[3]);
    // Paramètres utilisés, divisés par w (ou non).
    let mut par: [[[f32; 4]; 3]; 32] = [[[0.0; 4]; 3]; 32];
    for (k, i) in st.inputs.iter().enumerate().take(32) {
        if let Some(p) = i.param {
            let at = |j: usize| d.params[t.v[j] as usize * d.n + p as usize];
            if i.flat {
                // Premier sommet de la primitive.
                let f = d.params[t.v[0] as usize * d.n + p as usize];
                par[k] = [f; 3];
            } else {
                let a: [[f32; 4]; 3] = std::array::from_fn(|j| if i.linear { at(j) } else { at(j).map(|x| x * iw[j]) });
                par[k] = [a[0], std::array::from_fn(|c| a[1][c] - a[0][c]), std::array::from_fn(|c| a[2][c] - a[0][c])];
            }
        }
    }
    let inv = t.inv as f32;
    let (z0, z1, z2) = (v[0].p[2], v[1].p[2] - v[0].p[2], v[2].p[2] - v[0].p[2]);
    let (w0, w1, w2) = (iw[0], iw[1] - iw[0], iw[2] - iw[0]);
    let early = !st.kills && !st.z_export && st.alpha.is_none();
    let mut n = 0;
    let (xa, xb) = (t.x0 & !1, t.x1);
    let mut y = ya & !1;
    while y < yb {
        // Bornes de la paire de lignes : l'intervalle où chaque arête est positive.
        let mut lo = xa as i64;
        let mut hi = xb as i64;
        for k in 0..3 {
            let e = t.c[k] + t.b[k] * y as i64;
            let best = e.max(e + t.b[k]);
            if t.a[k] == 0 {
                if best < 0 {
                    hi = lo;
                }
            } else if t.a[k] > 0 {
                if best < 0 {
                    lo = lo.max((-best).div_euclid(t.a[k]));
                }
            } else {
                // best + a x ≥ 0
                hi = hi.min(best.div_euclid(-t.a[k]) + 1);
            }
        }
        let mut x = (lo.max(xa as i64) & !1) as i32;
        let hi = hi.min(xb as i64) as i32;
        while x < hi {
            let mut e = [[0i64; 4]; 3];
            for k in 0..3 {
                let e0 = t.c[k] + t.a[k] * x as i64 + t.b[k] * y as i64;
                e[k] = [e0, e0 + t.a[k], e0 + t.b[k], e0 + t.a[k] + t.b[k]];
            }
            let mut cov = 0u32;
            for l in 0..4 {
                let (px, py) = (x + (l & 1) as i32, y + (l >> 1) as i32);
                if e[0][l] >= 0 && e[1][l] >= 0 && e[2][l] >= 0 && px >= t.x0 && px < t.x1 && py >= ya && py < yb {
                    cov |= 1 << l;
                }
            }
            if cov != 0 {
                let b1: [f32; 4] = std::array::from_fn(|l| e[1][l] as f32 * inv);
                let b2: [f32; 4] = std::array::from_fn(|l| e[2][l] as f32 * inv);
                let z: [f32; 4] = std::array::from_fn(|l| (z0 + b1[l] * z1 + b2[l] * z2 + t.offset).clamp(st.z_range.0, st.z_range.1));
                n += quad(st, t, ctx, x, y, cov, &par, b1, b2, z, (w0, w1, w2), early);
            }
            x += 2;
        }
        y += 2;
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn quad(st: &State, t: &Tri, ctx: &mut Ctx, x: i32, y: i32, mut cov: u32, par: &[[[f32; 4]; 3]; 32], b1: [f32; 4], b2: [f32; 4], z: [f32; 4], w: (f32, f32, f32), early: bool) -> u64 {
    let at = |l: usize, tg: &Target| {
        let (px, py) = ((x + (l & 1) as i32) as usize, (y + (l >> 1) as i32) as usize);
        (px < tg.w && py < tg.h).then(|| py * tg.w + px)
    };
    if early {
        cov = depth_test(st, t, x, y, cov, z);
        if cov == 0 {
            return 0;
        }
    }
    let mut color = [[[0f32; 4]; 4]; 2];
    let mut zo = z;
    if let Some(ps) = &st.ps {
        let pw: [f32; 4] = std::array::from_fn(|l| 1.0 / (w.0 + b1[l] * w.1 + b2[l] * w.2));
        for (k, i) in st.inputs.iter().enumerate().take(32) {
            let g = &mut ctx.gpr[k];
            if i.param.is_none() {
                for c in 0..4 {
                    g[c] = [i.default[c].to_bits(); 4];
                }
                continue;
            }
            let p = &par[k];
            if i.flat {
                for c in 0..4 {
                    g[c] = [p[0][c].to_bits(); 4];
                }
            } else if i.linear {
                for c in 0..4 {
                    g[c] = std::array::from_fn(|l| (p[0][c] + b1[l] * p[1][c] + b2[l] * p[2][c]).to_bits());
                }
            } else {
                for c in 0..4 {
                    g[c] = std::array::from_fn(|l| ((p[0][c] + b1[l] * p[1][c] + b2[l] * p[2][c]) * pw[l]).to_bits());
                }
            }
        }
        if let Some(r) = st.pos_gpr {
            let g = &mut ctx.gpr[(r & 127) as usize];
            g[0] = std::array::from_fn(|l| (x as f32 + (l & 1) as f32 + 0.5).to_bits());
            g[1] = std::array::from_fn(|l| (y as f32 + (l >> 1) as f32 + 0.5).to_bits());
            g[2] = z.map(f32::to_bits);
            g[3] = std::array::from_fn(|l| (w.0 + b1[l] * w.1 + b2[l] * w.2).to_bits());
        }
        if let Some((r, c)) = st.face {
            ctx.gpr[(r & 127) as usize][(c & 3) as usize] = [if t.front { 1f32 } else { -1f32 }.to_bits(); 4];
        }
        ctx.killed = [0; 4];
        ps.run(ctx);
        if st.kills {
            for l in 0..4 {
                if ctx.killed[l] != 0 {
                    cov &= !(1 << l);
                }
            }
        }
        let f = |v: &V, l: usize| f32::from_bits(v[l]);
        for (k, o) in color.iter_mut().enumerate() {
            for (l, c) in o.iter_mut().enumerate() {
                *c = [f(&ctx.color[k][0], l), f(&ctx.color[k][1], l), f(&ctx.color[k][2], l), f(&ctx.color[k][3], l)];
            }
        }
        if st.z_export {
            zo = std::array::from_fn(|l| f(&ctx.depth[0], l).clamp(0.0, 1.0));
        }
        if let Some((fu, r)) = st.alpha {
            for l in 0..4 {
                if !tex::compare(fu, color[0][l][3], r) {
                    cov &= !(1 << l);
                }
            }
        }
    }
    if !early {
        cov = depth_test(st, t, x, y, cov, zo);
    }
    if cov == 0 {
        return 0;
    }
    for (k, tg) in st.colors.iter().enumerate() {
        let Some(tg) = tg else { continue };
        let mask = st.masks[k];
        if mask == 0 {
            continue;
        }
        let o = st.out[k];
        // Recopie simple d'un quadruplet entier.
        if cov == 15 && mask == 15 && o < 2 && st.rop == 0xCC && !st.blends[k].on && tg.format == 26 && tg.num == tex::UNORM && st.swaps[k] == 0 {
            if let (Some(a), Some(b)) = (at(0, tg), at(3, tg)) {
                let d = tg.bytes();
                for (l, i) in [(0, a), (1, a + 1), (2, b - 1), (3, b)] {
                    let c = &color[o][l];
                    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                    d[4 * i..4 * i + 4].copy_from_slice(&(q(c[0]) | q(c[1]) << 8 | q(c[2]) << 16 | q(c[3]) << 24).to_le_bytes());
                }
                continue;
            }
        }
        for l in 0..4 {
            if cov >> l & 1 == 0 {
                continue;
            }
            let Some(i) = at(l, tg) else { continue };
            let mut c = if o < 2 { color[o][l] } else { std::array::from_fn(|j| f32::from_bits(ctx.color[o][j][l])) };
            let bytes = tg.bytes();
            let e = &mut bytes[i * tg.bpp..][..tg.bpp];
            let b = &st.blends[k];
            let simple = tg.format == 26 && tg.num == tex::UNORM && st.swaps[k] == 0;
            if simple && !b.on && mask == 15 && st.rop == 0xCC {
                for (d, s) in e.iter_mut().zip(c) {
                    *d = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
                continue;
            }
            if simple && st.rop == 0xCC {
                let old: [f32; 4] = std::array::from_fn(|j| e[j] as f32 * (1.0 / 255.0));
                if b.on {
                    c = blend(b, c.map(quant8), color[1][l], old, st.blend_const);
                }
                for j in 0..4 {
                    if mask >> j & 1 != 0 {
                        e[j] = (c[j].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
                continue;
            }
            let n = tex::comps(tg.format).0.len();
            let int = matches!(tg.num, tex::UINT | tex::SINT);
            let old = swap_in(st.swaps[k], n, tex::unpack(tg.format, tg.num, e));
            if st.rop != 0xCC && !int {
                let mut tmp = [0u8; 16];
                tex::pack(tg.format, tg.num, swap_out(st.swaps[k], n, c), &mut tmp[..tg.bpp]);
                for (d, s) in e.iter_mut().zip(tmp) {
                    *d = rop(st.rop, s, *d);
                }
                continue;
            }
            if b.on && !int {
                if tg.num == tex::UNORM && matches!(tg.format, 1 | 7 | 26) {
                    c = c.map(quant8);
                } else if matches!(tg.num, tex::UNORM | tex::SRGB) {
                    c = c.map(|v| v.clamp(0.0, 1.0));
                }
                c = blend(b, c, color[1][l], old, st.blend_const);
            }
            for j in 0..4 {
                if mask >> j & 1 == 0 {
                    c[j] = old[j];
                }
            }
            tex::pack(tg.format, tg.num, swap_out(st.swaps[k], n, c), e);
        }
    }
    cov.count_ones() as u64
}

/// Source d'un mélange vers une cible de 8 bits par composante : arrondie à cette précision avant le mélange,
/// comme le font les mélangeurs en virgule fixe (même résultat par le processeur graphique).
#[inline]
fn quant8(v: f32) -> f32 {
    ((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8) as f32 * (1.0 / 255.0)
}

/// Opération logique sur les octets (code ROP3 de source et destination).
fn rop(r: u32, s: u8, d: u8) -> u8 {
    let mut o = 0;
    for (bit, v) in [(0, !s & !d), (1, !s & d), (2, s & !d), (3, s & d)] {
        if r >> bit & 1 != 0 {
            o |= v;
        }
    }
    o
}

/// Profondeur à la précision du tampon (24 ou 16 bits, flottante sinon).
#[inline]
pub fn quant_z(format: u32, z: f32) -> f32 {
    match format {
        17 | 18 => (((z as f64 * 16_777_215.0 + 0.5) as u32) as f64 / 16_777_215.0) as f32,
        5 => (z * 65535.0 + 0.5).floor() / 65535.0,
        _ => z,
    }
}
fn depth_test(st: &State, t: &Tri, x: i32, y: i32, mut cov: u32, z: [f32; 4]) -> u32 {
    let Some(tg) = &st.depth else { return cov };
    if !st.z_test && st.stencil.is_none() {
        return cov;
    }
    let (zs, ss) = tg.zs();
    for l in 0..4 {
        if cov >> l & 1 == 0 {
            continue;
        }
        let (px, py) = ((x + (l & 1) as i32) as usize, (y + (l >> 1) as i32) as usize);
        if px >= tg.w || py >= tg.h {
            continue;
        }
        let i = py * tg.w + px;
        // Comparaison à la précision du tampon, comme la valeur rangée.
        let zq = quant_z(tg.format, z[l]);
        let zok = !st.z_test || tex::compare(st.z_func, zq, zs[i]);
        if let Some(sides) = &st.stencil {
            let s = &sides[!t.front as usize];
            let old = ss[i];
            let ok = tex::compare(s.func, (s.refv & s.mask) as f32, (old & s.mask) as f32);
            let op = if !ok { s.fail } else if zok { s.zpass } else { s.zfail };
            let n = stencil_op(op, old, s.refv);
            ss[i] = old & !s.write | n & s.write;
            if !ok {
                cov &= !(1 << l);
                continue;
            }
        }
        if !zok {
            cov &= !(1 << l);
            continue;
        }
        if st.z_test && st.z_write {
            zs[i] = zq;
        }
    }
    cov
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(tg: &Arc<Target>, add: bool) -> State {
        let b = Blend { on: add, src: 1, dst: 1, op: 0, asrc: 1, adst: 1, aop: 0 };
        State { ps: None, binds: Binds::default(), inputs: Vec::new(), pos_gpr: None, face: None, colors: vec![Some(tg.clone())], out: vec![0], masks: vec![15], blends: vec![b], swaps: vec![0], blend_const: [0.0; 4], rop: 0xCC, alpha: None, depth: None, z_test: false, z_write: false, z_func: 7, z_export: false, stencil: None, scissor: [0, 0, 64, 64], z_range: (0.0, 1.0), kills: false, sample_mask: false }
    }
    /// Éventail de triangles qui partagent leurs arêtes : chaque pixel est couvert une fois et une seule.
    #[test]
    fn bords_partages() {
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0
        };
        for _ in 0..200 {
            let tg = Arc::new(Target::new(64, 64, 26, tex::UNORM, false));
            let st = state(&tg, true);
            let c = (8.0 + rnd() * 48.0, 8.0 + rnd() * 48.0);
            let mut v = vec![Vertex::new([c.0, c.1, 0.0, 1.0])];
            let ring = [(0.0, 0.0), (rnd() * 64.0, 0.0), (64.0, 0.0), (64.0, rnd() * 64.0), (64.0, 64.0), (rnd() * 64.0, 64.0), (0.0, 64.0), (0.0, rnd() * 64.0)];
            v.extend(ring.iter().map(|p| Vertex::new([p.0, p.1, 0.0, 1.0])));
            let mut covered = vec![0u32; 64 * 64];
            for k in 0..8u32 {
                let Some(t) = setup(&st, &v, [0, 1 + k, 1 + (k + 1) % 8], (false, false, true), (0.0, 0.0, 0.0)) else { continue };
                for y in t.y0..t.y1 {
                    for x in t.x0..t.x1 {
                        if (0..3).all(|e| t.c[e] + t.a[e] * x as i64 + t.b[e] * y as i64 >= 0) {
                            covered[(y * 64 + x) as usize] += 1;
                        }
                    }
                }
            }
            assert!(covered.iter().all(|&n| n == 1), "{:?}", covered.iter().position(|&n| n != 1));
        }
    }
    /// Même image avec un ou plusieurs fils ; l'intervalle calculé par ligne ne perd aucun pixel.
    #[test]
    fn reproductible() {
        let mut seed = 99u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0
        };
        let mut images: Vec<(Vec<u8>, u64)> = Vec::new();
        let tri: Vec<[f32; 6]> = (0..300).map(|_| std::array::from_fn(|_| rnd() * 90.0 - 13.0)).collect();
        for threads in [1, 4] {
            let tg = Arc::new(Target::new(64, 64, 26, tex::UNORM, false));
            let z = Arc::new(Target::new(64, 64, 17, 0, true));
            z.zs().0.fill(1.0);
            let mut s = state(&tg, false);
            s.depth = Some(z.clone());
            (s.z_test, s.z_write, s.z_func) = (true, true, 1);
            let st = Arc::new(s);
            let mut n = 0;
            let mut brute = 0;
            let draws: Vec<Draw> = tri.iter().enumerate().map(|(i, t)| {
                let verts: Vec<Vertex> = (0..3).map(|k| Vertex::new([t[2 * k], t[2 * k + 1], (i * 7 % 300) as f32 / 300.0, 1.0])).collect();
                let tris: Vec<Tri> = setup(&st, &verts, [0, 1, 2], (false, false, true), (0.0, 0.0, 0.0)).into_iter().collect();
                for t in &tris {
                    for y in t.y0..t.y1 {
                        for x in t.x0..t.x1 {
                            brute += (0..3).all(|e| t.c[e] + t.a[e] * x as i64 + t.b[e] * y as i64 >= 0) as u64;
                        }
                    }
                }
                Draw { st: st.clone(), verts, params: Vec::new(), n: 0, tris, flat: None }
            }).collect();
            n += run(&draws, &Pool::new(threads - 1));
            assert!(n <= brute);
            images.push((z.pack_depth(), n));
            // Sans test de profondeur : tous les pixels comptés un par un.
            let mut s2 = state(&tg, false);
            s2.depth = None;
            let st2 = Arc::new(s2);
            let all: Vec<Draw> = draws.into_iter().map(|d| Draw { st: st2.clone(), ..d }).collect();
            assert_eq!(run(&all, &Pool::new(threads - 1)), brute);
        }
        assert!(images[0] == images[1]);
    }
    #[test]
    fn melanges() {
        let b = Blend { on: true, src: 4, dst: 5, op: 0, asrc: 1, adst: 5, aop: 0 };
        assert_eq!(blend(&b, [1.0, 0.5, 0.0, 0.25], [0.0; 4], [0.0, 0.5, 1.0, 1.0], [0.0; 4]), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!((rop(0xCC, 0x5A, 0x33), rop(0x66, 0x5A, 0x33), rop(0x88, 0x5A, 0x33), rop(0xEE, 0x5A, 0x33)), (0x5A, 0x69, 0x12, 0x7B));
        assert_eq!((stencil_op(3, 255, 1), stencil_op(6, 255, 1), stencil_op(5, 0x0F, 1)), (255, 0, 0xF0));
    }
}
