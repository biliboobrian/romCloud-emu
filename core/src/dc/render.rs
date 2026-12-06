//! Dessin du PowerVR2 : la scène (liste des tuiles et triangles, textures décodées), détachée de la mémoire
//! de la console, et le dessinateur logiciel à plusieurs fils, tuile par tuile comme la puce : profondeur et
//! étiquettes d'abord, couleur des seuls pixels visibles, transparents triés par pixel.
//!
//! `Scene` est l'interface entre la console et un dessinateur : un dessinateur par le processeur graphique
//! peut la lire à la place de celui-ci.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::tex::Tex;

pub const TILE: usize = 32;
/// Coordonnées des sommets bornées là : au-delà, les produits des arêtes ne tiendraient plus sur 64 bits.
pub const FAR: f32 = 16_777_216.0;

/// Paramètres d'un objet (ISP, TSP, texture), et ceux de l'autre volume s'il en a deux.
#[derive(Clone)]
pub struct Poly {
    pub isp: u32,
    pub tsp: [u32; 2],
    pub tcw: [u32; 2],
    pub tex: [Option<Arc<Tex>>; 2],
    /// Bit « shadow » : sensible aux volumes modificateurs.
    pub shadow: bool,
    pub two: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// Par volume : u, v, couleur de base, couleur ajoutée.
    pub uv: [[f32; 2]; 2],
    pub col: [u32; 2],
    pub off: [u32; 2],
}

#[derive(Clone)]
pub struct Tri {
    pub poly: u32,
    pub v: [u32; 3],
    /// Quatrième sommet (u32::MAX : triangle).
    pub fourth: u32,
    /// Rang dans l'ordre de la console (place en mémoire), croissant dans la liste de chaque tuile.
    pub key: u32,
    /// Arêtes : a·x + b·y + c >= 0 à l'intérieur (coordonnées en seizièmes de pixel).
    edges: [(i64, i64, i64); 4],
    n_edges: u8,
    /// Profondeur : w0 + dx·x + dy·y.
    pub w: [f32; 3],
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct List {
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Pass {
    pub keep_z: bool,
    pub keep_color: bool,
    pub presort: bool,
    /// Opaques, volumes opaques, transparents, volumes transparents, perforés.
    pub lists: [List; 5],
}

pub struct TileJob {
    pub x: u32,
    pub y: u32,
    pub passes: Vec<Pass>,
}

pub struct Scene {
    pub polys: Vec<Poly>,
    pub verts: Vec<Vertex>,
    pub tris: Vec<Tri>,
    /// Triangles des listes de toutes les tuiles.
    pub refs: Vec<u32>,
    pub tiles: Vec<TileJob>,
    pub background: u32,
    pub background_d: f32,
    pub width: usize,
    pub height: usize,
    pub half: f32,
    pub pt_ref: u32,
    pub shad_scale: u32,
    pub fog_table: [u32; 128],
    pub fog_density: f32,
    pub fog_col: [u32; 2],
    pub clamp_max: u32,
    pub clamp_min: u32,
    /// Autre couleur que le noir d'une tuile jamais dessinée : image d'avant.
    pub min_z: f32,
    /// Conversion en 16 bits à la sortie d'une tuile : réglages de FB_W_CTRL.
    pub pack: Option<u32>,
}

/// Composante arrondie avec le tramage : `s` bits perdus.
#[inline(always)]
fn quant(v: u32, d: u32, s: u32) -> u32 {
    ((v & 255) + (d << s >> 4)).min(255) >> s
}

/// Ligne de pixels convertie en 16 bits ; `x`, `y` : place à l'écran (tramage).
pub fn pack16(ctrl: u32, src: &[u32], out: &mut [u16], x: usize, y: usize) {
    const BAYER: [[u32; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    let b = if ctrl & 8 != 0 { BAYER[y & 3] } else { [0; 4] };
    let k = (ctrl >> 15 & 1) << 15;
    let thr = ctrl >> 16 & 255;
    macro_rules! go {
        ($f:expr) => {
            for (i, (c, o)) in src.iter().zip(out.iter_mut()).enumerate() {
                *o = $f(*c, b[(x + i) & 3]) as u16;
            }
        };
    }
    match ctrl & 7 {
        0 => go!(|c: u32, d: u32| k | quant(c >> 16, d, 3) << 10 | quant(c >> 8, d, 3) << 5 | quant(c, d, 3)),
        1 => go!(|c: u32, d: u32| quant(c >> 16, d, 3) << 11 | quant(c >> 8, d, 2) << 5 | quant(c, d, 3)),
        2 => go!(|c: u32, d: u32| (c >> 28) << 12 | quant(c >> 16, d, 4) << 8 | quant(c >> 8, d, 4) << 4 | quant(c, d, 4)),
        _ => go!(|c: u32, d: u32| ((c >> 24 >= thr) as u32) << 15 | quant(c >> 16, d, 3) << 10 | quant(c >> 8, d, 3) << 5 | quant(c, d, 3)),
    }
}

/// Triangle prêt à dessiner ; None s'il est écarté (dégénéré, tourné du mauvais côté).
pub fn setup(poly: u32, v: [u32; 3], verts: &[Vertex], fourth: Option<u32>, cull: u32, cull_val: f32, swap: bool) -> Option<Tri> {
    let p: [&Vertex; 3] = std::array::from_fn(|i| &verts[v[i] as usize]);
    if p.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return None;
    }
    let fix = |f: f32| (f.clamp(-FAR, FAR) as f64 * 16.0).round_ties_even() as i64;
    let q: [(i64, i64); 3] = std::array::from_fn(|i| (fix(p[i].x), fix(p[i].y)));
    // Aire en virgule flottante : signe pour l'élimination.
    let (ax, ay, bx, by) = ((p[1].x - p[0].x) as f64, (p[1].y - p[0].y) as f64, (p[2].x - p[0].x) as f64, (p[2].y - p[0].y) as f64);
    let det = ax * by - ay * bx;
    let sdet = if swap { -det } else { det };
    match cull {
        1 if det.abs() < cull_val as f64 => return None,
        2 if sdet <= 0.0 || det.abs() < cull_val as f64 => return None,
        3 if sdet >= 0.0 || det.abs() < cull_val as f64 => return None,
        _ => {}
    }
    if det == 0.0 {
        return None;
    }
    let area = (q[1].0 - q[0].0) * (q[2].1 - q[0].1) - (q[1].1 - q[0].1) * (q[2].0 - q[0].0);
    if area == 0 && fourth.is_none() {
        return None;
    }
    // Profondeur : plan par les trois sommets.
    let (z0, z1, z2) = (p[0].z as f64, p[1].z as f64, p[2].z as f64);
    let dx = ((z1 - z0) * by - (z2 - z0) * ay) / det;
    let dy = ((z2 - z0) * ax - (z1 - z0) * bx) / det;
    let w = [(z0 - dx * p[0].x as f64 - dy * p[0].y as f64) as f32, dx as f32, dy as f32];
    // Contour dans le sens positif.
    let mut pts: Vec<(i64, i64)> = q.to_vec();
    if let Some(f) = fourth {
        let f = &verts[f as usize];
        if !f.x.is_finite() || !f.y.is_finite() {
            return None;
        }
        pts.push((fix(f.x), fix(f.y)));
    }
    let n = pts.len();
    let total: i64 = (0..n).map(|i| pts[i].0 * pts[(i + 1) % n].1 - pts[(i + 1) % n].0 * pts[i].1).sum();
    if total == 0 {
        return None;
    }
    if total < 0 {
        pts.reverse();
    }
    let mut edges = [(0, 0, 0); 4];
    for i in 0..n {
        let ((x0, y0), (x1, y1)) = (pts[i], pts[(i + 1) % n]);
        let (a, b) = (y0 - y1, x1 - x0);
        let mut c = -(a * x0 + b * y0);
        // Règle du coin supérieur gauche : les bords du bas et de droite ne sont pas dessinés.
        if !(a > 0 || (a == 0 && b > 0)) {
            c -= 1;
        }
        edges[i] = (a, b, c);
    }
    let (mut x0, mut x1, mut y0, mut y1) = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);
    for &(x, y) in &pts {
        (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
    }
    Some(Tri { poly, v, fourth: fourth.unwrap_or(u32::MAX), key: 0, edges, n_edges: n as u8, w, x0: (x0 >> 4) as i32, x1: (x1 >> 4) as i32, y0: (y0 >> 4) as i32, y1: (y1 >> 4) as i32 })
}

impl Tri {
    /// Triangle qui ne couvre rien.
    pub fn empty(poly: u32) -> Tri {
        Tri { poly, v: [0; 3], fourth: u32::MAX, key: 0, edges: [(0, 0, 0); 4], n_edges: 0, w: [0.0; 3], x0: 2, x1: -1 << 20, y0: 2, y1: -1 << 20 }
    }
    /// Le rectangle de pixels (bornes comprises) peut-il être touché ? Faux : il est tout entier hors de lui.
    pub fn touches(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> bool {
        self.edges[..self.n_edges as usize].iter().all(|&(a, b, c)| {
            let x = (if a >= 0 { x1 + 1 } else { x0 }) as i64 * 16;
            let y = (if b >= 0 { y1 + 1 } else { y0 }) as i64 * 16;
            a * x + b * y + c >= 0
        })
    }
    /// Boîte englobante en pixels.
    pub fn bounds(&self) -> (i32, i32, i32, i32) {
        (self.x0, self.x1, self.y0, self.y1)
    }
}

/// Plans d'interpolation d'un triangle, pour un volume.
#[derive(Clone)]
struct Planes {
    tri: u32,
    vol: usize,
    u: [f32; 3],
    v: [f32; 3],
    col: [[f32; 4]; 3],
    off: [[f32; 4]; 3],
    flat: bool,
    flat_col: u32,
    flat_off: u32,
}

const NONE: u32 = u32::MAX;

/// Tampons d'un fil.
struct Work {
    depth: [f32; TILE * TILE],
    tag: [u32; TILE * TILE],
    stencil: [u8; TILE * TILE],
    color: [[u32; TILE * TILE]; 2],
    planes: Vec<Planes>,
    /// Plan courant de chaque triangle (2 volumes), valable si la marque est celle de la tuile.
    slot: Vec<(u32, u32)>,
    mark: u32,
    frags: Vec<(u32, u32, f32)>,
    head: [u32; TILE * TILE],
    vols: Vec<(u32, u32, f32, u32)>,
    vhead: [u32; TILE * TILE],
}

impl Work {
    fn new() -> Box<Work> {
        Box::new(Work { depth: [0.0; 1024], tag: [NONE; 1024], stencil: [0; 1024], color: [[0; 1024]; 2], planes: Vec::new(), slot: Vec::new(), mark: 0, frags: Vec::new(), head: [NONE; 1024], vols: Vec::new(), vhead: [NONE; 1024] })
    }
}

/// Image en sortie : chaque tuile n'écrit que ses pixels.
pub struct Out {
    px: UnsafeCell<Vec<u32>>,
    /// Image déjà convertie en 16 bits (formats 0 à 3 sans réduction).
    px16: UnsafeCell<Vec<u16>>,
    pub stride: usize,
}
// SAFETY : les fils écrivent des tuiles distinctes ; la lecture attend la fin de tous.
unsafe impl Sync for Out {}
unsafe impl Send for Out {}
impl Out {
    pub fn new(w: usize, h: usize, packed: bool) -> Out {
        let (a, b) = if packed { (0, w * h) } else { (w * h, 0) };
        Out { px: UnsafeCell::new(vec![0; a]), px16: UnsafeCell::new(vec![0; b]), stride: w }
    }
    /// À n'appeler qu'une fois le dessin fini.
    pub fn pixels(&self) -> &[u32] {
        unsafe { &*self.px.get() }
    }
    pub fn pixels16(&self) -> &[u16] {
        unsafe { &*self.px16.get() }
    }
}

/// Parcourt les pixels couverts par le triangle dans la tuile : (indice, x, y, profondeur).
#[inline(always)]
fn raster(t: &Tri, s: &Scene, tx: i32, ty: i32, mut f: impl FnMut(usize, f32)) {
    let (x0, x1) = ((t.x0 - 1).max(tx), (t.x1 + 1).min(tx + 31));
    let (y0, y1) = ((t.y0 - 1).max(ty), (t.y1 + 1).min(ty + 31));
    if x0 > x1 || y0 > y1 {
        return;
    }
    let h = (s.half * 16.0) as i64;
    let (px, py) = (x0 as i64 * 16 + h, y0 as i64 * 16 + h);
    let mut e = [0i64; 4];
    let mut a = [0i64; 4];
    let mut b = [0i64; 4];
    let (w, hh) = ((x1 - x0) as i64, (y1 - y0) as i64);
    for i in 0..t.n_edges as usize {
        let (ea, eb, ec) = t.edges[i];
        e[i] = ea * px + eb * py + ec;
        (a[i], b[i]) = (ea * 16, eb * 16);
        // Toute la zone est du mauvais côté de l'arête.
        if e[i] + (a[i] * w).max(0) + (b[i] * hh).max(0) < 0 {
            return;
        }
    }
    let fx = x0 as f32 + s.half;
    for y in y0..=y1 {
        // Étendue de la ligne : borne de chaque arête, par division.
        let (mut l, mut r) = (0i64, w);
        for i in 0..t.n_edges as usize {
            if a[i] > 0 {
                if e[i] < 0 {
                    l = l.max((-e[i] + a[i] - 1) / a[i]);
                }
            } else if a[i] < 0 {
                if e[i] < 0 {
                    r = -1;
                } else {
                    r = r.min(e[i] / -a[i]);
                }
            } else if e[i] < 0 {
                r = -1;
            }
            e[i] += b[i];
        }
        if l > r {
            continue;
        }
        let wy = t.w[0] + t.w[2] * (y as f32 + s.half);
        let row = (y - ty) as usize * TILE + (x0 - tx) as usize;
        for k in l..=r {
            let w = wy + t.w[1] * (fx + k as f32);
            f(row + k as usize, w);
        }
    }
}

#[inline(always)]
fn depth_ok(mode: u32, new: f32, old: f32) -> bool {
    match mode {
        0 => false,
        1 => new < old,
        2 => new == old,
        3 => new <= old,
        4 => new > old,
        5 => new != old,
        6 => new >= old,
        _ => true,
    }
}

#[inline(always)]
fn ch(c: u32, i: u32) -> i32 {
    (c >> (8 * i) & 255) as i32
}
#[inline(always)]
fn pack(a: i32, r: i32, g: i32, b: i32) -> u32 {
    let k = |v: i32| v.clamp(0, 255) as u32;
    k(a) << 24 | k(r) << 16 | k(g) << 8 | k(b)
}
/// Produit de deux octets, 255 étant l'unité.
#[inline(always)]
fn mul(a: i32, b: i32) -> i32 {
    let t = a * b + 128;
    (t + (t >> 8)) >> 8
}

fn wrap(i: i32, n: i32, clamp: bool, flip: bool) -> usize {
    (if clamp {
        i.clamp(0, n - 1)
    } else if flip {
        let k = i & (2 * n - 1);
        if k >= n {
            2 * n - 1 - k
        } else {
            k
        }
    } else {
        i & (n - 1)
    }) as usize
}

/// Texel filtré aux coordonnées (u, v), en fractions de la texture.
#[inline(always)]
fn sample(t: &Tex, tsp: u32, u: f32, v: f32, level: usize) -> u32 {
    let l = &t.levels[level];
    let (w, h) = ((t.w >> level).max(1) as i32, (t.h >> level).max(1) as i32);
    let (cu, cv) = (tsp >> 16 & 1 != 0, tsp >> 15 & 1 != 0);
    let (fu, fv) = (tsp >> 18 & 1 != 0, tsp >> 17 & 1 != 0);
    let lim = |x: f32| x.clamp(-1.0e6, 1.0e6);
    if tsp >> 13 & 3 == 0 {
        let x = floor(lim(u * w as f32));
        let y = floor(lim(v * h as f32));
        return l[wrap(y, h, cv, fv) * w as usize + wrap(x, w, cu, fu)];
    }
    let (x, y) = (floor(lim(u * w as f32 - 0.5) * 256.0), floor(lim(v * h as f32 - 0.5) * 256.0));
    let (xf, yf) = ((x & 255) as u32, (y & 255) as u32);
    let (x, y) = (x >> 8, y >> 8);
    let (x0, x1, y0, y1) = if tsp & 0x7_8000 == 0 {
        let (mx, my) = (w as usize - 1, h as usize - 1);
        (x as usize & mx, (x + 1) as usize & mx, (y as usize & my) * w as usize, ((y + 1) as usize & my) * w as usize)
    } else {
        (wrap(x, w, cu, fu), wrap(x + 1, w, cu, fu), wrap(y, h, cv, fv) * w as usize, wrap(y + 1, h, cv, fv) * w as usize)
    };
    // Deux composantes à la fois.
    let mix = |p: u32, q: u32, f: u32| -> (u32, u32) {
        let (a, b) = (p & 0x00FF_00FF, p >> 8 & 0x00FF_00FF);
        let (c, d) = (q & 0x00FF_00FF, q >> 8 & 0x00FF_00FF);
        (((a * (256 - f) + c * f) >> 8) & 0x00FF_00FF, ((b * (256 - f) + d * f) >> 8) & 0x00FF_00FF)
    };
    let (a0, b0) = mix(l[y0 + x0], l[y0 + x1], xf);
    let (a1, b1) = mix(l[y1 + x0], l[y1 + x1], xf);
    let a = ((a0 * (256 - yf) + a1 * yf) >> 8) & 0x00FF_00FF;
    let b = ((b0 * (256 - yf) + b1 * yf) >> 8) & 0x00FF_00FF;
    a | b << 8
}
#[inline(always)]
fn floor(v: f32) -> i32 {
    let i = v as i32;
    i - ((i as f32) > v) as i32
}

struct Ctx<'a> {
    s: &'a Scene,
    w: &'a mut Work,
    tx: i32,
    ty: i32,
}

impl Ctx<'_> {
    /// Plans du triangle pour le volume, calculés une fois par tuile.
    fn planes(&mut self, tri: u32, vol: usize) -> usize {
        let k = tri as usize * 2 + vol;
        if self.w.slot[k].0 == self.w.mark {
            return self.w.slot[k].1 as usize;
        }
        let t = &self.s.tris[tri as usize];
        let poly = &self.s.polys[t.poly as usize];
        let p: [&Vertex; 3] = std::array::from_fn(|i| &self.s.verts[t.v[i] as usize]);
        let (ax, ay, bx, by) = ((p[1].x - p[0].x) as f64, (p[1].y - p[0].y) as f64, (p[2].x - p[0].x) as f64, (p[2].y - p[0].y) as f64);
        let inv = 1.0 / (ax * by - ay * bx);
        // Origine au coin de la tuile : meilleure précision.
        let (ox, oy) = (p[0].x as f64 - self.tx as f64 - self.s.half as f64, p[0].y as f64 - self.ty as f64 - self.s.half as f64);
        let plane = |f: &dyn Fn(&Vertex) -> f32| -> [f32; 3] {
            let a: [f64; 3] = std::array::from_fn(|i| f(p[i]) as f64 * p[i].z as f64);
            let dx = ((a[1] - a[0]) * by - (a[2] - a[0]) * ay) * inv;
            let dy = ((a[2] - a[0]) * ax - (a[1] - a[0]) * bx) * inv;
            [(a[0] - dx * ox - dy * oy) as f32, dx as f32, dy as f32]
        };
        let tex = poly.tex[vol].is_some();
        let flat = poly.isp >> 23 & 1 == 0;
        let z = [0.0; 3];
        let mut q = Planes { tri, vol, u: z, v: z, col: [[0.0; 4]; 3], off: [[0.0; 4]; 3], flat, flat_col: p[2].col[vol], flat_off: p[2].off[vol] };
        if tex {
            q.u = plane(&|v| v.uv[vol][0]);
            q.v = plane(&|v| v.uv[vol][1]);
        }
        if !flat {
            for i in 0..4 {
                let p = plane(&|v| (v.col[vol] >> (8 * i) & 255) as f32);
                (0..3).for_each(|k| q.col[k][i] = p[k]);
                if poly.isp >> 24 & 1 != 0 {
                    let p = plane(&|v| (v.off[vol] >> (8 * i) & 255) as f32);
                    (0..3).for_each(|k| q.off[k][i] = p[k]);
                }
            }
        }
        let n = self.w.planes.len();
        self.w.planes.push(q);
        self.w.slot[k] = (self.w.mark, n as u32);
        n
    }

    /// Couleur d'un pixel du triangle (0xAARRGGBB) ; `inside` : dans un volume modificateur.
    fn shade(&mut self, tri: u32, i: usize, w: f32, inside: bool) -> u32 {
        let poly_i = self.s.tris[tri as usize].poly as usize;
        let s = self.s;
        let poly = &s.polys[poly_i];
        let vol = (inside && poly.two) as usize;
        let k = self.planes(tri, vol);
        let q = &self.w.planes[k];
        debug_assert!(q.tri == tri && q.vol == vol);
        let tsp = poly.tsp[vol];
        let (x, y) = ((i % TILE) as f32, (i / TILE) as f32);
        let inv = 1.0 / w;
        let at = |p: &[f32; 3]| (p[0] + p[1] * x + p[2] * y) * inv;
        let (mut base, mut off) = if q.flat {
            (q.flat_col, q.flat_off)
        } else {
            let c = |p: &[[f32; 4]; 3]| {
                let v: [f32; 4] = std::array::from_fn(|i| ((p[0][i] + p[1][i] * x + p[2][i] * y) * inv + 0.5).max(0.0).min(255.0));
                let v: [u8; 4] = std::array::from_fn(|i| v[i] as u8);
                u32::from_le_bytes(v)
            };
            (c(&q.col), if poly.isp >> 24 & 1 != 0 { c(&q.off) } else { 0 })
        };
        if poly.isp >> 24 & 1 == 0 {
            off = 0;
        }
        if tsp >> 20 & 1 == 0 {
            base |= 0xFF00_0000;
        }
        if inside && !poly.two && s.shad_scale & 0x100 != 0 {
            // Ombre : couleurs assombries.
            let k = (s.shad_scale & 255) as i32;
            let f = |c: u32| c & 0xFF00_0000 | (ch(c, 2) * k / 256) as u32 * 0x1_0000 | (ch(c, 1) * k / 256) as u32 * 256 | (ch(c, 0) * k / 256) as u32;
            base = f(base);
            off = f(off);
        }
        let mut col = base;
        if let Some(t) = &poly.tex[vol] {
            let (u, v) = (at(&q.u), at(&q.v));
            let level = if t.levels.len() > 1 {
                // Pas de la texture par pixel, pondéré par le réglage D (2.2).
                let tw = &s.tris[tri as usize].w;
                let g = |p: &[f32; 3], a: f32, k: usize| ((p[k] - a * tw[k]) * inv).abs();
                let step = g(&q.u, u, 1).max(g(&q.u, u, 2)).max(g(&q.v, v, 1).max(g(&q.v, v, 2))) * t.w as f32;
                let d = (tsp >> 8 & 15) as f32 * 0.25;
                let r = step * d;
                let e = (r.to_bits() >> 23) as i32 - 127;
                e.clamp(0, t.levels.len() as i32 - 1) as usize
            } else {
                0
            };
            let mut tx = sample(t, tsp, u, v, level);
            if t.bump {
                tx = bump(tx, off);
                off = 0;
            }
            if tsp >> 19 & 1 != 0 {
                tx |= 0xFF00_0000;
            }
            let (ta, ba) = (ch(tx, 3), ch(base, 3));
            let add = |i: u32| ch(off, i);
            col = match tsp >> 6 & 3 {
                0 => pack(ta, ch(tx, 2) + add(2), ch(tx, 1) + add(1), ch(tx, 0) + add(0)),
                1 => pack(ta, mul(ch(tx, 2), ch(base, 2)) + add(2), mul(ch(tx, 1), ch(base, 1)) + add(1), mul(ch(tx, 0), ch(base, 0)) + add(0)),
                2 => {
                    let m = |i: u32| mul(ch(tx, i), ta) + mul(ch(base, i), 255 - ta) + add(i);
                    pack(ba, m(2), m(1), m(0))
                }
                _ => pack(mul(ta, ba), mul(ch(tx, 2), ch(base, 2)) + add(2), mul(ch(tx, 1), ch(base, 1)) + add(1), mul(ch(tx, 0), ch(base, 0)) + add(0)),
            };
        }
        if tsp >> 21 & 1 != 0 {
            let m = |i: u32| ch(col, i).clamp(ch(s.clamp_min, i), ch(s.clamp_max, i).max(ch(s.clamp_min, i)));
            col = pack(m(3), m(2), m(1), m(0));
        }
        match tsp >> 22 & 3 {
            0 => self.fog(col, s.fog_col[0], fog_level(s, w), false),
            1 => {
                if poly.isp >> 24 & 1 != 0 {
                    self.fog(col, s.fog_col[1], ch(off, 3), false)
                } else {
                    col
                }
            }
            3 => self.fog(col, s.fog_col[0], fog_level(s, w), true),
            _ => col,
        }
    }
    fn fog(&self, c: u32, f: u32, k: i32, replace: bool) -> u32 {
        if replace {
            return pack(k, ch(f, 2), ch(f, 1), ch(f, 0));
        }
        let m = |i: u32| mul(ch(c, i), 255 - k) + mul(ch(f, i), k);
        pack(ch(c, 3), m(2), m(1), m(0))
    }

    /// Mélange et écriture dans le tampon choisi par l'objet.
    fn blend(&mut self, i: usize, tsp: u32, src: u32) {
        let dsel = (tsp >> 24 & 1) as usize;
        let src = if tsp >> 25 & 1 != 0 { self.w.color[1][i] } else { src };
        let dst = self.w.color[dsel][i];
        let (sf, df) = (tsp >> 29, tsp >> 26 & 7);
        if sf == 1 && df == 0 {
            self.w.color[dsel][i] = src;
            return;
        }
        let (sa, da) = (ch(src, 3), ch(dst, 3));
        let factor = |f: u32, other: u32, i: u32| match f {
            0 => 0,
            1 => 255,
            2 => ch(other, i),
            3 => 255 - ch(other, i),
            4 => sa,
            5 => 255 - sa,
            6 => da,
            _ => 255 - da,
        };
        let m = |i: u32| mul(ch(src, i), factor(sf, dst, i)) + mul(ch(dst, i), factor(df, src, i));
        self.w.color[dsel][i] = pack(m(3), m(2), m(1), m(0));
    }

    fn refs(&self, l: List) -> &[u32] {
        &self.s.refs[l.start as usize..l.end as usize]
    }

    /// Profondeur et étiquettes d'une liste opaque.
    fn opaque(&mut self, l: List) {
        let s = self.s;
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let isp = s.polys[t.poly as usize].isp;
            let w = &mut *self.w;
            let zw = isp >> 26 & 1 == 0;
            macro_rules! go {
                ($m:expr) => {
                    raster(t, s, self.tx, self.ty, |i, z| {
                        if depth_ok($m, z, w.depth[i]) {
                            if zw {
                                w.depth[i] = z;
                            }
                            w.tag[i] = k;
                        }
                    })
                };
            }
            match isp >> 29 {
                0 => {}
                4 => go!(4),
                6 => go!(6),
                7 => go!(7),
                m => go!(m),
            }
        }
    }

    /// Volumes modificateurs : `stencil` bit 1 = pixel dans un volume.
    fn volumes(&mut self, l: List) {
        let s = self.s;
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let w = &mut *self.w;
            raster(t, s, self.tx, self.ty, |i, z| {
                if z > w.depth[i] {
                    w.stencil[i] ^= 1;
                }
            });
            match s.polys[t.poly as usize].isp >> 29 {
                1 => w.stencil.iter_mut().for_each(|v| *v = (*v << 1 | *v) & 2),
                2 => w.stencil.iter_mut().for_each(|v| *v &= *v << 1 & 2),
                _ => {}
            }
        }
    }

    /// Couleur des pixels étiquetés.
    fn resolve(&mut self) {
        for i in 0..1024 {
            let k = self.w.tag[i];
            if k == NONE {
                continue;
            }
            let poly = &self.s.polys[self.s.tris[k as usize].poly as usize];
            let inside = poly.shadow && self.w.stencil[i] & 2 != 0;
            let z = self.w.depth[i];
            let tsp = poly.tsp[(inside && poly.two) as usize];
            // Profondeur du plan quand le tampon ne l'a pas reçue (fond, objets qui ne l'écrivent pas).
            let w = if k == self.s.background || poly.isp >> 26 & 1 != 0 {
                let t = &self.s.tris[k as usize];
                t.w[0] + t.w[1] * (self.tx as f32 + (i % TILE) as f32 + self.s.half) + t.w[2] * (self.ty as f32 + (i / TILE) as f32 + self.s.half)
            } else {
                z
            };
            let c = self.shade(k, i, w, inside);
            self.blend(i, tsp, c);
        }
    }

    /// Liste perforée : seuls les texels assez opaques comptent.
    fn punch(&mut self, l: List) {
        let s = self.s;
        let mut hits: Vec<(u32, f32)> = Vec::new();
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let poly = &s.polys[t.poly as usize];
            hits.clear();
            let w = &*self.w;
            raster(t, s, self.tx, self.ty, |i, z| {
                if z >= w.depth[i] {
                    hits.push((i as u32, z));
                }
            });
            let zw = poly.isp >> 26 & 1 == 0;
            for &(i, z) in &hits {
                let i = i as usize;
                let c = self.shade(k, i, z, false);
                if c >> 24 >= s.pt_ref {
                    if zw {
                        self.w.depth[i] = z;
                    }
                    self.w.tag[i] = k;
                }
            }
        }
    }

    /// Transparents déjà triés par le jeu : dessinés dans l'ordre.
    fn presorted(&mut self, l: List, vols: List) {
        let s = self.s;
        self.gather_volumes(vols);
        let mut hits: Vec<(u32, f32)> = Vec::new();
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let poly = &s.polys[t.poly as usize];
            let mode = poly.isp >> 29;
            hits.clear();
            let w = &*self.w;
            raster(t, s, self.tx, self.ty, |i, z| {
                if depth_ok(mode, z, w.depth[i]) {
                    hits.push((i as u32, z));
                }
            });
            let zw = poly.isp >> 26 & 1 == 0;
            for &(i, z) in &hits {
                let i = i as usize;
                let inside = poly.shadow && self.inside(i, z);
                let c = self.shade(k, i, z, inside);
                self.blend(i, poly.tsp[(inside && poly.two) as usize], c);
                if zw {
                    self.w.depth[i] = z;
                }
            }
        }
    }
    fn gather_volumes(&mut self, l: List) {
        self.w.vols.clear();
        self.w.vhead.fill(NONE);
        let s = self.s;
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let w = &mut *self.w;
            raster(t, s, self.tx, self.ty, |i, z| {
                w.vols.push((w.vhead[i], k, z, s.polys[t.poly as usize].isp >> 29));
                w.vhead[i] = w.vols.len() as u32 - 1;
            });
        }
    }
    /// Le point est-il dans un volume de la liste des transparents ?
    fn inside(&self, i: usize, z: f32) -> bool {
        let mut n = self.w.vhead[i];
        let mut v = 0;
        while n != NONE {
            let (next, _, vz, _) = self.w.vols[n as usize];
            v ^= (vz > z) as u32;
            n = next;
        }
        v != 0
    }

    /// Transparents : tous les fragments visibles d'un pixel, du plus loin au plus proche.
    fn sorted(&mut self, l: List, vols: List) {
        let s = self.s;
        self.gather_volumes(vols);
        self.w.frags.clear();
        self.w.head.fill(NONE);
        for r in l.start..l.end {
            let k = s.refs[r as usize];
            let t = &s.tris[k as usize];
            let w = &mut *self.w;
            raster(t, s, self.tx, self.ty, |i, z| {
                if z >= w.depth[i] {
                    w.frags.push((w.head[i], k, z));
                    w.head[i] = w.frags.len() as u32 - 1;
                }
            });
        }
        if self.w.frags.is_empty() {
            return;
        }
        let mut list: Vec<(u32, f32)> = Vec::new();
        for i in 0..1024 {
            let mut n = self.w.head[i];
            if n == NONE {
                continue;
            }
            list.clear();
            while n != NONE {
                let (next, k, z) = self.w.frags[n as usize];
                list.push((k, z));
                n = next;
            }
            // La chaîne est à l'envers de l'ordre de la liste ; tri stable.
            list.reverse();
            for a in 1..list.len() {
                let mut b = a;
                while b > 0 && list[b - 1].1 > list[b].1 {
                    list.swap(b - 1, b);
                    b -= 1;
                }
            }
            for a in 0..list.len() {
                let (k, z) = list[a];
                let poly = &s.polys[s.tris[k as usize].poly as usize];
                let inside = poly.shadow && self.inside(i, z);
                let c = self.shade(k, i, z, inside);
                self.blend(i, poly.tsp[(inside && poly.two) as usize], c);
            }
        }
    }
}

fn bump(t: u32, off: u32) -> u32 {
    let (k1, k2, k3, q) = (ch(off, 3), ch(off, 2), ch(off, 1), ch(off, 0));
    let (s, r) = ((t >> 8 & 255) as usize, (t & 255) as i32);
    // S : 0-255 pour un quart de tour ; R et Q : un tour.
    let table = crate::sh4::cpu::sincos_table();
    let sin = |a: usize| table[(a & 0xFFFF) * 2];
    let cos = |a: usize| table[(a & 0xFFFF) * 2 + 1];
    let (ss, cs) = (sin(s * 64), cos(s * 64));
    let cr = cos(((r - q) & 255) as usize * 256);
    let i = k1 as f32 + k2 as f32 * ss + k3 as f32 * cs * cr;
    (i.clamp(0.0, 255.0) as u32) << 24 | 0x00FF_FFFF
}

/// Coefficient de brouillard (0-255) pour la profondeur `w`.
fn fog_level(s: &Scene, w: f32) -> i32 {
    let v = (w * s.fog_density).clamp(1.0, 255.9999);
    let b = v.to_bits();
    let e = (b >> 23) as i32 - 127;
    let m = b >> 19 & 15;
    let f = (b >> 11 & 255) as i32;
    let t = s.fog_table[(e as usize * 16 + m as usize).min(127)];
    ((t >> 8 & 255) as i32 * (255 - f) + (t & 255) as i32 * f) / 255
}

fn tile(s: &Scene, w: &mut Work, job: &TileJob, out: &Out) {
    if w.slot.len() < s.tris.len() * 2 {
        w.slot.resize(s.tris.len() * 2, (0, 0));
    }
    let (tx, ty) = (job.x as i32 * 32, job.y as i32 * 32);
    w.mark = w.mark.wrapping_add(1).max(1);
    w.planes.clear();
    let mut first = true;
    w.color[0].fill(0);
    w.color[1].fill(0);
    for p in &job.passes {
        if !p.keep_z || first {
            w.depth.fill(s.background_d);
        }
        let mut c = Ctx { s, w, tx, ty };
        // Le fond remplit les pixels au premier passage.
        c.w.tag.fill(if !p.keep_z || first { s.background } else { NONE });
        first = false;
        c.w.stencil.fill(0);
        c.opaque(p.lists[0]);
        if p.lists[1].start != p.lists[1].end {
            c.volumes(p.lists[1]);
        }
        c.resolve();
        if p.lists[4].start != p.lists[4].end {
            c.w.tag.fill(NONE);
            c.punch(p.lists[4]);
            if p.lists[1].start != p.lists[1].end {
                c.w.stencil.fill(0);
                c.volumes(p.lists[1]);
            }
            c.resolve();
        }
        if !c.refs(p.lists[2]).is_empty() {
            if p.presort {
                c.presorted(p.lists[2], p.lists[3]);
            } else {
                c.sorted(p.lists[2], p.lists[3]);
            }
        }
    }
    let (wmax, hmax) = (s.width, s.height);
    // SAFETY : cette tuile n'est traitée que par ce fil, et ses pixels n'appartiennent qu'à elle.
    let base = unsafe { (*out.px.get()).as_mut_ptr() };
    let base16 = unsafe { (*out.px16.get()).as_mut_ptr() };
    for y in 0..TILE {
        let gy = ty as usize + y;
        if gy >= hmax || tx as usize >= wmax {
            break;
        }
        let n = TILE.min(wmax - tx as usize);
        if let Some(ctrl) = s.pack {
            let o = unsafe { std::slice::from_raw_parts_mut(base16.add(gy * out.stride + tx as usize), n) };
            pack16(ctrl, &w.color[0][y * TILE..y * TILE + n], o, tx as usize, gy);
            continue;
        }
        unsafe { std::ptr::copy_nonoverlapping(w.color[0].as_ptr().add(y * TILE), base.add(gy * out.stride + tx as usize), n) };
    }
}

struct Job {
    scene: Arc<Scene>,
    out: Arc<Out>,
    next: AtomicUsize,
    done: AtomicUsize,
}

struct Shared {
    job: Mutex<(u64, Option<Arc<Job>>, bool)>,
    wake: Condvar,
    finished: Condvar,
}

/// Fils du dessinateur logiciel.
pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    current: Option<Arc<Job>>,
}

fn work(job: &Job, w: &mut Work) -> bool {
    let n = job.scene.tiles.len();
    let mut did = false;
    loop {
        let i = job.next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            return did;
        }
        tile(&job.scene, w, &job.scene.tiles[i], &job.out);
        if job.done.fetch_add(1, Ordering::AcqRel) + 1 == n {
            did = true;
        }
    }
}

impl Pool {
    pub fn new() -> Pool {
        let n = std::env::var("DC_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).clamp(1, 7));
        let shared = Arc::new(Shared { job: Mutex::new((0, None, false)), wake: Condvar::new(), finished: Condvar::new() });
        let threads = (0..n)
            .map(|_| {
                let s = shared.clone();
                std::thread::spawn(move || {
                    crate::pool::worker_thread();
                    let mut w = Work::new();
                    let mut seen = 0;
                    loop {
                        let job = {
                            let mut g = s.job.lock().unwrap();
                            loop {
                                if g.2 {
                                    return;
                                }
                                if g.0 != seen {
                                    seen = g.0;
                                    if let Some(j) = &g.1 {
                                        break j.clone();
                                    }
                                }
                                g = s.wake.wait(g).unwrap();
                            }
                        };
                        if work(&job, &mut w) {
                            let _g = s.job.lock().unwrap();
                            s.finished.notify_all();
                        }
                    }
                })
            })
            .collect();
        Pool { shared, threads, current: None }
    }

    /// Lance le dessin ; le précédent doit être fini.
    pub fn start(&mut self, scene: Arc<Scene>, out: Arc<Out>) {
        self.wait();
        let job = Arc::new(Job { scene, out, next: AtomicUsize::new(0), done: AtomicUsize::new(0) });
        let mut g = self.shared.job.lock().unwrap();
        g.0 += 1;
        g.1 = Some(job.clone());
        self.current = Some(job);
        self.shared.wake.notify_all();
    }
    pub fn wait(&mut self) {
        let Some(job) = self.current.take() else { return };
        // Le fil appelant aide.
        let mut w = None;
        if job.next.load(Ordering::Relaxed) < job.scene.tiles.len() {
            let w = w.get_or_insert_with(Work::new);
            work(&job, w);
        }
        let mut g = self.shared.job.lock().unwrap();
        while job.done.load(Ordering::Acquire) < job.scene.tiles.len() {
            g = self.shared.finished.wait(g).unwrap();
        }
        g.1 = None;
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.job.lock().unwrap().2 = true;
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
