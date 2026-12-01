//! D'une scène (listes par tuile) à des dessins pour le processeur graphique : ordre commun à toutes les
//! tuiles, sommets, regroupement par état, choix du chemin de chaque passage.
//!
//! Chemins d'un passage :
//! - court : opaques et perforés par le rasteriseur et son tampon de profondeur, transparents (et perforés
//!   mélangés) en listes par pixel dans la même passe ;
//! - court à volumes : profondeur d'abord, volumes dans le stencil, couleur ensuite à profondeur égale ;
//! - long : tout en listes par pixel, rejouées par `resolve.wgsl` comme par le dessinateur logiciel (opaques
//!   mélangés ou vers la seconde image, modes de profondeur rares avec des volumes, pas de stencil).
use std::collections::HashMap;
use std::sync::Arc;

use super::super::render::{List, Poly, Scene, Vertex, FAR};
use super::super::tex::Tex;

/// Mots d'un sommet.
pub const VW: usize = 18;

pub const F_TEX0: u32 = 1;
pub const F_TEX1: u32 = 2;
pub const F_OFF: u32 = 4;
pub const F_BUMP0: u32 = 8;
pub const F_BUMP1: u32 = 16;
pub const F_TWO: u32 = 32;
pub const F_PAIR: u32 = 64;
pub const F_PT: u32 = 128;
pub const F_ZERO: u32 = 256;
pub const F_SHADOW: u32 = 512;
pub const F_SKIP: u32 = 1024;

/// Programmes du rasteriseur.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pipe {
    /// Opaques : mode de profondeur, écriture de la profondeur.
    Opaque(u8, bool),
    Background,
    Punch(bool),
    /// Listes par pixel : profondeur déjà dessinée respectée ou non ; fond.
    List(bool),
    ListBackground,
    /// Triangles et fins de volumes en listes : tous, ou devant la profondeur déjà dessinée.
    MarkAll,
    Mark,
    /// Profondeur seule : mode (4 ou 6 ; 7 pour le fond).
    Depth(u8),
    PunchDepth,
    /// Volumes dans le stencil : parité, fin (inclusion, exclusion), remise à zéro.
    VolXor,
    VolClose(u8),
    VolClear,
    /// Couleur à profondeur égale : « plus grand » ou « plus grand ou égal », et 0 insensible aux volumes,
    /// 1 dehors, 2 dedans.
    Equal(u8, u8),
    EqualBackground(u8),
    EqualPunch(u8),
    /// Passage suivant : couleur et profondeur reprises.
    Back,
}

impl Pipe {
    pub fn all(stencil: bool) -> Vec<Pipe> {
        let mut v = Vec::new();
        for m in 1..=7 {
            v.extend([Pipe::Opaque(m, true), Pipe::Opaque(m, false)]);
        }
        v.extend([Pipe::Background, Pipe::Punch(true), Pipe::Punch(false), Pipe::List(true), Pipe::List(false), Pipe::ListBackground, Pipe::MarkAll, Pipe::Mark, Pipe::Back]);
        if stencil {
            v.extend([Pipe::Depth(4), Pipe::Depth(6), Pipe::Depth(7), Pipe::PunchDepth, Pipe::VolXor, Pipe::VolClose(1), Pipe::VolClose(2), Pipe::VolClear]);
            for k in 0..3 {
                v.extend([Pipe::Equal(4, k), Pipe::Equal(6, k), Pipe::EqualBackground(k), Pipe::EqualPunch(k)]);
            }
        }
        v
    }
    /// Lit-il les textures ?
    pub fn textured(self) -> bool {
        !matches!(self, Pipe::MarkAll | Pipe::Mark | Pipe::Depth(_) | Pipe::VolXor | Pipe::VolClose(_) | Pipe::VolClear | Pipe::Back)
    }
    /// Fait-il partie des listes par pixel (dessiné à chaque bande) ?
    pub fn list(self) -> bool {
        matches!(self, Pipe::List(_) | Pipe::ListBackground | Pipe::MarkAll | Pipe::Mark)
    }
    /// Valeur de référence du stencil.
    pub fn stencil_ref(self) -> u32 {
        match self {
            Pipe::VolClose(1) => 2,
            Pipe::VolClose(_) => 3,
            Pipe::Equal(4, 0) => 0,
            Pipe::Equal(4, k) => (k as u32 - 1) * 2,
            Pipe::Equal(_, k) | Pipe::EqualBackground(k) | Pipe::EqualPunch(k) => 0x80 | (k == 2) as u32 * 2,
            _ => 0,
        }
    }
}

const NONE: u32 = u32::MAX;

/// Rectangle de tuiles : x0, y0, x1, y1 (bornes comprises).
pub type Tiles = [u8; 4];

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Bind {
    pub tex: [u32; 2],
    pub samp: [u8; 2],
}
pub const NO_BIND: Bind = Bind { tex: [NONE; 2], samp: [0; 2] };

#[derive(Clone, Debug)]
pub struct Draw {
    pub pipe: Pipe,
    pub bind: Bind,
    pub first: u32,
    pub count: u32,
    /// Tuiles où dessiner ; None : toute l'image.
    pub clip: Option<Tiles>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    /// En pixels de la console.
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    /// Table des débuts de tuiles dans le tampon des listes.
    pub bases: usize,
}

#[derive(Default)]
pub struct PassOut {
    pub draws: Vec<Draw>,
    pub bands: Vec<Band>,
    /// Par bande : premier élément de chaque tuile (64 par ligne).
    pub bases: Vec<u32>,
    /// Opaques ou perforés en listes.
    pub before: bool,
    pub lists: bool,
    /// Passage entier en listes (chemin long).
    pub slow: bool,
    pub vols: bool,
    /// Éléments de listes au plus, dans la bande la plus chargée.
    pub nodes: u64,
    /// Tuiles : bit 0 « transparents déjà triés ».
    pub tiles: Vec<u32>,
}

pub struct Prep {
    pub verts: Vec<u32>,
    /// Deux mots par primitive (dehors, dedans) : mélange, mode de profondeur, phase.
    pub info: Vec<u32>,
    pub texs: Vec<Arc<Tex>>,
    pub passes: Vec<PassOut>,
    pub zscale: f32,
    pub bg: [[f32; 4]; 17],
    /// Tuiles où vont des transparents sensibles aux volumes (bits, 64 par ligne).
    pub mask: [u32; 128],
    tex_ids: HashMap<usize, u32>,
    mark: Vec<(u32, u32)>,
    stamp: u32,
    /// Éléments de listes au plus, par tuile.
    cost: Vec<u64>,
    items: Vec<Item>,
    costs: Vec<(u16, u64)>,
    any_presort: bool,
}

/// Primitive des listes.
struct Item {
    first: u32,
    count: u32,
    /// Pixels de l'image où elle va (bornes exclues à la fin).
    rect: [u32; 4],
    /// Éléments par pixel.
    n: u32,
    /// Éléments au plus, par tuile (part de `costs`), et leur somme.
    costs: (usize, usize),
    sum: u64,
    /// Rectangle à elle dans le tampon ; le même que la précédente.
    direct: bool,
    share: bool,
    tri: u32,
}
impl Item {
    fn size(&self) -> u64 {
        (self.rect[2] - self.rect[0]) as u64 * (self.rect[3] - self.rect[1]) as u64 * self.n as u64
    }
}

impl Default for Prep {
    fn default() -> Prep {
        Prep { verts: Vec::new(), info: Vec::new(), texs: Vec::new(), passes: Vec::new(), zscale: 1.0, bg: [[0.0; 4]; 17], mask: [0; 128], tex_ids: HashMap::new(), mark: Vec::new(), stamp: 0, cost: Vec::new(), items: Vec::new(), costs: Vec::new(), any_presort: false }
    }
}

struct Slot {
    tri: u32,
    key: u32,
    n: u32,
    b: Tiles,
}

/// Réglages du dessin.
#[derive(Clone, Copy)]
pub struct Opts {
    pub k: u32,
    pub stencil: bool,
    /// Éléments de listes que le tampon peut contenir.
    pub cap: u64,
    /// Essais : chemin long partout.
    pub force_slow: bool,
    pub w: u32,
    pub h: u32,
}

fn samp(tsp: u32) -> u8 {
    ((tsp >> 13 & 3 != 0) as u32 | (tsp >> 15 & 15) << 1) as u8
}

/// Au-delà de cette distance de l'image, les triangles sont coupés ici (le rasteriseur y perd en précision).
const GUARD: f64 = 3072.0;

fn fix(v: f32) -> f32 {
    ((v.clamp(-FAR, FAR) as f64 * 16.0).round_ties_even() / 16.0) as f32
}

/// Mélange du seul texel « source × 1, image × 0 », première image pour les deux.
fn simple(tsp: u32) -> bool {
    tsp >> 24 == 0x20
}
fn no_second(tsp: u32) -> bool {
    tsp >> 24 & 3 == 0
}
fn tsps(p: &Poly) -> &[u32] {
    &p.tsp[..1 + p.two as usize]
}

impl Prep {
    /// Prépare la scène.
    pub fn run(&mut self, s: &Scene, o: &Opts) {
        self.verts.clear();
        self.info.clear();
        self.texs.clear();
        self.tex_ids.clear();
        self.passes.clear();
        self.mask = [0; 128];
        let max = s.verts.iter().map(|v| v.z).filter(|z| z.is_finite()).fold(s.background_d.max(1.0e-30), f32::max);
        // Puissance de deux : la mise à l'échelle est exacte. Le plus grand reste sous 1.
        self.zscale = (2.0f32).powi(-((max.to_bits() >> 23) as i32 - 126).min(126));
        self.background_planes(s);
        if self.mark.len() < s.tris.len() {
            self.mark.resize(s.tris.len(), (0, 0));
        }
        let n = s.tiles.iter().map(|t| t.passes.len()).max().unwrap_or(0);
        for p in 0..n {
            let out = self.pass(s, o, p);
            self.passes.push(out);
        }
    }

    fn background_planes(&mut self, s: &Scene) {
        let t = &s.tris[s.background as usize];
        let poly = &s.polys[t.poly as usize];
        let p: [&Vertex; 3] = std::array::from_fn(|i| &s.verts[t.v[i] as usize]);
        let (ax, ay, bx, by) = ((p[1].x - p[0].x) as f64, (p[1].y - p[0].y) as f64, (p[2].x - p[0].x) as f64, (p[2].y - p[0].y) as f64);
        let inv = 1.0 / (ax * by - ay * bx);
        let shift = 0.5 - s.half as f64;
        let plane = |f: &dyn Fn(usize) -> f64| -> [f32; 3] {
            let a: [f64; 3] = std::array::from_fn(f);
            let dx = ((a[1] - a[0]) * by - (a[2] - a[0]) * ay) * inv;
            let dy = ((a[2] - a[0]) * ax - (a[1] - a[0]) * bx) * inv;
            [(a[0] - dx * (p[0].x as f64 + shift) - dy * (p[0].y as f64 + shift)) as f32, dx as f32, dy as f32]
        };
        let flat = poly.isp >> 23 & 1 == 0;
        self.bg = [[0.0; 4]; 17];
        let w = plane(&|i| p[i].z as f64);
        self.bg[0][..3].copy_from_slice(&w);
        for k in 0..2 {
            let b = 1 + 8 * k;
            for j in 0..2 {
                let v = plane(&|i| p[i].uv[k][j] as f64 * p[i].z as f64);
                self.bg[b + j][..3].copy_from_slice(&v);
            }
            for c in 0..4 {
                // Rouge, vert, bleu, alpha.
                let sh = [16, 8, 0, 24][c];
                let of = |v: &Vertex, o: bool| ((if o { v.off[k] } else { v.col[k] }) >> sh & 255) as f64;
                for (o, at) in [(false, 2), (true, 5)] {
                    let v = plane(&|i| of(if flat { p[2] } else { p[i] }, o) * p[i].z as f64);
                    (0..3).for_each(|q| self.bg[b + at + q][c] = v[q]);
                }
            }
        }
    }

    fn tex(&mut self, t: &Option<Arc<Tex>>) -> u32 {
        let Some(t) = t else { return NONE };
        let texs = &mut self.texs;
        *self.tex_ids.entry(Arc::as_ptr(t) as usize).or_insert_with(|| {
            texs.push(t.clone());
            texs.len() as u32 - 1
        })
    }
    fn bind(&mut self, p: &Poly) -> Bind {
        let tex = [self.tex(&p.tex[0]), self.tex(&p.tex[1])];
        Bind { tex, samp: [if tex[0] == NONE { 0 } else { samp(p.tsp[0]) }, if tex[1] == NONE { 0 } else { samp(p.tsp[1]) }] }
    }

    /// Triangles d'une liste (toutes tuiles), dans un ordre qui respecte celui de chacune, avec les tuiles où
    /// les dessiner quand ce n'est pas partout où ils vont.
    fn order(&mut self, s: &Scene, o: &Opts, pass: usize, list: usize) -> Vec<(u32, Option<Tiles>)> {
        self.stamp += 1;
        let mut slots: Vec<Slot> = Vec::new();
        let mut mono = true;
        let mut sorted = true;
        let mut last = 0;
        for t in &s.tiles {
            let Some(p) = t.passes.get(pass) else { continue };
            let List { start, end } = p.lists[list];
            let mut prev = None;
            for &r in &s.refs[start as usize..end as usize] {
                let key = s.tris[r as usize].key;
                mono &= prev.is_none_or(|p| key > p);
                prev = Some(key);
                let (x, y) = (t.x as u8, t.y as u8);
                let m = &mut self.mark[r as usize];
                if m.0 != self.stamp {
                    *m = (self.stamp, slots.len() as u32);
                    sorted &= slots.is_empty() || key >= last;
                    last = key;
                    slots.push(Slot { tri: r, key, n: 1, b: [x, y, x, y] });
                } else {
                    let l = &mut slots[m.1 as usize];
                    l.n += 1;
                    l.b = [l.b[0].min(x), l.b[1].min(y), l.b[2].max(x), l.b[3].max(y)];
                }
            }
        }
        let mut out = Vec::with_capacity(slots.len());
        if !mono {
            // Ordres incompatibles : tuile par tuile.
            for t in &s.tiles {
                let Some(p) = t.passes.get(pass) else { continue };
                let List { start, end } = p.lists[list];
                let b = [t.x as u8, t.y as u8, t.x as u8, t.y as u8];
                out.extend(s.refs[start as usize..end as usize].iter().map(|&r| (r, Some(b))));
            }
            return out;
        }
        if !sorted {
            slots.sort_by_key(|s| s.key);
        }
        let (tw, th) = ((o.w / 32) as i32, (o.h / 32) as i32);
        for l in &slots {
            let t = &s.tris[l.tri as usize];
            let (x0, x1, y0, y1) = t.bounds();
            let b = l.b.map(|v| v as i32);
            let listed = ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as u32 == l.n;
            let full = listed && b[0] <= (x0 >> 5).max(0) && b[1] <= (y0 >> 5).max(0) && b[2] >= (x1 >> 5).min(tw - 1) && b[3] >= (y1 >> 5).min(th - 1);
            // Fin d'un volume : elle vaut dans toutes les tuiles qui la citent, même où le triangle ne va pas.
            let end = list == 1 && matches!(s.polys[t.poly as usize].isp >> 29, 1 | 2);
            if full && !end {
                out.push((l.tri, None));
            } else if listed {
                out.push((l.tri, Some(l.b)));
            } else {
                // Tuiles éparses : une par une.
                for t in &s.tiles {
                    let Some(p) = t.passes.get(pass) else { continue };
                    let List { start, end } = p.lists[list];
                    if s.refs[start as usize..end as usize].contains(&l.tri) {
                        out.push((l.tri, Some([t.x as u8, t.y as u8, t.x as u8, t.y as u8])));
                    }
                }
            }
        }
        out
    }

    /// Sommets d'un triangle (ou quadrilatère) ; rend (premier, nombre), ou None s'il ne se dessine pas.
    fn emit(&mut self, s: &Scene, tri: u32, flags: u32, info: u32) -> Option<(u32, u32)> {
        let t = &s.tris[tri as usize];
        let poly = &s.polys[t.poly as usize];
        let p: [&Vertex; 3] = std::array::from_fn(|i| &s.verts[t.v[i] as usize]);
        if p.iter().any(|v| !v.z.is_finite()) || t.bounds().1 < t.bounds().0 {
            return None;
        }
        let shift = 0.5 - s.half;
        let flat = poly.isp >> 23 & 1 == 0;
        let mut words = [[0u32; VW]; 4];
        let set = |v: &Vertex, l: &Vertex| -> [u32; VW] {
            let c = if flat { l } else { v };
            let f = |x: f32| x.to_bits();
            [f(fix(v.x) + shift), f(fix(v.y) + shift), f(v.z), f(v.uv[0][0]), f(v.uv[0][1]), c.col[0], c.off[0], f(v.uv[1][0]), f(v.uv[1][1]), c.col[1], c.off[1], poly.tsp[0], poly.tsp[1], flags, info, 0, 0, 0]
        };
        let (ax, ay, bx, by) = ((p[1].x - p[0].x) as f64, (p[1].y - p[0].y) as f64, (p[2].x - p[0].x) as f64, (p[2].y - p[0].y) as f64);
        let det = ax * by - ay * bx;
        let inv = 1.0 / det;
        for i in 0..3 {
            words[i] = set(p[i], p[2]);
            // Sommet déplacé par l'arrondi au seizième de pixel : 1/w et coordonnées de texture prises dans le
            // plan des sommets d'origine, là où il est arrivé (comme le dessinateur logiciel).
            let (sx, sy) = ((fix(p[i].x) as f64 - p[0].x as f64), (fix(p[i].y) as f64 - p[0].y as f64));
            let (g1, g2) = ((sx * by - sy * bx) * inv, (ax * sy - ay * sx) * inv);
            let at = |a: f64, b: f64, c: f64| a + (b - a) * g1 + (c - a) * g2;
            let z = at(p[0].z as f64, p[1].z as f64, p[2].z as f64);
            // Triangle trop mince pour que le plan y ait un sens.
            if !(z > 0.5 * p[i].z as f64 && z < 2.0 * p[i].z as f64) {
                continue;
            }
            words[i][2] = (z as f32).to_bits();
            for k in 0..1 + poly.two as usize {
                if poly.tex[k].is_some() {
                    for j in 0..2 {
                        let w = at(p[0].uv[k][j] as f64 * p[0].z as f64, p[1].uv[k][j] as f64 * p[1].z as f64, p[2].uv[k][j] as f64 * p[2].z as f64);
                        words[i][3 + 4 * k + j] = ((w / z) as f32).to_bits();
                    }
                }
            }
        }
        let first = (self.verts.len() / VW) as u32;
        let far = |v: &Vertex| v.x.abs() as f64 > GUARD + 1000.0 || v.y.abs() as f64 > GUARD + 1000.0;
        if t.fourth == NONE && p.iter().any(|v| far(v)) {
            let n = self.clipped(&words[..3], p.map(|v| [fix(v.x) as f64 + shift as f64, fix(v.y) as f64 + shift as f64]));
            return (n > 0).then_some((first, n));
        }
        if t.fourth == NONE {
            words[..3].iter().for_each(|w| self.verts.extend_from_slice(w));
            return Some((first, 3));
        }
        // Quatrième sommet : dans le plan des trois premiers.
        let v = &s.verts[t.fourth as usize];
        let (px, py) = ((fix(v.x) - p[0].x) as f64, (fix(v.y) - p[0].y) as f64);
        let (g1, g2) = ((px * by - py * bx) / det, (ax * py - ay * px) / det);
        let at = |f: &dyn Fn(&Vertex) -> f64| f(p[0]) + (f(p[1]) - f(p[0])) * g1 + (f(p[2]) - f(p[0])) * g2;
        let z = at(&|v| v.z as f64);
        let mut q = Vertex { x: v.x, y: v.y, z: z as f32, ..*p[2] };
        for k in 0..2 {
            for j in 0..2 {
                q.uv[k][j] = (at(&|v| v.uv[k][j] as f64 * v.z as f64) / z) as f32;
            }
            if !flat {
                let col = |f: &dyn Fn(&Vertex) -> u32| (0..4).fold(0, |c, b| c | ((at(&|v| (f(v) >> (8 * b) & 255) as f64 * v.z as f64) / z + 0.5).clamp(0.0, 255.0) as u32) << (8 * b));
                q.col[k] = col(&|v| v.col[k]);
                q.off[k] = col(&|v| v.off[k]);
            }
        }
        if !q.z.is_finite() {
            return None;
        }
        words[3] = set(&q, p[2]);
        for i in [0, 1, 2, 0, 2, 3] {
            self.verts.extend_from_slice(&words[i]);
        }
        Some((first, 6))
    }

    /// Triangle coupé au bord de la zone où le rasteriseur est précis ; rend le nombre de sommets écrits. Les
    /// points de coupe sont calculés dans un sens propre à l'arête : deux triangles voisins ont les mêmes.
    fn clipped(&mut self, w: &[[u32; VW]], at: [[f64; 2]; 3]) -> u32 {
        #[derive(Clone, Copy)]
        struct P {
            p: [f64; 2],
            /// Parts des trois sommets.
            g: [f64; 3],
        }
        let mut poly: Vec<P> = (0..3).map(|i| P { p: at[i], g: std::array::from_fn(|k| (k == i) as u32 as f64) }).collect();
        for (axis, sign) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)] {
            // Image de 2048 au plus : même marge des deux côtés.
            let lim = if sign > 0.0 { GUARD } else { GUARD + 2048.0 };
            let d = |p: &P| p.p[axis] * sign + lim;
            let src = std::mem::take(&mut poly);
            for i in 0..src.len() {
                let (a, b) = (&src[i], &src[(i + 1) % src.len()]);
                if d(a) >= 0.0 {
                    poly.push(*a);
                }
                if (d(a) >= 0.0) != (d(b) >= 0.0) {
                    let (a, b) = if (a.p[0], a.p[1]) < (b.p[0], b.p[1]) { (a, b) } else { (b, a) };
                    let k = d(a) / (d(a) - d(b));
                    poly.push(P { p: std::array::from_fn(|j| a.p[j] + (b.p[j] - a.p[j]) * k), g: std::array::from_fn(|j| a.g[j] + (b.g[j] - a.g[j]) * k) });
                }
            }
        }
        let f = f32::from_bits;
        let out: Vec<[u32; VW]> = poly
            .iter()
            .map(|p| {
                if let Some(i) = (0..3).find(|&i| p.g[i] == 1.0) {
                    return w[i];
                }
                let mut o = w[2];
                let mix = |v: &dyn Fn(usize) -> f64| (0..3).map(|i| v(i) * p.g[i]).sum::<f64>();
                let z = mix(&|i| f(w[i][2]) as f64);
                (o[0], o[1], o[2]) = ((p.p[0] as f32).to_bits(), (p.p[1] as f32).to_bits(), (z as f32).to_bits());
                for k in [3, 4, 7, 8] {
                    o[k] = ((mix(&|i| f(w[i][k]) as f64 * f(w[i][2]) as f64) / z) as f32).to_bits();
                }
                for k in [5, 6, 9, 10] {
                    o[k] = (0..4).fold(0, |c, b| c | ((mix(&|i| (w[i][k] >> (8 * b) & 255) as f64 * f(w[i][2]) as f64) / z + 0.5).clamp(0.0, 255.0) as u32) << (8 * b));
                }
                o
            })
            .collect();
        let mut n = 0;
        for i in 2..out.len() {
            for k in [0, i - 1, i] {
                self.verts.extend_from_slice(&out[k]);
                n += 1;
            }
        }
        n
    }

    /// Rectangle de tuiles (fond, fin d'un volume), à la profondeur `z`.
    fn rect(&mut self, b: Tiles, z: f32, poly: Option<&Poly>, flags: u32, info: u32) -> (u32, u32) {
        let first = (self.verts.len() / VW) as u32;
        let (x0, y0, x1, y1) = (b[0] as f32 * 32.0, b[1] as f32 * 32.0, (b[2] as f32 + 1.0) * 32.0, (b[3] as f32 + 1.0) * 32.0);
        let tsp = poly.map_or([0; 2], |p| p.tsp);
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y0), (x1, y1), (x0, y1)] {
            let mut w = [0u32; VW];
            (w[0], w[1], w[2]) = (x.to_bits(), y.to_bits(), z.to_bits());
            w[11..15].copy_from_slice(&[tsp[0], tsp[1], flags, info]);
            self.verts.extend_from_slice(&w);
        }
        (first, 6)
    }

    fn flags(p: &Poly) -> u32 {
        let mut f = 0;
        let l = |t: &Option<Arc<Tex>>| t.as_ref().map_or(0, |t| t.levels.len() as u32);
        for (k, (t, b)) in [(F_TEX0, F_BUMP0), (F_TEX1, F_BUMP1)].into_iter().enumerate() {
            if let Some(x) = &p.tex[k] {
                f |= t | if x.bump { b } else { 0 };
            }
            f |= l(&p.tex[k]) << (12 + 4 * k);
        }
        f | if p.isp >> 24 & 1 != 0 { F_OFF } else { 0 } | if p.two { F_TWO } else { 0 } | if p.shadow { F_SHADOW } else { 0 }
    }

    /// Nouvelle primitive : mélange des deux volumes, mode de profondeur, phase.
    fn prim(&mut self, p: &Poly, phase: u32, pair: bool, more: u32) -> u32 {
        let n = (self.info.len() as u32) << 3 | phase;
        let w = |tsp: u32| tsp >> 24 | (p.isp >> 29) << 8 | (p.isp >> 26 & 1) << 11 | phase << 12 | (pair as u32) << 15 | more;
        self.info.extend([w(p.tsp[0]), w(p.tsp[p.two as usize])]);
        n
    }

    fn pass(&mut self, s: &Scene, o: &Opts, p: usize) -> PassOut {
        let mut out = PassOut { tiles: vec![0; 64 * 64], ..Default::default() };
        let lists: [Vec<(u32, Option<Tiles>)>; 5] = std::array::from_fn(|l| self.order(s, o, p, l));
        let poly = |t: u32| &s.polys[s.tris[t as usize].poly as usize];
        let bpoly = poly(s.background);
        // Fond : tuiles qui commencent, ou dont la profondeur est remise à zéro.
        let mut bg_tiles: Vec<Tiles> = Vec::new();
        for t in &s.tiles {
            if let Some(q) = t.passes.get(p) {
                out.tiles[(t.y * 64 + t.x) as usize] = q.presort as u32;
                if p == 0 || !q.keep_z {
                    bg_tiles.push([t.x as u8, t.y as u8, t.x as u8, t.y as u8]);
                }
            }
        }
        let presort = out.tiles.iter().any(|&t| t != 0);
        self.any_presort = presort;
        if bg_tiles.len() as u32 == o.w / 32 * (o.h / 32) && bg_tiles.len() > 1 {
            bg_tiles = vec![[0, 0, (o.w / 32 - 1) as u8, (o.h / 32 - 1) as u8]];
        }
        let has_bg = !bg_tiles.is_empty();
        let opaque = || lists[0].iter().map(|l| poly(l.0)).filter(|p| p.isp >> 29 != 0).chain(has_bg.then_some(bpoly));
        let shadowed = opaque().any(|p| p.shadow) || lists[4].iter().any(|l| poly(l.0).shadow);
        let vols = !lists[1].is_empty() && shadowed;
        // Opaque mélangé : seulement au premier passage, sur l'image encore vide, et sans seconde image.
        let opaque_ok = opaque().all(|q| tsps(q).iter().all(|&t| if p == 0 { no_second(t) } else { simple(t) }));
        let punch_ok = lists[4].iter().all(|l| tsps(poly(l.0)).iter().all(|&t| simple(t)));
        let zw = |p: &Poly| p.isp >> 26 & 1 == 0;
        let stencil_ok = o.stencil && punch_ok && lists[4].iter().all(|l| zw(poly(l.0))) && lists[0].iter().all(|l| matches!(poly(l.0).isp >> 29, 0 | 4 | 6) && (zw(poly(l.0)) || poly(l.0).isp >> 29 == 0));
        let slow = o.force_slow || !opaque_ok || (vols && !stencil_ok);
        out.slow = slow;
        out.vols = vols;
        let punch_list = slow || !punch_ok;
        self.cost.clear();
        self.cost.resize(64 * 64, 0);
        self.items.clear();
        self.costs.clear();
        let mut draws = std::mem::take(&mut out.draws);

        // Ajoute un triangle, uni au dessin d'avant quand l'état est le même.
        macro_rules! add {
            ($pipe:expr, $bind:expr, $range:expr, $clip:expr) => {{
                let pipe: Pipe = $pipe;
                let bind = if pipe.textured() { $bind } else { NO_BIND };
                push(&mut draws, pipe, bind, $range, $clip);
            }};
        }
        macro_rules! rects {
            ($pipe:expr, $poly:expr, $z:expr, $flags:expr, $info:expr, $tiles:expr) => {{
                let bind = match $poly {
                    Some(p) => self.bind(p),
                    None => NO_BIND,
                };
                for b in $tiles {
                    let r = self.rect(*b, $z, $poly, $flags, $info);
                    add!($pipe, bind, r, None);
                }
            }};
        }
        let bg_flags = Self::flags(bpoly);
        if slow {
            if has_bg {
                let pair = vols && bpoly.shadow;
                let mut q = bpoly.clone();
                q.isp = q.isp & !(7 << 29 | 1 << 26) | 7 << 29;
                let n = self.prim(&q, 0, pair, 0);
                let first = (self.verts.len() / VW) as u32;
                rects!(Pipe::ListBackground, Some(bpoly), s.background_d, bg_flags | if pair { F_PAIR } else { 0 }, n, &bg_tiles);
                self.item_tiles(&bg_tiles, first, o, 1 + pair as u32);
            }
            self.list(s, o, &mut draws, &lists[0], 0, vols, false, p, &s.tiles);
            if vols {
                self.mark_volumes(s, o, &mut draws, &lists[1], p);
            }
        } else if !vols {
            if has_bg {
                rects!(Pipe::Background, Some(bpoly), s.background_d, bg_flags | if p == 0 && !simple(bpoly.tsp[0]) { F_ZERO } else { 0 }, 0, &bg_tiles);
            }
            for &(t, clip) in &lists[0] {
                let q = poly(t);
                let mode = (q.isp >> 29) as u8;
                if mode == 0 {
                    continue;
                }
                let bind = self.bind(q);
                let z = if p == 0 && !simple(q.tsp[0]) { F_ZERO } else { 0 };
                if let Some(r) = self.emit(s, t, Self::flags(q) | z, 0) {
                    add!(Pipe::Opaque(mode, zw(q)), bind, r, clip);
                }
            }
            if !punch_list {
                for &(t, clip) in &lists[4] {
                    let q = poly(t);
                    let bind = self.bind(q);
                    if let Some(r) = self.emit(s, t, Self::flags(q), 0) {
                        add!(Pipe::Punch(zw(q)), bind, r, clip);
                    }
                }
            }
        } else {
            // Volumes dans le stencil. Sommets partagés par les deux tours.
            let mut ranges: Vec<(Pipe, (u32, u32), Option<Tiles>, u8, Bind, bool)> = Vec::new();
            let mut bg: Vec<(u32, u32)> = Vec::new();
            let zero = |t: u32| if p == 0 && !simple(t) { F_ZERO } else { 0 };
            let bg_bind = self.bind(bpoly);
            for b in &bg_tiles {
                let r = self.rect(*b, s.background_d, Some(bpoly), bg_flags | zero(bpoly.tsp[0]), 0);
                add!(Pipe::Depth(7), NO_BIND, r, None);
                bg.push(r);
            }
            for &(t, clip) in &lists[0] {
                let q = poly(t);
                let mode = (q.isp >> 29) as u8;
                if mode == 0 {
                    continue;
                }
                let bind = self.bind(q);
                if let Some(r) = self.emit(s, t, Self::flags(q) | q.tsp.iter().fold(0, |f, &t| f | zero(t)), 0) {
                    add!(Pipe::Depth(mode), NO_BIND, r, clip);
                    ranges.push((Pipe::Depth(mode), r, clip, mode, bind, q.shadow));
                }
            }
            self.stencil_volumes(s, &mut draws, &lists[1], p, o);
            for r in &bg {
                if bpoly.shadow {
                    add!(Pipe::EqualBackground(1), bg_bind, *r, None);
                    add!(Pipe::EqualBackground(2), bg_bind, *r, None);
                } else {
                    add!(Pipe::EqualBackground(0), bg_bind, *r, None);
                }
            }
            // Dehors et dedans s'excluent : leurs dessins peuvent être regroupés par suites d'objets.
            let mut i = 0;
            while i < ranges.len() {
                let mut j = i + 1;
                while j < ranges.len() && ranges[j].5 == ranges[i].5 && j - i < 512 {
                    j += 1;
                }
                let kinds: &[u8] = if ranges[i].5 { &[1, 2] } else { &[0] };
                for &k in kinds {
                    for r in &ranges[i..j] {
                        add!(Pipe::Equal(r.3, k), r.4, r.1, r.2);
                    }
                }
                i = j;
            }
            if !lists[4].is_empty() {
                let full = [0, 0, (o.w / 32 - 1) as u8, (o.h / 32 - 1) as u8];
                let mut again: Vec<((u32, u32), Option<Tiles>, Bind, bool)> = Vec::new();
                for &(t, clip) in &lists[4] {
                    let q = poly(t);
                    let bind = self.bind(q);
                    if let Some(r) = self.emit(s, t, Self::flags(q), 0) {
                        add!(Pipe::PunchDepth, bind, r, clip);
                        again.push((r, clip, bind, q.shadow));
                    }
                }
                let r = self.rect(full, 0.0, None, 0, 0);
                add!(Pipe::VolClear, NO_BIND, r, None);
                self.stencil_volumes(s, &mut draws, &lists[1], p, o);
                for (r, clip, bind, shadow) in again {
                    let kinds: &[u8] = if shadow { &[1, 2] } else { &[0] };
                    for &k in kinds {
                        add!(Pipe::EqualPunch(k), bind, r, clip);
                    }
                }
            }
        }
        if punch_list {
            self.list(s, o, &mut draws, &lists[4], 3, slow && vols, !slow, p, &s.tiles);
        }
        if !lists[2].is_empty() {
            // Déjà triés : la profondeur opaque ne peut servir de borne que si elle ne fait que croître.
            let early = !slow && (!presort || lists[2].iter().all(|l| matches!(poly(l.0).isp >> 29, 4 | 6)));
            let tvols = !lists[3].is_empty() && lists[2].iter().any(|l| poly(l.0).shadow);
            if tvols {
                // Seulement là où vont des transparents sensibles aux volumes.
                let mut zone: Tiles = [63, 63, 0, 0];
                for &(t, clip) in lists[2].iter().filter(|l| poly(l.0).shadow) {
                    let (x0, x1, y0, y1) = s.tris[t as usize].bounds();
                    let lim = |v: i32, n: u32| (v >> 5).clamp(0, n as i32 / 32 - 1) as u8;
                    let b = clip.unwrap_or([lim(x0, o.w), lim(y0, o.h), lim(x1, o.w), lim(y1, o.h)]);
                    for y in b[1]..=b[3] {
                        for x in b[0]..=b[2] {
                            let (px, py) = (x as i32 * 32, y as i32 * 32);
                            if s.tris[t as usize].touches(px, py, px + 31, py + 31) {
                                self.mask[y as usize * 2 + (x >> 5) as usize] |= 1 << (x & 31);
                                zone = [zone[0].min(x), zone[1].min(y), zone[2].max(x), zone[3].max(y)];
                            }
                        }
                    }
                }
                for &(t, clip) in &lists[3] {
                    let c = clip.unwrap_or([0, 0, 63, 63]);
                    let c = [c[0].max(zone[0]), c[1].max(zone[1]), c[2].min(zone[2]), c[3].min(zone[3])];
                    if c[0] > c[2] || c[1] > c[3] {
                        continue;
                    }
                    let clip = Some(c);
                    let n = self.prim(&Poly { tsp: [0; 2], two: false, ..poly(t).clone() }, 5, false, 0);
                    if let Some(r) = self.emit(s, t, 0, n) {
                        // Un volume derrière l'opaque ne contient aucun transparent visible.
                        add!(if early { Pipe::Mark } else { Pipe::MarkAll }, NO_BIND, r, clip);
                        self.item(s, o, t, clip, r, 1, true);
                    }
                }
            }
            self.list(s, o, &mut draws, &lists[2], 4, tvols, early, p, &s.tiles);
        }
        out.before = slow || (punch_list && !lists[4].is_empty());
        out.lists = draws.iter().any(|d| d.pipe.list());
        self.place(o, &mut out);
        out.draws = draws;
        out
    }

    /// Triangles d'une liste vers les listes par pixel.
    #[allow(clippy::too_many_arguments)]
    fn list(&mut self, s: &Scene, o: &Opts, draws: &mut Vec<Draw>, l: &[(u32, Option<Tiles>)], phase: u32, vols: bool, early: bool, _p: usize, _t: &[super::super::render::TileJob]) {
        for &(t, clip) in l {
            let q = &s.polys[s.tris[t as usize].poly as usize];
            if q.isp >> 29 == 0 && phase == 0 {
                continue;
            }
            let pair = vols && q.shadow;
            let bind = self.bind(q);
            let n = self.prim(q, phase, pair, 0);
            let f = Self::flags(q) | if pair { F_PAIR } else { 0 } | if phase == 3 { F_PT } else { 0 }
                // Source × alpha, et alpha nul : rien ne change (sauf une profondeur écrite par un objet trié).
                | if phase == 4 && !pair && q.tsp.iter().take(1 + q.two as usize).all(|t| t >> 24 & 3 == 0 && t >> 29 == 4 && matches!(t >> 26 & 7, 1 | 5)) && (early || q.isp >> 26 & 1 != 0) && !self.any_presort { F_SKIP } else { 0 };
            if let Some(r) = self.emit(s, t, f, n) {
                push(draws, Pipe::List(early), bind, r, clip);
                self.item(s, o, t, clip, r, 1 + pair as u32, false);
            }
        }
    }

    /// Tuiles d'une liste où se trouve le triangle.
    fn tiles_of(s: &Scene, p: usize, list: usize, t: u32, clip: Option<Tiles>, o: &Opts) -> Vec<Tiles> {
        if let Some(b) = clip {
            return vec![b];
        }
        // Partout où il va (triangle vide d'un volume : on cherche).
        let tri = &s.tris[t as usize];
        let (x0, x1, y0, y1) = tri.bounds();
        if x0 <= x1 && y0 <= y1 {
            let lim = |v: i32, n: u32| (v >> 5).clamp(0, n as i32 / 32 - 1) as u8;
            return vec![[lim(x0, o.w), lim(y0, o.h), lim(x1, o.w), lim(y1, o.h)]];
        }
        s.tiles
            .iter()
            .filter(|q| q.passes.get(p).is_some_and(|q| s.refs[q.lists[list].start as usize..q.lists[list].end as usize].contains(&t)))
            .map(|q| [q.x as u8, q.y as u8, q.x as u8, q.y as u8])
            .collect()
    }

    /// Volumes d'une liste dans le stencil.
    fn stencil_volumes(&mut self, s: &Scene, draws: &mut Vec<Draw>, l: &[(u32, Option<Tiles>)], p: usize, o: &Opts) {
        for &(t, clip) in l {
            if let Some(r) = self.emit(s, t, 0, 0) {
                push(draws, Pipe::VolXor, NO_BIND, r, clip);
            }
            let mode = s.polys[s.tris[t as usize].poly as usize].isp >> 29;
            if matches!(mode, 1 | 2) {
                for b in Self::tiles_of(s, p, 1, t, clip, o) {
                    let r = self.rect(b, 0.0, None, 0, 0);
                    push(draws, Pipe::VolClose(mode as u8), NO_BIND, r, None);
                }
            }
        }
    }

    /// Volumes opaques en listes par pixel (chemin long).
    fn mark_volumes(&mut self, s: &Scene, o: &Opts, draws: &mut Vec<Draw>, l: &[(u32, Option<Tiles>)], p: usize) {
        for &(t, clip) in l {
            let q = s.polys[s.tris[t as usize].poly as usize].clone();
            let n = self.prim(&q, 1, false, 0);
            if let Some(r) = self.emit(s, t, 0, n) {
                push(draws, Pipe::MarkAll, NO_BIND, r, clip);
                self.item(s, o, t, clip, r, 1, false);
            }
            let mode = q.isp >> 29;
            if matches!(mode, 1 | 2) {
                let n = self.prim(&q, 2, false, (mode == 2) as u32 * 0x1_0000);
                let tiles = Self::tiles_of(s, p, 1, t, clip, o);
                let first = (self.verts.len() / VW) as u32;
                for b in &tiles {
                    let r = self.rect(*b, 0.0, None, 0, n);
                    push(draws, Pipe::MarkAll, NO_BIND, r, None);
                }
                self.item_tiles(&tiles, first, o, 1);
            }
        }
    }

    /// Rectangles de tuiles (sommets `r` et suivants, six par rectangle).
    fn item_tiles(&mut self, l: &[Tiles], first: u32, o: &Opts, n: u32) {
        let k = o.k;
        for (i, b) in l.iter().enumerate() {
            let at = self.costs.len();
            let mut sum = 0;
            for y in b[1]..=b[3] {
                for x in b[0]..=b[2] {
                    let c = 1024 * (k * k) as u64 * n as u64;
                    self.costs.push((y as u16 * 64 + x as u16, c));
                    sum += c;
                }
            }
            let rect = [b[0] as u32 * 32 * k, b[1] as u32 * 32 * k, (b[2] as u32 + 1) * 32 * k, (b[3] as u32 + 1) * 32 * k];
            self.items.push(Item { first: first + 6 * i as u32, count: 6, rect, n, costs: (at, self.costs.len()), sum, direct: true, share: false, tri: NONE });
        }
    }
    /// Triangle des listes : éléments qu'il peut ajouter, au plus, dans chaque tuile, et rectangle où il va.
    fn item(&mut self, s: &Scene, o: &Opts, t: u32, clip: Option<Tiles>, r: (u32, u32), n: u32, masked: bool) {
        let tri = &s.tris[t as usize];
        let (x0, x1, y0, y1) = tri.bounds();
        let b = clip.map_or([0, 0, 63, 63], |c| c.map(|v| v as i32));
        let (x0, y0) = (x0.max(b[0] * 32), y0.max(b[1] * 32));
        let (x1, y1) = (x1.min(o.w as i32 - 1).min(b[2] * 32 + 31), y1.min(o.h as i32 - 1).min(b[3] * 32 + 31));
        let at = self.costs.len();
        let k = o.k as u64;
        let mut item = Item { first: r.0, count: r.1, rect: [0; 4], n, costs: (at, at), sum: 0, direct: false, share: false, tri: t };
        if x0 > x1 || y0 > y1 {
            self.items.push(item);
            return;
        }
        // Aire et pourtour du triangle.
        let p = tri.v.map(|i| &s.verts[i as usize]);
        let area = if tri.fourth == NONE { ((p[1].x - p[0].x) as f64 * (p[2].y - p[0].y) as f64 - (p[1].y - p[0].y) as f64 * (p[2].x - p[0].x) as f64).abs() * 0.5 } else { f64::MAX };
        let whole = (area * (k * k) as f64 + ((x1 - x0 + y1 - y0 + 4) as u64 * 2 * k) as f64 + 8.0).min(1.0e15) as u64;
        for y in (y0 >> 5)..=(y1 >> 5) {
            let h = (y1.min(y * 32 + 31) - y0.max(y * 32) + 1) as u64;
            for x in (x0 >> 5)..=(x1 >> 5) {
                if masked && self.mask[y as usize * 2 + (x >> 5) as usize] >> (x & 31) & 1 == 0 {
                    continue;
                }
                if !tri.touches(x * 32, y * 32, x * 32 + 31, y * 32 + 31) {
                    continue;
                }
                let w = (x1.min(x * 32 + 31) - x0.max(x * 32) + 1) as u64;
                let mut m = (w * h * k * k).min(whole);
                if tri.fourth == NONE {
                    // Part du triangle dans la tuile : aire, pourtour et arrondis.
                    let a = clip_area(p.map(|v| [v.x as f64, v.y as f64]), [x as f64 * 32.0 - 1.0, y as f64 * 32.0 - 1.0], 34.0);
                    m = m.min((a * (k * k) as f64) as u64 + (w + h + 4) * k * 2);
                }
                self.costs.push(((y * 64 + x) as u16, m * n as u64));
                item.sum += m * n as u64;
            }
        }
        item.costs.1 = self.costs.len();
        item.rect = [x0 as u32 * o.k, y0 as u32 * o.k, (x1 as u32 + 1) * o.k, (y1 as u32 + 1) * o.k];
        // Deux triangles voisins qui font ensemble un rectangle ou presque : même part du tampon.
        let pair = self.items.last().is_some_and(|q| q.tri != NONE && !q.share && q.direct && q.rect == item.rect && q.n == n && tri.fourth == NONE && s.tris[q.tri as usize].fourth == NONE && apart(s, q.tri, t));
        // Un rectangle à lui s'il n'est pas beaucoup plus grand que ce que le triangle couvre. Un quadrilatère
        // croisé pourrait couvrir deux fois un pixel : compteur.
        item.direct = item.size() * 10 <= item.sum * 24 + 256 * k * k && (tri.fourth == NONE || convex(s, t));
        item.share = pair && item.direct;
        self.items.push(item);
    }

    /// Places des éléments : rectangle par primitive ou compteur par tuile, selon le tampon.
    fn place(&mut self, o: &Opts, out: &mut PassOut) {
        let direct: u64 = self.items.iter().filter(|i| i.direct && !i.share).map(|i| i.size()).sum();
        let counted: u64 = self.items.iter().filter(|i| !i.direct).map(|i| i.sum).sum();
        let fits = direct + counted <= o.cap;
        let mut next = 1u64;
        let mut base = 0;
        for i in &self.items {
            if i.direct && fits {
                if !i.share {
                    base = next;
                    next += i.size();
                }
                let r = [base as u32, i.rect[0] | i.rect[1] << 16, (i.rect[2] - i.rect[0]) | (i.rect[3] - i.rect[1]) << 16];
                for v in i.first..i.first + i.count {
                    self.verts[v as usize * VW + 15..][..3].copy_from_slice(&r);
                }
            } else {
                for c in &self.costs[i.costs.0..i.costs.1] {
                    self.cost[c.0 as usize] += c.1;
                }
            }
        }
        // Tout est dans la première bande si les rectangles tiennent (la somme est bornée par la place).
        let o = Opts { cap: if fits { u64::MAX } else { o.cap }, ..*o };
        self.bands(&o, out, next);
    }

    /// Bandes de tuiles dont les listes tiennent dans le tampon.
    fn bands(&self, o: &Opts, out: &mut PassOut, start: u64) {
        let (tw, th) = ((o.w / 32) as usize, (o.h / 32) as usize);
        let row = |y: usize| self.cost[y * 64..y * 64 + tw].iter().sum::<u64>();
        let mut bases: Vec<u32> = Vec::new();
        let mut band = |x0: usize, y0: usize, x1: usize, y1: usize| {
            let at = bases.len();
            bases.resize(at + 4096, u32::MAX >> 1);
            // L'élément 0 veut dire « fin de liste ».
            let mut n = start;
            for y in y0..y1 {
                for x in x0..x1 {
                    bases[at + y * 64 + x] = n.min((u32::MAX >> 1) as u64) as u32;
                    n += self.cost[y * 64 + x];
                }
            }
            Band { x0: x0 as u32 * 32, y0: y0 as u32 * 32, x1: x1 as u32 * 32, y1: y1 as u32 * 32, bases: at }
        };
        let mut max = 0;
        let mut y = 0;
        while y < th {
            let mut sum = row(y);
            if sum > o.cap {
                // Une ligne de tuiles de trop : coupée en largeur.
                let mut x = 0;
                while x < tw {
                    let x0 = x;
                    let mut sum = self.cost[y * 64 + x];
                    x += 1;
                    while x < tw && sum + self.cost[y * 64 + x] <= o.cap {
                        sum += self.cost[y * 64 + x];
                        x += 1;
                    }
                    max = max.max(sum);
                    out.bands.push(band(x0, y, x, y + 1));
                }
                y += 1;
                continue;
            }
            let y0 = y;
            y += 1;
            while y < th && sum.saturating_add(row(y)) <= o.cap {
                sum += row(y);
                y += 1;
            }
            max = max.max(sum);
            out.bands.push(band(0, y0, tw, y));
        }
        out.nodes = max + start;
        out.bases = bases;
    }
}

fn cross(a: &Vertex, b: &Vertex, c: &Vertex) -> f64 {
    let f = |v: &Vertex| (fix(v.x) as f64, fix(v.y) as f64);
    let (a, b, c) = (f(a), f(b), f(c));
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}
/// Deux triangles de part et d'autre d'une arête commune.
fn apart(s: &Scene, a: u32, b: u32) -> bool {
    let (a, b) = (s.tris[a as usize].v, s.tris[b as usize].v);
    let at = |i: u32| &s.verts[i as usize];
    let common: Vec<u32> = a.iter().copied().filter(|v| b.contains(v)).collect();
    let (Some(&c), Some(&d)) = (a.iter().find(|v| !b.contains(v)), b.iter().find(|v| !a.contains(v))) else { return false };
    common.len() == 2 && cross(at(common[0]), at(common[1]), at(c)) * cross(at(common[0]), at(common[1]), at(d)) < 0.0
}
/// Quadrilatère dont les deux moitiés ne se recouvrent pas.
fn convex(s: &Scene, t: u32) -> bool {
    let t = &s.tris[t as usize];
    let p = [t.v[0], t.v[1], t.v[2], t.fourth].map(|i| &s.verts[i as usize]);
    cross(p[0], p[2], p[1]) * cross(p[0], p[2], p[3]) < 0.0
}

/// Aire de la partie d'un triangle dans un carré.
fn clip_area(p: [[f64; 2]; 3], at: [f64; 2], size: f64) -> f64 {
    let mut v = [[0.0; 2]; 10];
    v[..3].copy_from_slice(&p);
    let mut n = 3;
    for (axis, sign, lim) in [(0, 1.0, -at[0]), (0, -1.0, at[0] + size), (1, 1.0, -at[1]), (1, -1.0, at[1] + size)] {
        let mut w = [[0.0; 2]; 10];
        let mut m = 0;
        for i in 0..n {
            let (a, b) = (v[i], v[(i + 1) % n]);
            let (da, db) = (a[axis] * sign + lim, b[axis] * sign + lim);
            if da >= 0.0 {
                w[m] = a;
                m += 1;
            }
            if (da >= 0.0) != (db >= 0.0) {
                let k = da / (da - db);
                w[m] = [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
                m += 1;
            }
        }
        (v, n) = (w, m);
        if n == 0 {
            return 0.0;
        }
    }
    let s: f64 = (0..n).map(|i| v[i][0] * v[(i + 1) % n][1] - v[(i + 1) % n][0] * v[i][1]).sum();
    s.abs() * 0.5
}

fn push(draws: &mut Vec<Draw>, pipe: Pipe, bind: Bind, r: (u32, u32), clip: Option<Tiles>) {
    if let Some(d) = draws.last_mut() {
        if d.pipe == pipe && d.bind == bind && d.clip == clip && d.first + d.count == r.0 {
            d.count += r.1;
            return;
        }
    }
    draws.push(Draw { pipe, bind, first: r.0, count: r.1, clip });
}
