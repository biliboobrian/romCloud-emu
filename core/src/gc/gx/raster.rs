//! Dessin logiciel : découpage des triangles, préparation, puis dessin par bandes de 16 lignes réparties entre plusieurs
//! fils (chaque bande reçoit les triangles dans l'ordre : le résultat ne dépend pas du nombre de fils).
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::tev::{Ctx, Key, Program, Programs};
use super::tex::{Cache, Unit};
use super::vertex::{OutVertex, Xf};
use super::{EFB_H, EFB_W};

const BAND: usize = 16;
const BANDS: usize = EFB_H / BAND;
/// Centre d'un pixel, en seizièmes (7/12).
const CENTER: i32 = 9;

pub struct Efb {
    /// 0xAABBGGRR.
    pub color: Vec<u32>,
    pub z: Vec<u32>,
}

/// Moyen de dessiner (logiciel ici ; un processeur graphique pourrait le remplacer).
pub trait Backend: Send {
    /// Commence le dessin d'un lot, après ceux déjà donnés ; le lot est vidé.
    fn draw(&mut self, b: &mut Batch);
    /// Plus rien en cours ?
    fn idle(&self) -> bool;
    /// Attend la fin des dessins ; rend la boîte englobante des pixels écrits depuis l'appel précédent (gauche,
    /// droite, haut, bas).
    fn sync(&mut self) -> [u16; 4];
    /// EFB, à jour de tout ce qui a été donné.
    fn efb(&mut self) -> &mut Efb;
    /// Exécute f(0), …, f(n − 1) sur plusieurs fils (rien d'autre en cours).
    fn par(&mut self, n: usize, f: &(dyn Fn(usize) + Sync));
    fn programs(&self) -> &Programs;
}

#[derive(Clone)]
struct StageTex {
    map: Option<u8>,
    coord: u8,
    /// Réglage indirect de l'étage.
    ind: u32,
}

/// Réglages d'un dessin.
pub struct DrawState {
    prog: Arc<Program>,
    regs: [[i16; 4]; 4],
    konst: [[i16; 4]; 4],
    refs: [i16; 8],
    stages: Vec<StageTex>,
    units: [Option<Unit>; 8],
    /// Taille des coordonnées (en texels) par générateur.
    ssize: [[f32; 2]; 8],
    ngen: usize,
    nchan: usize,
    nind: usize,
    iref: u32,
    iscale: [u32; 2],
    imat: [[[i32; 3]; 2]; 3],
    ishift: [i32; 3],
    any_ind: bool,
    z_on: bool,
    z_func: u32,
    z_write: bool,
    early: bool,
    ztex: (u32, u32, u32),
    pub cmode0: u32,
    pub cmode1: u32,
    fmt: u32,
    /// gauche, haut, droite, bas (exclus).
    scissor: [i32; 4],
    off: [f32; 2],
    cull: u32,
    fog: Option<Fog>,
    line: f32,
    point: f32,
    always: bool,
    simple: bool,
    zfreeze: bool,
}

struct Fog {
    kind: u32,
    ortho: bool,
    a: f32,
    b: i32,
    shift: u32,
    c: f32,
    color: [i32; 3],
    range: Option<(i32, [i32; 10])>,
}

impl DrawState {
    pub fn new(bp: &[u32; 256], regs: &[[i16; 4]; 4], konst: &[[i16; 4]; 4], cache: &mut Cache, tmem: &[u8], ram: &[u8], back: &dyn Backend) -> DrawState {
        let key = Key::new(bp);
        let n = key.n as usize;
        let always = match key.alpha {
            (a, b, 0) => a == 7 && b == 7,
            (a, b, 1) => a == 7 || b == 7,
            _ => false,
        };
        let nind = (bp[0] >> 16 & 7) as usize;
        let mut used = 0u8;
        let mut stages = Vec::new();
        for i in 0..n {
            let o = bp[0x28 + i / 2] >> (12 * (i & 1));
            let map = if o >> 6 & 1 != 0 { Some((o & 7) as u8) } else { None };
            if let Some(m) = map {
                used |= 1 << m;
            }
            stages.push(StageTex { map, coord: (o >> 3 & 7) as u8, ind: bp[0x10 + i] & 0x1F_FFFF });
        }
        for i in 0..nind.min(4) {
            used |= 1 << (bp[0x27] >> (6 * i) & 7);
        }
        let any_ind = stages.iter().any(|s| s.ind != 0) && nind > 0;
        let mut units: [Option<Unit>; 8] = Default::default();
        for (i, u) in units.iter_mut().enumerate() {
            if used >> i & 1 == 0 {
                continue;
            }
            let b = |r: usize| if i < 4 { bp[0x80 + r + i] } else { bp[0xA0 + r + i - 4] };
            let (m0, m1, im0, im1, im2, im3, tl) = (b(0), b(4), b(8), b(12), b(16), b(20), b(24));
            let (w, h, f) = ((im0 & 0x3FF) as usize + 1, (im0 >> 10 & 0x3FF) as usize + 1, im0 >> 20 & 15);
            let mip = m0 >> 5 & 3 != 0;
            let levels = if mip {
                let max = ((m1 >> 8 & 255) as usize).div_ceil(16) + 1;
                max.min((w.max(h)).ilog2() as usize + 1)
            } else {
                1
            };
            let toff = ((tl & 0x3FF) << 9) as usize & 0xF_FFFF;
            let pal = match f {
                8 => 32,
                9 => 512,
                10 => 32768,
                _ => 0,
            };
            let pal = &tmem[toff..(toff + pal).min(tmem.len())];
            let tex = if im1 >> 21 & 1 != 0 {
                let (e, o) = (((im1 & 0x7FFF) << 5) as usize, ((im2 & 0x7FFF) << 5) as usize);
                let odd = if f == 6 { Some(&tmem[o..]) } else { None };
                cache.get(i, 0xF000_0000 | e as u32, &tmem[e..], odd, w, h, f, levels, pal, tl >> 10 & 3)
            } else {
                let a = (im3 << 5) as usize & 0x01FF_FFE0;
                cache.get(i, a as u32, ram.get(a..).unwrap_or(&[]), None, w, h, f, levels, pal, tl >> 10 & 3)
            };
            *u = Some(Unit::new(tex, m0, m1));
        }
        let ssize = std::array::from_fn(|i| [((bp[0x30 + 2 * i] & 0xFFFF) + 1) as f32, ((bp[0x31 + 2 * i] & 0xFFFF) + 1) as f32]);
        let mut imat = [[[0; 3]; 2]; 3];
        let mut ishift = [0; 3];
        for k in 0..3 {
            for c in 0..3 {
                let v = bp[6 + 3 * k + c];
                let s11 = |x: u32| (x << 21) as i32 >> 21;
                imat[k][0][c] = s11(v & 0x7FF);
                imat[k][1][c] = s11(v >> 11 & 0x7FF);
                ishift[k] |= ((v >> 22 & 3) as i32) << (2 * c);
            }
        }
        let off = [((bp[0x59] & 0x3FF) << 1) as i32, ((bp[0x59] >> 10 & 0x3FF) << 1) as i32];
        let (tl, br) = (bp[0x20], bp[0x21]);
        let sc = [
            ((tl >> 12 & 0x7FF) as i32 - off[0]).max(0),
            ((tl & 0x7FF) as i32 - off[1]).max(0),
            ((br >> 12 & 0x7FF) as i32 - off[0] + 1).min(EFB_W as i32),
            ((br & 0x7FF) as i32 - off[1] + 1).min(EFB_H as i32),
        ];
        let fp = |v: u32| f32::from_bits((v >> 19 & 1) << 31 | (v >> 11 & 255) << 23 | (v & 0x7FF) << 12);
        let kind = bp[0xF1] >> 21 & 7;
        let fog = if kind == 0 {
            None
        } else {
            let c = bp[0xF2];
            let range = if bp[0xE8] >> 10 & 1 != 0 {
                let center = (bp[0xE8] & 0x3FF) as i32 - 342;
                let k: [i32; 10] = std::array::from_fn(|i| (bp[0xE9 + i / 2] >> (12 * (i & 1)) & 0xFFF) as i32);
                Some((center, k))
            } else {
                None
            };
            Some(Fog { kind, ortho: bp[0xF1] >> 20 & 1 != 0, a: fp(bp[0xEE]), b: (bp[0xEF] & 0xFF_FFFF) as i32, shift: bp[0xF0] & 31, c: fp(bp[0xF1]), color: [(c >> 16 & 255) as i32, (c >> 8 & 255) as i32, (c & 255) as i32], range })
        };
        let zm = bp[0x40];
        let f3 = bp[0xF3];
        let mut refs = [0i16; 8];
        refs[0] = (f3 & 255) as i16;
        refs[1] = (f3 >> 8 & 255) as i16;
        let ztex = (bp[0xF5] >> 2 & 3, bp[0xF5] & 3, bp[0xF4] & 0xFF_FFFF);
        let (c0, c1) = (bp[0x41], bp[0x42]);
        let fmt = bp[0x43] & 7;
        // Écriture sans mélange ni masque : chemin court.
        let simple = c0 & 3 == 0 && c0 >> 3 & 1 != 0 && c0 >> 4 & 1 != 0 && c1 >> 8 & 1 == 0 && matches!(fmt, 1);
        DrawState {
            prog: back.programs().get(&key),
            regs: *regs,
            konst: *konst,
            refs,
            stages,
            units,
            ssize,
            ngen: (bp[0] & 15).min(8) as usize,
            nchan: (bp[0] >> 4 & 7).min(2) as usize,
            nind,
            iref: bp[0x27],
            iscale: [bp[0x25], bp[0x26]],
            imat,
            ishift,
            any_ind,
            z_on: zm & 1 != 0,
            z_func: zm >> 1 & 7,
            z_write: zm & 1 != 0 && zm >> 4 & 1 != 0,
            early: bp[0x43] >> 6 & 1 != 0 && ztex.0 == 0,
            ztex,
            cmode0: c0,
            cmode1: c1,
            fmt,
            scissor: sc,
            off: [off[0] as f32, off[1] as f32],
            cull: bp[0] >> 14 & 3,
            fog,
            line: (bp[0x22] & 255) as f32 / 6.0,
            point: (bp[0x22] >> 8 & 255) as f32 / 6.0,
            always,
            simple,
            zfreeze: bp[0] >> 19 & 1 != 0,
        }
    }
}

struct Tri {
    state: u32,
    x: [i16; 2],
    y: [i16; 2],
    /// Arêtes : a, b, c au pixel (0, 0).
    e: [[i32; 3]; 3],
    planes: u32,
    ox: f32,
    oy: f32,
}

/// Lot de triangles préparés.
#[derive(Default)]
pub struct Batch {
    states: Vec<Arc<DrawState>>,
    tris: Vec<Tri>,
    planes: Vec<f32>,
    bands: Vec<Vec<u32>>,
    /// Plan de profondeur gardé (zfreeze).
    last_z: [f32; 5],
}

#[derive(Clone, Copy)]
struct Scr {
    x: f32,
    y: f32,
    z: f32,
    iw: f32,
}

impl Batch {
    pub fn len(&self) -> usize {
        self.tris.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }
    pub fn clear(&mut self) {
        self.states.clear();
        self.tris.clear();
        self.planes.clear();
        for b in &mut self.bands {
            b.clear();
        }
    }

    pub fn add(&mut self, st: &Arc<DrawState>, prim: u8, v: &[OutVertex], xf: &Xf) {
        if self.bands.is_empty() {
            self.bands = (0..BANDS).map(|_| Vec::new()).collect();
        }
        if !self.states.last().is_some_and(|s| Arc::ptr_eq(s, st)) {
            self.states.push(st.clone());
        }
        let vp: [f32; 6] = std::array::from_fn(|i| xf.f[0x101A + i]);
        let n = v.len();
        match prim {
            0 | 1 => {
                for q in v.chunks_exact(4) {
                    self.tri(st, &vp, &q[0], &q[1], &q[2], false);
                    self.tri(st, &vp, &q[0], &q[2], &q[3], false);
                }
            }
            2 => {
                for t in v.chunks_exact(3) {
                    self.tri(st, &vp, &t[0], &t[1], &t[2], false);
                }
            }
            3 => {
                for i in 2..n {
                    if i & 1 == 0 {
                        self.tri(st, &vp, &v[i - 2], &v[i - 1], &v[i], false);
                    } else {
                        self.tri(st, &vp, &v[i - 1], &v[i - 2], &v[i], false);
                    }
                }
            }
            4 => {
                for i in 2..n {
                    self.tri(st, &vp, &v[0], &v[i - 1], &v[i], false);
                }
            }
            5 => {
                for l in v.chunks_exact(2) {
                    self.line(st, &vp, &l[0], &l[1]);
                }
            }
            6 => {
                for i in 1..n {
                    self.line(st, &vp, &v[i - 1], &v[i]);
                }
            }
            _ => {
                for p in v {
                    self.point(st, &vp, p);
                }
            }
        }
    }

    /// Ligne : rectangle de la largeur demandée, perpendiculaire à l'axe dominant.
    fn line(&mut self, st: &Arc<DrawState>, vp: &[f32; 6], a: &OutVertex, b: &OutVertex) {
        if a.clip[3] <= 0.0 || b.clip[3] <= 0.0 {
            return;
        }
        let s = |v: &OutVertex| [v.clip[0] / v.clip[3] * vp[0], v.clip[1] / v.clip[3] * vp[1]];
        let (p, q) = (s(a), s(b));
        let horizontal = (q[0] - p[0]).abs() > (q[1] - p[1]).abs();
        let h = st.line / 2.0;
        let shift = |v: &OutVertex, k: f32| {
            let mut o = *v;
            if horizontal {
                o.clip[1] += k * h / vp[1] * v.clip[3];
            } else {
                o.clip[0] += k * h / vp[0] * v.clip[3];
            }
            o
        };
        let (a0, a1, b0, b1) = (shift(a, -1.0), shift(a, 1.0), shift(b, -1.0), shift(b, 1.0));
        self.tri(st, vp, &a0, &a1, &b1, true);
        self.tri(st, vp, &a0, &b1, &b0, true);
    }
    fn point(&mut self, st: &Arc<DrawState>, vp: &[f32; 6], a: &OutVertex) {
        if a.clip[3] <= 0.0 {
            return;
        }
        let h = st.point / 2.0;
        let c = |x: f32, y: f32| {
            let mut o = *a;
            o.clip[0] += x * h / vp[0] * a.clip[3];
            o.clip[1] += y * h / vp[1] * a.clip[3];
            o
        };
        let (p, q, r, s) = (c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0));
        self.tri(st, vp, &p, &q, &r, true);
        self.tri(st, vp, &p, &r, &s, true);
    }

    fn tri(&mut self, st: &Arc<DrawState>, vp: &[f32; 6], a: &OutVertex, b: &OutVertex, c: &OutVertex, both: bool) {
        // Plans : proche (z ≥ −w), lointain (z ≤ 0), bande de garde en x et y.
        let (cx, cy) = (vp[3] - st.off[0], vp[4] - st.off[1]);
        let gx = |p: &[f32; 4], s: f32, lim: f32| lim * p[3] - s * (p[0] * vp[0] + cx * p[3]);
        let gy = |p: &[f32; 4], s: f32, lim: f32| lim * p[3] - s * (p[1] * vp[1] + cy * p[3]);
        let dist = |p: &[f32; 4], k: usize| match k {
            0 => p[3] + p[2],
            1 => -p[2],
            2 => gx(p, 1.0, 1150.0),
            3 => gx(p, -1.0, 500.0),
            4 => gy(p, 1.0, 1100.0),
            5 => gy(p, -1.0, 500.0),
            _ => p[3] - 1e-6,
        };
        let code = |p: &[f32; 4]| (0..7).fold(0u32, |m, k| m | ((dist(p, k) < 0.0 || dist(p, k).is_nan()) as u32) << k);
        let (ka, kb, kc) = (code(&a.clip), code(&b.clip), code(&c.clip));
        if ka & kb & kc != 0 {
            return;
        }
        let all = ka | kb | kc;
        if all == 0 {
            return self.setup(st, vp, a, b, c, both);
        }
        let mut poly = vec![*a, *b, *c];
        for k in 0..7 {
            if all >> k & 1 == 0 && k < 2 {
                continue;
            }
            let mut out = Vec::with_capacity(poly.len() + 1);
            for i in 0..poly.len() {
                let (p, q) = (&poly[i], &poly[(i + 1) % poly.len()]);
                let (dp, dq) = (dist(&p.clip, k), dist(&q.clip, k));
                if dp >= 0.0 {
                    out.push(*p);
                }
                if (dp >= 0.0) != (dq >= 0.0) {
                    let t = dp / (dp - dq);
                    let l = |x: f32, y: f32| x + (y - x) * t;
                    let mut n = OutVertex::default();
                    for j in 0..4 {
                        n.clip[j] = l(p.clip[j], q.clip[j]);
                        n.col[0][j] = l(p.col[0][j], q.col[0][j]);
                        n.col[1][j] = l(p.col[1][j], q.col[1][j]);
                    }
                    for j in 0..8 {
                        for m in 0..3 {
                            n.tex[j][m] = l(p.tex[j][m], q.tex[j][m]);
                        }
                    }
                    out.push(n);
                }
            }
            poly = out;
            if poly.len() < 3 {
                return;
            }
        }
        for i in 2..poly.len() {
            let (p, q, r) = (poly[0], poly[i - 1], poly[i]);
            self.setup(st, vp, &p, &q, &r, both);
        }
    }

    fn setup(&mut self, st: &Arc<DrawState>, vp: &[f32; 6], a: &OutVertex, b: &OutVertex, c: &OutVertex, both: bool) {
        let scr = |v: &OutVertex| {
            let iw = 1.0 / v.clip[3];
            Scr { x: v.clip[0] * iw * vp[0] + vp[3] - st.off[0], y: v.clip[1] * iw * vp[1] + vp[4] - st.off[1], z: v.clip[2] * iw * vp[2] + vp[5], iw }
        };
        let s = [scr(a), scr(b), scr(c)];
        let fx = |v: f32| (v * 16.0).round_ties_even() as i32;
        let p: [[i32; 2]; 3] = std::array::from_fn(|i| [fx(s[i].x), fx(s[i].y)]);
        if p.iter().any(|q| q[0] < -9000 || q[0] > 19000 || q[1] < -9000 || q[1] > 19000) {
            return;
        }
        let area = (p[1][0] - p[0][0]) as i64 * (p[2][1] - p[0][1]) as i64 - (p[2][0] - p[0][0]) as i64 * (p[1][1] - p[0][1]) as i64;
        if area == 0 {
            return;
        }
        // Face avant : sens des aiguilles d'une montre à l'écran.
        let front = area > 0;
        if !both && ((st.cull & 1 != 0 && !front) || (st.cull & 2 != 0 && front)) {
            return;
        }
        let min = |k: usize| p[0][k].min(p[1][k]).min(p[2][k]);
        let max = |k: usize| p[0][k].max(p[1][k]).max(p[2][k]);
        let x0 = ((min(0) - CENTER + 15) >> 4).max(st.scissor[0]);
        let x1 = (((max(0) - CENTER) >> 4) + 1).min(st.scissor[2]);
        let y0 = ((min(1) - CENTER + 15) >> 4).max(st.scissor[1]);
        let y1 = (((max(1) - CENTER) >> 4) + 1).min(st.scissor[3]);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let order = if front { [0, 1, 2] } else { [0, 2, 1] };
        let mut e = [[0i32; 3]; 3];
        for k in 0..3 {
            let (q, r) = (p[order[k]], p[order[(k + 1) % 3]]);
            // Intérieur à droite du sens de parcours (aire positive, y vers le bas).
            let (ea, eb) = (q[1] - r[1], r[0] - q[0]);
            let top_left = ea > 0 || (ea == 0 && eb > 0);
            let at = ea as i64 * (CENTER - q[0]) as i64 + eb as i64 * (CENTER - q[1]) as i64 - (!top_left) as i64;
            // Valeurs au pixel (0, 0), pas d'un pixel.
            e[k] = [ea * 16, eb * 16, at.clamp(i32::MIN as i64, i32::MAX as i64) as i32];
        }
        // Plans d'attributs, relatifs au premier sommet.
        let (dx1, dy1) = (s[1].x - s[0].x, s[1].y - s[0].y);
        let (dx2, dy2) = (s[2].x - s[0].x, s[2].y - s[0].y);
        let det = dx1 * dy2 - dx2 * dy1;
        if det == 0.0 || !det.is_finite() {
            return;
        }
        let inv = 1.0 / det;
        let planes = self.planes.len() as u32;
        let out = &mut self.planes;
        let mut plane = |v0: f32, v1: f32, v2: f32| {
            let (p, q) = (v1 - v0, v2 - v0);
            out.extend_from_slice(&[(p * dy2 - q * dy1) * inv, (q * dx1 - p * dx2) * inv, v0]);
        };
        plane(s[0].z, s[1].z, s[2].z);
        plane(s[0].iw, s[1].iw, s[2].iw);
        for ch in 0..st.nchan {
            for j in 0..4 {
                plane(a.col[ch][j], b.col[ch][j], c.col[ch][j]);
            }
        }
        for g in 0..st.ngen {
            for j in 0..3 {
                plane(a.tex[g][j] * s[0].iw, b.tex[g][j] * s[1].iw, c.tex[g][j] * s[2].iw);
            }
        }
        let k = planes as usize;
        if st.zfreeze {
            let z = self.last_z;
            // Plan du dernier triangle dessiné sans gel.
            self.planes[k] = z[0];
            self.planes[k + 1] = z[1];
            self.planes[k + 2] = z[2] + z[0] * (s[0].x - z[3]) + z[1] * (s[0].y - z[4]);
        } else {
            self.last_z = [self.planes[k], self.planes[k + 1], self.planes[k + 2], s[0].x, s[0].y];
        }
        let id = self.tris.len() as u32;
        self.tris.push(Tri { state: self.states.len() as u32 - 1, x: [x0 as i16, x1 as i16], y: [y0 as i16, y1 as i16], e, planes, ox: s[0].x - CENTER as f32 / 16.0, oy: s[0].y - CENTER as f32 / 16.0 });
        for b in y0 as usize / BAND..=(y1 as usize - 1) / BAND {
            self.bands[b].push(id);
        }
    }
}

/// Accès partagé à l'EFB : chaque bande n'est touchée que par un fil.
struct Ptr(*mut u32, *mut u32);
unsafe impl Sync for Ptr {}
unsafe impl Send for Ptr {}

/// Travail partagé entre les fils : chacun appelle `work` jusqu'à ce qu'il ne reste rien à prendre.
trait Task: Send + Sync {
    fn work(&self);
}

struct Job {
    batch: Batch,
    efb: Ptr,
    next: AtomicUsize,
    bounds: Mutex<[u16; 4]>,
}

impl Task for Job {
    fn work(&self) {
        let batch = &self.batch;
        let mut ctx = Box::new(Ctx::new());
        let mut b = NO_BOUNDS;
        let mut last = u32::MAX;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= BANDS {
                break;
            }
            for &t in &batch.bands[i] {
                let t = &batch.tris[t as usize];
                let st = &batch.states[t.state as usize];
                if last != t.state {
                    last = t.state;
                    *ctx = Ctx::new();
                    ctx.regs = st.regs;
                    ctx.konst = st.konst;
                    ctx.refs = st.refs;
                }
                draw_tri(st, t, &batch.planes, (i * BAND) as i32, &self.efb, &mut ctx, &mut b);
            }
        }
        merge(&mut self.bounds.lock().unwrap(), &b);
    }
}

const NO_BOUNDS: [u16; 4] = [0x3FF, 0, 0x3FF, 0];
fn merge(g: &mut [u16; 4], b: &[u16; 4]) {
    for k in [0, 2] {
        g[k] = g[k].min(b[k]);
        g[k + 1] = g[k + 1].max(b[k + 1]);
    }
}

/// Boucle partagée (copies de l'EFB).
struct Par {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
}
// SAFETY : `f` reste valable jusqu'à la fin de `par`, qui attend tous les fils.
unsafe impl Send for Par {}
unsafe impl Sync for Par {}
impl Task for Par {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                break;
            }
            unsafe { (*self.f)(i) };
        }
    }
}

struct Shared {
    /// (numéro du travail, travail, fils encore occupés, arrêt).
    m: Mutex<(u64, Option<Arc<dyn Task>>, usize, bool)>,
    start: Condvar,
    done: Condvar,
}

/// Dessin logiciel.
pub struct Soft {
    efb: Efb,
    programs: Programs,
    shared: Arc<Shared>,
    threads: usize,
    /// Dessin en cours.
    job: Option<Arc<Job>>,
    bounds: [u16; 4],
}

impl Soft {
    pub fn new() -> Soft {
        let n = std::env::var("GC_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8));
        Soft::with_threads(n)
    }
    pub fn with_threads(n: usize) -> Soft {
        let shared = Arc::new(Shared { m: Mutex::new((0, None, 0, false)), start: Condvar::new(), done: Condvar::new() });
        for _ in 1..n {
            let s = shared.clone();
            std::thread::spawn(move || {
                crate::pool::worker_thread();
                let mut seen = 0;
                loop {
                    let task = {
                        let mut g = s.m.lock().unwrap();
                        while g.0 == seen && !g.3 {
                            g = s.start.wait(g).unwrap();
                        }
                        if g.3 {
                            return;
                        }
                        seen = g.0;
                        g.1.clone()
                    };
                    if let Some(t) = task {
                        t.work();
                    }
                    let mut g = s.m.lock().unwrap();
                    g.2 -= 1;
                    if g.2 == 0 {
                        s.done.notify_one();
                    }
                }
            });
        }
        Soft { efb: Efb { color: vec![0xFF00_0000; EFB_W * EFB_H], z: vec![0xFF_FFFF; EFB_W * EFB_H] }, programs: Programs::default(), shared, threads: n, job: None, bounds: NO_BOUNDS }
    }
    fn start(&self, t: Arc<dyn Task>) {
        let mut g = self.shared.m.lock().unwrap();
        g.0 += 1;
        g.1 = Some(t);
        g.2 = self.threads - 1;
        drop(g);
        self.shared.start.notify_all();
    }
    fn wait(&self) {
        let mut g = self.shared.m.lock().unwrap();
        while g.2 > 0 {
            g = self.shared.done.wait(g).unwrap();
        }
        g.1 = None;
    }
    /// Fin du dessin en cours (ce fil y participe).
    fn finish(&mut self) {
        if let Some(j) = self.job.take() {
            j.work();
            self.wait();
            merge(&mut self.bounds, &j.bounds.lock().unwrap());
        }
    }
}
impl Drop for Soft {
    fn drop(&mut self) {
        self.finish();
        self.shared.m.lock().unwrap().3 = true;
        self.shared.start.notify_all();
    }
}

impl Backend for Soft {
    fn draw(&mut self, b: &mut Batch) {
        self.finish();
        let last_z = b.last_z;
        let batch = std::mem::take(b);
        b.last_z = last_z;
        let small = batch.len() <= 8;
        let job = Arc::new(Job { batch, efb: Ptr(self.efb.color.as_mut_ptr(), self.efb.z.as_mut_ptr()), next: AtomicUsize::new(0), bounds: Mutex::new(NO_BOUNDS) });
        if self.threads == 1 || small {
            job.work();
            merge(&mut self.bounds, &job.bounds.lock().unwrap());
        } else {
            self.start(job.clone());
            self.job = Some(job);
        }
    }
    fn idle(&self) -> bool {
        self.job.is_none() || self.shared.m.lock().unwrap().2 == 0
    }
    fn sync(&mut self) -> [u16; 4] {
        self.finish();
        std::mem::replace(&mut self.bounds, NO_BOUNDS)
    }
    fn efb(&mut self) -> &mut Efb {
        self.finish();
        &mut self.efb
    }
    fn par(&mut self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        self.finish();
        // SAFETY : la durée de vie est étendue, mais tous les fils ont fini avant le retour.
        let f: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let t = Arc::new(Par { f, n, next: AtomicUsize::new(0) });
        let many = self.threads > 1 && n > 1;
        if many {
            self.start(t.clone());
        }
        t.work();
        if many {
            self.wait();
        }
    }
    fn programs(&self) -> &Programs {
        &self.programs
    }
}

const DX: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0];
const DY: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

/// Valeur d'un plan sur les huit pixels.
#[inline(always)]
fn eval(p: &[f32], x: f32, y: f32) -> [f32; 8] {
    let (a, b) = (p[0], p[1]);
    let c = p[2] + a * x + b * y;
    std::array::from_fn(|i| c + a * DX[i] + b * DY[i])
}

fn z_test(f: u32, z: i32, old: i32) -> bool {
    match f {
        0 => false,
        1 => z < old,
        2 => z == old,
        3 => z <= old,
        4 => z > old,
        5 => z != old,
        6 => z >= old,
        _ => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tri(st: &DrawState, t: &Tri, planes: &[f32], band: i32, efb: &Ptr, ctx: &mut Ctx, bounds: &mut [u16; 4]) {
    let (y0, y1) = ((t.y[0] as i32).max(band), (t.y[1] as i32).min(band + BAND as i32));
    let (x0, x1) = (t.x[0] as i32, t.x[1] as i32);
    let pl = &planes[t.planes as usize..];
    let mut by = y0 & !1;
    while by < y1 {
        // Étendue en x utile sur ces deux lignes (avec une marge d'un pixel).
        let (mut lo, mut hi) = (x0, x1);
        for e in &t.e {
            let (a, b, c) = (e[0], e[1], e[2] as i64);
            // Meilleur des deux lignes.
            let r = c + (b as i64 * by as i64).max(b as i64 * (by as i64 + 1));
            if a > 0 {
                // a x + r ≥ 0
                let v = (-r).div_euclid(a as i64) - 1;
                lo = lo.max(v.clamp(-4096, 4096) as i32);
            } else if a < 0 {
                let v = r.div_euclid(-(a as i64)) + 2;
                hi = hi.min(v.clamp(-4096, 4096) as i32);
            } else if r < 0 {
                hi = lo;
            }
        }
        let mut bx = lo & !3;
        while bx < hi {
            let mut m = 0xFFu32;
            for e in &t.e {
                let c = e[2].wrapping_add(e[0].wrapping_mul(bx)).wrapping_add(e[1].wrapping_mul(by));
                let mut k = 0;
                for i in 0..8 {
                    let v = c.wrapping_add(e[0].wrapping_mul((i & 3) as i32)).wrapping_add(e[1].wrapping_mul((i >> 2) as i32));
                    k |= ((v >= 0) as u32) << i;
                }
                m &= k;
            }
            // Bords : découpe et bande.
            if bx < x0 {
                m &= 0x11 * (0xF << (x0 - bx) & 0xF);
            }
            if bx + 4 > x1 {
                m &= 0x11 * (0xF >> (bx + 4 - x1).min(4));
            }
            if by < y0 {
                m &= 0xF0;
            }
            if by + 2 > y1 {
                m &= 0x0F;
            }
            if m != 0 {
                block(st, pl, bx, by, bx as f32 - t.ox, by as f32 - t.oy, m, efb, ctx, bounds);
            }
            bx += 4;
        }
        by += 2;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn block(st: &DrawState, pl: &[f32], bx: i32, by: i32, x: f32, y: f32, mut m: u32, efb: &Ptr, ctx: &mut Ctx, bounds: &mut [u16; 4]) {
    let at = by as usize * EFB_W + bx as usize;
    let pos = |i: usize| at + (i & 3) + (i >> 2) * EFB_W;
    let zf = eval(pl, x, y);
    let mut z: [i32; 8] = std::array::from_fn(|i| zf[i].clamp(0.0, 16777215.0) as i32);
    // SAFETY : pixels de la bande de ce fil, dans l'EFB (découpe).
    let zp = |i: usize| unsafe { efb.1.add(pos(i)) };
    let depth = |m: &mut u32, z: &[i32; 8]| {
        for i in 0..8 {
            if *m >> i & 1 == 0 {
                continue;
            }
            let p = zp(i);
            let old = unsafe { *p } as i32;
            if !z_test(st.z_func, z[i], old) {
                *m &= !(1 << i);
            } else if st.z_write {
                unsafe { *p = z[i] as u32 };
            }
        }
    };
    let early = st.z_on && st.early;
    if early {
        depth(&mut m, &z);
        if m == 0 {
            return;
        }
    }
    // Rejet anticipé sans écriture (le test complet vient plus tard).
    else if st.z_on && st.ztex.0 == 0 {
        for i in 0..8 {
            if m >> i & 1 != 0 && !z_test(st.z_func, z[i], unsafe { *zp(i) } as i32) {
                m &= !(1 << i);
            }
        }
        if m == 0 {
            return;
        }
    }
    let mut p = 6;
    for c in 0..st.nchan {
        for j in 0..4 {
            let v = eval(&pl[p..], x, y);
            let o = &mut ctx.ras[c][j];
            for i in 0..8 {
                o[i] = (v[i].clamp(0.0, 255.0) + 0.5) as i16;
            }
            p += 3;
        }
    }
    let mut s = [[0i32; 8]; 8];
    let mut t = [[0i32; 8]; 8];
    for g in 0..st.ngen {
        let (u, v, q) = (eval(&pl[p..], x, y), eval(&pl[p + 3..], x, y), eval(&pl[p + 6..], x, y));
        let (ks, kt) = (st.ssize[g][0] * 128.0, st.ssize[g][1] * 128.0);
        for i in 0..8 {
            let w = 1.0 / q[i];
            s[g][i] = fix(u[i] * w * ks);
            t[g][i] = fix(v[i] * w * kt);
        }
        p += 9;
    }
    if st.any_ind {
        indirect(st, &s, &t, m as u8, ctx);
    } else {
        for (i, sg) in st.stages.iter().enumerate() {
            match sg.map.and_then(|u| st.units[u as usize].as_ref()) {
                Some(u) => {
                    let c = (sg.coord as usize).min(st.ngen.saturating_sub(1));
                    u.sample(&s[c], &t[c], m as u8, &mut ctx.tex[i]);
                }
                None => ctx.tex[i] = [[255; 8]; 4],
            }
        }
    }
    st.prog.run(ctx);
    if !st.always {
        for i in 0..8 {
            if ctx.pass[i] == 0 {
                m &= !(1 << i);
            }
        }
        if m == 0 {
            return;
        }
    }
    if st.ztex.0 != 0 {
        // Profondeur tirée de la dernière texture.
        let l = &ctx.tex[st.stages.len() - 1];
        for i in 0..8 {
            let v = match st.ztex.1 {
                0 => l[3][i] as i32,
                1 => (l[3][i] as i32) << 8 | l[0][i] as i32,
                _ => (l[0][i] as i32) << 16 | (l[1][i] as i32) << 8 | l[2][i] as i32,
            };
            let v = v + st.ztex.2 as i32 + if st.ztex.0 == 1 { z[i] } else { 0 };
            z[i] = v & 0xFF_FFFF;
        }
    }
    if let Some(f) = &st.fog {
        fog(f, bx, &z, ctx);
    }
    if st.z_on && !early {
        depth(&mut m, &z);
        if m == 0 {
            return;
        }
    }
    let cols = (m | m >> 4) & 15;
    bounds[0] = bounds[0].min(bx as u16 + cols.trailing_zeros() as u16);
    bounds[1] = bounds[1].max(bx as u16 + 31 - cols.leading_zeros() as u16);
    bounds[2] = bounds[2].min(by as u16 + (m & 15 == 0) as u16);
    bounds[3] = bounds[3].max(by as u16 + (m & 0xF0 != 0) as u16);
    for i in 0..8 {
        if m >> i & 1 == 0 {
            continue;
        }
        let d = unsafe { &mut *efb.0.add(pos(i)) };
        let c = [ctx.out[0][i] as u32, ctx.out[1][i] as u32, ctx.out[2][i] as u32, ctx.out[3][i] as u32];
        if st.simple {
            *d = quant(1, c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24);
        } else {
            *d = blend(st, c, *d);
        }
    }
}

#[inline(always)]
fn fix(v: f32) -> i32 {
    // Conversion bornée, NaN → 0 (identique sur toutes les architectures).
    v as i32
}

/// Précision du format de pixels de l'EFB.
#[inline(always)]
pub fn quant(fmt: u32, c: u32) -> u32 {
    match fmt {
        1 => c & 0xFCFC_FCFC | c >> 6 & 0x0303_0303,
        2 => {
            let (r, g, b) = (c & 0xF8, c >> 8 & 0xFC, c >> 16 & 0xF8);
            r | r >> 5 | (g | g >> 6) << 8 | (b | b >> 5) << 16 | 0xFF00_0000
        }
        _ => c | 0xFF00_0000,
    }
}

fn blend(st: &DrawState, s: [u32; 4], d: u32) -> u32 {
    let c0 = st.cmode0;
    let dc = [d & 255, d >> 8 & 255, d >> 16 & 255, d >> 24];
    let mut o = s;
    // Alpha constant écrit (l'alpha calculé sert au mélange).
    let dst_alpha = if st.cmode1 >> 8 & 1 != 0 && st.fmt == 1 { Some(st.cmode1 & 255) } else { None };
    if c0 & 1 != 0 && c0 >> 11 & 1 != 0 {
        // Soustraction : destination moins source.
        for j in 0..4 {
            o[j] = dc[j].saturating_sub(s[j]);
        }
    } else if c0 & 1 != 0 {
        let fac = |k: u32, src: bool, j: usize| -> u32 {
            let v = match k {
                0 => 0,
                1 => 255,
                2 | 3 => {
                    let v = if src { dc[j] } else { s[j] };
                    if k == 3 {
                        255 - v
                    } else {
                        v
                    }
                }
                4 => s[3],
                5 => 255 - s[3],
                6 => dc[3],
                _ => 255 - dc[3],
            };
            v + (v >> 7)
        };
        let (ks, kd) = (c0 >> 8 & 7, c0 >> 5 & 7);
        for j in 0..4 {
            o[j] = ((s[j] * fac(ks, true, j) + dc[j] * fac(kd, false, j)) >> 8).min(255);
        }
    } else if c0 & 2 != 0 {
        for j in 0..4 {
            let (a, b) = (s[j], dc[j]);
            o[j] = match c0 >> 12 & 15 {
                0 => 0,
                1 => a & b,
                2 => a & !b,
                3 => a,
                4 => !a & b,
                5 => b,
                6 => a ^ b,
                7 => a | b,
                8 => !(a | b),
                9 => !(a ^ b),
                10 => !b,
                11 => a | !b,
                12 => !a,
                13 => !a | b,
                14 => !(a & b),
                _ => 255,
            } & 255;
        }
    }
    if let Some(a) = dst_alpha {
        o[3] = a;
    }
    let mut v = quant(st.fmt, o[0] | o[1] << 8 | o[2] << 16 | o[3] << 24);
    if c0 >> 3 & 1 == 0 {
        v = v & 0xFF00_0000 | d & 0xFF_FFFF;
    }
    if c0 >> 4 & 1 == 0 && st.fmt == 1 {
        v = v & 0xFF_FFFF | d & 0xFF00_0000;
    }
    v
}

/// 2^−x, x de 0 à 8 (série : même résultat partout).
fn exp2m(x: f32) -> f32 {
    let n = x as i32;
    let f = (x - n as f32) * -std::f32::consts::LN_2;
    let p = 1.0 + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f * (1.0 / 120.0)))));
    p * f32::from_bits(((127 - n) as u32) << 23)
}

fn fog(f: &Fog, bx: i32, z: &[i32; 8], ctx: &mut Ctx) {
    for i in 0..8 {
        let mut ze = if f.ortho {
            f.a * (z[i] as f32 / 16777215.0)
        } else {
            let d = f.b - (z[i] >> f.shift.min(24));
            f.a * 16777215.0 / d as f32
        };
        if let Some((center, k)) = &f.range {
            // Correction selon la distance au centre de l'écran.
            let off = ((bx + (i & 3) as i32 - center).abs() as f32) * 9.0 / 320.0;
            let n = (off as i32).clamp(0, 8) as usize;
            let t = off - n as f32;
            let (a, b) = (k[n] as f32 / 256.0, k[n + 1] as f32 / 256.0);
            ze *= a + (b - a) * t.min(1.0);
        }
        let ze = (ze - f.c).clamp(0.0, 1.0);
        let ze = if ze.is_nan() { 1.0 } else { ze };
        let v = match f.kind {
            4 => 1.0 - exp2m(8.0 * ze),
            5 => 1.0 - exp2m(8.0 * ze * ze),
            6 => exp2m(8.0 * (1.0 - ze)),
            7 => exp2m(8.0 * (1.0 - ze) * (1.0 - ze)),
            _ => ze,
        };
        let k = (v * 256.0) as i32;
        for j in 0..3 {
            ctx.out[j][i] = ((ctx.out[j][i] as i32 * (256 - k) + f.color[j] * k) >> 8) as i16;
        }
    }
}

/// Lecture des textures avec étages indirects.
fn indirect(st: &DrawState, s: &[[i32; 8]; 8], t: &[[i32; 8]; 8], m: u8, ctx: &mut Ctx) {
    let mut ind = [[[0i16; 8]; 4]; 4];
    for k in 0..st.nind.min(4) {
        let r = st.iref >> (6 * k);
        let (map, c) = ((r & 7) as usize, ((r >> 3 & 7) as usize).min(st.ngen.saturating_sub(1)));
        let sc = st.iscale[k >> 1] >> (8 * (k & 1));
        if let Some(u) = &st.units[map] {
            let a = s[c].map(|v| v >> (sc & 15));
            let b = t[c].map(|v| v >> (sc >> 4 & 15));
            u.sample(&a, &b, m, &mut ind[k]);
        }
    }
    // Coordonnées de l'étage précédent (pour l'accumulation).
    let (mut ps, mut pt) = ([0i32; 8], [0i32; 8]);
    for (i, sg) in st.stages.iter().enumerate() {
        let c = (sg.coord as usize).min(st.ngen.saturating_sub(1));
        let (bs, bt) = (&s[c], &t[c]);
        let x = sg.ind;
        let wrapf = |v: i32, w: u32| match w {
            0 => v,
            1 => v & (256 * 128 - 1),
            2 => v & (128 * 128 - 1),
            3 => v & (64 * 128 - 1),
            4 => v & (32 * 128 - 1),
            5 => v & (16 * 128 - 1),
            _ => 0,
        };
        let (mut us, mut ut): ([i32; 8], [i32; 8]);
        if x == 0 {
            us = *bs;
            ut = *bt;
        } else {
            let src = &ind[(x & 3) as usize];
            let (fmt, bias, bsel, mid, sw, tw, _lod, fb) = (x >> 2 & 3, x >> 4 & 7, x >> 7 & 3, x >> 9 & 15, x >> 13 & 7, x >> 16 & 7, x >> 19 & 1, x >> 20 & 1);
            us = [0; 8];
            ut = [0; 8];
            for l in 0..8 {
                // Composantes : S = alpha, T = bleu, U = vert de la texture indirecte.
                let raw = [src[3][l] as i32, src[2][l] as i32, src[1][l] as i32];
                let bits = [8, 5, 4, 3][fmt as usize];
                let mut v: [i32; 3] = raw.map(|r| r & ((1 << bits) - 1));
                let b = if fmt == 0 { -128 } else { 1 };
                for (j, e) in v.iter_mut().enumerate() {
                    if bias >> j & 1 != 0 {
                        *e += b;
                    }
                }
                if bsel != 0 {
                    let r = raw[bsel as usize - 1];
                    ctx.bump[i][l] = (match fmt {
                        0 => r & 0xF8,
                        1 => r & 0xE0,
                        2 => r & 0xF0,
                        _ => r & 0xF8,
                    }) as i16;
                } else {
                    ctx.bump[i][l] = 0;
                }
                let (mut os, mut ot) = (0i32, 0i32);
                if mid & 3 != 0 {
                    let k = (mid & 3) as usize - 1;
                    let sh = 17 - st.ishift[k];
                    match mid >> 2 & 3 {
                        0 => {
                            // Matrice en 1.10, résultat en 1/128 de texel.
                            let mt = &st.imat[k];
                            os = (mt[0][0] * v[0] + mt[0][1] * v[1] + mt[0][2] * v[2]) >> 3;
                            ot = (mt[1][0] * v[0] + mt[1][1] * v[1] + mt[1][2] * v[2]) >> 3;
                        }
                        n => {
                            let f = v[n as usize - 1 & 1];
                            os = bs[l].wrapping_mul(f) / 256;
                            ot = bt[l].wrapping_mul(f) / 256;
                        }
                    }
                    let sc = |x: i32| if sh >= 0 { x >> sh } else { x << -sh };
                    os = sc(os);
                    ot = sc(ot);
                }
                let (mut a, mut e) = (wrapf(bs[l], sw).wrapping_add(os), wrapf(bt[l], tw).wrapping_add(ot));
                if fb != 0 {
                    a = a.wrapping_add(ps[l]);
                    e = e.wrapping_add(pt[l]);
                }
                us[l] = a;
                ut[l] = e;
            }
        }
        ps = us;
        pt = ut;
        match sg.map.and_then(|u| st.units[u as usize].as_ref()) {
            Some(u) => u.sample(&us, &ut, m, &mut ctx.tex[i]),
            None => ctx.tex[i] = [[255; 8]; 4],
        }
    }
}
