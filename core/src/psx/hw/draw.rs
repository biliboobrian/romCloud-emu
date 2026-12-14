//! Commandes du GP0 → primitives du nuanceur : même préparation que raster.rs (tri des sommets, dégradés
//! en 12.12, découpe), rangées par tuiles de 8 × 8 pixels. Zones lues (textures, palettes, sources de
//! copie) et écrites notées par tuile : un fil du nuanceur ne lit jamais un pixel qu'une primitive de la
//! même suite écrit (la suite part avant), et une primitive qui lit ce qu'elle écrit est dessinée en logiciel.

use super::super::raster::{sext11, Raster, Vert};
use super::GpuRaster;

/// Mots d'une primitive (voir shader.wgsl).
pub const PW: usize = 24;
/// Tuiles de 8 × 8 pixels de la console.
const TW: usize = 128;
const TH: usize = 64;

const TRI: u32 = 0;
const RECT: u32 = 1;
const LINE: u32 = 2;
const FILL: u32 = 3;
const COPY: u32 = 4;
const DATA: u32 = 5;

// Drapeaux (mot 1, bits 19-31).
const F_SEMI: u32 = 1;
const F_TEX: u32 = 8;
const F_RAW: u32 = 0x40;
const F_SHADE: u32 = 0x80;
const F_DITHER: u32 = 0x100;
const F_SET: u32 = 0x200;
const F_CHECK: u32 = 0x400;

/// Rectangle de la VRAM (x, y, largeur, hauteur) qui peut boucler à 1024 × 512.
pub type Wrap = (u32, u32, u32, u32);
/// Rectangle sans boucle, bornes comprises.
type Rect = (i32, i32, i32, i32);

/// Morceaux sans boucle d'un rectangle.
fn pieces(r: Wrap) -> ([Rect; 4], usize) {
    let (x, y, w, h) = (r.0 as i32 & 1023, r.1 as i32 & 511, (r.2 as i32).min(1024), (r.3 as i32).min(512));
    let mut out = [(0, 0, 0, 0); 4];
    let mut n = 0;
    if w <= 0 || h <= 0 {
        return (out, 0);
    }
    let xs = if x + w > 1024 { [(x, 1023), (0, x + w - 1025)] } else { [(x, x + w - 1), (0, -1)] };
    let ys = if y + h > 512 { [(y, 511), (0, y + h - 513)] } else { [(y, y + h - 1), (0, -1)] };
    for (y0, y1) in ys {
        for (x0, x1) in xs {
            if x1 >= x0 && y1 >= y0 {
                out[n] = (x0, y0, x1, y1);
                n += 1;
            }
        }
    }
    (out, n)
}

fn overlap(a: Wrap, b: Wrap) -> bool {
    let (pa, na) = pieces(a);
    let (pb, nb) = pieces(b);
    pa[..na].iter().any(|p| pb[..nb].iter().any(|q| p.0 <= q.2 && q.0 <= p.2 && p.1 <= q.3 && q.1 <= p.3))
}

fn cols(x0: i32, x1: i32) -> u128 {
    (!0u128 >> (127 - (x1 >> 3))) & (!0u128 << (x0 >> 3))
}

/// Primitives en attente d'envoi.
pub struct Seg {
    pub prims: Vec<u32>,
    pub data: Vec<u32>,
    pub tiles: Vec<Vec<u32>>,
    pub active: Vec<u16>,
    on: Vec<bool>,
    /// Tuiles écrites et lues par la suite (un bit par tuile, une ligne par mot).
    wr: [u128; TH],
    rd: [u128; TH],
}

impl Seg {
    pub fn new() -> Seg {
        Seg { prims: Vec::new(), data: Vec::new(), tiles: (0..TW * TH).map(|_| Vec::new()).collect(), active: Vec::new(), on: vec![false; TW * TH], wr: [0; TH], rd: [0; TH] }
    }
    pub fn clear(&mut self) {
        for &t in &self.active {
            self.tiles[t as usize].clear();
            self.on[t as usize] = false;
        }
        self.active.clear();
        self.prims.clear();
        self.data.clear();
        self.wr = [0; TH];
        self.rd = [0; TH];
    }
    fn hit(m: &[u128; TH], r: Wrap) -> bool {
        let (p, n) = pieces(r);
        p[..n].iter().any(|q| {
            let c = cols(q.0, q.2);
            m[(q.1 >> 3) as usize..=(q.3 >> 3) as usize].iter().any(|v| v & c != 0)
        })
    }
    fn mark(m: &mut [u128; TH], r: Wrap) {
        let (p, n) = pieces(r);
        for q in &p[..n] {
            let c = cols(q.0, q.2);
            m[(q.1 >> 3) as usize..=(q.3 >> 3) as usize].iter_mut().for_each(|v| *v |= c);
        }
    }
    fn add(&mut self, t: usize, idx: u32) {
        if !self.on[t] {
            self.on[t] = true;
            self.active.push(t as u16);
        }
        self.tiles[t].push(idx);
    }
}

/// Triangle prêt : zone découpée, sommets (sens des aiguilles d'une montre à l'écran), dégradés.
struct Tri {
    rect: Rect,
    v: [(i32, i32); 3],
    g: [u32; 15],
}

/// Réglages communs d'un polygone ou rectangle : drapeaux et mots 5 à 7.
#[derive(Clone, Copy)]
struct Shade {
    fl: u32,
    flat: u32,
    t6: u32,
    win: u32,
}

impl GpuRaster {
    /// Commande complète du GP0 (comme `Raster::exec`).
    pub fn exec(&mut self, r: &mut Raster, w: &[u32]) {
        self.close_upload(r);
        match w[0] >> 24 {
            0x02 => self.fill(r, w),
            0x20..=0x3F => self.polygon(r, w),
            0x40..=0x5F => self.lines(r, w),
            0x60..=0x7F => self.rect(r, w),
            0x80..=0x9F => self.copy(r, w),
            // Début de transfert et réglages : état seulement.
            _ => r.exec(w),
        }
        if self.seg.prims.len() > 40_000 * PW || self.seg.data.len() > 1 << 20 {
            self.flush(r);
        }
    }

    /// Données du transfert en cours (comme `Raster::upload`) : gardées jusqu'à la commande suivante.
    pub fn upload(&mut self, r: &mut Raster, d: &[u32]) {
        let t = r.xfer;
        let total = t.w * t.h;
        let n = ((d.len() * 2) as u32).min(total.saturating_sub(t.at));
        if n == 0 {
            return;
        }
        if self.pend.is_none() {
            let rect = (t.x, t.y, t.w, t.h);
            if Seg::hit(&self.seg.rd, rect) {
                self.flush(r);
            }
            self.pend = Some((t.at, self.seg.data.len() as u32 * 2));
        }
        self.seg.data.extend_from_slice(&d[..n.div_ceil(2) as usize]);
        r.xfer.at += n;
        if r.xfer.at == total {
            self.close_upload(r);
        }
    }

    /// Données reçues depuis la dernière primitive : une primitive pour le tout.
    pub fn close_upload(&mut self, r: &Raster) {
        let Some((first, off)) = self.pend.take() else { return };
        let t = r.xfer;
        let last = t.at;
        let (row0, row1) = (first / t.w, (last - 1) / t.w);
        let (cx0, cw) = if row0 == row1 { (first % t.w, last - first) } else { (0, t.w) };
        let rect = ((t.x + cx0) & 1023, (t.y + row0) & 511, cw, row1 - row0 + 1);
        let fl = Self::mask_flags(r);
        let full = !r.check_mask && first % t.w == 0 && last % t.w == 0;
        Seg::mark(&mut self.seg.wr, rect);
        self.emit(DATA, rect, fl, &[first, last, off, t.x & 1023 | (t.y & 511) << 10, t.w], full, None);
        self.st.uploads += 1;
    }

    /// Primitive posée dans la suite et dans les tuiles de `rect`. `kill` : elle recouvre tout pixel de sa
    /// zone, ce qui précède dans une tuile entièrement couverte ne sert plus.
    fn emit(&mut self, kind: u32, rect: Wrap, fl: u32, words: &[u32], kill: bool, tri: Option<&[(i32, i32); 3]>) {
        let idx = (self.seg.prims.len() / PW) as u32;
        let p = &mut self.seg.prims;
        p.push(rect.0 | rect.1 << 10 | kind << 19);
        p.push((rect.2 - 1) | (rect.3 - 1) << 10 | fl << 19);
        p.extend_from_slice(words);
        p.resize((idx as usize + 1) * PW, 0);
        self.st.prims += 1;
        let (pc, n) = pieces(rect);
        for q in &pc[..n] {
            for ty in q.1 >> 3..=q.3 >> 3 {
                for tx in q.0 >> 3..=q.2 >> 3 {
                    if let Some(v) = tri {
                        // Tuile entièrement dehors d'un bord : coin le plus favorable négatif.
                        let out = (0..3).any(|i| {
                            let (a, b) = (v[i], v[(i + 1) % 3]);
                            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                            let px = if dy > 0 { tx * 8 } else { tx * 8 + 8 };
                            let py = if dx > 0 { ty * 8 + 8 } else { ty * 8 };
                            dx * (py - a.1) - dy * (px - a.0) < 0
                        });
                        if out {
                            continue;
                        }
                    }
                    let t = ty as usize * TW + tx as usize;
                    if kill && q.0 <= tx * 8 && q.2 >= tx * 8 + 7 && q.1 <= ty * 8 && q.3 >= ty * 8 + 7 {
                        self.seg.tiles[t].clear();
                    }
                    self.seg.add(t, idx);
                }
            }
        }
    }

    /// Avant une primitive qui lit `reads` et écrit `write` : la suite part si elle a écrit ce qui est lu
    /// ou lu ce qui est écrit. Faux si la primitive lit ce qu'elle écrit (à dessiner en logiciel).
    fn claim(&mut self, r: &Raster, reads: &[Wrap], write: Wrap) -> bool {
        if reads.iter().any(|&q| overlap(q, write)) {
            return false;
        }
        if Seg::hit(&self.seg.rd, write) || reads.iter().any(|&q| Seg::hit(&self.seg.wr, q)) {
            self.flush(r);
        }
        Seg::mark(&mut self.seg.wr, write);
        for &q in reads {
            Seg::mark(&mut self.seg.rd, q);
        }
        true
    }

    /// Commande dessinée par raster.rs sur la VRAM ramenée, zone `rect` renvoyée.
    fn fallback(&mut self, r: &mut Raster, w: &[u32], rect: Wrap) {
        if self.verbose {
            super::log(&format!("[psx] en logiciel : {} (page {:04x}, zone {rect:?})", w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "), r.page));
        }
        self.flush(r);
        self.download(r, 0, 0, 1024, 512);
        r.clut_key = u32::MAX;
        r.exec(w);
        let off = self.seg.data.len() as u32 * 2;
        let n = rect.2 * rect.3;
        let mut px = Vec::with_capacity(n as usize + 1);
        for j in 0..rect.3 {
            for i in 0..rect.2 {
                px.push(r.vram[((((rect.1 + j) & 511) << 10) | ((rect.0 + i) & 1023)) as usize]);
            }
        }
        if n & 1 != 0 {
            px.push(0);
        }
        self.seg.data.extend_from_slice(bytemuck::cast_slice(&px));
        Seg::mark(&mut self.seg.wr, rect);
        self.emit(DATA, rect, 0, &[0, n, off, rect.0 | rect.1 << 10, rect.2], true, None);
        self.st.fallbacks += 1;
    }

    fn skip_flag(r: &Raster) -> u32 {
        if r.skip >= 0 {
            0x1000 | (r.skip as u32 & 1) << 11
        } else {
            0
        }
    }
    fn mask_flags(r: &Raster) -> u32 {
        (if r.set_mask != 0 { F_SET } else { 0 }) | if r.check_mask { F_CHECK } else { 0 }
    }

    fn fill(&mut self, r: &mut Raster, w: &[u32]) {
        let c = w[0];
        let v = (c >> 3 & 31) | (c >> 11 & 31) << 5 | (c >> 19 & 31) << 10;
        let rect = (w[1] & 0x3F0, w[1] >> 16 & 511, ((w[2] & 0x3FF) + 15) & !15, w[2] >> 16 & 511);
        if rect.2 == 0 || rect.3 == 0 {
            return;
        }
        self.claim(r, &[], rect);
        self.emit(FILL, rect, Self::skip_flag(r), &[v], r.skip < 0, None);
    }

    fn copy(&mut self, r: &mut Raster, w: &[u32]) {
        let (ww, h) = (((w[3] & 0xFFFF).wrapping_sub(1) & 1023) + 1, ((w[3] >> 16).wrapping_sub(1) & 511) + 1);
        let src = (w[1] & 1023, w[1] >> 16 & 511, ww, h);
        let dst = (w[2] & 1023, w[2] >> 16 & 511, ww, h);
        if (src.0, src.1) == (dst.0, dst.1) {
            // Sur place (pose ou essai du bit de masque) : chaque pixel ne lit que lui-même.
            self.claim(r, &[], dst);
            self.emit(COPY, dst, Self::mask_flags(r) | F_SEMI, &[0], false, None);
            return;
        }
        if !self.claim(r, &[src], dst) {
            // Source et destination se recouvrent : ordre de recopie de la console, en logiciel.
            self.fallback(r, w, dst);
            return;
        }
        self.emit(COPY, dst, Self::mask_flags(r), &[src.0 | src.1 << 10], !r.check_mask, None);
    }

    /// Zones lues par une primitive texturée : texels (coordonnées u, v comprises) et palette.
    fn tex_reads(r: &Raster, page: u32, clut: u32, mut u: (u32, u32), mut v: (u32, u32)) -> ([Wrap; 2], usize) {
        if r.win_mask != (0, 0) {
            (u, v) = ((0, 255), (0, 255));
        }
        let mode = page >> 7 & 3;
        let sh = [2, 1, 0, 0][mode as usize];
        let (x0, x1) = (u.0 >> sh, u.1 >> sh);
        let tex = ((page & 15) * 64 + x0, (page >> 4 & 1) * 256 + v.0, x1 - x0 + 1, v.1 - v.0 + 1);
        let pal = ((clut & 63) * 16, clut >> 6 & 511, if mode == 0 { 16 } else { 256 }, 1);
        ([tex, pal], if mode < 2 { 2 } else { 1 })
    }

    fn shade(r: &Raster, page: u32, clut: u32, color: u32, textured: bool, semi: bool, raw: bool, shaded: bool, dither: bool) -> Shade {
        let mut fl = Self::mask_flags(r) | Self::skip_flag(r);
        if semi {
            fl |= F_SEMI | (page >> 5 & 3) << 1;
        }
        if textured {
            fl |= F_TEX | (page >> 7 & 3).min(2) << 4;
            if raw {
                fl |= F_RAW;
            }
        }
        if shaded && !(textured && raw) {
            fl |= F_SHADE;
        }
        if dither {
            fl |= F_DITHER;
        }
        let (am, om) = ((!r.win_mask.0 & 255, !r.win_mask.1 & 255), (r.win_off.0 & r.win_mask.0, r.win_off.1 & r.win_mask.1));
        Shade { fl, flat: color & 0xFF_FFFF, t6: page & 0x1F | clut << 5, win: am.0 | om.0 << 8 | am.1 << 16 | om.1 << 24 }
    }

    fn polygon(&mut self, r: &mut Raster, w: &[u32]) {
        let op = w[0] >> 24;
        let (quad, shaded, textured, semi) = (op & 8 != 0, op & 16 != 0, op & 4 != 0, op & 2 != 0);
        let raw = textured && op & 1 != 0;
        let n = if quad { 4 } else { 3 };
        let mut v = [Vert::default(); 4];
        let mut i = 0;
        let mut clut = 0;
        let mut page = r.page;
        for (k, p) in v[..n].iter_mut().enumerate() {
            p.c = w[0] & 0xFF_FFFF;
            if shaded && k > 0 {
                p.c = w[i] & 0xFF_FFFF;
            }
            if shaded || k == 0 {
                i += 1;
            }
            (p.x, p.y) = r.vertex(w[i]);
            i += 1;
            if textured {
                p.u = w[i] & 255;
                p.v = w[i] >> 8 & 255;
                match k {
                    0 => clut = w[i] >> 16 & 0x7FFF,
                    1 => page = page & !0x9FF | w[i] >> 16 & 0x9FF,
                    _ => {}
                }
                i += 1;
            }
        }
        let dither = page & 0x200 != 0 && (shaded || (textured && !raw));
        let grad = shaded && !raw;
        let tris = [Self::tri(r, v[0], v[1], v[2], grad, textured), if quad { Self::tri(r, v[1], v[2], v[3], grad, textured) } else { None }];
        let mut rect: Option<Rect> = None;
        for t in tris.iter().flatten() {
            let q = t.rect;
            rect = Some(rect.map_or(q, |a| (a.0.min(q.0), a.1.min(q.1), a.2.max(q.2), a.3.max(q.3))));
        }
        let Some(b) = rect else {
            r.page = page;
            return;
        };
        let write = (b.0 as u32, b.1 as u32, (b.2 - b.0 + 1) as u32, (b.3 - b.1 + 1) as u32);
        let (reads, nr) = if textured {
            let us = v[..n].iter().map(|p| p.u);
            let vs = v[..n].iter().map(|p| p.v);
            // Une unité de marge : arrondis des dégradés.
            let u = (us.clone().min().unwrap().saturating_sub(1), (us.max().unwrap() + 1).min(255));
            let vv = (vs.clone().min().unwrap().saturating_sub(1), (vs.max().unwrap() + 1).min(255));
            Self::tex_reads(r, page, clut, u, vv)
        } else {
            ([(0, 0, 0, 0); 2], 0)
        };
        if !self.claim(r, &reads[..nr], write) {
            self.fallback(r, w, write);
            return;
        }
        r.page = page;
        let s = Self::shade(r, page, clut, w[0], textured, semi, raw, shaded, dither);
        for t in tris.iter().flatten() {
            let q = t.rect;
            let pack = |p: (i32, i32)| (p.0 as u32 & 0xFFFF) | (p.1 as u32 & 0xFFFF) << 16;
            let mut words = [0u32; PW - 2];
            words[..3].copy_from_slice(&[pack(t.v[0]), pack(t.v[1]), pack(t.v[2])]);
            words[3..6].copy_from_slice(&[s.flat, s.t6, s.win]);
            words[6..21].copy_from_slice(&t.g);
            self.emit(TRI, (q.0 as u32, q.1 as u32, (q.2 - q.0 + 1) as u32, (q.3 - q.1 + 1) as u32), s.fl, &words, false, Some(&t.v));
        }
    }

    /// Préparation d'un triangle : mêmes rejets et mêmes dégradés que `Raster::triangle`.
    fn tri(r: &Raster, a: Vert, b: Vert, c: Vert, shaded: bool, textured: bool) -> Option<Tri> {
        let mut v = [a, b, c];
        let mut core = if v[1].x <= v[0].x {
            if v[2].x <= v[1].x {
                4
            } else {
                2
            }
        } else if v[2].x < v[0].x {
            4
        } else {
            1
        };
        let swap12 = |c: i32| (c >> 1) & 2 | (c << 1) & 4 | c & 1;
        let swap01 = |c: i32| (c >> 1) & 1 | (c << 1) & 2 | c & 4;
        if v[2].y < v[1].y {
            v.swap(1, 2);
            core = swap12(core);
        }
        if v[1].y < v[0].y {
            v.swap(0, 1);
            core = swap01(core);
        }
        if v[2].y < v[1].y {
            v.swap(1, 2);
            core = swap12(core);
        }
        let core = (core >> 1) as usize;
        if v[0].y == v[2].y {
            return None;
        }
        let far = |p: Vert, q: Vert| (p.x - q.x).abs() >= 1024 || (p.y - q.y).abs() >= 512;
        if far(v[0], v[1]) || far(v[1], v[2]) || far(v[0], v[2]) {
            return None;
        }
        let cross = |p: [i32; 3], q: [i32; 3]| (p[1] - p[0]) as i64 * (q[2] - q[1]) as i64 - (p[2] - p[1]) as i64 * (q[1] - q[0]) as i64;
        let xs = [v[0].x, v[1].x, v[2].x];
        let ys = [v[0].y, v[1].y, v[2].y];
        let den = cross(xs, ys);
        if den == 0 {
            return None;
        }
        let grad = |f: [i32; 3]| {
            let dx = (cross(f, ys) * 4096 / den) as i32 as u32;
            let dy = (cross(xs, f) * 4096 / den) as i32 as u32;
            (dx << 12, dy << 12)
        };
        // Dégradés : départ, pas en x, pas en y, pour r, g, b, u, v.
        let mut g = [0u32; 15];
        let start = |f: u32| (f << 12 | 1 << 11) << 12;
        let mut set = |n: usize, f: [u32; 3]| {
            let (dx, dy) = grad([f[0] as i32, f[1] as i32, f[2] as i32]);
            g[n] = start(f[core]).wrapping_add(dx.wrapping_mul((-v[core].x) as u32)).wrapping_add(dy.wrapping_mul((-v[core].y) as u32));
            g[5 + n] = dx;
            g[10 + n] = dy;
        };
        if shaded {
            for n in 0..3 {
                set(n, [v[0].c >> (8 * n) & 255, v[1].c >> (8 * n) & 255, v[2].c >> (8 * n) & 255]);
            }
        }
        if textured {
            set(3, [v[0].u, v[1].u, v[2].u]);
            set(4, [v[0].v, v[1].v, v[2].v]);
        }
        // Coordonnées au-delà de −1024 : la console les replie de 2048 (le reste tombe hors de la découpe).
        let sx = if xs.iter().min().unwrap() < &-1024 { 2048 } else { 0 };
        let sy = if ys[0] < -1024 { 2048 } else { 0 };
        if sx != 0 || sy != 0 {
            for n in 0..5 {
                g[n] = g[n].wrapping_sub(g[5 + n].wrapping_mul(sx as u32)).wrapping_sub(g[10 + n].wrapping_mul(sy as u32));
            }
        }
        let mut p = [(xs[0] + sx, ys[0] + sy), (xs[1] + sx, ys[1] + sy), (xs[2] + sx, ys[2] + sy)];
        // Sens : intérieur du côté positif des trois bords (voir `inside` du nuanceur).
        if (p[1].0 - p[0].0) as i64 * (p[2].1 - p[0].1) as i64 - (p[1].1 - p[0].1) as i64 * ((p[2].0 - p[0].0) as i64) < 0 {
            p.swap(1, 2);
        }
        let (cx0, cy0, cx1, cy1) = r.clip;
        let xmin = p.iter().map(|q| q.0).min().unwrap().max(cx0).max(0);
        let xmax = (p.iter().map(|q| q.0).max().unwrap() - 1).min(cx1).min(1023);
        let ymin = p.iter().map(|q| q.1).min().unwrap().max(cy0).max(0);
        let ymax = (p.iter().map(|q| q.1).max().unwrap() - 1).min(cy1).min(511);
        if xmax < xmin || ymax < ymin {
            return None;
        }
        Some(Tri { rect: (xmin, ymin, xmax, ymax), v: p, g })
    }

    fn rect(&mut self, r: &mut Raster, w: &[u32]) {
        let op = w[0] >> 24;
        let (textured, semi, raw) = (op & 4 != 0, op & 2 != 0, op & 1 != 0);
        let (px, py) = r.vertex(w[1]);
        let (px, py) = (sext11(px), sext11(py));
        let (mut u, mut v, mut clut) = (0, 0, 0);
        let mut i = 2;
        if textured {
            u = w[2] & 255;
            v = w[2] >> 8 & 255;
            clut = w[2] >> 16 & 0x7FFF;
            i = 3;
        }
        let (ww, h) = match op >> 3 & 3 {
            0 => ((w[i] & 1023) as i32, (w[i] >> 16 & 511) as i32),
            1 => (1, 1),
            2 => (8, 8),
            _ => (16, 16),
        };
        let page = r.page;
        let (cx0, cy0, cx1, cy1) = r.clip;
        let (x0, x1) = (px.max(cx0).max(0), (px + ww - 1).min(cx1).min(1023));
        let (y0, y1) = (py.max(cy0).max(0), (py + h - 1).min(cy1).min(511));
        if x1 < x0 || y1 < y0 {
            return;
        }
        let write = (x0 as u32, y0 as u32, (x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32);
        let (flip_x, flip_y) = (page & 0x1000 != 0, page & 0x2000 != 0);
        if textured && flip_x {
            u |= 1;
        }
        let (reads, nr) = if textured {
            let (ua, ub) = (u as i32 + x0 - px, u as i32 + x1 - px);
            let (va, vb) = (v as i32 + y0 - py, v as i32 + y1 - py);
            let ur = if flip_x || ub > 255 { (0, 255) } else { (ua as u32, ub as u32) };
            let vr = if flip_y || vb > 255 { (0, 255) } else { (va as u32, vb as u32) };
            Self::tex_reads(r, page, clut, ur, vr)
        } else {
            ([(0, 0, 0, 0); 2], 0)
        };
        if !self.claim(r, &reads[..nr], write) {
            self.fallback(r, w, write);
            return;
        }
        let s = Self::shade(r, page, clut, w[0], textured, semi, raw, false, false);
        let mut words = [0u32; PW - 2];
        words[3..6].copy_from_slice(&[s.flat, s.t6, s.win]);
        if textured {
            // u et v : un texel par pixel (sens selon les miroirs), sans part de pixel fin.
            let (du, dv) = (if flip_x { 0xFF00_0000u32 } else { 0x0100_0000 }, if flip_y { 0xFF00_0000u32 } else { 0x0100_0000 });
            words[6 + 3] = (u << 24).wrapping_sub(du.wrapping_mul(px as u32));
            words[6 + 4] = (v << 24).wrapping_sub(dv.wrapping_mul(py as u32));
            words[6 + 5 + 3] = du;
            words[6 + 10 + 4] = dv;
        }
        self.emit(RECT, write, s.fl, &words, false, None);
    }

    fn lines(&mut self, r: &mut Raster, w: &[u32]) {
        let op = w[0] >> 24;
        let shaded = op & 16 != 0;
        let semi = op & 2 != 0;
        let mut c0 = w[0] & 0xFF_FFFF;
        let mut p0 = r.vertex(w[1]);
        let mut i = 2;
        while i < w.len() {
            let c1 = if shaded {
                i += 1;
                w[i - 1] & 0xFF_FFFF
            } else {
                c0
            };
            if i >= w.len() {
                break;
            }
            let p1 = r.vertex(w[i]);
            i += 1;
            self.line(r, p0, c0, p1, c1, semi);
            p0 = p1;
            c0 = c1;
        }
    }

    fn line(&mut self, r: &Raster, p0: (i32, i32), c0: u32, p1: (i32, i32), c1: u32, semi: bool) {
        let (mut p0, mut c0, mut p1, mut c1) = (p0, c0, p1, c1);
        let (dx, dy) = ((p1.0 - p0.0).abs(), (p1.1 - p0.1).abs());
        if dx >= 1024 || dy >= 512 {
            return;
        }
        let k = dx.max(dy);
        if p0.0 >= p1.0 && k != 0 {
            std::mem::swap(&mut p0, &mut p1);
            std::mem::swap(&mut c0, &mut c1);
        }
        // Repli de 2048, comme les triangles.
        let sx = if p0.0.min(p1.0) < -1024 { 2048 } else { 0 };
        let sy = if p0.1.min(p1.1) < -1024 { 2048 } else { 0 };
        let (p0, p1) = ((p0.0 + sx, p0.1 + sy), (p1.0 + sx, p1.1 + sy));
        let (cx0, cy0, cx1, cy1) = r.clip;
        let (x0, x1) = (p0.0.min(p1.0).max(cx0).max(0), p0.0.max(p1.0).min(cx1).min(1023));
        let (y0, y1) = (p0.1.min(p1.1).max(cy0).max(0), p0.1.max(p1.1).min(cy1).min(511));
        if x1 < x0 || y1 < y0 {
            return;
        }
        let xmajor = dx >= dy;
        let neg = p1.1 < p0.1;
        let delta = if xmajor { p1.1 - p0.1 } else { p1.0 - p0.0 };
        let ch = |c: u32, s: u32| (c >> s & 255) as i32;
        let mut words = [0u32; PW - 2];
        words[0] = (p0.0 as u32 & 0xFFFF) | (p0.1 as u32 & 0xFFFF) << 16;
        words[1] = k as u32 | (xmajor as u32) << 11 | (neg as u32) << 12;
        words[2] = delta as u32;
        for n in 0..3 {
            let s = n as u32 * 8;
            words[6 + n] = (ch(c0, s) << 12 | 1 << 11) as u32;
            words[6 + 5 + n] = if k == 0 { 0 } else { ((ch(c1, s) - ch(c0, s)) << 12) / k } as u32;
        }
        let mut fl = Self::mask_flags(r) | Self::skip_flag(r);
        if semi {
            fl |= F_SEMI | (r.page >> 5 & 3) << 1;
        }
        if r.page & 0x200 != 0 {
            fl |= F_DITHER;
        }
        let write = (x0 as u32, y0 as u32, (x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32);
        self.claim(r, &[], write);
        if (x1 >> 3) - (x0 >> 3) < 2 || (y1 >> 3) - (y0 >> 3) < 2 {
            self.emit(LINE, write, fl, &words, false, None);
            return;
        }
        // Ligne longue : tuiles traversées seulement (même formule que le nuanceur).
        let idx = (self.seg.prims.len() / PW) as u32;
        self.seg.prims.push(write.0 | write.1 << 10 | LINE << 19);
        self.seg.prims.push((write.2 - 1) | (write.3 - 1) << 10 | fl << 19);
        self.seg.prims.extend_from_slice(&words);
        self.st.prims += 1;
        let fdiv = |n: i32, d: i32| n.div_euclid(d);
        if xmajor {
            let y_at = |x: i32| {
                let num = k + 2 * (x - p0.0) * delta;
                p0.1 + fdiv(if delta < 0 { num - 1 } else { num }, 2 * k)
            };
            for tx in x0 >> 3..=x1 >> 3 {
                let (a, b) = (y_at((tx * 8).max(x0)), y_at((tx * 8 + 7).min(x1)));
                let (ya, yb) = (a.min(b).max(y0), a.max(b).min(y1));
                for ty in ya >> 3..=yb >> 3 {
                    self.seg.add(ty as usize * TW + tx as usize, idx);
                }
            }
        } else {
            let sgn = if neg { -1 } else { 1 };
            let x_at = |y: i32| p0.0 + fdiv(k + 2 * ((y - p0.1) * sgn) * delta - 1, 2 * k);
            for ty in y0 >> 3..=y1 >> 3 {
                let (a, b) = (x_at((ty * 8).max(y0)), x_at((ty * 8 + 7).min(y1)));
                let (xa, xb) = (a.min(b).max(x0), a.max(b).min(x1));
                for tx in xa >> 3..=xb >> 3 {
                    self.seg.add(ty as usize * TW + tx as usize, idx);
                }
            }
        }
    }
}
