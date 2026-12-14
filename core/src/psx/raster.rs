//! Dessin dans la VRAM (1024 × 512, 16 bits) : triangles, rectangles, lignes, remplissages et copies, selon
//! les règles de la console (bords en 32.32, dégradés en 12.12, tramage, masques, demi-transparence).
//! Les routines de ligne sont spécialisées à la compilation (texture, dégradé, mélange).

pub const VW: usize = 1024;
pub const VH: usize = 512;

#[derive(Clone)]
pub struct Raster {
    pub vram: Vec<u16>,
    /// Page de texture (E1 : bits 0-11 comme GPUSTAT, 12-13 miroirs).
    pub page: u32,
    pub(super) win_mask: (u32, u32),
    pub(super) win_off: (u32, u32),
    pub(super) clip: (i32, i32, i32, i32),
    pub(super) off: (i32, i32),
    pub(super) set_mask: u16,
    pub(super) check_mask: bool,
    /// Lignes à ne pas dessiner (entrelacé) : parité, −1 aucune.
    pub skip: i32,
    /// Transfert processeur → VRAM en cours.
    pub xfer: Xfer,
    lut: Box<[[u8; 512]; 17]>,
    /// Palette de la dernière primitive texturée.
    clut: [u16; 256],
    pub(super) clut_key: u32,
    /// Palette utilisée par les lignes : couleur (modulée ou non), bit 16 : pas transparente.
    pal: [u32; 256],
    /// Palette et couleur de modulation de `pal`.
    pal_key: u64,
}

#[derive(Clone, Copy, Default)]
pub struct Xfer {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) at: u32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Vert {
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) c: u32,
    pub(super) u: u32,
    pub(super) v: u32,
}

/// Valeurs interpolées (bits 24-31 : partie entière).
#[derive(Clone, Copy, Default)]
struct Grad {
    r: u32,
    g: u32,
    b: u32,
    u: u32,
    v: u32,
}

impl Grad {
    #[inline(always)]
    fn add(&mut self, d: &Grad, n: u32) {
        self.r = self.r.wrapping_add(d.r.wrapping_mul(n));
        self.g = self.g.wrapping_add(d.g.wrapping_mul(n));
        self.b = self.b.wrapping_add(d.b.wrapping_mul(n));
        self.u = self.u.wrapping_add(d.u.wrapping_mul(n));
        self.v = self.v.wrapping_add(d.v.wrapping_mul(n));
    }
}

const DITHER: [[i32; 4]; 4] = [[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]];

pub(super) fn sext11(v: i32) -> i32 {
    (v << 21) >> 21
}

/// Réglages d'un triangle ou rectangle pour les routines de ligne.
#[derive(Clone, Copy)]
struct Tex {
    tx: u32,
    ty: u32,
    and_u: u32,
    or_u: u32,
    and_v: u32,
    or_v: u32,
    flat: u32,
    dither: bool,
}

#[inline(always)]
fn blend(mode: u32, bg: u16, fg: u16) -> u16 {
    let (b, f) = (bg as u32 & 0x7FFF, fg as u32 & 0x7FFF);
    let r = match mode {
        0 => ((b + f) - ((b ^ f) & 0x0421)) >> 1,
        1 | 3 => {
            let f = if mode == 3 { (f >> 2) & 0x1CE7 } else { f };
            // Somme saturée par canal (bits de garde 5, 10, 15).
            let s = b + f;
            let c = (s - ((b ^ f) & 0x8421)) & 0x8420;
            (s - c) | (c - (c >> 5))
        }
        _ => {
            let d = b.wrapping_sub(f).wrapping_add(0x1_08420);
            let br = d.wrapping_sub((b ^ f) & 0x1_08420) & 0x1_08420;
            (d.wrapping_sub(br)) & (br - (br >> 5))
        }
    };
    (r & 0x7FFF) as u16
}

/// Référence simple du mélange (essais).
#[cfg(test)]
fn blend_ref(mode: u32, bg: u16, fg: u16) -> u16 {
    let mut out = 0;
    for s in [0, 5, 10] {
        let (b, f) = ((bg >> s & 31) as i32, (fg >> s & 31) as i32);
        let v = match mode {
            0 => (b + f) >> 1,
            1 => (b + f).min(31),
            2 => (b - f).max(0),
            _ => (b + (f >> 2)).min(31),
        };
        out |= (v as u16) << s;
    }
    out
}

impl Raster {
    pub fn new() -> Raster {
        let mut lut = Box::new([[0u8; 512]; 17]);
        for (k, t) in lut.iter_mut().enumerate() {
            let d = if k < 16 { DITHER[k >> 2][k & 3] } else { 0 };
            for (i, v) in t.iter_mut().enumerate() {
                *v = ((i as i32 + d) >> 3).clamp(0, 31) as u8;
            }
        }
        Raster {
            vram: vec![0; VW * VH],
            page: 0,
            win_mask: (0, 0),
            win_off: (0, 0),
            clip: (0, 0, 0, 0),
            off: (0, 0),
            set_mask: 0,
            check_mask: false,
            skip: -1,
            xfer: Xfer::default(),
            lut,
            clut: [0; 256],
            clut_key: u32::MAX,
            pal: [0; 256],
            pal_key: u64::MAX,
        }
    }

    #[inline(always)]
    fn at(&self, x: u32, y: u32) -> u16 {
        // SAFETY : indices masqués à 1024 × 512.
        unsafe { *self.vram.get_unchecked(((y & 511) << 10 | x & 1023) as usize) }
    }
    #[inline(always)]
    fn put(&mut self, x: u32, y: u32, v: u16) {
        // SAFETY : indices masqués à 1024 × 512.
        unsafe { *self.vram.get_unchecked_mut(((y & 511) << 10 | x & 1023) as usize) = v }
    }

    /// Exécute une commande complète du GP0 (mots de la commande, données de transfert exclues).
    pub fn exec(&mut self, w: &[u32]) {
        let op = w[0] >> 24;
        match op {
            0x02 => self.fill(w),
            0x20..=0x3F => self.polygon(w),
            0x40..=0x5F => self.lines(w),
            0x60..=0x7F => self.rect(w),
            0x80..=0x9F => self.copy(w),
            0xA0..=0xBF => {
                let (x, y) = (w[1] & 1023, w[1] >> 16 & 511);
                let (ww, h) = (((w[2] & 0xFFFF).wrapping_sub(1) & 1023) + 1, ((w[2] >> 16).wrapping_sub(1) & 511) + 1);
                self.xfer = Xfer { x, y, w: ww, h, at: 0 };
            }
            0xE1 => self.page = w[0] & 0x3FFF,
            0xE2 => {
                let v = w[0];
                self.win_mask = ((v & 31) * 8, (v >> 5 & 31) * 8);
                self.win_off = ((v >> 10 & 31) * 8, (v >> 15 & 31) * 8);
            }
            0xE3 => {
                self.clip.0 = (w[0] & 1023) as i32;
                self.clip.1 = (w[0] >> 10 & 511) as i32;
            }
            0xE4 => {
                self.clip.2 = (w[0] & 1023) as i32;
                self.clip.3 = (w[0] >> 10 & 511) as i32;
            }
            0xE5 => {
                self.off = (sext11((w[0] & 0x7FF) as i32), sext11((w[0] >> 11 & 0x7FF) as i32));
            }
            0xE6 => {
                self.set_mask = if w[0] & 1 != 0 { 0x8000 } else { 0 };
                self.check_mask = w[0] & 2 != 0;
            }
            _ => {}
        }
    }

    /// Données du transfert en cours.
    pub fn upload(&mut self, data: &[u32]) {
        self.clut_key = u32::MAX;
        let t = self.xfer;
        let total = t.w * t.h;
        let mut at = t.at;
        let px: &[u16] = bytemuck::cast_slice(data);
        let mut px = &px[..px.len().min((total - at) as usize)];
        while !px.is_empty() {
            let (cx, cy) = (at % t.w, at / t.w);
            let n = ((t.w - cx) as usize).min(px.len());
            let (run, rest) = px.split_at(n);
            let (x, y) = (t.x + cx, (t.y + cy) & 511);
            if !self.check_mask && x as usize + n <= VW {
                // Morceau de ligne sans masque à tester : recopie directe.
                let o = (y << 10 | x) as usize;
                let d = &mut self.vram[o..o + n];
                d.copy_from_slice(run);
                if self.set_mask != 0 {
                    d.iter_mut().for_each(|v| *v |= 0x8000);
                }
            } else {
                for (k, &v) in run.iter().enumerate() {
                    let xx = x + k as u32;
                    if !(self.check_mask && self.at(xx, y) & 0x8000 != 0) {
                        self.put(xx, y, v | self.set_mask);
                    }
                }
            }
            at += n as u32;
            px = rest;
        }
        self.xfer.at = at;
    }

    fn fill(&mut self, w: &[u32]) {
        self.clut_key = u32::MAX;
        let c = w[0];
        let v = ((c >> 3 & 31) | (c >> 11 & 31) << 5 | (c >> 19 & 31) << 10) as u16;
        let (x, y) = (w[1] & 0x3F0, w[1] >> 16 & 511);
        let (ww, h) = (((w[2] & 0x3FF) + 15) & !15, w[2] >> 16 & 511);
        for j in 0..h {
            let yy = (y + j) & 511;
            if self.skip >= 0 && (yy & 1) as i32 == self.skip {
                continue;
            }
            if x + ww <= 1024 {
                let o = (yy << 10 | x) as usize;
                self.vram[o..o + ww as usize].fill(v);
            } else {
                for i in 0..ww {
                    self.put(x + i, yy, v);
                }
            }
        }
    }

    fn copy(&mut self, w: &[u32]) {
        self.clut_key = u32::MAX;
        let (sx, sy) = (w[1] & 1023, w[1] >> 16 & 511);
        let (dx, dy) = (w[2] & 1023, w[2] >> 16 & 511);
        let (ww, h) = (((w[3] & 0xFFFF).wrapping_sub(1) & 1023) + 1, ((w[3] >> 16).wrapping_sub(1) & 511) + 1);
        let mut line = [0u16; 128];
        for j in 0..h {
            // Par paquets de 128 pixels (tampon interne), de gauche à droite.
            let mut i = 0;
            while i < ww {
                let n = (ww - i).min(128);
                for (k, l) in line[..n as usize].iter_mut().enumerate() {
                    *l = self.at(sx + i + k as u32, sy + j);
                }
                for (k, &v) in line[..n as usize].iter().enumerate() {
                    let (x, y) = (dx + i + k as u32, dy + j);
                    if !(self.check_mask && self.at(x, y) & 0x8000 != 0) {
                        self.put(x, y, v | self.set_mask);
                    }
                }
                i += n;
            }
        }
    }

    pub(super) fn vertex(&self, w: u32) -> (i32, i32) {
        (sext11(w as i32) + self.off.0, sext11((w >> 16) as i32) + self.off.1)
    }

    /// Prépare la texture : page et palette (recopiée si elle change).
    /// `color` : modulation uniforme sans tramage ; rend vrai si elle est faite d'avance (palette ou neutre).
    fn tex_setup(&mut self, page: u32, clut: u32, color: Option<u32>) -> bool {
        let mode = page >> 7 & 3;
        if mode < 2 {
            let key = clut | mode << 16;
            if key != self.clut_key {
                self.clut_key = key;
                self.pal_key = u64::MAX;
                let (cx, cy) = ((clut & 63) * 16, clut >> 6 & 511);
                let n = if mode == 0 { 16 } else { 256 };
                for i in 0..n {
                    self.clut[i as usize] = self.at(cx + i, cy);
                }
            }
            // Couleur neutre : identique à la texture. Palette de 16 couleurs : modulée une fois pour toutes.
            let color = color.filter(|&c| c != 0x80_8080);
            let done = color.is_none() || mode == 0;
            let c = if done { color.unwrap_or(0x80_8080) } else { 0x80_8080 };
            let pk = key as u64 | (c as u64) << 32;
            if pk != self.pal_key {
                self.pal_key = pk;
                let n = if mode == 0 { 16 } else { 256 };
                for i in 0..n {
                    let t = self.clut[i];
                    let v = if c == 0x80_8080 {
                        t
                    } else {
                        let l = &self.lut[16];
                        let f = |s: u32, b: u32| l[(((t as u32 >> s & 31) * (c >> b & 255)) >> 4) as usize & 511] as u16;
                        f(0, 0) | f(5, 8) << 5 | f(10, 16) << 10 | t & 0x8000
                    };
                    self.pal[i] = v as u32 | ((t != 0) as u32) << 16;
                }
            }
            done
        } else {
            color == Some(0x80_8080)
        }
    }

    fn tex(&self, page: u32, flat: u32, dither: bool) -> Tex {
        Tex {
            tx: (page & 15) * 64,
            ty: (page >> 4 & 1) * 256,
            and_u: !self.win_mask.0 & 255,
            or_u: self.win_off.0 & self.win_mask.0,
            and_v: !self.win_mask.1 & 255,
            or_v: self.win_off.1 & self.win_mask.1,
            flat,
            dither,
        }
    }

    fn polygon(&mut self, w: &[u32]) {
        let op = w[0] >> 24;
        let (quad, shaded, textured, semi) = (op & 8 != 0, op & 16 != 0, op & 4 != 0, op & 2 != 0);
        let raw = textured && op & 1 != 0;
        let n = if quad { 4 } else { 3 };
        let mut v = [Vert::default(); 4];
        let mut i = 0;
        let mut clut = 0;
        for (k, p) in v[..n].iter_mut().enumerate() {
            p.c = w[0] & 0xFF_FFFF;
            if shaded && k > 0 {
                p.c = w[i] & 0xFF_FFFF;
            }
            if shaded || k == 0 {
                i += 1;
            }
            (p.x, p.y) = self.vertex(w[i]);
            i += 1;
            if textured {
                p.u = w[i] & 255;
                p.v = w[i] >> 8 & 255;
                match k {
                    0 => clut = w[i] >> 16 & 0x7FFF,
                    1 => self.page = self.page & !0x9FF | w[i] >> 16 & 0x9FF,
                    _ => {}
                }
                i += 1;
            }
        }
        let page = self.page;
        let dither = page & 0x200 != 0 && (shaded || (textured && !raw));
        let raw = if textured {
            let flat = (!shaded && !dither && !raw).then_some(w[0] & 0xFF_FFFF);
            self.tex_setup(page, clut, flat) && flat.is_some() || raw
        } else {
            raw
        };
        let t = self.tex(page, w[0] & 0xFF_FFFF, dither);
        self.triangle(&t, v[0], v[1], v[2], page, shaded && !raw, textured, semi, raw);
        if quad {
            self.triangle(&t, v[1], v[2], v[3], page, shaded && !raw, textured, semi, raw);
        }
        self.after_draw();
    }

    /// Le dessin a pu toucher la palette gardée : relue à la prochaine commande si elle est dans la zone.
    fn after_draw(&mut self) {
        if self.clut_key != u32::MAX {
            let (cx, cy) = (((self.clut_key & 63) * 16) as i32, (self.clut_key >> 6 & 511) as i32);
            let n = if self.clut_key >> 16 == 0 { 16 } else { 256 };
            if cy >= self.clip.1 && cy <= self.clip.3 && cx + n > self.clip.0 && cx <= self.clip.2 {
                self.clut_key = u32::MAX;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn triangle(&mut self, t: &Tex, a: Vert, b: Vert, c: Vert, page: u32, shaded: bool, textured: bool, semi: bool, raw: bool) {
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
            return;
        }
        let far = |p: Vert, q: Vert| (p.x - q.x).abs() >= 1024 || (p.y - q.y).abs() >= 512;
        if far(v[0], v[1]) || far(v[1], v[2]) || far(v[0], v[2]) {
            return;
        }
        // Dégradés.
        let cross = |p: [i32; 3], q: [i32; 3]| (p[1] - p[0]) as i64 * (q[2] - q[1]) as i64 - (p[2] - p[1]) as i64 * (q[1] - q[0]) as i64;
        let xs = [v[0].x, v[1].x, v[2].x];
        let ys = [v[0].y, v[1].y, v[2].y];
        let den = cross(xs, ys);
        if den == 0 {
            return;
        }
        let grad = |f: [i32; 3]| {
            let dx = (cross(f, ys) * 4096 / den) as i32 as u32;
            let dy = (cross(xs, f) * 4096 / den) as i32 as u32;
            (dx << 12, dy << 12)
        };
        let mut dx = Grad::default();
        let mut dy = Grad::default();
        let mut ig = Grad::default();
        let start = |f: u32| (f << 12 | 1 << 11) << 12;
        let comp = |s: u32| [(v[0].c >> s & 255) as i32, (v[1].c >> s & 255) as i32, (v[2].c >> s & 255) as i32];
        if shaded {
            (dx.r, dy.r) = grad(comp(0));
            (dx.g, dy.g) = grad(comp(8));
            (dx.b, dy.b) = grad(comp(16));
            ig.r = start(v[core].c & 255);
            ig.g = start(v[core].c >> 8 & 255);
            ig.b = start(v[core].c >> 16 & 255);
        }
        if textured {
            (dx.u, dy.u) = grad([v[0].u as i32, v[1].u as i32, v[2].u as i32]);
            (dx.v, dy.v) = grad([v[0].v as i32, v[1].v as i32, v[2].v as i32]);
            ig.u = start(v[core].u);
            ig.v = start(v[core].v);
        }
        ig.add(&dx, (-v[core].x) as u32);
        ig.add(&dy, (-v[core].y) as u32);
        // Bords.
        let fix = |x: i32| ((x as i64) << 32) + (1i64 << 32) - (1 << 11);
        let step = |dx: i32, dy: i32| {
            let mut d = (dx as i64) << 32;
            if d < 0 {
                d -= dy as i64 - 1;
            }
            if d > 0 {
                d += dy as i64 - 1;
            }
            d / dy as i64
        };
        let base = fix(v[0].x);
        let base_step = step(v[2].x - v[0].x, v[2].y - v[0].y);
        let (us, right) = if v[1].y == v[0].y {
            (0, v[1].x > v[0].x)
        } else {
            let s = step(v[1].x - v[0].x, v[1].y - v[0].y);
            (s, s > base_step)
        };
        let ls = if v[2].y == v[1].y { 0 } else { step(v[2].x - v[1].x, v[2].y - v[1].y) };
        let vo = (core != 0) as usize;
        let vp = if core == 2 { 3 } else { 0 };
        // (y, fin, x bord, pas, x base, remontée)
        let part_us = (v[vo].y, v[1 ^ vo].y, fix(v[vo].x), us, base + (v[vo].y - v[0].y) as i64 * base_step, vo != 0);
        let part_ls = (v[1 ^ vp].y, v[2 ^ vp].y, fix(v[1 ^ vp].x), ls, base + (v[1 ^ vp].y - v[0].y) as i64 * base_step, vp != 0);
        let mode = if !textured { 3 } else { (page >> 7 & 3).min(2) };
        let bl = if semi { 1 + (page >> 5 & 3) } else { 0 };
        let f = span_fn(mode as usize, shaded, bl as usize, raw);
        let (cx0, cy0, cx1, cy1) = self.clip;
        for (y0, yb, bx, bs, sx, up) in [part_us, part_ls] {
            let mut y = y0;
            let (mut lc, mut rc, l_step, r_step) = if right { (sx, bx, base_step, bs) } else { (bx, sx, bs, base_step) };
            let line = |s: &mut Raster, y: i32, lc: i64, rc: i64| {
                let yy = sext11(y);
                if yy < cy0 || yy > cy1 || (s.skip >= 0 && yy & 1 == s.skip) {
                    return;
                }
                let xs = (lc >> 32) as i32;
                let mut w = (rc >> 32) as i32 - xs;
                let mut adj = xs;
                let mut x = sext11(xs);
                if x < cx0 {
                    let d = cx0 - x;
                    adj += d;
                    x += d;
                    w -= d;
                }
                if x + w > cx1 + 1 {
                    w = cx1 + 1 - x;
                }
                if w <= 0 {
                    return;
                }
                let mut g = ig;
                g.add(&dx, adj as u32);
                g.add(&dy, y as u32);
                f(s, t, x, yy, w, g, &dx);
            };
            if up {
                while y > yb {
                    y -= 1;
                    lc -= l_step;
                    rc -= r_step;
                    line(self, y, lc, rc);
                }
            } else {
                while y < yb {
                    line(self, y, lc, rc);
                    y += 1;
                    lc += l_step;
                    rc += r_step;
                }
            }
        }
    }

    #[inline(always)]
    fn texel<const MODE: usize>(&self, t: &Tex, u: u32, v: u32) -> u32 {
        let u = u & t.and_u | t.or_u;
        let v = v & t.and_v | t.or_v;
        match MODE {
            0 => {
                let w = self.at(t.tx + (u >> 2), t.ty + v);
                self.pal[(w >> ((u & 3) * 4) & 15) as usize]
            }
            1 => {
                let w = self.at(t.tx + (u >> 1), t.ty + v);
                self.pal[(w >> ((u & 1) * 8) & 255) as usize]
            }
            _ => {
                let c = self.at(t.tx + u, t.ty + v) as u32;
                c | ((c != 0) as u32) << 16
            }
        }
    }

    /// Pixel posé (masques, mélange `BL` : 0 aucun, 1 + mode).
    #[inline(always)]
    fn plot<const BL: usize>(&mut self, x: u32, y: u32, v: u16, semi: bool) {
        if BL == 0 && !self.check_mask {
            self.put(x, y, v | self.set_mask);
            return;
        }
        let bg = self.at(x, y);
        if self.check_mask && bg & 0x8000 != 0 {
            return;
        }
        let out = if BL > 0 && semi { blend(BL as u32 - 1, bg, v) | v & 0x8000 } else { v };
        self.put(x, y, out | self.set_mask);
    }

    fn lines(&mut self, w: &[u32]) {
        let op = w[0] >> 24;
        let shaded = op & 16 != 0;
        let semi = op & 2 != 0;
        let mut c0 = w[0] & 0xFF_FFFF;
        let mut p0 = self.vertex(w[1]);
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
            let p1 = self.vertex(w[i]);
            i += 1;
            self.line(p0, c0, p1, c1, semi);
            p0 = p1;
            c0 = c1;
        }
        self.clut_key = u32::MAX;
    }

    fn line(&mut self, p0: (i32, i32), c0: u32, p1: (i32, i32), c1: u32, semi: bool) {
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
        let div = |d: i32| {
            if k == 0 {
                return 0;
            }
            let mut v = (d as i64) << 32;
            if v < 0 {
                v -= k as i64 - 1;
            }
            if v > 0 {
                v += k as i64 - 1;
            }
            v / k as i64
        };
        let (sx, sy) = (div(p1.0 - p0.0), div(p1.1 - p0.1));
        let mut x = ((p0.0 as i64) << 32 | 1 << 31) - 1024;
        let mut y = (p0.1 as i64) << 32 | 1 << 31;
        if sy < 0 {
            y -= 1024;
        }
        let ch = |c: u32, s: u32| (c >> s & 255) as i32;
        let mut col: [i32; 3] = std::array::from_fn(|i| ch(c0, i as u32 * 8) << 12 | 1 << 11);
        let st: [i32; 3] = std::array::from_fn(|i| if k == 0 { 0 } else { ((ch(c1, i as u32 * 8) - ch(c0, i as u32 * 8)) << 12) / k });
        let dither = self.page & 0x200 != 0;
        let mode = self.page >> 5 & 3;
        for _ in 0..=k {
            let (px, py) = (sext11((x >> 32) as i32), sext11((y >> 32) as i32));
            if px >= self.clip.0 && px <= self.clip.2 && py >= self.clip.1 && py <= self.clip.3 && !(self.skip >= 0 && py & 1 == self.skip) {
                let l = &self.lut[if dither { ((py & 3) * 4 + (px & 3)) as usize } else { 16 }];
                let f = |i: usize| l[(col[i] >> 12 & 255) as usize] as u16;
                let v = f(0) | f(1) << 5 | f(2) << 10;
                let (ux, uy) = (px as u32, py as u32);
                if !semi {
                    self.plot::<0>(ux, uy, v, false);
                } else {
                    match mode {
                        0 => self.plot::<1>(ux, uy, v, true),
                        1 => self.plot::<2>(ux, uy, v, true),
                        2 => self.plot::<3>(ux, uy, v, true),
                        _ => self.plot::<4>(ux, uy, v, true),
                    }
                }
            }
            x += sx;
            y += sy;
            for i in 0..3 {
                col[i] += st[i];
            }
        }
    }

    fn rect(&mut self, w: &[u32]) {
        let op = w[0] >> 24;
        let (textured, semi, raw) = (op & 4 != 0, op & 2 != 0, op & 1 != 0);
        let (px, py) = self.vertex(w[1]);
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
        let page = self.page;
        let raw = if textured {
            let flat = (!raw).then_some(w[0] & 0xFF_FFFF);
            self.tex_setup(page, clut, flat) && flat.is_some() || raw
        } else {
            raw
        };
        let t = self.tex(page, w[0] & 0xFF_FFFF, false);
        let (flip_x, flip_y) = (page & 0x1000 != 0, page & 0x2000 != 0);
        let mut dx = Grad::default();
        if textured {
            dx.u = if flip_x {
                u |= 1;
                0xFF00_0000
            } else {
                0x0100_0000
            };
        }
        let mode = if !textured { 3 } else { (page >> 7 & 3).min(2) };
        let bl = if semi { 1 + (page >> 5 & 3) } else { 0 };
        let f = span_fn(mode as usize, false, bl as usize, raw && textured);
        let (cx0, cy0, cx1, cy1) = self.clip;
        let x0 = px.max(cx0);
        let x1 = (px + ww).min(cx1 + 1);
        if x1 > x0 {
            for j in 0..h {
                let y = py + j;
                if y < cy0 || y > cy1 || (self.skip >= 0 && y & 1 == self.skip) {
                    continue;
                }
                let vv = if flip_y { v.wrapping_sub(j as u32) } else { v + j as u32 };
                let g = Grad { u: (u << 24).wrapping_add(dx.u.wrapping_mul((x0 - px) as u32)), v: vv << 24, ..Default::default() };
                f(self, &t, x0, y, x1 - x0, g, &dx);
            }
        }
        self.after_draw();
    }
}

type SpanFn = fn(&mut Raster, &Tex, i32, i32, i32, Grad, &Grad);

/// Ligne de `w` pixels. MODE : 0 4 bits, 1 8 bits, 2 15 bits, 3 sans texture ; BL : mélange ; RAW : texture
/// non modulée.
fn span<const MODE: usize, const SHADE: bool, const BL: usize, const RAW: bool>(s: &mut Raster, t: &Tex, x: i32, y: i32, w: i32, g: Grad, d: &Grad) {
    let mut g = g;
    let (x, y) = (x as u32, y as u32);
    let flat = t.flat;
    let dy = (y & 3) as usize * 4;
    if MODE == 3 && !SHADE {
        let v = ((flat >> 3 & 31) | (flat >> 11 & 31) << 5 | (flat >> 19 & 31) << 10) as u16;
        if BL == 0 && !s.check_mask {
            let o = (y as usize & 511) << 10 | x as usize & 1023;
            let end = (o + w as usize).min((o | 1023) + 1);
            let m = s.set_mask;
            s.vram[o..end].fill(v | m);
            return;
        }
        for i in 0..w as u32 {
            s.plot::<BL>(x + i, y, v, true);
        }
        return;
    }
    for i in 0..w as u32 {
        let px = x + i;
        let k = if t.dither { dy + (px & 3) as usize } else { 16 };
        let (cr, cg, cb) = if SHADE { (g.r >> 24, g.g >> 24, g.b >> 24) } else { (flat & 255, flat >> 8 & 255, flat >> 16 & 255) };
        if MODE == 3 {
            let l = &s.lut[k];
            let v = l[cr as usize] as u16 | (l[cg as usize] as u16) << 5 | (l[cb as usize] as u16) << 10;
            s.plot::<BL>(px, y, v, true);
        } else {
            let tx = s.texel::<MODE>(t, g.u >> 24, g.v >> 24);
            if tx >> 16 != 0 {
                let tx = tx as u16;
                let v = if RAW {
                    tx
                } else {
                    let l = &s.lut[k];
                    let f = |c: u32, sh: u16| l[(((tx >> sh & 31) as u32 * c) >> 4) as usize & 511] as u16;
                    f(cr, 0) | f(cg, 5) << 5 | f(cb, 10) << 10 | tx & 0x8000
                };
                s.plot::<BL>(px, y, v, tx & 0x8000 != 0);
            }
        }
        if SHADE {
            g.r = g.r.wrapping_add(d.r);
            g.g = g.g.wrapping_add(d.g);
            g.b = g.b.wrapping_add(d.b);
        }
        if MODE != 3 {
            g.u = g.u.wrapping_add(d.u);
            g.v = g.v.wrapping_add(d.v);
        }
    }
}

fn span_fn(mode: usize, shade: bool, bl: usize, raw: bool) -> SpanFn {
    macro_rules! bls {
        ($m:literal, $s:literal, $r:literal) => {
            match bl {
                0 => span::<$m, $s, 0, $r> as SpanFn,
                1 => span::<$m, $s, 1, $r>,
                2 => span::<$m, $s, 2, $r>,
                3 => span::<$m, $s, 3, $r>,
                _ => span::<$m, $s, 4, $r>,
            }
        };
    }
    macro_rules! tex {
        ($m:literal) => {
            match (shade, raw) {
                (_, true) => bls!($m, false, true),
                (true, _) => bls!($m, true, false),
                _ => bls!($m, false, false),
            }
        };
    }
    match mode {
        0 => tex!(0),
        1 => tex!(1),
        2 => tex!(2),
        _ if shade => bls!(3, true, false),
        _ => bls!(3, false, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blending() {
        let mut r = super::super::tests::Rng(5);
        for _ in 0..200_000 {
            let (b, f) = (r.next() as u16 & 0x7FFF, r.next() as u16 & 0x7FFF);
            for m in 0..4 {
                assert_eq!(blend(m, b, f), blend_ref(m, b, f), "mode {m} {b:04X} {f:04X}");
            }
        }
    }
}
