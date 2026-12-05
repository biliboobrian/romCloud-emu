//! H.264 : reconstruction — prédiction intra (8.3), compensation de mouvement et pondération (8.4.2),
//! transformée inverse (8.5), filtre de blocs (8.7).
use super::h264::*;
use super::h264_mb::*;
use super::h264_tab::*;

#[inline]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Transformée inverse 4×4 (8.5.10) ajoutée à la prédiction ; lignes puis colonnes, comme la norme.
pub(super) fn idct_add(d: &mut [u8], o: usize, s: usize, c: &[i32]) {
    let mut t = [0i32; 16];
    if c[1..16].iter().all(|&v| v == 0) {
        // Coefficient continu seul : même valeur partout.
        let v = (c[0] + 32) >> 6;
        for y in 0..4 {
            for p in &mut d[o + y * s..o + y * s + 4] {
                *p = clip(*p as i32 + v);
            }
        }
        return;
    }
    for i in 0..4 {
        let r = &c[4 * i..4 * i + 4];
        let (e0, e1, e2, e3) = (r[0] + r[2], r[0] - r[2], (r[1] >> 1) - r[3], r[1] + (r[3] >> 1));
        (t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]) = (e0 + e3, e1 + e2, e1 - e2, e0 - e3);
    }
    for j in 0..4 {
        let (g0, g1, g2, g3) = (t[j] + t[8 + j], t[j] - t[8 + j], (t[4 + j] >> 1) - t[12 + j], t[4 + j] + (t[12 + j] >> 1));
        let col = [g0 + g3, g1 + g2, g1 - g2, g0 - g3];
        for (y, v) in col.iter().enumerate() {
            let p = &mut d[o + y * s + j];
            *p = clip(*p as i32 + ((v + 32) >> 6));
        }
    }
}

#[inline]
fn tap(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// Demi-pixels horizontaux (filtre à six coefficients) d'un bloc, vers un tampon de pas 16.
fn half_h(src: &[u8], o: usize, s: usize, w: usize, h: usize, out: &mut [u8; 256]) {
    for y in 0..h {
        let r = &src[o + y * s - 2..o + y * s + w + 3];
        for x in 0..w {
            out[y * 16 + x] = clip((tap(r[x] as i32, r[x + 1] as i32, r[x + 2] as i32, r[x + 3] as i32, r[x + 4] as i32, r[x + 5] as i32) + 16) >> 5);
        }
    }
}
fn half_v(src: &[u8], o: usize, s: usize, w: usize, h: usize, out: &mut [u8; 256]) {
    for y in 0..h {
        let p = o + y * s;
        for x in 0..w {
            let q = p + x;
            let v = tap(src[q - 2 * s] as i32, src[q - s] as i32, src[q] as i32, src[q + s] as i32, src[q + 2 * s] as i32, src[q + 3 * s] as i32);
            out[y * 16 + x] = clip((v + 16) >> 5);
        }
    }
}
/// Demi-pixels du centre : filtre horizontal sans arrondi, puis filtre vertical.
fn half_hv(src: &[u8], o: usize, s: usize, w: usize, h: usize, out: &mut [u8; 256]) {
    let mut t = [0i32; 21 * 16];
    for y in 0..h + 5 {
        let p = o + y * s - 2 * s - 2;
        let r = &src[p..p + w + 5];
        for x in 0..w {
            t[y * 16 + x] = tap(r[x] as i32, r[x + 1] as i32, r[x + 2] as i32, r[x + 3] as i32, r[x + 4] as i32, r[x + 5] as i32);
        }
    }
    for y in 0..h {
        for x in 0..w {
            let k = y * 16 + x;
            out[k] = clip((tap(t[k], t[k + 16], t[k + 32], t[k + 48], t[k + 64], t[k + 80]) + 512) >> 10);
        }
    }
}
fn avg(a: &mut [u8; 256], b: &[u8; 256], w: usize, h: usize) {
    for y in 0..h {
        for x in y * 16..y * 16 + w {
            a[x] = ((a[x] as u32 + b[x] as u32 + 1) >> 1) as u8;
        }
    }
}
fn copy(src: &[u8], o: usize, s: usize, w: usize, h: usize, out: &mut [u8; 256]) {
    for y in 0..h {
        out[y * 16..y * 16 + w].copy_from_slice(&src[o + y * s..o + y * s + w]);
    }
}

/// Luma au quart de pixel (8.4.2.2.1) : o est la position entière dans le plan de référence.
pub(super) fn luma_mc(src: &[u8], o: usize, s: usize, fx: usize, fy: usize, w: usize, h: usize, out: &mut [u8; 256]) {
    let mut t = [0u8; 256];
    match (fx, fy) {
        (0, 0) => copy(src, o, s, w, h, out),
        (_, 0) => {
            half_h(src, o, s, w, h, out);
            if fx != 2 {
                copy(src, o + (fx >> 1), s, w, h, &mut t);
                avg(out, &t, w, h);
            }
        }
        (0, _) => {
            half_v(src, o, s, w, h, out);
            if fy != 2 {
                copy(src, o + (fy >> 1) * s, s, w, h, &mut t);
                avg(out, &t, w, h);
            }
        }
        (2, 2) => half_hv(src, o, s, w, h, out),
        (2, _) => {
            half_hv(src, o, s, w, h, out);
            half_h(src, o + (fy >> 1) * s, s, w, h, &mut t);
            avg(out, &t, w, h);
        }
        (_, 2) => {
            half_hv(src, o, s, w, h, out);
            half_v(src, o + (fx >> 1), s, w, h, &mut t);
            avg(out, &t, w, h);
        }
        _ => {
            half_h(src, o + (fy >> 1) * s, s, w, h, out);
            half_v(src, o + (fx >> 1), s, w, h, &mut t);
            avg(out, &t, w, h);
        }
    }
}

/// Chroma au huitième de pixel (8.4.2.2.2), bilinéaire.
fn chroma_mc(src: &[u8], o: usize, s: usize, fx: u32, fy: u32, w: usize, h: usize, out: &mut [u8; 64]) {
    let (a, b, c, d) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for y in 0..h {
        let p = o + y * s;
        for x in 0..w {
            let q = p + x;
            out[y * 8 + x] = ((a * src[q] as u32 + b * src[q + 1] as u32 + c * src[q + s] as u32 + d * src[q + s + 1] as u32 + 32) >> 6) as u8;
        }
    }
}

/// Mélange de une ou deux prédictions avec leurs poids (8.4.2.3) : (poids, décalage) par liste, None : moyenne.
#[allow(clippy::too_many_arguments)]
fn blend(dst: &mut [u8], o: usize, s: usize, w: usize, h: usize, pa: Option<&[u8]>, pb: Option<&[u8]>, ps: usize, wt: Option<(u32, [(i32, i32); 2])>) {
    for y in 0..h {
        let d = &mut dst[o + y * s..o + y * s + w];
        let k = y * ps;
        match (pa, pb, wt) {
            (Some(a), Some(b), None) => {
                for x in 0..w {
                    d[x] = ((a[k + x] as u32 + b[k + x] as u32 + 1) >> 1) as u8;
                }
            }
            (Some(a), Some(b), Some((ld, [(w0, o0), (w1, o1)]))) => {
                for x in 0..w {
                    d[x] = clip(((a[k + x] as i32 * w0 + b[k + x] as i32 * w1 + (1 << ld)) >> (ld + 1)) + ((o0 + o1 + 1) >> 1));
                }
            }
            (Some(a), None, Some((ld, [(w0, o0), _]))) | (None, Some(a), Some((ld, [_, (w0, o0)]))) => {
                for x in 0..w {
                    let v = a[k + x] as i32 * w0;
                    d[x] = clip(if ld >= 1 { ((v + (1 << (ld - 1))) >> ld) + o0 } else { v + o0 });
                }
            }
            (Some(a), None, None) | (None, Some(a), None) => d.copy_from_slice(&a[k..k + w]),
            _ => {}
        }
    }
}

/// Filtre d'un bord de luma de 16 échantillons (8.7.2) : q est l'indice de q0, pas across vers p.
#[allow(clippy::too_many_arguments)]
fn edge_luma(d: &mut [u8], q: usize, across: usize, along: usize, bs: [u8; 4], qp: i32, a_off: i32, b_off: i32) {
    let (ia, ib) = ((qp + a_off).clamp(0, 51) as usize, (qp + b_off).clamp(0, 51) as usize);
    let (alpha, beta) = (ALPHA[ia] as i32, BETA[ib] as i32);
    if alpha == 0 || beta == 0 {
        return;
    }
    for (seg, &s) in bs.iter().enumerate() {
        if s == 0 {
            continue;
        }
        for i in 0..4 {
            let o = q + (seg * 4 + i) * along;
            let (p0, p1, p2) = (d[o - across] as i32, d[o - 2 * across] as i32, d[o - 3 * across] as i32);
            let (q0, q1, q2) = (d[o] as i32, d[o + across] as i32, d[o + 2 * across] as i32);
            if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                continue;
            }
            let (ap, aq) = ((p2 - p0).abs(), (q2 - q0).abs());
            if s < 4 {
                let tc0 = TC0[s as usize - 1][ia] as i32;
                let tc = tc0 + (ap < beta) as i32 + (aq < beta) as i32;
                let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                d[o - across] = clip(p0 + delta);
                d[o] = clip(q0 - delta);
                if ap < beta {
                    d[o - 2 * across] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
                }
                if aq < beta {
                    d[o + across] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
                }
            } else {
                let strong = (p0 - q0).abs() < (alpha >> 2) + 2;
                if ap < beta && strong {
                    let p3 = d[o - 4 * across] as i32;
                    d[o - across] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                    d[o - 2 * across] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                    d[o - 3 * across] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
                } else {
                    d[o - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                }
                if aq < beta && strong {
                    let q3 = d[o + 3 * across] as i32;
                    d[o] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                    d[o + across] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                    d[o + 2 * across] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
                } else {
                    d[o] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
                }
            }
        }
    }
}

/// Filtre d'un bord de chroma de 8 échantillons : deux par segment de force bs.
#[allow(clippy::too_many_arguments)]
fn edge_chroma(d: &mut [u8], q: usize, across: usize, along: usize, bs: [u8; 4], qp: i32, a_off: i32, b_off: i32) {
    let (ia, ib) = ((qp + a_off).clamp(0, 51) as usize, (qp + b_off).clamp(0, 51) as usize);
    let (alpha, beta) = (ALPHA[ia] as i32, BETA[ib] as i32);
    if alpha == 0 || beta == 0 {
        return;
    }
    for i in 0..8 {
        let s = bs[i / 2];
        if s == 0 {
            continue;
        }
        let o = q + i * along;
        let (p0, p1, q0, q1) = (d[o - across] as i32, d[o - 2 * across] as i32, d[o] as i32, d[o + across] as i32);
        if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
            continue;
        }
        if s < 4 {
            let tc = TC0[s as usize - 1][ia] as i32 + 1;
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            d[o - across] = clip(p0 + delta);
            d[o] = clip(q0 - delta);
        } else {
            d[o - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            d[o] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

impl Decoder {
    #[inline]
    fn strides(&self) -> (usize, usize) {
        (self.mbw * 16 + 2 * PAD, self.mbw * 8 + PAD)
    }
    /// Indices du coin du macrobloc courant dans les plans de luma et de chroma.
    #[inline]
    fn origin(&self) -> (usize, usize) {
        let (ys, cs) = self.strides();
        ((PAD + self.m.y * 16) * ys + PAD + self.m.x * 16, (PAD / 2 + self.m.y * 8) * cs + PAD / 2 + self.m.x * 8)
    }

    pub(super) fn recon_pcm(&mut self) {
        let ((ys, cs), (oy, oc)) = (self.strides(), self.origin());
        for y in 0..16 {
            self.cur.y[oy + y * ys..oy + y * ys + 16].copy_from_slice(&self.m.pcm[y * 16..y * 16 + 16]);
        }
        for y in 0..8 {
            self.cur.cb[oc + y * cs..oc + y * cs + 8].copy_from_slice(&self.m.pcm[256 + y * 8..264 + y * 8]);
            self.cur.cr[oc + y * cs..oc + y * cs + 8].copy_from_slice(&self.m.pcm[320 + y * 8..328 + y * 8]);
        }
    }

    /// Résidu de luma des blocs non nuls.
    fn add_luma(&mut self) {
        let (ys, oy) = (self.strides().0, self.origin().0);
        for k in 0..16 {
            if self.m.nz[k] {
                idct_add(&mut self.cur.y, oy + (k / 4) * 4 * ys + (k % 4) * 4, ys, &self.m.coef[k * 16..k * 16 + 16]);
            }
        }
    }
    fn add_chroma(&mut self) {
        let (cs, oc) = (self.strides().1, self.origin().1);
        for k in 0..8 {
            if self.m.nz[16 + k] {
                let p = if k < 4 { &mut self.cur.cb } else { &mut self.cur.cr };
                idct_add(p, oc + (k % 4 / 2) * 4 * cs + (k % 2) * 4, cs, &self.m.coef[256 + k * 16..272 + k * 16]);
            }
        }
    }

    /// Macrobloc intra 4×4 (8.3.1) : chaque bloc est prédit depuis ses voisins déjà reconstruits.
    pub(super) fn recon_intra4(&mut self) {
        let (ys, oy) = (self.strides().0, self.origin().0);
        let ok = [self.intra_ok(0), self.intra_ok(1), self.intra_ok(2), self.intra_ok(3)];
        const Z: [[u8; 4]; 4] = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];
        for i in 0..16 {
            let (x, y) = (BLK_X[i] as usize, BLK_Y[i] as usize);
            let o = oy + y * 4 * ys + x * 4;
            let (left, top) = (x > 0 || ok[0], y > 0 || ok[1]);
            let corner = match (x > 0, y > 0) {
                (true, true) => true,
                (false, true) => ok[0],
                (true, false) => ok[1],
                _ => ok[3],
            };
            let right = if y == 0 { ok[if x < 3 { 1 } else { 2 }] } else { x < 3 && Z[y - 1][x + 1] < Z[y][x] };
            let d = &mut self.cur.y;
            // e : gauche de bas en haut, coin, haut puis haut-droite.
            let mut e = [128i32; 13];
            if left {
                for k in 0..4 {
                    e[3 - k] = d[o + k * ys - 1] as i32;
                }
            }
            if corner {
                e[4] = d[o - ys - 1] as i32;
            }
            if top {
                for k in 0..4 {
                    e[5 + k] = d[o - ys + k] as i32;
                }
                for k in 4..8 {
                    e[5 + k] = if right { d[o - ys + k] as i32 } else { e[8] };
                }
            }
            let (t, l) = (|k: usize| e[5 + k], |k: usize| e[3 - k]);
            let mut p = [0i32; 16];
            match self.m.ipm[i] {
                0 => {
                    for k in 0..16 {
                        p[k] = t(k % 4);
                    }
                }
                1 => {
                    for k in 0..16 {
                        p[k] = l(k / 4);
                    }
                }
                2 => {
                    let (st, sl) = (t(0) + t(1) + t(2) + t(3), l(0) + l(1) + l(2) + l(3));
                    p = [match (left, top) {
                        (true, true) => (st + sl + 4) >> 3,
                        (true, false) => (sl + 2) >> 2,
                        (false, true) => (st + 2) >> 2,
                        _ => 128,
                    }; 16];
                }
                3 => {
                    for k in 0..16 {
                        let s = k % 4 + k / 4;
                        p[k] = if s == 6 { (t(6) + 3 * t(7) + 2) >> 2 } else { (t(s) + 2 * t(s + 1) + t(s + 2) + 2) >> 2 };
                    }
                }
                4 => {
                    for k in 0..16 {
                        let c = 4 + k % 4 - k / 4;
                        p[k] = (e[c - 1] + 2 * e[c] + e[c + 1] + 2) >> 2;
                    }
                }
                5 => {
                    for k in 0..16 {
                        let (x, y) = ((k % 4) as i32, (k / 4) as i32);
                        let z = 2 * x - y;
                        // Indice dans e de p[x − (y >> 1), −1].
                        let c = (5 + x - (y >> 1)) as usize;
                        p[k] = if z < -1 {
                            (l(y as usize - 1) + 2 * l(y as usize - 2) + if y == 3 { l(0) } else { e[4] } + 2) >> 2
                        } else if z == -1 {
                            (l(0) + 2 * e[4] + t(0) + 2) >> 2
                        } else if z & 1 == 0 {
                            (e[c - 1] + e[c] + 1) >> 1
                        } else {
                            (e[c - 2] + 2 * e[c - 1] + e[c] + 2) >> 2
                        };
                    }
                }
                6 => {
                    for k in 0..16 {
                        let (x, y) = ((k % 4) as i32, (k / 4) as i32);
                        let z = 2 * y - x;
                        // Indice dans e de p[−1, y − (x >> 1)].
                        let c = (3 - y + (x >> 1)) as usize;
                        p[k] = if z < -1 {
                            (t(x as usize - 1) + 2 * t(x as usize - 2) + if x == 3 { t(0) } else { e[4] } + 2) >> 2
                        } else if z == -1 {
                            (l(0) + 2 * e[4] + t(0) + 2) >> 2
                        } else if z & 1 == 0 {
                            (e[c + 1] + e[c] + 1) >> 1
                        } else {
                            (e[c + 2] + 2 * e[c + 1] + e[c] + 2) >> 2
                        };
                    }
                }
                7 => {
                    for k in 0..16 {
                        let (y, c) = (k / 4, k % 4 + k / 4 / 2);
                        p[k] = if y & 1 == 0 { (t(c) + t(c + 1) + 1) >> 1 } else { (t(c) + 2 * t(c + 1) + t(c + 2) + 2) >> 2 };
                    }
                }
                _ => {
                    for k in 0..16 {
                        let (x, y) = (k % 4, k / 4);
                        let (z, c) = (x + 2 * y, y + x / 2);
                        p[k] = if z > 5 {
                            l(3)
                        } else if z == 5 {
                            (l(2) + 3 * l(3) + 2) >> 2
                        } else if z & 1 == 0 {
                            (l(c) + l(c + 1) + 1) >> 1
                        } else {
                            (l(c) + 2 * l(c + 1) + l(c + 2) + 2) >> 2
                        };
                    }
                }
            }
            for k in 0..16 {
                d[o + (k / 4) * ys + k % 4] = p[k] as u8;
            }
            let k = x + 4 * y;
            if self.m.nz[k] {
                idct_add(&mut self.cur.y, o, ys, &self.m.coef[k * 16..k * 16 + 16]);
            }
        }
        self.intra_chroma();
        self.add_chroma();
    }

    /// Macrobloc intra 16×16 (8.3.3).
    pub(super) fn recon_intra16(&mut self) {
        let (ys, oy) = (self.strides().0, self.origin().0);
        let (left, top) = (self.intra_ok(0), self.intra_ok(1));
        let d = &mut self.cur.y;
        match self.m.i16mode {
            0 if top => {
                for y in 0..16 {
                    d.copy_within(oy - ys..oy - ys + 16, oy + y * ys);
                }
            }
            1 if left => {
                for y in 0..16 {
                    let v = d[oy + y * ys - 1];
                    d[oy + y * ys..oy + y * ys + 16].fill(v);
                }
            }
            3 if left && top => {
                let (t, l) = (|x: i32| d[(oy - ys).wrapping_add_signed(x as isize)] as i32, |y: i32| d[(oy - 1).wrapping_add_signed(y as isize * ys as isize)] as i32);
                let (mut h, mut v) = (0, 0);
                for k in 0..8 {
                    h += (k + 1) * (t(8 + k) - t(6 - k));
                    v += (k + 1) * (l(8 + k) - l(6 - k));
                }
                let (a, b, c) = (16 * (l(15) + t(15)), (5 * h + 32) >> 6, (5 * v + 32) >> 6);
                for y in 0..16 {
                    for x in 0..16 {
                        d[oy + y as usize * ys + x as usize] = clip((a + b * (x - 7) + c * (y - 7) + 16) >> 5);
                    }
                }
            }
            _ => {
                let st: u32 = (0..16).map(|x| d[oy - ys + x] as u32).sum();
                let sl: u32 = (0..16).map(|y| d[oy + y * ys - 1] as u32).sum();
                let v = match (left, top) {
                    (true, true) => (st + sl + 16) >> 5,
                    (true, false) => (sl + 8) >> 4,
                    (false, true) => (st + 8) >> 4,
                    _ => 128,
                } as u8;
                for y in 0..16 {
                    d[oy + y * ys..oy + y * ys + 16].fill(v);
                }
            }
        }
        self.add_luma();
        self.intra_chroma();
        self.add_chroma();
    }

    /// Prédiction intra de la chroma (8.3.4).
    fn intra_chroma(&mut self) {
        let (cs, oc) = (self.strides().1, self.origin().1);
        let (left, top) = (self.intra_ok(0), self.intra_ok(1));
        let mode = self.m.cmode;
        for d in [&mut self.cur.cb, &mut self.cur.cr] {
            match mode {
                1 if left => {
                    for y in 0..8 {
                        let v = d[oc + y * cs - 1];
                        d[oc + y * cs..oc + y * cs + 8].fill(v);
                    }
                }
                2 if top => {
                    for y in 0..8 {
                        d.copy_within(oc - cs..oc - cs + 8, oc + y * cs);
                    }
                }
                3 if left && top => {
                    let (t, l) = (|x: i32| d[(oc - cs).wrapping_add_signed(x as isize)] as i32, |y: i32| d[(oc - 1).wrapping_add_signed(y as isize * cs as isize)] as i32);
                    let (mut h, mut v) = (0, 0);
                    for k in 0..4 {
                        h += (k + 1) * (t(4 + k) - t(2 - k));
                        v += (k + 1) * (l(4 + k) - l(2 - k));
                    }
                    let (a, b, c) = (16 * (l(7) + t(7)), (34 * h + 32) >> 6, (34 * v + 32) >> 6);
                    for y in 0..8 {
                        for x in 0..8 {
                            d[oc + y as usize * cs + x as usize] = clip((a + b * (x - 3) + c * (y - 3) + 16) >> 5);
                        }
                    }
                }
                _ => {
                    // DC par bloc 4×4 : les blocs du bord préfèrent le voisin de leur côté.
                    for k in 0..4 {
                        let (x, y) = ((k & 1) * 4, (k >> 1) * 4);
                        let st: u32 = if top { (0..4).map(|i| d[oc - cs + x + i] as u32).sum() } else { 0 };
                        let sl: u32 = if left { (0..4).map(|i| d[oc + (y + i) * cs - 1] as u32).sum() } else { 0 };
                        let (use_t, use_l) = match k {
                            1 => (top, left && !top),
                            2 => (top && !left, left),
                            _ => (top, left),
                        };
                        let v = match (use_t, use_l) {
                            (true, true) => (st + sl + 4) >> 3,
                            (true, false) => (st + 2) >> 2,
                            (false, true) => (sl + 2) >> 2,
                            _ => 128,
                        } as u8;
                        for j in 0..4 {
                            d[oc + (y + j) * cs + x..oc + (y + j) * cs + x + 4].fill(v);
                        }
                    }
                }
            }
        }
    }

    /// Macrobloc inter : compensation de mouvement par zones de mouvement uniforme, puis résidu.
    pub(super) fn recon_inter(&mut self) {
        let b0 = (self.m.y * 4) * self.mbw * 4 + self.m.x * 4;
        let w4 = self.mbw * 4;
        let c = &self.cur;
        let same = |a: usize, b: usize| c.refi[0][a] == c.refi[0][b] && c.refi[1][a] == c.refi[1][b] && c.mv[0][a] == c.mv[0][b] && c.mv[1][a] == c.mv[1][b];
        let quad = |q: usize| {
            let b = b0 + (q >> 1) * 2 * w4 + (q & 1) * 2;
            same(b, b + 1) && same(b, b + w4) && same(b, b + w4 + 1)
        };
        let uniform = [quad(0), quad(1), quad(2), quad(3)];
        if uniform == [true; 4] && same(b0, b0 + 2) && same(b0, b0 + 2 * w4) && same(b0, b0 + 2 * w4 + 2) {
            self.mc(0, 0, 16, 16);
        } else {
            for q in 0..4 {
                let (x, y) = ((q & 1) * 8, (q >> 1) * 8);
                if uniform[q] {
                    self.mc(x, y, 8, 8);
                } else {
                    for k in 0..4 {
                        self.mc(x + (k & 1) * 4, y + (k >> 1) * 4, 4, 4);
                    }
                }
            }
        }
        if self.m.cbp != 0 {
            self.add_luma();
            self.add_chroma();
        }
    }

    /// Prédiction inter du rectangle (x, y, w, h), en pixels de luma dans le macrobloc.
    fn mc(&mut self, x: usize, y: usize, w: usize, h: usize) {
        let ((ys, cs), (oy, oc)) = (self.strides(), self.origin());
        let b = (self.m.y * 4 + y / 4) * self.mbw * 4 + self.m.x * 4 + x / 4;
        let (pw, ph) = ((self.mbw * 16) as i32, (self.mbh * 16) as i32);
        let (px, py) = ((self.m.x * 16 + x) as i32, (self.m.y * 16 + y) as i32);
        let mut luma = [[0u8; 256]; 2];
        let mut chroma = [[[0u8; 64]; 2]; 2];
        let mut refs = [-1i32; 2];
        for l in 0..2 {
            let r = self.cur.refi[l][b];
            if r < 0 {
                continue;
            }
            refs[l] = r as i32;
            let (mv, p) = (self.cur.mv[l][b], &self.pics[self.s.rl[l][r as usize]]);
            // Hors de l'image, les échantillons répètent le bord : la position se borne aux marges.
            let (ix, iy) = ((px + (mv[0] as i32 >> 2)).clamp(-19, pw + 2), (py + (mv[1] as i32 >> 2)).clamp(-19, ph + 2));
            let o = ((PAD as i32 + iy) * ys as i32 + PAD as i32 + ix) as usize;
            luma_mc(&p.y, o, ys, (mv[0] & 3) as usize, (mv[1] & 3) as usize, w, h, &mut luma[l]);
            let (ix, iy) = ((px / 2 + (mv[0] as i32 >> 3)).clamp(-9, pw / 2 + 1), (py / 2 + (mv[1] as i32 >> 3)).clamp(-9, ph / 2 + 1));
            let o = ((PAD as i32 / 2 + iy) * cs as i32 + PAD as i32 / 2 + ix) as usize;
            chroma_mc(&p.cb, o, cs, (mv[0] & 7) as u32, (mv[1] & 7) as u32, w / 2, h / 2, &mut chroma[0][l]);
            chroma_mc(&p.cr, o, cs, (mv[0] & 7) as u32, (mv[1] & 7) as u32, w / 2, h / 2, &mut chroma[1][l]);
        }
        // Poids : explicites par référence, ou implicites (deux références seulement) d'après les dates.
        let s = &self.s;
        let both = refs[0] >= 0 && refs[1] >= 0;
        let mut wl = None;
        let mut wc = [None; 2];
        if s.wmode == 1 {
            let get = |l: usize| if refs[l] >= 0 { s.wt[l].get(refs[l] as usize).copied().unwrap_or_default() } else { Wt::default() };
            let (a, b) = (get(0), get(1));
            wl = Some((s.ldenom, [a.l, b.l]));
            wc = [Some((s.cdenom, [a.c[0], b.c[0]])), Some((s.cdenom, [a.c[1], b.c[1]]))];
        } else if s.wmode == 2 && both {
            let (w0, w1) = s.implicit[refs[0] as usize * s.nref[1] + refs[1] as usize];
            wl = Some((5, [(w0, 0), (w1, 0)]));
            wc = [wl; 2];
        }
        let pa = |l: usize| (refs[l] >= 0).then_some(l);
        blend(&mut self.cur.y, oy + y * ys + x, ys, w, h, pa(0).map(|l| &luma[l][..]), pa(1).map(|l| &luma[l][..]), 16, wl);
        let o = oc + y / 2 * cs + x / 2;
        blend(&mut self.cur.cb, o, cs, w / 2, h / 2, pa(0).map(|l| &chroma[0][l][..]), pa(1).map(|l| &chroma[0][l][..]), 8, wc[0]);
        blend(&mut self.cur.cr, o, cs, w / 2, h / 2, pa(0).map(|l| &chroma[1][l][..]), pa(1).map(|l| &chroma[1][l][..]), 8, wc[1]);
    }

    /// Force du filtre entre deux blocs 4×4 voisins (8.7.2.1) : p et q indices de blocs, a et b leurs macroblocs.
    #[inline]
    fn strength(&self, p: usize, q: usize, a: usize, b: usize, mb_edge: bool) -> u8 {
        if (self.mbi[a].ty | self.mbi[b].ty) & T_INTRA != 0 {
            return if mb_edge { 4 } else { 3 };
        }
        if self.nnz[p] != 0 || self.nnz[q] != 0 {
            return 2;
        }
        let c = &self.cur;
        let (p0, p1, q0, q1) = (c.refu[0][p], c.refu[1][p], c.refu[0][q], c.refu[1][q]);
        let far = |a: [i16; 2], b: [i16; 2]| (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4;
        let straight = far(c.mv[0][p], c.mv[0][q]) || far(c.mv[1][p], c.mv[1][q]);
        let cross = far(c.mv[0][p], c.mv[1][q]) || far(c.mv[1][p], c.mv[0][q]);
        let d = if !((p0 == q0 && p1 == q1) || (p0 == q1 && p1 == q0)) {
            true
        } else if p0 != p1 {
            if p0 == q0 {
                straight
            } else {
                cross
            }
        } else {
            straight && cross
        };
        d as u8
    }

    /// Filtre de blocs de toute l'image (8.7), macrobloc par macrobloc dans l'ordre de la norme.
    pub(super) fn deblock(&mut self) {
        if self.slices.iter().all(|s| s.idc == 1) {
            return;
        }
        let (ys, cs) = self.strides();
        let (w, w4) = (self.mbw, self.mbw * 4);
        for mb in 0..self.mbw * self.mbh {
            let me = self.mbi[mb];
            let sl = self.slices[me.slice as usize];
            if sl.idc == 1 {
                continue;
            }
            let (x, y) = (mb % w, mb / w);
            let b0 = y * 4 * w4 + x * 4;
            let (oy, oc) = ((PAD + y * 16) * ys + PAD + x * 16, (PAD / 2 + y * 8) * cs + PAD / 2 + x * 8);
            let qpc = |m: &MbI| QPC[(m.qp as i32 + self.slices[m.slice as usize].cqp).clamp(0, 51) as usize] as i32;
            for dir in 0..2 {
                // dir 0 : bords verticaux (voisin de gauche), 1 : bords horizontaux (voisin du haut).
                let nb = if dir == 0 { (x > 0).then(|| mb - 1) } else { (y > 0).then(|| mb - w) };
                let nb = nb.filter(|&n| sl.idc != 2 || self.mbi[n].slice == me.slice);
                for e in 0..4 {
                    let other = if e == 0 {
                        match nb {
                            Some(n) => n,
                            None => continue,
                        }
                    } else {
                        mb
                    };
                    let mut bs = [0u8; 4];
                    for k in 0..4 {
                        let (q, p) = if dir == 0 { (b0 + k * w4 + e, (b0 + k * w4 + e).wrapping_sub(1)) } else { (b0 + e * w4 + k, (b0 + e * w4 + k).wrapping_sub(w4)) };
                        bs[k] = self.strength(p, q, other, mb, e == 0);
                    }
                    if bs == [0; 4] {
                        continue;
                    }
                    let o = self.mbi[other];
                    let qp = (o.qp as i32 + me.qp as i32 + 1) >> 1;
                    let (q, across, along) = if dir == 0 { (oy + e * 4, 1, ys) } else { (oy + e * 4 * ys, ys, 1) };
                    edge_luma(&mut self.cur.y, q, across, along, bs, qp, sl.alpha, sl.beta);
                    if e & 1 == 0 {
                        let qp = (qpc(&o) + qpc(&me) + 1) >> 1;
                        let (q, across, along) = if dir == 0 { (oc + e * 2, 1, cs) } else { (oc + e * 2 * cs, cs, 1) };
                        edge_chroma(&mut self.cur.cb, q, across, along, bs, qp, sl.alpha, sl.beta);
                        edge_chroma(&mut self.cur.cr, q, across, along, bs, qp, sl.alpha, sl.beta);
                    }
                }
            }
        }
    }
}
