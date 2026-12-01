//! Copies de l'EFB : vers une texture en mémoire vive (tous les formats) ou vers l'image affichée (YUYV), puis effacement.
use super::{Gx, EFB_H, EFB_W};

struct Shared<T>(*mut T);
// SAFETY : chaque fil n'écrit que ses lignes.
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Luminance et chrominance (BT.601), comme le circuit de copie.
pub fn yuv(c: u32) -> (u32, u32, u32) {
    let (r, g, b) = ((c & 255) as i32, (c >> 8 & 255) as i32, (c >> 16 & 255) as i32);
    let y = (263 * r + 516 * g + 100 * b + 512 >> 10) + 16;
    let u = (-152 * r - 297 * g + 450 * b + 512 >> 10) + 128;
    let v = (450 * r - 377 * g - 73 * b + 512 >> 10) + 128;
    (y.clamp(0, 255) as u32, u.clamp(0, 255) as u32, v.clamp(0, 255) as u32)
}

pub fn run(g: &mut Gx, ram: &mut [u8]) {
    let v = g.bp[0x52];
    let (x0, y0) = ((g.bp[0x49] & 0x3FF) as usize, (g.bp[0x49] >> 10 & 0x3FF) as usize);
    let (w, h) = ((g.bp[0x4A] & 0x3FF) as usize + 1, (g.bp[0x4A] >> 10 & 0x3FF) as usize + 1);
    let dst = ((g.bp[0x4B] & 0xFF_FFFF) << 5) as usize & 0x01FF_FFE0;
    let stride = ((g.bp[0x4D] & 0x3FF) << 5) as usize;
    let fmt = g.bp[0x43] & 7;
    if v >> 14 & 1 != 0 {
        xfb(g, ram, x0, y0, w, h, dst, stride, v);
    } else {
        texture(g, ram, x0, y0, w, h, dst, stride, v, fmt);
    }
    if v >> 11 & 1 != 0 {
        // Effacement de la zone copiée, selon les masques d'écriture.
        let (ar, gb) = (g.bp[0x4F], g.bp[0x50]);
        let c = ar & 255 | (gb >> 8 & 255) << 8 | (gb & 255) << 16 | (ar >> 8 & 255) << 24;
        let c = super::raster::quant(fmt, c);
        let z = g.bp[0x51] & 0xFF_FFFF;
        let (cw, aw, zw) = (g.bp[0x41] >> 3 & 1 != 0, g.bp[0x41] >> 4 & 1 != 0, g.bp[0x40] >> 4 & 1 != 0);
        let keep = if cw { 0 } else { 0xFF_FFFF } | if aw { 0 } else { 0xFF00_0000 };
        let e = g.back.efb();
        for y in y0..(y0 + h).min(EFB_H) {
            let r = y * EFB_W + x0.min(EFB_W)..y * EFB_W + (x0 + w).min(EFB_W);
            if keep == 0 {
                e.color[r.clone()].fill(c);
            } else if keep != 0xFFFF_FFFF {
                for p in &mut e.color[r.clone()] {
                    *p = *p & keep | c & !keep;
                }
            }
            if zw {
                e.z[r].fill(z);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn xfb(g: &mut Gx, ram: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, dst: usize, stride: usize, v: u32) {
    let f = (g.bp[0x53], g.bp[0x54]);
    // Filtre vertical : ligne précédente, courante, suivante (somme 64).
    let k = [(f.0 & 63) + (f.0 >> 6 & 63), (f.0 >> 12 & 63) + (f.0 >> 18 & 63) + (f.1 & 63), (f.1 >> 6 & 63) + (f.1 >> 12 & 63)];
    let gamma = match v >> 7 & 3 {
        0 => None,
        1 => Some(1.0 / 1.7f64),
        _ => Some(1.0 / 2.2),
    };
    let lut: Option<Vec<u8>> = gamma.map(|e| (0..256).map(|i| ((i as f64 / 255.0).powf(e) * 255.0 + 0.5) as u8).collect());
    let ys = (g.bp[0x4E] & 0x1FF).max(1) as usize;
    let lines = if v >> 10 & 1 != 0 && ys < 256 { ((h - 1) * 256 / ys) + 1 } else { h };
    let top = v & 1 != 0;
    let bottom = v & 2 != 0;
    let color: *mut u32 = g.back.efb().color.as_mut_ptr();
    let w = w.min(EFB_W - x0.min(EFB_W)) & !1;
    let at = |y: i64| -> usize {
        let lo = if top { y0 as i64 } else { 0 };
        let hi = if bottom { (y0 + h) as i64 - 1 } else { EFB_H as i64 - 1 };
        (y.clamp(lo, hi.max(lo)).min(EFB_H as i64 - 1)) as usize * EFB_W
    };
    if dst + 2 * w > ram.len() || stride < 2 * w {
        return;
    }
    let lines = lines.min((ram.len() - dst - 2 * w) / stride + 1);
    let (src, out) = (&Shared(color), &Shared(ram.as_mut_ptr()));
    // Bandes de 16 lignes.
    g.back.par(lines.div_ceil(16), &|band| {
        let mut row = vec![0u32; w];
        for l in band * 16..(band * 16 + 16).min(lines) {
            let y = (if lines == h { l } else { l * ys / 256 } + y0) as i64;
            let (a, b, c) = (at(y - 1), at(y), at(y + 1));
            // SAFETY : lignes de l'EFB, et lignes distinctes de la mémoire vive (bornées ci-dessus).
            let line = |o: usize| unsafe { std::slice::from_raw_parts(src.get().add(o + x0) as *const u32, w) };
            let (pa, pb, pc) = (line(a), line(b), line(c));
            if k == [0, 64, 0] && lut.is_none() {
                row.copy_from_slice(pb);
            } else {
                // Deux voies par mot : R et B, puis V.
                const M: u32 = 0x00FF_00FF;
                for x in 0..w {
                    let (p, q, r) = (pa[x], pb[x], pc[x]);
                    let rb = ((p & M) * k[0] + (q & M) * k[1] + (r & M) * k[2]) >> 6 & 0x03FF_03FF;
                    let gg = ((p >> 8 & 255) * k[0] + (q >> 8 & 255) * k[1] + (r >> 8 & 255) * k[2]) >> 6;
                    let (cr, cb, cg) = ((rb & 0x3FF).min(255), (rb >> 16).min(255), gg.min(255));
                    row[x] = match &lut {
                        Some(t) => t[cr as usize] as u32 | (t[cg as usize] as u32) << 8 | (t[cb as usize] as u32) << 16,
                        None => cr | cg << 8 | cb << 16,
                    };
                }
            }
            let d = unsafe { std::slice::from_raw_parts_mut(out.get().add(dst + l * stride), 2 * w) };
            for (o, p) in d.chunks_exact_mut(4).zip(row.chunks_exact(2)) {
                let (p, q) = (yuv(p[0]), yuv(p[1]));
                o[0] = p.0 as u8;
                o[1] = ((p.1 + q.1) / 2) as u8;
                o[2] = q.0 as u8;
                o[3] = ((p.2 + q.2) / 2) as u8;
            }
        }
    });
    g.xfb = Some((dst as u32, w as u32, lines as u32));
}

#[allow(clippy::too_many_arguments)]
fn texture(g: &mut Gx, ram: &mut [u8], x0: usize, y0: usize, w: usize, h: usize, dst: usize, stride: usize, v: u32, pf: u32) {
    let fmt = v >> 4 & 7 | v & 8;
    let half = v >> 9 & 1 != 0;
    let intensity = v >> 15 & 1 != 0;
    let depth = pf == 3;
    let (ow, oh) = if half { (w / 2, h / 2) } else { (w, h) };
    if ow == 0 || oh == 0 {
        return;
    }
    let e: *const super::raster::Efb = g.back.efb();
    // SAFETY : l'EFB n'est pas modifié pendant la copie.
    let e: &super::raster::Efb = unsafe { &*e };
    // Pixels lus : couleur, ou profondeur.
    let get = |x: usize, y: usize| -> u32 {
        let i = (y0 + y).min(EFB_H - 1) * EFB_W + (x0 + x).min(EFB_W - 1);
        if depth {
            e.z[i]
        } else {
            e.color[i]
        }
    };
    let px = |x: usize, y: usize| -> u32 {
        let (x, y) = (x.min(ow - 1), y.min(oh - 1));
        if !half {
            return get(x, y);
        }
        if depth {
            return get(2 * x, 2 * y);
        }
        let p = [get(2 * x, 2 * y), get(2 * x + 1, 2 * y), get(2 * x, 2 * y + 1), get(2 * x + 1, 2 * y + 1)];
        (0..4).fold(0, |o, j| o | (p.iter().map(|c| c >> (8 * j) & 255).sum::<u32>() >> 2) << (8 * j))
    };
    // Alpha lu comme 255 si l'EFB n'en a pas.
    let col = |x: usize, y: usize| -> [u32; 4] {
        let c = px(x, y);
        if depth {
            // Z : R poids fort, V milieu, B poids faible.
            return [c >> 16 & 255, c >> 8 & 255, c & 255, 255];
        }
        [c & 255, c >> 8 & 255, c >> 16 & 255, if pf == 1 { c >> 24 } else { 255 }]
    };
    let lum = |x: usize, y: usize| -> [u32; 4] {
        let c = px(x, y);
        let (yy, _, _) = yuv(c);
        [yy, yy, yy, if pf == 1 { c >> 24 } else { 255 }]
    };
    let use_lum = intensity && !depth && fmt < 4;
    let src = |x: usize, y: usize| if use_lum { lum(x, y) } else { col(x, y) };
    // (bloc, octets par bloc)
    let (bw, bh, bytes) = match fmt {
        0 => (8, 8, 32),
        1 | 2 | 7 | 8 | 9 | 10 => (8, 4, 32),
        6 => (4, 4, 64),
        _ => (4, 4, 32),
    };
    let total = ram.len();
    let out = &Shared(ram.as_mut_ptr());
    let rows = oh.div_ceil(bh);
    // Rangées qui se chevauchent, ou petite copie : un seul fil.
    let chunk = if stride >= ow.div_ceil(bw) * bytes && ow * oh > 2048 { 4 } else { rows };
    let row = |by: usize| {
        let mut buf = [0u8; 64];
        let mut d = dst + by * stride;
        for bx in 0..ow.div_ceil(bw) {
            if d + bytes > total {
                return;
            }
            for y in 0..bh {
                for x in 0..bw {
                    let c = src(bx * bw + x, by * bh + y);
                    let i = y * bw + x;
                    let put16 = |buf: &mut [u8; 64], v: u32| {
                        buf[2 * i] = (v >> 8) as u8;
                        buf[2 * i + 1] = v as u8;
                    };
                    match fmt {
                        // R4 (Z4 : poids fort).
                        0 => {
                            let n = (c[0] >> 4) as u8;
                            if i & 1 == 0 {
                                buf[i / 2] = n << 4;
                            } else {
                                buf[i / 2] |= n;
                            }
                        }
                        1 | 8 => buf[i] = c[0] as u8,
                        2 => buf[i] = (c[3] & 0xF0 | c[0] >> 4) as u8,
                        3 => {
                            if depth {
                                // Z16.
                                put16(&mut buf, c[0] << 8 | c[1]);
                            } else {
                                put16(&mut buf, c[3] << 8 | c[0]);
                            }
                        }
                        4 => put16(&mut buf, (c[0] >> 3) << 11 | (c[1] >> 2) << 5 | c[2] >> 3),
                        5 => put16(&mut buf, if c[3] >= 0xE0 { 0x8000 | (c[0] >> 3) << 10 | (c[1] >> 3) << 5 | c[2] >> 3 } else { (c[3] >> 5) << 12 | (c[0] >> 4) << 8 | (c[1] >> 4) << 4 | c[2] >> 4 }),
                        6 => {
                            buf[2 * i] = c[3] as u8;
                            buf[2 * i + 1] = c[0] as u8;
                            buf[32 + 2 * i] = c[1] as u8;
                            buf[32 + 2 * i + 1] = c[2] as u8;
                        }
                        7 => buf[i] = c[3] as u8,
                        9 => buf[i] = c[1] as u8,
                        10 => buf[i] = c[2] as u8,
                        11 => put16(&mut buf, c[1] << 8 | c[0]),
                        12 => put16(&mut buf, c[2] << 8 | c[1]),
                        _ => put16(&mut buf, c[0]),
                    }
                }
            }
            // SAFETY : borné, rangées distinctes entre les fils.
            unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), out.get().add(d), bytes) };
            d += bytes;
        }
    };
    g.back.par(rows.div_ceil(chunk), &|i| (i * chunk..((i + 1) * chunk).min(rows)).for_each(row));
    g.textures.invalidate();
}
