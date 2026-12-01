//! Textures du PowerVR2 : tous les formats ramenés à 0xAARRGGBB, gardés tant que leur mémoire ne change pas.
use std::collections::HashMap;
use std::sync::Arc;

pub const VRAM: usize = 0x80_0000;
/// Tranche suivie par les écritures en mémoire vidéo.
pub const PAGE: usize = 12;

pub struct Tex {
    pub w: usize,
    pub h: usize,
    /// Niveaux : [0] = le plus grand.
    pub levels: Vec<Vec<u32>>,
    pub bump: bool,
    /// Largeur lue d'une ligne à l'autre (textures à pas variable : plus petite que `w`).
    pub stride: usize,
    /// Image dessinée par le processeur graphique prise comme texture (numéro, ligne et colonne de départ).
    pub image: Option<(u64, u32, u32)>,
}

struct Entry {
    tex: Arc<Tex>,
    start: usize,
    end: usize,
    stamp: u32,
    pal: u64,
    used: u32,
}

#[derive(Default)]
pub struct Cache {
    map: HashMap<(u32, u32, u32), Entry>,
    pub decoded: u64,
}

#[inline]
fn e5(v: u32) -> u32 {
    v << 3 | v >> 2
}
#[inline]
pub fn argb1555(v: u32) -> u32 {
    (if v & 0x8000 != 0 { 0xFF00_0000 } else { 0 }) | e5(v >> 10 & 31) << 16 | e5(v >> 5 & 31) << 8 | e5(v & 31)
}
#[inline]
pub fn rgb565(v: u32) -> u32 {
    let g = v >> 5 & 63;
    0xFF00_0000 | e5(v >> 11 & 31) << 16 | (g << 2 | g >> 4) << 8 | e5(v & 31)
}
#[inline]
pub fn argb4444(v: u32) -> u32 {
    ((v >> 12 & 15) << 24 | (v >> 8 & 15) << 16 | (v >> 4 & 15) << 8 | v & 15) * 17
}
fn yuv(y: i32, u: i32, v: i32) -> u32 {
    let (u, v) = (u - 128, v - 128);
    let c = |x: i32| x.clamp(0, 255) as u32;
    let r = y + v * 11 / 8;
    let g = y - (u * 11 + v * 22) / 32;
    let b = y + u * 110 / 64;
    0xFF00_0000 | c(r) << 16 | c(g) << 8 | c(b)
}

fn color(fmt: u32, v: u32) -> u32 {
    match fmt {
        1 => rgb565(v),
        2 => argb4444(v),
        // Relief : angles gardés tels quels.
        4 => v,
        _ => argb1555(v),
    }
}

/// Position d'un texel dans l'ordre entrelacé : table par axe (y dans les bits pairs).
pub fn twiddle_tables(w: usize, h: usize) -> (Vec<u32>, Vec<u32>) {
    let f = |v: usize, other: usize, first: bool| -> u32 {
        let (mut r, mut sh, mut v) = (0u32, 0, v as u32);
        let (mut mine, mut theirs) = (if first { h } else { w }, other);
        // Les bits des deux axes alternent (y d'abord) tant que les deux en ont.
        while mine > 1 || theirs > 1 {
            for k in 0..2 {
                let me = (k == 0) == first;
                if me && mine > 1 {
                    r |= (v & 1) << sh;
                    v >>= 1;
                    sh += 1;
                    mine >>= 1;
                } else if !me && theirs > 1 {
                    sh += 1;
                    theirs >>= 1;
                }
            }
        }
        r
    };
    ((0..w).map(|x| f(x, h, false)).collect(), (0..h).map(|y| f(y, w, true)).collect())
}

pub struct Source<'a> {
    pub vram: &'a [u8],
    pub palette: &'a [u32; 1024],
    pub pal_ctrl: u32,
    pub text_control: u32,
    pub stamps: &'a [u32],
}

fn pal_color(s: &Source, i: u32) -> u32 {
    let v = s.palette[i as usize & 1023];
    match s.pal_ctrl & 3 {
        0 => argb1555(v),
        1 => rgb565(v),
        2 => argb4444(v),
        _ => v,
    }
}

/// Octets de la texture : (début, longueur).
pub fn extent(tcw: u32, tsp: u32, stride: usize) -> (usize, usize) {
    let (w, h) = (8usize << (tsp >> 3 & 7), 8usize << (tsp & 7));
    let start = ((tcw & 0x1F_FFFF) as usize) << 3 & (VRAM - 1);
    let mip = tcw >> 31 != 0 && tcw >> 26 & 1 == 0 || tcw >> 31 != 0 && matches!(tcw >> 27 & 7, 5 | 6);
    let fmt = tcw >> 27 & 7;
    let w = if stride != 0 { stride } else { w };
    let texels = if mip { w * w * 4 / 3 + 8 } else { w * h };
    let len = if tcw >> 30 & 1 != 0 {
        2048 + texels / 4 + 8
    } else {
        match fmt {
            5 => texels / 2 + 8,
            6 => texels + 8,
            _ => texels * 2 + 8,
        }
    };
    (start, len)
}

pub fn decode(s: &Source, tcw: u32, tsp: u32) -> Tex {
    let fmt = tcw >> 27 & 7;
    let pal = matches!(fmt, 5 | 6);
    let vq = tcw >> 30 & 1 != 0;
    let planar = !pal && tcw >> 26 & 1 != 0;
    let mip = tcw >> 31 != 0 && !planar;
    let (w, mut h) = (8usize << (tsp >> 3 & 7), 8usize << (tsp & 7));
    if mip {
        h = w;
    }
    let start = ((tcw & 0x1F_FFFF) as usize) << 3;
    let stride = if planar && tcw >> 25 & 1 != 0 { (s.text_control as usize & 31) * 32 } else { 0 };
    let at8 = |a: usize| s.vram[a & (VRAM - 1)] as u32;
    let at16 = |a: usize| at8(a) | at8(a + 1) << 8;
    let mut levels = Vec::new();
    let mut side = w;
    loop {
        let (lw, lh) = if mip { (side, side) } else { (w, h) };
        // Début du niveau : les plus petits d'abord.
        let texels_before = if mip { (lw * lw - 1) / 3 } else { 0 };
        let mut out = vec![0u32; lw * lh];
        if planar {
            let row = if stride != 0 { stride } else { lw };
            let lw2 = lw.min(row);
            if vq {
                // Dictionnaire sans entrelacement : chaque octet vaut quatre texels d'affilée.
                for y in 0..lh {
                    for x in 0..lw2 {
                        let k = at8(start + 2048 + (y * row + x) / 4) as usize;
                        let v = at16(start + k * 8 + (x & 3) * 2);
                        out[y * lw + x] = if fmt == 3 {
                            let (a, b) = (at16(start + k * 8 + (x & 2) * 2), at16(start + k * 8 + (x & 2 | 1) * 2));
                            yuv((v >> 8) as i32, (a & 255) as i32, (b & 255) as i32)
                        } else {
                            color(fmt, v)
                        };
                    }
                }
            } else if fmt == 3 {
                for y in 0..lh {
                    for x in (0..lw2).step_by(2) {
                        let a = start + (y * row + x) * 2;
                        let (p, q) = (at16(a), at16(a + 2));
                        for (k, t) in [p, q].into_iter().enumerate() {
                            if x + k < lw {
                                out[y * lw + x + k] = yuv((t >> 8) as i32, (p & 255) as i32, (q & 255) as i32);
                            }
                        }
                    }
                }
            } else {
                for y in 0..lh {
                    for x in 0..lw2 {
                        out[y * lw + x] = color(fmt, at16(start + (y * row + x) * 2));
                    }
                }
            }
        } else if vq {
            let off = match lw {
                1 => 0,
                _ if mip => 1 + (lw * lw / 4 - 1) / 3,
                _ => 0,
            };
            let (hw, hh) = ((lw / 2).max(1), (lh / 2).max(1));
            let (tx, ty) = twiddle_tables(hw, hh);
            for y in 0..lh {
                for x in 0..lw {
                    let k = at8(start + 2048 + off + (tx[x / 2] + ty[y / 2]) as usize) as usize;
                    let sub = (x & 1) * 2 + (y & 1);
                    let v = at16(start + k * 8 + sub * 2);
                    out[y * lw + x] = match fmt {
                        3 => {
                            let (a, b) = (at16(start + k * 8 + (y & 1) * 2), at16(start + k * 8 + (2 + (y & 1)) * 2));
                            yuv((v >> 8) as i32, (a & 255) as i32, (b & 255) as i32)
                        }
                        _ => color(fmt, v),
                    };
                }
            }
        } else {
            let (tx, ty) = twiddle_tables(lw, lh);
            match fmt {
                5 => {
                    // 4 bits par texel ; niveaux : 1 texel inutilisé avant le premier.
                    let base = if mip { texels_before + 3 } else { 0 };
                    let bank = tcw >> 21 & 63;
                    for y in 0..lh {
                        for x in 0..lw {
                            let i = base + (tx[x] + ty[y]) as usize;
                            let v = at8(start + i / 2) >> (4 * (i & 1)) & 15;
                            out[y * lw + x] = pal_color(s, bank << 4 | v);
                        }
                    }
                }
                6 => {
                    let base = if mip { texels_before + 3 } else { 0 };
                    let bank = tcw >> 25 & 3;
                    for y in 0..lh {
                        for x in 0..lw {
                            let v = at8(start + base + (tx[x] + ty[y]) as usize);
                            out[y * lw + x] = pal_color(s, bank << 8 | v);
                        }
                    }
                }
                3 => {
                    let base = if mip { texels_before * 2 + 6 } else { 0 };
                    let get = |x: usize, y: usize| at16(start + base + 2 * (tx[x] + ty[y]) as usize);
                    for y in 0..lh {
                        for x in 0..lw {
                            if lw == 1 {
                                // Le niveau 1 × 1 est en 565.
                                out[0] = rgb565(get(0, 0));
                                continue;
                            }
                            let (a, b) = (get(x & !1, y), get(x | 1, y));
                            let v = if x & 1 == 0 { a } else { b };
                            out[y * lw + x] = yuv((v >> 8) as i32, (a & 255) as i32, (b & 255) as i32);
                        }
                    }
                }
                _ => {
                    let base = if mip { texels_before * 2 + 6 } else { 0 };
                    for y in 0..lh {
                        for x in 0..lw {
                            out[y * lw + x] = color(fmt, at16(start + base + 2 * (tx[x] + ty[y]) as usize));
                        }
                    }
                }
            }
        }
        levels.push(out);
        if !mip || side == 1 {
            break;
        }
        side /= 2;
    }
    Tex { w, h, levels, bump: fmt == 4, stride, image: None }
}

impl Cache {
    /// Texture des paramètres donnés, décodée si sa mémoire (ou sa palette) a changé.
    pub fn get(&mut self, s: &Source, tcw: u32, tsp: u32, frame: u32) -> Arc<Tex> {
        let fmt = tcw >> 27 & 7;
        let stride = if tcw >> 25 & 3 == 3 && !matches!(fmt, 5 | 6) { s.text_control & 31 } else { 0 };
        let key = (tcw, tsp & 63, stride);
        let pal = match fmt {
            5 | 6 => {
                let (a, n) = if fmt == 5 { ((tcw >> 21 & 63) as usize * 16, 16) } else { ((tcw >> 25 & 3) as usize * 256, 256) };
                let mut h = s.pal_ctrl as u64 & 3;
                for &v in &s.palette[a..a + n] {
                    h = (h ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h ^= h >> 29;
                }
                h | 1
            }
            _ => 0,
        };
        if let Some(e) = self.map.get_mut(&key) {
            if e.used == frame || (e.pal == pal && s.stamps[e.start..e.end].iter().all(|&x| x < e.stamp)) {
                if e.pal == pal {
                    e.used = frame;
                    return e.tex.clone();
                }
            }
        }
        let (a, len) = extent(tcw, tsp, stride as usize * 32);
        let (start, end) = (a >> PAGE, ((a + len - 1) >> PAGE).min((VRAM >> PAGE) - 1) + 1);
        let tex = Arc::new(decode(s, tcw, tsp));
        self.decoded += 1;
        self.map.insert(key, Entry { tex: tex.clone(), start, end, stamp: frame, pal, used: frame });
        tex
    }
    /// Oublie les textures qui n'ont pas servi depuis longtemps.
    pub fn trim(&mut self, frame: u32) {
        if frame % 64 == 0 {
            self.map.retain(|_, e| frame.wrapping_sub(e.used) < 600);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entrelacement() {
        // Carré : y dans les bits pairs, x dans les bits impairs.
        let (x, y) = twiddle_tables(8, 8);
        assert_eq!((x[1], x[2], x[7]), (2, 8, 42));
        assert_eq!((y[1], y[2], y[7]), (1, 4, 21));
        // Rectangle 16 × 8 : le bit de trop est en ligne.
        let (x, y) = twiddle_tables(16, 8);
        assert_eq!((x[8], y[4]), (64, 16));
        let mut all: Vec<u32> = x.iter().flat_map(|a| y.iter().map(move |b| a + b)).collect();
        all.sort();
        assert_eq!(all, (0..128).collect::<Vec<u32>>());
    }
}
