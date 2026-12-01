//! Textures : décodage (tous les formats), cache d'après le contenu, échantillonnage.
use std::collections::HashMap;
use std::sync::Arc;

pub struct Level {
    pub w: i32,
    pub h: i32,
    /// 0xAABBGGRR.
    pub px: Vec<u32>,
}
pub struct Texture {
    /// Numéro unique (textures du processeur graphique).
    pub id: u64,
    pub levels: Vec<Level>,
}

/// Taille d'un bloc (largeur, hauteur) et octets d'un bloc.
pub fn block(fmt: u32) -> (usize, usize, usize) {
    match fmt {
        0 | 8 | 14 => (8, 8, 32),
        1 | 2 | 9 => (8, 4, 32),
        6 => (4, 4, 64),
        _ => (4, 4, 32),
    }
}
pub fn size(w: usize, h: usize, fmt: u32) -> usize {
    let (bw, bh, n) = block(fmt);
    w.div_ceil(bw) * h.div_ceil(bh) * n
}

fn e3(v: u32) -> u32 {
    v << 5 | v << 2 | v >> 1
}
fn e4(v: u32) -> u32 {
    v * 17
}
fn e5(v: u32) -> u32 {
    v << 3 | v >> 2
}
fn e6(v: u32) -> u32 {
    v << 2 | v >> 4
}
pub fn rgb565(v: u32) -> u32 {
    e5(v >> 11) | e6(v >> 5 & 63) << 8 | e5(v & 31) << 16 | 0xFF00_0000
}
pub fn rgb5a3(v: u32) -> u32 {
    if v & 0x8000 != 0 {
        e5(v >> 10 & 31) | e5(v >> 5 & 31) << 8 | e5(v & 31) << 16 | 0xFF00_0000
    } else {
        e4(v >> 8 & 15) | e4(v >> 4 & 15) << 8 | e4(v & 15) << 16 | e3(v >> 12 & 7) << 24
    }
}
fn ia8(v: u32) -> u32 {
    (v & 255) * 0x1_0101 | v >> 8 << 24
}
fn lut(fmt: u32, v: u32) -> u32 {
    match fmt {
        0 => ia8(v),
        1 => rgb565(v),
        _ => rgb5a3(v),
    }
}

/// Décode un niveau ; `tlut` : palette (gros-boutiste) et son format ; `odd` : seconde moitié des blocs RGBA8 de TMEM.
pub fn decode(src: &[u8], odd: Option<&[u8]>, w: usize, h: usize, fmt: u32, tlut: &[u8], tf: u32) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    let (bw, bh, n) = block(fmt);
    let n = if odd.is_some() { 32 } else { n };
    let h16 = |b: &[u8], o: usize| -> u32 { b.get(o..o + 2).map_or(0, |x| (x[0] as u32) << 8 | x[1] as u32) };
    let pal = |i: usize| lut(tf, h16(tlut, 2 * i));
    let mut p = 0;
    for by in (0..h).step_by(bh) {
        for bx in (0..w).step_by(bw) {
            let Some(b) = src.get(p..p + n) else { return out };
            let mut put = |x: usize, y: usize, v: u32| {
                if bx + x < w && by + y < h {
                    out[(by + y) * w + bx + x] = v;
                }
            };
            match fmt {
                0 | 8 => {
                    for i in 0..64 {
                        let v = (b[i / 2] >> if i & 1 == 0 { 4 } else { 0 } & 15) as u32;
                        put(i & 7, i >> 3, if fmt == 0 { e4(v) * 0x0101_0101 } else { pal(v as usize) });
                    }
                }
                1 | 9 => {
                    for i in 0..32 {
                        let v = b[i] as u32;
                        put(i & 7, i >> 3, if fmt == 1 { v * 0x0101_0101 } else { pal(v as usize) });
                    }
                }
                2 => {
                    for i in 0..32 {
                        let v = b[i] as u32;
                        put(i & 7, i >> 3, e4(v & 15) * 0x1_0101 | e4(v >> 4) << 24);
                    }
                }
                3 | 4 | 5 | 10 => {
                    for i in 0..16 {
                        let v = h16(b, 2 * i);
                        put(i & 3, i >> 2, match fmt {
                            3 => ia8(v),
                            4 => rgb565(v),
                            5 => rgb5a3(v),
                            _ => pal((v & 0x3FFF) as usize),
                        });
                    }
                }
                6 => {
                    let gb = match odd {
                        Some(o) => match o.get(p..p + 32) {
                            Some(x) => x,
                            None => return out,
                        },
                        None => &b[32..],
                    };
                    for i in 0..16 {
                        put(i & 3, i >> 2, b[2 * i + 1] as u32 | (gb[2 * i] as u32) << 8 | (gb[2 * i + 1] as u32) << 16 | (b[2 * i] as u32) << 24);
                    }
                }
                14 => {
                    // Quatre blocs DXT1 (lignes de pixels du poids fort au poids faible).
                    for k in 0..4 {
                        let s = &b[8 * k..8 * k + 8];
                        let (c0, c1) = (h16(s, 0), h16(s, 2));
                        let (a, c) = (rgb565(c0), rgb565(c1));
                        let mix = |f: &dyn Fn(u32, u32) -> u32| (0..3).fold(0xFF00_0000, |v, i| v | f(a >> (8 * i) & 255, c >> (8 * i) & 255) << (8 * i));
                        let t = if c0 > c1 {
                            [a, c, mix(&|x, y| (x * 5 + y * 3) >> 3), mix(&|x, y| (x * 3 + y * 5) >> 3)]
                        } else {
                            let m = mix(&|x, y| (x + y) >> 1);
                            [a, c, m, m & 0xFF_FFFF]
                        };
                        for y in 0..4 {
                            for x in 0..4 {
                                let i = s[4 + y] >> (6 - 2 * x) & 3;
                                put(x + 4 * (k & 1), y + 4 * (k >> 1), t[i as usize]);
                            }
                        }
                    }
                }
                _ => {}
            }
            p += n;
        }
    }
    out
}

struct Entry {
    hash: u64,
    gen: u64,
    frame: u64,
    used: u64,
    tex: Arc<Texture>,
}

/// Textures décodées : (adresse, taille, format, niveaux, palette).
#[derive(Default)]
pub struct Cache {
    map: HashMap<(u32, u32, u32, u64), Entry>,
    gen: u64,
    /// Copies vers l'image affichée : une texture redemandée est revérifiée une fois par image.
    pub frame: u64,
    used: u64,
    /// Dernière texture de chaque unité : (clé, génération, image).
    last: [Option<((u32, u32, u32, u64), u64, u64, Arc<Texture>)>; 8],
    pub decoded: u64,
    pub hashed: u64,
}

impl Cache {
    /// Change quand les textures doivent être revérifiées.
    pub fn stamp(&self) -> (u64, u64) {
        (self.gen, self.frame)
    }
    pub fn invalidate(&mut self) {
        self.gen += 1;
    }
    /// `addr` : adresse en mémoire vive, ou None (TMEM : `src` et `odd` donnés).
    #[allow(clippy::too_many_arguments)]
    pub fn get(&mut self, unit: usize, addr: u32, src: &[u8], odd: Option<&[u8]>, w: usize, h: usize, fmt: u32, levels: usize, tlut: &[u8], tf: u32) -> Arc<Texture> {
        let indexed = matches!(fmt, 8 | 9 | 10);
        let th = if indexed { crate::jit::hash_fast(tlut) ^ tf as u64 } else { 0 };
        let key = (addr, (w as u32) << 16 | h as u32, fmt << 8 | levels as u32 | (odd.is_some() as u32) << 16, th);
        if let Some((k, g, f, t)) = &self.last[unit & 7] {
            if *k == key && *g == self.gen && *f == self.frame {
                return t.clone();
            }
        }
        let t = self.find(key, src, odd, w, h, fmt, levels, tlut, tf);
        self.last[unit & 7] = Some((key, self.gen, self.frame, t.clone()));
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn find(&mut self, key: (u32, u32, u32, u64), src: &[u8], odd: Option<&[u8]>, w: usize, h: usize, fmt: u32, levels: usize, tlut: &[u8], tf: u32) -> Arc<Texture> {
        self.used += 1;
        let used = self.used;
        if let Some(e) = self.map.get_mut(&key) {
            e.used = used;
            if e.gen == self.gen && e.frame == self.frame {
                return e.tex.clone();
            }
        }
        let total: usize = (0..levels).map(|l| size((w >> l).max(1), (h >> l).max(1), fmt)).sum();
        let data = &src[..total.min(src.len())];
        let hash = crate::jit::hash_fast(data);
        self.hashed += data.len() as u64;
        if let Some(e) = self.map.get_mut(&key) {
            if e.hash == hash {
                e.gen = self.gen;
                e.frame = self.frame;
                return e.tex.clone();
            }
        }
        let mut p = 0;
        let mut ls = Vec::new();
        for l in 0..levels {
            let (lw, lh) = ((w >> l).max(1), (h >> l).max(1));
            let d = data.get(p..).unwrap_or(&[]);
            let px = decode(d, odd.map(|o| o.get(p..).unwrap_or(&[])), lw, lh, fmt, tlut, tf);
            ls.push(Level { w: lw as i32, h: lh as i32, px });
            p += size(lw, lh, fmt);
        }
        self.decoded += 1;
        let tex = Arc::new(Texture { id: self.decoded, levels: ls });
        if self.map.len() > 1500 {
            let cut = used.saturating_sub(800);
            self.map.retain(|_, e| e.used > cut);
        }
        self.map.insert(key, Entry { hash, gen: self.gen, frame: self.frame, used, tex: tex.clone() });
        tex
    }
}

/// Texture et réglages d'une unité.
#[derive(Clone)]
pub struct Unit {
    pub tex: Arc<Texture>,
    wrap: [u32; 2],
    linear_mag: bool,
    min: u32,
    /// Biais et bornes du niveau, en seizièmes.
    bias: i32,
    lod: [i32; 2],
}

impl Unit {
    pub fn new(tex: Arc<Texture>, mode0: u32, mode1: u32) -> Unit {
        Unit {
            tex,
            wrap: [mode0 & 3, mode0 >> 2 & 3],
            linear_mag: mode0 >> 4 & 1 != 0,
            min: mode0 >> 5 & 7,
            bias: (mode0 >> 9) as u8 as i8 as i32 / 2,
            lod: [(mode1 & 255) as i32, (mode1 >> 8 & 255) as i32],
        }
    }

    /// Couleurs des pixels de `mask` (deux quads côte à côte : voies 0-3 ligne du haut, 4-7 ligne du bas).
    pub fn sample(&self, s: &[i32; 8], t: &[i32; 8], mask: u8, out: &mut [[i16; 8]; 4]) {
        let max = self.tex.levels.len() as i32 - 1;
        for q in 0..2 {
            let lanes = [2 * q, 2 * q + 1, 2 * q + 4, 2 * q + 5];
            if lanes.iter().all(|&l| mask >> l & 1 == 0) {
                continue;
            }
            // Écart entre voisins, en 1/128 de texel.
            let d = |a: usize, b: usize| (s[lanes[a]].wrapping_sub(s[lanes[b]])).unsigned_abs().max((t[lanes[a]].wrapping_sub(t[lanes[b]])).unsigned_abs());
            let rho = d(1, 0).max(d(2, 0));
            // log2(rho / 128) en seizièmes (mantisse linéaire).
            let lod = ((((rho.max(1) as f32).to_bits() >> 19) as i32) - (127 << 4)) - (7 << 4) + self.bias;
            if lod <= 0 && self.linear_mag || lod > 0 && self.min & 4 != 0 {
                let l = self.level(lod, max);
                for &i in &lanes {
                    if mask >> i & 1 != 0 {
                        let c = self.fetch(l, s[i], t[i], true);
                        put(out, i, c);
                    }
                }
            } else {
                let l = self.level(lod, max);
                for &i in &lanes {
                    if mask >> i & 1 != 0 {
                        let c = self.fetch(l, s[i], t[i], false);
                        put(out, i, c);
                    }
                }
            }
        }
    }

    /// Niveau choisi, en seizièmes (partie fractionnaire : mélange de deux niveaux).
    fn level(&self, lod: i32, max: i32) -> i32 {
        if max <= 0 || self.min & 3 == 0 {
            return 0;
        }
        let l = lod.clamp(self.lod[0], self.lod[1].max(self.lod[0])).clamp(0, max << 4);
        if self.min & 3 == 1 {
            (l + 8) & !15
        } else {
            l
        }
        .min(max << 4)
    }

    #[inline]
    fn fetch(&self, l: i32, s: i32, t: i32, linear: bool) -> u32 {
        let (n, f) = (l >> 4, l & 15);
        let a = self.one(n, s, t, linear);
        if f == 0 {
            return a;
        }
        let b = self.one(n + 1, s, t, linear);
        mix16(a, b, f as u32)
    }

    #[inline]
    fn one(&self, n: i32, s: i32, t: i32, linear: bool) -> u32 {
        let l = &self.tex.levels[n as usize];
        let (s, t) = (s >> n, t >> n);
        if !linear {
            let (x, y) = (wrap(s >> 7, l.w, self.wrap[0]), wrap(t >> 7, l.h, self.wrap[1]));
            return l.px[(y * l.w + x) as usize];
        }
        let (s, t) = (s.wrapping_sub(64), t.wrapping_sub(64));
        let (x, y) = (s >> 7, t >> 7);
        let (fx, fy) = ((s & 127) as u64, (t & 127) as u64);
        let (x0, x1) = (wrap(x, l.w, self.wrap[0]), wrap(x + 1, l.w, self.wrap[0]));
        let (y0, y1) = (wrap(y, l.h, self.wrap[1]) * l.w, wrap(y + 1, l.h, self.wrap[1]) * l.w);
        let g = |i: i32| l.px[i as usize];
        let (p00, p10, p01, p11) = (g(y0 + x0), g(y0 + x1), g(y1 + x0), g(y1 + x1));
        // Deux voies de 32 bits par mot : R et B, puis V et A.
        let w = [(128 - fx) * (128 - fy), fx * (128 - fy), (128 - fx) * fy, fx * fy];
        let wide = |p: u32| -> u64 { (p as u64 | (p as u64) << 16) & 0x0000_00FF_0000_00FF };
        let lo = wide(p00 & 0xFF_00FF) * w[0] + wide(p10 & 0xFF_00FF) * w[1] + wide(p01 & 0xFF_00FF) * w[2] + wide(p11 & 0xFF_00FF) * w[3];
        let h = |p: u32| wide(p >> 8 & 0xFF_00FF);
        let hi = h(p00) * w[0] + h(p10) * w[1] + h(p01) * w[2] + h(p11) * w[3];
        let (lo, hi) = (lo >> 14 & 0x0000_00FF_0000_00FF, hi >> 14 & 0x0000_00FF_0000_00FF);
        (lo | lo >> 16 | (hi | hi >> 16) << 8) as u32
    }
}

#[inline]
fn put(out: &mut [[i16; 8]; 4], i: usize, c: u32) {
    out[0][i] = (c & 255) as i16;
    out[1][i] = (c >> 8 & 255) as i16;
    out[2][i] = (c >> 16 & 255) as i16;
    out[3][i] = (c >> 24) as i16;
}

fn mix16(a: u32, b: u32, f: u32) -> u32 {
    let m = 0x00FF_00FF;
    let lo = ((a & m) * (16 - f) + (b & m) * f) >> 4 & m;
    let hi = ((a >> 8 & m) * (16 - f) + (b >> 8 & m) * f) >> 4 & m;
    lo | hi << 8
}

#[inline]
fn wrap(v: i32, n: i32, mode: u32) -> i32 {
    match mode {
        1 => v & (n - 1),
        2 => {
            let k = v & (2 * n - 1);
            if k >= n {
                2 * n - 1 - k
            } else {
                k
            }
        }
        _ => v.clamp(0, n - 1),
    }
}
