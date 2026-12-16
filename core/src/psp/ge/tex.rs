//! Textures : décodées en 8888 et gardées d'après leur contenu.
use std::collections::HashMap;
use std::sync::Arc;

use super::{expand, Ge};
use crate::jit::hash_mem;

pub struct Level {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u32>,
}

pub struct Image {
    pub levels: Vec<Level>,
    /// Image restée sur le processeur graphique (surface, colonne, ligne) : `levels` n'en donne que la taille.
    pub fb: Option<(u32, u32, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    addr: u32,
    stride: u32,
    size: u32,
    fmt: u32,
    swizzle: bool,
    clut: u32,
    clut_hash: u64,
    levels: u32,
}

struct Entry {
    epoch: u64,
    /// Valeur de `Cache::content` à la dernière lecture du contenu.
    content: u64,
    hash: u64,
    img: Arc<Image>,
    used: u64,
}

pub struct Cache {
    map: HashMap<Key, Entry, std::hash::BuildHasherDefault<crate::jit::MixHasher>>,
    /// Change quand le programme signale que les textures ont pu changer.
    pub epoch: u64,
    /// Change quand la mémoire centrale a vraiment pu changer : exécution du programme entre deux listes, copie de
    /// blocs. Les jeux annoncent une texture nouvelle avant presque chaque tracé : son contenu n'est relu qu'ici.
    pub content: u64,
    pub decoded: u64,
    uses: u64,
}

impl Cache {
    pub fn new() -> Cache {
        Cache { map: HashMap::default(), epoch: 1, content: 1, decoded: 0, uses: 0 }
    }
}

/// Bits par texel du format.
fn bits(fmt: u32) -> u32 {
    match fmt {
        0..=2 => 16,
        3 => 32,
        4 => 4,
        5 => 8,
        6 => 16,
        7 => 32,
        8 => 4,
        _ => 8,
    }
}

impl Ge {
    fn level_addr(&self, i: usize) -> (u32, u32) {
        let a = self.c(0xA0 + i) & 0xFF_FFF0 | (self.c(0xA8 + i) << 8 & 0x0F00_0000);
        (a, self.c(0xA8 + i) & 0x7FF)
    }
    fn level_size(&self, i: usize) -> (u32, u32) {
        let s = self.c(0xB8 + i);
        (1 << (s & 15).min(9), 1 << (s >> 8 & 15).min(9))
    }

    /// Texture courante, décodée ; `direct` : une image restée sur le processeur graphique peut être désignée
    /// sans être relue. Les comptes (durée simulée, époques, entrées gardées) ne dépendent pas du dessinateur.
    pub fn texture(&mut self, direct: bool) -> Option<Arc<Image>> {
        let fmt = self.c(0xC3) & 15;
        if fmt > 10 {
            return None;
        }
        let swizzle = self.c(0xC2) & 1 != 0;
        let n = ((self.c(0xC2) >> 16 & 7) + 1).min(8) as usize;
        // Sans filtre à niveaux, seul le premier sert.
        let n = if self.c(0xC6) & 4 != 0 { n } else { 1 };
        let (addr, stride) = self.level_addr(0);
        let (w, h) = self.level_size(0);
        let clut_used = (4..=7).contains(&fmt);
        let key = Key {
            addr,
            stride,
            size: self.c(0xB8),
            fmt,
            swizzle,
            clut: if clut_used { self.c(0xC5) } else { 0 },
            clut_hash: if clut_used { self.clut_hash } else { 0 },
            levels: n as u32 | if n > 1 { self.c(0xA1) << 4 } else { 0 },
        };
        let mut total = 0;
        let size_of = |s: &Ge, i: usize| -> (u32, u32) {
            let (a, st) = s.level_addr(i);
            let (w, h) = s.level_size(i);
            let bytes = if fmt >= 8 { w.max(4).div_ceil(4) * h.max(4).div_ceil(4) * bits(fmt) * 2 } else { (st.max(1) * h * bits(fmt)).div_ceil(8) };
            (a, bytes.max(16))
        };
        for i in 0..n {
            let (a, b) = size_of(self, i);
            self.flush_if_overlap(a, b);
            total += b;
        }
        self.tex.uses += 1;
        let uses = self.tex.uses;
        let epoch = self.tex.epoch;
        let mut seen = false;
        if let Some(e) = self.tex.map.get_mut(&key) {
            if e.epoch == epoch {
                e.used = uses;
                if direct || e.img.fb.is_none() {
                    return Some(e.img.clone());
                }
                seen = true;
            }
        }
        if !seen {
            self.cost += total as u64 / 16;
            // Entrées anciennes oubliées : ici plutôt qu'au décodage, qui dépend du contenu de la mémoire.
            if self.tex.map.len() > 1500 {
                let limit = uses.saturating_sub(4000);
                self.tex.map.retain(|_, e| e.used > limit);
                if self.tex.map.len() > 1400 {
                    self.tex.map.clear();
                }
            }
        }
        let content = self.tex.content;
        let ram = |a: u32, b: u32| {
            let r = (a & 0x3FFF_FFFF).wrapping_sub(crate::psp::cpu::RAM_BASE);
            r < self.mem.ram_size && b <= self.mem.ram_size - r
        };
        // (Adresses des autres niveaux : pas dans la clé, donc un seul niveau.)
        let (a, b) = size_of(self, 0);
        if !seen && n == 1 && ram(a, b) {
            if let Some(e) = self.tex.map.get_mut(&key) {
                if e.content == content && e.img.fb.is_none() {
                    e.epoch = epoch;
                    e.used = uses;
                    return Some(e.img.clone());
                }
            }
        }
        if self.gpu.is_some() {
            if direct {
                if let Some(img) = self.gpu.as_mut().unwrap().surface_image(addr, stride, fmt, w, h) {
                    self.tex.map.insert(key, Entry { epoch, content: 0, hash: 0, img: img.clone(), used: uses });
                    return Some(img);
                }
            }
            for i in 0..n {
                let (a, b) = size_of(self, i);
                self.gpu.as_mut().unwrap().why = "texture";
                self.gpu.as_mut().unwrap().need_mem(a, b);
            }
        }
        let mut hash = 0u64;
        for i in 0..n {
            let (a, b) = size_of(self, i);
            hash = hash.rotate_left(7) ^ hash_mem(self.mem.slice(a, b));
        }
        if let Some(e) = self.tex.map.get_mut(&key) {
            if e.hash == hash && e.img.fb.is_none() {
                e.epoch = epoch;
                e.content = content;
                e.used = uses;
                return Some(e.img.clone());
            }
        }
        let mut levels = Vec::new();
        for i in 0..n {
            let (a, st) = self.level_addr(i);
            let (lw, lh) = self.level_size(i);
            if i > 0 && (a == 0 || lw > w || lh > h) {
                break;
            }
            levels.push(self.decode(a, st, lw, lh, fmt, swizzle));
        }
        self.tex.decoded += 1;
        let img = Arc::new(Image { levels, fb: None });
        self.tex.map.insert(key, Entry { epoch, content, hash, img: img.clone(), used: uses });
        Some(img)
    }

    fn decode(&self, addr: u32, stride: u32, w: u32, h: u32, fmt: u32, swizzle: bool) -> Level {
        let mut px = vec![0u32; (w * h) as usize];
        if fmt >= 8 {
            self.dxt(addr, stride, w, h, fmt, &mut px);
            return Level { w, h, px };
        }
        let b = bits(fmt);
        let row_bytes = stride * b / 8;
        let mode = self.c(0xC5);
        let (pf, shift, mask, base) = (mode & 3, mode >> 2 & 31, mode >> 8 & 255, (mode >> 16 & 31) << 4);
        let clut16 = |i: u32| {
            let o = (i as usize * 2) & 1022;
            u16::from_le_bytes([self.clut[o], self.clut[o + 1]]) as u32
        };
        let clut32 = |i: u32| {
            let o = (i as usize * 4) & 1020;
            u32::from_le_bytes([self.clut[o], self.clut[o + 1], self.clut[o + 2], self.clut[o + 3]])
        };
        let look = |v: u32| {
            let i = (v >> shift & mask) | base;
            if pf == 3 {
                clut32(i)
            } else {
                expand(clut16(i), pf)
            }
        };
        // Table complète pour les indices de 4 et 8 bits.
        let table: Vec<u32> = if fmt == 4 || fmt == 5 { (0..if fmt == 4 { 16 } else { 256 }).map(look).collect() } else { Vec::new() };
        let mut line = vec![0u8; (w * b / 8).max(1) as usize + 16];
        for y in 0..h {
            let need = (w * b).div_ceil(8);
            if swizzle {
                // Blocs de 16 octets sur 8 lignes.
                let rb = row_bytes.max(16);
                let block_row = (y / 8) * (rb / 16) * 128;
                let mut o = 0;
                while o < need {
                    let a = addr.wrapping_add(block_row + (o / 16) * 128 + (y % 8) * 16);
                    let s = self.mem.slice(a, 16);
                    line[o as usize..o as usize + s.len()].copy_from_slice(s);
                    o += 16;
                    if o as usize + 16 > line.len() {
                        break;
                    }
                }
                if o < need {
                    let a = addr.wrapping_add(block_row + (o / 16) * 128 + (y % 8) * 16);
                    let s = self.mem.slice(a, need - o);
                    line[o as usize..o as usize + s.len()].copy_from_slice(s);
                }
            } else {
                let s = self.mem.slice(addr.wrapping_add(y * row_bytes), need);
                line[..s.len()].copy_from_slice(s);
                line[s.len()..].fill(0);
            }
            let out = &mut px[(y * w) as usize..((y + 1) * w) as usize];
            match fmt {
                0..=2 => {
                    for (o, c) in out.iter_mut().zip(line.chunks_exact(2)) {
                        *o = expand(u16::from_le_bytes([c[0], c[1]]) as u32, fmt);
                    }
                }
                3 => {
                    for (o, c) in out.iter_mut().zip(line.chunks_exact(4)) {
                        *o = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                4 => {
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = table[(line[x / 2] >> (4 * (x & 1)) & 15) as usize];
                    }
                }
                5 => {
                    for (o, c) in out.iter_mut().zip(&line) {
                        *o = table[*c as usize];
                    }
                }
                6 => {
                    for (o, c) in out.iter_mut().zip(line.chunks_exact(2)) {
                        *o = look(u16::from_le_bytes([c[0], c[1]]) as u32);
                    }
                }
                _ => {
                    for (o, c) in out.iter_mut().zip(line.chunks_exact(4)) {
                        *o = look(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
            }
        }
        Level { w, h, px }
    }

    /// DXT1, DXT3, DXT5 : indices puis couleurs (ordre de la console).
    fn dxt(&self, addr: u32, stride: u32, w: u32, h: u32, fmt: u32, px: &mut [u32]) {
        let bs = if fmt == 8 { 8 } else { 16 };
        let pitch = stride.max(4).div_ceil(4);
        for by in 0..h.div_ceil(4) {
            for bx in 0..w.div_ceil(4) {
                let a = addr.wrapping_add((by * pitch + bx) * bs);
                let idx = self.mem.r32(a);
                let cols = self.mem.r32(a + 4);
                let (c0, c1) = (cols & 0xFFFF, cols >> 16);
                // Couleurs 565 avec le rouge en poids fort.
                let rgb = |c: u32| {
                    let (b, g, r) = (c & 31, c >> 5 & 63, c >> 11 & 31);
                    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
                };
                let (p, q) = (rgb(c0), rgb(c1));
                let mk = |f: &dyn Fn(u32, u32) -> u32, a: u32| f(p[0], q[0]) | f(p[1], q[1]) << 8 | f(p[2], q[2]) << 16 | a << 24;
                let mut t = [mk(&|x, _| x, 255), mk(&|_, y| y, 255), 0, 0];
                if c0 > c1 || fmt != 8 {
                    t[2] = mk(&|x, y| (2 * x + y) / 3, 255);
                    t[3] = mk(&|x, y| (x + 2 * y) / 3, 255);
                } else {
                    t[2] = mk(&|x, y| (x + y) / 2, 255);
                    t[3] = 0;
                }
                let mut alpha = [255u32; 16];
                if fmt == 9 {
                    let bitsv = self.mem.r64(a + 8);
                    for (i, al) in alpha.iter_mut().enumerate() {
                        let v = (bitsv >> (4 * i) & 15) as u32;
                        *al = v * 17;
                    }
                } else if fmt == 10 {
                    let v = self.mem.r64(a + 8);
                    let (a0, a1) = ((v >> 48 & 255) as u32, (v >> 56) as u32);
                    for (i, al) in alpha.iter_mut().enumerate() {
                        let k = (v >> (3 * i) & 7) as u32;
                        *al = match k {
                            0 => a0,
                            1 => a1,
                            _ if a0 > a1 => (a0 * (8 - k) + a1 * (k - 1)) / 7,
                            6 => 0,
                            7 => 255,
                            _ => (a0 * (6 - k) + a1 * (k - 1)) / 5,
                        };
                    }
                }
                for y in 0..4 {
                    for x in 0..4 {
                        let (tx, ty) = (bx * 4 + x, by * 4 + y);
                        if tx < w && ty < h {
                            let i = (y * 4 + x) as usize;
                            let c = t[(idx >> (2 * i) & 3) as usize];
                            px[(ty * w + tx) as usize] = if fmt == 8 { c } else { c & 0xFF_FFFF | alpha[i] << 24 };
                        }
                    }
                }
            }
        }
    }
}
