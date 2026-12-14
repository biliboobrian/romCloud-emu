//! Textures : décodage des formats de GXM, lecture filtrée.
use crate::arm7::Mem;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct TexWords(pub [u32; 4]);

pub const T_SWIZZLED: u32 = 0;
pub const T_CUBE: u32 = 2;
pub const T_LINEAR: u32 = 3;
pub const T_TILED: u32 = 4;
pub const T_SWIZZLED_ARB: u32 = 5;
pub const T_STRIDED: u32 = 6;
pub const T_CUBE_ARB: u32 = 7;

impl TexWords {
    pub fn read(m: &Mem, p: u32) -> TexWords {
        TexWords(std::array::from_fn(|i| m.r32(p + 4 * i as u32)))
    }
    pub fn write(&self, m: &Mem, p: u32) {
        for (i, w) in self.0.iter().enumerate() {
            m.w32(p + 4 * i as u32, *w);
        }
    }
    fn f(&self, w: usize, lo: u32, n: u32) -> u32 {
        self.0[w] >> lo & ((1 << n) - 1)
    }
    pub fn set(&mut self, w: usize, lo: u32, n: u32, v: u32) {
        let m = ((1u32 << n) - 1) << lo;
        self.0[w] = self.0[w] & !m | v << lo & m;
    }
    pub fn kind(&self) -> u32 {
        self.f(1, 29, 3)
    }
    fn pow2(&self) -> bool {
        matches!(self.kind(), T_SWIZZLED | T_CUBE)
    }
    pub fn width(&self) -> u32 {
        if self.pow2() { 1 << self.f(1, 16, 4) } else { self.f(1, 12, 12) + 1 }
    }
    pub fn height(&self) -> u32 {
        if self.pow2() { 1 << self.f(1, 0, 4) } else { self.f(1, 0, 12) + 1 }
    }
    pub fn set_width(&mut self, w: u32) {
        if self.pow2() {
            self.set(1, 16, 4, w.max(1).ilog2());
        } else {
            self.set(1, 12, 12, w.wrapping_sub(1));
        }
    }
    pub fn set_height(&mut self, h: u32) {
        if self.pow2() {
            self.set(1, 0, 4, h.max(1).ilog2());
        } else {
            self.set(1, 0, 12, h.wrapping_sub(1));
        }
    }
    /// Format complet (SceGxmTextureFormat).
    pub fn format(&self) -> u32 {
        self.f(0, 31, 1) << 31 | self.f(1, 24, 5) << 24 | self.f(3, 28, 3) << 12
    }
    pub fn set_format(&mut self, f: u32) {
        self.set(0, 31, 1, f >> 31);
        self.set(1, 24, 5, f >> 24 & 31);
        self.set(3, 28, 3, f >> 12 & 7);
    }
    pub fn data(&self) -> u32 {
        self.0[2] & !3
    }
    pub fn set_data(&mut self, a: u32) {
        self.0[2] = self.0[2] & 3 | a & !3;
    }
    pub fn palette(&self) -> u32 {
        self.f(3, 0, 26) << 6
    }
    pub fn mips(&self) -> u32 {
        if self.kind() == T_STRIDED {
            return 1;
        }
        match (self.f(0, 17, 4) + 1) & 15 {
            0 => 1,
            n => n,
        }
    }
    pub fn set_mips(&mut self, n: u32) {
        self.set(0, 17, 4, n.wrapping_sub(1) & 15);
    }
    /// Octets par ligne (textures à pas) : rangés dans les champs que ces textures n'emploient pas.
    pub fn stride(&self) -> u32 {
        (self.f(0, 1, 2) << 13 | self.f(0, 9, 3) << 10 | self.f(0, 17, 10)) * 4 + 4
    }
    pub fn set_stride(&mut self, s: u32) {
        let v = s / 4 - (s >= 4) as u32;
        self.set(0, 1, 2, v >> 13);
        self.set(0, 9, 3, v >> 10);
        self.set(0, 17, 10, v);
    }
}

/// Octets d'un bloc, et taille du bloc en texels.
fn block(base: u32) -> Option<(u32, u32, u32)> {
    Some(match base >> 24 {
        0x00 | 0x01 | 0x03 if base >> 24 != 3 => (1, 1, 1),
        0x02..=0x0B => (2, 1, 1),
        0x0C..=0x15 | 0x17..=0x1A => (4, 1, 1),
        0x1B..=0x1F => (8, 1, 1),
        0x85 | 0x88 | 0x89 => (8, 4, 4),
        0x86 | 0x87 | 0x8A | 0x8B => (16, 4, 4),
        0x90 | 0x91 | 0x95 => (1, 1, 1),
        0x92 => (2, 1, 1),
        0x94 => (1, 2, 1),
        0x98 | 0x99 => (3, 1, 1),
        0x9A => (4, 1, 1),
        _ => return None,
    })
}

fn half(h: u32) -> f32 {
    super::usse::half(h)
}
fn small_float(v: u32, m: u32) -> f32 {
    // Sans signe : cinq bits d'exposant, m bits de mantisse.
    let e = v >> m & 31;
    let f = (v & ((1 << m) - 1)) as f32 / (1u32 << m) as f32;
    match e {
        0 => f * 2f32.powi(-14),
        31 => f32::INFINITY,
        _ => (1.0 + f) * 2f32.powi(e as i32 - 15),
    }
}

#[derive(Clone)]
pub enum Texels {
    U8(Vec<u32>),
    F(Vec<[f32; 4]>),
}
#[derive(Clone)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    pub t: Texels,
}
/// Texture décodée : une face (ou six), chacune avec ses niveaux.
pub struct Image {
    pub faces: Vec<Vec<Level>>,
    pub unknown: bool,
}

fn morton(x: u32, y: u32, w: u32, h: u32) -> u32 {
    // Entrelacement jusqu'à la plus petite dimension, y d'abord ; le reste de la plus grande au-dessus.
    let n = w.min(h).ilog2();
    let mut r = 0;
    for i in 0..n {
        r |= (y >> i & 1) << (2 * i) | (x >> i & 1) << (2 * i + 1);
    }
    let hi = if w > h { x >> n } else { y >> n };
    r | hi << (2 * n)
}

fn swizzle4(s: u32, c: [f32; 4]) -> [f32; 4] {
    match s & 7 {
        0 => c,
        1 => [c[2], c[1], c[0], c[3]],
        2 => [c[3], c[2], c[1], c[0]],
        3 => [c[1], c[2], c[3], c[0]],
        4 => [c[0], c[1], c[2], 1.0],
        5 => [c[2], c[1], c[0], 1.0],
        6 => [c[3], c[2], c[1], 1.0],
        _ => [c[1], c[2], c[3], 1.0],
    }
}
fn swizzle2(s: u32, r: f32, g: f32) -> [f32; 4] {
    match s & 7 {
        0 => [r, g, 0.0, 1.0],
        1 => [r, g, 0.0, 0.0],
        2 => [r, r, r, g],
        3 => [g, g, g, r],
        4 => [r, g, r, g],
        _ => [g, r, 0.0, 0.0],
    }
}
fn swizzle1(s: u32, r: f32) -> [f32; 4] {
    match s & 7 {
        0 => [r, 0.0, 0.0, 1.0],
        1 => [r, 0.0, 0.0, 0.0],
        2 => [r, 1.0, 1.0, 1.0],
        3 => [r, r, r, r],
        4 => [r, r, r, 0.0],
        5 => [r, r, r, 1.0],
        6 => [0.0, 0.0, 0.0, r],
        _ => [1.0, 1.0, 1.0, r],
    }
}

/// Texel d'un format simple.
pub fn texel(base: u32, sw: u32, v: u64) -> [f32; 4] {
    let u = |lo: u32, n: u32| (v >> lo & ((1u64 << n) - 1)) as f32 / ((1u64 << n) - 1) as f32;
    let s = |lo: u32, n: u32| {
        let x = ((v >> lo) << (64 - n)) as i64 >> (64 - n);
        (x as f32 / ((1u64 << (n - 1)) - 1) as f32).max(-1.0)
    };
    let h = |lo: u32| half((v >> lo) as u32 & 0xFFFF);
    match base >> 24 {
        0x00 => swizzle1(sw, u(0, 8)),
        0x01 => swizzle1(sw, s(0, 8)),
        0x02 => swizzle4(sw, [u(0, 4), u(4, 4), u(8, 4), u(12, 4)]),
        0x03 => swizzle4(sw, [u(0, 2), u(2, 3), u(5, 3), u(8, 8)]),
        0x04 => swizzle4(sw, [u(0, 5), u(5, 5), u(10, 5), u(15, 1)]),
        0x05 => {
            let c = [u(0, 5), u(5, 6), u(11, 5)];
            if sw & 1 != 0 { [c[2], c[1], c[0], 1.0] } else { [c[0], c[1], c[2], 1.0] }
        }
        0x06 => {
            let c = [s(0, 5), s(5, 5), u(10, 6)];
            if sw & 1 != 0 { [c[2], c[1], c[0], 1.0] } else { [c[0], c[1], c[2], 1.0] }
        }
        0x07 => swizzle2(sw, u(0, 8), u(8, 8)),
        0x08 => swizzle2(sw, s(0, 8), s(8, 8)),
        0x09 => swizzle1(sw, u(0, 16)),
        0x0A => swizzle1(sw, s(0, 16)),
        0x0B => swizzle1(sw, h(0)),
        0x0C => swizzle4(sw, [u(0, 8), u(8, 8), u(16, 8), u(24, 8)]),
        0x0D => swizzle4(sw, [s(0, 8), s(8, 8), s(16, 8), s(24, 8)]),
        0x0E => swizzle4(sw, [u(0, 10), u(10, 10), u(20, 10), u(30, 2)]),
        0x0F => swizzle2(sw, u(0, 16), u(16, 16)),
        0x10 => swizzle2(sw, s(0, 16), s(16, 16)),
        0x11 => swizzle2(sw, h(0), h(16)),
        0x12 => swizzle1(sw, f32::from_bits(v as u32)),
        0x13 => swizzle1(sw, f32::from_bits(v as u32 & 0x7FFF_FFFF)),
        0x14 => [u(0, 8), s(8, 8), s(16, 8), 1.0],
        0x15 => {
            let d = if sw & 1 != 0 { u(8, 24) } else { u(0, 24) };
            [d, d, d, 1.0]
        }
        0x17 => swizzle1(sw, u(0, 32)),
        0x18 => swizzle1(sw, s(0, 32)),
        0x19 => {
            let e = 2f32.powi((v >> 27) as i32 - 24);
            let m = |lo: u32| (v >> lo & 511) as f32 * e;
            [m(0), m(9), m(18), 1.0]
        }
        0x1A => [small_float(v as u32 & 0x7FF, 6), small_float((v >> 11) as u32 & 0x7FF, 6), small_float((v >> 22) as u32 & 0x3FF, 5), 1.0],
        0x1B => swizzle4(sw, [h(0), h(16), h(32), h(48)]),
        0x1C => swizzle4(sw, [u(0, 16), u(16, 16), u(32, 16), u(48, 16)]),
        0x1D => swizzle4(sw, [s(0, 16), s(16, 16), s(32, 16), s(48, 16)]),
        0x1E => swizzle2(sw, f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)),
        0x1F => swizzle2(sw, u(0, 32), u(32, 32)),
        0x98 => {
            let c = [u(0, 8), u(8, 8), u(16, 8)];
            if sw & 1 != 0 { [c[2], c[1], c[0], 1.0] } else { [c[0], c[1], c[2], 1.0] }
        }
        0x99 => {
            let c = [s(0, 8), s(8, 8), s(16, 8)];
            if sw & 1 != 0 { [c[2], c[1], c[0], 1.0] } else { [c[0], c[1], c[2], 1.0] }
        }
        0x9A => swizzle4(sw, [small_float(v as u32 & 0x3FF, 5), small_float((v >> 10) as u32 & 0x3FF, 5), small_float((v >> 20) as u32 & 0x3FF, 5), u(30, 2)]),
        _ => [1.0, 0.0, 1.0, 1.0],
    }
}

/// Bloc BCn : 16 texels.
fn bc(kind: u32, d: &[u8]) -> [[f32; 4]; 16] {
    let mut o = [[0.0, 0.0, 0.0, 1.0]; 16];
    let color = |d: &[u8], o: &mut [[f32; 4]; 16], four: bool| {
        let (a, b) = (u16::from_le_bytes([d[0], d[1]]), u16::from_le_bytes([d[2], d[3]]));
        let c = |v: u16| [(v >> 11) as f32 / 31.0, (v >> 5 & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0];
        let (x, y) = (c(a), c(b));
        let mix = |t: f32| [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t, x[2] + (y[2] - x[2]) * t, 1.0];
        let p = if a > b || four { [x, y, mix(1.0 / 3.0), mix(2.0 / 3.0)] } else { [x, y, mix(0.5), [0.0; 4]] };
        let bits = u32::from_le_bytes([d[4], d[5], d[6], d[7]]);
        for (i, t) in o.iter_mut().enumerate() {
            let k = p[(bits >> (2 * i) & 3) as usize];
            t[..3].copy_from_slice(&k[..3]);
            if !four {
                t[3] = k[3];
            }
        }
    };
    let alpha = |d: &[u8], signed: bool| -> [f32; 16] {
        let f = |v: u8| if signed { (v as i8 as f32 / 127.0).max(-1.0) } else { v as f32 / 255.0 };
        let (a, b) = (f(d[0]), f(d[1]));
        let big = if signed { d[0] as i8 > d[1] as i8 } else { d[0] > d[1] };
        let bits = u64::from_le_bytes([d[2], d[3], d[4], d[5], d[6], d[7], 0, 0]);
        std::array::from_fn(|i| match (bits >> (3 * i) & 7, big) {
            (0, _) => a,
            (1, _) => b,
            (k, true) => (a * (8 - k) as f32 + b * (k - 1) as f32) / 7.0,
            (6, false) => {
                if signed { -1.0 } else { 0.0 }
            }
            (7, false) => 1.0,
            (k, false) => (a * (6 - k) as f32 + b * (k - 1) as f32) / 5.0,
        })
    };
    match kind {
        0x85 => color(d, &mut o, false),
        0x86 => {
            color(&d[8..], &mut o, true);
            for (i, t) in o.iter_mut().enumerate() {
                t[3] = (d[i / 2] >> (4 * (i & 1)) & 15) as f32 / 15.0;
            }
        }
        0x87 => {
            color(&d[8..], &mut o, true);
            let a = alpha(d, false);
            for (t, a) in o.iter_mut().zip(a) {
                t[3] = a;
            }
        }
        0x88 | 0x89 => {
            let a = alpha(d, kind == 0x89);
            for (t, a) in o.iter_mut().zip(a) {
                *t = [a, 0.0, 0.0, 1.0];
            }
        }
        _ => {
            let (a, b) = (alpha(d, kind == 0x8B), alpha(&d[8..], kind == 0x8B));
            for i in 0..16 {
                o[i] = [a[i], b[i], 0.0, 1.0];
            }
        }
    }
    o
}

pub fn pack8(c: [f32; 4]) -> u32 {
    let f = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    f(c[0]) | f(c[1]) << 8 | f(c[2]) << 16 | f(c[3]) << 24
}

/// Octets occupés par la texture.
pub fn size(t: &TexWords) -> u32 {
    let (w, h) = (t.width(), t.height());
    let Some((b, bw, bh)) = block(t.format()) else { return 0 };
    let faces = if matches!(t.kind(), T_CUBE | T_CUBE_ARB) { 6 } else { 1 };
    if t.kind() == T_STRIDED {
        return t.stride() * h;
    }
    let mut n = 0u64;
    for l in 0..t.mips() {
        let (w, h) = ((w >> l).max(1), (h >> l).max(1));
        let (w, h) = match t.kind() {
            T_LINEAR => (w.next_multiple_of(8), h),
            T_TILED => (w.next_multiple_of(32), h.next_multiple_of(32)),
            _ => (w.next_power_of_two(), h.next_power_of_two()),
        };
        n += w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * b as u64;
    }
    let n = n * faces;
    let n = match t.format() >> 24 {
        0x90 | 0x91 => n * 3 / 2,
        _ => n,
    };
    n.min(u32::MAX as u64) as u32
}

pub fn decode(m: &Mem, t: &TexWords) -> Image {
    let fmt = t.format();
    let base = fmt & 0xFF00_0000;
    let sw = fmt >> 12 & 7;
    let (w0, h0) = (t.width(), t.height());
    let Some((bytes, bw, bh)) = block(base) else {
        return Image { faces: vec![vec![Level { w: 1, h: 1, t: Texels::U8(vec![0xFFFF_00FF]) }]], unknown: true };
    };
    let float = matches!(base >> 24, 0x01 | 0x06 | 0x08 | 0x0A | 0x0B | 0x0D | 0x10..=0x14 | 0x17..=0x1B | 0x1D..=0x1F | 0x89 | 0x8B | 0x99 | 0x9A);
    let nf = if matches!(t.kind(), T_CUBE | T_CUBE_ARB) { 6 } else { 1 };
    let pal: Vec<[f32; 4]> = match base >> 24 {
        0x94 | 0x95 => (0..if base >> 24 == 0x94 { 16 } else { 256 }).map(|i| texel(0x0C00_0000, sw, m.r32(t.palette() + 4 * i) as u64)).collect(),
        _ => Vec::new(),
    };
    let mut at = t.data();
    let mut faces = Vec::new();
    for _ in 0..nf {
        let mut levels = Vec::new();
        for l in 0..t.mips() {
            let (w, h) = ((w0 >> l).max(1), (h0 >> l).max(1));
            let kind = t.kind();
            // Blocs par ligne et nombre de lignes de blocs.
            let (pw, ph) = match kind {
                T_LINEAR => (w.next_multiple_of(8), h),
                T_TILED => (w.next_multiple_of(32), h.next_multiple_of(32)),
                T_STRIDED => (w, h),
                _ => (w.next_power_of_two(), h.next_power_of_two()),
            };
            let (gw, gh) = (pw.div_ceil(bw), ph.div_ceil(bh));
            let stride = if kind == T_STRIDED { t.stride() } else { gw * bytes };
            let total = stride * gh;
            let d = m.slice(at, total);
            let mut out: Vec<[f32; 4]> = Vec::new();
            let mut out8: Vec<u32> = Vec::new();
            if float {
                out.resize((w * h) as usize, [0.0; 4]);
            } else {
                out8.resize((w * h) as usize, 0);
            }
            if !d.is_empty() {
                let pos = |x: u32, y: u32| -> usize {
                    (match kind {
                        T_LINEAR | T_STRIDED => y * stride + x * bytes,
                        T_TILED => {
                            // Pavés de 32 × 32 texels.
                            let (tw, th) = (32 / bw, 32 / bh);
                            let per = gw / tw;
                            ((y / th * per + x / tw) * tw * th + (y % th) * tw + x % tw) * bytes
                        }
                        _ => morton(x, y, gw, gh) * bytes,
                    }) as usize
                };
                let word = |o: usize| -> u64 {
                    let mut v = 0;
                    for k in (0..bytes as usize).rev() {
                        v = v << 8 | d.get(o + k).copied().unwrap_or(0) as u64;
                    }
                    v
                };
                // Cas courant : huit bits par composante, sans conversion.
                if base == 0x0C00_0000 {
                    for y in 0..h {
                        for x in 0..w {
                            let v = word(pos(x, y)) as u32;
                            out8[(y * w + x) as usize] = match sw {
                                0 => v,
                                1 => v & 0xFF00_FF00 | (v & 0xFF) << 16 | v >> 16 & 0xFF,
                                2 => v.swap_bytes(),
                                3 => v.rotate_right(8),
                                4 => v | 0xFF00_0000,
                                5 => 0xFF00_0000 | v & 0xFF00 | (v & 0xFF) << 16 | v >> 16 & 0xFF,
                                6 => v.swap_bytes() | 0xFF00_0000,
                                _ => v.rotate_right(8) | 0xFF00_0000,
                            };
                        }
                    }
                } else {
                    let mut put = |x: u32, y: u32, c: [f32; 4]| {
                        if x < w && y < h {
                            let i = (y * w + x) as usize;
                            if float {
                                out[i] = c;
                            } else {
                                out8[i] = pack8(c);
                            }
                        }
                    };
                    match base >> 24 {
                        0x85..=0x8B => {
                            for y in 0..h.div_ceil(4) {
                                for x in 0..w.div_ceil(4) {
                                    let o = pos(x, y);
                                    let Some(b) = d.get(o..o + bytes as usize) else { continue };
                                    let c = bc(base >> 24, b);
                                    for k in 0..16u32 {
                                        let v = c[k as usize];
                                        let v = match base >> 24 {
                                            0x85..=0x87 => swizzle4(if sw == 1 { 1 } else if sw >= 4 { 4 } else { 0 }, v),
                                            0x88 | 0x89 => swizzle1(sw, v[0]),
                                            _ => swizzle2(sw, v[0], v[1]),
                                        };
                                        put(4 * x + k % 4, 4 * y + k / 4, v);
                                    }
                                }
                            }
                        }
                        0x94 => {
                            for y in 0..h {
                                for x in 0..w {
                                    let b = word(pos(x / 2, y)) as usize;
                                    put(x, y, pal[if x & 1 != 0 { b >> 4 } else { b & 15 }]);
                                }
                            }
                        }
                        0x95 => {
                            for y in 0..h {
                                for x in 0..w {
                                    put(x, y, pal[word(pos(x, y)) as usize & 255]);
                                }
                            }
                        }
                        0x90..=0x92 => yuv(m, t, at, w, h, &mut put),
                        _ => {
                            for y in 0..h {
                                for x in 0..w {
                                    put(x, y, texel(base, sw, word(pos(x, y))));
                                }
                            }
                        }
                    }
                }
            }
            at = at.wrapping_add(total);
            levels.push(Level { w, h, t: if float { Texels::F(out) } else { Texels::U8(out8) } });
        }
        faces.push(levels);
    }
    Image { faces, unknown: false }
}

fn yuv(m: &Mem, t: &TexWords, at: u32, w: u32, h: u32, put: &mut dyn FnMut(u32, u32, [f32; 4])) {
    let fmt = t.format();
    let sw = fmt >> 12 & 7;
    let hd = if fmt >> 24 == 0x92 { sw >= 4 } else { sw >= 2 };
    let conv = |y: u32, u: u32, v: u32| {
        let (y, u, v) = ((y as f32 - 16.0) * 1.164_383, u as f32 - 128.0, v as f32 - 128.0);
        let (a, b, c, d) = if hd { (1.792_741, 0.213_249, 0.532_909, 2.112_402) } else { (1.596_027, 0.391_762, 0.812_968, 2.017_232) };
        [(y + a * v) / 255.0, (y - b * u - c * v) / 255.0, (y + d * u) / 255.0, 1.0]
    };
    let pw = w.next_multiple_of(8);
    for y in 0..h {
        for x in 0..w {
            let (l, u, v) = match fmt >> 24 {
                0x92 => {
                    let p = at + (y * pw + (x & !1)) * 2;
                    let b = |i: u32| m.r8(p + i) as u32;
                    let o = x & 1;
                    match sw & 3 {
                        0 => (b(2 * o), b(1), b(3)),
                        1 => (b(2 * o), b(3), b(1)),
                        2 => (b(1 + 2 * o), b(0), b(2)),
                        _ => (b(1 + 2 * o), b(2), b(0)),
                    }
                }
                k => {
                    let l = m.r8(at + y * pw + x) as u32;
                    let c = at + pw * h;
                    let (a, b) = if k == 0x90 {
                        let p = c + (y / 2) * pw + (x & !1);
                        (m.r8(p) as u32, m.r8(p + 1) as u32)
                    } else {
                        let cs = pw / 2;
                        (m.r8(c + (y / 2) * cs + x / 2) as u32, m.r8(c + cs * h.div_ceil(2) + (y / 2) * cs + x / 2) as u32)
                    };
                    if sw & 1 != 0 { (l, b, a) } else { (l, a, b) }
                }
            };
            put(x, y, conv(l, u, v));
        }
    }
}

/// Texture prête à lire.
#[derive(Clone)]
pub struct Sampler {
    pub img: std::sync::Arc<Image>,
    pub(crate) u_mode: u32,
    pub(crate) v_mode: u32,
    pub(crate) mag: bool,
    pub(crate) min: bool,
    pub(crate) mip: bool,
    pub(crate) mip_linear: bool,
    pub(crate) bias: f32,
    pub(crate) gamma: bool,
    /// Texture prise telle quelle dans une image tenue sur le processeur graphique (numéro de surface, 0 sinon) :
    /// `img` est alors vide, et `words` sert à la décoder si le dessin logiciel doit s'en charger.
    pub fb: u32,
    pub words: TexWords,
}

impl Sampler {
    pub fn new(t: &TexWords, img: std::sync::Arc<Image>) -> Sampler {
        let strided = t.kind() == T_STRIDED;
        let mag = t.f(0, 12, 2);
        let min = if strided { mag } else { t.f(0, 10, 2) };
        Sampler {
            img,
            u_mode: t.f(0, 6, 3),
            v_mode: t.f(0, 3, 3),
            mag: mag & 1 != 0 || mag == 2,
            min: min == 1 || min == 2,
            mip: !strided && t.mips() > 1,
            mip_linear: !strided && t.f(0, 9, 1) != 0,
            bias: if strided { 0.0 } else { (t.f(0, 21, 6) as f32 - 31.0) / 8.0 },
            gamma: t.f(0, 27, 2) != 0,
            fb: 0,
            words: *t,
        }
    }
    /// Texture qui est une image dessinée sur le processeur graphique (voir `gpu::Gpu::direct`).
    pub fn surface(t: &TexWords, id: u32) -> Sampler {
        let img = Image { faces: vec![vec![Level { w: t.width(), h: t.height(), t: Texels::U8(Vec::new()) }]], unknown: false };
        Sampler { fb: id, ..Sampler::new(t, std::sync::Arc::new(img)) }
    }
    fn wrap(mode: u32, i: i32, n: i32) -> i32 {
        match mode {
            0 | 4 => i.rem_euclid(n),
            1 => {
                let k = i.rem_euclid(2 * n);
                if k < n { k } else { 2 * n - 1 - k }
            }
            3 => {
                let k = if i < 0 { -1 - i } else { i };
                k.min(n - 1)
            }
            _ => i.clamp(0, n - 1),
        }
    }
    fn fetch(&self, l: &Level, x: i32, y: i32) -> [f32; 4] {
        let x = Self::wrap(self.u_mode, x, l.w as i32);
        let y = Self::wrap(self.v_mode, y, l.h as i32);
        let i = (y as u32 * l.w + x as u32) as usize;
        let mut c = match &l.t {
            Texels::U8(v) => {
                let p = v[i];
                [(p & 255) as f32 / 255.0, (p >> 8 & 255) as f32 / 255.0, (p >> 16 & 255) as f32 / 255.0, (p >> 24) as f32 / 255.0]
            }
            Texels::F(v) => v[i],
        };
        if self.gamma {
            for v in &mut c[..3] {
                *v = if *v <= 0.040_45 { *v / 12.92 } else { super::usse::exp2(2.4 * super::usse::log2((*v + 0.055) / 1.055)) };
            }
        }
        c
    }
    fn level(&self, f: usize, l: usize, u: f32, v: f32, linear: bool) -> [f32; 4] {
        let l = &self.img.faces[f][l];
        let lim = |x: f32| if x.is_finite() { x.clamp(-1e6, 1e6) } else { 0.0 };
        let (x, y) = (lim(u * l.w as f32), lim(v * l.h as f32));
        if !linear {
            return self.fetch(l, x.floor() as i32, y.floor() as i32);
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (fx, fy) = (x.floor(), y.floor());
        let (a, b) = (x - fx, y - fy);
        let (i, j) = (fx as i32, fy as i32);
        let (p, q, r, s) = (self.fetch(l, i, j), self.fetch(l, i + 1, j), self.fetch(l, i, j + 1), self.fetch(l, i + 1, j + 1));
        std::array::from_fn(|k| {
            let t = p[k] + (q[k] - p[k]) * a;
            let w = r[k] + (s[k] - r[k]) * a;
            t + (w - t) * b
        })
    }
    /// Niveau de détail d'après les dérivées (en texels du niveau 0).
    pub fn lod(&self, dx: [f32; 2], dy: [f32; 2]) -> f32 {
        let l = &self.img.faces[0][0];
        let (w, h) = (l.w as f32, l.h as f32);
        let a = (dx[0] * w).powi(2) + (dx[1] * h).powi(2);
        let b = (dy[0] * w).powi(2) + (dy[1] * h).powi(2);
        0.5 * super::usse::log2(a.max(b).max(1e-20))
    }
    pub fn face(&self, c: [f32; 3]) -> (usize, f32, f32) {
        if self.img.faces.len() < 6 {
            return (0, c[0], c[1]);
        }
        let a = c.map(f32::abs);
        let (f, u, v, m) = if a[0] >= a[1] && a[0] >= a[2] {
            if c[0] >= 0.0 { (0, -c[2], -c[1], a[0]) } else { (1, c[2], -c[1], a[0]) }
        } else if a[1] >= a[2] {
            if c[1] >= 0.0 { (2, c[0], c[2], a[1]) } else { (3, c[0], -c[2], a[1]) }
        } else if c[2] >= 0.0 {
            (4, c[0], -c[1], a[2])
        } else {
            (5, -c[0], -c[1], a[2])
        };
        let m = m.max(1e-20);
        (f, (u / m + 1.0) * 0.5, (v / m + 1.0) * 0.5)
    }
    pub fn sample(&self, c: [f32; 3], lod: f32) -> [f32; 4] {
        let (f, u, v) = self.face(c);
        let lod = lod + self.bias;
        if lod <= 0.0 {
            return self.level(f, 0, u, v, self.mag);
        }
        let n = self.img.faces[f].len();
        if !self.mip || n == 1 {
            return self.level(f, 0, u, v, self.min);
        }
        if self.mip_linear {
            let l = lod.min((n - 1) as f32);
            let i = l.floor() as usize;
            let t = l - i as f32;
            let a = self.level(f, i, u, v, self.min);
            if t == 0.0 || i + 1 >= n {
                return a;
            }
            let b = self.level(f, i + 1, u, v, self.min);
            return std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        }
        self.level(f, ((lod + 0.5) as usize).min(n - 1), u, v, self.min)
    }
}
