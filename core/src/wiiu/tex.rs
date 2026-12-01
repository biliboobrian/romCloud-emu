//! Formats de la puce (textures, cibles, sommets), décodage des textures et échantillonnage.
use std::sync::{Arc, OnceLock};

use super::tile;

/// Interprétation des entiers.
pub const UNORM: u32 = 0;
pub const SNORM: u32 = 1;
pub const USCALED: u32 = 2;
pub const SSCALED: u32 = 3;
pub const UINT: u32 = 4;
pub const SINT: u32 = 5;
pub const SRGB: u32 = 6;
pub const FLOAT: u32 = 7;

/// Bits par élément et côté des blocs.
pub fn bpp(f: u32) -> (u32, u32) {
    match f {
        1..=3 => (8, 1),
        5..=12 => (16, 1),
        13..=27 => (32, 1),
        28..=32 => (64, 1),
        34 | 35 => (128, 1),
        44 => (24, 1),
        45 | 46 => (48, 1),
        47 | 48 => (96, 1),
        49 | 52 => (64, 4),
        50 | 51 | 53 => (128, 4),
        _ => (32, 1),
    }
}
/// Composantes : bits de chacune, de la moins forte à la plus forte, et flottant.
pub fn comps(f: u32) -> (&'static [u32], bool) {
    match f {
        1 => (&[8], false),
        2 => (&[4, 4], false),
        3 => (&[2, 3, 3], false),
        5 => (&[16], false),
        6 => (&[16], true),
        7 => (&[8, 8], false),
        8 => (&[5, 6, 5], false),
        9 => (&[5, 5, 6], false),
        10 => (&[5, 5, 5, 1], false),
        11 => (&[4, 4, 4, 4], false),
        12 => (&[1, 5, 5, 5], false),
        13 => (&[32], false),
        14 => (&[32], true),
        15 => (&[16, 16], false),
        16 => (&[16, 16], true),
        17 | 18 => (&[24, 8], false),
        19 | 20 => (&[8, 24], false),
        21 => (&[11, 11, 10], false),
        22 => (&[11, 11, 10], true),
        23 => (&[10, 11, 11], false),
        24 => (&[10, 11, 11], true),
        25 => (&[10, 10, 10, 2], false),
        26 => (&[8, 8, 8, 8], false),
        27 => (&[2, 10, 10, 10], false),
        28 => (&[32, 8], true),
        29 => (&[32, 32], false),
        30 => (&[32, 32], true),
        31 => (&[16, 16, 16, 16], false),
        32 => (&[16, 16, 16, 16], true),
        34 => (&[32, 32, 32, 32], false),
        35 => (&[32, 32, 32, 32], true),
        44 => (&[8, 8, 8], false),
        45 => (&[16, 16, 16], false),
        46 => (&[16, 16, 16], true),
        47 => (&[32, 32, 32], false),
        48 => (&[32, 32, 32], true),
        _ => (&[8, 8, 8, 8], false),
    }
}

/// Petit flottant (e bits d'exposant, m de mantisse, signe éventuel au-dessus) → simple.
pub fn small_float(v: u32, e: u32, m: u32, signed: bool) -> f32 {
    let man = v & ((1 << m) - 1);
    let exp = v >> m & ((1 << e) - 1);
    let neg = signed && v >> (e + m) & 1 != 0;
    let bias = (1 << (e - 1)) - 1;
    let r = if exp == (1 << e) - 1 {
        if man != 0 {
            f32::NAN
        } else {
            f32::INFINITY
        }
    } else if exp == 0 {
        man as f32 * 2f32.powi(1 - bias - m as i32)
    } else {
        (1.0 + man as f32 / (1u32 << m) as f32) * 2f32.powi(exp as i32 - bias)
    };
    if neg {
        -r
    } else {
        r
    }
}
pub fn to_small(v: f32, e: u32, m: u32, signed: bool) -> u32 {
    let sign = if signed && v.is_sign_negative() { 1u32 << (e + m) } else { 0 };
    if v.is_nan() {
        return sign | ((1 << (e + m)) - 1);
    }
    let a = if signed { v.abs() } else { v.max(0.0) };
    let bias = (1i32 << (e - 1)) - 1;
    let max_e = (1u32 << e) - 1;
    if a == 0.0 {
        return sign;
    }
    let ex = (a.to_bits() >> 23 & 255) as i32 - 127;
    if ex > bias {
        return sign | max_e << m;
    }
    let r = if ex < 1 - bias {
        // Sous-normal, arrondi au plus proche pair.
        (a as f64 * 2f64.powi(bias - 1 + m as i32)).round_ties_even() as u32
    } else {
        let man = (a as f64 / 2f64.powi(ex) - 1.0) * (1u64 << m) as f64;
        (((ex + bias) as u32) << m) + man.round_ties_even() as u32
    };
    sign | r.min(max_e << m)
}
pub fn half(v: u16) -> f32 {
    small_float(v as u32, 5, 10, true)
}

/// Une composante → flottant, ou bits entiers (types entiers).
fn conv(v: u32, bits: u32, float: bool, num: u32) -> f32 {
    let max = if bits == 32 { u32::MAX } else { (1 << bits) - 1 };
    if float {
        return match bits {
            32 => f32::from_bits(v),
            16 => half(v as u16),
            11 => small_float(v, 5, 6, false),
            10 => small_float(v, 5, 5, false),
            _ => v as f32 / max as f32,
        };
    }
    let s = if bits == 32 { v as i32 } else { ((v << (32 - bits)) as i32) >> (32 - bits) };
    match num {
        SNORM => (s as f32 / (max >> 1) as f32).max(-1.0),
        USCALED => v as f32,
        SSCALED => s as f32,
        UINT => f32::from_bits(v),
        SINT => f32::from_bits(s as u32),
        FLOAT if bits == 32 => f32::from_bits(v),
        _ => (v as f64 / max as f64) as f32,
    }
}
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        super::fmath::powf((v + 0.055) / 1.055, 2.4)
    }
}
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * super::fmath::powf(v, 1.0 / 2.4) - 0.055
    }
}
pub fn srgb_lut() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

/// Élément (petit-boutiste) → quatre composantes ; absentes : 0, 0, 0, 1 (1 entier pour les types entiers).
pub fn unpack(f: u32, num: u32, b: &[u8]) -> [f32; 4] {
    let (c, float) = comps(f);
    let one = if matches!(num, UINT | SINT) && !float { f32::from_bits(1) } else { 1.0 };
    let mut o = [0.0, 0.0, 0.0, one];
    let mut w = [0u8; 16];
    let n = b.len().min(16);
    w[..n].copy_from_slice(&b[..n]);
    let v = u128::from_le_bytes(w);
    let mut at = 0;
    for (i, &k) in c.iter().enumerate() {
        let x = (v >> at) as u32 & if k == 32 { u32::MAX } else { (1 << k) - 1 };
        o[i] = conv(x, k, float, num);
        at += k;
    }
    // Profondeur 24 bits et gabarit : le gabarit est entier.
    if num == SRGB {
        for x in &mut o[..3] {
            *x = srgb_to_linear(*x);
        }
    }
    o
}
/// Quatre composantes → élément petit-boutiste.
pub fn pack(f: u32, num: u32, v: [f32; 4], out: &mut [u8]) {
    let (c, float) = comps(f);
    let mut r = 0u128;
    let mut at = 0;
    for (i, &k) in c.iter().enumerate() {
        let max = if k == 32 { u32::MAX } else { (1u32 << k) - 1 };
        let mut x = v[i];
        if num == SRGB && i < 3 {
            x = linear_to_srgb(x.clamp(0.0, 1.0));
        }
        let e = if float {
            match k {
                32 => x.to_bits(),
                16 => to_small(x, 5, 10, true),
                11 => to_small(x, 5, 6, false),
                10 => to_small(x, 5, 5, false),
                _ => (x * max as f32) as u32,
            }
        } else {
            match num {
                SNORM => ((x.clamp(-1.0, 1.0) * (max >> 1) as f32).round_ties_even() as i32) as u32 & max,
                USCALED => (x.max(0.0) as u32).min(max),
                SSCALED => (x as i32) as u32 & max,
                UINT => x.to_bits().min(max),
                SINT => {
                    let h = (max >> 1) as i32;
                    (x.to_bits() as i32).clamp(-h - 1, h) as u32 & max
                }
                _ if k == 32 => x.to_bits(),
                _ => (x.clamp(0.0, 1.0) as f64 * max as f64 + 0.5) as u32,
            }
        };
        r |= (e as u128) << at;
        at += k;
    }
    let b = r.to_le_bytes();
    let n = out.len().min(16);
    out[..n].copy_from_slice(&b[..n]);
}

// --- Textures ---

#[derive(Clone)]
pub enum Texels {
    /// 0xAABBGGRR.
    Rgba(Vec<u32>),
    Float(Vec<[f32; 4]>),
}
#[derive(Clone)]
pub struct Level {
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub px: Texels,
}
#[derive(Clone)]
pub struct Texture {
    /// 0 1D, 1 2D, 2 3D, 3 cube, 4 tableau 1D, 5 tableau 2D.
    pub dim: u32,
    pub levels: Vec<Level>,
    pub srgb: bool,
    /// Valeurs entières (pas de filtrage).
    pub int: bool,
}

fn rgb565(v: u32) -> [u32; 4] {
    let (r, g, b) = (v >> 11, v >> 5 & 63, v & 31);
    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2, 255]
}
/// Palette d'un bloc BC1 à BC3 (`four` : toujours quatre couleurs).
fn bc_colors(b: &[u8], four: bool) -> [u32; 16] {
    let (c0, c1) = (u16::from_le_bytes([b[0], b[1]]) as u32, u16::from_le_bytes([b[2], b[3]]) as u32);
    let (a, c) = (rgb565(c0), rgb565(c1));
    let mut p = [a, c, [0; 4], [0; 4]];
    for i in 0..3 {
        if four || c0 > c1 {
            p[2][i] = (2 * a[i] + c[i] + 1) / 3;
            p[3][i] = (a[i] + 2 * c[i] + 1) / 3;
        } else {
            p[2][i] = (a[i] + c[i]) / 2;
        }
    }
    p[2][3] = 255;
    p[3][3] = if four || c0 > c1 { 255 } else { 0 };
    let bits = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    std::array::from_fn(|i| {
        let c = p[(bits >> (2 * i) & 3) as usize];
        c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24
    })
}
/// Bloc à une composante (BC3 alpha, BC4, BC5) : valeurs de 0 à 255, ou -127 à 127 signées.
fn bc_alpha(b: &[u8], signed: bool) -> [f32; 16] {
    let g = |v: u8| if signed { (v as i8 as f32).max(-127.0) } else { v as f32 };
    let (a0, a1) = (g(b[0]), g(b[1]));
    let mut p = [a0, a1, 0.0, 0.0, 0.0, 0.0, if signed { -127.0 } else { 0.0 }, if signed { 127.0 } else { 255.0 }];
    if a0 > a1 {
        for i in 1..7 {
            p[i + 1] = ((7 - i) as f32 * a0 + i as f32 * a1) / 7.0;
        }
    } else {
        for i in 1..5 {
            p[i + 1] = ((5 - i) as f32 * a0 + i as f32 * a1) / 5.0;
        }
    }
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= (b[2 + i] as u64) << (8 * i);
    }
    std::array::from_fn(|i| p[(bits >> (3 * i) & 7) as usize])
}

/// Image linéaire (éléments du format) → texels.
pub fn decode(f: u32, num: u32, w: u32, h: u32, lin: &[u8], out: &mut Texels) {
    let (bits, block) = bpp(f);
    let n = (bits / 8) as usize;
    if block == 4 {
        let bw = w.div_ceil(4) as usize;
        let signed = num == SNORM;
        for by in 0..h.div_ceil(4) as usize {
            for bx in 0..bw {
                let b = &lin[(by * bw + bx) * n..][..n];
                let mut f4 = [[0f32; 4]; 16];
                let mut c4 = [0u32; 16];
                match f {
                    49 => c4 = bc_colors(b, false),
                    50 => {
                        c4 = bc_colors(&b[8..], true);
                        for (i, c) in c4.iter_mut().enumerate() {
                            let a = (b[i / 2] >> (4 * (i & 1)) & 15) as u32 * 17;
                            *c = *c & 0xFF_FFFF | a << 24;
                        }
                    }
                    51 => {
                        c4 = bc_colors(&b[8..], true);
                        for (c, a) in c4.iter_mut().zip(bc_alpha(b, false)) {
                            *c = *c & 0xFF_FFFF | ((a + 0.5) as u32) << 24;
                        }
                    }
                    _ => {
                        let s = if signed { 127.0 } else { 255.0 };
                        let r = bc_alpha(b, signed);
                        let g = if f == 53 { bc_alpha(&b[8..], signed) } else { [0.0; 16] };
                        for i in 0..16 {
                            f4[i] = [r[i] / s, g[i] / s, 0.0, 1.0];
                        }
                    }
                }
                for i in 0..16 {
                    let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                    if x < w as usize && y < h as usize {
                        match out {
                            Texels::Rgba(v) => v.push_at(y * w as usize + x, c4[i]),
                            Texels::Float(v) => v[y * w as usize + x] = f4[i],
                        }
                    }
                }
            }
        }
        return;
    }
    match out {
        Texels::Rgba(v) => {
            for (o, b) in v.iter_mut().zip(lin.chunks_exact(n)) {
                *o = match f {
                    26 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    1 => b[0] as u32 | 0xFF00_0000,
                    7 => b[0] as u32 | (b[1] as u32) << 8 | 0xFF00_0000,
                    _ => {
                        let c = unpack(f, UNORM, b);
                        c.iter().enumerate().map(|(i, x)| ((x * 255.0 + 0.5) as u32) << (8 * i)).sum()
                    }
                };
            }
        }
        Texels::Float(v) => {
            for (o, b) in v.iter_mut().zip(lin.chunks_exact(n)) {
                *o = unpack(f, num, b);
            }
        }
    }
}
trait PushAt {
    fn push_at(&mut self, i: usize, v: u32);
}
impl PushAt for Vec<u32> {
    fn push_at(&mut self, i: usize, v: u32) {
        self[i] = v;
    }
}
/// Les texels tiennent-ils exactement dans 4 × 8 bits ?
pub fn fits_rgba(f: u32, num: u32) -> bool {
    matches!(num, UNORM | SRGB) && matches!(f, 1 | 2 | 3 | 7 | 8 | 10 | 11 | 12 | 26 | 49 | 50 | 51)
}

/// Description complète d'une texture liée.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Desc {
    pub dim: u32,
    pub mode: u32,
    pub depth_tile: bool,
    pub pitch: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub format: u32,
    pub num: u32,
    pub base: u32,
    pub mips: u32,
    /// Premier et dernier niveau, première et dernière tranche.
    pub level: (u32, u32),
    pub slice: (u32, u32),
}

impl Desc {
    pub fn from_regs(r: &[u32]) -> Desc {
        let signed = r[4] & 3 == 1;
        let num = match (r[4] >> 8 & 3, signed) {
            (0, false) => {
                if r[4] >> 11 & 1 != 0 {
                    SRGB
                } else {
                    UNORM
                }
            }
            (0, true) => SNORM,
            (1, false) => UINT,
            (1, true) => SINT,
            (_, false) => USCALED,
            (_, true) => SSCALED,
        };
        Desc { dim: r[0] & 7, mode: r[0] >> 3 & 15, depth_tile: r[0] >> 7 & 1 != 0, pitch: ((r[0] >> 8 & 0x7FF) + 1) * 8, w: (r[0] >> 19) + 1, h: (r[1] & 0x1FFF) + 1, d: (r[1] >> 13 & 0x1FFF) + 1, format: r[1] >> 26, num, base: r[2] << 8, mips: r[3] << 8, level: (r[4] >> 28, r[5] & 15), slice: (r[5] >> 4 & 0x1FFF, r[5] >> 17 & 0x1FFF) }
    }
    /// Niveau `lvl` : (rangement, adresse, niveau).
    pub fn level_at(&self, lvl: u32) -> (tile::Level, u32) {
        let (bits, block) = bpp(self.format);
        let vol = self.dim == 2;
        let n = if self.dim == 3 { self.d.max(6).next_multiple_of(6) } else { self.d };
        let macro_ = tile::is_macro(self.mode);
        let sw = |a: u32| if macro_ { (a & !0x700, a >> 8 & 7) } else { (a, 0) };
        let mk = |l: u32| tile::level(self.mode, bits, block, self.w, self.h, n, vol, l, self.depth_tile);
        if lvl == 0 {
            let mut t = mk(0);
            t.l.pitch = self.pitch / block.max(1);
            if block == 4 && self.pitch < self.w {
                t.l.pitch = self.pitch;
            }
            let (a, s) = sw(self.base);
            t.l.swizzle = s;
            return (t, a);
        }
        let (mut a, s) = sw(self.mips);
        let mut t = mk(1);
        for l in 1..lvl {
            let next = mk(l + 1);
            a = (a + t.size).next_multiple_of(next.align);
            t = next;
        }
        if tile::is_macro(t.l.mode) {
            t.l.swizzle = s;
        }
        (t, a)
    }
    /// Plage de mémoire (début, octets) lue par la texture.
    pub fn range(&self) -> Vec<(u32, u32)> {
        let mut v = Vec::new();
        for l in 0..=self.level.1.min(13) {
            let (t, a) = self.level_at(l);
            let slices = if self.dim == 2 { 1 } else { 1 };
            v.push((a, (t.size * slices).max(t.l.pitch * t.l.height * t.l.bpp / 8)));
        }
        v
    }
    /// Décode toute la texture depuis la mémoire.
    pub fn load(&self, mem: &super::mem::Mem) -> Texture {
        let (bits, _) = bpp(self.format);
        let cube = self.dim == 3;
        let rgba = fits_rgba(self.format, self.num);
        let mut levels = Vec::new();
        for l in 0..=self.level.1.min(13) {
            let (t, a) = self.level_at(l);
            let (w, h) = ((self.w >> l).max(1), if matches!(self.dim, 0 | 4) { 1 } else { (self.h >> l).max(1) });
            let d = match self.dim {
                2 => (self.d >> l).max(1),
                3 => self.d.max(6),
                4 | 5 => self.d,
                _ => 1,
            };
            let px = (w * h) as usize;
            let mut all = if rgba { Texels::Rgba(Vec::with_capacity(px * d as usize)) } else { Texels::Float(Vec::with_capacity(px * d as usize)) };
            let mut lin = vec![0u8; (t.w * t.h * bits / 8) as usize];
            let room = mem.room(a);
            for s in 0..d {
                if let Some(p) = mem.ptr(a, 1) {
                    tile::copy(p, room, &t.l, s, t.w, t.h, &mut lin, false);
                }
                match &mut all {
                    Texels::Rgba(v) => {
                        let mut o = Texels::Rgba(vec![0; px]);
                        decode(self.format, self.num, w, h, &lin, &mut o);
                        if let Texels::Rgba(o) = o {
                            v.extend(o);
                        }
                    }
                    Texels::Float(v) => {
                        let mut o = Texels::Float(vec![[0.0; 4]; px]);
                        decode(self.format, self.num, w, h, &lin, &mut o);
                        if let Texels::Float(o) = o {
                            v.extend(o);
                        }
                    }
                }
            }
            levels.push(Level { w, h, d, px: all });
            if w == 1 && h == 1 && (self.dim != 2 || d == 1) && !cube {
                break;
            }
        }
        Texture { dim: self.dim, levels, srgb: rgba && self.num == SRGB, int: matches!(self.num, UINT | SINT) && !comps(self.format).1 }
    }
}

// --- Échantillonnage ---

#[derive(Clone)]
pub struct Bound {
    pub tex: Arc<Texture>,
    /// Sélection des composantes (0-3, 4 : 0, 5 : 1).
    pub sel: [u8; 4],
    pub first_level: u32,
    pub last_level: u32,
    pub slice: (u32, u32),
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Sampler {
    pub clamp: [u32; 3],
    pub mag: bool,
    pub min: bool,
    pub zfilter: bool,
    /// 0 aucun, 1 plus proche, 2 linéaire.
    pub mip: u32,
    pub border: [f32; 4],
    pub lod: [f32; 3],
    pub compare: u32,
}
impl Sampler {
    pub fn from_regs(r: &[u32], border: [f32; 4]) -> Sampler {
        let b = match r[0] >> 22 & 3 {
            0 => [0.0; 4],
            1 => [0.0, 0.0, 0.0, 1.0],
            2 => [1.0; 4],
            _ => border,
        };
        let bias = ((r[1] >> 20) as i32) << 20 >> 20;
        Sampler { clamp: [r[0] & 7, r[0] >> 3 & 7, r[0] >> 6 & 7], mag: r[0] >> 9 & 7 != 0, min: r[0] >> 12 & 7 != 0, zfilter: r[0] >> 15 & 3 == 2, mip: r[0] >> 17 & 3, border: b, lod: [(r[1] & 0x3FF) as f32 / 64.0, (r[1] >> 10 & 0x3FF) as f32 / 64.0, bias as f32 / 64.0], compare: r[0] >> 26 & 7 }
    }
}

/// Texel d'un axe après le mode d'adressage ; None : bord.
fn wrap(i: i32, n: i32, mode: u32) -> Option<i32> {
    match mode {
        0 => Some(i.rem_euclid(n)),
        1 => {
            let m = i.rem_euclid(2 * n);
            Some(if m < n { m } else { 2 * n - 1 - m })
        }
        2 | 4 => Some(i.clamp(0, n - 1)),
        3 | 5 => Some(if i < 0 { -1 - i } else { i }.clamp(0, n - 1)),
        6 => (0..n).contains(&i).then_some(i),
        _ => {
            let i = if i < 0 { -1 - i } else { i };
            (i < n).then_some(i)
        }
    }
}

impl Texture {
    #[inline]
    fn texel(&self, l: &Level, x: i32, y: i32, z: i32) -> [f32; 4] {
        let i = ((z as u32 * l.h + y as u32) * l.w + x as u32) as usize;
        match &l.px {
            Texels::Rgba(v) => {
                let p = v.get(i).copied().unwrap_or(0);
                let c = |k: u32| (p >> k & 255) as f32 * (1.0 / 255.0);
                if self.srgb {
                    let t = srgb_lut();
                    let s = |k: u32| t[(p >> k & 255) as usize];
                    [s(0), s(8), s(16), c(24)]
                } else {
                    [c(0), c(8), c(16), c(24)]
                }
            }
            Texels::Float(v) => v.get(i).copied().unwrap_or([0.0; 4]),
        }
    }
    fn fetch(&self, l: &Level, s: &Sampler, x: i32, y: i32, z: i32) -> [f32; 4] {
        match (wrap(x, l.w as i32, s.clamp[0]), wrap(y, l.h as i32, s.clamp[1])) {
            (Some(x), Some(y)) if z >= 0 && z < l.d as i32 => self.texel(l, x, y, z),
            _ => s.border,
        }
    }
    /// Un niveau, une tranche : u et v en texels.
    fn plane(&self, l: &Level, s: &Sampler, u: f32, v: f32, z: i32, linear: bool, cmp: Option<f32>) -> [f32; 4] {
        let test = |c: [f32; 4]| match cmp {
            Some(r) => [compare(s.compare, r, c[0]) as u32 as f32; 4],
            None => c,
        };
        if !linear || self.int {
            return test(self.fetch(l, s, u.floor() as i32, v.floor() as i32, z));
        }
        let (u, v) = (u - 0.5, v - 0.5);
        let (x, y) = (u.floor(), v.floor());
        // Poids sur 8 bits, comme l'unité de texture.
        let (fx, fy) = (((u - x) * 256.0).floor() / 256.0, ((v - y) * 256.0).floor() / 256.0);
        let (x, y) = (x as i32, y as i32);
        let (a, b) = (test(self.fetch(l, s, x, y, z)), test(self.fetch(l, s, x + 1, y, z)));
        if matches!(self.dim, 0 | 4) {
            return std::array::from_fn(|i| a[i] + (b[i] - a[i]) * fx);
        }
        let (c, d) = (test(self.fetch(l, s, x, y + 1, z)), test(self.fetch(l, s, x + 1, y + 1, z)));
        std::array::from_fn(|i| {
            let t = a[i] + (b[i] - a[i]) * fx;
            let w = c[i] + (d[i] - c[i]) * fx;
            t + (w - t) * fy
        })
    }
    /// Échantillon d'un niveau ; `c` normalisées (`raw` : en texels). Cube : (s, t, face).
    #[allow(clippy::too_many_arguments)]
    fn at_level(&self, b: &Bound, s: &Sampler, lvl: u32, c: [f32; 3], raw: [bool; 3], off: [f32; 3], linear: bool, cmp: Option<f32>) -> [f32; 4] {
        let l = &self.levels[(lvl as usize).min(self.levels.len() - 1)];
        let scale = |v: f32, n: u32, raw: bool| if raw { v } else { v * n as f32 };
        let (u, v) = (scale(c[0], l.w, raw[0]) + off[0], scale(c[1], l.h, raw[1]) + off[1]);
        match self.dim {
            2 => {
                let w = scale(c[2], l.d, raw[2]) + off[2];
                if !s.zfilter && !linear {
                    let z = wrap(w.floor() as i32, l.d as i32, s.clamp[2]);
                    return z.map_or(s.border, |z| self.plane(l, s, u, v, z, linear, cmp));
                }
                let w = w - 0.5;
                let (z, f) = (w.floor(), w - w.floor());
                let p = |z: i32| wrap(z, l.d as i32, s.clamp[2]).map_or(s.border, |z| self.plane(l, s, u, v, z, linear, cmp));
                let (a, d) = (p(z as i32), p(z as i32 + 1));
                std::array::from_fn(|i| a[i] + (d[i] - a[i]) * f)
            }
            3 => {
                // L'unité reçoit s et t entre 1 et 2, et la face.
                let face = (c[2] + 0.5).floor().clamp(0.0, 5.0) as i32;
                self.plane(l, s, (c[0] - 1.0) * l.w as f32, (c[1] - 1.0) * l.h as f32, face, linear, cmp)
            }
            4 => self.plane(l, s, u, 0.5, ((c[1] + 0.5).floor().max(0.0) as u32 + b.slice.0).min(b.slice.1).min(l.d - 1) as i32, linear, cmp),
            5 | 7 => self.plane(l, s, u, v, ((c[2] + 0.5).floor().max(0.0) as u32 + b.slice.0).min(b.slice.1).min(l.d - 1) as i32, linear, cmp),
            0 => self.plane(l, s, u, 0.5, 0, linear, cmp),
            _ => self.plane(l, s, u, v, b.slice.0.min(l.d - 1) as i32, linear, cmp),
        }
    }
}

pub fn compare(f: u32, a: f32, b: f32) -> bool {
    match f {
        0 => false,
        1 => a < b,
        2 => a == b,
        3 => a <= b,
        4 => a > b,
        5 => a != b,
        6 => a >= b,
        _ => true,
    }
}

/// Opérations de l'unité de texture (codes R700).
pub const OP_LD: u32 = 3;
pub const OP_RESINFO: u32 = 4;
pub const OP_GET_LOD: u32 = 6;
pub const OP_GRAD_H: u32 = 7;
pub const OP_GRAD_V: u32 = 8;
pub const OP_FETCH4: u32 = 15;
pub const OP_SAMPLE: u32 = 16;

impl Bound {
    /// Cas courant : image 2D de quatre octets, un seul niveau, coordonnées normalisées, sans comparaison ; quatre fils à
    /// la fois. Mêmes calculs que `sample` ; None : autre cas.
    pub fn sample_fast(&self, s: &Sampler, u: &[f32; 4], v: &[f32; 4], lod: f32) -> Option<[[f32; 4]; 4]> {
        let t = &*self.tex;
        if t.dim != 1 || t.levels.len() != 1 && s.mip != 0 {
            return None;
        }
        let l = t.levels.get(if s.mip == 0 { self.first_level as usize } else { 0 })?;
        let Texels::Rgba(px) = &l.px else { return None };
        if t.srgb || s.clamp[0] > 2 || s.clamp[1] > 2 {
            return None;
        }
        let (w, h) = (l.w as i32, l.h as i32);
        let lod = lod.clamp(s.lod[0], s.lod[1].max(s.lod[0]));
        let linear = if lod > 0.0 { s.min } else { s.mag };
        let wr = |i: i32, n: i32, m: u32| -> i32 {
            if i >= 0 && i < n {
                return i;
            }
            match m {
                0 => i.rem_euclid(n),
                1 => {
                    let k = i.rem_euclid(2 * n);
                    if k < n {
                        k
                    } else {
                        2 * n - 1 - k
                    }
                }
                _ => i.clamp(0, n - 1),
            }
        };
        let get = |x: i32, y: i32| -> u32 { px.get((y * w + x) as usize).copied().unwrap_or(0) };
        let un = |p: u32| -> [f32; 4] { [(p & 255) as f32, (p >> 8 & 255) as f32, (p >> 16 & 255) as f32, (p >> 24) as f32].map(|x| x * (1.0 / 255.0)) };
        let mut o = [[0f32; 4]; 4];
        for k in 0..4 {
            let c: [f32; 4] = if linear {
                let (a, b) = (u[k] * w as f32 - 0.5, v[k] * h as f32 - 0.5);
                let (x, y) = (a.floor(), b.floor());
                let (fx, fy) = (((a - x) * 256.0).floor() / 256.0, ((b - y) * 256.0).floor() / 256.0);
                let (x, y) = (x as i32, y as i32);
                let (x0, x1) = (wr(x, w, s.clamp[0]), wr(x.wrapping_add(1), w, s.clamp[0]));
                let (y0, y1) = (wr(y, h, s.clamp[1]), wr(y.wrapping_add(1), h, s.clamp[1]));
                let (p, q, r, z) = (un(get(x0, y0)), un(get(x1, y0)), un(get(x0, y1)), un(get(x1, y1)));
                std::array::from_fn(|i| {
                    let t = p[i] + (q[i] - p[i]) * fx;
                    let b = r[i] + (z[i] - r[i]) * fx;
                    t + (b - t) * fy
                })
            } else {
                un(get(wr((u[k] * w as f32).floor() as i32, w, s.clamp[0]), wr((v[k] * h as f32).floor() as i32, h, s.clamp[1])))
            };
            for i in 0..4 {
                o[i][k] = match self.sel[i] {
                    j @ 0..=3 => c[j as usize],
                    5 => 1.0,
                    _ => 0.0,
                };
            }
        }
        Some(o)
    }
    pub fn select(&self, c: [f32; 4]) -> [f32; 4] {
        let one = if self.tex.int { f32::from_bits(1) } else { 1.0 };
        std::array::from_fn(|i| match self.sel[i] {
            k @ 0..=3 => c[k as usize],
            4 => 0.0,
            5 => one,
            _ => 0.0,
        })
    }
    /// LOD d'un quadruplet d'après les coordonnées voisines (ou gradients donnés).
    pub fn quad_lod(&self, c: &[[f32; 4]; 4], raw: [bool; 3], grad: Option<&[[[f32; 4]; 3]; 2]>) -> [f32; 4] {
        let l = &self.tex.levels[0];
        let dims = match self.tex.dim {
            2 => [l.w as f32, l.h as f32, l.d as f32],
            0 | 4 => [l.w as f32, 0.0, 0.0],
            _ => [l.w as f32, l.h as f32, 0.0],
        };
        let sc: [f32; 3] = std::array::from_fn(|i| if raw[i] && dims[i] != 0.0 { 1.0 } else { dims[i] });
        let lod = |dx: [f32; 3], dy: [f32; 3]| {
            let len = |d: [f32; 3]| (0..3).map(|i| (d[i] * sc[i]) * (d[i] * sc[i])).sum::<f32>();
            let m = len(dx).max(len(dy));
            if m > 0.0 && m.is_finite() {
                0.5 * super::fmath::log2(m as f64) as f32
            } else {
                -16.0
            }
        };
        match grad {
            Some(g) => std::array::from_fn(|k| lod(std::array::from_fn(|i| g[0][i][k]), std::array::from_fn(|i| g[1][i][k]))),
            None => {
                let cube = self.tex.dim == 3;
                // Cube : pas de dérivée à travers deux faces.
                let same = |a: usize, b: usize| !cube || c[2][a] == c[2][b];
                let dx = if same(0, 1) { std::array::from_fn(|i| c[i][1] - c[i][0]) } else { std::array::from_fn(|i| c[i][3] - c[i][2]) };
                let dy = if same(0, 2) { std::array::from_fn(|i| c[i][2] - c[i][0]) } else { std::array::from_fn(|i| c[i][3] - c[i][1]) };
                [lod(dx, dy); 4]
            }
        }
    }
    pub fn sample(&self, s: &Sampler, c: [f32; 3], raw: [bool; 3], off: [f32; 3], lod: f32, cmp: Option<f32>) -> [f32; 4] {
        let lod = lod.clamp(s.lod[0], s.lod[1].max(s.lod[0]));
        let t = &*self.tex;
        let last = (self.last_level as usize).min(t.levels.len() - 1) as f32;
        let first = (self.first_level as usize).min(t.levels.len() - 1) as f32;
        let linear = if lod > 0.0 { s.min } else { s.mag };
        let l = (lod + first).clamp(first, last.max(first));
        let r = match s.mip {
            0 => t.at_level(self, s, first as u32, c, raw, off, linear, cmp),
            1 => t.at_level(self, s, (l + 0.5).floor().min(last.max(first)) as u32, c, raw, off, linear, cmp),
            _ => {
                let a = l.floor();
                let f = ((l - a) * 256.0).floor() / 256.0;
                let x = t.at_level(self, s, a as u32, c, raw, off, linear, cmp);
                if f == 0.0 || a >= last {
                    x
                } else {
                    let y = t.at_level(self, s, a as u32 + 1, c, raw, off, linear, cmp);
                    std::array::from_fn(|i| x[i] + (y[i] - x[i]) * f)
                }
            }
        };
        self.select(r)
    }
    /// LD : texel désigné par des entiers.
    pub fn load(&self, c: [i32; 4]) -> [f32; 4] {
        let t = &*self.tex;
        let lvl = (c[3].max(0) as u32 + self.first_level) as usize;
        let Some(l) = t.levels.get(lvl) else { return self.select([0.0; 4]) };
        let z = match t.dim {
            2 => c[2],
            4 => c[1] + self.slice.0 as i32,
            5 | 7 => c[2] + self.slice.0 as i32,
            _ => self.slice.0.min(l.d - 1) as i32,
        };
        let y = if matches!(t.dim, 0 | 4) { 0 } else { c[1] };
        if c[0] < 0 || y < 0 || z < 0 || c[0] >= l.w as i32 || y >= l.h as i32 || z >= l.d as i32 {
            return self.select([0.0; 4]);
        }
        self.select(t.texel(l, c[0], y, z))
    }
    /// FETCH4 : la première composante des quatre voisins (ordre : bas gauche, bas droite, haut droite, haut gauche).
    pub fn fetch4(&self, s: &Sampler, c: [f32; 3], raw: [bool; 3], off: [f32; 3]) -> [f32; 4] {
        let l = &self.tex.levels[0];
        let u = if raw[0] { c[0] } else { c[0] * l.w as f32 } + off[0] - 0.5;
        let v = if raw[1] { c[1] } else { c[1] * l.h as f32 } + off[1] - 0.5;
        let (x, y) = (u.floor() as i32, v.floor() as i32);
        let z = if matches!(self.tex.dim, 5) { (c[2] + 0.5) as i32 } else { 0 };
        [(0, 1), (1, 1), (1, 0), (0, 0)].map(|(i, j)| self.select(self.tex.fetch(l, s, x + i, y + j, z))[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats() {
        assert_eq!(unpack(8, UNORM, &0xF800u16.to_le_bytes()), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(unpack(26, UNORM, &[255, 0, 51, 255]), [1.0, 0.0, 0.2, 1.0]);
        assert_eq!(unpack(25, UNORM, &(0x3FFu32 | 3 << 30).to_le_bytes()), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(unpack(27, UNORM, &(3u32 | 0x3FF << 22).to_le_bytes()), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(unpack(7, SNORM, &[0x81, 0x7F]), [-1.0, 1.0, 0.0, 1.0]);
        assert_eq!((half(0x3C00), half(0xC000), half(0x7BFF), half(1)), (1.0, -2.0, 65504.0, 5.960_464_5e-8));
        assert_eq!((to_small(1.0, 5, 10, true), to_small(-2.0, 5, 10, true), to_small(65504.0, 5, 10, true), to_small(1e9, 5, 10, true)), (0x3C00, 0xC000, 0x7BFF, 0x7C00));
        // Aller et retour de toutes les valeurs de 16 bits.
        for v in 0..=65535u16 {
            let f = half(v);
            if !f.is_nan() {
                assert_eq!(to_small(f, 5, 10, true), v as u32);
            }
        }
        for f in [1, 2, 5, 7, 8, 10, 11, 12, 25, 26, 27] {
            let n = (bpp(f).0 / 8) as usize;
            for v in (0..=u32::MAX).step_by(0x0012_3457) {
                let b = v.to_le_bytes();
                let mut o = [0u8; 4];
                pack(f, UNORM, unpack(f, UNORM, &b[..n]), &mut o[..n]);
                assert_eq!(o[..n], b[..n], "format {f}");
            }
        }
        assert!((linear_to_srgb(srgb_to_linear(0.5)) - 0.5).abs() < 1e-6);
    }
    /// Blocs compressés construits à la main.
    #[test]
    fn blocs() {
        let mut o = Texels::Rgba(vec![0; 16]);
        // Rouge et bleu, index 0, 1, 2, 3 sur la première ligne.
        decode(49, UNORM, 4, 4, &[0x00, 0xF8, 0x1F, 0x00, 0xE4, 0, 0, 0], &mut o);
        let Texels::Rgba(v) = &o else { unreachable!() };
        assert_eq!(v[..5], [0xFF00_00FF, 0xFFFF_0000, 0xFF55_00AA, 0xFFAA_0055, 0xFF00_00FF]);
        // c0 < c1 : trois couleurs et transparent.
        decode(49, UNORM, 4, 4, &[0x1F, 0x00, 0x00, 0xF8, 0xE4, 0, 0, 0], &mut o);
        let Texels::Rgba(v) = &o else { unreachable!() };
        assert_eq!(v[..4], [0xFFFF_0000, 0xFF00_00FF, 0xFF7F_007F, 0]);
        let mut f = Texels::Float(vec![[0.0; 4]; 16]);
        decode(52, UNORM, 4, 4, &[255, 0, 0b01_000_000 | 0b010 << 3 | 1, 0, 0, 0, 0, 0], &mut f);
        let Texels::Float(v) = &f else { unreachable!() };
        assert_eq!((v[0][0], v[1][0], v[3][0]), (0.0, 6.0 / 7.0, 1.0));
        decode(53, SNORM, 4, 4, &[0x7F, 0x81, 0, 0, 0, 0, 0, 0, 0x81, 0x7F, 0, 0, 0, 0, 0, 0], &mut f);
        let Texels::Float(v) = &f else { unreachable!() };
        assert_eq!(v[5], [1.0, -1.0, 0.0, 1.0]);
    }
    #[test]
    fn echantillons() {
        let t = Arc::new(Texture { dim: 1, levels: vec![Level { w: 2, h: 2, d: 1, px: Texels::Rgba(vec![0xFF00_00FF, 0xFF00_FF00, 0xFFFF_0000, 0xFFFF_FFFF]) }], srgb: false, int: false });
        let b = Bound { tex: t, sel: [0, 1, 2, 3], first_level: 0, last_level: 0, slice: (0, 0) };
        let mut s = Sampler { clamp: [2, 2, 2], lod: [0.0, 15.0, 0.0], ..Default::default() };
        let no = [false; 3];
        assert_eq!(b.sample(&s, [0.25, 0.25, 0.0], no, [0.0; 3], 0.0, None), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(b.sample(&s, [0.75, 0.25, 0.0], no, [0.0; 3], 0.0, None), [0.0, 1.0, 0.0, 1.0]);
        s.mag = true;
        assert_eq!(b.sample(&s, [0.5, 0.5, 0.0], no, [0.0; 3], 0.0, None), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(b.sample(&s, [0.0, 0.0, 0.0], no, [0.0; 3], 0.0, None), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!([wrap(-1, 4, 0), wrap(5, 4, 0), wrap(-1, 4, 1), wrap(4, 4, 1), wrap(9, 4, 2), wrap(-3, 4, 3), wrap(4, 4, 6)], [Some(3), Some(1), Some(0), Some(3), Some(3), Some(2), None]);
    }
}
