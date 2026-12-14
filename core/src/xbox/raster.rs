//! Dessin des triangles du NV2A par le processeur : test de profondeur et de gabarit, textures, combineurs
//! (code traduit), mélange. Les grandes surfaces sont partagées entre fils par bandes horizontales.
use std::sync::Arc;

use super::ps::PsState;
use super::vp::V4;

/// Variables interpolées : diffuse, spéculaire, textures 0-3 (4 voies chacune), brouillard.
pub const N_VAR: usize = 25;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
    pub var: [f32; N_VAR],
}

/// Texture décodée : texels 0xAABBGGRR (octets r, g, b, a).
pub struct Tex {
    pub w: u32,
    pub h: u32,
    /// Faces (1, ou 6 pour un cube), à la suite.
    pub px: Vec<u32>,
    pub faces: u32,
    /// Coordonnées en texels (textures linéaires) ou normalisées.
    pub linear_coord: bool,
}

#[derive(Clone)]
pub struct Sampler {
    pub tex: Arc<Tex>,
    /// 1 répété, 2 miroir, 3 borné, 4 bord, 5 borné.
    pub wrap: [u32; 2],
    pub smooth: bool,
    pub border: V4,
    pub alpha_kill: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Surface {
    pub color: usize,
    pub zeta: usize,
    pub color_pitch: usize,
    pub zeta_pitch: usize,
    /// Format de couleur (1 à 10) et de profondeur (1 : Z16, 2 : Z24S8).
    pub color_fmt: u32,
    pub zeta_fmt: u32,
    pub swizzled: bool,
    pub log_w: u32,
    pub log_h: u32,
    pub w: i32,
    pub h: i32,
}

pub struct Draw {
    pub surf: Surface,
    pub ram: usize,
    pub ram_len: usize,
    pub ps: unsafe extern "C" fn(*mut u8) -> u32,
    /// Réglage des combineurs (programme du processeur graphique).
    pub cfg: super::ps::Config,
    pub base: PsState,
    pub stages: [u32; 4],
    pub input: u32,
    pub samplers: [Option<Sampler>; 4],
    pub bump: [[f32; 6]; 4],
    /// Rectangles de découpe (x0, y0, x1, y1 exclus) ; `clip_exclude` : pixels hors de l'union.
    pub clips: Vec<[i32; 4]>,
    pub clip_exclude: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub alpha_test: bool,
    pub alpha_func: u32,
    pub alpha_ref: f32,
    pub blend: bool,
    pub sfactor: u32,
    pub dfactor: u32,
    pub equation: u32,
    pub blend_color: V4,
    pub color_mask: u32,
    pub stencil: bool,
    pub st_func: u32,
    pub st_ref: u32,
    pub st_mask: u32,
    pub st_wmask: u32,
    pub st_ops: [u32; 3],
    pub flat: bool,
    pub fog: bool,
    pub z_clip: bool,
}

// SAFETY : les bandes écrivent des lignes différentes des surfaces ; tout le reste est en lecture.
unsafe impl Sync for Draw {}

pub fn cmp(f: u32, a: u32, b: u32) -> bool {
    match f & 7 {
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

/// Entrelacement des bits (adresses « swizzle »).
pub fn swizzle(x: u32, y: u32, log_w: u32, log_h: u32) -> u32 {
    let (mut r, mut at) = (0, 0);
    for k in 0..log_w.max(log_h) {
        if k < log_w {
            r |= (x >> k & 1) << at;
            at += 1;
        }
        if k < log_h {
            r |= (y >> k & 1) << at;
            at += 1;
        }
    }
    r
}

impl Surface {
    pub fn bpp(fmt: u32) -> usize {
        match fmt {
            1..=3 | 10 => 2,
            9 => 1,
            _ => 4,
        }
    }
    fn color_at(&self, x: i32, y: i32) -> usize {
        let b = Self::bpp(self.color_fmt);
        if self.swizzled {
            self.color + swizzle(x as u32, y as u32, self.log_w, self.log_h) as usize * b
        } else {
            self.color + y as usize * self.color_pitch + x as usize * b
        }
    }
    fn zeta_at(&self, x: i32, y: i32) -> usize {
        let b = if self.zeta_fmt == 1 { 2 } else { 4 };
        if self.swizzled {
            self.zeta + swizzle(x as u32, y as u32, self.log_w, self.log_h) as usize * b
        } else {
            self.zeta + y as usize * self.zeta_pitch + x as usize * b
        }
    }
}

pub fn pack_color(fmt: u32, c: V4) -> u32 {
    let q = |v: f32, n: u32| -> u32 { (v.clamp(0.0, 1.0) * ((1 << n) - 1) as f32 + 0.5) as u32 };
    match fmt {
        1 => q(c[0], 5) << 10 | q(c[1], 5) << 5 | q(c[2], 5),
        2 => 0x8000 | q(c[0], 5) << 10 | q(c[1], 5) << 5 | q(c[2], 5),
        3 => q(c[0], 5) << 11 | q(c[1], 6) << 5 | q(c[2], 5),
        9 => q(c[2], 8),
        10 => q(c[1], 8) << 8 | q(c[2], 8),
        4 => q(c[0], 8) << 16 | q(c[1], 8) << 8 | q(c[2], 8),
        5 => 0xFF00_0000 | q(c[0], 8) << 16 | q(c[1], 8) << 8 | q(c[2], 8),
        _ => q(c[3], 8) << 24 | q(c[0], 8) << 16 | q(c[1], 8) << 8 | q(c[2], 8),
    }
}
pub fn unpack_color(fmt: u32, v: u32) -> V4 {
    let g = |at: u32, n: u32| (v >> at & ((1 << n) - 1)) as f32 / ((1 << n) - 1) as f32;
    match fmt {
        1 | 2 => [g(10, 5), g(5, 5), g(0, 5), 1.0],
        3 => [g(11, 5), g(5, 6), g(0, 5), 1.0],
        9 => [0.0, 0.0, g(0, 8), 1.0],
        10 => [0.0, g(8, 8), g(0, 8), 1.0],
        4 | 5 => [g(16, 8), g(8, 8), g(0, 8), 1.0],
        _ => [g(16, 8), g(8, 8), g(0, 8), g(24, 8)],
    }
}
/// Bits du format touchés par le masque d'écriture (0x01010101 : A R G B).
pub fn write_mask(fmt: u32, m: u32) -> u32 {
    let (a, r, g, b) = (m >> 24 & 1 != 0, m >> 16 & 1 != 0, m >> 8 & 1 != 0, m & 1 != 0);
    let on = |c: bool, v: u32| if c { v } else { 0 };
    match fmt {
        1 | 2 => on(a, 0x8000) | on(r, 0x7C00) | on(g, 0x3E0) | on(b, 0x1F),
        3 => on(r, 0xF800) | on(g, 0x7E0) | on(b, 0x1F),
        9 => on(b, 0xFF),
        10 => on(g, 0xFF00) | on(b, 0xFF),
        _ => on(a, 0xFF00_0000) | on(r, 0xFF_0000) | on(g, 0xFF00) | on(b, 0xFF),
    }
}

fn factor(f: u32, s: V4, d: V4, k: V4) -> V4 {
    let n = |v: V4| v.map(|x| 1.0 - x);
    match f {
        0 => [0.0; 4],
        1 => [1.0; 4],
        0x300 => s,
        0x301 => n(s),
        0x302 => [s[3]; 4],
        0x303 => [1.0 - s[3]; 4],
        0x304 => [d[3]; 4],
        0x305 => [1.0 - d[3]; 4],
        0x306 => d,
        0x307 => n(d),
        0x308 => {
            let m = s[3].min(1.0 - d[3]);
            [m, m, m, 1.0]
        }
        0x8001 => k,
        0x8002 => n(k),
        0x8003 => [k[3]; 4],
        0x8004 => [1.0 - k[3]; 4],
        _ => [1.0; 4],
    }
}
pub fn blend(sf: u32, df: u32, eq: u32, s: V4, d: V4, k: V4) -> V4 {
    let (a, b) = (factor(sf, s, d, k), factor(df, s, d, k));
    std::array::from_fn(|j| match eq {
        0x8007 => s[j].min(d[j]),
        0x8008 => s[j].max(d[j]),
        0x800A => s[j] * a[j] - d[j] * b[j],
        0x800B | 0xF005 => d[j] * b[j] - s[j] * a[j],
        _ => s[j] * a[j] + d[j] * b[j],
    })
}

impl Tex {
    #[inline]
    fn texel(&self, face: u32, x: i32, y: i32, wrap: [u32; 2], border: &V4) -> V4 {
        let w = |v: i32, n: i32, m: u32| -> Option<i32> {
            match m {
                1 => Some(v.rem_euclid(n)),
                2 => {
                    let p = v.rem_euclid(2 * n);
                    Some(if p < n { p } else { 2 * n - 1 - p })
                }
                4 if v < 0 || v >= n => None,
                _ => Some(v.clamp(0, n - 1)),
            }
        };
        match (w(x, self.w as i32, wrap[0]), w(y, self.h as i32, wrap[1])) {
            (Some(x), Some(y)) => {
                let p = self.px[(face * self.w * self.h) as usize + y as usize * self.w as usize + x as usize];
                std::array::from_fn(|k| (p >> (8 * k) & 0xFF) as f32 * (1.0 / 255.0))
            }
            _ => *border,
        }
    }
    pub fn sample(&self, s: &Sampler, face: u32, u: f32, v: f32) -> V4 {
        let (x, y) = if self.linear_coord { (u, v) } else { (u * self.w as f32, v * self.h as f32) };
        if !x.is_finite() || !y.is_finite() {
            return [0.0; 4];
        }
        if !s.smooth {
            return self.texel(face, x.floor() as i32, y.floor() as i32, s.wrap, &s.border);
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i32, y0 as i32);
        let t = |dx, dy| self.texel(face, x0 + dx, y0 + dy, s.wrap, &s.border);
        let (a, b, c, d) = (t(0, 0), t(1, 0), t(0, 1), t(1, 1));
        std::array::from_fn(|k| {
            let p = a[k] + (b[k] - a[k]) * fx;
            let q = c[k] + (d[k] - c[k]) * fx;
            p + (q - p) * fy
        })
    }
    pub fn sample_cube(&self, s: &Sampler, d: [f32; 3]) -> V4 {
        let a = d.map(f32::abs);
        let (face, sc, tc, ma) = if a[0] >= a[1] && a[0] >= a[2] {
            if d[0] >= 0.0 { (0, -d[2], -d[1], a[0]) } else { (1, d[2], -d[1], a[0]) }
        } else if a[1] >= a[2] {
            if d[1] >= 0.0 { (2, d[0], d[2], a[1]) } else { (3, d[0], -d[2], a[1]) }
        } else if d[2] >= 0.0 {
            (4, d[0], -d[1], a[2])
        } else {
            (5, -d[0], -d[1], a[2])
        };
        if ma == 0.0 {
            return [0.0; 4];
        }
        let mut t = s.clone_flat();
        t.wrap = [3, 3];
        self.sample(&t, face.min(self.faces - 1), (sc / ma + 1.0) * 0.5, (tc / ma + 1.0) * 0.5)
    }
}
impl Sampler {
    fn clone_flat(&self) -> Sampler {
        self.clone()
    }
}

struct Tri {
    v: [Vertex; 3],
    /// Coefficients des fonctions d'arête.
    e: [[f64; 3]; 3],
    inv: f64,
    y0: i32,
    y1: i32,
    x0: i32,
    x1: i32,
    top_left: [bool; 3],
    flat: Option<usize>,
}

fn setup(d: &Draw, v: [Vertex; 3], flat: Option<usize>) -> Option<Tri> {
    let p: [(f64, f64); 3] = std::array::from_fn(|k| (v[k].x as f64, v[k].y as f64));
    if p.iter().any(|q| !q.0.is_finite() || !q.1.is_finite()) {
        return None;
    }
    let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
    if area == 0.0 {
        return None;
    }
    let (mut v, mut p, mut flat) = (v, p, flat);
    if area < 0.0 {
        v.swap(1, 2);
        p.swap(1, 2);
        flat = flat.map(|f| [0, 2, 1][f]);
    }
    let mut e = [[0.0; 3]; 3];
    let mut top_left = [false; 3];
    for k in 0..3 {
        // Arête opposée au sommet k.
        let (a, b) = (p[(k + 1) % 3], p[(k + 2) % 3]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        e[k] = [-dy, dx, dy * a.0 - dx * a.1];
        top_left[k] = (dy == 0.0 && dx > 0.0) || dy < 0.0;
    }
    let lo = |f: fn(&(f64, f64)) -> f64| p.iter().map(f).fold(f64::MAX, f64::min);
    let hi = |f: fn(&(f64, f64)) -> f64| p.iter().map(f).fold(f64::MIN, f64::max);
    let cl = |v: f64, m: i32| v.clamp(-1.0, m as f64 + 1.0) as i32;
    let t = Tri {
        v,
        e,
        inv: 1.0 / area.abs(),
        x0: cl(lo(|q| q.0).floor(), d.surf.w).max(0),
        x1: cl(hi(|q| q.0).ceil(), d.surf.w).min(d.surf.w),
        y0: cl(lo(|q| q.1).floor(), d.surf.h).max(0),
        y1: cl(hi(|q| q.1).ceil(), d.surf.h).min(d.surf.h),
        top_left,
        flat,
    };
    (t.x0 < t.x1 && t.y0 < t.y1).then_some(t)
}

/// Dessine des triangles (sommets par trois).
pub fn draw(d: &Draw, verts: &[[Vertex; 3]], flat: Option<usize>, threads: usize) -> u64 {
    let tris: Vec<Tri> = verts.iter().filter_map(|v| setup(d, *v, flat)).collect();
    if tris.is_empty() {
        return 0;
    }
    let area: f64 = tris.iter().map(|t| 0.5 / t.inv).map(|a| a.min((d.surf.w * d.surf.h) as f64)).sum();
    let (y0, y1) = (tris.iter().map(|t| t.y0).min().unwrap(), tris.iter().map(|t| t.y1).max().unwrap());
    if area < 20_000.0 || threads < 2 || d.surf.swizzled {
        return band(d, &tris, y0, y1);
    }
    let n = threads.min(((area / 8000.0) as usize).max(2)) as i32;
    // Lignes par paquets entrelacés : charge équilibrée.
    let total = std::sync::atomic::AtomicU64::new(0);
    let next = std::sync::atomic::AtomicI32::new(y0);
    // Fils persistants : en créer à chaque dessin coûte plus que le dessin.
    crate::pool::run(n as usize, &|_| loop {
        let a = next.fetch_add(16, std::sync::atomic::Ordering::Relaxed);
        if a >= y1 {
            break;
        }
        let c = band(d, &tris, a, (a + 16).min(y1));
        total.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
    });
    total.into_inner()
}

fn band(d: &Draw, tris: &[Tri], by0: i32, by1: i32) -> u64 {
    let mut st = d.base.clone();
    let ram = d.ram as *mut u8;
    let cb = Surface::bpp(d.surf.color_fmt);
    let zb = if d.surf.zeta_fmt == 1 { 2 } else { 4 };
    let zmax = if zb == 2 { 65535.0 } else { 16_777_215.0f64 };
    let wmask = write_mask(d.surf.color_fmt, d.color_mask);
    let full = wmask == if cb == 4 { !0 } else { (1 << (8 * cb)) - 1 };
    let has_zeta = d.surf.zeta_pitch > 0 && (d.depth_test || d.stencil);
    let mut drawn = 0;
    for t in tris {
        let (y0, y1) = (t.y0.max(by0), t.y1.min(by1));
        let persp = t.v.iter().any(|v| v.w != 1.0);
        let iw: [f64; 3] = std::array::from_fn(|k| 1.0 / t.v[k].w as f64);
        for y in y0..y1 {
            let py = y as f64 + 0.5;
            // Étendue en x de la ligne par les trois arêtes.
            let (mut xa, mut xb) = (t.x0 as f64, t.x1 as f64);
            for e in &t.e {
                let c = e[1] * py + e[2];
                if e[0] > 0.0 {
                    xa = xa.max(-c / e[0] - 1.0);
                } else if e[0] < 0.0 {
                    xb = xb.min(-c / e[0] + 1.0);
                }
            }
            let (xa, xb) = ((xa.floor() as i32).max(t.x0), (xb.ceil() as i32).min(t.x1));
            for x in xa..xb {
                let px = x as f64 + 0.5;
                let w: [f64; 3] = std::array::from_fn(|k| t.e[k][0] * px + t.e[k][1] * py + t.e[k][2]);
                if (0..3).any(|k| w[k] < 0.0 || (w[k] == 0.0 && !t.top_left[k])) {
                    continue;
                }
                if !d.clips.is_empty() {
                    let inside = d.clips.iter().any(|c| x >= c[0] && x < c[2] && y >= c[1] && y < c[3]);
                    if inside == d.clip_exclude {
                        continue;
                    }
                }
                let b: [f64; 3] = std::array::from_fn(|k| w[k] * t.inv);
                let z = b[0] * t.v[0].z as f64 + b[1] * t.v[1].z as f64 + b[2] * t.v[2].z as f64;
                if d.z_clip && !(-0.5..=zmax + 0.5).contains(&z) {
                    continue;
                }
                let zi = (z.clamp(0.0, zmax) + 0.5) as u32;
                let za = d.surf.zeta_at(x, y);
                let mut zold = 0u32;
                let mut zok = true;
                let mut st_val = 0;
                let mut st_new = 0;
                if has_zeta {
                    if za + zb > d.ram_len {
                        continue;
                    }
                    // SAFETY : adresse vérifiée dans la mémoire de la console.
                    zold = unsafe { if zb == 2 { (ram.add(za) as *const u16).read_unaligned() as u32 } else { (ram.add(za) as *const u32).read_unaligned() } };
                    let depth = if zb == 2 { zold } else { zold >> 8 };
                    st_val = if zb == 2 { 0 } else { zold & 0xFF };
                    st_new = st_val;
                    if d.stencil && zb == 4 && !cmp(d.st_func, d.st_ref & d.st_mask, st_val & d.st_mask) {
                        st_new = stencil_op(d.st_ops[0], st_val, d.st_ref);
                        let n = zold & !0xFF | (st_val & !d.st_wmask | st_new & d.st_wmask) & 0xFF;
                        unsafe { (ram.add(za) as *mut u32).write_unaligned(n) };
                        continue;
                    }
                    if d.depth_test {
                        zok = cmp(d.depth_func, zi, depth);
                    }
                    if d.stencil {
                        st_new = stencil_op(d.st_ops[if zok { 2 } else { 1 }], st_val, d.st_ref);
                        st_new = (st_val & !d.st_wmask | st_new & d.st_wmask) & 0xFF;
                    }
                    if !zok {
                        if d.stencil && zb == 4 && st_new != st_val {
                            unsafe { (ram.add(za) as *mut u32).write_unaligned(zold & !0xFF | st_new) };
                        }
                        continue;
                    }
                }
                // Variables.
                let (k0, k1, k2) = if persp {
                    let q = b[0] * iw[0] + b[1] * iw[1] + b[2] * iw[2];
                    let r = 1.0 / q;
                    ((b[0] * iw[0] * r) as f32, (b[1] * iw[1] * r) as f32, (b[2] * iw[2] * r) as f32)
                } else {
                    (b[0] as f32, b[1] as f32, b[2] as f32)
                };
                let var = |i: usize| t.v[0].var[i] * k0 + t.v[1].var[i] * k1 + t.v[2].var[i] * k2;
                let col = |i: usize| match t.flat {
                    Some(f) if d.flat => t.v[f].var[i].clamp(0.0, 1.0),
                    _ => var(i).clamp(0.0, 1.0),
                };
                st.r[4] = [col(0), col(1), col(2), col(3)];
                st.r[5] = [col(4), col(5), col(6), col(7)];
                st.r[3] = [d.base.r[3][0], d.base.r[3][1], d.base.r[3][2], if d.fog { var(24).clamp(0.0, 1.0) } else { 1.0 }];
                let mut kill = false;
                for s in 0..4 {
                    if d.stages[s] == 0 {
                        st.r[8 + s] = [0.0, 0.0, 0.0, 1.0];
                        continue;
                    }
                    let c: V4 = std::array::from_fn(|j| var(8 + 4 * s + j));
                    st.r[8 + s] = stage(d, s, c, &st, &mut kill);
                }
                if kill {
                    continue;
                }
                st.r[12][3] = st.r[8][3];
                // SAFETY : code traduit pour cette configuration, état de la bonne forme.
                unsafe { (d.ps)(&mut st as *mut PsState as *mut u8) };
                let mut c = st.out;
                if d.alpha_test && !cmp(d.alpha_func, (c[3] * 255.0 + 0.5) as u32, (d.alpha_ref * 255.0 + 0.5) as u32) {
                    continue;
                }
                if has_zeta && (d.depth_write && d.depth_test || st_new != st_val) {
                    unsafe {
                        if zb == 2 {
                            if d.depth_write && d.depth_test {
                                (ram.add(za) as *mut u16).write_unaligned(zi as u16);
                            }
                        } else {
                            let dep = if d.depth_write && d.depth_test { zi << 8 } else { zold & !0xFF };
                            (ram.add(za) as *mut u32).write_unaligned(dep | st_new & 0xFF);
                        }
                    }
                }
                if wmask == 0 {
                    continue;
                }
                let ca = d.surf.color_at(x, y);
                if ca + cb > d.ram_len {
                    continue;
                }
                unsafe {
                    let p = ram.add(ca);
                    let old = if full && !d.blend {
                        0
                    } else {
                        match cb {
                            4 => (p as *const u32).read_unaligned(),
                            2 => (p as *const u16).read_unaligned() as u32,
                            _ => *p as u32,
                        }
                    };
                    if d.blend {
                        c = blend(d.sfactor, d.dfactor, d.equation, c, unpack_color(d.surf.color_fmt, old), d.blend_color);
                    }
                    let n = pack_color(d.surf.color_fmt, c);
                    let n = if full { n } else { old & !wmask | n & wmask };
                    match cb {
                        4 => (p as *mut u32).write_unaligned(n),
                        2 => (p as *mut u16).write_unaligned(n as u16),
                        _ => *p = n as u8,
                    }
                }
                drawn += 1;
            }
        }
    }
    drawn
}

fn stencil_op(op: u32, v: u32, r: u32) -> u32 {
    match op {
        0 => 0,
        0x1E01 => r & 0xFF,
        0x1E02 => (v + 1).min(255),
        0x1E03 => v.saturating_sub(1),
        0x150A => !v & 0xFF,
        0x8507 => (v + 1) & 0xFF,
        0x8508 => v.wrapping_sub(1) & 0xFF,
        _ => v,
    }
}

/// Étage de texture `s` (programme de 5 bits).
fn stage(d: &Draw, s: usize, c: V4, st: &PsState, kill: &mut bool) -> V4 {
    let prev = |k: usize| st.r[8 + k];
    let fetch2 = |u: f32, v: f32| match &d.samplers[s] {
        Some(t) => t.tex.sample(t, 0, u, v),
        None => [0.0, 0.0, 0.0, 1.0],
    };
    let r = match d.stages[s] {
        // Projection 2D (et 3D lue comme 2D).
        1 | 2 => {
            let q = if c[3] != 0.0 { c[3] } else { 1.0 };
            fetch2(c[0] / q, c[1] / q)
        }
        3 => match &d.samplers[s] {
            Some(t) => t.tex.sample_cube(t, [c[0], c[1], c[2]]),
            None => [0.0, 0.0, 0.0, 1.0],
        },
        4 => c.map(|x| x.clamp(0.0, 1.0)),
        // Plan de découpe : pixel éliminé si une coordonnée est négative.
        5 => {
            if c.iter().any(|&x| x < 0.0) {
                *kill = true;
            }
            [0.0; 4]
        }
        // Environnement bosselé (et sa luminance).
        6 | 7 => {
            let p = prev(match s {
                1 => 0,
                2 => (d.input >> 16 & 1) as usize,
                _ => (d.input >> 20 & 3) as usize,
            });
            let m = d.bump[s];
            let (du, dv) = (p[2] * 2.0 - 1.0, p[1] * 2.0 - 1.0);
            let q = if c[3] != 0.0 { c[3] } else { 1.0 };
            let mut r = fetch2(c[0] / q + m[0] * du + m[2] * dv, c[1] / q + m[1] * du + m[3] * dv);
            if d.stages[s] == 7 {
                let l = (p[0] * m[4] + m[5]).clamp(0.0, 1.0);
                r = [r[0] * l, r[1] * l, r[2] * l, r[3]];
            }
            r
        }
        // Lecture dépendante (alpha, rouge) ou (vert, bleu).
        0xF => {
            let p = prev(s.saturating_sub(1));
            fetch2(p[3], p[0])
        }
        0x10 => {
            let p = prev(s.saturating_sub(1));
            fetch2(p[1], p[2])
        }
        _ => fetch2(c[0], c[1]),
    };
    if d.samplers[s].as_ref().is_some_and(|t| t.alpha_kill) && r[3] == 0.0 {
        *kill = true;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_order() {
        assert_eq!(swizzle(1, 0, 3, 3), 1);
        assert_eq!(swizzle(0, 1, 3, 3), 2);
        assert_eq!(swizzle(3, 3, 3, 3), 15);
        // Rectangle 8 × 2 : au-delà du bit 0, seuls les bits de x restent.
        assert_eq!(swizzle(7, 1, 3, 1), 15);
        assert_eq!(swizzle(4, 0, 3, 1), 8);
    }
    #[test]
    fn colors() {
        for f in [3, 8] {
            let c = [1.0, 0.0, 1.0, 1.0];
            let u = unpack_color(f, pack_color(f, c));
            assert_eq!(&u[..3], &c[..3]);
        }
    }
}
