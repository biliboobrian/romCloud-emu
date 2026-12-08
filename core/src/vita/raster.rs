//! Dessin : triangles en groupes de 2 × 2 pixels, programme de pixels traduit, profondeur, gabarit, mélange.
//! Les dessins d'une scène sont gardés puis exécutés par bandes, sur plusieurs fils, dans l'ordre.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::gxp::{Gxp, Input};
use super::tex::Sampler;
use super::usse::{self, Ctx, Env, RunFn, Ty, W};
use crate::arm7::Mem;

/// Valeurs d'un sommet : 0 libre, 1-2 couleurs, 3 brouillard, 4-13 textures, 14 point.
pub const VARS: usize = 15;

#[derive(Clone, Copy)]
pub struct Vert {
    /// x, y (pixels), z, 1/w.
    pub pos: [f32; 4],
    pub v: [[f32; 4]; VARS],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stencil {
    pub func: u32,
    pub fail: u32,
    pub zfail: u32,
    pub pass: u32,
    pub cmask: u8,
    pub wmask: u8,
    pub reference: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blend {
    pub on: bool,
    pub mask: u32,
    pub color: u32,
    pub alpha: u32,
    pub src: u32,
    pub dst: u32,
    pub asrc: u32,
    pub adst: u32,
}

pub struct Fragment {
    pub gxp: Arc<Gxp>,
    pub run: Option<RunFn>,
    pub blend: Blend,
    /// Type déclaré de la sortie (SceGxmParameterType) et composantes.
    pub ty: u32,
}

pub struct Draw {
    pub frag: Option<Arc<Fragment>>,
    pub sa: Vec<u32>,
    pub samplers: Vec<Option<Sampler>>,
    pub tris: Vec<[Vert; 3]>,
    pub depth_func: u32,
    pub depth_write: bool,
    pub bias: f32,
    pub stencil: Stencil,
    pub clip: [i32; 4],
    pub verify: bool,
}

#[derive(Clone, Copy)]
pub struct Target {
    pub mem: Mem,
    pub color: u32,
    pub format: u32,
    /// 0 linéaire, 1 pavé, 2 entrelacé.
    pub layout: u32,
    pub stride: u32,
    pub w: i32,
    pub h: i32,
}
// SAFETY : chaque fil n'écrit que les pixels de sa bande.
unsafe impl Send for Target {}
unsafe impl Sync for Target {}

pub struct DepthBuf {
    pub w: i32,
    pub h: i32,
    pub z: Vec<f32>,
    pub s: Vec<u8>,
}

fn bytes(base: u32) -> u32 {
    match base {
        0x0000_0000 | 0x1080_0000 | 0x3080_0000 | 0x5080_0000 | 0x6080_0000 | 0x0080_0000 | 0x2100_0000 | 0x3100_0000 | 0x4100_0000 | 0xD080_0000 | 0xE080_0000 => 4,
        0x1000_0000 => 3,
        0x8080_0000 | 0x9080_0000 => 1,
        0x0100_0000 | 0x1100_0000 => 8,
        _ => 2,
    }
}

impl Target {
    fn addr(&self, x: i32, y: i32, n: u32) -> u32 {
        let (x, y) = (x as u32, y as u32);
        let i = match self.layout {
            0 => y * self.stride + x,
            1 => {
                let per = self.stride.div_ceil(32);
                (y / 32 * per + x / 32) * 1024 + (y % 32) * 32 + x % 32
            }
            _ => {
                let mut r = 0;
                for k in 0..12 {
                    r |= (y >> k & 1) << (2 * k) | (x >> k & 1) << (2 * k + 1);
                }
                r
            }
        };
        self.color.wrapping_add(i * n)
    }
    fn sw(&self, c: [f32; 4], back: bool) -> [f32; 4] {
        // Ordre des composantes, du bit de poids faible.
        match self.format >> 20 & 3 {
            0 => c,
            1 => [c[2], c[1], c[0], c[3]],
            2 => [c[3], c[2], c[1], c[0]],
            _ if back => [c[1], c[2], c[3], c[0]],
            _ => [c[3], c[0], c[1], c[2]],
        }
    }
    pub fn read(&self, x: i32, y: i32) -> [f32; 4] {
        let base = self.format & 0xFF80_0000 & !0x0070_0000;
        let n = bytes(base);
        let a = self.addr(x, y, n);
        let v = match n {
            1 => self.mem.r8(a) as u64,
            2 => self.mem.r16(a) as u64,
            3 => self.mem.r16(a) as u64 | (self.mem.r8(a + 2) as u64) << 16,
            4 => self.mem.r32(a) as u64,
            _ => self.mem.r64(a),
        };
        let (t, s) = (|b: u32| super::tex::texel(b << 24, 0, v), |c| self.sw(c, true));
        match base {
            0x0000_0000 => s(t(0x0C)),
            0x1000_0000 => t(0x98),
            0x3000_0000 => {
                let c = t(0x05);
                if self.format >> 20 & 1 != 0 { [c[2], c[1], c[0], 1.0] } else { c }
            }
            0x4000_0000 => s(t(0x04)),
            0x5000_0000 => s(t(0x02)),
            0x6080_0000 => s(t(0x0E)),
            0xF000_0000 => t(0x0B),
            0x0080_0000 => t(0x11),
            0x1080_0000 => t(0x12),
            0x2080_0000 => t(0x0A),
            0x3080_0000 => t(0x10),
            0x4080_0000 => t(0x09),
            0x5080_0000 => t(0x0F),
            0x8080_0000 => match self.format >> 20 & 3 {
                0 => t(0x00),
                _ => {
                    let c = t(0x00);
                    [0.0, 0.0, 0.0, c[0]]
                }
            },
            0xB080_0000 => t(0x07),
            0x0100_0000 => s(t(0x1B)),
            0x1100_0000 => t(0x1E),
            0x2100_0000 => t(0x1A),
            _ => s(t(0x0C)),
        }
    }
    pub fn write(&self, x: i32, y: i32, c: [f32; 4]) {
        let base = self.format & 0xFF80_0000 & !0x0070_0000;
        let n = bytes(base);
        let a = self.addr(x, y, n);
        let u = |v: f32, n: u32| (v.clamp(0.0, 1.0) * ((1u32 << n) - 1) as f32 + 0.5) as u64;
        let sn = |v: f32, n: u32| ((v.clamp(-1.0, 1.0) * ((1i32 << (n - 1)) - 1) as f32).round_ties_even() as i32 as u32 & ((1u64 << n) - 1) as u32) as u64;
        let h = |v: f32| to_half(v) as u64;
        let s = self.sw(c, false);
        let v: u64 = match base {
            0x0000_0000 => u(s[0], 8) | u(s[1], 8) << 8 | u(s[2], 8) << 16 | u(s[3], 8) << 24,
            0x1000_0000 => u(c[0], 8) | u(c[1], 8) << 8 | u(c[2], 8) << 16,
            0x3000_0000 => {
                let c = if self.format >> 20 & 1 != 0 { [c[2], c[1], c[0]] } else { [c[0], c[1], c[2]] };
                u(c[0], 5) | u(c[1], 6) << 5 | u(c[2], 5) << 11
            }
            0x4000_0000 => u(s[0], 5) | u(s[1], 5) << 5 | u(s[2], 5) << 10 | u(s[3], 1) << 15,
            0x5000_0000 => u(s[0], 4) | u(s[1], 4) << 4 | u(s[2], 4) << 8 | u(s[3], 4) << 12,
            0x6080_0000 => u(s[0], 10) | u(s[1], 10) << 10 | u(s[2], 10) << 20 | u(s[3], 2) << 30,
            0xF000_0000 => h(c[0]),
            0x0080_0000 => h(c[0]) | h(c[1]) << 16,
            0x1080_0000 => c[0].to_bits() as u64,
            0x2080_0000 => sn(c[0], 16),
            0x3080_0000 => sn(c[0], 16) | sn(c[1], 16) << 16,
            0x4080_0000 => u(c[0], 16),
            0x5080_0000 => u(c[0], 16) | u(c[1], 16) << 16,
            0x8080_0000 => u(if self.format >> 20 & 3 != 0 { c[3] } else { c[0] }, 8),
            0xB080_0000 => u(c[0], 8) | u(c[1], 8) << 8,
            0x0100_0000 => h(s[0]) | h(s[1]) << 16 | h(s[2]) << 32 | h(s[3]) << 48,
            0x1100_0000 => c[0].to_bits() as u64 | (c[1].to_bits() as u64) << 32,
            0x2100_0000 => small(c[0], 6) | small(c[1], 6) << 11 | small(c[2], 5) << 22,
            _ => u(s[0], 8) | u(s[1], 8) << 8 | u(s[2], 8) << 16 | u(s[3], 8) << 24,
        };
        match n {
            1 => self.mem.w8(a, v as u8),
            2 => self.mem.w16(a, v as u16),
            3 => {
                self.mem.w16(a, v as u16);
                self.mem.w8(a + 2, (v >> 16) as u8);
            }
            4 => self.mem.w32(a, v as u32),
            _ => self.mem.w64(a, v),
        }
    }
}

pub fn to_half(f: f32) -> u32 {
    crate::arm7::vfp::to_half(f.to_bits() as u64, 0) as u32
}
fn small(v: f32, m: u32) -> u64 {
    let h = to_half(v.max(0.0));
    (h >> (10 - m)) as u64
}

fn cmp(func: u32, a: f32, b: f32) -> bool {
    match func & 7 {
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
fn cmpu(func: u32, a: u8, b: u8) -> bool {
    match func & 7 {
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
fn sop(op: u32, v: u8, r: u8) -> u8 {
    match op {
        0 => v,
        1 => 0,
        2 => r,
        3 => v.saturating_add(1),
        4 => v.saturating_sub(1),
        5 => !v,
        6 => v.wrapping_add(1),
        _ => v.wrapping_sub(1),
    }
}

fn factor(k: u32, s: [f32; 4], d: [f32; 4], i: usize) -> f32 {
    match k {
        0 => 0.0,
        1 => 1.0,
        2 => s[i],
        3 => 1.0 - s[i],
        4 => s[3],
        5 => 1.0 - s[3],
        6 => d[i],
        7 => 1.0 - d[i],
        8 => d[3],
        9 => 1.0 - d[3],
        10 => {
            if i == 3 { 1.0 } else { s[3].min(1.0 - d[3]) }
        }
        _ => {
            if i == 3 { 1.0 } else { d[3].min(1.0 - s[3]) }
        }
    }
}
fn mix(op: u32, s: f32, fs: f32, d: f32, fd: f32) -> f32 {
    match op {
        0 => s,
        1 => s * fs + d * fd,
        2 => s * fs - d * fd,
        3 => d * fd - s * fs,
        4 => s.min(d),
        _ => s.max(d),
    }
}

/// Couleur de sortie d'une voie, depuis les registres.
fn output(r: &[W], ty: u32, l: usize) -> [f32; 4] {
    match ty {
        // Simple précision.
        0 => std::array::from_fn(|i| f32::from_bits(r[i][l])),
        1 => std::array::from_fn(|i| usse::half(r[i / 2][l] >> (16 * (i & 1)) & 0xFFFF)),
        2 => std::array::from_fn(|i| ((r[i / 3][l] << (22 - 10 * (i % 3))) as i32 >> 22) as f32 / 256.0),
        5 => std::array::from_fn(|i| (r[i / 2][l] >> (16 * (i & 1)) & 0xFFFF) as f32 / 65535.0),
        6 => std::array::from_fn(|i| ((r[i / 2][l] >> (16 * (i & 1))) as i16 as f32 / 32767.0).max(-1.0)),
        8 => std::array::from_fn(|i| ((r[0][l] >> (8 * i)) as i8 as f32 / 127.0).max(-1.0)),
        _ => std::array::from_fn(|i| (r[0][l] >> (8 * i) & 255) as f32 / 255.0),
    }
}

pub struct Report {
    pub pixels: u64,
    pub checked: u64,
    pub mismatches: u64,
    pub notes: Vec<String>,
}

const BAND: i32 = 32;

/// Exécute les dessins d'une scène.
pub fn flush(t: &Target, depth: &mut DepthBuf, draws: &[Draw], threads: usize) -> Report {
    let bands = (t.h + BAND - 1) / BAND;
    let next = AtomicUsize::new(0);
    struct Ptr(*mut f32, *mut u8);
    unsafe impl Sync for Ptr {}
    let ptr = Ptr(depth.z.as_mut_ptr(), depth.s.as_mut_ptr());
    let (dw, dh) = (depth.w, depth.h);
    let area: f32 = draws.iter().flat_map(|d| d.tris.iter()).take(4096).map(|t| ((t[1].pos[0] - t[0].pos[0]) * (t[2].pos[1] - t[0].pos[1]) - (t[2].pos[0] - t[0].pos[0]) * (t[1].pos[1] - t[0].pos[1])).abs().min(1e6)).sum();
    let threads = if area < 40_000.0 { 1 } else { threads.clamp(1, bands.max(1) as usize) };
    let p = &ptr;
    let work = || {
        let p = p;
        let mut rep = Report { pixels: 0, checked: 0, mismatches: 0, notes: Vec::new() };
        let mut ctx = Ctx::new();
        ctx.helpers[0] = usse::helper as *const () as usize;
        let mut other = Ctx::new();
        other.helpers[0] = ctx.helpers[0];
        loop {
            let b = next.fetch_add(1, Ordering::Relaxed) as i32;
            if b >= bands {
                break;
            }
            for d in draws {
                let (y0, y1) = ((b * BAND).max(d.clip[1]), ((b + 1) * BAND).min(d.clip[3]).min(t.h).min(dh));
                if y0 < y1 {
                    // SAFETY : lignes propres à cette bande.
                    unsafe { draw_band(t, p.0, p.1, dw, d, y0, y1, &mut ctx, &mut other, &mut rep) };
                }
            }
        }
        rep
    };
    let reps: Vec<Report> = if threads == 1 {
        vec![work()]
    } else {
        // Fils persistants (en créer à chaque scène coûte plus que bien des scènes), sur les cœurs rapides
        // d'un téléphone.
        let reps = std::sync::Mutex::new(Vec::new());
        crate::pool::run(threads, &|_| {
            let r = work();
            reps.lock().unwrap().push(r);
        });
        reps.into_inner().unwrap()
    };
    let mut out = Report { pixels: 0, checked: 0, mismatches: 0, notes: Vec::new() };
    for r in reps {
        out.pixels += r.pixels;
        out.checked += r.checked;
        out.mismatches += r.mismatches;
        out.notes.extend(r.notes);
    }
    out
}

/// Lecture de texture pour quatre pixels.
fn sample(d: &Draw, g: &Gxp, c: &mut Ctx, sa: u32, arg: u32) {
    let unit = g.samplers.iter().find(|s| s.0 == sa).map_or(usize::MAX, |s| s.1 as usize);
    let (mode, dim) = (arg & 15, arg >> 4 & 15);
    let co: [[f32; 4]; 3] = std::array::from_fn(|i| c.tmp[i].map(f32::from_bits));
    let ex: [[f32; 4]; 4] = std::array::from_fn(|i| c.tmp[3 + i].map(f32::from_bits));
    let r = fetch4(d.samplers.get(unit).and_then(|s| s.as_ref()), co, mode, ex, dim);
    for l in 0..4 {
        for k in 0..4 {
            c.tmp[16 + k][l] = r[l][k].to_bits();
        }
    }
}

fn fetch4(s: Option<&Sampler>, co: [[f32; 4]; 3], mode: u32, ex: [[f32; 4]; 4], _dim: u32) -> [[f32; 4]; 4] {
    let Some(s) = s else { return [[0.0, 0.0, 0.0, 1.0]; 4] };
    let lod = if s.img.faces[0].len() == 1 && mode != 1 && mode != 3 {
        // Un seul niveau : seul compte le choix entre agrandir et réduire.
        None
    } else {
        Some(())
    };
    let _ = lod;
    let auto = || -> f32 {
        let p = |l: usize| s.face([co[0][l], co[1][l], co[2][l]]);
        let (a, b, c) = (p(0), p(1), p(2));
        s.lod([b.1 - a.1, b.2 - a.2], [c.1 - a.1, c.2 - a.2])
    };
    let base = match mode {
        2 => 0.0,
        _ => auto(),
    };
    std::array::from_fn(|l| {
        let lod = match mode {
            0 => base,
            1 => base + ex[0][l],
            2 => ex[0][l],
            _ => s.lod([ex[0][l], ex[1][l]], [ex[2][l], ex[3][l]]),
        };
        s.sample([co[0][l], co[1][l], co[2][l]], lod)
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_band(t: &Target, zp: *mut f32, sp: *mut u8, dw: i32, d: &Draw, y0: i32, y1: i32, ctx: &mut Ctx, other: &mut Ctx, rep: &mut Report) {
    if let Some(f) = &d.frag {
        for (i, v) in d.sa.iter().enumerate() {
            ctx.sa[i] = [*v; 4];
        }
        let g = f.gxp.clone();
        let smp = |c: &mut Ctx, sa: u32, arg: u32, _: u32| sample(d, &g, c, sa, arg);
        let m = t.mem;
        let rd = move |a: u32, n: u32| match n {
            1 => m.r8(a) as u32,
            2 => m.r16(a) as u32,
            _ => m.r32(a),
        };
        let env = Env { sample: &smp, read: &rd, write: &|_, _, _| {} };
        ctx.user = &env as *const Env as usize;
        other.user = ctx.user;
        if d.verify {
            other.sa = ctx.sa;
        }
        for tri in &d.tris {
            unsafe { triangle(t, zp, sp, dw, d, Some(f), tri, y0, y1, ctx, other, rep) };
        }
    } else {
        for tri in &d.tris {
            unsafe { triangle(t, zp, sp, dw, d, None, tri, y0, y1, ctx, other, rep) };
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn triangle(t: &Target, zp: *mut f32, sp: *mut u8, dw: i32, d: &Draw, f: Option<&Arc<Fragment>>, tri: &[Vert; 3], y0: i32, y1: i32, ctx: &mut Ctx, other: &mut Ctx, rep: &mut Report) {
    // Coordonnées en 1/256 de pixel.
    let fix = |v: f32| (v as f64 * 256.0).round_ties_even() as i64;
    let mut p: [[i64; 2]; 3] = std::array::from_fn(|i| [fix(tri[i].pos[0]), fix(tri[i].pos[1])]);
    let mut v = [0usize, 1, 2];
    let mut area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    if area == 0 {
        return;
    }
    if area < 0 {
        p.swap(1, 2);
        v.swap(1, 2);
        area = -area;
    }
    let minx = p.iter().map(|q| q[0]).min().unwrap();
    let maxx = p.iter().map(|q| q[0]).max().unwrap();
    let miny = p.iter().map(|q| q[1]).min().unwrap();
    let maxy = p.iter().map(|q| q[1]).max().unwrap();
    let x0 = ((minx >> 8) as i32).max(d.clip[0]).max(0) & !1;
    let x1 = (((maxx + 255) >> 8).min(i32::MAX as i64) as i32).min(d.clip[2]).min(t.w).min(dw);
    let ya = ((miny >> 8).max(0) as i32).max(y0) & !1;
    let yb = (((maxy + 255) >> 8).min(i32::MAX as i64) as i32).min(y1);
    if x0 >= x1 || ya >= yb {
        return;
    }
    // Arêtes : e(x, y) = a x + b y + c ; règle du haut et de la gauche.
    let edge = |i: usize, j: usize| {
        let (a, b) = (p[i][1] - p[j][1], p[j][0] - p[i][0]);
        let c = -(a * p[i][0] + b * p[i][1]);
        let top_left = a > 0 || (a == 0 && b > 0);
        (a, b, c, if top_left { 0 } else { -1 })
    };
    let e = [edge(1, 2), edge(2, 0), edge(0, 1)];
    let inv = 1.0 / area as f64;
    let verts = [&tri[v[0]], &tri[v[1]], &tri[v[2]]];
    let iw = [verts[0].pos[3], verts[1].pos[3], verts[2].pos[3]];
    let g = f.map(|f| &f.gxp);
    let early = g.is_none_or(|g| g.flags & (super::gxp::DISCARD | super::gxp::DEPTH) == 0);
    const OX: [i32; 4] = [0, 1, 0, 1];
    const OY: [i32; 4] = [0, 0, 1, 1];
    let stencil_on = d.stencil != Stencil { func: 7, fail: 0, zfail: 0, pass: 0, cmask: d.stencil.cmask, wmask: d.stencil.wmask, reference: d.stencil.reference };
    let mut y = ya;
    while y < yb {
        let mut x = x0;
        while x < x1 {
            let mut cover = [false; 4];
            let mut b = [[0f32; 4]; 3];
            let mut any = false;
            for l in 0..4 {
                let (px, py) = ((x + OX[l]) as i64 * 256 + 128, (y + OY[l]) as i64 * 256 + 128);
                let mut inside = true;
                for k in 0..3 {
                    let w = e[k].0 * px + e[k].1 * py + e[k].2;
                    inside &= w + e[k].3 >= 0;
                    b[k][l] = (w as f64 * inv) as f32;
                }
                let (qx, qy) = (x + OX[l], y + OY[l]);
                cover[l] = inside && qx >= d.clip[0] && qx < x1 && qy >= y0 && qy < yb;
                any |= cover[l];
            }
            if !any {
                x += 2;
                continue;
            }
            let mut z: [f32; 4] = std::array::from_fn(|l| (verts[0].pos[2] + b[1][l] * (verts[1].pos[2] - verts[0].pos[2]) + b[2][l] * (verts[2].pos[2] - verts[0].pos[2]) + d.bias).clamp(0.0, 1.0));
            let idx = |l: usize| ((y + OY[l]) * dw + x + OX[l]) as usize;
            let test = |l: usize, z: f32, sp: *mut u8, zp: *mut f32| -> bool {
                let i = idx(l);
                let mut ok = true;
                if stencil_on {
                    let s = unsafe { *sp.add(i) };
                    let st = &d.stencil;
                    ok = cmpu(st.func, st.reference & st.cmask, s & st.cmask);
                    let zok = ok && cmp(d.depth_func, z, unsafe { *zp.add(i) });
                    let op = if !ok {
                        st.fail
                    } else if !zok {
                        st.zfail
                    } else {
                        st.pass
                    };
                    let n = sop(op, s, st.reference);
                    unsafe { *sp.add(i) = s & !st.wmask | n & st.wmask };
                    ok = zok;
                } else {
                    ok &= cmp(d.depth_func, z, unsafe { *zp.add(i) });
                }
                if ok && d.depth_write {
                    unsafe { *zp.add(i) = z };
                }
                ok
            };
            if early {
                any = false;
                for l in 0..4 {
                    if cover[l] {
                        cover[l] = test(l, z[l], sp, zp);
                        any |= cover[l];
                    }
                }
                if !any {
                    x += 2;
                    continue;
                }
            }
            let (Some(f), Some(g)) = (f, g) else {
                x += 2;
                continue;
            };
            // Interpolation avec perspective.
            let bw: [[f32; 4]; 3] = std::array::from_fn(|k| std::array::from_fn(|l| b[k][l] * iw[k]));
            let w: [f32; 4] = std::array::from_fn(|l| 1.0 / (bw[0][l] + bw[1][l] + bw[2][l]));
            let var = |s: usize, c: usize| -> [f32; 4] { std::array::from_fn(|l| (bw[0][l] * verts[0].v[s][c] + bw[1][l] * verts[1].v[s][c] + bw[2][l] * verts[2].v[s][c]) * w[l]) };
            usse::reset(ctx);
            ctx.depth = z.map(f32::to_bits);
            for i in &g.inputs {
                match *i {
                    Input::Var { src, comps, ty, pa } => {
                        let mut vals = [[0f32; 4]; 4];
                        for (c, val) in vals.iter_mut().enumerate().take(comps as usize) {
                            *val = if src == 0 {
                                std::array::from_fn(|l| match c {
                                    0 => (x + OX[l]) as f32 + 0.5,
                                    1 => (y + OY[l]) as f32 + 0.5,
                                    2 => z[l],
                                    _ => w[l],
                                })
                            } else {
                                var(src as usize, c)
                            };
                        }
                        put_inputs(ctx, &vals, comps as usize, ty, pa);
                    }
                    Input::Tex { coord, proj, unit, fmt, pa } => {
                        let mut co = [var(coord as usize, 0), var(coord as usize, 1), [0.0; 4]];
                        let s = d.samplers.get(unit as usize).and_then(|s| s.as_ref());
                        if s.is_some_and(|s| s.img.faces.len() == 6) {
                            co[2] = var(coord as usize, 2);
                        } else if proj != 0 {
                            let q = var(coord as usize, proj as usize);
                            for l in 0..4 {
                                co[0][l] /= q[l];
                                co[1][l] /= q[l];
                            }
                        }
                        let r = fetch4(s, co, 0, [[0.0; 4]; 4], 2);
                        let vals: [[f32; 4]; 4] = std::array::from_fn(|k| std::array::from_fn(|l| r[l][k]));
                        put_inputs(ctx, &vals, 4, if fmt == 3 { Ty::F32 } else if fmt == 2 { Ty::F16 } else { Ty::U8 }, pa);
                    }
                }
            }
            if g.flags & super::gxp::NATIVE != 0 {
                // Mélange programmé : la couleur du tampon arrive dans les registres de sortie.
                for l in 0..4 {
                    if cover[l] {
                        let c = t.read(x + OX[l], y + OY[l]);
                        if f.ty == 1 {
                            for i in 0..2 {
                                ctx.out[i][l] = to_half(c[2 * i]) | to_half(c[2 * i + 1]) << 16;
                            }
                        } else {
                            ctx.out[0][l] = super::tex::pack8(c);
                        }
                    }
                }
            }
            if let Some(run) = f.run {
                if d.verify {
                    let (u, h) = (other.user, other.helpers);
                    unsafe { std::ptr::copy_nonoverlapping(ctx as *const Ctx, other as *mut Ctx, 1) };
                    other.user = u;
                    other.helpers = h;
                    usse::interpret(&g.primary, other);
                    unsafe { run(ctx) };
                    rep.checked += 1;
                    if let Some(m) = differ(ctx, other) {
                        rep.mismatches += 1;
                        if rep.notes.len() < 4 {
                            rep.notes.push(format!("programme {:08x} en ({x}, {y}) : {m}", g.addr));
                        }
                    }
                } else {
                    unsafe { run(ctx) };
                }
            }
            if g.primary.kills {
                for l in 0..4 {
                    cover[l] &= ctx.kill[l] == 0;
                }
            }
            if g.flags & super::gxp::DEPTH != 0 {
                z = ctx.depth.map(|v| f32::from_bits(v).clamp(0.0, 1.0));
            }
            if !early {
                for l in 0..4 {
                    if cover[l] {
                        cover[l] = test(l, z[l], sp, zp);
                    }
                }
            }
            let regs: &[W] = if g.flags & super::gxp::NATIVE != 0 { &ctx.out } else { &ctx.pa };
            let bl = &f.blend;
            for l in 0..4 {
                if !cover[l] {
                    continue;
                }
                rep.pixels += 1;
                if t.color == 0 || bl.mask == 0 {
                    continue;
                }
                let s = output(regs, f.ty, l);
                let (qx, qy) = (x + OX[l], y + OY[l]);
                let c = if bl.on || bl.mask != 15 {
                    let dst = t.read(qx, qy);
                    let s = s.map(|v| if bl.on { v.clamp(0.0, 1.0) } else { v });
                    let mut c = s;
                    if bl.on {
                        for (i, o) in c.iter_mut().enumerate() {
                            let (op, a, b) = if i < 3 { (bl.color, bl.src, bl.dst) } else { (bl.alpha, bl.asrc, bl.adst) };
                            *o = mix(op, s[i], factor(a, s, dst, i), dst[i], factor(b, s, dst, i));
                        }
                    }
                    // Masque : 1 alpha, 2 rouge, 4 vert, 8 bleu.
                    for (i, k) in [2, 4, 8, 1].into_iter().enumerate() {
                        if bl.mask & k == 0 {
                            c[i] = dst[i];
                        }
                    }
                    c
                } else {
                    s
                };
                t.write(qx, qy, c);
            }
            x += 2;
        }
        y += 2;
    }
}

fn put_inputs(ctx: &mut Ctx, v: &[[f32; 4]; 4], n: usize, ty: Ty, pa: u32) {
    let pa = pa as usize;
    match ty {
        Ty::F16 => {
            for i in 0..n.div_ceil(2) {
                for l in 0..4 {
                    let hi = if 2 * i + 1 < n { to_half(v[2 * i + 1][l]) } else { 0 };
                    ctx.pa[(pa + i) & 255][l] = to_half(v[2 * i][l]) | hi << 16;
                }
            }
        }
        Ty::U8 => {
            for l in 0..4 {
                ctx.pa[pa & 255][l] = super::tex::pack8([v[0][l], v[1][l], v[2][l], v[3][l]]);
            }
        }
        Ty::C10 => {
            let f = |x: f32| ((x * 256.0).round_ties_even().clamp(-512.0, 511.0) as i32 & 0x3FF) as u32;
            for l in 0..4 {
                ctx.pa[pa & 255][l] = f(v[0][l]) | f(v[1][l]) << 10 | f(v[2][l]) << 20;
                if n > 3 {
                    ctx.pa[(pa + 1) & 255][l] = f(v[3][l]);
                }
            }
        }
        _ => {
            for (i, x) in v.iter().enumerate().take(n) {
                ctx.pa[(pa + i) & 255] = x.map(f32::to_bits);
            }
        }
    }
}

/// Première différence entre deux exécutions (NaN égaux entre eux).
pub fn differ(a: &Ctx, b: &Ctx) -> Option<String> {
    let same = |x: &W, y: &W| x.iter().zip(y).all(|(x, y)| x == y || (f32::from_bits(*x).is_nan() && f32::from_bits(*y).is_nan()));
    for (n, x, y) in [("temp", &a.temp[..], &b.temp[..]), ("pa", &a.pa[..], &b.pa[..]), ("o", &a.out[..], &b.out[..]), ("sa", &a.sa[..], &b.sa[..]), ("i", &a.int[..], &b.int[..]), ("p", &a.pred[..], &b.pred[..])] {
        for (i, (p, q)) in x.iter().zip(y).enumerate() {
            if !same(p, q) {
                return Some(format!("{n}{i} {p:08x?} au lieu de {q:08x?}"));
            }
        }
    }
    (!same(&a.kill, &b.kill) || !same(&a.depth, &b.depth)).then(|| "kill ou profondeur".into())
}
