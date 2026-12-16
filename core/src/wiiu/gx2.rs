//! GX2 : chaque fonction écrit les paquets PM4 de la puce, dans la liste d'affichage en cours ou exécutés aussitôt.
use std::path::Path;

use super::gpu::Gpu;
use super::os::*;
use super::osscreen::Screen;
use super::{tex, tile};

pub struct Gx2 {
    pub screen: Screen,
    pub gpu: Gpu,
    /// Liste d'affichage en cours d'écriture : début, taille, position.
    list: Option<(u32, u32, u32)>,
    /// Images copiées vers les sorties (TV, GamePad), en attente d'échange, montrées.
    scan: [Option<Image>; 2],
    queue: Vec<[Option<Image>; 2]>,
    show: [Option<Image>; 2],
    enabled: [bool; 2],
    swaps: u32,
    flips: u32,
    interval: u32,
    since: u32,
    last_flip: u64,
    last_vsync: u64,
    stamp: u64,
    callbacks: [(u32, u32); 5],
    alloc: (u32, u32),
    apertures: Vec<(u32, u32, u32, u32)>,
    pub swapped: u64,
}
/// Image d'une sortie : pixels 0xAABBGGRR chez l'hôte (largeur, hauteur), ou copie gardée par le processeur graphique.
#[derive(Clone)]
pub enum Image {
    Cpu(usize, usize, std::sync::Arc<Vec<u32>>),
    Hw(std::sync::Arc<super::gfx::Shot>),
}

const CTX: u32 = 0x2_8000;

impl Gx2 {
    pub fn new(dir: Option<&Path>) -> Gx2 {
        Gx2 { screen: Screen::default(), gpu: Gpu::new(dir), list: None, scan: [None, None], queue: Vec::new(), show: [None, None], enabled: [true, true], swaps: 0, flips: 0, interval: 1, since: 0, last_flip: 0, last_vsync: 0, stamp: 0, callbacks: [(0, 0); 5], alloc: (0, 0), apertures: Vec::new(), swapped: 0 }
    }
    pub fn shown(&self, k: usize) -> Option<Image> {
        self.show[k].clone().filter(|_| self.enabled[k])
    }
    pub fn flush(&mut self) {
        self.gpu.shaders.lock().unwrap().save();
        if let Some(h) = &self.gpu.hw {
            h.pipes.save();
            crate::gpu_cache::save(&h.fixed);
        }
    }
    pub fn describe(&self) -> String {
        let s = &self.gpu.stats;
        let c = self.gpu.shaders.lock().unwrap();
        let mut o = format!(" ; GX2 : {} échanges, {} dessins, {} sommets, {} triangles, {} pixels en {} fois, {} nuanceurs traduits ({} du cache), {} textures ; sommets {:.2} s, dessin {:.2} s, textures {:.2} s", self.swapped, s.draws, s.verts, s.tris, s.pixels, s.flushes, c.compiled, c.loaded, s.decoded, s.t_vertex, s.t_raster, s.t_tex);
        if let Some(h) = &self.gpu.hw {
            o += &format!("\nGX2 : {} ; {} dessins par le processeur graphique, {} par le dessin logiciel", h.describe(), s.hw_draws, s.fallbacks);
        }
        for l in self.gpu.log.iter().chain(c.unknown.iter()).take(12) {
            o += &format!("\nGX2 : {l}");
        }
        o
    }
}

/// Retour du balayage : échange les images en attente, réveille ceux qui attendent.
pub fn vsync(os: &mut Os) {
    let now = os.time / TB_DIV + os.base_time;
    os.gx.last_vsync = now;
    os.gx.since += 1;
    os.gx.gpu.frame += 1;
    {
        let Os { gx, mem, .. } = os;
        gx.gpu.tidy(mem);
    }
    let (cb, u) = os.gx.callbacks[2];
    os.service(1, cb, [2, u, 0, 0]);
    if !os.gx.queue.is_empty() && os.gx.since >= os.gx.interval {
        let img = os.gx.queue.remove(0);
        for (k, i) in img.into_iter().enumerate() {
            if i.is_some() {
                os.gx.show[k] = i;
            }
        }
        os.gx.flips += 1;
        os.gx.last_flip = now;
        os.gx.since = 0;
        let (cb, u) = os.gx.callbacks[3];
        os.service(1, cb, [3, u, 0, 0]);
    }
    for t in os.waiters(|w| w == Wait::Vsync) {
        os.wake(t, None);
    }
}

// --- Paquets ---

fn emit(os: &mut Os, w: &[u32]) {
    match &mut os.gx.list {
        Some((a, n, at)) => {
            if *at + 4 * w.len() as u32 <= *n {
                for (i, v) in w.iter().enumerate() {
                    os.mem.w32(*a + *at + 4 * i as u32, *v);
                }
                *at += 4 * w.len() as u32;
            } else {
                // Trop petite : la suite est perdue, comme sans rappel de débordement.
                os.warn("liste d'affichage pleine");
            }
        }
        None => {
            let Os { gx, mem, .. } = os;
            gx.gpu.run(mem, w)
        }
    }
}
fn regs(os: &mut Os, addr: u32, v: &[u32]) {
    let (op, base) = match addr {
        0x2_8000..=0x2_8FFF => (0x69, 0x2_8000),
        0x3_0000..=0x3_1FFF => (0x6A, 0x3_0000),
        0x3_8000..=0x3_BFFF => (0x6D, 0x3_8000),
        0x3_C000..=0x3_CFEF => (0x6E, 0x3_C000),
        0x3_CFF0..=0x3_CFFF => (0x6F, 0x3_CFF0),
        0x3_E200..=0x3_E37F => (0x6C, 0x3_E200),
        _ => (0x68, 0x8000),
    };
    let head = [0xC000_0000 | (v.len() as u32) << 16 | op << 8, (addr - base) >> 2];
    // Paquets courts (presque tous) : sans allocation.
    if v.len() <= 14 {
        let mut w = [0u32; 16];
        w[..2].copy_from_slice(&head);
        w[2..2 + v.len()].copy_from_slice(v);
        return emit(os, &w[..2 + v.len()]);
    }
    let mut w = head.to_vec();
    w.extend_from_slice(v);
    emit(os, &w);
}
fn custom(os: &mut Os, v: &[u32]) {
    let mut w = vec![0xC000_0000 | (v.len() as u32) << 16 | 0x10 << 8, 0x5249_4F4D];
    w.extend_from_slice(v);
    emit(os, &w);
}
fn rd(os: &Os, p: u32, n: u32) -> Vec<u32> {
    (0..n).map(|i| os.mem.r32(p + 4 * i)).collect()
}
fn fa(os: &Os, i: usize) -> u32 {
    os.f(i).to_bits()
}

// --- Surfaces ---

/// Champs de GX2Surface.
#[derive(Clone, Copy, Debug)]
struct Sf {
    p: u32,
    dim: u32,
    w: u32,
    h: u32,
    d: u32,
    mips: u32,
    fmt: u32,
    aa: u32,
    usage: u32,
    image: u32,
    mipmaps: u32,
    mode: u32,
    swizzle: u32,
    pitch: u32,
}
fn sf(os: &Os, p: u32) -> Sf {
    let g = |o: u32| os.mem.r32(p + o);
    Sf { p, dim: g(0), w: g(4), h: g(8), d: g(0xC), mips: g(0x10), fmt: g(0x14), aa: g(0x18), usage: g(0x1C), image: g(0x24), mipmaps: g(0x2C), mode: g(0x30), swizzle: g(0x34), pitch: g(0x3C) }
}
impl Sf {
    fn slices(&self) -> u32 {
        if self.dim == 3 {
            self.d.max(6)
        } else {
            self.d.max(1)
        }
    }
    fn level(&self, l: u32) -> tile::Level {
        let (bpp, block) = tex::bpp(self.fmt & 0x3F);
        let mut t = tile::level(self.mode, bpp, block, self.w.max(1), self.h.max(1), self.slices(), self.dim == 2, l, self.usage & 4 != 0);
        if l == 0 && self.pitch >= t.w {
            t.l.pitch = self.pitch;
        }
        t.l.swizzle = if tile::is_macro(t.l.mode) { self.swizzle >> 8 & 7 } else { 0 };
        t
    }
    /// Décalage d'un niveau (≥ 1) dans les mipmaps.
    fn mip_offset(&self, l: u32) -> u32 {
        let mut a = 0;
        for k in 1..l {
            a = (a + self.level(k).size).next_multiple_of(self.level(k + 1).align);
        }
        a
    }
    fn addr(&self, l: u32) -> u32 {
        if l == 0 {
            self.image
        } else {
            self.mipmaps + self.mip_offset(l)
        }
    }
    fn num(&self) -> u32 {
        match self.fmt >> 8 & 0xF {
            0 => tex::UNORM,
            1 => tex::UINT,
            2 => tex::SNORM,
            3 => tex::SINT,
            4 => tex::SRGB,
            _ => tex::FLOAT,
        }
    }
}
fn calc_surface(os: &mut Os, p: u32) {
    let mut s = sf(os, p);
    let (bpp, block) = tex::bpp(s.fmt & 0x3F);
    if s.mode == 0 {
        s.mode = if s.dim == 0 && s.usage & 4 == 0 {
            1
        } else if s.dim == 2 {
            7
        } else {
            4
        };
        // Trop petite pour une macrotuile : microtuiles.
        let (bw, bh) = (s.w.div_ceil(block), s.h.div_ceil(block));
        let (pa, ha, _) = tile::alignments(s.mode, bpp);
        if tile::is_macro(s.mode) && (bw < pa.min(32) || bh < ha) {
            s.mode = if s.dim == 2 && s.d >= 4 { 3 } else { 2 };
        }
    }
    s.pitch = 0;
    s.mips = s.mips.max(1);
    let l0 = s.level(0);
    let m = &os.mem;
    m.w32(p + 0x10, s.mips);
    m.w32(p + 0x30, s.mode);
    m.w32(p + 0x3C, l0.l.pitch);
    m.w32(p + 0x38, l0.align);
    m.w32(p + 0x20, l0.size);
    m.w32(p + 0x34, s.swizzle & 0xFFFF);
    let mut total = 0;
    for k in 1..s.mips.min(14) {
        let off = s.mip_offset(k);
        m.w32(p + 0x40 + 4 * k, off);
        total = off + s.level(k).size;
    }
    m.w32(p + 0x40, l0.size.next_multiple_of(l0.align));
    m.w32(p + 0x28, total);
}
/// Registres d'une cible : CB_COLOR_SIZE, INFO, VIEW, MASK, (fragments).
fn color_regs(os: &mut Os, p: u32) {
    let s = sf(os, p);
    let (lvl, first, n) = (os.mem.r32(p + 0x74), os.mem.r32(p + 0x78), os.mem.r32(p + 0x7C).max(1));
    let l = s.level(lvl);
    let size = (l.l.pitch / 8).wrapping_sub(1) & 0x3FF | (l.l.pitch * l.l.height / 64).wrapping_sub(1) << 10;
    let fmt = s.fmt & 0x3F;
    let info = fmt << 2 | l.l.mode << 8 | s.num() << 12;
    let view = first | (first + n - 1) << 13;
    for (i, v) in [size, info, view, 0, 0].into_iter().enumerate() {
        os.mem.w32(p + 0x88 + 4 * i as u32, v);
    }
}
/// Adresse d'une cible sur 8 bits de moins, permutation de canal et de banque comprise.
fn color_base(os: &Os, p: u32) -> u32 {
    let s = sf(os, p);
    let lvl = os.mem.r32(p + 0x74);
    let sw = if tile::is_macro(s.level(lvl).l.mode) { s.swizzle & 0x700 } else { 0 };
    (s.addr(lvl) | sw) >> 8
}
fn depth_regs(os: &mut Os, p: u32) {
    let s = sf(os, p);
    let (lvl, first, n) = (os.mem.r32(p + 0x74), os.mem.r32(p + 0x78), os.mem.r32(p + 0x7C).max(1));
    let l = s.level(lvl);
    let size = (l.l.pitch / 8).wrapping_sub(1) & 0x3FF | (l.l.pitch * l.l.height / 64).wrapping_sub(1) << 10;
    let fmt = match s.fmt & 0x3F {
        5 => 1,
        17 if s.fmt & 0x800 != 0 => 5,
        17 => 3,
        14 => 6,
        28 => 7,
        _ => 3,
    };
    for (i, v) in [size, first | (first + n - 1) << 13, fmt | l.l.mode << 15, 0, 0, 0, 0].into_iter().enumerate() {
        os.mem.w32(p + 0x90 + 4 * i as u32, v);
    }
}
fn texture_regs(os: &mut Os, p: u32) {
    let s = sf(os, p);
    let g = |o: u32| os.mem.r32(p + o);
    let (fm, nm, fs, ns, comp) = (g(0x74), g(0x78).max(1), g(0x7C), g(0x80).max(1), g(0x84));
    let (_, block) = tex::bpp(s.fmt & 0x3F);
    let pitch = s.level(0).l.pitch * block;
    let mut dim = s.dim;
    if dim == 6 {
        dim = 1;
    }
    let depth = match s.dim {
        3 => s.d.max(6) / 6 * 6,
        2 | 4 | 5 | 7 => s.d.max(1),
        _ => 1,
    };
    let w0 = dim & 7 | s.mode << 3 | ((s.usage & 4 != 0) as u32) << 7 | ((pitch / 8).wrapping_sub(1) & 0x7FF) << 8 | (s.w.max(1) - 1) << 19;
    let w1 = s.h.max(1) - 1 | (depth - 1) << 13 | (s.fmt & 0x3F) << 26;
    let (num, fc, deg) = match s.fmt >> 8 & 0xF {
        1 => (1, 0, 0),
        2 => (0, 0x55, 0),
        3 => (1, 0x55, 0),
        4 => (0, 0, 1),
        8.. => (2, 0x55, 0),
        _ => (0, 0, 0),
    };
    // Sélection : octets R, G, B, A.
    let sel = (comp >> 24 & 7) << 16 | (comp >> 16 & 7) << 19 | (comp >> 8 & 7) << 22 | (comp & 7) << 25;
    let w4 = fc | num << 8 | deg << 11 | sel | fm << 28;
    let w5 = (fm + nm - 1) & 15 | fs << 4 | (fs + ns - 1) << 17;
    let w6 = 2 << 30;
    for (i, v) in [w0, w1, w4, w5, w6].into_iter().enumerate() {
        os.mem.w32(p + 0x88 + 4 * i as u32, v);
    }
}
fn set_texture(os: &mut Os, base: u32) {
    let (p, unit) = (os.a(0), os.a(1));
    let r = rd(os, p + 0x88, 5);
    let s = sf(os, p);
    let sw = if tile::is_macro(s.mode) { s.swizzle & 0x700 } else { 0 };
    let msw = if s.mips > 1 && tile::is_macro(s.level(1).l.mode) { sw } else { 0 };
    regs(os, 0x3_8000 + (base + unit) * 28, &[r[0], r[1], (s.image | sw) >> 8, (s.mipmaps | msw) >> 8, r[2], r[3], r[4]]);
}
fn set_sampler(os: &mut Os, base: u32) {
    let (p, unit) = (os.a(0), os.a(1));
    let r = rd(os, p, 3);
    regs(os, 0x3_C000 + (base + unit) * 12, &r);
}
fn border(os: &mut Os, base: u32) {
    let u = os.a(0);
    let c = [fa(os, 0), fa(os, 1), fa(os, 2), fa(os, 3)];
    regs(os, base + 16 * u, &c);
}
fn sampler_bits(os: &Os, p: u32, w: u32, shift: u32, n: u32, v: u32) {
    let m = ((1u32 << n) - 1) << shift;
    let o = os.mem.r32(p + 4 * w);
    os.mem.w32(p + 4 * w, o & !m | v << shift & m);
}
fn uniform_block(os: &mut Os, cache: u32, size: u32) {
    let (i, n, p) = (os.a(0), os.a(1), os.a(2));
    put_block(os, cache, size, i, n, p);
}
/// Bloc de constantes : cache de constantes, et tampon lu par VFETCH (indices calculés).
fn put_block(os: &mut Os, cache: u32, size: u32, i: u32, n: u32, p: u32) {
    let i = i & 15;
    regs(os, size + 4 * i, &[n.div_ceil(256)]);
    regs(os, cache + 4 * i, &[p >> 8]);
    let stage = match cache {
        0x2_8940 => 0x80,
        0x2_8980 => 0x120,
        _ => 0x1D0,
    };
    // Quatre flottants par élément, petit-boutiste.
    regs(os, 0x3_8000 + (stage + i) * 28, &[p, n.wrapping_sub(1), 16 << 8 | 35 << 20 | 2 << 26, 0, 0, 0, 3 << 30]);
}
fn uniform_reg(os: &mut Os, base: u32) {
    let (o, n, p) = (os.a(0), os.a(1), os.a(2));
    let v = rd(os, p, n.min(1024));
    regs(os, base + 4 * (o & 0x7FFF), &v);
}
fn vertex_shader(os: &mut Os) {
    let p = os.a(0);
    let g = |o: u32| os.mem.r32(p + o);
    let (mut a, n) = (g(0xD4), g(0xD0));
    if a == 0 {
        a = g(0x130);
    }
    let gs = g(0xD8) == 2;
    let ids = rd(os, p + 0x10, 10);
    let nsem = g(0x40).min(32);
    let (res, cfg, cntl, clear, prim) = (g(0), g(8), g(0x38), g(0x3C), g(4));
    let mut sem = rd(os, p + 0x44, nsem);
    sem.resize(32, 0xFF);
    if gs {
        regs(os, 0x2_8880, &[a >> 8, n >> 3]);
        regs(os, 0x2_8890, &[res]);
    } else {
        regs(os, 0x2_8858, &[a >> 8, n >> 3]);
        regs(os, 0x2_8868, &[res]);
        regs(os, 0x2_8614, &ids);
        regs(os, 0x2_86C4, &[cfg]);
        regs(os, 0x2_881C, &[cntl]);
    }
    regs(os, 0x2_8380, &sem);
    regs(os, 0x2_8A84, &[prim]);
    let _ = clear;
}
fn geometry_shader(os: &mut Os) {
    let p = os.a(0);
    let g = |o: u32| os.mem.r32(p + o);
    let (res, out, mode, cntl, cfg) = (g(0), g(4), g(8), g(0xC), g(0x18));
    let ids = rd(os, p + 0x20, 10);
    let (n, a, cn, ca) = (g(0x4C), g(0x50), g(0x54), g(0x58));
    // Programmes dans des tampons GX2R si les pointeurs sont nuls.
    let a = if a == 0 { g(0xB0) } else { a };
    let ca = if ca == 0 { g(0xC0) } else { ca };
    regs(os, 0x2_886C, &[a >> 8, n >> 3]);
    regs(os, 0x2_887C, &[res]);
    regs(os, 0x2_8A6C, &[out]);
    regs(os, 0x2_8A40, &[mode]);
    regs(os, 0x2_8858, &[ca >> 8, cn >> 3]);
    regs(os, 0x2_8614, &ids);
    regs(os, 0x2_86C4, &[cfg]);
    regs(os, 0x2_881C, &[cntl]);
}
fn pixel_shader(os: &mut Os) {
    let p = os.a(0);
    let g = |o: u32| os.mem.r32(p + o);
    let (mut a, n) = (g(0xA8), g(0xA4));
    if a == 0 {
        a = g(0xE4);
    }
    let nin = g(0x10).min(32);
    let inputs = rd(os, p + 0x14, nin);
    let (res, exp, ic0, ic1, mask, cctl, dctl, iz) = (g(0), g(4), g(8), g(0xC), g(0x94), g(0x98), g(0x9C), g(0xA0));
    regs(os, 0x2_8840, &[a >> 8, n >> 3]);
    regs(os, 0x2_8850, &[res, exp]);
    regs(os, 0x2_86CC, &[ic0, ic1]);
    regs(os, 0x2_86D8, &[iz]);
    if nin > 0 {
        regs(os, 0x2_8644, &inputs);
    }
    regs(os, 0x2_823C, &[mask]);
    regs(os, 0x2_87A0, &[cctl]);
    regs(os, 0x2_880C, &[dctl]);
}
/// Nuanceur de lecture : une clause VTX par paquet de seize attributs, puis RETURN.
fn init_fetch(os: &mut Os) {
    let (fs, buf, n, at) = (os.a(0), os.a(1), os.a(2).min(32), os.a(3));
    const HW: [u32; 20] = [1, 2, 5, 6, 7, 13, 14, 15, 16, 22, 26, 25, 29, 30, 31, 32, 47, 48, 34, 35];
    let m = &os.mem;
    let cfs = n.div_ceil(16).max(1);
    let first = 16 * (cfs + 1).div_ceil(2);
    let w = |o: u32, v: u32| m.w32(buf + o, v.swap_bytes());
    for k in 0..cfs {
        let c = (n - (16 * k).min(n)).min(16);
        w(8 * k, (first + 256 * k) / 8);
        // VTX, nombre - 1 (bits 10-12 et 19), barrière.
        let c1 = c.max(1) - 1;
        w(8 * k + 4, if n == 0 { 0x8000_0000 } else { 0x8000_0000 | 2 << 23 | (c1 & 7) << 10 | (c1 >> 3) << 19 });
    }
    w(8 * cfs, 0);
    w(8 * cfs + 4, 0x8000_0000 | 0x14 << 23 | 1 << 21);
    for i in 0..n {
        let a = at + 0x20 * i;
        let (loc, b, off, f, ty, mask, swap) = (m.r32(a), m.r32(a + 4), m.r32(a + 8), m.r32(a + 0xC), m.r32(a + 0x10), m.r32(a + 0x18), m.r32(a + 0x1C));
        let hw = HW[(f & 0x1F).min(19) as usize];
        let (bits, float) = tex::comps(hw);
        let num = if float || f & 0x800 != 0 { 2 } else if f & 0x100 != 0 { 1 } else { 0 };
        // Échange d'octets : par défaut d'après la taille des composantes.
        let endian = if swap == 3 {
            match (hw, bits[0]) {
                (22 | 25, _) => 2,
                (_, 16) => 1,
                (_, 32) => 2,
                _ => 0,
            }
        } else {
            swap
        };
        let o = first + 16 * i;
        let inst = (ty == 1) as u32;
        w(o, 1 | inst << 5 | (0xA0 + b) << 8 | if inst != 0 { 3 << 24 } else { 0 } | 31 << 26);
        let s = |k: u32| mask >> (24 - 8 * k) & 7;
        w(o + 4, loc & 0xFF | s(0) << 9 | s(1) << 12 | s(2) << 15 | s(3) << 18 | hw << 22 | num << 28 | ((f & 0x200 != 0) as u32) << 30);
        w(o + 8, off & 0xFFFF | endian << 16 | 1 << 19);
        w(o + 12, 0);
    }
    let size = first + 16 * n.max(1);
    m.w32(fs, 0);
    m.w32(fs + 4, 2);
    m.w32(fs + 8, size);
    m.w32(fs + 0xC, buf);
    m.w32(fs + 0x10, n);
    m.w32(fs + 0x14, 0);
}
fn fetch_size(n: u32) -> u32 {
    (16 * (n.div_ceil(16).max(1) + 1).div_ceil(2) + 16 * n.max(1)).next_multiple_of(256)
}

fn attrib(os: &mut Os, i: u32, size: u32, stride: u32, p: u32) {
    regs(os, 0x3_8000 + (0x140 + i) * 28, &[p, size.wrapping_sub(1), stride << 8 & 0x7_FF00, 0, 0, 0, 3 << 30]);
}
fn draw(os: &mut Os, prim: u32, count: u32, index: Option<(u32, u32)>, base: u32, inst: u32) {
    regs(os, 0x8958, &[prim]);
    regs(os, 0x2_8408, &[base]);
    emit(os, &[0xC000_2F00, inst]);
    match index {
        Some((ty, a)) => emit(os, &[0xC000_2A00, ty, 0xC003_2700, u32::MAX, a, 0, count]),
        None => emit(os, &[0xC000_2D00, count]),
    }
    os.gx.stamp += 1;
}

fn pack(v: &[(u32, u32, u32)]) -> u32 {
    v.iter().map(|&(x, s, n)| (x & ((1 << n) - 1)) << s).sum()
}
fn depth_control(os: &Os, b: usize) -> u32 {
    let a: Vec<u32> = (0..13).map(|i| os.a(b + i)).collect();
    // test, écriture, fonction, gabarit, arrière, f(func, zpass, zfail, fail), b(…).
    pack(&[(a[3], 0, 1), (a[0], 1, 1), (a[1], 2, 1), (a[2], 4, 3), (a[4], 7, 1), (a[5], 8, 3), (a[8], 11, 3), (a[6], 14, 3), (a[7], 17, 3), (a[9], 20, 3), (a[12], 23, 3), (a[10], 26, 3), (a[11], 29, 3)])
}
fn color_control(os: &Os, b: usize) -> u32 {
    pack(&[(os.a(b) & 0xFF, 16, 8), (os.a(b + 1) & 0xFF, 8, 8), ((os.a(b + 2) != 0) as u32, 1, 1), (if os.a(b + 3) != 0 { 0 } else { 1 }, 4, 3), (1, 7, 1)])
}
fn blend_control(os: &Os, b: usize) -> u32 {
    let a: Vec<u32> = (0..7).map(|i| os.a(b + i)).collect();
    pack(&[(a[0], 0, 5), (a[2], 5, 3), (a[1], 8, 5), (a[4], 16, 5), (a[6], 21, 3), (a[5], 24, 5), ((a[3] != 0) as u32, 29, 1)])
}
fn polygon_control(os: &Os, b: usize) -> u32 {
    let a: Vec<u32> = (0..9).map(|i| os.a(b + i)).collect();
    pack(&[(a[1], 0, 1), (a[2], 1, 1), (a[0], 2, 1), (a[3], 3, 2), (a[4], 5, 3), (a[5], 8, 3), (a[6], 11, 1), (a[7], 12, 1), (a[8], 13, 1)])
}
fn scissor_regs(os: &Os, b: usize) -> [u32; 2] {
    let (x, y, w, h) = (os.a(b), os.a(b + 1), os.a(b + 2), os.a(b + 3));
    [x & 0x3FFF | (y & 0x3FFF) << 16 | 1 << 31, (x + w).min(8192) | (y + h).min(8192) << 16]
}
/// PA_CL_VPORT_* (6), bandes de garde (4), Z min et max.
fn viewport_regs(os: &Os) -> [u32; 12] {
    let [x, y, w, h, n, z] = std::array::from_fn(|i| os.f(i));
    let one = 1f32.to_bits();
    [(w / 2.0).to_bits(), (x + w / 2.0).to_bits(), (-h / 2.0).to_bits(), (y + h / 2.0).to_bits(), ((z - n) / 2.0).to_bits(), ((z + n) / 2.0).to_bits(), one, one, one, one, n.min(z).to_bits(), n.max(z).to_bits()]
}
fn put_viewport(os: &mut Os, v: &[u32]) {
    regs(os, 0x2_843C, &v[..6]);
    regs(os, 0x2_8C0C, &v[6..10]);
    regs(os, 0x2_82D0, &v[10..12]);
}
fn polygon_offset(os: &Os) -> [u32; 5] {
    // Décalage et pente avant, arrière, borne ; la pente est rangée × 16.
    let [fo, fs, bo, bs, c] = std::array::from_fn(|i| os.f(i));
    [(fs * 16.0).to_bits(), fo.to_bits(), (bs * 16.0).to_bits(), bo.to_bits(), c.to_bits()]
}
fn stencil_mask(os: &Os, b: usize) -> [u32; 2] {
    let a: Vec<u32> = (0..6).map(|i| os.a(b + i) & 0xFF).collect();
    [a[2] | a[0] << 8 | a[1] << 16, a[5] | a[3] << 8 | a[4] << 16]
}
fn point_size(os: &Os) -> u32 {
    let (w, h) = (os.f(0), os.f(1));
    ((h * 8.0) as u32).min(0xFFFF) | ((w * 8.0) as u32).min(0xFFFF) << 16
}
fn target_masks(os: &Os, b: usize) -> u32 {
    (0..8).map(|i| (os.a(b + i) & 15) << (4 * i)).sum()
}

/// État de départ (GX2SetDefaultState).
fn default_state(os: &mut Os) {
    regs(os, CTX + 0x238, &[u32::MAX]);
    regs(os, CTX + 0x240, &[1 << 31, 8192 | 8192 << 16]);
    // Profondeur : test et écriture, « inférieur » ; mélange : recopie ; alpha : toujours.
    regs(os, CTX + 0x800, &[0x16]);
    regs(os, CTX + 0x808, &[0xCC_0080, 0, 0, 0]);
    regs(os, CTX + 0x780, &[1; 8]);
    regs(os, CTX + 0x410, &[7]);
    regs(os, CTX + 0x430, &[0xFF_FF01, 0xFF_FF01]);
    regs(os, CTX + 0xA00, &[8 | 8 << 16, 0, 8]);
    regs(os, CTX + 0x2D0, &[0, 1f32.to_bits()]);
    regs(os, CTX + 0xA40, &[0]);
    regs(os, CTX + 0xA94, &[0]);
    regs(os, CTX + 0x40C, &[u32::MAX]);
}

fn clear_color(os: &mut Os, p: u32, c: [u32; 4]) {
    let r = rd(os, p + 0x88, 3);
    let b = color_base(os, p);
    custom(os, &[1, b, r[0], r[1], r[2], c[0], c[1], c[2], c[3]]);
}
fn clear_depth(os: &mut Os, p: u32, z: u32, s: u32, flags: u32) {
    let r = rd(os, p + 0x90, 3);
    let b = color_base(os, p);
    if flags & 1 != 0 {
        os.mem.w32(p + 0x88, z);
    }
    if flags & 2 != 0 {
        os.mem.w32(p + 0x8C, s & 0xFF);
    }
    custom(os, &[2, b, r[0], r[2], r[1], z, s & 0xFF, flags]);
}

/// Copie d'un niveau et d'une tranche, éléments par éléments, par la mémoire.
fn copy_surface(os: &mut Os, src: u32, sl: u32, sd: u32, dst: u32, dl: u32, dd: u32, rects: &[([i32; 4], [i32; 2])]) {
    let (s, d) = (sf(os, src), sf(os, dst));
    let (a, b) = (s.level(sl), d.level(dl));
    let n = (tex::bpp(s.fmt & 0x3F).0 / 8) as usize;
    if n != (tex::bpp(d.fmt & 0x3F).0 / 8) as usize || s.image == 0 || d.image == 0 {
        return os.warn("copie de surfaces de formats différents");
    }
    let (pa, pb) = (s.addr(sl), d.addr(dl));
    {
        let Os { gx, mem, .. } = os;
        gx.gpu.sync(mem, pa, a.size);
        gx.gpu.sync(mem, pb, b.size);
    }
    let mut la = vec![0; (a.w * a.h) as usize * n];
    if let Some(p) = os.mem.ptr(pa, 1) {
        tile::copy(p, os.mem.room(pa), &a.l, sd, a.w, a.h, &mut la, false);
    }
    let mut lb = vec![0; (b.w * b.h) as usize * n];
    let Some(pd) = os.mem.ptr(pb, 1) else { return };
    let room = os.mem.room(pb);
    tile::copy(pd, room, &b.l, dd, b.w, b.h, &mut lb, false);
    let block = tex::bpp(s.fmt & 0x3F).1 as i32;
    let whole = [([0, 0, i32::MAX, i32::MAX], [0, 0])];
    for (r, o) in if rects.is_empty() { &whole[..] } else { rects } {
        let (x0, y0) = (r[0] / block, r[1] / block);
        let (x1, y1) = ((r[2] as i64 + block as i64 - 1) / block as i64, (r[3] as i64 + block as i64 - 1) / block as i64);
        for y in y0 as i64..y1.min(a.h as i64) {
            let ty = y - y0 as i64 + (o[1] / block) as i64;
            if ty < 0 || ty >= b.h as i64 {
                continue;
            }
            for x in x0 as i64..x1.min(a.w as i64) {
                let tx = x - x0 as i64 + (o[0] / block) as i64;
                if tx >= 0 && tx < b.w as i64 {
                    let (i, j) = ((y * a.w as i64 + x) as usize * n, (ty * b.w as i64 + tx) as usize * n);
                    lb[j..j + n].copy_from_slice(&la[i..i + n]);
                }
            }
        }
    }
    tile::copy(pd, room, &b.l, dd, b.w, b.h, &mut lb, true);
    os.gx.gpu.written(pb, b.size, true);
}

/// Image d'une cible pour une sortie.
fn scan_out(os: &mut Os) {
    let (p, target) = (os.a(0), os.a(1));
    let r = rd(os, p + 0x88, 3);
    let b = color_base(os, p);
    let s = sf(os, p);
    let Os { gx, mem, .. } = os;
    gx.gpu.flush();
    let Some(k) = gx.gpu.color_surf(mem, b, r[0], r[1], r[2]) else { return };
    // Dessinée par le processeur graphique : copiée là-bas.
    if gx.gpu.surfs[k].loc != 0 {
        if let (Some(g), Some(hw)) = (gx.gpu.surfs[k].g.clone(), gx.gpu.hw.as_mut()) {
            let img = Image::Hw(hw.shot(&g, s.w, s.h));
            if target & 3 != 0 {
                gx.scan[0] = Some(img.clone());
            }
            if target & 0xC != 0 {
                gx.scan[1] = Some(img);
            }
            os.gx.stamp += 1;
            return;
        }
    }
    gx.gpu.host(k);
    let t = &gx.gpu.surfs[k].t;
    let (w, h) = ((s.w as usize).min(t.w), (s.h as usize).min(t.h));
    let mut v = Vec::with_capacity(w * h);
    let d = t.bytes();
    for y in 0..h {
        let row = &d[y * t.w * t.bpp..][..w * t.bpp];
        if t.format == 26 {
            v.extend(row.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], 255])));
        } else {
            v.extend(row.chunks_exact(t.bpp).map(|c| {
                let x = tex::unpack(t.format, if t.num == tex::SRGB { tex::UNORM } else { t.num }, c);
                let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                q(x[0]) | q(x[1]) << 8 | q(x[2]) << 16 | 0xFF00_0000
            }));
        }
    }
    let img = Image::Cpu(w, h, std::sync::Arc::new(v));
    if target & 3 != 0 {
        gx.scan[0] = Some(img.clone());
    }
    if target & 0xC != 0 {
        gx.scan[1] = Some(img);
    }
    os.gx.stamp += 1;
}

// --- GX2R ---

/// Alloue par l'allocateur du programme ou le tas par défaut, puis `then(adresse)`.
fn gx2r_alloc(os: &mut Os, flags: u32, size: u32, align: u32, then: impl FnOnce(&mut Os, u32) + Send + 'static) {
    let f = os.gx.alloc.0;
    if f != 0 {
        return os.call(f, &[flags, size, align], Box::new(then));
    }
    super::heap::alloc_via(os, size, align, then)
}
fn gx2r_free(os: &mut Os, flags: u32, p: u32) {
    let f = os.gx.alloc.1;
    if p == 0 {
        return;
    }
    if f != 0 {
        let old = os.c().s.r[3];
        return os.call(f, &[flags, p], Box::new(move |os, _| os.ret(old)));
    }
    super::heap::free_via(os, p)
}
/// GX2RBuffer : drapeaux, taille d'élément, nombre, adresse.
fn buf(os: &Os, k: usize) -> (u32, u32, u32, u32) {
    let p = os.a(k);
    (os.mem.r32(p), os.mem.r32(p + 4), os.mem.r32(p + 8), os.mem.r32(p + 12))
}
/// Mémoire allouée par GX2R (à rendre à la destruction).
const ALLOCATED: u32 = 1 << 29;
fn invalidate(os: &mut Os, a: u32, n: u32) {
    os.gx.gpu.written(a, n, false)
}

const NOP: Hle = |_| {};
const ZERO: Hle = |os| os.ret(0);
const ONE: Hle = |os| os.ret(1);
const VSYNC: Hle = |os| os.block(Wait::Vsync, None);

macro_rules! copy_reg {
    ($a:expr, $n:expr) => {
        |os| {
            let v = rd(os, os.a(0), $n);
            regs(os, $a, &v)
        }
    };
}

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("gx2", "GX2Init", |os| {
        default_state(os);
        os.ret(1)
    }),
    ("gx2", "GX2Shutdown", NOP),
    ("gx2", "GX2Flush", NOP),
    ("gx2", "GX2ResetGPU", ZERO),
    ("gx2", "GX2GetMainCoreId", ONE),
    ("gx2", "GX2DrawDone", |os| {
        let Os { gx, mem, .. } = os;
        gx.gpu.sync_linear(mem);
        os.ret(1)
    }),
    ("gx2", "GX2WaitForVsync", VSYNC),
    ("gx2", "GX2WaitForFlip", |os| {
        if !os.gx.queue.is_empty() {
            os.block(Wait::Vsync, None)
        }
    }),
    ("gx2", "GX2GetSwapStatus", |os| {
        let (a, b, c, d) = (os.a(0), os.a(1), os.a(2), os.a(3));
        os.mem.w32(a, os.gx.swaps);
        os.mem.w32(b, os.gx.flips);
        os.mem.w64(c, os.gx.last_flip);
        os.mem.w64(d, os.gx.last_vsync)
    }),
    ("gx2", "GX2SwapScanBuffers", |os| {
        let img = [os.gx.scan[0].take(), os.gx.scan[1].take()];
        os.gx.queue.push(img);
        if os.gx.queue.len() > 4 {
            os.gx.queue.remove(0);
            os.gx.flips += 1;
        }
        os.gx.swaps += 1;
        os.gx.swapped += 1;
        os.gx.stamp += 1;
        // Deux échanges en attente : la puce, donc le programme, attend le retour du balayage.
        if os.gx.queue.len() >= 2 {
            os.block(Wait::Vsync, None)
        }
    }),
    ("gx2", "GX2SetSwapInterval", |os| os.gx.interval = os.a(0).max(1)),
    ("gx2", "GX2GetSwapInterval", |os| {
        let v = os.gx.interval;
        os.ret(v)
    }),
    ("gx2", "GX2CopyColorBufferToScanBuffer", scan_out),
    ("gx2", "GX2GetLastFrame", ZERO),
    ("gx2", "GX2GetLastFrameGamma", |os| {
        os.mem.wf(os.a(1), 2.2);
        os.ret(1)
    }),
    ("gx2", "GX2GetLastSubmittedTimeStamp", |os| {
        let v = os.gx.stamp;
        os.ret64(v)
    }),
    ("gx2", "GX2GetRetiredTimeStamp", |os| {
        let v = os.gx.stamp;
        os.ret64(v)
    }),
    ("gx2", "GX2WaitTimeStamp", ONE),
    ("gx2", "GX2SetGPUTimeout", NOP),
    ("gx2", "GX2GetGPUTimeout", |os| os.ret(10_000)),
    ("gx2", "GX2SetEventCallback", |os| {
        let (k, f, u) = (os.a(0) as usize, os.a(1), os.a(2));
        if k < 5 {
            os.gx.callbacks[k] = (f, u);
        }
    }),
    ("gx2", "GX2GetEventCallback", |os| {
        let (k, f, u) = (os.a(0) as usize, os.a(1), os.a(2));
        let c = os.gx.callbacks.get(k).copied().unwrap_or((0, 0));
        os.mem.w32(f, c.0);
        os.mem.w32(u, c.1)
    }),
    ("gx2", "GX2Invalidate", |os| {
        let (m, a, n) = (os.a(0), os.a(1), os.a(2));
        // Écritures du programme : surfaces à relire, textures à vérifier.
        if m & 0x40 != 0 || m & 2 != 0 {
            invalidate(os, a, n)
        }
    }),
    ("gx2", "GX2TempGetGPUVersion", ONE),
    // Sorties
    ("gx2", "GX2SetTVEnable", |os| os.gx.enabled[0] = os.a(0) != 0),
    ("gx2", "GX2SetDRCEnable", |os| os.gx.enabled[1] = os.a(0) != 0),
    ("gx2", "GX2SetTVScale", NOP),
    ("gx2", "GX2SetDRCScale", NOP),
    ("gx2", "GX2SetTVBuffer", NOP),
    ("gx2", "GX2SetDRCBuffer", NOP),
    ("gx2", "GX2SetTVGamma", NOP),
    ("gx2", "GX2SetDRCGamma", NOP),
    ("gx2", "GX2SetDRCConnectCallback", ZERO),
    ("gx2", "GX2CalcTVSize", |os| {
        let (m, f, b, p, q) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4));
        let (w, h) = match m {
            5 => (1920, 1088),
            1 => (640, 480),
            2 => (864, 480),
            _ => (1280, 720),
        };
        os.mem.w32(p, w * h * tex::bpp(f & 0x3F).0 / 8 * b.clamp(1, 3));
        os.mem.w32(q, 0)
    }),
    ("gx2", "GX2CalcDRCSize", |os| {
        let (f, b, p, q) = (os.a(1), os.a(2), os.a(3), os.a(4));
        os.mem.w32(p, 896 * 480 * tex::bpp(f & 0x3F).0 / 8 * b.clamp(1, 3));
        os.mem.w32(q, 0)
    }),
    ("gx2", "GX2GetSystemTVScanMode", |os| os.ret(4)),
    ("gx2", "GX2GetSystemTVAspectRatio", ONE),
    ("gx2", "GX2GetSystemDRCMode", ONE),
    ("gx2", "GX2GetSystemDRCScanMode", ONE),
    ("gx2", "GX2IsVideoOutReady", ONE),
    // Contexte
    ("gx2", "GX2SetupContextStateEx", |os| {
        let p = os.a(0);
        os.gx.gpu.set_context(p, true);
        default_state(os)
    }),
    ("gx2", "GX2SetContextState", |os| {
        let p = os.a(0);
        os.gx.gpu.set_context(p, false)
    }),
    ("gx2", "GX2GetContextStateDisplayList", |os| {
        os.mem.w32(os.a(1), 0);
        os.mem.w32(os.a(2), 0)
    }),
    ("gx2", "GX2SetDefaultState", default_state),
    ("gx2", "GX2SetShaderModeEx", |os| {
        if os.a(0) != 2 {
            regs(os, CTX + 0xA40, &[0])
        }
    }),
    // Listes d'affichage
    ("gx2", "GX2BeginDisplayListEx", |os| {
        os.gx.list = Some((os.a(0), os.a(1), 0))
    }),
    ("gx2", "GX2BeginDisplayList", |os| os.gx.list = Some((os.a(0), os.a(1), 0))),
    ("gx2", "GX2EndDisplayList", |os| {
        let Some((a, _, mut n)) = os.gx.list.take() else { return os.ret(0) };
        while n & 31 != 0 {
            os.mem.w32(a + n, 0x8000_0000);
            n += 4;
        }
        os.ret(n)
    }),
    ("gx2", "GX2CallDisplayList", |os| {
        let (a, n) = (os.a(0), os.a(1));
        emit(os, &[0xC002_3200, a, 0, n / 4])
    }),
    ("gx2", "GX2DirectCallDisplayList", |os| {
        let (a, n) = (os.a(0), os.a(1));
        emit(os, &[0xC002_3200, a, 0, n / 4])
    }),
    ("gx2", "GX2CopyDisplayList", |os| {
        let w = rd(os, os.a(0), os.a(1) / 4);
        emit(os, &w)
    }),
    ("gx2", "GX2GetDisplayListWriteStatus", |os| {
        let v = os.gx.list.is_some();
        os.ret(v as u32)
    }),
    ("gx2", "GX2GetCurrentDisplayList", |os| {
        let Some((a, n, _)) = os.gx.list else { return os.ret(0) };
        os.mem.w32(os.a(0), a);
        os.mem.w32(os.a(1), n);
        os.ret(1)
    }),
    // Surfaces
    ("gx2", "GX2CalcSurfaceSizeAndAlignment", |os| {
        let p = os.a(0);
        calc_surface(os, p)
    }),
    ("gx2", "GX2CalcDepthBufferHiZInfo", |os| {
        os.mem.w32(os.a(1), 0x1000);
        os.mem.w32(os.a(2), 0x100)
    }),
    ("gx2", "GX2CalcColorBufferAuxInfo", |os| {
        os.mem.w32(os.a(1), 0x1000);
        os.mem.w32(os.a(2), 0x100)
    }),
    ("gx2", "GX2GetSurfaceSwizzle", |os| {
        let v = os.mem.r32(os.a(0) + 0x34) >> 8 & 7;
        os.ret(v)
    }),
    ("gx2", "GX2SetSurfaceSwizzle", |os| {
        let (p, v) = (os.a(0), os.a(1));
        let o = os.mem.r32(p + 0x34);
        os.mem.w32(p + 0x34, o & !0x700 | (v & 7) << 8)
    }),
    ("gx2", "GX2GetSurfaceMipPitch", |os| {
        let v = sf(os, os.a(0)).level(os.a(1)).l.pitch;
        os.ret(v)
    }),
    ("gx2", "GX2GetSurfaceMipSliceSize", |os| {
        let l = sf(os, os.a(0)).level(os.a(1)).l;
        os.ret(l.pitch * l.height * l.bpp / 8)
    }),
    ("gx2", "GX2CopySurface", |os| {
        let (s, sl, sd, d, dl, dd) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5));
        copy_surface(os, s, sl, sd, d, dl, dd, &[])
    }),
    ("gx2", "GX2CopySurfaceEx", |os| {
        let (s, sl, sd, d, dl, dd, n, r, p) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5), os.a(6), os.a(7), os.a(8));
        let v: Vec<_> = (0..n.min(64)).map(|i| (std::array::from_fn(|k| os.mem.r32(r + 16 * i + 4 * k as u32) as i32), std::array::from_fn(|k| os.mem.r32(p + 8 * i + 4 * k as u32) as i32))).collect();
        copy_surface(os, s, sl, sd, d, dl, dd, &v)
    }),
    ("gx2", "GX2ResolveAAColorBuffer", |os| {
        // Un seul échantillon par pixel : simple copie.
        let (s, d, dl, dd) = (os.a(0), os.a(1), os.a(2), os.a(3));
        copy_surface(os, s, 0, 0, d, dl, dd, &[])
    }),
    ("gx2", "GX2ExpandDepthBuffer", NOP),
    ("gx2", "GX2ExpandAAColorBuffer", NOP),
    ("gx2", "GX2AllocateTilingApertureEx", |os| {
        let (p, lvl, slice, h, a) = (os.a(0), os.a(1), os.a(2), os.a(4), os.a(5));
        let s = sf(os, p);
        let l = s.level(lvl);
        let n = l.l.pitch * l.l.height * l.l.bpp / 8;
        let t = super::heap::default_alloc(os, n, 256);
        let pa = s.addr(lvl);
        {
            let Os { gx, mem, .. } = os;
            gx.gpu.sync(mem, pa, l.size);
        }
        if let Some(q) = os.mem.ptr(pa, 1) {
            tile::copy(q, os.mem.room(pa), &l.l, slice, l.l.pitch, l.l.height, os.mem.bytes(t, n), false);
        }
        os.gx.apertures.push((t, p, lvl, slice));
        let k = os.gx.apertures.len() as u32;
        os.mem.w32(h, k);
        os.mem.w32(a, t)
    }),
    ("gx2", "GX2FreeTilingAperture", |os| {
        let k = os.a(0) as usize;
        let Some(&(t, p, lvl, slice)) = os.gx.apertures.get(k.wrapping_sub(1)) else { return };
        if t == 0 {
            return;
        }
        os.gx.apertures[k - 1].0 = 0;
        let s = sf(os, p);
        let l = s.level(lvl);
        let pa = s.addr(lvl);
        if let Some(q) = os.mem.ptr(pa, 1) {
            tile::copy(q, os.mem.room(pa), &l.l, slice, l.l.pitch, l.l.height, os.mem.bytes(t, l.l.pitch * l.l.height * l.l.bpp / 8), true);
        }
        os.gx.gpu.written(pa, l.size, true);
        super::heap::default_free(os, t)
    }),
    ("gx2", "GX2InitColorBufferRegs", |os| {
        let p = os.a(0);
        color_regs(os, p)
    }),
    ("gx2", "GX2InitDepthBufferRegs", |os| {
        let p = os.a(0);
        depth_regs(os, p)
    }),
    ("gx2", "GX2InitDepthBufferHiZEnable", NOP),
    ("gx2", "GX2SetColorBuffer", |os| {
        let (p, k) = (os.a(0), os.a(1) & 7);
        let r = rd(os, p + 0x88, 5);
        let b = color_base(os, p);
        regs(os, CTX + 0x40 + 4 * k, &[b]);
        regs(os, CTX + 0x60 + 4 * k, &[r[0]]);
        regs(os, CTX + 0x80 + 4 * k, &[r[2]]);
        regs(os, CTX + 0xA0 + 4 * k, &[r[1]])
    }),
    ("gx2", "GX2SetDepthBuffer", |os| {
        let p = os.a(0);
        let r = rd(os, p + 0x90, 7);
        let b = color_base(os, p);
        regs(os, CTX, &[r[0], r[1]]);
        regs(os, CTX + 0xC, &[b, r[2]])
    }),
    ("gx2", "GX2ClearColor", |os| {
        let (p, c) = (os.a(0), [fa(os, 0), fa(os, 1), fa(os, 2), fa(os, 3)]);
        clear_color(os, p, c)
    }),
    ("gx2", "GX2ClearDepthStencilEx", |os| {
        // Le flottant occupe f1 ; les entiers suivent dans r4, r5.
        let (p, z, s, f) = (os.a(0), fa(os, 0), os.a(1), os.a(2));
        clear_depth(os, p, z, s, f)
    }),
    ("gx2", "GX2ClearBuffersEx", |os| {
        let (c, d, z, s, f) = (os.a(0), os.a(1), fa(os, 4), os.a(2), os.a(3));
        let k = [fa(os, 0), fa(os, 1), fa(os, 2), fa(os, 3)];
        clear_color(os, c, k);
        clear_depth(os, d, z, s, f)
    }),
    ("gx2", "GX2SetClearDepth", |os| os.mem.w32(os.a(0) + 0x88, fa(os, 0))),
    ("gx2", "GX2SetClearStencil", |os| os.mem.w32(os.a(0) + 0x8C, os.a(1) & 0xFF)),
    ("gx2", "GX2SetClearDepthStencil", |os| {
        os.mem.w32(os.a(0) + 0x88, fa(os, 0));
        os.mem.w32(os.a(0) + 0x8C, os.a(1) & 0xFF)
    }),
    // Textures
    ("gx2", "GX2InitTextureRegs", |os| {
        let p = os.a(0);
        texture_regs(os, p)
    }),
    ("gx2", "GX2SetPixelTexture", |os| set_texture(os, 0)),
    ("gx2", "GX2SetVertexTexture", |os| set_texture(os, 0xA0)),
    ("gx2", "GX2SetGeometryTexture", |os| set_texture(os, 0x150)),
    ("gx2", "GX2SetPixelSampler", |os| set_sampler(os, 0)),
    ("gx2", "GX2SetVertexSampler", |os| set_sampler(os, 18)),
    ("gx2", "GX2SetGeometrySampler", |os| set_sampler(os, 36)),
    ("gx2", "GX2SetPixelSamplerBorderColor", |os| border(os, 0xA400)),
    ("gx2", "GX2SetVertexSamplerBorderColor", |os| border(os, 0xA600)),
    ("gx2", "GX2SetGeometrySamplerBorderColor", |os| border(os, 0xA800)),
    ("gx2", "GX2InitSampler", |os| {
        let (p, c, f) = (os.a(0), os.a(1), os.a(2));
        os.mem.w32(p, pack(&[(c, 0, 3), (c, 3, 3), (c, 6, 3), (f, 9, 3), (f, 12, 3)]));
        // LOD de 0 à 14.
        os.mem.w32(p + 4, (14 * 64) << 10);
        os.mem.w32(p + 8, 1 << 31)
    }),
    ("gx2", "GX2InitSamplerClamping", |os| {
        let p = os.a(0);
        for k in 0..3 {
            sampler_bits(os, p, 0, 3 * k, 3, os.a(1 + k as usize));
        }
    }),
    ("gx2", "GX2InitSamplerXYFilter", |os| {
        let p = os.a(0);
        sampler_bits(os, p, 0, 9, 3, os.a(1));
        sampler_bits(os, p, 0, 12, 3, os.a(2));
        sampler_bits(os, p, 0, 19, 3, os.a(3))
    }),
    ("gx2", "GX2InitSamplerZMFilter", |os| {
        let p = os.a(0);
        sampler_bits(os, p, 0, 15, 2, os.a(1));
        sampler_bits(os, p, 0, 17, 2, os.a(2))
    }),
    ("gx2", "GX2InitSamplerBorderType", |os| sampler_bits(os, os.a(0), 0, 22, 2, os.a(1))),
    ("gx2", "GX2InitSamplerDepthCompare", |os| sampler_bits(os, os.a(0), 0, 26, 3, os.a(1))),
    ("gx2", "GX2InitSamplerLOD", |os| {
        let p = os.a(0);
        let q = |v: f32| (v.clamp(0.0, 13.0) * 64.0) as u32;
        let b = (os.f(2).clamp(-32.0, 31.98) * 64.0) as i32 as u32;
        os.mem.w32(p + 4, q(os.f(0)) | q(os.f(1)) << 10 | b << 20)
    }),
    ("gx2", "GX2InitSamplerLODAdjust", NOP),
    ("gx2", "GX2InitSamplerFilterAdjust", NOP),
    ("gx2", "GX2InitSamplerRoundingMode", NOP),
    // Nuanceurs et constantes
    ("gx2", "GX2SetVertexShader", vertex_shader),
    ("gx2", "GX2SetPixelShader", pixel_shader),
    ("gx2", "GX2SetGeometryShader", geometry_shader),
    ("gx2", "GX2SetFetchShader", |os| {
        let p = os.a(0);
        let (a, n) = (os.mem.r32(p + 0xC), os.mem.r32(p + 8));
        regs(os, 0x2_8894, &[a >> 8, n.div_ceil(8)])
    }),
    ("gx2", "GX2InitFetchShaderEx", init_fetch),
    ("gx2", "GX2CalcFetchShaderSizeEx", |os| {
        let n = os.a(0);
        os.ret(fetch_size(n))
    }),
    ("gx2", "GX2SetVertexUniformReg", |os| uniform_reg(os, 0x3_1000)),
    ("gx2", "GX2SetPixelUniformReg", |os| uniform_reg(os, 0x3_0000)),
    ("gx2", "GX2SetVertexUniformBlock", |os| uniform_block(os, 0x2_8980, 0x2_8180)),
    ("gx2", "GX2SetPixelUniformBlock", |os| uniform_block(os, 0x2_8940, 0x2_8140)),
    ("gx2", "GX2SetGeometryUniformBlock", |os| uniform_block(os, 0x2_89C0, 0x2_81C0)),
    ("gx2", "GX2CalcGeometryShaderInputRingBufferSize", |os| {
        let n = os.a(0);
        os.ret(n * 4 * 1024)
    }),
    ("gx2", "GX2CalcGeometryShaderOutputRingBufferSize", |os| {
        let n = os.a(0);
        os.ret(n * 4 * 1024)
    }),
    ("gx2", "GX2SetGeometryShaderInputRingBuffer", NOP),
    ("gx2", "GX2SetGeometryShaderOutputRingBuffer", NOP),
    ("gx2", "GX2GetPixelShaderGPRs", |os| {
        let v = os.mem.r32(os.a(0)) & 0xFF;
        os.ret(v)
    }),
    ("gx2", "GX2GetVertexShaderGPRs", |os| {
        let v = os.mem.r32(os.a(0)) & 0xFF;
        os.ret(v)
    }),
    // Dessin
    ("gx2", "GX2SetAttribBuffer", |os| {
        let (i, n, s, p) = (os.a(0), os.a(1), os.a(2), os.a(3));
        attrib(os, i, n, s, p)
    }),
    ("gx2", "GX2DrawEx", |os| {
        let (m, n, o, i) = (os.a(0), os.a(1), os.a(2), os.a(3));
        draw(os, m, n, None, o, i)
    }),
    ("gx2", "GX2DrawEx2", |os| {
        let (m, n, o, i) = (os.a(0), os.a(1), os.a(2), os.a(3));
        draw(os, m, n, None, o, i)
    }),
    ("gx2", "GX2DrawIndexedEx", |os| {
        let (m, n, t, p, o, i) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5));
        draw(os, m, n, Some((t, p)), o, i)
    }),
    ("gx2", "GX2DrawIndexedEx2", |os| {
        let (m, n, t, p, o, i) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5));
        draw(os, m, n, Some((t, p)), o, i)
    }),
    ("gx2", "GX2DrawIndexedImmediateEx", |os| {
        let (m, n, t, p, o, i) = (os.a(0), os.a(1), os.a(2), os.a(3), os.a(4), os.a(5));
        draw(os, m, n, Some((t, p)), o, i)
    }),
    ("gx2", "GX2SetPrimitiveRestartIndex", |os| {
        let v = os.a(0);
        regs(os, CTX + 0x40C, &[v]);
        regs(os, CTX + 0xA94, &[1])
    }),
    // Registres
    ("gx2", "GX2SetViewport", |os| {
        let v = viewport_regs(os);
        put_viewport(os, &v)
    }),
    ("gx2", "GX2InitViewportReg", |os| {
        let (p, v) = (os.a(0), viewport_regs(os));
        for (i, x) in v.into_iter().enumerate() {
            os.mem.w32(p + 4 * i as u32, x);
        }
    }),
    ("gx2", "GX2SetViewportReg", |os| {
        let v = rd(os, os.a(0), 12);
        put_viewport(os, &v)
    }),
    ("gx2", "GX2SetScissor", |os| {
        let v = scissor_regs(os, 0);
        regs(os, CTX + 0x240, &v)
    }),
    ("gx2", "GX2InitScissorReg", |os| {
        let (p, v) = (os.a(0), scissor_regs(os, 1));
        os.mem.w32(p, v[0]);
        os.mem.w32(p + 4, v[1])
    }),
    ("gx2", "GX2SetScissorReg", copy_reg!(CTX + 0x240, 2)),
    ("gx2", "GX2SetDepthOnlyControl", |os| {
        let (t, w, f) = (os.a(0), os.a(1), os.a(2));
        regs(os, CTX + 0x800, &[pack(&[(t, 1, 1), (w, 2, 1), (f, 4, 3)])])
    }),
    ("gx2", "GX2SetDepthStencilControl", |os| {
        let v = depth_control(os, 0);
        regs(os, CTX + 0x800, &[v])
    }),
    ("gx2", "GX2InitDepthStencilControlReg", |os| os.mem.w32(os.a(0), depth_control(os, 1))),
    ("gx2", "GX2SetDepthStencilControlReg", copy_reg!(CTX + 0x800, 1)),
    ("gx2", "GX2SetStencilMask", |os| {
        let v = stencil_mask(os, 0);
        regs(os, CTX + 0x430, &v)
    }),
    ("gx2", "GX2InitStencilMaskReg", |os| {
        let (p, v) = (os.a(0), stencil_mask(os, 1));
        os.mem.w32(p, v[0]);
        os.mem.w32(p + 4, v[1])
    }),
    ("gx2", "GX2SetStencilMaskReg", copy_reg!(CTX + 0x430, 2)),
    ("gx2", "GX2SetColorControl", |os| {
        let v = color_control(os, 0);
        regs(os, CTX + 0x808, &[v])
    }),
    ("gx2", "GX2InitColorControlReg", |os| os.mem.w32(os.a(0), color_control(os, 1))),
    ("gx2", "GX2SetColorControlReg", copy_reg!(CTX + 0x808, 1)),
    ("gx2", "GX2SetBlendControl", |os| {
        let (k, v) = (os.a(0) & 7, blend_control(os, 1));
        regs(os, CTX + 0x780 + 4 * k, &[v])
    }),
    ("gx2", "GX2InitBlendControlReg", |os| {
        os.mem.w32(os.a(0), os.a(1));
        os.mem.w32(os.a(0) + 4, blend_control(os, 2))
    }),
    ("gx2", "GX2SetBlendControlReg", |os| {
        let v = rd(os, os.a(0), 2);
        regs(os, CTX + 0x780 + 4 * (v[0] & 7), &[v[1]])
    }),
    ("gx2", "GX2SetBlendConstantColor", |os| {
        let v = [fa(os, 0), fa(os, 1), fa(os, 2), fa(os, 3)];
        regs(os, CTX + 0x414, &v)
    }),
    ("gx2", "GX2InitBlendConstantColorReg", |os| {
        for i in 0..4 {
            os.mem.w32(os.a(0) + 4 * i, fa(os, i as usize));
        }
    }),
    ("gx2", "GX2SetBlendConstantColorReg", copy_reg!(CTX + 0x414, 4)),
    ("gx2", "GX2SetAlphaTest", |os| {
        let (e, f, r) = (os.a(0), os.a(1), fa(os, 0));
        regs(os, CTX + 0x410, &[f & 7 | (e & 1) << 3]);
        regs(os, CTX + 0x438, &[r])
    }),
    ("gx2", "GX2InitAlphaTestReg", |os| {
        os.mem.w32(os.a(0), os.a(2) & 7 | (os.a(1) & 1) << 3);
        os.mem.w32(os.a(0) + 4, fa(os, 0))
    }),
    ("gx2", "GX2SetAlphaTestReg", |os| {
        let v = rd(os, os.a(0), 2);
        regs(os, CTX + 0x410, &v[..1]);
        regs(os, CTX + 0x438, &v[1..])
    }),
    ("gx2", "GX2SetAlphaToMask", NOP),
    ("gx2", "GX2SetAAMask", NOP),
    ("gx2", "GX2SetTargetChannelMasks", |os| {
        let v = target_masks(os, 0);
        regs(os, CTX + 0x238, &[v])
    }),
    ("gx2", "GX2InitTargetChannelMaskReg", |os| os.mem.w32(os.a(0), target_masks(os, 1))),
    ("gx2", "GX2SetTargetChannelMasksReg", copy_reg!(CTX + 0x238, 1)),
    ("gx2", "GX2SetCullOnlyControl", |os| {
        let (f, a, b) = (os.a(0), os.a(1), os.a(2));
        regs(os, CTX + 0x814, &[pack(&[(a, 0, 1), (b, 1, 1), (f, 2, 1)])])
    }),
    ("gx2", "GX2SetPolygonControl", |os| {
        let v = polygon_control(os, 0);
        regs(os, CTX + 0x814, &[v])
    }),
    ("gx2", "GX2InitPolygonControlReg", |os| os.mem.w32(os.a(0), polygon_control(os, 1))),
    ("gx2", "GX2SetPolygonControlReg", copy_reg!(CTX + 0x814, 1)),
    ("gx2", "GX2SetPolygonOffset", |os| {
        let v = polygon_offset(os);
        regs(os, CTX + 0xE00, &v[..4]);
        regs(os, CTX + 0xDFC, &v[4..])
    }),
    ("gx2", "GX2InitPolygonOffsetReg", |os| {
        for (i, v) in polygon_offset(os).into_iter().enumerate() {
            os.mem.w32(os.a(0) + 4 * i as u32, v);
        }
    }),
    ("gx2", "GX2SetPolygonOffsetReg", |os| {
        let v = rd(os, os.a(0), 5);
        regs(os, CTX + 0xE00, &v[..4]);
        regs(os, CTX + 0xDFC, &v[4..])
    }),
    ("gx2", "GX2SetRasterizerClipControl", |os| {
        let (r, z) = (os.a(0), os.a(1));
        regs(os, CTX + 0x810, &[((r == 0) as u32) << 22 | ((z == 0) as u32) << 26 | ((z == 0) as u32) << 27])
    }),
    ("gx2", "GX2SetRasterizerClipControlEx", |os| {
        let (r, z, h) = (os.a(0), os.a(1), os.a(2));
        regs(os, CTX + 0x810, &[((r == 0) as u32) << 22 | ((z == 0) as u32) << 26 | ((z == 0) as u32) << 27 | ((h != 0) as u32) << 19])
    }),
    ("gx2", "GX2SetPointSize", |os| {
        let v = point_size(os);
        regs(os, CTX + 0xA00, &[v])
    }),
    ("gx2", "GX2InitPointSizeReg", |os| os.mem.w32(os.a(0), point_size(os))),
    ("gx2", "GX2SetPointSizeReg", copy_reg!(CTX + 0xA00, 1)),
    ("gx2", "GX2SetPointLimits", NOP),
    ("gx2", "GX2SetLineWidth", |os| {
        let v = (os.f(0) * 8.0) as u32;
        regs(os, CTX + 0xA08, &[v])
    }),
    ("gx2", "GX2InitLineWidthReg", |os| os.mem.w32(os.a(0), (os.f(0) * 8.0) as u32)),
    ("gx2", "GX2SetLineWidthReg", copy_reg!(CTX + 0xA08, 1)),
    ("gx2", "GX2SetTessellation", NOP),
    ("gx2", "GX2SetStreamOutEnable", |os| {
        if os.a(0) != 0 {
            os.warn("sortie de flux non gérée")
        }
    }),
    // Requêtes : tout est visible
    ("gx2", "GX2QueryBegin", NOP),
    ("gx2", "GX2QueryEnd", NOP),
    ("gx2", "GX2QueryGetOcclusionResult", |os| {
        os.mem.w64(os.a(1), 1000);
        os.ret(1)
    }),
    ("gx2", "GX2QueryBeginConditionalRender", NOP),
    ("gx2", "GX2QueryEndConditionalRender", NOP),
    ("gx2", "GX2SampleTopGPUCycle", |os| {
        let t = os.tb();
        os.mem.w64(os.a(0), t)
    }),
    ("gx2", "GX2SampleBottomGPUCycle", |os| {
        let t = os.tb();
        os.mem.w64(os.a(0), t)
    }),
    ("gx2", "GX2GPUTimeToCPUTime", |os| {
        let t = os.a64(0);
        os.ret64(t)
    }),
    ("gx2", "GX2DebugTagUserString", NOP),
    // GX2R
    ("gx2", "GX2RSetAllocator", |os| os.gx.alloc = (os.a(0), os.a(1))),
    ("gx2", "GX2RCreateBuffer", |os| {
        let p = os.a(0);
        let (f, s, n, _) = buf(os, 0);
        os.ret(1);
        gx2r_alloc(os, f, (s * n).next_multiple_of(64), 256, move |os, a| {
            os.mem.w32(p + 12, a);
            os.mem.w32(p, f | ALLOCATED);
            os.ret((a != 0) as u32)
        })
    }),
    ("gx2", "GX2RCreateBufferUserMemory", |os| {
        let p = os.a(0);
        os.mem.w32(p, os.mem.r32(p) & !ALLOCATED);
        os.mem.w32(p + 12, os.a(1));
        os.ret(1)
    }),
    ("gx2", "GX2RDestroyBufferEx", |os| {
        let (f, _, _, a) = buf(os, 0);
        os.mem.w32(os.a(0) + 12, 0);
        if f & ALLOCATED != 0 {
            gx2r_free(os, f, a)
        }
    }),
    ("gx2", "GX2RBufferExists", |os| {
        let v = os.a(0) != 0 && buf(os, 0).3 != 0;
        os.ret(v as u32)
    }),
    ("gx2", "GX2RGetBufferAllocationSize", |os| {
        let b = buf(os, 0);
        os.ret((b.1 * b.2).next_multiple_of(64))
    }),
    ("gx2", "GX2RGetBufferAlignment", |os| os.ret(256)),
    ("gx2", "GX2RLockBufferEx", |os| {
        let a = buf(os, 0).3;
        os.ret(a)
    }),
    ("gx2", "GX2RUnlockBufferEx", |os| {
        let b = buf(os, 0);
        invalidate(os, b.3, b.1 * b.2)
    }),
    ("gx2", "GX2RInvalidateBuffer", |os| {
        let b = buf(os, 0);
        invalidate(os, b.3, b.1 * b.2)
    }),
    ("gx2", "GX2RSetBufferName", NOP),
    ("gx2", "GX2RSetAttributeBuffer", |os| {
        let (b, i, s, o) = (buf(os, 0), os.a(1), os.a(2), os.a(3));
        attrib(os, i, (b.1 * b.2).saturating_sub(o), s, b.3 + o)
    }),
    ("gx2", "GX2RSetVertexUniformBlock", |os| {
        let (b, i, o) = (buf(os, 0), os.a(1), os.a(2));
        put_block(os, 0x2_8980, 0x2_8180, i, (b.1 * b.2).saturating_sub(o), b.3 + o)
    }),
    ("gx2", "GX2RSetPixelUniformBlock", |os| {
        let (b, i, o) = (buf(os, 0), os.a(1), os.a(2));
        put_block(os, 0x2_8940, 0x2_8140, i, (b.1 * b.2).saturating_sub(o), b.3 + o)
    }),
    ("gx2", "GX2RSetGeometryUniformBlock", |os| {
        let (b, i, o) = (buf(os, 0), os.a(1), os.a(2));
        put_block(os, 0x2_89C0, 0x2_81C0, i, (b.1 * b.2).saturating_sub(o), b.3 + o)
    }),
    ("gx2", "GX2RDrawIndexed", |os| {
        // (primitive, tampon, type, nombre, premier indice, premier sommet, instances)
        let (m, b, t, n, f, o, i) = (os.a(0), buf(os, 1), os.a(2), os.a(3), os.a(4), os.a(5), os.a(6));
        draw(os, m, n, Some((t, b.3 + f * b.1)), o, i)
    }),
    ("gx2", "GX2RCreateSurface", |os| {
        let (p, f) = (os.a(0), os.a(1));
        os.mem.w32(p + 0x1C, f | ALLOCATED);
        calc_surface(os, p);
        let (n, m, al) = (os.mem.r32(p + 0x20), os.mem.r32(p + 0x28), os.mem.r32(p + 0x38));
        let off = n.next_multiple_of(al.max(1));
        os.ret(1);
        gx2r_alloc(os, f, off + m, al, move |os, a| {
            os.mem.w32(p + 0x24, a);
            os.mem.w32(p + 0x2C, if m != 0 { a + off } else { 0 });
            os.ret((a != 0) as u32)
        })
    }),
    ("gx2", "GX2RCreateSurfaceUserMemory", |os| {
        let (p, a, m, f) = (os.a(0), os.a(1), os.a(2), os.a(3));
        os.mem.w32(p + 0x1C, f & !ALLOCATED);
        calc_surface(os, p);
        os.mem.w32(p + 0x24, a);
        os.mem.w32(p + 0x2C, m);
        os.ret(1)
    }),
    ("gx2", "GX2RDestroySurfaceEx", |os| {
        let p = os.a(0);
        let (f, a, n) = (os.mem.r32(p + 0x1C), os.mem.r32(p + 0x24), os.mem.r32(p + 0x20));
        os.mem.w32(p + 0x24, 0);
        os.gx.gpu.written(a, n, true);
        if f & ALLOCATED != 0 {
            gx2r_free(os, f, a)
        }
    }),
    ("gx2", "GX2RSurfaceExists", |os| {
        let v = os.mem.r32(os.a(0) + 0x24) != 0;
        os.ret(v as u32)
    }),
    ("gx2", "GX2RLockSurfaceEx", |os| {
        let (p, l) = (os.a(0), os.a(1));
        let a = sf(os, p).addr(l);
        let n = sf(os, p).level(l).size;
        let Os { gx, mem, .. } = os;
        gx.gpu.sync(mem, a, n);
        os.ret(a)
    }),
    ("gx2", "GX2RUnlockSurfaceEx", |os| {
        let (p, l) = (os.a(0), os.a(1));
        let s = sf(os, p);
        let (a, n) = (s.addr(l), s.level(l).size);
        os.gx.gpu.written(a, n, true)
    }),
    ("gx2", "GX2RInvalidateSurface", |os| {
        let (p, l) = (os.a(0), os.a(1));
        let s = sf(os, p);
        let (a, n) = (s.addr(l), s.level(l).size);
        invalidate(os, a, n)
    }),
    ("gx2", "GX2RIsUserMemory", |os| {
        let v = os.a(0) >> 29 & 1 ^ 1;
        os.ret(v)
    }),
    ("gx2", "GX2RIsGX2RResource", |os| {
        let v = os.a(0) >> 30 & 1;
        os.ret(v)
    }),
];
#[allow(unused)]
fn unused(s: &Sf) -> (u32, u32) {
    (s.p, s.aa)
}
