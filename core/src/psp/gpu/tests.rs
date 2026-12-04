//! Scènes au hasard exécutées par le dessin logiciel et par le processeur graphique, mémoire vidéo comparée
//! en entier (images et profondeur), ainsi que les valeurs lues par le programme en cours de scène.
//!
//! Tolérances, par famille (voir chaque essai) :
//! - couleurs unies, textures au plus proche lues au centre des texels, tests, stencil, masques, effacements,
//!   lignes et points, copies de blocs, accès du programme : aucune différence admise ;
//! - mélange : exact quand la source pèse (terme de la source non nul) ; sinon l'arrondi du matériel (au plus
//!   proche) remplace les deux troncatures du dessin logiciel : écart de 1 ;
//! - dégradés, brouillard, textures sur des triangles quelconques : interpolation en flottants 32 bits contre
//!   plans en 64 bits et pas fixes : écart de 1 par composante (plus, rarement, un texel voisin à la frontière) ;
//! - bilinéaire : poids sur 8 bits du matériel contre 4 bits ; profondeur des triangles inclinés : écart de 1 ;
//! - images en 16 bits avec mélange : la couleur garde ici 8 bits (ni tramage ni troncature après le mélange).
use super::*;
use crate::psp::cpu::{Mem, RAM_BASE, VRAM_BASE};
use crate::psp::ge::list::List;
use crate::psp::ge::{Ge, Stop};

pub(super) struct Rng(pub u64);
impl Rng {
    pub fn u(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = self.0 ^ self.0 >> 33;
        (x.wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32) as u32
    }
    pub fn n(&mut self, n: u32) -> u32 {
        self.u() % n.max(1)
    }
    pub fn f(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.u() >> 8) as f32 / (1 << 24) as f32
    }
    pub fn p(&mut self, percent: u32) -> bool {
        self.n(100) < percent
    }
    pub fn of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.n(v.len() as u32) as usize]
    }
}

/// Une machine réduite au GE : mémoire, listes, dessinateur.
pub(super) struct Rig {
    _ram: Vec<u8>,
    _vram: Vec<u8>,
    _scr: Vec<u8>,
    pub mem: Mem,
    /// Accès du programme (surveillé quand le processeur graphique dessine).
    pub cpu: Mem,
    pub ge: Ge,
}

impl Rig {
    /// `gpu` : réglages du processeur graphique (None : dessin logiciel). None si aucun processeur graphique.
    pub fn new(gpu: Option<&Opts>, k: u32) -> Option<Rig> {
        let mut ram = vec![0u8; 0x0200_0000 + 64];
        let mut vram = vec![0u8; 0x20_0000 + 64];
        let mut scr = vec![0u8; 0x4000 + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: vram.as_mut_ptr(), scratch: scr.as_mut_ptr(), ram_size: 0x0200_0000, pad: 0, watch: std::ptr::null() };
        let mut ge = Ge::new(mem);
        let mut cpu = mem;
        if let Some(o) = gpu {
            let mut g = Gpu::new(mem, None, o).ok()?;
            g.set_scale(k);
            cpu.watch = g.watch_ptr();
            ge.r.virt = true;
            ge.gpu = Some(g);
        }
        Some(Rig { _ram: ram, _vram: vram, _scr: scr, mem, cpu, ge })
    }
    pub fn list(&mut self, words: &[u32]) {
        let at = RAM_BASE + 0x10_0000;
        for (i, w) in words.iter().enumerate() {
            self.mem.w32(at + 4 * i as u32, *w);
        }
        self.mem.w32(at + 4 * words.len() as u32, 0x0F00_0000);
        self.mem.w32(at + 4 * words.len() as u32 + 4, 0x0C00_0000);
        let mut l = List { used: true, pc: at, ..Default::default() };
        self.ge.tex.epoch += 1;
        assert_eq!(self.ge.run(&mut l), Stop::Finish);
        self.ge.flush();
    }
    pub fn sync(&mut self) {
        self.ge.flush();
        if let Some(g) = self.ge.gpu.as_mut() {
            g.sync_all();
        }
    }
}

#[derive(Clone)]
pub(super) enum Step {
    List(Vec<u32>),
    /// Écriture du programme en mémoire vidéo.
    Poke(u32, Vec<u8>),
    /// De même par mots de 1, 2 ou 4 octets (écritures pures : `w8`, `w16`, `w32`).
    Store(u32, u32, Vec<u8>),
    /// Lecture du programme : les octets lus sont comparés.
    Peek(u32, u32),
}

pub(super) const FB: u32 = 0;
pub(super) const ZB: u32 = 0x11_0000;
pub(super) const RT: u32 = 0x15_4000;
pub(super) const TEX: u32 = RAM_BASE + 0x40_0000;
pub(super) const CLUT: u32 = RAM_BASE + 0x30_0000;
pub(super) const VTX: u32 = RAM_BASE + 0x20_0000;

/// Ce que fait varier une famille de scènes.
#[derive(Clone, Copy, Default)]
pub(super) struct Fam {
    pub fmt: Option<u32>,
    /// 0 sans texture, 1 rectangles lus au centre des texels (au plus proche), 2 quelconque.
    pub tex: u8,
    pub linear: bool,
    pub mips: bool,
    pub blend: u8,
    pub tests: bool,
    pub stencil: bool,
    pub masks: bool,
    pub logic: bool,
    pub dither: bool,
    pub fog: bool,
    pub depth: bool,
    pub persp: bool,
    pub gouraud: bool,
    pub clear: bool,
    pub lines: bool,
    pub rtt: bool,
    pub xfer: bool,
    pub cpu: bool,
    /// Triangles (sinon rectangles seulement).
    pub tris: bool,
    pub flat_z: bool,
    /// Réglages choisis parmi ceux que le processeur graphique fait lui-même (peu de repli logiciel).
    pub hw: bool,
}

pub(super) struct Make<'a> {
    pub r: &'a mut Rng,
    pub w: Vec<u32>,
    pub steps: Vec<Step>,
    pub blobs: Vec<(u32, Vec<u8>)>,
    vat: u32,
    fmt: u32,
    pub tw: u32,
    pub th: u32,
    through: bool,
    textured: bool,
    target: (u32, u32, u32, u32, u32),
}

fn f24(v: f32) -> u32 {
    v.to_bits() >> 8
}

impl<'a> Make<'a> {
    pub fn new(r: &'a mut Rng) -> Make<'a> {
        Make { r, w: Vec::new(), steps: Vec::new(), blobs: Vec::new(), vat: VTX, fmt: 3, tw: 1, th: 1, through: true, textured: false, target: (0, 0, 0, 0, 0) }
    }
    pub fn c(&mut self, cmd: u32, v: u32) {
        self.w.push(cmd << 24 | v & 0xFF_FFFF);
    }
    pub fn end_list(&mut self) {
        if !self.w.is_empty() {
            let w = std::mem::take(&mut self.w);
            self.steps.push(Step::List(w));
        }
    }
    /// Cible du dessin : image (adresse dans la mémoire vidéo, pas, format) et taille visible.
    pub fn target(&mut self, addr: u32, stride: u32, fmt: u32, w: u32, h: u32) {
        self.c(0x9C, addr);
        self.c(0x9D, stride | 0x04 << 16);
        self.c(0xD2, fmt);
        self.c(0x9E, ZB);
        self.c(0x9F, 512 | 0x04 << 16);
        self.c(0xD4, 0);
        self.c(0xD5, (w - 1) | (h - 1) << 10);
        self.fmt = fmt;
        self.target = (addr, stride, fmt, w, h);
    }
    pub fn setup(&mut self, fmt: u32) {
        self.target(FB, 512, fmt, 480, 272);
        for (c, v) in [(0x42, 240.0), (0x43, -136.0), (0x44, 32767.0), (0x45, 2048.0 + 240.0), (0x46, 2048.0 + 136.0), (0x47, 32768.0), (0x48, 1.0), (0x49, 1.0), (0x4A, 0.0), (0x4B, 0.0)] {
            self.c(c, f24(v));
        }
        self.c(0x4C, 2048 * 16);
        self.c(0x4D, 2048 * 16);
        // Matrices unité ; la projection est refaite par `proj`.
        for (idx, data, n) in [(0x3A, 0x3B, 3), (0x3C, 0x3D, 3)] {
            self.c(idx, 0);
            for i in 0..12 {
                self.c(data, f24(if i < 9 && i % 4 == 0 && i / 3 < n { 1.0 } else { 0.0 }));
            }
        }
        self.proj(0.0);
        self.c(0xD6, 0);
        self.c(0xD7, 65535);
        self.c(0xE7, 0);
        self.c(0x1C, 1);
    }
    /// Projection : w = 1 + p·z.
    pub fn proj(&mut self, p: f32) {
        self.c(0x3E, 0);
        for i in 0..16 {
            let v = match i {
                0 | 5 | 10 | 15 => 1.0,
                11 => p,
                _ => 0.0,
            };
            self.c(0x3F, f24(v));
        }
    }
    /// Texture au hasard (tout octet convient à tout format) ; rend sa taille.
    pub fn texture(&mut self, k: &Fam) {
        let r = &mut *self.r;
        let fmt = if k.tex == 1 && r.p(30) { r.of(&[3, 3, 0, 1, 2]) } else { r.n(11) };
        let (lw, lh) = (r.n(6) + 1, r.n(6) + 1);
        let (w, h) = (1u32 << lw, 1u32 << lh);
        let levels = if k.mips && fmt < 8 && r.p(60) { (lw.min(lh)).min(3) + 1 } else { 1 };
        let swizzle = fmt < 8 && r.p(30);
        let mut at = TEX + r.n(4) * 0x4_0000;
        self.c(0xC2, swizzle as u32 | (levels - 1) << 16);
        self.c(0xC3, fmt);
        for i in 0..levels {
            let (w, h) = ((w >> i).max(1), (h >> i).max(1));
            let stride = w.max(if swizzle { 16 } else { 1 });
            let bytes = (stride * h.max(8) * 4 + 256) as usize;
            let seed = self.r.u();
            let mut d = vec![0u8; bytes];
            let mut x = seed | 1;
            for b in d.iter_mut() {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *b = (x >> 11) as u8;
            }
            // Zones unies : des textures qui ressemblent à des images (grands aplats, bords nets).
            if self.r.p(50) {
                let step = (self.r.n(4) + 1) * 16;
                for (j, c) in d.chunks_mut(step as usize).enumerate() {
                    let v = c[0];
                    if j % 3 != 0 {
                        c.fill(v);
                    }
                }
            }
            self.blobs.push((at, d));
            self.c(0xA0 + i, at & 0xFF_FFFF);
            self.c(0xA8 + i, stride | (at >> 24) << 16);
            self.c(0xB8 + i, lw.saturating_sub(i) | lh.saturating_sub(i) << 8);
            at += bytes as u32 + 64 & !15;
        }
        if (4..=7).contains(&fmt) {
            let seed = self.r.u();
            let mut d = vec![0u8; 1024];
            let mut x = seed | 1;
            for b in d.iter_mut() {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *b = (x >> 9) as u8;
            }
            let at = CLUT + self.r.n(4) * 0x1000;
            self.blobs.push((at, d));
            self.c(0xB0, at & 0xFF_FFFF);
            self.c(0xB1, (at >> 24) << 16);
            let r = &mut *self.r;
            let pf = r.n(4);
            let mode = pf | r.n(4) << 2 | r.of(&[0xFF, 0xFF, 0x0F, 0x3F]) << 8 | if r.p(20) { r.n(4) << 16 } else { 0 };
            self.c(0xC5, mode);
            self.c(0xC4, if pf == 3 { 32 } else { 16 });
        }
        self.c(0xCB, 0);
        self.c(0x1E, 1);
        self.tw = w;
        self.th = h;
        self.textured = true;
        let r = &mut *self.r;
        let lin = k.linear && r.p(60);
        let (min, mag) = (lin && r.p(80), lin && r.p(80));
        let mip = if levels > 1 { r.of(&[0, 4, 6, 6]) } else { 0 };
        let v = [min as u32 | mip | (mag as u32) << 8, r.n(2) | r.n(2) << 8, r.of(&[0, 0, 1, 1]) | (r.n(96) as i8 as u8 as u32) << 16, r.n(5) | r.n(2) << 8 | (r.p(30) as u32) << 16, r.u() & 0xFF_FFFF];
        for (i, c) in [0xC6, 0xC7, 0xC8, 0xC9, 0xCA].into_iter().enumerate() {
            self.c(c, v[i]);
        }
    }
    /// Réglages au hasard de la famille.
    pub fn state(&mut self, k: &Fam) {
        let fmt = self.fmt;
        if k.tex != 0 && self.r.p(40) {
            self.texture(k);
        } else if self.r.p(25) {
            self.c(0x1E, 0);
            self.textured = false;
        }
        let r = &mut *self.r;
        let mut c = |a: u32, v: u32| self.w.push(a << 24 | v & 0xFF_FFFF);
        if k.blend != 0 && r.p(60) {
            let on = r.p(80);
            c(0x21, on as u32);
            // Facteurs : 2 = tous (dont ceux tirés de l'alpha de l'image et les équations rares).
            let f: &[u32] = if k.blend == 2 { &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10] } else { &[0, 1, 2, 3, 6, 7, 10, 10] };
            let eq = if k.blend == 2 { r.of(&[0, 0, 0, 1, 2, 3, 4, 5, 6]) } else { r.of(&[0, 0, 0, 1, 2, 3, 4]) };
            c(0xDF, r.of(f) | r.of(f) << 4 | eq << 8);
            c(0xE0, if r.p(30) { r.of(&[0, 0xFF_FFFF, 0x80_8080]) } else { r.u() });
            c(0xE1, if r.p(30) { r.of(&[0, 0xFF_FFFF, 0x80_8080]) } else { r.u() });
        }
        if k.tests && r.p(50) {
            c(0x22, r.p(60) as u32);
            let (x, y) = (r.u() & 255, r.u() & 255);
            c(0xDB, r.n(8) | r.of(&[0, 1, 0x80, 0xFF, x]) << 8 | r.of(&[0xFF, 0xFF, 0xF0, y]) << 16);
            c(0x27, r.p(30) as u32);
            c(0xD8, r.n(4));
            c(0xD9, if r.p(50) { 0 } else { r.u() });
            let x = r.u();
            c(0xDA, r.of(&[0xFF_FFFF, 0xFF_FFFF, 0xF0_F0F0, 0, x]));
        }
        if k.stencil && r.p(60) {
            c(0x24, r.p(75) as u32);
            let (x, y) = (r.u() & 255, r.u() & 255);
            if k.hw {
                // Références que tous les formats gardent, opérations surtout à la réussite.
                c(0xDC, r.of(&[1, 1, 1, 2, 3, 4, 5, 6, 7, 0]) | r.of(&[0, 0xFF, 0xFF]) << 8 | r.of(&[0xFF, 0xFF, 0xFF, 0x80, y]) << 16);
                let op = |r: &mut Rng| r.of(&[0, 1, 2, 2, 3]);
                let keep = |r: &mut Rng| if r.p(85) { 0 } else { r.of(&[1, 2, 3]) };
                c(0xDD, keep(r) | keep(r) << 8 | op(r) << 16);
            } else {
                c(0xDC, r.n(8) | r.of(&[0, 1, 0x80, 0xFF, 0x7F, 0x88, x]) << 8 | r.of(&[0xFF, 0xFF, 0xFF, 0xF0, 0x80, y]) << 16);
                let op = |r: &mut Rng| r.of(&[0, 0, 1, 2, 2, 3, 4, 5]);
                c(0xDD, op(r) | op(r) << 8 | op(r) << 16);
            }
        }
        if k.masks && r.p(40) {
            let hw = k.hw;
            let m = |r: &mut Rng| if hw { r.of(&[0, 0, 0, 0xFF]) } else { r.of(&[0, 0, 0, 0xFF, 0xFF, 0x0F, 0x80]) };
            c(0xE8, m(r) | m(r) << 8 | m(r) << 16);
            c(0xE9, if fmt == 0 { 0 } else { m(r) });
        }
        if k.logic && r.p(50) {
            c(0x28, r.p(70) as u32);
            c(0xE6, if k.hw { r.of(&[0, 3, 3, 5, 10, 12, 15]) } else { r.n(16) });
        }
        if k.dither && r.p(50) {
            c(0x20, r.p(70) as u32);
            for i in 0..4 {
                c(0xE2 + i, r.u() & 0xFFFF);
            }
        }
        if k.fog && r.p(50) {
            c(0x1F, r.p(70) as u32);
            c(0xCD, f24(r.f(-0.5, 1.5)));
            c(0xCE, f24(r.f(0.3, 2.0)));
            c(0xCF, r.u());
        }
        if k.depth && r.p(60) {
            c(0x23, r.p(70) as u32);
            c(0xDE, r.n(8));
            c(0xE7, r.p(30) as u32);
            if r.p(15) {
                c(0xD6, r.n(20000));
                c(0xD7, 65535 - r.n(20000));
            }
        }
        if r.p(15) {
            let (tw, th) = (self.target.3, self.target.4);
            let (x, y) = (r.n(tw), r.n(th));
            c(0xD4, x | y << 10);
            c(0xD5, (x + r.n(tw - x)) | (y + r.n(th - y)) << 10);
        } else if r.p(20) {
            c(0xD4, 0);
            c(0xD5, (self.target.3 - 1) | (self.target.4 - 1) << 10);
        }
        c(0x50, (k.gouraud && r.p(70)) as u32);
        if k.clear && r.p(25) {
            c(0xD3, 1 | r.n(8) << 8);
        } else {
            c(0xD3, 0);
        }
    }
    /// Sommets : (x, y, z, u, v, couleur). Mode direct ou transformé selon `self.through`.
    fn verts(&mut self, v: &[(f32, f32, f32, f32, f32, u32)]) {
        let mut d = Vec::new();
        for &(x, y, z, u, w, c) in v {
            for f in [u, w] {
                d.extend_from_slice(&f.to_le_bytes());
            }
            d.extend_from_slice(&c.to_le_bytes());
            for f in [x, y, z] {
                d.extend_from_slice(&f.to_le_bytes());
            }
        }
        let at = self.vat;
        self.vat += d.len() as u32 + 16 & !15;
        self.blobs.push((at, d));
        self.c(0x12, 3 | 7 << 2 | 3 << 7 | (self.through as u32) << 23);
        self.c(0x10, (at >> 24) << 16);
        self.c(0x01, at & 0xFF_FFFF);
    }
    /// Effacement de toute l'image (un rectangle, ou deux côte à côte), drapeaux au hasard.
    pub fn full_clear(&mut self) {
        let (tw, th) = (self.target.3 as f32, self.target.4 as f32);
        let flags = self.r.of(&[7, 7, 7, 3, 1, 5, 6]);
        self.c(0xD3, 1 | flags << 8);
        self.c(0xD4, 0);
        self.c(0xD5, (self.target.3 - 1) | (self.target.4 - 1) << 10);
        let (col, z) = (self.r.u(), self.r.f(0.0, 65535.0).floor());
        let cut = if self.r.p(40) { (self.r.n(self.target.3 - 2) + 1) as f32 } else { tw };
        let mut v = vec![(0.0, 0.0, z, 0.0, 0.0, col), (cut, th, z, 0.0, 0.0, col)];
        if cut < tw {
            v.extend_from_slice(&[(cut, 0.0, z, 0.0, 0.0, col), (tw, th, z, 0.0, 0.0, col)]);
        }
        let was = std::mem::replace(&mut self.through, true);
        self.verts(&v);
        self.c(0x04, v.len() as u32 | 6 << 16);
        self.through = was;
        self.c(0xD3, 0);
    }
    /// Primitives au hasard de la famille.
    pub fn prims(&mut self, k: &Fam) {
        let (tw, th) = (self.target.3 as f32, self.target.4 as f32);
        let persp = k.persp && self.r.p(60);
        self.through = !persp && !(k.fog && self.r.p(70));
        if !self.through {
            let p = if persp { self.r.of(&[0.3, 0.5]) } else { 0.0 };
            self.proj(p);
        }
        let n = self.r.n(4) + 1;
        let (txw, txh) = (self.tw as f32, self.th as f32);
        for _ in 0..n {
            let r = &mut *self.r;
            let kind = if k.lines && r.p(40) { r.of(&[0, 1, 2]) } else if k.tris && r.p(60) { r.of(&[3, 4, 5]) } else { 6 };
            let count = match kind {
                0 => r.n(6) + 1,
                1 => 2 * (r.n(3) + 1),
                2 => r.n(4) + 2,
                3 => 3 * (r.n(3) + 1),
                4 | 5 => r.n(4) + 3,
                _ => 2 * (r.n(2) + 1),
            };
            let zc = r.f(0.0, 65535.0).floor();
            let mut v = Vec::new();
            // Rectangles lus au centre des texels : coins entiers, texels à l'échelle 1 ou 2.
            let exact = k.tex == 1 && kind == 6;
            for i in 0..count {
                let col = if r.p(15) { r.of(&[0xFFFF_FFFF, 0xFF00_0000, 0x80FF_FFFF, 0]) } else { r.u() };
                if self.through {
                    let (mut x, mut y) = if r.p(60) { (r.f(-20.0, tw + 20.0), r.f(-20.0, th + 20.0)) } else { ((r.n(tw as u32 + 1)) as f32, r.n(th as u32 + 1) as f32) };
                    let z = if k.flat_z || kind == 6 || r.p(40) { zc } else { r.f(0.0, 65535.0) };
                    let (mut u, mut w) = (r.f(-0.5 * txw, 1.5 * txw), r.f(-0.5 * txh, 1.5 * txh));
                    if exact {
                        (x, y) = (x.floor(), y.floor());
                        (u, w) = (u.floor(), w.floor());
                        if i % 2 == 1 {
                            let (px, py, _, pu, pv, _): (f32, f32, f32, f32, f32, u32) = v[i as usize - 1];
                            let s = r.of(&[1.0, 1.0, 2.0]);
                            let (dx, dy) = ((r.n(64) + 1) as f32, (r.n(48) + 1) as f32);
                            let (sx, sy) = (r.of(&[1.0, 1.0, -1.0]), r.of(&[1.0, 1.0, -1.0]));
                            (x, y) = (px + dx * s * sx, py + dy * s * sy);
                            // Quart de tour possible : u suit alors y.
                            if (sx < 0.0) != (sy < 0.0) {
                                (u, w) = (pu + dy, pv + dx);
                            } else {
                                (u, w) = (pu + dx, pv + dy);
                            }
                        }
                    }
                    v.push((x, y, z, u, w, col));
                } else {
                    let z = if k.flat_z { 0.25 } else { r.f(-0.6, 0.9) };
                    v.push((r.f(-1.3, 1.3), r.f(-1.3, 1.3), z, r.f(-0.5, 1.5), r.f(-0.5, 1.5), col));
                }
            }
            self.verts(&v);
            // Triangles texturés : texels lus n'importe où, hors des familles exactes.
            let plain = k.tex == 1 && (3..=5).contains(&kind) && self.textured;
            if plain {
                self.c(0x1E, 0);
            }
            self.c(0x04, count | kind << 16);
            if plain {
                self.c(0x1E, 1);
            }
        }
    }
}

/// Scène au hasard de la famille `k`.
pub(super) fn scene(r: &mut Rng, k: &Fam) -> (Vec<Step>, Vec<(u32, Vec<u8>)>, u32) {
    let fmt = k.fmt.unwrap_or_else(|| r.n(4));
    let mut m = Make::new(r);
    m.setup(fmt);
    let groups = m.r.n(10) + 4;
    let mut in_rt = false;
    let rt32 = m.r.p(50);
    let mut rt_fmt = 3;
    for _ in 0..groups {
        if k.rtt && m.r.p(25) {
            if !in_rt {
                // Dessin dans une autre image, qui servira de texture.
                // L'image annexe garde ses octets par pixel d'un emploi à l'autre : deux images de dispositions
                // différentes au même endroit restent indépendantes sur le processeur graphique (voir `gpu`).
                rt_fmt = if rt32 { 3 } else { m.r.n(3) };
                m.target(RT, 128, rt_fmt, 128, 128);
                in_rt = true;
            } else {
                m.target(FB, 512, fmt, 480, 272);
                in_rt = false;
            }
        }
        if k.clear && m.r.p(15) {
            m.full_clear();
        }
        m.state(k);
        if k.rtt && m.r.p(35) {
            // Texture tirée d'une image dessinée : l'autre, ou celle où l'on dessine.
            let own = m.r.p(30);
            // Texture prise tout entière dans l'image (au-delà, la mémoire lue n'est plus celle de l'image).
            let (addr, stride, f, lw, lh) = if in_rt != own { (FB, 512, fmt, 8, 7) } else { (RT, 128, rt_fmt, 6, 6) };
            let off = if m.r.p(30) { (m.r.n(4) * 8 * stride + m.r.n(4) * 8) * if f == 3 { 4 } else { 2 } } else { 0 };
            // Parfois relue sous un autre format (passe alors par la mémoire).
            let tf = if m.r.p(15) { m.r.n(4) } else { f };
            m.c(0xC2, 0);
            m.c(0xC3, tf);
            m.c(0xA0, addr + off);
            m.c(0xA8, stride | 0x04 << 16);
            m.c(0xB8, lw | lh << 8);
            m.c(0xCB, 0);
            m.c(0x1E, 1);
            let (fl, wr, fu) = (if k.linear { m.r.n(2) | m.r.n(2) << 8 } else { 0 }, m.r.n(2) | m.r.n(2) << 8, m.r.of(&[0, 0, 3, 3, 1, 4]) | m.r.n(2) << 8);
            m.c(0xC6, fl);
            m.c(0xC7, wr);
            m.c(0xC9, fu);
            m.tw = 1 << lw;
            m.th = 1 << lh;
            m.textured = true;
        }
        m.prims(k);
        if k.xfer && m.r.p(30) {
            // Copie de blocs : mémoire vive → vidéo, vidéo → vidéo, vidéo → vive.
            let bpp4 = m.r.p(50);
            let b = if bpp4 { 4 } else { 2 };
            let (w, h) = (m.r.n(200) + 1, m.r.n(120) + 1);
            let ram = RAM_BASE + 0x60_0000;
            let (src, sw, dst, dw) = match m.r.n(4) {
                0 => {
                    let seed = m.r.u();
                    m.blobs.push((ram, (0..512 * h * b).map(|i| (i.wrapping_mul(seed | 1) >> 7) as u8).collect()));
                    (ram, 512, VRAM_BASE + FB, 512)
                }
                1 => (VRAM_BASE + FB, 512, VRAM_BASE + FB, 512),
                2 => (VRAM_BASE + FB, 512, VRAM_BASE + RT, 128),
                _ => (VRAM_BASE + FB, 512, ram + 0x10_0000, 512),
            };
            let w = if dw == 128 { w.min(100) } else { w };
            let h = if dw == 128 { h.min(100) } else { h };
            m.c(0xB2, src & 0xFF_FFFF);
            m.c(0xB3, sw | (src >> 24) << 16);
            m.c(0xB4, dst & 0xFF_FFFF);
            m.c(0xB5, dw | (dst >> 24) << 16);
            let (sxy, dxy) = (m.r.n(20) | m.r.n(20) << 10, m.r.n(20) | m.r.n(20) << 10);
            m.c(0xEB, sxy);
            m.c(0xEC, dxy);
            m.c(0xEE, (w - 1) | (h - 1) << 10);
            m.c(0xEA, bpp4 as u32);
            if m.r.p(50) {
                m.end_list();
                m.steps.push(Step::Peek(ram + 0x10_0000, 512 * 16));
            }
        }
        if k.cpu && m.r.p(40) {
            // Le programme lit ou écrit la mémoire vidéo entre deux listes.
            m.end_list();
            let at = VRAM_BASE + m.r.of(&[FB, FB, ZB, RT]) + m.r.n(0x2_0000) & !3;
            let n = m.r.of(&[4, 4, 64, 2048, 8192]);
            if m.r.p(50) {
                m.steps.push(Step::Peek(at, n));
            } else {
                let seed = m.r.u();
                let data = (0..n).map(|i| (i.wrapping_mul(seed | 1) >> 5) as u8).collect();
                m.steps.push(if n <= 64 { Step::Store(at, [4, 4, 2, 1][(seed >> 9 & 3) as usize], data) } else { Step::Poke(at, data) });
            }
        }
    }
    m.end_list();
    (m.steps, m.blobs, fmt)
}

/// Écarts entre les deux dessinateurs.
#[derive(Default, Clone)]
pub(super) struct Diff {
    pub pixels: u64,
    /// Pixels dont l'écart dépasse 0, 1, 2, 4, 8, 16, 32, 64.
    pub over: [u64; 8],
    pub max: u32,
    pub zpixels: u64,
    pub zover: [u64; 3],
    pub zmax: u32,
    pub peeks: u64,
    pub peek_diff: u64,
    pub soft: u64,
    pub prims: u64,
    /// Pixels dont le stencil du processeur graphique ne reflète pas l'alpha.
    pub mirror: u64,
}

impl Diff {
    pub fn add(&mut self, o: &Diff) {
        self.pixels += o.pixels;
        self.zpixels += o.zpixels;
        for i in 0..8 {
            self.over[i] += o.over[i];
        }
        for i in 0..3 {
            self.zover[i] += o.zover[i];
        }
        self.max = self.max.max(o.max);
        self.zmax = self.zmax.max(o.zmax);
        self.peeks += o.peeks;
        self.peek_diff += o.peek_diff;
        self.soft += o.soft;
        self.mirror += o.mirror;
        self.prims += o.prims;
    }
    pub fn say(&self, name: &str) -> String {
        let p = |n: u64, d: u64| n as f64 * 100.0 / d.max(1) as f64;
        format!(
            "{name} : {} pixels, écart > 0 : {:.4} %, > 1 : {:.4} %, > 2 : {:.4} %, > 4 : {:.4} %, > 8 : {:.4} %, > 16 : {:.4} %, > 64 : {:.4} %, max {} ; profondeur > 0 : {:.4} %, > 1 : {:.4} %, max {} ; lectures différentes {} / {} ; primitives {} dont {} en logiciel ; reflets faux {}",
            self.pixels, p(self.over[0], self.pixels), p(self.over[1], self.pixels), p(self.over[2], self.pixels), p(self.over[3], self.pixels), p(self.over[4], self.pixels), p(self.over[5], self.pixels), p(self.over[7], self.pixels), self.max,
            p(self.zover[0], self.zpixels), p(self.zover[1], self.zpixels), self.zmax, self.peek_diff, self.peeks, self.prims, self.soft, self.mirror
        )
    }
}

fn px(mem: &Mem, addr: u32, stride: u32, fmt: u32, x: u32, y: u32) -> u32 {
    if fmt == 3 {
        mem.r32(VRAM_BASE + addr + (y * stride + x) * 4)
    } else {
        crate::psp::ge::expand(mem.r16(VRAM_BASE + addr + (y * stride + x) * 2) as u32, fmt)
    }
}

/// Les deux machines exécutent la scène ; mémoire vidéo et lectures comparées. `rt` : format de l'image annexe
/// tel que la scène l'a laissé (None : pas comparée séparément).
pub(super) fn play(a: &mut Rig, b: &mut Rig, steps: &[Step], blobs: &[(u32, Vec<u8>)], fmt: u32, seed: u32) -> Diff {
    let mut d = Diff::default();
    for rig in [&mut *a, &mut *b] {
        // Mémoire vidéo de départ : la même, quelconque (les images sont d'abord envoyées telles quelles).
        let mut x = seed | 1;
        let v = rig.mem.slice(VRAM_BASE, 0x20_0000);
        for c in v.chunks_exact_mut(4) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            c.copy_from_slice(&x.to_le_bytes());
        }
        if let Some(g) = rig.ge.gpu.as_mut() {
            g.forget();
        }
        rig.ge.tex = crate::psp::ge::tex::Cache::new();
        rig.ge.state = None;
        for i in 0..256 {
            rig.ge.cmd[i] = (i as u32) << 24;
        }
        for (at, data) in blobs {
            rig.mem.slice(*at, data.len() as u32).copy_from_slice(data);
        }
    }
    let p0 = b.ge.gpu.as_ref().map_or((0, 0), |g| (g.stats.soft, g.stats.prims));
    for s in steps {
        match s {
            Step::List(w) => {
                a.list(w);
                b.list(w);
            }
            Step::Poke(at, data) => {
                for rig in [&mut *a, &mut *b] {
                    rig.cpu.slice(*at, data.len() as u32).copy_from_slice(data);
                }
            }
            Step::Store(at, size, data) => {
                for rig in [&mut *a, &mut *b] {
                    for (i, c) in data.chunks(*size as usize).enumerate() {
                        let at = *at + i as u32 * *size;
                        match c.len() {
                            1 => rig.cpu.w8(at, c[0]),
                            2 => rig.cpu.w16(at, u16::from_le_bytes([c[0], c[1]])),
                            _ => rig.cpu.w32(at, u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                        }
                    }
                }
            }
            Step::Peek(at, n) => {
                let (x, y) = (a.cpu.slice(*at, *n).to_vec(), b.cpu.slice(*at, *n).to_vec());
                d.peeks += 1;
                d.peek_diff += (x != y) as u64;
            }
        }
    }
    a.sync();
    // Le stencil tenu par le processeur graphique doit refléter l'alpha de son image.
    if let Some(g) = b.ge.gpu.as_mut() {
        for c in 0..8 {
            if let Some((n, f)) = g.mirror_check(c) {
                if n != 0 && d.mirror == 0 && std::env::var("PSP_TEST_EACH").is_ok() {
                    eprintln!("  stencil différent de l'alpha : {n} pixels, premier {f:?}");
                }
                d.mirror += n as u64;
            }
        }
    }
    b.sync();
    if let Some(g) = b.ge.gpu.as_ref() {
        d.soft = g.stats.soft - p0.0;
        d.prims = g.stats.prims - p0.1 + d.soft;
    }
    let mut show = std::env::var("PSP_TEST_PIX").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let mut zshow = show;
    let thr = std::env::var("PSP_TEST_THR").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let mut cmp = |addr: u32, stride: u32, fmt: u32, w: u32, h: u32| {
        for y in 0..h {
            for x in 0..w {
                let (p, q) = (px(&a.mem, addr, stride, fmt, x, y), px(&b.mem, addr, stride, fmt, x, y));
                d.pixels += 1;
                if p != q {
                    let e = (0..4).map(|i| (p >> (8 * i) & 255).abs_diff(q >> (8 * i) & 255)).max().unwrap();
                    if show > 0 && e > thr {
                        show -= 1;
                        eprintln!("    image {addr:06x} ({x}, {y}) : logiciel {p:08x}, processeur graphique {q:08x}");
                    }
                    d.max = d.max.max(e);
                    for (i, t) in [0, 1, 2, 4, 8, 16, 32, 64].into_iter().enumerate() {
                        d.over[i] += (e > t) as u64;
                    }
                }
            }
        }
    };
    cmp(FB, 512, fmt, 512, 272);
    // L'image annexe : comparée octet par octet comme une image en 8888 (quel que soit son format).
    cmp(RT, 128, 3, 128, 128);
    for i in 0..512 * 272 {
        let (p, q) = (a.mem.r16(VRAM_BASE + ZB + 2 * i) as u32, b.mem.r16(VRAM_BASE + ZB + 2 * i) as u32);
        d.zpixels += 1;
        let e = p.abs_diff(q);
        if e != 0 && zshow > 0 {
            zshow -= 1;
            eprintln!("    profondeur ({}, {}) : logiciel {p}, processeur graphique {q}", i % 512, i / 512);
        }
        d.zmax = d.zmax.max(e);
        for (i, t) in [0, 1, 256].into_iter().enumerate() {
            d.zover[i] += (e > t) as u64;
        }
    }
    d
}

/// `count` scènes de la famille ; None sans processeur graphique.
pub(super) fn campaign(name: &str, o: &Opts, k: u32, seed: u64, count: usize, fam: &Fam) -> Option<Diff> {
    let mut a = Rig::new(None, 1)?;
    let Some(mut b) = Rig::new(Some(o), k) else {
        eprintln!("{name} : aucun processeur graphique, essai passé");
        return None;
    };
    let mut r = Rng(seed);
    let mut total = Diff::default();
    let mut worst = (0u64, 0usize);
    let only = std::env::var("PSP_TEST_ONLY").ok().and_then(|v| v.parse::<usize>().ok());
    let cut = std::env::var("PSP_TEST_CUT").ok().and_then(|v| v.parse::<usize>().ok());
    for i in 0..count {
        let (mut steps, blobs, fmt) = scene(&mut r, fam);
        let s = r.u();
        if only.is_some_and(|o| o != i) {
            continue;
        }
        // Réduction d'une scène fautive : seuls les premiers mots de commande sont gardés.
        if let Some(mut n) = cut {
            let total: usize = steps.iter().map(|s| if let Step::List(w) = s { w.len() } else { 1 }).sum();
            eprintln!("  scène {i} : {total} mots, {n} gardés");
            let mut out = Vec::new();
            for s in steps {
                let len = if let Step::List(w) = &s { w.len() } else { 1 };
                if len <= n {
                    n -= len;
                    out.push(s);
                } else {
                    if let Step::List(w) = s {
                        for x in &w[n.saturating_sub(40)..n] {
                            eprintln!("    {x:08x}");
                        }
                        out.push(Step::List(w[..n].to_vec()));
                    }
                    break;
                }
            }
            steps = out;
        }
        let d = play(&mut a, &mut b, &steps, &blobs, fmt, s);
        if d.over[0] + d.zover[0] > worst.0 {
            worst = (d.over[0] + d.zover[0], i);
        }
        if std::env::var("PSP_TEST_EACH").is_ok() && d.over[0] + d.zover[0] + d.peek_diff + d.mirror > 0 {
            eprintln!("  scène {i} (format {fmt}) : {}", d.say(""));
        }
        total.add(&d);
    }
    eprintln!("{} (pire scène : {})", total.say(name), worst.1);
    assert!(total.mirror == 0 || o.fault != 0, "{name} : le stencil ne reflète plus l'alpha ({} pixels)", total.mirror);
    Some(total)
}

fn opts() -> Opts {
    Opts::from_env()
}

/// Part des pixels au-delà de l'écart `i` (indice dans `over`), en pour cent.
fn part(d: &Diff, i: usize) -> f64 {
    d.over[i] as f64 * 100.0 / d.pixels.max(1) as f64
}
fn zpart(d: &Diff, i: usize) -> f64 {
    d.zover[i] as f64 * 100.0 / d.zpixels.max(1) as f64
}

const UNI_8888: Fam = Fam { fmt: Some(3), tex: 0, linear: false, mips: false, blend: 0, tests: false, stencil: false, masks: false, logic: false, dither: false, fog: false, depth: true, persp: false, gouraud: false, clear: true, lines: false, rtt: false, xfer: false, cpu: false, tris: true, flat_z: true, hw: false };

#[test]
fn uni() {
    // Couleurs unies, profondeur constante par primitive, effacements : exact, tous formats.
    let Some(d) = campaign("uni", &opts(), 1, 1, 300, &Fam { fmt: None, ..UNI_8888 }) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("uni"));
}

#[test]
fn textures_exactes() {
    // Rectangles texturés lus au centre des texels, tous formats de texture, toutes fonctions : exact.
    let k = Fam { fmt: None, tex: 1, tris: false, tests: true, ..UNI_8888 };
    let Some(d) = campaign("textures exactes", &opts(), 1, 2, 300, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("textures exactes"));
}

#[test]
fn tests_stencil_masques() {
    // Tests alpha et couleur, stencil (toutes opérations), masques, opérations logiques, lignes et points : exact
    // (les réglages hors de portée du matériel passent par le dessin logiciel).
    let k = Fam { fmt: None, tex: 1, tris: true, tests: true, stencil: true, masks: true, logic: true, lines: true, dither: true, ..UNI_8888 };
    let Some(d) = campaign("tests, stencil, masques", &opts(), 1, 3, 400, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("tests, stencil, masques"));
}

#[test]
fn stencil_materiel() {
    // Les mêmes, parmi les réglages que le processeur graphique fait lui-même : stencil tenu dans la profondeur,
    // alpha écrit avec la couleur, effacements entiers ; exact, et le stencil reste le reflet de l'alpha.
    let k = Fam { fmt: None, tex: 1, tris: true, tests: true, stencil: true, masks: true, logic: true, lines: true, dither: true, hw: true, ..UNI_8888 };
    let Some(d) = campaign("stencil (matériel)", &opts(), 1, 12, 400, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("stencil (matériel)"));
    assert!(d.soft * 5 < d.prims, "trop de repli logiciel : {}", d.say("stencil (matériel)"));
}

#[test]
fn stencil_et_melange() {
    // Stencil et mélange ensemble (dont les facteurs tirés de l'image), 8888 : écarts du mélange du matériel
    // seulement — une unité par couche (arrondi à 1/1024 près que le matériel ne tient pas), qui s'ajoutent
    // d'une couche à l'autre.
    let k = Fam { fmt: Some(3), tex: 1, tris: true, tests: true, stencil: true, blend: 2, hw: true, ..UNI_8888 };
    let Some(d) = campaign("stencil et mélange", &opts(), 1, 13, 300, &k) else { return };
    assert!(d.max <= 8 && part(&d, 2) < 0.05 && d.zover[0] == 0, "{}", d.say("stencil et mélange"));
}

#[test]
fn melange_8888() {
    // Tous les facteurs et équations, triangles et rectangles unis, image en 8888. Mélange du matériel : une
    // unité par couche, sommée sur les couches superposées (au plus 8 ici, moins de 0,2 % des pixels au-delà de 1).
    let k = Fam { blend: 2, stencil: true, tests: true, ..UNI_8888 };
    let Some(d) = campaign("mélange 8888", &opts(), 1, 4, 300, &k) else { return };
    assert!(d.max <= 8 && part(&d, 1) < 0.2 && part(&d, 0) < 5.0 && d.zover[0] == 0, "{}", d.say("mélange 8888"));
}

#[test]
fn melange_exact() {
    // Rectangles sans texture (traitements d'image) : le mélange est calculé par le programme d'après une copie
    // de l'image — exact, tous formats, tous facteurs et équations, tramage et stencil compris. (Les essais
    // n'ont pas la limite de copies par image affichée.)
    let k = Fam { fmt: None, blend: 2, dither: true, stencil: true, tests: true, tris: false, hw: true, ..UNI_8888 };
    let Some(d) = campaign("mélange exact", &opts(), 1, 14, 300, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("mélange exact"));
}

#[test]
fn melange_16_bits() {
    // Images en 16 bits, triangles mélangés et tramés : le matériel mélange sur 8 bits et l'image n'est ramenée
    // aux bits du format qu'à la lecture ; le tramage est ajouté à la source. Exact pour une couche opaque ; pour
    // des couches translucides superposées, un ou deux pas du format (8, ou 17 en 4444), et bien plus quand le
    // facteur de source est la couleur de l'image (l'écart est multiplié à chaque couche).
    let k = Fam { blend: 1, dither: true, ..UNI_8888 };
    for (fmt, step) in [(0, 8), (1, 8), (2, 16)] {
        let Some(d) = campaign(&format!("mélange format {fmt}"), &opts(), 1, 5 + fmt as u64, 150, &Fam { fmt: Some(fmt), ..k }) else { return };
        assert!(d.zover[0] == 0, "{}", d.say("mélange 16 bits"));
        assert!(part(&d, if step == 8 { 5 } else { 6 }) < 1.5 && part(&d, 0) < 12.0, "{}", d.say("mélange 16 bits"));
    }
}

#[test]
fn degrades_perspective() {
    // Dégradés, brouillard, profondeur inclinée, perspective : interpolation ; écart de 1 par composante, 1 de
    // profondeur (et ses suites : un test de profondeur qui bascule).
    let k = Fam { gouraud: true, fog: true, persp: true, flat_z: false, ..UNI_8888 };
    let Some(d) = campaign("dégradés", &opts(), 1, 8, 300, &k) else { return };
    assert!(part(&d, 1) < 0.02 && zpart(&d, 1) < 0.02, "{}", d.say("dégradés"));
}

#[test]
fn textures_quelconques() {
    // Triangles texturés, perspective, bilinéaire, niveaux, tests : à la résolution de la console les texels et
    // les poids sont ceux du dessin logiciel ; reste l'interpolation des coordonnées (un texel voisin, un test
    // alpha qui bascule sur un bord).
    let k = Fam { tex: 2, linear: true, mips: true, gouraud: true, persp: true, flat_z: false, tests: true, ..UNI_8888 };
    let Some(d) = campaign("textures quelconques", &opts(), 1, 9, 300, &k) else { return };
    assert!(part(&d, 0) < 0.1 && part(&d, 5) < 0.005 && zpart(&d, 1) < 0.005, "{}", d.say("textures quelconques"));
}

#[test]
fn bilineaire() {
    // Rectangles en bilinéaire, tous formats : mêmes quatre texels, mêmes poids sur 4 bits.
    let k = Fam { fmt: None, tex: 2, linear: true, mips: true, tris: false, tests: true, ..UNI_8888 };
    let Some(d) = campaign("bilinéaire", &opts(), 1, 15, 300, &k) else { return };
    assert!(part(&d, 0) < 0.1 && part(&d, 5) < 0.005, "{}", d.say("bilinéaire"));
}

#[test]
fn images_et_memoire() {
    // Dessin dans une image puis texture de cette image, texture de l'image en cours, copies de blocs dans les
    // trois sens, lectures et écritures du programme : exact (au plus proche, sans mélange).
    let k = Fam { fmt: None, tex: 1, tris: false, rtt: true, xfer: true, cpu: true, ..UNI_8888 };
    let Some(d) = campaign("images et mémoire", &opts(), 1, 10, 400, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0 && d.peek_diff == 0, "{}", d.say("images et mémoire"));
}

const TOUT: Fam = Fam { fmt: None, tex: 2, linear: true, mips: true, blend: 2, tests: true, stencil: true, masks: true, logic: true, dither: true, fog: true, depth: true, persp: true, gouraud: true, clear: true, lines: true, rtt: true, xfer: true, cpu: true, tris: true, flat_z: false, hw: true };
const STENCIL_HW: Fam = Fam { fmt: None, tex: 1, tris: true, tests: true, stencil: true, masks: true, logic: true, lines: true, dither: true, hw: true, ..UNI_8888 };
const MEMOIRE: Fam = Fam { fmt: None, tex: 1, tris: false, rtt: true, xfer: true, cpu: true, ..UNI_8888 };

#[test]
fn tout() {
    // Tout à la fois : rien de grave (part bornée au-delà de 16, mélanges en 16 bits compris).
    let Some(d) = campaign("tout", &opts(), 1, 11, 300, &TOUT) else { return };
    assert!(part(&d, 5) < 1.0, "{}", d.say("tout"));
}

#[test]
fn stencil_et_memoire() {
    // Stencil du matériel avec images dessinées, copies de blocs et accès du programme : exact, reflet tenu.
    let k = Fam { rtt: true, xfer: true, cpu: true, lines: false, ..STENCIL_HW };
    let Some(d) = campaign("stencil et mémoire", &opts(), 1, 16, 300, &k) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0 && d.peek_diff == 0, "{}", d.say("stencil et mémoire"));
}

#[test]
fn programmes_et_replis() {
    // Programme général seul, programmes par réglage seuls, sans deuxième sortie de mélange : mêmes résultats.
    let melanges = Fam { fmt: None, tex: 2, linear: true, mips: true, tris: false, tests: true, blend: 2, dither: true, ..UNI_8888 };
    let Some(base) = campaign("mélanges et filtres", &opts(), 1, 17, 150, &melanges) else { return };
    for (name, o) in [("général", Opts { mode: 2, ..opts() }), ("par réglage", Opts { mode: 1, ..opts() }), ("sans deuxième sortie", Opts { no_dual: true, ..opts() })] {
        let Some(d) = campaign(&format!("stencil (matériel), {name}"), &o, 1, 12, 150, &STENCIL_HW) else { return };
        assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say(name));
        let d = campaign(&format!("images et mémoire, {name}"), &o, 1, 10, 150, &MEMOIRE).unwrap();
        assert!(d.over[0] == 0 && d.zover[0] == 0 && d.peek_diff == 0, "{}", d.say(name));
        // Mélanges : les deux sortes de programmes donnent les mêmes images, au pixel près ; sans deuxième
        // sortie, d'autres réglages passent par le dessin logiciel et l'écart reste borné.
        let d = campaign(&format!("mélanges et filtres, {name}"), &o, 1, 17, 150, &melanges).unwrap();
        if o.no_dual {
            assert!(part(&d, 5) < 2.0, "{}", d.say(name));
        } else {
            assert!(d.over == base.over && d.max == base.max, "{} / {}", d.say(name), base.say("ordinaire"));
        }
    }
}

#[test]
fn resolutions() {
    // Résolution interne ×3 : le pixel relu est celui du centre, rectangles unis exacts. ×2 et ×4 : pas de pixel
    // au centre (bords décalés d'un quart de pixel) ; tout doit rester borné et le reflet du stencil tenu.
    let Some(d) = campaign("uni ×3", &opts(), 3, 1, 150, &Fam { fmt: None, tris: false, ..UNI_8888 }) else { return };
    assert!(d.over[0] == 0 && d.zover[0] == 0, "{}", d.say("uni ×3"));
    for k in [2, 4] {
        let d = campaign(&format!("tout ×{k}"), &opts(), k, 11, 100, &TOUT).unwrap();
        assert!(part(&d, 5) < 8.0, "{}", d.say("tout"));
    }
}

#[test]
fn fautes() {
    // Fautes volontaires, une à la fois : chacune doit être vue par une famille au moins (écart, lecture du
    // programme différente ou reflet du stencil faux pour les familles exactes ; nette hausse des pixels au-delà
    // de 16 pour les deux familles à tolérance).
    let fams: [(&str, Fam, u64, u64); 8] = [
        ("uni", Fam { fmt: None, ..UNI_8888 }, 1, 0),
        ("textures exactes", Fam { fmt: None, tex: 1, tris: false, tests: true, ..UNI_8888 }, 2, 0),
        ("stencil (matériel)", STENCIL_HW, 12, 0),
        ("tests, stencil, masques", Fam { hw: false, ..STENCIL_HW }, 3, 0),
        ("images et mémoire", MEMOIRE, 10, 0),
        ("stencil et mémoire", Fam { rtt: true, xfer: true, cpu: true, lines: false, ..STENCIL_HW }, 16, 0),
        ("dégradés", Fam { gouraud: true, fog: true, persp: true, flat_z: false, ..UNI_8888 }, 8, 2000),
        ("textures quelconques", Fam { tex: 2, linear: true, mips: true, gouraud: true, persp: true, flat_z: false, tests: true, ..UNI_8888 }, 9, 2000),
    ];
    let mut missed = Vec::new();
    // PSP_FAUTES=6,28 : seulement celles-là (mise au point).
    let only: Vec<u32> = std::env::var("PSP_FAUTES").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    for fault in (1..=29).filter(|f| only.is_empty() || only.contains(f)) {
        let o = Opts { fault, ..opts() };
        let mut seen = None;
        for (name, fam, seed, floor) in &fams {
            let Some(d) = campaign(&format!("faute {fault}, {name}"), &o, 1, *seed, 80, fam) else { return };
            let bad = if *floor == 0 { d.over[0] + d.zover[0] + d.peek_diff + d.mirror } else { d.over[5].saturating_sub(*floor) };
            if bad > 0 {
                seen = Some(*name);
                break;
            }
        }
        if seen.is_none() {
            // Fautes des chemins rares de la mémoire : davantage de scènes.
            for (name, fam, seed, _) in &fams[4..6] {
                let d = campaign(&format!("faute {fault}, {name}, 3000 scènes"), &o, 1, *seed, 3000, fam).unwrap();
                if d.over[0] + d.zover[0] + d.peek_diff + d.mirror > 0 {
                    seen = Some(*name);
                    break;
                }
            }
        }
        eprintln!("faute {fault} : {}", seen.map_or("PAS VUE".to_string(), |n| format!("vue par « {n} »")));
        if seen.is_none() {
            missed.push(fault);
        }
    }
    assert!(missed.is_empty(), "fautes non vues : {missed:?}");
}
