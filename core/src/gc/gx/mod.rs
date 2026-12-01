//! Processeur graphique (GX) : analyse de la file de commandes et des listes, registres CP, XF et BP.
//! - `vertex` : lecture des sommets (traduite en code machine), transformations et éclairage ;
//! - `tex` : décodage des textures et échantillonnage ;
//! - `tev` : combineurs, traduits en code machine (interpréteur de référence pour les essais) ;
//! - `raster` : dessin logiciel en plusieurs fils (référence des essais, et repli sans processeur graphique) ;
//! - `gpu` : dessin par le processeur graphique ;
//! - `copy` : copies de l'EFB vers une texture ou l'image affichée.
pub mod copy;
pub mod gpu;
pub mod raster;
pub mod tev;
pub mod tex;
pub mod vertex;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use raster::{Backend, Batch, DrawState, Soft};
use vertex::{Loader, OutVertex, Xf};

pub const EFB_W: usize = 640;
pub const EFB_H: usize = 528;

#[derive(Default, Clone, Copy)]
pub struct Flags {
    pub finish: bool,
    pub token: Option<u16>,
    pub token_int: bool,
}

/// Registres CP : description des sommets, tableaux.
#[derive(Clone, Default)]
pub struct CpRegs {
    pub vcd: [u32; 2],
    pub vat: [[u32; 3]; 8],
    pub base: [u32; 16],
    pub stride: [u32; 16],
    pub mtx: [u32; 2],
}

#[derive(Default, Clone)]
pub struct Stats {
    pub draws: u64,
    pub vertices: u64,
    pub triangles: u64,
    pub copies: u64,
    pub unknown: u64,
    pub t_parse: f64,
    pub t_raster: f64,
    pub t_copy: f64,
}

pub struct Gx {
    pub bp: [u32; 256],
    bp_mask: u32,
    pub cp: CpRegs,
    pub xf: Xf,
    /// Registres des combineurs : couleurs (prev, c0, c1, c2) et constantes (k0 à k3), R, G, B, A.
    pub tev_color: [[i16; 4]; 4],
    pub tev_konst: [[i16; 4]; 4],
    tmem: Vec<u8>,
    buf: Vec<u8>,
    loaders: [Option<Arc<Loader>>; 8],
    cache: vertex::LoaderCache,
    pub textures: tex::Cache,
    state: Option<Arc<DrawState>>,
    batch: Batch,
    pub back: Box<dyn Backend>,
    /// Dessin par le processeur graphique, s'il y en a un.
    pub gpu: Option<Box<gpu::Front>>,
    gstate: bool,
    bounds: [u16; 4],
    flags: Flags,
    pub stats: Stats,
    verts: Vec<OutVertex>,
    /// Image affichée la plus récente copiée : adresse et taille.
    pub xfb: Option<(u32, u32, u32)>,
    pub log: Vec<String>,
    /// Essais (GC_DRAWS) : dessins écrits après tant de copies.
    dump: Option<u64>,
    dump_dir: Option<String>,
}

fn rd16(b: &[u8], o: usize) -> u32 {
    u16::from_be_bytes([b[o], b[o + 1]]) as u32
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

impl Gx {
    pub fn new() -> Gx {
        let mut g = Gx {
            bp: [0; 256],
            bp_mask: 0xFF_FFFF,
            cp: CpRegs::default(),
            xf: Xf::new(),
            tev_color: [[0; 4]; 4],
            tev_konst: [[0; 4]; 4],
            tmem: vec![0; 1 << 20],
            buf: Vec::new(),
            loaders: Default::default(),
            cache: Default::default(),
            textures: Default::default(),
            state: None,
            batch: Batch::default(),
            back: Box::new(Soft::with_threads(1)),
            gpu: None,
            gstate: false,
            bounds: [0x3FF, 0, 0x3FF, 0],
            flags: Flags::default(),
            stats: Stats::default(),
            verts: Vec::new(),
            xfb: None,
            log: Vec::new(),
            dump_dir: std::env::var("GC_EFB").ok(),
            dump: std::env::var("GC_DRAWS").ok().and_then(|v| v.parse().ok()),
        };
        g.bp[0x53] = 0x59_5000;
        g.bp[0x54] = 0x000015;
        g
    }

    /// Un registre a changé : réglages du dessin à refaire.
    fn touch(&mut self) {
        self.state = None;
        self.gstate = false;
    }

    /// Dessin logiciel, avec ses fils (tant qu'il n'est pas demandé, il n'en a pas).
    pub fn use_soft(&mut self) {
        self.gpu = None;
        self.back = Box::new(Soft::new());
        self.back.programs().set_dir(self.cache.dir.as_deref());
        self.touch();
    }

    /// Dossier où placer la mémoire exécutable.
    pub fn cache_dir(&mut self, d: Option<&std::path::Path>) {
        self.cache.dir = d.map(|d| d.to_path_buf());
        self.back.programs().set_dir(d);
    }

    pub fn feed(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    /// Exécute les commandes complètes reçues.
    pub fn run(&mut self, ram: &mut [u8]) -> Flags {
        self.flags = Flags::default();
        let buf = std::mem::take(&mut self.buf);
        let n = self.parse(&buf, ram);
        self.buf = buf;
        self.buf.drain(..n);
        self.flags
    }

    /// Analyse `d` ; rend les octets consommés.
    fn parse(&mut self, d: &[u8], ram: &mut [u8]) -> usize {
        let mut p = 0;
        while p < d.len() {
            let left = d.len() - p;
            let op = d[p];
            match op {
                0 | 0x44 => p += 1,
                0x48 => p += 1,
                0x08 => {
                    if left < 6 {
                        break;
                    }
                    self.cp_write(d[p + 1], rd32(d, p + 2));
                    p += 6;
                }
                0x10 => {
                    if left < 5 {
                        break;
                    }
                    let n = rd16(d, p + 1) as usize + 1;
                    let a = rd16(d, p + 3) as usize;
                    if left < 5 + 4 * n {
                        break;
                    }
                    for i in 0..n {
                        self.xf_write(a + i, rd32(d, p + 5 + 4 * i));
                    }
                    p += 5 + 4 * n;
                }
                0x20 | 0x28 | 0x30 | 0x38 => {
                    if left < 5 {
                        break;
                    }
                    let (i, x) = (rd16(d, p + 1), rd16(d, p + 3));
                    let k = 12 + (op as usize - 0x20) / 8;
                    let (a, n) = ((x & 0xFFF) as usize, (x >> 12) as usize + 1);
                    let src = (self.cp.base[k] & 0x03FF_FFFF) as usize + i as usize * self.cp.stride[k] as usize;
                    if src + 4 * n <= ram.len() {
                        for j in 0..n {
                            self.xf_write(a + j, rd32(ram, src + 4 * j));
                        }
                    }
                    p += 5;
                }
                0x40 => {
                    if left < 9 {
                        break;
                    }
                    let (a, n) = ((rd32(d, p + 1) & 0x01FF_FFE0) as usize, rd32(d, p + 5) as usize);
                    if a + n <= ram.len() {
                        let list = ram[a..a + n].to_vec();
                        self.parse(&list, ram);
                    }
                    p += 9;
                }
                0x61 => {
                    if left < 5 {
                        break;
                    }
                    self.bp_write(rd32(d, p + 1), ram);
                    p += 5;
                }
                0x80..=0xBF => {
                    if left < 3 {
                        break;
                    }
                    let n = rd16(d, p + 1) as usize;
                    let l = self.loader((op & 7) as usize);
                    let size = n * l.size;
                    if left < 3 + size {
                        break;
                    }
                    self.draw(op >> 3 & 7, &l, &d[p + 3..p + 3 + size], n, ram);
                    p += 3 + size;
                }
                _ => {
                    self.stats.unknown += 1;
                    if self.log.len() < 20 {
                        self.log.push(format!("commande {op:02x} inconnue (copie {}, octet {p} de {}) {:02x?}", self.stats.copies, d.len(), &d[p.saturating_sub(24)..(p + 8).min(d.len())]));
                    }
                    p += 1;
                }
            }
        }
        p
    }

    fn cp_write(&mut self, a: u8, v: u32) {
        match a >> 4 {
            3 => {
                self.cp.mtx[0] = v;
                self.xf.mtx[0] = v;
            }
            4 => {
                self.cp.mtx[1] = v;
                self.xf.mtx[1] = v;
            }
            5 => {
                self.cp.vcd[0] = v;
                self.loaders = Default::default();
            }
            6 => {
                self.cp.vcd[1] = v;
                self.loaders = Default::default();
            }
            7..=9 => {
                self.cp.vat[(a & 7) as usize][(a >> 4) as usize - 7] = v;
                self.loaders[(a & 7) as usize] = None;
            }
            0xA => self.cp.base[(a & 15) as usize] = v & 0x03FF_FFFF,
            0xB => self.cp.stride[(a & 15) as usize] = v & 0xFF,
            _ => {}
        }
    }

    fn xf_write(&mut self, a: usize, v: u32) {
        self.xf.write(a, v);
        if let Some(g) = &mut self.gpu {
            g.xf(a as u32, v);
        }
        match a {
            0x1018 => self.cp.mtx[0] = v,
            0x1019 => self.cp.mtx[1] = v,
            _ => {}
        }
    }

    fn loader(&mut self, i: usize) -> Arc<Loader> {
        if let Some(l) = &self.loaders[i] {
            return l.clone();
        }
        let l = self.cache.get(&self.cp, i);
        self.loaders[i] = Some(l.clone());
        l
    }

    fn bp_write(&mut self, w: u32, ram: &mut [u8]) {
        let a = (w >> 24) as usize;
        let v = self.bp[a] & !self.bp_mask | w & self.bp_mask;
        self.bp_mask = 0xFF_FFFF;
        let same = self.bp[a] == v;
        self.bp[a] = v;
        match a {
            0xFE => self.bp_mask = v & 0xFF_FFFF,
            0x45 => {
                if v & 2 != 0 {
                    self.flags.finish = true;
                }
                return;
            }
            0x47 | 0x48 => {
                self.flags.token = Some(v as u16);
                self.flags.token_int |= a == 0x48;
                return;
            }
            0x52 => {
                self.copy(ram);
                return;
            }
            0x55 | 0x56 => {
                self.reset_bounds();
                if a == 0x56 {
                    self.bounds[2] = v as u16 & 0x3FF;
                    self.bounds[3] = (v >> 10) as u16 & 0x3FF;
                    return;
                }
                self.bounds = [v as u16 & 0x3FF, (v >> 10) as u16 & 0x3FF, self.bounds[2], self.bounds[3]];
                return;
            }
            0x64 => return,
            0x65 => {
                let src = ((self.bp[0x64] & 0x1F_FFFF) << 5) as usize;
                let dst = ((v & 0x3FF) << 9) as usize;
                let n = ((v >> 10 & 0x7FF) << 5) as usize;
                let dst = dst & 0xF_FFFF;
                let n = n.min(self.tmem.len() - dst);
                if src + n <= ram.len() {
                    self.need_ram(src, n, ram);
                    self.tmem[dst..dst + n].copy_from_slice(&ram[src..src + n]);
                }
                self.touch();
                return;
            }
            0x63 => {
                // Textures préchargées dans TMEM : 0x60 source, 0x61 et 0x62 destinations, 0x63 blocs.
                let src = ((self.bp[0x60] & 0x1F_FFFF) << 5) as usize;
                let (even, odd) = (((self.bp[0x61] & 0x7FFF) << 5) as usize, ((self.bp[0x62] & 0x7FFF) << 5) as usize);
                let n = (v & 0x7FFF) as usize;
                let rgba8 = v >> 15 & 3 == 3;
                self.need_ram(src, n * if rgba8 { 64 } else { 32 }, ram);
                for i in 0..n {
                    let (s, e, o) = if rgba8 { (src + 64 * i, even + 32 * i, odd + 32 * i) } else { (src + 32 * i, even + 32 * i, 0) };
                    if s + 64 <= ram.len() && e + 32 <= self.tmem.len() && o + 32 <= self.tmem.len() {
                        self.tmem[e..e + 32].copy_from_slice(&ram[s..s + 32]);
                        if rgba8 {
                            self.tmem[o..o + 32].copy_from_slice(&ram[s + 32..s + 64]);
                        }
                    }
                }
                return;
            }
            0x66 => {
                self.textures.invalidate();
                self.touch();
                return;
            }
            0xE0..=0xE7 => {
                let i = (a - 0xE0) / 2;
                let k = v >> 23 & 1 != 0;
                let s11 = |x: u32| ((x << 21) as i32 >> 21) as i16;
                let t = if k { &mut self.tev_konst[i] } else { &mut self.tev_color[i] };
                let f = |x: u32| if k { (x & 0xFF) as i16 } else { s11(x & 0x7FF) };
                if a & 1 == 0 {
                    t[0] = f(v);
                    t[3] = f(v >> 12);
                } else {
                    t[2] = f(v);
                    t[1] = f(v >> 12);
                }
            }
            // Textures redonnées : leur contenu a pu changer.
            0x88..=0x8B | 0x94..=0x97 | 0xA8..=0xAB | 0xB4..=0xB7 => {}
            _ => {
                if same {
                    return;
                }
            }
        }
        self.touch();
    }

    /// Réglages du dessin (refaits si un registre a changé).
    fn draw_state(&mut self, ram: &[u8]) -> Arc<DrawState> {
        if let Some(s) = &self.state {
            return s.clone();
        }
        let s = Arc::new(DrawState::new(&self.bp, &self.tev_color, &self.tev_konst, &mut self.textures, &self.tmem, ram, &*self.back));
        self.state = Some(s.clone());
        s
    }

    fn draw(&mut self, prim: u8, l: &Loader, data: &[u8], n: usize, ram: &mut [u8]) {
        if n == 0 {
            return;
        }
        self.stats.draws += 1;
        self.stats.vertices += n as u64;
        let t = std::time::Instant::now();
        if let Some(g) = &mut self.gpu {
            if !self.gstate {
                g.set_state(&self.bp, &self.tev_color, &self.tev_konst, &mut self.textures, &self.tmem, ram);
                self.gstate = true;
            }
            g.draw(prim, l, &self.cp, data, n, ram, (self.bp[0] & 15) as usize);
            self.stats.t_parse += t.elapsed().as_secs_f64();
            return;
        }
        let mut verts = std::mem::take(&mut self.verts);
        verts.clear();
        vertex::process(l, &self.cp, &mut self.xf, data, n, ram, (self.bp[0] & 15) as usize, &mut verts);
        if self.dump == Some(self.stats.copies) {
            let b = &self.bp;
            let v = &verts[0];
            eprintln!(
                "dessin prim {prim} n {n} vp {:?} clip {:?} {:?} {:?} col {:?} tex {:?} proj {:?} | gen {:x} c0 {:x} c1 {:x} z {:x} pe {:x} alpha {:x} sc {:x} {:x} {:x} tev {:x} {:x} {:x} {:x} tref {:x} tex0 {:x} {:x} {:x} | {:?} {:?} | chan {:x} {:x} {:x} mat {:x} vcd {:x} {:x}",
                &self.xf.f[0x101A..0x1020], v.clip, verts[n.min(2) - 1].clip, verts[n - 1].clip, v.col[0], v.tex[0], &self.xf.f[0x1020..0x1026], b[0], b[0x41], b[0x42], b[0x40], b[0x43], b[0xF3], b[0x20], b[0x21], b[0x59], b[0xC0], b[0xC1], b[0xC2], b[0xC3], b[0x28], b[0x80], b[0x88], b[0x94], self.tev_color, self.tev_konst, self.xf.u[0x1009], self.xf.u[0x100E], self.xf.u[0x1010], self.xf.u[0x100C], self.cp.vcd[0], self.cp.vcd[1]
            );
        }
        let state = self.draw_state(ram);
        self.batch.add(&state, prim, &verts, &self.xf);
        self.verts = verts;
        self.stats.t_parse += t.elapsed().as_secs_f64();
        // Assez de triangles et dessin précédent fini : le dessin avance pendant que le processeur continue.
        if self.batch.len() > 60_000 || (self.batch.len() > 400 && self.back.idle()) {
            self.submit();
        }
    }

    fn submit(&mut self) {
        if !self.batch.is_empty() {
            self.stats.triangles += self.batch.len() as u64;
            self.back.draw(&mut self.batch);
        }
    }
    fn need_ram(&mut self, a: usize, n: usize, ram: &mut [u8]) {
        if let Some(g) = &mut self.gpu {
            g.need_ram(a, n, ram, &mut self.textures);
        }
    }
    /// Les bornes vont être remises à zéro : les dessins d'avant ne comptent plus.
    fn reset_bounds(&mut self) {
        match &mut self.gpu {
            Some(g) => g.reset_bounds(),
            None => self.flush(),
        }
    }
    /// Dessine ce qui attend, jusqu'au bout.
    pub fn flush(&mut self) {
        if self.gpu.is_some() {
            return;
        }
        let t = std::time::Instant::now();
        self.submit();
        let b = self.back.sync();
        for i in [0, 2] {
            self.bounds[i] = self.bounds[i].min(b[i]);
            self.bounds[i + 1] = self.bounds[i + 1].max(b[i + 1]);
        }
        self.stats.t_raster += t.elapsed().as_secs_f64();
    }

    fn copy(&mut self, ram: &mut [u8]) {
        self.flush();
        let t = std::time::Instant::now();
        self.stats.copies += 1;
        if self.bp[0x52] >> 14 & 1 != 0 {
            self.textures.frame += 1;
        }
        if self.dump.is_some_and(|d| d + 1 >= self.stats.copies && d <= self.stats.copies) {
            eprintln!("copie {:x} src {:x} {:x} dst {:x} pas {:x} pe {:x} effacement {:x} {:x} {:x} échelle {:x}", self.bp[0x52], self.bp[0x49], self.bp[0x4A], self.bp[0x4B], self.bp[0x4D], self.bp[0x43], self.bp[0x4F], self.bp[0x50], self.bp[0x51], self.bp[0x4E]);
        }
        if let (Some(d), None) = (&self.dump_dir, &self.gpu) {
            // Essais : EFB avant chaque copie.
            let e = self.back.efb();
            let mut o = format!("P6 {EFB_W} {EFB_H} 255{}", 10u8 as char).into_bytes();
            o.extend(e.color.iter().flat_map(|c| [*c as u8, (*c >> 8) as u8, (*c >> 16) as u8]));
            let _ = std::fs::write(format!("{d}/{:05}_{:x}.ppm", self.stats.copies, self.bp[0x52]), o);
        }
        match &mut self.gpu {
            Some(g) => {
                if let Some(x) = g.copy(&self.bp, ram, &mut self.textures) {
                    self.xfb = Some(x);
                }
            }
            None => copy::run(self, ram),
        }
        self.touch();
        self.stats.t_copy += t.elapsed().as_secs_f64();
    }

    pub fn bbox(&mut self, i: usize) -> u16 {
        self.flush();
        if let Some(g) = &mut self.gpu {
            let b = g.bounds();
            for i in [0, 2] {
                self.bounds[i] = self.bounds[i].min(b[i]);
                self.bounds[i + 1] = self.bounds[i + 1].max(b[i + 1]);
            }
        }
        self.bounds[i & 3]
    }

    /// EFB entier, en pixels natifs (essais) : couleur, profondeur.
    pub fn dump_efb(&mut self) -> (Vec<u32>, Vec<u32>) {
        self.flush();
        match &mut self.gpu {
            Some(g) => {
                let r = [0, 0, EFB_W as u32, EFB_H as u32];
                (g.read_efb(r, false), g.read_efb(r, true))
            }
            None => {
                let e = self.back.efb();
                (e.color.clone(), e.z.clone())
            }
        }
    }

    pub fn peek(&mut self, x: u32, y: u32, z: bool, _ram: &mut [u8]) -> u32 {
        self.flush();
        if x as usize >= EFB_W || y as usize >= EFB_H {
            return 0;
        }
        if let Some(g) = &mut self.gpu {
            let c = g.peek(x, y, z);
            let c = if z { c } else { raster::quant(self.bp[0x43] & 7, c) };
            return if z { c } else { c & 0xFF00_FF00 | c >> 16 & 0xFF | (c & 0xFF) << 16 };
        }
        let e = self.back.efb();
        let i = y as usize * EFB_W + x as usize;
        if z {
            e.z[i]
        } else {
            let c = e.color[i];
            // 0xAARRGGBB
            c & 0xFF00_FF00 | c >> 16 & 0xFF | (c & 0xFF) << 16
        }
    }
    pub fn poke(&mut self, x: u32, y: u32, z: bool, v: u32) {
        self.flush();
        if x as usize >= EFB_W || y as usize >= EFB_H {
            return;
        }
        if let Some(g) = &mut self.gpu {
            g.poke(x, y, z, v);
            return;
        }
        let e = self.back.efb();
        let i = y as usize * EFB_W + x as usize;
        if z {
            e.z[i] = v & 0xFF_FFFF;
        } else {
            e.color[i] = v & 0xFF00_FF00 | v >> 16 & 0xFF | (v & 0xFF) << 16;
        }
    }
}
