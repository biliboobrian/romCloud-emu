//! GE : état et interpréteur des listes d'affichage.
//!
//! - `list` : fonctions sceGe (files de listes, rappels) ; `draw` : sommets, transformation, éclairage,
//!   surfaces ; `tex` : textures décodées gardées ; `super::raster` : dessin sur plusieurs fils.
use super::cpu::Mem;

pub mod draw;
pub mod list;
pub mod tex;

/// Couleur 16 bits (0 : 565, 1 : 5551, 2 : 4444) en 0xAABBGGRR.
#[inline]
pub fn expand(c: u32, fmt: u32) -> u32 {
    match fmt {
        0 => {
            let (r, g, b) = (c & 31, (c >> 5) & 63, (c >> 11) & 31);
            (r << 3 | r >> 2) | (g << 2 | g >> 4) << 8 | (b << 3 | b >> 2) << 16 | 0xFF00_0000
        }
        1 => {
            let (r, g, b) = (c & 31, (c >> 5) & 31, (c >> 10) & 31);
            (r << 3 | r >> 2) | (g << 3 | g >> 2) << 8 | (b << 3 | b >> 2) << 16 | if c & 0x8000 != 0 { 0xFF00_0000 } else { 0 }
        }
        2 => {
            let (r, g, b, a) = (c & 15, (c >> 4) & 15, (c >> 8) & 15, (c >> 12) & 15);
            (r * 17) | (g * 17) << 8 | (b * 17) << 16 | (a * 17) << 24
        }
        _ => c,
    }
}
/// Inverse de `expand`.
#[inline]
pub fn pack(c: u32, fmt: u32) -> u32 {
    let (r, g, b, a) = (c & 255, (c >> 8) & 255, (c >> 16) & 255, c >> 24);
    match fmt {
        0 => r >> 3 | (g >> 2) << 5 | (b >> 3) << 11,
        1 => r >> 3 | (g >> 3) << 5 | (b >> 3) << 10 | (a >> 7) << 15,
        2 => r >> 4 | (g >> 4) << 4 | (b >> 4) << 8 | (a >> 4) << 12,
        _ => c,
    }
}

/// Flottant 24 bits des commandes.
#[inline]
pub fn f24(v: u32) -> f32 {
    f32::from_bits(v << 8)
}

/// Pourquoi l'exécution d'une liste s'arrête.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stop {
    Stall,
    Finish,
    Signal,
    Bad,
}

pub struct Ge {
    pub mem: Mem,
    pub cmd: [u32; 256],
    pub world: [f32; 12],
    pub view: [f32; 12],
    pub proj: [f32; 16],
    pub texm: [f32; 12],
    pub bones: [f32; 96],
    /// Matrices telles que le programme les a écrites (24 bits).
    pub raw_m: [Vec<u32>; 5],
    pub mi: [usize; 5],
    pub vaddr: u32,
    pub iaddr: u32,
    pub offset: u32,
    pub base: u32,
    pub clut: Vec<u8>,
    pub clut_hash: u64,
    /// Résultat du dernier test de boîte.
    pub bbox: bool,
    pub cost: u64,
    bufs: draw::Bufs,
    pub lists: Vec<list::List>,
    pub queue: Vec<u32>,
    pub callbacks: [Option<list::GeCb>; 16],
    pub running: Option<u32>,
    pub edram_translation: u32,
    pub tex: tex::Cache,
    pub r: super::raster::Raster,
    pub state: Option<std::sync::Arc<super::raster::State>>,
    pub prims: u64,
    pub verts: u64,
    pub vbuf: Vec<draw::Vertex>,
    pub draw_seq: u64,
    pub paused: bool,
    /// Dessin sur le processeur graphique (None : dessin logiciel).
    pub gpu: Option<Box<super::gpu::Gpu>>,
    /// Le réglage courant est dessiné en logiciel (réglage rare).
    pub soft_state: bool,
}

impl Ge {
    pub fn new(mem: Mem) -> Ge {
        let mut g = Ge {
            mem,
            cmd: [0; 256],
            world: [0.0; 12],
            view: [0.0; 12],
            proj: [0.0; 16],
            texm: [0.0; 12],
            bones: [0.0; 96],
            raw_m: [vec![0; 96], vec![0; 12], vec![0; 12], vec![0; 16], vec![0; 12]],
            mi: [0; 5],
            vaddr: 0,
            iaddr: 0,
            offset: 0,
            base: 0,
            clut: vec![0; 1024],
            clut_hash: 0,
            bbox: true,
            cost: 0,
            bufs: Default::default(),
            lists: (0..64).map(|_| list::List::default()).collect(),
            queue: Vec::new(),
            callbacks: [None; 16],
            running: None,
            edram_translation: 0x400,
            tex: tex::Cache::new(),
            r: super::raster::Raster::new(mem),
            state: None,
            prims: 0,
            verts: 0,
            vbuf: Vec::new(),
            draw_seq: 0,
            paused: false,
            gpu: None,
            soft_state: false,
        };
        for (i, c) in g.cmd.iter_mut().enumerate() {
            *c = (i as u32) << 24;
        }
        g
    }
    #[inline]
    pub fn c(&self, i: usize) -> u32 {
        self.cmd[i] & 0xFF_FFFF
    }

    /// Adresse relative à BASE.
    fn rel(&self, a: u32) -> u32 {
        ((self.c(0x10) << 8 & 0x0F00_0000 | a & 0xFF_FFFF).wrapping_add(self.offset)) & 0x0FFF_FFFF
    }

    /// Exécute la liste à partir de son adresse.
    pub fn run(&mut self, l: &mut list::List) -> Stop {
        self.tex.content += 1;
        loop {
            if l.stall != 0 && l.pc & 0x0FFF_FFFF == l.stall & 0x0FFF_FFFF {
                return Stop::Stall;
            }
            if !self.mem.valid(l.pc) {
                return Stop::Bad;
            }
            let op = self.mem.r32(l.pc);
            let pc = l.pc;
            l.pc = l.pc.wrapping_add(4);
            self.cost += 2;
            let d = op & 0xFF_FFFF;
            let c = (op >> 24) as usize;
            let old = self.cmd[c];
            self.cmd[c] = op;
            match c {
                0x00 => {}
                0x01 => self.vaddr = self.rel(d),
                0x02 => self.iaddr = self.rel(d),
                0x04 => self.prim(d),
                0x05 => self.patch(d, false),
                0x06 => self.patch(d, true),
                0x07 => self.bounding(d),
                0x08 => l.pc = self.rel(d) & !3,
                0x09 => {
                    if !self.bbox {
                        l.pc = self.rel(d) & !3;
                    }
                }
                0x0A => {
                    if l.stack.len() < 64 {
                        l.stack.push((l.pc, self.offset, self.cmd[0x10]));
                        l.pc = self.rel(d) & !3;
                    }
                }
                0x0B => {
                    if let Some((p, o, b)) = l.stack.pop() {
                        l.pc = p;
                        self.offset = o;
                        let _ = b;
                    }
                }
                0x0C => {
                    let prev = self.mem.r32(pc.wrapping_sub(4));
                    match prev >> 24 {
                        0x0F => {
                            l.finish_arg = prev & 0xFFFF;
                            l.sub = d & 0xFFFF;
                            return Stop::Finish;
                        }
                        0x0E => {
                            let (kind, arg) = (prev >> 16 & 255, prev & 0xFFFF);
                            let target = arg << 16 | d & 0xFFFF;
                            match kind {
                                0x10 => l.pc = target & 0x0FFF_FFFC,
                                0x13 => l.pc = pc.wrapping_sub(4).wrapping_add(target) & 0x0FFF_FFFC,
                                0x15 => l.pc = self.offset.wrapping_add(target) & 0x0FFF_FFFC,
                                0x11 | 0x14 | 0x16 => {
                                    l.stack.push((l.pc, self.offset, self.cmd[0x10]));
                                    l.pc = match kind {
                                        0x11 => target,
                                        0x14 => pc.wrapping_sub(4).wrapping_add(target),
                                        _ => self.offset.wrapping_add(target),
                                    } & 0x0FFF_FFFC;
                                }
                                0x12 => {
                                    if let Some((p, o, _)) = l.stack.pop() {
                                        l.pc = p;
                                        self.offset = o;
                                    }
                                }
                                0x08 => {}
                                0x01..=0x03 => {
                                    l.signal = kind;
                                    l.sub = arg;
                                    l.end_arg = d & 0xFFFF;
                                    return Stop::Signal;
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                0x13 => self.offset = d << 8,
                0x14 => self.offset = pc,
                0x2A => self.mi[0] = (d & 127) as usize,
                0x3A => self.mi[1] = (d & 15) as usize,
                0x3C => self.mi[2] = (d & 15) as usize,
                0x3E => self.mi[3] = (d & 15) as usize,
                0x40 => self.mi[4] = (d & 15) as usize,
                0x2B => self.matrix(0, d),
                0x3B => self.matrix(1, d),
                0x3D => self.matrix(2, d),
                0x3F => self.matrix(3, d),
                0x41 => self.matrix(4, d),
                0xC4 => self.load_clut(d),
                0xCB => self.tex.epoch += 1,
                0xCC => {}
                0xEA => self.transfer(d),
                _ => {
                    if old != op {
                        self.changed(c);
                    }
                }
            }
        }
    }

    /// L'état de dessin dépend de cette commande : à refaire au prochain tracé.
    fn changed(&mut self, c: usize) {
        match c {
            // Transformation, éclairage : lus à chaque tracé.
            0x12 | 0x17..=0x1B | 0x2C..=0x33 | 0x36..=0x38 | 0x42..=0x4D | 0x51..=0x9A | 0x9B => {}
            _ => self.state = None,
        }
        match c {
            0x1D | 0x1F | 0x50 => self.state = None,
            _ => {}
        }
    }

    fn matrix(&mut self, k: usize, d: u32) {
        let i = self.mi[k];
        let n = [96, 12, 12, 16, 12][k];
        if i < n {
            let v = f24(d);
            self.raw_m[k][i] = d;
            match k {
                0 => self.bones[i] = v,
                1 => self.world[i] = v,
                2 => self.view[i] = v,
                3 => self.proj[i] = v,
                _ => self.texm[i] = v,
            }
        }
        self.mi[k] = i + 1;
    }

    fn load_clut(&mut self, d: u32) {
        let addr = self.c(0xB0) | (self.c(0xB1) << 8 & 0x0F00_0000);
        let n = ((d & 0x3F) * 32).min(1024);
        self.flush_if_overlap(addr, n);
        if let Some(g) = self.gpu.as_mut() {
            g.why = "palette";
            g.need_mem(addr, n);
        }
        let s = self.mem.slice(addr, n);
        self.clut[..s.len()].copy_from_slice(s);
        let l = s.len();
        self.clut[l..].fill(0);
        self.clut_hash = crate::jit::hash_fast(&self.clut);
        self.cost += n as u64 / 4;
        self.state = None;
    }

    /// Copie de blocs.
    fn transfer(&mut self, d: u32) {
        let src = self.c(0xB2) | (self.c(0xB3) << 8 & 0x0F00_0000);
        let dst = self.c(0xB4) | (self.c(0xB5) << 8 & 0x0F00_0000);
        let (sw, dw) = (self.c(0xB3) & 0x7F8, self.c(0xB5) & 0x7F8);
        let bpp = if d & 1 != 0 { 4 } else { 2 };
        let (sx, sy) = (self.c(0xEB) & 0x3FF, self.c(0xEB) >> 10 & 0x3FF);
        let (dx, dy) = (self.c(0xEC) & 0x3FF, self.c(0xEC) >> 10 & 0x3FF);
        let (w, h) = ((self.c(0xEE) & 0x3FF) + 1, (self.c(0xEE) >> 10 & 0x3FF) + 1);
        self.flush();
        self.tex.epoch += 1;
        self.tex.content += 1;
        let (src, dst) = (src & !15, dst & !15);
        if let Some(g) = self.gpu.as_mut() {
            // La source revient en mémoire ; la destination y est récrite (les images couvertes sont oubliées).
            g.soft_flush();
            g.why = "copie de blocs";
            g.need_mem(src.wrapping_add((sy * sw + sx) * bpp), (h - 1) * sw * bpp + w * bpp);
            g.mem_write(dst.wrapping_add((dy * dw + dx) * bpp), dw * bpp, w * bpp, h);
        }
        for y in 0..h {
            let a = src.wrapping_add(((sy + y) * sw + sx) * bpp);
            let b = dst.wrapping_add(((dy + y) * dw + dx) * bpp);
            let n = (w * bpp).min(self.mem.room(a)).min(self.mem.room(b));
            if n == 0 {
                continue;
            }
            // Recouvrement possible : copie par memmove.
            unsafe { std::ptr::copy(self.mem.ptr(a), self.mem.ptr(b), n as usize) };
        }
        self.cost += (w * h) as u64;
    }

    /// Tracés en attente exécutés.
    pub fn flush(&mut self) {
        self.r.flush();
        if let Some(g) = self.gpu.as_mut() {
            g.soft_flush();
        }
    }
    /// Tracés exécutés si la zone lue peut être en cours de dessin.
    pub fn flush_if_overlap(&mut self, addr: u32, n: u32) {
        if self.r.pending() && self.r.overlaps(addr, n) {
            self.flush();
            self.tex.epoch += 1;
        }
    }
}
