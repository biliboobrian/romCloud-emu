//! Processeur graphique NV2A : registres, file de commandes (PFIFO), classe 3D « Kelvin » (PGRAPH).
//! Les programmes de sommets et les combineurs sont traduits en code machine ; le dessin est fait par le
//! processeur graphique (`gpu`) ou, à défaut, par le processeur (`raster`).
use std::collections::HashMap;
use std::sync::Arc;

use super::gpu;
use super::ps;
use super::raster::{self, Draw, Sampler, Surface, Tex, Vertex, N_VAR};
use super::vp::{self, VpState, V4};
use crate::jit::{hash_fast, BlockFn, Jit};

pub const BASE: u32 = 0xFD00_0000;
const PMC_INTR: usize = 0x100;
const PMC_INTR_EN: usize = 0x140;
const PCRTC_INTR: usize = 0x60_0100;
const PCRTC_INTR_EN: usize = 0x60_0140;
const PCRTC_START: usize = 0x60_0800;
const PGRAPH_INTR: usize = 0x40_0100;
const PGRAPH_NSOURCE: usize = 0x40_0108;
const PGRAPH_INTR_EN: usize = 0x40_0140;
const PGRAPH_SURFACE: usize = 0x40_0710;
const PGRAPH_INCREMENT: usize = 0x40_071C;
/// Bit 0 : la file alimente PGRAPH (le gestionnaire d interruption la suspend).
const PGRAPH_FIFO: usize = 0x40_0720;
const PTIMER_0: usize = 0x9400;
const PTIMER_1: usize = 0x9410;
const DMA_PUT: usize = 0x3240;
const DMA_GET: usize = 0x3244;
const PRAMIN: usize = 0x70_0000;
const USER: usize = 0x80_0000;
/// Mode d'affichage posé par le noyau (registres libres).
pub const DISP_MODE: usize = 0x68_1000;
pub const DISP_FORMAT: usize = 0x68_1004;
pub const DISP_PITCH: usize = 0x68_1008;

/// Attribut lu en mémoire : numéro, type, taille, adresse du premier, écart, octets.
#[derive(Clone, Copy)]
struct Array {
    k: usize,
    ty: u32,
    size: u32,
    base: u32,
    stride: u32,
    len: usize,
}

pub struct Nv2a {
    regs: Vec<u32>,
    pub ram: usize,
    pub ram_len: usize,
    /// Méthodes de la classe 3D (registres bruts).
    m: Vec<u32>,
    sub_class: [u32; 8],
    sub_obj: [u32; 8],
    blit: [u32; 0x100],
    surf2d: [u32; 0x100],
    /// Méthode en cours de lecture dans la file.
    method: u32,
    subch: u32,
    count: u32,
    inc: bool,
    ret: u32,
    stall_intr: bool,
    stall_flip: bool,
    /// Programme de sommets et constantes.
    vp_code: Vec<[u32; 4]>,
    vp_load: usize,
    const_load: usize,
    vp: Box<VpState>,
    vp_cache: HashMap<u64, BlockFn>,
    vp_key: Option<u64>,
    /// Le programme en cours n'écrit pas de constante : un même sommet donne toujours le même résultat.
    vp_pure: bool,
    ps_cache: HashMap<ps::Config, BlockFn>,
    jit: Jit,
    key: u32,
    /// Dessin en cours (BEGIN).
    prim: u32,
    /// Sommets calculés, et numéros dans cette liste des sommets cités, dans l'ordre.
    verts: Vec<Vertex>,
    ind: Vec<u32>,
    /// Attributs lus en mémoire (vide : à refaire), et sommets déjà calculés avec les réglages en cours : marque et
    /// place de chaque numéro.
    arrays: Vec<Array>,
    seen: Vec<(u32, u32)>,
    mark: u32,
    /// Dernier numéro repris sans lire ses attributs (ils restent les attributs courants).
    stale: Option<u32>,
    /// Essais : tout recalculer à chaque citation.
    pub no_reuse: bool,
    inline: Vec<u32>,
    tex_cache: HashMap<(u32, u32, u32, u32, u32), (u64, u64, Arc<Tex>)>,
    pub frame: u64,
    pub vblanks: u64,
    pub draws: u64,
    pub pixels: u64,
    pub triangles: u64,
    pub unknown: HashMap<u32, u32>,
    pub timer: u64,
    threads: usize,
    lut: Vec<[u8; 3]>,
    lut_at: usize,
    pub cr: [u8; 256],
    cr_at: usize,
    pub trace: bool,
    /// Durée du dessin (ns).
    pub draw_ns: u64,
    pub interp: bool,
    running: bool,
    /// Dessin sur le processeur graphique (None : dessin logiciel).
    pub gpu: Option<Box<gpu::Gpu>>,
    /// Tracés encore à compter pixel par pixel (compte rendu demandé par le programme) : dessin logiciel.
    counting: u32,
}

// SAFETY : la machine n'est utilisée que par un fil à la fois ; `ram` pointe dans sa propre mémoire.
unsafe impl Send for Nv2a {}

impl Nv2a {
    pub fn new(ram: usize, ram_len: usize) -> Result<Nv2a, String> {
        let mut g = Nv2a {
            regs: vec![0; 0x100_0000 / 4],
            ram,
            ram_len,
            m: vec![0; 0x2000 / 4],
            sub_class: [0; 8],
            sub_obj: [0; 8],
            blit: [0; 0x100],
            surf2d: [0; 0x100],
            method: 0,
            subch: 0,
            count: 0,
            inc: true,
            ret: 0,
            stall_intr: false,
            stall_flip: false,
            vp_code: vec![[0; 4]; 136],
            vp_load: 0,
            const_load: 0,
            vp: VpState::new(),
            vp_cache: HashMap::new(),
            vp_key: None,
            vp_pure: false,
            ps_cache: HashMap::new(),
            jit: Jit::new(None, 0)?,
            key: 0,
            prim: 0,
            verts: Vec::new(),
            ind: Vec::new(),
            arrays: Vec::new(),
            seen: Vec::new(),
            mark: 1,
            stale: None,
            no_reuse: false,
            inline: Vec::new(),
            tex_cache: HashMap::new(),
            frame: 0,
            vblanks: 0,
            draws: 0,
            pixels: 0,
            triangles: 0,
            unknown: HashMap::new(),
            timer: 0,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(8),
            lut: (0..256).map(|k| [k as u8; 3]).collect(),
            lut_at: 0,
            cr: [0; 256],
            cr_at: 0,
            trace: std::env::var_os("XBOX_GPU_TRACE").is_some(),
            draw_ns: 0,
            interp: std::env::var_os("XBOX_GPU_INTERP").is_some(),
            running: false,
            gpu: None,
            counting: 0,
        };
        g.regs[0] = 0x02A0_00A1; // puce NV2A
        g.regs[0x680500 / 4] = 0x0001_1C01; // PLL : 233 MHz
        g.regs[0x100200 / 4] = 0x0307_0003; // PFB_CFG0 : 4 partitions
        g.regs[0x100204 / 4] = 0x11448000;
        g.regs[0x10020C / 4] = ram_len as u32;
        g.regs[0x1214 / 4] = 0;
        g.regs[PGRAPH_FIFO / 4] = 1;
        g.m[0x2C0 / 4] = 0xFFFF_0000;
        Ok(g)
    }

    // --- Registres ---
    pub fn read(&mut self, addr: u32, size: u32) -> u32 {
        let a = (addr - BASE) as usize;
        match a {
            0x601_3D4..=0x601_3D5 | 0x6013DA => {
                return match a {
                    0x6013D5 => self.cr[self.cr_at] as u32,
                    0x6013D4 => self.cr_at as u32,
                    _ => 0x08 * (self.vblanks & 1) as u32,
                };
            }
            _ => {}
        }
        let w = a & !3;
        let v = match w {
            PMC_INTR => self.pmc_intr(),
            0x40_0700 => 0, // PGRAPH inoccupé
            0x10_0410 => self.regs[w / 4] & !0x1_0000,
            0x3214 | 0x2400 => 0x10, // files vides
            0x3220 => self.regs[w / 4] & !0x10,
            PTIMER_0 => (self.timer as u32) << 5,
            PTIMER_1 => (self.timer >> 27) as u32 & 0x1FFF_FFFF,
            0x40_1A88 => self.m[0x1D8C / 4],
            0x40_186C => self.m[0x1D90 / 4],
            _ if (USER..USER + 0x80_0000).contains(&w) => match w & 0xFFFF {
                0x40 => self.regs[DMA_PUT / 4],
                0x44 => self.regs[DMA_GET / 4],
                _ => self.regs[w / 4],
            },
            _ => self.regs[w / 4],
        };
        match size {
            1 => v >> (8 * (a & 3)) & 0xFF,
            2 => v >> (8 * (a & 2)) & 0xFFFF,
            _ => v,
        }
    }
    pub fn write(&mut self, addr: u32, size: u32, v: u32) {
        let a = (addr - BASE) as usize;
        if size < 4 {
            match a {
                0x6013D4 => {
                    self.cr_at = v as usize & 255;
                    return;
                }
                0x6013D5 => {
                    self.cr[self.cr_at] = v as u8;
                    return;
                }
                0x6813C8 => {
                    self.lut_at = (v as usize & 255) * 3;
                    return;
                }
                0x6813C9 => {
                    let (i, c) = (self.lut_at / 3 % 256, self.lut_at % 3);
                    self.lut[i][c] = v as u8;
                    self.lut_at += 1;
                    return;
                }
                _ => {}
            }
            let w = a & !3;
            let sh = 8 * (a & 3) as u32;
            let mask = (if size == 1 { 0xFF } else { 0xFFFF }) << sh;
            let n = self.regs[w / 4] & !mask | v << sh & mask;
            return self.write(BASE + w as u32, 4, n);
        }
        let w = a & !3;
        match w {
            PMC_INTR => {}
            PCRTC_INTR | 0x9100 | 0x2100 | 0x8100 => {
                self.regs[w / 4] &= !v;
            }
            PGRAPH_INTR => {
                self.regs[w / 4] &= !v;
                if self.regs[w / 4] == 0 {
                    self.regs[PGRAPH_NSOURCE / 4] = 0;
                    self.stall_intr = false;
                }
                self.pump();
            }
            PGRAPH_INCREMENT => {
                if v & 2 != 0 {
                    // Image suivante : avance du lecteur.
                    let s = self.regs[PGRAPH_SURFACE / 4];
                    let modulo = (s >> 6 & 7).max(1);
                    let r = ((s & 7) + 1) % modulo;
                    self.regs[PGRAPH_SURFACE / 4] = s & !7 | r;
                    self.frame += 1;
                    self.pump();
                }
                self.regs[w / 4] = 0;
            }
            DMA_PUT => {
                self.regs[DMA_PUT / 4] = v;
                self.pump();
            }
            PGRAPH_FIFO | 0x3220 | 0x3200 | 0x3250 | 0x3240..=0x3247 => {
                self.regs[w / 4] = v;
                self.pump();
            }
            0x40_1A88 => self.m[0x1D8C / 4] = v,
            0x40_186C => self.m[0x1D90 / 4] = v,
            _ if (USER..USER + 0x80_0000).contains(&w) => {
                if w & 0xFFFF == 0x40 {
                    self.regs[DMA_PUT / 4] = v;
                    self.pump();
                } else if w & 0xFFFF != 0x44 {
                    self.regs[w / 4] = v;
                }
            }
            _ => self.regs[w / 4] = v,
        }
    }
    fn pmc_intr(&self) -> u32 {
        let r = |a: usize| self.regs[a / 4];
        let mut v = 0;
        if r(PCRTC_INTR) & r(PCRTC_INTR_EN) != 0 {
            v |= 1 << 24;
        }
        if r(PGRAPH_INTR) & r(PGRAPH_INTR_EN) != 0 {
            v |= 1 << 12;
        }
        if r(0x2100) & r(0x2140) != 0 {
            v |= 1 << 8;
        }
        if r(0x9100) & r(0x9140) != 0 {
            v |= 1 << 20;
        }
        v
    }
    /// Ligne d'interruption active ?
    pub fn irq(&self) -> bool {
        self.pmc_intr() != 0 && self.regs[PMC_INTR_EN / 4] & 1 != 0
    }
    pub fn vblank(&mut self) {
        self.vblanks += 1;
        self.regs[PCRTC_INTR / 4] |= 1;
        self.pump();
    }

    // --- Mémoire ---
    pub fn rd32(&self, a: u32) -> u32 {
        let a = a as usize & 0x0FFF_FFFC;
        if a + 4 > self.ram_len {
            return 0;
        }
        // SAFETY : borne vérifiée.
        unsafe { ((self.ram + a) as *const u32).read_unaligned() }
    }
    fn wr32(&mut self, a: u32, v: u32) {
        let a = a as usize & 0x0FFF_FFFC;
        if a + 4 <= self.ram_len {
            // SAFETY : borne vérifiée.
            unsafe { ((self.ram + a) as *mut u32).write_unaligned(v) }
        }
    }
    fn slice(&self, a: u32, n: usize) -> &[u8] {
        let a = (a as usize & 0x0FFF_FFFF).min(self.ram_len);
        let n = n.min(self.ram_len - a);
        // SAFETY : borne vérifiée.
        unsafe { std::slice::from_raw_parts((self.ram + a) as *const u8, n) }
    }
    /// Objet d'une poignée (table RAMHT) : adresse de son instance dans PRAMIN.
    fn object(&self, handle: u32) -> Option<usize> {
        let ht = self.regs[0x2210 / 4];
        let base = ((ht >> 4 & 0x1F) << 12) as usize;
        let size = 1usize << ((ht >> 16 & 3) + 12);
        for k in 0..size / 8 {
            let a = PRAMIN + base + 8 * k;
            if self.regs[a / 4] == handle && self.regs[a / 4 + 1] >> 31 != 0 {
                return Some(((self.regs[a / 4 + 1] & 0xFFFF) << 4) as usize);
            }
        }
        None
    }
    /// Adresse de base d'un objet DMA.
    fn dma(&self, handle: u32) -> u32 {
        match self.object(handle) {
            Some(i) => {
                let a = (PRAMIN + i) / 4;
                (self.regs[a + 2] & 0xFFFF_F000).wrapping_add(self.regs[a] >> 20) & 0x0FFF_FFFF
            }
            None => 0,
        }
    }

    // --- File de commandes ---
    pub fn pump(&mut self) {
        if self.running {
            return;
        }
        self.running = true;
        // Le programme a pu changer la mémoire ou les tables depuis.
        self.settle();
        let mut guard = 0u64;
        while !self.stall_intr && self.regs[PGRAPH_FIFO / 4] & 1 != 0 && !self.stall_flip_now() {
            let (get, put) = (self.regs[DMA_GET / 4], self.regs[DMA_PUT / 4]);
            if get == put {
                break;
            }
            guard += 1;
            if guard > 50_000_000 {
                break;
            }
            let w = self.rd32(get);
            let mut next = get.wrapping_add(4);
            if self.count > 0 {
                let (m, s) = (self.method, self.subch);
                self.count -= 1;
                if self.inc {
                    self.method += 4;
                }
                self.regs[DMA_GET / 4] = next;
                self.exec(s, m, w);
                continue;
            }
            if w & 0xE000_0003 == 0x2000_0000 {
                next = w & 0x1FFF_FFFF;
            } else if w & 3 == 1 {
                next = w & 0xFFFF_FFFC;
            } else if w & 3 == 2 {
                self.ret = next;
                next = w & 0xFFFF_FFFC;
            } else if w == 0x0002_0000 {
                next = self.ret;
            } else if w & 0xE003_0003 == 0 || w & 0xE003_0003 == 0x4000_0000 {
                self.inc = w & 0x4000_0000 == 0;
                self.count = w >> 18 & 0x7FF;
                self.subch = w >> 13 & 7;
                self.method = w & 0x1FFC;
            } else {
                // Donnée invalide : interruption de la file.
                *self.unknown.entry(0xFFFF_0000).or_default() += 1;
                self.regs[0x2100 / 4] |= 0x1000;
                self.regs[DMA_GET / 4] = put;
                break;
            }
            self.regs[DMA_GET / 4] = next;
        }
        self.running = false;
    }
    fn stall_flip_now(&mut self) -> bool {
        if self.stall_flip {
            let s = self.regs[PGRAPH_SURFACE / 4];
            if s & 7 != s >> 3 & 7 || s >> 6 & 7 == 0 {
                self.stall_flip = false;
            }
        }
        self.stall_flip
    }

    fn exec(&mut self, sub: u32, m: u32, v: u32) {
        let s = sub as usize;
        if m == 0 {
            self.sub_obj[s] = v;
            self.sub_class[s] = self.object(v).map_or(0, |i| self.regs[(PRAMIN + i) / 4] & 0xFF);
            return;
        }
        match self.sub_class[s] {
            0x97 => self.kelvin(m, v),
            0x62 => self.surf2d[(m / 4) as usize & 0xFF] = v,
            0x9F | 0x5F => {
                self.blit[(m / 4) as usize & 0xFF] = v;
                if m == 0x308 {
                    self.do_blit();
                }
            }
            _ => {}
        }
    }

    pub(in crate::xbox) fn kelvin(&mut self, m: u32, v: u32) {
        let i = (m / 4) as usize;
        if !matches!(m, 0x1800 | 0x1808 | 0x1810) {
            self.settle();
        }
        match m {
            0x100 => {
                // NO_OPERATION avec paramètre : interruption logicielle.
                if v != 0 {
                    self.regs[PGRAPH_INTR / 4] |= 1 << 20;
                    self.regs[PGRAPH_NSOURCE / 4] |= 1;
                    self.regs[0x40_0704 / 4] = m;
                    self.regs[0x40_0708 / 4] = v;
                    self.regs[0x40_014C / 4] = 0x97;
                    if self.regs[PGRAPH_INTR_EN / 4] != 0 {
                        self.stall_intr = true;
                    }
                }
            }
            0x110 => {}
            0x120 => self.flip_set(0, v),
            0x124 => self.flip_set(3, v),
            0x128 => self.flip_set(6, v),
            0x12C => {
                let s = self.regs[PGRAPH_SURFACE / 4];
                let w = ((s >> 3 & 7) + 1) % (s >> 6 & 7).max(1);
                self.regs[PGRAPH_SURFACE / 4] = s & !0x38 | w << 3;
            }
            0x130 => self.stall_flip = true,
            0x17FC => self.begin_end(v),
            0x1800 => {
                self.element(v & 0xFFFF);
                self.element(v >> 16);
            }
            0x1808 => self.element(v),
            0x1810 => {
                let (first, n) = (v & 0xFF_FFFF, (v >> 24) + 1);
                for k in 0..n {
                    self.element(first + k);
                }
            }
            0x1818 => self.inline.push(v),
            0x1D94 => self.clear(v),
            0xB00..=0xB7C => {
                if self.vp_load < 136 {
                    self.vp_code[self.vp_load][(i - 0xB00 / 4) & 3] = v;
                    self.vp_key = None;
                }
                if i & 3 == 3 {
                    self.vp_load += 1;
                }
            }
            0xB80..=0xBFC => {
                if self.const_load < 192 {
                    self.vp.c[self.const_load][(i - 0xB80 / 4) & 3] = f32::from_bits(v);
                }
                if i & 3 == 3 {
                    self.const_load += 1;
                }
            }
            0x1E9C => self.vp_load = v as usize,
            0x1EA4 => self.const_load = v as usize,
            0x1D70 => {
                let a = self.dma(self.m[0x1A4 / 4]).wrapping_add(self.m[0x1D6C / 4]);
                self.wr32(a, v);
            }
            0x17D0 => {
                // Compte rendu : date, pixels dessinés, état.
                let a = self.dma(self.m[0x1A8 / 4]).wrapping_add(v & 0xFF_FFFF);
                let (t, n) = (self.timer, self.pixels as u32);
                self.counting = 0;
                self.wr32(a, t as u32);
                self.wr32(a + 4, (t >> 32) as u32);
                self.wr32(a + 8, n);
                self.wr32(a + 12, 0);
            }
            0x17C8 => {
                // Le compte des pixels n'existe que dans le dessin logiciel : il sert jusqu'au compte rendu.
                self.pixels = 0;
                self.counting = 256;
            }
            _ => {
                self.m[i] = v;
                match m {
                    0xA20..=0xA2C => self.vp.c[59][i & 3] = f32::from_bits(v),
                    0xAF0..=0xAFC => self.vp.c[58][i & 3] = f32::from_bits(v),
                    0x1500..=0x1A00 | 0x1A04..=0x1AFC => self.immediate(m, v),
                    0x1EA0 => self.vp_key = None,
                    _ => {}
                }
            }
        }
    }
    fn flip_set(&mut self, at: u32, v: u32) {
        let s = self.regs[PGRAPH_SURFACE / 4];
        self.regs[PGRAPH_SURFACE / 4] = s & !(7 << at) | (v & 7) << at;
    }

    // --- Sommets ---
    fn begin_end(&mut self, v: u32) {
        if v != 0 {
            self.prim = v;
            self.verts.clear();
            self.ind.clear();
            self.inline.clear();
            return;
        }
        if !self.inline.is_empty() {
            let data = std::mem::take(&mut self.inline);
            let stride: usize = (0..16)
                .map(|k| {
                    let f = self.m[0x1760 / 4 + k];
                    attr_size(f & 15, f >> 4 & 15)
                })
                .sum();
            if stride > 0 {
                let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
                for v in bytes.chunks_exact(stride) {
                    let mut at = 0;
                    for k in 0..16 {
                        let f = self.m[0x1760 / 4 + k];
                        let n = attr_size(f & 15, f >> 4 & 15);
                        if n > 0 {
                            self.vp.v[k] = attr(f & 15, f >> 4 & 15, &v[at..at + n]);
                            at += n;
                        }
                    }
                    self.emit();
                }
            }
        }
        self.flush();
        self.prim = 0;
    }
    /// Réglage ou mémoire changés : plus rien à reprendre des sommets calculés.
    fn settle(&mut self) {
        if self.arrays.is_empty() && self.stale.is_none() {
            return;
        }
        if let Some(n) = self.stale.take() {
            self.load(n);
        }
        self.arrays.clear();
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.seen.clear();
            self.mark = 1;
        }
    }
    /// Attributs du sommet numéro `n` des tableaux.
    fn load(&mut self, n: u32) {
        for j in 0..self.arrays.len() {
            let t = self.arrays[j];
            let mut b = [0u8; 16];
            let s = self.slice(t.base.wrapping_add(n.wrapping_mul(t.stride)), t.len);
            b[..s.len()].copy_from_slice(s);
            self.vp.v[t.k] = attr(t.ty, t.size, &b[..t.len]);
        }
    }
    /// Sommet numéro `n` des tableaux.
    fn element(&mut self, n: u32) {
        if self.arrays.is_empty() {
            let (da, db) = (self.m[0x19C / 4], self.m[0x1A0 / 4]);
            let (mut a, mut b) = (None, None);
            for k in 0..16 {
                let f = self.m[0x1760 / 4 + k];
                let (ty, size, stride) = (f & 15, f >> 4 & 15, f >> 8);
                if size == 0 {
                    continue;
                }
                let o = self.m[0x1720 / 4 + k];
                let base = if o >> 31 != 0 { *b.get_or_insert_with(|| self.dma(db)) } else { *a.get_or_insert_with(|| self.dma(da)) };
                self.arrays.push(Array { k, ty, size, base: base.wrapping_add(o & 0x7FFF_FFFF), stride, len: attr_size(ty, size) });
            }
        }
        // Sommet déjà calculé avec ces réglages (chaque sommet d'un maillage sert à plusieurs triangles).
        if n < 1 << 20 && !self.no_reuse && self.prim != 0 && !self.arrays.is_empty() {
            let k = n as usize;
            if k >= self.seen.len() {
                self.seen.resize((k + 1).next_power_of_two(), (0, 0));
            }
            if self.seen[k].0 == self.mark {
                self.ind.push(self.seen[k].1);
                self.stale = Some(n);
                return;
            }
            self.seen[k] = (self.mark, self.verts.len() as u32);
        }
        self.stale = None;
        self.load(n);
        self.emit();
    }
    /// Données immédiates d'un sommet.
    fn immediate(&mut self, m: u32, v: u32) {
        let f = f32::from_bits(v);
        let un = |k: u32| (v >> (8 * k) & 0xFF) as f32 / 255.0;
        let s16 = |k: u32| (v >> (16 * k)) as i16 as f32;
        let set = |g: &mut Nv2a, a: usize, c: usize, x: f32| {
            if c == 0 {
                g.vp.v[a] = [x, 0.0, 0.0, 1.0];
            } else {
                g.vp.v[a][c] = x;
            }
        };
        match m {
            0x1500..=0x1508 => {
                set(self, 0, (m as usize - 0x1500) / 4, f);
                if m == 0x1508 {
                    self.emit();
                }
            }
            0x1518..=0x1524 => {
                set(self, 0, (m as usize - 0x1518) / 4, f);
                if m == 0x1524 {
                    self.emit();
                }
            }
            0x1530..=0x1538 => set(self, 2, (m as usize - 0x1530) / 4, f),
            0x1550..=0x155C => set(self, 3, (m as usize - 0x1550) / 4, f),
            0x1560..=0x1568 => set(self, 3, (m as usize - 0x1560) / 4, f),
            0x156C => self.vp.v[3] = [un(0), un(1), un(2), un(3)],
            0x1570..=0x157C => set(self, 4, (m as usize - 0x1570) / 4, f),
            0x1580..=0x1588 => set(self, 4, (m as usize - 0x1580) / 4, f),
            0x158C => self.vp.v[4] = [un(0), un(1), un(2), un(3)],
            0x1698 => self.vp.v[5] = [f, 0.0, 0.0, 1.0],
            0x1590 | 0x1594 | 0x15B8 | 0x15BC | 0x15E0 | 0x15E4 | 0x1608 | 0x160C => {
                let t = ((m - 0x1590) / 0x28) as usize;
                set(self, 9 + t, (m >> 2 & 1) as usize, f);
            }
            0x15A0..=0x15AC => set(self, 9, (m as usize - 0x15A0) / 4, f),
            0x15C8..=0x15D4 => set(self, 10, (m as usize - 0x15C8) / 4, f),
            0x15F0..=0x15FC => set(self, 11, (m as usize - 0x15F0) / 4, f),
            0x1620..=0x162C => set(self, 12, (m as usize - 0x1620) / 4, f),
            // SET_VERTEX_DATA2F_M
            0x1880..=0x18FC => {
                let a = (m as usize - 0x1880) / 8;
                set(self, a, (m >> 2 & 1) as usize, f);
                if a == 0 && m & 4 != 0 {
                    self.emit();
                }
            }
            // SET_VERTEX_DATA2S
            0x1900..=0x193C => {
                let a = (m as usize - 0x1900) / 4;
                self.vp.v[a] = [s16(0), s16(1), 0.0, 1.0];
                if a == 0 {
                    self.emit();
                }
            }
            // SET_VERTEX_DATA4UB
            0x1940..=0x197C => {
                let a = (m as usize - 0x1940) / 4;
                self.vp.v[a] = [un(0), un(1), un(2), un(3)];
                if a == 0 {
                    self.emit();
                }
            }
            // SET_VERTEX_DATA4S_M
            0x1980..=0x19FC => {
                let a = (m as usize - 0x1980) / 8;
                if m & 4 == 0 {
                    self.vp.v[a][0] = s16(0);
                    self.vp.v[a][1] = s16(1);
                } else {
                    self.vp.v[a][2] = s16(0);
                    self.vp.v[a][3] = s16(1);
                    if a == 0 {
                        self.emit();
                    }
                }
            }
            // SET_VERTEX_DATA4F_M
            0x1A00..=0x1AFC => {
                let a = (m as usize - 0x1A00) / 16;
                let c = (m >> 2 & 3) as usize;
                self.vp.v[a][c] = f;
                if a == 0 && c == 3 {
                    self.emit();
                }
            }
            _ => {}
        }
    }
    /// Sommet complet : programme ou chaîne fixe, puis rangé.
    fn emit(&mut self) {
        if self.prim == 0 {
            return;
        }
        let v = if self.m[0x1E94 / 4] & 3 == 2 {
            let v = self.program();
            if !self.vp_pure || self.interp {
                self.mark = self.mark.wrapping_add(1).max(1);
            }
            v
        } else {
            self.fixed()
        };
        self.ind.push(self.verts.len() as u32);
        self.verts.push(v);
    }
    fn program(&mut self) -> Vertex {
        let start = (self.m[0x1EA0 / 4] as usize).min(135);
        self.vp.reset_out();
        if self.interp {
            let code = std::mem::take(&mut self.vp_code);
            vp::run(&code, start, &mut self.vp);
            self.vp_code = code;
        } else {
            let key = match self.vp_key {
                Some(k) => k,
                None => {
                    let end = (start..136).find(|&k| self.vp_code[k][3] & 1 != 0).unwrap_or(135);
                    let b: Vec<u8> = self.vp_code[start..=end].iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
                    let k = hash_fast(&b);
                    self.vp_key = Some(k);
                    self.vp_pure = self.vp_code[start..=end].iter().map(|w| vp::decode(*w)).all(|o| o.orb || o.o_mask == 0);
                    k
                }
            };
            let f = match self.vp_cache.get(&key) {
                Some(f) => *f,
                None => {
                    let func = vp::build(&*self.jit.isa, &self.vp_code, start);
                    self.key += 1;
                    let f = self.jit.compile_code(self.key, func).expect("programme de sommets").0;
                    self.vp_cache.insert(key, f);
                    f
                }
            };
            // SAFETY : code traduit pour cet état.
            unsafe { f(&mut *self.vp as *mut VpState as *mut u8) };
        }
        let o = &self.vp.o;
        let mut var = [0.0; N_VAR];
        var[..4].copy_from_slice(&o[3]);
        var[4..8].copy_from_slice(&o[4]);
        for t in 0..4 {
            var[8 + 4 * t..12 + 4 * t].copy_from_slice(&o[9 + t]);
        }
        var[24] = self.fog(o[5][0]);
        Vertex { x: o[0][0], y: o[0][1], z: o[0][2], w: if o[0][3] == 0.0 { 1.0 } else { o[0][3] }, var }
    }
    fn fog(&self, d: f32) -> f32 {
        if self.m[0x2A4 / 4] == 0 {
            return 1.0;
        }
        let (b, s) = (f32::from_bits(self.m[0x9C0 / 4]), f32::from_bits(self.m[0x9C4 / 4]));
        let d = if self.m[0x29C / 4] & 0xFF >= 2 && self.m[0x29C / 4] < 0x900 { d.abs() } else { d };
        match self.m[0x29C / 4] {
            0x800 | 0x802 => b + (d * s * 16.0).exp2() - 1.5,
            0x801 | 0x803 => b + (-(d * s * 32.0).powi(2)).exp2() - 1.5,
            _ => b + d * s - 1.0,
        }
        .clamp(0.0, 1.0)
    }
    /// Chaîne fixe : transformation, éclairage simple, coordonnées de texture.
    fn fixed(&mut self) -> Vertex {
        let m = |a: usize, k: usize| f32::from_bits(self.m[a / 4 + k]);
        let mul = |a: usize, v: V4| -> V4 { std::array::from_fn(|r| (0..4).map(|c| m(a, 4 * r + c) * v[c]).sum()) };
        let v = &self.vp.v;
        let p = mul(0x680, v[0]);
        let w = if p[3] == 0.0 { 1.0 } else { p[3] };
        let off: V4 = std::array::from_fn(|k| f32::from_bits(self.m[0xA20 / 4 + k]));
        let mut diffuse = v[3];
        let mut spec = v[4];
        let eye = mul(0x480, v[0]);
        if self.m[0x314 / 4] != 0 {
            let inv = |r: usize, c: usize| m(0x580, 4 * r + c);
            let n = v[2];
            let mut nn: [f32; 3] = std::array::from_fn(|r| (0..3).map(|c| inv(r, c) * n[c]).sum());
            if self.m[0x3A4 / 4] != 0 {
                let l = nn.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
                nn = nn.map(|x| x / l);
            }
            let mut c: [f32; 3] = std::array::from_fn(|k| m(0xA10, k) + m(0x3A8, k) * 0.0);
            let mut s = [0.0f32; 3];
            for l in 0..8 {
                let b = 0x1000 + 0x80 * l;
                let dir: [f32; 3];
                let mut att = 1.0;
                match self.m[0x3BC / 4] >> (2 * l) & 3 {
                    0 => continue,
                    1 => dir = std::array::from_fn(|k| m(b + 0x34, k)),
                    _ => {
                        let d: [f32; 3] = std::array::from_fn(|k| m(b + 0x5C, k) - eye[k]);
                        let len = d.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-20);
                        if len > m(b + 0x24, 0) {
                            continue;
                        }
                        dir = d.map(|x| x / len);
                        att = 1.0 / (m(b + 0x68, 0) + m(b + 0x68, 1) * len + m(b + 0x68, 2) * len * len).max(1e-20);
                    }
                }
                let nl = (0..3).map(|k| nn[k] * dir[k]).sum::<f32>().max(0.0);
                let h: [f32; 3] = std::array::from_fn(|k| m(b + 0x28, k));
                let nh = (0..3).map(|k| nn[k] * h[k]).sum::<f32>().max(0.0);
                for k in 0..3 {
                    c[k] += att * (m(b, k) + m(b + 0xC, k) * nl);
                    s[k] += if nl > 0.0 { att * m(b + 0x18, k) * nh.powi(16) } else { 0.0 };
                }
            }
            diffuse = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0), m(0x3B4, 0)];
            if self.m[0x3B8 / 4] != 0 {
                spec = [s[0].clamp(0.0, 1.0), s[1].clamp(0.0, 1.0), s[2].clamp(0.0, 1.0), 0.0];
            }
        }
        let mut var = [0.0; N_VAR];
        var[..4].copy_from_slice(&diffuse);
        var[4..8].copy_from_slice(&spec);
        for t in 0..4 {
            let tc = if self.m[0x420 / 4 + t] != 0 { mul(0x6C0 + 0x40 * t, v[9 + t]) } else { v[9 + t] };
            var[8 + 4 * t..12 + 4 * t].copy_from_slice(&tc);
        }
        let d = match self.m[0x2A0 / 4] {
            0 => v[4][3],
            1 | 2 => eye[2].abs(),
            _ => v[5][0],
        };
        var[24] = self.fog(d);
        Vertex { x: p[0] / w + off[0], y: p[1] / w + off[1], z: p[2] / w + off[2], w, var }
    }

    /// Assemble les primitives et les dessine.
    fn flush(&mut self) {
        let t0 = std::time::Instant::now();
        let mut v = std::mem::take(&mut self.verts);
        let e = std::mem::take(&mut self.ind);
        let n = e.len();
        // Triangles : numéros de sommets.
        let mut t: Vec<[u32; 3]> = Vec::new();
        match self.prim {
            5 => t.extend(e.chunks_exact(3).map(|c| [c[0], c[1], c[2]])),
            6 => t.extend((2..n).map(|k| if k & 1 == 0 { [e[k - 2], e[k - 1], e[k]] } else { [e[k - 1], e[k - 2], e[k]] })),
            7 | 10 => t.extend((2..n).map(|k| [e[0], e[k - 1], e[k]])),
            8 => t.extend(e.chunks_exact(4).flat_map(|c| [[c[0], c[1], c[2]], [c[0], c[2], c[3]]])),
            9 => t.extend((0..n.saturating_sub(2) / 2).flat_map(|k| {
                let q = &e[2 * k..2 * k + 4];
                [[q[0], q[1], q[2]], [q[2], q[1], q[3]]]
            })),
            1 => {
                // Points : carrés de la taille demandée.
                let s = (self.m[0x43C / 4] as f32 / 8.0).max(1.0) * 0.5;
                for &p in &e {
                    let p = v[p as usize];
                    let at = v.len() as u32;
                    for (dx, dy, tu, tv) in [(-1.0, -1.0, 0.0, 0.0), (1.0, -1.0, 1.0, 0.0), (1.0, 1.0, 1.0, 1.0), (-1.0, 1.0, 0.0, 1.0)] {
                        let mut q = p;
                        q.x += dx * s;
                        q.y += dy * s;
                        if self.m[0x31C / 4] != 0 {
                            q.var[20] = tu;
                            q.var[21] = tv;
                        }
                        v.push(q);
                    }
                    t.push([at, at + 1, at + 2]);
                    t.push([at, at + 2, at + 3]);
                }
            }
            2 | 3 | 4 => {
                let mut lines: Vec<(u32, u32)> = match self.prim {
                    2 => e.chunks_exact(2).map(|c| (c[0], c[1])).collect(),
                    _ => (1..n).map(|k| (e[k - 1], e[k])).collect(),
                };
                if self.prim == 3 && n > 2 {
                    lines.push((e[n - 1], e[0]));
                }
                for (a, b) in lines {
                    // Ligne d'un pixel de large : deux triangles.
                    let (a, b) = (v[a as usize], v[b as usize]);
                    let (dx, dy) = (b.x - a.x, b.y - a.y);
                    let (ox, oy) = if dx.abs() >= dy.abs() { (0.0, 0.5) } else { (0.5, 0.0) };
                    let q = |p: Vertex, s: f32| Vertex { x: p.x + s * ox, y: p.y + s * oy, ..p };
                    let at = v.len() as u32;
                    v.extend([q(a, -1.0), q(b, -1.0), q(b, 1.0), q(a, 1.0)]);
                    t.push([at, at + 1, at + 2]);
                    t.push([at, at + 2, at + 3]);
                }
            }
            _ => {}
        }
        // Faces cachées (aire signée à l'écran, axe y vers le bas).
        let filled = self.prim >= 5;
        if filled && self.m[0x308 / 4] != 0 {
            let ccw_front = self.m[0x3A0 / 4] == 0x901;
            let cull = self.m[0x39C / 4];
            t.retain(|q| {
                let q = q.map(|i| &v[i as usize]);
                if q.iter().any(|p| p.w < 0.0) {
                    return true;
                }
                let a = (q[1].x - q[0].x) * (q[2].y - q[0].y) - (q[2].x - q[0].x) * (q[1].y - q[0].y);
                // a > 0 : sens des aiguilles d'une montre à l'écran.
                let front = (a < 0.0) == ccw_front;
                match cull {
                    0x404 => !front,
                    0x405 => front,
                    _ => false,
                }
            });
        }
        clip_near(&mut v, &mut t);
        self.triangles += t.len() as u64;
        if t.is_empty() {
            (self.verts, self.ind) = (v, e);
            return;
        }
        self.draws += 1;
        if let Some(d) = self.draw_state() {
            if self.trace {
                eprintln!("dessin {} : {} triangles, surface {:x} {}x{}, étages {:?}, premier {:?}", self.draws, t.len(), d.surf.color, d.surf.w, d.surf.h, d.stages, {
                    let p = &v[t[0][0] as usize];
                    (p.x, p.y, p.z, p.w, &p.var[..4])
                });
            }
            let flat = if d.flat { Some(if self.prim == 6 { 2 } else { 0 }) } else { None };
            if let Some(g) = self.gpu.as_mut() {
                if self.counting == 0 && g.draw(&d, &v, &t, flat) {
                    self.draw_ns += t0.elapsed().as_nanos() as u64;
                    (self.verts, self.ind) = (v, e);
                    return;
                }
                self.counting = self.counting.saturating_sub(1);
                g.soft(&d.surf);
            }
            let t: Vec<[Vertex; 3]> = t.iter().map(|q| q.map(|i| v[i as usize])).collect();
            self.pixels += raster::draw(&d, &t, flat, self.threads);
        }
        // Place reprise au tracé suivant.
        (self.verts, self.ind) = (v, e);
        self.draw_ns += t0.elapsed().as_nanos() as u64;
    }

    fn surface(&self) -> Surface {
        let m = |a: usize| self.m[a / 4];
        let f = m(0x208);
        let (ch, cv) = (m(0x200), m(0x204));
        let cd = self.dma(m(0x194)).wrapping_add(m(0x210)) & 0x0FFF_FFFF;
        let zd = self.dma(m(0x198)).wrapping_add(m(0x214)) & 0x0FFF_FFFF;
        Surface {
            color: cd as usize,
            zeta: zd as usize,
            color_pitch: (m(0x20C) & 0xFFFF) as usize,
            zeta_pitch: (m(0x20C) >> 16) as usize,
            color_fmt: f & 15,
            zeta_fmt: f >> 4 & 15,
            swizzled: f >> 8 & 15 == 2,
            log_w: f >> 16 & 0xFF,
            log_h: f >> 24,
            w: ((ch & 0xFFFF) + (ch >> 16)).min(4096) as i32,
            h: ((cv & 0xFFFF) + (cv >> 16)).min(4096) as i32,
        }
    }
    fn draw_state(&mut self) -> Option<Draw> {
        let surf = self.surface();
        if surf.color_fmt == 0 || surf.w <= 0 || surf.h <= 0 || (surf.color_pitch == 0 && !surf.swizzled) {
            return None;
        }
        let mut cfg = ps::Config { control: self.m[0x1E60 / 4] & 0x11_10FF, fin0: self.m[0x288 / 4], fin1: self.m[0x28C / 4], ..Default::default() };
        let mut base = ps::PsState::default();
        let argb = |v: u32| -> V4 { [(v >> 16 & 0xFF) as f32 / 255.0, (v >> 8 & 0xFF) as f32 / 255.0, (v & 0xFF) as f32 / 255.0, (v >> 24) as f32 / 255.0] };
        for k in 0..8 {
            if k < (cfg.control & 15) as usize {
                cfg.color_i[k] = self.m[0xAC0 / 4 + k];
                cfg.color_o[k] = self.m[0x1E40 / 4 + k] & 0xF_FFFF;
                cfg.alpha_i[k] = self.m[0x260 / 4 + k];
                cfg.alpha_o[k] = self.m[0xAA0 / 4 + k] & 0x3_FFFF;
            }
            base.c0[k] = argb(self.m[0xA60 / 4 + k]);
            base.c1[k] = argb(self.m[0xA80 / 4 + k]);
        }
        base.f0 = argb(self.m[0x1E20 / 4]);
        base.f1 = argb(self.m[0x1E24 / 4]);
        let fc = self.m[0x2A8 / 4];
        base.r[3] = [(fc & 0xFF) as f32 / 255.0, (fc >> 8 & 0xFF) as f32 / 255.0, (fc >> 16 & 0xFF) as f32 / 255.0, 1.0];
        let f = match self.ps_cache.get(&cfg) {
            Some(f) => *f,
            None => {
                let func = ps::build(&*self.jit.isa, &cfg);
                self.key += 1;
                let f = self.jit.compile_code(self.key, func).expect("combineurs").0;
                self.ps_cache.insert(cfg, f);
                f
            }
        };
        let prog = self.m[0x1E70 / 4];
        let mut stages: [u32; 4] = std::array::from_fn(|k| prog >> (5 * k) & 31);
        let mut samplers: [Option<Sampler>; 4] = [const { None }; 4];
        let mut bump = [[0.0; 6]; 4];
        for s in 0..4 {
            let b = 0x1B00 / 4 + 16 * s;
            for (j, x) in bump[s].iter_mut().enumerate() {
                *x = f32::from_bits(self.m[b + 10 + j]);
            }
            if stages[s] == 0 {
                continue;
            }
            if self.m[b + 3] >> 30 & 1 == 0 {
                if matches!(stages[s], 1..=3) {
                    stages[s] = 0;
                }
                continue;
            }
            samplers[s] = self.texture(s);
        }
        let m = |a: usize| self.m[a / 4];
        let mut clips = Vec::new();
        for k in 0..8 {
            let (h, v) = (m(0x2C0 + 4 * k), m(0x2E0 + 4 * k));
            if h >> 16 != 0 || v >> 16 != 0 {
                clips.push([(h & 0xFFF) as i32, (v & 0xFFF) as i32, (h >> 16 & 0xFFF) as i32 + 1, (v >> 16 & 0xFFF) as i32 + 1]);
            }
        }
        clips.dedup();
        if clips.len() == 1 && m(0x2B4) == 0 && clips[0][0] <= 0 && clips[0][1] <= 0 && clips[0][2] >= surf.w && clips[0][3] >= surf.h {
            clips.clear();
        }
        let bc = m(0x34C);
        Some(Draw {
            surf,
            ram: self.ram,
            ram_len: self.ram_len,
            ps: f,
            cfg,
            base,
            stages,
            input: m(0x1E78),
            samplers,
            bump,
            clips,
            clip_exclude: m(0x2B4) & 1 != 0,
            depth_test: m(0x30C) != 0,
            depth_write: m(0x35C) != 0,
            depth_func: m(0x354),
            alpha_test: m(0x300) != 0,
            alpha_func: m(0x33C),
            alpha_ref: (m(0x340) & 0xFF) as f32 / 255.0,
            blend: m(0x304) != 0,
            sfactor: m(0x344),
            dfactor: m(0x348),
            equation: m(0x350),
            blend_color: argb(bc),
            color_mask: m(0x358),
            stencil: m(0x32C) != 0,
            st_func: m(0x364),
            st_ref: m(0x368),
            st_mask: m(0x36C),
            st_wmask: m(0x360),
            st_ops: [m(0x370), m(0x374), m(0x378)],
            flat: m(0x37C) == 0x1D00,
            fog: m(0x2A4) != 0,
            z_clip: m(0x1D78) & 1 != 0 && m(0x30C) != 0,
        })
    }

    // --- Effacement ---
    fn clear(&mut self, v: u32) {
        let t0 = std::time::Instant::now();
        let s = self.surface();
        let (h, w) = (self.m[0x1D98 / 4], self.m[0x1D9C / 4]);
        let (x0, x1) = ((h & 0xFFFF) as usize, ((h >> 16) as usize + 1).min(s.w as usize));
        let (y0, y1) = ((w & 0xFFFF) as usize, ((w >> 16) as usize + 1).min(s.h as usize));
        let (c, z) = (self.m[0x1D90 / 4], self.m[0x1D8C / 4]);
        if self.trace {
            eprintln!("effacement {v:x} : {x0},{y0} à {x1},{y1} couleur {c:x} en {:x} pas {:x} format {} ; profondeur {z:x} en {:x} pas {:x} format {}", s.color, s.color_pitch, s.color_fmt, s.zeta, s.zeta_pitch, s.zeta_fmt);
        }
        if let Some(g) = self.gpu.as_mut() {
            if g.clear(&s, v, [x0 as u32, y0 as u32, x1 as u32, y1 as u32], c, z) {
                self.draw_ns += t0.elapsed().as_nanos() as u64;
                return;
            }
            g.soft(&s);
        }
        if v & 0xF0 != 0 && s.color_fmt != 0 {
            let b = Surface::bpp(s.color_fmt);
            let full = v & 0xF0 == 0xF0;
            let mask = raster::write_mask(s.color_fmt, (v >> 7 & 1) << 24 | (v >> 4 & 1) << 16 | (v >> 5 & 1) << 8 | (v >> 6 & 1));
            let pitch = if s.swizzled { b << s.log_w } else { s.color_pitch };
            for y in y0..y1 {
                let a = s.color + y * pitch + x0 * b;
                if x1 <= x0 || a + (x1 - x0) * b > self.ram_len {
                    break;
                }
                // SAFETY : borne vérifiée.
                unsafe {
                    let p = (self.ram + a) as *mut u8;
                    match b {
                        4 => {
                            let r = std::slice::from_raw_parts_mut(p as *mut u32, x1 - x0);
                            if full {
                                r.fill(c);
                            } else {
                                r.iter_mut().for_each(|q| *q = *q & !mask | c & mask);
                            }
                        }
                        2 => {
                            let r = std::slice::from_raw_parts_mut(p as *mut u16, x1 - x0);
                            r.iter_mut().for_each(|q| *q = *q & !(mask as u16) | c as u16 & mask as u16);
                        }
                        _ => std::slice::from_raw_parts_mut(p, x1 - x0).fill(c as u8),
                    }
                }
            }
        }
        if v & 3 != 0 && s.zeta_fmt != 0 && s.zeta_pitch != 0 {
            let b = if s.zeta_fmt == 1 { 2 } else { 4 };
            let mask: u32 = (if v & 1 != 0 { 0xFFFF_FF00 } else { 0 }) | if v & 2 != 0 { 0xFF } else { 0 };
            let pitch = if s.swizzled { b << s.log_w } else { s.zeta_pitch };
            for y in y0..y1 {
                let a = s.zeta + y * pitch + x0 * b;
                if x1 <= x0 || a + (x1 - x0) * b > self.ram_len {
                    break;
                }
                // SAFETY : borne vérifiée.
                unsafe {
                    let p = (self.ram + a) as *mut u8;
                    if b == 4 {
                        let r = std::slice::from_raw_parts_mut(p as *mut u32, x1 - x0);
                        if mask == !0 {
                            r.fill(z);
                        } else {
                            r.iter_mut().for_each(|q| *q = *q & !mask | z & mask);
                        }
                    } else if v & 1 != 0 {
                        std::slice::from_raw_parts_mut(p as *mut u16, x1 - x0).fill(z as u16);
                    }
                }
            }
        }
        self.draw_ns += t0.elapsed().as_nanos() as u64;
    }

    /// Copie de rectangle (NV09F) : la source et la destination viennent de la classe 62.
    fn do_blit(&mut self) {
        let b = |g: &Nv2a, a: usize| g.blit[a / 4];
        let s2 = |g: &Nv2a, a: usize| g.surf2d[a / 4];
        let fmt = s2(self, 0x300);
        let bpp = match fmt {
            1 => 1,
            4 | 2 | 3 => 2,
            _ => 4,
        };
        let (sp, dp) = (s2(self, 0x304) & 0xFFFF, s2(self, 0x304) >> 16);
        let src = self.dma(s2(self, 0x184)).wrapping_add(s2(self, 0x308));
        let dst = self.dma(s2(self, 0x188)).wrapping_add(s2(self, 0x30C));
        let (pi, po, sz) = (b(self, 0x300), b(self, 0x304), b(self, 0x308));
        let (w, h) = ((sz & 0xFFFF) * bpp, sz >> 16);
        if let Some(g) = self.gpu.as_mut() {
            // Source et destination à jour en mémoire (la destination, changée ici, sera renvoyée au besoin).
            let span = |base: u32, at: u32, pitch: u32| ((base.wrapping_add((at >> 16) * pitch) & 0x0FFF_FFFF) as usize, (h * pitch + (at & 0xFFFF) * bpp + w) as usize);
            for (a, n) in [span(src, pi, sp), span(dst, po, dp)] {
                g.need_mem(a, n);
            }
        }
        for y in 0..h {
            let a = src.wrapping_add(((pi >> 16) + y) * sp + (pi & 0xFFFF) * bpp);
            let d = (dst.wrapping_add(((po >> 16) + y) * dp + (po & 0xFFFF) * bpp) & 0x0FFF_FFFF) as usize;
            let line = self.slice(a, w as usize).to_vec();
            if d + line.len() <= self.ram_len {
                // SAFETY : borne vérifiée.
                unsafe { std::ptr::copy_nonoverlapping(line.as_ptr(), (self.ram + d) as *mut u8, line.len()) };
            }
        }
    }

    // --- Textures ---
    fn texture(&mut self, s: usize) -> Option<Sampler> {
        let b = 0x1B00 / 4 + 16 * s;
        let (off, fmt, addr, ctl0, ctl1, filter, rect, pal, border) = (self.m[b], self.m[b + 1], self.m[b + 2], self.m[b + 3], self.m[b + 4], self.m[b + 5], self.m[b + 7], self.m[b + 8], self.m[b + 9]);
        let dma = self.dma(self.m[if fmt & 3 == 2 { 0x188 } else { 0x184 } / 4]);
        let a = dma.wrapping_add(off) & 0x0FFF_FFFF;
        let code = fmt >> 8 & 0xFF;
        let linear = is_linear(code);
        let (w, h, pitch) = if linear { (rect >> 16, rect & 0xFFFF, ctl1 >> 16) } else { (1 << (fmt >> 20 & 15), 1 << (fmt >> 24 & 15), 0) };
        if w == 0 || h == 0 || w > 4096 || h > 4096 {
            return None;
        }
        let faces = if fmt >> 2 & 1 != 0 { 6 } else { 1 };
        let pal_a = if code == 0x0B { self.dma(self.m[if pal & 1 != 0 { 0x188 } else { 0x184 } / 4]).wrapping_add(pal & !0x3F) & 0x0FFF_FFFF } else { 0 };
        let face_size = face_bytes(code, w, h, pitch, fmt >> 16 & 15);
        let n = if faces == 6 { face_size * 6 } else { level_bytes(code, w, h, pitch) };
        let key = (a, fmt, rect, pitch, pal_a | pal & 0xC);
        if let Some(g) = self.gpu.as_mut() {
            // Texture prise dans une surface dessinée : ses octets reviennent d'abord.
            g.need_mem(a as usize, n);
            if code == 0x0B {
                g.need_mem(pal_a as usize, 1024);
            }
        }
        let mut hash = crate::jit::hash_mem(self.slice(a, n));
        if code == 0x0B {
            hash ^= hash_fast(self.slice(pal_a, 1024)).rotate_left(7);
        }
        let hit = self.tex_cache.get(&key).filter(|e| e.0 == hash).map(|e| e.2.clone());
        let tex = match hit {
            Some(t) => t,
            None => {
                let mut px = Vec::with_capacity((w * h * faces) as usize);
                for f in 0..faces {
                    let d = self.slice(a + f * face_size as u32, level_bytes(code, w, h, pitch));
                    let p = self.slice(pal_a, if code == 0x0B { 1024 } else { 0 });
                    decode_tex(code, w, h, pitch, d, p, &mut px);
                }
                let t = Arc::new(Tex { w, h, px, faces, linear_coord: linear });
                if self.tex_cache.len() > 512 {
                    self.tex_cache.clear();
                }
                self.tex_cache.insert(key, (hash, self.vblanks, t.clone()));
                t
            }
        };
        let mag = filter >> 24 & 15;
        Some(Sampler {
            tex,
            wrap: [addr & 15, addr >> 8 & 15],
            smooth: mag == 2 || mag == 4,
            border: [(border >> 16 & 0xFF) as f32 / 255.0, (border >> 8 & 0xFF) as f32 / 255.0, (border & 0xFF) as f32 / 255.0, (border >> 24) as f32 / 255.0],
            alpha_kill: ctl0 >> 2 & 1 != 0,
        })
    }

    /// Image affichée : adresse, taille, pas de ligne, octets par pixel, format.
    fn display(&self) -> (u32, usize, usize, usize, usize, u32) {
        let start = self.regs[PCRTC_START / 4] & 0x0FFF_FFFF;
        let fmt = self.regs[DISP_FORMAT / 4];
        let mode = self.regs[DISP_MODE / 4];
        let (sw, sh) = match mode {
            0x880B_0A02 => (1280, 720),
            0x880E_0C03 => (1920, 1080),
            0x0404_0408.. if mode & 0xFFFF_FF00 == 0x4404_0400 => (720, 480),
            0xC003_0303 => (800, 600),
            0xC004_0404 => (1024, 768),
            _ => (640usize, 480usize),
        };
        let bpp = if fmt == 0x12 || fmt == 0 { 4 } else { 2 };
        let mut pitch = self.regs[DISP_PITCH / 4] as usize;
        if pitch == 0 {
            pitch = sw * bpp;
        }
        (start, sw, sh, pitch, bpp, fmt)
    }

    /// Fin d'image : avec une vue, l'image y reste (processeur graphique) ; sinon elle est rangée dans `out`
    /// (0xAABBGGRR, `w` × `h`).
    pub fn end_frame(&mut self, out: &mut [u32], w: usize, h: usize) {
        self.counting = 0;
        let (start, sw, sh, pitch, bpp, fmt) = self.display();
        let ident = self.lut.iter().enumerate().all(|(k, c)| *c == [k as u8; 3]);
        if let Some(g) = self.gpu.as_mut() {
            let t0 = std::time::Instant::now();
            let shown = g.present(start as usize, sw as u32, sh as u32, pitch, bpp, fmt == 0x10, if ident { None } else { Some(&self.lut) });
            if !shown {
                g.need_mem(start as usize, sh * pitch);
            }
            self.draw_ns += t0.elapsed().as_nanos() as u64;
            if shown {
                return;
            }
        }
        self.scan_out(out, w, h);
        if let Some(v) = self.gpu.as_ref().and_then(|g| g.has_view()) {
            v.upload(out, w as u32, h as u32);
        }
    }

    /// Image affichée, en 0xAABBGGRR, ramenée à `w` × `h`.
    pub fn scan_out(&self, out: &mut [u32], w: usize, h: usize) {
        let (start, sw, sh, pitch, bpp, fmt) = self.display();
        let ident = self.lut.iter().enumerate().all(|(k, c)| *c == [k as u8; 3]);
        for y in 0..h {
            let sy = y * sh / h;
            let line = self.slice(start + (sy * pitch) as u32, sw * bpp);
            for x in 0..w {
                let sx = x * sw / w;
                let p = match line.get(sx * bpp..sx * bpp + bpp) {
                    Some(b) if bpp == 4 => [b[2], b[1], b[0]],
                    Some(b) => {
                        let v = u16::from_le_bytes([b[0], b[1]]) as u32;
                        let e = |c: u32, n: u32| (c * 255 / ((1 << n) - 1)) as u8;
                        if fmt == 0x10 {
                            [e(v >> 10 & 31, 5), e(v >> 5 & 31, 5), e(v & 31, 5)]
                        } else {
                            [e(v >> 11, 5), e(v >> 5 & 63, 6), e(v & 31, 5)]
                        }
                    }
                    None => [0; 3],
                };
                let p = if ident { p } else { std::array::from_fn(|k| self.lut[p[k] as usize][k]) };
                out[y * w + x] = u32::from_le_bytes([p[0], p[1], p[2], 255]);
            }
        }
    }
}

/// Triangles découpés devant l'œil (w > 0) ; les sommets nouveaux vont au bout de `v`.
fn clip_near(v: &mut Vec<Vertex>, t: &mut Vec<[u32; 3]>) {
    const EPS: f32 = 1e-5;
    if v.iter().all(|p| p.w > EPS) {
        return;
    }
    let mut all = Vec::with_capacity(t.len());
    for q in t.iter() {
        let p = q.map(|i| v[i as usize]);
        if p.iter().all(|v| v.w > EPS) {
            all.push(*q);
            continue;
        }
        if p.iter().all(|v| v.w <= EPS) {
            // Programmes qui laissent w = 0 ou négatif partout : déjà à l'écran.
            continue;
        }
        // Retour en coordonnées homogènes, découpe, nouvelle division.
        let hom = p.map(|v| (v, [v.x * v.w, v.y * v.w, v.z * v.w]));
        let (mut out, mut n) = ([0u32; 4], 0);
        for k in 0..3 {
            let (a, b) = (&hom[k], &hom[(k + 1) % 3]);
            if a.0.w > EPS {
                out[n] = q[k];
                n += 1;
            }
            if (a.0.w > EPS) != (b.0.w > EPS) {
                let f = (EPS - a.0.w) / (b.0.w - a.0.w);
                let w = EPS;
                let p: [f32; 3] = std::array::from_fn(|j| (a.1[j] + (b.1[j] - a.1[j]) * f) / w);
                out[n] = v.len() as u32;
                n += 1;
                v.push(Vertex { x: p[0], y: p[1], z: p[2], w, var: std::array::from_fn(|j| a.0.var[j] + (b.0.var[j] - a.0.var[j]) * f) });
            }
        }
        all.extend((2..n).map(|k| [out[0], out[k - 1], out[k]]));
    }
    *t = all;
}

fn attr_size(ty: u32, n: u32) -> usize {
    if n == 0 {
        return 0;
    }
    match ty {
        0 | 4 => 4,
        1 | 5 => (2 * n as usize).next_multiple_of(4),
        2 => 4 * if n == 7 { 3 } else { n as usize },
        6 => 4,
        _ => 0,
    }
}
fn attr(ty: u32, n: u32, b: &[u8]) -> V4 {
    let mut v = [0.0, 0.0, 0.0, 1.0];
    let s = |k: usize| i16::from_le_bytes([b[2 * k], b[2 * k + 1]]) as f32;
    match ty {
        0 => v = [b[2] as f32 / 255.0, b[1] as f32 / 255.0, b[0] as f32 / 255.0, b[3] as f32 / 255.0],
        4 => v = std::array::from_fn(|k| b[k] as f32 / 255.0),
        1 => (0..n.min(4) as usize).for_each(|k| v[k] = (s(k) / 32767.0).max(-1.0)),
        5 => (0..n.min(4) as usize).for_each(|k| v[k] = s(k)),
        2 => {
            let g = |k: usize| f32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
            if n == 7 {
                v = [g(0), g(1), 0.0, g(2)];
            } else {
                (0..n.min(4) as usize).for_each(|k| v[k] = g(k));
            }
        }
        6 => {
            // 11-11-10 signés.
            let w = u32::from_le_bytes(b[..4].try_into().unwrap()) as i32;
            v = [((w << 21) >> 21) as f32 / 1023.0, ((w << 10) >> 21) as f32 / 1023.0, (w >> 22) as f32 / 511.0, 1.0];
        }
        _ => {}
    }
    v
}

fn is_linear(code: u32) -> bool {
    matches!(code, 0x10..=0x18 | 0x1B..=0x26 | 0x2E..=0x31 | 0x35..=0x37 | 0x3D..=0x41)
}
fn texel_bytes(code: u32) -> usize {
    match code {
        0x00 | 0x01 | 0x0B | 0x13 | 0x19 | 0x1B | 0x1F => 1,
        0x06 | 0x07 | 0x12 | 0x1E | 0x2A | 0x2B | 0x2E | 0x2F | 0x3A | 0x3B | 0x3C | 0x3F | 0x40 | 0x41 => 4,
        _ => 2,
    }
}
fn level_bytes(code: u32, w: u32, h: u32, pitch: u32) -> usize {
    match code {
        0x0C => (w.div_ceil(4) * h.div_ceil(4) * 8) as usize,
        0x0E | 0x0F => (w.div_ceil(4) * h.div_ceil(4) * 16) as usize,
        _ if is_linear(code) => (pitch * h) as usize,
        _ => (w * h) as usize * texel_bytes(code),
    }
}
/// Taille d'une face de cube (tous les niveaux), arrondie à 128 octets.
fn face_bytes(code: u32, w: u32, h: u32, pitch: u32, levels: u32) -> usize {
    let mut t = 0;
    for l in 0..levels.max(1) {
        t += level_bytes(code, (w >> l).max(1), (h >> l).max(1), pitch);
    }
    t.next_multiple_of(128)
}

fn decode_tex(code: u32, w: u32, h: u32, pitch: u32, d: &[u8], pal: &[u8], out: &mut Vec<u32>) {
    let rgba = |r: u32, g: u32, b: u32, a: u32| r | g << 8 | b << 16 | a << 24;
    let e5 = |v: u32| v << 3 | v >> 2;
    let e6 = |v: u32| v << 2 | v >> 4;
    let e4 = |v: u32| v * 17;
    if matches!(code, 0x0C | 0x0E | 0x0F) {
        let base = out.len();
        out.resize(base + (w * h) as usize, 0);
        let bs = if code == 0x0C { 8 } else { 16 };
        for by in 0..h.div_ceil(4) {
            for bx in 0..w.div_ceil(4) {
                let at = ((by * w.div_ceil(4) + bx) as usize) * bs;
                let Some(blk) = d.get(at..at + bs) else { continue };
                let c = &blk[bs - 8..];
                let (c0, c1) = (u16::from_le_bytes([c[0], c[1]]) as u32, u16::from_le_bytes([c[2], c[3]]) as u32);
                let u = |c: u32| [e5(c >> 11), e6(c >> 5 & 63), e5(c & 31)];
                let (a, b) = (u(c0), u(c1));
                let mix = |x: u32, y: u32, p: u32, q: u32| (x * p + y * q) / (p + q);
                let opaque = c0 > c1 || code != 0x0C;
                let t: [[u32; 4]; 4] = [
                    [a[0], a[1], a[2], 255],
                    [b[0], b[1], b[2], 255],
                    if opaque { [mix(a[0], b[0], 2, 1), mix(a[1], b[1], 2, 1), mix(a[2], b[2], 2, 1), 255] } else { [mix(a[0], b[0], 1, 1), mix(a[1], b[1], 1, 1), mix(a[2], b[2], 1, 1), 255] },
                    if opaque { [mix(a[0], b[0], 1, 2), mix(a[1], b[1], 1, 2), mix(a[2], b[2], 1, 2), 255] } else { [0; 4] },
                ];
                let idx = u32::from_le_bytes(c[4..8].try_into().unwrap());
                for k in 0..16u32 {
                    let (x, y) = (bx * 4 + k % 4, by * 4 + k / 4);
                    if x >= w || y >= h {
                        continue;
                    }
                    let mut p = t[(idx >> (2 * k) & 3) as usize];
                    if code == 0x0E {
                        p[3] = e4(blk[k as usize / 2] as u32 >> (4 * (k & 1)) & 15);
                    } else if code == 0x0F {
                        let (a0, a1) = (blk[0] as u32, blk[1] as u32);
                        let bits = u64::from_le_bytes([blk[2], blk[3], blk[4], blk[5], blk[6], blk[7], 0, 0]);
                        let i = (bits >> (3 * k) & 7) as u32;
                        p[3] = match i {
                            0 => a0,
                            1 => a1,
                            _ if a0 > a1 => (a0 * (8 - i) + a1 * (i - 1)) / 7,
                            6 => 0,
                            7 => 255,
                            _ => (a0 * (6 - i) + a1 * (i - 1)) / 5,
                        };
                    }
                    out[base + (y * w + x) as usize] = rgba(p[0], p[1], p[2], p[3]);
                }
            }
        }
        return;
    }
    let n = texel_bytes(code);
    let linear = is_linear(code);
    let (lw, lh) = (w.trailing_zeros(), h.trailing_zeros());
    for y in 0..h {
        for x in 0..w {
            let at = if linear { (y * pitch) as usize + x as usize * n } else { raster::swizzle(x, y, lw, lh) as usize * n };
            let Some(b) = d.get(at..at + n) else {
                out.push(0);
                continue;
            };
            let v = match n {
                1 => b[0] as u32,
                2 => u16::from_le_bytes([b[0], b[1]]) as u32,
                _ => u32::from_le_bytes(b.try_into().unwrap()),
            };
            let argb = |v: u32| rgba(v >> 16 & 0xFF, v >> 8 & 0xFF, v & 0xFF, v >> 24);
            out.push(match code {
                0x00 | 0x13 => rgba(v, v, v, 255),
                0x01 | 0x1B => rgba(v, v, v, v),
                0x02 | 0x10 => rgba(e5(v >> 10 & 31), e5(v >> 5 & 31), e5(v & 31), (v >> 15) * 255),
                0x03 | 0x1C => rgba(e5(v >> 10 & 31), e5(v >> 5 & 31), e5(v & 31), 255),
                0x04 | 0x1D => rgba(e4(v >> 8 & 15), e4(v >> 4 & 15), e4(v & 15), e4(v >> 12)),
                0x05 | 0x11 => rgba(e5(v >> 11), e6(v >> 5 & 63), e5(v & 31), 255),
                0x06 | 0x12 => argb(v),
                0x07 | 0x1E => argb(v) | 0xFF00_0000,
                0x0B => {
                    let k = v as usize * 4;
                    pal.get(k..k + 4).map_or(0, |p| argb(u32::from_le_bytes(p.try_into().unwrap())))
                }
                0x19 | 0x1F => rgba(255, 255, 255, v),
                0x1A | 0x20 => rgba(v & 0xFF, v & 0xFF, v & 0xFF, v >> 8),
                0x17 | 0x28 => rgba(v >> 8, v & 0xFF, v >> 8, v & 0xFF),
                0x29 | 0x16 => rgba(v >> 8, v & 0xFF, v & 0xFF, v >> 8),
                0x24 | 0x25 => {
                    // YUY2 / UYVY : deux pixels par mot.
                    let q = (y * pitch) as usize + (x as usize & !1) * 2;
                    match d.get(q..q + 4) {
                        Some(g) => {
                            let (y0, u, y1, vv) = if code == 0x24 { (g[0], g[1], g[2], g[3]) } else { (g[1], g[0], g[3], g[2]) };
                            let l = 1.164 * (if x & 1 == 0 { y0 } else { y1 } as f32 - 16.0);
                            let (u, vv) = (u as f32 - 128.0, vv as f32 - 128.0);
                            let k = |f: f32| f.clamp(0.0, 255.0) as u32;
                            rgba(k(l + 1.596 * vv), k(l - 0.813 * vv - 0.391 * u), k(l + 2.018 * u), 255)
                        }
                        None => 0,
                    }
                }
                0x3A | 0x3F => v,
                0x3B | 0x40 => rgba(v >> 8 & 0xFF, v >> 16 & 0xFF, v >> 24, v & 0xFF),
                0x3C | 0x41 => rgba(v >> 24, v >> 16 & 0xFF, v >> 8 & 0xFF, v & 0xFF),
                0x2A | 0x2E => rgba(v >> 24, v >> 24, v >> 24, 255),
                0x2C | 0x30 => rgba(v >> 8, v >> 8, v >> 8, 255),
                _ => rgba(v & 0xFF, v & 0xFF, v & 0xFF, 255),
            });
        }
    }
}
