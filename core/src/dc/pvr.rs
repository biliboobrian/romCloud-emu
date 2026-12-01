//! PowerVR2 : registres, accélérateur de tuiles (TA), lecture des listes en mémoire vidéo (scène), image rendue
//! et image affichée. La mémoire vidéo est rangée dans l'ordre de la zone 64 bits.
use std::sync::Arc;

use super::gpu::fb::Fb;
use super::gpu::{Gpu, Show};
use super::render::{self, List, Out, Pass, Poly, Pool, Scene, TileJob, Vertex, TILE};
use super::tex::{Cache, Source, PAGE, VRAM};

/// Interruptions de Holly demandées par le TA (bits de SB_ISTNRM).
pub const INT_OPAQUE: u32 = 7;
pub const INT_OPAQUE_MV: u32 = 8;
pub const INT_TRANS: u32 = 9;
pub const INT_TRANS_MV: u32 = 10;
pub const INT_PUNCH: u32 = 21;
pub const INT_YUV: u32 = 6;

// Registres (position depuis 5F8000).
const PARAM_BASE: usize = 0x20;
const REGION_BASE: usize = 0x2C;
const FB_R_CTRL: usize = 0x44;
const FB_W_CTRL: usize = 0x48;
const FB_W_LINESTRIDE: usize = 0x4C;
const FB_R_SOF1: usize = 0x50;
const FB_R_SOF2: usize = 0x54;
const FB_R_SIZE: usize = 0x5C;
const FB_W_SOF1: usize = 0x60;
const FB_W_SOF2: usize = 0x64;
const FB_X_CLIP: usize = 0x68;
const FB_Y_CLIP: usize = 0x6C;
const FPU_SHAD_SCALE: usize = 0x74;
const FPU_CULL_VAL: usize = 0x78;
const FPU_PARAM_CFG: usize = 0x7C;
const HALF_OFFSET: usize = 0x80;
const ISP_BACKGND_D: usize = 0x88;
const ISP_BACKGND_T: usize = 0x8C;
const ISP_FEED_CFG: usize = 0x98;
const FOG_COL_RAM: usize = 0xB0;
const FOG_COL_VERT: usize = 0xB4;
const FOG_DENSITY: usize = 0xB8;
const FOG_CLAMP_MAX: usize = 0xBC;
const FOG_CLAMP_MIN: usize = 0xC0;
pub const SPG_HBLANK_INT: usize = 0xC8;
pub const SPG_VBLANK_INT: usize = 0xCC;
pub const SPG_CONTROL: usize = 0xD0;
pub const SPG_LOAD: usize = 0xD8;
pub const SPG_VBLANK: usize = 0xDC;
const TEXT_CONTROL: usize = 0xE4;
const VO_CONTROL: usize = 0xE8;
const SCALER_CTL: usize = 0xF4;
const PAL_RAM_CTRL: usize = 0x108;
const PT_ALPHA_REF: usize = 0x11C;
const TA_OL_BASE: usize = 0x124;
const TA_ISP_BASE: usize = 0x128;
const TA_NEXT_OPB: usize = 0x134;
const TA_ITP_CURRENT: usize = 0x138;
const TA_GLOB_TILE_CLIP: usize = 0x13C;
const TA_ALLOC_CTRL: usize = 0x140;
const TA_LIST_INIT: usize = 0x144;
const TA_YUV_TEX_BASE: usize = 0x148;
const TA_YUV_TEX_CTRL: usize = 0x14C;
const TA_YUV_TEX_CNT: usize = 0x150;
const TA_LIST_CONT: usize = 0x160;
const TA_NEXT_OPB_INIT: usize = 0x164;

/// Position en mémoire (ordre 64 bits) d'une adresse de la zone 32 bits.
#[inline(always)]
pub fn map32(a: u32) -> usize {
    (((a & 0x3F_FFFC) << 1) | (a >> 20 & 4) | a & 3) as usize
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    None,
    Poly,
    Sprite,
    Volume,
}

/// Paramètre global courant du TA.
struct Global {
    kind: Kind,
    pcw: u32,
    isp: u32,
    tsp: [u32; 2],
    tcw: [u32; 2],
    face: [[f32; 4]; 2],
    face_off: [f32; 4],
    clip: u32,
}

/// Sommet en attente : mots écrits en mémoire (x, y, z, puis les données de chaque volume).
#[derive(Clone, Copy, Default)]
struct Vtx {
    w: [u32; 12],
    n: usize,
}

struct Ta {
    list: usize,
    half: Option<[u32; 8]>,
    g: Global,
    strip: Vec<Vtx>,
    odd: bool,
    user: [u32; 4],
    /// Par liste et par tuile : prochaine adresse, et entrées libres dans le bloc.
    opb: Vec<[(u32, u32); 5]>,
    tiles_x: u32,
    tiles_y: u32,
    itp: u32,
    next_opb: u32,
    /// Liste ouverte depuis TA_LIST_INIT.
    ready: bool,
}

pub struct Pvr {
    pub vram: Vec<u8>,
    pub regs: Vec<u32>,
    pub palette: Box<[u32; 1024]>,
    pub(super) stamps: Vec<u32>,
    pub(super) frame: u32,
    /// Dessin par le processeur graphique (None : logiciel) ; images pas encore en mémoire vidéo, et pages
    /// de mémoire où elles sont.
    pub gpu: Option<Gpu>,
    pub(super) fbs: Vec<Fb>,
    pub(super) fb_pages: Vec<u8>,
    pub gpu_reads: u64,
    ta: Ta,
    cache: Cache,
    pub pool: Pool,
    /// Dessin en cours : image, réglages de sortie au lancement.
    pending: Option<(Drawn, usize, usize, Target)>,
    /// Tuiles dessinées (64 par ligne) ; vide : toutes.
    pub(super) covered: Vec<bool>,
    yuv: Vec<u8>,
    yuv_block: u32,
    /// Interruptions de Holly à lever.
    pub ints: u32,
    pub tri_count: u64,
    pub renders: u64,
    pub field: u32,
    /// Triangles de la dernière scène (durée du dessin).
    pub last_tris: usize,
    pub build_time: f64,
    pub wait_time: f64,
    pub pack_time: f64,
    pub log: bool,
}

pub struct Target {
    pub ctrl: u32,
    pub stride: usize,
    pub sof: u32,
    pub x_clip: u32,
    pub y_clip: u32,
    pub scaler: u32,
}
impl Target {
    /// Taille en sortie : horizontale réduite par deux, verticale divisée par le facteur 6.10 (au-dessous de 1 :
    /// agrandie, écrans de 512 lignes).
    pub fn out_size(&self, w: usize, h: usize) -> (usize, usize) {
        let vs = (self.scaler & 0xFFFF) as usize;
        (if self.scaler >> 16 & 1 != 0 { w / 2 } else { w }, if self.stretched() { h * 0x400 / vs } else { h })
    }
    /// Le facteur vertical compte-t-il ?
    pub fn stretched(&self) -> bool {
        !matches!(self.scaler & 0xFFFF, 0..=0xFF | 0x400 | 0x401)
    }
    pub fn scaled(&self) -> bool {
        self.scaler >> 16 & 1 != 0 || self.stretched()
    }
}

/// Dessin lancé : image du dessinateur logiciel, ou numéro de celle du processeur graphique.
enum Drawn {
    Soft(Arc<Out>),
    Gpu(u64),
}

/// Réglages du balayage.
pub struct Scan {
    pub on: bool,
    pub inter: bool,
    pub lines: usize,
    pub total: usize,
    pub words: usize,
    pub pitch: usize,
    pub w: usize,
    pub depth: u32,
    pub concat: u32,
    pub sof: [u32; 2],
}

fn fu8(f: f32) -> u32 {
    // NaN : zéro.
    (f.clamp(0.0, 1.0) * 255.0) as u32
}
fn pack_f(a: f32, r: f32, g: f32, b: f32) -> u32 {
    fu8(a) << 24 | fu8(r) << 16 | fu8(g) << 8 | fu8(b)
}
fn f(v: u32) -> f32 {
    f32::from_bits(v)
}
/// Coordonnée de texture sur 16 bits : les 16 bits forts d'un flottant.
fn uv16(v: u32) -> [f32; 2] {
    [f32::from_bits(v & 0xFFFF_0000), f32::from_bits(v << 16)]
}

impl Pvr {
    pub fn new() -> Pvr {
        let mut regs = vec![0u32; 0x800];
        regs[0] = 0x17FD_11DB;
        regs[1] = 0x11;
        regs[0x18 / 4] = 0x15_F28997 & 0xFFF;
        regs[SPG_LOAD / 4] = 524 << 16 | 857;
        regs[SPG_VBLANK / 4] = 40 | 520 << 16;
        regs[SPG_VBLANK_INT / 4] = 21 << 16 | 520;
        regs[SPG_HBLANK_INT / 4] = 0x031D_0000;
        regs[VO_CONTROL / 4] = 8;
        regs[SCALER_CTL / 4] = 0x400;
        regs[HALF_OFFSET / 4] = 7;
        let mut threads = Pool::new();
        threads.wait();
        Pvr {
            vram: vec![0; VRAM + 16],
            regs,
            palette: Box::new([0; 1024]),
            stamps: vec![0; VRAM >> PAGE],
            frame: 1,
            gpu: None,
            fbs: Vec::new(),
            fb_pages: vec![0; VRAM >> PAGE],
            gpu_reads: 0,
            ta: Ta {
                list: 8,
                half: None,
                g: Global { kind: Kind::None, pcw: 0, isp: 0, tsp: [0; 2], tcw: [0; 2], face: [[0.0; 4]; 2], face_off: [0.0; 4], clip: 0 },
                strip: Vec::new(),
                odd: false,
                user: [0, 0, 39, 14],
                opb: Vec::new(),
                tiles_x: 20,
                tiles_y: 15,
                itp: 0,
                next_opb: 0,
                ready: false,
            },
            cache: Cache::default(),
            pool: threads,
            pending: None,
            covered: Vec::new(),
            yuv: Vec::new(),
            yuv_block: 0,
            ints: 0,
            tri_count: 0,
            renders: 0,
            field: 0,
            last_tris: 0,
            build_time: 0.0,
            wait_time: 0.0,
            pack_time: 0.0,
            log: std::env::var("DC_PVRLOG").is_ok(),
        }
    }
    pub fn reg(&self, a: usize) -> u32 {
        self.regs[a / 4]
    }

    // --- Mémoire vidéo ---

    pub fn r32(&self, a: u32) -> u32 {
        let p = map32(a);
        u32::from_le_bytes(self.vram[p..p + 4].try_into().unwrap())
    }
    fn w32(&mut self, a: u32, v: u32) {
        let p = map32(a);
        self.fb_write(p, 4);
        self.vram[p..p + 4].copy_from_slice(&v.to_le_bytes());
        self.stamps[p >> PAGE] = self.frame;
    }
    /// Écriture en zone 64 bits.
    pub fn write64(&mut self, a: u32, data: &[u8]) {
        let p = a as usize & (VRAM - 1);
        let n = data.len().min(VRAM - p);
        self.fb_write(p, n);
        self.vram[p..p + n].copy_from_slice(&data[..n]);
        for k in p >> PAGE..=(p + n.max(1) - 1) >> PAGE {
            self.stamps[k] = self.frame;
        }
    }
    pub fn write32(&mut self, a: u32, data: &[u8]) {
        for (i, b) in data.iter().enumerate() {
            let p = map32(a.wrapping_add(i as u32));
            self.fb_write(p, 1);
            self.vram[p] = *b;
            self.stamps[p >> PAGE] = self.frame;
        }
    }

    // --- Registres ---

    /// Écriture d'un registre ; rend vrai si un dessin est demandé.
    pub fn write_reg(&mut self, a: usize, v: u32) -> bool {
        match a {
            0x1000..=0x1FFF => self.palette[(a - 0x1000) / 4] = v,
            0 | 4 | 0x10C | TA_NEXT_OPB | TA_ITP_CURRENT | TA_YUV_TEX_CNT => {}
            8 => {
                if v & 1 != 0 {
                    self.ta.list = 8;
                    self.ta.half = None;
                    self.ta.strip.clear();
                    self.ta.ready = false;
                }
            }
            0x14 => return true,
            TA_LIST_INIT => {
                if v >> 31 != 0 {
                    self.ta.itp = self.reg(TA_ISP_BASE) & 0x7F_FFFC;
                    self.ta.next_opb = self.reg(TA_NEXT_OPB_INIT) & 0x7F_FFFC;
                    self.list_init();
                }
            }
            TA_LIST_CONT => {
                if v >> 31 != 0 {
                    self.list_init();
                }
            }
            TA_YUV_TEX_BASE => {
                self.regs[a / 4] = v;
                self.yuv.clear();
                self.yuv_block = 0;
            }
            _ => self.regs[a / 4 & 0x7FF] = v,
        }
        false
    }
    pub fn read_reg(&self, a: usize) -> u32 {
        match a {
            0x1000..=0x1FFF => self.palette[(a - 0x1000) / 4],
            TA_NEXT_OPB => self.ta.next_opb,
            TA_ITP_CURRENT => self.ta.itp,
            TA_YUV_TEX_CNT => self.yuv_block,
            TA_LIST_INIT | TA_LIST_CONT => 0,
            _ => self.regs[a / 4 & 0x7FF],
        }
    }

    // --- Accélérateur de tuiles ---

    fn list_init(&mut self) {
        let clip = self.reg(TA_GLOB_TILE_CLIP);
        let alloc = self.reg(TA_ALLOC_CTRL);
        let (tx, ty) = ((clip & 63) + 1, (clip >> 16 & 15) + 1);
        (self.ta.tiles_x, self.ta.tiles_y) = (tx, ty);
        self.ta.opb = vec![[(0, 0); 5]; (tx * ty) as usize];
        let mut a = self.reg(TA_OL_BASE) & 0x7F_FFFC;
        for l in 0..5 {
            let n = [0u32, 8, 16, 32][(alloc >> (4 * l) & 3) as usize];
            if n == 0 {
                continue;
            }
            for t in 0..(tx * ty) as usize {
                self.ta.opb[t][l] = (a, n - 1);
                self.w32(a, 0xF000_0000);
                a += 4 * n;
            }
        }
        self.ta.list = 8;
        self.ta.half = None;
        self.ta.strip.clear();
        self.ta.ready = true;
    }

    /// Ajoute un pointeur d'objet à la liste de la tuile.
    fn append(&mut self, tile: usize, word: u32) {
        let l = self.ta.list;
        let (a, left) = self.ta.opb[tile][l];
        if a == 0 && left == 0 {
            return;
        }
        let (mut a, mut left) = (a, left);
        if left == 0 {
            // Bloc plein : le dernier mot désigne le suivant.
            let alloc = self.reg(TA_ALLOC_CTRL);
            let n = [0u32, 8, 16, 32][(alloc >> (4 * l) & 3) as usize];
            let new = if alloc >> 20 & 1 != 0 {
                self.ta.next_opb = self.ta.next_opb.wrapping_sub(4 * n);
                self.ta.next_opb
            } else {
                self.ta.next_opb += 4 * n;
                self.ta.next_opb - 4 * n
            } & 0x7F_FFFC;
            self.w32(a, 0xE000_0000 | new);
            (a, left) = (new, n - 1);
        }
        self.w32(a, word);
        self.w32(a + 4, 0xF000_0000);
        self.ta.opb[tile][l] = (a + 4, left - 1);
    }

    /// 32 octets envoyés au TA.
    pub fn ta_input(&mut self, w: &[u32; 8]) {
        if let Some(h) = self.ta.half.take() {
            return self.ta_vertex_or_global(&h, w);
        }
        let pcw = w[0];
        match pcw >> 29 {
            0 => self.end_list(),
            1 => self.ta.user = [w[4] & 63, w[5] & 15, w[6] & 63, w[7] & 15],
            2 => {}
            4 | 5 => {
                if self.ta.list == 8 {
                    self.ta.list = (pcw >> 24 & 7).min(4) as usize;
                    self.ta.ready &= pcw >> 24 & 7 <= 4;
                }
                self.ta.strip.clear();
                self.ta.odd = false;
                let vol = matches!(self.ta.list, 1 | 3);
                // Intensité avec couleur de face et couleur ajoutée, ou deux volumes : 64 octets.
                let col = pcw >> 4 & 3;
                let long = pcw >> 29 == 4 && !vol && col == 2 && (pcw >> 3 & 1 != 0 && pcw >> 2 & 1 != 0 || pcw & 0x40 != 0);
                if long {
                    self.ta.half = Some(*w);
                } else {
                    self.global(w, &[0; 8]);
                }
            }
            7 => {
                if self.vertex_long() {
                    self.ta.half = Some(*w);
                } else {
                    self.vertex(w, &[0; 8]);
                }
            }
            _ => {}
        }
    }
    fn ta_vertex_or_global(&mut self, h: &[u32; 8], w: &[u32; 8]) {
        if h[0] >> 29 == 7 {
            self.vertex(h, w);
        } else {
            self.global(h, w);
        }
    }
    fn vertex_long(&self) -> bool {
        let g = &self.ta.g;
        match g.kind {
            Kind::Sprite | Kind::Volume => true,
            _ => {
                let tex = g.pcw & 8 != 0;
                tex && (g.pcw & 0x40 != 0 || g.pcw >> 4 & 3 == 1)
            }
        }
    }

    fn global(&mut self, w: &[u32; 8], x: &[u32; 8]) {
        let pcw = w[0];
        let vol = matches!(self.ta.list, 1 | 3);
        let g = &mut self.ta.g;
        g.kind = if vol {
            Kind::Volume
        } else if pcw >> 29 == 5 {
            Kind::Sprite
        } else {
            Kind::Poly
        };
        let old = std::mem::replace(&mut g.pcw, pcw);
        if pcw >> 23 & 1 == 0 {
            // Groupe inchangé : longueur des bandes et découpe gardées.
            g.pcw = pcw & !0xF_0000 | old & 0xF_0000;
        }
        g.clip = g.pcw >> 16 & 3;
        // Le TA recopie dans le mot ISP les bits de commande de l'objet.
        g.isp = w[1] & !0x03C0_0000 | (pcw >> 3 & 1) << 25 | (pcw >> 2 & 1) << 24 | (pcw >> 1 & 1) << 23 | (pcw & 1) << 22;
        g.tsp = [w[2], w[4]];
        g.tcw = [w[3], w[5]];
        let c = |i: usize, w: &[u32; 8]| [f(w[i]), f(w[i + 1]), f(w[i + 2]), f(w[i + 3])];
        match g.kind {
            Kind::Volume => g.isp = w[1],
            Kind::Sprite => {
                // Bande sans dégradé, coordonnées de texture sur 16 bits.
                g.isp = g.isp & !0x0080_0000 | 0x0040_0000;
                g.face = [[0.0; 4]; 2];
                g.tsp[1] = w[4];
                g.tcw[1] = w[5];
            }
            _ if pcw >> 4 & 3 == 2 => {
                if pcw & 0x40 != 0 {
                    g.face = [c(0, x), c(4, x)];
                } else if pcw & 0xC == 0xC {
                    g.face[0] = c(0, x);
                    g.face_off = c(4, x);
                } else {
                    g.face[0] = c(4, w);
                }
            }
            _ => {}
        }
    }

    fn vertex(&mut self, w: &[u32; 8], x: &[u32; 8]) {
        if !self.ta.ready {
            return;
        }
        match self.ta.g.kind {
            Kind::None => {}
            Kind::Volume => {
                let isp = self.ta.g.isp;
                let mut words = vec![isp, 0, 0];
                words.extend_from_slice(&w[1..8]);
                words.extend_from_slice(&x[0..2]);
                let v: [[f32; 2]; 3] = [[f(w[1]), f(w[2])], [f(w[4]), f(w[5])], [f(w[7]), f(x[0])]];
                let at = self.store(&words);
                self.bin(&[&v], |_| 0x8000_0000 | at);
            }
            Kind::Sprite => {
                let g = &self.ta.g;
                let tex = g.pcw & 8 != 0;
                let (base, off) = (g.tsp[1], g.tcw[1]);
                let has_off = g.isp >> 24 & 1 != 0;
                let p: [[u32; 3]; 4] = [[w[1], w[2], w[3]], [w[4], w[5], w[6]], [w[7], x[0], x[1]], [x[2], x[3], 0]];
                let uv = [x[5], x[6], x[7], 0];
                let mut words = vec![g.isp, g.tsp[0], g.tcw[0]];
                let mut skip = 1;
                for i in 0..4 {
                    words.extend_from_slice(&p[i]);
                    if tex {
                        words.push(uv[i]);
                    }
                    words.push(base);
                    if has_off {
                        words.push(off);
                    }
                }
                if tex {
                    skip += 1;
                }
                if has_off {
                    skip += 1;
                }
                let v: [[f32; 2]; 4] = std::array::from_fn(|i| [f(p[i][0]), f(p[i][1])]);
                let shadow = (g.pcw >> 7 & 1) << 24;
                let at = self.store(&words);
                self.bin(&[&v], |_| 0xA000_0000 | shadow | skip << 21 | at);
            }
            Kind::Poly => self.poly_vertex(w, x),
        }
    }

    fn poly_vertex(&mut self, w: &[u32; 8], x: &[u32; 8]) {
        let g = &self.ta.g;
        let (tex, half) = (g.pcw & 8 != 0, g.pcw & 1 != 0);
        let two = g.pcw & 0x40 != 0;
        let has_off = g.isp >> 24 & 1 != 0;
        let mut v = Vtx::default();
        let mut put = |x: u32| {
            v.w[v.n] = x;
            v.n += 1;
        };
        put(w[1]);
        put(w[2]);
        put(w[3]);
        let inten = |c: &[f32; 4], i: u32| pack_f(c[0], c[1] * f(i), c[2] * f(i), c[3] * f(i));
        let col = g.pcw >> 4 & 3;
        match (tex, two, col) {
            (false, false, 0) => put(w[6]),
            (false, false, 1) => put(pack_f(f(w[4]), f(w[5]), f(w[6]), f(w[7]))),
            (false, false, _) => put(inten(&g.face[0], w[6])),
            (false, true, 0 | 1) => {
                put(w[4]);
                put(w[5]);
            }
            (false, true, _) => {
                put(inten(&g.face[0], w[4]));
                put(inten(&g.face[1], w[5]));
            }
            (true, false, 1) => {
                put(w[4]);
                if !half {
                    put(w[5]);
                }
                put(pack_f(f(x[0]), f(x[1]), f(x[2]), f(x[3])));
                if has_off {
                    put(pack_f(f(x[4]), f(x[5]), f(x[6]), f(x[7])));
                }
            }
            (true, false, _) => {
                put(w[4]);
                if !half {
                    put(w[5]);
                }
                let (b, o) = if col == 0 { (w[6], w[7]) } else { (inten(&g.face[0], w[6]), inten(&g.face_off, w[7])) };
                put(b);
                if has_off {
                    put(o);
                }
            }
            (true, true, _) => {
                for (k, s) in [[w[4], w[5], w[6], w[7]], [x[0], x[1], x[2], x[3]]].into_iter().enumerate() {
                    put(s[0]);
                    if !half {
                        put(s[1]);
                    }
                    put(if col >= 2 { inten(&g.face[k], s[2]) } else { s[2] });
                    if has_off {
                        put(if col >= 2 { inten(&g.face_off, s[3]) } else { s[3] });
                    }
                }
            }
        }
        let eos = w[0] >> 28 & 1 != 0;
        let max = [1usize, 2, 4, 6][(g.pcw >> 18 & 3) as usize];
        self.ta.strip.push(v);
        let n = self.ta.strip.len();
        if n >= 3 && (eos || n - 2 == max) {
            self.emit_strip();
            // La bande continue : les deux derniers sommets, dans le sens du prochain triangle.
            let s = &mut self.ta.strip;
            let (mut a, mut b) = (s[n - 2], s[n - 1]);
            if (n - 2) & 1 != 0 {
                std::mem::swap(&mut a, &mut b);
            }
            s.clear();
            s.extend([a, b]);
        }
        if eos {
            self.ta.strip.clear();
        }
    }

    fn emit_strip(&mut self) {
        let g = &self.ta.g;
        let two = g.pcw & 0x40 != 0;
        let mut words = vec![g.isp, g.tsp[0], g.tcw[0]];
        if two {
            words.extend([g.tsp[1], g.tcw[1]]);
        }
        let n = self.ta.strip.len();
        for v in &self.ta.strip {
            words.extend_from_slice(&v.w[..v.n]);
        }
        let extra = self.ta.strip[0].n as u32 - 3;
        let skip = if two { extra / 2 } else { extra };
        let p: Vec<[f32; 2]> = self.ta.strip.iter().map(|v| [f(v.w[0]), f(v.w[1])]).collect();
        // Le bit « shadow » : volumes modificateurs (deux volumes : toujours).
        let shadow = ((g.pcw >> 7 | g.pcw >> 6) & 1) << 24;
        let at = self.store(&words);
        let tris: Vec<&[[f32; 2]]> = (0..n - 2).map(|i| &p[i..i + 3]).collect();
        self.bin(&tris, |mask| mask << 25 | shadow | skip << 21 | at);
    }

    /// Écrit les paramètres ; rend leur position (en mots) pour les pointeurs d'objets.
    fn store(&mut self, words: &[u32]) -> u32 {
        let at = self.ta.itp;
        for (i, &w) in words.iter().enumerate() {
            self.w32(at + 4 * i as u32, w);
        }
        self.ta.itp = (at + 4 * words.len() as u32) & 0x7F_FFFC;
        let base = self.reg(TA_ISP_BASE) & 0xF0_0000;
        (at.wrapping_sub(base) & 0x7F_FFFC) / 4 & 0x1F_FFFF
    }

    /// Range un objet dans les tuiles que touche chacun de ses triangles (bit 5 - i du masque : triangle i).
    fn bin(&mut self, tris: &[&[[f32; 2]]], word: impl Fn(u32) -> u32) {
        let (tw, th) = (self.ta.tiles_x as i32, self.ta.tiles_y as i32);
        let mut boxes = [(0i32, 0i32, 0i32, 0i32); 6];
        let (mut x0, mut x1, mut y0, mut y1) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
        for (i, t) in tris.iter().enumerate() {
            let lim = |v: f32| (v.clamp(-1.0e6, 1.0e6) / 32.0).floor() as i32;
            let (mut a, mut b, mut c, mut d) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);
            for p in t.iter() {
                let (x, y) = (lim(p[0]), lim(p[1]));
                (a, b, c, d) = (a.min(x), b.max(x), c.min(y), d.max(y));
            }
            let k = (a.max(0), b.min(tw - 1), c.max(0), d.min(th - 1));
            boxes[i] = k;
            if k.0 <= k.1 && k.2 <= k.3 {
                (x0, x1, y0, y1) = (x0.min(k.0), x1.max(k.1), y0.min(k.2), y1.max(k.3));
            }
        }
        self.tri_count += tris.len() as u64;
        let (clip, u) = (self.ta.g.clip, self.ta.user.map(|v| v as i32));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let inside = x >= u[0] && x <= u[2] && y >= u[1] && y <= u[3];
                if (clip == 2 && !inside) || (clip == 3 && inside) {
                    continue;
                }
                let mut mask = 0;
                for (i, b) in boxes[..tris.len()].iter().enumerate() {
                    if x >= b.0 && x <= b.1 && y >= b.2 && y <= b.3 {
                        mask |= 0x20 >> i;
                    }
                }
                if mask != 0 {
                    self.append((y * tw + x) as usize, word(mask));
                }
            }
        }
    }

    fn end_list(&mut self) {
        if let Some(&k) = [INT_OPAQUE, INT_OPAQUE_MV, INT_TRANS, INT_TRANS_MV, INT_PUNCH].get(self.ta.list) {
            self.ints |= 1 << k;
        }
        self.ta.list = 8;
        self.ta.g.kind = Kind::None;
        self.ta.strip.clear();
    }

    // --- Convertisseur YUV ---

    pub fn yuv_input(&mut self, data: &[u8]) {
        self.yuv.extend_from_slice(data);
        let ctrl = self.reg(TA_YUV_TEX_CTRL);
        let size = if ctrl >> 24 & 1 != 0 { 512 } else { 384 };
        while self.yuv.len() >= size {
            let block: Vec<u8> = self.yuv.drain(..size).collect();
            self.yuv_write(&block, ctrl);
        }
    }
    fn yuv_write(&mut self, b: &[u8], ctrl: u32) {
        let (uw, vh) = ((ctrl & 63) + 1, (ctrl >> 8 & 63) + 1);
        let n = self.yuv_block;
        // Textures de 16 × 16, ou une seule grande.
        let single = ctrl >> 16 & 1 != 0;
        let (base, stride) = if single {
            ((self.reg(TA_YUV_TEX_BASE) & 0xFF_FFF8) + n * 512, 32)
        } else {
            ((self.reg(TA_YUV_TEX_BASE) & 0xFF_FFF8) + (n / uw) * uw * 512 + (n % uw) * 32, uw * 32)
        };
        let full = b.len() == 512;
        for y in 0..16usize {
            let mut row = [0u8; 32];
            for x in 0..16usize {
                // Quatre blocs de luminance 8 × 8 après U et V.
                let (bx, by) = (x / 8, y / 8);
                let yy = if full { b[256 * 0 + 128 + 128 + (by * 2 + bx) * 64 + (y & 7) * 8 + (x & 7)] } else { b[128 + (by * 2 + bx) * 64 + (y & 7) * 8 + (x & 7)] };
                let c = |v: usize| -> u8 {
                    if full {
                        b[v * 128 + y * 8 + x / 2]
                    } else {
                        b[v * 64 + (y / 2) * 8 + x / 2]
                    }
                };
                row[2 * x] = c(x & 1);
                row[2 * x + 1] = yy;
            }
            self.write64(base + y as u32 * stride, &row);
        }
        self.yuv_block += 1;
        if self.yuv_block >= uw * vh {
            self.yuv_block = 0;
            self.ints |= 1 << INT_YUV;
        }
    }

    // --- Dessin ---

    /// Lance le dessin : la scène est lue tout de suite, les pixels écrits par `finish`.
    pub fn start_render(&mut self) {
        self.finish();
        let t = std::time::Instant::now();
        self.renders += 1;
        self.frame += 1;
        let scaler = self.reg(SCALER_CTL);
        let sof = if scaler >> 17 & 1 != 0 && scaler >> 18 & 1 != 0 { self.reg(FB_W_SOF2) } else { self.reg(FB_W_SOF1) };
        let target = Target { ctrl: self.reg(FB_W_CTRL), stride: (self.reg(FB_W_LINESTRIDE) as usize & 0x1FF) * 8, sof, x_clip: self.reg(FB_X_CLIP), y_clip: self.reg(FB_Y_CLIP), scaler };
        let mut scene = Builder::new(self).build();
        if self.gpu.is_none() && target.ctrl & 4 == 0 && !target.scaled() && scene.tiles.len() * TILE * TILE >= scene.width * scene.height {
            scene.pack = Some(target.ctrl);
        }
        self.last_tris = scene.tris.len();
        if self.log {
            println!(
                "dessin {} : {} tuiles, {} triangles, {} objets, {}x{}, sof {:08x} pas {} ctrl {:x} x {:x} y {:x} échelle {:x}",
                self.renders,
                scene.tiles.len(),
                scene.tris.len(),
                scene.polys.len(),
                scene.width,
                scene.height,
                target.sof,
                target.stride,
                target.ctrl,
                target.x_clip,
                target.y_clip,
                target.scaler
            );
        }
        self.covered.clear();
        if scene.tiles.len() * TILE * TILE < scene.width * scene.height {
            self.covered.resize(64 * 64, false);
            for t in &scene.tiles {
                self.covered[(t.y * 64 + t.x) as usize] = true;
            }
        }
        self.cache.trim(self.frame);
        if let Some(g) = &mut self.gpu {
            let (w, h) = (scene.width, scene.height);
            let id = g.render(Arc::new(scene), Pvr::gpu_take(&target, w, h));
            self.pending = Some((Drawn::Gpu(id), w, h, target));
            self.build_time += t.elapsed().as_secs_f64();
            return;
        }
        let out = Arc::new(Out::new(scene.width, scene.height, scene.pack.is_some()));
        self.pending = Some((Drawn::Soft(out.clone()), scene.width, scene.height, target));
        self.build_time += t.elapsed().as_secs_f64();
        self.pool.start(Arc::new(scene), out);
    }

    /// Fin du dessin : l'image est écrite en mémoire vidéo (dessin logiciel) ou notée (processeur graphique).
    pub fn finish(&mut self) {
        let Some((out, w, h, t)) = self.pending.take() else { return };
        let start = std::time::Instant::now();
        let out = match out {
            Drawn::Soft(o) => o,
            Drawn::Gpu(id) => {
                self.gpu_finish(id, w, h, t);
                self.pack_time += start.elapsed().as_secs_f64();
                return;
            }
        };
        self.pool.wait();
        let waited = start.elapsed().as_secs_f64();
        self.wait_time += waited;
        if out.pixels16().is_empty() {
            self.store_image(out.pixels(), w, h, &t);
            self.pack_time += start.elapsed().as_secs_f64() - waited;
            return;
        }
        // Déjà converti par les fils.
        let (out_w, out_h) = t.out_size(w, h);
        let (x0, x1) = ((t.x_clip & 0x7FF) as usize, (t.x_clip >> 16 & 0x7FF) as usize);
        let (y0, y1) = ((t.y_clip & 0x3FF) as usize, (t.y_clip >> 16 & 0x3FF) as usize);
        let texture = t.sof & 0x100_0000 != 0;
        let mut row: Vec<u8> = vec![0; 2560 * 4];
        let n_x = out_w.min(x1 + 1);
        let px = out.pixels16();
        for y in y0..out_h.min(y1 + 1) {
            if x0 >= n_x {
                break;
            }
            let src = &px[y * w + x0..y * w + n_x];
            let bytes = src.len() * 2;
            src.iter().zip(row.chunks_exact_mut(2)).for_each(|(c, o)| o.copy_from_slice(&c.to_le_bytes()));
            let a = ((t.sof & 0xFF_FFFC) as usize + y * t.stride + x0 * 2) as u32;
            if texture {
                self.write64(a, &row[..bytes]);
            } else {
                self.write_line(a, &row[..bytes]);
            }
        }
        self.pack_time += start.elapsed().as_secs_f64() - waited;
    }
    /// Écrit une ligne en zone 32 bits : les mots se suivent de 8 en 8 octets.
    pub(super) fn write_line(&mut self, a: u32, d: &[u8]) {
        if a & 3 != 0 || (a & 0x3F_FFFF) as usize + d.len() > 0x40_0000 {
            return self.write32(a, d);
        }
        let mut p = map32(a);
        for k in p >> PAGE..=(p + d.len() * 2) >> PAGE {
            if let Some(s) = self.stamps.get_mut(k) {
                *s = self.frame;
            }
        }
        for c in d.chunks(4) {
            self.vram[p..p + c.len()].copy_from_slice(c);
            p += 8;
        }
    }
    pub fn rendering(&self) -> bool {
        self.pending.is_some()
    }

    // --- Affichage ---

    /// Lignes par image et champs entrelacés.
    pub fn interlaced(&self) -> bool {
        self.reg(SPG_CONTROL) >> 4 & 1 != 0
    }

    pub fn scan(&self) -> Scan {
        let ctrl = self.reg(FB_R_CTRL);
        let size = self.reg(FB_R_SIZE);
        let words = (size & 0x3FF) as usize + 1;
        let lines = (size >> 10 & 0x3FF) as usize + 1;
        let skip = (size >> 20 & 0x3FF) as usize;
        let depth = ctrl >> 2 & 3;
        // Entrelacé : deux champs, d'une demi-image chacun.
        let inter = self.interlaced();
        Scan {
            on: ctrl & 1 != 0 && self.reg(VO_CONTROL) & 8 == 0,
            inter,
            lines,
            total: if inter { lines * 2 } else { lines },
            words,
            pitch: (words + skip).wrapping_sub(1) * 4,
            w: words * 4 / [2, 2, 3, 4][depth as usize],
            depth,
            concat: ctrl >> 4 & 7,
            sof: [self.reg(FB_R_SOF1), self.reg(FB_R_SOF2)],
        }
    }
    /// Image du processeur graphique à montrer (voir `gpu::fb`).
    pub fn shown(&self) -> Result<Show, bool> {
        self.gpu_show()
    }

    /// Image affichée, toujours 640 × 480, 0xAABBGGRR.
    pub fn scan_out(&self, out: &mut [u32]) {
        let Scan { on, inter, total, words, pitch, w, depth, concat, .. } = self.scan();
        if !on {
            out.fill(0xFF00_0000);
            return;
        }
        let bytes = [2, 2, 3, 4][depth as usize];
        let mut line = vec![0u32; w.max(1)];
        let mut last = usize::MAX;
        let mut raw: Vec<u8> = Vec::with_capacity(words * 4);
        for y in 0..480 {
            let sy = y * total / 480;
            let (sof, ly) = if inter { (if sy & 1 == 0 { self.reg(FB_R_SOF1) } else { self.reg(FB_R_SOF2) }, sy / 2) } else { (self.reg(FB_R_SOF1), sy) };
            if sy != last {
                last = sy;
                let base = ((sof & 0xFF_FFFC) as usize + ly * pitch) as u32;
                // Mots de la ligne, remis à la suite.
                raw.clear();
                let seq = (base & 0x3F_FFFF) as usize + words * 4 <= 0x40_0000;
                let p = map32(base);
                for k in 0..words {
                    let p = if seq { p + 8 * k } else { map32(base.wrapping_add(4 * k as u32)) };
                    raw.extend_from_slice(&self.vram[p..p + 4]);
                }
                match depth {
                    0 | 1 => {
                        for (o, c) in line.iter_mut().zip(raw.chunks_exact(2)) {
                            let v = c[0] as u32 | (c[1] as u32) << 8;
                            let (r, g, b) = if depth == 0 { (v >> 10 & 31, (v >> 5 & 31) << 3 | concat, v & 31) } else { (v >> 11 & 31, (v >> 5 & 63) << 2 | concat >> 1, v & 31) };
                            *o = 0xFF00_0000 | (b << 3 | concat) << 16 | g << 8 | r << 3 | concat;
                        }
                    }
                    _ => {
                        for (o, c) in line.iter_mut().zip(raw.chunks_exact(bytes)) {
                            *o = 0xFF00_0000 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
                        }
                    }
                }
            }
            let row = &mut out[y * 640..y * 640 + 640];
            if w == 640 {
                row.copy_from_slice(&line);
            } else {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = line[x * w / 640];
                }
            }
        }
    }
}

// --- Lecture de la scène ---

struct Builder<'a> {
    p: &'a mut Pvr,
    polys: Vec<Poly>,
    verts: Vec<Vertex>,
    tris: Vec<render::Tri>,
    refs: Vec<u32>,
    /// Objets déjà lus : (position et forme) → premier de ses emplacements dans `slots`.
    objects: std::collections::HashMap<u32, u32, std::hash::BuildHasherDefault<crate::jit::KeyHasher>>,
    slots: Vec<u32>,
    base: u32,
    poly_key: std::collections::HashMap<(u32, u32, u32), u32>,
}

const NONE: u32 = u32::MAX;

impl Builder<'_> {
    fn new(p: &mut Pvr) -> Builder<'_> {
        let base = p.reg(PARAM_BASE) & 0xF0_0000;
        Builder { p, polys: Vec::new(), verts: Vec::new(), tris: Vec::new(), refs: Vec::new(), objects: Default::default(), slots: Vec::new(), base, poly_key: Default::default() }
    }

    fn texture(&mut self, tsp: u32, tcw: u32) -> Arc<super::tex::Tex> {
        if !self.p.fbs.is_empty() {
            let stride = if tcw >> 25 & 3 == 3 && !matches!(tcw >> 27 & 7, 5 | 6) { (self.p.regs[TEXT_CONTROL / 4] as usize & 31) * 32 } else { 0 };
            if let Some(t) = self.p.fb_texture(tsp, tcw, stride) {
                return t;
            }
        }
        let s = Source { vram: &self.p.vram, palette: &self.p.palette, pal_ctrl: self.p.regs[PAL_RAM_CTRL / 4], text_control: self.p.regs[TEXT_CONTROL / 4], stamps: &self.p.stamps };
        self.p.cache.get(&s, tcw, tsp, self.p.frame)
    }

    /// Paramètres d'objet en `a` ; rend (numéro, adresse du premier sommet, pas en octets).
    fn poly(&mut self, a: u32, shadow: bool, skip: u32, volume: bool) -> (u32, u32, u32) {
        let isp = self.p.r32(a);
        let (tsp, tcw) = (self.p.r32(a + 4), self.p.r32(a + 8));
        // Deux volumes : seulement hors du mode « ombre par intensité ».
        let two = shadow && self.p.reg(FPU_SHAD_SCALE) & 0x100 == 0 && !volume;
        let stride = (3 + skip * if two { 2 } else { 1 }) * 4;
        let first = a + if two { 20 } else { 12 };
        let (tsp1, tcw1) = if two { (self.p.r32(a + 12), self.p.r32(a + 16)) } else { (0, 0) };
        let key = (isp ^ (shadow as u32) << 21, tsp, tcw);
        if !two {
            if let Some(&k) = self.poly_key.get(&key) {
                return (k, first, stride);
            }
        }
        let textured = isp >> 25 & 1 != 0 && !volume;
        let tex = [textured.then(|| self.texture(tsp, tcw)), (textured && two).then(|| self.texture(tsp1, tcw1))];
        let k = self.polys.len() as u32;
        self.polys.push(Poly { isp, tsp: [tsp, tsp1], tcw: [tcw, tcw1], tex, shadow, two });
        if !two {
            self.poly_key.insert(key, k);
        }
        (k, first, stride)
    }

    fn vertex(&mut self, a: u32, poly: u32, volume: bool) -> u32 {
        let mut v = Vertex { x: f(self.p.r32(a)), y: f(self.p.r32(a + 4)), z: f(self.p.r32(a + 8)), ..Default::default() };
        if !volume {
            let (isp, two) = (self.polys[poly as usize].isp, self.polys[poly as usize].two);
            let mut at = a + 12;
            let mut next = || {
                let v = self.p.r32(at);
                at += 4;
                v
            };
            for k in 0..1 + two as usize {
                if isp >> 25 & 1 != 0 {
                    v.uv[k] = if isp >> 22 & 1 != 0 { uv16(next()) } else { [f(next()), f(next())] };
                }
                v.col[k] = next();
                if isp >> 24 & 1 != 0 && isp >> 25 & 1 != 0 {
                    v.off[k] = next();
                }
            }
        }
        self.verts.push(v);
        self.verts.len() as u32 - 1
    }

    fn cull(&self, poly: u32) -> u32 {
        self.polys[poly as usize].isp >> 27 & 3
    }

    /// Lit un objet (une fois) et ajoute à la liste ceux de ses triangles que désigne le masque.
    fn object(&mut self, word: u32, volume: bool) {
        let at = self.base.wrapping_add((word & 0x1F_FFFF) * 4) & 0x7F_FFFC;
        let shadow = word >> 24 & 1 != 0;
        let skip = word >> 21 & 7;
        let cull_val = f(self.p.reg(FPU_CULL_VAL));
        // Clé sans le masque (bandes).
        let key = if word >> 31 == 0 { word & 0x01FF_FFFF } else { word };
        if word >> 31 == 0 {
            let first = match self.objects.get(&key) {
                Some(&s) => s,
                None => {
                    let s = self.slots.len() as u32;
                    self.objects.insert(key, s);
                    // Sommets et triangles à lire au besoin : 6 triangles, 8 sommets, l'objet.
                    let (poly, va, stride) = self.poly(at, shadow, skip, volume);
                    self.slots.extend([NONE; 14]);
                    self.slots.extend([poly, va, stride]);
                    s
                }
            } as usize;
            let mask = word >> 25 & 63;
            let (poly, va, stride) = (self.slots[first + 14], self.slots[first + 15], self.slots[first + 16]);
            for i in 0..6u32 {
                if mask >> (5 - i) & 1 == 0 {
                    continue;
                }
                if self.slots[first + i as usize] == NONE {
                    let mut v = [0; 3];
                    for (k, x) in v.iter_mut().enumerate() {
                        let n = first + 6 + i as usize + k;
                        if self.slots[n] == NONE {
                            self.slots[n] = self.vertex(va + stride * (i + k as u32), poly, volume);
                        }
                        *x = self.slots[n];
                    }
                    let cull = self.cull(poly);
                    let t = render::setup(poly, v, &self.verts, None, cull, cull_val, i & 1 != 0);
                    self.slots[first + i as usize] = self.push(t, (word & 0x1F_FFFF) << 4 | i);
                }
                let t = self.slots[first + i as usize];
                if t != NONE - 1 {
                    self.refs.push(t);
                }
            }
            return;
        }
        let n = (word >> 25 & 15) + 1;
        let quad = word >> 29 == 5;
        let first = match self.objects.get(&key) {
            Some(&s) => s,
            None => {
                let s = self.slots.len() as u32;
                let mut a = at;
                for i in 0..n {
                    let (poly, va, stride) = self.poly(a, shadow, skip, volume);
                    let c = if quad { 4 } else { 3 };
                    let v: [u32; 4] = std::array::from_fn(|k| if k < c { self.vertex(va + stride * k as u32, poly, volume) } else { 0 });
                    let t = render::setup(poly, [v[0], v[1], v[2]], &self.verts, quad.then_some(v[3]), self.cull(poly) * (!volume) as u32, cull_val, false);
                    // Triangle vide d'un volume : gardé, le dernier du volume en ferme le compte.
                    let t = t.or_else(|| volume.then(|| render::Tri::empty(poly)));
                    let t = self.push(t, (word & 0x1F_FFFF) << 4 | i);
                    self.slots.push(t);
                    a = va + stride * c as u32;
                }
                self.objects.insert(key, s);
                s
            }
        };
        for k in 0..n {
            let t = self.slots[(first + k) as usize];
            if t != NONE - 1 {
                self.refs.push(t);
            }
        }
    }
    fn push(&mut self, t: Option<render::Tri>, key: u32) -> u32 {
        match t {
            Some(mut t) => {
                t.key = key;
                self.tris.push(t);
                self.tris.len() as u32 - 1
            }
            // Écarté.
            None => NONE - 1,
        }
    }

    fn list(&mut self, ptr: u32, volume: bool) -> List {
        let start = self.refs.len() as u32;
        if ptr >> 31 != 0 {
            return List { start, end: start };
        }
        let mut a = ptr & 0x7F_FFFC;
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 100_000 {
                break;
            }
            let w = self.p.r32(a);
            if w >> 31 == 0 || matches!(w >> 29, 4 | 5) {
                if w >> 31 != 0 || w >> 25 & 63 != 0 {
                    self.object(w, volume);
                }
                a += 4;
            } else if w >> 29 == 7 {
                if w >> 28 & 1 != 0 {
                    break;
                }
                a = w & 0x7F_FFFC;
            } else {
                a += 4;
            }
        }
        List { start, end: self.refs.len() as u32 }
    }

    fn build(mut self) -> Scene {
        let cfg = self.p.reg(FPU_PARAM_CFG);
        let six = cfg >> 21 & 1 != 0;
        let presort_all = self.p.reg(ISP_FEED_CFG) & 1 != 0;
        let mut tiles: Vec<TileJob> = Vec::new();
        let mut a = self.p.reg(REGION_BASE) & 0x7F_FFFC;
        // Fond : premier objet.
        let bt = self.p.reg(ISP_BACKGND_T);
        let bd = f32::from_bits(self.p.reg(ISP_BACKGND_D) & !15);
        let (skip, shadow) = (bt >> 24 & 7, bt >> 27 & 1 != 0);
        let at = self.base.wrapping_add((bt >> 3 & 0x1F_FFFF) * 4) & 0x7F_FFFC;
        let (poly, va, stride) = self.poly(at, shadow, skip, false);
        let start = va + stride * (bt & 7);
        let v: [u32; 3] = std::array::from_fn(|k| self.vertex(start + stride * k as u32, poly, false));
        // Les trois sommets définissent le plan du fond, qui remplit l'écran.
        let t = render::setup(poly, v, &self.verts, None, 0, 0.0, false);
        let background = match t {
            Some(t) => {
                self.tris.push(t);
                self.tris.len() as u32 - 1
            }
            None => {
                // Plan sans surface : couleur unie du dernier sommet.
                let last = self.verts[v[2] as usize];
                let k = self.verts.len() as u32;
                for (x, y) in [(0.0, 0.0), (640.0, 0.0), (0.0, 480.0)] {
                    self.verts.push(Vertex { x, y, z: if last.z.is_finite() && last.z != 0.0 { last.z } else { 1.0 }, ..last });
                }
                let t = render::setup(poly, [k, k + 1, k + 2], &self.verts, None, 0, 0.0, false).unwrap();
                self.tris.push(t);
                self.tris.len() as u32 - 1
            }
        };
        let (mut mx, mut my) = (0, 0);
        let mut place = vec![NONE; 64 * 64];
        for _ in 0..4096 {
            let c = self.p.r32(a);
            let ptr: [u32; 5] = std::array::from_fn(|i| if i < 4 || six { self.p.r32(a + 4 + 4 * i as u32) } else { 1 << 31 });
            a += if six { 24 } else { 20 };
            let (x, y) = (c >> 2 & 63, c >> 8 & 63);
            (mx, my) = (mx.max(x), my.max(y));
            let lists = [self.list(ptr[0], false), self.list(ptr[1], true), self.list(ptr[2], false), self.list(ptr[3], true), self.list(ptr[4], false)];
            let pass = Pass { keep_z: c >> 30 & 1 != 0, keep_color: c >> 28 & 1 != 0, presort: if six { c >> 29 & 1 != 0 } else { presort_all }, lists };
            // Une tuile reprise plus loin est dessinée à la suite de ses premiers passages.
            let at = &mut place[(y * 64 + x) as usize];
            if *at == NONE {
                *at = tiles.len() as u32;
                tiles.push(TileJob { x, y, passes: vec![pass] });
            } else {
                tiles[*at as usize].passes.push(pass);
            }
            if c >> 31 != 0 {
                break;
            }
        }
        // Passage vide suivi d'un autre qui repart du fond (première entrée factice de beaucoup de jeux) : sans effet.
        let bg = &self.polys[self.tris[background as usize].poly as usize];
        if bg.tsp[..1 + bg.two as usize].iter().all(|&t| t >> 24 == 0x20) {
            for t in &mut tiles {
                while t.passes.len() > 1 && !t.passes[1].keep_z && t.passes[0].lists.iter().all(|l| l.start == l.end) {
                    t.passes.remove(0);
                }
            }
        }
        let d = self.p.reg(FOG_DENSITY);
        // Exposant signé sur 8 bits, mantisse 1.7.
        let e = d as u8 as i8 as i32;
        let m = (d >> 8 & 255) as f32 / 128.0;
        let pow = f32::from_bits(((e.clamp(-126, 127) + 127) as u32) << 23);
        let r = |i: usize| self.p.reg(i);
        Scene {
            width: (mx as usize + 1) * TILE,
            height: (my as usize + 1) * TILE,
            half: if r(HALF_OFFSET) & 1 != 0 { 0.5 } else { 0.0 },
            pt_ref: r(PT_ALPHA_REF) & 255,
            shad_scale: r(FPU_SHAD_SCALE),
            fog_table: std::array::from_fn(|i| r(0x200 + 4 * i)),
            fog_density: m * pow,
            fog_col: [r(FOG_COL_RAM), r(FOG_COL_VERT)],
            clamp_max: r(FOG_CLAMP_MAX),
            clamp_min: r(FOG_CLAMP_MIN),
            min_z: 0.0,
            pack: None,
            background,
            background_d: bd,
            polys: self.polys,
            verts: self.verts,
            tris: self.tris,
            refs: self.refs,
            tiles,
        }
    }
}
