//! Moteur géométrique : FIFO de commandes, matrices, éclairage, découpe, listes de sommets et de
//! polygones. Les commandes sont exécutées aussitôt reçues, sauf après SWAP_BUFFERS : elles attendent
//! alors le VBlank (et l'ARM9 aussi, au-delà de 256 entrées).
use std::collections::VecDeque;

type Mat = [i32; 16];
const ID: Mat = [0x1000, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0, 0x1000];

pub const MAX_VERTS: usize = 6144;
pub const MAX_POLYS: usize = 2048;

#[derive(Clone, Copy, Default, Debug)]
struct Vtx {
    p: [i32; 4],
    /// Couleur : 5 bits, virgule de 12 bits.
    c: [i32; 3],
    t: [i32; 2],
    clipped: bool,
}

/// Sommet à l'écran.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub w: i32,
    /// Couleur sur 9 bits.
    pub c: [i32; 3],
    pub t: [i32; 2],
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Poly {
    pub pts: [Point; 10],
    pub n: usize,
    pub attr: u32,
    pub tex: u32,
    pub pal: u32,
    pub wbuffer: bool,
    pub translucent: bool,
    pub top: i32,
    pub bottom: i32,
}

/// Réglages du rendu, figés pour une image.
#[derive(Clone, PartialEq)]
pub struct RenderRegs {
    pub disp3dcnt: u16,
    pub clear_color: u32,
    pub clear_depth: u16,
    pub clear_offset: u16,
    pub alpha_ref: u8,
    pub fog_color: u32,
    pub fog_offset: u16,
    pub fog_table: [u8; 32],
    pub edge: [u16; 8],
    pub toon: [u16; 32],
}

pub struct Geometry {
    pub disp3dcnt: u16,
    pub regs: RenderRegs,
    stat_irq: u32,
    error: bool,
    /// FIFO empaquetée : commandes restantes du mot, paramètres reçus.
    packed: u32,
    params: Vec<u32>,
    queue: VecDeque<(u8, u32)>,
    exec: Vec<u32>,
    pending_swap: bool,
    swap_attr: u32,
    flush_attr: u32,
    mode: u32,
    proj: Mat,
    pos: Mat,
    vec: Mat,
    tex: Mat,
    proj_stack: Mat,
    tex_stack: Mat,
    pos_stack: Box<[Mat; 32]>,
    vec_stack: Box<[Mat; 32]>,
    proj_sp: u32,
    tex_sp: u32,
    pos_sp: u32,
    clip: Mat,
    clip_dirty: bool,
    viewport: [i32; 6],
    color: [i32; 3],
    raw_tex: [i32; 2],
    texcoord: [i32; 2],
    normal: [i32; 3],
    vtx: [i32; 3],
    attr_next: u32,
    attr: u32,
    texparam: u32,
    palbase: u32,
    diffuse: [i32; 3],
    ambient: [i32; 3],
    specular: [i32; 3],
    emission: [i32; 3],
    light_dir: [[i32; 3]; 4],
    light_color: [[i32; 3]; 4],
    shininess: [u8; 128],
    shiny_on: bool,
    prim: u32,
    prim_count: u32,
    strip: Vec<Vtx>,
    strip_odd: bool,
    last_shared: bool,
    pub polys: Vec<Poly>,
    nverts: usize,
    /// Liste affichée (prise par le rastériseur) et numéro de l'échange.
    pub ready: Vec<Poly>,
    pub swaps: u64,
    box_result: bool,
    pos_result: [i32; 4],
    vec_result: [i16; 3],
    dot_depth: u32,
    pub commands: u64,
}

fn params(cmd: u8) -> usize {
    match cmd {
        0x10 | 0x12..=0x14 | 0x20..=0x22 | 0x24..=0x2B | 0x30..=0x33 | 0x40 | 0x50 | 0x60 | 0x72 => 1,
        0x16 | 0x18 => 16,
        0x17 | 0x19 => 12,
        0x1A => 9,
        0x1B | 0x1C | 0x70 => 3,
        0x23 | 0x71 => 2,
        0x34 => 32,
        _ => 0,
    }
}

fn mul(a: &Mat, b: &Mat) -> Mat {
    std::array::from_fn(|i| {
        let (r, c) = (i / 4, i % 4);
        let s: i64 = (0..4).map(|k| a[r * 4 + k] as i64 * b[k * 4 + c] as i64).sum();
        (s >> 12) as i32
    })
}
fn rgb5(v: u32) -> [i32; 3] {
    [(v & 31) as i32, (v >> 5 & 31) as i32, (v >> 10 & 31) as i32]
}
fn s10(v: u32) -> i32 {
    (v << 22) as i32 >> 22
}

impl Geometry {
    pub fn new() -> Geometry {
        Geometry {
            disp3dcnt: 0,
            regs: RenderRegs {
                disp3dcnt: 0,
                clear_color: 0,
                clear_depth: 0x7FFF,
                clear_offset: 0,
                alpha_ref: 0,
                fog_color: 0,
                fog_offset: 0,
                fog_table: [0; 32],
                edge: [0; 8],
                toon: [0; 32],
            },
            stat_irq: 0,
            error: false,
            packed: 0,
            params: Vec::new(),
            queue: VecDeque::new(),
            exec: Vec::new(),
            pending_swap: false,
            swap_attr: 0,
            flush_attr: 0,
            mode: 0,
            proj: ID,
            pos: ID,
            vec: ID,
            tex: ID,
            proj_stack: ID,
            tex_stack: ID,
            pos_stack: Box::new([ID; 32]),
            vec_stack: Box::new([ID; 32]),
            proj_sp: 0,
            tex_sp: 0,
            pos_sp: 0,
            clip: ID,
            clip_dirty: true,
            viewport: [0, 191, 255, 0, 256, 192],
            color: [31; 3],
            raw_tex: [0; 2],
            texcoord: [0; 2],
            normal: [0; 3],
            vtx: [0; 3],
            attr_next: 0,
            attr: 0,
            texparam: 0,
            palbase: 0,
            diffuse: [0; 3],
            ambient: [0; 3],
            specular: [0; 3],
            emission: [0; 3],
            light_dir: [[0; 3]; 4],
            light_color: [[0; 3]; 4],
            shininess: [0; 128],
            shiny_on: false,
            prim: 0,
            prim_count: 0,
            strip: Vec::new(),
            strip_odd: false,
            last_shared: false,
            polys: Vec::new(),
            nverts: 0,
            ready: Vec::new(),
            swaps: 0,
            box_result: false,
            pos_result: [0; 4],
            vec_result: [0; 3],
            dot_depth: 0x7FFF,
            commands: 0,
        }
    }

    // --- Registres ---

    pub fn stalled(&self) -> bool {
        self.pending_swap && self.queue.len() > 256
    }
    pub fn irq_wanted(&self) -> bool {
        match self.stat_irq {
            1 => self.queue.len() < 128,
            2 => self.queue.is_empty(),
            _ => false,
        }
    }
    pub fn read(&mut self, a: u32) -> u32 {
        match a & 0xFFF {
            0x320 => 46,
            0x600 => {
                let n = self.queue.len().min(256) as u32;
                (self.box_result as u32) << 1
                    | (self.pos_sp & 31) << 8
                    | (self.proj_sp & 1) << 13
                    | (self.error as u32) << 15
                    | n << 16
                    | ((n < 128) as u32) << 25
                    | ((n == 0) as u32) << 26
                    | (self.pending_swap as u32) << 27
                    | self.stat_irq << 30
            }
            0x604 => self.polys.len() as u32 | (self.nverts as u32) << 16,
            o @ 0x620..=0x62F => self.pos_result[((o - 0x620) / 4) as usize] as u32,
            0x630 => self.vec_result[0] as u16 as u32 | (self.vec_result[1] as u16 as u32) << 16,
            0x634 => self.vec_result[2] as u16 as u32,
            o @ 0x640..=0x67F => {
                self.update_clip();
                self.clip[((o - 0x640) / 4) as usize] as u32
            }
            o @ 0x680..=0x6A3 => {
                let i = ((o - 0x680) / 4) as usize;
                self.vec[i / 3 * 4 + i % 3] as u32
            }
            _ => 0,
        }
    }
    pub fn write_small(&mut self, o: u32, size: u32, v: u32) {
        if size == 2 {
            self.write_small(o, 1, v & 0xFF);
            self.write_small(o + 1, 1, v >> 8 & 0xFF);
            return;
        }
        let b = v as u8;
        let set16 = |r: &mut u16, hi: bool| *r = if hi { *r & 0xFF | (b as u16) << 8 } else { *r & 0xFF00 | b as u16 };
        let set32 = |r: &mut u32, k: u32| *r = *r & !(0xFF << (8 * k)) | (b as u32) << (8 * k);
        let g = &mut self.regs;
        match o {
            0x330..=0x33F => set16(&mut g.edge[((o - 0x330) / 2) as usize], o & 1 != 0),
            0x340 => g.alpha_ref = b & 31,
            0x350..=0x353 => set32(&mut g.clear_color, o & 3),
            0x354 | 0x355 => set16(&mut g.clear_depth, o & 1 != 0),
            0x356 | 0x357 => set16(&mut g.clear_offset, o & 1 != 0),
            0x358..=0x35B => set32(&mut g.fog_color, o & 3),
            0x35C | 0x35D => set16(&mut g.fog_offset, o & 1 != 0),
            0x360..=0x37F => g.fog_table[(o - 0x360) as usize] = b & 0x7F,
            0x380..=0x3BF => set16(&mut g.toon[((o - 0x380) / 2) as usize], o & 1 != 0),
            0x600..=0x603 => {
                if o == 0x601 && b & 0x80 != 0 {
                    self.error = false;
                    self.proj_sp = 0;
                    self.tex_sp = 0;
                }
                if o == 0x603 {
                    self.stat_irq = b as u32 >> 6;
                }
            }
            0x610 | 0x611 => set32(&mut self.dot_depth, o & 1),
            _ => {}
        }
    }
    pub fn write(&mut self, o: u32, v: u32) {
        match o {
            0x400..=0x43F => self.fifo(v),
            0x440..=0x5FF => {
                // Port direct : un mot par paramètre (au moins un mot par commande).
                self.push(((o - 0x400) / 4) as u8, v);
            }
            _ => {
                for k in 0..4 {
                    self.write_small(o + k, 1, v >> (8 * k) & 0xFF);
                }
            }
        }
    }
    fn fifo(&mut self, v: u32) {
        if self.packed == 0 {
            self.packed = v;
            self.skip_empty();
            return;
        }
        let cmd = self.packed as u8;
        self.params.push(v);
        self.push(cmd, v);
        if self.params.len() >= params(cmd) {
            self.params.clear();
            self.packed >>= 8;
            self.skip_empty();
        }
    }
    /// Commandes sans paramètre en tête du mot empaqueté.
    fn skip_empty(&mut self) {
        while self.packed != 0 {
            let cmd = self.packed as u8;
            if params(cmd) != 0 {
                return;
            }
            if cmd != 0 {
                self.push(cmd, 0);
            }
            self.packed >>= 8;
        }
    }
    fn push(&mut self, cmd: u8, v: u32) {
        if self.pending_swap {
            self.queue.push_back((cmd, v));
        } else {
            self.feed(cmd, v);
        }
    }
    fn feed(&mut self, cmd: u8, v: u32) {
        let n = params(cmd);
        if n <= 1 {
            self.exec.clear();
            self.exec.push(v);
            self.run(cmd);
            self.exec.clear();
            return;
        }
        self.exec.push(v);
        if self.exec.len() >= n {
            self.run(cmd);
            self.exec.clear();
        }
    }
    /// VBlank : échange des listes si demandé, puis commandes en attente.
    pub fn vblank(&mut self) -> bool {
        if !self.pending_swap {
            return false;
        }
        self.pending_swap = false;
        self.swaps += 1;
        std::mem::swap(&mut self.ready, &mut self.polys);
        self.polys.clear();
        self.nverts = 0;
        // Polygones opaques d'abord, puis translucides (triés par ordonnée sauf tri manuel).
        let manual = self.swap_attr & 1 != 0;
        let key = |p: &Poly| if p.translucent { (1, if manual { 0 } else { p.bottom }, if manual { 0 } else { p.top }) } else { (0, p.bottom, p.top) };
        self.ready.sort_by_key(key);
        self.flush_attr = self.swap_attr;
        while !self.pending_swap {
            let Some((c, v)) = self.queue.pop_front() else { break };
            self.feed(c, v);
        }
        true
    }

    // --- Commandes ---

    fn update_clip(&mut self) {
        if self.clip_dirty {
            self.clip = mul(&self.pos, &self.proj);
            self.clip_dirty = false;
        }
    }
    fn mat_load(&mut self, m: Mat) {
        match self.mode {
            0 => self.proj = m,
            1 => self.pos = m,
            2 => {
                self.pos = m;
                self.vec = m;
            }
            _ => self.tex = m,
        }
        self.clip_dirty = true;
    }
    fn mat_mul(&mut self, m: &Mat, scale: bool) {
        match self.mode {
            0 => self.proj = mul(m, &self.proj),
            1 => self.pos = mul(m, &self.pos),
            2 => {
                self.pos = mul(m, &self.pos);
                if !scale {
                    self.vec = mul(m, &self.vec);
                }
            }
            _ => self.tex = mul(m, &self.tex),
        }
        self.clip_dirty = true;
    }
    fn param_mat(&self, rows: usize, cols: usize) -> Mat {
        let mut m = ID;
        for r in 0..rows {
            for c in 0..cols {
                m[r * 4 + c] = self.exec[r * cols + c] as i32;
            }
        }
        m
    }
    fn run(&mut self, cmd: u8) {
        self.commands += 1;
        let p = self.exec[0];
        match cmd {
            0x10 => self.mode = p & 3,
            0x11 => match self.mode {
                0 => {
                    self.error |= self.proj_sp != 0;
                    self.proj_stack = self.proj;
                    self.proj_sp = (self.proj_sp + 1) & 1;
                }
                3 => {
                    self.tex_stack = self.tex;
                    self.tex_sp = (self.tex_sp + 1) & 1;
                }
                _ => {
                    self.error |= self.pos_sp >= 31;
                    let i = (self.pos_sp & 31) as usize;
                    self.pos_stack[i] = self.pos;
                    self.vec_stack[i] = self.vec;
                    self.pos_sp = (self.pos_sp + 1) & 63;
                }
            },
            0x12 => {
                match self.mode {
                    0 => {
                        self.proj_sp = (self.proj_sp.wrapping_sub(1)) & 1;
                        self.proj = self.proj_stack;
                    }
                    3 => {
                        self.tex_sp = (self.tex_sp.wrapping_sub(1)) & 1;
                        self.tex = self.tex_stack;
                    }
                    _ => {
                        let off = (p << 26) as i32 >> 26;
                        self.pos_sp = (self.pos_sp as i32 - off) as u32 & 63;
                        self.error |= self.pos_sp >= 31;
                        let i = (self.pos_sp & 31) as usize;
                        self.pos = self.pos_stack[i];
                        self.vec = self.vec_stack[i];
                    }
                }
                self.clip_dirty = true;
            }
            0x13 => match self.mode {
                0 => self.proj_stack = self.proj,
                3 => self.tex_stack = self.tex,
                _ => {
                    self.error |= p & 31 == 31;
                    self.pos_stack[(p & 31) as usize] = self.pos;
                    self.vec_stack[(p & 31) as usize] = self.vec;
                }
            },
            0x14 => {
                match self.mode {
                    0 => self.proj = self.proj_stack,
                    3 => self.tex = self.tex_stack,
                    _ => {
                        self.error |= p & 31 == 31;
                        self.pos = self.pos_stack[(p & 31) as usize];
                        self.vec = self.vec_stack[(p & 31) as usize];
                    }
                }
                self.clip_dirty = true;
            }
            0x15 => self.mat_load(ID),
            0x16 => self.mat_load(self.param_mat(4, 4)),
            0x17 => self.mat_load(self.param_mat(4, 3)),
            0x18 => self.mat_mul(&self.param_mat(4, 4), false),
            0x19 => self.mat_mul(&self.param_mat(4, 3), false),
            0x1A => self.mat_mul(&self.param_mat(3, 3), false),
            0x1B => {
                let mut m = ID;
                for k in 0..3 {
                    m[k * 5] = self.exec[k] as i32;
                }
                self.mat_mul(&m, true);
            }
            0x1C => {
                let mut m = ID;
                for k in 0..3 {
                    m[12 + k] = self.exec[k] as i32;
                }
                self.mat_mul(&m, false);
            }
            0x20 => self.color = rgb5(p),
            0x21 => {
                self.normal = [s10(p), s10(p >> 10), s10(p >> 20)];
                self.light();
            }
            0x22 => {
                self.raw_tex = [p as i16 as i32, (p >> 16) as i16 as i32];
                self.texcoord = self.raw_tex;
                if self.texparam >> 30 == 1 {
                    let (s, t, m) = (self.raw_tex[0] as i64, self.raw_tex[1] as i64, &self.tex);
                    for k in 0..2 {
                        let v = s * m[k] as i64 + t * m[4 + k] as i64 + m[8 + k] as i64 + m[12 + k] as i64;
                        self.texcoord[k] = (v >> 12) as i16 as i32;
                    }
                }
            }
            0x23 => {
                self.vtx = [p as i16 as i32, (p >> 16) as i16 as i32, self.exec[1] as i16 as i32];
                self.vertex();
            }
            0x24 => {
                self.vtx = [s10(p) << 6, s10(p >> 10) << 6, s10(p >> 20) << 6];
                self.vertex();
            }
            0x25 => {
                self.vtx[0] = p as i16 as i32;
                self.vtx[1] = (p >> 16) as i16 as i32;
                self.vertex();
            }
            0x26 => {
                self.vtx[0] = p as i16 as i32;
                self.vtx[2] = (p >> 16) as i16 as i32;
                self.vertex();
            }
            0x27 => {
                self.vtx[1] = p as i16 as i32;
                self.vtx[2] = (p >> 16) as i16 as i32;
                self.vertex();
            }
            0x28 => {
                for k in 0..3 {
                    self.vtx[k] = (self.vtx[k] + s10(p >> (10 * k))) as i16 as i32;
                }
                self.vertex();
            }
            0x29 => self.attr_next = p,
            0x2A => self.texparam = p,
            0x2B => self.palbase = p & 0x1FFF,
            0x30 => {
                self.diffuse = rgb5(p);
                self.ambient = rgb5(p >> 16);
                if p & 0x8000 != 0 {
                    self.color = self.diffuse;
                }
            }
            0x31 => {
                self.specular = rgb5(p);
                self.emission = rgb5(p >> 16);
                self.shiny_on = p & 0x8000 != 0;
            }
            0x32 => {
                let d = [s10(p), s10(p >> 10), s10(p >> 20)];
                self.light_dir[(p >> 30) as usize] = self.rotate(d);
            }
            0x33 => self.light_color[(p >> 30) as usize] = rgb5(p),
            0x34 => {
                for i in 0..32 {
                    self.shininess[i * 4..i * 4 + 4].copy_from_slice(&self.exec[i].to_le_bytes());
                }
            }
            0x40 => {
                self.prim = p & 3;
                self.prim_count = 0;
                self.strip.clear();
                self.strip_odd = false;
                self.attr = self.attr_next;
                self.last_shared = false;
            }
            0x41 => {}
            0x50 => {
                self.pending_swap = true;
                self.swap_attr = p & 3;
            }
            0x60 => {
                let (x1, y1, x2, y2) = (p as u8 as i32, (p >> 8) as u8 as i32, (p >> 16) as u8 as i32, (p >> 24) as u8 as i32);
                let (a, b) = ((191 - y1) & 0xFF, (191 - y2) & 0xFF);
                self.viewport = [x1, a, x2, b, (x2 - x1 + 1) & 0x1FF, (a - b + 1) & 0xFF];
            }
            0x70 => self.box_test(),
            0x71 => {
                self.vtx = [p as i16 as i32, (p >> 16) as i16 as i32, self.exec[1] as i16 as i32];
                self.update_clip();
                self.pos_result = self.transform(self.vtx);
            }
            0x72 => {
                let r = self.rotate([s10(p), s10(p >> 10), s10(p >> 20)]);
                // Résultat sur 4.12, entrée sur 0.9.
                self.vec_result = std::array::from_fn(|k| ((r[k] << 3) as i16) << 3 >> 3);
            }
            _ => {}
        }
    }
    fn rotate(&self, v: [i32; 3]) -> [i32; 3] {
        let m = &self.vec;
        std::array::from_fn(|k| ((v[0] as i64 * m[k] as i64 + v[1] as i64 * m[4 + k] as i64 + v[2] as i64 * m[8 + k] as i64) >> 12) as i32)
    }
    fn transform(&self, v: [i32; 3]) -> [i32; 4] {
        let m = &self.clip;
        std::array::from_fn(|k| ((v[0] as i64 * m[k] as i64 + v[1] as i64 * m[4 + k] as i64 + v[2] as i64 * m[8 + k] as i64 + m[12 + k] as i64 * 0x1000) >> 12) as i32)
    }
    fn light(&mut self) {
        if self.texparam >> 30 == 2 {
            let (n, m) = (self.normal, &self.tex);
            for k in 0..2 {
                let v = n[0] as i64 * m[k] as i64 + n[1] as i64 * m[4 + k] as i64 + n[2] as i64 * m[8 + k] as i64;
                self.texcoord[k] = (self.raw_tex[k] as i64 + (v >> 21)) as i16 as i32;
            }
        }
        let n = self.rotate(self.normal);
        let mut c = self.emission;
        for i in 0..4 {
            if self.attr >> i & 1 == 0 {
                continue;
            }
            let d = self.light_dir[i];
            let dot = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
            let diff = (-dot >> 10).clamp(0, 255);
            let mut shine = -(((d[0] >> 1) * n[0] + (d[1] >> 1) * n[1] + ((d[2] - 0x200) >> 1) * n[2]) >> 10);
            if shine < 0 {
                shine = 0;
            } else if shine > 255 {
                shine = (0x100 - shine) & 0xFF;
            }
            shine = (((shine * shine) >> 7) - 0x100).max(0);
            if self.shiny_on {
                shine = self.shininess[(shine >> 1) as usize & 127] as i32;
            }
            for k in 0..3 {
                let l = self.light_color[i][k];
                c[k] += (self.specular[k] * l * shine) >> 13;
                c[k] += (self.diffuse[k] * l * diff) >> 13;
                c[k] += (self.ambient[k] * l) >> 5;
            }
        }
        self.color = c.map(|v| v.min(31));
    }

    fn vertex(&mut self) {
        self.update_clip();
        let p = self.transform(self.vtx);
        if self.texparam >> 30 == 3 {
            let (v, m) = (self.vtx, &self.tex);
            for k in 0..2 {
                let s = v[0] as i64 * m[k] as i64 + v[1] as i64 * m[4 + k] as i64 + v[2] as i64 * m[8 + k] as i64;
                self.texcoord[k] = ((s >> 24) + self.raw_tex[k] as i64) as i16 as i32;
            }
        }
        let c = self.color.map(|c| (c << 12) + 0xFFF);
        self.strip.push(Vtx { p, c, t: self.texcoord, clipped: false });
        match self.prim {
            0 if self.strip.len() == 3 => {
                let s = std::mem::take(&mut self.strip);
                self.polygon(&s, false);
                self.strip = s;
                self.strip.clear();
            }
            1 if self.strip.len() == 4 => {
                let s = std::mem::take(&mut self.strip);
                self.polygon(&s, false);
                self.strip = s;
                self.strip.clear();
            }
            2 if self.strip.len() == 3 => {
                let s = [self.strip[0], self.strip[1], self.strip[2]];
                let q = if self.strip_odd { [s[1], s[0], s[2]] } else { s };
                self.strip_odd = !self.strip_odd;
                self.polygon(&q, self.prim_count > 0);
                self.prim_count += 1;
                self.strip.remove(0);
            }
            3 if self.strip.len() == 4 => {
                let s = [self.strip[0], self.strip[1], self.strip[3], self.strip[2]];
                self.polygon(&s, self.prim_count > 0);
                self.prim_count += 1;
                self.strip.drain(..2);
            }
            _ => {}
        }
    }

    fn polygon(&mut self, v: &[Vtx], strip: bool) {
        // Face vue, d'après les coordonnées de découpe.
        let (a, b, c) = (&v[0].p, &v[1].p, &v[2].p);
        let d = |x: &[i32; 4], i: usize| x[i] as i64 - b[i] as i64;
        let mut nx = d(a, 1) * d(c, 3) - d(a, 3) * d(c, 1);
        let mut ny = d(a, 3) * d(c, 0) - d(a, 0) * d(c, 3);
        let mut nz = d(a, 0) * d(c, 1) - d(a, 1) * d(c, 0);
        while [nx, ny, nz].iter().any(|&n| n as i32 as i64 != n) {
            nx >>= 4;
            ny >>= 4;
            nz >>= 4;
        }
        let dot = b[0] as i64 * nx + b[1] as i64 * ny + b[3] as i64 * nz;
        let front = dot <= 0;
        if self.attr >> if front { 7 } else { 6 } & 1 == 0 {
            return;
        }
        let mut pts: Vec<Vtx> = Vec::with_capacity(10);
        pts.extend_from_slice(v);
        if !clip_all(&mut pts, self.attr & 0x1000 != 0) {
            return;
        }
        let reused = if strip { 2 } else { 0 };
        if self.polys.len() >= MAX_POLYS || self.nverts + pts.len() - reused.min(pts.len()) > MAX_VERTS {
            self.regs.disp3dcnt |= 0x2000;
            return;
        }
        self.nverts += pts.len() - reused.min(pts.len());
        let wbuffer = self.flush_attr & 2 != 0;
        let mut poly = Poly { n: pts.len(), attr: self.attr, tex: self.texparam, pal: self.palbase, wbuffer, top: 255, bottom: 0, ..Default::default() };
        // Taille des W, par pas de 4 bits.
        let mut wsize = 0;
        for p in &pts {
            while wsize < 32 && (p.p[3] as u32 as u64) >> wsize != 0 {
                wsize += 4;
            }
        }
        let vp = self.viewport;
        for (q, p) in poly.pts.iter_mut().zip(&pts) {
            let w = p.p[3] as i64;
            let (x, y) = if w == 0 {
                (0, 0)
            } else {
                ((p.p[0] as i64 + w) * vp[4] as i64 / (w * 2) + vp[0] as i64, (-(p.p[1] as i64) + w) * vp[5] as i64 / (w * 2) + vp[3] as i64)
            };
            q.x = (x & 0x1FF) as i32;
            q.y = (y & 0xFF) as i32;
            q.w = if wsize < 16 { (w << (16 - wsize)) as i32 } else { (w >> (wsize - 16)) as i32 };
            let z = if wbuffer {
                w
            } else if w != 0 {
                (p.p[2] as i64 * 0x4000 / w + 0x3FFF) * 0x200
            } else {
                0x7FFE00
            };
            q.z = z.clamp(0, 0xFF_FFFF) as i32;
            q.c = p.c.map(|c| {
                let c = c >> 12;
                if c != 0 {
                    (c << 4) + 15
                } else {
                    0
                }
            });
            q.t = p.t;
            poly.top = poly.top.min(q.y);
            poly.bottom = poly.bottom.max(q.y);
        }
        let alpha = self.attr >> 16 & 31;
        let fmt = self.texparam >> 26 & 7;
        poly.translucent = (alpha > 0 && alpha < 31) || (matches!(fmt, 1 | 6) && self.attr >> 4 & 3 != 1) || self.attr >> 4 & 3 == 3;
        self.polys.push(poly);
    }

    fn box_test(&mut self) {
        let e = |i: usize, hi: bool| {
            let v = self.exec[i];
            if hi {
                (v >> 16) as i16 as i32
            } else {
                v as i16 as i32
            }
        };
        let (x, y, z, w, h, d) = (e(0, false), e(0, true), e(1, false), e(1, true), e(2, false), e(2, true));
        self.update_clip();
        let c: Vec<Vtx> = (0..8)
            .map(|i| Vtx { p: self.transform([x + if i & 1 != 0 { w } else { 0 }, y + if i & 2 != 0 { h } else { 0 }, z + if i & 4 != 0 { d } else { 0 }]), ..Default::default() })
            .collect();
        const FACES: [[usize; 4]; 6] = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
        self.box_result = FACES.iter().any(|f| {
            let mut v: Vec<Vtx> = f.iter().map(|&i| c[i]).collect();
            clip_all(&mut v, true)
        });
    }
}

/// Découpe par les six plans ; faux s'il ne reste rien. `far` : découpe par le plan éloigné (sinon le
/// polygone qui le coupe disparaît).
fn clip_all(pts: &mut Vec<Vtx>, far: bool) -> bool {
    if !far && pts.iter().any(|v| v.p[2] > v.p[3]) {
        return false;
    }
    for axis in [2usize, 1, 0] {
        for sign in [1i64, -1] {
            // Dedans : sign × c <= w.
            let dist = |v: &Vtx| v.p[3] as i64 - sign * v.p[axis] as i64;
            if pts.iter().all(|v| dist(v) >= 0) {
                continue;
            }
            let n = pts.len();
            let mut out = Vec::with_capacity(10);
            for i in 0..n {
                let (a, b) = (&pts[i], &pts[(i + 1) % n]);
                let (da, db) = (dist(a), dist(b));
                if da >= 0 {
                    out.push(*a);
                }
                if (da >= 0) != (db >= 0) {
                    // Toujours du point intérieur vers l'extérieur (arêtes partagées identiques).
                    let (p, q, dp, dq) = if da >= 0 { (a, b, da, db) } else { (b, a, db, da) };
                    let den = dp - dq;
                    let lerp = |x: i32, y: i32| (x as i64 + (y as i64 - x as i64) * dp / den) as i32;
                    let mut v = Vtx { p: [0; 4], c: [0; 3], t: [0; 2], clipped: true };
                    for k in 0..4 {
                        v.p[k] = lerp(p.p[k], q.p[k]);
                    }
                    v.p[axis] = (sign * v.p[3] as i64) as i32;
                    for k in 0..3 {
                        v.c[k] = lerp(p.c[k], q.c[k]);
                    }
                    for k in 0..2 {
                        v.t[k] = lerp(p.t[k], q.t[k]);
                    }
                    out.push(v);
                }
            }
            *pts = out;
            if pts.len() < 3 {
                return false;
            }
            pts.truncate(10);
        }
    }
    pts.len() >= 3
}
