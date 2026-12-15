//! VDP2 : plans NBG0-3 et RBG0-1 (cellules ou bitmap), sprites du VDP1, fenêtres, priorités, mélanges. Les
//! registres sont pris au début de chaque ligne ; les lignes en attente sont dessinées ensemble, sur plusieurs
//! fils, avant tout changement de la mémoire qu'elles lisent.
use super::pool::Pool;
use super::vdp1::Vdp1;

pub const MAX_W: usize = 704;
pub const MAX_H: usize = 512;

/// Paramètres de rotation d'une ligne (16 bits de fraction).
#[derive(Clone, Copy, Default)]
struct Rot {
    x: i64,
    y: i64,
    dx: i64,
    dy: i64,
    xp: i64,
    yp: i64,
    kx: i64,
    ky: i64,
    ka: i64,
    dka: i64,
}

#[derive(Clone)]
struct Line {
    r: [u16; 144],
    y: usize,
    /// Ligne de l'image produite.
    out: usize,
    double: bool,
    field: usize,
    rot: [Rot; 2],
    /// VDP1 : image montrée et TVMR.
    fb: usize,
    tvm: u16,
    die: bool,
}

impl Line {
    /// Un plan dépend de la fenêtre des sprites : ses points sont donnés avec et sans elle.
    fn two_sets(&self) -> bool {
        self.r[0] & 0x8000 != 0 && (self.r[0x6A] | self.r[0x68] | self.r[0x68] >> 8 | self.r[0x69] | self.r[0x69] >> 8) & 0x20 != 0
    }
}
/// Mots de réglages d'une ligne pour gpu/mix.wgsl.
pub const MIX_LINE: usize = 32;

pub struct Vdp2 {
    pub vram: Box<[u8]>,
    pub cram: Box<[u8]>,
    pub r: [u16; 144],
    colors: Box<[u32; 2048]>,
    colors_dirty: bool,
    pending: Vec<Line>,
    pub frame: Vec<u32>,
    pub size: (usize, usize),
    pub field: usize,
    /// Accumulateurs de rotation (Xst, Yst, KAst) des deux jeux de paramètres.
    acc: [[i64; 3]; 2],
    pool: Pool,
    pub line_count: u64,
    pub flushes: u64,
    pub vcnt_latch: u16,
    pub hcnt_latch: u16,
    /// Processeur graphique : pages de la mémoire écrites et couleurs changées depuis le dernier envoi.
    vdirty: [u64; 2],
    pal_dirty: bool,
    packed: Vec<u32>,
}

const TRANSPARENT: u32 = 0;
const CC: u32 = 1 << 27;
const SHADOW: u32 = 1 << 28;
const MSB: u32 = 1 << 31;

fn rgb15(c: u32) -> u32 {
    (c & 31) << 3 | (c & 0x3E0) << 6 | (c & 0x7C00) << 9
}

impl Vdp2 {
    pub fn new() -> Vdp2 {
        Vdp2 {
            vram: vec![0; 0x8_0010].into_boxed_slice(),
            cram: vec![0; 0x1000].into_boxed_slice(),
            r: [0; 144],
            colors: Box::new([0; 2048]),
            colors_dirty: true,
            pending: Vec::new(),
            frame: vec![0xFF00_0000; MAX_W * MAX_H],
            size: (320, 224),
            field: 0,
            acc: [[0; 3]; 2],
            pool: Pool::new(),
            line_count: 0,
            flushes: 0,
            vcnt_latch: 0,
            hcnt_latch: 0,
            vdirty: [0; 2],
            pal_dirty: true,
            packed: Vec::new(),
        }
    }
    pub fn reg(&self, o: usize) -> u16 {
        self.r[o >> 1]
    }
    pub fn height(&self) -> usize {
        match self.r[0] >> 4 & 3 {
            0 => 224,
            1 => 240,
            _ => 256,
        }
    }
    pub fn width(&self) -> usize {
        match self.r[0] & 3 {
            0 => 320,
            1 => 352,
            2 => 640,
            _ => 704,
        }
    }
    pub fn interlaced(&self) -> bool {
        self.r[0] >> 7 & 1 != 0
    }

    // --- Mémoire ---

    pub fn write_vram(&mut self, a: u32, v: u32, n: u32, v1: &mut Vdp1) {
        if !self.pending.is_empty() {
            self.flush(v1);
        }
        let a = (a & 0x7FFFF) as usize;
        for p in [a >> 12, (a + n as usize - 1 & 0x7FFFF) >> 12] {
            self.vdirty[p >> 6] |= 1 << (p & 63);
        }
        match n {
            1 => self.vram[a] = v as u8,
            2 => self.vram[a..a + 2].copy_from_slice(&(v as u16).to_be_bytes()),
            _ => self.vram[a..a + 4].copy_from_slice(&v.to_be_bytes()),
        }
    }
    pub fn read_cram(&self, a: u32, n: u32) -> u32 {
        (0..n).fold(0, |v, i| v << 8 | self.cram[(a + i & 0xFFF) as usize] as u32)
    }
    pub fn write_cram(&mut self, a: u32, v: u32, n: u32, v1: &mut Vdp1) {
        if !self.pending.is_empty() {
            self.flush(v1);
        }
        for i in 0..n {
            let b = (v >> (8 * (n - 1 - i))) as u8;
            let a = (a + i & 0xFFF) as usize;
            self.cram[a] = b;
            // Mode 0 : deux moitiés identiques.
            if self.r[7] >> 12 & 3 == 0 {
                self.cram[a ^ 0x800] = b;
            }
        }
        self.colors_dirty = true;
    }
    pub fn write_reg(&mut self, o: usize, v: u16) {
        if o >= 288 {
            return;
        }
        if o == 0x0E && (v ^ self.r[7]) & 0x3000 != 0 {
            self.colors_dirty = true;
        }
        self.r[o >> 1] = v;
    }
    fn update_colors(&mut self) {
        self.colors_dirty = false;
        self.pal_dirty = true;
        let mode = self.r[7] >> 12 & 3;
        for i in 0..2048usize {
            self.colors[i] = if mode >= 2 {
                let a = (i & 0x3FF) * 4;
                let v = u32::from_be_bytes([self.cram[a], self.cram[a + 1], self.cram[a + 2], self.cram[a + 3]]);
                v & 0xFF_FFFF | v & MSB
            } else {
                let a = if mode == 0 { (i & 0x3FF) * 2 } else { i * 2 };
                let v = (self.cram[a] as u32) << 8 | self.cram[a + 1] as u32;
                rgb15(v) | (v & 0x8000) << 16
            };
        }
    }

    // --- Lignes ---

    fn w32(&self, a: usize) -> i64 {
        let a = a & 0x7FFFC;
        i32::from_be_bytes([self.vram[a], self.vram[a + 1], self.vram[a + 2], self.vram[a + 3]]) as i64
    }
    fn latch_rot(&mut self, k: usize, first: bool) -> Rot {
        let base = (((self.r[0x5E] as usize & 7) << 16 | self.r[0x5F] as usize) << 1 & 0x7_FF7C) & !0x80 | k << 7;
        let f = |o: usize, bits: u32| -> i64 {
            let v = (self.w32(base + o) as i32) << (31 - bits) >> (31 - bits);
            (v & !0x3F) as i64
        };
        let h = |o: usize| -> i64 {
            let w = self.w32(base + (o & !3)) as u32;
            let w = if o & 2 == 0 { w >> 16 } else { w };
            (((w as i32) << 18 >> 18) as i64) << 16
        };
        let ctl = self.r[0x59] >> (8 * k);
        let (xst, yst, zst) = (f(0, 28), f(4, 28), f(8, 28));
        let (dxst, dyst) = (f(0x0C, 18), f(0x10, 18));
        let (dx, dy) = (f(0x14, 18), f(0x18, 18));
        let m: [i64; 6] = std::array::from_fn(|i| f(0x1C + 4 * i, 19));
        let [a, b, c, d, e, g] = m;
        let (px, py, pz) = (h(0x34), h(0x36), h(0x38));
        let (cx, cy, cz) = (h(0x3C), h(0x3E), h(0x40));
        let (mx, my) = (f(0x44, 29), f(0x48, 29));
        let (kx, ky) = (((self.w32(base + 0x4C) as i32) << 8 >> 8) as i64, ((self.w32(base + 0x50) as i32) << 8 >> 8) as i64);
        let kast = self.w32(base + 0x54) as u32 as i64 & !0x3F;
        let (dkast, dka) = (f(0x58, 25), f(0x5C, 25));
        let s = &mut self.acc[k];
        let cur = [xst, yst, kast];
        let step = [dxst, dyst, dkast];
        for i in 0..3 {
            s[i] = if first || ctl & 1 << i != 0 { cur[i] } else { s[i] + step[i] };
        }
        let mul = |a: i64, b: i64| a * b >> 16;
        let (ux, uy, uz) = (s[0] - px, s[1] - py, zst - pz);
        Rot {
            x: mul(a, ux) + mul(b, uy) + mul(c, uz),
            y: mul(d, ux) + mul(e, uy) + mul(g, uz),
            dx: mul(a, dx) + mul(b, dy),
            dy: mul(d, dx) + mul(e, dy),
            xp: mul(a, px - cx) + mul(b, py - cy) + mul(c, pz - cz) + cx + mx,
            yp: mul(d, px - cx) + mul(e, py - cy) + mul(g, pz - cz) + cy + my,
            kx,
            ky,
            ka: s[2],
            dka,
        }
    }
    /// Registres pris pour la ligne `y`.
    pub fn line(&mut self, y: usize, fb: usize, tvm: u16, die: bool) {
        let double = self.r[0] >> 6 & 3 == 3;
        let w = self.width();
        let h = self.height() * if double { 2 } else { 1 };
        if y == 0 {
            self.size = (w, h);
        }
        let out = if double { y * 2 + self.field } else { y };
        if out >= MAX_H {
            return;
        }
        let mut rot = [Rot::default(); 2];
        if self.r[0x10] & 0x30 != 0 || tvm & 2 != 0 {
            rot = [self.latch_rot(0, y == 0), self.latch_rot(1, y == 0)];
        }
        self.line_count += 1;
        self.pending.push(Line { r: self.r, y, out, double, field: self.field, rot, fb, tvm, die });
    }
    /// Dessine les lignes en attente.
    pub fn flush(&mut self, v1: &mut Vdp1) {
        if self.pending.is_empty() {
            return;
        }
        if self.colors_dirty {
            self.update_colors();
        }
        self.flushes += 1;
        let layout_of = |tvm: u16| match tvm & 7 {
            1 => 1,
            3 => 2,
            _ => 0,
        };
        if v1.gpu.as_ref().is_some_and(|g| g.mixed) {
            // Puces mobiles : plans calculés ici, sprites et composition là-bas (voir gpu/mix.wgsl).
            let g = v1.gpu.as_mut().unwrap();
            let lines = std::mem::take(&mut self.pending);
            let w = self.size.0;
            let pal = std::mem::take(&mut self.pal_dirty).then_some(&*self.colors);
            let (fb, layout) = (lines[0].fb, layout_of(lines[0].tvm));
            g.mix_begin(self.size, pal, fb, layout, &mut v1.fb);
            let mut at = g.mix_px.len();
            let first = g.mix_lines.len();
            let mut places = Vec::with_capacity(lines.len());
            for l in &lines {
                places.push(at);
                at += w * 4 * if l.two_sets() { 2 } else { 1 };
            }
            g.mix_px.resize(at, 0);
            g.mix_lines.resize(first + lines.len() * MIX_LINE, 0);
            let v = View { vram: &self.vram, cram: &self.cram, colors: &self.colors, fb: &v1.fb };
            let (px, par) = (g.mix_px.as_mut_ptr() as usize, unsafe { g.mix_lines.as_mut_ptr().add(first) } as usize);
            let f = |i: usize| {
                let l = &lines[i];
                let n = w * 4 * if l.two_sets() { 2 } else { 1 };
                // SAFETY : chaque ligne écrit ses propres morceaux, réservés ci-dessus.
                let (px, par) = unsafe { (std::slice::from_raw_parts_mut((px as *mut u32).add(places[i]), n), std::slice::from_raw_parts_mut((par as *mut u32).add(i * MIX_LINE), MIX_LINE)) };
                par[28] = places[i] as u32;
                Render::new(&v, l).mixed(w, px, par);
            };
            self.pool.run(lines.len(), &f);
            self.pending = lines;
            self.pending.clear();
            return;
        }
        if let Some(g) = &mut v1.gpu {
            // Processeur graphique : registres et paramètres de chaque ligne (voir gpu/vdp2.wgsl).
            let out = &mut self.packed;
            out.clear();
            for l in &self.pending {
                out.extend((0..72).map(|i| l.r[2 * i] as u32 | (l.r[2 * i + 1] as u32) << 16));
                out.extend_from_slice(&[l.y as u32, l.out as u32, l.double as u32 | (l.field as u32) << 1 | (l.die as u32) << 2 | (l.fb as u32) << 3 | (l.tvm as u32 & 7) << 4, 0]);
                for r in &l.rot {
                    for v in [r.x, r.y, r.dx, r.dy, r.xp, r.yp, r.kx, r.ky, r.ka, r.dka] {
                        out.extend_from_slice(&[v as u32, (v >> 32) as u32]);
                    }
                }
            }
            let first = &self.pending[0];
            let layout = layout_of(first.tvm);
            let pal = if std::mem::take(&mut self.pal_dirty) { Some((&*self.colors, &self.cram[..])) } else { None };
            g.vdp2(out, self.pending.len(), self.size, &self.vram, &mut self.vdirty, pal, first.fb, layout, &mut v1.fb);
            self.pending.clear();
            return;
        }
        let fb = &v1.fb;
        let lines = std::mem::take(&mut self.pending);
        let out = self.frame.as_mut_ptr() as usize;
        let v = View { vram: &self.vram, cram: &self.cram, colors: &self.colors, fb };
        let f = |i: usize| {
            let l = &lines[i];
            // SAFETY : chaque ligne écrit son propre rang de l'image.
            let row = unsafe { std::slice::from_raw_parts_mut((out as *mut u32).add(l.out * MAX_W), MAX_W) };
            Render::new(&v, l).run(row);
        };
        self.pool.run(lines.len(), &f);
        self.pending = lines;
        self.pending.clear();
    }
}

struct View<'a> {
    vram: &'a [u8],
    cram: &'a [u8],
    colors: &'a [u32; 2048],
    fb: &'a [Vec<u16>; 2],
}

type Row = [u32; MAX_W];

/// Types de sprites : position et largeur de la priorité, du mélange, largeur de la couleur, bit d'ombre.
const SPRITES: [(u32, u32, u32, u32, u32, bool); 16] = [
    (14, 2, 11, 3, 11, false),
    (13, 3, 11, 2, 11, false),
    (14, 1, 11, 3, 11, true),
    (13, 2, 11, 2, 11, true),
    (13, 2, 10, 3, 10, true),
    (12, 3, 11, 1, 11, true),
    (12, 3, 10, 2, 10, true),
    (12, 3, 9, 3, 9, true),
    (7, 1, 0, 0, 7, false),
    (7, 1, 6, 1, 6, false),
    (6, 2, 0, 0, 6, false),
    (0, 0, 6, 2, 6, false),
    (7, 1, 0, 0, 8, false),
    (7, 1, 6, 1, 8, false),
    (6, 2, 0, 0, 8, false),
    (0, 0, 6, 2, 8, false),
];
/// Bit de chaque plan dans les registres (0 sprites, 1 RBG0, 2 à 5 NBG0 à 3, 6 fond), et dans LNCLEN.
const PLANE_BITS: [u32; 7] = [6, 4, 0, 1, 2, 3, 5];
const LINE_BITS: [u32; 6] = [5, 4, 0, 1, 2, 3];

struct Render<'a> {
    v: &'a View<'a>,
    l: &'a Line,
    r: &'a [u16; 144],
    w: usize,
    /// Fenêtres par point : bits 0, 1 (W0, W1) et 2 (sprites).
    win: [u8; MAX_W],
}

/// Format des caractères d'un plan.
#[derive(Clone, Copy, Default)]
struct Plane {
    colors: u32,
    bitmap: bool,
    big: bool,
    /// Nom de motif sur un mot, et registre PNC.
    pnc: u32,
    cram: u32,
    bmp: u32,
    bmsz: u32,
    map_off: u32,
    plsz: u32,
    opaque: bool,
    /// Priorité, mélange, codes spéciaux.
    prio: u32,
    sfpr: u32,
    sfcc: u32,
    cc: bool,
    code: u32,
    /// Adresses des plans (numéros de page).
    maps: [u32; 16],
    nplanes: usize,
}

/// Rang de 8 points d'une cellule, déjà converti.
#[derive(Clone, Copy)]
struct Cell {
    px: [u32; 8],
}

impl<'a> Render<'a> {
    fn new(v: &'a View<'a>, l: &'a Line) -> Render<'a> {
        let w = match l.r[0] & 3 {
            0 => 320,
            1 => 352,
            2 => 640,
            _ => 704,
        };
        Render { v, l, r: &l.r, w, win: [0; MAX_W] }
    }
    fn reg(&self, o: usize) -> u32 {
        self.r[o >> 1] as u32
    }
    fn v8(&self, a: u32) -> u32 {
        self.v.vram[(a & 0x7FFFF) as usize] as u32
    }
    fn v16(&self, a: u32) -> u32 {
        let a = (a & 0x7FFFE) as usize;
        (self.v.vram[a] as u32) << 8 | self.v.vram[a + 1] as u32
    }
    fn v32(&self, a: u32) -> u32 {
        self.v16(a) << 16 | self.v16(a + 2)
    }
    fn hires(&self) -> bool {
        self.r[0] & 2 != 0
    }
    /// Rang de l'image (entrelacement double densité : les deux trames).
    fn vy(&self) -> i32 {
        if self.l.double {
            (self.l.y * 2 + self.l.field) as i32
        } else {
            self.l.y as i32
        }
    }

    fn run(&mut self, out: &mut [u32]) {
        let w = self.w;
        if self.r[0] & 0x8000 == 0 {
            // Affichage éteint : couleur du fond si BDCLMD.
            let c = if self.r[0] & 0x100 != 0 { self.back() } else { 0 };
            out[..w].fill(0xFF00_0000 | c);
            return;
        }
        let mut spr: Row = [0; MAX_W];
        let mut ratio = [0u8; MAX_W];
        self.windows();
        self.sprites(&mut spr, &mut ratio);
        let mut rows: [Row; 5] = [[0; MAX_W]; 5];
        let mut active = [false; 5];
        let lc_rot = self.planes(&mut rows, &mut active);
        for (k, row) in rows.iter_mut().enumerate() {
            if active[k] {
                self.mask(self.window_of(k), &mut row[..w]);
            }
        }
        self.mask(self.reg(0xD4) >> 8, &mut spr[..w]);
        self.compose(out, &spr, &ratio, &rows, &active, lc_rot.as_ref());
    }

    /// Plans allumés de la ligne (RBG0, NBG0 ou RBG1, NBG1 à 3), mosaïque comprise, avant les fenêtres.
    fn planes(&self, rows: &mut [Row; 5], active: &mut [bool; 5]) -> Option<Row> {
        let w = self.w;
        let on = self.reg(0x20);
        let mut lc_rot: Option<Row> = None;
        if on & 0x30 == 0x30 && on & 0x20 != 0 {
            // RBG1 à la place de NBG0.
            let p = self.plane_rbg1();
            if p.prio != 0 || p.sfpr != 0 {
                self.rotated(&p, &p, 1, &mut rows[1], &mut None);
                active[1] = true;
            }
        }
        if on & 0x10 != 0 {
            let (a, b) = (self.plane_rbg0(0), self.plane_rbg0(1));
            if a.prio != 0 || a.sfpr != 0 {
                let mut lc = None;
                self.rotated(&a, &b, self.reg(0xB0) & 3 | 4, &mut rows[0], &mut lc);
                lc_rot = lc;
                active[0] = true;
            }
        }
        for i in 0..4 {
            if on >> i & 1 == 0 || i == 0 && on & 0x20 != 0 {
                continue;
            }
            // NBG1 à 3 cèdent leur place quand NBG0 ou NBG1 ont trop de couleurs.
            let c0 = self.reg(0x28) >> 4 & 7;
            if i == 1 && on & 1 != 0 && c0 == 4 || i == 2 && on & 1 != 0 && c0 >= 2 && false || i == 3 && false {
                continue;
            }
            let p = self.plane_nbg(i);
            if p.prio == 0 && p.sfpr == 0 {
                continue;
            }
            self.scrolled(i, &p, &mut rows[i + 1]);
            active[i + 1] = true;
        }
        for (k, row) in rows.iter_mut().enumerate() {
            let n = if k == 0 { 4 } else { k - 1 };
            if active[k] && self.reg(0x22) >> n & 1 != 0 {
                let s = (self.reg(0x22) >> 8 & 15) as usize + 1;
                if s > 1 {
                    for x in 0..w {
                        row[x] = row[x - x % s];
                    }
                }
            }
        }
        lc_rot
    }
    /// Commande de fenêtre d'un plan.
    fn window_of(&self, k: usize) -> u32 {
        match k {
            0 => self.reg(0xD4),
            1 => self.reg(0xD0),
            2 => self.reg(0xD0) >> 8,
            3 => self.reg(0xD2),
            _ => self.reg(0xD2) >> 8,
        }
    }

    /// Pour gpu/mix.wgsl : réglages de la ligne, et par point les trois premiers plans (numéro dans les bits 28 à
    /// 30) puis fenêtres et couleur de ligne ; suivis, si un plan en dépend, des mêmes sous la fenêtre des sprites.
    fn mixed(&mut self, stride: usize, px: &mut [u32], o: &mut [u32]) {
        let on = self.r[0] & 0x8000 != 0;
        let b = |v: bool, n: u32| (v as u32) << n;
        let y = if self.l.double && !self.l.die { self.l.y * 2 + self.l.field } else { self.l.y };
        o[1] = self.l.out as u32 | (y as u32 & 255) << 16;
        o[2] = self.w as u32 | (self.reg(0xE6) >> 4 & 7) << 24;
        o[3] = if on || self.r[0] & 0x100 != 0 { self.back() } else { 0 };
        if !on {
            o[0] = 0;
            return;
        }
        let ctl = self.reg(0xE0);
        let (kind, cond) = (ctl & 15, ctl >> 12 & 3);
        let ccctl = self.reg(0xEC);
        let extended = ccctl & 0x400 != 0 && !self.hires();
        o[0] = 1 | b(self.hires(), 1) | b(ctl & 0x20 != 0, 2) | b(ctl & 0x10 != 0, 3) | b(self.reg(0xE2) & 0x100 != 0, 4) | b(ccctl & 0x40 != 0, 5) | cond << 6 | (ctl >> 8 & 7) << 8;
        o[0] |= b(ccctl & 0x100 != 0, 11) | b(ccctl & 0x200 != 0, 12) | b(extended, 13) | b(extended && ccctl & 0x20 != 0, 14) | (self.l.fb as u32) << 15 | (self.l.tvm as u32 & 7) << 16 | b((2..8).contains(&kind), 19);
        let (prs, prn, ccs, ccw, dcn, _) = SPRITES[kind as usize];
        o[4] = prs | prn << 4 | ccs << 8 | ccw << 12 | dcn << 16;
        o[5] = (0..8).fold(0, |v, i| v | (self.reg(0xF0 + (i & 6)) >> (8 * (i & 1)) & 7) << (3 * i));
        for i in 0..8 {
            o[6 + i / 4] |= (self.reg(0x100 + (i & 6)) >> (8 * (i & 1)) & 31) << (8 * (i & 3));
        }
        let (ra, rb) = (self.reg(0x108), self.reg(0x10A));
        let fixed = [0, self.reg(0x10C) & 31, ra & 31, ra >> 8 & 31, rb & 31, rb >> 8 & 31, self.reg(0x10E) >> 8 & 31, self.reg(0x10E) & 31];
        for (i, f) in fixed.iter().enumerate() {
            o[8 + i / 4] |= f << (8 * (i & 3));
        }
        let line_index = {
            let a = (self.reg(0xA8) & 7) << 16 | self.reg(0xAA);
            let a = a + if self.reg(0xA8) & 0x8000 != 0 { self.vy() as u32 } else { 0 };
            self.v16(a << 1) & 0x7FF
        };
        o[10] = self.v.colors[line_index as usize] & 0xFF_FFFF;
        let (lnc, sd, en, sel) = (self.reg(0xE8), self.reg(0xE2), self.reg(0x110), self.reg(0x112));
        for (k, &n) in PLANE_BITS.iter().enumerate() {
            let k = k as u32;
            if k < 6 {
                o[11] |= (lnc >> LINE_BITS[k as usize] & 1) << k;
            }
            o[11] |= (ccctl >> n & 1) << (8 + k) | (sd >> n.min(5) & 1) << (16 + k) | (en >> n & 1) << (24 + k);
            o[12] |= (sel >> n & 1) << k;
        }
        o[12] |= (line_index & 0x780) << 16;
        let two = self.l.two_sets();
        o[13] = self.reg(0xD6) >> 8 | (self.reg(0xD4) >> 8) << 8 | b(two, 16);
        for k in 0..2 {
            o[14 + k] = (0..3).fold(0, |v, i| v | (self.reg(0x114 + 6 * k + 2 * i) & 0x1FF) << (9 * i));
        }
        let t = &self.l.rot[0];
        for (i, v) in [t.x, t.dx, t.xp, t.y, t.dy, t.yp].into_iter().enumerate() {
            (o[16 + 2 * i], o[17 + 2 * i]) = (v as u32, (v >> 32) as u32);
        }
        // Plans.
        self.windows();
        let mut rows: [Row; 5] = [[0; MAX_W]; 5];
        let mut active = [false; 5];
        let lc = self.planes(&mut rows, &mut active);
        let w = self.w.min(stride);
        let back = o[3] | 6 << 28;
        for set in 0..1 + two as usize {
            if set == 1 {
                self.win[..w].iter_mut().for_each(|v| *v |= 4);
            }
            let dst = &mut px[set * stride * 4..][..w * 4];
            for d in dst.chunks_exact_mut(4) {
                d.copy_from_slice(&[back, back, back, 0]);
            }
            for k in (0..5).filter(|&k| active[k]) {
                let ctl = self.window_of(k);
                let cut = ctl & 0x2A != 0;
                for (x, d) in dst.chunks_exact_mut(4).enumerate() {
                    let v = rows[k][x];
                    if v == 0 || cut && self.effect(ctl, x) {
                        continue;
                    }
                    let (p, e) = (v >> 24 & 7, v | (k as u32 + 1) << 28);
                    if p > d[0] >> 24 & 7 {
                        (d[2], d[1], d[0]) = (d[1], d[0], e);
                    } else if p > d[1] >> 24 & 7 {
                        (d[2], d[1]) = (d[1], e);
                    } else if p > d[2] >> 24 & 7 {
                        d[2] = e;
                    }
                }
            }
            for (x, d) in dst.chunks_exact_mut(4).enumerate() {
                d[3] = self.win[x] as u32 & 3 | lc.as_ref().map_or(0, |l| l[x] & 0xFF) << 8;
            }
        }
    }

    fn back(&self) -> u32 {
        let a = (self.reg(0xAC) & 7) << 16 | self.reg(0xAE);
        let a = a + if self.reg(0xAC) & 0x8000 != 0 { self.vy() as u32 } else { 0 };
        rgb15(self.v16(a << 1))
    }

    // --- Fenêtres ---

    fn windows(&mut self) {
        let sh = if self.hires() { 0 } else { 1 };
        let y = self.vy();
        for k in 0..2 {
            let o = 0xC0 + 8 * k;
            let ys = (self.reg(o + 2) & 0x3FF) as i32;
            let ye = (self.reg(o + 6) & 0x3FF) as i32;
            if y < ys || y > ye {
                continue;
            }
            let (mut xs, mut xe) = (self.reg(o), self.reg(o + 4));
            let t = 0xD8 + 4 * k;
            if self.reg(t) & 0x8000 != 0 {
                let a = ((self.reg(t) & 7) << 16 | self.reg(t + 2) & 0xFFFE) << 1;
                let v = self.v32(a + 4 * y as u32);
                (xs, xe) = (v >> 16, v & 0xFFFF);
                if xs == 0xFFFF || xe == 0xFFFF || xe & 0x8000 != 0 {
                    continue;
                }
            }
            let (xs, xe) = ((xs & 0x3FF) >> sh, (xe & 0x3FF) >> sh);
            for x in xs..=xe.min(self.w as u32 - 1) {
                self.win[x as usize] |= 1 << k;
            }
        }
    }
    /// Effet d'une commande de fenêtre (8 bits) au point `x`.
    #[inline]
    fn effect(&self, ctl: u32, x: usize) -> bool {
        let w = self.win[x] as u32;
        let and = ctl & 0x80 != 0;
        let mut r = and;
        for (en, area, bit) in [(2, 1, 1), (8, 4, 2), (0x20, 0x10, 4)] {
            if ctl & en != 0 {
                let e = (w & bit != 0) == (ctl & area == 0);
                if and {
                    r &= e;
                } else {
                    r |= e;
                }
            }
        }
        r
    }
    fn mask(&self, ctl: u32, row: &mut [u32]) {
        if ctl & 0x2A == 0 {
            return;
        }
        for (x, p) in row.iter_mut().enumerate() {
            if self.effect(ctl, x) {
                *p = TRANSPARENT;
            }
        }
    }

    // --- Plans ---

    fn special(&self, p: &mut Plane, n: usize) {
        p.sfpr = self.reg(0xEA) >> (2 * n) & 3;
        p.sfcc = self.reg(0xEE) >> (2 * n) & 3;
        p.cc = self.reg(0xEC) >> n & 1 != 0;
        let b = self.reg(0x24) >> n & 1;
        p.code = self.reg(0x26) >> (8 * b) & 0xFF;
        p.opaque = self.reg(0x20) >> (8 + n) & 1 != 0;
        p.cram = if n == 4 { self.reg(0xE6) & 7 } else { self.reg(0xE4) >> (4 * n) & 7 } << 8;
        p.prio = match n {
            0 => self.reg(0xF8) & 7,
            1 => self.reg(0xF8) >> 8 & 7,
            2 => self.reg(0xFA) & 7,
            3 => self.reg(0xFA) >> 8 & 7,
            _ => self.reg(0xFC) & 7,
        };
    }
    fn plane_nbg(&self, n: usize) -> Plane {
        let mut p = Plane::default();
        let a = self.reg(0x28);
        let b = self.reg(0x2A);
        match n {
            0 => (p.big, p.bitmap, p.bmsz, p.colors) = (a & 1 != 0, a & 2 != 0, a >> 2 & 3, a >> 4 & 7),
            1 => (p.big, p.bitmap, p.bmsz, p.colors) = (a >> 8 & 1 != 0, a >> 9 & 1 != 0, a >> 10 & 3, a >> 12 & 3),
            2 => (p.big, p.colors) = (b & 1 != 0, b >> 1 & 1),
            _ => (p.big, p.colors) = (b >> 4 & 1 != 0, b >> 5 & 1),
        }
        p.pnc = self.reg(0x30 + 2 * n);
        p.bmp = self.reg(0x2C) >> (8 * (n & 1)) & 0x3F;
        p.map_off = self.reg(0x3C) >> (4 * n) & 7;
        p.plsz = self.reg(0x3A) >> (2 * n) & 3;
        for i in 0..4 {
            p.maps[i] = p.map_off << 6 | self.reg(0x40 + 4 * n + (i & 2)) >> (8 * (i & 1)) & 0x3F;
        }
        p.nplanes = 2;
        self.special(&mut p, n);
        p
    }
    fn plane_rbg0(&self, k: usize) -> Plane {
        let b = self.reg(0x2A);
        let mut p = Plane { big: b >> 8 & 1 != 0, bitmap: b >> 9 & 1 != 0, bmsz: b >> 10 & 1, colors: b >> 12 & 7, ..Default::default() };
        p.pnc = self.reg(0x38);
        p.bmp = self.reg(0x2E) & 0x3F;
        self.rot_maps(&mut p, k);
        self.special(&mut p, 4);
        p
    }
    fn plane_rbg1(&self) -> Plane {
        let mut p = self.plane_nbg(0);
        p.bitmap = false;
        self.rot_maps(&mut p, 1);
        p
    }
    fn rot_maps(&self, p: &mut Plane, k: usize) {
        p.map_off = self.reg(0x3E) >> (4 * k) & 7;
        p.plsz = self.reg(0x3A) >> (8 + 4 * k) & 3;
        for i in 0..16 {
            p.maps[i] = p.map_off << 6 | self.reg(0x50 + 0x10 * k + (i & 14)) >> (8 * (i & 1)) & 0x3F;
        }
        p.nplanes = 4;
    }

    /// Point fini : couleur, priorité et mélange. `index` : couleur de la palette, `code` : point du motif.
    #[inline]
    fn finish(&self, p: &Plane, color: u32, code: u32, spr: bool, scc: bool) -> u32 {
        let hit = || p.code >> (code >> 1 & 7) & 1 != 0;
        let prio = match p.sfpr {
            0 => p.prio,
            1 => p.prio & 6 | spr as u32,
            _ => p.prio & 6 | (spr && hit()) as u32,
        };
        if prio == 0 {
            return TRANSPARENT;
        }
        let cc = p.cc
            && match p.sfcc {
                0 => true,
                1 => scc,
                2 => scc && hit(),
                _ => color & MSB != 0,
            };
        color & 0xFF_FFFF | prio << 24 | if cc { CC } else { 0 }
    }

    /// Rang de 8 points (adresse du rang, palette).
    fn decode(&self, p: &Plane, a: u32, pal: u32, spr: bool, scc: bool, flip: bool, out: &mut Cell) {
        for i in 0..8u32 {
            let k = if flip { 7 - i } else { i };
            let v = match p.colors {
                0 => {
                    let b = self.v8(a + k / 2);
                    let t = if k & 1 == 0 { b >> 4 } else { b & 15 };
                    if t == 0 && !p.opaque {
                        TRANSPARENT
                    } else {
                        let c = self.v.colors[((pal << 4 | t) + p.cram & 0x7FF) as usize];
                        self.finish(p, c, t, spr, scc)
                    }
                }
                1 => {
                    let t = self.v8(a + k);
                    if t == 0 && !p.opaque {
                        TRANSPARENT
                    } else {
                        let c = self.v.colors[(((pal & 0x70) << 4 | t) + p.cram & 0x7FF) as usize];
                        self.finish(p, c, t, spr, scc)
                    }
                }
                2 => {
                    let t = self.v16(a + 2 * k) & 0x7FF;
                    if t == 0 && !p.opaque {
                        TRANSPARENT
                    } else {
                        let c = self.v.colors[(t + p.cram & 0x7FF) as usize];
                        self.finish(p, c, t, spr, scc)
                    }
                }
                3 => {
                    let t = self.v16(a + 2 * k);
                    if t & 0x8000 == 0 && !p.opaque {
                        TRANSPARENT
                    } else {
                        self.finish(p, rgb15(t) | MSB, 0, spr, scc)
                    }
                }
                _ => {
                    let t = self.v32(a + 4 * k);
                    if t & MSB == 0 && !p.opaque {
                        TRANSPARENT
                    } else {
                        self.finish(p, t & 0xFF_FFFF | MSB, 0, spr, scc)
                    }
                }
            };
            out.px[i as usize] = v;
        }
    }
    /// Rang de la cellule (cx, cy) d'un plan, `fy` : rang dans la cellule.
    fn cell(&self, p: &Plane, cx: u32, cy: u32, fy: u32, out: &mut Cell) {
        let depth = [0x20u32, 0x40, 0x80, 0x80, 0x100, 0x100, 0x100, 0x100][p.colors as usize];
        let row = depth / 8;
        if p.bitmap {
            let (w, h) = if p.bmsz & 2 != 0 { (1024u32, 256 << (p.bmsz & 1)) } else { (512, 256 << (p.bmsz & 1)) };
            let x = (cx * 8) & (w - 1);
            let y = (cy * 8 + fy) & (h - 1);
            let a = p.map_off * 0x2_0000 + y * (w / 8) * row + x / 8 * row;
            self.decode(p, a, (p.bmp & 7) << 4, p.bmp & 0x20 != 0, p.bmp & 0x10 != 0, false, out);
            return;
        }
        // Page de 64 × 64 cellules, plans de 1, 2 ou 4 pages.
        let (pw, ph) = (1 + (p.plsz & 1), 1 + (p.plsz >> 1));
        let (px, py) = (cx / 64, cy / 64);
        let n = p.nplanes as u32;
        let (plx, ply) = (px / pw % n, py / ph % n);
        let map = p.maps[(ply * n + plx) as usize] & !(pw * ph - 1);
        let page = map + px % pw + py % ph * pw;
        let (two, big) = (p.pnc & 0x8000 == 0, p.big);
        let (x, y) = (cx & 63, cy & 63);
        let (ix, iy, side) = if big { (x / 2, y / 2, 32) } else { (x, y, 64) };
        let esize = if two { 4 } else { 2 };
        let a = page * side * side * esize + (iy * side + ix) * esize;
        let (mut ch, pal, hf, vf, spr, scc);
        if two {
            let w = self.v32(a);
            (vf, hf, spr, scc) = (w >> 31 != 0, w >> 30 & 1 != 0, w >> 29 & 1 != 0, w >> 28 & 1 != 0);
            pal = w >> 16 & 0x7F;
            ch = w & 0x7FFF;
        } else {
            let w = self.v16(a);
            let scn = p.pnc & 0x1F;
            spr = p.pnc & 0x200 != 0;
            scc = p.pnc & 0x100 != 0;
            pal = if p.colors == 0 { w >> 12 | (p.pnc >> 5 & 7) << 4 } else { (w >> 12 & 7) << 4 };
            if p.pnc & 0x4000 == 0 {
                (hf, vf) = (w & 0x400 != 0, w & 0x800 != 0);
                ch = if big { (scn & 0x1C) << 10 | (w & 0x3FF) << 2 | scn & 3 } else { scn << 10 | w & 0x3FF };
            } else {
                (hf, vf) = (false, false);
                ch = if big { (scn & 0x10) << 10 | (w & 0xFFF) << 2 | scn & 3 } else { (scn & 0x1C) << 10 | w & 0xFFF };
            }
        }
        let fy = if vf { 7 - fy } else { fy };
        if big {
            let sx = (x & 1) ^ hf as u32;
            let sy = (y & 1) ^ vf as u32;
            ch += (sy * 2 + sx) * (depth / 0x20);
        }
        self.decode(p, ch * 0x20 + fy * row, pal, spr, scc, hf, out);
    }

    /// Plan défilant (NBG0 à 3).
    fn scrolled(&self, n: usize, p: &Plane, out: &mut Row) {
        let vy = self.vy();
        let mut y = vy;
        if self.reg(0x22) >> n & 1 != 0 {
            let s = (self.reg(0x22) >> 12) as i32 + 1;
            y -= y % s;
        }
        let (mut sx, sy, mut zx, zy);
        if n < 2 {
            let o = 0x70 + 0x10 * n;
            let f = |i: usize, m: u32| (self.reg(o + i) & m) << 8 | self.reg(o + i + 2) >> 8;
            sx = f(0, 0x7FF) as i64;
            sy = f(4, 0x7FF) as i64;
            zx = f(8, 7) as i64;
            zy = f(12, 7) as i64;
        } else {
            sx = ((self.reg(0x90 + 4 * (n - 2)) & 0x7FF) << 8) as i64;
            sy = ((self.reg(0x92 + 4 * (n - 2)) & 0x7FF) << 8) as i64;
            (zx, zy) = (256, 256);
        }
        let mut cell_scroll = None;
        let mut own_y = None;
        if n < 2 {
            let c = self.reg(0x9A) >> (8 * n);
            if c & 0xE != 0 {
                // Défilement par ligne : X, Y et réduction, selon les bits présents.
                let a = ((self.reg(0xA0 + 4 * n) & 7) << 16 | self.reg(0xA2 + 4 * n) & 0xFFFE) << 1;
                let words = (c >> 1 & 1) + (c >> 2 & 1) + (c >> 3 & 1);
                let every = c >> 4 & 3;
                let line = y as u32 >> every;
                let mut at = a + line * words * 4;
                if c & 2 != 0 {
                    sx += (self.v32(at) >> 8 & 0x7_FFFF) as i64;
                    at += 4;
                }
                if c & 4 != 0 {
                    let v = (self.v32(at) >> 8 & 0x7_FFFF) as i64;
                    // La position de la table remplace l'avance verticale à partir de cette ligne.
                    let inside = (y as u32 & ((1 << every) - 1)) as i64;
                    own_y = Some(sy + v + inside * zy);
                    at += 4;
                }
                if c & 8 != 0 {
                    zx = (self.v32(at) >> 8 & 0x7FF) as i64;
                }
            }
            if c & 1 != 0 {
                let a = ((self.reg(0x9C) & 7) << 16 | self.reg(0x9E) & 0xFFFE) << 1;
                // Entrées de NBG0 et NBG1 alternées si les deux s'en servent.
                let both = self.reg(0x9A) & 0x101 == 0x101;
                cell_scroll = Some((a + if both && n == 1 { 4 } else { 0 }, if both { 8 } else { 4 }));
            }
        }
        let gy = own_y.unwrap_or(sy + y as i64 * zy);
        let mut cell = Cell { px: [0; 8] };
        let mut last = (u32::MAX, u32::MAX);
        let mut x = sx;
        let _ = &mut sx;
        let w = self.w;
        if cell_scroll.is_none() {
            let iy = (gy >> 8) as u32 & 0xFFFF;
            let mut at = u32::MAX;
            for o in out[..w].iter_mut() {
                let ix = (x >> 8) as u32 & 0xFFFF;
                if ix >> 3 != at {
                    at = ix >> 3;
                    self.cell(p, at, iy >> 3, iy & 7, &mut cell);
                }
                *o = cell.px[(ix & 7) as usize];
                x += zx;
            }
            return;
        }
        let (ca, cs) = cell_scroll.unwrap();
        // La table est lue par colonnes de cellules de l'écran.
        for (i, o) in out[..w].iter_mut().enumerate() {
            let ix = (x >> 8) as u32 & 0xFFFF;
            let col = ((x >> 8) - (sx >> 8 & !7)) as u32 >> 3;
            let _ = i;
            let v = (self.v32(ca + col * cs) >> 8 & 0x7_FFFF) as i64;
            let iy = ((gy + v) >> 8) as u32 & 0xFFFF;
            if (ix >> 3, iy) != last {
                last = (ix >> 3, iy);
                self.cell(p, ix >> 3, iy >> 3, iy & 7, &mut cell);
            }
            *o = cell.px[(ix & 7) as usize];
            x += zx;
        }
    }

    /// Coefficient de rotation : (valeur, transparent, couleur de ligne).
    fn coef(&self, k: usize, ka: i64) -> (i64, bool, u32) {
        let ctl = self.reg(0xB4) >> (8 * k);
        let off = (self.reg(0xB6) >> (8 * k) & 7) << 16;
        let n = off.wrapping_add((ka >> 16) as u32 & 0xFFFF);
        let cram = self.reg(0x0E) & 0x8000 != 0;
        let get = |a: u32| if cram { (self.v.cram[(a & 0x7FF | 0x800) as usize] as u32) << 8 | self.v.cram[(a & 0x7FF | 0x801) as usize] as u32 } else { self.v16(a) };
        if ctl & 2 != 0 {
            let v = get(n * 2);
            ((((v << 17) as i32 >> 17) as i64) << 6, v & 0x8000 != 0, 0)
        } else {
            let v = get(n * 4) << 16 | get(n * 4 + 2);
            (((v << 8) as i32 >> 8) as i64, v >> 31 != 0, v >> 24 & 0x7F)
        }
    }

    /// Plan en rotation. `mode` : 0 A, 1 B, 2 selon le coefficient de A, 3 selon la fenêtre ; bit 2 : RBG0.
    fn rotated(&self, pa: &Plane, pb: &Plane, mode: u32, out: &mut Row, lc: &mut Option<Row>) {
        let hires = self.hires();
        let w = if hires { self.w / 2 } else { self.w };
        let rot = &self.l.rot;
        let mut cell = [Cell { px: [0; 8] }; 2];
        let mut last = [(u32::MAX, u32::MAX); 2];
        let planes = [pa, pb];
        let kt = self.reg(0xB4);
        let mode = mode & 3;
        let mut lcrow: Row = [0; MAX_W];
        let mut any_lc = false;
        let rpw = self.reg(0xD6) & 0x8F;
        let point = |this: &Self, k: usize, h: i64, cell: &mut [Cell; 2], last: &mut [(u32, u32); 2]| -> (u32, bool, u32) {
            let r = &rot[k];
            let (mut kx, mut ky, mut xp) = (r.kx, r.ky, r.xp);
            let (mut hidden, mut line) = (false, 0);
            let ctl = kt >> (8 * k);
            if ctl & 1 != 0 {
                let (c, t, lcol) = this.coef(k, r.ka + r.dka * h);
                hidden = t;
                if ctl & 0x10 != 0 {
                    line = lcol | 0x80;
                }
                match ctl >> 2 & 3 {
                    0 => (kx, ky) = (c, c),
                    1 => kx = c,
                    2 => ky = c,
                    _ => xp = c << 8,
                }
            }
            if hidden {
                return (TRANSPARENT, true, line);
            }
            let x = (kx * (r.x + r.dx * h) >> 16) + xp;
            let y = (ky * (r.y + r.dy * h) >> 16) + r.yp;
            let (ix, iy) = ((x >> 16) as i32, (y >> 16) as i32);
            let p = planes[k];
            let over = this.reg(0x3A) >> (10 + 4 * k) & 3;
            let (fw, fh) = if p.bitmap { (512, 256 << (p.bmsz & 1)) } else { (2048 * (1 + (p.plsz as i32 & 1)), 2048 * (1 + (p.plsz as i32 >> 1))) };
            let outside = ix < 0 || iy < 0 || ix >= fw || iy >= fh;
            match over {
                2 if outside => return (TRANSPARENT, false, line),
                3 if ix < 0 || iy < 0 || ix >= 512 || iy >= 512 => return (TRANSPARENT, false, line),
                1 if outside && !p.bitmap => {
                    // Motif répété hors de la carte.
                    let q = Plane { maps: p.maps, ..*p };
                    let v = this.over_pattern(&q, k, ix as u32, iy as u32);
                    return (v, false, line);
                }
                _ => {}
            }
            let (ux, uy) = (ix as u32 & (fw as u32 - 1), iy as u32 & (fh as u32 - 1));
            let key = (ux >> 3, uy);
            if key != last[k] {
                last[k] = key;
                this.cell(p, ux >> 3, uy >> 3, uy & 7, &mut cell[k]);
            }
            (cell[k].px[(ux & 7) as usize], false, line)
        };
        for x in 0..w {
            let h = x as i64;
            let k = match mode {
                0 | 1 => mode as usize,
                2 => 0,
                _ => self.effect(rpw, if hires { x * 2 } else { x }) as usize,
            };
            let (mut v, hidden, mut line) = point(self, k, h, &mut cell, &mut last);
            if mode == 2 && hidden {
                (v, _, line) = point(self, 1, h, &mut cell, &mut last);
            }
            if line != 0 {
                any_lc = true;
            }
            if hires {
                (out[2 * x], out[2 * x + 1]) = (v, v);
                (lcrow[2 * x], lcrow[2 * x + 1]) = (line, line);
            } else {
                out[x] = v;
                lcrow[x] = line;
            }
        }
        if any_lc {
            *lc = Some(lcrow);
        }
    }
    fn over_pattern(&self, p: &Plane, k: usize, x: u32, y: u32) -> u32 {
        let w = self.reg(0xB8 + 2 * k);
        let depth = [0x20u32, 0x40, 0x80, 0x80, 0x100, 0x100, 0x100, 0x100][p.colors as usize];
        let scn = p.pnc & 0x1F;
        let pal = if p.colors == 0 { w >> 12 | (p.pnc >> 5 & 7) << 4 } else { (w >> 12 & 7) << 4 };
        let mut ch = if p.big { (scn & 0x1C) << 10 | (w & 0x3FF) << 2 | scn & 3 } else { scn << 10 | w & 0x3FF };
        if p.big {
            ch += ((y >> 3 & 1) * 2 + (x >> 3 & 1)) * (depth / 0x20);
        }
        let mut c = Cell { px: [0; 8] };
        self.decode(p, ch * 0x20 + (y & 7) * depth / 8, pal, false, false, false, &mut c);
        c.px[(x & 7) as usize]
    }

    // --- Sprites ---

    fn sprites(&mut self, out: &mut Row, ratio: &mut [u8; MAX_W]) {
        let ctl = self.reg(0xE0);
        let kind = ctl & 15;
        let rgb = ctl & 0x20 != 0;
        let window = ctl & 0x10 != 0;
        let fb = &self.v.fb[self.l.fb];
        let tvm = self.l.tvm & 7;
        let y = if self.l.double && !self.l.die { self.l.y * 2 + self.l.field } else { self.l.y };
        let prios: [u32; 8] = std::array::from_fn(|i| self.reg(0xF0 + (i & 6)) >> (8 * (i & 1)) & 7);
        let ratios: [u8; 8] = std::array::from_fn(|i| (self.reg(0x100 + (i & 6)) >> (8 * (i & 1)) & 31) as u8);
        let ccen = self.reg(0xEC) & 0x40 != 0;
        let cond = ctl >> 12 & 3;
        let ccn = ctl >> 8 & 7;
        let cram = (self.reg(0xE6) >> 4 & 7) << 8;
        let tpsd = self.reg(0xE2) & 0x100 != 0;
        // (position et largeur de PR, de CC, largeur de DC, bit d'ombre).
        let (prs, prn, ccs, ccw, dcn, sd) = SPRITES[kind as usize];
        let dcm = (1u32 << dcn) - 1;
        let hires = self.hires();
        for x in 0..self.w {
            let (mut v, byte);
            match tvm {
                1 => {
                    // Image de 1024 points de 8 bits.
                    let k = if hires { x } else { x * 2 };
                    let p = (y & 255) * 1024 + (k & 1023);
                    v = fb[p >> 1] as u32;
                    v = if p & 1 == 0 { v >> 8 } else { v & 0xFF };
                    byte = true;
                }
                2 | 3 => {
                    let r = &self.l.rot[0];
                    let k = if hires { x / 2 } else { x } as i64;
                    let (fx, fy) = ((r.x + r.dx * k + r.xp >> 16) as i32, (r.y + r.dy * k + r.yp >> 16) as i32);
                    if tvm == 2 {
                        v = if (0..512).contains(&fx) && (0..256).contains(&fy) { fb[fy as usize * 512 + fx as usize] as u32 } else { 0 };
                        byte = false;
                    } else {
                        v = 0;
                        if (0..512).contains(&fx) && (0..512).contains(&fy) {
                            let p = fy as usize * 512 + fx as usize;
                            v = fb[p >> 1] as u32;
                            v = if p & 1 == 0 { v >> 8 } else { v & 0xFF };
                        }
                        byte = true;
                    }
                }
                _ => {
                    let k = if hires { x / 2 } else { x };
                    v = fb[(y & 255) * 512 + k] as u32;
                    byte = false;
                }
            }
            if rgb && !byte && v & 0x8000 != 0 {
                // Couleur directe.
                if kind >= 2 && window && false {
                    self.win[x] |= 4;
                }
                let pr = prios[0];
                if pr == 0 {
                    continue;
                }
                let cc = ccen
                    && match cond {
                        0 => pr <= ccn,
                        1 => pr == ccn,
                        2 => pr >= ccn,
                        _ => true,
                    };
                out[x] = rgb15(v) | pr << 24 | if cc { CC } else { 0 };
                ratio[x] = ratios[0];
                continue;
            }
            if v == 0 {
                continue;
            }
            let shadow_bit = sd && v & 0x8000 != 0;
            if shadow_bit && window {
                self.win[x] |= 4;
            }
            let dc = v & dcm;
            let pr = prios[(v >> prs & ((1 << prn) - 1)) as usize];
            let cci = (v >> ccs & ((1 << ccw) - 1)) as usize;
            if dc == 0 {
                // Ombre transparente (MSB seul).
                if shadow_bit && !window && tpsd && pr != 0 {
                    out[x] = SHADOW | pr << 24;
                }
                continue;
            }
            if pr == 0 {
                continue;
            }
            if dc == dcm - 1 {
                out[x] = SHADOW | pr << 24;
                continue;
            }
            let c = self.v.colors[(dc + cram & 0x7FF) as usize];
            let cc = ccen
                && match cond {
                    0 => pr <= ccn,
                    1 => pr == ccn,
                    2 => pr >= ccn,
                    _ => c & MSB != 0,
                };
            let mut p = c & 0xFF_FFFF | pr << 24 | if cc { CC } else { 0 };
            if shadow_bit && !window {
                // Ombre portée sur le sprite lui-même.
                p = p & 0xFF00_0000 | (p & 0xFE_FEFE) >> 1;
            }
            out[x] = p;
            ratio[x] = ratios[cci];
        }
    }

    // --- Composition ---

    fn compose(&self, out: &mut [u32], spr: &Row, ratio: &[u8; MAX_W], rows: &[Row; 5], active: &[bool; 5], lc_rot: Option<&Row>) {
        let back = self.back();
        let ccctl = self.reg(0xEC);
        let add = ccctl & 0x100 != 0;
        let by_second = ccctl & 0x200 != 0;
        let extended = ccctl & 0x400 != 0 && !self.hires();
        let sd = self.reg(0xE2);
        // Numéro de plan : 0 sprites, 1 RBG0, 2 à 5 NBG0 à 3, 6 fond ; bits correspondants des registres.
        let (bits, lnc_bits) = (PLANE_BITS, LINE_BITS);
        let rr = self.reg(0x10C) & 31;
        let (ra, rb) = (self.reg(0x108), self.reg(0x10A));
        let fixed = [0, rr, ra & 31, ra >> 8 & 31, rb & 31, rb >> 8 & 31, self.reg(0x10E) >> 8 & 31];
        let lc_ratio = self.reg(0x10E) & 31;
        let lnc = self.reg(0xE8);
        let line_index = {
            let a = (self.reg(0xA8) & 7) << 16 | self.reg(0xAA);
            let a = a + if self.reg(0xA8) & 0x8000 != 0 { self.vy() as u32 } else { 0 };
            self.v16(a << 1) & 0x7FF
        };
        let line_color = self.v.colors[line_index as usize] & 0xFF_FFFF;
        let en = self.reg(0x110);
        let sel = self.reg(0x112);
        let off: [[i32; 3]; 2] = std::array::from_fn(|k| std::array::from_fn(|i| (self.reg(0x114 + 6 * k + 2 * i) << 23) as i32 >> 23));
        let ccw = self.reg(0xD6) >> 8;
        let list: Vec<usize> = (0..5).filter(|&k| active[k]).collect();
        for x in 0..self.w {
            // Les trois premiers plans.
            let mut top = [(back, 6usize), (back, 6), (back, 6)];
            let mut pr = [0u32; 3];
            let mut shadow = 0;
            let s = spr[x];
            if s & SHADOW != 0 {
                shadow = s >> 24 & 7;
            } else if s != 0 {
                top[0] = (s, 0);
                pr[0] = s >> 24 & 7;
            }
            for &k in &list {
                let v = rows[k][x];
                if v == 0 {
                    continue;
                }
                let p = v >> 24 & 7;
                let e = (v, k + 1);
                if p > pr[0] {
                    (top[2], pr[2]) = (top[1], pr[1]);
                    (top[1], pr[1]) = (top[0], pr[0]);
                    (top[0], pr[0]) = (e, p);
                } else if p > pr[1] {
                    (top[2], pr[2]) = (top[1], pr[1]);
                    (top[1], pr[1]) = (e, p);
                } else if p > pr[2] {
                    (top[2], pr[2]) = (e, p);
                }
            }
            let (v, k) = top[0];
            let mut c = v & 0xFF_FFFF;
            let cc = v & CC != 0 || k == 6 && ccctl & 0x20 != 0 && false;
            if cc && k != 6 && (ccw & 0x2A == 0 || !self.effect(ccw, x)) {
                let (sv, sk) = top[1];
                let mut second = sv & 0xFF_FFFF;
                let mut r2 = if sk == 0 { ratio[x] as u32 } else { fixed[sk] };
                let inserted = lnc >> lnc_bits[k] & 1 != 0;
                if inserted {
                    let mut lcol = line_color;
                    if k == 1 {
                        if let Some(l) = lc_rot {
                            if l[x] & 0x80 != 0 {
                                lcol = self.v.colors[(line_index & 0x780 | l[x] & 0x7F) as usize] & 0xFF_FFFF;
                            }
                        }
                    }
                    second = if ccctl & 0x20 != 0 && extended { mix(lcol, second, 15) } else { lcol };
                    r2 = lc_ratio;
                } else if extended && sk != 6 && ccctl >> bits[sk] & 1 != 0 {
                    second = mix(second, top[2].0 & 0xFF_FFFF, 15);
                }
                let r1 = if k == 0 { ratio[x] as u32 } else { fixed[k] };
                c = if add { sum(c, second) } else { mix(c, second, if by_second { r2 } else { r1 }) };
            }
            if shadow != 0 && shadow >= pr[0] && k != 0 && sd >> bits[k].min(5) & 1 != 0 {
                c = (c & 0xFE_FEFE) >> 1;
            }
            if en >> bits[k] & 1 != 0 {
                let o = &off[(sel >> bits[k] & 1) as usize];
                let f = |s: u32, i: usize| (((c >> s & 0xFF) as i32 + o[i]).clamp(0, 255) as u32) << s;
                c = f(0, 0) | f(8, 1) | f(16, 2);
            }
            out[x] = 0xFF00_0000 | c;
        }
    }
}

/// Mélange : `r` de 0 (31 : 1) à 31 (0 : 32).
#[inline]
fn mix(a: u32, b: u32, r: u32) -> u32 {
    let (p, q) = (31 - r, r + 1);
    let rb = ((a & 0xFF_00FF) * p + (b & 0xFF_00FF) * q) >> 5 & 0xFF_00FF;
    let g = ((a & 0xFF00) * p + (b & 0xFF00) * q) >> 5 & 0xFF00;
    rb | g
}
#[inline]
fn sum(a: u32, b: u32) -> u32 {
    let f = |s: u32| ((a >> s & 0xFF) + (b >> s & 0xFF)).min(255) << s;
    f(0) | f(8) | f(16)
}
