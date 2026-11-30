//! LSPC : VRAM, sprites (réduction par la table 000-lo, chaînage, animation automatique), couche fixe,
//! palettes (deux banques, ombre). Une ligne dessinée à la fois.
use std::sync::Arc;

pub const W: usize = 320;
pub const H: usize = 224;
/// Première ligne visible (compteur de lignes du circuit).
pub const TOP: u32 = 16;
const MARGIN: usize = 16;

/// Colonnes gardées selon la réduction horizontale (bit n : colonne n).
const ZOOM_X: [u16; 16] = [
    0x0100, 0x0110, 0x1110, 0x1114, 0x5114, 0x5154, 0x5554, 0x5555, 0x5755, 0x575D, 0xD75D, 0xD7DD, 0xF7DD, 0xF7DF, 0xFFDF, 0xFFFF,
];

#[derive(Clone)]
pub struct Video {
    pub vram: Vec<u16>,
    addr: u16,
    modulo: u16,
    /// Deux banques de 4096 couleurs, telles qu'écrites.
    pub pal: Vec<u16>,
    pub pal_bank: usize,
    pub shadow: bool,
    /// Couleurs prêtes (banque, puis ombre).
    colors: Vec<u32>,
    pub auto_speed: u8,
    pub auto_off: bool,
    auto_frame: u8,
    pub auto_counter: u8,
    /// Sprites : 8 octets par ligne de 16 points (point n : quartet n).
    pub tiles: Arc<Vec<u64>>,
    tile_mask: u32,
    lo: Arc<Vec<u8>>,
    /// Couche fixe : quatre octets par ligne de 8 points ; celle de la cartouche et celle du système.
    fix_cart: Arc<Vec<u32>>,
    fix_board: Arc<Vec<u32>>,
    pub fix_from_cart: bool,
    pub frame: Vec<u32>,
    /// Ligne en cours, avec 16 points de marge de chaque côté.
    line: Box<[u16; MARGIN + W + MARGIN]>,
    /// Sprites de chaque ligne (96 au plus), refaits quand SCB3 a changé.
    lists: Arc<Vec<[u16; 96]>>,
    counts: Box<[u8; 512]>,
    scb3_dirty: bool,
}

/// ROM C entrelacées → 8 octets par ligne de 16 points.
pub fn decode_tiles(c: &[u8]) -> Vec<u64> {
    let mut spread = [0u64; 256];
    for (b, s) in spread.iter_mut().enumerate() {
        for x in 0..8 {
            *s |= ((b as u64 >> x) & 1) << (4 * x);
        }
    }
    let row = |s: &[u8]| spread[s[0] as usize] | spread[s[2] as usize] << 1 | spread[s[1] as usize] << 2 | spread[s[3] as usize] << 3;
    let mut out = Vec::with_capacity(c.len() / 8);
    for t in c.chunks_exact(128) {
        for y in 0..16 {
            out.push(row(&t[0x40 + 4 * y..]) | row(&t[4 * y..]) << 32);
        }
    }
    out
}

/// ROM S → 4 octets par ligne de 8 points (point n : quartet n).
pub fn decode_fix(s: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len() / 4);
    for t in s.chunks_exact(32) {
        for y in 0..8 {
            out.push(t[16 + y] as u32 | (t[24 + y] as u32) << 8 | (t[y] as u32) << 16 | (t[8 + y] as u32) << 24);
        }
    }
    out
}

impl Video {
    pub fn new(tiles: Arc<Vec<u64>>, lo: Arc<Vec<u8>>, fix_cart: Arc<Vec<u32>>, fix_board: Arc<Vec<u32>>) -> Video {
        let tile_mask = ((tiles.len() / 16).next_power_of_two() as u32).wrapping_sub(1);
        Video {
            vram: vec![0; 0x8800],
            addr: 0,
            modulo: 0,
            pal: vec![0; 0x2000],
            pal_bank: 0,
            shadow: false,
            colors: vec![0xFF00_0000; 0x4000],
            auto_speed: 0,
            auto_off: false,
            auto_frame: 0,
            auto_counter: 0,
            tiles,
            tile_mask,
            lo,
            fix_cart,
            fix_board,
            fix_from_cart: false,
            frame: vec![0xFF00_0000; W * H],
            line: Box::new([0; MARGIN + W + MARGIN]),
            lists: Arc::new(vec![[0; 96]; 512]),
            counts: Box::new([0; 512]),
            scb3_dirty: true,
        }
    }

    pub fn reset(&mut self) {
        self.pal_bank = 0;
        self.shadow = false;
        self.fix_from_cart = false;
        self.auto_off = false;
        self.auto_counter = 0;
    }

    // --- Registres ---

    pub fn set_addr(&mut self, a: u16) {
        self.addr = if a & 0x8000 != 0 { a & 0x87FF } else { a };
    }
    pub fn read(&self) -> u16 {
        self.vram[self.addr as usize]
    }
    pub fn write(&mut self, v: u16) {
        self.vram[self.addr as usize] = v;
        self.scb3_dirty |= self.addr & 0xFE00 == 0x8200;
        let next = (self.addr & 0x8000) | (self.addr.wrapping_add(self.modulo) & 0x7FFF);
        self.set_addr(next);
    }
    pub fn modulo(&self) -> u16 {
        self.modulo
    }
    pub fn set_modulo(&mut self, v: u16) {
        self.modulo = v;
    }

    pub fn write_pal(&mut self, i: usize, v: u16) {
        let k = self.pal_bank * 0x1000 + i;
        self.pal[k] = v;
        let (c, s) = color(v);
        self.colors[k] = c;
        self.colors[0x2000 + k] = s;
    }
    pub fn read_pal(&self, i: usize) -> u16 {
        self.pal[self.pal_bank * 0x1000 + i]
    }

    /// Début du retour de trame : animation automatique.
    pub fn vblank(&mut self) {
        if self.auto_frame == 0 {
            self.auto_frame = self.auto_speed;
            self.auto_counter = (self.auto_counter + 1) & 7;
        } else {
            self.auto_frame -= 1;
        }
    }

    // --- Dessin ---

    /// Ligne `line` du circuit (16 à 239 : visibles).
    pub fn draw_line(&mut self, line: u32) {
        self.line.fill(0x0FFF);
        self.draw_sprites(line);
        self.draw_fix(line);
        let base = self.pal_bank * 0x1000 + if self.shadow { 0x2000 } else { 0 };
        let colors = &self.colors[base..base + 0x1000];
        let y = (line - TOP) as usize;
        for (o, &p) in self.frame[y * W..(y + 1) * W].iter_mut().zip(&self.line[MARGIN..MARGIN + W]) {
            *o = colors[(p & 0xFFF) as usize];
        }
    }

    /// Sprites de chaque ligne ; un sprite collé suit la hauteur et la position du précédent.
    fn build_lists(&mut self) {
        self.scb3_dirty = false;
        self.counts.fill(0);
        let lists = Arc::make_mut(&mut self.lists);
        let (mut y, mut rows) = (0u32, 0u32);
        for s in 1..382usize {
            let c = self.vram[0x8200 + s] as u32;
            if c & 0x40 == 0 {
                y = 0x200 - (c >> 7);
                rows = c & 0x3F;
            }
            for i in 0..(rows * 16).min(512) {
                let l = ((y + i) & 0x1FF) as usize;
                let n = self.counts[l] as usize;
                if n < 96 {
                    lists[l][n] = s as u16;
                    self.counts[l] = n as u8 + 1;
                }
            }
        }
    }

    fn draw_sprites(&mut self, line: u32) {
        if self.scb3_dirty {
            self.build_lists();
        }
        let vram = &self.vram;
        let (scb2, scb3, scb4) = (&vram[0x8000..0x8200], &vram[0x8200..0x8400], &vram[0x8400..0x8600]);
        let (lists, n) = (self.lists.clone(), self.counts[line as usize] as usize);
        let list = &lists[line as usize];
        let (mut x, mut y, mut rows, mut zx, mut zy) = (0u32, 0u32, 0u32, 0u32, 0u32);
        let mut row_cache = (u32::MAX, false, 0u32, 0u32);
        for &s in &list[..n] {
            let s = s as usize;
            let c = scb3[s] as u32;
            let z = scb2[s] as u32;
            if c & 0x40 != 0 {
                x = (x + zx + 1) & 0x1FF;
                zx = (z >> 8) & 15;
            } else {
                y = 0x200 - (c >> 7);
                x = scb4[s] as u32 >> 7;
                zx = (z >> 8) & 15;
                zy = z & 0xFF;
                rows = c & 0x3F;
                row_cache.0 = u32::MAX;
            }
            if (0x140..=0x1F0).contains(&x) {
                continue;
            }
            // Ligne et tuile : les mêmes pour toute la chaîne.
            if row_cache.0 == u32::MAX {
                let sl = line.wrapping_sub(y) & 0x1FF;
                let mut zl = sl & 0xFF;
                let mut invert = sl & 0x100 != 0;
                if invert {
                    zl ^= 0xFF;
                }
                if rows > 0x20 {
                    zl %= (zy + 1) << 1;
                    if zl > zy {
                        zl = ((zy + 1) << 1) - 1 - zl;
                        invert = !invert;
                    }
                }
                let v = self.lo[(zy << 8 | zl) as usize] as u32;
                let (mut sy, mut tile) = (v & 15, v >> 4);
                if invert {
                    sy ^= 15;
                    tile ^= 31;
                }
                row_cache = (0, invert, sy, tile);
            }
            let (_, _, sy, tile) = row_cache;
            let at = s << 6 | (tile as usize) << 1;
            let attr = vram[at + 1] as u32;
            let mut code = ((attr << 12) & 0xF0000) | vram[at] as u32;
            if !self.auto_off {
                if attr & 8 != 0 {
                    code = (code & !7) | self.auto_counter as u32;
                } else if attr & 4 != 0 {
                    code = (code & !3) | (self.auto_counter & 3) as u32;
                }
            }
            let sy = if attr & 2 != 0 { sy ^ 15 } else { sy };
            let Some(&px) = self.tiles.get(((code & self.tile_mask) << 4 | sy) as usize) else { continue };
            if px == 0 {
                continue;
            }
            // Symétrie horizontale : quartets inversés.
            let mut px = if attr & 1 != 0 { ((px & 0x0F0F_0F0F_0F0F_0F0F) << 4 | (px >> 4) & 0x0F0F_0F0F_0F0F_0F0F).swap_bytes() } else { px };
            let pal = ((attr >> 8) << 4) as u16;
            let mut dx = if x > 0x1F0 { x as usize + MARGIN - 0x200 } else { x as usize + MARGIN };
            if zx == 15 {
                let out: &mut [u16; 16] = (&mut self.line[dx..dx + 16]).try_into().unwrap();
                for (o, b) in out.chunks_exact_mut(2).zip(px.to_le_bytes()) {
                    let (l, h) = ((b & 15) as u16, (b >> 4) as u16);
                    o[0] = if l != 0 { pal | l } else { o[0] };
                    o[1] = if h != 0 { pal | h } else { o[1] };
                }
            } else {
                let mut keep = ZOOM_X[zx as usize];
                while px != 0 {
                    if keep & 1 != 0 {
                        let p = (px & 15) as u16;
                        if p != 0 {
                            self.line[dx] = pal | p;
                        }
                        dx += 1;
                    }
                    px >>= 4;
                    keep >>= 1;
                }
            }
        }
    }

    fn draw_fix(&mut self, line: u32) {
        let fix = if self.fix_from_cart { &self.fix_cart } else { &self.fix_board };
        let (row, ty) = ((line >> 3) as usize, (line & 7) as usize);
        for col in 0..40usize {
            let w = self.vram[0x7000 | col << 5 | row];
            let Some(&px) = fix.get(((w & 0xFFF) as usize) << 3 | ty) else { continue };
            let mut px = px;
            let pal = w >> 12 << 4;
            let mut dx = MARGIN + col * 8;
            while px != 0 {
                let p = (px & 15) as u16;
                if p != 0 {
                    self.line[dx] = pal | p;
                }
                px >>= 4;
                dx += 1;
            }
        }
    }
}

/// Couleur d'un mot de palette (5 bits par composante et un bit sombre commun) : normale et dans l'ombre.
fn color(v: u16) -> (u32, u32) {
    let comp = |hi: u16, lo: u16| {
        let five = ((v >> hi) & 15) << 1 | (v >> lo) & 1;
        (five << 1 | (v >> 15 ^ 1)) as u32
    };
    let (r, g, b) = (comp(8, 14), comp(4, 13), comp(0, 12));
    let pack = |f: &dyn Fn(u32) -> u32| 0xFF00_0000 | f(b) << 16 | f(g) << 8 | f(r);
    (pack(&|c| c * 255 / 63), pack(&|c| c * 255 / 126))
}
