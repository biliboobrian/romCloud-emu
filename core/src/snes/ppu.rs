//! Vidéo de la Super Nintendo, rendue ligne par ligne au début de chaque HBlank : quatre plans (modes 0
//! à 7, dont le mode 7 et sa transformation), sprites, fenêtres, mélange de couleurs entre l'écran
//! principal et le second écran, luminosité. Image de 256 × 224 entiers 0xAABBGGRR.
//! Pas encore : mosaïque, décalage par tuile (modes 2, 4, 6), haute résolution (modes 5, 6), entrelacé.
//!
//! Rendu par plans (lissage « HD », voir hd.rs) : si `capture` est actif, chaque plan de l'écran principal
//! et du second écran (BG1 à BG4, sprites) est aussi gardé à part, ligne par ligne, avec sa transparence, ses priorités et les
//! effets de couleur de chaque pixel ; les plans sont ensuite agrandis séparément et recomposés.

pub const WIDTH: usize = 256;
pub const HEIGHT: usize = 224;

#[derive(Clone)]
pub struct Ppu {
    pub pal: bool,
    pub vram: Vec<u16>,
    pub cgram: [u16; 256],
    pub oam: [u8; 544],
    pub frame: Vec<u32>,
    // Registres
    inidisp: u8,
    obsel: u8,
    oam_addr: u16,
    oam_reload: u16,
    oam_latch: u8,
    oam_priority: bool,
    bgmode: u8,
    mosaic: u8,
    bg_sc: [u8; 4],
    bg_nba: [u8; 2],
    hofs: [u16; 4],
    vofs: [u16; 4],
    scroll_latch: u8,
    hscroll_latch: u8,
    vmain: u8,
    vaddr: u16,
    vram_prefetch: u16,
    m7sel: u8,
    m7: [i16; 6], // A, B, C, D, X, Y
    m7_latch: u8,
    m7hofs: i16,
    m7vofs: i16,
    cg_addr: u8,
    cg_latch: Option<u8>,
    cg_read_high: bool,
    wsel: [u8; 3],
    wpos: [u8; 4],
    wlog: [u8; 2],
    tm: u8,
    ts: u8,
    tmw: u8,
    tsw: u8,
    cgwsel: u8,
    cgadsub: u8,
    fixed: [u8; 3],
    setini: u8,
    pub overscan: bool,
    hlatch: u16,
    vlatch: u16,
    hlatch_high: bool,
    vlatch_high: bool,
    counters_latched: bool,
    obj_range_over: bool,
    /// Mise au point : registres de composition relevés à chaque ligne.
    pub line_regs: Vec<[u8; 6]>,
    /// Plans gardés à part pour le rendu par plans (None : désactivé).
    pub capture: Option<Box<LayerCapture>>,
}

/// Effets de couleur d'un pixel de l'image (rendu par plans).
pub const POST_MATH: u8 = 1;
pub const POST_SUB: u8 = 2;
pub const POST_HALF: u8 = 4;
pub const POST_BLACK: u8 = 8;
/// L'autre couleur du mélange vient du second écran (sinon de la couleur fixe).
pub const POST_OTHER_SUB: u8 = 16;

/// Plans de l'écran principal d'une image, ligne par ligne.
#[derive(Clone)]
pub struct LayerCapture {
    /// Écran principal (0 à 4) puis second écran (5 à 9) : BG1 à BG4 puis sprites ; couleur 0xAABBGGRR,
    /// 0 si transparent (ou caché par une fenêtre).
    pub layers: [Vec<u32>; 10],
    /// Priorité de chaque pixel opaque (z + 1 ; 0 : transparent).
    pub z: [Vec<u8>; 10],
    /// Couleur fixe du mélange (0xAABBGGRR), par ligne.
    pub fixed: Vec<u32>,
    /// Couleur du fond (0xAABBGGRR), par ligne.
    pub backdrop: Vec<u32>,
    /// Effets de couleur (POST_*) et couleur de l'autre écran, par pixel.
    pub post: Vec<u8>,
    pub other: Vec<u32>,
    /// Luminosité (0 à 15), par ligne.
    pub bright: Vec<u8>,
    /// Lignes de chaque plan écrites à l'image précédente : les seules à effacer avant la suivante.
    rows: [Vec<bool>; 10],
}

impl LayerCapture {
    pub fn new() -> LayerCapture {
        let n = WIDTH * HEIGHT;
        LayerCapture {
            layers: std::array::from_fn(|_| vec![0; n]),
            z: std::array::from_fn(|_| vec![0; n]),
            backdrop: vec![0xFF00_0000; HEIGHT],
            fixed: vec![0xFF00_0000; HEIGHT],
            post: vec![0; n],
            other: vec![0; n],
            bright: vec![15; HEIGHT],
            rows: std::array::from_fn(|_| vec![false; HEIGHT]),
        }
    }
}

impl Default for LayerCapture {
    fn default() -> Self {
        LayerCapture::new()
    }
}

/// Pixel d'un plan : couleur (0 transparent), priorité, drapeau de mélange pour les sprites.
#[derive(Clone, Copy, Default)]
struct Px {
    color: u16,
    /// Priorité + 1 ; 0 : transparent (un pixel passe devant un autre si son `z` est plus grand).
    z: u8,
    math: bool,
}

const fn bgr(c: u16) -> u32 {
    let r = (c & 0x1F) as u32;
    let g = ((c >> 5) & 0x1F) as u32;
    let b = ((c >> 10) & 0x1F) as u32;
    0xFF00_0000 | (((b << 3) | (b >> 2)) << 16) | (((g << 3) | (g >> 2)) << 8) | ((r << 3) | (r >> 2))
}

impl Ppu {
    pub fn new(pal: bool) -> Ppu {
        Ppu {
            pal,
            vram: vec![0; 0x8000],
            cgram: [0; 256],
            oam: [0; 544],
            frame: vec![0xFF00_0000; WIDTH * HEIGHT],
            inidisp: 0x80,
            obsel: 0,
            oam_addr: 0,
            oam_reload: 0,
            oam_latch: 0,
            oam_priority: false,
            bgmode: 0,
            mosaic: 0,
            bg_sc: [0; 4],
            bg_nba: [0; 2],
            hofs: [0; 4],
            vofs: [0; 4],
            scroll_latch: 0,
            hscroll_latch: 0,
            vmain: 0x80,
            vaddr: 0,
            vram_prefetch: 0,
            m7sel: 0,
            m7: [0; 6],
            m7_latch: 0,
            m7hofs: 0,
            m7vofs: 0,
            cg_addr: 0,
            cg_latch: None,
            cg_read_high: false,
            wsel: [0; 3],
            wpos: [0; 4],
            wlog: [0; 2],
            tm: 0,
            ts: 0,
            tmw: 0,
            tsw: 0,
            cgwsel: 0,
            cgadsub: 0,
            fixed: [0; 3],
            setini: 0,
            overscan: false,
            hlatch: 0,
            vlatch: 0,
            hlatch_high: false,
            vlatch_high: false,
            counters_latched: false,
            obj_range_over: false,
            line_regs: vec![[0; 6]; 240],
            capture: None,
        }
    }

    fn vram_step(&self) -> u16 {
        match self.vmain & 3 {
            0 => 1,
            1 => 32,
            _ => 128,
        }
    }

    /// Adresse de mémoire vidéo après la permutation de VMAIN (bits 2-3).
    fn vram_remap(&self) -> usize {
        let a = self.vaddr;
        let r = match (self.vmain >> 2) & 3 {
            0 => a,
            1 => (a & 0xFF00) | ((a & 0x001F) << 3) | ((a >> 5) & 7),
            2 => (a & 0xFE00) | ((a & 0x003F) << 3) | ((a >> 6) & 7),
            _ => (a & 0xFC00) | ((a & 0x007F) << 3) | ((a >> 7) & 7),
        };
        (r & 0x7FFF) as usize
    }

    pub fn write(&mut self, r: u8, v: u8) {
        match r {
            0x00 => self.inidisp = v,
            0x01 => self.obsel = v,
            0x02 => {
                self.oam_reload = (self.oam_reload & 0x200) | ((v as u16) << 1);
                self.oam_addr = self.oam_reload;
            }
            0x03 => {
                self.oam_reload = (self.oam_reload & 0x1FE) | (((v & 1) as u16) << 9);
                self.oam_priority = v & 0x80 != 0;
                self.oam_addr = self.oam_reload;
            }
            0x04 => {
                let a = self.oam_addr as usize;
                if a >= 0x200 {
                    self.oam[0x200 | (a & 0x1F)] = v;
                } else if a & 1 == 0 {
                    self.oam_latch = v;
                } else {
                    self.oam[a - 1] = self.oam_latch;
                    self.oam[a] = v;
                }
                self.oam_addr = (self.oam_addr + 1) & 0x3FF;
            }
            0x05 => self.bgmode = v,
            0x06 => self.mosaic = v,
            0x07..=0x0A => self.bg_sc[(r - 0x07) as usize] = v,
            0x0B => self.bg_nba[0] = v,
            0x0C => self.bg_nba[1] = v,
            0x0D..=0x14 => {
                let bg = ((r - 0x0D) / 2) as usize;
                if r == 0x0D {
                    self.m7hofs = (((v as u16) << 8 | self.m7_latch as u16) << 3) as i16 >> 3;
                    self.m7_latch = v;
                }
                if r == 0x0E {
                    self.m7vofs = (((v as u16) << 8 | self.m7_latch as u16) << 3) as i16 >> 3;
                    self.m7_latch = v;
                }
                if (r - 0x0D) % 2 == 0 {
                    self.hofs[bg] = ((v as u16) << 8) | (self.scroll_latch & !7) as u16 | (self.hscroll_latch & 7) as u16;
                    self.scroll_latch = v;
                    self.hscroll_latch = v;
                } else {
                    self.vofs[bg] = ((v as u16) << 8) | self.scroll_latch as u16;
                    self.scroll_latch = v;
                }
            }
            0x15 => self.vmain = v,
            0x16 => {
                self.vaddr = (self.vaddr & 0xFF00) | v as u16;
                self.vram_prefetch = self.vram[self.vram_remap()];
            }
            0x17 => {
                self.vaddr = (self.vaddr & 0x00FF) | ((v as u16) << 8);
                self.vram_prefetch = self.vram[self.vram_remap()];
            }
            0x18 | 0x19 => {
                let a = self.vram_remap();
                let w = &mut self.vram[a];
                *w = if r == 0x18 { (*w & 0xFF00) | v as u16 } else { (*w & 0x00FF) | ((v as u16) << 8) };
                if (r == 0x18) == (self.vmain & 0x80 == 0) {
                    self.vaddr = self.vaddr.wrapping_add(self.vram_step());
                }
            }
            0x1A => self.m7sel = v,
            0x1B..=0x20 => {
                let i = (r - 0x1B) as usize;
                self.m7[i] = (((v as u16) << 8) | self.m7_latch as u16) as i16;
                self.m7_latch = v;
            }
            0x21 => {
                self.cg_addr = v;
                self.cg_latch = None;
                self.cg_read_high = false;
            }
            0x22 => match self.cg_latch.take() {
                None => self.cg_latch = Some(v),
                Some(lo) => {
                    self.cgram[self.cg_addr as usize] = (((v & 0x7F) as u16) << 8) | lo as u16;
                    self.cg_addr = self.cg_addr.wrapping_add(1);
                }
            },
            0x23..=0x25 => self.wsel[(r - 0x23) as usize] = v,
            0x26..=0x29 => self.wpos[(r - 0x26) as usize] = v,
            0x2A => self.wlog[0] = v,
            0x2B => self.wlog[1] = v,
            0x2C => self.tm = v,
            0x2D => self.ts = v,
            0x2E => self.tmw = v,
            0x2F => self.tsw = v,
            0x30 => self.cgwsel = v,
            0x31 => self.cgadsub = v,
            0x32 => {
                let i = v & 0x1F;
                if v & 0x20 != 0 {
                    self.fixed[0] = i;
                }
                if v & 0x40 != 0 {
                    self.fixed[1] = i;
                }
                if v & 0x80 != 0 {
                    self.fixed[2] = i;
                }
            }
            0x33 => {
                self.setini = v;
                self.overscan = v & 4 != 0;
            }
            _ => {}
        }
    }

    /// Lecture des registres 0x2134-0x213F ; `h`, `v` : position du faisceau.
    pub fn read(&mut self, r: u8, h: u16, v: u16) -> u8 {
        match r {
            0x34..=0x36 => {
                let p = self.m7[0] as i32 * ((self.m7[1] >> 8) as i32);
                (p >> ((r - 0x34) * 8)) as u8
            }
            0x37 => {
                self.hlatch = h;
                self.vlatch = v;
                self.counters_latched = true;
                0
            }
            0x38 => {
                let a = self.oam_addr as usize;
                let val = if a >= 0x200 { self.oam[0x200 | (a & 0x1F)] } else { self.oam[a] };
                self.oam_addr = (self.oam_addr + 1) & 0x3FF;
                val
            }
            0x39 | 0x3A => {
                let w = self.vram_prefetch;
                let val = if r == 0x39 { w as u8 } else { (w >> 8) as u8 };
                if (r == 0x39) == (self.vmain & 0x80 == 0) {
                    self.vram_prefetch = self.vram[self.vram_remap()];
                    self.vaddr = self.vaddr.wrapping_add(self.vram_step());
                }
                val
            }
            0x3B => {
                let c = self.cgram[self.cg_addr as usize];
                let val = if self.cg_read_high {
                    self.cg_addr = self.cg_addr.wrapping_add(1);
                    (c >> 8) as u8
                } else {
                    c as u8
                };
                self.cg_read_high = !self.cg_read_high;
                val
            }
            0x3C => {
                let val = if self.hlatch_high { (self.hlatch >> 8) as u8 & 1 } else { self.hlatch as u8 };
                self.hlatch_high = !self.hlatch_high;
                val
            }
            0x3D => {
                let val = if self.vlatch_high { (self.vlatch >> 8) as u8 & 1 } else { self.vlatch as u8 };
                self.vlatch_high = !self.vlatch_high;
                val
            }
            0x3E => 0x01 | ((self.obj_range_over as u8) << 6),
            0x3F => {
                let val = 0x03 | ((self.counters_latched as u8) << 6) | if self.pal { 0x10 } else { 0 };
                self.counters_latched = false;
                self.hlatch_high = false;
                self.vlatch_high = false;
                val
            }
            _ => 0,
        }
    }

    /// Mise au point : registres de composition de l'image.
    pub fn debug_regs(&self) -> String {
        format!(
            "mode {:02X} tm {:02X} ts {:02X} tmw {:02X} tsw {:02X} wsel {:02X?} wpos {:02X?} wlog {:02X?} cgwsel {:02X} cgadsub {:02X} sc {:02X?} nba {:02X?} hofs {:?} vofs {:?}",
            self.bgmode, self.tm, self.ts, self.tmw, self.tsw, self.wsel, self.wpos, self.wlog, self.cgwsel, self.cgadsub, self.bg_sc, self.bg_nba, self.hofs, self.vofs
        ) + &{
            let mut t = String::new();
            for y in [60usize, 90, 96, 100, 104, 110, 130, 160] {
                t += &format!("
ligne {y} : mode tm ts cgwsel cgadsub inidisp {:02X?}", self.line_regs[y]);
            }
            t += &format!("
obsel {:02X}, sprites sur la ligne 100 :", self.obsel);
            for i in 0..128 {
                let (x, y, tile, attr) = (self.oam[i * 4], self.oam[i * 4 + 1], self.oam[i * 4 + 2], self.oam[i * 4 + 3]);
                let high = (self.oam[0x200 + i / 4] >> ((i & 3) * 2)) & 3;
                if (100u8.wrapping_sub(y)) < 32 {
                    t += &format!(" [{i} x{x} y{y} t{tile:02X} a{attr:02X} h{high}]");
                }
            }
            for (bg, row) in [(2usize, 12usize), (0, 12), (2, 17)] {
                let base = ((self.bg_sc[bg] as usize & 0xFC) << 8) & 0x7FFF;
                t += &format!("
BG{} ligne {row} :", bg + 1);
                for col in 0..14 {
                    t += &format!(" {:04X}", self.vram[(base + row * 32 + col) & 0x7FFF]);
                }
            }
            t
        }
    }

    pub fn frame_start(&mut self) {
        self.obj_range_over = false;
    }

    pub fn vblank_start(&mut self) {
        if self.inidisp & 0x80 == 0 {
            self.oam_addr = self.oam_reload;
        }
    }

    // --- Rendu ---

    /// Profondeur (bits par pixel) du plan `bg` dans le mode courant ; 0 : absent.
    fn bpp(&self, bg: usize) -> u32 {
        match (self.bgmode & 7, bg) {
            (0, _) => 2,
            (1, 0) | (1, 1) => 4,
            (1, 2) => 2,
            (2, 0) | (2, 1) => 4,
            (3, 0) => 8,
            (3, 1) => 4,
            (4, 0) => 8,
            (4, 1) => 2,
            (5, 0) => 4,
            (5, 1) => 2,
            (6, 0) => 4,
            _ => 0,
        }
    }

    /// Plan d'arrière-plan `bg` pour la ligne `y` (modes 0 à 6).
    fn render_bg(&self, bg: usize, y: u16, out: &mut [Px; WIDTH], z_low: u8, z_high: u8) {
        let bpp = self.bpp(bg);
        if bpp == 0 {
            return;
        }
        let sc = self.bg_sc[bg];
        let map_base = ((sc as usize & 0xFC) << 8) & 0x7FFF;
        let big = self.bgmode & (0x10 << bg) != 0;
        let tile_px = if big { 16 } else { 8 };
        let chr_base = (((self.bg_nba[bg / 2] >> ((bg & 1) * 4)) & 0x0F) as usize) << 12;
        let hofs = self.hofs[bg] as usize;
        let vofs = self.vofs[bg] as usize;
        let yy = (y as usize + vofs) & 0x3FF;
        let mode0_offset = if self.bgmode & 7 == 0 { bg as u16 * 32 } else { 0 };
        let ty = yy / tile_px;
        let planes = bpp as usize / 2;
        // Par colonne de 8 pixels : l'entrée de la carte et la ligne de la tuile ne sont lues qu'une fois.
        let mut column = usize::MAX;
        let (mut words, mut hflip, mut empty) = ([0u16; 4], false, true);
        let (mut base_color, mut z) = (0u16, 0u8);
        for x in 0..WIDTH {
            let xx = (x + hofs) & 0x3FF;
            if xx >> 3 != column {
                column = xx >> 3;
                let tx = xx / tile_px;
                // Écrans de 32 × 32 tuiles, 1 à 4 selon la taille.
                let mut map = map_base + ((ty & 31) << 5) + (tx & 31);
                if tx & 32 != 0 && sc & 1 != 0 {
                    map += 0x400;
                }
                if ty & 32 != 0 && sc & 2 != 0 {
                    map += if sc & 1 != 0 { 0x800 } else { 0x400 };
                }
                let entry = self.vram[map & 0x7FFF];
                let mut tile = (entry & 0x3FF) as usize;
                let pal = (entry >> 10) & 7;
                hflip = entry & 0x4000 != 0;
                let mut px = xx % tile_px;
                let mut py = yy % tile_px;
                if hflip {
                    px = tile_px - 1 - px;
                }
                if entry & 0x8000 != 0 {
                    py = tile_px - 1 - py;
                }
                if big {
                    tile += (px / 8) + (py / 8) * 16;
                }
                let addr = chr_base + tile * (bpp as usize * 4) + py % 8;
                empty = true;
                for (plane, w) in words.iter_mut().enumerate().take(planes) {
                    *w = self.vram[(addr + plane * 8) & 0x7FFF];
                    empty &= *w == 0;
                }
                base_color = match bpp {
                    2 => mode0_offset + pal * 4,
                    4 => pal * 16,
                    _ => 0,
                };
                z = if entry & 0x2000 != 0 { z_high } else { z_low };
            }
            if empty {
                continue;
            }
            let bit = if hflip { xx & 7 } else { 7 - (xx & 7) };
            let mut color = 0u16;
            for (plane, &w) in words.iter().enumerate().take(planes) {
                color |= ((w >> bit) & 1) << (plane * 2);
                color |= ((w >> (bit + 8)) & 1) << (plane * 2 + 1);
            }
            if color == 0 {
                continue;
            }
            out[x] = Px { color: base_color + color, z: z + 1, math: true };
        }
    }

    /// Indice de couleur du pixel (px, py) de la tuile `tile`.
    #[inline]
    fn tile_pixel(&self, base: usize, tile: usize, bpp: u32, px: usize, py: usize) -> u16 {
        let words = bpp as usize * 4;
        let addr = base + tile * words + py;
        let bit = 7 - px;
        let mut c = 0u16;
        for plane in 0..(bpp as usize / 2) {
            let w = self.vram[(addr + plane * 8) & 0x7FFF];
            c |= ((w >> bit) & 1) << (plane * 2);
            c |= ((w >> (bit + 8)) & 1) << (plane * 2 + 1);
        }
        c
    }

    /// Mode 7 : plan 1 transformé par la matrice (A, B, C, D) autour du centre (X, Y).
    fn render_mode7(&self, y: u16, out: &mut [Px; WIDTH], z: u8) {
        let [a, b, c, d, cx, cy] = self.m7.map(|v| v as i32);
        let cx = (cx << 19) >> 19;
        let cy = (cy << 19) >> 19;
        let hofs = self.m7hofs as i32;
        let vofs = self.m7vofs as i32;
        let yy = if self.m7sel & 2 != 0 { 255 - y as i32 } else { y as i32 };
        let clip = |v: i32| if v & 0x2000 != 0 { v | !0x3FF } else { v & 0x3FF };
        let ox = clip(hofs - cx);
        let oy = clip(vofs - cy);
        let start_x = ((a * ox) & !63) + ((b * oy) & !63) + ((b * yy) & !63) + (cx << 8);
        let start_y = ((c * ox) & !63) + ((d * oy) & !63) + ((d * yy) & !63) + (cy << 8);
        for x in 0..WIDTH {
            let xx = if self.m7sel & 1 != 0 { 255 - x as i32 } else { x as i32 };
            let px = (start_x + a * xx) >> 8;
            let py = (start_y + c * xx) >> 8;
            let outside = !(0..1024).contains(&px) || !(0..1024).contains(&py);
            let tile = if outside {
                match self.m7sel >> 6 {
                    2 => continue,
                    3 => Some(0),
                    _ => None,
                }
            } else {
                None
            };
            let (px, py) = (px & 0x3FF, py & 0x3FF);
            let t = tile.unwrap_or_else(|| self.vram[((py >> 3) * 128 + (px >> 3)) as usize] & 0xFF);
            let color = self.vram[((t as i32) * 64 + (py & 7) * 8 + (px & 7)) as usize] >> 8;
            if color == 0 {
                continue;
            }
            out[x] = Px { color, z: z + 1, math: true };
        }
    }

    /// Sprites de la ligne `y`, 32 au plus ; z selon leur priorité (`zs` : z des priorités 0 à 3).
    fn render_obj(&mut self, y: u16, out: &mut [Px; WIDTH], zs: [u8; 4]) {
        const SIZES: [[(u16, u16); 2]; 8] = [
            [(8, 8), (16, 16)],
            [(8, 8), (32, 32)],
            [(8, 8), (64, 64)],
            [(16, 16), (32, 32)],
            [(16, 16), (64, 64)],
            [(32, 32), (64, 64)],
            [(16, 32), (32, 64)],
            [(16, 32), (32, 32)],
        ];
        let sizes = SIZES[(self.obsel >> 5) as usize];
        let base = ((self.obsel & 7) as usize) << 13;
        let gap = (((self.obsel >> 3) & 3) as usize + 1) << 12;
        let first = if self.oam_priority { ((self.oam_addr >> 2) & 0x7F) as usize } else { 0 };
        let mut count = 0;
        // Ordre de priorité : le premier sprite trouvé passe devant ; on dessine donc du dernier au premier.
        let mut list = [0usize; 32];
        for k in 0..128 {
            let i = (first + k) & 127;
            let high = self.oam[0x200 + i / 4] >> ((i & 3) * 2);
            let (w, h) = sizes[((high >> 1) & 1) as usize];
            let sy = self.oam[i * 4 + 1] as u16;
            let row = (y.wrapping_sub(sy)) & 0xFF;
            if row >= h {
                continue;
            }
            let mut sx = self.oam[i * 4] as i32 | (((high & 1) as i32) << 8);
            if sx >= 256 {
                sx -= 512;
            }
            if sx + w as i32 <= 0 && sx != -256 {
                continue;
            }
            count += 1;
            if count > 32 {
                self.obj_range_over = true;
                break;
            }
            list[count - 1] = i;
        }
        for &i in list[..count.min(32)].iter().rev() {
            let high = self.oam[0x200 + i / 4] >> ((i & 3) * 2);
            let (w, h) = sizes[((high >> 1) & 1) as usize];
            let mut sx = self.oam[i * 4] as i32 | (((high & 1) as i32) << 8);
            if sx >= 256 {
                sx -= 512;
            }
            let sy = self.oam[i * 4 + 1] as u16;
            let attr = self.oam[i * 4 + 3];
            let tile = self.oam[i * 4 + 2] as usize | (((attr & 1) as usize) << 8);
            let pal = ((attr >> 1) & 7) as u16;
            let prio = ((attr >> 4) & 3) as usize;
            let hflip = attr & 0x40 != 0;
            let vflip = attr & 0x80 != 0;
            let mut row = ((y.wrapping_sub(sy)) & 0xFF) as usize;
            if vflip {
                row = h as usize - 1 - row;
            }
            for col in 0..w as usize {
                let x = sx + col as i32;
                if !(0..WIDTH as i32).contains(&x) {
                    continue;
                }
                let c = if hflip { w as usize - 1 - col } else { col };
                let t_row = ((tile >> 4) + row / 8) & 0x0F;
                let t_col = ((tile & 0x0F) + c / 8) & 0x0F;
                let t = (tile & 0x100) | (t_row << 4) | t_col;
                let chr = if t & 0x100 != 0 { base + gap } else { base };
                let color = self.tile_pixel(chr & 0x7FFF, t & 0xFF, 4, c % 8, row % 8);
                if color == 0 {
                    continue;
                }
                out[x as usize] = Px { color: 128 + pal * 16 + color, z: zs[prio] + 1, math: pal >= 4 };
            }
        }
    }

    /// Masque de fenêtre d'un plan (0-3 : BG1-4, 4 : sprites, 5 : couleur) pour la colonne x.
    fn window(&self, layer: usize, x: u8) -> bool {
        let sel = self.wsel[layer / 2] >> ((layer & 1) * 4);
        let w1_on = sel & 0x02 != 0;
        let w2_on = sel & 0x08 != 0;
        if !w1_on && !w2_on {
            return false;
        }
        let w1 = (self.wpos[0] <= x && x <= self.wpos[1]) ^ (sel & 0x01 != 0);
        let w2 = (self.wpos[2] <= x && x <= self.wpos[3]) ^ (sel & 0x04 != 0);
        if w1_on && !w2_on {
            return w1;
        }
        if w2_on && !w1_on {
            return w2;
        }
        let logic = if layer < 4 { (self.wlog[0] >> (layer * 2)) & 3 } else { (self.wlog[1] >> ((layer - 4) * 2)) & 3 };
        match logic {
            0 => w1 || w2,
            1 => w1 && w2,
            2 => w1 ^ w2,
            _ => !(w1 ^ w2),
        }
    }

    /// Plan `index` de la ligne `row` gardé à part (rendu par plans), fenêtre appliquée ; `slot` : place
    /// dans la capture (5 de plus pour le second écran).
    fn capture_layer(&mut self, row: usize, index: usize, slot: usize, layer: &[Px; WIDTH], wmask: u8) {
        let windowed = wmask & (1 << index) != 0;
        // La capture est sortie le temps d'écrire la ligne (les fenêtres et la palette se lisent dans `self`).
        let Some(mut cap) = self.capture.take() else { return };
        let o = row * WIDTH;
        let (colors, zs) = (&mut cap.layers[slot][o..o + WIDTH], &mut cap.z[slot][o..o + WIDTH]);
        for x in 0..WIDTH {
            let p = layer[x];
            (colors[x], zs[x]) = if p.z == 0 || (windowed && self.window(index, x as u8)) { (0, 0) } else { (bgr(self.rgb_of(&p, true)), p.z) };
        }
        cap.rows[slot][row] = true;
        self.capture = Some(cap);
    }

    /// Plans visibles d'un écran (masque TM ou TS), fenêtres appliquées (TMW ou TSW) ; `capture` : (ligne,
    /// premier emplacement) à garder plan par plan.
    fn screen(&mut self, y: u16, layers: u8, wmask: u8, capture: Option<(usize, usize)>) -> [Px; WIDTH] {
        let mut out = [Px::default(); WIDTH];
        let mode = self.bgmode & 7;
        let bg3_high = self.bgmode & 8 != 0;
        // z de chaque plan (priorité basse, haute) et des sprites (priorités 0 à 3), selon le mode.
        let (zbg, zobj): ([(u8, u8); 4], [u8; 4]) = match mode {
            0 => ([(8, 11), (7, 10), (2, 5), (1, 4)], [3, 6, 9, 12]),
            1 => {
                if bg3_high {
                    ([(5, 8), (4, 7), (1, 10), (0, 0)], [2, 3, 6, 9])
                } else {
                    ([(6, 9), (5, 8), (1, 3), (0, 0)], [2, 4, 7, 10])
                }
            }
            7 => ([(2, 2), (0, 0), (0, 0), (0, 0)], [1, 3, 4, 5]),
            _ => ([(3, 7), (1, 5), (0, 0), (0, 0)], [2, 4, 6, 8]),
        };
        let mut layer_px = [Px::default(); WIDTH];
        for bg in 0..4 {
            if layers & (1 << bg) == 0 {
                continue;
            }
            layer_px.fill(Px::default());
            if mode == 7 {
                if bg != 0 {
                    continue;
                }
                self.render_mode7(y, &mut layer_px, zbg[0].0);
            } else {
                if self.bpp(bg) == 0 {
                    continue;
                }
                self.render_bg(bg, y, &mut layer_px, zbg[bg].0, zbg[bg].1);
            }
            if let Some((row, first)) = capture {
                self.capture_layer(row, bg, first + bg, &layer_px, wmask);
            }
            self.merge(&mut out, &layer_px, bg, wmask);
        }
        if layers & 0x10 != 0 {
            layer_px.fill(Px::default());
            self.render_obj(y, &mut layer_px, zobj);
            if let Some((row, first)) = capture {
                self.capture_layer(row, 4, first + 4, &layer_px, wmask);
            }
            self.merge(&mut out, &layer_px, 4, wmask);
        }
        out
    }

    fn merge(&self, out: &mut [Px; WIDTH], layer: &[Px; WIDTH], index: usize, wmask: u8) {
        let windowed = wmask & (1 << index) != 0;
        // Plan de la couleur : bit de CGADSUB (sprites : seulement palettes 4 à 7).
        let math = if index == 4 { self.cgadsub & 0x10 != 0 } else { self.cgadsub & (1 << index) != 0 };
        for x in 0..WIDTH {
            let mut p = layer[x];
            // Devant ce qui est déjà là (à priorité égale, le premier plan dessiné reste).
            if p.z > out[x].z && !(windowed && self.window(index, x as u8)) {
                p.math = if index == 4 { p.math && math } else { math };
                out[x] = p;
            }
        }
    }

    fn rgb_of(&self, p: &Px, _direct_allowed: bool) -> u16 {
        self.cgram[p.color as usize & 0xFF]
    }

    pub fn render_line(&mut self, line: u16) {
        let y = line as usize - 1;
        if y >= HEIGHT {
            return;
        }
        self.line_regs[y] = [self.bgmode, self.tm, self.ts, self.cgwsel, self.cgadsub, self.inidisp];
        let row = y * WIDTH;
        if let Some(cap) = self.capture.as_mut() {
            for l in 0..10 {
                if std::mem::take(&mut cap.rows[l][y]) {
                    cap.layers[l][row..row + WIDTH].fill(0);
                    cap.z[l][row..row + WIDTH].fill(0);
                }
            }
            cap.post[row..row + WIDTH].fill(0);
            cap.backdrop[y] = 0xFF00_0000;
            cap.bright[y] = 0;
        }
        if self.inidisp & 0x80 != 0 {
            self.frame[row..row + WIDTH].fill(0xFF00_0000);
            return;
        }
        // Mise au point : RCN_SNES_LAYERS=<masque> impose les plans de l'écran principal (1 BG1, 2 BG2, 4 BG3, 8 BG4, 16 sprites).
        static FORCED: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
        let tm = FORCED.get_or_init(|| std::env::var("RCN_SNES_LAYERS").ok().and_then(|v| v.parse::<u8>().ok())).unwrap_or(self.tm);
        let capturing = self.capture.is_some();
        let main = self.screen(line, tm, self.tmw, if capturing { Some((y, 0)) } else { None });
        let math_on = self.cgadsub & 0x3F != 0;
        let sub = if math_on && self.cgwsel & 2 != 0 { Some(self.screen(line, self.ts, self.tsw, if capturing { Some((y, 5)) } else { None })) } else { None };
        let fixed = (self.fixed[0] as u16) | ((self.fixed[1] as u16) << 5) | ((self.fixed[2] as u16) << 10);
        if let Some(cap) = self.capture.as_mut() {
            cap.fixed[y] = bgr(fixed);
            cap.backdrop[y] = bgr(self.cgram[0]);
            cap.bright[y] = (self.inidisp & 0x0F) as u8;
        }
        let bright = (self.inidisp & 0x0F) as u32;
        // La fenêtre de couleur n'est calculée que si un des deux réglages en dépend.
        let color_window = matches!(self.cgwsel >> 6 & 3, 1 | 2) || matches!(self.cgwsel >> 4 & 3, 1 | 2);
        if !math_on && self.cgwsel >> 6 & 3 == 0 && !capturing {
            // Ni mélange de couleurs ni écran noirci (le cas courant) : la couleur de chaque pixel, telle quelle.
            let back = self.cgram[0];
            for x in 0..WIDTH {
                let m = &main[x];
                let mut c = bgr(if m.z != 0 { self.cgram[m.color as usize & 0xFF] } else { back });
                if bright < 15 {
                    let scale = |v: u32| v * (bright + 1) / 16;
                    c = 0xFF00_0000 | (scale((c >> 16) & 0xFF) << 16) | (scale((c >> 8) & 0xFF) << 8) | scale(c & 0xFF);
                }
                self.frame[row + x] = c;
            }
            return;
        }
        for x in 0..WIDTH {
            let m = &main[x];
            let (mut color, math) = if m.z != 0 { (self.rgb_of(m, true), m.math) } else { (self.cgram[0], self.cgadsub & 0x20 != 0) };
            // Fenêtre de couleur : écran noir (bits 6-7) et mélange interdit (bits 4-5).
            let win = color_window && self.window(5, x as u8);
            let region = |sel: u8| match sel & 3 {
                0 => false,
                1 => !win,
                2 => win,
                _ => true,
            };
            let mut post = 0;
            if region(self.cgwsel >> 6) {
                color = 0;
                post |= POST_BLACK;
            }
            let mut other_c = 0;
            if math && math_on && !region(self.cgwsel >> 4) {
                let (other, sub_transparent) = match &sub {
                    Some(s) if s[x].z != 0 => (self.rgb_of(&s[x], true), false),
                    Some(_) => (fixed, true),
                    None => (fixed, false),
                };
                let half = self.cgadsub & 0x40 != 0 && !sub_transparent && !region(self.cgwsel >> 6);
                color = blend(color, other, self.cgadsub & 0x80 != 0, half);
                post |= POST_MATH | if self.cgadsub & 0x80 != 0 { POST_SUB } else { 0 } | if half { POST_HALF } else { 0 };
                if sub.is_some() {
                    post |= POST_OTHER_SUB;
                }
                other_c = bgr(other);
            }
            if let Some(cap) = self.capture.as_mut() {
                cap.post[row + x] = post;
                cap.other[row + x] = other_c;
            }
            let mut c = bgr(color);
            if bright < 15 {
                let scale = |v: u32| v * (bright + 1) / 16;
                c = 0xFF00_0000 | (scale((c >> 16) & 0xFF) << 16) | (scale((c >> 8) & 0xFF) << 8) | scale(c & 0xFF);
            }
            self.frame[row + x] = c;
        }
    }
}

fn blend(a: u16, b: u16, sub: bool, half: bool) -> u16 {
    let mut out = 0u16;
    for shift in [0, 5, 10] {
        let x = ((a >> shift) & 0x1F) as i32;
        let y = ((b >> shift) & 0x1F) as i32;
        let mut r = if sub { x - y } else { x + y };
        if half {
            r >>= 1;
        }
        out |= (r.clamp(0, 31) as u16) << shift;
    }
    out
}
