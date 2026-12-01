//! Circuit vidéo : K2GE (couleur) et K1GE (monochrome, ou mode compatible du K2GE). Image dessinée ligne par
//! ligne : deux plans défilants, 64 sprites à trois niveaux, fenêtre, palettes de 12 bits.

pub const W: usize = 160;
pub const H: usize = 152;
/// Lignes d'une image (0 à 198, mesuré sur la console) et cycles d'une ligne.
pub const LINES: u32 = 199;
pub const LINE_CYCLES: u32 = 515;

#[derive(Clone)]
pub struct Video {
    /// 8000-BFFF.
    pub mem: Vec<u8>,
    /// Registres relevés au début de la ligne (8000-803F) : leurs écritures ne valent que pour la suivante.
    latch: [u8; 64],
    pub line: u32,
    pub frame: Vec<u32>,
    /// Console monochrome : niveaux de gris, sans palette.
    pub mono: bool,
}

impl Video {
    pub fn new(mono: bool) -> Video {
        let mut v = Video { mem: vec![0; 0x4000], latch: [0; 64], line: 0, frame: vec![0xFF00_0000; W * H], mono };
        v.reset();
        v
    }
    pub fn reset(&mut self) {
        self.mem.fill(0);
        for (a, x) in [(0x000, 0xC0), (0x004, 0xFF), (0x005, 0xFF), (0x006, 0xC6), (0x400, 0xFF), (0x402, 0x80), (0x7E0, 0x52)] {
            self.mem[a] = x;
        }
        for p in 0..3 {
            for i in [1, 2, 3, 5, 6, 7] {
                self.mem[0x100 + p * 8 + i] = 7;
            }
        }
        self.mem[0x118] = 0x07;
    }

    /// Lecture d'un octet, `clock` : cycles écoulés dans la ligne.
    pub fn read(&self, a: u32, clock: u32) -> u8 {
        match a & 0x3FFF {
            0x008 => ((LINE_CYCLES - 1).saturating_sub(clock) >> 2) as u8,
            0x009 => self.line as u8,
            0x010 => self.mem[0x010] & 0x80 | if self.line >= H as u32 { 0x40 } else { 0 },
            a => self.mem[a as usize],
        }
    }
    pub fn write(&mut self, a: u32, v: u8) {
        let a = (a & 0x3FFF) as usize;
        let v = match a {
            0x008 | 0x009 | 0x010 | 0x006 => return,
            0x030 => v & 0x80,
            0x100..=0x117 => v & 7,
            0x200..=0x3FF if a & 1 != 0 => v & 0x0F,
            // Mode : verrouillé tant que 87F0 ne contient pas AA.
            0x7E2 if self.mem[0x7F0] != 0xAA => return,
            0x7E2 => v & 0x80,
            0xC00..=0xC3F => v & 0x0F,
            _ => v,
        };
        self.mem[a] = v;
    }
    /// Interruptions de trame et de ligne autorisées.
    pub fn vblank_on(&self) -> bool {
        self.mem[0] & 0x80 != 0
    }
    pub fn hblank_on(&self) -> bool {
        self.mem[0] & 0x40 != 0
    }
    /// Début de ligne : registres relevés.
    pub fn begin_line(&mut self) {
        self.latch.copy_from_slice(&self.mem[..64]);
    }

    fn word(&self, a: usize) -> u32 {
        self.mem[a] as u32 | (self.mem[a + 1] as u32) << 8
    }
    /// Couleur `i` de la palette (12 bits) en 0xAABBGGRR.
    fn color(&self, i: usize) -> u32 {
        let c = self.word(0x200 + 2 * i);
        0xFF00_0000 | (c & 15) * 17 | (c >> 4 & 15) * 17 << 8 | (c >> 8 & 15) * 17 << 16
    }
    fn grey(level: u32) -> u32 {
        0xFF00_0000 | (7 - level) * 255 / 7 * 0x01_0101
    }
    /// Couleur d'un point : `plane` 0 sprites, 1 et 2 plans ; `code` palette, `v` de 1 à 3.
    fn pixel(&self, plane: usize, compat: bool, code: usize, v: usize) -> u32 {
        if !compat {
            return self.color(plane * 64 + code * 4 + v);
        }
        let level = (self.mem[0x100 + plane * 8 + code * 4 + v] & 7) as usize;
        if self.mono {
            Self::grey(level as u32)
        } else {
            self.color(0xC0 + plane * 16 + code * 8 + level)
        }
    }
    fn tile_row(&self, tile: u32, row: u32, flip: bool) -> [u8; 8] {
        let w = self.word(0x2000 + (tile * 16 + row * 2) as usize);
        std::array::from_fn(|i| (w >> (if flip { 2 * i } else { 14 - 2 * i }) & 3) as u8)
    }

    /// Fin de la ligne `y` : son image.
    pub fn draw(&mut self, y: usize) {
        let compat = self.mono || self.mem[0x7E2] & 0x80 != 0;
        let mut row = [0u32; W];
        // Fond : la palette vaut aussi quand le champ d'autorisation est à 00.
        let bg = self.mem[0x118];
        let back = match (self.mono, bg & 0x40 == 0) {
            (true, on) => Self::grey(if bg & 0xC0 == 0x80 && on { (bg & 7) as u32 } else { 0 }),
            (_, true) => self.color(0xF0 + (bg & 7) as usize),
            _ => 0xFF00_0000,
        };
        row.fill(back);

        // Sprites : dans un même niveau, le premier de la table l'emporte.
        let mut spr = [[0u32; W]; 3];
        let (po_h, po_v) = (self.latch[0x20], self.latch[0x21]);
        let (mut px, mut py) = (0u8, 0u8);
        for i in 0..64 {
            let a = 0x800 + 4 * i;
            let attr = self.mem[a + 1];
            let (mut x, mut y0) = (self.mem[a + 2], self.mem[a + 3]);
            if attr & 4 != 0 {
                x = x.wrapping_add(px);
            }
            if attr & 2 != 0 {
                y0 = y0.wrapping_add(py);
            }
            (px, py) = (x, y0);
            let prio = attr >> 3 & 3;
            if prio == 0 {
                continue;
            }
            let dy = (y as u8).wrapping_sub(y0.wrapping_add(po_v));
            if dy >= 8 {
                continue;
            }
            let tile = self.mem[a] as u32 | (attr as u32 & 1) << 8;
            let line = if attr & 0x40 != 0 { 7 - dy } else { dy };
            let code = if compat { (attr >> 5 & 1) as usize } else { (self.mem[0xC00 + i] & 15) as usize };
            let dots = self.tile_row(tile, line as u32, attr & 0x80 != 0);
            let sx = x.wrapping_add(po_h);
            for (k, &v) in dots.iter().enumerate() {
                let at = sx.wrapping_add(k as u8) as usize;
                if v != 0 && at < W && spr[prio as usize - 1][at] == 0 {
                    spr[prio as usize - 1][at] = self.pixel(0, compat, code, v as usize);
                }
            }
        }
        let plane = |row: &mut [u32; W], n: usize| {
            let (sx, sy) = (self.latch[0x30 + 2 * n], self.latch[0x31 + 2 * n]);
            let yy = (y as u8).wrapping_add(sy) as u32;
            let mut x = 0;
            while x < W {
                let xx = (x as u8).wrapping_add(sx) as usize;
                let e = self.word(0x800 + 0x800 * n + ((yy >> 3) as usize * 32 + (xx >> 3)) * 2);
                let line = if e & 0x4000 != 0 { 7 - (yy & 7) } else { yy & 7 };
                let dots = self.tile_row(e & 0x1FF, line, e & 0x8000 != 0);
                let code = if compat { e >> 13 & 1 } else { e >> 9 & 15 } as usize;
                for &v in &dots[xx & 7..] {
                    if x >= W {
                        break;
                    }
                    if v != 0 {
                        row[x] = self.pixel(n, compat, code, v as usize);
                    }
                    x += 1;
                }
            }
        };
        let over = |row: &mut [u32; W], s: &[u32; W]| {
            for (d, &c) in row.iter_mut().zip(s) {
                if c != 0 {
                    *d = c;
                }
            }
        };
        // 8030 bit 7 : plan 2 devant.
        let (behind, front) = if self.latch[0x30] & 0x80 != 0 { (1, 2) } else { (2, 1) };
        over(&mut row, &spr[0]);
        plane(&mut row, behind);
        over(&mut row, &spr[1]);
        plane(&mut row, front);
        over(&mut row, &spr[2]);

        // Hors de la fenêtre (registres lus tels quels) ; 8012 : couleur extérieure et négatif.
        let (x0, y0) = (self.mem[2] as usize, self.mem[3] as usize);
        let (x1, y1) = (x0 + self.mem[4] as usize, y0 + self.mem[5] as usize);
        let ctl = self.latch[0x12];
        let out = if self.mono { Self::grey(ctl as u32 & 7) } else { self.color(0xF8 + (ctl & 7) as usize) };
        let neg = if ctl & 0x80 != 0 { 0x00FF_FFFF } else { 0 };
        let dst = &mut self.frame[y * W..(y + 1) * W];
        for (x, d) in dst.iter_mut().enumerate() {
            let c = if y < y0 || y >= y1 || x < x0 || x >= x1 { out } else { row[x] };
            *d = c ^ neg;
        }
    }
}
