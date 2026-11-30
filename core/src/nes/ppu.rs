//! Image de la NES (2C02) : rendu ligne par ligne, au début de chaque ligne, avec les registres de
//! défilement internes (v, t, x, w) ; avancé par points entre les accès du processeur.

pub const W: usize = 256;
pub const H: usize = 240;

/// Couleurs 0xAABBGGRR (approximation courante du signal NTSC).
#[rustfmt::skip]
const PALETTE: [u32; 64] = [
    0x7C7C7C, 0xFC0000, 0xBC0000, 0xBC2844, 0x840094, 0x2000A8, 0x0010A8, 0x001488, 0x003050, 0x007800, 0x006800, 0x005800, 0x584000, 0, 0, 0,
    0xBCBCBC, 0xF87800, 0xF85800, 0xFC4468, 0xCC00D8, 0x5800E4, 0x0038F8, 0x105CE4, 0x007CAC, 0x00B800, 0x00A800, 0x44A800, 0x888800, 0, 0, 0,
    0xF8F8F8, 0xFCBC3C, 0xFC8868, 0xF87898, 0xF878F8, 0x9858F8, 0x5878F8, 0x44A0FC, 0x00B8F8, 0x18F8B8, 0x54D858, 0x98F858, 0xD8E800, 0x787878, 0, 0,
    0xFCFCFC, 0xFCE4A4, 0xF8B8B8, 0xF8B8D8, 0xF8B8F8, 0xC0A4F8, 0xB0D0F0, 0xA8E0FC, 0x78D8F8, 0x78F8D8, 0xB8F8B8, 0xD8F8B8, 0xFCFC00, 0xF8D8F8, 0, 0,
];

/// Mémoire des motifs et des tables vue par le PPU (pages de la cartouche).
#[derive(Clone)]
pub struct Chr {
    pub data: std::sync::Arc<Vec<u8>>,
    /// CHR en RAM (cartouche sans CHR-ROM).
    pub ram: Vec<u8>,
    /// Début de chacune des huit pages de 1 Ko.
    pub pages: [usize; 8],
    /// Page (0-3) de chaque table de noms ; quatre pages de RAM.
    pub mirror: [usize; 4],
    pub four: bool,
}

impl Chr {
    fn read(&self, a: u16) -> u8 {
        let at = self.pages[(a >> 10) as usize & 7] + (a as usize & 0x3FF);
        if self.ram.is_empty() {
            self.data[at % self.data.len()]
        } else {
            self.ram[at % self.ram.len()]
        }
    }
}

#[derive(Clone)]
pub struct Ppu {
    pub chr: Chr,
    nt: Vec<u8>,
    pal: [u8; 32],
    pub oam: [u8; 256],
    pub oam_addr: u8,
    ctrl: u8,
    mask: u8,
    status: u8,
    v: u16,
    t: u16,
    fine_x: u8,
    w: bool,
    buffer: u8,
    pub line: u32,
    pub dot: u32,
    hit_dot: u32,
    odd: bool,
    /// Front de NMI à prendre.
    pub nmi: bool,
    /// Lignes affichées passées (compteur du mapper MMC3), à consommer.
    pub a12: u32,
    pub frames: u64,
    pub frame: Vec<u32>,
}

const NEVER: u32 = 1000;

impl Ppu {
    pub fn new(chr: Chr) -> Ppu {
        Ppu {
            chr,
            nt: vec![0; 0x1000],
            pal: [0; 32],
            oam: [0; 256],
            oam_addr: 0,
            ctrl: 0,
            mask: 0,
            status: 0,
            v: 0,
            t: 0,
            fine_x: 0,
            w: false,
            buffer: 0,
            line: 0,
            dot: 0,
            hit_dot: NEVER,
            odd: false,
            nmi: false,
            a12: 0,
            frames: 0,
            frame: vec![0xFF00_0000; W * H],
        }
    }

    fn on(&self) -> bool {
        self.mask & 0x18 != 0
    }

    fn nt_at(&self, a: u16) -> usize {
        self.chr.mirror[(a >> 10) as usize & 3] * 0x400 + (a as usize & 0x3FF)
    }
    fn pal_at(a: u16) -> usize {
        let i = (a & 31) as usize;
        if i & 0x13 == 0x10 {
            i & 0xF
        } else {
            i
        }
    }

    pub fn read_reg(&mut self, r: u16) -> u8 {
        match r & 7 {
            2 => {
                if self.dot > self.hit_dot {
                    self.status |= 0x40;
                }
                let v = self.status;
                self.status &= 0x7F;
                self.w = false;
                v
            }
            4 => self.oam[self.oam_addr as usize],
            7 => {
                let a = self.v & 0x3FFF;
                let v = if a >= 0x3F00 {
                    self.buffer = self.nt[self.nt_at(a)];
                    self.pal[Self::pal_at(a)]
                } else {
                    let b = self.buffer;
                    self.buffer = if a < 0x2000 { self.chr.read(a) } else { self.nt[self.nt_at(a)] };
                    b
                };
                self.v = self.v.wrapping_add(if self.ctrl & 4 != 0 { 32 } else { 1 });
                v
            }
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, r: u16, d: u8) {
        match r & 7 {
            0 => {
                if self.ctrl & 0x80 == 0 && d & 0x80 != 0 && self.status & 0x80 != 0 {
                    self.nmi = true;
                }
                self.ctrl = d;
                self.t = (self.t & !0xC00) | (d as u16 & 3) << 10;
            }
            1 => self.mask = d,
            3 => self.oam_addr = d,
            4 => {
                self.oam[self.oam_addr as usize] = d;
                self.oam_addr = self.oam_addr.wrapping_add(1);
            }
            5 => {
                if !self.w {
                    self.t = (self.t & !0x1F) | (d >> 3) as u16;
                    self.fine_x = d & 7;
                } else {
                    self.t = (self.t & !0x73E0) | (d as u16 & 7) << 12 | (d as u16 & 0xF8) << 2;
                }
                self.w = !self.w;
            }
            6 => {
                if !self.w {
                    self.t = (self.t & 0xFF) | (d as u16 & 0x3F) << 8;
                } else {
                    self.t = (self.t & 0x7F00) | d as u16;
                    self.v = self.t;
                }
                self.w = !self.w;
            }
            7 => {
                let a = self.v & 0x3FFF;
                match a {
                    0..=0x1FFF => {
                        if !self.chr.ram.is_empty() {
                            let n = self.chr.ram.len();
                            let at = self.chr.pages[(a >> 10) as usize] + (a as usize & 0x3FF);
                            self.chr.ram[at % n] = d;
                        }
                    }
                    0x2000..=0x3EFF => {
                        let at = self.nt_at(a);
                        self.nt[at] = d;
                    }
                    _ => self.pal[Self::pal_at(a)] = d & 0x3F,
                }
                self.v = self.v.wrapping_add(if self.ctrl & 4 != 0 { 32 } else { 1 });
            }
            _ => {}
        }
    }

    /// Avance de `n` points (trois par cycle du processeur).
    pub fn advance(&mut self, mut n: u32) {
        while n > 0 {
            let next = [1, 257, 260, 341].into_iter().find(|&d| d > self.dot).unwrap();
            let step = (next - self.dot).min(n);
            self.dot += step;
            n -= step;
            if self.dot < next {
                return;
            }
            let rendered = self.line < 240 || self.line == 261;
            match next {
                1 => match self.line {
                    0..=239 => self.render(),
                    241 => {
                        self.status |= 0x80;
                        self.nmi |= self.ctrl & 0x80 != 0;
                    }
                    261 => self.status = 0,
                    _ => {}
                },
                257 if rendered && self.on() => {
                    self.inc_y();
                    self.v = (self.v & !0x41F) | (self.t & 0x41F);
                }
                260 if rendered && self.on() => self.a12 += 1,
                341 => {
                    if self.hit_dot != NEVER {
                        self.status |= 0x40;
                        self.hit_dot = NEVER;
                    }
                    self.dot = 0;
                    self.line += 1;
                    if self.line == 262 {
                        self.line = 0;
                        self.frames += 1;
                        // Ligne préparatoire finie : défilement vertical repris ; un point de moins une
                        // trame sur deux.
                        if self.on() {
                            self.v = (self.v & 0x41F) | (self.t & !0x41F);
                            self.dot = self.odd as u32;
                        }
                        self.odd = !self.odd;
                        if self.dot == 1 {
                            self.render();
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn inc_y(&mut self) {
        if self.v & 0x7000 != 0x7000 {
            self.v += 0x1000;
            return;
        }
        self.v &= !0x7000;
        let y = (self.v >> 5) & 31;
        let y = match y {
            29 => {
                self.v ^= 0x800;
                0
            }
            31 => 0,
            _ => y + 1,
        };
        self.v = (self.v & !0x3E0) | y << 5;
    }

    fn render(&mut self) {
        let y = self.line as usize;
        let mut line = [0u8; W];
        if self.mask & 8 != 0 {
            let mut v = self.v;
            let base = (self.ctrl as u16 & 0x10) << 8;
            let mut x = -(self.fine_x as i32);
            while x < W as i32 {
                let tile = self.nt[self.nt_at(v)] as u16;
                let at = self.nt[self.nt_at(0x3C0 | (v & 0xC00) | ((v >> 4) & 0x38) | ((v >> 2) & 7))];
                let pal = (at >> (((v >> 4) & 4) | (v & 2))) & 3;
                let a = base + tile * 16 + (v >> 12);
                let (lo, hi) = (self.chr.read(a), self.chr.read(a + 8));
                for i in 0..8 {
                    let c = ((lo >> (7 - i)) & 1) | ((hi >> (7 - i)) & 1) << 1;
                    let px = x + i;
                    if c != 0 && (0..W as i32).contains(&px) && (px >= 8 || self.mask & 2 != 0) {
                        line[px as usize] = pal << 2 | c;
                    }
                }
                x += 8;
                if v & 31 == 31 {
                    v = (v & !31) ^ 0x400;
                } else {
                    v += 1;
                }
            }
        }
        if self.mask & 0x10 != 0 && y > 0 {
            self.sprites(y, &mut line);
        }
        let grey = if self.mask & 1 != 0 { 0x30 } else { 0x3F };
        for (x, &c) in line.iter().enumerate() {
            let c = if c & 3 == 0 { 0 } else { c };
            self.frame[y * W + x] = 0xFF00_0000 | PALETTE[(self.pal[c as usize] & grey) as usize];
        }
    }

    fn sprites(&mut self, y: usize, line: &mut [u8; W]) {
        let h = if self.ctrl & 0x20 != 0 { 16 } else { 8 };
        let mut taken = [false; W];
        let bg = *line;
        let mut n = 0;
        for i in 0..64 {
            let s = [self.oam[i * 4], self.oam[i * 4 + 1], self.oam[i * 4 + 2], self.oam[i * 4 + 3]];
            let dy = y as i32 - 1 - s[0] as i32;
            if dy < 0 || dy >= h {
                continue;
            }
            n += 1;
            if n > 8 {
                self.status |= 0x20;
                break;
            }
            let row = if s[2] & 0x80 != 0 { h - 1 - dy } else { dy } as u16;
            let a = if h == 16 {
                (s[1] as u16 & 1) << 12 | ((s[1] as u16 & 0xFE) + (row >> 3)) * 16 + (row & 7)
            } else {
                ((self.ctrl as u16 & 8) << 9) + s[1] as u16 * 16 + row
            };
            let (lo, hi) = (self.chr.read(a), self.chr.read(a + 8));
            for b in 0..8usize {
                let x = s[3] as usize + b;
                let bit = if s[2] & 0x40 != 0 { b } else { 7 - b };
                let c = ((lo >> bit) & 1) | ((hi >> bit) & 1) << 1;
                if c == 0 || x >= W || (x < 8 && self.mask & 4 == 0) {
                    continue;
                }
                if i == 0 && bg[x] & 3 != 0 && x != 255 && self.hit_dot == NEVER && self.status & 0x40 == 0 {
                    self.hit_dot = x as u32 + 1;
                }
                if taken[x] {
                    continue;
                }
                taken[x] = true;
                if s[2] & 0x20 == 0 || bg[x] & 3 == 0 {
                    line[x] = 16 | (s[2] & 3) << 2 | c;
                }
            }
        }
    }
}
