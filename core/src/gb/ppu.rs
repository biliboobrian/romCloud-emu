//! Vidéo du Game Boy (et du Game Boy Color), rendue ligne par ligne à la fin de la phase de dessin de
//! chaque ligne : fond, fenêtre, sprites, palettes. Image de 160 × 144 pixels, entiers 0xAABBGGRR
//! (octets R, G, B, A en mémoire, le format des Bitmap ARGB_8888 d'Android).
use super::bus::{INT_STAT, INT_VBLANK};

pub const WIDTH: usize = 160;
pub const HEIGHT: usize = 144;

/// Teintes du Game Boy d'origine (vert de l'écran).
const DMG_COLORS: [u32; 4] = [rgb(0xE0, 0xF8, 0xD0), rgb(0x88, 0xC0, 0x70), rgb(0x34, 0x68, 0x56), rgb(0x08, 0x18, 0x20)];

const fn rgb(r: u32, g: u32, b: u32) -> u32 {
    0xFF00_0000 | (b << 16) | (g << 8) | r
}

#[derive(Clone)]
pub struct Ppu {
    pub cgb: bool,
    pub vram: Vec<u8>,
    pub vram_bank: usize,
    pub oam: [u8; 160],
    pub lcdc: u8,
    /// Bits 3-6 de STAT (sources d'interruption).
    pub stat: u8,
    pub scy: u8,
    pub scx: u8,
    pub ly: u8,
    pub lyc: u8,
    pub dma: u8,
    pub bgp: u8,
    pub obp0: u8,
    pub obp1: u8,
    pub wy: u8,
    pub wx: u8,
    pub bg_pal: [u8; 64],
    pub obj_pal: [u8; 64],
    pub bcps: u8,
    pub ocps: u8,
    pub mode: u8,
    pub dot: u32,
    pub window_line: u8,
    stat_line: bool,
    pub frame: Vec<u32>,
    /// Image terminée (début de la VBlank) depuis la dernière lecture.
    pub frame_ready: bool,
}

impl Ppu {
    pub fn new(cgb: bool) -> Ppu {
        Ppu {
            cgb,
            vram: vec![0; 0x4000],
            vram_bank: 0,
            oam: [0; 160],
            lcdc: 0x91,
            stat: 0,
            scy: 0,
            scx: 0,
            ly: 0,
            lyc: 0,
            dma: 0xFF,
            bgp: 0xFC,
            obp0: 0xFF,
            obp1: 0xFF,
            wy: 0,
            wx: 0,
            bg_pal: [0xFF; 64],
            obj_pal: [0xFF; 64],
            bcps: 0,
            ocps: 0,
            mode: 2,
            dot: 0,
            window_line: 0,
            stat_line: false,
            frame: vec![DMG_COLORS[0]; WIDTH * HEIGHT],
            frame_ready: false,
        }
    }

    pub fn read_vram(&self, addr: u16) -> u8 {
        self.vram[self.vram_bank * 0x2000 + (addr as usize & 0x1FFF)]
    }
    pub fn write_vram(&mut self, addr: u16, v: u8) {
        self.vram[self.vram_bank * 0x2000 + (addr as usize & 0x1FFF)] = v;
    }

    pub fn read_reg(&self, addr: u16) -> u8 {
        match addr {
            0xFF40 => self.lcdc,
            0xFF41 => {
                let on = self.lcdc & 0x80 != 0;
                0x80 | self.stat | (((self.ly == self.lyc) as u8) << 2) | if on { self.mode } else { 0 }
            }
            0xFF42 => self.scy,
            0xFF43 => self.scx,
            0xFF44 => self.ly,
            0xFF45 => self.lyc,
            0xFF46 => self.dma,
            0xFF47 => self.bgp,
            0xFF48 => self.obp0,
            0xFF49 => self.obp1,
            0xFF4A => self.wy,
            0xFF4B => self.wx,
            0xFF68 if self.cgb => self.bcps | 0x40,
            0xFF69 if self.cgb => self.bg_pal[(self.bcps & 0x3F) as usize],
            0xFF6A if self.cgb => self.ocps | 0x40,
            0xFF6B if self.cgb => self.obj_pal[(self.ocps & 0x3F) as usize],
            _ => 0xFF,
        }
    }

    pub fn write_reg(&mut self, addr: u16, v: u8, iflag: &mut u8) {
        match addr {
            0xFF40 => {
                let was_on = self.lcdc & 0x80 != 0;
                self.lcdc = v;
                if was_on && v & 0x80 == 0 {
                    self.ly = 0;
                    self.dot = 0;
                    self.mode = 0;
                } else if !was_on && v & 0x80 != 0 {
                    self.ly = 0;
                    self.dot = 0;
                    self.mode = 2;
                    self.window_line = 0;
                }
                self.update_stat(iflag);
            }
            0xFF41 => {
                self.stat = v & 0x78;
                self.update_stat(iflag);
            }
            0xFF42 => self.scy = v,
            0xFF43 => self.scx = v,
            0xFF44 => {}
            0xFF45 => {
                self.lyc = v;
                self.update_stat(iflag);
            }
            0xFF47 => self.bgp = v,
            0xFF48 => self.obp0 = v,
            0xFF49 => self.obp1 = v,
            0xFF4A => self.wy = v,
            0xFF4B => self.wx = v,
            0xFF68 if self.cgb => self.bcps = v & 0xBF,
            0xFF69 if self.cgb => {
                self.bg_pal[(self.bcps & 0x3F) as usize] = v;
                if self.bcps & 0x80 != 0 {
                    self.bcps = 0x80 | ((self.bcps + 1) & 0x3F);
                }
            }
            0xFF6A if self.cgb => self.ocps = v & 0xBF,
            0xFF6B if self.cgb => {
                self.obj_pal[(self.ocps & 0x3F) as usize] = v;
                if self.ocps & 0x80 != 0 {
                    self.ocps = 0x80 | ((self.ocps + 1) & 0x3F);
                }
            }
            _ => {}
        }
    }

    /// Ligne d'interruption STAT : une interruption à chaque passage à 1.
    fn update_stat(&mut self, iflag: &mut u8) {
        if self.lcdc & 0x80 == 0 {
            self.stat_line = false;
            return;
        }
        let s = self.stat;
        let line = (s & 0x40 != 0 && self.ly == self.lyc)
            || (s & 0x08 != 0 && self.mode == 0)
            || (s & 0x10 != 0 && self.mode == 1)
            || (s & 0x20 != 0 && self.mode == 2);
        if line && !self.stat_line {
            *iflag |= INT_STAT;
        }
        self.stat_line = line;
    }

    /// Avance de `dots` points ; vrai si une HBlank a commencé (copie HDMA).
    pub fn tick(&mut self, dots: u32, iflag: &mut u8) -> bool {
        if self.lcdc & 0x80 == 0 {
            return false;
        }
        let mut hblank = false;
        let mut left = dots;
        while left > 0 {
            let boundary = if self.ly < 144 {
                if self.dot < 80 {
                    80
                } else if self.dot < 252 {
                    252
                } else {
                    456
                }
            } else {
                456
            };
            let step = left.min(boundary - self.dot);
            self.dot += step;
            left -= step;
            if self.dot != boundary {
                break;
            }
            match boundary {
                80 => self.mode = 3,
                252 => {
                    self.render_line();
                    self.mode = 0;
                    hblank = true;
                }
                _ => {
                    self.dot = 0;
                    self.ly += 1;
                    if self.ly == 144 {
                        self.mode = 1;
                        *iflag |= INT_VBLANK;
                        self.frame_ready = true;
                    } else if self.ly > 153 {
                        self.ly = 0;
                        self.mode = 2;
                        self.window_line = 0;
                    } else if self.ly < 144 {
                        self.mode = 2;
                    }
                }
            }
            self.update_stat(iflag);
        }
        hblank
    }

    fn cgb_color(pal: &[u8; 64], index: usize) -> u32 {
        let c = pal[index] as u32 | ((pal[index + 1] as u32) << 8);
        let (r, g, b) = (c & 0x1F, (c >> 5) & 0x1F, (c >> 10) & 0x1F);
        rgb((r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2))
    }

    /// Deux octets d'une ligne de tuile (plans bas et haut).
    #[inline]
    fn tile_row(&self, bank: usize, addr: usize) -> (u8, u8) {
        let base = bank * 0x2000 + (addr & 0x1FFF);
        (self.vram[base], self.vram[base + 1])
    }

    fn render_line(&mut self) {
        let ly = self.ly as usize;
        if ly >= HEIGHT {
            return;
        }
        let mut bg_index = [0u8; WIDTH];
        let mut bg_prio = [false; WIDTH];
        let row = ly * WIDTH;
        let bg_on = self.cgb || self.lcdc & 1 != 0;
        let window_on = self.lcdc & 0x20 != 0 && self.wy as usize <= ly && self.wx <= 166 && bg_on;
        let mut window_used = false;
        for x in 0..WIDTH {
            if !bg_on {
                self.frame[row + x] = DMG_COLORS[0];
                continue;
            }
            let in_window = window_on && x + 7 >= self.wx as usize;
            let (map, px, py) = if in_window {
                window_used = true;
                (if self.lcdc & 0x40 != 0 { 0x1C00 } else { 0x1800 }, x + 7 - self.wx as usize, self.window_line as usize)
            } else {
                (if self.lcdc & 0x08 != 0 { 0x1C00 } else { 0x1800 }, (self.scx as usize + x) & 255, (self.scy as usize + ly) & 255)
            };
            let map_addr = map + (py / 8) * 32 + px / 8;
            let tile = self.vram[map_addr];
            let attr = if self.cgb { self.vram[0x2000 + map_addr] } else { 0 };
            let mut ty = py % 8;
            let mut tx = px % 8;
            if attr & 0x40 != 0 {
                ty = 7 - ty;
            }
            if attr & 0x20 != 0 {
                tx = 7 - tx;
            }
            let data = if self.lcdc & 0x10 != 0 { tile as usize * 16 } else { (0x1000 + (tile as i8 as i32) * 16) as usize };
            let (lo, hi) = self.tile_row(((attr >> 3) & 1) as usize, data + ty * 2);
            let bit = 7 - tx;
            let ci = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
            bg_index[x] = ci;
            bg_prio[x] = attr & 0x80 != 0;
            self.frame[row + x] = if self.cgb {
                Self::cgb_color(&self.bg_pal, (attr as usize & 7) * 8 + ci as usize * 2)
            } else {
                DMG_COLORS[((self.bgp >> (ci * 2)) & 3) as usize]
            };
        }
        if window_used {
            self.window_line = self.window_line.wrapping_add(1);
        }
        if self.lcdc & 0x02 == 0 {
            return;
        }
        // Sprites de la ligne : 10 au plus, dans l'ordre de l'OAM.
        let height = if self.lcdc & 0x04 != 0 { 16 } else { 8 };
        let mut sprites: Vec<usize> = Vec::with_capacity(10);
        for i in 0..40 {
            let y = self.oam[i * 4] as i32 - 16;
            if (ly as i32) >= y && (ly as i32) < y + height {
                sprites.push(i);
                if sprites.len() == 10 {
                    break;
                }
            }
        }
        // Priorité : Game Boy Color, ordre de l'OAM ; Game Boy, abscisse la plus petite puis OAM.
        if !self.cgb {
            sprites.sort_by_key(|&i| (self.oam[i * 4 + 1], i));
        }
        for x in 0..WIDTH {
            for &i in &sprites {
                let sx = self.oam[i * 4 + 1] as i32 - 8;
                let px = x as i32 - sx;
                if !(0..8).contains(&px) {
                    continue;
                }
                let sy = self.oam[i * 4] as i32 - 16;
                let attr = self.oam[i * 4 + 3];
                let mut tile = self.oam[i * 4 + 2] as usize;
                if height == 16 {
                    tile &= 0xFE;
                }
                let mut r = ly as i32 - sy;
                if attr & 0x40 != 0 {
                    r = height - 1 - r;
                }
                let tx = if attr & 0x20 != 0 { 7 - px } else { px };
                let bank = if self.cgb { ((attr >> 3) & 1) as usize } else { 0 };
                let (lo, hi) = self.tile_row(bank, tile * 16 + r as usize * 2);
                let bit = 7 - tx;
                let ci = (((hi >> bit) & 1) << 1) | ((lo >> bit) & 1);
                if ci == 0 {
                    continue;
                }
                let behind = if self.cgb {
                    self.lcdc & 1 != 0 && (attr & 0x80 != 0 || bg_prio[x]) && bg_index[x] != 0
                } else {
                    attr & 0x80 != 0 && bg_index[x] != 0
                };
                if !behind {
                    self.frame[row + x] = if self.cgb {
                        Self::cgb_color(&self.obj_pal, (attr as usize & 7) * 8 + ci as usize * 2)
                    } else {
                        let pal = if attr & 0x10 != 0 { self.obp1 } else { self.obp0 };
                        DMG_COLORS[((pal >> (ci * 2)) & 3) as usize]
                    };
                }
                break;
            }
        }
    }
}
