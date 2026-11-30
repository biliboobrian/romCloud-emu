//! Image de la Master System (VDP 315-5124/5246, mode 4) : rendu ligne par ligne, interruptions de ligne
//! et de trame. Game Gear : couleurs de 12 bits, fenêtre de 160 × 144 au centre de l'image. Les modes hérités du TMS9918 (jeux SG-1000) ne sont pas gérés.

#[derive(Clone)]
pub struct Vdp {
    pub vram: Vec<u8>,
    pub cram: [u8; 64],
    /// Game Gear, et son octet de couleur en attente (les couleurs s'écrivent par paires d'octets).
    gg: bool,
    cram_latch: u8,
    pub regs: [u8; 16],
    addr: u16,
    code: u8,
    /// Premier octet d'une commande déjà reçu.
    latch: bool,
    buffer: u8,
    status: u8,
    line_irq: bool,
    line_counter: u8,
    vscroll: u8,
    pub line: u32,
    pub frame: Vec<u32>,
}

pub const W: usize = 256;
pub const H: usize = 192;
/// Fenêtre de la Game Gear.
pub const GG_W: usize = 160;
pub const GG_H: usize = 144;
const GG_X: usize = 48;
const GG_Y: usize = 24;

impl Vdp {
    pub fn new(gg: bool) -> Vdp {
        Vdp {
            vram: vec![0; 0x4000],
            cram: [0; 64],
            gg,
            cram_latch: 0,
            regs: [0; 16],
            addr: 0,
            code: 0,
            latch: false,
            buffer: 0,
            status: 0,
            line_irq: false,
            line_counter: 0xFF,
            vscroll: 0,
            line: 0,
            frame: vec![0xFF00_0000; if gg { GG_W * GG_H } else { W * H }],
        }
    }

    /// Ligne d'interruption (niveau : tenue jusqu'à la lecture de l'état).
    pub fn irq(&self) -> bool {
        (self.status & 0x80 != 0 && self.regs[1] & 0x20 != 0) || (self.line_irq && self.regs[0] & 0x10 != 0)
    }

    pub fn read_data(&mut self) -> u8 {
        self.latch = false;
        let v = self.buffer;
        self.buffer = self.vram[self.addr as usize];
        self.addr = (self.addr + 1) & 0x3FFF;
        v
    }

    pub fn write_data(&mut self, v: u8) {
        self.latch = false;
        self.buffer = v;
        if self.code == 3 && self.gg {
            let a = (self.addr & 63) as usize;
            if a & 1 == 0 {
                self.cram_latch = v;
            } else {
                self.cram[a - 1] = self.cram_latch;
                self.cram[a] = v & 0x0F;
            }
        } else if self.code == 3 {
            self.cram[(self.addr & 31) as usize] = v & 0x3F;
        } else {
            self.vram[self.addr as usize] = v;
        }
        self.addr = (self.addr + 1) & 0x3FFF;
    }

    pub fn read_status(&mut self) -> u8 {
        let v = self.status | 0x1F;
        self.status = 0;
        self.line_irq = false;
        self.latch = false;
        v
    }

    pub fn write_control(&mut self, v: u8) {
        if !self.latch {
            self.addr = (self.addr & 0x3F00) | v as u16;
            self.latch = true;
            return;
        }
        self.latch = false;
        self.code = v >> 6;
        self.addr = (self.addr & 0xFF) | ((v as u16 & 0x3F) << 8);
        match self.code {
            0 => {
                self.buffer = self.vram[self.addr as usize];
                self.addr = (self.addr + 1) & 0x3FFF;
            }
            2 => self.regs[(v & 15) as usize] = self.addr as u8,
            _ => {}
        }
    }

    pub fn vcounter(&self) -> u8 {
        // 60 Hz, 192 lignes : 00-DA puis D5-FF.
        (if self.line > 0xDA { self.line - 6 } else { self.line }) as u8
    }

    /// Début de la ligne courante : dessin, compteur de lignes, trame.
    pub fn start_line(&mut self) {
        let y = self.line as usize;
        if y == 0 {
            self.vscroll = self.regs[9];
        }
        if y < H {
            self.render(y);
        }
        if y <= H {
            if self.line_counter == 0 {
                self.line_counter = self.regs[10];
                self.line_irq = true;
            } else {
                self.line_counter -= 1;
            }
        } else {
            self.line_counter = self.regs[10];
        }
        if y == H + 1 {
            self.status |= 0x80;
        }
    }

    fn color(&self, i: usize) -> u32 {
        if self.gg {
            let c = u16::from_le_bytes([self.cram[2 * i], self.cram[2 * i + 1]]) as u32;
            return 0xFF00_0000 | ((c & 15) * 17) | ((c >> 4 & 15) * 17) << 8 | ((c >> 8 & 15) * 17) << 16;
        }
        let c = self.cram[i] as u32;
        0xFF00_0000 | ((c & 3) * 85) | (((c >> 2) & 3) * 85) << 8 | (((c >> 4) & 3) * 85) << 16
    }

    fn render(&mut self, y: usize) {
        let border = 16 + (self.regs[7] & 15);
        let mut line = [border; W];
        if self.regs[1] & 0x40 != 0 {
            let mut prio = [false; W];
            let base = (self.regs[2] as usize & 0x0E) << 10;
            let hs = if self.regs[0] & 0x40 != 0 && y < 16 { 0 } else { self.regs[8] as usize };
            let (mut at, mut t, mut planes) = (usize::MAX, 0u16, 0u32);
            for (x, px) in line.iter_mut().enumerate() {
                let vs = if self.regs[0] & 0x80 != 0 && x >= 192 { 0 } else { self.vscroll as usize };
                let sx = (x + 256 - hs) & 255;
                if x & 7 == 0 || sx & 7 == 0 || at == usize::MAX {
                    let sy = (y + vs) % 224;
                    let e = base + (sy >> 3) * 64 + (sx >> 3) * 2;
                    if e != at {
                        at = e;
                        t = u16::from_le_bytes([self.vram[e & 0x3FFF], self.vram[(e + 1) & 0x3FFF]]);
                    }
                    let row = if t & 0x400 != 0 { 7 - (sy & 7) } else { sy & 7 };
                    let a = (t as usize & 0x1FF) * 32 + row * 4;
                    planes = u32::from_le_bytes([self.vram[a], self.vram[a + 1], self.vram[a + 2], self.vram[a + 3]]);
                }
                let bit = if t & 0x200 != 0 { sx & 7 } else { 7 - (sx & 7) };
                let p = planes >> bit;
                let c = (p & 1 | p >> 7 & 2 | p >> 14 & 4 | p >> 21 & 8) as u8;
                prio[x] = t & 0x1000 != 0 && c != 0;
                *px = c + if t & 0x800 != 0 { 16 } else { 0 };
            }
            self.sprites(y, &mut line, &prio);
            if self.regs[0] & 0x20 != 0 {
                line[..8].fill(border);
            }
        }
        let colors: [u32; 32] = std::array::from_fn(|i| self.color(i));
        let (out, src) = if !self.gg {
            (&mut self.frame[y * W..][..W], &line[..])
        } else if (GG_Y..GG_Y + GG_H).contains(&y) {
            (&mut self.frame[(y - GG_Y) * GG_W..][..GG_W], &line[GG_X..GG_X + GG_W])
        } else {
            return;
        };
        for (d, &c) in out.iter_mut().zip(src) {
            *d = colors[c as usize];
        }
    }

    fn pixel(&self, at: usize, bit: usize) -> u8 {
        (0..4).map(|p| ((self.vram[(at + p) & 0x3FFF] >> bit) & 1) << p).sum()
    }

    fn sprites(&mut self, y: usize, line: &mut [u8; W], prio: &[bool; W]) {
        let table = (self.regs[5] as usize & 0x7E) << 7;
        let patterns = (self.regs[6] as usize & 4) << 11;
        let tall = self.regs[1] & 2 != 0;
        let zoom = (self.regs[1] & 1) as usize;
        let h = (if tall { 16 } else { 8 }) << zoom;
        let mut taken = [false; W];
        let mut n = 0;
        for i in 0..64 {
            let sy = self.vram[table + i];
            if sy == 0xD0 {
                break;
            }
            let top = if sy >= 0xF0 { sy as i32 - 255 } else { sy as i32 + 1 };
            let dy = y as i32 - top;
            if dy < 0 || dy >= h {
                continue;
            }
            n += 1;
            if n > 8 {
                self.status |= 0x40;
                break;
            }
            let x0 = self.vram[table + 128 + i * 2] as i32 - if self.regs[0] & 8 != 0 { 8 } else { 0 };
            let mut tile = self.vram[table + 129 + i * 2] as usize;
            if tall {
                tile &= !1;
            }
            let at = patterns + tile * 32 + (dy as usize >> zoom) * 4;
            for px in 0..8usize << zoom {
                let x = x0 + px as i32;
                let c = self.pixel(at, 7 - (px >> zoom));
                if !(0..W as i32).contains(&x) || c == 0 {
                    continue;
                }
                let x = x as usize;
                if taken[x] {
                    self.status |= 0x20;
                    continue;
                }
                taken[x] = true;
                if !prio[x] {
                    line[x] = 16 + c;
                }
            }
        }
    }
}
