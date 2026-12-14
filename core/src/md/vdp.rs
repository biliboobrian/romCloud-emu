//! Vidéo de la Mega Drive (VDP) : mémoires (VRAM 64 Ko, CRAM 64 couleurs, VSRAM), ports de commande et
//! de données, DMA (du 68000, remplissage, copie), deux plans défilants, fenêtre, sprites en liste chaînée,
//! priorités, modes H32 / H40, 224 ou 240 lignes, interruptions H et V. Rendu ligne par ligne.
//! Pas encore : ombre et surbrillance, entrelacé.

pub const MAX_W: usize = 320;
pub const MAX_H: usize = 240;

#[derive(Clone)]
pub struct Vdp {
    pub vram: Vec<u8>,
    pub cram: [u16; 64],
    pub vsram: [u16; 40],
    pub regs: [u8; 24],
    code: u8,
    addr: u16,
    pending: bool,
    /// DMA de remplissage en attente de la donnée.
    fill_pending: bool,
    pub status_vint: bool,
    pub vblank: bool,
    pub hblank: bool,
    pub pal: bool,
    hint_counter: i32,
    pub frame: Vec<u32>,
    pub width: usize,
    pub height: usize,
    pub line: u16,
    /// Lecture : tampon de lecture anticipée.
    read_buffer: u16,
    sprite_overflow: bool,
    sprite_collision: bool,
}

/// Demande DMA du 68000 vers le VDP : (source en octets, nombre de mots).
#[derive(Clone)]
pub struct DmaRequest {
    pub source: u32,
    pub words: u32,
}

fn color(c: u16) -> u32 {
    let r = ((c >> 1) & 7) as u32 * 36;
    let g = ((c >> 5) & 7) as u32 * 36;
    let b = ((c >> 9) & 7) as u32 * 36;
    0xFF00_0000 | (b << 16) | (g << 8) | r
}

impl Vdp {
    pub fn new(pal: bool) -> Vdp {
        Vdp {
            vram: vec![0; 0x10000],
            cram: [0; 64],
            vsram: [0; 40],
            regs: [0; 24],
            code: 0,
            addr: 0,
            pending: false,
            fill_pending: false,
            status_vint: false,
            vblank: false,
            hblank: false,
            pal,
            hint_counter: 0,
            frame: vec![0xFF00_0000; MAX_W * MAX_H],
            width: 320,
            height: 224,
            line: 0,
            read_buffer: 0,
            sprite_overflow: false,
            sprite_collision: false,
        }
    }

    pub fn h40(&self) -> bool {
        self.regs[12] & 0x81 != 0
    }
    pub fn lines(&self) -> u16 {
        if self.pal && self.regs[1] & 0x08 != 0 {
            240
        } else {
            224
        }
    }
    fn autoinc(&self) -> u16 {
        self.regs[15] as u16
    }

    pub fn read_status(&mut self) -> u16 {
        self.pending = false;
        let v = 0x3400
            | 0x0200 // file d'attente vide
            | ((self.status_vint as u16) << 7)
            | ((self.sprite_overflow as u16) << 6)
            | ((self.sprite_collision as u16) << 5)
            | ((self.vblank as u16) << 3)
            | ((self.hblank as u16) << 2)
            | self.pal as u16;
        self.sprite_overflow = false;
        self.sprite_collision = false;
        v
    }

    /// Mot écrit au port de commande ; rend une demande de DMA du 68000 s'il en faut une.
    pub fn write_control(&mut self, w: u16) -> Option<DmaRequest> {
        if !self.pending && w & 0xC000 == 0x8000 {
            let r = ((w >> 8) & 0x1F) as usize;
            if r < 24 {
                self.regs[r] = w as u8;
            }
            return None;
        }
        if !self.pending {
            self.code = (self.code & 0x3C) | ((w >> 14) as u8 & 3);
            self.addr = (self.addr & 0xC000) | (w & 0x3FFF);
            self.pending = true;
            return None;
        }
        self.pending = false;
        self.addr = (self.addr & 0x3FFF) | ((w & 3) << 14);
        self.code = (self.code & 3) | (((w >> 2) & 0x3C) as u8);
        if self.code & 0x20 != 0 && self.regs[1] & 0x10 != 0 {
            match self.regs[23] >> 6 {
                0 | 1 => {
                    let source = (((self.regs[23] as u32 & 0x7F) << 16) | ((self.regs[22] as u32) << 8) | self.regs[21] as u32) << 1;
                    let len = ((self.regs[20] as u32) << 8) | self.regs[19] as u32;
                    return Some(DmaRequest { source, words: if len == 0 { 0x10000 } else { len } });
                }
                2 => self.fill_pending = true,
                _ => self.dma_copy(),
            }
        }
        None
    }

    /// Mot d'un DMA du 68000 vers la mémoire visée par la commande.
    pub fn dma_word(&mut self, w: u16) {
        self.write_target(w);
        self.addr = self.addr.wrapping_add(self.autoinc());
    }
    /// Fin d'un DMA : registres de source et de longueur mis à jour.
    pub fn dma_done(&mut self, words: u32) {
        let src = (((self.regs[22] as u32) << 8) | self.regs[21] as u32) + words;
        self.regs[21] = src as u8;
        self.regs[22] = (src >> 8) as u8;
        self.regs[19] = 0;
        self.regs[20] = 0;
    }

    fn dma_copy(&mut self) {
        let len = ((self.regs[20] as u32) << 8) | self.regs[19] as u32;
        let len = if len == 0 { 0x10000 } else { len };
        let mut src = ((self.regs[22] as u16) << 8) | self.regs[21] as u16;
        for _ in 0..len {
            let v = self.vram[src as usize];
            self.vram[self.addr as usize] = v;
            src = src.wrapping_add(1);
            self.addr = self.addr.wrapping_add(self.autoinc());
        }
        self.regs[19] = 0;
        self.regs[20] = 0;
    }

    fn write_target(&mut self, w: u16) {
        match self.code & 0x0F {
            0x01 => {
                let a = self.addr as usize;
                let (hi, lo) = if a & 1 != 0 { (w as u8, (w >> 8) as u8) } else { ((w >> 8) as u8, w as u8) };
                self.vram[a & 0xFFFE] = hi;
                self.vram[(a & 0xFFFE) | 1] = lo;
            }
            0x03 => self.cram[((self.addr >> 1) & 0x3F) as usize] = w & 0x0EEE,
            0x05 => {
                let i = ((self.addr >> 1) & 0x3F) as usize;
                if i < 40 {
                    self.vsram[i] = w & 0x07FF;
                }
            }
            _ => {}
        }
    }

    pub fn write_data(&mut self, w: u16) {
        self.pending = false;
        if self.fill_pending {
            self.fill_pending = false;
            let len = ((self.regs[20] as u32) << 8) | self.regs[19] as u32;
            let len = if len == 0 { 0x10000 } else { len };
            self.write_target(w);
            let fill = (w >> 8) as u8;
            for _ in 0..len {
                self.vram[(self.addr ^ 1) as usize] = fill;
                self.addr = self.addr.wrapping_add(self.autoinc());
            }
            self.regs[19] = 0;
            self.regs[20] = 0;
            return;
        }
        self.write_target(w);
        self.addr = self.addr.wrapping_add(self.autoinc());
    }

    pub fn read_data(&mut self) -> u16 {
        self.pending = false;
        let v = match self.code & 0x0F {
            0x00 => {
                let a = (self.addr & 0xFFFE) as usize;
                ((self.vram[a] as u16) << 8) | self.vram[a | 1] as u16
            }
            0x08 => self.cram[((self.addr >> 1) & 0x3F) as usize],
            0x04 => self.vsram.get(((self.addr >> 1) & 0x3F) as usize).copied().unwrap_or(0),
            _ => self.read_buffer,
        };
        self.read_buffer = v;
        self.addr = self.addr.wrapping_add(self.autoinc());
        v
    }

    pub fn hv_counter(&self, hpos: u16) -> u16 {
        let v = if self.line > 0xEA { self.line.wrapping_sub(6) } else { self.line };
        ((v & 0xFF) << 8) | (hpos & 0xFF)
    }

    // --- Rendu ---

    #[inline]
    fn word(&self, a: usize) -> u16 {
        ((self.vram[a & 0xFFFF] as u16) << 8) | self.vram[(a + 1) & 0xFFFF] as u16
    }

    /// Ligne visible `y` : rend aussi l'interruption H ; vrai si elle doit être levée.
    pub fn render_line(&mut self, y: usize) {
        let w = if self.h40() { 320 } else { 256 };
        self.width = w;
        self.height = self.lines() as usize;
        if y >= self.height {
            return;
        }
        let row = y * MAX_W;
        let bg = color(self.cram[(self.regs[7] & 0x3F) as usize]);
        if self.regs[1] & 0x40 == 0 {
            self.frame[row..row + w].fill(0xFF00_0000);
            return;
        }
        // Chaque plan : index CRAM (bits 0-5) et priorité (bit 6), 0 pour un point transparent.
        let mut plane_b = [0u8; MAX_W];
        let mut plane_a = [0u8; MAX_W];
        let mut sprites = [0u8; MAX_W];
        self.render_plane(y, w, false, &mut plane_b);
        self.render_plane(y, w, true, &mut plane_a);
        self.render_sprites(y, w, &mut sprites);
        let mut pal = [0u32; 64];
        for (p, c) in pal.iter_mut().zip(self.cram.iter()) {
            *p = color(*c);
        }
        let back = self.regs[7] & 0x3F;
        let out = &mut self.frame[row..row + w];
        for x in 0..w {
            let (s, a, b) = (sprites[x], plane_a[x], plane_b[x]);
            // Ordre, de l'avant vers l'arrière : sprite haut, A haut, B haut, sprite bas, A bas, B bas, fond.
            let low = if s != 0 {
                s
            } else if a != 0 {
                a
            } else if b != 0 {
                b
            } else {
                back
            };
            let c = if s & 0x40 != 0 {
                s
            } else if a & 0x40 != 0 {
                a
            } else if b & 0x40 != 0 {
                b
            } else {
                low
            };
            out[x] = pal[(c & 0x3F) as usize];
        }
    }

    fn plane_size(&self) -> (usize, usize) {
        let dim = |v: u8| match v & 3 {
            0 => 32,
            1 => 64,
            _ => 128,
        };
        (dim(self.regs[16]), dim(self.regs[16] >> 4))
    }

    /// Le point (x, y) est-il dans la fenêtre (qui remplace le plan A) ? Lignes couvertes (registre 18)
    /// ou colonnes couvertes (registre 17).
    fn in_window(&self, x: usize, y: usize) -> bool {
        let vp = (self.regs[18] & 0x1F) as usize * 8;
        let v_in = if self.regs[18] & 0x80 != 0 { y >= vp } else { y < vp };
        if v_in {
            return true;
        }
        let hp = (self.regs[17] & 0x1F) as usize * 16;
        if self.regs[17] & 0x80 != 0 {
            x >= hp
        } else {
            x < hp
        }
    }

    /// Rangée de huit points d'une tuile (quartets, le point de gauche en haut) et ses attributs
    /// (palette et priorité, à poser sur chaque point opaque).
    #[inline]
    fn tile_row(&self, entry: u16, py: usize) -> (u32, bool, u8) {
        let py = if entry & 0x1000 != 0 { 7 - py } else { py };
        let a = (entry & 0x7FF) as usize * 32 + py * 4;
        let row = u32::from_be_bytes([self.vram[a], self.vram[a + 1], self.vram[a + 2], self.vram[a + 3]]);
        (row, entry & 0x0800 != 0, ((entry >> 13) & 3) as u8 * 16 | (entry >> 15) as u8 * 0x40)
    }

    fn render_plane(&self, y: usize, w: usize, a: bool, out: &mut [u8; MAX_W]) {
        let (pw, ph) = self.plane_size();
        let base = if a { ((self.regs[2] as usize >> 3) & 7) << 13 } else { (self.regs[4] as usize & 7) << 13 };
        let hs_base = (self.regs[13] as usize & 0x3F) << 10;
        let hs_line = match self.regs[11] & 3 {
            0 => 0,
            2 => y & !7,
            3 => y,
            _ => y & 7,
        };
        let hscroll = self.word(hs_base + hs_line * 4 + if a { 0 } else { 2 }) & 0x3FF;
        let win_base = if self.h40() { (self.regs[3] as usize & 0x3E) << 10 } else { (self.regs[3] as usize & 0x3F) << 10 };
        let win_w = if self.h40() { 64 } else { 32 };
        // Par tronçons : la fenêtre et le défilement vertical ne changent que tous les seize points,
        // la tuile tous les huit points de son plan.
        let mut x = 0;
        while x < w {
            let (entry, px, py) = if a && self.in_window(x, y) {
                (self.word(win_base + ((y / 8) * win_w + x / 8) * 2), x % 8, y % 8)
            } else {
                let vs_index = if self.regs[11] & 4 != 0 { ((x / 16) * 2).min(38) } else { 0 } + if a { 0 } else { 1 };
                let vscroll = self.vsram[vs_index] as usize;
                let px = (x.wrapping_sub(hscroll as usize)) & (pw * 8 - 1);
                let py = (y + vscroll) & (ph * 8 - 1);
                (self.word(base + ((py / 8) * pw + px / 8) * 2), px % 8, py % 8)
            };
            let n = (8 - px).min(16 - x % 16).min(w - x);
            let (row, hflip, attr) = self.tile_row(entry, py);
            if row == 0 {
                out[x..x + n].fill(0);
            } else {
                for (i, o) in out[x..x + n].iter_mut().enumerate() {
                    let p = px + i;
                    let c = (row >> if hflip { p * 4 } else { 28 - p * 4 }) as u8 & 15;
                    *o = if c == 0 { 0 } else { attr | c };
                }
            }
            x += n;
        }
    }

    fn render_sprites(&mut self, y: usize, w: usize, out: &mut [u8; MAX_W]) {
        let base = if self.h40() { (self.regs[5] as usize & 0x7E) << 9 } else { (self.regs[5] as usize & 0x7F) << 9 };
        let (max_sprites, max_line) = if self.h40() { (80, 20) } else { (64, 16) };
        let mut link = 0usize;
        let mut count = 0;
        let mut on_line = 0;
        let mut masked = false;
        let mut any_on_line = false;
        for _ in 0..max_sprites {
            let s = base + link * 8;
            let sy = (self.word(s) & 0x3FF) as i32 - 128;
            let size = self.word(s + 2);
            let hcells = ((size >> 10) & 3) as usize + 1;
            let vcells = ((size >> 8) & 3) as usize + 1;
            let next = (size & 0x7F) as usize;
            let attr = self.word(s + 4);
            let sx_raw = (self.word(s + 6) & 0x1FF) as i32;
            let sx = sx_raw - 128;
            let yy = y as i32;
            if yy >= sy && yy < sy + vcells as i32 * 8 {
                on_line += 1;
                if on_line > max_line {
                    self.sprite_overflow = true;
                    break;
                }
                // Sprite en x = 0 : masque les sprites suivants sur la ligne.
                if sx_raw == 0 && any_on_line {
                    masked = true;
                }
                any_on_line = true;
                if !masked {
                    let mut row = (yy - sy) as usize;
                    if attr & 0x1000 != 0 {
                        row = vcells * 8 - 1 - row;
                    }
                    for col in 0..hcells * 8 {
                        let x = sx + col as i32;
                        if x < 0 || x >= w as i32 {
                            continue;
                        }
                        let c = if attr & 0x0800 != 0 { hcells * 8 - 1 - col } else { col };
                        let tile = (attr & 0x7FF) as usize + (c / 8) * vcells + row / 8;
                        let b = self.vram[(tile * 32 + (row % 8) * 4 + (c % 8) / 2) & 0xFFFF];
                        let p = if c % 2 == 0 { b >> 4 } else { b & 0x0F };
                        if p == 0 {
                            continue;
                        }
                        let x = x as usize;
                        if out[x] != 0 {
                            self.sprite_collision = true;
                            continue;
                        }
                        out[x] = (((attr >> 13) & 3) as u8) << 4 | p | (attr >> 15) as u8 * 0x40;
                    }
                }
            }
            count += 1;
            if next == 0 || count >= max_sprites {
                break;
            }
            link = next;
        }
    }

    /// Début de ligne : compteur de l'interruption H ; vrai si elle se déclenche.
    pub fn hint_tick(&mut self, y: usize) -> bool {
        if y >= self.lines() as usize {
            self.hint_counter = self.regs[10] as i32;
            return false;
        }
        self.hint_counter -= 1;
        if self.hint_counter < 0 {
            self.hint_counter = self.regs[10] as i32;
            return self.regs[0] & 0x10 != 0;
        }
        false
    }
}
