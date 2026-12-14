//! GPU : réception des commandes (GP0, GP1), état, durées de dessin, image affichée. Le dessin lui-même
//! est fait par `raster`.
use super::raster::VW;
use super::raster_thread::RasterThread;

pub struct Gpu {
    pub raster: RasterThread,
    /// Mots de la commande en cours de réception.
    cmd: Vec<u32>,
    need: usize,
    polyline: bool,
    /// Mots de données attendus (processeur → VRAM), lus restants (VRAM → processeur).
    upload: u32,
    read_left: u32,
    read: (u32, u32, u32, u32, u32),
    read_latch: u32,
    /// Image relue par le processeur (VRAM → processeur).
    read_buf: Vec<u16>,
    stat: u32,
    mask_bits: u32,
    e: [u32; 8],
    pub irq: bool,
    /// Désactivation des textures permise (GP1 09).
    allow_tex_off: bool,
    start: (u32, u32),
    pub x_range: (u32, u32),
    pub y_range: (u32, u32),
    /// Dessin fini à cet instant (cycles du processeur).
    pub busy: u64,
    pub field: u32,
    skip: i32,
    /// Couleurs de 15 bits → 0xAABBGGRR.
    rgb: Vec<u32>,
    /// Balayage : ligne en cours (pour le bit 31).
    pub line: u32,
    pub in_vblank: bool,
    /// Essais (PSX_PROF) : temps passé à dessiner, en nanosecondes, et commandes.
    pub prof: Option<(u64, u64)>,
}

/// Cycles du processeur → cycles vidéo (32.32).
pub const VIDEO_NTSC: u64 = (53_693_175u64 << 32) / 33_868_800;
pub const VIDEO_PAL: u64 = (53_203_425u64 << 32) / 33_868_800;

impl Gpu {
    pub fn new() -> Gpu {
        let mut g = Gpu {
            raster: RasterThread::new(),
            cmd: Vec::with_capacity(64),
            need: 0,
            polyline: false,
            upload: 0,
            read_left: 0,
            read: (0, 0, 0, 0, 0),
            read_latch: 0,
            read_buf: Vec::new(),
            stat: 0,
            mask_bits: 0,
            e: [0; 8],
            irq: false,
            allow_tex_off: false,
            start: (0, 0),
            x_range: (0x200, 0xC00),
            y_range: (0x10, 0x100),
            busy: 0,
            field: 0,
            skip: -1,
            rgb: (0..0x8000u32)
                .map(|c| {
                    let f = |s: u32| {
                        let k = c >> s & 31;
                        k << 3 | k >> 2
                    };
                    0xFF00_0000 | f(0) | f(5) << 8 | f(10) << 16
                })
                .collect(),
            line: 0,
            in_vblank: false,
            prof: std::env::var_os("PSX_PROF").map(|_| (0, 0)),
        };
        g.gp1(0, 0);
        g
    }

    pub fn pal(&self) -> bool {
        self.stat & (1 << 20) != 0
    }
    pub fn interlaced(&self) -> bool {
        self.stat & (1 << 22) != 0
    }
    /// Entrelacé en 480 lignes.
    fn interlaced480(&self) -> bool {
        self.stat & (1 << 22 | 1 << 19) == 1 << 22 | 1 << 19
    }
    /// Cycles vidéo par point.
    pub fn dot_div(&self) -> u32 {
        if self.stat & (1 << 16) != 0 {
            7
        } else {
            [10, 8, 5, 4][(self.stat >> 17 & 3) as usize]
        }
    }

    pub fn status(&self, now: u64) -> u32 {
        let idle = now >= self.busy;
        let mut s = self.stat & 0x7FFF_FFFF;
        let cmd_ready = idle && self.cmd.is_empty() && self.upload == 0 && self.read_left == 0;
        if cmd_ready {
            s |= 1 << 26;
        }
        if self.read_left > 0 {
            s |= 1 << 27;
        }
        // Prêt à recevoir un bloc : peu de retard sur le dessin.
        let dma_ready = self.read_left == 0 && now + 2000 >= self.busy;
        if dma_ready {
            s |= 1 << 28;
        }
        let req = match s >> 29 & 3 {
            0 => false,
            1 => now + 1000 >= self.busy,
            2 => dma_ready,
            _ => self.read_left > 0,
        };
        if req {
            s |= 1 << 25;
        }
        if self.irq {
            s |= 1 << 24;
        }
        s &= !(1 << 13);
        if !self.interlaced() || self.field == 0 {
            s |= 1 << 13;
        }
        let odd = if self.interlaced480() { self.field == 1 } else { self.line & 1 != 0 };
        if odd && !self.in_vblank {
            s |= 1 << 31;
        }
        s
    }

    pub fn dma_direction(&self) -> u32 {
        self.stat >> 29 & 3
    }

    fn charge(&mut self, now: u64, cycles: u64) {
        self.busy = self.busy.max(now) + cycles;
    }

    /// Parité des lignes à ne pas dessiner (entrelacé sans dessin dans la trame affichée).
    pub fn update_skip(&mut self) {
        let s = if self.interlaced480() && self.stat & (1 << 10) == 0 { (self.field ^ (self.start.1 & 1)) as i32 } else { -1 };
        if s != self.skip {
            self.skip = s;
            self.raster.set_skip(s);
        }
    }

    pub fn gp0(&mut self, v: u32, now: u64) {
        if self.upload > 0 {
            self.raster.upload(&[v]);
            self.upload -= 1;
            return;
        }
        if self.cmd.is_empty() {
            let op = v >> 24;
            self.polyline = false;
            self.need = match op {
                0x02 => 3,
                0x20..=0x3F => {
                    let n = if op & 8 != 0 { 4 } else { 3 };
                    let t = if op & 4 != 0 { n } else { 0 };
                    let s = if op & 16 != 0 { n - 1 } else { 0 };
                    1 + n + t + s
                }
                0x40..=0x5F => {
                    self.polyline = op & 8 != 0;
                    if op & 16 != 0 {
                        4
                    } else {
                        3
                    }
                }
                0x60..=0x7F => 2 + (op >> 2 & 1) as usize + (op >> 3 & 3 == 0) as usize,
                0x80..=0x9F => 4,
                0xA0..=0xDF => 3,
                _ => 1,
            };
            if op == 0 || op == 0x03 || (0x04..=0x1E).contains(&op) || op == 0xE0 || op >= 0xE7 {
                return;
            }
        }
        self.cmd.push(v);
        let n = self.cmd.len();
        if n < self.need {
            return;
        }
        if self.polyline {
            let shaded = self.cmd[0] & (1 << 28) != 0;
            // Fin de ligne brisée : 5xxx5xxx à la place d'un sommet (ou de sa couleur).
            let at_vertex = if shaded { n >= 4 && n % 2 == 1 } else { n > 3 };
            let end = at_vertex && v & 0xF000_F000 == 0x5000_5000;
            if !end {
                if n > 4096 {
                    self.cmd.clear();
                }
                return;
            }
            self.cmd.pop();
        }
        let cmd = std::mem::take(&mut self.cmd);
        let t = self.prof.map(|_| std::time::Instant::now());
        self.run(&cmd, now);
        if let (Some(p), Some(t)) = (&mut self.prof, t) {
            p.0 += t.elapsed().as_nanos() as u64;
            p.1 += 1;
        }
        self.cmd = cmd;
        self.cmd.clear();
    }

    /// Mots d'un bloc de DMA.
    pub fn gp0_block(&mut self, d: &[u32], now: u64) {
        let mut i = 0;
        while i < d.len() {
            if self.upload > 0 {
                let n = (self.upload as usize).min(d.len() - i);
                self.raster.upload(&d[i..i + n]);
                self.upload -= n as u32;
                i += n;
            } else {
                self.gp0(d[i], now);
                i += 1;
            }
        }
    }

    fn run(&mut self, w: &[u32], now: u64) {
        let op = w[0] >> 24;
        let xy = |v: u32| (((v << 21) as i32 >> 21) as i64, ((v << 5) as i32 >> 21) as i64);
        match op {
            0x01 => {}
            0x02 => {
                let n = ((w[2] & 0x3FF) as u64 + 15) * (w[2] >> 16 & 511) as u64;
                self.charge(now, 30 + n / 16);
                self.raster.exec(w);
            }
            0x1F => {
                self.irq = true;
                self.stat |= 1 << 24;
            }
            0x20..=0x3F => {
                let (shaded, textured) = (op & 16 != 0, op & 4 != 0);
                let stride = 1 + shaded as usize + textured as usize;
                let n = if op & 8 != 0 { 4 } else { 3 };
                let mut p = [(0i64, 0i64); 4];
                for (k, q) in p[..n].iter_mut().enumerate() {
                    *q = xy(w[1 + k * stride]);
                }
                let area = |a: (i64, i64), b: (i64, i64), c: (i64, i64)| ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).unsigned_abs() / 2;
                let mut px = area(p[0], p[1], p[2]);
                if n == 4 {
                    px += area(p[1], p[2], p[3]);
                }
                let clip = {
                    let (a, b) = (self.e[3], self.e[4]);
                    let w = (b & 1023).saturating_sub(a & 1023) as u64 + 1;
                    let h = (b >> 10 & 511).saturating_sub(a >> 10 & 511) as u64 + 1;
                    w * h * 2
                };
                px = px.min(clip);
                let semi = op & 2 != 0;
                let per2 = if textured { 2 } else { 1 } + semi as u64;
                let setup = [40, 250, 160, 320][(shaded as usize) | (textured as usize) << 1];
                self.charge(now, setup + px * per2 / 2);
                if textured {
                    let pg = w[1 + stride + 1] >> 16;
                    self.stat = self.stat & !0x1FF | pg & 0x1FF;
                    self.tex_off(pg);
                }
                self.raster.exec(w);
            }
            0x40..=0x5F => {
                self.charge(now, 40 + w.len() as u64 * 60);
                self.raster.exec(w);
            }
            0x60..=0x7F => {
                let textured = op & 4 != 0;
                let px = match op >> 3 & 3 {
                    0 => {
                        let v = w[2 + textured as usize];
                        (v & 1023) as u64 * (v >> 16 & 511) as u64
                    }
                    1 => 1,
                    2 => 64,
                    _ => 256,
                };
                let per2 = 1 + textured as u64 + (op & 2 != 0) as u64;
                self.charge(now, 16 + px.min(320 * 256 * 2) * per2 / 2);
                self.raster.exec(w);
            }
            0x80..=0x9F => {
                let n = (((w[3] & 0xFFFF).wrapping_sub(1) & 1023) + 1) as u64 * (((w[3] >> 16).wrapping_sub(1) & 511) + 1) as u64;
                self.charge(now, 60 + n * 2);
                self.raster.exec(w);
            }
            0xA0..=0xBF => {
                let n = (((w[2] & 0xFFFF).wrapping_sub(1) & 1023) + 1) * (((w[2] >> 16).wrapping_sub(1) & 511) + 1);
                self.upload = n.div_ceil(2);
                self.raster.exec(w);
            }
            0xC0..=0xDF => {
                let (ww, h) = (((w[2] & 0xFFFF).wrapping_sub(1) & 1023) + 1, ((w[2] >> 16).wrapping_sub(1) & 511) + 1);
                self.read = (w[1] & 1023, w[1] >> 16 & 511, ww, h, 0);
                self.read_left = (ww * h).div_ceil(2);
                let r = self.raster.sync_rect(w[1] & 1023, w[1] >> 16 & 511, ww, h);
                self.read_buf.clear();
                for i in 0..ww * h {
                    self.read_buf.push(r.vram[(((((w[1] >> 16) + i / ww) & 511) << 10) | ((w[1] + i % ww) & 1023)) as usize]);
                }
            }
            0xE1..=0xE6 => {
                self.e[(op & 7) as usize] = w[0] & 0xFF_FFFF;
                match op {
                    0xE1 => {
                        self.stat = self.stat & !0x7FF | w[0] & 0x7FF;
                        self.tex_off(w[0]);
                        self.update_skip();
                    }
                    0xE6 => {
                        self.mask_bits = w[0] & 3;
                        self.stat = self.stat & !0x1800 | (w[0] & 3) << 11;
                    }
                    _ => {}
                }
                self.raster.exec(w);
            }
            _ => {}
        }
    }

    fn tex_off(&mut self, page: u32) {
        self.stat &= !0x8000;
        if self.allow_tex_off {
            self.stat |= (page & 0x800) << 4;
        }
    }

    pub fn gp1(&mut self, v: u32, _now: u64) {
        let op = v >> 24 & 0x3F;
        match op {
            0 => {
                self.cmd.clear();
                self.upload = 0;
                self.read_left = 0;
                self.irq = false;
                self.stat = 0x1480_2000;
                self.start = (0, 0);
                self.x_range = (0x200, 0xC00);
                self.y_range = (0x10, 0x100);
                self.busy = 0;
                for op in 0xE1..=0xE6u32 {
                    self.run(&[op << 24], 0);
                }
                self.gp1(8 << 24, 0);
                self.gp1(4 << 24, 0);
                self.gp1(3 << 24 | 1, 0);
            }
            1 => {
                self.cmd.clear();
                self.upload = 0;
                self.busy = 0;
            }
            2 => self.irq = false,
            3 => self.stat = self.stat & !(1 << 23) | (v & 1) << 23,
            4 => {
                self.stat = self.stat & !(3 << 29) | (v & 3) << 29;
            }
            5 => {
                self.start = (v & 1023, v >> 10 & 511);
                self.update_skip();
            }
            6 => self.x_range = (v & 0xFFF, v >> 12 & 0xFFF),
            7 => self.y_range = (v & 0x3FF, v >> 10 & 0x3FF),
            8 => {
                self.stat = self.stat & !0x7F_4000 | (v & 0x3F) << 17 | (v & 0x40) << 10 | (v & 0x80) << 7;
                self.update_skip();
            }
            9 => self.allow_tex_off = v & 1 != 0,
            0x10..=0x1F => {
                self.read_latch = match v & 7 {
                    2 => self.e[2] & 0xF_FFFF,
                    3 => self.e[3] & 0x7_FFFF,
                    4 => self.e[4] & 0x7_FFFF,
                    5 => self.e[5] & 0x3F_FFFF,
                    7 => 2,
                    _ => self.read_latch,
                };
            }
            _ => {}
        }
    }

    pub fn read(&mut self) -> u32 {
        if self.read_left == 0 {
            return self.read_latch;
        }
        let at = self.read.4;
        let px = |i: u32| self.read_buf.get(i as usize).copied().unwrap_or(0) as u32;
        self.read_latch = px(at) | px(at + 1) << 16;
        self.read.4 += 2;
        self.read_left -= 1;
        self.read_latch
    }

    /// Taille de l'image affichée.
    pub fn display_size(&self) -> (usize, usize) {
        let hres = if self.stat & (1 << 16) != 0 { 368 } else { [256, 320, 512, 640][(self.stat >> 17 & 3) as usize] };
        let span = self.x_range.1.saturating_sub(self.x_range.0) / self.dot_div();
        let w = ((span + 2) & !3).min(hres + 32);
        let lines = self.y_range.1.saturating_sub(self.y_range.0).min(if self.pal() { 288 } else { 240 });
        let h = if self.interlaced480() { lines * 2 } else { lines };
        if w < 16 || h < 16 {
            return (hres as usize, if self.interlaced480() { 480 } else { 240 });
        }
        (w as usize, h as usize)
    }

    /// Image affichée (0xAABBGGRR).
    pub fn scan_out(&mut self, out: &mut Vec<u32>) -> (usize, usize) {
        let (w, h) = self.display_size();
        if self.raster.is_gpu() {
            // Image faite (et gardée, s'il y a un affichage) sur le processeur graphique.
            let mode = if self.stat & (1 << 23) != 0 { 2 } else { self.stat >> 21 & 1 };
            return self.raster.present(mode, self.start, w, h, out);
        }
        out.clear();
        if self.stat & (1 << 23) != 0 {
            out.resize(w * h, 0xFF00_0000);
            return (w, h);
        }
        out.reserve(w * h);
        let (stat, start) = (self.stat, self.start);
        let r = self.raster.sync();
        let v = &r.vram;
        for y in 0..h {
            let row = ((start.1 as usize + y) & 511) << 10;
            let x0 = start.0 as usize;
            if stat & (1 << 21) != 0 {
                for x in 0..w {
                    let b = x * 3;
                    let byte = |k: usize| {
                        let i = x0 * 2 + b + k;
                        (v[row | (i >> 1) & 1023] >> ((i & 1) * 8)) as u32 & 255
                    };
                    out.push(0xFF00_0000 | byte(0) | byte(1) << 8 | byte(2) << 16);
                }
            } else {
                // Morceaux de ligne contigus (la VRAM boucle à 1024).
                let a = w.min(VW - x0);
                out.extend(v[row | x0..(row | x0) + a].iter().map(|&c| self.rgb[c as usize & 0x7FFF]));
                out.extend(v[row..row + (w - a)].iter().map(|&c| self.rgb[c as usize & 0x7FFF]));
            }
        }
        (w, h)
    }
}
