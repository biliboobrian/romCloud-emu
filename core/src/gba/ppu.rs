//! Image : fonds (modes 0 à 5), objets, fenêtres, mosaïque, mélanges. Une ligne se dessine par morceaux :
//! les registres écrits pendant l'affichage valent pour la suite de la ligne.
pub const W: usize = 240;
pub const H: usize = 160;
/// Pixel transparent.
const CLEAR: u16 = 0x8000;

const O_SEMI: u8 = 4;
const O_OPAQUE: u8 = 8;

pub struct Ppu {
    pub dispcnt: u16,
    /// Fonds demandés aux deux lignes précédentes : un fond allumé ne paraît qu'après trois lignes.
    latch: [u16; 3],
    pub greenswap: u16,
    pub bgcnt: [u16; 4],
    pub hofs: [u16; 4],
    pub vofs: [u16; 4],
    pub mat: [[i16; 4]; 2],
    pub refp: [[u32; 2]; 2],
    cur: [[i32; 2]; 2],
    pub winh: [u16; 2],
    pub winv: [u16; 2],
    pub winin: u16,
    pub winout: u16,
    win_v: [bool; 2],
    pub mosaic: u16,
    pub bldcnt: u16,
    pub bldalpha: u16,
    pub bldy: u16,
    pub pal: [u16; 512],
    pub oam: [u16; 512],
    line: usize,
    drawn: usize,
    bg: [[u16; W]; 4],
    obj: [u16; W],
    obj_at: [u8; W],
    obj_win: [bool; W],
    /// Priorités présentes et objets semi-transparents ou fenêtres de la ligne.
    obj_prio: u8,
    obj_semi: bool,
    /// Ligne des objets suivante (calculée une ligne à l'avance).
    next_obj: ([u16; W], [u8; W], [bool; W], u8, bool),
    out: [u16; W],
    pub frame: Vec<u32>,
    rgb: Vec<u32>,
}

fn rd16(v: &[u8], a: usize) -> u16 {
    u16::from_le_bytes([v[a], v[a + 1]])
}

impl Ppu {
    pub fn new() -> Ppu {
        let rgb = (0..0x10000u32)
            .map(|c| {
                let k = |s: u32| {
                    let v = c >> s & 31;
                    v << 3 | v >> 2
                };
                0xFF00_0000 | k(10) << 16 | k(5) << 8 | k(0)
            })
            .collect();
        Ppu {
            dispcnt: 0x80,
            latch: [0; 3],
            greenswap: 0,
            bgcnt: [0; 4],
            hofs: [0; 4],
            vofs: [0; 4],
            mat: [[0x100, 0, 0, 0x100]; 2],
            refp: [[0; 2]; 2],
            cur: [[0; 2]; 2],
            winh: [0; 2],
            winv: [0; 2],
            winin: 0,
            winout: 0,
            win_v: [false; 2],
            mosaic: 0,
            bldcnt: 0,
            bldalpha: 0,
            bldy: 0,
            pal: [0; 512],
            oam: [0; 512],
            line: H,
            drawn: W,
            bg: [[CLEAR; W]; 4],
            obj: [CLEAR; W],
            obj_at: [0; W],
            obj_win: [false; W],
            obj_prio: 0,
            obj_semi: false,
            next_obj: ([CLEAR; W], [0; W], [false; W], 0, false),
            out: [0; W],
            frame: vec![0xFF00_0000; W * H],
            rgb,
        }
    }

    /// Point de référence réécrit : repris à la prochaine ligne dessinée.
    pub fn set_ref(&mut self, bg: usize, k: usize, v: u32) {
        self.refp[bg][k] = v;
        self.cur[bg][k] = (v << 4) as i32 >> 4;
    }

    /// Début d'une ligne (0 à 227).
    pub fn start_line(&mut self, line: usize) {
        for i in 0..2 {
            let (top, bottom) = ((self.winv[i] >> 8) as usize, (self.winv[i] & 0xFF) as usize);
            if line == top {
                self.win_v[i] = true;
            }
            if line == bottom {
                self.win_v[i] = false;
            }
        }
        if line == 0 {
            for b in 0..2 {
                for k in 0..2 {
                    self.cur[b][k] = (self.refp[b][k] << 4) as i32 >> 4;
                }
            }
        }
        self.latch = [self.latch[1], self.latch[2], self.dispcnt];
        self.line = line;
        self.drawn = if line < H { 0 } else { W };
        if line < H {
            let n = &self.next_obj;
            (self.obj, self.obj_at, self.obj_win, self.obj_prio, self.obj_semi) = *n;
        }
    }

    /// Dessine jusqu'au pixel `x` (exclu).
    pub fn draw_to(&mut self, x: usize, vram: &[u8]) {
        let x = x.min(W);
        if self.drawn >= x {
            return;
        }
        let x0 = self.drawn;
        self.drawn = x;
        self.segment(x0, x, vram);
    }
    /// Fin de l'affichage d'une ligne.
    pub fn end_line(&mut self, vram: &[u8]) {
        if self.line >= H {
            return;
        }
        self.draw_to(W, vram);
        let enabled = self.dispcnt & self.latch[0];
        let mode = self.dispcnt & 7;
        for b in 0..2 {
            if mode != 0 && enabled >> (10 + b) & 1 != 0 {
                self.cur[b][0] = self.cur[b][0].wrapping_add(self.mat[b][1] as i32);
                self.cur[b][1] = self.cur[b][1].wrapping_add(self.mat[b][3] as i32);
            }
        }
        if self.greenswap & 1 != 0 {
            for p in self.out.chunks_exact_mut(2) {
                let (a, b) = (p[0], p[1]);
                p[0] = a & !0x3E0 | b & 0x3E0;
                p[1] = b & !0x3E0 | a & 0x3E0;
            }
        }
        let row = &mut self.frame[self.line * W..(self.line + 1) * W];
        for (d, &c) in row.iter_mut().zip(&self.out) {
            *d = self.rgb[c as usize];
        }
    }

    fn segment(&mut self, x0: usize, x1: usize, vram: &[u8]) {
        if self.dispcnt & 0x80 != 0 {
            self.out[x0..x1].fill(0x7FFF);
            return;
        }
        let mode = self.dispcnt & 7;
        let mut on = self.dispcnt & self.latch[0] >> 8 << 8;
        on &= match mode {
            0 => 0x0F00,
            1 => 0x0700,
            2 => 0x0C00,
            3..=5 => 0x0400,
            _ => 0,
        };
        for b in 0..4 {
            if on >> (8 + b) & 1 == 0 {
                continue;
            }
            match (mode, b) {
                (0, _) | (1, 0 | 1) => self.text(b, x0, x1, vram),
                (1 | 2, _) => self.affine(b, x0, x1, vram),
                _ => self.bitmap(mode, x0, x1, vram),
            }
            let mh = (self.mosaic & 15) as usize + 1;
            if self.bgcnt[b] & 0x40 != 0 && mh > 1 {
                for x in x0..x1 {
                    self.bg[b][x] = self.bg[b][x - x % mh];
                }
            }
        }
        self.compose((on >> 8) as u8, x0, x1);
    }

    /// Ligne du fond après la mosaïque.
    fn mos_line(&self, b: usize) -> usize {
        if self.bgcnt[b] & 0x40 != 0 {
            let m = (self.mosaic >> 4 & 15) as usize + 1;
            self.line - self.line % m
        } else {
            self.line
        }
    }

    fn text(&mut self, b: usize, x0: usize, x1: usize, vram: &[u8]) {
        let cnt = self.bgcnt[b];
        let y = (self.mos_line(b) + self.vofs[b] as usize) & 511;
        let chars = (cnt as usize >> 2 & 3) * 0x4000;
        let size = cnt >> 14;
        let mut map = (cnt as usize >> 8 & 31) * 0x800 + (y >> 3 & 31) * 64;
        if y & 256 != 0 {
            map += match size {
                2 => 0x800,
                3 => 0x1000,
                _ => 0,
            };
        }
        let wide = size & 1 != 0;
        let eight = cnt & 0x80 != 0;
        let out = &mut self.bg[b];
        let mut x = x0;
        while x < x1 {
            let xx = (x + self.hofs[b] as usize) & 511;
            let e = map + (xx >> 3 & 31) * 2 + if wide && xx & 256 != 0 { 0x800 } else { 0 };
            let e = if e + 1 < 0x1_0000 { rd16(vram, e) } else { 0 };
            let fine = xx & 7;
            let n = (8 - fine).min(x1 - x);
            let row = if e & 0x800 != 0 { 7 - (y & 7) } else { y & 7 };
            let flip = e & 0x400 != 0;
            let dst = &mut out[x..x + n];
            if eight {
                let a = chars + (e as usize & 0x3FF) * 64 + row * 8;
                if a + 8 > 0x1_0000 {
                    dst.fill(CLEAR);
                } else {
                    let mut d = u64::from_le_bytes(vram[a..a + 8].try_into().unwrap());
                    if flip {
                        d = d.swap_bytes();
                    }
                    d >>= fine * 8;
                    for p in dst {
                        let i = (d & 0xFF) as usize;
                        *p = if i == 0 { CLEAR } else { self.pal[i] & 0x7FFF };
                        d >>= 8;
                    }
                }
            } else {
                let a = chars + (e as usize & 0x3FF) * 32 + row * 4;
                let d = if a + 4 > 0x1_0000 { 0 } else { u32::from_le_bytes(vram[a..a + 4].try_into().unwrap()) };
                if d == 0 {
                    dst.fill(CLEAR);
                } else {
                    let bank = (e >> 12) as usize * 16;
                    let pal: &[u16; 16] = self.pal[bank..bank + 16].try_into().unwrap();
                    let mut d = if flip {
                        let s = d.swap_bytes();
                        s >> 4 & 0x0F0F_0F0F | s << 4 & 0xF0F0_F0F0
                    } else {
                        d
                    } as u64;
                    d >>= fine * 4;
                    for p in dst {
                        let i = (d & 15) as usize;
                        *p = if i == 0 { CLEAR } else { pal[i] & 0x7FFF };
                        d >>= 4;
                    }
                }
            }
            x += n;
        }
    }

    /// Position dans la texture du pixel 0 de la ligne et pas, fond 2 ou 3.
    fn origin(&self, b: usize) -> (i32, i32, i32, i32) {
        let k = b - 2;
        let m = self.mat[k];
        let back = (self.line - self.mos_line(b)) as i32;
        let x = self.cur[k][0].wrapping_sub(back * m[1] as i32);
        let y = self.cur[k][1].wrapping_sub(back * m[3] as i32);
        (x, y, m[0] as i32, m[2] as i32)
    }

    fn affine(&mut self, b: usize, x0: usize, x1: usize, vram: &[u8]) {
        let cnt = self.bgcnt[b];
        let (x, y, dx, dy) = self.origin(b);
        let size = 128i32 << (cnt >> 14);
        let chars = (cnt as usize >> 2 & 3) * 0x4000;
        let map = (cnt as usize >> 8 & 31) * 0x800;
        let wrap = cnt & 0x2000 != 0;
        let row = (size >> 3) as usize;
        for px in x0..x1 {
            let mut tx = x.wrapping_add(dx * px as i32) >> 8;
            let mut ty = y.wrapping_add(dy * px as i32) >> 8;
            if (tx | ty) & !(size - 1) != 0 {
                if !wrap {
                    self.bg[b][px] = CLEAR;
                    continue;
                }
                tx &= size - 1;
                ty &= size - 1;
            }
            let (tx, ty) = (tx as usize, ty as usize);
            let e = map + (ty >> 3) * row + (tx >> 3);
            let t = if e < 0x1_0000 { vram[e] as usize } else { 0 };
            let a = chars + t * 64 + (ty & 7) * 8 + (tx & 7);
            let i = if a < 0x1_0000 { vram[a] as usize } else { 0 };
            self.bg[b][px] = if i == 0 { CLEAR } else { self.pal[i] & 0x7FFF };
        }
    }

    fn bitmap(&mut self, mode: u16, x0: usize, x1: usize, vram: &[u8]) {
        let (x, y, dx, dy) = self.origin(2);
        let (w, h) = if mode == 5 { (160, 128) } else { (240, 160) };
        let page = if mode != 3 && self.dispcnt & 0x10 != 0 { 0xA000 } else { 0 };
        for px in x0..x1 {
            let tx = x.wrapping_add(dx * px as i32) >> 8;
            let ty = y.wrapping_add(dy * px as i32) >> 8;
            self.bg[2][px] = if tx < 0 || ty < 0 || tx >= w || ty >= h {
                CLEAR
            } else {
                let i = (ty * w + tx) as usize;
                if mode == 4 {
                    match vram[page + i] {
                        0 => CLEAR,
                        p => self.pal[p as usize] & 0x7FFF,
                    }
                } else {
                    rd16(vram, page + i * 2) & 0x7FFF
                }
            };
        }
    }

    /// Objets de la ligne suivante.
    pub fn objects(&mut self, line: usize, vram: &[u8]) {
        let (col, at, win, prio_set, semi_set) = &mut self.next_obj;
        col.fill(CLEAR);
        at.fill(3);
        win.fill(false);
        *prio_set = 0;
        *semi_set = false;
        if self.dispcnt & 0x1000 == 0 || self.dispcnt & 0x80 != 0 {
            return;
        }
        let mut budget: i32 = if self.dispcnt & 0x20 != 0 { 954 } else { 1210 };
        let one_dim = self.dispcnt & 0x40 != 0;
        let bitmap = self.dispcnt & 7 >= 3;
        let mh = (self.mosaic >> 8 & 15) as i32 + 1;
        let mv = (self.mosaic >> 12 & 15) as i32 + 1;
        for n in 0..128 {
            let [a0, a1, a2] = [0, 1, 2].map(|k| self.oam[n * 4 + k]);
            let aff = a0 & 0x100 != 0;
            if !aff && a0 & 0x200 != 0 {
                continue;
            }
            let shape = (a0 >> 14) as usize;
            let kind = a0 >> 10 & 3;
            if shape == 3 || kind == 3 {
                continue;
            }
            let s = (a1 >> 14) as usize;
            let (w, h) = [[(8, 8), (16, 16), (32, 32), (64, 64)], [(16, 8), (32, 8), (32, 16), (64, 32)], [(8, 16), (8, 32), (16, 32), (32, 64)]][shape][s];
            let double = aff && a0 & 0x200 != 0;
            let (bw, bh) = if double { (w * 2, h * 2) } else { (w, h) };
            let mut dy = (line as i32 - (a0 & 0xFF) as i32) & 0xFF;
            if dy >= bh {
                continue;
            }
            let mut sx = (a1 & 0x1FF) as i32;
            if sx >= 240 {
                sx -= 512;
            }
            budget -= if aff { 10 + 2 * bw } else { bw };
            if budget < 0 {
                break;
            }
            if sx + bw <= 0 {
                continue;
            }
            let mosaic = a0 & 0x1000 != 0;
            if mosaic {
                dy = (dy - line as i32 % mv).max(0);
            }
            let eight = a0 & 0x2000 != 0;
            let tile = (a2 & 0x3FF) as usize;
            if bitmap && tile < 512 {
                continue;
            }
            let prio = (a2 >> 10 & 3) as u8;
            let bank = if eight { 256 } else { 256 + (a2 >> 12) as usize * 16 };
            // Texel (tx, ty) : adresse de la ligne de tuile.
            let texel = |tx: i32, ty: i32| -> usize {
                let (tx, ty) = (tx as usize, ty as usize);
                let step = if eight { 2 } else { 1 };
                let t = if one_dim {
                    tile + (ty >> 3) * (w as usize >> 3) * step + (tx >> 3) * step
                } else {
                    let t = if eight { tile & !1 } else { tile };
                    (t & !31) + (ty >> 3) * 32 + ((t & 31) + (tx >> 3) * step & 31)
                };
                let a = 0x1_0000 + (t & 0x3FF) * 32;
                if eight {
                    let a = a + (ty & 7) * 8 + (tx & 7);
                    if a < 0x1_8000 {
                        vram[a] as usize
                    } else {
                        0
                    }
                } else {
                    let d = vram[a + (ty & 7) * 4 + (tx & 7) / 2];
                    (if tx & 1 != 0 { d >> 4 } else { d & 15 }) as usize
                }
            };
            let mut put = |x: usize, i: usize| {
                if kind == 2 {
                    if i != 0 {
                        win[x] = true;
                        *semi_set = true;
                    }
                    return;
                }
                let cur = at[x];
                if prio < cur & 3 || cur & O_OPAQUE == 0 {
                    if i != 0 {
                        col[x] = self.pal[bank + i] & 0x7FFF;
                        at[x] = prio | O_OPAQUE | if kind == 1 { O_SEMI } else { 0 };
                        *prio_set |= 1 << prio;
                        *semi_set |= kind == 1;
                    } else if cur & O_OPAQUE != 0 {
                        // Le pixel transparent d'un objet plus prioritaire garde la couleur, pas sa priorité.
                        at[x] = cur & !3 | prio;
                        *prio_set |= 1 << prio;
                    }
                }
            };
            let first = (-sx).max(0);
            let last = bw.min(240 - sx);
            if aff {
                let g = (a1 >> 9 & 31) as usize * 16;
                let m: [i32; 4] = std::array::from_fn(|k| self.oam[g + 3 + k * 4] as i16 as i32);
                let y = dy - bh / 2;
                for px in first..last {
                    let p = if mosaic { (px - (sx + px) % mh).max(0) } else { px };
                    let x = p - bw / 2;
                    let tx = (m[0] * x + m[1] * y >> 8) + w / 2;
                    let ty = (m[2] * x + m[3] * y >> 8) + h / 2;
                    let i = if tx >= 0 && tx < w && ty >= 0 && ty < h { texel(tx, ty) } else { 0 };
                    if tx >= 0 && tx < w && ty >= 0 && ty < h {
                        put((sx + px) as usize, i);
                    }
                }
            } else {
                let ty = if a1 & 0x2000 != 0 { h - 1 - dy } else { dy };
                let flip = a1 & 0x1000 != 0;
                for px in first..last {
                    let p = if mosaic { (px - (sx + px) % mh).max(0) } else { px };
                    let tx = if flip { w - 1 - p } else { p };
                    put((sx + px) as usize, texel(tx, ty));
                }
            }
        }
    }

    fn compose(&mut self, bgs: u8, x0: usize, x1: usize) {
        let mut order = [0usize; 4];
        let mut n = 0;
        for p in 0..4 {
            for b in 0..4 {
                if bgs >> b & 1 != 0 && self.bgcnt[b] & 3 == p {
                    order[n] = b;
                    n += 1;
                }
            }
        }
        let order = &order[..n];
        let objs = self.dispcnt & 0x1000 != 0;
        let windows = self.dispcnt >> 13 & 7;
        let mut mask = [0x3Fu8; W];
        if windows != 0 {
            let out = self.winout as u8 & 0x3F;
            mask[x0..x1].fill(out);
            if windows & 4 != 0 && objs {
                let o = (self.winout >> 8) as u8 & 0x3F;
                for x in x0..x1 {
                    if self.obj_win[x] {
                        mask[x] = o;
                    }
                }
            }
            for i in [1, 0] {
                if windows >> i & 1 == 0 || !self.win_v[i] {
                    continue;
                }
                let v = (self.winin >> (8 * i)) as u8 & 0x3F;
                let (l, r) = ((self.winh[i] >> 8) as usize, (self.winh[i] & 0xFF) as usize);
                let mut fill = |a: usize, b: usize| {
                    let (a, b) = (a.max(x0), b.min(x1));
                    if a < b {
                        mask[a..b].fill(v);
                    }
                };
                if l <= r {
                    fill(l, r);
                } else {
                    fill(l, W);
                    fill(0, r);
                }
            }
        }
        let mode = self.bldcnt >> 6 & 3;
        let backdrop = self.pal[0] & 0x7FFF;
        let semi = objs && self.obj_semi;
        let obj_prio = if objs { self.obj_prio } else { 0 };
        if mode == 0 && !semi {
            // Sans mélange : du fond vers l'avant.
            self.out[x0..x1].fill(backdrop);
            let mut i = n;
            for p in (0..4u16).rev() {
                while i > 0 && self.bgcnt[order[i - 1]] & 3 == p {
                    i -= 1;
                    let b = order[i];
                    let src = &self.bg[b][x0..x1];
                    if windows == 0 {
                        for (d, &c) in self.out[x0..x1].iter_mut().zip(src) {
                            *d = if c & CLEAR == 0 { c } else { *d };
                        }
                    } else {
                        for ((d, &c), &m) in self.out[x0..x1].iter_mut().zip(src).zip(&mask[x0..x1]) {
                            if c & CLEAR == 0 && m >> b & 1 != 0 {
                                *d = c;
                            }
                        }
                    }
                }
                if obj_prio >> p & 1 != 0 {
                    for x in x0..x1 {
                        if self.obj_at[x] & (3 | O_OPAQUE) == p as u8 | O_OPAQUE && mask[x] & 0x10 != 0 {
                            self.out[x] = self.obj[x];
                        }
                    }
                }
            }
            return;
        }
        let (t1, t2) = (self.bldcnt & 0x3F, self.bldcnt >> 8 & 0x3F);
        let eva = (self.bldalpha & 31).min(16) as u32;
        let evb = (self.bldalpha >> 8 & 31).min(16) as u32;
        let evy = (self.bldy & 31).min(16) as u32;
        for x in x0..x1 {
            let m = mask[x];
            let at = if m & 0x10 != 0 && objs { self.obj_at[x] } else { 0 };
            let mut obj = if at & O_OPAQUE != 0 { at & 3 } else { 4 };
            // Deux premiers pixels : (couleur, plan).
            let mut top = (backdrop, 5u32);
            let mut second = (backdrop, 5u32);
            let mut found = 0;
            for k in 0..=n {
                if k < n {
                    let b = order[k];
                    if obj as u16 <= self.bgcnt[b] & 3 {
                        let o = (self.obj[x], 4);
                        obj = 4;
                        if found == 0 {
                            top = o;
                            found = 1;
                        } else {
                            second = o;
                            found = 2;
                            break;
                        }
                    }
                    let c = self.bg[b][x];
                    if c & CLEAR == 0 && m >> b & 1 != 0 {
                        if found == 0 {
                            top = (c, b as u32);
                            found = 1;
                        } else {
                            second = (c, b as u32);
                            found = 2;
                            break;
                        }
                    }
                } else if obj < 4 {
                    let o = (self.obj[x], 4);
                    if found == 0 {
                        top = o;
                    } else {
                        second = o;
                    }
                    found += 1;
                }
            }
            let _ = found;
            let is_semi = top.1 == 4 && at & O_SEMI != 0;
            let over = t2 >> second.1 & 1 != 0;
            let same = top.1 == 5;
            self.out[x] = if is_semi && over {
                blend(top.0, second.0, eva, evb)
            } else if m & 0x20 == 0 || t1 >> top.1 & 1 == 0 {
                top.0
            } else {
                match mode {
                    1 if over && !same => blend(top.0, second.0, eva, evb),
                    2 => brighten(top.0, evy),
                    3 => darken(top.0, evy),
                    _ => top.0,
                }
            };
        }
    }
}

fn blend(a: u16, b: u16, eva: u32, evb: u32) -> u16 {
    let k = |s: u32| (((a as u32 >> s & 31) * eva + (b as u32 >> s & 31) * evb + 8 >> 4).min(31)) << s;
    (k(0) | k(5) | k(10)) as u16
}
fn brighten(a: u16, e: u32) -> u16 {
    let k = |s: u32| {
        let v = a as u32 >> s & 31;
        (v + ((31 - v) * e + 8 >> 4)) << s
    };
    (k(0) | k(5) | k(10)) as u16
}
fn darken(a: u16, e: u32) -> u16 {
    let k = |s: u32| {
        let v = a as u32 >> s & 31;
        (v - (v * e + 7 >> 4)) << s
    };
    (k(0) | k(5) | k(10)) as u16
}
