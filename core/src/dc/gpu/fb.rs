//! Images dessinées par le processeur graphique et pas (encore) en mémoire vidéo : celle-ci ne les reçoit que
//! si la console, une texture ou l'affichage la lit là. Une écriture de la console dans l'une d'elles la ramène
//! d'abord ; l'image n'est alors plus montrée, la mémoire vidéo fait foi.
use std::sync::Arc;

use super::super::pvr::{map32, Pvr, Target};
use super::super::render::pack16;
use super::super::tex::{extent, Tex, PAGE, VRAM};
use super::{Show, Take};

const UNREAD: u8 = 1;
const THERE: u8 = 2;

pub struct Fb {
    pub id: u64,
    t: Target,
    /// Scène : pixels. Sortie : lignes et colonnes écrites (bornes exclues).
    w: usize,
    h: usize,
    x: (usize, usize),
    y: (usize, usize),
    size: usize,
    /// Zone 64 bits (texture) ou 32 bits.
    texture: bool,
    base: usize,
    resolved: bool,
    covered: Vec<bool>,
    texs: Vec<((u32, u32, u32), Arc<Tex>)>,
}

/// Octets d'un pixel de sortie.
fn pixel_size(ctrl: u32) -> usize {
    match ctrl & 7 {
        0..=3 => 2,
        4 => 3,
        _ => 4,
    }
}

/// Adresse de la zone 32 bits d'une position en mémoire.
fn linear32(p: usize) -> usize {
    p >> 1 & 0x3F_FFFC | p & 3 | (p >> 2 & 1) << 22
}

impl Fb {
    /// Octets couverts, dans sa zone.
    fn span(&self) -> (usize, usize) {
        let row = (self.x.1 - self.x.0) * self.size;
        let a = self.base + self.y.0 * self.t.stride + self.x.0 * self.size;
        (a, a + (self.y.1 - self.y.0 - 1) * self.t.stride + row)
    }
    /// Pages de mémoire touchées.
    fn pages(&self, mut f: impl FnMut(usize)) {
        for y in self.y.0..self.y.1 {
            let a = self.base + y * self.t.stride + self.x.0 * self.size;
            let n = (self.x.1 - self.x.0) * self.size;
            if self.texture {
                let a = a & (VRAM - 1);
                (a >> PAGE..=(a + n - 1) >> PAGE).for_each(&mut f);
            } else {
                // Deux bancs : une ligne peut passer de l'un à l'autre.
                let mut at = a & 0x7F_FFFF;
                let end = at + n;
                while at < end {
                    let stop = end.min((at | 0x3F_FFFF) + 1);
                    (map32(at as u32) >> PAGE..=map32(stop as u32 - 1) >> PAGE).for_each(&mut f);
                    at = stop;
                }
            }
        }
    }
    fn contains(&self, p: usize) -> bool {
        let a = if self.texture { p } else { linear32(p) };
        let off = a.wrapping_sub(self.base) & (VRAM - 1);
        let (y, x) = if self.t.stride == 0 { (0, off) } else { (off / self.t.stride, off % self.t.stride) };
        // Lignes plus longues que le pas : toute la ligne suivante en fait partie.
        y >= self.y.0 && (y < self.y.1 || (self.x.1 * self.size > self.t.stride && y <= self.y.1)) && (self.x.1 * self.size > self.t.stride || (x >= self.x.0 * self.size && x < self.x.1 * self.size))
    }
    /// Octets de mémoire (positions) en commun ?
    fn overlaps(&self, o: &Fb) -> bool {
        if self.texture == o.texture {
            let (a, b) = (self.span(), o.span());
            return a.0 < b.1 && b.0 < a.1;
        }
        let mut mine = [false; VRAM >> PAGE];
        self.pages(|p| mine[p & (VRAM - 1 >> PAGE)] = true);
        let mut hit = false;
        o.pages(|p| hit |= mine[p & (VRAM - 1 >> PAGE)]);
        hit
    }
    /// Remplace-t-elle entièrement l'autre ?
    fn replaces(&self, o: &Fb) -> bool {
        self.texture == o.texture && self.base == o.base && self.t.stride == o.t.stride && self.x.0 * self.size <= o.x.0 * o.size && self.x.1 * self.size >= o.x.1 * o.size && self.y.0 <= o.y.0 && self.y.1 >= o.y.1
    }
}

impl Pvr {
    /// Fin du dessin : l'image est notée, rien n'est ramené.
    pub fn gpu_finish(&mut self, id: u64, w: usize, h: usize, t: Target) {
        let (out_w, out_h) = t.out_size(w, h);
        let size = pixel_size(t.ctrl);
        let (x0, x1) = ((t.x_clip & 0x7FF) as usize, (t.x_clip >> 16 & 0x7FF) as usize + 1);
        let (y0, y1) = ((t.y_clip & 0x3FF) as usize, (t.y_clip >> 16 & 0x3FF) as usize + 1);
        let covered = std::mem::take(&mut self.covered);
        let f = Fb { id, w, h, x: (x0, x1.min(out_w)), y: (y0, y1.min(out_h)), size, texture: t.sof & 0x100_0000 != 0, base: (t.sof & 0x7F_FFFC) as usize, resolved: false, covered, texs: Vec::new(), t };
        if f.x.0 >= f.x.1 || f.y.0 >= f.y.1 {
            self.gpu.as_ref().unwrap().free(id);
            return;
        }
        // Pages écrites : les textures qui s'y trouvent sont à relire.
        let frame = self.frame;
        let stamps = &mut self.stamps;
        f.pages(|p| stamps[p & (VRAM - 1 >> PAGE)] = frame);
        let partial = !f.covered.is_empty();
        let old = std::mem::take(&mut self.fbs);
        for mut o in old {
            if !partial && f.replaces(&o) {
                self.gpu.as_ref().unwrap().free(o.id);
            } else if f.overlaps(&o) {
                self.resolve(&mut o);
                self.gpu.as_ref().unwrap().free(o.id);
            } else {
                self.fbs.push(o);
            }
        }
        // Trop d'images gardées : la plus ancienne est ramenée.
        if self.fbs.len() >= 12 {
            let mut o = self.fbs.remove(0);
            self.resolve(&mut o);
            self.gpu.as_ref().unwrap().free(o.id);
        }
        let mut f = f;
        if partial {
            self.resolve(&mut f);
            self.gpu.as_ref().unwrap().free(f.id);
        } else {
            self.fbs.push(f);
        }
        self.flag_pages();
    }

    fn flag_pages(&mut self) {
        self.fb_pages.fill(0);
        let pages = &mut self.fb_pages;
        for f in &self.fbs {
            let b = THERE | if f.resolved { 0 } else { UNREAD };
            f.pages(|p| pages[p & (VRAM - 1 >> PAGE)] |= b);
        }
    }

    /// Image ramenée en mémoire vidéo, comme l'aurait écrite le dessinateur logiciel.
    fn resolve(&mut self, f: &mut Fb) {
        if f.resolved {
            return;
        }
        f.resolved = true;
        self.gpu_reads += 1;
        let px = self.gpu.as_ref().unwrap().read(f.id);
        if px.len() < f.w * f.h {
            return;
        }
        // Les pages ont déjà leur date (celle de la fin du dessin).
        let stamps = self.stamps.clone();
        let pages = std::mem::replace(&mut self.fb_pages, vec![0; VRAM >> PAGE]);
        let covered = std::mem::replace(&mut self.covered, std::mem::take(&mut f.covered));
        self.store_image(&px, f.w, f.h, &f.t);
        f.covered = std::mem::replace(&mut self.covered, covered);
        self.fb_pages = pages;
        self.stamps = stamps;
    }

    /// Lecture de la console en `p` : images qui s'y trouvent ramenées.
    #[inline(always)]
    pub fn fb_read(&mut self, p: usize) {
        if self.fb_pages[p >> PAGE & (VRAM - 1 >> PAGE)] & UNREAD != 0 {
            self.fb_read_slow(p);
        }
    }
    #[cold]
    fn fb_read_slow(&mut self, p: usize) {
        self.resolve_where(|f| f.contains(p), false);
    }
    /// Écriture de la console de `n` octets en `p` (positions à la suite).
    #[inline(always)]
    pub fn fb_write(&mut self, p: usize, n: usize) {
        if self.fb_pages[p >> PAGE] | self.fb_pages[(p + n.max(1) - 1) >> PAGE & (VRAM - 1 >> PAGE)] != 0 {
            self.fb_write_slow(p, n);
        }
    }
    #[cold]
    fn fb_write_slow(&mut self, p: usize, n: usize) {
        self.resolve_where(|f| (p..p + n).any(|p| f.contains(p)), true);
    }
    fn resolve_where(&mut self, hit: impl Fn(&Fb) -> bool, forget: bool) {
        if !self.fbs.iter().any(&hit) {
            return;
        }
        let old = std::mem::take(&mut self.fbs);
        for mut f in old {
            if hit(&f) {
                self.resolve(&mut f);
                if forget {
                    self.gpu.as_ref().unwrap().free(f.id);
                    continue;
                }
            }
            self.fbs.push(f);
        }
        self.flag_pages();
    }

    /// Texture qui recouvre une image : prise dans celle-ci si elle a la même forme, sinon l'image est
    /// ramenée (None : à lire en mémoire).
    pub fn fb_texture(&mut self, tsp: u32, tcw: u32, stride: usize) -> Option<Arc<Tex>> {
        let (a, len) = extent(tcw, tsp, stride);
        let last = (a + len - 1) >> PAGE;
        if !(a >> PAGE..=last).any(|p| self.fb_pages[p & (VRAM - 1 >> PAGE)] != 0) {
            return None;
        }
        let fmt = tcw >> 27 & 7;
        let plain = tcw >> 26 & 1 != 0 && tcw >> 30 & 1 == 0 && fmt < 3;
        let (w, h) = (8usize << (tsp >> 3 & 7), 8usize << (tsp & 7));
        let row = if stride != 0 { stride } else { w } * 2;
        for f in self.fbs.iter_mut().rev() {
            let same = matches!((f.t.ctrl & 7, fmt), (0, 0) | (3, 0) | (1, 1) | (2, 2));
            if !plain || !f.texture || !same || f.t.stride != row || f.t.scaled() || a < f.base || f.x.0 != 0 || f.y.0 != 0 {
                continue;
            }
            let (y, x) = ((a - f.base) / row, (a - f.base) % row / 2);
            if y >= f.y.1 || x >= f.x.1 || (a - f.base) & 1 != 0 || x + w.min(row / 2) > row / 2 {
                continue;
            }
            let key = (tcw, tsp & 63, stride as u32);
            if let Some(t) = f.texs.iter().find(|t| t.0 == key) {
                return Some(t.1.clone());
            }
            let t = Arc::new(Tex { w, h, levels: vec![Vec::new()], bump: false, stride, image: Some((f.id, y as u32, x as u32)) });
            f.texs.push((key, t.clone()));
            return Some(t);
        }
        let hit = |f: &Fb| if f.texture { (0..len).step_by(8).any(|i| f.contains(a + i & (VRAM - 1))) } else { (0..len).step_by(4).any(|i| f.contains(a + i & (VRAM - 1))) };
        if self.fbs.iter().any(|f| !f.resolved && hit(f)) {
            self.resolve_where(hit, false);
        }
        None
    }

    /// Ce que l'affichage montre, si c'est une image du processeur graphique. Err(true) : écran noir ;
    /// Err(false) : à lire en mémoire vidéo.
    pub fn gpu_show(&self) -> Result<Show, bool> {
        let r = self.scan();
        if !r.on {
            return Err(true);
        }
        let take = |sof: u32| -> Result<(u64, u32, u32, u32, u32), bool> {
            for f in self.fbs.iter().rev() {
                let off = ((sof & 0x7F_FFFC) as usize).wrapping_sub(f.base);
                let fmt_ok = matches!((f.t.ctrl & 7, r.depth), (0, 0) | (3, 0) | (1, 1) | (4, 2) | (5, 3) | (6, 3));
                if f.texture || f.t.stride == 0 || !fmt_ok || off >= f.t.stride * f.y.1 {
                    continue;
                }
                let (row, col) = (off / f.t.stride, off % f.t.stride);
                let step = r.pitch / f.t.stride;
                if r.pitch % f.t.stride != 0 || step == 0 || col % f.size != 0 {
                    continue;
                }
                let col = col / f.size;
                // Deux lignes de trop au plus : répétition de la dernière.
                if row < f.y.0 || row + (r.lines - 1) * step >= f.y.1 + 2 || col < f.x.0 || col + r.w > f.x.1 {
                    continue;
                }
                return Ok((f.id, row as u32 | (col as u32) << 16, step as u32, f.t.ctrl, f.t.scaler));
            }
            Err(false)
        };
        let a = take(r.sof[0])?;
        let b = if r.inter { take(r.sof[1])? } else { a };
        if (a.3, a.4) != (b.3, b.4) {
            return Err(false);
        }
        Ok(Show { field: [(a.0, a.1, a.2), (b.0, b.1, b.2)], inter: r.inter, lines: r.total as u32, width: r.w as u32, depth: r.depth, concat: r.concat, ctrl: a.3, scaler: a.4 })
    }

    /// Images sous l'écran affiché ramenées (affichage lu en mémoire vidéo).
    pub fn fb_scan(&mut self) {
        if self.fbs.iter().all(|f| f.resolved) {
            return;
        }
        let r = self.scan();
        let n = if r.inter { 2 } else { 1 };
        let hit = |f: &Fb| {
            (0..n).any(|k| {
                let a = (r.sof[k] & 0x7F_FFFC) as usize;
                let b = a + r.lines * r.pitch.max(1);
                let s = f.span();
                f.texture || (a < s.1 && s.0 < b)
            })
        };
        if self.fbs.iter().any(|f| !f.resolved && hit(f)) {
            self.resolve_where(hit, false);
        }
    }

    /// Réglages de sortie transmis avec la scène.
    pub fn gpu_take(t: &Target, w: usize, h: usize) -> Take {
        let (ow, oh) = t.out_size(w, h);
        Take { ctrl: t.ctrl, w: ow.min((t.x_clip >> 16 & 0x7FF) as usize + 1) as u32, h: oh.min((t.y_clip >> 16 & 0x3FF) as usize + 1) as u32 }
    }

    /// Image (0xAARRGGBB) écrite en mémoire vidéo : réductions, conversion, bornes.
    pub fn store_image(&mut self, px: &[u32], w: usize, h: usize, t: &Target) {
        let (out_w, out_h) = t.out_size(w, h);
        let half = t.scaler >> 16 & 1 != 0;
        let stretch = t.stretched();
        let vs = (t.scaler & 0xFFFF).max(1) as usize;
        let (x0, x1) = ((t.x_clip & 0x7FF) as usize, (t.x_clip >> 16 & 0x7FF) as usize);
        let (y0, y1) = ((t.y_clip & 0x3FF) as usize, (t.y_clip >> 16 & 0x3FF) as usize);
        let avg = |a: u32, b: u32| ((a >> 1) & 0x7F7F_7F7F) + ((b >> 1) & 0x7F7F_7F7F) + (a & b & 0x0101_0101);
        let get = |x: usize, y: usize| if half { avg(px[y * w + 2 * x], px[y * w + 2 * x + 1]) } else { px[y * w + x] };
        let fmt = t.ctrl & 7;
        let size = pixel_size(t.ctrl);
        let texture = t.sof & 0x100_0000 != 0;
        let kval = t.ctrl >> 8 & 255;
        let mut row: Vec<u8> = vec![0; 2560 * 4];
        let mut line: Vec<u32> = Vec::new();
        let mut half16: Vec<u16> = Vec::new();
        let n_x = out_w.min(x1 + 1);
        for y in y0..out_h.min(y1 + 1) {
            // Pixels de la ligne, réduits au besoin.
            let src: &[u32] = if !t.scaled() {
                &px[y * w..y * w + w]
            } else {
                line.clear();
                for x in 0..out_w {
                    line.push(if stretch && vs < 0x400 {
                        get(x, (y * vs / 0x400).min(h - 1))
                    } else if stretch {
                        let sy = y * vs / 0x400;
                        avg(get(x, sy.min(h - 1)), get(x, (sy + 1).min(h - 1)))
                    } else {
                        get(x, y)
                    });
                }
                &line
            };
            if x0 >= n_x {
                break;
            }
            let src = &src[x0..n_x];
            let bytes = src.len() * size;
            match fmt {
                0..=3 => {
                    half16.resize(src.len(), 0);
                    pack16(t.ctrl, src, &mut half16, x0, y);
                    half16.iter().zip(row.chunks_exact_mut(2)).for_each(|(c, o)| o.copy_from_slice(&c.to_le_bytes()));
                }
                4 => src.iter().zip(row.chunks_exact_mut(3)).for_each(|(c, o)| o.copy_from_slice(&c.to_le_bytes()[..3])),
                5 => src.iter().zip(row.chunks_exact_mut(4)).for_each(|(c, o)| o.copy_from_slice(&(c & 0xFF_FFFF | kval << 24).to_le_bytes())),
                _ => src.iter().zip(row.chunks_exact_mut(4)).for_each(|(c, o)| o.copy_from_slice(&c.to_le_bytes())),
            }
            let a = (t.sof & 0xFF_FFFC) as usize + y * t.stride + x0 * size;
            if !self.covered.is_empty() {
                // Tuile absente de la liste : pixels gardés.
                for x in x0..n_x {
                    let (cx, cy) = (if half { 2 * x } else { x }, if stretch { (y * vs / 0x400).min(h - 1) } else { y });
                    if !self.covered[cy / 32 * 64 + cx / 32] {
                        for i in 0..size {
                            let at = (a + (x - x0) * size + i) as u32;
                            let p = if texture { at as usize & (VRAM - 1) } else { map32(at) };
                            row[(x - x0) * size + i] = self.vram[p];
                        }
                    }
                }
            }
            if texture {
                self.write64(a as u32, &row[..bytes]);
            } else {
                self.write_line(a as u32, &row[..bytes]);
            }
        }
    }
}
