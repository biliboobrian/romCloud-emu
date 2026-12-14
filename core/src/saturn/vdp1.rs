//! VDP1 : sprites (normaux, réduits ou agrandis, déformés), polygones et lignes, dessinés dans l'une de ses deux
//! images pendant que l'autre est montrée par le VDP2. La liste de commandes est exécutée d'un coup ; sa fin est
//! signalée après une durée estimée d'après les points dessinés.

pub const FB_PIXELS: usize = 0x2_0000;

pub struct Vdp1 {
    pub vram: Box<[u8]>,
    pub fb: [Vec<u16>; 2],
    /// Image montrée par le VDP2 (l'autre est dessinée).
    pub shown: usize,
    pub tvmr: u16,
    pub fbcr: u16,
    pub ptmr: u16,
    pub ewdr: u16,
    pub ewlr: u16,
    pub ewrr: u16,
    pub cef: bool,
    pub bef: bool,
    pub lopr: u16,
    pub copr: u16,
    pub change: bool,
    pub erase: bool,
    /// Effacement demandé avant cette image : fait pendant son balayage, donc montrée une dernière fois.
    erasing: bool,
    /// Durée du dessin lancé (cycles du SH-2), prise par la machine.
    pub busy: Option<u32>,
    sys_clip: (i32, i32),
    user_clip: (i32, i32, i32, i32),
    local: (i32, i32),
    row: Box<[u32; 520]>,
    /// Dessin par le processeur graphique (voir gpu/mod.rs) : le tracé y est noté au lieu d'être fait ici.
    pub gpu: Option<Box<super::gpu::Gpu>>,
    /// Le rang de motif courant n'a aucun point transparent.
    row_opaque: bool,
    cycles: u32,
    pub draws: u64,
    pub commands: u64,
    pub pixels: u64,
}

/// Commande en cours.
#[derive(Clone, Copy, Default)]
struct Draw {
    pmod: u32,
    colr: u32,
    /// Adresse du motif, largeur et hauteur (0 : pas de motif).
    src: usize,
    w: i32,
    h: i32,
    flip: u32,
    gouraud: bool,
    calc: u32,
    clip: (i32, i32, i32, i32),
    user: u32,
    mesh: bool,
    mon: bool,
    eight: bool,
    die: bool,
    dil: i32,
    rot8: bool,
    /// Adoucissement des lignes d'un quadrilatère (points de plus aux changements de rang).
    aa: bool,
}

type Pt = (i32, i32);
type Rgb = [i32; 3];

const NONE: u32 = 1 << 31;

impl Vdp1 {
    pub fn new() -> Vdp1 {
        Vdp1 {
            vram: vec![0; 0x8_0010].into_boxed_slice(),
            fb: [vec![0; FB_PIXELS], vec![0; FB_PIXELS]],
            shown: 0,
            tvmr: 0,
            fbcr: 0,
            ptmr: 0,
            ewdr: 0,
            ewlr: 0,
            ewrr: 0,
            cef: false,
            bef: false,
            lopr: 0,
            copr: 0,
            change: false,
            erase: false,
            erasing: false,
            busy: None,
            sys_clip: (319, 223),
            user_clip: (0, 0, 319, 223),
            local: (0, 0),
            row: Box::new([0; 520]),
            gpu: None,
            row_opaque: false,
            cycles: 0,
            draws: 0,
            commands: 0,
            pixels: 0,
        }
    }

    pub fn read_reg(&self, a: u32) -> u16 {
        match a & 0x1E {
            0x10 => (self.cef as u16) << 1 | self.bef as u16,
            0x12 => self.lopr,
            0x14 => self.copr,
            0x16 => 0x1000 | (self.ptmr & 2) << 7 | (self.fbcr & 0x1E) << 3 | self.tvmr & 15,
            _ => 0,
        }
    }
    /// Écriture d'un registre ; vrai si un dessin commence.
    pub fn write_reg(&mut self, a: u32, v: u16) {
        match a & 0x1E {
            0x00 => self.tvmr = v & 15,
            0x02 => {
                self.fbcr = v & 0x1F;
                match v & 3 {
                    2 => self.erase = true,
                    3 => self.change = true,
                    _ => {}
                }
            }
            0x04 => {
                self.ptmr = v & 3;
                if v & 3 == 1 {
                    self.draw();
                }
            }
            0x06 => self.ewdr = v,
            0x08 => self.ewlr = v & 0x7FFF,
            0x0A => self.ewrr = v,
            0x0C => self.busy = None,
            _ => {}
        }
    }
    pub fn fb_read(&mut self, a: u32) -> u8 {
        if let Some(g) = &mut self.gpu {
            g.cpu(self.shown ^ 1, &mut self.fb);
        }
        self.fb_peek(a)
    }
    /// Lecture sans effet : la copie en mémoire, telle qu'elle est.
    pub fn fb_peek(&self, a: u32) -> u8 {
        let w = self.fb[self.shown ^ 1][(a >> 1) as usize & (FB_PIXELS - 1)];
        if a & 1 == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }
    pub fn fb_write(&mut self, a: u32, v: u8) {
        if let Some(g) = &mut self.gpu {
            g.cpu(self.shown ^ 1, &mut self.fb);
            g.wrote(self.shown ^ 1, (a >> 1) as usize & (FB_PIXELS - 1));
        }
        let w = &mut self.fb[self.shown ^ 1][(a >> 1) as usize & (FB_PIXELS - 1)];
        *w = if a & 1 == 0 { *w & 0xFF | (v as u16) << 8 } else { *w & 0xFF00 | v as u16 };
    }

    /// Fin de l'affichage d'une image : effacement de celle qui vient d'être montrée, s'il est demandé.
    pub fn end_display(&mut self) {
        if self.fbcr & 2 == 0 || self.erasing {
            self.erase_shown();
        }
    }
    fn erase_shown(&mut self) {
        let rot8 = self.tvmr & 7 == 3;
        let sh = if self.tvmr & 1 != 0 && !rot8 { 4 } else { 3 };
        let _ = sh;
        let x1 = (self.ewlr as usize >> 9 & 63) * 8;
        let x3 = (self.ewrr as usize >> 9 & 127) * 8;
        let (y1, y3) = (self.ewlr as usize & 0x1FF, self.ewrr as usize & 0x1FF);
        if let Some(g) = &mut self.gpu {
            g.erase(self.shown, self.ewdr, x1.min(512), x3.min(512), y1, y3, if rot8 { 256 } else { 512 }, &mut self.fb);
            // La copie en mémoire suit tant qu'elle est exacte.
            if !g.cpu_valid[self.shown] {
                return;
            }
        }
        let (v, fb) = (self.ewdr, &mut self.fb[self.shown]);
        for y in y1..=y3 {
            if y * 512 >= FB_PIXELS && !rot8 {
                break;
            }
            let base = if rot8 { y * 256 } else { y * 512 };
            let (a, b) = (base + x1.min(512), base + x3.min(512));
            if a < b && b <= FB_PIXELS {
                fb[a..b].fill(v);
            }
        }
    }
    /// Début de l'affichage : échange des images ; vrai si un dessin a été lancé.
    pub fn start_display(&mut self) {
        let one_cycle = self.fbcr & 2 == 0;
        if one_cycle || self.change {
            // Changement avec effacement pendant le retour vertical (VBE).
            if self.change && self.tvmr & 8 != 0 {
                self.erase_shown();
            }
            self.change = false;
            self.shown ^= 1;
            self.bef = self.cef;
            self.cef = false;
            self.lopr = self.copr;
            if self.ptmr & 2 != 0 {
                self.draw();
            }
        }
        self.erasing = std::mem::take(&mut self.erase);
    }

    // --- Liste de commandes ---

    fn rd(&self, a: usize) -> u32 {
        let a = a & 0x7FFFE;
        (self.vram[a] as u32) << 8 | self.vram[a + 1] as u32
    }
    fn s16(&self, a: usize) -> i32 {
        self.rd(a) as i16 as i32
    }
    /// Coordonnée de 13 bits signée.
    fn coord(&self, a: usize) -> i32 {
        (self.rd(a) as i32) << 19 >> 19
    }

    pub fn draw(&mut self) {
        self.draws += 1;
        self.cycles = 0;
        self.cef = false;
        let mut at = 0usize;
        let mut ret = None;
        let mut n = 0;
        let t0 = std::time::Instant::now();
        if let Some(g) = &mut self.gpu {
            g.begin_draw(&self.vram);
        }
        loop {
            let ctrl = self.rd(at);
            self.copr = (at >> 3) as u16;
            if ctrl & 0x8000 != 0 || n > 20000 {
                break;
            }
            n += 1;
            let jp = ctrl >> 12 & 7;
            if jp & 4 == 0 {
                self.commands += 1;
                self.cycles += 16;
                if !self.command(at, ctrl) {
                    break;
                }
            }
            let next = at + 0x20 & 0x7FFFF;
            at = match jp & 3 {
                0 => next,
                1 => (self.rd(at + 2) << 3) as usize & 0x7FFE0,
                2 => {
                    if ret.is_none() {
                        ret = Some(next);
                    }
                    (self.rd(at + 2) << 3) as usize & 0x7FFE0
                }
                _ => ret.take().unwrap_or(next),
            };
        }
        if let Some(g) = &mut self.gpu {
            let layout = if self.tvmr & 1 == 0 { 0 } else if self.tvmr & 7 == 3 { 2 } else { 1 };
            g.end_draw(self.shown ^ 1, layout, &self.vram, &mut self.fb);
            g.stats.t_draw += t0.elapsed().as_secs_f64();
        }
        self.busy = Some(self.cycles + 16);
    }
    pub fn finish(&mut self) {
        self.cef = true;
    }

    fn command(&mut self, at: usize, ctrl: u32) -> bool {
        let (lx, ly) = self.local;
        match ctrl & 15 {
            0..=7 => {}
            8 | 11 => {
                self.user_clip = (self.s16(at + 0x0C), self.s16(at + 0x0E), self.s16(at + 0x14), self.s16(at + 0x16));
                return true;
            }
            9 => {
                self.sys_clip = (self.s16(at + 0x14) & 0x3FF, self.s16(at + 0x16) & 0x1FF);
                return true;
            }
            10 => {
                self.local = (self.s16(at + 0x0C) << 21 >> 21, self.s16(at + 0x0E) << 21 >> 21);
                return true;
            }
            _ => return false,
        }
        let pmod = self.rd(at + 4);
        let size = self.rd(at + 0x0A);
        let kind = ctrl & 15;
        let calc = pmod & 7;
        let eight = self.tvmr & 1 != 0;
        let clip = (0, 0, self.sys_clip.0, self.sys_clip.1);
        let mut d = Draw {
            pmod,
            colr: self.rd(at + 6),
            src: (self.rd(at + 8) << 3) as usize,
            w: (size >> 8 & 63) as i32 * 8,
            h: (size & 255) as i32,
            flip: ctrl >> 4 & 3,
            gouraud: calc & 4 != 0,
            calc: calc & 3,
            clip,
            user: if pmod & 0x400 != 0 { 1 + (pmod >> 9 & 1) } else { 0 },
            mesh: pmod & 0x100 != 0,
            mon: pmod & 0x8000 != 0,
            eight,
            die: self.fbcr & 8 != 0,
            dil: (self.fbcr >> 2 & 1) as i32,
            rot8: self.tvmr & 7 == 3,
            aa: true,
        };
        if eight && !d.mon {
            d.calc = 0;
            d.gouraud = false;
        }
        let p = |v: &Vdp1, i: usize| -> Pt { (v.coord(at + 0x0C + 4 * i) + lx, v.coord(at + 0x0E + 4 * i) + ly) };
        let mut g = [[0x10 << 16; 3]; 4];
        if d.gouraud {
            let t = (self.rd(at + 0x1C) << 3) as usize;
            for (i, c) in g.iter_mut().enumerate() {
                let v = self.rd(t + 2 * i) as i32;
                *c = [(v & 31) << 16 | 0x8000, (v >> 5 & 31) << 16 | 0x8000, (v >> 10 & 31) << 16 | 0x8000];
            }
        }
        match kind {
            0 => {
                if d.w == 0 || d.h == 0 {
                    return true;
                }
                let (x, y) = p(self, 0);
                self.quad(&d, [(x, y), (x + d.w - 1, y), (x + d.w - 1, y + d.h - 1), (x, y + d.h - 1)], g);
            }
            1 => {
                if d.w == 0 || d.h == 0 {
                    return true;
                }
                let a = p(self, 0);
                let zp = ctrl >> 8 & 15;
                let q = if zp == 0 {
                    let c = p(self, 2);
                    (a.0, a.1, c.0, c.1)
                } else {
                    let (w, h) = (self.coord(at + 0x10), self.coord(at + 0x12));
                    let x = match zp & 3 {
                        0 | 1 => a.0,
                        2 => a.0 - (w >> 1),
                        _ => a.0 - w,
                    };
                    let y = match zp >> 2 {
                        0 | 1 => a.1,
                        2 => a.1 - (h >> 1),
                        _ => a.1 - h,
                    };
                    (x, y, x + w, y + h)
                };
                self.quad(&d, [(q.0, q.1), (q.2, q.1), (q.2, q.3), (q.0, q.3)], g);
            }
            2 | 3 => {
                if d.w == 0 || d.h == 0 {
                    return true;
                }
                let q = [p(self, 0), p(self, 1), p(self, 2), p(self, 3)];
                self.quad(&d, q, g);
            }
            4 => {
                (d.w, d.h) = (0, 0);
                let q = [p(self, 0), p(self, 1), p(self, 2), p(self, 3)];
                self.quad(&d, q, g);
            }
            5 | 7 => {
                (d.w, d.h, d.aa) = (0, 0, false);
                self.solid(&d);
                for i in 0..4 {
                    let j = i + 1 & 3;
                    let (a, b) = (p(self, i), p(self, j));
                    self.line(&d, a, b, g[i], g[j]);
                }
            }
            _ => {
                (d.w, d.h, d.aa) = (0, 0, false);
                self.solid(&d);
                let (a, b) = (p(self, 0), p(self, 1));
                self.line(&d, a, b, g[0], g[1]);
            }
        }
        true
    }

    fn solid(&mut self, d: &Draw) {
        // Couleur unie ; la couleur 0 sans SPD est transparente comme un motif nul.
        self.row[0] = if d.pmod & 0x40 == 0 && d.colr == 0 { NONE } else { d.colr & 0xFFFF };
        self.row_opaque = self.row[0] & NONE == 0;
    }

    /// Quadrilatère A, B, C, D : une ligne de AD à BC par pas du plus long des deux côtés.
    fn quad(&mut self, d: &Draw, q: [Pt; 4], g: [Rgb; 4]) {
        let [a, b, c, e] = q;
        // Entièrement hors de l'écran.
        let (x0, x1) = (a.0.min(b.0).min(c.0).min(e.0), a.0.max(b.0).max(c.0).max(e.0));
        let (y0, y1) = (a.1.min(b.1).min(c.1).min(e.1), a.1.max(b.1).max(c.1).max(e.1));
        if x1 < 0 || y1 < 0 || x0 > d.clip.2 || y0 > d.clip.3 {
            return;
        }
        let side = |p: Pt, q: Pt| (q.0 - p.0).abs().max((q.1 - p.1).abs());
        let n = side(a, e).max(side(b, c)).min(4096);
        if d.w == 0 {
            self.solid(d);
        }
        if self.gpu.is_some() {
            return self.quad_gpu(d, q, g, n);
        }
        let at = |p: i32, q: i32, i: i32| {
            if n == 0 {
                p
            } else {
                // Arrondi au plus proche.
                p + (2 * (q - p) as i64 * i as i64 + n as i64).div_euclid(2 * n as i64) as i32
            }
        };
        let mix = |p: Rgb, q: Rgb, i: i32| -> Rgb { std::array::from_fn(|k| if n == 0 { p[k] } else { p[k] + ((q[k] - p[k]) as i64 * i as i64 / n as i64) as i32 }) };
        let mut last_v = -1;
        for i in 0..=n {
            let l = (at(a.0, e.0, i), at(a.1, e.1, i));
            let r = (at(b.0, c.0, i), at(b.1, c.1, i));
            if l.1 < 0 && r.1 < 0 || l.1 > d.clip.3 && r.1 > d.clip.3 || l.0 < 0 && r.0 < 0 || l.0 > d.clip.2 && r.0 > d.clip.2 {
                continue;
            }
            if d.w != 0 {
                let mut v = (i as i64 * d.h as i64 / (n as i64 + 1)) as i32;
                if d.flip & 2 != 0 {
                    v = d.h - 1 - v;
                }
                if v != last_v {
                    self.fetch(d, v);
                    last_v = v;
                }
            }
            let (gl, gr) = if d.gouraud { (mix(g[0], g[3], i), mix(g[1], g[2], i)) } else { (g[0], g[1]) };
            self.line(d, l, r, gl, gr);
        }
    }

    /// Le même parcours sans tracé : durée et nombre de points comptés, lignes notées pour le processeur
    /// graphique. Les motifs ne sont pas décodés : seules comptent les suites de points visibles.
    fn quad_gpu(&mut self, d: &Draw, q: [Pt; 4], g: [Rgb; 4], n: i32) {
        let [a, b, c, e] = q;
        let tex = if d.w != 0 { Some(self.gpu.as_mut().unwrap().texture(&self.vram, d.src, d.w as usize, d.h as usize, d.pmod >> 3 & 7, d.pmod & 0x40 != 0, d.pmod & 0x80 != 0)) } else { None };
        let at = |p: i32, q: i32, i: i32| if n == 0 { p } else { p + (2 * (q - p) as i64 * i as i64 + n as i64).div_euclid(2 * n as i64) as i32 };
        let mut last_v = -1;
        for i in 0..=n {
            let l = (at(a.0, e.0, i), at(a.1, e.1, i));
            let r = (at(b.0, c.0, i), at(b.1, c.1, i));
            if l.1 < 0 && r.1 < 0 || l.1 > d.clip.3 && r.1 > d.clip.3 || l.0 < 0 && r.0 < 0 || l.0 > d.clip.2 && r.0 > d.clip.2 {
                continue;
            }
            let mut runs = None;
            if let Some(t) = &tex {
                let mut v = (i as i64 * d.h as i64 / (n as i64 + 1)) as i32;
                if d.flip & 2 != 0 {
                    v = d.h - 1 - v;
                }
                if v != last_v {
                    self.cycles += d.w as u32 / 4;
                    last_v = v;
                }
                runs = Some(t.row(v as usize));
            }
            self.count(d, l, r, runs);
        }
        self.emit(d, q, g, false, tex.as_deref());
    }

    /// Durée et nombre de points d'une ligne, comme `line`, sans la tracer. `runs` : suites de points
    /// visibles du rang de motif (None : couleur unie).
    fn count(&mut self, d: &Draw, a: Pt, b: Pt, runs: Option<&[(u16, u16)]>) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let n = dx.abs().max(dy.abs());
        if n > 4096 {
            return;
        }
        let (mut i, mut last) = (0, n);
        if dy == 0 && dx != 0 {
            let (first, end) = if dx > 0 { (-a.0, d.clip.2 - a.0) } else { (a.0 - d.clip.2, a.0) };
            if first > 0 {
                i = first.min(n + 1);
            }
            last = last.min(end);
        }
        let mut drawn = 0;
        if i <= last {
            match runs {
                None => {
                    if self.row_opaque {
                        drawn = last - i + 1;
                    }
                }
                Some(runs) => {
                    // Pas j dont le point de motif (pas × j, 16 bits de fraction) tombe dans chaque suite.
                    let w = d.w as i64;
                    let ustep = (w << 16) / (n as i64 + 1);
                    for &(s, e) in runs {
                        let (t0, t1) = if d.flip & 1 != 0 { (w - e as i64, w - s as i64) } else { (s as i64, e as i64) };
                        let lo = (((t0 << 16) + ustep - 1) / ustep).max(i as i64);
                        let hi = (((t1 << 16) + ustep - 1) / ustep - 1).min(last as i64);
                        if lo <= hi {
                            drawn += (hi - lo + 1) as i32;
                        }
                    }
                }
            }
        }
        self.cycles += 8 + drawn as u32 * if d.calc & 1 != 0 { 4 } else { 1 };
        self.pixels += drawn as u64;
    }

    /// Quadrilatère (ou ligne : A-B, B-A) noté pour le processeur graphique.
    fn emit(&mut self, d: &Draw, q: [Pt; 4], g: [Rgb; 4], line: bool, tex: Option<&super::gpu::Tex>) {
        use super::gpu as G;
        if d.w == 0 && self.row[0] & NONE != 0 {
            return;
        }
        let mode = d.pmod >> 3 & 7;
        let (spd, ecd) = (d.pmod & 0x40 != 0, d.pmod & 0x80 != 0);
        let mut flags = d.calc << G::F_CALC | d.user << G::F_USER | mode << G::F_MODE | (d.dil as u32) << G::F_DIL;
        for (on, f) in [(d.gouraud, G::F_GOURAUD), (d.mesh, G::F_MESH), (d.mon, G::F_MON), (d.die, G::F_DIE), (d.aa, G::F_AA), (d.w != 0, G::F_TEX), (spd, G::F_SPD), (ecd, G::F_ECD), (d.flip & 1 != 0, G::F_FLIPX), (d.flip & 2 != 0, G::F_FLIPY)] {
            if on {
                flags |= f;
            }
        }
        let ends = tex.map_or(&[][..], |t| &t.ends[..]);
        let quad = G::Quad { flags, colr: if d.w == 0 { self.row[0] } else { d.colr & 0xFFFF }, w: d.w as u32, h: d.h as u32, src: d.src as u32 & 0x7FFFF, sys: (d.clip.2, d.clip.3), user: self.user_clip, gouraud: d.gouraud, aa: d.aa, line, die: d.die };
        if let Some(gp) = &mut self.gpu {
            gp.quad(&quad, q, g, if ends.is_empty() { None } else { Some(ends) });
        }
    }

    /// Rang `v` du motif, décodé (NONE : transparent).
    fn fetch(&mut self, d: &Draw, v: i32) {
        let w = d.w as usize;
        let mode = d.pmod >> 3 & 7;
        let spd = d.pmod & 0x40 != 0;
        let ecd = d.pmod & 0x80 != 0;
        let mut ends = 0;
        let off = w * v as usize;
        let base = match mode {
            0 | 1 => d.src + off / 2,
            2..=4 => d.src + off,
            _ => d.src + off * 2,
        };
        for x in 0..w {
            let (raw, end, color) = match mode {
                0 | 1 => {
                    let b = self.vram[base + x / 2 & 0x7FFFF] as u32;
                    let t = if x & 1 == 0 { b >> 4 } else { b & 15 };
                    let c = if mode == 0 {
                        d.colr & 0xFFF0 | t
                    } else {
                        let a = (d.colr as usize) * 8 + t as usize * 2 & 0x7FFFE;
                        (self.vram[a] as u32) << 8 | self.vram[a + 1] as u32
                    };
                    (t, t == 15, c)
                }
                2..=4 => {
                    let t = self.vram[base + x & 0x7FFFF] as u32;
                    let c = match mode {
                        2 => d.colr & 0xFFC0 | t & 0x3F,
                        3 => d.colr & 0xFF80 | t & 0x7F,
                        _ => d.colr & 0xFF00 | t,
                    };
                    (t, t == 0xFF, c)
                }
                _ => {
                    let a = base + x * 2 & 0x7FFFE;
                    let t = (self.vram[a] as u32) << 8 | self.vram[a + 1] as u32;
                    (t, t == 0x7FFF, t)
                }
            };
            let mut out = color;
            if raw == 0 && !spd {
                out = NONE;
            }
            if end && !ecd {
                out = NONE;
                ends += 1;
                if ends == 2 {
                    for k in x..w {
                        self.row[k] = NONE;
                    }
                    break;
                }
            }
            self.row[x] = out;
        }
        if d.flip & 1 != 0 {
            self.row[..w].reverse();
        }
        self.cycles += w as u32 / 4;
    }

    fn line(&mut self, d: &Draw, a: Pt, b: Pt, ga: Rgb, gb: Rgb) {
        if self.gpu.is_some() {
            self.count(d, a, b, None);
            if (b.0 - a.0).abs().max((b.1 - a.1).abs()) <= 4096 {
                self.emit(d, [a, b, b, a], [ga, gb, gb, ga], true, None);
            }
            return;
        }
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let (ax, ay) = (dx.abs(), dy.abs());
        let n = ax.max(ay);
        if n > 4096 {
            return;
        }
        let (sx, sy) = (dx.signum(), dy.signum());
        let tex = d.w as i64;
        // Pas du motif et de l'ombrage (16 bits de fraction).
        let ustep = if tex == 0 { 0 } else { ((tex << 16) / (n as i64 + 1)) as i64 };
        let mut u = 0i64;
        let gs: Rgb = if d.gouraud && n > 0 { std::array::from_fn(|k| (gb[k] - ga[k]) / n) } else { [0; 3] };
        let mut g = ga;
        let (mut x, mut y) = a;
        let mut err = if ax >= ay { ax } else { ay };
        let fb = {
            let i = self.shown ^ 1;
            std::mem::take(&mut self.fb[i])
        };
        let mut fb = fb;
        let half = err;
        let mut drawn = 0;
        // Partie visible seulement, pour une ligne horizontale.
        let mut i = 0;
        let mut last = n;
        if dy == 0 && dx != 0 {
            let (first, end) = if sx > 0 { (-x, d.clip.2 - x) } else { (x - d.clip.2, x) };
            if first > 0 {
                i = first.min(n + 1);
                x += sx * i;
                u = ustep * i as i64;
                for k in 0..3 {
                    g[k] += gs[k] * i;
                }
            }
            last = last.min(end);
        }
        let row = &self.row;
        let user = self.user_clip;
        while i <= last {
            let c = row[(u >> 16) as usize];
            if c & NONE == 0 {
                plot(&mut fb, d, user, x, y, c as u16, &g);
                drawn += 1;
            }
            i += 1;
            u += ustep;
            if d.gouraud {
                for k in 0..3 {
                    g[k] += gs[k];
                }
            }
            if ax >= ay {
                x += sx;
                err -= 2 * ay;
                if err <= 0 && ay != 0 {
                    err += 2 * ax;
                    if d.aa && i <= last {
                        let c = row[((u >> 16) as usize).min(519)];
                        if c & NONE == 0 {
                            if sx == sy {
                                plot(&mut fb, d, user, x, y, c as u16, &g);
                            } else {
                                plot(&mut fb, d, user, x - sx, y + sy, c as u16, &g);
                            }
                        }
                    }
                    y += sy;
                }
            } else {
                y += sy;
                err -= 2 * ax;
                if err <= 0 && ax != 0 {
                    err += 2 * ay;
                    if d.aa && i <= last {
                        let c = row[((u >> 16) as usize).min(519)];
                        if c & NONE == 0 {
                            if sx == sy {
                                plot(&mut fb, d, user, x + sx, y - sy, c as u16, &g);
                            } else {
                                plot(&mut fb, d, user, x, y, c as u16, &g);
                            }
                        }
                    }
                    x += sx;
                }
            }
        }
        let _ = half;
        self.cycles += 8 + drawn as u32 * if d.calc & 1 != 0 { 4 } else { 1 };
        self.pixels += drawn as u64;
        let i = self.shown ^ 1;
        self.fb[i] = fb;
    }
}

#[inline(always)]
fn plot(fb: &mut [u16], d: &Draw, user: (i32, i32, i32, i32), x: i32, y: i32, c: u16, g: &Rgb) {
    if x < 0 || y < 0 || x > d.clip.2 || y > d.clip.3 {
        return;
    }
    if d.user != 0 {
        let inside = x >= user.0 && x <= user.2 && y >= user.1 && y <= user.3;
        if inside != (d.user == 1) {
            return;
        }
    }
    if d.mesh && (x ^ y) & 1 != 0 {
        return;
    }
    let mut y = y;
    if d.die {
        if y & 1 != d.dil {
            return;
        }
        y >>= 1;
    }
    if d.eight {
        let o = if d.rot8 { (y as usize & 511) * 512 + (x as usize & 511) } else { (y as usize & 255) * 1024 + (x as usize & 1023) };
        let p = &mut fb[o >> 1];
        let (sh, keep) = if o & 1 == 0 { (8, 0xFF) } else { (0, 0xFF00) };
        if d.mon {
            *p |= 0x80 << sh;
        } else {
            *p = *p & keep | (c & 0xFF) << sh;
        }
        return;
    }
    let p = &mut fb[(y as usize & 255) * 512 + (x as usize & 511)];
    if d.mon {
        *p |= 0x8000;
        return;
    }
    let mut c = c;
    if d.gouraud {
        c = shade(c, g);
    }
    match d.calc {
        0 => *p = c,
        1 => {
            if *p & 0x8000 != 0 {
                *p = *p >> 1 & 0x3DEF | 0x8000;
            }
        }
        2 => *p = c >> 1 & 0x3DEF | c & 0x8000,
        _ => {
            *p = if *p & 0x8000 != 0 { ((*p & 0x7BDE) >> 1) + ((c & 0x7BDE) >> 1) + (*p & c & 0x421) | c & 0x8000 } else { c };
        }
    }
}

#[inline(always)]
fn shade(c: u16, g: &Rgb) -> u16 {
    let f = |v: u16, k: usize| (v as i32 + (g[k] >> 16) - 16).clamp(0, 31) as u16;
    c & 0x8000 | f(c & 31, 0) | f(c >> 5 & 31, 1) << 5 | f(c >> 10 & 31, 2) << 10
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(v: &mut Vdp1, at: usize, words: &[u16]) {
        for (i, w) in words.iter().enumerate() {
            v.vram[at + 2 * i..at + 2 * i + 2].copy_from_slice(&w.to_be_bytes());
        }
    }
    fn back(v: &Vdp1, x: usize, y: usize) -> u16 {
        v.fb[v.shown ^ 1][y * 512 + x]
    }

    /// Rectangle plein, découpes, trame, demi-transparence, ombrage.
    #[test]
    fn primitives() {
        let mut v = Vdp1::new();
        let poly = |pmod: u16, color: u16, x: u16, y: u16, w: u16, h: u16, g: u16| [4, 0, pmod, color, 0, 0, x, y, x + w, y, x + w, y + h, x, y + h, g, 0];
        put(&mut v, 0, &[9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 319, 223]);
        put(&mut v, 0x20, &poly(0xC0, 0x801F, 10, 10, 20, 20, 0));
        put(&mut v, 0x40, &poly(0x1C0, 0x83E0, 40, 10, 20, 20, 0));
        put(&mut v, 0x60, &poly(0xC3, 0xFC00, 20, 20, 5, 5, 0));
        put(&mut v, 0x80, &poly(0xC4, 0xC210, 100, 100, 30, 30, 0x2000));
        put(&mut v, 0xA0, &[0x8000]);
        put(&mut v, 0x1_0000, &[0x4210, 0x7FFF, 0x4210, 0]);
        v.draw();
        assert_eq!(back(&v, 10, 10), 0x801F);
        assert_eq!(back(&v, 30, 30), 0x801F);
        assert_eq!(back(&v, 31, 30), 0);
        assert_eq!((back(&v, 40, 10), back(&v, 41, 10)), (0x83E0, 0));
        assert_eq!(back(&v, 22, 22), 0xBC0F);
        assert_eq!(back(&v, 100, 100), 0xC210);
        assert_eq!(back(&v, 130, 100), 0xFFFF);
        assert!(v.busy.is_some());
    }
    /// Motif 4 bits retourné, code de fin, agrandi deux fois.
    #[test]
    fn sprites() {
        let mut v = Vdp1::new();
        put(&mut v, 0, &[0, 0, 0x80, 0x100, 0x200, 0x0101, 10, 10]);
        put(&mut v, 0x20, &[0x10, 0, 0x80, 0x100, 0x200, 0x0101, 30, 10]);
        put(&mut v, 0x40, &[1, 0, 0x80, 0x100, 0x200, 0x0101, 50, 10, 0, 0, 65, 11]);
        put(&mut v, 0x60, &[0, 0, 0x00, 0x100, 0x202, 0x0101, 80, 10]);
        put(&mut v, 0x80, &[0x8000]);
        put(&mut v, 0x1000, &[0x1234, 0x5670, 0, 0, 0, 0, 0, 0, 0x1F2F, 0x3456]);
        v.draw();
        let row = |x: usize, n: usize| (x..x + n).map(|x| back(&v, x, 10)).collect::<Vec<_>>();
        assert_eq!(row(10, 8), [0x101, 0x102, 0x103, 0x104, 0x105, 0x106, 0x107, 0]);
        assert_eq!(row(30, 8), [0, 0x107, 0x106, 0x105, 0x104, 0x103, 0x102, 0x101]);
        assert_eq!(row(50, 6), [0x101, 0x101, 0x102, 0x102, 0x103, 0x103]);
        assert_eq!(back(&v, 50, 11), 0x101);
        assert_eq!(row(80, 8), [0x101, 0, 0x102, 0, 0, 0, 0, 0]);
    }

    /// Effacement demandé pendant une image : il vaut pour la suivante, encore montrée entière (jeux à une
    /// image sur deux : effacer, puis changer) ; sans cela, une image sur deux serait vide.
    #[test]
    fn erase_next_field() {
        let mut v = Vdp1::new();
        v.write_reg(0x0A, (40 << 9) | 10);
        v.write_reg(2, 2);
        v.start_display();
        v.end_display();
        let k = v.shown;
        v.fb[k][0] = 0x8123;
        v.start_display();
        v.write_reg(2, 2);
        v.end_display();
        assert_eq!(v.fb[k][0], 0x8123);
        v.start_display();
        assert_eq!((v.shown, v.fb[k][0]), (k, 0x8123));
        v.end_display();
        assert_eq!(v.fb[k][0], 0);
        v.write_reg(2, 3);
        v.start_display();
        assert_eq!(v.shown, k ^ 1);
    }
}
