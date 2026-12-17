//! Moteurs 2D A et B : fonds (texte, affines, étendus, grande image), objets, fenêtres, mélanges,
//! capture, luminosité générale. Une ligne à la fois ; couleurs internes : 6 bits par composante
//! (0x00BBGGRR).
use super::bus::get;
use super::mem::{Mem, Zone, BANKS};

pub const W: usize = 256;
pub const H: usize = 192;

/// Couleur du fond de plan : 5 ; OBJ : 4 ; BG : 0-3 (bits 24-26).
const LAYER: u32 = 24;
const SEMI: u32 = 1 << 27;
const OPAQUE: u32 = 1 << 31;
/// Couche première cible, seconde cible des mélanges (posés avec son numéro).
const FIRST: u32 = 1 << 28;
const SECOND: u32 = 1 << 29;

pub struct Gpu {
    pub regs: [[u8; 0x70]; 2],
    pub powcnt: u16,
    /// Points de référence internes (BG2 x, y, BG3 x, y) de chaque moteur.
    affine: [[i32; 4]; 2],
    /// Image : écran du haut puis écran du bas.
    pub frame: Vec<u32>,
    /// Ligne en cours du moteur (avant luminosité).
    lines: [[u32; W]; 2],
    obj: Box<ObjLine>,
    bg: Vec<[u32; W]>,
    pub fifo: Vec<u16>,
    /// Composition sur le processeur graphique (couche 3D plus fine que l'écran) : par pixel des deux écrans
    /// (haut puis bas), la couleur finale sans la 3D, puis le rôle de la 3D si elle y est opaque (bits 28-31 :
    /// 1 seule, 2 mêlée par son opacité à la couleur donnée, 3 éclaircie, 4 assombrie, 5 seconde cible sous la
    /// couleur donnée, 6 couleur donnée ; bits 0-17 : couleur, 18-22 et 23-27 : coefficients) ; puis par ligne :
    /// BG0HOFS, luminosité générale (bits 16-17 : sens, 18-22 : force).
    pub layers: Option<Vec<u32>>,
    /// Ligne du moteur A sans la 3D, et rôles de la 3D.
    l3d: Option<([u32; W], [u32; W])>,
    capture: bool,
    /// Palettes converties (512 couleurs par moteur, bit d'opacité posé).
    colors: Vec<u32>,
    mosaic_y: [[u32; 2]; 2],
    ext: ExtPals,
    /// Essais : chemins généraux seuls, point par point (référence des chemins rapides).
    reference: bool,
}

struct ObjLine {
    color: [u32; W],
    prio: [u8; W],
    /// Opacité des objets bitmap (0 : objet ordinaire).
    alpha: [u8; W],
    window: [bool; W],
    /// Étendue touchée de la ligne, et présence d'objets translucides.
    from: usize,
    to: usize,
    blends: bool,
}

/// Palettes étendues converties, gardées tant que la mémoire vidéo n'a pas changé (vérifié une fois par ligne).
/// Couleur 0 : transparente.
struct ExtPals {
    line: u32,
    sets: Vec<ExtPal>,
}
struct ExtPal {
    at: usize,
    line: u32,
    raw: [u8; 512],
    rgb: [u32; 256],
}
impl ExtPals {
    fn new() -> ExtPals {
        ExtPals { line: 0, sets: (0..512).map(|_| ExtPal { at: usize::MAX, line: 0, raw: [0; 512], rgb: [0; 256] }).collect() }
    }
    #[inline]
    fn get(&mut self, m: &Mem, at: usize) -> &[u32; 256] {
        let s = &mut self.sets[at >> 9 & 511];
        if s.at != at || s.line != self.line {
            let raw = &m.bytes()[at..at + 512];
            if s.at != at || s.raw != raw {
                s.raw.copy_from_slice(raw);
                for (o, c) in s.rgb.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = rgb6(u16::from_le_bytes([c[0], c[1]])) | OPAQUE;
                }
                s.rgb[0] = 0;
                s.at = at;
            }
            s.line = self.line;
        }
        &s.rgb
    }
}

fn rgb6(c: u16) -> u32 {
    let e = |v: u32| v << 1 | v >> 4;
    e(c as u32 & 31) | e(c as u32 >> 5 & 31) << 8 | e(c as u32 >> 10 & 31) << 16
}
fn rgb8(c: u32) -> u32 {
    let c = c & 0x3F3F3F;
    0xFF00_0000 | c << 2 | c >> 4 & 0x030303
}

impl Gpu {
    pub fn new() -> Gpu {
        Gpu {
            regs: [[0; 0x70]; 2],
            powcnt: 0x820F,
            affine: [[0; 4]; 2],
            frame: vec![0xFF00_0000; W * H * 2],
            lines: [[0; W]; 2],
            obj: Box::new(ObjLine { color: [0; W], prio: [4; W], alpha: [0; W], window: [false; W], from: 0, to: 0, blends: false }),
            bg: vec![[0; W]; 4],
            fifo: Vec::new(),
            layers: None,
            l3d: None,
            capture: false,
            colors: vec![OPAQUE; 1024],
            mosaic_y: [[0; 2]; 2],
            ext: ExtPals::new(),
            reference: false,
        }
    }
    pub fn reg16(&self, e: usize, r: usize) -> u16 {
        u16::from_le_bytes([self.regs[e][r], self.regs[e][r + 1]])
    }
    fn reg32(&self, e: usize, r: usize) -> u32 {
        self.reg16(e, r) as u32 | (self.reg16(e, r + 2) as u32) << 16
    }
    pub fn read_reg(&self, e: usize, r: usize) -> u16 {
        match r {
            // Écriture seule.
            0x10..=0x47 | 0x4C | 0x4E | 0x54..=0x5F | 0x68..=0x6B => 0,
            _ => self.reg16(e, r),
        }
    }
    pub fn write_reg(&mut self, e: usize, r: usize, v: u16, m: u16) {
        if e == 1 && (0x60..0x6C).contains(&r) {
            return;
        }
        if r == 0x68 || r == 0x6A {
            self.fifo.push(v);
            return;
        }
        let n = self.reg16(e, r) & !m | v & m;
        self.regs[e][r..r + 2].copy_from_slice(&n.to_le_bytes());
        match r {
            0x28..=0x2F => self.reload_affine(e, 0, (r - 0x28) / 4),
            0x38..=0x3F => self.reload_affine(e, 1, (r - 0x38) / 4),
            _ => {}
        }
    }
    fn reload_affine(&mut self, e: usize, bg: usize, axis: usize) {
        let v = self.reg32(e, 0x28 + bg * 0x10 + axis * 4);
        self.affine[e][bg * 2 + axis] = (v << 4) as i32 >> 4;
    }
    /// Début d'une image (fin du VBlank).
    pub fn frame_start(&mut self) {
        for e in 0..2 {
            for bg in 0..2 {
                self.reload_affine(e, bg, 0);
                self.reload_affine(e, bg, 1);
            }
            self.mosaic_y[e] = [0; 2];
        }
        // La capture commence avec l'image.
        self.capture = self.reg32(0, 0x64) & 0x8000_0000 != 0;
    }
    pub fn capture_end(&mut self) {
        if self.capture {
            self.capture = false;
            self.regs[0][0x67] &= 0x7F;
        }
    }

    /// Une ligne des deux écrans ; `gx` : ligne de 3D (6 bits par composante, opacité 0-31 en 24-28).
    pub fn line(&mut self, y: usize, m: &mut Mem, pal: &[u8], pal_dirty: bool, oam: &[u8], gx: &[u32]) {
        self.l3d = None;
        self.ext.line = self.ext.line.wrapping_add(1);
        if pal_dirty {
            for (c, b) in self.colors.iter_mut().zip(pal.chunks_exact(2)) {
                *c = rgb6(u16::from_le_bytes([b[0], b[1]])) | OPAQUE;
            }
        }
        let colors = std::mem::take(&mut self.colors);
        for e in 0..2 {
            self.mosaic_y[e][0] = y as u32;
            let on = self.powcnt & if e == 0 { 2 } else { 0x200 } != 0 && self.powcnt & 1 != 0;
            let dispcnt = self.reg32(e, 0);
            let mode = if e == 0 { dispcnt >> 16 & 3 } else { dispcnt >> 16 & 1 };
            let capture = e == 0 && self.capture;
            if on && (mode == 1 || capture) {
                self.graphics(e, y, m, &colors[e * 512..e * 512 + 512], &oam[e * 0x400..e * 0x400 + 0x400], gx);
            }
            let mut out = [0x3F3F3Fu32; W];
            if on {
                match mode {
                    1 => out = self.lines[e],
                    2 => {
                        let (base, size) = BANKS[(dispcnt >> 18 & 3) as usize];
                        for (x, o) in out.iter_mut().enumerate() {
                            *o = rgb6(m.r16((base + (((y * W + x) * 2) as u32 & (size - 1))) as usize));
                        }
                    }
                    3 => {
                        for (x, o) in out.iter_mut().enumerate() {
                            *o = rgb6(self.fifo.get(x).copied().unwrap_or(0));
                        }
                    }
                    _ => {}
                }
            } else {
                out = [0; W];
            }
            if capture {
                self.capture_line(y, m, gx);
            }
            self.advance_affine(e);
            // Luminosité générale.
            let mb = self.reg16(e, 0x6C);
            let f = (mb as u32 & 31).min(16);
            let top = (self.powcnt & 0x8000 != 0) == (e == 0);
            let start = if top { 0 } else { W * H } + y * W;
            let hofs = self.reg16(0, 0x10) as u32 & 0x1FF;
            let dst = &mut self.frame[start..start + W];
            match mb >> 14 {
                1 if f > 0 && on => {
                    for (d, &c) in dst.iter_mut().zip(&out) {
                        *d = rgb8(bright_up(c, f));
                    }
                }
                2 if f > 0 && on => {
                    for (d, &c) in dst.iter_mut().zip(&out) {
                        *d = rgb8(bright_down(c, f));
                    }
                }
                _ => {
                    for (d, &c) in dst.iter_mut().zip(&out) {
                        *d = rgb8(c);
                    }
                }
            }
            if let Some(l) = &mut self.layers {
                let bright = match mb >> 14 {
                    1 if f > 0 && on => 1,
                    2 if f > 0 && on => 2,
                    _ => 0,
                };
                let px = &mut l[start * 2..(start + W) * 2];
                for (x, p) in px.chunks_exact_mut(2).enumerate() {
                    p[0] = dst[x];
                    p[1] = 0;
                }
                // Lignes du moteur A montrées telles quelles : rôle de la 3D dans chaque pixel.
                if let (Some((without, kinds)), true) = (&self.l3d, e == 0 && on && mode == 1) {
                    for (x, p) in px.chunks_exact_mut(2).enumerate() {
                        if kinds[x] != 0 {
                            p[0] = rgb8(match bright {
                                1 => bright_up(without[x], f),
                                2 => bright_down(without[x], f),
                                _ => without[x],
                            });
                            p[1] = kinds[x];
                        }
                    }
                }
                l[W * H * 4 + start / W] = hofs | bright << 16 | f << 18;
            }
        }
        self.colors = colors;
        if self.reg32(0, 0) >> 16 & 3 == 3 {
            self.fifo.clear();
        }
    }

    fn advance_affine(&mut self, e: usize) {
        for bg in 0..2 {
            let pb = self.reg16(e, 0x22 + bg * 0x10) as i16 as i32;
            let pd = self.reg16(e, 0x26 + bg * 0x10) as i16 as i32;
            self.affine[e][bg * 2] += pb;
            self.affine[e][bg * 2 + 1] += pd;
        }
    }

    fn capture_line(&mut self, y: usize, m: &mut Mem, gx: &[u32]) {
        let c = self.reg32(0, 0x64);
        let (w, h) = [(128, 128), (256, 64), (256, 128), (256, 192)][(c >> 20 & 3) as usize];
        if y >= h {
            return;
        }
        let bank = (c >> 16 & 3) as usize;
        // La banque d'arrivée doit être en mode LCDC.
        if m.vramcnt[bank] & 0x87 != 0x80 {
            return;
        }
        let dispcnt = self.reg32(0, 0);
        let (eva, evb) = ((c & 31).min(16), (c >> 8 & 31).min(16));
        let woff = (c >> 18 & 3) * 0x8000;
        let vram_mode = dispcnt >> 16 & 3 == 2;
        let roff = if vram_mode { 0 } else { (c >> 26 & 3) * 0x8000 };
        let rbank = BANKS[(dispcnt >> 18 & 3) as usize].0;
        let hofs = self.reg16(0, 0x10) as usize & 0x1FF;
        let _ = hofs;
        for x in 0..w {
            let a = if c & 1 << 24 != 0 {
                let p = gx[x];
                (p >> 1 & 31) | (p >> 9 & 31) << 5 | (p >> 17 & 31) << 10 | if p >> 24 & 31 != 0 { 0x8000 } else { 0 }
            } else {
                let p = self.lines[0][x];
                (p >> 1 & 31) | (p >> 9 & 31) << 5 | (p >> 17 & 31) << 10 | 0x8000
            };
            let at = (y * W + x) as u32 * 2;
            let b = if c & 1 << 25 != 0 { self.fifo.get(x).copied().unwrap_or(0) } else { m.r16((rbank + ((roff + at) & 0x1_FFFF)) as usize) } as u32;
            let v = match c >> 29 & 3 {
                0 => a,
                1 => b,
                _ => {
                    let (aa, ba) = (a >> 15, b >> 15);
                    let f = |s: u32| (((a >> s & 31) * aa * eva + (b >> s & 31) * ba * evb + 8) >> 4).min(31) << s;
                    let alpha = (aa != 0 && eva > 0) || (ba != 0 && evb > 0);
                    f(0) | f(5) | f(10) | (alpha as u32) << 15
                }
            };
            let d = BANKS[bank].0 + ((woff + (y * w + x) as u32 * 2) & 0x1_FFFF);
            m.wr(d as usize, 2, v);
        }
    }

    // --- Composition ---

    fn graphics(&mut self, e: usize, y: usize, m: &Mem, pal: &[u32], oam: &[u8], gx: &[u32]) {
        let dispcnt = self.reg32(e, 0);
        let bgmode = dispcnt & 7;
        let use3d = e == 0 && dispcnt & 8 != 0;
        let forced = dispcnt & 0x80 != 0;
        if forced {
            self.lines[e] = [0x3F3F3F; W];
            return;
        }
        let has_obj = dispcnt & 0x1000 != 0;
        if has_obj {
            self.objects(e, y, m, pal, oam, dispcnt);
        }
        let mut bg = std::mem::take(&mut self.bg);
        let mut ext = std::mem::replace(&mut self.ext, ExtPals { line: 0, sets: Vec::new() });
        let mut enabled = [false; 4];
        for n in 0..4 {
            if dispcnt >> (8 + n) & 1 == 0 {
                continue;
            }
            enabled[n] = true;
            let out = &mut bg[n];
            match (n, bgmode) {
                (0, _) if use3d => {
                    let h = self.reg16(0, 0x10) as usize & 0x1FF;
                    for (x, o) in out.iter_mut().enumerate() {
                        let s = (x + h) & 0x1FF;
                        let p = if s < W { gx[s] } else { 0 };
                        *o = if p >> 24 & 31 != 0 { p & 0x3F3F3F | OPAQUE } else { 0 };
                    }
                }
                (0, 6 | 7) if e == 0 => enabled[0] = false,
                (0 | 1, 0..=5) => self.text(e, n, y, m, pal, out, dispcnt, &mut ext),
                (2, 0 | 1 | 3) | (3, 0) => self.text(e, n, y, m, pal, out, dispcnt, &mut ext),
                (2, 2 | 4) | (3, 1 | 2) => self.affine_bg(e, n, m, pal, out, dispcnt),
                (2, 5) | (3, 3..=5) => self.extended(e, n, m, pal, out, dispcnt, &mut ext),
                (2, 6) if e == 0 => self.large(e, m, pal, out),
                _ => enabled[n] = false,
            }
        }
        self.bg = bg;
        self.ext = ext;
        let win = self.windows(e, y, dispcnt, has_obj);
        let backdrop = pal[0] & 0x3F3F3F | 5 << LAYER;
        self.lines[e] = if self.reference {
            self.mix(e, dispcnt, enabled, &win, backdrop, has_obj, use3d, gx, None)
        } else {
            self.compose(e, dispcnt, enabled, &win, backdrop, has_obj, use3d, gx)
        };
        // Composition refaite sur le processeur graphique (couche 3D plus fine) : la ligne sans la 3D, puis ce
        // que devient chaque pixel là où la 3D est opaque.
        if use3d && enabled[0] && self.layers.is_some() {
            let h = self.reg16(0, 0x10) as usize & 0x1FF;
            self.bg[0] = [0; W];
            let without = self.compose(e, dispcnt, enabled, &win, backdrop, has_obj, use3d, gx);
            for (x, o) in self.bg[0].iter_mut().enumerate() {
                *o = if (x + h) & 0x1FF < W { OPAQUE } else { 0 };
            }
            let mut kinds = [0u32; W];
            self.mix(e, dispcnt, enabled, &win, backdrop, has_obj, use3d, gx, Some((&without, &mut kinds)));
            self.l3d = Some((without, kinds));
        }
    }

    /// Plans superposés puis mélanges : la ligne du moteur, sans condition par point (les boucles se font par
    /// paquets). La couche du dessous n'est suivie que si un mélange peut s'en servir.
    #[allow(clippy::too_many_arguments)]
    fn compose(&self, e: usize, dispcnt: u32, enabled: [bool; 4], win: &[u8; W], backdrop: u32, has_obj: bool, use3d: bool, gx: &[u32]) -> [u32; W] {
        let gx: &[u32; W] = gx[..W].try_into().unwrap();
        let cnt = self.reg16(e, 0x50) as u32;
        let ab = self.reg16(e, 0x52) as u32;
        let (eva, evb) = ((ab & 31).min(16), (ab >> 8 & 31).min(16));
        let evy = (self.reg16(e, 0x54) as u32 & 31).min(16);
        let mode = cnt >> 6 & 3;
        let windowed = dispcnt >> 13 & 7 != 0;
        let semi = has_obj && self.obj.blends;
        let with3d = use3d && enabled[0];
        // La 3D se mêle à la couche du dessous si elle n'est pas opaque ; opaque, elle échappe aussi aux effets.
        let soft = with3d && (mode != 0 && cnt & 1 != 0 || gx.iter().fold(false, |s, &p| s | ((p >> 24).wrapping_sub(1) & 31 < 30)));
        let below = semi || soft || mode == 1;
        let tag = |n: u32| n << LAYER | (cnt >> n & 1) * FIRST | (cnt >> (8 + n) & 1) * SECOND;
        let backdrop = backdrop & 0x3F3F3F | tag(5);
        let mut top = [backdrop; W];
        let mut second = [backdrop; W];
        for p in (0..4u8).rev() {
            for n in (0..4).rev() {
                if !enabled[n] || self.reg16(e, 8 + 2 * n) as u8 & 3 != p {
                    continue;
                }
                let (tag, src) = (tag(n as u32), &self.bg[n]);
                let mut put = |x: usize, take: u32| {
                    if below {
                        second[x] = top[x] & take | second[x] & !take;
                    }
                    top[x] = (src[x] & 0x3F3F3F | tag) & take | top[x] & !take;
                };
                if windowed {
                    for x in 0..W {
                        put(x, (src[x] >> 31 & win[x] as u32 >> n & 1).wrapping_neg());
                    }
                } else {
                    for x in 0..W {
                        put(x, (src[x] >> 31).wrapping_neg());
                    }
                }
            }
            if has_obj && self.obj.from < self.obj.to {
                let tag = tag(4);
                let r = self.obj.from..self.obj.to;
                let it = top[r.clone()].iter_mut().zip(&mut second[r.clone()]).zip(&self.obj.color[r.clone()]).zip(&self.obj.prio[r.clone()]).zip(&win[r]);
                for ((((t, s), &c), &pr), &w) in it {
                    let take = ((pr == p) as u32 & w as u32 >> 4 & 1).wrapping_neg();
                    *s = *t & take | *s & !take;
                    *t = (c | tag) & take | *t & !take;
                }
            }
        }
        let mut out = [0u32; W];
        match mode {
            1 => {
                for x in 0..W {
                    let (a, b) = (top[x], second[x]);
                    let m = (a >> 28 & b >> 29 & win[x] as u32 >> 5 & 1).wrapping_neg();
                    out[x] = blend(a, b, eva, evb) & m | a & 0x3F3F3F & !m;
                }
            }
            2 | 3 => {
                for x in 0..W {
                    let a = top[x];
                    let m = (a >> 28 & win[x] as u32 >> 5 & 1).wrapping_neg();
                    out[x] = if mode == 2 { bright_up(a, evy) } else { bright_down(a, evy) } & m | a & 0x3F3F3F & !m;
                }
            }
            _ => {
                for x in 0..W {
                    out[x] = top[x] & 0x3F3F3F;
                }
            }
        }
        if semi {
            for x in self.obj.from..self.obj.to {
                let (a, b, al) = (top[x], second[x], self.obj.alpha[x] as u32);
                if a >> LAYER & 7 == 4 && (a & SEMI != 0 || al != 0) && b & SECOND != 0 {
                    let (ea, eb) = if al != 0 { (al, 16 - al) } else { (eva, evb) };
                    out[x] = blend(a, b, ea, eb);
                }
            }
        }
        if soft {
            let h = self.reg16(0, 0x10) as usize & 0x1FF;
            for x in 0..W {
                let (a, b) = (top[x], second[x]);
                let m = ((a >> LAYER & 7 == 0) as u32 & b >> 29 & 1).wrapping_neg();
                let al = (gx[(x + h) & 0xFF] >> 24 & 31) + 1;
                out[x] = blend5(a, b, al, 32 - al) & m | out[x] & !m;
            }
        }
        out
    }

    /// Le même calcul point par point. Avec `classify` (ligne sans la 3D, mots à remplir),
    /// la 3D étant tenue pour opaque partout : le rôle de la 3D dans chaque pixel (voir `layers`).
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, e: usize, dispcnt: u32, enabled: [bool; 4], win: &[u8; W], backdrop: u32, has_obj: bool, use3d: bool, gx: &[u32], mut classify: Option<(&[u32; W], &mut [u32; W])>) -> [u32; W] {
        let mut top = [backdrop; W];
        let mut second = [backdrop; W];
        let effects = self.reg16(e, 0x50) >> 6 & 3 != 0 || use3d || (has_obj && self.obj.blends);
        let plain = !effects && dispcnt >> 13 & 7 == 0;
        for p in (0..4u8).rev() {
            for n in (0..4).rev() {
                if !enabled[n] || self.reg16(e, 8 + 2 * n) as u8 & 3 != p {
                    continue;
                }
                let bit = 1u8 << n;
                let tag = (n as u32) << LAYER;
                let src = &self.bg[n];
                if plain {
                    // Ni fenêtre ni mélange : seul le plan du dessus compte.
                    for x in 0..W {
                        let c = src[x];
                        let take = (c >> 31).wrapping_neg();
                        top[x] = (c & 0x3F3F3F | tag) & take | top[x] & !take;
                    }
                    continue;
                }
                for x in 0..W {
                    let c = src[x];
                    let take = (c >> 31).wrapping_neg() & ((win[x] & bit != 0) as u32).wrapping_neg();
                    second[x] = top[x] & take | second[x] & !take;
                    top[x] = (c & 0x3F3F3F | tag) & take | top[x] & !take;
                }
            }
            if has_obj {
                for x in self.obj.from..self.obj.to {
                    if self.obj.prio[x] == p && win[x] & 16 != 0 {
                        second[x] = top[x];
                        top[x] = self.obj.color[x] | 4 << LAYER;
                    }
                }
            }
        }
        // Mélanges.
        let cnt = self.reg16(e, 0x50) as u32;
        let ab = self.reg16(e, 0x52) as u32;
        let (eva, evb) = ((ab & 31).min(16), (ab >> 8 & 31).min(16));
        let evy = (self.reg16(e, 0x54) as u32 & 31).min(16);
        let mode = cnt >> 6 & 3;
        let h3 = self.reg16(0, 0x10) as usize & 0x1FF;
        let mut out = [0u32; W];
        if mode == 0 && !use3d && !(has_obj && self.obj.blends) {
            for x in 0..W {
                out[x] = top[x] & 0x3F3F3F;
            }
            return out;
        }
        for x in 0..W {
            let (a, b) = (top[x], second[x]);
            // Rôle de la 3D (types de `compose.wgsl`) : type, couleur de l'autre couche, coefficients.
            let mut role = (0u32, 0u32, 0u32, 0u32);
            // Pixel ordinaire : ni objet translucide, ni 3D, ni première cible.
            if cnt >> (a >> LAYER & 7) & 1 == 0 && a & (4 << LAYER) != 0 && (a & SEMI == 0 && self.obj.alpha[x] == 0) {
                out[x] = a & 0x3F3F3F;
            } else {
                let (la, lb) = (a >> LAYER & 7, b >> LAYER & 7);
                let target2 = cnt >> (8 + lb) & 1 != 0;
                out[x] = if la == 4 && (a & SEMI != 0 || self.obj.alpha[x] != 0) && target2 {
                    let al = self.obj.alpha[x] as u32;
                    let (ea, eb) = if al != 0 { (al, 16 - al) } else { (eva, evb) };
                    if lb == 0 {
                        role = (5, a, ea, eb);
                    }
                    blend(a, b, ea, eb)
                } else if la == 0 && use3d && target2 {
                    // La 3D se mélange selon son opacité, jamais selon EVA et EVB.
                    let al = (gx[(x + h3) & 0xFF] >> 24 & 31) + 1;
                    role = (2, b, 0, 0);
                    blend5(a, b, al, 32 - al)
                } else if cnt >> la & 1 != 0 && win[x] & 32 != 0 {
                    match mode {
                        1 if target2 => {
                            if lb == 0 {
                                role = (5, a, eva, evb);
                            }
                            blend(a, b, eva, evb)
                        }
                        2 => {
                            role = (3, 0, evy, 0);
                            bright_up(a, evy)
                        }
                        3 => {
                            role = (4, 0, evy, 0);
                            bright_down(a, evy)
                        }
                        _ => {
                            role = (1, 0, 0, 0);
                            a
                        }
                    }
                } else {
                    role = (1, 0, 0, 0);
                    a
                } & 0x3F3F3F;
                // Types 1 à 4 : seulement si la 3D est la couche du dessus.
                if la != 0 && role.0 != 5 {
                    role.0 = 0;
                }
            }
            if let Some((without, kinds)) = &mut classify {
                let pack = |c: u32| c & 63 | (c >> 8 & 63) << 6 | (c >> 16 & 63) << 12;
                kinds[x] = match role.0 {
                    // La 3D ne colore pas le pixel : rien à dire s'il est le même sans elle.
                    0 if out[x] == without[x] => 0,
                    0 => 6 << 28 | pack(out[x]),
                    k => k << 28 | pack(role.1) | role.2 << 18 | role.3 << 23,
                };
            }
        }
        out
    }

    /// Couches permises par pixel : bits 0-3 fonds, 4 objets, 5 effets.
    fn windows(&self, e: usize, y: usize, dispcnt: u32, has_obj: bool) -> [u8; W] {
        if dispcnt >> 13 & 7 == 0 {
            return [0x3F; W];
        }
        let (inn, outn) = (self.reg16(e, 0x48), self.reg16(e, 0x4A));
        let mut w = [outn as u8 & 0x3F; W];
        if dispcnt & 0x8000 != 0 && has_obj {
            for (x, v) in w.iter_mut().enumerate() {
                if self.obj.window[x] {
                    *v = (outn >> 8) as u8 & 0x3F;
                }
            }
        }
        for n in [1usize, 0] {
            if dispcnt >> (13 + n) & 1 == 0 {
                continue;
            }
            let (h, v) = (self.reg16(e, 0x40 + 2 * n), self.reg16(e, 0x44 + 2 * n));
            let (y1, y2) = ((v >> 8) as usize, (v & 0xFF) as usize);
            let inside = if y1 <= y2 { y >= y1 && y < y2 } else { y >= y1 || y < y2 };
            if !inside {
                continue;
            }
            let (x1, x2) = ((h >> 8) as usize, (h & 0xFF) as usize);
            let bits = (inn >> (8 * n)) as u8 & 0x3F;
            if x1 <= x2 {
                w[x1..x2].fill(bits);
                // x2 = 0 avec x1 = 0 : fenêtre vide.
            } else {
                w[x1..].fill(bits);
                w[..x2].fill(bits);
            }
        }
        w
    }

    fn mosaic(&self, e: usize, obj: bool) -> (usize, usize) {
        let m = self.reg16(e, 0x4C) as usize;
        let m = if obj { m >> 8 } else { m };
        ((m & 15) + 1, (m >> 4 & 15) + 1)
    }

    fn zones<'a>(&self, e: usize, m: &'a Mem) -> (&'a Zone, &'a Zone) {
        if e == 0 {
            (&m.abg, &m.abgext)
        } else {
            (&m.bbg, &m.bbgext)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn text(&self, e: usize, n: usize, y: usize, m: &Mem, pal: &[u32], out: &mut [u32; W], dispcnt: u32, pals: &mut ExtPals) {
        let (z, ext) = self.zones(e, m);
        let cnt = self.reg16(e, 8 + 2 * n) as u32;
        let (hofs, vofs) = (self.reg16(e, 0x10 + 4 * n) as u32 & 0x1FF, self.reg16(e, 0x12 + 4 * n) as u32 & 0x1FF);
        let (mw, mh) = if cnt & 0x40 != 0 { self.mosaic(e, false) } else { (1, 1) };
        let y = (y - y % mh) as u32;
        let (cb, sb) = if e == 0 { ((dispcnt >> 24 & 7) << 16, (dispcnt >> 27 & 7) << 16) } else { (0, 0) };
        let chars = cb + (cnt >> 2 & 15) * 0x4000;
        let mut map = sb + (cnt >> 8 & 31) * 0x800;
        let (wide, tall) = (cnt & 0x4000 != 0, cnt & 0x8000 != 0);
        let ty = (y + vofs) & if tall { 511 } else { 255 };
        if ty >= 256 {
            map += if wide { 0x1000 } else { 0x800 };
        }
        let row = map + (ty >> 3 & 31) * 64;
        let deep = cnt & 0x80 != 0;
        let extpal = deep && dispcnt & 1 << 30 != 0;
        let slot = if n < 2 && cnt & 0x2000 != 0 { n + 2 } else { n };
        // Tuiles entières de huit pixels, décalées du reste du défilement.
        let mut buf = [0u32; W + 8];
        let fine = (hofs & 7) as usize;
        for (k, span) in buf.chunks_exact_mut(8).enumerate() {
            let tx = (hofs & !7).wrapping_add(k as u32 * 8) & if wide { 511 } else { 255 };
            let entry = m.r16(z.off(row + (tx >> 3 & 31) * 2 + if tx >= 256 { 0x800 } else { 0 })) as u32;
            let line = if entry & 0x800 != 0 { 7 - (ty & 7) } else { ty & 7 };
            let hflip = entry & 0x400 != 0;
            if deep {
                let at = z.off(chars + (entry & 0x3FF) * 64 + line * 8);
                let mut d = m.r32(at) as u64 | (m.r32(at + 4) as u64) << 32;
                if d == 0 {
                    continue;
                }
                if hflip {
                    d = d.swap_bytes();
                }
                if extpal {
                    let base = ext.off(slot as u32 * 0x2000 + (entry >> 12) * 512);
                    if self.reference {
                        for (i, o) in span.iter_mut().enumerate() {
                            let c = (d >> (8 * i)) as u8 as usize;
                            *o = (rgb6(m.r16(base + c * 2)) | OPAQUE) & ((c != 0) as u32).wrapping_neg();
                        }
                        continue;
                    }
                    let set = pals.get(m, base);
                    for (o, c) in span.iter_mut().zip(d.to_le_bytes()) {
                        *o = set[c as usize];
                    }
                } else {
                    for (i, o) in span.iter_mut().enumerate() {
                        let c = (d >> (8 * i)) as u8 as usize;
                        *o = pal[c] & ((c != 0) as u32).wrapping_neg();
                    }
                }
            } else {
                let mut d = m.r32(z.off(chars + (entry & 0x3FF) * 32 + line * 4));
                if d == 0 {
                    continue;
                }
                if hflip {
                    d = d.swap_bytes();
                    d = d >> 4 & 0x0F0F_0F0F | d << 4 & 0xF0F0_F0F0;
                }
                let bank = (entry >> 12) as usize * 16;
                let colors = &pal[bank..bank + 16];
                for (i, o) in span.iter_mut().enumerate() {
                    let c = (d >> (4 * i)) as usize & 15;
                    *o = colors[c] & ((c != 0) as u32).wrapping_neg();
                }
            }
        }
        out.copy_from_slice(&buf[fine..fine + W]);
        if mw > 1 {
            for x in 0..W {
                out[x] = out[x - x % mw];
            }
        }
    }

    /// Suite des points d'un fond affine : appelle `f(x, u, v)` (coordonnées entières).
    fn walk(&self, e: usize, n: usize, cnt: u32, out: &mut [u32; W], f: impl Fn(i32, i32) -> u32) {
        let b = n - 2;
        let (mw, mh) = if cnt & 0x40 != 0 { self.mosaic(e, false) } else { (1, 1) };
        let (mut u, mut v) = (self.affine[e][b * 2], self.affine[e][b * 2 + 1]);
        if mh > 1 {
            // Ligne de la mosaïque : recul au premier multiple.
            let back = self.mosaic_y[e][0] as i32 % mh as i32;
            u -= back * self.reg16(e, 0x22 + b * 0x10) as i16 as i32;
            v -= back * self.reg16(e, 0x26 + b * 0x10) as i16 as i32;
        }
        let (pa, pc) = (self.reg16(e, 0x20 + b * 0x10) as i16 as i32, self.reg16(e, 0x24 + b * 0x10) as i16 as i32);
        for x in 0..W {
            out[x] = if mw > 1 && x % mw != 0 { out[x - 1] } else { f(u >> 8, v >> 8) };
            u += pa;
            v += pc;
        }
    }

    /// Fond affine sans rotation, zoom ni mosaïque (le cas courant) : coordonnées entières du premier point
    /// de la ligne, les suivants étant à u + 1, même v.
    fn straight(&self, e: usize, n: usize, cnt: u32) -> Option<(i32, i32)> {
        let b = n - 2;
        let (pa, pc) = (self.reg16(e, 0x20 + b * 0x10) as i16 as i32, self.reg16(e, 0x24 + b * 0x10) as i16 as i32);
        (pa == 0x100 && pc == 0 && cnt & 0x40 == 0 && !self.reference).then(|| (self.affine[e][b * 2] >> 8, self.affine[e][b * 2 + 1] >> 8))
    }

    fn affine_bg(&self, e: usize, n: usize, m: &Mem, pal: &[u32], out: &mut [u32; W], dispcnt: u32) {
        let (z, _) = self.zones(e, m);
        let cnt = self.reg16(e, 8 + 2 * n) as u32;
        let (cb, sb) = if e == 0 { ((dispcnt >> 24 & 7) << 16, (dispcnt >> 27 & 7) << 16) } else { (0, 0) };
        let chars = cb + (cnt >> 2 & 15) * 0x4000;
        let map = sb + (cnt >> 8 & 31) * 0x800;
        let size = 128i32 << (cnt >> 14 & 3);
        let wrap = cnt & 0x2000 != 0;
        self.walk(e, n, cnt, out, |u, v| {
            if !wrap && (u < 0 || v < 0 || u >= size || v >= size) {
                return 0;
            }
            let (u, v) = ((u & (size - 1)) as u32, (v & (size - 1)) as u32);
            let t = m.r8(z.off(map + (v >> 3) * (size as u32 >> 3) + (u >> 3))) as u32;
            let c = m.r8(z.off(chars + t * 64 + (v & 7) * 8 + (u & 7))) as usize;
            if c == 0 {
                0
            } else {
                pal[c & 255]
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn extended(&self, e: usize, n: usize, m: &Mem, pal: &[u32], out: &mut [u32; W], dispcnt: u32, pals: &mut ExtPals) {
        let (z, ext) = self.zones(e, m);
        let cnt = self.reg16(e, 8 + 2 * n) as u32;
        let wrap = cnt & 0x2000 != 0;
        if cnt & 0x80 == 0 {
            let (cb, sb) = if e == 0 { ((dispcnt >> 24 & 7) << 16, (dispcnt >> 27 & 7) << 16) } else { (0, 0) };
            let chars = cb + (cnt >> 2 & 15) * 0x4000;
            let map = sb + (cnt >> 8 & 31) * 0x800;
            let size = 128i32 << (cnt >> 14 & 3);
            let extpal = dispcnt & 1 << 30 != 0;
            if let Some((u0, v)) = self.straight(e, n, cnt) {
                // Ligne droite : la carte et la ligne de la tuile lues une fois par tuile.
                if !wrap && (v < 0 || v >= size) {
                    out.fill(0);
                    return;
                }
                let v = (v & (size - 1)) as u32;
                let row = map + (v >> 3) * (size as u32 >> 3) * 2;
                let mut x = 0usize;
                while x < W {
                    let u = u0 + x as i32;
                    if !wrap && (u < 0 || u >= size) {
                        out[x] = 0;
                        x += 1;
                        continue;
                    }
                    let um = (u & (size - 1)) as u32;
                    let t = m.r16(z.off(row + (um >> 3) * 2)) as u32;
                    let py = if t & 0x800 != 0 { 7 - (v & 7) } else { v & 7 };
                    let at = z.off(chars + (t & 0x3FF) * 64 + py * 8);
                    let d = m.r32(at) as u64 | (m.r32(at + 4) as u64) << 32;
                    let flip = t & 0x400 != 0;
                    let base = if extpal { ext.off(n as u32 * 0x2000 + (t >> 12) * 512) } else { 0 };
                    // Jusqu'à la fin de la tuile (ou de la ligne).
                    let first = (um & 7) as usize;
                    let count = (8 - first).min(W - x);
                    let dst = &mut out[x..x + count];
                    x += count;
                    if d == 0 {
                        dst.fill(0);
                        continue;
                    }
                    let d = if flip { d.swap_bytes() } else { d } >> (8 * first);
                    if extpal {
                        let set = pals.get(m, base);
                        if let Ok(dst) = <&mut [u32; 8]>::try_from(&mut *dst) {
                            *dst = d.to_le_bytes().map(|c| set[c as usize]);
                        } else {
                            for (o, c) in dst.iter_mut().zip(d.to_le_bytes()) {
                                *o = set[c as usize];
                            }
                        }
                    } else {
                        for (k, o) in dst.iter_mut().enumerate() {
                            let c = (d >> (8 * k)) as u8 as usize;
                            *o = pal[c] & ((c != 0) as u32).wrapping_neg();
                        }
                    }
                }
                return;
            }
            self.walk(e, n, cnt, out, |u, v| {
                if !wrap && (u < 0 || v < 0 || u >= size || v >= size) {
                    return 0;
                }
                let (u, v) = ((u & (size - 1)) as u32, (v & (size - 1)) as u32);
                let t = m.r16(z.off(map + ((v >> 3) * (size as u32 >> 3) + (u >> 3)) * 2)) as u32;
                let px = if t & 0x400 != 0 { 7 - (u & 7) } else { u & 7 };
                let py = if t & 0x800 != 0 { 7 - (v & 7) } else { v & 7 };
                let c = m.r8(z.off(chars + (t & 0x3FF) * 64 + py * 8 + px)) as u32;
                if c == 0 {
                    0
                } else if extpal {
                    rgb6(m.r16(ext.off(n as u32 * 0x2000 + (t >> 12) * 512 + c * 2))) | OPAQUE
                } else {
                    pal[c as usize & 255]
                }
            });
            return;
        }
        let (w, h) = [(128i32, 128i32), (256, 256), (512, 256), (512, 512)][(cnt >> 14 & 3) as usize];
        let base = (cnt >> 8 & 31) * 0x4000;
        let direct = cnt & 4 != 0;
        if let Some((u0, v)) = self.straight(e, n, cnt) {
            // Ligne droite : une rangée de l'image, sans calcul de coordonnées par point.
            if !wrap && (v < 0 || v >= h) {
                out.fill(0);
                return;
            }
            let row = ((v & (h - 1)) * w) as u32;
            // Une rangée tient dans une page de la mémoire vidéo : lue d'un trait, reprise au début si elle boucle.
            let size = if direct { 2 } else { 1 };
            let row = z.off(base + row * size);
            let row = &m.bytes()[row..row + w as usize * size as usize];
            let mut x = 0usize;
            while x < W {
                let u = u0 + x as i32;
                if !wrap && !(0..w).contains(&u) {
                    let n = if u < 0 { (-u) as usize } else { W }.min(W - x);
                    out[x..x + n].fill(0);
                    x += n;
                    continue;
                }
                let u = (u & (w - 1)) as usize;
                let n = (w as usize - u).min(W - x);
                let dst = &mut out[x..x + n];
                x += n;
                if direct {
                    for (o, c) in dst.iter_mut().zip(row[u * 2..].chunks_exact(2)) {
                        let c = u16::from_le_bytes([c[0], c[1]]);
                        *o = (rgb6(c) | OPAQUE) & (c as u32 >> 15).wrapping_neg();
                    }
                } else {
                    for (o, &c) in dst.iter_mut().zip(&row[u..]) {
                        *o = pal[c as usize] & ((c != 0) as u32).wrapping_neg();
                    }
                }
            }
            return;
        }
        self.walk(e, n, cnt, out, |u, v| {
            if !wrap && (u < 0 || v < 0 || u >= w || v >= h) {
                return 0;
            }
            let i = ((v & (h - 1)) * w + (u & (w - 1))) as u32;
            if direct {
                let c = m.r16(z.off(base + i * 2));
                if c & 0x8000 != 0 {
                    rgb6(c) | OPAQUE
                } else {
                    0
                }
            } else {
                let c = m.r8(z.off(base + i)) as usize;
                if c == 0 {
                    0
                } else {
                    pal[c & 255]
                }
            }
        });
    }

    fn large(&self, e: usize, m: &Mem, pal: &[u32], out: &mut [u32; W]) {
        let cnt = self.reg16(e, 12) as u32;
        let (w, h) = if cnt & 0x4000 != 0 { (1024i32, 512i32) } else { (512, 1024) };
        let wrap = cnt & 0x2000 != 0;
        self.walk(e, 2, cnt, out, |u, v| {
            if !wrap && (u < 0 || v < 0 || u >= w || v >= h) {
                return 0;
            }
            let i = ((v & (h - 1)) * w + (u & (w - 1))) as u32;
            let c = m.r8(m.abg.off(i)) as usize;
            if c == 0 {
                0
            } else {
                pal[c & 255]
            }
        });
    }

    // --- Objets ---

    fn objects(&mut self, e: usize, y: usize, m: &Mem, pal: &[u32], oam: &[u8], dispcnt: u32) {
        let (z, ext) = if e == 0 { (&m.aobj, &m.aobjext) } else { (&m.bobj, &m.bobjext) };
        self.mosaic_y[e][0] = y as u32;
        let (mw, mh) = self.mosaic(e, true);
        let o = &mut *self.obj;
        o.prio.fill(4);
        o.alpha.fill(0);
        o.window.fill(false);
        o.from = W;
        o.to = 0;
        o.blends = false;
        const SIZES: [[(u32, u32); 4]; 3] = [[(8, 8), (16, 16), (32, 32), (64, 64)], [(16, 8), (32, 8), (32, 16), (64, 32)], [(8, 16), (8, 32), (16, 32), (32, 64)]];
        let opal = &pal[256..512];
        for i in 0..128 {
            let a0 = u16::from_le_bytes([oam[i * 8], oam[i * 8 + 1]]) as u32;
            // Aucun objet ne dépasse 128 lignes.
            if (y as u32).wrapping_sub(a0) & 0xFF >= 128 || a0 & 0x300 == 0x200 {
                continue;
            }
            let affine = a0 & 0x100 != 0;
            if !affine && a0 & 0x200 != 0 {
                continue;
            }
            let shape = (a0 >> 14) as usize;
            if shape == 3 {
                continue;
            }
            let a1 = get(oam, i * 8 + 2, 2);
            let (w, h) = SIZES[shape][(a1 >> 14) as usize];
            let dbl = affine && a0 & 0x200 != 0;
            let (bw, bh) = if dbl { (w * 2, h * 2) } else { (w, h) };
            let line = (y as u32).wrapping_sub(a0 & 0xFF) & 0xFF;
            if line >= bh {
                continue;
            }
            let x0 = (a1 & 0x1FF) as i32 - if a1 & 0x100 != 0 { 512 } else { 0 };
            if x0 + bw as i32 <= 0 {
                continue;
            }
            let a2 = get(oam, i * 8 + 4, 2);
            let mode = a0 >> 10 & 3; // 1 translucide, 2 fenêtre, 3 bitmap
            o.from = o.from.min(x0.clamp(0, W as i32) as usize);
            o.to = o.to.max((x0 + bw as i32).clamp(0, W as i32) as usize);
            o.blends |= mode == 1 || mode == 3;
            let mosaic = a0 & 0x1000 != 0;
            let line = if mosaic && mh > 1 { line.saturating_sub(y as u32 % mh as u32) } else { line };
            let deep = a0 & 0x2000 != 0;
            let prio = (a2 >> 10 & 3) as u8;
            let tile = a2 & 0x3FF;
            let palette = a2 >> 12;
            if mode == 3 && palette == 0 {
                continue;
            }
            // Position du départ et pas dans l'objet (8 bits de fraction).
            let (mut u, mut v, pa, pc) = if affine {
                let g = (a1 >> 9 & 31) as usize * 32;
                let p = |k: usize| get(oam, g + 6 + 8 * k, 2) as u16 as i16 as i32;
                let (pa, pb, pc, pd) = (p(0), p(1), p(2), p(3));
                let (cx, cy) = (bw as i32 / 2, bh as i32 / 2);
                let dy = line as i32 - cy;
                ((w as i32 / 2 << 8) - cx * pa + dy * pb, (h as i32 / 2 << 8) - cx * pc + dy * pd, pa, pc)
            } else {
                let vv = if a1 & 0x2000 != 0 { h - 1 - line } else { line } as i32;
                if a1 & 0x1000 != 0 {
                    ((w as i32 - 1) << 8, vv << 8, -256, 0)
                } else {
                    (0, vv << 8, 256, 0)
                }
            };
            // Rangement des tuiles.
            let (base, pitch, bitmap) = if mode == 3 {
                if dispcnt & 0x40 != 0 {
                    (tile * if dispcnt & 1 << 22 != 0 { 256 } else { 128 }, w * 2, true)
                } else if dispcnt & 0x20 != 0 {
                    ((tile & 0x1F) * 0x10 + (tile & 0x3E0) * 0x80, 512, true)
                } else {
                    ((tile & 0x0F) * 0x10 + (tile & 0x3F0) * 0x80, 256, true)
                }
            } else if dispcnt & 0x10 != 0 {
                (tile << (5 + (dispcnt >> 20 & 3)), w * if deep { 8 } else { 4 }, false)
            } else {
                (tile * 32, 1024, false)
            };
            // Objet ordinaire (ni rotation, ni mosaïque, ni image directe) : une rangée de tuiles, huit points à la fois.
            if !affine && !bitmap && !(mosaic && mw > 1) && !self.reference {
                let vv = (v >> 8) as u32;
                let flip = pa < 0;
                let extpal = deep && dispcnt & 0x8000_0000 != 0;
                let opal: &[u32] = if extpal {
                    self.ext.get(m, ext.off(palette * 512))
                } else if deep {
                    opal
                } else {
                    &opal[palette as usize * 16..][..16]
                };
                let row = base + (vv >> 3) * pitch + (vv & 7) * if deep { 8 } else { 4 };
                for t in 0..w / 8 {
                    let x = x0 + t as i32 * 8;
                    if x <= -8 || x >= W as i32 {
                        continue;
                    }
                    let tile = if flip { w / 8 - 1 - t } else { t };
                    let d = if deep {
                        let at = z.off(row + tile * 64);
                        m.r32(at) as u64 | (m.r32(at + 4) as u64) << 32
                    } else {
                        // Quatre bits par point, écartés sur huit.
                        let d = m.r32(z.off(row + tile * 32)) as u64;
                        let d = (d | d << 16) & 0x0000_FFFF_0000_FFFF;
                        let d = (d | d << 8) & 0x00FF_00FF_00FF_00FF;
                        (d | d << 4) & 0x0F0F_0F0F_0F0F_0F0F
                    };
                    if d == 0 {
                        continue;
                    }
                    let d = if flip { d.swap_bytes() } else { d };
                    for k in (-x).max(0)..(W as i32 - x).min(8) {
                        let c = (d >> (8 * k)) as u8 as usize;
                        let x = (x + k) as usize;
                        if c == 0 {
                            continue;
                        }
                        if mode == 2 {
                            o.window[x] = true;
                        } else if prio < o.prio[x] {
                            o.prio[x] = prio;
                            o.color[x] = opal[c] & 0x3F3F3F | if mode == 1 { SEMI } else { 0 };
                            o.alpha[x] = 0;
                        }
                    }
                }
                continue;
            }
            for dx in 0..bw as i32 {
                let x = x0 + dx;
                if (0..W as i32).contains(&x) {
                    let (mut uu, vv) = (u, v);
                    if mosaic && mw > 1 {
                        uu -= pa * (x % mw as i32).min(dx);
                    }
                    let (px, py) = (uu >> 8, vv >> 8);
                    if px >= 0 && py >= 0 && px < w as i32 && py < h as i32 {
                        let (px, py) = (px as u32, py as u32);
                        let x = x as usize;
                        let color = if bitmap {
                            let c = m.r16(z.off(base + py * pitch + px * 2));
                            if c & 0x8000 != 0 {
                                rgb6(c) | OPAQUE
                            } else {
                                0
                            }
                        } else if deep {
                            let c = m.r8(z.off(base + (py >> 3) * pitch + (px >> 3) * 64 + (py & 7) * 8 + (px & 7))) as u32;
                            if c == 0 {
                                0
                            } else if dispcnt & 0x8000_0000 != 0 {
                                rgb6(m.r16(ext.off(palette * 512 + c * 2))) | OPAQUE
                            } else {
                                opal[c as usize & 255]
                            }
                        } else {
                            let b = m.r8(z.off(base + (py >> 3) * pitch + (px >> 3) * 32 + (py & 7) * 4 + (px & 7) / 2)) as u32;
                            let c = b >> ((px & 1) * 4) & 15;
                            if c == 0 {
                                0
                            } else {
                                opal[(palette * 16 + c) as usize & 255]
                            }
                        };
                        if color != 0 {
                            if mode == 2 {
                                o.window[x] = true;
                            } else if prio < o.prio[x] {
                                o.prio[x] = prio;
                                o.color[x] = color & 0x3F3F3F | if mode == 1 { SEMI } else { 0 };
                                o.alpha[x] = if mode == 3 { palette as u8 + 1 } else { 0 };
                            }
                        }
                    }
                }
                u += pa;
                v += pc;
            }
        }
    }
}

/// Mélanges : rouge et bleu ensemble, vert à part (16 bits par composante, sans débordement).
#[inline(always)]
fn parts(c: u32) -> (u32, u32) {
    (c & 0x3F_003F, c >> 8 & 63)
}
#[inline(always)]
fn blend(a: u32, b: u32, ea: u32, eb: u32) -> u32 {
    let ((ar, ag), (br, bg)) = (parts(a), parts(b));
    let rb = (ar * ea + br * eb + 0x8_0008) >> 4 & 0x7F_007F;
    let g = (ag * ea + bg * eb + 8) >> 4;
    // 63 au plus : le bit 6 remplit les six autres.
    let cap = |v: u32| (v | (v & 0x40_0040) - (v >> 6 & 0x1_0001)) & 0x3F_003F;
    cap(rb) | cap(g) << 8
}
#[inline(always)]
fn blend5(a: u32, b: u32, ea: u32, eb: u32) -> u32 {
    let ((ar, ag), (br, bg)) = (parts(a), parts(b));
    (ar * ea + br * eb + 0x10_0010) >> 5 & 0x3F_003F | (ag * ea + bg * eb + 16) >> 5 << 8
}
#[inline(always)]
fn bright_up(c: u32, f: u32) -> u32 {
    let (r, g) = parts(c);
    (r + (((0x3F_003F - r) * f + 0x8_0008) >> 4 & 0x3F_003F)) | (g + (((63 - g) * f + 8) >> 4)) << 8
}
#[inline(always)]
fn bright_down(c: u32, f: u32) -> u32 {
    let (r, g) = parts(c);
    (r - ((r * f + 0x7_0007) >> 4 & 0x3F_003F)) | (g - ((g * f + 7) >> 4)) << 8
}

#[cfg(test)]
mod tests {
    use super::*;

    struct R(u64);
    impl R {
        fn n(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 20) as u32) % n
        }
    }

    #[test]
    fn melanges() {
        // Formules composante par composante.
        let each = |f: &dyn Fn(u32) -> u32| f(0) | f(8) << 8 | f(16) << 16;
        let mut r = R(0x1234_5678_9ABC_DEF1);
        for _ in 0..200_000 {
            let (a, b) = (r.n(1 << 30), r.n(1 << 30));
            let (ea, eb, al) = (r.n(17), r.n(17), r.n(32) + 1);
            let p = |c: u32, s: u32| c >> s & 63;
            assert_eq!(blend(a, b, ea, eb), each(&|s| ((p(a, s) * ea + p(b, s) * eb + 8) >> 4).min(63)));
            assert_eq!(blend5(a, b, al, 32 - al), each(&|s| ((p(a, s) * al + p(b, s) * (32 - al) + 16) >> 5).min(63)));
            assert_eq!(bright_up(a, ea), each(&|s| p(a, s) + (((63 - p(a, s)) * ea + 8) >> 4)));
            assert_eq!(bright_down(a, ea), each(&|s| p(a, s) - ((p(a, s) * ea + 7) >> 4)));
        }
    }

    /// Lignes au hasard (réglages, mémoire, objets, 3D) : les chemins rapides donnent ce que donnent les généraux.
    #[test]
    fn lignes() {
        let mut r = R(0xA5A5_1234_0F0F_7777);
        let mut m = Mem::new();
        let len = m.bytes().len();
        for (i, b) in m.bytes_mut().iter_mut().enumerate() {
            // Moitié de tuiles vides ou presque.
            *b = if i / 64 % 3 == 0 { 0 } else { r.n(256) as u8 };
        }
        // Zones réparties sur des pages de la mémoire vidéo.
        let pages = (len / 0x4000) as u32;
        for z in [&mut m.abg, &mut m.bbg, &mut m.aobj, &mut m.bobj, &mut m.abgext, &mut m.bbgext, &mut m.aobjext, &mut m.bobjext] {
            for a in &mut z.at {
                *a = r.n(pages - 1) * 0x4000;
            }
        }
        let (mut a, mut b) = (Gpu::new(), Gpu::new());
        b.reference = true;
        let (mut pal, mut oam) = (vec![0u8; 0x800], vec![0u8; 0x800]);
        let mut kinds = [0u32; 4];
        for t in 0..12_000u32 {
            if t % 16 == 0 {
                pal.iter_mut().for_each(|p| *p = r.n(256) as u8);
                for o in oam.chunks_exact_mut(8) {
                    (0..8).for_each(|k| o[k] = r.n(256) as u8);
                    // Pas trop de rotations, petits pas.
                    if r.n(4) != 0 {
                        o[1] &= !1;
                    }
                    o[6] = r.n(3) as u8;
                    o[7] = 1;
                }
            }
            let gx: Vec<u32> = {
                let k = r.n(3);
                (0..W).map(|_| r.n(1 << 24) & 0x3F3F3F | match k { 0 => r.n(2) * 31, 1 => r.n(32), _ => 31 } << 24).collect()
            };
            for e in 0..2 {
                let mut regs = [0u8; 0x70];
                regs.iter_mut().for_each(|v| *v = r.n(256) as u8);
                regs[0] = regs[0] & !0x87 | r.n(7) as u8;
                regs[2] = regs[2] & !3 | 1;
                if r.n(2) == 0 {
                    regs[1] &= 0x1F;
                }
                for bg in [0x20, 0x30] {
                    if r.n(4) != 0 {
                        regs[bg..bg + 8].copy_from_slice(&[0, 1, 0, 0, 0, 0, 0, 1]);
                    }
                }
                // Forces des mélanges : souvent dans les bornes.
                if r.n(3) != 0 {
                    regs[0x52] &= 15;
                    regs[0x53] &= 15;
                }
                for g in [&mut a, &mut b] {
                    g.regs[e] = regs;
                }
                for k in 0..4 {
                    let v = (r.n(1 << 18) as i32) - (1 << 17);
                    a.affine[e][k] = v;
                    b.affine[e][k] = v;
                }
                kinds[regs[0x50] as usize >> 6] += 1;
            }
            let y = r.n(192) as usize;
            for g in [&mut a, &mut b] {
                g.line(y, &mut m, &pal, true, &oam, &gx);
            }
            for s in [0, W * H] {
                let l = s + y * W..s + y * W + W;
                let bad = a.frame[l.clone()].iter().zip(&b.frame[l]).position(|(x, y)| x != y);
                assert!(bad.is_none(), "essai {t}, écran {}, point {bad:?}, réglages {:02x?}", s != 0, a.regs);
            }
        }
        assert!(kinds.iter().all(|&k| k > 1000));
    }
}
