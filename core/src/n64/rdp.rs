//! RDP de la Nintendo 64 (dessin en logiciel) : triangles (bords, couleur, texture avec perspective,
//! profondeur), rectangles texturés (modes copie et normal), remplissage, chargements en TMEM (blocs,
//! tuiles, palettes), formats de texture, combineur de couleurs (un ou deux cycles), mélangeur, test
//! d'alpha et tampon de profondeur. Écrit dans l'image en RDRAM que le VI affiche.
//!
//! Approximations de cette première version : pas d'anticrénelage (couverture), filtrage au plus proche,
//! profondeur stockée sous une forme linéaire (et non flottante), pas de niveaux de détail.

#[derive(Clone, Copy, Default)]
struct Tile {
    format: u32,
    size: u32,
    line: u32,
    tmem: u32,
    palette: u32,
    ct: bool,
    mt: bool,
    mask_t: u32,
    shift_t: u32,
    cs: bool,
    ms: bool,
    mask_s: u32,
    shift_s: u32,
    sl: u32,
    tl: u32,
    sh: u32,
    th: u32,
}

#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
struct Image {
    format: u32,
    size: u32,
    width: u32,
    addr: u32,
}

#[derive(Clone)]
pub struct Rdp {
    color_image: Image,
    tex_image: Image,
    z_addr: u32,
    tiles: [Tile; 8],
    tmem: Vec<u8>,
    combine: u64,
    /// Sélecteurs du combineur décodés (cycle 0, cycle 1) : A, B, C, D pour la couleur puis l'alpha.
    cc: [[u32; 8]; 2],
    modes: u64,
    fill_color: u32,
    fog: [i32; 4],
    blend: [i32; 4],
    prim: [i32; 4],
    env: [i32; 4],
    prim_lod_frac: i32,
    prim_z: u32,
    scissor: (i32, i32, i32, i32),
    pub pixels: u64,
}

impl Default for Rdp {
    fn default() -> Self {
        Rdp {
            color_image: Image::default(),
            tex_image: Image::default(),
            z_addr: 0,
            tiles: [Tile::default(); 8],
            tmem: vec![0; 4096],
            combine: 0,
            cc: [[0; 8]; 2],
            modes: 0,
            fill_color: 0,
            fog: [0; 4],
            blend: [0; 4],
            prim: [0; 4],
            env: [0; 4],
            prim_lod_frac: 0,
            prim_z: 0,
            scissor: (0, 0, 320 << 2, 240 << 2),
            pixels: 0,
        }
    }
}

/// Entrées d'un pixel pour le combineur et le mélangeur.
struct Inputs {
    shade: [i32; 4],
    tex0: [i32; 4],
    tex1: [i32; 4],
}

/// Sonde de débogage (N64_RDP_PROBE=x,y) : journalise chaque écriture de ce pixel.
fn probe() -> Option<(i32, i32)> {
    static P: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("N64_RDP_PROBE").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

/// Débogage (N64_WIRE) : bords des triangles en magenta.
fn wire() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var_os("N64_WIRE").is_some())
}

fn rgba32(c: u32) -> [i32; 4] {
    [(c >> 24) as i32 & 0xFF, (c >> 16) as i32 & 0xFF, (c >> 8) as i32 & 0xFF, c as i32 & 0xFF]
}

fn from5551(c: u16) -> [i32; 4] {
    let e = |v: u16| ((v << 3) | (v >> 2)) as i32;
    [e((c >> 11) & 31), e((c >> 6) & 31), e((c >> 1) & 31), if c & 1 != 0 { 255 } else { 0 }]
}

fn to5551(c: [i32; 4]) -> u16 {
    let q = |v: i32| (v.clamp(0, 255) as u16) >> 3;
    (q(c[0]) << 11) | (q(c[1]) << 6) | (q(c[2]) << 1) | (c[3] >= 128 || true) as u16
}

impl Rdp {
    /// Une commande (mots de 64 bits) ; vrai pour « sync full » (fin de liste : interruption DP).
    pub fn command(&mut self, w: &[u64], rdram: &mut [u8]) -> bool {
        let cmd = ((w[0] >> 56) & 0x3F) as u32;
        let w0 = w[0];
        match cmd {
            0x08..=0x0F => self.triangle(cmd, w, rdram),
            0x24 | 0x25 => self.tex_rect(w0, w[1], cmd == 0x25, rdram),
            0x29 => {
                if probe().is_some() {
                    eprintln!("probe sync_full");
                }
                return true;
            }
            0x2D => {
                self.scissor = (((w0 >> 44) & 0xFFF) as i32, ((w0 >> 32) & 0xFFF) as i32, ((w0 >> 12) & 0xFFF) as i32, (w0 & 0xFFF) as i32);
            }
            0x2E => self.prim_z = ((w0 >> 16) & 0xFFFF) as u32,
            0x2F => self.modes = w0 & 0x00FF_FFFF_FFFF_FFFF,
            0x30 => self.load_tlut(w0, rdram),
            0x32 => {
                let t = &mut self.tiles[((w0 >> 24) & 7) as usize];
                t.sl = ((w0 >> 44) & 0xFFF) as u32;
                t.tl = ((w0 >> 32) & 0xFFF) as u32;
                t.sh = ((w0 >> 12) & 0xFFF) as u32;
                t.th = (w0 & 0xFFF) as u32;
            }
            0x33 => self.load_block(w0, rdram),
            0x34 => self.load_tile(w0, rdram),
            0x35 => {
                let t = &mut self.tiles[((w0 >> 24) & 7) as usize];
                t.format = ((w0 >> 53) & 7) as u32;
                t.size = ((w0 >> 51) & 3) as u32;
                t.line = ((w0 >> 41) & 0x1FF) as u32;
                t.tmem = ((w0 >> 32) & 0x1FF) as u32;
                t.palette = ((w0 >> 20) & 15) as u32;
                t.ct = w0 & (1 << 19) != 0;
                t.mt = w0 & (1 << 18) != 0;
                t.mask_t = ((w0 >> 14) & 15) as u32;
                t.shift_t = ((w0 >> 10) & 15) as u32;
                t.cs = w0 & (1 << 9) != 0;
                t.ms = w0 & (1 << 8) != 0;
                t.mask_s = ((w0 >> 4) & 15) as u32;
                t.shift_s = (w0 & 15) as u32;
            }
            0x36 => self.fill_rect(w0, rdram),
            0x37 => self.fill_color = w0 as u32,
            0x38 => self.fog = rgba32(w0 as u32),
            0x39 => self.blend = rgba32(w0 as u32),
            0x3A => {
                self.prim = rgba32(w0 as u32);
                self.prim_lod_frac = ((w0 >> 32) & 0xFF) as i32;
            }
            0x3B => self.env = rgba32(w0 as u32),
            0x3C => {
                self.combine = w0 & 0x00FF_FFFF_FFFF_FFFF;
                let c = self.combine;
                let f = |hi: u32, bits: u32| ((c >> hi) & ((1 << bits) - 1)) as u32;
                self.cc = [
                    [f(52, 4), f(28, 4), f(47, 5), f(15, 3), f(44, 3), f(12, 3), f(41, 3), f(9, 3)],
                    [f(37, 4), f(24, 4), f(32, 5), f(6, 3), f(21, 3), f(3, 3), f(18, 3), f(0, 3)],
                ];
            }
            0x3D | 0x3F => {
                let img = Image { format: ((w0 >> 53) & 7) as u32, size: ((w0 >> 51) & 3) as u32, width: ((w0 >> 32) & 0x3FF) as u32 + 1, addr: (w0 & 0x03FF_FFFF) as u32 };
                if cmd == 0x3D {
                    self.tex_image = img;
                } else {
                    self.color_image = img;
                }
            }
            0x3E => self.z_addr = (w0 & 0x03FF_FFFF) as u32,
            _ => {}
        }
        false
    }

    fn cycle_type(&self) -> u32 {
        ((self.modes >> 52) & 3) as u32
    }

    // --- Chargements en TMEM ---

    fn tex_byte(&self, rdram: &[u8], a: u32) -> u8 {
        rdram[(a as usize) & (rdram.len() - 1)]
    }

    fn load_block(&mut self, w0: u64, rdram: &[u8]) {
        if probe().is_some() {
            eprintln!("probe load {} w0={w0:016x} img={:x} w={} sz={}", if true { "block" } else { "tile" }, self.tex_image.addr, self.tex_image.width, self.tex_image.size);
        }
        let tile = self.tiles[((w0 >> 24) & 7) as usize];
        let sl = ((w0 >> 44) & 0xFFF) as u32;
        let tl = ((w0 >> 32) & 0xFFF) as u32;
        let sh = ((w0 >> 12) & 0xFFF) as u32;
        let img = self.tex_image;
        let bpp_x2 = [1u32, 2, 4, 8][img.size as usize];
        let texels = sh.saturating_sub(sl) + 1;
        let bytes = (texels * bpp_x2).div_ceil(2);
        let start = img.addr + ((tl * img.width + sl) * bpp_x2) / 2;
        let dst = tile.tmem * 8;
        // Compteur de lignes (dxt, 1.11) : les mots de 64 bits des lignes impaires sont rangés avec leurs
        // moitiés de 32 bits échangées, comme le fait le RDP (sauf texels de 32 bits).
        let dxt = (w0 & 0xFFF) as u32;
        let mut t = 0u32;
        let words = bytes.div_ceil(8).min(512);
        for wi in 0..words {
            let sw = if (t >> 11) & 1 != 0 { 4 } else { 0 };
            if img.size == 3 {
                // Texels de 32 bits : rouge et vert dans la moitié basse de la TMEM, bleu et alpha dans
                // la haute, deux octets par texel dans chacune.
                for k in 0..2u32 {
                    let src = start + wi * 8 + k * 4;
                    let a = ((dst + wi * 4 + ((k * 2) ^ sw)) & 0x7FF) as usize;
                    self.tmem[a] = self.tex_byte(rdram, src);
                    self.tmem[a + 1] = self.tex_byte(rdram, src + 1);
                    self.tmem[a | 0x800] = self.tex_byte(rdram, src + 2);
                    self.tmem[(a | 0x800) + 1] = self.tex_byte(rdram, src + 3);
                }
            } else {
                for j in 0..8u32 {
                    let b = self.tex_byte(rdram, start + wi * 8 + j);
                    self.tmem[((dst + wi * 8 + (j ^ sw)) & 0xFFF) as usize] = b;
                }
            }
            t = t.wrapping_add(dxt);
        }
    }

    fn load_tile(&mut self, w0: u64, rdram: &[u8]) {
        if probe().is_some() {
            eprintln!("probe load {} w0={w0:016x} img={:x} w={} sz={}", if false { "block" } else { "tile" }, self.tex_image.addr, self.tex_image.width, self.tex_image.size);
        }
        let ti = ((w0 >> 24) & 7) as usize;
        let sl = ((w0 >> 44) & 0xFFF) as u32 >> 2;
        let tl = ((w0 >> 32) & 0xFFF) as u32 >> 2;
        let sh = ((w0 >> 12) & 0xFFF) as u32 >> 2;
        let th = (w0 & 0xFFF) as u32 >> 2;
        {
            let t = &mut self.tiles[ti];
            t.sl = (sl << 2) as u32;
            t.tl = (tl << 2) as u32;
            t.sh = (sh << 2) as u32;
            t.th = (th << 2) as u32;
        }
        let tile = self.tiles[ti];
        let img = self.tex_image;
        let bpp_x2 = [1u32, 2, 4, 8][img.size as usize];
        let row_bytes = ((sh - sl + 1) * bpp_x2).div_ceil(2);
        for y in tl..=th {
            let src = img.addr + ((y * img.width + sl) * bpp_x2) / 2;
            let dst = tile.tmem * 8 + (y - tl) * tile.line * 8;
            // Lignes impaires : moitiés de 32 bits échangées dans la TMEM (rétabli à la lecture).
            let sw = if (y - tl) & 1 != 0 { 4 } else { 0 };
            if img.size == 3 {
                // Texels de 32 bits répartis sur les deux moitiés de la TMEM (voir load_block).
                for k in 0..(sh - sl + 1) {
                    let a = ((dst + ((k * 2) ^ sw)) & 0x7FF) as usize;
                    let p = src + k * 4;
                    self.tmem[a] = self.tex_byte(rdram, p);
                    self.tmem[a + 1] = self.tex_byte(rdram, p + 1);
                    self.tmem[a | 0x800] = self.tex_byte(rdram, p + 2);
                    self.tmem[(a | 0x800) + 1] = self.tex_byte(rdram, p + 3);
                }
                continue;
            }
            for i in 0..row_bytes {
                let b = self.tex_byte(rdram, src + i);
                self.tmem[((dst + (i ^ sw)) & 0xFFF) as usize] = b;
            }
        }
    }

    fn load_tlut(&mut self, w0: u64, rdram: &[u8]) {
        let tile = self.tiles[((w0 >> 24) & 7) as usize];
        let sl = ((w0 >> 44) & 0xFFF) as u32 >> 2;
        let sh = ((w0 >> 12) & 0xFFF) as u32 >> 2;
        let img = self.tex_image;
        let dst = tile.tmem * 8;
        for i in 0..=(sh.saturating_sub(sl)).min(255) {
            let a = img.addr + (sl + i) * 2;
            let (hi, lo) = (self.tex_byte(rdram, a), self.tex_byte(rdram, a + 1));
            // Chaque entrée est répétée quatre fois (mot de 64 bits).
            for k in 0..4 {
                let o = ((dst + i * 8 + k * 2) & 0xFFF) as usize;
                self.tmem[o] = hi;
                self.tmem[(o + 1) & 0xFFF] = lo;
            }
        }
    }

    // --- Échantillonnage ---

    fn wrap(v: i32, mask: u32, mirror: bool, clamp: bool, max: i32) -> i32 {
        let mut v = v;
        if clamp || mask == 0 {
            v = v.clamp(0, max.max(0));
        }
        if mask != 0 {
            let m = 1i32 << mask;
            if mirror && (v & m) != 0 {
                v = !v;
            }
            v &= m - 1;
        }
        v
    }

    /// Texel de la tuile `ti` en (s, t), coordonnées en texels (déjà décalées).
    fn texel(&self, ti: usize, s: i32, t: i32) -> [i32; 4] {
        let tile = &self.tiles[ti];
        let base = (tile.tmem * 8) as usize;
        let line = (tile.line * 8) as usize;
        let (s, t) = (s as usize, t as usize);
        // Lignes impaires rangées avec leurs mots de 32 bits échangés (texels de 32 bits à part).
        let sw = if t & 1 != 0 { 4 } else { 0 };
        let row = base + t * line;
        let rd = |o: usize| self.tmem[(row + (o.wrapping_sub(row) ^ sw)) & 0xFFF];
        let rd16 = |o: usize| ((rd(o) as u16) << 8) | rd(o + 1) as u16;
        let tlut = |idx: usize| -> [i32; 4] {
            let a = (0x800 + idx * 8) & 0xFFF;
            let c = ((self.tmem[a] as u16) << 8) | self.tmem[a + 1] as u16;
            if (self.modes >> 46) & 1 != 0 {
                let i = (c >> 8) as i32;
                [i, i, i, (c & 0xFF) as i32]
            } else {
                from5551(c)
            }
        };
        let tlut_on = (self.modes >> 47) & 1 != 0;
        match (tile.format, tile.size) {
            (0, 2) => from5551(rd16(base + t * line + s * 2)),
            (0, 3) => {
                let a = (row + ((s * 2) ^ sw)) & 0x7FF;
                [self.tmem[a] as i32, self.tmem[a + 1] as i32, self.tmem[a | 0x800] as i32, self.tmem[(a | 0x800) + 1] as i32]
            }
            (2, 0) | (_, 0) if tile.format == 2 || tlut_on && tile.size == 0 => {
                let b = rd(base + t * line + s / 2);
                let idx = if s & 1 == 0 { b >> 4 } else { b & 15 };
                tlut((tile.palette as usize) * 16 + idx as usize)
            }
            (2, 1) => tlut(rd(base + t * line + s) as usize),
            (3, 0) => {
                let b = rd(base + t * line + s / 2);
                let v = if s & 1 == 0 { b >> 4 } else { b & 15 };
                let i = ((v >> 1) * 0x24 + ((v >> 1) >> 1)) as i32;
                [i.min(255), i.min(255), i.min(255), if v & 1 != 0 { 255 } else { 0 }]
            }
            (3, 1) => {
                let b = rd(base + t * line + s);
                let i = ((b >> 4) * 17) as i32;
                [i, i, i, ((b & 15) * 17) as i32]
            }
            (3, 2) => {
                let c = rd16(base + t * line + s * 2);
                let i = (c >> 8) as i32;
                [i, i, i, (c & 0xFF) as i32]
            }
            (4, 0) => {
                let b = rd(base + t * line + s / 2);
                let v = (if s & 1 == 0 { b >> 4 } else { b & 15 }) as i32 * 17;
                [v, v, v, v]
            }
            (4, 1) | (2, _) => {
                let v = rd(base + t * line + s) as i32;
                if tlut_on {
                    tlut(v as usize)
                } else {
                    [v, v, v, v]
                }
            }
            (_, 1) => {
                let v = rd(base + t * line + s) as i32;
                [v, v, v, v]
            }
            _ => from5551(rd16(base + t * line + s * 2)),
        }
    }

    /// Texel de la tuile pour des coordonnées s, t en 10.5 (32 = un texel).
    fn sample(&self, ti: usize, s: i32, t: i32) -> [i32; 4] {
        let tile = &self.tiles[ti];
        let shift = |v: i32, sh: u32| -> i32 {
            if sh == 0 {
                v
            } else if sh <= 10 {
                v >> sh
            } else {
                v << (16 - sh)
            }
        };
        let s = shift(s, tile.shift_s) - ((tile.sl as i32) << 3);
        let t = shift(t, tile.shift_t) - ((tile.tl as i32) << 3);
        let (si, ti_) = (s >> 5, t >> 5);
        let max_s = ((tile.sh as i32) - (tile.sl as i32)) >> 2;
        let max_t = ((tile.th as i32) - (tile.tl as i32)) >> 2;
        let (mask_s, ms, cs, mask_t, mt, ct) = (tile.mask_s, tile.ms, tile.cs, tile.mask_t, tile.mt, tile.ct);
        let ws = |v: i32| Self::wrap(v, mask_s, ms, cs, max_s);
        let wt = |v: i32| Self::wrap(v, mask_t, mt, ct, max_t);
        // Filtrage bilinéaire demandé (hors mode copie) : quatre texels voisins pondérés.
        if (self.modes >> 45) & 1 != 0 && self.cycle_type() < 2 {
            let (fs, ft) = (s & 31, t & 31);
            let (s0, s1, t0, t1) = (ws(si), ws(si + 1), wt(ti_), wt(ti_ + 1));
            let a = self.texel(ti, s0, t0);
            let b = self.texel(ti, s1, t0);
            let c = self.texel(ti, s0, t1);
            let d = self.texel(ti, s1, t1);
            let mut out = [0; 4];
            for k in 0..4 {
                let top = a[k] * (32 - fs) + b[k] * fs;
                let bot = c[k] * (32 - fs) + d[k] * fs;
                out[k] = (top * (32 - ft) + bot * ft) >> 10;
            }
            return out;
        }
        self.texel(ti, ws(si), wt(ti_))
    }

    // --- Combineur et mélangeur ---

    fn combine(&self, cycle: usize, combined: [i32; 4], inp: &Inputs) -> [i32; 4] {
        let [sa_r, sb_r, mul_r, add_r, sa_a, sb_a, mul_a, add_a] = self.cc[cycle];
        let common = |i: u32| -> Option<[i32; 4]> {
            Some(match i {
                0 => combined,
                1 => inp.tex0,
                2 => inp.tex1,
                3 => self.prim,
                4 => inp.shade,
                5 => self.env,
                _ => return None,
            })
        };
        let full = [255; 4];
        let zero = [0; 4];
        let a = match sa_r {
            6 => full,
            7 => zero,
            i => common(i).unwrap_or(zero),
        };
        let b = common(sb_r).unwrap_or(zero);
        let m: [i32; 4] = match mul_r {
            7 => [combined[3]; 4],
            8 => [inp.tex0[3]; 4],
            9 => [inp.tex1[3]; 4],
            10 => [self.prim[3]; 4],
            11 => [inp.shade[3]; 4],
            12 => [self.env[3]; 4],
            13 => [255; 4],
            14 => [self.prim_lod_frac; 4],
            i => common(i).unwrap_or(zero),
        };
        let d = match add_r {
            6 => full,
            7 => zero,
            i => common(i).unwrap_or(zero),
        };
        let alpha_in = |i: u32| -> i32 {
            match i {
                0 => combined[3],
                1 => inp.tex0[3],
                2 => inp.tex1[3],
                3 => self.prim[3],
                4 => inp.shade[3],
                5 => self.env[3],
                6 => 255,
                _ => 0,
            }
        };
        let am = match mul_a {
            0 => 255,
            6 => self.prim_lod_frac,
            7 => 0,
            i => alpha_in(i),
        };
        let mut out = [0i32; 4];
        for k in 0..3 {
            let mm = m[k] + (m[k] >> 7);
            out[k] = (((a[k] - b[k]) * mm) >> 8) + d[k];
        }
        let mm = am + (am >> 7);
        out[3] = (((alpha_in(sa_a) - alpha_in(sb_a)) * mm) >> 8) + alpha_in(add_a);
        out.map(|v| v.clamp(0, 255))
    }

    fn blend_pixel(&self, cycle: usize, pix: [i32; 4], mem: [i32; 4], shade_a: i32) -> [i32; 4] {
        let m = self.modes;
        let sh = if cycle == 0 { 0 } else { 2 };
        let p_sel = ((m >> (30 - sh)) & 3) as u32;
        let a_sel = ((m >> (26 - sh)) & 3) as u32;
        let m_sel = ((m >> (22 - sh)) & 3) as u32;
        let b_sel = ((m >> (18 - sh)) & 3) as u32;
        let col = |s: u32| match s {
            0 => pix,
            1 => mem,
            2 => self.blend,
            _ => self.fog,
        };
        let a = match a_sel {
            0 => pix[3],
            1 => self.fog[3],
            2 => shade_a,
            _ => 0,
        };
        let b = match b_sel {
            0 => 255 - a,
            1 => mem[3],
            2 => 255,
            _ => 0,
        };
        let (p, mc) = (col(p_sel), col(m_sel));
        let sum = (a + b).max(1);
        let mut out = [0; 4];
        for k in 0..3 {
            out[k] = ((p[k] * a + mc[k] * b) / sum).clamp(0, 255);
        }
        out[3] = pix[3];
        out
    }

    // --- Écriture des pixels ---

    fn read_color(&self, rdram: &[u8], x: i32, y: i32) -> [i32; 4] {
        let img = &self.color_image;
        let i = (y as u32 * img.width + x as u32) as usize;
        let len = rdram.len() - 1;
        if img.size == 3 {
            let a = (img.addr as usize + i * 4) & len;
            [rdram[a] as i32, rdram[(a + 1) & len] as i32, rdram[(a + 2) & len] as i32, rdram[(a + 3) & len] as i32]
        } else {
            let a = (img.addr as usize + i * 2) & len;
            from5551(((rdram[a] as u16) << 8) | rdram[(a + 1) & len] as u16)
        }
    }

    fn write_color(&self, rdram: &mut [u8], x: i32, y: i32, c: [i32; 4]) {
        let img = &self.color_image;
        let i = (y as u32 * img.width + x as u32) as usize;
        let len = rdram.len() - 1;
        if img.size == 3 {
            let a = (img.addr as usize + i * 4) & len;
            for k in 0..4 {
                rdram[(a + k) & len] = c[k].clamp(0, 255) as u8;
            }
        } else {
            let a = (img.addr as usize + i * 2) & len;
            let v = to5551(c);
            rdram[a] = (v >> 8) as u8;
            rdram[(a + 1) & len] = v as u8;
        }
    }

    fn z_test(&self, rdram: &mut [u8], x: i32, y: i32, z: u32) -> bool {
        let m = self.modes;
        let compare = m & (1 << 4) != 0;
        let update = m & (1 << 5) != 0;
        if !compare && !update {
            return true;
        }
        let i = (y as u32 * self.color_image.width + x as u32) as usize;
        let len = rdram.len() - 1;
        let a = (self.z_addr as usize + i * 2) & len;
        // Profondeur gardée sur 16 bits (z sur 18 bits ÷ 4) ; l'effacement des jeux (0xFFFC) reste le plus loin.
        let old = ((rdram[a] as u32) << 8) | rdram[(a + 1) & len] as u32;
        let zz = (z >> 2).min(0xFFFF);
        if compare {
            let mode = (m >> 10) & 3;
            let pass = match mode {
                3 => zz <= old + 64 && zz + 64 >= old,
                _ => zz <= old,
            };
            if !pass {
                return false;
            }
        }
        if update {
            let v = zz as u16;
            rdram[a] = (v >> 8) as u8;
            rdram[(a + 1) & len] = v as u8;
        }
        true
    }

    /// Pixel des modes un et deux cycles : combineur, test d'alpha, profondeur, mélangeur.
    fn shade_pixel(&mut self, rdram: &mut [u8], x: i32, y: i32, inp: &Inputs, z: u32) {
        let two = self.cycle_type() == 1;
        let mut c = self.combine(0, [0; 4], inp);
        if two {
            c = self.combine(1, c, inp);
        }
        let m = self.modes;
        if probe() == Some((x, y)) {
            eprintln!("probe px cyc={} c={:?} modes={:014x}", self.cycle_type(), c, m);
        }
        if m & 1 != 0 && c[3] < self.blend[3].max(1) && c[3] == 0 || (m & 1 != 0 && c[3] < self.blend[3]) {
            return;
        }
        // Alpha servant de couverture (bords découpés des textures) : pixel sans couverture non écrit.
        if m & (1 << 13) != 0 && !(m & (1 << 14) != 0) && (c[3] >> 5) == 0 {
            return;
        }
        let z = if m & (1 << 2) != 0 { self.prim_z << 3 } else { z };
        if !self.z_test(rdram, x, y, z) {
            if probe() == Some((x, y)) {
                let i = (y as u32 * self.color_image.width + x as u32) as usize;
                let a = self.z_addr as usize + i * 2;
                eprintln!("probe zfail z={} old={:04x} zaddr={:x} img={:x} c={:?}", z, ((rdram[a] as u32) << 8) | rdram[a + 1] as u32, self.z_addr, self.color_image.addr, c);
            }
            return;
        }
        let force_blend = m & (1 << 14) != 0;
        let out = if force_blend {
            let mem = self.read_color(rdram, x, y);
            let b = self.blend_pixel(0, c, mem, inp.shade[3]);
            if two {
                self.blend_pixel(1, b, mem, inp.shade[3])
            } else {
                b
            }
        } else {
            // Sans mélange forcé, la formule ne s'applique qu'aux bords (anticrénelage) : pixel tel quel,
            // sauf si le brouillard est demandé (P = brouillard, M = pixel).
            // En deux cycles, le premier cycle du mélangeur (souvent le brouillard) s'applique toujours ; seul
            // le second dépend du mélange forcé, et rend alors son entrée P.
            let p_sel = (m >> 30) & 3;
            if two {
                let mem = self.read_color(rdram, x, y);
                let b = self.blend_pixel(0, c, mem, inp.shade[3]);
                match (m >> 28) & 3 {
                    0 => b,
                    1 => mem,
                    2 => [self.blend[0], self.blend[1], self.blend[2], b[3]],
                    _ => [self.fog[0], self.fog[1], self.fog[2], b[3]],
                }
            } else if p_sel == 3 {
                let mem = self.read_color(rdram, x, y);
                self.blend_pixel(0, c, mem, inp.shade[3])
            } else {
                c
            }
        };
        if probe() == Some((x, y)) {
            let t = &self.tiles[0];
            eprintln!(
                "probe cyc={} cc={:014x} modes={:014x} shade={:?} t0={:?} t1={:?} c={:?} out={:?} z={} prim={:?} env={:?} tile0 fmt={} sz={} tm={:x} ln={} fog={:?} blend={:?}",
                self.cycle_type(), self.combine, self.modes, inp.shade, inp.tex0, inp.tex1, c, out, z, self.prim, self.env, t.format, t.size, t.tmem, t.line, self.fog, self.blend
            );
        }
        self.write_color(rdram, x, y, out);
        self.pixels += 1;
    }

    fn in_scissor(&self, x: i32, y: i32) -> bool {
        let (xh, yh, xl, yl) = self.scissor;
        x >= xh >> 2 && x < xl >> 2 && y >= yh >> 2 && y < yl >> 2 && (x as u32) < self.color_image.width
    }

    // --- Primitives ---

    fn fill_rect(&mut self, w0: u64, rdram: &mut [u8]) {
        let xl = ((w0 >> 44) & 0xFFF) as i32;
        let yl = ((w0 >> 32) & 0xFFF) as i32;
        let xh = ((w0 >> 12) & 0xFFF) as i32;
        let yh = (w0 & 0xFFF) as i32;
        let fill_mode = self.cycle_type() == 3;
        let (x1, y1) = if fill_mode { ((xl >> 2) + 1, (yl >> 2) + 1) } else { (xl >> 2, yl >> 2) };
        let len = rdram.len() - 1;
        for y in (yh >> 2)..y1 {
            for x in (xh >> 2)..x1 {
                if !self.in_scissor(x, y) {
                    continue;
                }
                if fill_mode {
                    let img = &self.color_image;
                    let i = (y as u32 * img.width + x as u32) as usize;
                    if img.size == 3 {
                        let a = (img.addr as usize + i * 4) & len;
                        rdram[a..a + 4].copy_from_slice(&self.fill_color.to_be_bytes());
                    } else {
                        let a = (img.addr as usize + i * 2) & len;
                        let v = if x & 1 == 0 { (self.fill_color >> 16) as u16 } else { self.fill_color as u16 };
                        rdram[a] = (v >> 8) as u8;
                        rdram[(a + 1) & len] = v as u8;
                    }
                    self.pixels += 1;
                    if probe() == Some((x, y)) {
                        eprintln!("probe fill {:08x} img={:x}", self.fill_color, self.color_image.addr);
                    }
                } else {
                    let inp = Inputs { shade: [0; 4], tex0: [0; 4], tex1: [0; 4] };
                    self.shade_pixel(rdram, x, y, &inp, self.prim_z << 3);
                }
            }
        }
    }

    fn tex_rect(&mut self, w0: u64, w1: u64, flip: bool, rdram: &mut [u8]) {
        let xl = ((w0 >> 44) & 0xFFF) as i32;
        let yl = ((w0 >> 32) & 0xFFF) as i32;
        let tile = ((w0 >> 24) & 7) as usize;
        let xh = ((w0 >> 12) & 0xFFF) as i32;
        let yh = (w0 & 0xFFF) as i32;
        let s0 = (w1 >> 48) as i16 as i32;
        let t0 = (w1 >> 32) as i16 as i32;
        let mut dsdx = (w1 >> 16) as i16 as i32;
        let dtdy = w1 as i16 as i32;
        let copy = self.cycle_type() == 2;
        if copy {
            // En mode copie, le RDP sort quatre pixels par cycle : le pas donné vaut quatre fois celui d'un
            // pixel.
            dsdx >>= 2;
        }
        let (x1, y1) = if self.cycle_type() >= 2 { ((xl >> 2) + 1, (yl >> 2) + 1) } else { ((xl + 3) >> 2, (yl + 3) >> 2) };
        let (x0, y0) = (xh >> 2, yh >> 2);
        for y in y0..y1 {
            for x in x0..x1 {
                if !self.in_scissor(x, y) {
                    continue;
                }
                let (dx, dy) = (x - x0, y - y0);
                // s, t en 10.5 ; pentes en 5.10.
                let (mut s, mut t) = (s0 + ((dsdx * dx) >> 5), t0 + ((dtdy * dy) >> 5));
                if flip {
                    s = s0 + ((dsdx * dy) >> 5);
                    t = t0 + ((dtdy * dx) >> 5);
                }
                let tex0 = self.sample(tile, s, t);
                if probe() == Some((x, y)) {
                    let tl = &self.tiles[tile];
                    eprintln!(
                        "probe texrect tile={tile} s={s} t={t} s0={s0} t0={t0} dsdx={dsdx} dtdy={dtdy} rect=({xh},{yh})-({xl},{yl}) fmt={} sz={} line={} tmem={:x} sl={} tl={} sh={} th={} mask={}/{} shift={}/{} tex={tex0:?} cyc={}",
                        tl.format, tl.size, tl.line, tl.tmem, tl.sl, tl.tl, tl.sh, tl.th, tl.mask_s, tl.mask_t, tl.shift_s, tl.shift_t, self.cycle_type()
                    );
                }
                if copy {
                    if self.modes & 1 != 0 && tex0[3] == 0 {
                        continue;
                    }
                    if probe() == Some((x, y)) {
                        eprintln!("probe copy {:?}", tex0);
                    }
                    self.write_color(rdram, x, y, tex0);
                    self.pixels += 1;
                } else {
                    let tex1 = self.sample((tile + 1) & 7, s, t);
                    let inp = Inputs { shade: [0; 4], tex0, tex1 };
                    self.shade_pixel(rdram, x, y, &inp, self.prim_z << 3);
                }
            }
        }
    }

    fn triangle(&mut self, cmd: u32, w: &[u64], rdram: &mut [u8]) {
        let shade = cmd & 4 != 0;
        let tex = cmd & 2 != 0;
        let zbuf = cmd & 1 != 0;
        let w0 = w[0];
        let lft = (w0 >> 55) & 1 != 0;
        let tile = ((w0 >> 48) & 7) as usize;
        let sx14 = |v: u64| -> f64 { (((v as u32 & 0x3FFF) << 18) as i32 >> 18) as f64 / 4.0 };
        let yl = sx14(w0 >> 32);
        let ym = sx14(w0 >> 16);
        let yh = sx14(w0);
        let fx = |v: u64| -> f64 { (v as u32 as i32) as f64 / 65536.0 };
        let (xl, dxldy) = (fx(w[1] >> 32), fx(w[1]));
        let (xh, dxhdy) = (fx(w[2] >> 32), fx(w[2]));
        let (xm, dxmdy) = (fx(w[3] >> 32), fx(w[3]));
        let mut at = 4;
        // Attributs : valeur sur le bord principal en haut, pentes en x et le long du bord (e).
        let attr = |w: &[u64], base: usize, k: usize| -> (f64, f64, f64) {
            let int = |word: u64| ((word >> (48 - 16 * k)) & 0xFFFF) as u32;
            let v = |hi: usize, lo: usize| ((int(w[base + hi]) << 16) | int(w[base + lo])) as i32 as f64 / 65536.0;
            (v(0, 2), v(1, 3), v(4, 6))
        };
        let mut sh = [(0.0, 0.0, 0.0); 4];
        if shade {
            for (k, s) in sh.iter_mut().enumerate() {
                *s = attr(w, at, k);
            }
            at += 8;
        }
        let mut tx = [(0.0, 0.0, 0.0); 3];
        if tex {
            for (k, t) in tx.iter_mut().enumerate() {
                *t = attr(w, at, k);
            }
            at += 8;
        }
        let mut zz = (0.0, 0.0, 0.0);
        if zbuf {
            let z0 = (w[at] >> 32) as u32 as i32 as f64 / 65536.0;
            let dzdx = w[at] as u32 as i32 as f64 / 65536.0;
            let dzde = (w[at + 1] >> 32) as u32 as i32 as f64 / 65536.0;
            zz = (z0, dzdx, dzde);
        }
        if let Some((px, py)) = probe() {
            let yc = py as f64 + 0.5;
            if yc >= yh - 1.0 && yc < yl + 1.0 {
                let dy = yc - yh.floor();
                let x_major = xh + dxhdy * dy;
                let x_minor = if yc < ym { xm + dxmdy * dy } else { xl + dxldy * (yc - ym) };
                eprintln!("probe tri cmd={cmd:x} lft={lft} y={yh}/{ym}/{yl} xh={xh} dxh={dxhdy} xm={xm} dxm={dxmdy} xl={xl} dxl={dxldy} major={x_major:.1} minor={x_minor:.1} px={px} w0={w0:016x}");
            }
        }
        let persp = (self.modes >> 51) & 1 != 0;
        let y_top = yh.floor();
        let (_, syh, _, syl) = self.scissor;
        // Lignes dont le centre est dans [yh, yl) : la première est arrondi_sup(yh − ½) (avec arrondi_sup(yh),
        // la première ligne d'un triangle sautait quand yh tombait dans la moitié haute d'une ligne).
        let first = ((yh - 0.5).ceil() as i32).max(syh >> 2);
        let last = ((yl - 0.5).ceil() as i32).min(syl >> 2);
        for y in first..last {
            let yc = y as f64 + 0.5;
            if yc < yh || yc >= yl {
                continue;
            }
            // Bords évalués au centre de la ligne : XH et XM partent du haut de la première ligne, XL de YM.
            let dy = yc - y_top;
            let x_major = xh + dxhdy * dy;
            let x_minor = if yc < ym { xm + dxmdy * dy } else { xl + dxldy * (yc - ym) };
            let (left, right) = if lft { (x_major, x_minor) } else { (x_minor, x_major) };
            if right <= left {
                continue;
            }
            // Règle de remplissage : pixel couvert si son centre est dans [gauche, droite) ; deux triangles
            // qui partagent un bord se touchent sans trou ni recouvrement.
            let xs = (left - 0.5).ceil() as i32;
            let xe = (right - 0.5).ceil() as i32;
            for x in xs..xe {
                if !self.in_scissor(x, y) {
                    continue;
                }
                // Valeurs (couleur, texture, profondeur) prises au coin du pixel et en haut de la ligne,
                // comme le RDP : au centre, les pixels de bord dépassent du triangle et la texture bouclait
                // jusqu'à son autre bord (points parasites).
                let dx = x as f64 - x_major;
                let dy = y as f64 - y_top;
                let val = |a: (f64, f64, f64)| a.0 + a.2 * dy + a.1 * dx;
                let shade_c = if shade { [val(sh[0]), val(sh[1]), val(sh[2]), val(sh[3])].map(|v| (v as i32).clamp(0, 255)) } else { [0; 4] };
                let (tex0, tex1) = if tex {
                    let (s, t, ww) = (val(tx[0]), val(tx[1]), val(tx[2]));
                    let (s, t) = if persp && ww.abs() > 1e-6 { (s / ww * 32768.0, t / ww * 32768.0) } else { (s, t) };
                    let (si, ti) = (s as i32, t as i32);
                    (self.sample(tile, si, ti), self.sample((tile + 1) & 7, si, ti))
                } else {
                    ([0; 4], [0; 4])
                };
                // Profondeur sur 18 bits : partie entière (15 bits) et trois bits de fraction du format s15.16.
                let z = if zbuf { ((val(zz) * 8.0).max(0.0) as u32).min(0x3FFFF) } else { 0 };
                let inp = Inputs { shade: shade_c, tex0, tex1 };
                self.shade_pixel(rdram, x, y, &inp, z);
            }
            if wire() {
                for x in [xs, xe - 1] {
                    if self.in_scissor(x, y) {
                        self.write_color(rdram, x, y, [255, 0, 255, 255]);
                    }
                }
            }
        }
    }
}
