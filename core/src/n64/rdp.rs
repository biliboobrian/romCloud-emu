//! RDP de la Nintendo 64 : lecture des commandes, état (combineur, modes, couleurs, tuiles), TMEM et
//! chargements de textures. Le dessin se fait sur le processeur graphique (rdp_gpu.rs, rdp_gpu.wgsl) :
//! chaque primitive (triangle, rectangle texturé, remplissage) y est envoyée avec son état et l'instantané
//! de la TMEM qui la concernent.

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
    /// RDRAM dessinée depuis la dernière recopie [début, fin) : une texture chargée de là exige que
    /// l'image native soit d'abord tirée de celle du processeur graphique.
    drawn: Vec<(u32, u32)>,
    /// Dessin sur le processeur graphique.
    pub gpu: Option<std::sync::Arc<std::sync::Mutex<super::rdp_gpu::GpuRdp>>>,
    /// Lumière du jeu pour les triangles qui suivent (relief des textures), voir gfx_lights.
    pub light: Option<super::gfx_lights::Light>,
    /// Lissage des images 2D (rectangles texturés) en résolution interne : 0 aucun, 1 bilinéaire, 2 xBRZ.
    pub smooth_2d: u8,
    /// Générations de l'état et de la TMEM (le processeur graphique n'en note une copie qu'au changement).
    state_gen: u64,
    tmem_gen: u64,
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
            drawn: Vec::new(),
            gpu: None,
            light: None,
            smooth_2d: 0,
            state_gen: 1,
            tmem_gen: 1,
        }
    }
}

fn rgba32(c: u32) -> [i32; 4] {
    [(c >> 24) as i32 & 0xFF, (c >> 16) as i32 & 0xFF, (c >> 8) as i32 & 0xFF, c as i32 & 0xFF]
}

impl Rdp {
    /// Une commande (mots de 64 bits) ; vrai pour « sync full » (fin de liste : interruption DP).
    pub fn command(&mut self, w: &[u64], rdram: &mut [u8]) -> bool {
        let cmd = ((w[0] >> 56) & 0x3F) as u32;
        let w0 = w[0];
        // Générations : le processeur graphique ne reçoit une copie de l'état ou de la TMEM qu'après un
        // changement.
        match cmd {
            0x08..=0x0F | 0x24 | 0x25 | 0x36 | 0x29 | 0x26..=0x28 | 0x00 => {}
            0x30 | 0x33 | 0x34 => {
                self.tmem_gen += 1;
                self.state_gen += 1;
            }
            _ => self.state_gen += 1,
        }
        match cmd {
            0x08..=0x0F => self.triangle(cmd, w, rdram),
            0x24 | 0x25 => self.tex_rect(w0, w[1], cmd == 0x25, rdram),
            0x29 => {
                if let Some(g) = &self.gpu {
                    g.lock().unwrap().resolve_async(rdram);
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

    /// Primitive notée pour le processeur graphique : état et TMEM (copiés s'ils ont changé), images.
    fn gpu_emit(&mut self, g: &mut super::rdp_gpu::GpuRdp, words: &mut [u32; super::rdp_gpu::PW], bbox: (i32, i32, i32, i32), rdram: &mut [u8]) {
        let ci = self.color_image;
        let bpp = if ci.size == 3 { 4 } else { 2 };
        let z = (self.z_addr != 0 && self.modes & (3 << 4) != 0).then_some(self.z_addr);
        // Lignes que la découpe laisse dessiner : seules comparées avec la RDRAM.
        g.target((ci.addr, ci.width, bpp), z, rdram, (self.scissor.3 as u32 >> 2) + 1);
        let st = self.gpu_state_words();
        words[2] = g.state(self.state_gen, &st);
        words[3] = g.tmem(self.tmem_gen, &self.tmem);
        // Rectangle englobant limité à la découpe.
        let (sx0, sy0, sx1, sy1) = (self.scissor.0 >> 2, self.scissor.1 >> 2, (self.scissor.2 + 3) >> 2, (self.scissor.3 + 3) >> 2);
        g.prim(&words[..], (bbox.0.max(sx0), bbox.1.max(sy0), bbox.2.min(sx1), bbox.3.min(sy1)));
    }

    // --- Lissage xBRZ des images 2D : texels de la TMEM lus comme le nuanceur (texel de rdp_gpu.wgsl) ---

    fn tmem_byte(&self, a: u32) -> u32 {
        self.tmem[(a & 0xFFF) as usize] as u32
    }

    fn tmem_half(&self, a: u32) -> u32 {
        let a = (a & 0xFFE) as usize;
        (self.tmem[a] as u32) << 8 | self.tmem[a + 1] as u32
    }

    fn rgba5551(c: u32) -> [u32; 4] {
        let e = |v: u32| (v << 3) | (v >> 2);
        [e((c >> 11) & 31), e((c >> 6) & 31), e((c >> 1) & 31), if c & 1 != 0 { 255 } else { 0 }]
    }

    fn tlut_rgba(&self, idx: u32) -> [u32; 4] {
        let c = self.tmem_half(0x800 + idx * 8);
        if (self.modes >> 46) & 1 != 0 {
            let i = c >> 8;
            [i, i, i, c & 0xFF]
        } else {
            Self::rgba5551(c)
        }
    }

    /// Genre de texels de la tuile (mêmes numéros que le nuanceur).
    fn texel_kind(&self, t: &Tile) -> u32 {
        let tlut_on = (self.modes >> 47) & 1 != 0;
        match (t.format, t.size) {
            (0, 2) => 0,
            (0, 3) => 1,
            (2, 0) => 2,
            (_, 0) if tlut_on => 2,
            (2, 1) => 3,
            (3, 0) => 4,
            (3, 1) => 5,
            (3, 2) => 6,
            (4, 0) => 7,
            (4, 1) | (2, _) => {
                if tlut_on {
                    3
                } else {
                    8
                }
            }
            (_, 1) => 8,
            _ => 0,
        }
    }

    fn texel_rgba(&self, kind: u32, base: u32, line: u32, pal: u32, x: u32, t: u32) -> [u32; 4] {
        let sw = (t & 1) << 2;
        let row = base + t * line;
        let nib = |b: u32| if x & 1 == 0 { b >> 4 } else { b & 15 };
        match kind {
            0 => Self::rgba5551(self.tmem_half(row + ((x * 2) ^ sw))),
            1 => {
                let a = (row + ((x * 2) ^ sw)) & 0x7FF;
                let (rg, ba) = (self.tmem_half(a), self.tmem_half(a | 0x800));
                [rg >> 8, rg & 0xFF, ba >> 8, ba & 0xFF]
            }
            2 => self.tlut_rgba(pal * 16 + nib(self.tmem_byte(row + ((x / 2) ^ sw)))),
            3 => self.tlut_rgba(self.tmem_byte(row + (x ^ sw))),
            4 => {
                let v = nib(self.tmem_byte(row + ((x / 2) ^ sw)));
                let i = ((v >> 1) * 0x24 + (v >> 2)).min(255);
                [i, i, i, if v & 1 != 0 { 255 } else { 0 }]
            }
            5 => {
                let b = self.tmem_byte(row + (x ^ sw));
                let i = (b >> 4) * 17;
                [i, i, i, (b & 15) * 17]
            }
            6 => {
                let c = self.tmem_half(row + ((x * 2) ^ sw));
                [c >> 8, c >> 8, c >> 8, c & 0xFF]
            }
            7 => {
                let v = nib(self.tmem_byte(row + ((x / 2) ^ sw))) * 17;
                [v, v, v, v]
            }
            _ => {
                let v = self.tmem_byte(row + (x ^ sw));
                [v, v, v, v]
            }
        }
    }

    /// Tuile `tile` agrandie par xBRZ (facteur k, 2 à 6) dans le tampon du processeur graphique :
    /// (emplacement, largeur | hauteur << 12 | facteur << 24), ou None (trop grande).
    fn xbrz_tile(&self, g: &mut super::rdp_gpu::GpuRdp, tile: usize, k: u32) -> Option<(u32, u32)> {
        let t = &self.tiles[tile];
        let (w, h) = ((t.sh.saturating_sub(t.sl) >> 2) + 1, (t.th.saturating_sub(t.tl) >> 2) + 1);
        if w > 1024 || h > 1024 || w * h > 1 << 16 {
            return None;
        }
        let n = k.clamp(2, 6);
        let kind = self.texel_kind(t);
        let mut px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let c = self.texel_rgba(kind, t.tmem * 8, t.line * 8, t.palette, x, y);
                // Format de xbrz.rs (0xAABBGGRR, transparent = 0), couleurs prémultipliées par l'alpha (les
                // bords à demi transparents, souvent d'une autre couleur, ne ressortent pas une fois mêlés).
                let pm = |v: u32| (v * c[3] + 127) / 255;
                px.push(if c[3] == 0 { 0 } else { pm(c[0]) | pm(c[1]) << 8 | pm(c[2]) << 16 | c[3] << 24 });
            }
        }
        let key = crate::jit::hash_fast(bytemuck::cast_slice(&px)) ^ ((w as u64) << 40 | (h as u64) << 52 | n as u64);
        let len = (w * h * n * n) as usize;
        let at = g.hires(key, len, || {
            let mut out = Vec::new();
            crate::xbrz::scale(n as usize, &px, w as usize, h as usize, &mut out);
            out
        })?;
        Some((at, w | h << 12 | n << 24))
    }

    /// État du RDP pour le processeur graphique (voir rdp_gpu.wgsl).
    fn gpu_state_words(&self) -> Vec<u32> {
        let mut w = vec![0u32; super::rdp_gpu::SW];
        for c in 0..2 {
            for i in 0..8 {
                w[c * 8 + i] = self.cc[c][i];
            }
        }
        w[16] = self.modes as u32;
        w[17] = (self.modes >> 32) as u32;
        w[18] = self.prim_z;
        w[19] = self.prim_lod_frac as u32;
        for i in 0..4 {
            w[20 + i] = self.prim[i] as u32;
            w[24 + i] = self.env[i] as u32;
            w[28 + i] = self.fog[i] as u32;
            w[32 + i] = self.blend[i] as u32;
        }
        w[36] = self.fill_color;
        w[37] = self.color_image.size;
        w[38] = self.color_image.width;
        w[40] = self.scissor.0 as u32;
        w[41] = self.scissor.1 as u32;
        w[42] = self.scissor.2 as u32;
        w[43] = self.scissor.3 as u32;
        for (t, tile) in self.tiles.iter().enumerate() {
            let f = [
                tile.format, tile.size, tile.line, tile.tmem, tile.palette, tile.ct as u32, tile.mt as u32, tile.mask_t, tile.shift_t, tile.cs as u32, tile.ms as u32, tile.mask_s,
                tile.shift_s, tile.sl, tile.tl, tile.sh, tile.th,
            ];
            w[44 + t * 17..44 + t * 17 + 17].copy_from_slice(&f);
            // Mêmes champs regroupés pour l'échantillonnage (4 lectures au lieu de 15 par texel) :
            // décalages, masques et drapeaux ; début ; taille (fin − début) / 4 ; adresse, ligne, palette.
            let p = super::rdp_gpu::TILE_PACKED + t * 4;
            w[p] = (tile.shift_s & 15) | (tile.shift_t & 15) << 4 | (tile.mask_s & 15) << 8 | (tile.mask_t & 15) << 12 | (tile.cs as u32) << 16 | (tile.ms as u32) << 17 | (tile.ct as u32) << 18 | (tile.mt as u32) << 19;
            w[p + 1] = (tile.sl & 0xFFFF) | (tile.tl & 0xFFFF) << 16;
            let ms = (tile.sh as i32 - tile.sl as i32) >> 2;
            let mt = (tile.th as i32 - tile.tl as i32) >> 2;
            w[p + 2] = (ms as u32 & 0xFFFF) | (mt as u32) << 16;
            w[p + 3] = ((tile.tmem * 8) & 0xFFF) | ((tile.line * 8) & 0xFFF) << 12 | (tile.palette & 15) << 24;
        }
        w
    }

    /// Image courante notée comme dessinée (jusqu'au bas du rectangle de découpe).
    fn note_drawn(&mut self) {
        let img = &self.color_image;
        let bpp = if img.size == 3 { 4 } else { 2 };
        let r = (img.addr, img.addr + img.width * bpp * ((self.scissor.3 as u32 >> 2) + 1));
        // Une zone par image (une seule zone pour toutes couvrait, chez Zelda, des mégaoctets entre la
        // profondeur et l'image, où sont les textures : presque chaque chargement imposait une recopie).
        match self.drawn.iter_mut().find(|d| d.0 == r.0) {
            Some(d) => d.1 = d.1.max(r.1),
            None => self.drawn.push(r),
        }
    }

    /// La commande (chargement de texture) lit-elle de la RDRAM dessinée depuis la dernière recopie ? Si
    /// oui, l'image native est d'abord tirée de celle du processeur graphique (recopie immédiate).
    pub fn needs_sync(&mut self, w: &[u64], rdram: &mut [u8]) -> bool {
        let cmd = ((w[0] >> 56) & 0x3F) as u32;
        if !matches!(cmd, 0x30 | 0x33 | 0x34) || self.drawn.is_empty() {
            return false;
        }
        let w0 = w[0];
        let img = &self.tex_image;
        let bpp_x2 = [1u32, 2, 4, 8][img.size as usize];
        let sl = ((w0 >> 44) & 0xFFF) as u32;
        let tl = ((w0 >> 32) & 0xFFF) as u32;
        let sh = ((w0 >> 12) & 0xFFF) as u32;
        let th = (w0 & 0xFFF) as u32;
        // Octets lus par le chargement.
        let (start, end) = match cmd {
            0x30 => {
                let (a, b) = (sl >> 2, sh >> 2);
                (img.addr + a * 2, img.addr + (b + 1) * 2)
            }
            0x33 => {
                let texels = sh.saturating_sub(sl) + 1;
                let s0 = img.addr + (tl * img.width + sl) * bpp_x2 / 2;
                (s0, s0 + (texels * bpp_x2).div_ceil(2).max(8))
            }
            _ => {
                let (sl, tl, sh, th) = (sl >> 2, tl >> 2, sh >> 2, th >> 2);
                (img.addr + (tl * img.width + sl) * bpp_x2 / 2, img.addr + (th * img.width + sh + 1) * bpp_x2 / 2)
            }
        };
        if !self.drawn.iter().any(|d| start < d.1 && end > d.0) {
            return false;
        }
        self.drawn.clear();
        if let Some(g) = &self.gpu {
            g.lock().unwrap().resolve(rdram);
        }
        true
    }

    fn cycle_type(&self) -> u32 {
        ((self.modes >> 52) & 3) as u32
    }

    // --- Chargements en TMEM ---

    fn tex_byte(&self, rdram: &[u8], a: u32) -> u8 {
        rdram[(a as usize) & (rdram.len() - 1)]
    }

    fn load_block(&mut self, w0: u64, rdram: &[u8]) {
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
                let src = (start + wi * 8) as usize;
                let d = ((dst + wi * 8) & 0xFFF) as usize;
                if src + 8 <= rdram.len() && d & 7 == 0 {
                    // Mot entier (cas courant : la TMEM est remplie par mots de 64 bits alignés).
                    let mut w = [0u8; 8];
                    w.copy_from_slice(&rdram[src..src + 8]);
                    if sw != 0 {
                        w.rotate_left(4);
                    }
                    self.tmem[d..d + 8].copy_from_slice(&w);
                } else {
                    for j in 0..8u32 {
                        let b = self.tex_byte(rdram, start + wi * 8 + j);
                        self.tmem[((dst + wi * 8 + (j ^ sw)) & 0xFFF) as usize] = b;
                    }
                }
            }
            t = t.wrapping_add(dxt);
        }
    }

    fn load_tile(&mut self, w0: u64, rdram: &[u8]) {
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
            // Mots entiers de 64 bits copiés d'un coup (moitiés échangées sur les lignes impaires), reste
            // octet par octet.
            let mut i = 0u32;
            if dst & 7 == 0 {
                while i + 8 <= row_bytes {
                    let a = (src + i) as usize;
                    let d = ((dst + i) & 0xFFF) as usize;
                    if a + 8 > rdram.len() {
                        break;
                    }
                    let mut w = [0u8; 8];
                    w.copy_from_slice(&rdram[a..a + 8]);
                    if sw != 0 {
                        w.rotate_left(4);
                    }
                    self.tmem[d..d + 8].copy_from_slice(&w);
                    i += 8;
                }
            }
            for i in i..row_bytes {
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

    // --- Primitives ---

    fn fill_rect(&mut self, w0: u64, rdram: &mut [u8]) {
        let xl = ((w0 >> 44) & 0xFFF) as i32;
        let yl = ((w0 >> 32) & 0xFFF) as i32;
        let xh = ((w0 >> 12) & 0xFFF) as i32;
        let yh = (w0 & 0xFFF) as i32;
        let fill_mode = self.cycle_type() == 3;
        self.note_drawn();
        let Some(g) = self.gpu.clone() else { return };
        let mut g = g.lock().unwrap();
        let k = g.k as i32;
        // Bords natifs en 10.2 ; en mode remplissage le bas et la droite sont compris.
        let (x1, y1) = if fill_mode { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { ((xl >> 2) * k, (yl >> 2) * k) };
        let mut words = [0u32; super::rdp_gpu::PW];
        words[0] = 2;
        words[38..42].copy_from_slice(&[(xh >> 2) * k, (yh >> 2) * k, x1, y1].map(|v| v as u32));
        self.gpu_emit(&mut g, &mut words, ((xh >> 2) - 1, (yh >> 2) - 1, (xl >> 2) + 2, (yl >> 2) + 2), rdram);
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
        if self.cycle_type() == 2 {
            // En mode copie, le RDP sort quatre pixels par cycle : le pas donné vaut quatre fois celui d'un
            // pixel.
            dsdx >>= 2;
        }
        self.note_drawn();
        let Some(g) = self.gpu.clone() else { return };
        let mut g = g.lock().unwrap();
        let k = g.k as i32;
        // Rectangles alignés sur les lignes et colonnes natives (× k en résolution interne).
        let (x1, y1) = if self.cycle_type() >= 2 { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { (((xl + 3) >> 2) * k, ((yl + 3) >> 2) * k) };
        let mut words = [0u32; super::rdp_gpu::PW];
        words[0] = 1;
        // Lissage des images 2D (texture lue à chaque pixel fin ; programme à part) : 64 bilinéaire,
        // 64 | 128 xBRZ.
        // xBRZ : tuiles d'au moins 4 × 4 texels seulement (les bandes fines, tranches d'une image plus grande,
        // n'ont pas les voisins qu'il lui faut ; son programme est lourd) : bilinéaire pour les autres.
        let t = &self.tiles[tile];
        let big = (t.sh.saturating_sub(t.sl) >> 2) >= 3 && (t.th.saturating_sub(t.tl) >> 2) >= 3;
        let mut smooth = match self.smooth_2d {
            _ if k <= 1 => 0,
            1 => 64,
            2 if big => 64 | 128,
            2 => 64,
            _ => 0,
        };
        // xBRZ : la tuile agrandie une fois par le processeur (xbrz.rs, comme pour la Super Nintendo), gardée
        // selon son contenu ; le nuanceur n'y lit que le pixel voulu. Mots 46 (emplacement) et 47 (taille,
        // facteur).
        let mut hires = (0u32, 0u32);
        if smooth & 128 != 0 {
            match self.xbrz_tile(&mut g, tile, k as u32) {
                Some(h) => hires = h,
                None => smooth = 64,
            }
        }
        words[1] = ((tile as u32) << 8) | if flip { 16 } else { 0 } | smooth;
        words[46] = hires.0;
        words[47] = hires.1;
        words[38..46].copy_from_slice(&[(xh >> 2) * k, (yh >> 2) * k, x1, y1, s0, t0, dsdx, dtdy].map(|v| v as u32));
        self.gpu_emit(&mut g, &mut words, ((xh >> 2) - 1, (yh >> 2) - 1, (xl >> 2) + 2, (yl >> 2) + 2), rdram);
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
        let y_top = yh.floor();
        self.note_drawn();
        let Some(g) = self.gpu.clone() else { return };
        {
            let mut g = g.lock().unwrap();
            let mut words = [0u32; super::rdp_gpu::PW];
            words[0] = 0;
            words[1] = (shade as u32) | (tex as u32) << 1 | (zbuf as u32) << 2 | (lft as u32) << 3 | (tile as u32) << 8;
            let f = |v: f64| (v as f32).to_bits();
            for (i, v) in [yh, ym, yl, y_top, xh, dxhdy, xm, dxmdy, xl, dxldy].iter().enumerate() {
                words[4 + i] = f(*v);
            }
            let attrs = [sh[0], sh[1], sh[2], sh[3], tx[0], tx[1], tx[2], zz];
            for (i, a) in attrs.iter().enumerate() {
                words[14 + i * 3] = f(a.0);
                words[15 + i * 3] = f(a.1);
                words[16 + i * 3] = f(a.2);
            }
            // Rectangle englobant (pixels natifs) : les trois sommets (haut : XH et XM ; milieu : XL ; bas :
            // bord principal en YL). Les pentes ne sont pas prolongées : celle d'un bord de hauteur nulle n'a
            // pas de sens (des centaines de pixels), et la boîte couvrait alors toute la largeur.
            let xs = [xh, xm, xl, xh + dxhdy * (yl - y_top)];
            let (mut x0, mut x1) = (f64::MAX, f64::MIN);
            for x in xs {
                x0 = x0.min(x);
                x1 = x1.max(x);
            }
            let bbox = (x0.floor() as i32 - 1, yh.floor() as i32 - 1, x1.ceil() as i32 + 2, yl.ceil() as i32 + 2);
            // Relief des textures : lumière du jeu (direction dans la caméra, part dirigée) dans les mots
            // 38-41 (ceux des rectangles), drapeau 32 (programme à part).
            if let (Some(l), true, true) = (self.light, tex, shade) {
                if l.strength > 0.0 {
                    words[1] |= 32;
                    words[38] = l.dir[0].to_bits();
                    words[39] = l.dir[1].to_bits();
                    words[40] = l.dir[2].to_bits();
                    words[41] = l.strength.to_bits();
                }
            }
            self.gpu_emit(&mut g, &mut words, bbox, rdram);
        }
    }
}
