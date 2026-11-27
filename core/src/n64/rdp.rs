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

/// Image en haute résolution interne : une image de la RDRAM (couleur ou profondeur) dessinée k fois plus
/// large et plus haute, dans le format de la console (16 ou 32 bits, grand-boutiste). L'image native en
/// RDRAM en est tirée (un pixel sur k × k) en fin de liste et avant qu'une texture n'y soit prise ; ce que
/// le processeur y écrit est reporté ici (comparaison avec la dernière copie, `shadow`).
pub struct HiImg {
    pub addr: u32,
    /// Largeur native en pixels, octets par pixel, lignes natives couvertes, facteur.
    pub width: u32,
    pub bpp: u32,
    pub rows: u32,
    pub k: u32,
    data: std::cell::UnsafeCell<Vec<u8>>,
    shadow: std::cell::UnsafeCell<Vec<u8>>,
    /// Par ligne native : colonnes dessinées depuis la dernière recopie [début, fin] (seules recopiées
    /// en RDRAM, comme le dessin natif qui n'écrit que ses pixels).
    spans: std::cell::UnsafeCell<Vec<(u32, u32)>>,
}

// SAFETY : les fils du RDP écrivent des lignes différentes (blocs des lignes natives de chacun) ; la
// lecture pour l'affichage se fait quand ils ont fini.
unsafe impl Sync for HiImg {}
unsafe impl Send for HiImg {}

impl HiImg {
    fn data(&self) -> &mut Vec<u8> {
        // SAFETY : voir plus haut.
        unsafe { &mut *self.data.get() }
    }
    fn shadow(&self) -> &mut Vec<u8> {
        // SAFETY : voir plus haut.
        unsafe { &mut *self.shadow.get() }
    }
    fn spans(&self) -> &mut Vec<(u32, u32)> {
        // SAFETY : voir plus haut (chaque fil ses lignes).
        unsafe { &mut *self.spans.get() }
    }
    /// Pixel (x, y) en haute résolution, dans le format de la console (0 hors de l'image).
    pub fn pixel(&self, x: u32, y: u32) -> u32 {
        let stride = self.width * self.k;
        if x >= stride || y >= self.rows * self.k {
            return 0;
        }
        let i = ((y * stride + x) * self.bpp) as usize;
        let d = self.data();
        if self.bpp == 4 {
            u32::from_be_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]])
        } else {
            u16::from_be_bytes([d[i], d[i + 1]]) as u32
        }
    }
}

/// Images en haute résolution d'un facteur donné, partagées par les fils du RDP.
pub struct HiStore {
    pub k: u32,
    images: std::sync::Mutex<std::collections::HashMap<u32, std::sync::Arc<HiImg>>>,
}

/// Lignes natives couvertes par une image (au plus 480 : mode entrelacé).
const HI_ROWS: u32 = 480;

impl HiStore {
    pub fn new(k: u32) -> HiStore {
        HiStore { k, images: std::sync::Mutex::new(std::collections::HashMap::new()) }
    }

    /// Image de cette adresse (créée, ou refaite si sa largeur ou son format changent).
    fn get(&self, addr: u32, width: u32, bpp: u32) -> std::sync::Arc<HiImg> {
        let mut m = self.images.lock().unwrap();
        if let Some(img) = m.get(&addr) {
            if img.width == width && img.bpp == bpp {
                return img.clone();
            }
        }
        let k = self.k;
        if std::env::var_os("N64_TRACE_HI").is_some() {
            eprintln!("image haute résolution : {addr:x} largeur {width} {bpp} octets");
        }
        let img = std::sync::Arc::new(HiImg {
            addr,
            width,
            bpp,
            rows: HI_ROWS,
            k,
            data: std::cell::UnsafeCell::new(vec![0; (width * k * HI_ROWS * k * bpp) as usize]),
            // Copie native différente de la RDRAM au départ : l'image est reprise de la RDRAM.
            shadow: std::cell::UnsafeCell::new(vec![0xA5; (width * HI_ROWS * bpp) as usize]),
            spans: std::cell::UnsafeCell::new(vec![(u32::MAX, 0); HI_ROWS as usize]),
        });
        m.insert(addr, img.clone());
        img
    }

    /// Image qui contient l'adresse (affichage : l'origine du VI est souvent une ligne plus bas que le
    /// début de l'image dessinée) : (image, ligne, colonne natives).
    pub fn find(&self, addr: u32, bpp: u32) -> Option<(std::sync::Arc<HiImg>, u32, u32)> {
        let m = self.images.lock().unwrap();
        m.values()
            .filter(|i| i.bpp == bpp && addr >= i.addr && addr < i.addr + i.width * i.rows * i.bpp)
            .max_by_key(|i| i.addr)
            .map(|i| {
                let off = (addr - i.addr) / i.bpp;
                (i.clone(), off / i.width, off % i.width)
            })
    }
}

/// Mémoire où le dessin écrit : la RDRAM (adresses repliées) ou une image en haute résolution.
#[derive(Clone, Copy)]
struct Surf {
    base: *mut u8,
    len: usize,
    /// Début dans `base` (RDRAM : adresse de l'image) ; masque d'adresse (RDRAM) ou 0 (borne `len`).
    off: usize,
    mask: usize,
    stride: u32,
    /// Image en haute résolution : colonnes dessinées par ligne native, facteur.
    spans: *mut (u32, u32),
    k: u32,
}

// SAFETY : pointeurs vers la RDRAM ou une image partagée, utilisés par un seul fil à la fois par ligne.
unsafe impl Send for Surf {}

impl Surf {
    const NONE: Surf = Surf { base: std::ptr::null_mut(), len: 0, off: 0, mask: 0, stride: 0, spans: std::ptr::null_mut(), k: 1 };

    /// Pixel (x, y) dessiné : noté pour la recopie en RDRAM.
    #[inline]
    fn mark(&self, x: i32, y: i32) {
        if self.spans.is_null() {
            return;
        }
        let (r, c) = (y as u32 / self.k, x as u32 / self.k);
        if r < HI_ROWS {
            // SAFETY : tableau de HI_ROWS lignes ; ligne de ce fil.
            let s = unsafe { &mut *self.spans.add(r as usize) };
            s.0 = s.0.min(c);
            s.1 = s.1.max(c);
        }
    }

    /// Adresse de l'octet du pixel (x, y) de `bpp` octets, ou None hors de l'image.
    #[inline]
    fn at(&self, x: i32, y: i32, bpp: usize) -> Option<usize> {
        if self.base.is_null() || x < 0 || y < 0 {
            return None;
        }
        let i = self.off + (y as usize * self.stride as usize + x as usize) * bpp;
        if self.mask != 0 {
            Some(i & self.mask)
        } else if i + bpp <= self.len {
            Some(i)
        } else {
            None
        }
    }
    #[inline]
    fn rd(&self, a: usize) -> u8 {
        // SAFETY : `a` vient de `at` (dans la mémoire, ou replié par le masque).
        unsafe { *self.base.add(if self.mask != 0 { a & self.mask } else { a }) }
    }
    #[inline]
    fn wr(&self, a: usize, v: u8) {
        // SAFETY : comme `rd`.
        unsafe { *self.base.add(if self.mask != 0 { a & self.mask } else { a }) = v }
    }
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
    /// Profil (N64_PROF_RDP) : par commande, (ns, nombre, pixels).
    prof: Vec<(u64, u64, u64)>,
    prof_frames: u64,
    /// Sonde de débogage (lue une fois).
    dbg_probe: Option<(i32, i32)>,
    /// Dessin partagé entre plusieurs fils : celui-ci ne dessine que les lignes y ≡ band_k (mod band_n).
    pub band_k: i32,
    pub band_n: i32,
    /// RDRAM dessinée depuis la dernière synchronisation des fils [début, fin) : une texture chargée
    /// de là exige que tous aient fini (image réutilisée comme texture).
    drawn: (u32, u32),
    /// Résolution interne (None : dessin direct en RDRAM).
    pub hi: Option<std::sync::Arc<HiStore>>,
    /// Images en haute résolution dessinées depuis la dernière recopie vers la RDRAM.
    hi_dirty: Vec<std::sync::Arc<HiImg>>,
    /// Surfaces de la primitive en cours : couleur et profondeur.
    cs: Surf,
    zs: Surf,
    /// Facteur de la résolution interne pour la primitive en cours.
    k: i32,
    /// Dessin sur le processeur graphique (None : en logiciel).
    pub gpu: Option<std::sync::Arc<std::sync::Mutex<super::rdp_gpu::GpuRdp>>>,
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
            pixels: 0,
            prof: vec![(0, 0, 0); 64],
            prof_frames: 0,
            dbg_probe: probe(),
            band_k: 0,
            band_n: 1,
            drawn: (u32::MAX, 0),
            hi: None,
            hi_dirty: Vec::new(),
            cs: Surf::NONE,
            zs: Surf::NONE,
            k: 1,
            gpu: None,
            state_gen: 1,
            tmem_gen: 1,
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

fn prof_rdp() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var_os("N64_PROF_RDP").is_some())
}

// Genres de texels (voir `Rdp::texel_kind`).
const K_RGBA16: u8 = 0;
const K_RGBA32: u8 = 1;
const K_CI4: u8 = 2;
const K_CI8: u8 = 3;
const K_IA4: u8 = 4;
const K_IA8: u8 = 5;
const K_IA16: u8 = 6;
const K_I4: u8 = 7;
const K_I8: u8 = 8;

/// Octets d'un pixel de la RDRAM (2 ou 4).
#[inline]
fn rdram_px(rdram: &[u8], a: usize, b: usize) -> [u8; 4] {
    let m = rdram.len() - 1;
    let mut p = [0u8; 4];
    for (i, v) in p.iter_mut().enumerate().take(b) {
        *v = rdram[(a + i) & m];
    }
    p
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
        if prof_rdp() {
            let cmd = ((w[0] >> 56) & 0x3F) as usize;
            let p0 = self.pixels;
            let t0 = std::time::Instant::now();
            let r = self.command_inner(w, rdram);
            let e = &mut self.prof[cmd];
            e.0 += t0.elapsed().as_nanos() as u64;
            e.1 += 1;
            e.2 += self.pixels - p0;
            if cmd == 0x29 {
                self.prof_frames += 1;
                if self.prof_frames % 500 == 0 {
                    let mut v: Vec<(usize, (u64, u64, u64))> = self.prof.iter().copied().enumerate().filter(|x| x.1 .0 > 0).collect();
                    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
                    let tot: u64 = v.iter().map(|x| x.1 .0).sum();
                    eprintln!("RDP {:.2} s :", tot as f64 / 1e9);
                    for (c, (ns, n, px)) in v.iter().take(8) {
                        eprintln!("  {c:02X} : {:.2} s, {n} commandes, {px} pixels ({:.0} ns/pixel)", *ns as f64 / 1e9, *ns as f64 / (*px).max(1) as f64);
                    }
                }
            }
            return r;
        }
        self.command_inner(w, rdram)
    }

    fn command_inner(&mut self, w: &[u64], rdram: &mut [u8]) -> bool {
        let cmd = ((w[0] >> 56) & 0x3F) as u32;
        let w0 = w[0];
        if self.gpu.is_some() {
            match cmd {
                0x08..=0x0F | 0x24 | 0x25 | 0x36 | 0x29 | 0x26..=0x28 | 0x00 => {}
                0x30 | 0x33 | 0x34 => {
                    self.tmem_gen += 1;
                    self.state_gen += 1;
                }
                _ => self.state_gen += 1,
            }
        }
        match cmd {
            0x08..=0x0F => self.triangle(cmd, w, rdram),
            0x24 | 0x25 => self.tex_rect(w0, w[1], cmd == 0x25, rdram),
            0x29 => {
                if probe().is_some() {
                    eprintln!("probe sync_full");
                }
                self.hi_flush(rdram);
                if let Some(g) = &self.gpu {
                    g.lock().unwrap().resolve(rdram);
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

    /// Textures lues par le combineur (cycles en service) : (texel 0, texel 1). Une texture inutile n'est
    /// pas échantillonnée (le filtrage bilinéaire en lit quatre texels).
    fn tex_use(&self) -> (bool, bool) {
        let n = if self.cycle_type() == 1 { 2 } else { 1 };
        let (mut t0, mut t1) = (false, false);
        for c in &self.cc[..n] {
            let rgb = [c[0], c[1], c[2], c[3]];
            let alpha = [c[4], c[5], c[6], c[7]];
            for (k, &v) in rgb.iter().enumerate() {
                t0 |= v == 1 || (k == 2 && v == 8);
                t1 |= v == 2 || (k == 2 && v == 9);
            }
            for &v in &alpha {
                t0 |= v == 1;
                t1 |= v == 2;
            }
        }
        (t0, t1)
    }

    /// Primitive notée pour le processeur graphique : état et TMEM (copiés s'ils ont changé), images.
    fn gpu_emit(&mut self, g: &mut super::rdp_gpu::GpuRdp, words: &mut [u32; super::rdp_gpu::PW], bbox: (i32, i32, i32, i32), rdram: &mut [u8]) {
        let ci = self.color_image;
        let bpp = if ci.size == 3 { 4 } else { 2 };
        let z = (self.z_addr != 0 && self.modes & (3 << 4) != 0).then_some(self.z_addr);
        g.target((ci.addr, ci.width, bpp), z, rdram);
        let st = self.gpu_state_words();
        words[2] = g.state(self.state_gen, &st);
        words[3] = g.tmem(self.tmem_gen, &self.tmem);
        // Rectangle englobant limité à la découpe.
        let (sx0, sy0, sx1, sy1) = (self.scissor.0 >> 2, self.scissor.1 >> 2, (self.scissor.2 + 3) >> 2, (self.scissor.3 + 3) >> 2);
        g.prim(&words[..], (bbox.0.max(sx0), bbox.1.max(sy0), bbox.2.min(sx1), bbox.3.min(sy1)));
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
        }
        w
    }

    /// Image courante notée comme dessinée (jusqu'au bas du rectangle de découpe).
    fn note_drawn(&mut self) {
        let img = &self.color_image;
        let bpp = if img.size == 3 { 4 } else { 2 };
        let end = img.addr + img.width * bpp * ((self.scissor.3 as u32 >> 2) + 1);
        self.drawn = (self.drawn.0.min(img.addr), self.drawn.1.max(end));
    }

    /// La commande (chargement de texture) lit-elle de la RDRAM dessinée depuis la dernière
    /// synchronisation ? Si oui, la zone est oubliée : l'appelant synchronise les fils avant.
    pub fn needs_sync(&mut self, w: &[u64], rdram: &mut [u8]) -> bool {
        let cmd = ((w[0] >> 56) & 0x3F) as u32;
        if !matches!(cmd, 0x30 | 0x33 | 0x34) || self.drawn.0 >= self.drawn.1 {
            return false;
        }
        let img = &self.tex_image;
        let bpp = [1u32, 1, 2, 4][img.size as usize];
        // Étendue lue (large) : 1024 lignes d'au plus la largeur de l'image.
        let start = img.addr;
        let end = start + (img.width * bpp).max(8) * 1024;
        if start < self.drawn.1 && end > self.drawn.0 {
            self.drawn = (u32::MAX, 0);
            // Résolution interne : l'image native est d'abord tirée de la haute résolution.
            self.hi_flush(rdram);
            if let Some(g) = &self.gpu {
                g.lock().unwrap().resolve(rdram);
            }
            true
        } else {
            false
        }
    }

    fn cycle_type(&self) -> u32 {
        ((self.modes >> 52) & 3) as u32
    }

    /// Ligne `y` (en pixels de la surface) dessinée par ce fil : ligne native y / k, une sur n.
    #[inline]
    fn owns(&self, y: i32) -> bool {
        self.band_n <= 1 || (y.div_euclid(self.k)).rem_euclid(self.band_n) == self.band_k
    }

    /// Surfaces de la primitive qui commence : RDRAM, ou images en haute résolution (reprises de la
    /// RDRAM si le processeur y a écrit depuis la dernière recopie).
    fn prepare(&mut self, rdram: &mut [u8]) {
        let ci = self.color_image;
        let cbpp = if ci.size == 3 { 4 } else { 2 };
        let Some(store) = self.hi.clone() else {
            self.k = 1;
            let rd = Surf { base: rdram.as_mut_ptr(), len: rdram.len(), off: 0, mask: rdram.len() - 1, stride: ci.width, spans: std::ptr::null_mut(), k: 1 };
            self.cs = Surf { off: ci.addr as usize, ..rd };
            self.zs = Surf { off: self.z_addr as usize, ..rd };
            return;
        };
        self.k = store.k as i32;
        let c = self.hi_target(&store, ci.addr, ci.width, cbpp, rdram);
        self.cs = Surf { base: c.data().as_mut_ptr(), len: c.data().len(), off: 0, mask: 0, stride: c.width * c.k, spans: c.spans().as_mut_ptr(), k: c.k };
        self.zs = if self.z_addr != 0 && self.modes & (3 << 4) != 0 {
            let z = self.hi_target(&store, self.z_addr, ci.width, 2, rdram);
            Surf { base: z.data().as_mut_ptr(), len: z.data().len(), off: 0, mask: 0, stride: z.width * z.k, spans: z.spans().as_mut_ptr(), k: z.k }
        } else {
            Surf::NONE
        };
    }

    /// Image en haute résolution où dessiner ; la première fois depuis la dernière recopie, les lignes
    /// de ce fil que le processeur a changées en RDRAM y sont reportées.
    fn hi_target(&mut self, store: &HiStore, addr: u32, width: u32, bpp: u32, rdram: &[u8]) -> std::sync::Arc<HiImg> {
        if let Some(img) = self.hi_dirty.iter().find(|i| i.addr == addr && i.width == width && i.bpp == bpp) {
            return img.clone();
        }
        let img = store.get(addr, width, bpp);
        let (w, k, b) = (img.width as usize, img.k as usize, bpp as usize);
        let row_bytes = w * b;
        let mask = rdram.len() - 1;
        for r in 0..img.rows as usize {
            if self.band_n > 1 && (r as i32).rem_euclid(self.band_n) != self.band_k {
                continue;
            }
            let src = addr as usize + r * row_bytes;
            let sh = &mut img.shadow()[r * row_bytes..(r + 1) * row_bytes];
            let same = if src + row_bytes <= rdram.len() { rdram[src..src + row_bytes] == *sh } else { (0..row_bytes).all(|i| rdram[(src + i) & mask] == sh[i]) };
            if same {
                continue;
            }
            let data = img.data();
            for x in 0..w {
                let px = &rdram_px(rdram, (src + x * b) & mask, b);
                if sh[x * b..x * b + b] == px[..b] {
                    continue;
                }
                sh[x * b..x * b + b].copy_from_slice(&px[..b]);
                for dy in 0..k {
                    let row = (r * k + dy) * w * k;
                    for dx in 0..k {
                        let o = (row + x * k + dx) * b;
                        data[o..o + b].copy_from_slice(&px[..b]);
                    }
                }
            }
        }
        self.hi_dirty.push(img.clone());
        img
    }

    /// Images en haute résolution dessinées recopiées en RDRAM (un pixel sur k × k, lignes de ce fil).
    pub fn hi_flush(&mut self, rdram: &mut [u8]) {
        let mask = rdram.len() - 1;
        for img in std::mem::take(&mut self.hi_dirty) {
            let (w, k, b) = (img.width as usize, img.k as usize, img.bpp as usize);
            let row_bytes = w * b;
            let data = img.data();
            let sh = img.shadow();
            let spans = img.spans();
            for r in 0..img.rows as usize {
                if self.band_n > 1 && (r as i32).rem_euclid(self.band_n) != self.band_k {
                    continue;
                }
                let (lo, hi) = spans[r];
                if lo > hi {
                    continue;
                }
                spans[r] = (u32::MAX, 0);
                let dst = img.addr as usize + r * row_bytes;
                let hrow = r * k * w * k;
                for x in lo as usize..=(hi as usize).min(w - 1) {
                    let o = (hrow + x * k) * b;
                    for i in 0..b {
                        let v = data[o + i];
                        rdram[(dst + x * b + i) & mask] = v;
                        sh[r * row_bytes + x * b + i] = v;
                    }
                }
            }
        }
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

    /// Genre de texel de la tuile (format et taille, palette en service), décidé une fois par
    /// échantillon : les texels lus ensuite passent par une fonction propre à ce genre.
    fn texel_kind(&self, tile: &Tile) -> u8 {
        let tlut_on = (self.modes >> 47) & 1 != 0;
        match (tile.format, tile.size) {
            (0, 2) => K_RGBA16,
            (0, 3) => K_RGBA32,
            (2, 0) => K_CI4,
            (_, 0) if tlut_on => K_CI4,
            (2, 1) => K_CI8,
            (3, 0) => K_IA4,
            (3, 1) => K_IA8,
            (3, 2) => K_IA16,
            (4, 0) => K_I4,
            (4, 1) | (2, _) => {
                if tlut_on {
                    K_CI8
                } else {
                    K_I8
                }
            }
            (_, 1) => K_I8,
            _ => K_RGBA16,
        }
    }

    /// Couleur d'une entrée de la palette (moitié haute de la TMEM, entrées répétées quatre fois).
    #[inline(always)]
    fn tlut_color(&self, idx: usize) -> [i32; 4] {
        let a = (0x800 + idx * 8) & 0xFFF;
        let c = ((self.tmem[a] as u16) << 8) | self.tmem[a + 1] as u16;
        if (self.modes >> 46) & 1 != 0 {
            let i = (c >> 8) as i32;
            [i, i, i, (c & 0xFF) as i32]
        } else {
            from5551(c)
        }
    }

    /// Texel (s, t) (coordonnées en texels, déjà repliées) d'une tuile du genre `K`.
    #[inline(always)]
    fn texel_k<const K: u8>(&self, base: usize, line: usize, palette: usize, s: usize, t: usize) -> [i32; 4] {
        // Lignes impaires rangées avec leurs mots de 32 bits échangés.
        let sw = (t & 1) << 2;
        let row = base + t * line;
        let rd = |o: usize| self.tmem[(row + (o ^ sw)) & 0xFFF];
        let rd16 = |o: usize| ((rd(o) as u16) << 8) | rd(o + 1) as u16;
        match K {
            K_RGBA16 => from5551(rd16(s * 2)),
            K_RGBA32 => {
                let a = (row + ((s * 2) ^ sw)) & 0x7FF;
                [self.tmem[a] as i32, self.tmem[a + 1] as i32, self.tmem[a | 0x800] as i32, self.tmem[(a | 0x800) + 1] as i32]
            }
            K_CI4 => {
                let b = rd(s / 2);
                let idx = if s & 1 == 0 { b >> 4 } else { b & 15 };
                self.tlut_color(palette * 16 + idx as usize)
            }
            K_CI8 => self.tlut_color(rd(s) as usize),
            K_IA4 => {
                let b = rd(s / 2);
                let v = if s & 1 == 0 { b >> 4 } else { b & 15 };
                let i = (((v >> 1) as i32) * 0x24 + ((v >> 2) as i32)).min(255);
                [i, i, i, if v & 1 != 0 { 255 } else { 0 }]
            }
            K_IA8 => {
                let b = rd(s);
                let i = ((b >> 4) * 17) as i32;
                [i, i, i, ((b & 15) * 17) as i32]
            }
            K_IA16 => {
                let c = rd16(s * 2);
                let i = (c >> 8) as i32;
                [i, i, i, (c & 0xFF) as i32]
            }
            K_I4 => {
                let b = rd(s / 2);
                let v = (if s & 1 == 0 { b >> 4 } else { b & 15 }) as i32 * 17;
                [v, v, v, v]
            }
            _ => {
                let v = rd(s) as i32;
                [v, v, v, v]
            }
        }
    }

    /// Texel de la tuile pour des coordonnées s, t en 10.5 (32 = un texel).
    fn sample(&self, ti: usize, s: i32, t: i32) -> [i32; 4] {
        let tile = &self.tiles[ti];
        match self.texel_kind(tile) {
            K_RGBA16 => self.sample_k::<K_RGBA16>(tile, s, t),
            K_RGBA32 => self.sample_k::<K_RGBA32>(tile, s, t),
            K_CI4 => self.sample_k::<K_CI4>(tile, s, t),
            K_CI8 => self.sample_k::<K_CI8>(tile, s, t),
            K_IA4 => self.sample_k::<K_IA4>(tile, s, t),
            K_IA8 => self.sample_k::<K_IA8>(tile, s, t),
            K_IA16 => self.sample_k::<K_IA16>(tile, s, t),
            K_I4 => self.sample_k::<K_I4>(tile, s, t),
            _ => self.sample_k::<K_I8>(tile, s, t),
        }
    }

    #[inline(always)]
    fn sample_k<const K: u8>(&self, tile: &Tile, s: i32, t: i32) -> [i32; 4] {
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
        let ws = |v: i32| Self::wrap(v, mask_s, ms, cs, max_s) as usize;
        let wt = |v: i32| Self::wrap(v, mask_t, mt, ct, max_t) as usize;
        let base = (tile.tmem * 8) as usize;
        let line = (tile.line * 8) as usize;
        let pal = tile.palette as usize;
        // Filtrage bilinéaire demandé (hors mode copie) : quatre texels voisins pondérés.
        if (self.modes >> 45) & 1 != 0 && self.cycle_type() < 2 {
            let (fs, ft) = (s & 31, t & 31);
            let (s0, s1, t0, t1) = (ws(si), ws(si + 1), wt(ti_), wt(ti_ + 1));
            let a = self.texel_k::<K>(base, line, pal, s0, t0);
            let b = self.texel_k::<K>(base, line, pal, s1, t0);
            let c = self.texel_k::<K>(base, line, pal, s0, t1);
            let d = self.texel_k::<K>(base, line, pal, s1, t1);
            let mut out = [0; 4];
            for k in 0..4 {
                let top = a[k] * (32 - fs) + b[k] * fs;
                let bot = c[k] * (32 - fs) + d[k] * fs;
                out[k] = (top * (32 - ft) + bot * ft) >> 10;
            }
            return out;
        }
        self.texel_k::<K>(base, line, pal, ws(si), wt(ti_))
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
        // Poids nuls (cas courants) : une des deux couleurs telle quelle ; sinon une seule division.
        if b == 0 && a != 0 {
            return [p[0], p[1], p[2], pix[3]];
        }
        if a == 0 && b != 0 {
            return [mc[0], mc[1], mc[2], pix[3]];
        }
        let sum = (a + b).max(1);
        let inv = (1 << 16) / sum;
        let mut out = [0; 4];
        for k in 0..3 {
            out[k] = (((p[k] * a + mc[k] * b) * inv) >> 16).clamp(0, 255);
        }
        out[3] = pix[3];
        out
    }

    /// Le mélangeur du cycle lit-il l'image (couleur ou alpha de la mémoire) ?
    fn blend_reads_mem(&self, cycle: usize) -> bool {
        let m = self.modes;
        let sh = if cycle == 0 { 0 } else { 2 };
        ((m >> (30 - sh)) & 3) == 1 || ((m >> (22 - sh)) & 3) == 1 || ((m >> (18 - sh)) & 3) == 1
    }

    // --- Écriture des pixels ---

    fn read_color(&self, _rdram: &[u8], x: i32, y: i32) -> [i32; 4] {
        let s = &self.cs;
        if self.color_image.size == 3 {
            let Some(a) = s.at(x, y, 4) else { return [0; 4] };
            [s.rd(a) as i32, s.rd(a + 1) as i32, s.rd(a + 2) as i32, s.rd(a + 3) as i32]
        } else {
            let Some(a) = s.at(x, y, 2) else { return [0; 4] };
            from5551(((s.rd(a) as u16) << 8) | s.rd(a + 1) as u16)
        }
    }

    fn write_color(&self, _rdram: &mut [u8], x: i32, y: i32, c: [i32; 4]) {
        let s = &self.cs;
        if self.color_image.size == 3 {
            let Some(a) = s.at(x, y, 4) else { return };
            for k in 0..4 {
                s.wr(a + k, c[k].clamp(0, 255) as u8);
            }
        } else {
            let Some(a) = s.at(x, y, 2) else { return };
            let v = to5551(c);
            s.wr(a, (v >> 8) as u8);
            s.wr(a + 1, v as u8);
        }
        s.mark(x, y);
    }

    /// Valeur brute (format de l'image) écrite telle quelle : remplissage.
    fn write_raw(&self, x: i32, y: i32, v: u32) {
        let s = &self.cs;
        if self.color_image.size == 3 {
            if let Some(a) = s.at(x, y, 4) {
                for (i, b) in v.to_be_bytes().iter().enumerate() {
                    s.wr(a + i, *b);
                }
            }
        } else if let Some(a) = s.at(x, y, 2) {
            s.wr(a, (v >> 8) as u8);
            s.wr(a + 1, v as u8);
        }
        s.mark(x, y);
    }

    fn z_test(&self, _rdram: &mut [u8], x: i32, y: i32, z: u32) -> bool {
        let m = self.modes;
        let compare = m & (1 << 4) != 0;
        let update = m & (1 << 5) != 0;
        if !compare && !update {
            return true;
        }
        let s = &self.zs;
        let Some(a) = s.at(x, y, 2) else { return true };
        // Profondeur gardée sur 16 bits (z sur 18 bits ÷ 4) ; l'effacement des jeux (0xFFFC) reste le plus loin.
        let old = ((s.rd(a) as u32) << 8) | s.rd(a + 1) as u32;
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
            s.wr(a, (v >> 8) as u8);
            s.wr(a + 1, v as u8);
            s.mark(x, y);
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
        if self.dbg_probe == Some((x, y)) {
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
            if self.dbg_probe == Some((x, y)) {
                eprintln!("probe zfail z={} zaddr={:x} img={:x} c={:?}", z, self.z_addr, self.color_image.addr, c);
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
                let mem = if self.blend_reads_mem(0) || (m >> 28) & 3 == 1 { self.read_color(rdram, x, y) } else { [0; 4] };
                let b = self.blend_pixel(0, c, mem, inp.shade[3]);
                match (m >> 28) & 3 {
                    0 => b,
                    1 => mem,
                    2 => [self.blend[0], self.blend[1], self.blend[2], b[3]],
                    _ => [self.fog[0], self.fog[1], self.fog[2], b[3]],
                }
            } else if p_sel == 3 {
                let mem = if self.blend_reads_mem(0) { self.read_color(rdram, x, y) } else { [0; 4] };
                self.blend_pixel(0, c, mem, inp.shade[3])
            } else {
                c
            }
        };
        if self.dbg_probe == Some((x, y)) {
            let t = &self.tiles[0];
            eprintln!(
                "probe cyc={} cc={:014x} modes={:014x} shade={:?} t0={:?} t1={:?} c={:?} out={:?} z={} prim={:?} env={:?} tile0 fmt={} sz={} tm={:x} ln={} fog={:?} blend={:?}",
                self.cycle_type(), self.combine, self.modes, inp.shade, inp.tex0, inp.tex1, c, out, z, self.prim, self.env, t.format, t.size, t.tmem, t.line, self.fog, self.blend
            );
        }
        self.write_color(rdram, x, y, out);
        self.pixels += 1;
    }

    /// Pixel (en pixels de la surface : natifs × k) dans le rectangle de découpe et l'image.
    fn in_scissor(&self, x: i32, y: i32) -> bool {
        let (xh, yh, xl, yl) = self.scissor;
        let k = self.k;
        x >= (xh * k) >> 2 && x < (xl * k) >> 2 && y >= (yh * k) >> 2 && y < (yl * k) >> 2 && (x as u32) < self.color_image.width * k as u32
    }

    // --- Primitives ---
    //
    // Coordonnées des boucles en pixels de la surface : natifs × k (résolution interne), les valeurs des
    // primitives restant calculées en coordonnées natives.

    fn fill_rect(&mut self, w0: u64, rdram: &mut [u8]) {
        let xl = ((w0 >> 44) & 0xFFF) as i32;
        let yl = ((w0 >> 32) & 0xFFF) as i32;
        let xh = ((w0 >> 12) & 0xFFF) as i32;
        let yh = (w0 & 0xFFF) as i32;
        let fill_mode = self.cycle_type() == 3;
        self.note_drawn();
        if let Some(g) = self.gpu.clone() {
            let mut g = g.lock().unwrap();
            let k = g.k as i32;
            let (x1, y1) = if fill_mode { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { ((xl >> 2) * k, (yl >> 2) * k) };
            let mut words = [0u32; super::rdp_gpu::PW];
            words[0] = 2;
            words[38..42].copy_from_slice(&[(xh >> 2) * k, (yh >> 2) * k, x1, y1].map(|v| v as u32));
            self.gpu_emit(&mut g, &mut words, ((xh >> 2) - 1, (yh >> 2) - 1, (xl >> 2) + 2, (yl >> 2) + 2), rdram);
            return;
        }
        self.prepare(rdram);
        let k = self.k;
        // Bords natifs en 10.2 ; en mode remplissage le bas et la droite sont compris.
        let (x1, y1) = if fill_mode { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { ((xl >> 2) * k, (yl >> 2) * k) };
        let (x0, y0) = ((xh >> 2) * k, (yh >> 2) * k);
        for y in y0..y1 {
            if !self.owns(y) {
                continue;
            }
            for x in x0..x1 {
                if !self.in_scissor(x, y) {
                    continue;
                }
                if fill_mode {
                    let v = if self.color_image.size == 3 {
                        self.fill_color
                    } else if (x / k) & 1 == 0 {
                        self.fill_color >> 16
                    } else {
                        self.fill_color & 0xFFFF
                    };
                    self.write_raw(x, y, v);
                    self.pixels += 1;
                    if self.dbg_probe == Some((x, y)) {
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
        let (_, use1) = self.tex_use();
        if copy {
            // En mode copie, le RDP sort quatre pixels par cycle : le pas donné vaut quatre fois celui d'un
            // pixel.
            dsdx >>= 2;
        }
        self.note_drawn();
        if let Some(g) = self.gpu.clone() {
            let mut g = g.lock().unwrap();
            let k = g.k as i32;
            let (x1, y1) = if self.cycle_type() >= 2 { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { (((xl + 3) >> 2) * k, ((yl + 3) >> 2) * k) };
            let mut words = [0u32; super::rdp_gpu::PW];
            words[0] = 1;
            words[1] = ((tile as u32) << 8) | if flip { 16 } else { 0 };
            words[38..46].copy_from_slice(&[(xh >> 2) * k, (yh >> 2) * k, x1, y1, s0, t0, dsdx, dtdy].map(|v| v as u32));
            self.gpu_emit(&mut g, &mut words, ((xh >> 2) - 1, (yh >> 2) - 1, (xl >> 2) + 2, (yl >> 2) + 2), rdram);
            return;
        }
        self.prepare(rdram);
        let k = self.k;
        let (x1, y1) = if self.cycle_type() >= 2 { (((xl >> 2) + 1) * k, ((yl >> 2) + 1) * k) } else { (((xl + 3) >> 2) * k, ((yl + 3) >> 2) * k) };
        let (x0, y0) = ((xh >> 2) * k, (yh >> 2) * k);
        // Coordonnées de texture du pixel natif qui contient le pixel de la surface : les rectangles
        // (fonds, sprites, textes en 2D) restent tels que sur la console ; échantillonnés entre deux lignes
        // de texels, ceux d'une ligne de haut mélangeaient la ligne suivante, absente (rayures).
        let step = |d: i32, n: i32| -> i32 { (d * n.div_euclid(k)) >> 5 };
        for y in y0..y1 {
            if !self.owns(y) {
                continue;
            }
            for x in x0..x1 {
                if !self.in_scissor(x, y) {
                    continue;
                }
                let (dx, dy) = (x - x0, y - y0);
                // s, t en 10.5 ; pentes en 5.10.
                let (mut s, mut t) = (s0 + step(dsdx, dx), t0 + step(dtdy, dy));
                if flip {
                    s = s0 + step(dsdx, dy);
                    t = t0 + step(dtdy, dx);
                }
                let tex0 = self.sample(tile, s, t);
                if self.dbg_probe == Some((x, y)) {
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
                    self.write_color(rdram, x, y, tex0);
                    self.pixels += 1;
                } else {
                    let tex1 = if use1 { self.sample((tile + 1) & 7, s, t) } else { [0; 4] };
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
        let (use0, use1) = self.tex_use();
        let y_top = yh.floor();
        let (_, syh, _, syl) = self.scissor;
        self.note_drawn();
        if let Some(g) = self.gpu.clone() {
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
            self.gpu_emit(&mut g, &mut words, bbox, rdram);
            return;
        }
        self.prepare(rdram);
        let k = self.k;
        let kf = k as f64;
        // Lignes (de la surface) dont le centre est dans [yh, yl) : la première est arrondi_sup(yh − ½)
        // (avec arrondi_sup(yh), la première ligne d'un triangle sautait quand yh tombait dans la moitié
        // haute d'une ligne).
        let first = ((yh * kf - 0.5).ceil() as i32).max((syh * k) >> 2);
        let last = ((yl * kf - 0.5).ceil() as i32).min((syl * k) >> 2);
        for y in first..last {
            if !self.owns(y) {
                continue;
            }
            // Centre de la ligne en coordonnées natives.
            let yc = (y as f64 + 0.5) / kf;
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
            let xs = (left * kf - 0.5).ceil() as i32;
            let xe = (right * kf - 0.5).ceil() as i32;
            for x in xs..xe {
                if !self.in_scissor(x, y) {
                    continue;
                }
                // Valeurs (couleur, texture, profondeur) prises au coin du pixel et en haut de la ligne,
                // comme le RDP : au centre, les pixels de bord dépassent du triangle et la texture bouclait
                // jusqu'à son autre bord (points parasites).
                // Bord principal pris à la même hauteur (haut de la ligne) : pris au centre, la texture se
                // décalait de la moitié de la pente du bord (4 pixels sur un bord très incliné, textes
                // coupés en deux triangles déformés le long de la diagonale).
                let dy = y as f64 / kf - y_top;
                let dx = x as f64 / kf - (xh + dxhdy * dy);
                let val = |a: (f64, f64, f64)| a.0 + a.2 * dy + a.1 * dx;
                let shade_c = if shade { [val(sh[0]), val(sh[1]), val(sh[2]), val(sh[3])].map(|v| (v as i32).clamp(0, 255)) } else { [0; 4] };
                let (tex0, tex1) = if tex {
                    let (s, t, ww) = (val(tx[0]), val(tx[1]), val(tx[2]));
                    let (s, t) = if persp && ww.abs() > 1e-6 { (s / ww * 32768.0, t / ww * 32768.0) } else { (s, t) };
                    let (si, ti) = (s as i32, t as i32);
                    (
                        if use0 { self.sample(tile, si, ti) } else { [0; 4] },
                        if use1 { self.sample((tile + 1) & 7, si, ti) } else { [0; 4] },
                    )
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
