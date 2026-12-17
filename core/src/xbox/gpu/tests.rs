//! Scènes au hasard exécutées par le dessin logiciel et par le processeur graphique, surfaces comparées en
//! mémoire (image et profondeur), ainsi que les octets lus par le programme en cours de scène.
//!
//! Tolérances, par famille (voir chaque essai) :
//! - couleurs unies, textures au plus proche lues au centre des texels, tests, stencil, masques, découpes,
//!   effacements, formats, accès du programme, sommets sur la grille du seizième de pixel : aucune différence ;
//! - dégradés, brouillard, perspective, bilinéaire, mélange : flottants 32 bits du matériel contre plans en
//!   64 bits, arrondi du mélange au plus proche : écart de 1 par composante ;
//! - profondeur des triangles inclinés sur 24 bits : la profondeur normalisée du matériel n'a que 24 bits de
//!   mantisse : écart de 1 (aucun sur 16 bits) ;
//! - sommets quelconques : le matériel range les sommets sur une grille du 256e de pixel ; un centre de pixel à
//!   moins de cette distance d'une arête peut changer de côté : pixels comptés et bornés (voir `quelconques`) ;
//! - images en 16 bits avec mélange : la couleur garde ici 8 bits entre deux tracés : écart de 1 (sur 5 ou 6 bits).
use super::super::nv2a::Nv2a;
use super::*;

struct Rng(std::cell::Cell<u64>);
impl Rng {
    fn u(&self) -> u32 {
        let v = self.0.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0.set(v);
        let x = v ^ v >> 33;
        (x.wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32) as u32
    }
    fn n(&self, n: u32) -> u32 {
        self.u() % n.max(1)
    }
    fn f(&self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.u() >> 8) as f32 / (1 << 24) as f32
    }
    fn p(&self, percent: u32) -> bool {
        self.n(100) < percent
    }
    fn of<T: Copy>(&self, v: &[T]) -> T {
        v[self.n(v.len() as u32) as usize]
    }
}

const RAM: usize = 0x80_0000;
const FB: u32 = 0x10_0000;
const ZB: u32 = 0x20_0000;
const FB2: u32 = 0x30_0000;
const TEX: u32 = 0x40_0000;
const W: u32 = 200;
const H: u32 = 120;

/// Une machine réduite au NV2A : mémoire et méthodes de la classe 3D.
struct Rig {
    ram: Vec<u8>,
    nv: Nv2a,
}

#[derive(Clone)]
enum Step {
    /// Méthode de la classe 3D.
    M(u32, u32),
    /// Écriture du programme en mémoire.
    Poke(u32, Vec<u8>),
    /// Lecture du programme : les octets lus sont comparés.
    Peek(u32, u32),
}

impl Rig {
    /// `gpu` : réglages du processeur graphique (None : dessin logiciel). None si aucun processeur graphique.
    fn new(gpu: Option<&Opts>, k: u32, fault: u32) -> Option<Rig> {
        let mut ram = vec![0u8; RAM + 64];
        let mut nv = Nv2a::new(ram.as_mut_ptr() as usize, RAM).unwrap();
        if let Some(o) = gpu {
            let mut g = Gpu::new(ram.as_mut_ptr() as usize, RAM, None, o).ok()?;
            g.set_scale(k);
            g.fault = fault;
            nv.gpu = Some(g);
        }
        Some(Rig { ram, nv })
    }
    /// Exécute la scène ; rend les octets lus par le programme.
    fn run(&mut self, steps: &[Step]) -> Vec<u8> {
        let mut read = Vec::new();
        let mut tmp = Vec::new();
        for s in steps {
            match s {
                Step::M(m, v) => self.nv.kelvin(*m, *v),
                Step::Poke(a, d) => {
                    // Comme le processeur : la page gardée revient d'abord, puis l'écriture.
                    if let Some(g) = self.nv.gpu.as_mut() {
                        for page in *a >> 12..=(*a + d.len() as u32 - 1) >> 12 {
                            g.page_hit(page);
                        }
                        g.take_guards(&mut tmp);
                    }
                    self.ram[*a as usize..*a as usize + d.len()].copy_from_slice(d);
                }
                Step::Peek(a, n) => {
                    if let Some(g) = self.nv.gpu.as_mut() {
                        for page in *a >> 12..=(*a + *n - 1) >> 12 {
                            g.page_hit(page);
                        }
                        g.take_guards(&mut tmp);
                    }
                    read.extend_from_slice(&self.ram[*a as usize..(*a + *n) as usize]);
                }
            }
        }
        if let Some(g) = self.nv.gpu.as_mut() {
            g.sync_all();
        }
        read
    }
}

/// Ce que fait varier une famille de scènes.
#[derive(Clone, Copy, Default)]
struct Fam {
    /// Format de l'image imposé (sinon au hasard parmi 3, 4, 5, 8 et parfois 1, 2).
    fmt: Option<u32>,
    /// 0 sans texture, 1 rectangles lus au centre des texels (au plus proche), 2 triangles quelconques, 3 bilinéaire.
    tex: u8,
    /// Couleurs différentes aux sommets, perspective, brouillard.
    gouraud: bool,
    persp: bool,
    fog: bool,
    /// Tests de profondeur, stencil, alpha ; masques ; découpes.
    tests: bool,
    stencil: bool,
    alpha_test: bool,
    masks: bool,
    clips: bool,
    blend: bool,
    /// Profondeur différente aux sommets.
    slope: bool,
    /// Sommets hors de la grille du seizième de pixel.
    free: bool,
    /// Combineurs au hasard (sinon : diffuse, ou diffuse × texture).
    combiners: bool,
    /// Points, lignes, éventails, bandes, quadrilatères.
    prims: bool,
    /// Accès du programme en cours de scène, texture prise dans l'image, seconde image.
    access: bool,
    swizzled: bool,
    z16: bool,
    /// Profondeur écrite sans test (l'image n'en dépend pas).
    zalways: bool,
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

struct Gen {
    r: Rng,
    s: Vec<Step>,
    fam: Fam,
    fmt: u32,
    z16: bool,
    swz: bool,
    /// Textures posées : (adresse, taille log2).
    tex_log: [u32; 4],
}

impl Gen {
    fn m(&mut self, m: u32, v: u32) {
        self.s.push(Step::M(m, v));
    }
    fn attr(&mut self, a: u32, v: [f32; 4]) {
        for (c, x) in v.iter().enumerate() {
            self.m(0x1A00 + 16 * a + 4 * c as u32, f(*x));
        }
    }
    /// Sommet à l'écran (x, y, z, w), couleurs et coordonnées de texture.
    fn vertex(&mut self, p: [f32; 4], d: [f32; 4], sp: [f32; 4], t: [[f32; 4]; 4]) {
        self.attr(3, d);
        self.attr(4, sp);
        for (j, c) in t.iter().enumerate() {
            self.attr(9 + j as u32, *c);
        }
        self.attr(0, [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]]);
    }
    fn surface(&mut self, color: u32, w: u32, h: u32) {
        let bpp = Surface::bpp(self.fmt) as u32;
        let zb = if self.z16 { 2 } else { 4 };
        let (lw, lh) = (w.trailing_zeros(), h.trailing_zeros());
        self.m(0x200, w << 16);
        self.m(0x204, h << 16);
        self.m(0x208, self.fmt | (if self.z16 { 1 } else { 2 }) << 4 | (if self.swz { 2 } else { 1 }) << 8 | lw << 16 | lh << 24);
        self.m(0x20C, (w * bpp + 8) | (w * zb + 16) << 16);
        self.m(0x210, color);
        self.m(0x214, ZB);
    }
    fn color(&mut self) -> [f32; 4] {
        std::array::from_fn(|_| self.r.n(256) as f32 / 255.0)
    }
    /// Texture au hasard pour l'étage `st` ; rend sa taille.
    fn texture(&mut self, st: u32, smooth: bool) -> (u32, u32) {
        let (mut lw, mut lh) = (self.r.n(4) + 2, self.r.n(4) + 2);
        let addr = TEX + 0x4_0000 * st;
        // Formats entrelacés : 8888, 565, 4444, 1555 ; linéaire : 8888.
        let mut code = self.r.of(&[0x06, 0x06, 0x05, 0x04, 0x02, 0x12]);
        if st > 0 && self.fam.tex == 1 {
            // Lecture au centre des texels : même taille et mêmes coordonnées pour tous les étages.
            let t = self.tex_log[0];
            (lw, lh) = (t & 255, t >> 8 & 255);
            code = if t >> 16 != 0 { 0x12 } else { self.r.of(&[0x06, 0x05, 0x04]) };
        }
        let (w, h) = (1 << lw, 1 << lh);
        let n = (w * h * 4) as usize;
        let data: Vec<u8> = (0..n).map(|_| self.r.u() as u8).collect();
        self.s.push(Step::Poke(addr, data));
        let b = 0x1B00 + 64 * st;
        self.m(b, addr);
        self.m(b + 4, code << 8 | lw << 20 | lh << 24 | 1 << 16);
        let wrap = [1, 2, 3, 4, 5];
        let (wu, wv) = (self.r.of(&wrap), self.r.of(&wrap));
        self.m(b + 8, wu | wv << 8);
        self.m(b + 12, 1 << 30 | if self.fam.alpha_test && self.r.p(30) { 4 } else { 0 });
        self.m(b + 16, (w * 4) << 16);
        self.m(b + 20, if smooth { 2 << 24 } else { 1 << 24 });
        self.m(b + 28, w << 16 | h);
        self.m(b + 36, self.r.u());
        self.tex_log[st as usize] = lw | lh << 8 | ((code == 0x12) as u32) << 16;
        (w, h)
    }
    fn state(&mut self) {
        let fam = self.fam;
        // Combineurs.
        if fam.combiners {
            let n = 1 + self.r.n(4);
            self.m(0x1E60, n | self.r.u() & 0x11000);
            for k in 0..8 {
                let (ci, ai) = (self.r.u(), self.r.u());
                let mut co = self.r.u() & 0xF_FFFF;
                let ao = self.r.u() & 0x3_FFFF & !0xFFF | [0xC00, 0x0C0, 0xD0C, 0x0C][self.r.n(4) as usize];
                // Destinations différentes (écritures simultanées au même registre : indéfinies).
                co = co & !0xFFF | [0xC00, 0x0C0, 0xDC0, 0xC0D, 0x4C5][self.r.n(5) as usize];
                self.m(0xAC0 + 4 * k, ci);
                self.m(0x260 + 4 * k, ai);
                self.m(0x1E40 + 4 * k, co);
                self.m(0xAA0 + 4 * k, ao);
                self.m(0xA60 + 4 * k, self.r.u());
                self.m(0xA80 + 4 * k, self.r.u());
            }
            let fin = self.r.p(80);
            self.m(0x288, if fin { self.r.u() } else { 0 });
            self.m(0x28C, if fin { self.r.u() } else { 0 });
            self.m(0x1E20, self.r.u());
            self.m(0x1E24, self.r.u());
        } else {
            // Sortie : diffuse, ou diffuse × texture 0 (couleur et alpha).
            self.m(0x1E60, 1);
            let t = fam.tex != 0;
            self.m(0xAC0, if t { 0x0408_0000 } else { 0x0420_0000 });
            self.m(0x260, if t { 0x1418_0000 } else { 0x1430_0000 });
            self.m(0x1E40, 0xC00);
            self.m(0xAA0, 0xC00);
            self.m(0x288, 0);
            self.m(0x28C, 0);
        }
        // Étages de texture.
        let mut prog = 0;
        if fam.tex != 0 {
            let n = if fam.combiners { 1 + self.r.n(4) } else { 1 };
            for st in 0..4 {
                if st < n {
                    self.texture(st, fam.tex == 3);
                    prog |= 1 << (5 * st);
                } else {
                    self.m(0x1B00 + 64 * st + 12, 0);
                }
            }
        }
        self.m(0x1E70, prog);
        self.m(0x1E78, 0);
        // Tests.
        let on = |g: &mut Gen, flag: bool, p: u32| (flag && g.r.p(p)) as u32;
        let v = on(self, fam.tests, 70);
        self.m(0x30C, v);
        let v = if fam.zalways { 0x207 } else { 0x200 + self.r.n(8) };
        self.m(0x354, v);
        let v = (fam.zalways || self.r.p(70)) as u32;
        self.m(0x35C, v);
        self.m(0x1D78, 0);
        let v = on(self, fam.stencil, 70);
        self.m(0x32C, v);
        let v = 0x200 + self.r.n(8);
        self.m(0x364, v);
        let v = self.r.n(256);
        self.m(0x368, v);
        let v = if self.r.p(50) { 0xFF } else { self.r.n(256) };
        self.m(0x36C, v);
        let v = if self.r.p(50) { 0xFF } else { self.r.n(256) };
        self.m(0x360, v);
        let ops = [0x1E00, 0, 0x1E01, 0x1E02, 0x1E03, 0x150A, 0x8507, 0x8508];
        for j in 0..3 {
            let v = self.r.of(&ops);
            self.m(0x370 + 4 * j, v);
        }
        let v = on(self, fam.alpha_test, 60);
        self.m(0x300, v);
        let v = 0x200 + self.r.n(8);
        self.m(0x33C, v);
        let v = self.r.n(256);
        self.m(0x340, v);
        let v = if fam.masks && self.r.p(60) { self.r.u() & 0x0101_0101 } else { 0x0101_0101 };
        self.m(0x358, v);
        // Mélange.
        let v = on(self, fam.blend, 80);
        self.m(0x304, v);
        let fs = [0, 1, 0x300, 0x301, 0x302, 0x303, 0x304, 0x305, 0x306, 0x307, 0x308, 0x8001, 0x8002];
        let v = self.r.of(&fs);
        self.m(0x344, v);
        let v = self.r.of(&fs[..10]);
        self.m(0x348, v);
        let v = self.r.of(&[0x8006, 0x8006, 0x8007, 0x8008, 0x800A, 0x800B]);
        self.m(0x350, v);
        let v = self.r.u();
        self.m(0x34C, v);
        // Brouillard : facteur linéaire tiré de l'alpha de la couleur spéculaire.
        let v = on(self, fam.fog, 70);
        self.m(0x2A4, v);
        self.m(0x29C, 0x2601);
        self.m(0x2A0, 0);
        self.m(0x9C0, f(1.0));
        self.m(0x9C4, f(1.0));
        let v = self.r.u();
        self.m(0x2A8, v);
        self.m(0x37C, if self.r.p(15) { 0x1D00 } else { 0x1D01 });
        // Découpes : une (ciseaux), plusieurs ou exclusion (programme).
        let n = if fam.clips && self.r.p(60) { 1 + self.r.n(3) } else { 0 };
        for j in 0..8 {
            let (mut h, mut v) = (0, 0);
            if j < n {
                let (x0, y0) = (self.r.n(W - 20), self.r.n(H - 20));
                let (x1, y1) = (x0 + 10 + self.r.n(W - x0 - 10), y0 + 10 + self.r.n(H - y0 - 10));
                h = x0 | (x1 - 1).min(W - 1) << 16;
                v = y0 | (y1 - 1).min(H - 1) << 16;
            }
            self.m(0x2C0 + 4 * j, h);
            self.m(0x2E0 + 4 * j, v);
        }
        self.m(0x2B4, (n > 0 && self.r.p(30)) as u32);
        self.m(0x308, self.r.p(20) as u32);
        self.m(0x39C, 0x404 + self.r.n(2));
        self.m(0x3A0, 0x900 + self.r.n(2));
    }
    fn coord(&mut self, max: u32) -> f32 {
        if self.fam.free {
            self.r.f(-20.0, max as f32 + 20.0)
        } else {
            (self.r.n((max + 40) * 16) as f32 - 320.0) / 16.0
        }
    }
    fn clear(&mut self) {
        let (x0, y0) = (self.r.n(W), self.r.n(H));
        let (x1, y1) = (x0 + self.r.n(W - x0), y0 + self.r.n(H - y0));
        let full = self.r.p(40);
        self.m(0x1D98, if full { (W - 1) << 16 } else { x0 | x1 << 16 });
        self.m(0x1D9C, if full { (H - 1) << 16 } else { y0 | y1 << 16 });
        let v = self.r.u();
        self.m(0x1D90, v);
        let v = self.r.u();
        self.m(0x1D8C, v);
        let bits = if self.r.p(50) { 0xF3 } else { self.r.n(256) & 0xF3 };
        self.m(0x1D94, bits);
    }
    fn draw(&mut self) {
        let fam = self.fam;
        let persp = fam.persp && self.r.p(70);
        let zmax: f32 = if self.z16 { 65535.0 } else { 16_777_215.0 };
        let zs = [0.0, 1.0, 0.25, 0.5, 0.75];
        if fam.tex == 1 {
            // Rectangle aligné : chaque pixel lit le centre d'un texel.
            let (lw, lh, lin) = (self.tex_log[0] & 255, self.tex_log[0] >> 8 & 255, self.tex_log[0] >> 16 != 0);
            let (tw, th) = ((1 << lw) as f32, (1 << lh) as f32);
            let (x0, y0) = (self.r.n(W - 8) as f32, self.r.n(H - 8) as f32);
            let (nx, ny) = ((1 + self.r.n(48)) as f32, (1 + self.r.n(40)) as f32);
            let (u0, v0) = (self.r.n(64) as f32 - 16.0, self.r.n(64) as f32 - 16.0);
            let z = (self.r.of(&zs) * zmax).floor();
            let d = self.color();
            self.m(0x17FC, 8);
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let (u, v) = (u0 + dx * nx, v0 + dy * ny);
                let t = if lin { [u, v, 0.0, 1.0] } else { [u / tw, v / th, 0.0, 1.0] };
                self.vertex([x0 + dx * nx, y0 + dy * ny, z, 1.0], d, [0.0; 4], [t; 4]);
            }
            self.m(0x17FC, 0);
            return;
        }
        let prim = if fam.prims { self.r.of(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) } else { 5 };
        let n = match prim {
            1 => 1 + self.r.n(6),
            2 => 2 * (1 + self.r.n(3)),
            3 | 4 => 2 + self.r.n(4),
            5 => 3 * (1 + self.r.n(3)),
            8 => 4,
            _ => 3 + self.r.n(4),
        };
        if prim == 1 {
            self.m(0x43C, 8 * (1 + self.r.n(6)));
            self.m(0x31C, 0);
        }
        let flat_d = self.color();
        let flat_z = (self.r.of(&zs) * zmax).floor();
        self.m(0x17FC, prim);
        for _ in 0..n {
            let (x, y) = (self.coord(W), self.coord(H));
            let z = if fam.slope { self.r.f(0.0, zmax) } else { flat_z };
            let w = if persp { self.r.of(&[0.5, 1.0, 2.0, 4.0]) } else { 1.0 };
            let d = if fam.gouraud { self.color() } else { flat_d };
            let sp = if fam.gouraud || fam.fog { self.color() } else { [0.0; 4] };
            let t: [[f32; 4]; 4] = std::array::from_fn(|_| [self.r.f(-1.0, 2.0), self.r.f(-1.0, 2.0), self.r.f(-1.0, 1.0), if persp { self.r.f(0.5, 2.0) } else { 1.0 }]);
            let t = t.map(|c| if self.tex_log[0] >> 16 != 0 { [c[0] * 32.0, c[1] * 32.0, c[2], c[3]] } else { c });
            self.vertex([x, y, z, w], d, sp, t);
        }
        self.m(0x17FC, 0);
    }
}

fn scene(seed: u64, fam: Fam) -> Vec<Step> {
    let r = Rng(std::cell::Cell::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678));
    let fmt = fam.fmt.unwrap_or_else(|| r.of(&[3, 4, 5, 8, 8, 8, 1, 2, 7]));
    let z16 = fam.z16 || (!fam.stencil && r.p(25));
    let mut g = Gen { r, s: Vec::new(), fam, fmt, z16, swz: fam.swizzled, tex_log: [0; 4] };
    // Matrice composée : identité (les sommets donnent la position à l'écran).
    for j in 0..16 {
        g.m(0x680 + 4 * j, f(if j % 5 == 0 { 1.0 } else { 0.0 }));
    }
    for j in 0..4 {
        g.m(0xA20 + 4 * j, 0);
    }
    g.m(0x1E94, 4);
    let (w, h) = if fam.swizzled { (128, 64) } else { (W, H) };
    g.surface(FB, w, h);
    // Mémoire de départ au hasard (parfois) : elle doit être renvoyée au processeur graphique.
    if g.r.p(50) {
        let n = (h * (w * 4 + 16)) as usize;
        let d: Vec<u8> = (0..n).map(|_| g.r.u() as u8).collect();
        g.s.push(Step::Poke(FB, d.clone()));
        if g.r.p(50) {
            g.s.push(Step::Poke(ZB, d));
        }
    } else {
        g.m(0x1D98, (w - 1) << 16);
        g.m(0x1D9C, (h - 1) << 16);
        g.m(0x1D90, g.fmt * 0x0123_4567);
        g.m(0x1D8C, if g.r.p(50) { 0xFFFF_FF00 } else { 0x7FFF_FF55 });
        g.m(0x1D94, 0xF3);
    }
    let n = 4 + g.r.n(8);
    for i in 0..n {
        g.state();
        let k = 1 + g.r.n(4);
        for _ in 0..k {
            g.draw();
        }
        if fam.tests && g.r.p(25) && !fam.swizzled {
            g.clear();
        }
        if fam.access && !fam.swizzled {
            match g.r.n(6) {
                // Lecture, écriture par le programme.
                0 => {
                    let a = FB + g.r.n(H * W * 2);
                    g.s.push(Step::Peek(a, 1 + g.r.n(2000)));
                }
                1 => {
                    let a = FB + g.r.n(H * W * 2) & !3;
                    let d: Vec<u8> = (0..4 * (1 + g.r.n(300))).map(|_| g.r.u() as u8).collect();
                    g.s.push(Step::Poke(a, d));
                }
                2 => {
                    let a = ZB + g.r.n(H * W * 2);
                    g.s.push(Step::Peek(a, 1 + g.r.n(500)));
                }
                // Seconde image, puis retour ; la première sert de texture (format linéaire 8888).
                3 if i + 1 < n => {
                    let other = if g.r.p(50) { FB2 } else { FB };
                    g.surface(other, W, H);
                }
                _ => {}
            }
        }
    }
    g.s
}

/// Voies d'un pixel (r, v, b, a ou bit libre) selon le format.
fn chans(fmt: u32, v: u32) -> [i32; 4] {
    match fmt {
        1 | 2 => [(v >> 10 & 31) as i32, (v >> 5 & 31) as i32, (v & 31) as i32, (v >> 15 & 1) as i32],
        3 => [(v >> 11 & 31) as i32, (v >> 5 & 63) as i32, (v & 31) as i32, 0],
        _ => [(v >> 16 & 255) as i32, (v >> 8 & 255) as i32, (v & 255) as i32, (v >> 24) as i32],
    }
}

#[derive(Default, Debug)]
struct Diff {
    scenes: u32,
    /// Pixels comparés, différents (image), au-delà de la tolérance.
    px: u64,
    diff: u64,
    over: u64,
    max: i32,
    /// Profondeur : différents, au-delà de la tolérance, écart maximal ; stencil différent.
    zdiff: u64,
    zover: u64,
    zmax: i64,
    sdiff: u64,
    /// Octets lus par le programme différents.
    read: u64,
    first: Option<(u64, u32, u32, u32, u32)>,
}

/// Compare les deux mémoires (images FB et FB2, profondeur) après la scène `seed`.
fn compare(d: &mut Diff, seed: u64, fam: Fam, a: &Rig, b: &Rig, fmt: u32, z16: bool, tol: i32, ztol: i64) {
    let bpp = Surface::bpp(fmt);
    let rd = |r: &Rig, at: usize, n: usize| -> u32 {
        match n {
            2 => u16::from_le_bytes([r.ram[at], r.ram[at + 1]]) as u32,
            _ => u32::from_le_bytes(r.ram[at..at + 4].try_into().unwrap()),
        }
    };
    let (w, h) = if fam.swizzled { (128u32, 64u32) } else { (W, H) };
    let (lw, lh) = (w.trailing_zeros(), h.trailing_zeros());
    for base in [FB, FB2] {
        for y in 0..h {
            for x in 0..w {
                let at = base as usize + if fam.swizzled { swizzle(x, y, lw, lh) as usize * bpp } else { y as usize * (w as usize * bpp + 8) + x as usize * bpp };
                let (p, q) = (rd(a, at, bpp), rd(b, at, bpp));
                d.px += 1;
                if p != q {
                    d.diff += 1;
                    let (ca, cb) = (chans(fmt, p), chans(fmt, q));
                    let e = (0..4).map(|j| (ca[j] - cb[j]).abs()).max().unwrap();
                    d.max = d.max.max(e);
                    if e > tol {
                        d.over += 1;
                        d.first.get_or_insert((seed, x, y, p, q));
                    }
                }
            }
        }
    }
    let zb = if z16 { 2 } else { 4 };
    for y in 0..h {
        for x in 0..w {
            let at = ZB as usize + if fam.swizzled { swizzle(x, y, lw, lh) as usize * zb } else { y as usize * (w as usize * zb + 16) + x as usize * zb };
            let (p, q) = (rd(a, at, zb), rd(b, at, zb));
            if p != q {
                let (za, zc) = if z16 { (p as i64, q as i64) } else { ((p >> 8) as i64, (q >> 8) as i64) };
                if za != zc {
                    d.zdiff += 1;
                    d.zmax = d.zmax.max((za - zc).abs());
                    if (za - zc).abs() > ztol {
                        d.zover += 1;
                        d.first.get_or_insert((seed, x, y, p, q));
                    }
                }
                if !z16 && p & 0xFF != q & 0xFF {
                    d.sdiff += 1;
                    d.first.get_or_insert((seed, x, y, p, q));
                }
            }
        }
    }
}

fn opts() -> Opts {
    Opts::from_env()
}

/// `n` scènes de la famille par les deux dessins ; None sans processeur graphique.
fn family(fam: Fam, n: u64, tol: i32, ztol: i64, k: u32, fault: u32) -> Option<Diff> {
    let mut d = Diff::default();
    let mut g = Rig::new(Some(&opts()), k, fault)?;
    let mut s = Rig::new(None, 1, 0)?;
    for seed in 0..n {
        let steps = scene(seed, fam);
        // Format et profondeur de la scène : relus de ses réglages.
        let surf = steps.iter().find_map(|s| if let Step::M(0x208, v) = s { Some(*v) } else { None }).unwrap();
        s.ram.fill(0);
        g.ram.fill(0);
        if let Some(gp) = g.nv.gpu.as_mut() {
            gp.forget();
        }
        let (ra, rb) = (s.run(&steps), g.run(&steps));
        d.read += ra.iter().zip(&rb).filter(|(x, y)| x != y).count() as u64;
        d.scenes += 1;
        compare(&mut d, seed, fam, &s, &g, surf & 15, surf >> 4 & 15 == 1, tol, ztol);
    }
    if let Some(gp) = g.nv.gpu.as_ref() {
        println!("{}", gp.stats_line());
    }
    println!("{d:?}");
    Some(d)
}

fn exact(d: &Diff) {
    assert!(d.diff == 0 && d.zdiff == 0 && d.sdiff == 0 && d.read == 0, "{d:?}");
}

#[test]
fn uni() {
    let Some(d) = family(Fam::default(), 60, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn tests_stencil_masques() {
    let Some(d) = family(Fam { tests: true, stencil: true, alpha_test: true, masks: true, clips: true, ..Default::default() }, 120, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn primitives() {
    let Some(d) = family(Fam { tests: true, prims: true, ..Default::default() }, 80, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn textures_exactes() {
    let Some(d) = family(Fam { tex: 1, tests: true, alpha_test: true, ..Default::default() }, 100, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn entrelacee() {
    let Some(d) = family(Fam { tests: true, stencil: true, masks: true, swizzled: true, ..Default::default() }, 40, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn acces_du_programme() {
    let Some(d) = family(Fam { tests: true, stencil: true, access: true, ..Default::default() }, 120, 0, 0, 1, 0) else { return };
    exact(&d);
}

#[test]
fn degrades_perspective() {
    let Some(d) = family(Fam { fmt: Some(8), gouraud: true, persp: true, fog: true, ..Default::default() }, 80, 1, 0, 1, 0) else { return };
    assert!(d.over == 0 && d.zdiff == 0 && d.sdiff == 0, "{d:?}");
}

#[test]
fn melange() {
    let Some(d) = family(Fam { fmt: Some(8), blend: true, masks: true, ..Default::default() }, 100, 1, 0, 1, 0) else { return };
    assert!(d.over == 0 && d.zdiff == 0 && d.sdiff == 0, "{d:?}");
}

#[test]
fn melange_formats() {
    // 8 bits par voie : arrondi du mélange.
    for fmt in [4, 5, 7] {
        let Some(d) = family(Fam { fmt: Some(fmt), blend: true, ..Default::default() }, 40, 1, 0, 1, 0) else { return };
        assert!(d.over == 0 && d.zdiff == 0 && d.sdiff == 0, "{d:?}");
    }
    // 16 bits : la texture garde 8 bits entre deux tracés mélangés, le dessin logiciel revient à 5 ou 6 bits à
    // chaque fois ; l'écart d'un demi-pas par couche s'ajoute : 1 le plus souvent, jusqu'à 3 après des dizaines
    // de couches (moins d'un pixel sur 20 000 au-delà de 1 ici).
    for fmt in [1, 2, 3] {
        let Some(d) = family(Fam { fmt: Some(fmt), blend: true, ..Default::default() }, 40, 1, 0, 1, 0) else { return };
        assert!(d.max <= 3 && d.over * 20_000 < d.px && d.zdiff == 0 && d.sdiff == 0, "{d:?}");
    }
}

#[test]
fn bilineaire() {
    let Some(d) = family(Fam { fmt: Some(8), tex: 3, persp: true, ..Default::default() }, 80, 1, 0, 1, 0) else { return };
    assert!(d.over == 0, "{d:?}");
}

#[test]
fn profondeur_inclinee() {
    // Profondeur écrite sans test : l'image n'en dépend pas ; la profondeur interpolée en flottants 32 bits
    // s'arrondit parfois à l'entier voisin.
    // Sur 24 bits, le plan de profondeur du matériel (flottants 32 bits) s'écarte de celui du dessin logiciel
    // (64 bits) : jusqu'à 2^-17 de l'étendue.
    for z16 in [true, false] {
        let Some(d) = family(Fam { slope: true, z16, tests: true, zalways: true, stencil: !z16, ..Default::default() }, 60, 0, if z16 { 1 } else { 128 }, 1, 0) else { return };
        assert!(d.diff == 0 && d.zover == 0 && d.sdiff == 0 && d.zdiff > 0, "{d:?}");
    }
    // Avec le test : deux profondeurs à moins d'un pas l'une de l'autre peuvent se départager autrement ; les
    // pixels de l'image qui en dépendent sont bien plus rares que les profondeurs arrondies autrement.
    let Some(d) = family(Fam { slope: true, tests: true, z16: true, ..Default::default() }, 60, 0, 1, 1, 0) else { return };
    assert!(d.diff * 20 < d.zdiff && d.zmax <= 1 || d.diff == 0, "{d:?}");
}

#[test]
fn combineurs() {
    // Entrées constantes par triangle : seuls diffèrent les arrondis du calcul (produits et sommes fusionnés
    // ou non), jusqu'à 4 fois par l'échelle d'un combineur, puis le seuil du choix (alpha de R0 contre 0,5).
    let Some(d) = family(Fam { fmt: Some(8), combiners: true, tex: 1, alpha_test: true, ..Default::default() }, 50, 1, 0, 1, 0) else { return };
    assert!(d.over == 0, "{d:?}");
}

#[test]
fn quelconques() {
    // Sommets quelconques, dégradés, textures au plus proche : un pixel dont le centre est à moins d'un 256e de
    // pixel d'une arête peut changer de côté, un texel à la frontière aussi : au plus 1 pixel sur 2000 ici.
    let Some(d) = family(Fam { fmt: Some(8), free: true, gouraud: true, persp: true, tex: 2, prims: true, ..Default::default() }, 100, 1, 0, 1, 0) else { return };
    assert!(d.over * 2000 < d.px, "{d:?}");
}

#[test]
fn replis() {
    // Profondeur bornée écrite par le programme, profondeur du matériel sur 24 bits (écart de 1 admis alors).
    let run = |o: Opts, ztol: i64| {
        let mut d = Diff::default();
        let Some(mut g) = Rig::new(Some(&o), 1, 0) else { return };
        let mut s = Rig::new(None, 1, 0).unwrap();
        let fam = Fam { tests: true, stencil: true, masks: true, ..Default::default() };
        for seed in 0..40 {
            let steps = scene(seed, fam);
            let surf = steps.iter().find_map(|s| if let Step::M(0x208, v) = s { Some(*v) } else { None }).unwrap();
            s.ram.fill(0);
            g.ram.fill(0);
            g.nv.gpu.as_mut().unwrap().forget();
            s.run(&steps);
            g.run(&steps);
            compare(&mut d, seed, fam, &s, &g, surf & 15, surf >> 4 & 15 == 1, 0, ztol);
        }
        println!("{d:?}");
        assert!(d.diff == 0 && d.zover == 0 && d.sdiff == 0, "{d:?}");
    };
    run(Opts { no_clamp: true, ..opts() }, 0);
    run(Opts { no_float: true, ..opts() }, 1);
}

#[test]
fn resolutions() {
    // Échelle interne : rectangles alignés et effacements donnent les mêmes pixels une fois ramenés à l'échelle 1.
    for k in [2, 3, 4] {
        let Some(d) = family(Fam { tex: 1, tests: true, stencil: true, masks: true, access: true, ..Default::default() }, 30, 0, 0, k, 0) else { return };
        exact(&d);
    }
}

#[test]
fn fautes() {
    // Une faute volontaire dans le chemin du processeur graphique doit être vue par la famille qui la concerne.
    let all = Fam { tests: true, stencil: true, alpha_test: true, masks: true, clips: true, ..Default::default() };
    let cases = [(1, all), (2, Fam { tex: 1, ..Default::default() }), (3, Fam { fmt: Some(8), blend: true, ..Default::default() }), (4, Fam { access: true, ..Default::default() }), (5, all), (6, all)];
    for (fault, fam) in cases {
        let Some(d) = family(fam, 60, 1, 0, 1, fault) else { return };
        assert!(d.over + d.zover + d.sdiff > 0, "faute {fault} non vue : {d:?}");
    }
}

/// Périphérique d'essai : tient le contenu d'une page gardée et le rend au premier accès.
struct Holder {
    ram: *mut u8,
    held: Option<u32>,
    ask: Vec<(u32, u32, bool)>,
    hits: u32,
}
impl crate::x86::mem::Device for Holder {
    fn read(&mut self, _: u32, _: u32) -> Option<u32> {
        None
    }
    fn write(&mut self, _: u32, _: u32, _: u32) -> bool {
        false
    }
    fn port_in(&mut self, _: u16, _: u32) -> u32 {
        0
    }
    fn port_out(&mut self, _: u16, _: u32, _: u32) {}
    fn guard_hit(&mut self, page: u32) {
        self.hits += 1;
        if let Some(v) = self.held.take() {
            // SAFETY : page de la mémoire de l'essai.
            unsafe { (self.ram.add((page as usize) << 12) as *mut u32).write_unaligned(v) };
            self.ask.push((page, 1, false));
        }
    }
    fn guard_changes(&mut self, out: &mut Vec<(u32, u32, bool)>) {
        out.append(&mut self.ask);
    }
}

#[test]
fn pages_gardees() {
    use crate::x86::mem::Mem;
    // Lecture, écriture et copie du système sur une page gardée : le contenu tenu ailleurs revient d'abord, une
    // seule fois ; l'accès direct est coupé pendant la garde, puis rendu.
    for kind in 0..3 {
        let mut m = Mem::new(16 * 4096);
        m.map(0x8001_0000, 0, 16, true);
        let ram = m.ram.as_mut_ptr();
        m.dev = Box::new(Holder { ram, held: Some(0xDEAD_BEEF), ask: vec![(5, 1, true)], hits: 0 });
        let vp = (0x8001_5000u32 >> 12) as usize;
        assert!(m.rd[vp] != 0 && m.wr[vp] != 0);
        m.sync_guards();
        assert!(m.rd[vp] == 0 && m.wr[vp] == 0 && m.rd[vp + 1] != 0);
        match kind {
            0 => assert_eq!(m.r32(0x8001_5000), 0xDEAD_BEEF),
            1 => {
                m.w8(0x8001_5001, 0x11);
                assert_eq!(m.r32(0x8001_5000), 0xDEAD_11EF);
            }
            _ => {
                m.put_bytes(0x8001_4FFE, &[1, 2, 3, 4]);
                assert_eq!(m.r32(0x8001_5000), 0xDEAD_0403);
            }
        }
        assert!(m.rd[vp] != 0 && m.wr[vp] != 0);
        m.r32(0x8001_5000);
        m.touch_range(5 << 12, 4096);
    }
}

/// Sommets pris dans des tableaux, numéros répétés, réglages changés en cours de primitive, sommets immédiats qui
/// gardent les attributs du dernier sommet lu.
fn indexed(seed: u64) -> Vec<Step> {
    const VB: u32 = 0x50_0000;
    let mut s = scene(seed, Fam { gouraud: true, prims: true, free: true, slope: true, persp: true, ..Default::default() });
    let r = Rng(std::cell::Cell::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x55));
    let mut data = Vec::new();
    for _ in 0..64 {
        let w = r.of(&[1.0f32, 1.0, 2.0, -0.5]);
        for x in [r.f(-20.0, W as f32 + 20.0) * w, r.f(-20.0, H as f32 + 20.0) * w, r.f(0.0, 60000.0) * w, w] {
            data.extend_from_slice(&x.to_le_bytes());
        }
        data.extend_from_slice(&r.u().to_le_bytes());
        data.extend_from_slice(&r.u().to_le_bytes());
    }
    s.push(Step::Poke(VB, data));
    // Programme : position (divisée par w) et couleurs telles quelles, ou la chaîne fixe.
    let m = |s: &mut Vec<Step>, a: u32, v: u32| s.push(Step::M(a, v));
    m(&mut s, 0x1760, 2 | 4 << 4 | 24 << 8);
    m(&mut s, 0x1720, VB);
    m(&mut s, 0x1760 + 12, 4 | 4 << 4 | 24 << 8);
    m(&mut s, 0x1720 + 12, VB + 16);
    m(&mut s, 0x1760 + 16, 4 | 4 << 4 | 24 << 8);
    m(&mut s, 0x1720 + 16, VB + 20);
    for _ in 0..6 {
        m(&mut s, 0x17FC, r.of(&[2, 3, 4, 5, 5, 6, 7, 8, 9, 10]));
        for _ in 0..2 + r.n(12) {
            match r.n(12) {
                0 => m(&mut s, 0x680 + 4 * 5, f(r.f(0.5, 1.5))),
                1 => m(&mut s, 0x1720 + 12, VB + 16 + 24 * r.n(4)),
                2 => {
                    // Sommet immédiat : couleurs du dernier sommet lu.
                    for (j, x) in [r.f(0.0, W as f32), r.f(0.0, H as f32), 100.0, 1.0].iter().enumerate() {
                        m(&mut s, 0x1518 + 4 * j as u32, f(*x));
                    }
                }
                3 => m(&mut s, 0x1810, r.n(40) | 5 << 24),
                4 => m(&mut s, 0x1808, r.n(24)),
                _ => m(&mut s, 0x1800, r.n(24) | r.n(24) << 16),
            }
        }
        m(&mut s, 0x17FC, 0);
    }
    for k in 0..16 {
        m(&mut s, 0x1760 + 4 * k, 2);
    }
    s
}

/// Sommets repris d'une citation à l'autre : mêmes images que tout recalculer ; sur le processeur graphique aussi.
#[test]
fn sommets_repris() {
    let (mut a, mut b) = (Rig::new(None, 1, 0).unwrap(), Rig::new(None, 1, 0).unwrap());
    a.nv.no_reuse = true;
    let mut tris = 0;
    for seed in 0..150 {
        let steps = indexed(seed);
        a.ram.fill(0);
        b.ram.fill(0);
        a.run(&steps);
        b.run(&steps);
        assert!(a.ram == b.ram, "scène {seed}");
        assert_eq!(a.nv.triangles, b.nv.triangles);
        tris = a.nv.triangles;
    }
    println!("{tris} triangles");
}

/// Coût d'un maillage : 4096 sommets, 7938 triangles, programme de nxdk (8 instructions).
#[test]
#[ignore]
fn banc_sommets() {
    const VB: u32 = 0x50_0000;
    let Some(mut g) = Rig::new(Some(&opts()), 1, 0) else { return };
    let mut s = scene(3, Fam { fmt: Some(8), gouraud: true, ..Default::default() });
    let mut data = Vec::new();
    for j in 0..64 {
        for i in 0..64 {
            for x in [i as f32 / 32.0 - 1.0, j as f32 / 32.0 - 1.0, 0.5f32, 0.0, 0.0, 1.0, i as f32 / 8.0, j as f32 / 8.0] {
                data.extend_from_slice(&x.to_le_bytes());
            }
            data.extend_from_slice(&(i * 4 | j << 10 | 0xFF00_0000u32).to_le_bytes());
        }
    }
    s.push(Step::Poke(VB, data));
    let m = |s: &mut Vec<Step>, a: u32, v: u32| s.push(Step::M(a, v));
    for (k, o, ty, n) in [(0, 0, 2, 3), (2, 12, 2, 3), (9, 24, 2, 2), (3, 32, 4, 4)] {
        m(&mut s, 0x1760 + 4 * k, ty | n << 4 | 36 << 8);
        m(&mut s, 0x1720 + 4 * k, VB + o);
    }
    let code = [
        [0, 0x004c2055, 0x0836186c, 0x2f0007f8],
        [0, 0x008c0000, 0x0836186c, 0x1f0007f8],
        [0, 0x008c40aa, 0x0836186c, 0x1f0007f8],
        [0, 0x006c601b, 0x0436106c, 0x3f0007f8],
        [0, 0x0400001b, 0x08361300, 0x101807f8],
        [0, 0x0040001b, 0x0400286c, 0x2070e800],
        [0, 0x0020061b, 0x0836106c, 0x2070f818],
        [0, 0x0020001b, 0x0436106c, 0x20701801u32],
    ];
    m(&mut s, 0x1E94, 2);
    m(&mut s, 0x1EA0, 0);
    m(&mut s, 0x1E9C, 0);
    for (j, w) in code.iter().flatten().enumerate() {
        m(&mut s, 0xB00 + 4 * (j as u32 & 31), *w);
    }
    m(&mut s, 0x1EA4, 96);
    for (j, c) in [100.0, 0.0, 0.0, 0.0, 0.0, -60.0, 0.0, 0.0, 0.0, 0.0, 65536.0, 0.0, 100.0, 60.0, 0.0, 1.0].iter().enumerate() {
        m(&mut s, 0xB80 + 4 * j as u32, f(*c));
    }
    g.run(&s);
    let mut d = Vec::new();
    m(&mut d, 0x17FC, 5);
    let mut e = Vec::new();
    for j in 0..63 {
        for i in 0..63 {
            let a = j * 64 + i;
            e.extend([a, a + 1, a + 64, a + 64, a + 1, a + 65]);
        }
    }
    for c in e.chunks_exact(2) {
        m(&mut d, 0x1800, c[0] | c[1] << 16);
    }
    m(&mut d, 0x17FC, 0);
    let t = std::time::Instant::now();
    for _ in 0..300 {
        for s in &d {
            if let Step::M(m, v) = s {
                g.nv.kelvin(*m, *v);
            }
        }
    }
    let t = t.elapsed().as_secs_f64();
    println!("{:.3} ms par maillage ; {} triangles ; {}", t / 300.0 * 1e3, g.nv.triangles, g.nv.gpu.as_ref().unwrap().stats_line());
}
