//! Essais du dessin par le processeur graphique : les mêmes scènes passent par le dessin logiciel et par lui,
//! et les surfaces relues se comparent. Sans adaptateur utilisable, les essais passent sans rien faire.
//! WIIU_GPU_FAUTE=n : faute volontaire, et essais qui la voient :
//! 1 rouge et bleu permutés (tous sauf `reproductible`), 2 sens des faces (`profondeur_et_gabarit`,
//! `melange_des_deux_dessins` : gabarit à deux faces), 3 découpe décalée (tous sauf `reproductible`),
//! 4 référence de gabarit (`essais_de_la_chaine`, `profondeur_et_gabarit`, `melange_des_deux_dessins`),
//! 5 constantes du dessin précédent (`unies`, `degrades`, `melanges`, `formats`, `profondeur_et_gabarit`,
//! `melange_des_deux_dessins`).
//! WIIU_DIAG=famille,scène : détail d'une scène (essai `diag`).
use super::{Hw, Opts};
use crate::wiiu::gpu::Gpu;
use crate::wiiu::mem::Mem;
use crate::wiiu::tests::{self as base, code, ctx, draw, pixels, res, setup, target, verts, vx, MATERIEL, PS, RT, TX, ZB};
use crate::wiiu::{tex, tile};

fn fault() -> u32 {
    std::env::var("WIIU_GPU_FAUTE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
fn hw() -> Option<Box<Hw>> {
    match Hw::new(None, &Opts { api: 0, fault: fault() }) {
        Ok(h) => Some(h),
        Err(e) => {
            eprintln!("essai sauté : {e}");
            None
        }
    }
}

/// Diagnostic : nombre de dessins gardés.
static LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(99);

struct Rng(u32);
impl Rng {
    fn n(&mut self, k: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % k
    }
    /// Composante sur 8 bits.
    fn c(&mut self) -> f32 {
        self.n(256) as f32 / 255.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.n(1 << 16) as f32 / 65535.0
    }
}

/// Famille de scènes : ce qui varie.
#[derive(Clone, Copy, Default)]
struct Fam {
    /// Couleurs différentes par sommet.
    grad: bool,
    /// w différent par sommet.
    persp: bool,
    blend: bool,
    depth: bool,
    /// Profondeur différente par sommet (un seul dessin).
    zgrad: bool,
    stencil: bool,
    /// 1 : au plus proche, texels alignés ; 2 : bilinéaire ; 3 : au plus proche, coordonnées quelconques.
    tex: u8,
    /// Test alpha, masques, découpe, faces.
    tests: bool,
    /// Tous les types de primitives (sinon triangles et quadrilatères).
    prims: bool,
    /// Format et type de la cible.
    fmt: (u32, u32),
    /// Profondeur interpolée jusque hors de [0, 1] (bornée).
    zout: bool,
    /// Un seul dessin.
    one: bool,
    /// Dessins rendus au dessin logiciel (opération logique) mêlés aux autres.
    mix: bool,
}

const D24: u32 = 3 | 4 << 15;
const SAMPLE: [u32; 8] = [2, 1 << 23 | 0x8000_0000, 0, 0x9420_0688, 0x10, 1 << 12 | 2 << 15 | 3 << 18 | 0xF000_0000, 1 << 23 | 2 << 26 | 3 << 29, 0];

fn clear(g: &mut Gpu, m: &Mem, f: (u32, u32), c: [f32; 4]) {
    g.run(m, &[0xC009_1000, 0x5249_4F4D, 1, RT >> 8, 7 | 63 << 10, f.0 << 2 | 2 << 8 | f.1 << 12, 0, c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), c[3].to_bits()]);
}
fn texture(g: &mut Gpu, m: &Mem, r: &mut Rng, sampler: u32) {
    let n = code(m, PS, &SAMPLE);
    ctx(g, m, 0x2_8840, &[PS >> 8, n >> 3]);
    let l = tile::Layout { mode: 4, bpp: 32, pitch: 64, height: 64, depth: false, swizzle: 0 };
    let mut img: Vec<u8> = (0..64 * 64 * 4).map(|_| r.n(256) as u8).collect();
    tile::copy(m.ptr(TX, 1).unwrap(), m.room(TX), &l, 0, 64, 64, &mut img, true);
    res(g, m, 0, &[1 | 4 << 3 | 7 << 8 | 63 << 19, 63 | 26 << 26, TX >> 8, 0, 1 << 19 | 2 << 22 | 3 << 25, 0, 2 << 30]);
    g.run(m, &[0xC003_6E00, 0, sampler, 0, 0]);
}

fn scene(g: &mut Gpu, m: &Mem, seed: u32, f: &Fam) {
    let mut r = Rng(seed.wrapping_mul(2_654_435_761).wrapping_add(12345));
    let fmt = if f.fmt.0 == 0 { (26, 0) } else { f.fmt };
    target(g, m, 2, fmt.0, fmt.1);
    if r.n(4) != 0 {
        let c = [r.c(), r.c(), r.c(), r.c()];
        clear(g, m, fmt, c);
    }
    if f.depth || f.stencil {
        ctx(g, m, 0x2_8000, &[7 | 63 << 10, 0]);
        ctx(g, m, 0x2_800C, &[ZB >> 8, D24]);
        let z = [1.0, 0.5, 0.0][r.n(3) as usize];
        g.run(m, &[0xC009_1000, 0x5249_4F4D, 2, ZB >> 8, 7 | 63 << 10, D24, 0, f32::to_bits(z), r.n(4), 3]);
    }
    match f.tex {
        1 | 3 => texture(g, m, &mut r, 0),
        2 => texture(g, m, &mut r, 1 << 9 | 1 << 12),
        _ => {}
    }
    let draws = if f.zgrad || f.one { 1 } else { 1 + r.n(6) };
    let draws = draws.min(LIMIT.load(std::sync::atomic::Ordering::Relaxed));
    for _ in 0..draws {
        let mut dc = 0;
        if f.depth {
            let func = if f.zgrad { 7 } else { r.n(8) };
            dc |= 2 | r.n(2) << 2 | func << 4;
            if f.zgrad {
                dc |= 4;
            }
        }
        if f.stencil {
            dc |= 1 | r.n(8) << 8 | r.n(8) << 11 | r.n(8) << 14 | r.n(8) << 17;
            if r.n(2) == 1 {
                dc |= 1 << 7 | r.n(8) << 20 | r.n(8) << 23 | r.n(8) << 26 | r.n(8) << 29;
            }
            let mask = |r: &mut Rng| if r.n(3) == 0 { r.n(256) } else { 255 };
            let v = r.n(6) | mask(&mut r) << 8 | mask(&mut r) << 16;
            ctx(g, m, 0x2_8430, &[v, v]);
        }
        ctx(g, m, 0x2_8800, &[dc]);
        let mut cc = 0xCC_0080;
        if f.blend && r.n(5) != 0 {
            cc |= 0x100;
            // Cible à alpha sur 2 bits : pas de facteur pris à l'alpha de la cible (voir `formats`).
            let fac = |r: &mut Rng| if fmt.0 == 25 { [0, 1, 2, 3, 4, 5, 8, 9, 13, 14][r.n(10) as usize] } else { r.n(15) };
            let comb = |r: &mut Rng| if r.n(3) == 0 { r.n(5) } else { 0 };
            let v = fac(&mut r) | comb(&mut r) << 5 | fac(&mut r) << 8 | fac(&mut r) << 16 | comb(&mut r) << 21 | fac(&mut r) << 24 | r.n(2) << 29;
            ctx(g, m, 0x2_8780, &[v]);
            ctx(g, m, 0x2_8414, &[r.c().to_bits(), r.c().to_bits(), r.c().to_bits(), r.c().to_bits()]);
        }
        if f.mix && r.n(3) == 0 {
            // Opération logique : ce dessin reste logiciel.
            cc = cc & 0xFFFF | [0x66, 0x88, 0xEE][r.n(3) as usize] << 16;
        }
        ctx(g, m, 0x2_8808, &[cc]);
        if f.tests {
            ctx(g, m, 0x2_8238, &[if r.n(2) == 0 { 15 } else { r.n(16) }]);
            let (x0, y0) = (r.n(40), r.n(40));
            let sc = if r.n(2) == 0 { [0, 64 | 64 << 16] } else { [x0 | y0 << 16, (x0 + r.n(40)) | (y0 + r.n(40)) << 16] };
            ctx(g, m, 0x2_8240, &sc);
            ctx(g, m, 0x2_8814, &[r.n(8)]);
            ctx(g, m, 0x2_8410, &[if r.n(2) == 0 { 0 } else { 8 | r.n(8) }]);
            ctx(g, m, 0x2_8438, &[((r.n(256) as f32 + 0.5) / 255.0).to_bits()]);
        }
        let prim = if f.tex == 1 || f.zgrad { 19 } else if f.prims { [4, 5, 6, 19, 17, 1, 2, 3][r.n(8) as usize] } else { [4, 19][r.n(2) as usize] };
        let n = match prim {
            4 => 3 * (1 + r.n(3)),
            5 | 6 => 3 + r.n(4),
            19 => 4,
            17 => 3,
            1 => 1 + r.n(4),
            2 => 2 * (1 + r.n(2)),
            _ => 2 + r.n(3),
        } as usize;
        if prim < 4 {
            let s = 1 + r.n(12);
            ctx(g, m, 0x2_8A00, &[s | s << 16, 0, 1 + r.n(12)]);
        }
        let flat = [r.c(), r.c(), r.c(), r.c()];
        let zflat = r.n(5) as f32 / 4.0;
        // Positions : une fois sur deux sur une grille d'un demi-pixel (centres de pixels sur les arêtes).
        let grid = r.n(2) == 0;
        let mut v = Vec::new();
        if f.zgrad {
            // Rectangle d'au moins 16 pixels de côté : pentes de profondeur modérées.
            let (x0, y0) = (r.f(-1.2, 0.2), r.f(-1.2, 0.2));
            let (x1, y1) = (x0 + r.f(0.5, 1.5), y0 + r.f(0.5, 1.5));
            for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                let w = if f.persp { r.f(0.5, 3.0) } else { 1.0 };
                let z = if f.zout { r.f(-0.2, 1.2) } else { r.f(0.0, 1.0) };
                v.push(vx(x * w, y * w, (2.0 * z - 1.0) * w, w, flat));
            }
        } else if f.tex == 1 {
            // Rectangle aligné sur les pixels ; un texel couvre 1, 2 ou 4 pixels.
            let s = 1 << r.n(3);
            let (tw, th) = (1 + r.n(48 / s), 1 + r.n(48 / s));
            let (x0, y0) = (r.n(64 - tw * s + 1), r.n(64 - th * s + 1));
            let (u0, v0) = (r.n(96), r.n(96));
            for (i, j) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let (x, y) = ((x0 + i * tw * s) as f32 / 32.0 - 1.0, 1.0 - (y0 + j * th * s) as f32 / 32.0);
                v.push(vx(x, y, 0.0, 1.0, [(u0 + i * tw) as f32 / 64.0, (v0 + j * th) as f32 / 64.0, 0.0, 0.0]));
            }
        } else {
            for _ in 0..n {
                let (x, y) = if grid { ((r.n(161) as f32 - 80.0) / 64.0, (r.n(161) as f32 - 80.0) / 64.0) } else { (r.f(-1.25, 1.25), r.f(-1.25, 1.25)) };
                let w = if f.persp && prim >= 4 && prim != 17 { r.f(0.5, 3.0) } else { 1.0 };
                let z = zflat;
                let c = if f.tex != 0 { [r.f(-1.0, 2.0), r.f(-1.0, 2.0), 0.0, 0.0] } else if f.grad { [r.c(), r.c(), r.c(), r.c()] } else { flat };
                v.push(vx(x * w, y * w, (2.0 * z - 1.0) * w, w, c));
            }
        }
        if std::env::var_os("WIIU_DIAG").is_some() {
            eprintln!("dessin : primitive {prim}, couleur {flat:?}, dc {dc:08x}, cc {cc:06x}, mélange {:08x}, constante {:?}, gabarit {:06x}, faces {:x}, sommets {:?}", g.r(0x2_8780), [0x2_8414, 0x2_8418, 0x2_841C, 0x2_8420].map(|a| f32::from_bits(g.r(a))), g.r(0x2_8430), g.r(0x2_8814), v.iter().take(4).map(|v| (v[4], v[5], v[6], v[7])).collect::<Vec<_>>());
        }
        verts(m, &v);
        draw(g, m, prim, v.len() as u32);
    }
}

/// WIIU_DIAG=famille,scène : détail d'une scène (dessins, premiers écarts).
#[test]
fn diag() {
    let Ok(v) = std::env::var("WIIU_DIAG") else { return };
    let (name, seed) = v.split_once(',').unwrap();
    let seed: u32 = seed.parse().unwrap();
    let f = match name {
        "gabarit" => Fam { depth: true, stencil: true, prims: true, ..Default::default() },
        "deux" => Fam { mix: true, depth: true, stencil: true, tests: true, ..Default::default() },
        "srvb" => Fam { fmt: (26, tex::SRGB), blend: true, grad: true, ..Default::default() },
        "srvbuni" => Fam { fmt: (26, tex::SRGB), blend: true, ..Default::default() },
        "f25" => Fam { fmt: (25, 0), tests: true, ..Default::default() },
        "f25b" => Fam { fmt: (25, 0), blend: true, ..Default::default() },
        "zgrad" => Fam { depth: true, zgrad: true, persp: true, ..Default::default() },
        _ => Fam { blend: true, grad: true, ..Default::default() },
    };
    let Some(h) = hw() else { return };
    let (mut sa, mut h) = (side(None), side(Some(h)));
    let t = if f.fmt.0 == 25 { 4 } else { 2 };
    let fmt = if f.fmt.0 == 0 { 26 } else { f.fmt.0 };
    let (mut a, mut b) = (run(&mut sa, &f, &|g, m| scene(g, m, seed, &f)), run(&mut h, &f, &|g, m| scene(g, m, seed, &f)));
    std::env::remove_var("WIIU_DIAG");
    for n in 1..7 {
        LIMIT.store(n, std::sync::atomic::Ordering::Relaxed);
        a = run(&mut sa, &f, &|g, m| scene(g, m, seed, &f));
        b = run(&mut h, &f, &|g, m| scene(g, m, seed, &f));
        if a.c.iter().zip(&b.c).any(|(x, y)| x.abs_diff(*y) > t) || a.z != b.z {
            eprintln!("écart dès {n} dessins");
            LIMIT.store(n - 1, std::sync::atomic::Ordering::Relaxed);
            let c = run(&mut h, &f, &|g, m| scene(g, m, seed, &f));
            if let Some(i) = (0..4096).find(|&i| a.c[4 * i..4 * i + 4].iter().zip(&b.c[4 * i..4 * i + 4]).any(|(x, y)| x.abs_diff(*y) > t)) {
                eprintln!("avant, en ({}, {}) : {:?}", i % 64, i / 64, &c.c[4 * i..4 * i + 4]);
            }
            if let Some(i) = (0..a.z.len() / 4).find(|&i| a.z[4 * i..4 * i + 4] != b.z[4 * i..4 * i + 4]) {
                eprintln!("avant, en ({}, {}) : z {:?}", i % 64, i / 64, &c.z[4 * i..4 * i + 4]);
            }
            LIMIT.store(n, std::sync::atomic::Ordering::Relaxed);
            break;
        }
    }
    let mut n = 0;
    for i in 0..4096 {
        let (p, q) = (&a.c[4 * i..4 * i + 4], &b.c[4 * i..4 * i + 4]);
        let (zp, zq) = if a.z.is_empty() { (&a.c[..0], &a.c[..0]) } else { (&a.z[4 * i..4 * i + 4], &b.z[4 * i..4 * i + 4]) };
        let far = if fmt == 25 { (0..3).any(|j| (tex::unpack(fmt, 0, p)[j] - tex::unpack(fmt, 0, q)[j]).abs() > 0.004) } else { p.iter().zip(q).any(|(x, y)| x.abs_diff(*y) > t) };
        if (far || zp != zq) && n < 6 {
            n += 1;
            eprintln!("({}, {}) : logiciel {p:?} {:?} z {zp:?}, processeur graphique {q:?} {:?} z {zq:?}", i % 64, i / 64, tex::unpack(fmt, 0, p), tex::unpack(fmt, 0, q));
        }
    }
}

fn depth(g: &mut Gpu, m: &Mem) -> Vec<u8> {
    g.sync(m, ZB, 64 * 64 * 4);
    let l = tile::Layout { mode: 4, bpp: 32, pitch: 64, height: 64, depth: true, swizzle: 0 };
    let mut v = vec![0; 64 * 64 * 4];
    tile::copy(m.ptr(ZB, 1).unwrap(), m.room(ZB), &l, 0, 64, 64, &mut v, false);
    v
}

/// Résultat d'une scène : octets de la cible, profondeur et gabarit, dessins faits par chaque voie.
struct Shot {
    c: Vec<u8>,
    z: Vec<u8>,
    hw: u64,
    sw: u64,
    draws: u64,
    log: Vec<String>,
}
/// Un côté de la comparaison : une machine gardée d'une scène à l'autre (chaque traducteur de nuanceurs garde sa
/// mémoire exécutable jusqu'à la fin du processus : pas de machine neuve par scène).
struct Side {
    g: Gpu,
    m: Mem,
}
fn side(h: Option<Box<Hw>>) -> Side {
    let (mut g, m) = setup();
    g.hw = h;
    Side { g, m }
}
fn run(s: &mut Side, f: &Fam, go: &dyn Fn(&mut Gpu, &Mem)) -> Shot {
    let (g, m) = (&mut s.g, &s.m);
    // Remise à neuf : surfaces oubliées, mémoire et registres à zéro, réglages de départ.
    g.flush();
    for a in [RT, ZB, TX] {
        g.written(a, 0x2_0000, true);
        // SAFETY : zone de 0x2_0000 octets dans la mémoire de la machine.
        unsafe { std::ptr::write_bytes(m.ptr(a, 1).unwrap(), 0, 0x2_0000) };
    }
    g.regs.fill(0);
    if let Some(h) = g.hw.as_mut() {
        h.tidy();
    }
    base::init(g, m);
    let before = g.stats;
    go(g, m);
    let fmt = if f.fmt.0 == 0 { 26 } else { f.fmt.0 };
    let c = pixels(g, m, 2, tex::bpp(fmt).0);
    let z = if f.depth || f.stencil { depth(g, m) } else { Vec::new() };
    Shot { c, z, hw: g.stats.hw_draws - before.hw_draws, sw: g.stats.fallbacks - before.fallbacks, draws: g.stats.draws - before.draws, log: g.log.clone() }
}

/// Écarts entre deux cibles : (éléments différents, plus grand écart par composante en unités du format).
fn diff(fmt: (u32, u32), a: &[u8], b: &[u8], lin: bool) -> (usize, f32) {
    let n = (tex::bpp(fmt.0).0 / 8) as usize;
    let unit = match fmt.0 {
        25 => 1023.0,
        6 | 16 | 32 | 14 | 30 | 35 => 1.0,
        _ => 255.0,
    };
    let (mut count, mut max) = (0, 0f32);
    for (x, y) in a.chunks_exact(n).zip(b.chunks_exact(n)) {
        if x != y {
            count += 1;
            if matches!(fmt.0, 6 | 16 | 32 | 14 | 30 | 35) {
                // Flottants : écart relatif (absolu sous 1), en unités de 2^-10 (demi-précision : un cran) ou 2^-20.
                let (p, q) = (tex::unpack(fmt.0, tex::FLOAT, x), tex::unpack(fmt.0, tex::FLOAT, y));
                let step = if matches!(fmt.0, 6 | 16 | 32) { 1024.0 } else { 1_048_576.0 };
                for i in 0..4 {
                    max = max.max((p[i] - q[i]).abs() / p[i].abs().max(q[i].abs()).max(1.0) * step);
                }
            } else {
                let (p, q) = (tex::unpack(fmt.0, 0, x), tex::unpack(fmt.0, 0, y));
                // Cible sRVB mélangée : le plus petit des écarts codé et en lumière linéaire (le codage multiplie
                // par 13 près du noir et divise par 2 près du blanc).
                let (pl, ql) = if fmt.1 == tex::SRGB && lin { (tex::unpack(fmt.0, tex::SRGB, x), tex::unpack(fmt.0, tex::SRGB, y)) } else { (p, q) };
                for i in 0..4 {
                    let u = if fmt.0 == 25 && i == 3 { 3.0 } else { unit };
                    max = max.max(((p[i] - q[i]) * u).abs().min(((pl[i] - ql[i]) * u).abs()));
                }
            }
        }
    }
    (count, (max * 100.0).round() / 100.0)
}
/// Écarts de profondeur (unités de 24 bits) et de gabarit.
fn zdiff(a: &[u8], b: &[u8]) -> (u32, usize) {
    let (mut z, mut s) = (0, 0);
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let (p, q) = (u32::from_le_bytes([x[0], x[1], x[2], 0]), u32::from_le_bytes([y[0], y[1], y[2], 0]));
        z = z.max(p.abs_diff(q));
        s += (x[3] != y[3]) as usize;
    }
    (z, s)
}

/// Compare `count` scènes d'une famille ; renvoie (éléments différents au total, plus grand écart).
/// `tol` : écart admis par composante ; `ztol` : écart de profondeur admis ; `frontier` : part admise d'éléments au-delà de `tol`.
fn family(name: &str, f: Fam, count: u32, tol: f32, ztol: u32, frontier: f64) {
    let Some(h) = hw() else { return };
    let (mut sa, mut sb) = (side(None), side(Some(h)));
    let fmt = if f.fmt.0 == 0 { (26, 0) } else { f.fmt };
    let (mut total, mut worst, mut zworst, mut sbad, mut drawn, mut soft, mut over, mut first) = (0usize, 0f32, 0, 0, 0, 0, 0usize, None);
    for seed in 0..count {
        let a = run(&mut sa, &f, &|g, m| scene(g, m, seed, &f));
        let b = run(&mut sb, &f, &|g, m| scene(g, m, seed, &f));
        drawn += b.hw;
        soft += b.sw;
        // Un dessin perdu d'un côté (nuanceur de sommets non traduit faute de mémoire, par exemple) n'est pas un écart de dessin.
        assert_eq!(a.draws, b.draws, "{name}, scène {seed} : dessins perdus ({:?} ; {:?})", a.log, b.log);
        let (n, d) = diff(fmt, &a.c, &b.c, f.blend);
        total += n;
        worst = worst.max(d);
        let mut bad = d > tol;
        if frontier > 0.0 {
            let k = (tex::bpp(fmt.0).0 / 8) as usize;
            over += a.c.chunks_exact(k).zip(b.c.chunks_exact(k)).filter(|(x, y)| x.iter().zip(y.iter()).any(|(p, q)| p.abs_diff(*q) as f32 > tol)).count();
            bad = false;
        }
        if !a.z.is_empty() {
            let (z, s) = zdiff(&a.z, &b.z);
            zworst = zworst.max(z);
            sbad += s;
            bad |= z > ztol || s > 0;
        }
        if bad && first.is_none() {
            first = Some(seed);
        }
    }
    eprintln!("{name} : {count} scènes, {drawn} dessins par le processeur graphique, {soft} logiciels, {total} éléments différents sur {}, écart maximal {worst} (admis {tol}), profondeur {zworst} (admis {ztol}), gabarit {sbad}, au-delà de la tolérance {over}", count as usize * 4096);
    assert!(first.is_none(), "{name} : première scène en écart {first:?}");
    assert!(drawn > 0, "{name} : rien n'est passé par le processeur graphique");
    assert!(f.mix == (soft > 0), "{name} : {soft} dessins logiciels");
    assert!(over as f64 <= frontier * count as f64 * 4096.0, "{name} : {over} éléments au-delà de {tol}");
}

/// Couleurs unies, toutes les primitives, test alpha, masques, découpe, faces : aucun écart.
#[test]
fn unies() {
    family("unies", Fam { prims: true, tests: true, ..Default::default() }, 300, 0.0, 0, 0.0);
    family("unies en perspective", Fam { persp: true, tests: true, ..Default::default() }, 150, 0.0, 0, 0.0);
}
/// Profondeur constante par primitive et gabarit : aucun écart de couleur ni de gabarit.
#[test]
fn profondeur_et_gabarit() {
    family("profondeur", Fam { depth: true, prims: true, tests: true, ..Default::default() }, 200, 0.0, 1, 0.0);
    family("gabarit", Fam { depth: true, stencil: true, prims: true, ..Default::default() }, 300, 0.0, 1, 0.0);
}
/// Profondeur interpolée (bornée hors de l'intervalle) : valeurs rangées à une unité de 24 bits près... voir `family`.
#[test]
fn profondeur_interpolee() {
    family("profondeur interpolée", Fam { depth: true, zgrad: true, ..Default::default() }, 200, 0.0, 8, 0.0);
    family("profondeur interpolée en perspective", Fam { depth: true, zgrad: true, persp: true, ..Default::default() }, 200, 0.0, 8, 0.0);
    // Bornée : la profondeur passe par une entrée interpolée du nuanceur, moins précise (2^-19).
    family("profondeur bornée", Fam { depth: true, zgrad: true, zout: true, persp: true, ..Default::default() }, 200, 0.0, 32, 0.0);
}
/// Couleurs interpolées : une unité par composante.
#[test]
fn degrades() {
    family("dégradés", Fam { grad: true, prims: true, tests: true, ..Default::default() }, 200, 1.0, 0, 0.0);
    family("dégradés en perspective", Fam { grad: true, persp: true, ..Default::default() }, 200, 1.0, 0, 0.0);
}
/// Mélanges (tous les facteurs sauf ceux à deux sources), couleurs unies puis interpolées.
#[test]
fn melanges() {
    family("mélanges unis", Fam { blend: true, tests: true, ..Default::default() }, 300, 1.0, 0, 0.0);
    family("mélange interpolé, un dessin", Fam { blend: true, grad: true, one: true, ..Default::default() }, 300, 2.0, 0, 0.0);
    family("mélanges interpolés", Fam { blend: true, grad: true, ..Default::default() }, 200, 2.0, 0, 0.0);
}
/// Textures : au plus proche sur texels alignés (aucun écart), bilinéaire, au plus proche quelconque.
#[test]
fn textures() {
    family("texture alignée", Fam { tex: 1, ..Default::default() }, 200, 0.0, 0, 0.0);
    family("texture bilinéaire", Fam { tex: 2, persp: true, ..Default::default() }, 200, 2.0, 0, 0.0);
    family("texture au plus proche", Fam { tex: 3, persp: true, ..Default::default() }, 200, 0.0, 0, 0.002);
}
/// Formats de cible.
#[test]
fn formats() {
    // Format 25 (10, 10, 10, 2 bits) mélangé : l'alpha rangé sur 2 bits peut différer d'un cran (arrondi du mélangeur) ;
    // les facteurs pris à cet alpha sont donc exclus des scènes (l'écart ne serait plus borné), et un cran d'alpha est admis ;
    // couleurs : 4 unités de 10 bits (une unité de 8 bits) après six dessins mélangés. Flottants mélangés : 8 crans
    // (arrondi en demi-précision à chacun des six dessins, amplifié par les facteurs soustractifs ou pris à la cible).
    for fmt in [(26, tex::SRGB), (1, 0), (7, 0), (25, 0), (6, tex::FLOAT), (16, tex::FLOAT), (32, tex::FLOAT), (14, tex::FLOAT), (30, tex::FLOAT), (35, tex::FLOAT)] {
        let blend = !matches!(fmt.0, 14 | 30 | 35);
        // Cible sRVB : la conversion est faite par le processeur graphique.
        // Demi-précision : un cran (arrondi de la conversion).
        family(&format!("format {} uni", fmt.0), Fam { fmt, tests: true, ..Default::default() }, 40, if fmt.1 == tex::SRGB || matches!(fmt.0, 6 | 16 | 32) { 1.0 } else { 0.0 }, 0, 0.0);
        family(&format!("format {} mélangé uni", fmt.0), Fam { fmt, blend, ..Default::default() }, 40, if fmt.1 == tex::FLOAT { 8.0 } else { 2.0 }, 0, 0.0);
        // Cible sRVB mélangée, couleurs interpolées : le mélangeur du processeur graphique réduit la précision de la
        // source (écart mesuré 4,72 sur 6 dessins superposés) ; exclusion connue, bornée ici à 6.
        family(&format!("format {} mélangé", fmt.0), Fam { fmt, blend, grad: true, ..Default::default() }, 40, if fmt.1 == tex::FLOAT { 8.0 } else if fmt.1 == tex::SRGB { 6.0 } else if fmt.0 == 25 { 4.0 } else { 2.0 }, 0, 0.0);
    }
}
/// Dessins logiciels mêlés aux autres : les surfaces passent d'un côté à l'autre (couleur, profondeur, gabarit).
#[test]
fn melange_des_deux_dessins() {
    family("deux dessins", Fam { mix: true, depth: true, stencil: true, tests: true, ..Default::default() }, 200, 0.0, 1, 0.0);
}

/// Les essais de la chaîne graphique (valeurs attendues calculées à la main) par le processeur graphique.
#[test]
fn essais_de_la_chaine() {
    if hw().is_none() {
        return;
    }
    MATERIEL.set(Some(fault()));
    base::triangle_et_rangements();
    base::perspective_et_decoupe();
    base::etats();
    base::primitives();
    base::formats_de_cible();
    base::textures();
    base::geometrie();
    MATERIEL.set(None);
}

/// Dessin dans une surface, puis cette surface prise comme texture, sans relecture ; puis écriture du programme
/// dans la surface (elle repart de la mémoire) et dessin mélangé par-dessus.
#[test]
fn surfaces() {
    let Some(h) = hw() else { return };
    let mut h = Some(h);
    let mut sa = side(None);
    let go = |g: &mut Gpu, m: &Mem| {
        // Dégradé dans la surface TX.
        ctx(g, m, 0x2_8040, &[TX >> 8]);
        ctx(g, m, 0x2_80A0, &[26 << 2 | 4 << 8]);
        let q = |x: f32, y: f32, c: [f32; 4]| vx(x, y, 0.0, 1.0, c);
        verts(m, &[q(-1.0, 1.0, [1.0, 0.0, 0.0, 1.0]), q(1.0, 1.0, [0.0, 1.0, 0.0, 1.0]), q(1.0, -1.0, [0.0, 0.0, 1.0, 0.5]), q(-1.0, -1.0, [1.0, 1.0, 1.0, 0.0])]);
        draw(g, m, 19, 4);
        // Puis la surface en texture, texels alignés, dans RT.
        target(g, m, 2, 26, 0);
        let n = code(m, PS, &SAMPLE);
        ctx(g, m, 0x2_8840, &[PS >> 8, n >> 3]);
        res(g, m, 0, &[1 | 4 << 3 | 7 << 8 | 63 << 19, 63 | 26 << 26, TX >> 8, 0, 1 << 19 | 2 << 22 | 3 << 25, 0, 2 << 30]);
        g.run(m, &[0xC003_6E00, 0, 0, 0, 0]);
        verts(m, &[q(-1.0, 1.0, [0.0; 4]), q(1.0, 1.0, [1.0, 0.0, 0.0, 0.0]), q(1.0, -1.0, [1.0, 1.0, 0.0, 0.0]), q(-1.0, -1.0, [0.0, 1.0, 0.0, 0.0])]);
        draw(g, m, 19, 4);
    };
    let f = Fam::default();
    let a = run(&mut sa, &f, &go);
    let (mut g, m) = setup();
    g.hw = h.take();
    go(&mut g, &m);
    g.flush();
    let before = g.hw.as_ref().unwrap().stats.downloads;
    assert_eq!(before, 0, "relecture pour une texture prise à une surface");
    let b = pixels(&mut g, &m, 2, 32);
    let (n, d) = diff((26, 0), &a.c, &b, false);
    eprintln!("surface en texture : {n} éléments différents, écart {d}");
    assert!(d <= 1.0 && b.iter().any(|&x| x != 0));
    // Le programme écrit dans RT : la surface repart de la mémoire, un dessin mélangé vient par-dessus.
    let over = |g: &mut Gpu, m: &Mem| {
        for i in 0..64 * 64 {
            m.w32(RT + 4 * i, 0x4080_C0FF ^ i.wrapping_mul(0x0101_0300));
        }
        g.written(RT, 64 * 64 * 4, true);
        let n = code(m, PS, &[0, 0x9420_0688]);
        ctx(g, m, 0x2_8840, &[PS >> 8, n >> 3]);
        ctx(g, m, 0x2_8808, &[0xCC_0180]);
        ctx(g, m, 0x2_8780, &[4 | 5 << 8]);
        let q = |x: f32, y: f32| vx(x, y, 0.0, 1.0, [1.0, 0.0, 0.0, 128.0 / 255.0]);
        verts(m, &[q(-1.0, 1.0), q(0.5, 1.0), q(0.5, -0.5), q(-1.0, -0.5)]);
        draw(g, m, 19, 4);
    };
    over(&mut g, &m);
    let b = pixels(&mut g, &m, 2, 32);
    assert!(g.stats.fallbacks == 0 && g.hw.as_ref().unwrap().stats.uploads > 0);
    let (mut g2, m2) = setup();
    go(&mut g2, &m2);
    pixels(&mut g2, &m2, 2, 32);
    over(&mut g2, &m2);
    let a = pixels(&mut g2, &m2, 2, 32);
    let (n, d) = diff((26, 0), &a, &b, false);
    eprintln!("surface écrite par le programme : {n} éléments différents, écart {d}");
    assert!(d <= 1.0);
}

/// Résolution interne : mêmes pixels relus pour des rectangles alignés, à toutes les échelles.
#[test]
fn echelles() {
    let f = Fam { tex: 1, ..Default::default() };
    for k in 2..=4 {
        let Some(mut h) = hw() else { return };
        if h.max_k < k {
            eprintln!("échelle {k} hors des limites de l'adaptateur");
            continue;
        }
        h.k = k;
        let (mut sa, mut h) = (side(None), side(Some(h)));
        for seed in 0..40 {
            let a = run(&mut sa, &f, &|g, m| scene(g, m, seed, &f));
            let b = run(&mut h, &f, &|g, m| scene(g, m, seed, &f));
            let (n, d) = diff((26, 0), &a.c, &b.c, false);
            assert!(n == 0 && b.hw > 0, "échelle {k}, scène {seed} : {n} éléments différents, écart {d}");
        }
    }
}

/// Changement d'échelle en cours de route : les surfaces repassent par l'hôte et le dessin continue par-dessus.
#[test]
fn changement_d_echelle() {
    let Some(h) = hw() else { return };
    if h.max_k < 2 {
        return;
    }
    let f = Fam { tex: 1, ..Default::default() };
    let (mut sa, mut sb) = (side(None), side(Some(h)));
    for seed in 0..40 {
        let go = |g: &mut Gpu, m: &Mem| {
            g.set_scale(1);
            scene(g, m, seed, &f);
            g.set_scale(2);
            scene(g, m, seed + 1000, &f);
            g.set_scale(1);
            scene(g, m, seed + 2000, &f);
        };
        let a = run(&mut sa, &f, &go);
        let b = run(&mut sb, &f, &go);
        let (n, d) = diff((26, 0), &a.c, &b.c, false);
        assert!(n == 0 && b.hw > 0, "scène {seed} : {n} éléments différents, écart {d}");
    }
}

/// Deux passes du même dessin par le processeur graphique : mêmes octets.
#[test]
fn reproductible() {
    let Some(h) = hw() else { return };
    let mut h = side(Some(h));
    let f = Fam { grad: true, blend: true, depth: true, stencil: true, persp: true, prims: true, tests: true, ..Default::default() };
    for seed in 0..60 {
        let a = run(&mut h, &f, &|g, m| scene(g, m, seed, &f));
        let b = run(&mut h, &f, &|g, m| scene(g, m, seed, &f));
        assert!(a.c == b.c && a.z == b.z, "scène {seed}");
    }
}

/// Maillage indexé de 4096 sommets et 7938 triangles : coût du processeur par dessin.
#[test]
#[ignore]
fn banc_sommets() {
    const IB: u32 = base::VB + 0x4_0000;
    let Some(h) = hw() else { return };
    let mut s = side(Some(h));
    let (g, m) = (&mut s.g, &s.m);
    target(g, m, 2, 26, 0);
    // Mailles de 2 pixels : presque tous les triangles couvrent des pixels.
    let at = |i: u32| (i as f32 * 2.0 + 0.3) / 32.0 - 2.0;
    let v: Vec<_> = (0..4096).map(|k| vx(at(k % 64), at(k / 64), 0.0, 1.0, [k as f32 / 4096.0, 0.5, 0.25, 1.0])).collect();
    verts(m, &v);
    res(g, m, 0x140, &[base::VB, 32 * 4096 - 1, 32 << 8, 0, 0, 0, 3 << 30]);
    let mut n = 0;
    for j in 0..63 {
        for i in 0..63u32 {
            let a = j * 64 + i;
            for x in [a, a + 1, a + 64, a + 64, a + 1, a + 65] {
                m.w16(IB + 2 * n, x as u16);
                n += 1;
            }
        }
    }
    let go = |g: &mut Gpu| g.run(m, &[0xC001_6800, (0x8958 - 0x8000) / 4, 4, 0xC000_2F00, 1, 0xC000_2A00, 4, 0xC003_2700, n, IB, 0, n, 0]);
    go(g);
    pixels(g, m, 2, 32);
    let t = std::time::Instant::now();
    let k: u32 = std::env::var("TOURS").ok().and_then(|x| x.parse().ok()).unwrap_or(1000);
    for _ in 0..k {
        go(g);
    }
    println!("{:.3} ms par maillage ; {} sommets, {} triangles, {} dessins matériels", t.elapsed().as_secs_f64() * 1e3 / k as f64, g.stats.verts, g.stats.tris, g.stats.hw_draws);
}

/// Maillages à sommets partagés : entrées plates ou interpolées, faces cachées, décalages de profondeur (uniformes
/// ou propres à chaque triangle), dessins réunis en un seul. Même image et même profondeur que le dessin logiciel.
#[test]
fn maillages() {
    const IB: u32 = base::VB + 0x1_0000;
    let Some(h) = hw() else { return };
    let (mut sa, mut sb) = (side(None), side(Some(h)));
    let f = Fam { depth: true, ..Default::default() };
    for seed in 0..60 {
        let go = |g: &mut Gpu, m: &Mem| {
            let mut r = Rng(seed * 7919 + 5);
            target(g, m, 2, 26, 0);
            ctx(g, m, 0x2_8000, &[7 | 63 << 10, 0]);
            ctx(g, m, 0x2_800C, &[ZB >> 8, D24]);
            g.run(m, &[0xC009_1000, 0x5249_4F4D, 2, ZB >> 8, 7 | 63 << 10, D24, 0, 1f32.to_bits(), 0, 3]);
            // Toujours accepté : l'ordre des triangles compte.
            ctx(g, m, 0x2_8800, &[2 | 4 | 7 << 4]);
            ctx(g, m, 0x2_8644, &[0x100 | (seed & 1) << 10]);
            let (cull, offs) = ([0, 0, 1, 2, 5][r.n(5) as usize], r.n(4) << 11);
            ctx(g, m, 0x2_8814, &[cull | offs]);
            let slope = if seed & 2 != 0 { r.f(0.0, 40.0) } else { 0.0 };
            ctx(g, m, 0x2_8E00, &[slope.to_bits(), 1000f32.to_bits(), slope.to_bits(), (-3000f32).to_bits()]);
            res(g, m, 0x140, &[base::VB, 0xFFFF, 32 << 8, 0, 0, 0, 3 << 30]);
            let v: Vec<_> = (0..100)
                .map(|k| {
                    let w = r.f(0.6, 2.0);
                    let (x, y) = ((k % 10) as f32 * 0.2 - 0.9 + r.f(-0.12, 0.12), (k / 10) as f32 * 0.2 - 0.9 + r.f(-0.12, 0.12));
                    vx(x * w, y * w, r.f(-0.8, 0.8) * w, w, [r.c(), r.c(), r.c(), r.c()])
                })
                .collect();
            verts(m, &v);
            let mut n = 0;
            for k in (0..90).filter(|k| k % 10 != 9) {
                let q = [k, k + 1, k + 10, k + 10, k + 1, k + 11];
                let t = r.n(3) as usize;
                for j in 0..6 {
                    m.w16(IB + 2 * n, q[j / 3 * 3 + (j + t) % 3] as u16);
                    n += 1;
                }
            }
            // En deux moitiés, réunies par la file de dessins.
            for (a, n) in [(IB, n / 2), (IB + n, n / 2)] {
                g.run(m, &[0xC001_6800, (0x8958 - 0x8000) / 4, 4, 0xC000_2F00, 1, 0xC000_2A00, 4, 0xC003_2700, n, a, 0, n, 0]);
            }
        };
        let (a, b) = (run(&mut sa, &f, &go), run(&mut sb, &f, &go));
        assert!(a.c.iter().any(|x| *x != 0) && b.hw == 2 && b.sw == 0, "scène {seed} : {} dessins matériels, {} logiciels", b.hw, b.sw);
        let dc = a.c.iter().zip(&b.c).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        let z = |v: &[u8]| -> Vec<u32> { v.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xFF_FFFF).collect() };
        // Pentes fortes : 2 millions d'unités par pixel, soit un dix-millième de pixel d'écart.
        let dz = z(&a.z).iter().zip(z(&b.z)).map(|(x, y)| x.abs_diff(y)).max().unwrap();
        if std::env::var("WIIU_DIAG").is_ok() {
            eprintln!("scène {seed} : écart de couleur {dc}, de profondeur {dz}");
        } else {
            assert!(dc <= 1 && dz <= 300, "scène {seed} : écart de couleur {dc}, de profondeur {dz}");
        }
    }
}
