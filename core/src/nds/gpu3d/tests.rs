//! Scènes tirées au hasard, dessinées par le logiciel et par le processeur graphique : à l'échelle 1, image,
//! profondeur et attributs doivent être identiques au bit près (aucune tolérance). Sans processeur graphique
//! utilisable, les essais passent sans rien comparer (ligne « ignoré »).
//! NDS_GPU_FAULT=n : faute volontaire n dans le chemin du processeur graphique (les essais doivent échouer).
use std::sync::Mutex;

use super::super::geom::{Geometry, Point, Poly, RenderRegs};
use super::super::gpu2d::{H, W};
use super::super::raster::{Raster, PAL, TEX};
use super::{Core, Opts};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n.max(1)
    }
    fn range(&mut self, a: i32, b: i32) -> i32 {
        a + self.below((b - a) as u32) as i32
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u32) as usize]
    }
    fn bytes(&mut self, out: &mut [u8]) {
        for c in out.chunks_mut(8) {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let b = self.0.to_le_bytes();
            c.copy_from_slice(&b[..c.len()]);
        }
    }
}

/// NDS_GPU_SOAK=n : n fois plus de scènes, d'autres graines (essai long, à la demande).
fn soak(seed: u64, count: usize) -> (u64, usize) {
    match std::env::var("NDS_GPU_SOAK").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(n) if n > 1 => (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ n) | 1, count * n as usize),
        _ => (seed, count),
    }
}

fn opts() -> Opts {
    let mut o = Opts::from_env();
    o.fault = std::env::var("NDS_GPU_FAULT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    o
}

/// Un seul appareil pour tous les essais (None : aucun utilisable).
fn with_core<R>(f: impl FnOnce(&mut Core, &mut Raster) -> R) -> Option<R> {
    static CORE: Mutex<Option<Option<(Core, Raster)>>> = Mutex::new(None);
    let mut g = CORE.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        *g = Some(match Core::new(None, &opts()) {
            Ok(c) => {
                eprintln!("essais DS : {}", c.name);
                Some((c, Raster::new()))
            }
            // Seule l'absence d'appareil fait passer les essais sans comparer.
            Err(e) if e.contains("programmes") => panic!("{e}"),
            Err(e) => {
                eprintln!("essais DS : ignoré ({e})");
                None
            }
        });
    }
    let (c, r) = g.as_mut().unwrap().as_mut()?;
    Some(f(c, r))
}

fn regs(r: &mut Rng) -> RenderRegs {
    let mut d = r.next() as u16 & 0x4FEF;
    // Image de fond : une scène sur quatre.
    if r.below(4) != 0 {
        d &= !0x4000;
    }
    RenderRegs {
        disp3dcnt: d,
        clear_color: r.next() & 0x3F1F_FFFF,
        clear_depth: if r.below(3) == 0 { r.next() as u16 & 0x7FFF } else { 0x7FFF },
        clear_offset: r.next() as u16,
        alpha_ref: r.below(32) as u8,
        fog_color: r.next() & 0x1F_7FFF,
        fog_offset: r.next() as u16 & 0x7FFF,
        fog_table: std::array::from_fn(|_| r.below(128) as u8),
        edge: std::array::from_fn(|_| r.next() as u16 & 0x7FFF),
        toon: std::array::from_fn(|_| r.next() as u16 & 0x7FFF),
    }
}

fn finish(p: &mut Poly) {
    p.top = p.pts[..p.n].iter().map(|q| q.y).min().unwrap();
    p.bottom = p.pts[..p.n].iter().map(|q| q.y).max().unwrap();
    let (alpha, fmt, mode) = (p.attr >> 16 & 31, p.tex >> 26 & 7, p.attr >> 4 & 3);
    p.translucent = (alpha > 0 && alpha < 31) || (matches!(fmt, 1 | 6) && mode != 1) || mode == 3;
}

fn attrs(r: &mut Rng, p: &mut Poly) {
    let alpha = match r.below(8) {
        0 => 0,
        1..=4 => 31,
        _ => 1 + r.below(30),
    };
    let mode = if r.below(4) == 0 { 3 } else { r.below(3) };
    let id = if mode == 3 && r.below(2) == 0 { 0 } else { r.pick(&[0, 1, 2, 3, 8, 17, 63]) };
    p.attr = 0xC0 | mode << 4 | alpha << 16 | id << 24 | (r.next() & 0xC800);
    // Profondeur égale : plus rare.
    if r.below(3) != 0 {
        p.attr &= !0x4000;
    }
    let fmt = if r.below(5) == 0 { 0 } else { r.below(8) };
    p.tex = r.next() & 0x200F_FFFF | r.below(8) << 20 | r.below(8) << 23 | fmt << 26;
    p.pal = r.next() & 0x1FFF;
}

/// Polygone au hasard, donné directement au dessin (au-delà de ce que le moteur géométrique produit).
fn poly(r: &mut Rng, wbuffer: bool) -> Poly {
    let mut p = Poly { wbuffer, ..Default::default() };
    let style = r.below(8);
    p.n = match style {
        2 => 4,
        _ => 3 + r.below(8) as usize,
    };
    let (cx, cy, rad) = (r.range(-20, 280), r.range(-10, 200), r.range(2, 120));
    let zs = [r.below(0x100_0000) as i32, r.below(0x100_0000) as i32, 0x7FFE00, 0x7FFF00];
    let wsame = r.below(3) == 0;
    let w0 = r.range(1, 0x10000);
    let csame = r.below(3) == 0;
    let c0: [i32; 3] = std::array::from_fn(|_| r.below(32) as i32);
    let (x0, y0, x1, y1) = (r.range(0, 256), r.range(0, 192), r.range(0, 257), r.range(0, 193));
    let flat_y = r.range(0, 192);
    for i in 0..p.n {
        let (x, y) = match style {
            // Autour d'un centre : polygone ordinaire.
            0 | 1 | 5 | 6 => {
                let a = (i as f32 + r.below(100) as f32 / 150.0) / p.n as f32 * std::f32::consts::TAU;
                (cx + (a.cos() * rad as f32) as i32, cy + (a.sin() * rad as f32) as i32)
            }
            // Rectangle droit.
            2 => ([x0, x1, x1, x0][i], [y0, y0, y1, y1][i]),
            // Ligne horizontale.
            3 => (r.range(0, 256), flat_y),
            _ => (r.range(0, 300), r.range(0, 200)),
        };
        let c: [i32; 3] = if csame { c0 } else { std::array::from_fn(|_| r.below(32) as i32) };
        p.pts[i] = Point {
            x: x & 0x1FF,
            y: y & 0xFF,
            z: match r.below(4) {
                0 => r.pick(&zs),
                1 => (r.pick(&zs) + r.range(-0x300, 0x300)).clamp(0, 0xFF_FFFF),
                _ => r.below(0x100_0000) as i32,
            },
            w: if wsame { w0 } else { r.range(1, 0x10000) },
            c: c.map(|c| if c != 0 { (c << 4) + 15 } else { 0 }),
            t: if style == 2 { [[0, 16 * (x1 - x0), 16 * (x1 - x0), 0][i] + 8 * (i as i32 & 1), [0, 0, 16 * (y1 - y0), 16 * (y1 - y0)][i]] } else { [r.range(-4096, 16384), r.range(-4096, 16384)] },
        };
    }
    attrs(r, &mut p);
    finish(&mut p);
    p
}

/// Compare les deux dessins d'une scène ; rend le nombre de pixels dessinés (hors fond).
fn compare(c: &mut Core, sw: &mut Raster, polys: &[Poly], regs: &RenderRegs, vram: &[u8], what: &str) -> usize {
    let (frame, depth, attr) = sw.render_scene(polys, regs, vram);
    c.upload_vram(vram, !0);
    let out = c.render(polys, regs, 1, true).expect("scène refusée").unwrap();
    let planes = [(&frame, out, "image"), (&depth, c.plane(1, 1), "profondeur"), (&attr, c.plane(1, 2), "attributs")];
    for (a, b, name) in &planes {
        let bad: Vec<usize> = (0..W * H).filter(|&i| a[i] != b[i]).collect();
        if let Some(&i) = bad.first() {
            panic!("{what} : {name}, {} pixels différents ; premier en ({}, {}) : logiciel {:08X}, processeur graphique {:08X}", bad.len(), i % W, i / W, a[i], b[i]);
        }
    }
    attr.iter().filter(|&&a| a & 0x140 != 0).count()
}

fn random_scenes(seed: u64, count: usize, max_polys: u32) {
    let (seed, count) = soak(seed, count);
    let mut r = Rng(seed);
    let mut vram = vec![0u8; TEX + PAL];
    let mut drawn = 0;
    let done = with_core(|c, sw| {
        for n in 0..count {
            r.bytes(&mut vram);
            let regs = regs(&mut r);
            let wbuffer = r.below(2) == 0;
            let polys: Vec<Poly> = (0..1 + r.below(max_polys)).map(|_| poly(&mut r, wbuffer)).collect();
            drawn += compare(c, sw, &polys, &regs, &vram, &format!("graine {seed:X}, scène {n}"));
        }
    });
    if done.is_some() {
        assert!(drawn > count * 2000, "scènes presque vides : {drawn} pixels");
    }
}

#[test]
fn hasard_peu_de_polygones() {
    random_scenes(0x1234_5678_9ABC, 150, 6);
}

#[test]
fn hasard_beaucoup_de_polygones() {
    random_scenes(0xBEEF_0001_F00D, 60, 80);
    random_scenes(0x0DD5_EED5_1111, 4, 1500);
}

// --- Scènes passées par le moteur géométrique ---

fn cmd(g: &mut Geometry, c: u32, params: &[u32]) {
    if params.is_empty() {
        g.write(0x400 + c * 4, 0);
    }
    for &p in params {
        g.write(0x400 + c * 4, p);
    }
}

fn v16(x: i32, y: i32, z: i32) -> [u32; 2] {
    [x as u16 as u32 | (y as u16 as u32) << 16, z as u16 as u32]
}

/// Projection en perspective, vue vers -z (z entre -1 et -8).
fn setup(g: &mut Geometry) {
    cmd(g, 0x60, &[0 | 0 << 8 | 255 << 16 | 191 << 24]);
    cmd(g, 0x10, &[0]);
    let (near, far) = (1.0f64, 8.0f64);
    let f = |v: f64| (v * 4096.0) as i32 as u32;
    let (a, b) = (-(far + near) / (far - near), -2.0 * far * near / (far - near));
    cmd(g, 0x16, &[f(1.5), 0, 0, 0, 0, f(2.0), 0, 0, 0, 0, f(a), f(-1.0), 0, 0, f(b), 0]);
    cmd(g, 0x10, &[2]);
    cmd(g, 0x15, &[]);
}

fn attr_word(r: &mut Rng, mode: u32, alpha: u32, id: u32) -> u32 {
    0xC0 | mode << 4 | alpha << 16 | id << 24 | (r.next() & 0x9800)
}

fn geometry_scene(r: &mut Rng, wbuffer: bool, kind: u32) -> (Vec<Poly>, RenderRegs) {
    let mut g = Geometry::new();
    setup(&mut g);
    let n = 4 + r.below(40);
    for i in 0..n {
        // Ombres (kind 1) : des surfaces d'abord, puis masques et ombres.
        let shadow = kind == 1 && i >= n / 2;
        let alpha = match r.below(6) {
            _ if shadow => 1 + r.below(30),
            0 => 0,
            1..=3 => 31,
            _ => 1 + r.below(30),
        };
        let mode = if shadow { 3 } else { r.below(3) };
        let id = if kind == 1 { r.below(3) } else { r.below(64) };
        let a = attr_word(r, mode, alpha, id) | if kind == 2 && r.below(2) == 0 { 0x4000 } else { 0 };
        cmd(&mut g, 0x29, &[a]);
        let fmt = if r.below(4) == 0 { 0 } else { 1 + r.below(7) };
        cmd(&mut g, 0x2A, &[r.next() & 0x200F_FFFF | r.below(6) << 20 | r.below(6) << 23 | fmt << 26]);
        cmd(&mut g, 0x2B, &[r.next() & 0x1FFF]);
        let prim = r.below(4);
        cmd(&mut g, 0x40, &[prim]);
        let count = match prim {
            0 => 3 * (1 + r.below(3)),
            1 => 4 * (1 + r.below(2)),
            2 => 3 + r.below(6),
            _ => 4 + 2 * r.below(4),
        };
        // Sommets autour d'un centre ; certains sortent de la vue (découpe), profondeurs répétées (kind 2).
        let (cx, cy, cz) = (r.range(-12000, 12000), r.range(-9000, 9000), if kind == 2 { -0x1000 * r.range(2, 5) } else { r.range(-0x7800, -0x800) });
        let size = r.range(0x200, 0x3000);
        for _ in 0..count {
            cmd(&mut g, 0x20, &[r.next() & 0x7FFF]);
            cmd(&mut g, 0x22, &[r.next() & if r.below(2) == 0 { 0x0FFF_0FFF } else { 0xFFFF_FFFF }]);
            let z = if kind == 2 { cz } else { cz + r.range(-size, size) };
            cmd(&mut g, 0x23, &v16(cx + r.range(-size, size), cy + r.range(-size, size), z));
        }
        cmd(&mut g, 0x41, &[]);
    }
    cmd(&mut g, 0x50, &[r.below(2) | (wbuffer as u32) << 1]);
    assert!(g.vblank());
    let mut regs = regs(r);
    // Contours, brouillard et ombres plus souvent utiles : fond opaque, plan lointain.
    regs.clear_depth = 0x7FFF;
    (g.ready.clone(), regs)
}

fn geometry_scenes(seed: u64, count: usize, kind: u32) {
    let (seed, count) = soak(seed, count);
    let mut r = Rng(seed);
    let mut vram = vec![0u8; TEX + PAL];
    let mut drawn = 0;
    let mut polys_total = 0;
    let done = with_core(|c, sw| {
        for n in 0..count {
            r.bytes(&mut vram);
            let (polys, regs) = geometry_scene(&mut r, n % 2 == 0, kind);
            polys_total += polys.len();
            drawn += compare(c, sw, &polys, &regs, &vram, &format!("moteur géométrique, graine {seed:X}, scène {n}"));
        }
    });
    if done.is_some() {
        assert!(polys_total > count * 4 && drawn > count * 1500, "scènes presque vides : {polys_total} polygones, {drawn} pixels");
    }
}

#[test]
fn geometrie_modes() {
    geometry_scenes(0x6E0_0001, 120, 0);
}

#[test]
fn geometrie_ombres() {
    geometry_scenes(0x6E0_0002, 80, 1);
}

#[test]
fn geometrie_profondeur_egale() {
    geometry_scenes(0x6E0_0003, 80, 2);
}

/// Chaque format de texture, en répétition, miroir et bord tenu, sur un rectangle vu de face et un vu en biais.
#[test]
fn textures() {
    let mut r = Rng(0x7E87);
    let mut vram = vec![0u8; TEX + PAL];
    with_core(|c, sw| {
        for fmt in 1..8u32 {
            for flags in 0..16u32 {
                r.bytes(&mut vram);
                let mut regs = regs(&mut r);
                regs.disp3dcnt = regs.disp3dcnt & !0x4000 | 1;
                let mut polys = Vec::new();
                for (i, w) in [[0x1000; 4], [0x800, 0x2000, 0x3000, 0x1800]].iter().enumerate() {
                    let mut p = Poly { n: 4, wbuffer: flags & 1 != 0, ..Default::default() };
                    let (x0, x1, y0, y1) = (8 + i as i32 * 120, 120 + i as i32 * 120, 10, 180);
                    for k in 0..4 {
                        p.pts[k] = Point { x: [x0, x1, x1, x0][k], y: [y0, y0, y1, y1][k], z: 0x10000 + 0x4000 * k as i32, w: w[k], c: [0x1FF; 3], t: [[-900, 2700, 2700, -900][k], [-700, -700, 3100, 3100][k]] };
                    }
                    p.attr = 0xC0 | r.below(3) << 4 | r.pick(&[31, 31, 12]) << 16 | (i as u32 + 1) << 24;
                    p.tex = r.next() & 0x2000_FFFF | flags << 16 | (2 + r.below(3)) << 20 | (2 + r.below(3)) << 23 | fmt << 26;
                    p.pal = r.next() & 0x1FFF;
                    finish(&mut p);
                    polys.push(p);
                }
                compare(c, sw, &polys, &regs, &vram, &format!("texture format {fmt}, réglages {flags:X}"));
            }
        }
    });
}

/// Volume d'ombre : masque (identifiant 0) puis ombre sur un sol ; l'ombre ne tombe que là où le masque a
/// échoué au test de profondeur, et pas sur le polygone du même identifiant.
#[test]
fn ombre_sur_un_sol() {
    let quad = |x0: i32, y0: i32, x1: i32, y1: i32, z: i32, attr: u32, c: i32| {
        let mut p = Poly { n: 4, attr, ..Default::default() };
        for k in 0..4 {
            p.pts[k] = Point { x: [x0, x1, x1, x0][k], y: [y0, y0, y1, y1][k], z, w: 0x1000, c: [c; 3], t: [0; 2] };
        }
        finish(&mut p);
        p
    };
    let regs = RenderRegs { disp3dcnt: 0x08, clear_color: 0x1F_0000, clear_depth: 0x7FFF, clear_offset: 0, alpha_ref: 0, fog_color: 0, fog_offset: 0, fog_table: [0; 32], edge: [0; 8], toon: [0; 32] };
    let polys = vec![
        // Sol (identifiant 1), objet (identifiant 2) plus près.
        quad(20, 20, 230, 170, 0x400000, 0xC0 | 31 << 16 | 1 << 24, 0x1FF),
        quad(150, 30, 220, 90, 0x200000, 0xC0 | 31 << 16 | 2 << 24, 0x10F),
        // Masque derrière le sol sur sa moitié gauche, puis ombre (identifiant 2) devant tout.
        quad(40, 40, 200, 150, 0x500000, 0xC0 | 3 << 4 | 16 << 16, 0),
        quad(0, 0, 256, 192, 0x100000, 0xC0 | 3 << 4 | 16 << 16 | 2 << 24, 0),
    ];
    let vram = vec![0u8; TEX + PAL];
    with_core(|c, sw| {
        compare(c, sw, &polys, &regs, &vram, "ombre");
        let (frame, ..) = sw.render_scene(&polys, &regs, &vram);
        // Sol ombré au milieu, clair hors du masque, objet du même identifiant non ombré.
        let px = |x: usize, y: usize| frame[y * W + x] & 0x3F3F3F;
        assert_eq!(px(30, 30), 0x3F3F3F);
        assert!(px(100, 100) < 0x3F3F3F && px(100, 100) != 0);
        assert_eq!(px(180, 60), px(215, 35));
    });
}

/// Échelles 2 et 4 : même scène, k fois plus fine. Pas d'égalité possible avec le logiciel ; l'image réduite
/// (un pixel fin par pixel d'origine) doit rester proche : mêmes surfaces, bords déplacés d'un pixel au plus.
#[test]
fn echelles() {
    let mut r = Rng(0x5CA1E);
    let mut vram = vec![0u8; TEX + PAL];
    with_core(|c, _| {
        for n in 0..12 {
            r.bytes(&mut vram);
            let (polys, mut regs) = geometry_scene(&mut r, n % 2 == 0, 0);
            // Sans textures (les texels changent d'un pixel fin à l'autre) ni contours.
            regs.disp3dcnt &= !0x4021;
            let polys: Vec<Poly> = polys.into_iter().filter(|p| p.attr >> 16 & 31 == 31).collect();
            c.upload_vram(&vram, !0);
            let base = c.render(&polys, &regs, 1, true).unwrap().unwrap();
            let ids = c.plane(1, 2);
            for k in [2usize, 4] {
                c.render(&polys, &regs, k as u32, false).unwrap();
                let hi = c.plane(k as u32, 2);
                assert_eq!(hi.len(), W * H * k * k);
                // Identifiant du polygone au centre de chaque pixel d'origine : égal, sauf près d'un bord.
                let mut bad = 0;
                for y in 1..H - 1 {
                    for x in 1..W - 1 {
                        let a = ids[y * W + x] >> 24;
                        let inside = [ids[y * W + x - 1], ids[y * W + x + 1], ids[(y - 1) * W + x], ids[(y + 1) * W + x]].iter().all(|&b| b >> 24 == a);
                        if inside && hi[(y * k + k / 2) * W * k + x * k + k / 2] >> 24 != a {
                            bad += 1;
                        }
                    }
                }
                assert!(bad < W * H / 100, "échelle {k}, scène {n} : {bad} pixels intérieurs d'un autre polygone");
            }
            let _ = base;
        }
    });
}

/// Banc, à la demande : empreinte des trois plans et temps de dessin aux échelles 1 à 4, pour comparer deux
/// versions du programme. `cargo test --release --lib nds::gpu3d::tests::banc -- --ignored --nocapture`
#[test]
#[ignore]
fn banc() {
    let mut r = Rng(0xBA2C_5EED);
    let mut vram = vec![0u8; TEX + PAL];
    r.bytes(&mut vram);
    let scenes: Vec<_> = (0..40).map(|n| geometry_scene(&mut r, n % 2 == 0, n % 3)).collect();
    with_core(|c, _| {
        c.upload_vram(&vram, !0);
        for k in 1..=4u32 {
            let mut hash = 0xCBF2_9CE4_8422_2325u64;
            for (polys, regs) in &scenes {
                c.render(polys, regs, k, false).unwrap();
                for i in 1..4 {
                    for v in c.plane(k, i) {
                        hash = (hash ^ v as u64).wrapping_mul(0x0100_0000_01B3);
                    }
                }
            }
            let t = std::time::Instant::now();
            for _ in 0..5 {
                for (polys, regs) in &scenes {
                    c.render(polys, regs, k, false).unwrap();
                }
                c.plane(k, 3);
            }
            eprintln!("échelle {k} : empreinte {hash:016X}, {:.3} ms par scène", t.elapsed().as_secs_f64() * 5.0);
        }
    });
}

// --- Composition ---

/// État au hasard des deux moteurs 2D (fonds, objets, fenêtres, mélanges, luminosité) avec la 3D en BG0 du
/// moteur A : la composition refaite par le processeur graphique doit rendre l'image du moteur 2D au bit
/// près, à l'échelle 1 comme aux échelles 2 et 4 quand la couche 3D fine est l'agrandissement de l'originale.
#[test]
fn composition() {
    use super::super::gpu2d::Gpu;
    use super::super::mem::{Mem, ZERO};
    let mut r = Rng(0xC0_3905E);
    let mut roles = [0usize; 7];
    with_core(|c, _| {
        let view = c.view();
        for n in 0..60 {
            let mut m = Mem::new();
            r.bytes(m.bytes_mut());
            m.bytes_mut()[ZERO as usize..ZERO as usize + 0x4000].fill(0);
            // Banques A-D : fonds et objets du moteur A, fonds et objets du moteur B.
            for (bank, v) in [(0, 0x81), (1, 0x82), (2, 0x84), (3, 0x84)] {
                m.set_vramcnt(bank, v);
            }
            let mut g = Gpu::new();
            g.layers = Some(vec![0; W * H * 4 + H * 2]);
            for e in 0..2 {
                for reg in (0..0x58).step_by(2) {
                    g.write_reg(e, reg, r.next() as u16, 0xFFFF);
                }
                // Mélanges et fenêtres : souvent utiles plutôt que quelconques.
                if r.below(3) != 0 {
                    g.write_reg(e, 0x50, r.next() as u16 | 1 << (8 + r.below(6)), 0xFFFF);
                    g.write_reg(e, 0x52, (r.below(17) | r.below(17) << 8) as u16, 0xFFFF);
                    g.write_reg(e, 0x54, r.below(17) as u16, 0xFFFF);
                }
                let wins = if r.below(2) == 0 { 0 } else { r.next() & 0xE000 };
                g.write_reg(e, 0, (r.next() & 0x1F00 | r.below(6) | wins) as u16 | if e == 0 { 8 } else { 0 }, 0xFFFF);
                g.write_reg(e, 2, 1 | (r.next() & 0x4000) as u16, 0xFFFF);
                g.write_reg(e, 0x6C, if r.below(3) == 0 { r.next() as u16 } else { 0 }, 0xFFFF);
            }
            // Décalage de la 3D : nul, petit ou quelconque.
            g.write_reg(0, 0x10, [0, r.below(40) as u16, r.next() as u16][r.below(3) as usize], 0xFFFF);
            if r.below(3) == 0 {
                g.powcnt ^= 0x8000;
            }
            let mut pal = vec![0u8; 0x800];
            let mut oam = vec![0u8; 0x800];
            r.bytes(&mut pal);
            r.bytes(&mut oam);
            // Couche 3D : pavés transparents, opaques ou translucides.
            let mut gx = vec![0u32; W * H];
            let mut blocks = [0u32; 32 * 24];
            blocks.iter_mut().for_each(|b| *b = r.below(4));
            for (i, p) in gx.iter_mut().enumerate() {
                let alpha = match blocks[i / W / 8 * 32 + i % W / 8] {
                    0 => 0,
                    1 | 2 => 31,
                    _ => r.below(32),
                };
                *p = r.next() & 0x3F3F3F | alpha << 24;
            }
            g.frame_start();
            for y in 0..H {
                g.line(y, &mut m, &pal, y == 0, &oam, &gx[y * W..(y + 1) * W]);
            }
            let layers = g.layers.take().unwrap();
            for w in layers[..W * H * 4].chunks_exact(2) {
                roles[(w[1] >> 28) as usize] += 1;
            }
            for k in [1usize, 2, 4] {
                let fine: Vec<u32> = (0..W * H * k * k).map(|i| gx[i / (W * k) / k * W + i % (W * k) / k]).collect();
                c.put_at(k as u32, &fine);
                c.compose(&layers);
                view.capture(0);
                let (out, w, h) = view.read(0).unwrap();
                assert_eq!((w as usize, h as usize), (W * k, H * 2 * k));
                let bad: Vec<usize> = (0..out.len()).filter(|&i| out[i] != g.frame[i / (W * k) / k * W + i % (W * k) / k]).collect();
                if let Some(&i) = bad.first() {
                    let (x, y) = (i % (W * k) / k, i / (W * k) / k);
                    panic!("composition {n}, échelle {k} : {} pixels différents ; premier en ({x}, {y}) : moteur 2D {:08X}, processeur graphique {:08X}, rôle {:08X}", bad.len(), g.frame[y * W + x], out[i], layers[(y * W + x) * 2 + 1]);
                }
            }
        }
        // Chaque rôle de la 3D doit avoir été rencontré.
        assert!(roles[1..].iter().all(|&n| n > 500), "rôles trop rares : {roles:?}");
    });
}
