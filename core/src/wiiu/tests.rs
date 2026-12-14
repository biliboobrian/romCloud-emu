//! Essais de la chaîne graphique complète : microcode (celui de wiiu-examples ou écrit à la main d'après le manuel),
//! paquets PM4 et pixels attendus.
use super::gpu::Gpu;
use super::mem::{Mem, MEM2};
use super::{tex, tile};

pub(crate) const VS: u32 = MEM2;
pub(crate) const PS: u32 = MEM2 + 0x1000;
pub(crate) const FS: u32 = MEM2 + 0x2000;
pub(crate) const VB: u32 = MEM2 + 0x3000;
pub(crate) const RT: u32 = MEM2 + 0x10_0000;
pub(crate) const ZB: u32 = MEM2 + 0x20_0000;
pub(crate) const TX: u32 = MEM2 + 0x30_0000;

thread_local! {
    /// Essais du dessin par le processeur graphique : `setup` l'active (valeur : faute volontaire).
    pub(crate) static MATERIEL: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn code(m: &Mem, a: u32, w: &[u32]) -> u32 {
    for (i, v) in w.iter().enumerate() {
        m.w32(a + 4 * i as u32, v.swap_bytes());
    }
    4 * w.len() as u32
}
pub(crate) fn ctx(g: &mut Gpu, m: &Mem, a: u32, v: &[u32]) {
    let mut w = vec![0xC000_0000 | (v.len() as u32) << 16 | 0x69 << 8, (a - 0x2_8000) / 4];
    w.extend_from_slice(v);
    g.run(m, &w);
}
pub(crate) fn res(g: &mut Gpu, m: &Mem, i: u32, v: &[u32]) {
    let mut w = vec![0xC000_0000 | (v.len() as u32) << 16 | 0x6D << 8, i * 7];
    w.extend_from_slice(v);
    g.run(m, &w);
}
/// Nuanceurs « position et couleur » de wiiu-examples, cible de 64 × 64, deux attributs de quatre flottants.
pub(crate) fn setup() -> (Gpu, Mem) {
    let m = Mem::new();
    let mut g = Gpu::new(None);
    if let Some(fault) = MATERIEL.get() {
        g.enable_hw(None, &super::gfx::Opts { api: 0, fault }).expect("processeur graphique");
    }
    init(&mut g, &m);
    (g, m)
}
/// Réglages de départ (registres à zéro avant).
pub(crate) fn init(g: &mut Gpu, m: &Mem) {
    let (mut g, m) = (g, m);
    let n = code(&m, VS, &[0, 0x0980_0000, 0x0001_203C, 0x9400_0688, 0x0000_C000, 0x1420_0688]);
    ctx(&mut g, &m, 0x2_8858, &[VS >> 8, n >> 3]);
    let n = code(&m, PS, &[0, 0x9420_0688]);
    ctx(&mut g, &m, 0x2_8840, &[PS >> 8, n >> 3]);
    // Lecture : VTX (deux lectures sémantiques), RETURN.
    let f = |loc: u32| [1 | 0xA0 << 8 | 31 << 26, loc | 1 << 12 | 2 << 15 | 3 << 18 | 35 << 22 | 2 << 28, (16 * loc) | 2 << 16, 0];
    let mut w = vec![2, 0x8000_0000 | 2 << 23 | 1 << 10, 0, 0x8000_0000 | 0x14 << 23 | 1 << 21];
    w.extend(f(0));
    w.extend(f(1));
    let n = code(&m, FS, &w);
    ctx(&mut g, &m, 0x2_8894, &[FS >> 8, n >> 3]);
    ctx(&mut g, &m, 0x2_8380, &[0, 1, 0xFF, 0xFF]);
    ctx(&mut g, &m, 0x2_8614, &[0xFFFF_FF00]);
    ctx(&mut g, &m, 0x2_86CC, &[1, 0]);
    ctx(&mut g, &m, 0x2_8644, &[0x100]);
    target(&mut g, &m, 4, 26, 0);
    ctx(&mut g, &m, 0x2_8238, &[15, 15]);
    ctx(&mut g, &m, 0x2_8240, &[0, 64 | 64 << 16]);
    ctx(&mut g, &m, 0x2_8808, &[0xCC_0080]);
    let h = 32f32.to_bits();
    ctx(&mut g, &m, 0x2_843C, &[h, h, (-32f32).to_bits(), h, 0.5f32.to_bits(), 0.5f32.to_bits()]);
    ctx(&mut g, &m, 0x2_82D0, &[0, 1f32.to_bits()]);
    ctx(&mut g, &m, 0x2_8854, &[2]);
    res(&mut g, &m, 0x140, &[VB, 0xFFF, 32 << 8, 0, 0, 0, 3 << 30]);
}
pub(crate) fn target(g: &mut Gpu, m: &Mem, mode: u32, fmt: u32, num: u32) {
    ctx(g, m, 0x2_8040, &[RT >> 8]);
    ctx(g, m, 0x2_8060, &[7 | 63 << 10]);
    ctx(g, m, 0x2_80A0, &[fmt << 2 | mode << 8 | num << 12]);
    ctx(g, m, 0x2_8080, &[0]);
}
pub(crate) fn verts(m: &Mem, v: &[[f32; 8]]) {
    for (i, v) in v.iter().enumerate() {
        for (k, x) in v.iter().enumerate() {
            m.wf(VB + 32 * i as u32 + 4 * k as u32, *x);
        }
    }
}
pub(crate) fn draw(g: &mut Gpu, m: &Mem, prim: u32, n: u32) {
    g.run(m, &[0xC001_6800, (0x8958 - 0x8000) / 4, prim, 0xC000_2F00, 1, 0xC000_2D00, n]);
}
pub(crate) fn pixels(g: &mut Gpu, m: &Mem, mode: u32, bpp: u32) -> Vec<u8> {
    g.flush();
    g.sync(m, RT, 64 * 64 * bpp / 8);
    let l = tile::Layout { mode, bpp, pitch: 64, height: 64, depth: false, swizzle: 0 };
    let mut v = vec![0; (64 * 64 * bpp / 8) as usize];
    tile::copy(m.ptr(RT, 1).unwrap(), m.room(RT), &l, 0, 64, 64, &mut v, false);
    v
}
pub(crate) fn at(v: &[u8], x: usize, y: usize) -> [u8; 4] {
    let i = 4 * (y * 64 + x);
    [v[i], v[i + 1], v[i + 2], v[i + 3]]
}
/// Attribut 0 : couleur ; attribut 1 : position.
pub(crate) fn vx(x: f32, y: f32, z: f32, w: f32, c: [f32; 4]) -> [f32; 8] {
    [c[0], c[1], c[2], c[3], x, y, z, w]
}
pub(crate) const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// Triangle dont les couleurs interpolées se calculent à la main ; chaque mode de rangement donne la même image.
#[test]
pub(crate) fn triangle_et_rangements() {
    let mut first = Vec::new();
    for mode in [1, 2, 4, 5, 6, 8, 12] {
        let (mut g, m) = setup();
        target(&mut g, &m, mode, 26, 0);
        verts(&m, &[vx(-1.0, 1.0, 0.0, 1.0, [1.0, 0.0, 0.0, 1.0]), vx(1.0, 1.0, 0.0, 1.0, [0.0, 1.0, 0.0, 1.0]), vx(-1.0, -1.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0])]);
        draw(&mut g, &m, 4, 3);
        let p = pixels(&mut g, &m, mode, 32);
        // Pixel (16, 8) : b1 = 16,5/64, b2 = 8,5/64.
        let want = [1.0 - 16.5 / 64.0 - 8.5 / 64.0, 16.5 / 64.0, 8.5 / 64.0].map(|v: f64| (v * 255.0 + 0.5) as u8);
        assert_eq!(at(&p, 16, 8), [want[0], want[1], want[2], 255], "mode {mode}");
        assert_eq!((at(&p, 63, 63), at(&p, 40, 40)), ([0; 4], [0; 4]));
        if first.is_empty() {
            first = p;
        } else {
            assert!(first == p, "mode {mode}");
        }
    }
}

/// Interpolation en perspective : couleur au milieu d'une arête entre w = 1 et w = 3, et découpe au plan proche.
#[test]
pub(crate) fn perspective_et_decoupe() {
    let (mut g, m) = setup();
    verts(&m, &[vx(-1.0, 1.0, 0.0, 1.0, [1.0, 0.0, 0.0, 1.0]), vx(3.0, 3.0, 0.0, 3.0, [0.0, 1.0, 0.0, 1.0]), vx(-1.0, -1.0, 0.0, 1.0, [1.0, 0.0, 0.0, 1.0])]);
    draw(&mut g, &m, 4, 3);
    let p = pixels(&mut g, &m, 4, 32);
    // En x = 32,5/64 : 1/w interpolé, vert = (t/3) / ((1 - t) + t/3).
    let t = 32.5 / 64.0;
    let want = t / 3.0 / ((1.0 - t) + t / 3.0);
    assert_eq!(at(&p, 32, 8)[1], (want * 255.0f64 + 0.5) as u8);
    // Un sommet derrière l'œil : la partie visible est dessinée, sans débordement.
    let (mut g, m) = setup();
    verts(&m, &[vx(-1.0, 1.0, 0.0, 1.0, RED), vx(1.0, 1.0, 0.0, 1.0, RED), vx(0.0, -3.0, -2.0, -1.0, RED)]);
    draw(&mut g, &m, 4, 3);
    let p = pixels(&mut g, &m, 4, 32);
    assert!(p.chunks_exact(4).all(|c| c == [0; 4] || c == [255, 0, 0, 255]));
    let n = p.chunks_exact(4).filter(|c| c[0] != 0).count();
    // Coupé au plan proche : jusqu’au milieu de l’image.
    assert!(n > 100 && p[64 * 4 * 33..].iter().all(|&x| x == 0), "{n}");
}

/// Profondeur, gabarit, découpe, faces, mélange, masques : effet sur des rectangles.
#[test]
pub(crate) fn etats() {
    let quad = |z: f32, c: [f32; 4]| [vx(-1.0, 1.0, z, 1.0, c), vx(1.0, 1.0, z, 1.0, c), vx(1.0, -1.0, z, 1.0, c), vx(-1.0, -1.0, z, 1.0, c)];
    let half = |z: f32, c: [f32; 4]| [vx(-1.0, 1.0, z, 1.0, c), vx(0.0, 1.0, z, 1.0, c), vx(0.0, -1.0, z, 1.0, c), vx(-1.0, -1.0, z, 1.0, c)];
    for (info, name) in [(3, "D24S8"), (6, "D32F"), (1, "D16")] {
        let (mut g, m) = setup();
        ctx(&mut g, &m, 0x2_8000, &[7 | 63 << 10, 0]);
        ctx(&mut g, &m, 0x2_800C, &[ZB >> 8, info | 4 << 15]);
        g.run(&m, &[0xC009_1000, 0x5249_4F4D, 2, ZB >> 8, 7 | 63 << 10, info | 4 << 15, 0, 1f32.to_bits(), 0, 3]);
        ctx(&mut g, &m, 0x2_8800, &[2 | 4 | 1 << 4]);
        verts(&m, &half(0.0, RED));
        draw(&mut g, &m, 19, 4);
        verts(&m, &quad(0.5, [0.0, 1.0, 0.0, 1.0]));
        draw(&mut g, &m, 19, 4);
        let p = pixels(&mut g, &m, 4, 32);
        assert_eq!((at(&p, 10, 30), at(&p, 50, 30)), ([255, 0, 0, 255], [0, 255, 0, 255]), "{name}");
        // Valeurs rangées : (z + 1) / 2 sur toute la surface.
        g.sync(&m, ZB, 64 * 64 * 4);
        if info == 3 {
            let l = tile::Layout { mode: 4, bpp: 32, pitch: 64, height: 64, depth: true, swizzle: 0 };
            let mut v = vec![0; 64 * 64 * 4];
            tile::copy(m.ptr(ZB, 1).unwrap(), m.room(ZB), &l, 0, 64, 64, &mut v, false);
            assert_eq!(u32::from_le_bytes(at(&v, 10, 30)), 8_388_608);
            assert_eq!(u32::from_le_bytes(at(&v, 50, 30)), 12_582_911);
        }
    }
    // Gabarit : moitié marquée, puis dessin là où il vaut 1 ; incrémentation ailleurs.
    let (mut g, m) = setup();
    ctx(&mut g, &m, 0x2_8000, &[7 | 63 << 10, 0]);
    ctx(&mut g, &m, 0x2_800C, &[ZB >> 8, 3 | 4 << 15]);
    g.run(&m, &[0xC009_1000, 0x5249_4F4D, 2, ZB >> 8, 7 | 63 << 10, 3 | 4 << 15, 0, 1f32.to_bits(), 0, 3]);
    ctx(&mut g, &m, 0x2_8430, &[0xFF_FF01]);
    ctx(&mut g, &m, 0x2_8800, &[1 | 7 << 8 | 2 << 14]);
    verts(&m, &half(0.0, RED));
    draw(&mut g, &m, 19, 4);
    ctx(&mut g, &m, 0x2_8800, &[1 | 2 << 8 | 3 << 14]);
    verts(&m, &quad(0.0, [0.0, 0.0, 1.0, 1.0]));
    draw(&mut g, &m, 19, 4);
    let p = pixels(&mut g, &m, 4, 32);
    assert_eq!((at(&p, 10, 30), at(&p, 50, 30)), ([0, 0, 255, 255], [0; 4]));
    g.sync(&m, ZB, 64 * 64 * 4);
    assert_eq!(m.r8(ZB + 3), 2);
    // Découpe, masque de composantes, faces.
    let (mut g, m) = setup();
    ctx(&mut g, &m, 0x2_8240, &[8 | 4 << 16, 20 | 40 << 16]);
    ctx(&mut g, &m, 0x2_8238, &[0b1001]);
    verts(&m, &quad(0.0, [1.0, 1.0, 1.0, 1.0]));
    draw(&mut g, &m, 19, 4);
    let p = pixels(&mut g, &m, 4, 32);
    assert_eq!((at(&p, 8, 4), at(&p, 19, 39), at(&p, 7, 4), at(&p, 20, 39), at(&p, 8, 40)), ([255, 0, 0, 255], [255, 0, 0, 255], [0; 4], [0; 4], [0; 4]));
    // Sens horaire à l'écran : face arrière si l'avant est antihoraire.
    for (mode, drawn) in [(0, true), (1, true), (2, false), (2 | 4, true), (1 | 4, false)] {
        let (mut g, m) = setup();
        ctx(&mut g, &m, 0x2_8814, &[mode]);
        verts(&m, &quad(0.0, RED));
        draw(&mut g, &m, 19, 4);
        assert_eq!(at(&pixels(&mut g, &m, 4, 32), 30, 30)[0] == 255, drawn, "faces {mode}");
    }
    // Mélange alpha : 0,25 × source + 0,75 × destination.
    let (mut g, m) = setup();
    verts(&m, &quad(0.0, [0.0, 0.0, 1.0, 1.0]));
    draw(&mut g, &m, 19, 4);
    ctx(&mut g, &m, 0x2_8808, &[0xCC_0180]);
    ctx(&mut g, &m, 0x2_8780, &[4 | 5 << 8]);
    verts(&m, &half(0.0, [1.0, 0.0, 0.0, 0.25]));
    draw(&mut g, &m, 19, 4);
    let p = pixels(&mut g, &m, 4, 32);
    assert_eq!(at(&p, 10, 10)[..3], [64, 0, 191]);
    assert_eq!(at(&p, 50, 10), [0, 0, 255, 255]);
    // Test alpha : plus grand que 0,5.
    let (mut g, m) = setup();
    ctx(&mut g, &m, 0x2_8410, &[4 | 8]);
    ctx(&mut g, &m, 0x2_8438, &[0.5f32.to_bits()]);
    verts(&m, &quad(0.0, [1.0, 0.0, 0.0, 0.4]));
    draw(&mut g, &m, 19, 4);
    verts(&m, &half(0.0, [1.0, 0.0, 0.0, 0.6]));
    draw(&mut g, &m, 19, 4);
    let p = pixels(&mut g, &m, 4, 32);
    assert_eq!((at(&p, 10, 10)[0], at(&p, 50, 10)[0]), (255, 0));
}

/// Bandes, éventails, quadrilatères, rectangles, points et lignes : surfaces couvertes.
#[test]
pub(crate) fn primitives() {
    let c = [1.0; 4];
    let p = [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)].map(|(x, y)| vx(x, y, 0.0, 1.0, c));
    let full = 32 * 32;
    let cases: Vec<(u32, Vec<[f32; 8]>, usize)> = vec![(6, p.to_vec(), full), (5, vec![p[0], p[1], p[3], p[2]], full), (19, vec![p[0], p[1], p[3], p[2]], full), (20, p.to_vec(), full), (17, vec![p[0], p[1], p[2]], full), (4, vec![p[0], p[1], p[2]], 496 + 32), (2, vec![p[0], p[1]], 32), (3, vec![p[0], p[1]], 32), (1, vec![p[0], p[3]], 2)];
    for (prim, v, want) in cases {
        let (mut g, m) = setup();
        ctx(&mut g, &m, 0x2_8A00, &[8 | 8 << 16, 0, 8]);
        verts(&m, &v);
        draw(&mut g, &m, prim, v.len() as u32);
        let n = pixels(&mut g, &m, 4, 32).chunks_exact(4).filter(|c| c[0] != 0).count();
        // La diagonale d'un triangle appartient à l'un des deux côtés.
        let ok = if prim == 4 { n == 496 || n == 528 } else { n == want };
        assert!(ok, "primitive {prim} : {n} pixels au lieu de {want}");
    }
}

/// Formats de cible : valeur écrite puis relue.
#[test]
pub(crate) fn formats_de_cible() {
    for (fmt, num, want) in [(26, tex::UNORM, 0xBF40_80FFu32 as u64), (8, tex::UNORM, 0x3C1F | 0), (32, tex::FLOAT, 0), (25, tex::UNORM, 0), (14, tex::FLOAT, 1f32.to_bits() as u64)] {
        let (mut g, m) = setup();
        target(&mut g, &m, 2, fmt, num);
        let q = |x: f32, y: f32| vx(x, y, 0.0, 1.0, [1.0, 0.5, 0.25, 0.75]);
        verts(&m, &[q(-1.0, 1.0), q(1.0, 1.0), q(1.0, -1.0), q(-1.0, -1.0)]);
        draw(&mut g, &m, 19, 4);
        let (bpp, _) = tex::bpp(fmt);
        let v = pixels(&mut g, &m, 2, bpp);
        let n = (bpp / 8) as usize;
        let e = &v[..n];
        let c = tex::unpack(fmt, num, e);
        for (i, w) in [1.0, 0.5, 0.25, 0.75].into_iter().enumerate().take(tex::comps(fmt).0.len()) {
            let tol = if fmt == 8 || fmt == 25 && i == 3 { 0.2 } else { 0.003 };
            assert!((c[i] - w).abs() < tol, "format {fmt} : {c:?}");
        }
        if fmt == 26 || fmt == 14 {
            assert_eq!(e.iter().rev().fold(0u64, |a, b| a << 8 | *b as u64), want, "format {fmt}");
        }
    }
}

/// Texture (linéaire, tuiles, BC1, mipmaps) par un nuanceur écrit à la main : SAMPLE R0, R0.xy puis export.
#[test]
pub(crate) fn textures() {
    let sample = |op: u32| vec![2u32, 1 << 23 | 0x8000_0000, 0, 0x9420_0688, op, 1 << 12 | 2 << 15 | 3 << 18 | 0xF000_0000, 1 << 23 | 2 << 26 | 3 << 29, 0];
    let tri = |u: f32, v: f32| [vx(-1.0, 1.0, 0.0, 1.0, [0.0, 0.0, 0.0, 0.0]), vx(1.0, 1.0, 0.0, 1.0, [u, 0.0, 0.0, 0.0]), vx(1.0, -1.0, 0.0, 1.0, [u, v, 0.0, 0.0]), vx(-1.0, -1.0, 0.0, 1.0, [0.0, v, 0.0, 0.0])];
    for mode in [1, 2, 4] {
        let (mut g, m) = setup();
        let n = code(&m, PS, &sample(0x10));
        ctx(&mut g, &m, 0x2_8840, &[PS >> 8, n >> 3]);
        let l = tile::Layout { mode, bpp: 32, pitch: 64, height: 64, depth: false, swizzle: 0 };
        let mut img: Vec<u8> = (0..64 * 64u32).flat_map(|i| [i as u8, (i >> 6) as u8, (i * 7) as u8, 255]).collect();
        tile::copy(m.ptr(TX, 1).unwrap(), m.room(TX), &l, 0, 64, 64, &mut img, true);
        res(&mut g, &m, 0, &[1 | mode << 3 | 7 << 8 | 63 << 19, 63 | 26 << 26, TX >> 8, 0, 1 << 19 | 2 << 22 | 3 << 25, 0, 2 << 30]);
        g.run(&m, &[0xC003_6E00, 0, 2 | 2 << 3, 0, 0]);
        verts(&m, &tri(1.0, 1.0));
        draw(&mut g, &m, 19, 4);
        assert!(pixels(&mut g, &m, 4, 32) == img, "mode {mode}");
        // Sélection B, G, R, 1.
        res(&mut g, &m, 0, &[1 | mode << 3 | 7 << 8 | 63 << 19, 63 | 26 << 26, TX >> 8, 0, 2 << 16 | 1 << 19 | 5 << 25, 0, 2 << 30]);
        draw(&mut g, &m, 19, 4);
        let p = pixels(&mut g, &m, 4, 32);
        assert_eq!(at(&p, 5, 9), [img[4 * (9 * 64 + 5) + 2], img[4 * (9 * 64 + 5) + 1], img[4 * (9 * 64 + 5)], 255]);
    }
    // BC1 en macrotuiles, 64 × 64 : un bloc de couleur par bloc.
    let (mut g, m) = setup();
    let n = code(&m, PS, &sample(0x10));
    ctx(&mut g, &m, 0x2_8840, &[PS >> 8, n >> 3]);
    let lv = tile::level(4, 64, 4, 128, 128, 1, false, 0, false);
    let mut blocks: Vec<u8> = (0..32 * 32u32).flat_map(|i| [(i & 31) as u8, ((i >> 5) << 3) as u8, 0, 0, 0, 0, 0, 0]).collect();
    tile::copy(m.ptr(TX, 1).unwrap(), m.room(TX), &lv.l, 0, 32, 32, &mut blocks, true);
    res(&mut g, &m, 0, &[1 | 4 << 3 | (lv.l.pitch * 4 / 8 - 1) << 8 | 127 << 19, 127 | 49 << 26, TX >> 8, 0, 1 << 19 | 2 << 22 | 3 << 25, 0, 2 << 30]);
    g.run(&m, &[0xC003_6E00, 0, 2 | 2 << 3, 0, 0]);
    verts(&m, &tri(0.5, 0.5));
    draw(&mut g, &m, 19, 4);
    let p = pixels(&mut g, &m, 4, 32);
    for (x, y) in [(0, 0), (5, 9), (63, 63), (30, 17)] {
        let (bx, by) = (x as u32 / 4, y as u32 / 4);
        let (r, b) = (by, bx);
        assert_eq!(at(&p, x, y), [(r << 3 | r >> 2) as u8, 0, (b << 3 | b >> 2) as u8, 255], "{x},{y}");
    }
    // Mipmaps : niveau choisi d'après la réduction (2 : niveau 1 ; 8 : niveau 3), niveau 2 par LZ impossible.
    let (mut g, m) = setup();
    let n = code(&m, PS, &sample(0x10));
    ctx(&mut g, &m, 0x2_8840, &[PS >> 8, n >> 3]);
    let d = tex::Desc { dim: 1, mode: 4, depth_tile: false, pitch: 64, w: 64, h: 64, d: 1, format: 26, num: tex::UNORM, base: TX, mips: TX + 0x1_0000, level: (0, 6), slice: (0, 0) };
    for k in 0..7 {
        let (lv, a) = d.level_at(k);
        let mut img: Vec<u8> = (0..lv.w * lv.h).flat_map(|_| [k as u8 * 30 + 10, 0, 0, 255]).collect();
        tile::copy(m.ptr(a, 1).unwrap(), m.room(a), &lv.l, 0, lv.w, lv.h, &mut img, true);
    }
    res(&mut g, &m, 0, &[1 | 4 << 3 | 7 << 8 | 63 << 19, 63 | 26 << 26, TX >> 8, (TX + 0x1_0000) >> 8, 1 << 19 | 2 << 22 | 3 << 25, 6, 2 << 30]);
    for (mip, scale, want) in [(1, 1.0, 10), (1, 2.0, 40), (1, 8.0, 100), (1, 2.378, 40), (1, 3.0, 70), (2, 2.828_427, 55), (0, 8.0, 10)] {
        g.run(&m, &[0xC003_6E00, 0, mip << 17, (14 * 64) << 10, 0]);
        verts(&m, &tri(scale, scale));
        draw(&mut g, &m, 19, 4);
        let c = at(&pixels(&mut g, &m, 4, 32), 20, 20)[0];
        assert!(c.abs_diff(want) <= 1, "mipmap {mip} × {scale} : {c} au lieu de {want}");
    }
}

/// Nuanceur de géométrie recopieur (écrit à la main : lecture de l'anneau, écritures, EMIT) : même image que sans lui.
#[test]
pub(crate) fn geometrie() {
    let v = [vx(-1.0, 1.0, 0.0, 1.0, [1.0, 0.0, 0.0, 1.0]), vx(1.0, 1.0, 0.0, 1.0, [0.0, 1.0, 0.0, 1.0]), vx(-1.0, -1.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0])];
    let (mut g, m) = setup();
    verts(&m, &v);
    draw(&mut g, &m, 4, 3);
    let want = pixels(&mut g, &m, 4, 32);
    let (mut g, m) = setup();
    verts(&m, &v);
    let ring = |base: u32, gpr: u32| [base | gpr << 15 | 3 << 30, 0x8000_0000 | 0x26 << 23 | 15 << 12];
    let es = [vec![0, 0x0980_0000], ring(0, 2).to_vec(), vec![ring(4, 1)[0], ring(4, 1)[1] | 1 << 21]].concat();
    let gs_at = MEM2 + 0x5000;
    let es_at = MEM2 + 0x6000;
    let n = code(&m, es_at, &es);
    ctx(&mut g, &m, 0x2_8880, &[es_at >> 8, n >> 3]);
    // Trois sommets : décalages dans R0.x, R0.y, R0.w ; position puis couleur.
    let fetch = |chan: u32, off: u32, dst: u32| [2 << 5 | chan << 24, dst | 1 << 12 | 2 << 15 | 3 << 18 | 35 << 22 | 2 << 28, off, 0];
    let mut w = Vec::new();
    let mut tail = Vec::new();
    // Trois fois (VTX, MEM_RING, MEM_RING, EMIT), puis COUPE et fin ; lectures à partir du mot double 16.
    for (k, chan) in [0, 1, 3].into_iter().enumerate() {
        w.extend([16 + 4 * k as u32, 0x8000_0000 | 2 << 23 | 1 << 10]);
        w.extend(ring(0, 1));
        w.extend(ring(4, 2));
        w.extend([0, 0x8000_0000 | 0x15 << 23]);
        tail.extend(fetch(chan, 0, 1));
        tail.extend(fetch(chan, 16, 2));
    }
    w.extend([0, 0x8000_0000 | 0x17 << 23 | 1 << 21]);
    w.resize(32, 0);
    w.extend(tail);
    let n = code(&m, gs_at, &w);
    ctx(&mut g, &m, 0x2_886C, &[gs_at >> 8, n >> 3]);
    ctx(&mut g, &m, 0x2_8A40, &[2]);
    ctx(&mut g, &m, 0x2_8A6C, &[2]);
    // Recopie : lit l'anneau de sortie, exporte position et paramètre.
    let mut c = vec![4u32, 0x8000_0000 | 2 << 23 | 1 << 10, 0x3C | 1 << 13 | 1 << 15, 0x9400_0688, 2 << 13 | 2 << 15, 0x1420_0688, 0, 0];
    c.extend(fetch(0, 0, 1));
    c.extend(fetch(0, 16, 2));
    let n = code(&m, VS, &c);
    ctx(&mut g, &m, 0x2_8858, &[VS >> 8, n >> 3]);
    draw(&mut g, &m, 4, 3);
    let p = pixels(&mut g, &m, 4, 32);
    assert!(p.iter().any(|&x| x != 0), "rien de dessiné");
    assert!(p == want);
}

/// Les fichiers abîmés sont refusés sans plantage.
#[test]
fn modules_abimes() {
    let mut d = vec![0u8; 0x200];
    d[..9].copy_from_slice(&[0x7F, b'E', b'L', b'F', 1, 2, 1, 0xCA, 0xFE]);
    d[0x12] = 0;
    d[0x13] = 20;
    let mut seed = 7u32;
    for _ in 0..2000 {
        let mut x = d.clone();
        for _ in 0..40 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let i = (seed >> 8) as usize % x.len();
            if i > 0x13 {
                x[i] = (seed >> 24) as u8;
            }
        }
        x[0x20..0x24].copy_from_slice(&0x40u32.to_be_bytes());
        x[0x30] = 0;
        x[0x31] &= 7;
        let _ = super::loader::sections(&x);
    }
}
