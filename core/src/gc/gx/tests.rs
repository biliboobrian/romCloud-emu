//! Essais du GX : combineurs traduits contre référence, lecteurs de sommets, textures, dessin.
use super::raster::{Batch, DrawState, Soft};
use super::tev::{reference, Ctx, Key, Programs, Stage};
use super::vertex::{random_cp, InVertex, LoaderCache, OutVertex, Xf};
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

#[test]
fn combineurs_traduits() {
    let mut r = Rng(0xABCD_1234_5678);
    let p = Programs::default();
    let mut total = 0;
    for _ in 0..1500 {
        let n = (r.next() % 16 + 1) as u8;
        let mut k = Key { n, ..Default::default() };
        for s in k.s.iter_mut().take(n as usize) {
            *s = Stage { color: r.next() & 0xFF_FFFF, alpha: r.next() & 0xFF_FFF0, chan: [0, 1, 5, 6, 7][(r.next() % 5) as usize], kc: (r.next() & 31) as u8, ka: (r.next() & 31) as u8, rs: r.next() as u8, ts: r.next() as u8 };
        }
        k.alpha = ((r.next() & 7) as u8, (r.next() & 7) as u8, (r.next() & 3) as u8);
        let f = p.get(&k);
        for _ in 0..8 {
            let mut c = Ctx::new();
            let mut b = || (if r.next() & 7 == 0 { [0, 255, 128, 127][(r.next() & 3) as usize] } else { r.next() & 255 }) as i16;
            c.ras.iter_mut().flatten().flatten().for_each(|v| *v = b());
            c.tex.iter_mut().flatten().flatten().for_each(|v| *v = b());
            c.bump.iter_mut().flatten().for_each(|v| *v = b() & 0xF8);
            c.konst.iter_mut().flatten().for_each(|v| *v = b());
            c.refs.iter_mut().for_each(|v| *v = b());
            c.regs.iter_mut().flatten().for_each(|v| *v = (r.next() % 2048) as i16 - 1024);
            let want: Vec<_> = (0..8).map(|l| reference(&k, &c, l)).collect();
            f.run(&mut c);
            for (l, w) in want.iter().enumerate() {
                let got: [i16; 4] = std::array::from_fn(|j| c.out[j][l]);
                assert_eq!((got, c.pass[l] != 0), *w, "voie {l} {k:x?}");
                total += 1;
            }
        }
    }
    eprintln!("{total} pixels comparés");
}

/// Valeurs calculées à la main d'après la documentation des combineurs (indépendantes de la référence).
#[test]
fn combineurs_valeurs_connues() {
    let p = Programs::default();
    // (réglage couleur, tex, ras, attendu) : MODULATE, REPLACE, DECAL sans alpha, addition saturée, ×2, ÷2, +½.
    let modulate = 15 << 12 | 8 << 8 | 10 << 4 | 15 | 1 << 19;
    let replace = 15 << 12 | 15 << 8 | 15 << 4 | 8 | 1 << 19;
    let add = 8 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19;
    for (color, t, s, want) in [
        (modulate, 255, 255, 255),
        (modulate, 255, 128, 128),
        (modulate, 100, 0, 0),
        (replace, 77, 200, 77),
        (add, 200, 100, 255),
        (add, 20, 100, 120),
        (modulate | 1 << 20, 100, 255, 200),
        (modulate | 2 << 20, 60, 255, 240),
        (modulate | 3 << 20, 100, 255, 50),
        (modulate | 1 << 16, 100, 255, 228),
        (modulate | 2 << 16, 200, 255, 72),
        // d − texture : 100 − 30.
        (8 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19 | 1 << 18, 30, 100, 70),
    ] {
        let k = Key { n: 1, s: { let mut a = [Stage::default(); 16]; a[0] = Stage { color, alpha: 0x8F_FF70, chan: 0, kc: 0, ka: 0, rs: 0xE4, ts: 0xE4 }; a }, alpha: (7, 7, 0) };
        let mut c = Ctx::new();
        c.tex[0] = [[t; 8]; 4];
        c.ras[0] = [[s; 8]; 4];
        p.get(&k).run(&mut c);
        assert_eq!(c.out[0], [want; 8], "{color:x} tex {t} ras {s}");
        assert_eq!(reference(&k, &c, 0).0[0], want);
    }
}

#[test]
fn lecteurs_traduits() {
    let mut r = Rng(77_777_777);
    let ram: Vec<u8> = (0..0x4_0000).map(|i| { let v = r.next(); if i % 4 == 0 { 0x40 | v as u8 & 3 } else { v as u8 } }).collect();
    let mut cache = LoaderCache::default();
    let mut total = 0;
    for _ in 0..600 {
        let cp = random_cp(|| r.next());
        let l = cache.get(&cp, (r.next() & 7) as usize);
        let n = 1 + (r.next() % 5) as usize;
        let data: Vec<u8> = (0..n * l.size + 64).map(|_| r.next() as u8).collect();
        let mut out: Vec<InVertex> = Vec::new();
        l.fetch(&cp, &data, n, &ram, &mut out);
        for (i, v) in out.iter().enumerate() {
            let w = l.fetch_ref(&cp, &data[i * l.size..], &ram);
            // Comparaison bit à bit (les flottants du flux peuvent être des NaN).
            let b = |v: &InVertex| unsafe { std::slice::from_raw_parts(v as *const InVertex as *const u32, std::mem::size_of::<InVertex>() / 4).to_vec() };
            assert_eq!(b(v), b(&w), "sommet {i} {cp:x?}", cp = (cp.vcd, cp.vat));
            total += 1;
        }
    }
    eprintln!("{total} sommets comparés");
}

/// Textures : valeurs d'après la description des formats.
#[test]
fn textures() {
    let d = |fmt, b: &[u8], tlut: &[u8], tf| tex::decode(b, None, 4, 4, fmt, tlut, tf);
    let mut b = [0u8; 64];
    b[0] = 0xF8;
    assert_eq!(d(0, &b, &[], 0)[..2], [0xFFFF_FFFF, 0x8888_8888]);
    b[0] = 0x3C;
    assert_eq!(d(1, &b, &[], 0)[0], 0x3C3C_3C3C);
    b[0] = 0xF8;
    assert_eq!(d(2, &b, &[], 0)[0], 0xFF88_8888);
    b[..2].copy_from_slice(&[0x80, 0x40]);
    assert_eq!(d(3, &b, &[], 0)[0], 0x8040_4040);
    b[..2].copy_from_slice(&[0xF8, 0x1F]);
    assert_eq!(d(4, &b, &[], 0)[0], 0xFFFF_00FF);
    b[..2].copy_from_slice(&[0xFC, 0x00]);
    assert_eq!(d(5, &b, &[], 0)[0], 0xFF00_00FF);
    b[..2].copy_from_slice(&[0x7F, 0x00]);
    assert_eq!(d(5, &b, &[], 0)[0], 0xFF00_00FF);
    b[..2].copy_from_slice(&[0x0F, 0x80]);
    assert_eq!(d(5, &b, &[], 0)[0], 0x0000_88FF);
    let mut c = [0u8; 64];
    c[0] = 0x11;
    c[1] = 0x22;
    c[32] = 0x33;
    c[33] = 0x44;
    assert_eq!(d(6, &c, &[], 0)[0], 0x1144_3322);
    // Palette : indice 1, RGB565 vert.
    let pal = [0, 0, 0x07, 0xE0];
    c[0] = 0x10;
    assert_eq!(d(8, &c, &pal, 1)[0], 0xFF00_FF00);
    c[0] = 1;
    assert_eq!(d(9, &c, &pal, 1)[0], 0xFF00_FF00);
    c[..2].copy_from_slice(&[0, 1]);
    assert_eq!(d(10, &c, &pal, 1)[0], 0xFF00_FF00);
    // CMPR : rouge et bleu, indices 0, 1, 2, 3.
    c[..8].copy_from_slice(&[0xF8, 0x00, 0x00, 0x1F, 0x1B, 0, 0, 0]);
    let t = d(14, &c, &[], 0);
    assert_eq!(t[..2], [0xFF00_00FF, 0xFFFF_0000]);
    assert_eq!((t[2], t[3]), (0xFF5F_009F, 0xFF9F_005F));
}

fn scene(threads: usize) -> (Vec<u32>, Vec<u32>) {
    let mut back: Box<dyn Backend> = Box::new(Soft::with_threads(threads));
    let mut r = Rng(0x55AA_1234);
    let mut bp = [0u32; 256];
    bp[0x20] = 342 << 12 | 342;
    bp[0x21] = (342 + 639) << 12 | (342 + 527);
    bp[0x59] = 171 << 10 | 171;
    bp[0x40] = 0x17;
    bp[0x41] = 0x18;
    bp[0x43] = 1;
    bp[0xF3] = 7 << 16 | 7 << 19;
    bp[0] = 1 << 4;
    bp[0x28] = 0;
    bp[0xC0] = 15 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19;
    bp[0xC1] = 7 << 13 | 7 << 10 | 7 << 7 | 5 << 4 | 1 << 19;
    bp[0xF6] = 4;
    bp[0xF7] = 14;
    let st = Arc::new(DrawState::new(&bp, &[[0; 4]; 4], &[[0; 4]; 4], &mut Default::default(), &[0; 1 << 20], &[], &*back));
    let mut xf = Xf::new();
    for (i, v) in [320.0f32, -264.0, 16777215.0, 662.0, 606.0, 16777215.0].into_iter().enumerate() {
        xf.write(0x101A + i, v.to_bits());
    }
    let mut b = Batch::default();
    for _ in 0..4000 {
        let mut f = |a: f32, b: f32| a + (b - a) * ((r.next() & 0xFFFF) as f32 / 65535.0);
        let v: Vec<OutVertex> = (0..3)
            .map(|_| {
                let mut o = OutVertex::default();
                let w = f(0.5, 20.0);
                o.clip = [f(-2.5, 2.5) * w, f(-2.5, 2.5) * w, f(-1.0, 0.1) * w, w];
                o.col[0] = [f(0.0, 255.0), f(0.0, 255.0), f(0.0, 255.0), 255.0];
                o
            })
            .collect();
        b.add(&st, 2, &v, &xf);
    }
    back.draw(&mut b);
    let e = back.efb();
    (e.color.clone(), e.z.clone())
}

/// Même image quel que soit le nombre de fils.
#[test]
fn dessin_reproductible() {
    let a = scene(1);
    let b = scene(7);
    assert!(a == b);
    assert!(a.0.iter().filter(|&&c| c != 0xFF00_0000).count() > 100_000);
}

/// Deux triangles d'un rectangle : chaque pixel dessiné une fois et une seule (mélange additif).
#[test]
fn bords_partages() {
    let mut back: Box<dyn Backend> = Box::new(Soft::new());
    let mut bp = [0u32; 256];
    bp[0x20] = 342 << 12 | 342;
    bp[0x21] = (342 + 639) << 12 | (342 + 527);
    bp[0x59] = 171 << 10 | 171;
    bp[0x41] = 1 | 1 << 3 | 1 << 5 | 1 << 8;
    bp[0xF3] = 7 << 16 | 7 << 19;
    bp[0] = 1 << 4;
    bp[0xC0] = 15 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19;
    bp[0xC1] = 7 << 13 | 7 << 10 | 7 << 7 | 5 << 4 | 1 << 19;
    bp[0xF6] = 4;
    bp[0xF7] = 14;
    let st = Arc::new(DrawState::new(&bp, &[[0; 4]; 4], &[[0; 4]; 4], &mut Default::default(), &[0; 1 << 20], &[], &*back));
    let mut xf = Xf::new();
    for (i, v) in [320.0f32, -264.0, 16777215.0, 662.0, 606.0, 16777215.0].into_iter().enumerate() {
        xf.write(0x101A + i, v.to_bits());
    }
    let mut r = Rng(99);
    back.efb().color.fill(0);
    // Pavage du plan : éventail irrégulier autour d'un point, débordant l'écran.
    let mut b = Batch::default();
    let n = 37;
    let c = [0.13f32, -0.21];
    let ring: Vec<[f32; 2]> = (0..n).map(|i| { let a = i as f32 / n as f32 * std::f32::consts::TAU; let d = 2.0 + (r.next() & 255) as f32 / 300.0; [c[0] + d * a.cos(), c[1] + d * a.sin()] }).collect();
    let v = |p: [f32; 2]| OutVertex { clip: [p[0], p[1], -0.5, 1.0], col: [[16.0, 16.0, 16.0, 255.0]; 2], ..Default::default() };
    for i in 0..n {
        b.add(&st, 2, &[v(c), v(ring[i]), v(ring[(i + 1) % n])], &xf);
    }
    back.draw(&mut b);
    let e = back.efb();
    let bad = e.color.iter().filter(|&&p| p & 0xFF != 16).count();
    assert_eq!(bad, 0);
}

/// Combineurs et lecteurs traduits pour l'ARM64, sans relocalisation.
#[test]
fn traduction_arm64() {
    use cranelift_codegen::settings;
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(settings::builder())).unwrap();
    let mut r = Rng(4242);
    let check = |f: cranelift_codegen::ir::Function| {
        let mut ctx = cranelift_codegen::Context::for_function(f);
        let c = ctx.compile(&*isa, &mut Default::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
        assert!(c.buffer.relocs().is_empty());
    };
    for _ in 0..200 {
        let mut k = Key { n: (r.next() % 16 + 1) as u8, ..Default::default() };
        for s in k.s.iter_mut() {
            *s = Stage { color: r.next() & 0xFF_FFFF, alpha: r.next() & 0xFF_FFF0, chan: [0, 1, 5, 6, 7][(r.next() % 5) as usize], kc: (r.next() & 31) as u8, ka: (r.next() & 31) as u8, rs: r.next() as u8, ts: r.next() as u8 };
        }
        k.alpha = ((r.next() & 7) as u8, (r.next() & 7) as u8, (r.next() & 3) as u8);
        check(tev::build(&k, &*isa));
        let cp = random_cp(|| r.next());
        check(vertex::build_for(&cp, (r.next() & 7) as usize, &*isa));
    }
}
