//! Essais. Programmes GXP produits par le compilateur de la console et leur source Cg (public, hors du dépôt) :
//! VITA_GXP = dossier des fichiers ; le source Cg, réécrit ici, sert d'oracle.
use super::gxp::{Gxp, Input};
use super::usse::{self, Ctx, Ty};
use super::*;
use crate::arm7::tests::Rng;

const P: u32 = MAIN_BASE;

fn half(v: u32, i: usize) -> f32 {
    usse::half(v >> (16 * i) & 0xFFFF)
}

struct Bench {
    v: Box<Vita>,
}
/// Valeurs d'un essai : uniformes et entrées, par nom.
type Vals = BTreeMap<&'static str, Vec<f32>>;

impl Bench {
    fn load(&mut self, name: &str) -> Option<Gxp> {
        let d = std::fs::read(format!("{}/{name}.gxp", std::env::var("VITA_GXP").ok()?)).unwrap();
        self.v.mem.slice_mut(P, d.len() as u32).copy_from_slice(&d);
        let g = Gxp::parse(&self.v.mem, P).expect(name);
        assert!(g.primary.unknown.is_empty() && g.secondary.unknown.is_empty(), "{name} : {:x?}", g.primary.unknown);
        Some(g)
    }
    /// Prépare quatre voies ; chacune a ses entrées, les uniformes sont communes.
    fn setup(&mut self, g: &Gxp, uni: &Vals, lanes: &[Vals; 4], c: &mut Ctx) {
        let mut sa = [0u32; 256];
        let base = g.containers.iter().find(|c| c.0 == 14).map_or(0, |c| c.1);
        for p in g.params.iter().filter(|p| p.cat == 1) {
            let v = uni.get(p.name.as_str()).unwrap_or_else(|| panic!("uniforme {}", p.name));
            for (i, x) in v.iter().enumerate() {
                sa[base as usize + p.res as usize + i] = if p.ty == 4 { *x as i32 as u32 } else { x.to_bits() };
            }
        }
        for &(r, v) in &g.literals {
            sa[r as usize] = v;
        }
        for (i, v) in sa.iter().enumerate() {
            c.sa[i] = [*v; 4];
        }
        let env = usse::Env { sample: &|_, _, _, _| {}, read: &|_, _| 0, write: &|_, _, _| {} };
        c.user = &env as *const usse::Env as usize;
        usse::reset(c);
        usse::interpret(&g.secondary, c);
        c.pa = [[0x7FC0_1234; 4]; 256];
        for (l, v) in lanes.iter().enumerate() {
            for p in g.params.iter().filter(|p| p.cat == 0) {
                for (i, x) in v[p.name.as_str()].iter().enumerate() {
                    c.pa[p.res as usize + i][l] = x.to_bits();
                }
            }
            for i in &g.inputs {
                match *i {
                    Input::Var { src, comps, ty, pa } => {
                        let n = match src {
                            0 => "coords",
                            1 => "vColor",
                            4 => "vTexcoord",
                            _ => panic!("entrée {src}"),
                        };
                        let x = &v[n];
                        for k in 0..comps as usize {
                            match ty {
                                Ty::F16 => {
                                    let w = &mut c.pa[pa as usize + k / 2][l];
                                    let s = 16 * (k & 1);
                                    *w = *w & !(0xFFFF << s) | raster::to_half(x[k]) << s;
                                }
                                _ => c.pa[pa as usize + k][l] = x[k].to_bits(),
                            }
                        }
                    }
                    Input::Tex { fmt, pa, .. } => {
                        let x = &v["texel"];
                        for k in 0..4 {
                            if fmt == 3 {
                                c.pa[pa as usize + k][l] = x[k].to_bits();
                            } else {
                                let w = &mut c.pa[pa as usize + k / 2][l];
                                let s = 16 * (k & 1);
                                *w = *w & !(0xFFFF << s) | raster::to_half(x[k]) << s;
                            }
                        }
                    }
                }
            }
        }
        usse::reset(c);
    }
    /// Programme de pixels : couleur (ou None s'il abandonne), traduit et interprété.
    fn fragment(&mut self, g: &Gxp, uni: &Vals, lanes: &[Vals; 4]) -> [Option<[f32; 4]>; 4] {
        let mut c = Ctx::new();
        c.helpers[0] = usse::helper as *const () as usize;
        self.setup(g, uni, lanes, &mut c);
        let env = usse::Env { sample: &|_, _, _, _| panic!("lecture de texture"), read: &|_, _| 0, write: &|_, _, _| {} };
        c.user = &env as *const usse::Env as usize;
        let mut o = Ctx::new();
        unsafe { std::ptr::copy_nonoverlapping(&*c as *const Ctx, &mut *o as *mut Ctx, 1) };
        usse::interpret(&g.primary, &mut o);
        let f = self.v.gxm.compile(g.hash, &g.primary).unwrap();
        unsafe { f(&mut *c) };
        assert_eq!(raster::differ(&c, &o), None, "traduit contre interprété");
        std::array::from_fn(|l| if c.kill[l] != 0 { None } else { Some(std::array::from_fn(|i| if g.out_ty == 0 { f32::from_bits(c.pa[i][l]) } else { half(c.pa[i / 2][l], i & 1) })) })
    }
    fn vertex(&mut self, g: &Gxp, uni: &Vals, lanes: &[Vals; 4]) -> [BTreeMap<u8, Vec<f32>>; 4] {
        let mut c = Ctx::new();
        c.helpers[0] = usse::helper as *const () as usize;
        self.setup(g, uni, lanes, &mut c);
        let env = usse::Env { sample: &|_, _, _, _| {}, read: &|_, _| 0, write: &|_, _, _| {} };
        c.user = &env as *const usse::Env as usize;
        let mut o = Ctx::new();
        unsafe { std::ptr::copy_nonoverlapping(&*c as *const Ctx, &mut *o as *mut Ctx, 1) };
        usse::interpret(&g.primary, &mut o);
        let f = self.v.gxm.compile(g.hash, &g.primary).unwrap();
        unsafe { f(&mut *c) };
        assert_eq!(raster::differ(&c, &o), None, "traduit contre interprété");
        std::array::from_fn(|l| g.outputs.iter().map(|&(s, r, n, h)| (s, (0..n as usize).map(|i| if h { half(c.out[r as usize + i / 2][l], i & 1) } else { f32::from_bits(c.out[r as usize + i][l]) }).collect())).collect())
    }
}

fn near(a: f32, b: f32) -> bool {
    // Demi-précision dans les programmes de pixels.
    (a - b).abs() <= 0.004 * b.abs().max(1.0) || (a.is_nan() && b.is_nan())
}

fn bench() -> Option<Bench> {
    std::env::var("VITA_GXP").ok()?;
    Some(Bench { v: Vita::empty(None).unwrap() })
}
fn col(r: &mut Rng) -> Vec<f32> {
    (0..4).map(|_| r.below(256) as f32 / 255.0).collect()
}
fn rnd(r: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| (r.below(4001) as f32 - 2000.0) / 500.0).collect()
}

/// Programme de pixels de vitaGL (2020) : environnement de texture, essai d'alpha, brouillard.
fn ffp(tex: [f32; 4], c: &[f32], u: &Vals, z: f32) -> Option<[f32; 4]> {
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let (env, op, fog) = (u["texEnv"][0] as i32, u["alphaOp"][0] as i32, u["fog_mode"][0] as i32);
    let e = &u["texEnvColor"];
    let mut t = tex;
    match env {
        0 => t = std::array::from_fn(|i| t[i] * c[i]),
        1 => t = [lerp(c[0], t[0], t[3]), lerp(c[1], t[1], t[3]), lerp(c[2], t[2], t[3]), c[3]],
        2 => t = [lerp(c[0], e[0], t[0]), lerp(c[1], e[1], t[1]), lerp(c[2], e[2], t[2]), t[3] * c[3]],
        3 => t = [(t[0] + c[0]).clamp(0.0, 1.0), (t[1] + c[1]).clamp(0.0, 1.0), (t[2] + c[2]).clamp(0.0, 1.0), t[3] * c[3]],
        _ => {}
    }
    let cut = u["alphaCut"][0];
    let kill = match op {
        0 => t[3] < cut,
        1 => t[3] <= cut,
        2 => t[3] == cut,
        3 => t[3] != cut,
        4 => t[3] > cut,
        5 => t[3] >= cut,
        6 => true,
        _ => false,
    };
    if kill {
        return None;
    }
    if fog < 3 {
        let (n, f, d) = (u["fog_near"][0], u["fog_far"][0], u["fog_density"][0]);
        let v = match fog {
            0 => (f - z) / (f - n),
            1 => (-d * z).exp(),
            _ => {
                let k = d * z;
                (k * k * -1.442_695).exp()
            }
        };
        let v = v.clamp(0.0, 1.0);
        for i in 0..3 {
            t[i] = lerp(u["fogColor"][i], t[i], v);
        }
    }
    Some(t)
}

#[test]
fn gxp_pixels() {
    let Some(mut b) = bench() else { return };
    let mut r = Rng(1);
    let mut n = 0;
    for name in ["vgl_texture2d_f", "vgl_texture2d_rgba_f"] {
        let g = b.load(name).unwrap();
        let (mut killed, mut bad) = (0, Vec::new());
        for k in 0..6000u32 {
            let mut u: Vals = BTreeMap::new();
            u.insert("texEnv", vec![(k % 5) as f32]);
            u.insert("alphaOp", vec![(k / 5 % 8) as f32]);
            u.insert("fog_mode", vec![(k / 40 % 4) as f32]);
            // Seuil loin des valeurs d'alpha : la demi-précision ne change pas l'issue.
            u.insert("alphaCut", vec![(r.below(255) as f32 + 0.5) / 255.0]);
            u.insert("tintColor", col(&mut r));
            u.insert("fogColor", col(&mut r));
            u.insert("texEnvColor", col(&mut r));
            u.insert("fog_near", vec![r.below(100) as f32 / 1000.0]);
            u.insert("fog_far", vec![0.2 + r.below(100) as f32 / 100.0]);
            u.insert("fog_density", vec![r.below(300) as f32 / 100.0]);
            let lanes: [Vals; 4] = std::array::from_fn(|_| [("texel", col(&mut r)), ("vColor", col(&mut r)), ("coords", vec![10.5, 20.5, r.below(1000) as f32 / 1000.0, 1.0]), ("vTexcoord", vec![0.0, 0.0])].into());
            let out = b.fragment(&g, &u, &lanes);
            for l in 0..4 {
                n += 1;
                let t = &lanes[l]["texel"];
                let c = if name.contains("rgba") { lanes[l]["vColor"].clone() } else { u["tintColor"].clone() };
                let want = ffp([t[0], t[1], t[2], t[3]], &c, &u, lanes[l]["coords"][2]);
                killed += want.is_none() as u32;
                let a = match want {
                    Some(w) => w[3],
                    None => ffp([t[0], t[1], t[2], t[3]], &c, &{ let mut u = u.clone(); u.insert("alphaOp", vec![7.0]); u }, 0.0).unwrap()[3],
                };
                // Trop près du seuil pour conclure.
                if (a - u["alphaCut"][0]).abs() < 0.001 {
                    continue;
                }
                let ok = match (&out[l], &want) {
                    (None, None) => true,
                    (Some(x), Some(y)) => (0..4).all(|i| near(x[i], y[i])),
                    _ => false,
                };
                if !ok && bad.len() < 6 {
                    bad.push(format!("env {} op {} brouillard {} : {:?} au lieu de {want:?}", u["texEnv"][0], u["alphaOp"][0], u["fog_mode"][0], out[l]));
                }
            }
        }
        println!("{name} : {killed} pixels abandonnés, {} instructions", g.primary.ops.len());
        assert!(bad.is_empty(), "{name}\n{}", bad.join("\n"));
    }
    // Programmes simples.
    for (name, f) in [
        ("texture_f", (|t, _, _| t) as fn(Vec<f32>, &Vals, &Vals) -> Vec<f32>),
        ("texture_tint_f", |t, u, _| t.iter().zip(&u["uTintColor"]).map(|(a, b)| a * b).collect()),
        ("color_f", |_, _, v| v["vColor"].clone()),
        ("clear_f", |_, u, _| u["uClearColor"].clone()),
        ("sdl_color_f", |_, _, v| v["vColor"].clone()),
        ("sdl_texture_f", |t, _, v| t.iter().zip(&v["vColor"]).map(|(a, b)| a * b).collect()),
        ("sdl_clear_f", |_, u, _| u["uClearColor"].clone()),
        ("vgl_rgba_f", |_, _, v| v["vColor"].clone()),
        ("vgl_clear_f", |_, u, _| u["u_clear_color"].clone()),
    ] {
        let g = b.load(name).unwrap();
        for _ in 0..200 {
            let u: Vals = [("uTintColor", col(&mut r)), ("uClearColor", col(&mut r)), ("u_clear_color", col(&mut r))].into();
            let lanes: [Vals; 4] = std::array::from_fn(|_| [("texel", col(&mut r)), ("vColor", col(&mut r)), ("vTexcoord", vec![0.0, 0.0])].into());
            let out = b.fragment(&g, &u, &lanes);
            for l in 0..4 {
                n += 1;
                let w = f(lanes[l]["texel"].clone(), &u, &lanes[l]);
                let o = out[l].unwrap();
                assert!((0..4).all(|i| near(o[i], w[i])), "{name} : {o:?} au lieu de {w:?}");
            }
        }
    }
    println!("{n} pixels comparés au source Cg");
}

#[test]
fn gxp_sommets() {
    let Some(mut b) = bench() else { return };
    let mut r = Rng(2);
    let mut n = 0;
    // mul(vecteur, matrice) : vecteur ligne ; uniforme rangée par lignes, ou par colonnes si column_major.
    let mul = |v: [f32; 4], m: &[f32], colm: bool| -> Vec<f32> { (0..4).map(|c| (0..4).map(|l| v[l] * if colm { m[4 * c + l] } else { m[4 * l + c] }).sum()).collect() };
    for name in ["color_v", "texture_v", "clear_v", "sdl_color_v", "sdl_texture_v", "sdl_clear_v", "vgl_rgba_v", "vgl_rgb_v", "vgl_texture2d_v", "vgl_texture2d_rgba_v"] {
        let g = b.load(name).unwrap();
        for k in 0..400 {
            let u: Vals = [("wvp", rnd(&mut r, 16)), ("clip_plane0", vec![(k & 1) as f32]), ("clip_plane0_eq", rnd(&mut r, 4)), ("modelview", rnd(&mut r, 16))].into();
            let lanes: [Vals; 4] = std::array::from_fn(|_| [("aPosition", rnd(&mut r, 4)), ("aColor", rnd(&mut r, 4)), ("aTexcoord", rnd(&mut r, 2)), ("position", rnd(&mut r, 4)), ("texcoord", rnd(&mut r, 2)), ("color", rnd(&mut r, 4))].into());
            let out = b.vertex(&g, &u, &lanes);
            for l in 0..4 {
                n += 1;
                let v = &lanes[l];
                let p = if name.starts_with("vgl_texture") { &v["position"] } else { &v["aPosition"] };
                let pos = match name {
                    "clear_v" => vec![p[0], p[1], 1.0, 1.0],
                    "sdl_clear_v" => vec![p[0], p[1], 1.0, 1.0],
                    // Le binaire publié précède le texte Cg actuel (1, 0.5) : z = 0.5, w = 1.
                    n if n.starts_with("sdl") => mul([p[0], p[1], 0.5, 1.0], &u["wvp"], false),
                    n if n.starts_with("vgl") => mul([p[0], p[1], p[2], 1.0], &u["wvp"], true),
                    _ => mul([p[0], p[1], p[2], 1.0], &u["wvp"], false),
                };
                let mut want: BTreeMap<u8, Vec<f32>> = [(0, pos)].into();
                match name {
                    "color_v" | "sdl_color_v" | "vgl_rgba_v" => {
                        want.insert(1, v["aColor"].clone());
                    }
                    "vgl_rgb_v" => {
                        let c = &v["aColor"];
                        want.insert(1, vec![c[0], c[1], c[2], 1.0]);
                    }
                    "texture_v" => {
                        want.insert(4, v["aTexcoord"].clone());
                    }
                    "sdl_texture_v" => {
                        want.insert(4, v["aTexcoord"].clone());
                        want.insert(1, v["aColor"].clone());
                    }
                    "vgl_texture2d_v" => {
                        want.insert(4, v["texcoord"].clone());
                    }
                    "vgl_texture2d_rgba_v" => {
                        want.insert(4, v["texcoord"].clone());
                        want.insert(1, v["color"].clone());
                    }
                    _ => {}
                }
                if name == "sdl_color_v" {
                    want.insert(14, vec![1.0]);
                }
                assert_eq!(out[l].keys().collect::<Vec<_>>(), want.keys().collect::<Vec<_>>(), "{name} : sorties");
                for (k, w) in &want {
                    let o = &out[l][k];
                    assert!(o.iter().zip(w).all(|(a, b)| (a - b).abs() <= 1e-4 * b.abs().max(1.0)), "{name} sortie {k} : {o:?} au lieu de {w:?}");
                }
            }
        }
    }
    println!("{n} sommets comparés au source Cg");
}

/// Programmes au hasard : toutes les opérations décodables, traduites contre interprétées.
#[test]
fn usse_au_hasard() {
    let mut v = Vita::empty(None).unwrap();
    let mut r = Rng(3);
    let mut seen: BTreeMap<String, u32> = BTreeMap::new();
    let smp = |c: &mut Ctx, a: u32, b: u32, _: u32| {
        for l in 0..4 {
            for k in 0..4 {
                c.tmp[16 + k][l] = (f32::from_bits(c.tmp[k][l] & 0x3FFF_FFFF) + (a + b) as f32).to_bits();
            }
        }
    };
    let mem = std::cell::RefCell::new(BTreeMap::<u32, u32>::new());
    let rd = |a: u32, n: u32| a.wrapping_mul(0x9E37_79B9) >> (32 - 8 * n);
    let wr = |a: u32, x: u32, n: u32| {
        mem.borrow_mut().insert(a, x ^ n);
    };
    let env = usse::Env { sample: &smp, read: &rd, write: &wr };
    let mut done = 0;
    while done < 6000 {
        let n = 1 + r.below(6) as usize;
        let mut code = Vec::new();
        while code.len() < n {
            let mut w = r.u64();
            // Moitié des opérandes dans les zones ordinaires.
            if r.below(3) != 0 {
                w &= !(0x7 << 49);
            }
            let p = usse::decode(&[w], false);
            if p.unknown.is_empty() && p.ops.len() == 1 && !matches!(p.ops[0].u, usse::U::Branch(_)) {
                code.push(w);
            }
        }
        // Un saut en avant de temps en temps.
        if n > 2 && r.below(3) == 0 {
            code[0] = 0xF800_0000_0000_0000 | (r.below(7) as u64) << 56 | (1 + r.below(n as u32 - 1)) as u64;
        }
        let p = usse::decode(&code, false);
        for o in &p.ops {
            *seen.entry(format!("{:?}", o.u).split([' ', '(']).next().unwrap().to_string()).or_default() += 1;
        }
        let mut c = Ctx::new();
        c.helpers[0] = usse::helper as *const () as usize;
        c.user = &env as *const usse::Env as usize;
        let fill = |x: &mut [[u32; 4]], r: &mut Rng| {
            for w in x.iter_mut().flatten() {
                *w = match r.below(4) {
                    0 => r.f32(),
                    1 => r.u32(),
                    2 => raster::to_half(f32::from_bits(r.f32())) | raster::to_half(1.5) << 16,
                    _ => (r.below(2000) as f32 / 100.0 - 10.0).to_bits(),
                }
            }
        };
        fill(&mut c.temp, &mut r);
        fill(&mut c.pa, &mut r);
        fill(&mut c.out, &mut r);
        fill(&mut c.sa, &mut r);
        fill(&mut c.int, &mut r);
        usse::reset(&mut c);
        for i in 0..4 {
            c.pred[i] = std::array::from_fn(|_| if r.below(2) == 0 { 0 } else { u32::MAX });
            c.idx[i] = std::array::from_fn(|_| r.below(40));
        }
        let mut o = Ctx::new();
        unsafe { std::ptr::copy_nonoverlapping(&*c as *const Ctx, &mut *o as *mut Ctx, 1) };
        mem.borrow_mut().clear();
        usse::interpret(&p, &mut o);
        let m1 = std::mem::take(&mut *mem.borrow_mut());
        let f = v.gxm.compile(done as u64 | 1 << 60, &p).unwrap();
        unsafe { f(&mut *c) };
        assert!(raster::differ(&c, &o).is_none() && m1 == *mem.borrow(), "{:016x?} : {:?}\n{:?}", code, raster::differ(&c, &o), p.ops);
        done += 1;
    }
    println!("{done} programmes : {seen:?}");
}

/// Demi-précision : la conversion contre celle du VFP (logicielle, vérifiée par ailleurs) sur les 65536 valeurs.
#[test]
fn demi_precision() {
    for h in 0..65536u32 {
        let a = half(h, 0);
        let b = f32::from_bits(crate::arm7::vfp::half_to(h as u64, 0) as u32);
        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:x}");
        if !a.is_nan() {
            assert_eq!(raster::to_half(a), h);
        }
    }
    for (x, y) in [(1.0f32, 0x3C00), (0.5, 0x3800), (65504.0, 0x7BFF), (65520.0, 0x7C00), (6e-8, 1), (-2.0, 0xC000)] {
        assert_eq!(raster::to_half(x), y);
    }
}

/// log2 et exp2 contre ceux de l'appareil.
#[test]
fn log_exp() {
    let mut r = Rng(5);
    for _ in 0..200_000 {
        let x = f32::from_bits(r.f32() & 0x7FFF_FFFF);
        if x.is_finite() && x > 0.0 {
            let (a, b) = (usse::log2(x), x.log2());
            assert!((a - b).abs() <= 2e-7 * b.abs().max(1.0), "log2 {x} : {a} {b}");
        }
        let y = (r.below(400_000) as f32 - 200_000.0) / 1000.0;
        let (a, b) = (usse::exp2(y), y.exp2());
        assert!(a == b || (a - b).abs() <= 3e-7 * b.abs().max(f32::MIN_POSITIVE), "exp2 {y} : {a} {b}");
    }
}

#[test]
fn refus() {
    assert!(Vita::open_rom(b"\x7FPKG0000".to_vec(), None).is_err_and(|e| e.contains("PKG")));
    assert!(Vita::open_rom(b"SCEUF\0\0\0".to_vec(), None).is_err_and(|e| e.contains("PUP")));
    // SELF dont un segment est chiffré.
    let mut d = vec![0u8; 0x400];
    d[..4].copy_from_slice(b"SCE\0");
    d[10] = 1;
    d[0x40] = 0xA0;
    d[0x48] = 0xE0;
    d[0x59] = 1;
    d[0xA0..0xA8].copy_from_slice(b"\x7FELF\x01\x01\x01\0");
    d[0xA0 + 18] = 40;
    d[0xA0 + 44] = 1;
    d[0xE0 + 16] = 16;
    d[0x100 + 24] = 1;
    assert!(loader::parse(&d).is_err_and(|e| e.contains("chiffré")));
}
