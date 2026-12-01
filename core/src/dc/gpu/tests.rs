//! Scènes au hasard dessinées par les deux dessinateurs et comparées pixel par pixel.
//!
//! Tolérance : écart de 4 au plus par composante (filtrage : 8 bits de fraction arrondis ici, tronqués en
//! logiciel ; puis mélanges), et une part bornée de pixels au-delà, `TOL` (texel voisin à la limite de deux,
//! intersections de triangles à un pixel près).
use super::*;
use crate::dc::render::{self, List, Out, Pass, Poly, Pool, Scene, TileJob, Tri, Vertex};

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = self.0 ^ self.0 >> 33;
        (x.wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32) as u32
    }
    fn n(&mut self, n: u32) -> u32 {
        self.u() % n
    }
    fn f(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.u() >> 8) as f32 / (1 << 24) as f32
    }
    fn p(&mut self, percent: u32) -> bool {
        self.n(100) < percent
    }
}

/// Ce que fait varier une famille.
#[derive(Clone, Copy, Default)]
struct Kind {
    modes: bool,
    tex: bool,
    bump: bool,
    fog: bool,
    punch: u32,
    punch_blend: bool,
    trans: u32,
    presort: bool,
    modes_tr: bool,
    second: bool,
    vols: u32,
    vols_tr: u32,
    two: bool,
    opaque_blend: bool,
    passes: usize,
    clip: bool,
    quads: bool,
    bg: bool,
    /// Triangles opaques.
    opaque: u32,
}

struct Make {
    r: Rng,
    s: Scene,
    tw: u32,
    th: u32,
    key: u32,
    lists: Vec<[Vec<u32>; 5]>,
    texs: Vec<Arc<Tex>>,
    clips: HashMap<u32, (u32, u32, u32, u32)>,
}

const BLEND_ONE: u32 = 1 << 29;

impl Make {
    fn poly(&mut self, k: &Kind, list: usize) -> u32 {
        let r = &mut self.r;
        let mode = if list == 2 {
            if k.modes_tr { [6, 4, 6, 7, 1, 3, 5, 2, 4][r.n(9) as usize] } else { 6 }
        } else if k.modes {
            [6, 4, 6, 7, 1, 3, 5, 2, 4, 0][r.n(10) as usize]
        } else {
            [6, 6, 4][r.n(3) as usize]
        };
        let textured = k.tex && r.p(70);
        let zw_off = (k.modes && r.p(15)) || (list == 2 && k.modes_tr && r.p(40));
        let mut isp = mode << 29 | (r.p(70) as u32) << 23 | (textured as u32) << 25 | (zw_off as u32) << 26;
        let shadow = (k.vols > 0 || k.vols_tr > 0) && r.p(70);
        let two = shadow && k.two && r.p(50);
        if textured && (k.fog || k.bump) && r.p(60) {
            isp |= 1 << 24;
        }
        let mut tex = [None, None];
        let mut tsp = [0u32; 2];
        for v in 0..1 + two as usize {
            let env = r.n(4);
            let mut t = env << 6 | (r.n(16)) << 8 | 2 << 22;
            t |= (r.p(50) as u32) << 13 | r.n(16) << 15 | (r.p(20) as u32) << 19 | (r.p(80) as u32) << 20;
            if k.fog {
                t = t & !(3 << 22) | r.n(4) << 22 | (r.p(20) as u32) << 21;
            }
            let blend = match list {
                2 => r.n(8) << 29 | r.n(8) << 26 | if k.second { (r.p(30) as u32) << 24 | (r.p(20) as u32) << 25 } else { 0 },
                4 if k.punch_blend => [4 << 29 | 5 << 26, BLEND_ONE, 4 << 29 | 1 << 26][r.n(3) as usize],
                0 if k.opaque_blend => r.n(8) << 29 | r.n(8) << 26 | if k.second { (r.p(20) as u32) << 24 | (r.p(10) as u32) << 25 } else { 0 },
                _ => BLEND_ONE,
            };
            t |= blend;
            if textured {
                let i = r.n(self.texs.len() as u32) as usize;
                let x = if k.bump && r.p(50) { self.texs[0].clone() } else { self.texs[i.max(1)].clone() };
                t = t & !63 | (x.w.trailing_zeros() - 3) << 3 | (x.h.trailing_zeros() - 3);
                tex[v] = Some(x);
            }
            tsp[v] = t;
        }
        self.s.polys.push(Poly { isp, tsp, tcw: [0; 2], tex, shadow, two });
        self.s.polys.len() as u32 - 1
    }
    fn vertex(&mut self, x: f32, y: f32, z: f32) -> u32 {
        let r = &mut self.r;
        let snap = r.p(50);
        let q = |v: f32| if snap { (v * 4.0).round() / 4.0 } else { v };
        let v = Vertex { x: q(x), y: q(y), z, uv: [[r.f(-1.5, 2.5), r.f(-1.5, 2.5)], [r.f(-1.0, 2.0), r.f(-1.0, 2.0)]], col: [r.u(), r.u()], off: [r.u() & 0x7F7F_7F7F, r.u() & 0x7F7F_7F7F] };
        self.s.verts.push(v);
        self.s.verts.len() as u32 - 1
    }
    fn add(&mut self, t: Option<Tri>, pass: usize, list: usize, clip: bool) -> bool {
        let Some(mut t) = t else { return false };
        self.key += 1;
        t.key = self.key;
        let id = self.s.tris.len() as u32;
        if clip && self.r.p(40) {
            let (a, b) = (self.r.n(self.tw), self.r.n(self.th));
            let c = (a, b, a + self.r.n(self.tw - a), b + self.r.n(self.th - b));
            self.clips.insert(id, c);
        }
        self.s.tris.push(t);
        self.lists[pass][list].push(id);
        true
    }
    fn point(&mut self) -> (f32, f32) {
        let (w, h) = (self.tw as f32 * 32.0, self.th as f32 * 32.0);
        (self.r.f(-30.0, w + 30.0), self.r.f(-30.0, h + 30.0))
    }
    fn shape(&mut self, k: &Kind, pass: usize, list: usize) {
        let poly = self.poly(k, list);
        let (cx, cy) = self.point();
        let size = [12.0, 40.0, 120.0][self.r.n(3) as usize];
        let z0 = self.r.f(0.05, 1.0);
        let dz = if self.r.p(40) { 0.0 } else { z0 * 0.4 };
        let one = |m: &mut Make, n: u32| -> Vec<u32> {
            (0..n)
                .map(|_| {
                    let (x, y, z) = (cx + m.r.f(-size, size), cy + m.r.f(-size, size), (z0 + m.r.f(-dz, dz)).max(0.01));
                    m.vertex(x, y, z)
                })
                .collect()
        };
        if k.quads && self.r.p(40) {
            // Parallélogramme plan : quatrième sommet donné par les trois autres.
            let v = one(self, 3);
            let p: [Vertex; 3] = std::array::from_fn(|i| self.s.verts[v[i] as usize]);
            let f = self.vertex(0.0, 0.0, 0.0);
            self.s.polys[poly as usize].isp &= !(1 << 23);
            if p[0].z + p[2].z - p[1].z < 0.01 {
                return;
            }
            let q = &mut self.s.verts[f as usize];
            (q.x, q.y) = (p[0].x + p[2].x - p[1].x, p[0].y + p[2].y - p[1].y);
            let t = render::setup(poly, [v[0], v[1], v[2]], &self.s.verts, Some(f), 0, 0.0, false);
            self.add(t, pass, list, k.clip);
            return;
        }
        let mut v = one(self, 3);
        for _ in 0..1 + self.r.n(3) {
            let t = render::setup(poly, [v[0], v[1], v[2]], &self.s.verts, None, 0, 0.0, false);
            self.add(t, pass, list, k.clip);
            // Bande : un sommet de plus.
            let n = one(self, 1)[0];
            v = vec![v[1], v[2], n];
        }
    }
    /// Volume fermé (tétraèdre), dernier triangle porteur du mode.
    fn volume(&mut self, pass: usize, list: usize) {
        let (cx, cy) = self.point();
        let v: Vec<u32> = (0..4)
            .map(|_| {
                let (x, y, z) = (cx + self.r.f(-70.0, 70.0), cy + self.r.f(-70.0, 70.0), self.r.f(0.02, 1.2));
                self.vertex(x, y, z)
            })
            .collect();
        let end = if self.r.p(70) { 1 } else { 2 };
        // Parfois deux tétraèdres dans le même volume.
        let more = self.r.p(20);
        let mut polys = Vec::new();
        for m in [0, end] {
            self.s.polys.push(Poly { isp: m << 29, tsp: [0; 2], tcw: [0; 2], tex: [None, None], shadow: false, two: false });
            polys.push(self.s.polys.len() as u32 - 1);
        }
        for (i, t) in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]].into_iter().enumerate() {
            let last = i == 3 && !more;
            let p = polys[last as usize];
            let t = render::setup(p, [v[t[0]], v[t[1]], v[t[2]]], &self.s.verts, None, 0, 0.0, false).or(last.then(|| Tri::empty(p)));
            self.add(t, pass, list, false);
        }
        if more {
            self.volume(pass, list);
        }
    }
}

fn textures(r: &mut Rng) -> Vec<Arc<Tex>> {
    let mut v = Vec::new();
    for (i, (w, h, mips)) in [(16, 16, false), (8, 8, false), (32, 16, false), (64, 64, true), (16, 64, false), (128, 128, true), (32, 32, false)].into_iter().enumerate() {
        let mut levels = Vec::new();
        let (mut lw, mut lh) = (w, h);
        loop {
            let mut base = r.u();
            let a = r.n(3);
            levels.push(
                (0..lw * lh)
                    .map(|k| {
                        if k % 5 == 0 {
                            base = r.u();
                        }
                        base & 0xFFFFFF | if a == 0 { 0xFF00_0000 } else { base & 0xFF00_0000 }
                    })
                    .collect::<Vec<u32>>(),
            );
            if !mips || lw == 1 {
                break;
            }
            (lw, lh) = (lw / 2, lh / 2);
        }
        if i == 0 {
            // Relief : des angles assez proches pour que le filtre les mélange sans saut.
            levels[0].iter_mut().for_each(|t| *t = *t & 0x3F3F | 0x2020);
        }
        v.push(Arc::new(Tex { w, h, levels, bump: i == 0, stride: 0, image: None }));
    }
    v
}

fn scene(seed: u64, k: &Kind) -> Scene {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (tw, th) = (2 + r.n(4), 2 + r.n(3));
    let texs = textures(&mut r);
    let s = Scene {
        polys: Vec::new(),
        verts: Vec::new(),
        tris: Vec::new(),
        refs: Vec::new(),
        tiles: Vec::new(),
        background: 0,
        background_d: 0.01,
        width: tw as usize * 32,
        height: th as usize * 32,
        half: if r.p(50) { 0.5 } else { 0.0 },
        pt_ref: r.n(256),
        shad_scale: if k.two { 0 } else { 0x100 | r.n(256) },
        fog_table: std::array::from_fn(|i| if i < 4 { 0 } else { (i as u32 * 2).min(255) << 8 | (i as u32 * 2 + 2).min(255) }),
        fog_density: r.f(1.0, 250.0),
        fog_col: [r.u(), r.u()],
        clamp_max: r.u() | 0x8080_8080,
        clamp_min: r.u() & 0x3F3F_3F3F,
        min_z: 0.0,
        pack: None,
    };
    let passes = k.passes.max(1);
    let mut m = Make { r, s, tw, th, key: 0, lists: vec![Default::default(); passes], texs, clips: HashMap::new() };
    // Fond.
    let plain = Kind { opaque_blend: k.opaque_blend, vols: k.vols, two: k.two, ..Default::default() };
    let p = m.poly(&Kind { modes: false, ..if k.bg { *k } else { plain } }, 0);
    m.s.polys[p as usize].isp &= !(1 << 26);
    let (w, h) = (tw as f32 * 32.0, th as f32 * 32.0);
    let z = if k.bg { [0.3, 0.5, 0.35] } else { [0.4; 3] };
    let v = [m.vertex(0.0, 0.0, z[0]), m.vertex(w, 0.0, z[1]), m.vertex(0.0, h, z[2])];
    for v in v {
        let q = &mut m.s.verts[v as usize];
        // Couleurs pas trop éloignées : elles restent dans les bornes par extrapolation.
        q.col = q.col.map(|c| c & 0x1F1F_1F1F | 0x6060_6060);
        q.off = q.off.map(|c| c & 0x0707_0707 | 0x2020_2020);
        if !k.bg {
            q.uv = [[0.0; 2]; 2];
        }
    }
    let t = render::setup(p, v, &m.s.verts, None, 0, 0.0, false).unwrap();
    m.s.tris.push(t);
    for p in 0..passes {
        for _ in 0..k.opaque {
            m.shape(k, p, 0);
        }
        for _ in 0..k.vols {
            m.volume(p, 1);
        }
        for _ in 0..k.punch {
            m.shape(k, p, 4);
        }
        for _ in 0..k.trans {
            m.shape(k, p, 2);
        }
        for _ in 0..k.vols_tr {
            m.volume(p, 3);
        }
    }
    let keep: Vec<bool> = (0..passes).map(|p| p == 0 || m.r.p(60)).collect();
    let mixed = k.presort && m.r.p(30);
    for y in 0..th {
        for x in 0..tw {
            let mut passes_out = Vec::new();
            for p in 0..passes {
                let mut pass = Pass { keep_z: p > 0 && keep[p], keep_color: false, presort: k.presort && (!mixed || m.r.p(50)), ..Default::default() };
                for l in 0..5 {
                    let start = m.s.refs.len() as u32;
                    for &t in &m.lists[p][l] {
                        let (x0, x1, y0, y1) = m.s.tris[t as usize].bounds();
                        let far = |a: i32, b: i32, v: u32| (b >> 5) < v as i32 || (a >> 5) > v as i32;
                        // Fin de volume : dans toutes les tuiles ; les autres triangles où ils vont.
                        let end = l == 1 && m.s.polys[m.s.tris[t as usize].poly as usize].isp >> 29 != 0;
                        if !end && (far(x0, x1, x) || far(y0, y1, y)) {
                            continue;
                        }
                        if m.clips.get(&t).is_some_and(|c| (x < c.0 || x > c.2 || y < c.1 || y > c.3) ^ (t % 3 == 0)) {
                            continue;
                        }
                        m.s.refs.push(t);
                    }
                    pass.lists[l] = List { start, end: m.s.refs.len() as u32 };
                }
                passes_out.push(pass);
            }
            if k.clip && x + y > 2 && m.r.p(5) {
                continue;
            }
            m.s.tiles.push(TileJob { x, y, passes: passes_out });
        }
    }
    m.s
}

fn families() -> Vec<(&'static str, Kind)> {
    let o = Kind { opaque: 12, ..Default::default() };
    vec![
        ("opaques unis", Kind { ..o }),
        ("modes de profondeur", Kind { modes: true, ..o }),
        ("textures", Kind { tex: true, ..o }),
        ("brouillard, ajout, bornes", Kind { tex: true, fog: true, ..o }),
        ("relief", Kind { tex: true, bump: true, ..o }),
        ("perforés", Kind { tex: true, punch: 6, ..o }),
        ("perforés mélangés", Kind { tex: true, punch: 6, punch_blend: true, trans: 3, ..o }),
        ("transparents triés", Kind { trans: 8, ..o }),
        ("transparents texturés", Kind { tex: true, trans: 8, ..o }),
        ("transparents déjà triés", Kind { trans: 8, presort: true, ..o }),
        ("déjà triés, tous modes", Kind { trans: 8, presort: true, modes_tr: true, ..o }),
        ("seconde image", Kind { trans: 8, second: true, ..o }),
        ("volumes, ombre", Kind { vols: 3, ..o }),
        ("volumes, deux paramètres", Kind { vols: 3, two: true, tex: true, ..o }),
        ("volumes, modes rares", Kind { vols: 3, modes: true, ..o }),
        ("volumes et perforés", Kind { vols: 3, punch: 5, tex: true, ..o }),
        ("volumes et perforés mélangés", Kind { vols: 3, punch: 5, punch_blend: true, tex: true, two: true, ..o }),
        ("volumes des transparents", Kind { vols_tr: 3, trans: 6, ..o }),
        ("volumes des deux sortes", Kind { vols: 2, vols_tr: 2, trans: 6, two: true, tex: true, ..o }),
        ("opaques mélangés", Kind { opaque_blend: true, ..o }),
        ("opaques, seconde image", Kind { opaque_blend: true, second: true, trans: 4, ..o }),
        ("plusieurs passages", Kind { passes: 3, trans: 4, opaque: 6, ..o }),
        ("passages, tout", Kind { passes: 2, trans: 4, opaque: 6, presort: true, modes_tr: true, modes: true, second: true, opaque_blend: true, vols: 1, punch: 2, tex: true, ..o }),
        ("découpe, quadrilatères", Kind { clip: true, quads: true, tex: true, trans: 4, ..o }),
        ("fond à plan", Kind { bg: true, tex: true, fog: true, opaque: 2, ..o }),
        ("beaucoup de couches", Kind { trans: 60, opaque: 3, ..o }),
        ("tout", Kind { tex: true, bump: true, fog: true, punch: 3, trans: 5, vols: 2, vols_tr: 2, quads: true, clip: true, bg: true, ..o }),
    ]
}

/// Parts permises des pixels au-delà de 4 : d'une famille, d'une scène.
const TOL: f64 = 0.000_15;
const TOL_SCENE: f64 = 0.005;

fn soft(pool: &mut Pool, s: &Arc<Scene>) -> Vec<u32> {
    let out = Arc::new(Out::new(s.width, s.height, false));
    pool.start(s.clone(), out.clone());
    pool.wait();
    out.pixels().to_vec()
}

struct Diff {
    exact: usize,
    over: usize,
    n: usize,
    max: u32,
}
fn compare(a: &[u32], b: &[u32]) -> Diff {
    let mut d = Diff { exact: 0, over: 0, n: a.len(), max: 0 };
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        let m = (0..4).map(|i| (x >> (8 * i) & 255).abs_diff(y >> (8 * i) & 255)).max().unwrap();
        d.exact += (m == 0) as usize;
        d.over += (m > 4) as usize;
        d.max = d.max.max(m);
    }
    d
}

fn gpu(c: Choices) -> Option<Gpu> {
    match Gpu::with(None, c) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("pas de processeur graphique : {e}");
            None
        }
    }
}

fn dump(name: &str, w: usize, h: usize, px: &[u32]) {
    let mut o = format!("P6 {w} {h} 255\n").into_bytes();
    px.iter().for_each(|p| o.extend([(p >> 16) as u8, (p >> 8) as u8, *p as u8]));
    let _ = std::fs::write(name, o);
}

/// Toutes les familles ; rend les erreurs.
fn run_all(g: &mut Gpu, per: u64) -> Vec<String> {
    let mut pool = Pool::new();
    let mut bad = Vec::new();
    for (i, (name, k)) in families().into_iter().enumerate() {
        let mut t = Diff { exact: 0, over: 0, n: 0, max: 0 };
        let mut worst = (0.0, 0);
        for j in 0..per {
            let seed = i as u64 * 100_000 + j + 1;
            let s = Arc::new(scene(seed, &k));
            let a = soft(&mut pool, &s);
            let id = g.render(s.clone(), Take { ctrl: 0, w: 0, h: 0 });
            let b = g.read(id);
            g.free(id);
            let d = compare(&a, &b);
            let f = d.over as f64 / d.n as f64;
            if f > worst.0 {
                worst = (f, seed);
            }
            if std::env::var("DC_GPU_DUMP").ok().and_then(|v| v.parse().ok()) == Some(seed) {
                dump("sw.ppm", s.width, s.height, &a);
                dump("gpu.ppm", s.width, s.height, &b);
                let c: Vec<u32> = a.iter().zip(&b).map(|(x, y)| if (0..4).any(|i| (x >> (8 * i) & 255).abs_diff(y >> (8 * i) & 255) > 4) { 0xFFFFFF } else { x >> 2 & 0x3F3F3F }).collect();
                dump("diff.ppm", s.width, s.height, &c);
            }
            (t.exact, t.over, t.n, t.max) = (t.exact + d.exact, t.over + d.over, t.n + d.n, t.max.max(d.max));
        }
        let part = t.over as f64 / t.n as f64;
        println!("{name:30} {:8} pixels, identiques {:7.3} %, au-delà de 4 : {:.4} % (pire scène {} : {:.2} %)", t.n, t.exact as f64 * 100.0 / t.n as f64, part * 100.0, worst.1, worst.0 * 100.0);
        if part > TOL || worst.0 > TOL_SCENE {
            bad.push(format!("{name} : {:.4} % au-delà de 4", part * 100.0));
        }
    }
    bad
}

fn count(n: u64) -> u64 {
    std::env::var("DC_GPU_TESTS").ok().and_then(|v| v.parse().ok()).unwrap_or(n)
}

fn check(c: Choices, n: u64) {
    println!("{c:?}");
    let Some(mut g) = gpu(c) else { return };
    println!("{}", g.name);
    let bad = run_all(&mut g, count(n));
    println!("{}", g.sync());
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn scenes_au_hasard() {
    check(Choices::env(), 60);
}
/// Sans test de profondeur anticipé : les listes gardent les fragments cachés, écartés à la fin.
#[test]
fn scenes_sans_test_anticipe() {
    check(Choices { without: "early".into(), ..Default::default() }, 15);
}
/// Sans stencil : les volumes passent par le chemin long.
#[test]
fn scenes_sans_stencil() {
    check(Choices { without: "stencil early".into(), ..Default::default() }, 15);
}
/// Tout par le chemin long.
#[test]
fn scenes_chemin_long() {
    check(Choices { slow: true, ..Default::default() }, 15);
}
/// Petit tampon de listes : image coupée en bandes.
#[test]
fn scenes_en_bandes() {
    check(Choices { nodes: Some(70_000), ..Default::default() }, 15);
}
/// Direct3D 12 (ni cache de programmes, ni test anticipé).
#[cfg(windows)]
#[test]
fn scenes_dx12() {
    check(Choices { backend: "dx12".into(), ..Default::default() }, 15);
}
