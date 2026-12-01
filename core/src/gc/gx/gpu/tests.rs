//! Essais du dessin par le processeur graphique contre le dessin logiciel : les mêmes commandes (réglages au hasard)
//! sont données aux deux, et l'EFB (couleur et profondeur) est comparé pixel à pixel. Sans processeur graphique, les
//! essais passent sans rien vérifier (ils le disent).
use super::super::*;
use super::Opts;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn n(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn one(&mut self, n: u32) -> bool {
        self.n(n) == 0
    }
    fn of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.n(v.len() as u32) as usize]
    }
}

const RAM: usize = 4 << 20;

/// Les deux dessins, et leurs mémoires (les copies y écrivent).
pub struct Pair {
    soft: Gx,
    sram: Vec<u8>,
    gpu: Gx,
    gram: Vec<u8>,
    buf: Vec<u8>,
    /// Pixels de l'image d'avant (couleur, profondeur) dont les deux dessins différaient déjà.
    ngen: usize,
    nchan: usize,
}

impl Pair {
    fn new(opts: &Opts) -> Option<Pair> {
        let f = match super::Front::new(opts, None) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("essai sans objet : {e}");
                return None;
            }
        };
        let mut soft = Gx::new();
        soft.use_soft();
        let mut gpu = Gx::new();
        gpu.gpu = Some(Box::new(f));
        let mut p = Pair { soft, sram: vec![0; RAM], gpu, gram: vec![0; RAM], buf: Vec::new(), ngen: 0, nchan: 0 };
        p.setup();
        Some(p)
    }
    fn bp(&mut self, a: u32, v: u32) {
        self.buf.push(0x61);
        self.buf.extend((a << 24 | v & 0xFF_FFFF).to_be_bytes());
    }
    fn cp(&mut self, a: u8, v: u32) {
        self.buf.extend([8, a]);
        self.buf.extend(v.to_be_bytes());
    }
    fn xf(&mut self, a: u16, v: &[u32]) {
        self.buf.push(0x10);
        self.buf.extend((v.len() as u16 - 1).to_be_bytes());
        self.buf.extend(a.to_be_bytes());
        v.iter().for_each(|w| self.buf.extend(w.to_be_bytes()));
    }
    fn run(&mut self) {
        let b = std::mem::take(&mut self.buf);
        self.soft.feed(&b);
        self.soft.run(&mut self.sram);
        self.gpu.feed(&b);
        self.gpu.run(&mut self.gram);
    }
    fn setup(&mut self) {
        let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        self.xf(0x101A, &f(&[320.0, -264.0, 16777215.0, 662.0, 606.0, 16777215.0]));
        let id = f(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        self.xf(0, &id);
        self.xf(240, &id);
        self.bp(0x59, 171 << 10 | 171);
        self.bp(0x20, 342 << 12 | 342);
        self.bp(0x21, (342 + 639) << 12 | (342 + 527));
        let t = 60;
        self.cp(0x30, t << 6 | t << 12 | t << 18 | t << 24);
        self.cp(0x40, t | t << 6 | t << 12 | t << 18);
        self.cp(0x70, 1 | 4 << 1 | 5 << 14 | 5 << 18 | 1 << 21 | 4 << 22 | 1 << 30);
        self.cp(0x80, 1 | 4 << 1 | 1 << 9 | 4 << 10 | 1 << 18 | 4 << 19 | 1 << 27 | 4 << 28);
        self.cp(0x90, 1 << 5 | 4 << 6 | 1 << 14 | 4 << 15 | 1 << 23 | 4 << 24);
    }
    /// Canaux de couleur et générateurs de coordonnées (directs).
    fn layout(&mut self, nchan: usize, ngen: usize) {
        self.nchan = nchan;
        self.ngen = ngen;
        self.cp(0x50, 1 << 9 | if nchan > 0 { 1 << 13 } else { 0 } | if nchan > 1 { 1 << 15 } else { 0 });
        self.cp(0x60, (0..ngen).fold(0, |v, i| v | 1 << (2 * i)));
        self.xf(0x1009, &[nchan as u32]);
        self.xf(0x100E, &[1, 1, 1, 1]);
        self.xf(0x103F, &[ngen as u32]);
        for i in 0..ngen as u32 {
            self.xf(0x1040 + i as u16, &[(5 + i) << 7 | 2]);
        }
        self.xf(0x1012, &[0]);
    }
    /// Projection : perspective (w = −z) ou non.
    fn proj(&mut self, persp: bool) {
        // Perspective : z de découpe = −0,5·z − … choisi pour que la profondeur couvre l'intervalle.
        let v = if persp { [1.0f32, 0.0, 1.0, 0.0, -0.001, -1.0].map(f32::to_bits) } else { [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0].map(f32::to_bits) };
        self.xf(0x1020, &v);
        self.xf(0x1026, &[!persp as u32]);
    }
    /// Triangles : (x, y en pixels, profondeur de découpe ou distance, couleurs, coordonnées).
    fn tris(&mut self, v: &[Vert], persp: bool) {
        self.prim(0x90, v, persp);
    }
    fn prim(&mut self, op: u8, v: &[Vert], persp: bool) {
        let mut b = vec![op];
        b.extend((v.len() as u16).to_be_bytes());
        for p in v {
            let (nx, ny) = ((p.x + 342.0 - 662.0) / 320.0, (p.y + 342.0 - 606.0) / -264.0);
            let pos = if persp { [nx * p.z, ny * p.z, -p.z] } else { [nx, ny, p.z] };
            pos.iter().for_each(|x| b.extend(x.to_bits().to_be_bytes()));
            for c in 0..self.nchan {
                b.extend(p.col[c].to_be_bytes());
            }
            for g in 0..self.ngen {
                p.st[g].iter().for_each(|x| b.extend(x.to_bits().to_be_bytes()));
            }
        }
        self.buf.extend(b);
    }
    /// Efface l'EFB (copie vers l'image affichée avec effacement).
    fn wipe(&mut self, color: u32, z: u32, fmt: u32) {
        self.bp(0x40, 0x17);
        self.bp(0x41, 0x18);
        self.bp(0x43, fmt);
        self.bp(0x49, 0);
        self.bp(0x4A, 639 | 527 << 10);
        self.bp(0x4B, 0x20_0000 >> 5);
        self.bp(0x4D, 40);
        self.bp(0x4F, color >> 24 << 8 | color & 255);
        self.bp(0x50, (color >> 16 & 255) | (color >> 8 & 255) << 8);
        self.bp(0x51, z);
        self.bp(0x52, 1 << 11 | 1 << 14);
    }
    /// Écarts : (écart le plus grand de la couleur, par pixel), pixels de profondeur différente, pixels dessinés.
    fn diff(&mut self, d: &mut Diff) {
        let (a, az) = self.soft.dump_efb();
        let (b, bz) = self.gpu.dump_efb();
        for i in 0..a.len() {
            let e = (0..4).map(|j| (a[i] >> (8 * j) & 255).abs_diff(b[i] >> (8 * j) & 255)).max().unwrap();
            d.hist[e as usize] += 1;
            let z = az[i].abs_diff(bz[i]);
            d.z[(z.min(3)) as usize] += 1;
        }
        if d.keep {
            d.last = Some((a, b, az, bz));
        }
    }
}

type Images = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);
struct Diff {
    hist: [u64; 256],
    z: [u64; 4],
    keep: bool,
    last: Option<Images>,
}
impl Diff {
    fn new() -> Diff {
        Diff { hist: [0; 256], z: [0; 4], keep: false, last: None }
    }
    fn add(&mut self, o: &Diff) {
        (0..256).for_each(|i| self.hist[i] += o.hist[i]);
        (0..4).for_each(|i| self.z[i] += o.z[i]);
    }
    fn over(&self, k: usize) -> u64 {
        self.hist[k + 1..].iter().sum()
    }
    fn total(&self) -> u64 {
        self.hist.iter().sum()
    }
    fn max(&self) -> usize {
        (0..256).rev().find(|&i| self.hist[i] != 0).unwrap_or(0)
    }
    fn say(&self, name: &str) {
        let t = self.total() as f64 / 100.0;
        eprintln!("{name} : {} pixels ; différents {:.5} % ; >1 {:.5} % ; >2 {:.5} % ; >4 {:.5} % ; >8 {:.5} % ; >32 {:.5} % ; max {} ; profondeur : écart 1 {:.5} %, 2 {:.5} %, plus {:.5} %", self.total(), self.over(0) as f64 / t, self.over(1) as f64 / t, self.over(2) as f64 / t, self.over(4) as f64 / t, self.over(8) as f64 / t, self.over(32) as f64 / t, self.max(), self.z[1] as f64 / t, self.z[2] as f64 / t, self.z[3] as f64 / t);
    }
}

#[derive(Clone, Copy)]
struct Vert {
    x: f32,
    y: f32,
    z: f32,
    col: [u32; 2],
    st: [[f32; 2]; 8],
}

/// Ce qui est tiré au hasard.
#[derive(Clone, Copy)]
struct Mix {
    /// Couleurs, profondeurs constantes par triangle et texels au centre : aucun arrondi ne peut différer.
    strict: bool,
    ind: bool,
    blend: bool,
    logic: bool,
    fog: bool,
    ztex: bool,
    linear: bool,
    mips: bool,
    persp: bool,
    fmt: Option<u32>,
}

const STRICT: Mix = Mix { strict: true, ind: true, blend: true, logic: true, fog: true, ztex: true, linear: false, mips: true, persp: false, fmt: None };

/// Un réglage au hasard, avec ses textures, dessiné par les deux.
fn scene(p: &mut Pair, r: &mut Rng, m: &Mix) -> String {
    let fmt = m.fmt.unwrap_or_else(|| r.of(&[0, 1, 1, 2]));
    // Fond : effacement, puis dégradés opaques (en mode strict : aplats).
    p.wipe(r.next(), r.of(&[0xFF_FFFF, 0x80_0000]), fmt);
    p.proj(false);
    p.layout(1, 0);
    for (a, v) in [(0, 1 << 4), (0x28, 0), (0xC0, 15 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19), (0xC1, 7 << 13 | 7 << 10 | 7 << 7 | 5 << 4 | 1 << 19), (0xF6, 4), (0xF7, 14), (0xF3, 7 << 16 | 7 << 19), (0x40, 0x17), (0x41, 0x18), (0x42, 0), (0x43, fmt), (0xF1, 0), (0xF5, 0), (0x22, 0x2020)] {
        p.bp(a, v);
    }
    for i in 0..16 {
        p.bp(0x10 + i, 0);
    }
    let grid = |r: &mut Rng, n: u32| r.n(n * 16) as f32 / 16.0;
    let tri = |r: &mut Rng, m: &Mix, w: usize, n: usize| -> Vec<Vert> {
        let (cx, cy) = (grid(r, 700) - 30.0, grid(r, 580) - 30.0);
        let size = r.of(&[20, 90, 300]);
        let z = -((r.n(0xFF_FFF0) + 8) as f32) / 16777215.0;
        let col = [r.next(), r.next()];
        let mut v: Vec<Vert> = (0..n)
            .map(|_| {
                let (x, y) = (cx + grid(r, size) - size as f32 / 2.0, cy + grid(r, size) - size as f32 / 2.0);
                Vert { x, y, z: if m.strict { z } else if m.persp { 0.3 + r.n(64) as f32 / 4.0 } else { -((r.n(0xFF_FFF0) + 8) as f32) / 16777215.0 }, col: if m.strict { col } else { [r.next(), r.next()] }, st: [[0.0; 2]; 8] }
            })
            .collect();
        // Coordonnées : fonction affine de l'écran, au centre des texels en mode strict (un, deux ou quatre texels par pixel).
        for g in 0..w {
            let (k, ox, oy) = (if m.strict { r.of(&[1.0, 1.0, 2.0, 4.0]) } else { 0.3 + r.n(100) as f32 / 40.0 }, r.n(64) as f32, r.n(64) as f32);
            for v in v.iter_mut() {
                v.st[g] = [(((v.x - 9.0 / 16.0) * k + ox + 0.503).floor() + (((v.x - 9.0 / 16.0) * k + ox + 0.503) - ((v.x - 9.0 / 16.0) * k + ox + 0.503).floor())) / 64.0, ((v.y - 9.0 / 16.0) * k + oy + 0.503) / 64.0];
                if !m.strict {
                    v.st[g] = [v.st[g][0] + r.n(16) as f32 / 16.0, v.st[g][1] + r.n(16) as f32 / 16.0];
                }
            }
        }
        v
    };
    let mut base = STRICT;
    base.strict = m.strict;
    for _ in 0..3 {
        let v = tri(r, &base, 0, 3);
        p.tris(&v, false);
    }
    // Réglage essayé.
    let (nchan, ngen) = (r.n(3) as usize, r.n(5) as usize);
    let n = match r.n(4) {
        0 => 1,
        1 => 1 + r.n(3),
        2 => 1 + r.n(6),
        _ => 1 + r.n(16),
    };
    p.layout(nchan, ngen);
    let nind = if m.ind && r.one(2) { 1 + r.n(4) } else { 0 };
    // Faces cachées, profondeur gelée.
    let (cull, freeze) = (if r.one(3) { r.n(4) } else { 0 }, r.one(6) as u32);
    p.bp(0x22, 12 | 24 << 8);
    p.bp(0, ngen as u32 | (nchan as u32) << 4 | (n - 1) << 10 | nind << 16 | cull << 14 | freeze << 19);
    for i in 0..16 {
        p.bp(0x10 + i, if nind > 0 && r.one(2) { (r.n(nind) & 3) | (r.next() & 0x1F_FFFC) } else { 0 });
    }
    for a in 6..15 {
        let v = r.next();
        p.bp(a, v);
    }
    let v = r.next();
    p.bp(0x25, v & 0xFFFF);
    p.bp(0x26, (v >> 16) & 0xFFFF);
    let units: [u32; 8] = std::array::from_fn(|_| r.n(8));
    let mut iref = 0;
    for k in 0..4 {
        iref |= (units[r.n(8) as usize] | r.n(8) << 3) << (6 * k);
    }
    p.bp(0x27, iref);
    for i in 0..8 {
        let mut s = || units[r.n(8) as usize] | r.n(8) << 3 | (!r.one(4) as u32) << 6 | r.of(&[0, 0, 1, 5, 6, 7]) << 7;
        let v = s() | s() << 12;
        p.bp(0x28 + i, v);
    }
    for i in 0..n {
        // Entrées choisies ; arrondis, bornes et comparaisons de temps en temps.
        let (a, b) = (r.next(), r.next());
        let calm = !r.one(3);
        let c = if calm { a & 0xFFFF | 1 << 19 } else { a & 0xFF_FFFF };
        let d = if calm { b & 0xFFF0 | 1 << 19 | b & 0xF } else { b & 0xFF_FFFF };
        p.bp(0xC0 + 2 * i, c);
        p.bp(0xC1 + 2 * i, d);
    }
    for i in 0..8 {
        let v = r.next();
        p.bp(0xF6 + i, v & 0xFF_FFFF);
    }
    for i in 0..8 {
        let v = r.next();
        p.bp(0xE0 + i, if r.one(2) { v & 0x7F_FFFF } else { v | 1 << 23 });
    }
    let always = 7 << 16 | 7 << 19;
    let f3 = r.next();
    p.bp(0xF3, if r.one(2) { f3 & 0xFFFF | always } else { f3 & 0xFF_FFFF });
    // Textures : données au hasard, 64 × 64 (plus petites parfois), tous les formats.
    for i in 0..8u32 {
        let f = r.of(&[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 14]);
        let s = r.of(&[64u32, 64, 32, 16]);
        let at = (i as usize) * 0x1_0000;
        let smooth = r.one(2);
        let c = r.next();
        for k in 0..0x8000 {
            let v = if smooth { (c as usize + k / 7) as u8 } else { r.next() as u8 };
            p.sram[at + k] = v;
            p.gram[at + k] = v;
        }
        let a = |r: u32| if i < 4 { 0x80 + r + i } else { 0xA0 + r + i - 4 };
        let wrap = || 0;
        let _ = wrap;
        let (mag, min) = if m.linear { (r.n(2), r.n(8)) } else { (0, r.n(3)) };
        let min = if m.mips { min } else { min & 4 };
        let w = r.n(3) | r.n(3) << 2;
        let bias = if m.strict || r.one(2) { 0 } else { r.n(64) };
        p.bp(a(0), w | mag << 4 | min << 5 | bias << 9);
        p.bp(a(4), r.of(&[0, 0, 8, 16]) | r.of(&[0, 16, 32, 96]) << 8);
        p.bp(a(8), (s - 1) | (s - 1) << 10 | f << 20);
        p.bp(a(12), 0);
        p.bp(a(16), 0);
        p.bp(a(20), (at >> 5) as u32);
        // Palette : 16384 entrées chargées dans TMEM.
        p.bp(0x64, (0x10_0000 + 0x8000 * i) >> 5);
        p.bp(0x65, (0x200 + i * 0x40) | 1024 << 10);
        p.bp(a(24), (0x200 + i * 0x40) | r.n(3) << 10);
        p.bp(0x30 + 2 * i, 63);
        p.bp(0x31 + 2 * i, 63);
    }
    for k in 0..0x4_0000 {
        let v = (k * 7 + k / 300) as u8;
        p.sram[0x10_0000 + k] = v;
        p.gram[0x10_0000 + k] = v;
    }
    p.bp(0x66, 0);
    // Écriture, profondeur.
    let blend = m.blend && r.one(2);
    let logic = m.logic && !blend && r.one(3);
    let mut c0 = (r.next() & 0xFFF4) | blend as u32 | (logic as u32) << 1;
    if !r.one(4) {
        c0 |= 0x18;
    }
    if !r.one(4) {
        c0 &= !(1 << 11);
    }
    if !m.logic {
        c0 &= !2;
    }
    let c1 = if r.one(4) { 0x100 | r.n(256) } else { 0 };
    p.bp(0x41, c0);
    p.bp(0x42, c1);
    let z = if r.one(4) { r.n(32) } else { r.of(&[0x17, 0x1F, 0x07, 0x16]) };
    p.bp(0x40, z);
    let early = r.n(2);
    p.bp(0x43, fmt | early << 6);
    let mut zt = 0;
    if m.ztex && r.one(5) {
        zt = r.n(4) << 2 | r.n(3);
        let v = r.next();
        p.bp(0xF4, v & 0xFFFF);
    }
    p.bp(0xF5, zt);
    let mut fog = 0;
    if m.fog && r.one(4) {
        fog = r.of(&[2u32, 4, 5, 6, 7]);
        let a = r.of(&[0.3f32, 0.7, 1.1]).to_bits();
        p.bp(0xEE, a >> 12 & 0x7_FFFF);
        p.bp(0xEF, 0x80_0000);
        p.bp(0xF0, 1);
        p.bp(0xF1, r.n(0x100) << 4 | (a >> 12 & 0x7_F800) & 0x3_F800 | (r.n(2)) << 20 | fog << 21);
        let c = r.next();
        p.bp(0xF2, c & 0xFF_FFFF);
        let k = r.n(2);
        p.bp(0xE8, 662 | k << 10);
        for i in 0..5 {
            let v = r.next();
            p.bp(0xE9 + i, v & 0x3FF | (v >> 12 & 0x3FF) << 12);
        }
    }
    p.proj(m.persp);
    for _ in 0..6 {
        // Triangles surtout ; toutes les primitives (lignes et points de largeur entière).
        let op = r.of(&[0x80, 0x90, 0x90, 0x90, 0x98, 0xA0, 0xA8, 0xB0, 0xB8]);
        let k = match op {
            0x80 => 4,
            0x90 => 3,
            0xA8 => 2,
            0xB8 => 1,
            _ => 3 + r.n(5) as usize,
        };
        let v = tri(r, m, ngen, k);
        p.prim(op, &v, m.persp);
    }
    p.proj(false);
    p.run();
    format!("n {n} chan {nchan} gen {ngen} ind {nind} c0 {c0:x} c1 {c1:x} z {z:x} early {early} zt {zt} fog {fog} fmt {fmt} f3 {f3:x}")
}

fn campaign(name: &str, opts: &Opts, seed: u64, count: usize, m: &Mix, mut check: impl FnMut(&Diff, &str)) -> Option<Diff> {
    let mut p = Pair::new(opts)?;
    let mut r = Rng(seed);
    let mut all = Diff::new();
    // Injection de fautes : campagnes écourtées.
    let count = if std::env::var_os("GC_QUICK").is_some() { count / 5 } else { count };
    let only: Option<usize> = std::env::var("GC_ONLY").ok().filter(|_| std::env::var("GC_NAME").map_or(true, |n| name.contains(&n))).and_then(|v| v.parse().ok());
    for i in 0..count {
        let s = scene(&mut p, &mut r, m);
        let mut d = Diff::new();
        d.keep = only == Some(i);
        p.diff(&mut d);
        if let Some((a, b, az, bz)) = &d.last {
            let g = &p.soft.bp;
            eprintln!("C0.. {:x?}
F6.. {:x?} 28.. {:x?} E0 {:x?} {:x?} gen {:x} tex {:x?} {:x?} {:x?} tlut {:x?}", &g[0xC0..0xE0], &g[0xF6..0xFE], &g[0x28..0x30], p.soft.tev_color, p.soft.tev_konst, g[0], &g[0x80..0x98], &g[0xA0..0xB8], &g[0x10..0x28], &g[0x98..0x9C]);
            for (n, v) in [("a", a), ("b", b), ("az", az), ("bz", bz)] {
                let mut o = format!("P6 640 528 255{}", 10u8 as char).into_bytes();
                o.extend(v.iter().flat_map(|c| [*c as u8, (*c >> 8) as u8, (*c >> 16) as u8]));
                let _ = std::fs::write(format!("{}/{n}.ppm", std::env::var("GC_OUT").unwrap_or(".".into())), o);
            }
        }
        check(&d, &format!("{i} : {s}"));
        all.add(&d);
    }
    all.say(name);
    Some(all)
}

const EXACT: Opts = Opts { backend: super::Api::Auto, exact_tex: true, exact_blend: true, mode: 1, no_dual: false, no_early: false, ram: false };

fn worst(v: &mut Vec<(u64, String)>, d: &Diff, by: usize, s: &str) {
    if d.over(by) > 0 || d.z[1] + d.z[2] + d.z[3] > 0 {
        v.push((d.over(by) + d.z[1] + d.z[2] + d.z[3], format!("{} pixels (max {}), z {:?} ; {s}", d.over(by), d.max(), &d.z[1..])));
        v.sort_by_key(|x| std::cmp::Reverse(x.0));
        v.truncate(12);
    }
}

/// Écarts permis : pixels de couleur différente (plus de `by`) et de profondeur différente, par million.
fn run(name: &str, opts: &Opts, seed: u64, count: usize, m: &Mix, by: usize, color: f64, depth: f64) -> bool {
    let mut bad = Vec::new();
    let Some(d) = campaign(name, opts, seed, count, m, |d, s| worst(&mut bad, d, by, s)) else { return false };
    bad.iter().take(6).for_each(|b| eprintln!("  {}", b.1));
    let t = d.total() as f64 / 1e6;
    // Campagne écourtée : un seul réglage pèse plus lourd.
    let t = if std::env::var_os("GC_QUICK").is_some() { t * 6.0 } else { t };
    let (c, z) = (d.over(by) as f64 / t, d.z[if m.strict { 1 } else { 2 }..].iter().sum::<u64>() as f64 / t);
    assert!(c <= color && z <= depth, "{name} : {c:.3} et {z:.3} pixels par million (permis : {color} et {depth})");
    true
}

/// Aplats, texels au centre : combineurs, comparaisons, indirect, brouillard, test d'alpha, mélange et opérations
/// logiques calculés par le programme, textures de tous les formats et niveaux : aucun écart.
#[test]
fn strict() {
    run("strict, indirect", &EXACT, 0x1234_5678_9ABC, 600, &Mix { mips: false, fog: false, ..STRICT }, 0, 0.0, 0.0);
    run("strict, niveaux", &EXACT, 0x1234_5678_9ABC, 600, &Mix { ind: false, fog: false, ..STRICT }, 0, 0.0, 0.0);
    // Coordonnées indirectes et niveaux : le logiciel lit zéro dans les pixels voisins hors du triangle, dont dépend le
    // niveau ; écarts au bord des triangles seulement. Brouillard : exponentielle du matériel, écart d'un niveau sur de rares pixels.
    run("strict, les deux", &EXACT, 0x1234_5678_9ABC, 300, &STRICT, 0, 5.0, 1.0);
}

/// De même avec le programme général.
#[test]
fn strict_general() {
    let o = Opts { mode: 2, ..EXACT };
    run("strict, indirect, programme général", &o, 0x1234_5678_9ABC, 300, &Mix { mips: false, fog: false, ..STRICT }, 0, 0.0, 0.0);
    run("strict, niveaux, programme général", &o, 0x1234_5678_9ABC, 300, &Mix { ind: false, fog: false, ..STRICT }, 0, 0.0, 0.0);
}

/// De même sans les capacités facultatives (deux sources de mélange, test de profondeur forcé), mélange matériel : la
/// profondeur des pixels rejetés par un test d'alpha tardif n'est alors pas écrite.
#[test]
fn strict_sans_capacites() {
    let m = Mix { mips: false, ..STRICT };
    run("strict, sans capacités facultatives", &Opts { no_dual: true, no_early: true, exact_blend: false, ..EXACT }, 0x777, 300, &m, 40, 0.0, 2000.0);
    let o = Opts { no_dual: true, exact_blend: false, ..EXACT };
    run("strict, sans deux sources de mélange", &o, 0x778, 300, &Mix { fmt: Some(0), ..m }, 8, 0.0, 0.0);
    run("strict, sans deux sources de mélange, RGBA6", &o, 0x779, 300, &Mix { fmt: Some(1), ..m }, 24, 0.0, 0.0);
}

/// Mélange fait par le matériel (8 bits par composante, arrondi au plus proche ; le logiciel tronque, et au format de
/// l'EFB) : l'écart grandit avec le nombre de mélanges superposés (jusqu'à une dizaine ici).
#[test]
fn melange_materiel() {
    for (f, n, by) in [(0, "RGB8", 8), (1, "RGBA6", 24), (2, "RGB565", 40)] {
        let m = Mix { fmt: Some(f), logic: false, mips: false, ..STRICT };
        run(&format!("mélange matériel {n}"), &Opts { exact_blend: false, ..EXACT }, 0x4242 + f as u64, 200, &m, by, 0.0, 0.5);
    }
}

/// Dégradés, coordonnées et profondeurs quelconques, perspective : interpolation du matériel. Filtrage calculé.
/// Profondeur : écart d'une unité (sur 2^24) permis.
#[test]
fn quelconque() {
    let m = Mix { strict: false, linear: true, ..STRICT };
    run("quelconque", &EXACT, 0x9999, 250, &m, 0, 100.0, 3000.0);
    run("quelconque, perspective", &EXACT, 0x5555, 250, &Mix { persp: true, ..m }, 0, 100.0, 3000.0);
}

/// Réglages de l'application : filtrage et mélange du matériel, programme général pendant les compilations.
#[test]
fn ordinaire() {
    let m = Mix { strict: false, linear: true, persp: true, ..STRICT };
    run("ordinaire", &Opts::default(), 0xABCDE, 250, &m, 8, 400.0, 3000.0);
}

/// Direct3D 12 (repli de Windows).
#[test]
#[cfg(windows)]
fn strict_dx12() {
    run("strict, Direct3D 12", &Opts { backend: super::Api::Dx12, ..EXACT }, 0x1234_5678_9ABC, 60, &Mix { mips: false, ..STRICT }, 0, 0.0, 4000.0);
}

/// Copies de l'EFB vers une texture : écrites en mémoire vive, octet pour octet ; employées comme texture, pixel pour
/// pixel. Tous les formats, entières et réduites de moitié, couleur et profondeur.
#[test]
fn copies() {
    let Some(mut p) = Pair::new(&EXACT) else { return };
    let mut r = Rng(0xC0C0);
    let (mut bytes, mut drawn) = (0usize, Diff::new());
    for i in 0..240u32 {
        let pf = r.of(&[0, 1, 1, 2, 3]);
        let m = Mix { fmt: Some(pf), fog: false, ind: false, ..STRICT };
        scene(&mut p, &mut r, &m);
        let mut d = Diff::new();
        p.diff(&mut d);
        if d.over(0) > 0 || d.z[1..].iter().any(|&x| x > 0) {
            continue;
        }
        let f = i % 16;
        let half = r.n(2);
        let (w, h) = (8 * (1 + r.n(20)), 8 * (1 + r.n(20)));
        let (w, h) = if r.one(4) { (w - r.n(7), h - r.n(7)) } else { (w, h) };
        let (x, y) = (r.n(400) & !1, r.n(300) & !1);
        let at = 0x30_0000u32;
        let (bw, bh, n) = match f {
            0 => (8, 8, 32),
            1 | 2 | 7 | 8 | 9 | 10 => (8, 4, 32),
            6 => (4, 4, 64),
            _ => (4, 4, 32),
        };
        let row = w.div_ceil(bw) * n;
        let k = 1 + half;
        p.bp(0x43, pf);
        p.bp(0x49, x | y << 10);
        p.bp(0x4A, (w * k - 1) | (h * k - 1) << 10);
        p.bp(0x4B, at >> 5);
        p.bp(0x4D, row / 32);
        let intensity = r.n(2);
        p.bp(0x52, (f & 7) << 4 | f & 8 | half << 9 | intensity << 15);
        p.run();
        // Comme texture (une fois sur deux, sans passer par la mémoire vive) ; parfois relue dans un autre format.
        let tf = match f {
            0 => 0,
            1 | 7..=10 => 1,
            2 => 2,
            4..=6 => f,
            _ => 3,
        };
        let tf = match tf {
            1 if i % 3 == 0 => 2,
            2 if i % 3 == 0 => 1,
            3 | 4 if i % 3 == 0 => tf + 1,
            5 if i % 3 == 0 => 3,
            f => f,
        };
        let what = format!("format {f} {w}×{h} moitié {half} lum {intensity} efb {pf}");
        // Le processeur remplace parfois la copie (par d'autres octets, ou ceux d'avant) : c'est eux qu'il faut voir.
        let over = i % 5 == 4;
        if over {
            let len = (h.div_ceil(bh) * row) as usize;
            let keep = i % 2 == 0;
            for k in 0..len {
                let v = if keep { (k * 3) as u8 } else { r.next() as u8 };
                p.sram[at as usize + k] = v;
                p.gram[at as usize + k] = v;
            }
            p.bp(0x66, 0);
            p.run();
        }
        if i & 16 == 0 {
            p.proj(false);
            p.layout(1, 1);
            for (a, v) in [(0u32, 1 | 1 << 4), (0x28, 1 << 6), (0xC0, 15 << 12 | 15 << 8 | 15 << 4 | 8 | 1 << 19), (0xC1, 7 << 13 | 7 << 10 | 7 << 7 | 4 << 4 | 1 << 19 | 1 << 2), (0xF6, 4), (0xF7, 14), (0xF8, 4), (0xF9, 14), (0xF3, 7 << 16 | 7 << 19), (0x40, 0), (0x41, 0x18), (0x42, 0), (0x43, 0), (0xF1, 0), (0xF5, 0), (0x80, 0), (0x84, 0), (0x88, (w - 1) | (h - 1) << 10 | tf << 20), (0x94, at >> 5), (0x30, 63), (0x31, 63), (0x66, 0)] {
                p.bp(a, v);
            }
            let v = |x: f32, y: f32| Vert { x, y, z: -0.5, col: [0; 2], st: [[(x + 0.4) / 64.0, (y + 0.4) / 64.0]; 8] };
            p.tris(&[v(0.0, 0.0), v(w as f32, 0.0), v(w as f32, h as f32), v(0.0, 0.0), v(w as f32, h as f32), v(0.0, h as f32)], false);
            p.run();
            let mut d = Diff::new();
            p.diff(&mut d);
            assert_eq!(d.over(0), 0, "dessin {i} {what}");
            assert!(p.gpu.gpu.as_ref().unwrap().stats.ram_writes as usize <= bytes + i as usize, "{what}");
            drawn.add(&d);
        }
        let n = (h.div_ceil(bh) * row) as usize;
        p.gpu.need_ram(at as usize, n, &mut p.gram);
        let a = at as usize;
        assert!(p.sram[a..a + n] == p.gram[a..a + n], "octets {i} {what}");
        bytes += 1;
    }
    // EFB entier copié puis effacé (couleur et profondeur) : rien de ce qui est copié n'est perdu avant.
    for i in 0..12u32 {
        let pf = r.of(&[1, 3]);
        scene(&mut p, &mut r, &Mix { fmt: Some(pf), fog: false, ind: false, ..STRICT });
        // Pas de relecture avant : les dessins doivent encore attendre leur passe quand la copie est demandée.
        let at = 0x30_0000u32;
        for (a, v) in [(0x43u32, pf), (0x40, 0x17), (0x41, 0x18), (0x49, 0), (0x4A, 639 | 527 << 10), (0x4B, at >> 5), (0x4D, 160 * 32 / 32), (0x4F, 0x1234), (0x50, 0x5678), (0x51, 0x12_3456), (0x52, 4 << 4 | 1 << 11)] {
            p.bp(a, v);
        }
        p.run();
        let n = 132 * 160 * 32;
        p.gpu.need_ram(at as usize, n, &mut p.gram);
        let a = at as usize;
        assert!(p.sram[a..a + n] == p.gram[a..a + n], "EFB entier {i} efb {pf}");
        let mut d = Diff::new();
        p.diff(&mut d);
        assert_eq!((d.over(0), d.z[1..].iter().sum::<u64>()), (0, 0), "effacement {i}");
    }
    drawn.say("copies employées comme textures");
    eprintln!("{bytes} copies écrites en mémoire vive, identiques");
    assert!(bytes > 100);
}

/// Copies vers l'image affichée : filtre vertical, gamma, échelle ; image composée contre la conversion logicielle.
#[test]
fn image_affichee() {
    let Some(mut p) = Pair::new(&EXACT) else { return };
    let mut r = Rng(0xF00D);
    let mut hist = [0u64; 256];
    for i in 0..60 {
        let pf = r.of(&[0, 1, 2]);
        scene(&mut p, &mut r, &Mix { fmt: Some(pf), ..STRICT });
        let mut d = Diff::new();
        p.diff(&mut d);
        if d.over(0) > 0 {
            continue;
        }
        let (w, h) = (r.of(&[640u32, 608, 320]), r.of(&[480u32, 448, 240]));
        let (x, y) = (r.n((640 - w) / 2 + 1) * 2, r.n(528 - h + 1));
        let filt = r.of(&[[0u32, 0, 21, 22, 21, 0, 0], [8, 8, 10, 12, 10, 8, 8], [4, 4, 16, 16, 16, 4, 4]]);
        p.bp(0x53, filt[0] | filt[1] << 6 | filt[2] << 12 | filt[3] << 18);
        p.bp(0x54, filt[4] | filt[5] << 6 | filt[6] << 12);
        let scale = r.one(3);
        p.bp(0x4E, if scale { 213 } else { 256 });
        p.bp(0x49, x | y << 10);
        p.bp(0x4A, (w - 1) | (h - 1) << 10);
        p.bp(0x4B, 0x20_0000 >> 5);
        p.bp(0x4D, 40);
        let gamma = r.n(3);
        p.bp(0x52, r.n(4) | gamma << 7 | (scale as u32) << 10 | 1 << 14);
        p.run();
        let lines = p.soft.xfb.unwrap().2;
        assert_eq!(p.soft.xfb, p.gpu.xfb);
        let s = super::Scan { top: 0x20_0000, bottom: 0, stride: 1280, interlaced: false, double: false, x0: 0, y0: 0, w, shown: lines, width: 640, height: 576 };
        let mut f = Vec::new();
        let g = p.gpu.gpu.as_mut().unwrap();
        g.present(Some(&s), &p.gram, 640, 576, &mut f, |_| panic!("image pas trouvée"));
        for y in 0..lines as usize {
            for x in 0..w as usize {
                let o = 0x20_0000 + 1280 * y + (x & !1) * 2;
                let b = &p.sram[o..o + 4];
                let (u, v) = (b[1] as i32 - 128, b[3] as i32 - 128);
                let c = (b[2 * (x & 1)] as i32 - 16) * 76310;
                let cl = |v: i32| (v >> 16).clamp(0, 255) as u32;
                let want = [cl(c + 104635 * v + 32768), cl(c - 25690 * u - 53294 * v + 32768), cl(c + 132278 * u + 32768)];
                let got = f[y * 640 + x];
                let e = (0..3).map(|j| want[j].abs_diff(got >> (8 * j) & 255)).max().unwrap();
                hist[e as usize] += 1;
                assert!(e <= if gamma == 0 { 0 } else { 4 }, "image {i} ({x}, {y}) {want:?} {got:x} gamma {gamma}");
            }
        }
    }
    eprintln!("image affichée : {} pixels, {} différents (gamma)", hist.iter().sum::<u64>(), hist[1..].iter().sum::<u64>());
}

/// Image montrée et copies relues pendant que des dessins attendent : rien n'en est perdu.
#[test]
fn affichage_pendant_le_dessin() {
    let Some(mut p) = Pair::new(&EXACT) else { return };
    let mut r = Rng(0x51DE);
    let m = Mix { fmt: Some(1), fog: false, mips: false, ..STRICT };
    let s = super::Scan { top: 0x20_0000, bottom: 0, stride: 1280, interlaced: false, double: false, x0: 0, y0: 0, w: 640, shown: 480, width: 640, height: 480 };
    let mut d = Diff::new();
    for i in 0..60 {
        scene(&mut p, &mut r, &m);
        p.bp(0x41, 0x18);
        p.bp(0x40, 0);
        for j in 0..6 {
            let z = -0.3;
            let (a, b) = (r.next(), r.next());
            let v: Vec<Vert> = (0..3).map(|_| Vert { x: r.n(640) as f32, y: r.n(480) as f32, z, col: [a, b], st: [[0.25; 2]; 8] }).collect();
            p.tris(&v, false);
            p.run();
            if j % 3 == i % 3 {
                let mut f = Vec::new();
                p.gpu.gpu.as_mut().unwrap().present(Some(&s), &p.gram, 640, 480, &mut f, |_| ());
            }
        }
        p.diff(&mut d);
    }
    d.say("image montrée pendant le dessin");
    assert_eq!((d.over(0), d.z[1..].iter().sum::<u64>()), (0, 0));
}

/// Lectures et écritures du processeur dans l'EFB, mêlées aux dessins.
#[test]
fn processeur() {
    let Some(mut p) = Pair::new(&EXACT) else { return };
    let mut r = Rng(0xBEEF);
    let mut n = 0;
    for _ in 0..40 {
        scene(&mut p, &mut r, &Mix { fmt: Some(1), fog: false, ind: false, ..STRICT });
        for _ in 0..60 {
            let (x, y, z, v) = (r.n(640), r.n(528), r.one(2), r.next());
            match r.n(3) {
                0 => {
                    p.soft.poke(x, y, z, v);
                    p.gpu.poke(x, y, z, v);
                }
                _ => {
                    let (a, b) = (p.soft.peek(x, y, z, &mut []), p.gpu.peek(x, y, z, &mut []));
                    n += (a != b) as u32;
                }
            }
        }
        let mut d = Diff::new();
        p.diff(&mut d);
        n += (d.over(0) > 300) as u32;
    }
    assert!(n <= 1, "{n} écarts");
}

/// Boîte englobante : d'abord le rectangle des triangles (au moins aussi grand), puis celle des pixels écrits.
#[test]
fn boite_englobante() {
    let Some(mut p) = Pair::new(&EXACT) else { return };
    if !p.gpu.gpu.as_ref().unwrap().gpu.caps.bbox {
        return;
    }
    let mut r = Rng(0xB0B0);
    for i in 0..60 {
        // Un seul dessin à la fois ; sans test d'alpha tardif ni profondeur tirée d'une texture, la boîte est exacte.
        p.wipe(0, 0xFF_FFFF, 1);
        // Dessins 40, 43, … : lecture sans remise à zéro depuis la précédente (la première seule peut être trop large).
        if i < 40 || i % 3 != 1 {
            p.bp(0x55, 0x3FF);
            p.bp(0x56, 0x3FF);
        }
        p.proj(false);
        p.layout(1, 0);
        for (a, v) in [(0u32, 1 << 4), (0x28, 0), (0xC0, 15 << 12 | 15 << 8 | 15 << 4 | 10 | 1 << 19), (0xC1, 7 << 13 | 7 << 10 | 7 << 7 | 5 << 4 | 1 << 19), (0xF6, 4), (0xF7, 14), (0xF3, 0x80 | 4 << 16 | 7 << 19), (0x40, 0x17), (0x41, 0x18), (0x42, 0), (0x43, 1), (0xF1, 0), (0xF5, 0)] {
            p.bp(a, v);
        }
        let always = r.one(2);
        p.bp(0xF3, if always { 7 << 16 | 7 << 19 } else { 0x80 | 4 << 16 | 7 << 19 });
        let z = -(r.n(1000) as f32) / 1000.0;
        let a = r.next();
        let v: Vec<Vert> = (0..3).map(|_| Vert { x: r.n(640) as f32, y: r.n(528) as f32, z, col: [a, a], st: [[0.0; 2]; 8] }).collect();
        p.tris(&v, false);
        p.run();
        let (a, b): (Vec<u16>, Vec<u16>) = ((0..4).map(|i| p.soft.bbox(i)).collect(), (0..4).map(|i| p.gpu.bbox(i)).collect());
        if i == 0 || i == 40 {
            assert!(b[0] <= a[0] && b[1] >= a[1] && b[2] <= a[2] && b[3] >= a[3], "{a:?} {b:?}");
        } else {
            assert_eq!(a, b, "dessin {i}");
        }
    }
}

/// Résolution interne : l'image relue aux pixels natifs reste celle du dessin logiciel, sauf aux bords des triangles.
#[test]
fn resolution_interne() {
    for k in [2, 4] {
        let Some(mut p) = Pair::new(&EXACT) else { return };
        p.gpu.gpu.as_mut().unwrap().set_scale(k);
        let mut r = Rng(0x1E5);
        let mut all = Diff::new();
        let m = Mix { ind: false, mips: false, ztex: false, logic: false, ..STRICT };
        for _ in 0..80 {
            scene(&mut p, &mut r, &m);
            let mut d = Diff::new();
            p.diff(&mut d);
            all.add(&d);
        }
        all.say(&format!("×{k}"));
        // Bords, et texels (choisis au centre des pixels natifs, pas des pixels fins).
        assert!(all.over(8) * 20 < all.total());
        // Retour à la résolution native : de nouveau identique.
        p.gpu.gpu.as_mut().unwrap().set_scale(1);
        let mut back = Diff::new();
        for _ in 0..40 {
            scene(&mut p, &mut r, &m);
            p.diff(&mut back);
        }
        back.say(&format!("×{k} puis ×1"));
        assert!(back.over(0) * 1_000_000 <= back.total());
    }
}
