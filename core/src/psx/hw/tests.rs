//! Essais : scènes tirées au hasard, dessinées par raster.rs et par le processeur graphique, puis VRAM
//! comparées en entier. Tolérance : aucune, pour toutes les familles (le nuanceur calcule en entiers, comme
//! raster.rs) ; en résolution interne 2 à 4, c'est le pixel fin (0, 0) de chaque pixel qui est comparé, lui
//! aussi sans tolérance. Sans processeur graphique, les essais sont passés (message).

use super::super::gpu::Gpu;
use super::super::raster::Raster;
use super::super::tests::Rng;
use super::GpuRaster;

#[derive(Clone)]
enum Step {
    Cmd(Vec<u32>),
    Data(Vec<u32>),
    Skip(i32),
}

/// Famille de scènes : poids des commandes et libertés.
#[derive(Clone, Copy, Default)]
struct Fam {
    poly: u32,
    rect: u32,
    line: u32,
    fill: u32,
    copy: u32,
    upload: u32,
    tex: bool,
    shade: bool,
    semi: bool,
    mask: bool,
    window: bool,
    /// Coordonnées extrêmes, pages et palettes n'importe où (y compris dans la zone dessinée), entrelacé.
    wild: bool,
}

struct Rig {
    soft: Raster,
    state: Raster,
    g: Box<GpuRaster>,
}

impl Rig {
    fn new(name: &str, k: u32, seed: u64) -> Option<Rig> {
        let g = match GpuRaster::new(None) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("{name} : essai passé ({e})");
                return None;
            }
        };
        let mut rig = Rig { soft: Raster::new(), state: Raster::new(), g };
        rig.g.set_scale(&mut rig.state, k);
        assert_eq!(rig.g.k, k, "résolution interne {k} refusée");
        // VRAM de départ : bruit (avec des pixels nuls, transparents une fois pris comme texture).
        let mut r = Rng(seed ^ 0x5EED);
        let noise: Vec<u32> = (0..512 * 512)
            .map(|_| {
                let v = r.next() ^ r.next() << 16;
                match r.below(8) {
                    0 => v & 0xFFFF_0000,
                    1 => v & 0xFFFF,
                    _ => v,
                }
            })
            .collect();
        rig.run(&[Step::Cmd(vec![0xA000_0000, 0, 0]), Step::Data(noise)]);
        Some(rig)
    }

    fn run(&mut self, steps: &[Step]) {
        for s in steps {
            match s {
                Step::Cmd(w) => {
                    self.soft.exec(w);
                    self.g.exec(&mut self.state, w);
                }
                Step::Data(d) => {
                    self.soft.upload(d);
                    self.g.upload(&mut self.state, d);
                }
                Step::Skip(v) => {
                    self.soft.skip = *v;
                    self.state.skip = *v;
                }
            }
        }
    }

    /// Pixels différents (place, logiciel, processeur graphique).
    fn diff(&mut self) -> Vec<(usize, u16, u16)> {
        self.g.download(&mut self.state, 0, 0, 1024, 512);
        self.soft.vram.iter().zip(&self.state.vram).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (a, b))| (i, *a, *b)).collect()
    }
}

fn xy(r: &mut Rng, f: &Fam, clip: (i32, i32, i32, i32)) -> u32 {
    let (x, y) = if f.wild && r.below(12) == 0 {
        (r.below(2048) as i32 - 1024, r.below(2048) as i32 - 1024)
    } else {
        (clip.0 - 24 + r.below((clip.2 - clip.0 + 48).max(1) as u32) as i32, clip.1 - 24 + r.below((clip.3 - clip.1 + 48).max(1) as u32) as i32)
    };
    // Bits au-dessus des 11 utiles : ignorés par la console.
    let junk = if r.below(4) == 0 { r.next() & 0xF800_F800 } else { 0 };
    (x as u32 & 0x7FF) | (y as u32 & 0x7FF) << 16 | junk
}

fn page(r: &mut Rng, f: &Fam) -> u32 {
    // Page hors de la zone dessinée (x ≥ 512), sauf scènes libres.
    let px = if f.wild { r.below(16) } else { 8 + r.below(8) };
    px | r.below(2) << 4 | r.below(4) << 5 | r.below(3) << 7 | (r.below(2) << 9) | (r.below(2) << 11)
}

fn clut(r: &mut Rng, f: &Fam) -> u32 {
    let cx = if f.wild { r.below(64) } else { 32 + r.below(32) };
    cx | r.below(512) << 6
}

fn color(r: &mut Rng) -> u32 {
    match r.below(6) {
        0 => 0x80_8080,
        1 => [0, 0xFF_FFFF, 0x80, 0xFF_0000][r.below(4) as usize],
        _ => r.next() & 0xFF_FFFF,
    }
}

/// Scène : réglages, puis commandes selon les poids de la famille.
fn scene(r: &mut Rng, f: &Fam) -> Vec<Step> {
    let mut s = Vec::new();
    let settings = |r: &mut Rng, s: &mut Vec<Step>| {
        let (x0, y0) = (r.below(96) as i32, r.below(64) as i32);
        let clip = (x0, y0, x0 + 16 + r.below(400) as i32, y0 + 16 + r.below(300) as i32);
        let mut c = clip;
        if f.wild && r.below(8) == 0 {
            c = (r.below(1024) as i32, r.below(512) as i32, r.below(1024) as i32, r.below(512) as i32);
        }
        let e1 = page(r, f) | if f.wild { r.below(4) << 12 } else { 0 };
        s.push(Step::Cmd(vec![0xE100_0000 | e1]));
        let win = if f.window && r.below(2) == 0 { r.next() & 0xF_FFFF } else { 0 };
        s.push(Step::Cmd(vec![0xE200_0000 | win]));
        s.push(Step::Cmd(vec![0xE300_0000 | c.0 as u32 | (c.1 as u32) << 10]));
        s.push(Step::Cmd(vec![0xE400_0000 | c.2 as u32 | (c.3 as u32) << 10]));
        let off = match r.below(if f.wild { 4 } else { 3 }) {
            0 => (0, 0),
            1 | 2 => (r.below(32) as i32 - 8, r.below(32) as i32 - 8),
            _ => (r.below(2048) as i32 - 1024, r.below(2048) as i32 - 1024),
        };
        s.push(Step::Cmd(vec![0xE500_0000 | (off.0 as u32 & 0x7FF) | (off.1 as u32 & 0x7FF) << 11]));
        let m = if f.mask { r.below(4) } else { 0 };
        s.push(Step::Cmd(vec![0xE600_0000 | m]));
        if f.wild {
            s.push(Step::Skip(if r.below(4) == 0 { r.below(2) as i32 } else { -1 }));
        }
        clip
    };
    let mut clip = settings(r, &mut s);
    let total = f.poly + f.rect + f.line + f.fill + f.copy + f.upload;
    for _ in 0..30 + r.below(120) {
        if r.below(24) == 0 {
            clip = settings(r, &mut s);
        }
        let semi = f.semi && r.below(2) == 0;
        let tex = f.tex && r.below(4) != 0;
        let mut pick = r.below(total);
        let mut is = |n: u32| {
            let hit = pick < n;
            pick = pick.wrapping_sub(n);
            hit
        };
        if is(f.poly) {
            let quad = r.below(2) == 0;
            let shade = f.shade && r.below(2) == 0;
            let raw = tex && r.below(4) == 0;
            let op = 0x20 | (quad as u32) << 3 | (shade as u32) << 4 | (tex as u32) << 2 | (semi as u32) << 1 | raw as u32;
            let mut w = vec![op << 24 | color(r)];
            // Texture : coordonnées proches (triangles lisibles) ou quelconques.
            let (u0, v0, span) = (r.below(256), r.below(256), if r.below(3) == 0 { 256 } else { 48 });
            let (cl, pg) = (clut(r, f), page(r, f));
            for k in 0..if quad { 4 } else { 3 } {
                if shade && k > 0 {
                    w.push(color(r) | r.below(256) << 24);
                }
                w.push(xy(r, f, clip));
                if tex {
                    let (u, v) = ((u0 + r.below(span)) & 255, (v0 + r.below(span)) & 255);
                    w.push(u | v << 8 | [cl, pg, r.next() & 0xFFFF, r.next() & 0xFFFF][k] << 16);
                }
            }
            s.push(Step::Cmd(w));
        } else if is(f.rect) {
            let size = r.below(4);
            let raw = tex && r.below(3) == 0;
            let op = 0x60 | size << 3 | (tex as u32) << 2 | (semi as u32) << 1 | raw as u32;
            let mut w = vec![op << 24 | color(r), xy(r, f, clip)];
            if tex {
                w.push(r.below(256) | r.below(256) << 8 | clut(r, f) << 16);
            }
            if size == 0 {
                let (ww, h) = if f.wild && r.below(10) == 0 { (r.below(1024), r.below(512)) } else { (r.below(80), r.below(60)) };
                w.push(ww | h << 16);
            }
            s.push(Step::Cmd(w));
        } else if is(f.line) {
            let shade = f.shade && r.below(2) == 0;
            let op = 0x40 | (shade as u32) << 4 | (semi as u32) << 1;
            let mut w = vec![op << 24 | color(r), xy(r, f, clip)];
            for _ in 0..1 + r.below(4) {
                if shade {
                    w.push(color(r));
                }
                // Souvent près du point précédent (lignes courtes, horizontales, verticales, diagonales).
                let p = match r.below(4) {
                    0 => xy(r, f, clip),
                    k => {
                        let last = w[w.len() - 1 - shade as usize];
                        let (dx, dy) = (r.below(41) as i32 - 20, r.below(41) as i32 - 20);
                        let (dx, dy) = [(dx, dy), (dx, 0), (0, dy), (dx, dx)][(k as usize + r.below(2) as usize) % 4];
                        ((last as i32 + dx) as u32 & 0x7FF) | (((last >> 16) as i32 + dy) as u32 & 0x7FF) << 16
                    }
                };
                w.push(p);
            }
            s.push(Step::Cmd(w));
        } else if is(f.fill) {
            let (x, y) = (r.below(1024), r.below(512));
            let (ww, h) = if r.below(8) == 0 { (r.below(1024), r.below(512)) } else { (r.below(200), r.below(120)) };
            s.push(Step::Cmd(vec![0x0200_0000 | color(r), x | y << 16, ww | h << 16]));
        } else if is(f.copy) {
            let (ww, h) = if r.below(10) == 0 { (r.below(1025), r.below(513)) } else { (1 + r.below(150), 1 + r.below(90)) };
            let src = (r.below(1024), r.below(512));
            // Destination quelconque, ou proche de la source (recouvrement : ordre de recopie de la console).
            let dst = if r.below(8) == 0 {
                src
            } else if r.below(4) == 0 { ((src.0 + r.below(60)).wrapping_sub(30) & 1023, (src.1 + r.below(40)).wrapping_sub(20) & 511) } else { (r.below(1024), r.below(512)) };
            s.push(Step::Cmd(vec![0x8000_0000, src.0 | src.1 << 16, dst.0 | dst.1 << 16, ww | h << 16]));
        } else {
            let (ww, h) = (1 + r.below(70), 1 + r.below(40));
            let at = if r.below(8) == 0 { (1000 + r.below(24), 500 + r.below(12)) } else { (r.below(1024), r.below(512)) };
            s.push(Step::Cmd(vec![0xA000_0000, at.0 | at.1 << 16, ww | h << 16]));
            let words = (ww * h).div_ceil(2);
            let data: Vec<u32> = (0..words).map(|_| r.next() ^ r.next() << 16).collect();
            // Données en un ou plusieurs morceaux, parfois coupées par une autre commande de dessin.
            if r.below(2) == 0 {
                s.push(Step::Data(data));
            } else {
                let cut = r.below(words + 1) as usize;
                s.push(Step::Data(data[..cut].to_vec()));
                if r.below(2) == 0 {
                    s.push(Step::Cmd(vec![0x6000_0000 | color(r), xy(r, f, clip), 20 | 20 << 16]));
                }
                s.push(Step::Data(data[cut..].to_vec()));
            }
        }
    }
    s
}

/// `count` scènes de la famille en résolution interne `k` ; rend le nombre de pixels différents (None sans
/// processeur graphique).
fn campaign(name: &str, f: &Fam, k: u32, seed: u64, count: usize) -> Option<usize> {
    let mut rig = Rig::new(name, k, seed)?;
    assert!(rig.diff().is_empty(), "{name} : VRAM de départ différente");
    let mut r = Rng(seed);
    let mut bad = 0;
    let mut shown = 0;
    for i in 0..count {
        let steps = scene(&mut r, f);
        let before = (rig.soft.clone(), rig.state.clone());
        rig.run(&steps);
        let d = rig.diff();
        if d.is_empty() {
            continue;
        }
        bad += d.len();
        if shown < 3 {
            shown += 1;
            eprintln!("{name} (×{k}) scène {i} : {} pixels différents", d.len());
            for (at, a, b) in d.iter().take(4) {
                eprintln!("    ({}, {}) : logiciel {a:04x}, processeur graphique {b:04x}", at & 1023, at >> 10);
            }
            // Première commande fautive : scène rejouée pas à pas depuis l'état d'avant.
            rig.soft = before.0.clone();
            rig.state = before.1.clone();
            rig.g.load(&before.0.vram);
            for (n, s) in steps.iter().enumerate() {
                rig.run(std::slice::from_ref(s));
                let d = rig.diff();
                if !d.is_empty() {
                    let st = &rig.soft;
                    eprintln!("    commande {n} : page {:04x}, découpe {:?}, décalage {:?}, entrelacé {}", st.page, st.clip, st.off, st.skip);
                    match s {
                        Step::Cmd(w) => eprintln!("    {}", w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ")),
                        Step::Data(d) => eprintln!("    données ({} mots)", d.len()),
                        Step::Skip(v) => eprintln!("    entrelacé {v}"),
                    }
                    for (at, a, b) in d.iter().take(4) {
                        eprintln!("      ({}, {}) : logiciel {a:04x}, processeur graphique {b:04x}", at & 1023, at >> 10);
                    }
                    break;
                }
            }
        }
        // Suite sur une VRAM commune.
        rig.state.vram.copy_from_slice(&rig.soft.vram);
        let v = rig.soft.vram.clone();
        rig.state = rig.soft.clone();
        rig.g.load(&v);
    }
    eprintln!("{name} (×{k}) : {count} scènes, {bad} pixels différents ; {:?}", rig.g.st);
    Some(bad)
}

const FLAT: Fam = Fam { poly: 6, rect: 3, line: 0, fill: 1, copy: 0, upload: 0, tex: false, shade: false, semi: false, mask: false, window: false, wild: false };
const SHADED: Fam = Fam { poly: 6, rect: 1, line: 3, fill: 1, copy: 0, upload: 0, tex: false, shade: true, semi: false, mask: false, window: false, wild: false };
const TEXTURED: Fam = Fam { poly: 6, rect: 4, line: 0, fill: 1, copy: 0, upload: 1, tex: true, shade: true, semi: false, mask: false, window: true, wild: false };
const BLENDED: Fam = Fam { poly: 6, rect: 4, line: 2, fill: 1, copy: 0, upload: 0, tex: true, shade: true, semi: true, mask: true, window: false, wild: false };
const TRANSFERS: Fam = Fam { poly: 1, rect: 1, line: 0, fill: 3, copy: 5, upload: 5, tex: false, shade: false, semi: false, mask: true, window: false, wild: false };
const ALL: Fam = Fam { poly: 8, rect: 5, line: 3, fill: 1, copy: 2, upload: 2, tex: true, shade: true, semi: true, mask: true, window: true, wild: true };

fn exact(name: &str, f: &Fam, k: u32, seed: u64, count: usize) {
    if let Some(bad) = campaign(name, f, k, seed, count) {
        assert_eq!(bad, 0, "{name} : pixels différents du dessin logiciel");
    }
}

#[test]
fn aplats() {
    exact("aplats", &FLAT, 1, 11, 60);
}
#[test]
fn degrades_et_lignes() {
    exact("dégradés et lignes", &SHADED, 1, 12, 60);
}
#[test]
fn textures() {
    exact("textures", &TEXTURED, 1, 13, 60);
}
#[test]
fn melanges_et_masques() {
    exact("mélanges et masques", &BLENDED, 1, 14, 60);
}
#[test]
fn transferts() {
    exact("transferts", &TRANSFERS, 1, 15, 60);
}
#[test]
fn tout() {
    exact("tout", &ALL, 1, 16, 120);
}
#[test]
fn resolution_interne() {
    for k in 2..=4 {
        exact("tout", &ALL, k, 16 + k as u64, 40);
        exact("textures", &TEXTURED, k, 26 + k as u64, 15);
    }
}

/// Image affichée : 15 bits, 24 bits, écran éteint, origine qui boucle ; résolutions 1 et 3.
#[test]
fn image_affichee() {
    for k in [1, 3] {
        let Some(mut rig) = Rig::new("image affichée", k, 77) else { return };
        let mut r = Rng(78);
        rig.run(&scene(&mut r, &ALL));
        assert!(rig.diff().is_empty());
        let v = rig.soft.vram.clone();
        let at = |x: u32, y: u32| v[(((y & 511) << 10) | (x & 1023)) as usize] as u32;
        let c5 = |c: u32| c << 3 | c >> 2;
        for (sx, sy, w, h) in [(0, 0, 320, 240), (1000, 500, 64, 48), (37, 5, 368, 480)] {
            let mut f = Vec::new();
            assert_eq!(rig.g.present(&rig.state, 0, sx, sy, w, h, None, Some(&mut f)), (w * k, h * k));
            for y in 0..h {
                for x in 0..w {
                    let c = at(sx + x, sy + y);
                    let want = 0xFF00_0000 | c5(c & 31) | c5(c >> 5 & 31) << 8 | c5(c >> 10 & 31) << 16;
                    assert_eq!(f[(y * k * w * k + x * k) as usize], want, "15 bits ×{k} ({x}, {y})");
                }
            }
            assert_eq!(rig.g.present(&rig.state, 1, sx, sy, w, h, None, Some(&mut f)), (w, h));
            for y in 0..h {
                for x in 0..w {
                    let byte = |n: u32| {
                        let i = sx * 2 + x * 3 + n;
                        at(i >> 1, sy + y) >> ((i & 1) * 8) & 255
                    };
                    assert_eq!(f[(y * w + x) as usize], 0xFF00_0000 | byte(0) | byte(1) << 8 | byte(2) << 16, "24 bits ×{k} ({x}, {y})");
                }
            }
            rig.g.present(&rig.state, 2, sx, sy, w, h, None, Some(&mut f));
            assert!(f.iter().all(|&p| p == 0xFF00_0000));
        }
    }
}

/// Résolution interne 4 : les bords des triangles sont dessinés au pixel fin (pas par blocs), les
/// rectangles et les données du processeur remplissent leurs pixels entiers.
#[test]
fn pixels_fins() {
    let Some(mut rig) = Rig::new("pixels fins", 4, 5) else { return };
    let cmd = |w: &[u32]| Step::Cmd(w.to_vec());
    rig.run(&[cmd(&[0xE300_0000]), cmd(&[0xE400_0000 | 1023 | 511 << 10]), cmd(&[0xE500_0000]), cmd(&[0xE600_0000]), cmd(&[0xE100_0000]), cmd(&[0x0200_0000, 0, 256 | 128 << 16])]);
    // Triangle (10, 10) (110, 20) (30, 100) blanc, rectangle rouge de 16 × 16 en (150, 30).
    rig.run(&[cmd(&[0x20FF_FFFF, 10 | 10 << 16, 110 | 20 << 16, 30 | 100 << 16]), cmd(&[0x7800_00FF, 150 | 30 << 16])]);
    let mut f = Vec::new();
    rig.g.present(&rig.state, 0, 0, 0, 256, 128, None, Some(&mut f));
    let white = f.iter().filter(|&&p| p == 0xFFFF_FFFF).count() as i64;
    let red = f.iter().filter(|&&p| p == 0xFF00_00FF).count();
    // Aire du triangle : 4400 pixels, soit 70 400 pixels fins (à un demi-périmètre fin près).
    assert!((white - 70_400).abs() < 700, "triangle : {white} pixels fins");
    assert_eq!(red, 16 * 16 * 16);
    // Blocs partiellement couverts : il y en a (bords fins), et le pixel (0, 0) du bloc suit raster.rs.
    let mut partial = 0;
    for y in 0..128 {
        for x in 0..256 {
            let n = (0..16).filter(|i| f[((y * 4 + i / 4) * 1024 + x * 4 + i % 4) as usize] == 0xFFFF_FFFF).count();
            partial += (n > 0 && n < 16) as u32;
        }
    }
    assert!(partial > 150, "blocs partiels : {partial}");
    assert!(rig.diff().is_empty());
}

/// Par le GPU entier (gpu.rs, fil de dessin compris) : commandes du GP0, relectures de la VRAM par le
/// programme (GP0 C0) et image affichée, comparées entre dessin logiciel et processeur graphique.
#[test]
fn par_le_gp0() {
    let mut a = Gpu::new();
    let mut b = Gpu::new();
    if let Err(e) = b.raster.enable_gpu(None) {
        eprintln!("par le GP0 : essai passé ({e})");
        return;
    }
    assert!(b.raster.is_gpu() && !a.raster.is_gpu());
    let mut r = Rng(99);
    let (mut fa, mut fb) = (Vec::new(), Vec::new());
    for i in 0..30 {
        let mut words = Vec::new();
        for s in scene(&mut r, &ALL) {
            match s {
                Step::Cmd(w) if w[0] >> 24 >= 0x40 && w[0] >> 24 < 0x60 => {
                    // Lignes : deux points, ou ligne brisée avec sa marque de fin.
                    let shade = w[0] & 1 << 28 != 0;
                    let n = (w.len() - 2) / (1 + shade as usize);
                    words.push(w[0] | if n > 1 { 8 << 24 } else { 0 });
                    words.extend(w[1..].iter().map(|v| v & 0x07FF_07FF));
                    if n > 1 {
                        words.push(0x5555_5555);
                    }
                }
                Step::Cmd(w) => words.extend(w),
                Step::Data(d) => words.extend(d),
                Step::Skip(_) => {}
            }
        }
        // Lecture d'un rectangle par le programme.
        let (x, y, w, h) = (r.below(1024), r.below(512), 1 + r.below(100), 1 + r.below(60));
        words.extend([0xC000_0000, x | y << 16, w | h << 16]);
        for g in [&mut a, &mut b] {
            // Transferts : moitié mot à mot, moitié par blocs (DMA).
            if i % 2 == 0 {
                words.iter().for_each(|&v| g.gp0(v, 0));
            } else {
                g.gp0_block(&words, 0);
            }
        }
        for n in 0..(w * h).div_ceil(2) {
            assert_eq!(a.read(), b.read(), "scène {i}, mot lu {n}");
        }
        // Image : 15 bits, puis 24 bits, à une origine tirée au hasard.
        for mode in [0, 0x10] {
            for g in [&mut a, &mut b] {
                g.gp1(0x0800_0001 | mode, 0);
                g.gp1(0x0500_0000 | r.0 as u32 & 0x7_FFFF, 0);
                g.gp1(0x0300_0000, 0);
            }
            assert_eq!(a.scan_out(&mut fa), b.scan_out(&mut fb));
            assert!(fa == fb, "scène {i} : image affichée différente (mode {mode:x})");
        }
    }
    assert_eq!(*a.raster.sync().vram, *b.raster.sync().vram);
}
