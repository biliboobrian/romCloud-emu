//! Agrandissement de pixel art selon la méthode de xBRZ (implémentation propre, écrite pour ce projet) :
//!
//! 1. Pour chaque carré de 2 × 2 pixels, on compare les deux diagonales d'après les couleurs voisines
//!    (distance dans l'espace YCbCr) : la diagonale la plus « continue » est un contour, et les coins des
//!    deux autres pixels seront fondus.
//! 2. Chaque pixel devient N × N (N de 2 à 6). Pour chacun de ses quatre coins marqués, on choisit la
//!    forme du contour d'après les voisins : diagonale à 45°, ligne plate (2 : 1), ligne raide (1 : 2), les
//!    deux, ou simple arrondi du coin ; la couleur voisine est fondue sur la partie du coin située au-delà
//!    de la ligne (couverture calculée par sur-échantillonnage, tables préparées une fois par facteur).
//!
//! Résultat : courbes et diagonales lisses, aplats nets, couleurs d'origine conservées hors des contours.
//! Les images avec transparence (plans séparés d'une console, transparent = 0) sont gérées : un bord n'est
//! jamais fondu avec ce qui se trouve derrière, seule son opacité varie.

use std::sync::OnceLock;

/// Distance au-dessous de laquelle deux couleurs sont « égales ».
const EQUAL: f32 = 30.0;
/// Une diagonale est dominante si l'autre est 3,6 fois plus contrastée.
const DOMINANT: f32 = 3.6;
/// Une ligne est plate (ou raide) si l'une des distances est 2,2 fois l'autre.
const STEEP: f32 = 2.2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Blend {
    None = 0,
    Normal = 1,
    Dominant = 2,
}

/// Formes de contour d'un coin (coin bas-droit, avant rotation).
const SHAPES: usize = 5;
const DIAGONAL: usize = 0;
const SHALLOW: usize = 1;
const STEEP_LINE: usize = 2;
const BOTH: usize = 3;
const CORNER: usize = 4;

/// Couverture (0 à 255) de chaque sous-pixel N × N, pour chaque forme, coin bas-droit.
struct Tables {
    /// Par forme et par coin (rotation) : sous-pixels couverts (colonne, ligne, couverture non nulle).
    cover: [[Vec<(u8, u8, u8)>; 4]; SHAPES],
}

fn tables(n: usize) -> &'static Tables {
    static T: [OnceLock<Tables>; 7] = [const { OnceLock::new() }; 7];
    T[n].get_or_init(|| {
        let inside = |shape: usize, x: f32, y: f32| -> bool {
            // Pixel en [0, 1]², coin fondu en (1, 1). Diagonale : du milieu du bord droit au milieu du bord
            // bas ; ligne plate (2 : 1) : du coin bas-gauche au milieu du bord droit ; ligne raide : du coin
            // haut-droit au milieu du bord bas ; coin seul : petit arrondi.
            let diag = x + y >= 1.5;
            let shallow = x + 2.0 * y >= 2.0;
            let steep = 2.0 * x + y >= 2.0;
            match shape {
                DIAGONAL => diag,
                SHALLOW => shallow,
                STEEP_LINE => steep,
                BOTH => shallow || steep,
                _ => (1.0 - x).powi(2) + (1.0 - y).powi(2) <= 0.09,
            }
        };
        const S: usize = 8;
        let alpha = std::array::from_fn(|shape| {
            let mut a = vec![0u8; n * n];
            for j in 0..n {
                for i in 0..n {
                    let mut hits = 0;
                    for sy in 0..S {
                        for sx in 0..S {
                            let x = (i as f32 + (sx as f32 + 0.5) / S as f32) / n as f32;
                            let y = (j as f32 + (sy as f32 + 0.5) / S as f32) / n as f32;
                            if inside(shape, x, y) {
                                hits += 1;
                            }
                        }
                    }
                    a[j * n + i] = (hits * 255 / (S * S)) as u8;
                }
            }
            a
        });
        let alpha: [Vec<u8>; SHAPES] = alpha;
        let cover = std::array::from_fn(|shape| {
            std::array::from_fn(|rot| {
                let mut v = Vec::new();
                for j in 0..n {
                    for i in 0..n {
                        let a = alpha[shape][j * n + i];
                        if a != 0 {
                            // Sous-pixel (i, j) du coin bas-droit, tourné vers le coin `rot`.
                            let (mut ri, mut rj) = (i, j);
                            for _ in 0..rot {
                                (ri, rj) = (n - 1 - rj, ri);
                            }
                            v.push((ri as u8, rj as u8, a));
                        }
                    }
                }
                v
            })
        });
        Tables { cover }
    })
}

/// Distance perceptuelle de deux couleurs 0xAABBGGRR (luminance et chrominance).
#[inline]
fn dist(a: u32, b: u32) -> f32 {
    if a == b {
        return 0.0;
    }
    // Transparence (plans séparés) : le transparent (0) est loin de toute couleur opaque.
    if (a ^ b) >> 24 != 0 {
        return 1000.0;
    }
    let dr = (a & 0xFF) as f32 - (b & 0xFF) as f32;
    let dg = ((a >> 8) & 0xFF) as f32 - ((b >> 8) & 0xFF) as f32;
    let db = ((a >> 16) & 0xFF) as f32 - ((b >> 16) & 0xFF) as f32;
    let y = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
    let cb = 0.5 * (db - y) / (1.0 - 0.0722);
    let cr = 0.5 * (dr - y) / (1.0 - 0.2126);
    (y * y + cb * cb + cr * cr).sqrt()
}

#[inline]
fn eq(a: u32, b: u32) -> bool {
    dist(a, b) < EQUAL
}

#[inline]
fn mix(dst: u32, src: u32, a: u32) -> u32 {
    if a == 0 {
        return dst;
    }
    if a >= 255 {
        return src;
    }
    let (da, sa) = (dst >> 24, src >> 24);
    if da != 255 || sa != 255 {
        // Avec transparence : moyenne pondérée par l'opacité (le transparent ne noircit pas les bords).
        let wd = da * (255 - a);
        let ws = sa * a;
        let total = wd + ws;
        if total == 0 {
            return 0;
        }
        let alpha = total / 255;
        let mut r = alpha.min(255) << 24;
        for s in [0, 8, 16] {
            let d = (dst >> s) & 0xFF;
            let c = (src >> s) & 0xFF;
            r |= ((c * ws + d * wd + total / 2) / total) << s;
        }
        return r;
    }
    let mut r = 0;
    for s in [0, 8, 16, 24] {
        let d = (dst >> s) & 0xFF;
        let c = (src >> s) & 0xFF;
        r |= ((c * a + d * (255 - a) + 127) / 255) << s;
    }
    r
}

/// `src` (w × h, 0xAABBGGRR) agrandi `n` fois (2 à 6) dans `out`.
pub fn scale(n: usize, src: &[u32], w: usize, h: usize, out: &mut Vec<u32>) {
    scale_masked(n, src, w, h, out, None, 2);
}

/// Comme `scale`, mais seuls les blocs des pixels dont un coin a été fondu sont écrits dans `out` (les
/// autres ne sont que de simples carrés de leur couleur, à lire dans `src`) ; `touched` (w × h) reçoit 1
/// pour ces pixels.
pub fn scale_sparse(n: usize, src: &[u32], w: usize, h: usize, out: &mut Vec<u32>, touched: &mut Vec<u8>, bands: usize) {
    touched.clear();
    touched.resize(w * h, 0);
    scale_masked(n, src, w, h, out, Some(touched), bands);
}

/// Début d'un tableau dont les fils se partagent les lignes.
struct Rows<T>(*mut T);
// SAFETY : les fils écrivent des lignes distinctes.
unsafe impl<T> Sync for Rows<T> {}
impl<T> Rows<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// `bands` supérieur à 1 : lignes réparties sur les fils de `pool` de lignes traitées en parallèle (même résultat quel qu'il soit).
fn scale_masked(n: usize, src: &[u32], w: usize, h: usize, out: &mut Vec<u32>, mut touched: Option<&mut Vec<u8>>, bands: usize) {
    let sparse = touched.is_some();
    let n = n.clamp(2, 6);
    let t = tables(n);
    let ow = w * n;
    if !sparse {
        out.clear();
    }
    out.resize(ow * h * n, 0);
    let px = |x: isize, y: isize| -> u32 {
        let x = x.clamp(0, w as isize - 1) as usize;
        let y = y.clamp(0, h as isize - 1) as usize;
        src[y * w + x]
    };

    // 1. Coins à fondre : pour chaque pixel, ses coins bas-droit, bas-gauche, haut-gauche, haut-droit.
    // Une bande ne note que ses propres lignes (celle d'avant est relue pour les coins qu'elle y marque).
    let mut blend = vec![[Blend::None; 4]; w * h];
    // Groupes de 8 lignes pris tour à tour par chaque fil : les cœurs rapides en font davantage.
    let per = if bands <= 1 { h.max(1) } else { 8 };
    let groups = |work: &(dyn Fn(usize, usize) + Sync)| crate::pool::run(h.div_ceil(per), &|g| work(g * per, per.min(h - g * per)));
    let corners = |y0: usize, blend: &mut [[Blend; 4]]| {
    let y1 = y0 + blend.len() / w;
    let line = |y: isize| -> &[u32] {
        let y = y.clamp(0, h as isize - 1) as usize;
        &src[y * w..(y + 1) * w]
    };
    let last = w as isize - 1;
    for y in y0 as isize - 1..y1 as isize {
        let (r0, r1, r2, r3) = (line(y - 1), line(y), line(y + 1), line(y + 2));
        for x in -1..w as isize {
            // Carré f g / j k (f en (x, y)) : rien à fondre s'il est uni par lignes ou par colonnes (le
            // cas de presque toute l'image), vu avant de lire ses voisins.
            let (x0, x1) = (x.max(0) as usize, (x + 1).min(last) as usize);
            let (f, g, j, k) = (r1[x0], r1[x1], r2[x0], r2[x1]);
            if (f == g && j == k) || (f == j && g == k) {
                continue;
            }
            let (xm, x2) = ((x - 1).max(0) as usize, (x + 2).min(last) as usize);
            let (b, c) = (r0[x0], r0[x1]);
            let (e, hh) = (r1[xm], r1[x2]);
            let (i, l) = (r2[xm], r2[x2]);
            let (nn, oo) = (r3[x0], r3[x1]);
            // Contraste le long de chaque diagonale (j-g et f-k).
            let jg = dist(i, f) + dist(f, c) + dist(nn, k) + dist(k, hh) + 4.0 * dist(j, g);
            let fk = dist(e, j) + dist(j, oo) + dist(b, g) + dist(g, l) + 4.0 * dist(f, k);
            let mut mark = |xx: isize, yy: isize, corner: usize, v: Blend| {
                if xx >= 0 && yy >= y0 as isize && (xx as usize) < w && (yy as usize) < y1 {
                    let p = &mut blend[(yy as usize - y0) * w + xx as usize][corner];
                    if (v as u8) > (*p as u8) {
                        *p = v;
                    }
                }
            };
            if jg < fk {
                // Contour selon j-g : les coins de f (bas-droit) et de k (haut-gauche) sont fondus.
                let v = if DOMINANT * jg < fk { Blend::Dominant } else { Blend::Normal };
                if f != g && f != j {
                    mark(x, y, 0, v);
                }
                if k != j && k != g {
                    mark(x + 1, y + 1, 2, v);
                }
            } else if fk < jg {
                let v = if DOMINANT * fk < jg { Blend::Dominant } else { Blend::Normal };
                if j != f && j != k {
                    mark(x, y + 1, 3, v);
                }
                if g != f && g != k {
                    mark(x + 1, y, 1, v);
                }
            }
        }
    }
    };
    if per >= h {
        corners(0, &mut blend);
    } else {
        let at = Rows(blend.as_mut_ptr());
        // SAFETY : chaque groupe de lignes n'est pris que par un seul fil.
        groups(&|y0, rows| corners(y0, unsafe { std::slice::from_raw_parts_mut(at.get().add(y0 * w), rows * w) }));
    }
    let blend = &blend;

    // 2. Agrandissement : chaque pixel N × N, puis ses coins marqués.
    let enlarge = |y0: usize, out: &mut [u32], mut touched: Option<&mut [u8]>| {
    for y in y0..y0 + out.len() / (n * ow) {
        for x in 0..w {
            let e = src[y * w + x];
            let o = (y - y0) * n * ow + x * n;
            let bl = blend[y * w + x];
            if bl == [Blend::None; 4] {
                if !sparse {
                    for r in 0..n {
                        out[o + r * ow..o + r * ow + n].fill(e);
                    }
                }
                continue;
            }
            for r in 0..n {
                out[o + r * ow..o + r * ow + n].fill(e);
            }
            if let Some(t) = touched.as_deref_mut() {
                t[(y - y0) * w + x] = 1;
            }
            for rot in 0..4 {
                if bl[rot] == Blend::None {
                    continue;
                }
                // Voisins vus depuis le coin `rot` ramené en bas à droite (rotation d'un quart de tour à
                // chaque pas, dans le sens des aiguilles d'une montre).
                let nb = |dx: isize, dy: isize| -> u32 {
                    let (dx, dy) = match rot {
                        0 => (dx, dy),
                        1 => (-dy, dx),
                        2 => (-dx, -dy),
                        _ => (dy, -dx),
                    };
                    px(x as isize + dx, y as isize + dy)
                };
                let (b, c) = (nb(0, -1), nb(1, -1));
                let (d, f) = (nb(-1, 0), nb(1, 0));
                let (g, hh, i) = (nb(-1, 1), nb(0, 1), nb(1, 1));
                // Ligne si le coin est dominant, ou si rien ne l'interdit.
                let line = bl[rot] == Blend::Dominant
                    || !((bl[(rot + 3) % 4] != Blend::None && !eq(e, g))
                        || (bl[(rot + 1) % 4] != Blend::None && !eq(e, c))
                        || (!eq(e, i) && eq(g, hh) && eq(hh, i) && eq(i, f) && eq(f, c)));
                let color = if dist(e, f) <= dist(e, hh) { f } else { hh };
                let shape = if line {
                    let fg = dist(f, g);
                    let hc = dist(hh, c);
                    let shallow = STEEP * fg <= hc && e != g && d != g;
                    let steep = STEEP * hc <= fg && e != c && b != c;
                    match (shallow, steep) {
                        (true, true) => BOTH,
                        (true, false) => SHALLOW,
                        (false, true) => STEEP_LINE,
                        _ => DIAGONAL,
                    }
                } else {
                    CORNER
                };
                for &(ri, rj, a) in &t.cover[shape][rot] {
                    let p = &mut out[o + rj as usize * ow + ri as usize];
                    *p = mix(*p, color, a as u32);
                }
            }
        }
    }
    };
    if per >= h {
        enlarge(0, out, touched.as_deref_mut().map(|t| &mut t[..]));
    } else {
        let at = Rows(out.as_mut_ptr());
        let marks = touched.as_deref_mut().map(|t| Rows(t.as_mut_ptr()));
        // SAFETY : chaque groupe de lignes (image agrandie et repères) n'est pris que par un seul fil.
        groups(&|y0, rows| unsafe {
            let t = marks.as_ref().map(|m| std::slice::from_raw_parts_mut(m.get().add(y0 * w), rows * w));
            enlarge(y0, std::slice::from_raw_parts_mut(at.get().add(y0 * n * ow), rows * n * ow), t)
        });
    }
}

#[test]
fn transparent_edges_keep_color() {
    // Sprite rouge sur fond transparent : les bords lissés restent rouges, seule l'opacité varie.
    let r = 0xFF0000FFu32;
    let mut src = vec![0u32; 64];
    for y in 0..8 {
        for x in 0..=y {
            src[y * 8 + x] = r;
        }
    }
    let mut out = Vec::new();
    scale(4, &src, 8, 8, &mut out);
    assert!(out.iter().all(|&p| p == 0 || p & 0xFFFFFF == 0x0000FF));
    assert!(out.iter().any(|&p| p >> 24 != 0 && p >> 24 != 255));
}

#[test]
fn flat_image_unchanged() {
    let src = vec![0xFF336699u32; 16];
    let mut out = Vec::new();
    scale(3, &src, 4, 4, &mut out);
    assert!(out.iter().all(|&p| p == 0xFF336699));
}

#[test]
fn diagonal_is_smoothed() {
    // Escalier noir / blanc : les coins le long de la diagonale reçoivent des teintes intermédiaires.
    let (k, wh) = (0xFF000000u32, 0xFFFFFFFFu32);
    let mut src = vec![wh; 16];
    for y in 0..4 {
        for x in 0..=y {
            src[y * 4 + x] = k;
        }
    }
    let mut out = Vec::new();
    scale(4, &src, 4, 4, &mut out);
    assert!(out.iter().any(|&p| p != k && p != wh));
}

#[test]
#[ignore = "mesure de vitesse : cargo test --release -- --ignored --nocapture"]
fn speed() {
    // Image de jeu typique : bruit de couleurs en aplats de 4 pixels.
    let (w, h) = (256usize, 224usize);
    let src: Vec<u32> = (0..w * h).map(|i| 0xFF000000 | (((i / 4) as u32 * 2654435761) >> 8 & 0x3F3F3F) * 4).collect();
    let mut out = Vec::new();
    for n in [2, 4, 6] {
        let t = std::time::Instant::now();
        for _ in 0..20 {
            scale(n, &src, w, h, &mut out);
        }
        println!("xBRZ x{n} : {:.2} ms par image", t.elapsed().as_secs_f64() * 1000.0 / 20.0);
    }
}
