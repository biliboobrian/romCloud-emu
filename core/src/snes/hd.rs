//! Rendu par plans de la Super Nintendo (lissage « HD ») : chaque plan des deux écrans gardé par ppu.rs
//! (BG1 à BG4, sprites, avec transparence) est agrandi séparément par xBRZ, puis chaque écran est
//! recomposé à la haute résolution selon les priorités, et les deux écrans mélangés comme sur la console
//! (effets de couleur et luminosité de chaque pixel). Un sprite n'est ainsi jamais fondu avec le décor qui
//! passe derrière lui.
use super::ppu::{LayerCapture, HEIGHT, POST_BLACK, POST_HALF, POST_MATH, POST_OTHER_SUB, POST_SUB, WIDTH};

struct SendPtr(*mut u32);
// SAFETY : les fils écrivent des lignes distinctes de l'image.
unsafe impl Sync for SendPtr {}

/// Plans agrandis et repères des pixels fondus, gardés d'une image à l'autre.
#[derive(Default)]
pub struct Scratch {
    hd: [Vec<u32>; 10],
    touched: [Vec<u8>; 10],
}

/// Image recomposée `n` fois plus grande dans `out` ; `frame` : l'image normale (copiée telle quelle là où
/// aucun plan n'a de contour fondu). Rend (largeur, hauteur).
pub fn render(cap: &LayerCapture, frame: &[u32], n: usize, out: &mut Vec<u32>, scratch: &mut Scratch) -> (usize, usize) {
    let n = n.clamp(2, 6);
    let (ow, oh) = (WIDTH * n, HEIGHT * n);
    let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).clamp(1, 8);

    // 1. Plans non vides agrandis, en parallèle.
    let used: [bool; 10] = std::array::from_fn(|l| cap.layers[l].iter().any(|&c| c != 0));
    let Scratch { hd, touched } = scratch;
    // Deux fils par plan (mesuré sur téléphone : au-delà, les cœurs lents et la création des fils coûtent
    // plus qu'ils ne rapportent).
    let bands = if threads >= 4 { 2 } else { 1 };
    std::thread::scope(|s| {
        for (l, (buf, t)) in hd.iter_mut().zip(touched.iter_mut()).enumerate() {
            if used[l] {
                let src = &cap.layers[l];
                s.spawn(move || crate::xbrz::scale_sparse(n, src, WIDTH, HEIGHT, buf, t, bands));
            }
        }
    });
    // Pixels à recomposer : ceux qu'un plan au moins a fondus.
    let mut edge = vec![false; WIDTH * HEIGHT];
    for l in 0..10 {
        if used[l] {
            for (e, &t) in edge.iter_mut().zip(&touched[l]) {
                *e |= t != 0;
            }
        }
    }

    // 2. Recomposition, par bandes de lignes en parallèle.
    // Chaque pixel est écrit plus bas : pas besoin d'effacer.
    out.resize(ow * oh, 0xFF00_0000);
    // Groupes de 2 lignes d'origine pris tour à tour : les cœurs rapides en font davantage.
    const ROWS: usize = 2;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let hd = &*hd;
    let touched = &*touched;
    let edge = &edge;
    let out_ptr = SendPtr(out.as_mut_ptr());
    std::thread::scope(|s| {
        for _ in 0..threads {
            let next = &next;
            let out_ptr = &out_ptr;
            s.spawn(move || loop {
                let g = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let y0 = g * ROWS;
                if y0 >= HEIGHT {
                    break;
                }
                for sy in y0..(y0 + ROWS).min(HEIGHT) {
                    // SAFETY : chaque ligne d'origine n'est prise que par un seul fil ; `out` fait ow × oh.
                    let lines = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add(sy * n * ow), n * ow) };
                    compose_row(cap, frame, edge, hd, touched, &used, n, sy, lines);
                }
            });
        }
    });
    (ow, oh)
}

/// Priorité du plan `l` en (sx, sy) ; pour un pixel transparent à la taille d'origine (bord agrandi
/// vers l'extérieur), celle du voisin opaque le plus prioritaire.
fn z_at(cap: &LayerCapture, l: usize, sx: usize, sy: usize) -> u8 {
    let z = cap.z[l][sy * WIDTH + sx];
    if z != 0 {
        return z;
    }
    let mut best = 0;
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let (x, y) = (sx as i32 + dx, sy as i32 + dy);
            if x >= 0 && y >= 0 && (x as usize) < WIDTH && (y as usize) < HEIGHT {
                best = best.max(cap.z[l][y as usize * WIDTH + x as usize]);
            }
        }
    }
    best
}

#[inline]
fn over(dst: u32, src: u32) -> u32 {
    let a = src >> 24;
    if a == 255 {
        return src | 0xFF00_0000;
    }
    let mut r = 0xFF00_0000;
    for s in [0, 8, 16] {
        let d = (dst >> s) & 0xFF;
        let c = (src >> s) & 0xFF;
        r |= ((c * a + d * (255 - a) + 127) / 255) << s;
    }
    r
}

/// Plans d'un écran (`first` à `first + 4`) visibles au pixel d'origine (sx, sy), du moins au plus
/// prioritaire (à égalité, BG1 devant) : (plan, fondu, couleur d'origine). L'ordre ne dépend pas du point
/// de l'image agrandie.
fn screen_list(cap: &LayerCapture, touched: &[Vec<u8>; 10], used: &[bool; 10], first: usize, sx: usize, sy: usize, list: &mut [(u8, usize, bool, u32); 5]) -> usize {
    let i = sy * WIDTH + sx;
    let mut k = 0;
    for l in first..first + 5 {
        if !used[l] {
            continue;
        }
        let t = touched[l][i] != 0;
        let c = cap.layers[l][i];
        if !t && c >> 24 == 0 {
            continue;
        }
        let z = z_at(cap, l, sx, sy);
        if z == 0 {
            continue;
        }
        list[k] = (z, l, t, c);
        k += 1;
    }
    list[..k].sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    k
}

/// L'écran en un point de l'image agrandie, peint sur `base` : bloc fondu, l'image agrandie ; sinon simple
/// carré de la couleur d'origine.
#[inline]
fn screen_at(hd: &[Vec<u32>; 10], list: &[(u8, usize, bool, u32)], base: u32, at: usize) -> u32 {
    let mut c = base;
    for &(_, l, t, col) in list {
        let col = if t { hd[l][at] } else { col };
        if col >> 24 != 0 {
            c = over(c, col);
        }
    }
    c
}

/// Les `n` lignes agrandies de la ligne d'origine `sy`.
#[allow(clippy::too_many_arguments)]
fn compose_row(cap: &LayerCapture, frame: &[u32], edge: &[bool], hd: &[Vec<u32>; 10], touched: &[Vec<u8>; 10], used: &[bool; 10], n: usize, sy: usize, lines: &mut [u32]) {
    let ow = WIDTH * n;
    let bright = cap.bright[sy] as u32;
    let (mut main, mut sub) = ([(0u8, 0usize, false, 0u32); 5], [(0u8, 0usize, false, 0u32); 5]);
    for sx in 0..WIDTH {
        let i = sy * WIDTH + sx;
        if !edge[i] {
            // Aucun contour fondu ici : le pixel de l'image normale.
            for dy in 0..n {
                lines[dy * ow + sx * n..dy * ow + sx * n + n].fill(frame[i]);
            }
            continue;
        }
        // Effets de couleur du pixel d'origine.
        let post = cap.post[i];
        let k = screen_list(cap, touched, used, 0, sx, sy, &mut main);
        let both = post & POST_MATH != 0 && post & POST_OTHER_SUB != 0;
        let ks = if both { screen_list(cap, touched, used, 5, sx, sy, &mut sub) } else { 0 };
        for dy in 0..n {
            for dx in 0..n {
                let rel = dy * ow + sx * n + dx;
                let at = sy * n * ow + rel;
                let mut c = screen_at(hd, &main[..k], cap.backdrop[sy], at);
                if post & POST_BLACK != 0 {
                    c = 0xFF00_0000;
                }
                if post & POST_MATH != 0 {
                    // Second écran agrandi lui aussi (sur la couleur fixe là où il est transparent).
                    let o = if both { screen_at(hd, &sub[..ks], cap.fixed[sy], at) } else { cap.other[i] };
                    let mut r = 0xFF00_0000;
                    for s in [0, 8, 16] {
                        let a = ((c >> s) & 0xFF) as i32;
                        let b = ((o >> s) & 0xFF) as i32;
                        let mut v = if post & POST_SUB != 0 { a - b } else { a + b };
                        if post & POST_HALF != 0 {
                            v >>= 1;
                        }
                        r |= (v.clamp(0, 255) as u32) << s;
                    }
                    c = r;
                }
                if bright < 15 {
                    let scale = |v: u32| v * (bright + 1) / 16;
                    c = 0xFF00_0000 | (scale((c >> 16) & 0xFF) << 16) | (scale((c >> 8) & 0xFF) << 8) | scale(c & 0xFF);
                }
                lines[rel] = c;
            }
        }
    }
}
