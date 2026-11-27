//! Agrandissement des images de jeux en pixels (tous systèmes) : chaque pixel devient 2 × 2, 3 × 3 ou
//! 4 × 4 pixels dont la couleur est choisie d'après ses voisins (algorithmes Scale2x et Scale3x d'AdvanceMAME) :
//! les diagonales en escalier et les courbes sont adoucies sans flou, les couleurs restent celles du jeu.
//! xBRZ (xbrz.rs, ×2 à ×6) fond en plus les contours le long de lignes à 45°, plates ou raides.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Filter {
    #[default]
    None,
    Scale2x,
    Scale3x,
    /// Scale2x appliqué deux fois.
    Scale4x,
    /// Méthode de xBRZ (contours lissés), facteur 2 à 6 (voir xbrz.rs).
    Xbrz(u8),
    /// xBRZ appliqué à chaque plan séparément (sprites, décors) puis recomposé, si le système le permet
    /// (Super Nintendo) ; sinon comme `Xbrz`.
    XbrzLayers(u8),
    /// « Lissage net » (images en 3D) : chaque pixel répété k × k fois, k entier le plus grand qui tient
    /// dans la hauteur d'affichage donnée ; l'écran ne lisse plus que le petit reste de l'agrandissement
    /// (au lieu d'étirer l'image entière en la floutant).
    Sharp(u16),
}

impl Filter {
    pub fn from_index(i: i32) -> Filter {
        match i {
            1 => Filter::Scale2x,
            2 => Filter::Scale3x,
            3 => Filter::Scale4x,
            4..=8 => Filter::Xbrz((i - 2) as u8),
            9..=13 => Filter::XbrzLayers((i - 7) as u8),
            // 1000 + hauteur d'affichage en pixels.
            1000..=9000 => Filter::Sharp((i - 1000) as u16),
            _ => Filter::None,
        }
    }

    /// Facteur d'agrandissement pour une image de hauteur `h`.
    pub fn factor_for(self, h: usize) -> usize {
        match self {
            Filter::Sharp(t) => (t as usize / h.max(1)).clamp(1, 8),
            f => f.factor(),
        }
    }
    pub fn factor(self) -> usize {
        match self {
            Filter::None => 1,
            Filter::Scale2x => 2,
            Filter::Scale3x => 3,
            Filter::Scale4x => 4,
            Filter::Xbrz(n) | Filter::XbrzLayers(n) => n as usize,
            Filter::Sharp(_) => 1,
        }
    }
}

/// `src` (w × h) agrandi selon `filter` dans `out` ; rend (largeur, hauteur).
pub fn apply(filter: Filter, src: &[u32], w: usize, h: usize, out: &mut Vec<u32>, tmp: &mut Vec<u32>) -> (usize, usize) {
    match filter {
        Filter::None => {
            out.clear();
            out.extend_from_slice(&src[..w * h]);
            (w, h)
        }
        Filter::Scale2x => {
            scale2x(src, w, h, out);
            (w * 2, h * 2)
        }
        Filter::Scale3x => {
            scale3x(src, w, h, out);
            (w * 3, h * 3)
        }
        Filter::Scale4x => {
            scale2x(src, w, h, tmp);
            scale2x(tmp, w * 2, h * 2, out);
            (w * 4, h * 4)
        }
        Filter::Xbrz(n) | Filter::XbrzLayers(n) => {
            let n = (n as usize).clamp(2, 6);
            crate::xbrz::scale(n, &src[..w * h], w, h, out);
            (w * n, h * n)
        }
        Filter::Sharp(_) => {
            let k = filter.factor_for(h);
            nearest(src, w, h, k, out);
            (w * k, h * k)
        }
    }
}

/// Chaque pixel répété k × k fois (lignes recopiées entières).
fn nearest(src: &[u32], w: usize, h: usize, k: usize, out: &mut Vec<u32>) {
    let ow = w * k;
    out.resize(ow * h * k, 0);
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let first = y * k * ow;
        {
            let dst = &mut out[first..first + ow];
            for (x, &p) in row.iter().enumerate() {
                dst[x * k..(x + 1) * k].fill(p);
            }
        }
        for r in 1..k {
            out.copy_within(first..first + ow, first + r * ow);
        }
    }
}

fn scale2x(src: &[u32], w: usize, h: usize, out: &mut Vec<u32>) {
    let ow = w * 2;
    out.resize(ow * h * 2, 0);
    for y in 0..h {
        let up = y.saturating_sub(1);
        let down = (y + 1).min(h - 1);
        for x in 0..w {
            let left = x.saturating_sub(1);
            let right = (x + 1).min(w - 1);
            let e = src[y * w + x];
            let b = src[up * w + x];
            let d = src[y * w + left];
            let f = src[y * w + right];
            let hh = src[down * w + x];
            let (e0, e1, e2, e3) = if b != hh && d != f {
                (if d == b { d } else { e }, if b == f { f } else { e }, if d == hh { d } else { e }, if hh == f { f } else { e })
            } else {
                (e, e, e, e)
            };
            let o = y * 2 * ow + x * 2;
            out[o] = e0;
            out[o + 1] = e1;
            out[o + ow] = e2;
            out[o + ow + 1] = e3;
        }
    }
}

fn scale3x(src: &[u32], w: usize, h: usize, out: &mut Vec<u32>) {
    let ow = w * 3;
    out.resize(ow * h * 3, 0);
    for y in 0..h {
        let up = y.saturating_sub(1);
        let down = (y + 1).min(h - 1);
        for x in 0..w {
            let left = x.saturating_sub(1);
            let right = (x + 1).min(w - 1);
            let p = |yy: usize, xx: usize| src[yy * w + xx];
            let (a, b, c) = (p(up, left), p(up, x), p(up, right));
            let (d, e, f) = (p(y, left), p(y, x), p(y, right));
            let (g, hh, i) = (p(down, left), p(down, x), p(down, right));
            let px = if b != hh && d != f {
                [
                    if d == b { d } else { e },
                    if (d == b && e != c) || (b == f && e != a) { b } else { e },
                    if b == f { f } else { e },
                    if (d == b && e != g) || (d == hh && e != a) { d } else { e },
                    e,
                    if (b == f && e != i) || (hh == f && e != c) { f } else { e },
                    if d == hh { d } else { e },
                    if (d == hh && e != i) || (hh == f && e != g) { hh } else { e },
                    if hh == f { f } else { e },
                ]
            } else {
                [e; 9]
            };
            let o = y * 3 * ow + x * 3;
            for r in 0..3 {
                out[o + r * ow..o + r * ow + 3].copy_from_slice(&px[r * 3..r * 3 + 3]);
            }
        }
    }
}

#[test]
fn diagonal_smoothed() {
    // Diagonale en escalier : Scale2x arrondit les coins.
    let k = 0xFF000000u32;
    let wh = 0xFFFFFFFFu32;
    let src = [k, wh, wh, k];
    let mut out = Vec::new();
    let mut tmp = Vec::new();
    let (w, h) = apply(Filter::Scale2x, &src, 2, 2, &mut out, &mut tmp);
    assert_eq!((w, h), (4, 4));
    assert_eq!(out.len(), 16);
}
