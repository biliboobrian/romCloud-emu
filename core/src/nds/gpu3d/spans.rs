//! Segments de chaque ligne, dans l'ordre des polygones : bords et pentes calculés comme le dessin logiciel
//! (`raster::span`), le nuanceur n'ayant plus qu'à avancer le long du segment. À l'échelle k, les mêmes
//! calculs sur une grille k fois plus fine (sommets × k) : à k = 1, ce sont exactement ceux du logiciel.
use super::super::geom::{Point, Poly};
use super::super::gpu2d::{H, W};
use super::super::raster::{mix, End};

/// Mots par segment : en-tête, données.
pub const HEAD: usize = 2;
pub const DATA: usize = 24;

pub const F_PERSP: u32 = 1;
pub const F_FLAT: u32 = 2;
pub const F_MASK: u32 = 4;
pub const F_CLEAR: u32 = 8;
pub const F_FULL: u32 = 16;
pub const F_ZW: u32 = 32;
pub const F_WBUF: u32 = 64;
/// Profondeur donnée aussi en virgule fixe (voir `fixed_z`) ; juste même tout près d'un entier.
pub const F_FIX: u32 = 128;
pub const F_EXACT: u32 = 256;

#[derive(Default)]
pub struct Spans {
    /// Premier segment de chaque ligne (une entrée de plus : la fin).
    pub starts: Vec<u32>,
    pub heads: Vec<u32>,
    pub data: Vec<u32>,
    /// Essais : faute volontaire.
    pub fault: u32,
}

fn edge_at(a: &Point, b: &Point, y: i32, k: i32, wbuf: bool) -> End {
    let dy = (b.y - a.y) * k;
    let x = a.x * k + (((b.x - a.x) * k) as i64 * (y - a.y * k) as i64).div_euclid(dy.max(1) as i64) as i32;
    let t = if dy > 0 { (y - a.y * k) as f32 / dy as f32 } else { 0.0 };
    mix(a, b, t, x, wbuf)
}

/// Départ et pente de la profondeur en virgule fixe (32 bits après la virgule), et vrai si le calcul en est
/// toujours exact. Sinon il s'écarte de celui en flottants de 64 bits de moins de 2^-19 sur un segment (pente
/// arrondie à 2^-33 près, 4096 pixels au plus) : même partie entière, sauf tout près d'un entier, où le nuanceur
/// refait le calcul en flottants. Rien si les valeurs sont trop grandes.
fn fixed_z(z0: f64, dz: f64, len: i32) -> Option<(i64, i64, bool)> {
    const ONE: f64 = 4_294_967_296.0;
    if len > 4096 || !(z0.abs() + dz.abs() * 4096.0 < 1_073_741_824.0) {
        return None;
    }
    let coarse = |v: f64| (v * 65536.0).fract() == 0.0;
    Some(((z0 * ONE).floor() as i64, (dz * ONE).round() as i64, dz == 0.0 || coarse(z0) && coarse(dz)))
}

impl Spans {
    pub fn count(&self) -> usize {
        self.heads.len() / HEAD
    }

    pub fn build(&mut self, polys: &[Poly], k: i32) {
        self.starts.clear();
        self.heads.clear();
        self.data.clear();
        // Étendue et masque de chaque polygone.
        let info: Vec<(i32, i32, bool)> = polys
            .iter()
            .map(|p| {
                let mask = p.attr >> 4 & 3 == 3 && p.attr >> 24 & 63 == 0;
                let flat = p.top == p.bottom;
                (p.top * k, if flat { p.top * k + k } else { p.bottom * k }, mask)
            })
            .collect();
        for y in 0..H as i32 * k {
            self.starts.push(self.count() as u32);
            let mut masking = false;
            let mut clear = false;
            for (i, p) in polys.iter().enumerate() {
                let (top, bottom, mask) = info[i];
                if mask && !masking {
                    clear = true;
                }
                masking = mask;
                if y < top || y >= bottom {
                    continue;
                }
                if self.span(p, i, y, k, mask, clear) {
                    clear = false;
                }
            }
        }
        self.starts.push(self.count() as u32);
    }

    /// Segment du polygone sur la ligne ; faux s'il n'y en a pas.
    fn span(&mut self, p: &Poly, index: usize, y: i32, k: i32, mask: bool, clear: bool) -> bool {
        let mut left: Option<End> = None;
        let mut right: Option<End> = None;
        let flat_poly = p.top == p.bottom;
        for i in 0..p.n {
            let (mut a, mut b) = (&p.pts[i], &p.pts[(i + 1) % p.n]);
            if a.y > b.y {
                std::mem::swap(&mut a, &mut b);
            }
            let two;
            let one;
            let ends: &[End] = if flat_poly {
                two = [edge_at(a, a, a.y * k, k, p.wbuffer), edge_at(b, b, b.y * k, k, p.wbuffer)];
                &two
            } else if a.y * k <= y && y < b.y * k {
                one = [edge_at(a, b, y, k, p.wbuffer)];
                &one
            } else {
                continue;
            };
            for e in ends {
                if left.is_none_or(|f| e.x < f.x) {
                    left = Some(*e);
                }
                if right.is_none_or(|f| e.x > f.x) {
                    right = Some(*e);
                }
            }
        }
        let (Some(a), Some(b)) = (left, right) else { return false };
        let xs = a.x;
        let xe = b.x.max(xs + k);
        let len = (b.x - a.x).max(k) as f32;
        let persp = (a.iw - b.iw).abs() > a.iw.abs() * 1e-5;
        let (x0, x1) = (xs.max(0), xe.min(W as i32 * k));
        if x0 >= x1 {
            return false;
        }
        let inv = 1.0 / len;
        let d_iw = (b.iw - a.iw) * inv;
        let d: [f32; 5] = std::array::from_fn(|k| (b.a[k] - a.a[k]) * inv);
        let w0 = 1.0 / a.iw;
        let flat = (0..3).all(|k| (a.a[k] / a.iw - b.a[k] / b.iw).abs() < 0.5);
        let fixed: [u32; 3] = std::array::from_fn(|c| ((a.a[c] * w0).clamp(0.0, 511.0) as u32) >> 3);
        let zw = p.wbuffer && persp;
        // Profondeur : départ et pente (mode W en perspective : valeurs divisées par w, voir le nuanceur).
        let (z0, dz) = if zw { (a.z * a.iw as f64, b.z * b.iw as f64 - a.z * a.iw as f64) } else { (a.z, (b.z - a.z) / len as f64) };
        let full = y < (p.top + 1) * k || y >= (p.bottom - 1) * k;
        let (clear, full) = (clear && self.fault != 7, full && self.fault != 8);
        let fix = if zw { None } else { fixed_z(z0, dz, xe - xs) };
        let flags = fix.map_or(0, |f| F_FIX | f.2 as u32 * F_EXACT) | persp as u32 * F_PERSP | flat as u32 * F_FLAT | mask as u32 * F_MASK | clear as u32 * F_CLEAR | full as u32 * F_FULL | zw as u32 * F_ZW | p.wbuffer as u32 * F_WBUF;
        self.heads.push(x0 as u32 | (x1 as u32) << 16);
        self.heads.push(index as u32 | flags << 16);
        let o = self.data.len();
        self.data.resize(o + DATA, 0);
        let w = &mut self.data[o..];
        w[0] = xs as u32;
        w[1] = xe as u32;
        w[2] = a.iw.to_bits();
        w[3] = d_iw.to_bits();
        w[4] = w0.to_bits();
        for c in 0..5 {
            w[5 + c] = a.a[c].to_bits();
            w[10 + c] = d[c].to_bits();
        }
        w[15] = fixed[0] | fixed[1] << 8 | fixed[2] << 16;
        w[16] = inv.to_bits();
        w[17] = z0.to_bits() as u32;
        w[18] = (z0.to_bits() >> 32) as u32;
        w[19] = dz.to_bits() as u32;
        w[20] = (dz.to_bits() >> 32) as u32;
        if let Some((z, d, _)) = fix {
            // Le mot 16 ne sert qu'au mode W en perspective, jamais en virgule fixe.
            w[16] = (d >> 32) as u32;
            w[21] = z as u32;
            w[22] = (z >> 32) as u32;
            w[23] = d as u32;
        }
        true
    }
}
