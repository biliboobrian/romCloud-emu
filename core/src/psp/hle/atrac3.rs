//! Décodeur ATRAC3 : 4 bandes (deux étages de filtres miroirs en quadrature), transformée de 256 raies
//! par bande, composantes tonales, contrôle du gain, stéréo jointe.
//! Format d'après la documentation publique et le décodeur de FFmpeg (libavcodec/atrac3.c, atrac.c) ;
//! tables du format reprises de atrac3data.h et atrac.c (dictionnaires, bornes des sous-bandes, filtre).
use super::atrac::{gain_overlap, Bits, Dct4, Gain, Planes, Vlc};
use std::sync::OnceLock;

/// Dictionnaires des raies : (symbole + 31, longueur), longueurs croissantes ; tailles ci-dessous.
#[rustfmt::skip]
const HUFF: [(u8, u8); 139] = [
    (31, 1), (32, 3), (33, 3), (34, 4), (35, 4), (36, 5), (37, 5), (38, 5), (39, 5),
    (31, 1), (32, 3), (30, 3), (33, 3), (29, 3),
    (31, 1), (32, 3), (30, 3), (33, 4), (29, 4), (34, 4), (28, 4),
    (31, 1), (32, 3), (30, 3), (33, 4), (29, 4), (34, 5), (28, 5), (35, 5), (27, 5),
    (31, 2), (32, 3), (30, 3), (33, 4), (29, 4), (34, 4), (28, 4), (38, 4), (24, 4), (35, 5),
    (27, 5), (36, 6), (26, 6), (37, 6), (25, 6),
    (31, 3), (32, 4), (30, 4), (33, 4), (29, 4), (34, 4), (28, 4), (46, 4), (16, 4), (35, 5), (27, 5), (36, 5),
    (26, 5), (37, 5), (25, 5), (38, 6), (24, 6), (39, 6), (23, 6), (40, 6), (22, 6), (41, 6), (21, 6), (42, 7),
    (20, 7), (43, 7), (19, 7), (44, 7), (18, 7), (45, 7), (17, 7),
    (31, 3), (62, 4), (0, 4), (32, 5), (30, 5), (33, 5), (29, 5), (34, 5), (28, 5), (35, 5), (27, 5), (36, 5),
    (26, 5), (37, 6), (25, 6), (38, 6), (24, 6), (39, 6), (23, 6), (40, 6), (22, 6), (41, 6), (21, 6), (42, 6),
    (20, 6), (43, 6), (19, 6), (44, 6), (18, 6), (45, 7), (17, 7), (46, 7), (16, 7), (47, 7), (15, 7), (48, 7),
    (14, 7), (49, 7), (13, 7), (50, 7), (12, 7), (51, 7), (11, 7), (52, 8), (10, 8), (53, 8), (9, 8), (54, 8),
    (8, 8), (55, 8), (7, 8), (56, 8), (6, 8), (57, 8), (5, 8), (58, 8), (4, 8), (59, 8), (3, 8), (60, 8),
    (2, 8), (61, 8), (1, 8),
];
const HUFF_SIZES: [usize; 7] = [9, 5, 7, 9, 15, 31, 63];
/// Bits par valeur en longueur fixe, par pas de quantification.
const FIXED_BITS: [u32; 8] = [0, 4, 3, 3, 4, 4, 5, 6];
/// Pas 1 : deux valeurs par code.
const PAIR_FIXED: [i32; 4] = [0, 1, -2, -1];
const PAIR_VLC: [(i32, i32); 9] = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)];
/// Plus grande valeur quantifiée + ½, par pas.
const MAX_QUANT: [f32; 8] = [0.0, 1.5, 2.5, 3.5, 4.5, 7.5, 15.5, 31.5];
const SUBBAND: [usize; 33] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 896, 1024,
];
/// Matrices de la stéréo jointe : poids des deux canaux transmis, par sélecteur.
const MATRIX: [(f32, f32); 4] = [(0.0, 2.0), (2.0, 2.0), (0.0, 0.0), (1.0, 1.0)];
/// Moitié du filtre miroir en quadrature de 48 coefficients (symétrique).
#[rustfmt::skip]
const QMF_HALF: [f32; 24] = [
    -0.00001461907, -0.00009205479, -0.000056157569, 0.00030117269, 0.0002422519, -0.00085293897,
    -0.0005205574, 0.0020340169, 0.00078333891, -0.0042153862, -0.00075614988, 0.0078402944,
    -0.000061169922, -0.01344162, 0.0024626821, 0.021736089, -0.007801671, -0.034090221,
    0.01880949, 0.054326009, -0.043596379, -0.099384367, 0.13207909, 0.46424159,
];

struct Tables {
    vlc: [Vlc; 7],
    window: [f32; 512],
    qmf: [f32; 48],
    /// Facteurs d'échelle : 2^((i - 15) / 3).
    sf: [f32; 64],
    dct: Dct4,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut at = 0;
        let vlc = std::array::from_fn(|t| {
            let e = &HUFF[at..at + HUFF_SIZES[t]];
            at += HUFF_SIZES[t];
            let mut counts = [0u8; 8];
            for &(_, l) in e {
                counts[l as usize - 1] += 1;
            }
            let syms: Vec<u8> = e.iter().map(|x| x.0).collect();
            Vlc::new(&counts, &syms)
        });
        let mut window = [0f32; 512];
        let pi = std::f64::consts::PI;
        for i in 0..128 {
            let j = 255 - i;
            let wi = (((i as f64 + 0.5) / 256.0 - 0.5) * pi).sin() + 1.0;
            let wj = (((j as f64 + 0.5) / 256.0 - 0.5) * pi).sin() + 1.0;
            let w = 0.5 * (wi * wi + wj * wj);
            window[i] = (wi / w) as f32;
            window[511 - i] = window[i];
            window[j] = (wj / w) as f32;
            window[511 - j] = window[j];
        }
        let mut qmf = [0f32; 48];
        for i in 0..24 {
            qmf[i] = QMF_HALF[i] * 2.0;
            qmf[47 - i] = qmf[i];
        }
        Tables { vlc, window, qmf, sf: std::array::from_fn(|i| 2f64.powf((i as f64 - 15.0) / 3.0) as f32), dct: Dct4::new(256) }
    })
}

#[derive(Clone)]
struct Unit {
    /// Moitié en attente de recouvrement, par bande.
    prev: [f32; 1024],
    /// Gain de la trame précédente (appliqué maintenant) par bande.
    gain: [Gain; 4],
    /// Mémoires des trois filtres de synthèse.
    delay: [[f32; 46]; 3],
}

impl Unit {
    fn new() -> Unit {
        Unit { prev: [0.0; 1024], gain: [Gain::default(); 4], delay: [[0.0; 46]; 3] }
    }
}

#[derive(Clone)]
pub struct Dec {
    channels: usize,
    joint: bool,
    units: [Unit; 2],
    /// Stéréo jointe : sélecteurs de matrice par bande (précédent, courant, suivant) et pondérations retardées.
    mat: [[u8; 4]; 3],
    weight: [(bool, u8); 3],
    /// Bits lus dans la dernière trame (toutes unités).
    pub bits: usize,
}

/// Raies quantifiées : `n` valeurs avec le pas `sel`, en longueur fixe ou variable.
fn read_coefs(b: &mut Bits, t: &Tables, sel: usize, fixed: bool, out: &mut [i32], n: usize) {
    if sel == 1 {
        for i in 0..n / 2 {
            let (x, y) = if fixed {
                let c = b.get(4) as usize;
                (PAIR_FIXED[c >> 2], PAIR_FIXED[c & 3])
            } else {
                PAIR_VLC[(t.vlc[0].read(b) as usize).wrapping_sub(31).min(8)]
            };
            out[2 * i] = x;
            out[2 * i + 1] = y;
        }
        if n & 1 != 0 {
            out[n - 1] = 0;
        }
    } else if fixed {
        for o in &mut out[..n] {
            *o = b.sget(FIXED_BITS[sel]);
        }
    } else {
        for o in &mut out[..n] {
            *o = t.vlc[sel - 1].read(b) as i32 - 31;
        }
    }
}

/// Synthèse d'un étage : deux demi-bandes de `n` échantillons vers 2n. `out` distinct des entrées.
fn iqmf(win: &[f32; 48], lo: &[f32], hi: &[f32], out: &mut [f32], delay: &mut [f32; 46]) {
    let n = lo.len();
    let mut tmp = [0f32; 46 + 1024];
    tmp[..46].copy_from_slice(delay);
    for i in 0..n {
        tmp[46 + 2 * i] = lo[i] + hi[i];
        tmp[46 + 2 * i + 1] = lo[i] - hi[i];
    }
    for j in 0..n {
        let p = &tmp[2 * j..2 * j + 48];
        let (mut s1, mut s2) = (0f32, 0f32);
        for i in 0..24 {
            s1 += p[2 * i] * win[2 * i];
            s2 += p[2 * i + 1] * win[2 * i + 1];
        }
        out[2 * j] = s2;
        out[2 * j + 1] = s1;
    }
    delay.copy_from_slice(&tmp[2 * n..2 * n + 46]);
}

impl Dec {
    pub fn new(channels: usize, joint: bool) -> Dec {
        let mut d = Dec { channels, joint: joint && channels == 2, units: [Unit::new(), Unit::new()], mat: [[3; 4]; 3], weight: [(false, 7); 3], bits: 0 };
        d.reset();
        d
    }
    pub fn reset(&mut self) {
        self.units = [Unit::new(), Unit::new()];
        self.mat = [[3; 4]; 3];
        self.weight = [(false, 7); 3];
    }

    /// Une unité de son : en-tête, gain, composantes tonales, raies, puis les 4 bandes en temps.
    fn unit(&mut self, b: &mut Bits, c: usize, second: bool, out: &mut [f32]) -> bool {
        let t = tables();
        let ok = if second { b.get(2) == 3 } else { b.get(6) == 0x28 };
        if !ok {
            return false;
        }
        let bands = b.get(2) as usize;
        let mut next = [Gain::default(); 4];
        for g in &mut next[..=bands] {
            g.n = b.get(3) as usize;
            for j in 0..g.n {
                g.lev[j] = b.get(4) as u8;
                g.loc[j] = b.get(5) as u8;
                if j > 0 && g.loc[j] <= g.loc[j - 1] {
                    return false;
                }
            }
        }
        let mut spec = [0f32; 1024];
        let mut q = [0i32; 128];
        // Composantes tonales : groupes de raies isolées, ajoutées au spectre.
        let groups = b.get(5);
        let mut tonal: Vec<(usize, usize, [f32; 8])> = Vec::new();
        if groups > 0 {
            let sel = b.get(2);
            if sel == 2 {
                return false;
            }
            let mut fixed = sel & 1 != 0;
            for _ in 0..groups {
                let mut flags = [false; 4];
                for f in &mut flags[..=bands] {
                    *f = b.bit();
                }
                let width = b.get(3) as usize + 1;
                let step = b.get(3) as usize;
                if step <= 1 {
                    return false;
                }
                if sel == 3 {
                    fixed = b.bit();
                }
                for blk in 0..(bands + 1) * 4 {
                    if !flags[blk >> 2] {
                        continue;
                    }
                    for _ in 0..b.get(3) {
                        let sf = b.get(6) as usize;
                        if tonal.len() >= 64 {
                            return false;
                        }
                        let pos = blk * 64 + b.get(6) as usize;
                        let n = width.min(1024 - pos);
                        let scale = t.sf[sf] / MAX_QUANT[step];
                        read_coefs(b, t, step, fixed, &mut q, n);
                        let mut v = [0f32; 8];
                        for (o, &m) in v.iter_mut().zip(&q[..n]) {
                            *o = m as f32 * scale;
                        }
                        tonal.push((pos, n, v));
                    }
                }
            }
        }
        // Spectre par sous-bandes : pas, facteur d'échelle, raies.
        let subs = b.get(5) as usize + 1;
        let fixed = b.bit();
        let mut steps = [0usize; 32];
        for s in &mut steps[..subs] {
            *s = b.get(3) as usize;
        }
        let mut sfi = [0usize; 32];
        for i in 0..subs {
            if steps[i] != 0 {
                sfi[i] = b.get(6) as usize;
            }
        }
        for i in 0..subs {
            if steps[i] == 0 {
                continue;
            }
            let (lo, hi) = (SUBBAND[i], SUBBAND[i + 1]);
            read_coefs(b, t, steps[i], fixed, &mut q, hi - lo);
            let scale = t.sf[sfi[i]] / MAX_QUANT[steps[i]];
            for (o, &m) in spec[lo..hi].iter_mut().zip(&q) {
                *o = m as f32 * scale;
            }
        }
        if b.bad() {
            return false;
        }
        self.bits += b.pos;
        for (pos, n, v) in &tonal {
            for j in 0..*n {
                spec[pos + j] += v[j];
            }
        }
        let u = &mut self.units[c];
        let mut buf = [0f32; 512];
        for band in 0..4 {
            let s = &mut spec[band * 256..band * 256 + 256];
            if s.iter().any(|x| *x != 0.0) {
                // Bandes impaires : spectre retourné par les filtres.
                if band & 1 != 0 {
                    s.reverse();
                }
                t.dct.imdct(s, &mut buf);
                for (x, w) in buf.iter_mut().zip(&t.window) {
                    *x *= -w / 32768.0;
                }
            } else {
                buf.fill(0.0);
            }
            let r = band * 256..band * 256 + 256;
            gain_overlap(4, 3, &buf, &mut u.prev[r.clone()], &u.gain[band], &next[band], &mut out[r]);
        }
        u.gain = next;
        true
    }

    /// Décode une trame : 1024 échantillons par canal. Faux : trame illisible.
    pub fn decode(&mut self, data: &[u8], out: &mut Planes) -> bool {
        let t = tables();
        let mut sub = [[0f32; 1024]; 2];
        self.bits = 0;
        if self.joint {
            let mut b = Bits::new(data);
            if !self.unit(&mut b, 0, false, &mut sub[0]) {
                return false;
            }
            // Seconde unité écrite à l'envers depuis la fin de la trame, après des octets de bourrage.
            let rev: Vec<u8> = data.iter().rev().copied().collect();
            let skip = rev.iter().take_while(|x| **x == 0xF8).count();
            if skip + 4 > rev.len() {
                return false;
            }
            let mut b = Bits::new(&rev[skip..]);
            self.weight = [self.weight[1], self.weight[2], (b.bit(), b.get(3) as u8)];
            self.mat[0] = self.mat[1];
            self.mat[1] = self.mat[2];
            for m in &mut self.mat[2] {
                *m = b.get(2) as u8;
            }
            if !self.unit(&mut b, 1, true, &mut sub[1]) {
                return false;
            }
            let (l, r) = sub.split_at_mut(1);
            unmatrix(&mut l[0], &mut r[0], &self.mat[0], &self.mat[1]);
            weighting(&mut l[0], &mut r[0], &self.weight);
        } else {
            let n = data.len() / self.channels;
            for c in 0..self.channels {
                let mut b = Bits::new(&data[c * n..(c + 1) * n]);
                if !self.unit(&mut b, c, false, &mut sub[c]) {
                    return false;
                }
            }
        }
        for c in 0..self.channels {
            let (s, d) = (&sub[c], &mut self.units[c].delay);
            let (mut lo, mut hi) = ([0f32; 512], [0f32; 512]);
            iqmf(&t.qmf, &s[..256], &s[256..512], &mut lo, &mut d[0]);
            iqmf(&t.qmf, &s[768..], &s[512..768], &mut hi, &mut d[1]);
            iqmf(&t.qmf, &lo, &hi, &mut out[c][..1024], &mut d[2]);
        }
        true
    }
}

/// Stéréo jointe : retrouve gauche et droite à partir des deux canaux transmis, bande par bande.
/// Changement de sélecteur : passage progressif sur 8 échantillons.
fn unmatrix(a: &mut [f32], b: &mut [f32], prev: &[u8; 4], now: &[u8; 4]) {
    for band in 0..4 {
        let (s1, s2) = (prev[band] as usize, now[band] as usize);
        let r = band * 256..band * 256 + 256;
        let (a, b) = (&mut a[r.clone()], &mut b[r]);
        let mut i = 0;
        if s1 != s2 {
            let (p, n) = (MATRIX[s1], MATRIX[s2]);
            while i < 8 {
                let k = i as f32 * 0.125;
                let (c1, c2) = (a[i], b[i]);
                let x = c1 * (p.0 + k * (n.0 - p.0)) + c2 * (p.1 + k * (n.1 - p.1));
                a[i] = x;
                b[i] = c1 * 2.0 - x;
                i += 1;
            }
        }
        for i in i..256 {
            let (c1, c2) = (a[i], b[i]);
            (a[i], b[i]) = match s2 {
                0 => (c2 * 2.0, (c1 - c2) * 2.0),
                1 => ((c1 + c2) * 2.0, c2 * -2.0),
                _ => (c1 + c2, c1 - c2),
            };
        }
    }
}

fn weights(w: (bool, u8)) -> (f32, f32) {
    if w.1 == 7 {
        return (1.0, 1.0);
    }
    let a = w.1 as f32 / 7.0;
    let b = (2.0 - a * a).sqrt();
    if w.0 {
        (b, a)
    } else {
        (a, b)
    }
}

/// Pondération des canaux dans les trois bandes hautes, de l'ancienne valeur vers la suivante.
fn weighting(a: &mut [f32], b: &mut [f32], w: &[(bool, u8); 3]) {
    if w[0].1 == 7 && w[1].1 == 7 {
        return;
    }
    let (w0, w1) = (weights(w[0]), weights(w[1]));
    for band in 1..4 {
        for i in 0..256 {
            let j = band * 256 + i;
            let (x, y) = if i < 8 {
                let k = i as f32 * 0.125;
                (w0.0 + k * (w0.1 - w0.0), w1.0 + k * (w1.1 - w1.0))
            } else {
                (w1.0, w1.1)
            };
            a[j] *= x;
            b[j] *= y;
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn huffman_tables_complete() {
        let t = tables();
        for (i, v) in t.vlc.iter().enumerate() {
            assert_eq!(v.len(), HUFF_SIZES[i]);
            assert_eq!(v.kraft(), 1 << v.max_len(), "table {i}");
        }
        assert_eq!(HUFF_SIZES.iter().sum::<usize>(), HUFF.len());
    }

    /// Fenêtre de synthèse : avec la fenêtre d'analyse a[i] = sin((i + ½)π/256 - π/2) + 1, la somme des
    /// produits aux deux positions miroirs vaut 2 (reconstruction avec recouvrement).
    #[test]
    fn window_reconstruction() {
        let t = tables();
        let pi = std::f64::consts::PI;
        let a = |i: usize| (((i as f64 + 0.5) / 256.0 - 0.5) * pi).sin() + 1.0;
        for i in 0..256 {
            let j = 255 - i;
            let s = t.window[i] as f64 * a(i) + t.window[j] as f64 * a(j);
            assert!((s - 2.0).abs() < 1e-5, "{i} : {s}");
            assert_eq!(t.window[i], t.window[511 - i]);
        }
    }

    /// Un étage d'analyse (filtre prototype et son miroir, décimés par 2) suivi de la synthèse rend le signal.
    #[test]
    fn qmf_roundtrip() {
        let t = tables();
        let n = 512;
        let mut s = 5u32;
        let x: Vec<f32> = (0..2 * n + 96)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect();
        let h: Vec<f32> = t.qmf.iter().map(|v| v * 0.5).collect();
        let mut best = 0f64;
        for phase in 0..2usize {
            for sign in [1f32, -1.0] {
                let (mut lo, mut hi) = (vec![0f32; n], vec![0f32; n]);
                for j in 0..n {
                    for k in 0..48 {
                        let v = x[2 * j + phase + 47 - k] * h[k];
                        lo[j] += v;
                        hi[j] += if k & 1 == 0 { v } else { -v } * sign;
                    }
                }
                let mut out = vec![0f32; 2 * n];
                let mut d = [0f32; 46];
                iqmf(&t.qmf, &lo, &hi, &mut out, &mut d);
                // Meilleur alignement : corrélation normalisée.
                for lag in 0..96usize {
                    let (mut c, mut e1, mut e2) = (0f64, 0f64, 0f64);
                    for i in 200..2 * n - 100 {
                        let (a, b) = (out[i] as f64, x[i + lag - 0] as f64);
                        c += a * b;
                        e1 += a * a;
                        e2 += b * b;
                    }
                    let r = c / (e1 * e2).sqrt();
                    if r > best {
                        best = r;
                        // Amplitude conservée.
                        if r > 0.999 {
                            assert!(((e1 / e2).sqrt() - 1.0).abs() < 0.01, "gain {}", (e1 / e2).sqrt());
                        }
                    }
                }
            }
        }
        assert!(best > 0.9999, "corrélation {best}");
    }

    /// Trame mono fabriquée : une seule raie non nulle (sous-bande `sb`, rang `k` dans la sous-bande),
    /// codée en longueur fixe sur 6 bits.
    pub fn one_line(sb: usize, k: usize, value: u32) -> Vec<u8> {
        use crate::psp::hle::atrac::tests::Wr;
        let mut w = Wr::default();
        w.put(0x28, 6);
        w.put(3, 2);
        w.put(0, 3 * 4);
        w.put(0, 5);
        w.put(sb as u32, 5);
        w.put(1, 1);
        for i in 0..=sb {
            w.put(if i == sb { 7 } else { 0 }, 3);
        }
        w.put(40, 6);
        for i in 0..SUBBAND[sb + 1] - SUBBAND[sb] {
            w.put(if i == k { value } else { 0 }, 6);
        }
        w.pad(152)
    }

    /// Oracle indépendant du décodeur de référence : une raie de rang p doit s'entendre à la fréquence
    /// (p + ½) / 1024 de la demi-fréquence d'échantillonnage, dans les 4 bandes (ordre des filtres et
    /// retournement des bandes impaires).
    #[test]
    fn spectral_line_frequency() {
        use crate::psp::hle::atrac::tests::dominant;
        for sb in [3usize, 12, 17, 20, 25, 27, 30, 31] {
            let k = 5;
            let p = SUBBAND[sb] + k;
            let mut d = Dec::new(1, false);
            let mut all = Vec::new();
            for _ in 0..6 {
                let mut out = [[0f32; 2048]; 2];
                assert!(d.decode(&one_line(sb, k, 31), &mut out));
                all.extend_from_slice(&out[0][..1024]);
            }
            // Trames identiques : signal périodique, mesuré sur 3 périodes (sur 4, toutes les projections s'annulent).
            let (got, share) = dominant(&all[2048..5120], 1024);
            assert!((got as i32 - p as i32).abs() <= 1, "raie {p} entendue en {got}");
            // Une raie seule près d'une frontière de bande (256, 512, 768) laisse son image de l'autre côté :
            // le banc de filtres ne l'annule que si la bande voisine porte la raie jumelle. Ailleurs, rien.
            let e = crate::psp::hle::atrac::tests::energies(&all[2048..5120], 1024);
            let edge = (p + 128) / 256 * 256;
            let image = (2 * edge).wrapping_sub(p + 1);
            let around = |c: usize| if c < 1024 { e[c.saturating_sub(3)..(c + 4).min(1024)].iter().sum::<f64>() } else { 0.0 };
            let total: f64 = e.iter().sum();
            assert!((around(p) + around(image)) / total > 0.93, "raie {p} : énergie ailleurs que dans la raie et son image");
            assert!(share > 0.55 && (share > 0.93 || p.abs_diff(edge) < 40), "raie {p} : part {share}");
            // Facteur d'échelle 40 (2^(25/3)), valeur pleine : amplitude loin de la saturation et non nulle.
            let peak = all[2048..].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.001 && peak < 0.5, "crête {peak}");
        }
    }

    /// Lecture par morceaux à cheval sur les trames et reprise après un saut : mêmes échantillons.
    #[test]
    fn player_chunks_and_seek() {
        use crate::psp::hle::atrac::Player;
        let frames: Vec<Vec<u8>> = (0..12).map(|i| one_line(10 + i % 5, i % 7, 20 + i as u32)).collect();
        let get = |i: u64| frames.get(i as usize).map(|v| &v[..]);
        let mut a = Player::new(false, 1, 152, false).unwrap();
        let mut whole = vec![0i16; 12 * 1024 * 2];
        for i in 0..12 {
            a.read(i as u64 * 1024, get, &mut whole[i * 2048..(i + 1) * 2048]);
        }
        assert_eq!(a.errors, 0);
        assert!(whole.iter().any(|v| v.abs() > 100));
        let mut b = Player::new(false, 1, 152, false).unwrap();
        let (mut at, mut step) = (0usize, 331usize);
        while at + step <= 12 * 1024 {
            let mut o = vec![0i16; step * 2];
            b.read(at as u64, get, &mut o);
            assert_eq!(o[..], whole[at * 2..(at + step) * 2], "morceau à {at}");
            at += step;
            step = step % 1024 + 97;
        }
        assert!(b.decoded <= 12);
        // Saut : les trames d'amorce redonnent le même son (le recouvrement ne porte que sur une trame,
        // les filtres sur 46 + 23 échantillons).
        let mut c = Player::new(false, 1, 152, false).unwrap();
        let mut o = vec![0i16; 2048];
        c.read(7 * 1024, get, &mut o);
        let worst = o.iter().zip(&whole[7 * 2048..]).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap();
        assert!(worst <= 1, "écart après saut {worst}");
        // Trame absente : silence, puis reprise sans erreur.
        let mut d = Player::new(false, 1, 152, false).unwrap();
        let part = |i: u64| if i == 3 { None } else { frames.get(i as usize).map(|v| &v[..]) };
        let mut o = vec![7i16; 4 * 2048];
        d.read(2 * 1024, part, &mut o);
        assert!(o[2048..4096].iter().all(|v| *v == 0) && d.missing == 1);
        assert!(o[4096..].iter().any(|v| *v != 0));
    }

    /// Matrices : somme et différence rendues telles quelles, sans changement de sélecteur.
    #[test]
    fn joint_stereo_identities() {
        let (mut a, mut b) = (vec![0f32; 1024], vec![0f32; 1024]);
        for i in 0..1024 {
            a[i] = i as f32;
            b[i] = 1.0;
        }
        unmatrix(&mut a, &mut b, &[3, 3, 0, 1], &[3, 3, 0, 1]);
        assert_eq!((a[10], b[10]), (11.0, 9.0));
        assert_eq!((a[600], b[600]), (2.0, 1198.0));
        assert_eq!((a[800], b[800]), (1602.0, -2.0));
        // Pondération neutre : inchangé ; énergie conservée sinon (x² + y² = 2).
        let (x, y) = weights((false, 3));
        assert!((x * x + y * y - 2.0).abs() < 1e-6);
        assert_eq!(weights((true, 7)), (1.0, 1.0));
    }
}
