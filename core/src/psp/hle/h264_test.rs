//! Essais du décodeur H.264 sur de petits flux fabriqués ici : écrivain de bits, codeur arithmétique de
//! la norme (9.3.4, informatif), codeur CAVLC de blocs, et interpolation de référence écrite à part.
use super::h264::*;
use super::h264_rec::{idct_add, luma_mc};
use super::h264_tab::*;

struct W {
    d: Vec<u8>,
    acc: u8,
    n: u32,
}
impl W {
    fn new() -> W {
        W { d: Vec::new(), acc: 0, n: 0 }
    }
    fn u(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.acc = self.acc << 1 | (v >> i & 1) as u8;
            self.n += 1;
            if self.n == 8 {
                self.d.push(self.acc);
                (self.acc, self.n) = (0, 0);
            }
        }
    }
    fn ue(&mut self, v: u32) {
        let len = 32 - (v + 1).leading_zeros();
        self.u(0, len - 1);
        self.u(v + 1, len);
    }
    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { (-2 * v) as u32 });
    }
    fn code(&mut self, c: &str) {
        for b in c.bytes() {
            self.u((b == b'1') as u32, 1);
        }
    }
    fn align(&mut self, bit: u32) {
        while self.n != 0 {
            self.u(bit, 1);
        }
    }
    fn bytes(&mut self, b: &[u8]) {
        assert_eq!(self.n, 0);
        self.d.extend_from_slice(b);
    }
    /// Bit d'arrêt et alignement, puis emballage en unité NAL (octets d'échappement, code de départ).
    fn nal(mut self, hdr: u8, out: &mut Vec<u8>) {
        self.u(1, 1);
        self.align(0);
        self.raw_nal(hdr, out);
    }
    fn raw_nal(self, hdr: u8, out: &mut Vec<u8>) {
        out.extend_from_slice(&[0, 0, 1, hdr]);
        let mut z = 0;
        for &b in &self.d {
            if z >= 2 && b <= 3 {
                out.push(3);
                z = 0;
            }
            out.push(b);
            z = if b == 0 { z + 1 } else { 0 };
        }
    }
}

/// Codeur arithmétique de la norme (9.3.4).
struct Enc {
    w: W,
    low: u32,
    range: u32,
    first: bool,
    out: u32,
    st: [u8; 460],
}
impl Enc {
    fn new(mut w: W, table: usize, qp: i32) -> Enc {
        w.align(1);
        let mut r = Rd::default();
        r.cabac_contexts(table, qp);
        Enc { w, low: 0, range: 510, first: true, out: 0, st: r.st }
    }
    fn put(&mut self, b: u32) {
        if self.first {
            self.first = false;
        } else {
            self.w.u(b, 1);
        }
        while self.out > 0 {
            self.w.u(1 - b, 1);
            self.out -= 1;
        }
    }
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(1);
            } else {
                self.low -= 256;
                self.out += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }
    fn enc(&mut self, c: usize, bin: bool) {
        let s = self.st[c];
        let (p, mps) = ((s >> 1) as usize, s & 1);
        let lps = RANGE_LPS[p][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        if bin as u8 != mps {
            self.low += self.range;
            self.range = lps;
            self.st[c] = TRANS_LPS[p] << 1 | if p == 0 { 1 - mps } else { mps };
        } else {
            self.st[c] = (p.min(61) as u8 + 1) << 1 | mps;
        }
        self.renorm();
    }
    fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put(0);
        } else {
            self.low -= 512;
            self.out += 1;
        }
    }
    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put(self.low >> 9 & 1);
            self.w.u((self.low >> 7 & 3) | 1, 2);
        } else {
            self.renorm();
        }
    }
    /// Après une fin (macrobloc I_PCM) : le codeur repart de zéro, les contextes restent.
    fn restart(&mut self) {
        (self.low, self.range, self.first, self.out) = (0, 510, true, 0);
    }
    /// Bloc de coefficients (7.3.5.3.2), niveaux par position de balayage.
    fn residual(&mut self, cat: usize, inc: usize, max: usize, lev: &[i32]) {
        const SIG: [usize; 5] = [0, 15, 29, 44, 47];
        const ABS: [usize; 5] = [0, 10, 20, 30, 39];
        let nz: Vec<usize> = (0..max).filter(|&i| lev[i] != 0).collect();
        self.enc(85 + cat * 4 + inc, !nz.is_empty());
        let Some(&last) = nz.last() else { return };
        for i in 0..max - 1 {
            let c = if cat == 3 { i.min(2) } else { i };
            self.enc(105 + SIG[cat] + c, lev[i] != 0);
            if lev[i] != 0 {
                self.enc(166 + SIG[cat] + c, i == last);
                if i == last {
                    break;
                }
            }
        }
        let (mut eq1, mut gt1) = (0usize, 0usize);
        for &i in nz.iter().rev() {
            let a = lev[i].unsigned_abs() - 1;
            let c0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            self.enc(227 + ABS[cat] + c0, a > 0);
            if a > 0 {
                let c1 = 227 + ABS[cat] + 5 + gt1.min(4 - (cat == 3) as usize);
                for _ in 1..a.min(14) {
                    self.enc(c1, true);
                }
                if a < 14 {
                    self.enc(c1, false);
                } else {
                    let (mut suf, mut k) = (a - 14, 0);
                    while suf >= 1 << k {
                        self.bypass(true);
                        suf -= 1 << k;
                        k += 1;
                    }
                    self.bypass(false);
                    while k > 0 {
                        k -= 1;
                        self.bypass(suf >> k & 1 != 0);
                    }
                }
                gt1 += 1;
            } else {
                eq1 += 1;
            }
            self.bypass(lev[i] < 0);
        }
    }
}

/// Bloc de coefficients en CAVLC (9.2), à l'envers du décodeur.
fn cavlc_block(w: &mut W, nc: i32, max: usize, lev: &[i32]) {
    let nz: Vec<usize> = (0..max).filter(|&i| lev[i] != 0).collect();
    let total = nz.len();
    let mut t1 = 0;
    for &i in nz.iter().rev() {
        if lev[i].abs() != 1 || t1 == 3 {
            break;
        }
        t1 += 1;
    }
    let tab = match nc {
        -1 => 4,
        0..=1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        _ => 3,
    };
    w.code(COEFF_TOKEN[tab].iter().find(|e| e.0 as usize == t1 && e.1 as usize == total).unwrap().2);
    if total == 0 {
        return;
    }
    let mut sl = if total > 10 && t1 < 3 { 1 } else { 0 };
    for k in 0..total {
        let level = lev[nz[total - 1 - k]];
        if k < t1 {
            w.u((level < 0) as u32, 1);
            continue;
        }
        let mut code = if level > 0 { 2 * level - 2 } else { -2 * level - 1 } as u32;
        if k == t1 && t1 < 3 {
            code -= 2;
        }
        if sl == 0 {
            if code < 14 {
                w.u(1, code + 1);
            } else if code < 30 {
                w.u(1, 15);
                w.u(code - 14, 4);
            } else {
                w.u(1, 16);
                w.u(code - 30, 12);
            }
        } else if code >> sl < 15 {
            w.u(1, (code >> sl) + 1);
            w.u(code & ((1 << sl) - 1), sl);
        } else {
            w.u(1, 16);
            w.u(code - (15 << sl), 12);
        }
        if sl == 0 {
            sl = 1;
        }
        if level.abs() > (3 << (sl - 1)) && sl < 6 {
            sl += 1;
        }
    }
    let mut zeros = nz[total - 1] + 1 - total;
    if total < max {
        w.code(if nc == -1 { TOTAL_ZEROS_DC[total - 1][zeros] } else { TOTAL_ZEROS[total - 1][zeros] });
    }
    for k in 0..total - 1 {
        if zeros == 0 {
            break;
        }
        let run = nz[total - 1 - k] - nz[total - 2 - k] - 1;
        w.code(RUN_BEFORE[zeros.min(7) - 1][run]);
        zeros -= run;
    }
}

/// Suite pseudo-aléatoire reproductible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

#[derive(Clone)]
struct Cfg {
    mbw: u32,
    mbh: u32,
    cabac: bool,
    poc_type: u32,
    num_ref: u32,
    weighted: bool,
    bipred: u32,
}
impl Cfg {
    fn new(mbw: u32, mbh: u32) -> Cfg {
        Cfg { mbw, mbh, cabac: false, poc_type: 2, num_ref: 1, weighted: false, bipred: 0 }
    }
    /// Jeux de paramètres de séquence et d'image.
    fn params(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = W::new();
        w.u(77, 8);
        w.u(0x40, 8);
        w.u(30, 8);
        w.ue(0);
        w.ue(4);
        w.ue(self.poc_type);
        if self.poc_type == 0 {
            w.ue(4);
        }
        w.ue(self.num_ref);
        w.u(0, 1);
        w.ue(self.mbw - 1);
        w.ue(self.mbh - 1);
        w.u(0b1100, 4);
        w.nal(0x67, &mut out);
        let mut w = W::new();
        w.ue(0);
        w.ue(0);
        w.u(self.cabac as u32, 1);
        w.u(0, 1);
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.u(self.weighted as u32, 1);
        w.u(self.bipred, 2);
        w.se(0);
        w.se(0);
        w.se(0);
        w.u(0b100, 3);
        w.nal(0x68, &mut out);
        out
    }
}

/// En-tête de tranche à écrire : type 0 P, 1 B, 2 I.
#[derive(Clone, Default)]
struct Sh {
    ty: u32,
    idr: bool,
    ref_idc: u8,
    frame_num: u32,
    poc: u32,
    first_mb: u32,
    spatial: bool,
    nref: Option<[u32; 2]>,
    reorder: [Vec<(u32, u32)>; 2],
    /// Dénominateur puis, par liste et par référence, (poids, décalage) de luma.
    weights: Option<(u32, [Vec<(i32, i32)>; 2])>,
    mmco: Vec<Vec<u32>>,
    long_ref: bool,
    deblock: bool,
}
impl Sh {
    fn write(&self, c: &Cfg) -> W {
        let mut w = W::new();
        w.ue(self.first_mb);
        w.ue(self.ty);
        w.ue(0);
        w.u(self.frame_num, 8);
        if self.idr {
            w.ue(0);
        }
        if c.poc_type == 0 {
            w.u(self.poc, 8);
        }
        let lists = if self.ty == 1 { 2 } else { 1 };
        if self.ty == 1 {
            w.u(self.spatial as u32, 1);
        }
        if self.ty != 2 {
            w.u(self.nref.is_some() as u32, 1);
            if let Some(n) = self.nref {
                for l in 0..lists {
                    w.ue(n[l] - 1);
                }
            }
            for l in 0..lists {
                w.u(!self.reorder[l].is_empty() as u32, 1);
                if !self.reorder[l].is_empty() {
                    for &(op, v) in &self.reorder[l] {
                        w.ue(op);
                        w.ue(v);
                    }
                    w.ue(3);
                }
            }
            if (c.weighted && self.ty == 0) || (c.bipred == 1 && self.ty == 1) {
                let (denom, t) = self.weights.as_ref().unwrap();
                w.ue(*denom);
                w.ue(0);
                for l in t.iter().take(lists) {
                    for &(wt, o) in l {
                        w.u(1, 1);
                        w.se(wt);
                        w.se(o);
                        w.u(0, 1);
                    }
                }
            }
        }
        if self.ref_idc != 0 {
            if self.idr {
                w.u(0, 1);
                w.u(self.long_ref as u32, 1);
            } else {
                w.u(!self.mmco.is_empty() as u32, 1);
                if !self.mmco.is_empty() {
                    for op in &self.mmco {
                        for &v in op {
                            w.ue(v);
                        }
                    }
                    w.ue(0);
                }
            }
        }
        if c.cabac && self.ty != 2 {
            w.ue(0);
        }
        w.se(0);
        w.ue(!self.deblock as u32);
        if self.deblock {
            w.se(0);
            w.se(0);
        }
        w
    }
    fn hdr(&self) -> u8 {
        self.ref_idc << 5 | if self.idr { 5 } else { 1 }
    }
}

/// Image décodée sans marges : (compteur d'ordre, luma, Cb, Cr).
type Out = (i32, Vec<u8>, Vec<u8>, Vec<u8>);
fn outputs(d: &mut Decoder, v: &mut Vec<Out>) {
    while let Some(f) = d.output() {
        let plane = |p: &[u8], s: usize, w: usize, h: usize| (0..h).flat_map(|y| p[y * s..y * s + w].to_vec()).collect::<Vec<u8>>();
        v.push((f.poc, plane(f.y, f.ys, f.w, f.h), plane(f.cb, f.cs, f.w / 2, f.h / 2), plane(f.cr, f.cs, f.w / 2, f.h / 2)));
    }
}
fn decode_all(units: &[Vec<u8>]) -> Vec<Out> {
    let mut d = Decoder::new();
    let mut v = Vec::new();
    for u in units {
        d.decode(u);
        outputs(&mut d, &mut v);
    }
    d.flush();
    outputs(&mut d, &mut v);
    assert_eq!(d.errors, 0);
    v
}

/// Image de macroblocs I_PCM : échantillons (luma 16×16 puis Cb, Cr 8×8) par macrobloc.
fn pcm_picture(c: &Cfg, s: &Sh, mbs: &[[u8; 384]]) -> Vec<u8> {
    let mut out = if s.idr { c.params() } else { Vec::new() };
    let mut w = s.write(c);
    assert!(!c.cabac);
    for m in mbs {
        if s.ty != 2 {
            w.ue(0);
        }
        w.ue([30, 48, 25][s.ty as usize]);
        w.align(0);
        w.bytes(m);
    }
    w.nal(s.hdr(), &mut out);
    out
}
fn random_mbs(seed: u64, n: usize) -> Vec<[u8; 384]> {
    let mut r = Rng(seed);
    // Bruit lissé : l'interpolation y reste loin de la saturation.
    (0..n).map(|_| std::array::from_fn(|i| (96 + (r.next() % 64) + (i as u32 % 16)) as u8)).collect()
}
fn flat_mbs(v: u8, n: usize) -> Vec<[u8; 384]> {
    vec![[v; 384]; n]
}
/// Plans attendus d'une image de macroblocs I_PCM.
fn planes(c: &Cfg, mbs: &[[u8; 384]]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w, h) = ((c.mbw * 16) as usize, (c.mbh * 16) as usize);
    let (mut y, mut cb, mut cr) = (vec![0; w * h], vec![0; w * h / 4], vec![0; w * h / 4]);
    for (i, m) in mbs.iter().enumerate() {
        let (mx, my) = (i % c.mbw as usize, i / c.mbw as usize);
        for r in 0..16 {
            y[(my * 16 + r) * w + mx * 16..][..16].copy_from_slice(&m[r * 16..r * 16 + 16]);
        }
        for r in 0..8 {
            cb[(my * 8 + r) * w / 2 + mx * 8..][..8].copy_from_slice(&m[256 + r * 8..264 + r * 8]);
            cr[(my * 8 + r) * w / 2 + mx * 8..][..8].copy_from_slice(&m[320 + r * 8..328 + r * 8]);
        }
    }
    (y, cb, cr)
}

/// Interpolation de luma de référence (8.4.2.2.1), échantillon par échantillon, bords répétés ;
/// le demi-pixel central y passe par les colonnes, à l'inverse du décodeur.
fn ref_luma(p: &[u8], w: i32, h: i32, x: i32, y: i32, mv: [i32; 2]) -> u8 {
    let g = |x: i32, y: i32| p[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as i32;
    let (x, y, fx, fy) = (x + (mv[0] >> 2), y + (mv[1] >> 2), mv[0] & 3, mv[1] & 3);
    let b1 = |x: i32, y: i32| g(x - 2, y) - 5 * g(x - 1, y) + 20 * g(x, y) + 20 * g(x + 1, y) - 5 * g(x + 2, y) + g(x + 3, y);
    let h1 = |x: i32, y: i32| g(x, y - 2) - 5 * g(x, y - 1) + 20 * g(x, y) + 20 * g(x, y + 1) - 5 * g(x, y + 2) + g(x, y + 3);
    let c = |v: i32| v.clamp(0, 255);
    let (b, hh) = (|x: i32, y: i32| c((b1(x, y) + 16) >> 5), |x: i32, y: i32| c((h1(x, y) + 16) >> 5));
    let j = c((h1(x - 2, y) - 5 * h1(x - 1, y) + 20 * h1(x, y) + 20 * h1(x + 1, y) - 5 * h1(x + 2, y) + h1(x + 3, y) + 512) >> 10);
    let a = |p: i32, q: i32| (p + q + 1) >> 1;
    (match (fx, fy) {
        (0, 0) => g(x, y),
        (1, 0) => a(g(x, y), b(x, y)),
        (2, 0) => b(x, y),
        (3, 0) => a(g(x + 1, y), b(x, y)),
        (0, 1) => a(g(x, y), hh(x, y)),
        (0, 2) => hh(x, y),
        (0, 3) => a(g(x, y + 1), hh(x, y)),
        (1, 1) => a(b(x, y), hh(x, y)),
        (2, 1) => a(b(x, y), j),
        (3, 1) => a(b(x, y), hh(x + 1, y)),
        (1, 2) => a(hh(x, y), j),
        (2, 2) => j,
        (3, 2) => a(j, hh(x + 1, y)),
        (1, 3) => a(hh(x, y), b(x, y + 1)),
        (2, 3) => a(j, b(x, y + 1)),
        _ => a(hh(x + 1, y), b(x, y + 1)),
    }) as u8
}
fn ref_chroma(p: &[u8], w: i32, h: i32, x: i32, y: i32, mv: [i32; 2]) -> u8 {
    let g = |x: i32, y: i32| p[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as i32;
    let (x, y, fx, fy) = (x + (mv[0] >> 3), y + (mv[1] >> 3), mv[0] & 7, mv[1] & 7);
    (((8 - fx) * (8 - fy) * g(x, y) + fx * (8 - fy) * g(x + 1, y) + (8 - fx) * fy * g(x, y + 1) + fx * fy * g(x + 1, y + 1) + 32) >> 6) as u8
}
/// Image prédite attendue : un vecteur par macrobloc (ou par moitié avec `halves`).
fn predicted(c: &Cfg, r: &(Vec<u8>, Vec<u8>, Vec<u8>), mv: impl Fn(usize, usize, usize) -> [i32; 2]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w, h) = ((c.mbw * 16) as i32, (c.mbh * 16) as i32);
    let at = |x: i32, y: i32| mv((y / 16 * c.mbw as i32 + x / 16) as usize, (x % 16) as usize, (y % 16) as usize);
    let y = (0..w * h).map(|i| ref_luma(&r.0, w, h, i % w, i / w, at(i % w, i / w))).collect();
    let ch = |p: &[u8]| (0..w * h / 4).map(|i| ref_chroma(p, w / 2, h / 2, i % (w / 2), i / (w / 2), at(i % (w / 2) * 2, i / (w / 2) * 2))).collect();
    (y, ch(&r.1), ch(&r.2))
}

#[test]
fn bits_and_golomb() {
    let mut w = W::new();
    let vals = [0u32, 1, 2, 7, 8, 255, 65535, 1_000_000];
    for &v in &vals {
        w.ue(v);
        w.se(v as i32 % 1000 - 500);
    }
    w.u(0x1234_5678, 32);
    w.u(1, 1);
    w.align(0);
    let mut r = Rd::default();
    // Les octets d'échappement sont retirés au chargement.
    let mut n = Vec::new();
    W { d: w.d.clone(), acc: 0, n: 0 }.raw_nal(0, &mut n);
    r.load(&n[4..]);
    assert_eq!(r.buf, w.d);
    for &v in &vals {
        assert_eq!(r.ue(), v);
        assert_eq!(r.se(), v as i32 % 1000 - 500);
    }
    assert_eq!(r.u(32), 0x1234_5678);
    assert!(!r.more());
    assert!(!r.over());
    let mut r = Rd::default();
    r.load(&[0, 0, 3, 0, 0, 3, 1, 0x80]);
    assert_eq!(r.buf, [0, 0, 0, 0, 1, 0x80]);
    assert!(r.more());
}

#[test]
fn cabac_engine() {
    // Décisions avec contexte, équiprobables et de fin, mêlées, pour plusieurs QP de départ.
    for seed in 0..40u64 {
        let mut rng = Rng(seed);
        let qp = (seed % 52) as i32;
        let mut e = Enc::new(W::new(), (seed % 4) as usize, qp);
        let n = 200 + seed as usize * 37;
        let mut ops = Vec::new();
        for _ in 0..n {
            let k = rng.next();
            // Symboles biaisés : les contextes parcourent toute la table d'états.
            let (ctx, bin) = ((k >> 8) as usize % 460, (k >> 20) % 16 < (k >> 8) % 17);
            let op = k % 8;
            match op {
                0 => e.bypass(bin),
                1 => e.terminate(false),
                _ => e.enc(ctx, bin),
            }
            ops.push((op, ctx, bin));
        }
        e.terminate(true);
        e.w.align(0);
        let mut r = Rd::default();
        r.load(&e.w.d);
        r.cabac_contexts((seed % 4) as usize, qp);
        r.cabac_start();
        for (i, &(op, ctx, bin)) in ops.iter().enumerate() {
            match op {
                0 => assert_eq!(r.bypass() == 1, bin, "graine {seed}, symbole {i}"),
                1 => assert!(!r.terminate(), "graine {seed}, symbole {i}"),
                _ => assert_eq!(r.dec(ctx) == 1, bin, "graine {seed}, symbole {i}"),
            }
        }
        assert!(r.terminate());
        assert!(r.cabac_end_ok(), "graine {seed}");
    }
}

fn random_block(rng: &mut Rng, max: usize, big: bool) -> [i32; 16] {
    let mut lev = [0i32; 16];
    let density = rng.next() % 5;
    for l in lev.iter_mut().take(max) {
        if rng.next() % 4 < density {
            let m = match rng.next() % 8 {
                0..=3 => 1,
                4..=5 => 3,
                6 => 40,
                _ if big => 1500,
                _ => 300,
            };
            *l = (rng.next() % m) as i32 + 1;
            if rng.next() & 1 != 0 {
                *l = -*l;
            }
        }
    }
    lev
}

#[test]
fn cabac_residual_blocks() {
    let mut rng = Rng(7);
    for round in 0..300 {
        let qp = (round % 52) as i32;
        let mut e = Enc::new(W::new(), round % 4, qp);
        let mut blocks = Vec::new();
        for _ in 0..20 {
            let cat = (rng.next() % 5) as usize;
            let max = [16, 15, 16, 4, 15][cat];
            let (inc, lev) = ((rng.next() % 4) as usize, random_block(&mut rng, max, true));
            e.residual(cat, inc, max, &lev);
            blocks.push((cat, inc, max, lev));
        }
        e.terminate(true);
        e.w.align(0);
        let mut r = Rd::default();
        r.load(&e.w.d);
        r.cabac_contexts(round % 4, qp);
        r.cabac_start();
        for (cat, inc, max, lev) in blocks {
            let mut got = [0i32; 16];
            let n = r.residual_cabac(cat, inc, max, &mut got);
            assert_eq!(got, lev);
            assert_eq!(n, lev.iter().filter(|&&v| v != 0).count());
        }
        assert!(r.terminate() && r.cabac_end_ok());
    }
}

#[test]
fn cavlc_residual_blocks() {
    let mut rng = Rng(11);
    for _ in 0..300 {
        let mut w = W::new();
        let mut blocks = Vec::new();
        for _ in 0..20 {
            let (nc, max) = match rng.next() % 6 {
                0 => (-1, 4),
                1 => ((rng.next() % 17) as i32, 15),
                _ => ((rng.next() % 17) as i32, 16),
            };
            let lev = random_block(&mut rng, max, false);
            cavlc_block(&mut w, nc, max, &lev);
            blocks.push((nc, max, lev));
        }
        w.u(1, 1);
        w.align(0);
        let mut r = Rd::default();
        r.load(&w.d);
        for (nc, max, lev) in blocks {
            let mut got = [0i32; 16];
            let n = r.residual_cavlc(nc, max, &mut got).unwrap();
            assert_eq!(got, lev, "nC {nc}, {max} coefficients");
            assert_eq!(n, lev.iter().filter(|&&v| v != 0).count());
        }
        assert!(!r.more() && !r.over());
    }
}

#[test]
fn vlc_tables_are_prefix_codes() {
    // Aucun code n'est préfixe d'un autre ; les tables complètes remplissent tout l'espace des codes (la
    // première de total_zeros laisse libre le code de neuf zéros).
    let check = |codes: Vec<&str>, complete: bool| {
        for (i, a) in codes.iter().enumerate() {
            for b in &codes[i + 1..] {
                assert!(!a.starts_with(b) && !b.starts_with(a), "{a} {b}");
            }
        }
        let kraft: f64 = codes.iter().map(|c| 0.5f64.powi(c.len() as i32)).sum();
        assert!(kraft <= 1.0 && (!complete || kraft == 1.0), "{kraft}");
    };
    for (i, t) in COEFF_TOKEN.iter().enumerate() {
        assert_eq!(t.len(), if i == 4 { 14 } else { 62 });
        check(t.iter().map(|e| e.2).collect(), i == 4);
    }
    for (i, t) in TOTAL_ZEROS.iter().enumerate() {
        assert_eq!(t.len(), 16 - i);
        check(t.to_vec(), i != 0);
    }
    for t in TOTAL_ZEROS_DC {
        check(t.to_vec(), true);
    }
    for t in RUN_BEFORE {
        check(t.to_vec(), false);
    }
    let sorted = |t: &[u8; 48]| {
        let mut v = t.to_vec();
        v.sort();
        v
    };
    assert_eq!(sorted(&CBP_INTRA), (0..48).collect::<Vec<u8>>());
    assert_eq!(sorted(&CBP_INTER), (0..48).collect::<Vec<u8>>());
}

#[test]
fn inverse_transform() {
    // Référence : produit de matrices exact, avec les demis de la norme appliqués en entiers.
    let mut rng = Rng(3);
    for round in 0..2000 {
        let mut c = [0i32; 16];
        for v in c.iter_mut() {
            if round % 3 != 0 || rng.next() % 4 == 0 {
                *v = (rng.next() % 2001) as i32 - 1000;
            }
        }
        if round % 5 == 0 {
            c[1..].fill(0);
        }
        let one = |d: [i32; 4]| {
            let (e0, e1, e2, e3) = (d[0] + d[2], d[0] - d[2], (d[1] >> 1) - d[3], d[1] + (d[3] >> 1));
            [e0 + e3, e1 + e2, e1 - e2, e0 - e3]
        };
        let mut t = [[0i32; 4]; 4];
        for i in 0..4 {
            t[i] = one([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
        }
        let mut pix = [0u8; 16];
        for p in pix.iter_mut() {
            *p = rng.next() as u8;
        }
        let mut want = pix;
        for j in 0..4 {
            let col = one([t[0][j], t[1][j], t[2][j], t[3][j]]);
            for i in 0..4 {
                want[4 * i + j] = (pix[4 * i + j] as i32 + ((col[i] + 32) >> 6)).clamp(0, 255) as u8;
            }
        }
        idct_add(&mut pix, 0, 4, &c);
        assert_eq!(pix, want);
    }
}

#[test]
fn luma_interpolation() {
    let (w, h) = (48i32, 40i32);
    let mut rng = Rng(5);
    let p: Vec<u8> = (0..w * h).map(|_| rng.next() as u8).collect();
    for fy in 0..4 {
        for fx in 0..4 {
            for &(bw, bh) in &[(16usize, 16usize), (8, 8), (4, 4)] {
                let (x, y) = (11usize, 9usize);
                let mut out = [0u8; 256];
                luma_mc(&p, y * w as usize + x, w as usize, fx, fy, bw, bh, &mut out);
                for j in 0..bh {
                    for i in 0..bw {
                        let want = ref_luma(&p, w, h, (x + i) as i32, (y + j) as i32, [fx as i32, fy as i32]);
                        assert_eq!(out[j * 16 + i], want, "fraction ({fx}, {fy}), bloc {bw}, point ({i}, {j})");
                    }
                }
            }
        }
    }
}

#[test]
fn pcm_pictures() {
    // CAVLC : image I, puis image P faite de macroblocs I_PCM ; sorties identiques aux échantillons.
    let c = Cfg::new(3, 2);
    let (a, b) = (random_mbs(1, 6), random_mbs(2, 6));
    let idr = Sh { ty: 2, idr: true, ref_idc: 1, deblock: true, ..Default::default() };
    let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, deblock: true, ..Default::default() };
    let out = decode_all(&[pcm_picture(&c, &idr, &a), pcm_picture(&c, &p, &b)]);
    assert_eq!(out.len(), 2);
    assert_eq!((&out[0].1, &out[0].2, &out[0].3), (&planes(&c, &a).0, &planes(&c, &a).1, &planes(&c, &a).2));
    assert_eq!(out[1].1, planes(&c, &b).0);
    assert_eq!(out[1].0, 2);

    // CABAC : le décodeur arithmétique s'arrête avant chaque macrobloc et repart après.
    let c = Cfg { cabac: true, ..Cfg::new(3, 2) };
    let mut unit = c.params();
    let mut e = Enc::new(idr.write(&c), 0, 26);
    for (i, m) in a.iter().enumerate() {
        // Type : contexte selon les voisins qui ne sont pas intra 4×4, puis décision de fin.
        let inc = (i % 3 > 0) as usize + (i >= 3) as usize;
        e.enc(3 + inc, true);
        e.terminate(true);
        e.w.align(0);
        e.w.bytes(m);
        e.restart();
        e.terminate(i == 5);
    }
    e.w.align(0);
    e.w.raw_nal(idr.hdr(), &mut unit);
    let out = decode_all(&[unit]);
    assert_eq!((&out[0].1, &out[0].2), (&planes(&c, &a).0, &planes(&c, &a).1));
}

#[test]
fn intra16_dc() {
    // Quatre macroblocs intra 16×16 en mode DC ; le premier porte un coefficient continu de 1.
    let c = Cfg::new(2, 2);
    for (dc, want) in [(false, 128u8), (true, 129)] {
        let s = Sh { ty: 2, idr: true, ref_idc: 1, deblock: true, ..Default::default() };
        let mut unit = c.params();
        let mut w = s.write(&c);
        for i in 0..4 {
            w.ue(3);
            w.ue(0);
            w.se(0);
            let mut lev = [0i32; 16];
            lev[0] = (dc && i == 0) as i32;
            cavlc_block(&mut w, 0, 16, &lev);
        }
        w.nal(s.hdr(), &mut unit);
        let out = decode_all(&[unit]);
        // QP 26 : (1 × 13 × 16 + 2) >> 2 = 52 par bloc, soit (52 + 32) >> 6 = 1 de plus par pixel,
        // que les macroblocs suivants reprennent par prédiction.
        assert!(out[0].1.iter().all(|&v| v == want), "{:?}", &out[0].1[..40]);
        assert!(out[0].2.iter().chain(&out[0].3).all(|&v| v == 128));
    }
}

#[test]
fn intra4_and_residual_cavlc_cabac_agree() {
    // La même image intra 4×4 (modes et coefficients tirés au sort) écrite en CAVLC et en CABAC doit
    // donner les mêmes pixels : les deux lecteurs sont indépendants jusqu'à la reconstruction.
    for seed in 0..12u64 {
        let mut imgs = Vec::new();
        for cabac in [false, true] {
            let c = Cfg { cabac, ..Cfg::new(3, 3) };
            let s = Sh { ty: 2, idr: true, ref_idc: 1, deblock: seed % 2 == 0, ..Default::default() };
            let mut rng = Rng(seed + 100);
            let mut unit = c.params();
            let mut w = s.write(&c);
            let mut e = Enc::new(s.write(&c), 0, 26);
            // Par macrobloc : blocs codés (coded_block_pattern), blocs DC de chroma non nuls ; par bloc :
            // nombre de coefficients.
            let (mut cbps, mut nnz, mut nnzc) = (vec![0u32; 9], vec![0u8; 9 * 16], vec![0u8; 9 * 8]);
            let mut dcf = vec![[false; 2]; 9];
            for mb in 0..9usize {
                let (mx, my) = (mb % 3, mb / 3);
                let (av_a, av_b) = (mx > 0, my > 0);
                // Modes : toujours le mode prédit, qui est DC partout (valable sans voisins).
                let cbp = rng.next() % 48;
                let (luma, chroma) = (cbp & 15, cbp >> 4);
                if cabac {
                    // mb_type I_NxN : contexte selon les voisins non intra 4×4 (aucun ici).
                    e.enc(3, false);
                    for _ in 0..16 {
                        e.enc(68, true);
                    }
                    // Chroma DC (mode 0) : les voisins sont aussi à 0.
                    e.enc(64, false);
                    let a = if av_a { cbps[mb - 1] } else { 0xFF };
                    let b = if av_b { cbps[mb - 3] } else { 0xFF };
                    let mut cur = 0;
                    for i in 0..4 {
                        let ca = if i & 1 != 0 { cur >> (i - 1) & 1 == 0 } else { av_a && a >> (i + 1) & 1 == 0 };
                        let cb = if i & 2 != 0 { cur >> (i - 2) & 1 == 0 } else { av_b && b >> (i + 2) & 1 == 0 };
                        e.enc(73 + ca as usize + 2 * cb as usize, luma >> i & 1 != 0);
                        cur |= luma & (1 << i);
                    }
                    let (ca, cb) = (if av_a { a >> 4 & 3 } else { 0 }, if av_b { b >> 4 & 3 } else { 0 });
                    e.enc(77 + (ca != 0) as usize + 2 * (cb != 0) as usize, chroma != 0);
                    if chroma != 0 {
                        e.enc(81 + (ca == 2) as usize + 2 * (cb == 2) as usize, chroma == 2);
                    }
                } else {
                    w.ue(0);
                    for _ in 0..16 {
                        w.u(1, 1);
                    }
                    w.ue(0);
                    w.ue(CBP_INTRA.iter().position(|&v| v as u32 == cbp).unwrap() as u32);
                }
                cbps[mb] = cbp;
                if cbp != 0 {
                    // mb_qp_delta nul.
                    if cabac {
                        e.enc(60, false);
                    } else {
                        w.se(0);
                    }
                }
                let ctx = |l: Option<u8>, t: Option<u8>| {
                    let inc = l.map_or(1, |v| (v != 0) as usize) + 2 * t.map_or(1, |v| (v != 0) as usize);
                    let nc = match (l, t) {
                        (Some(a), Some(b)) => (a as i32 + b as i32 + 1) >> 1,
                        (Some(a), None) | (None, Some(a)) => a as i32,
                        _ => 0,
                    };
                    (inc, nc)
                };
                for i in 0..16 {
                    let (x, y) = (BLK_X[i] as usize, BLK_Y[i] as usize);
                    let k = (my * 4 + y) * 12 + mx * 4 + x;
                    if luma >> (i / 4) & 1 == 0 {
                        nnz[k] = 0;
                        continue;
                    }
                    let l = (x > 0 || av_a).then(|| nnz[k - 1]);
                    let t = (y > 0 || av_b).then(|| nnz[k - 12]);
                    let (inc, nc) = ctx(l, t);
                    let mut lev = random_block(&mut rng, 16, false);
                    for v in lev.iter_mut() {
                        *v = (*v).clamp(-6, 6);
                    }
                    if cabac {
                        e.residual(2, inc, 16, &lev);
                    } else {
                        cavlc_block(&mut w, nc, 16, &lev);
                    }
                    nnz[k] = lev.iter().filter(|&&v| v != 0).count() as u8;
                }
                let mut dcs = Vec::new();
                let mut acs = Vec::new();
                for _ in 0..2 {
                    let mut lev = random_block(&mut rng, 4, false);
                    for v in lev.iter_mut() {
                        *v = (*v).clamp(-5, 5);
                    }
                    dcs.push(lev);
                    for _ in 0..4 {
                        let mut lev = random_block(&mut rng, 15, false);
                        for v in lev.iter_mut() {
                            *v = (*v).clamp(-4, 4);
                        }
                        acs.push(lev);
                    }
                }
                for comp in 0..2 {
                    if chroma == 0 {
                        continue;
                    }
                    if cabac {
                        // Voisin sans chroma codée : 0 ; hors image : 1 (macrobloc intra).
                        let d = |ok: bool, m: usize| if ok { dcf[m][comp] as usize } else { 1 };
                        let inc = d(av_a, mb.wrapping_sub(1)) + 2 * d(av_b, mb.wrapping_sub(3));
                        e.residual(3, inc, 4, &dcs[comp]);
                    } else {
                        cavlc_block(&mut w, -1, 4, &dcs[comp]);
                    }
                    dcf[mb][comp] = dcs[comp].iter().any(|&v| v != 0);
                }
                for comp in 0..2 {
                    for k in 0..4 {
                        let (x, y) = (k & 1, k >> 1);
                        let idx = comp * 36 + (my * 2 + y) * 6 + mx * 2 + x;
                        if chroma != 2 {
                            nnzc[idx] = 0;
                            continue;
                        }
                        let l = (x > 0 || av_a).then(|| nnzc[idx - 1]);
                        let t = (y > 0 || av_b).then(|| nnzc[idx - 6]);
                        let (inc, nc) = ctx(l, t);
                        let lev = &acs[comp * 4 + k];
                        if cabac {
                            e.residual(4, inc, 15, lev);
                        } else {
                            cavlc_block(&mut w, nc, 15, lev);
                        }
                        nnzc[idx] = lev.iter().filter(|&&v| v != 0).count() as u8;
                    }
                }
                if cabac {
                    e.terminate(mb == 8);
                }
            }
            if cabac {
                e.w.align(0);
                e.w.raw_nal(s.hdr(), &mut unit);
            } else {
                w.nal(s.hdr(), &mut unit);
            }
            imgs.push(decode_all(&[unit]));
        }
        assert!(imgs[0][0] == imgs[1][0], "graine {seed}");
        // L'image n'est pas restée plate : les coefficients ont bien été reconstruits.
        assert!(imgs[0][0].1.iter().any(|&v| v != 128));
    }
}
/// Image P en CAVLC : par macrobloc, None (sauté) ou type, indices de référence et écarts de vecteurs.
fn p_picture(c: &Cfg, s: &Sh, mbs: &[Option<(u32, Vec<u32>, Vec<[i32; 2]>)>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = s.write(c);
    let nref = s.nref.map_or(1, |n| n[0]);
    let mut run = 0;
    for m in mbs {
        let Some((ty, refs, mvds)) = m else {
            run += 1;
            continue;
        };
        w.ue(run);
        run = 0;
        w.ue(*ty);
        for &r in refs {
            if nref == 2 {
                w.u(1 - r, 1);
            } else if nref > 2 {
                w.ue(r);
            }
        }
        for d in mvds {
            w.se(d[0]);
            w.se(d[1]);
        }
        w.ue(0);
    }
    if run > 0 {
        w.ue(run);
    }
    w.nal(s.hdr(), &mut out);
    out
}

#[test]
fn p_motion_and_skip() {
    let c = Cfg::new(3, 2);
    let a = random_mbs(9, 6);
    let idr = Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() };
    let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, ..Default::default() };
    // Vecteurs attendus (8.4.1.3) : 0 seul ; 1 d'après son voisin de gauche ; 2 de même ; 3 par la médiane
    // de (indisponible, 0, 1) ; 4 sauté : médiane de 3, 1, 2 ; 5 en 16×8 : haut d'après 2, bas d'après 4.
    let mbs = vec![
        Some((0, vec![], vec![[5, -3]])),
        Some((0, vec![], vec![[-7, 6]])),
        Some((0, vec![], vec![[40, 2]])),
        Some((0, vec![], vec![[-20, -30]])),
        None,
        Some((1, vec![], vec![[1, 1], [2, 2]])),
    ];
    let mv = |mb: usize, _x: usize, y: usize| match mb {
        0 => [5, -3],
        1 | 4 => [-2, 3],
        2 => [38, 5],
        3 => [-20, -30],
        _ if y < 8 => [39, 6],
        _ => [0, 5],
    };
    let out = decode_all(&[pcm_picture(&c, &idr, &a), p_picture(&c, &p, &mbs)]);
    let want = predicted(&c, &planes(&c, &a), mv);
    assert!(out[1].1 == want.0, "luma");
    assert!(out[1].2 == want.1 && out[1].3 == want.2, "chroma");

    // Image entièrement sautée : copie exacte, même avec le filtre de blocs en service.
    let p = Sh { deblock: true, ..p };
    let out = decode_all(&[pcm_picture(&c, &idr, &a), p_picture(&c, &p, &[None, None, None, None, None, None])]);
    assert!(out[1].1 == out[0].1 && out[1].2 == out[0].2);
}

#[test]
fn explicit_weights_p() {
    let c = Cfg { weighted: true, ..Cfg::new(2, 1) };
    let a = random_mbs(21, 2);
    let idr = Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() };
    for (denom, wt, o) in [(2u32, 3i32, 2i32), (0, 2, -5), (5, 20, 7)] {
        let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, weights: Some((denom, [vec![(wt, o)], vec![]])), ..Default::default() };
        let out = decode_all(&[pcm_picture(&c, &idr, &a), p_picture(&c, &p, &[None, None])]);
        let src = planes(&c, &a);
        let want: Vec<u8> = src.0.iter().map(|&v| (if denom >= 1 { ((v as i32 * wt + (1 << (denom - 1))) >> denom) + o } else { v as i32 * wt + o }).clamp(0, 255) as u8).collect();
        assert!(out[1].1 == want, "dénominateur {denom}");
        // La chroma, sans poids annoncés, est copiée.
        assert!(out[1].2 == src.1);
    }
}

#[test]
fn reference_lists() {
    // Images plates 40, 80, 120, 160 (frame_num 0 à 3), puis une image P dont chaque macrobloc choisit
    // une référence : l'ordre des listes se lit dans les valeurs.
    let c = Cfg { num_ref: 4, ..Cfg::new(3, 2) };
    let refs = |s4: &Sh, s3: &Sh| {
        let mut units = vec![pcm_picture(&c, &Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() }, &flat_mbs(40, 6))];
        for (i, v) in [80u8, 120, 160].into_iter().enumerate() {
            let s = if i == 2 { s3.clone() } else { Sh { ty: 0, ref_idc: 1, frame_num: i as u32 + 1, ..Default::default() } };
            units.push(pcm_picture(&c, &s, &flat_mbs(v, 6)));
        }
        let mbs: Vec<_> = [0u32, 1, 2, 3, 0, 1].iter().map(|&r| Some((0, vec![r], vec![[0, 0]]))).collect();
        units.push(p_picture(&c, s4, &mbs));
        let out = decode_all(&units);
        assert_eq!(out.len(), 5);
        (0..6).map(|mb| out[4].1[(mb / 3 * 16 + 8) * 48 + mb % 3 * 16 + 8]).collect::<Vec<u8>>()
    };
    let s3 = Sh { ty: 0, ref_idc: 1, frame_num: 3, ..Default::default() };
    let s4 = Sh { ty: 0, ref_idc: 1, frame_num: 4, nref: Some([4, 1]), ..Default::default() };
    // Ordre initial : de la plus récente à la plus ancienne.
    assert_eq!(refs(&s4, &s3), [160, 120, 80, 40, 160, 120]);
    // Réordonnancement : l'image de numéro 4 − 3 = 1 passe en tête.
    let r = Sh { reorder: [vec![(0, 2)], vec![]], ..s4.clone() };
    assert_eq!(refs(&r, &s3), [80, 160, 120, 40, 80, 160]);
    // Deux commandes : numéro 1, puis numéro 1 + 1 = 2.
    let r = Sh { reorder: [vec![(0, 2), (1, 0)], vec![]], ..s4.clone() };
    assert_eq!(refs(&r, &s3), [80, 120, 160, 40, 80, 120]);
    // Long terme : à l'image 3, l'image de numéro 3 − 2 = 1 reçoit l'indice à long terme 0 ; elle passe
    // après les images à court terme.
    let l3 = Sh { mmco: vec![vec![4, 1], vec![3, 1, 0]], ..s3.clone() };
    assert_eq!(refs(&s4, &l3), [160, 120, 40, 80, 160, 120]);
    // Et revient en tête sur commande (image à long terme de numéro 0).
    let r = Sh { reorder: [vec![(2, 0)], vec![]], ..s4.clone() };
    assert_eq!(refs(&r, &l3), [80, 160, 120, 40, 80, 160]);
    // Image retirée des références à l'image 3 (numéro 3 − 1 = 2) : la liste n'a plus que trois images,
    // la quatrième entrée est comblée (flux non conforme, sans plantage).
    let u3 = Sh { mmco: vec![vec![1, 0]], ..s3.clone() };
    assert_eq!(refs(&s4, &u3)[..3], [160, 80, 40]);
    // Fenêtre glissante : avec deux images de référence au plus, seules les deux dernières restent.
    let c2 = Cfg { num_ref: 2, ..Cfg::new(3, 2) };
    let mut units = vec![pcm_picture(&c2, &Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() }, &flat_mbs(40, 6))];
    for (i, v) in [80u8, 120, 160].into_iter().enumerate() {
        units.push(pcm_picture(&c2, &Sh { ty: 0, ref_idc: 1, frame_num: i as u32 + 1, ..Default::default() }, &flat_mbs(v, 6)));
    }
    let mbs: Vec<_> = [0u32, 1, 0, 1, 0, 1].iter().map(|&r| Some((0, vec![r], vec![[0, 0]]))).collect();
    units.push(p_picture(&c2, &Sh { nref: Some([2, 1]), ..s4.clone() }, &mbs));
    let out = decode_all(&units);
    assert_eq!([out[4].1[8 * 48 + 8], out[4].1[8 * 48 + 24]], [160, 120]);
}

/// Image B en CAVLC : par macrobloc, None (sauté) ou (type, sous-types, écarts de vecteurs dans l'ordre du flux).
fn b_picture(c: &Cfg, s: &Sh, mbs: &[Option<(u32, Vec<u32>, Vec<[i32; 2]>)>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = s.write(c);
    let mut run = 0;
    for m in mbs {
        let Some((ty, subs, mvds)) = m else {
            run += 1;
            continue;
        };
        w.ue(run);
        run = 0;
        w.ue(*ty);
        for &t in subs {
            w.ue(t);
        }
        for d in mvds {
            w.se(d[0]);
            w.se(d[1]);
        }
        w.ue(0);
    }
    if run > 0 {
        w.ue(run);
    }
    w.nal(s.hdr(), &mut out);
    out
}

#[test]
fn b_prediction_and_output_order() {
    // I (compteur 0), P (compteur 8, macroblocs I_PCM), puis B (compteur 2) entre les deux.
    for (bipred, spatial) in [(0u32, true), (0, false), (1, true), (2, true), (2, false)] {
        let c = Cfg { poc_type: 0, num_ref: 2, bipred, ..Cfg::new(3, 2) };
        let (a, b) = (random_mbs(31, 6), random_mbs(32, 6));
        let idr = Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() };
        let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, poc: 8, ..Default::default() };
        let weights = Some((2, [vec![(3, 2)], vec![(2, -1)]]));
        let bs = Sh { ty: 1, ref_idc: 0, frame_num: 2, poc: 2, spatial, weights, ..Default::default() };
        // Sauté ; liste 0 ; liste 1 ; deux listes ; direct 16×16 ; 8×8 : direct, liste 0, liste 1, deux listes.
        let mbs = vec![
            None,
            Some((1, vec![], vec![[0, 0]])),
            Some((2, vec![], vec![[0, 0]])),
            Some((3, vec![], vec![[0, 0], [0, 0]])),
            Some((0, vec![], vec![])),
            Some((22, vec![0, 1, 2, 3], vec![[0, 0], [0, 0], [0, 0], [0, 0]])),
        ];
        let out = decode_all(&[pcm_picture(&c, &idr, &a), pcm_picture(&c, &p, &b), b_picture(&c, &bs, &mbs)]);
        // Sortie dans l'ordre d'affichage, pas de décodage.
        assert_eq!(out.iter().map(|o| o.0).collect::<Vec<i32>>(), [0, 2, 8]);
        let (pa, pb) = (planes(&c, &a), planes(&c, &b));
        assert!(out[0].1 == pa.0 && out[2].1 == pb.0);
        // Listes utilisées par pixel : 1 liste 0, 2 liste 1, 3 les deux.
        let lists = |x: usize, y: usize| match y / 16 * 3 + x / 16 {
            1 => 1,
            2 => 2,
            5 => [3, 1, 2, 3][(y % 16 / 8) * 2 + x % 16 / 8],
            _ => 3,
        };
        // Poids implicites : écarts de compteur 2 sur 8, soit 48 et 16 sur 64.
        for i in 0..48 * 32 {
            let (va, vb) = (pa.0[i] as i32, pb.0[i] as i32);
            let want = match (lists(i % 48, i / 48), bipred) {
                (1, 1) => ((va * 3 + 2) >> 2) + 2,
                (2, 1) => ((vb * 2 + 2) >> 2) - 1,
                (3, 1) => ((va * 3 + vb * 2 + 4) >> 3) + 1,
                (3, 2) => (va * 48 + vb * 16 + 32) >> 6,
                (1, _) => va,
                (2, _) => vb,
                _ => (va + vb + 1) >> 1,
            };
            assert_eq!(out[1].1[i] as i32, want.clamp(0, 255), "pondération {bipred}, spatial {spatial}, pixel {i}");
        }
    }
}

#[test]
fn b_direct_with_motion() {
    // L'image P se déplace de (8, 0) quarts de pixel (ou de (1, 0)) ; l'image B est faite de macroblocs sautés.
    for (col, spatial) in [([8, 0], false), ([8, 0], true), ([1, 0], true), ([-12, 20], false)] {
        let c = Cfg { poc_type: 0, num_ref: 2, ..Cfg::new(2, 2) };
        let a = random_mbs(41, 4);
        let idr = Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() };
        let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, poc: 8, ..Default::default() };
        let bs = Sh { ty: 1, ref_idc: 0, frame_num: 2, poc: 2, spatial, ..Default::default() };
        // Seul le premier macrobloc porte un écart : les autres prédisent le même vecteur.
        let pm = vec![Some((0, vec![], vec![col])), Some((0, vec![], vec![[0, 0]])), Some((0, vec![], vec![[0, 0]])), Some((0, vec![], vec![[0, 0]]))];
        let bm = if spatial {
            // Premier macrobloc en liste 0 avec le vecteur (4, 4), les autres sautés.
            vec![Some((1, vec![], vec![[4, 4]])), None, None, None]
        } else {
            vec![None; 4]
        };
        let out = decode_all(&[pcm_picture(&c, &idr, &a), p_picture(&c, &p, &pm), b_picture(&c, &bs, &bm)]);
        assert_eq!(out.iter().map(|o| o.0).collect::<Vec<i32>>(), [0, 2, 8]);
        let pa = planes(&c, &a);
        let pp = predicted(&c, &pa, |_, _, _| col);
        assert!(out[2].1 == pp.0);
        let want: Vec<u8> = if spatial {
            // Direct spatial : référence 0 en liste 0 d'après le voisin, rien en liste 1 ; le vecteur prédit
            // (4, 4) s'annule si le bloc co-localisé ne bouge presque pas.
            let still = col == [1, 0];
            predicted(&c, &pa, |_, _, _| if still { [0, 0] } else { [4, 4] }).0
        } else {
            // Direct temporel : vecteur co-localisé réduit de 2 / 8 vers l'arrière, le reste vers l'avant.
            let m0 = [(64 * col[0] + 128) >> 8, (64 * col[1] + 128) >> 8];
            let m1 = [m0[0] - col[0], m0[1] - col[1]];
            let (f, g) = (predicted(&c, &pa, |_, _, _| m0).0, predicted(&c, &pp, |_, _, _| m1).0);
            f.iter().zip(&g).map(|(&x, &y)| ((x as u32 + y as u32 + 1) >> 1) as u8).collect()
        };
        // Le premier macrobloc du cas spatial est codé en liste 0 avec (4, 4), quel que soit le bloc co-localisé.
        let first = predicted(&c, &pa, |_, _, _| [4, 4]).0;
        for i in 0..32 * 32 {
            let w = if spatial && i % 32 < 16 && i / 32 < 16 { first[i] } else { want[i] };
            assert_eq!(out[1].1[i], w, "co-localisé {col:?}, spatial {spatial}, pixel {i}");
        }
    }
}

#[test]
fn multiple_slices() {
    // Deux tranches par image : le voisinage ne traverse pas la limite de tranche.
    let c = Cfg::new(3, 2);
    let a = random_mbs(51, 6);
    // La seconde tranche d'une image IDR est aussi de type IDR.
    let mut second = Vec::new();
    let s2 = Sh { ty: 2, idr: true, ref_idc: 1, first_mb: 2, ..Default::default() };
    let mut w = s2.write(&c);
    for m in &a[2..] {
        w.ue(25);
        w.align(0);
        w.bytes(m);
    }
    w.nal(s2.hdr(), &mut second);
    let mut unit = pcm_picture(&c, &Sh { ty: 2, idr: true, ref_idc: 1, ..Default::default() }, &a[..2]);
    unit.extend(second);
    // Image P : première tranche de deux macroblocs, seconde de quatre ; le troisième macrobloc, premier
    // de sa tranche, ne voit pas son voisin de gauche et prédit un vecteur nul.
    let p1 = Sh { ty: 0, ref_idc: 1, frame_num: 1, ..Default::default() };
    let p2 = Sh { first_mb: 2, ..p1.clone() };
    let mut pu = p_picture(&c, &p1, &[Some((0, vec![], vec![[6, 2]])), Some((0, vec![], vec![[0, 0]]))]);
    pu.extend(p_picture(&c, &p2, &[Some((0, vec![], vec![[1, 0]])), None, None, None]));
    let out = decode_all(&[unit, pu]);
    assert_eq!(out.len(), 2);
    assert!(out[0].1 == planes(&c, &a).0);
    // 3 : voisins du haut d'une autre tranche, donc sauté à vecteur nul ; 4 : gauche (3) nul, donc nul ;
    // 5 : gauche (4) nul, donc nul.
    let mv = |mb: usize, _: usize, _: usize| match mb {
        0 | 1 => [6, 2],
        2 => [1, 0],
        _ => [0, 0],
    };
    assert!(out[1].1 == predicted(&c, &planes(&c, &a), mv).0);
}

#[test]
fn damaged_streams_do_not_panic() {
    // Flux valides abîmés au hasard : le décodeur peut rendre n'importe quoi, mais ne plante pas.
    let mut streams: Vec<Vec<Vec<u8>>> = Vec::new();
    for cabac in [false, true] {
        let c = Cfg { poc_type: 0, num_ref: 2, bipred: 2, cabac, ..Cfg::new(3, 2) };
        let idr = Sh { ty: 2, idr: true, ref_idc: 1, deblock: true, ..Default::default() };
        let p = Sh { ty: 0, ref_idc: 1, frame_num: 1, poc: 8, deblock: true, ..Default::default() };
        let bs = Sh { ty: 1, ref_idc: 0, frame_num: 2, poc: 2, deblock: true, ..Default::default() };
        let cc = Cfg { cabac: false, ..c.clone() };
        let mut i_unit = pcm_picture(&cc, &idr, &random_mbs(61, 6));
        if cabac {
            // Mêmes en-têtes, données CAVLC lues comme du CABAC : du bruit pour le décodeur arithmétique.
            let n = cc.params().len();
            i_unit.splice(..n, c.params());
        }
        let pm = vec![Some((0, vec![], vec![[5, -3]])), Some((1, vec![], vec![[1, 1], [2, 2]])), None, Some((0, vec![], vec![[-20, -30]])), None, None];
        let bm = vec![None, Some((1, vec![], vec![[0, 0]])), Some((3, vec![], vec![[3, 0], [0, 9]])), Some((22, vec![0, 1, 2, 3], vec![[0, 0]; 4])), None, None];
        streams.push(vec![i_unit, p_picture(&cc, &p, &pm), b_picture(&cc, &bs, &bm)]);
    }
    let mut rng = Rng(77);
    for round in 0..3000 {
        let mut d = Decoder::new();
        let s = &streams[round % streams.len()];
        for u in s {
            let mut u = u.clone();
            for _ in 0..rng.next() % 4 {
                let i = rng.next() as usize % u.len();
                match rng.next() % 3 {
                    0 => u[i] ^= 1 << (rng.next() % 8),
                    1 => u[i] = rng.next() as u8,
                    _ => u.truncate(i.max(4)),
                }
            }
            d.decode(&u);
            while d.output().is_some() {}
        }
        d.flush();
        while d.output().is_some() {}
    }
    // Bruit pur derrière des en-têtes d'unité valides.
    for _ in 0..300 {
        let mut d = Decoder::new();
        let c = Cfg { cabac: rng.next() & 1 != 0, ..Cfg::new(2, 2) };
        let mut u = c.params();
        for _ in 0..6 {
            u.extend_from_slice(&[0, 0, 1, [0x65, 0x41, 0x01, 0x67, 0x68, 0x61][rng.next() as usize % 6]]);
            u.extend((0..rng.next() % 200).map(|_| rng.next() as u8));
        }
        d.decode(&u);
        d.flush();
        while d.output().is_some() {}
    }
}
