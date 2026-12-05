//! H.264 : données de tranche — syntaxe des macroblocs en CABAC (9.3) et en CAVLC (9.2), prédiction des
//! vecteurs de mouvement (8.4.1), modes directs des tranches B.
use super::h264::*;
use super::h264_tab::*;
use std::sync::OnceLock;

pub const T_I4: u8 = 1;
pub const T_I16: u8 = 2;
pub const T_PCM: u8 = 4;
pub const T_INTRA: u8 = 7;
pub const T_SKIP: u8 = 8;
/// B_Skip ou B_Direct_16x16.
pub const T_DIRECT: u8 = 16;

/// Ce que les voisins et le filtre de blocs gardent d'un macrobloc.
#[derive(Clone, Copy, Default)]
pub struct MbI {
    pub ty: u8,
    pub qp: u8,
    /// Bits 0 à 3 : blocs 8×8 de luma codés ; bits 4 et 5 : chroma (0, 1 : DC, 2 : DC et AC).
    pub cbp: u8,
    pub cmode: u8,
    /// Blocs DC codés : bit 0 luma (intra 16×16), bits 1 et 2 Cb et Cr.
    pub dc: u8,
    pub slice: u16,
}

/// Macrobloc en cours de décodage.
pub struct Mb {
    pub x: usize,
    pub y: usize,
    pub addr: usize,
    /// Voisins disponibles : gauche (A), haut (B), haut-droite (C), haut-gauche (D).
    pub avail: [bool; 4],
    pub ty: u8,
    pub i16mode: u8,
    pub cmode: u8,
    pub cbp: u8,
    pub dc: u8,
    pub ipm: [u8; 16],
    /// Coefficients déquantifiés : 16 blocs de luma (ordre d'image), 4 de Cb, 4 de Cr ; nz : blocs non nuls.
    pub coef: [i32; 384],
    pub nz: [bool; 24],
    pub pcm: [u8; 384],
}
impl Default for Mb {
    fn default() -> Mb {
        Mb { x: 0, y: 0, addr: 0, avail: [false; 4], ty: 0, i16mode: 0, cmode: 0, cbp: 0, dc: 0, ipm: [0; 16], coef: [0; 384], nz: [false; 24], pcm: [0; 384] }
    }
}

/// Ordre de décodage des blocs 4×4 d'un macrobloc, par (ligne, colonne).
const ZS: [[u8; 4]; 4] = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];
/// Classe de facteur de déquantification par position (x + 4 y).
const CLASS: [u8; 16] = [0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1];
/// Prédictions des deux partitions des types B 4 à 21 (bit 0 : liste 0, bit 1 : liste 1).
const B_PAIRS: [[u8; 2]; 9] = [[1, 1], [2, 2], [1, 2], [2, 1], [1, 3], [2, 3], [3, 1], [3, 2], [3, 3]];
/// Sous-types B 1 à 12 : (listes, forme) ; formes 0 : 8×8, 1 : 8×4, 2 : 4×8, 3 : 4×4.
const B_SUB: [(u8, u8); 13] = [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (1, 3), (2, 3), (3, 3)];
/// Sous-partitions d'un quart de macrobloc par forme : (x, y, largeur, hauteur) en blocs 4×4.
const SUBS: [&[(u8, u8, u8, u8)]; 4] = [&[(0, 0, 2, 2)], &[(0, 0, 2, 1), (0, 1, 2, 1)], &[(0, 0, 1, 2), (1, 0, 1, 2)], &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)]];

const SIG_OFF: [usize; 5] = [0, 15, 29, 44, 47];
const ABS_OFF: [usize; 5] = [0, 10, 20, 30, 39];

/// Tables de décodage des codes à longueur variable du CAVLC : longueur << 8 | valeur, par préfixe lu.
struct Vlc {
    bits: u32,
    t: Vec<u16>,
}
impl Vlc {
    fn new(bits: u32, codes: impl Iterator<Item = (&'static str, u8)>) -> Vlc {
        let mut t = vec![0u16; 1 << bits];
        for (c, v) in codes {
            let (n, k) = (c.len() as u32, u32::from_str_radix(c, 2).unwrap());
            for e in &mut t[(k << (bits - n)) as usize..((k + 1) << (bits - n)) as usize] {
                *e = (n as u16) << 8 | v as u16;
            }
        }
        Vlc { bits, t }
    }
    /// Valeur du code en tête de flux ; None si aucun code ne correspond.
    #[inline]
    fn get(&self, r: &mut Rd) -> Option<u32> {
        let e = self.t[r.peek(self.bits) as usize];
        r.pos += (e >> 8) as usize;
        (e != 0).then_some(e as u32 & 0xFF)
    }
}
struct Vlcs {
    token: Vec<Vlc>,
    zeros: Vec<Vlc>,
    zeros_dc: Vec<Vlc>,
    run: Vec<Vlc>,
}
fn vlcs() -> &'static Vlcs {
    static V: OnceLock<Vlcs> = OnceLock::new();
    V.get_or_init(|| {
        let list = |t: &'static [&'static str]| t.iter().enumerate().map(|(i, c)| (*c, i as u8));
        Vlcs {
            token: COEFF_TOKEN.iter().map(|t| Vlc::new(16, t.iter().map(|&(t1, tc, c)| (c, tc << 2 | t1)))).collect(),
            zeros: TOTAL_ZEROS.iter().map(|t| Vlc::new(9, list(t))).collect(),
            zeros_dc: TOTAL_ZEROS_DC.iter().map(|t| Vlc::new(3, list(t))).collect(),
            run: RUN_BEFORE.iter().map(|t| Vlc::new(11, list(t))).collect(),
        }
    })
}

impl Rd {
    /// Bloc de coefficients en CABAC (7.3.5.3.2) : niveaux par position de balayage ; rend leur nombre.
    pub(super) fn residual_cabac(&mut self, cat: usize, inc: usize, max: usize, lev: &mut [i32; 16]) -> usize {
        if self.dec(85 + cat * 4 + inc) == 0 {
            return 0;
        }
        let (so, lo, ao) = (105 + SIG_OFF[cat], 166 + SIG_OFF[cat], 227 + ABS_OFF[cat]);
        let mut pos = [0u8; 16];
        let (mut n, mut i) = (0, 0);
        while i < max - 1 {
            let c = if cat == 3 { i.min(2) } else { i };
            if self.dec(so + c) == 1 {
                pos[n] = i as u8;
                n += 1;
                if self.dec(lo + c) == 1 {
                    break;
                }
            }
            i += 1;
        }
        if i == max - 1 {
            pos[n] = i as u8;
            n += 1;
        }
        let (mut eq1, mut gt1) = (0usize, 0usize);
        for k in (0..n).rev() {
            let c0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            let mut v = 1i32;
            if self.dec(ao + c0) == 1 {
                let c1 = ao + 5 + gt1.min(4 - (cat == 3) as usize);
                v = 2;
                while v < 15 && self.dec(c1) == 1 {
                    v += 1;
                }
                if v == 15 {
                    // Suite en Exp-Golomb d'ordre 0, bits équiprobables.
                    let mut e = 0;
                    while e < 16 && self.bypass() == 1 {
                        v += 1 << e;
                        e += 1;
                    }
                    while e > 0 {
                        e -= 1;
                        v += (self.bypass() as i32) << e;
                    }
                }
                gt1 += 1;
            } else {
                eq1 += 1;
            }
            lev[pos[k] as usize] = if self.bypass() == 1 { -v } else { v };
        }
        n
    }

    /// Bloc de coefficients en CAVLC (9.2) ; None si un code est invalide.
    pub(super) fn residual_cavlc(&mut self, nc: i32, max: usize, lev: &mut [i32; 16]) -> Option<usize> {
        let v = vlcs();
        let tab = match nc {
            -1 => 4,
            0..=1 => 0,
            2..=3 => 1,
            4..=7 => 2,
            _ => 3,
        };
        let tok = v.token[tab].get(self)?;
        let (total, ones) = ((tok >> 2) as usize, (tok & 3) as usize);
        if total == 0 {
            return Some(0);
        }
        if total > max {
            return None;
        }
        let mut level = [0i32; 16];
        let mut suffix_len = if total > 10 && ones < 3 { 1 } else { 0 };
        for i in 0..total {
            if i < ones {
                level[i] = if self.bit() { -1 } else { 1 };
                continue;
            }
            let mut prefix = 0u32;
            while !self.bit() {
                prefix += 1;
                if prefix > 25 {
                    return None;
                }
            }
            let mut code = (prefix.min(15) << suffix_len) as i32;
            let size = if prefix == 14 && suffix_len == 0 {
                4
            } else if prefix >= 15 {
                prefix - 3
            } else {
                suffix_len
            };
            if size > 0 {
                code += self.u(size) as i32;
            }
            if prefix >= 15 && suffix_len == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096;
            }
            if i == ones && ones < 3 {
                code += 2;
            }
            level[i] = if code & 1 == 0 { (code + 2) >> 1 } else { (-code - 1) >> 1 };
            if suffix_len == 0 {
                suffix_len = 1;
            }
            if level[i].abs() > (3 << (suffix_len - 1)) && suffix_len < 6 {
                suffix_len += 1;
            }
        }
        let mut zeros = if total < max {
            if nc == -1 {
                v.zeros_dc[total - 1].get(self)?
            } else {
                v.zeros[total - 1].get(self)?
            }
        } else {
            0
        } as usize;
        if total + zeros > max {
            return None;
        }
        // Du coefficient de plus haute fréquence vers le premier.
        let mut at = total + zeros;
        for (i, &l) in level[..total].iter().enumerate() {
            at -= 1;
            lev[at] = l;
            if zeros > 0 && i + 1 < total {
                let run = v.run[zeros.min(7) - 1].get(self)? as usize;
                if run > zeros {
                    return None;
                }
                zeros -= run;
                at -= run;
            }
        }
        Some(total)
    }

    fn cabac_mvd(&mut self, base: usize, sum: u32) -> i32 {
        let inc = if sum < 3 {
            0
        } else if sum > 32 {
            2
        } else {
            1
        };
        if self.dec(base + inc) == 0 {
            return 0;
        }
        let (mut v, mut c) = (1i32, 3);
        while v < 9 && self.dec(base + c) == 1 {
            v += 1;
            c = (c + 1).min(6);
        }
        if v == 9 {
            let mut e = 3;
            while e < 20 && self.bypass() == 1 {
                v += 1 << e;
                e += 1;
            }
            while e > 0 {
                e -= 1;
                v += (self.bypass() as i32) << e;
            }
        }
        if self.bypass() == 1 {
            -v
        } else {
            v
        }
    }

    /// Type d'un macrobloc intra (table 9-27) : 0 intra 4×4, 1 à 24 intra 16×16, 25 I_PCM.
    fn cabac_intra(&mut self, base: usize, inc: Option<usize>) -> u32 {
        // Tranches I : contextes 3 à 10 ; préfixées dans P et B : quatre contextes.
        let c: [usize; 6] = if inc.is_some() { [0, 3, 4, 5, 6, 7] } else { [0, 1, 2, 2, 3, 3] };
        if self.dec(base + c[0] + inc.unwrap_or(0)) == 0 {
            return 0;
        }
        if self.terminate() {
            return 25;
        }
        let mut v = 1 + 12 * self.dec(base + c[1]);
        if self.dec(base + c[2]) == 1 {
            v += 4 + 4 * self.dec(base + c[3]);
        }
        v += 2 * self.dec(base + c[4]);
        v + self.dec(base + c[5])
    }
}

#[inline]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

impl Decoder {
    /// Décode les macroblocs d'une tranche (7.3.4) ; faux si la tranche ne se termine pas exactement.
    pub(super) fn slice_data(&mut self, first: usize, qp: i32, init: usize) -> bool {
        let n = self.mbw * self.mbh;
        let ty = self.s.ty;
        let mut mb = first;
        self.qp = qp;
        self.dqp_nz = false;
        if self.s.cabac {
            self.r.cabac_contexts(if ty == I { 0 } else { init + 1 }, qp);
            self.r.cabac_start();
            loop {
                if mb >= n || self.mbi[mb].slice != u16::MAX {
                    return false;
                }
                self.mb_begin(mb);
                let skip = ty != I && {
                    let c = self.ctx_ab(|m| m.ty & T_SKIP == 0);
                    self.r.dec(if ty == P { 11 } else { 24 } + c) == 1
                };
                if skip {
                    self.mb_skip();
                } else if !self.macroblock() {
                    return false;
                }
                if self.r.terminate() {
                    return self.r.cabac_end_ok();
                }
                if self.r.cabac_pos() > self.r.buf.len() * 8 + 16 {
                    return false;
                }
                mb += 1;
            }
        }
        loop {
            if ty != I {
                let run = self.r.ue() as usize;
                if run > n - mb {
                    return false;
                }
                for _ in 0..run {
                    if self.mbi[mb].slice != u16::MAX {
                        return false;
                    }
                    self.mb_begin(mb);
                    self.mb_skip();
                    mb += 1;
                }
                if !self.r.more() {
                    break;
                }
            }
            if mb >= n || self.mbi[mb].slice != u16::MAX {
                return false;
            }
            self.mb_begin(mb);
            if !self.macroblock() {
                return false;
            }
            mb += 1;
            if !self.r.more() {
                break;
            }
        }
        // Tout lu, à part le bit d'arrêt et ses zéros.
        !self.r.over() && !self.r.more()
    }

    fn mb_begin(&mut self, mb: usize) {
        let (w, id) = (self.mbw, self.s.id);
        let (x, y) = (mb % w, mb / w);
        let ok = |c: bool, a: usize| c && self.mbi[a].slice == id;
        let avail = [ok(x > 0, mb.wrapping_sub(1)), ok(y > 0, mb.wrapping_sub(w)), ok(y > 0 && x + 1 < w, mb.wrapping_sub(w - 1)), ok(x > 0 && y > 0, mb.wrapping_sub(w + 1))];
        let m = &mut *self.m;
        (m.x, m.y, m.addr, m.avail) = (x, y, mb, avail);
        (m.ty, m.cbp, m.dc, m.cmode) = (0, 0, 0, 0);
        m.nz = [false; 24];
        for r in 0..4 {
            let b = (y * 4 + r) * w * 4 + x * 4;
            self.mvd[0][b..b + 4].fill([0; 2]);
            self.mvd[1][b..b + 4].fill([0; 2]);
            self.refc[b..b + 4].fill(0);
        }
    }

    /// Somme d'une condition sur les macroblocs voisins A et B disponibles (contextes CABAC).
    #[inline]
    fn ctx_ab(&self, f: impl Fn(&MbI) -> bool) -> usize {
        let m = &self.m;
        (m.avail[0] && f(&self.mbi[m.addr - 1])) as usize + (m.avail[1] && f(&self.mbi[m.addr - self.mbw])) as usize
    }

    /// Indice du bloc 4×4 (x, y) du macrobloc courant dans les tableaux de l'image.
    #[inline]
    fn blk(&self, x: usize, y: usize) -> usize {
        (self.m.y * 4 + y) * self.mbw * 4 + self.m.x * 4 + x
    }

    /// Range le macrobloc pour ses voisins et le filtre, après reconstruction.
    fn mb_end(&mut self) {
        let m = &self.m;
        let qp = if m.ty & T_PCM != 0 { 0 } else { self.qp as u8 };
        self.mbi[m.addr] = MbI { ty: m.ty, qp, cbp: m.cbp, cmode: m.cmode, dc: m.dc, slice: self.s.id };
        // Identité des images de référence de chaque bloc.
        for y in 0..4 {
            let b = self.blk(0, y);
            for l in 0..2 {
                for k in b..b + 4 {
                    let r = self.cur.refi[l][k];
                    self.cur.refu[l][k] = if r < 0 { -1 } else { self.s.ruid[l][r as usize] };
                }
            }
        }
        self.mb_done();
    }

    /// Mouvement d'un rectangle de blocs 4×4 dans une liste.
    fn set_motion(&mut self, l: usize, x: usize, y: usize, w: usize, h: usize, r: i8, mv: [i16; 2]) {
        for j in y..y + h {
            let b = self.blk(x, j);
            self.cur.refi[l][b..b + w].fill(r);
            self.cur.mv[l][b..b + w].fill(mv);
        }
    }

    fn mb_skip(&mut self) {
        self.dqp_nz = false;
        self.m.ty = T_SKIP;
        for l in 0..2 {
            self.set_motion(l, 0, 0, 4, 4, -1, [0; 2]);
        }
        self.clear_nnz();
        if self.s.ty == B {
            self.m.ty |= T_DIRECT;
            self.direct(15);
        } else {
            // P_Skip (8.4.1.1) : vecteur nul si un voisin manque ou ne bouge pas, prédiction médiane sinon.
            let (a, b) = (self.neigh(0, -1, 0, 0), self.neigh(0, 0, -1, 0));
            let mv = if a.0 == -2 || b.0 == -2 || a == (0, [0; 2]) || b == (0, [0; 2]) { [0; 2] } else { self.mvp(0, 0, 0, 4, 0, 0, 0) };
            self.set_motion(0, 0, 0, 4, 4, 0, mv);
        }
        self.recon_inter();
        self.mb_end();
    }

    fn clear_nnz(&mut self) {
        for y in 0..4 {
            let b = self.blk(0, y);
            self.nnz[b..b + 4].fill(0);
        }
        let (w2, o) = (self.mbw * 2, self.m.y * 2 * self.mbw * 2 + self.m.x * 2);
        for c in 0..2 {
            self.nnzc[c][o..o + 2].fill(0);
            self.nnzc[c][o + w2..o + w2 + 2].fill(0);
        }
    }

    /// Couche macrobloc (7.3.5).
    fn macroblock(&mut self) -> bool {
        let (ty, cabac) = (self.s.ty, self.s.cabac);
        // Type : inter (numéro de la table 7-13 ou 7-14) ou intra (0 : 4×4, 1 à 24 : 16×16, 25 : PCM).
        let (inter, t) = if cabac {
            match ty {
                I => {
                    let c = self.ctx_ab(|m| m.ty != T_I4);
                    (false, self.r.cabac_intra(3, Some(c)))
                }
                P => {
                    if self.r.dec(14) == 0 {
                        let t = if self.r.dec(15) == 0 { 3 * self.r.dec(16) } else { 2 - self.r.dec(17) };
                        (true, t)
                    } else {
                        (false, self.r.cabac_intra(17, None))
                    }
                }
                _ => {
                    let c = self.ctx_ab(|m| m.ty & (T_SKIP | T_DIRECT) == 0);
                    let r = &mut self.r;
                    if r.dec(27 + c) == 0 {
                        (true, 0)
                    } else if r.dec(27 + 3) == 0 {
                        (true, 1 + r.dec(27 + 5))
                    } else {
                        let v = r.dec(27 + 4) << 3 | r.dec(27 + 5) << 2 | r.dec(27 + 5) << 1 | r.dec(27 + 5);
                        match v {
                            0..=7 => (true, 3 + v),
                            13 => (false, r.cabac_intra(32, None)),
                            14 => (true, 11),
                            15 => (true, 22),
                            _ => (true, 12 + (v - 8) * 2 + r.dec(27 + 5)),
                        }
                    }
                }
            }
        } else {
            let v = self.r.ue();
            match ty {
                P if v < 5 => (true, v),
                P => (false, v - 5),
                B if v < 23 => (true, v),
                B => (false, v - 23),
                _ => (false, v),
            }
        };
        if !inter && t > 25 {
            return false;
        }
        if inter {
            if !self.inter(t) {
                return false;
            }
        } else {
            for l in 0..2 {
                self.set_motion(l, 0, 0, 4, 4, -1, [0; 2]);
            }
            if t == 25 {
                return self.pcm();
            }
            if t == 0 {
                self.m.ty = T_I4;
                if !self.intra4_modes() {
                    return false;
                }
            } else {
                self.m.ty = T_I16;
                self.m.i16mode = ((t - 1) % 4) as u8;
                self.m.cbp = (((t - 1) / 4 % 3) << 4) as u8 | if t >= 13 { 15 } else { 0 };
            }
            // Mode de prédiction de la chroma.
            let cm = if cabac {
                let c = self.ctx_ab(|m| m.cmode != 0);
                let r = &mut self.r;
                if r.dec(64 + c) == 0 {
                    0
                } else if r.dec(67) == 0 {
                    1
                } else {
                    2 + r.dec(67)
                }
            } else {
                self.r.ue()
            };
            if cm > 3 {
                return false;
            }
            self.m.cmode = cm as u8;
        }
        if self.m.ty != T_I16 {
            let cbp = if cabac {
                self.cabac_cbp()
            } else {
                let v = self.r.ue() as usize;
                if v > 47 {
                    return false;
                }
                (if self.m.ty == T_I4 { CBP_INTRA[v] } else { CBP_INTER[v] }) as u32
            };
            self.m.cbp = cbp as u8;
        }
        if self.m.cbp != 0 || self.m.ty == T_I16 {
            let d = if cabac {
                let r = &mut self.r;
                if r.dec(60 + self.dqp_nz as usize) == 0 {
                    0
                } else {
                    let (mut v, mut c) = (1, 62);
                    while v < 104 && r.dec(c) == 1 {
                        v += 1;
                        c = 63;
                    }
                    if v & 1 != 0 {
                        (v + 1) / 2
                    } else {
                        -(v / 2)
                    }
                }
            } else {
                self.r.se()
            };
            if !(-26..=25).contains(&d) {
                return false;
            }
            self.dqp_nz = d != 0;
            self.qp = (self.qp + d + 52) % 52;
            if !self.residual() {
                return false;
            }
        } else {
            self.dqp_nz = false;
            self.clear_nnz();
        }
        match self.m.ty {
            T_I4 => self.recon_intra4(),
            T_I16 => self.recon_intra16(),
            _ => self.recon_inter(),
        }
        self.mb_end();
        true
    }

    /// Macrobloc I_PCM : échantillons bruts alignés sur l'octet.
    fn pcm(&mut self) -> bool {
        let at = if self.s.cabac { self.r.cabac_pos() } else { self.r.pos }.div_ceil(8);
        if at + 384 > self.r.buf.len() {
            return false;
        }
        self.m.pcm.copy_from_slice(&self.r.buf[at..at + 384]);
        self.r.pos = (at + 384) * 8;
        if self.s.cabac {
            self.r.cabac_start();
        }
        self.m.ty = T_PCM;
        (self.m.cbp, self.m.dc) = (0x2F, 7);
        self.dqp_nz = false;
        for y in 0..4 {
            let b = self.blk(0, y);
            self.nnz[b..b + 4].fill(16);
        }
        let (w2, o) = (self.mbw * 2, self.m.y * 2 * self.mbw * 2 + self.m.x * 2);
        for c in 0..2 {
            self.nnzc[c][o..o + 2].fill(16);
            self.nnzc[c][o + w2..o + w2 + 2].fill(16);
        }
        self.recon_pcm();
        self.mb_end();
        true
    }

    /// Voisin gauche ou haut utilisable en prédiction intra (prédiction intra contrainte comprise).
    pub(super) fn intra_ok(&self, n: usize) -> bool {
        let a = match n {
            0 => self.m.addr.wrapping_sub(1),
            1 => self.m.addr.wrapping_sub(self.mbw),
            2 => self.m.addr.wrapping_sub(self.mbw - 1),
            _ => self.m.addr.wrapping_sub(self.mbw + 1),
        };
        self.m.avail[n] && (!self.s.constrained || self.mbi[a].ty & T_INTRA != 0)
    }

    /// Modes de prédiction des 16 blocs d'un macrobloc intra 4×4 (8.3.1.1).
    fn intra4_modes(&mut self) -> bool {
        let (ok_a, ok_b) = (self.intra_ok(0), self.intra_ok(1));
        let (i4_a, i4_b) = (ok_a && self.mbi[self.m.addr - 1].ty == T_I4, ok_b && self.mbi[self.m.addr - self.mbw].ty == T_I4);
        let w4 = self.mbw * 4;
        for i in 0..16 {
            let (x, y) = (BLK_X[i] as usize, BLK_Y[i] as usize);
            let b = self.blk(x, y);
            // Voisin hors de l'image ou de la tranche : DC ; voisin non intra 4×4 : compte comme DC.
            let a = if x > 0 || i4_a { self.ipm[b - 1] as i32 } else if ok_a { 2 } else { -1 };
            let t = if y > 0 || i4_b { self.ipm[b - w4] as i32 } else if ok_b { 2 } else { -1 };
            let pred = if a < 0 || t < 0 { 2 } else { a.min(t) };
            let mode = if self.s.cabac {
                if self.r.dec(68) == 1 {
                    pred
                } else {
                    let r = &mut self.r;
                    let rem = (r.dec(69) | r.dec(69) << 1 | r.dec(69) << 2) as i32;
                    rem + (rem >= pred) as i32
                }
            } else if self.r.bit() {
                pred
            } else {
                let rem = self.r.u(3) as i32;
                rem + (rem >= pred) as i32
            };
            self.ipm[b] = mode as i8;
            self.m.ipm[i] = mode as u8;
        }
        true
    }

    fn cabac_cbp(&mut self) -> u32 {
        let m = &self.m;
        let (a, b) = (m.avail[0].then(|| self.mbi[m.addr - 1].cbp as u32), m.avail[1].then(|| self.mbi[m.addr - self.mbw].cbp as u32));
        let mut cbp = 0u32;
        for i in 0..4 {
            // Condition : le bloc 8×8 voisin existe et n'est pas codé.
            let ca = if i & 1 != 0 { cbp >> (i - 1) & 1 == 0 } else { a.is_some_and(|c| c >> (i + 1) & 1 == 0) };
            let cb = if i & 2 != 0 { cbp >> (i - 2) & 1 == 0 } else { b.is_some_and(|c| c >> (i + 2) & 1 == 0) };
            cbp |= self.r.dec(73 + ca as usize + 2 * cb as usize) << i;
        }
        let (ca, cb) = (a.map_or(0, |c| c >> 4), b.map_or(0, |c| c >> 4));
        if self.r.dec(77 + (ca != 0) as usize + 2 * (cb != 0) as usize) == 1 {
            cbp |= (1 + self.r.dec(81 + (ca == 2) as usize + 2 * (cb == 2) as usize)) << 4;
        }
        cbp
    }

    /// Indice de contexte (CABAC) ou nombre de coefficients prédit (CAVLC) d'un bloc d'après ses voisins.
    #[inline]
    fn block_ctx(&self, left: Option<u8>, top: Option<u8>) -> (usize, i32) {
        let d = (self.m.ty & T_INTRA != 0) as usize;
        let inc = left.map_or(d, |v| (v != 0) as usize) + 2 * top.map_or(d, |v| (v != 0) as usize);
        let nc = match (left, top) {
            (Some(a), Some(b)) => (a as i32 + b as i32 + 1) >> 1,
            (Some(a), None) | (None, Some(a)) => a as i32,
            _ => 0,
        };
        (inc, nc)
    }

    /// Coefficients du macrobloc (7.3.5.3), déquantifiés au passage (8.5).
    fn residual(&mut self) -> bool {
        let cabac = self.s.cabac;
        let (qp, w4) = (self.qp as usize, self.mbw * 4);
        let (ls, sh) = (LEVEL_SCALE[qp % 6], qp / 6);
        let mut lev = [0i32; 16];
        let (av_a, av_b) = (self.m.avail[0], self.m.avail[1]);
        let i16 = self.m.ty == T_I16;
        let addr = self.m.addr;
        if i16 {
            // Bloc DC de luma : transformée de Hadamard puis mise à l'échelle (8.5.8).
            let b = self.blk(0, 0);
            let n = if cabac {
                let d = |ok: bool, a: usize| if ok { (self.mbi[a].dc & 1) as usize } else { 1 };
                let inc = d(av_a, addr.wrapping_sub(1)) + 2 * d(av_b, addr.wrapping_sub(self.mbw));
                self.r.residual_cabac(0, inc, 16, &mut lev)
            } else {
                let nc = self.block_ctx(av_a.then(|| self.nnz[b - 1]), av_b.then(|| self.nnz[b - w4])).1;
                match self.r.residual_cavlc(nc, 16, &mut lev) {
                    Some(n) => n,
                    None => return false,
                }
            };
            let m = &mut *self.m;
            for c in m.coef[..256].chunks_exact_mut(16) {
                c[0] = 0;
            }
            if n != 0 {
                m.dc |= 1;
                let mut c = [0i32; 16];
                for k in 0..16 {
                    c[ZIGZAG[k] as usize] = lev[k].clamp(-32768, 32767);
                }
                lev = [0; 16];
                for i in 0..4 {
                    let (a, b, d, e) = (c[4 * i] + c[4 * i + 1], c[4 * i] - c[4 * i + 1], c[4 * i + 2] + c[4 * i + 3], c[4 * i + 2] - c[4 * i + 3]);
                    (c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]) = (a + d, a - d, b - e, b + e);
                }
                for i in 0..4 {
                    let (a, b, d, e) = (c[i] + c[i + 4], c[i] - c[i + 4], c[i + 8] + c[i + 12], c[i + 8] - c[i + 12]);
                    (c[i], c[i + 4], c[i + 8], c[i + 12]) = (a + d, a - d, b - e, b + e);
                }
                for (k, f) in c.iter().enumerate() {
                    let v = f * ls[0] * 16;
                    let v = if qp >= 36 { v << (sh - 6) } else { (v + (1 << (5 - sh))) >> (6 - sh) };
                    m.coef[k * 16] = v.clamp(-32768, 32767);
                    m.nz[k] |= v != 0;
                }
            }
        }
        // Blocs 4×4 de luma, par quart de macrobloc codé.
        for i in 0..16 {
            let (x, y) = (BLK_X[i] as usize, BLK_Y[i] as usize);
            let (b, k) = (self.blk(x, y), x + 4 * y);
            if self.m.cbp >> (i / 4) & 1 == 0 {
                self.nnz[b] = 0;
                if !i16 {
                    self.m.coef[k * 16..k * 16 + 16].fill(0);
                } else {
                    self.m.coef[k * 16 + 1..k * 16 + 16].fill(0);
                }
                continue;
            }
            let left = (x > 0 || av_a).then(|| self.nnz[b - 1]);
            let top = (y > 0 || av_b).then(|| self.nnz[b.wrapping_sub(w4)]);
            let (inc, nc) = self.block_ctx(left, top);
            let (max, first) = if i16 { (15, 1) } else { (16, 0) };
            let n = if cabac {
                self.r.residual_cabac(if i16 { 1 } else { 2 }, inc, max, &mut lev)
            } else {
                match self.r.residual_cavlc(nc, max, &mut lev) {
                    Some(n) => n,
                    None => return false,
                }
            };
            self.nnz[b] = n as u8;
            let c = &mut self.m.coef[k * 16..k * 16 + 16];
            c[first..].fill(0);
            if n != 0 {
                self.m.nz[k] = true;
                for s in 0..max {
                    if lev[s] != 0 {
                        let p = ZIGZAG[s + first] as usize;
                        c[p] = ((lev[s].clamp(-32768, 32767) * ls[CLASS[p] as usize]) << sh).clamp(-32768, 32767);
                        lev[s] = 0;
                    }
                }
            }
        }
        // Chroma : blocs DC 2×2 (8.5.9) puis blocs AC.
        let chroma = self.m.cbp >> 4;
        let qpc = QPC[(self.qp + self.s.cqp).clamp(0, 51) as usize] as usize;
        let (ls, sh) = (LEVEL_SCALE[qpc % 6], qpc / 6);
        self.m.coef[256..].fill(0);
        if chroma != 0 {
            for c in 0..2 {
                let n = if cabac {
                    let d = |ok: bool, a: usize| if ok { (self.mbi[a].dc >> (1 + c) & 1) as usize } else { (self.m.ty & T_INTRA != 0) as usize };
                    let inc = d(av_a, addr.wrapping_sub(1)) + 2 * d(av_b, addr.wrapping_sub(self.mbw));
                    self.r.residual_cabac(3, inc, 4, &mut lev)
                } else {
                    match self.r.residual_cavlc(-1, 4, &mut lev) {
                        Some(n) => n,
                        None => return false,
                    }
                };
                if n != 0 {
                    let m = &mut *self.m;
                    m.dc |= 2 << c;
                    let l = [lev[0].clamp(-32768, 32767), lev[1].clamp(-32768, 32767), lev[2].clamp(-32768, 32767), lev[3].clamp(-32768, 32767)];
                    lev = [0; 16];
                    let f = [l[0] + l[1] + l[2] + l[3], l[0] - l[1] + l[2] - l[3], l[0] + l[1] - l[2] - l[3], l[0] - l[1] - l[2] + l[3]];
                    for k in 0..4 {
                        let v = (((f[k] * ls[0] * 16) << sh) >> 5).clamp(-32768, 32767);
                        m.coef[256 + (c * 4 + k) * 16] = v;
                        m.nz[16 + c * 4 + k] |= v != 0;
                    }
                }
            }
        }
        let (w2, o) = (self.mbw * 2, self.m.y * 2 * self.mbw * 2 + self.m.x * 2);
        for c in 0..2 {
            for k in 0..4 {
                let (x, y) = (k & 1, k >> 1);
                let b = o + y * w2 + x;
                if chroma != 2 {
                    self.nnzc[c][b] = 0;
                    continue;
                }
                let left = (x > 0 || av_a).then(|| self.nnzc[c][b - 1]);
                let top = (y > 0 || av_b).then(|| self.nnzc[c][b.wrapping_sub(w2)]);
                let (inc, nc) = self.block_ctx(left, top);
                let n = if cabac {
                    self.r.residual_cabac(4, inc, 15, &mut lev)
                } else {
                    match self.r.residual_cavlc(nc, 15, &mut lev) {
                        Some(n) => n,
                        None => return false,
                    }
                };
                self.nnzc[c][b] = n as u8;
                if n != 0 {
                    self.m.nz[16 + c * 4 + k] = true;
                    let d = &mut self.m.coef[256 + (c * 4 + k) * 16..][..16];
                    for s in 0..15 {
                        if lev[s] != 0 {
                            let p = ZIGZAG[s + 1] as usize;
                            d[p] = ((lev[s].clamp(-32768, 32767) * ls[CLASS[p] as usize]) << sh).clamp(-32768, 32767);
                            lev[s] = 0;
                        }
                    }
                }
            }
        }
        true
    }

    /// Mouvement du voisin (x, y), en blocs 4×4 relatifs au macrobloc, vu par la partition de rang z :
    /// (indice de référence, vecteur) ; −1 sans prédiction dans la liste, −2 indisponible.
    #[inline]
    fn neigh(&self, l: usize, x: i32, y: i32, z: u8) -> (i32, [i16; 2]) {
        let a = &self.m.avail;
        let ok = if y < 0 {
            if x < 0 {
                a[3]
            } else if x < 4 {
                a[1]
            } else {
                a[2]
            }
        } else if x < 0 {
            a[0]
        } else {
            x < 4 && ZS[y as usize][x as usize] < z
        };
        if !ok {
            return (-2, [0; 2]);
        }
        let b = ((self.m.y * 4) as i32 + y) as usize * self.mbw * 4 + ((self.m.x * 4) as i32 + x) as usize;
        (self.cur.refi[l][b] as i32, self.cur.mv[l][b])
    }

    /// Prédiction d'un vecteur (8.4.1.3) pour la partition (x, y) large de w blocs, référence r.
    /// dir : 1 et 2 partitions haute et basse d'un 16×8, 3 et 4 gauche et droite d'un 8×16.
    fn mvp(&self, l: usize, x: i32, y: i32, w: i32, r: i32, dir: u8, z: u8) -> [i16; 2] {
        let a = self.neigh(l, x - 1, y, z);
        let b = self.neigh(l, x, y - 1, z);
        let mut c = self.neigh(l, x + w, y - 1, z);
        if c.0 == -2 {
            c = self.neigh(l, x - 1, y - 1, z);
        }
        match dir {
            1 if b.0 == r => return b.1,
            2 | 3 if a.0 == r => return a.1,
            4 if c.0 == r => return c.1,
            _ => {}
        }
        if b.0 == -2 && c.0 == -2 && a.0 != -2 {
            return a.1;
        }
        match (a.0 == r, b.0 == r, c.0 == r) {
            (true, false, false) => a.1,
            (false, true, false) => b.1,
            (false, false, true) => c.1,
            _ => [median(a.1[0], b.1[0], c.1[0]), median(a.1[1], b.1[1], c.1[1])],
        }
    }

    /// Macrobloc inter (7.3.5.1, 7.3.5.2) : partitions, indices de référence, vecteurs.
    fn inter(&mut self, t: u32) -> bool {
        let (b_slice, cabac) = (self.s.ty == B, self.s.cabac);
        // Partitions : (x, y, largeur, hauteur, listes, forme des sous-partitions, direction de prédiction).
        let mut parts = [(0u8, 0u8, 4u8, 4u8, 1u8, 0u8, 0u8); 4];
        let mut n = 1;
        let mut direct = 0u8;
        let (shape, pred) = if !b_slice {
            (t.min(3), [1, 1])
        } else {
            match t {
                0 => {
                    self.m.ty = T_DIRECT;
                    for l in 0..2 {
                        self.set_motion(l, 0, 0, 4, 4, -1, [0; 2]);
                    }
                    self.direct(15);
                    return true;
                }
                1..=3 => (0, [t as u8; 2]),
                4..=21 => (1 + (t & 1), B_PAIRS[(t as usize - 4) / 2]),
                _ => (3, [0; 2]),
            }
        };
        match shape {
            0 => parts[0].4 = pred[0],
            1 => {
                parts[0] = (0, 0, 4, 2, pred[0], 0, 1);
                parts[1] = (0, 2, 4, 2, pred[1], 0, 2);
                n = 2;
            }
            2 => {
                parts[0] = (0, 0, 2, 4, pred[0], 0, 3);
                parts[1] = (2, 0, 2, 4, pred[1], 0, 4);
                n = 2;
            }
            _ => {
                n = 4;
                for q in 0..4 {
                    let st = if cabac {
                        let r = &mut self.r;
                        if !b_slice {
                            if r.dec(21) == 1 {
                                0
                            } else if r.dec(22) == 0 {
                                1
                            } else {
                                3 - r.dec(23)
                            }
                        } else if r.dec(36) == 0 {
                            0
                        } else if r.dec(37) == 0 {
                            1 + r.dec(39)
                        } else if r.dec(38) == 0 {
                            3 + (r.dec(39) << 1 | r.dec(39))
                        } else if r.dec(39) == 0 {
                            7 + (r.dec(39) << 1 | r.dec(39))
                        } else {
                            11 + r.dec(39)
                        }
                    } else {
                        self.r.ue()
                    };
                    if st > if b_slice { 12 } else { 3 } {
                        return false;
                    }
                    let (p, s) = if b_slice { B_SUB[st as usize] } else { (1, st as u8) };
                    if p == 0 {
                        direct |= 1 << q;
                    }
                    parts[q] = ((q as u8 & 1) * 2, (q as u8 >> 1) * 2, 2, 2, p, s, 0);
                }
            }
        }
        // Indices de référence : toute la liste 0, puis toute la liste 1.
        for l in 0..2 {
            let nref = self.s.nref[l];
            for &(x, y, w, h, p, _, _) in &parts[..n] {
                let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
                if p >> l & 1 == 0 {
                    self.set_motion(l, x, y, w, h, -1, [0; 2]);
                    continue;
                }
                let r = if nref <= 1 || (!b_slice && t == 4) {
                    0
                } else if cabac {
                    let b = self.blk(x, y);
                    let ca = (x > 0 || self.m.avail[0]) && self.refc[b - 1] >> l & 1 != 0;
                    let cb = (y > 0 || self.m.avail[1]) && self.refc[b.wrapping_sub(self.mbw * 4)] >> l & 1 != 0;
                    let r = &mut self.r;
                    let mut v = 0;
                    if r.dec(54 + ca as usize + 2 * cb as usize) == 1 {
                        v = 1;
                        let mut c = 58;
                        while v < 32 && r.dec(c) == 1 {
                            v += 1;
                            c = 59;
                        }
                    }
                    v
                } else if nref == 2 {
                    1 - self.r.u(1) as usize
                } else {
                    self.r.ue() as usize
                };
                if r >= nref {
                    return false;
                }
                self.set_motion(l, x, y, w, h, r as i8, [0; 2]);
                if r > 0 {
                    for j in y..y + h {
                        let b = self.blk(x, j);
                        for f in &mut self.refc[b..b + w] {
                            *f |= 1 << l;
                        }
                    }
                }
            }
        }
        if direct != 0 {
            self.direct(direct);
        }
        // Écarts de vecteurs et vecteurs.
        for l in 0..2 {
            for &(px, py, pw, ph, p, s, dir) in &parts[..n] {
                if p >> l & 1 == 0 {
                    continue;
                }
                let r = self.cur.refi[l][self.blk(px as usize, py as usize)] as i32;
                let whole: [(u8, u8, u8, u8); 1] = [(0, 0, pw, ph)];
                let subs: &[(u8, u8, u8, u8)] = if shape == 3 { SUBS[s as usize] } else { &whole };
                for &(sx, sy, w, h) in subs {
                    let (x, y, w, h) = ((px + sx) as usize, (py + sy) as usize, w as usize, h as usize);
                    let b = self.blk(x, y);
                    let d = if cabac {
                        let (mut sa, mut sb) = ([0u8; 2], [0u8; 2]);
                        if x > 0 || self.m.avail[0] {
                            sa = self.mvd[l][b - 1];
                        }
                        if y > 0 || self.m.avail[1] {
                            sb = self.mvd[l][b.wrapping_sub(self.mbw * 4)];
                        }
                        let dx = self.r.cabac_mvd(40, sa[0] as u32 + sb[0] as u32);
                        let dy = self.r.cabac_mvd(47, sa[1] as u32 + sb[1] as u32);
                        let abs = [dx.unsigned_abs().min(255) as u8, dy.unsigned_abs().min(255) as u8];
                        for j in y..y + h {
                            let b = self.blk(x, j);
                            self.mvd[l][b..b + w].fill(abs);
                        }
                        [dx, dy]
                    } else {
                        [self.r.se(), self.r.se()]
                    };
                    let p = self.mvp(l, x as i32, y as i32, w as i32, r, dir, ZS[y][x]);
                    let mv = [(p[0] as i32 + d[0]) as i16, (p[1] as i32 + d[1]) as i16];
                    for j in y..y + h {
                        let b = self.blk(x, j);
                        self.cur.mv[l][b..b + w].fill(mv);
                    }
                }
            }
        }
        true
    }

    /// Prédiction directe (8.4.1.2) des quarts de macrobloc du masque : spatiale ou temporelle.
    fn direct(&mut self, mask: u8) {
        let col = self.s.rl[1][0];
        let (w4, d8) = (self.mbw * 4, self.a.direct8);
        let mut refs = [-1i32; 2];
        let mut mvs = [[0i16; 2]; 2];
        if self.s.direct_spatial {
            for l in 0..2 {
                let (a, b) = (self.neigh(l, -1, 0, 0).0, self.neigh(l, 0, -1, 0).0);
                let mut c = self.neigh(l, 4, -1, 0).0;
                if c == -2 {
                    c = self.neigh(l, -1, -1, 0).0;
                }
                let minpos = |x: i32, y: i32| if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) };
                refs[l] = minpos(a, minpos(b, c));
            }
            if refs[0] < 0 && refs[1] < 0 {
                refs = [0, 0];
            } else {
                for l in 0..2 {
                    if refs[l] >= 0 {
                        mvs[l] = self.mvp(l, 0, 0, 4, refs[l], 0, 0);
                    }
                }
            }
        }
        for q in 0..4 {
            if mask >> q & 1 == 0 {
                continue;
            }
            for k in 0..4 {
                let (x, y) = ((q & 1) * 2 + (k & 1), (q >> 1) * 2 + (k >> 1));
                // Bloc co-localisé : le coin du quart si le flux l'impose (direct_8x8_inference).
                let (cx, cy) = if d8 { ((q & 1) * 3, (q >> 1) * 3) } else { (x, y) };
                let cb = (self.m.y * 4 + cy) * w4 + self.m.x * 4 + cx;
                let cp = &self.pics[col];
                let cl = if cp.refi[0][cb] >= 0 { 0 } else { 1 };
                let (cref, cmv, cuid) = (cp.refi[cl][cb], cp.mv[cl][cb], cp.refu[cl][cb]);
                let b = self.blk(x, y);
                if self.s.direct_spatial {
                    let still = !self.s.col_long && cref == 0 && cmv[0].abs() <= 1 && cmv[1].abs() <= 1;
                    for l in 0..2 {
                        let (r, mv) = if refs[l] < 0 {
                            (-1, [0; 2])
                        } else if refs[l] == 0 && still {
                            (0, [0; 2])
                        } else {
                            (refs[l] as i8, mvs[l])
                        };
                        self.cur.refi[l][b] = r;
                        self.cur.mv[l][b] = mv;
                    }
                } else {
                    let (r0, mvc) = if cref < 0 { (0, [0i16; 2]) } else { (self.s.ruid[0][..self.s.nref[0]].iter().position(|&u| u == cuid).unwrap_or(0), cmv) };
                    let f = self.s.dsf[r0];
                    let (mv0, mv1) = if f == i32::MAX {
                        (mvc, [0; 2])
                    } else {
                        let m = [((f * mvc[0] as i32 + 128) >> 8) as i16, ((f * mvc[1] as i32 + 128) >> 8) as i16];
                        (m, [m[0] - mvc[0], m[1] - mvc[1]])
                    };
                    self.cur.refi[0][b] = r0 as i8;
                    self.cur.mv[0][b] = mv0;
                    self.cur.refi[1][b] = 0;
                    self.cur.mv[1][b] = mv1;
                }
            }
        }
    }
}
