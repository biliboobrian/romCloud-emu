//! Décodeur vidéo H.264 (UIT-T H.264) : profils de base et principal, images progressives 4:2:0 de 8 bits.
//! Écrit d'après la norme : en-têtes, tampon d'images et listes de références ici, macroblocs dans
//! h264_mb.rs, prédictions, transformées et filtre de blocs dans h264_rec.rs, tables dans h264_tab.rs.
//! Refusé proprement (rien ne sort) : entrelacé, MBAFF, groupes de tranches, transformée 8×8, tranches SP/SI.
use super::h264_mb::{Mb, MbI};
use super::h264_tab::*;
use std::collections::VecDeque;

/// Marge de chaque plan de luma, en pixels (la moitié en chroma) : les vecteurs sortent de l'image.
pub const PAD: usize = 32;
pub const P: u8 = 0;
pub const B: u8 = 1;
pub const I: u8 = 2;

/// Lecteur de bits d'une unité sans octets d'échappement, et décodeur arithmétique (9.3).
pub struct Rd {
    pub buf: Vec<u8>,
    pub pos: usize,
    range: u32,
    off: u32,
    nb: i32,
    cpos: usize,
    /// États des contextes : indice de probabilité × 2 + symbole le plus probable.
    pub st: [u8; 460],
}
impl Default for Rd {
    fn default() -> Rd {
        Rd { buf: Vec::new(), pos: 0, range: 0, off: 0, nb: 0, cpos: 0, st: [0; 460] }
    }
}
impl Rd {
    /// Charge une unité NAL (sans son octet d'en-tête) en retirant les octets d'échappement 00 00 03.
    pub fn load(&mut self, src: &[u8]) {
        self.buf.clear();
        self.pos = 0;
        let mut z = 0;
        for &b in src {
            if z >= 2 && b == 3 {
                z = 0;
                continue;
            }
            self.buf.push(b);
            z = if b == 0 { z + 1 } else { 0 };
        }
    }
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        let i = self.pos >> 3;
        let v = if i + 4 <= self.buf.len() {
            u32::from_be_bytes([self.buf[i], self.buf[i + 1], self.buf[i + 2], self.buf[i + 3]])
        } else {
            (0..4).fold(0, |v, k| v << 8 | *self.buf.get(i + k).unwrap_or(&0) as u32)
        };
        (v << (self.pos & 7)) >> (32 - n)
    }
    /// n bits, n de 0 à 32.
    pub fn u(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else if n <= 24 {
            let v = self.peek(n);
            self.pos += n as usize;
            v
        } else {
            let h = self.u(n - 16);
            h << 16 | self.u(16)
        }
    }
    #[inline]
    pub fn bit(&mut self) -> bool {
        self.u(1) != 0
    }
    pub fn ue(&mut self) -> u32 {
        let mut z = 0;
        while z < 32 && !self.bit() {
            z += 1;
        }
        ((1u64 << z) - 1 + self.u(z) as u64) as u32
    }
    pub fn se(&mut self) -> i32 {
        let k = self.ue();
        if k & 1 != 0 {
            (k / 2 + 1) as i32
        } else {
            -((k / 2) as i32)
        }
    }
    pub fn over(&self) -> bool {
        self.pos > self.buf.len() * 8
    }
    /// more_rbsp_data : il reste autre chose que le bit d'arrêt et ses zéros.
    pub fn more(&self) -> bool {
        let Some(last) = self.buf.iter().rposition(|&b| b != 0) else { return false };
        self.pos < last * 8 + 7 - self.buf[last].trailing_zeros() as usize
    }

    /// Initialise le décodeur arithmétique à l'octet courant (9.3.1.2).
    pub fn cabac_start(&mut self) {
        self.cpos = self.pos.div_ceil(8);
        self.range = 510;
        self.off = 0;
        for _ in 0..3 {
            self.off = self.off << 8 | self.next_byte();
        }
        self.nb = 15;
    }
    /// États initiaux des contextes selon le QP de la tranche (9.3.1.1).
    pub fn cabac_contexts(&mut self, table: usize, qp: i32) {
        for (s, mn) in self.st.iter_mut().zip(&CABAC_INIT[table]) {
            let pre = (((mn[0] as i32 * qp.clamp(0, 51)) >> 4) + mn[1] as i32).clamp(1, 126);
            *s = if pre <= 63 { ((63 - pre) << 1) as u8 } else { ((pre - 64) << 1 | 1) as u8 };
        }
    }
    #[inline]
    fn next_byte(&mut self) -> u32 {
        let b = *self.buf.get(self.cpos).unwrap_or(&0) as u32;
        self.cpos += 1;
        b
    }
    #[inline]
    fn refill(&mut self) {
        if self.nb < 8 {
            self.off = self.off << 16 | self.next_byte() << 8;
            self.off |= self.next_byte();
            self.nb += 16;
        }
    }
    /// Décision avec contexte (9.3.3.2.1). Le registre garde nb bits d'avance sur la norme.
    #[inline]
    pub fn dec(&mut self, c: usize) -> u32 {
        let s = self.st[c];
        let p = (s >> 1) as usize;
        let lps = RANGE_LPS[p][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        let thr = self.range << self.nb;
        if self.off < thr {
            self.st[c] = s + if p < 62 { 2 } else { 0 };
            if self.range < 256 {
                self.range <<= 1;
                self.nb -= 1;
                self.refill();
            }
            (s & 1) as u32
        } else {
            self.off -= thr;
            self.range = lps;
            self.st[c] = TRANS_LPS[p] << 1 | if p == 0 { !s & 1 } else { s & 1 };
            let sh = lps.leading_zeros() - 23;
            self.range <<= sh;
            self.nb -= sh as i32;
            self.refill();
            (!s & 1) as u32
        }
    }
    /// Décision équiprobable (9.3.3.2.3).
    #[inline]
    pub fn bypass(&mut self) -> u32 {
        self.nb -= 1;
        let thr = self.range << self.nb;
        let b = if self.off >= thr {
            self.off -= thr;
            1
        } else {
            0
        };
        self.refill();
        b
    }
    /// Décision de fin (9.3.3.2.4) : fin de tranche ou macrobloc I_PCM.
    pub fn terminate(&mut self) -> bool {
        self.range -= 2;
        if self.off >= self.range << self.nb {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.nb -= 1;
            self.refill();
        }
        false
    }
    /// Position, en bits, du pointeur de la norme : les bits d'avance ne sont pas encore lus.
    pub fn cabac_pos(&self) -> usize {
        (self.cpos * 8).saturating_sub(self.nb as usize)
    }
    /// Après la décision de fin : le dernier bit lu est le bit d'arrêt, suivi de zéros seulement.
    pub fn cabac_end_ok(&self) -> bool {
        let p = self.cabac_pos();
        if p == 0 || p > self.buf.len() * 8 {
            return false;
        }
        let q = p - 1;
        self.buf[q >> 3] >> (7 - (q & 7)) & 1 == 1
            && (p & 7 == 0 || self.buf[p >> 3] & (0xFF >> (p & 7)) == 0)
            && self.buf[p.div_ceil(8)..].iter().all(|&b| b == 0)
    }
}

#[derive(Clone, Default)]
pub struct Sps {
    pub profile: u32,
    pub level: u32,
    pub log2_fn: u32,
    pub poc_type: u32,
    pub log2_poc: u32,
    pub delta_zero: bool,
    pub off_non_ref: i32,
    pub off_top_bottom: i32,
    pub cycle: Vec<i32>,
    pub num_ref: u32,
    pub mbw: usize,
    pub mbh: usize,
    pub direct8: bool,
    pub crop: [u32; 4],
    /// Images à garder avant de sortir la première (VUI), si annoncé.
    pub reorder: Option<u32>,
}
#[derive(Clone, Default)]
pub struct Pps {
    pub sps: usize,
    pub cabac: bool,
    pub poc_present: bool,
    pub nref: [u32; 2],
    pub weighted: bool,
    pub bipred: u32,
    pub qp: i32,
    pub cqp: i32,
    pub deblock_ctl: bool,
    pub constrained: bool,
    pub redundant: bool,
}

/// Poids explicites d'une référence : (poids, décalage) de luma puis de chaque chroma.
#[derive(Clone, Copy, Default)]
pub struct Wt {
    pub l: (i32, i32),
    pub c: [(i32, i32); 2],
}

/// En-tête de tranche (7.3.3).
#[derive(Clone, Default)]
pub struct Hdr {
    pub first_mb: usize,
    pub ty: u8,
    pub pps: usize,
    pub frame_num: i32,
    pub idr: bool,
    pub idr_id: u32,
    pub ref_idc: u8,
    pub poc_lsb: i32,
    pub delta_bottom: i32,
    pub delta_poc: [i32; 2],
    pub direct_spatial: bool,
    pub nref: [usize; 2],
    pub reorder: [Vec<(u32, u32)>; 2],
    pub ldenom: u32,
    pub cdenom: u32,
    pub wt: [Vec<Wt>; 2],
    pub long_ref: bool,
    pub adaptive: bool,
    pub mmco: Vec<[u32; 3]>,
    pub cabac_init: usize,
    pub qp: i32,
    pub deblock: u32,
    pub alpha: i32,
    pub beta: i32,
}

/// Image décodée : plans avec marges, et mouvement par bloc 4×4 (prédiction directe, filtre de blocs).
#[derive(Default)]
pub struct Pic {
    pub y: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub mv: [Vec<[i16; 2]>; 2],
    pub refi: [Vec<i8>; 2],
    /// Identité de l'image de référence de chaque bloc, −1 sans référence.
    pub refu: [Vec<i32>; 2],
    pub poc: i32,
    pub frame_num: i32,
    pub fnw: i32,
    pub long_idx: i32,
    pub sref: bool,
    pub lref: bool,
    /// Attend sa sortie ; busy : sortie mais pas encore reprise par l'appelant (ou en cours de décodage).
    pub wait: bool,
    pub busy: bool,
    pub uid: i32,
}

/// Image rendue à l'appelant : plans sans marges.
pub struct Frame<'a> {
    pub w: usize,
    pub h: usize,
    pub y: &'a [u8],
    pub ys: usize,
    pub cb: &'a [u8],
    pub cr: &'a [u8],
    pub cs: usize,
    pub poc: i32,
}

/// Tranche en cours : listes de références, poids, réglages du filtre.
#[derive(Default)]
pub struct Sl {
    pub ty: u8,
    pub id: u16,
    pub nref: [usize; 2],
    pub rl: [[usize; 32]; 2],
    pub ruid: [[i32; 32]; 2],
    pub direct_spatial: bool,
    /// 0 : moyenne simple, 1 : poids explicites, 2 : poids implicites.
    pub wmode: u8,
    pub ldenom: u32,
    pub cdenom: u32,
    pub wt: [Vec<Wt>; 2],
    /// Poids implicites (w0, w1) par couple de références, et facteur d'échelle du direct temporel.
    pub implicit: Vec<(i32, i32)>,
    pub dsf: [i32; 32],
    pub cabac: bool,
    pub constrained: bool,
    pub cqp: i32,
    pub col_long: bool,
}
#[derive(Clone, Copy, Default)]
pub struct SlDeblock {
    pub idc: u32,
    pub alpha: i32,
    pub beta: i32,
    pub cqp: i32,
}

pub struct Decoder {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    pub(super) r: Rd,
    pub(super) pics: Vec<Pic>,
    pub(super) cur: Pic,
    ci: usize,
    on: bool,
    first: Hdr,
    pub(super) a: Sps,
    pub(super) mbw: usize,
    pub(super) mbh: usize,
    pub(super) s: Sl,
    pub(super) slices: Vec<SlDeblock>,
    pub(super) mbi: Vec<MbI>,
    pub(super) nnz: Vec<u8>,
    pub(super) nnzc: [Vec<u8>; 2],
    pub(super) ipm: Vec<i8>,
    pub(super) mvd: [Vec<[u8; 2]>; 2],
    pub(super) refc: Vec<u8>,
    pub(super) m: Box<Mb>,
    pub(super) qp: i32,
    pub(super) dqp_nz: bool,
    done: usize,
    synced: bool,
    uid: i32,
    out: VecDeque<usize>,
    reorder: usize,
    max_long: i32,
    prev_ref_fn: i32,
    prev_fn: i32,
    prev_fn_off: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_mmco5: bool,
    /// Comptes de contrôle : tranches dont la fin n'est pas tombée juste, images décodées.
    pub errors: u32,
    pub pictures: u32,
}

impl Default for Decoder {
    fn default() -> Decoder {
        Decoder::new()
    }
}

fn hrd(r: &mut Rd) {
    let n = r.ue().min(31) + 1;
    r.u(8);
    for _ in 0..n {
        r.ue();
        r.ue();
        r.u(1);
    }
    r.u(20);
}
fn scaling_list(r: &mut Rd, n: usize) {
    let (mut last, mut next) = (8i32, 8i32);
    for _ in 0..n {
        if next != 0 {
            next = (last + r.se() + 256) % 256;
        }
        last = if next == 0 { last } else { next };
    }
}

/// Jeu de paramètres de séquence (7.3.2.1) ; None si le flux sort de ce que le décodeur sait faire.
fn parse_sps(r: &mut Rd) -> Option<(usize, Sps)> {
    let mut s = Sps { profile: r.u(8), ..Default::default() };
    r.u(8);
    s.level = r.u(8);
    let id = r.ue() as usize;
    let mut ok = id < 32;
    if matches!(s.profile, 100 | 110 | 122 | 144 | 244 | 44 | 83 | 86 | 118 | 128) {
        let fmt = r.ue();
        if fmt == 3 {
            r.u(1);
        }
        ok &= fmt == 1 && r.ue() == 0 && r.ue() == 0;
        r.u(1);
        if r.bit() {
            for i in 0..8 {
                if r.bit() {
                    scaling_list(r, if i < 6 { 16 } else { 64 });
                    ok = false;
                }
            }
        }
    }
    s.log2_fn = r.ue() + 4;
    s.poc_type = r.ue();
    match s.poc_type {
        0 => s.log2_poc = r.ue() + 4,
        1 => {
            s.delta_zero = r.bit();
            s.off_non_ref = r.se();
            s.off_top_bottom = r.se();
            let n = r.ue().min(255);
            s.cycle = (0..n).map(|_| r.se()).collect();
        }
        _ => {}
    }
    s.num_ref = r.ue();
    r.u(1);
    s.mbw = r.ue() as usize + 1;
    s.mbh = r.ue() as usize + 1;
    // Images entières seulement : ni trames ni MBAFF.
    if !r.bit() {
        r.u(1);
        ok = false;
    }
    s.direct8 = r.bit();
    if r.bit() {
        for c in &mut s.crop {
            *c = r.ue();
        }
    }
    if r.bit() {
        if r.bit() && r.u(8) == 255 {
            r.u(32);
        }
        if r.bit() {
            r.u(1);
        }
        if r.bit() {
            r.u(4);
            if r.bit() {
                r.u(24);
            }
        }
        if r.bit() {
            r.ue();
            r.ue();
        }
        if r.bit() {
            r.u(32);
            r.u(32);
            r.u(1);
        }
        let (nal, vcl);
        nal = r.bit();
        if nal {
            hrd(r);
        }
        vcl = r.bit();
        if vcl {
            hrd(r);
        }
        if nal || vcl {
            r.u(1);
        }
        r.u(1);
        if r.bit() {
            r.u(1);
            for _ in 0..4 {
                r.ue();
            }
            s.reorder = Some(r.ue());
            r.ue();
        }
    }
    ok &= !r.over() && s.poc_type <= 2 && s.log2_fn <= 16 && s.log2_poc <= 16 && s.num_ref <= 16;
    ok &= s.mbw <= 256 && s.mbh <= 256 && s.mbw * s.mbh <= 36864;
    ok &= (s.crop[0] + s.crop[1]) as usize * 2 < s.mbw * 16 && (s.crop[2] + s.crop[3]) as usize * 2 < s.mbh * 16;
    ok.then_some((id, s))
}

/// Jeu de paramètres d'image (7.3.2.2).
fn parse_pps(r: &mut Rd) -> Option<(usize, Pps)> {
    let id = r.ue() as usize;
    let mut p = Pps { sps: r.ue() as usize, cabac: r.bit(), poc_present: r.bit(), ..Default::default() };
    let mut ok = id < 256 && p.sps < 32 && r.ue() == 0;
    p.nref = [r.ue() + 1, r.ue() + 1];
    p.weighted = r.bit();
    p.bipred = r.u(2);
    p.qp = 26 + r.se();
    r.se();
    p.cqp = r.se();
    p.deblock_ctl = r.bit();
    p.constrained = r.bit();
    p.redundant = r.bit();
    // Transformée 8×8 ou matrices de quantification (profil élevé) : refusé.
    if r.more() && (r.bit() || r.bit()) {
        ok = false;
    }
    ok &= !r.over() && p.nref[0] <= 32 && p.nref[1] <= 32 && p.bipred < 3 && (0..=51).contains(&p.qp) && (-12..=12).contains(&p.cqp);
    ok.then_some((id, p))
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder {
            sps: vec![None; 32],
            pps: vec![None; 256],
            r: Rd::default(),
            pics: Vec::new(),
            cur: Pic::default(),
            ci: 0,
            on: false,
            first: Hdr::default(),
            a: Sps::default(),
            mbw: 0,
            mbh: 0,
            s: Sl::default(),
            slices: Vec::new(),
            mbi: Vec::new(),
            nnz: Vec::new(),
            nnzc: [Vec::new(), Vec::new()],
            ipm: Vec::new(),
            mvd: [Vec::new(), Vec::new()],
            refc: Vec::new(),
            m: Box::default(),
            qp: 0,
            dqp_nz: false,
            done: 0,
            synced: false,
            uid: 0,
            out: VecDeque::new(),
            reorder: 0,
            max_long: -1,
            prev_ref_fn: 0,
            prev_fn: 0,
            prev_fn_off: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_mmco5: false,
            errors: 0,
            pictures: 0,
        }
    }

    /// Décode une unité d'accès (une image) au format de l'annexe B : unités NAL précédées de 00 00 01.
    pub fn decode(&mut self, data: &[u8]) {
        let mut at: Option<usize> = None;
        let mut i = 0;
        while i + 3 <= data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                if let Some(a) = at {
                    self.nal(&data[a..i]);
                }
                at = Some(i + 3);
                i += 3;
            } else {
                i += 1;
            }
        }
        if let Some(a) = at {
            self.nal(&data[a..]);
        }
        self.end_pic();
    }

    /// Sort tout ce qui attend, dans l'ordre d'affichage (fin de flux).
    pub fn flush(&mut self) {
        self.end_pic();
        self.bump(true);
    }

    /// Image suivante dans l'ordre d'affichage, si une est prête. Valable jusqu'au prochain décodage.
    pub fn output(&mut self) -> Option<Frame<'_>> {
        let i = self.out.pop_front()?;
        self.pics[i].busy = false;
        let (p, c) = (&self.pics[i], self.a.crop);
        let (ys, cs) = (self.mbw * 16 + 2 * PAD, self.mbw * 8 + PAD);
        let (x, y) = (c[0] as usize, c[2] as usize);
        let (w, h) = (self.mbw * 16 - 2 * (c[0] + c[1]) as usize, self.mbh * 16 - 2 * (c[2] + c[3]) as usize);
        let (yo, co) = ((PAD + 2 * y) * ys + PAD + 2 * x, (PAD / 2 + y) * cs + PAD / 2 + x);
        Some(Frame { w, h, y: &p.y[yo..], ys, cb: &p.cb[co..], cr: &p.cr[co..], cs, poc: p.poc })
    }

    fn nal(&mut self, d: &[u8]) {
        if d.is_empty() || d[0] & 0x80 != 0 {
            return;
        }
        let (ref_idc, ty) = (d[0] >> 5 & 3, d[0] & 31);
        match ty {
            1 | 5 => {
                let mut r = std::mem::take(&mut self.r);
                r.load(&d[1..]);
                let h = self.header(&mut r, ty == 5, ref_idc);
                self.r = r;
                if let Some(h) = h {
                    self.slice(h);
                }
            }
            6..=9 => {
                self.end_pic();
                let mut r = std::mem::take(&mut self.r);
                r.load(&d[1..]);
                if ty == 7 {
                    if let Some((id, s)) = parse_sps(&mut r) {
                        self.sps[id] = Some(s);
                    } else {
                        // Séquence refusée : ses tranches seront ignorées.
                        r.pos = 24;
                        let id = r.ue() as usize;
                        if id < 32 {
                            self.sps[id] = None;
                        }
                    }
                } else if ty == 8 {
                    r.pos = 0;
                    let id = r.ue() as usize;
                    r.pos = 0;
                    match parse_pps(&mut r) {
                        Some((id, p)) => self.pps[id] = Some(p),
                        None if id < 256 => self.pps[id] = None,
                        None => {}
                    }
                }
                self.r = r;
            }
            _ => {}
        }
    }

    fn header(&self, r: &mut Rd, idr: bool, ref_idc: u8) -> Option<Hdr> {
        let mut h = Hdr { first_mb: r.ue() as usize, idr, ref_idc, ..Default::default() };
        let ty = r.ue() % 5;
        h.ty = match ty {
            0 => P,
            1 => B,
            2 => I,
            _ => return None,
        };
        h.pps = r.ue() as usize;
        let pps = self.pps.get(h.pps)?.as_ref()?;
        let sps = self.sps[pps.sps].as_ref()?;
        h.frame_num = r.u(sps.log2_fn) as i32;
        if idr {
            h.idr_id = r.ue();
        }
        if sps.poc_type == 0 {
            h.poc_lsb = r.u(sps.log2_poc) as i32;
            if pps.poc_present {
                h.delta_bottom = r.se();
            }
        } else if sps.poc_type == 1 && !sps.delta_zero {
            h.delta_poc[0] = r.se();
            if pps.poc_present {
                h.delta_poc[1] = r.se();
            }
        }
        // Image redondante : ignorée.
        if pps.redundant && r.ue() != 0 {
            return None;
        }
        if h.ty == B {
            h.direct_spatial = r.bit();
        }
        h.nref = [pps.nref[0] as usize, pps.nref[1] as usize];
        if h.ty != I {
            if r.bit() {
                h.nref[0] = r.ue() as usize + 1;
                if h.ty == B {
                    h.nref[1] = r.ue() as usize + 1;
                }
            }
            if h.nref[0] > 32 || h.nref[1] > 32 {
                return None;
            }
            for l in 0..if h.ty == B { 2 } else { 1 } {
                if r.bit() {
                    loop {
                        let op = r.ue();
                        if op >= 3 || r.over() || h.reorder[l].len() > 64 {
                            break;
                        }
                        h.reorder[l].push((op, r.ue()));
                    }
                }
            }
        }
        if h.ty == I {
            h.nref = [0, 0];
        } else if h.ty == P {
            h.nref[1] = 0;
        }
        if (pps.weighted && h.ty == P) || (pps.bipred == 1 && h.ty == B) {
            h.ldenom = r.ue().min(7);
            h.cdenom = r.ue().min(7);
            for l in 0..if h.ty == B { 2 } else { 1 } {
                for _ in 0..h.nref[l] {
                    let mut w = Wt { l: (1 << h.ldenom, 0), c: [(1 << h.cdenom, 0); 2] };
                    if r.bit() {
                        w.l = (r.se(), r.se());
                    }
                    if r.bit() {
                        w.c = [(r.se(), r.se()), (r.se(), r.se())];
                    }
                    h.wt[l].push(w);
                }
            }
        }
        if ref_idc != 0 {
            if idr {
                r.u(1);
                h.long_ref = r.bit();
            } else {
                h.adaptive = r.bit();
                while h.adaptive {
                    let op = r.ue();
                    if op == 0 || op > 6 || r.over() || h.mmco.len() > 64 {
                        break;
                    }
                    let a = if op != 5 { r.ue() } else { 0 };
                    let b = if op == 3 { r.ue() } else { 0 };
                    h.mmco.push([op, a, b]);
                }
            }
        }
        if pps.cabac && h.ty != I {
            h.cabac_init = r.ue() as usize;
            if h.cabac_init > 2 {
                return None;
            }
        }
        h.qp = pps.qp + r.se();
        if pps.deblock_ctl {
            h.deblock = r.ue();
            if h.deblock != 1 {
                h.alpha = r.se() * 2;
                h.beta = r.se() * 2;
            }
        }
        let ok = !r.over() && (0..=51).contains(&h.qp) && h.deblock <= 2 && h.alpha.abs() <= 12 && h.beta.abs() <= 12;
        (ok && h.first_mb < sps.mbw * sps.mbh).then_some(h)
    }

    fn slice(&mut self, h: Hdr) {
        // Première tranche d'une nouvelle image (7.4.1.2.4) ?
        let f = &self.first;
        if self.on
            && (h.frame_num != f.frame_num
                || h.pps != f.pps
                || h.idr != f.idr
                || (h.ref_idc == 0) != (f.ref_idc == 0)
                || h.idr_id != f.idr_id
                || h.poc_lsb != f.poc_lsb
                || h.delta_bottom != f.delta_bottom
                || h.delta_poc != f.delta_poc
                || (h.first_mb == 0 && self.done > 0))
        {
            self.end_pic();
        }
        let pps = self.pps[h.pps].clone().unwrap();
        if !self.on {
            // Le décodage commence à une image IDR, ou à défaut à une image ouverte par une tranche I.
            if !self.synced && !h.idr && h.ty != I {
                return;
            }
            self.synced = true;
            self.start_pic(&h, &pps);
        }
        // Tranche P ou B sans aucune image de référence : illisible, ses macroblocs seront comblés.
        let ok = self.init_slice(&h, &pps) && self.slice_data(h.first_mb, h.qp, h.cabac_init);
        if !ok {
            self.errors += 1;
        }
    }

    fn start_pic(&mut self, h: &Hdr, pps: &Pps) {
        let sps = self.sps[pps.sps].clone().unwrap();
        let (mbw, mbh) = (sps.mbw, sps.mbh);
        if mbw != self.mbw || mbh != self.mbh {
            // Nouvelle taille : tout le tampon d'images repart de zéro.
            self.bump(true);
            for p in &mut self.pics {
                (p.sref, p.lref, p.wait) = (false, false, false);
            }
            self.out.clear();
            self.pics.clear();
            (self.mbw, self.mbh) = (mbw, mbh);
            let (n, n4) = (mbw * mbh, mbw * mbh * 16);
            self.mbi = vec![MbI::default(); n];
            self.nnz = vec![0; n4];
            self.nnzc = [vec![0; n * 4], vec![0; n * 4]];
            self.ipm = vec![0; n4];
            self.mvd = [vec![[0; 2]; n4], vec![[0; 2]; n4]];
            self.refc = vec![0; n4];
        }
        let dpb = match sps.level {
            ..=10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            _ => 184320,
        } / (mbw * mbh);
        self.reorder = match sps.reorder {
            Some(n) => n.min(16) as usize,
            None if sps.poc_type == 2 => 0,
            None => (sps.num_ref.max(1) as usize).min(dpb.clamp(1, 16)),
        };
        self.a = sps;
        let max_fn = 1 << self.a.log2_fn;
        if h.idr {
            // Tout ce qui précède sort, plus rien ne sert de référence.
            self.bump(true);
            for p in &mut self.pics {
                (p.sref, p.lref) = (false, false);
            }
            self.max_long = -1;
            self.prev_ref_fn = 0;
        } else if h.frame_num != self.prev_ref_fn && h.frame_num != (self.prev_ref_fn + 1) % max_fn {
            // Trou dans frame_num (8.2.5.2) : images « inexistantes » glissées dans la fenêtre.
            let gap = (h.frame_num - self.prev_ref_fn - 1).rem_euclid(max_fn).min(self.a.num_ref.max(1) as i32);
            for k in (1..=gap).rev() {
                let n = (h.frame_num - k).rem_euclid(max_fn);
                self.slide(n);
                let i = self.alloc();
                let last = self.pics.iter().filter(|p| p.sref).max_by_key(|p| p.uid).map(|p| (p.y.clone(), p.cb.clone(), p.cr.clone()));
                let p = &mut self.pics[i];
                if let Some((y, cb, cr)) = last {
                    (p.y, p.cb, p.cr) = (y, cb, cr);
                }
                self.uid += 1;
                (p.sref, p.frame_num, p.busy, p.uid) = (true, n, false, self.uid);
                self.prev_ref_fn = n;
            }
        }
        // Compteur d'ordre des images (8.2.1).
        let fn_off = if h.idr {
            0
        } else {
            let prev = if self.prev_mmco5 { 0 } else { self.prev_fn_off };
            prev + if self.prev_fn > h.frame_num { max_fn } else { 0 }
        };
        let poc = match self.a.poc_type {
            0 => {
                let max = 1 << self.a.log2_poc;
                let (pm, pl) = if h.idr { (0, 0) } else { (self.prev_poc_msb, self.prev_poc_lsb) };
                let msb = if h.poc_lsb < pl && pl - h.poc_lsb >= max / 2 {
                    pm + max
                } else if h.poc_lsb > pl && h.poc_lsb - pl > max / 2 {
                    pm - max
                } else {
                    pm
                };
                if h.ref_idc != 0 {
                    (self.prev_poc_msb, self.prev_poc_lsb) = (msb, h.poc_lsb);
                }
                let top = msb + h.poc_lsb;
                top.min(top + h.delta_bottom)
            }
            1 => {
                let n = self.a.cycle.len() as i32;
                let mut abs = if n != 0 { fn_off + h.frame_num } else { 0 };
                if h.ref_idc == 0 && abs > 0 {
                    abs -= 1;
                }
                let mut exp = 0;
                if abs > 0 {
                    let (cnt, inx) = ((abs - 1) / n, (abs - 1) % n);
                    exp = cnt * self.a.cycle.iter().sum::<i32>() + self.a.cycle[..=inx as usize].iter().sum::<i32>();
                }
                if h.ref_idc == 0 {
                    exp += self.a.off_non_ref;
                }
                let top = exp + h.delta_poc[0];
                top.min(top + self.a.off_top_bottom + h.delta_poc[1])
            }
            _ => {
                if h.idr {
                    0
                } else {
                    2 * (fn_off + h.frame_num) - (h.ref_idc == 0) as i32
                }
            }
        };
        self.prev_fn_off = fn_off;
        self.prev_fn = h.frame_num;
        self.prev_mmco5 = false;
        self.ci = self.alloc();
        self.cur = std::mem::take(&mut self.pics[self.ci]);
        self.pics[self.ci].busy = true;
        self.uid += 1;
        let c = &mut self.cur;
        (c.poc, c.frame_num, c.uid, c.sref, c.lref, c.wait, c.busy) = (poc, h.frame_num, self.uid, false, false, false, true);
        for m in &mut self.mbi {
            m.slice = u16::MAX;
        }
        self.slices.clear();
        self.done = 0;
        self.first = h.clone();
        self.on = true;
    }

    /// Image libre du tampon (ni référence, ni en attente de sortie), créée au besoin.
    fn alloc(&mut self) -> usize {
        let i = match self.pics.iter().position(|p| !p.sref && !p.lref && !p.wait && !p.busy) {
            Some(i) => i,
            None => {
                self.pics.push(Pic::default());
                self.pics.len() - 1
            }
        };
        let (ys, cs) = (self.mbw * 16 + 2 * PAD, self.mbw * 8 + PAD);
        let (yn, cn, n4) = (ys * (self.mbh * 16 + 2 * PAD), cs * (self.mbh * 8 + PAD), self.mbw * self.mbh * 16);
        let p = &mut self.pics[i];
        if p.y.len() != yn {
            p.y = vec![0; yn];
            p.cb = vec![128; cn];
            p.cr = vec![128; cn];
            p.mv = [vec![[0; 2]; n4], vec![[0; 2]; n4]];
            p.refi = [vec![-1; n4], vec![-1; n4]];
            p.refu = [vec![-1; n4], vec![-1; n4]];
        }
        p.busy = true;
        p.long_idx = -1;
        i
    }

    /// Fenêtre glissante (8.2.5.3) : la plus ancienne référence à court terme sort si le tampon est plein.
    fn slide(&mut self, cur_fn: i32) {
        let max_fn = 1 << self.a.log2_fn;
        let n = self.pics.iter().filter(|p| p.sref || p.lref).count();
        if n >= self.a.num_ref.max(1) as usize {
            let wrap = |p: &Pic| if p.frame_num > cur_fn { p.frame_num - max_fn } else { p.frame_num };
            if let Some(p) = self.pics.iter_mut().filter(|p| p.sref).min_by_key(|p| wrap(p)) {
                p.sref = false;
            }
        }
    }

    /// Listes de références de la tranche (8.2.4), poids implicites et facteurs du direct temporel.
    fn init_slice(&mut self, h: &Hdr, pps: &Pps) -> bool {
        let max_fn = 1 << self.a.log2_fn;
        for p in &mut self.pics {
            p.fnw = if p.frame_num > h.frame_num { p.frame_num - max_fn } else { p.frame_num };
        }
        let pics = &self.pics;
        let mut short: Vec<usize> = (0..pics.len()).filter(|&i| pics[i].sref).collect();
        let mut long: Vec<usize> = (0..pics.len()).filter(|&i| pics[i].lref).collect();
        long.sort_by_key(|&i| pics[i].long_idx);
        let poc = self.cur.poc;
        let mut lists: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        if h.ty == P {
            short.sort_by_key(|&i| -pics[i].fnw);
            lists[0] = [short, long].concat();
        } else if h.ty == B {
            let mut before: Vec<usize> = short.iter().copied().filter(|&i| pics[i].poc < poc).collect();
            let mut after: Vec<usize> = short.iter().copied().filter(|&i| pics[i].poc > poc).collect();
            before.sort_by_key(|&i| -pics[i].poc);
            after.sort_by_key(|&i| pics[i].poc);
            lists[0] = [before.clone(), after.clone(), long.clone()].concat();
            lists[1] = [after, before, long].concat();
            if lists[1].len() > 1 && lists[1] == lists[0] {
                lists[1].swap(0, 1);
            }
        }
        // Image de secours des entrées vides (flux abîmé) : la dernière décodée.
        let fallback = (0..pics.len()).filter(|&i| i != self.ci && !pics[i].y.is_empty()).max_by_key(|&i| pics[i].uid).unwrap_or(self.ci);
        let s = &mut self.s;
        for l in 0..2 {
            let n = h.nref[l];
            let list = &mut lists[l];
            list.resize(n.max(list.len()), usize::MAX);
            list.truncate(n);
            // Réordonnancement (8.2.4.3).
            let (mut pred, mut idx) = (h.frame_num, 0);
            for &(op, v) in &h.reorder[l] {
                if idx >= n {
                    break;
                }
                let found = if op < 2 {
                    let d = v as i32 + 1;
                    pred = if op == 0 { (pred - d).rem_euclid(max_fn) } else { (pred + d).rem_euclid(max_fn) };
                    let num = if pred > h.frame_num { pred - max_fn } else { pred };
                    (0..pics.len()).find(|&i| pics[i].sref && pics[i].fnw == num)
                } else {
                    (0..pics.len()).find(|&i| pics[i].lref && pics[i].long_idx == v as i32)
                };
                let Some(pic) = found else { continue };
                list.insert(idx, pic);
                idx += 1;
                if let Some(k) = (idx..list.len()).find(|&k| list[k] == pic) {
                    list.remove(k);
                }
                list.truncate(n);
            }
            for k in 0..n {
                let i = if list[k] == usize::MAX { *list.iter().find(|&&i| i != usize::MAX).unwrap_or(&fallback) } else { list[k] };
                s.rl[l][k] = i;
                s.ruid[l][k] = if i == self.ci { -2 } else { pics[i].uid };
                if i == self.ci {
                    return false;
                }
            }
        }
        s.ty = h.ty;
        s.id = self.slices.len() as u16;
        s.nref = h.nref;
        s.direct_spatial = h.direct_spatial;
        s.wmode = if (pps.weighted && h.ty == P) || (pps.bipred == 1 && h.ty == B) {
            1
        } else if pps.bipred == 2 && h.ty == B {
            2
        } else {
            0
        };
        (s.ldenom, s.cdenom) = (h.ldenom, h.cdenom);
        s.wt = h.wt.clone();
        s.cabac = pps.cabac;
        s.constrained = pps.constrained;
        s.cqp = pps.cqp;
        // Écarts de compteur d'ordre (8.4.1.2.3, 8.4.2.3.1).
        let get = |i: usize| if i == self.ci { (poc, false) } else { (pics[i].poc, pics[i].lref) };
        s.implicit.clear();
        s.dsf = [256; 32];
        if h.ty == B {
            for i0 in 0..s.nref[0] {
                let (p0, l0) = get(s.rl[0][i0]);
                for i1 in 0..s.nref[1] {
                    let (p1, l1) = get(s.rl[1][i1]);
                    let (tb, td) = ((poc - p0).clamp(-128, 127), (p1 - p0).clamp(-128, 127));
                    let mut w = (32, 32);
                    let mut f = 0;
                    if td != 0 && !l0 && !l1 {
                        let tx = (16384 + (td / 2).abs()) / td;
                        f = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                        if (-64..=128).contains(&(f >> 2)) {
                            w = (64 - (f >> 2), f >> 2);
                        }
                    }
                    s.implicit.push(w);
                    if i1 == 0 {
                        // Référence à long terme ou écart nul : le vecteur co-localisé sert tel quel.
                        s.dsf[i0] = if td != 0 && !l0 { f } else { i32::MAX };
                    }
                }
            }
            s.col_long = s.nref[1] > 0 && get(s.rl[1][0]).1;
        }
        let cqp = pps.cqp;
        self.slices.push(SlDeblock { idc: h.deblock, alpha: h.alpha, beta: h.beta, cqp });
        true
    }

    /// Fin de l'image en cours : macroblocs manquants, filtre, marges, marquage, sortie.
    pub(super) fn end_pic(&mut self) {
        if !self.on {
            return;
        }
        self.on = false;
        self.conceal();
        self.deblock();
        self.pad();
        let h = std::mem::take(&mut self.first);
        let mut mmco5 = false;
        if h.ref_idc != 0 {
            if h.idr {
                if h.long_ref {
                    (self.cur.lref, self.cur.long_idx, self.max_long) = (true, 0, 0);
                } else {
                    self.cur.sref = true;
                }
            } else {
                if h.adaptive {
                    mmco5 = self.mmco(&h);
                } else {
                    self.slide(h.frame_num);
                }
                if !self.cur.lref {
                    self.cur.sref = true;
                }
            }
            self.prev_ref_fn = if mmco5 { 0 } else { h.frame_num };
        }
        if mmco5 {
            // L'image se comporte ensuite comme une IDR : ce qui précède sort d'abord.
            self.bump(true);
            (self.cur.poc, self.cur.frame_num) = (0, 0);
            (self.prev_poc_msb, self.prev_poc_lsb, self.prev_mmco5, self.prev_fn) = (0, 0, true, 0);
        }
        self.cur.wait = true;
        self.cur.busy = false;
        self.pics[self.ci] = std::mem::take(&mut self.cur);
        self.pictures += 1;
        self.bump(false);
    }

    /// Opérations de gestion de mémoire (8.2.5.4) ; vrai si l'opération 5 a tout effacé.
    fn mmco(&mut self, h: &Hdr) -> bool {
        let mut five = false;
        let pics = &mut self.pics;
        for &[op, a, b] in &h.mmco {
            let num = h.frame_num - (a as i32 + 1);
            match op {
                1 => {
                    if let Some(p) = pics.iter_mut().find(|p| p.sref && p.fnw == num) {
                        p.sref = false;
                    }
                }
                2 => {
                    if let Some(p) = pics.iter_mut().find(|p| p.lref && p.long_idx == a as i32) {
                        p.lref = false;
                    }
                }
                3 => {
                    for p in pics.iter_mut().filter(|p| p.lref && p.long_idx == b as i32) {
                        p.lref = false;
                    }
                    if let Some(p) = pics.iter_mut().find(|p| p.sref && p.fnw == num) {
                        (p.sref, p.lref, p.long_idx) = (false, true, b as i32);
                    }
                }
                4 => {
                    self.max_long = a as i32 - 1;
                    for p in pics.iter_mut().filter(|p| p.lref && p.long_idx > a as i32 - 1) {
                        p.lref = false;
                    }
                }
                5 => {
                    for p in pics.iter_mut() {
                        (p.sref, p.lref) = (false, false);
                    }
                    self.max_long = -1;
                    five = true;
                }
                _ => {
                    for p in pics.iter_mut().filter(|p| p.lref && p.long_idx == a as i32) {
                        p.lref = false;
                    }
                    (self.cur.lref, self.cur.long_idx) = (true, a as i32);
                }
            }
        }
        // Garde-fou d'un flux abîmé : jamais plus de références que le tampon n'en tient.
        while pics.iter().filter(|p| p.sref || p.lref).count() >= self.a.num_ref.max(1) as usize + 16 {
            match pics.iter_mut().filter(|p| p.sref || p.lref).min_by_key(|p| p.uid) {
                Some(p) => (p.sref, p.lref) = (false, false),
                None => break,
            }
        }
        five
    }

    /// Sortie dans l'ordre du compteur : dès que plus d'images attendent que le flux n'en réordonne.
    fn bump(&mut self, all: bool) {
        loop {
            let n = self.pics.iter().filter(|p| p.wait).count();
            if n == 0 || (!all && n <= self.reorder) {
                break;
            }
            let i = (0..self.pics.len()).filter(|&i| self.pics[i].wait).min_by_key(|&i| self.pics[i].poc).unwrap();
            (self.pics[i].wait, self.pics[i].busy) = (false, true);
            self.out.push_back(i);
        }
    }

    /// Macroblocs jamais décodés (tranche perdue ou illisible) : copie de l'image précédente, sinon gris.
    fn conceal(&mut self) {
        if self.mbi.iter().all(|m| m.slice != u16::MAX) {
            return;
        }
        let prev = (0..self.pics.len()).filter(|&i| i != self.ci && !self.pics[i].y.is_empty()).max_by_key(|&i| self.pics[i].uid);
        let (ys, cs, w4) = (self.mbw * 16 + 2 * PAD, self.mbw * 8 + PAD, self.mbw * 4);
        if self.slices.is_empty() {
            self.slices.push(SlDeblock { idc: 1, ..Default::default() });
        }
        for mb in 0..self.mbw * self.mbh {
            if self.mbi[mb].slice != u16::MAX {
                continue;
            }
            let (x, y) = (mb % self.mbw, mb / self.mbw);
            for r in 0..16 {
                let o = (PAD + y * 16 + r) * ys + PAD + x * 16;
                match prev {
                    Some(p) => self.cur.y[o..o + 16].copy_from_slice(&self.pics[p].y[o..o + 16]),
                    None => self.cur.y[o..o + 16].fill(128),
                }
            }
            for r in 0..8 {
                let o = (PAD / 2 + y * 8 + r) * cs + PAD / 2 + x * 8;
                match prev {
                    Some(p) => {
                        self.cur.cb[o..o + 8].copy_from_slice(&self.pics[p].cb[o..o + 8]);
                        self.cur.cr[o..o + 8].copy_from_slice(&self.pics[p].cr[o..o + 8]);
                    }
                    None => {
                        self.cur.cb[o..o + 8].fill(128);
                        self.cur.cr[o..o + 8].fill(128);
                    }
                }
            }
            for r in 0..4 {
                let b = (y * 4 + r) * w4 + x * 4;
                for l in 0..2 {
                    self.cur.mv[l][b..b + 4].fill([0; 2]);
                    self.cur.refi[l][b..b + 4].fill(-1);
                    self.cur.refu[l][b..b + 4].fill(-1);
                }
                self.nnz[b..b + 4].fill(0);
            }
            self.mbi[mb] = MbI { ty: super::h264_mb::T_I16, slice: 0, ..Default::default() };
        }
    }

    /// Recopie les bords dans les marges des trois plans.
    fn pad(&mut self) {
        fn plane(d: &mut [u8], w: usize, h: usize, pad: usize) {
            let s = w + 2 * pad;
            for y in 0..h {
                let o = (pad + y) * s;
                let (a, b) = (d[o + pad], d[o + pad + w - 1]);
                d[o..o + pad].fill(a);
                d[o + pad + w..o + s].fill(b);
            }
            for y in 0..pad {
                d.copy_within(pad * s..(pad + 1) * s, y * s);
                d.copy_within((pad + h - 1) * s..(pad + h) * s, (pad + h + y) * s);
            }
        }
        let (w, h) = (self.mbw * 16, self.mbh * 16);
        plane(&mut self.cur.y, w, h, PAD);
        plane(&mut self.cur.cb, w / 2, h / 2, PAD / 2);
        plane(&mut self.cur.cr, w / 2, h / 2, PAD / 2);
    }

    /// Compte de macroblocs décodés dans l'image en cours (repère d'une nouvelle image).
    pub(super) fn mb_done(&mut self) {
        self.done += 1;
    }
}

/// Découpe un flux élémentaire en unités d'accès : chacune commence à un délimiteur (type 9) ou, sans
/// délimiteurs, à la première tranche qui suit une tranche d'adresse 0. Rend les positions de début.
pub fn access_units(es: &[u8]) -> Vec<usize> {
    let mut v = Vec::new();
    let mut i = 0;
    while i + 4 <= es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 {
            if es[i + 3] & 31 == 9 {
                v.push(if i > 0 && es[i - 1] == 0 { i - 1 } else { i });
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    v
}

/// Convertit une image en RVB 8 bits (BT.601, niveaux réduits), une valeur 0x00BBVVRR par pixel.
pub fn to_rgb(f: &Frame, out: &mut [u32], stride: usize) {
    for y in 0..f.h {
        let (yr, cb, cr) = (&f.y[y * f.ys..], &f.cb[y / 2 * f.cs..], &f.cr[y / 2 * f.cs..]);
        for (x, o) in out[y * stride..y * stride + f.w].iter_mut().enumerate() {
            let (l, u, v) = (298 * (yr[x] as i32 - 16) + 128, cb[x / 2] as i32 - 128, cr[x / 2] as i32 - 128);
            let (r, g, b) = ((l + 409 * v) >> 8, (l - 100 * u - 208 * v) >> 8, (l + 516 * u) >> 8);
            *o = r.clamp(0, 255) as u32 | (g.clamp(0, 255) as u32) << 8 | (b.clamp(0, 255) as u32) << 16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Banc d'essai sur un flux élémentaire du disque : H264_FILE=flux [H264_OUT=dossier H264_EVERY=n]
    /// cargo test --release h264_file -- --ignored --nocapture
    #[test]
    #[ignore]
    fn h264_file() {
        let Ok(path) = std::env::var("H264_FILE") else { return };
        let es = std::fs::read(path).unwrap();
        let out = std::env::var("H264_OUT").ok();
        let every: usize = std::env::var("H264_EVERY").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
        let mut at = access_units(&es);
        at.push(es.len());
        // H264_FUZZ=n : n passes sur le flux abîmé au hasard, pour débusquer les plantages.
        let rounds: u32 = std::env::var("H264_FUZZ").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..rounds {
            let mut d = Decoder::new();
            for w in at.windows(2) {
                let mut au = es[w[0]..w[1]].to_vec();
                if rnd() % 4 == 0 {
                    for _ in 0..1 + rnd() % 3 {
                        let i = rnd() as usize % au.len();
                        match rnd() % 3 {
                            0 => au[i] ^= 1 << (rnd() % 8),
                            1 => au[i] = rnd() as u8,
                            _ => au.truncate(i.max(6)),
                        }
                    }
                }
                d.decode(&au);
                while d.output().is_some() {}
            }
            println!("passe {round} : {} images, {} erreurs", d.pictures, d.errors);
        }
        let mut d = Decoder::new();
        let (mut n, mut sum) = (0usize, 0u64);
        let stats = std::env::var("H264_STATS").is_ok();
        let mut prev: Vec<u8> = Vec::new();
        let mut ms = 0.0;
        for w in at.windows(2) {
            let au = &es[w[0]..w[1]];
            let t = std::time::Instant::now();
            let e = d.errors;
            d.decode(au);
            ms += t.elapsed().as_secs_f64() * 1000.0;
            if d.errors != e {
                println!("erreur dans l'unité {} (octet {}, {} octets)", d.pictures, w[0], au.len());
            }
            while let Some(f) = d.output() {
                if stats {
                    // Écart moyen de luma avec l'image précédente : une dérive se verrait aux images IDR.
                    let y: Vec<u8> = (0..f.h).flat_map(|r| f.y[r * f.ys..r * f.ys + f.w].iter().copied()).collect();
                    let diff: u64 = if prev.len() == y.len() { y.iter().zip(&prev).map(|(a, b)| a.abs_diff(*b) as u64).sum() } else { 0 };
                    let idr = au.windows(4).any(|x| x[..3] == [0, 0, 1] && x[3] & 31 == 5);
                    println!("stat {n} {} {:.4} {}", idr as u8, diff as f64 / y.len() as f64, au.len());
                    prev = y;
                }
                let mut rgb = vec![0u32; f.w * f.h];
                to_rgb(&f, &mut rgb, f.w);
                sum = rgb.iter().fold(sum, |s, &p| s.wrapping_mul(31).wrapping_add(p as u64));
                if let (Some(o), true) = (&out, n % every == 0) {
                    let mut b = format!("P6 {} {} 255
", f.w, f.h).into_bytes();
                    b.extend(rgb.iter().flat_map(|p| [*p as u8, (*p >> 8) as u8, (*p >> 16) as u8]));
                    std::fs::write(format!("{o}/{n:05}.ppm"), b).unwrap();
                }
                n += 1;
            }
        }
        println!("{} unités, {n} images, {} erreurs, {:.3} ms par image, somme {sum:016x}", at.len() - 1, d.errors, ms / n.max(1) as f64);
    }
}
