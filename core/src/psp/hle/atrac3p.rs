//! Décodeur ATRAC3+ : banc de 16 bandes, transformée de 128 raies par bande, unités de quantification
//! codées par dictionnaires, contrôle du gain, sinusoïdes ajoutées, bruit de compensation, stéréo jointe.
//! Format d'après le décodeur de FFmpeg (libavcodec/atrac3plus.c, atrac3plusdsp.c, atrac3plusdec.c) ;
//! les tables constantes sont dans atrac3p_tab.rs.
use super::atrac::{gain_overlap, sign_extend, Bits, Dct4, Gain, Planes, Vlc};
use super::atrac3p_tab as tab;
use std::sync::OnceLock;

const SB: usize = 128;
const BANDS: usize = 16;
const FRAME: usize = SB * BANDS;
/// Niveau de compensation « absent ».
const POWER_OFF: u8 = 15;

type R<T = ()> = Result<T, ()>;

fn chk(ok: bool) -> R {
    if ok {
        Ok(())
    } else {
        Err(())
    }
}

struct Tabs {
    wl: Vec<Vlc>,
    ct: Vec<Vlc>,
    sf: Vec<Vlc>,
    /// 112 dictionnaires de raies ; certains en reprennent un autre.
    spec: Vec<Vlc>,
    gain: Vec<Vlc>,
    tone: Vec<Vlc>,
    /// Facteurs d'échelle 2^((i - 16 + 0,5018) / 3) et pas de quantification par longueur de mot.
    sf_tab: [f32; 64],
    mant: [f32; 8],
    sine: [f32; 2048],
    hann: [f32; 256],
    /// Amplitudes des sinusoïdes : 2^((i - 3) / 4).
    amp: [f32; 64],
    /// Fenêtres en sinus de 256 et 128 points (première moitié).
    win128: [f32; 128],
    win64: [f32; 64],
    dct: Dct4,
    dct16: Dct4,
    /// Filtre prototype du banc de synthèse : deux moitiés de 12 × 16 coefficients.
    pqf1: [[f32; 16]; 12],
    pqf2: [[f32; 16]; 12],
}

/// Suite de dictionnaires : `cbs` donne par dictionnaire le nombre de codes de chaque longueur (1 à 12),
/// `syms` les symboles à la suite. Premier nombre négatif : reprise du dictionnaire de ce rang.
fn books(cbs: &[i16], syms: &[u8]) -> (Vec<Vlc>, usize) {
    let mut out: Vec<Vlc> = Vec::new();
    let mut at = 0;
    for c in cbs.chunks(12) {
        if c[0] < 0 {
            let v = out[-c[0] as usize].clone();
            out.push(v);
            continue;
        }
        let counts: Vec<u8> = c.iter().map(|x| *x as u8).collect();
        let v = Vlc::new(&counts, &syms[at..]);
        at += v.len();
        out.push(v);
    }
    (out, at)
}

fn wide(a: &[u8]) -> Vec<i16> {
    a.iter().map(|x| *x as i16).collect()
}

fn tabs() -> &'static Tabs {
    static T: OnceLock<Tabs> = OnceLock::new();
    T.get_or_init(|| {
        // Longueurs de mot et tables de codes : symboles entrelacés dans une même liste.
        let (mut wl, mut ct, mut at) = (Vec::new(), Vec::new(), 0);
        for i in 0..4 {
            for (cbs, dst) in [(&tab::WL_CBS, &mut wl), (&tab::CT_CBS, &mut ct)] {
                let v = Vlc::new(&cbs[i * 12..i * 12 + 12], &tab::WL_CT_XLATS[at..]);
                at += v.len();
                dst.push(v);
            }
        }
        let pi = std::f64::consts::PI;
        let quant = [1.0, 2.0, 3.0, 5.0, 7.0, 15.0, 31.0];
        let mut pqf1 = [[0f32; 16]; 12];
        let mut pqf2 = [[0f32; 16]; 12];
        for t in 0..12 {
            for i in 0..16 {
                pqf1[t][i] = tab::IPQF_COEFFS[t * 16 + i];
                // Seconde moitié : la première retournée, signe changé sur 8 coefficients.
                pqf2[t][i] = tab::IPQF_COEFFS[(11 - t) * 16 + 15 - i] * if i < 8 { -1.0 } else { 1.0 };
            }
        }
        Tabs {
            wl,
            ct,
            sf: books(&wide(&tab::SF_CBS), &tab::SF_XLATS).0,
            spec: books(&tab::SPECTRA_CBS, &tab::SPECTRA_XLATS).0,
            gain: books(&wide(&tab::GAIN_CBS), &tab::GAIN_XLATS).0,
            tone: books(&wide(&tab::TONE_CBS), &tab::TONE_XLATS).0,
            sf_tab: std::array::from_fn(|i| 2f64.powf((i as f64 - 16.0 + 0.501783948) / 3.0) as f32),
            mant: std::array::from_fn(|i| if i == 0 { 0.0 } else { (10f64.powf(0.05) / (quant[i - 1] + 0.5)) as f32 }),
            sine: std::array::from_fn(|i| (2.0 * pi * i as f64 / 2048.0).sin() as f32),
            hann: std::array::from_fn(|i| ((1.0 - (2.0 * pi * i as f64 / 256.0).cos()) * 0.5) as f32),
            amp: std::array::from_fn(|i| 2f64.powf((i as f64 - 3.0) / 4.0) as f32),
            win128: std::array::from_fn(|i| ((i as f64 + 0.5) * pi / 256.0).sin() as f32),
            win64: std::array::from_fn(|i| ((i as f64 + 0.5) * pi / 128.0).sin() as f32),
            dct: Dct4::new(128),
            dct16: Dct4::new(16),
            pqf1,
            pqf2,
        }
    })
}

/// Enveloppe d'un groupe de sinusoïdes, en pas de 4 échantillons.
#[derive(Clone, Copy, Default)]
struct Env {
    has_start: bool,
    has_stop: bool,
    start: i32,
    stop: i32,
}
/// Groupe de sinusoïdes d'une bande : enveloppe reçue, enveloppe reconstituée, nombre et rang de la première.
#[derive(Clone, Copy, Default)]
struct Waves {
    pend: Env,
    curr: Env,
    n: usize,
    first: usize,
}
#[derive(Clone, Copy, Default)]
struct Wave {
    freq: i32,
    amp_sf: i32,
    amp_idx: i32,
    phase: i32,
}
#[derive(Clone)]
struct Synth {
    present: bool,
    /// Vrai : amplitude donnée par le seul facteur d'échelle.
    amp_mode: bool,
    bands: usize,
    sharing: [bool; BANDS],
    master: [bool; BANDS],
    invert: [bool; BANDS],
    count: usize,
    waves: [Wave; 48],
}
impl Synth {
    fn new() -> Synth {
        Synth { present: false, amp_mode: false, bands: 0, sharing: [false; BANDS], master: [false; BANDS], invert: [false; BANDS], count: 0, waves: [Wave::default(); 48] }
    }
}

#[derive(Clone)]
struct Chan {
    wl: [i32; 32],
    sf: [i32; 32],
    ct: [i32; 32],
    table_type: usize,
    fill: u32,
    coded: usize,
    split: usize,
    spec: [i16; FRAME],
    power: [u8; 5],
    /// Historiques sur deux trames, rang `cur` = trame courante.
    wnd: [[bool; BANDS]; 2],
    gain: [[Gain; BANDS]; 2],
    tones: [[Waves; BANDS]; 2],
}
impl Chan {
    fn new() -> Chan {
        Chan {
            wl: [0; 32],
            sf: [0; 32],
            ct: [0; 32],
            table_type: 0,
            fill: 0,
            coded: 0,
            split: 0,
            spec: [0; FRAME],
            power: [POWER_OFF; 5],
            wnd: [[false; BANDS]; 2],
            gain: [[Gain::default(); BANDS]; 2],
            tones: [[Waves::default(); BANDS]; 2],
        }
    }
}

/// Mémoire du banc de synthèse d'un canal : 24 dernières transformées, en deux moitiés.
#[derive(Clone)]
struct Pqf {
    a: [[f32; 8]; 24],
    b: [[f32; 8]; 24],
    pos: usize,
}

/// Points de gain en cours de lecture (valeurs non encore validées).
#[derive(Clone, Copy)]
struct RawGain {
    n: [usize; BANDS],
    lev: [[i32; 7]; BANDS],
    loc: [[i32; 7]; BANDS],
}

#[derive(Clone)]
struct Unit {
    stereo: bool,
    quant_units: usize,
    subbands: usize,
    used_units: usize,
    coded_subbands: usize,
    mute: bool,
    full_table: bool,
    swap: [bool; BANDS],
    negate: [bool; BANDS],
    ch: [Chan; 2],
    synth: [Synth; 2],
    cur: usize,
    pqf: [Pqf; 2],
    prev: [[f32; FRAME]; 2],
}

fn flags(b: &mut Bits, out: &mut [bool; BANDS], n: usize) {
    out.fill(false);
    if b.bit() {
        if b.bit() {
            for o in &mut out[..n] {
                *o = b.bit();
            }
        } else {
            out[..n].fill(true);
        }
    }
}

/// Forme vectorielle : valeur de départ moins un profil par segment d'unités.
fn shape(start: i32, vec: &[i8], dst: &mut [i32; 32], n: usize) {
    if n == 0 {
        return;
    }
    dst[..3].fill(start);
    for i in 3..n {
        dst[i] = start - vec[tab::QU_NUM_TO_SEG[i] as usize - 1] as i32;
    }
}

fn log2(v: i32) -> u32 {
    31 - (v.max(1) as u32).leading_zeros()
}

impl Unit {
    fn new() -> Unit {
        let p = Pqf { a: [[0.0; 8]; 24], b: [[0.0; 8]; 24], pos: 0 };
        Unit {
            stereo: false,
            quant_units: 0,
            subbands: 0,
            used_units: 0,
            coded_subbands: 0,
            mute: false,
            full_table: false,
            swap: [false; BANDS],
            negate: [false; BANDS],
            ch: [Chan::new(), Chan::new()],
            synth: [Synth::new(), Synth::new()],
            cur: 0,
            pqf: [p.clone(), p],
            prev: [[0.0; FRAME]; 2],
        }
    }

    // --- Lecture du train de bits ---

    fn coded_units(&mut self, b: &mut Bits, ch: usize) -> R {
        let nq = self.quant_units;
        let c = &mut self.ch[ch];
        c.fill = b.get(2);
        if c.fill == 0 {
            c.coded = nq;
        } else {
            c.coded = b.get(5) as usize;
            chk(c.coded <= nq)?;
            if c.fill == 3 {
                c.split = b.get(2) as usize + (ch << 1) + 1;
            }
        }
        Ok(())
    }

    /// Longueurs de mot des unités d'un canal.
    fn wordlen(&mut self, b: &mut Bits, t: &Tabs, ch: usize) -> R {
        let nq = self.quant_units;
        let rf = self.ch[0].wl;
        self.ch[ch].fill = 0;
        let mut weight = 0;
        match b.get(2) {
            0 => {
                for w in &mut self.ch[ch].wl[..nq] {
                    *w = b.get(3) as i32;
                }
            }
            1 if ch > 0 => {
                self.coded_units(b, ch)?;
                let c = &mut self.ch[ch];
                if c.coded > 0 {
                    let v = &t.wl[b.get(2) as usize];
                    for i in 0..c.coded {
                        c.wl[i] = (rf[i] + v.read(b) as i32) & 7;
                    }
                }
            }
            1 => {
                weight = b.get(2) as usize;
                self.coded_units(b, ch)?;
                let c = &mut self.ch[ch];
                if c.coded > 0 {
                    let pos = b.get(5) as usize;
                    chk(pos <= c.coded)?;
                    let bits = b.get(2);
                    let min = b.get(3) as i32;
                    for w in &mut c.wl[..pos] {
                        *w = b.get(3) as i32;
                    }
                    for w in &mut c.wl[pos..c.coded] {
                        *w = (min + b.get(bits) as i32) & 7;
                    }
                }
            }
            2 => {
                self.coded_units(b, ch)?;
                let c = &mut self.ch[ch];
                if ch > 0 && c.coded > 0 {
                    let v = &t.wl[b.get(2) as usize];
                    c.wl[0] = (rf[0] + v.read(b) as i32) & 7;
                    for i in 1..c.coded {
                        c.wl[i] = (c.wl[i - 1] + rf[i] - rf[i - 1] + v.read(b) as i32) & 7;
                    }
                } else if c.coded > 0 {
                    let pairs = b.bit();
                    let v = &t.wl[b.get(1) as usize];
                    let start = b.get(3) as usize;
                    let s = (start * 16 + b.get(4) as usize) * 9;
                    shape(start as i32, &tab::WL_SHAPES[s..s + 9], &mut c.wl, c.coded);
                    if !pairs {
                        for i in 0..c.coded {
                            c.wl[i] = (c.wl[i] + v.read(b) as i32) & 7;
                        }
                    } else {
                        let even = c.coded & !1;
                        for i in (0..even).step_by(2) {
                            if !b.bit() {
                                c.wl[i] = (c.wl[i] + v.read(b) as i32) & 7;
                                c.wl[i + 1] = (c.wl[i + 1] + v.read(b) as i32) & 7;
                            }
                        }
                        if c.coded & 1 != 0 {
                            c.wl[even] = (c.wl[even] + v.read(b) as i32) & 7;
                        }
                    }
                }
            }
            _ => {
                weight = b.get(2) as usize;
                self.coded_units(b, ch)?;
                let c = &mut self.ch[ch];
                if c.coded > 0 {
                    let v = &t.wl[b.get(2) as usize];
                    c.wl[0] = b.get(3) as i32;
                    for i in 1..c.coded {
                        c.wl[i] = (c.wl[i - 1] + v.read(b) as i32) & 7;
                    }
                }
            }
        }
        let c = &mut self.ch[ch];
        if c.fill == 2 {
            for i in c.coded..nq {
                c.wl[i] = if ch > 0 { b.get(1) as i32 } else { 1 };
            }
        } else if c.fill == 3 {
            let pos = if ch > 0 { c.coded + c.split } else { nq.saturating_sub(c.split) };
            for i in c.coded..pos.min(32) {
                c.wl[i] = 1;
            }
        }
        if weight != 0 {
            let w = &tab::WL_WEIGHTS[(ch * 3 + weight - 1) * 32..];
            for i in 0..nq {
                c.wl[i] += w[i] as i32;
                chk((0..=7).contains(&c.wl[i]))?;
            }
        }
        Ok(())
    }

    /// Indices de facteur d'échelle des unités d'un canal.
    fn scale_factors(&mut self, b: &mut Bits, t: &Tabs, ch: usize) -> R {
        let n = self.used_units;
        let rf = self.ch[0].sf;
        let c = &mut self.ch[ch];
        let mut weight = 0;
        let vq = |b: &mut Bits, dst: &mut [i32; 32]| {
            let start = b.get(6) as i32;
            let s = b.get(6) as usize * 9;
            shape(start, &tab::SF_SHAPES[s..s + 9], dst, n);
        };
        match (b.get(2), ch > 0) {
            (0, _) => {
                for s in &mut c.sf[..n] {
                    *s = b.get(6) as i32;
                }
            }
            (1, true) => {
                let v = &t.sf[b.get(2) as usize];
                for i in 0..n {
                    c.sf[i] = (rf[i] + v.read(b) as i32) & 0x3F;
                }
            }
            (1, false) => {
                weight = b.get(2) as usize;
                if weight == 3 {
                    vq(b, &mut c.sf);
                    let long = b.get(5) as usize;
                    let bits = b.get(2);
                    let min = b.get(4) as i32 - 7;
                    for s in &mut c.sf[..long] {
                        *s = (*s + b.get(4) as i32 - 7) & 0x3F;
                    }
                    for i in long..n {
                        c.sf[i] = (c.sf[i] + min + b.get(bits) as i32) & 0x3F;
                    }
                } else {
                    let long = b.get(5) as usize;
                    let bits = b.get(3);
                    let min = b.get(6) as i32;
                    chk(long <= n && bits != 7)?;
                    for s in &mut c.sf[..long] {
                        *s = b.get(6) as i32;
                    }
                    for s in &mut c.sf[long..n] {
                        *s = (min + b.get(bits) as i32) & 0x3F;
                    }
                }
            }
            (2, true) => {
                let v = &t.sf[b.get(2) as usize];
                c.sf[0] = (rf[0] + v.read(b) as i32) & 0x3F;
                for i in 1..n {
                    c.sf[i] = (c.sf[i - 1] + rf[i] - rf[i - 1] + v.read(b) as i32) & 0x3F;
                }
            }
            (2, false) => {
                let v = &t.sf[b.get(2) as usize + 4];
                vq(b, &mut c.sf);
                for i in 0..n {
                    c.sf[i] = (c.sf[i] + sign_extend(v.read(b), 4)) & 0x3F;
                }
            }
            (_, true) => c.sf[..n].copy_from_slice(&rf[..n]),
            (_, false) => {
                weight = b.get(2) as usize;
                let sel = b.get(2) as usize;
                if weight == 3 {
                    let v = &t.sf[sel + 4];
                    vq(b, &mut c.sf);
                    let mut diff = (b.get(4) as i32 + 56) & 0x3F;
                    c.sf[0] = (c.sf[0] + diff) & 0x3F;
                    for i in 1..n {
                        diff = (diff + sign_extend(v.read(b), 4)) & 0x3F;
                        c.sf[i] = (diff + c.sf[i]) & 0x3F;
                    }
                } else {
                    let v = &t.sf[sel];
                    c.sf[0] = b.get(6) as i32;
                    for i in 1..n {
                        c.sf[i] = (c.sf[i - 1] + v.read(b) as i32) & 0x3F;
                    }
                }
            }
        }
        if weight == 1 || weight == 2 {
            let w = &tab::SF_WEIGHTS[(weight - 1) * 32..];
            for i in 0..n {
                c.sf[i] -= w[i] as i32;
                chk((0..=63).contains(&c.sf[i]))?;
            }
        }
        Ok(())
    }

    /// Choix du dictionnaire de raies de chaque unité d'un canal.
    fn code_tables(&mut self, b: &mut Bits, t: &Tabs, ch: usize) -> R {
        let (full, used) = (self.full_table, self.used_units);
        let (rwl, rct) = (self.ch[0].wl, self.ch[0].ct);
        let c = &mut self.ch[ch];
        let mask = if full { 7 } else { 3 };
        c.table_type = b.get(1) as usize;
        let mode = b.get(2);
        if mode == 3 && ch == 0 {
            return Ok(());
        }
        let n = if b.bit() { b.get(5) as usize } else { used };
        chk(n <= used)?;
        let (first, delta) = if full { (&t.ct[1], &t.ct[2]) } else { (&t.ct[0], &t.ct[0]) };
        let mut pred = 0;
        for i in 0..n {
            if c.wl[i] != 0 {
                c.ct[i] = match mode {
                    0 => b.get(full as u32 + 2) as i32,
                    1 => first.read(b) as i32,
                    2 => {
                        let v = if i == 0 { first.read(b) as i32 } else { (pred + delta.read(b) as i32) & mask };
                        pred = v;
                        v
                    }
                    _ => (rct[i] + if full { &t.ct[3] } else { &t.ct[0] }.read(b) as i32) & mask,
                };
            } else if ch > 0 && rwl[i] != 0 {
                c.ct[i] = b.get(1) as i32;
            }
        }
        Ok(())
    }

    /// Raies quantifiées de tous les canaux, puis niveaux de compensation.
    fn spectrum(&mut self, b: &mut Bits, t: &Tabs, nch: usize) {
        for ch in 0..nch {
            let (a, c) = self.ch.split_at_mut(ch.max(1));
            let (master, c) = if ch == 0 { (None, &mut a[0]) } else { (Some(&a[0]), &mut c[0]) };
            c.spec.fill(0);
            c.power = [POWER_OFF; 5];
            for qu in 0..self.used_units {
                let (lo, hi) = (tab::QU_TO_SPEC_POS[qu] as usize, tab::QU_TO_SPEC_POS[qu + 1] as usize);
                let wl = c.wl[qu] as usize;
                let mut ct = c.ct[qu] as usize;
                if wl != 0 {
                    if !self.full_table {
                        ct = tab::CT_RESTRICTED_TO_FULL[(c.table_type * 7 + wl - 1) * 4 + (ct & 3)] as usize;
                    }
                    let ti = (c.table_type * 8 + (ct & 7)) * 7 + wl - 1;
                    let d = &tab::SPECTRA_TABS[ti * 4..ti * 4 + 4];
                    let (group, coefs, bits, signed) = (d[0] as usize, d[1] as usize, d[2] as u32, d[3] != 0);
                    let v = &t.spec[ti];
                    let mut pos = lo;
                    while pos < hi {
                        if group != 1 && !b.bit() {
                            pos += group * coefs;
                            continue;
                        }
                        for _ in 0..group {
                            let mut val = v.read(b);
                            for _ in 0..coefs {
                                let m = val & ((1 << bits) - 1);
                                let mut cf = m as i32;
                                if signed {
                                    cf = sign_extend(m, bits);
                                } else if m != 0 && b.bit() {
                                    cf = -cf;
                                }
                                if pos < hi {
                                    c.spec[pos] = cf as i16;
                                }
                                pos += 1;
                                val >>= bits;
                            }
                        }
                    }
                } else if let Some(m) = master {
                    // Unité non codée du second canal : copie du premier si demandé.
                    if m.wl[qu] != 0 && ct == 0 {
                        c.spec[lo..hi].copy_from_slice(&m.spec[lo..hi]);
                        c.wl[qu] = m.wl[qu];
                    }
                }
            }
            if self.used_units > 2 {
                let n = tab::SUBBAND_TO_NUM_POWGRPS[self.coded_subbands - 1] as usize;
                for p in &mut c.power[..n] {
                    *p = b.get(4) as u8;
                }
            }
        }
    }

    fn gain_points(&mut self, b: &mut Bits, t: &Tabs, ch: usize, coded: usize, g: &mut RawGain, rf: &RawGain) -> R {
        // Nombre de points par bande.
        match (b.get(2), ch > 0) {
            (0, _) => {
                for n in &mut g.n[..coded] {
                    *n = b.get(3) as usize;
                }
            }
            (1, _) => {
                for n in &mut g.n[..coded] {
                    *n = t.gain[0].read(b) as usize;
                }
            }
            (2, true) => {
                for i in 0..coded {
                    g.n[i] = (rf.n[i] + t.gain[1].read(b) as usize) & 7;
                }
            }
            (2, false) => {
                g.n[0] = t.gain[0].read(b) as usize;
                for i in 1..coded {
                    g.n[i] = (g.n[i - 1] + t.gain[1].read(b) as usize) & 7;
                }
            }
            (_, true) => g.n[..coded].copy_from_slice(&rf.n[..coded]),
            (_, false) => {
                let bits = b.get(2);
                let min = b.get(3) as usize;
                for n in &mut g.n[..coded] {
                    *n = min + b.get(bits) as usize;
                    chk(*n <= 7)?;
                }
            }
        }
        chk(g.n[..coded].iter().all(|n| *n <= 7))?;
        // Niveaux.
        let chain = |b: &mut Bits, lev: &mut [i32; 7], n: usize| {
            if n > 0 {
                lev[0] = t.gain[2].read(b) as i32;
            }
            for i in 1..n {
                lev[i] = (lev[i - 1] + t.gain[3].read(b) as i32) & 0xF;
            }
        };
        let clone = |lev: &mut [i32; 7], n: usize, r: &[i32; 7], rn: usize| {
            for i in 0..n {
                lev[i] = if i >= rn { 7 } else { r[i] };
            }
        };
        match (b.get(2), ch > 0) {
            (0, _) => {
                for sb in 0..coded {
                    for l in &mut g.lev[sb][..g.n[sb]] {
                        *l = b.get(4) as i32;
                    }
                }
            }
            (1, true) => {
                for sb in 0..coded {
                    for i in 0..g.n[sb] {
                        let d = t.gain[5].read(b) as i32;
                        let pred = if i >= rf.n[sb] { 7 } else { rf.lev[sb][i] };
                        g.lev[sb][i] = (pred + d) & 0xF;
                    }
                }
            }
            (1, false) => {
                for sb in 0..coded {
                    chain(b, &mut g.lev[sb], g.n[sb]);
                }
            }
            (2, true) => {
                for sb in 0..coded {
                    if g.n[sb] > 0 {
                        if b.bit() {
                            chain(b, &mut g.lev[sb], g.n[sb]);
                        } else {
                            clone(&mut g.lev[sb], g.n[sb], &rf.lev[sb], rf.n[sb]);
                        }
                    }
                }
            }
            (2, false) => {
                chain(b, &mut g.lev[0], g.n[0]);
                for sb in 1..coded {
                    for i in 0..g.n[sb] {
                        let d = t.gain[4].read(b) as i32;
                        let pred = if i >= g.n[sb - 1] { 7 } else { g.lev[sb - 1][i] };
                        g.lev[sb][i] = (pred + d) & 0xF;
                    }
                }
            }
            (_, true) => {
                for sb in 0..coded {
                    clone(&mut g.lev[sb], g.n[sb], &rf.lev[sb], rf.n[sb]);
                }
            }
            (_, false) => {
                let bits = b.get(2);
                let min = b.get(4) as i32;
                for sb in 0..coded {
                    for l in &mut g.lev[sb][..g.n[sb]] {
                        *l = min + b.get(bits) as i32;
                        chk(*l <= 15)?;
                    }
                }
            }
        }
        // Positions.
        let direct = |b: &mut Bits, loc: &mut [i32; 7], i: usize| {
            loc[i] = if i == 0 || loc[i - 1] < 15 {
                b.get(5) as i32
            } else if loc[i - 1] >= 30 {
                31
            } else {
                loc[i - 1] + b.get(log2(30 - loc[i - 1]) + 1) as i32 + 1
            };
        };
        let steps = |b: &mut Bits, loc: &mut [i32; 7], lev: &[i32; 7], n: usize| {
            if n > 0 {
                loc[0] = b.get(5) as i32;
            }
            for i in 1..n {
                let v = if lev[i] <= lev[i - 1] { &t.gain[7] } else { &t.gain[9] };
                loc[i] = loc[i - 1] + v.read(b) as i32;
            }
        };
        match (b.get(2), ch > 0) {
            (0, _) => {
                for sb in 0..coded {
                    for i in 0..g.n[sb] {
                        direct(b, &mut g.loc[sb], i);
                    }
                }
            }
            (1, true) => {
                for sb in 0..coded {
                    let n = g.n[sb];
                    if n == 0 {
                        continue;
                    }
                    let (lev, loc, r, rn) = (g.lev[sb], &mut g.loc[sb], &rf.loc[sb], rf.n[sb]);
                    let d = t.gain[10].read(b) as i32;
                    loc[0] = (if rn > 0 { r[0] } else { 0 } + d) & 0x1F;
                    for i in 1..n {
                        let more = i >= rn;
                        if lev[i] > lev[i - 1] {
                            // Courbe montante.
                            if more {
                                loc[i] = loc[i - 1] + t.gain[9].read(b) as i32;
                            } else if b.bit() {
                                direct(b, loc, i);
                            } else {
                                loc[i] = r[i];
                            }
                        } else if more {
                            loc[i] = loc[i - 1] + t.gain[7].read(b) as i32;
                        } else {
                            loc[i] = (r[i] + t.gain[10].read(b) as i32) & 0x1F;
                        }
                    }
                }
            }
            (1, false) => {
                for sb in 0..coded {
                    let lev = g.lev[sb];
                    steps(b, &mut g.loc[sb], &lev, g.n[sb]);
                }
            }
            (2, true) => {
                for sb in 0..coded {
                    let n = g.n[sb];
                    if n == 0 {
                        continue;
                    }
                    if n > rf.n[sb] || b.bit() {
                        let lev = g.lev[sb];
                        steps(b, &mut g.loc[sb], &lev, n);
                    } else {
                        g.loc[sb][..n].copy_from_slice(&rf.loc[sb][..n]);
                    }
                }
            }
            (2, false) => {
                for i in 0..g.n[0] {
                    direct(b, &mut g.loc[0], i);
                }
                for sb in 1..coded {
                    let n = g.n[sb];
                    if n == 0 {
                        continue;
                    }
                    let (pl, pn, lev) = (g.loc[sb - 1], g.n[sb - 1], g.lev[sb]);
                    let loc = &mut g.loc[sb];
                    let d = t.gain[6].read(b) as i32;
                    loc[0] = (if pn > 0 { pl[0] } else { 0 } + d) & 0x1F;
                    for i in 1..n {
                        let more = i >= pn;
                        let v = &t.gain[(lev[i] > lev[i - 1]) as usize * 2 + more as usize + 6];
                        let d = v.read(b) as i32;
                        loc[i] = if more { loc[i - 1] + d } else { (pl[i] + d) & 0x1F };
                    }
                }
            }
            (_, true) => {
                for sb in 0..coded {
                    for i in 0..g.n[sb] {
                        if i >= rf.n[sb] {
                            direct(b, &mut g.loc[sb], i);
                        } else {
                            g.loc[sb][i] = rf.loc[sb][i];
                        }
                    }
                }
            }
            (_, false) => {
                let bits = b.get(2) + 1;
                let min = b.get(5) as i32;
                for sb in 0..coded {
                    for i in 0..g.n[sb] {
                        g.loc[sb][i] = min + i as i32 + b.get(bits) as i32;
                    }
                }
            }
        }
        for sb in 0..coded {
            for i in 0..g.n[sb] {
                let l = g.loc[sb][i];
                chk((0..=31).contains(&l) && (i == 0 || l > g.loc[sb][i - 1]))?;
            }
        }
        Ok(())
    }

    /// Contrôle du gain de tous les canaux.
    fn gains(&mut self, b: &mut Bits, t: &Tabs, nch: usize) -> R {
        let zero = RawGain { n: [0; BANDS], lev: [[0; 7]; BANDS], loc: [[0; 7]; BANDS] };
        let mut raw = [zero; 2];
        for ch in 0..nch {
            if b.bit() {
                let coded = b.get(4) as usize + 1;
                let total = if b.bit() { b.get(4) as usize + 1 } else { coded };
                let rf = raw[0];
                self.gain_points(b, t, ch, coded, &mut raw[ch], &rf)?;
                // Bandes hautes : recopie de la dernière bande codée.
                let g = &mut raw[ch];
                for sb in coded..total {
                    g.n[sb] = g.n[sb - 1];
                    g.lev[sb] = g.lev[sb - 1];
                    g.loc[sb] = g.loc[sb - 1];
                }
            }
            let dst = &mut self.ch[ch].gain[self.cur];
            for sb in 0..BANDS {
                let g = &raw[ch];
                let mut o = Gain { n: g.n[sb], ..Default::default() };
                for i in 0..o.n {
                    o.lev[i] = g.lev[sb][i] as u8;
                    o.loc[i] = g.loc[sb][i] as u8;
                }
                dst[sb] = o;
            }
        }
        Ok(())
    }

    /// Sinusoïdes : enveloppes, nombre, fréquences, amplitudes et phases par bande et par canal.
    fn tones(&mut self, b: &mut Bits, t: &Tabs, nch: usize) -> R {
        let cur = self.cur;
        for c in &mut self.ch {
            c.tones[cur] = [Waves::default(); BANDS];
        }
        let s = &mut self.synth[cur];
        s.present = b.bit();
        if !s.present {
            return Ok(());
        }
        s.waves = [Wave::default(); 48];
        s.amp_mode = b.bit();
        // Amplitudes sur deux champs : codage non documenté, trame refusée.
        chk(s.amp_mode)?;
        s.bands = t.tone[0].read(b) as usize + 1;
        chk(s.bands <= BANDS)?;
        if nch == 2 {
            flags(b, &mut s.sharing, s.bands);
            flags(b, &mut s.master, s.bands);
            flags(b, &mut s.invert, s.bands);
        }
        s.count = 0;
        let nb = s.bands;
        for ch in 0..nch {
            let has: [bool; BANDS] = std::array::from_fn(|i| ch == 0 || !s.sharing[i]);
            let rf = self.ch[0].tones[cur];
            let dst = &mut self.ch[ch].tones[cur];
            // Enveloppes.
            if ch == 0 || !b.bit() {
                for sb in (0..nb).filter(|i| has[*i]) {
                    let e = &mut dst[sb].pend;
                    e.has_start = b.bit();
                    e.start = if e.has_start { b.get(5) as i32 } else { -1 };
                    e.has_stop = b.bit();
                    e.stop = if e.has_stop { b.get(5) as i32 } else { 32 };
                }
            } else {
                for sb in (0..nb).filter(|i| has[*i]) {
                    dst[sb].pend = rf[sb].pend;
                }
            }
            // Nombre de sinusoïdes par bande.
            let mode = b.get(ch as u32 + 1);
            for sb in (0..nb).filter(|i| has[*i]) {
                dst[sb].n = match mode {
                    0 => b.get(4) as usize,
                    1 => t.tone[1].read(b) as usize,
                    2 => ((rf[sb].n as i32 + sign_extend(t.tone[2].read(b), 3)) & 0xF) as usize,
                    _ => rf[sb].n,
                };
            }
            for sb in (0..nb).filter(|i| has[*i]) {
                chk(s.count + dst[sb].n <= 48)?;
                dst[sb].first = s.count;
                s.count += dst[sb].n;
            }
            // Fréquences.
            if ch == 0 || !b.bit() {
                for sb in (0..nb).filter(|i| has[*i] && dst[*i].n > 0) {
                    let (n, w) = (dst[sb].n, &mut s.waves[dst[sb].first..]);
                    if n > 1 && b.bit() {
                        // Ordre décroissant : chaque valeur sur les bits utiles de la suivante.
                        w[n - 1].freq = b.get(10) as i32;
                        for i in (0..n - 1).rev() {
                            w[i].freq = b.get(log2(w[i + 1].freq) + 1) as i32;
                        }
                    } else {
                        for i in 0..n {
                            if i == 0 || w[i - 1].freq < 512 {
                                w[i].freq = b.get(10) as i32;
                            } else {
                                let bits = log2(1023 - w[i - 1].freq) + 1;
                                w[i].freq = b.get(bits) as i32 + 1024 - (1 << bits);
                            }
                        }
                    }
                }
            } else {
                for sb in (0..nb).filter(|i| has[*i] && dst[*i].n > 0) {
                    let (rn, rs) = (rf[sb].n, rf[sb].first);
                    for i in 0..dst[sb].n {
                        let d = sign_extend(t.tone[6].read(b), 8);
                        let pred = if i < rn {
                            s.waves[rs + i].freq
                        } else if rn > 0 {
                            s.waves[rs + rn - 1].freq
                        } else {
                            0
                        };
                        s.waves[dst[sb].first + i].freq = (pred + d) & 0x3FF;
                    }
                }
            }
            // Amplitudes : second canal prédit par la sinusoïde la plus proche du premier.
            let mut near = [None::<usize>; 48];
            if ch > 0 {
                for sb in (0..nb).filter(|i| has[*i] && dst[*i].n > 0) {
                    let (rn, rs) = (rf[sb].n, rf[sb].first);
                    for j in 0..dst[sb].n {
                        let f = s.waves[dst[sb].first + j].freq;
                        let (mut best, mut at) = (1024, 0);
                        for i in 0..rn {
                            let d = (f - s.waves[rs + i].freq).abs();
                            if d < best {
                                best = d;
                                at = i;
                            }
                        }
                        near[dst[sb].first + j] = if best < 8 {
                            Some(rs + at)
                        } else if j < rn {
                            Some(rs + j)
                        } else {
                            None
                        };
                    }
                }
            }
            let mode = b.get(ch as u32 + 1);
            for sb in (0..nb).filter(|i| has[*i]) {
                let (n, first) = (dst[sb].n, dst[sb].first);
                // Mode 3 : copie même sans condition sur le nombre.
                for i in 0..n {
                    let w = first + i;
                    s.waves[w].amp_sf = match mode {
                        0 => b.get(6) as i32,
                        1 => t.tone[3].read(b) as i32 + 20,
                        2 => {
                            let d = sign_extend(t.tone[5].read(b), 5);
                            (near[w].map_or(34, |r| s.waves[r].amp_sf) + d) & 0x3F
                        }
                        _ => near[w].map_or(32, |r| s.waves[r].amp_sf),
                    };
                }
            }
            // Phases.
            for sb in (0..nb).filter(|i| has[*i]) {
                for i in 0..dst[sb].n {
                    s.waves[dst[sb].first + i].phase = b.get(5) as i32;
                }
            }
        }
        if nch == 2 {
            let (a, c) = self.ch.split_at_mut(1);
            let (t0, t1) = (&mut a[0].tones[cur], &mut c[0].tones[cur]);
            for i in 0..nb {
                if s.sharing[i] {
                    t1[i] = t0[i];
                }
                if s.master[i] {
                    std::mem::swap(&mut t0[i], &mut t1[i]);
                }
            }
        }
        Ok(())
    }

    /// Lit une unité de canal (un ou deux canaux codés ensemble).
    fn parse(&mut self, b: &mut Bits, t: &Tabs, nch: usize) -> R {
        self.stereo = nch == 2;
        self.quant_units = b.get(5) as usize + 1;
        chk(!(29..32).contains(&self.quant_units))?;
        self.mute = b.bit();
        for ch in 0..nch {
            self.ch[ch].wl = [0; 32];
            self.wordlen(b, t, ch)?;
        }
        self.used_units = (0..self.quant_units).rev().find(|&i| self.ch[0].wl[i] != 0 || (nch == 2 && self.ch[1].wl[i] != 0)).map_or(0, |i| i + 1);
        self.subbands = tab::QU_TO_SUBBAND[self.quant_units - 1] as usize + 1;
        self.coded_subbands = if self.used_units > 0 { tab::QU_TO_SUBBAND[self.used_units - 1] as usize + 1 } else { 0 };
        if self.used_units > 0 {
            for ch in 0..nch {
                self.ch[ch].sf = [0; 32];
                self.scale_factors(b, t, ch)?;
            }
            self.full_table = b.bit();
            for ch in 0..nch {
                self.ch[ch].ct = [0; 32];
                self.code_tables(b, t, ch)?;
            }
        }
        self.spectrum(b, t, nch);
        self.swap = [false; BANDS];
        self.negate = [false; BANDS];
        if nch == 2 {
            flags(b, &mut self.swap, self.coded_subbands);
            flags(b, &mut self.negate, self.coded_subbands);
        }
        let cur = self.cur;
        for ch in 0..nch {
            // Seules les bandes présentes sont écrites : les autres gardent leur ancienne valeur.
            let mut f = [false; BANDS];
            flags(b, &mut f, self.subbands);
            self.ch[ch].wnd[cur][..self.subbands].copy_from_slice(&f[..self.subbands]);
        }
        self.gains(b, t, nch)?;
        self.tones(b, t, nch)?;
        // Bruit global annoncé : lu, sans effet sur la synthèse.
        if b.bit() {
            b.get(8);
        }
        chk(!b.bad())
    }

    // --- Synthèse ---

    /// Raies déquantifiées, bruit de compensation, puis permutation et signe de la stéréo.
    fn dequant(&self, t: &Tabs, nch: usize, out: &mut Planes) {
        for o in out.iter_mut() {
            o.fill(0.0);
        }
        if self.mute {
            return;
        }
        let mut rng: usize = (0..self.used_units).map(|q| (self.ch[0].sf[q] + self.ch[1].sf[q]) as usize).sum();
        let mut sb_rng = [0usize; BANDS];
        for r in &mut sb_rng[..self.coded_subbands] {
            *r = rng & 0x3FC;
            rng += 128;
        }
        for ch in 0..nch {
            let c = &self.ch[ch];
            for qu in 0..self.used_units {
                if c.wl[qu] > 0 {
                    let q = t.sf_tab[c.sf[qu] as usize] * t.mant[c.wl[qu] as usize];
                    let r = tab::QU_TO_SPEC_POS[qu] as usize..tab::QU_TO_SPEC_POS[qu + 1] as usize;
                    for (o, s) in out[ch][r.clone()].iter_mut().zip(&c.spec[r]) {
                        *o = *s as f32 * q;
                    }
                }
            }
            for sb in 0..self.coded_subbands {
                self.power_comp(t, ch, &mut out[ch], sb_rng[sb], sb);
            }
        }
        if self.stereo {
            let (l, r) = out.split_at_mut(1);
            for sb in 0..self.coded_subbands {
                let range = sb * SB..(sb + 1) * SB;
                if self.swap[sb] {
                    l[0][range.clone()].swap_with_slice(&mut r[0][range.clone()]);
                }
                if self.negate[sb] {
                    for x in &mut r[0][range] {
                        *x = -*x;
                    }
                }
            }
        }
    }

    /// Bruit ajouté aux raies d'une bande, à un niveau lié au pas de quantification et au gain.
    fn power_comp(&self, t: &Tabs, ch: usize, sp: &mut [f32], rng: usize, sb: usize) {
        let src = &self.ch[ch ^ (self.stereo && self.swap[sb]) as usize];
        let lev = src.power[tab::SUBBAND_TO_POWGRP[sb] as usize];
        if lev == POWER_OFF {
            return;
        }
        let (g1, g2) = (&src.gain[self.cur][sb], &src.gain[self.cur ^ 1][sb]);
        let first = if g1.n > 0 { 6 - g1.lev[0] as i32 } else { 0 };
        let mut gcv = 0;
        for i in 0..g2.n {
            gcv = gcv.max(first - (g2.lev[i] as i32 - 6));
        }
        for i in 0..g1.n {
            gcv = gcv.max(6 - g1.lev[i] as i32);
        }
        let grp = tab::PWC_LEVS[lev as usize] / (1u32 << gcv) as f32;
        let c = &self.ch[ch];
        let from = tab::SUBBAND_TO_QU[sb] as usize + if sb == 0 { 2 } else { 0 };
        for qu in from..tab::SUBBAND_TO_QU[sb + 1] as usize {
            if c.wl[qu] <= 0 {
                continue;
            }
            let q = t.sf_tab[c.sf[qu] as usize] * t.mant[c.wl[qu] as usize] / (1u32 << c.wl[qu]) as f32 * grp;
            let r = tab::QU_TO_SPEC_POS[qu] as usize..tab::QU_TO_SPEC_POS[qu + 1] as usize;
            for (i, o) in sp[r].iter_mut().enumerate() {
                *o += tab::NOISE_TAB[(rng + i) & 0x3FF] * q;
            }
        }
    }

    /// Sinusoïdes d'un groupe sur 128 échantillons ; `offset` : 128 pour la fin du groupe précédent.
    fn waves(t: &Tabs, s: &Synth, w: &Waves, env: &Env, invert: bool, offset: i32, out: &mut [f32; SB]) {
        for p in &s.waves[w.first..w.first + w.n] {
            let amp = t.amp[p.amp_sf as usize & 63] * if s.amp_mode { 1.0 } else { (p.amp_idx + 1) as f32 / 15.13 };
            let inc = p.freq;
            let mut pos = ((p.phase & 0x1F) << 6).wrapping_sub((offset ^ 128).wrapping_mul(inc)) & 2047;
            for o in out.iter_mut() {
                *o += t.sine[pos as usize] * amp;
                pos = (pos + inc) & 2047;
            }
        }
        if invert {
            for o in out.iter_mut() {
                *o = -*o;
            }
        }
        // Entrée et sortie raides : 4 échantillons de fenêtre.
        if env.has_start {
            let pos = (env.start << 2) - offset;
            if pos > 0 && pos <= 128 {
                let pos = pos as usize;
                out[..pos].fill(0.0);
                if !env.has_stop || env.start != env.stop {
                    for k in 0..4 {
                        if pos + k < SB {
                            out[pos + k] *= t.hann[32 * k];
                        }
                    }
                }
            }
        }
        if env.has_stop {
            let pos = ((env.stop + 1) << 2) - offset;
            if pos > 0 && pos <= 128 {
                let pos = pos as usize;
                for k in 1..=4 {
                    if pos >= k {
                        out[pos - k] *= t.hann[32 * (k - 1)];
                    }
                }
                out[pos..].fill(0.0);
            }
        }
    }

    /// Ajoute les sinusoïdes d'une bande : fin du groupe précédent et début du groupe courant, fondus.
    fn add_tones(&mut self, t: &Tabs, ch: usize, sb: usize, out: &mut [f32]) {
        let (cur, old) = (self.cur, self.cur ^ 1);
        let now = self.ch[ch].tones[old][sb];
        let next = &mut self.ch[ch].tones[cur][sb];
        // Enveloppes complètes des deux moitiés à partir des données tronquées.
        if next.pend.has_start && next.pend.start < next.pend.stop {
            next.curr.has_start = true;
            next.curr.start = next.pend.start + 32;
        } else if now.pend.has_start {
            next.curr.has_start = true;
            next.curr.start = now.pend.start;
        } else {
            next.curr.has_start = false;
            next.curr.start = 0;
        }
        if now.pend.has_stop && now.pend.stop >= next.curr.start {
            next.curr.has_stop = true;
            next.curr.stop = now.pend.stop;
        } else if next.pend.has_stop {
            next.curr.has_stop = true;
            next.curr.stop = next.pend.stop + 32;
        } else {
            next.curr.has_stop = false;
            next.curr.stop = 64;
        }
        let next = *next;
        let on1 = now.curr.stop >= 32;
        let on2 = next.curr.start < 32;
        let (mut r1, mut r2) = ([0f32; SB], [0f32; SB]);
        if now.n > 0 && on1 {
            let s = &self.synth[old];
            Unit::waves(t, s, &now, &now.curr, s.invert[sb] && ch == 1, 128, &mut r1);
        }
        if next.n > 0 && on2 {
            let s = &self.synth[cur];
            Unit::waves(t, s, &next, &next.curr, s.invert[sb] && ch == 1, 0, &mut r2);
        }
        let both = now.n > 0 && next.n > 0 && on1 && on2;
        if both || (now.n > 0 && !now.curr.has_stop) {
            for (x, w) in r1.iter_mut().zip(&t.hann[128..]) {
                *x *= w;
            }
        }
        if both || (next.n > 0 && !next.curr.has_start) {
            for (x, w) in r2.iter_mut().zip(&t.hann[..128]) {
                *x *= w;
            }
        }
        for i in 0..SB {
            out[i] += r1[i] + r2[i];
        }
    }

    /// Des raies au signal : transformée inverse, gain, sinusoïdes et banc de synthèse.
    fn synth(&mut self, t: &Tabs, nch: usize, spec: &mut Planes, out: &mut [[f32; FRAME]]) {
        let (cur, old) = (self.cur, self.cur ^ 1);
        for ch in 0..nch {
            let mut time = [0f32; FRAME];
            let mut buf = [0f32; 2 * SB];
            for sb in 0..self.subbands {
                let r = sb * SB..(sb + 1) * SB;
                let c = &self.ch[ch];
                imdct(t, &mut spec[ch][r.clone()], &mut buf, c.wnd[old][sb], c.wnd[cur][sb], sb);
                gain_overlap(6, 2, &buf, &mut self.prev[ch][r.clone()], &c.gain[old][sb], &c.gain[cur][sb], &mut time[r]);
            }
            self.prev[ch][self.subbands * SB..].fill(0.0);
            if self.synth[cur].present || self.synth[old].present {
                for sb in 0..self.subbands {
                    if self.ch[ch].tones[cur][sb].n > 0 || self.ch[ch].tones[old][sb].n > 0 {
                        self.add_tones(t, ch, sb, &mut time[sb * SB..(sb + 1) * SB]);
                    }
                }
            }
            ipqf(t, &mut self.pqf[ch], &time, &mut out[ch]);
        }
        self.cur ^= 1;
    }
}

/// Transformée inverse d'une bande et fenêtre ; fenêtre raide : sinus de 64 points entre un plat à 0 et un plat à 1.
fn imdct(t: &Tabs, spec: &mut [f32], out: &mut [f32; 2 * SB], steep_prev: bool, steep: bool, sb: usize) {
    if sb & 1 != 0 {
        spec.reverse();
    }
    t.dct.imdct(spec, out);
    if steep_prev {
        out[..32].fill(0.0);
        for i in 0..64 {
            out[32 + i] *= t.win64[i];
        }
    } else {
        for i in 0..SB {
            out[i] *= t.win128[i];
        }
    }
    if steep {
        for i in 0..64 {
            out[160 + i] *= t.win64[63 - i];
        }
        out[224..].fill(0.0);
    } else {
        for i in 0..SB {
            out[SB + i] *= t.win128[SB - 1 - i];
        }
    }
}

/// Banc de synthèse : 16 bandes de 128 échantillons vers 2048 échantillons.
fn ipqf(t: &Tabs, h: &mut Pqf, inp: &[f32; FRAME], out: &mut [f32; FRAME]) {
    const SCALE: f32 = 32.0 / 32768.0;
    for s in 0..SB {
        let x: [f32; BANDS] = std::array::from_fn(|sb| inp[sb * SB + s]);
        let mut u = [0f32; BANDS];
        t.dct16.run(&x, &mut u);
        for i in 0..8 {
            h.a[h.pos][i] = u[7 - i] * SCALE;
            h.b[h.pos][i] = u[8 + i] * SCALE;
        }
        let o = &mut out[s * 16..s * 16 + 16];
        o.fill(0.0);
        let mut now = h.pos;
        for k in 0..12 {
            let next = (now + 1) % 24;
            let (a, b, c1, c2) = (&h.a[now], &h.b[next], &t.pqf1[k], &t.pqf2[k]);
            for i in 0..8 {
                o[i] += a[i] * c1[i] + b[i] * c2[i];
                o[i + 8] += a[7 - i] * c1[i + 8] + b[7 - i] * c2[i + 8];
            }
            now = (next + 1) % 24;
        }
        h.pos = (h.pos + 23) % 24;
    }
}

#[derive(Clone)]
pub struct Dec {
    channels: usize,
    unit: Box<Unit>,
    /// Bits lus dans la dernière trame.
    pub bits: usize,
}

impl Dec {
    pub fn new(channels: usize) -> Dec {
        Dec { channels, unit: Box::new(Unit::new()), bits: 0 }
    }
    pub fn reset(&mut self) {
        *self.unit = Unit::new();
    }
    /// Décode une trame : 2048 échantillons par canal. Faux : trame illisible ou forme non gérée.
    pub fn decode(&mut self, data: &[u8], out: &mut Planes) -> bool {
        let t = tabs();
        let mut b = Bits::new(data);
        // Bit de départ nul, puis une seule unité (mono ou stéréo) et la marque de fin.
        if b.bit() || b.get(2) as usize != self.channels - 1 {
            return false;
        }
        let u = &mut *self.unit;
        if u.parse(&mut b, t, self.channels).is_err() {
            return false;
        }
        self.bits = b.pos;
        let mut spec: Planes = [[0.0; FRAME]; 2];
        u.dequant(t, self.channels, &mut spec);
        u.synth(t, self.channels, &mut spec, out);
        true
    }
}

#[cfg(test)]
impl Dec {
    /// Particularités de la dernière trame lue (essais) : fenêtres raides, points de gain, sinusoïdes, bruit.
    pub fn features(&self) -> String {
        let u = &self.unit;
        let last = u.cur ^ 1;
        let mut s = String::new();
        for ch in 0..self.channels {
            let c = &u.ch[ch];
            let w: Vec<usize> = (0..u.subbands).filter(|i| c.wnd[last][*i]).collect();
            let g: Vec<String> = (0..BANDS).filter(|i| c.gain[last][*i].n > 0).map(|i| format!("{i}:{:?}@{:?}", &c.gain[last][i].lev[..c.gain[last][i].n], &c.gain[last][i].loc[..c.gain[last][i].n])).collect();
            let t: usize = c.tones[last].iter().map(|x| x.n).sum();
            let p = c.power.iter().filter(|x| **x != POWER_OFF).count();
            s += &format!(" c{ch} raides {w:?} gain {g:?} sinus {t} bruit {p}");
            if std::env::var("ATRAC_TRACE").as_deref() == Ok("2") {
                for sb in 0..BANDS {
                    let w = &c.tones[last][sb];
                    for k in 0..w.n {
                        let p = &u.synth[last].waves[w.first + k];
                        s += &format!(" T{ch},{sb},{},{},{},{},{},{},{}", p.freq, p.amp_sf, p.phase, w.pend.has_start as u8, w.pend.start, w.pend.has_stop as u8, w.pend.stop);
                    }
                }
            }
        }
        format!("unités {} bandes {}{}{}{s}", u.used_units, u.subbands, if u.mute { " muet" } else { "" }, if u.swap.iter().any(|x| *x) || u.negate.iter().any(|x| *x) { " permut/signe" } else { "" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tous les dictionnaires sont des codes préfixes complets et consomment exactement leurs symboles.
    #[test]
    fn codebooks_complete() {
        let t = tabs();
        let mut n = 0;
        for (name, l) in [("wl", &t.wl), ("ct", &t.ct), ("sf", &t.sf), ("spec", &t.spec), ("gain", &t.gain), ("tone", &t.tone)] {
            for (i, v) in l.iter().enumerate() {
                assert_eq!(v.kraft(), 1 << v.max_len(), "{name} {i}");
                n += 1;
            }
        }
        assert_eq!(n, 4 + 4 + 8 + 112 + 11 + 7);
        assert_eq!(t.wl.iter().chain(&t.ct).map(|v| v.len()).sum::<usize>(), tab::WL_CT_XLATS.len());
        assert_eq!(books(&wide(&tab::SF_CBS), &tab::SF_XLATS).1, tab::SF_XLATS.len());
        assert_eq!(books(&tab::SPECTRA_CBS, &tab::SPECTRA_XLATS).1, tab::SPECTRA_XLATS.len());
        assert_eq!(books(&wide(&tab::GAIN_CBS), &tab::GAIN_XLATS).1, tab::GAIN_XLATS.len());
        assert_eq!(books(&wide(&tab::TONE_CBS), &tab::TONE_XLATS).1, tab::TONE_XLATS.len());
    }

    /// Chaque dictionnaire de raies couvre ce que sa description annonce : symboles distincts,
    /// tous représentables sur coefs × bits.
    #[test]
    fn spectral_books_match_descriptors() {
        let t = tabs();
        for ti in 0..112 {
            let d = &tab::SPECTRA_TABS[ti * 4..ti * 4 + 4];
            let width = d[1] as u32 * d[2] as u32;
            let v = &t.spec[ti];
            assert!(v.len() <= 1 << width, "table {ti} : {} symboles pour {width} bits", v.len());
            assert!(v.len() > 1);
        }
    }

    /// Fenêtres : sinus et fenêtre raide vérifient w[i]² + w[n-1-i]² = 1 (reconstruction avec recouvrement).
    #[test]
    fn windows_power_complementary() {
        let t = tabs();
        for i in 0..128 {
            assert!((t.win128[i].powi(2) + t.win128[127 - i].powi(2) - 1.0).abs() < 1e-6);
        }
        for i in 0..64 {
            assert!((t.win64[i].powi(2) + t.win64[63 - i].powi(2) - 1.0).abs() < 1e-6);
        }
        // Formes appliquées par `imdct` : la descente d'une trame et la montée de la suivante, de même
        // forme, ont des puissances complémentaires (plats à 0 et à 1 compris).
        for steep in [false, true] {
            let mut spec = [0f32; SB];
            let (mut a, mut b) = ([0f32; 2 * SB], [0f32; 2 * SB]);
            spec[3] = 1.0;
            t.dct.imdct(&spec, &mut a);
            imdct(t, &mut spec, &mut b, steep, steep, 0);
            let mut seen = 0;
            for i in 0..SB {
                if a[i].abs() < 1e-3 || a[SB + i].abs() < 1e-3 {
                    continue;
                }
                let (up, down) = (b[i] / a[i], b[SB + i] / a[SB + i]);
                assert!((up * up + down * down - 1.0).abs() < 1e-3, "{steep} {i} : {up} {down}");
                if steep {
                    assert!(i >= 32 || (up == 0.0 && down == 1.0));
                    assert!(i < 96 || (up == 1.0 && down == 0.0));
                }
                seen += 1;
            }
            assert!(seen > 100);
        }
    }

    /// Trame mono fabriquée : une seule raie non nulle, dans l'unité `qu` au rang `k`, mots de 7
    /// (6 bits signés, un code par raie).
    fn one_line(qu: usize, k: usize, value: i32) -> Vec<u8> {
        use crate::psp::hle::atrac::tests::Wr;
        let t = tabs();
        let mut w = Wr::default();
        w.put(0, 1);
        w.put(0, 2);
        w.put(27, 5);
        w.put(0, 1);
        // Longueurs de mot en clair, puis facteurs d'échelle en clair.
        w.put(0, 2);
        for i in 0..28 {
            w.put(if i == qu { 7 } else { 0 }, 3);
        }
        w.put(0, 2);
        for _ in 0..=qu {
            w.put(40, 6);
        }
        // Liste restreinte de dictionnaires, type 0, rang donné en clair.
        w.put(0, 1);
        w.put(0, 1);
        w.put(0, 2);
        w.put(0, 1);
        w.put(0, 2);
        let ct = tab::CT_RESTRICTED_TO_FULL[6 * 4] as usize;
        let ti = ct * 7 + 6;
        assert_eq!(&tab::SPECTRA_TABS[ti * 4..ti * 4 + 4], &[1, 1, 6, 1]);
        for i in 0..(tab::QU_TO_SPEC_POS[qu + 1] - tab::QU_TO_SPEC_POS[qu]) as usize {
            let v = if i == k { value } else { 0 };
            let (code, len) = t.spec[ti].code((v & 63) as u8).unwrap();
            w.put(code, len);
        }
        if qu + 1 > 2 {
            let n = tab::SUBBAND_TO_NUM_POWGRPS[tab::QU_TO_SUBBAND[qu] as usize];
            w.put(0xFFFFF >> (20 - 4 * n as u32), 4 * n as u32);
        }
        // Fenêtres, gain, sinusoïdes, bruit : absents ; marque de fin.
        w.put(0, 4);
        w.put(3, 2);
        w.pad(376)
    }

    /// Oracle indépendant du décodeur de référence : une raie de rang p doit s'entendre à la fréquence
    /// (p + ½) / 2048 de la demi-fréquence d'échantillonnage (ordre des 16 bandes, retournement des impaires).
    #[test]
    fn spectral_line_frequency() {
        use crate::psp::hle::atrac::tests::dominant;
        for qu in [1usize, 5, 9, 13, 17, 19, 21, 22, 23, 24, 25, 26, 27] {
            // Loin des bords de bande : pas de repliement à compenser par la bande voisine.
            let k = if qu >= 22 { 50 } else { 6 };
            let p = tab::QU_TO_SPEC_POS[qu] as usize + k;
            let mut d = Dec::new(1);
            let mut all = Vec::new();
            for _ in 0..5 {
                let mut out = [[0f32; 2048]; 2];
                let f = one_line(qu, k, 25);
                assert!(d.decode(&f, &mut out), "unité {qu}");
                all.extend_from_slice(&out[0]);
            }
            let (got, share) = dominant(&all[4096..8192], 2048);
            assert!((got as i32 - p as i32).abs() <= 1, "raie {p} entendue en {got}");
            assert!(share > 0.9, "raie {p} : part {share}");
            let peak = all[4096..].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(peak > 0.001 && peak < 0.5, "crête {peak}");
        }
    }

    /// Banc de synthèse : une bande excitée à mi-bande (suite 1, 0, -1, 0) donne une sinusoïde pure à la
    /// fréquence centrale de la bande, de même amplitude pour toutes les bandes.
    #[test]
    fn ipqf_band_centres() {
        let t = tabs();
        let mut amps = Vec::new();
        for band in 0..BANDS {
            let mut h = Pqf { a: [[0.0; 8]; 24], b: [[0.0; 8]; 24], pos: 0 };
            let mut out = [0f32; FRAME];
            let mut all = Vec::new();
            for f in 0..3 {
                let mut inp = [0f32; FRAME];
                for s in 0..SB {
                    inp[band * SB + s] = [1024.0, 0.0, -1024.0, 0.0][(f * SB + s) & 3];
                }
                ipqf(t, &mut h, &inp, &mut out);
                all.extend_from_slice(&out);
            }
            // Régime établi : énergie par fréquence (projection sur 64 fréquences k + ½ sur 64 demi-périodes).
            let x = &all[2048..2048 + 2048];
            let total: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
            let pi = std::f64::consts::PI;
            let mut best = (0.0, 0);
            for k in 0..BANDS {
                let w = pi * (k as f64 + 0.5) / 16.0;
                let (mut c, mut s) = (0f64, 0f64);
                for (i, v) in x.iter().enumerate() {
                    c += *v as f64 * (w * i as f64).cos();
                    s += *v as f64 * (w * i as f64).sin();
                }
                let e = (c * c + s * s) * 2.0 / x.len() as f64;
                if e > best.0 {
                    best = (e, k);
                }
            }
            assert_eq!(best.1, band, "bande {band} entendue en {}", best.1);
            assert!(best.0 / total > 0.999, "bande {band} : pureté {}", best.0 / total);
            amps.push((2.0 * total / x.len() as f64).sqrt());
        }
        for a in &amps {
            assert!((a / amps[0] - 1.0).abs() < 0.01, "amplitudes {amps:?}");
        }
        // Gain unité : les bandes sont à l'échelle 32768, la sortie à l'échelle 1.
        assert!((amps[0] * 32.0 - 1.0).abs() < 0.01, "amplitude {}", amps[0]);
    }
}
