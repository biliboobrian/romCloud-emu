//! ATRAC3 / ATRAC3+ : outils communs (bits, codes préfixes, transformée, gain) et lecture d'un flux.
use super::{atrac3, atrac3p};

/// Lecteur de bits, poids fort d'abord. Au-delà de la fin : zéros, et `bad()` le signale.
pub struct Bits<'a> {
    d: &'a [u8],
    pub pos: usize,
    err: bool,
}

impl<'a> Bits<'a> {
    pub fn new(d: &'a [u8]) -> Bits<'a> {
        Bits { d, pos: 0, err: false }
    }
    #[inline]
    fn window(&self) -> u64 {
        let i = self.pos >> 3;
        if i + 8 <= self.d.len() {
            u64::from_be_bytes(self.d[i..i + 8].try_into().unwrap())
        } else {
            let mut b = [0u8; 8];
            if i < self.d.len() {
                b[..self.d.len() - i].copy_from_slice(&self.d[i..]);
            }
            u64::from_be_bytes(b)
        }
    }
    /// `n` bits (0 à 32) sans avancer.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        ((self.window() << (self.pos & 7)) >> (64 - n)) as u32
    }
    #[inline]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }
    #[inline]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }
    #[inline]
    pub fn bit(&mut self) -> bool {
        self.get(1) != 0
    }
    /// Valeur signée sur `n` bits.
    #[inline]
    pub fn sget(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        (self.get(n) << (32 - n)) as i32 >> (32 - n)
    }
    pub fn left(&self) -> isize {
        self.d.len() as isize * 8 - self.pos as isize
    }
    pub fn fail(&mut self) {
        self.err = true;
    }
    /// Code invalide rencontré ou lecture au-delà des données.
    pub fn bad(&self) -> bool {
        self.err || self.left() < 0
    }
}

pub fn sign_extend(v: u32, bits: u32) -> i32 {
    (v << (32 - bits)) as i32 >> (32 - bits)
}

/// Code préfixe canonique : codes attribués dans l'ordre des symboles, longueurs croissantes.
#[derive(Clone, Default)]
pub struct Vlc {
    max: u32,
    /// Par longueur : premier code, nombre de codes, rang du premier symbole.
    first: [u16; 17],
    count: [u16; 17],
    base: [u16; 17],
    syms: Vec<u8>,
    /// Accès direct : (symbole, longueur) pour chaque préfixe de `max` bits ; longueur 0 = invalide.
    fast: Vec<(u8, u8)>,
}

impl Vlc {
    /// `counts[i]` : nombre de codes de longueur i + 1 ; `syms` : symboles dans l'ordre des codes.
    pub fn new(counts: &[u8], syms: &[u8]) -> Vlc {
        let mut v = Vlc::default();
        let (mut code, mut n) = (0u32, 0usize);
        for (i, &c) in counts.iter().enumerate() {
            let len = i + 1;
            code <<= 1;
            v.first[len] = code as u16;
            v.count[len] = c as u16;
            v.base[len] = n as u16;
            code += c as u32;
            n += c as usize;
            if c != 0 {
                v.max = len as u32;
            }
        }
        v.syms = syms[..n].to_vec();
        v.fast = vec![(0, 0); 1 << v.max];
        for len in 1..=v.max as usize {
            for j in 0..v.count[len] as usize {
                let c = (v.first[len] as usize + j) << (v.max as usize - len);
                let s = v.syms[v.base[len] as usize + j];
                for e in &mut v.fast[c..c + (1 << (v.max as usize - len))] {
                    *e = (s, len as u8);
                }
            }
        }
        v
    }
    pub fn len(&self) -> usize {
        self.syms.len()
    }
    /// Somme de Kraft multipliée par 2^max : vaut 2^max pour un code complet.
    pub fn kraft(&self) -> u32 {
        (1..=self.max as usize).map(|l| (self.count[l] as u32) << (self.max as usize - l)).sum()
    }
    pub fn max_len(&self) -> u32 {
        self.max
    }
    #[inline]
    pub fn read(&self, b: &mut Bits) -> u32 {
        let (s, l) = self.fast[b.peek(self.max) as usize];
        if l == 0 {
            b.fail();
            b.skip(self.max);
            return 0;
        }
        b.skip(l as u32);
        s as u32
    }
    /// Code d'un symbole (essais) : (code, longueur).
    pub fn code(&self, sym: u8) -> Option<(u32, u32)> {
        let i = self.syms.iter().position(|s| *s == sym)?;
        let len = (1..=self.max as usize).find(|l| i >= self.base[*l] as usize && i < self.base[*l] as usize + self.count[*l] as usize)?;
        Some((self.first[len] as u32 + (i - self.base[len] as usize) as u32, len as u32))
    }
    /// Lecture de référence, bit à bit (essais).
    pub fn read_slow(&self, b: &mut Bits) -> Option<u32> {
        let mut code = 0u32;
        for len in 1..=self.max as usize {
            code = code << 1 | b.get(1);
            let i = code.wrapping_sub(self.first[len] as u32);
            if i < self.count[len] as u32 {
                return Some(self.syms[self.base[len] as usize + i as usize] as u32);
            }
        }
        None
    }
}

/// Transformée en cosinus de type IV par une transformée de Fourier complexe de n/2 points.
#[derive(Clone)]
pub struct Dct4 {
    n: usize,
    rev: Vec<u16>,
    /// exp(-2iπ j / (n/2)), j < n/4.
    tw: Vec<(f32, f32)>,
    /// exp(-iπ m / n) puis exp(-iπ (4k + 1) / (4n)).
    pre: Vec<(f32, f32)>,
    post: Vec<(f32, f32)>,
}

const MAX_HALF: usize = 128;

impl Dct4 {
    pub fn new(n: usize) -> Dct4 {
        let h = n / 2;
        assert!(h.is_power_of_two() && h <= MAX_HALF && h >= 2);
        let bits = h.trailing_zeros();
        let e = |a: f64| (a.cos() as f32, a.sin() as f32);
        let pi = std::f64::consts::PI;
        Dct4 {
            n,
            rev: (0..h).map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16).collect(),
            tw: (0..h / 2).map(|j| e(-2.0 * pi * j as f64 / h as f64)).collect(),
            pre: (0..h).map(|m| e(-pi * m as f64 / n as f64)).collect(),
            post: (0..h).map(|k| e(-pi * (4 * k + 1) as f64 / (4 * n) as f64)).collect(),
        }
    }
    /// u[i] = Σ x[k] cos(π/n (i + ½)(k + ½)).
    pub fn run(&self, x: &[f32], u: &mut [f32]) {
        let (n, h) = (self.n, self.n / 2);
        let (mut re, mut im) = ([0f32; MAX_HALF], [0f32; MAX_HALF]);
        for m in 0..h {
            let (a, b) = (x[2 * m], x[n - 1 - 2 * m]);
            let (c, s) = self.pre[m];
            let j = self.rev[m] as usize;
            re[j] = a * c - b * s;
            im[j] = a * s + b * c;
        }
        let mut len = 2;
        while len <= h {
            let step = h / len;
            let half = len / 2;
            let mut i = 0;
            while i < h {
                for j in 0..half {
                    let (c, s) = self.tw[j * step];
                    let (p, q) = (i + j, i + j + half);
                    let (xr, xi) = (re[q] * c - im[q] * s, re[q] * s + im[q] * c);
                    re[q] = re[p] - xr;
                    im[q] = im[p] - xi;
                    re[p] += xr;
                    im[p] += xi;
                }
                i += len;
            }
            len *= 2;
        }
        for k in 0..h {
            let (c, s) = self.post[k];
            u[2 * k] = re[k] * c - im[k] * s;
            u[n - 1 - 2 * k] = -(re[k] * s + im[k] * c);
        }
    }
    /// Transformée inverse à recouvrement : 2n sorties y[i] = Σ x[k] cos(π/n (i + ½ + n/2)(k + ½)).
    pub fn imdct(&self, x: &[f32], y: &mut [f32]) {
        let n = self.n;
        let mut u = [0f32; 2 * MAX_HALF];
        self.run(x, &mut u[..n]);
        let h = n / 2;
        for i in 0..h {
            y[i] = u[h + i];
            y[2 * n - 1 - i] = -u[h - 1 - i];
        }
        for i in 0..n {
            y[h + i] = -u[n - 1 - i];
        }
    }
}

/// Points de contrôle du gain d'une bande : niveaux et positions.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Gain {
    pub n: usize,
    pub lev: [u8; 7],
    pub loc: [u8; 7],
}

/// Compensation du gain et recouvrement d'une bande. `inp` : 2·len valeurs fenêtrées, `prev` : moitié gardée
/// de la trame précédente. Niveau i : 2^(zero - i) ; rampe sur 2^scale échantillons après chaque position.
pub fn gain_overlap(zero: i32, scale: u32, inp: &[f32], prev: &mut [f32], now: &Gain, next: &Gain, out: &mut [f32]) {
    let len = out.len();
    let level = |c: u8| 2f32.powi(zero - c as i32);
    let g = if next.n > 0 { level(next.lev[0]) } else { 1.0 };
    let size = 1usize << scale;
    let mut pos = 0;
    for i in 0..now.n {
        let last = ((now.loc[i] as usize) << scale).min(len);
        let mut lev = level(now.lev[i]);
        let to = if i + 1 < now.n { now.lev[i + 1] as i32 } else { zero };
        let inc = 2f32.powf(-(to - now.lev[i] as i32) as f32 / size as f32);
        while pos < last {
            out[pos] = (inp[pos] * g + prev[pos]) * lev;
            pos += 1;
        }
        let end = (last + size).min(len);
        while pos < end {
            out[pos] = (inp[pos] * g + prev[pos]) * lev;
            lev *= inc;
            pos += 1;
        }
    }
    while pos < len {
        out[pos] = inp[pos] * g + prev[pos];
        pos += 1;
    }
    prev[..len].copy_from_slice(&inp[len..2 * len]);
}

// --- Flux : trames décodées à la demande, dans l'ordre ou après un saut ---

pub const MAX_FRAME: usize = 2048;
pub type Planes = [[f32; MAX_FRAME]; 2];

#[derive(Clone)]
enum Codec {
    A3(Box<atrac3::Dec>),
    A3p(Box<atrac3p::Dec>),
}

/// Décodeur d'un flux : rend des échantillons stéréo 16 bits par indice dans le flux décodé.
#[derive(Clone)]
pub struct Player {
    codec: Codec,
    /// Échantillons par trame et canaux codés.
    pub frame: usize,
    channels: usize,
    /// Dernière trame décodée (-1 : aucune) et son contenu entrelacé.
    have: i64,
    pcm: Vec<i16>,
    /// Trames illisibles (rendues muettes) et trames absentes du tampon.
    pub errors: u32,
    pub missing: u32,
    pub decoded: u32,
    /// Bits lus dans la dernière trame.
    pub bits: usize,
    /// Plus grande amplitude décodée (1 = pleine échelle).
    pub peak: f32,
}

/// Trames décodées pour rien avant la trame voulue, après un saut : recouvrement et filtres amorcés.
const WARM: i64 = 2;

impl Player {
    pub fn new(plus: bool, channels: u32, align: u32, joint: bool) -> Option<Player> {
        if !(1..=2).contains(&channels) || align == 0 || align > 0x1000 {
            return None;
        }
        let codec = if plus { Codec::A3p(Box::new(atrac3p::Dec::new(channels as usize))) } else { Codec::A3(Box::new(atrac3::Dec::new(channels as usize, joint))) };
        let frame = if plus { 2048 } else { 1024 };
        Some(Player { codec, frame, channels: channels as usize, have: -1, pcm: vec![0; frame * 2], errors: 0, missing: 0, decoded: 0, bits: 0, peak: 0.0 })
    }
    fn reset(&mut self) {
        match &mut self.codec {
            Codec::A3(d) => d.reset(),
            Codec::A3p(d) => d.reset(),
        }
        self.have = -1;
    }
    /// Décode la trame suivante dans `pcm`. Trame illisible : silence et état remis à zéro.
    fn step(&mut self, data: &[u8]) {
        let mut out: Planes = [[0.0; MAX_FRAME]; 2];
        let ok = match &mut self.codec {
            Codec::A3(d) => d.decode(data, &mut out),
            Codec::A3p(d) => d.decode(data, &mut out),
        };
        self.decoded += 1;
        self.bits = match &self.codec {
            Codec::A3(d) => d.bits,
            Codec::A3p(d) => d.bits,
        };
        if !ok {
            self.errors += 1;
            let have = self.have;
            self.reset();
            self.have = have;
            self.pcm.fill(0);
            return;
        }
        let r = if self.channels == 2 { 1 } else { 0 };
        for i in 0..self.frame {
            self.peak = self.peak.max(out[0][i].abs()).max(out[r][i].abs());
            self.pcm[2 * i] = to_i16(out[0][i]);
            self.pcm[2 * i + 1] = to_i16(out[r][i]);
        }
    }
    /// Écrit `out.len() / 2` échantillons stéréo à partir de l'indice `d` du flux décodé.
    /// `data(i)` : octets de la trame i, ou rien si elle n'est pas disponible (silence).
    pub fn read<'a>(&mut self, d: u64, data: impl Fn(u64) -> Option<&'a [u8]>, out: &mut [i16]) {
        let (f, k) = (self.frame as u64, out.len() as u64 / 2);
        let mut s = d;
        while s < d + k {
            let fi = s / f;
            let n = ((fi + 1) * f).min(d + k) - s;
            let o = &mut out[(s - d) as usize * 2..(s - d + n) as usize * 2];
            if self.seek(fi as i64, &data) {
                let a = (s - fi * f) as usize * 2;
                o.copy_from_slice(&self.pcm[a..a + o.len()]);
            } else {
                self.missing += 1;
                o.fill(0);
            }
            s += n;
        }
    }
    /// Amène la trame `fi` dans `pcm` ; faux si ses octets manquent.
    fn seek<'a>(&mut self, fi: i64, data: &impl Fn(u64) -> Option<&'a [u8]>) -> bool {
        if self.have == fi {
            return true;
        }
        let Some(last) = data(fi as u64) else { return false };
        if self.have + 1 != fi || self.have < 0 {
            self.reset();
            for w in (fi - WARM).max(0)..fi {
                if let Some(b) = data(w as u64) {
                    self.step(b);
                }
            }
        }
        self.step(last);
        self.have = fi;
        true
    }
}

#[inline]
pub fn to_i16(x: f32) -> i16 {
    (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Écriture de bits, poids fort d'abord, pour fabriquer des trames d'essai.
    #[derive(Default)]
    pub struct Wr {
        pub v: Vec<u8>,
        n: usize,
    }
    impl Wr {
        pub fn put(&mut self, val: u32, bits: u32) {
            for i in (0..bits).rev() {
                if self.n % 8 == 0 {
                    self.v.push(0);
                }
                *self.v.last_mut().unwrap() |= ((val >> i & 1) as u8) << (7 - self.n % 8);
                self.n += 1;
            }
        }
        pub fn pad(mut self, len: usize) -> Vec<u8> {
            assert!(self.v.len() <= len, "trame d'essai trop longue : {}", self.v.len());
            self.v.resize(len, 0);
            self.v
        }
    }

    /// Énergie par raie (fréquence (k + ½) / lines de la demi-fréquence d'échantillonnage).
    pub fn energies(x: &[f32], lines: usize) -> Vec<f64> {
        let pi = std::f64::consts::PI;
        (0..lines)
            .map(|k| {
                let w = pi * (k as f64 + 0.5) / lines as f64;
                let (mut c, mut s) = (0f64, 0f64);
                for (i, v) in x.iter().enumerate() {
                    c += *v as f64 * (w * i as f64).cos();
                    s += *v as f64 * (w * i as f64).sin();
                }
                c * c + s * s
            })
            .collect()
    }

    /// Raie dominante d'un signal parmi `lines` raies couvrant 0 à la demi-fréquence d'échantillonnage
    /// (raie k : fréquence (k + ½) / lines), et part de l'énergie dans les raies k-3 à k+3.
    pub fn dominant(x: &[f32], lines: usize) -> (usize, f64) {
        let e = energies(x, lines);
        let k = (0..lines).max_by(|a, b| e[*a].total_cmp(&e[*b])).unwrap();
        let near: f64 = e[k.saturating_sub(3)..(k + 4).min(lines)].iter().sum();
        (k, near / e.iter().sum::<f64>())
    }

    /// Octets au hasard : aucun décodeur ne doit paniquer, et une trame refusée rend du silence.
    #[test]
    fn random_frames_never_panic() {
        let mut s = 99u32;
        let mut byte = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        };
        for (plus, ch, align, joint) in [(true, 2, 376, false), (true, 1, 188, false), (false, 2, 192, true), (false, 2, 304, false), (false, 1, 152, false)] {
            let mut pl = Player::new(plus, ch, align, joint).unwrap();
            let f = pl.frame;
            let mut ok = 0;
            for i in 0..3000u64 {
                let mut d: Vec<u8> = (0..align).map(|_| byte()).collect();
                // En-têtes valides une fois sur deux pour entrer plus loin dans la lecture.
                if i & 1 == 0 {
                    if plus {
                        d[0] = (d[0] & 0x1F) | ((ch as u8 - 1) << 5);
                    } else {
                        d[0] = 0xA0 | (d[0] & 3);
                        let n = d.len();
                        d[n / 2] = 0xA0 | (d[n / 2] & 3);
                    }
                }
                let mut out = vec![1i16; f * 2];
                let before = pl.errors;
                pl.read(i * f as u64, |_| Some(&d[..]), &mut out);
                if pl.errors != before {
                    assert!(out.iter().all(|v| *v == 0), "trame refusée non muette");
                } else {
                    ok += 1;
                }
            }
            println!("{} {ch} canal(aux) : {ok} trames au hasard acceptées sur 3000", if plus { "ATRAC3+" } else { "ATRAC3" });
        }
    }

    /// En-tête RIFF lu sur un fichier : (ATRAC3+, canaux, octets par trame, stéréo jointe, données).
    pub fn riff(d: &[u8]) -> Option<(bool, u32, u32, bool, &[u8])> {
        let r16 = |o: usize| u16::from_le_bytes([d[o], d[o + 1]]) as u32;
        let r32 = |o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize;
        let (mut o, mut fmt) = (12, None);
        while o + 8 <= d.len() {
            let n = r32(o + 4);
            match &d[o..o + 4] {
                b"fmt " => fmt = Some((r16(o + 8) != 0x270, r16(o + 10), r16(o + 20), r16(o + 8) == 0x270 && n >= 32 && r16(o + 32) != 0)),
                b"data" => {
                    let f = fmt?;
                    return Some((f.0, f.1, f.2, f.3, &d[o + 8..(o + 8 + n).min(d.len())]));
                }
                _ => {}
            }
            o += 8 + n + (n & 1);
        }
        None
    }

    /// Outil : décode les fichiers de ATRAC_FILES (séparés par « ; ») en WAV à côté (suffixe .wav dans
    /// ATRAC_OUT), flux décodé entier depuis la trame 0. Affiche erreurs, bits lus et temps par trame.
    #[test]
    #[ignore]
    fn decode_files() {
        let Ok(list) = std::env::var("ATRAC_FILES") else { return };
        let out_dir = std::env::var("ATRAC_OUT").unwrap_or_else(|_| ".".into());
        for path in list.split(';').filter(|s| !s.is_empty()) {
            let d = std::fs::read(path).unwrap();
            // Son de film : trames précédées de 8 octets (0F D0, taille en mots de 8 octets).
            let mut list: Vec<&[u8]> = Vec::new();
            let (plus, ch, align, joint) = if d.starts_with(&[0x0F, 0xD0]) {
                let mut o = 0;
                while o + 8 <= d.len() && d[o] == 0x0F && d[o + 1] == 0xD0 {
                    let size = ((d[o + 2] as usize & 3) << 8 | d[o + 3] as usize) * 8 + 0x10;
                    list.push(&d[o + 8..(o + size).min(d.len())]);
                    o += size;
                }
                if o != d.len() {
                    println!("{path} : flux interrompu à l'octet {o} sur {}", d.len());
                }
                (true, if list[0][0] >> 5 == 1 { 2 } else { 1 }, list[0].len() as u32, false)
            } else if let Some((plus, ch, align, joint, data)) = riff(&d) {
                list = data.chunks_exact(align as usize).collect();
                (plus, ch, align, joint)
            } else {
                println!("{path} : en-tête illisible");
                continue;
            };
            let Some(mut pl) = Player::new(plus, ch, align, joint) else {
                println!("{path} : forme non gérée (canaux {ch}, trame {align})");
                continue;
            };
            let frames = list.len();
            let sizes: std::collections::BTreeSet<usize> = list.iter().map(|f| f.len()).collect();
            if sizes.len() > 1 {
                println!("{path} : tailles de trame {sizes:?}");
            }
            let f = pl.frame;
            let mut pcm = vec![0i16; frames * f * 2];
            let (mut bits, mut min_bits, mut max_bits) = (0usize, usize::MAX, 0usize);
            let t0 = std::time::Instant::now();
            for i in 0..frames {
                let get = |k: u64| list.get(k as usize).copied();
                pl.read((i * f) as u64, get, &mut pcm[i * f * 2..(i + 1) * f * 2]);
                if std::env::var("ATRAC_TRACE").is_ok() {
                    if let Codec::A3p(d) = &pl.codec {
                        println!("trame {i} : {}", d.features());
                    }
                }
                if std::env::var("ATRAC_TRACE").is_ok() {
                    println!("  crête {:.3}", pl.peak);
                    pl.peak = 0.0;
                }
                bits += pl.bits;
                min_bits = min_bits.min(pl.bits);
                max_bits = max_bits.max(pl.bits);
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "{path} : {} {ch} canal(aux), trame {align} octets{}, {frames} trames, erreurs {}, bits lus moy {:.0} min {min_bits} max {max_bits} sur {}, crête {:.2}, {:.1} µs/trame ({:.2} % du temps réel)",
                if plus { "ATRAC3+" } else { "ATRAC3" },
                if joint { " stéréo jointe" } else { "" },
                pl.errors,
                bits as f64 / frames.max(1) as f64,
                align * 8,
                pl.peak,
                dt * 1e6 / frames.max(1) as f64,
                dt * 100.0 / (frames.max(1) * f) as f64 * 44100.0
            );
            let name = std::path::Path::new(path).file_name().unwrap().to_string_lossy().to_string();
            let mut w = Vec::with_capacity(44 + pcm.len() * 2);
            let n = pcm.len() as u32 * 2;
            w.extend_from_slice(b"RIFF");
            w.extend_from_slice(&(36 + n).to_le_bytes());
            w.extend_from_slice(b"WAVEfmt ");
            for v in [16u32, 0x0002_0001, 44100, 44100 * 4, 0x0010_0004] {
                w.extend_from_slice(&v.to_le_bytes());
            }
            w.extend_from_slice(b"data");
            w.extend_from_slice(&n.to_le_bytes());
            for s in &pcm {
                w.extend_from_slice(&s.to_le_bytes());
            }
            std::fs::write(format!("{out_dir}/{name}.wav"), w).unwrap();
        }
    }

    fn rng(s: &mut u32) -> f32 {
        *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (*s >> 8) as f32 / (1 << 23) as f32 - 1.0
    }

    #[test]
    fn dct4_vs_definition() {
        for n in [16usize, 128, 256] {
            let d = Dct4::new(n);
            let mut s = 1;
            let x: Vec<f32> = (0..n).map(|_| rng(&mut s)).collect();
            let mut u = vec![0f32; n];
            d.run(&x, &mut u);
            let mut y = vec![0f32; 2 * n];
            d.imdct(&x, &mut y);
            let pi = std::f64::consts::PI;
            let mut worst = 0f64;
            for i in 0..n {
                let r: f64 = (0..n).map(|k| x[k] as f64 * (pi / n as f64 * (i as f64 + 0.5) * (k as f64 + 0.5)).cos()).sum();
                worst = worst.max((r - u[i] as f64).abs());
            }
            for i in 0..2 * n {
                let r: f64 = (0..n).map(|k| x[k] as f64 * (pi / n as f64 * (i as f64 + 0.5 + n as f64 / 2.0) * (k as f64 + 0.5)).cos()).sum();
                worst = worst.max((r - y[i] as f64).abs());
            }
            assert!(worst < 2e-4 * (n as f64).sqrt(), "n {n} écart {worst}");
        }
    }

    /// Analyse (transformée directe fenêtrée) puis synthèse avec recouvrement : identité à n près.
    #[test]
    fn imdct_overlap_identity() {
        let n = 128;
        let d = Dct4::new(n);
        let pi = std::f64::consts::PI;
        let win: Vec<f64> = (0..2 * n).map(|i| ((i as f64 + 0.5) * pi / (2 * n) as f64).sin()).collect();
        let mut s = 7;
        let sig: Vec<f64> = (0..6 * n).map(|_| rng(&mut s) as f64).collect();
        let mut out = vec![0f64; 6 * n];
        for b in 0..5 {
            let x: Vec<f32> = (0..n)
                .map(|k| (0..2 * n).map(|i| sig[b * n + i] * win[i] * (pi / n as f64 * (i as f64 + 0.5 + n as f64 / 2.0) * (k as f64 + 0.5)).cos()).sum::<f64>() as f32)
                .collect();
            let mut y = vec![0f32; 2 * n];
            d.imdct(&x, &mut y);
            for i in 0..2 * n {
                out[b * n + i] += y[i] as f64 * win[i] * 2.0 / n as f64;
            }
        }
        for i in n..5 * n {
            assert!((out[i] - sig[i]).abs() < 1e-3, "{i} : {} / {}", out[i], sig[i]);
        }
    }

    #[test]
    fn gain_identities() {
        let len = 128;
        let mut s = 3;
        let inp: Vec<f32> = (0..2 * len).map(|_| rng(&mut s)).collect();
        let p0: Vec<f32> = (0..len).map(|_| rng(&mut s)).collect();
        let none = Gain::default();
        // Sans point : simple recouvrement.
        let (mut prev, mut out) = (p0.clone(), vec![0f32; len]);
        gain_overlap(6, 2, &inp, &mut prev, &none, &none, &mut out);
        for i in 0..len {
            assert_eq!(out[i], inp[i] + p0[i]);
        }
        assert_eq!(&prev[..], &inp[len..]);
        // Un point de niveau neutre : rien ne change.
        let unit = Gain { n: 1, lev: [6, 0, 0, 0, 0, 0, 0], loc: [9, 0, 0, 0, 0, 0, 0] };
        let (mut prev, mut out2) = (p0.clone(), vec![0f32; len]);
        gain_overlap(6, 2, &inp, &mut prev, &unit, &unit, &mut out2);
        assert_eq!(out, out2);
        // Niveau 4 (×4) jusqu'à la position 5, rampe de 4 échantillons, puis 1 ; la trame suivante
        // commence au niveau 5 (×2) : la partie nouvelle est multipliée d'avance.
        let now = Gain { n: 1, lev: [4, 0, 0, 0, 0, 0, 0], loc: [5, 0, 0, 0, 0, 0, 0] };
        let next = Gain { n: 1, lev: [5, 0, 0, 0, 0, 0, 0], loc: [1, 0, 0, 0, 0, 0, 0] };
        let (mut prev, mut out3) = (p0.clone(), vec![0f32; len]);
        gain_overlap(6, 2, &inp, &mut prev, &now, &next, &mut out3);
        for i in 0..len {
            let base = inp[i] * 2.0 + p0[i];
            let g = if i < 20 { 4.0 } else if i < 24 { 4.0 * 2f32.powf(-2.0 * (i - 20) as f32 / 4.0) } else { 1.0 };
            assert!((out3[i] - base * g).abs() < 1e-5, "{i}");
        }
        // La rampe rejoint le niveau suivant sans saut.
        let two = Gain { n: 2, lev: [3, 8, 0, 0, 0, 0, 0], loc: [2, 10, 0, 0, 0, 0, 0] };
        let ones = vec![1f32; 2 * len];
        let (mut prev, mut o) = (vec![0f32; len], vec![0f32; len]);
        gain_overlap(6, 2, &ones, &mut prev, &two, &none, &mut o);
        assert!((o[0] - 8.0).abs() < 1e-6 && (o[11] - 8.0 * 2f32.powf(-3.75)).abs() < 1e-5 && (o[12] - 0.25).abs() < 1e-6);
        assert!((o[39] - 0.25).abs() < 1e-6 && (o[44] - 1.0).abs() < 1e-5 && o[127] == 1.0);
    }

    #[test]
    fn bits_and_vlc() {
        let d = [0b1011_0011, 0x5A, 0xFF, 0x00, 0x12];
        let mut b = Bits::new(&d);
        assert_eq!(b.get(1), 1);
        assert_eq!(b.get(3), 0b011);
        assert_eq!(b.sget(4), 3);
        assert_eq!(b.sget(4), 5);
        assert_eq!(b.sget(4), -6);
        assert_eq!(b.get(16), 0xFF00);
        assert_eq!(b.get(8), 0x12);
        assert!(!b.bad());
        assert_eq!(b.get(4), 0);
        assert!(b.bad());
        // Longueurs 1, 2, 3, 3 : codes 0, 10, 110, 111.
        let v = Vlc::new(&[1, 1, 2], &[7, 8, 9, 10]);
        assert_eq!(v.kraft(), 8);
        let d = [0b0101_1011, 0b1000_0000];
        let mut b = Bits::new(&d);
        let got: Vec<u32> = (0..5).map(|_| v.read(&mut b)).collect();
        assert_eq!(got, [7, 8, 9, 10, 7]);
    }
}
