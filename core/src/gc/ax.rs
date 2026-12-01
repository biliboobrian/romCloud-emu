//! Programme AX du DSP simulé : mélange des voix (ADPCM, PCM) par trames de 5 ms à 32 kHz.
//! La table de rééchantillonnage de la ROM du DSP n'est pas disponible : l'interpolation à quatre points est
//! remplacée par une interpolation linéaire.
use super::hw::{be16, be32, put16, put32};

const N: usize = 160;
/// Tampons : principal G, D, S ; auxiliaire A G, D, S ; auxiliaire B G, D, S.
type Buf = [[i32; N]; 9];

pub struct Ax {
    pub crc: u32,
    pub state: u32,
    pub size: u32,
    b: Box<Buf>,
    comp: u32,
    pub unknown: std::collections::BTreeSet<u16>,
    pub voices: u64,
}

fn ok(ram: &[u8], a: u32, n: usize) -> Option<usize> {
    let a = (a & 0x03FF_FFFF) as usize;
    if a + n <= 24 << 20 {
        let _ = ram;
        Some(a)
    } else {
        None
    }
}
fn rd(ram: &[u8], a: u32, n: usize) -> Vec<i32> {
    match ok(ram, a, 4 * n) {
        Some(o) => (0..n).map(|i| be32(ram, o + 4 * i) as i32).collect(),
        None => vec![0; n],
    }
}
fn wr(ram: &mut [u8], a: u32, v: &[i32]) {
    if let Some(o) = ok(ram, a, 4 * v.len()) {
        for (i, x) in v.iter().enumerate() {
            put32(ram, o + 4 * i, *x as u32);
        }
    }
}
fn sat(v: i64) -> i32 {
    v.clamp(-0x8000, 0x7FFF) as i32
}

/// Lecteur d'échantillons de l'ARAM.
struct Acc<'a> {
    aram: &'a [u8],
    start: u32,
    end: u32,
    cur: u32,
    fmt: u16,
    gain: i32,
    ps: u16,
    y1: i32,
    y2: i32,
    stopped: bool,
}

impl Acc<'_> {
    fn byte(&self, a: u32) -> u8 {
        self.aram.get(a as usize).copied().unwrap_or(0)
    }
    /// Échantillon suivant ; vrai si la fin vient d'être atteinte.
    fn next(&mut self, c: &[i32; 16]) -> (i32, bool) {
        if self.stopped {
            return (0, false);
        }
        let k = (self.ps >> 4 & 7) as usize;
        let (c1, c2) = (c[2 * k], c[2 * k + 1]);
        let raw = match self.fmt & 3 {
            0 => {
                let b = self.byte(self.cur >> 1) as i32;
                if self.cur & 1 != 0 {
                    b & 15
                } else {
                    b >> 4
                }
            }
            1 => self.byte(self.cur) as i32,
            2 => ((self.byte(self.cur.wrapping_mul(2)) as i32) << 8) | self.byte(self.cur.wrapping_mul(2) + 1) as i32,
            _ => 0,
        };
        let mut step = 2;
        let v;
        if self.fmt >> 2 & 3 == 0 {
            let n = (raw & 15) << 28 >> 28;
            v = sat((n << (self.ps & 15)) as i64 + (0x400 + c1 as i64 * self.y1 as i64 + c2 as i64 * self.y2 as i64 >> 11));
            self.cur += 1;
            if self.end & 15 == 0 && self.cur == self.end {
                self.cur = self.start + 1;
            } else if self.end & 15 == 1 && self.cur == self.end - 1 {
                self.cur = self.start;
            } else if self.cur & 15 == 0 {
                // En-tête de trame : prédicteur et échelle.
                self.ps = self.byte((self.cur & !15) >> 1) as u16;
                self.cur += 2;
                step += 2;
            }
        } else {
            let sh = match self.fmt >> 4 & 3 {
                0 => 11,
                1 => 0,
                _ => 16,
            };
            let raw = raw as u16 as i16 as i32;
            let t = ((self.gain as i64 * raw as i64) >> sh) + (c1 as i64 * self.y1 as i64 >> sh) + (c2 as i64 * self.y2 as i64 >> sh);
            v = t as i16 as i32;
            self.cur += 1;
        }
        self.y2 = self.y1;
        self.y1 = v;
        let mut end = false;
        if self.cur == self.end + step - 1 {
            self.cur = self.start;
            self.stopped = true;
            end = true;
        }
        (v, end)
    }
}

/// Champs d'un bloc de paramètres, en mots de 16 bits.
const SRC_TYPE: usize = 4;
const MIXER_CTL: usize = 6;
const RUNNING: usize = 7;
const STREAM: usize = 8;
const MIXER: usize = 9;
const UPDATES: usize = 34;
const DPOP: usize = 41;
const ENV: usize = 50;
const AUDIO: usize = 55;
const ADPCM: usize = 63;
const SRC: usize = 83;
const LOOP: usize = 90;
const LPF: usize = 93;

impl Ax {
    pub fn knows(crc: u32) -> bool {
        matches!(crc, 0x3AD3_B7AC | 0x3DAF_59B9 | 0x4E8A_8B21 | 0x07F8_8145 | 0xE213_6399 | 0x3389_A79E)
    }
    pub fn new(crc: u32) -> Ax {
        Ax { crc, state: 0, size: 0, b: Box::new([[0; N]; 9]), comp: 0, unknown: Default::default(), voices: 0 }
    }
    /// La première version n'a pas de filtre passe-bas dans les blocs de paramètres.
    fn has_lpf(&self) -> bool {
        self.crc != 0x4E8A_8B21
    }

    /// Exécute la liste de commandes à l'adresse `addr`.
    pub fn run(&mut self, addr: u32, ram: &mut [u8], aram: &[u8]) {
        let load = |ram: &[u8], a: u32, n: u32| -> Vec<u16> {
            let n = n.min(512) as usize;
            match ok(ram, a, 2 * n) {
                Some(o) => (0..n).map(|i| be16(ram, o + 2 * i) as u16).collect(),
                None => Vec::new(),
            }
        };
        let mut l = load(ram, addr, self.size);
        let mut p = 0;
        let mut pb = 0;
        loop {
            macro_rules! w {
                () => {{
                    p += 1;
                    l.get(p - 1).copied().unwrap_or(0x0F)
                }};
            }
            macro_rules! a32 {
                () => {
                    (w!() as u32) << 16 | w!() as u32
                };
            }
            let cmd = w!();
            match cmd {
                0 => {
                    let a = a32!();
                    if let Some(o) = ok(ram, a, 54) {
                        for (k, b) in self.b.iter_mut().enumerate() {
                            let mut v = be32(ram, o + 6 * k) as i32;
                            let d = be16(ram, o + 6 * k + 4) as u16 as i16 as i32;
                            for x in b.iter_mut() {
                                *x = v;
                                v = if v == 0 && d == 0 { 0 } else { v.wrapping_add(d) };
                            }
                            if be32(ram, o + 6 * k) == 0 {
                                b.fill(0);
                            }
                        }
                    }
                }
                1 => {
                    let a = a32!();
                    let vol = [w!(), w!(), w!()];
                    for k in 0..3 {
                        for j in 0..3 {
                            let s = rd(ram, a + 640 * j as u32, N);
                            for (x, y) in self.b[3 * k + j].iter_mut().zip(s) {
                                *x = x.wrapping_add((y as i64 * vol[k] as i64 >> 15) as i32);
                            }
                        }
                    }
                }
                2 => pb = a32!(),
                3 => self.voices(pb, ram, aram),
                4 | 5 => {
                    let (up, down) = (a32!(), a32!());
                    self.aux(if cmd == 4 { 3 } else { 6 }, up, down, ram);
                }
                6 => {
                    let a = a32!();
                    for k in 0..3 {
                        wr(ram, a + 640 * k as u32, &self.b[k]);
                    }
                }
                7 | 0x11 => {
                    let s = rd(ram, a32!(), N);
                    for i in 0..N {
                        self.b[0][i] = if cmd == 7 { s[i] } else { s[i].wrapping_neg() };
                        self.b[1][i] = s[i];
                        self.b[2][i] = 0;
                    }
                }
                8 => {
                    for _ in 0..10 {
                        w!();
                    }
                }
                9 => {
                    let d = a32!();
                    self.aux(6, 0, d, ram);
                }
                0xA..=0xC => {}
                0xD => {
                    let a = a32!();
                    let n = w!() as u32;
                    l = load(ram, a, n);
                    p = 0;
                }
                0xE => {
                    let (s, lr) = (a32!(), a32!());
                    wr(ram, s, &self.b[2]);
                    if let Some(o) = ok(ram, lr, 4 * N) {
                        for i in 0..N {
                            // Droite puis gauche.
                            put16(ram, o + 4 * i, sat(self.b[1][i] as i64) as u16);
                            put16(ram, o + 4 * i + 2, sat(self.b[0][i] as i64) as u16);
                        }
                    }
                }
                0xF => break,
                0x10 => {
                    let (up, down) = (a32!(), a32!());
                    wr(ram, up, &self.b[6]);
                    wr(ram, up + 640, &self.b[7]);
                    let s = rd(ram, down, 2 * N);
                    for i in 0..N {
                        self.b[6][i] = s[i];
                        self.b[0][i] = self.b[0][i].wrapping_add(s[i]);
                        self.b[7][i] = s[N + i];
                        self.b[1][i] = self.b[1][i].wrapping_sub(s[N + i]);
                    }
                }
                0x12 => {
                    let (th, frames) = (w!() as i32, w!() as u32);
                    let a = a32!();
                    self.compressor(th, frames, a, ram);
                }
                0x13 => {
                    let v: Vec<u32> = (0..6).map(|_| a32!()).collect();
                    for k in 0..3 {
                        wr(ram, v[0] + 640 * k as u32, &self.b[3 + k]);
                    }
                    wr(ram, v[1], &self.b[8]);
                    for (k, t) in [0, 1, 6, 7].into_iter().enumerate() {
                        let s = rd(ram, v[2 + k], N);
                        for i in 0..N {
                            self.b[t][i] = self.b[t][i].wrapping_add(s[i]);
                        }
                    }
                }
                c => {
                    self.unknown.insert(c);
                    break;
                }
            }
        }
    }

    fn aux(&mut self, k: usize, up: u32, down: u32, ram: &mut [u8]) {
        if up != 0 {
            for j in 0..3 {
                wr(ram, up + 640 * j as u32, &self.b[k + j]);
            }
        }
        for j in 0..3 {
            let s = rd(ram, down + 640 * j as u32, N);
            for i in 0..N {
                self.b[j][i] = self.b[j][i].wrapping_add(s[i]);
            }
        }
    }

    fn compressor(&mut self, th: i32, frames: u32, table: u32, ram: &[u8]) {
        let hit = (0..N).any(|i| self.b[0][i].abs() > th || self.b[1][i].abs() > th);
        let off = if hit {
            let o = self.comp;
            self.comp = frames;
            o
        } else if self.comp != 0 {
            self.comp -= 1;
            11 + self.comp
        } else {
            return;
        };
        if let Some(o) = ok(ram, table + off * 320, 320) {
            for i in 0..N {
                let c = be16(ram, o + 2 * i) as i64;
                for k in 0..2 {
                    self.b[k][i] = (self.b[k][i] as i64 * c >> 15) as i32;
                }
            }
        }
    }

    /// Bits de mélange : pour chaque tampon, (actif, rampe).
    fn mix_ctl(&self, c: u16) -> [(bool, bool); 9] {
        let b = |i: u16| c >> i & 1 != 0;
        if !self.has_lpf() {
            let r = b(3);
            let mut on = [false; 9];
            on[0] = true;
            on[1] = true;
            if b(4) {
                if c & 6 == 0 {
                    on[6] = true;
                    on[7] = true;
                }
                if c & 7 == 1 {
                    on[3] = true;
                    on[4] = true;
                    on[5] = true;
                }
            } else {
                on[3] = b(0);
                on[4] = b(0);
                on[6] = b(1);
                on[7] = b(1);
                if b(2) {
                    on[2] = true;
                    on[5] = on[3];
                    on[8] = on[6];
                }
            }
            on.map(|o| (o, r))
        } else {
            [(b(0), b(3)), (b(1), b(3)), (b(2), b(3)), (b(4), b(6)), (b(5), b(6)), (b(7), b(8)), (b(9), b(11)), (b(10), b(11)), (b(12), b(13))]
        }
    }

    fn voices(&mut self, mut addr: u32, ram: &mut [u8], aram: &[u8]) {
        let mut guard = 0;
        while addr != 0 && guard < 256 {
            guard += 1;
            let words = if self.has_lpf() { 97 } else { 93 } + 1;
            let Some(o) = ok(ram, addr, 2 * words) else { return };
            let mut pb: Vec<u16> = (0..words).map(|i| be16(ram, o + 2 * i) as u16).collect();
            if !self.has_lpf() {
                // Champs du filtre insérés : même disposition pour toutes les versions.
                let l = pb.pop().unwrap();
                pb.extend_from_slice(&[0, 0, 0, 0, l]);
            }
            let up = (pb[UPDATES + 5] as u32) << 16 | pb[UPDATES + 6] as u32;
            let mut u = up;
            for ms in 0..5 {
                for _ in 0..pb[UPDATES + ms].min(64) {
                    if let Some(x) = ok(ram, u, 4) {
                        let (k, v) = (be16(ram, x) as usize, be16(ram, x + 2) as u16);
                        if k < pb.len() {
                            pb[k] = v;
                        }
                    }
                    u += 4;
                }
                self.voice(&mut pb, ms, aram);
            }
            let n = pb.len();
            if !self.has_lpf() {
                let l = pb[n - 1];
                pb.truncate(n - 5);
                pb.push(l);
            }
            for (i, v) in pb.iter().enumerate() {
                put16(ram, o + 2 * i, *v);
            }
            addr = (pb[0] as u32) << 16 | pb[1] as u32;
        }
    }

    /// Une milliseconde (32 échantillons) d'une voix.
    fn voice(&mut self, pb: &mut [u16], ms: usize, aram: &[u8]) {
        if pb[RUNNING] != 1 {
            return;
        }
        self.voices += 1;
        let w32 = |pb: &[u16], i: usize| (pb[i] as u32) << 16 | pb[i + 1] as u32;
        let coefs: [i32; 16] = std::array::from_fn(|i| pb[ADPCM + i] as i16 as i32);
        let mut acc = Acc {
            aram,
            start: w32(pb, AUDIO + 2) & 0x3FFF_FFFF,
            end: w32(pb, AUDIO + 4) & 0x3FFF_FFFF,
            cur: w32(pb, AUDIO + 6) & 0xBFFF_FFFF,
            fmt: pb[AUDIO + 1],
            gain: pb[ADPCM + 16] as i16 as i32,
            ps: pb[ADPCM + 17] & 0x7F,
            y1: pb[ADPCM + 18] as i16 as i32,
            y2: pb[ADPCM + 19] as i16 as i32,
            stopped: false,
        };
        let looping = pb[AUDIO] != 0;
        let stream = pb[STREAM] == 1;
        let info = [pb[LOOP], pb[LOOP + 1], pb[LOOP + 2]];
        let (mut running, mut loops) = (true, 0u16);
        let mut get = || {
            let (v, end) = acc.next(&coefs);
            if end {
                if looping {
                    acc.ps = info[0] & 0x7F;
                    if stream {
                        loops += 1;
                    } else {
                        acc.y1 = info[1] as i16 as i32;
                        acc.y2 = info[2] as i16 as i32;
                    }
                    acc.stopped = false;
                } else {
                    running = false;
                }
            }
            v
        };
        let mut s = [0i32; 32];
        if pb[SRC_TYPE] == 2 {
            for x in &mut s {
                *x = get();
            }
            for k in 0..4 {
                pb[SRC + 3 + k] = s[28 + k] as u16;
            }
        } else {
            let ratio = w32(pb, SRC);
            let mut pos = pb[SRC + 2] as u32;
            let mut h: [i32; 4] = std::array::from_fn(|k| pb[SRC + 3 + k] as i16 as i32);
            for x in &mut s {
                pos = pos.wrapping_add(ratio);
                while pos >= 0x1_0000 {
                    h = [h[1], h[2], h[3], get()];
                    pos -= 0x1_0000;
                }
                let f = pos as i32;
                *x = if f != 0 { (h[0] * (0x1_0000 - f) + h[1] * f) >> 16 } else { h[0] };
            }
            pb[SRC + 2] = pos as u16;
            for k in 0..4 {
                pb[SRC + 3 + k] = h[k] as u16;
            }
        }
        let _ = get;
        pb[AUDIO + 6] = (acc.cur >> 16) as u16;
        pb[AUDIO + 7] = acc.cur as u16;
        pb[ADPCM + 17] = acc.ps;
        pb[ADPCM + 18] = acc.y1 as u16;
        pb[ADPCM + 19] = acc.y2 as u16;
        if !running {
            pb[RUNNING] = 0;
        }
        pb[LPF + 4] = pb[LPF + 4].wrapping_add(loops);
        // Enveloppe de volume.
        for x in &mut s {
            *x = sat(*x as i64 * pb[ENV] as i16 as i64 >> 15);
            pb[ENV] = pb[ENV].wrapping_add(pb[ENV + 1]);
        }
        if pb[LPF] != 0 {
            let (a0, b0) = (pb[LPF + 2] as i64, pb[LPF + 3] as i16 as i64);
            let mut y = pb[LPF + 1] as i16 as i64;
            for x in &mut s {
                y = sat((a0 * *x as i64 + b0 * y) >> 15) as i64;
                *x = y as i32;
            }
            pb[LPF + 1] = y as u16;
        }
        // Place du volume et du dernier échantillon de chaque tampon.
        const VOL: [usize; 9] = [0, 2, 14, 4, 6, 16, 8, 10, 12];
        const DP: [usize; 9] = [0, 3, 6, 1, 4, 7, 2, 5, 8];
        let ctl = self.mix_ctl(pb[MIXER_CTL]);
        for k in 0..9 {
            let (on, ramp) = ctl[k];
            if !on {
                continue;
            }
            let v = MIXER + VOL[k];
            let d = if ramp { pb[v + 1] } else { 0 };
            for (i, x) in s.iter().enumerate() {
                let y = sat(*x as i64 * pb[v] as i64 >> 15);
                self.b[k][32 * ms + i] = self.b[k][32 * ms + i].wrapping_add(y);
                pb[v] = pb[v].wrapping_add(d);
                pb[DPOP + DP[k]] = y as u16;
            }
        }
    }
}
