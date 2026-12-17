//! Disques GD-ROM : GDI, CUE, CHD, et ces images dans un zip (déballé au fil de l'eau dans le dossier du jeu).
//! Les secteurs sont lus dans les fichiers à la demande. Adresses en FAD (secteur 0 = FAD 150).
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::psx::disc::{field, Chd, CHD_FRAME};

pub const SECTOR: usize = 2352;
/// Premier FAD de la zone haute densité.
pub const HIGH: i32 = 45150;

#[derive(Clone, Debug)]
pub struct Track {
    pub audio: bool,
    pub fad: i32,
    /// FAD qui suit le dernier secteur présent.
    pub end: i32,
    file: usize,
    /// Place du premier secteur (octets, ou trames d'un CHD).
    place: u64,
    size: usize,
    swap: bool,
}

enum Source {
    Files(Vec<File>),
    Chd(Box<Chd>),
    Empty,
}

pub struct Disc {
    src: Source,
    pub tracks: Vec<Track>,
    /// GD-ROM (deux zones), ou CD.
    pub gd: bool,
    pub leadout: i32,
}

fn msf(s: &str) -> Option<i32> {
    let mut p = s.split(':').map(|x| x.parse::<i32>().ok());
    Some((p.next()?? * 60 + p.next()??) * 75 + p.next()??)
}

impl Disc {
    pub fn empty() -> Disc {
        Disc { src: Source::Empty, tracks: Vec::new(), gd: false, leadout: 0 }
    }

    pub fn open(path: &Path) -> Result<Disc, String> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut d = match ext.as_str() {
            "gdi" => Self::open_gdi(path)?,
            "cue" => Self::open_cue(path)?,
            "chd" => Self::open_chd(path)?,
            _ => return Err(format!("image de disque non gérée : {}", path.display())),
        };
        if d.tracks.is_empty() {
            return Err("disque sans piste".into());
        }
        d.gd = d.tracks.len() >= 3 && d.tracks[2..].iter().any(|t| t.fad >= HIGH);
        d.leadout = if d.gd { 549_300 } else { d.tracks.iter().map(|t| t.end).max().unwrap_or(0) };
        Ok(d)
    }

    fn open_gdi(path: &Path) -> Result<Disc, String> {
        let text = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let text = String::from_utf8_lossy(&text).to_string();
        let dir = path.parent().unwrap_or(Path::new("."));
        let (mut files, mut tracks) = (Vec::new(), Vec::new());
        for line in text.lines().skip(1) {
            // numéro lba type taille "nom" décalage
            let (before, name, after) = match (line.find('"'), line.rfind('"')) {
                (Some(a), Some(b)) if b > a => (&line[..a], line[a + 1..b].to_string(), &line[b + 1..]),
                _ => {
                    let w: Vec<&str> = line.split_whitespace().collect();
                    if w.len() < 6 {
                        continue;
                    }
                    let p = line.find(w[4]).unwrap_or(0);
                    (&line[..p], w[4].to_string(), &line[p + w[4].len()..])
                }
            };
            let n: Vec<i64> = before.split_whitespace().filter_map(|w| w.parse().ok()).collect();
            let off: u64 = after.trim().parse().unwrap_or(0);
            if n.len() < 4 || !matches!(n[3], 2048 | 2336 | 2352) {
                return Err(format!("ligne GDI illisible : {line}"));
            }
            let f = open_near(dir, &name)?;
            let len = f.metadata().map_err(|e| e.to_string())?.len().saturating_sub(off);
            let fad = n[1] as i32 + 150;
            tracks.push(Track { audio: n[2] == 0, fad, end: fad + (len / n[3] as u64) as i32, file: files.len(), place: off, size: n[3] as usize, swap: false });
            files.push(f);
        }
        Ok(Disc { src: Source::Files(files), tracks, gd: false, leadout: 0 })
    }

    fn open_cue(path: &Path) -> Result<Disc, String> {
        let text = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let text = String::from_utf8_lossy(&text).to_string();
        let dir = path.parent().unwrap_or(Path::new("."));
        let mut files: Vec<File> = Vec::new();
        // (fichier, son, taille, index 0, index 1, zone haute densité)
        let mut raw: Vec<(usize, bool, usize, Option<i32>, i32, bool)> = Vec::new();
        let mut high = false;
        for line in text.lines() {
            let l = line.trim();
            let up = l.to_uppercase();
            let w: Vec<&str> = l.split_whitespace().collect();
            if up.starts_with("REM") && up.contains("HIGH-DENSITY") {
                high = true;
            } else if up.starts_with("REM") && up.contains("SINGLE-DENSITY") {
                high = false;
            } else if up.starts_with("FILE") {
                let name = match (l.find('"'), l.rfind('"')) {
                    (Some(a), Some(b)) if b > a => &l[a + 1..b],
                    _ => w.get(1).copied().unwrap_or(""),
                };
                files.push(open_near(dir, name)?);
            } else if up.starts_with("TRACK") && w.len() >= 3 {
                let (audio, size) = match w[2].to_uppercase().as_str() {
                    "AUDIO" => (true, 2352),
                    "MODE1/2352" | "MODE2/2352" => (false, 2352),
                    "MODE1/2048" => (false, 2048),
                    "MODE2/2336" => (false, 2336),
                    k => return Err(format!("type de piste non géré : {k}")),
                };
                raw.push((files.len().checked_sub(1).ok_or("CUE sans fichier")?, audio, size, None, 0, high));
            } else if up.starts_with("INDEX") && w.len() >= 3 {
                if let (Some(t), Some(v)) = (raw.last_mut(), msf(w[2])) {
                    match w[1].parse() {
                        Ok(0) => t.3 = Some(v),
                        Ok(1) => t.4 = v,
                        _ => {}
                    }
                }
            }
        }
        let mut tracks = Vec::new();
        let mut at = 150;
        let mut was_high = false;
        for i in 0..raw.len() {
            let (file, audio, size, i0, i1, hi) = raw[i];
            if hi && !was_high {
                at = HIGH;
                was_high = true;
            }
            let len = files[file].metadata().map_err(|e| e.to_string())?.len();
            let first = if i > 0 && raw[i - 1].0 == file { i0.unwrap_or(i1) } else { 0 };
            let end = match raw.get(i + 1) {
                Some(n) if n.0 == file => n.3.unwrap_or(n.4),
                _ => (len / size as u64) as i32,
            };
            let fad = at + (i1 - first);
            tracks.push(Track { audio, fad, end: at + end - first, file, place: i1 as u64 * size as u64, size, swap: false });
            at += end - first;
        }
        Ok(Disc { src: Source::Files(files), tracks, gd: false, leadout: 0 })
    }

    fn open_chd(path: &Path) -> Result<Disc, String> {
        let (chd, metas) = Chd::open(path)?;
        let mut tracks = Vec::new();
        let (mut fad, mut place) = (150i32, 0u64);
        for m in &metas {
            let num = |k: &str| field(m, k).and_then(|v| v.parse::<i32>().ok()).unwrap_or(0).clamp(0, 1 << 20);
            let kind = field(m, "TYPE").unwrap_or("");
            let (audio, size) = match kind {
                "AUDIO" => (true, 2352),
                "MODE1_RAW" | "MODE2_RAW" => (false, 2352),
                "MODE1" | "MODE2_FORM1" => (false, 2048),
                "MODE2" | "MODE2_FORM_MIX" => (false, 2336),
                _ => return Err(format!("type de piste non géré : {kind}")),
            };
            let (frames, pad) = (num("FRAMES"), num("PAD"));
            // Intervalle stocké avec la piste : le début réel est après lui.
            let pre = if field(m, "PGTYPE").is_some_and(|p| p.starts_with('V')) { num("PREGAP") } else { 0 };
            tracks.push(Track { audio, fad: fad + pre, end: fad + frames - pad, file: 0, place: place + pre as u64, size, swap: audio });
            fad += frames;
            place += ((frames - pad) as u64).div_ceil(4) * 4;
        }
        Ok(Disc { src: Source::Chd(Box::new(chd)), tracks, gd: false, leadout: 0 })
    }

    pub fn track_at(&self, fad: i32) -> usize {
        self.tracks.iter().rposition(|t| fad >= t.fad).unwrap_or(0)
    }

    /// Lecture de `n` secteurs demandée (la tête se déplace) : préparée d'avance.
    pub fn coming(&mut self, fad: i32, n: u32) {
        let Some(t) = self.tracks.get(self.track_at(fad)).filter(|t| fad >= t.fad && fad < t.end) else { return };
        if let Source::Chd(c) = &mut self.src {
            let per = (c.hunk_bytes / CHD_FRAME) as u64;
            let (a, b) = (t.place + (fad - t.fad) as u64, t.place + (fad - t.fad) as u64 + n.clamp(1, (t.end - fad) as u32) as u64 - 1);
            c.prefetch((a / per) as usize, ((b / per - a / per + 1) as usize).min(crate::chd::READY / 2 / c.hunk_bytes));
        }
    }

    /// Secteur de 2352 octets ; rend faux hors des pistes (zéros).
    pub fn read(&mut self, fad: i32, out: &mut [u8; SECTOR]) -> bool {
        out.fill(0);
        let Some(t) = self.tracks.get(self.track_at(fad)).cloned() else { return false };
        if fad < t.fad || fad >= t.end {
            return false;
        }
        let n = (fad - t.fad) as u64;
        let at = match t.size {
            2352 => 0,
            _ => 16,
        };
        let ok = match &mut self.src {
            Source::Empty => false,
            Source::Files(f) => {
                let f = &mut f[t.file];
                f.seek(SeekFrom::Start(t.place + n * t.size as u64)).is_ok() && f.read_exact(&mut out[at..at + t.size]).is_ok()
            }
            Source::Chd(c) => {
                let per = c.hunk_bytes / CHD_FRAME;
                let f = (t.place + n) as usize;
                match c.hunk(f / per) {
                    Some(h) => {
                        out[at..at + t.size].copy_from_slice(&h[f % per * CHD_FRAME..][..t.size]);
                        true
                    }
                    None => false,
                }
            }
        };
        if t.swap {
            for p in out.chunks_exact_mut(2) {
                p.swap(0, 1);
            }
        }
        if at != 0 {
            out[1..11].fill(255);
            let b = |v: i32| (v / 10 * 16 + v % 10) as u8;
            (out[12], out[13], out[14]) = (b(fad / 4500 % 100), b(fad / 75 % 60), b(fad % 75));
            out[15] = if t.size == 2048 { 1 } else { 2 };
        }
        ok
    }

    /// Données d'un secteur (2048 octets).
    pub fn data(&mut self, fad: i32) -> [u8; 2048] {
        let mut s = [0; SECTOR];
        self.read(fad, &mut s);
        let at = if s[15] == 2 { 24 } else { 16 };
        s[at..at + 2048].try_into().unwrap()
    }

    /// FAD de la piste de données qui porte le jeu (IP.BIN).
    pub fn boot_fad(&self) -> Option<i32> {
        if self.gd {
            return self.tracks.iter().find(|t| t.fad >= HIGH && !t.audio).map(|t| t.fad);
        }
        self.tracks.iter().rev().find(|t| !t.audio).map(|t| t.fad)
    }
    /// En-tête du disque (256 premiers octets d'IP.BIN).
    pub fn header(&mut self) -> Option<Vec<u8>> {
        let f = self.boot_fad()?;
        let d = self.data(f);
        d.starts_with(b"SEGA SEGAKATANA").then(|| d[..256].to_vec())
    }
}

fn open_near(dir: &Path, name: &str) -> Result<File, String> {
    let p = dir.join(name);
    File::open(&p).map_err(|e| format!("{} : {e}", p.display()))
}

// --- Zip ---

/// Entrées d'une archive zip : (nom, méthode, taille compressée, taille, position de l'en-tête local).
pub fn zip_entries(f: &mut File) -> Result<Vec<(String, u16, u64, u64, u64)>, String> {
    let io = |e: std::io::Error| e.to_string();
    let len = f.metadata().map_err(io)?.len();
    let tail = len.min(66_000);
    f.seek(SeekFrom::Start(len - tail)).map_err(io)?;
    let mut t = vec![0; tail as usize];
    f.read_exact(&mut t).map_err(io)?;
    let e = t.windows(4).rposition(|w| w == b"PK\x05\x06").ok_or("ce n'est pas une archive zip")?;
    let u16_at = |d: &[u8], i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
    let u32_at = |d: &[u8], i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
    if e + 22 > t.len() {
        return Err("archive zip abîmée".into());
    }
    let (n, size, at) = (u16_at(&t, e + 10), u32_at(&t, e + 12), u32_at(&t, e + 16));
    if at == u32::MAX {
        return Err("archive zip64 non gérée".into());
    }
    f.seek(SeekFrom::Start(at as u64)).map_err(io)?;
    let mut d = vec![0; size as usize];
    f.read_exact(&mut d).map_err(io)?;
    let mut out = Vec::new();
    let mut p = 0;
    for _ in 0..n {
        if p + 46 > d.len() || &d[p..p + 4] != b"PK\x01\x02" {
            break;
        }
        let (nl, xl, cl) = (u16_at(&d, p + 28) as usize, u16_at(&d, p + 30) as usize, u16_at(&d, p + 32) as usize);
        if p + 46 + nl > d.len() {
            break;
        }
        let name = String::from_utf8_lossy(&d[p + 46..p + 46 + nl]).to_string();
        out.push((name, u16_at(&d, p + 10), u32_at(&d, p + 20) as u64, u32_at(&d, p + 24) as u64, u32_at(&d, p + 42) as u64));
        p += 46 + nl + xl + cl;
    }
    Ok(out)
}

/// Zip qui contient un GDI (ou un CUE) ?
pub fn zip_disc(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let e = zip_entries(&mut f).ok()?;
    let find = |x: &str| e.iter().find(|e| e.0.to_lowercase().ends_with(x)).map(|e| e.0.clone());
    find(".gdi").or_else(|| find(".cue")).or_else(|| find(".chd"))
}

/// Déballe l'archive dans `dir` (ce qui n'y est pas déjà) ; rend le chemin de l'image.
pub fn unpack(path: &Path, dir: &Path) -> Result<PathBuf, String> {
    let main = zip_disc(path).ok_or("pas d'image de disque dans l'archive")?;
    let io = |e: std::io::Error| e.to_string();
    let mut f = File::open(path).map_err(io)?;
    let entries = zip_entries(&mut f)?;
    std::fs::create_dir_all(dir).map_err(io)?;
    let base = |n: &str| n.rsplit(['/', '\\']).next().unwrap_or("").to_string();
    for (name, method, csize, size, at) in entries {
        let name = base(&name);
        if name.is_empty() || name == ".." {
            continue;
        }
        let out = dir.join(&name);
        if out.metadata().is_ok_and(|m| m.len() == size) {
            continue;
        }
        let tmp = dir.join(format!("{name}.part"));
        let mut h = [0u8; 30];
        f.seek(SeekFrom::Start(at)).map_err(io)?;
        f.read_exact(&mut h).map_err(io)?;
        let skip = u16::from_le_bytes([h[26], h[27]]) as u64 + u16::from_le_bytes([h[28], h[29]]) as u64;
        f.seek(SeekFrom::Start(at + 30 + skip)).map_err(io)?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, File::create(&tmp).map_err(io)?);
        match method {
            0 => {
                std::io::copy(&mut (&mut f).take(csize), &mut w).map_err(io)?;
            }
            8 => Inflate::new(&mut f, csize).run(&mut w, size).map_err(|e| format!("{name} : {e}"))?,
            m => return Err(format!("{name} : compression zip {m} non gérée")),
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(&tmp, &out).map_err(io)?;
    }
    Ok(dir.join(base(&main)))
}

/// Décompression « deflate » au fil de l'eau (fenêtre de 32 Ko).
struct Inflate<'a> {
    src: &'a mut File,
    left: u64,
    buf: Vec<u8>,
    pos: usize,
    bits: u64,
    n: u32,
}

struct Huff {
    /// (symbole, longueur) pour chaque préfixe de 15 bits inversés.
    table: Vec<(u16, u8)>,
}
impl Huff {
    fn new(lens: &[u8]) -> Huff {
        let mut count = [0u32; 16];
        lens.iter().for_each(|&l| count[l as usize] += 1);
        count[0] = 0;
        let mut next = [0u32; 16];
        let mut c = 0;
        for i in 1..16 {
            c = (c + count[i - 1]) << 1;
            next[i] = c;
        }
        let mut table = vec![(0u16, 0u8); 1 << 15];
        for (s, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let code = next[l as usize];
            next[l as usize] += 1;
            let r = (code.reverse_bits() >> (32 - l as u32)) as usize;
            let mut i = r;
            while i < 1 << 15 {
                table[i] = (s as u16, l);
                i += 1 << l;
            }
        }
        Huff { table }
    }
}

impl Inflate<'_> {
    fn new(src: &mut File, left: u64) -> Inflate<'_> {
        Inflate { src, left, buf: Vec::new(), pos: 0, bits: 0, n: 0 }
    }
    fn byte(&mut self) -> Result<u8, String> {
        if self.pos == self.buf.len() {
            let n = self.left.min(1 << 18) as usize;
            if n == 0 {
                // Quelques bits de marge après la fin.
                return Ok(0);
            }
            self.buf.resize(n, 0);
            self.src.read_exact(&mut self.buf).map_err(|e| e.to_string())?;
            self.left -= n as u64;
            self.pos = 0;
        }
        self.pos += 1;
        Ok(self.buf[self.pos - 1])
    }
    fn fill(&mut self) -> Result<(), String> {
        while self.n <= 48 {
            self.bits |= (self.byte()? as u64) << self.n;
            self.n += 8;
        }
        Ok(())
    }
    fn get(&mut self, k: u32) -> Result<u32, String> {
        self.fill()?;
        let v = (self.bits & ((1 << k) - 1)) as u32;
        self.bits >>= k;
        self.n -= k;
        Ok(v)
    }
    fn sym(&mut self, h: &Huff) -> Result<u16, String> {
        self.fill()?;
        let (s, l) = h.table[(self.bits & 0x7FFF) as usize];
        if l == 0 {
            return Err("données compressées abîmées".into());
        }
        self.bits >>= l;
        self.n -= l as u32;
        Ok(s)
    }
    fn run(mut self, w: &mut impl Write, size: u64) -> Result<(), String> {
        const LB: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
        const LX: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
        const DB: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
        let io = |e: std::io::Error| e.to_string();
        let mut win: Vec<u8> = Vec::with_capacity(1 << 20);
        let mut total = 0u64;
        loop {
            let last = self.get(1)? != 0;
            match self.get(2)? {
                0 => {
                    let k = self.n % 8;
                    self.get(k)?;
                    let n = self.get(16)?;
                    self.get(16)?;
                    for _ in 0..n {
                        let b = self.get(8)? as u8;
                        win.push(b);
                    }
                }
                t @ (1 | 2) => {
                    let (lit, dist) = if t == 1 {
                        let l: Vec<u8> = (0..288).map(|i| if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 }).collect();
                        (Huff::new(&l), Huff::new(&[5; 30]))
                    } else {
                        let (hl, hd, hc) = (self.get(5)? as usize + 257, self.get(5)? as usize + 1, self.get(4)? as usize + 4);
                        let mut cl = [0u8; 19];
                        for &i in [16usize, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15].iter().take(hc) {
                            cl[i] = self.get(3)? as u8;
                        }
                        let h = Huff::new(&cl);
                        let mut l: Vec<u8> = Vec::new();
                        while l.len() < hl + hd {
                            match self.sym(&h)? {
                                16 => {
                                    let v = *l.last().ok_or("données compressées abîmées")?;
                                    let k = 3 + self.get(2)?;
                                    (0..k).for_each(|_| l.push(v));
                                }
                                17 => (0..3 + self.get(3)?).for_each(|_| l.push(0)),
                                18 => (0..11 + self.get(7)?).for_each(|_| l.push(0)),
                                s => l.push(s as u8),
                            }
                        }
                        l.truncate(hl + hd);
                        (Huff::new(&l[..hl]), Huff::new(&l[hl..]))
                    };
                    loop {
                        let s = self.sym(&lit)? as usize;
                        if s < 256 {
                            win.push(s as u8);
                        } else if s == 256 {
                            break;
                        } else {
                            let k = s - 257;
                            if k >= 29 {
                                return Err("données compressées abîmées".into());
                            }
                            let n = LB[k] as usize + self.get(LX[k] as u32)? as usize;
                            let d = self.sym(&dist)? as usize;
                            if d >= 30 {
                                return Err("données compressées abîmées".into());
                            }
                            let dx = if d < 4 { 0 } else { (d as u32 - 2) / 2 };
                            let d = DB[d] as usize + self.get(dx)? as usize;
                            if d > win.len() {
                                return Err("données compressées abîmées".into());
                            }
                            for _ in 0..n {
                                win.push(win[win.len() - d]);
                            }
                        }
                        if win.len() > 1 << 20 {
                            let k = win.len() - 32768;
                            w.write_all(&win[..k]).map_err(io)?;
                            total += k as u64;
                            win.drain(..k);
                        }
                    }
                }
                _ => return Err("données compressées abîmées".into()),
            }
            if last {
                break;
            }
        }
        w.write_all(&win).map_err(io)?;
        total += win.len() as u64;
        if total != size {
            return Err(format!("{total} octets au lieu de {size}"));
        }
        Ok(())
    }
}
