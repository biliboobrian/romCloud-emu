//! Disques : CHD version 5 (codecs CD : cdlz, cdzl, cdfl, cdzs), BIN/CUE et listes M3U. Les secteurs sont lus à
//! la demande dans le fichier ; quelques blocs décompressés sont gardés.
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::codecs::{self, BitsMsb, ChdHuffman};

pub const SECTOR: usize = 2352;
pub(crate) const CHD_FRAME: usize = 2448;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Format {
    /// 2352 octets.
    Raw,
    /// 2336 octets (mode 2 sans synchronisation ni en-tête).
    Mode2,
    /// 2048 octets (mode 1).
    Mode1,
}

#[derive(Clone, Debug)]
pub struct Track {
    pub audio: bool,
    /// Premier secteur de l'index 0 et de l'index 1 (0 : 00:02:00).
    pub index0: i32,
    pub index1: i32,
    pub end: i32,
    /// Premier secteur présent dans le fichier, et sa place (secteurs pour un CHD, octets sinon).
    data_lba: i32,
    place: u64,
    file: usize,
    format: Format,
    /// Son gros-boutiste (CHD).
    swap: bool,
}

enum Source {
    Files(Vec<File>),
    Chd(Box<Chd>),
}

pub struct Disc {
    src: Source,
    pub tracks: Vec<Track>,
    pub lead_out: i32,
    cached: i32,
    sector: [u8; SECTOR],
}

pub(crate) struct Chd {
    core: std::sync::Arc<Blocks>,
    /// Taille des données, et leur empreinte SHA-1 (essais).
    pub(crate) logical: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) sha1: [u8; 20],
    pub(crate) hunk_bytes: usize,
    pub(crate) codecs: [u32; 4],
    /// Blocs décompressés gardés (numéro, contenu), le plus récent en dernier.
    cache: Vec<(usize, Vec<u8>)>,
    /// Blocs décompressés d'avance par d'autres fils (au premier besoin), et dernier bloc lu.
    ahead: Option<crate::chd::Ahead>,
    last: usize,
}

/// Ce qu'il faut pour décompresser un bloc, partagé entre les fils.
pub(crate) struct Blocks {
    file: File,
    pub(crate) hunk_bytes: usize,
    codecs: [u32; 4],
    map: Vec<(u8, u32, u64)>,
}

/// Lecture à une position donnée, sans toucher à celle du fichier (plusieurs fils à la fois).
pub(crate) fn read_at(f: &File, mut at: u64, mut out: &mut [u8]) -> Option<()> {
    while !out.is_empty() {
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, out, at);
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, out, at);
        match n {
            Ok(0) => return None,
            Ok(n) => {
                at += n as u64;
                out = &mut out[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(())
}

fn be32(d: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(d[i..i + 4].try_into().unwrap())
}
fn be64(d: &[u8], i: usize) -> u64 {
    u64::from_be_bytes(d[i..i + 8].try_into().unwrap())
}

impl Chd {
    /// Image de CD (trames de 2448 octets).
    pub(crate) fn open(path: &Path) -> Result<(Chd, Vec<String>), String> {
        let (c, m) = Self::open_any(path)?;
        if c.hunk_bytes % CHD_FRAME != 0 || c.logical > 1 << 32 {
            return Err("image CHD qui n'est pas un CD".into());
        }
        crate::chd::check_codecs(&c)?;
        Ok((c, m))
    }

    /// Image quelconque (CD ou DVD).
    pub(crate) fn open_any(path: &Path) -> Result<(Chd, Vec<String>), String> {
        let err = |e: std::io::Error| format!("{} : {e}", path.display());
        let mut file = File::open(path).map_err(err)?;
        let mut h = [0u8; 124];
        file.read_exact(&mut h).map_err(err)?;
        if &h[..8] != b"MComprHD" || be32(&h, 12) != 5 {
            return Err("image CHD absente ou pas de version 5".into());
        }
        let logical = be64(&h, 32);
        let map_at = be64(&h, 40);
        let meta_at = be64(&h, 48);
        let hunk_bytes = be32(&h, 56) as usize;
        let codecs: [u32; 4] = std::array::from_fn(|i| be32(&h, 16 + 4 * i));
        if hunk_bytes == 0 || hunk_bytes > 1 << 22 || logical > 1 << 34 || logical / hunk_bytes as u64 > 1 << 24 {
            return Err("image CHD de taille non gérée".into());
        }
        if h[104..124].iter().any(|&b| b != 0) {
            return Err("image CHD différentielle (parent) non gérée".into());
        }
        let count = logical.div_ceil(hunk_bytes as u64) as usize;
        let bad = || "plan de l'image CHD illisible".to_string();
        let mut map = Vec::with_capacity(count);
        file.seek(SeekFrom::Start(map_at)).map_err(err)?;
        if codecs[0] == 0 {
            let mut m = vec![0u8; count * 4];
            file.read_exact(&mut m).map_err(err)?;
            for i in 0..count {
                // Place nulle : bloc vide, absent du fichier.
                let at = be32(&m, i * 4) as u64 * hunk_bytes as u64;
                map.push((4, if at == 0 { 0 } else { hunk_bytes as u32 }, at));
            }
        } else {
            let mut mh = [0u8; 16];
            file.read_exact(&mut mh).map_err(err)?;
            let len = be32(&mh, 0) as usize;
            let mut at = be64(&mh, 2) & 0xFFFF_FFFF_FFFF;
            let (len_bits, self_bits, parent_bits) = (mh[12] as u32, mh[13] as u32, mh[14] as u32);
            if len > 1 << 26 || len_bits > 24 || self_bits > 32 || parent_bits > 32 {
                return Err(bad());
            }
            let mut m = vec![0u8; len];
            file.read_exact(&mut m).map_err(err)?;
            let mut b = BitsMsb::new(&m);
            let tree = ChdHuffman::import_rle(&mut b).ok_or_else(bad)?;
            let mut kinds = Vec::with_capacity(count);
            let (mut rep, mut last) = (0u32, 0u8);
            while kinds.len() < count {
                if rep > 0 {
                    rep -= 1;
                } else {
                    match tree.decode(&mut b) {
                        7 => rep = 2 + tree.decode(&mut b) as u32,
                        8 => {
                            rep = 2 + 16 + ((tree.decode(&mut b) as u32) << 4);
                            rep += tree.decode(&mut b) as u32;
                        }
                        v => last = v,
                    }
                }
                kinds.push(last);
            }
            let mut last_self = 0u64;
            for k in kinds {
                match k {
                    0..=3 => {
                        let n = b.read(len_bits);
                        b.read(16);
                        map.push((k, n, at));
                        at += n as u64;
                    }
                    4 => {
                        b.read(16);
                        map.push((4, hunk_bytes as u32, at));
                        at += hunk_bytes as u64;
                    }
                    5 => {
                        last_self = b.read(self_bits) as u64;
                        map.push((5, 0, last_self));
                    }
                    9 => map.push((5, 0, last_self)),
                    10 => {
                        last_self += 1;
                        map.push((5, 0, last_self));
                    }
                    _ => return Err(bad()),
                }
            }
            if b.overrun() {
                return Err(bad());
            }
        }
        let mut metas = Vec::new();
        let mut at = meta_at;
        while at != 0 && metas.len() < 200 {
            let mut mh = [0u8; 16];
            file.seek(SeekFrom::Start(at)).map_err(err)?;
            file.read_exact(&mut mh).map_err(err)?;
            let n = (be32(&mh, 4) & 0xFF_FFFF) as usize;
            if matches!(&mh[..3], b"CHT" | b"CHG") && n < 4096 {
                let mut d = vec![0u8; n];
                file.read_exact(&mut d).map_err(err)?;
                metas.push(String::from_utf8_lossy(&d).trim_end_matches('\0').to_string());
            }
            at = be64(&mh, 8);
        }
        let sha1 = h[64..84].try_into().unwrap();
        let core = std::sync::Arc::new(Blocks { file, hunk_bytes, codecs, map });
        Ok((Chd { core, logical, sha1, hunk_bytes, codecs, cache: Vec::new(), ahead: None, last: usize::MAX }, metas))
    }

    pub(crate) fn hunk(&mut self, n: usize) -> Option<&[u8]> {
        if !self.load(n) {
            let d = vec![0; self.hunk_bytes];
            self.keep(n, d);
        }
        self.cache.last().map(|c| &c.1[..])
    }

    /// Bloc `n`, ou None s'il est illisible (`hunk` le rend vide).
    pub(crate) fn hunk_checked(&mut self, n: usize) -> Option<&[u8]> {
        if !self.load(n) {
            return None;
        }
        self.cache.last().map(|c| &c.1[..])
    }

    fn keep(&mut self, n: usize, d: Vec<u8>) {
        if self.cache.len() >= 24 {
            self.cache.remove(0);
        }
        self.cache.push((n, d));
    }

    /// Bloc `n` mis en dernier dans la réserve ; faux s'il est illisible.
    fn load(&mut self, n: usize) -> bool {
        if let Some(i) = self.cache.iter().position(|c| c.0 == n) {
            let c = self.cache.remove(i);
            self.cache.push(c);
            return true;
        }
        // Lecture à la suite : les blocs suivants sont préparés pendant que le jeu emploie celui-ci.
        let follows = n == self.last.wrapping_add(1);
        self.last = n;
        if follows {
            self.prefetch(n + 1, (FOLLOW / self.hunk_bytes).max(2));
        }
        let d = match self.ahead.as_mut().and_then(|a| a.take(n)) {
            Some(d) => d,
            None => {
                let mut d = vec![0; self.hunk_bytes];
                self.core.decode(n, &mut d).map(|_| d)
            }
        };
        match d {
            Some(d) => {
                self.keep(n, d);
                true
            }
            None => false,
        }
    }

    /// Blocs `n` et suivants, bientôt lus : décompressés d'avance.
    pub(crate) fn prefetch(&mut self, n: usize, count: usize) {
        let end = (n + count).min(self.core.map.len());
        let want: Vec<usize> = (n..end).filter(|n| !self.cache.iter().any(|c| c.0 == *n)).collect();
        if !want.is_empty() {
            let core = &self.core;
            let new = || {
                let core = core.clone();
                crate::chd::Ahead::new(core.hunk_bytes, std::sync::Arc::new(move |n| {
                    let mut d = vec![0; core.hunk_bytes];
                    core.decode(n, &mut d).map(|_| d)
                }))
            };
            self.ahead.get_or_insert_with(new).ask(&want);
        }
    }

    /// Blocs par codec (0 à 3), sans compression (4), copies (5) (essais).
    #[cfg(test)]
    pub(crate) fn kinds(&self) -> [usize; 6] {
        let mut n = [0; 6];
        self.core.map.iter().for_each(|m| n[m.0 as usize] += 1);
        n
    }

}

/// Octets préparés d'avance quand les blocs sont lus à la suite.
const FOLLOW: usize = 128 << 10;

impl Blocks {
    pub(crate) fn decode(&self, n: usize, out: &mut [u8]) -> Option<()> {
        let mut e = *self.map.get(n)?;
        for _ in 0..8 {
            if e.0 != 5 {
                break;
            }
            e = *self.map.get(e.2 as usize)?;
        }
        let (kind, len, at) = e;
        if kind == 4 && len == 0 {
            out.fill(0);
            return Some(());
        }
        let mut src = vec![0u8; (len as usize).min(self.hunk_bytes * 2)];
        read_at(&self.file, at, &mut src)?;
        if kind == 4 {
            out.copy_from_slice(&src);
            return Some(());
        }
        let codec = *self.codecs.get(kind as usize)?;
        match &codec.to_be_bytes() {
            b"lzma" => return codecs::lzma(&src, out),
            b"zlib" => return codecs::inflate(&src, out),
            b"huff" => return codecs::huff(&src, out),
            b"flac" => return codecs::flac(&src, out),
            b"zstd" => return codecs::zstd(&src, out),
            _ => {}
        }
        let frames = out.len() / CHD_FRAME;
        let mut data = vec![0u8; frames * SECTOR];
        let mut ecc = &[][..];
        match &codec.to_be_bytes() {
            b"cdfl" => {
                codecs::flac_be(&src, &mut data)?;
            }
            c @ (b"cdlz" | b"cdzl" | b"cdzs") => {
                let eb = frames.div_ceil(8);
                let lb = if out.len() < 65536 { 2 } else { 3 };
                if src.len() < eb + lb {
                    return None;
                }
                let n = src[eb..eb + lb].iter().fold(0usize, |a, &b| a << 8 | b as usize);
                let body = src.get(eb + lb..eb + lb + n)?;
                match &c[..] {
                    b"cdlz" => codecs::lzma(body, &mut data)?,
                    b"cdzl" => codecs::inflate(body, &mut data)?,
                    _ => codecs::zstd(body, &mut data)?,
                }
                ecc = &src[..eb];
            }
            _ => return None,
        }
        for f in 0..frames {
            let d = &mut out[f * CHD_FRAME..][..CHD_FRAME];
            d[..SECTOR].copy_from_slice(&data[f * SECTOR..][..SECTOR]);
            d[SECTOR..].fill(0);
            // Synchronisation retirée à la compression (codes correcteurs aussi : jamais lus par les jeux).
            if ecc.get(f / 8).is_some_and(|b| b & (1 << (f % 8)) != 0) {
                d[..12].copy_from_slice(&[0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0]);
            }
        }
        Some(())
    }
}

pub(crate) fn field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    s.split_whitespace().find_map(|w| w.strip_prefix(key)?.strip_prefix(':'))
}

/// Disques d'un jeu : un seul, ou ceux d'une liste M3U.
pub fn list(path: &Path) -> Result<Vec<PathBuf>, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext != "m3u" {
        return Ok(vec![path.to_path_buf()]);
    }
    let text = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let v: Vec<PathBuf> = String::from_utf8_lossy(&text)
        .lines()
        .map(|l| l.trim().trim_start_matches('\u{feff}'))
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| dir.join(l))
        .collect();
    if v.is_empty() {
        return Err("liste M3U vide".into());
    }
    Ok(v)
}

impl Disc {
    pub fn open(path: &Path) -> Result<Disc, String> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let (src, tracks, lead_out) = match ext.as_str() {
            "chd" => Self::open_chd(path)?,
            "cue" => Self::open_cue(path)?,
            "bin" | "img" | "iso" => Self::open_bin(path)?,
            _ => return Err(format!("image de disque non gérée : {}", path.display())),
        };
        if tracks.is_empty() {
            return Err("disque sans piste".into());
        }
        Ok(Disc { src, tracks, lead_out, cached: i32::MIN, sector: [0; SECTOR] })
    }

    fn open_chd(path: &Path) -> Result<(Source, Vec<Track>, i32), String> {
        let (chd, metas) = Chd::open(path)?;
        let mut tracks = Vec::new();
        let (mut lba, mut place) = (0i32, 0u64);
        for m in &metas {
            let bad = || format!("piste de CHD illisible : {m}");
            let kind = field(m, "TYPE").ok_or_else(bad)?;
            let num = |k: &str| field(m, k).and_then(|v| v.parse::<i32>().ok()).unwrap_or(0).clamp(0, 1 << 20);
            let frames = num("FRAMES");
            let pregap = num("PREGAP");
            let stored = field(m, "PGTYPE").is_some_and(|p| p.starts_with('V'));
            let (format, audio) = match kind {
                "MODE1_RAW" | "MODE2_RAW" => (Format::Raw, false),
                "AUDIO" => (Format::Raw, true),
                "MODE2" | "MODE2_FORM_MIX" => (Format::Mode2, false),
                "MODE1" | "MODE2_FORM1" => (Format::Mode1, false),
                _ => return Err(format!("type de piste non géré : {kind}")),
            };
            let index0 = lba;
            // Intervalle de la première piste : secteurs avant 00:02:00, jamais comptés.
            let gap = if tracks.is_empty() && !stored { 0 } else { pregap };
            let data_lba = if stored { lba } else { lba + gap };
            let index1 = lba + gap;
            let end = data_lba + frames;
            tracks.push(Track { audio, index0, index1, end, data_lba, place, file: 0, format, swap: audio });
            lba = end + num("POSTGAP");
            place += frames.div_euclid(4) as u64 * 4 + if frames % 4 != 0 { 4 } else { 0 };
        }
        Ok((Source::Chd(Box::new(chd)), tracks, lba))
    }

    fn open_bin(path: &Path) -> Result<(Source, Vec<Track>, i32), String> {
        let f = File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        let (format, size) = if len % SECTOR as u64 == 0 { (Format::Raw, SECTOR) } else { (Format::Mode1, 2048) };
        let n = (len / size as u64) as i32;
        let t = Track { audio: false, index0: 0, index1: 0, end: n, data_lba: 0, place: 0, file: 0, format, swap: false };
        Ok((Source::Files(vec![f]), vec![t], n))
    }

    fn open_cue(path: &Path) -> Result<(Source, Vec<Track>, i32), String> {
        let text = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let text = String::from_utf8_lossy(&text).to_string();
        let dir = path.parent().unwrap_or(Path::new("."));
        let msf = |s: &str| -> Option<i32> {
            let mut p = s.split(':').map(|x| x.parse::<i32>().ok());
            Some((p.next()?? * 60 + p.next()??) * 75 + p.next()??)
        };
        let mut files = Vec::new();
        let mut sizes: Vec<u64> = Vec::new();
        // (fichier, format, son, index 0 et 1 dans le fichier, intervalle non stocké)
        let mut raw: Vec<(usize, Format, bool, Option<i32>, i32, i32)> = Vec::new();
        for line in text.lines() {
            let l = line.trim();
            let w: Vec<&str> = l.split_whitespace().collect();
            match w.first().map(|s| s.to_uppercase()).as_deref() {
                Some("FILE") => {
                    let name = match (l.find('"'), l.rfind('"')) {
                        (Some(a), Some(b)) if b > a => &l[a + 1..b],
                        _ => w.get(1).copied().unwrap_or(""),
                    };
                    let p = dir.join(name);
                    let f = File::open(&p).map_err(|e| format!("{} : {e}", p.display()))?;
                    sizes.push(f.metadata().map_err(|e| e.to_string())?.len());
                    files.push(f);
                }
                Some("TRACK") if w.len() >= 3 => {
                    let (f, a) = match w[2] {
                        "AUDIO" => (Format::Raw, true),
                        "MODE1/2352" | "MODE2/2352" => (Format::Raw, false),
                        "MODE2/2336" => (Format::Mode2, false),
                        "MODE1/2048" => (Format::Mode1, false),
                        k => return Err(format!("type de piste non géré : {k}")),
                    };
                    raw.push((files.len().checked_sub(1).ok_or("CUE sans fichier")?, f, a, None, 0, 0));
                }
                Some("INDEX") if w.len() >= 3 => {
                    if let (Some(t), Some(v)) = (raw.last_mut(), msf(w[2])) {
                        match w[1].parse() {
                            Ok(0) => t.3 = Some(v),
                            Ok(1) => t.4 = v,
                            _ => {}
                        }
                    }
                }
                Some("PREGAP") if w.len() >= 2 => {
                    if let (Some(t), Some(v)) = (raw.last_mut(), msf(w[1])) {
                        t.5 = v;
                    }
                }
                _ => {}
            }
        }
        let mut tracks: Vec<Track> = Vec::new();
        let mut lba = 0;
        for i in 0..raw.len() {
            let (file, format, audio, i0, i1, gap) = raw[i];
            let size = match format {
                Format::Raw => SECTOR,
                Format::Mode2 => 2336,
                Format::Mode1 => 2048,
            } as u64;
            let first = i0.unwrap_or(i1);
            let end = match raw.get(i + 1) {
                Some(n) if n.0 == file => n.3.unwrap_or(n.4),
                _ => (sizes[file] / size) as i32,
            };
            let index0 = lba;
            let data_lba = lba + if i == 0 { 0 } else { gap };
            let index1 = data_lba + (i1 - first);
            lba = data_lba + (end - first).max(0);
            tracks.push(Track { audio, index0, index1, end: lba, data_lba, place: first as u64 * size, file, format, swap: false });
        }
        Ok((Source::Files(files), tracks, lba))
    }

    /// Numéro (à partir de 0) de la piste qui contient le secteur.
    pub fn track_at(&self, lba: i32) -> usize {
        self.tracks.iter().rposition(|t| lba >= t.index0).unwrap_or(0)
    }

    /// Lecture qui commencera à `lba` (la tête se déplace) : préparée d'avance.
    pub fn coming(&mut self, lba: i32) {
        let t = &self.tracks[self.track_at(lba)];
        if lba < t.data_lba || lba >= t.end {
            return;
        }
        if let Source::Chd(c) = &mut self.src {
            let n = (t.place + (lba - t.data_lba) as u64) as usize / (c.hunk_bytes / CHD_FRAME);
            c.prefetch(n, (FOLLOW / c.hunk_bytes).max(2));
        }
    }

    /// Secteur de 2352 octets ; zéros hors du disque (ou dans un intervalle non stocké).
    pub fn read(&mut self, lba: i32) -> &[u8; SECTOR] {
        if self.cached == lba {
            return &self.sector;
        }
        self.cached = lba;
        let t = self.tracks[self.track_at(lba)].clone();
        let out = &mut self.sector;
        out.fill(0);
        if lba < t.data_lba || lba >= t.end {
            return out;
        }
        let n = (lba - t.data_lba) as u64;
        let (at, size) = match t.format {
            Format::Raw => (0, SECTOR),
            Format::Mode2 => (16, 2336),
            Format::Mode1 => (16, 2048),
        };
        match &mut self.src {
            Source::Chd(c) => {
                let per = c.hunk_bytes / CHD_FRAME;
                let f = (t.place + n) as usize;
                if let Some(h) = c.hunk(f / per) {
                    out[at..at + size].copy_from_slice(&h[f % per * CHD_FRAME..][..size]);
                }
            }
            Source::Files(files) => {
                let f = &mut files[t.file];
                if f.seek(SeekFrom::Start(t.place + n * size as u64)).is_ok() {
                    let _ = f.read_exact(&mut out[at..at + size]);
                }
            }
        }
        if t.swap {
            for p in out.chunks_exact_mut(2) {
                p.swap(0, 1);
            }
        }
        if at != 0 {
            out[1..11].fill(255);
            out[12..15].copy_from_slice(&bcd_msf(lba + 150));
            out[15] = if t.format == Format::Mode1 { 1 } else { 2 };
        }
        out
    }

    /// Région d'après la licence (secteur 4) : 'J', 'A', 'E', ou ' ' si ce n'est pas un disque de jeu.
    pub fn region(&mut self) -> char {
        if self.tracks[0].audio {
            return ' ';
        }
        let s = String::from_utf8_lossy(&self.read(4)[24..24 + 128]).to_string();
        match s {
            s if s.contains("Euro") => 'E',
            s if s.contains("Amer") => 'A',
            s if s.contains("Inc.") => 'J',
            _ => ' ',
        }
    }

    /// Empreinte du disque (premiers secteurs et plan), pour le cache de code.
    pub fn fingerprint(&mut self) -> u64 {
        let mut d = Vec::new();
        for i in 16..24 {
            d.extend_from_slice(&self.read(i)[..]);
        }
        for t in &self.tracks {
            d.extend_from_slice(&t.end.to_le_bytes());
        }
        crate::jit::hash(&d)
    }
}

pub fn bcd(v: i32) -> u8 {
    (v / 10 * 16 + v % 10) as u8
}
pub fn unbcd(v: u8) -> i32 {
    (v >> 4) as i32 * 10 + (v & 15) as i32
}
pub fn bcd_msf(frames: i32) -> [u8; 3] {
    let f = frames.max(0);
    [bcd(f / 4500 % 100), bcd(f / 75 % 60), bcd(f % 75)]
}
