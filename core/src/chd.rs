//! Image de disque lue comme un fichier de secteurs de 2048 octets à la suite : fichier simple, ou CHD version 5
//! (DVD, ou première piste d'un CD à données). Commune aux consoles à disque ; les CD à pistes (PlayStation, Saturn,
//! Dreamcast) lisent leurs secteurs bruts par `psx::disc::Chd`.
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::Path;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

use crate::psx::disc::{field, Chd, CHD_FRAME};

const SECTOR: u64 = 2048;

/// Codecs lus (`codecs.rs` de la PlayStation).
const CODECS: [&[u8; 4]; 9] = [b"lzma", b"zlib", b"huff", b"flac", b"zstd", b"cdlz", b"cdzl", b"cdfl", b"cdzs"];

/// Premier codec de l'image qui n'est pas lu.
pub(crate) fn check_codecs(c: &Chd) -> std::result::Result<(), String> {
    match c.codecs.iter().map(|c| c.to_be_bytes()).find(|c| *c != [0; 4] && !CODECS.contains(&c)) {
        Some(c) => Err(format!("codec CHD non géré : {}", String::from_utf8_lossy(&c))),
        None => Ok(()),
    }
}

/// Décompression d'avance : LZMA demande ~3 ms par 100 Ko sur un téléphone, et les jeux lisent des fichiers
/// entiers (Ridge Racer 2 : arrêts de 110 ms quand le fil principal décompressait seul).
pub(crate) struct Ahead {
    s: Arc<(Mutex<Queue>, Condvar, Condvar)>,
}

enum Slot {
    Queued,
    Busy,
    Ready(Option<Vec<u8>>),
}

#[derive(Default)]
struct Queue {
    slots: HashMap<usize, Slot>,
    todo: VecDeque<usize>,
    /// Blocs prêts pas encore lus, du plus ancien au plus récent.
    ready: VecDeque<usize>,
    stop: bool,
}

/// Octets prêts gardés au plus.
pub(crate) const READY: usize = 16 << 20;

impl Ahead {
    /// `decode` : contenu d'un bloc (None : illisible) ; `size` : ses octets.
    pub(crate) fn new(size: usize, decode: Arc<dyn Fn(usize) -> Option<Vec<u8>> + Send + Sync>) -> Ahead {
        let s = Arc::new((Mutex::new(Queue::default()), Condvar::new(), Condvar::new()));
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 3);
        for _ in 0..n {
            let (s, decode) = (s.clone(), decode.clone());
            let _ = std::thread::Builder::new().name("disque".into()).spawn(move || Self::work(&s, size, &*decode));
        }
        Ahead { s }
    }

    fn work(s: &(Mutex<Queue>, Condvar, Condvar), size: usize, decode: &dyn Fn(usize) -> Option<Vec<u8>>) {
        let mut g = s.0.lock().unwrap();
        while !g.stop {
            let Some(n) = g.todo.pop_front() else {
                g = s.1.wait(g).unwrap();
                continue;
            };
            // (Lu entre-temps par le fil principal : plus rien à faire.)
            if !matches!(g.slots.get(&n), Some(Slot::Queued)) {
                continue;
            }
            g.slots.insert(n, Slot::Busy);
            drop(g);
            let d = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(n)));
            g = s.0.lock().unwrap();
            g.slots.insert(n, Slot::Ready(d.unwrap_or(None)));
            g.ready.push_back(n);
            while g.ready.len() * size > READY {
                let old = g.ready.pop_front().unwrap();
                g.slots.remove(&old);
            }
            s.2.notify_all();
        }
    }

    pub(crate) fn ask(&mut self, want: &[usize]) {
        let mut g = self.s.0.lock().unwrap();
        for &n in want {
            if !g.slots.contains_key(&n) {
                g.slots.insert(n, Slot::Queued);
                g.todo.push_back(n);
                self.s.1.notify_one();
            }
        }
    }

    /// Bloc préparé (attendu s'il est en cours ; Some(None) : illisible) ; None : à faire par l'appelant.
    pub(crate) fn take(&mut self, n: usize) -> Option<Option<Vec<u8>>> {
        let mut g = self.s.0.lock().unwrap();
        while let Some(Slot::Busy) = g.slots.get(&n) {
            g = self.s.2.wait(g).unwrap();
        }
        match g.slots.remove(&n)? {
            Slot::Ready(d) => {
                g.ready.retain(|&r| r != n);
                Some(d)
            }
            _ => None,
        }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.s.0.lock().unwrap().stop = true;
        self.s.1.notify_all();
    }
}

pub(crate) enum DiscFile {
    Plain(File),
    /// Image, place des 2048 octets utiles dans une trame de CD (None : données à la suite), taille, position.
    Chd { chd: Box<Chd>, start: Option<u64>, size: u64, pos: u64 },
}

impl DiscFile {
    pub fn open(path: &Path) -> std::result::Result<DiscFile, String> {
        let err = |e: Error| format!("{} : {e}", path.display());
        let mut f = File::open(path).map_err(err)?;
        let mut h = [0u8; 8];
        let mut n = 0;
        while n < 8 {
            match f.read(&mut h[n..]).map_err(err)? {
                0 => break,
                k => n += k,
            }
        }
        if &h != b"MComprHD" {
            f.seek(SeekFrom::Start(0)).map_err(err)?;
            return Ok(DiscFile::Plain(f));
        }
        let (chd, metas) = Chd::open_any(path)?;
        check_codecs(&chd)?;
        let track = metas.iter().find(|m| field(m, "TYPE").is_some());
        let start = match track.and_then(|m| field(m, "TYPE")) {
            None => None,
            Some("MODE1" | "MODE2_FORM1") => Some(0),
            Some("MODE1_RAW") => Some(16),
            Some("MODE2_RAW") => Some(24),
            Some("MODE2" | "MODE2_FORM_MIX") => Some(8),
            Some(k) => return Err(format!("type de piste non géré : {k}")),
        };
        let size = match start {
            None => chd.logical,
            Some(_) => {
                let frames = track.and_then(|m| field(m, "FRAMES")).and_then(|v| v.parse().ok()).unwrap_or(0u64);
                frames.min(chd.logical / CHD_FRAME as u64) * SECTOR
            }
        };
        Ok(DiscFile::Chd { chd: Box::new(chd), start, size, pos: 0 })
    }

    /// Octets [at, at + len) bientôt lus : décompressés d'avance.
    pub fn prefetch(&mut self, at: u64, len: u64) {
        let DiscFile::Chd { chd, start, size, .. } = self else { return };
        let end = (at + len).min(*size);
        if at >= end {
            return;
        }
        let place = |p: u64| if start.is_some() { p / SECTOR * CHD_FRAME as u64 } else { p };
        let hunk = chd.hunk_bytes as u64;
        let (a, b) = (place(at) / hunk, place(end - 1) / hunk);
        chd.prefetch(a as usize, ((b - a + 1) as usize).min(READY / 2 / chd.hunk_bytes));
    }

    pub fn size(&self) -> u64 {
        match self {
            DiscFile::Plain(f) => f.metadata().map_or(0, |m| m.len()),
            DiscFile::Chd { size, .. } => *size,
        }
    }
}

impl Read for DiscFile {
    fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        let (chd, start, size, pos) = match self {
            DiscFile::Plain(f) => return f.read(out),
            DiscFile::Chd { chd, start, size, pos } => (chd, *start, *size, pos),
        };
        let hunk = chd.hunk_bytes as u64;
        // Position dans les données de l'image, et octets qui s'y suivent.
        let (at, run) = match start {
            None => (*pos, hunk - *pos % hunk),
            Some(s) => (*pos / SECTOR * CHD_FRAME as u64 + s + *pos % SECTOR, SECTOR - *pos % SECTOR),
        };
        let n = run.min(size.saturating_sub(*pos)).min(out.len() as u64) as usize;
        if n == 0 {
            return Ok(0);
        }
        let o = (at % hunk) as usize;
        let h = chd.hunk_checked((at / hunk) as usize).ok_or_else(|| Error::new(ErrorKind::InvalidData, "bloc de CHD illisible"))?;
        out[..n].copy_from_slice(h.get(o..o + n).ok_or(ErrorKind::UnexpectedEof)?);
        *pos += n as u64;
        Ok(n)
    }
}

impl Seek for DiscFile {
    fn seek(&mut self, to: SeekFrom) -> Result<u64> {
        match self {
            DiscFile::Plain(f) => f.seek(to),
            DiscFile::Chd { size, pos, .. } => {
                let p = match to {
                    SeekFrom::Start(p) => Some(p),
                    SeekFrom::Current(d) => pos.checked_add_signed(d),
                    SeekFrom::End(d) => size.checked_add_signed(d),
                };
                *pos = p.ok_or(ErrorKind::InvalidInput)?;
                Ok(*pos)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SHA-1 (essais).
    struct Sha1 {
        h: [u32; 5],
        buf: Vec<u8>,
        n: u64,
    }
    impl Sha1 {
        fn new() -> Sha1 {
            Sha1 { h: [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0], buf: Vec::new(), n: 0 }
        }
        fn add(&mut self, d: &[u8]) {
            self.n += d.len() as u64;
            self.buf.extend_from_slice(d);
            let k = self.buf.len() / 64 * 64;
            for b in self.buf[..k].chunks_exact(64) {
                let mut w = [0u32; 80];
                for i in 0..16 {
                    w[i] = u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
                }
                for i in 16..80 {
                    w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
                }
                let [mut a, mut b, mut c, mut d, mut e] = self.h;
                for (i, w) in w.iter().enumerate() {
                    let (f, k) = match i / 20 {
                        0 => (b & c | !b & d, 0x5A827999),
                        1 => (b ^ c ^ d, 0x6ED9EBA1),
                        2 => (b & c | b & d | c & d, 0x8F1BBCDC),
                        _ => (b ^ c ^ d, 0xCA62C1D6u32),
                    };
                    let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
                    (a, b, c, d, e) = (t, a, b.rotate_left(30), c, d);
                }
                for (h, v) in self.h.iter_mut().zip([a, b, c, d, e]) {
                    *h = h.wrapping_add(v);
                }
            }
            self.buf.drain(..k);
        }
        fn end(mut self) -> [u8; 20] {
            let bits = self.n * 8;
            let mut p = vec![0x80];
            while (self.buf.len() + p.len()) % 64 != 56 {
                p.push(0);
            }
            p.extend(bits.to_be_bytes());
            self.add(&p);
            let mut o = [0; 20];
            for (o, h) in o.chunks_exact_mut(4).zip(self.h) {
                o.copy_from_slice(&h.to_be_bytes());
            }
            o
        }
    }

    #[test]
    fn empreinte() {
        let mut s = Sha1::new();
        s.add(b"abc");
        assert_eq!(s.end()[..4], [0xA9, 0x99, 0x3E, 0x36]);
    }

    /// Image sans compression fabriquée ici : en-tête, plan, données.
    #[test]
    fn sans_compression() {
        let (hunk, n) = (4096usize, 5usize);
        let data: Vec<u8> = (0..hunk * n).map(|i| (i * 7 + i / 256) as u8).collect();
        let mut f = vec![0u8; hunk];
        f[..8].copy_from_slice(b"MComprHD");
        f[8..12].copy_from_slice(&124u32.to_be_bytes());
        f[12..16].copy_from_slice(&5u32.to_be_bytes());
        f[32..40].copy_from_slice(&(data.len() as u64 - 100).to_be_bytes());
        f[40..48].copy_from_slice(&124u64.to_be_bytes());
        f[56..60].copy_from_slice(&(hunk as u32).to_be_bytes());
        f[60..64].copy_from_slice(&2048u32.to_be_bytes());
        for i in 0..n {
            // Troisième bloc absent (vide).
            let v = if i == 2 { 0 } else { i as u32 + 1 };
            f[124 + 4 * i..128 + 4 * i].copy_from_slice(&v.to_be_bytes());
        }
        f.extend(&data);
        let p = std::env::temp_dir().join(format!("rce-chd-essai-{}.chd", std::process::id()));
        std::fs::write(&p, f).unwrap();
        let mut d = DiscFile::open(&p).unwrap();
        let mut got = Vec::new();
        d.read_to_end(&mut got).unwrap();
        let mut want = data.clone();
        want[2 * hunk..3 * hunk].fill(0);
        want.truncate(data.len() - 100);
        assert!(got == want);
        d.seek(SeekFrom::Start(4090)).unwrap();
        let mut b = [0; 12];
        d.read_exact(&mut b).unwrap();
        assert_eq!(b, want[4090..4102]);
        drop(d);
        let _ = std::fs::remove_file(p);
    }

    /// Images de l'utilisateur (CHD_TEST, chemins séparés par « | ») : toutes les données, contre l'empreinte SHA-1 de
    /// l'en-tête (images de DVD ; celles de CD n'ont pas tous leurs octets refaits), et les codecs rencontrés.
    #[test]
    fn images_entieres() {
        let Ok(list) = std::env::var("CHD_TEST") else { return };
        for p in list.split('|') {
            let (mut c, _) = Chd::open_any(Path::new(p)).unwrap();
            let mut s = Sha1::new();
            let t = std::time::Instant::now();
            let n = c.logical.div_ceil(c.hunk_bytes as u64);
            let mut left = c.logical;
            for i in 0..n {
                let h = c.hunk_checked(i as usize).unwrap_or_else(|| panic!("bloc {i}"));
                let k = left.min(h.len() as u64);
                s.add(&h[..k as usize]);
                left -= k;
            }
            let (want, got) = (c.sha1, s.end());
            println!("{p} : {n} blocs, {:?}, {:.1} s, SHA-1 {}", c.kinds(), t.elapsed().as_secs_f64(), if want == got { "identique" } else { "différente" });
            assert!(want == got || c.hunk_bytes % CHD_FRAME == 0);
        }
    }
}
