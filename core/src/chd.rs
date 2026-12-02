//! Image de disque lue comme un fichier de secteurs de 2048 octets à la suite : fichier simple, ou CHD version 5
//! (DVD, ou première piste d'un CD à données). Commune aux consoles à disque ; les CD à pistes (PlayStation, Saturn,
//! Dreamcast) lisent leurs secteurs bruts par `psx::disc::Chd`.
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::Path;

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
