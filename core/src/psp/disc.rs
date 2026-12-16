//! Images de disque lues depuis le fichier : ISO, CHD, et CSO (blocs compressés « deflate »). Système de
//! fichiers ISO 9660.
use crate::chd::DiscFile;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const SECTOR: usize = 2048;

pub struct Disc {
    file: DiscFile,
    /// CSO : positions des blocs, taille d'un bloc, décalage des positions.
    cso: Option<(Vec<u32>, usize, u32)>,
    pub size: u64,
    /// Dernier bloc décompressé.
    block: Vec<u8>,
    block_n: usize,
}

#[derive(Clone)]
pub struct Entry {
    pub name: String,
    pub lba: u32,
    pub size: u32,
    pub dir: bool,
}

fn u32_at(d: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]])
}

impl Disc {
    pub fn open(path: &Path) -> Result<Disc, String> {
        let mut file = DiscFile::open(path)?;
        let mut h = [0u8; 24];
        file.read_exact(&mut h).map_err(|e| e.to_string())?;
        let len = file.size();
        if &h[..4] != b"CISO" {
            return Ok(Disc { file, cso: None, size: len, block: Vec::new(), block_n: usize::MAX });
        }
        let total = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let bs = u32_at(&h, 16) as usize;
        if h[20] > 1 || bs == 0 || bs > 1 << 20 {
            return Err("CSO : version non gérée".into());
        }
        let n = (total as usize).div_ceil(bs) + 1;
        let mut raw = vec![0u8; n * 4];
        file.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let idx = raw.chunks_exact(4).map(|c| u32_at(c, 0)).collect();
        Ok(Disc { file, cso: Some((idx, bs, h[21] as u32)), size: total, block: Vec::new(), block_n: usize::MAX })
    }

    /// Lecture qui arrive : préparée d'avance (CHD).
    pub fn prefetch(&mut self, at: u64, len: u64) {
        if self.cso.is_none() {
            self.file.prefetch(at, len);
        }
    }

    /// Lit `out.len()` octets à la position `at` de l'image ; ce qui dépasse la fin vaut zéro.
    pub fn read(&mut self, at: u64, out: &mut [u8]) {
        if self.cso.is_none() {
            self.file.prefetch(at, out.len() as u64);
            let mut done = 0;
            if self.file.seek(SeekFrom::Start(at)).is_ok() {
                while done < out.len() {
                    match self.file.read(&mut out[done..]) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => done += n,
                    }
                }
            }
            out[done..].fill(0);
            return;
        }
        let bs = self.cso.as_ref().unwrap().1;
        let mut done = 0;
        while done < out.len() {
            let p = at + done as u64;
            let b = (p / bs as u64) as usize;
            let o = (p % bs as u64) as usize;
            if self.block_n != b {
                self.load_block(b);
            }
            let n = (bs - o).min(out.len() - done);
            out[done..done + n].copy_from_slice(&self.block[o..o + n]);
            done += n;
        }
    }

    fn load_block(&mut self, b: usize) {
        let (idx, bs, shift) = self.cso.as_ref().unwrap();
        self.block_n = b;
        self.block.clear();
        if b + 1 < idx.len() {
            let (s, e) = (((idx[b] & 0x7FFF_FFFF) as u64) << shift, ((idx[b + 1] & 0x7FFF_FFFF) as u64) << shift);
            let mut raw = vec![0u8; (e.saturating_sub(s) as usize).min(2 * *bs)];
            let _ = self.file.seek(SeekFrom::Start(s));
            let mut done = 0;
            while done < raw.len() {
                match self.file.read(&mut raw[done..]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => done += n,
                }
            }
            if idx[b] >> 31 != 0 {
                self.block = raw;
            } else {
                inflate(&raw, &mut self.block, *bs);
            }
        }
        let bs = *bs;
        self.block.resize(bs, 0);
    }

    fn root(&mut self) -> Option<Entry> {
        let mut pvd = vec![0u8; SECTOR];
        self.read(16 * SECTOR as u64, &mut pvd);
        if &pvd[1..6] != b"CD001" {
            return None;
        }
        Some(Entry { name: String::new(), lba: u32_at(&pvd, 158), size: u32_at(&pvd, 166), dir: true })
    }

    pub fn list(&mut self, dir: &Entry) -> Vec<Entry> {
        let mut d = vec![0u8; (dir.size as usize).min(16 << 20)];
        self.read(dir.lba as u64 * SECTOR as u64, &mut d);
        let mut o = 0;
        let mut out = Vec::new();
        while o + 34 < d.len() {
            let n = d[o] as usize;
            if n == 0 {
                o = (o / SECTOR + 1) * SECTOR;
                continue;
            }
            let nl = d[o + 32] as usize;
            if o + 33 + nl > d.len() {
                break;
            }
            let raw = &d[o + 33..o + 33 + nl];
            if raw != [0] && raw != [1] {
                let name = String::from_utf8_lossy(raw).split(';').next().unwrap_or("").to_string();
                out.push(Entry { name, lba: u32_at(&d, o + 2), size: u32_at(&d, o + 10), dir: d[o + 25] & 2 != 0 });
            }
            o += n;
        }
        out
    }

    /// Fichier ou dossier d'après son chemin (casse ignorée).
    pub fn find(&mut self, path: &str) -> Option<Entry> {
        let mut e = self.root()?;
        let mut stack = Vec::new();
        for part in path.split(['/', '\\']).filter(|p| !p.is_empty() && *p != ".") {
            if part == ".." {
                e = stack.pop().unwrap_or(e);
                continue;
            }
            if !e.dir {
                return None;
            }
            let next = self.list(&e).into_iter().find(|x| x.name.eq_ignore_ascii_case(part))?;
            stack.push(std::mem::replace(&mut e, next));
        }
        Some(e)
    }

    pub fn read_file(&mut self, path: &str) -> Option<Vec<u8>> {
        let e = self.find(path)?;
        if e.dir {
            return None;
        }
        let mut d = vec![0; e.size as usize];
        self.read(e.lba as u64 * SECTOR as u64, &mut d);
        Some(d)
    }
}

/// « Deflate » brut (RFC 1951), au plus `max` octets.
pub fn inflate(src: &[u8], out: &mut Vec<u8>, max: usize) -> bool {
    struct Bits<'a> {
        s: &'a [u8],
        at: usize,
        buf: u32,
        n: u32,
    }
    impl Bits<'_> {
        fn get(&mut self, k: u32) -> u32 {
            while self.n < k {
                let b = self.s.get(self.at).copied().unwrap_or(0);
                self.at += 1;
                self.buf |= (b as u32) << self.n;
                self.n += 8;
            }
            let v = self.buf & ((1u32 << k) - 1);
            self.buf >>= k;
            self.n -= k;
            v
        }
    }
    struct Huff {
        count: [u16; 16],
        sym: Vec<u16>,
    }
    fn build(len: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in len {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..15 {
            offs[i + 1] = offs[i] + count[i];
        }
        let mut sym = vec![0; len.len()];
        for (i, &l) in len.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = i as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { count, sym }
    }
    fn decode(b: &mut Bits, h: &Huff) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for l in 1..16 {
            code |= b.get(1) as i32;
            let c = h.count[l] as i32;
            if code - c < first {
                return h.sym.get((index + code - first) as usize).copied();
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        None
    }
    const LB: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LE: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DB: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    let mut b = Bits { s: src, at: 0, buf: 0, n: 0 };
    loop {
        let last = b.get(1);
        let kind = b.get(2);
        match kind {
            0 => {
                b.buf = 0;
                b.n = 0;
                if b.at + 4 > src.len() {
                    return false;
                }
                let n = src[b.at] as usize | (src[b.at + 1] as usize) << 8;
                b.at += 4;
                if b.at + n > src.len() {
                    return false;
                }
                out.extend_from_slice(&src[b.at..b.at + n]);
                b.at += n;
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (build(&l), build(&[5; 30]))
                } else {
                    let (nl, nd, nc) = (b.get(5) as usize + 257, b.get(5) as usize + 1, b.get(4) as usize + 4);
                    let mut l = [0u8; 320];
                    for &o in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15].iter().take(nc) {
                        l[o as usize] = b.get(3) as u8;
                    }
                    let h = build(&l[..19]);
                    let mut l = [0u8; 320];
                    let mut i = 0;
                    while i < nl + nd {
                        let Some(s) = decode(&mut b, &h) else { return false };
                        let (v, n) = match s {
                            0..=15 => (s as u8, 1),
                            16 => (if i > 0 { l[i - 1] } else { 0 }, 3 + b.get(2)),
                            17 => (0, 3 + b.get(3)),
                            _ => (0, 11 + b.get(7)),
                        };
                        for _ in 0..n {
                            if i < 320 {
                                l[i] = v;
                            }
                            i += 1;
                        }
                    }
                    (build(&l[..nl]), build(&l[nl..(nl + nd).min(320)]))
                };
                loop {
                    let Some(s) = decode(&mut b, &lit) else { return false };
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let k = s as usize - 257;
                        if k >= 29 {
                            return false;
                        }
                        let n = LB[k] as usize + b.get(LE[k] as u32) as usize;
                        let Some(d) = decode(&mut b, &dist) else { return false };
                        if d >= 30 {
                            return false;
                        }
                        let e = if d < 4 { 0 } else { d as u32 / 2 - 1 };
                        let dist = DB[d as usize] as usize + b.get(e) as usize;
                        if dist > out.len() {
                            return false;
                        }
                        for _ in 0..n {
                            out.push(out[out.len() - dist]);
                        }
                    }
                    if out.len() > max + 300 || b.at > src.len() + 8 {
                        return false;
                    }
                }
            }
            _ => return false,
        }
        if last != 0 || out.len() >= max {
            return true;
        }
    }
}

/// Valeur (texte ou entier) d'un fichier PARAM.SFO.
pub fn sfo(d: &[u8], key: &str) -> Option<String> {
    if d.len() < 20 || &d[..4] != b"\0PSF" {
        return None;
    }
    let (kt, dt, n) = (u32_at(d, 8) as usize, u32_at(d, 12) as usize, u32_at(d, 16) as usize);
    for i in 0..n.min(256) {
        let o = 20 + 16 * i;
        if o + 16 > d.len() {
            break;
        }
        let ko = kt + (d[o] as usize | (d[o + 1] as usize) << 8);
        let fmt = d[o + 3];
        let len = u32_at(d, o + 4) as usize;
        let vo = dt + u32_at(d, o + 12) as usize;
        let k: Vec<u8> = d.get(ko..)?.iter().copied().take_while(|&c| c != 0).collect();
        if k == key.as_bytes() {
            let v = d.get(vo..(vo + len).min(d.len()))?;
            return Some(if fmt == 4 && v.len() >= 4 { u32_at(v, 0).to_string() } else { String::from_utf8_lossy(v).trim_end_matches('\0').to_string() });
        }
    }
    None
}
