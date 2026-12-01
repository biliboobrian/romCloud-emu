//! Image de disque GameCube lue au fur et à mesure : ISO / GCM, CISO, WIA et RVZ (zstd, sans compression, PURGE).
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const MAGIC: u32 = 0xC233_9F3D;

struct Group {
    off: u64,
    size: u32,
    packed: u32,
    compressed: bool,
}
struct Raw {
    off: u64,
    size: u64,
    group: u32,
}
enum Kind {
    Plain,
    Ciso { block: u64, map: Vec<u32> },
    Wia { chunk: u64, method: u32, head: Vec<u8>, raws: Vec<Raw>, groups: Vec<Group> },
}

pub struct Disc {
    f: File,
    kind: Kind,
    cache: HashMap<u32, (Vec<u8>, u64)>,
    stamp: u64,
    pub size: u64,
}

fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}
fn be64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap())
}
fn at(f: &mut File, o: u64, n: usize) -> Option<Vec<u8>> {
    let mut b = vec![0; n];
    f.seek(SeekFrom::Start(o)).ok()?;
    f.read_exact(&mut b).ok()?;
    Some(b)
}

/// Image de disque GameCube (ou conteneur reconnu) ?
pub fn is_gamecube(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let Some(h) = at(&mut f, 0, 0x20) else { return false };
    if be32(&h, 0x1C) == MAGIC {
        return true;
    }
    match &h[..4] {
        b"CISO" => at(&mut f, 0x8000, 0x20).is_some_and(|b| be32(&b, 0x1C) == MAGIC),
        b"RVZ\x01" | b"WIA\x01" => at(&mut f, 0x48 + 16, 0x20).is_some_and(|b| be32(&b, 0x1C) == MAGIC),
        _ => false,
    }
}

fn zstd(data: &[u8], size: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(size + 16);
    let mut d = ruzstd::decoding::StreamingDecoder::new(data).map_err(|e| format!("zstd : {e}"))?;
    d.read_to_end(&mut out).map_err(|e| format!("zstd : {e}"))?;
    Ok(out)
}

fn purge(data: &[u8], size: usize) -> Vec<u8> {
    let mut out = vec![0; size];
    let mut p = 0;
    while p + 8 + 20 <= data.len() {
        let (o, n) = (be32(data, p) as usize, be32(data, p + 4) as usize);
        p += 8;
        if o + n > size || p + n > data.len() {
            break;
        }
        out[o..o + n].copy_from_slice(&data[p..p + n]);
        p += n;
    }
    out
}

fn unpack(method: u32, data: Vec<u8>, size: usize) -> Result<Vec<u8>, String> {
    match method {
        0 => Ok(data),
        1 => Ok(purge(&data, size)),
        5 => zstd(&data, size),
        2 => Err("image WIA/RVZ en bzip2 : non gérée (la recompresser en zstd)".into()),
        _ => Err("image WIA/RVZ en LZMA : non gérée (la recompresser en zstd)".into()),
    }
}

/// Remplissage pseudo-aléatoire des disques (RVZ) : générateur de Fibonacci retardé, xor, 32 et 521.
struct Junk {
    b: [u32; 521],
    pos: usize,
}
impl Junk {
    fn new(seed: &[u8], offset: u64) -> Junk {
        let mut j = Junk { b: [0; 521], pos: 0 };
        for i in 0..17 {
            j.b[i] = be32(seed, 4 * i);
        }
        for i in 17..521 {
            j.b[i] = j.b[i - 17] << 23 ^ j.b[i - 16] >> 9 ^ j.b[i - 1];
        }
        for _ in 0..4 {
            j.advance();
        }
        for _ in 0..offset % 0x8000 {
            j.next();
        }
        j
    }
    fn advance(&mut self) {
        for i in 0..32 {
            self.b[i] ^= self.b[i + 489];
        }
        for i in 32..521 {
            self.b[i] ^= self.b[i - 32];
        }
    }
    fn next(&mut self) -> u8 {
        let w = self.b[self.pos / 4];
        let v = match self.pos & 3 {
            0 => w >> 24,
            1 => w >> 18,
            2 => w >> 8,
            _ => w,
        };
        self.pos += 1;
        if self.pos == 521 * 4 {
            self.pos = 0;
            self.advance();
        }
        v as u8
    }
}

fn rvz_unpack(data: &[u8], size: usize, mut offset: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(size);
    let mut p = 0;
    while p + 4 <= data.len() && out.len() < size {
        let n = be32(data, p);
        p += 4;
        let len = (n & 0x7FFF_FFFF) as usize;
        if n >> 31 == 0 {
            let e = (p + len).min(data.len());
            out.extend_from_slice(&data[p..e]);
            p = e;
        } else {
            if p + 68 > data.len() {
                break;
            }
            let mut j = Junk::new(&data[p..p + 68], offset);
            p += 68;
            out.extend((0..len).map(|_| j.next()));
        }
        offset += len as u64;
    }
    out
}

impl Disc {
    pub fn open(path: &Path) -> Result<Disc, String> {
        let mut f = File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        let h = at(&mut f, 0, 0x48).ok_or("image de disque trop courte")?;
        let (kind, size) = match &h[..4] {
            b"CISO" => {
                let block = u32::from_le_bytes(h[4..8].try_into().unwrap()) as u64;
                let m = at(&mut f, 8, 0x8000 - 8).ok_or("CISO tronqué")?;
                let mut n = 0;
                let map: Vec<u32> = m
                    .iter()
                    .map(|&b| {
                        if b == 1 {
                            n += 1;
                            n
                        } else {
                            0
                        }
                    })
                    .collect();
                let size = map.len() as u64 * block;
                (Kind::Ciso { block, map }, size)
            }
            b"RVZ\x01" | b"WIA\x01" => {
                let rvz = h[0] == b'R';
                let size = be64(&h, 36);
                let d = at(&mut f, 0x48, (be32(&h, 12) as usize).clamp(0xD5, 0x200)).ok_or("RVZ tronqué")?;
                if be32(&d, 0) == 2 {
                    return Err("disque Wii : non géré".into());
                }
                let method = be32(&d, 4);
                let chunk = be32(&d, 12) as u64;
                let (nr, ro, rs) = (be32(&d, 180) as usize, be64(&d, 184), be32(&d, 192) as usize);
                let (ng, go, gs) = (be32(&d, 196) as usize, be64(&d, 200), be32(&d, 208) as usize);
                let gl = if rvz { 12 } else { 8 };
                let rt = unpack(method, at(&mut f, ro, rs).ok_or("RVZ tronqué")?, nr * 24)?;
                let gt = unpack(method, at(&mut f, go, gs).ok_or("RVZ tronqué")?, ng * gl)?;
                if rt.len() < nr * 24 || gt.len() < ng * gl || chunk == 0 {
                    return Err("tables RVZ incomplètes".into());
                }
                let raws = (0..nr)
                    .map(|i| {
                        let (o, n) = (be64(&rt, 24 * i), be64(&rt, 24 * i + 8));
                        let e = o % 0x8000;
                        Raw { off: o - e, size: n + e, group: be32(&rt, 24 * i + 16) }
                    })
                    .collect();
                let groups = (0..ng)
                    .map(|i| {
                        let g = &gt[gl * i..];
                        let s = be32(g, 4);
                        if rvz {
                            Group { off: be32(g, 0) as u64 * 4, size: s & 0x7FFF_FFFF, packed: be32(g, 8), compressed: s >> 31 != 0 }
                        } else {
                            Group { off: be32(g, 0) as u64 * 4, size: s, packed: 0, compressed: true }
                        }
                    })
                    .collect();
                (Kind::Wia { chunk, method, head: d[16..144].to_vec(), raws, groups }, size)
            }
            _ => (Kind::Plain, len),
        };
        let mut d = Disc { f, kind, cache: HashMap::new(), stamp: 0, size };
        let mut b = [0; 0x20];
        d.read(0, &mut b)?;
        if be32(&b, 0x18) == 0x5D1C_9EA3 {
            return Err("disque Wii : non géré".into());
        }
        if be32(&b, 0x1C) != MAGIC {
            return Err("ce n'est pas un disque GameCube".into());
        }
        Ok(d)
    }

    /// Lit `out.len()` octets à `off` ; zéros au-delà de la fin.
    pub fn read(&mut self, off: u64, out: &mut [u8]) -> Result<(), String> {
        let mut done = 0;
        while done < out.len() {
            let o = off + done as u64;
            let rest = out.len() - done;
            let n = match &self.kind {
                Kind::Plain => {
                    let n = rest.min(self.size.saturating_sub(o) as usize);
                    if n == 0 {
                        out[done..].fill(0);
                        return Ok(());
                    }
                    self.f.seek(SeekFrom::Start(o)).map_err(|e| e.to_string())?;
                    self.f.read_exact(&mut out[done..done + n]).map_err(|e| e.to_string())?;
                    n
                }
                Kind::Ciso { block, map } => {
                    let (b, i) = (o / block, o % block);
                    let n = rest.min((block - i) as usize);
                    match map.get(b as usize) {
                        Some(&k) if k != 0 => {
                            self.f.seek(SeekFrom::Start(0x8000 + (k as u64 - 1) * block + i)).map_err(|e| e.to_string())?;
                            let mut got = 0;
                            while got < n {
                                match self.f.read(&mut out[done + got..done + n]) {
                                    Ok(0) => break,
                                    Ok(k) => got += k,
                                    Err(e) => return Err(e.to_string()),
                                }
                            }
                            out[done + got..done + n].fill(0);
                        }
                        _ => out[done..done + n].fill(0),
                    }
                    n
                }
                Kind::Wia { chunk, head, raws, .. } => {
                    let chunk = *chunk;
                    if o < head.len() as u64 {
                        let n = rest.min(head.len() - o as usize);
                        out[done..done + n].copy_from_slice(&head[o as usize..o as usize + n]);
                        n
                    } else if let Some(r) = raws.iter().find(|r| o >= r.off && o < r.off + r.size) {
                        let rel = o - r.off;
                        let (g, i) = (r.group + (rel / chunk) as u32, rel % chunk);
                        let start = r.off + rel / chunk * chunk;
                        let len = chunk.min(r.off + r.size - start);
                        let n = rest.min((len - i) as usize);
                        self.group(g, start, len as usize)?;
                        let d = &self.cache[&g].0;
                        let a = (i as usize).min(d.len());
                        let e = (i as usize + n).min(d.len());
                        out[done..done + e - a].copy_from_slice(&d[a..e]);
                        out[done + e - a..done + n].fill(0);
                        n
                    } else {
                        out[done] = 0;
                        1
                    }
                }
            };
            done += n;
        }
        Ok(())
    }

    fn group(&mut self, g: u32, start: u64, len: usize) -> Result<(), String> {
        self.stamp += 1;
        let stamp = self.stamp;
        if let Some(e) = self.cache.get_mut(&g) {
            e.1 = stamp;
            return Ok(());
        }
        let Kind::Wia { method, groups, .. } = &self.kind else { return Ok(()) };
        let gr = groups.get(g as usize).ok_or("groupe RVZ absent")?;
        let data = if gr.size == 0 {
            vec![0; len]
        } else {
            let raw = at(&mut self.f, gr.off, gr.size as usize).ok_or("RVZ tronqué")?;
            let inner = if gr.packed != 0 { gr.packed as usize } else { len };
            let d = if gr.compressed { unpack(*method, raw, inner)? } else { raw };
            if gr.packed != 0 {
                rvz_unpack(&d, len, start)
            } else {
                d
            }
        };
        if self.cache.len() >= 64 {
            let old = self.cache.iter().min_by_key(|e| e.1 .1).map(|e| *e.0).unwrap();
            self.cache.remove(&old);
        }
        self.cache.insert(g, (data, stamp));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Générateur : propriétés du format (période de sortie, décalage de départ).
    #[test]
    fn remplissage() {
        let seed: Vec<u8> = (0..68u32).map(|i| (i * 37 + 11) as u8).collect();
        let mut a = Junk::new(&seed, 0);
        let all: Vec<u8> = (0..20000).map(|_| a.next()).collect();
        let mut b = Junk::new(&seed, 0x8000 * 3 + 12345);
        assert!((0..5000).all(|i| b.next() == all[12345 + i]));
    }

    /// CISO et WIA sans compression ou PURGE fabriqués ici, relus à des décalages quelconques.
    #[test]
    fn conteneurs() {
        let dir = std::env::temp_dir();
        let size = 5 * 0x20_0000usize;
        let mut img: Vec<u8> = (0..size).map(|i| if (i >> 12) % 3 == 0 { 0 } else { (i * 7 + (i >> 9)) as u8 }).collect();
        img[0x18..0x1C].fill(0);
        img[0x1C..0x20].copy_from_slice(&MAGIC.to_be_bytes());
        img[0x20_0000..0x40_0000].fill(0);
        let mut ciso = vec![0u8; 0x8000];
        ciso[..4].copy_from_slice(b"CISO");
        ciso[4..8].copy_from_slice(&0x20_0000u32.to_le_bytes());
        for b in [0, 2, 3, 4] {
            ciso[8 + b] = 1;
            ciso.extend_from_slice(&img[b * 0x20_0000..(b + 1) * 0x20_0000]);
        }
        let seg = |d: &[u8]| -> Vec<u8> {
            let mut o = Vec::new();
            for (i, c) in d.chunks(0x1000).enumerate() {
                if c.iter().any(|&x| x != 0) {
                    o.extend_from_slice(&(i as u32 * 0x1000).to_be_bytes());
                    o.extend_from_slice(&(c.len() as u32).to_be_bytes());
                    o.extend_from_slice(c);
                }
            }
            o.extend_from_slice(&[0; 20]);
            o
        };
        let wia = |method: u32| -> Vec<u8> {
            let mut o = vec![0u8; 0x48 + 0xDC];
            let pack = |d: &[u8]| if method == 1 { seg(d) } else { d.to_vec() };
            let mut groups = Vec::new();
            for c in img.chunks(0x20_0000) {
                let p = pack(c);
                groups.extend_from_slice(&(o.len() as u32 / 4).to_be_bytes());
                groups.extend_from_slice(&(p.len() as u32).to_be_bytes());
                o.extend_from_slice(&p);
                while o.len() % 4 != 0 {
                    o.push(0);
                }
            }
            let mut raw = Vec::new();
            raw.extend_from_slice(&0x80u64.to_be_bytes());
            raw.extend_from_slice(&(size as u64 - 0x80).to_be_bytes());
            raw.extend_from_slice(&0u32.to_be_bytes());
            raw.extend_from_slice(&5u32.to_be_bytes());
            let (rp, gp) = (pack(&raw), pack(&groups));
            let ro = o.len() as u64;
            o.extend_from_slice(&rp);
            let go = o.len() as u64;
            o.extend_from_slice(&gp);
            o[..4].copy_from_slice(b"WIA\x01");
            o[12..16].copy_from_slice(&0xDCu32.to_be_bytes());
            o[36..44].copy_from_slice(&(size as u64).to_be_bytes());
            let d = &mut o[0x48..];
            d[0..4].copy_from_slice(&1u32.to_be_bytes());
            d[4..8].copy_from_slice(&method.to_be_bytes());
            d[12..16].copy_from_slice(&0x20_0000u32.to_be_bytes());
            d[16..144].copy_from_slice(&img[..128]);
            d[180..184].copy_from_slice(&1u32.to_be_bytes());
            d[184..192].copy_from_slice(&ro.to_be_bytes());
            d[192..196].copy_from_slice(&(rp.len() as u32).to_be_bytes());
            d[196..200].copy_from_slice(&5u32.to_be_bytes());
            d[200..208].copy_from_slice(&go.to_be_bytes());
            d[208..212].copy_from_slice(&(gp.len() as u32).to_be_bytes());
            o
        };
        for (k, data) in [ciso, wia(0), wia(1)].into_iter().enumerate() {
            let p = dir.join(format!("gc_essai_{}_{k}.bin", std::process::id()));
            File::create(&p).unwrap().write_all(&data).unwrap();
            assert!(is_gamecube(&p));
            let mut d = Disc::open(&p).unwrap();
            for (o, n) in [(0usize, 0x30usize), (0x70, 0x40), (0x1F_FFF0, 0x40), (0x3F_FF00, 0x2_0100), (0x83_2101, 77777)] {
                let mut b = vec![1; n];
                d.read(o as u64, &mut b).unwrap();
                assert!(b == img[o..o + n], "format {k} {o:x}");
            }
            drop(d);
            let _ = std::fs::remove_file(&p);
        }
    }
}
