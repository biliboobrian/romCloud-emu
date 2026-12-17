//! Fichiers : volumes virtuels (dossier de l'hôte, image XDVDFS lue au fil du disque, mémoire).
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::chd::DiscFile;

pub const SECTOR: u64 = 2048;

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    /// XDVDFS : premier secteur.
    sector: u32,
}

/// Image de disque Xbox (XDVDFS), dossiers lus à la demande.
pub struct Xiso {
    file: Mutex<DiscFile>,
    base: u64,
    root: (u32, u32),
}

impl Xiso {
    /// Cherche le volume dans l'image (seul, ou dans une image complète du disque).
    pub fn open(path: &Path) -> Result<Xiso, String> {
        let mut f = DiscFile::open(path)?;
        for base in [0u64, 0x1830_0000, 0xFD9_0000, 0x208_0000, 0x30600 * SECTOR] {
            let mut h = [0u8; 32];
            if f.seek(SeekFrom::Start(base + 32 * SECTOR)).is_ok() && f.read_exact(&mut h).is_ok() && &h[..20] == b"MICROSOFT*XBOX*MEDIA" {
                let g = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
                return Ok(Xiso { root: (g(20), g(24)), file: Mutex::new(f), base });
            }
        }
        Err("pas une image de disque Xbox (XDVDFS)".into())
    }
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> usize {
        let mut f = self.file.lock().unwrap();
        f.prefetch(self.base + pos, buf.len() as u64);
        if f.seek(SeekFrom::Start(self.base + pos)).is_err() {
            return 0;
        }
        let mut n = 0;
        while n < buf.len() {
            match f.read(&mut buf[n..]) {
                Ok(0) | Err(_) => break,
                Ok(k) => n += k,
            }
        }
        n
    }
    fn dir(&self, sector: u32, size: u32) -> Vec<Entry> {
        let mut d = vec![0u8; size.min(16 << 20) as usize];
        let n = self.read_at(sector as u64 * SECTOR, &mut d);
        d.truncate(n);
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![0usize];
        while let Some(o) = stack.pop() {
            if o + 14 > d.len() || !seen.insert(o) {
                continue;
            }
            let g16 = |k: usize| u16::from_le_bytes([d[o + k], d[o + k + 1]]);
            let g32 = |k: usize| u32::from_le_bytes(d[o + k..o + k + 4].try_into().unwrap());
            if g16(0) == 0xFFFF {
                continue;
            }
            let len = d[o + 13] as usize;
            if o + 14 + len > d.len() {
                continue;
            }
            let name: String = d[o + 14..o + 14 + len].iter().map(|&b| b as char).collect();
            out.push(Entry { name, dir: d[o + 12] & 0x10 != 0, size: g32(8) as u64, sector: g32(4) });
            for k in [0, 2] {
                if g16(k) != 0 {
                    stack.push(g16(k) as usize * 4);
                }
            }
        }
        out.sort_by_key(|e| e.name.to_ascii_lowercase());
        out
    }
    fn find(&self, parts: &[&str]) -> Option<Entry> {
        let mut cur = Entry { name: String::new(), dir: true, size: self.root.1 as u64, sector: self.root.0 };
        for p in parts {
            if !cur.dir {
                return None;
            }
            cur = self.dir(cur.sector, cur.size as u32).into_iter().find(|e| e.name.eq_ignore_ascii_case(p))?;
        }
        Some(cur)
    }
}

/// Volume monté sous un périphérique (\Device\CdRom0, \Device\Harddisk0\Partition1…).
#[derive(Clone)]
pub enum Volume {
    Iso(Arc<Xiso>),
    Dir { path: PathBuf, write: bool },
    /// Sans dossier du jeu : tout en mémoire.
    Ram(Arc<Mutex<BTreeMap<String, Option<Vec<u8>>>>>),
}

pub enum Node {
    Iso { vol: Arc<Xiso>, sector: u32, size: u64 },
    Host(File),
    Ram { vol: Arc<Mutex<BTreeMap<String, Option<Vec<u8>>>>>, key: String },
    Dir,
}

fn parts(path: &str) -> Vec<&str> {
    path.split(['\\', '/']).filter(|p| !p.is_empty()).collect()
}

/// Chemin de l'hôte sans tenir compte de la casse ; le dernier élément peut manquer.
fn host_path(root: &Path, path: &str) -> Option<(PathBuf, bool)> {
    let mut cur = root.to_path_buf();
    let p = parts(path);
    for (k, name) in p.iter().enumerate() {
        if *name == ".." {
            return None;
        }
        let direct = cur.join(name);
        if direct.exists() {
            cur = direct;
            continue;
        }
        let found = std::fs::read_dir(&cur).ok().and_then(|d| d.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(name)));
        match found {
            Some(e) => cur = e.path(),
            None if k + 1 == p.len() => return Some((direct, false)),
            None => return None,
        }
    }
    let ok = cur.exists();
    Some((cur, ok))
}

/// Ouverture : existe, à créer, à vider.
#[derive(Clone, Copy, Default)]
pub struct Want {
    pub create: bool,
    pub must_create: bool,
    pub truncate: bool,
    pub dir: bool,
    pub file: bool,
}

pub enum OpenErr {
    NotFound,
    PathNotFound,
    Collision,
    IsDir,
    NotDir,
    Denied,
}

impl Volume {
    pub fn stat(&self, path: &str) -> Option<Entry> {
        match self {
            Volume::Iso(v) => v.find(&parts(path)),
            Volume::Dir { path: root, .. } => {
                let (p, ok) = host_path(root, path)?;
                let m = if ok { std::fs::metadata(&p).ok()? } else { return None };
                Some(Entry { name: p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, sector: 0 })
            }
            Volume::Ram(m) => {
                let k = parts(path).join("\\").to_ascii_lowercase();
                if k.is_empty() {
                    return Some(Entry { name: String::new(), dir: true, size: 0, sector: 0 });
                }
                let m = m.lock().unwrap();
                let e = m.get(&k)?;
                Some(Entry { name: parts(path).last().unwrap().to_string(), dir: e.is_none(), size: e.as_ref().map_or(0, |d| d.len() as u64), sector: 0 })
            }
        }
    }
    /// (nœud, dossier, créé).
    pub fn open(&self, path: &str, want: Want) -> Result<(Node, bool, bool), OpenErr> {
        let st = self.stat(path);
        if let Some(e) = &st {
            if want.must_create {
                return Err(OpenErr::Collision);
            }
            if e.dir && want.file {
                return Err(OpenErr::IsDir);
            }
            if !e.dir && want.dir {
                return Err(OpenErr::NotDir);
            }
            if e.dir {
                return Ok((Node::Dir, true, false));
            }
        } else if !want.create {
            let p = parts(path);
            let parent = p[..p.len().saturating_sub(1)].join("\\");
            return Err(if self.stat(&parent).is_some() { OpenErr::NotFound } else { OpenErr::PathNotFound });
        }
        match self {
            Volume::Iso(v) => match st {
                Some(e) if !want.truncate => Ok((Node::Iso { vol: v.clone(), sector: e.sector, size: e.size }, false, false)),
                _ => Err(OpenErr::Denied),
            },
            Volume::Dir { path: root, write } => {
                let Some((p, ok)) = host_path(root, path) else { return Err(OpenErr::PathNotFound) };
                if !write && (!ok || want.truncate) {
                    return Err(OpenErr::Denied);
                }
                if !ok && want.dir {
                    std::fs::create_dir(&p).map_err(|_| OpenErr::PathNotFound)?;
                    return Ok((Node::Dir, true, true));
                }
                let mut o = std::fs::OpenOptions::new();
                o.read(true);
                if *write {
                    o.write(true).create(!ok).truncate(want.truncate);
                }
                Ok((Node::Host(o.open(&p).map_err(|_| OpenErr::Denied)?), false, !ok))
            }
            Volume::Ram(m) => {
                let key = parts(path).join("\\").to_ascii_lowercase();
                let mut g = m.lock().unwrap();
                let created = !g.contains_key(&key);
                if created {
                    g.insert(key.clone(), if want.dir { None } else { Some(Vec::new()) });
                } else if want.truncate {
                    g.insert(key.clone(), Some(Vec::new()));
                }
                if want.dir {
                    return Ok((Node::Dir, true, created));
                }
                Ok((Node::Ram { vol: m.clone(), key }, false, created))
            }
        }
    }
    pub fn list(&self, path: &str) -> Vec<Entry> {
        match self {
            Volume::Iso(v) => v.find(&parts(path)).filter(|e| e.dir).map(|e| v.dir(e.sector, e.size as u32)).unwrap_or_default(),
            Volume::Dir { path: root, .. } => {
                let Some((p, true)) = host_path(root, path) else { return Vec::new() };
                let mut v: Vec<Entry> = std::fs::read_dir(p).map(|d| d.flatten().filter_map(|e| e.metadata().ok().map(|m| Entry { name: e.file_name().to_string_lossy().into_owned(), dir: m.is_dir(), size: if m.is_dir() { 0 } else { m.len() }, sector: 0 })).collect()).unwrap_or_default();
                v.sort_by_key(|e| e.name.to_ascii_lowercase());
                v
            }
            Volume::Ram(m) => {
                let base = parts(path).join("\\").to_ascii_lowercase();
                let m = m.lock().unwrap();
                m.iter()
                    .filter_map(|(k, d)| {
                        let rest = if base.is_empty() { k.as_str() } else { k.strip_prefix(&base)?.strip_prefix('\\')? };
                        (!rest.contains('\\')).then(|| Entry { name: rest.into(), dir: d.is_none(), size: d.as_ref().map_or(0, |x| x.len() as u64), sector: 0 })
                    })
                    .collect()
            }
        }
    }
    pub fn delete(&self, path: &str) -> bool {
        match self {
            Volume::Iso(_) => false,
            Volume::Dir { path: root, write: true } => match host_path(root, path) {
                Some((p, true)) if p != *root => {
                    if p.is_dir() {
                        std::fs::remove_dir(p).is_ok()
                    } else {
                        std::fs::remove_file(p).is_ok()
                    }
                }
                _ => false,
            },
            Volume::Dir { .. } => false,
            Volume::Ram(m) => m.lock().unwrap().remove(&parts(path).join("\\").to_ascii_lowercase()).is_some(),
        }
    }
    pub fn rename(&self, from: &str, to: &str) -> bool {
        match self {
            Volume::Dir { path: root, write: true } => match (host_path(root, from), host_path(root, to)) {
                (Some((a, true)), Some((b, _))) => std::fs::rename(a, b).is_ok(),
                _ => false,
            },
            Volume::Ram(m) => {
                let mut g = m.lock().unwrap();
                match g.remove(&parts(from).join("\\").to_ascii_lowercase()) {
                    Some(d) => {
                        g.insert(parts(to).join("\\").to_ascii_lowercase(), d);
                        true
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }
    pub fn read_only(&self) -> bool {
        matches!(self, Volume::Iso(_) | Volume::Dir { write: false, .. })
    }
}

impl Node {
    pub fn size(&self) -> u64 {
        match self {
            Node::Iso { size, .. } => *size,
            Node::Host(f) => f.metadata().map(|m| m.len()).unwrap_or(0),
            Node::Ram { vol, key } => vol.lock().unwrap().get(key).and_then(|d| d.as_ref()).map_or(0, |d| d.len() as u64),
            Node::Dir => 0,
        }
    }
    pub fn read(&mut self, pos: u64, n: usize) -> Vec<u8> {
        let n = n.min(self.size().saturating_sub(pos) as usize);
        let mut b = vec![0; n];
        let got = match self {
            Node::Iso { vol, sector, .. } => vol.read_at(*sector as u64 * SECTOR + pos, &mut b),
            Node::Host(f) => {
                if f.seek(SeekFrom::Start(pos)).is_err() {
                    0
                } else {
                    let mut k = 0;
                    while k < n {
                        match f.read(&mut b[k..]) {
                            Ok(0) | Err(_) => break,
                            Ok(x) => k += x,
                        }
                    }
                    k
                }
            }
            Node::Ram { vol, key } => match vol.lock().unwrap().get(key) {
                Some(Some(d)) => {
                    b.copy_from_slice(&d[pos as usize..pos as usize + n]);
                    n
                }
                _ => 0,
            },
            Node::Dir => 0,
        };
        b.truncate(got);
        b
    }
    pub fn write(&mut self, pos: u64, d: &[u8]) -> bool {
        match self {
            Node::Host(f) => f.seek(SeekFrom::Start(pos)).is_ok() && f.write_all(d).is_ok(),
            Node::Ram { vol, key } => {
                if let Some(Some(v)) = vol.lock().unwrap().get_mut(key) {
                    let end = pos as usize + d.len();
                    if v.len() < end {
                        v.resize(end, 0);
                    }
                    v[pos as usize..end].copy_from_slice(d);
                    return true;
                }
                false
            }
            _ => false,
        }
    }
    pub fn set_size(&mut self, n: u64) -> bool {
        match self {
            Node::Host(f) => f.set_len(n).is_ok(),
            Node::Ram { vol, key } => {
                if let Some(Some(v)) = vol.lock().unwrap().get_mut(key) {
                    v.resize(n as usize, 0);
                }
                true
            }
            _ => false,
        }
    }
}

/// Comparaison de noms avec les jokers * et ? (sans casse).
pub fn matches(pattern: &str, name: &str) -> bool {
    fn go(p: &[u8], n: &[u8]) -> bool {
        match (p.first(), n.first()) {
            (None, None) => true,
            (Some(b'*'), _) => go(&p[1..], n) || (!n.is_empty() && go(p, &n[1..])),
            (Some(b'?'), Some(_)) => go(&p[1..], &n[1..]),
            (Some(a), Some(b)) if a.eq_ignore_ascii_case(b) => go(&p[1..], &n[1..]),
            _ => false,
        }
    }
    pattern.is_empty() || pattern == "*.*" || go(pattern.as_bytes(), name.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Image XDVDFS fabriquée : un fichier à la racine, un dans un dossier.
    #[test]
    fn xiso() {
        let mut d = vec![0u8; 40 * 2048];
        let h = 32 * 2048;
        d[h..h + 20].copy_from_slice(b"MICROSOFT*XBOX*MEDIA");
        d[h + 20..h + 24].copy_from_slice(&33u32.to_le_bytes());
        d[h + 24..h + 28].copy_from_slice(&2048u32.to_le_bytes());
        let mut put = |at: usize, l: u16, r: u16, sector: u32, size: u32, attr: u8, name: &str| {
            d[at..at + 2].copy_from_slice(&l.to_le_bytes());
            d[at + 2..at + 4].copy_from_slice(&r.to_le_bytes());
            d[at + 4..at + 8].copy_from_slice(&sector.to_le_bytes());
            d[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
            d[at + 12] = attr;
            d[at + 13] = name.len() as u8;
            d[at + 14..at + 14 + name.len()].copy_from_slice(name.as_bytes());
        };
        put(33 * 2048, 0, 8, 34, 5, 0x80, "default.xbe");
        put(33 * 2048 + 32, 0, 0, 35, 2048, 0x10, "media");
        put(35 * 2048, 0, 0, 36, 3000, 0x80, "a.bin");
        d[34 * 2048..34 * 2048 + 5].copy_from_slice(b"XBEH!");
        for k in 0..3000 {
            d[36 * 2048 + k] = k as u8;
        }
        let p = std::env::temp_dir().join("rce-xiso-essai.iso");
        std::fs::write(&p, &d).unwrap();
        let v = Volume::Iso(Arc::new(Xiso::open(&p).unwrap()));
        assert_eq!(v.list("").len(), 2);
        let (mut n, _, _) = v.open("\\DEFAULT.XBE", Want::default()).ok().unwrap();
        assert_eq!(n.read(0, 100), b"XBEH!");
        let (mut n, _, _) = v.open("media\\A.BIN", Want::default()).ok().unwrap();
        assert_eq!(n.read(2990, 100), (2990..3000).map(|k| k as u8).collect::<Vec<_>>());
        assert!(matches!(v.open("media\\b", Want::default()), Err(OpenErr::NotFound)));
        drop(v);
        drop(n);
        let _ = std::fs::remove_file(p);
    }
    #[test]
    fn jokers() {
        assert!(matches("*.XBE", "default.xbe") && !matches("*.xbx", "a.xbe") && matches("a?c*", "abcd"));
    }
}
