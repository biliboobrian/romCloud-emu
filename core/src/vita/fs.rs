//! Fichiers : application (dossier, ou VPK lu au fur et à mesure) et périphériques simulés par des dossiers.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::loader;

/// Archive ZIP (VPK) : index en mémoire, contenu lu à la demande.
pub struct Zip {
    file: std::fs::File,
    /// Nom → (position de l'en-tête local, taille compressée, taille, méthode).
    pub entries: BTreeMap<String, (u64, u32, u32, u16)>,
}

impl Zip {
    pub fn open(path: &Path) -> Result<Zip, String> {
        let e = |m: &str| format!("{} : {m}", path.display());
        let mut file = std::fs::File::open(path).map_err(|x| e(&x.to_string()))?;
        let len = file.metadata().map_err(|x| e(&x.to_string()))?.len();
        let tail = len.min(66000);
        let mut b = vec![0; tail as usize];
        file.seek(SeekFrom::Start(len - tail)).and_then(|_| file.read_exact(&mut b)).map_err(|x| e(&x.to_string()))?;
        let at = (0..b.len().saturating_sub(21)).rev().find(|&i| b[i..].starts_with(b"PK\x05\x06")).ok_or_else(|| e("archive ZIP illisible"))?;
        let u16_ = |d: &[u8], o: usize| u16::from_le_bytes([d[o], d[o + 1]]);
        let u32_ = |d: &[u8], o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
        let (size, off) = (u32_(&b, at + 12) as u64, u32_(&b, at + 16) as u64);
        if off + size > len {
            return Err(e("archive ZIP tronquée"));
        }
        let mut d = vec![0; size as usize];
        file.seek(SeekFrom::Start(off)).and_then(|_| file.read_exact(&mut d)).map_err(|x| e(&x.to_string()))?;
        let mut entries = BTreeMap::new();
        let mut p = 0;
        while p + 46 <= d.len() && d[p..].starts_with(b"PK\x01\x02") {
            let (n, x, c) = (u16_(&d, p + 28) as usize, u16_(&d, p + 30) as usize, u16_(&d, p + 32) as usize);
            if p + 46 + n > d.len() {
                break;
            }
            let name = String::from_utf8_lossy(&d[p + 46..p + 46 + n]).replace('\\', "/");
            // Chiffré : ignoré.
            if u16_(&d, p + 8) & 1 == 0 && !name.ends_with('/') {
                entries.insert(name, (u32_(&d, p + 42) as u64, u32_(&d, p + 20), u32_(&d, p + 24), u16_(&d, p + 10)));
            }
            p += 46 + n + x + c;
        }
        Ok(Zip { file, entries })
    }
    pub fn read(&mut self, name: &str) -> Option<Vec<u8>> {
        let &(pos, csize, size, method) = self.entries.get(name)?;
        let mut h = [0; 30];
        self.file.seek(SeekFrom::Start(pos)).ok()?;
        self.file.read_exact(&mut h).ok()?;
        let skip = u16::from_le_bytes([h[26], h[27]]) as i64 + u16::from_le_bytes([h[28], h[29]]) as i64;
        self.file.seek(SeekFrom::Current(skip)).ok()?;
        let mut d = vec![0; csize as usize];
        self.file.read_exact(&mut d).ok()?;
        match method {
            0 => Some(d),
            8 => crate::arcade::romset::inflate(&d, size as usize),
            _ => None,
        }
    }
}

enum App {
    None,
    Dir(PathBuf),
    /// Archive et préfixe des noms.
    Zip(Zip, String),
    /// Exécutable seul.
    Mem(BTreeMap<String, Arc<Vec<u8>>>),
}

pub enum Data {
    Mem(Arc<Vec<u8>>),
    File(std::fs::File),
    /// Console de texte.
    Tty,
}
pub struct Handle {
    pub data: Data,
    pub pos: u64,
    pub flags: u32,
    pub path: String,
}
pub struct Dir {
    pub list: Vec<Stat>,
    pub pos: usize,
}
#[derive(Clone)]
pub struct Stat {
    pub name: String,
    pub dir: bool,
    pub size: u64,
}

pub struct Fs {
    app: App,
    /// Dossier des périphériques simulés (ux0, ur0…).
    root: PathBuf,
    temp: bool,
    pub title_id: String,
    pub handles: BTreeMap<u32, Handle>,
    pub dirs: BTreeMap<u32, Dir>,
    cache: BTreeMap<String, Arc<Vec<u8>>>,
}

pub const ENOENT: u32 = 0x8001_0002;
pub const EBADF: u32 = 0x8001_0009;
pub const EEXIST: u32 = 0x8001_0011;
pub const ENOTDIR: u32 = 0x8001_0014;
pub const EISDIR: u32 = 0x8001_0015;
pub const EINVAL: u32 = 0x8001_0016;
pub const EROFS: u32 = 0x8001_001E;
pub const EIO: u32 = 0x8001_0005;
pub const ENOTEMPTY: u32 = 0x8001_005A;

/// Où mène un chemin de la console.
enum Place {
    App(String),
    Host(PathBuf),
    Tty,
}

impl Drop for Fs {
    fn drop(&mut self) {
        if self.temp {
            self.handles.clear();
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
}

impl Fs {
    pub fn new(dir: Option<&Path>) -> Fs {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let (root, temp) = match dir {
            Some(d) => (d.join("vita"), false),
            None => (std::env::temp_dir().join(format!("romcloud-vita-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed))), true),
        };
        Fs { app: App::None, root, temp, title_id: "HOMEBREW0".into(), handles: BTreeMap::new(), dirs: BTreeMap::new(), cache: BTreeMap::new() }
    }

    /// Ouvre l'application ; rend l'exécutable.
    pub fn open_app(&mut self, path: &Path) -> Result<Vec<u8>, String> {
        if path.is_dir() {
            let p = path.join("eboot.bin");
            let d = std::fs::read(&p).map_err(|e| format!("{} : {e}", p.display()))?;
            self.app = App::Dir(path.to_path_buf());
            return Ok(d);
        }
        let mut f = std::fs::File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let mut h = [0u8; 8];
        let n = f.read(&mut h).unwrap_or(0);
        if let Some(m) = loader::refuse(&h[..n]) {
            return Err(m.into());
        }
        if h.starts_with(b"PK\x03\x04") {
            let mut z = Zip::open(path)?;
            let name = z.entries.keys().filter(|k| *k == "eboot.bin" || k.ends_with("/eboot.bin")).min_by_key(|k| k.len()).cloned().ok_or("archive sans eboot.bin")?;
            let d = z.read(&name).ok_or("eboot.bin illisible dans l'archive")?;
            self.app = App::Zip(z, name[..name.len() - 9].to_string());
            return Ok(d);
        }
        let d = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
        // Exécutable à côté de ses données : le dossier sert d'application.
        match path.file_name().and_then(|n| n.to_str()) {
            Some("eboot.bin") => self.app = App::Dir(path.parent().unwrap_or(Path::new(".")).to_path_buf()),
            _ => self.app = App::Mem([("eboot.bin".to_string(), Arc::new(d.clone()))].into()),
        }
        Ok(d)
    }

    pub fn app_file(&mut self, name: &str) -> Option<Arc<Vec<u8>>> {
        if let Some(d) = self.cache.get(name) {
            return Some(d.clone());
        }
        let d = match &mut self.app {
            App::None => return None,
            App::Dir(p) => Arc::new(std::fs::read(find_nocase(p, name)?).ok()?),
            App::Zip(z, prefix) => {
                let full = format!("{prefix}{name}");
                let key = z.entries.keys().find(|k| k.eq_ignore_ascii_case(&full))?.clone();
                Arc::new(z.read(&key)?)
            }
            App::Mem(m) => m.get(name)?.clone(),
        };
        self.cache.insert(name.to_string(), d.clone());
        Some(d)
    }

    fn place(&self, path: &str) -> Option<Place> {
        let (dev, rest) = path.split_once(':').unwrap_or(("app0", path));
        // Chemin simplifié ; « .. » ne sort jamais du périphérique.
        let mut parts: Vec<&str> = Vec::new();
        for p in rest.split(['/', '\\']) {
            match p {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                // Noms que l'appareil ne pourrait pas écrire.
                p if p.contains([':', '*', '?', '"', '<', '>', '|', '\0']) => return None,
                p => parts.push(p),
            }
        }
        let dev = dev.to_ascii_lowercase();
        match dev.as_str() {
            "app0" => Some(Place::App(parts.join("/"))),
            "tty0" | "tty1" => Some(Place::Tty),
            "ux0" if parts.len() >= 2 && parts[0].eq_ignore_ascii_case("app") && parts[1].eq_ignore_ascii_case(&self.title_id) => Some(Place::App(parts[2..].join("/"))),
            "ux0" | "ur0" | "uma0" | "imc0" | "xmc0" | "ud0" | "vs0" | "os0" | "grw0" | "gro0" | "savedata0" | "savedata1" | "addcont0" | "cache0" | "music0" | "photo0" | "host0" | "pd0" | "sa0" | "tm0" | "vd0" => {
                let mut p = self.root.join(if dev == "savedata0" { format!("savedata/{}", self.title_id) } else { dev });
                for x in parts {
                    p.push(x);
                }
                Some(Place::Host(p))
            }
            _ => None,
        }
    }

    fn app_list(&self, dir: &str) -> Option<Vec<Stat>> {
        let mut out: BTreeMap<String, Stat> = BTreeMap::new();
        match &self.app {
            App::None => return None,
            App::Dir(p) => {
                let p = find_nocase(p, dir)?;
                for e in std::fs::read_dir(p).ok()?.flatten() {
                    let m = e.metadata().ok()?;
                    let name = e.file_name().to_string_lossy().into_owned();
                    out.insert(name.clone(), Stat { name, dir: m.is_dir(), size: m.len() });
                }
            }
            App::Zip(z, prefix) => {
                let base = if dir.is_empty() { prefix.clone() } else { format!("{prefix}{dir}/") };
                for (k, v) in &z.entries {
                    let Some(r) = k.get(..base.len()).filter(|s| s.eq_ignore_ascii_case(&base)).map(|_| &k[base.len()..]) else { continue };
                    let (name, d) = match r.split_once('/') {
                        Some((a, _)) => (a, true),
                        None => (r, false),
                    };
                    if !name.is_empty() {
                        out.insert(name.into(), Stat { name: name.into(), dir: d, size: if d { 0 } else { v.2 as u64 } });
                    }
                }
                if out.is_empty() && !dir.is_empty() {
                    return None;
                }
            }
            App::Mem(m) => {
                if !dir.is_empty() {
                    return None;
                }
                for (k, v) in m {
                    out.insert(k.clone(), Stat { name: k.clone(), dir: false, size: v.len() as u64 });
                }
            }
        }
        Some(out.into_values().collect())
    }

    pub fn stat(&mut self, path: &str) -> Result<Stat, u32> {
        match self.place(path).ok_or(ENOENT)? {
            Place::Tty => Ok(Stat { name: "tty0".into(), dir: false, size: 0 }),
            Place::App(p) => {
                if p.is_empty() {
                    return Ok(Stat { name: String::new(), dir: true, size: 0 });
                }
                let (dir, name) = p.rsplit_once('/').unwrap_or(("", &p));
                let l = self.app_list(dir).ok_or(ENOENT)?;
                l.into_iter().find(|s| s.name.eq_ignore_ascii_case(name)).ok_or(ENOENT)
            }
            Place::Host(p) => {
                // La racine d'un périphérique existe toujours.
                if path.trim_end_matches('/').ends_with(':') {
                    return Ok(Stat { name: String::new(), dir: true, size: 0 });
                }
                let m = std::fs::metadata(&p).map_err(|_| ENOENT)?;
                Ok(Stat { name: p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), dir: m.is_dir(), size: m.len() })
            }
        }
    }

    pub fn open(&mut self, path: &str, flags: u32) -> Result<Handle, u32> {
        let (rd, wr, append, creat, trunc, excl) = (flags & 1 != 0, flags & 2 != 0, flags & 0x100 != 0, flags & 0x200 != 0, flags & 0x400 != 0, flags & 0x800 != 0);
        let data = match self.place(path).ok_or(ENOENT)? {
            Place::Tty => Data::Tty,
            Place::App(p) => {
                if self.stat(path)?.dir {
                    return Err(EISDIR);
                }
                if wr {
                    return Err(EROFS);
                }
                Data::Mem(self.app_file(&p).ok_or(ENOENT)?)
            }
            Place::Host(p) => {
                if p.is_dir() {
                    return Err(EISDIR);
                }
                if creat && excl && p.exists() {
                    return Err(EEXIST);
                }
                let top = p.parent() == Some(&self.root) || p.parent().and_then(Path::parent) == Some(&self.root);
                if creat && top {
                    let _ = std::fs::create_dir_all(p.parent().unwrap());
                }
                let f = std::fs::OpenOptions::new().read(rd || !wr).write(wr).create(creat && wr).truncate(trunc && wr).open(&p).map_err(|_| ENOENT)?;
                Data::File(f)
            }
        };
        let mut h = Handle { data, pos: 0, flags, path: path.into() };
        if append {
            h.pos = h.len();
        }
        Ok(h)
    }

    pub fn mkdir(&mut self, path: &str) -> Result<(), u32> {
        match self.place(path).ok_or(ENOENT)? {
            Place::Host(p) => {
                if p.exists() {
                    return Err(EEXIST);
                }
                // Les périphériques existent toujours.
                if p.parent().and_then(Path::parent) == Some(&self.root) || p.parent() == Some(&self.root) || p.parent().is_some_and(|d| d.exists()) || path.to_ascii_lowercase().starts_with("ux0:data") {
                    std::fs::create_dir_all(&p).map_err(|_| EIO)
                } else {
                    Err(ENOENT)
                }
            }
            Place::App(_) => Err(if self.stat(path).is_ok() { EEXIST } else { EROFS }),
            Place::Tty => Err(EINVAL),
        }
    }
    pub fn remove(&mut self, path: &str, dir: bool) -> Result<(), u32> {
        match self.place(path).ok_or(ENOENT)? {
            Place::Host(p) => {
                let m = std::fs::metadata(&p).map_err(|_| ENOENT)?;
                match (dir, m.is_dir()) {
                    (true, true) => std::fs::remove_dir(&p).map_err(|_| ENOTEMPTY),
                    (false, false) => std::fs::remove_file(&p).map_err(|_| EIO),
                    (true, false) => Err(ENOTDIR),
                    _ => Err(EISDIR),
                }
            }
            _ => Err(EROFS),
        }
    }
    pub fn rename(&mut self, a: &str, b: &str) -> Result<(), u32> {
        match (self.place(a).ok_or(ENOENT)?, self.place(b).ok_or(ENOENT)?) {
            (Place::Host(x), Place::Host(y)) => {
                if !x.exists() {
                    return Err(ENOENT);
                }
                if y.exists() {
                    return Err(EEXIST);
                }
                std::fs::rename(x, y).map_err(|_| EIO)
            }
            _ => Err(EROFS),
        }
    }
    pub fn list(&mut self, path: &str) -> Result<Vec<Stat>, u32> {
        match self.place(path).ok_or(ENOENT)? {
            Place::App(p) => {
                if !self.stat(path)?.dir {
                    return Err(ENOTDIR);
                }
                self.app_list(&p).ok_or(ENOENT)
            }
            Place::Host(p) => {
                let root = path.trim_end_matches('/').ends_with(':');
                let Ok(rd) = std::fs::read_dir(&p) else {
                    return if root { Ok(Vec::new()) } else { Err(if p.exists() { ENOTDIR } else { ENOENT }) };
                };
                let mut v: Vec<Stat> = rd.flatten().filter_map(|e| e.metadata().ok().map(|m| Stat { name: e.file_name().to_string_lossy().into_owned(), dir: m.is_dir(), size: m.len() })).collect();
                v.sort_by(|a, b| a.name.cmp(&b.name));
                Ok(v)
            }
            Place::Tty => Err(ENOTDIR),
        }
    }
    pub fn create_dir_all(&mut self, path: &str) {
        if let Some(Place::Host(p)) = self.place(path) {
            let _ = std::fs::create_dir_all(p);
        }
    }
    /// Contenu complet d'un fichier.
    pub fn slurp(&mut self, path: &str) -> Option<Vec<u8>> {
        let mut h = self.open(path, 1).ok()?;
        let mut d = vec![0; h.len() as usize];
        let n = h.read_at(0, &mut d);
        d.truncate(n);
        Some(d)
    }
}

/// Chemin dans un dossier, sans égard à la casse.
fn find_nocase(root: &Path, name: &str) -> Option<PathBuf> {
    let mut p = root.to_path_buf();
    for part in name.split('/').filter(|x| !x.is_empty()) {
        let direct = p.join(part);
        if direct.exists() {
            p = direct;
            continue;
        }
        let e = std::fs::read_dir(&p).ok()?.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(part))?;
        p = e.path();
    }
    p.exists().then_some(p)
}

impl Handle {
    pub fn len(&self) -> u64 {
        match &self.data {
            Data::Mem(d) => d.len() as u64,
            Data::File(f) => f.metadata().map_or(0, |m| m.len()),
            Data::Tty => 0,
        }
    }
    pub fn read_at(&mut self, pos: u64, b: &mut [u8]) -> usize {
        match &mut self.data {
            Data::Mem(d) => {
                let at = (pos as usize).min(d.len());
                let n = b.len().min(d.len() - at);
                b[..n].copy_from_slice(&d[at..at + n]);
                n
            }
            Data::File(f) => {
                if f.seek(SeekFrom::Start(pos)).is_err() {
                    return 0;
                }
                let mut n = 0;
                while n < b.len() {
                    match f.read(&mut b[n..]) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => n += k,
                    }
                }
                n
            }
            Data::Tty => 0,
        }
    }
    pub fn write_at(&mut self, pos: u64, b: &[u8]) -> Result<usize, u32> {
        match &mut self.data {
            Data::Mem(_) => Err(EROFS),
            Data::File(f) => f.seek(SeekFrom::Start(pos)).and_then(|_| f.write_all(b)).map(|_| b.len()).map_err(|_| EBADF),
            Data::Tty => Ok(b.len()),
        }
    }
}

/// Table de PARAM.SFO : clé → valeur (texte).
pub fn sfo(d: &[u8]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if !d.starts_with(b"\0PSF") || d.len() < 20 {
        return out;
    }
    let u32_ = |o: usize| d.get(o..o + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let (keys, vals, n) = (u32_(8), u32_(12), u32_(16));
    for i in 0..n.min(256) {
        let e = 20 + 16 * i;
        let ko = keys + (u32_(e) & 0xFFFF);
        let (fmt, len, vo) = (u32_(e) >> 16, u32_(e + 4), vals + u32_(e + 12));
        let Some(k) = d.get(ko..) else { break };
        let k = String::from_utf8_lossy(&k[..k.iter().position(|&c| c == 0).unwrap_or(0)]).into_owned();
        let Some(v) = d.get(vo..vo.saturating_add(len)) else { continue };
        let s = if fmt == 0x0404 { u32_(vo).to_string() } else { String::from_utf8_lossy(v).trim_end_matches('\0').to_string() };
        out.insert(k, s);
    }
    out
}
