//! Contenu d'un titre : dossier (code, content, meta), programme seul (rpx, elf), archive WUHB ou zip d'un dossier.
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone)]
pub enum Src {
    Host(PathBuf),
    /// Partie d'un fichier : (fichier, début, longueur).
    Part(Arc<PathBuf>, u64, u64),
    /// Entrée d'une archive zip, décompressée à l'ouverture.
    Zip(Arc<crate::arcade::romset::RomSet>, usize),
}

#[derive(Clone, Default)]
pub struct Content {
    /// Fichiers : chemin en minuscules (« content/a/b ») → (chemin d'origine, taille, source).
    pub files: BTreeMap<String, (String, u64, Src)>,
    pub title: String,
    /// Chemin du programme principal.
    pub rpx: String,
    pub title_id: u64,
}

pub fn read_src(s: &Src) -> Option<Vec<u8>> {
    match s {
        Src::Host(p) => std::fs::read(p).ok(),
        Src::Part(p, o, n) => {
            let mut f = std::fs::File::open(&**p).ok()?;
            f.seek(SeekFrom::Start(*o)).ok()?;
            let mut v = vec![0; *n as usize];
            f.read_exact(&mut v).ok()?;
            Some(v)
        }
        Src::Zip(z, i) => z.read(&z.entries[*i]).ok(),
    }
}

/// Message clair pour les formats protégés : ni clé ni déchiffrement ici.
pub fn protected(path: &Path, head: &[u8]) -> Option<String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let what = if head.starts_with(b"WUX0") || ext == "wux" {
        "image de disque WUX"
    } else if head.starts_with(b"WUP-") || ext == "wud" {
        "image de disque WUD"
    } else if ext == "wua" {
        return Some("archive WUA : format non géré, extraire le titre (dossiers code, content, meta)".into());
    } else if matches!(ext.as_str(), "app" | "h3" | "tmd" | "tik") {
        "titre NUS"
    } else {
        return None;
    };
    Some(format!("{what} : contenu chiffré, non géré. Donner un titre déjà déchiffré (dossiers code, content, meta) ou un programme libre (rpx, wuhb, elf)."))
}

impl Content {
    fn add(&mut self, path: &str, size: u64, s: Src) {
        self.files.insert(path.to_lowercase(), (path.to_string(), size, s));
    }
    fn add_dir(&mut self, base: &Path, rel: &str) {
        let Ok(rd) = std::fs::read_dir(base) else { return };
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            let p = if rel.is_empty() { n } else { format!("{rel}/{n}") };
            match e.file_type() {
                Ok(t) if t.is_dir() => self.add_dir(&e.path(), &p),
                Ok(_) => self.add(&p, e.metadata().map_or(0, |m| m.len()), Src::Host(e.path())),
                _ => {}
            }
        }
    }

    pub fn open(path: &Path) -> Result<Content, String> {
        let mut c = Content { title: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), title_id: 0x0005_000E_1010_0000, ..Default::default() };
        if path.is_dir() {
            c.add_dir(path, "");
            return c.finish(path);
        }
        let mut head = [0u8; 16];
        let mut f = std::fs::File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let n = f.read(&mut head).unwrap_or(0);
        if let Some(m) = protected(path, &head[..n]) {
            return Err(m);
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if head.starts_with(b"WUHB") {
            c.wuhb(path, &mut f)?;
        } else if head.starts_with(b"PK\x03\x04") {
            if f.metadata().map_or(0, |m| m.len()) > 1 << 30 {
                return Err("zip de plus de 1 Go : extraire le titre dans un dossier".into());
            }
            let z = Arc::new(crate::arcade::romset::RomSet::from_zip(std::fs::read(path).map_err(|e| e.to_string())?)?);
            // Dossier du titre : celui qui contient code/.
            let root = z.entries.iter().find_map(|e| e.name.find("code/").filter(|&i| i == 0 || e.name.as_bytes()[i - 1] == b'/').map(|i| e.name[..i].to_string()));
            for (i, e) in z.entries.iter().enumerate() {
                match &root {
                    Some(r) => {
                        if let Some(p) = e.name.strip_prefix(r.as_str()) {
                            c.add(p, e.size as u64, Src::Zip(z.clone(), i));
                        }
                    }
                    None => {
                        let n = e.name.rsplit('/').next().unwrap_or(&e.name).to_lowercase();
                        if let Some(m) = protected(Path::new(&n), &[]) {
                            return Err(m);
                        }
                        if n.ends_with(".rpx") || n.ends_with(".elf") {
                            c.add(&format!("code/{n}"), e.size as u64, Src::Zip(z.clone(), i));
                        }
                    }
                }
            }
        } else if head.starts_with(b"\x7fELF") {
            let parent = path.parent().unwrap_or(Path::new("."));
            // Programme dans le dossier code d'un titre complet ?
            let root = parent.parent().filter(|r| parent.file_name().is_some_and(|n| n.eq_ignore_ascii_case("code")) && r.join("content").is_dir());
            match root {
                Some(r) => {
                    c.add_dir(r, "");
                    c.rpx = format!("code/{name}").to_lowercase();
                }
                None => {
                    c.add(&format!("code/{name}"), f.metadata().map_or(0, |m| m.len()), Src::Host(path.to_path_buf()));
                    // Contenu posé à côté.
                    let d = parent.join("content");
                    if d.is_dir() {
                        c.add_dir(&d, "content");
                    }
                }
            }
        } else {
            return Err(format!("{} : ni programme Wii U (rpx, elf, wuhb), ni dossier de titre déchiffré", path.display()));
        }
        c.finish(path)
    }

    /// WUHB : RomFS gros-boutiste (tables de dossiers et de fichiers).
    fn wuhb(&mut self, path: &Path, f: &mut std::fs::File) -> Result<(), String> {
        let mut at = |o: u64, n: usize| -> Result<Vec<u8>, String> {
            if n > 64 << 20 {
                return Err("WUHB abîmé".into());
            }
            let mut b = vec![0; n];
            f.seek(SeekFrom::Start(o)).map_err(|e| e.to_string())?;
            f.read_exact(&mut b).map_err(|_| "WUHB tronqué")?;
            Ok(b)
        };
        let h = at(0, 0x50)?;
        let q = |b: &[u8], o: usize| b.get(o..o + 8).map_or(0, |x| u64::from_be_bytes(x.try_into().unwrap()));
        let w = |b: &[u8], o: usize| b.get(o..o + 4).map_or(0, |x| u32::from_be_bytes(x.try_into().unwrap()));
        let dirs = at(q(&h, 0x18), q(&h, 0x20) as usize)?;
        let files = at(q(&h, 0x38), q(&h, 0x40) as usize)?;
        let data = q(&h, 0x48);
        let p = Arc::new(path.to_path_buf());
        let mut todo = vec![(0u32, String::new())];
        let mut guard = 0;
        while let Some((d, name)) = todo.pop() {
            let mut fi = w(&dirs, d as usize + 12);
            while fi != u32::MAX && guard < 100_000 {
                guard += 1;
                let o = fi as usize;
                let (fo, n, l) = (q(&files, o + 8), q(&files, o + 16), w(&files, o + 28) as usize);
                let nm = String::from_utf8_lossy(files.get(o + 32..(o + 32).saturating_add(l)).unwrap_or(&[])).into_owned();
                self.add(&format!("{name}{nm}"), n, Src::Part(p.clone(), data + fo, n));
                fi = w(&files, o + 4);
            }
            let mut c = w(&dirs, d as usize + 8);
            while c != u32::MAX && guard < 100_000 {
                guard += 1;
                let o = c as usize;
                let l = w(&dirs, o + 20) as usize;
                let nm = String::from_utf8_lossy(dirs.get(o + 24..(o + 24).saturating_add(l)).unwrap_or(&[])).into_owned();
                todo.push((c, format!("{name}{nm}/")));
                c = w(&dirs, o + 4);
            }
        }
        Ok(())
    }

    fn finish(mut self, path: &Path) -> Result<Content, String> {
        let text = |c: &Content, k: &str| c.files.get(k).and_then(|f| read_src(&f.2)).map(|b| String::from_utf8_lossy(&b).into_owned());
        if self.rpx.is_empty() {
            // cos.xml nomme le programme ; sinon le premier rpx (ou elf) de code/.
            let cos = text(&self, "code/cos.xml").unwrap_or_default();
            let arg = cos.split("<argstr").nth(1).and_then(|s| s.split('>').nth(1)).and_then(|s| s.split('<').next()).and_then(|s| s.split_whitespace().next()).unwrap_or("").to_lowercase();
            let by = format!("code/{arg}");
            self.rpx = if !arg.is_empty() && self.files.contains_key(&by) {
                by
            } else {
                let pick = |ext: &str| self.files.keys().find(|k| k.starts_with("code/") && k.ends_with(ext)).cloned();
                match pick(".rpx").or_else(|| pick(".elf")) {
                    Some(k) => k,
                    None => return Err(self.files.keys().find_map(|k| protected(Path::new(k), &[])).unwrap_or_else(|| format!("{} : aucun programme (code/*.rpx)", path.display()))),
                }
            };
        }
        if let Some(x) = text(&self, "meta/meta.xml") {
            let tag = |t: &str| x.split(&format!("<{t} ")).nth(1).and_then(|s| s.split('>').nth(1)).and_then(|s| s.split('<').next()).map(|s| s.replace('\n', " ")).filter(|s| !s.is_empty());
            if let Some(t) = tag("longname_fr").or_else(|| tag("longname_en")) {
                self.title = t;
            }
            if let Some(i) = tag("title_id").and_then(|t| u64::from_str_radix(t.trim(), 16).ok()) {
                self.title_id = i;
            }
        }
        if let Some(t) = text(&self, "meta/meta.ini").and_then(|x| x.lines().find_map(|l| l.strip_prefix("longname=").map(str::to_string))).filter(|s| !s.is_empty()) {
            self.title = t;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Formats chiffrés : refusés avec un message, sans lecture du contenu.
    #[test]
    fn formats_chiffres() {
        let d = std::env::temp_dir().join(format!("wiiu-fs-{}", std::process::id()));
        std::fs::create_dir_all(d.join("nus")).unwrap();
        for (n, b) in [("a.wud", &b"WUP-P-ABCD"[..]), ("b.wux", b"WUX0\x2E\xD0\x99\x10"), ("c.app", b"\0\0\0\0"), ("title.tmd", b"\0"), ("x.bin", b"WUX0....")] {
            let p = d.join(n);
            std::fs::write(&p, b).unwrap();
            let e = Content::open(&p).err().unwrap();
            assert!(e.contains("chiffré"), "{n} : {e}");
        }
        std::fs::write(d.join("nus/00000000.app"), b"x").unwrap();
        assert!(Content::open(&d.join("nus")).err().unwrap().contains("chiffré"));
        std::fs::write(d.join("z.txt"), b"rien").unwrap();
        assert!(Content::open(&d.join("z.txt")).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
