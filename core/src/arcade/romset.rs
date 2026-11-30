//! Jeux de ROM d'arcade : archives zip (lues ici : ZIP, deflate, CRC-32), recherche de l'archive du système
//! à côté du jeu, ROM retrouvées par leur CRC (le nom des fichiers varie d'une collection à l'autre).
use std::path::{Path, PathBuf};

/// Fichier d'une archive, décompressé à la demande.
#[derive(Clone)]
pub struct Entry {
    pub name: String,
    pub crc: u32,
    pub size: usize,
    method: u16,
    data: std::ops::Range<usize>,
    archive: usize,
}

#[derive(Default)]
pub struct RomSet {
    archives: Vec<Vec<u8>>,
    pub entries: Vec<Entry>,
    /// Remarques du chargement (ROM absentes, CRC différents).
    pub notes: Vec<String>,
}

impl RomSet {
    pub fn from_zip(data: Vec<u8>) -> Result<RomSet, String> {
        let mut s = RomSet::default();
        s.add_zip(data)?;
        Ok(s)
    }

    /// Ajoute les fichiers d'une autre archive (système, jeu parent) ; ceux déjà là passent d'abord.
    pub fn add_zip(&mut self, data: Vec<u8>) -> Result<(), String> {
        let u16_at = |i: usize| data.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize).ok_or("archive tronquée");
        let u32_at = |i: usize| data.get(i..i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or("archive tronquée");
        // Fin du répertoire central : cherchée depuis la fin (un commentaire peut suivre).
        let end = (0..=data.len().saturating_sub(22)).rev().take(66_000).find(|&i| data[i..].starts_with(b"PK\x05\x06")).ok_or("ce n'est pas une archive zip")?;
        let count = u16_at(end + 10)?;
        let mut at = u32_at(end + 16)? as usize;
        let archive = self.archives.len();
        for _ in 0..count {
            if u32_at(at)? != 0x0201_4B50 {
                return Err("répertoire de l'archive illisible".into());
            }
            let (flags, method) = (u16_at(at + 8)?, u16_at(at + 10)? as u16);
            let (crc, packed, size) = (u32_at(at + 16)?, u32_at(at + 20)? as usize, u32_at(at + 24)? as usize);
            let (n, x, c) = (u16_at(at + 28)?, u16_at(at + 30)?, u16_at(at + 32)?);
            let local = u32_at(at + 42)? as usize;
            let name = String::from_utf8_lossy(data.get(at + 46..at + 46 + n).ok_or("archive tronquée")?).into_owned();
            at += 46 + n + x + c;
            if name.ends_with('/') {
                continue;
            }
            if flags & 1 != 0 {
                self.notes.push(format!("{name} : chiffré, ignoré"));
                continue;
            }
            let start = local + 30 + u16_at(local + 26)? + u16_at(local + 28)?;
            if start + packed > data.len() {
                return Err("archive tronquée".into());
            }
            self.entries.push(Entry { name, crc, size, method, data: start..start + packed, archive });
        }
        self.archives.push(data);
        Ok(())
    }

    pub fn read(&self, e: &Entry) -> Result<Vec<u8>, String> {
        let raw = &self.archives[e.archive][e.data.clone()];
        let out = match e.method {
            0 => raw.to_vec(),
            8 => inflate(raw, e.size).ok_or_else(|| format!("{} : données compressées abîmées", e.name))?,
            m => return Err(format!("{} : compression {m} non gérée", e.name)),
        };
        if out.len() != e.size || crc32(&out) != e.crc {
            return Err(format!("{} : CRC faux, fichier abîmé", e.name));
        }
        Ok(out)
    }

    pub fn by_crc(&self, crc: u32) -> Option<&Entry> {
        self.entries.iter().find(|e| e.crc == crc)
    }
    pub fn by_name(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name.rsplit('/').next().unwrap_or("").eq_ignore_ascii_case(name))
    }

    /// ROM décrite dans un pilote : par CRC, sinon par nom (noté : contenu différent de celui attendu).
    pub fn rom(&mut self, name: &str, size: usize, crc: u32) -> Result<Vec<u8>, String> {
        if let Some(e) = self.by_crc(crc) {
            return self.read(&e.clone());
        }
        let Some(e) = self.by_name(name).cloned() else { return Err(format!("ROM absente : {name} (CRC {crc:08x})")) };
        self.notes.push(format!("{name} : CRC {:08x} au lieu de {crc:08x}", e.crc));
        let mut d = self.read(&e)?;
        d.resize(size, 0xFF);
        Ok(d)
    }

    /// Ajoute l'archive `file` (neogeo.zip, jeu parent) trouvée près du jeu ; vrai si trouvée.
    pub fn add_near(&mut self, file: &str, dirs: &[PathBuf]) -> bool {
        for d in dirs {
            let p = d.join(file);
            if let Ok(data) = std::fs::read(&p) {
                match self.add_zip(data) {
                    Ok(()) => return true,
                    Err(e) => self.notes.push(format!("{} : {e}", p.display())),
                }
            }
        }
        false
    }
}

/// Dossiers où chercher l'archive du système : celui du jeu, puis les dossiers de BIOS au-dessus.
pub fn search_dirs(rom: Option<&Path>, dir: Option<&Path>) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("ARCADE_BIOS") {
        v.push(PathBuf::from(d));
    }
    v.extend(crate::system::bios_dir());
    v.extend(dir.map(Path::to_path_buf));
    let mut up = rom.and_then(Path::parent);
    for _ in 0..4 {
        let Some(d) = up else { break };
        v.push(d.to_path_buf());
        for s in ["_bios", "bios", "system", "_bios/fbneo"] {
            v.push(d.join(s));
        }
        up = d.parent();
    }
    v
}

pub fn crc32(data: &[u8]) -> u32 {
    static T: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = T.get_or_init(|| {
        std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }))
    });
    !data.iter().fold(!0u32, |c, &b| t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8))
}

/// Table de Huffman : pour chaque code de 15 bits au plus, (symbole, longueur).
struct Huff {
    /// 9 premiers bits (lus à l'envers) → symbole << 4 | longueur, 0 si le code est plus long.
    fast: Vec<u16>,
    count: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn new(len: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in len {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut first = [0u16; 16];
        let mut code = [0u16; 16];
        for i in 1..16 {
            first[i] = first[i - 1] + count[i - 1];
            code[i] = (code[i - 1] + count[i - 1]) << 1;
        }
        let mut symbols = vec![0u16; len.len()];
        let mut fast = vec![0u16; 512];
        for (s, &l) in len.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as usize;
            symbols[first[l] as usize] = s as u16;
            first[l] += 1;
            let c = code[l];
            code[l] += 1;
            if l <= 9 {
                let rev = (c.reverse_bits() >> (16 - l)) as usize;
                for i in (rev..512).step_by(1 << l) {
                    fast[i] = (s as u16) << 4 | l as u16;
                }
            }
        }
        Huff { fast, count, symbols }
    }
}

struct Bits<'a> {
    d: &'a [u8],
    at: usize,
    hold: u64,
    n: u32,
}

impl Bits<'_> {
    fn fill(&mut self) {
        while self.n <= 48 {
            self.hold |= (self.d.get(self.at).copied().unwrap_or(0) as u64) << self.n;
            self.at += 1;
            self.n += 8;
        }
    }
    fn get(&mut self, n: u32) -> u32 {
        self.fill();
        let v = (self.hold & ((1u64 << n) - 1)) as u32;
        self.hold >>= n;
        self.n -= n;
        v
    }
    fn sym(&mut self, h: &Huff) -> Option<u32> {
        self.fill();
        let f = h.fast[(self.hold & 511) as usize];
        if f != 0 {
            self.hold >>= f & 15;
            self.n -= (f & 15) as u32;
            return Some((f >> 4) as u32);
        }
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for l in 1..16 {
            code |= (self.hold & 1) as i32;
            self.hold >>= 1;
            self.n -= 1;
            let c = h.count[l] as i32;
            if code - c < first {
                return h.symbols.get((index + code - first) as usize).map(|&s| s as u32);
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        None
    }
}

/// Données « deflate » décompressées (`size` : taille attendue).
pub fn inflate(d: &[u8], size: usize) -> Option<Vec<u8>> {
    const LB: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LX: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DB: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let mut b = Bits { d, at: 0, hold: 0, n: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(size);
    loop {
        let last = b.get(1) != 0;
        match b.get(2) {
            0 => {
                let k = b.n & 7;
                b.get(k);
                let len = b.get(16) as usize;
                b.get(16);
                for _ in 0..len {
                    out.push(b.get(8) as u8);
                }
            }
            kind @ (1 | 2) => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [8u8; 288];
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    (Huff::new(&l), Huff::new(&[5; 30]))
                } else {
                    let (nl, nd, nc) = (b.get(5) as usize + 257, b.get(5) as usize + 1, b.get(4) as usize + 4);
                    let mut cl = [0u8; 19];
                    for &o in &ORDER[..nc] {
                        cl[o] = b.get(3) as u8;
                    }
                    let ch = Huff::new(&cl);
                    let mut l = Vec::with_capacity(nl + nd);
                    while l.len() < nl + nd {
                        match b.sym(&ch)? {
                            s @ 0..=15 => l.push(s as u8),
                            16 => {
                                let v = *l.last()?;
                                let n = 3 + b.get(2) as usize;
                                l.resize(l.len() + n, v);
                            }
                            17 => {
                                let n = 3 + b.get(3) as usize;
                                l.resize(l.len() + n, 0);
                            }
                            _ => {
                                let n = 11 + b.get(7) as usize;
                                l.resize(l.len() + n, 0);
                            }
                        }
                    }
                    (Huff::new(&l[..nl]), Huff::new(&l[nl..nl + nd]))
                };
                loop {
                    match b.sym(&lit)? as usize {
                        s @ 0..=255 => out.push(s as u8),
                        256 => break,
                        s => {
                            let s = s - 257;
                            let len = *LB.get(s)? as usize + b.get(LX[s] as u32) as usize;
                            let ds = b.sym(&dist)? as usize;
                            let x = if ds < 4 { 0 } else { ds as u32 / 2 - 1 };
                            let off = *DB.get(ds)? as usize + b.get(x) as usize;
                            let from = out.len().checked_sub(off)?;
                            for i in 0..len {
                                let v = out[from + i];
                                out.push(v);
                            }
                        }
                    }
                }
            }
            _ => return None,
        }
        if last {
            return Some(out);
        }
        if b.at > d.len() + 16 {
            return None;
        }
    }
}
