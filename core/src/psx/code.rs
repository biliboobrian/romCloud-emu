//! Blocs traduits : tables d'accès direct (adresse → fonction), oubli du code réécrit, et cache sur disque.
//!
//! Un bloc retraduit avec le même contenu reprend le code déjà fait (`known`) : le code chargé du disque
//! par le jeu revient souvent identique.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::bus::{fetch_word, LINE_SHIFT, RAM_SIZE};
use super::recomp::{self, Variant};
use crate::jit::{BlockFn, Jit};

/// Entrées d'une tranche de 1 Mo d'adresses.
const BANK: usize = 0x4_0000;

/// Code déjà traduit pour une adresse : contenu qu'il suppose.
struct Known {
    words: usize,
    hash: u64,
    peeks: Vec<(u32, u32)>,
    f: usize,
    bytes: Vec<u8>,
}

pub struct CodeMap {
    /// Tables : 3 segments × 2 Mo de RAM, puis 2 segments de BIOS, puis la table vide.
    tables: Vec<usize>,
    banks: Vec<*const usize>,
    miss_banks: Vec<*const usize>,
    miss: usize,
    variants: HashMap<(u32, Variant), usize>,
    line_blocks: Vec<Vec<(u32, Variant)>>,
    /// Lignes de RAM qui portent du code traduit, et mots de code exacts.
    pub lines: Vec<u8>,
    words: Vec<u32>,
    pub invalidations: u64,
    /// Essais : appels du noyau vus un par un par la machine.
    pub tty: bool,
}

// SAFETY : les pointeurs visent `tables`, qui appartient à la même structure (jamais réallouée).
unsafe impl Send for CodeMap {}

impl CodeMap {
    pub fn new(miss: usize) -> CodeMap {
        let tables = vec![miss; BANK * 9];
        let at = |k: usize| unsafe { tables.as_ptr().add(BANK * k) };
        let mut banks = vec![at(8); 4096];
        for (seg, base) in [(0usize, 0usize), (1, 0x800), (2, 0xA00)] {
            for m in 0..8 {
                banks[base + m] = at(seg * 2 + (m & 1));
            }
        }
        banks[0x9FC] = at(6);
        banks[0xBFC] = at(7);
        let miss_banks = vec![at(8); 4096];
        CodeMap { tables, banks, miss_banks, miss, variants: HashMap::new(), line_blocks: vec![Vec::new(); RAM_SIZE >> LINE_SHIFT], lines: vec![0; RAM_SIZE >> LINE_SHIFT], words: vec![0; RAM_SIZE / 4 / 32], invalidations: 0, tty: false }
    }

    pub fn banks(&self, isolated: bool) -> *const *const usize {
        if isolated { &self.miss_banks } else { &self.banks }.as_ptr()
    }

    /// Place de l'adresse dans les tables ; None : pas de code direct à cette adresse.
    fn slot(&self, pc: u32) -> Option<usize> {
        if self.tty && matches!(pc & 0x1FFF_FFFF, 0xA0 | 0xB0 | 0x3_0000) {
            return None;
        }
        let b = self.banks[(pc >> 20) as usize];
        // SAFETY : les deux pointeurs sont dans `tables`.
        let k = unsafe { b.offset_from(self.tables.as_ptr()) } as usize;
        (k < BANK * 8).then_some(k + ((pc >> 2) as usize & (BANK - 1)))
    }

    #[inline]
    pub fn get(&self, pc: u32, var: Variant) -> Option<usize> {
        let f = if var == Variant::default() {
            match self.slot(pc) {
                Some(i) => self.tables[i],
                None => return None,
            }
        } else {
            return self.variants.get(&(pc, var)).copied();
        };
        (f != self.miss).then_some(f)
    }

    fn insert(&mut self, pc: u32, var: Variant, f: usize, words: usize) {
        if var == Variant::default() {
            if let Some(i) = self.slot(pc) {
                self.tables[i] = f;
            }
        } else {
            self.variants.insert((pc, var), f);
        }
        if pc & 0x5F80_0000 == 0 {
            let w0 = (pc >> 2) as usize & (RAM_SIZE / 4 - 1);
            let mut last = usize::MAX;
            for w in w0..w0 + words {
                let w = w & (RAM_SIZE / 4 - 1);
                self.words[w >> 5] |= 1 << (w & 31);
                let l = w >> (LINE_SHIFT - 2);
                if l != last {
                    last = l;
                    self.lines[l] = 1;
                    self.line_blocks[l].push((pc, var));
                }
            }
        }
    }

    pub fn is_code(&self, a: u32) -> bool {
        let w = (a >> 2) as usize & (RAM_SIZE / 4 - 1);
        self.words[w >> 5] & 1 << (w & 31) != 0
    }

    /// Écriture en RAM à l'adresse physique `a` : vrai si le mot portait du code (ses blocs sont oubliés).
    #[inline]
    pub fn written(&mut self, a: u32) -> bool {
        let w = (a >> 2) as usize & (RAM_SIZE / 4 - 1);
        if self.lines[w >> (LINE_SHIFT - 2)] == 0 || self.words[w >> 5] & 1 << (w & 31) == 0 {
            return false;
        }
        self.forget(w >> (LINE_SHIFT - 2));
        true
    }

    fn forget(&mut self, l: usize) {
        self.invalidations += 1;
        for (pc, var) in std::mem::take(&mut self.line_blocks[l]) {
            if var == Variant::default() {
                if let Some(i) = self.slot(pc) {
                    self.tables[i] = self.miss;
                }
            } else {
                self.variants.remove(&(pc, var));
            }
        }
        self.lines[l] = 0;
        let w0 = l << (LINE_SHIFT - 2);
        for w in w0..w0 + (1 << (LINE_SHIFT - 2)) {
            self.words[w >> 5] &= !(1 << (w & 31));
        }
    }
}

/// Traducteur et code déjà traduit.
pub struct Translator {
    pub jit: Jit,
    pub entry: BlockFn,
    pub miss: usize,
    known: HashMap<(u32, Variant), Vec<Known>>,
    file: Option<PathBuf>,
    version: u64,
    unsaved: usize,
    pub blocks: u64,
    pub compiled: u64,
    pub reused: u64,
    pub micros: u64,
    /// Boucles d'attente sautées (pas en mode `--verify`).
    pub idle: bool,
    /// Nombre d'instructions de chaque fonction (mode `--verify`).
    pub lens: HashMap<usize, usize>,
}

impl Translator {
    pub fn new(dir: Option<&Path>, game: u64) -> Result<Translator, String> {
        // Le compilateur rapide suffit : les blocs sont courts.
        let mut jit = Jit::with_opt(dir, 0, "speed")?;
        let (entry, _) = jit.compile_code(0, recomp::build_entry(&*jit.isa))?;
        let (miss, _) = jit.compile_code(1, recomp::build_miss(&*jit.isa))?;
        let src = concat!(include_str!("recomp.rs"), include_str!("r3000.rs"), include_str!("gte.rs"), include_str!("code.rs"));
        let file = dir.map(|d| d.join(format!("code-psx-{}.bin", std::env::consts::ARCH)));
        let version = crate::jit::hash(src.as_bytes()) ^ game;
        let mut t = Translator { jit, entry, miss: miss as usize, known: HashMap::new(), file, version, unsaved: 0, blocks: 0, compiled: 0, reused: 0, micros: 0, idle: true, lens: HashMap::new() };
        t.load();
        Ok(t)
    }

    fn hash_words(ram: &[u8], bios: &[u8], pc: u32, n: usize) -> Option<u64> {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for i in 0..n as u32 {
            let w = fetch_word(ram, bios, pc.wrapping_add(i * 4))?;
            h = (h ^ w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 29;
        }
        Some(h)
    }

    /// Fonction du bloc en `pc` (reprise ou traduite) ; None : rien d'exécutable à cette adresse.
    pub fn block(&mut self, map: &mut CodeMap, ram: &[u8], bios: &[u8], pc: u32, var: Variant) -> Option<usize> {
        fetch_word(ram, bios, pc)?;
        let key = (pc, var);
        if let Some(list) = self.known.get_mut(&key) {
            for k in list.iter_mut() {
                if Self::hash_words(ram, bios, pc, k.words) == Some(k.hash) && k.peeks.iter().all(|p| fetch_word(ram, bios, p.0) == Some(p.1)) {
                    if k.f == 0 {
                        k.f = self.jit.place(&k.bytes).ok()? as usize;
                    }
                    self.reused += 1;
                    self.lens.insert(k.f, k.words);
                    map.insert(pc, var, k.f, k.words);
                    return Some(k.f);
                }
            }
        }
        let t = std::time::Instant::now();
        let code = |a: u32| fetch_word(ram, bios, a);
        let built = recomp::build(&*self.jit.isa, &code, pc, recomp::MAX_INSTRUCTIONS, var, self.idle);
        let words = built.instructions.max(1);
        let (f, bytes) = match self.jit.compile_code(2, built.func) {
            Ok(x) => x,
            Err(e) => panic!("bloc {pc:08X} non traduit : {e}"),
        };
        let f = f as usize;
        self.compiled += 1;
        self.unsaved += 1;
        self.lens.insert(f, built.instructions);
        let hash = Self::hash_words(ram, bios, pc, words).unwrap_or(0);
        let list = self.known.entry(key).or_default();
        list.push(Known { words, hash, peeks: built.peeks, f, bytes });
        map.insert(pc, var, f, words);
        self.micros += t.elapsed().as_micros() as u64;
        Some(f)
    }

    fn load(&mut self) {
        let Some(path) = &self.file else { return };
        let Ok(d) = std::fs::read(path) else { return };
        let mut at = 0usize;
        let mut u32_ = |d: &[u8]| -> Option<u32> {
            let v = u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?);
            at += 4;
            Some(v)
        };
        let mut out: HashMap<(u32, Variant), Vec<Known>> = HashMap::new();
        let ok = (|| -> Option<()> {
            let v = u32_(&d)? as u64 | (u32_(&d)? as u64) << 32;
            if v != self.version {
                return None;
            }
            let n = u32_(&d)?;
            for _ in 0..n {
                let pc = u32_(&d)?;
                let x = u32_(&d)?;
                let var = Variant { ld_reg: x as u8, slot: x & 0x100 != 0, iso: x & 0x200 != 0 };
                let words = u32_(&d)? as usize;
                let hash = u32_(&d)? as u64 | (u32_(&d)? as u64) << 32;
                let np = u32_(&d)?;
                let mut peeks = Vec::new();
                for _ in 0..np {
                    peeks.push((u32_(&d)?, u32_(&d)?));
                }
                let len = u32_(&d)? as usize;
                let mut bytes = Vec::with_capacity(len);
                for _ in 0..len.div_ceil(4) {
                    bytes.extend_from_slice(&u32_(&d)?.to_le_bytes());
                }
                bytes.truncate(len);
                out.entry((pc, var)).or_default().push(Known { words, hash, peeks, f: 0, bytes });
            }
            Some(())
        })();
        if ok.is_some() {
            self.known = out;
        }
    }

    pub fn save(&mut self) {
        let Some(path) = &self.file else { return };
        if self.unsaved == 0 {
            return;
        }
        let mut o: Vec<u8> = Vec::new();
        let n: usize = self.known.values().map(|v| v.len()).sum();
        let mut p = |v: u32| o.extend_from_slice(&v.to_le_bytes());
        p(self.version as u32);
        p((self.version >> 32) as u32);
        p(n as u32);
        for ((pc, var), list) in &self.known {
            for k in list {
                p(*pc);
                p(var.ld_reg as u32 | (var.slot as u32) << 8 | (var.iso as u32) << 9);
                p(k.words as u32);
                p(k.hash as u32);
                p((k.hash >> 32) as u32);
                p(k.peeks.len() as u32);
                for (a, w) in &k.peeks {
                    p(*a);
                    p(*w);
                }
                p(k.bytes.len() as u32);
                for c in k.bytes.chunks(4) {
                    let mut b = [0u8; 4];
                    b[..c.len()].copy_from_slice(c);
                    p(u32::from_le_bytes(b));
                }
            }
        }
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, &o).is_ok() && std::fs::rename(&tmp, path).is_ok() {
            self.unsaved = 0;
        }
    }

    pub fn forget_known(&mut self) {
        self.known.clear();
        self.file = None;
    }

    /// Blocs connus (traduits ou repris du disque).
    pub fn known_blocks(&self) -> usize {
        self.known.values().map(|v| v.len()).sum()
    }
}
