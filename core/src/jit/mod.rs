//! Moteur commun de recompilation : mémoire exécutable, compilateur Cranelift (code machine de l'appareil),
//! cache des blocs traduits gardé par jeu (traduits à l'import, puis à la volée, puis réutilisés aux
//! lancements suivants). Chaque système (Game Boy, …) y range ses blocs sous une clé de 32 bits.
//!
//! Les blocs n'appellent le runtime que par des pointeurs lus dans l'état de la machine : leur code ne
//! contient aucune adresse absolue et se recharge tel quel à n'importe quelle adresse.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::Function;
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;

mod exec;
pub use exec::ExecMemory;

/// Version du format des blocs : un cache d'une autre version est ignoré.
pub const CACHE_VERSION: u32 = include!(concat!(env!("OUT_DIR"), "/src_hash.rs"));

/// Fonction d'un bloc traduit : reçoit l'état de la machine, rend le nombre de cycles écoulés.
pub type BlockFn = unsafe extern "C" fn(*mut u8) -> u32;

#[derive(Default)]
pub struct KeyHasher(u64);
impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001B3);
        }
    }
    fn write_u32(&mut self, v: u32) {
        self.0 = (v as u64).wrapping_mul(0x9E3779B97F4A7C15);
    }
}

/// Hachage léger pour les tables consultées à chaque dessin (clés de plusieurs champs, sans adversaire).
#[derive(Default)]
pub struct MixHasher(u64);
impl MixHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
impl Hasher for MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for b in &mut c {
            self.mix(u64::from_le_bytes(b.try_into().unwrap()));
        }
        for &b in c.remainder() {
            self.mix(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
}
pub type MixMap<K, V> = HashMap<K, V, BuildHasherDefault<MixHasher>>;

pub fn make_isa() -> Result<OwnedTargetIsa, String> {
    make_isa_opt("speed")
}

/// `opt` : niveau d'optimisation de Cranelift (« speed », ou « none » : traduction plus rapide ; JIT_OPT
/// le remplace pour les essais).
pub fn make_isa_opt(opt: &str) -> Result<OwnedTargetIsa, String> {
    let mut flags = settings::builder();
    let opt = std::env::var("JIT_OPT").unwrap_or_else(|_| opt.to_string());
    // « fast » : sans optimisation, registres placés en une passe (traduction deux fois plus courte).
    let (opt, fast) = if opt == "fast" { ("none".to_string(), true) } else { (opt, false) };
    flags.set("opt_level", &opt).map_err(|e| e.to_string())?;
    flags.set("enable_probestack", "false").map_err(|e| e.to_string())?;
    // Appels terminaux (blocs du RSP enchaînés) : Cranelift les veut avec pointeur de cadre.
    flags.set("preserve_frame_pointers", "true").map_err(|e| e.to_string())?;
    if let Ok(ra) = std::env::var("JIT_REGALLOC") {
        flags.set("regalloc_algorithm", &ra).map_err(|e| e.to_string())?;
    } else if fast {
        flags.set("regalloc_algorithm", "single_pass").map_err(|e| e.to_string())?;
    }
    flags.set("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" }).map_err(|e| e.to_string())?;
    let builder = cranelift_native::builder().map_err(|e| format!("processeur non géré : {e}"))?;
    builder.finish(settings::Flags::new(flags)).map_err(|e| e.to_string())
}

/// Blocs traduits d'un jeu.
/// Code machine d'une fonction, sans le placer en mémoire (possible depuis n'importe quel fil).
pub fn emit(isa: &dyn cranelift_codegen::isa::TargetIsa, func: Function) -> Result<Vec<u8>, String> {
    let mut ctx = Context::for_function(func);
    let code = ctx.compile(isa, &mut ControlPlane::default()).map_err(|e| format!("{:?}", e.inner))?;
    if !code.buffer.relocs().is_empty() {
        return Err("code avec relocalisations".into());
    }
    Ok(code.code_buffer().to_vec())
}

pub struct Jit {
    pub isa: OwnedTargetIsa,
    memory: ExecMemory,
    blocks: HashMap<u32, BlockFn, BuildHasherDefault<KeyHasher>>,
    /// Code de chaque bloc (clé, octets), pour l'écrire dans le cache du jeu.
    saved: Vec<(u32, Vec<u8>)>,
    /// Blocs ajoutés depuis la dernière écriture du cache.
    unsaved: usize,
    cache_dir: Option<PathBuf>,
    /// Empreinte du jeu : un cache fait pour un autre fichier est ignoré.
    pub rom_hash: u64,
    pub compiled: u64,
    pub loaded: u64,
    /// Blocs que le traducteur a refusés (exécutés par l'interpréteur).
    pub refused: HashMap<u32, (), BuildHasherDefault<KeyHasher>>,
}

impl Jit {
    /// `cache_dir` : dossier du jeu où le code traduit est gardé (et la mémoire exécutable, sur Android).
    pub fn new(cache_dir: Option<&Path>, rom_hash: u64) -> Result<Jit, String> {
        Self::with_opt(cache_dir, rom_hash, "speed")
    }

    /// Comme `new`, avec le niveau d'optimisation donné.
    pub fn with_opt(cache_dir: Option<&Path>, rom_hash: u64, opt: &str) -> Result<Jit, String> {
        let isa = make_isa_opt(opt)?;
        let memory = ExecMemory::new(cache_dir)?;
        let mut jit = Jit {
            isa,
            memory,
            blocks: HashMap::default(),
            saved: Vec::new(),
            unsaved: 0,
            cache_dir: cache_dir.map(Path::to_path_buf),
            rom_hash,
            compiled: 0,
            loaded: 0,
            refused: HashMap::default(),
        };
        jit.load_cache();
        Ok(jit)
    }

    #[inline]
    pub fn get(&self, key: u32) -> Option<BlockFn> {
        self.blocks.get(&key).copied()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Compile la fonction d'un bloc et la rend exécutable ; le bloc est gardé dans le cache du jeu.
    pub fn compile(&mut self, key: u32, func: Function) -> Result<BlockFn, String> {
        self.compile_with(key, func, true)
    }

    /// `keep` faux : bloc de code placé en mémoire vive (son contenu peut changer), jamais écrit dans le
    /// cache du jeu.
    pub fn compile_with(&mut self, key: u32, func: Function, keep: bool) -> Result<BlockFn, String> {
        let mut ctx = Context::for_function(func);
        let code = ctx.compile(&*self.isa, &mut ControlPlane::default()).map_err(|e| format!("{:?}", e.inner))?;
        if !code.buffer.relocs().is_empty() {
            return Err("code avec relocalisations".into());
        }
        let bytes = code.code_buffer().to_vec();
        let f = self.install(key, &bytes)?;
        if keep {
            self.saved.push((key, bytes));
            self.unsaved += 1;
        }
        self.compiled += 1;
        Ok(f)
    }

    /// Comme `compile_with` (sans le cache générique) ; rend aussi le code, pour un cache propre au
    /// système (Nintendo 64 : code en mémoire vive, repris d'après son contenu).
    pub fn compile_code(&mut self, key: u32, func: Function) -> Result<(BlockFn, Vec<u8>), String> {
        let bytes = emit(&*self.isa, func)?;
        let f = self.install(key, &bytes)?;
        self.compiled += 1;
        Ok((f, bytes))
    }

    /// Code traduit lors d'une partie précédente placé en mémoire exécutable (sans clé).
    pub fn place(&mut self, bytes: &[u8]) -> Result<BlockFn, String> {
        let ptr = self.memory.place(bytes)?;
        // SAFETY : code produit par Cranelift pour la convention d'appel C de l'appareil.
        Ok(unsafe { std::mem::transmute::<*const u8, BlockFn>(ptr) })
    }

    /// Oublie un bloc (code modifié) ; il sera retraduit à son prochain passage.
    /// Remet sous `key` une fonction déjà traduite (sa mémoire n'est jamais libérée).
    pub fn insert(&mut self, key: u32, f: BlockFn) {
        self.blocks.insert(key, f);
    }

    pub fn remove(&mut self, key: u32) {
        self.blocks.remove(&key);
    }

    fn install(&mut self, key: u32, bytes: &[u8]) -> Result<BlockFn, String> {
        let ptr = self.memory.place(bytes)?;
        // SAFETY : code produit par Cranelift pour la convention d'appel C de l'appareil.
        let f: BlockFn = unsafe { std::mem::transmute::<*const u8, BlockFn>(ptr) };
        self.blocks.insert(key, f);
        Ok(f)
    }

    fn cache_file(&self) -> Option<PathBuf> {
        self.cache_dir.as_ref().map(|d| d.join(format!("blocks-{}.bin", std::env::consts::ARCH)))
    }

    /// Relit les blocs traduits lors des parties précédentes (ou à l'import).
    fn load_cache(&mut self) {
        let Some(path) = self.cache_file() else { return };
        let Ok(mut file) = std::fs::File::open(&path) else { return };
        let mut data = Vec::new();
        if file.read_to_end(&mut data).is_err() || data.len() < 16 {
            return;
        }
        let u32_at = |d: &[u8], i: usize| u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
        if u32_at(&data, 0) != CACHE_VERSION || u64::from_le_bytes(data[4..12].try_into().unwrap()) != self.rom_hash {
            return;
        }
        let count = u32_at(&data, 12) as usize;
        let mut at = 16;
        for _ in 0..count {
            if at + 8 > data.len() {
                break;
            }
            let key = u32_at(&data, at);
            let len = u32_at(&data, at + 4) as usize;
            at += 8;
            if at + len > data.len() {
                break;
            }
            let bytes = data[at..at + len].to_vec();
            at += len;
            if self.install(key, &bytes).is_ok() {
                self.saved.push((key, bytes));
                self.loaded += 1;
            }
        }
    }

    /// Écrit le cache du jeu s'il a des blocs nouveaux.
    pub fn save_cache(&mut self) {
        if self.unsaved == 0 {
            return;
        }
        let Some(path) = self.cache_file() else { return };
        let mut out = Vec::with_capacity(16 + self.saved.iter().map(|(_, b)| b.len() + 8).sum::<usize>());
        out.extend_from_slice(&CACHE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.rom_hash.to_le_bytes());
        out.extend_from_slice(&(self.saved.len() as u32).to_le_bytes());
        for (key, bytes) in &self.saved {
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        let tmp = path.with_extension("tmp");
        let ok = std::fs::File::create(&tmp).and_then(|mut f| f.write_all(&out)).is_ok();
        if ok && std::fs::rename(&tmp, &path).is_ok() {
            self.unsaved = 0;
        }
    }
}

/// Empreinte d'un fichier (FNV-1a 64 bits).
pub fn hash(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100000001B3);
    }
    h
}

/// Empreinte d'une zone de la mémoire du jeu (textures, images), jamais écrite sur disque : quatre files
/// indépendantes, 4 fois plus vite que `hash_fast`.
pub fn hash_mem(d: &[u8]) -> u64 {
    let mut h = [0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5];
    let mut it = d.chunks_exact(32);
    for c in &mut it {
        for (k, x) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * k..8 * k + 8].try_into().unwrap());
            *x = (*x ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
    }
    let mut r = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47);
    let mut it = it.remainder().chunks_exact(8);
    for c in &mut it {
        r = (r ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        r ^= r >> 29;
    }
    for &b in it.remainder() {
        r = (r ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
    r ^ d.len() as u64
}

/// Empreinte plus rapide (mots de 8 octets : 8 fois moins de multiplications dépendantes) pour le contenu
/// du code vérifié pendant le jeu (Nintendo 64) ; `hash` reste celle des caches existants.
pub fn hash_fast(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    let mut it = data.chunks_exact(8);
    for c in &mut it {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ w).wrapping_mul(0x9E3779B97F4A7C15);
        h ^= h >> 29;
    }
    for &b in it.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x100000001B3);
    }
    h ^ data.len() as u64
}

#[cfg(test)]
mod tests_hash {
    /// Chaque octet et la longueur comptent ; mesure à côté de `hash_fast`.
    #[test]
    fn hash_mem_voit_tout() {
        let mut d: Vec<u8> = (0..4096u32).map(|i| (i * 7 + i / 256) as u8).collect();
        for n in [0, 1, 7, 8, 9, 31, 32, 33, 63, 100, 4096] {
            let h = super::hash_mem(&d[..n]);
            for i in (0..n).step_by(if n > 200 { 13 } else { 1 }) {
                for bit in 0..8 {
                    d[i] ^= 1 << bit;
                    assert_ne!(h, super::hash_mem(&d[..n]), "octet {i} sur {n}");
                    d[i] ^= 1 << bit;
                }
            }
            if n > 0 {
                assert_ne!(h, super::hash_mem(&d[..n - 1]));
            }
        }
        let big = vec![5u8; 8 << 20];
        for (name, f) in [("hash_fast", super::hash_fast as fn(&[u8]) -> u64), ("hash_mem", super::hash_mem)] {
            let t = std::time::Instant::now();
            let h = f(std::hint::black_box(&big));
            eprintln!("{name} : {:.1} Go/s ({h:x})", 8.4e-3 / t.elapsed().as_secs_f64());
        }
    }
}
