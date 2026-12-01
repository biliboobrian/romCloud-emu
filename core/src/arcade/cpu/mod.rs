//! Processeurs des bornes : chacun recompilé, avec ses blocs et leur cache. Une carte (`board`) garde ses
//! mémoires dans un bus partagé ; chaque processeur (`M68kCore`, `Z80Core`…) en tient l'adresse.
use std::path::Path;

use crate::jit::{BlockFn, Jit};

pub mod m6502;
pub mod m6809;
pub mod m68000;
pub mod sem;
pub mod sh2;
pub mod v30;
pub mod z80;

/// D'où vient le code à une adresse.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    /// Clé du bloc (banque comprise).
    pub key: u32,
    /// ROM : le bloc est gardé dans le cache du jeu. Sinon il est oublié dès que son code change.
    pub keep: bool,
    /// Fin (exclue) de la zone contiguë : un bloc gardé n'en déborde pas.
    pub end: u32,
}

const TABLE: usize = 1 << 14;

/// Blocs traduits d'un processeur : table directe devant celle du moteur commun.
pub struct Blocks {
    pub jit: Jit,
    table: Vec<(u32, Option<BlockFn>)>,
    pub volatile: Vec<u32>,
    pub run: u64,
}

impl Blocks {
    /// `dir` : dossier du jeu ; chaque processeur a son sous-dossier `name`.
    pub fn new(dir: Option<&Path>, name: &str, hash: u64) -> Result<Blocks, String> {
        let d = dir.map(|d| d.join(name));
        if let Some(d) = &d {
            let _ = std::fs::create_dir_all(d);
        }
        Ok(Blocks { jit: Jit::with_opt(d.as_deref(), hash, "none")?, table: vec![(0, None); TABLE], volatile: Vec::new(), run: 0 })
    }
    #[inline]
    fn slot(key: u32) -> usize {
        (key ^ (key >> 14) ^ (key >> 24)) as usize & (TABLE - 1)
    }
    #[inline]
    pub fn get(&mut self, key: u32) -> Option<BlockFn> {
        let (k, f) = self.table[Self::slot(key)];
        if k == key && f.is_some() {
            return f;
        }
        let f = self.jit.get(key)?;
        self.table[Self::slot(key)] = (key, Some(f));
        Some(f)
    }
    pub fn add(&mut self, key: u32, func: cranelift_codegen::ir::Function, keep: bool) -> BlockFn {
        if !keep {
            self.volatile.push(key);
        }
        let f = self.jit.compile_with(key, func, keep).unwrap_or_else(|e| panic!("bloc {key:08X} non traduit : {e}"));
        self.table[Self::slot(key)] = (key, Some(f));
        f
    }
    /// Code en RAM réécrit : ses blocs sont oubliés.
    pub fn forget(&mut self) {
        for k in self.volatile.drain(..) {
            self.jit.remove(k);
            self.table[Self::slot(k)].1 = None;
        }
    }
    pub fn stats(&self) -> String {
        format!("{} blocs exécutés, {} traduits, {} relus du cache", self.run, self.jit.compiled, self.jit.loaded)
    }
}

/// Empreinte des traducteurs, mêlée à celle du jeu : un cache d'un autre traducteur est ignoré.
pub fn translators_hash() -> u64 {
    crate::jit::hash(
        concat!(
            include_str!("../../md/recomp.rs"),
            include_str!("../../md/m68k.rs"),
            include_str!("../../md/m68k_info.rs"),
            include_str!("../../md/z80_recomp.rs"),
            include_str!("../../md/z80.rs"),
            include_str!("mod.rs"),
            include_str!("m68000.rs"),
            include_str!("z80.rs"),
            include_str!("sem.rs"),
            include_str!("m6502.rs"),
            include_str!("m6809.rs"),
            include_str!("v30.rs"),
            include_str!("sh2.rs"),
        )
        .as_bytes(),
    )
}

/// Essais : journal des blocs différents de l'interpréteur.
#[derive(Default)]
pub struct Check {
    pub on: bool,
    pub blocks: u64,
    pub bad: u64,
    pub log: Vec<String>,
}

impl Check {
    pub fn note(&mut self, what: String) {
        self.bad += 1;
        if self.log.len() < 20 {
            self.log.push(what);
        }
    }
    pub fn report(&self, name: &str) -> Vec<String> {
        let mut v = vec![format!("{name} : {} blocs différents de l'interpréteur sur {}", self.bad, self.blocks)];
        v.extend(self.log.clone());
        v
    }
}
