//! Bornes d'arcade : jeux de ROM à la façon de MAME (archives zip, CRC), table de pilotes, une famille de
//! matériel par sous-module. Les processeurs sont dans `cpu`, tous recompilés.
use std::path::Path;

use crate::system::Machine;

pub mod cpu;
mod drivers;
mod exidy;
mod gridlee;
pub mod neogeo;
pub mod romset;
pub mod ym2610;

use romset::RomSet;

/// Un jeu : ses ROM (rangées par région) et la carte qui le fait tourner.
pub struct Driver {
    pub name: &'static str,
    pub title: &'static str,
    /// Archives qui complètent celle du jeu (système, jeu parent).
    pub needs: &'static [&'static str],
    pub roms: &'static [Rom],
    pub open: fn(&mut RomSet, &Driver, Option<&Path>) -> Result<Box<dyn Machine>, String>,
}

/// Façon dont une ROM se range dans sa région.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Load {
    /// Octets à la suite.
    Plain,
    /// Un octet sur deux (entrelacée avec une autre).
    Every2,
    /// Mots de 16 bits aux octets échangés.
    Swap16,
}

#[derive(Clone, Copy)]
pub struct Rom {
    pub region: &'static str,
    pub name: &'static str,
    pub offset: usize,
    pub size: usize,
    pub crc: u32,
    pub load: Load,
}

impl Driver {
    /// Région `name` remplie par ses ROM (0xFF ailleurs) ; vide si le jeu n'en a pas.
    pub fn region(&self, set: &mut RomSet, name: &str) -> Result<Vec<u8>, String> {
        let mut out: Vec<u8> = Vec::new();
        for r in self.roms.iter().filter(|r| r.region == name) {
            let d = set.rom(r.name, r.size, r.crc)?;
            let end = r.offset + if r.load == Load::Every2 { d.len() * 2 - 1 } else { d.len() };
            if out.len() < end {
                out.resize(end.next_multiple_of(2), 0xFF);
            }
            match r.load {
                Load::Plain => out[r.offset..end].copy_from_slice(&d),
                Load::Every2 => {
                    for (i, &b) in d.iter().enumerate() {
                        out[r.offset + 2 * i] = b;
                    }
                }
                Load::Swap16 => {
                    for (i, &b) in d.iter().enumerate() {
                        out[r.offset + (i ^ 1)] = b;
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Pilote dont l'archive contient le plus de ROM (par CRC : le nom de l'archive ne compte pas).
fn identify(set: &RomSet) -> Option<&'static Driver> {
    drivers::DRIVERS.iter().map(|d| (d.roms.iter().filter(|r| set.by_crc(r.crc).is_some()).count(), d)).filter(|(n, d)| *n * 2 > d.roms.len()).max_by_key(|(n, _)| *n).map(|(_, d)| d)
}

fn open_set(mut set: RomSet, path: Option<&Path>, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let dirs = romset::search_dirs(path, dir);
    if let Some(d) = identify(&set) {
        for n in d.needs {
            set.add_near(n, &dirs);
        }
        return (d.open)(&mut set, d, dir);
    }
    // Jeu Neo Geo absent de la table : reconnu aux noms de ses ROM.
    if neogeo::loader::looks_like(&set) {
        set.add_near("neogeo.zip", &dirs);
        return neogeo::loader::open_by_name(&mut set, dir);
    }
    Err("jeu d'arcade inconnu : aucun pilote ne reconnaît ces ROM".into())
}

/// Jeu `path` (archive zip) ; `dir` : dossier du jeu (sauvegardes, code traduit).
pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
    open_set(RomSet::from_zip(data)?, Some(path), dir)
}

/// Comme `open_path`, avec l'archive déjà lue : celles du système sont cherchées dans `dir`.
pub fn open(data: Vec<u8>, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    open_set(RomSet::from_zip(data)?, None, dir)
}

/// Archive reconnue comme un jeu d'arcade (contenu, pas nom) ; rend son titre s'il est dans la table.
pub fn recognize(data: Vec<u8>) -> Option<Option<&'static str>> {
    let set = RomSet::from_zip(data).ok()?;
    match identify(&set) {
        Some(d) => Some(Some(d.title)),
        None => neogeo::loader::looks_like(&set).then_some(None),
    }
}

/// Jeux de la table (nom, titre).
pub fn list() -> Vec<(&'static str, &'static str)> {
    drivers::DRIVERS.iter().map(|d| (d.name, d.title)).collect()
}
