//! Chargement des cartouches Neo Geo : d'après la table des pilotes, ou d'après les noms des ROM (p, s, m, v, c
//! numérotées) pour les cartouches ordinaires qui n'y sont pas. Les cartouches chiffrées sont refusées.
use std::path::Path;

use super::{NeoGeo, Roms};
use crate::arcade::romset::RomSet;
use crate::arcade::Driver;
use crate::system::Machine;

/// Pilote ordinaire : régions p, s, m, va, c (et vb).
pub fn open_driver(set: &mut RomSet, d: &Driver, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let mut r = Roms { title: d.title.into(), p: d.region(set, "p")?, s: d.region(set, "s")?, m: d.region(set, "m")?, va: d.region(set, "va")?, vb: d.region(set, "vb")?, c: d.region(set, "c")? };
    r.p.resize(r.p.len().max(0x1000).next_multiple_of(0x1000), 0xFF);
    Ok(NeoGeo::new(set, r, dir)?)
}

/// ROM P unique de 2 Mo : sa moitié haute est la partie fixe.
pub fn open_swapped(set: &mut RomSet, d: &Driver, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let mut p = d.region(set, "p")?;
    p.rotate_left(0x10_0000);
    let r = Roms { title: d.title.into(), p, s: d.region(set, "s")?, m: d.region(set, "m")?, va: d.region(set, "va")?, vb: d.region(set, "vb")?, c: d.region(set, "c")? };
    Ok(NeoGeo::new(set, r, dir)?)
}

/// Cartouche dont les ROM sont chiffrées : reconnue, pas lancée (aucun déchiffrement ici).
pub fn refuse_encrypted(_: &mut RomSet, d: &Driver, _: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    Err(format!("{} : ROM chiffrées sur la cartouche (protection SMA / CMC), jeu non géré", d.title))
}

/// Numéro d'une ROM de type `k` : « 201-c1.bin », « 201-c1.c1 » → 1 pour 'c'.
fn number(name: &str, k: char) -> Option<usize> {
    let n = name.rsplit('/').next()?.to_ascii_lowercase();
    let stem = n.split('.').next()?;
    let tail = stem.rsplit('-').next()?;
    tail.strip_prefix(k)?.parse().ok()
}

fn files(set: &RomSet, k: char) -> Vec<(usize, crate::arcade::romset::Entry)> {
    let mut v: Vec<_> = set.entries.iter().filter_map(|e| number(&e.name, k).map(|n| (n, e.clone()))).collect();
    v.sort_by_key(|(n, _)| *n);
    v
}

pub fn looks_like(set: &RomSet) -> bool {
    !files(set, 'p').is_empty() && files(set, 'c').len() >= 2 && !files(set, 'm').is_empty()
}

pub fn open_by_name(set: &mut RomSet, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let s = files(set, 's');
    if s.is_empty() || set.entries.iter().any(|e| e.name.to_ascii_lowercase().contains("sma")) {
        return Err("cartouche sans ROM S ou à circuit SMA : ROM chiffrées, jeu non géré".into());
    }
    let read_all = |k: char| -> Result<Vec<Vec<u8>>, String> { files(set, k).iter().map(|(_, e)| set.read(e)).collect() };
    let mut p = Vec::new();
    for mut d in read_all('p')? {
        super::swap16(&mut d);
        // ROM unique de 2 Mo : la moitié haute est la partie fixe.
        if p.is_empty() && d.len() == 0x20_0000 {
            d.rotate_left(0x10_0000);
        }
        p.extend(d);
    }
    let mut c = Vec::new();
    for pair in read_all('c')?.chunks_exact(2) {
        for (a, b) in pair[0].iter().zip(&pair[1]) {
            c.extend([*a, *b]);
        }
    }
    let va = read_all('v')?.concat();
    p.resize(p.len().max(0x1000).next_multiple_of(0x1000), 0xFF);
    let r = Roms { title: "Neo Geo (cartouche absente de la table)".into(), p, s: set.read(&s[0].1)?, m: read_all('m')?.concat(), va, vb: Vec::new(), c };
    Ok(NeoGeo::new(set, r, dir)?)
}
