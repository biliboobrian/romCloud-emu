//! Empreinte des sources : le code traduit gardé sur disque dépend de la disposition des structures et du
//! runtime, donc toute version différente du cœur repart d'un cache vide.
use std::{env, fs, path::Path};

fn walk(d: &Path, out: &mut Vec<std::path::PathBuf>) {
    for e in fs::read_dir(d).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn main() {
    let mut files = Vec::new();
    walk(Path::new("src"), &mut files);
    files.push("Cargo.toml".into());
    files.sort();
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for f in &files {
        // Sans les retours chariot : même empreinte quel que soit le système qui a extrait les sources.
        for b in fs::read(f).unwrap_or_default().into_iter().filter(|&b| b != b'\r') {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
        }
    }
    let v = (h ^ h >> 32) as u32;
    fs::write(Path::new(&env::var("OUT_DIR").unwrap()).join("src_hash.rs"), format!("{v:#x}u32")).unwrap();
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
}
