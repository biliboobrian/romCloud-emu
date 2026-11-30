//! Réglages gardés dans %APPDATA%\RomCloud Emu\réglages.txt (lignes « clé=valeur ») :
//! touches par système, filtre par système, taille de la fenêtre, jeux récents.
use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::systems::System;

pub fn root() -> PathBuf {
    let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    base.join("RomCloud Emu")
}

/// Fichiers BIOS de l'utilisateur.
pub fn bios_dir() -> PathBuf {
    let d = root().join("bios");
    let _ = std::fs::create_dir_all(&d);
    d
}

#[derive(Default)]
pub struct Settings {
    values: BTreeMap<String, String>,
}

impl Settings {
    fn path() -> PathBuf {
        root().join("réglages.txt")
    }

    pub fn load() -> Settings {
        let mut s = Settings::default();
        if let Ok(text) = std::fs::read_to_string(Self::path()) {
            for line in text.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    s.values.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
        }
        s
    }

    pub fn save(&self) {
        let _ = std::fs::create_dir_all(root());
        let text: String = self.values.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
        let _ = std::fs::write(Self::path(), text);
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.values.get(k).map(String::as_str)
    }

    pub fn set(&mut self, k: &str, v: String) {
        self.values.insert(k.to_string(), v);
        self.save();
    }

    pub fn int(&self, k: &str, default: i32) -> i32 {
        self.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    /// Touches du système : code → bouton (réglage, sinon celles par défaut).
    pub fn keys(&self, sys: &System) -> Vec<(u32, String)> {
        match self.get(&format!("touches.{}", sys.id)) {
            Some(v) => v
                .split(',')
                .filter_map(|p| {
                    let (c, b) = p.split_once(':')?;
                    let c = u32::from_str_radix(c.trim_start_matches("0x"), 16).ok()?;
                    sys.button(b).map(|_| (c, b.to_string()))
                })
                .collect(),
            None => sys.keys.iter().map(|&(c, b)| (c, b.to_string())).collect(),
        }
    }

    pub fn set_keys(&mut self, sys: &System, keys: &[(u32, String)]) {
        let v = keys.iter().map(|(c, b)| format!("{c:#x}:{b}")).collect::<Vec<_>>().join(",");
        self.set(&format!("touches.{}", sys.id), v);
    }

    pub fn reset_keys(&mut self, sys: &System) {
        self.values.remove(&format!("touches.{}", sys.id));
        self.save();
    }

    pub fn recent(&self) -> Vec<String> {
        self.get("récents").map(|v| v.split('|').filter(|s| !s.is_empty()).map(String::from).collect()).unwrap_or_default()
    }

    pub fn add_recent(&mut self, path: &str) {
        let mut r = self.recent();
        r.retain(|p| !p.eq_ignore_ascii_case(path));
        r.insert(0, path.to_string());
        r.truncate(10);
        self.set("récents", r.join("|"));
    }
}
