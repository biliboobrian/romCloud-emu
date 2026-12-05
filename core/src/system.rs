//! Systèmes émulés : ce que l'application attend de chacun, et la liste des systèmes recompilés.
//!
//! Ajouter une console : un module (cpu, recompilateur, matériel) qui implémente `Machine`, une ligne
//! dans `open`, et sa description côté application (extensions, manette virtuelle, boutons).
use std::path::Path;

pub struct SystemInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub sample_rate: u32,
}

pub trait Machine {
    fn info(&self) -> SystemInfo;
    /// Une image ; `buttons` : boutons enfoncés, masque propre au système (voir l'application).
    fn run_frame(&mut self, buttons: u32);
    /// Image courante, `width × height` entiers 0xAABBGGRR.
    fn frame(&self) -> &[u32];
    /// Son produit depuis l'appel précédent (stéréo entrelacée, 16 bits) ajouté à `out`.
    fn take_audio(&mut self, out: &mut Vec<i16>);
    fn save_ram(&self) -> Option<Vec<u8>>;
    fn load_ram(&mut self, data: &[u8]);
    /// Traduction à l'import du code que l'on peut atteindre sans jouer ; rend le nombre de blocs.
    fn precompile(&mut self) -> usize;
    /// Code traduit et sauvegarde de la cartouche écrits dans le dossier du jeu.
    fn flush(&mut self);
    fn stats(&self) -> String;
    /// Essais : chaque bloc recompilé refait par l'interpréteur de référence et comparé.
    fn set_verify(&mut self, _on: bool) {}
    /// Rendu par plans (lissage séparé des sprites et des décors) : garde les plans de chaque image.
    fn set_layer_capture(&mut self, _on: bool) {}
    /// Résolution interne (images en 3D) : dessin k fois plus fin (1 : résolution de la console).
    fn set_internal_scale(&mut self, _k: u32) {}
    /// Relief des textures (images en 3D) : normales tirées des textures (Sobel), éclairées par les
    /// lumières du jeu (lues dans sa display list). Écarte l'image de celle de la console.
    fn set_texture_relief(&mut self, _on: bool) {}
    /// Lissage des images 2D (rectangles texturés : textes, interface, fonds) en résolution interne :
    /// 0 aucun, 1 bilinéaire (pondéré par l'alpha), 2 xBRZ (à toute échelle).
    fn set_smooth_2d(&mut self, _mode: u8) {}
    /// Affichage sur le processeur graphique : les images restent sur celui-ci (`frame` n'est plus tenue
    /// à jour) et l'application les montre par ce moyen. None si le système ne le permet pas.
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        None
    }
    /// Image recomposée à partir des plans agrandis `n` fois ; None si le système ne le permet pas.
    fn render_layers(&mut self, _n: usize, _out: &mut Vec<u32>) -> Option<(usize, usize)> {
        None
    }
    /// Jeux en plusieurs disques : leur nombre, et changement (couvercle ouvert puis refermé).
    fn disc_count(&self) -> usize {
        1
    }
    fn set_disc(&mut self, _i: usize) {}
    /// Différences trouvées en mode `set_verify`.
    fn verify_report(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Identifiants des systèmes recompilés (ceux de l'application).
pub const SYSTEMS: &[&str] = &["gb", "gbc", "snes", "md", "sms", "gg", "nes", "n64", "nds", "psx", "arcade", "psp", "xbox", "gba", "dc", "saturn", "gc", "ngp", "vita", "wiiu", "gx4000"];

static BIOS_DIR: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

/// Dossier des BIOS de l'utilisateur, à donner avant `open` (systèmes qui en ont besoin).
pub fn set_bios_dir(dir: &Path) {
    crate::nds::set_bios_dir(Some(dir));
    *BIOS_DIR.lock().unwrap() = Some(dir.to_path_buf());
}

/// Système d'un disque d'après son contenu (extensions partagées par plusieurs consoles : iso, bin…).
pub fn detect(path: &Path) -> Option<&'static str> {
    if crate::wiiu::is_wiiu(path) {
        return Some("wiiu");
    }
    if crate::saturn::is_saturn(path) {
        return Some("saturn");
    }
    use std::io::{Read, Seek, SeekFrom};
    if crate::gc::disc::is_gamecube(path) {
        return Some("gc");
    }
    let mut f = crate::chd::DiscFile::open(path).ok()?;
    let size = f.size();
    let mut at = |o: u64, n: usize| -> Option<Vec<u8>> {
        let mut b = vec![0; n];
        f.seek(SeekFrom::Start(o)).ok()?;
        f.read_exact(&mut b).ok()?;
        Some(b)
    };
    match at(0, 4)?.as_slice() {
        b"CISO" => return Some("psp"),
        b"XBEH" => return Some("xbox"),
        _ => {}
    }
    // Dreamcast : en-tête du disque au premier secteur de la piste (2048 octets ou brut).
    for o in [0, 16] {
        if at(o, 15).is_some_and(|b| b == b"SEGA SEGAKATANA") {
            return Some("dc");
        }
    }
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if matches!(ext.as_str(), "gdi" | "cue" | "chd") && crate::dc::disc::Disc::open(path).is_ok_and(|mut d| d.header().is_some()) {
        return Some("dc");
    }
    if crate::dc::disc::zip_disc(path).is_some_and(|n| n.to_lowercase().ends_with(".gdi")) {
        return Some("dc");
    }
    for o in [0x1_0000, 0x1830_0000] {
        if at(o, 20).is_some_and(|b| b == b"MICROSOFT*XBOX*MEDIA") {
            return Some("xbox");
        }
    }
    // Descripteur du volume (ISO 9660), secteurs de 2048 octets ou bruts (2352, données à 24 ou 16).
    for o in [0x8000, 16 * 2352 + 24, 16 * 2352 + 16] {
        if let Some(b) = at(o, 40) {
            if &b[1..6] == b"CD001" {
                if b[8..].starts_with(b"PSP GAME") {
                    return Some("psp");
                }
                // PlayStation 2 : même nom de volume, mais un DVD (ou un CD plus gros qu'un CD de PlayStation).
                if b[8..].starts_with(b"PLAYSTATION") && size < 900 << 20 {
                    return Some("psx");
                }
            }
        }
    }
    None
}

/// Dossier donné par `set_bios_dir`.
pub fn bios_dir() -> Option<std::path::PathBuf> {
    BIOS_DIR.lock().unwrap().clone()
}

/// Machine du système `system` pour le jeu `rom` ; `dir` : dossier du jeu (sauvegardes, code traduit).
pub fn open(system: &str, rom: Vec<u8>, dir: Option<&Path>, recompile: bool) -> Result<Box<dyn Machine>, String> {
    match system {
        "gb" | "gbc" => Ok(crate::gb::Gb::new(rom, dir, recompile)?),
        "snes" => Ok(crate::snes::Snes::new(rom, dir)?),
        "nes" => Ok(crate::nes::Nes::new(rom, dir)?),
        "gg" => Ok(crate::sms::MasterSystem::game_gear(rom, dir)?),
        "sms" => Ok(crate::sms::MasterSystem::new(rom, dir)?),
        "gx4000" => Ok(crate::gx4000::Gx4000::new(rom, dir)?),
        "nds" => Ok(crate::nds::Nds::new(rom, dir)?),
        "gba" => Ok(crate::gba::Gba::new(rom, dir)?),
        "md" => Ok(crate::md::MegaDrive::new(rom, dir)?),
        "arcade" => crate::arcade::open(rom, dir),
        "ngp" => Ok(crate::ngp::Ngp::new(rom, dir)?),
        "psp" => Ok(crate::psp::Psp::open_rom(rom, dir)?),
        "xbox" => Ok(crate::xbox::Xbox::new(rom, dir)?),
        "vita" => Ok(crate::vita::Vita::open_rom(rom, dir)?),
        "n64" => Ok(crate::n64::N64::new(rom, dir, recompile)?),
        _ => Err(format!("système non géré : {system}")),
    }
}

/// Comme `open`, d'après le chemin du jeu : systèmes dont les jeux sont lus au fur et à mesure (disques).
pub fn open_path(system: &str, path: &Path, dir: Option<&Path>, recompile: bool) -> Result<Box<dyn Machine>, String> {
    match system {
        "psx" => Ok(crate::psx::Psx::open(path, bios_dir().as_deref(), dir)?),
        "arcade" => crate::arcade::open_path(path, dir),
        "psp" => Ok(crate::psp::Psp::open_path(path, dir)?),
        "xbox" => crate::xbox::Xbox::open_path(path, dir),
        "dc" => crate::dc::Dc::open_path(path, dir),
        "saturn" => crate::saturn::Saturn::open_path(path, dir),
        "gc" => Ok(crate::gc::GameCube::open(path, dir)?),
        "vita" => Ok(crate::vita::Vita::open_path(path, dir)?),
        "wiiu" => Ok(crate::wiiu::WiiU::open(path, dir)?),
        _ => open(system, std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?, dir, recompile),
    }
}
