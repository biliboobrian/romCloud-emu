//! Programmes fixes du processeur graphique (copies, affichage, calculs) gardés sur disque, un fichier par
//! console dans le dossier du jeu. Les programmes propres à chaque jeu ont leur cache dans le module de leur
//! console ; ceux-ci étaient recompilés à chaque lancement.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

pub struct Fixed {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    /// Taille du cache sur disque : écrit de nouveau quand elle change.
    size: AtomicUsize,
}

/// Cache des programmes fixes ; None : pas de dossier, ou pilote sans cache (Direct3D).
pub type Shared = Option<Arc<Fixed>>;

/// Ouvre (ou commence) le cache `name` du dossier `dir` ; un fichier par processeur graphique et pilote.
pub fn open(device: &wgpu::Device, info: &wgpu::AdapterInfo, dir: Option<&Path>, name: &str) -> Shared {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    let key = wgpu::util::pipeline_cache_key(info)?;
    let path = dir?.join(format!("fixes_{name}_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32));
    let data = std::fs::read(&path).ok();
    // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
    let cache = unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some(name), data: data.as_deref(), fallback: true }) };
    Some(Arc::new(Fixed { cache, path, size: AtomicUsize::new(data.map_or(0, |d| d.len())) }))
}

/// Programme écrit par nous : mêmes contrôles que d'ordinaire, sauf le compteur que wgpu ajoute à chaque boucle contre
/// les boucles sans fin (il coûte plusieurs instructions par tour et empêche le pilote de dérouler les courtes).
pub fn module(d: &wgpu::Device, desc: wgpu::ShaderModuleDescriptor) -> wgpu::ShaderModule {
    let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..wgpu::ShaderRuntimeChecks::checked() };
    // SAFETY : les boucles de nos programmes ont toutes un nombre de tours fixé à l'entrée, ou suivent une liste qui
    // finit ; les contrôles de bornes restent.
    unsafe { d.create_shader_module_trusted(desc, checks) }
}

/// Cache à donner à la création d'un programme.
pub fn of(f: &Shared) -> Option<&wgpu::PipelineCache> {
    f.as_ref().map(|f| &f.cache)
}

/// Écrit le cache s'il a changé.
pub fn save(f: &Shared) {
    let Some(f) = f else { return };
    let Some(d) = f.cache.get_data() else { return };
    if f.size.swap(d.len(), Relaxed) != d.len() {
        // Écrit à côté puis renommé : jamais de fichier à moitié écrit.
        let tmp = f.path.with_extension("tmp");
        if std::fs::write(&tmp, d).is_ok() {
            let _ = std::fs::rename(&tmp, &f.path);
        }
    }
}
