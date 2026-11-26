//! RomCloud Emu : consoles anciennes dont le code des jeux est recompilé en code machine de l'appareil.
//! - `jit` : moteur commun (mémoire exécutable, compilateur, cache par jeu) ;
//! - `system` : ce que fournit chaque système, et leur liste ;
//! - un module par système (`gb`, `snes`) ;
//! - `jni` : interface de l'application Android.
pub mod gb;
pub mod jit;
pub mod snes;
pub mod system;

#[cfg(target_os = "android")]
mod jni;

pub use system::{open, Machine, SystemInfo};
