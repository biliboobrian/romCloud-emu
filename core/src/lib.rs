//! RomCloud Emu : consoles anciennes dont le code des jeux est recompilé en code machine de l'appareil.
//! - `filter` : agrandissement des images (Scale2x, Scale3x, Scale4x) ;
//! - `jit` : moteur commun (mémoire exécutable, compilateur, cache par jeu) ;
//! - `system` : ce que fournit chaque système, et leur liste ;
//! - un module par système (`gb`, `snes`, `md`) ;
//! - `jni` : interface de l'application Android.
pub mod arcade;
pub mod arm;
pub mod arm7;
pub(crate) mod chd;
pub mod dc;
pub mod filter;
pub mod pool;
pub mod xbrz;
pub mod gb;
pub mod gc;
pub(crate) mod gpu_cache;
mod wgsl_spec;
pub mod gpu_view;
pub mod gx4000;
pub mod jit;
pub mod md;
pub mod n64;
pub mod gba;
pub mod nds;
pub mod nes;
pub mod ngp;
pub mod ppc;
pub mod psp;
pub mod psx;
pub mod saturn;
pub mod sh4;
pub mod sms;
pub mod snes;
pub mod system;
pub mod vk_driver;
pub mod wiiu;
pub mod x86;
pub mod vita;
pub mod xbox;

#[cfg(target_os = "android")]
mod jni;

pub use system::{open, Machine, SystemInfo};
