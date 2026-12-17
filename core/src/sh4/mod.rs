//! Processeur SH-4 (SH7750) :
//! - `decode` : instructions ramenées à une même forme (`Ins`) ;
//! - `cpu` : état, exceptions, pagination, interpréteur de référence (essais et `--verify` seulement) ;
//! - `recomp` : traducteur Cranelift par régions ; `engine` : table des régions, cache, invalidation.
pub mod ahead;
pub mod cpu;
pub mod decode;
pub mod engine;
pub mod recomp;
#[cfg(test)]
mod tests;

pub use cpu::Cpu;
pub use engine::Engine;
