//! Régions de la PSP traduites d'avance (voir `jit::ahead`).
use cranelift_codegen::isa::OwnedTargetIsa;

use super::cpu::{Mem, RAM_BASE};
use super::recomp::{self, Mode, Region};
use crate::jit::ahead::{Guest, Live, STEP};

/// Début de la mémoire des programmes (avant : le système).
const USER: u32 = 0x80_0000;

pub struct Code {
    pub ram: Live,
    pub isa: OwnedTargetIsa,
}

impl Code {
    fn mode(&self, soft: bool) -> Mode {
        Mode { fpu_soft: soft, verify: false, ram_size: self.ram.len }
    }
}

/// Copie privée de la mémoire : seule la zone autour de la région en cours y est à jour.
pub struct Own(#[allow(dead_code)] Vec<u32>, Mem);

impl Guest for Code {
    /// Adresse, arrondi spécial de la FPU.
    type At = (u32, bool);
    /// Adresse et empreinte (voir `Engine::by_hash`).
    type Key = (u32, u64);
    type Region = Region;
    type Own = Own;
    fn own(&self) -> Own {
        let mut v = vec![0u32; self.ram.len as usize / 4];
        let mem = Mem { ram: v.as_mut_ptr() as *mut u8, vram: std::ptr::null_mut(), scratch: std::ptr::null_mut(), ram_size: self.ram.len, pad: 0, watch: std::ptr::null() };
        Own(v, mem)
    }
    fn find(&self, own: &mut Own, (pc, soft): (u32, bool)) -> Option<((u32, u64), Region, Vec<(u32, bool)>)> {
        let mem = &own.1;
        let a = (pc & 0x3FFF_FFFF).wrapping_sub(RAM_BASE);
        if pc & 3 != 0 || a >= self.ram.len {
            return None;
        }
        // Tout ce que `discover` et `build` peuvent lire.
        let (lo, hi) = (a.saturating_sub(recomp::WINDOW + 16), (a + recomp::WINDOW + 4 * recomp::MAX_INSTRUCTIONS as u32 + 64).min(self.ram.len));
        for o in (lo..hi).step_by(4) {
            // SAFETY : copie privée de ce fil, de la taille de la mémoire de la console.
            unsafe { (mem.ram.add(o as usize) as *mut u32).write(self.ram.word(o)?.to_le()) }
        }
        if mem.r32(pc) == 0 && mem.r32(pc + 4) == 0 {
            return None;
        }
        let region = recomp::discover(mem, pc, self.mode(soft));
        let next = region.exits(mem).into_iter().map(|p| (p, soft)).collect();
        Some(((pc, region.hash), region, next))
    }
    fn emit(&self, own: &mut Own, (_, soft): (u32, bool), region: Region) -> Option<Vec<u8>> {
        crate::jit::emit(&*self.isa, recomp::build(&*self.isa, &own.1, &region, self.mode(soft))).ok()
    }
    fn steps(&self) -> u32 {
        (self.ram.len - USER) / STEP
    }
    /// D'après leur première instruction (ADDIU SP, SP, -n).
    fn scan(&self, step: u32) -> Vec<(u32, bool)> {
        let at = USER + step * STEP;
        (at..at + STEP).step_by(4).filter(|&a| self.ram.word(a).is_some_and(|w| w & 0xFFFF_8007 == 0x27BD_8000)).map(|a| (RAM_BASE + a, false)).collect()
    }
}
