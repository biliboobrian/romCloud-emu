//! Régions de l'ARMv7 traduites d'avance (voir `jit::ahead`).
use cranelift_codegen::isa::OwnedTargetIsa;

use super::recomp::{self, Mode, Region};
use super::Mem;
use crate::jit::ahead::{Guest, Live, Memo, STEP};

pub struct Code {
    pub mem: Mem,
    pub ram: Live,
    /// Où chercher des fonctions (adresses).
    pub text: std::ops::Range<u32>,
    pub isa: OwnedTargetIsa,
}
// SAFETY : la mémoire n'est lue que par `ram`.
unsafe impl Send for Code {}
unsafe impl Sync for Code {}

impl Code {
    fn mode(&self, soft: bool) -> Mode {
        Mode { soft, verify: false, base: self.mem.base, size: self.mem.size }
    }
}

impl Guest for Code {
    /// Adresse (bit Thumb), ITSTATE, modes inhabituels de FPSCR.
    type At = (u32, u32, bool);
    /// Clé et empreinte (voir `Engine::by_hash`).
    type Key = (u64, u64);
    type Region = Region;
    type Own = Memo;
    fn own(&self) -> Memo {
        Memo::default()
    }
    fn find(&self, own: &mut Memo, (pc, it, soft): (u32, u32, bool)) -> Option<((u64, u64), Region, Vec<(u32, u32, bool)>)> {
        if pc & 3 == 2 || !self.mem.ok(pc & !1, 4) {
            return None;
        }
        own.clear();
        let read = |a: u32| if self.mem.ok(a, 2) { own.half(&self.ram, a - self.mem.base).unwrap_or(0) } else { 0 };
        if read(pc & !1) == 0 && read((pc & !1) + 2) == 0 {
            return None;
        }
        let region = recomp::discover_in(&read, &self.mem, pc, it, self.mode(soft));
        let next = region.exits().into_iter().map(|(p, it)| (p, it, soft)).collect();
        Some(((recomp::key(pc, it, soft), region.hash), region, next))
    }
    fn emit(&self, _: &mut Memo, (_, _, soft): (u32, u32, bool), region: Region) -> Option<Vec<u8>> {
        crate::jit::emit(&*self.isa, recomp::build(&*self.isa, &region, self.mode(soft))).ok()
    }
    fn steps(&self) -> u32 {
        (self.text.end - self.text.start).div_ceil(STEP)
    }
    /// D'après leur première instruction : PUSH {…, LR}, en Thumb (deux formes) ou en ARM.
    fn scan(&self, step: u32) -> Vec<(u32, u32, bool)> {
        let from = (self.text.start & !3) + step * STEP;
        let mut v = Vec::new();
        for a in (from..(from + STEP).min(self.text.end)).step_by(4) {
            let word = |a: u32| if self.mem.ok(a, 4) { self.ram.word(a - self.mem.base) } else { None };
            let Some(w) = word(a) else { break };
            let (l, h) = (w & 0xFFFF, w >> 16);
            if h == 0xE92D && l & 0x4000 != 0 {
                v.push((a, 0, false));
                continue;
            }
            if l & 0xFF00 == 0xB500 || l == 0xE92D && h & 0xE000 == 0x4000 {
                v.push((a | 1, 0, false));
            }
            if h & 0xFF00 == 0xB500 || h == 0xE92D && word(a + 4).is_some_and(|n| n & 0xE000 == 0x4000) {
                v.push((a + 2 | 1, 0, false));
            }
        }
        v
    }
}
