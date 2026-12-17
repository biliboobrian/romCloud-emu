//! Régions du SH-4 traduites d'avance (voir `jit::ahead`).
use std::sync::Mutex;

use cranelift_codegen::isa::OwnedTargetIsa;

use super::recomp::{self, Mode, Region};
use crate::jit::ahead::{Guest, Live, Memo, STEP};

/// Début des programmes (avant : le système).
const USER: u32 = 0x1_0000;

pub struct Code {
    pub ram: Live,
    pub isa: OwnedTargetIsa,
    /// Mode de la dernière région demandée par le jeu : celui des fonctions trouvées dans la mémoire.
    pub mode: Mutex<Mode>,
    /// Segment de cette région (bits 29 à 31).
    pub segment: std::sync::atomic::AtomicU32,
}

pub struct Read<'a>(&'a Live, &'a Memo);
impl Read<'_> {
    /// Position dans la mémoire vive, sans pagination.
    fn at(a: u32) -> Option<u32> {
        (a < 0xE000_0000 && a & 0x1C00_0000 == 0x0C00_0000).then_some(a & 0xFF_FFFF)
    }
}
impl recomp::Code for Read<'_> {
    fn word(&self, pc: u32) -> Option<u16> {
        if pc & 1 != 0 {
            return None;
        }
        self.1.half(self.0, Read::at(pc)?)
    }
    fn literal(&self, a: u32) -> Option<u32> {
        self.1.word(self.0, Read::at(a)?)
    }
}

impl Guest for Code {
    type At = (u32, Mode);
    /// Adresse et empreinte (voir `Engine::by_hash`).
    type Key = (u32, u64);
    type Region = Region;
    type Own = Memo;
    fn own(&self) -> Memo {
        Memo::default()
    }
    fn find(&self, own: &mut Memo, (pc, mode): (u32, Mode)) -> Option<((u32, u64), Region, Vec<(u32, Mode)>)> {
        own.clear();
        let read = Read(&self.ram, own);
        if recomp::Code::word(&read, pc)? == 0 {
            return None;
        }
        let region = recomp::discover(&read, pc, mode)?;
        let next = region.exits(&read).into_iter().map(|(p, sz)| (p, Mode { sz, ..mode })).collect();
        Some(((pc, region.hash), region, next))
    }
    fn emit(&self, own: &mut Memo, (_, mode): (u32, Mode), region: Region) -> Option<Vec<u8>> {
        crate::jit::emit(&*self.isa, recomp::build(&*self.isa, &Read(&self.ram, own), &region, mode)).ok()
    }
    fn steps(&self) -> u32 {
        (self.ram.len - USER) / STEP
    }
    /// D'après leur première instruction : premier registre gardé sur la pile (MOV.L R8 à R14, @-R15 ou STS.L PR,
    /// @-R15) après une instruction qui n'en garde pas.
    fn scan(&self, step: u32) -> Vec<(u32, Mode)> {
        let mode = *self.mode.lock().unwrap();
        let seg = self.segment.load(std::sync::atomic::Ordering::Relaxed);
        let from = USER + step * STEP;
        let push = |w: u32| w & 0xFF0F == 0x2F06 && w >> 4 & 15 >= 8 || w == 0x4F22;
        let (mut v, mut last) = (Vec::new(), true);
        for a in (from..from + STEP).step_by(4) {
            let Some(w) = self.ram.word(a) else { break };
            for (k, h) in [w & 0xFFFF, w >> 16].into_iter().enumerate() {
                let p = push(h);
                if p && !last {
                    v.push((seg | 0x0C00_0000 | a + 2 * k as u32, mode));
                }
                last = p;
            }
        }
        v
    }
}
