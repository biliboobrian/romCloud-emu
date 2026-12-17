//! Régions PowerPC traduites d'avance (voir `jit::ahead`) : GameCube et Wii U.
use std::sync::Mutex;

use cranelift_codegen::isa::OwnedTargetIsa;

use super::recomp::{self, Mode, Region};
use crate::jit::ahead::{Guest, Live, STEP};

pub struct Code {
    /// Zones de mémoire : adresse physique, contenu.
    pub areas: Vec<(u32, Live)>,
    /// Où chercher des fonctions (adresses physiques).
    pub text: std::ops::Range<u32>,
    pub isa: OwnedTargetIsa,
    /// Mode de la dernière région demandée par le jeu : celui des fonctions trouvées dans la mémoire.
    pub mode: Mutex<Mode>,
}

impl Code {
    /// Adresse physique d'après la disposition habituelle (segments 8 et C sur la mémoire). Une autre ne donne que des
    /// régions inutiles : le fil principal suit la vraie traduction d'adresses.
    fn phys(a: u32, m: &Mode) -> Option<u32> {
        match a >> 28 {
            _ if !m.translated() => Some(a),
            8 | 0xC => Some(a & 0x0FFF_FFFF),
            _ => None,
        }
    }
    fn word(&self, pa: u32) -> Option<u32> {
        self.areas.iter().find(|x| pa.wrapping_sub(x.0) < x.1.len).and_then(|x| x.1.word(pa - x.0)).map(u32::swap_bytes)
    }
}

impl Guest for Code {
    type At = (u32, Mode);
    /// Adresse et empreinte (voir `Engine::by_hash`).
    type Key = (u32, u64);
    type Region = Region;
    type Own = ();
    fn own(&self) {}
    fn find(&self, _: &mut (), (pc, mode): (u32, Mode)) -> Option<((u32, u64), Region, Vec<(u32, Mode)>)> {
        if pc & 3 != 0 {
            return None;
        }
        let region = recomp::discover(&mut |a| Code::phys(a, &mode).and_then(|p| self.word(p)), pc, mode);
        if region.instructions == 0 || region.blank() {
            return None;
        }
        let next = region.exits().into_iter().map(|p| (p, mode)).collect();
        Some(((pc, region.hash), region, next))
    }
    fn emit(&self, _: &mut (), (_, mode): (u32, Mode), region: Region) -> Option<Vec<u8>> {
        crate::jit::emit(&*self.isa, recomp::build(&*self.isa, &region, mode)).ok()
    }
    fn steps(&self) -> u32 {
        (self.text.end - self.text.start).div_ceil(STEP)
    }
    /// D'après leurs premières instructions : STWU R1, -n(R1), ou MFLR R0 après la fin d'une autre (BLR et bourrage).
    fn scan(&self, step: u32) -> Vec<(u32, Mode)> {
        let mode = *self.mode.lock().unwrap();
        let from = self.text.start + step * STEP;
        let (mut v, mut after) = (Vec::new(), false);
        for a in (from..(from + STEP).min(self.text.end)).step_by(4) {
            let Some(w) = self.word(a) else { break };
            match w {
                0x4E80_0020 => after = true,
                0 | 0x6000_0000 => {}
                _ => {
                    if after && (w & 0xFFFF_8000 == 0x9421_8000 || w == 0x7C08_02A6) {
                        v.push((if mode.translated() { 0x8000_0000 | a } else { a }, mode));
                    }
                    after = false;
                }
            }
        }
        v
    }
}
