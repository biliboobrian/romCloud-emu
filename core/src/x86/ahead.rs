//! Régions x86 traduites d'avance (voir `jit::ahead`).
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use cranelift_codegen::isa::OwnedTargetIsa;

use super::decode::{decode, Insn};
use super::engine::{hash_of, sites_of, Engine};
use super::mem::P_PRESENT;
use super::recomp::{self, Mode};
use super::{Stop, EXC_PF, R};
use crate::jit::ahead::{Guest, Live, Memo, STEP};

/// Adresse, variante (clé du moteur), étendues lues, blocs à accès par routines, empreinte du contenu.
pub type Key = (u32, u32, Arc<[(u32, u32)]>, u32, u64);

pub struct Code {
    pub ram: Live,
    /// Table des pages (voir `mem::Mem::pt`).
    pub pages: Live,
    /// Sections de code (adresses) : où chercher des fonctions.
    pub text: Vec<std::ops::Range<u32>>,
    pub hle: std::ops::Range<u32>,
    pub isa: OwnedTargetIsa,
    /// Blocs de code à accès par routines.
    pub sites: Mutex<Arc<HashSet<u32>>>,
    /// Variante de la dernière région demandée : celle des fonctions trouvées dans la mémoire.
    pub mode: Mutex<Mode>,
}

impl Code {
    fn phys(&self, a: u32) -> Option<u32> {
        let e = self.pages.word((a >> 12) * 4)?;
        (e & P_PRESENT != 0).then_some((e & !0xFFF) | (a & 0xFFF))
    }
    fn fetch(&self, own: &Memo, pc: u32) -> R<Insn> {
        if self.hle.contains(&pc) {
            return Err(Stop::Fault(EXC_PF));
        }
        decode(pc, &mut |a| self.phys(a).and_then(|p| own.byte(&self.ram, p)).ok_or(a)).map_err(|_| Stop::Fault(EXC_PF))
    }
}

impl Guest for Code {
    type At = (u32, Mode);
    type Key = Key;
    type Region = Arc<HashSet<u32>>;
    type Own = Memo;
    fn own(&self) -> Memo {
        Memo::default()
    }
    fn find(&self, own: &mut Memo, (pc, mode): (u32, Mode)) -> Option<(Key, Self::Region, Vec<(u32, Mode)>)> {
        own.clear();
        let shape = recomp::shape(&mut |a| self.fetch(own, a), pc)?;
        // Mémoire vide (ADD [EAX], AL).
        if (0..4).all(|k| self.phys(pc.wrapping_add(k)).and_then(|p| own.byte(&self.ram, p)) == Some(0)) {
            return None;
        }
        let sites = self.sites.lock().unwrap().clone();
        let hash = hash_of(&shape.ranges, |a| self.phys(a).and_then(|p| own.byte(&self.ram, p)))?;
        let key = (pc, Engine::key_for(mode, shape.x87, shape.sse), shape.ranges.clone().into(), sites_of(&shape.ranges, &sites), hash);
        Some((key, sites, shape.exits.into_iter().map(|p| (p, mode)).collect()))
    }
    fn emit(&self, own: &mut Memo, (pc, mode): (u32, Mode), sites: Self::Region) -> Option<Vec<u8>> {
        let built = recomp::build(&*self.isa, &mut |a| self.fetch(own, a), pc, mode, &sites, false)?;
        crate::jit::emit(&*self.isa, built.func).ok()
    }
    fn steps(&self) -> u32 {
        self.text.iter().map(|t| (t.end - t.start).div_ceil(STEP)).sum()
    }
    /// Après du bourrage (INT3, NOP), à une adresse multiple de 16 ; ou PUSH EBP, MOV EBP, ESP.
    fn scan(&self, mut step: u32) -> Vec<(u32, Mode)> {
        let mode = *self.mode.lock().unwrap();
        let mut v = Vec::new();
        for t in &self.text {
            let n = (t.end - t.start).div_ceil(STEP);
            if step >= n {
                step -= n;
                continue;
            }
            let from = t.start + step * STEP;
            let byte = |a: u32| self.phys(a).and_then(|p| self.ram.word(p)).map(|w| (w >> (8 * (a & 3))) as u8);
            let mut last = 0u32;
            for a in from..(from + STEP).min(t.end) {
                let b = byte(a).unwrap_or(0);
                let prev = last as u8;
                if a & 15 == 0 && matches!(prev, 0xCC | 0x90) && !matches!(b, 0xCC | 0x90 | 0) {
                    v.push((a, mode));
                }
                last = last << 8 | b as u32;
                if matches!(last & 0xFF_FFFF, 0x55_8BEC | 0x55_89E5) && a >= from + 2 && (a - 2) & 15 != 0 {
                    v.push((a - 2, mode));
                }
            }
            break;
        }
        v
    }
}
