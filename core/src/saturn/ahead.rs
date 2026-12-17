//! Blocs des SH-2 traduits d'avance (voir `jit::ahead`).
use std::sync::Arc;

use cranelift_codegen::ir::Function;
use cranelift_codegen::isa::OwnedTargetIsa;

use super::code::{code_hash, zone};
use super::sh2_recomp as recomp;
use crate::jit::ahead::{Guest, Live, Memo, STEP};

/// Adresse, fin, littéraux (adresse, taille), empreinte du contenu.
pub type Key = (u32, u32, Arc<[(u32, u32)]>, u64);

pub struct Code {
    /// Mémoires de travail (HWRAM, LWRAM) et de la cartouche, dans l'ordre de `zone`.
    pub zones: [Live; 3],
    pub isa: OwnedTargetIsa,
}

impl Code {
    fn half(&self, own: &[Memo; 3], a: u32) -> u16 {
        if a >> 29 > 1 {
            return 0;
        }
        zone(a).and_then(|(z, o, _)| own[z].half(&self.zones[z], o)).map_or(0, u16::swap_bytes)
    }
}

/// Adresses où mène le code de `start` à `end` : sauts (aussi par un littéral chargé dans un registre), retours
/// d'appels, suite d'un bloc coupé.
pub fn exits(code: &dyn Fn(u32) -> u16, start: u32, end: u32) -> Vec<u32> {
    let mut v = Vec::new();
    let mut lit = [None; 16];
    let mut open = true;
    let mut a = start;
    while a < end {
        let op = code(a) as u32;
        let (n, at) = ((op >> 8 & 15) as usize, a.wrapping_add(4));
        open = true;
        match op >> 12 {
            0xD => {
                let p = (at & !3) + 4 * (op & 0xFF);
                lit[n] = Some((code(p) as u32) << 16 | code(p + 2) as u32);
            }
            8 if op >> 8 & 9 == 9 => v.push(at.wrapping_add(((op & 0xFF) as u8 as i8 as i32 * 2) as u32)),
            0xA | 0xB => {
                v.push(at.wrapping_add(((op << 20) as i32 >> 19) as u32));
                open = op >> 12 == 0xB;
            }
            4 if matches!(op & 0xFF, 0x0B | 0x2B) => {
                v.extend(lit[n]);
                open = op & 0xFF == 0x0B;
            }
            0 if matches!(op & 0xFF, 0x03 | 0x23) => {
                v.extend(lit[n].map(|l: u32| at.wrapping_add(l)));
                open = op & 0xFF == 0x03;
            }
            0 if matches!(op, 0x000B | 0x002B) => open = false,
            _ => {
                a += 2;
                continue;
            }
        }
        // Saut sans suite : le créneau de retard finit le bloc.
        if !open {
            break;
        }
        a += 2;
    }
    if open {
        v.push(end);
    }
    v.sort_unstable();
    v.dedup();
    v
}

impl Guest for Code {
    type At = u32;
    type Key = Key;
    type Region = Function;
    type Own = [Memo; 3];
    fn own(&self) -> [Memo; 3] {
        Default::default()
    }
    fn find(&self, own: &mut [Memo; 3], pc: u32) -> Option<(Key, Function, Vec<u32>)> {
        own.iter().for_each(Memo::clear);
        if pc & 1 != 0 || pc >> 29 > 1 || zone(pc).is_none() {
            return None;
        }
        let code = |a: u32| self.half(own, a);
        if code(pc) == 0 {
            return None;
        }
        let b = recomp::build(&*self.isa, &code, pc, recomp::MAX_INSTRUCTIONS);
        let hash = code_hash(&code, pc, b.end, &b.literals);
        Some(((pc, b.end, b.literals.into(), hash), b.func, exits(&code, pc, b.end)))
    }
    fn emit(&self, _: &mut [Memo; 3], _: u32, func: Function) -> Option<Vec<u8>> {
        crate::jit::emit(&*self.isa, func).ok()
    }
    fn steps(&self) -> u32 {
        (self.zones[0].len + self.zones[1].len) / STEP
    }
    /// D'après leur première instruction : premier registre gardé sur la pile (MOV.L R8 à R14, @-R15 ou STS.L PR,
    /// @-R15) après une instruction qui n'en garde pas.
    fn scan(&self, step: u32) -> Vec<u32> {
        let n = self.zones[0].len / STEP;
        let (z, from, base) = if step < n { (0, step * STEP, 0x0600_0000) } else { (1, (step - n) * STEP, 0x0020_0000) };
        let push = |w: u16| w & 0xFF0F == 0x2F06 && w >> 4 & 15 >= 8 || w == 0x4F22;
        let (mut v, mut last) = (Vec::new(), true);
        for a in (from..from + STEP).step_by(4) {
            let Some(w) = self.zones[z].word(a) else { break };
            for (k, h) in [w as u16, (w >> 16) as u16].into_iter().enumerate() {
                let p = push(h.swap_bytes());
                if p && !last {
                    v.push(base + a + 2 * k as u32);
                }
                last = p;
            }
        }
        v
    }
}
