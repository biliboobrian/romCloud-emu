//! 68EC000 du son : celui de la Mega Drive (mode exact), sur la RAM du son et les registres du SCSP.
use std::collections::HashMap;

use super::scsp::Scsp;
use crate::arcade::cpu::m68000::{Host68k, M68kCore};
use crate::arcade::cpu::Span;
use crate::jit::BlockFn;
use crate::md::m68k::Bus68k;
use crate::md::recomp;

const PAGE: u32 = 4096;

/// Blocs déjà traduits, repris d'après leur contenu : les pilotes modifient souvent leur propre code.
#[derive(Default)]
pub struct Known {
    blocks: HashMap<u32, Vec<(u32, u64, BlockFn)>>,
}

fn content(ram: &[u8], from: u32, to: u32) -> u64 {
    let (a, b) = ((from & 0x7FFFF) as usize, (to & 0x7FFFF) as usize);
    crate::jit::hash_fast(&ram[a..b.max(a)])
}

impl Known {
    /// Un bloc ; rend ses cycles.
    pub fn exec(&mut self, core: &mut Core, bus: &mut SoundBus) -> u32 {
        if bus.take_code_dirty() {
            core.blocks.forget();
        }
        let pc = core.cpu.pc & 0xFF_FFFF;
        // Trace et adresses impaires : au processeur commun.
        if pc < 0x8_0000 && pc & 1 == 0 && core.cpu.sr & 0x8000 == 0 && core.blocks.get(pc).is_none() {
            // SAFETY : voir `SoundBus::s`.
            let ram = unsafe { &(*bus.scsp).ram };
            let list = self.blocks.entry(pc).or_default();
            let (f, end) = match list.iter().find(|k| content(ram, pc, k.0) == k.1) {
                Some(k) => (k.2, k.0),
                None => {
                    let o = recomp::Opts { exact: true, direct: true };
                    let mut n = recomp::MAX_INSTRUCTIONS;
                    let mut b = recomp::build_opt(&*core.blocks.jit.isa, &|a| bus.code16(a & 0xFF_FFFF), pc, n, o);
                    while b.end > 0x8_0000 && n > 1 {
                        n = (b.instructions - 1).clamp(1, n - 1);
                        b = recomp::build_opt(&*core.blocks.jit.isa, &|a| bus.code16(a & 0xFF_FFFF), pc, n, o);
                    }
                    let end = b.end.clamp(pc + 2, 0x7_FFFE);
                    let (f, _) = core.blocks.jit.compile_code(pc, b.func).unwrap_or_else(|e| panic!("bloc {pc:06X} du 68000 non traduit : {e}"));
                    if list.len() >= 256 {
                        list.remove(0);
                    }
                    list.push((end, content(ram, pc, end), f));
                    (f, end)
                }
            };
            core.blocks.jit.insert(pc, f);
            core.blocks.volatile.push(pc);
            bus.mark_code(pc, end);
            for p in pc / PAGE..=(end - 1) / PAGE {
                core.map_write(p as usize, None);
            }
        }
        core.exec()
    }
}

#[derive(Clone)]
pub struct SoundBus {
    pub scsp: *mut Scsp,
    /// Mots qui portent du code traduit.
    marks: Vec<u8>,
    dirty: bool,
    sync: bool,
}

pub type Core = M68kCore<SoundBus>;

impl SoundBus {
    pub fn new(scsp: *mut Scsp) -> SoundBus {
        SoundBus { scsp, marks: vec![0; 0x4_0000], dirty: false, sync: false }
    }
    fn s(&mut self) -> &mut Scsp {
        // SAFETY : le SCSP vit aussi longtemps que la machine.
        unsafe { &mut *self.scsp }
    }
    /// Écriture venue d'ailleurs (SH-2, DMA).
    pub fn wrote(&mut self, a: u32, n: u32) {
        let mut k = (a & 0x7FFFF) >> 1;
        let last = ((a & 0x7FFFF) + n.max(1) - 1) >> 1;
        while k <= last && k < 0x4_0000 {
            if self.marks[k as usize] != 0 {
                self.dirty = true;
            }
            k += 1;
        }
    }
}

impl Bus68k for SoundBus {
    fn read8(&mut self, a: u32) -> u8 {
        let a = a & 0x1F_FFFF;
        if a < 0x10_0000 {
            self.s().ram[(a & 0x7FFFF) as usize]
        } else {
            let w = self.s().read16(a & 0xFFE);
            if a & 1 == 0 {
                (w >> 8) as u8
            } else {
                w as u8
            }
        }
    }
    fn read16(&mut self, a: u32) -> u16 {
        let a = a & 0x1F_FFFE;
        if a < 0x10_0000 {
            let o = (a & 0x7FFFE) as usize;
            let r = &self.s().ram;
            u16::from_be_bytes([r[o], r[o + 1]])
        } else {
            self.s().read16(a & 0xFFE)
        }
    }
    fn write8(&mut self, a: u32, v: u8) {
        let a = a & 0x1F_FFFF;
        if a < 0x10_0000 {
            self.s().ram[(a & 0x7FFFF) as usize] = v;
            self.wrote(a, 1);
            self.sync |= self.dirty;
        } else {
            self.s().write8(a & 0xFFF, v);
            self.after_reg();
        }
    }
    fn write16(&mut self, a: u32, v: u16) {
        let a = a & 0x1F_FFFE;
        if a < 0x10_0000 {
            let o = (a & 0x7FFFE) as usize;
            self.s().ram[o..o + 2].copy_from_slice(&v.to_be_bytes());
            self.wrote(a, 2);
            self.sync |= self.dirty;
        } else {
            self.s().write16(a & 0xFFE, v);
            self.after_reg();
        }
    }
}

impl SoundBus {
    /// Après un registre : DMA du SCSP, interruption à prendre.
    fn after_reg(&mut self) {
        if let Some((a, b)) = self.s().dma_wrote.take() {
            self.wrote(a, b - a);
        }
        self.sync = true;
    }
}

impl Host68k for SoundBus {
    fn span(&self, pc: u32) -> Span {
        Span { key: pc & 0x7FFFF, keep: false, end: 0x8_0000 }
    }
    fn code16(&self, a: u32) -> u16 {
        let o = (a & 0x7FFFE) as usize;
        // SAFETY : voir `s`.
        let r = unsafe { &(*self.scsp).ram };
        u16::from_be_bytes([r[o], r[o + 1]])
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for k in from >> 1..=(to - 1) >> 1 {
            self.marks[(k & 0x3_FFFF) as usize] = 1;
        }
    }
    fn take_code_dirty(&mut self) -> bool {
        if self.dirty {
            self.dirty = false;
            self.marks.fill(0);
            return true;
        }
        false
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.sync
    }
    fn set_block_cycles(&mut self, _: u32) {}
    fn differs(&self, _: &Self) -> Option<String> {
        None
    }
}

/// Tables d'accès direct : RAM du son.
pub fn map(core: &mut Core, scsp: &mut Scsp) {
    let p = scsp.ram.as_mut_ptr();
    for i in 0..0x8_0000 / PAGE {
        // SAFETY : page entière de la RAM du son.
        let q = unsafe { p.add((i * PAGE) as usize) };
        core.map(i as usize, Some(q), Some(q));
    }
}
