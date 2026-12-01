//! 68EC000 du son : celui de la Mega Drive (mode exact), sur la RAM du son et les registres du SCSP.
use super::scsp::Scsp;
use crate::arcade::cpu::m68000::{Host68k, M68kCore};
use crate::arcade::cpu::Span;
use crate::md::m68k::Bus68k;

const PAGE: u32 = 4096;

#[derive(Clone)]
pub struct SoundBus {
    pub scsp: *mut Scsp,
    /// Rangs de 16 octets qui portent du code traduit.
    marks: Vec<u8>,
    dirty: bool,
    sync: bool,
}

pub type Core = M68kCore<SoundBus>;

impl SoundBus {
    pub fn new(scsp: *mut Scsp) -> SoundBus {
        SoundBus { scsp, marks: vec![0; 0x8000], dirty: false, sync: false }
    }
    fn s(&mut self) -> &mut Scsp {
        // SAFETY : le SCSP vit aussi longtemps que la machine.
        unsafe { &mut *self.scsp }
    }
    /// Écriture venue d'ailleurs (SH-2, DMA).
    pub fn wrote(&mut self, a: u32, n: u32) {
        let mut k = (a & 0x7FFFF) >> 4;
        let last = ((a & 0x7FFFF) + n.max(1) - 1) >> 4;
        while k <= last && k < 0x8000 {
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
        for k in from >> 4..=(to - 1) >> 4 {
            self.marks[(k & 0x7FFF) as usize] = 1;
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
