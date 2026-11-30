//! 68000 d'une borne : celui de la Mega Drive en mode exact, avec accès directs par pages de 4 Ko.
use std::path::Path;

use super::{Blocks, Check, Span};
use crate::jit::BlockFn;
use crate::md::m68k::{self, Bus68k, M68k};
use crate::md::recomp::{self, Opts};

/// Ce que la carte fournit à son 68000, en plus des accès mémoire.
pub trait Host68k: Bus68k + Clone {
    fn span(&self, pc: u32) -> Span;
    /// Mot du programme, sans effet sur le matériel.
    fn code16(&self, a: u32) -> u16;
    /// La RAM `from..to` porte du code traduit : ses écritures doivent passer par le bus.
    fn mark_code(&mut self, from: u32, to: u32);
    /// Code réécrit depuis le dernier appel (les marques sont alors effacées).
    fn take_code_dirty(&mut self) -> bool;
    /// Écriture qui demande l'arrêt du bloc (rendu au code recompilé), remis à zéro avant chaque bloc.
    fn sync_flag(&mut self) -> &mut bool;
    /// Cycles écoulés depuis le début du bloc à l'accès en cours.
    fn set_block_cycles(&mut self, c: u32);
    /// Essais : différence de mémoire avec `other`.
    fn differs(&self, other: &Self) -> Option<String>;
}

/// En tête : l'état du processeur, dont le code recompilé reçoit l'adresse.
#[repr(C)]
pub struct M68kCore<B> {
    pub cpu: M68k,
    bus: *mut B,
    pub blocks: Blocks,
    pub check: Check,
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    /// Pages dont l'écriture directe est suspendue : elles portent du code traduit.
    suspended: Vec<(usize, usize)>,
    /// Adresses (clés) des instructions déjà traduites.
    covered: std::collections::HashSet<u32>,
}

const TRACE: u32 = 0x8000_0000;

impl<B: Host68k> M68kCore<B> {
    /// `bus` doit vivre aussi longtemps que le processeur, sans changer d'adresse.
    pub fn new(bus: *mut B, dir: Option<&Path>, name: &str, hash: u64) -> Result<Box<M68kCore<B>>, String> {
        let mut c = Box::new(M68kCore { cpu: M68k::default(), bus, blocks: Blocks::new(dir, name, hash)?, check: Check::default(), read_map: vec![0; 4096], write_map: vec![0; 4096], suspended: Vec::new(), covered: Default::default() });
        c.cpu.exact = true;
        c.cpu.read_map = c.read_map.as_ptr() as usize;
        c.cpu.write_map = c.write_map.as_ptr() as usize;
        let h = &mut c.cpu.helpers;
        h[recomp::H_READ8] = h_read8::<B> as *const () as usize;
        h[recomp::H_READ16] = h_read16::<B> as *const () as usize;
        h[recomp::H_WRITE8] = h_write8::<B> as *const () as usize;
        h[recomp::H_WRITE16] = h_write16::<B> as *const () as usize;
        h[recomp::H_EXCEPTION] = h_exception::<B> as *const () as usize;
        h[recomp::H_DIVIDE] = h_divide::<B> as *const () as usize;
        h[recomp::H_SHIFT] = h_shift as *const () as usize;
        h[recomp::H_BCD] = h_bcd as *const () as usize;
        h[recomp::H_SET_SR] = h_set_sr::<B> as *const () as usize;
        h[recomp::H_STOP] = h_stop::<B> as *const () as usize;
        h[recomp::H_RTE] = h_rte::<B> as *const () as usize;
        h[recomp::H_FAULT] = h_fault::<B> as *const () as usize;
        Ok(c)
    }

    pub fn bus(&mut self) -> &mut B {
        // SAFETY : adresse donnée par la carte, qui possède le bus et ce processeur.
        unsafe { &mut *self.bus }
    }

    /// Page de 4 Ko `page` en accès direct (None : par le bus).
    pub fn map(&mut self, page: usize, read: Option<*const u8>, write: Option<*mut u8>) {
        self.read_map[page] = read.map_or(0, |p| p as usize);
        self.write_map[page] = write.map_or(0, |p| p as usize);
    }
    pub fn map_write(&mut self, page: usize, write: Option<*mut u8>) {
        self.write_map[page] = write.map_or(0, |p| p as usize);
    }

    pub fn reset(&mut self) {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let helpers = (self.cpu.helpers, self.cpu.read_map, self.cpu.write_map);
        self.cpu = M68k::default();
        (self.cpu.helpers, self.cpu.read_map, self.cpu.write_map) = helpers;
        self.cpu.exact = true;
        self.cpu.reset(bus);
    }

    /// Interruption de niveau `level` si le masque la permet ; cycles (0 : refusée).
    #[inline]
    pub fn interrupt(&mut self, level: u8) -> u32 {
        if level as u16 <= (self.cpu.sr >> 8) & 7 && level != 7 {
            return 0;
        }
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        self.cpu.cycles = 0;
        if self.cpu.interrupt(bus, level) {
            self.cpu.cycles.max(4)
        } else {
            0
        }
    }

    fn block(&mut self, pc: u32, limit: usize) -> BlockFn {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let span = bus.span(pc);
        let key = span.key | if limit == 1 { TRACE } else { 0 };
        if let Some(f) = self.blocks.get(key) {
            return f;
        }
        let build = |n: usize| recomp::build_opt(&*self.blocks.jit.isa, &|a| bus.code16(a & 0xFF_FFFF), pc, n, Opts { exact: true, direct: true });
        // Entrée au milieu d'un bloc déjà traduit (boucles déroulées, entrées calculées) : bloc court.
        let mut n = if self.covered.contains(&key) { limit.min(8) } else { limit };
        let mut built = build(n);
        while built.end > span.end && n > 1 {
            n = (built.instructions - 1).clamp(1, n - 1);
            built = build(n);
        }
        let keep = span.keep && built.end <= span.end;
        if !keep {
            bus.mark_code(pc, built.end.max(pc + 2));
            for p in (pc as usize >> 12)..=((built.end.max(pc as u32 + 1) - 1) as usize >> 12) {
                let w = std::mem::take(&mut self.write_map[p & 0xFFF]);
                if w != 0 {
                    self.suspended.push((p & 0xFFF, w));
                }
            }
        }
        for a in (pc..built.end).step_by(2) {
            self.covered.insert(key & 0xFF00_0000 | a & 0xFF_FFFF);
        }
        self.blocks.add(key, built.func, keep)
    }

    /// Traduction d'avance du code gardé atteignable depuis `entries` (sauts et appels suivis).
    pub fn precompile(&mut self, entries: &[u32], limit: usize) -> usize {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let mut work = entries.to_vec();
        let mut seen = std::collections::HashSet::new();
        let mut n = 0;
        while let Some(pc) = work.pop() {
            let pc = pc & 0xFF_FFFF;
            let span = bus.span(pc);
            if n >= limit || pc & 1 != 0 || !span.keep || !seen.insert(span.key) || self.blocks.get(span.key).is_some() {
                continue;
            }
            let built = recomp::build_opt(&*self.blocks.jit.isa, &|a| bus.code16(a & 0xFF_FFFF), pc, recomp::MAX_INSTRUCTIONS, Opts { exact: true, direct: true });
            if built.end > span.end {
                continue;
            }
            for a in (pc..built.end).step_by(2) {
                self.covered.insert(span.key & 0xFF00_0000 | a);
            }
            work.extend(&built.successors);
            self.blocks.add(span.key, built.func, true);
            n += 1;
        }
        n
    }

    /// Un bloc ; rend ses cycles.
    #[inline]
    pub fn exec(&mut self) -> u32 {
        let bus = unsafe { &mut *self.bus };
        if bus.take_code_dirty() {
            self.blocks.forget();
            for (p, w) in self.suspended.drain(..) {
                self.write_map[p] = w;
            }
        }
        let pc = self.cpu.pc & 0xFF_FFFF;
        if pc & 1 != 0 {
            let a = self.cpu.pc;
            return self.cpu.raise_address(bus, a, 0x3_0000);
        }
        let trace = self.cpu.sr & 0x8000 != 0;
        let f = self.block(pc, if trace { 1 } else { recomp::MAX_INSTRUCTIONS });
        self.blocks.run += 1;
        *bus.sync_flag() = false;
        let mut c = if self.check.on {
            self.exec_checked(f)
        } else {
            // SAFETY : bloc traduit pour ce processeur, dont les pages directes sont valides.
            unsafe { f(self as *mut Self as *mut u8) }
        };
        if trace {
            // Trace après l'instruction (celles refusées l'ont déjà effacée en entrant dans leur exception).
            if self.cpu.sr & 0x8000 != 0 || self.cpu.pc & 0xFF_FFFF != pc {
                c += self.cpu.raise(bus, 9);
            }
        }
        c
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état ; la suite part du code traduit.
    fn exec_checked(&mut self, f: BlockFn) -> u32 {
        let bus = unsafe { &mut *self.bus };
        let (mut cpu, mut other) = (self.cpu.clone(), bus.clone());
        let pc = self.cpu.pc;
        let cycles = unsafe { f(self as *mut Self as *mut u8) };
        let mut done = 0;
        let mut n = 0;
        while done < cycles && !cpu.stopped && n < 200 {
            let op = other.code16(cpu.pc & 0xFF_FFFF);
            other.set_block_cycles(done + crate::md::m68k_info::cycles(op));
            cpu.step_exact(&mut other);
            done += cpu.cycles;
            n += 1;
        }
        self.check.blocks += 1;
        let (a, b) = (&cpu, &self.cpu);
        let regs = (a.d, a.a, a.sr, a.pc, a.other_sp, a.stopped) == (b.d, b.a, b.sr, b.pc, b.other_sp, b.stopped);
        let mem = bus.differs(&other);
        if !regs || mem.is_some() || done != cycles {
            let s = format!(
                "68000 bloc {pc:06X} ({n} instructions, {done} cycles contre {cycles}) {} : interpréteur {:08X?} {:08X?} {:04X} {:06X}, traduit {:08X?} {:08X?} {:04X} {:06X}",
                mem.unwrap_or_default(),
                a.d,
                a.a,
                a.sr,
                a.pc,
                b.d,
                b.a,
                b.sr,
                b.pc
            );
            self.check.note(s);
        }
        cycles
    }
}

// --- Runtime du code recompilé (reçoit l'adresse du processeur) ---

fn core<'a, B>(c: *mut M68kCore<B>) -> (&'a mut M68k, &'a mut B) {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    unsafe { (&mut (*c).cpu, &mut *(*c).bus) }
}
extern "C" fn h_read8<B: Host68k>(c: *mut M68kCore<B>, a: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.read8(a) as u32
}
extern "C" fn h_read16<B: Host68k>(c: *mut M68kCore<B>, a: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.read16(a) as u32
}
extern "C" fn h_write8<B: Host68k>(c: *mut M68kCore<B>, a: u32, v: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.write8(a, v as u8);
    *bus.sync_flag() as u32
}
extern "C" fn h_write16<B: Host68k>(c: *mut M68kCore<B>, a: u32, v: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.write16(a, v as u16);
    *bus.sync_flag() as u32
}
extern "C" fn h_exception<B: Host68k>(c: *mut M68kCore<B>, vector: u32) -> u32 {
    let (cpu, bus) = core(c);
    cpu.raise(bus, vector)
}
extern "C" fn h_divide<B: Host68k>(c: *mut M68kCore<B>, info: u32, s: u32) -> u32 {
    let (cpu, bus) = core(c);
    cpu.divide_rt(bus, info, s)
}
extern "C" fn h_shift(packed: u32, v: u32, count: u32, sr: u32) -> u64 {
    let (r, sr) = m68k::shift_op((packed & 3) as u16, packed & 4 != 0, packed >> 3, count, v, sr as u16);
    r as u64 | (sr as u64) << 32
}
extern "C" fn h_bcd(add: u32, d: u32, s: u32, sr: u32) -> u32 {
    let (r, sr) = m68k::bcd_op(add != 0, d, s, sr as u16);
    r | (sr as u32) << 16
}
extern "C" fn h_set_sr<B: Host68k>(c: *mut M68kCore<B>, v: u32) -> u32 {
    core(c).0.set_sr(v as u16);
    0
}
extern "C" fn h_stop<B: Host68k>(c: *mut M68kCore<B>, v: u32) -> u32 {
    let cpu = core(c).0;
    cpu.set_sr(v as u16);
    cpu.stopped = true;
    0
}
extern "C" fn h_rte<B: Host68k>(c: *mut M68kCore<B>) -> u32 {
    let (cpu, bus) = core(c);
    cpu.rte(bus)
}
extern "C" fn h_fault<B: Host68k>(c: *mut M68kCore<B>, a: u32, info: u32) -> u32 {
    let (cpu, bus) = core(c);
    cpu.raise_address(bus, a, info)
}
