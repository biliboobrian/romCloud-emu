//! Z80 d'une borne : celui de la Mega Drive en mode exact, avec accès directs par pages de 256 octets.
use std::path::Path;

use super::{Blocks, Check, Span};
use crate::jit::BlockFn;
use crate::md::z80::{self, BusZ80, Z80};
use crate::md::z80_recomp::{self, Opts};

/// Ce que la carte fournit à son Z80, en plus des accès mémoire et des ports.
pub trait HostZ80: BusZ80 + Clone {
    fn span(&self, pc: u16) -> Span;
    /// Octet du programme, sans effet sur le matériel.
    fn code8(&self, a: u16) -> u8;
    fn mark_code(&mut self, from: u32, to: u32);
    /// Code réécrit, ou pages changées sous des blocs non gardés.
    fn take_code_dirty(&mut self) -> bool;
    /// Écriture qui demande l'arrêt du bloc.
    fn sync_flag(&mut self) -> &mut bool;
    fn set_block_cycles(&mut self, c: u32);
    fn differs(&self, other: &Self) -> Option<String>;
}

#[repr(C)]
pub struct Z80Core<B> {
    pub cpu: Z80,
    bus: *mut B,
    pub blocks: Blocks,
    pub check: Check,
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    /// Pages dont l'écriture directe est suspendue : elles portent du code traduit.
    suspended: Vec<(usize, usize)>,
}

impl<B: HostZ80> Z80Core<B> {
    /// `bus` doit vivre aussi longtemps que le processeur, sans changer d'adresse.
    pub fn new(bus: *mut B, dir: Option<&Path>, name: &str, hash: u64) -> Result<Box<Z80Core<B>>, String> {
        let mut c = Box::new(Z80Core { cpu: Z80::default(), bus, blocks: Blocks::new(dir, name, hash)?, check: Check::default(), read_map: vec![0; 256], write_map: vec![0; 256], suspended: Vec::new() });
        c.cpu.exact = true;
        c.cpu.read_map = c.read_map.as_ptr() as usize;
        c.cpu.write_map = c.write_map.as_ptr() as usize;
        let h = &mut c.cpu.helpers;
        h[z80_recomp::H_READ] = h_read::<B> as *const () as usize;
        h[z80_recomp::H_WRITE] = h_write::<B> as *const () as usize;
        h[z80_recomp::H_IN] = h_in::<B> as *const () as usize;
        h[z80_recomp::H_OUT] = h_out::<B> as *const () as usize;
        h[z80_recomp::H_DAA] = h_daa as *const () as usize;
        c.cpu.reset();
        Ok(c)
    }

    pub fn bus(&mut self) -> &mut B {
        // SAFETY : adresse donnée par la carte, qui possède le bus et ce processeur.
        unsafe { &mut *self.bus }
    }

    /// Page de 256 octets en accès direct (None : par le bus).
    pub fn map(&mut self, page: usize, read: Option<*const u8>, write: Option<*mut u8>) {
        self.read_map[page] = read.map_or(0, |p| p as usize);
        self.write_map[page] = write.map_or(0, |p| p as usize);
    }
    pub fn map_write(&mut self, page: usize, write: Option<*mut u8>) {
        self.write_map[page] = write.map_or(0, |p| p as usize);
    }

    pub fn reset(&mut self) {
        self.cpu.reset();
    }

    pub fn irq(&mut self) -> u32 {
        // SAFETY : voir `bus`.
        self.cpu.irq(unsafe { &mut *self.bus })
    }
    pub fn nmi(&mut self) -> u32 {
        // SAFETY : voir `bus`.
        self.cpu.nmi(unsafe { &mut *self.bus })
    }

    fn block(&mut self) -> BlockFn {
        let pc = self.cpu.pc;
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let span = bus.span(pc);
        if let Some(f) = self.blocks.get(span.key) {
            return f;
        }
        let build = |n: usize| z80_recomp::build_opt(&*self.blocks.jit.isa, &|a| bus.code8(a), pc, n, Opts { exact: true, direct: true });
        let mut n = z80_recomp::MAX_INSTRUCTIONS;
        let mut built = build(n);
        while built.end > span.end && n > 1 {
            n = (built.instructions - 1).clamp(1, n - 1);
            built = build(n);
        }
        let keep = span.keep && built.end <= span.end;
        if !keep {
            bus.mark_code(pc as u32, built.end.max(pc as u32 + 1));
            for p in (pc as usize >> 8)..=((built.end.max(pc as u32 + 1) - 1) as usize >> 8) {
                let w = std::mem::take(&mut self.write_map[p & 0xFF]);
                if w != 0 {
                    self.suspended.push((p & 0xFF, w));
                }
            }
        }
        self.blocks.add(span.key, built.func, keep)
    }

    /// Un bloc (ou l'attente après HALT) ; rend ses cycles.
    #[inline]
    pub fn exec(&mut self) -> u32 {
        if self.cpu.halted {
            self.cpu.ei_delay = false;
            return 4;
        }
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        if bus.take_code_dirty() {
            self.blocks.forget();
            for (p, w) in self.suspended.drain(..) {
                self.write_map[p] = w;
            }
        }
        let f = self.block();
        self.blocks.run += 1;
        *bus.sync_flag() = false;
        if self.check.on {
            return self.exec_checked(f);
        }
        // SAFETY : bloc traduit pour ce processeur, dont les pages directes sont valides.
        unsafe { f(self as *mut Self as *mut u8) }
    }

    fn exec_checked(&mut self, f: BlockFn) -> u32 {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let (mut z, mut other) = (self.cpu.clone(), bus.clone());
        let pc = self.cpu.pc;
        let cycles = unsafe { f(self as *mut Self as *mut u8) };
        let mut done = 0;
        let mut n = 0;
        while done < cycles && n < 200 {
            other.set_block_cycles(done);
            done += z.step(&mut other);
            n += 1;
            if z.halted || z.ei_delay {
                break;
            }
        }
        self.check.blocks += 1;
        let regs = |z: &Z80| ([z.a, z.f, z.b, z.c, z.d, z.e, z.h, z.l, z.r, z.i, z.im, z.q], z.alt, [z.ix, z.iy, z.sp, z.pc, z.wz], [z.iff1, z.iff2, z.halted, z.ei_delay]);
        let mem = bus.differs(&other);
        if regs(&z) != regs(&self.cpu) || mem.is_some() || done != cycles {
            let s = format!("Z80 bloc {pc:04X} ({n} instructions, {done} cycles contre {cycles}) {} : interpréteur {:02X?}, traduit {:02X?}", mem.unwrap_or_default(), regs(&z), regs(&self.cpu));
            self.check.note(s);
        }
        cycles
    }
}

// --- Runtime du code recompilé (reçoit l'adresse du processeur) ---

fn core<'a, B>(c: *mut Z80Core<B>) -> (&'a mut Z80, &'a mut B) {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    unsafe { (&mut (*c).cpu, &mut *(*c).bus) }
}
extern "C" fn h_read<B: HostZ80>(c: *mut Z80Core<B>, a: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.read(a as u16) as u32
}
extern "C" fn h_write<B: HostZ80>(c: *mut Z80Core<B>, a: u32, v: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.write(a as u16, v as u8);
    *bus.sync_flag() as u32
}
extern "C" fn h_in<B: HostZ80>(c: *mut Z80Core<B>, p: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.port_in(p as u16) as u32
}
extern "C" fn h_out<B: HostZ80>(c: *mut Z80Core<B>, p: u32, v: u32) -> u32 {
    let (cpu, bus) = core(c);
    bus.set_block_cycles(cpu.cycles);
    bus.port_out(p as u16, v as u8);
    *bus.sync_flag() as u32
}
extern "C" fn h_daa(a: u32, f: u32) -> u32 {
    let (a, f) = z80::daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}
