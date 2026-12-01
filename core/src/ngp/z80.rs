//! Z80 du son : traducteur de la Mega Drive en mode exact, comme `arcade/cpu/z80.rs`, mais les pilotes sonores
//! gardent leurs variables au milieu de leur code. Un bloc oublié est donc repris si son contenu est revenu
//! (ou n'a pas changé) au lieu d'être retraduit.
use std::collections::HashMap;

use super::sound::SoundBus;
use crate::arcade::cpu::Check;
use crate::jit::{BlockFn, Jit};
use crate::md::z80::{self, BusZ80, Z80};
use crate::md::z80_recomp::{self, Opts};

/// Au-delà, le code traduit est jeté en entier (sa mémoire n'est pas rendue bloc par bloc).
const MAX_BLOCKS: usize = 20_000;

#[repr(C)]
pub struct SoundCpu {
    pub cpu: Z80,
    bus: *mut SoundBus,
    jit: Jit,
    table: Vec<Option<BlockFn>>,
    /// Traductions par adresse : octets traduits, code.
    known: HashMap<u16, Vec<(Vec<u8>, BlockFn)>>,
    count: usize,
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    pub check: Check,
    pub run: u64,
    pub compiled: u64,
}

impl SoundCpu {
    /// `bus` doit vivre aussi longtemps que le processeur, sans changer d'adresse.
    pub fn new(bus: *mut SoundBus) -> Result<Box<SoundCpu>, String> {
        let mut c = Box::new(SoundCpu {
            cpu: Z80::default(),
            bus,
            jit: Jit::with_opt(None, 0, "none")?,
            table: vec![None; 0x1_0000],
            known: HashMap::new(),
            count: 0,
            read_map: vec![0; 256],
            write_map: vec![0; 256],
            check: Check::default(),
            run: 0,
            compiled: 0,
        });
        c.cpu.exact = true;
        c.cpu.read_map = c.read_map.as_ptr() as usize;
        c.cpu.write_map = c.write_map.as_ptr() as usize;
        let h = &mut c.cpu.helpers;
        h[z80_recomp::H_READ] = h_read as *const () as usize;
        h[z80_recomp::H_WRITE] = h_write as *const () as usize;
        h[z80_recomp::H_IN] = h_in as *const () as usize;
        h[z80_recomp::H_OUT] = h_out as *const () as usize;
        h[z80_recomp::H_DAA] = h_daa as *const () as usize;
        c.cpu.reset();
        // Lectures directes de la RAM ; les écritures passent par le bus (elles peuvent toucher du code).
        // SAFETY : la RAM du bus ne change pas d'adresse.
        let ram = unsafe { (*bus).ram.as_ptr() };
        for p in 0..16 {
            c.read_map[p] = unsafe { ram.add(p * 256) } as usize;
        }
        Ok(c)
    }
    fn bus(&mut self) -> &'static mut SoundBus {
        // SAFETY : adresse donnée par la machine, qui possède le bus et ce processeur.
        unsafe { &mut *self.bus }
    }
    pub fn reset(&mut self) {
        self.cpu.reset();
    }
    pub fn irq(&mut self) -> u32 {
        let b = self.bus();
        self.cpu.irq(b)
    }
    pub fn nmi(&mut self) -> u32 {
        let b = self.bus();
        self.cpu.nmi(b)
    }

    fn block(&mut self) -> BlockFn {
        let pc = self.cpu.pc;
        if let Some(f) = self.table[pc as usize] {
            return f;
        }
        let bus = self.bus();
        let byte = |i: usize| bus.code8(pc.wrapping_add(i as u16));
        if let Some((code, f)) = self.known.get(&pc).and_then(|l| l.iter().find(|(code, _)| code.iter().enumerate().all(|(i, &b)| byte(i) == b))) {
            bus.mark_code(pc as u32, pc as u32 + code.len() as u32);
            let f = *f;
            self.table[pc as usize] = Some(f);
            return f;
        }
        if self.count >= MAX_BLOCKS {
            if let Ok(j) = Jit::with_opt(None, 0, "none") {
                self.jit = j;
            }
            self.known.clear();
            self.table.fill(None);
            self.count = 0;
        }
        let built = z80_recomp::build_opt(&*self.jit.isa, &|a| bus.code8(a), pc, z80_recomp::MAX_INSTRUCTIONS, Opts { exact: true, direct: true });
        let end = built.end.max(pc as u32 + 1);
        let code: Vec<u8> = (0..(end - pc as u32) as usize).map(byte).collect();
        bus.mark_code(pc as u32, end);
        self.count += 1;
        self.compiled += 1;
        let f = self.jit.compile_with(self.count as u32, built.func, false).unwrap_or_else(|e| panic!("Z80 : bloc {pc:04X} non traduit : {e}"));
        self.known.entry(pc).or_default().push((code, f));
        self.table[pc as usize] = Some(f);
        f
    }

    /// Un bloc (ou l'attente après HALT) ; rend ses cycles.
    pub fn exec(&mut self) -> u32 {
        if self.cpu.halted {
            self.cpu.ei_delay = false;
            return 4;
        }
        let bus = self.bus();
        if bus.take_code_dirty() {
            self.table.fill(None);
        }
        let f = self.block();
        self.run += 1;
        bus.sync = false;
        if self.check.on {
            return self.exec_checked(f);
        }
        // SAFETY : bloc traduit pour ce processeur, dont les pages directes sont valides.
        unsafe { f(self as *mut Self as *mut u8) }
    }

    fn exec_checked(&mut self, f: BlockFn) -> u32 {
        let bus = self.bus();
        // Le son produit n'est pas copié.
        let sound = std::mem::take(&mut bus.psg.out);
        let (mut z, mut other) = (self.cpu.clone(), bus.clone());
        bus.psg.out = sound;
        let pc = self.cpu.pc;
        let cycles = unsafe { f(self as *mut Self as *mut u8) };
        let mut done = 0;
        let mut n = 0;
        while done < cycles && n < 200 {
            other.now = done;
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

fn parts<'a>(c: *mut SoundCpu) -> &'a mut SoundBus {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    unsafe {
        let bus = &mut *(*c).bus;
        bus.now = (*c).cpu.cycles;
        bus
    }
}
extern "C" fn h_read(c: *mut SoundCpu, a: u32) -> u32 {
    parts(c).read(a as u16) as u32
}
extern "C" fn h_write(c: *mut SoundCpu, a: u32, v: u32) -> u32 {
    let bus = parts(c);
    bus.write(a as u16, v as u8);
    bus.sync as u32
}
extern "C" fn h_in(c: *mut SoundCpu, p: u32) -> u32 {
    parts(c).port_in(p as u16) as u32
}
extern "C" fn h_out(c: *mut SoundCpu, p: u32, v: u32) -> u32 {
    let bus = parts(c);
    bus.port_out(p as u16, v as u8);
    bus.sync as u32
}
extern "C" fn h_daa(a: u32, f: u32) -> u32 {
    let (a, f) = z80::daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}
