//! Super Nintendo : processeur 65816 recompilé (recomp.rs), bus (cartouche, DMA, HDMA), vidéo, son
//! (SPC700 recompilé (spc_recomp.rs) et DSP), second 65816 de la puce SA-1 (sa1.rs, recompilé par recomp.rs
//! lui aussi). Les interpréteurs (cpu.rs, spc.rs) ne servent qu'aux essais (`verify`).
pub mod bus;
pub mod cpu;
pub mod dsp;
pub mod hd;
pub mod ppu;
pub mod recomp;
pub mod sa1;
pub mod spc;
pub mod sdd1;
pub mod spc_recomp;

use std::path::{Path, PathBuf};

use crate::jit::{BlockFn, Jit};
use crate::system::{Machine, SystemInfo};
use bus::Bus;
use cpu::{Bus65, Cpu, Exec};
use recomp::Flags;
use sa1::Sa1Bus;
use spc::Apu;

/// Clés des blocs du SPC700 dans le moteur commun (celles du 65816 tiennent sur 27 bits, plus le bloc de la
/// cartouche choisi par le Super MMC sur les bits 27 à 29), et celles du 65816 de la puce SA-1.
const SPC_KEY: u32 = 0x8000_0000;
const SA1_KEY: u32 = 0x4000_0000;

/// Position de l'indicateur de synchronisation depuis l'état que reçoit le code recompilé : la machine
/// pour le processeur de la console, `sa1_cpu` pour celui de la puce SA-1.
const SYNC: i32 = (std::mem::offset_of!(Snes, bus) + std::mem::offset_of!(Bus, sync)) as i32;
const SA1_SYNC: i32 = (std::mem::offset_of!(Snes, bus) + std::mem::offset_of!(Bus, sa1_sync)) as i32 - std::mem::offset_of!(Snes, sa1_cpu) as i32;

/// En tête : le processeur, dont le code recompilé reçoit l'adresse (celle de la machine).
#[repr(C)]
pub struct Snes {
    pub cpu: Cpu,
    pub bus: Bus,
    pub jit: Jit,
    pub dir: Option<PathBuf>,
    /// Blocs traduits depuis la mémoire de travail (oubliés quand ce code est réécrit).
    ram_blocks: Vec<u32>,
    /// Blocs du SPC700 (tous dans sa mémoire).
    spc_blocks: Vec<u32>,
    pub blocks_run: u64,
    pub spc_blocks_run: u64,
    /// Essais : chaque bloc est refait par l'interpréteur de référence et comparé.
    pub verify: bool,
    pub mismatches: u64,
    verify_log: Vec<String>,
    /// Plans agrandis du rendu par plans (gardés d'une image à l'autre).
    hd_scratch: hd::Scratch,
    /// Second 65816 (puce SA-1) : son code recompilé reçoit l'adresse de cet état.
    pub sa1_cpu: Cpu,
    pub sa1_blocks_run: u64,
}

fn apu<'a>(p: *mut Apu) -> &'a mut Apu {
    // SAFETY : appelé par le code du SPC700 avec l'adresse de son état.
    unsafe { &mut *p }
}
extern "C" fn hs_read(p: *mut Apu, a: u32) -> u32 {
    apu(p).read(a as u16) as u32
}
extern "C" fn hs_write(p: *mut Apu, a: u32, v: u32) -> u32 {
    let s = apu(p);
    s.write(a as u16, v as u8);
    s.code_dirty as u32
}
extern "C" fn hs_peek(p: *mut Apu, a: u32) -> u32 {
    apu(p).ram[(a & 0xFFFF) as usize] as u32
}
extern "C" fn hs_div(a: u32, x: u32, y: u32, psw: u32) -> u32 {
    let (a, y, p) = spc::div_op(a as u8, x as u8, y as u8, psw as u8);
    a as u32 | (y as u32) << 8 | (p as u32) << 16
}
extern "C" fn hs_daa(a: u32, psw: u32, das: u32) -> u32 {
    let (a, p) = spc::daa_op(a as u8, psw as u8, das != 0);
    a as u32 | (p as u32) << 8
}

fn snes<'a>(p: *mut Snes) -> &'a mut Snes {
    // SAFETY : appelé par le code recompilé avec l'adresse de la machine qui l'exécute.
    unsafe { &mut *p }
}
extern "C" fn h_read(s: *mut Snes, a: u32) -> u32 {
    snes(s).bus.read(a) as u32
}
extern "C" fn h_write(s: *mut Snes, a: u32, v: u32) -> u32 {
    snes(s).bus.write(a, v as u8);
    0
}
extern "C" fn h_idle(s: *mut Snes) -> u32 {
    snes(s).bus.idle();
    0
}
extern "C" fn h_fetch(s: *mut Snes, first: u32, n: u32) -> u32 {
    snes(s).bus.fetch(first, n);
    0
}
extern "C" fn h_adc_sbc(a: u32, p: u32, v: u32, sbc: u32) -> u32 {
    let (a, p) = Cpu::adc_sbc(a as u16, p as u8, v as u16, sbc != 0);
    a as u32 | (p as u32) << 16
}
extern "C" fn h_soft_int(s: *mut Snes, which: u32) -> u32 {
    let m = snes(s);
    let mut ex = Exec { cpu: &mut m.cpu, bus: &mut m.bus };
    if which == 0 {
        ex.interrupt(0xFFE6, 0xFFFE, true);
    } else {
        ex.interrupt(0xFFE4, 0xFFF4, true);
    }
    0
}

/// La machine depuis l'état du second processeur (reçu par son code recompilé).
fn sa1m<'a>(c: *mut Cpu) -> &'a mut Snes {
    // SAFETY : appelé par le code du SA-1 avec l'adresse de son état, champ de la machine qui l'exécute.
    unsafe { &mut *((c as *mut u8).sub(std::mem::offset_of!(Snes, sa1_cpu)) as *mut Snes) }
}
extern "C" fn h1_read(c: *mut Cpu, a: u32) -> u32 {
    Sa1Bus(&mut sa1m(c).bus).read(a) as u32
}
extern "C" fn h1_write(c: *mut Cpu, a: u32, v: u32) -> u32 {
    Sa1Bus(&mut sa1m(c).bus).write(a, v as u8);
    0
}
extern "C" fn h1_idle(c: *mut Cpu) -> u32 {
    Sa1Bus(&mut sa1m(c).bus).idle();
    0
}
extern "C" fn h1_fetch(c: *mut Cpu, first: u32, n: u32) -> u32 {
    let mut bus = Sa1Bus(&mut sa1m(c).bus);
    let a = first & 0xFFFF;
    // Cartouche, sans passer la fin de la banque : deux cycles par octet.
    if (first >= 0xC0_0000 || (first & 0x40_0000 == 0 && a >= 0x8000)) && a + n <= 0x1_0000 {
        bus.rom_time(n);
        return 0;
    }
    for i in 0..n {
        let a = (first & 0xFF_0000) | (first.wrapping_add(i) & 0xFFFF);
        // Seul le temps compte, sauf sur les registres, dont la lecture a des effets.
        if a & 0x40_0000 == 0 && a & 0xFE00 == 0x2200 {
            bus.read(a);
        } else {
            bus.fetch_time(a);
        }
    }
    0
}
extern "C" fn h1_soft_int(c: *mut Cpu, which: u32) -> u32 {
    let m = sa1m(c);
    let mut ex = Exec { cpu: &mut m.sa1_cpu, bus: &mut Sa1Bus(&mut m.bus) };
    if which == 0 {
        ex.interrupt(0xFFE6, 0xFFFE, true);
    } else {
        ex.interrupt(0xFFE4, 0xFFF4, true);
    }
    0
}

impl Snes {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Snes>, String> {
        let bus = Bus::new(rom)?;
        // Sans optimisation de Cranelift : traduction plus courte, même vitesse ensuite (mesuré, PC et téléphone).
        // Le code traduit lit `sync` à une position fixe depuis l'état reçu : ces positions entrent dans
        // l'empreinte du cache, un cache fait pour une autre disposition de la machine est ignoré.
        let layout = (SYNC as u32 as u64) << 32 | SA1_SYNC as u32 as u64;
        let jit = Jit::with_opt(dir, crate::jit::hash(&bus.rom) ^ layout.wrapping_mul(0x9E37_79B9_7F4A_7C15), "none")?;
        let mut s = Box::new(Snes {
            cpu: Cpu::new(),
            bus,
            jit,
            dir: dir.map(Path::to_path_buf),
            ram_blocks: Vec::new(),
            spc_blocks: Vec::new(),
            blocks_run: 0,
            spc_blocks_run: 0,
            verify: false,
            mismatches: 0,
            verify_log: Vec::new(),
            hd_scratch: Default::default(),
            sa1_cpu: Cpu::new(),
            sa1_blocks_run: 0,
        });
        let h = &mut s.cpu.helpers;
        h[recomp::H_READ] = h_read as *const () as usize;
        h[recomp::H_WRITE] = h_write as *const () as usize;
        h[recomp::H_IDLE] = h_idle as *const () as usize;
        h[recomp::H_FETCH] = h_fetch as *const () as usize;
        h[recomp::H_ADC_SBC] = h_adc_sbc as *const () as usize;
        h[recomp::H_SOFT_INT] = h_soft_int as *const () as usize;
        let h = &mut s.sa1_cpu.helpers;
        h[recomp::H_READ] = h1_read as *const () as usize;
        h[recomp::H_WRITE] = h1_write as *const () as usize;
        h[recomp::H_IDLE] = h1_idle as *const () as usize;
        h[recomp::H_FETCH] = h1_fetch as *const () as usize;
        h[recomp::H_ADC_SBC] = h_adc_sbc as *const () as usize;
        h[recomp::H_SOFT_INT] = h1_soft_int as *const () as usize;
        let h = &mut s.bus.apu.helpers;
        h[spc_recomp::H_READ] = hs_read as *const () as usize;
        h[spc_recomp::H_WRITE] = hs_write as *const () as usize;
        h[spc_recomp::H_PEEK] = hs_peek as *const () as usize;
        h[spc_recomp::H_DIV] = hs_div as *const () as usize;
        h[spc_recomp::H_DAA] = hs_daa as *const () as usize;
        let lo = s.bus.peek(0xFFFC) as u16;
        let hi = s.bus.peek(0xFFFD) as u16;
        s.cpu.pc = lo | (hi << 8);
        if let Some(save) = s.save_path().and_then(|p| std::fs::read(p).ok()) {
            s.load_ram(&save);
        }
        Ok(s)
    }

    pub fn title(&self) -> String {
        self.bus.title()
    }

    fn save_path(&self) -> Option<PathBuf> {
        if self.bus.sram.is_empty() || self.bus.sa1.as_ref().is_some_and(|s| !s.battery) {
            return None;
        }
        self.dir.as_ref().map(|d| d.join("cartouche.srm"))
    }

    fn flags(&self) -> Flags {
        Flags { m8: self.cpu.m8(), x8: self.cpu.x8(), e: self.cpu.e != 0 }
    }

    fn build(&self, pb: u8, pc: u16, flags: Flags) -> recomp::Built {
        let bus = &self.bus;
        let code = |a: u32| bus.code_byte(a);
        recomp::build(&*self.jit.isa, &code, pb, pc, flags, SYNC, recomp::MAX_INSTRUCTIONS)
    }

    /// Bloc traduit qui commence au PC dans le mode courant (traduit maintenant s'il ne l'est pas).
    fn block(&mut self) -> BlockFn {
        let flags = self.flags();
        let addr = ((self.cpu.pb as u32) << 16) | self.cpu.pc as u32;
        let key = flags.key(addr) | self.bus.rom_block(addr) << 27;
        if let Some(f) = self.jit.get(key) {
            return f;
        }
        let built = self.build(self.cpu.pb, self.cpu.pc, flags);
        let in_ram = self.mark_code(key, addr, built.end, false);
        match self.jit.compile_with(key, built.func, !in_ram) {
            Ok(f) => f,
            Err(e) => panic!("65816 : bloc {addr:06X} non traduit : {e}"),
        }
    }

    /// Bloc placé en mémoire vive (vrai) : ses octets sont notés, une écriture dessus le fera oublier.
    fn mark_code(&mut self, key: u32, addr: u32, end: u32, side: bool) -> bool {
        let in_ram = self.bus.mark_code(addr, side);
        if in_ram {
            for a in addr + 1..end {
                self.bus.mark_code(a, side);
            }
            self.ram_blocks.push(key);
        }
        in_ram
    }

    /// Blocs de la mémoire vive oubliés si leur code a été réécrit.
    fn forget_ram_code(&mut self) {
        if self.bus.code_dirty {
            self.bus.code_dirty = false;
            for key in self.ram_blocks.drain(..) {
                self.jit.remove(key);
            }
            self.bus.code_map.fill(0);
            self.bus.sram_code = false;
            if let Some(s) = &mut self.bus.sa1 {
                s.iram_code.fill(0);
                s.bw_code.fill(0);
                s.window_code = false;
            }
        }
    }

    /// Bloc du SA-1 qui commence à son PC (traduit maintenant s'il ne l'est pas).
    fn sa1_block(&mut self) -> BlockFn {
        let c = &self.sa1_cpu;
        let flags = Flags { m8: c.m8(), x8: c.x8(), e: c.e != 0 };
        let addr = ((c.pb as u32) << 16) | c.pc as u32;
        let key = SA1_KEY | flags.key(addr) | self.bus.rom_block(addr) << 27;
        if let Some(f) = self.jit.get(key) {
            return f;
        }
        let built = {
            let bus = &self.bus;
            let code = |a: u32| bus.sa1_code_byte(a);
            recomp::build(&*self.jit.isa, &code, c.pb, c.pc, flags, SA1_SYNC, recomp::MAX_INSTRUCTIONS)
        };
        let in_ram = self.mark_code(key, addr, built.end, true);
        match self.jit.compile_with(key, built.func, !in_ram) {
            Ok(f) => f,
            Err(e) => panic!("SA-1 : bloc {addr:06X} non traduit : {e}"),
        }
    }

    /// Le second processeur rattrape le temps de la console : interruptions, attente ou blocs.
    fn run_sa1(&mut self) {
        if self.bus.sa1.as_ref().unwrap().tmc & 3 != 0 {
            self.bus.sa1_timer();
        }
        let now = self.bus.clock;
        loop {
            let s = self.bus.sa1.as_mut().unwrap();
            if s.clock >= now {
                break;
            }
            // RESET ou attente (RDYB) tenus par la console.
            if s.ccnt & 0x60 != 0 {
                s.clock = now;
                break;
            }
            if s.reset_pending {
                s.reset_pending = false;
                self.sa1_cpu = Cpu { pc: s.crv, helpers: self.sa1_cpu.helpers, ..Cpu::new() };
            }
            let c = &mut self.sa1_cpu;
            let vector = if s.nmi_pending {
                s.nmi_pending = false;
                c.wai = 0;
                Some((s.cnv, 0xFFEA, 0xFFFA))
            } else if s.irq() && (c.p & cpu::I == 0 || c.wai != 0) {
                c.wai = 0;
                (c.p & cpu::I == 0).then_some((s.civ, 0xFFEE, 0xFFFE))
            } else if c.wai != 0 || c.stp != 0 {
                s.clock = now;
                break;
            } else {
                let f = self.sa1_block();
                self.sa1_blocks_run += 1;
                self.bus.sa1_sync = false;
                if self.verify {
                    self.run_verified_sa1(f);
                } else {
                    // SAFETY : bloc traduit pour ce processeur (état en tête, runtime dans `helpers`).
                    unsafe { f(&mut self.sa1_cpu as *mut Cpu as *mut u8) };
                }
                self.bus.sa1_sync = false;
                self.forget_ram_code();
                None
            };
            // Vecteurs du SA-1 : les registres CNV et CIV, pas la cartouche.
            if let Some((v, native, emu)) = vector {
                self.bus.sa1.as_mut().unwrap().vector = Some(v);
                Exec { cpu: &mut self.sa1_cpu, bus: &mut Sa1Bus(&mut self.bus) }.interrupt(native, emu, false);
                self.bus.sa1.as_mut().unwrap().vector = None;
            }
        }
    }

    /// Essais : le bloc du SA-1, puis l'interpréteur depuis le même état jusqu'à la même heure.
    fn run_verified_sa1(&mut self, f: BlockFn) {
        let (cpu0, bus0) = (self.sa1_cpu.clone(), self.bus.clone());
        let start = ((cpu0.pb as u32) << 16) | cpu0.pc as u32;
        unsafe { f(&mut self.sa1_cpu as *mut Cpu as *mut u8) };
        let (cj, bj) = (self.sa1_cpu.clone(), self.bus.clone());
        self.sa1_cpu = cpu0;
        self.bus = bus0;
        let (end, mut steps) = (bj.sa1.as_ref().unwrap().clock, 0);
        while self.bus.sa1.as_ref().unwrap().clock < end && steps < 200 {
            Exec { cpu: &mut self.sa1_cpu, bus: &mut Sa1Bus(&mut self.bus) }.step();
            steps += 1;
            if self.sa1_cpu.wai != 0 || self.sa1_cpu.stp != 0 {
                break;
            }
        }
        let (r, j) = (&self.sa1_cpu, &cj);
        let mut diff = Vec::new();
        for (name, x, y) in [("A", r.a, j.a), ("X", r.x, j.x), ("Y", r.y, j.y), ("S", r.s, j.s), ("D", r.d, j.d), ("PC", r.pc, j.pc)] {
            if x != y {
                diff.push(format!("{name} {x:04X}≠{y:04X}"));
            }
        }
        for (name, x, y) in [("DB", r.db, j.db), ("PB", r.pb, j.pb), ("P", r.p, j.p), ("E", r.e, j.e), ("WAI", r.wai, j.wai), ("STP", r.stp, j.stp)] {
            if x != y {
                diff.push(format!("{name} {x:02X}≠{y:02X}"));
            }
        }
        let (sr, sj) = (self.bus.sa1.as_ref().unwrap(), bj.sa1.as_ref().unwrap());
        if sr.clock != sj.clock {
            diff.push(format!("horloge {}≠{}", sr.clock, sj.clock));
        }
        if sr.iram != sj.iram {
            diff.push("I-RAM".into());
        }
        if self.bus.sram != bj.sram {
            diff.push("BW-RAM".into());
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("SA-1 bloc {start:06X} ({steps} instructions, interpréteur ≠ recompilé) : {}", diff.join(", ")));
            }
        }
    }

    /// Une interruption, une attente (WAI, STP) ou un bloc du programme.
    fn exec(&mut self) {
        if self.bus.nmi_pending {
            self.bus.nmi_pending = false;
            self.cpu.wai = 0;
            Exec { cpu: &mut self.cpu, bus: &mut self.bus }.interrupt(0xFFEA, 0xFFFA, false);
        } else if (self.bus.irq_flag && self.bus.nmitimen & 0x30 != 0 || self.bus.sa1_irq) && (self.cpu.p & cpu::I == 0 || self.cpu.wai != 0) {
            self.cpu.wai = 0;
            if self.cpu.p & cpu::I == 0 {
                Exec { cpu: &mut self.cpu, bus: &mut self.bus }.interrupt(0xFFEE, 0xFFFE, false);
            }
        } else if self.cpu.wai != 0 || self.cpu.stp != 0 {
            self.bus.idle();
        } else {
            let f = self.block();
            self.blocks_run += 1;
            self.bus.sync = false;
            if self.verify {
                self.run_verified(f);
            } else {
                // SAFETY : bloc traduit pour cette machine (processeur en tête, runtime dans `helpers`).
                unsafe { f(self as *mut Snes as *mut u8) };
            }
            self.bus.sync = false;
            self.forget_ram_code();
        }
        if self.bus.sa1.is_some() {
            self.run_sa1();
        }
        self.run_apu();
    }

    /// Le programme son rattrape le temps du processeur principal.
    fn run_apu(&mut self) {
        self.bus.apu.catch_up();
        while self.bus.apu.budget > 0 {
            let c = match self.bus.apu.system_step() {
                Some(c) => c,
                None => self.exec_spc(),
            };
            self.bus.apu.advance(c);
        }
    }

    /// Un bloc du SPC700 (traduit maintenant s'il ne l'est pas encore) ; rend ses cycles.
    fn exec_spc(&mut self) -> u32 {
        self.forget_spc_code();
        let pc = self.bus.apu.pc;
        let key = SPC_KEY | pc as u32;
        let f = match self.jit.get(key) {
            Some(f) => f,
            None => {
                let built = {
                    let ram = &self.bus.apu.ram;
                    let code = |a: u16| ram[a as usize];
                    spc_recomp::build(&*self.jit.isa, &code, pc, spc_recomp::MAX_INSTRUCTIONS)
                };
                let mut a = pc as u32;
                while a < built.end.max(pc as u32 + 1) {
                    self.bus.apu.code_map[(a & 0xFFFF) as usize] = 1;
                    a += 1;
                }
                self.spc_blocks.push(key);
                match self.jit.compile_with(key, built.func, false) {
                    Ok(f) => f,
                    Err(e) => panic!("SPC700 : bloc {pc:04X} non traduit : {e}"),
                }
            }
        };
        self.spc_blocks_run += 1;
        let c = if self.verify {
            self.run_verified_spc(f)
        } else {
            // SAFETY : bloc traduit pour ce SPC700 (état en tête, runtime dans `helpers`).
            unsafe { f(&mut self.bus.apu as *mut Apu as *mut u8) }
        };
        self.forget_spc_code();
        c
    }

    /// Blocs du SPC700 oubliés si leur code a été réécrit.
    fn forget_spc_code(&mut self) {
        if self.bus.apu.code_dirty {
            self.bus.apu.code_dirty = false;
            for key in self.spc_blocks.drain(..) {
                self.jit.remove(key);
            }
            self.bus.apu.code_map.fill(0);
        }
    }

    fn run_verified_spc(&mut self, f: BlockFn) -> u32 {
        let before = self.bus.apu.clone();
        let start = self.bus.apu.pc;
        let cycles = unsafe { f(&mut self.bus.apu as *mut Apu as *mut u8) };
        let after = self.bus.apu.clone();
        self.bus.apu = before;
        let (mut done, mut steps) = (0, 0);
        while done < cycles && steps < 200 {
            done += self.bus.apu.step_reference();
            steps += 1;
            if self.bus.apu.system_step_needed() {
                break;
            }
        }
        let (r, j) = (&self.bus.apu, &after);
        let mut diff = Vec::new();
        for (name, x, y) in [("A", r.a, j.a), ("X", r.x, j.x), ("Y", r.y, j.y), ("SP", r.sp, j.sp), ("PSW", r.psw, j.psw)] {
            if x != y {
                diff.push(format!("{name} {x:02X}≠{y:02X}"));
            }
        }
        if r.pc != j.pc {
            diff.push(format!("PC {:04X}≠{:04X}", r.pc, j.pc));
        }
        if done != cycles {
            diff.push(format!("cycles {done}≠{cycles}"));
        }
        if let Some(i) = r.ram.iter().zip(&j.ram).position(|(x, y)| x != y) {
            diff.push(format!("RAM[{i:04X}] {:02X}≠{:02X}", r.ram[i], j.ram[i]));
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("SPC700 bloc {start:04X} ({steps} instructions) : {}", diff.join(", ")));
            }
        }
        done
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état jusqu'à la même heure ; différences notées.
    /// La suite part du résultat de l'interpréteur (la référence).
    fn run_verified(&mut self, f: BlockFn) {
        let (cpu0, bus0) = (self.cpu.clone(), self.bus.clone());
        let start = ((self.cpu.pb as u32) << 16) | self.cpu.pc as u32;
        unsafe { f(self as *mut Snes as *mut u8) };
        let (cj, bj) = (self.cpu.clone(), self.bus.clone());
        self.cpu = cpu0;
        self.bus = bus0;
        let mut steps = 0;
        while self.bus.clock < bj.clock && steps < 200 {
            Exec { cpu: &mut self.cpu, bus: &mut self.bus }.step();
            steps += 1;
            if self.cpu.wai != 0 || self.cpu.stp != 0 {
                break;
            }
        }
        let (r, j) = (&self.cpu, &cj);
        let mut diff = Vec::new();
        for (name, x, y) in [("A", r.a, j.a), ("X", r.x, j.x), ("Y", r.y, j.y), ("S", r.s, j.s), ("D", r.d, j.d), ("PC", r.pc, j.pc)] {
            if x != y {
                diff.push(format!("{name} {x:04X}≠{y:04X}"));
            }
        }
        for (name, x, y) in [("DB", r.db, j.db), ("PB", r.pb, j.pb), ("P", r.p, j.p), ("E", r.e, j.e), ("WAI", r.wai, j.wai), ("STP", r.stp, j.stp)] {
            if x != y {
                diff.push(format!("{name} {x:02X}≠{y:02X}"));
            }
        }
        if self.bus.clock != bj.clock {
            diff.push(format!("horloge {}≠{}", self.bus.clock, bj.clock));
        }
        if let Some(i) = self.bus.wram.iter().zip(&bj.wram).position(|(x, y)| x != y) {
            diff.push(format!("WRAM[{i:05X}] {:02X}≠{:02X}", self.bus.wram[i], bj.wram[i]));
        }
        if self.bus.ppu.vram != bj.ppu.vram || self.bus.ppu.cgram != bj.ppu.cgram || self.bus.ppu.oam != bj.ppu.oam {
            diff.push("VRAM/CGRAM/OAM".into());
        }
        if self.bus.sram != bj.sram {
            diff.push("SRAM".into());
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("bloc {start:06X} ({steps} instructions, interpréteur ≠ recompilé) : {}", diff.join(", ")));
            }
        }
    }

    /// Traduction à l'import : le code atteignable depuis le démarrage, en suivant sauts et appels avec le
    /// mode connu à chaque point.
    pub fn precompile_reachable(&mut self, limit: usize) -> usize {
        let reset = self.bus.code_byte(0xFFFC) as u32 | (self.bus.code_byte(0xFFFD) as u32) << 8;
        let mut work = vec![(reset, Flags { m8: true, x8: true, e: true })];
        let mut seen = std::collections::HashSet::new();
        let mut compiled = 0;
        while let Some((addr, flags)) = work.pop() {
            if compiled >= limit {
                break;
            }
            let key = flags.key(addr) | self.bus.rom_block(addr) << 27;
            if Bus::wram_index(addr).is_some() || !seen.insert(key) || self.jit.get(key).is_some() {
                continue;
            }
            let built = self.build((addr >> 16) as u8, addr as u16, flags);
            let next = built.successors.clone();
            if self.jit.compile(key, built.func).is_ok() {
                compiled += 1;
                work.extend(next);
            }
        }
        self.jit.save_cache();
        compiled
    }
}

impl Machine for Snes {
    fn info(&self) -> SystemInfo {
        SystemInfo {
            width: ppu::WIDTH as u32,
            height: ppu::HEIGHT as u32,
            fps: if self.bus.pal { 21_281_370.0 / (1364.0 * 312.0) } else { 21_477_272.0 / (1364.0 * 262.0) },
            sample_rate: dsp::SAMPLE_RATE,
        }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.set_buttons(buttons);
        self.bus.frame_ready = false;
        let budget = bus::LINE_CYCLES as u64 * self.bus.lines() as u64 + 10_000;
        let start = self.bus.clock;
        while !self.bus.frame_ready && self.bus.clock - start < budget {
            self.exec();
        }
    }

    fn frame(&self) -> &[u32] {
        &self.bus.ppu.frame
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.apu.dsp.samples);
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        if self.bus.sram.is_empty() || self.bus.sa1.as_ref().is_some_and(|s| !s.battery) {
            None
        } else {
            Some(self.bus.sram.clone())
        }
    }

    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.sram.len());
        self.bus.sram[..n].copy_from_slice(&data[..n]);
    }

    fn precompile(&mut self) -> usize {
        self.precompile_reachable(20_000)
    }

    fn flush(&mut self) {
        self.jit.save_cache();
        if self.bus.sram_dirty {
            if let (Some(path), Some(data)) = (self.save_path(), self.save_ram()) {
                let tmp = path.with_extension("tmp");
                if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                    self.bus.sram_dirty = false;
                }
            }
        }
    }

    fn set_verify(&mut self, on: bool) {
        self.verify = on;
    }

    fn set_layer_capture(&mut self, on: bool) {
        if on != self.bus.ppu.capture.is_some() {
            self.bus.ppu.capture = if on { Some(Box::new(ppu::LayerCapture::new())) } else { None };
            // Le tampon de sortie a pu servir à autre chose entre-temps : rien à réemployer.
            self.hd_scratch = Default::default();
        }
    }

    fn render_layers(&mut self, n: usize, out: &mut Vec<u32>) -> Option<(usize, usize)> {
        let cap = self.bus.ppu.capture.as_ref()?;
        Some(hd::render(cap, &self.bus.ppu.frame, n, out, &mut self.hd_scratch))
    }

    fn verify_report(&self) -> Vec<String> {
        self.verify_log.clone()
    }

    fn stats(&self) -> String {
        format!(
            "{} ({}) : {} blocs du 65816{} et {} du SPC700 exécutés, {} traduits ({} relus du cache, {} nouveaux){} ; horloge {} cycles, SPC700 {} cycles ; PC {:02X}{:04X}",
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.blocks_run,
            if self.bus.sa1.is_some() { format!(", {} du SA-1", self.sa1_blocks_run) } else { String::new() },
            self.spc_blocks_run,
            self.jit.len(),
            self.jit.loaded,
            self.jit.compiled,
            if self.verify { format!(", {} différences avec l'interpréteur", self.mismatches) } else { String::new() },
            self.bus.clock,
            self.bus.apu.total,
            self.cpu.pb,
            self.cpu.pc
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code copié dans la mémoire de la cartouche (70:0000), appelé, réécrit puis rappelé : le second appel
    /// exécute le nouveau code.
    #[test]
    fn code_en_memoire_de_cartouche() {
        let mut r = vec![0u8; 0x8000];
        r[0x7FC0..0x7FD5].copy_from_slice(b"ESSAI SRAM           ");
        r[0x7FD5..0x7FD9].copy_from_slice(&[0x20, 0x02, 0x05, 0x03]);
        r[0x7FFC..0x7FFE].copy_from_slice(&[0x00, 0x80]);
        let mut code = Vec::new();
        // LDA #v ; STA $0100 ; RTL, écrit octet par octet en 70:0000.
        for (i, v) in [0x01u8, 0xA9, 0x8D, 0x00, 0x01, 0x6B].iter().zip([1u8, 0, 2, 3, 4, 5]).map(|(v, i)| (i, *v)) {
            code.extend([0xA9, v, 0x8F, i, 0x00, 0x70]);
        }
        // JSL ; $0101 = $0100 ; opérande changé ; JSL ; STP.
        code.extend([0x22, 0x00, 0x00, 0x70, 0xAD, 0x00, 0x01, 0x8D, 0x01, 0x01, 0xA9, 0x02, 0x8F, 0x01, 0x00, 0x70, 0x22, 0x00, 0x00, 0x70, 0xDB]);
        r[..code.len()].copy_from_slice(&code);
        for verify in [false, true] {
            let mut m = Snes::new(r.clone(), None).unwrap();
            assert_eq!(m.bus.sram.len(), 0x2000);
            m.verify = verify;
            m.run_frame(0);
            assert_eq!((m.cpu.stp, m.bus.wram[0x101], m.bus.wram[0x100], m.mismatches), (1, 1, 2, 0));
        }
    }
}
