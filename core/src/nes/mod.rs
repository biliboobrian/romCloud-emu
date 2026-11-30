//! NES (NTSC) : 6502 recompilé, PPU par lignes, APU, mappers 0 (NROM), 1 (MMC1), 2 (UxROM), 3 (CNROM),
//! 4 (MMC3) et 7 (AxROM).
//!
//! Blocs en ROM : sous la clé (page de 8 Ko, adresse), gardés dans le cache du jeu ; un bloc ne déborde pas
//! de sa page. Code en RAM et instructions à cheval sur deux pages : oubliés à chaque changement de page ou
//! écriture du code.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::jit::{BlockFn, Jit};
use crate::system::{Machine, SystemInfo};

mod apu;
pub mod cpu;
mod ppu;
pub mod recomp;

use apu::Apu;
use cpu::{Bus6502, Cpu};
use ppu::{Chr, Ppu};

pub const CLOCK: f64 = 1_789_773.0;
const VOLATILE: u32 = 0x8000_0000;

#[derive(Clone)]
struct Bus {
    ram: Vec<u8>,
    prg_ram: Vec<u8>,
    prg: Arc<Vec<u8>>,
    /// Page de 8 Ko vue à 8000, A000, C000, E000.
    pages: [usize; 4],
    mapper: u8,
    regs: [u8; 8],
    shift: u8,
    shift_n: u8,
    sel: u8,
    irq_latch: u8,
    irq_counter: u8,
    irq_reload: bool,
    irq_on: bool,
    irq: bool,
    ppu: Ppu,
    apu: Apu,
    buttons: u8,
    pad: u8,
    strobe: bool,
    /// Cycles du bloc (ou de la pause) déjà passés au PPU et à l'APU.
    synced: u32,
    /// Cycles de pause demandés (DMA des sprites).
    stall: u32,
    code_map: Vec<bool>,
    dirty: bool,
    battery: bool,
    unsaved: bool,
}

impl Bus {
    fn n8(&self) -> usize {
        (self.prg.len() / 0x2000).max(1)
    }
    fn peek(&self, a: u16) -> u8 {
        match a {
            0..=0x1FFF => self.ram[(a & 0x7FF) as usize],
            0x6000..=0x7FFF => self.prg_ram[(a & 0x1FFF) as usize],
            0x8000.. => self.prg[self.pages[(a >> 13) as usize & 3] * 0x2000 + (a as usize & 0x1FFF)],
            _ => 0,
        }
    }

    /// PPU et APU amenés à `cyc` cycles du bloc.
    fn sync(&mut self, cyc: u32) {
        while self.synced < cyc {
            // Par petites tranches : le compteur du MMC3 reste à l'heure.
            let n = (cyc - self.synced).min(32);
            self.synced += n;
            self.ppu.advance(n * 3);
            while self.ppu.a12 > 0 {
                self.ppu.a12 -= 1;
                if self.mapper == 4 {
                    self.mmc3_clock();
                }
            }
            for _ in 0..n {
                let (prg, pages) = (&self.prg, &self.pages);
                self.apu.clock(|a| prg[pages[(a >> 13) as usize & 3] * 0x2000 + (a as usize & 0x1FFF)]);
            }
        }
    }

    fn mmc3_clock(&mut self) {
        if self.irq_counter == 0 || self.irq_reload {
            self.irq_counter = self.irq_latch;
            self.irq_reload = false;
        } else {
            self.irq_counter -= 1;
        }
        if self.irq_counter == 0 && self.irq_on {
            self.irq = true;
        }
    }

    fn irq_line(&self) -> bool {
        self.irq || self.apu.frame_irq || self.apu.dmc_irq
    }

    fn set_prg(&mut self, i: usize, page: usize) {
        let p = page % self.n8();
        self.dirty |= self.pages[i] != p;
        self.pages[i] = p;
    }
    /// `n` pages de 1 Ko à partir de la page `i`, prises à partir de `page` (en pages de 1 Ko).
    fn set_chr(&mut self, i: usize, n: usize, page: usize) {
        for k in 0..n {
            self.ppu.chr.pages[i + k] = (page + k) * 0x400;
        }
    }
    fn set_mirror(&mut self, m: [usize; 4]) {
        if !self.ppu.chr.four {
            self.ppu.chr.mirror = m;
        }
    }

    fn mapper_write(&mut self, a: u16, v: u8) {
        match self.mapper {
            1 => {
                if v & 0x80 != 0 {
                    self.shift = 0;
                    self.shift_n = 0;
                    self.regs[0] |= 0x0C;
                } else {
                    self.shift |= (v & 1) << self.shift_n;
                    self.shift_n += 1;
                    if self.shift_n < 5 {
                        return;
                    }
                    self.regs[(a >> 13) as usize & 3] = self.shift;
                    self.shift = 0;
                    self.shift_n = 0;
                }
                let r = self.regs;
                self.set_mirror([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1]][(r[0] & 3) as usize]);
                if r[0] & 0x10 != 0 {
                    self.set_chr(0, 4, r[1] as usize * 4);
                    self.set_chr(4, 4, r[2] as usize * 4);
                } else {
                    self.set_chr(0, 8, (r[1] & 0x1E) as usize * 4);
                }
                // Grandes cartouches (512 Ko) : bit 4 du registre CHR.
                let high = if self.n8() > 32 { (r[1] & 0x10) as usize } else { 0 };
                let b = (r[3] & 15) as usize | high;
                let last = high | 15.min(self.n8() / 2 - 1);
                let (lo, hi) = match (r[0] >> 2) & 3 {
                    2 => (high, b),
                    3 => (b, last),
                    _ => (b & !1, b | 1),
                };
                for (i, p) in [lo * 2, lo * 2 + 1, hi * 2, hi * 2 + 1].into_iter().enumerate() {
                    self.set_prg(i, p);
                }
            }
            2 => {
                self.set_prg(0, v as usize * 2);
                self.set_prg(1, v as usize * 2 + 1);
            }
            3 => self.set_chr(0, 8, v as usize * 8),
            4 => {
                match a & 0xE001 {
                    0x8000 => self.sel = v,
                    0x8001 => self.regs[(self.sel & 7) as usize] = v,
                    0xA000 => self.set_mirror(if v & 1 != 0 { [0, 0, 1, 1] } else { [0, 1, 0, 1] }),
                    0xC000 => self.irq_latch = v,
                    0xC001 => {
                        self.irq_counter = 0;
                        self.irq_reload = true;
                    }
                    0xE000 => {
                        self.irq_on = false;
                        self.irq = false;
                    }
                    0xE001 => self.irq_on = true,
                    _ => {}
                }
                self.mmc3_map();
            }
            7 => {
                for i in 0..4 {
                    self.set_prg(i, (v & 7) as usize * 4 + i);
                }
                self.set_mirror([(v >> 4) as usize & 1; 4]);
            }
            _ => {}
        }
    }

    fn mmc3_map(&mut self) {
        let r = self.regs;
        let x = if self.sel & 0x80 != 0 { 4 } else { 0 };
        self.set_chr(x, 2, (r[0] & !1) as usize);
        self.set_chr(x + 2, 2, (r[1] & !1) as usize);
        for i in 0..4 {
            self.set_chr((x ^ 4) + i, 1, r[2 + i] as usize);
        }
        let last = self.n8() - 1;
        let (a, c) = if self.sel & 0x40 != 0 { (last - 1, r[6] as usize) } else { (r[6] as usize, last - 1) };
        for (i, p) in [a, r[7] as usize, c, last].into_iter().enumerate() {
            self.set_prg(i, p);
        }
    }

    /// Lecture au cycle `cyc` du bloc.
    fn read_at(&mut self, a: u16, cyc: u32) -> u8 {
        match a {
            0x2000..=0x3FFF => {
                self.sync(cyc);
                self.ppu.read_reg(a)
            }
            0x4015 => {
                self.sync(cyc);
                self.apu.read_status()
            }
            0x4016 => {
                if self.strobe {
                    self.pad = self.buttons;
                }
                let v = self.pad & 1;
                self.pad = self.pad >> 1 | 0x80;
                0x40 | v
            }
            0x4017 => 0x40,
            _ => self.peek(a),
        }
    }

    fn write_at(&mut self, a: u16, v: u8, cyc: u32) -> bool {
        match a {
            0..=0x1FFF => {
                let i = (a & 0x7FF) as usize;
                self.ram[i] = v;
                self.dirty |= self.code_map[i];
            }
            0x2000..=0x3FFF => {
                self.sync(cyc);
                self.ppu.write_reg(a, v);
            }
            0x4014 => {
                self.sync(cyc);
                for i in 0..256u16 {
                    let b = self.peek((v as u16) << 8 | i);
                    let at = self.ppu.oam_addr.wrapping_add(i as u8);
                    self.ppu.oam[at as usize] = b;
                }
                self.stall += 513;
                return true;
            }
            0x4016 => {
                self.strobe = v & 1 != 0;
                if self.strobe {
                    self.pad = self.buttons;
                }
            }
            0x4000..=0x4017 => {
                self.sync(cyc);
                self.apu.write(a, v);
            }
            0x6000..=0x7FFF => {
                let i = (a & 0x1FFF) as usize;
                self.prg_ram[i] = v;
                self.unsaved = true;
                self.dirty |= self.code_map[0x800 + i];
            }
            0x8000.. => {
                self.sync(cyc);
                self.mapper_write(a, v);
            }
            _ => {}
        }
        self.dirty || self.ppu.nmi
    }
}

/// Bus vu par l'interpréteur : cycles du bloc à l'accès en cours.
struct View<'a>(&'a mut Bus, u32);
impl Bus6502 for View<'_> {
    fn read(&mut self, a: u16) -> u8 {
        self.0.read_at(a, self.1)
    }
    fn write(&mut self, a: u16, v: u8) -> bool {
        self.0.write_at(a, v, self.1)
    }
}

#[repr(C)]
pub struct Nes {
    cpu: Cpu,
    bus: Bus,
    jit: Jit,
    volatile: Vec<u32>,
    /// Table rapide (clé, bloc) indexée par l'adresse : blocs de ROM seulement (jamais oubliés).
    fast: Vec<(u32, usize)>,
    dir: Option<PathBuf>,
    blocks_run: u64,
    verify: bool,
    mismatches: u64,
    log: Vec<String>,
}

impl Nes {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Nes>, String> {
        if rom.len() < 16 || &rom[..4] != b"NES\x1A" {
            return Err("ce n'est pas un jeu NES (en-tête iNES absent)".into());
        }
        // Octets 7 à 15 pas nuls à la fin : en-tête ancien abîmé, moitié haute du mapper ignorée.
        let clean = rom[12..16].iter().all(|&b| b == 0) || rom[7] & 0x0C == 8;
        let mapper = rom[6] >> 4 | if clean { rom[7] & 0xF0 } else { 0 };
        if ![0, 1, 2, 3, 4, 7].contains(&mapper) {
            return Err(format!("cartouche NES non gérée (mapper {mapper})"));
        }
        let at = 16 + if rom[6] & 4 != 0 { 512 } else { 0 };
        let (np, nc) = (rom[4] as usize * 0x4000, rom[5] as usize * 0x2000);
        if np == 0 || rom.len() < at + np + nc {
            return Err("jeu NES incomplet".into());
        }
        let prg = rom[at..at + np].to_vec();
        let chr = rom[at + np..at + np + nc].to_vec();
        let version = crate::jit::hash(concat!(include_str!("mod.rs"), include_str!("cpu.rs"), include_str!("recomp.rs")).as_bytes());
        let jit = Jit::new(dir, crate::jit::hash(&rom) ^ version)?;
        let mirror = if rom[6] & 8 != 0 {
            [0, 1, 2, 3]
        } else if rom[6] & 1 != 0 {
            [0, 1, 0, 1]
        } else {
            [0, 0, 1, 1]
        };
        let ppu = Ppu::new(Chr {
            ram: if chr.is_empty() { vec![0; 0x2000] } else { Vec::new() },
            data: Arc::new(chr),
            pages: std::array::from_fn(|i| i * 0x400),
            mirror,
            four: rom[6] & 8 != 0,
        });
        let n8 = np / 0x2000;
        let mut bus = Bus {
            ram: vec![0; 0x800],
            prg_ram: vec![0; 0x2000],
            prg: Arc::new(prg),
            pages: if mapper == 7 { [0, 1, 2, 3] } else { [0, 1, n8 - 2, n8 - 1] },
            mapper,
            regs: [0x0C, 0, 0, 0, 0, 0, 0, 1],
            shift: 0,
            shift_n: 0,
            sel: 0,
            irq_latch: 0,
            irq_counter: 0,
            irq_reload: false,
            irq_on: false,
            irq: false,
            ppu,
            apu: Apu::new(),
            buttons: 0,
            pad: 0,
            strobe: false,
            synced: 0,
            stall: 0,
            code_map: vec![false; 0x2800],
            dirty: false,
            battery: rom[6] & 2 != 0,
            unsaved: false,
        };
        if mapper == 4 {
            bus.regs = [0, 2, 4, 5, 6, 7, 0, 1];
            bus.mmc3_map();
        }
        let mut m = Box::new(Nes { cpu: Cpu { s: 0xFD, p: cpu::IF, ..Default::default() }, bus, jit, volatile: Vec::new(), fast: vec![(u32::MAX, 0); 0x8000], dir: dir.map(Path::to_path_buf), blocks_run: 0, verify: false, mismatches: 0, log: Vec::new() });
        m.cpu.helpers = [h_read as *const () as usize, h_write as *const () as usize];
        m.cpu.pc = u16::from_le_bytes([m.bus.peek(0xFFFC), m.bus.peek(0xFFFD)]);
        if let Some(d) = m.save_path().and_then(|p| std::fs::read(p).ok()) {
            m.load_ram(&d);
        }
        Ok(m)
    }

    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }

    fn block(&mut self, max: usize) -> BlockFn {
        let pc = self.cpu.pc;
        let bank = (pc >= 0x8000).then(|| self.bus.pages[(pc >> 13) as usize & 3] as u32);
        if let Some(b) = bank {
            let key = b << 16 | pc as u32;
            let e = &mut self.fast[(pc & 0x7FFF) as usize];
            if e.0 == key {
                // SAFETY : adresse d'un bloc de ROM, rangée ci-dessous.
                return unsafe { std::mem::transmute::<usize, BlockFn>(e.1) };
            }
            if let Some(f) = self.jit.get(key) {
                *e = (key, f as usize);
                return f;
            }
        }
        if let Some(f) = self.jit.get(VOLATILE | pc as u32) {
            return f;
        }
        let end = (pc as u32 | 0x1FFF) + 1;
        let bus = &self.bus;
        let code = |a: u16| bus.peek(a);
        let mut limit = max;
        let mut built = recomp::build(&*self.jit.isa, &code, pc, limit);
        while built.end > end && limit > 1 {
            limit = (built.instructions - 1).clamp(1, limit - 1);
            built = recomp::build(&*self.jit.isa, &code, pc, limit);
        }
        let keep = bank.is_some() && built.end <= end;
        let key = match bank {
            Some(b) if keep => b << 16 | pc as u32,
            _ => VOLATILE | pc as u32,
        };
        if !keep {
            for a in pc as u32..built.end {
                match a {
                    0..=0x1FFF => self.bus.code_map[(a & 0x7FF) as usize] = true,
                    0x6000..=0x7FFF => self.bus.code_map[0x800 + (a & 0x1FFF) as usize] = true,
                    _ => {}
                }
            }
            self.volatile.push(key);
        }
        self.jit.compile_with(key, built.func, keep).unwrap_or_else(|e| panic!("6502 : bloc {pc:04X} non traduit : {e}"))
    }

    /// Un bloc ; rend ses cycles.
    fn exec(&mut self, max: usize) -> u32 {
        if self.bus.dirty {
            self.bus.dirty = false;
            for k in self.volatile.drain(..) {
                self.jit.remove(k);
            }
            self.bus.code_map.fill(false);
        }
        let f = self.block(max);
        self.blocks_run += 1;
        self.cpu.ram = self.bus.ram.as_ptr() as usize;
        if !self.verify {
            // SAFETY : bloc traduit pour ce processeur ; le runtime retrouve la machine depuis son adresse.
            return unsafe { f(&mut self.cpu as *mut Cpu as *mut u8) };
        }
        // Essais : l'interpréteur depuis le même état.
        let (mut c, mut b) = (self.cpu.clone(), self.bus.clone());
        let pc = self.cpu.pc;
        let cycles = unsafe { f(&mut self.cpu as *mut Cpu as *mut u8) };
        let mut done = 0;
        while done < cycles {
            let (o, m) = cpu::decode(b.peek(c.pc));
            let (base, pen) = cpu::cycles(o, m);
            // Cycle de l'accès : le dernier de l'instruction (page traversée comprise).
            let cross = pen && {
                let b1 = b.peek(c.pc.wrapping_add(1)) as u16;
                let abs = b1 | (b.peek(c.pc.wrapping_add(2)) as u16) << 8;
                let (base, i) = match m {
                    cpu::Mode::Abx => (abs, c.x),
                    cpu::Mode::Aby => (abs, c.y),
                    _ => (b.peek(b1) as u16 | (b.peek((b1 + 1) & 0xFF) as u16) << 8, c.y),
                };
                (base ^ base.wrapping_add(i as u16)) & 0xFF00 != 0
            };
            let (n, stop) = c.step(&mut View(&mut b, done + base + cross as u32 - 1), done);
            done += n;
            if stop {
                break;
            }
        }
        let r = |c: &Cpu| (c.a, c.x, c.y, c.s, c.p, c.pc, c.jammed);
        if r(&c) != r(&self.cpu) || done != cycles || b.ram != self.bus.ram || b.pages != self.bus.pages || b.synced != self.bus.synced || b.ppu.oam != self.bus.ppu.oam {
            self.mismatches += 1;
            if self.log.len() < 20 {
                self.log.push(format!("bloc {pc:04X} : interpréteur {:02X?} ({done} cycles), traduit {:02X?} ({cycles})", r(&c), r(&self.cpu)));
            }
        }
        cycles
    }

    /// PPU et APU amenés à la fin des `n` cycles passés ; le compte repart de zéro.
    fn finish(&mut self, n: u32) {
        self.bus.sync(n);
        self.bus.synced = 0;
    }

    fn step(&mut self) {
        let vector = if std::mem::take(&mut self.bus.ppu.nmi) {
            Some(0xFFFA)
        } else if self.cpu.p & cpu::IF == 0 && self.bus.irq_line() {
            Some(0xFFFE)
        } else {
            None
        };
        let n = match vector {
            Some(v) => self.cpu.interrupt(&mut View(&mut self.bus, 0), v),
            None if self.cpu.jammed != 0 => 100,
            None => self.exec(recomp::MAX_INSTRUCTIONS),
        };
        self.finish(n);
        let stall = std::mem::take(&mut self.bus.stall);
        if stall > 0 {
            self.finish(stall);
        }
    }
}

impl Machine for Nes {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: ppu::W as u32, height: ppu::H as u32, fps: 60.0988, sample_rate: 44_100 }
    }
    fn run_frame(&mut self, buttons: u32) {
        // Bits 0-7 : A, B, Select, Start, haut, bas, gauche, droite (ordre du registre de la manette).
        self.bus.buttons = buttons as u8;
        let f = self.bus.ppu.frames;
        while self.bus.ppu.frames == f {
            self.step();
        }
    }
    fn frame(&self) -> &[u32] {
        &self.bus.ppu.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.apu.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        self.bus.battery.then(|| self.bus.prg_ram.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.prg_ram.len());
        self.bus.prg_ram[..n].copy_from_slice(&data[..n]);
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        if self.bus.unsaved {
            if let (Some(p), Some(d)) = (self.save_path(), self.save_ram()) {
                self.bus.unsaved = std::fs::write(p, d).is_err();
            }
        }
        self.jit.save_cache();
    }
    fn stats(&self) -> String {
        format!("NES (mapper {}) : {} blocs exécutés, {} traduits, {} relus du cache ; PC {:04X}", self.bus.mapper, self.blocks_run, self.jit.compiled, self.jit.loaded, self.cpu.pc)
    }
    fn set_verify(&mut self, on: bool) {
        self.verify = on;
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} blocs différents de l'interpréteur sur {}", self.mismatches, self.blocks_run)];
        v.extend(self.log.clone());
        v
    }
}

// --- Runtime du code recompilé (reçoit l'adresse du processeur, premier champ de la machine) ---

fn nes<'a>(c: *mut Cpu) -> &'a mut Nes {
    // SAFETY : `c` est le premier champ d'une Nes (repr(C)).
    unsafe { &mut *(c as *mut Nes) }
}
extern "C" fn h_read(c: *mut Cpu, a: u32) -> u32 {
    let m = nes(c);
    m.bus.read_at(a as u16, m.cpu.cyc) as u32
}
extern "C" fn h_write(c: *mut Cpu, a: u32, v: u32) -> u32 {
    let m = nes(c);
    m.bus.write_at(a as u16, v as u8, m.cpu.cyc) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trace de référence de nestest (une instruction par bloc) : registres et cycles avant chaque
    /// instruction. NESTEST : dossier de nestest.nes et nestest.log.
    #[test]
    fn nestest() {
        let Ok(dir) = std::env::var("NESTEST") else { return };
        let dir = Path::new(&dir);
        let mut m = Nes::new(std::fs::read(dir.join("nestest.nes")).unwrap(), None).unwrap();
        m.cpu.pc = 0xC000;
        let log = std::fs::read_to_string(dir.join("nestest.log")).unwrap();
        let mut cyc = 7;
        let mut n = 0;
        for (i, l) in log.lines().enumerate() {
            let f = |k: &str| u32::from_str_radix(&l[l.find(k).unwrap() + k.len()..][..2], 16).unwrap() as u8;
            let want = (u16::from_str_radix(&l[..4], 16).unwrap(), f("A:"), f("X:"), f("Y:"), f("P:") & 0xCF, f("SP:"), l[l.find("CYC:").unwrap() + 4..].trim().parse::<u32>().unwrap());
            let c = &m.cpu;
            assert_eq!((c.pc, c.a, c.x, c.y, c.p, c.s, cyc), want, "ligne {} : {l}", i + 1);
            let k = m.exec(1);
            m.finish(k);
            cyc += k;
            n += 1;
        }
        println!("{n} instructions identiques à la trace");
    }
}
