//! Game Boy et Game Boy Color. Tout le code est recompilé par blocs (recomp.rs) : celui de la cartouche
//! (gardé dans le cache du jeu) comme celui placé en mémoire vive (oublié dès qu'il est réécrit).
//! L'interpréteur (cpu.rs) ne sert qu'aux essais (`verify`, `--interp` de l'outil en ligne de commande).
pub mod apu;
pub mod bus;
pub mod cpu;
pub mod decode;
pub mod ppu;
pub mod recomp;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::jit::Jit;
use crate::system::{Machine, SystemInfo};
use bus::Bus;
use cpu::Cpu;

/// Cycles d'une image : 154 lignes de 456 points.
const FRAME_DOTS: u64 = 70224;

#[repr(C)]
pub struct Gb {
    /// En tête de la structure : le code recompilé reçoit l'adresse de la machine et y lit le processeur.
    pub cpu: Cpu,
    pub bus: Bus,
    pub jit: Option<Jit>,
    pub dir: Option<PathBuf>,
    /// Vérification (essais) : chaque bloc recompilé est refait par l'interpréteur et comparé.
    pub verify: bool,
    pub mismatches: u64,
    pub blocks_run: u64,
    pub interpreted: u64,
    verify_log: Vec<String>,
    /// Blocs traduits depuis la mémoire vive.
    ram_blocks: Vec<u32>,
}

/// Clés : blocs de la mémoire vive, et instruction seule qui suit EI.
const RAM_KEY: u32 = 0x8000_0000;
const AFTER_EI_KEY: u32 = 0x4000_0000;

extern "C" fn h_read(gb: *mut Gb, addr: u32) -> u32 {
    // SAFETY : appelé par le code recompilé avec l'adresse de la machine qui l'exécute.
    unsafe { (*gb).bus.read(addr as u16) as u32 }
}
extern "C" fn h_write(gb: *mut Gb, addr: u32, v: u32) -> u32 {
    unsafe { (*gb).bus.write(addr as u16, v as u8) as u32 }
}
extern "C" fn h_daa(a: u32, f: u32) -> u32 {
    let (a, f) = cpu::daa(a as u8, f as u8);
    a as u32 | ((f as u32) << 8)
}
extern "C" fn h_stop(gb: *mut Gb) -> u32 {
    unsafe { (*gb).stop() };
    0
}

impl Gb {
    /// `dir` : dossier du jeu (sauvegarde de la cartouche, code traduit) ; `recompile` : faux pour
    /// l'interpréteur seul.
    pub fn new(rom: Vec<u8>, dir: Option<&Path>, recompile: bool) -> Result<Box<Gb>, String> {
        if rom.len() < 0x150 {
            return Err("fichier trop court pour une cartouche de Game Boy".into());
        }
        let cgb = rom[0x143] & 0x80 != 0;
        let hash = crate::jit::hash(&rom);
        let jit = if recompile { Some(Jit::new(dir, hash)?) } else { None };
        let mut gb = Box::new(Gb {
            cpu: Cpu::new(cgb),
            bus: Bus::new(Arc::new(rom), cgb),
            jit,
            dir: dir.map(Path::to_path_buf),
            verify: false,
            mismatches: 0,
            blocks_run: 0,
            interpreted: 0,
            verify_log: Vec::new(),
            ram_blocks: Vec::new(),
        });
        gb.cpu.helpers[recomp::HELPER_READ] = h_read as *const () as usize;
        gb.cpu.helpers[recomp::HELPER_WRITE] = h_write as *const () as usize;
        gb.cpu.helpers[recomp::HELPER_DAA] = h_daa as *const () as usize;
        gb.cpu.helpers[recomp::HELPER_STOP] = h_stop as *const () as usize;
        if let Some(save) = gb.save_path().and_then(|p| std::fs::read(p).ok()) {
            gb.load_ram(&save);
        }
        Ok(gb)
    }

    /// Titre inscrit dans l'en-tête de la cartouche.
    pub fn title(&self) -> String {
        let t = &self.bus.rom[0x134..0x144];
        t.iter().take_while(|&&c| c != 0 && c.is_ascii_graphic() || c == b' ').map(|&c| c as char).collect::<String>().trim().to_string()
    }

    fn save_path(&self) -> Option<PathBuf> {
        if !self.bus.battery {
            return None;
        }
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }

    /// Une instruction, un bloc recompilé ou une interruption ; rend les cycles écoulés.
    fn exec(&mut self) -> u32 {
        let pending = self.bus.ie & self.bus.iflag & 0x1F;
        match self.cpu.halted {
            0 => {}
            1 => {
                if pending != 0 {
                    self.cpu.halted = 0;
                } else {
                    return 16;
                }
            }
            _ => return 16,
        }
        if self.cpu.ime == 1 && pending != 0 {
            self.cpu.ime = 0;
            let bit = pending.trailing_zeros() as u16;
            self.bus.iflag &= !(1 << bit);
            let pc = self.cpu.pc;
            self.push16(pc);
            self.cpu.pc = 0x40 + 8 * bit;
            return 20;
        }
        if self.jit.is_none() {
            // Essais seulement (`--interp`) : l'interpréteur de référence.
            return self.step_reference();
        }
        if self.cpu.ime_pending == 1 {
            // EI : l'instruction suivante (bloc d'une instruction), puis les interruptions permises (sauf
            // si c'est DI).
            self.cpu.ime_pending = 0;
            let di = self.bus.code_byte(self.cpu.pc) == 0xF3;
            let c = self.run_block(true);
            if !di {
                self.cpu.ime = 1;
            }
            return c;
        }
        self.run_block(false)
    }

    /// Interpréteur de référence, pour les essais (avec la règle d'EI).
    fn step_reference(&mut self) -> u32 {
        self.interpreted += 1;
        if self.cpu.ime_pending == 1 {
            self.cpu.ime_pending = 0;
            let di = self.bus.read(self.cpu.pc) == 0xF3;
            let c = self.step();
            if !di {
                self.cpu.ime = 1;
            }
            return c;
        }
        self.step()
    }

    /// Banque et clé du bloc en `pc` (banque de la cartouche, ou de la mémoire vive commutée).
    fn block_key(&self, pc: u16) -> (usize, u32) {
        if pc >= 0x8000 {
            let bank = match pc {
                0xA000..=0xBFFF => self.bus.mbc.ram_bank as usize,
                0xD000..=0xDFFF => self.bus.wram_bank,
                _ => 0,
            };
            return (bank, RAM_KEY | ((bank as u32) << 16) | pc as u32);
        }
        let bank = if pc < 0x4000 { self.bus.rom_bank_low() } else { self.bus.rom_bank_high() };
        (bank, ((bank as u32) << 16) | pc as u32)
    }

    /// Traduit le bloc de la mémoire vive en `pc` (code lu tel qu'il est maintenant).
    fn compile_ram_block(&mut self, pc: u16, key: u32, limit: usize) -> crate::jit::BlockFn {
        let mut bytes = Vec::with_capacity(256);
        let mut a = pc;
        for _ in 0..(limit * 3).min(0x10000 - pc as usize) {
            bytes.push(self.bus.code_byte(a));
            a = a.wrapping_add(1);
        }
        let code = move |x: u16| bytes.get(x.wrapping_sub(pc) as usize).copied().unwrap_or(0xFF);
        let end = if pc >= 0xFF80 { 0xFFFF } else { pc.saturating_add((limit * 3) as u16).max(pc) };
        let jit = self.jit.as_mut().unwrap();
        let built = recomp::build(&*jit.isa, &code, pc, end, limit).expect("bloc de la mémoire vive");
        for x in pc as u32..built.end.max(pc as u32 + 1).min(0x10000) {
            self.bus.code_map[bus::code_index(x as u16)] = 1;
        }
        self.ram_blocks.push(key);
        match jit.compile_with(key, built.func, false) {
            Ok(f) => f,
            Err(e) => panic!("SM83 : bloc {pc:04X} non traduit : {e}"),
        }
    }

    /// Blocs de la mémoire vive oubliés si leur code a été réécrit.
    fn forget_ram_code(&mut self) {
        if self.bus.code_dirty {
            self.bus.code_dirty = false;
            if let Some(jit) = self.jit.as_mut() {
                for key in self.ram_blocks.drain(..) {
                    jit.remove(key);
                }
            }
            self.bus.code_map.fill(0);
        }
    }

    /// Traduit le bloc `pc` de la banque `bank` ; rend aussi ses successeurs.
    fn compile_block(&mut self, bank: usize, pc: u16, key: u32) -> Option<(crate::jit::BlockFn, Vec<u16>)> {
        let rom = self.bus.rom.clone();
        let base = bank * 0x4000;
        let code = move |a: u16| rom.get((base + (a as usize & 0x3FFF)) % rom.len()).copied().unwrap_or(0xFF);
        let end = if pc < 0x4000 { 0x4000 } else { 0x8000 };
        let jit = self.jit.as_mut()?;
        let built = recomp::build(&*jit.isa, &code, pc, end, recomp::MAX_INSTRUCTIONS)?;
        match jit.compile(key, built.func) {
            Ok(f) => Some((f, built.successors)),
            Err(e) => {
                eprintln!("bloc {key:06X} refusé : {e}");
                jit.refused.insert(key, ());
                None
            }
        }
    }

    /// Un bloc traduit (`single` : une seule instruction, celle qui suit EI) ; rend ses cycles.
    fn run_block(&mut self, single: bool) -> u32 {
        self.forget_ram_code();
        let pc = self.cpu.pc;
        let (bank, key) = self.block_key(pc);
        let key = if single { key | AFTER_EI_KEY } else { key };
        let limit = if single { 1 } else { recomp::MAX_INSTRUCTIONS };
        let jit = self.jit.as_ref().unwrap();
        let f = match jit.get(key) {
            Some(f) => f,
            None if pc >= 0x8000 => self.compile_ram_block(pc, key, limit),
            None if single => {
                let rom = self.bus.rom.clone();
                let base = bank * 0x4000;
                let code = move |a: u16| rom.get((base + (a as usize & 0x3FFF)) % rom.len()).copied().unwrap_or(0xFF);
                let end = if pc < 0x4000 { 0x4000 } else { 0x8000 };
                let jit = self.jit.as_mut().unwrap();
                let built = recomp::build(&*jit.isa, &code, pc, end, 1).expect("bloc d'une instruction");
                match jit.compile(key, built.func) {
                    Ok(f) => f,
                    Err(e) => panic!("SM83 : bloc {pc:04X} non traduit : {e}"),
                }
            }
            None => match self.compile_block(bank, pc, key) {
                Some((f, _)) => f,
                None => panic!("SM83 : bloc {key:08X} non traduit"),
            },
        };
        self.blocks_run += 1;
        let c = if self.verify {
            self.run_verified(f)
        } else {
            // SAFETY : bloc traduit pour cette machine ; il ne touche qu'au processeur et au bus.
            unsafe { f(self as *mut Gb as *mut u8) }
        };
        self.forget_ram_code();
        c
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état ; différences notées.
    fn run_verified(&mut self, f: crate::jit::BlockFn) -> u32 {
        let (cpu0, bus0) = (self.cpu.clone(), self.bus.clone());
        let start_pc = self.cpu.pc;
        let cycles = unsafe { f(self as *mut Gb as *mut u8) };
        let (cpu_j, bus_j) = (self.cpu.clone(), self.bus.clone());
        self.cpu = cpu0;
        self.bus = bus0;
        let mut done = 0;
        let mut steps = 0;
        while done < cycles && steps < 200 {
            if self.cpu.ime_pending == 1 && steps > 0 {
                break;
            }
            done += self.step();
            steps += 1;
            if self.cpu.halted != 0 {
                break;
            }
        }
        let mut diff = Vec::new();
        let c = (&self.cpu, &cpu_j);
        for (name, x, y) in [
            ("A", c.0.a, c.1.a),
            ("F", c.0.f, c.1.f),
            ("B", c.0.b, c.1.b),
            ("C", c.0.c, c.1.c),
            ("D", c.0.d, c.1.d),
            ("E", c.0.e, c.1.e),
            ("H", c.0.h, c.1.h),
            ("L", c.0.l, c.1.l),
            ("IME", c.0.ime, c.1.ime),
            ("HALT", c.0.halted, c.1.halted),
            ("EI", c.0.ime_pending, c.1.ime_pending),
        ] {
            if x != y {
                diff.push(format!("{name} {x:02X}≠{y:02X}"));
            }
        }
        if c.0.sp != c.1.sp {
            diff.push(format!("SP {:04X}≠{:04X}", c.0.sp, c.1.sp));
        }
        if c.0.pc != c.1.pc {
            diff.push(format!("PC {:04X}≠{:04X}", c.0.pc, c.1.pc));
        }
        if done != cycles {
            diff.push(format!("cycles {done}≠{cycles}"));
        }
        let mem = |name: &str, a: &[u8], b: &[u8], diff: &mut Vec<String>| {
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                diff.push(format!("{name}[{i:04X}] {:02X}≠{:02X}", a[i], b[i]));
            }
        };
        mem("WRAM", &self.bus.wram, &bus_j.wram, &mut diff);
        mem("HRAM", &self.bus.hram, &bus_j.hram, &mut diff);
        mem("VRAM", &self.bus.ppu.vram, &bus_j.ppu.vram, &mut diff);
        mem("OAM", &self.bus.ppu.oam, &bus_j.ppu.oam, &mut diff);
        mem("ERAM", &self.bus.eram, &bus_j.eram, &mut diff);
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 20 {
                self.verify_log.push(format!("bloc {start_pc:04X} ({steps} instructions, interpréteur ≠ recompilé) : {}", diff.join(", ")));
            }
        }
        // On poursuit avec le résultat de l'interpréteur (la référence).
        let _ = (cpu_j, bus_j);
        done
    }

    pub fn verify_report(&self) -> &[String] {
        &self.verify_log
    }

    /// Traduction à l'import : le code atteignable depuis l'entrée et les vecteurs d'interruption, en
    /// suivant sauts et appels (banque 1 supposée pour la zone commutable atteinte depuis la banque 0).
    pub fn precompile_reachable(&mut self, limit: usize) -> usize {
        if self.jit.is_none() {
            return 0;
        }
        let mut work: Vec<(usize, u16)> = vec![(0, 0x0100)];
        for v in (0..=0x38).step_by(8).chain((0x40..=0x60).step_by(8)) {
            work.push((0, v));
        }
        let mut seen = std::collections::HashSet::new();
        let mut compiled = 0;
        while let Some((bank, pc)) = work.pop() {
            if compiled >= limit {
                break;
            }
            let key = ((bank as u32) << 16) | pc as u32;
            if !seen.insert(key) {
                continue;
            }
            let jit = self.jit.as_ref().unwrap();
            if jit.get(key).is_some() || jit.refused.contains_key(&key) {
                continue;
            }
            let Some((_, successors)) = self.compile_block(bank, pc, key) else { continue };
            compiled += 1;
            for s in successors {
                let b = match s {
                    0x0000..=0x3FFF => 0,
                    0x4000..=0x7FFF => {
                        if bank == 0 {
                            1
                        } else {
                            bank
                        }
                    }
                    _ => continue,
                };
                work.push((b, s));
            }
        }
        if let Some(jit) = self.jit.as_mut() {
            jit.save_cache();
        }
        compiled
    }
}

impl Machine for Gb {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: ppu::WIDTH as u32, height: ppu::HEIGHT as u32, fps: 4194304.0 / 70224.0, sample_rate: apu::SAMPLE_RATE }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.set_buttons(buttons as u8);
        self.bus.ppu.frame_ready = false;
        let budget = FRAME_DOTS << self.bus.double_speed as u32;
        let start = self.cpu.cycles;
        while !self.bus.ppu.frame_ready && self.cpu.cycles - start < budget + 1000 {
            let c = self.exec();
            self.cpu.cycles += c as u64;
            self.bus.tick(c);
        }
    }

    fn frame(&self) -> &[u32] {
        &self.bus.ppu.frame
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.apu.samples);
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        if self.bus.battery && !self.bus.eram.is_empty() {
            Some(self.bus.eram.clone())
        } else {
            None
        }
    }

    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.eram.len());
        self.bus.eram[..n].copy_from_slice(&data[..n]);
    }

    fn precompile(&mut self) -> usize {
        self.precompile_reachable(20_000)
    }

    fn flush(&mut self) {
        if let Some(jit) = self.jit.as_mut() {
            jit.save_cache();
        }
        if self.bus.eram_dirty {
            if let (Some(path), Some(data)) = (self.save_path(), self.save_ram()) {
                let tmp = path.with_extension("tmp");
                if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                    self.bus.eram_dirty = false;
                }
            }
        }
    }

    fn stats(&self) -> String {
        let (compiled, loaded, total) = self.jit.as_ref().map(|j| (j.compiled, j.loaded, j.len())).unwrap_or((0, 0, 0));
        format!(
            "{} : {} blocs exécutés, {} instructions interprétées ; {} blocs traduits ({} relus du cache, {} nouveaux)",
            self.title(),
            self.blocks_run,
            self.interpreted,
            total,
            loaded,
            compiled
        )
    }
}
