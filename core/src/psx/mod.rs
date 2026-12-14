//! PlayStation : R3000A recompilé (recomp.rs), GTE, GPU, SPU, CD-ROM, MDEC, manettes et cartes mémoire.
//!
//! Jeux : CHD, BIN/CUE, listes M3U, programmes PS-X EXE. BIOS : scph5500/5501/5502.bin selon la région du
//! disque, cherché dans `PSX_BIOS` (dossier ou fichier), puis dans le dossier du jeu et celui du disque.
use std::path::{Path, PathBuf};

use crate::system::{Machine, SystemInfo};

pub mod bus;
pub mod cdrom;
pub mod code;
pub mod codecs;
pub mod disc;
mod gauss;
pub mod gpu;
pub mod gte;
pub mod hw;
pub mod mdec;
pub mod pad;
pub mod r3000;
pub mod raster;
pub mod raster_thread;
pub mod recomp;
pub mod runtime;
pub mod spu;
#[cfg(test)]
mod tests;

use bus::Bus;
use cdrom::Cdrom;
use code::{CodeMap, Translator};
use disc::Disc;
use r3000::*;
use recomp::Variant;
use runtime::Runner;

pub struct Psx {
    run: Box<Runner<Bus>>,
    tr: Translator,
    dir: Option<PathBuf>,
    frame: Vec<u32>,
    size: (usize, usize),
    discs: Vec<PathBuf>,
    /// Changement de disque en cours : disque, images avant la fermeture du couvercle.
    swap: Option<(usize, u32)>,
    /// Programme à lancer quand le BIOS a fini de démarrer.
    exe: Option<Vec<u8>>,
    tty: bool,
    verify: bool,
    checked: u64,
    skipped: u64,
    mismatches: u64,
    log: Vec<String>,
    frames: u64,
    title: String,
    /// Essais (PSX_VRAM) : VRAM à la dernière image.
    last_vram: Vec<u16>,
    want_vram: bool,
    /// Essais (PSX_PROF) : PC relevé à chaque échéance.
    samples: Option<std::collections::HashMap<u32, u32>>,
    trace: bool,
    trace_step: u64,
}

// SAFETY : les pointeurs du processeur visent la mémoire de la même machine.
unsafe impl Send for Psx {}

fn find_bios(region: char, near: &[&Path]) -> Result<Vec<u8>, String> {
    let name = match region {
        'J' => "scph5500.bin",
        'A' => "scph5501.bin",
        _ => "scph5502.bin",
    };
    let mut tried = Vec::new();
    let env = std::env::var_os("PSX_BIOS").map(PathBuf::from);
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(e) = env {
        if e.is_file() {
            dirs.push(e);
        } else {
            dirs.push(e.join(name));
        }
    }
    for d in near {
        dirs.push(d.join(name));
        dirs.push(d.join("bios").join(name));
    }
    for p in dirs {
        if let Ok(d) = std::fs::read(&p) {
            if d.len() == 512 * 1024 {
                return Ok(d);
            }
        }
        tried.push(p.display().to_string());
    }
    Err(format!("BIOS {name} introuvable ({})", tried.join(", ")))
}

impl Psx {
    /// Ouvre un jeu par son chemin (les disques sont lus au fur et à mesure). `bios` : dossier du BIOS.
    pub fn open(path: &Path, bios: Option<&Path>, dir: Option<&Path>) -> Result<Box<Psx>, String> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let exe = if matches!(ext.as_str(), "exe" | "psexe" | "ps-exe") { Some(std::fs::read(path).map_err(|e| e.to_string())?) } else { None };
        let discs = if exe.is_some() { Vec::new() } else { disc::list(path)? };
        let mut cd = match discs.first() {
            Some(p) => Some(Disc::open(p)?),
            None => None,
        };
        let region = match (&mut cd, std::env::var("PSX_REGION").ok()) {
            (_, Some(r)) => r.chars().next().unwrap_or('E'),
            (Some(d), _) => d.region(),
            _ => 'A',
        };
        let mut near: Vec<&Path> = Vec::new();
        near.extend(bios);
        near.extend(dir);
        near.extend(path.parent());
        let rom = find_bios(region, &near)?;
        let hash = cd.as_mut().map(|d| d.fingerprint()).unwrap_or(0) ^ crate::jit::hash(&rom);
        let title = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let mut tr = Translator::new(dir, hash)?;
        let mut map = CodeMap::new(tr.miss);
        let tty = exe.is_some() || std::env::var_os("PSX_TTY").is_some();
        map.tty = tty;
        let bus = Bus::new(rom, Cdrom::new(cd), map);
        let mut run = Box::new(Runner { cpu: Cpu::default(), mem: bus });
        run.install_helpers();
        run.cpu.ram = run.mem.ram.as_mut_ptr();
        run.cpu.scratch = run.mem.scratch.as_mut_ptr();
        run.cpu.lines = run.mem.code.lines.as_ptr();
        run.cpu.banks = run.mem.code.banks(false);
        run.mem.events_reset(&mut run.cpu);
        tr.blocks = 0;
        let mut m = Box::new(Psx { run, tr, dir: dir.map(Path::to_path_buf), frame: vec![0xFF00_0000; 320 * 240], size: (320, 240), discs, exe, tty, verify: false, checked: 0, skipped: 0, mismatches: 0, log: Vec::new(), frames: 0, title, swap: None, samples: std::env::var_os("PSX_PROF").map(|_| Default::default()), last_vram: Vec::new(), want_vram: std::env::var_os("PSX_VRAM").is_some(), trace: false, trace_step: 1 });
        if let Some(n) = std::env::var("PSX_TRACE").ok().and_then(|v| v.parse().ok()) {
            m.trace = true;
            m.trace_step = n;
        }
        // Dessin sur le processeur graphique, sauf PSX_GPU=0 ou s'il n'y en a pas d'utilisable.
        if !cfg!(test) && std::env::var("PSX_GPU").as_deref() != Ok("0") {
            match m.run.mem.gpu.raster.enable_gpu(dir) {
                Ok(name) => hw::log(&format!("[psx] dessin sur le processeur graphique : {name}")),
                Err(e) => hw::log(&format!("[psx] dessin logiciel : {e}")),
            }
        }
        for i in 0..2 {
            if let Some(d) = m.card_path(i).and_then(|p| std::fs::read(p).ok()) {
                if d.len() == pad::CARD {
                    m.run.mem.sio.cards[i].data = d;
                }
            }
        }
        Ok(m)
    }

    fn card_path(&self, i: usize) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("carte{}.mcd", i + 1)))
    }

    /// Texte sorti par le programme (essais).
    pub fn tty(&self) -> String {
        String::from_utf8_lossy(&self.run.mem.tty).to_string()
    }
    pub fn vram(&mut self) -> Vec<u16> {
        self.run.mem.gpu.raster.sync().vram.clone()
    }
    fn start_exe(&mut self) {
        let Some(d) = self.exe.take() else { return };
        if d.len() < 0x800 || &d[..8] != b"PS-X EXE" {
            return;
        }
        let w = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
        let (pc, gp, dst, len) = (w(0x10), w(0x14), w(0x18), w(0x1C) as usize);
        let (bss, bss_len) = (w(0x28), w(0x2C));
        let (sp, sp_off) = (w(0x30), w(0x34));
        let r = &mut *self.run;
        for (i, b) in d[0x800..].iter().take(len).enumerate() {
            let a = (dst as usize + i) & 0x1F_FFFF;
            r.mem.ram[a] = *b;
            r.mem.code.written(a as u32);
        }
        for i in 0..bss_len.min(0x20_0000) {
            let a = (bss.wrapping_add(i) & 0x1F_FFFF) as usize;
            r.mem.ram[a] = 0;
            r.mem.code.written(a as u32);
        }
        r.cpu.pc = pc;
        r.cpu.gpr[28] = gp;
        if sp != 0 {
            r.cpu.gpr[29] = sp.wrapping_add(sp_off);
            r.cpu.gpr[30] = r.cpu.gpr[29];
        }
        r.cpu.ld_reg = 0;
        r.cpu.in_slot = 0;
    }

    fn exec(&mut self) {
        while !self.run.mem.frame_done {
            let r = &mut *self.run;
            if r.cpu.left <= 0 {
                if let Some(s) = &mut self.samples {
                    *s.entry(r.cpu.pc).or_default() += 1;
                }
                let t = r.mem.gpu.prof.map(|_| std::time::Instant::now());
                r.mem.events(&mut r.cpu);
                if let Some(t) = t {
                    r.mem.prof_events += t.elapsed().as_nanos() as u64;
                }
                if r.cpu.irq_pending() {
                    let pc = r.cpu.pc;
                    if r.cpu.in_slot & 1 == 0 {
                        // Commande du GTE au point d'interruption : déjà exécutée (le noyau la saute au retour).
                        if let Some(op) = r.mem.fetch(pc) {
                            if op >> 25 == 0x25 && r.cpu.cop0[SR] & (1 << 30) != 0 {
                                r.cpu.gte.command(op);
                            }
                        }
                    }
                    r.cpu.commit_load();
                    let (s, n) = (r.cpu.in_slot, r.cpu.next_pc);
                    r.cpu.exception(EXC_INT, pc, s, n, 0);
                }
                continue;
            }
            let pc = r.cpu.pc;
            let iso = r.cpu.cop0[SR] & 0x1_0000 != 0;
            let var = Variant { ld_reg: r.cpu.ld_reg as u8, slot: r.cpu.in_slot & 1 != 0, iso };
            if pc & 3 != 0 {
                r.cpu.cop0[BADV] = pc;
                r.cpu.commit_load();
                let (s, n) = (r.cpu.in_slot, r.cpu.next_pc);
                r.cpu.exception(EXC_ADEL, pc, s, n, 0);
                continue;
            }
            if self.tty {
                self.hooks(pc);
            }
            let r = &mut *self.run;
            let pc = r.cpu.pc;
            let f = match r.mem.code.get(pc, var) {
                Some(f) => f,
                None => match self.tr.block(&mut r.mem.code, &r.mem.ram, &r.mem.bios, pc, var) {
                    Some(f) => f,
                    None => {
                        r.cpu.commit_load();
                        let (s, n) = (r.cpu.in_slot, r.cpu.next_pc);
                        r.cpu.exception(EXC_IBE, pc, s, n, 0);
                        r.cpu.left -= 4;
                        continue;
                    }
                },
            };
            r.cpu.helpers[recomp::ENTRY] = f;
            r.cpu.banks = r.mem.code.banks(iso || self.verify);
            self.tr.blocks += 1;
            if self.trace && self.tr.blocks % self.trace_step == 0 {
                eprintln!("{} pc {pc:08X} {var:?} left {} t {} line {} sr {:08X}", self.tr.blocks, r.cpu.left, r.mem.deadline, r.mem.line, r.cpu.cop0[SR]);
            }
            if self.verify {
                self.check_block(f, pc, var);
            } else {
                // SAFETY : bloc traduit pour cet état.
                unsafe { (self.tr.entry)(&mut *self.run as *mut Runner<Bus> as *mut u8) };
            }
        }
    }

    /// Essais : texte des programmes (fonctions du noyau), lancement d'un PS-X EXE.
    fn hooks(&mut self, pc: u32) {
        let g = &self.run.cpu.gpr;
        match pc & 0x1FFF_FFFF {
            0xA0 if g[9] == 0x3C || g[9] == 0x09 => self.run.mem.tty.push(g[4] as u8),
            0xB0 if g[9] == 0x3D || g[9] == 0x0B => self.run.mem.tty.push(g[4] as u8),
            0x3_0000 if self.exe.is_some() => self.start_exe(),
            _ => {}
        }
    }

    /// Bloc refait par l'interpréteur (mémoire lue sans la changer) et comparé.
    fn check_block(&mut self, f: usize, pc: u32, var: Variant) {
        let mut c = self.run.cpu.clone();
        let n = self.tr.lens.get(&f).copied().unwrap_or(1);
        let mut j = Journal { bus: &mut self.run.mem, writes: Vec::new(), abort: false, system: false };
        let mut t = Timing::default();
        let mut done = 0;
        while done < n {
            done += 1;
            let slot = c.in_slot & 1 != 0;
            match c.step(&mut j, &mut t) {
                Step::Exception => break,
                Step::CodeWritten if !slot => break,
                _ => {}
            }
        }
        let (writes, abort, system) = (j.writes, j.abort, j.system);
        c.left -= t.cyc as i32;
        // SAFETY : bloc traduit pour cet état.
        unsafe { (self.tr.entry)(&mut *self.run as *mut Runner<Bus> as *mut u8) };
        if abort {
            self.skipped += 1;
            return;
        }
        self.checked += 1;
        let m = &self.run.cpu;
        if m.ld_reg == 0 {
            c.commit_load();
        }
        let mut bad = Vec::new();
        for i in 1..34 {
            if c.gpr[i] != m.gpr[i] {
                bad.push(format!("r{i} {:08X}≠{:08X}", c.gpr[i], m.gpr[i]));
            }
        }
        let cz = |c: &Cpu| {
            let mut x = c.cop0;
            x[CAUSE] &= !0x400;
            x
        };
        if c.pc != m.pc || c.ld_reg != m.ld_reg || c.in_slot != m.in_slot || cz(&c) != cz(m) || c.gte != m.gte {
            bad.push(format!("pc {:08X}≠{:08X}, attente {}≠{}, créneau {}≠{}, cop0 {}, gte {}", c.pc, m.pc, c.ld_reg, m.ld_reg, c.in_slot, m.in_slot, cz(&c) == cz(m), c.gte == m.gte));
        }
        if !system && c.left != m.left {
            bad.push(format!("durée {}≠{}", c.left, m.left));
        }
        let mut seen = std::collections::HashSet::new();
        for (a, v) in writes.iter().rev() {
            if seen.insert(*a) {
                let x = if *a >= 0x1F80_0000 { self.run.mem.scratch[(*a & 0x3FF) as usize] } else { self.run.mem.ram[*a as usize] };
                if x != *v {
                    bad.push(format!("mémoire {a:08X} {v:02X}≠{x:02X}"));
                }
            }
        }
        if !bad.is_empty() {
            self.mismatches += 1;
            if self.log.len() < 20 {
                self.log.push(format!("bloc {pc:08X} {var:?} ({done}/{n}) : {}", bad.join(", ")));
            }
        }
    }
}

/// Mémoire pour l'interpréteur de vérification : écritures gardées à part, registres refusés.
struct Journal<'a> {
    bus: &'a mut Bus,
    writes: Vec<(u32, u8)>,
    abort: bool,
    system: bool,
}

impl Journal<'_> {
    fn place(a: u32) -> Option<u32> {
        if a & 0x5F80_0000 == 0 {
            Some(a & 0x1F_FFFF)
        } else if a & 0x7FFF_FC00 == 0x1F80_0000 {
            Some(a & 0x1F80_03FF)
        } else {
            None
        }
    }
    fn byte(&self, a: u32) -> u8 {
        match self.writes.iter().rev().find(|w| w.0 == a) {
            Some(w) => w.1,
            None if a >= 0x1F80_0000 => self.bus.scratch[(a & 0x3FF) as usize],
            None => self.bus.ram[a as usize],
        }
    }
}

impl Mem for Journal<'_> {
    fn fetch(&mut self, pc: u32) -> Option<u32> {
        self.bus.fetch(pc)
    }
    fn load(&mut self, cpu: &mut Cpu, a: u32, kind: u32, cyc: u32) -> Option<u32> {
        let Some(p) = Self::place(a) else {
            let q = a & 0x1FFF_FFFF;
            if (0x1FC0_0000..0x1FC8_0000).contains(&q) && a >= 0x8000_0000 && a < 0xC000_0000 {
                return self.bus.load(cpu, a, kind, cyc);
            }
            self.abort = true;
            return Some(0);
        };
        if p >= 0x1F80_0000 {
            cpu.left += LOAD_EXTRA as i32;
        }
        let b = |k: u32| self.byte(p + k) as u32;
        Some(match kind {
            0 => b(0) as i8 as i32 as u32,
            1 => b(0),
            2 => (b(0) | b(1) << 8) as i16 as i32 as u32,
            3 => b(0) | b(1) << 8,
            _ => b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24,
        })
    }
    fn store(&mut self, cpu: &mut Cpu, a: u32, v: u32, kind: u32, _cyc: u32) -> u32 {
        if cpu.cop0[SR] & 0x1_0000 != 0 && a < 0xC000_0000 {
            return 0;
        }
        let Some(p) = Self::place(a) else {
            self.abort = true;
            return 0;
        };
        for k in 0..[1u32, 2, 4][kind as usize] {
            self.writes.push((p + k, (v >> (8 * k)) as u8));
        }
        if p < 0x1F80_0000 && self.bus.code.is_code(p) {
            2
        } else {
            0
        }
    }
    fn status_changed(&mut self, _cpu: &mut Cpu, _cyc: u32) {
        self.system = true;
    }
}

impl Machine for Psx {
    fn info(&self) -> SystemInfo {
        let fps = if self.run.mem.gpu.pal() { 49.76 } else { 59.82 };
        SystemInfo { width: self.size.0 as u32, height: self.size.1 as u32, fps, sample_rate: 44_100 }
    }
    /// Boutons : bits 0-15 dans l'ordre de la console (Select, L3, R3, Start, haut, droite, bas, gauche, L2,
    /// R2, L1, R1, triangle, rond, croix, carré) ; bits 16-23 et 24-31 : stick gauche x et y (signés).
    fn run_frame(&mut self, buttons: u32) {
        self.run.mem.sio.buttons = buttons;
        if let Some((i, n)) = self.swap {
            self.swap = if n > 0 { Some((i, n - 1)) } else { None };
            if n == 0 {
                let d = self.discs.get(i).and_then(|p| Disc::open(p).ok());
                self.run.mem.cd.set_disc(d);
            }
        }
        self.run.mem.frame_done = false;
        self.exec();
        self.frames += 1;
        let mut f = std::mem::take(&mut self.frame);
        let t = std::time::Instant::now();
        self.size = self.run.mem.gpu.scan_out(&mut f);
        self.run.mem.prof_scan += t.elapsed().as_nanos() as u64;
        self.frame = f;
        if self.want_vram {
            self.last_vram = self.vram();
        }
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.run.mem.spu.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        let c = &self.run.mem.sio.cards;
        Some([&c[0].data[..], &c[1].data[..]].concat())
    }
    fn load_ram(&mut self, data: &[u8]) {
        for (i, d) in data.chunks_exact(pad::CARD).take(2).enumerate() {
            self.run.mem.sio.cards[i].data.copy_from_slice(d);
        }
    }
    fn precompile(&mut self) -> usize {
        self.tr.known_blocks()
    }
    fn flush(&mut self) {
        for i in 0..2 {
            if self.run.mem.sio.cards[i].changed {
                if let Some(p) = self.card_path(i) {
                    self.run.mem.sio.cards[i].changed = std::fs::write(p, &self.run.mem.sio.cards[i].data).is_err();
                }
            }
        }
        self.tr.save();
        self.run.mem.gpu.raster.save();
    }
    fn set_internal_scale(&mut self, k: u32) {
        self.run.mem.gpu.raster.set_scale(k);
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.run.mem.gpu.raster.view()
    }
    fn stats(&self) -> String {
        let t = &self.tr;
        let mut s = format!(
            "PlayStation ({}) : {} retours à la machine, {} blocs traduits en {:.0} ms, {} repris, {} oublis de code ; {} secteurs lus ; PC {:08X}",
            self.title,
            t.blocks,
            t.compiled,
            t.micros as f64 / 1000.0,
            t.reused,
            self.run.mem.code.invalidations,
            self.run.mem.cd.sectors,
            self.run.cpu.pc
        );
        s.push_str(&self.run.mem.state());
        if let Some(g) = self.run.mem.gpu.raster.gpu_stats() {
            s.push_str(&format!("\n  processeur graphique : {} primitives, {} transferts, {} suites, {} tuiles, {} entrées de liste, {} dessins en logiciel, {} relectures", g.prims, g.uploads, g.flushes, g.tiles, g.entries, g.fallbacks, g.reads));
        }
        if let Some(m) = &self.samples {
            let mut v: Vec<_> = m.iter().collect();
            let total: u32 = m.values().sum();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            for (pc, n) in v.iter().take(12) {
                s.push_str(&format!("
  {pc:08X} {:.1} %", **n as f64 * 100.0 / total as f64));
            }
        }
        if self.tty {
            s.push_str(&format!("\n--- sortie du programme ---\n{}", self.tty()));
        }
        if let Ok(p) = std::env::var("PSX_RAM") {
            let _ = std::fs::write(p, &self.run.mem.ram);
        }
        if let Ok(p) = std::env::var("PSX_VRAM") {
            let d: Vec<u8> = self.last_vram.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = std::fs::write(p, d);
        }
        s
    }
    fn disc_count(&self) -> usize {
        self.discs.len().max(1)
    }
    fn set_disc(&mut self, i: usize) {
        if i < self.discs.len() {
            self.run.mem.cd.set_disc(None);
            self.swap = Some((i, 100));
        }
    }
    fn set_verify(&mut self, on: bool) {
        self.verify = on;
        if on {
            // Sans saut des boucles d'attente ni code d'une autre partie.
            self.tr.idle = false;
            self.tr.forget_known();
        }
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} blocs différents de l'interpréteur sur {} comparés ({} avec accès aux registres, non comparés)", self.mismatches, self.checked, self.skipped)];
        v.extend(self.log.clone());
        v
    }
}
