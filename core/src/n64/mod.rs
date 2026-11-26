//! Nintendo 64 (en cours) : processeur VR4300, bus, démarrage refait en Rust, image (VI), son (AI).
//!
//! Étape 1 : le processeur passe par son interpréteur de référence, uniquement dans l'outil en ligne de
//! commande (le système n'est pas encore proposé dans l'application) ; viendront ensuite le recompilateur
//! du VR4300 (vérifié contre l'interpréteur), celui du RSP, et le RDP.
pub mod bus;
pub mod recomp;
pub mod rsp;
pub mod vr4300;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::jit::{BlockFn, Jit};

use crate::system::{Machine, SystemInfo};
use bus::{N64Bus, MI_SP};
use rsp::Rsp;
use vr4300::Vr4300;

const CPU_HZ: f64 = 93_750_000.0;

#[repr(C)]
pub struct N64 {
    pub cpu: Vr4300,
    pub bus: N64Bus,
    pub rsp: Rsp,
    /// Code traduit (None : interpréteur de référence, essais seulement).
    pub jit: Option<Jit>,
    /// Blocs de chaque page de 4 Ko de RDRAM (oubliés quand la page est réécrite).
    page_blocks: HashMap<u32, Vec<u32>>,
    /// Blocs traduits sous le TLB : (adresse virtuelle, physique) → fonction, et l'inverse par clé.
    tlb_blocks: HashMap<(u32, u32), BlockFn>,
    tlb_keys: HashMap<u32, (u32, u32)>,
    next_tlb_key: u32,
    pub blocks_run: u64,
    /// Essais : chaque bloc est refait par l'interpréteur de référence et comparé.
    pub verify: bool,
    pub mismatches: u64,
    verify_log: Vec<String>,
    pub rsp_instructions: u64,
    pub rdp_commands: u64,
    pub dir: Option<PathBuf>,
    pub cic: u32,
    pub instructions: u64,
    pub rsp_tasks: u64,
    frame: Vec<u32>,
    width: u32,
    height: u32,
    audio: Vec<i16>,
    /// Échantillons du tampon AI en cours déjà joués.
    ai_pos: f64,
    history: Vec<(u32, u32, u32, u32)>,
    dumped: bool,
    frames: u64,
    /// Mise au point (variables d'environnement lues au démarrage) : historique, appel surveillé,
    /// interruptions, tâches du RSP.
    dbg_hist: bool,
    dbg_watch: Option<u32>,
    dbg_int: bool,
    dbg_task: bool,
}

/// Remet la cartouche dans l'ordre des octets de la console (.z64) depuis .v64 (octets échangés) ou .n64
/// (mots inversés).
fn normalize(mut rom: Vec<u8>) -> Vec<u8> {
    match rom.get(0..4) {
        Some([0x37, 0x80, 0x40, 0x12]) => {
            for c in rom.chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        }
        Some([0x40, 0x12, 0x37, 0x80]) => {
            for c in rom.chunks_exact_mut(4) {
                c.reverse();
            }
        }
        _ => {}
    }
    rom
}

// --- Runtime du code recompilé (reçoit l'adresse de la machine) ---

fn n64<'a>(p: *mut N64) -> &'a mut N64 {
    // SAFETY : appelé par le code recompilé avec l'adresse de la machine qui l'exécute.
    unsafe { &mut *p }
}
extern "C" fn h_load(p: *mut N64, va: u32, kind: u32) -> u64 {
    let m = n64(p);
    match m.cpu.load(&mut m.bus, va, kind) {
        Some(v) => v,
        None => {
            m.cpu.fault = 1;
            0
        }
    }
}
extern "C" fn h_store(p: *mut N64, va: u32, v: u64, kind: u32) -> u32 {
    let m = n64(p);
    if !m.cpu.store(&mut m.bus, va, v, kind) {
        m.cpu.fault = 1;
        return 1;
    }
    (!m.bus.dirty_pages.is_empty() as u32) << 1
}
extern "C" fn h_runtime(p: *mut N64, op: u32) -> u32 {
    let m = n64(p);
    if m.cpu.exec_runtime(&mut m.bus, op) {
        m.cpu.fault = 1;
        return 1;
    }
    (!m.bus.dirty_pages.is_empty() as u32) << 1
}
extern "C" fn h_exception(p: *mut N64, code: u32) -> u32 {
    let m = n64(p);
    m.cpu.exception(code, None);
    m.cpu.fault = 1;
    1
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

impl N64 {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>, recompile: bool) -> Result<Box<N64>, String> {
        if rom.len() < 0x101000 {
            return Err("fichier trop court pour une cartouche de Nintendo 64".into());
        }
        let rom = normalize(rom);
        if rom[0..4] != [0x80, 0x37, 0x12, 0x40] {
            return Err("en-tête de cartouche de Nintendo 64 non reconnu".into());
        }
        // Région : codes européens et australiens en PAL.
        let pal = matches!(rom[0x3E], b'D' | b'F' | b'I' | b'P' | b'S' | b'U' | b'X' | b'Y');
        // Puce de protection (CIC) : d'après le programme de démarrage de la cartouche.
        let cic = match crc32(&rom[0x40..0x1000]) {
            0x6170_A4A1 => 6101,
            0x90BB_6CB5 => 6102,
            0x0B05_0EE0 => 6103,
            0x98BC_2C86 => 6105,
            0xACC8_580A => 6106,
            _ => 6102,
        };
        let mut n = Box::new(N64 {
            cpu: Vr4300::new(),
            bus: N64Bus::new(rom, pal),
            rsp: Rsp::default(),
            jit: None,
            page_blocks: HashMap::new(),
            tlb_blocks: HashMap::new(),
            tlb_keys: HashMap::new(),
            next_tlb_key: 0x4000_0000,
            blocks_run: 0,
            verify: false,
            mismatches: 0,
            verify_log: Vec::new(),
            rsp_instructions: 0,
            rdp_commands: 0,
            dir: dir.map(Path::to_path_buf),
            cic,
            instructions: 0,
            rsp_tasks: 0,
            frame: vec![0xFF00_0000; 320 * 240],
            width: 320,
            height: 240,
            audio: Vec::new(),
            ai_pos: 0.0,
            history: Vec::new(),
            dumped: false,
            frames: 0,
            dbg_hist: std::env::var("N64_TRACE_HIST").is_ok(),
            dbg_watch: std::env::var("N64_WATCH").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()),
            dbg_int: std::env::var("N64_TRACE_INT").is_ok(),
            dbg_task: std::env::var("N64_TRACE_TASK").is_ok(),
        });
        if recompile {
            n.jit = Some(Jit::new(dir, crate::jit::hash(&n.bus.rom))?);
        }
        let h = &mut n.cpu.helpers;
        h[recomp::H_LOAD] = h_load as *const () as usize;
        h[recomp::H_STORE] = h_store as *const () as usize;
        h[recomp::H_RUNTIME] = h_runtime as *const () as usize;
        h[recomp::H_EXCEPTION] = h_exception as *const () as usize;
        n.boot();
        if let Some(save) = n.save_path().and_then(|p| std::fs::read(p).ok()) {
            n.load_ram(&save);
        }
        Ok(n)
    }

    pub fn title(&self) -> String {
        let t = &self.bus.rom[0x20..0x34];
        t.iter().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { ' ' }).collect::<String>().trim().to_string()
    }

    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }

    /// Démarrage refait (sans la ROM du PIF ni le programme de démarrage de la console) : l'état que
    /// ce programme laisse à la fin, puis le premier Mo du jeu copié en RDRAM et le saut à son entrée.
    fn boot(&mut self) {
        let rom = self.bus.rom.clone();
        let entry = u32::from_be_bytes([rom[8], rom[9], rom[10], rom[11]]);
        let seed: u64 = match self.cic {
            6101 | 6102 => 0x3F,
            6103 => 0x78,
            6105 => 0x91,
            6106 => 0x85,
            _ => 0x3F,
        };
        let sx = |v: u32| v as i32 as i64 as u64;
        let c = &mut self.cpu;
        c.gpr[11] = sx(0xA400_0040);
        c.gpr[19] = 0; // cartouche
        c.gpr[20] = if self.bus.pal { 0 } else { 1 }; // téléviseur
        c.gpr[21] = 0; // démarrage à froid
        c.gpr[22] = seed;
        c.gpr[23] = 0;
        c.gpr[29] = sx(0xA400_1FF0);
        c.gpr[31] = sx(0xA400_1550);
        c.set_pc(sx(entry));
        // Réglages de l'interface parallèle d'après l'en-tête.
        self.bus.pi[5] = rom[3] as u32; // latence
        self.bus.pi[6] = rom[2] as u32; // durée d'impulsion
        self.bus.pi[7] = (rom[1] & 0x0F) as u32; // taille de page
        self.bus.pi[8] = (rom[1] >> 4) as u32; // relâchement
        // Programme de démarrage en DMEM, premier Mo du jeu en RDRAM.
        self.bus.dmem.copy_from_slice(&rom[0..0x1000]);
        let dst = (entry & 0x00FF_FFFF) as usize;
        let n = 0x10_0000.min(rom.len() - 0x1000);
        self.bus.rdram[dst..dst + n].copy_from_slice(&rom[0x1000..0x1000 + n]);
        // Variables du système laissées par le démarrage : type de téléviseur, de support, adresse de la
        // cartouche, type de démarrage, puce, version, taille de la RDRAM (8 Mo, extension comprise).
        let tv = if self.bus.pal { 0 } else { 1 };
        for (at, v) in [(0x300usize, tv), (0x304, 0), (0x308, 0xB000_0000u32), (0x30C, 0), (0x310, seed as u32), (0x314, 0), (0x318, 8 << 20)] {
            self.bus.rdram[at..at + 4].copy_from_slice(&v.to_be_bytes());
        }
        if self.cic == 6105 {
            self.bus.rdram[0x3F0..0x3F4].copy_from_slice(&(8u32 << 20).to_be_bytes());
        }
        self.bus.ri = [0x0E, 0x40, 0, 0x14, 0, 0, 0, 0];
        self.bus.vi[0] = 0;
    }

    /// Le RSP lancé par le processeur tourne jusqu'à son arrêt (BREAK, ou HALT écrit par lui-même).
    fn run_rsp(&mut self) {
        self.bus.sp_started = false;
        self.rsp_tasks += 1;
        if self.dbg_task {
            let d = |o: usize| u32::from_be_bytes([self.bus.dmem[0xFC0 + o], self.bus.dmem[0xFC1 + o], self.bus.dmem[0xFC2 + o], self.bus.dmem[0xFC3 + o]]);
            eprintln!("tâche RSP : type {} drapeaux {:X} microcode {:08X} ({:X}) données {:08X} ({:X}) PC RSP {:03X}", d(0), d(4), d(0x10), d(0x14), d(0x30), d(0x34), self.bus.sp_pc);
        }
        self.rsp.set_pc(self.bus.sp_pc);
        let mut n = 0u64;
        while n < 20_000_000 {
            n += 1;
            let go = self.rsp.step(&mut self.bus);
            if self.bus.dp_pending {
                self.run_rdp();
            }
            if !go || self.bus.sp_status & bus::SP_HALT != 0 {
                break;
            }
        }
        self.rsp_instructions += n;
        self.bus.sp_pc = self.rsp.pc;
        let _ = MI_SP;
    }

    /// RDP (en attendant le dessin) : lit la liste de commandes et signale la fin (« sync full »).
    fn run_rdp(&mut self) {
        self.bus.dp_pending = false;
        let from_dmem = self.bus.dp_status & 1 != 0;
        let mut cur = self.bus.dp_current;
        let end = self.bus.dp_end;
        let read = |b: &N64Bus, a: u32| -> u64 {
            let mut v = 0u64;
            for k in 0..8 {
                let byte = if from_dmem { b.dmem[((a + k) & 0xFFF) as usize] } else { b.rdram[((a + k) as usize) & (bus::RDRAM_SIZE - 1)] };
                v = (v << 8) | byte as u64;
            }
            v
        };
        while cur < end {
            let w = read(&self.bus, cur);
            let cmd = ((w >> 56) & 0x3F) as u32;
            let len = match cmd {
                0x08 => 32,
                0x09 => 48,
                0x0A | 0x0C => 96,
                0x0B | 0x0D => 112,
                0x0E => 160,
                0x0F => 176,
                0x24 | 0x25 => 16,
                _ => 8,
            };
            if cur + len > end {
                break;
            }
            self.rdp_commands += 1;
            if cmd == 0x29 {
                self.bus.raise(bus::MI_DP);
            }
            cur += len;
        }
        self.bus.dp_current = cur;
        self.bus.dp_start = cur;
    }

    /// Bloc traduit qui commence au PC (traduit maintenant s'il ne l'est pas) ; None : exception levée
    /// en lisant l'instruction.
    fn block(&mut self) -> Option<BlockFn> {
        let pc = self.cpu.pc as u32;
        if pc & 3 != 0 {
            self.cpu.exception(vr4300::EXC_ADEL, Some(pc));
            return None;
        }
        let paddr = match self.cpu.translate_quiet(pc, false) {
            Ok(p) => p,
            Err(code) => {
                self.cpu.exception(code, Some(pc));
                return None;
            }
        };
        let direct = matches!(pc >> 29, 4 | 5);
        let jit = self.jit.as_mut().unwrap();
        if direct {
            if let Some(f) = jit.get(paddr) {
                return Some(f);
            }
        } else if let Some(&f) = self.tlb_blocks.get(&(pc, paddr)) {
            return Some(f);
        }
        let built = {
            let bus = &self.bus;
            let base_v = self.cpu.pc;
            let code = |va: u64| bus.code_word(paddr.wrapping_add(va.wrapping_sub(base_v) as u32));
            recomp::build(&*jit.isa, &code, self.cpu.pc, recomp::MAX_INSTRUCTIONS)
        };
        let key = if direct {
            paddr
        } else {
            let k = self.next_tlb_key;
            self.next_tlb_key += 1;
            k
        };
        let f = match jit.compile_with(key, built.func, false) {
            Ok(f) => f,
            Err(e) => panic!("VR4300 : bloc {pc:08X} non traduit : {e}"),
        };
        if !direct {
            self.tlb_blocks.insert((pc, paddr), f);
            self.tlb_keys.insert(key, (pc, paddr));
        }
        if (paddr as usize) < bus::RDRAM_SIZE {
            let page = paddr >> 12;
            self.bus.code_pages[page as usize] = 1;
            self.page_blocks.entry(page).or_default().push(key);
        }
        Some(f)
    }

    /// Blocs des pages de RDRAM réécrites oubliés.
    fn forget_dirty_pages(&mut self) {
        let Some(jit) = self.jit.as_mut() else {
            self.bus.dirty_pages.clear();
            return;
        };
        for page in self.bus.dirty_pages.drain(..) {
            if let Some(keys) = self.page_blocks.remove(&page) {
                for k in keys {
                    jit.remove(k);
                    if let Some(vp) = self.tlb_keys.remove(&k) {
                        self.tlb_blocks.remove(&vp);
                    }
                }
            }
        }
    }

    /// Un bloc du VR4300 ; rend ses instructions.
    fn exec_block(&mut self) -> u32 {
        self.forget_dirty_pages();
        let Some(f) = self.block() else { return 1 };
        self.blocks_run += 1;
        let n = if self.verify {
            self.run_verified(f)
        } else {
            // SAFETY : bloc traduit pour cette machine (processeur en tête, runtime dans `helpers`).
            unsafe { f(self as *mut N64 as *mut u8) }
        };
        self.forget_dirty_pages();
        n
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état pour autant d'instructions ; registres
    /// et écritures en RDRAM comparés. La suite part du résultat de l'interpréteur (la référence).
    fn run_verified(&mut self, f: BlockFn) -> u32 {
        let cpu0 = self.cpu.clone();
        let rd = std::mem::take(&mut self.bus.rdram);
        let bus0 = self.bus.clone();
        self.bus.rdram = rd;
        let start = self.cpu.pc as u32;
        self.bus.wlog = Some(Vec::new());
        let n = unsafe { f(self as *mut N64 as *mut u8) };
        let log_j = self.bus.wlog.take().unwrap_or_default();
        let cpu_j = self.cpu.clone();
        self.bus.undo_writes(&log_j);
        let rd = std::mem::take(&mut self.bus.rdram);
        self.bus = bus0;
        self.bus.rdram = rd;
        self.cpu = cpu0;
        self.bus.wlog = Some(Vec::new());
        for _ in 0..n {
            self.cpu.step(&mut self.bus);
        }
        let log_i = self.bus.wlog.take().unwrap_or_default();
        let (r, j) = (&self.cpu, &cpu_j);
        let mut diff = Vec::new();
        for i in 0..32 {
            if r.gpr[i] != j.gpr[i] {
                diff.push(format!("r{i} {:016X}≠{:016X}", r.gpr[i], j.gpr[i]));
            }
            if r.fpr[i] != j.fpr[i] {
                diff.push(format!("f{i}"));
            }
        }
        if r.hi != j.hi || r.lo != j.lo {
            diff.push("HI/LO".into());
        }
        if r.pc != j.pc || r.next_pc != j.next_pc || r.delay_slot != j.delay_slot {
            diff.push(format!("PC {:08X}/{:08X}/{}≠{:08X}/{:08X}/{}", r.pc as u32, r.next_pc as u32, r.delay_slot, j.pc as u32, j.next_pc as u32, j.delay_slot));
        }
        if r.fcr31 != j.fcr31 || r.cop0[12] != j.cop0[12] || r.cop0[13] != j.cop0[13] || r.cop0[14] != j.cop0[14] {
            diff.push("FCR31/COP0".into());
        }
        let nl = |l: &[(u32, u8, u64, u64)]| l.iter().map(|w| (w.0, w.1, w.3)).collect::<Vec<_>>();
        if nl(&log_i) != nl(&log_j) {
            diff.push(format!("écritures {}≠{}", log_i.len(), log_j.len()));
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("bloc {start:08X} ({n} instructions) : {}", diff.join(", ")));
            }
        }
        n
    }

    fn run_cpu(&mut self, cycles: u64) {
        let end = self.cpu.cycles + cycles;
        let trace = self.dbg_hist;
        while self.cpu.cycles < end {
            let mi = self.bus.mi_pending();
            self.cpu.set_ip(2, mi);
            if self.cpu.check_interrupts() && self.dbg_int {
                eprintln!("interruption : MI {:02X} masque {:02X} cause {:08X} status {:08X}", self.bus.mi_intr, self.bus.mi_mask, self.cpu.cop0[13] as u32, self.cpu.cop0[12] as u32);
            }
            if trace && !(0x8024_2E40..0x8024_2E80).contains(&(self.cpu.pc as u32)) {
                let pc = self.cpu.pc as u32;
                let op = self.cpu.translate_quiet(pc, false).map(|p| vr4300::Bus::read32(&mut self.bus, p)).unwrap_or(0);
                self.history.push((pc, op, self.cpu.gpr[31] as u32, self.cpu.gpr[4] as u32));
                if self.history.len() > 400 {
                    self.history.remove(0);
                }
                let zeros = false;
                if zeros && !self.dumped {
                    self.dumped = true;
                    for (p, o, ra, k0) in &self.history {
                        eprintln!("{p:08X} {o:08X}  ra {ra:08X} k0 {k0:08X}");
                    }
                }
            }
            if let Some(watch) = self.dbg_watch {
                if self.cpu.pc as u32 == watch {
                    eprintln!("[{}] appel {watch:08X} depuis {:08X} a0 {:08X} a1 {:08X} a2 {:08X}", self.frames, self.cpu.gpr[31] as u32, self.cpu.gpr[4] as u32, self.cpu.gpr[5] as u32, self.cpu.gpr[6] as u32);
                }
            }
            let c = if self.jit.is_some() {
                self.exec_block()
            } else {
                self.cpu.step(&mut self.bus)
            };
            self.instructions += c as u64;
            self.cpu.tick(c);
            if self.bus.sp_started {
                self.run_rsp();
            }
            if self.bus.dp_pending {
                self.run_rdp();
            }
        }
    }

    fn fps(&self) -> f64 {
        if self.bus.pal {
            50.0
        } else {
            60.0
        }
    }

    /// Fréquence du son choisie par le jeu.
    fn ai_rate(&self) -> f64 {
        let clock = if self.bus.pal { 49_656_530.0 } else { 48_681_812.0 };
        if self.bus.ai_dacrate == 0 {
            44_100.0
        } else {
            clock / (self.bus.ai_dacrate as f64 + 1.0)
        }
    }

    /// Son d'une ligne : lecture des tampons AI à leur fréquence, rééchantillonnés à 44,1 kHz.
    fn run_audio(&mut self, seconds: f64) {
        let out_n = (seconds * 44_100.0) as usize + if self.audio.len() % 2 == 0 { 0 } else { 0 };
        let step = self.ai_rate() / 44_100.0;
        for _ in 0..out_n {
            let Some(&(addr, len)) = self.bus.ai_fifo.first() else {
                self.audio.push(0);
                self.audio.push(0);
                continue;
            };
            let frames = (len / 4) as f64;
            let i = self.ai_pos as u32;
            let a = (addr + i * 4) as usize & (bus::RDRAM_SIZE - 1);
            let l = i16::from_be_bytes([self.bus.rdram[a], self.bus.rdram[(a + 1) & (bus::RDRAM_SIZE - 1)]]);
            let r = i16::from_be_bytes([self.bus.rdram[(a + 2) & (bus::RDRAM_SIZE - 1)], self.bus.rdram[(a + 3) & (bus::RDRAM_SIZE - 1)]]);
            self.audio.push(l);
            self.audio.push(r);
            self.ai_pos += step;
            if self.ai_pos >= frames {
                self.ai_pos -= frames;
                self.bus.ai_fifo.remove(0);
                if !self.bus.ai_fifo.is_empty() {
                    self.bus.raise(bus::MI_AI);
                } else {
                    self.ai_pos = 0.0;
                }
            }
        }
    }

    /// Image de la RDRAM désignée par le VI (16 ou 32 bits par pixel).
    fn scan_out(&mut self) {
        let vi = &self.bus.vi;
        let ctrl = vi[0];
        let origin = vi[1] & 0x00FF_FFFF;
        let fb_w = (vi[2] & 0xFFF).max(1);
        let h_start = (vi[9] >> 16) & 0x3FF;
        let h_end = vi[9] & 0x3FF;
        let v_start = (vi[10] >> 16) & 0x3FF;
        let v_end = vi[10] & 0x3FF;
        let x_scale = (vi[12] & 0xFFF).max(1);
        let y_scale = (vi[13] & 0xFFF).max(1);
        let w = (((h_end.saturating_sub(h_start)) * x_scale) >> 10).clamp(1, 640);
        let h = ((((v_end.saturating_sub(v_start)) >> 1) * y_scale) >> 10).clamp(1, 480);
        if ctrl & 3 < 2 || origin == 0 {
            self.width = 320;
            self.height = 240;
            self.frame.clear();
            self.frame.resize(320 * 240, 0xFF00_0000);
            return;
        }
        self.width = w;
        self.height = h;
        self.frame.clear();
        self.frame.reserve((w * h) as usize);
        let bpp32 = ctrl & 3 == 3;
        for y in 0..h {
            for x in 0..w {
                let i = y * fb_w + x;
                let px = if bpp32 {
                    let a = (origin + i * 4) as usize & (bus::RDRAM_SIZE - 1);
                    let (r, g, b) = (self.bus.rdram[a], self.bus.rdram[(a + 1) & (bus::RDRAM_SIZE - 1)], self.bus.rdram[(a + 2) & (bus::RDRAM_SIZE - 1)]);
                    0xFF00_0000 | (b as u32) << 16 | (g as u32) << 8 | r as u32
                } else {
                    let a = (origin + i * 2) as usize & (bus::RDRAM_SIZE - 1);
                    let c = u16::from_be_bytes([self.bus.rdram[a], self.bus.rdram[(a + 1) & (bus::RDRAM_SIZE - 1)]]) as u32;
                    let (r, g, b) = ((c >> 11) & 31, (c >> 6) & 31, (c >> 1) & 31);
                    let e = |v: u32| (v << 3) | (v >> 2);
                    0xFF00_0000 | e(b) << 16 | e(g) << 8 | e(r)
                };
                self.frame.push(px);
            }
        }
    }
}

impl Machine for N64 {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: self.width, height: self.height, fps: self.fps(), sample_rate: 44_100 }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.buttons = buttons & 0x3FFF;
        // Stick analogique : directions de la croix en attendant le stick de l'application.
        let axis = |neg: u32, pos: u32| -> i8 {
            if buttons & pos != 0 {
                80
            } else if buttons & neg != 0 {
                -80
            } else {
                0
            }
        };
        self.bus.stick = (axis(1 << 16, 1 << 17), axis(1 << 19, 1 << 18));
        let halflines = (self.bus.vi[6] & 0x3FF).max(if self.bus.pal { 625 } else { 525 });
        let lines = (halflines + 1) / 2;
        let per_line = CPU_HZ / self.fps() / lines as f64;
        for line in 0..lines {
            self.bus.vi_line = line;
            if (line << 1) == (self.bus.vi[3] & 0x3FE) {
                self.bus.raise(bus::MI_VI);
            }
            self.run_cpu(per_line as u64);
            self.run_audio(1.0 / self.fps() / lines as f64);
        }
        self.scan_out();
        self.frames += 1;
        if std::env::var("N64_DUMP_FRAME").ok().and_then(|v| v.parse::<u64>().ok()) == Some(self.frames) {
            for (p, o, ra, k0) in &self.history {
                eprintln!("{p:08X} {o:08X}  ra {ra:08X} a0 {k0:08X}");
            }
        }
    }

    fn frame(&self) -> &[u32] {
        &self.frame
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        let mut v = self.bus.eeprom.clone();
        v.extend_from_slice(&self.bus.sram);
        Some(v)
    }

    fn load_ram(&mut self, data: &[u8]) {
        let e = data.len().min(self.bus.eeprom.len());
        self.bus.eeprom[..e].copy_from_slice(&data[..e]);
        if data.len() > 2048 {
            let s = (data.len() - 2048).min(self.bus.sram.len());
            self.bus.sram[..s].copy_from_slice(&data[2048..2048 + s]);
        }
    }

    fn precompile(&mut self) -> usize {
        0
    }

    fn set_verify(&mut self, on: bool) {
        self.verify = on;
    }

    fn verify_report(&self) -> Vec<String> {
        self.verify_log.clone()
    }

    fn flush(&mut self) {
        if self.bus.save_dirty {
            if let (Some(p), Some(d)) = (self.save_path(), self.save_ram()) {
                if std::fs::write(&p, &d).is_ok() {
                    self.bus.save_dirty = false;
                }
            }
        }
    }

    fn stats(&self) -> String {
        format!(
            "VI {:08X?}
{} ({}, CIC {}) : {} instructions, {} blocs{}, {} tâches du RSP ({} instructions), {} commandes du RDP ; PC {:08X}, VI origine {:06X} largeur {} ctrl {:X}, MI {:02X}/{:02X}",
            self.bus.vi,
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.cic,
            self.instructions,
            self.blocks_run,
            if self.verify { format!(" ({} différences avec l'interpréteur)", self.mismatches) } else { String::new() },
            self.rsp_tasks,
            self.rsp_instructions,
            self.rdp_commands,
            self.cpu.pc as u32,
            self.bus.vi[1],
            self.bus.vi[2],
            self.bus.vi[0],
            self.bus.mi_intr,
            self.bus.mi_mask
        )
    }
}
