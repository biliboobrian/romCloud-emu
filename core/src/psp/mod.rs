//! Sony PSP : Allegrex et VFPU recompilés, noyau simulé (HLE), GE.
//!
//! - `cpu`, `vfpu` : état, interpréteur de référence et routines partagées ; `recomp`, `engine` : traduction ;
//! - `loader` : ELF, PRX et PBP ; `disc` : images ISO et CSO lues depuis le disque ;
//! - `hle` : noyau et bibliothèques ; `ge` : listes d'affichage et dessin.
//!
//! Les exécutables chiffrés (~PSP) ne sont pas gérés : seuls les programmes en clair sont acceptés.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use crate::system::{Machine, SystemInfo};

mod ahead;
pub mod cpu;
pub mod disc;
pub mod engine;
pub mod ge;
pub mod gpu;
pub mod hle;
pub mod loader;
pub mod raster;
pub mod recomp;
pub mod vfpu;

use cpu::*;
use engine::Engine;
use hle::thread::Thread;
use hle::Obj;

/// Codes internes des appels système (au-dessus des fonctions importées).
pub const SYS_ICACHE: u32 = 0xF_FF00;
pub const SYS_RET_INTR: u32 = 0xF_FF01;
pub const SYS_RET_CB: u32 = 0xF_FF02;
pub const SYS_THREAD_EXIT: u32 = 0xF_FF03;
pub const SYS_IDLE: u32 = 0xF_FF04;

/// Petits programmes du noyau (retours d'appels) et piles d'interruption.
pub const STUB_BASE: u32 = 0x0800_0100;
pub const RET_INTR: u32 = STUB_BASE;
pub const RET_CB: u32 = STUB_BASE + 16;
pub const RET_THREAD: u32 = STUB_BASE + 32;
pub const INTR_STACK: u32 = 0x0804_0000;

pub const USER_BASE: u32 = 0x0880_0000;
pub const FRAME_US: f64 = 1_001_000.0 / 60.0;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Ev {
    Vblank,
    Wake(u32, u64),
    Alarm(u32, u64),
    VTimer(u32, u64),
    Audio,
    GeDone(u32, u64),
    GeSignal(u32, u64),
    Io(u32, u64),
    Resume,
    Umd,
    Mpeg(u32),
}

pub struct Psp {
    pub e: Engine,
    pub mem: Mem,
    _ram: Vec<u8>,
    _vram: Vec<u8>,
    _scratch: Vec<u8>,
    /// Temps en cycles du processeur.
    pub cycles: u64,
    /// Fréquence en MHz, et origine du temps en microsecondes.
    pub mhz: u64,
    pub us_base: u64,
    pub cyc_base: u64,
    pub events: BinaryHeap<Reverse<(u64, u64, Ev)>>,
    pub seq: u64,
    pub stop: bool,
    pub output: Vec<u8>,
    pub log_unknown: bool,

    // Noyau
    pub objs: HashMap<u32, Obj>,
    pub next_uid: u32,
    pub cur: u32,
    pub ready: Vec<VecDeque<u32>>,
    pub resched: bool,
    pub intr_enabled: bool,
    pub dispatch: bool,
    pub in_intr: Option<hle::IntrFrame>,
    pub intr_queue: VecDeque<hle::IntrCall>,
    pub imports: Vec<hle::Import>,
    pub import_index: HashMap<(String, u32), u32>,
    pub table: HashMap<u32, (&'static str, hle::F)>,
    pub exports: HashMap<(String, u32), u32>,
    pub warned: HashMap<String, u32>,
    pub k: hle::State,
    pub ge: ge::Ge,

    // Sortie
    pub frame: Vec<u32>,
    pub audio: Vec<i16>,
    pub buttons: u32,
    pub frames: u64,
    pub vblanks: u64,
    pub last_vblank: u64,
    pub dir: Option<PathBuf>,
    pub title: String,
    pub debug: bool,
    pub ge_time: f64,
    pub fatal: Option<String>,
}

impl Psp {
    pub fn empty(dir: Option<&Path>) -> Result<Box<Psp>, String> {
        let size = 0x0200_0000u32;
        let mut ram = vec![0u8; size as usize + 64];
        let mut vram = vec![0u8; VRAM_SIZE as usize + 64];
        let mut scratch = vec![0u8; SCRATCH_SIZE as usize + 64];
        let mem = Mem { ram: ram.as_mut_ptr(), vram: vram.as_mut_ptr(), scratch: scratch.as_mut_ptr(), ram_size: size, pad: 0, watch: std::ptr::null() };
        let mut e = Engine::new(mem, dir)?;
        // SAFETY : `e` est le premier champ de la machine, donc détruit avant la mémoire.
        unsafe { e.start_ahead() };
        let mut p = Box::new(Psp {
            e,
            mem,
            _ram: ram,
            _vram: vram,
            _scratch: scratch,
            cycles: 0,
            mhz: 222,
            us_base: 0,
            cyc_base: 0,
            events: BinaryHeap::new(),
            seq: 1,
            stop: false,
            output: Vec::new(),
            log_unknown: true,
            objs: HashMap::new(),
            next_uid: 0x0420_0001,
            cur: 0,
            ready: vec![VecDeque::new(); 128],
            resched: false,
            intr_enabled: true,
            dispatch: true,
            in_intr: None,
            intr_queue: VecDeque::new(),
            imports: Vec::new(),
            import_index: HashMap::new(),
            table: HashMap::new(),
            exports: HashMap::new(),
            warned: HashMap::new(),
            k: hle::State::new(),
            ge: ge::Ge::new(mem),
            frame: vec![0xFF00_0000; 480 * 272],
            audio: Vec::new(),
            buttons: 0,
            frames: 0,
            vblanks: 0,
            last_vblank: 0,
            dir: dir.map(Path::to_path_buf),
            title: String::new(),
            debug: std::env::var("PSP_LOG").is_ok(),
            ge_time: 0.0,
            fatal: None,
        });
        for (i, code) in [SYS_RET_INTR, SYS_RET_CB, SYS_THREAD_EXIT].into_iter().enumerate() {
            p.mem.w32(STUB_BASE + 16 * i as u32, 0x0000_000C | code << 6);
        }
        if !cfg!(test) && std::env::var("PSP_GPU").as_deref() != Ok("0") {
            if let Err(e) = p.enable_gpu(&gpu::Opts::from_env()) {
                gpu::log(&format!("[psp] dessin logiciel : {e}"));
            }
        }
        p.table = hle::build_table();
        p.hle_init();
        p.schedule_us(FRAME_US as u64, Ev::Vblank);
        p.schedule_us(1451, Ev::Audio);
        Ok(p)
    }

    /// Dessin du GE sur le processeur graphique (Err : aucun utilisable, le dessin logiciel reste).
    pub fn enable_gpu(&mut self, o: &gpu::Opts) -> Result<(), String> {
        let g = gpu::Gpu::new(self.ge.mem, self.dir.as_deref(), o)?;
        gpu::log(&format!("[psp] dessin sur le processeur graphique : {}", g.name));
        // Le programme et le noyau passent par la surveillance de la mémoire vidéo ; le GE garde l'accès direct.
        self.mem.watch = g.watch_ptr();
        self.e.cpu.mem.watch = g.watch_ptr();
        self.ge.r.virt = true;
        self.ge.gpu = Some(g);
        Ok(())
    }

    /// Jeu ou programme à partir d'un fichier : ISO, CSO, PBP, ELF ou PRX (lu depuis le disque au besoin).
    pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<Psp>, String> {
        let mut p = Psp::empty(dir)?;
        p.boot(path)?;
        // Premier lancement du jeu : tout son programme est traduit sans attendre qu'il s'en serve.
        if p.e.blocks() < 1000 {
            if let Some(a) = &p.e.ahead {
                a.kick(p.e.cpu.s.pc);
            }
        }
        Ok(p)
    }

    /// Programme donné en mémoire : posé dans le dossier du jeu, d'où il est lu.
    pub fn open_rom(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Psp>, String> {
        let d = dir.map(Path::to_path_buf).unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        let f = d.join("programme.bin");
        std::fs::write(&f, rom).map_err(|e| e.to_string())?;
        Psp::open_path(&f, dir)
    }

    // --- Temps ---

    pub fn now_us(&self) -> u64 {
        self.us_base + (self.cycles - self.cyc_base) / self.mhz
    }
    pub fn set_mhz(&mut self, mhz: u64) {
        // Les événements gardent leur date en microsecondes.
        let us = self.now_us();
        let old: Vec<_> = self.events.drain().collect();
        let (ub, cb, m) = (self.us_base, self.cyc_base, self.mhz);
        self.us_base = us;
        self.cyc_base = self.cycles;
        self.mhz = mhz;
        for Reverse((t, s, e)) in old {
            let tu = ub + t.saturating_sub(cb) / m;
            let t = self.cycles + tu.saturating_sub(us) * mhz;
            self.events.push(Reverse((t, s, e)));
        }
    }
    pub fn us(&self, us: u64) -> u64 {
        us * self.mhz
    }
    pub fn schedule_us(&mut self, us: u64, ev: Ev) -> u64 {
        let t = self.cycles + us * self.mhz;
        self.schedule_at(t, ev);
        t
    }
    pub fn schedule_at(&mut self, t: u64, ev: Ev) {
        self.seq += 1;
        self.events.push(Reverse((t, self.seq, ev)));
    }
    /// Temps passé par le noyau dans un appel.
    pub fn eat(&mut self, cycles: u64) {
        self.cycles += cycles;
    }
    pub fn eat_us(&mut self, us: u64) {
        self.cycles += us * self.mhz;
    }

    // --- Exécution ---

    /// Exécute jusqu'à la prochaine image (retour de trame) ou l'arrêt du programme.
    pub fn run_to_vblank(&mut self) {
        let target = self.vblanks + 1;
        set_fp_mode(FP_JIT);
        let mut guard = 0u64;
        while self.vblanks < target && !self.stop && self.fatal.is_none() {
            self.slice();
            guard += 1;
            if guard > 5_000_000 {
                self.fatal = Some("boucle sans avance du temps".into());
            }
        }
        set_fp_mode(0);
    }

    /// Une tranche : événements échus, choix du fil, code traduit jusqu'au prochain événement.
    pub fn slice(&mut self) {
        while let Some(&Reverse((t, _, ev))) = self.events.peek() {
            if t > self.cycles {
                break;
            }
            self.events.pop();
            self.fire(ev, t);
        }
        if self.in_intr.is_none() && self.intr_enabled && !self.intr_queue.is_empty() {
            self.start_intr();
        }
        if self.in_intr.is_none() {
            self.schedule_threads();
        }
        if self.stop {
            return;
        }
        let next = self.events.peek().map(|r| r.0 .0).unwrap_or(self.cycles + 100_000);
        if self.in_intr.is_none() && self.cur == 0 {
            // Personne à exécuter : le temps saute au prochain événement.
            self.cycles = self.cycles.max(next);
            return;
        }
        let n = (next.saturating_sub(self.cycles)).clamp(1, 2_000_000) as i32;
        self.e.cpu.left = n;
        self.e.cpu.event = 0;
        // mfic, mtic : même autorisation des interruptions que les fonctions du noyau.
        self.e.cpu.ic = self.intr_enabled as u32;
        self.e.cpu.cmp = None;
        let r = self.e.run();
        self.intr_enabled = self.e.cpu.ic & 1 != 0;
        if let Err(m) = r {
            self.fatal = Some(m);
            return;
        }
        self.cycles += (n - self.e.cpu.left).max(1) as u64;
        match self.e.cpu.event {
            0 => {}
            EV_SYSCALL => {
                self.e.cpu.event = 0;
                let code = self.e.cpu.code;
                self.syscall(code);
            }
            EV_BREAK => {
                self.e.cpu.event = 0;
                let pc = self.e.cpu.s.pc;
                self.warn(&format!("break {:x} vers {pc:08x}", self.e.cpu.code));
            }
            _ => {
                let s = &self.e.cpu.s;
                self.fatal = Some(format!("exécution hors de la mémoire : pc {:08x} ra {:08x} sp {:08x} fil {}", s.pc, s.r[31], s.r[29], self.thread_name(self.cur)));
                // Le fil fautif s'arrête ; les autres continuent.
                if self.cur != 0 && self.in_intr.is_none() {
                    self.fatal = None;
                    let m = format!("fil {} arrêté : pc {:08x} ra {:08x}", self.thread_name(self.cur), self.e.cpu.s.pc, self.e.cpu.s.r[31]);
                    self.warn(&m);
                    self.exit_thread(0x8002_0053, false);
                }
            }
        }
    }

    pub fn warn(&mut self, m: &str) {
        let n = self.warned.entry(m.to_string()).or_insert(0);
        *n += 1;
        if *n == 1 && self.log_unknown {
            eprintln!("[psp] {m}");
        }
    }

    fn fire(&mut self, ev: Ev, t: u64) {
        match ev {
            Ev::Vblank => {
                let next = t + (FRAME_US * self.mhz as f64) as u64;
                self.schedule_at(next, Ev::Vblank);
                // L'interruption rompt la paire LL/SC.
                self.e.cpu.s.ll = 0;
                self.vblank();
            }
            Ev::Wake(th, seq) => self.wake_timeout(th, seq),
            Ev::Alarm(id, gen) => self.alarm_fire(id, gen),
            Ev::VTimer(id, gen) => self.vtimer_fire(id, gen),
            Ev::Audio => {
                self.schedule_at(t + (64.0 / 44100.0 * 1e6 * self.mhz as f64) as u64, Ev::Audio);
                self.audio_tick();
            }
            Ev::GeDone(id, gen) => self.ge_done(id, gen),
            Ev::GeSignal(id, gen) => self.ge_signal_event(id, gen),
            Ev::Io(fd, gen) => self.io_done(fd, gen),
            Ev::Resume => {}
            Ev::Umd => self.umd_event(),
            Ev::Mpeg(id) => self.mpeg_event(id),
        }
    }

    fn vblank(&mut self) {
        self.vblanks += 1;
        self.last_vblank = self.cycles;
        self.display_vblank();
        self.queue_subintr(30);
    }

    pub fn thread(&self, id: u32) -> Option<&Thread> {
        match self.objs.get(&id) {
            Some(Obj::Thread(t)) => Some(t),
            _ => None,
        }
    }
    pub fn thread_mut(&mut self, id: u32) -> Option<&mut Thread> {
        match self.objs.get_mut(&id) {
            Some(Obj::Thread(t)) => Some(t),
            _ => None,
        }
    }
    pub fn thread_name(&self, id: u32) -> String {
        self.thread(id).map(|t| t.name.clone()).unwrap_or_default()
    }
}

impl Machine for Psp {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 480, height: 272, fps: 60.0 / 1.001, sample_rate: 44100 }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.buttons = buttons;
        if self.stop || self.fatal.is_some() {
            if let Some(m) = self.fatal.take() {
                eprintln!("[psp] arrêt : {m}");
                self.stop = true;
            }
            return;
        }
        self.run_to_vblank();
        self.frames += 1;
        self.present();
        self.e.save_maybe();
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        None
    }
    fn load_ram(&mut self, _data: &[u8]) {}
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.e.save_cache();
        if let Some(g) = self.ge.gpu.as_mut() {
            g.save();
        }
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = self.ge.gpu.as_mut() {
            g.set_scale(k);
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.ge.gpu.as_mut().map(|g| g.view())
    }
    fn stats(&self) -> String {
        format!(
            "{} : {} régions ({} traduites, {} instructions, {:.2} s, d'avance {:?}), GE {:.2} s (pixels {:.2} s, {} vidages, {} Mpixels, {} primitives, {} sommets, {} textures), {} images affichées{}{}",
            self.title,
            self.e.blocks(),
            self.e.compiled,
            self.e.translated,
            self.e.compile_time,
            self.e.ahead.as_ref().map(|a| a.stats),
            self.ge_time,
            self.ge.r.time,
            self.ge.r.flushes,
            self.ge.r.drawn / 1_000_000,
            self.ge.prims,
            self.ge.verts,
            self.ge.tex.decoded,
            self.k.display.flips,
            match &self.ge.gpu {
                Some(g) => format!(" ; {}", g.stats_line()),
                None => String::new(),
            },
            if self.e.verify { format!(", vérification {} blocs, {} différents", self.e.checked, self.e.mismatches) } else { String::new() }
        )
    }
    fn set_verify(&mut self, on: bool) {
        if on {
            self.e.set_verify(true);
        }
    }
    fn verify_report(&self) -> Vec<String> {
        self.e.report.clone()
    }
}
