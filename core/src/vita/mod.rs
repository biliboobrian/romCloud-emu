//! PlayStation Vita : ARMv7 recompilé (`crate::arm7`), noyau simulé, GXM (programmes USSE traduits).
//!
//! - `loader` : ELF et SELF en clair ; `fs` : VPK et dossiers ;
//! - `hle` : noyau et bibliothèques ; `gxm` : graphismes ; `usse` : programmes de la carte ; `raster`, `tex` : dessin
//!   logiciel ; `gpu` : dessin sur le processeur graphique (VITA_GPU=0 : dessin logiciel).
//!
//! Les fichiers chiffrés (PKG, SELF du commerce, PUP) ne sont pas gérés : aucune clé, aucun déchiffrement.
//!
//! Boutons : 0 Select, 1 Start, 2 haut, 3 droite, 4 bas, 5 gauche, 6 L, 7 R, 8 triangle, 9 rond, 10 croix,
//! 11 carré. Bit 12 : écran touché, en bits 13-22 (X, 0-1023 sur la largeur) et 23-31 (Y, 0-511 sur la hauteur).
//! Sans toucher : stick gauche X en 13-17 et Y en 18-22 (signés, -16 à 15), droit X en 23-26 et Y en 27-30
//! (signés, -8 à 7).
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::path::Path;

use crate::arm7::engine::Engine;
use crate::arm7::{Mem, EV_BKPT, EV_NONE, EV_SVC, SLACK};
use crate::system::{Machine, SystemInfo};

pub mod fs;
pub mod gpu;
pub mod gxm;
pub mod gxp;
pub mod hle;
pub mod loader;
pub mod raster;
pub mod tex;
#[cfg(test)]
mod tests;
pub mod usse;

use hle::thread::{State, Thread};
use hle::Obj;

pub const BASE: u32 = 0x8000_0000;
pub const SIZE: u32 = 0x2000_0000;
/// Petits programmes du noyau.
pub const STUBS: u32 = BASE + 0x1000;
pub const MAIN_BASE: u32 = 0x8100_0000;
pub const PHY_BASE: u32 = 0x9600_0000;
pub const CDRAM_BASE: u32 = 0x9800_0000;
/// Cycles par microseconde.
pub const MHZ: u64 = 444;
/// Image : 59,94 par seconde.
pub const FRAME: u64 = 444_000_000 * 1001 / 60000;
/// Tranche de temps d'un cœur.
const QUANTUM: u64 = 8000;
pub const CORES: usize = 3;

// Appels internes (numéros de SVC sous 0x100).
pub const SYS_EXIT: u32 = 1;
pub const SYS_RET: u32 = 2;
pub const SYS_DQ_NEXT: u32 = 3;
pub const SYS_DQ_DONE: u32 = 4;
pub const IMPORTS: u32 = 0x100;
pub const RET_EXIT: u32 = STUBS;
pub const RET_CALL: u32 = STUBS + 8;
pub const DQ_LOOP: u32 = STUBS + 16;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Ev {
    Vblank,
    Wake(u32, u64),
    Audio(u32),
    Timer(u32, u64),
}

pub struct Import {
    pub lib: String,
    pub lib_nid: u32,
    pub nid: u32,
    pub name: String,
    pub f: Option<hle::F>,
    pub calls: u64,
    pub stub: u32,
}

pub struct Module {
    pub id: u32,
    pub info: loader::Info,
    pub segs: Vec<(u32, u32, u32)>,
    pub blocks: Vec<u32>,
    pub path: String,
    pub started: bool,
}

pub struct Vita {
    pub e: Engine,
    pub mem: Mem,
    _ram: Vec<u8>,
    pub cycles: u64,
    /// Avance du fil courant dans sa tranche.
    pub slice: u64,
    events: BinaryHeap<Reverse<(u64, u64, Ev)>>,
    seq: u64,
    pub objs: BTreeMap<u32, Obj>,
    next_uid: u32,
    pub cur: u32,
    /// Un fil vient de devenir prêt : fin de la tranche.
    pub resched: bool,
    /// L'appel en cours a mis le fil en attente : r0 sera posé au réveil.
    pub blocked: bool,
    pub ready_seq: u64,
    pub imports: Vec<Import>,
    import_index: HashMap<u32, u32>,
    pub names: HashMap<u32, &'static str>,
    pub table: HashMap<&'static str, hle::F>,
    pub modules: Vec<Module>,
    pub main: hle::memory::Heap,
    pub phy: hle::memory::Heap,
    pub cdram: hle::memory::Heap,
    pub fs: fs::Fs,
    pub k: hle::Kernel,
    pub gxm: gxm::Gxm,
    warned: HashMap<String, u32>,
    pub stop: bool,
    pub fatal: Option<String>,
    pub output: Vec<u8>,
    pub frame: Vec<u32>,
    pub audio: Vec<i16>,
    pub buttons: u32,
    pub vblanks: u64,
    pub title: String,
    pub trace: bool,
    pub quiet: bool,
}

impl Vita {
    pub fn empty(dir: Option<&Path>) -> Result<Box<Vita>, String> {
        let mut ram = vec![0u8; SIZE as usize + SLACK];
        let mem = Mem { ram: ram.as_mut_ptr(), base: BASE, size: SIZE };
        let e = Engine::new(mem, dir)?;
        let mut v = Box::new(Vita {
            e,
            mem,
            _ram: ram,
            cycles: 0,
            slice: 0,
            events: BinaryHeap::new(),
            seq: 1,
            objs: BTreeMap::new(),
            next_uid: 0x4001_0001,
            cur: 0,
            resched: false,
            blocked: false,
            ready_seq: 1,
            imports: Vec::new(),
            import_index: HashMap::new(),
            names: hle::names(),
            table: hle::table(),
            modules: Vec::new(),
            main: hle::memory::Heap::new(MAIN_BASE, PHY_BASE - MAIN_BASE),
            phy: hle::memory::Heap::new(PHY_BASE, 0x01A0_0000),
            cdram: hle::memory::Heap::new(CDRAM_BASE, BASE.wrapping_add(SIZE) - CDRAM_BASE),
            fs: fs::Fs::new(dir),
            k: hle::Kernel::new(),
            gxm: gxm::Gxm::new(dir)?,
            warned: HashMap::new(),
            stop: false,
            fatal: None,
            output: Vec::new(),
            frame: vec![0xFF00_0000; 960 * 544],
            audio: Vec::new(),
            buttons: 0,
            vblanks: 0,
            title: String::new(),
            trace: std::env::var("VITA_LOG").is_ok(),
            quiet: false,
        });
        // svc SYS_EXIT ; svc SYS_RET ; boucle du fil d'affichage : svc suivant, blx r1, svc fini, b boucle.
        for (i, w) in [0xEF00_0000 | SYS_EXIT, 0xEAFF_FFFE, 0xEF00_0000 | SYS_RET, 0xEAFF_FFFE, 0xEF00_0000 | SYS_DQ_NEXT, 0xE12F_FF31, 0xEF00_0000 | SYS_DQ_DONE, 0xEAFF_FFFB].into_iter().enumerate() {
            v.mem.w32(STUBS + 4 * i as u32, w);
        }
        if !cfg!(test) && std::env::var("VITA_GPU").as_deref() != Ok("0") {
            match gpu::Gpu::new(mem, dir, &gpu::Opts::from_env()) {
                Ok(g) => {
                    gpu::log(&format!("[vita] dessin sur le processeur graphique : {}", g.name));
                    v.gxm.gpu = Some(g);
                }
                Err(e) => gpu::log(&format!("[vita] dessin logiciel : {e}")),
            }
        }
        v.schedule(FRAME, Ev::Vblank);
        Ok(v)
    }

    /// Application : VPK, dossier, eboot.bin, ELF ou SELF en clair.
    pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<Vita>, String> {
        let mut v = Vita::empty(dir)?;
        let exe = v.fs.open_app(path)?;
        if let Some(s) = v.fs.app_file("sce_sys/param.sfo") {
            let s = fs::sfo(&s);
            v.title = s.get("TITLE").or(s.get("STITLE")).cloned().unwrap_or_default();
            if let Some(t) = s.get("TITLE_ID").filter(|t| !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')) {
                v.fs.title_id = t.clone();
            }
        }
        if v.title.is_empty() {
            v.title = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        }
        v.boot(&exe)?;
        let text = v.modules.first().and_then(|m| m.segs.first()).map_or(0..0, |s| s.0..s.0 + s.1);
        // SAFETY : `e` est le premier champ de la machine, donc détruit avant la mémoire.
        unsafe { v.e.start_ahead(text) };
        Ok(v)
    }

    pub fn open_rom(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Vita>, String> {
        if let Some(m) = loader::refuse(&rom) {
            return Err(m.into());
        }
        let d = dir.map(Path::to_path_buf).unwrap_or_else(|| std::env::temp_dir().join(format!("romcloud-vita-rom-{}", std::process::id())));
        std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
        let f = d.join(if rom.starts_with(b"PK") { "programme.vpk" } else { "programme.velf" });
        std::fs::write(&f, rom).map_err(|e| e.to_string())?;
        Vita::open_path(&f, dir)
    }

    fn boot(&mut self, exe: &[u8]) -> Result<(), String> {
        let id = self.load_module(exe, "app0:eboot.bin")?;
        let m = self.modules.iter().find(|m| m.id == id).unwrap();
        let (entry, param) = (m.info.start, m.info.process_param);
        if entry == 0 {
            return Err("module sans point d'entrée".into());
        }
        // Paramètres du processus : pointeurs vers les valeurs.
        let rd = |v: &Vita, o: u32| {
            let p = if param != 0 { v.mem.r32(param + o) } else { 0 };
            if p != 0 { v.mem.r32(p) } else { 0 }
        };
        let (prio, stack) = (rd(self, 0x14), rd(self, 0x18));
        self.k.process_param = param;
        let t = self.create_thread("main", entry, if prio != 0 { prio } else { 0x1000_0100 }, stack.clamp(0x4_0000, 0x40_0000), 0);
        self.start_thread(t, &[]);
        if let Some(m) = self.modules.iter_mut().find(|m| m.id == id) {
            m.started = true;
        }
        Ok(())
    }

    // --- Modules ---

    pub fn load_module(&mut self, d: &[u8], path: &str) -> Result<u32, String> {
        let img = loader::parse(d)?;
        let mut bases = Vec::new();
        let mut segs = Vec::new();
        let mut blocks = Vec::new();
        let relocatable = img.kind == 0xFE04 || img.segs.iter().any(|s| s.kind == 0x6000_0000);
        for s in &img.segs {
            if s.kind != 1 || s.memsz == 0 {
                bases.push(0);
                continue;
            }
            let want = s.vaddr & !0xFFF;
            let size = (s.vaddr & 0xFFF) + s.memsz;
            let b = match self.main.alloc_at(want, size) {
                Some(b) => b,
                None if relocatable => self.main.alloc(size, s.align.clamp(0x1000, 0x10000)).ok_or("mémoire insuffisante pour le module")?,
                None => return Err(format!("segment à une adresse non libre ({:08x})", s.vaddr)),
            };
            blocks.push(b);
            let at = b + (s.vaddr & 0xFFF);
            self.mem.slice_mut(at, s.data.len() as u32).copy_from_slice(&s.data);
            bases.push(at);
            segs.push((at, s.memsz, s.flags));
        }
        for s in img.segs.iter().filter(|s| s.kind == 0x6000_0000) {
            loader::relocate(&self.mem, &s.data, &bases)?;
        }
        let (si, off) = match img.kind {
            0xFE04 | 0xFE18 => ((img.entry >> 30) as usize, img.entry & 0x3FFF_FFFF),
            // Adresse physique du premier segment : décalage de l'en-tête.
            _ => (0, img.entry.wrapping_sub(img.segs.first().map_or(0, |s| s.vaddr))),
        };
        let seg = *bases.get(si).filter(|&&b| b != 0).ok_or("en-tête de module introuvable")?;
        let addr = seg.wrapping_add(off);
        if !self.mem.ok(addr, 0x5C) || addr & 3 != 0 || self.mem.r16(addr + 2) != 0x0101 {
            return Err("en-tête de module illisible (ELF sans vita-elf-create ?)".into());
        }
        let info = loader::read_info(&self.mem, addr, seg);
        self.link(&info, &bases)?;
        let id = self.uid();
        if info.tls.2 != 0 {
            self.k.tls = info.tls;
        }
        self.modules.push(Module { id, info, segs, blocks, path: path.into(), started: false });
        self.e.invalidate();
        Ok(id)
    }

    fn link(&mut self, info: &loader::Info, bases: &[u32]) -> Result<(), String> {
        for l in &info.imports {
            for &(nid, stub) in &l.funcs {
                let i = self.import(l, nid, stub);
                self.mem.w32(stub, 0xEF00_0000 | (IMPORTS + i));
                self.mem.w32(stub + 4, 0xE12F_FF1E);
            }
            for &(nid, table) in &l.vars {
                let v = self.variable(l, nid);
                loader::link_var(&self.mem, table, v, bases)?;
            }
        }
        Ok(())
    }

    fn import(&mut self, l: &loader::Lib, nid: u32, stub: u32) -> u32 {
        if let Some(&i) = self.import_index.get(&nid) {
            if self.imports[i as usize].f.is_some() {
                return i;
            }
        }
        let name = self.names.get(&nid).copied().unwrap_or("");
        let f = self.table.get(name).copied();
        let i = self.imports.len() as u32;
        self.imports.push(Import { lib: l.name.clone(), lib_nid: l.nid, nid, name: if name.is_empty() { format!("{nid:08X}") } else { name.into() }, f, calls: 0, stub });
        self.import_index.insert(nid, i);
        i
    }

    fn variable(&mut self, l: &loader::Lib, nid: u32) -> u32 {
        for m in &self.modules {
            for x in m.info.exports.iter().filter(|x| x.nid == l.nid) {
                if let Some(v) = x.vars.iter().find(|v| v.0 == nid) {
                    return v.1;
                }
            }
        }
        if let Some(&a) = self.k.vars.get(&nid) {
            return a;
        }
        let a = self.kalloc(256);
        if self.names.get(&nid) == Some(&"__stack_chk_guard") {
            self.mem.w32(a, 0x5A17_C3E9);
        }
        self.k.vars.insert(nid, a);
        a
    }

    /// Fonction exportée par un module chargé.
    pub fn export(&self, lib: u32, nid: u32) -> Option<u32> {
        self.modules.iter().flat_map(|m| m.info.exports.iter()).filter(|l| l.nid == lib && l.flags & 0x8000 == 0).find_map(|l| l.funcs.iter().find(|f| f.0 == nid)).map(|f| f.1)
    }

    // --- Temps et objets ---

    pub fn uid(&mut self) -> u32 {
        let id = self.next_uid;
        self.next_uid += 2;
        id
    }
    pub fn add(&mut self, o: Obj) -> u32 {
        let id = self.uid();
        self.objs.insert(id, o);
        id
    }
    pub fn now(&self) -> u64 {
        self.cycles + self.slice
    }
    pub fn now_us(&self) -> u64 {
        self.now() / MHZ
    }
    pub fn schedule(&mut self, delay: u64, ev: Ev) {
        self.seq += 1;
        let t = self.now() + delay;
        self.events.push(Reverse((t, self.seq, ev)));
    }
    pub fn warn(&mut self, m: &str) {
        let n = self.warned.entry(m.to_string()).or_insert(0);
        *n += 1;
        if *n == 1 && !self.quiet {
            eprintln!("[vita] {m}");
        }
    }
    /// Mémoire du noyau, jamais rendue.
    pub fn kalloc(&mut self, size: u32) -> u32 {
        let size = (size + 15) & !15;
        if self.k.pool.1 < size {
            let n = size.max(0x10_0000);
            let Some(b) = self.main.alloc_high(n) else { return 0 };
            self.k.pool = (b, n);
        }
        let a = self.k.pool.0;
        self.k.pool.0 += size;
        self.k.pool.1 -= size;
        a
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
    /// Registres : arguments de l'appel en cours.
    pub fn a(&self, i: usize) -> u32 {
        let s = &self.e.cpu.s;
        if i < 4 { s.r[i] } else { self.mem.r32(s.r[13].wrapping_add(4 * (i as u32 - 4))) }
    }
    pub fn a64(&self, i: usize) -> u64 {
        self.a(i) as u64 | (self.a(i + 1) as u64) << 32
    }
    pub fn fa(&self, i: usize) -> f32 {
        f32::from_bits(self.e.cpu.s.s(i))
    }
    pub fn ret64(&mut self, v: u64) -> u32 {
        self.e.cpu.s.r[1] = (v >> 32) as u32;
        v as u32
    }

    // --- Exécution ---

    /// Une tranche : événements échus, puis un fil par cœur.
    pub fn run_slice(&mut self) {
        while let Some(&Reverse((t, _, ev))) = self.events.peek() {
            if t > self.cycles {
                break;
            }
            self.events.pop();
            self.fire(ev);
        }
        let next = self.events.peek().map_or(self.cycles + QUANTUM, |r| r.0 .0);
        let picks = self.pick();
        if picks.is_empty() {
            self.cycles = next.max(self.cycles + 1);
            return;
        }
        let mut quantum = (next.saturating_sub(self.cycles)).clamp(1, QUANTUM);
        let mut used = 0;
        for id in picks {
            if self.stop {
                break;
            }
            // Arrêté entre-temps par un fil d'un autre cœur.
            if self.thread(id).is_none_or(|t| t.state != State::Ready) {
                continue;
            }
            let n = self.run_thread(id, quantum);
            used = used.max(n);
            if self.resched {
                quantum = quantum.min(n.max(200));
            }
        }
        self.resched = false;
        self.cycles += used.max(1);
    }

    /// Fils à exécuter : au plus un par cœur, par priorité puis ancienneté.
    fn pick(&self) -> Vec<u32> {
        let mut ready: Vec<(i32, u64, u32, u32)> = self.objs.iter().filter_map(|(&id, o)| if let Obj::Thread(t) = o { (t.state == State::Ready).then_some((t.prio, t.seq, id, t.affinity)) } else { None }).collect();
        ready.sort_unstable();
        let mut out = Vec::new();
        let mut busy = [false; CORES];
        for (_, _, id, aff) in ready {
            if let Some(c) = (0..CORES).find(|&c| !busy[c] && aff >> c & 1 != 0) {
                busy[c] = true;
                out.push(id);
                if out.len() == CORES {
                    break;
                }
            }
        }
        out
    }

    fn run_thread(&mut self, id: u32, quantum: u64) -> u64 {
        self.cur = id;
        let t = self.thread_mut(id).unwrap();
        let regs = t.regs.clone();
        self.e.cpu.s = regs;
        self.e.cpu.ex_on = 0;
        self.resched = false;
        let mut used = 0u64;
        loop {
            let n = (quantum - used) as i32;
            self.e.cpu.left = n;
            self.e.cpu.event = EV_NONE;
            self.e.cpu.faulted = 0;
            self.slice = used;
            if let Err(m) = self.e.run() {
                self.fatal = Some(m);
                self.stop = true;
                break;
            }
            // Une faute vide le compteur : la tranche compte pour entière.
            used = (used + (n as i64 - self.e.cpu.left as i64).clamp(1, n as i64) as u64).min(quantum);
            self.slice = used;
            match self.e.cpu.event {
                EV_NONE => {}
                EV_SVC => {
                    let code = self.e.cpu.code;
                    self.svc(code);
                    // Coût d'un appel.
                    used = (used + 100).min(quantum);
                }
                ev => {
                    let s = &self.e.cpu.s;
                    let what = match ev {
                        EV_BKPT => "point d'arrêt",
                        crate::arm7::EV_UDF => "instruction non définie",
                        crate::arm7::EV_FAULT => "accès hors de la mémoire",
                        _ => "saut hors de la mémoire",
                    };
                    let m = format!("fil « {} » arrêté : {what} {:08x}, pc {:08x} lr {:08x} sp {:08x}", self.thread(id).map_or("?", |t| &t.name), self.e.cpu.code, s.r[15], s.r[14], s.r[13]);
                    self.warn(&m);
                    self.exit_thread(id, 0x8002_0000, false);
                }
            }
            let Some(t) = self.thread(id) else { break };
            if t.state != State::Ready || self.stop || used >= quantum || self.resched {
                break;
            }
        }
        self.slice = used;
        let s = self.e.cpu.s.clone();
        let seq = self.ready_seq;
        if let Some(t) = self.thread_mut(id) {
            if !t.regs_set {
                t.regs = s;
            }
            t.regs_set = false;
            t.run += used;
            // Tourniquet entre fils de même priorité.
            if used >= quantum {
                t.seq = seq;
            }
        }
        if used >= quantum {
            self.ready_seq += 1;
        }
        self.slice = 0;
        self.cur = 0;
        used
    }

    fn svc(&mut self, code: u32) {
        self.e.cpu.ex_on = 0;
        match code {
            SYS_EXIT => {
                let (id, st) = (self.cur, self.e.cpu.s.r[0]);
                return self.exit_thread(id, st, false);
            }
            SYS_RET => return self.end_call(),
            SYS_DQ_NEXT => return self.dq_next(),
            SYS_DQ_DONE => return self.dq_done(),
            _ => {}
        }
        let i = code.wrapping_sub(IMPORTS) as usize;
        let Some(imp) = self.imports.get_mut(i) else {
            return self.warn(&format!("svc {code:x} inconnu"));
        };
        imp.calls += 1;
        let Some(f) = imp.f else {
            let (lib, nid, name, stub) = (imp.lib_nid, imp.nid, format!("{}:{}", imp.lib, imp.name), imp.stub);
            // Exportée par un module du programme : le relais est refait, l'appel repris.
            if let Some(a) = self.export(lib, nid) {
                self.mem.w32(stub, 0xE51F_F004);
                self.mem.w32(stub + 4, a);
                self.e.invalidate();
                self.e.cpu.s.r[15] = a & !1 | a & 1;
                return;
            }
            let a: Vec<String> = (0..4).map(|k| format!("{:x}", self.e.cpu.s.r[k])).collect();
            self.warn(&format!("{name}({}) non géré, rend 0", a.join(", ")));
            self.e.cpu.s.r[0] = 0;
            return;
        };
        if self.trace {
            let n = self.imports[i].name.clone();
            let a: Vec<String> = (0..4).map(|k| format!("{:x}", self.e.cpu.s.r[k])).collect();
            let t = self.thread(self.cur).map_or(String::new(), |t| t.name.clone());
            eprintln!("[{:>9}] {t} : {n}({}) lr {:x}", self.now_us(), a.join(", "), self.e.cpu.s.r[14]);
        }
        self.blocked = false;
        let r = f(self);
        if !self.blocked {
            self.e.cpu.s.r[0] = r;
        }
    }

    fn fire(&mut self, ev: Ev) {
        match ev {
            Ev::Vblank => {
                self.vblanks += 1;
                let t = self.vblanks * FRAME + FRAME;
                self.seq += 1;
                self.events.push(Reverse((t.max(self.cycles + 1), self.seq, Ev::Vblank)));
                self.vblank();
            }
            Ev::Wake(id, seq) => self.timeout(id, seq),
            Ev::Audio(p) => self.audio_event(p),
            Ev::Timer(id, gen) => self.timer_event(id, gen),
        }
    }

    /// Exécute jusqu'au prochain retour de trame.
    pub fn run_to_vblank(&mut self) {
        let target = self.vblanks + 1;
        while self.vblanks < target && !self.stop {
            self.run_slice();
        }
    }

    /// Image affichée : tampon de la console, agrandi à 960 × 544.
    fn present(&mut self) {
        let d = &self.k.display;
        // Image tenue sur le processeur graphique : montrée de là s'il y a une vue, sinon ramenée en mémoire.
        if let Some(g) = self.gxm.gpu.as_mut() {
            let ok = d.base != 0 && d.w != 0 && d.h != 0 && d.format != 0x6080_0000;
            if g.present(if ok { d.base } else { 0 }, d.pitch, d.w, d.h) {
                return;
            }
        }
        self.present_mem();
        if let Some(v) = self.gxm.gpu.as_ref().and_then(|g| g.has_view()) {
            v.upload(&self.frame, 960, 544);
        }
    }
    fn present_mem(&mut self) {
        let d = &self.k.display;
        if d.base == 0 || d.w == 0 || d.h == 0 {
            return;
        }
        let (w, h, pitch) = (d.w as usize, d.h as usize, d.pitch as usize);
        let src = self.mem.slice(d.base, (pitch * h * 4) as u32);
        if src.is_empty() {
            return;
        }
        let ten = d.format == 0x6080_0000;
        let px = |x: usize, y: usize| -> u32 {
            let o = (y * pitch + x) * 4;
            let v = u32::from_le_bytes(src[o..o + 4].try_into().unwrap());
            if ten { (v >> 2 & 0xFF) | (v >> 12 & 0xFF) << 8 | (v >> 22 & 0xFF) << 16 | 0xFF00_0000 } else { v | 0xFF00_0000 }
        };
        for y in 0..544 {
            let sy = if h == 544 { y } else { y * h / 544 };
            let row = &mut self.frame[y * 960..y * 960 + 960];
            for (x, p) in row.iter_mut().enumerate() {
                *p = px(if w == 960 { x } else { x * w / 960 }, sy);
            }
        }
    }
}

impl Machine for Vita {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 960, height: 544, fps: 60000.0 / 1001.0, sample_rate: 48000 }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.buttons = buttons;
        if !self.stop {
            self.run_to_vblank();
        }
        if let Some(m) = self.fatal.take() {
            eprintln!("[vita] arrêt : {m}");
        }
        self.present();
        self.mix_audio();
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
        self.gxm.save_cache();
        if let Some(g) = self.gxm.gpu.as_mut() {
            g.save();
        }
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = self.gxm.gpu.as_mut() {
            g.set_scale(k);
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.gxm.gpu.as_mut().map(|g| g.view())
    }
    fn set_verify(&mut self, on: bool) {
        self.e.set_verify(on);
        self.gxm.verify = on;
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} blocs ARM vérifiés, {} différents ; {} groupes USSE vérifiés, {} différents", self.e.checked, self.e.mismatches, self.gxm.checked, self.gxm.mismatches)];
        v.extend(self.e.report.iter().cloned());
        v.extend(self.gxm.report.iter().cloned());
        v
    }
    fn stats(&self) -> String {
        let mut miss: Vec<String> = self.imports.iter().filter(|i| i.f.is_none() && i.calls > 0).map(|i| i.name.clone()).collect();
        miss.sort();
        miss.dedup();
        format!(
            "{} : {} régions ARM ({} traduites, {} instructions, {:.2} s, d'avance {:?}), {}{}{}",
            self.title,
            self.e.blocks(),
            self.e.compiled,
            self.e.translated,
            self.e.compile_time,
            self.e.ahead.as_ref().map(|a| a.stats),
            self.gxm.stats(),
            if miss.is_empty() { String::new() } else { format!(", appels non gérés : {}", miss.join(" ")) },
            if self.stop { " (programme terminé)" } else { "" }
        )
    }
}

/// File d'attente d'affichage de GXM (voir `gxm`).
pub type DisplayQueue = VecDeque<u32>;
