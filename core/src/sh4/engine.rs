//! Exécution du code traduit du SH-4 : tables des régions (une par mode PR/SZ), traduction à la demande,
//! invalidation d'après les écritures, cache par jeu (d'après le contenu du code), `--verify`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::cpu::*;
use super::decode::decode;
use super::recomp::{self, Code, Mode};
use crate::jit::ahead::{Ahead, Live};
use crate::jit::{hash, kept, Jit};

type Tramp = unsafe extern "C" fn(*mut Cpu, usize, u32);
pub const RAM_SIZE: usize = 0x100_0000;
const TABLE: usize = RAM_SIZE / 2;

struct Placed {
    /// Table (mode) et rang, ou clé du mode spécial.
    at: Result<(usize, u32), (u32, u32, usize)>,
    pc: u32,
    alive: bool,
    /// Plages physiques surveillées dans la RAM.
    ranges: Vec<(u32, u32)>,
}

pub struct Engine {
    pub cpu: Box<Cpu>,
    pub jit: Jit,
    tables: [Vec<usize>; 4],
    /// Segment (bits 29-31, plus 1) de la région rangée à chaque rang.
    segments: Vec<u8>,
    special: HashMap<(u32, u32, usize), usize>,
    other: HashMap<(u32, usize), (usize, u64)>,
    placed: Vec<Placed>,
    /// Régions par tranche de 256 octets de RAM.
    pages: Vec<Vec<u32>>,
    code_map: Vec<u8>,
    by_hash: HashMap<(u32, u64), usize>,
    code: kept::Kept<kept::CodeMap>,
    /// Traductions perdues par adresse : au-delà de quelques-unes, les littéraux ne sont plus repliés.
    kills: HashMap<u32, u32>,
    file: Option<PathBuf>,
    tramp: usize,
    rom: *const u8,
    rom_len: u32,
    pub verify: bool,
    pub interp: bool,
    /// Nombre maximal d'instructions par région (essais).
    pub limit: usize,
    seen: HashMap<u32, u32>,
    pub mismatches: u64,
    pub checked: u64,
    pub report: Vec<String>,
    pub translated: u64,
    /// Traduction d'avance (`start_ahead`).
    pub ahead: Option<Ahead<super::ahead::Code>>,
    pub instructions: u64,
    pub compile_time: f64,
    pub invalidated: u64,
    pub profile: Option<HashMap<u32, u64>>,
    /// Attentes (`waiting`) : par adresse (adresse, passages, échecs), tranches passées, tampon.
    waits: [(u32, i32, u32); 64],
    pub waits_skipped: u64,
    wait_seen: HashMap<usize, u8>,
    /// Dernier tour prouvé : adresse, registres, files d'attente, lectures (place, octets, valeur).
    wait_proof: Option<(u32, Regs, [u32; 16], Vec<(usize, u32, u32)>, u64)>,
    prof_last: (u32, std::time::Instant),
}

// SAFETY : pointeurs vers la mémoire de la machine qui possède ce moteur.
unsafe impl Send for Engine {}

unsafe extern "C" fn h_load(c: *mut Cpu, a: u32, size: u32) -> u32 {
    unsafe { ((*c).read)(c, a, size) }
}
unsafe extern "C" fn h_store(c: *mut Cpu, a: u32, v: u32, size: u32) -> u32 {
    unsafe { ((*c).write)(c, a, v, size) }
    0
}
unsafe extern "C" fn h_load_log(c: *mut Cpu, a: u32, size: u32) -> u32 {
    let v = unsafe { ((*c).read)(c, a, size) };
    unsafe { &mut *c }.log.push((a, size, v));
    v
}
unsafe extern "C" fn h_store_log(c: *mut Cpu, a: u32, v: u32, size: u32) -> u32 {
    unsafe { ((*c).write)(c, a, v, size) }
    let v = if size == 4 { v } else { v & ((1 << (size * 8)) - 1) };
    unsafe { &mut *c }.log.push((a, size | 8, v));
    0
}
unsafe extern "C" fn h_pref(c: *mut Cpu, a: u32, _: u32) -> u32 {
    let _ = unsafe { &mut *c }.pref(a);
    0
}
unsafe extern "C" fn h_pref_log(c: *mut Cpu, a: u32, _: u32) -> u32 {
    let c = unsafe { &mut *c };
    c.log.push((a, 32, 0));
    let _ = c.pref(a);
    0
}
/// Écriture sur une tranche qui porte du code traduit.
unsafe extern "C" fn h_code(c: *mut Cpu, a: u32, size: u32) -> u32 {
    let e = unsafe { &mut *((*c).engine as *mut Engine) };
    e.invalidate(a & 0xFF_FFFF, size);
    0
}
unsafe extern "C" fn h_setsr(c: *mut Cpu, v: u32, _: u32) -> u32 {
    unsafe { &mut *c }.set_sr(v);
    0
}
unsafe extern "C" fn h_fpscr(c: *mut Cpu, v: u32, _: u32) -> u32 {
    unsafe { &mut *c }.set_fpscr(v);
    0
}
unsafe extern "C" fn h_trapa(c: *mut Cpu, imm: u32, next: u32) -> u32 {
    let c = unsafe { &mut *c };
    c.mmu.tra = imm << 2;
    c.exception(E_TRAPA, next);
    0
}
unsafe extern "C" fn h_exc(c: *mut Cpu, code: u32, pc: u32) -> u32 {
    unsafe { &mut *c }.exception(code, pc);
    0
}
unsafe extern "C" fn h_sleep(c: *mut Cpu, _: u32, _: u32) -> u32 {
    let c = unsafe { &mut *c };
    c.sleeping = 1;
    c.left = 0;
    0
}
unsafe extern "C" fn h_ldtlb(c: *mut Cpu, _: u32, _: u32) -> u32 {
    unsafe { &mut *c }.ldtlb();
    0
}
/// Accès exact : en cas d'exception, l'entrée est faite (PC de reprise posé par le bloc).
fn exact<T: Default>(c: &mut Cpu, r: Result<T, ()>) -> T {
    match r {
        Ok(v) => {
            c.fault = 0;
            v
        }
        Err(()) => {
            let code = c.fault - 1;
            c.exception(code, c.s.pc);
            c.fault = 1;
            T::default()
        }
    }
}
unsafe extern "C" fn h_loadx(c: *mut Cpu, a: u32, size: u32) -> u32 {
    let c = unsafe { &mut *c };
    let r = c.load(a, size);
    exact(c, r)
}
unsafe extern "C" fn h_storex(c: *mut Cpu, a: u32, v: u32, size: u32) -> u32 {
    let c = unsafe { &mut *c };
    let r = c.store(a, size, v);
    exact(c, r);
    0
}
unsafe extern "C" fn h_prefx(c: *mut Cpu, a: u32, _: u32) -> u32 {
    let c = unsafe { &mut *c };
    let r = c.pref(a);
    exact(c, r);
    0
}
unsafe extern "C" fn h_check(c: *mut Cpu, w: u32, slot: u32) -> u32 {
    let c = unsafe { &mut *c };
    c.fault = 0;
    if let Some(e) = c.check(&decode(w as u16), slot != 0) {
        c.exception(e, c.s.pc);
        c.fault = 1;
    }
    0
}
unsafe extern "C" fn h_mac(_: *mut Cpu, a: u32, b: u32, long: u32, acc: u64) -> u64 {
    let f = if long != 0 { mac_l } else { mac_w };
    let (h, l) = f(a, b, (acc >> 32) as u32, acc as u32, true);
    (h as u64) << 32 | l as u64
}

/// Code vu par le traducteur : adresses virtuelles → RAM ou ROM.
struct Fetch {
    ram: *const u8,
    rom: *const u8,
    rom_len: u32,
    /// Mode spécial : pages (1 Ko) connues.
    pages: Option<[(u32, u32); 2]>,
    cpu: *mut Cpu,
}
impl Fetch {
    fn phys(&self, a: u32) -> Option<u32> {
        match &self.pages {
            None => (a < 0xE000_0000).then_some(a & 0x1FFF_FFFF),
            Some(p) => p.iter().find(|p| p.0 == a >> 10).map(|p| p.1 | a & 0x3FF),
        }
    }
    fn direct(&self, p: u32, n: u32) -> Option<u32> {
        let at = if p & 0x1C00_0000 == 0x0C00_0000 {
            unsafe { self.ram.add((p & 0xFF_FFFF) as usize) }
        } else if p + n <= self.rom_len {
            unsafe { self.rom.add(p as usize) }
        } else {
            return None;
        };
        // SAFETY : position dans la RAM (avec marge) ou la ROM.
        Some(unsafe { if n == 2 { (at as *const u16).read_unaligned() as u32 } else { (at as *const u32).read_unaligned() } })
    }
}
impl Code for Fetch {
    fn word(&self, pc: u32) -> Option<u16> {
        if pc & 1 != 0 {
            return None;
        }
        let p = self.phys(pc)?;
        if let Some(v) = self.direct(p, 2) {
            return Some(v as u16);
        }
        // Code en VRAM ou dans la mémoire du son : lu par la machine.
        if (0x80_0000..0x100_0000).contains(&p) || p & 0x1C00_0000 == 0x0400_0000 {
            return Some(unsafe { ((*self.cpu).read)(self.cpu, p, 2) } as u16);
        }
        None
    }
    fn literal(&self, a: u32) -> Option<u32> {
        self.direct(self.phys(a)?, 4)
    }
}

impl Engine {
    /// `ram` : 16 Mo (et une marge de 64 octets) ; `rom` : code en zone 0.
    pub fn new(ram: *mut u8, rom: (*const u8, u32), dir: Option<&Path>, read: ReadFn, write: WriteFn, burst: BurstFn) -> Result<Box<Engine>, String> {
        if let Some(d) = dir {
            let _ = std::fs::create_dir_all(d);
        }
        // Sans optimisation de Cranelift : traduction 15 à 40 % plus courte, même vitesse ensuite (mesuré, PC et téléphone).
        let mut jit = Jit::with_opt(dir, 0, "none")?;
        let f = recomp::trampoline(&*jit.isa);
        let (t, _) = jit.compile_code(0, f)?;
        let file = dir.map(|d| d.join(format!("sh4-{}.bin", std::env::consts::ARCH)));
        let mut cpu = Box::new(Cpu::new(ram, read, write, burst));
        let table = || vec![0usize; TABLE];
        let mut e = Box::new(Engine {
            jit,
            tables: [table(), table(), table(), table()],
            segments: vec![0; TABLE],
            special: HashMap::new(),
            other: HashMap::new(),
            placed: Vec::new(),
            pages: vec![Vec::new(); RAM_SIZE >> 8],
            code_map: vec![0; (RAM_SIZE >> 8) + 1],
            by_hash: HashMap::new(),
            code: kept::code_map(file.clone(), Self::version()),
            kills: HashMap::new(),
            file,
            tramp: t as usize,
            rom: rom.0,
            rom_len: rom.1,
            verify: false,
            interp: false,
            limit: 0,
            seen: HashMap::new(),
            mismatches: 0,
            checked: 0,
            report: Vec::new(),
            translated: 0,
            ahead: None,
            instructions: 0,
            compile_time: 0.0,
            invalidated: 0,
            profile: std::env::var("SH4_PROFILE").is_ok().then(HashMap::new),
            prof_last: (0, std::time::Instant::now()),
            waits: [(0, 0, 0); 64],
            waits_skipped: 0,
            wait_seen: HashMap::new(),
            wait_proof: None,
            cpu: {
                cpu.helpers[..15].copy_from_slice(&[
                    h_load as *const () as usize,
                    h_store as *const () as usize,
                    h_pref as *const () as usize,
                    h_code as *const () as usize,
                    h_setsr as *const () as usize,
                    h_fpscr as *const () as usize,
                    h_trapa as *const () as usize,
                    h_exc as *const () as usize,
                    h_sleep as *const () as usize,
                    h_ldtlb as *const () as usize,
                    h_loadx as *const () as usize,
                    h_storex as *const () as usize,
                    h_prefx as *const () as usize,
                    h_check as *const () as usize,
                    h_mac as *const () as usize,
                ]);
                cpu
            },
        });
        e.cpu.engine = &*e as *const Engine as usize;
        e.cpu.code_map = e.code_map.as_mut_ptr();
        for k in 0..4 {
            e.cpu.tables[k] = e.tables[k].as_mut_ptr();
        }
        e.load_cache();
        Ok(e)
    }

    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        let h = &mut self.cpu.helpers;
        h[recomp::H_LOAD] = if on { h_load_log as *const () as usize } else { h_load as *const () as usize };
        h[recomp::H_STORE] = if on { h_store_log as *const () as usize } else { h_store as *const () as usize };
        h[recomp::H_PREF] = if on { h_pref_log as *const () as usize } else { h_pref as *const () as usize };
        self.forget_all();
    }

    /// Régions de la mémoire vive traduites d'avance par d'autres fils. Au premier lancement du jeu, tout son programme
    /// est traduit sans attendre qu'il s'en serve.
    ///
    /// # Safety
    /// La mémoire de la console reste en place tant que ce moteur existe.
    pub unsafe fn start_ahead(&mut self) {
        let pc = self.cpu.s.pc;
        let mode = Mode { special: false, ..self.mode(pc) };
        let code = super::ahead::Code { ram: unsafe { Live::new(self.cpu.ram, RAM_SIZE as u32) }, isa: self.jit.isa.clone(), mode: std::sync::Mutex::new(mode), segment: (pc & 0xE000_0000).into() };
        self.ahead = Ahead::new(code, self.by_hash.keys().copied());
        if let Some(a) = self.ahead.as_ref().filter(|_| self.by_hash.len() < 1000) {
            a.kick((pc, mode));
        }
    }

    pub fn forget_all(&mut self) {
        self.invalidate(0, RAM_SIZE as u32);
        self.special.clear();
        self.other.clear();
    }

    /// Plage de la RAM modifiée (position physique) ; vrai si du code traduit en dépendait.
    pub fn invalidate(&mut self, at: u32, len: u32) -> bool {
        let (p0, p1) = (at as usize >> 8, (at as usize + len.max(1) as usize - 1).min(RAM_SIZE - 1) >> 8);
        let mut hit = false;
        for p in p0..=p1 {
            if self.code_map[p] == 0 {
                continue;
            }
            let mut list = std::mem::take(&mut self.pages[p]);
            for &k in &list {
                let x = &mut self.placed[k as usize];
                if x.alive && x.ranges.iter().any(|r| r.0 < at + len && at < r.1) {
                    x.alive = false;
                    x.ranges = Vec::new();
                    hit = true;
                    self.invalidated += 1;
                    *self.kills.entry(x.pc).or_insert(0) += 1;
                    match x.at {
                        Ok((t, i)) => self.tables[t][i as usize] = 0,
                        Err(k) => {
                            self.special.remove(&k);
                        }
                    }
                }
            }
            list.retain(|&k| self.placed[k as usize].alive);
            self.code_map[p] = !list.is_empty() as u8;
            self.pages[p] = list;
        }
        hit
    }

    fn mode(&self, pc: u32) -> Mode {
        let f = self.cpu.s.fpscr;
        let limit = match self.limit {
            0 if self.verify => 32,
            0 => recomp::MAX_INSTRUCTIONS,
            n => n,
        };
        Mode { pr: f & FPSCR_PR != 0, sz: f & FPSCR_SZ != 0, special: self.cpu.special, verify: self.verify && !self.cpu.special, single: self.verify && !self.cpu.special, fold: self.kills.get(&(pc & 0x1FFF_FFFF)).is_none_or(|&n| n < 4), limit }
    }
    fn fetch(&self, pages: Option<[(u32, u32); 2]>) -> Fetch {
        Fetch { ram: self.cpu.ram, rom: self.rom, rom_len: self.rom_len, pages, cpu: &*self.cpu as *const Cpu as *mut Cpu }
    }

    fn translate(&mut self, pc: u32, mode: Mode, f: &Fetch) -> Result<(usize, recomp::Region), String> {
        let t = std::time::Instant::now();
        let region = recomp::discover(f, pc, mode).ok_or_else(|| format!("code illisible en {pc:08X}"))?;
        // Clé : les adresses virtuelles et le contenu, déjà dans l'empreinte.
        let key = (pc, region.hash);
        if let Some(&p) = self.by_hash.get(&key) {
            return Ok((p, region));
        }
        let ready = match &mut self.ahead {
            Some(a) if !mode.verify && !mode.special && self.limit == 0 && pc & 0x1C00_0000 == 0x0C00_0000 => {
                *a.guest().mode.lock().unwrap() = mode;
                a.guest().segment.store(pc & 0xE000_0000, std::sync::atomic::Ordering::Relaxed);
                a.take((pc, mode), &key)
            }
            _ => None,
        };
        let (p, bytes) = match ready {
            Some(b) => (self.jit.place(&b)?, b),
            None => self.jit.compile_code(0, recomp::build(&*self.jit.isa, f, &region, mode))?,
        };
        if !mode.verify && self.limit == 0 {
            self.code.add(|m| drop(m.insert(key, bytes.into())));
        }
        self.translated += 1;
        self.instructions += region.instructions as u64;
        self.by_hash.insert(key, p as usize);
        self.compile_time += t.elapsed().as_secs_f64();
        Ok((p as usize, region))
    }
    /// Surveille les mots lus par la région.
    fn place(&mut self, region: &recomp::Region, f: &Fetch, at: Result<(usize, u32), (u32, u32, usize)>) {
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for &w in &region.words {
            let Some(p) = f.phys(w) else { continue };
            if p & 0x1C00_0000 != 0x0C00_0000 {
                continue;
            }
            let p = p & 0xFF_FFFF;
            match ranges.last_mut() {
                Some(r) if r.1 == p => r.1 = p + 2,
                _ => ranges.push((p, p + 2)),
            }
        }
        let k = self.placed.len() as u32;
        for r in &ranges {
            for p in r.0 >> 8..=(r.1 - 1) >> 8 {
                let l = &mut self.pages[p as usize];
                if l.last() != Some(&k) {
                    l.push(k);
                }
                self.code_map[p as usize] = 1;
            }
        }
        self.placed.push(Placed { at, pc: region.start & 0x1FFF_FFFF, alive: true, ranges });
    }

    /// Région à exécuter à l'adresse courante.
    fn find(&mut self) -> Result<usize, String> {
        let pc = self.cpu.s.pc;
        if self.cpu.special {
            return self.find_special(pc);
        }
        let f = self.fetch(None);
        if pc & 1 != 0 || pc >= 0xE000_0000 {
            self.cpu.mmu.tea = pc;
            self.cpu.exception(E_ADDR_R, pc);
            return Ok(0);
        }
        let mode = self.mode(pc);
        let t = mode.index();
        if pc & 0x1C00_0000 != 0x0C00_0000 {
            if pc & 0x1FFF_FFFF < self.rom_len {
                if let Some(&(p, _)) = self.other.get(&(pc, t)) {
                    return Ok(p);
                }
                let (p, r) = self.translate(pc, mode, &f)?;
                self.other.insert((pc, t), (p, r.hash));
                return Ok(p);
            }
            // Contenu revérifié à chaque passage.
            return Ok(self.translate(pc, mode, &f)?.0);
        }
        let i = (pc & 0xFF_FFFF) / 2;
        let p = self.tables[t][i as usize];
        if p != 0 {
            let seg = (pc >> 29) as u8 + 1;
            if self.segments[i as usize] == seg {
                return Ok(p);
            }
            // Même code par un autre segment (P0, P1, P2) : à part de la table.
            let key = (pc, u32::MAX, t);
            if let Some(&p) = self.special.get(&key) {
                return Ok(p);
            }
            let (p, r) = self.translate(pc, mode, &f)?;
            self.place(&r, &f, Err(key));
            self.special.insert(key, p);
            return Ok(p);
        }
        // Les quatre modes d'une adresse partagent le segment : les autres entrées sont oubliées s'il change.
        let seg = (pc >> 29) as u8 + 1;
        if self.segments[i as usize] != seg {
            for k in 0..4 {
                self.tables[k][i as usize] = 0;
            }
            self.segments[i as usize] = seg;
        }
        let (p, r) = self.translate(pc, mode, &f)?;
        self.place(&r, &f, Ok((t, i)));
        self.tables[t][i as usize] = p;
        Ok(p)
    }
    fn find_special(&mut self, pc: u32) -> Result<usize, String> {
        self.cpu.fault = 0;
        if std::mem::take(&mut self.cpu.flush_code) {
            self.special.clear();
        }
        // Le créneau d'un saut peut être sur la page suivante.
        let mut pages = [(pc >> 10, 0), (u32::MAX, 0)];
        for k in 0..2 {
            let a = if k == 0 { pc } else { (pc & !0x3FF).wrapping_add(0x400) };
            match self.cpu.translate_code(a) {
                Ok(p) => pages[k] = (a >> 10, p & 0x1FFF_FC00),
                Err(()) => {
                    let e = std::mem::take(&mut self.cpu.fault);
                    let last = pc & 0x3FE == 0x3FE && self.fetch(Some(pages)).word(pc).is_some_and(|w| decode(w).delayed());
                    if k == 0 || last {
                        self.cpu.exception(e - 1, pc);
                        return Ok(0);
                    }
                }
            }
        }
        let mode = self.mode(pc);
        let key = (pc, pages[0].1, mode.index() | (pages[1].1 as usize) << 4);
        if let Some(&p) = self.special.get(&key) {
            return Ok(p);
        }
        let f = self.fetch(Some(pages));
        if f.word(pc).is_none() {
            self.cpu.mmu.tea = pc;
            self.cpu.exception(E_ADDR_R, pc);
            return Ok(0);
        }
        let (p, r) = self.translate(pc, mode, &f)?;
        self.place(&r, &f, Err(key));
        self.special.insert(key, p);
        Ok(p)
    }

    /// Une instruction par l'interpréteur (essais).
    pub fn step(&mut self) -> u32 {
        let f = self.fetch(None);
        let get = move |c: &mut Cpu, a: u32| -> Result<u16, ()> {
            let p = match c.translate_code(a) {
                Ok(p) => p,
                Err(()) => return Err(()),
            };
            f.word(p).ok_or_else(|| {
                c.fault = E_ADDR_R + 1;
            })
        };
        self.cpu.step(&get)
    }

    /// Boucle d'attente qui appelle des fonctions (attente de l'image suivante par un compteur relu) : le traducteur ne
    /// la voit pas. Quand la tranche reprend souvent à la même adresse, sans interruption demandée, un tour est fait par
    /// l'interpréteur, ses accès notés. S'il revient à cette adresse avec le même état, sans accès au matériel, et en
    /// laissant la mémoire telle qu'elle était, rien ne changera avant le prochain événement : le reste de la tranche est
    /// passé d'un coup. Vrai : le tour a été fait ici (attente ou non).
    fn waiting(&mut self) -> bool {
        let pc = self.cpu.s.pc;
        let w = &mut self.waits[(pc >> 1) as usize & 63];
        if w.0 != pc {
            *w = (pc, 0, 0);
        }
        w.1 += 1;
        // Tour déjà prouvé ici : même état et mêmes octets lus, donc même tour.
        if let Some((p, regs, sq, reads, inv)) = &self.wait_proof {
            // SAFETY : places de la mémoire vive notées par les lectures elles-mêmes.
            // Code réécrit depuis (régions invalidées) : preuve à refaire.
            if *p == pc && *inv == self.invalidated && *regs == self.cpu.s && *sq == self.cpu.sq && reads.iter().all(|&(a, n, v)| (0..n as usize).fold(0, |x, i| x | (unsafe { *((a + i) as *const u8) } as u32) << (8 * i)) == v) {
                self.cpu.left = self.cpu.left.min(0);
                self.waits_skipped += 1;
                return true;
            }
        }
        if w.1 < 8 {
            return false;
        }
        self.wait_proof = None;
        self.cpu.probe_reads.clear();
        let before = self.cpu.s.clone();
        let (mmu, sq, special) = (self.cpu.mmu.clone(), self.cpu.sq, self.cpu.special);
        let mut seen = std::mem::take(&mut self.wait_seen);
        seen.clear();
        self.cpu.probe = Some((false, seen));
        let flush = self.cpu.flush_code;
        let mut back = false;
        for _ in 0..4000 {
            let n = self.step();
            self.cpu.left -= n as i32;
            if self.cpu.sleeping != 0 || self.cpu.hook != 0 || self.cpu.irq_level != 0 || self.cpu.flush_code != flush {
                break;
            }
            if self.cpu.s.pc == pc {
                back = true;
                break;
            }
        }
        let (io, seen) = self.cpu.probe.take().unwrap();
        let c = &*self.cpu;
        // SAFETY : places de la mémoire vive notées par les écritures elles-mêmes.
        let same = back && !io && c.s == before && c.sq == sq && c.special == special && c.mmu.ccr == mmu.ccr && c.mmu.mmucr == mmu.mmucr && c.mmu.pteh == mmu.pteh && seen.iter().all(|(&p, &v)| unsafe { *(p as *const u8) } == v);
        self.wait_seen = seen;
        let w = &mut self.waits[(pc >> 1) as usize & 63];
        if same {
            self.cpu.left = self.cpu.left.min(0);
            self.waits_skipped += 1;
            w.1 = 8;
            if self.cpu.probe_reads.len() < 4096 {
                self.wait_proof = Some((pc, before, sq, std::mem::take(&mut self.cpu.probe_reads), self.invalidated));
            }
        } else {
            w.2 = (w.2 + 1).min(10);
            w.1 = -(64i32 << w.2);
        }
        true
    }

    /// Exécute jusqu'à ce que `left` soit épuisé.
    pub fn run(&mut self) -> Result<(), String> {
        self.cpu.host_fp();
        let r = self.run_inner();
        set_host_fp(false, false);
        r
    }
    fn run_inner(&mut self) -> Result<(), String> {
        while self.cpu.left > 0 && self.cpu.hook == 0 {
            if self.cpu.irq_ready() {
                let code = self.cpu.irq_code;
                self.cpu.interrupt(code);
            }
            if self.cpu.sleeping != 0 {
                self.cpu.left = 0;
                break;
            }
            if self.interp {
                let n = self.step();
                self.cpu.left -= n as i32;
                continue;
            }
            if !self.verify && self.cpu.irq_level == 0 && self.waiting() {
                continue;
            }
            let f = self.find()?;
            if f == 0 {
                self.cpu.left -= 8;
                continue;
            }
            if let Some(p) = &mut self.profile {
                // Temps (ns) passé depuis l'entrée précédente, compté à son adresse.
                let now = std::time::Instant::now();
                *p.entry(self.prof_last.0).or_insert(0) += (now - self.prof_last.1).as_nanos() as u64;
                self.prof_last = (self.cpu.s.pc, now);
            }
            if self.verify && !self.cpu.special {
                self.run_verified(f);
            } else {
                // SAFETY : code produit par le traducteur pour cet état.
                unsafe { std::mem::transmute::<usize, Tramp>(self.tramp)(&mut *self.cpu, f, self.cpu.s.pc) }
            }
        }
        Ok(())
    }

    /// Bloc traduit, puis les mêmes instructions par l'interpréteur sur le journal des accès, et comparaison.
    fn run_verified(&mut self, f: usize) {
        // Chaque bloc : ses 500 premiers passages, puis un sur 64.
        let n = self.seen.entry(self.cpu.s.pc).or_insert(0);
        *n += 1;
        if *n > 500 && *n & 63 != 0 {
            unsafe { std::mem::transmute::<usize, Tramp>(self.tramp)(&mut *self.cpu, f, self.cpu.s.pc) }
            self.cpu.log.clear();
            return;
        }
        let before = self.cpu.s.clone();
        let (mmu, sleeping, sq) = (self.cpu.mmu.clone(), self.cpu.sleeping, self.cpu.sq);
        self.cpu.log.clear();
        let left = self.cpu.left;
        // Instructions lues avant l'exécution : le bloc peut modifier son propre code.
        let fetch = self.fetch(None);
        let code: Vec<Option<u16>> = (0..40).map(|i| fetch.word(before.pc.wrapping_add(2 * i))).collect();
        unsafe { std::mem::transmute::<usize, Tramp>(self.tramp)(&mut *self.cpu, f, before.pc) }
        let region = recomp::discover(&Words(before.pc, &code), before.pc, self.mode_of(&before));
        let Some(region) = region else { return };
        let n = region.instructions as u32;
        let after = std::mem::replace(&mut self.cpu.s, before.clone());
        let (l2, s2) = (self.cpu.left, self.cpu.sleeping);
        let mmu2 = std::mem::replace(&mut self.cpu.mmu, mmu);
        let sq2 = std::mem::replace(&mut self.cpu.sq, sq);
        self.cpu.sleeping = sleeping;
        self.cpu.replay = Some(0);
        self.cpu.diverged = false;
        self.cpu.update_special();
        self.cpu.host_fp();
        let mut done = 0;
        let base = before.pc;
        while done < n {
            let get = |_: &mut Cpu, a: u32| -> Result<u16, ()> { code.get((a.wrapping_sub(base) / 2) as usize).copied().flatten().ok_or(()) };
            done += self.cpu.step(&get);
        }
        self.checked += 1;
        let logged = self.cpu.replay.take() == Some(self.cpu.log.len());
        let bad = self.cpu.s != after || self.cpu.diverged || !logged || self.cpu.sleeping != s2;
        if bad {
            self.mismatches += 1;
            if self.report.len() < 20 {
                let ops: Vec<String> = code.iter().take(n as usize).map(|w| format!("{:04x}", w.unwrap_or(0))).collect();
                self.report.push(format!("bloc {base:08x} : {} (accès {}) [{}]", diff(&after, &self.cpu.s).unwrap_or_default(), !self.cpu.diverged && logged, ops.join(" ")));
            }
        }
        self.cpu.s = after;
        self.cpu.mmu = mmu2;
        self.cpu.sq = sq2;
        self.cpu.sleeping = s2;
        self.cpu.left = l2.min(left);
        self.cpu.update_special();
        self.cpu.host_fp();
    }
    fn mode_of(&self, s: &Regs) -> Mode {
        Mode { pr: s.fpscr & FPSCR_PR != 0, sz: s.fpscr & FPSCR_SZ != 0, ..self.mode(s.pc) }
    }

    // --- Cache ---

    fn version() -> u64 {
        hash(include_str!("recomp.rs").as_bytes()) ^ hash(include_str!("cpu.rs").as_bytes()).rotate_left(1) ^ hash(include_str!("decode.rs").as_bytes()).rotate_left(2)
    }
    fn load_cache(&mut self) {
        let Some(p) = &self.file else { return };
        let Ok(d) = std::fs::read(p) else { return };
        if d.len() < 8 || d[..8] != Self::version().to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 16 <= d.len() {
            let pc = u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
            let h = u64::from_le_bytes(d[at + 4..at + 12].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 12..at + 16].try_into().unwrap()) as usize;
            at += 16;
            if at + n > d.len() {
                break;
            }
            if let Ok(f) = self.jit.place(&d[at..at + n]) {
                self.by_hash.insert((pc, h), f as usize);
                self.code.get().insert((pc, h), d[at..at + n].into());
            }
            at += n;
        }
    }
    pub fn save_cache(&mut self) {
        self.code.save();
    }
    pub fn blocks(&self) -> usize {
        self.by_hash.len()
    }
}

/// Copie des premières instructions d'un bloc.
struct Words<'a>(u32, &'a [Option<u16>]);
impl Code for Words<'_> {
    fn word(&self, pc: u32) -> Option<u16> {
        self.1.get((pc.wrapping_sub(self.0) / 2) as usize).copied().flatten()
    }
    fn literal(&self, _: u32) -> Option<u32> {
        None
    }
}

/// Première différence entre deux états (`a` : code traduit, `b` : interpréteur).
pub fn diff(a: &Regs, b: &Regs) -> Option<String> {
    for (name, x, y) in [("r", &a.r[..], &b.r[..]), ("fr", &a.fr, &b.fr), ("xf", &a.xf, &b.xf), ("rb", &a.rb, &b.rb)] {
        for i in 0..x.len() {
            if x[i] != y[i] {
                return Some(format!("{name}{i} {:08x} au lieu de {:08x}", x[i], y[i]));
            }
        }
    }
    let l = |s: &Regs| [s.pc, s.pr, s.gbr, s.vbr, s.mach, s.macl, s.t, s.m, s.q, s.sr, s.fpscr, s.fpul, s.ssr, s.spc, s.sgr, s.dbr];
    let names = ["pc", "pr", "gbr", "vbr", "mach", "macl", "t", "m", "q", "sr", "fpscr", "fpul", "ssr", "spc", "sgr", "dbr"];
    let (x, y) = (l(a), l(b));
    (0..16).find(|&i| x[i] != y[i]).map(|i| format!("{} {:08x} au lieu de {:08x}", names[i], x[i], y[i]))
}
