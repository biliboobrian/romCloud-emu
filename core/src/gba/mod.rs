//! Game Boy Advance : ARM7TDMI recompilé (celui de la DS, avec les temps d'attente de la GBA), image, son.
//!
//! - `sys` : mémoire, registres, DMA, minuteries, interruptions ; `ppu` : image ; `apu` : son ;
//! - `save` : sauvegardes et horloge de la cartouche ; `bios` : appels du BIOS sans le fichier de la console ;
//! - `time` : compte des cycles de référence (essais).
//!
//! BIOS : `gba_bios.bin` du dossier donné par `system::set_bios_dir` (ou GBA_BIOS, ou le dossier du jeu),
//! sinon `bios` le remplace. Les blocs traduits comptent les vrais cycles du bus ; près d'un événement
//! (interruption, ligne, minuterie), des blocs d'une seule instruction arrêtent le processeur au bon cycle.
//!
//! Boutons : bits 0-9 A, B, Select, Start, droite, gauche, haut, bas, R, L.
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::arm::recomp::{self, Timing};
use crate::arm::{Arm, Bus, LEAD_JUMP, PENDING_BIT, P_RESTORE, P_SWI, SLOW, SVC, SYS};
use crate::jit::kept::Kept;
use crate::jit::{self, BlockFn, Jit, KeyHasher};
use crate::system::{Machine, SystemInfo};

mod apu;
mod bios;
mod ppu;
mod save;
mod sys;
#[cfg(test)]
mod tests;
mod time;

use sys::{Sys, NEVER};

const CLOCK: f64 = 16_777_216.0;
const FRAME: f64 = 280_896.0;
const TABLE: usize = 1 << 14;
/// Régions de l'arène (1 Ko) pour retrouver les blocs d'une adresse.
const REGION: u32 = 10;
/// Instructions par bloc : au-delà, la traduction coûte plus que les entrées de blocs.
const LIMIT: usize = 12;
/// Clé : bloc d'une seule instruction.
const SINGLE: u64 = 1 << 63;

#[derive(Clone, Copy)]
struct Slot {
    pct: u32,
    gen: u32,
    est: u32,
    f: Option<BlockFn>,
}
const EMPTY: Slot = Slot { pct: 1, gen: 0, est: 0, f: None };

struct Block {
    key: u64,
    off: u32,
    len: u32,
    est: u32,
    f: BlockFn,
    alive: bool,
}

/// Code traduit : longueur et empreinte du code ARM, octets (d'une partie précédente), fonction placée.
#[derive(Clone)]
struct Saved {
    len: u32,
    est: u32,
    hash: u64,
    code: Arc<[u8]>,
    f: Option<BlockFn>,
}

/// Journal des accès d'un bloc (mode de vérification).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Access {
    Read(u32, u32, u32),
    Write(u32, u32, u32),
}

pub struct Gba {
    cpu: Arm,
    sys: Sys,
    jit: Jit,
    slots: Vec<Slot>,
    singles: Vec<(u64, Option<BlockFn>)>,
    single_map: HashMap<u64, BlockFn, BuildHasherDefault<KeyHasher>>,
    gen: u32,
    blocks: Vec<Block>,
    index: HashMap<u64, u32, BuildHasherDefault<KeyHasher>>,
    regions: Vec<Vec<u32>>,
    saved: Kept<HashMap<u64, Vec<Saved>>>,
    /// Le processeur reprend au milieu d'un bloc ; passages à ces endroits.
    middle: bool,
    seen: HashMap<u32, u32, BuildHasherDefault<KeyHasher>>,
    /// Temps de traduction (GBA_PROFILE).
    prof: Option<[u64; 3]>,
    /// Instant du début du bloc en cours.
    t0: u64,
    hle: bool,
    dir: Option<PathBuf>,
    rom_hash: u64,
    blocks_run: u64,
    singles_run: u64,
    frames: u64,
    verify: bool,
    slow_map: Vec<u32>,
    log: Vec<Access>,
    mismatches: u64,
    report: Vec<String>,
    dead: bool,
    title: String,
    trace: bool,
}

// SAFETY : les pointeurs (arène, tables) désignent la mémoire de la machine.
unsafe impl Send for Gba {}

/// Machine, au bon instant pour un accès.
fn at<'a>(c: *mut Arm) -> &'a mut Gba {
    // SAFETY : `owner` est la machine (dans une Box) qui possède ce processeur.
    unsafe {
        let g = &mut *((*c).owner as *mut Gba);
        g.sys.t = g.t0 + (*c).now as u64;
        g.sys.at = (*c).at;
        g.sys.thumb = (*c).t != 0;
        g.sys.masked = (*c).ctl & 0x80 != 0;
        g
    }
}
extern "C" fn h_read(c: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    let g = at(c);
    // Le cycle interne qui suit la lecture est déjà compté.
    g.sys.t -= 1;
    g.due();
    let v = g.sys.read(a, size);
    g.sys.dma_first = false;
    if g.verify {
        g.log.push(Access::Read(a & !(size - 1), size, v));
    }
    v
}
extern "C" fn h_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    let g = at(c);
    if g.verify {
        g.log.push(Access::Write(a & !(size - 1), size, v));
    }
    g.due();
    g.sys.dma_first = false;
    g.sys.write(a, size, v);
    std::mem::take(&mut g.sys.stop) as u32
}
/// Accès multiple à cheval sur deux régions : le code traduit a compté tout dans la première.
fn cross(c: *mut Arm, a: u32, count: u32) {
    let last = a.wrapping_add(4 * (count - 1));
    if a >> 24 != last >> 24 {
        let g = at(c);
        let w = |a: u32| g.sys.wait[(a >> 24) as usize];
        let n = (0..count).filter(|k| a.wrapping_add(4 * k) >> 24 != a >> 24).count() as u64;
        let more = w(last)[2] as u64 + (n - 1) * w(last)[3] as u64;
        g.t0 += more.saturating_sub(n * w(a)[3] as u64);
    }
}
extern "C" fn h_ldm(c: *mut Arm, a: u32, count: u32, _: u32) -> u32 {
    cross(c, a, count);
    for k in 0..count {
        let v = h_read(c, a.wrapping_add(4 * k), 4, 0);
        // SAFETY : processeur du bloc en cours.
        unsafe { (*c).tmp[k as usize] = v };
    }
    0
}
extern "C" fn h_stm(c: *mut Arm, a: u32, count: u32, _: u32) -> u32 {
    cross(c, a, count);
    let mut r = 0;
    for k in 0..count {
        // SAFETY : processeur du bloc en cours.
        let v = unsafe { (*c).tmp[k as usize] };
        r |= h_write(c, a.wrapping_add(4 * k), 4, v);
    }
    r
}
extern "C" fn h_none(_: *mut Arm, _: u32, _: u32, _: u32) -> u32 {
    0
}

/// Accès de l'interpréteur de référence rejoués d'après le journal du bloc traduit.
struct Replay<'a> {
    log: &'a [Access],
    pos: usize,
    error: Option<String>,
    sys: &'a Sys,
    /// Accès de l'instruction en cours (adresse, taille).
    data: Vec<(u32, u32)>,
}
impl Replay<'_> {
    fn next(&mut self, what: Access) -> u32 {
        let got = self.log.get(self.pos).copied();
        self.pos += 1;
        match (got, what) {
            (Some(Access::Read(a, s, v)), Access::Read(b, t, _)) if (a, s) == (b, t) => v,
            (Some(x), y) if x == y => 0,
            (g, w) => {
                self.error.get_or_insert(format!("accès {w:X?}, journal {g:X?}"));
                0
            }
        }
    }
}
impl time::Traced for Replay<'_> {
    fn data(&mut self) -> &mut Vec<(u32, u32)> {
        &mut self.data
    }
}
impl Bus for Replay<'_> {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        self.data.push((a, size));
        self.next(Access::Read(a, size, 0))
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        self.data.push((a, size));
        self.next(Access::Write(a, size, v));
    }
    fn fetch(&mut self, a: u32, thumb: bool) -> u32 {
        let e = self.sys.maps[3][(a >> 14) as usize];
        if e == SLOW {
            return 0;
        }
        self.sys.rd((e + (a & 0x3FFF)) as usize, if thumb { 2 } else { 4 })
    }
    fn cp15_read(&mut self, _: &mut Arm, _: u32) -> u32 {
        0
    }
    fn cp15_write(&mut self, _: &mut Arm, _: u32, _: u32) {}
}

/// Sources dont dépend le code traduit : un cache d'une autre version est ignoré.
fn version() -> u64 {
    let s = concat!(
        include_str!("../arm/recomp.rs"),
        include_str!("../arm/decode.rs"),
        include_str!("../arm/mod.rs"),
        include_str!("sys.rs"),
        include_str!("mod.rs")
    );
    jit::hash(s.as_bytes())
}

impl Gba {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Gba>, String> {
        Self::with_bios(rom, dir, Self::find_bios(dir))
    }
    fn find_bios(dir: Option<&Path>) -> Option<Vec<u8>> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        dirs.extend(std::env::var("GBA_BIOS").ok().map(PathBuf::from));
        dirs.extend(crate::system::bios_dir());
        if let Some(d) = dir {
            dirs.push(d.to_path_buf());
            dirs.extend(d.parent().map(Path::to_path_buf));
        }
        dirs.iter().find_map(|d| std::fs::read(d.join("gba_bios.bin")).ok().filter(|b| b.len() == 0x4000))
    }
    fn with_bios(rom: Vec<u8>, dir: Option<&Path>, bios: Option<Vec<u8>>) -> Result<Box<Gba>, String> {
        if rom.len() < 4 || rom.len() > 32 << 20 {
            return Err("taille de jeu GBA impossible".into());
        }
        let title = String::from_utf8_lossy(rom.get(0xA0..0xAC).unwrap_or(&[])).trim_end_matches('\0').to_string();
        let rom_hash = jit::hash_fast(&rom[..rom.len().min(1 << 20)]) ^ rom.len() as u64;
        let jit = Jit::with_opt(dir.filter(|_| cfg!(unix)), rom_hash, "fast")?;
        let (kind, rtc) = save::detect(&rom);
        let sys = Sys::new(&rom, save::Save::new(kind), rtc);
        let arena_len = sys.bytes().len();
        let mut m = Box::new(Gba {
            cpu: Arm::new(false),
            sys,
            jit,
            slots: vec![EMPTY; TABLE],
            singles: vec![(0, None); TABLE],
            single_map: HashMap::default(),
            gen: 1,
            blocks: Vec::new(),
            index: HashMap::default(),
            regions: vec![Vec::new(); (arena_len >> REGION) + 2],
            saved: Self::kept(dir, rom_hash),
            middle: false,
            seen: HashMap::default(),
            prof: std::env::var("GBA_PROFILE").is_ok().then_some([0; 3]),
            t0: 0,
            hle: bios.is_none(),
            dir: dir.map(Path::to_path_buf),
            rom_hash,
            blocks_run: 0,
            singles_run: 0,
            frames: 0,
            verify: false,
            slow_map: vec![SLOW; 1 << 18],
            log: Vec::new(),
            mismatches: 0,
            report: Vec::new(),
            dead: false,
            title,
            trace: std::env::var("GBA_TRACE").is_ok(),
        });
        let owner = &*m as *const Gba as usize;
        let maps = [0, 1, 2].map(|k| m.sys.maps[k].as_ptr());
        let (arena, code_map) = (m.sys.base, m.sys.code_map.as_mut_ptr());
        let a = &mut m.cpu;
        a.owner = owner;
        [a.read_map, a.write_map, a.write8_map] = maps;
        a.arena = arena;
        a.code_map = code_map;
        a.helpers = [
            h_read as *const () as usize,
            h_write as *const () as usize,
            h_ldm as *const () as usize,
            h_stm as *const () as usize,
            h_none as *const () as usize,
            h_none as *const () as usize,
            recomp::h_psr as *const () as usize,
            recomp::h_user as *const () as usize,
        ];
        let data = bios.unwrap_or_else(bios::stub);
        m.sys.bytes_mut()[..0x4000].copy_from_slice(&data);
        m.load_code();
        m.boot();
        if let Some(d) = m.save_path().and_then(|p| std::fs::read(p).ok()) {
            m.load_ram(&d);
        }
        Ok(m)
    }

    /// Piles et état laissés par le BIOS au lancement d'un jeu.
    fn boot_registers(&mut self) {
        let a = &mut self.cpu;
        a.switch_mode(SVC);
        a.r[13] = 0x0300_7FE0;
        a.r[14] = 0;
        a.set_spsr(0);
        a.switch_mode(crate::arm::IRQ);
        a.r[13] = 0x0300_7FA0;
        a.r[14] = 0;
        a.set_spsr(0);
        a.switch_mode(SYS);
        a.ctl = SYS;
        a.t = 0;
        a.r[13] = 0x0300_7F00;
    }
    fn boot(&mut self) {
        if std::env::var("GBA_BOOT").is_ok() && !self.hle {
            self.cpu.r[15] = 0;
            self.cpu.lead = LEAD_JUMP;
            return;
        }
        self.boot_registers();
        self.cpu.r[15] = 0x0800_0000;
        self.cpu.r[14] = 0x0800_0000;
        self.cpu.lead = LEAD_JUMP;
        self.sys.write(0x0400_0300, 1, 1);
        self.sys.write(0x0400_0134, 2, 0x8000);
        self.sys.write(0x0400_0088, 2, 0x200);
        self.sys.write(0x0400_0082, 2, 0x880E);
        self.sys.write(0x0400_0084, 2, 0x80);
    }

    // --- Blocs ---

    fn forget_dirty(&mut self) {
        for (off, size) in std::mem::take(&mut self.sys.dirty_code) {
            self.invalidate(off, size);
        }
    }
    fn invalidate(&mut self, off: u32, size: u32) {
        let mut dead = Vec::new();
        for r in off.saturating_sub(4 * LIMIT as u32) >> REGION..=off >> REGION {
            for &b in &self.regions[r as usize] {
                let x = &mut self.blocks[b as usize];
                if x.alive && x.off < off + size && off < x.off + x.len {
                    x.alive = false;
                    dead.push(b);
                }
            }
        }
        if dead.is_empty() {
            return;
        }
        let mut regions: Vec<usize> = Vec::new();
        for b in dead {
            let x = &self.blocks[b as usize];
            self.index.remove(&x.key);
            for h in x.off / 2..(x.off + x.len) / 2 {
                self.sys.code_map[h as usize >> 3] &= !(1 << (h & 7));
            }
            regions.extend([(x.off >> REGION) as usize, ((x.off + x.len - 1) >> REGION) as usize]);
        }
        regions.sort();
        regions.dedup();
        for r in regions {
            let list = std::mem::take(&mut self.regions[r]);
            let keep: Vec<u32> = list.into_iter().filter(|&b| self.blocks[b as usize].alive).collect();
            for &b in &keep {
                self.mark(b);
            }
            self.regions[r] = keep;
            // Blocs voisins qui débordent de la région précédente ou suivante.
            for n in [r.wrapping_sub(1), r + 1] {
                if let Some(l) = self.regions.get(n) {
                    for b in l.clone() {
                        if self.blocks[b as usize].alive {
                            self.mark(b);
                        }
                    }
                }
            }
        }
        self.gen += 1;
    }
    fn mark(&mut self, b: u32) {
        let x = &self.blocks[b as usize];
        // Le code de la cartouche ne change jamais.
        if x.off >= sys::ROM {
            return;
        }
        // Deux mots de plus : ceux que le processeur lit d'avance (`keep_pipe`).
        for h in x.off / 2..(x.off + x.len).div_ceil(2) + 4 {
            self.sys.code_map[h as usize >> 3] |= 1 << (h & 7);
        }
    }

    fn timing(&self, pct: u32) -> Timing {
        let region = pct >> 24;
        let w = self.sys.wait[region as usize];
        let rom = (8..16).contains(&region);
        let (n, s) = if pct & 1 != 0 { (w[0], w[1]) } else { (w[2], w[3]) };
        Timing { n: n as u32, s: s as u32, word: w[2] as u32, rom, prefetch: rom && self.sys.prefetch(), rel: false }
    }
    fn key(pct: u32, t: &Timing) -> u64 {
        pct as u64 | (t.n as u64) << 32 | (t.s as u64) << 38 | (t.prefetch as u64) << 44
    }

    #[inline]
    fn find(&mut self) -> Option<Slot> {
        let pct = self.cpu.r[15] | self.cpu.t;
        let s = self.slots[(pct >> 1) as usize & (TABLE - 1)];
        if s.pct == pct && s.gen == self.gen {
            return Some(s);
        }
        self.find_slow(pct)
    }
    /// Bloc d'une instruction, valable à toute adresse.
    fn find_single(&mut self) -> Option<BlockFn> {
        let (pc, thumb) = (self.cpu.r[15], self.cpu.t != 0);
        let e = self.sys.maps[3][(pc >> 14) as usize];
        if e == SLOW {
            return None;
        }
        let word = self.sys.rd((e + (pc & 0x3FFF)) as usize, if thumb { 2 } else { 4 });
        Some(self.single(word, pc | thumb as u32))
    }
    fn single(&mut self, word: u32, pct: u32) -> BlockFn {
        let mut t = self.timing(pct);
        t.rel = true;
        let thumb = pct & 1 != 0;
        let key = Self::key(word, &t) | (t.rom as u64) << 45 | (thumb as u64) << 46 | (t.word as u64) << 47 | SINGLE;
        let i = (key ^ key >> 13 ^ key >> 34) as usize & (TABLE - 1);
        if let (k, Some(f)) = self.singles[i] {
            if k == key {
                return f;
            }
        }
        let f = match self.single_map.get(&key) {
            Some(&f) => f,
            None => {
                let start = self.prof.map(|_| std::time::Instant::now());
                let old = self.saved.get().get(&key).and_then(|l| l.first()).and_then(|s| self.jit.place(&s.code).ok());
                let f = match old {
                    Some(f) => {
                        self.jit.loaded += 1;
                        f
                    }
                    None => {
                        let b = recomp::build_timed(&*self.jit.isa, &|_| Some(word), 0x4000_0000, thumb, false, None, 1, Some(t));
                        let (f, code) = self.jit.compile_code(0, b.func).unwrap_or_else(|e| panic!("instruction {word:08X} non traduite : {e}"));
                        self.saved.add(|m| m.entry(key).or_default().push(Saved { len: 0, est: 0, hash: 0, code: code.into(), f: Some(f) }));
                        f
                    }
                };
                if let (Some(p), Some(s)) = (&mut self.prof, start) {
                    p[0] += s.elapsed().as_nanos() as u64;
                    p[1] += 1;
                }
                f
            }
        };
        self.single_map.insert(key, f);
        self.singles[i] = (key, Some(f));
        f
    }
    /// Comme `find` pour un bloc entier, sans le traduire avant le seizième passage.
    fn find_warm(&mut self) -> Option<Slot> {
        let pct = self.cpu.r[15] | self.cpu.t;
        let s = self.slots[(pct >> 1) as usize & (TABLE - 1)];
        if s.pct == pct && s.gen == self.gen {
            return Some(s);
        }
        let key = Self::key(pct, &self.timing(pct));
        if !self.index.contains_key(&key) {
            let n = self.seen.entry(pct).or_insert(0);
            *n += 1;
            if *n < 16 {
                return None;
            }
        }
        self.find_slow(pct)
    }
    #[cold]
    fn find_slow(&mut self, pct: u32) -> Option<Slot> {
        let pc = pct & !1;
        let e = self.sys.maps[3][(pc >> 14) as usize];
        if e == SLOW {
            return None;
        }
        let t = self.timing(pct);
        let key = Self::key(pct, &t);
        let b = match self.index.get(&key) {
            Some(&b) => b,
            None => {
                let start = self.prof.map(|_| std::time::Instant::now());
                let b = self.translate(pct, e + (pc & 0x3FFF), e, key, &t);
                if let (Some(p), Some(s)) = (&mut self.prof, start) {
                    p[0] += s.elapsed().as_nanos() as u64;
                }
                b
            }
        };
        let b = &self.blocks[b as usize];
        let s = Slot { pct, gen: self.gen, est: b.est, f: Some(b.f) };
        self.slots[(pct >> 1) as usize & (TABLE - 1)] = s;
        Some(s)
    }
    fn translate(&mut self, pct: u32, off: u32, page: u32, key: u64, tm: &Timing) -> u32 {
        let pc = pct & !1;
        let thumb = pct & 1 != 0;
        // Code déjà traduit dont le contenu est le même.
        let mut found = None;
        if !self.verify {
            if let Some(list) = self.saved.get().get_mut(&key) {
                for s in list {
                    // SAFETY : arène de la machine.
                    let code = unsafe { std::slice::from_raw_parts(self.sys.base.add(off as usize), s.len as usize) };
                    if jit::hash_fast(code) == s.hash {
                        if s.f.is_none() {
                            s.f = self.jit.place(&s.code).ok();
                            self.jit.loaded += 1;
                        }
                        found = s.f.map(|f| (f, s.len, s.est));
                        break;
                    }
                }
            }
        }
        let (f, len, est) = match found {
            Some(x) => x,
            None => {
                let m = &self.sys;
                let size = if thumb { 2 } else { 4 };
                let code = |a: u32| (a >> 14 == pc >> 14).then(|| m.rd((page + (a & 0x3FFF)) as usize, size));
                // Littéraux en direct (hors BIOS : protégé).
                let lit = (!self.verify && m.maps[0][(pc >> 14) as usize] == page).then_some((pc & !0x3FFF, page));
                let mut limit = LIMIT;
                let (f, bytes, len, est) = loop {
                    let b = recomp::build_timed(&*self.jit.isa, &code, pc, thumb, false, lit, limit, Some(*tm));
                    let len = b.end.wrapping_sub(pc);
                    match self.jit.compile_code(0, b.func) {
                        Ok((f, bytes)) => break (f, bytes, len, b.est),
                        Err(e) if limit == 1 => panic!("bloc {pc:08X} non traduit : {e}"),
                        Err(_) => limit /= 2,
                    }
                };
                if !self.verify {
                    let hash = jit::hash_fast(&self.sys.bytes()[off as usize..(off + len) as usize]);
                    self.saved.add(|m| m.entry(key).or_default().push(Saved { len, est, hash, code: bytes.into(), f: Some(f) }));
                }
                (f, len, est)
            }
        };
        let b = self.blocks.len() as u32;
        self.blocks.push(Block { key, off, len, est, f, alive: true });
        self.index.insert(key, b);
        let (r0, r1) = ((off >> REGION) as usize, ((off + len.max(1) - 1) >> REGION) as usize);
        self.regions[r0].push(b);
        if r1 != r0 {
            self.regions[r1].push(b);
        }
        self.mark(b);
        b
    }

    fn code_file(dir: Option<&Path>) -> Option<PathBuf> {
        dir.map(|d| d.join(format!("gba-code-{}.bin", std::env::consts::ARCH)))
    }
    fn kept(dir: Option<&Path>, rom_hash: u64) -> Kept<HashMap<u64, Vec<Saved>>> {
        Kept::new(Self::code_file(dir), HashMap::new(), move |m: &HashMap<u64, Vec<Saved>>| {
            let mut out = Vec::new();
            out.extend_from_slice(&version().to_le_bytes());
            out.extend_from_slice(&rom_hash.to_le_bytes());
            for (key, list) in m {
                for s in list {
                    out.extend_from_slice(&key.to_le_bytes());
                    out.extend_from_slice(&s.len.to_le_bytes());
                    out.extend_from_slice(&s.est.to_le_bytes());
                    out.extend_from_slice(&s.hash.to_le_bytes());
                    out.extend_from_slice(&(s.code.len() as u32).to_le_bytes());
                    out.extend_from_slice(&s.code);
                }
            }
            out
        })
    }
    fn load_code(&mut self) {
        let Some(d) = Self::code_file(self.dir.as_deref()).and_then(|p| std::fs::read(p).ok()) else { return };
        let u32_at = |p: usize| d.get(p..p + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let u64_at = |p: usize| d.get(p..p + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
        if u64_at(0) != Some(version()) || u64_at(8) != Some(self.rom_hash) {
            return;
        }
        let mut p = 16;
        while let (Some(key), Some(len), Some(est), Some(hash), Some(n)) = (u64_at(p), u32_at(p + 8), u32_at(p + 12), u64_at(p + 16), u32_at(p + 24)) {
            let Some(code) = d.get(p + 28..p + 28 + n as usize) else { break };
            self.saved.get().entry(key).or_default().push(Saved { len, est, hash, code: code.into(), f: None });
            p += 28 + n as usize;
        }
    }
    fn save_code(&mut self) {
        self.saved.save();
    }

    // --- Exécution ---

    /// Accès en direct, ou tous par les routines.
    fn set_maps(&mut self, slow: bool) {
        let maps = [0, 1, 2].map(|k| if slow { self.slow_map.as_ptr() } else { self.sys.maps[k].as_ptr() });
        [self.cpu.read_map, self.cpu.write_map, self.cpu.write8_map] = maps;
    }
    /// Saut payé : deux mots de code lus à l'arrivée, préchargement reparti.
    fn refill(&mut self) {
        let t = self.timing(self.cpu.r[15] | self.cpu.t);
        self.sys.t += (t.n + t.s) as u64;
        self.cpu.lead = if t.prefetch { -(t.s as i32) as u32 } else { 0 };
    }
    /// Cycles pris par un DMA : le préchargement a continué, ou a été coupé.
    fn after_dma(&mut self) {
        let n = std::mem::take(&mut self.sys.stolen);
        let cart = std::mem::take(&mut self.sys.dma_cart);
        let t = self.timing(self.cpu.r[15] | self.cpu.t);
        if t.prefetch {
            if cart {
                // Coupé au dernier cycle d'un demi-mot : un cycle perdu.
                let l = self.cpu.lead as i32 + self.sys.dma_lead as i32;
                let h = if self.cpu.t != 0 { t.s } else { t.s / 2 } as i32;
                self.sys.t += (l < t.cap(self.cpu.t != 0) && (l + 1).rem_euclid(h) == 0) as u64;
            }
            self.cpu.lead = if cart { -(t.n as i32) } else { (self.cpu.lead as i32 + n as i32).min(t.cap(self.cpu.t != 0)) } as u32;
        } else if t.rom && cart {
            self.cpu.lead = 1;
        }
    }

    /// Accès après l'échéance d'un événement : un DMA passe d'abord, le processeur attend.
    fn due(&mut self) {
        if self.sys.next < self.sys.t {
            let t = self.sys.t;
            self.sys.t = t - 1;
            let before = self.sys.stolen;
            self.sys.events();
            self.sys.dma_first = self.sys.stolen != before;
            self.t0 += self.sys.t - (t - 1);
            self.sys.t += 1;
        }
    }

    /// Un bloc, ou une attente jusqu'au prochain événement.
    fn step(&mut self) {
        if self.sys.t >= self.sys.next {
            self.sys.thumb = self.cpu.t != 0;
            self.sys.at = self.cpu.r[15].wrapping_sub(if self.sys.thumb { 2 } else { 4 });
            self.sys.events();
            if self.sys.stolen != 0 {
                self.after_dma();
            }
        }
        if self.sys.halted {
            self.sys.t = self.sys.t.max(self.sys.next);
            return;
        }
        self.sys.t += std::mem::take(&mut self.sys.woken);
        let masked = self.cpu.ctl & 0x80 != 0;
        if !masked && self.sys.irq_at <= self.sys.t {
            // Un mot de code lu pour rien, puis le vecteur.
            let t = self.timing(self.cpu.r[15] | self.cpu.t);
            self.sys.t += if t.prefetch { 1.max(-(self.cpu.lead as i32)) as u64 } else { t.s as u64 };
            self.cpu.take_irq();
            self.sys.update_irq();
            self.refill();
            return;
        }
        if !self.sys.dirty_code.is_empty() {
            self.forget_dirty();
        }
        if self.sys.wait_dirty {
            self.sys.wait_dirty = false;
            self.cpu.wait = self.sys.wait;
            self.gen += 1;
        }
        // Un bloc entier peut dépasser un événement sans effet sur le processeur (registres et images restent
        // exacts : voir `due`) ; les autres l'arrêtent au bon cycle.
        let mut limit = self.sys.hard();
        if !masked {
            limit = limit.min(self.sys.irq_at);
        }
        let left = limit.saturating_sub(self.sys.t);
        // Milieu de bloc (après une interruption ou un bloc d'une instruction) : pas de nouveau bloc entier
        // tant que l'endroit n'est pas fréquent.
        let mut s = match if self.middle { self.find_warm() } else { self.find() } {
            Some(s) => s,
            None if self.middle && self.sys.maps[3][(self.cpu.r[15] >> 14) as usize] != SLOW => Slot { est: u32::MAX, ..EMPTY },
            None => {
                self.lost();
                return;
            }
        };
        let mut slow = false;
        // Code réécrit trop tard : les deux instructions déjà lues passent telles quelles.
        let mut old = None;
        if self.sys.pipe_left > 0 {
            let pc = self.cpu.r[15];
            old = self.sys.pipe.iter().find(|p| p.0 == pc).map(|p| p.1);
            s.f = None;
        }
        if s.f.is_none() || s.est as u64 > left {
            let Some(one) = (match old {
                Some(word) => Some(self.single(word, self.cpu.r[15] | self.cpu.t)),
                None => self.find_single(),
            }) else {
                self.lost();
                return;
            };
            s.f = Some(one);
            self.cpu.budget = 0;
            self.singles_run += 1;
            // DMA prêt à partir : il passe avant les accès de cette instruction, tous par les routines.
            slow = !self.verify && self.sys.dma_next() <= self.sys.next;
        } else {
            self.cpu.budget = (left - s.est as u64).min(self.sys.next - self.sys.t).min(1 << 20) as u32 + 1;
        }
        if self.trace {
            let a = &self.cpu;
            eprintln!("{:8} {:08X} {} {:08X?} {:08X} {}", self.sys.t, a.r[15], a.t, &a.r[..15], a.cpsr(), a.lead as i32);
        }
        self.blocks_run += 1;
        self.t0 = self.sys.t;
        let start = self.cpu.r[15];
        let f = s.f.unwrap();
        if slow {
            self.set_maps(true);
        }
        let r = if self.verify {
            self.run_verified(f)
        } else {
            // SAFETY : bloc traduit pour ce processeur.
            unsafe { f(&mut self.cpu as *mut Arm as *mut u8) }
        };
        if slow {
            self.set_maps(false);
        }
        self.sys.t = self.t0 + (r & !PENDING_BIT) as u64;
        if start < 0x4000 && self.cpu.r[15] >= 0x4000 {
            self.sys.bios_latch = self.sys.rd((self.cpu.at + 8 & 0x3FFC) as usize, 4);
        }
        if self.sys.pipe_left > 0 {
            self.sys.pipe_left -= 1;
            if self.sys.pipe_left == 0 || self.cpu.lead == LEAD_JUMP {
                self.sys.pipe_left = 0;
                self.sys.pipe.clear();
            }
        }
        self.middle = self.cpu.budget == 0 && self.cpu.lead != LEAD_JUMP;
        if r & PENDING_BIT != 0 {
            self.middle |= self.cpu.pending == P_RESTORE;
            if self.cpu.pending == P_SWI && self.hle {
                self.cpu.pending = 0;
                self.swi();
                self.cpu.lead = LEAD_JUMP;
            } else {
                self.cpu.do_pending();
            }
        }
        if self.cpu.lead == LEAD_JUMP {
            self.sys.stolen = 0;
            self.sys.dma_cart = false;
            self.refill();
        } else if self.sys.stolen != 0 {
            self.after_dma();
        }
    }
    /// Code hors de toute mémoire : le processeur est arrêté.
    #[cold]
    fn lost(&mut self) {
        let a = &self.cpu;
        if !self.dead {
            eprintln!("saut hors mémoire en {:08X} (LR {:08X}), registres {:08X?}", a.r[15], a.r[14], a.r);
        }
        self.dead = true;
        self.sys.t = self.sys.t.max(self.sys.next);
    }

    /// Essais : le bloc avec tous ses accès par les routines (notés), puis l'interpréteur sur le journal.
    fn run_verified(&mut self, f: BlockFn) -> u32 {
        let mut reference = self.cpu.clone();
        let tm = self.timing(reference.r[15] | reference.t);
        self.log.clear();
        // SAFETY : bloc traduit pour ce processeur.
        let r = unsafe { f(&mut self.cpu as *mut Arm as *mut u8) };
        let cycles = r & !PENDING_BIT;
        let mut got = self.cpu.clone();
        if r & PENDING_BIT != 0 {
            if got.pending == P_SWI && self.hle {
                return r;
            }
            got.do_pending();
        }
        let start = reference.r[15];
        let mut clock = time::Clock::new(tm, reference.t != 0, reference.lead, self.cpu.wait);
        let mut bus = Replay { log: &self.log, pos: 0, error: None, sys: &self.sys, data: Vec::new() };
        let mut steps = 0;
        while clock.cycles < cycles && steps < 100_000 {
            time::step(&mut reference, &mut bus, &mut clock);
            steps += 1;
        }
        let mut why = bus.error.take();
        if bus.pos != self.log.len() {
            why.get_or_insert(format!("{} accès au lieu de {}", bus.pos, self.log.len()));
        }
        let regs = |a: &Arm| (a.r, a.cpsr(), a.usr, a.fiq, a.bank, a.spsr);
        if why.is_none() && (regs(&got) != regs(&reference) || clock.cycles != cycles || clock.lead() != got.lead) {
            why = Some(format!(
                "interpréteur {:08X?} {:08X} ({}, {})\n  traduit {:08X?} {:08X} ({cycles}, {}) {tm:?}",
                reference.r,
                reference.cpsr(),
                clock.cycles,
                clock.lead() as i32,
                got.r,
                got.cpsr(),
                got.lead as i32
            ));
        }
        if let Some(w) = why {
            self.mismatches += 1;
            if self.report.len() < 20 {
                self.report.push(format!("bloc {start:08X} : {w}"));
            }
        }
        r
    }

    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }
    fn write_save(&mut self) {
        let path = self.save_path();
        let s = &mut self.sys.save;
        if s.dirty && !s.data.is_empty() {
            if let Some(p) = path {
                s.dirty = std::fs::write(p, &s.data).is_err();
            }
        }
    }
}

impl Machine for Gba {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: ppu::W as u32, height: ppu::H as u32, fps: CLOCK / FRAME, sample_rate: apu::RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.sys.keys = !(buttons as u16) & 0x3FF;
        self.sys.check_keys();
        self.sys.rtc.elapsed = (self.sys.t as f64 / CLOCK) as u64;
        self.sys.frame_done = false;
        while !self.sys.frame_done {
            self.step();
        }
        self.frames += 1;
        if self.frames % 120 == 0 && self.sys.save.dirty {
            self.write_save();
        }
    }
    fn frame(&self) -> &[u32] {
        &self.sys.ppu.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.sys.apu.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        (!self.sys.save.data.is_empty()).then(|| self.sys.save.data.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        self.sys.save.load(data);
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.write_save();
        self.save_code();
    }
    fn stats(&self) -> String {
        let s = &self.sys;
        format!(
            "GBA « {} » : {} images, BIOS {} ; blocs exécutés {} (dont {} d'une instruction), {} traduits, {} relus ; PC {:08X} ; sauvegarde {:?} ({} octets){} ; DISPCNT {:04X}, WAITCNT {:04X}{}",
            self.title,
            self.frames,
            if self.hle { "remplacé" } else { "de la console" },
            self.blocks_run,
            self.singles_run,
            self.jit.compiled,
            self.jit.loaded,
            self.cpu.r[15],
            s.save.kind,
            s.save.data.len(),
            if s.rtc.present { ", horloge" } else { "" },
            s.ppu.dispcnt,
            s.waitcnt,
            if s.irq_at != NEVER { " (interruption en attente)" } else { "" },
        ) + &self.prof.map_or(String::new(), |p| format!(" ; traduction {} ms, dont {} blocs d'une instruction ; images {} ms", p[0] / 1_000_000, p[1], s.prof / 1_000_000))
    }
    fn set_verify(&mut self, on: bool) {
        self.verify = on;
        self.set_maps(on);
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} blocs différents de l'interpréteur sur {}", self.mismatches, self.blocks_run)];
        v.extend(self.report.clone());
        v
    }
}
