//! Nintendo DS : ARM946E-S (67 MHz) et ARM7TDMI (33,5 MHz) recompilés, deux moteurs 2D, 3D, son.
//!
//! - `mem` : arène, tables de pages, banques de VRAM ; `bus` : registres, DMA, minuteries, FIFO ;
//! - `gpu2d`, `geom`, `raster` : image ; `spu` : son ; `cart`, `spi` : cartouche, micrologiciel, horloge ;
//! - `bios` : appels du BIOS sans les fichiers de la console (repli).
//!
//! Démarrage direct : la carte est lue déjà déchiffrée, aucune clé. BIOS : `bios7.bin` et `bios9.bin` du
//! dossier donné par `set_bios_dir` (ou NDS_BIOS), sinon du dossier du jeu ou de son parent ; sans eux,
//! `bios` les remplace.
//!
//! Boutons : bits 0-9 A, B, Select, Start, droite, gauche, haut, bas, R, L ; 10 X ; 11 Y ; 12 stylet posé,
//! x en 13-20, y en 21-28 (écran du bas) ; 29 console fermée.
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::arm::recomp::{self, MAX_INSTRUCTIONS};
use crate::arm::{Arm, Bus, PENDING_BIT, P_SWI, SLOW, SVC, SYS};
use crate::jit::kept::Kept;
use crate::jit::{self, BlockFn, Jit, KeyHasher};
use crate::system::{Machine, SystemInfo};

mod bios;
mod bus;
mod cart;
mod geom;
mod gpu2d;
mod mem;
pub mod gpu3d;
mod raster;
mod spi;
mod spu;

use bus::{Sys, IRQ_HBLANK, IRQ_VBLANK, IRQ_VCOUNT, NEVER};

const LINE: u64 = 2130;
const HBLANK: u64 = 1606;
const LINES: u16 = 263;
const CLOCK: f64 = 33_513_982.0;
/// Tranche d'alternance des deux processeurs, en cycles de bus.
const SLICE: u64 = 96;
const TABLE: usize = 1 << 14;
/// Régions de l'arène (1 Ko) pour retrouver les blocs d'une adresse.
const REGION: u32 = 10;

static BIOS_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Dossier de `bios7.bin` et `bios9.bin` (à appeler avant d'ouvrir un jeu).
pub fn set_bios_dir(dir: Option<&Path>) {
    *BIOS_DIR.lock().unwrap() = dir.map(Path::to_path_buf);
}

#[derive(Clone, Copy)]
struct Slot {
    key: u32,
    gen: u32,
    f: Option<BlockFn>,
}

struct Block {
    key: u64,
    off: u32,
    len: u32,
    f: BlockFn,
    alive: bool,
}

/// Code traduit d'une partie précédente : longueur et empreinte du code ARM, octets.
#[derive(Clone)]
struct Saved {
    len: u32,
    hash: u64,
    code: Arc<[u8]>,
}

/// Journal des accès d'un bloc (mode de vérification).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Access {
    Read(u32, u32, u32),
    Write(u32, u32, u32),
    Mrc(u32, u32),
    Mcr(u32, u32),
}

pub struct Nds {
    cpu: [Arm; 2],
    sys: Sys,
    raster: raster::Raster,
    /// Moteur 3D sur le processeur graphique (None : dessin logiciel).
    gpu3d: Option<gpu3d::Gpu3d>,
    jit: Jit,
    slots: [Vec<Slot>; 2],
    gen: u32,
    blocks: Vec<Block>,
    index: HashMap<u64, u32, BuildHasherDefault<KeyHasher>>,
    regions: Vec<Vec<u32>>,
    saved: Kept<HashMap<u64, Vec<Saved>>>,
    /// Temps de chaque processeur, dans ses propres cycles.
    time: [u64; 2],
    now: u64,
    line_start: u64,
    in_hblank: bool,
    frame_done: bool,
    hle: [bool; 2],
    dir: Option<PathBuf>,
    rom_hash: u64,
    blocks_run: [u64; 2],
    cycles: [u64; 2],
    frames: u64,
    verify: bool,
    slow_map: Vec<u32>,
    log: Vec<Access>,
    mismatches: u64,
    report: Vec<String>,
    dead: [bool; 2],
    title: String,
    trace: bool,
    /// Temps passé (ns) : images 2D, attente de la 3D, son, lancement de la 3D ; NDS_PROFILE.
    prof: Option<[u64; 4]>,
    /// Attente d.interruption du BIOS remplacé en cours (adresse de retour).
    waiting: [u32; 2],
}

// SAFETY : les pointeurs (arène, tables) désignent la mémoire de la machine.
unsafe impl Send for Nds {}

fn nds<'a>(c: *mut Arm) -> &'a mut Nds {
    // SAFETY : `owner` est la machine (dans une Box) qui possède ce processeur.
    unsafe { &mut *((*c).owner as *mut Nds) }
}
/// Numéro du processeur ; l'instant de l'accès est mis à jour.
fn at(c: *mut Arm) -> (&'static mut Nds, usize) {
    let n = nds(c);
    // SAFETY : voir `nds`.
    let i = unsafe { !(*c).v5 } as usize;
    n.sys.t = if i == 0 { (n.time[0] + n.cpu[0].now as u64) >> 1 } else { n.time[1] + n.cpu[1].now as u64 };
    (n, i)
}
extern "C" fn h_read(c: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    let (n, i) = at(c);
    let v = n.sys.read(i, a, size);
    if n.verify {
        n.log.push(Access::Read(a, size, v));
    }
    v
}
extern "C" fn h_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    let (n, i) = at(c);
    if n.verify {
        n.log.push(Access::Write(a, size, v));
    }
    n.sys.write(i, a, size, v);
    n.sys.stop[i] as u32
}
extern "C" fn h_ldm(c: *mut Arm, a: u32, count: u32, _: u32) -> u32 {
    for k in 0..count {
        let v = h_read(c, a.wrapping_add(4 * k), 4, 0);
        // SAFETY : processeur du bloc en cours.
        unsafe { (*c).tmp[k as usize] = v };
    }
    0
}
extern "C" fn h_stm(c: *mut Arm, a: u32, count: u32, _: u32) -> u32 {
    let mut r = 0;
    for k in 0..count {
        // SAFETY : processeur du bloc en cours.
        let v = unsafe { (*c).tmp[k as usize] };
        r |= h_write(c, a.wrapping_add(4 * k), 4, v);
    }
    r
}
extern "C" fn h_mrc(c: *mut Arm, reg: u32, _: u32, _: u32) -> u32 {
    let (n, _) = at(c);
    let v = n.cp15_get(reg);
    if n.verify {
        n.log.push(Access::Mrc(reg, v));
    }
    v
}
extern "C" fn h_mcr(c: *mut Arm, reg: u32, v: u32, _: u32) -> u32 {
    let (n, i) = at(c);
    if n.verify {
        n.log.push(Access::Mcr(reg, v));
    }
    n.cp15_set(reg, v);
    n.sys.stop[i] as u32
}

/// Accès de l'interpréteur de référence rejoués d'après le journal du bloc traduit.
struct Replay<'a> {
    log: &'a [Access],
    pos: usize,
    error: Option<String>,
    sys: &'a Sys,
    cpu: usize,
}
impl Replay<'_> {
    fn next(&mut self, what: Access) -> u32 {
        let got = self.log.get(self.pos).copied();
        self.pos += 1;
        match (got, what) {
            (Some(Access::Read(a, s, v)), Access::Read(b, t, _)) if (a, s) == (b, t) => v,
            (Some(Access::Mrc(a, v)), Access::Mrc(b, _)) if a == b => v,
            (Some(x), y) if x == y => 0,
            (g, w) => {
                self.error.get_or_insert(format!("accès {w:X?}, journal {g:X?}"));
                0
            }
        }
    }
}
impl Bus for Replay<'_> {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        self.next(Access::Read(a, size, 0))
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        self.next(Access::Write(a, size, v));
    }
    fn fetch(&mut self, a: u32, thumb: bool) -> u32 {
        let e = self.sys.mem.maps[self.cpu][3][(a >> 14) as usize];
        if e == SLOW {
            return 0;
        }
        self.sys.mem.rd((e + (a & 0x3FFF)) as usize, if thumb { 2 } else { 4 })
    }
    fn cp15_read(&mut self, _: &mut Arm, reg: u32) -> u32 {
        self.next(Access::Mrc(reg, 0))
    }
    fn cp15_write(&mut self, cpu: &mut Arm, reg: u32, v: u32) {
        if reg >> 8 == 7 && reg != 0x704 && reg != 0x782 {
            return;
        }
        self.next(Access::Mcr(reg, v));
        if reg == 0x100 {
            apply_control(cpu, v);
        }
    }
}

/// Effets du registre de contrôle de CP15 sur le processeur.
fn apply_control(cpu: &mut Arm, v: u32) {
    cpu.vectors = if v & 1 << 13 != 0 { 0xFFFF_0000 } else { 0 };
    cpu.interwork = (v & 1 << 15 == 0) as u32;
}

/// Sources dont dépend le code traduit : un cache d'une autre version est ignoré.
fn version() -> u64 {
    let s = concat!(include_str!("../arm/recomp.rs"), include_str!("../arm/decode.rs"), include_str!("../arm/mod.rs"), include_str!("mem.rs"));
    jit::hash(s.as_bytes())
}

impl Nds {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Nds>, String> {
        if rom.len() < 0x200 {
            return Err("jeu DS trop court".into());
        }
        let w = |o: usize| u32::from_le_bytes(rom[o..o + 4].try_into().unwrap());
        let (off9, size9, off7, size7) = (w(0x20) as usize, w(0x2C) as usize, w(0x30) as usize, w(0x3C) as usize);
        if off9 + size9 > rom.len() || off7 + size7 > rom.len() {
            return Err("en-tête de jeu DS incohérent".into());
        }
        // Zone sécurisée encore chiffrée : pas de déchiffrement ici. Dans une copie déchiffrée, les deux
        // premiers mots valent E7FFDEFF (ou la zone est absente : programme libre).
        if off9 == 0x4000 && w(0x4000) != 0xE7FF_DEFF && w(0x4000) != 0 && w(0x24) >= 0x0200_0800 && size9 > 0x800 && entropy(&rom[0x4000..0x4800]) > 7.0 {
            return Err("jeu DS chiffré : il faut une copie déjà déchiffrée".into());
        }
        let title = String::from_utf8_lossy(&rom[0..12]).trim_end_matches('\0').to_string();
        let rom_hash = jit::hash_fast(&rom[..rom.len().min(1 << 20)]) ^ rom.len() as u64;
        // Sans les optimisations de Cranelift : traduit plus vite, code aussi rapide ici.
        let jit = Jit::with_opt(dir.filter(|_| cfg!(unix)), rom_hash, "none")?;
        let mut m = Box::new(Nds {
            cpu: [Arm::new(true), Arm::new(false)],
            sys: Sys::new(rom),
            raster: raster::Raster::new(),
            gpu3d: None,
            jit,
            slots: [(); 2].map(|_| vec![Slot { key: 1, gen: 0, f: None }; TABLE]),
            gen: 1,
            blocks: Vec::new(),
            index: HashMap::default(),
            regions: vec![Vec::new(); (mem::ARENA >> REGION) + 1],
            saved: Self::kept(dir, rom_hash),
            time: [0; 2],
            now: 0,
            line_start: 0,
            in_hblank: false,
            frame_done: false,
            hle: [false; 2],
            dir: dir.map(Path::to_path_buf),
            rom_hash,
            blocks_run: [0; 2],
            cycles: [0; 2],
            frames: 0,
            verify: false,
            slow_map: Vec::new(),
            log: Vec::new(),
            mismatches: 0,
            report: Vec::new(),
            dead: [false; 2],
            title,
            trace: std::env::var("NDS_TRACE").is_ok(),
            prof: std::env::var("NDS_PROFILE").is_ok().then_some([0; 4]),
            waiting: [0; 2],
        });
        let owner = &*m as *const Nds as usize;
        for c in 0..2 {
            let maps = [0, 1, 2].map(|k| m.sys.mem.maps[c][k].as_ptr());
            let (arena, code_map) = (m.sys.mem.base, m.sys.mem.code_map.as_mut_ptr());
            let a = &mut m.cpu[c];
            a.owner = owner;
            [a.read_map, a.write_map, a.write8_map] = maps;
            a.arena = arena;
            a.code_map = code_map;
            a.helpers = [
                h_read as *const () as usize,
                h_write as *const () as usize,
                h_ldm as *const () as usize,
                h_stm as *const () as usize,
                h_mrc as *const () as usize,
                h_mcr as *const () as usize,
                recomp::h_psr as *const () as usize,
                recomp::h_user as *const () as usize,
            ];
        }
        if !cfg!(test) && std::env::var("NDS_GPU").as_deref() != Ok("0") {
            if let Err(e) = m.enable_gpu(&gpu3d::Opts::from_env()) {
                gpu3d::log(&format!("[ds] dessin logiciel de la 3D : {e}"));
            }
        }
        m.load_bios();
        m.load_code();
        m.boot((off9, size9), (off7, size7));
        if let Some(d) = m.save_path().and_then(|p| std::fs::read(p).ok()) {
            m.load_ram(&d);
        }
        Ok(m)
    }

    fn load_bios(&mut self) {
        let mut dirs: Vec<PathBuf> = Vec::new();
        dirs.extend(BIOS_DIR.lock().unwrap().clone());
        dirs.extend(std::env::var("NDS_BIOS").ok().map(PathBuf::from));
        if let Some(d) = &self.dir {
            dirs.push(d.clone());
            dirs.extend(d.parent().map(Path::to_path_buf));
        }
        for (c, name, size, at) in [(0usize, "bios9.bin", 0x1000usize, mem::BIOS9), (1, "bios7.bin", 0x4000, mem::BIOS7)] {
            let data = dirs.iter().find_map(|d| std::fs::read(d.join(name)).ok().filter(|b| b.len() == size));
            self.hle[c] = data.is_none();
            let data = data.unwrap_or_else(|| bios::stub(c));
            self.sys.mem.bytes_mut()[at as usize..at as usize + data.len()].copy_from_slice(&data);
        }
    }

    /// Démarrage direct : état laissé par le micrologiciel au lancement d'un jeu.
    fn boot(&mut self, s9: (usize, usize), s7: (usize, usize)) {
        let h: Vec<u8> = self.sys.cart.rom[..0x200].to_vec();
        let w = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
        self.sys.mem.set_wramcnt(3);
        self.cp15_set(0x910, 0x0300_000A);
        self.cp15_set(0x911, 0x0000_0020);
        self.cp15_set(0x100, 0x0005_2078);
        for (cpu, (off, size), base) in [(0, s9, w(0x28)), (1, s7, w(0x38))] {
            for i in (0..size).step_by(4) {
                let r = &self.sys.cart.rom;
                let v = (0..4).fold(0u32, |v, k| v | (*r.get(off + i + k).unwrap_or(&0) as u32) << (8 * k));
                self.sys.write(cpu, base.wrapping_add(i as u32), 4, v);
            }
        }
        let id = self.sys.cart.chip_id;
        let mut put = |o: usize, v: &[u8]| self.sys.mem.bytes_mut()[0x3F_F000 + o..0x3F_F000 + o + v.len()].copy_from_slice(v);
        for o in [0x800, 0x804, 0xC00, 0xC04] {
            put(o, &id.to_le_bytes());
        }
        for o in [0x808, 0xC08] {
            put(o, &h[0x15E..0x160]);
            put(o + 2, &h[0x6C..0x6E]);
        }
        put(0x850, &0x5835u16.to_le_bytes());
        put(0xC10, &0x5835u16.to_le_bytes());
        put(0xC30, &0xFFFFu16.to_le_bytes());
        put(0xC40, &1u16.to_le_bytes());
        put(0xE00, &h[..0x170]);
        let user: Vec<u8> = self.sys.spi.firmware[0x3_FE00..0x3_FE70].to_vec();
        self.sys.mem.bytes_mut()[0x3F_FC80..0x3F_FCF0].copy_from_slice(&user);
        for (c, entry, sp, irq, svc) in [(0, w(0x24), 0x0300_2F7C, 0x0300_3F80, 0x0300_3FC0), (1, w(0x34), 0x0380_FD80, 0x0380_FF80, 0x0380_FFC0)] {
            let a = &mut self.cpu[c];
            a.switch_mode(SVC);
            a.r[13] = svc;
            a.switch_mode(crate::arm::IRQ);
            a.r[13] = irq;
            a.switch_mode(SYS);
            a.ctl = SYS;
            a.r[13] = sp;
            a.r[12] = entry;
            a.r[14] = entry;
            a.r[15] = entry & !1;
            a.t = entry & 1;
        }
        self.sys.postflg = [1; 2];
        self.sys.vcount = 0;
        self.sys.cart.romctrl = 0;
        self.sys.mem.remapped = true;
    }

    // --- CP15 ---

    fn cp15_get(&self, reg: u32) -> u32 {
        match reg {
            0x000 | 0x003..=0x007 => 0x4105_9461,
            0x001 => 0x0F0D_2112,
            0x002 => 0x0014_0180,
            0x100 => self.sys.mem.cp15_ctl,
            0x910 => self.sys.mem.dtcm_reg,
            0x911 => self.sys.mem.itcm_reg,
            _ => 0,
        }
    }
    fn cp15_set(&mut self, reg: u32, v: u32) {
        match reg {
            0x100 => {
                self.sys.mem.cp15_ctl = v & 0x000F_F085 | 0x78;
                apply_control(&mut self.cpu[0], v);
                self.sys.mem.update_tcm();
                self.sys.stop[0] = true;
            }
            0x910 => {
                self.sys.mem.dtcm_reg = v & 0xFFFF_F03E;
                self.sys.mem.update_tcm();
                self.sys.stop[0] = true;
            }
            0x911 => {
                self.sys.mem.itcm_reg = v & 0x0000_003E;
                self.sys.mem.update_tcm();
                self.sys.stop[0] = true;
            }
            0x704 | 0x782 => {
                self.sys.halted[0] = true;
                self.sys.stop[0] = true;
                if self.sys.irq_pending(0) {
                    self.sys.halted[0] = false;
                }
            }
            _ => {}
        }
    }

    // --- Blocs ---

    fn forget_dirty(&mut self) {
        for (off, size) in std::mem::take(&mut self.sys.dirty_code) {
            self.invalidate(off, size);
        }
    }
    fn invalidate(&mut self, off: u32, size: u32) {
        let mut dead = Vec::new();
        for r in off.saturating_sub(4 * MAX_INSTRUCTIONS as u32) >> REGION..=off >> REGION {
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
                self.sys.mem.code_map[h as usize >> 3] &= !(1 << (h & 7));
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
        for h in x.off / 2..(x.off + x.len).div_ceil(2) {
            self.sys.mem.code_map[h as usize >> 3] |= 1 << (h & 7);
        }
    }
    fn key(c: usize, off: u32, pct: u32) -> u64 {
        (c as u64) << 63 | (off as u64) << 32 | pct as u64
    }

    fn find(&mut self, c: usize) -> Option<BlockFn> {
        let a = &self.cpu[c];
        let pct = a.r[15] | a.t;
        let s = &self.slots[c][(pct >> 1) as usize & (TABLE - 1)];
        if s.key == pct && s.gen == self.gen {
            return s.f;
        }
        self.find_slow(c, pct)
    }
    #[cold]
    fn find_slow(&mut self, c: usize, pct: u32) -> Option<BlockFn> {
        let pc = pct & !1;
        let e = self.sys.mem.maps[c][3][(pc >> 14) as usize];
        if e == SLOW {
            return None;
        }
        let off = e + (pc & 0x3FFF);
        let key = Self::key(c, off, pct);
        let f = match self.index.get(&key) {
            Some(&b) => self.blocks[b as usize].f,
            None => self.translate(c, pct, off, e, key),
        };
        self.slots[c][(pct >> 1) as usize & (TABLE - 1)] = Slot { key: pct, gen: self.gen, f: Some(f) };
        Some(f)
    }
    fn translate(&mut self, c: usize, pct: u32, off: u32, page: u32, key: u64) -> BlockFn {
        let pc = pct & !1;
        let thumb = pct & 1 != 0;
        // Code d'une partie précédente dont le contenu est le même.
        let mut found = None;
        if !self.verify {
            if let Some(list) = self.saved.get().get(&key) {
                for s in list {
                    let code = &self.sys.mem.bytes()[off as usize..(off + s.len) as usize];
                    if jit::hash_fast(code) == s.hash {
                        found = Some((s.len, s.code.clone()));
                        break;
                    }
                }
            }
        }
        let (f, len) = match found.and_then(|(len, code)| self.jit.place(&code).ok().map(|f| (f, len))) {
            Some(x) => {
                self.jit.loaded += 1;
                x
            }
            None => {
                let m = &self.sys.mem;
                let size = if thumb { 2 } else { 4 };
                let code = |a: u32| (a >> 14 == pc >> 14).then(|| m.rd((page + (a & 0x3FFF)) as usize, size));
                // Littéraux en direct si la page est la même pour les données.
                let lit = (!self.verify && m.maps[c][0][(pc >> 14) as usize] == page).then_some((pc & !0x3FFF, page));
                let mut limit = MAX_INSTRUCTIONS;
                let (f, bytes, len) = loop {
                    let b = recomp::build(&*self.jit.isa, &code, pc, thumb, c == 0, lit, limit);
                    let len = b.end.wrapping_sub(pc);
                    match self.jit.compile_code(0, b.func) {
                        Ok((f, bytes)) => break (f, bytes, len),
                        Err(e) if limit == 1 => panic!("ARM{} : bloc {pc:08X} non traduit : {e}", [9, 7][c]),
                        Err(_) => limit /= 2,
                    }
                };
                if !self.verify {
                    let hash = jit::hash_fast(&self.sys.mem.bytes()[off as usize..(off + len) as usize]);
                    self.saved.add(|m| m.entry(key).or_default().push(Saved { len, hash, code: bytes.into() }));
                }
                (f, len)
            }
        };
        let b = self.blocks.len() as u32;
        self.blocks.push(Block { key, off, len, f, alive: true });
        self.index.insert(key, b);
        let (r0, r1) = ((off >> REGION) as usize, ((off + len.max(1) - 1) >> REGION) as usize);
        self.regions[r0].push(b);
        if r1 != r0 {
            self.regions[r1].push(b);
        }
        self.mark(b);
        f
    }

    fn code_file(dir: Option<&Path>) -> Option<PathBuf> {
        dir.map(|d| d.join(format!("nds-code-{}.bin", std::env::consts::ARCH)))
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
        while let (Some(key), Some(len), Some(hash), Some(n)) = (u64_at(p), u32_at(p + 8), u64_at(p + 12), u32_at(p + 20)) {
            let Some(code) = d.get(p + 24..p + 24 + n as usize) else { break };
            self.saved.get().entry(key).or_default().push(Saved { len, hash, code: code.into() });
            p += 24 + n as usize;
        }
    }
    fn save_code(&mut self) {
        self.saved.save();
    }

    // --- Exécution ---

    /// Fait avancer un processeur jusqu'à `until` (cycles de bus).
    fn run_cpu(&mut self, c: usize, until: u64) {
        let sh = if c == 0 { 1 } else { 0 };
        let end = until << sh;
        while self.time[c] < end {
            if self.sys.halted[c] || self.dead[c] || (c == 0 && self.sys.gx.stalled()) {
                self.time[c] = end;
                break;
            }
            self.sys.stop[c] = false;
            if self.sys.irq_pending(c) && self.cpu[c].ctl & 0x80 == 0 {
                self.cpu[c].take_irq();
                self.time[c] += 3;
            }
            if !self.sys.dirty_code.is_empty() {
                self.forget_dirty();
            }
            if self.sys.mem.remapped {
                self.sys.mem.remapped = false;
                self.gen += 1;
            }
            let Some(f) = self.find(c) else {
                self.lost(c);
                break;
            };
            if self.trace {
                let a = &self.cpu[c];
                eprintln!("ARM{} {:08X} {} {:08X?} {:08X}", [9, 7][c], a.r[15], a.t, &a.r[..15], a.cpsr());
            }
            let budget = (end - self.time[c]).min(1 << 20) as u32;
            self.cpu[c].budget = budget;
            self.blocks_run[c] += 1;
            let r = if self.verify {
                self.run_verified(c, f)
            } else {
                // SAFETY : bloc traduit pour ce processeur.
                unsafe { f(&mut self.cpu[c] as *mut Arm as *mut u8) }
            };
            let n = (r & !PENDING_BIT) as u64;
            self.time[c] += n;
            self.cycles[c] += n;
            if r & PENDING_BIT != 0 {
                if self.cpu[c].pending == P_SWI && self.hle[c] {
                    self.cpu[c].pending = 0;
                    self.sys.t = self.time[c] >> sh;
                    self.hle_swi(c);
                } else {
                    self.cpu[c].do_pending();
                }
            }
            if self.sys.stolen[c] != 0 {
                self.time[c] += self.sys.stolen[c] << sh;
                self.sys.stolen[c] = 0;
            }
        }
    }
    /// Code hors de toute mémoire : le processeur est arrêté.
    #[cold]
    fn lost(&mut self, c: usize) {
        let a = &self.cpu[c];
        eprintln!("ARM{} : saut hors mémoire en {:08X} (LR {:08X}), registres {:08X?}", [9, 7][c], a.r[15], a.r[14], a.r);
        self.dead[c] = true;
    }

    /// Essais : le bloc avec tous ses accès par les routines (notés), puis l'interpréteur sur le journal.
    fn run_verified(&mut self, c: usize, f: BlockFn) -> u32 {
        let mut reference = self.cpu[c].clone();
        self.log.clear();
        // SAFETY : bloc traduit pour ce processeur.
        let r = unsafe { f(&mut self.cpu[c] as *mut Arm as *mut u8) };
        let cycles = r & !PENDING_BIT;
        let mut got = self.cpu[c].clone();
        if r & PENDING_BIT != 0 {
            if got.pending == P_SWI && self.hle[c] {
                return r;
            }
            got.do_pending();
        }
        let start = reference.r[15];
        let mut bus = Replay { log: &self.log, pos: 0, error: None, sys: &self.sys, cpu: c };
        let mut done = 0;
        while done < cycles {
            done += reference.step(&mut bus);
        }
        let mut why = bus.error.take();
        if bus.pos != self.log.len() {
            why.get_or_insert(format!("{} accès au lieu de {}", bus.pos, self.log.len()));
        }
        let regs = |a: &Arm| (a.r, a.cpsr(), a.usr, a.fiq, a.bank, a.spsr);
        if why.is_none() && (regs(&got) != regs(&reference) || done != cycles) {
            why = Some(format!("interpréteur {:08X?} {:08X} ({done})\n  traduit {:08X?} {:08X} ({cycles})", reference.r, reference.cpsr(), got.r, got.cpsr()));
        }
        if let Some(w) = why {
            self.mismatches += 1;
            if self.report.len() < 20 {
                self.report.push(format!("ARM{} bloc {start:08X} : {w}", [9, 7][c]));
            }
        }
        r
    }

    fn next_event(&self) -> u64 {
        let line = self.line_start + if self.in_hblank { LINE } else { HBLANK };
        line.min(self.sys.next_timer).min(self.sys.cart_ready)
    }

    fn step(&mut self) {
        let next = self.next_event().max(self.now);
        let idle = self.sys.halted[0] && self.sys.halted[1];
        let end = if idle { next } else { next.min(self.now + SLICE) };
        self.run_cpu(0, end);
        self.run_cpu(1, end);
        self.now = end;
        self.sys.t = end;
        self.sys.run_timers(end);
        if self.sys.cart_ready <= end {
            self.sys.cart_event();
        }
        let line = self.line_start + if self.in_hblank { LINE } else { HBLANK };
        if end >= line {
            self.sys.t = line;
            if self.in_hblank {
                self.line_start += LINE;
                self.in_hblank = false;
                self.start_line();
            } else {
                self.in_hblank = true;
                self.hblank();
            }
        }
        for c in 0..2 {
            self.time[c] += std::mem::take(&mut self.sys.stolen[c]) << (1 - c);
        }
    }

    fn start_line(&mut self) {
        self.sys.vcount = (self.sys.vcount + 1) % LINES;
        let t = self.prof.map(|_| std::time::Instant::now());
        self.sys.sync_sound();
        self.profile(2, t);
        let s = &mut self.sys;
        let v = s.vcount;
        for c in 0..2 {
            s.dispstat[c] &= !2;
            let target = s.dispstat[c] >> 8 | (s.dispstat[c] & 0x80) << 1;
            if target == v {
                s.dispstat[c] |= 4;
                if s.dispstat[c] & 0x20 != 0 {
                    s.irq(c, IRQ_VCOUNT);
                }
            } else {
                s.dispstat[c] &= !4;
            }
        }
        match v {
            0 => {
                let t = self.prof.map(|_| std::time::Instant::now());
                match self.gpu3d.as_mut().and_then(|g| g.wait()) {
                    Some(Ok(frame)) => self.raster.frame.copy_from_slice(&frame),
                    // Scène refusée par le processeur graphique : dessin logiciel.
                    Some(Err(())) => {
                        self.raster.launch();
                        self.raster.wait();
                        if let Some(g) = self.gpu3d.as_mut() {
                            g.put(&self.raster.frame);
                        }
                    }
                    None => self.raster.wait(),
                }
                self.profile(1, t);
                self.sys.gpu.frame_start();
            }
            192 => {
                for c in 0..2 {
                    self.sys.dispstat[c] |= 1;
                    if self.sys.dispstat[c] & 8 != 0 {
                        self.sys.irq(c, IRQ_VBLANK);
                    }
                }
                self.sys.gpu.capture_end();
                self.present();
                if self.sys.gx.vblank() {
                    self.sys.gx_resume();
                }
                self.sys.dma_trigger(0, 1);
                self.sys.dma_trigger(1, 1);
                self.frame_done = true;
            }
            215 => {
                let t = self.prof.map(|_| std::time::Instant::now());
                match self.gpu3d.as_mut() {
                    Some(g) => {
                        if self.raster.snapshot(&self.sys.gx, &self.sys.mem) {
                            g.start(&self.raster.polys, self.raster.regs.as_ref().unwrap(), &self.raster.vram, self.raster.dirty);
                        }
                    }
                    None => self.raster.start(&self.sys.gx, &self.sys.mem),
                }
                self.profile(3, t);
            }
            262 => {
                for c in 0..2 {
                    self.sys.dispstat[c] &= !1;
                }
            }
            _ => {}
        }
        // Début d'affichage (ARM9) : lignes 2 à 193.
        if (2..194).contains(&v) {
            self.sys.dma_trigger(0, 3);
        }
    }
    fn hblank(&mut self) {
        let v = self.sys.vcount as usize;
        if v < 192 {
            if self.sys.gpu.regs[0][2] & 3 == 3 {
                self.sys.dma_trigger(0, 4);
            }
            let t = self.prof.map(|_| std::time::Instant::now());
            let s = &mut self.sys;
            s.gpu.line(v, &mut s.mem, &s.pal, std::mem::take(&mut s.pal_dirty), &s.oam, &self.raster.frame[v * 256..v * 256 + 256]);
            self.profile(0, t);
        }
        for c in 0..2 {
            self.sys.dispstat[c] |= 2;
            if self.sys.dispstat[c] & 0x10 != 0 {
                self.sys.irq(c, IRQ_HBLANK);
            }
        }
        if v < 192 {
            self.sys.dma_trigger(0, 2);
        }
    }

    /// Dessin du moteur 3D sur le processeur graphique (Err : aucun utilisable, le dessin logiciel reste).
    pub fn enable_gpu(&mut self, o: &gpu3d::Opts) -> Result<(), String> {
        let g = gpu3d::Gpu3d::new(self.dir.as_deref(), o)?;
        gpu3d::log(&format!("[ds] 3D sur le processeur graphique : {}", g.name));
        self.gpu3d = Some(g);
        Ok(())
    }

    /// Fin d'image avec affichage sur le processeur graphique : image du processeur à l'échelle 1, composition
    /// refaite avec la couche 3D fine au-delà.
    fn present(&mut self) {
        let Some(g) = self.gpu3d.as_mut().filter(|g| g.viewing()) else { return };
        if g.k == 1 {
            g.upload(&self.sys.gpu.frame);
            return;
        }
        let n = 256 * 192 * 4 + 192 * 2;
        let mut next = g.layers_buf();
        next.resize(n, 0);
        match self.sys.gpu.layers.replace(next) {
            Some(l) => g.compose(l),
            // Première image à cette échelle : celle du processeur.
            None => g.upload(&self.sys.gpu.frame),
        }
    }

    fn profile(&mut self, k: usize, t: Option<std::time::Instant>) {
        if let (Some(p), Some(t)) = (&mut self.prof, t) {
            p[k] += t.elapsed().as_nanos() as u64;
        }
    }
    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }
}

fn entropy(d: &[u8]) -> f64 {
    let mut n = [0u32; 256];
    d.iter().for_each(|&b| n[b as usize] += 1);
    n.iter().filter(|&&c| c > 0).map(|&c| c as f64 / d.len() as f64).map(|p| -p * p.log2()).sum()
}

impl Machine for Nds {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 256, height: 384, fps: CLOCK / (LINE as f64 * LINES as f64), sample_rate: spu::RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.sys.keys = !(buttons as u16) & 0x3FF;
        let touch = buttons & 1 << 12 != 0;
        self.sys.extkeys = 0x3C | !(buttons >> 10) as u16 & 3 | if touch { 0 } else { 0x40 } | (buttons >> 22) as u16 & 0x80;
        self.sys.spi.touch = touch.then_some(((buttons >> 13) as u8, (buttons >> 21) as u8));
        self.sys.check_keys();
        self.sys.rtc.elapsed = (self.now as f64 / CLOCK) as u64;
        self.frame_done = false;
        while !self.frame_done {
            self.step();
        }
        self.frames += 1;
        if std::env::var("NDS_LOG_GPU").is_ok() {
            let g = &self.sys.gpu;
            let r = |e: usize, o: usize| g.reg16(e, o) as u32 | (g.reg16(e, o + 2) as u32) << 16;
            eprintln!("{} A {:08X} BG {:08X} {:08X} BLD {:08X} {:04X} CAP {:08X} MB {:04X} 3D {:04X} pow {:04X} vram {:02X?} B {:08X} BG {:08X} {:08X} BLD {:08X} {:04X} ; {} polys clear {:08X} swaps {}", self.frames, r(0, 0), r(0, 8), r(0, 12), r(0, 0x50), g.reg16(0, 0x54), r(0, 0x64), g.reg16(0, 0x6C), self.sys.gx.disp3dcnt, g.powcnt, self.sys.mem.vramcnt, r(1, 0), r(1, 8), r(1, 12), r(1, 0x50), g.reg16(1, 0x54), self.sys.gx.ready.len(), self.sys.gx.regs.clear_color, self.sys.gx.swaps);
        }
        if self.frames % 120 == 0 && self.sys.cart.backup.dirty {
            self.write_save();
        }
    }
    fn frame(&self) -> &[u32] {
        &self.sys.gpu.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.sys.spu.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        (!self.sys.cart.backup.data.is_empty()).then(|| self.sys.cart.backup.data.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        self.sys.cart.backup.load(data);
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.write_save();
        self.save_code();
        if let Some(g) = &self.gpu3d {
            g.save();
        }
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = self.gpu3d.as_mut() {
            g.k = k.clamp(1, gpu3d::MAX_K);
            self.sys.gpu.layers = None;
            // Image suivante refaite à la nouvelle échelle.
            self.raster.regs = None;
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        let v = self.gpu3d.as_mut().map(|g| g.view());
        if v.is_some() {
            self.raster.regs = None;
        }
        v
    }
    fn stats(&self) -> String {
        let a = &self.cpu;
        format!(
            "DS « {} » : {} images, BIOS {} ; blocs exécutés ARM9 {} ARM7 {}, {} traduits, {} relus ; cycles ARM9 {:.1} M, ARM7 {:.1} M ; PC {:08X} / {:08X} ; 3D : {} échanges, {} images, {} polygones{} ; DISPCNT {:02X?} {:02X?}{}{}",
            self.title,
            self.frames,
            if self.hle[0] || self.hle[1] { "remplacé" } else { "de la console" },
            self.blocks_run[0],
            self.blocks_run[1],
            self.jit.compiled,
            self.jit.loaded,
            self.cycles[0] as f64 / 1e6,
            self.cycles[1] as f64 / 1e6,
            a[0].r[15],
            a[1].r[15],
            self.sys.gx.swaps,
            self.raster.rendered,
            self.sys.gx.ready.len(),
            self.gpu3d.as_ref().map_or(String::new(), |g| format!(", dessin par {}{}", g.name, if self.prof.is_some() { format!(" ({})", g.stats()) } else { String::new() })),
            &self.sys.gpu.regs[0][..4],
            &self.sys.gpu.regs[1][..4],
            if self.sys.cart_ready != NEVER { " (carte occupée)" } else { "" },
            self.prof.map_or(String::new(), |p| format!(" ; 2D {} ms, attente 3D {} ms, son {} ms, préparation 3D {} ms", p[0] / 1_000_000, p[1] / 1_000_000, p[2] / 1_000_000, p[3] / 1_000_000)),
        )
    }
    fn set_verify(&mut self, on: bool) {
        self.verify = on;
        if on {
            self.slow_map = vec![SLOW; 1 << 18];
        }
        for c in 0..2 {
            let maps = [0, 1, 2].map(|k| if on { self.slow_map.as_ptr() } else { self.sys.mem.maps[c][k].as_ptr() });
            [self.cpu[c].read_map, self.cpu[c].write_map, self.cpu[c].write8_map] = maps;
        }
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} blocs différents de l'interpréteur sur {}", self.mismatches, self.blocks_run[0] + self.blocks_run[1])];
        v.extend(self.report.clone());
        v
    }
}

impl Nds {
    fn write_save(&mut self) {
        let b = &mut self.sys.cart.backup;
        if b.dirty && !b.data.is_empty() {
            if let Some(p) = self.dir.as_ref().map(|d| d.join("cartouche.sav")) {
                b.dirty = std::fs::write(p, &b.data).is_err();
            }
        }
    }
}
