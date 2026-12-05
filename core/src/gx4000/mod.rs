//! Amstrad GX4000 (matériel des CPC Plus, cartouches seulement) : Z80 recompilé (celui de la Mega Drive, en
//! mode exact, durées étirées à la microsecondes : timing.rs), ASIC avancé caractère par caractère (hw.rs).
//!
//! Le temps est compté en microsecondes. Un bloc s'arrête à la première instruction qui dépasse le prochain
//! début ou la prochaine fin de HSYNC, seuls moments où une interruption peut naître : elle est prise à
//! l'instruction près, comme sur la console.
//!
//! Blocs : ceux de la cartouche sous la clé (page, adresse), gardés dans le cache du jeu ; ceux de la mémoire
//! vive sous leur adresse, oubliés un par un quand leurs octets sont réécrits (pages de 256 octets retirées
//! des accès directs tant qu'elles portent du code) et repris sans retraduction si les mêmes octets reviennent.
use std::collections::HashMap;
use std::path::Path;

use crate::jit::{BlockFn, Jit};
use crate::md::z80::{self, BusZ80, Z80};
use crate::md::z80_recomp::{self, Opts, Stretch};
use crate::system::{Machine, SystemInfo};

mod cart;
mod hw;
mod psg;
#[cfg(test)]
mod tests;
mod timing;
use hw::{Area, Bus};

/// Image ordinaire : 312 lignes de 64 µs (50,08 Hz).
const FRAME: u64 = 312 * 64;
/// Clé d'un bloc en mémoire vive.
const VOLATILE: u32 = 0x8000_0000;
const NONE: (u32, usize) = (u32::MAX, 0);
const STRETCH: Stretch = Stretch { time: timing::nops, access: timing::access };
/// Traductions gardées pour une même adresse de la mémoire vive (code qui se réécrit).
const VARIANTS: usize = 16;
/// Instructions par bloc : peu, les blocs étant de toute façon coupés aux HSYNC (interruptions).
const BLOCK: usize = 16;
/// Avance sur laquelle la prochaine interruption est cherchée (microsecondes).
const HORIZON: u32 = 256;

struct Variant {
    bytes: Vec<u8>,
    /// Adresses des opérandes relus à l'exécution : leur valeur n'importe pas.
    dynamic: Vec<u16>,
    /// Rang de la traduction (voir `Gx4000::smc`).
    born: u32,
    f: usize,
    /// Bloc tout entier en mémoire vive : suivi par les écritures, retrouvé par la table rapide. Sinon (à
    /// cheval sur deux zones, ou dans les registres de l'ASIC) ses octets sont comparés à chaque passage.
    plain: bool,
}

#[repr(C)]
pub struct Gx4000 {
    z80: Z80,
    bus: Bus,
    jit: Jit,
    /// Accès directs du code recompilé : pages de 256 octets (0 : runtime).
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    /// Table rapide (clé, bloc) indexée par l'adresse.
    fast: Vec<(u32, usize)>,
    /// Octets de la mémoire vive qui portent du code traduit, et blocs (début, fin) de chaque page.
    code_map: Vec<bool>,
    page_blocks: Vec<Vec<(u16, u32)>>,
    /// Octets de code que le programme a réécrits (rang de la traduction en cours à la première fois, 0 :
    /// jamais) : comme opérandes, ils sont relus à l'exécution. Les traductions plus anciennes qui les
    /// figent sont jetées quand elles sont de nouveau touchées ; les plus récentes (code d'opération réécrit)
    /// sont gardées, pour le retour des mêmes octets.
    smc: Vec<u32>,
    stamp: u32,
    variants: HashMap<u16, Vec<Variant>>,
    /// Moment où une interruption peut naître (calculé à l'avance, refait quand le matériel est réécrit).
    event_at: u64,
    /// L'image précédente s'est terminée sur un VSYNC.
    synced: bool,
    blocks_run: u64,
    frames: u64,
    reused: u64,
    verify: bool,
    mismatches: u64,
    log: Vec<String>,
}

impl Gx4000 {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Gx4000>, String> {
        let cart = cart::load(&rom)?;
        // Empreinte : le jeu et les sources du traducteur (un cache d'un autre traducteur est ignoré).
        let version = crate::jit::hash(concat!(include_str!("mod.rs"), include_str!("timing.rs"), include_str!("../md/z80_recomp.rs")).as_bytes());
        // Sans optimisation de Cranelift : beaucoup de code en mémoire vive, traduit en cours de jeu.
        let jit = Jit::with_opt(dir, crate::jit::hash(&cart) ^ version, "fast")?;
        let mut m = Box::new(Gx4000 {
            z80: Z80::default(),
            bus: Bus::new(cart),
            jit,
            read_map: vec![0; 256],
            write_map: vec![0; 256],
            fast: vec![NONE; 0x10000],
            code_map: vec![false; 0x10000],
            page_blocks: vec![Vec::new(); 256],
            smc: vec![0; 0x10000],
            stamp: 1,
            variants: HashMap::new(),
            event_at: 0,
            synced: false,
            blocks_run: 0,
            frames: 0,
            reused: 0,
            verify: false,
            mismatches: 0,
            log: Vec::new(),
        });
        m.z80.exact = true;
        m.z80.read_map = m.read_map.as_ptr() as usize;
        m.z80.write_map = m.write_map.as_ptr() as usize;
        let h = &mut m.z80.helpers;
        h[z80_recomp::H_READ] = h_read as *const () as usize;
        h[z80_recomp::H_WRITE] = h_write as *const () as usize;
        h[z80_recomp::H_IN] = h_in as *const () as usize;
        h[z80_recomp::H_OUT] = h_out as *const () as usize;
        h[z80_recomp::H_DAA] = h_daa as *const () as usize;
        m.z80.reset();
        m.remap();
        Ok(m)
    }

    /// Page de la mémoire vive où le code recompilé peut écrire sans le runtime.
    fn write_ptr(&self, page: usize) -> usize {
        match self.bus.area((page << 8) as u16) {
            Area::Asic => 0,
            _ if !self.page_blocks[page].is_empty() => 0,
            _ => self.bus.ram.as_ptr() as usize + (page << 8),
        }
    }

    /// Tables d'accès directs d'après la pagination.
    fn remap(&mut self) {
        self.bus.remap = false;
        for page in 0..256 {
            let a = (page << 8) as u16;
            self.read_map[page] = match self.bus.area(a) {
                Area::Ram => self.bus.ram.as_ptr() as usize + (page << 8),
                Area::Rom(p) => self.bus.cart.as_ptr() as usize + self.bus.rom_at(p, a),
                Area::Asic => 0,
            };
            self.write_map[page] = self.write_ptr(page);
        }
    }

    /// Bloc de mémoire vive mis en service : ses octets sont surveillés.
    fn register(&mut self, pc: u16, end: u32, f: usize, dynamic: &[u16]) {
        for a in pc as u32..end {
            self.code_map[a as usize] = !dynamic.contains(&(a as u16));
        }
        for page in pc as usize >> 8..=(end as usize - 1) >> 8 {
            if !self.page_blocks[page].contains(&(pc, end)) {
                self.page_blocks[page].push((pc, end));
            }
            self.write_map[page] = 0;
        }
        self.fast[pc as usize] = (VOLATILE | pc as u32, f);
    }

    /// Écriture sur un octet marqué : oublie les blocs qui le contiennent ; vrai s'il y en avait.
    fn code_written(&mut self, a: u16) -> bool {
        let page = a as usize >> 8;
        let mut hit = false;
        let (fast, variants) = (&mut self.fast, &mut self.variants);
        if self.smc[a as usize] == 0 {
            self.smc[a as usize] = self.stamp;
        }
        let since = self.smc[a as usize];
        self.page_blocks[page].retain(|&(start, end)| {
            let inside = (start as u32..end).contains(&(a as u32));
            if inside {
                hit = true;
                if let Some(list) = variants.get_mut(&start) {
                    list.retain(|v| v.born > since || a.wrapping_sub(start) as usize >= v.bytes.len());
                }
                if fast[start as usize].0 == VOLATILE | start as u32 {
                    fast[start as usize] = NONE;
                }
            }
            !inside
        });
        if !hit {
            self.code_map[a as usize] = false;
            // Marque périmée : l'octet n'a pas été réécrit sous un bloc.
            if since == self.stamp {
                self.smc[a as usize] = 0;
            }
        }
        self.write_map[page] = self.write_ptr(page);
        hit
    }

    fn block(&mut self) -> BlockFn {
        let pc = self.z80.pc;
        let area = self.bus.area(pc);
        let key = match area {
            Area::Rom(p) => (p as u32 + 1) << 16 | pc as u32,
            _ => VOLATILE | pc as u32,
        };
        let e = self.fast[pc as usize];
        if e.0 == key {
            // SAFETY : adresse d'un bloc rangée ci-dessous.
            return unsafe { std::mem::transmute::<usize, BlockFn>(e.1) };
        }
        if let Area::Rom(_) = area {
            if let Some(f) = self.jit.get(key) {
                self.fast[pc as usize] = (key, f as usize);
                return f;
            }
        }
        // Traduction déjà faite de ces mêmes octets.
        let found = {
            let bus = &self.bus;
            let same = |v: &&Variant| {
                v.bytes.iter().enumerate().all(|(i, &b)| {
                    let a = pc.wrapping_add(i as u16);
                    bus.byte(a) == b || v.dynamic.contains(&a)
                })
            };
            self.variants.get(&pc).and_then(|l| l.iter().find(same)).map(|v| (v.f, v.plain, v.bytes.len() as u32, v.dynamic.clone()))
        };
        if let Some((f, plain, len, dynamic)) = found {
            self.reused += 1;
            if plain && matches!(area, Area::Ram) {
                self.register(pc, pc as u32 + len, f, &dynamic);
            }
            // SAFETY : adresse d'un bloc traduit.
            return unsafe { std::mem::transmute::<usize, BlockFn>(f) };
        }
        // Un bloc ne déborde pas de son quart de la mémoire (pagination par quarts).
        let end = (pc as u32 | 0x3FFF) + 1;
        let bus = &self.bus;
        let code = |a: u16| bus.byte(a);
        let smc = &self.smc;
        let dynamic = |a: u16| smc[a as usize] != 0;
        let opts = Opts { exact: true, direct: true };
        let mut limit = BLOCK;
        let mut built = z80_recomp::build_stretched(&*self.jit.isa, &code, pc, limit, opts, STRETCH, &dynamic);
        while built.end > end && limit > 1 {
            limit = (built.instructions - 1).clamp(1, limit - 1);
            built = z80_recomp::build_stretched(&*self.jit.isa, &code, pc, limit, opts, STRETCH, &dynamic);
        }
        let whole = built.end <= end;
        if whole && matches!(area, Area::Rom(_)) {
            let f = self.jit.compile_with(key, built.func, true).unwrap_or_else(|e| panic!("Z80 : bloc {pc:04X} non traduit : {e}"));
            self.fast[pc as usize] = (key, f as usize);
            return f;
        }
        let (f, _) = self.jit.compile_code(key, built.func).unwrap_or_else(|e| panic!("Z80 : bloc {pc:04X} non traduit : {e}"));
        self.jit.remove(key);
        let block_end = built.end.max(pc as u32 + 1);
        let bytes = (pc as u32..block_end).map(|a| bus.byte(a as u16)).collect();
        let plain = whole && matches!(area, Area::Ram);
        let list = self.variants.entry(pc).or_default();
        if list.len() >= VARIANTS {
            list.remove(0);
        }
        self.stamp += 1;
        list.push(Variant { bytes, dynamic: built.dynamic.clone(), born: self.stamp, f: f as usize, plain });
        if plain {
            self.register(pc, block_end, f as usize, &built.dynamic);
        }
        f
    }

    fn exec(&mut self) -> u32 {
        let f = self.block();
        self.blocks_run += 1;
        if self.verify {
            return self.exec_verified(f);
        }
        // SAFETY : bloc traduit pour ce Z80 ; le runtime retrouve la machine depuis son adresse.
        unsafe { f(&mut self.z80 as *mut Z80 as *mut u8) }
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état ; la suite part du code traduit.
    fn exec_verified(&mut self, f: BlockFn) -> u32 {
        // L'image n'est dessinée qu'une fois (l'interpréteur avance un matériel sans écran).
        let frame = std::mem::take(&mut self.bus.frame);
        let (mut z, mut b) = (self.z80.clone(), self.bus.clone());
        self.bus.frame = frame;
        let pc = z.pc;
        // SAFETY : voir `exec`.
        let cycles = unsafe { f(&mut self.z80 as *mut Z80 as *mut u8) };
        let (mut done, mut n) = (0, 0);
        while done < cycles && n < 200 {
            let bytes: [u8; 6] = std::array::from_fn(|i| b.byte(z.pc.wrapping_add(i as u16)));
            b.at = done + timing::access(&bytes);
            let t = z.step(&mut b);
            done += timing::nops(&bytes, t);
            n += 1;
            if z.halted || z.ei_delay {
                break;
            }
        }
        let regs = |z: &Z80| ([z.a, z.f, z.b, z.c, z.d, z.e, z.h, z.l, z.r, z.i, z.im, z.q], z.alt, [z.ix, z.iy, z.sp, z.pc, z.wz], [z.iff1, z.iff2, z.halted, z.ei_delay]);
        let hw = self.bus.differs(&b);
        if regs(&z) != regs(&self.z80) || done != cycles || hw.is_some() {
            self.mismatches += 1;
            if self.log.len() < 20 {
                self.log.push(format!(
                    "bloc {pc:04X} ({n} instructions, {done} µs contre {cycles}) {} : interpréteur {:02X?}, traduit {:02X?}",
                    hw.unwrap_or_default(),
                    regs(&z),
                    regs(&self.z80)
                ));
            }
        }
        cycles
    }

    /// Avance jusqu'à la microseconde `until` (ou la fin de l'image du moniteur si `frame`).
    fn run(&mut self, until: u64, frame: bool) {
        loop {
            let now = self.bus.clock;
            self.bus.sync(now);
            if now >= until || (frame && self.bus.frame_done) {
                break;
            }
            if now >= self.event_at {
                self.event_at = now + self.bus.irq_distance(HORIZON) as u64;
            }
            let wait = (self.event_at - now) as u32;
            let pending = self.bus.irq() && self.z80.iff1;
            let c = if pending && !self.z80.ei_delay {
                let vector = self.bus.int_ack();
                self.bus.at = 0;
                // Acquittement étiré comme les instructions : 5 µs en mode 1, 7 µs en mode 2.
                self.event_at = 0;
                match self.z80.irq_vector(&mut self.bus, vector) {
                    19 => 7,
                    _ => 5,
                }
            } else if self.z80.halted {
                self.z80.ei_delay = false;
                wait.min((until - now) as u32)
            } else {
                // Après EI, une seule instruction avant l'interruption en attente.
                self.z80.limit = if pending { 0 } else { wait };
                self.exec()
            };
            self.bus.clock += c as u64;
        }
    }
}

impl Machine for Gx4000 {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: hw::W as u32, height: hw::H as u32, fps: 1e6 / FRAME as f64, sample_rate: psg::RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        // Bits 0-5 : haut, bas, gauche, droite, bouton 1, bouton 2 (ligne 9 du clavier : manette 1) ; bit 6 :
        // PAUSE (la touche P, ligne 3).
        self.bus.keys = [0xFF; 10];
        self.bus.keys[9] = !(buttons as u8 & 0x3F);
        if buttons & 0x40 != 0 {
            self.bus.keys[3] &= !0x08;
        }
        // L'image se termine au VSYNC vu par le moniteur ; sans lui, au bout de sa durée ordinaire.
        self.bus.frame_done = false;
        let until = self.bus.clock + FRAME + if self.synced { FRAME / 4 } else { 0 };
        self.run(until, true);
        self.synced = self.bus.frame_done;
        let now = self.bus.clock;
        self.bus.psg.run_to(now);
        self.frames += 1;
    }
    fn frame(&self) -> &[u32] {
        &self.bus.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.psg.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        None
    }
    fn load_ram(&mut self, _data: &[u8]) {}
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.jit.save_cache();
    }
    fn stats(&self) -> String {
        let c = &self.bus.scan.crtc;
        format!(
            "GX4000 : {} images, {} blocs exécutés, {} traduits ({} repris tels quels), {} relus du cache ; PC {:04X}, mode {}, CRTC {:02X?}, registres de l'ASIC {} (ligne d'interruption {:02X}, coupure {:02X}, défilement {:02X}, DMA {:02X})",
            self.frames,
            self.blocks_run,
            self.jit.compiled,
            self.reused,
            self.jit.loaded,
            self.z80.pc,
            self.bus.mode,
            &c.r[..14],
            if self.bus.unlocked { "ouverts" } else { "fermés" },
            self.bus.scan.pri,
            self.bus.splt,
            self.bus.sscr,
            self.bus.dcsr
        )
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

// --- Runtime du code recompilé (reçoit l'adresse du Z80, premier champ de la machine) ---

fn gx<'a>(z: *mut Z80) -> &'a mut Gx4000 {
    // SAFETY : `z` est le premier champ d'une Gx4000 (repr(C)).
    unsafe { &mut *(z as *mut Gx4000) }
}
extern "C" fn h_read(z: *mut Z80, a: u32) -> u32 {
    let m = gx(z);
    m.bus.at = m.z80.cycles;
    m.bus.read(a as u16) as u32
}
/// Rend 1 si le bloc doit s'arrêter : code réécrit, ou registre dont dépendent les interruptions.
extern "C" fn h_write(z: *mut Z80, a: u32, v: u32) -> u32 {
    let m = gx(z);
    m.bus.at = m.z80.cycles;
    m.bus.write(a as u16, v as u8);
    if let Area::Asic = m.bus.area(a as u16) {
        if a >= 0x6800 {
            m.event_at = 0;
        }
        return (a >= 0x6800) as u32;
    }
    (m.code_map[a as usize] && m.code_written(a as u16)) as u32
}
extern "C" fn h_in(z: *mut Z80, p: u32) -> u32 {
    let m = gx(z);
    m.bus.at = m.z80.cycles;
    m.bus.port_in(p as u16) as u32
}
/// Toute écriture de port arrête le bloc : pagination, interruptions et balayage peuvent en dépendre.
extern "C" fn h_out(z: *mut Z80, p: u32, v: u32) -> u32 {
    let m = gx(z);
    m.bus.at = m.z80.cycles;
    m.bus.port_out(p as u16, v as u8);
    if m.bus.remap {
        m.remap();
    }
    m.event_at = 0;
    1
}
extern "C" fn h_daa(a: u32, f: u32) -> u32 {
    let (a, f) = z80::daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}
