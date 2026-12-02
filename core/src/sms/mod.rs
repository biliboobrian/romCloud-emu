//! Master System et Game Gear : Z80 recompilé (celui de la Mega Drive), VDP en mode 4, PSG, pagination Sega
//! ou Codemasters.
//!
//! Blocs en ROM : sous la clé (banque, adresse), gardés dans le cache du jeu. Un bloc ne déborde pas de sa
//! page ; seule une instruction à cheval sur deux pages le peut, et, comme le code en RAM, elle est oubliée
//! à chaque changement de page (ou écriture du code).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::jit::{BlockFn, Jit};
use crate::md::psg::Psg;
use crate::md::z80::{self, BusZ80, Z80};
use crate::md::z80_recomp;
use crate::system::{Machine, SystemInfo};

#[cfg(test)]
mod tests;
mod vdp;
use vdp::Vdp;

const CLOCK: f64 = 3_579_545.0;
const LINES: u32 = 262;
const LINE_CYCLES: i32 = 228;
const RATE: u32 = 44_100;
/// Clé d'un bloc qui n'est pas gardé (RAM, instruction à cheval sur deux pages).
const VOLATILE: u32 = 0x8000_0000;

#[derive(Clone)]
struct Bus {
    rom: Arc<Vec<u8>>,
    ram: Vec<u8>,
    cart_ram: Vec<u8>,
    map: [u8; 4],
    /// Game Gear ; voies du son à gauche et à droite.
    gg: bool,
    pan: u8,
    /// Pagination de Codemasters : banques choisies par des écritures en 0000, 4000 et 8000.
    codemasters: bool,
    vdp: Vdp,
    buttons: u32,
    io_ctrl: u8,
    /// Octets de la RAM (8 Ko) qui portent du code traduit.
    code_map: Vec<bool>,
    /// Code réécrit ou pages changées : le bloc en cours s'arrête, les blocs volatils sont oubliés.
    dirty: bool,
    saved: bool,
    psg: Psg,
    out: Vec<i16>,
    psg_cycles: i32,
    audio_frac: f64,
    /// Sorties du PSG cumulées depuis le dernier échantillon (gauche, droite, nombre de pas) : l'échantillon est
    /// leur moyenne, pas la sortie d'un seul instant (sons aigus sans repliement).
    acc: [i32; 3],
    /// Composante continue de la sortie (× 65536) : retirée, comme par le condensateur de sortie de la console.
    dc: [i64; 2],
}

impl Bus {
    fn bank(&self, slot: usize) -> usize {
        self.map[slot + 1] as usize % (self.rom.len() / 0x4000).max(1)
    }
    fn cart_ram_on(&self) -> bool {
        self.map[0] & 8 != 0
    }
    fn cart_ram_at(&self, a: u16) -> usize {
        (a as usize & 0x3FFF) + if self.map[0] & 4 != 0 { 0x4000 } else { 0 }
    }
    fn byte(&self, a: u16) -> u8 {
        match a {
            0..=0x3FF if !self.codemasters => self.rom.get(a as usize).copied().unwrap_or(0xFF),
            0xC000.. => self.ram[(a & 0x1FFF) as usize],
            0x8000.. if self.cart_ram_on() => self.cart_ram[self.cart_ram_at(a)],
            _ => {
                let at = self.bank((a >> 14) as usize) * 0x4000 + (a as usize & 0x3FFF);
                self.rom.get(at).copied().unwrap_or(0xFF)
            }
        }
    }
    /// Son des `cycles` écoulés (le PSG avance d'un pas tous les 16 cycles).
    fn run_psg(&mut self, cycles: i32) {
        self.psg_cycles += cycles;
        while self.psg_cycles >= 16 {
            self.psg_cycles -= 16;
            self.psg.clock();
            let (l, r) = if self.gg {
                self.psg.output_stereo(self.pan)
            } else {
                let v = self.psg.output();
                (v, v)
            };
            self.acc[0] += l;
            self.acc[1] += r;
            self.acc[2] += 1;
            self.audio_frac += RATE as f64 * 16.0 / CLOCK;
            if self.audio_frac >= 1.0 {
                self.audio_frac -= 1.0;
                let [l, r, n] = std::mem::take(&mut self.acc);
                for (k, v) in [l, r].into_iter().enumerate() {
                    let v = (v * 3 / n) as i64;
                    self.dc[k] += ((v << 16) - self.dc[k]) >> 11;
                    self.out.push((v - (self.dc[k] >> 16)).clamp(-32768, 32767) as i16);
                }
            }
        }
    }
}

impl BusZ80 for Bus {
    fn read(&mut self, a: u16) -> u8 {
        self.byte(a)
    }
    fn write(&mut self, a: u16, v: u8) {
        if a >= 0xC000 {
            let i = (a & 0x1FFF) as usize;
            self.ram[i] = v;
            self.dirty |= self.code_map[i];
            if a >= 0xFFFC && !self.codemasters {
                let r = (a - 0xFFFC) as usize;
                self.dirty |= self.map[r] != v;
                self.map[r] = v;
            }
        } else if self.codemasters {
            if a & 0x3FFF == 0 {
                let r = (a >> 14) as usize + 1;
                self.dirty |= self.map[r] != v;
                self.map[r] = v;
            }
        } else if a >= 0x8000 && self.cart_ram_on() {
            let i = self.cart_ram_at(a);
            self.cart_ram[i] = v;
            self.saved = false;
            // Code éventuel en RAM de cartouche : jamais gardé.
            self.dirty = true;
        }
    }
    fn port_in(&mut self, p: u16) -> u8 {
        if self.gg && p as u8 <= 6 {
            // Start et pays (console exportée, 60 Hz) ; ports de la liaison série, sans câble.
            return match p as u8 {
                0 => 0x40 | if self.buttons & 0x40 != 0 { 0 } else { 0x80 },
                1 => 0x7F,
                2 | 4 | 6 => 0xFF,
                _ => 0,
            };
        }
        match p as u8 & 0xC1 {
            0x40 => self.vdp.vcounter(),
            0x41 => 0,
            0x80 => self.vdp.read_data(),
            0x81 => self.vdp.read_status(),
            0xC0 => !(self.buttons as u8 & 0x3F),
            0xC1 => {
                // Manette 2 absente ; lignes TH relues selon le port de contrôle (console exportée).
                let th = |dir: u8, out: u8| self.io_ctrl & dir != 0 || self.io_ctrl & out != 0;
                0x3F | if th(0x02, 0x20) { 0x40 } else { 0 } | if th(0x08, 0x80) { 0x80 } else { 0 }
            }
            _ => 0xFF,
        }
    }
    fn port_out(&mut self, p: u16, v: u8) {
        if self.gg && p as u8 <= 6 {
            if p as u8 == 6 {
                self.pan = v;
            }
            return;
        }
        match p as u8 & 0xC1 {
            0x01 => self.io_ctrl = v,
            0x40 | 0x41 => self.psg.write(v),
            0x80 => self.vdp.write_data(v),
            0x81 => self.vdp.write_control(v),
            _ => {}
        }
    }
}

#[repr(C)]
pub struct MasterSystem {
    z80: Z80,
    bus: Bus,
    jit: Jit,
    /// Clés des blocs à oublier quand `dirty` est posé.
    volatile: Vec<u32>,
    /// Table rapide (clé, bloc) indexée par l'adresse : blocs de ROM seulement (jamais oubliés).
    fast: Vec<(u32, usize)>,
    budget: i32,
    pause: bool,
    dir: Option<PathBuf>,
    blocks_run: u64,
    frames: u64,
    verify: bool,
    mismatches: u64,
    log: Vec<String>,
}

impl MasterSystem {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<MasterSystem>, String> {
        Self::with(rom, dir, false)
    }

    pub fn game_gear(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<MasterSystem>, String> {
        Self::with(rom, dir, true)
    }

    fn with(mut rom: Vec<u8>, dir: Option<&Path>, gg: bool) -> Result<Box<MasterSystem>, String> {
        // En-tête de 512 octets de certains copieurs.
        if rom.len() % 0x4000 == 512 {
            rom.drain(..512);
        }
        if rom.len() < 0x2000 {
            return Err("jeu Master System trop court".into());
        }
        // Empreinte : le jeu et les sources du traducteur (un cache d'un autre traducteur est ignoré).
        let version = crate::jit::hash(concat!(include_str!("mod.rs"), include_str!("../md/z80_recomp.rs")).as_bytes());
        let jit = Jit::new(dir, crate::jit::hash(&rom) ^ version)?;
        // En-tête Codemasters : somme et son complément, en 7FE6 et 7FE8.
        let word = |o: usize| rom.get(o..o + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]));
        let codemasters = word(0x7FE6) != 0 && word(0x7FE6).wrapping_add(word(0x7FE8)) == 0;
        let bus = Bus {
            gg,
            pan: 0xFF,
            codemasters,
            rom: Arc::new(rom),
            ram: vec![0; 0x2000],
            cart_ram: vec![0; 0x8000],
            map: [0, 0, 1, if codemasters { 0 } else { 2 }],
            vdp: Vdp::new(gg),
            buttons: 0,
            io_ctrl: 0xFF,
            code_map: vec![false; 0x2000],
            dirty: false,
            saved: true,
            psg: Psg::new(),
            out: Vec::new(),
            psg_cycles: 0,
            audio_frac: 0.0,
            acc: [0; 3],
            dc: [0; 2],
        };
        let mut m = Box::new(MasterSystem {
            z80: Z80::default(),
            bus,
            jit,
            volatile: Vec::new(),
            fast: vec![(u32::MAX, 0); 0x10000],
            budget: 0,
            pause: false,
            dir: dir.map(Path::to_path_buf),
            blocks_run: 0,
            frames: 0,
            verify: false,
            mismatches: 0,
            log: Vec::new(),
        });
        let h = &mut m.z80.helpers;
        h[z80_recomp::H_READ] = h_read as *const () as usize;
        h[z80_recomp::H_WRITE] = h_write as *const () as usize;
        h[z80_recomp::H_IN] = h_in as *const () as usize;
        h[z80_recomp::H_OUT] = h_out as *const () as usize;
        h[z80_recomp::H_DAA] = h_daa as *const () as usize;
        m.z80.reset();
        m.z80.sp = 0xDFF0;
        if let Some(d) = m.save_path().and_then(|p| std::fs::read(p).ok()) {
            m.load_ram(&d);
        }
        Ok(m)
    }

    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }

    fn forget(&mut self) {
        if self.bus.dirty {
            self.bus.dirty = false;
            for k in self.volatile.drain(..) {
                self.jit.remove(k);
            }
            self.bus.code_map.fill(false);
        }
    }

    /// Fin (exclue) de la page de `pc`, et sa banque si c'est de la ROM (le code y est constant).
    fn page(&self, pc: u16) -> (u32, Option<u32>) {
        match pc {
            0..=0x3FF if !self.bus.codemasters => (0x400, Some(0)),
            0xC000.. => (0x1_0000, None),
            0x8000.. if self.bus.cart_ram_on() => (0xC000, None),
            _ => ((pc as u32 | 0x3FFF) + 1, Some(self.bus.bank((pc >> 14) as usize) as u32)),
        }
    }

    fn block(&mut self) -> BlockFn {
        let pc = self.z80.pc;
        let (end, bank) = self.page(pc);
        if let Some(b) = bank {
            let key = b << 16 | pc as u32;
            let e = &mut self.fast[pc as usize];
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
        let bus = &self.bus;
        let code = |a: u16| bus.byte(a);
        let mut limit = z80_recomp::MAX_INSTRUCTIONS;
        let mut built = z80_recomp::build(&*self.jit.isa, &code, pc, limit);
        while built.end > end && limit > 1 {
            limit = (built.instructions - 1).clamp(1, limit - 1);
            built = z80_recomp::build(&*self.jit.isa, &code, pc, limit);
        }
        let keep = bank.is_some() && built.end <= end;
        let key = match bank {
            Some(b) if keep => b << 16 | pc as u32,
            _ => VOLATILE | pc as u32,
        };
        if !keep {
            for a in pc as u32..built.end.max(pc as u32 + 1) {
                if a >= 0xC000 {
                    self.bus.code_map[(a & 0x1FFF) as usize] = true;
                }
            }
            self.volatile.push(key);
        }
        self.jit.compile_with(key, built.func, keep).unwrap_or_else(|e| panic!("Z80 : bloc {pc:04X} non traduit : {e}"))
    }

    fn exec(&mut self) -> u32 {
        self.forget();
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
        let (mut z, mut b) = (self.z80.clone(), self.bus.clone());
        let pc = self.z80.pc;
        let cycles = unsafe { f(&mut self.z80 as *mut Z80 as *mut u8) };
        let mut done = 0;
        while done < cycles {
            done += z.step(&mut b);
        }
        let j = &self.z80;
        let regs = |z: &Z80| ([z.a, z.f, z.b, z.c, z.d, z.e, z.h, z.l, z.r, z.i, z.im], z.alt, [z.ix, z.iy, z.sp, z.pc], [z.iff1, z.iff2, z.halted, z.ei_delay]);
        if regs(j) != regs(&z) || done != cycles || b.ram != self.bus.ram || b.vdp.vram != self.bus.vdp.vram || b.vdp.cram != self.bus.vdp.cram || b.vdp.regs != self.bus.vdp.regs || b.map != self.bus.map {
            self.mismatches += 1;
            if self.log.len() < 20 {
                self.log.push(format!("bloc {pc:04X} : interpréteur {:02X?} ({done} cycles), traduit {:02X?} ({cycles})", regs(&z), regs(j)));
            }
        }
        cycles
    }

    fn run_line(&mut self) {
        self.budget += LINE_CYCLES;
        while self.budget > 0 {
            let mut c = 0;
            if self.bus.vdp.irq() {
                c = self.z80.irq(&mut self.bus);
            }
            if c == 0 {
                c = if self.z80.halted {
                    self.z80.ei_delay = false;
                    4
                } else {
                    self.exec()
                };
            }
            self.budget -= c as i32;
            self.bus.run_psg(c as i32);
        }
    }
}

impl Machine for MasterSystem {
    fn info(&self) -> SystemInfo {
        let (w, h) = if self.bus.gg { (vdp::GG_W, vdp::GG_H) } else { (vdp::W, vdp::H) };
        SystemInfo { width: w as u32, height: h as u32, fps: CLOCK / (LINES as f64 * LINE_CYCLES as f64), sample_rate: RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        // Bits 0-5 : haut, bas, gauche, droite, 1, 2 ; bit 6 : Pause (bouton de la console : NMI) ou Start
        // (Game Gear, lu par un port).
        self.bus.buttons = buttons;
        let pause = buttons & 0x40 != 0;
        if pause && !self.pause && !self.bus.gg {
            self.z80.halted = false;
            self.z80.iff1 = false;
            for v in self.z80.pc.to_be_bytes() {
                self.z80.sp = self.z80.sp.wrapping_sub(1);
                let sp = self.z80.sp;
                self.bus.write(sp, v);
            }
            self.z80.pc = 0x66;
        }
        self.pause = pause;
        for line in 0..LINES {
            self.bus.vdp.line = line;
            self.bus.vdp.start_line();
            self.run_line();
        }
        self.frames += 1;
    }
    fn frame(&self) -> &[u32] {
        &self.bus.vdp.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        self.bus.cart_ram.iter().any(|&b| b != 0).then(|| self.bus.cart_ram.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.cart_ram.len());
        self.bus.cart_ram[..n].copy_from_slice(&data[..n]);
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        if !self.bus.saved {
            if let (Some(p), Some(d)) = (self.save_path(), self.save_ram()) {
                self.bus.saved = std::fs::write(p, d).is_ok();
            }
        }
        self.jit.save_cache();
    }
    fn stats(&self) -> String {
        format!(
            "{} : {} images, {} blocs exécutés, {} traduits, {} relus du cache ; PC {:04X}, VDP {:02X?}",
            if self.bus.gg { "Game Gear" } else { "Master System" }, self.frames, self.blocks_run, self.jit.compiled, self.jit.loaded, self.z80.pc, self.bus.vdp.regs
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

fn sms<'a>(z: *mut Z80) -> &'a mut MasterSystem {
    // SAFETY : `z` est le premier champ d'une MasterSystem (repr(C)).
    unsafe { &mut *(z as *mut MasterSystem) }
}
extern "C" fn h_read(z: *mut Z80, a: u32) -> u32 {
    sms(z).bus.read(a as u16) as u32
}
extern "C" fn h_write(z: *mut Z80, a: u32, v: u32) -> u32 {
    let m = sms(z);
    m.bus.write(a as u16, v as u8);
    m.bus.dirty as u32
}
extern "C" fn h_in(z: *mut Z80, p: u32) -> u32 {
    sms(z).bus.port_in(p as u16) as u32
}
extern "C" fn h_out(z: *mut Z80, p: u32, v: u32) -> u32 {
    sms(z).bus.port_out(p as u16, v as u8);
    0
}
extern "C" fn h_daa(a: u32, f: u32) -> u32 {
    let (a, f) = z80::daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}
