//! Neo Geo Pocket et Neo Geo Pocket Color : TLCS-900/H recompilé, Z80 du son recompilé (celui de la Mega Drive,
//! en mode exact), K1GE/K2GE, T6W28 et convertisseurs, cartouche flash. BIOS simulé, ou celui de l'utilisateur
//! (dossier des BIOS : `ngpbios.rom`, ou `ngp.zip`).
use std::path::{Path, PathBuf};

use crate::system::{Machine, SystemInfo};

mod bios;
mod bus;
pub mod cpu;
mod flash;
pub mod sem;
mod sound;
pub mod tlcs900;
mod video;
mod z80;

use bus::{Bus, CLOCK, INTTC0, SOURCES};
use cpu::Core;
use sem::{DMAC, DMAD, DMAS, IFF, INTNEST, XSP};

#[cfg(test)]
mod manual;
#[cfg(test)]
mod programs;
#[cfg(test)]
mod tests;

#[repr(C)]
pub struct Ngp {
    core: Box<Core<Bus>>,
    bus: Box<Bus>,
    dir: Option<PathBuf>,
    entry: u32,
    color: bool,
    /// Démarrage par le vrai BIOS (essais) : reste-t-il à presser POWER ?
    boot: bool,
    frames: u64,
    idle: u64,
    /// Images pendant lesquelles POWER reste pressé au démarrage.
    hold: u32,
    resets: u32,
}

/// Lit le BIOS de l'utilisateur : fichier de 64 Ko, ou archive `ngp.zip` (le couleur de préférence).
pub fn find_bios(mono: bool) -> Option<Vec<u8>> {
    let dirs = [std::env::var_os("NGP_BIOS_DIR").map(PathBuf::from), crate::system::bios_dir()];
    for d in dirs.into_iter().flatten() {
        let names: &[&str] = if mono { &["ngp_bios_mono.bin", "ngp_bios.ngp"] } else { &["ngpbios.rom", "ngp_bios.bin", "ngpcbios.rom", "bios.ngp"] };
        for n in names {
            if let Some(b) = std::fs::read(d.join(n)).ok().filter(|b| b.len() == 0x1_0000) {
                return Some(b);
            }
        }
        for z in ["ngp.zip", "ngpc.zip", "fbneo/ngp.zip"] {
            let Ok(data) = std::fs::read(d.join(z)) else { continue };
            let Ok(zip) = crate::arcade::romset::RomSet::from_zip(data) else { continue };
            let mut all: Vec<Vec<u8>> = zip.entries.iter().filter(|e| e.size == 0x1_0000).filter_map(|e| zip.read(e).ok()).collect();
            // Version couleur : connaît le registre de mode 87E2.
            all.sort_by_key(|b| !is_color_bios(b));
            let pick = if mono { all.into_iter().rev().find(|b| !is_color_bios(b)) } else { all.into_iter().find(|b| is_color_bios(b)) };
            if pick.is_some() {
                return pick;
            }
        }
    }
    None
}

fn is_color_bios(b: &[u8]) -> bool {
    // LD (87E2),n : n'existe que sur la version couleur.
    b.windows(4).any(|w| w == [0xF1, 0xE2, 0x87, 0x00])
}

/// Horloge de l'appareil (UTC) ; fixe sous NGP_FIXED_CLOCK, pour des essais reproductibles.
fn clock_now() -> [u32; 7] {
    if std::env::var_os("NGP_FIXED_CLOCK").is_some() {
        return [1, 3, 17, 12, 34, 56, 6];
    }
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let days = (s / 86400) as i64;
    // Date civile (algorithme de H. Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    let t = s % 86400;
    [(y % 100) as u32, m as u32, d as u32, (t / 3600) as u32, (t / 60 % 60) as u32, (t % 60) as u32, ((days + 4) % 7) as u32]
}

impl Ngp {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<Ngp>, String> {
        let mono = std::env::var_os("NGP_MONO").is_some();
        let bios = if std::env::var_os("NGP_HLE").is_some() { None } else { find_bios(mono) };
        Self::with(rom, bios, mono, std::env::var_os("NGP_BOOT").is_some(), dir)
    }
    /// `real` : BIOS de l'utilisateur ; `boot` : démarrage par ce BIOS au lieu de l'état qu'il laisse.
    pub fn with(rom: Vec<u8>, real: Option<Vec<u8>>, mono: bool, boot: bool, dir: Option<&Path>) -> Result<Box<Ngp>, String> {
        if rom.len() < 0x40 || rom.len() > 2 * flash::SIZE {
            return Err("jeu Neo Geo Pocket : taille inattendue".into());
        }
        let entry = u32::from_le_bytes(rom[0x1C..0x20].try_into().unwrap());
        let color = rom[0x23] >= 0x10;
        let hle = real.is_none();
        let bios = real.unwrap_or_else(bios::image);
        let hash = crate::jit::hash(&rom) ^ crate::jit::hash(&bios).rotate_left(1);
        let mut bus = Box::new(Bus::new(&rom, bios, hle, mono)?);
        let core = Core::new(&mut *bus, dir, hash)?;
        bus.set_clock(clock_now());
        let boot = boot && !hle;
        let mut m = Box::new(Ngp { core, bus, dir: dir.map(Path::to_path_buf), entry, color, boot, frames: 0, idle: 0, hold: 0, resets: 0 });
        if let Some(d) = m.save_path().and_then(|p| std::fs::read(p).ok()) {
            m.load_ram(&d);
        }
        m.start();
        Ok(m)
    }
    fn start(&mut self) {
        if self.boot {
            let v = u32::from_le_bytes(self.bus.bios[0xFF00..0xFF04].try_into().unwrap());
            self.core.st.r.fill(0);
            self.core.st.r[XSP] = 0x100;
            self.core.st.r[IFF] = 7;
            self.core.st.pc = v & 0xFF_FFFF;
        } else {
            bios::hand_off(&mut self.bus, &mut self.core.st, self.entry, self.color);
        }
        self.bus.video.begin_line();
    }
    fn save_path(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join("cartouche.sav"))
    }
    /// Accès directs d'après l'état de la cartouche ; blocs de code changé oubliés.
    fn remap(&mut self) {
        self.bus.cart_changed = false;
        for (c, at) in [(0, 0x20_0000), (1, 0x80_0000)] {
            let chip = &self.bus.chips[c];
            let p = (chip.present() && chip.plain()).then(|| chip.data.as_ptr());
            self.core.map(at, flash::SIZE, p, None);
        }
        let b = self.bus.bios.as_ptr();
        self.core.map(0xFF_0000, 0x1_0000, Some(b), None);
        let r = self.bus.ram[0x4000..].as_mut_ptr();
        self.core.map(0x4000, 0x3000, Some(r), Some(r));
        self.core.forget_cart();
        self.bus.forget_code();
    }

    /// Interruption prise : PC et SR empilés, masque au niveau supérieur.
    fn interrupt(&mut self, vector: u8, level: u32) -> u32 {
        let st = &mut self.core.st;
        let sp = st.r[XSP].wrapping_sub(6);
        let (pc, sr) = (st.pc, st.sr());
        st.r[XSP] = sp;
        sem::Host::write(&mut *self.bus, sp & 0xFF_FFFF, sr, 2);
        sem::Host::write(&mut *self.bus, sp.wrapping_add(2) & 0xFF_FFFF, pc, 4);
        let st = &mut self.core.st;
        st.r[IFF] = (level + 1).min(7);
        st.r[INTNEST] = (st.r[INTNEST] + 1) & 0xFFFF;
        let v = 0xFF00 + vector as usize;
        st.pc = u32::from_le_bytes(self.bus.bios[v..v + 4].try_into().unwrap()) & 0xFF_FFFF;
        st.halted = 0;
        st.credit = 0;
        36
    }
    /// Un transfert de micro-DMA ; durées mesurées sur la console.
    fn micro_dma(&mut self, src: usize, c: usize) -> u32 {
        self.bus.lower(src);
        let (s, d) = (self.core.st.r[DMAS + c], self.core.st.r[DMAD + c]);
        let cm = self.core.st.r[DMAC + c];
        let mode = cm >> 16 & 0x1F;
        let n = 1u32 << (mode & 3).min(2);
        let mut cycles = if n == 4 { 20 } else { 13 };
        let (mut ds, mut dd) = (0i32, 0i32);
        match mode >> 2 {
            0 => dd = n as i32,
            1 => dd = -(n as i32),
            2 => ds = n as i32,
            3 => ds = -(n as i32),
            4 => {}
            _ => {
                // Compteur : la source avance de 1, aucun transfert.
                cycles = 5;
                ds = 1;
            }
        }
        if mode >> 2 < 5 {
            let v = sem::Host::read(&mut *self.bus, s & 0xFF_FFFF, n);
            sem::Host::write(&mut *self.bus, d & 0xFF_FFFF, v, n);
        }
        let st = &mut self.core.st;
        st.r[DMAS + c] = s.wrapping_add(ds as u32);
        st.r[DMAD + c] = d.wrapping_add(dd as u32);
        let left = (cm & 0xFFFF).wrapping_sub(1) & 0xFFFF;
        st.r[DMAC + c] = cm & !0xFFFF | left;
        if left == 0 {
            self.bus.io[0x7C + c] = 0;
            self.bus.raise(INTTC0 + c);
        }
        cycles
    }

    /// Un bloc, une interruption ou un transfert.
    fn step(&mut self) {
        if self.bus.cart_changed {
            self.remap();
        }
        self.bus.start = self.bus.now;
        self.bus.extra = 0;
        self.bus.set_cycles(0);
        let iff = self.core.st.r[IFF];
        let cycles = if self.bus.intwd {
            self.bus.intwd = false;
            self.resets += 1;
            self.interrupt(0x24, 7)
        } else if self.bus.nmi {
            self.bus.nmi = false;
            self.interrupt(0x20, 7)
        } else if let Some((s, c)) = (iff < 7).then(|| self.bus.dma_request()).flatten() {
            self.micro_dma(s, c)
        } else if let Some((s, level)) = self.bus.pending().filter(|&(_, l)| l >= iff) {
            self.bus.lower(s);
            self.interrupt(SOURCES[s].2, level)
        } else if self.core.st.halted != 0 {
            self.idle += 16;
            16
        } else {
            self.core.exec()
        };
        let t = self.bus.start + ((cycles as u64 + self.bus.extra as u64) << self.bus.gear);
        self.bus.run_to(t);
    }
}

impl Machine for Ngp {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: video::W as u32, height: video::H as u32, fps: CLOCK as f64 / (video::LINES * video::LINE_CYCLES) as f64, sample_rate: sound::RATE }
    }
    /// Bits 0-6 : haut, bas, gauche, droite, A, B, OPTION ; bit 7 : POWER.
    fn run_frame(&mut self, buttons: u32) {
        let mut power = buttons & 0x80 != 0;
        // Démarrage par le vrai BIOS : il s'arrête une fois la pile mise ; POWER est pressé à sa place.
        if self.boot && self.core.st.halted != 0 && self.core.st.pc >= 0xFF_0000 && self.frames < 600 && self.hold == 0 {
            self.hold = 60;
        }
        if self.hold > 0 {
            self.hold -= 1;
            power = true;
        }
        if power && !self.bus.power && self.bus.io[0xB3] & 4 != 0 {
            self.bus.nmi = true;
        }
        self.bus.power = power;
        self.bus.buttons = buttons & 0x7F;
        self.bus.frame_done = false;
        while !self.bus.frame_done {
            self.step();
        }
        self.frames += 1;
    }
    fn frame(&self) -> &[u32] {
        &self.bus.video.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.bus.sound.psg.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        let d = self.bus.save();
        (!d.is_empty()).then_some(d)
    }
    fn load_ram(&mut self, data: &[u8]) {
        self.bus.load(data);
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
        self.core.jit.save_cache();
    }
    fn stats(&self) -> String {
        let name = String::from_utf8_lossy(&self.bus.chips[0].data[0x24..0x30]).trim().to_string();
        format!(
            "Neo Geo Pocket{} « {name} », BIOS {} : {} images, {} blocs exécutés, {} traduits, {} relus du cache ; Z80 {} blocs, {} traduits ; PC {:06X}{}{}",
            if self.color { " Color" } else { "" },
            if self.bus.hle { "simulé" } else { "de l'utilisateur" },
            self.frames,
            self.core.run,
            self.core.jit.compiled,
            self.core.jit.loaded,
            self.bus.z80.run,
            self.bus.z80.compiled,
            self.core.st.pc,
            if self.resets > 0 { format!(", chien de garde : {}", self.resets) } else { String::new() },
            if self.bus.off { ", console éteinte" } else { "" },
        )
    }
    fn set_verify(&mut self, on: bool) {
        self.core.set_verify(on);
        self.bus.z80.check.on = on;
        self.bus.cart_changed = true;
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("TLCS-900 : {} blocs différents de l'interpréteur sur {}", self.core.bad, self.core.run)];
        v.extend(self.core.notes.clone());
        v.extend(self.bus.z80.check.report("Z80"));
        v
    }
}
