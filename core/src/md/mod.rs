//! Mega Drive (Genesis) : processeur 68000, vidéo (VDP), manettes, son (Z80, YM2612, PSG).
//! Interpréteur de référence ; le recompilateur du 68000 sera vérifié contre lui.
pub mod m68k;
pub mod psg;
pub mod vdp;
pub mod ym2612;
pub mod z80;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::system::{Machine, SystemInfo};
use m68k::{Bus68k, M68k};
use psg::Psg;
use vdp::Vdp;
use ym2612::Ym2612;
use z80::{BusZ80, Z80};

/// Boutons de l'application : A, B, C, Start, haut, bas, gauche, droite.
pub const BTN_A: u32 = 0x01;
pub const BTN_B: u32 = 0x02;
pub const BTN_C: u32 = 0x04;
pub const BTN_START: u32 = 0x08;
pub const BTN_UP: u32 = 0x10;
pub const BTN_DOWN: u32 = 0x20;
pub const BTN_LEFT: u32 = 0x40;
pub const BTN_RIGHT: u32 = 0x80;

pub struct MdBus {
    pub rom: Arc<Vec<u8>>,
    pub ram: Vec<u8>,
    pub zram: Vec<u8>,
    pub vdp: Vdp,
    pub z80_busreq: bool,
    pub z80_reset: bool,
    pub pal: bool,
    pub overseas: bool,
    pub buttons: u32,
    io_data: [u8; 3],
    io_ctrl: [u8; 3],
    pub sram: Vec<u8>,
    sram_start: u32,
    sram_end: u32,
    pub sram_dirty: bool,
    /// Demande de DMA (source, mots) faite par une écriture de commande, exécutée par la machine.
    dma: Option<vdp::DmaRequest>,
    hpos: u16,
    pub ym: Ym2612,
    pub psg: Psg,
    /// Fenêtre du Z80 sur le bus du 68000 (0x8000-0xFFFF) : bits 23..15 de l'adresse.
    z80_bank: u32,
    /// Interruption du Z80 (début du retour de trame), tenue pendant une ligne.
    z80_irq: bool,
    psg_clock: u32,
    /// Son produit (stéréo entrelacée) depuis le dernier `take_audio`.
    audio: Vec<i16>,
}

impl MdBus {
    fn rom_word(&self, a: u32) -> u16 {
        let a = (a as usize) & !1;
        let len = self.rom.len();
        if a + 1 < len {
            ((self.rom[a] as u16) << 8) | self.rom[a + 1] as u16
        } else {
            0xFFFF
        }
    }

    fn in_sram(&self, a: u32) -> bool {
        !self.sram.is_empty() && a >= self.sram_start && a <= self.sram_end
    }

    /// Port de manette 1 (manette à 3 boutons) : selon TH (bit 6 de la donnée écrite).
    fn pad_read(&self, port: usize) -> u8 {
        if port != 0 {
            return 0x7F;
        }
        let b = self.buttons;
        let th = self.io_data[0] & 0x40 != 0;
        // Bits à 0 pour les boutons enfoncés.
        let bit = |m: u32, v: u8| if b & m != 0 { v } else { 0 };
        if th {
            let pressed = bit(BTN_UP, 0x01) | bit(BTN_DOWN, 0x02) | bit(BTN_LEFT, 0x04) | bit(BTN_RIGHT, 0x08) | bit(BTN_B, 0x10) | bit(BTN_C, 0x20);
            0x40 | (0x3F & !pressed)
        } else {
            // TH à 0 : gauche et droite lues à 0, A et Start à la place de B et C.
            let pressed = bit(BTN_UP, 0x01) | bit(BTN_DOWN, 0x02) | 0x0C | bit(BTN_A, 0x10) | bit(BTN_START, 0x20);
            0x3F & !pressed
        }
    }

    fn io_read(&mut self, a: u32) -> u8 {
        match (a & 0x1F) | 1 {
            0x01 => (if self.overseas { 0x80 } else { 0 }) | (if self.pal { 0x40 } else { 0 }) | 0x20,
            0x03 => (self.pad_read(0) & !self.io_ctrl[0] & 0x7F) | (self.io_data[0] & self.io_ctrl[0] & 0x7F),
            0x05 => self.pad_read(1),
            0x07 => 0x7F,
            0x09 => self.io_ctrl[0],
            0x0B => self.io_ctrl[1],
            0x0D => self.io_ctrl[2],
            _ => 0,
        }
    }

    fn io_write(&mut self, a: u32, v: u8) {
        match (a & 0x1F) | 1 {
            0x03 => self.io_data[0] = v,
            0x05 => self.io_data[1] = v,
            0x07 => self.io_data[2] = v,
            0x09 => self.io_ctrl[0] = v,
            0x0B => self.io_ctrl[1] = v,
            0x0D => self.io_ctrl[2] = v,
            _ => {}
        }
    }

    fn vdp_read16(&mut self, a: u32) -> u16 {
        match a & 0x1E {
            0x00 | 0x02 => self.vdp.read_data(),
            0x04 | 0x06 => self.vdp.read_status(),
            0x08..=0x0E => self.vdp.hv_counter(self.hpos),
            _ => 0xFFFF,
        }
    }
    fn vdp_write16(&mut self, a: u32, v: u16) {
        match a & 0x1E {
            0x00 | 0x02 => self.vdp.write_data(v),
            0x04 | 0x06 => {
                if let Some(req) = self.vdp.write_control(v) {
                    self.dma = Some(req);
                }
            }
            _ => {} // PSG (0x11) : son à venir
        }
    }
}

impl MdBus {
    fn set_z80_reset(&mut self, on: bool) {
        if on && !self.z80_reset {
            self.ym.reset();
        }
        self.z80_reset = on;
    }

    fn bank_write(&mut self, v: u8) {
        self.z80_bank = ((self.z80_bank >> 1) | (((v & 1) as u32) << 8)) & 0x1FF;
    }

    /// Un échantillon du YM2612 (horloge / 1008), le PSG avancé d'autant (horloge / 240) et mélangé.
    fn sound_sample(&mut self) {
        let (l, r) = self.ym.sample();
        self.psg_clock += 1008;
        while self.psg_clock >= 240 {
            self.psg_clock -= 240;
            self.psg.clock();
        }
        let p = self.psg.output();
        let mix = |v: i32| ((v * 3 / 4) + p).clamp(-32768, 32767) as i16;
        self.audio.push(mix(l));
        self.audio.push(mix(r));
    }
}

/// Le Z80 voit sa mémoire, le YM2612, le registre de fenêtre, le PSG et une fenêtre de 32 Ko du 68000.
struct ZBus<'a>(&'a mut MdBus);

impl BusZ80 for ZBus<'_> {
    fn read(&mut self, a: u16) -> u8 {
        let b = &mut *self.0;
        match a {
            0x0000..=0x3FFF => b.zram[(a & 0x1FFF) as usize],
            0x4000..=0x5FFF => b.ym.status(),
            0x6000..=0x7EFF => 0xFF,
            0x7F00..=0x7FFF => b.read8(0xC00000 | (a as u32 & 0xFF)),
            _ => {
                let addr = (b.z80_bank << 15) | (a as u32 & 0x7FFF);
                if (0xA00000..0xA10000).contains(&addr) {
                    0xFF
                } else {
                    b.read8(addr)
                }
            }
        }
    }
    fn write(&mut self, a: u16, v: u8) {
        let b = &mut *self.0;
        match a {
            0x0000..=0x3FFF => b.zram[(a & 0x1FFF) as usize] = v,
            0x4000..=0x5FFF => b.ym.write((a & 3) as u8, v),
            0x6000..=0x60FF => b.bank_write(v),
            0x7F00..=0x7FFF => b.write8(0xC00000 | (a as u32 & 0xFF), v),
            0x8000..=0xFFFF => {
                let addr = (b.z80_bank << 15) | (a as u32 & 0x7FFF);
                if !(0xA00000..0xA10000).contains(&addr) {
                    b.write8(addr, v);
                }
            }
            _ => {}
        }
    }
}

impl Bus68k for MdBus {
    fn read8(&mut self, a: u32) -> u8 {
        let a = a & 0xFF_FFFF;
        match a {
            0x000000..=0x3FFFFF => {
                if self.in_sram(a) {
                    return self.sram[((a - self.sram_start) >> 1) as usize % self.sram.len().max(1)];
                }
                let w = self.rom_word(a);
                if a & 1 == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0xA00000..=0xA0FFFF => {
                if a & 0xFFFF < 0x4000 {
                    self.zram[(a & 0x1FFF) as usize]
                } else if a & 0xFFFF < 0x6000 {
                    self.ym.status()
                } else {
                    0xFF
                }
            }
            0xA10000..=0xA1001F => self.io_read(a),
            0xA11100 | 0xA11101 => {
                // Bit 0 à 0 : bus du Z80 accordé au 68000.
                if self.z80_busreq {
                    0x00
                } else {
                    0x01
                }
            }
            0xC00000..=0xC0001F => {
                let w = self.vdp_read16(a);
                if a & 1 == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0xE00000..=0xFFFFFF => self.ram[(a & 0xFFFF) as usize],
            _ => 0xFF,
        }
    }

    fn read16(&mut self, a: u32) -> u16 {
        let a = a & 0xFF_FFFE;
        match a {
            0x000000..=0x3FFFFF if !self.in_sram(a) => self.rom_word(a),
            0xC00000..=0xC0001F => self.vdp_read16(a),
            0xE00000..=0xFFFFFF => {
                let i = (a & 0xFFFF) as usize;
                ((self.ram[i] as u16) << 8) | self.ram[i + 1] as u16
            }
            _ => ((self.read8(a) as u16) << 8) | self.read8(a + 1) as u16,
        }
    }

    fn write8(&mut self, a: u32, v: u8) {
        let a = a & 0xFF_FFFF;
        match a {
            0x000000..=0x3FFFFF => {
                if self.in_sram(a) {
                    let i = ((a - self.sram_start) >> 1) as usize % self.sram.len().max(1);
                    self.sram[i] = v;
                    self.sram_dirty = true;
                }
            }
            0xA00000..=0xA0FFFF => match a & 0xFFFF {
                0x0000..=0x3FFF => self.zram[(a & 0x1FFF) as usize] = v,
                0x4000..=0x5FFF => self.ym.write((a & 3) as u8, v),
                0x6000..=0x60FF => self.bank_write(v),
                0x7F11 | 0x7F13 | 0x7F15 | 0x7F17 => self.psg.write(v),
                _ => {}
            },
            0xA10000..=0xA1001F => self.io_write(a, v),
            0xA11100 => self.z80_busreq = v & 1 != 0,
            0xA11200 => self.set_z80_reset(v & 1 == 0),
            0xC00000..=0xC0001F => {
                if a & 0x1E < 0x08 {
                    self.vdp_write16(a, ((v as u16) << 8) | v as u16);
                } else if (0x10..0x18).contains(&(a & 0x1F)) && a & 1 != 0 {
                    self.psg.write(v);
                }
            }
            0xE00000..=0xFFFFFF => self.ram[(a & 0xFFFF) as usize] = v,
            _ => {}
        }
    }

    fn write16(&mut self, a: u32, v: u16) {
        let a = a & 0xFF_FFFE;
        match a {
            0xC00010..=0xC00017 => self.psg.write(v as u8),
            0xC00000..=0xC0001F => self.vdp_write16(a, v),
            // Bus du Z80 sur 8 bits : seul l'octet fort est écrit.
            0xA00000..=0xA0FFFF => self.write8(a, (v >> 8) as u8),
            0xE00000..=0xFFFFFF => {
                let i = (a & 0xFFFF) as usize;
                self.ram[i] = (v >> 8) as u8;
                self.ram[i + 1] = v as u8;
            }
            0xA11100 => self.z80_busreq = v & 0x100 != 0,
            0xA11200 => self.set_z80_reset(v & 0x100 == 0),
            _ => {
                self.write8(a, (v >> 8) as u8);
                self.write8(a + 1, v as u8);
            }
        }
    }
}

pub struct MegaDrive {
    pub cpu: M68k,
    pub bus: MdBus,
    pub dir: Option<PathBuf>,
    pub instructions: u64,
    /// Cycles du 68000 en avance (instruction qui dépasse la ligne).
    debt: i32,
    pub z80: Z80,
    /// Horloges maîtresses en attente pour le son (échantillon du YM2612 toutes les 1008).
    sound_clock: i32,
    /// Horloges maîtresses d'avance (ou de retard) du Z80.
    z80_budget: i32,
    /// Image à la largeur courante (320 ou 256), lignes contiguës.
    out: Vec<u32>,
}

impl MegaDrive {
    pub fn new(rom: Vec<u8>, dir: Option<&Path>) -> Result<Box<MegaDrive>, String> {
        if rom.len() < 0x200 {
            return Err("fichier trop court pour une cartouche de Mega Drive".into());
        }
        let rom = deinterleave_smd(rom);
        let (pal, overseas) = region(&rom[0x1F0..0x1F3]);
        // Sauvegarde : « RA » en 0x1B0, adresses de début et de fin.
        let (mut sram, mut sram_start, mut sram_end) = (Vec::new(), 0, 0);
        if &rom[0x1B0..0x1B2] == b"RA" {
            let rd = |i: usize| u32::from_be_bytes([rom[i], rom[i + 1], rom[i + 2], rom[i + 3]]);
            sram_start = rd(0x1B4) & !1;
            sram_end = rd(0x1B8) | 1;
            if sram_end > sram_start && sram_end - sram_start < 0x20000 {
                sram = vec![0xFF; ((sram_end - sram_start) / 2 + 1) as usize];
            }
        }
        let bus = MdBus {
            rom: Arc::new(rom),
            ram: vec![0; 0x10000],
            zram: vec![0; 0x2000],
            vdp: Vdp::new(pal),
            z80_busreq: false,
            z80_reset: true,
            pal,
            overseas,
            buttons: 0,
            io_data: [0x7F; 3],
            io_ctrl: [0; 3],
            sram,
            sram_start,
            sram_end,
            sram_dirty: false,
            dma: None,
            hpos: 0,
            ym: Ym2612::new(),
            psg: Psg::new(),
            z80_bank: 0,
            z80_irq: false,
            psg_clock: 0,
            audio: Vec::new(),
        };
        let mut md = Box::new(MegaDrive { cpu: M68k::default(), bus, dir: dir.map(Path::to_path_buf), instructions: 0, debt: 0, z80: Z80::default(), sound_clock: 0, z80_budget: 0, out: Vec::new() });
        md.z80.reset();
        md.cpu.reset(&mut md.bus);
        if let Some(save) = md.save_path().and_then(|p| std::fs::read(p).ok()) {
            md.load_ram(&save);
        }
        Ok(md)
    }

    pub fn title(&self) -> String {
        let t = &self.bus.rom[0x150..0x180];
        let s: String = t.iter().map(|&c| if c.is_ascii_graphic() || c == b' ' { c as char } else { ' ' }).collect();
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn save_path(&self) -> Option<PathBuf> {
        if self.bus.sram.is_empty() {
            return None;
        }
        self.dir.as_ref().map(|d| d.join("cartouche.srm"))
    }

    /// DMA du 68000 vers le VDP demandé par la dernière commande.
    fn run_dma(&mut self) {
        if let Some(req) = self.bus.dma.take() {
            let mut src = req.source;
            for _ in 0..req.words {
                let w = self.bus.read16(src);
                self.bus.vdp.dma_word(w);
                src = (src & 0xFE_0000) | (src.wrapping_add(2) & 0x1_FFFF);
            }
            self.bus.vdp.dma_done(req.words);
            self.debt += (req.words / 2) as i32 * 7;
        }
    }

    /// Fait tourner le 68000 pendant `master` horloges maîtresses (7 par cycle) ; le Z80 et le son
    /// avancent après chaque instruction, pour qu'il voie les courts instants où le 68000 lui rend le bus.
    fn run_cpu(&mut self, master: i32) {
        let mut left = master - self.debt;
        while left > 0 {
            let c = self.cpu.step(&mut self.bus) as i32 * 7;
            self.instructions += 1;
            left -= c;
            self.advance_sound(c);
            if self.bus.dma.is_some() {
                self.run_dma();
            }
        }
        self.debt = -left;
    }

    /// Z80 pendant `master` horloges maîtresses (15 horloges par cycle du Z80).
    fn run_z80(&mut self, master: i32) {
        if self.bus.z80_reset {
            self.z80.reset();
            self.z80_budget = 0;
            return;
        }
        if self.bus.z80_busreq {
            self.z80_budget = 0;
            return;
        }
        self.z80_budget += master;
        while self.z80_budget > 0 {
            let mut bus = ZBus(&mut self.bus);
            if bus.0.z80_irq {
                let c = self.z80.irq(&mut bus);
                if c > 0 {
                    bus.0.z80_irq = false;
                    self.z80_budget -= c as i32 * 15;
                }
            }
            let c = self.z80.step(&mut bus);
            self.z80_budget -= c as i32 * 15;
        }
    }

    /// Z80, YM2612 et PSG avancés de `master` horloges maîtresses.
    fn advance_sound(&mut self, master: i32) {
        self.run_z80(master);
        self.sound_clock += master;
        while self.sound_clock >= 1008 {
            self.sound_clock -= 1008;
            self.bus.sound_sample();
        }
    }
}

impl Machine for MegaDrive {
    fn info(&self) -> SystemInfo {
        SystemInfo {
            width: self.bus.vdp.width as u32,
            height: self.bus.vdp.height as u32,
            fps: if self.bus.pal { 53_203_424.0 / (3420.0 * 313.0) } else { 53_693_175.0 / (3420.0 * 262.0) },
            // Une sortie par échantillon du YM2612 : horloge maîtresse / 1008.
            sample_rate: if self.bus.pal { 52_781 } else { 53_267 },
        }
    }

    fn run_frame(&mut self, buttons: u32) {
        self.bus.buttons = buttons;
        let total = if self.bus.pal { 313 } else { 262 };
        // 3420 horloges maîtresses par ligne (68000 à 1/7), dont 588 de retour de ligne.
        const LINE: i32 = 3420;
        const HBLANK: i32 = 588;
        for line in 0..total {
            self.bus.vdp.line = line as u16;
            let visible = (line as u16) < self.bus.vdp.lines();
            self.bus.vdp.vblank = !visible;
            if line as u16 == self.bus.vdp.lines() {
                // VBlank : interruption de niveau 6.
                self.bus.vdp.status_vint = true;
                if self.bus.vdp.regs[1] & 0x20 != 0 {
                    self.cpu.interrupt(&mut self.bus, 6);
                }
                self.bus.z80_irq = true;
            }
            self.bus.vdp.hblank = false;
            self.bus.hpos = 0;
            self.run_cpu(LINE - HBLANK);
            if visible {
                self.bus.vdp.render_line(line);
            }
            self.bus.vdp.hblank = true;
            self.bus.hpos = 0xA0;
            if self.bus.vdp.hint_tick(line) {
                self.cpu.interrupt(&mut self.bus, 4);
            }
            self.run_cpu(HBLANK);
            self.bus.z80_irq = false;
        }
        self.bus.vdp.status_vint = false;
        // Mise au point : RCN_MD_TRACE=<n> note les n instructions suivantes (pc, code, registres).
        if let Some(n) = std::env::var("RCN_MD_TRACE").ok().and_then(|v| v.parse::<u32>().ok()) {
            for _ in 0..n {
                let pc = self.cpu.pc;
                let op = self.bus.read16(pc);
                self.cpu.step(&mut self.bus);
                eprintln!("{pc:06X} {op:04X} sr {:04X} d0 {:08X} d1 {:08X} a0 {:08X} a7 {:08X}", self.cpu.sr, self.cpu.d[0], self.cpu.d[1], self.cpu.a[0], self.cpu.a[7]);
            }
        }
        let (w, h) = (self.bus.vdp.width, self.bus.vdp.height);
        self.out.clear();
        for y in 0..h {
            self.out.extend_from_slice(&self.bus.vdp.frame[y * vdp::MAX_W..y * vdp::MAX_W + w]);
        }
    }

    fn frame(&self) -> &[u32] {
        &self.out
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.extend_from_slice(&self.bus.audio);
        self.bus.audio.clear();
    }

    fn save_ram(&self) -> Option<Vec<u8>> {
        if self.bus.sram.is_empty() {
            None
        } else {
            Some(self.bus.sram.clone())
        }
    }

    fn load_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.bus.sram.len());
        self.bus.sram[..n].copy_from_slice(&data[..n]);
    }

    fn precompile(&mut self) -> usize {
        0
    }

    fn flush(&mut self) {
        if self.bus.sram_dirty {
            if let (Some(path), Some(data)) = (self.save_path(), self.save_ram()) {
                if std::fs::write(&path, &data).is_ok() {
                    self.bus.sram_dirty = false;
                }
            }
        }
    }

    fn stats(&self) -> String {
        format!(
            "{} ({}) : {} instructions interprétées ; PC {:06X}, SR {:04X}, VDP reg1 {:02X} ; Z80 PC {:04X}{}{}, A01000={:02X}",
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.instructions,
            self.cpu.pc,
            self.cpu.sr,
            self.bus.vdp.regs[1],
            self.z80.pc,
            if self.bus.z80_reset { " (reset)" } else { "" },
            if self.bus.z80_busreq { " (bus 68k)" } else { "" },
            self.bus.zram[0x1000]
        )
    }
}

/// Région de l'en-tête : lettres (« J », « U », « E ») ou chiffre hexadécimal (1 : Japon, 4 : Amérique,
/// 8 : Europe). Rend (PAL, export) ; un jeu vendu aussi en NTSC tourne en NTSC.
fn region(field: &[u8]) -> (bool, bool) {
    let (mut jp, mut us, mut eu) = (false, false, false);
    let letters = field.iter().any(|c| matches!(c, b'J' | b'U' | b'E'));
    if letters {
        jp = field.contains(&b'J');
        us = field.contains(&b'U');
        eu = field.contains(&b'E');
    } else if let Some(v) = (field[0] as char).to_digit(16) {
        jp = v & 1 != 0;
        us = v & 4 != 0;
        eu = v & 8 != 0;
    }
    if !(jp || us || eu) {
        return (false, true);
    }
    (eu && !us && !jp, us || eu)
}

/// Fichiers .smd (copieur Super Magic Drive) : en-tête de 512 octets et blocs de 16 Ko entrelacés.
fn deinterleave_smd(rom: Vec<u8>) -> Vec<u8> {
    if rom.len() % 0x4000 != 512 || rom.get(8) != Some(&0xAA) || rom.get(9) != Some(&0xBB) {
        return rom;
    }
    let body = &rom[512..];
    let mut out = vec![0u8; body.len()];
    for (b, block) in body.chunks(0x4000).enumerate() {
        let base = b * 0x4000;
        for i in 0..0x2000 {
            out[base + i * 2 + 1] = block[i];
            out[base + i * 2] = block[0x2000 + i];
        }
    }
    out
}
