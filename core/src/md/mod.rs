//! Mega Drive (Genesis) : processeur 68000 recompilé (recomp.rs), vidéo (VDP), manettes, son (Z80,
//! YM2612, PSG). L'interpréteur du 68000 (m68k.rs) ne sert qu'aux essais (`verify`).
pub mod m68k;
pub mod m68k_info;
#[cfg(test)]
mod m68k_tests;
#[cfg(test)]
mod z80_tests;
pub mod psg;
pub mod recomp;
pub mod vdp;
pub mod ym2612;
pub mod z80;
pub mod z80_recomp;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::jit::{BlockFn, Jit};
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

#[derive(Clone)]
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
    /// Le code recompilé doit rendre la main (bus du Z80, DMA, code modifié).
    pub sync: bool,
    /// Octets de la mémoire vive qui portent du code traduit ; une écriture dessus l'invalide.
    pub code_map: Vec<u8>,
    pub code_dirty: bool,
    /// Même chose pour la mémoire du Z80 (son code y est chargé par le 68000).
    pub zcode_map: Vec<u8>,
    pub zcode_dirty: bool,
    /// Octets de code du Z80 réécrits pendant qu'il tournait (valeurs et adresses que le pilote de son
    /// change dans ses propres instructions) : traduits ensuite comme des opérandes relus à l'exécution,
    /// pour ne pas tout retraduire à chaque écriture. Effacé quand le Z80 est remis à zéro (autre pilote).
    pub zsmc: Vec<u8>,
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
                    self.sync = true;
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
            self.zsmc.fill(0);
        }
        self.z80_reset = on;
    }

    fn zram_write(&mut self, a: u16, v: u8) {
        let i = (a & 0x1FFF) as usize;
        self.zram[i] = v;
        if self.zcode_map[i] != 0 {
            self.zcode_dirty = true;
            // Pendant la remise à zéro, c'est le 68000 qui charge un programme : rien à retenir.
            if !self.z80_reset {
                self.zsmc[i] = 1;
            }
        }
    }

    /// Octet de code du Z80 lu pour la traduction (sans effet sur le matériel).
    fn z80_code(&self, a: u16) -> u8 {
        match a {
            0x0000..=0x3FFF => self.zram[(a & 0x1FFF) as usize],
            0x8000..=0xFFFF => {
                let addr = (self.z80_bank << 15) | (a as u32 & 0x7FFF);
                let w = self.rom_word(addr & !1);
                if addr & 1 == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            _ => 0xFF,
        }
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
            0x0000..=0x3FFF => b.zram_write(a, v),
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
                0x0000..=0x3FFF => self.zram_write(a as u16, v),
                0x4000..=0x5FFF => self.ym.write((a & 3) as u8, v),
                0x6000..=0x60FF => self.bank_write(v),
                0x7F11 | 0x7F13 | 0x7F15 | 0x7F17 => self.psg.write(v),
                _ => {}
            },
            0xA10000..=0xA1001F => self.io_write(a, v),
            0xA11100 => {
                self.z80_busreq = v & 1 != 0;
                self.sync = true;
            }
            0xA11200 => {
                self.set_z80_reset(v & 1 == 0);
                self.sync = true;
            }
            0xC00000..=0xC0001F => {
                if a & 0x1E < 0x08 {
                    self.vdp_write16(a, ((v as u16) << 8) | v as u16);
                } else if (0x10..0x18).contains(&(a & 0x1F)) && a & 1 != 0 {
                    self.psg.write(v);
                }
            }
            0xE00000..=0xFFFFFF => {
                let i = (a & 0xFFFF) as usize;
                self.ram[i] = v;
                if self.code_map[i] != 0 {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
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
                if self.code_map[i] | self.code_map[i + 1] != 0 {
                    self.code_dirty = true;
                    self.sync = true;
                }
            }
            0xA11100 => {
                self.z80_busreq = v & 0x100 != 0;
                self.sync = true;
            }
            0xA11200 => {
                self.set_z80_reset(v & 0x100 == 0);
                self.sync = true;
            }
            _ => {
                self.write8(a, (v >> 8) as u8);
                self.write8(a + 1, v as u8);
            }
        }
    }
}

/// En tête : le processeur, dont le code recompilé reçoit l'adresse (celle de la machine).
#[repr(C)]
pub struct MegaDrive {
    pub cpu: M68k,
    pub bus: MdBus,
    pub jit: Jit,
    /// Blocs traduits depuis la mémoire vive (oubliés quand ce code est réécrit).
    ram_blocks: Vec<u32>,
    /// Blocs du Z80 (clé : `Z80_KEY | pc`), tous dans sa mémoire.
    z80_blocks: Vec<u32>,
    pub z80_blocks_run: u64,
    vint_pending: bool,
    hint_pending: bool,
    /// Essais : chaque bloc est refait par l'interpréteur de référence et comparé.
    pub verify: bool,
    pub mismatches: u64,
    pub blocks_run: u64,
    verify_log: Vec<String>,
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
            sync: false,
            code_map: vec![0; 0x10000],
            code_dirty: false,
            zcode_map: vec![0; 0x2000],
            zsmc: vec![0; 0x2000],
            zcode_dirty: false,
        };
        // Empreinte : le jeu et les sources du traducteur (un cache d'un autre traducteur est ignoré).
        let version = crate::jit::hash(concat!(include_str!("recomp.rs"), include_str!("m68k.rs")).as_bytes());
        let jit = Jit::new(dir, crate::jit::hash(&bus.rom) ^ version)?;
        let mut md = Box::new(MegaDrive {
            cpu: M68k::default(),
            bus,
            jit,
            ram_blocks: Vec::new(),
            z80_blocks: Vec::new(),
            z80_blocks_run: 0,
            vint_pending: false,
            hint_pending: false,
            verify: false,
            mismatches: 0,
            blocks_run: 0,
            verify_log: Vec::new(),
            dir: dir.map(Path::to_path_buf),
            instructions: 0,
            debt: 0,
            z80: Z80::default(),
            sound_clock: 0,
            z80_budget: 0,
            out: Vec::new(),
        });
        let h = &mut md.cpu.helpers;
        h[recomp::H_READ8] = h_read8 as *const () as usize;
        h[recomp::H_READ16] = h_read16 as *const () as usize;
        h[recomp::H_WRITE8] = h_write8 as *const () as usize;
        h[recomp::H_WRITE16] = h_write16 as *const () as usize;
        h[recomp::H_EXCEPTION] = h_exception as *const () as usize;
        h[recomp::H_DIVIDE] = h_divide as *const () as usize;
        h[recomp::H_SHIFT] = h_shift as *const () as usize;
        h[recomp::H_BCD] = h_bcd as *const () as usize;
        h[recomp::H_SET_SR] = h_set_sr as *const () as usize;
        h[recomp::H_STOP] = h_stop as *const () as usize;
        h[recomp::H_RTE] = h_rte as *const () as usize;
        let h = &mut md.z80.helpers;
        h[z80_recomp::H_READ] = hz_read as *const () as usize;
        h[z80_recomp::H_WRITE] = hz_write as *const () as usize;
        h[z80_recomp::H_IN] = hz_in as *const () as usize;
        h[z80_recomp::H_OUT] = hz_out as *const () as usize;
        h[z80_recomp::H_DAA] = hz_daa as *const () as usize;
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

    /// Interruption en attente prise si le masque de SR la permet (VBlank 6, puis ligne 4).
    fn take_interrupts(&mut self) {
        if self.vint_pending && self.bus.vdp.regs[1] & 0x20 != 0 && self.cpu.interrupt(&mut self.bus, 6) {
            self.vint_pending = false;
        } else if self.hint_pending && self.bus.vdp.regs[0] & 0x10 != 0 && self.cpu.interrupt(&mut self.bus, 4) {
            self.hint_pending = false;
        }
    }

    /// Bloc traduit qui commence au PC (traduit maintenant s'il ne l'est pas encore).
    fn block(&mut self) -> BlockFn {
        let pc = self.cpu.pc & 0xFF_FFFF;
        if let Some(f) = self.jit.get(pc) {
            return f;
        }
        let in_ram = pc >= 0xE0_0000;
        let built = {
            let bus = &self.bus;
            let code = |a: u32| -> u16 {
                let a = a & 0xFF_FFFE;
                if a >= 0xE0_0000 {
                    let i = (a & 0xFFFF) as usize;
                    ((bus.ram[i] as u16) << 8) | bus.ram[(i + 1) & 0xFFFF] as u16
                } else {
                    bus.rom_word(a)
                }
            };
            recomp::build(&*self.jit.isa, &code, pc, recomp::MAX_INSTRUCTIONS)
        };
        if in_ram {
            let mut a = pc;
            while a < built.end.max(pc + 2) {
                self.bus.code_map[(a & 0xFFFF) as usize] = 1;
                a += 1;
            }
            self.ram_blocks.push(pc);
        }
        match self.jit.compile_with(pc, built.func, !in_ram) {
            Ok(f) => f,
            Err(e) => panic!("68000 : bloc {pc:06X} non traduit : {e}"),
        }
    }

    /// Un bloc du 68000 (ou l'attente après STOP) ; rend ses cycles.
    fn exec(&mut self) -> u32 {
        self.take_interrupts();
        if self.cpu.stopped {
            return 4;
        }
        let f = self.block();
        self.blocks_run += 1;
        let c = if self.verify {
            self.run_verified(f)
        } else {
            // SAFETY : bloc traduit pour cette machine (processeur en tête, runtime dans `helpers`).
            unsafe { f(self as *mut MegaDrive as *mut u8) }
        };
        self.bus.sync = false;
        if self.bus.code_dirty {
            self.bus.code_dirty = false;
            for key in self.ram_blocks.drain(..) {
                self.jit.remove(key);
            }
            self.bus.code_map.fill(0);
        }
        c
    }

    /// Essais : le bloc, puis l'interpréteur depuis le même état ; différences notées. La suite part du
    /// résultat de l'interpréteur (la référence).
    fn run_verified(&mut self, f: BlockFn) -> u32 {
        let (cpu0, bus0) = (self.cpu.clone(), self.bus.clone());
        let start = self.cpu.pc;
        let cycles = unsafe { f(self as *mut MegaDrive as *mut u8) };
        let (cpu_j, bus_j) = (self.cpu.clone(), self.bus.clone());
        self.cpu = cpu0;
        self.bus = bus0;
        let mut done = 0;
        let mut steps = 0;
        while done < cycles && steps < 200 {
            done += self.cpu.step(&mut self.bus);
            steps += 1;
            if self.cpu.stopped {
                break;
            }
        }
        let (r, j) = (&self.cpu, &cpu_j);
        let mut diff = Vec::new();
        for i in 0..8 {
            if r.d[i] != j.d[i] {
                diff.push(format!("D{i} {:08X}≠{:08X}", r.d[i], j.d[i]));
            }
            if r.a[i] != j.a[i] {
                diff.push(format!("A{i} {:08X}≠{:08X}", r.a[i], j.a[i]));
            }
        }
        if r.sr != j.sr {
            diff.push(format!("SR {:04X}≠{:04X}", r.sr, j.sr));
        }
        if r.pc != j.pc {
            diff.push(format!("PC {:06X}≠{:06X}", r.pc, j.pc));
        }
        if r.other_sp != j.other_sp {
            diff.push(format!("USP {:08X}≠{:08X}", r.other_sp, j.other_sp));
        }
        if r.stopped != j.stopped {
            diff.push("STOP".into());
        }
        if done != cycles {
            diff.push(format!("cycles {done}≠{cycles}"));
        }
        let mem = |name: &str, a: &[u8], b: &[u8], diff: &mut Vec<String>| {
            if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
                diff.push(format!("{name}[{i:04X}] {:02X}≠{:02X}", a[i], b[i]));
            }
        };
        mem("RAM", &self.bus.ram, &bus_j.ram, &mut diff);
        mem("Z80", &self.bus.zram, &bus_j.zram, &mut diff);
        mem("VRAM", &self.bus.vdp.vram, &bus_j.vdp.vram, &mut diff);
        if self.bus.vdp.cram != bus_j.vdp.cram || self.bus.vdp.vsram != bus_j.vdp.vsram {
            diff.push("CRAM/VSRAM".into());
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("bloc {start:06X} ({steps} instructions, interpréteur ≠ recompilé) : {}", diff.join(", ")));
            }
        }
        self.instructions += steps;
        done
    }

    /// Traduction à l'import : le code atteignable depuis l'entrée et les vecteurs d'exception, en suivant
    /// sauts et appels.
    pub fn precompile_reachable(&mut self, limit: usize) -> usize {
        let rom_len = self.bus.rom.len() as u32;
        let mut work: Vec<u32> = Vec::new();
        for v in 1..64u32 {
            let a = ((self.bus.rom_word(v * 4) as u32) << 16) | self.bus.rom_word(v * 4 + 2) as u32;
            if a & 1 == 0 && a < rom_len {
                work.push(a);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut compiled = 0;
        while let Some(pc) = work.pop() {
            if compiled >= limit {
                break;
            }
            let pc = pc & 0xFF_FFFF;
            if pc & 1 != 0 || pc >= rom_len || !seen.insert(pc) || self.jit.get(pc).is_some() {
                continue;
            }
            let built = {
                let bus = &self.bus;
                let code = |a: u32| bus.rom_word(a & 0xFF_FFFE);
                recomp::build(&*self.jit.isa, &code, pc, recomp::MAX_INSTRUCTIONS)
            };
            let successors = built.successors.clone();
            if self.jit.compile(pc, built.func).is_ok() {
                compiled += 1;
                work.extend(successors);
            }
        }
        self.jit.save_cache();
        compiled
    }

    /// Fait tourner le 68000 pendant `master` horloges maîtresses (7 par cycle) ; le Z80 et le son
    /// avancent après chaque bloc (un bloc s'arrête dès que le 68000 touche au bus du Z80).
    fn run_cpu(&mut self, master: i32) {
        let mut left = master - self.debt;
        while left > 0 {
            let c = self.exec() as i32 * 7;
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
            if self.bus.z80_irq {
                let c = self.z80.irq(&mut ZBus(&mut self.bus));
                if c > 0 {
                    self.bus.z80_irq = false;
                    self.z80_budget -= c as i32 * 15;
                }
            }
            let c = if self.z80.halted {
                self.z80.ei_delay = false;
                4
            } else {
                self.exec_z80()
            };
            self.z80_budget -= c as i32 * 15;
        }
    }

    /// Un bloc du Z80 (traduit maintenant s'il ne l'est pas encore) ; rend ses cycles.
    fn exec_z80(&mut self) -> u32 {
        // Code réécrit par le 68000 pendant que le Z80 attendait.
        self.forget_z80_code();
        let pc = self.z80.pc;
        let key = Z80_KEY | pc as u32;
        let f = match self.jit.get(key) {
            Some(f) => f,
            None => {
                let built = {
                    let bus = &self.bus;
                    let code = |a: u16| bus.z80_code(a);
                    let dynamic = |a: u16| a < 0x4000 && bus.zsmc[(a & 0x1FFF) as usize] != 0;
                    z80_recomp::build_dynamic(&*self.jit.isa, &code, pc, z80_recomp::MAX_INSTRUCTIONS, &dynamic)
                };
                let mut a = pc as u32;
                while a < built.end.max(pc as u32 + 1) {
                    // Un opérande relu à l'exécution peut changer sans que le bloc soit à refaire.
                    if a < 0x4000 && !built.dynamic.contains(&(a as u16)) {
                        self.bus.zcode_map[(a & 0x1FFF) as usize] = 1;
                    }
                    a += 1;
                }
                self.z80_blocks.push(key);
                match self.jit.compile_with(key, built.func, false) {
                    Ok(f) => f,
                    Err(e) => panic!("Z80 : bloc {pc:04X} non traduit : {e}"),
                }
            }
        };
        self.z80_blocks_run += 1;
        let ctx = &mut self.z80 as *mut Z80 as *mut u8;
        let c = if self.verify {
            self.run_verified_z80(f)
        } else {
            // SAFETY : bloc traduit pour ce Z80 ; le runtime retrouve la machine depuis son adresse.
            unsafe { f(ctx) }
        };
        self.forget_z80_code();
        c
    }

    /// Blocs du Z80 oubliés si leur code a été réécrit.
    fn forget_z80_code(&mut self) {
        if self.bus.zcode_dirty {
            self.bus.zcode_dirty = false;
            for key in self.z80_blocks.drain(..) {
                self.jit.remove(key);
            }
            self.bus.zcode_map.fill(0);
        }
    }

    fn run_verified_z80(&mut self, f: BlockFn) -> u32 {
        let (z0, bus0) = (self.z80.clone(), self.bus.clone());
        let start = self.z80.pc;
        let cycles = unsafe { f(&mut self.z80 as *mut Z80 as *mut u8) };
        let (zj, bus_j) = (self.z80.clone(), self.bus.clone());
        self.z80 = z0;
        self.bus = bus0;
        let mut done = 0;
        let mut steps = 0;
        while done < cycles && steps < 200 {
            done += self.z80.step(&mut ZBus(&mut self.bus));
            steps += 1;
            if self.z80.halted || (self.z80.ei_delay && steps > 0) {
                break;
            }
        }
        let (r, j) = (&self.z80, &zj);
        let mut diff = Vec::new();
        for (name, x, y) in [
            ("A", r.a, j.a),
            ("F", r.f, j.f),
            ("B", r.b, j.b),
            ("C", r.c, j.c),
            ("D", r.d, j.d),
            ("E", r.e, j.e),
            ("H", r.h, j.h),
            ("L", r.l, j.l),
            ("R", r.r, j.r),
            ("I", r.i, j.i),
            ("IM", r.im, j.im),
        ] {
            if x != y {
                diff.push(format!("{name} {x:02X}≠{y:02X}"));
            }
        }
        for (name, x, y) in [("IX", r.ix, j.ix), ("IY", r.iy, j.iy), ("SP", r.sp, j.sp), ("PC", r.pc, j.pc)] {
            if x != y {
                diff.push(format!("{name} {x:04X}≠{y:04X}"));
            }
        }
        if r.alt != j.alt || r.iff1 != j.iff1 || r.iff2 != j.iff2 || r.halted != j.halted || r.ei_delay != j.ei_delay {
            diff.push("AF'/BC'/IFF/HALT/EI".into());
        }
        if done != cycles {
            diff.push(format!("cycles {done}≠{cycles}"));
        }
        if let Some(i) = self.bus.zram.iter().zip(&bus_j.zram).position(|(x, y)| x != y) {
            diff.push(format!("ZRAM[{i:04X}] {:02X}≠{:02X}", self.bus.zram[i], bus_j.zram[i]));
        }
        if !diff.is_empty() {
            self.mismatches += 1;
            if self.verify_log.len() < 30 {
                self.verify_log.push(format!("Z80 bloc {start:04X} ({steps} instructions) : {}", diff.join(", ")));
            }
        }
        done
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
                    self.vint_pending = true;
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
                self.hint_pending = true;
            }
            self.run_cpu(HBLANK);
            self.bus.z80_irq = false;
        }
        self.bus.vdp.status_vint = false;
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
        self.precompile_reachable(20_000)
    }

    fn set_verify(&mut self, on: bool) {
        self.verify = on;
    }

    fn verify_report(&self) -> Vec<String> {
        self.verify_log.clone()
    }

    fn flush(&mut self) {
        self.jit.save_cache();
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
            "{} ({}) : {} blocs du 68000 et {} du Z80 exécutés, {} traduits ({} relus du cache, {} nouveaux){} ; PC {:06X}, SR {:04X}, VDP reg1 {:02X} ; Z80 PC {:04X}{}{}, A01000={:02X}",
            self.title(),
            if self.bus.pal { "PAL" } else { "NTSC" },
            self.blocks_run,
            self.z80_blocks_run,
            self.jit.len(),
            self.jit.loaded,
            self.jit.compiled,
            if self.verify { format!(", {} différences avec l'interpréteur", self.mismatches) } else { String::new() },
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

/// Clés des blocs du Z80 dans le moteur commun (celles du 68000 tiennent sur 24 bits).
const Z80_KEY: u32 = 0x8000_0000;

// --- Runtime du code recompilé (reçoit l'adresse de la machine) ---

/// Machine qui contient le Z80 `z` (le code du Z80 reçoit l'adresse de son état).
fn md_of_z80<'a>(z: *mut Z80) -> &'a mut MegaDrive {
    // SAFETY : `z` est le champ `z80` d'une MegaDrive (repr(C)).
    unsafe { &mut *((z as *mut u8).sub(std::mem::offset_of!(MegaDrive, z80)) as *mut MegaDrive) }
}
extern "C" fn hz_read(z: *mut Z80, a: u32) -> u32 {
    ZBus(&mut md_of_z80(z).bus).read(a as u16) as u32
}
extern "C" fn hz_write(z: *mut Z80, a: u32, v: u32) -> u32 {
    let m = md_of_z80(z);
    ZBus(&mut m.bus).write(a as u16, v as u8);
    m.bus.zcode_dirty as u32
}
extern "C" fn hz_in(z: *mut Z80, p: u32) -> u32 {
    ZBus(&mut md_of_z80(z).bus).port_in(p as u16) as u32
}
extern "C" fn hz_out(z: *mut Z80, p: u32, v: u32) -> u32 {
    ZBus(&mut md_of_z80(z).bus).port_out(p as u16, v as u8);
    0
}
extern "C" fn hz_daa(a: u32, f: u32) -> u32 {
    let (a, f) = z80::daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}

fn md<'a>(p: *mut MegaDrive) -> &'a mut MegaDrive {
    // SAFETY : appelé par le code recompilé avec l'adresse de la machine qui l'exécute.
    unsafe { &mut *p }
}
extern "C" fn h_read8(m: *mut MegaDrive, a: u32) -> u32 {
    md(m).bus.read8(a) as u32
}
extern "C" fn h_read16(m: *mut MegaDrive, a: u32) -> u32 {
    md(m).bus.read16(a) as u32
}
extern "C" fn h_write8(m: *mut MegaDrive, a: u32, v: u32) -> u32 {
    let m = md(m);
    m.bus.write8(a, v as u8);
    m.bus.sync as u32
}
extern "C" fn h_write16(m: *mut MegaDrive, a: u32, v: u32) -> u32 {
    let m = md(m);
    m.bus.write16(a, v as u16);
    m.bus.sync as u32
}
extern "C" fn h_exception(m: *mut MegaDrive, vector: u32) -> u32 {
    let m = md(m);
    m.cpu.cycles = 0;
    m.cpu.exception(&mut m.bus, vector);
    m.cpu.cycles
}
extern "C" fn h_divide(m: *mut MegaDrive, info: u32, s: u32) -> u32 {
    let m = md(m);
    m.cpu.cycles = 0;
    let exc = m.cpu.divide(&mut m.bus, (info & 7) as usize, info & 0x100 != 0, s);
    m.cpu.cycles | (exc as u32) << 16
}
extern "C" fn h_shift(packed: u32, v: u32, count: u32, sr: u32) -> u64 {
    let (r, sr) = m68k::shift_op((packed & 3) as u16, packed & 4 != 0, packed >> 3, count, v, sr as u16);
    r as u64 | (sr as u64) << 32
}
extern "C" fn h_bcd(add: u32, d: u32, s: u32, sr: u32) -> u32 {
    let (r, sr) = m68k::bcd_op(add != 0, d, s, sr as u16);
    r | (sr as u32) << 16
}
extern "C" fn h_set_sr(m: *mut MegaDrive, v: u32) -> u32 {
    md(m).cpu.set_sr(v as u16);
    0
}
extern "C" fn h_stop(m: *mut MegaDrive, v: u32) -> u32 {
    let m = md(m);
    m.cpu.set_sr(v as u16);
    m.cpu.stopped = true;
    0
}
extern "C" fn h_rte(m: *mut MegaDrive) -> u32 {
    let m = md(m);
    let sr = m.cpu.pop16(&mut m.bus);
    m.cpu.pc = m.cpu.pop32(&mut m.bus);
    m.cpu.set_sr(sr);
    0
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
