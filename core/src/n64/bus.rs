//! Bus de la Nintendo 64 : mémoire vive (RDRAM, 8 Mo), cartouche, registres des circuits (MI, VI, AI,
//! PI, SI, SP, DP), mémoire du PIF (manettes, sauvegarde EEPROM).
//!
//! Adresses physiques :
//! 0x0000_0000 RDRAM ; 0x0400_0000 mémoire de données du RSP (DMEM), 0x0400_1000 son code (IMEM) ;
//! 0x0404_0000 registres du RSP ; 0x0410_0000 du RDP ; 0x0430_0000 MI ; 0x0440_0000 VI ; 0x0450_0000 AI ;
//! 0x0460_0000 PI ; 0x0470_0000 RI ; 0x0480_0000 SI ; 0x0800_0000 SRAM ; 0x1000_0000 cartouche ;
//! 0x1FC0_07C0 mémoire du PIF.
use std::sync::Arc;

use super::vr4300::Bus;

pub const RDRAM_SIZE: usize = 8 << 20;
/// Granularité du suivi du code traduit en RDRAM : lignes de 64 octets (des pages de 4 Ko mêlaient code
/// et données, et chaque écriture de données faisait retraduire tout le code de la page).
pub const CODE_SHIFT: u32 = 6;

// Interruptions du MI.
pub const MI_SP: u32 = 0x01;
pub const MI_SI: u32 = 0x02;
pub const MI_AI: u32 = 0x04;
pub const MI_VI: u32 = 0x08;
pub const MI_PI: u32 = 0x10;
pub const MI_DP: u32 = 0x20;

// État du RSP (SP_STATUS).
pub const SP_HALT: u32 = 0x001;
pub const SP_BROKE: u32 = 0x002;
pub const SP_INTR_BREAK: u32 = 0x040;

/// Boutons de l'application : A, B, Z, Start, haut, bas, gauche, droite, L, R, C haut, C bas, C gauche,
/// C droite ; stick analogique à part.
pub const BTN_A: u32 = 1 << 0;
pub const BTN_B: u32 = 1 << 1;
pub const BTN_Z: u32 = 1 << 2;
pub const BTN_START: u32 = 1 << 3;
pub const BTN_UP: u32 = 1 << 4;
pub const BTN_DOWN: u32 = 1 << 5;
pub const BTN_LEFT: u32 = 1 << 6;
pub const BTN_RIGHT: u32 = 1 << 7;
pub const BTN_L: u32 = 1 << 8;
pub const BTN_R: u32 = 1 << 9;
pub const BTN_CU: u32 = 1 << 10;
pub const BTN_CD: u32 = 1 << 11;
pub const BTN_CL: u32 = 1 << 12;
pub const BTN_CR: u32 = 1 << 13;

#[derive(Clone)]
pub struct N64Bus {
    pub rdram: Vec<u8>,
    pub rom: Arc<Vec<u8>>,
    pub dmem: Vec<u8>,
    pub imem: Vec<u8>,
    pub pif_ram: [u8; 64],
    // MI
    pub mi_mode: u32,
    pub mi_intr: u32,
    pub mi_mask: u32,
    // VI (registres 0 à 13)
    pub vi: [u32; 14],
    pub vi_line: u32,
    // AI : deux tampons en attente (adresse, longueur)
    pub ai_dram: u32,
    pub ai_len: u32,
    pub ai_dacrate: u32,
    pub ai_bitrate: u32,
    pub ai_control: u32,
    pub ai_fifo: Vec<(u32, u32)>,
    /// Octets déjà joués du tampon en tête (AI_LEN rend ce qui reste, comme le compteur de la console).
    pub ai_played: u32,
    // PI
    pub pi: [u32; 13],
    // SI
    pub si_dram: u32,
    pub si_status: u32,
    // RI
    pub ri: [u32; 8],
    // SP
    pub sp_mem_addr: u32,
    pub sp_dram_addr: u32,
    pub sp_status: u32,
    pub sp_semaphore: u32,
    pub sp_pc: u32,
    // DP
    pub dp_start: u32,
    pub dp_end: u32,
    pub dp_current: u32,
    pub dp_status: u32,
    /// Manette 1 : boutons de l'application et stick (−80 à 80).
    pub buttons: u32,
    pub stick: (i8, i8),
    /// Sauvegarde : EEPROM (512 octets ou 2 Ko) et SRAM.
    pub eeprom: Vec<u8>,
    /// EEPROM de 16 Kbit (2 Ko) ; sinon 4 Kbit (512 octets), le cas le plus courant.
    pub eeprom_16k: bool,
    pub sram: Vec<u8>,
    pub save_dirty: bool,
    /// Le RSP vient d'être lancé (bit HALT effacé) : la machine le fait tourner.
    pub sp_started: bool,
    /// Le RDP a reçu des commandes (DP_END écrit).
    pub dp_pending: bool,
    /// La mémoire de code du RSP a changé (son empreinte est à recalculer).
    pub imem_dirty: bool,
    /// Écritures en RDRAM par le runtime et les DMA (les accès directs du processeur se comptent par ses
    /// instructions) : le RDP ne recompare pas une image si rien n'a pu l'écrire.
    pub rdram_writes: u64,
    /// Pages de 4 Ko de RDRAM qui portent du code traduit ; une écriture dessus l'invalide.
    pub code_pages: Vec<u8>,
    /// Pages réécrites depuis la dernière vérification.
    pub dirty_pages: Vec<u32>,
    /// Essais : écritures en RDRAM notées (adresse, taille, ancienne valeur, nouvelle valeur).
    pub wlog: Option<Vec<(u32, u8, u64, u64)>>,
    pub pal: bool,
}

impl N64Bus {
    pub fn new(rom: Vec<u8>, pal: bool) -> N64Bus {
        N64Bus {
            rdram: vec![0; RDRAM_SIZE],
            rom: Arc::new(rom),
            dmem: vec![0; 0x1000],
            imem: vec![0; 0x1000],
            pif_ram: [0; 64],
            mi_mode: 0,
            mi_intr: 0,
            mi_mask: 0,
            vi: [0; 14],
            vi_line: 0,
            ai_dram: 0,
            ai_len: 0,
            ai_dacrate: 0,
            ai_bitrate: 0,
            ai_control: 0,
            ai_fifo: Vec::new(),
            ai_played: 0,
            pi: [0; 13],
            si_dram: 0,
            si_status: 0,
            ri: [0; 8],
            sp_mem_addr: 0,
            sp_dram_addr: 0,
            sp_status: SP_HALT,
            sp_semaphore: 0,
            sp_pc: 0,
            dp_start: 0,
            dp_end: 0,
            dp_current: 0,
            dp_status: 0,
            buttons: 0,
            stick: (0, 0),
            eeprom: vec![0xFF; 2048],
            eeprom_16k: false,
            sram: vec![0xFF; 0x8000],
            save_dirty: false,
            sp_started: false,
            dp_pending: false,
            imem_dirty: true,
            rdram_writes: 0,
            code_pages: vec![0; RDRAM_SIZE >> CODE_SHIFT],
            dirty_pages: Vec::new(),
            wlog: None,
            pal,
        }
    }

    pub fn raise(&mut self, bit: u32) {
        self.mi_intr |= bit;
    }
    pub fn clear(&mut self, bit: u32) {
        self.mi_intr &= !bit;
    }
    /// Interruption du MI vers le processeur (ligne IP2).
    pub fn mi_pending(&self) -> bool {
        self.mi_intr & self.mi_mask & 0x3F != 0
    }

    #[inline]
    fn rom_byte(&self, i: usize) -> u8 {
        self.rom.get(i).copied().unwrap_or(0)
    }

    /// Écriture en RDRAM : repère le code traduit réécrit.
    #[inline]
    fn touch(&mut self, a: u32) {
        self.rdram_writes += 1;
        let page = (a as usize & (RDRAM_SIZE - 1)) >> CODE_SHIFT;
        if self.code_pages[page] != 0 {
            self.code_pages[page] = 0;
            self.dirty_pages.push(page as u32);
        }
    }

    /// Plage de RDRAM écrite par un DMA.
    pub fn touch_range(&mut self, a: u32, len: u32) {
        self.rdram_writes += 1;
        let start = a as usize & (RDRAM_SIZE - 1);
        let end = (start + len as usize).min(RDRAM_SIZE);
        let mut p = start >> CODE_SHIFT;
        while p << CODE_SHIFT < end {
            if self.code_pages[p] != 0 {
                self.code_pages[p] = 0;
                self.dirty_pages.push(p as u32);
            }
            p += 1;
        }
    }

    /// Mot de code (RDRAM, cartouche, mémoires du RSP), sans effet ; 0 ailleurs.
    pub fn code_word(&self, a: u32) -> u32 {
        match a {
            0..=0x007F_FFFC => self.rd32(a),
            0x0400_0000..=0x0400_1FFF => {
                let m = if a & 0x1000 != 0 { &self.imem } else { &self.dmem };
                let i = (a & 0xFFC) as usize;
                u32::from_be_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]])
            }
            0x1000_0000..=0x1FBF_FFFF => {
                let i = (a - 0x1000_0000) as usize;
                u32::from_be_bytes([self.rom_byte(i), self.rom_byte(i + 1), self.rom_byte(i + 2), self.rom_byte(i + 3)])
            }
            _ => 0,
        }
    }

    /// Essais : note une écriture en RDRAM (avant qu'elle soit faite).
    #[inline]
    fn log_write(&mut self, a: u32, size: u8, new: u64) {
        if let Some(l) = self.wlog.as_mut() {
            let i = a as usize;
            let mut old = 0u64;
            for k in 0..size as usize {
                old = (old << 8) | self.rdram[(i + k) & (RDRAM_SIZE - 1)] as u64;
            }
            l.push((a, size, old, new));
        }
    }

    /// Essais : annule des écritures notées (dans l'ordre inverse).
    pub fn undo_writes(&mut self, log: &[(u32, u8, u64, u64)]) {
        for &(a, size, old, _) in log.iter().rev() {
            for k in 0..size as usize {
                self.rdram[(a as usize + k) & (RDRAM_SIZE - 1)] = (old >> (8 * (size as usize - 1 - k))) as u8;
            }
        }
    }

    pub fn rd32(&self, a: u32) -> u32 {
        let i = a as usize & (RDRAM_SIZE - 1) & !3;
        u32::from_be_bytes([self.rdram[i], self.rdram[i + 1], self.rdram[i + 2], self.rdram[i + 3]])
    }

    // --- Registres ---

    fn reg_read(&mut self, a: u32) -> u32 {
        match a {
            0x0404_0000 => self.sp_mem_addr,
            0x0404_0004 => self.sp_dram_addr,
            0x0404_0010 => self.sp_status,
            0x0404_0014 | 0x0404_0018 => 0,
            0x0404_001C => {
                let v = self.sp_semaphore;
                self.sp_semaphore = 1;
                v
            }
            0x0408_0000 => self.sp_pc & 0xFFC,
            0x0410_0000 => self.dp_start,
            0x0410_0004 => self.dp_end,
            0x0410_0008 => self.dp_current,
            0x0410_000C => self.dp_status,
            0x0430_0000 => self.mi_mode,
            0x0430_0004 => 0x0202_0102,
            0x0430_0008 => self.mi_intr,
            0x0430_000C => self.mi_mask,
            0x0440_0010 => (self.vi_line << 1) & 0x3FE,
            0x0440_0000..=0x0440_0034 => self.vi[((a - 0x0440_0000) >> 2) as usize],
            0x0450_0004 => self.ai_fifo.first().map(|b| b.1.saturating_sub(self.ai_played) & !7).unwrap_or(0),
            0x0450_000C => {
                let full = self.ai_fifo.len() >= 2;
                let busy = !self.ai_fifo.is_empty();
                (if full { 0x8000_0001 } else { 0 }) | if busy { 0x4000_0000 } else { 0 } | 0x0110_0000
            }
            0x0460_0010 => 0,
            0x0460_0000..=0x0460_0030 => self.pi[((a - 0x0460_0000) >> 2) as usize],
            0x0470_0000..=0x0470_001C => self.ri[((a - 0x0470_0000) >> 2) as usize],
            0x0480_0018 => self.si_status | if self.mi_intr & MI_SI != 0 { 0x1000 } else { 0 },
            0x0480_0000 => self.si_dram,
            _ => 0,
        }
    }

    fn reg_write(&mut self, a: u32, v: u32) {
        match a {
            0x0404_0000 => self.sp_mem_addr = v & 0x1FF8,
            0x0404_0004 => self.sp_dram_addr = v & 0x00FF_FFF8,
            0x0404_0008 => self.sp_dma(v, true),
            0x0404_000C => self.sp_dma(v, false),
            0x0404_0010 => self.sp_status_write(v),
            0x0404_001C => self.sp_semaphore = 0,
            0x0408_0000 => self.sp_pc = v & 0xFFC,
            0x0410_0000 => {
                self.dp_start = v & 0x00FF_FFF8;
                self.dp_current = self.dp_start;
            }
            0x0410_0004 => {
                self.dp_end = v & 0x00FF_FFF8;
                self.dp_pending = true;
            }
            0x0410_000C => {
                // Bits d'état : seuls quelques réglages (XBUS, gel) ; ignorés.
                if v & 1 != 0 {
                    self.dp_status &= !1;
                }
                if v & 2 != 0 {
                    self.dp_status |= 1;
                }
            }
            0x0430_0000 => {
                self.mi_mode = (self.mi_mode & !0x7F) | (v & 0x7F);
                if v & 0x800 != 0 {
                    self.clear(MI_DP);
                }
            }
            0x0430_000C => {
                if debug_flag("N64_TRACE_MI") {
                    eprintln!("MI_MASK ← {v:08X} (avant {:02X})", self.mi_mask);
                }
                for bit in 0..6 {
                    if v & (1 << (bit * 2)) != 0 {
                        self.mi_mask &= !(1 << bit);
                    }
                    if v & (2 << (bit * 2)) != 0 {
                        self.mi_mask |= 1 << bit;
                    }
                }
            }
            0x0440_0010 => self.clear(MI_VI),
            0x0440_0000..=0x0440_0034 => self.vi[((a - 0x0440_0000) >> 2) as usize] = v,
            0x0450_0000 => self.ai_dram = v & 0x00FF_FFF8,
            0x0450_0004 => {
                let len = v & 0x3FFF8;
                if len > 0 && self.ai_fifo.len() < 2 {
                    self.ai_fifo.push((self.ai_dram, len));
                    if self.ai_fifo.len() == 1 {
                        self.raise(MI_AI);
                    }
                }
            }
            0x0450_0008 => self.ai_control = v & 1,
            0x0450_000C => self.clear(MI_AI),
            0x0450_0010 => self.ai_dacrate = v & 0x3FFF,
            0x0450_0014 => self.ai_bitrate = v & 0xF,
            0x0460_0008 => {
                self.pi[2] = v;
                self.pi_dma_to_cart(v);
            }
            0x0460_000C => {
                self.pi[3] = v;
                self.pi_dma_to_ram(v);
            }
            0x0460_0010 => {
                if v & 2 != 0 {
                    self.clear(MI_PI);
                }
            }
            0x0460_0000..=0x0460_0030 => self.pi[((a - 0x0460_0000) >> 2) as usize] = v,
            0x0470_0000..=0x0470_001C => self.ri[((a - 0x0470_0000) >> 2) as usize] = v,
            0x0480_0000 => self.si_dram = v & 0x00FF_FFF8,
            0x0480_0004 => self.si_dma(true),
            0x0480_0010 => self.si_dma(false),
            0x0480_0018 => self.clear(MI_SI),
            _ => {}
        }
    }

    fn sp_status_write(&mut self, v: u32) {
        let mut s = self.sp_status;
        if v & 0x01 != 0 {
            s &= !SP_HALT;
            self.sp_started = true;
        }
        if v & 0x02 != 0 {
            s |= SP_HALT;
        }
        if v & 0x04 != 0 {
            s &= !SP_BROKE;
        }
        if v & 0x08 != 0 {
            self.clear(MI_SP);
        }
        if v & 0x10 != 0 {
            self.raise(MI_SP);
        }
        if v & 0x20 != 0 {
            s &= !0x20;
        }
        if v & 0x40 != 0 {
            s |= 0x20;
        }
        if v & 0x80 != 0 {
            s &= !SP_INTR_BREAK;
        }
        if v & 0x100 != 0 {
            s |= SP_INTR_BREAK;
        }
        // Signaux 0 à 7 (bits 9-24 : effacer / mettre).
        for i in 0..8 {
            if v & (1 << (9 + i * 2)) != 0 {
                s &= !(0x80 << i);
            }
            if v & (1 << (10 + i * 2)) != 0 {
                s |= 0x80 << i;
            }
        }
        self.sp_status = s;
    }

    /// DMA du RSP : `to_sp` vrai = RDRAM → DMEM/IMEM.
    pub fn sp_dma(&mut self, v: u32, to_sp: bool) {
        // Le DMA du RSP copie par mots de 8 octets : longueur arrondie au multiple de 8 supérieur.
        let len = ((v & 0xFFF) | 7) + 1;
        let count = ((v >> 12) & 0xFF) + 1;
        let skip = (v >> 20) & 0xFFF;
        let mut mem = self.sp_mem_addr;
        let mut dram = self.sp_dram_addr;
        for _ in 0..count {
            // Cas courant (pas de débordement) : copie par tranches ; la mémoire de code n'est marquée
            // changée que si son contenu change (sinon empreinte et table des blocs du RSP refaites).
            let (m0, d0, l) = ((mem & 0xFFF) as usize, dram as usize, len as usize);
            if m0 + l <= 0x1000 && d0 + l <= RDRAM_SIZE {
                let sp = if mem & 0x1000 != 0 { &mut self.imem[m0..m0 + l] } else { &mut self.dmem[m0..m0 + l] };
                let rd = &mut self.rdram[d0..d0 + l];
                if to_sp {
                    if mem & 0x1000 != 0 && *sp != *rd {
                        self.imem_dirty = true;
                    }
                    sp.copy_from_slice(rd);
                } else {
                    rd.copy_from_slice(sp);
                    self.touch_range(dram, len);
                }
                mem = (mem & 0x1000) | ((mem + len) & 0xFFF);
                dram += len + skip;
                continue;
            }
            for i in 0..len {
                let m = ((mem & 0xFFF) + i) & 0xFFF;
                let d = (dram + i) as usize & (RDRAM_SIZE - 1);
                if to_sp {
                    let b = self.rdram[d];
                    if mem & 0x1000 != 0 {
                        self.imem[m as usize] = b;
                        self.imem_dirty = true;
                    } else {
                        self.dmem[m as usize] = b;
                    }
                } else {
                    let b = if mem & 0x1000 != 0 { self.imem[m as usize] } else { self.dmem[m as usize] };
                    self.rdram[d] = b;
                }
            }
            if !to_sp {
                self.touch_range(dram, len);
            }
            mem = (mem & 0x1000) | ((mem + len) & 0xFFF);
            dram += len + skip;
        }
        self.sp_mem_addr = mem;
        self.sp_dram_addr = dram;
    }

    /// DMA de la cartouche (ou de la SRAM) vers la RDRAM.
    fn pi_dma_to_ram(&mut self, v: u32) {
        let len = (v & 0x00FF_FFFF) + 1;
        let cart = self.pi[1] & 0xFFFF_FFFE;
        let dram = self.pi[0] & 0x00FF_FFFE;
        if debug_flag("N64_TRACE_PI") {
            eprintln!("PI : cartouche {cart:08X} → RDRAM {dram:06X}, {len:X} octets");
        }
        for i in 0..len {
            let c = cart.wrapping_add(i);
            let b = if (0x1000_0000..0x1FC0_0000).contains(&c) {
                self.rom_byte((c - 0x1000_0000) as usize)
            } else if (0x0800_0000..0x1000_0000).contains(&c) {
                self.sram[((c - 0x0800_0000) as usize) % self.sram.len()]
            } else {
                0
            };
            self.rdram[(dram + i) as usize & (RDRAM_SIZE - 1)] = b;
        }
        self.touch_range(dram, len);
        self.pi[0] = dram + len;
        self.pi[1] = cart + len;
        self.raise(MI_PI);
    }

    /// DMA de la RDRAM vers la cartouche (SRAM).
    fn pi_dma_to_cart(&mut self, v: u32) {
        let len = (v & 0x00FF_FFFF) + 1;
        let cart = self.pi[1] & 0xFFFF_FFFE;
        let dram = self.pi[0] & 0x00FF_FFFE;
        if (0x0800_0000..0x1000_0000).contains(&cart) {
            for i in 0..len {
                let n = self.sram.len();
                self.sram[((cart + i - 0x0800_0000) as usize) % n] = self.rdram[(dram + i) as usize & (RDRAM_SIZE - 1)];
            }
            self.save_dirty = true;
        }
        self.raise(MI_PI);
    }

    /// DMA de l'interface série : `to_ram` vrai = mémoire du PIF → RDRAM (commandes exécutées avant).
    fn si_dma(&mut self, to_ram: bool) {
        let dram = self.si_dram as usize & (RDRAM_SIZE - 1);
        if to_ram {
            self.pif_commands();
            for i in 0..64 {
                self.rdram[(dram + i) & (RDRAM_SIZE - 1)] = self.pif_ram[i];
            }
            self.touch_range(dram as u32, 64);
        } else {
            for i in 0..64 {
                self.pif_ram[i] = self.rdram[(dram + i) & (RDRAM_SIZE - 1)];
            }
        }
        self.raise(MI_SI);
    }

    /// Commandes du bus des manettes (joybus) écrites dans la mémoire du PIF.
    fn pif_commands(&mut self) {
        if debug_flag("N64_TRACE_PIF") {
            eprintln!("PIF avant : {:02X?}", &self.pif_ram);
        }
        self.pif_commands_inner();
        if debug_flag("N64_TRACE_PIF") {
            eprintln!("PIF après : {:02X?}", &self.pif_ram);
        }
    }

    fn pif_commands_inner(&mut self) {
        let mut i = 0usize;
        let mut channel = 0;
        while i < 63 && channel < 6 {
            let tx = self.pif_ram[i];
            if tx == 0xFE {
                break;
            }
            if tx == 0xFF || tx == 0xFD {
                i += 1;
                continue;
            }
            if tx == 0 {
                channel += 1;
                i += 1;
                continue;
            }
            let tx_len = (tx & 0x3F) as usize;
            let rx_pos = i + 1;
            let rx_len = (self.pif_ram[rx_pos] & 0x3F) as usize;
            let cmd_pos = i + 2;
            let res_pos = cmd_pos + tx_len;
            if res_pos + rx_len > 64 {
                break;
            }
            let cmd: Vec<u8> = self.pif_ram[cmd_pos..cmd_pos + tx_len].to_vec();
            let reply = self.joybus(channel, &cmd);
            match reply {
                Some(r) => {
                    for (k, b) in r.iter().take(rx_len).enumerate() {
                        self.pif_ram[res_pos + k] = *b;
                    }
                }
                None => self.pif_ram[rx_pos] |= 0x80,
            }
            i = res_pos + rx_len;
            channel += 1;
        }
    }

    /// Réponse d'un appareil du bus des manettes (canal 0 : manette 1, canal 4 : EEPROM).
    fn joybus(&mut self, channel: usize, cmd: &[u8]) -> Option<Vec<u8>> {
        let c = *cmd.first()?;
        match channel {
            0 => match c {
                0x00 | 0xFF => Some(vec![0x05, 0x00, 0x02]),
                0x01 => {
                    let b = self.buttons;
                    let bit = |m: u32, v: u16| if b & m != 0 { v } else { 0 };
                    let w = bit(BTN_A, 0x8000)
                        | bit(BTN_B, 0x4000)
                        | bit(BTN_Z, 0x2000)
                        | bit(BTN_START, 0x1000)
                        | bit(BTN_UP, 0x0800)
                        | bit(BTN_DOWN, 0x0400)
                        | bit(BTN_LEFT, 0x0200)
                        | bit(BTN_RIGHT, 0x0100)
                        | bit(BTN_L, 0x0020)
                        | bit(BTN_R, 0x0010)
                        | bit(BTN_CU, 0x0008)
                        | bit(BTN_CD, 0x0004)
                        | bit(BTN_CL, 0x0002)
                        | bit(BTN_CR, 0x0001);
                    Some(vec![(w >> 8) as u8, w as u8, self.stick.0 as u8, self.stick.1 as u8])
                }
                // Mémoire d'extension : absente (lectures à zéro, écritures acceptées).
                0x02 => Some(vec![0; 33]),
                0x03 => Some(vec![0]),
                _ => None,
            },
            4 => match c {
                // Type annoncé : 0x0080 (4 Kbit) ou 0x00C0 (16 Kbit) ; un jeu qui attend l'autre type
                // échoue (et la bibliothèque de la console ne rend alors pas l'accès au bus).
                0x00 | 0xFF => Some(vec![0x00, if self.eeprom_16k { 0xC0 } else { 0x80 }, 0x00]),
                0x04 => {
                    let size = if self.eeprom_16k { 2048 } else { 512 };
                    let blk = *cmd.get(1)? as usize * 8 % size;
                    Some(self.eeprom[blk..blk + 8].to_vec())
                }
                0x05 => {
                    let size = if self.eeprom_16k { 2048 } else { 512 };
                    let blk = *cmd.get(1)? as usize * 8 % size;
                    for k in 0..8 {
                        self.eeprom[blk + k] = cmd.get(2 + k).copied().unwrap_or(0);
                    }
                    self.save_dirty = true;
                    Some(vec![0])
                }
                _ => None,
            },
            _ => None,
        }
    }
}

impl Bus for N64Bus {
    #[inline]
    fn read8(&mut self, a: u32) -> u8 {
        match a {
            0..=0x007F_FFFF => self.rdram[a as usize],
            0x0400_0000..=0x0400_0FFF => self.dmem[(a & 0xFFF) as usize],
            0x0400_1000..=0x0400_1FFF => self.imem[(a & 0xFFF) as usize],
            0x1000_0000..=0x1FBF_FFFF => self.rom_byte((a - 0x1000_0000) as usize),
            0x0800_0000..=0x0FFF_FFFF => self.sram[((a - 0x0800_0000) as usize) % self.sram.len()],
            0x1FC0_07C0..=0x1FC0_07FF => self.pif_ram[(a - 0x1FC0_07C0) as usize],
            _ => (self.read32(a & !3) >> (24 - (a & 3) * 8)) as u8,
        }
    }
    #[inline]
    fn read16(&mut self, a: u32) -> u16 {
        match a {
            0..=0x007F_FFFE => u16::from_be_bytes([self.rdram[a as usize], self.rdram[a as usize + 1]]),
            _ => ((self.read8(a) as u16) << 8) | self.read8(a + 1) as u16,
        }
    }
    #[inline]
    fn read32(&mut self, a: u32) -> u32 {
        match a {
            0..=0x007F_FFFC => self.rd32(a),
            0x0400_0000..=0x0400_1FFF => {
                let m = if a & 0x1000 != 0 { &self.imem } else { &self.dmem };
                let i = (a & 0xFFC) as usize;
                u32::from_be_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]])
            }
            0x1000_0000..=0x1FBF_FFFF => {
                let i = (a - 0x1000_0000) as usize;
                u32::from_be_bytes([self.rom_byte(i), self.rom_byte(i + 1), self.rom_byte(i + 2), self.rom_byte(i + 3)])
            }
            0x0800_0000..=0x0FFF_FFFF | 0x1FC0_07C0..=0x1FC0_07FF => {
                ((self.read8(a) as u32) << 24) | ((self.read8(a + 1) as u32) << 16) | ((self.read8(a + 2) as u32) << 8) | self.read8(a + 3) as u32
            }
            _ => self.reg_read(a),
        }
    }
    #[inline]
    fn write8(&mut self, a: u32, v: u8) {
        match a {
            0..=0x007F_FFFF => {
                self.log_write(a, 1, v as u64);
                self.rdram[a as usize] = v;
                self.touch(a);
            }
            0x0400_0000..=0x0400_0FFF => self.dmem[(a & 0xFFF) as usize] = v,
            0x0400_1000..=0x0400_1FFF => {
                self.imem[(a & 0xFFF) as usize] = v;
                self.imem_dirty = true;
            }
            0x0800_0000..=0x0FFF_FFFF => {
                let n = self.sram.len();
                self.sram[((a - 0x0800_0000) as usize) % n] = v;
                self.save_dirty = true;
            }
            0x1FC0_07C0..=0x1FC0_07FF => self.pif_ram[(a - 0x1FC0_07C0) as usize] = v,
            // Registres : un octet écrit compte pour le mot entier (comme sur la console).
            _ => self.reg_write(a & !3, (v as u32) << (24 - (a & 3) * 8)),
        }
    }
    #[inline]
    fn write16(&mut self, a: u32, v: u16) {
        match a {
            0..=0x007F_FFFE => {
                self.log_write(a, 2, v as u64);
                self.rdram[a as usize..a as usize + 2].copy_from_slice(&v.to_be_bytes());
                self.touch(a);
            }
            _ => {
                self.write8(a, (v >> 8) as u8);
                self.write8(a + 1, v as u8);
            }
        }
    }
    #[inline]
    fn write32(&mut self, a: u32, v: u32) {
        match a {
            0..=0x007F_FFFC => {
                self.log_write(a, 4, v as u64);
                let i = a as usize;
                self.rdram[i..i + 4].copy_from_slice(&v.to_be_bytes());
                self.touch(a);
            }
            0x0400_0000..=0x0400_1FFF => {
                let i = (a & 0xFFC) as usize;
                let m = if a & 0x1000 != 0 { &mut self.imem } else { &mut self.dmem };
                m[i..i + 4].copy_from_slice(&v.to_be_bytes());
                if a & 0x1000 != 0 {
                    self.imem_dirty = true;
                }
            }
            0x0800_0000..=0x0FFF_FFFF | 0x1FC0_07C0..=0x1FC0_07FF => {
                for k in 0..4 {
                    self.write8(a + k, (v >> (24 - k * 8)) as u8);
                }
                if (0x1FC0_07C0..=0x1FC0_07FF).contains(&a) && a == 0x1FC0_07FC && v & 0x20 != 0 {
                    // Bit d'acquittement du PIF.
                    self.pif_ram[63] &= !0x20;
                }
            }
            _ => self.reg_write(a, v),
        }
    }
}

/// Indicateur de mise au point (variable d'environnement), lu une fois.
fn debug_flag(name: &'static str) -> bool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static FLAGS: OnceLock<Mutex<HashMap<&'static str, bool>>> = OnceLock::new();
    let m = FLAGS.get_or_init(|| Mutex::new(HashMap::new()));
    *m.lock().unwrap().entry(name).or_insert_with(|| std::env::var(name).is_ok())
}
