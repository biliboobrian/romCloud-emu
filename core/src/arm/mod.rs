//! Processeurs ARM : ARM7TDMI (ARMv4T) et ARM946E-S (ARMv5TE), communs à la DS (et à une future GBA).
//!
//! - `decode` : instructions ARM et Thumb ramenées à une même forme (`Instr`) ;
//! - `interp` : interpréteur de référence (essais et `--verify` seulement) ;
//! - `recomp` : traducteur Cranelift.
//!
//! Entre deux blocs, `r[15]` est l'adresse de la prochaine instruction (sans l'avance du pipeline).
pub mod decode;
pub mod interp;
pub mod recomp;
#[cfg(test)]
mod tests;

pub const USR: u32 = 0x10;
pub const FIQ: u32 = 0x11;
pub const IRQ: u32 = 0x12;
pub const SVC: u32 = 0x13;
pub const ABT: u32 = 0x17;
pub const UND: u32 = 0x1B;
pub const SYS: u32 = 0x1F;

/// Demandes laissées par un bloc traduit (champ `pending`), traitées à sa sortie.
pub const P_SWI: u32 = 1;
pub const P_UNDEF: u32 = 2;
/// CPSR ← `tmp[0]` sous le masque `tmp[1]`.
pub const P_MSR: u32 = 3;
/// CPSR ← SPSR (retour d'exception) ; `r[15]` est déjà posé.
pub const P_RESTORE: u32 = 4;
pub const P_PABT: u32 = 5;

/// Bit de la valeur rendue par un bloc : une demande est posée dans `pending`.
pub const PENDING_BIT: u32 = 0x8000_0000;

/// État d'un processeur, lu et écrit par le code traduit (`offset_of!`).
#[repr(C)]
#[derive(Clone)]
pub struct Arm {
    pub r: [u32; 16],
    /// Drapeaux : N = bit 31 de `nf`, Z = (`zf` == 0), C et Q = 0 ou 1, V = bit 31 de `vf`.
    pub nf: u32,
    pub zf: u32,
    pub c: u32,
    pub vf: u32,
    pub q: u32,
    /// 1 : état Thumb.
    pub t: u32,
    /// Bits de contrôle du CPSR (mode, I, F ; sans T).
    pub ctl: u32,
    /// Bits 8-26 du CPSR, sans effet, gardés tels quels.
    pub other: u32,
    pub pending: u32,
    pub tmp: [u32; 20],
    /// Cycles accordés au bloc (boucles internes) et cycles du bloc déjà passés (accès lents).
    pub budget: u32,
    pub now: u32,
    /// 1 : LDR/LDM/POP vers PC changent d'état (ARMv5, sauf bit 15 du contrôle de CP15).
    pub interwork: u32,
    pub halted: u32,
    /// Interruption demandée par le matériel (IME, IE et IF).
    pub irq: u32,
    /// Tables de pages de 16 Ko (lecture, écriture 16/32 bits, écriture 8 bits) : position dans l'arène,
    /// ou `SLOW`.
    pub read_map: *const u32,
    pub write_map: *const u32,
    pub write8_map: *const u32,
    pub arena: *mut u8,
    /// Un octet par tranche de 16 octets de l'arène : elle porte du code traduit.
    pub code_map: *mut u8,
    pub helpers: [usize; 8],
    /// Machine qui possède ce processeur (routines).
    pub owner: usize,
    pub v5: bool,
    pub vectors: u32,
    /// Registres de banque : r8-r14 du mode utilisateur, r8-r14 FIQ, r13-r14 des autres modes.
    pub usr: [u32; 7],
    pub fiq: [u32; 7],
    pub bank: [[u32; 2]; 4],
    pub spsr: [u32; 5],
    /// Temps d'attente (GBA, voir `recomp::Timing`) : avance du préchargement, ou `LEAD_JUMP` après un saut
    /// que la machine doit payer.
    pub lead: u32,
    /// Instruction en cours (routines, code traduit avec temps d'attente).
    pub at: u32,
    /// Cycles d'accès par région (bits 24-31) : 16 bits hors suite et à la suite, 32 bits de même.
    pub wait: [[u8; 4]; 256],
}

pub const LEAD_JUMP: u32 = 0x8000_0000;

// SAFETY : pointeurs vers la mémoire de la machine qui possède ce processeur.
unsafe impl Send for Arm {}

/// Page sans accès direct.
pub const SLOW: u32 = 0xFFFF_FFFF;
pub const PAGE_BITS: u32 = 14;

fn bank_index(mode: u32) -> Option<usize> {
    match mode {
        IRQ => Some(0),
        SVC => Some(1),
        ABT => Some(2),
        UND => Some(3),
        _ => None,
    }
}

impl Arm {
    pub fn new(v5: bool) -> Arm {
        Arm {
            r: [0; 16],
            nf: 0,
            zf: 1,
            c: 0,
            vf: 0,
            q: 0,
            t: 0,
            ctl: 0xC0 | SVC,
            other: 0,
            pending: 0,
            tmp: [0; 20],
            budget: 0,
            now: 0,
            interwork: v5 as u32,
            halted: 0,
            irq: 0,
            read_map: std::ptr::null(),
            write_map: std::ptr::null(),
            write8_map: std::ptr::null(),
            arena: std::ptr::null_mut(),
            code_map: std::ptr::null_mut(),
            helpers: [0; 8],
            owner: 0,
            v5,
            vectors: if v5 { 0xFFFF_0000 } else { 0 },
            usr: [0; 7],
            fiq: [0; 7],
            bank: [[0; 2]; 4],
            spsr: [0; 5],
            lead: 0,
            at: 0,
            wait: [[1; 4]; 256],
        }
    }

    pub fn mode(&self) -> u32 {
        self.ctl & 0x1F
    }
    pub fn flags(&self) -> u32 {
        (self.nf & 0x8000_0000) | ((self.zf == 0) as u32) << 30 | self.c << 29 | (self.vf >> 31) << 28 | self.q << 27
    }
    pub fn cpsr(&self) -> u32 {
        self.flags() | self.other | self.ctl | self.t << 5
    }
    pub fn set_flags(&mut self, v: u32) {
        self.nf = v;
        self.zf = !v & 0x4000_0000;
        self.c = v >> 29 & 1;
        self.vf = v << 3;
        self.q = v >> 27 & 1 & self.v5 as u32;
        self.other = if self.v5 { 0 } else { v & 0x0800_0000 };
    }
    /// Écriture entière du CPSR (retour d'exception compris : bit T).
    pub fn set_cpsr(&mut self, v: u32) {
        self.set_flags(v);
        self.other |= v & 0x07FF_FF00;
        self.switch_mode(v & 0x1F);
        self.ctl = v & 0xDF;
        self.t = v >> 5 & 1;
    }
    /// Échange des registres de banque ; `ctl` est mis au nouveau mode.
    pub fn switch_mode(&mut self, new: u32) {
        let old = self.mode();
        self.ctl = self.ctl & !0x1F | new;
        if old == new {
            return;
        }
        match old {
            FIQ => self.fiq.copy_from_slice(&self.r[8..15]),
            m => {
                self.usr[..5].copy_from_slice(&self.r[8..13]);
                match bank_index(m) {
                    Some(b) => self.bank[b].copy_from_slice(&self.r[13..15]),
                    None => self.usr[5..].copy_from_slice(&self.r[13..15]),
                }
            }
        }
        match new {
            FIQ => {
                let f = self.fiq;
                self.r[8..15].copy_from_slice(&f);
            }
            m => {
                let u = self.usr;
                self.r[8..13].copy_from_slice(&u[..5]);
                let b = match bank_index(m) {
                    Some(b) => self.bank[b],
                    None => [u[5], u[6]],
                };
                self.r[13..15].copy_from_slice(&b);
            }
        }
    }
    fn spsr_index(mode: u32) -> Option<usize> {
        match mode {
            FIQ => Some(4),
            m => bank_index(m),
        }
    }
    /// SPSR du mode courant (CPSR en mode utilisateur ou système).
    pub fn get_spsr(&self) -> u32 {
        match Self::spsr_index(self.mode()) {
            Some(i) => self.spsr[i],
            None => self.cpsr(),
        }
    }
    pub fn set_spsr(&mut self, v: u32) {
        if let Some(i) = Self::spsr_index(self.mode()) {
            self.spsr[i] = v;
        }
    }
    /// Registres du mode utilisateur (LDM et STM avec ^).
    pub fn get_user(&self, r: usize) -> u32 {
        let m = self.mode();
        match r {
            8..=12 if m == FIQ => self.usr[r - 8],
            13 | 14 if m == FIQ || bank_index(m).is_some() => self.usr[r - 8],
            _ => self.r[r],
        }
    }
    pub fn set_user(&mut self, r: usize, v: u32) {
        let m = self.mode();
        match r {
            8..=12 if m == FIQ => self.usr[r - 8] = v,
            13 | 14 if m == FIQ || bank_index(m).is_some() => self.usr[r - 8] = v,
            _ => self.r[r] = v,
        }
    }
    /// MSR CPSR : `mask` sur 32 bits ; le mode utilisateur ne change que les drapeaux.
    pub fn msr_cpsr(&mut self, v: u32, mask: u32) {
        let mask = if self.mode() == USR { mask & 0xFF00_0000 } else { mask };
        let t = self.t;
        let n = self.cpsr() & !mask | v & mask;
        // Le bit 4 du mode vaut toujours 1.
        self.set_cpsr(n | 0x10);
        self.t = t;
    }
    /// Entrée d'exception ; `lr` : valeur du lien.
    pub fn exception(&mut self, vector: u32, mode: u32, lr: u32) {
        let old = self.cpsr();
        self.switch_mode(mode);
        self.set_spsr(old);
        self.r[14] = lr;
        self.t = 0;
        self.ctl |= 0x80;
        self.r[15] = self.vectors + vector;
    }
    /// Interruption : le lien est l'adresse de la prochaine instruction + 4.
    pub fn take_irq(&mut self) {
        self.exception(0x18, IRQ, self.r[15].wrapping_add(4));
    }
    /// Demandes d'un bloc (ou de l'interpréteur) à sa sortie.
    pub fn do_pending(&mut self) {
        match std::mem::take(&mut self.pending) {
            P_SWI => self.exception(8, SVC, self.r[15]),
            P_UNDEF => self.exception(4, UND, self.r[15]),
            P_PABT => self.exception(0xC, ABT, self.r[15].wrapping_add(if self.t != 0 { 2 } else { 0 })),
            P_MSR => self.msr_cpsr(self.tmp[0], self.tmp[1]),
            P_RESTORE => {
                let s = self.get_spsr();
                // Le bit 4 du mode vaut toujours 1.
                self.set_cpsr(s | 0x10);
                self.r[15] &= if self.t != 0 { !1 } else { !3 };
            }
            _ => {}
        }
    }
}

/// Accès du processeur : adresses alignées sur la taille (1, 2 ou 4 octets).
pub trait Bus {
    fn read(&mut self, a: u32, size: u32) -> u32;
    fn write(&mut self, a: u32, size: u32, v: u32);
    /// Mot (ARM) ou demi-mot (Thumb) de code.
    fn fetch(&mut self, a: u32, thumb: bool) -> u32;
    /// Registre de CP15 ; `reg` : CRn << 8 | CRm << 4 | op2.
    fn cp15_read(&mut self, cpu: &mut Arm, reg: u32) -> u32;
    fn cp15_write(&mut self, cpu: &mut Arm, reg: u32, v: u32);
}

/// Mot lu à une adresse quelconque : mot aligné tourné.
pub fn rotate_read(w: u32, a: u32) -> u32 {
    w.rotate_right((a & 3) * 8)
}
