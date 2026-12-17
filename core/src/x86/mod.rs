//! Processeur IA-32 (Pentium III) : décodage, interpréteur de référence, recompilateur.
//! - `decode` : octets → `Insn`, partagé par l'interpréteur et le traducteur ;
//! - `mem` : espace d'adressage (table de pages logicielle), périphériques, pages de code ;
//! - `interp` : entiers et système ; `fpu` (x87, 80 bits, sur `soft`) ; `simd` (MMX, SSE) ;
//! - `recomp` : traduction en Cranelift ; `engine` : blocs, enchaînement, code réécrit, cache ;
//! - `native` (essais, x86-64) : exécution des mêmes octets par le processeur du PC, en mode 32 bits.
pub mod ahead;
pub mod decode;
pub mod engine;
pub mod fpu;
pub mod interp;
pub mod mem;
pub mod recomp;
pub mod simd;
pub mod soft;
pub mod trans;

#[cfg(all(test, target_arch = "x86_64", windows))]
mod native;
#[cfg(all(test, target_arch = "x86_64", windows))]
mod tests;

pub const EAX: usize = 0;
pub const ECX: usize = 1;
pub const EDX: usize = 2;
pub const EBX: usize = 3;
pub const ESP: usize = 4;
pub const EBP: usize = 5;
pub const ESI: usize = 6;
pub const EDI: usize = 7;

pub const CF: u32 = 1;
pub const PF: u32 = 4;
pub const AF: u32 = 0x10;
pub const ZF: u32 = 0x40;
pub const SF: u32 = 0x80;
pub const TF: u32 = 0x100;
pub const IF: u32 = 0x200;
pub const DF: u32 = 0x400;
pub const OF: u32 = 0x800;
pub const ARITH: u32 = CF | PF | AF | ZF | SF | OF;

pub const ES: usize = 0;
pub const CS: usize = 1;
pub const SS: usize = 2;
pub const DS: usize = 3;
pub const FS: usize = 4;
pub const GS: usize = 5;

/// Exceptions du processeur.
pub const EXC_DE: u32 = 0;
pub const EXC_DB: u32 = 1;
pub const EXC_BP: u32 = 3;
pub const EXC_OF: u32 = 4;
pub const EXC_BR: u32 = 5;
pub const EXC_UD: u32 = 6;
pub const EXC_GP: u32 = 13;
pub const EXC_PF: u32 = 14;
pub const EXC_MF: u32 = 16;
pub const EXC_XM: u32 = 19;
/// Interruption logicielle INT n : 0x100 | n.
pub const EXC_INT: u32 = 0x100;

/// Pourquoi une instruction ne s'est pas terminée.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Exception (numéro ; l'adresse fautive est dans `fault_addr`, le code d'erreur dans `fault_err`).
    Fault(u32),
    /// Écriture sur du code traduit : l'instruction est à refaire seule (le code est alors oublié).
    Smc,
}
pub type R<T> = Result<T, Stop>;

/// Code de sortie des blocs.
pub const EXIT_NEXT: u32 = 0;
pub const EXIT_FAULT: u32 = 1;
pub const EXIT_SMC: u32 = 2;
/// Bloc traduit pour un autre état de la FPU (sommet de pile, mode) : variante à choisir.
pub const EXIT_VARIANT: u32 = 3;
/// Une hypothèse de la voie rapide FPU/SSE ne tient pas : l'instruction est à refaire en voie lente.
pub const EXIT_SLOW: u32 = 4;
/// HLT, ou appel d'une routine du système (voir `Engine::run`).
/// Accès mémoire hors de la voie directe : l'instruction est à refaire seule.
pub const EXIT_MEM: u32 = 6;

pub const N_HELPERS: usize = 32;

/// État du processeur. Le début (repr C) est lu et écrit par le code traduit.
#[repr(C, align(16))]
pub struct Cpu {
    pub xmm: [[u32; 4]; 8],
    pub r: [u32; 8],
    pub eip: u32,
    /// Bits de contrôle d'EFLAGS (DF, IF, TF, ID…) ; les six bits arithmétiques sont dans `fres`/`faux`.
    pub eflags: u32,
    /// Drapeaux paresseux, forme unique : `fres` (résultat étendu en signe : ZF, SF, PF) et `faux`
    /// (bit 31 CF ; bit 31 ^ bit 30 OF ; bit 3 AF ; bit 0 inverse SF ; octet 1 : corrige PF).
    pub fres: u32,
    pub faux: u32,
    pub seg_base: [u32; 6],
    pub seg: [u16; 8],
    /// Instructions encore permises avant de rendre la main.
    pub budget: i32,
    pub fault: u32,
    pub fault_addr: u32,
    pub fault_err: u32,
    /// x87 : registres physiques, forme étendue (mantisse, exposant + signe).
    pub fm: [u64; 8],
    pub fe: [u16; 8],
    /// Forme double des registres dont le bit de `fdbl` est mis (la forme étendue n'est alors pas à jour).
    pub fd: [f64; 8],
    pub fdbl: u32,
    /// Registres non vides (bit = registre physique).
    pub fvalid: u32,
    pub ftop: u32,
    pub fcw: u32,
    /// Mot d'état sans le sommet de pile.
    pub fsw: u32,
    pub mxcsr: u32,
    pub cr: [u32; 5],
    /// Dernier résultat d'une routine (adresse, valeur large) lu par le code traduit.
    pub tmp: [u32; 4],
    /// Pages : base de l'hôte moins adresse (0 : voie lente), en lecture puis en écriture.
    pub rd: *const usize,
    pub wr: *const usize,
    /// Table d'enchaînement : (adresse, fonction) par octet de poids faible de l'adresse.
    pub fast: *const FastEntry,
    pub helpers: [usize; N_HELPERS],
    /// Bits de contrôle de la FPU attendus par la voie rapide (tenus à jour avec `fcw`).
    pub tsc: u64,
    pub budget0: i32,
    pub hle: u32,
    pub mem: mem::Mem,
    pub cpuid_xbox: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FastEntry {
    pub tag: u64,
    pub func: usize,
}

pub const FAST_BITS: usize = 16;

impl Cpu {
    pub fn new(ram: usize) -> Box<Cpu> {
        let mem = mem::Mem::new(ram);
        let mut c = Box::new(Cpu {
            xmm: [[0; 4]; 8],
            r: [0; 8],
            eip: 0,
            eflags: 0x202,
            fres: 1,
            faux: 0x100,
            seg_base: [0; 6],
            seg: [0x10, 0x08, 0x10, 0x10, 0x20, 0, 0, 0],
            budget: 0,
            fault: 0,
            fault_addr: 0,
            fault_err: 0,
            fm: [0; 8],
            fe: [0; 8],
            fd: [0.0; 8],
            fdbl: 0,
            fvalid: 0,
            ftop: 0,
            fcw: 0x27F,
            fsw: 0,
            mxcsr: 0x1F80,
            cr: [0x8001_0031, 0, 0, 0, 0x600],
            tmp: [0; 4],
            rd: std::ptr::null(),
            wr: std::ptr::null(),
            fast: std::ptr::null(),
            helpers: [0; N_HELPERS],
            tsc: 0,
            budget0: 0,
            hle: 0,
            mem,
            cpuid_xbox: true,
        });
        c.rd = c.mem.rd.as_ptr();
        c.wr = c.mem.wr.as_ptr();
        c
    }

    /// EFLAGS complet.
    pub fn flags(&self) -> u32 {
        (self.eflags & !ARITH) | self.arith() | 2
    }
    pub fn arith(&self) -> u32 {
        let (r, a) = (self.fres, self.faux);
        let mut f = a >> 31;
        f |= (((r ^ (a >> 8)) as u8).count_ones() & 1 ^ 1) << 2;
        f |= (a & 8) << 1;
        f |= ((r == 0) as u32) << 6;
        f |= ((r >> 31) ^ (a & 1)) << 7;
        f |= ((a ^ (a << 1)) >> 31) << 11;
        f
    }
    pub fn cf(&self) -> u32 {
        self.faux >> 31
    }
    pub fn set_arith(&mut self, f: u32) {
        let (r, a) = encode_flags(f);
        self.fres = r;
        self.faux = a;
    }
    /// EFLAGS complet (bits réservés tenus).
    pub fn set_flags(&mut self, f: u32) {
        self.set_arith(f);
        self.eflags = f & 0x003F_7700 & !ARITH | 2;
    }
    /// Instructions comptées (pour RDTSC) : celles des tranches finies et de la tranche en cours.
    pub fn cycles(&self) -> u64 {
        self.tsc.wrapping_add((self.budget0.wrapping_sub(self.budget)) as i64 as u64)
    }
    pub fn raise<T>(&mut self, vector: u32) -> R<T> {
        Err(Stop::Fault(vector))
    }
}

/// Forme paresseuse des six drapeaux de `f`.
pub fn encode_flags(f: u32) -> (u32, u32) {
    // Résultat 0 (ZF, parité paire) ou 1 (parité impaire), corrigé par les bits de différence.
    let res = if f & ZF != 0 { 0 } else { 1 };
    let mut aux = (f & CF) << 31;
    aux |= ((f & CF) ^ ((f >> 11) & 1)) << 30;
    aux |= (f & AF) >> 1;
    aux |= (f & SF) >> 7;
    let even = res == 0;
    if even != (f & PF != 0) {
        aux |= 0x100;
    }
    (res, aux)
}

/// Positions dans l'état, pour le code traduit.
pub mod offsets {
    use super::Cpu;
    use std::mem::offset_of;
    pub const XMM: i32 = offset_of!(Cpu, xmm) as i32;
    pub const R: i32 = offset_of!(Cpu, r) as i32;
    pub const EIP: i32 = offset_of!(Cpu, eip) as i32;
    pub const EFLAGS: i32 = offset_of!(Cpu, eflags) as i32;
    pub const FRES: i32 = offset_of!(Cpu, fres) as i32;
    pub const FAUX: i32 = offset_of!(Cpu, faux) as i32;
    pub const SEG_BASE: i32 = offset_of!(Cpu, seg_base) as i32;
    pub const SEG: i32 = offset_of!(Cpu, seg) as i32;
    pub const BUDGET: i32 = offset_of!(Cpu, budget) as i32;
    pub const FAULT: i32 = offset_of!(Cpu, fault) as i32;
    pub const FM: i32 = offset_of!(Cpu, fm) as i32;
    pub const FE: i32 = offset_of!(Cpu, fe) as i32;
    pub const FD: i32 = offset_of!(Cpu, fd) as i32;
    pub const FDBL: i32 = offset_of!(Cpu, fdbl) as i32;
    pub const FVALID: i32 = offset_of!(Cpu, fvalid) as i32;
    pub const FTOP: i32 = offset_of!(Cpu, ftop) as i32;
    pub const FCW: i32 = offset_of!(Cpu, fcw) as i32;
    pub const FSW: i32 = offset_of!(Cpu, fsw) as i32;
    pub const MXCSR: i32 = offset_of!(Cpu, mxcsr) as i32;
    pub const TMP: i32 = offset_of!(Cpu, tmp) as i32;
    pub const RD: i32 = offset_of!(Cpu, rd) as i32;
    pub const WR: i32 = offset_of!(Cpu, wr) as i32;
    pub const FAST: i32 = offset_of!(Cpu, fast) as i32;
    pub const HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
}
