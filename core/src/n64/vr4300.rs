//! Processeur principal de la Nintendo 64 : NEC VR4300 (MIPS III, 64 bits, FPU, TLB de 32 entrées).
//!
//! État lu et écrit par le code recompilé (recomp.rs), traduction d'adresses (segments, TLB),
//! exceptions, et interpréteur de référence qui ne sert qu'aux essais : le recompilateur est comparé à
//! lui bloc par bloc. Mode 32 bits des jeux : adresses virtuelles sur 32 bits, registres sur 64 bits.

/// Accès au bus physique.
pub trait Bus {
    fn read8(&mut self, a: u32) -> u8;
    fn read16(&mut self, a: u32) -> u16;
    fn read32(&mut self, a: u32) -> u32;
    fn read64(&mut self, a: u32) -> u64 {
        ((self.read32(a) as u64) << 32) | self.read32(a.wrapping_add(4)) as u64
    }
    fn write8(&mut self, a: u32, v: u8);
    fn write16(&mut self, a: u32, v: u16);
    fn write32(&mut self, a: u32, v: u32);
    fn write64(&mut self, a: u32, v: u64) {
        self.write32(a, (v >> 32) as u32);
        self.write32(a.wrapping_add(4), v as u32);
    }
}

// Registres du coprocesseur 0.
pub const C0_INDEX: usize = 0;
pub const C0_RANDOM: usize = 1;
pub const C0_ENTRYLO0: usize = 2;
pub const C0_ENTRYLO1: usize = 3;
pub const C0_CONTEXT: usize = 4;
pub const C0_PAGEMASK: usize = 5;
pub const C0_WIRED: usize = 6;
pub const C0_BADVADDR: usize = 8;
pub const C0_COUNT: usize = 9;
pub const C0_ENTRYHI: usize = 10;
pub const C0_COMPARE: usize = 11;
pub const C0_STATUS: usize = 12;
pub const C0_CAUSE: usize = 13;
pub const C0_EPC: usize = 14;
pub const C0_PRID: usize = 15;
pub const C0_CONFIG: usize = 16;
pub const C0_LLADDR: usize = 17;
pub const C0_XCONTEXT: usize = 20;
pub const C0_ERROREPC: usize = 30;

// Codes d'exception.
pub const EXC_INT: u32 = 0;
pub const EXC_MOD: u32 = 1;
pub const EXC_TLBL: u32 = 2;
pub const EXC_TLBS: u32 = 3;
pub const EXC_ADEL: u32 = 4;
pub const EXC_ADES: u32 = 5;
pub const EXC_SYS: u32 = 8;
pub const EXC_BP: u32 = 9;
pub const EXC_RI: u32 = 10;
pub const EXC_CPU: u32 = 11;
pub const EXC_OV: u32 = 12;
pub const EXC_TR: u32 = 13;
pub const EXC_FPE: u32 = 15;

const ST_IE: u64 = 1;
const ST_EXL: u64 = 2;
const ST_ERL: u64 = 4;
const ST_BEV: u64 = 1 << 22;
const ST_FR: u64 = 1 << 26;
const ST_CU1: u64 = 1 << 29;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct TlbEntry {
    pub mask: u32,
    pub hi: u32,
    pub lo0: u32,
    pub lo1: u32,
}

/// État du processeur (positions dans `offsets` pour le code recompilé).
#[repr(C)]
#[derive(Clone)]
pub struct Vr4300 {
    pub gpr: [u64; 32],
    pub hi: u64,
    pub lo: u64,
    /// Instruction courante, et la suivante (différente après un saut : créneau de retard).
    pub pc: u64,
    pub next_pc: u64,
    pub fpr: [u64; 32],
    pub fcr31: u32,
    /// L'instruction en `pc` est dans le créneau de retard d'un saut.
    pub delay_slot: u8,
    pub ll_bit: u8,
    pub cop0: [u64; 32],
    pub tlb: [TlbEntry; 32],
    /// Changé à chaque écriture du TLB ou de l'ASID : les blocs trouvés par le TLB et gardés dans la table
    /// rapide sont alors recherchés à nouveau.
    pub tlb_gen: u32,
    /// Cycles exécutés (horloge du processeur).
    pub cycles: u64,
    /// Fonctions du runtime appelées par le code recompilé.
    pub helpers: [usize; 32],
    /// Une exception vient d'être prise (le PC a déjà été changé) ; lu par le code recompilé après chaque
    /// appel du runtime qui peut en lever une.
    pub fault: u8,
    /// Accès directs du code recompilé : adresse de la RDRAM (0 : désactivés) et des repères de pages de
    /// code, mises à jour avant chaque bloc.
    pub rdram_ptr: usize,
    pub code_pages_ptr: usize,
    /// Interpréteur : une exception vient d'être prise.
    exception: bool,
}

impl Default for Vr4300 {
    fn default() -> Self {
        Vr4300 {
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            pc: 0,
            next_pc: 4,
            fpr: [0; 32],
            fcr31: 0,
            delay_slot: 0,
            ll_bit: 0,
            cop0: [0; 32],
            tlb: [TlbEntry::default(); 32],
            tlb_gen: 0,
            cycles: 0,
            helpers: [0; 32],
            fault: 0,
            rdram_ptr: 0,
            code_pages_ptr: 0,
            exception: false,
        }
    }
}

pub mod offsets {
    use super::Vr4300;
    use std::mem::offset_of;
    pub const GPR: i32 = offset_of!(Vr4300, gpr) as i32;
    pub const HI: i32 = offset_of!(Vr4300, hi) as i32;
    pub const LO: i32 = offset_of!(Vr4300, lo) as i32;
    pub const PC: i32 = offset_of!(Vr4300, pc) as i32;
    pub const NEXT_PC: i32 = offset_of!(Vr4300, next_pc) as i32;
    pub const FPR: i32 = offset_of!(Vr4300, fpr) as i32;
    pub const FCR31: i32 = offset_of!(Vr4300, fcr31) as i32;
    pub const DELAY_SLOT: i32 = offset_of!(Vr4300, delay_slot) as i32;
    pub const LL_BIT: i32 = offset_of!(Vr4300, ll_bit) as i32;
    pub const COP0: i32 = offset_of!(Vr4300, cop0) as i32;
    pub const HELPERS: i32 = offset_of!(Vr4300, helpers) as i32;
    pub const FAULT: i32 = offset_of!(Vr4300, fault) as i32;
    pub const RDRAM_PTR: i32 = offset_of!(Vr4300, rdram_ptr) as i32;
    pub const CODE_PAGES_PTR: i32 = offset_of!(Vr4300, code_pages_ptr) as i32;
}

#[inline]
fn sext32(v: u32) -> u64 {
    v as i32 as i64 as u64
}
#[inline]
fn sext16(v: u32) -> u64 {
    v as u16 as i16 as i64 as u64
}

/// Arrondi entier selon le mode du registre FCR31 (0 au plus proche, 1 vers zéro, 2 vers +∞, 3 vers −∞).
pub fn round_mode(v: f64, mode: u32) -> f64 {
    match mode & 3 {
        0 => {
            let r = v.round();
            // Au plus proche, à égalité vers le pair.
            if (v - v.trunc()).abs() == 0.5 {
                2.0 * (v / 2.0).round()
            } else {
                r
            }
        }
        1 => v.trunc(),
        2 => v.ceil(),
        _ => v.floor(),
    }
}

impl Vr4300 {
    pub fn new() -> Vr4300 {
        let mut c = Vr4300::default();
        c.cop0[C0_STATUS] = 0x3400_0000;
        c.cop0[C0_CONFIG] = 0x0006_E463;
        c.cop0[C0_PRID] = 0x0B22;
        c.cop0[C0_RANDOM] = 31;
        c
    }

    pub fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
        self.next_pc = pc.wrapping_add(4);
        self.delay_slot = 0;
    }

    // --- Traduction d'adresses ---

    /// Adresse physique de `va` ; None si le TLB ne la couvre pas (exception à lever par l'appelant).
    pub fn translate_quiet(&self, va: u32, write: bool) -> Result<u32, u32> {
        match va >> 29 {
            4 | 5 => Ok(va & 0x1FFF_FFFF),
            _ => self.tlb_lookup(va, write),
        }
    }

    /// Recherche dans le TLB : Ok(adresse physique) ou Err(code d'exception).
    fn tlb_lookup(&self, va: u32, write: bool) -> Result<u32, u32> {
        let asid = (self.cop0[C0_ENTRYHI] & 0xFF) as u32;
        for e in &self.tlb {
            let mask = (e.mask | 0x1FFF) & 0x01FF_FFFF;
            let vpn = e.hi & !mask & 0xFFFF_E000;
            if (va & !mask) != (vpn & !mask) {
                continue;
            }
            let global = e.lo0 & e.lo1 & 1 != 0;
            if !global && (e.hi & 0xFF) != asid {
                continue;
            }
            let odd = va & ((mask + 1) >> 1) != 0;
            let lo = if odd { e.lo1 } else { e.lo0 };
            if lo & 2 == 0 {
                return Err(if write { EXC_TLBS } else { EXC_TLBL } | 0x100);
            }
            if write && lo & 4 == 0 {
                return Err(EXC_MOD);
            }
            let pfn = (lo >> 6) & 0x00FF_FFFF;
            let off_mask = (mask + 1) / 2 - 1;
            return Ok(((pfn << 12) & !off_mask) | (va & off_mask));
        }
        // Pas d'entrée : exception de remplissage (vecteur dédié).
        Err(if write { EXC_TLBS } else { EXC_TLBL })
    }

    /// Exception `code` ; `bad` : adresse fautive (exceptions d'adresse et de TLB).
    pub fn exception(&mut self, code: u32, bad: Option<u32>) {
        if code & 0xFF != EXC_INT && debug_flag("N64_TRACE_EXC") {
            eprintln!("exception {} à {:08X} (adresse {:08X?}, créneau {})", code & 0xFF, self.pc as u32, bad, self.delay_slot);
        }
        // Bit 8 (interne) : entrée invalide plutôt qu'absente (vecteur général).
        let refill_missing = matches!(code, EXC_TLBL | EXC_TLBS) && bad.is_some();
        let code_only = code & 0xFF;
        let status = self.cop0[C0_STATUS];
        let cur = self.pc;
        let in_delay = self.delay_slot != 0;
        if status & ST_EXL == 0 {
            self.cop0[C0_EPC] = if in_delay { cur.wrapping_sub(4) } else { cur };
            self.cop0[C0_CAUSE] = (self.cop0[C0_CAUSE] & !0x8000_0000) | if in_delay { 0x8000_0000 } else { 0 };
        }
        self.cop0[C0_CAUSE] = (self.cop0[C0_CAUSE] & !0x7C) | ((code_only as u64) << 2);
        if let Some(a) = bad {
            self.cop0[C0_BADVADDR] = sext32(a);
            let vpn2 = (a >> 13) as u64;
            self.cop0[C0_CONTEXT] = (self.cop0[C0_CONTEXT] & !0x007F_FFF0) | ((vpn2 << 4) & 0x007F_FFF0);
            self.cop0[C0_ENTRYHI] = (self.cop0[C0_ENTRYHI] & 0xFF) | sext32(a & 0xFFFF_E000);
        }
        let base: u64 = if status & ST_BEV != 0 { 0xFFFF_FFFF_BFC0_0200 } else { 0xFFFF_FFFF_8000_0000 };
        let offset = if refill_missing && status & ST_EXL == 0 && code & 0x100 == 0 { 0 } else { 0x180 };
        self.cop0[C0_STATUS] |= ST_EXL;
        self.set_pc(base.wrapping_add(offset));
        self.exception = true;
    }

    /// Interruption en attente et permise : la prendre (vrai si prise).
    pub fn check_interrupts(&mut self) -> bool {
        let st = self.cop0[C0_STATUS];
        if st & ST_IE == 0 || st & (ST_EXL | ST_ERL) != 0 {
            return false;
        }
        if (self.cop0[C0_CAUSE] & st & 0xFF00) == 0 {
            return false;
        }
        self.exception(EXC_INT, None);
        self.exception = false;
        true
    }

    /// Ligne d'interruption 2 (MI) ; 7 : minuterie (Count = Compare).
    pub fn set_ip(&mut self, line: u32, on: bool) {
        let bit = 1u64 << (8 + line);
        if on {
            self.cop0[C0_CAUSE] |= bit;
        } else {
            self.cop0[C0_CAUSE] &= !bit;
        }
    }

    /// Le temps avance de `cycles` : Count compte à la moitié de l'horloge ; Compare atteint → IP7.
    pub fn tick(&mut self, cycles: u32) {
        let old = self.cycles;
        self.cycles += cycles as u64;
        let ticks = (self.cycles >> 1) - (old >> 1);
        if ticks == 0 {
            return;
        }
        let count = self.cop0[C0_COUNT] as u32;
        let compare = self.cop0[C0_COMPARE] as u32;
        let new = count.wrapping_add(ticks as u32);
        if compare.wrapping_sub(count).wrapping_sub(1) < ticks as u32 {
            self.set_ip(7, true);
        }
        self.cop0[C0_COUNT] = new as u64;
    }

    // --- Coprocesseur 0 ---

    pub fn mtc0(&mut self, r: usize, v: u64) {
        match r {
            C0_COUNT => self.cop0[r] = v & 0xFFFF_FFFF,
            C0_COMPARE => {
                self.cop0[r] = v & 0xFFFF_FFFF;
                self.set_ip(7, false);
                if debug_flag("N64_TRACE_TIMER") {
                    eprintln!("Compare ← {:08X} (Count {:08X})", v as u32, self.cop0[C0_COUNT] as u32);
                }
            }
            C0_CAUSE => self.cop0[r] = (self.cop0[r] & !0x300) | (v & 0x300),
            C0_RANDOM | C0_PRID | C0_BADVADDR => {}
            C0_WIRED => {
                self.cop0[r] = v & 0x3F;
                self.cop0[C0_RANDOM] = 31;
            }
            C0_INDEX => self.cop0[r] = (self.cop0[r] & 0x8000_0000) | (v & 0x3F),
            C0_ENTRYLO0 | C0_ENTRYLO1 => self.cop0[r] = v & 0x3FFF_FFFF,
            C0_PAGEMASK => self.cop0[r] = v & 0x01FF_E000,
            C0_ENTRYHI => {
                self.cop0[r] = v & 0xFFFF_FFFF_FFFF_E0FF;
                self.tlb_gen = self.tlb_gen.wrapping_add(1);
            }
            _ => self.cop0[r] = v,
        }
    }

    pub fn mfc0(&self, r: usize) -> u64 {
        match r {
            C0_RANDOM => {
                let wired = self.cop0[C0_WIRED] & 31;
                let span = 32 - wired;
                31 - ((self.cycles >> 1) % span.max(1))
            }
            _ => self.cop0[r],
        }
    }

    pub fn tlb_write(&mut self, i: usize) {
        let i = i & 31;
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
        self.tlb[i] = TlbEntry {
            mask: self.cop0[C0_PAGEMASK] as u32,
            hi: self.cop0[C0_ENTRYHI] as u32 & !(self.cop0[C0_PAGEMASK] as u32),
            lo0: self.cop0[C0_ENTRYLO0] as u32 & !1 | (self.cop0[C0_ENTRYLO0] as u32 & self.cop0[C0_ENTRYLO1] as u32 & 1),
            lo1: self.cop0[C0_ENTRYLO1] as u32 & !1 | (self.cop0[C0_ENTRYLO0] as u32 & self.cop0[C0_ENTRYLO1] as u32 & 1),
        };
    }

    pub fn tlb_read(&mut self) {
        let e = self.tlb[(self.cop0[C0_INDEX] & 31) as usize];
        self.cop0[C0_PAGEMASK] = e.mask as u64;
        self.cop0[C0_ENTRYHI] = sext32(e.hi);
        self.cop0[C0_ENTRYLO0] = e.lo0 as u64;
        self.cop0[C0_ENTRYLO1] = e.lo1 as u64;
    }

    pub fn tlb_probe(&mut self) {
        let hi = self.cop0[C0_ENTRYHI] as u32;
        let found = self.tlb.iter().position(|e| {
            let mask = (e.mask | 0x1FFF) & 0x01FF_FFFF;
            (e.hi & !mask) == (hi & !mask) && (e.lo0 & e.lo1 & 1 != 0 || (e.hi & 0xFF) == (hi & 0xFF))
        });
        self.cop0[C0_INDEX] = match found {
            Some(i) => i as u64,
            None => 0x8000_0000,
        };
    }

    pub fn eret(&mut self) {
        let st = self.cop0[C0_STATUS];
        if st & ST_ERL != 0 {
            self.set_pc(self.cop0[C0_ERROREPC]);
            self.cop0[C0_STATUS] &= !ST_ERL;
        } else {
            self.set_pc(self.cop0[C0_EPC]);
            self.cop0[C0_STATUS] &= !ST_EXL;
        }
        self.ll_bit = 0;
    }

    // --- FPU ---

    pub fn fr(&self) -> bool {
        self.cop0[C0_STATUS] & ST_FR != 0
    }
    pub fn fpu_usable(&self) -> bool {
        self.cop0[C0_STATUS] & ST_CU1 != 0
    }
    pub fn get_s(&self, n: usize) -> u32 {
        if self.fr() || n & 1 == 0 {
            self.fpr[n] as u32
        } else {
            (self.fpr[n & !1] >> 32) as u32
        }
    }
    pub fn set_s(&mut self, n: usize, v: u32) {
        if self.fr() || n & 1 == 0 {
            self.fpr[n] = (self.fpr[n] & 0xFFFF_FFFF_0000_0000) | v as u64;
        } else {
            let i = n & !1;
            self.fpr[i] = (self.fpr[i] & 0xFFFF_FFFF) | ((v as u64) << 32);
        }
    }
    pub fn get_d(&self, n: usize) -> u64 {
        if self.fr() {
            self.fpr[n]
        } else {
            self.fpr[n & !1]
        }
    }
    pub fn set_d(&mut self, n: usize, v: u64) {
        if self.fr() {
            self.fpr[n] = v;
        } else {
            self.fpr[n & !1] = v;
        }
    }

    /// Opération de la FPU (fonction `func`, format `fmt` : 16 S, 17 D, 20 W, 21 L). Partagée avec le
    /// recompilateur.
    pub fn cop1_arith(&mut self, fmt: u32, func: u32, fs: usize, ft: usize, fd: usize) {
        let mode = self.fcr31 & 3;
        let read = |c: &Self, n: usize| -> f64 {
            match fmt {
                16 => f32::from_bits(c.get_s(n)) as f64,
                17 => f64::from_bits(c.get_d(n)),
                20 => c.get_s(n) as i32 as f64,
                _ => c.get_d(n) as i64 as f64,
            }
        };
        let write_fmt = |c: &mut Self, n: usize, v: f64, f: u32| match f {
            16 => c.set_s(n, (v as f32).to_bits()),
            17 => c.set_d(n, v.to_bits()),
            20 => c.set_s(n, v as i64 as i32 as u32),
            _ => c.set_d(n, v as i64 as u64),
        };
        match func {
            0..=3 => {
                // En simple précision, le calcul se fait en f32 (arrondi identique à la console).
                if fmt == 16 {
                    let (a, b) = (f32::from_bits(self.get_s(fs)), f32::from_bits(self.get_s(ft)));
                    let r = match func {
                        0 => a + b,
                        1 => a - b,
                        2 => a * b,
                        _ => a / b,
                    };
                    self.set_s(fd, r.to_bits());
                } else {
                    let (a, b) = (f64::from_bits(self.get_d(fs)), f64::from_bits(self.get_d(ft)));
                    let r = match func {
                        0 => a + b,
                        1 => a - b,
                        2 => a * b,
                        _ => a / b,
                    };
                    self.set_d(fd, r.to_bits());
                }
            }
            4 => {
                if fmt == 16 {
                    let r = f32::from_bits(self.get_s(fs)).sqrt();
                    self.set_s(fd, r.to_bits());
                } else {
                    let r = f64::from_bits(self.get_d(fs)).sqrt();
                    self.set_d(fd, r.to_bits());
                }
            }
            5 | 7 => {
                if fmt == 16 {
                    let v = f32::from_bits(self.get_s(fs));
                    let r = if func == 5 { v.abs() } else { -v };
                    self.set_s(fd, r.to_bits());
                } else {
                    let v = f64::from_bits(self.get_d(fs));
                    let r = if func == 5 { v.abs() } else { -v };
                    self.set_d(fd, r.to_bits());
                }
            }
            6 => {
                if fmt == 16 {
                    let v = self.get_s(fs);
                    self.set_s(fd, v);
                } else {
                    let v = self.get_d(fs);
                    self.set_d(fd, v);
                }
            }
            8..=15 => {
                // ROUND, TRUNC, CEIL, FLOOR vers L (8-11) ou W (12-15).
                let v = read(self, fs);
                let m = [0, 1, 2, 3][(func & 3) as usize];
                let r = round_mode(v, m);
                if func < 12 {
                    self.set_d(fd, r as i64 as u64);
                } else {
                    self.set_s(fd, r as i64 as i32 as u32);
                }
            }
            32 => {
                let v = if fmt == 17 { f64::from_bits(self.get_d(fs)) } else { read(self, fs) };
                let v = if fmt == 20 || fmt == 21 { v } else { v };
                write_fmt(self, fd, v, 16);
            }
            33 => {
                let v = read(self, fs);
                write_fmt(self, fd, v, 17);
            }
            36 | 37 => {
                let v = round_mode(read(self, fs), mode);
                write_fmt(self, fd, v, if func == 36 { 20 } else { 21 });
            }
            48..=63 => {
                let (a, b) = (read(self, fs), read(self, ft));
                let cond = func & 15;
                let unordered = a.is_nan() || b.is_nan();
                let c = (cond & 4 != 0 && a < b) || (cond & 2 != 0 && a == b) || (cond & 1 != 0 && unordered);
                self.fcr31 = (self.fcr31 & !(1 << 23)) | ((c as u32) << 23);
            }
            _ => {}
        }
    }

    // --- Interpréteur de référence ---

    fn vaddr(&self, base: usize, imm: u32) -> u32 {
        (self.gpr[base].wrapping_add(sext16(imm))) as u32
    }

    /// Adresse physique d'un accès de données ; lève l'exception si besoin.
    fn data_addr(&mut self, va: u32, size: u32, write: bool) -> Option<u32> {
        if va & (size - 1) != 0 {
            self.exception(if write { EXC_ADES } else { EXC_ADEL }, Some(va));
            return None;
        }
        match self.translate_quiet(va, write) {
            Ok(p) => Some(p),
            Err(code) => {
                self.exception(code, Some(va));
                None
            }
        }
    }

    fn set_gpr(&mut self, r: usize, v: u64) {
        if r != 0 {
            self.gpr[r] = v;
        }
    }

    /// Runtime du code recompilé : une instruction sans saut (FPU, COP0, divisions, accès non alignés…),
    /// le PC et le créneau de retard déjà rangés ; vrai si une exception a été prise.
    pub fn exec_runtime<B: Bus>(&mut self, bus: &mut B, op: u32) -> bool {
        self.exception = false;
        let mut t = None;
        let mut skip = false;
        self.exec(bus, op, &mut t, &mut skip);
        self.exception
    }

    /// Runtime du code recompilé : chargement aligné (`kind` : 0 LB, 1 LBU, 2 LH, 3 LHU, 4 LW, 5 LWU, 6 LD).
    pub fn load<B: Bus>(&mut self, bus: &mut B, va: u32, kind: u32) -> Option<u64> {
        self.exception = false;
        let size = [1, 1, 2, 2, 4, 4, 8][kind as usize];
        let p = self.data_addr(va, size, false)?;
        Some(match kind {
            0 => bus.read8(p) as i8 as i64 as u64,
            1 => bus.read8(p) as u64,
            2 => bus.read16(p) as i16 as i64 as u64,
            3 => bus.read16(p) as u64,
            4 => sext32(bus.read32(p)),
            5 => bus.read32(p) as u64,
            _ => bus.read64(p),
        })
    }

    /// Runtime du code recompilé : rangement aligné (`kind` : 0 SB, 1 SH, 2 SW, 3 SD) ; faux si exception.
    pub fn store<B: Bus>(&mut self, bus: &mut B, va: u32, v: u64, kind: u32) -> bool {
        self.exception = false;
        let size = [1, 2, 4, 8][kind as usize];
        let Some(p) = self.data_addr(va, size, true) else { return false };
        match kind {
            0 => bus.write8(p, v as u8),
            1 => bus.write16(p, v as u16),
            2 => bus.write32(p, v as u32),
            _ => bus.write64(p, v),
        }
        true
    }

    /// Une instruction ; rend ses cycles.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        self.exception = false;
        let pc = self.pc as u32;
        let fetch = if pc & 3 != 0 {
            self.exception(EXC_ADEL, Some(pc));
            None
        } else {
            match self.translate_quiet(pc, false) {
                Ok(p) => Some(bus.read32(p)),
                Err(code) => {
                    self.exception(code, Some(pc));
                    None
                }
            }
        };
        let Some(op) = fetch else { return 1 };
        let mut target: Option<u64> = None;
        let mut skip_delay = false;
        self.exec(bus, op, &mut target, &mut skip_delay);
        if self.exception {
            return 1;
        }
        let nxt = self.next_pc;
        if skip_delay {
            self.pc = nxt.wrapping_add(4);
            self.next_pc = self.pc.wrapping_add(4);
            self.delay_slot = 0;
        } else {
            self.pc = nxt;
            match target {
                Some(t) => {
                    self.next_pc = t;
                    self.delay_slot = 1;
                }
                None => {
                    self.next_pc = nxt.wrapping_add(4);
                    self.delay_slot = 0;
                }
            }
        }
        1
    }

    fn exec<B: Bus>(&mut self, bus: &mut B, op: u32, target: &mut Option<u64>, skip: &mut bool) {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = sext16(imm);
        let pc = self.pc;
        let link = pc.wrapping_add(8);
        let branch_target = pc.wrapping_add(4).wrapping_add(simm << 2);
        let (s, t) = (self.gpr[rs], self.gpr[rt]);
        match op >> 26 {
            0 => match op & 63 {
                0 => self.set_gpr(rd, sext32((t as u32) << sa)),
                2 => self.set_gpr(rd, sext32((t as u32) >> sa)),
                3 => self.set_gpr(rd, sext32(((t as i32) >> sa) as u32)),
                4 => self.set_gpr(rd, sext32((t as u32) << (s & 31))),
                6 => self.set_gpr(rd, sext32((t as u32) >> (s & 31))),
                7 => self.set_gpr(rd, sext32(((t as i32) >> (s & 31)) as u32)),
                8 => *target = Some(s),
                9 => {
                    *target = Some(s);
                    self.set_gpr(rd, link);
                }
                12 => self.exception(EXC_SYS, None),
                13 => self.exception(EXC_BP, None),
                15 => {}
                16 => self.set_gpr(rd, self.hi),
                17 => self.hi = s,
                18 => self.set_gpr(rd, self.lo),
                19 => self.lo = s,
                20 => self.set_gpr(rd, t << (s & 63)),
                22 => self.set_gpr(rd, t >> (s & 63)),
                23 => self.set_gpr(rd, ((t as i64) >> (s & 63)) as u64),
                24 => {
                    let r = (s as i32 as i64) * (t as i32 as i64);
                    self.lo = sext32(r as u32);
                    self.hi = sext32((r >> 32) as u32);
                }
                25 => {
                    let r = (s as u32 as u64) * (t as u32 as u64);
                    self.lo = sext32(r as u32);
                    self.hi = sext32((r >> 32) as u32);
                }
                26 => {
                    let (a, b) = (s as i32, t as i32);
                    if b == 0 {
                        self.lo = if a < 0 { 1 } else { u64::MAX };
                        self.hi = sext32(a as u32);
                    } else {
                        self.lo = sext32(a.wrapping_div(b) as u32);
                        self.hi = sext32(a.wrapping_rem(b) as u32);
                    }
                }
                27 => {
                    let (a, b) = (s as u32, t as u32);
                    if b == 0 {
                        self.lo = u64::MAX;
                        self.hi = sext32(a);
                    } else {
                        self.lo = sext32(a / b);
                        self.hi = sext32(a % b);
                    }
                }
                28 => {
                    let r = (s as i64 as i128) * (t as i64 as i128);
                    self.lo = r as u64;
                    self.hi = (r >> 64) as u64;
                }
                29 => {
                    let r = (s as u128) * (t as u128);
                    self.lo = r as u64;
                    self.hi = (r >> 64) as u64;
                }
                30 => {
                    let (a, b) = (s as i64, t as i64);
                    if b == 0 {
                        self.lo = if a < 0 { 1 } else { u64::MAX };
                        self.hi = a as u64;
                    } else {
                        self.lo = a.wrapping_div(b) as u64;
                        self.hi = a.wrapping_rem(b) as u64;
                    }
                }
                31 => {
                    if t == 0 {
                        self.lo = u64::MAX;
                        self.hi = s;
                    } else {
                        self.lo = s / t;
                        self.hi = s % t;
                    }
                }
                32 => match (s as i32).checked_add(t as i32) {
                    Some(r) => self.set_gpr(rd, sext32(r as u32)),
                    None => self.exception(EXC_OV, None),
                },
                33 => self.set_gpr(rd, sext32((s as u32).wrapping_add(t as u32))),
                34 => match (s as i32).checked_sub(t as i32) {
                    Some(r) => self.set_gpr(rd, sext32(r as u32)),
                    None => self.exception(EXC_OV, None),
                },
                35 => self.set_gpr(rd, sext32((s as u32).wrapping_sub(t as u32))),
                36 => self.set_gpr(rd, s & t),
                37 => self.set_gpr(rd, s | t),
                38 => self.set_gpr(rd, s ^ t),
                39 => self.set_gpr(rd, !(s | t)),
                42 => self.set_gpr(rd, ((s as i64) < (t as i64)) as u64),
                43 => self.set_gpr(rd, (s < t) as u64),
                44 => match (s as i64).checked_add(t as i64) {
                    Some(r) => self.set_gpr(rd, r as u64),
                    None => self.exception(EXC_OV, None),
                },
                45 => self.set_gpr(rd, s.wrapping_add(t)),
                46 => match (s as i64).checked_sub(t as i64) {
                    Some(r) => self.set_gpr(rd, r as u64),
                    None => self.exception(EXC_OV, None),
                },
                47 => self.set_gpr(rd, s.wrapping_sub(t)),
                48..=54 => {
                    let trap = match op & 63 {
                        48 => (s as i64) >= (t as i64),
                        49 => s >= t,
                        50 => (s as i64) < (t as i64),
                        51 => s < t,
                        52 => s == t,
                        _ => s != t,
                    };
                    if trap {
                        self.exception(EXC_TR, None);
                    }
                }
                56 => self.set_gpr(rd, t << sa),
                58 => self.set_gpr(rd, t >> sa),
                59 => self.set_gpr(rd, ((t as i64) >> sa) as u64),
                60 => self.set_gpr(rd, t << (sa + 32)),
                62 => self.set_gpr(rd, t >> (sa + 32)),
                63 => self.set_gpr(rd, ((t as i64) >> (sa + 32)) as u64),
                _ => self.exception(EXC_RI, None),
            },
            1 => {
                let si = s as i64;
                let (cond, likely, linked) = match rt {
                    0 => (si < 0, false, false),
                    1 => (si >= 0, false, false),
                    2 => (si < 0, true, false),
                    3 => (si >= 0, true, false),
                    16 => (si < 0, false, true),
                    17 => (si >= 0, false, true),
                    18 => (si < 0, true, true),
                    19 => (si >= 0, true, true),
                    8..=14 => {
                        let trap = match rt {
                            8 => si >= simm as i64,
                            9 => s >= simm,
                            10 => si < simm as i64,
                            11 => s < simm,
                            12 => s == simm,
                            _ => s != simm,
                        };
                        if trap {
                            self.exception(EXC_TR, None);
                        }
                        return;
                    }
                    _ => {
                        self.exception(EXC_RI, None);
                        return;
                    }
                };
                if linked {
                    self.set_gpr(31, link);
                }
                self.branch(cond, likely, branch_target, target, skip);
            }
            2 | 3 => {
                let t = (pc.wrapping_add(4) & 0xFFFF_FFFF_F000_0000) | ((op as u64 & 0x03FF_FFFF) << 2);
                if op >> 26 == 3 {
                    self.set_gpr(31, link);
                }
                *target = Some(t);
            }
            4 => self.branch(s == t, false, branch_target, target, skip),
            5 => self.branch(s != t, false, branch_target, target, skip),
            6 => self.branch((s as i64) <= 0, false, branch_target, target, skip),
            7 => self.branch((s as i64) > 0, false, branch_target, target, skip),
            20 => self.branch(s == t, true, branch_target, target, skip),
            21 => self.branch(s != t, true, branch_target, target, skip),
            22 => self.branch((s as i64) <= 0, true, branch_target, target, skip),
            23 => self.branch((s as i64) > 0, true, branch_target, target, skip),
            8 => match (s as i32).checked_add(simm as i32) {
                Some(r) => self.set_gpr(rt, sext32(r as u32)),
                None => self.exception(EXC_OV, None),
            },
            9 => self.set_gpr(rt, sext32((s as u32).wrapping_add(simm as u32))),
            10 => self.set_gpr(rt, ((s as i64) < simm as i64) as u64),
            11 => self.set_gpr(rt, (s < simm) as u64),
            12 => self.set_gpr(rt, s & imm as u64),
            13 => self.set_gpr(rt, s | imm as u64),
            14 => self.set_gpr(rt, s ^ imm as u64),
            15 => self.set_gpr(rt, sext32(imm << 16)),
            16 => self.cop0_op(op, rt, rd),
            17 => self.cop1_op(op, rt, rd, branch_target, target, skip),
            18 | 19 => self.exception(EXC_CPU, None),
            24 => match (s as i64).checked_add(simm as i64) {
                Some(r) => self.set_gpr(rt, r as u64),
                None => self.exception(EXC_OV, None),
            },
            25 => self.set_gpr(rt, s.wrapping_add(simm)),
            26 | 27 => {
                // LDL, LDR
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va & !7, 8, false) else { return };
                let d = bus.read64(p);
                let sh = (va & 7) * 8;
                let v = if op >> 26 == 26 {
                    if sh == 0 {
                        d
                    } else {
                        (t & ((1u64 << sh) - 1)) | (d << sh)
                    }
                } else {
                    let sh = 56 - sh;
                    if sh == 0 {
                        d
                    } else {
                        (t & !(u64::MAX >> sh)) | (d >> sh)
                    }
                };
                self.set_gpr(rt, v);
            }
            32 | 36 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 1, false) else { return };
                let b = bus.read8(p);
                self.set_gpr(rt, if op >> 26 == 32 { b as i8 as i64 as u64 } else { b as u64 });
            }
            33 | 37 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 2, false) else { return };
                let h = bus.read16(p);
                self.set_gpr(rt, if op >> 26 == 33 { h as i16 as i64 as u64 } else { h as u64 });
            }
            35 | 39 | 48 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 4, false) else { return };
                let w = bus.read32(p);
                self.set_gpr(rt, if op >> 26 == 39 { w as u64 } else { sext32(w) });
                if op >> 26 == 48 {
                    self.ll_bit = 1;
                    self.cop0[C0_LLADDR] = (p >> 4) as u64;
                }
            }
            34 | 38 => {
                // LWL, LWR
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va & !3, 4, false) else { return };
                let w = bus.read32(p);
                let sh = (va & 3) * 8;
                let old = t as u32;
                let v = if op >> 26 == 34 {
                    if sh == 0 {
                        w
                    } else {
                        (old & ((1u32 << sh) - 1)) | (w << sh)
                    }
                } else {
                    let sh = 24 - sh;
                    if sh == 0 {
                        w
                    } else {
                        (old & !(u32::MAX >> sh)) | (w >> sh)
                    }
                };
                self.set_gpr(rt, sext32(v));
            }
            40 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 1, true) else { return };
                bus.write8(p, t as u8);
            }
            41 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 2, true) else { return };
                bus.write16(p, t as u16);
            }
            43 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 4, true) else { return };
                bus.write32(p, t as u32);
            }
            42 | 46 => {
                // SWL, SWR
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va & !3, 4, true) else { return };
                let w = bus.read32(p);
                let sh = (va & 3) * 8;
                let v = if op >> 26 == 42 {
                    let mask = u32::MAX >> sh;
                    (w & !mask) | ((t as u32) >> sh)
                } else {
                    let sh = 24 - sh;
                    let mask = u32::MAX << sh;
                    (w & !mask) | ((t as u32) << sh)
                };
                bus.write32(p, v);
            }
            44 | 45 => {
                // SDL, SDR
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va & !7, 8, true) else { return };
                let d = bus.read64(p);
                let sh = (va & 7) * 8;
                let v = if op >> 26 == 44 {
                    let mask = u64::MAX >> sh;
                    (d & !mask) | (t >> sh)
                } else {
                    let sh = 56 - sh;
                    let mask = u64::MAX << sh;
                    (d & !mask) | (t << sh)
                };
                bus.write64(p, v);
            }
            47 => {}
            49 | 53 | 57 | 61 => {
                if !self.fpu_usable() {
                    self.cop_unusable(1);
                    return;
                }
                let va = self.vaddr(rs, imm);
                match op >> 26 {
                    49 => {
                        let Some(p) = self.data_addr(va, 4, false) else { return };
                        let w = bus.read32(p);
                        self.set_s(rt, w);
                    }
                    53 => {
                        let Some(p) = self.data_addr(va, 8, false) else { return };
                        let d = bus.read64(p);
                        self.set_d(rt, d);
                    }
                    57 => {
                        let Some(p) = self.data_addr(va, 4, true) else { return };
                        let w = self.get_s(rt);
                        bus.write32(p, w);
                    }
                    _ => {
                        let Some(p) = self.data_addr(va, 8, true) else { return };
                        let d = self.get_d(rt);
                        bus.write64(p, d);
                    }
                }
            }
            52 | 55 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 8, false) else { return };
                let d = bus.read64(p);
                self.set_gpr(rt, d);
                if op >> 26 == 52 {
                    self.ll_bit = 1;
                    self.cop0[C0_LLADDR] = (p >> 4) as u64;
                }
            }
            56 | 60 => {
                // SC, SCD
                let size = if op >> 26 == 56 { 4 } else { 8 };
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, size, true) else { return };
                if self.ll_bit != 0 {
                    if size == 4 {
                        bus.write32(p, t as u32);
                    } else {
                        bus.write64(p, t);
                    }
                }
                self.set_gpr(rt, self.ll_bit as u64);
            }
            63 => {
                let va = self.vaddr(rs, imm);
                let Some(p) = self.data_addr(va, 8, true) else { return };
                bus.write64(p, t);
            }
            _ => self.exception(EXC_RI, None),
        }
    }

    fn branch(&mut self, cond: bool, likely: bool, t: u64, target: &mut Option<u64>, skip: &mut bool) {
        if cond {
            *target = Some(t);
        } else if likely {
            *skip = true;
        } else {
            // Créneau de retard exécuté, puis l'instruction qui suit.
            *target = Some(self.pc.wrapping_add(8));
        }
    }

    fn cop_unusable(&mut self, n: u64) {
        self.exception(EXC_CPU, None);
        self.cop0[C0_CAUSE] = (self.cop0[C0_CAUSE] & !0x3000_0000) | (n << 28);
    }

    fn cop0_op(&mut self, op: u32, rt: usize, rd: usize) {
        match (op >> 21) & 31 {
            0 => {
                let v = sext32(self.mfc0(rd) as u32);
                self.set_gpr(rt, v);
            }
            1 => {
                let v = self.mfc0(rd);
                self.set_gpr(rt, v);
            }
            4 => self.mtc0(rd, sext32(self.gpr[rt] as u32)),
            5 => self.mtc0(rd, self.gpr[rt]),
            16..=31 => match op & 63 {
                1 => self.tlb_read(),
                2 => {
                    let i = self.cop0[C0_INDEX] as usize;
                    self.tlb_write(i);
                }
                6 => {
                    let r = self.mfc0(C0_RANDOM) as usize;
                    self.tlb_write(r);
                }
                8 => self.tlb_probe(),
                24 => {
                    self.eret();
                    // Le saut est fait (pas de créneau de retard) : l'interpréteur ne doit plus avancer.
                    self.exception = true;
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn cop1_op(&mut self, op: u32, rt: usize, rd: usize, bt: u64, target: &mut Option<u64>, skip: &mut bool) {
        if !self.fpu_usable() {
            self.cop_unusable(1);
            return;
        }
        let fs = rd;
        let fmt = (op >> 21) & 31;
        match fmt {
            0 => self.set_gpr(rt, sext32(self.get_s(fs))),
            1 => self.set_gpr(rt, self.get_d(fs)),
            2 => {
                let v = if fs == 31 { self.fcr31 } else if fs == 0 { 0x0A00 } else { 0 };
                self.set_gpr(rt, sext32(v));
            }
            4 => self.set_s(fs, self.gpr[rt] as u32),
            5 => self.set_d(fs, self.gpr[rt]),
            6 => {
                if fs == 31 {
                    self.fcr31 = self.gpr[rt] as u32 & 0x0183_FFFF;
                }
            }
            8 => {
                let c = self.fcr31 & (1 << 23) != 0;
                let (cond, likely) = match rt & 3 {
                    0 => (!c, false),
                    1 => (c, false),
                    2 => (!c, true),
                    _ => (c, true),
                };
                self.branch(cond, likely, bt, target, skip);
            }
            16 | 17 | 20 | 21 => {
                let ft = rt;
                let fd = ((op >> 6) & 31) as usize;
                self.cop1_arith(fmt, op & 63, fs, ft, fd);
            }
            _ => {}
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
