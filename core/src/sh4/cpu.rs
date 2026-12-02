//! État du SH-4, exceptions, pagination, et interpréteur de référence (essais et `--verify`).
//!
//! Entre deux instructions, `fr` est la banque courante des flottants et `r[0..8]` celle des registres
//! (`xf` et `rb` : les autres banques). `fr[2k]` est le mot fort de DR2k.
use std::collections::HashMap;
use super::decode::{decode, Ins, Op, Sys};

pub const SR_MD: u32 = 1 << 30;
pub const SR_RB: u32 = 1 << 29;
pub const SR_BL: u32 = 1 << 28;
pub const SR_FD: u32 = 1 << 15;
/// Bits de SR gardés dans `sr` (S compris ; T, M et Q à part).
const SR_REST: u32 = 0x7000_80F2;
pub const FPSCR_MASK: u32 = 0x003F_FFFF;
pub const FPSCR_PR: u32 = 1 << 19;
pub const FPSCR_SZ: u32 = 1 << 20;
pub const FPSCR_FR: u32 = 1 << 21;
pub const NAN32: u32 = 0x7FBF_FFFF;
pub const NAN64: u64 = 0x7FF7_FFFF_FFFF_FFFF;

/// Codes d'exception (EXPEVT).
pub const E_TLBMISS_R: u32 = 0x040;
pub const E_TLBMISS_W: u32 = 0x060;
pub const E_INITIAL_W: u32 = 0x080;
pub const E_PROT_R: u32 = 0x0A0;
pub const E_PROT_W: u32 = 0x0C0;
pub const E_ADDR_R: u32 = 0x0E0;
pub const E_ADDR_W: u32 = 0x100;
pub const E_TRAPA: u32 = 0x160;
pub const E_ILLEGAL: u32 = 0x180;
pub const E_SLOT: u32 = 0x1A0;
pub const E_FPU: u32 = 0x800;
pub const E_SLOT_FPU: u32 = 0x820;

/// Registres seuls (copiés et comparés par `--verify`).
#[repr(C, align(16))]
#[derive(Clone, Debug, PartialEq)]
pub struct Regs {
    pub fr: [u32; 16],
    pub xf: [u32; 16],
    pub r: [u32; 16],
    pub rb: [u32; 8],
    pub pc: u32,
    pub pr: u32,
    pub gbr: u32,
    pub vbr: u32,
    pub mach: u32,
    pub macl: u32,
    pub t: u32,
    pub m: u32,
    pub q: u32,
    /// SR sans T, M, Q.
    pub sr: u32,
    pub fpscr: u32,
    pub fpul: u32,
    pub ssr: u32,
    pub spc: u32,
    pub sgr: u32,
    pub dbr: u32,
}

impl Regs {
    pub fn get_sr(&self) -> u32 {
        self.sr | self.t | self.q << 8 | self.m << 9
    }
    /// Banque des registres : la banque 1 ne sert qu'en mode privilégié.
    pub fn bank(sr: u32) -> bool {
        sr & (SR_MD | SR_RB) == SR_MD | SR_RB
    }
    pub fn set_sr(&mut self, v: u32) {
        if Self::bank(self.sr) != Self::bank(v) {
            for i in 0..8 {
                std::mem::swap(&mut self.r[i], &mut self.rb[i]);
            }
        }
        self.sr = v & SR_REST;
        self.t = v & 1;
        self.q = v >> 8 & 1;
        self.m = v >> 9 & 1;
    }
    pub fn set_fpscr(&mut self, v: u32) {
        if (self.fpscr ^ v) & FPSCR_FR != 0 {
            std::mem::swap(&mut self.fr, &mut self.xf);
        }
        self.fpscr = v & FPSCR_MASK;
    }
    pub fn dr(&self, i: usize) -> f64 {
        f64::from_bits((self.fr[i & 14] as u64) << 32 | self.fr[i | 1] as u64)
    }
    pub fn set_dr(&mut self, i: usize, v: f64) {
        let b = if v.is_nan() { NAN64 } else { v.to_bits() };
        self.fr[i & 14] = (b >> 32) as u32;
        self.fr[i | 1] = b as u32;
    }
    fn f(&self, i: usize) -> f32 {
        f32::from_bits(self.fr[i])
    }
    fn set_f(&mut self, i: usize, v: f32) {
        self.fr[i] = if v.is_nan() { NAN32 } else { v.to_bits() };
    }
}

/// Entrée de l'UTLB.
#[derive(Clone, Copy, Default)]
pub struct Tlb {
    pub hi: u32,
    pub lo: u32,
    pub assist: u32,
}
impl Tlb {
    pub fn size(&self) -> u32 {
        match self.lo >> 4 & 1 | self.lo >> 6 & 2 {
            0 => 0x400,
            1 => 0x1000,
            2 => 0x1_0000,
            _ => 0x10_0000,
        }
    }
}

/// Pagination et registres associés (CCN).
#[derive(Clone)]
pub struct Mmu {
    pub utlb: [Tlb; 64],
    pub itlb: [Tlb; 4],
    pub pteh: u32,
    pub ptel: u32,
    pub ptea: u32,
    pub ttb: u32,
    pub tea: u32,
    pub mmucr: u32,
    pub ccr: u32,
    pub qacr: [u32; 2],
    pub tra: u32,
    pub expevt: u32,
    pub intevt: u32,
}

/// Routines de la machine : (cpu, adresse, taille) → valeur ; (cpu, adresse, valeur, taille).
pub type ReadFn = unsafe extern "C" fn(*mut Cpu, u32, u32) -> u32;
pub type WriteFn = unsafe extern "C" fn(*mut Cpu, u32, u32, u32);
/// (cpu, adresse physique visée, données) : file d'attente vidée (32 octets).
pub type BurstFn = unsafe extern "C" fn(*mut Cpu, u32, *const u32);

#[repr(C)]
pub struct Cpu {
    pub s: Regs,
    pub ram: *mut u8,
    /// Mémoire du cache d'opérandes (0x7C000000 à 0x7FFFFFFF ; 8 Ko, plus une marge) lue et écrite par le code traduit,
    /// ou nul ; bit de l'adresse qui choisit la moitié (CCR.OIX : 25, sinon 13).
    pub oc: *mut u8,
    pub oc_bit: u32,
    /// Un octet par tranche de 256 octets de la RAM : elle porte du code traduit.
    pub code_map: *mut u8,
    /// Tables des régions, par mode (PR, SZ).
    pub tables: [*mut usize; 4],
    pub helpers: [usize; 24],
    pub sincos: *const f32,
    pub sq: [u32; 16],
    pub left: i32,
    pub sleeping: u32,
    /// Points d'entrée simulés : instructions illégales de cette plage ; `hook` : numéro + 1 de celui atteint.
    pub hooks: (u32, u32),
    pub hook: u32,
    /// Exception levée pendant l'instruction (code EXPEVT + 1).
    pub fault: u32,
    /// Accès à vérifier un par un : pagination, mode utilisateur ou FPU interdite.
    pub special: bool,
    pub read: ReadFn,
    pub write: WriteFn,
    pub burst: BurstFn,
    /// Demande d'interruption la plus prioritaire (niveau, code INTEVT).
    pub irq_level: u32,
    pub irq_code: u32,
    pub owner: usize,
    /// Moteur de traduction qui possède ce processeur.
    pub engine: usize,
    pub mmu: Box<Mmu>,
    /// Essais : droits et SR.FD ignorés (vecteurs publics).
    pub lenient: bool,
    /// Le code a pu changer partout (CCR.ICI) ; pagination changée.
    pub flush_code: bool,
    /// Journal des accès (`--verify`) : (adresse, genre, valeur).
    pub log: Vec<(u32, u32, u32)>,
    pub replay: Option<usize>,
    pub diverged: bool,
    /// Tour d'une boucle d'attente suivi (`Engine::waiting`) : accès hors mémoire vive vu, octets écrits (place, valeur
    /// d'avant).
    pub probe: Option<(bool, HashMap<usize, u8>)>,
    /// Lectures du tour suivi faites hors des octets qu'il a écrits : (place, octets, valeur).
    pub probe_reads: Vec<(usize, u32, u32)>,
}

/// Mode de la FPU de l'appareil : arrondi (0 proche, 1 zéro) et dénormalisés à zéro.
#[inline(never)]
pub fn set_host_fp(round_zero: bool, flush: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let v: u32 = 0x1F80 | if round_zero { 0x6000 } else { 0 } | if flush { 0x8040 } else { 0 };
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, readonly)) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64 = if round_zero { 3 << 22 } else { 0 } | if flush { 1 << 24 } else { 0 };
        unsafe { std::arch::asm!("msr fpcr, {}", in(reg) v, options(nostack)) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (round_zero, flush);
}

/// Sinus et cosinus de FSCA : 65536 paires, calculées sans la bibliothèque mathématique de l'appareil
/// (mêmes bits partout).
pub fn sincos_table() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        // Série de Taylor sur un quart de tour, en double précision.
        let q: Vec<f64> = (0..=16384)
            .map(|i| {
                let x = i as f64 * (std::f64::consts::TAU / 65536.0);
                let (mut term, mut sum, mut k) = (x, x, 1.0);
                for _ in 0..14 {
                    term = -term * x * x / ((k + 1.0) * (k + 2.0));
                    sum += term;
                    k += 2.0;
                }
                sum
            })
            .collect();
        let sin = |i: usize| -> f32 {
            let i = i & 0xFFFF;
            (match i >> 14 {
                0 => q[i],
                1 => q[32768 - i],
                2 => 0.0 - q[i - 32768],
                _ => 0.0 - q[65536 - i],
            }) as f32
        };
        (0..65536).flat_map(|i| [sin(i), sin(i + 16384)]).collect()
    })
}

pub fn ftrc32(v: f32) -> u32 {
    if v.is_nan() {
        0x8000_0000
    } else {
        v as i32 as u32
    }
}
pub fn ftrc64(v: f64) -> u32 {
    if v.is_nan() {
        0x8000_0000
    } else {
        v as i32 as u32
    }
}

/// Multiplication-accumulation 64 bits (MAC.L), saturée à 48 bits si S.
pub fn mac_l(a: u32, b: u32, mach: u32, macl: u32, s: bool) -> (u32, u32) {
    let p = (a as i32 as i64).wrapping_mul(b as i32 as i64);
    let acc = ((mach as u64) << 32 | macl as u64) as i64;
    let r = if s {
        // Accumulateur de 48 bits.
        let acc = acc << 16 >> 16;
        acc.saturating_add(p).clamp(-(1 << 47), (1 << 47) - 1)
    } else {
        acc.wrapping_add(p)
    };
    ((r >> 32) as u32, r as u32)
}
/// MAC.W : accumulateur 64 bits, ou 32 bits saturé (dépassement noté dans MACH) si S.
pub fn mac_w(a: u32, b: u32, mach: u32, macl: u32, s: bool) -> (u32, u32) {
    let p = (a as i16 as i64) * (b as i16 as i64);
    if s {
        let r = macl as i32 as i64 + p;
        let c = r.clamp(i32::MIN as i64, i32::MAX as i64);
        (if c != r { mach | 1 } else { mach }, c as u32)
    } else {
        let r = (((mach as u64) << 32 | macl as u64) as i64).wrapping_add(p);
        ((r >> 32) as u32, r as u32)
    }
}

pub fn shad(v: u32, by: u32) -> u32 {
    if by as i32 >= 0 {
        v << (by & 31)
    } else if by & 31 == 0 {
        ((v as i32) >> 31) as u32
    } else {
        ((v as i32) >> (32 - (by & 31))) as u32
    }
}
pub fn shld(v: u32, by: u32) -> u32 {
    if by as i32 >= 0 {
        v << (by & 31)
    } else if by & 31 == 0 {
        0
    } else {
        v >> (32 - (by & 31))
    }
}

type Res<T> = Result<T, ()>;

impl Cpu {
    pub fn set_ccr(&mut self, v: u32) {
        self.mmu.ccr = v;
        self.oc_bit = if v >> 7 & 1 != 0 { 25 } else { 13 };
    }
    pub fn new(ram: *mut u8, read: ReadFn, write: WriteFn, burst: BurstFn) -> Cpu {
        let mut c = Cpu {
            s: Regs { fr: [0; 16], xf: [0; 16], r: [0; 16], rb: [0; 8], pc: 0, pr: 0, gbr: 0, vbr: 0, mach: 0, macl: 0, t: 0, m: 0, q: 0, sr: 0, fpscr: 0, fpul: 0, ssr: 0, spc: 0, sgr: 0, dbr: 0 },
            ram,
            oc: std::ptr::null_mut(),
            oc_bit: 13,
            code_map: std::ptr::null_mut(),
            tables: [std::ptr::null_mut(); 4],
            helpers: [0; 24],
            sincos: sincos_table().as_ptr(),
            sq: [0; 16],
            left: 0,
            sleeping: 0,
            hooks: (0, 0),
            hook: 0,
            fault: 0,
            special: false,
            read,
            write,
            burst,
            irq_level: 0,
            irq_code: 0,
            owner: 0,
            engine: 0,
            mmu: Box::new(Mmu { utlb: [Tlb::default(); 64], itlb: [Tlb::default(); 4], pteh: 0, ptel: 0, ptea: 0, ttb: 0, tea: 0, mmucr: 0, ccr: 0, qacr: [0; 2], tra: 0, expevt: 0, intevt: 0 }),
            lenient: false,
            flush_code: false,
            log: Vec::new(),
            replay: None,
            probe: None,
            probe_reads: Vec::new(),
            diverged: false,
        };
        c.reset();
        c
    }

    pub fn reset(&mut self) {
        self.s.pc = 0xA000_0000;
        self.s.vbr = 0;
        self.s.sr = SR_MD | SR_RB | SR_BL | 0xF0;
        self.s.fpscr = 0x0004_0001;
        self.mmu.mmucr = 0;
        self.set_ccr(0);
        self.mmu.expevt = 0;
        self.sleeping = 0;
        self.update_special();
    }

    pub fn update_special(&mut self) {
        self.special = self.mmu.mmucr & 1 != 0 || self.s.sr & SR_FD != 0 || self.s.sr & SR_MD == 0;
    }
    /// Pose le mode de la FPU de l'appareil d'après FPSCR.
    pub fn host_fp(&self) {
        set_host_fp(self.s.fpscr & 3 == 1, self.s.fpscr & 0x4_0000 != 0);
    }
    pub fn set_sr(&mut self, v: u32) {
        self.s.set_sr(v);
        self.update_special();
    }
    pub fn set_fpscr(&mut self, v: u32) {
        let old = self.s.fpscr;
        self.s.set_fpscr(v);
        if (old ^ v) & 0x4_0003 != 0 {
            self.host_fp();
        }
    }

    // --- Exceptions ---

    /// Entrée d'exception générale ; `pc` : instruction à reprendre (le saut pour un créneau).
    pub fn exception(&mut self, code: u32, pc: u32) {
        if code == E_ILLEGAL && pc >= self.hooks.0 && pc < self.hooks.1 {
            self.hook = (pc - self.hooks.0) / 16 + 1;
            self.s.pc = pc;
            return;
        }
        self.mmu.expevt = code;
        let v = if matches!(code, E_TLBMISS_R | E_TLBMISS_W) { 0x400 } else { 0x100 };
        self.enter(pc, self.s.vbr.wrapping_add(v));
    }
    /// Une interruption est à prendre avant l'instruction suivante.
    pub fn irq_ready(&self) -> bool {
        self.irq_level > self.s.sr >> 4 & 15 && self.s.sr & SR_BL == 0
    }
    pub fn interrupt(&mut self, code: u32) {
        self.mmu.intevt = code;
        self.sleeping = 0;
        self.enter(self.s.pc, self.s.vbr.wrapping_add(0x600));
    }
    fn enter(&mut self, pc: u32, to: u32) {
        self.s.spc = pc;
        self.s.ssr = self.s.get_sr();
        self.s.sgr = self.s.r[15];
        let sr = self.s.ssr | SR_MD | SR_RB | SR_BL;
        self.set_sr(sr & !SR_FD | self.s.ssr & SR_FD);
        self.s.pc = to;
    }
    fn raise<T>(&mut self, code: u32, addr: u32) -> Res<T> {
        if matches!(code, 0x40..=0x100) {
            self.mmu.tea = addr;
            self.mmu.pteh = self.mmu.pteh & 0xFF | addr & 0xFFFF_FC00;
        }
        self.fault = code + 1;
        Err(())
    }

    // --- Pagination ---

    fn find(&self, va: u32) -> Option<usize> {
        let asid = self.mmu.pteh & 0xFF;
        // SV : un seul espace en mode privilégié.
        let sv = self.mmu.mmucr >> 8 & 1 != 0 && self.s.sr & SR_MD != 0;
        self.mmu.utlb.iter().position(|e| e.lo & 0x100 != 0 && (e.hi ^ va) & !(e.size() - 1) == 0 && (e.lo & 2 != 0 || sv || e.hi & 0xFF == asid))
    }
    /// Adresse physique (ou inchangée hors des zones paginées).
    pub fn translate(&mut self, va: u32, write: bool) -> Res<u32> {
        let user = self.s.sr & SR_MD == 0;
        if user && va >= 0x8000_0000 && !(0xE000_0000..0xE400_0000).contains(&va) {
            return self.raise(if write { E_ADDR_W } else { E_ADDR_R }, va);
        }
        let mapped = va < 0x7C00_0000 || (0xC000_0000..0xE000_0000).contains(&va);
        if self.mmu.mmucr & 1 == 0 || !mapped {
            return Ok(va);
        }
        let Some(i) = self.find(va) else {
            return self.raise(if write { E_TLBMISS_W } else { E_TLBMISS_R }, va);
        };
        let e = self.mmu.utlb[i];
        let pr = e.lo >> 5 & 3;
        if (user && pr & 2 == 0) || (write && pr & 1 == 0) {
            return self.raise(if write { E_PROT_W } else { E_PROT_R }, va);
        }
        if write && e.lo & 4 == 0 {
            return self.raise(E_INITIAL_W, va);
        }
        let mask = e.size() - 1;
        Ok(e.lo & 0x1FFF_FC00 & !mask | va & mask)
    }
    /// Adresse physique de l'instruction en `pc`.
    pub fn translate_code(&mut self, pc: u32) -> Res<u32> {
        if pc & 1 != 0 || (pc >= 0xE000_0000) {
            return self.raise(E_ADDR_R, pc);
        }
        self.translate(pc, false)
    }
    pub fn ldtlb(&mut self) {
        let i = (self.mmu.mmucr >> 10 & 63) as usize;
        self.mmu.utlb[i] = Tlb { hi: self.mmu.pteh, lo: self.mmu.ptel, assist: self.mmu.ptea };
        self.flush_code = true;
    }
    pub fn write_mmucr(&mut self, v: u32) {
        self.mmu.mmucr = v & 0xFCFC_FF05 & !4;
        if v & 4 != 0 {
            for e in self.mmu.utlb.iter_mut().chain(&mut self.mmu.itlb) {
                e.lo &= !0x100;
            }
        }
        self.flush_code = true;
        self.update_special();
        self.left = 0;
    }

    // --- Accès ---

    pub fn load(&mut self, a: u32, size: u32) -> Res<u32> {
        if let Some(k) = self.replay {
            return Ok(self.replayed(k, a, size, None));
        }
        let mut pa = a;
        if self.special {
            if a & (size - 1) != 0 {
                return self.raise(E_ADDR_R, a);
            }
            pa = self.translate(a, false)?;
        }
        if self.probe.is_some() {
            self.probed(pa, size, false);
        }
        // SAFETY : routine de la machine qui possède ce processeur.
        Ok(unsafe { (self.read)(self, pa, size) })
    }
    pub fn store(&mut self, a: u32, size: u32, v: u32) -> Res<()> {
        if let Some(k) = self.replay {
            let v = if size == 4 { v } else { v & ((1 << (size * 8)) - 1) };
            self.replayed(k, a, size | 8, Some(v));
            return Ok(());
        }
        let mut pa = a;
        if self.special {
            if a & (size - 1) != 0 {
                return self.raise(E_ADDR_W, a);
            }
            pa = self.translate(a, true)?;
        }
        if self.probe.is_some() {
            self.probed(pa, size, true);
        }
        unsafe { (self.write)(self, pa, v, size) };
        Ok(())
    }
    /// Accès noté : mémoire vive ou mémoire du cache d'opérandes (octets d'avant gardés), sinon matériel.
    fn probed(&mut self, pa: u32, size: u32, write: bool) {
        let p = if pa < 0xE000_0000 && pa & 0x1C00_0000 == 0x0C00_0000 {
            self.ram.wrapping_add(pa as usize & 0xFF_FFFF)
        } else if (0x7C00_0000..0x8000_0000).contains(&pa) && !self.oc.is_null() {
            self.oc.wrapping_add((((pa >> self.oc_bit & 1) << 12) | (pa & 0xFFF)) as usize)
        } else {
            std::ptr::null_mut()
        };
        let Some(pr) = &mut self.probe else { return };
        if p.is_null() || pa as usize & 0xFF_FFFF > 0xFF_FFFC || pa & 0xFFF > 0xFFC {
            pr.0 = true;
        } else if !write {
            // Valeur qui ne vient pas du tour lui-même : à revoir avant de passer une tranche sans refaire le tour.
            if !(0..size as usize).all(|i| pr.1.contains_key(&(p as usize + i))) && self.probe_reads.len() < 4096 {
                let v = (0..size as usize).fold(0, |v, i| v | (unsafe { *p.add(i) } as u32) << (8 * i));
                self.probe_reads.push((p as usize, size, v));
            }
        } else {
            for i in 0..size as usize {
                // SAFETY : dans la mémoire vive (ou celle du cache), bornes vues ci-dessus.
                pr.1.entry(p as usize + i).or_insert(unsafe { *p.add(i) });
            }
        }
    }
    /// Accès suivant du journal, comparé à celui du code traduit.
    fn replayed(&mut self, k: usize, a: u32, kind: u32, v: Option<u32>) -> u32 {
        self.replay = Some(k + 1);
        match self.log.get(k) {
            Some(&(la, lk, lv)) if la == a && lk == kind && v.is_none_or(|x| x == lv) => lv,
            _ => {
                self.diverged = true;
                0
            }
        }
    }
    /// PREF : vide une file d'attente si l'adresse est dans leur zone.
    pub fn pref(&mut self, a: u32) -> Res<()> {
        if a >> 26 != 0x38 {
            return Ok(());
        }
        if let Some(k) = self.replay {
            self.replayed(k, a, 32, None);
            return Ok(());
        }
        let k = (a >> 5 & 1) as usize;
        let mut dst = a & 0x03FF_FFE0 | (self.mmu.qacr[k] & 0x1C) << 24;
        if self.mmu.mmucr & 1 != 0 {
            let Some(i) = self.find(a) else { return self.raise(E_TLBMISS_W, a) };
            let e = self.mmu.utlb[i];
            let m = e.size() - 1;
            dst = (e.lo & 0x1FFF_FC00 & !m | a & m) & !31;
        }
        let q: [u32; 8] = std::array::from_fn(|i| self.sq[8 * k + i]);
        if let Some(pr) = &mut self.probe {
            pr.0 = true;
        }
        unsafe { (self.burst)(self, dst, q.as_ptr()) };
        Ok(())
    }

    pub fn get_sys(&self, s: Sys) -> u32 {
        match s {
            Sys::Sr => self.s.get_sr(),
            Sys::Gbr => self.s.gbr,
            Sys::Vbr => self.s.vbr,
            Sys::Ssr => self.s.ssr,
            Sys::Spc => self.s.spc,
            Sys::Sgr => self.s.sgr,
            Sys::Dbr => self.s.dbr,
            Sys::Bank(i) => self.s.rb[i as usize],
            Sys::Mach => self.s.mach,
            Sys::Macl => self.s.macl,
            Sys::Pr => self.s.pr,
            Sys::Fpul => self.s.fpul,
            Sys::Fpscr => self.s.fpscr,
        }
    }
    pub fn set_sys(&mut self, s: Sys, v: u32) {
        match s {
            Sys::Sr => self.set_sr(v),
            Sys::Gbr => self.s.gbr = v,
            Sys::Vbr => self.s.vbr = v,
            Sys::Ssr => self.s.ssr = v & 0x7000_83F3,
            Sys::Spc => self.s.spc = v,
            Sys::Sgr => self.s.sgr = v,
            Sys::Dbr => self.s.dbr = v,
            Sys::Bank(i) => self.s.rb[i as usize] = v,
            Sys::Mach => self.s.mach = v,
            Sys::Macl => self.s.macl = v,
            Sys::Pr => self.s.pr = v,
            Sys::Fpul => self.s.fpul = v,
            Sys::Fpscr => self.set_fpscr(v),
        }
    }

    /// Exception avant l'exécution (FPU interdite, mode utilisateur, instruction inconnue).
    pub fn check(&self, i: &Ins, slot: bool) -> Option<u32> {
        if self.lenient {
            return None;
        }
        if i.op == Op::Illegal || (slot && i.slot_illegal()) || (i.privileged() && self.s.sr & SR_MD == 0) {
            return Some(if slot { E_SLOT } else { E_ILLEGAL });
        }
        if self.s.sr & SR_FD != 0 && i.fpu() {
            return Some(if slot { E_SLOT_FPU } else { E_FPU });
        }
        None
    }

    // --- Interpréteur de référence ---

    /// Une instruction (et son créneau de retard) ; `fetch` : instruction à une adresse virtuelle.
    /// Rend le nombre d'instructions passées.
    pub fn step(&mut self, fetch: &dyn Fn(&mut Cpu, u32) -> Res<u16>) -> u32 {
        let pc = self.s.pc;
        self.fault = 0;
        let r = self.step_inner(pc, fetch);
        match r {
            Ok(n) => n,
            Err(()) => {
                let code = std::mem::take(&mut self.fault) - 1;
                self.exception(code, pc);
                1
            }
        }
    }
    fn step_inner(&mut self, pc: u32, fetch: &dyn Fn(&mut Cpu, u32) -> Res<u16>) -> Res<u32> {
        use Op::*;
        let i = decode(fetch(self, pc)?);
        if let Some(e) = self.check(&i, false) {
            return self.raise(e, pc);
        }
        if !i.branch() {
            self.s.pc = pc.wrapping_add(2);
            if i.op == Trapa {
                self.mmu.tra = (i.imm as u32) << 2;
                self.mmu.expevt = E_TRAPA;
                let v = self.s.vbr.wrapping_add(0x100);
                self.enter(pc.wrapping_add(2), v);
                return Ok(1);
            }
            if let Err(()) = self.exec(&i, pc) {
                self.s.pc = pc;
                return Err(());
            }
            return Ok(1);
        }
        let rel = pc.wrapping_add(4);
        let t = self.s.t != 0;
        let target = match i.op {
            Bf | Bfs => {
                if !t {
                    rel.wrapping_add(2 * i.imm as u32)
                } else {
                    pc.wrapping_add(if i.op == Bf { 2 } else { 4 })
                }
            }
            Bt | Bts => {
                if t {
                    rel.wrapping_add(2 * i.imm as u32)
                } else {
                    pc.wrapping_add(if i.op == Bt { 2 } else { 4 })
                }
            }
            Bra | Bsr => rel.wrapping_add(i.imm as u32),
            Braf | Bsrf => rel.wrapping_add(self.s.r[i.n as usize]),
            Jmp | Jsr => self.s.r[i.n as usize],
            Rts => self.s.pr,
            _ => self.s.spc,
        };
        if !i.delayed() {
            self.s.pc = target;
            return Ok(1);
        }
        let d = decode(fetch(self, pc.wrapping_add(2))?);
        if i.op == Rte {
            let v = self.s.ssr;
            self.set_sr(v);
        }
        if matches!(i.op, Bsr | Bsrf | Jsr) {
            self.s.pr = rel;
        }
        if let Some(e) = self.check(&d, true) {
            return self.raise(e, pc);
        }
        self.exec(&d, pc.wrapping_add(2))?;
        self.s.pc = target;
        Ok(2)
    }

    fn exec(&mut self, i: &Ins, pc: u32) -> Res<()> {
        use Op::*;
        let (n, m, imm) = (i.n as usize, i.m as usize, i.imm as u32);
        let sext = |v: u32, z: u8| match z {
            1 => v as u8 as i8 as i32 as u32,
            2 => v as u16 as i16 as i32 as u32,
            _ => v,
        };
        macro_rules! r {
            ($i:expr) => {
                self.s.r[$i]
            };
        }
        match i.op {
            MovI => r![n] = imm,
            MovWPc => r![n] = sext(self.load(pc.wrapping_add(4).wrapping_add(imm), 2)?, 2),
            MovLPc => r![n] = self.load((pc & !3).wrapping_add(4).wrapping_add(imm), 4)?,
            Mova => r![0] = (pc & !3).wrapping_add(4).wrapping_add(imm),
            Mov => r![n] = r![m],
            Load(z) => r![n] = sext(self.load(r![m], z as u32)?, z),
            LoadInc(z) => {
                let v = sext(self.load(r![m], z as u32)?, z);
                r![m] = r![m].wrapping_add(z as u32);
                r![n] = v;
            }
            LoadR0(z) => r![n] = sext(self.load(r![m].wrapping_add(r![0]), z as u32)?, z),
            LoadDisp(z) => r![n] = sext(self.load(r![m].wrapping_add(imm), z as u32)?, z),
            LoadGbr(z) => r![0] = sext(self.load(self.s.gbr.wrapping_add(imm), z as u32)?, z),
            Store(z) => self.store(r![n], z as u32, r![m])?,
            StoreDec(z) => {
                let a = r![n].wrapping_sub(z as u32);
                self.store(a, z as u32, r![m])?;
                r![n] = a;
            }
            StoreR0(z) => self.store(r![n].wrapping_add(r![0]), z as u32, r![m])?,
            StoreDisp(z) => self.store(r![n].wrapping_add(imm), z as u32, r![m])?,
            StoreGbr(z) => self.store(self.s.gbr.wrapping_add(imm), z as u32, r![0])?,
            MovcaL => self.store(r![n], 4, r![0])?,
            Movt => r![n] = self.s.t,
            SwapB => r![n] = r![m] & 0xFFFF_0000 | (r![m] & 0xFF) << 8 | r![m] >> 8 & 0xFF,
            SwapW => r![n] = r![m].rotate_left(16),
            Xtrct => r![n] = r![m] << 16 | r![n] >> 16,
            Add => r![n] = r![n].wrapping_add(r![m]),
            AddI => r![n] = r![n].wrapping_add(imm),
            Addc => {
                let t = r![n] as u64 + r![m] as u64 + self.s.t as u64;
                r![n] = t as u32;
                self.s.t = (t >> 32) as u32;
            }
            Addv => {
                let (v, o) = (r![n] as i32).overflowing_add(r![m] as i32);
                r![n] = v as u32;
                self.s.t = o as u32;
            }
            CmpEqI => self.s.t = (r![0] == imm) as u32,
            CmpEq => self.s.t = (r![n] == r![m]) as u32,
            CmpHs => self.s.t = (r![n] >= r![m]) as u32,
            CmpGe => self.s.t = (r![n] as i32 >= r![m] as i32) as u32,
            CmpHi => self.s.t = (r![n] > r![m]) as u32,
            CmpGt => self.s.t = (r![n] as i32 > r![m] as i32) as u32,
            CmpPl => self.s.t = (r![n] as i32 > 0) as u32,
            CmpPz => self.s.t = (r![n] as i32 >= 0) as u32,
            CmpStr => {
                let x = r![n] ^ r![m];
                self.s.t = (x.to_le_bytes().contains(&0)) as u32;
            }
            Div1 => {
                let old_q = self.s.q;
                let q1 = r![n] >> 31;
                let a = r![n] << 1 | self.s.t;
                let (v, carry) = if old_q == self.s.m { (a.wrapping_sub(r![m]), a < r![m]) } else { (a.wrapping_add(r![m]), a.overflowing_add(r![m]).1) };
                // Q = bit sorti ^ M ^ retenue.
                let q = q1 ^ self.s.m ^ carry as u32;
                r![n] = v;
                self.s.q = q;
                self.s.t = (q == self.s.m) as u32;
            }
            Div0s => {
                self.s.q = r![n] >> 31;
                self.s.m = r![m] >> 31;
                self.s.t = self.s.q ^ self.s.m;
            }
            Div0u => (self.s.q, self.s.m, self.s.t) = (0, 0, 0),
            Dmuls => {
                let p = r![n] as i32 as i64 * r![m] as i32 as i64;
                (self.s.mach, self.s.macl) = ((p >> 32) as u32, p as u32);
            }
            Dmulu => {
                let p = r![n] as u64 * r![m] as u64;
                (self.s.mach, self.s.macl) = ((p >> 32) as u32, p as u32);
            }
            Dt => {
                r![n] = r![n].wrapping_sub(1);
                self.s.t = (r![n] == 0) as u32;
            }
            ExtsB => r![n] = sext(r![m], 1),
            ExtsW => r![n] = sext(r![m], 2),
            ExtuB => r![n] = r![m] & 0xFF,
            ExtuW => r![n] = r![m] & 0xFFFF,
            MacL | MacW => {
                let z = if i.op == MacL { 4 } else { 2 };
                let b = self.load(r![n], z)?;
                let a = self.load(r![m].wrapping_add(if n == m { z } else { 0 }), z)?;
                r![n] = r![n].wrapping_add(z);
                r![m] = r![m].wrapping_add(z);
                let s = self.s.sr & 2 != 0;
                let f = if z == 4 { mac_l } else { mac_w };
                (self.s.mach, self.s.macl) = f(a, b, self.s.mach, self.s.macl, s);
            }
            MulL => self.s.macl = r![n].wrapping_mul(r![m]),
            MulsW => self.s.macl = (r![n] as i16 as i32 * r![m] as i16 as i32) as u32,
            MuluW => self.s.macl = (r![n] & 0xFFFF) * (r![m] & 0xFFFF),
            Neg => r![n] = 0u32.wrapping_sub(r![m]),
            Negc => {
                let t = 0u64.wrapping_sub(r![m] as u64).wrapping_sub(self.s.t as u64);
                r![n] = t as u32;
                self.s.t = (t >> 32 != 0) as u32;
            }
            Sub => r![n] = r![n].wrapping_sub(r![m]),
            Subc => {
                let t = (r![n] as u64).wrapping_sub(r![m] as u64).wrapping_sub(self.s.t as u64);
                r![n] = t as u32;
                self.s.t = (t >> 32 != 0) as u32;
            }
            Subv => {
                let (v, o) = (r![n] as i32).overflowing_sub(r![m] as i32);
                r![n] = v as u32;
                self.s.t = o as u32;
            }
            And => r![n] &= r![m],
            AndI => r![0] &= imm,
            Not => r![n] = !r![m],
            Or => r![n] |= r![m],
            OrI => r![0] |= imm,
            Xor => r![n] ^= r![m],
            XorI => r![0] ^= imm,
            Tst => self.s.t = (r![n] & r![m] == 0) as u32,
            TstI => self.s.t = (r![0] & imm == 0) as u32,
            AndB | OrB | XorB | TstB => {
                let a = self.s.gbr.wrapping_add(r![0]);
                let v = self.load(a, 1)?;
                match i.op {
                    AndB => self.store(a, 1, v & imm)?,
                    OrB => self.store(a, 1, v | imm)?,
                    XorB => self.store(a, 1, v ^ imm)?,
                    _ => self.s.t = (v & imm == 0) as u32,
                }
            }
            Tas => {
                let a = r![n];
                let v = self.load(a, 1)?;
                self.store(a, 1, v | 0x80)?;
                self.s.t = (v == 0) as u32;
            }
            Rotl => {
                r![n] = r![n].rotate_left(1);
                self.s.t = r![n] & 1;
            }
            Rotr => {
                self.s.t = r![n] & 1;
                r![n] = r![n].rotate_right(1);
            }
            Rotcl => {
                let c = r![n] >> 31;
                r![n] = r![n] << 1 | self.s.t;
                self.s.t = c;
            }
            Rotcr => {
                let c = r![n] & 1;
                r![n] = r![n] >> 1 | self.s.t << 31;
                self.s.t = c;
            }
            Shad => r![n] = shad(r![n], r![m]),
            Shld => r![n] = shld(r![n], r![m]),
            Shar => {
                self.s.t = r![n] & 1;
                r![n] = (r![n] as i32 >> 1) as u32;
            }
            Shll => {
                self.s.t = r![n] >> 31;
                r![n] <<= 1;
            }
            Shlr => {
                self.s.t = r![n] & 1;
                r![n] >>= 1;
            }
            ShllN(k) => r![n] <<= k,
            ShlrN(k) => r![n] >>= k,
            Sleep => {
                self.sleeping = 1;
                self.left = 0;
            }
            Nop | Ocbi | Ocbp | Ocbwb => {}
            Clrmac => (self.s.mach, self.s.macl) = (0, 0),
            Clrs => self.s.sr &= !2,
            Sets => self.s.sr |= 2,
            Clrt => self.s.t = 0,
            Sett => self.s.t = 1,
            Ldtlb => self.ldtlb(),
            Pref => self.pref(r![n])?,
            Ldc(s) => self.set_sys(s, r![n]),
            LdcL(s) => {
                let v = self.load(r![n], 4)?;
                r![n] = r![n].wrapping_add(4);
                self.set_sys(s, v);
            }
            Stc(s) => r![n] = self.get_sys(s),
            StcL(s) => {
                let a = r![n].wrapping_sub(4);
                let v = self.get_sys(s);
                self.store(a, 4, v)?;
                r![n] = a;
            }
            _ => return self.exec_fpu(i, n, m),
        }
        Ok(())
    }

    /// Paire de flottants désignée par FMOV en double largeur : (banque XF, premier registre).
    fn pair(&mut self, i: usize) -> &mut [u32] {
        let k = i & 14;
        if i & 1 != 0 {
            &mut self.s.xf[k..k + 2]
        } else {
            &mut self.s.fr[k..k + 2]
        }
    }
    fn fload(&mut self, a: u32, n: usize) -> Res<()> {
        if self.s.fpscr & FPSCR_SZ == 0 {
            self.s.fr[n] = self.load(a, 4)?;
        } else {
            let v = [self.load(a, 4)?, self.load(a.wrapping_add(4), 4)?];
            self.pair(n).copy_from_slice(&v);
        }
        Ok(())
    }
    fn fstore(&mut self, a: u32, m: usize) -> Res<()> {
        if self.s.fpscr & FPSCR_SZ == 0 {
            let v = self.s.fr[m];
            self.store(a, 4, v)
        } else {
            let p = self.pair(m);
            let (x, y) = (p[0], p[1]);
            self.store(a, 4, x)?;
            self.store(a.wrapping_add(4), 4, y)
        }
    }

    fn exec_fpu(&mut self, i: &Ins, n: usize, m: usize) -> Res<()> {
        use Op::*;
        let dbl = self.s.fpscr & FPSCR_PR != 0;
        let width = if self.s.fpscr & FPSCR_SZ != 0 { 8 } else { 4 };
        match i.op {
            FLoad => self.fload(self.s.r[m], n)?,
            FLoadInc => {
                self.fload(self.s.r[m], n)?;
                self.s.r[m] = self.s.r[m].wrapping_add(width);
            }
            FLoadR0 => self.fload(self.s.r[m].wrapping_add(self.s.r[0]), n)?,
            FStore => self.fstore(self.s.r[n], m)?,
            FStoreDec => {
                let a = self.s.r[n].wrapping_sub(width);
                self.fstore(a, m)?;
                self.s.r[n] = a;
            }
            FStoreR0 => self.fstore(self.s.r[n].wrapping_add(self.s.r[0]), m)?,
            Fmov => {
                if width == 4 {
                    self.s.fr[n] = self.s.fr[m];
                } else {
                    let p = self.pair(m);
                    let v = [p[0], p[1]];
                    self.pair(n).copy_from_slice(&v);
                }
            }
            Fadd | Fsub | Fmul | Fdiv if dbl => {
                let (a, b) = (self.s.dr(n), self.s.dr(m));
                let v = match i.op {
                    Fadd => a + b,
                    Fsub => a - b,
                    Fmul => a * b,
                    _ => a / b,
                };
                self.s.set_dr(n, v);
            }
            Fadd => self.s.set_f(n, self.s.f(n) + self.s.f(m)),
            Fsub => self.s.set_f(n, self.s.f(n) - self.s.f(m)),
            Fmul => self.s.set_f(n, self.s.f(n) * self.s.f(m)),
            Fdiv => self.s.set_f(n, self.s.f(n) / self.s.f(m)),
            FcmpEq => self.s.t = if dbl { self.s.dr(n) == self.s.dr(m) } else { self.s.f(n) == self.s.f(m) } as u32,
            FcmpGt => self.s.t = if dbl { self.s.dr(n) > self.s.dr(m) } else { self.s.f(n) > self.s.f(m) } as u32,
            // Produit exact en double précision, puis une somme et un arrondi.
            Fmac => {
                let v = self.s.f(0) as f64 * self.s.f(m) as f64 + self.s.f(n) as f64;
                self.s.set_f(n, v as f32);
            }
            Fsts => self.s.fr[n] = self.s.fpul,
            Flds => self.s.fpul = self.s.fr[n],
            Float if dbl => self.s.set_dr(n, self.s.fpul as i32 as f64),
            Float => self.s.set_f(n, self.s.fpul as i32 as f32),
            Ftrc => self.s.fpul = if dbl { ftrc64(self.s.dr(n)) } else { ftrc32(self.s.f(n)) },
            Fneg => self.s.fr[if dbl { n & 14 } else { n }] ^= 0x8000_0000,
            Fabs => self.s.fr[if dbl { n & 14 } else { n }] &= 0x7FFF_FFFF,
            Fsqrt if dbl => self.s.set_dr(n, self.s.dr(n).sqrt()),
            Fsqrt => self.s.set_f(n, self.s.f(n).sqrt()),
            Fsrra => self.s.set_f(n, (1.0 / (self.s.f(n) as f64).sqrt()) as f32),
            Fldi0 => self.s.fr[n] = 0,
            Fldi1 => self.s.fr[n] = 0x3F80_0000,
            Fcnvsd => self.s.set_dr(n, f32::from_bits(self.s.fpul) as f64),
            Fcnvds => {
                let v = self.s.dr(n) as f32;
                self.s.fpul = if v.is_nan() { NAN32 } else { v.to_bits() };
            }
            Fipr => {
                let p: [f32; 4] = std::array::from_fn(|k| self.s.f(n + k) * self.s.f(m + k));
                self.s.set_f(n + 3, (p[0] + p[1]) + (p[2] + p[3]));
            }
            Fsca => {
                let k = (self.s.fpul & 0xFFFF) as usize * 2;
                let t = sincos_table();
                self.s.fr[n & 14] = t[k].to_bits();
                self.s.fr[n | 1] = t[k + 1].to_bits();
            }
            Ftrv => {
                let v: [f32; 4] = std::array::from_fn(|k| self.s.f(n + k));
                let x = |k: usize| f32::from_bits(self.s.xf[k]);
                let r: [f32; 4] = std::array::from_fn(|k| (x(k) * v[0] + x(4 + k) * v[1]) + (x(8 + k) * v[2] + x(12 + k) * v[3]));
                for (k, y) in r.into_iter().enumerate() {
                    self.s.set_f(n + k, y);
                }
            }
            Fschg => self.s.fpscr ^= FPSCR_SZ,
            Frchg => {
                let v = self.s.fpscr ^ FPSCR_FR;
                self.s.set_fpscr(v);
            }
            _ => return self.raise(E_ILLEGAL, self.s.pc),
        }
        Ok(())
    }
}
