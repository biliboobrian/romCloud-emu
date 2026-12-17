//! ARMv7-A (mode utilisateur) : ARM, Thumb-2, VFPv3, NEON.
//!
//! - `decode` : A32 et T32 vers une même description des instructions ;
//! - `interp`, `neon`, `vfp` : interpréteur de référence et routines partagées ;
//! - `recomp` : traduction par régions (Cranelift) ; `engine` : tables, cache, vérification.
//!
//! Indépendant de `arm` (ARMv4T/v5TE) : réutilisable par toute console à cœur ARMv7.

pub mod ahead;
pub mod decode;
pub mod engine;
pub mod interp;
pub mod neon;
pub mod recomp;
#[cfg(test)]
pub mod tests;
#[cfg(test)]
mod oracles;
pub mod vfp;

pub const EV_NONE: u32 = 0;
/// Appel système : `code` = numéro.
pub const EV_SVC: u32 = 1;
/// Instruction non définie (`code` : adresse).
pub const EV_UDF: u32 = 2;
/// Accès hors de la mémoire (`code` : adresse).
pub const EV_FAULT: u32 = 3;
pub const EV_BKPT: u32 = 4;
/// Saut hors de la mémoire.
pub const EV_BAD: u32 = 5;

/// Octets après la fin de la mémoire où un accès peut déborder sans danger.
pub const SLACK: usize = 256;

/// Mémoire : une seule plage contiguë, `ram` pour l'adresse `base`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Mem {
    pub ram: *mut u8,
    pub base: u32,
    pub size: u32,
}

impl Mem {
    #[inline(always)]
    pub fn ok(&self, a: u32, n: u32) -> bool {
        let o = a.wrapping_sub(self.base);
        o < self.size && self.size - o >= n
    }
    #[inline(always)]
    pub fn ptr(&self, a: u32) -> *mut u8 {
        let o = a.wrapping_sub(self.base);
        // Hors de la mémoire : la zone de débordement.
        unsafe { self.ram.add(if o < self.size { o as usize } else { self.size as usize }) }
    }
    pub fn r8(&self, a: u32) -> u8 {
        if self.ok(a, 1) { unsafe { *self.ptr(a) } } else { 0 }
    }
    pub fn r16(&self, a: u32) -> u16 {
        if self.ok(a, 2) { unsafe { (self.ptr(a) as *const u16).read_unaligned() } } else { 0 }
    }
    pub fn r32(&self, a: u32) -> u32 {
        if self.ok(a, 4) { unsafe { (self.ptr(a) as *const u32).read_unaligned() } } else { 0 }
    }
    pub fn r64(&self, a: u32) -> u64 {
        self.r32(a) as u64 | (self.r32(a.wrapping_add(4)) as u64) << 32
    }
    pub fn rf32(&self, a: u32) -> f32 {
        f32::from_bits(self.r32(a))
    }
    pub fn w8(&self, a: u32, v: u8) {
        if self.ok(a, 1) {
            unsafe { *self.ptr(a) = v }
        }
    }
    pub fn w16(&self, a: u32, v: u16) {
        if self.ok(a, 2) {
            unsafe { (self.ptr(a) as *mut u16).write_unaligned(v) }
        }
    }
    pub fn w32(&self, a: u32, v: u32) {
        if self.ok(a, 4) {
            unsafe { (self.ptr(a) as *mut u32).write_unaligned(v) }
        }
    }
    pub fn w64(&self, a: u32, v: u64) {
        self.w32(a, v as u32);
        self.w32(a.wrapping_add(4), (v >> 32) as u32);
    }
    /// Vue d'une plage (vide si elle déborde).
    pub fn slice(&self, a: u32, n: u32) -> &'static [u8] {
        if n > 0 && self.ok(a, n) { unsafe { std::slice::from_raw_parts(self.ptr(a), n as usize) } } else { &[] }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn slice_mut(&self, a: u32, n: u32) -> &'static mut [u8] {
        if n > 0 && self.ok(a, n) { unsafe { std::slice::from_raw_parts_mut(self.ptr(a), n as usize) } } else { &mut [] }
    }
    pub fn cstr(&self, a: u32) -> String {
        let mut v = Vec::new();
        let mut p = a;
        while self.ok(p, 1) && v.len() < 65536 {
            let c = self.r8(p);
            if c == 0 {
                break;
            }
            v.push(c);
            p = p.wrapping_add(1);
        }
        String::from_utf8_lossy(&v).into_owned()
    }
}

/// Registres d'un fil. Indicateurs : N = bit 31 de `nf`, Z si `zf` est nul, C = `cf` (0 ou 1), V = bit 31 de `vf`.
#[derive(Clone, PartialEq, Debug)]
#[repr(C, align(16))]
pub struct Regs {
    pub d: [u64; 32],
    pub r: [u32; 16],
    pub nf: u32,
    pub zf: u32,
    pub cf: u32,
    pub vf: u32,
    pub q: u32,
    /// GE, quatre bits.
    pub ge: u32,
    /// Bloc IT en cours (ITSTATE) ; `r[15]` porte le bit Thumb.
    pub it: u32,
    /// FPSCR sans NZCV ni QC.
    pub fpscr: u32,
    /// NZCV du VFP (bits 31 à 28).
    pub fnzcv: u32,
    /// Saturation cumulée du NEON.
    pub qc: u32,
    pub tls_ro: u32,
    pub tls_rw: u32,
}

impl Regs {
    pub fn new() -> Regs {
        // SAFETY : que des entiers.
        let mut r: Regs = unsafe { std::mem::zeroed() };
        r.zf = 1;
        r
    }
    pub fn apsr(&self) -> u32 {
        (self.nf & 0x8000_0000) | ((self.zf == 0) as u32) << 30 | (self.cf & 1) << 29 | self.vf >> 31 << 28 | (self.q & 1) << 27 | (self.ge & 15) << 16
    }
    pub fn set_nzcv(&mut self, v: u32) {
        self.nf = v & 0x8000_0000;
        self.zf = (v >> 30 & 1) ^ 1;
        self.cf = v >> 29 & 1;
        self.vf = (v >> 28 & 1) << 31;
    }
    pub fn s(&self, i: usize) -> u32 {
        (self.d[i / 2] >> (32 * (i & 1))) as u32
    }
    pub fn set_s(&mut self, i: usize, v: u32) {
        let sh = 32 * (i & 1);
        self.d[i / 2] = self.d[i / 2] & !(0xFFFF_FFFF << sh) | (v as u64) << sh;
    }
    /// Formes comparables : les indicateurs n'ont pas une écriture unique.
    pub fn normal(&self) -> Regs {
        let mut r = self.clone();
        let a = r.apsr();
        r.set_nzcv(a);
        r.q &= 1;
        r.qc = (r.qc != 0) as u32;
        r
    }
}

impl Default for Regs {
    fn default() -> Self {
        Regs::new()
    }
}

/// Entrée de la table des régions.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Slot {
    pub key: u64,
    pub f: u64,
}
pub const SLOTS: usize = 1 << 16;

#[repr(C, align(16))]
pub struct Cpu {
    pub s: Regs,
    pub mem: Mem,
    pub table: *mut Slot,
    pub helpers: [usize; 8],
    pub left: i32,
    pub event: u32,
    pub code: u32,
    /// Moniteur exclusif.
    pub ex_on: u32,
    pub ex_addr: u32,
    pub faulted: u32,
    pub fault_addr: u32,
    pub tmp: [u64; 4],
    /// Vérification : écritures (adresse, ancien octet).
    pub log: Vec<(u32, u8)>,
    pub logging: bool,
}

impl Cpu {
    pub fn new(mem: Mem) -> Cpu {
        Cpu { s: Regs::new(), mem, table: std::ptr::null_mut(), helpers: [0; 8], left: 0, event: 0, code: 0, ex_on: 0, ex_addr: 0, faulted: 0, fault_addr: 0, tmp: [0; 4], log: Vec::new(), logging: false }
    }
    pub fn fault(&mut self, a: u32) {
        // Le code traduit finit sa région : la faute est gardée à part jusqu'à son retour.
        if self.faulted == 0 {
            self.faulted = 1;
            self.fault_addr = a;
        }
        self.event = EV_FAULT;
        self.code = self.fault_addr;
    }
    /// Plage accessible ; sinon la faute est notée.
    pub fn check(&mut self, a: u32, n: u32) -> bool {
        let ok = self.mem.ok(a, n);
        if !ok {
            self.fault(a);
        }
        ok
    }
    pub fn note(&mut self, a: u32, n: u32) {
        if self.logging {
            for i in 0..n {
                let x = a.wrapping_add(i);
                self.log.push((x, self.mem.r8(x)));
            }
        }
    }
}
