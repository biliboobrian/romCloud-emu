//! Allegrex : état, mémoire et interpréteur de référence (essais et `--verify` seulement).
use super::vfpu;

pub const RAM_BASE: u32 = 0x0800_0000;
pub const VRAM_BASE: u32 = 0x0400_0000;
pub const VRAM_SIZE: u32 = 0x20_0000;
pub const SCRATCH_BASE: u32 = 0x0001_0000;
pub const SCRATCH_SIZE: u32 = 0x4000;

pub const EV_SYSCALL: u32 = 1;
pub const EV_BREAK: u32 = 2;
/// Code hors de la mémoire ou instruction inconnue.
pub const EV_BAD: u32 = 3;

/// Accès à la mémoire de la console (les tampons appartiennent à la machine).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Mem {
    pub ram: *mut u8,
    pub vram: *mut u8,
    pub scratch: *mut u8,
    pub ram_size: u32,
    pub pad: u32,
    /// Pages de la mémoire vidéo tenues par le processeur graphique (nul : aucune surveillance).
    pub watch: *const Watch,
}

/// Mémoire vidéo dont le contenu à jour est sur le processeur graphique : avant tout accès du programme ou du
/// noyau à une page marquée, `hook` y ramène les octets (voir `gpu`). Le GE garde une copie de `Mem` sans surveillance.
#[repr(C)]
pub struct Watch {
    /// Une marque par page de 4 Ko.
    pub pages: [u8; (VRAM_SIZE >> 12) as usize],
    /// (données, décalage, longueur, genre : 0 lecture, 1 lecture ou écriture, 2 écriture d'exactement ces octets)
    pub hook: unsafe fn(*mut u8, u32, u32, u8),
    pub data: *mut u8,
}

impl Mem {
    /// Accès du programme à [o, o + n) de la mémoire vidéo.
    #[cold]
    #[inline(never)]
    fn touch(&self, o: u32, n: u32, kind: u8) {
        // SAFETY : `watch` vit autant que la machine ; le rappel tourne sur le fil de l'émulation.
        unsafe {
            let w = &*self.watch;
            let last = (o + n.max(1) - 1).min(VRAM_SIZE - 1) >> 12;
            if (o >> 12..=last).any(|p| *w.pages.as_ptr().add(p as usize) != 0) {
                (w.hook)(w.data, o, n, kind);
            }
        }
    }

    /// Adresse en mémoire de l'appareil ; nul hors de la mémoire.
    #[inline]
    pub fn ptr(&self, addr: u32) -> *mut u8 {
        self.ptr_for(addr, true)
    }
    /// Adresse pour écrire exactement `n` octets (rien à ramener du processeur graphique pour une image qui les
    /// reprendra de la mémoire).
    #[inline]
    fn ptr_store(&self, addr: u32, n: u32) -> *mut u8 {
        let a = addr & 0x3FFF_FFFF;
        if !self.watch.is_null() && a.wrapping_sub(VRAM_BASE) < 0x80_0000 {
            self.touch(a & (VRAM_SIZE - 1), n, 2);
            // SAFETY : décalage borné par la taille de la mémoire vidéo.
            return unsafe { self.vram.add((a & (VRAM_SIZE - 1)) as usize) };
        }
        self.ptr_for(addr, true)
    }
    /// De même ; `write` : l'appelant peut écrire (sinon lecture seule : moins à ramener du processeur graphique).
    #[inline]
    pub fn ptr_for(&self, addr: u32, write: bool) -> *mut u8 {
        let a = addr & 0x3FFF_FFFF;
        let r = a.wrapping_sub(RAM_BASE);
        // SAFETY : décalages bornés par la taille des tampons (64 octets de marge à la fin).
        unsafe {
            if r < self.ram_size {
                self.ram.add(r as usize)
            } else if a.wrapping_sub(VRAM_BASE) < 0x80_0000 {
                if !self.watch.is_null() {
                    self.touch(a & (VRAM_SIZE - 1), 16, write as u8);
                }
                self.vram.add((a & (VRAM_SIZE - 1)) as usize)
            } else if a.wrapping_sub(SCRATCH_BASE) < SCRATCH_SIZE {
                self.scratch.add((a - SCRATCH_BASE) as usize)
            } else {
                std::ptr::null_mut()
            }
        }
    }
    pub fn valid(&self, addr: u32) -> bool {
        // Sans toucher à la mémoire : `ptr` ramènerait du processeur graphique une image dont rien n'est lu.
        self.room(addr) != 0
    }
    /// Plage [addr, addr + len) entièrement en mémoire.
    pub fn valid_range(&self, addr: u32, len: u32) -> bool {
        len == 0 || (self.valid(addr) && self.valid(addr.wrapping_add(len - 1)))
    }
    /// Octets encore disponibles à partir de `addr` dans sa zone.
    pub fn room(&self, addr: u32) -> u32 {
        let a = addr & 0x3FFF_FFFF;
        let r = a.wrapping_sub(RAM_BASE);
        if r < self.ram_size {
            self.ram_size - r
        } else if a.wrapping_sub(VRAM_BASE) < 0x80_0000 {
            VRAM_SIZE - (a & (VRAM_SIZE - 1))
        } else if a.wrapping_sub(SCRATCH_BASE) < SCRATCH_SIZE {
            SCRATCH_SIZE - (a - SCRATCH_BASE)
        } else {
            0
        }
    }
    /// Tranche limitée à ce qui existe.
    #[allow(clippy::mut_from_ref)]
    pub fn slice(&self, addr: u32, len: u32) -> &mut [u8] {
        let n = len.min(self.room(addr));
        if n == 0 {
            return &mut [];
        }
        if !self.watch.is_null() && (addr & 0x3FFF_FFFF).wrapping_sub(VRAM_BASE) < 0x80_0000 {
            self.touch(addr & (VRAM_SIZE - 1), n, 1);
        }
        // SAFETY : plage vérifiée par `room`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(addr), n as usize) }
    }
    #[inline]
    pub fn r8(&self, a: u32) -> u8 {
        let p = self.ptr_for(a, false);
        if p.is_null() {
            return 0;
        }
        unsafe { *p }
    }
    #[inline]
    pub fn r16(&self, a: u32) -> u16 {
        let p = self.ptr_for(a, false);
        if p.is_null() {
            return 0;
        }
        unsafe { (p as *const u16).read_unaligned() }
    }
    #[inline]
    pub fn r32(&self, a: u32) -> u32 {
        let p = self.ptr_for(a, false);
        if p.is_null() {
            return 0;
        }
        unsafe { (p as *const u32).read_unaligned() }
    }
    pub fn r64(&self, a: u32) -> u64 {
        self.r32(a) as u64 | (self.r32(a.wrapping_add(4)) as u64) << 32
    }
    #[inline]
    pub fn w8(&self, a: u32, v: u8) {
        let p = self.ptr_store(a, 1);
        if !p.is_null() {
            unsafe { *p = v }
        }
    }
    #[inline]
    pub fn w16(&self, a: u32, v: u16) {
        let p = self.ptr_store(a, 2);
        if !p.is_null() {
            unsafe { (p as *mut u16).write_unaligned(v) }
        }
    }
    #[inline]
    pub fn w32(&self, a: u32, v: u32) {
        let p = self.ptr_store(a, 4);
        if !p.is_null() {
            unsafe { (p as *mut u32).write_unaligned(v) }
        }
    }
    pub fn w64(&self, a: u32, v: u64) {
        self.w32(a, v as u32);
        self.w32(a.wrapping_add(4), (v >> 32) as u32);
    }
    /// Chaîne terminée par zéro (None si l'adresse est invalide).
    pub fn cstr(&self, a: u32) -> Option<String> {
        if !self.valid(a) {
            return None;
        }
        let s = self.slice(a, 0x10000);
        let n = s.iter().position(|&c| c == 0).unwrap_or(s.len());
        Some(String::from_utf8_lossy(&s[..n]).into_owned())
    }
    pub fn write(&self, a: u32, data: &[u8]) {
        let d = self.slice(a, data.len() as u32);
        let n = d.len();
        d.copy_from_slice(&data[..n]);
    }
    /// Chaîne écrite dans un champ de `len` octets, complétée par des zéros.
    pub fn write_str(&self, a: u32, s: &str, len: usize) {
        let mut b = vec![0u8; len];
        let n = s.len().min(len.saturating_sub(1));
        b[..n].copy_from_slice(&s.as_bytes()[..n]);
        self.write(a, &b);
    }
}

pub const N_HELPERS: usize = 10;

/// Registres d'un fil d'exécution (gardés à part pour chaque fil).
#[derive(Clone)]
#[repr(C, align(16))]
pub struct Regs {
    /// Registres de la VFPU rangés par matrice, colonne puis ligne : une colonne est contiguë.
    pub v: [u32; 128],
    /// PFXS, PFXT, PFXD, CC, INF4, RSV5, RSV6, REV, RCX0-7.
    pub vc: [u32; 16],
    pub r: [u32; 32],
    pub f: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    pub pc: u32,
    /// Mode et drapeaux de la FPU, sans la condition.
    pub fcr31: u32,
    pub fcond: u32,
    pub ll: u32,
    /// Préfixes de la VFPU différents des valeurs par défaut.
    pub pfx: u32,
    pub pad: u32,
}

impl Regs {
    pub fn new() -> Regs {
        let mut s = Regs { v: [0x7F80_0001; 128], vc: [0; 16], r: [0; 32], f: [0x7F80_0001; 32], hi: 0, lo: 0, pc: 0, fcr31: 0xE00, fcond: 0, ll: 0, pfx: 0, pad: 0 };
        s.vc[0] = 0xE4;
        s.vc[1] = 0xE4;
        s.vc[3] = 0x3F;
        s.vc[7] = 0x7772_CEAB;
        s.vc[8..16].copy_from_slice(&[0x3F80_0001, 0x3F80_0002, 0x3F80_0004, 0x3F80_0008, 0x3F80_0000, 0x3F80_0000, 0x3F80_0000, 0x3F80_0000]);
        s
    }
}

/// État vu par le code traduit.
#[repr(C, align(16))]
pub struct Cpu {
    pub s: Regs,
    pub mem: Mem,
    /// Table des blocs (un pointeur par mot de RAM) pour le mode courant de la FPU.
    pub table: *mut usize,
    pub helpers: [usize; N_HELPERS],
    /// Instructions restantes avant de rendre la main.
    pub left: i32,
    pub event: u32,
    /// Code de l'appel système en attente.
    pub code: u32,
    pub pad: u32,
    /// Quatre mots échangés avec la mémoire hors de la RAM.
    pub tmp: [u32; 4],
    /// COP0 (registres et registres de contrôle) et autorisation des interruptions (mfic, mtic).
    pub c0: [u32; 32],
    pub c0c: [u32; 32],
    pub ic: u32,
    /// FCR31 vient d'être lu ou écrit : ses drapeaux sont suivis pendant un moment.
    pub track: u32,
    /// Une comparaison c.cond vient d'être exécutée en séquence ; condition d'avant.
    pub cmp: Option<u32>,
    /// Écritures du bloc en cours (mode vérification) : adresse, taille, ancienne valeur.
    pub log: Vec<(u32, u32, u32)>,
}

impl Cpu {
    pub fn new(mem: Mem) -> Cpu {
        Cpu { s: Regs::new(), mem, table: std::ptr::null_mut(), helpers: [0; N_HELPERS], left: 0, event: 0, code: 0, pad: 0, tmp: [0; 4], c0: [0; 32], c0c: [0; 32], ic: 1, track: 0, cmp: None, log: Vec::new() }
    }
}

// --- Mode de calcul de l'appareil ---

/// Mode de calcul : bits 0-1 arrondi du MIPS (0 proche, 1 zéro, 2 haut, 3 bas), bit 2 dénormalisés à zéro.
#[inline]
pub fn set_fp_mode(mode: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        let rc = [0u32, 3, 2, 1][(mode & 3) as usize];
        let v: u32 = 0x1F80 | rc << 13 | if mode & 4 != 0 { 0x8040 } else { 0 };
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, readonly)) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let rc = [0u64, 3, 1, 2][(mode & 3) as usize];
        let v: u64 = rc << 22 | if mode & 4 != 0 { 1 << 24 } else { 0 };
        unsafe { std::arch::asm!("msr fpcr, {}", in(reg) v, options(nostack, nomem)) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = mode;
}

/// Mode du code traduit : arrondi au plus proche, dénormalisés à zéro (comme la VFPU).
pub const FP_JIT: u32 = 4;

pub const FOP_ADD: u32 = 0;
pub const FOP_SUB: u32 = 1;
pub const FOP_MUL: u32 = 2;
pub const FOP_DIV: u32 = 3;
pub const FOP_SQRT: u32 = 4;

/// Exceptions (mêmes positions que les drapeaux de FCR31, décalés de 2) : I 1, U 2, O 4, Z 8, V 16.
pub const X_I: u32 = 1;
pub const X_U: u32 = 2;
pub const X_O: u32 = 4;
pub const X_Z: u32 = 8;
pub const X_V: u32 = 16;

/// Exceptions de l'appareil depuis `set_fp_mode` (qui les remet à zéro).
#[inline]
fn fp_flags() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        let mut v: u32 = 0;
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack)) }
        (v & 1) << 4 | (v >> 2 & 1) << 3 | (v >> 3 & 1) << 2 | (v >> 4 & 1) << 1 | v >> 5 & 1
    }
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        unsafe { std::arch::asm!("mrs {}, fpsr", out(reg) v, options(nostack)) }
        let v = v as u32;
        (v & 1) << 4 | (v >> 1 & 1) << 3 | (v >> 2 & 1) << 2 | (v >> 3 & 1) << 1 | v >> 4 & 1
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    0
}

fn is_nan(v: u32) -> bool {
    v & 0x7FFF_FFFF > 0x7F80_0000
}

/// Opération exacte de la FPU dans le mode de FCR31 : résultat et exceptions. Laisse l'appareil dans le
/// mode du code traduit.
pub fn fpu_op(kind: u32, a: u32, b: u32, fcr31: u32) -> (u32, u32) {
    use std::hint::black_box;
    // Un opérande NaN est rendu tel quel (devenu silencieux) et signale une opération invalide.
    if is_nan(a) {
        return (a | 0x40_0000, X_V);
    }
    if kind != FOP_SQRT && is_nan(b) {
        return (b | 0x40_0000, X_V);
    }
    let fs = fcr31 & 0x0100_0000 != 0;
    // FS : une somme avec zéro rend l'autre opérande tel quel, même dénormalisé.
    if fs && kind <= 1 && (a << 1 == 0 || b << 1 == 0) && a << 1 != b << 1 {
        return (if b << 1 == 0 { a } else { b ^ kind << 31 }, 0);
    }
    set_fp_mode(fcr31 & 3);
    let (x, y) = (black_box(f32::from_bits(a)), black_box(f32::from_bits(b)));
    let r = black_box(match kind {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        3 => x / y,
        _ => x.sqrt(),
    })
    .to_bits();
    let mut x_flags = fp_flags();
    let mut out = r;
    if is_nan(r) {
        out = 0x7FC0_0000;
    } else if fs && r << 1 != 0 {
        // FS : un résultat trop petit avant l'arrondi devient un zéro de son signe, quel que soit l'arrondi.
        let mut tiny = r & 0x7F80_0000 == 0;
        if r & 0x7FFF_FFFF == 0x0080_0000 && (kind == 2 || kind == 3) {
            set_fp_mode(1);
            let t = black_box(if kind == 2 { x * y } else { x / y }).to_bits();
            tiny = t & 0x7F80_0000 == 0;
        }
        if tiny {
            out = r & 0x8000_0000;
            x_flags |= X_U | X_I;
        }
    }
    set_fp_mode(FP_JIT);
    (out, x_flags)
}

/// Même résultat que `fpu_op` au plus proche sans FS ; les résultats nuls courants sans changer de mode.
pub fn fpu_near(kind: u32, a: u32, b: u32) -> u32 {
    let normal = |v: u32| v & 0x7F80_0000 != 0 && v & 0x7F80_0000 != 0x7F80_0000;
    let zero = |v: u32| v << 1 == 0;
    match kind {
        2 if (zero(a) && (normal(b) || zero(b))) || (zero(b) && normal(a)) => (a ^ b) & 0x8000_0000,
        3 if zero(a) && normal(b) => (a ^ b) & 0x8000_0000,
        0 | 1 => {
            let b0 = b;
            let b = b ^ (kind & 1) << 31;
            if zero(a) && zero(b) {
                a & b
            } else if normal(a) && b == a ^ 0x8000_0000 {
                0
            } else if zero(a) && normal(b) {
                b
            } else if zero(b) && normal(a) {
                a
            } else {
                fpu_op(kind, a, b0, 0).0
            }
        }
        FOP_SQRT if zero(a) => a,
        _ => fpu_op(kind, a, b, 0).0,
    }
}

/// Exceptions d'une opération notées dans FCR31 : cause remplacée, drapeaux cumulés.
pub fn fpu_flags(s: &mut Regs, x: u32) {
    s.fcr31 = s.fcr31 & !0x1_F000 | x << 12 | x << 2;
}

/// Conversion en entier ; mode : 0 proche, 1 zéro, 2 haut, 3 bas. Résultat et exceptions.
pub fn cvt_w(v: u32, mode: u32) -> (u32, u32) {
    if is_nan(v) {
        return (0x7FFF_FFFF, X_V);
    }
    let neg = v >> 31 != 0;
    let e = ((v >> 23) & 0xFF) as i32;
    if e == 0 {
        // Dénormalisés (l'appareil peut les mettre à zéro) : arrondi à la main.
        if v << 1 == 0 {
            return (0, 0);
        }
        let r = match mode {
            2 if !neg => 1,
            3 if neg => u32::MAX,
            _ => 0,
        };
        return (r, X_I);
    }
    let x = f32::from_bits(v) as f64;
    let r = match mode {
        0 => x.round_ties_even(),
        1 => x.trunc(),
        2 => x.ceil(),
        _ => x.floor(),
    };
    if r >= 2147483648.0 {
        (0x7FFF_FFFF, X_V)
    } else if r < -2147483648.0 {
        (0x8000_0000, X_V)
    } else {
        (r as i32 as u32, (r != x) as u32 * X_I)
    }
}

/// Entier en flottant, dans le mode d'arrondi de FCR31.
pub fn cvt_s(v: u32, fcr31: u32) -> (u32, u32) {
    let n = (v as i32).unsigned_abs();
    let neg = (v >> 31) << 31;
    if n == 0 {
        return (0, 0);
    }
    let top = 31 - n.leading_zeros();
    let e = top + 127;
    if top <= 23 {
        return (neg | e << 23 | (n << (23 - top)) & 0x7F_FFFF, 0);
    }
    let sh = top - 23;
    let (q, rem, half) = (n >> sh, n & ((1 << sh) - 1), 1u32 << (sh - 1));
    let up = match fcr31 & 3 {
        0 => rem > half || (rem == half && q & 1 != 0),
        1 => false,
        2 => neg == 0 && rem != 0,
        _ => neg != 0 && rem != 0,
    };
    // Une retenue passe d'elle-même dans l'exposant.
    ((neg | (e << 23)).wrapping_add((q & 0x7F_FFFF) + up as u32), (rem != 0) as u32 * X_I)
}

/// Comparaison de la FPU (bits 0-3 de l'instruction).
pub fn fpu_cmp(cond: u32, a: u32, b: u32) -> (bool, u32) {
    if is_nan(a) || is_nan(b) {
        let quiet = |v: u32| !is_nan(v) || v & 0x40_0000 != 0;
        let x = if cond & 8 != 0 || !quiet(a) || !quiet(b) { X_V } else { 0 };
        return (cond & 1 != 0, x);
    }
    // Comparaison entière : exacte aussi pour les dénormalisés.
    let key = |v: u32| if v >> 31 != 0 { -((v & 0x7FFF_FFFF) as i32) } else { v as i32 };
    ((cond & 2 != 0 && key(a) == key(b)) || (cond & 4 != 0 && key(a) < key(b)), 0)
}

pub fn div(a: u32, b: u32) -> (u32, u32) {
    let (x, y) = (a as i32, b as i32);
    if y == 0 {
        (if x < 0 { 1 } else { u32::MAX }, a)
    } else if a == 0x8000_0000 && b == u32::MAX {
        (0x8000_0000, 0)
    } else {
        ((x / y) as u32, (x % y) as u32)
    }
}

pub fn divu(a: u32, b: u32) -> (u32, u32) {
    if b == 0 {
        (if a > 0xFFFF { u32::MAX } else { 0xFFFF }, a)
    } else {
        (a / b, a % b)
    }
}

/// Instruction de saut (avec créneau de retard).
pub fn is_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 8 | 9),
        1 => matches!((op >> 16) & 31, 0..=3 | 16..=19),
        2..=7 | 20..=23 => true,
        17 | 18 => (op >> 21) & 31 == 8,
        _ => false,
    }
}

/// Comparaison de la FPU (c.cond.s).
pub fn is_compare(op: u32) -> bool {
    op >> 21 == 17 << 5 | 16 && op & 63 >= 48
}

/// Saut « likely » : créneau annulé si le saut n'est pas pris.
pub fn is_likely(op: u32) -> bool {
    match op >> 26 {
        1 => (op >> 16) & 2 != 0,
        20..=23 => true,
        17 | 18 => (op >> 16) & 2 != 0,
        _ => false,
    }
}

pub fn fcr31_read(s: &Regs) -> u32 {
    s.fcr31 & !0x0080_0000 | s.fcond << 23
}

pub fn fcr31_write(s: &mut Regs, v: u32) {
    s.fcr31 = v & 0x0101_FFFF;
    s.fcond = (v >> 23) & 1;
}

impl Cpu {
    #[inline]
    fn set(&mut self, r: usize, v: u32) {
        if r != 0 {
            self.s.r[r] = v;
        }
    }

    /// Condition, cible et registre de retour d'un saut en `pc` ; `old` : condition de la FPU d'avant une
    /// comparaison qui précède immédiatement (pas encore visible).
    fn eval_branch(&self, op: u32, pc: u32, old: Option<u32>) -> (bool, u32, Option<usize>) {
        let rs = self.s.r[((op >> 21) & 31) as usize];
        let rt = self.s.r[((op >> 16) & 31) as usize];
        let near = pc.wrapping_add(4).wrapping_add(((op & 0xFFFF) as u16 as i16 as i32 as u32) << 2);
        let far = (pc.wrapping_add(4) & 0xF000_0000) | (op & 0x03FF_FFFF) << 2;
        let mut link = None;
        let (taken, target) = match op >> 26 {
            0 => {
                if op & 63 == 9 {
                    link = Some(((op >> 11) & 31) as usize);
                }
                (true, rs & !3)
            }
            1 => {
                let k = (op >> 16) & 31;
                if k & 16 != 0 {
                    link = Some(31);
                }
                (if k & 1 != 0 { rs as i32 >= 0 } else { (rs as i32) < 0 }, near)
            }
            2 => (true, far),
            3 => {
                link = Some(31);
                (true, far)
            }
            4 | 20 => (rs == rt, near),
            5 | 21 => (rs != rt, near),
            6 | 22 => (rs as i32 <= 0, near),
            7 | 23 => (rs as i32 > 0, near),
            17 => ((old.unwrap_or(self.s.fcond) != 0) == (op & 0x1_0000 != 0), near),
            _ => ((self.s.vc[3] >> ((op >> 18) & 7) & 1 != 0) == (op & 0x1_0000 != 0), near),
        };
        (taken, target, link)
    }

    /// Exécute une instruction (et son créneau de retard pour un saut) ; rend le nombre d'instructions.
    pub fn step(&mut self) -> u32 {
        let pc = self.s.pc;
        let op = self.mem.r32(pc);
        let old = self.cmp.take();
        if !is_branch(op) {
            self.s.pc = pc.wrapping_add(4);
            if is_compare(op) {
                self.cmp = Some(self.s.fcond);
            }
            self.exec(op, pc);
            return 1;
        }
        let (taken, target, link) = self.eval_branch(op, pc, old);
        if let Some(r) = link {
            self.set(r, pc.wrapping_add(8));
        }
        let spc = pc.wrapping_add(4);
        let slot = self.mem.r32(spc);
        if is_branch(slot) {
            return self.step_double(op, pc, taken, target, slot);
        }
        if !taken && is_likely(op) {
            self.s.pc = pc.wrapping_add(8);
            return 1;
        }
        self.s.pc = if taken { target } else { pc.wrapping_add(8) };
        self.exec(slot, spc);
        2
    }

    /// Saut dans le créneau d'un autre (règles relevées sur la console).
    fn step_double(&mut self, outer: u32, pc: u32, taken: bool, target: u32, inner: u32) -> u32 {
        let spc = pc.wrapping_add(4);
        let jump = |op: u32| matches!(op >> 26, 0 | 2 | 3);
        if !taken {
            if !is_likely(outer) {
                // Le second saut s'exécute normalement, avec son propre créneau.
                self.s.pc = spc;
                return 1;
            }
            // Annulé ; un saut inconditionnel saute quand même, sans poser l'adresse de retour.
            self.s.pc = pc.wrapping_add(8);
            if jump(inner) {
                let (_, t, _) = self.eval_branch(inner, spc, None);
                let d = self.mem.r32(pc.wrapping_add(8));
                self.s.pc = t;
                if !is_branch(d) {
                    self.exec(d, pc.wrapping_add(8));
                }
            }
            return 2;
        }
        let (t2, to, link) = self.eval_branch(inner, spc, None);
        if let Some(r) = link {
            // Retour : la cible du premier si c'est un saut, sinon après le second et son créneau.
            self.set(r, if jump(outer) { target } else { spc.wrapping_add(8) });
        }
        self.s.pc = if t2 && (jump(outer) || !jump(inner)) { to } else { target };
        2
    }

    /// Instruction sans saut.
    pub fn exec(&mut self, op: u32, pc: u32) {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let (s, t) = (self.s.r[rs], self.s.r[rt]);
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i32 as u32;
        let addr = s.wrapping_add(simm);
        match op >> 26 {
            0 => match op & 63 {
                0 => self.set(rd, t << sa),
                2 => self.set(rd, if rs & 1 != 0 { t.rotate_right(sa) } else { t >> sa }),
                3 => self.set(rd, (t as i32 >> sa) as u32),
                4 => self.set(rd, t << (s & 31)),
                6 => self.set(rd, if sa & 1 != 0 { t.rotate_right(s & 31) } else { t >> (s & 31) }),
                7 => self.set(rd, (t as i32 >> (s & 31)) as u32),
                10 => {
                    if t == 0 {
                        self.set(rd, s)
                    }
                }
                11 => {
                    if t != 0 {
                        self.set(rd, s)
                    }
                }
                12 => {
                    self.event = EV_SYSCALL;
                    self.code = op >> 6 & 0xF_FFFF;
                }
                13 => {
                    self.event = EV_BREAK;
                    self.code = op >> 6 & 0xF_FFFF;
                }
                15 => {}
                16 => self.set(rd, self.s.hi),
                17 => self.s.hi = s,
                18 => self.set(rd, self.s.lo),
                19 => self.s.lo = s,
                22 => self.set(rd, s.leading_zeros()),
                23 => self.set(rd, s.leading_ones()),
                24 => self.hilo((s as i32 as i64 * t as i32 as i64) as u64),
                25 => self.hilo(s as u64 * t as u64),
                26 => (self.s.lo, self.s.hi) = div(s, t),
                27 => (self.s.lo, self.s.hi) = divu(s, t),
                28 => self.hilo(self.acc().wrapping_add((s as i32 as i64 * t as i32 as i64) as u64)),
                29 => self.hilo(self.acc().wrapping_add(s as u64 * t as u64)),
                32 | 33 => self.set(rd, s.wrapping_add(t)),
                34 | 35 => self.set(rd, s.wrapping_sub(t)),
                36 => self.set(rd, s & t),
                37 => self.set(rd, s | t),
                38 => self.set(rd, s ^ t),
                39 => self.set(rd, !(s | t)),
                42 => self.set(rd, ((s as i32) < t as i32) as u32),
                43 => self.set(rd, (s < t) as u32),
                44 => self.set(rd, (s as i32).max(t as i32) as u32),
                45 => self.set(rd, (s as i32).min(t as i32) as u32),
                46 => self.hilo(self.acc().wrapping_sub((s as i32 as i64 * t as i32 as i64) as u64)),
                47 => self.hilo(self.acc().wrapping_sub(s as u64 * t as u64)),
                _ => {}
            },
            8 | 9 => self.set(rt, addr),
            10 => self.set(rt, ((s as i32) < simm as i32) as u32),
            11 => self.set(rt, (s < simm) as u32),
            12 => self.set(rt, s & imm),
            13 => self.set(rt, s | imm),
            14 => self.set(rt, s ^ imm),
            15 => self.set(rt, imm << 16),
            16 => match rs {
                0 => self.set(rt, self.c0[rd]),
                2 => self.set(rt, self.c0c[rd]),
                4 => self.c0[rd] = t,
                6 => self.c0c[rd] = t,
                16..=31 if op & 63 == 24 => {
                    // eret : ErrorEPC si ERL, sinon EPC ; l'instruction suivante n'est pas exécutée.
                    if self.c0[12] & 4 != 0 {
                        self.s.pc = self.c0[30];
                        self.c0[12] &= !4;
                    } else {
                        self.s.pc = self.c0[14];
                        self.c0[12] &= !2;
                    }
                    self.s.ll = 0;
                }
                _ => {}
            },
            17 => self.cop1(op, rs, rt),
            18 => match rs {
                3 => {
                    let i = (op & 0xFF) as usize;
                    let v = vfpu::read_mfv(&self.s, i);
                    self.set(rt, v);
                }
                7 => vfpu::write_mtv(&mut self.s, (op & 0xFF) as usize, t),
                _ => {}
            },
            28 => match op & 63 {
                36 => self.set(rt, self.ic),
                38 => self.ic = t,
                _ => {}
            },
            31 => match op & 63 {
                0 => {
                    let size = rd as u32 + 1;
                    self.set(rt, (s >> sa) & mask(size));
                }
                4 => {
                    let msb = rd as u32;
                    if msb >= sa {
                        let m = mask(msb - sa + 1);
                        self.set(rt, t & !(m << sa) | (s & m) << sa);
                    }
                }
                32 => self.set(rd, bshfl(sa, t)),
                _ => {}
            },
            32 => self.set(rt, self.mem.r8(addr) as i8 as i32 as u32),
            33 => self.set(rt, self.mem.r16(addr) as i16 as i32 as u32),
            34 => {
                let w = self.mem.r32(addr & !3);
                let k = (addr & 3) * 8;
                self.set(rt, w << (24 - k) | t & mask(24 - k));
            }
            35 => self.set(rt, self.mem.r32(addr)),
            36 => self.set(rt, self.mem.r8(addr) as u32),
            37 => self.set(rt, self.mem.r16(addr) as u32),
            38 => {
                let w = self.mem.r32(addr & !3);
                let k = (addr & 3) * 8;
                self.set(rt, w >> k | t & !(u32::MAX >> k));
            }
            40 => self.mem.w8(addr, t as u8),
            41 => self.mem.w16(addr, t as u16),
            42 => {
                let k = (addr & 3) * 8;
                let w = self.mem.r32(addr & !3);
                self.mem.w32(addr & !3, w & !(u32::MAX >> (24 - k)) | t >> (24 - k));
            }
            43 => self.mem.w32(addr, t),
            46 => {
                let k = (addr & 3) * 8;
                let w = self.mem.r32(addr & !3);
                self.mem.w32(addr & !3, w & mask(k) | t << k);
            }
            47 => {
                // CACHE : la mémoire est toujours cohérente ; invalidation du code = fin de bloc.
                if (op >> 16) & 31 == 8 {
                    self.event = EV_SYSCALL;
                    self.code = super::SYS_ICACHE;
                }
            }
            48 => {
                self.s.ll = 1;
                self.set(rt, self.mem.r32(addr));
            }
            49 => self.s.f[rt] = self.mem.r32(addr),
            56 => {
                if self.s.ll != 0 {
                    self.mem.w32(addr, t);
                }
                self.set(rt, self.s.ll);
            }
            57 => self.mem.w32(addr, self.s.f[rt]),
            50 | 53 | 54 | 58 | 61 | 62 => vfpu::load_store(&mut self.s, &self.mem, op),
            24 | 25 | 27 | 52 | 55 | 60 => vfpu::exec(&mut self.s, op),
            63 => {}
            _ => {
                let _ = pc;
            }
        }
    }

    fn acc(&self) -> u64 {
        (self.s.hi as u64) << 32 | self.s.lo as u64
    }
    fn hilo(&mut self, v: u64) {
        self.s.hi = (v >> 32) as u32;
        self.s.lo = v as u32;
    }

    fn cop1(&mut self, op: u32, rs: usize, rt: usize) {
        let fs = ((op >> 11) & 31) as usize;
        let fd = ((op >> 6) & 31) as usize;
        match rs {
            0 => self.set(rt, self.s.f[fs]),
            2 => {
                if fs == 31 {
                    self.track = 1;
                }
                let v = match fs {
                    31 => fcr31_read(&self.s),
                    0 => 0x3351,
                    _ => 0,
                };
                self.set(rt, v);
            }
            4 => self.s.f[fs] = self.s.r[rt],
            6 => {
                if fs == 31 {
                    let v = self.s.r[rt];
                    self.track = 1;
                    fcr31_write(&mut self.s, v);
                }
            }
            16 => {
                let (a, b) = (self.s.f[fs], self.s.f[rt]);
                let m = self.s.fcr31;
                let (r, x) = match op & 63 {
                    k @ 0..=3 => fpu_op(k, a, b, m),
                    4 => fpu_op(FOP_SQRT, a, 0, m),
                    5 => return self.s.f[fd] = a & 0x7FFF_FFFF,
                    6 => return self.s.f[fd] = a,
                    7 => return self.s.f[fd] = a ^ 0x8000_0000,
                    k @ 12..=15 => cvt_w(a, k - 12),
                    36 => cvt_w(a, m & 3),
                    c @ 48..=63 => {
                        let (r, x) = fpu_cmp(c & 15, a, b);
                        self.s.fcond = r as u32;
                        return fpu_flags(&mut self.s, x);
                    }
                    _ => return,
                };
                self.s.f[fd] = r;
                fpu_flags(&mut self.s, x);
            }
            20 => {
                if op & 63 == 32 {
                    let (r, x) = cvt_s(self.s.f[fs], self.s.fcr31);
                    self.s.f[fd] = r;
                    fpu_flags(&mut self.s, x);
                }
            }
            _ => {}
        }
    }
}

pub fn mask(n: u32) -> u32 {
    if n >= 32 {
        u32::MAX
    } else {
        (1 << n) - 1
    }
}

/// wsbh, wsbw, seb, bitrev, seh selon le champ `sa`.
pub fn bshfl(sa: u32, t: u32) -> u32 {
    match sa {
        0..=15 => {
            if sa & 1 != 0 {
                t.swap_bytes()
            } else {
                (t & 0x00FF_00FF) << 8 | (t >> 8) & 0x00FF_00FF
            }
        }
        16..=19 => t as i8 as i32 as u32,
        24..=27 => t as i16 as i32 as u32,
        _ => t.reverse_bits(),
    }
}
