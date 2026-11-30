//! R3000A : état du processeur, exceptions, COP0, et interpréteur de référence (essais, `--verify`).
//!
//! Créneau de chargement : la valeur lue n'arrive dans son registre qu'après l'instruction suivante
//! (`ld_reg`, `ld_val` : chargement en attente entre deux blocs). Créneau de saut : `in_slot` (bit 0 :
//! l'instruction en `pc` est un créneau, bit 1 : saut pris) et `next_pc`, sa suite.
use super::gte::{self, Gte};

pub const EXC_INT: u32 = 0;
pub const EXC_ADEL: u32 = 4;
pub const EXC_ADES: u32 = 5;
pub const EXC_IBE: u32 = 6;
pub const EXC_DBE: u32 = 7;
pub const EXC_SYS: u32 = 8;
pub const EXC_BP: u32 = 9;
pub const EXC_RI: u32 = 10;
pub const EXC_CPU: u32 = 11;
pub const EXC_OV: u32 = 12;

pub const HI: usize = 32;
pub const LO: usize = 33;
pub const BADV: usize = 8;
pub const SR: usize = 12;
pub const CAUSE: usize = 13;
pub const EPC: usize = 14;
pub const TAR: usize = 6;

/// Cycles comptés en plus pour une lecture (mémoire vive) ; les autres zones corrigent.
pub const LOAD_EXTRA: u32 = 4;

pub const N_HELPERS: usize = 8;

#[repr(C)]
#[derive(Clone)]
pub struct Cpu {
    /// 0-31 : registres généraux ; 32 HI, 33 LO.
    pub gpr: [u32; 34],
    pub pc: u32,
    pub next_pc: u32,
    pub in_slot: u32,
    pub ld_reg: u32,
    pub ld_val: u32,
    /// Cycles avant la prochaine échéance de la machine.
    pub left: i32,
    pub cop0: [u32; 16],
    pub gte: Gte,
    pub ram: *mut u8,
    pub scratch: *mut u8,
    /// Un octet par ligne de 64 octets de mémoire vive : contient du code traduit.
    pub lines: *const u8,
    /// Tables de blocs par tranche de 1 Mo d'adresses.
    pub banks: *const *const usize,
    pub gte_table: *const usize,
    pub helpers: [usize; N_HELPERS],
    /// Zone de débordement des appels (inutile, gardée à zéro) : compte des blocs en mode profil.
    pub blocks: u64,
}

pub mod offsets {
    use super::Cpu;
    pub const GPR: i32 = 0;
    pub const PC: i32 = std::mem::offset_of!(Cpu, pc) as i32;
    pub const NEXT_PC: i32 = std::mem::offset_of!(Cpu, next_pc) as i32;
    pub const IN_SLOT: i32 = std::mem::offset_of!(Cpu, in_slot) as i32;
    pub const LD_REG: i32 = std::mem::offset_of!(Cpu, ld_reg) as i32;
    pub const LD_VAL: i32 = std::mem::offset_of!(Cpu, ld_val) as i32;
    pub const LEFT: i32 = std::mem::offset_of!(Cpu, left) as i32;
    pub const COP0: i32 = std::mem::offset_of!(Cpu, cop0) as i32;
    pub const GTE: i32 = std::mem::offset_of!(Cpu, gte) as i32;
    pub const RAM: i32 = std::mem::offset_of!(Cpu, ram) as i32;
    pub const SCRATCH: i32 = std::mem::offset_of!(Cpu, scratch) as i32;
    pub const LINES: i32 = std::mem::offset_of!(Cpu, lines) as i32;
    pub const BANKS: i32 = std::mem::offset_of!(Cpu, banks) as i32;
    pub const GTE_TABLE: i32 = std::mem::offset_of!(Cpu, gte_table) as i32;
    pub const HELPERS: i32 = std::mem::offset_of!(Cpu, helpers) as i32;
}

/// Mémoire vue par le processeur. Genres de lecture : 0 LB, 1 LBU, 2 LH, 3 LHU, 4 LW ; d'écriture :
/// 0 SB, 1 SH, 2 SW (valeur entière du registre). `cyc` : cycles du bloc déjà passés.
pub trait Mem {
    fn fetch(&mut self, pc: u32) -> Option<u32>;
    /// None : erreur de bus. `left` peut être corrigé (zones plus lentes ou plus rapides que la RAM).
    fn load(&mut self, cpu: &mut Cpu, a: u32, kind: u32, cyc: u32) -> Option<u32>;
    /// Bit 0 : erreur de bus ; bit 1 : code traduit réécrit.
    fn store(&mut self, cpu: &mut Cpu, a: u32, v: u32, kind: u32, cyc: u32) -> u32;
    /// SR ou CAUSE changé (interruption peut-être à prendre, cache isolé…).
    fn status_changed(&mut self, cpu: &mut Cpu, cyc: u32);
}

impl Default for Cpu {
    fn default() -> Self {
        let mut c = Cpu {
            gpr: [0; 34],
            pc: 0xBFC0_0000,
            next_pc: 0,
            in_slot: 0,
            ld_reg: 0,
            ld_val: 0,
            left: 0,
            cop0: [0; 16],
            gte: Gte::default(),
            ram: std::ptr::null_mut(),
            scratch: std::ptr::null_mut(),
            lines: std::ptr::null(),
            banks: std::ptr::null(),
            gte_table: gte::TABLE.as_ptr() as *const usize,
            helpers: [0; N_HELPERS],
            blocks: 0,
        };
        c.cop0[15] = 2;
        c.cop0[SR] = 0x0040_0000;
        c
    }
}

/// Durées : même compte pour l'interpréteur et le traducteur (remis à zéro à chaque bloc).
#[derive(Clone, Copy, Default)]
pub struct Timing {
    pub cyc: u32,
    muldiv: u32,
    gte: u32,
}

impl Timing {
    /// Compte l'instruction `op` ; `fetch` : durée de sa lecture.
    #[inline]
    pub fn account(&mut self, op: u32, fetch: u32) {
        self.cyc += fetch;
        match op >> 26 {
            0 => match op & 63 {
                16 | 18 => self.cyc = self.cyc.max(self.muldiv),
                24 | 25 => self.muldiv = self.cyc + 8,
                26 | 27 => self.muldiv = self.cyc + 36,
                _ => {}
            },
            18 => {
                self.cyc = self.cyc.max(self.gte);
                if op & (1 << 25) != 0 {
                    self.gte = self.cyc + gte::cycles(op) - 1;
                }
            }
            50 | 58 => {
                self.cyc = self.cyc.max(self.gte);
                if op >> 26 == 50 {
                    self.cyc += LOAD_EXTRA;
                }
            }
            32..=38 => self.cyc += LOAD_EXTRA,
            _ => {}
        }
    }
}

/// Durée de lecture d'une instruction en `pc` (mémoire avec cache : 1 cycle).
pub fn fetch_cost(pc: u32) -> u32 {
    if pc >> 29 == 5 {
        if pc & 0x1FFF_FFFF >= 0x1FC0_0000 {
            24
        } else {
            5
        }
    } else {
        1
    }
}

pub fn is_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 8 | 9),
        1..=7 => true,
        _ => false,
    }
}

/// Instructions après lesquelles un bloc s'arrête (COP0 : interruptions, cache isolé).
pub fn ends_block(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 12 | 13),
        16 => {
            let rs = (op >> 21) & 31;
            rs == 4 || rs >= 16
        }
        _ => false,
    }
}

/// Résultat d'une instruction de l'interpréteur.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Next,
    Exception,
    /// Code traduit réécrit par cette instruction.
    CodeWritten,
}

impl Cpu {
    /// Prend l'exception `code` pour l'instruction en `pc`.
    pub fn exception(&mut self, code: u32, pc: u32, slot: u32, target: u32, ce: u32) {
        let mut cause = self.cop0[CAUSE] & 0xFF00 | code << 2 | ce << 28;
        if slot & 1 != 0 {
            cause |= 1 << 31;
            if slot & 2 != 0 {
                cause |= 1 << 30;
            }
            self.cop0[TAR] = target;
            self.cop0[EPC] = pc.wrapping_sub(4);
        } else {
            self.cop0[EPC] = pc;
        }
        self.cop0[CAUSE] = cause;
        let sr = self.cop0[SR];
        self.cop0[SR] = sr & !0x3F | (sr << 2) & 0x3F;
        self.pc = if sr & (1 << 22) != 0 { 0xBFC0_0180 } else { 0x8000_0080 };
        self.in_slot = 0;
    }

    /// Chargement en attente rangé (avant une exception).
    pub fn commit_load(&mut self) {
        if self.ld_reg != 0 {
            self.gpr[self.ld_reg as usize] = self.ld_val;
            self.ld_reg = 0;
        }
    }

    pub fn irq_pending(&self) -> bool {
        let (sr, cause) = (self.cop0[SR], self.cop0[CAUSE]);
        sr & 1 != 0 && sr & cause & 0xFF00 != 0
    }

    /// Le coprocesseur `n` est utilisable.
    fn cop_ok(&self, n: u32) -> bool {
        let sr = self.cop0[SR];
        sr & (1 << (28 + n)) != 0 || (n == 0 && sr & 2 == 0)
    }

    /// Instructions COP0 à COP3 et accès mémoire de coprocesseur rares. Err : code d'exception et numéro
    /// du coprocesseur. Ok(Some) : valeur chargée dans rt (créneau de chargement).
    pub fn exec_cop<M: Mem>(&mut self, m: &mut M, op: u32, rt_val: u32, cyc: u32) -> Result<Option<u32>, (u32, u32)> {
        let n = (op >> 26) & 3;
        if !self.cop_ok(n) {
            return Err((EXC_CPU, n));
        }
        let rs = (op >> 21) & 31;
        let rd = ((op >> 11) & 31) as usize;
        match op >> 26 {
            16 => {
                if rs & 16 != 0 {
                    if op & 63 == 16 {
                        let sr = self.cop0[SR];
                        self.cop0[SR] = sr & !15 | (sr >> 2) & 15;
                        m.status_changed(self, cyc);
                        return Ok(None);
                    }
                    return if matches!(op & 63, 1 | 2 | 6 | 8) { Err((EXC_RI, 0)) } else { Ok(None) };
                }
                match rs {
                    0 | 2 => match rd {
                        0 | 1 | 2 | 4 | 10 => Err((EXC_RI, 0)),
                        _ if rs == 2 => Err((EXC_RI, 0)),
                        3 | 5..=9 | 11..=15 => Ok(Some(self.cop0[rd])),
                        _ => Ok(Some(0x20)),
                    },
                    4 => {
                        match rd {
                            3 | 5 | 9 | 11 => self.cop0[rd] = rt_val,
                            7 => self.cop0[7] = rt_val & 0xFF80_F03F,
                            12 => {
                                self.cop0[12] = rt_val & 0xF27F_FF3F;
                                m.status_changed(self, cyc);
                            }
                            13 => {
                                self.cop0[13] = self.cop0[13] & !0x300 | rt_val & 0x300;
                                m.status_changed(self, cyc);
                            }
                            _ => {}
                        }
                        Ok(None)
                    }
                    6 => Ok(None),
                    _ => Err((EXC_RI, 0)),
                }
            }
            // COP1, COP3 : absents ; autorisés, ils ne font rien.
            _ => {
                if rs == 0 || rs == 2 {
                    Ok(Some(0))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Exécute une instruction (référence). `t` : durées du bloc en cours.
    pub fn step<M: Mem>(&mut self, m: &mut M, t: &mut Timing) -> Step {
        let pc = self.pc;
        let slot = std::mem::take(&mut self.in_slot);
        let after = if slot & 1 != 0 { self.next_pc } else { pc.wrapping_add(4) };
        let mut old = (std::mem::take(&mut self.ld_reg) as usize, self.ld_val);
        macro_rules! exc {
            ($code:expr, $ce:expr) => {{
                if old.0 != 0 {
                    self.gpr[old.0] = old.1;
                }
                self.exception($code, pc, slot, after, $ce);
                return Step::Exception;
            }};
        }
        if pc & 3 != 0 {
            self.cop0[BADV] = pc;
            exc!(EXC_ADEL, 0);
        }
        let Some(op) = m.fetch(pc) else { exc!(EXC_IBE, 0) };
        // Le champ CE de CAUSE recopie les bits 26-27 de l'instruction fautive.
        let ce = op >> 26 & 3;
        t.account(op, fetch_cost(pc));
        let cyc = t.cyc;
        self.pc = after;
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i32 as u32;
        let (s, v) = (self.gpr[rs], self.gpr[rt]);
        let mut res = Step::Next;
        macro_rules! set {
            ($r:expr, $v:expr) => {{
                let r = $r as usize;
                let val = $v;
                if old.0 == r {
                    old.0 = 0;
                }
                if r != 0 {
                    self.gpr[r] = val;
                }
            }};
        }
        macro_rules! delayed {
            ($r:expr, $v:expr) => {{
                let r = $r as usize;
                let val = $v;
                if old.0 == r {
                    old.0 = 0;
                }
                self.ld_reg = r as u32;
                self.ld_val = val;
            }};
        }
        macro_rules! branch {
            ($c:expr, $target:expr) => {{
                let c: bool = $c;
                let target: u32 = $target;
                self.in_slot = 1 | (c as u32) << 1;
                self.next_pc = if c { target } else { after.wrapping_add(4) };
            }};
        }
        // Cible relative à l'instruction qui suit réellement (saut dans un créneau de saut).
        let rel = after.wrapping_add(simm << 2);
        match op >> 26 {
            0 => match op & 63 {
                0 => set!(rd, v << sa),
                2 => set!(rd, v >> sa),
                3 => set!(rd, ((v as i32) >> sa) as u32),
                4 => set!(rd, v << (s & 31)),
                6 => set!(rd, v >> (s & 31)),
                7 => set!(rd, ((v as i32) >> (s & 31)) as u32),
                8 | 9 => {
                    branch!(true, s);
                    if op & 63 == 9 {
                        set!(rd, after.wrapping_add(4));
                    }
                }
                12 => exc!(EXC_SYS, ce),
                13 => exc!(EXC_BP, ce),
                16 => set!(rd, self.gpr[HI]),
                17 => self.gpr[HI] = s,
                18 => set!(rd, self.gpr[LO]),
                19 => self.gpr[LO] = s,
                24 => {
                    let p = s as i32 as i64 * v as i32 as i64;
                    self.gpr[LO] = p as u32;
                    self.gpr[HI] = (p >> 32) as u32;
                }
                25 => {
                    let p = s as u64 * v as u64;
                    self.gpr[LO] = p as u32;
                    self.gpr[HI] = (p >> 32) as u32;
                }
                26 => {
                    let (a, b) = (s as i32, v as i32);
                    let (q, r) = if b == 0 { (if a < 0 { 1 } else { -1 }, a) } else { (a.wrapping_div(b), a.wrapping_rem(b)) };
                    self.gpr[LO] = q as u32;
                    self.gpr[HI] = r as u32;
                }
                27 => {
                    let (q, r) = if v == 0 { (u32::MAX, s) } else { (s / v, s % v) };
                    self.gpr[LO] = q;
                    self.gpr[HI] = r;
                }
                32 => match (s as i32).checked_add(v as i32) {
                    Some(r) => set!(rd, r as u32),
                    None => exc!(EXC_OV, ce),
                },
                33 => set!(rd, s.wrapping_add(v)),
                34 => match (s as i32).checked_sub(v as i32) {
                    Some(r) => set!(rd, r as u32),
                    None => exc!(EXC_OV, ce),
                },
                35 => set!(rd, s.wrapping_sub(v)),
                36 => set!(rd, s & v),
                37 => set!(rd, s | v),
                38 => set!(rd, s ^ v),
                39 => set!(rd, !(s | v)),
                42 => set!(rd, ((s as i32) < v as i32) as u32),
                43 => set!(rd, (s < v) as u32),
                _ => exc!(EXC_RI, ce),
            },
            1 => {
                let c = if rt & 1 == 0 { (s as i32) < 0 } else { s as i32 >= 0 };
                branch!(c, rel);
                if rt & 30 == 16 {
                    set!(31, after.wrapping_add(4));
                }
            }
            2 | 3 => {
                branch!(true, after & 0xF000_0000 | (op & 0x03FF_FFFF) << 2);
                if op >> 26 == 3 {
                    set!(31, after.wrapping_add(4));
                }
            }
            4 => branch!(s == v, rel),
            5 => branch!(s != v, rel),
            6 => branch!(s as i32 <= 0, rel),
            7 => branch!(s as i32 > 0, rel),
            8 => match (s as i32).checked_add(simm as i32) {
                Some(r) => set!(rt, r as u32),
                None => exc!(EXC_OV, ce),
            },
            9 => set!(rt, s.wrapping_add(simm)),
            10 => set!(rt, ((s as i32) < simm as i32) as u32),
            11 => set!(rt, (s < simm) as u32),
            12 => set!(rt, s & imm),
            13 => set!(rt, s | imm),
            14 => set!(rt, s ^ imm),
            15 => set!(rt, imm << 16),
            18 if op & (1 << 25) != 0 || matches!((op >> 21) & 31, 0 | 2 | 4 | 6) => {
                if !self.cop_ok(2) {
                    exc!(EXC_CPU, ce);
                }
                if op & (1 << 25) != 0 {
                    self.gte.command(op);
                } else {
                    match (op >> 21) & 31 {
                        0 => delayed!(rt, self.gte.read_data(rd)),
                        2 => delayed!(rt, self.gte.c[rd]),
                        4 => self.gte.write_data(rd, v),
                        _ => self.gte.write_ctrl(rd, v),
                    }
                }
            }
            16..=19 => match self.exec_cop(m, op, v, cyc) {
                Ok(Some(x)) => delayed!(rt, x),
                Ok(None) => {}
                Err((code, _)) => exc!(code, ce),
            },
            32 | 33 | 35 | 36 | 37 => {
                let a = s.wrapping_add(simm);
                let kind = match op >> 26 {
                    32 => 0,
                    36 => 1,
                    33 => 2,
                    37 => 3,
                    _ => 4,
                };
                if a & [0, 0, 1, 1, 3][kind as usize] != 0 {
                    self.cop0[BADV] = a;
                    exc!(EXC_ADEL, ce);
                }
                match m.load(self, a, kind, cyc) {
                    Some(x) => delayed!(rt, x),
                    None => exc!(EXC_DBE, ce),
                }
            }
            34 | 38 => {
                // LWL, LWR : voient le chargement en attente du même registre.
                let a = s.wrapping_add(simm);
                let cur = if old.0 == rt && rt != 0 { old.1 } else { v };
                match m.load(self, a & !3, 4, cyc) {
                    Some(w) => delayed!(rt, unaligned_load(op >> 26 == 34, a, cur, w)),
                    None => exc!(EXC_DBE, ce),
                }
            }
            40 | 41 | 43 | 42 | 46 => {
                let a = s.wrapping_add(simm);
                let (kind, mask) = match op >> 26 {
                    40 => (0, 0),
                    41 => (1, 1),
                    43 => (2, 3),
                    _ => (2, 0),
                };
                if a & mask != 0 {
                    self.cop0[BADV] = a;
                    exc!(EXC_ADES, ce);
                }
                let r = if matches!(op >> 26, 42 | 46) {
                    let left = self.left;
                    match m.load(self, a & !3, 4, cyc) {
                        Some(w) => {
                            self.left = left;
                            m.store(self, a & !3, unaligned_store(op >> 26 == 42, a, v, w), 2, cyc)
                        }
                        None => 1,
                    }
                } else {
                    m.store(self, a, v, kind, cyc)
                };
                if r & 1 != 0 {
                    exc!(EXC_DBE, 0);
                }
                if r & 2 != 0 {
                    res = Step::CodeWritten;
                }
            }
            48..=51 | 56..=59 => {
                let n = (op >> 26) & 3;
                if self.cop0[SR] & (1 << (28 + n)) == 0 {
                    exc!(EXC_CPU, ce);
                }
                let a = s.wrapping_add(simm);
                let load = op >> 26 < 56;
                if a & 3 != 0 {
                    self.cop0[BADV] = a;
                    exc!(if load { EXC_ADEL } else { EXC_ADES }, ce);
                }
                if load {
                    match m.load(self, a, 4, cyc) {
                        Some(x) if n == 2 => self.gte.write_data(rt, x),
                        Some(_) => {}
                        None => exc!(EXC_DBE, ce),
                    }
                } else {
                    let x = if n == 2 { self.gte.read_data(rt) } else { 0 };
                    let r = m.store(self, a, x, 2, cyc);
                    if r & 1 != 0 {
                        exc!(EXC_DBE, 0);
                    }
                    if r & 2 != 0 {
                        res = Step::CodeWritten;
                    }
                }
            }
            _ => exc!(EXC_RI, ce),
        }
        if old.0 != 0 {
            self.gpr[old.0] = old.1;
        }
        res
    }
}

pub fn unaligned_load(left: bool, a: u32, cur: u32, w: u32) -> u32 {
    let sh = (a & 3) * 8;
    if left {
        cur & (0x00FF_FFFFu32 >> sh) | w << (24 - sh)
    } else {
        cur & !(u32::MAX >> sh) | w >> sh
    }
}

pub fn unaligned_store(left: bool, a: u32, v: u32, w: u32) -> u32 {
    let sh = (a & 3) * 8;
    if left {
        w & !(u32::MAX >> (24 - sh)) | v >> (24 - sh)
    } else {
        w & !(u32::MAX << sh) | v << sh
    }
}
