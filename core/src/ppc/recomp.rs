//! Recompilateur PowerPC : une région (blocs de base atteints depuis l'adresse de départ par des sauts à cible connue
//! et proche, boucles comprises) devient une fonction en code machine.
//!
//! - Registres généraux, paires de flottants, champs CR, XER (CA, OV, SO), LR et CTR : valeurs SSA dans toute la
//!   région, rangées dans l'état aux sorties. Un champ CR garde la différence des opérandes (voir `Regs::cr`).
//! - Mémoire : table des pages de 128 Ko (adresse de l'hôte) ; sinon appel de la machine.
//! - Flottants : opérations de l'appareil en simple précision (opérandes vérifiés représentables) ou double ; tout
//!   résultat non fini (NaN, infini) est refait par `fpu` (exact). FPRF est différé. Arrondi autre qu'au plus près ou
//!   exception permise (mode `soft`) : instruction entière par l'interpréteur.
//! - Les régions s'enchaînent par appels terminaux à travers les tables de `CodeMap`.
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32, F64, I16, I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::mem::offset_of;

use super::interp::{mask, pow2, qsize, sext6, Op};
use super::*;

pub const MAX_INSTRUCTIONS: usize = 400;
/// Distance maximale suivie par un saut à l'intérieur d'une région.
const WINDOW: u32 = 0x1000;

pub const H_LOAD: usize = 0;
pub const H_STORE: usize = 1;
pub const H_INTERP: usize = 2;
pub const H_FP: usize = 3;
pub const H_FCMP: usize = 4;
pub const H_TOS: usize = 5;
pub const H_YIELD: usize = 6;

/// Opérations de H_FP en plus des codes d'`arith` : arrondi de passage (ps_sum), frsp, fctiw, fctiwz, frsqrte.
pub const FK_PASS: u32 = 40;
pub const FK_RSP: u32 = 12;
pub const FK_CTIW: u32 = 14;
pub const FK_CTIWZ: u32 = 15;
pub const FK_RSQRTE: u32 = 26;
/// Opération en double précision.
pub const FK_DOUBLE: u32 = 64;

const S: i32 = offset_of!(Cpu, s) as i32;
const O_F: i32 = S + offset_of!(Regs, f) as i32;
const O_CR: i32 = S + offset_of!(Regs, cr) as i32;
const O_R: i32 = S + offset_of!(Regs, r) as i32;
const O_PC: i32 = S + offset_of!(Regs, pc) as i32;
const O_LR: i32 = S + offset_of!(Regs, lr) as i32;
const O_CTR: i32 = S + offset_of!(Regs, ctr) as i32;
const O_CA: i32 = S + offset_of!(Regs, ca) as i32;
const O_OV: i32 = S + offset_of!(Regs, ov) as i32;
const O_SO: i32 = S + offset_of!(Regs, so) as i32;
const O_XER: i32 = S + offset_of!(Regs, xer) as i32;
const O_FPRF_KIND: i32 = S + offset_of!(Regs, fprf_kind) as i32;
const O_FPRF_VAL: i32 = S + offset_of!(Regs, fprf_val) as i32;
const O_FCC: i32 = S + offset_of!(Regs, fcc) as i32;
const O_MSR: i32 = S + offset_of!(Regs, msr) as i32;
const O_LEFT: i32 = offset_of!(Cpu, left) as i32;
const O_END: i32 = offset_of!(Cpu, end) as i32;
const O_TB_OFF: i32 = offset_of!(Cpu, tb_off) as i32;
const O_TB_DIV: i32 = offset_of!(Cpu, cfg) as i32 + offset_of!(super::Config, tb_div) as i32;
const O_EVENT: i32 = offset_of!(Cpu, event) as i32;
const O_DTAB: i32 = offset_of!(Cpu, dtab) as i32;
const O_CTAB: i32 = offset_of!(Cpu, ctab) as i32;
const O_HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
const O_SPRS: i32 = offset_of!(Cpu, sprs_ptr) as i32;
const O_EXT: i32 = offset_of!(Cpu, ext) as i32;
const O_DECP: i32 = offset_of!(Cpu, dec_pending) as i32;
const O_GQR: i32 = offset_of!(Cpu, gqr) as i32;

/// Variables SSA : 0-31 r, 32-95 f (deux moitiés), 96-103 cr, puis CA, SO, OV, LR, CTR.
const V_F: usize = 32;
const V_CR: usize = 96;
const V_CA: usize = 104;
const V_SO: usize = 105;
const V_OV: usize = 106;
const V_LR: usize = 107;
const V_CTR: usize = 108;
const N_VARS: usize = 109;

fn slot(i: usize) -> i32 {
    match i {
        0..=31 => O_R + 4 * i as i32,
        32..=95 => O_F + 8 * (i - V_F) as i32,
        96..=103 => O_CR + 8 * (i - V_CR) as i32,
        V_CA => O_CA,
        V_SO => O_SO,
        V_OV => O_OV,
        V_LR => O_LR,
        _ => O_CTR,
    }
}
fn vty(i: usize) -> Type {
    match i {
        32..=95 => F64,
        96..=103 => I64,
        _ => I32,
    }
}

/// Registre spécial sans effet de bord (superviseur).
fn is_plain(s: usize) -> bool {
    matches!(s, 18 | 19 | 26 | 27 | 272..=275 | 912..=919)
}

pub const MODES: usize = 32;
const M_IR: usize = 1;
const M_SOFT: usize = 2;
const M_NI: usize = 4;
const M_PSE: usize = 8;
const M_LSQE: usize = 16;

/// Mode du code pour l'état courant (registres qui changent la traduction).
pub fn mode_index(c: &Cpu) -> usize {
    let f = c.s.fpscr;
    let h = if c.cfg.paired { c.sprs[SPR_HID2] } else { 0 };
    let mut m = 0;
    if c.s.msr & MSR_IR != 0 {
        m |= M_IR;
    }
    if c.exact || f & (3 | fpu::VE | fpu::OE | fpu::UE | fpu::ZE | fpu::XE) != 0 {
        m |= M_SOFT;
    }
    if f & fpu::NI != 0 {
        m |= M_NI;
    }
    if h & HID2_PSE != 0 {
        m |= M_PSE;
    }
    if h & HID2_LSQE != 0 {
        m |= M_LSQE;
    }
    m
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mode {
    pub index: usize,
    /// Un bloc de base, écritures notées, pas d'enchaînement.
    pub verify: bool,
    /// Fautes d'accès possibles (pages) : sortie après le chemin lent.
    pub faults: bool,
    pub cpi: u32,
    pub paired: bool,
    pub yield_idle: bool,
    pub gqr: [u32; 8],
}

impl Mode {
    /// Adresses du code traduites (MSR.IR).
    pub fn translated(&self) -> bool {
        self.index & M_IR != 0
    }
}

/// Un bloc de base de la région.
struct Bb {
    pc: u32,
    n: u32,
    /// Saut (ou fin de région) en dernière instruction.
    branch: bool,
    ends: bool,
    header: bool,
    /// Boucle d'attente sur elle-même.
    idle: bool,
    writes: u128,
    dirty_in: u128,
}

pub struct Region {
    pub start: u32,
    bbs: Vec<Bb>,
    code: std::collections::HashMap<u32, u32>,
    /// Lignes de 32 octets du code.
    pub lines: Vec<u32>,
    pub instructions: usize,
    pub hash: u64,
}

impl Region {
    /// Pas du code : mémoire vide.
    pub fn blank(&self) -> bool {
        self.code[&self.start] == 0
    }
    /// Adresses connues où la région mène : sauts au-dehors, appels et leur retour, suite d'une région coupée.
    pub fn exits(&self) -> Vec<u32> {
        let mut v = Vec::new();
        for b in &self.bbs {
            let last = b.pc.wrapping_add(4 * (b.n - 1));
            let op = self.code[&last];
            if b.branch {
                v.extend(static_target(op & !1, last));
            }
            // (RFI : suite inconnue.)
            if if b.branch { op & 1 != 0 || !always(op) } else { op != 0x4C00_0064 } {
                v.push(last.wrapping_add(4));
            }
        }
        v.retain(|t| !self.bbs.iter().any(|b| b.pc == *t));
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Instruction dont la suite dépend du mode, de l'état ou d'une exception.
fn is_end(op: u32) -> bool {
    let o = Op(op);
    match o.pri() {
        17 => true,
        19 => matches!(o.xo10(), 50 | 150),
        31 => match o.xo10() {
            210 | 242 => true,
            467 => matches!(o.spr(), SPR_HID2 | SPR_HID0 | SPR_WPAR | SPR_SDR1 | 904 | 905 | 528..=543 | 560..=575),
            _ => false,
        },
        63 => matches!(o.xo10(), 38 | 70 | 134 | 711) && !matches!(o.xo5(), 18 | 20 | 21 | 23 | 25 | 26 | 28..=31),
        0 | 1 | 2 | 5 | 6 | 9 | 22 | 30 | 58 | 62 => true,
        _ => false,
    }
}
fn is_branch(op: u32) -> bool {
    let o = Op(op);
    matches!(o.pri(), 16 | 18) || (o.pri() == 19 && matches!(o.xo10(), 16 | 528))
}
/// Cible connue d'un saut (sans lien).
fn static_target(op: u32, pc: u32) -> Option<u32> {
    match op >> 26 {
        16 if op & 1 == 0 => {
            let t = (op & 0xFFFC) as u16 as i16 as i32 as u32;
            Some(if op & 2 != 0 { t } else { pc.wrapping_add(t) })
        }
        18 if op & 1 == 0 => Some(far(op, pc)),
        _ => None,
    }
}
fn far(op: u32, pc: u32) -> u32 {
    let t = (((op & 0x03FF_FFFC) << 6) as i32 >> 6) as u32;
    if op & 2 != 0 {
        t
    } else {
        pc.wrapping_add(t)
    }
}
fn always(op: u32) -> bool {
    match op >> 26 {
        18 => true,
        _ => op >> 21 & 20 == 20,
    }
}

fn r(i: usize) -> u128 {
    1 << i
}
fn f0(i: usize) -> u128 {
    1 << (V_F + 2 * i)
}
fn fp(i: usize) -> u128 {
    3 << (V_F + 2 * i)
}
fn cr(i: usize) -> u128 {
    1 << (V_CR + i)
}
const ALL_CR: u128 = 0xFF << V_CR;
const CA: u128 = 1 << V_CA;
const SO: u128 = 1 << V_SO;
const OV: u128 = 1 << V_OV;
const LR: u128 = 1 << V_LR;
const CTR: u128 = 1 << V_CTR;

/// Registres SSA écrits et lus (au plus) par une instruction.
fn access(op: u32) -> (u128, u128) {
    let o = Op(op);
    let (d, a, b, c) = (o.d(), o.a(), o.b(), o.c());
    let a0 = if a == 0 { 0 } else { r(a) };
    let rc0 = if o.rc() { (cr(0), SO) } else { (0, 0) };
    let rc1 = if o.rc() { cr(1) } else { 0 };
    let crd = cr(o.crfd());
    match o.pri() {
        3 => (0, r(a)),
        4 => match op >> 1 & 63 {
            6 | 38 => (fp(d) | r(a), a0 | r(b)),
            7 | 39 => (r(a), a0 | r(b) | fp(d)),
            _ if o.xo10() == 1014 => (0, a0 | r(b)),
            _ if matches!(o.xo10(), 0 | 32 | 64 | 96) => (crd, fp(a) | fp(b)),
            _ => (fp(d) | rc1, fp(a) | fp(b) | fp(c) | fp(d)),
        },
        7 => (r(d), r(a)),
        8 | 12 => (r(d) | CA, r(a)),
        13 => (r(d) | CA | cr(0), r(a) | SO),
        10 | 11 => (crd, r(a) | SO),
        14 | 15 => (r(d), a0),
        16 => ((if op & 1 != 0 { LR } else { 0 }) | if d & 4 == 0 { CTR } else { 0 }, (if d & 4 == 0 { CTR } else { 0 }) | if d & 16 == 0 { cr(a >> 2) } else { 0 }),
        18 => (if op & 1 != 0 { LR } else { 0 }, 0),
        19 => match o.xo10() {
            0 => (crd, cr(a >> 2)),
            16 => ((if op & 1 != 0 { LR } else { 0 }) | if d & 4 == 0 { CTR } else { 0 }, LR | (if d & 4 == 0 { CTR } else { 0 }) | if d & 16 == 0 { cr(a >> 2) } else { 0 }),
            528 => (if op & 1 != 0 { LR } else { 0 }, CTR | if d & 16 == 0 { cr(a >> 2) } else { 0 }),
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => (cr(d >> 2), cr(a >> 2) | cr(b >> 2) | cr(d >> 2)),
            _ => (0, 0),
        },
        20 => (r(a) | rc0.0, r(d) | r(a) | rc0.1),
        21 => (r(a) | rc0.0, r(d) | rc0.1),
        23 => (r(a) | rc0.0, r(d) | r(b) | rc0.1),
        24..=27 => (r(a), r(d)),
        28 | 29 => (r(a) | cr(0), r(d) | SO),
        31 => {
            let x = o.xo10();
            let oe = if o.oe() { (OV | SO, SO) } else { (0, 0) };
            match x & 0x1FF {
                8 | 10 => return (r(d) | CA | oe.0 | rc0.0, r(a) | r(b) | oe.1 | rc0.1),
                40 | 266 | 235 | 459 | 491 => return (r(d) | oe.0 | rc0.0, r(a) | r(b) | oe.1 | rc0.1),
                104 => return (r(d) | oe.0 | rc0.0, r(a) | oe.1 | rc0.1),
                136 | 138 => return (r(d) | CA | oe.0 | rc0.0, r(a) | r(b) | CA | oe.1 | rc0.1),
                200 | 202 | 232 | 234 => return (r(d) | CA | oe.0 | rc0.0, r(a) | CA | oe.1 | rc0.1),
                11 | 75 if x < 512 => return (r(d) | rc0.0, r(a) | r(b) | rc0.1),
                _ => {}
            }
            match x {
                0 | 32 => (crd, r(a) | r(b) | SO),
                4 => (0, r(a) | r(b)),
                19 => (r(d), ALL_CR),
                144 => {
                    let mut w = 0;
                    for i in 0..8 {
                        if op >> (12 + 7 - i) & 1 != 0 {
                            w |= cr(i);
                        }
                    }
                    (w, r(d))
                }
                512 => (crd | CA | SO | OV, CA | SO | OV),
                20 => (r(d), a0 | r(b)),
                150 => (cr(0), a0 | r(b) | r(d) | SO),
                23 | 87 | 279 | 343 | 534 | 790 => (r(d), a0 | r(b)),
                55 | 119 | 311 | 375 => (r(d) | r(a), r(a) | r(b)),
                151 | 215 | 407 | 662 | 918 => (0, a0 | r(b) | r(d)),
                183 | 247 | 439 => (r(a), r(a) | r(b) | r(d)),
                535 => (fp(d), a0 | r(b) | fp(d)),
                567 => (fp(d) | r(a), r(a) | r(b) | fp(d)),
                599 => (f0(d), a0 | r(b)),
                631 => (f0(d) | r(a), r(a) | r(b)),
                663 | 727 | 983 => (0, a0 | r(b) | f0(d)),
                695 | 759 => (r(a), r(a) | r(b) | f0(d)),
                // Chaînes : tous les registres généraux possibles.
                533 | 597 => (0xFFFF_FFFF, 0xFFFF_FFFF),
                661 | 725 => (0, 0xFFFF_FFFF),
                24 | 536 => (r(a) | rc0.0, r(d) | r(b) | rc0.1),
                792 => (r(a) | CA | rc0.0, r(d) | r(b) | rc0.1),
                824 => (r(a) | CA | rc0.0, r(d) | rc0.1),
                26 | 922 | 954 => (r(a) | rc0.0, r(d) | rc0.1),
                28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 => (r(a) | rc0.0, r(d) | r(b) | rc0.1),
                982 | 1014 | 310 | 438 | 470 => (0, a0 | r(b)),
                83 | 595 => (r(d), 0),
                659 => (r(d), r(b)),
                146 | 210 => (0, r(d)),
                242 => (0, r(d) | r(b)),
                339 | 371 => match o.spr() {
                    1 => (r(d), CA | SO | OV),
                    8 => (r(d), LR),
                    9 => (r(d), CTR),
                    _ => (r(d), 0),
                },
                467 => match o.spr() {
                    1 => (CA | SO | OV, r(d)),
                    8 => (LR, r(d)),
                    9 => (CTR, r(d)),
                    _ => (0, r(d)),
                },
                _ => (0, 0),
            }
        }
        32 | 34 | 40 | 42 => (r(d), a0),
        33 | 35 | 41 | 43 => (r(d) | r(a), r(a)),
        36 | 38 | 44 => (0, a0 | r(d)),
        37 | 39 | 45 => (r(a), r(a) | r(d)),
        46 => (0xFFFF_FFFF << d & 0xFFFF_FFFF, a0 | 0xFFFF_FFFF << d & 0xFFFF_FFFF),
        47 => (0, a0 | 0xFFFF_FFFF << d & 0xFFFF_FFFF),
        48 => (fp(d), a0 | fp(d)),
        49 => (fp(d) | r(a), r(a) | fp(d)),
        50 => (f0(d), a0),
        51 => (f0(d) | r(a), r(a)),
        52 | 54 => (0, a0 | f0(d)),
        53 | 55 => (r(a), r(a) | f0(d)),
        56 => (fp(d), a0 | fp(d)),
        57 => (fp(d) | r(a), r(a) | fp(d)),
        60 => (0, a0 | fp(d)),
        61 => (r(a), r(a) | fp(d)),
        59 => (fp(d) | rc1, f0(a) | f0(b) | f0(c) | fp(d)),
        63 => match o.xo5() {
            18 | 20 | 21 | 23 | 25 | 26 | 28..=31 => (f0(d) | rc1, f0(a) | f0(b) | f0(c) | f0(d)),
            _ => match o.xo10() {
                0 | 32 => (crd, f0(a) | f0(b)),
                12 => (fp(d) | rc1, f0(b) | fp(d)),
                64 => (crd, 0),
                583 => (f0(d) | rc1, f0(d)),
                711 => (rc1, f0(b)),
                38 | 70 | 134 => (rc1, 0),
                _ => (f0(d) | rc1, f0(b) | f0(d)),
            },
        },
        _ => (0, 0),
    }
}

/// Boucle d'attente : lectures et comparaisons seulement, rien qui passe d'un tour à l'autre.
fn idle_loop(code: &[u32]) -> bool {
    let (mut written, mut all_w) = (0u128, 0u128);
    for &op in code {
        all_w |= access(op).0;
    }
    for (i, &op) in code.iter().enumerate() {
        let o = Op(op);
        let last = i + 1 == code.len();
        let ok = match o.pri() {
            10 | 11 | 14 | 15 | 20..=29 | 32 | 34 | 40 | 42 => true,
            16 => last && o.d() & 4 != 0,
            18 => last,
            19 => o.xo10() == 449 || o.xo10() == 0,
            31 => matches!(o.xo10(), 0 | 32 | 266 | 40 | 28 | 60 | 444 | 316 | 124 | 922 | 954 | 23 | 87 | 279 | 343 | 26),
            _ => false,
        };
        if !ok {
            return false;
        }
        let (w, rd) = access(op);
        // Lu avant d'être écrit dans ce tour, mais écrit plus loin : porté par la boucle.
        if rd & all_w & !written != 0 {
            return false;
        }
        written |= w;
    }
    true
}

/// Cherche les blocs de base de la région qui commence en `start`.
pub fn discover(code_at: &mut dyn FnMut(u32) -> Option<u32>, start: u32, mode: Mode) -> Region {
    let limit = if mode.verify { 48 } else { MAX_INSTRUCTIONS };
    let mut code: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut leaders: Vec<u32> = vec![start];
    let mut visited = std::collections::BTreeSet::new();
    let mut queue = std::collections::VecDeque::from([start]);
    let inside = |t: u32| !mode.verify && t.wrapping_sub(start.wrapping_sub(WINDOW)) < 2 * WINDOW;
    while let Some(mut pc) = queue.pop_front() {
        loop {
            if visited.contains(&pc) || visited.len() >= limit {
                break;
            }
            let Some(op) = code_at(pc) else { break };
            code.insert(pc, op);
            visited.insert(pc);
            if is_branch(op) {
                let n = pc.wrapping_add(4);
                if let Some(t) = static_target(op, pc) {
                    if inside(t) && !leaders.contains(&t) {
                        leaders.push(t);
                        queue.push_back(t);
                    }
                }
                // La suite d'un appel forme sa propre région (atteinte par un retour).
                if !always(op) && inside(n) && !leaders.contains(&n) && (op & 1 == 0 || op >> 26 != 18) {
                    leaders.push(n);
                    queue.push_back(n);
                }
                break;
            }
            if is_end(op) {
                break;
            }
            pc = pc.wrapping_add(4);
        }
    }
    leaders.retain(|l| visited.contains(l));
    let set: std::collections::BTreeSet<u32> = leaders.iter().copied().collect();
    let mut bbs: Vec<Bb> = Vec::new();
    let mut hash = 0xCBF2_9CE4_8422_2325u64 ^ mode.index as u64;
    let mut mix = |v: u64| {
        hash = (hash ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        hash ^= hash >> 29;
    };
    let mut instructions = 0;
    let mut lines = std::collections::BTreeSet::new();
    for &l in &set {
        let mut bb = Bb { pc: l, n: 0, branch: false, ends: false, header: l == start, idle: false, writes: 0, dirty_in: 0 };
        let mut pc = l;
        let mut words = Vec::new();
        loop {
            let op = code[&pc];
            words.push(op);
            mix(op as u64 | (pc as u64) << 32);
            match op >> 26 {
                56 | 57 | 60 | 61 => mix(mode.gqr[(op >> 12 & 7) as usize] as u64),
                4 if matches!(op >> 1 & 31, 6 | 7) => mix(mode.gqr[(op >> 7 & 7) as usize] as u64),
                _ => {}
            }
            lines.insert(pc >> 5);
            bb.n += 1;
            bb.writes |= access(op).0;
            if is_branch(op) {
                bb.branch = true;
                break;
            }
            if is_end(op) {
                bb.ends = true;
                break;
            }
            pc = pc.wrapping_add(4);
            if set.contains(&pc) || !visited.contains(&pc) {
                break;
            }
        }
        if bb.branch && static_target(*words.last().unwrap(), pc) == Some(l) {
            bb.idle = idle_loop(&words);
        }
        instructions += bb.n as usize;
        bbs.push(bb);
    }
    if bbs.is_empty() {
        // Adresse sans code : la région se réduit à une exception (ISI) laissée au répartiteur.
        return Region { start, bbs, code, lines: Vec::new(), instructions: 0, hash };
    }
    let index: std::collections::HashMap<u32, usize> = bbs.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
    let mut succ: Vec<Vec<usize>> = Vec::new();
    for b in &bbs {
        let mut s = Vec::new();
        let last = b.pc.wrapping_add(4 * (b.n - 1));
        if b.branch {
            let op = code[&last];
            // Un appel vers un bloc de la région y saute aussi directement.
            if let Some(&t) = static_target(op & !1, last).and_then(|t| index.get(&t)) {
                s.push(t);
            }
            if !always(op) {
                if let Some(&t) = index.get(&last.wrapping_add(4)) {
                    s.push(t);
                }
            }
        } else if !b.ends {
            if let Some(&t) = index.get(&last.wrapping_add(4)) {
                s.push(t);
            }
        }
        succ.push(s);
    }
    for i in 0..bbs.len() {
        for &t in &succ[i] {
            if t <= i {
                bbs[t].header = true;
            }
        }
    }
    loop {
        let mut changed = false;
        for i in 0..bbs.len() {
            let out = bbs[i].dirty_in | bbs[i].writes;
            for &t in &succ[i] {
                let n = bbs[t].dirty_in | out;
                changed |= n != bbs[t].dirty_in;
                bbs[t].dirty_in = n;
            }
        }
        if !changed {
            break;
        }
    }
    mix(mode.faults as u64 | (mode.verify as u64) << 1 | (mode.cpi as u64) << 2);
    Region { start, bbs, code, lines: lines.into_iter().collect(), instructions, hash }
}

fn tail_sig() -> Signature {
    let mut s = Signature::new(CallConv::Tail);
    s.params.push(AbiParam::new(I64));
    s
}

/// Fonction (convention C) qui appelle une région : (état, région).
pub fn trampoline(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e = b.create_block();
    b.append_block_params_for_function_params(e);
    b.switch_to_block(e);
    let ts = b.import_signature(tail_sig());
    let (c, f) = (b.block_params(e)[0], b.block_params(e)[1]);
    b.ins().call_indirect(ts, f, &[c]);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

/// L'appareil sait faire a × b + c en un arrondi.
fn has_fma(isa: &dyn TargetIsa) -> bool {
    isa.triple().architecture.to_string().starts_with("aarch64") || isa.isa_flags().iter().any(|f| f.name == "has_fma" && f.as_bool() == Some(true))
}

/// Dernière comparaison connue d'un champ CR.
#[derive(Clone, Copy)]
enum Cmp {
    Int(Value, Value, bool),
    Float(Value, Value),
}

struct Em<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    dtab: Value,
    ctab: Value,
    mode: Mode,
    fma: bool,
    vars: Vec<Variable>,
    left: Variable,
    dirty: u128,
    /// Valeur simple précision connue de chaque moitié de registre flottant.
    sg: [Option<Value>; 64],
    cmp: [Option<Cmp>; 8],
    /// FPRF en attente (valeur double, genre), puis FPCC d'une comparaison plus récente.
    pend: Option<(Value, u32)>,
    pend_cc: Option<Value>,
    fp_ok: bool,
    pc: u32,
    sig_load: SigRef,
    sig_store: SigRef,
    sig_interp: SigRef,
    sig_fp: SigRef,
    sig_fcmp: SigRef,
    sig_tos: SigRef,
    sig_yield: SigRef,
    sig_tail: SigRef,
    blocks: std::collections::HashMap<u32, Block>,
    idle: bool,
    /// Boucle d'attente : un registre matériel a été lu dans ce tour (I32).
    idle_io: Variable,
}

pub fn build(isa: &dyn TargetIsa, region: &Region, mode: Mode) -> Function {
    let cc = isa.default_call_conv();
    let mut func = Function::with_name_signature(UserFuncName::default(), tail_sig());
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let mk = |b: &mut FunctionBuilder, params: &[Type], ret: Option<Type>| -> SigRef {
        let mut s = Signature::new(cc);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.extend(ret.map(AbiParam::new));
        b.import_signature(s)
    };
    let sig_load = mk(&mut b, &[I64, I32, I32], Some(I64));
    let sig_store = mk(&mut b, &[I64, I32, I32, I64], None);
    let sig_interp = mk(&mut b, &[I64, I32, I32], Some(I32));
    let sig_fp = mk(&mut b, &[I64, I32, F64, F64, F64], Some(F64));
    let sig_fcmp = mk(&mut b, &[I64, I32, F64, F64], None);
    let sig_tos = mk(&mut b, &[I64, F64], Some(I32));
    let sig_yield = mk(&mut b, &[I64], None);
    let sig_tail = b.import_signature(tail_sig());
    let fl = MemFlagsData::trusted();
    let dtab = b.ins().load(I64, fl, ctx, O_DTAB);
    let ctab = b.ins().load(I64, fl, ctx, O_CTAB);
    let mut used = 0u128;
    for bb in &region.bbs {
        for i in 0..bb.n {
            let (w, r) = access(region.code[&bb.pc.wrapping_add(4 * i)]);
            used |= w | r;
        }
    }
    let mut vars = Vec::with_capacity(N_VARS);
    for i in 0..N_VARS {
        let v = b.declare_var(vty(i));
        if used >> i & 1 != 0 {
            let x = b.ins().load(vty(i), fl, ctx, slot(i));
            b.def_var(v, x);
        }
        vars.push(v);
    }
    let left = b.declare_var(I32);
    let l = b.ins().load(I32, fl, ctx, O_LEFT);
    b.def_var(left, l);
    let idle_io = b.declare_var(I32);
    let mut blocks = std::collections::HashMap::new();
    for bb in &region.bbs {
        blocks.insert(bb.pc, b.create_block());
    }
    let first = blocks[&region.start];
    b.ins().jump(first, &[]);
    let mut e = Em {
        b,
        ctx,
        dtab,
        ctab,
        mode,
        fma: has_fma(isa),
        vars,
        left,
        dirty: 0,
        sg: [None; 64],
        cmp: [None; 8],
        pend: None,
        pend_cc: None,
        fp_ok: false,
        pc: 0,
        sig_load,
        sig_store,
        sig_interp,
        sig_fp,
        sig_fcmp,
        sig_tos,
        sig_yield,
        sig_tail,
        blocks,
        idle: false,
        idle_io,
    };
    for bb in &region.bbs {
        let blk = e.blocks[&bb.pc];
        e.b.switch_to_block(blk);
        e.dirty = bb.dirty_in;
        e.sg = [None; 64];
        e.cmp = [None; 8];
        e.pend = None;
        e.pend_cc = None;
        e.fp_ok = false;
        e.idle = bb.idle && !mode.verify;
        if bb.header {
            let l = e.b.use_var(left);
            let z = e.k(0);
            let neg = e.b.ins().icmp(IntCC::SignedLessThanOrEqual, l, z);
            let (out, cont) = (e.b.create_block(), e.b.create_block());
            e.b.set_cold_block(out);
            e.b.ins().brif(neg, out, &[], cont, &[]);
            e.b.switch_to_block(out);
            e.leave_to(bb.pc);
            e.b.switch_to_block(cont);
        }
        let l = e.b.use_var(left);
        let n = e.k(bb.n * mode.cpi);
        let l = e.b.ins().isub(l, n);
        e.b.def_var(left, l);
        if e.idle {
            let z = e.k(0);
            e.b.def_var(idle_io, z);
        }
        let mut done = false;
        for i in 0..bb.n {
            let pc = bb.pc.wrapping_add(4 * i);
            let op = region.code[&pc];
            e.pc = pc;
            if i + 1 == bb.n && bb.branch {
                e.branch(op);
                done = true;
            } else if i + 1 == bb.n && bb.ends {
                e.end_op(op);
                done = true;
            } else {
                e.instr(op);
            }
        }
        if !done {
            e.goto(bb.pc.wrapping_add(4 * bb.n));
        }
    }
    let Em { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

/// Multiplicateur du champ CR pour un résultat flottant : moins que, plus que, égal, non ordonné.
const C_LT: u64 = 3 << 62 | 1 << 40 | 2;
const C_GT: u64 = 1 << 40 | 2;
const C_EQ: u64 = 1 << 63 | 1 << 40;
const C_UN: u64 = 1 << 63 | 1 << 40 | 2 | 1;

impl Em<'_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i32 as i64)
    }
    fn k64(&mut self, v: u64) -> Value {
        self.b.ins().iconst(I64, v as i64)
    }
    fn fl() -> MemFlagsData {
        MemFlagsData::trusted()
    }
    fn gfl() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }
    fn ld(&mut self, t: Type, off: i32) -> Value {
        let c = self.ctx;
        self.b.ins().load(t, Self::fl(), c, off)
    }
    fn st(&mut self, v: Value, off: i32) {
        let c = self.ctx;
        self.b.ins().store(Self::fl(), v, c, off);
    }
    fn var(&mut self, i: usize) -> Value {
        let v = self.vars[i];
        self.b.use_var(v)
    }
    fn set_var(&mut self, i: usize, x: Value) {
        let v = self.vars[i];
        self.b.def_var(v, x);
        self.dirty |= 1 << i;
        if (V_F..V_CR).contains(&i) {
            self.sg[i - V_F] = None;
        }
        if (V_CR..V_CA).contains(&i) {
            self.cmp[i - V_CR] = None;
        }
    }
    fn r(&mut self, i: usize) -> Value {
        self.var(i)
    }
    fn set(&mut self, i: usize, v: Value) {
        self.set_var(i, v);
    }
    fn ea_imm(&mut self, a: usize, imm: u32) -> Value {
        if a == 0 {
            return self.k(imm);
        }
        let x = self.r(a);
        if imm == 0 {
            x
        } else {
            self.b.ins().iadd_imm_s(x, imm as i32 as i64)
        }
    }
    fn ea_x(&mut self, a: usize, b: usize) -> Value {
        let y = self.r(b);
        if a == 0 {
            return y;
        }
        let x = self.r(a);
        self.b.ins().iadd(x, y)
    }
    fn call(&mut self, sig: SigRef, i: usize, args: &[Value]) -> Option<Value> {
        let p = self.ld(I64, O_HELPERS + 8 * i as i32);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c).first().copied()
    }
    fn zx(&mut self, v: Value) -> Value {
        self.b.ins().uextend(I64, v)
    }
    fn b2i(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn cold(&mut self) -> Block {
        let c = self.b.create_block();
        self.b.set_cold_block(c);
        c
    }

    // --- Sorties ---

    /// Registres changés et compteur rangés dans l'état (la connaissance du traducteur ne change pas).
    fn flush(&mut self) {
        for i in 0..N_VARS {
            if self.dirty >> i & 1 != 0 {
                let v = self.var(i);
                self.st(v, slot(i));
            }
        }
        self.flush_left();
        self.flush_fprf();
    }
    fn flush_left(&mut self) {
        let left = self.left;
        let l = self.b.use_var(left);
        self.st(l, O_LEFT);
    }
    fn flush_fprf(&mut self) {
        if let Some((v, kind)) = self.pend {
            self.st(v, O_FPRF_VAL);
            let k = self.k(kind);
            self.st(k, O_FPRF_KIND);
            if self.pend_cc.is_none() {
                let n = self.k64(u64::MAX);
                self.st(n, O_FCC);
            }
        }
        if let Some(c) = self.pend_cc {
            self.st(c, O_FCC);
        }
    }
    /// Retour au répartiteur, PC posé.
    fn leave_to(&mut self, pc: u32) {
        self.flush();
        let v = self.k(pc);
        self.st(v, O_PC);
        self.b.ins().return_(&[]);
    }
    /// Retour au répartiteur ; PC déjà posé par une exception.
    fn leave_exc(&mut self) {
        self.flush();
        self.b.ins().return_(&[]);
    }
    /// Suite de l'exécution en `pc` : bloc de la région, ou autre région par la table.
    fn goto(&mut self, pc: u32) {
        if let (Some(&blk), false) = (self.blocks.get(&pc), self.mode.verify) {
            self.flush_fprf();
            if self.idle {
                // Boucle d'attente : le reste de la tranche est passé d'un coup.
                let (left, io) = (self.left, self.idle_io);
                let (l, f, z) = (self.b.use_var(left), self.b.use_var(io), self.k(0));
                let l = self.b.ins().select(f, l, z);
                self.b.def_var(left, l);
            }
            self.b.ins().jump(blk, &[]);
            return;
        }
        if self.mode.verify {
            return self.leave_to(pc);
        }
        self.flush();
        let p = self.k(pc);
        self.st(p, O_PC);
        let t = self.ctab;
        let l2 = self.b.ins().load(I64, Self::fl(), t, (pc >> PAGE) as i32 * 8);
        let f = self.b.ins().load(I64, Self::fl(), l2, ((pc >> 2) as usize & (PAGE_WORDS - 1)) as i32 * 8);
        self.chain(f);
    }
    fn chain(&mut self, f: Value) {
        let (go, out) = (self.b.create_block(), self.cold());
        self.b.ins().brif(f, go, &[], out, &[]);
        self.b.switch_to_block(out);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(go);
        let (s, c) = (self.sig_tail, self.ctx);
        self.b.ins().return_call_indirect(s, f, &[c]);
    }
    fn goto_dyn(&mut self, pc: Value) {
        self.flush();
        self.st(pc, O_PC);
        if self.mode.verify {
            self.b.ins().return_(&[]);
            return;
        }
        let x = self.zx(pc);
        let i = self.b.ins().ushr_imm_u(x, PAGE as i64);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let t = self.ctab;
        let at = self.b.ins().iadd(t, i);
        let l2 = self.b.ins().load(I64, Self::fl(), at, 0);
        // (pc >> 2 & masque) × 8
        let j = self.b.ins().ishl_imm_u(x, 1);
        let j = self.b.ins().band_imm_u(j, ((PAGE_WORDS - 1) * 8) as i64);
        let at = self.b.ins().iadd(l2, j);
        let f = self.b.ins().load(I64, Self::fl(), at, 0);
        self.chain(f);
    }

    /// Appel de l'interpréteur pour `op` : registres lus rangés, registres écrits relus. Rend les raisons de sortie.
    fn interp(&mut self, op: u32) -> Value {
        let (w, rd) = access(op);
        for i in 0..N_VARS {
            if rd >> i & 1 != 0 && self.dirty >> i & 1 != 0 {
                let v = self.var(i);
                self.st(v, slot(i));
            }
        }
        self.flush_left();
        self.flush_fprf();
        let (c, o, p) = (self.ctx, self.k(op), self.k(self.pc));
        let ev = self.call(self.sig_interp, H_INTERP, &[c, o, p]).unwrap();
        for i in 0..N_VARS {
            if w >> i & 1 != 0 {
                let v = self.ld(vty(i), slot(i));
                self.set_var(i, v);
            }
        }
        let l = self.ld(I32, O_LEFT);
        let left = self.left;
        self.b.def_var(left, l);
        ev
    }
    /// Instruction par l'interpréteur, au milieu d'un bloc ; une exception quitte la région.
    fn slow(&mut self, op: u32) {
        let ev = self.interp(op);
        if matches!(op >> 26, 4 | 59 | 63) {
            self.pend = None;
            self.pend_cc = None;
        }
        let x = self.b.ins().band_imm_u(ev, EV_EXC as i64);
        let (out, cont) = (self.cold(), self.b.create_block());
        self.b.ins().brif(x, out, &[], cont, &[]);
        self.b.switch_to_block(out);
        self.leave_exc();
        self.b.switch_to_block(cont);
    }
    /// Instruction qui finit la région.
    fn end_op(&mut self, op: u32) {
        if op >> 26 == 19 && Op(op).xo10() == 150 {
            return self.goto(self.pc.wrapping_add(4));
        }
        if op >> 26 == 19 && Op(op).xo10() == 50 {
            return self.rfi(op);
        }
        self.flush();
        let (c, o, p) = (self.ctx, self.k(op), self.k(self.pc));
        let ev = self.call(self.sig_interp, H_INTERP, &[c, o, p]).unwrap();
        if op >> 26 == 1 && !self.mode.verify {
            // Appel de la machine : suite tout de suite, par la table (relue : le mode a pu changer).
            let (out, go) = (self.cold(), self.b.create_block());
            self.b.ins().brif(ev, out, &[], go, &[]);
            self.b.switch_to_block(out);
            self.b.ins().return_(&[]);
            self.b.switch_to_block(go);
            let pc = self.ld(I32, O_PC);
            self.ctab = self.ld(I64, O_CTAB);
            let x = self.zx(pc);
            let i = self.b.ins().ushr_imm_u(x, PAGE as i64);
            let i = self.b.ins().ishl_imm_u(i, 3);
            let at = self.b.ins().iadd(self.ctab, i);
            let l2 = self.b.ins().load(I64, Self::fl(), at, 0);
            let j = self.b.ins().ishl_imm_u(x, 1);
            let j = self.b.ins().band_imm_u(j, ((PAGE_WORDS - 1) * 8) as i64);
            let at = self.b.ins().iadd(l2, j);
            let f = self.b.ins().load(I64, Self::fl(), at, 0);
            return self.chain(f);
        }
        self.b.ins().return_(&[]);
    }

    // --- Mémoire ---

    /// Adresse de l'hôte (0 : chemin lent) de la page de `ea`, et `ea` sur 64 bits.
    fn host(&mut self, ea: Value) -> (Value, Value) {
        let x = self.zx(ea);
        let i = self.b.ins().ushr_imm_u(x, PAGE as i64);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let t = self.dtab;
        let at = self.b.ins().iadd(t, i);
        let e = self.b.ins().load(I64, Self::fl(), at, 0);
        (e, x)
    }
    fn after_slow(&mut self) {
        let l = self.ld(I32, O_LEFT);
        let left = self.left;
        self.b.def_var(left, l);
        if self.mode.faults {
            let ev = self.ld(I32, O_EVENT);
            let x = self.b.ins().band_imm_u(ev, EV_EXC as i64);
            let (out, cont) = (self.cold(), self.cold());
            self.b.ins().brif(x, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.leave_exc();
            self.b.switch_to_block(cont);
        }
    }
    /// Lecture de `n` octets (1, 2, 4 : I32 étendu par des zéros ; 8 : I64), ordre du PowerPC.
    fn load(&mut self, ea: Value, n: u32) -> Value {
        let ty = if n == 8 { I64 } else { I32 };
        let (slow, join) = (self.cold(), self.b.create_block());
        self.b.append_block_param(join, ty);
        let (e, x) = self.host(ea);
        let fast = self.b.create_block();
        self.b.ins().brif(e, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        if !self.mode.verify {
            let at = self.b.ins().iadd(e, x);
            let v = match n {
                1 => self.b.ins().uload8(I32, Self::gfl(), at, 0),
                2 => {
                    let h = self.b.ins().load(I16, Self::gfl(), at, 0);
                    let h = self.b.ins().bswap(h);
                    self.b.ins().uextend(I32, h)
                }
                4 => {
                    let w = self.b.ins().load(I32, Self::gfl(), at, 0);
                    self.b.ins().bswap(w)
                }
                _ => {
                    let w = self.b.ins().load(I64, Self::gfl(), at, 0);
                    self.b.ins().bswap(w)
                }
            };
            self.b.ins().jump(join, &[BlockArg::Value(v)]);
        } else {
            self.b.ins().jump(slow, &[]);
        }
        self.b.switch_to_block(slow);
        self.flush_left();
        let p = self.k(self.pc);
        self.st(p, O_PC);
        let (c, k) = (self.ctx, self.k(n));
        let v = self.call(self.sig_load, H_LOAD, &[c, ea, k]).unwrap();
        self.after_slow();
        if self.idle {
            let (io, one) = (self.idle_io, self.k(1));
            self.b.def_var(io, one);
        }
        let v = if n == 8 { v } else { self.b.ins().ireduce(I32, v) };
        self.b.ins().jump(join, &[BlockArg::Value(v)]);
        self.b.switch_to_block(join);
        self.b.block_params(join)[0]
    }
    /// Écriture de `n` octets (v : I32, I64 si n = 8).
    fn store(&mut self, ea: Value, n: u32, v: Value) {
        let (slow, join) = (self.cold(), self.b.create_block());
        let (e, x) = self.host(ea);
        let fast = self.b.create_block();
        self.b.ins().brif(e, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        if !self.mode.verify {
            let at = self.b.ins().iadd(e, x);
            match n {
                1 => {
                    self.b.ins().istore8(Self::gfl(), v, at, 0);
                }
                2 => {
                    let h = self.b.ins().ireduce(I16, v);
                    let h = self.b.ins().bswap(h);
                    self.b.ins().store(Self::gfl(), h, at, 0);
                }
                _ => {
                    let w = self.b.ins().bswap(v);
                    self.b.ins().store(Self::gfl(), w, at, 0);
                }
            }
            self.b.ins().jump(join, &[]);
        } else {
            self.b.ins().jump(slow, &[]);
        }
        self.b.switch_to_block(slow);
        self.flush_left();
        let p = self.k(self.pc);
        self.st(p, O_PC);
        let (c, k) = (self.ctx, self.k(n));
        let w = match n {
            8 => v,
            4 => self.zx(v),
            _ => {
                let m = self.b.ins().band_imm_u(v, (1i64 << (8 * n)) - 1);
                self.zx(m)
            }
        };
        self.call(self.sig_store, H_STORE, &[c, ea, k, w]);
        self.after_slow();
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
    }

    /// Entiers : 0 lwz, 1 lbz, 2 stw, 3 stb, 4 lhz, 5 lha, 6 sth.
    fn int_ls(&mut self, kind: u32, d: usize, a: usize, ea: Value, upd: bool) {
        match kind {
            0 | 1 | 4 | 5 => {
                let v = self.load(ea, match kind {
                    0 => 4,
                    1 => 1,
                    _ => 2,
                });
                let v = if kind == 5 {
                    let h = self.b.ins().ireduce(I16, v);
                    self.b.ins().sextend(I32, h)
                } else {
                    v
                };
                self.set(d, v);
            }
            _ => {
                let v = self.r(d);
                self.store(ea, match kind {
                    2 => 4,
                    3 => 1,
                    _ => 2,
                }, v);
            }
        }
        if upd {
            self.set(a, ea);
        }
    }

    // --- Champs CR et XER ---

    fn so(&mut self) -> Value {
        self.var(V_SO)
    }
    fn set_cmp(&mut self, f: usize, x: Value, y: Value, signed: bool) {
        let (a, b) = if signed { (self.b.ins().sextend(I64, x), self.b.ins().sextend(I64, y)) } else { (self.zx(x), self.zx(y)) };
        let d = self.b.ins().isub(a, b);
        let d = self.b.ins().ishl_imm_u(d, 1);
        let so = self.so();
        let so = self.zx(so);
        let c = self.b.ins().bor(d, so);
        self.set_var(V_CR + f, c);
        self.cmp[f] = Some(Cmp::Int(x, y, signed));
    }
    fn cr0(&mut self, v: Value) {
        let z = self.k(0);
        let a = self.b.ins().sextend(I64, v);
        let d = self.b.ins().ishl_imm_u(a, 1);
        let so = self.so();
        let so = self.zx(so);
        let c = self.b.ins().bor(d, so);
        self.set_var(V_CR, c);
        self.cmp[0] = Some(Cmp::Int(v, z, true));
    }
    fn rc(&mut self, o: Op, v: Value) {
        if o.rc() {
            self.cr0(v);
        }
    }
    /// Bit du registre CR (booléen I8).
    fn cr_bool(&mut self, i: usize) -> Value {
        let f = i >> 2;
        match (self.cmp[f], i & 3) {
            (Some(Cmp::Int(x, y, s)), k @ 0..=2) => {
                let cc = match (k, s) {
                    (0, true) => IntCC::SignedLessThan,
                    (0, false) => IntCC::UnsignedLessThan,
                    (1, true) => IntCC::SignedGreaterThan,
                    (1, false) => IntCC::UnsignedGreaterThan,
                    _ => IntCC::Equal,
                };
                return self.b.ins().icmp(cc, x, y);
            }
            (Some(Cmp::Float(x, y)), k) => {
                let cc = match k {
                    0 => FloatCC::LessThan,
                    1 => FloatCC::GreaterThan,
                    2 => FloatCC::Equal,
                    _ => FloatCC::Unordered,
                };
                return self.b.ins().fcmp(cc, x, y);
            }
            _ => {}
        }
        let c = self.var(V_CR + f);
        match i & 3 {
            0 => {
                let m = self.b.ins().band_imm_u(c, 1 << 62);
                self.b.ins().icmp_imm_u(IntCC::NotEqual, m, 0)
            }
            1 => self.b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, c, 2),
            2 => {
                let m = self.b.ins().band_imm_u(c, 0x1_FFFF_FFFE);
                self.b.ins().icmp_imm_u(IntCC::Equal, m, 0)
            }
            _ => {
                let m = self.b.ins().band_imm_u(c, 1);
                self.b.ins().ireduce(I8, m)
            }
        }
    }
    /// Pose un bit (v : booléen I8) du registre CR.
    fn set_cr_bit(&mut self, i: usize, v: Value) {
        let f = i >> 2;
        let c = self.var(V_CR + f);
        let v = self.b.ins().uextend(I64, v);
        // GT mis sous sa forme explicite (bit 63 inverse, bit 40 posé) pour ne pas dépendre des autres bits.
        let gt = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, c, 2);
        let ngt = self.b.ins().uextend(I64, gt);
        let h = self.b.ins().ishl_imm_u(ngt, 63);
        let m = self.b.ins().band_imm_u(c, i64::MAX);
        let m = self.b.ins().bor(m, h);
        let m = self.b.ins().bor_imm_u(m, 1 << 40);
        let n = match i & 3 {
            0 => {
                let m = self.b.ins().band_imm_s(m, !(1i64 << 62));
                let s = self.b.ins().ishl_imm_u(v, 62);
                self.b.ins().bor(m, s)
            }
            1 => {
                let m = self.b.ins().band_imm_u(m, i64::MAX);
                let s = self.b.ins().bxor_imm_u(v, 1);
                let s = self.b.ins().ishl_imm_u(s, 63);
                self.b.ins().bor(m, s)
            }
            2 => {
                let m = self.b.ins().band_imm_s(m, !0x1_FFFF_FFFEi64);
                let s = self.b.ins().bxor_imm_u(v, 1);
                let s = self.b.ins().ishl_imm_u(s, 1);
                self.b.ins().bor(m, s)
            }
            _ => {
                let m = self.b.ins().band_imm_s(m, -2);
                self.b.ins().bor(m, v)
            }
        };
        self.set_var(V_CR + f, n);
    }
    /// Quatre bits d'un champ (I32).
    fn cr_nibble(&mut self, f: usize) -> Value {
        let mut v = None;
        for k in 0..4 {
            let b = self.cr_bool(4 * f + k);
            let b = self.b2i(b);
            let b = self.b.ins().ishl_imm_u(b, 3 - k as i64);
            v = Some(match v {
                None => b,
                Some(x) => self.b.ins().bor(x, b),
            });
        }
        v.unwrap()
    }
    /// Champ CR d'après quatre bits (I32).
    fn cr_from(&mut self, f: usize, v: Value) {
        let x = self.zx(v);
        let so = self.b.ins().band_imm_u(x, 1);
        let t = self.b.ins().band_imm_u(x, 2);
        let eq = self.b.ins().bxor_imm_u(t, 2);
        let t = self.b.ins().band_imm_u(x, 8);
        let lt = self.b.ins().ishl_imm_u(t, 59);
        let t = self.b.ins().band_imm_u(x, 4);
        let t = self.b.ins().bxor_imm_u(t, 4);
        let gt = self.b.ins().ishl_imm_u(t, 61);
        let c = self.b.ins().bor(so, eq);
        let c = self.b.ins().bor(c, lt);
        let c = self.b.ins().bor(c, gt);
        let c = self.b.ins().bor_imm_u(c, 1 << 40);
        self.set_var(V_CR + f, c);
    }
    fn set_ov(&mut self, v: Value) {
        self.set_var(V_OV, v);
        let so = self.so();
        let so = self.b.ins().bor(so, v);
        self.set_var(V_SO, so);
    }

    /// x + y + c (c : I32, 0 ou 1).
    fn add3(&mut self, o: Op, x: Value, y: Value, c: Option<Value>, ca: bool) {
        let r = match c {
            None => {
                let r = self.b.ins().iadd(x, y);
                if ca {
                    let t = self.b.ins().icmp(IntCC::UnsignedLessThan, r, x);
                    let t = self.b2i(t);
                    self.set_var(V_CA, t);
                }
                r
            }
            Some(c) if ca => {
                let (a, b, c) = (self.zx(x), self.zx(y), self.zx(c));
                let t = self.b.ins().iadd(a, b);
                let t = self.b.ins().iadd(t, c);
                let h = self.b.ins().ushr_imm_u(t, 32);
                let h = self.b.ins().ireduce(I32, h);
                self.set_var(V_CA, h);
                self.b.ins().ireduce(I32, t)
            }
            Some(c) => {
                let t = self.b.ins().iadd(x, y);
                self.b.ins().iadd(t, c)
            }
        };
        if o.oe() {
            let p = self.b.ins().bxor(x, r);
            let q = self.b.ins().bxor(y, r);
            let v = self.b.ins().band(p, q);
            let v = self.b.ins().ushr_imm_u(v, 31);
            self.set_ov(v);
        }
        self.set(o.d(), r);
        self.rc(o, r);
    }
    /// y − x (avec CA si `ca`).
    fn subf(&mut self, o: Op, x: Value, y: Value, ca: bool) {
        let r = self.b.ins().isub(y, x);
        if ca {
            let t = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, y, x);
            let t = self.b2i(t);
            self.set_var(V_CA, t);
        }
        if o.oe() {
            let p = self.b.ins().bxor(x, y);
            let q = self.b.ins().bxor(y, r);
            let v = self.b.ins().band(p, q);
            let v = self.b.ins().ushr_imm_u(v, 31);
            self.set_ov(v);
        }
        self.set(o.d(), r);
        self.rc(o, r);
    }
    fn logic(&mut self, o: Op, v: Value) {
        self.set(o.a(), v);
        self.rc(o, v);
    }
    fn rot(&mut self, x: Value, n: u32, m: u32) -> Value {
        if n == 0 {
            return if m == !0 { x } else { self.b.ins().band_imm_u(x, m as i64) };
        }
        if m == !0u32 << n {
            return self.b.ins().ishl_imm_u(x, n as i64);
        }
        if m == !0u32 >> (32 - n) {
            return self.b.ins().ushr_imm_u(x, 32 - n as i64);
        }
        if m & !(!0u32 << n) == 0 {
            let s = self.b.ins().ishl_imm_u(x, n as i64);
            return self.b.ins().band_imm_u(s, m as i64);
        }
        if m & !(!0u32 >> (32 - n)) == 0 {
            let s = self.b.ins().ushr_imm_u(x, 32 - n as i64);
            return self.b.ins().band_imm_u(s, m as i64);
        }
        let s = self.b.ins().rotl_imm_u(x, n as i64);
        if m == !0 {
            s
        } else {
            self.b.ins().band_imm_u(s, m as i64)
        }
    }

    // --- Instructions ---

    fn instr(&mut self, op: u32) {
        let o = Op(op);
        let (d, a, b) = (o.d(), o.a(), o.b());
        match o.pri() {
            4 => self.ps(o),
            7 => {
                let x = self.r(a);
                let v = self.b.ins().imul_imm_s(x, o.simm() as i32 as i64);
                self.set(d, v);
            }
            8 => {
                let x = self.r(a);
                let y = self.k(o.simm());
                let v = self.b.ins().isub(y, x);
                let t = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, y, x);
                let t = self.b2i(t);
                self.set_var(V_CA, t);
                self.set(d, v);
            }
            10 | 11 => {
                let x = self.r(a);
                let y = self.k(if o.pri() == 10 { o.uimm() } else { o.simm() });
                self.set_cmp(o.crfd(), x, y, o.pri() == 11);
            }
            12 | 13 => {
                let x = self.r(a);
                let v = self.b.ins().iadd_imm_s(x, o.simm() as i32 as i64);
                let t = self.b.ins().icmp(IntCC::UnsignedLessThan, v, x);
                let t = self.b2i(t);
                // Somme avec zéro : pas de retenue (v = x, non inférieur).
                self.set_var(V_CA, t);
                self.set(d, v);
                if o.pri() == 13 {
                    self.cr0(v);
                }
            }
            14 | 15 => {
                let imm = if o.pri() == 14 { o.simm() } else { op << 16 };
                let v = self.ea_imm(a, imm);
                self.set(d, v);
            }
            19 => match o.xo10() {
                0 => {
                    let s = a >> 2;
                    let c = self.var(V_CR + s);
                    let k = self.cmp[s];
                    self.set_var(V_CR + o.crfd(), c);
                    self.cmp[o.crfd()] = k;
                }
                x => {
                    if d == a && a == b && matches!(x, 193 | 289) {
                        let v = self.b.ins().iconst(I8, (x == 289) as i64);
                        return self.set_cr_bit(d, v);
                    }
                    let (p, q) = (self.cr_bool(a), self.cr_bool(b));
                    let v = match x {
                        33 | 449 => self.b.ins().bor(p, q),
                        193 | 289 => self.b.ins().bxor(p, q),
                        225 | 257 => self.b.ins().band(p, q),
                        129 => {
                            let n = self.b.ins().bxor_imm_u(q, 1);
                            self.b.ins().band(p, n)
                        }
                        417 => {
                            let n = self.b.ins().bxor_imm_u(q, 1);
                            self.b.ins().bor(p, n)
                        }
                        _ => return self.slow(op),
                    };
                    let v = if matches!(x, 33 | 225 | 289) { self.b.ins().bxor_imm_u(v, 1) } else { v };
                    self.set_cr_bit(d, v);
                }
            },
            20 => {
                let (x, y) = (self.r(d), self.r(a));
                let m = mask(op >> 6 & 31, op >> 1 & 31);
                let s = self.rot(x, b as u32, m);
                let k = self.b.ins().band_imm_u(y, !m as i64);
                let v = self.b.ins().bor(s, k);
                self.logic(o, v);
            }
            21 => {
                let x = self.r(d);
                let v = self.rot(x, b as u32, mask(op >> 6 & 31, op >> 1 & 31));
                self.logic(o, v);
            }
            23 => {
                let (x, n) = (self.r(d), self.r(b));
                let n = self.b.ins().band_imm_u(n, 31);
                let s = self.b.ins().rotl(x, n);
                let v = self.b.ins().band_imm_u(s, mask(op >> 6 & 31, op >> 1 & 31) as i64);
                self.logic(o, v);
            }
            24..=29 => {
                let x = self.r(d);
                let imm = if o.pri() & 1 == 0 { o.uimm() } else { op << 16 };
                let v = match o.pri() {
                    24 | 25 if imm == 0 => x,
                    24 | 25 => self.b.ins().bor_imm_u(x, imm as i64),
                    26 | 27 => self.b.ins().bxor_imm_u(x, imm as i64),
                    _ => self.b.ins().band_imm_u(x, imm as i64),
                };
                self.set(a, v);
                if o.pri() >= 28 {
                    self.cr0(v);
                }
            }
            31 => self.instr31(o),
            46 | 47 => self.multiple(o),
            32..=45 => {
                let k = o.pri() - 32;
                let ea = self.ea_imm(a, o.simm());
                self.int_ls(k >> 1, d, a, ea, k & 1 != 0);
            }
            48..=55 => {
                let k = o.pri() - 48;
                self.need_fp();
                let ea = self.ea_imm(a, o.simm());
                self.fp_ls(k >> 1, d, ea);
                if k & 1 != 0 {
                    self.set(a, ea);
                }
            }
            56 | 57 | 60 | 61 => {
                let ea = self.ea_imm(a, o.simm12());
                self.psq(o, ea, o.pri() < 58, op >> 15 & 1 != 0, (op >> 12 & 7) as usize, o.pri() & 1 != 0);
            }
            59 => self.fp59(o),
            63 => self.fp63(o),
            _ => self.slow(op),
        }
    }

    fn instr31(&mut self, o: Op) {
        let op = o.0;
        let (d, a, b) = (o.d(), o.a(), o.b());
        let xo = o.xo10();
        match xo & 0x1FF {
            8 | 40 => {
                let (x, y) = (self.r(a), self.r(b));
                return self.subf(o, x, y, xo & 0x1FF == 8);
            }
            104 => {
                let (x, y) = (self.r(a), self.k(0));
                return self.subf(o, x, y, false);
            }
            10 | 266 => {
                let (x, y) = (self.r(a), self.r(b));
                return self.add3(o, x, y, None, xo & 0x1FF == 10);
            }
            k @ (136 | 138 | 200 | 202 | 232 | 234) => {
                let x = self.r(a);
                let x = if matches!(k, 136 | 200 | 232) { self.b.ins().bnot(x) } else { x };
                let y = match k {
                    136 | 138 => self.r(b),
                    200 | 202 => self.k(0),
                    _ => self.k(!0),
                };
                let c = self.var(V_CA);
                return self.add3(o, x, y, Some(c), true);
            }
            11 | 75 if xo < 512 => {
                let (x, y) = (self.r(a), self.r(b));
                let (x, y) = if xo == 11 { (self.zx(x), self.zx(y)) } else { (self.b.ins().sextend(I64, x), self.b.ins().sextend(I64, y)) };
                let p = self.b.ins().imul(x, y);
                let p = self.b.ins().ushr_imm_u(p, 32);
                let v = self.b.ins().ireduce(I32, p);
                self.set(d, v);
                return self.rc(o, v);
            }
            235 => {
                let (x, y) = (self.r(a), self.r(b));
                let v = self.b.ins().imul(x, y);
                if o.oe() {
                    let (p, q) = (self.b.ins().sextend(I64, x), self.b.ins().sextend(I64, y));
                    let w = self.b.ins().imul(p, q);
                    let s = self.b.ins().sextend(I64, v);
                    let n = self.b.ins().icmp(IntCC::NotEqual, w, s);
                    let n = self.b2i(n);
                    self.set_ov(n);
                }
                self.set(d, v);
                return self.rc(o, v);
            }
            k @ (459 | 491) => {
                let (x, y) = (self.r(a), self.r(b));
                let one = self.k(1);
                let zero = self.b.ins().icmp_imm_u(IntCC::Equal, y, 0);
                let (bad, v);
                if k == 459 {
                    bad = zero;
                    let s = self.b.ins().select(bad, one, y);
                    let q = self.b.ins().udiv(x, s);
                    let z = self.k(0);
                    v = self.b.ins().select(bad, z, q);
                } else {
                    let m = self.b.ins().icmp_imm_s(IntCC::Equal, x, i32::MIN as i64);
                    let n = self.b.ins().icmp_imm_s(IntCC::Equal, y, -1);
                    let mn = self.b.ins().band(m, n);
                    bad = self.b.ins().bor(zero, mn);
                    let s = self.b.ins().select(bad, one, y);
                    let q = self.b.ins().sdiv(x, s);
                    let z = self.b.ins().sshr_imm_u(x, 31);
                    v = self.b.ins().select(bad, z, q);
                }
                if o.oe() {
                    let t = self.b2i(bad);
                    self.set_ov(t);
                }
                self.set(d, v);
                return self.rc(o, v);
            }
            _ => {}
        }
        match xo {
            0 | 32 => {
                let (x, y) = (self.r(a), self.r(b));
                self.set_cmp(o.crfd(), x, y, xo == 0);
            }
            19 => {
                let mut v = self.k(0);
                for f in 0..8 {
                    let n = self.cr_nibble(f);
                    let n = self.b.ins().ishl_imm_u(n, 28 - 4 * f as i64);
                    v = self.b.ins().bor(v, n);
                }
                self.set(d, v);
            }
            144 => {
                let x = self.r(d);
                for f in 0..8 {
                    if op >> (19 - f) & 1 != 0 {
                        let n = self.b.ins().ushr_imm_u(x, 28 - 4 * f as i64);
                        let n = self.b.ins().band_imm_u(n, 15);
                        self.cr_from(f as usize, n);
                    }
                }
            }
            23 | 55 | 87 | 119 | 151 | 183 | 215 | 247 | 279 | 311 | 343 | 375 | 407 | 439 => {
                let ea = self.ea_x(a, b);
                self.int_ls(xo >> 6, d, a, ea, xo & 32 != 0);
            }
            534 | 790 => {
                let ea = self.ea_x(a, b);
                let v = self.load(ea, if xo == 534 { 4 } else { 2 });
                let v = self.b.ins().bswap(v);
                let v = if xo == 790 { self.b.ins().ushr_imm_u(v, 16) } else { v };
                self.set(d, v);
            }
            662 | 918 => {
                let ea = self.ea_x(a, b);
                let v = self.r(d);
                let v = self.b.ins().bswap(v);
                let v = if xo == 918 { self.b.ins().ushr_imm_u(v, 16) } else { v };
                self.store(ea, if xo == 662 { 4 } else { 2 }, v);
            }
            535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 => {
                self.need_fp();
                let ea = self.ea_x(a, b);
                self.fp_ls(xo >> 6 & 3, d, ea);
                if xo & 32 != 0 {
                    self.set(a, ea);
                }
            }
            983 => {
                self.need_fp();
                let ea = self.ea_x(a, b);
                let x = self.var(V_F + 2 * d);
                let x = self.b.ins().bitcast(I64, MemFlagsData::new(), x);
                let x = self.b.ins().ireduce(I32, x);
                self.store(ea, 4, x);
            }
            24 | 536 => {
                let (x, n) = (self.r(d), self.r(b));
                let big = self.b.ins().band_imm_u(n, 32);
                let m = self.b.ins().band_imm_u(n, 31);
                let s = if xo == 24 { self.b.ins().ishl(x, m) } else { self.b.ins().ushr(x, m) };
                let z = self.k(0);
                let v = self.b.ins().select(big, z, s);
                self.logic(o, v);
            }
            792 => {
                let (x, n) = (self.r(d), self.r(b));
                let n = self.b.ins().band_imm_u(n, 63);
                let lx = self.b.ins().sextend(I64, x);
                let ln = self.zx(n);
                let s = self.b.ins().sshr(lx, ln);
                let v = self.b.ins().ireduce(I32, s);
                // Bits perdus : différents de zéro si le retour à gauche ne rend pas x.
                let back = self.b.ins().ishl(s, ln);
                let lost = self.b.ins().icmp(IntCC::NotEqual, back, lx);
                let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
                let ca = self.b.ins().band(lost, neg);
                let ca = self.b2i(ca);
                self.set_var(V_CA, ca);
                self.logic(o, v);
            }
            824 => {
                let x = self.r(d);
                let v = if b == 0 { x } else { self.b.ins().sshr_imm_u(x, b as i64) };
                let lost = self.b.ins().band_imm_u(x, (1i64 << b) - 1);
                let lost = self.b.ins().icmp_imm_u(IntCC::NotEqual, lost, 0);
                let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
                let ca = self.b.ins().band(lost, neg);
                let ca = self.b2i(ca);
                self.set_var(V_CA, ca);
                self.logic(o, v);
            }
            26 | 922 | 954 => {
                let x = self.r(d);
                let v = match xo {
                    26 => self.b.ins().clz(x),
                    922 => {
                        let h = self.b.ins().ireduce(I16, x);
                        self.b.ins().sextend(I32, h)
                    }
                    _ => {
                        let h = self.b.ins().ireduce(I8, x);
                        self.b.ins().sextend(I32, h)
                    }
                };
                self.logic(o, v);
            }
            28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 => {
                let (x, y) = (self.r(d), self.r(b));
                let v = match xo {
                    28 => self.b.ins().band(x, y),
                    60 => self.b.ins().band_not(x, y),
                    124 => {
                        let t = self.b.ins().bor(x, y);
                        self.b.ins().bnot(t)
                    }
                    284 => {
                        let t = self.b.ins().bxor(x, y);
                        self.b.ins().bnot(t)
                    }
                    316 => self.b.ins().bxor(x, y),
                    412 => self.b.ins().bor_not(x, y),
                    444 if d == b => x,
                    444 => self.b.ins().bor(x, y),
                    _ => {
                        let t = self.b.ins().band(x, y);
                        self.b.ins().bnot(t)
                    }
                };
                self.logic(o, v);
            }
            54 | 86 | 246 | 278 | 566 | 598 | 854 | 758 => {}
            1014 => self.zero_line(o),
            470 => self.supervisor(op),
            83 => {
                self.supervisor_if(op, |e| {
                    let v = e.ld(I32, O_MSR);
                    e.set(d, v);
                });
            }
            146 => self.mtmsr(o),
            // Horloge (mftb) : (fin de tranche − reste) / diviseur + décalage, comme `Cpu::tb`.
            371 if matches!(o.spr(), 268 | 269) && !self.mode.verify => {
                let l = self.b.use_var(self.left);
                let l = self.b.ins().sextend(I64, l);
                let end = self.ld(I64, O_END);
                let now = self.b.ins().isub(end, l);
                let div = self.ld(I64, O_TB_DIV);
                let t = self.b.ins().udiv(now, div);
                let off = self.ld(I64, O_TB_OFF);
                let t = self.b.ins().iadd(t, off);
                let t = if o.spr() == 269 { self.b.ins().ushr_imm_u(t, 32) } else { t };
                let v = self.b.ins().ireduce(I32, t);
                self.set(d, v);
            }
            339 if is_plain(o.spr()) => {
                let s = o.spr();
                self.supervisor_if(op, |e| {
                    let v = e.read_plain(s);
                    e.set(d, v);
                });
            }
            467 if is_plain(o.spr()) => {
                let s = o.spr();
                self.supervisor_if(op, |e| {
                    let v = e.r(d);
                    e.write_plain(s, v);
                });
            }
            339 if matches!(o.spr(), 1 | 8 | 9) => {
                let v = match o.spr() {
                    8 => self.var(V_LR),
                    9 => self.var(V_CTR),
                    _ => {
                        let (ca, ov, so) = (self.var(V_CA), self.var(V_OV), self.var(V_SO));
                        let x = self.ld(I32, O_XER);
                        let ca = self.b.ins().ishl_imm_u(ca, 29);
                        let ov = self.b.ins().ishl_imm_u(ov, 30);
                        let so = self.b.ins().ishl_imm_u(so, 31);
                        let v = self.b.ins().bor(x, ca);
                        let v = self.b.ins().bor(v, ov);
                        self.b.ins().bor(v, so)
                    }
                };
                self.set(d, v);
            }
            467 if matches!(o.spr(), 1 | 8 | 9) => {
                let v = self.r(d);
                match o.spr() {
                    8 => self.set_var(V_LR, v),
                    9 => self.set_var(V_CTR, v),
                    _ => {
                        let x = self.b.ins().band_imm_u(v, 0x7F);
                        self.st(x, O_XER);
                        let so = self.b.ins().ushr_imm_u(v, 31);
                        self.set_var(V_SO, so);
                        let t = self.b.ins().ushr_imm_u(v, 30);
                        let t = self.b.ins().band_imm_u(t, 1);
                        self.set_var(V_OV, t);
                        let t = self.b.ins().ushr_imm_u(v, 29);
                        let t = self.b.ins().band_imm_u(t, 1);
                        self.set_var(V_CA, t);
                    }
                }
            }
            _ => self.slow(op),
        }
    }

    /// Mode superviseur (MSR[PR] nul) : corps en ligne ; sinon l'interpréteur lève l'exception.
    fn supervisor_if(&mut self, op: u32, f: impl FnOnce(&mut Self)) {
        let m = self.ld(I32, O_MSR);
        let m = self.b.ins().band_imm_u(m, MSR_PR as i64);
        let (slow, fast, join) = (self.cold(), self.b.create_block(), self.b.create_block());
        self.b.ins().brif(m, slow, &[], fast, &[]);
        self.b.switch_to_block(slow);
        let before = self.dirty;
        self.slow(op);
        self.b.ins().jump(join, &[]);
        let after = self.dirty;
        self.dirty = before;
        self.b.switch_to_block(fast);
        f(self);
        self.b.ins().jump(join, &[]);
        self.dirty |= after;
        self.b.switch_to_block(join);
    }
    fn supervisor(&mut self, op: u32) {
        self.supervisor_if(op, |_| {});
    }
    fn read_plain(&mut self, s: usize) -> Value {
        if (912..920).contains(&s) {
            return self.ld(I32, O_GQR + 4 * (s as i32 - 912));
        }
        let p = self.ld(I64, O_SPRS);
        self.b.ins().load(I32, Self::fl(), p, 4 * s as i32)
    }
    fn write_plain(&mut self, s: usize, v: Value) {
        if (912..920).contains(&s) {
            return self.st(v, O_GQR + 4 * (s as i32 - 912));
        }
        let p = self.ld(I64, O_SPRS);
        self.b.ins().store(Self::fl(), v, p, 4 * s as i32);
    }
    /// mtmsr : seul EE change et rien n'attend → suite de la région ; sinon retour au répartiteur.
    fn mtmsr(&mut self, o: Op) {
        let v = self.r(o.d());
        let old = self.ld(I32, O_MSR);
        let x = self.b.ins().bxor(v, old);
        let x = self.msr_slow(v, old, x);
        let (slow, fast) = (self.cold(), self.b.create_block());
        self.b.ins().brif(x, slow, &[], fast, &[]);
        self.b.switch_to_block(slow);
        self.flush();
        let (c, w, pc) = (self.ctx, self.k(o.0), self.k(self.pc));
        self.call(self.sig_interp, H_INTERP, &[c, w, pc]);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(fast);
        self.st(v, O_MSR);
        self.fp_ok = false;
    }
    /// Non nul si le changement de MSR (x : bits changés) demande le répartiteur : traduction d'adresses ou privilège
    /// changés, ou interruption en attente désormais permise.
    fn msr_slow(&mut self, v: Value, old: Value, x: Value) -> Value {
        let x = self.b.ins().band_imm_u(x, !(MSR_EE | MSR_FP | MSR_FE | 0x1002) as i64);
        let pr = self.b.ins().band_imm_u(old, MSR_PR as i64);
        let x = self.b.ins().bor(x, pr);
        let (e, d) = (self.ld(I8, O_EXT), self.ld(I8, O_DECP));
        let p = self.b.ins().bor(e, d);
        let p = self.b.ins().uextend(I32, p);
        let ee = self.b.ins().band_imm_u(v, MSR_EE as i64);
        let z = self.k(0);
        let p = self.b.ins().select(ee, p, z);
        self.b.ins().bor(x, p)
    }
    /// rfi : même règle, suite à l'adresse de SRR0.
    fn rfi(&mut self, op: u32) {
        let old = self.ld(I32, O_MSR);
        let s1 = self.read_plain(SPR_SRR1);
        const M: u32 = 0x87C0_FF73;
        let a = self.b.ins().band_imm_u(old, !(M | 0x4_0000) as i64);
        let n = self.b.ins().band_imm_u(s1, (M & !0x4_0000) as i64);
        let v = self.b.ins().bor(a, n);
        let x = self.b.ins().bxor(v, old);
        let x = self.msr_slow(v, old, x);
        let (slow, fast) = (self.cold(), self.b.create_block());
        self.b.ins().brif(x, slow, &[], fast, &[]);
        self.b.switch_to_block(slow);
        self.flush();
        let (c, w, pc) = (self.ctx, self.k(op), self.k(self.pc));
        self.call(self.sig_interp, H_INTERP, &[c, w, pc]);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(fast);
        self.st(v, O_MSR);
        if self.mode.yield_idle && !self.mode.verify {
            self.flush();
            let c = self.ctx;
            let sig = self.sig_yield;
            self.call(sig, H_YIELD, &[c]);
            let l = self.ld(I32, O_LEFT);
            let left = self.left;
            self.b.def_var(left, l);
        }
        let t = self.read_plain(SPR_SRR0);
        let t = self.b.ins().band_imm_u(t, 0xFFFF_FFFC);
        self.goto_dyn(t);
    }

    /// dcbz, dcbz_l : 32 octets à zéro.
    fn zero_line(&mut self, o: Op) {
        let ea = self.ea_x(o.a(), o.b());
        let ea = self.b.ins().band_imm_u(ea, 0xFFFF_FFE0);
        let z = self.k64(0);
        for k in 0..4 {
            let at = if k == 0 { ea } else { self.b.ins().iadd_imm_s(ea, 8 * k) };
            self.store(at, 8, z);
        }
    }

    /// lmw, stmw : une seule vérification de page.
    fn multiple(&mut self, o: Op) {
        let op = o.0;
        let (d, a) = (o.d(), o.a());
        let n = 32 - d as u32;
        let ea = self.ea_imm(a, o.simm());
        let (e, x) = self.host(ea);
        let (slow, fast, join) = (self.cold(), self.b.create_block(), self.b.create_block());
        let low = self.b.ins().band_imm_u(ea, 0x1_FFFF);
        let lim = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThanOrEqual, low, (0x2_0000 - 4 * n) as i64);
        let al = self.b.ins().band_imm_u(ea, 3);
        let al = self.b.ins().icmp_imm_u(IntCC::Equal, al, 0);
        let ok = self.b.ins().band(lim, al);
        let p = self.b.ins().icmp_imm_u(IntCC::NotEqual, e, 0);
        let ok = self.b.ins().band(ok, p);
        let ok = if self.mode.verify { self.b.ins().iconst(I8, 0) } else { ok };
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(e, x);
        let load = o.pri() == 46;
        let before = self.dirty;
        for i in 0..n {
            let r = d + i as usize;
            if load {
                let v = self.b.ins().load(I32, Self::gfl(), at, 4 * i as i32);
                let v = self.b.ins().bswap(v);
                if r != a || a == 0 {
                    self.set(r, v);
                }
            } else {
                let v = self.r(r);
                let v = self.b.ins().bswap(v);
                self.b.ins().store(Self::gfl(), v, at, 4 * i as i32);
            }
        }
        self.b.ins().jump(join, &[]);
        let after = self.dirty;
        self.dirty = before;
        self.b.switch_to_block(slow);
        self.slow(op);
        self.b.ins().jump(join, &[]);
        self.dirty |= after;
        self.b.switch_to_block(join);
    }

    // --- Branchements ---

    fn branch(&mut self, op: u32) {
        let o = Op(op);
        let pc = self.pc;
        let next = pc.wrapping_add(4);
        let link = op & 1 != 0;
        if o.pri() == 18 {
            if link {
                let v = self.k(next);
                self.set_var(V_LR, v);
            }
            return self.goto(far(op, pc));
        }
        let (bo, bi) = (o.d(), o.a());
        let dynamic = match (o.pri(), o.xo10()) {
            (16, _) => None,
            (_, 16) => Some(self.var(V_LR)),
            _ => Some(self.var(V_CTR)),
        };
        let mut cond: Option<Value> = None;
        if bo & 4 == 0 && (o.pri() == 16 || o.xo10() == 16) {
            let c = self.var(V_CTR);
            let c = self.b.ins().iadd_imm_s(c, -1);
            self.set_var(V_CTR, c);
            cond = Some(self.b.ins().icmp_imm_u(if bo & 2 != 0 { IntCC::Equal } else { IntCC::NotEqual }, c, 0));
        }
        if bo & 16 == 0 {
            let t = self.cr_bool(bi);
            let t = if bo & 8 != 0 { t } else { self.b.ins().bxor_imm_u(t, 1) };
            cond = Some(match cond {
                None => t,
                Some(c) => self.b.ins().band(c, t),
            });
        }
        if link {
            let v = self.k(next);
            self.set_var(V_LR, v);
        }
        let out = |e: &mut Self| match dynamic {
            None => {
                let t = (op & 0xFFFC) as u16 as i16 as i32 as u32;
                e.goto(if op & 2 != 0 { t } else { pc.wrapping_add(t) })
            }
            Some(v) => {
                let t = e.b.ins().band_imm_u(v, 0xFFFF_FFFC);
                e.goto_dyn(t)
            }
        };
        let Some(cond) = cond else { return out(self) };
        let (yes, no) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(cond, yes, &[], no, &[]);
        self.b.switch_to_block(yes);
        out(self);
        self.b.switch_to_block(no);
        self.idle = false;
        self.goto(next);
    }

    // --- Virgule flottante ---

    /// FPU permise (MSR[FP]) : vérifiée une fois par bloc.
    fn need_fp(&mut self) {
        if self.fp_ok {
            return;
        }
        self.fp_ok = true;
        let m = self.ld(I32, O_MSR);
        let m = self.b.ins().band_imm_u(m, MSR_FP as i64);
        let (off, on) = (self.cold(), self.b.create_block());
        self.b.ins().brif(m, on, &[], off, &[]);
        self.b.switch_to_block(off);
        self.flush();
        // fmr f0, f0 : lève l'exception « FPU absente ».
        let (c, o, p) = (self.ctx, self.k(63 << 26 | 72 << 1), self.k(self.pc));
        self.call(self.sig_interp, H_INTERP, &[c, o, p]);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(on);
    }
    fn mode(&self, m: usize) -> bool {
        self.mode.index & m != 0
    }
    fn fv(&mut self, i: usize, h: usize) -> Value {
        self.var(V_F + 2 * i + h)
    }
    /// Résultat double d'une moitié.
    fn set_fv(&mut self, i: usize, h: usize, v: Value) {
        self.set_var(V_F + 2 * i + h, v);
    }
    /// Résultat simple d'une moitié.
    fn set_s(&mut self, i: usize, h: usize, s: Value, v: Value) {
        self.set_var(V_F + 2 * i + h, v);
        self.sg[2 * i + h] = Some(s);
    }
    fn bits64(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I64, MemFlagsData::new(), v)
    }
    fn bits32(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32, MemFlagsData::new(), v)
    }
    fn float64(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F64, MemFlagsData::new(), v)
    }
    fn float32(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32, MemFlagsData::new(), v)
    }
    /// Opérande simple : valeur, et condition (booléen) si elle n'est pas sûre d'être représentable.
    fn single(&mut self, i: usize, h: usize) -> (Value, Option<Value>) {
        if let Some(s) = self.sg[2 * i + h] {
            return (s, None);
        }
        let x = self.fv(i, h);
        let s = self.b.ins().fdemote(F32, x);
        let y = self.b.ins().fpromote(F64, s);
        let ok = self.b.ins().fcmp(FloatCC::Equal, x, y);
        (s, Some(ok))
    }
    fn and(&mut self, a: Option<Value>, b: Option<Value>) -> Option<Value> {
        match (a, b) {
            (Some(x), Some(y)) => Some(self.b.ins().band(x, y)),
            (x, None) => x,
            (None, y) => y,
        }
    }
    /// Valeur finie (et, en mode NI, ni dénormalisée ni au bord).
    fn finite(&mut self, r: Value, ty: Type) -> Value {
        let a = self.b.ins().fabs(r);
        let max = if ty == F32 { self.b.ins().f32const(f32::MAX) } else { self.b.ins().f64const(f64::MAX) };
        let ok = self.b.ins().fcmp(FloatCC::LessThanOrEqual, a, max);
        if !self.mode(M_NI) {
            return ok;
        }
        let (min, z) = if ty == F32 { (self.b.ins().f32const(f32::MIN_POSITIVE), self.b.ins().f32const(0.0)) } else { (self.b.ins().f64const(f64::MIN_POSITIVE), self.b.ins().f64const(0.0)) };
        let n = self.b.ins().fcmp(FloatCC::GreaterThan, a, min);
        let e = self.b.ins().fcmp(FloatCC::Equal, a, z);
        let n = self.b.ins().bor(n, e);
        self.b.ins().band(ok, n)
    }
    /// Opération simple de l'appareil.
    fn op32(&mut self, k: u32, a: Value, b: Value, c: Value) -> Value {
        match k {
            18 => self.b.ins().fdiv(a, b),
            20 => self.b.ins().fsub(a, b),
            21 => self.b.ins().fadd(a, b),
            25 => self.b.ins().fmul(a, c),
            28 | 30 => {
                let n = self.b.ins().fneg(b);
                let r = self.b.ins().fma(a, c, n);
                if k == 30 {
                    self.b.ins().fneg(r)
                } else {
                    r
                }
            }
            _ => {
                let r = self.b.ins().fma(a, c, b);
                if k == 31 {
                    self.b.ins().fneg(r)
                } else {
                    r
                }
            }
        }
    }
    fn h_fp(&mut self, k: u32, a: Value, b: Value, c: Value) -> Value {
        let (x, k) = (self.ctx, self.k(k));
        self.call(self.sig_fp, H_FP, &[x, k, a, b, c]).unwrap()
    }
    /// Opérandes utiles d'une opération.
    fn uses(k: u32) -> (bool, bool, bool) {
        match k {
            18 | 20 | 21 => (true, true, false),
            25 => (true, false, true),
            _ => (true, true, true),
        }
    }
    /// Opérations simples sur une ou deux moitiés : liste de (moitié du résultat, opérandes (registre, moitié)).
    /// Rend (simple, double) de chaque résultat.
    fn singles(&mut self, k: u32, ops: &[[(usize, usize); 3]]) -> Vec<(Value, Value)> {
        let (ua, ub, uc) = Self::uses(k);
        let direct = k < 26 || self.fma;
        let mut ok: Option<Value> = None;
        let mut res = Vec::new();
        for o in ops {
            let z = self.b.ins().f32const(0.0);
            let mut v = [z; 3];
            for (i, u) in [ua, ub, uc].into_iter().enumerate() {
                if u && direct {
                    let (s, g) = self.single(o[i].0, o[i].1);
                    v[i] = s;
                    ok = self.and(ok, g);
                }
            }
            if direct {
                let x = self.op32(k, v[0], v[1], v[2]);
                let g = self.finite(x, F32);
                ok = self.and(ok, Some(g));
                res.push(x);
            }
        }
        let (slow, join) = (self.cold(), self.b.create_block());
        for _ in ops {
            self.b.append_block_param(join, F32);
        }
        match ok {
            Some(c) => {
                let args: Vec<BlockArg> = res.iter().map(|&v| BlockArg::Value(v)).collect();
                self.b.ins().brif(c, join, &args, slow, &[]);
            }
            None => {
                self.b.ins().jump(slow, &[]);
            }
        }
        self.b.switch_to_block(slow);
        let mut out = Vec::new();
        // La moitié 1 d'abord : FR et FI restent ceux de la moitié 0.
        for o in ops.iter().rev() {
            let z = self.b.ins().f64const(0.0);
            let x = if ua { self.fv(o[0].0, o[0].1) } else { z };
            let y = if ub { self.fv(o[1].0, o[1].1) } else { z };
            let w = if uc { self.fv(o[2].0, o[2].1) } else { z };
            let v = self.h_fp(k, x, y, w);
            let s = self.b.ins().fdemote(F32, v);
            out.insert(0, BlockArg::Value(s));
        }
        self.b.ins().jump(join, &out);
        self.b.switch_to_block(join);
        let ps: Vec<Value> = self.b.block_params(join).to_vec();
        ps.into_iter()
            .map(|s| {
                let v = self.b.ins().fpromote(F64, s);
                (s, v)
            })
            .collect()
    }
    fn set_fprf(&mut self, v: Value, kind: u32) {
        self.pend = Some((v, kind));
        self.pend_cc = None;
    }
    /// Résultat simple d'une instruction scalaire : les deux moitiés.
    fn set_both(&mut self, d: usize, s: Value, v: Value) {
        self.set_s(d, 0, s, v);
        if self.mode(M_PSE) {
            self.set_s(d, 1, s, v);
        }
    }

    fn fp59(&mut self, o: Op) {
        let k = o.xo5();
        if self.mode(M_SOFT) || o.rc() || !matches!(k, 18 | 20 | 21 | 24 | 25 | 28..=31) {
            return self.slow(o.0);
        }
        self.need_fp();
        let (d, a, b, c) = (o.d(), o.a(), o.b(), o.c());
        if k == 24 {
            let x = self.fv(b, 0);
            let v = self.h_fp(24, x, x, x);
            self.set_fprf(v, 2);
            self.set_fv(d, 0, v);
            if self.mode(M_PSE) {
                self.set_fv(d, 1, v);
            }
            return;
        }
        let r = self.singles(k, &[[(a, 0), (b, 0), (c, 0)]]);
        let (s, v) = r[0];
        self.set_fprf(v, 2);
        self.set_both(d, s, v);
    }

    fn fp63(&mut self, o: Op) {
        let op = o.0;
        let (d, a, b, c) = (o.d(), o.a(), o.b(), o.c());
        let k = o.xo5();
        let soft = self.mode(M_SOFT);
        match k {
            18 | 20 | 21 | 25 | 28..=31 => {
                if soft || o.rc() {
                    return self.slow(op);
                }
                self.need_fp();
                let (x, y, z) = (self.fv(a, 0), self.fv(b, 0), self.fv(c, 0));
                let join = self.b.create_block();
                self.b.append_block_param(join, F64);
                let slow = self.cold();
                if k < 26 || self.fma {
                    let v = self.op32(k, x, y, z);
                    let ok = self.finite(v, F64);
                    self.b.ins().brif(ok, join, &[BlockArg::Value(v)], slow, &[]);
                } else {
                    self.b.ins().jump(slow, &[]);
                }
                self.b.switch_to_block(slow);
                let v = self.h_fp(k | FK_DOUBLE, x, y, z);
                self.b.ins().jump(join, &[BlockArg::Value(v)]);
                self.b.switch_to_block(join);
                let v = self.b.block_params(join)[0];
                self.set_fprf(v, 1);
                self.set_fv(d, 0, v);
                return;
            }
            23 => {
                if o.rc() {
                    return self.slow(op);
                }
                self.need_fp();
                return self.sel(d, 0, (a, 0), (b, 0), (c, 0));
            }
            26 => {
                if soft || o.rc() {
                    return self.slow(op);
                }
                self.need_fp();
                let x = self.fv(b, 0);
                let v = self.h_fp(FK_RSQRTE, x, x, x);
                self.set_fprf(v, 1);
                return self.set_fv(d, 0, v);
            }
            _ => {}
        }
        match o.xo10() {
            0 | 32 if !soft => {
                self.need_fp();
                let (x, y) = (self.fv(a, 0), self.fv(b, 0));
                self.fcmp(o.crfd(), x, y, o.xo10() == 32);
            }
            12 if !soft && !o.rc() => {
                self.need_fp();
                let x = self.fv(b, 0);
                let s = self.b.ins().fdemote(F32, x);
                let ok = self.finite(s, F32);
                let (slow, join) = (self.cold(), self.b.create_block());
                self.b.append_block_param(join, F32);
                self.b.ins().brif(ok, join, &[BlockArg::Value(s)], slow, &[]);
                self.b.switch_to_block(slow);
                let v = self.h_fp(FK_RSP, x, x, x);
                let v = self.b.ins().fdemote(F32, v);
                self.b.ins().jump(join, &[BlockArg::Value(v)]);
                self.b.switch_to_block(join);
                let s = self.b.block_params(join)[0];
                let v = self.b.ins().fpromote(F64, s);
                self.set_fprf(v, 2);
                self.set_both(d, s, v);
            }
            14 | 15 if !soft && !o.rc() => {
                self.need_fp();
                let x = self.fv(b, 0);
                let z = o.xo10() == 15;
                // fctiw : arrondi au plus près (pair).
                let y = if z { x } else { self.b.ins().nearest(x) };
                let (lo, hi) = (self.b.ins().f64const(-2147483649.0), self.b.ins().f64const(2147483648.0));
                let p = self.b.ins().fcmp(FloatCC::GreaterThan, y, lo);
                let q = self.b.ins().fcmp(FloatCC::LessThan, y, hi);
                let ok = self.b.ins().band(p, q);
                let (slow, fast, join) = (self.cold(), self.b.create_block(), self.b.create_block());
                self.b.append_block_param(join, F64);
                self.b.ins().brif(ok, fast, &[], slow, &[]);
                self.b.switch_to_block(fast);
                let i = self.b.ins().fcvt_to_sint_sat(I32, y);
                let i = self.zx(i);
                let bx = self.bits64(x);
                let s = self.b.ins().ushr_imm_u(bx, 63);
                let zero = self.b.ins().icmp_imm_u(IntCC::Equal, i, 0);
                let zero = self.b.ins().uextend(I64, zero);
                let nz = self.b.ins().band(s, zero);
                let nz = self.b.ins().ishl_imm_u(nz, 32);
                let h = self.k64(0xFFF8_0000_0000_0000);
                let v = self.b.ins().bor(i, h);
                let v = self.b.ins().bor(v, nz);
                let v = self.float64(v);
                self.b.ins().jump(join, &[BlockArg::Value(v)]);
                self.b.switch_to_block(slow);
                let v = self.h_fp(if z { FK_CTIWZ } else { FK_CTIW }, x, x, x);
                self.b.ins().jump(join, &[BlockArg::Value(v)]);
                self.b.switch_to_block(join);
                let v = self.b.block_params(join)[0];
                self.set_fv(d, 0, v);
            }
            x @ (40 | 72 | 136 | 264) if !o.rc() => {
                self.need_fp();
                self.mov(x, d, 0, b, 0);
            }
            _ => self.slow(op),
        }
    }

    /// fmr, fneg, fabs, fnabs d'une moitié.
    fn mov(&mut self, x: u32, d: usize, dh: usize, b: usize, bh: usize) {
        let s = self.sg[2 * b + bh];
        let v = self.fv(b, bh);
        let one = |e: &mut Self, v: Value, ty: Type| match x {
            72 => v,
            40 => e.b.ins().fneg(v),
            264 => e.b.ins().fabs(v),
            _ => {
                let _ = ty;
                let a = e.b.ins().fabs(v);
                e.b.ins().fneg(a)
            }
        };
        let v = one(self, v, F64);
        let s = s.map(|s| one(self, s, F32));
        self.set_fv(d, dh, v);
        self.sg[2 * d + dh] = s;
    }
    fn sel(&mut self, d: usize, h: usize, a: (usize, usize), b: (usize, usize), c: (usize, usize)) {
        let (x, y, z) = (self.fv(a.0, a.1), self.fv(b.0, b.1), self.fv(c.0, c.1));
        let zero = self.b.ins().f64const(0.0);
        let ge = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x, zero);
        let v = self.b.ins().select(ge, z, y);
        let s = match (self.sg[2 * b.0 + b.1], self.sg[2 * c.0 + c.1]) {
            (Some(p), Some(q)) => Some(self.b.ins().select(ge, q, p)),
            _ => None,
        };
        self.set_fv(d, h, v);
        self.sg[2 * d + h] = s;
    }
    fn fcmp(&mut self, f: usize, x: Value, y: Value, ordered: bool) {
        let un = self.b.ins().fcmp(FloatCC::Unordered, x, y);
        let (slow, join) = (self.cold(), self.b.create_block());
        self.b.ins().brif(un, slow, &[], join, &[]);
        self.b.switch_to_block(slow);
        let (c, k) = (self.ctx, self.k(ordered as u32));
        self.call(self.sig_fcmp, H_FCMP, &[c, k, x, y]);
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        let lt = self.b.ins().fcmp(FloatCC::LessThan, x, y);
        let gt = self.b.ins().fcmp(FloatCC::GreaterThan, x, y);
        let eq = self.b.ins().fcmp(FloatCC::Equal, x, y);
        let (kl, kg, ke, ku) = (self.k64(C_LT), self.k64(C_GT), self.k64(C_EQ), self.k64(C_UN));
        let v = self.b.ins().select(eq, ke, ku);
        let v = self.b.ins().select(gt, kg, v);
        let v = self.b.ins().select(lt, kl, v);
        self.set_var(V_CR + f, v);
        self.cmp[f] = Some(Cmp::Float(x, y));
        self.pend_cc = Some(v);
    }

    /// Simple lue (I32) → double, NaN signalants compris ; rend (simple, double).
    fn to_double(&mut self, raw: Value) -> (Value, Value) {
        let s = self.float32(raw);
        let v = self.b.ins().fpromote(F64, s);
        let un = self.b.ins().fcmp(FloatCC::Unordered, s, s);
        let (slow, join) = (self.cold(), self.b.create_block());
        self.b.append_block_param(join, F64);
        self.b.ins().brif(un, slow, &[], join, &[BlockArg::Value(v)]);
        self.b.switch_to_block(slow);
        let x = self.zx(raw);
        let sign = self.b.ins().ushr_imm_u(x, 31);
        let sign = self.b.ins().ishl_imm_u(sign, 63);
        let m = self.b.ins().band_imm_u(x, 0x7F_FFFF);
        let m = self.b.ins().ishl_imm_u(m, 29);
        let t = self.b.ins().bor(sign, m);
        let t = self.b.ins().bor_imm_s(t, 0x7FF0_0000_0000_0000);
        let t = self.float64(t);
        self.b.ins().jump(join, &[BlockArg::Value(t)]);
        self.b.switch_to_block(join);
        (s, self.b.block_params(join)[0])
    }
    /// Bits simples d'un registre (stfs).
    fn to_single(&mut self, d: usize, h: usize) -> Value {
        if let Some(s) = self.sg[2 * d + h] {
            return self.bits32(s);
        }
        let (s, ok) = self.single(d, h);
        let (slow, join) = (self.cold(), self.b.create_block());
        self.b.append_block_param(join, I32);
        let w = self.bits32(s);
        self.b.ins().brif(ok.unwrap(), join, &[BlockArg::Value(w)], slow, &[]);
        self.b.switch_to_block(slow);
        let (c, x) = (self.ctx, self.fv(d, h));
        let v = self.call(self.sig_tos, H_TOS, &[c, x]).unwrap();
        self.b.ins().jump(join, &[BlockArg::Value(v)]);
        self.b.switch_to_block(join);
        self.b.block_params(join)[0]
    }
    /// Flottants : 0 lfs, 1 lfd, 2 stfs, 3 stfd.
    fn fp_ls(&mut self, kind: u32, d: usize, ea: Value) {
        match kind {
            0 => {
                let raw = self.load(ea, 4);
                let (s, v) = self.to_double(raw);
                self.set_both(d, s, v);
            }
            1 => {
                let raw = self.load(ea, 8);
                let v = self.float64(raw);
                self.set_fv(d, 0, v);
            }
            2 => {
                let v = self.to_single(d, 0);
                self.store(ea, 4, v);
            }
            _ => {
                let v = self.fv(d, 0);
                let v = self.bits64(v);
                self.store(ea, 8, v);
            }
        }
    }

    // --- Paires ---

    fn psq(&mut self, o: Op, ea: Value, load: bool, w: bool, i: usize, upd: bool) {
        if !self.mode.paired || !self.mode(M_LSQE) {
            return self.slow(o.0);
        }
        self.need_fp();
        let d = o.d();
        let g = self.mode.gqr[i];
        let half = if load { g >> 16 } else { g & 0xFFFF };
        let (ty, sc) = (half & 7, half >> 8 & 63);
        // Réglage différent de celui vu à la traduction : interpréteur.
        let cur = self.ld(I32, O_GQR + 4 * i as i32);
        let cur = if load { self.b.ins().ushr_imm_u(cur, 16) } else { cur };
        let cur = self.b.ins().band_imm_u(cur, if qsize(ty) == 4 { 4 } else { 0x3F07 });
        let ok = self.b.ins().icmp_imm_u(IntCC::Equal, cur, if qsize(ty) == 4 { 0 } else { (half & 0x3F07) as i64 });
        let (slow, fast, join) = (self.cold(), self.b.create_block(), self.b.create_block());
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(slow);
        let (dirty, sg) = (self.dirty, self.sg);
        let (pend, pend_cc) = (self.pend, self.pend_cc);
        self.slow(o.0);
        self.b.ins().jump(join, &[]);
        let after = self.dirty;
        self.dirty = dirty;
        self.sg = sg;
        self.pend = pend;
        self.pend_cc = pend_cc;
        self.b.switch_to_block(fast);
        let n = qsize(ty);
        if load {
            let total = if w { n } else { 2 * n };
            let raw = self.load(ea, total);
            let mut vals = Vec::new();
            for k in 0..if w { 1 } else { 2 } {
                let part = if w {
                    raw
                } else {
                    let sh = if k == 0 { 8 * n as i64 } else { 0 };
                    let t = if sh != 0 { self.b.ins().ushr_imm_u(raw, sh) } else { raw };
                    if n == 4 {
                        self.b.ins().ireduce(I32, t)
                    } else {
                        t
                    }
                };
                if n == 4 {
                    vals.push(self.to_double(part).1);
                } else {
                    let x = match ty {
                        4 => self.b.ins().band_imm_u(part, 0xFF),
                        5 => self.b.ins().band_imm_u(part, 0xFFFF),
                        6 => {
                            let t = self.b.ins().ireduce(I8, part);
                            self.b.ins().sextend(I32, t)
                        }
                        _ => {
                            let t = self.b.ins().ireduce(I16, part);
                            self.b.ins().sextend(I32, t)
                        }
                    };
                    let f = self.b.ins().fcvt_from_sint(F32, x);
                    let f = if sc == 0 {
                        f
                    } else {
                        let m = self.b.ins().f32const(pow2(-sext6(sc)));
                        self.b.ins().fmul(f, m)
                    };
                    vals.push(self.b.ins().fpromote(F64, f));
                }
            }
            self.set_fv(d, 0, vals[0]);
            let one = match vals.get(1) {
                Some(&v) => v,
                None => self.b.ins().f64const(1.0),
            };
            self.set_fv(d, 1, one);
        } else {
            let mut parts = Vec::new();
            for h in 0..if w { 1 } else { 2 } {
                if n == 4 {
                    let v = self.to_single(d, h);
                    let e = self.b.ins().band_imm_u(v, 0x7F80_0000);
                    let z = self.b.ins().band_imm_u(v, 0x8000_0000);
                    parts.push(self.b.ins().select(e, v, z));
                } else {
                    let s = match self.sg[2 * d + h] {
                        Some(s) => s,
                        None => {
                            let x = self.fv(d, h);
                            self.b.ins().fdemote(F32, x)
                        }
                    };
                    let s = if sc == 0 {
                        s
                    } else {
                        let m = self.b.ins().f32const(pow2(sext6(sc)));
                        self.b.ins().fmul(s, m)
                    };
                    let i = self.b.ins().fcvt_to_sint_sat(I32, s);
                    let (lo, hi) = match ty {
                        4 => (0, 0xFF),
                        5 => (0, 0xFFFF),
                        6 => (-0x80, 0x7F),
                        _ => (-0x8000, 0x7FFF),
                    };
                    let (lo, hi) = (self.k(lo as u32), self.k(hi));
                    let i = self.b.ins().smax(i, lo);
                    let i = self.b.ins().smin(i, hi);
                    parts.push(self.b.ins().band_imm_u(i, if n == 1 { 0xFF } else { 0xFFFF }));
                }
            }
            if w {
                self.store(ea, n, parts[0]);
            } else if n == 4 {
                let (x, y) = (self.zx(parts[0]), self.zx(parts[1]));
                let x = self.b.ins().ishl_imm_u(x, 32);
                let v = self.b.ins().bor(x, y);
                self.store(ea, 8, v);
            } else {
                let x = self.b.ins().ishl_imm_u(parts[0], 8 * n as i64);
                let v = self.b.ins().bor(x, parts[1]);
                self.store(ea, 2 * n, v);
            }
        }
        if upd {
            self.set(o.a(), ea);
        }
        self.b.ins().jump(join, &[]);
        self.dirty |= after;
        self.b.switch_to_block(join);
        if load {
            self.sg[2 * d] = None;
            self.sg[2 * d + 1] = None;
        }
    }

    fn ps(&mut self, o: Op) {
        let op = o.0;
        if !self.mode(M_PSE) {
            return self.slow(op);
        }
        let (d, a, b, c) = (o.d(), o.a(), o.b(), o.c());
        match op >> 1 & 63 {
            k @ (6 | 7 | 38 | 39) => {
                let ea = self.ea_x(a, b);
                return self.psq(o, ea, k & 1 == 0, op >> 10 & 1 != 0, (op >> 7 & 7) as usize, k & 32 != 0);
            }
            _ => {}
        }
        if o.xo10() == 1014 {
            return self.zero_line(o);
        }
        let soft = self.mode(M_SOFT);
        if o.rc() {
            return self.slow(op);
        }
        let k = o.xo5();
        let two = match k {
            18 | 20 | 21 | 25 | 28..=31 => Some((k, [[(a, 0), (b, 0), (c, 0)], [(a, 1), (b, 1), (c, 1)]])),
            12 => Some((25, [[(a, 0), (b, 0), (c, 0)], [(a, 1), (b, 1), (c, 0)]])),
            13 => Some((25, [[(a, 0), (b, 0), (c, 1)], [(a, 1), (b, 1), (c, 1)]])),
            14 => Some((29, [[(a, 0), (b, 0), (c, 0)], [(a, 1), (b, 1), (c, 0)]])),
            15 => Some((29, [[(a, 0), (b, 0), (c, 1)], [(a, 1), (b, 1), (c, 1)]])),
            _ => None,
        };
        if let Some((k, ops)) = two {
            if soft {
                return self.slow(op);
            }
            self.need_fp();
            let r = self.singles(k, &ops);
            self.set_fprf(r[0].1, 2);
            self.set_s(d, 0, r[0].0, r[0].1);
            self.set_s(d, 1, r[1].0, r[1].1);
            return;
        }
        match k {
            10 | 11 => {
                if soft {
                    return self.slow(op);
                }
                self.need_fp();
                let r = self.singles(21, &[[(a, 0), (b, 1), (c, 0)]]);
                let h = if k == 10 { 1 } else { 0 };
                // L'autre moitié passe (arrondie si elle n'est pas une simple finie).
                let known = self.sg[2 * c + h];
                let x = self.fv(c, h);
                let (s, g) = self.single(c, h);
                let f = self.finite(s, F32);
                let ok = self.and(g, Some(f)).unwrap();
                let _ = known;
                let (slow, join) = (self.cold(), self.b.create_block());
                self.b.append_block_param(join, F64);
                self.b.ins().brif(ok, join, &[BlockArg::Value(x)], slow, &[]);
                self.b.switch_to_block(slow);
                let v = self.h_fp(FK_PASS, x, x, x);
                self.b.ins().jump(join, &[BlockArg::Value(v)]);
                self.b.switch_to_block(join);
                let other = self.b.block_params(join)[0];
                self.set_fprf(r[0].1, 2);
                self.set_s(d, 1 - h, r[0].0, r[0].1);
                self.set_fv(d, h, other);
                return;
            }
            23 => {
                self.need_fp();
                let (x0, y0, z0) = (self.fv(a, 0), self.fv(b, 0), self.fv(c, 0));
                let (x1, y1, z1) = (self.fv(a, 1), self.fv(b, 1), self.fv(c, 1));
                let zero = self.b.ins().f64const(0.0);
                let g0 = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x0, zero);
                let g1 = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x1, zero);
                let v0 = self.b.ins().select(g0, z0, y0);
                let v1 = self.b.ins().select(g1, z1, y1);
                let mut s = [None; 2];
                for (h, g) in [g0, g1].into_iter().enumerate() {
                    if let (Some(p), Some(q)) = (self.sg[2 * b + h], self.sg[2 * c + h]) {
                        s[h] = Some(self.b.ins().select(g, q, p));
                    }
                }
                self.set_fv(d, 0, v0);
                self.set_fv(d, 1, v1);
                self.sg[2 * d] = s[0];
                self.sg[2 * d + 1] = s[1];
                return;
            }
            24 | 26 => {
                if soft {
                    return self.slow(op);
                }
                self.need_fp();
                let (x, y) = (self.fv(b, 0), self.fv(b, 1));
                let v1 = self.h_fp(k, y, y, y);
                let v1 = if k == 26 { self.h_fp(FK_PASS, v1, v1, v1) } else { v1 };
                let v0 = self.h_fp(k, x, x, x);
                let v0 = if k == 26 { self.h_fp(FK_PASS, v0, v0, v0) } else { v0 };
                self.set_fprf(v0, 2);
                self.set_fv(d, 0, v0);
                self.set_fv(d, 1, v1);
                return;
            }
            _ => {}
        }
        match o.xo10() {
            x @ (0 | 32 | 64 | 96) if !soft => {
                self.need_fp();
                let h = (x >> 6) as usize;
                let (p, q) = (self.fv(a, h), self.fv(b, h));
                self.fcmp(o.crfd(), p, q, x & 32 != 0);
            }
            x @ (40 | 72 | 136 | 264) => {
                self.need_fp();
                self.mov(x, d, 0, b, 0);
                self.mov(x, d, 1, b, 1);
            }
            x @ (528 | 560 | 592 | 624) => {
                self.need_fp();
                let (ha, hb) = ((x >> 6 & 1) as usize, (x >> 5 & 1) as usize);
                let (p, q) = (self.fv(a, ha), self.fv(b, hb));
                let (sp, sq) = (self.sg[2 * a + ha], self.sg[2 * b + hb]);
                self.set_fv(d, 0, p);
                self.set_fv(d, 1, q);
                self.sg[2 * d] = sp;
                self.sg[2 * d + 1] = sq;
            }
            _ => self.slow(op),
        }
    }
}
