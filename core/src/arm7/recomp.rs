//! Traducteur ARMv7 : une région (blocs de base reliés par des sauts proches) devient une fonction.
//!
//! - Registres généraux, indicateurs et registres flottants : valeurs SSA dans toute la région, boucles comprises,
//!   rangées dans l'état aux sorties. Chaque quadruple mot a une forme par région : S, D ou Q, d'après ses usages.
//! - Mémoire directe, avec vérification de la borne ; un accès hors mémoire note la faute et rend la main.
//! - VFP : opérations de l'appareil quand FPSCR a ses modes ordinaires, résultat NaN refait par `vfp` ; sinon
//!   `vfp` pour tout. NEON : dénormalisés mis à zéro et NaN par défaut, explicitement.
//! - Les régions s'enchaînent par appels terminaux à travers la table.
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32, F32X4, F64, I16, I16X8, I32, I32X4, I64, I64X2, I8, I8X16};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::offset_of;

use super::decode::*;
use super::*;

pub const MAX_INSTRUCTIONS: usize = 300;
const WINDOW: u32 = 0x1000;

/// (état, adresse) : faute.
pub const H_FAULT: usize = 0;
/// (état, opération, d, n, m) → résultat du VFP (`vfp::arith`).
pub const H_VFP: usize = 1;
/// (état, opération VFP complète) sur l'état.
pub const H_VFPX: usize = 2;
/// (état, opération NEON).
pub const H_NEON: usize = 3;
/// (état, opération, adresse) : structures.
pub const H_LS: usize = 4;
/// (opération, immédiat, a, b, ge) → résultat.
pub const H_MEDIA: usize = 5;
/// (état, adresse, octets) : vérification, écriture à venir.
pub const H_NOTE: usize = 6;
/// (état, adresse, valeur, octets | genre << 8) : exclusifs et échanges.
pub const H_EXCL: usize = 7;

const S: i32 = offset_of!(Cpu, s) as i32;
const O_R: i32 = S + offset_of!(Regs, r) as i32;
const O_D: i32 = S + offset_of!(Regs, d) as i32;
const O_IT: i32 = S + offset_of!(Regs, it) as i32;
const O_Q: i32 = S + offset_of!(Regs, q) as i32;
const O_QC: i32 = S + offset_of!(Regs, qc) as i32;
const O_FPSCR: i32 = S + offset_of!(Regs, fpscr) as i32;
const O_RAM: i32 = (offset_of!(Cpu, mem) + offset_of!(Mem, ram)) as i32;
const O_TABLE: i32 = offset_of!(Cpu, table) as i32;
const O_HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
const O_LEFT: i32 = offset_of!(Cpu, left) as i32;
const O_EVENT: i32 = offset_of!(Cpu, event) as i32;
const O_CODE: i32 = offset_of!(Cpu, code) as i32;

// Variables SSA : 0-14 registres, puis indicateurs, puis registres flottants sous trois formes.
const NF: usize = 15;
const ZF: usize = 16;
const CF: usize = 17;
const VF: usize = 18;
const GE: usize = 19;
const FN: usize = 20;
const VQ: usize = 24;
const VD: usize = 40;
const VS: usize = 72;
const N_VARS: usize = 104;

fn slot(i: usize) -> i32 {
    match i {
        0..=14 => O_R + 4 * i as i32,
        NF => S + offset_of!(Regs, nf) as i32,
        ZF => S + offset_of!(Regs, zf) as i32,
        CF => S + offset_of!(Regs, cf) as i32,
        VF => S + offset_of!(Regs, vf) as i32,
        GE => S + offset_of!(Regs, ge) as i32,
        FN => S + offset_of!(Regs, fnzcv) as i32,
        VQ..=39 => O_D + 16 * (i - VQ) as i32,
        VD..=71 => O_D + 8 * (i - VD) as i32,
        _ => O_D + 4 * (i - VS) as i32,
    }
}
fn vty(i: usize) -> Type {
    match i {
        VQ..=39 => I8X16,
        VD..=71 => F64,
        VS..=103 => F32,
        _ => I32,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    /// FPSCR aux modes inhabituels (arrondi, FZ, DN, vecteurs).
    pub soft: bool,
    pub verify: bool,
    pub base: u32,
    pub size: u32,
}

/// Bits de FPSCR qui demandent les routines logicielles.
pub const SOFT_BITS: u32 = 3 << 22 | vfp::FZ | vfp::DN | 7 << 16 | 3 << 20;

/// Clé d'une région : adresse (bit Thumb), ITSTATE, mode.
pub fn key(pc: u32, it: u32, soft: bool) -> u64 {
    pc as u64 | (it as u64) << 32 | (soft as u64) << 40
}
pub fn index(pc: u32) -> usize {
    ((pc >> 1) ^ (pc >> 17)) as usize & (SLOTS - 1)
}

/// Registres touchés : généraux et indicateurs (bits des variables), puis S, D et Q.
#[derive(Clone, Copy, Default)]
struct Acc {
    core: u32,
    s: u32,
    d: u32,
    q: u16,
    w_core: u32,
    w_s: u32,
    w_d: u32,
    w_q: u16,
}

struct Ins {
    pc: u32,
    it: u32,
    i: Inst,
}

struct Bb {
    pc: u32,
    ins: Vec<Ins>,
    header: bool,
    writes: u128,
    dirty_in: u128,
}

pub struct Region {
    pub start: u32,
    it: u32,
    bbs: Vec<Bb>,
    pub instructions: usize,
    pub hash: u64,
    /// Forme de chaque quadruple mot : 0 S, 1 D, 2 Q.
    class: [u8; 16],
    used: u128,
}

/// Registres lus et écrits par une instruction.
fn access(op: &Op) -> Acc {
    let mut a = Acc::default();
    let flags = 0xF << NF;
    {
        let mut r = |i: u8| {
            if i < 15 {
                a.core |= 1 << i
            }
        };
        let shr = |sh: &Sh, r: &mut dyn FnMut(u8)| match *sh {
            Sh::Imm(..) => {}
            Sh::Reg(m, _, _) => r(m),
            Sh::RegReg(m, _, s) => {
                r(m);
                r(s)
            }
        };
        match *op {
            Op::Dp { rd, rn, ref sh, .. } => {
                r(rn);
                r(rd);
                shr(sh, &mut r);
            }
            Op::Movt { rd, .. } | Op::Mrs { rd } | Op::MrcTls { rd, .. } | Op::McrTls { rd } => r(rd),
            Op::Mul { rd, rn, rm, .. } => [rd, rn, rm].into_iter().for_each(r),
            Op::Mla { rd, rn, rm, ra, .. } | Op::SmlaXy { rd, rn, rm, ra, .. } | Op::SmlaW { rd, rn, rm, ra, .. } | Op::Smlad { rd, rn, rm, ra, .. } | Op::Smmla { rd, rn, rm, ra, .. } | Op::Usada8 { rd, rn, rm, ra } => [rd, rn, rm, ra].into_iter().for_each(r),
            Op::Mull { lo, hi, rn, rm, .. } | Op::SmlalXy { lo, hi, rn, rm, .. } | Op::Smlald { lo, hi, rn, rm, .. } => [lo, hi, rn, rm].into_iter().for_each(r),
            Op::Media { rd, rn, rm, .. } | Op::Ext { rd, rn, rm, .. } => [rd, rn, rm].into_iter().for_each(r),
            Op::Bf { rd, rn, .. } | Op::Bfx { rd, rn, .. } => [rd, rn].into_iter().for_each(r),
            Op::Mem { rt, rt2, rn, sz, off, .. } => {
                r(rt);
                if sz == Sz::D {
                    r(rt2)
                }
                r(rn);
                if let Off::Reg(m, ..) = off {
                    r(m)
                }
            }
            Op::Ldm { rn, list, .. } => {
                r(rn);
                a.core |= list as u32 & 0x7FFF;
            }
            Op::Ldrex { rt, rt2, rn, sz, .. } => {
                r(rt);
                r(rn);
                if sz == Sz::D {
                    r(rt2)
                }
            }
            Op::Strex { rd, rt, rt2, rn, sz, .. } => {
                r(rd);
                r(rt);
                r(rn);
                if sz == Sz::D {
                    r(rt2)
                }
            }
            Op::Swp { rt, rm, rn, .. } => [rt, rm, rn].into_iter().for_each(r),
            Op::B { link, .. } => {
                if link {
                    r(14)
                }
            }
            Op::Bx { rm, link } => {
                r(rm);
                if link {
                    r(14)
                }
            }
            Op::Cbz { rn, .. } => r(rn),
            Op::Tb { rn, rm, .. } => [rn, rm].into_iter().for_each(r),
            Op::Msr { ref sh, .. } => shr(sh, &mut r),
            Op::VmovS { rt, .. } | Op::VmovLane { rt, .. } | Op::VdupR { rt, .. } | Op::Vmrs { rt, .. } | Op::Vmsr { rt, .. } => r(rt),
            Op::Vmov2 { rt, rt2, .. } => [rt, rt2].into_iter().for_each(r),
            Op::Vldr { rn, .. } | Op::Vldm { rn, .. } => r(rn),
            Op::NeonLd(n) => [n.rn, n.rm].into_iter().for_each(r),
            _ => {}
        }
    }
    // Écritures générales : tout registre lu par excès ne coûte qu'un rangement de trop.
    let w = |i: u8| if i < 15 { 1u32 << i } else { 0 };
    a.w_core = match *op {
        Op::Dp { op, s, rd, .. } => (if op.no_rd() { 0 } else { w(rd) }) | if s { flags } else { 0 },
        Op::Movt { rd, .. } | Op::Mrs { rd } | Op::MrcTls { rd, .. } => w(rd),
        Op::Mul { rd, s, .. } | Op::Mla { rd, s, .. } => w(rd) | if s { flags } else { 0 },
        Op::SmlaXy { rd, .. } | Op::SmlaW { rd, .. } | Op::Smlad { rd, .. } | Op::Smmla { rd, .. } | Op::Usada8 { rd, .. } | Op::Ext { rd, .. } | Op::Bf { rd, .. } | Op::Bfx { rd, .. } => w(rd),
        Op::Mull { lo, hi, s, .. } => w(lo) | w(hi) | if s { flags } else { 0 },
        Op::SmlalXy { lo, hi, .. } | Op::Smlald { lo, hi, .. } => w(lo) | w(hi),
        Op::Media { rd, .. } => w(rd) | 1 << GE,
        Op::Mem { load, rt, rt2, rn, sz, wb, .. } => (if load { w(rt) | if sz == Sz::D { w(rt2) } else { 0 } } else { 0 }) | if wb { w(rn) } else { 0 },
        Op::Ldm { load, rn, list, wb, .. } => (if load { list as u32 & 0x7FFF } else { 0 }) | if wb { w(rn) } else { 0 },
        Op::Ldrex { rt, rt2, sz, .. } => w(rt) | if sz == Sz::D { w(rt2) } else { 0 },
        Op::Strex { rd, .. } => w(rd),
        Op::Swp { rt, .. } => w(rt),
        Op::B { link, .. } | Op::Bx { link, .. } => if link { w(14) } else { 0 },
        Op::Msr { .. } => flags | 1 << GE,
        Op::VmovS { to_core: true, rt, .. } | Op::VmovLane { to_core: true, rt, .. } => w(rt),
        Op::Vmov2 { to_core: true, rt, rt2, .. } => w(rt) | w(rt2),
        Op::Vmrs { rt, .. } => if rt == 15 { flags } else { w(rt) },
        Op::Vmsr { .. } => 1 << FN,
        Op::Vfp { op: V::Cmp | V::CmpE | V::CmpZ | V::CmpZE, .. } => 1 << FN,
        Op::Vldm { rn, wb, .. } => if wb { w(rn) } else { 0 },
        Op::NeonLd(n) => if n.rm != 15 { w(n.rn) } else { 0 },
        _ => 0,
    };
    // Les indicateurs lus : toujours chargés si une instruction de la région en a besoin.
    a.core |= a.w_core;
    match *op {
        Op::Dp { op, s, ref sh, .. } => {
            let c = matches!(op, D::Adc | D::Sbc | D::Rsc) || s;
            if c || matches!(sh, Sh::Reg(_, 4, _) | Sh::RegReg(..)) {
                a.core |= flags
            }
        }
        Op::Mem { off: Off::Reg(_, 4, ..), .. } => a.core |= flags,
        Op::Mrs { .. } => a.core |= flags | 1 << GE,
        Op::Media { .. } => a.core |= flags | 1 << GE,
        Op::Vmrs { .. } => a.core |= 1 << FN,
        _ => {}
    }
    // Registres flottants.
    let one = |dbl: bool, i: u8| -> (u32, u32) { if dbl { (0, 1u32 << (i & 31)) } else { (1u32 << (i & 31), 0) } };
    macro_rules! rd {
        ($dbl:expr, $i:expr) => {{
            let (s, d) = one($dbl, $i);
            a.s |= s;
            a.d |= d;
        }};
    }
    macro_rules! wr {
        ($dbl:expr, $i:expr) => {{
            let (s, d) = one($dbl, $i);
            a.s |= s;
            a.d |= d;
            a.w_s |= s;
            a.w_d |= d;
        }};
    }
    macro_rules! nrd {
        ($q:expr, $i:expr) => {{
            if $q {
                a.q |= 1 << ($i / 2);
            } else {
                a.d |= 1 << ($i & 31);
            }
        }};
    }
    macro_rules! nwr {
        ($q:expr, $i:expr) => {{
            if $q {
                a.q |= 1 << ($i / 2);
                a.w_q |= 1 << ($i / 2);
            } else {
                a.d |= 1 << ($i & 31);
                a.w_d |= 1 << ($i & 31);
            }
        }};
    }
    match *op {
        Op::Vfp { op, dbl, d, n, m, .. } => match op {
            V::Cmp | V::CmpE => {
                rd!(dbl, d);
                rd!(dbl, m);
            }
            V::CmpZ | V::CmpZE => rd!(dbl, d),
            V::CvtDs => {
                wr!(!dbl, d);
                rd!(dbl, m);
            }
            V::FromInt => {
                wr!(dbl, d);
                rd!(false, m);
            }
            V::ToInt => {
                wr!(false, d);
                rd!(dbl, m);
            }
            V::FromFix | V::ToFix => wr!(dbl, d),
            V::FromHalf | V::ToHalf => {
                wr!(false, d);
                rd!(false, m);
            }
            V::Mov | V::Abs | V::Neg | V::Sqrt => {
                wr!(dbl, d);
                rd!(dbl, m);
            }
            _ => {
                wr!(dbl, d);
                rd!(dbl, n);
                rd!(dbl, m);
            }
        },
        Op::VmovImm { dbl, d, .. } => wr!(dbl, d),
        Op::VmovS { to_core, s, .. } => {
            if to_core {
                rd!(false, s)
            } else {
                wr!(false, s)
            }
        }
        Op::Vmov2 { to_core, dbl, m, .. } => {
            if to_core {
                rd!(dbl, m);
                if !dbl {
                    rd!(false, m + 1)
                }
            } else {
                wr!(dbl, m);
                if !dbl {
                    wr!(false, m + 1)
                }
            }
        }
        Op::VmovLane { to_core, d, .. } => {
            if to_core {
                rd!(true, d)
            } else {
                wr!(true, d)
            }
        }
        Op::VdupR { q, d, .. } => nwr!(q, d),
        Op::Vldr { load, dbl, d, .. } => {
            if load {
                wr!(dbl, d)
            } else {
                rd!(dbl, d)
            }
        }
        Op::Vldm { load, dbl, d, n, .. } => {
            for k in 0..n {
                if load {
                    wr!(dbl, d + k)
                } else {
                    rd!(dbl, d + k)
                }
            }
        }
        Op::NeonImm { q, d, .. } => nwr!(q, d),
        Op::Neon(n) => {
            let (dq, nq, mq) = shape(&n);
            nwr!(dq, n.d);
            if uses_n(n.op) {
                if matches!(n.op, N::Tbl | N::Tbx) {
                    for k in 0..n.imm {
                        nrd!(false, n.n + k);
                    }
                } else {
                    nrd!(nq, n.n);
                }
            }
            let mq = mq && !n.scalar;
            if matches!(n.op, N::Swp | N::Trn | N::Uzp | N::Zip) {
                nwr!(mq, n.m);
            } else {
                nrd!(mq, n.m);
            }
        }
        Op::NeonLd(n) => {
            for k in ls_regs(&n) {
                if n.load {
                    nwr!(false, k)
                } else {
                    nrd!(false, k)
                }
            }
        }
        _ => {}
    }
    a
}

/// Registres D d'un transfert de structures.
fn ls_regs(n: &Nl) -> Vec<u8> {
    let mut v = Vec::new();
    for r in 0..if n.kind == 1 { 1 } else { n.regs } {
        for k in 0..n.n {
            let d = n.d + r + k * n.inc;
            if d < 32 && !v.contains(&d) {
                v.push(d);
            }
        }
    }
    v
}
fn uses_n(op: N) -> bool {
    (op as u8) <= N::MullP as u8 || matches!(op, N::Ext | N::Tbl | N::Tbx)
}
/// Opérandes en quadruple mot : (d, n, m).
fn shape(n: &Nn) -> (bool, bool, bool) {
    match n.op {
        N::Addl | N::Subl | N::Abal | N::Abdl | N::Mlal | N::Mlsl | N::Qdmlal | N::Qdmlsl | N::Mull | N::Qdmull | N::MullP => (true, false, false),
        N::Addw | N::Subw => (true, true, false),
        N::Addhn | N::Raddhn | N::Subhn | N::Rsubhn => (false, true, true),
        N::Shrn | N::Rshrn | N::Qshrun | N::Qrshrun | N::Qshrn | N::Qrshrn | N::Movn | N::Qmovun | N::Qmovn | N::CvtHs => (false, false, true),
        N::Shll | N::ShllMax | N::CvtSh => (true, false, false),
        N::Tbl | N::Tbx => (false, false, false),
        N::DupS => (n.q, false, false),
        _ => (n.q, n.q, n.q),
    }
}

pub fn pack_neon(n: &Nn) -> u64 {
    n.op as u64 | (n.q as u64) << 8 | (n.size as u64) << 9 | (n.u as u64) << 12 | (n.scalar as u64) << 13 | (n.d as u64) << 16 | (n.n as u64) << 24 | (n.m as u64) << 32 | (n.imm as u64) << 40
}
pub fn unpack_neon(v: u64) -> Nn {
    // SAFETY : valeur produite par `pack_neon`.
    let op = unsafe { std::mem::transmute::<u8, N>(v as u8) };
    Nn { op, q: v >> 8 & 1 != 0, size: (v >> 9 & 7) as u8, u: v >> 12 & 1 != 0, scalar: v >> 13 & 1 != 0, d: (v >> 16) as u8, n: (v >> 24) as u8, m: (v >> 32) as u8, imm: (v >> 40) as u8 }
}
fn pack_ls(n: &Nl) -> u64 {
    n.load as u64 | (n.kind as u64) << 1 | (n.n as u64) << 4 | (n.regs as u64) << 8 | (n.inc as u64) << 12 | (n.size as u64) << 16 | (n.idx as u64) << 20 | (n.d as u64) << 24
}
pub fn unpack_ls(v: u64) -> Nl {
    let f = |s: u32, n: u32| (v >> s & ((1 << n) - 1)) as u8;
    Nl { load: v & 1 != 0, kind: f(1, 2), n: f(4, 4), regs: f(8, 4), inc: f(12, 4), size: f(16, 4), idx: f(20, 4), d: f(24, 8), rn: 0, rm: 15 }
}
fn pack_vfp(op: V, dbl: bool, d: u8, n: u8, m: u8, imm: u16) -> u64 {
    op as u64 | (dbl as u64) << 8 | (d as u64) << 16 | (n as u64) << 24 | (m as u64) << 32 | (imm as u64) << 40
}
pub fn unpack_vfp(v: u64) -> (V, bool, u8, u8, u8, u16) {
    // SAFETY : valeur produite par `pack_vfp`.
    let op = unsafe { std::mem::transmute::<u8, V>(v as u8) };
    (op, v >> 8 & 1 != 0, (v >> 16) as u8, (v >> 24) as u8, (v >> 32) as u8, (v >> 40) as u16)
}

impl Region {
    /// Adresses connues où la région mène (et ITSTATE) : sauts au-dehors, appels et leur retour, suite d'une région coupée.
    pub fn exits(&self) -> Vec<(u32, u32)> {
        let mut v = Vec::new();
        for x in self.bbs.iter().filter_map(|b| b.ins.last()) {
            let (to, call) = match x.i.op {
                Op::B { target, link } => (Some(target), link),
                Op::Cbz { target, .. } => (Some(target), true),
                Op::Bx { link, .. } => (None, link),
                Op::Svc(_) => (None, true),
                ref o => (None, !ends(o)),
            };
            v.extend(to.map(|t| (t, 0)));
            if call || x.i.cond != 14 {
                v.push((x.pc.wrapping_add(x.i.len as u32), it_next(&x.i.op, x.it)));
            }
        }
        v.retain(|t| !self.bbs.iter().any(|b| b.pc == t.0));
        v.sort_unstable();
        v.dedup();
        v
    }
    /// Variables d'un accès, d'après la forme des registres dans la région.
    fn vars(class: &[u8; 16], core: u32, s: u32, d: u32, q: u16) -> u128 {
        let mut v = core as u128;
        for i in 0..32 {
            if s >> i & 1 != 0 {
                v |= 1 << match class[i / 4] {
                    0 => VS + i,
                    1 => VD + i / 2,
                    _ => VQ + i / 4,
                };
            }
            if d >> i & 1 != 0 {
                v |= 1 << if class[i / 2] == 1 { VD + i } else { VQ + i / 2 };
            }
        }
        for i in 0..16 {
            if q >> i & 1 != 0 {
                v |= 1 << (VQ + i);
            }
        }
        v
    }
}

/// Sauts suivis à l'intérieur d'une région.
fn targets(x: &Ins) -> (Option<u32>, bool) {
    let next = x.pc.wrapping_add(x.i.len as u32);
    let _ = next;
    match x.i.op {
        Op::B { target, link: false } => (Some(target), x.i.cond != 14),
        Op::Cbz { target, .. } => (Some(target), true),
        Op::Svc(_) | Op::Bkpt(_) | Op::Udf => (None, x.i.cond != 14),
        _ => (None, x.i.cond != 14),
    }
}

pub fn discover(mem: &Mem, start: u32, it: u32, mode: Mode) -> Region {
    discover_in(&|a| mem.r16(a), mem, start, it, mode)
}
/// Comme `discover`, le code lu par `rd` (de `mem` ne sert que l'étendue).
pub fn discover_in(rd: &dyn Fn(u32) -> u16, mem: &Mem, start: u32, it: u32, mode: Mode) -> Region {
    let t = start & 1;
    let limit = if mode.verify { 48 } else { MAX_INSTRUCTIONS };
    let inside = |p: u32| !mode.verify && p & 1 == t && p.wrapping_sub(start.wrapping_sub(WINDOW)) < 2 * WINDOW && mem.ok(p & !1, 4);
    let mut code: BTreeMap<u32, Ins> = BTreeMap::new();
    let mut leaders: Vec<u32> = vec![start];
    let mut queue = std::collections::VecDeque::from([(start, it)]);
    while let Some((mut pc, mut st)) = queue.pop_front() {
        while !code.contains_key(&pc) && code.len() < limit && (mem.ok(pc & !1, 2) || pc == start) {
            let i = decode(pc, st, rd);
            let x = Ins { pc, it: st, i };
            let next = pc.wrapping_add(i.len as u32);
            let end = ends(&i.op) || matches!(i.op, Op::Vmsr { .. });
            let tg = if end { targets(&x) } else { (None, false) };
            let after = it_next(&i.op, st);
            code.insert(pc, x);
            if end {
                let fall = tg.1;
                if let Some(p) = tg.0.filter(|&p| inside(p)) {
                    if !leaders.contains(&p) {
                        leaders.push(p);
                        queue.push_back((p, 0));
                    }
                }
                if fall && after == 0 && inside(next) && !leaders.contains(&next) {
                    leaders.push(next);
                    queue.push_back((next, 0));
                }
                break;
            }
            pc = next;
            st = after;
        }
    }
    let set: std::collections::BTreeSet<u32> = leaders.iter().copied().filter(|l| code.contains_key(l)).collect();
    let mut bbs: Vec<Bb> = Vec::new();
    let mut hash = 0xCBF2_9CE4_8422_2325u64 ^ key(start, it, mode.soft) ^ (mode.verify as u64) << 50;
    let mut instructions = 0;
    let mut rest = code;
    for &l in &set {
        let mut bb = Bb { pc: l, ins: Vec::new(), header: l == start, writes: 0, dirty_in: 0 };
        let mut pc = l;
        // Un bloc déjà pris (code chevauchant) reste vide et renvoie au répartiteur.
        while let Some(x) = rest.remove(&pc) {
            let w = rd(pc & !1) as u64 | (rd((pc & !1).wrapping_add(2)) as u64) << 16;
            hash = (hash ^ (w | (pc as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            hash ^= hash >> 29;
            let end = ends(&x.i.op) || matches!(x.i.op, Op::Vmsr { .. });
            pc = pc.wrapping_add(x.i.len as u32);
            bb.ins.push(x);
            if end || set.contains(&pc) {
                break;
            }
        }
        instructions += bb.ins.len();
        bbs.push(bb);
    }
    // Forme des registres flottants.
    let (mut s, mut d, mut q) = (0u32, 0u32, 0u16);
    let mut accs: Vec<Vec<Acc>> = Vec::new();
    let mut flags = 0u32;
    for b in &bbs {
        let mut v = Vec::new();
        for x in &b.ins {
            let a = access(&x.i.op);
            s |= a.s;
            d |= a.d;
            q |= a.q;
            if x.i.cond != 14 {
                flags = 0xF << NF;
            }
            v.push(a);
        }
        accs.push(v);
    }
    let mut class = [2u8; 16];
    for (i, c) in class.iter_mut().enumerate() {
        let hs = i < 8 && s >> (4 * i) & 15 != 0;
        let hd = d >> (2 * i) & 3 != 0;
        let hq = q >> i & 1 != 0;
        *c = match (hs, hd, hq) {
            (true, false, false) => 0,
            (false, true, false) => 1,
            _ => 2,
        };
    }
    let mut used = flags as u128;
    for (b, v) in bbs.iter_mut().zip(&accs) {
        for a in v {
            used |= Region::vars(&class, a.core, a.s, a.d, a.q);
            b.writes |= Region::vars(&class, a.w_core, a.w_s, a.w_d, a.w_q);
        }
    }
    // Registres peut-être changés à l'entrée de chaque bloc, têtes de boucle.
    let idx: HashMap<u32, usize> = bbs.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
    let mut succ: Vec<Vec<usize>> = Vec::new();
    for b in &bbs {
        let mut v = Vec::new();
        if let Some(x) = b.ins.last() {
            let next = x.pc.wrapping_add(x.i.len as u32);
            let end = ends(&x.i.op);
            let (mut tg, fall) = if end { targets(x) } else { (None, true) };
            // Appel d'un bloc de la région (fonction récursive).
            if let Op::B { target, link: true } = x.i.op {
                tg = Some(target);
            }
            for p in tg.into_iter().chain(fall.then_some(next)) {
                if let Some(&k) = idx.get(&p) {
                    v.push(k);
                }
            }
        }
        succ.push(v);
    }
    for i in 0..bbs.len() {
        for &k in &succ[i] {
            if k <= i {
                bbs[k].header = true;
            }
        }
    }
    loop {
        let mut changed = false;
        for i in 0..bbs.len() {
            let out = bbs[i].dirty_in | bbs[i].writes;
            for &k in &succ[i] {
                let n = bbs[k].dirty_in | out;
                changed |= n != bbs[k].dirty_in;
                bbs[k].dirty_in = n;
            }
        }
        if !changed {
            break;
        }
    }
    Region { start, it, bbs, instructions, hash, class, used }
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

/// Dernière comparaison, pour tester une condition sans passer par les indicateurs.
#[derive(Clone, Copy)]
enum Last {
    None,
    Int(Value, Value),
    Fp(Value, Value),
}

struct Em<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    ram: Value,
    mode: Mode,
    class: [u8; 16],
    vars: Vec<Variable>,
    left: Variable,
    dirty: u128,
    sigs: [SigRef; 8],
    sig_tail: SigRef,
    blocks: HashMap<u32, Block>,
    last: Last,
    fcmp: Option<(Value, Value)>,
    /// Vecteurs flottants déjà sans dénormalisé.
    clean: HashSet<Value>,
    pc: u32,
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
    let sigs = [
        mk(&mut b, &[I64, I32], None),
        mk(&mut b, &[I64, I32, I64, I64, I64], Some(I64)),
        mk(&mut b, &[I64, I64], None),
        mk(&mut b, &[I64, I64], None),
        mk(&mut b, &[I64, I64, I32], None),
        mk(&mut b, &[I32, I32, I32, I32, I32], Some(I64)),
        mk(&mut b, &[I64, I32, I32], None),
        mk(&mut b, &[I64, I32, I64, I32], Some(I64)),
    ];
    let sig_tail = b.import_signature(tail_sig());
    let fl = MemFlagsData::trusted();
    let ram = b.ins().load(I64, fl, ctx, O_RAM);
    let mut vars = Vec::with_capacity(N_VARS);
    for i in 0..N_VARS {
        let v = b.declare_var(vty(i));
        if region.used >> i & 1 != 0 {
            let x = b.ins().load(vty(i), fl, ctx, slot(i));
            b.def_var(v, x);
        }
        vars.push(v);
    }
    let left = b.declare_var(I32);
    let l = b.ins().load(I32, fl, ctx, O_LEFT);
    b.def_var(left, l);
    if region.it != 0 {
        let z = b.ins().iconst(I32, 0);
        b.ins().store(fl, z, ctx, O_IT);
    }
    let mut blocks = HashMap::new();
    for bb in &region.bbs {
        if !bb.ins.is_empty() {
            blocks.insert(bb.pc, b.create_block());
        }
    }
    let first = blocks[&region.start];
    b.ins().jump(first, &[]);
    let mut e = Em { b, ctx, ram, mode, class: region.class, vars, left, dirty: 0, sigs, sig_tail, blocks, last: Last::None, fcmp: None, clean: HashSet::new(), pc: region.start };
    for bb in &region.bbs {
        if bb.ins.is_empty() {
            continue;
        }
        let blk = e.blocks[&bb.pc];
        e.b.switch_to_block(blk);
        e.dirty = bb.dirty_in;
        e.last = Last::None;
        e.fcmp = None;
        e.clean.clear();
        if bb.header {
            let l = e.b.use_var(left);
            let z = e.k(0);
            let neg = e.b.ins().icmp(IntCC::SignedLessThan, l, z);
            let (out, cont) = (e.b.create_block(), e.b.create_block());
            e.b.set_cold_block(out);
            e.b.ins().brif(neg, out, &[], cont, &[]);
            e.b.switch_to_block(out);
            let it0 = bb.ins[0].it;
            e.leave_to(bb.pc, it0);
            e.b.switch_to_block(cont);
        }
        let l = e.b.use_var(left);
        let l = e.b.ins().iadd_imm_s(l, -(bb.ins.len() as i64));
        e.b.def_var(left, l);
        e.block(bb);
    }
    let Em { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

const LE: fn() -> MemFlagsData = || MemFlagsData::new().with_endianness(Endianness::Little);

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
        if i == ZF || i == NF || i == CF || i == VF {
            self.last = Last::None;
        }
        if i == FN {
            self.fcmp = None;
        }
    }
    fn r(&mut self, i: u8) -> Value {
        if i == 15 {
            let p = (self.pc & !1).wrapping_add(if self.pc & 1 != 0 { 4 } else { 8 });
            self.k(p)
        } else {
            self.var(i as usize & 15)
        }
    }
    fn set(&mut self, i: u8, v: Value) {
        if i < 15 {
            self.set_var(i as usize, v);
        }
    }
    fn call(&mut self, h: usize, args: &[Value]) -> Option<Value> {
        let p = self.ld(I64, O_HELPERS + 8 * h as i32);
        let c = self.b.ins().call_indirect(self.sigs[h], p, args);
        self.b.inst_results(c).first().copied()
    }
    fn b2i(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }

    // --- Sorties ---

    fn flush(&mut self) {
        for i in 0..N_VARS {
            if self.dirty >> i & 1 != 0 {
                let v = self.var(i);
                self.st(v, slot(i));
            }
        }
        let left = self.left;
        let l = self.b.use_var(left);
        self.st(l, O_LEFT);
    }
    fn leave_to(&mut self, pc: u32, it: u32) {
        self.flush();
        if it != 0 {
            let v = self.k(it);
            self.st(v, O_IT);
        }
        let v = self.k(pc);
        self.st(v, O_R + 60);
        self.b.ins().return_(&[]);
    }
    /// Suite en `pc` : bloc de la région ou autre région.
    fn goto(&mut self, pc: u32, it: u32) {
        if it == 0 {
            if let Some(&blk) = self.blocks.get(&pc) {
                self.b.ins().jump(blk, &[]);
                return;
            }
        }
        if it != 0 || self.mode.verify {
            return self.leave_to(pc, it);
        }
        self.flush();
        let table = self.ld(I64, O_TABLE);
        let o = (index(pc) * 16) as i32;
        let kv = self.b.ins().load(I64, Self::fl(), table, o);
        let f = self.b.ins().load(I64, Self::fl(), table, o + 8);
        let want = self.k64(key(pc, 0, self.mode.soft));
        let ok = self.b.ins().icmp(IntCC::Equal, kv, want);
        let p = self.k(pc);
        self.chain(ok, f, p);
    }
    fn chain(&mut self, ok: Value, f: Value, pc: Value) {
        let (go, out) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(ok, go, &[], out, &[]);
        self.b.switch_to_block(out);
        self.st(pc, O_R + 60);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(go);
        let (s, c) = (self.sig_tail, self.ctx);
        self.b.ins().return_call_indirect(s, f, &[c]);
    }
    /// Saut à une adresse calculée, bit Thumb compris.
    fn goto_dyn(&mut self, pc: Value) {
        self.flush();
        if self.mode.verify {
            self.st(pc, O_R + 60);
            self.b.ins().return_(&[]);
            return;
        }
        let a = self.b.ins().ushr_imm_u(pc, 1);
        let c = self.b.ins().ushr_imm_u(pc, 17);
        let i = self.b.ins().bxor(a, c);
        let i = self.b.ins().band_imm_u(i, (SLOTS - 1) as i64);
        let i = self.b.ins().uextend(I64, i);
        let o = self.b.ins().ishl_imm_u(i, 4);
        let table = self.ld(I64, O_TABLE);
        let at = self.b.ins().iadd(table, o);
        let kv = self.b.ins().load(I64, Self::fl(), at, 0);
        let f = self.b.ins().load(I64, Self::fl(), at, 8);
        let mut want = self.b.ins().uextend(I64, pc);
        if self.mode.soft {
            let m = self.k64(1 << 40);
            want = self.b.ins().bor(want, m);
        }
        let ok = self.b.ins().icmp(IntCC::Equal, kv, want);
        self.chain(ok, f, pc);
    }
    /// Adresse prise par BX : bit 0 gardé, sinon alignée sur 4.
    fn bx_addr(&mut self, v: Value) -> Value {
        let t = self.b.ins().band_imm_u(v, 1);
        let al = self.b.ins().band_imm_u(v, 0xFFFF_FFFC);
        self.b.ins().select(t, v, al)
    }
    fn event(&mut self, ev: u32, code: u32) {
        let v = self.k(ev);
        self.st(v, O_EVENT);
        let v = self.k(code);
        self.st(v, O_CODE);
    }

    // --- Conditions ---

    fn cond(&mut self, c: u8) -> Value {
        let inv = c & 1 != 0;
        match self.last {
            Last::Int(a, b) => {
                let cc = match c {
                    0 => Some(IntCC::Equal),
                    1 => Some(IntCC::NotEqual),
                    2 => Some(IntCC::UnsignedGreaterThanOrEqual),
                    3 => Some(IntCC::UnsignedLessThan),
                    8 => Some(IntCC::UnsignedGreaterThan),
                    9 => Some(IntCC::UnsignedLessThanOrEqual),
                    10 => Some(IntCC::SignedGreaterThanOrEqual),
                    11 => Some(IntCC::SignedLessThan),
                    12 => Some(IntCC::SignedGreaterThan),
                    13 => Some(IntCC::SignedLessThanOrEqual),
                    _ => None,
                };
                if let Some(cc) = cc {
                    return self.b.ins().icmp(cc, a, b);
                }
            }
            Last::Fp(a, b) => {
                let cc = match c {
                    0 => Some(FloatCC::Equal),
                    1 => Some(FloatCC::NotEqual),
                    2 | 5 => Some(FloatCC::UnorderedOrGreaterThanOrEqual),
                    3 | 4 => Some(FloatCC::LessThan),
                    6 => Some(FloatCC::Unordered),
                    7 => Some(FloatCC::Ordered),
                    8 => Some(FloatCC::UnorderedOrGreaterThan),
                    9 => Some(FloatCC::LessThanOrEqual),
                    10 => Some(FloatCC::GreaterThanOrEqual),
                    11 => Some(FloatCC::UnorderedOrLessThan),
                    12 => Some(FloatCC::GreaterThan),
                    13 => Some(FloatCC::UnorderedOrLessThanOrEqual),
                    _ => None,
                };
                if let Some(cc) = cc {
                    return self.b.ins().fcmp(cc, a, b);
                }
            }
            Last::None => {}
        }
        let z = self.k(0);
        let eq = |inv: bool| if inv { IntCC::NotEqual } else { IntCC::Equal };
        let pos = |inv: bool| if inv { IntCC::SignedLessThan } else { IntCC::SignedGreaterThanOrEqual };
        match c >> 1 {
            0 => {
                let v = self.var(ZF);
                self.b.ins().icmp(eq(inv), v, z)
            }
            1 => {
                let v = self.var(CF);
                self.b.ins().icmp(eq(!inv), v, z)
            }
            2 => {
                let v = self.var(NF);
                self.b.ins().icmp(pos(!inv), v, z)
            }
            3 => {
                let v = self.var(VF);
                self.b.ins().icmp(pos(!inv), v, z)
            }
            4 => {
                let (c, zf) = (self.var(CF), self.var(ZF));
                let a = self.b.ins().icmp(IntCC::NotEqual, c, z);
                let b = self.b.ins().icmp(IntCC::NotEqual, zf, z);
                let r = self.b.ins().band(a, b);
                if inv { self.b.ins().bxor_imm_u(r, 1) } else { r }
            }
            5 => {
                let (n, v) = (self.var(NF), self.var(VF));
                let x = self.b.ins().bxor(n, v);
                self.b.ins().icmp(pos(inv), x, z)
            }
            _ => {
                let (n, v, zf) = (self.var(NF), self.var(VF), self.var(ZF));
                let x = self.b.ins().bxor(n, v);
                let a = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, x, z);
                let b = self.b.ins().icmp(IntCC::NotEqual, zf, z);
                let r = self.b.ins().band(a, b);
                if inv { self.b.ins().bxor_imm_u(r, 1) } else { r }
            }
        }
    }
    /// V de `last` entier : indicateurs complets déjà rangés dans les variables.
    fn set_nz(&mut self, v: Value) {
        self.set_var(NF, v);
        self.set_var(ZF, v);
    }

    // --- Mémoire ---

    /// Adresse dans l'appareil de `n` octets en `a`.
    fn addr(&mut self, a: Value, n: u32) -> Value {
        let off = self.b.ins().iadd_imm_s(a, -(self.mode.base as i64));
        let lim = self.k(self.mode.size - n);
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, off, lim);
        let (go, bad) = (self.b.create_block(), self.b.create_block());
        self.b.append_block_param(go, I64);
        self.b.set_cold_block(bad);
        let o = self.b.ins().uextend(I64, off);
        self.b.ins().brif(ok, go, &[BlockArg::Value(o)], bad, &[]);
        self.b.switch_to_block(bad);
        let c = self.ctx;
        self.call(H_FAULT, &[c, a]);
        let l = self.b.ins().iconst(I32, -0x4000_0000);
        let left = self.left;
        self.b.def_var(left, l);
        let o = self.k64(self.mode.size as u64);
        self.b.ins().jump(go, &[BlockArg::Value(o)]);
        self.b.switch_to_block(go);
        let o = self.b.block_params(go)[0];
        let ram = self.ram;
        self.b.ins().iadd(ram, o)
    }
    fn mf() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }
    fn note(&mut self, a: Value, n: u32) {
        if self.mode.verify {
            let (c, n) = (self.ctx, self.k(n));
            self.call(H_NOTE, &[c, a, n]);
        }
    }
    fn offset(&mut self, off: Off) -> Option<Value> {
        match off {
            Off::Imm(0) => None,
            Off::Imm(i) => Some(self.k(i as u32)),
            Off::Reg(m, t, n, sub) => {
                let v = self.r(m);
                let c = self.shifted(v, t, n);
                Some(if sub { self.b.ins().ineg(c) } else { c })
            }
        }
    }
    /// Décalage immédiat sans retenue.
    fn shifted(&mut self, v: Value, t: u8, n: u8) -> Value {
        match (t, n) {
            (0, 0) => v,
            (0, n) => self.b.ins().ishl_imm_u(v, n as i64),
            (1, 32) => self.k(0),
            (1, n) => self.b.ins().ushr_imm_u(v, n as i64),
            (2, n) => self.b.ins().sshr_imm_u(v, n.min(31) as i64),
            (3, n) => self.b.ins().rotr_imm_u(v, n as i64),
            _ => {
                let c = self.var(CF);
                let h = self.b.ins().ishl_imm_u(c, 31);
                let l = self.b.ins().ushr_imm_u(v, 1);
                self.b.ins().bor(h, l)
            }
        }
    }
    /// Opérande décalé ; avec la retenue si `carry`.
    fn operand(&mut self, sh: Sh, carry: bool) -> (Value, Option<Value>) {
        match sh {
            Sh::Imm(v, c) => {
                let x = self.k(v);
                (x, if carry && c < 2 { Some(self.k(c as u32)) } else { None })
            }
            Sh::Reg(m, t, n) => {
                let v = self.r(m);
                let x = self.shifted(v, t, n);
                if !carry || (t == 0 && n == 0) {
                    return (x, None);
                }
                let c = match t {
                    0 => {
                        let s = self.b.ins().ushr_imm_u(v, 32 - n as i64);
                        self.b.ins().band_imm_u(s, 1)
                    }
                    4 => self.b.ins().band_imm_u(v, 1),
                    3 => self.b.ins().ushr_imm_u(x, 31),
                    _ => {
                        let s = self.b.ins().ushr_imm_u(v, n as i64 - 1);
                        self.b.ins().band_imm_u(s, 1)
                    }
                };
                (x, Some(c))
            }
            Sh::RegReg(m, t, r) => {
                let v = self.r(m);
                let n = self.r(r);
                let n = self.b.ins().band_imm_u(n, 255);
                let nz = self.b.ins().icmp_imm_u(IntCC::NotEqual, n, 0);
                // Sur 64 bits, la quantité bornée à 33 (ou 63) ne déborde pas.
                let lim = self.k(if t == 2 { 32 } else { 33 });
                let nn = if t == 3 { self.b.ins().band_imm_u(n, 31) } else { self.b.ins().umin(n, lim) };
                let (x, c) = match t {
                    0 => {
                        let w = self.b.ins().uextend(I64, v);
                        let w = self.b.ins().ishl(w, nn);
                        let x = self.b.ins().ireduce(I32, w);
                        let h = self.b.ins().ushr_imm_u(w, 32);
                        (x, self.b.ins().ireduce(I32, h))
                    }
                    1 | 2 => {
                        // Le bit sorti est juste sous la valeur décalée : mot placé en haut.
                        let w = if t == 1 { self.b.ins().uextend(I64, v) } else { self.b.ins().sextend(I64, v) };
                        let w = self.b.ins().ishl_imm_u(w, 1);
                        let w = if t == 1 { self.b.ins().ushr(w, nn) } else { self.b.ins().sshr(w, nn) };
                        let c = self.b.ins().ireduce(I32, w);
                        let x = self.b.ins().ushr_imm_u(w, 1);
                        let x = self.b.ins().ireduce(I32, x);
                        (x, c)
                    }
                    _ => {
                        let x = self.b.ins().rotr(v, nn);
                        (x, self.b.ins().ushr_imm_u(x, 31))
                    }
                };
                if !carry {
                    return (x, None);
                }
                let c = self.b.ins().band_imm_u(c, 1);
                let old = self.var(CF);
                (x, Some(self.b.ins().select(nz, c, old)))
            }
        }
    }

    // --- Registres flottants ---

    fn s(&mut self, i: u8) -> Value {
        let i = i as usize & 31;
        match self.class[i / 4] {
            0 => self.var(VS + i),
            1 => {
                let d = self.var(VD + i / 2);
                let v = self.b.ins().bitcast(I64, MemFlagsData::new(), d);
                let v = if i & 1 != 0 { self.b.ins().ushr_imm_u(v, 32) } else { v };
                let v = self.b.ins().ireduce(I32, v);
                self.b.ins().bitcast(F32, MemFlagsData::new(), v)
            }
            _ => {
                let q = self.var(VQ + i / 4);
                let v = self.cast(F32X4, q);
                self.b.ins().extractlane(v, (i & 3) as u8)
            }
        }
    }
    fn set_s(&mut self, i: u8, x: Value) {
        let i = i as usize & 31;
        match self.class[i / 4] {
            0 => self.set_var(VS + i, x),
            1 => {
                let d = self.var(VD + i / 2);
                let v = self.b.ins().bitcast(I64, MemFlagsData::new(), d);
                let x = self.bits(x);
                let x = self.b.ins().uextend(I64, x);
                let (m, x) = if i & 1 != 0 { (0xFFFF_FFFFu64, self.b.ins().ishl_imm_u(x, 32)) } else { (0xFFFF_FFFF_0000_0000, x) };
                let m = self.k64(m);
                let v = self.b.ins().band(v, m);
                let v = self.b.ins().bor(v, x);
                let v = self.b.ins().bitcast(F64, MemFlagsData::new(), v);
                self.set_var(VD + i / 2, v)
            }
            _ => {
                let q = self.var(VQ + i / 4);
                let v = self.cast(F32X4, q);
                let v = self.b.ins().insertlane(v, x, (i & 3) as u8);
                let v = self.cast(I8X16, v);
                self.set_var(VQ + i / 4, v)
            }
        }
    }
    fn bits(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32, MemFlagsData::new(), v)
    }
    fn fbits(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32, MemFlagsData::new(), v)
    }
    fn cast(&mut self, t: Type, v: Value) -> Value {
        if self.b.func.dfg.value_type(v) == t {
            return v;
        }
        self.b.ins().bitcast(t, LE(), v)
    }
    /// Registre D en entier de 64 bits.
    fn d64(&mut self, i: u8) -> Value {
        let i = i as usize & 31;
        if self.class[i / 2] == 1 {
            let d = self.var(VD + i);
            self.b.ins().bitcast(I64, MemFlagsData::new(), d)
        } else {
            let q = self.var(VQ + i / 2);
            let v = self.cast(I64X2, q);
            self.b.ins().extractlane(v, (i & 1) as u8)
        }
    }
    fn set_d64(&mut self, i: u8, x: Value) {
        let i = i as usize & 31;
        if self.class[i / 2] == 1 {
            let v = self.b.ins().bitcast(F64, MemFlagsData::new(), x);
            self.set_var(VD + i, v);
        } else {
            let q = self.var(VQ + i / 2);
            let v = self.cast(I64X2, q);
            let v = self.b.ins().insertlane(v, x, (i & 1) as u8);
            let v = self.cast(I8X16, v);
            self.set_var(VQ + i / 2, v);
        }
    }
    fn d(&mut self, i: u8) -> Value {
        if self.class[i as usize / 2] == 1 {
            return self.var(VD + i as usize);
        }
        let v = self.d64(i);
        self.b.ins().bitcast(F64, MemFlagsData::new(), v)
    }
    fn set_d(&mut self, i: u8, x: Value) {
        if self.class[i as usize / 2] == 1 {
            return self.set_var(VD + i as usize, x);
        }
        let v = self.b.ins().bitcast(I64, MemFlagsData::new(), x);
        self.set_d64(i, v);
    }
    fn f(&mut self, dbl: bool, i: u8) -> Value {
        if dbl { self.d(i) } else { self.s(i) }
    }
    fn set_f(&mut self, dbl: bool, i: u8, v: Value) {
        if dbl { self.set_d(i, v) } else { self.set_s(i, v) }
    }
    /// Opérande NEON (la moitié haute d'un D est sans importance).
    fn v(&mut self, q: bool, i: u8) -> Value {
        if q {
            return self.var(VQ + i as usize / 2);
        }
        if self.class[i as usize / 2] == 2 && i & 1 == 0 {
            return self.var(VQ + i as usize / 2);
        }
        let v = self.d64(i);
        let v = self.b.ins().scalar_to_vector(I64X2, v);
        self.cast(I8X16, v)
    }
    fn set_v(&mut self, q: bool, i: u8, x: Value) {
        let x = self.cast(I8X16, x);
        if q {
            self.set_var(VQ + i as usize / 2, x);
        } else {
            let v = self.cast(I64X2, x);
            let v = self.b.ins().extractlane(v, 0);
            self.set_d64(i, v);
        }
    }
    /// Registres d'un accès entre les variables et l'état (routines qui travaillent sur l'état).
    fn sync(&mut self, vars: u128, store: bool) {
        for i in VQ..N_VARS {
            if vars >> i & 1 != 0 {
                if store {
                    if self.dirty >> i & 1 != 0 {
                        let v = self.var(i);
                        self.st(v, slot(i));
                    }
                } else {
                    let v = self.ld(vty(i), slot(i));
                    self.set_var(i, v);
                }
            }
        }
    }
    /// Instruction flottante faite par une routine sur l'état.
    fn by_helper(&mut self, op: &Op, h: usize, code: u64, addr: Option<Value>) {
        let a = access(op);
        let all = Region::vars(&self.class, 0, a.s, a.d, a.q);
        let w = Region::vars(&self.class, 0, a.w_s, a.w_d, a.w_q);
        self.sync(all, true);
        let (c, k) = (self.ctx, self.k64(code));
        match addr {
            Some(x) => self.call(h, &[c, k, x]),
            None => self.call(h, &[c, k]),
        };
        self.sync(w, false);
        if matches!(op, Op::Vfp { op: V::Cmp | V::CmpE | V::CmpZ | V::CmpZE, .. }) {
            let v = self.ld(I32, slot(FN));
            self.set_var(FN, v);
        }
    }

    // --- Blocs ---

    fn block(&mut self, bb: &Bb) {
        let mut open: Option<(u8, Block)> = None;
        let last = bb.ins.len() - 1;
        for (k, x) in bb.ins.iter().enumerate() {
            self.pc = x.pc;
            let op = &x.i.op;
            let next = x.pc.wrapping_add(x.i.len as u32);
            let after = it_next(op, x.it);
            let end = ends(op) || matches!(op, Op::Vmsr { .. });
            let c = x.i.cond;
            if let Some((oc, m)) = open {
                if oc != c || end {
                    self.b.ins().jump(m, &[]);
                    self.b.switch_to_block(m);
                    self.last = Last::None;
                    self.fcmp = None;
                    self.clean.clear();
                    open = None;
                }
            }
            if end {
                if c != 14 {
                    let v = self.cond(c);
                    let (yes, no) = (self.b.create_block(), self.b.create_block());
                    self.b.ins().brif(v, yes, &[], no, &[]);
                    self.b.switch_to_block(no);
                    let d = self.dirty;
                    self.goto(next, after);
                    self.dirty = d;
                    self.b.switch_to_block(yes);
                }
                self.end(x, next, after);
                return;
            }
            if c != 14 && open.is_none() {
                let v = self.cond(c);
                let (yes, m) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(v, yes, &[], m, &[]);
                self.b.switch_to_block(yes);
                open = Some((c, m));
            }
            self.instr(op);
            if let Some((_, m)) = open {
                let a = access(op);
                // Indicateurs changés : la condition ne vaut plus pour la suite.
                let nzcv = a.w_core >> NF & 0xF != 0 || k == last;
                if nzcv {
                    self.b.ins().jump(m, &[]);
                    self.b.switch_to_block(m);
                    self.last = Last::None;
                    self.fcmp = None;
                    self.clean.clear();
                    open = None;
                }
            }
            if k == last {
                self.goto(next, after);
                return;
            }
        }
    }

    /// Instruction qui finit un bloc.
    fn end(&mut self, x: &Ins, next: u32, after: u32) {
        match x.i.op {
            Op::B { target, link } => {
                if link {
                    let v = self.k(next);
                    self.set(14, v);
                }
                self.goto(target, 0);
            }
            Op::Bx { rm, link } => {
                let v = self.r(rm);
                if link {
                    let l = self.k(next);
                    self.set(14, l);
                }
                let v = self.bx_addr(v);
                self.goto_dyn(v);
            }
            Op::Cbz { nz, rn, target } => {
                let v = self.r(rn);
                let c = self.b.ins().icmp_imm_u(if nz { IntCC::NotEqual } else { IntCC::Equal }, v, 0);
                let (yes, no) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(c, yes, &[], no, &[]);
                self.b.switch_to_block(no);
                self.goto(next, 0);
                self.b.switch_to_block(yes);
                self.goto(target, 0);
            }
            Op::Tb { h, rn, rm } => {
                let (a, i) = (self.r(rn), self.r(rm));
                let i = if h { self.b.ins().ishl_imm_u(i, 1) } else { i };
                let a = self.b.ins().iadd(a, i);
                let p = self.addr(a, 1 + h as u32);
                let o = if h { self.b.ins().uload16(I32, Self::mf(), p, 0) } else { self.b.ins().uload8(I32, Self::mf(), p, 0) };
                let o = self.b.ins().ishl_imm_u(o, 1);
                let t = self.b.ins().iadd_imm_s(o, x.pc.wrapping_add(4) as i32 as i64);
                self.goto_dyn(t);
            }
            Op::Svc(n) => {
                self.event(EV_SVC, n);
                self.leave_to(next, after);
            }
            Op::Bkpt(n) => {
                self.event(EV_BKPT, n);
                self.leave_to(next, after);
            }
            Op::Udf => {
                self.event(EV_UDF, x.pc);
                self.leave_to(next, after);
            }
            Op::Vmsr { rt, reg } => {
                if reg == 1 {
                    let v = self.r(rt);
                    let f = self.b.ins().band_imm_u(v, 0x07F7_9F9F);
                    self.st(f, O_FPSCR);
                    let q = self.b.ins().ushr_imm_u(v, 27);
                    let q = self.b.ins().band_imm_u(q, 1);
                    self.st(q, O_QC);
                    let n = self.b.ins().band_imm_u(v, 0xF000_0000);
                    self.set_var(FN, n);
                }
                // Le mode de la région peut avoir changé.
                self.leave_to(next, after);
            }
            Op::Dp { op, sh, rn, .. } => {
                let v = self.dp_value(op, rn, sh);
                let v = if x.pc & 1 != 0 { self.b.ins().bor_imm_u(v, 1) } else { self.bx_addr(v) };
                self.goto_dyn(v);
            }
            Op::Mem { .. } | Op::Ldm { .. } => {
                let v = self.mem_op(&x.i.op).unwrap();
                let v = self.bx_addr(v);
                self.goto_dyn(v);
            }
            _ => unreachable!(),
        }
    }

    /// Résultat d'une opération sans indicateurs.
    fn dp_value(&mut self, op: D, rn: u8, sh: Sh) -> Value {
        let (b, _) = self.operand(sh, false);
        let a = if op.no_rn() { b } else { self.r(rn) };
        match op {
            D::And | D::Tst => self.b.ins().band(a, b),
            D::Eor | D::Teq => self.b.ins().bxor(a, b),
            D::Orr => self.b.ins().bor(a, b),
            D::Mov => b,
            D::Bic => self.b.ins().band_not(a, b),
            D::Mvn => self.b.ins().bnot(b),
            D::Orn => self.b.ins().bor_not(a, b),
            D::Add | D::Cmn => self.b.ins().iadd(a, b),
            D::Sub | D::Cmp => self.b.ins().isub(a, b),
            D::Rsb => self.b.ins().isub(b, a),
            D::Adc => {
                let c = self.var(CF);
                let t = self.b.ins().iadd(a, b);
                self.b.ins().iadd(t, c)
            }
            D::Sbc | D::Rsc => {
                let c = self.var(CF);
                let (x, y) = if op == D::Sbc { (a, b) } else { (b, a) };
                let ny = self.b.ins().bnot(y);
                let t = self.b.ins().iadd(x, ny);
                self.b.ins().iadd(t, c)
            }
        }
    }

    fn dp(&mut self, op: D, s: bool, rd: u8, rn: u8, sh: Sh) {
        if !s {
            let v = self.dp_value(op, rn, sh);
            self.set(rd, v);
            return;
        }
        if op.logical() {
            let (b, c) = self.operand(sh, true);
            let a = if op.no_rn() { b } else { self.r(rn) };
            let r = match op {
                D::And | D::Tst => self.b.ins().band(a, b),
                D::Eor | D::Teq => self.b.ins().bxor(a, b),
                D::Orr => self.b.ins().bor(a, b),
                D::Bic => self.b.ins().band_not(a, b),
                D::Mvn => self.b.ins().bnot(b),
                D::Orn => self.b.ins().bor_not(a, b),
                _ => b,
            };
            self.set_nz(r);
            if let Some(c) = c {
                self.set_var(CF, c);
            }
            if !op.no_rd() {
                self.set(rd, r);
            }
            return;
        }
        let (b, _) = self.operand(sh, false);
        let a = self.r(rn);
        match op {
            D::Add | D::Cmn => {
                let r = self.b.ins().iadd(a, b);
                let c = self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
                let c = self.b2i(c);
                self.set_nz(r);
                self.set_var(CF, c);
                let (x, y) = (self.b.ins().bxor(a, r), self.b.ins().bxor(b, r));
                let v = self.b.ins().band(x, y);
                self.set_var(VF, v);
                if op == D::Add {
                    self.set(rd, r);
                }
            }
            D::Sub | D::Cmp | D::Rsb => {
                let (a, b) = if op == D::Rsb { (b, a) } else { (a, b) };
                let r = self.b.ins().isub(a, b);
                let c = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
                let c = self.b2i(c);
                self.set_nz(r);
                self.set_var(CF, c);
                let (x, y) = (self.b.ins().bxor(a, b), self.b.ins().bxor(a, r));
                let v = self.b.ins().band(x, y);
                self.set_var(VF, v);
                if op != D::Cmp {
                    self.set(rd, r);
                }
                self.last = Last::Int(a, b);
            }
            _ => {
                let (x, y) = match op {
                    D::Adc => (a, b),
                    D::Sbc => (a, self.b.ins().bnot(b)),
                    _ => (b, self.b.ins().bnot(a)),
                };
                let cf = self.var(CF);
                let (wx, wy, wc) = (self.b.ins().uextend(I64, x), self.b.ins().uextend(I64, y), self.b.ins().uextend(I64, cf));
                let t = self.b.ins().iadd(wx, wy);
                let t = self.b.ins().iadd(t, wc);
                let r = self.b.ins().ireduce(I32, t);
                let c = self.b.ins().ushr_imm_u(t, 32);
                let c = self.b.ins().ireduce(I32, c);
                self.set_nz(r);
                self.set_var(CF, c);
                let (p, q) = (self.b.ins().bxor(x, r), self.b.ins().bxor(y, r));
                let v = self.b.ins().band(p, q);
                self.set_var(VF, v);
                self.set(rd, r);
            }
        }
    }

    /// Accès général ou multiple ; rend la valeur chargée dans PC.
    fn mem_op(&mut self, op: &Op) -> Option<Value> {
        match *op {
            Op::Mem { load, sz, rt, rt2, rn, off, pre, wb, pc } => {
                let base = if rn == 15 { self.k(pc) } else { self.r(rn) };
                let o = self.offset(off);
                let moved = match (off, o) {
                    (Off::Imm(i), Some(_)) => self.b.ins().iadd_imm_s(base, i as i64),
                    (_, Some(o)) => self.b.ins().iadd(base, o),
                    _ => base,
                };
                let a = if pre { moved } else { base };
                let mut ret = None;
                if load {
                    let p = self.addr(a, sz.bytes());
                    let f = Self::mf();
                    let v = match sz {
                        Sz::B => self.b.ins().uload8(I32, f, p, 0),
                        Sz::Sb => self.b.ins().sload8(I32, f, p, 0),
                        Sz::H => self.b.ins().uload16(I32, f, p, 0),
                        Sz::Sh => self.b.ins().sload16(I32, f, p, 0),
                        _ => self.b.ins().load(I32, f, p, 0),
                    };
                    let v2 = if sz == Sz::D { Some(self.b.ins().load(I32, f, p, 4)) } else { None };
                    if wb {
                        self.set(rn, moved);
                    }
                    if rt == 15 {
                        ret = Some(v);
                    } else {
                        self.set(rt, v);
                    }
                    if let Some(v2) = v2 {
                        self.set(rt2, v2);
                    }
                } else {
                    self.note(a, sz.bytes());
                    let v = self.r(rt);
                    let v2 = if sz == Sz::D { Some(self.r(rt2)) } else { None };
                    let p = self.addr(a, sz.bytes());
                    let f = Self::mf();
                    match sz.bytes() {
                        1 => self.b.ins().istore8(f, v, p, 0),
                        2 => self.b.ins().istore16(f, v, p, 0),
                        _ => self.b.ins().store(f, v, p, 0),
                    };
                    if let Some(v2) = v2 {
                        self.b.ins().store(f, v2, p, 4);
                    }
                    if wb {
                        self.set(rn, moved);
                    }
                }
                ret
            }
            Op::Ldm { load, rn, list, inc, before, wb } => {
                let n = list.count_ones();
                if n == 0 {
                    return None;
                }
                let base = self.r(rn);
                let lo = if inc { if before { 4 } else { 0 } } else { -(4 * n as i64) + if before { 0 } else { 4 } };
                let a = if lo != 0 { self.b.ins().iadd_imm_s(base, lo) } else { base };
                let moved = self.b.ins().iadd_imm_s(base, if inc { 4 * n as i64 } else { -(4 * n as i64) });
                let mut ret = None;
                if !load {
                    self.note(a, 4 * n);
                }
                let p = self.addr(a, 4 * n);
                let mut at = 0;
                if load {
                    if wb && list >> rn & 1 == 0 {
                        self.set(rn, moved);
                    }
                    for i in 0..16u8 {
                        if list >> i & 1 != 0 {
                            let v = self.b.ins().load(I32, Self::mf(), p, at);
                            if i == 15 {
                                ret = Some(v);
                            } else {
                                self.set(i, v);
                            }
                            at += 4;
                        }
                    }
                } else {
                    for i in 0..16u8 {
                        if list >> i & 1 != 0 {
                            let v = self.r(i);
                            self.b.ins().store(Self::mf(), v, p, at);
                            at += 4;
                        }
                    }
                    if wb {
                        self.set(rn, moved);
                    }
                }
                ret
            }
            _ => None,
        }
    }

    fn half(&mut self, v: Value, top: bool) -> Value {
        if top {
            self.b.ins().sshr_imm_u(v, 16)
        } else {
            let t = self.b.ins().ireduce(I16, v);
            self.b.ins().sextend(I32, t)
        }
    }
    fn or_q(&mut self, c: Value) {
        let c = self.b2i(c);
        let q = self.ld(I32, O_Q);
        let q = self.b.ins().bor(q, c);
        self.st(q, O_Q);
    }
    /// Somme de 64 bits tronquée à 32, Q si elle déborde.
    fn sum_q(&mut self, w: Value) -> Value {
        let r = self.b.ins().ireduce(I32, w);
        let e = self.b.ins().sextend(I64, r);
        let c = self.b.ins().icmp(IntCC::NotEqual, e, w);
        self.or_q(c);
        r
    }
    fn acc(&mut self, p: Value, ra: u8) -> Value {
        if ra == 16 {
            return p;
        }
        let a = self.r(ra);
        let (x, y) = (self.b.ins().sextend(I64, p), self.b.ins().sextend(I64, a));
        let w = self.b.ins().iadd(x, y);
        self.sum_q(w)
    }
    fn pair(&mut self, lo: u8, hi: u8) -> Value {
        let (l, h) = (self.r(lo), self.r(hi));
        let (l, h) = (self.b.ins().uextend(I64, l), self.b.ins().uextend(I64, h));
        let h = self.b.ins().ishl_imm_u(h, 32);
        self.b.ins().bor(l, h)
    }
    fn set_pair(&mut self, lo: u8, hi: u8, v: Value) {
        let l = self.b.ins().ireduce(I32, v);
        let h = self.b.ins().ushr_imm_u(v, 32);
        let h = self.b.ins().ireduce(I32, h);
        self.set(lo, l);
        self.set(hi, h);
    }
    /// Produits de deux demi-mots (étendus à 64 bits).
    fn dual(&mut self, rn: u8, rm: u8, x: bool) -> (Value, Value) {
        let (a, b) = (self.r(rn), self.r(rm));
        let (al, ah) = (self.half(a, false), self.half(a, true));
        let (bl, bh) = (self.half(b, x), self.half(b, !x));
        let (p, q) = (self.b.ins().imul(al, bl), self.b.ins().imul(ah, bh));
        (self.b.ins().sextend(I64, p), self.b.ins().sextend(I64, q))
    }
    /// Borne une valeur de 64 bits ; Q si elle change.
    fn clamp_q(&mut self, v: Value, lo: i64, hi: i64) -> Value {
        let (l, h) = (self.b.ins().iconst(I64, lo), self.b.ins().iconst(I64, hi));
        let m = self.b.ins().smax(v, l);
        let m = self.b.ins().smin(m, h);
        let c = self.b.ins().icmp(IntCC::NotEqual, m, v);
        self.or_q(c);
        m
    }

    fn media(&mut self, op: M, imm: u8, rd: u8, rn: u8, rm: u8, ty: u8, amt: u8) {
        let m = self.r(rm);
        let b = self.shifted(m, ty, amt);
        let a = self.r(rn);
        let r = match op {
            M::Clz => self.b.ins().clz(b),
            M::Rev => self.b.ins().bswap(b),
            M::Rbit => self.b.ins().bitrev(b),
            M::Rev16 => {
                let x = self.b.ins().bswap(b);
                self.b.ins().rotr_imm_u(x, 16)
            }
            M::Revsh => {
                let x = self.b.ins().bswap(b);
                self.b.ins().sshr_imm_u(x, 16)
            }
            M::PkhBt | M::PkhTb => {
                let (lo, hi) = if op == M::PkhBt { (a, b) } else { (b, a) };
                let l = self.b.ins().band_imm_u(lo, 0xFFFF);
                let h = self.b.ins().band_imm_u(hi, 0xFFFF_0000);
                self.b.ins().bor(l, h)
            }
            M::Udiv | M::Sdiv => {
                let z = self.b.ins().icmp_imm_u(IntCC::Equal, b, 0);
                let one = self.k(1);
                let d = self.b.ins().select(z, one, b);
                let zero = self.k(0);
                let q = if op == M::Udiv {
                    self.b.ins().udiv(a, d)
                } else {
                    // -2^31 / -1 : calculé sur 64 bits.
                    let (x, y) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, d));
                    let q = self.b.ins().sdiv(x, y);
                    self.b.ins().ireduce(I32, q)
                };
                self.b.ins().select(z, zero, q)
            }
            M::Qadd | M::Qsub | M::Qdadd | M::Qdsub => {
                let (x, y) = (self.b.ins().sextend(I64, b), self.b.ins().sextend(I64, a));
                let (lo, hi) = (i32::MIN as i64, i32::MAX as i64);
                let y = if matches!(op, M::Qdadd | M::Qdsub) {
                    let t = self.b.ins().iadd(y, y);
                    self.clamp_q(t, lo, hi)
                } else {
                    y
                };
                let w = if matches!(op, M::Qadd | M::Qdadd) { self.b.ins().iadd(x, y) } else { self.b.ins().isub(x, y) };
                let w = self.clamp_q(w, lo, hi);
                self.b.ins().ireduce(I32, w)
            }
            M::Ssat | M::Usat => {
                let x = self.b.ins().sextend(I64, b);
                let (lo, hi) = if op == M::Ssat { (-(1i64 << (imm - 1)), (1i64 << (imm - 1)) - 1) } else { (0, (1i64 << imm) - 1) };
                let w = self.clamp_q(x, lo, hi);
                self.b.ins().ireduce(I32, w)
            }
            M::Sel => {
                let g = self.var(GE);
                // Bit k de GE étalé sur l'octet k.
                let m = self.b.ins().imul_imm_s(g, 0x0020_4081);
                let m = self.b.ins().band_imm_u(m, 0x0101_0101);
                let m = self.b.ins().imul_imm_s(m, 255);
                let x = self.b.ins().band(a, m);
                let y = self.b.ins().band_not(b, m);
                self.b.ins().bor(x, y)
            }
            _ => {
                let (o, i, g) = (self.k(op as u32), self.k(imm as u32), self.var(GE));
                let r = self.call(H_MEDIA, &[o, i, a, b, g]).unwrap();
                let h = self.b.ins().ushr_imm_u(r, 32);
                let h = self.b.ins().ireduce(I32, h);
                if op == M::Par {
                    self.set_var(GE, h);
                } else if matches!(op, M::Ssat16 | M::Usat16) {
                    let q = self.b.ins().ushr_imm_u(h, 4);
                    let old = self.ld(I32, O_Q);
                    let q = self.b.ins().bor(old, q);
                    self.st(q, O_Q);
                }
                self.b.ins().ireduce(I32, r)
            }
        };
        self.set(rd, r);
    }

    fn instr(&mut self, op: &Op) {
        match *op {
            Op::Dp { op, s, rd, rn, sh } => self.dp(op, s, rd, rn, sh),
            Op::Movt { rd, imm } => {
                let v = self.r(rd);
                let l = self.b.ins().band_imm_u(v, 0xFFFF);
                let v = self.b.ins().bor_imm_u(l, (imm as i64) << 16);
                self.set(rd, v);
            }
            Op::Mul { s, rd, rn, rm } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let r = self.b.ins().imul(a, b);
                self.set(rd, r);
                if s {
                    self.set_nz(r);
                }
            }
            Op::Mla { s, sub, rd, rn, rm, ra } => {
                let (a, b, c) = (self.r(rn), self.r(rm), self.r(ra));
                let p = self.b.ins().imul(a, b);
                let r = if sub { self.b.ins().isub(c, p) } else { self.b.ins().iadd(c, p) };
                self.set(rd, r);
                if s {
                    self.set_nz(r);
                }
            }
            Op::Mull { k, s, lo, hi, rn, rm } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let (a, b) = if k == 2 || k == 3 { (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b)) } else { (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b)) };
                let p = self.b.ins().imul(a, b);
                let r = match k {
                    0 | 2 => p,
                    1 | 3 => {
                        let c = self.pair(lo, hi);
                        self.b.ins().iadd(p, c)
                    }
                    _ => {
                        let (l, h) = (self.r(lo), self.r(hi));
                        let (l, h) = (self.b.ins().uextend(I64, l), self.b.ins().uextend(I64, h));
                        let t = self.b.ins().iadd(p, l);
                        self.b.ins().iadd(t, h)
                    }
                };
                self.set_pair(lo, hi, r);
                if s {
                    let h = self.b.ins().ushr_imm_u(r, 32);
                    let h = self.b.ins().ireduce(I32, h);
                    let z = self.b.ins().icmp_imm_u(IntCC::NotEqual, r, 0);
                    let z = self.b2i(z);
                    self.set_var(NF, h);
                    self.set_var(ZF, z);
                }
            }
            Op::SmlaXy { rd, rn, rm, ra, x, y } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let (a, b) = (self.half(a, x), self.half(b, y));
                let p = self.b.ins().imul(a, b);
                let r = self.acc(p, ra);
                self.set(rd, r);
            }
            Op::SmlaW { rd, rn, rm, ra, y } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let b = self.half(b, y);
                let (a, b) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b));
                let p = self.b.ins().imul(a, b);
                let p = self.b.ins().sshr_imm_u(p, 16);
                let p = self.b.ins().ireduce(I32, p);
                let r = self.acc(p, ra);
                self.set(rd, r);
            }
            Op::SmlalXy { lo, hi, rn, rm, x, y } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let (a, b) = (self.half(a, x), self.half(b, y));
                let p = self.b.ins().imul(a, b);
                let p = self.b.ins().sextend(I64, p);
                let c = self.pair(lo, hi);
                let r = self.b.ins().iadd(p, c);
                self.set_pair(lo, hi, r);
            }
            Op::Smlad { sub, x, rd, rn, rm, ra } => {
                let (p, q) = self.dual(rn, rm, x);
                let mut w = if sub { self.b.ins().isub(p, q) } else { self.b.ins().iadd(p, q) };
                if ra != 16 {
                    let a = self.r(ra);
                    let a = self.b.ins().sextend(I64, a);
                    w = self.b.ins().iadd(w, a);
                }
                let r = self.sum_q(w);
                self.set(rd, r);
            }
            Op::Smlald { sub, x, lo, hi, rn, rm } => {
                let (p, q) = self.dual(rn, rm, x);
                let w = if sub { self.b.ins().isub(p, q) } else { self.b.ins().iadd(p, q) };
                let c = self.pair(lo, hi);
                let r = self.b.ins().iadd(w, c);
                self.set_pair(lo, hi, r);
            }
            Op::Smmla { sub, r, rd, rn, rm, ra } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let (a, b) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b));
                let p = self.b.ins().imul(a, b);
                let c = if ra == 16 {
                    self.k64(0)
                } else {
                    let a = self.r(ra);
                    let a = self.b.ins().uextend(I64, a);
                    self.b.ins().ishl_imm_u(a, 32)
                };
                let w = if sub { self.b.ins().isub(c, p) } else { self.b.ins().iadd(c, p) };
                let w = if r { self.b.ins().iadd_imm_s(w, 0x8000_0000) } else { w };
                let h = self.b.ins().ushr_imm_u(w, 32);
                let h = self.b.ins().ireduce(I32, h);
                self.set(rd, h);
            }
            Op::Usada8 { rd, rn, rm, ra } => {
                let (a, b) = (self.r(rn), self.r(rm));
                let (o, z) = (self.k(M::Usad8 as u32), self.k(0));
                let r = self.call(H_MEDIA, &[o, z, a, b, z]).unwrap();
                let mut r = self.b.ins().ireduce(I32, r);
                if ra != 16 {
                    let a = self.r(ra);
                    r = self.b.ins().iadd(r, a);
                }
                self.set(rd, r);
            }
            Op::Media { op, imm, rd, rn, rm, ty, amt } => self.media(op, imm, rd, rn, rm, ty, amt),
            Op::Ext { k, rd, rn, rm, rot } => {
                let v = self.r(rm);
                let v = if rot != 0 { self.b.ins().rotr_imm_u(v, rot as i64) } else { v };
                if k == 0 || k == 4 {
                    let l = self.b.ins().band_imm_u(v, 0x00FF_00FF);
                    let e = if k == 0 {
                        // Signe de chaque octet étendu dans son demi-mot.
                        let s = self.b.ins().band_imm_u(v, 0x0080_0080);
                        let m = self.b.ins().ishl_imm_u(s, 1);
                        let m2 = self.b.ins().ushr_imm_u(s, 7);
                        let m2 = self.b.ins().imul_imm_s(m2, 0xFF00);
                        let _ = m;
                        self.b.ins().bor(l, m2)
                    } else {
                        l
                    };
                    let r = if rn == 15 {
                        e
                    } else {
                        let a = self.r(rn);
                        let al = self.b.ins().iadd(a, e);
                        let al = self.b.ins().band_imm_u(al, 0xFFFF);
                        let eh = self.b.ins().band_imm_u(e, 0xFFFF_0000);
                        let ah = self.b.ins().band_imm_u(a, 0xFFFF_0000);
                        let h = self.b.ins().iadd(ah, eh);
                        self.b.ins().bor(al, h)
                    };
                    self.set(rd, r);
                    return;
                }
                let (t, signed) = match k {
                    2 => (I8, true),
                    3 => (I16, true),
                    6 => (I8, false),
                    _ => (I16, false),
                };
                let n = self.b.ins().ireduce(t, v);
                let e = if signed { self.b.ins().sextend(I32, n) } else { self.b.ins().uextend(I32, n) };
                let r = if rn == 15 {
                    e
                } else {
                    let a = self.r(rn);
                    self.b.ins().iadd(a, e)
                };
                self.set(rd, r);
            }
            Op::Bf { rd, rn, lsb, w } => {
                let m = (if w == 32 { u32::MAX } else { (1u32 << w) - 1 }) << lsb;
                let d = self.r(rd);
                let d = self.b.ins().band_imm_u(d, !m as i64);
                let r = if rn == 16 {
                    d
                } else {
                    let v = self.r(rn);
                    let v = self.b.ins().ishl_imm_u(v, lsb as i64);
                    let v = self.b.ins().band_imm_u(v, m as i64);
                    self.b.ins().bor(d, v)
                };
                self.set(rd, r);
            }
            Op::Bfx { signed, rd, rn, lsb, w } => {
                let v = self.r(rn);
                let w = w.min(32 - lsb);
                let up = self.b.ins().ishl_imm_u(v, 32 - lsb as i64 - w as i64);
                let r = if signed { self.b.ins().sshr_imm_u(up, 32 - w as i64) } else { self.b.ins().ushr_imm_u(up, 32 - w as i64) };
                self.set(rd, r);
            }
            Op::Mem { .. } | Op::Ldm { .. } => {
                self.mem_op(op);
            }
            Op::Ldrex { sz, rt, rt2, rn, imm } => {
                let a = self.r(rn);
                let a = self.b.ins().iadd_imm_s(a, imm as i64);
                let (c, z, n) = (self.ctx, self.k64(0), self.k(sz.bytes()));
                let v = self.call(H_EXCL, &[c, a, z, n]).unwrap();
                if sz == Sz::D {
                    self.set_pair(rt, rt2, v);
                } else {
                    let v = self.b.ins().ireduce(I32, v);
                    self.set(rt, v);
                }
            }
            Op::Strex { sz, rd, rt, rt2, rn, imm } => {
                let a = self.r(rn);
                let a = self.b.ins().iadd_imm_s(a, imm as i64);
                let v = if sz == Sz::D {
                    self.pair(rt, rt2)
                } else {
                    let v = self.r(rt);
                    self.b.ins().uextend(I64, v)
                };
                let (c, n) = (self.ctx, self.k(sz.bytes() | 1 << 8));
                let r = self.call(H_EXCL, &[c, a, v, n]).unwrap();
                let r = self.b.ins().ireduce(I32, r);
                self.set(rd, r);
            }
            Op::Clrex => {
                let z = self.k(0);
                self.st(z, offset_of!(Cpu, ex_on) as i32);
            }
            Op::Swp { b, rt, rm, rn } => {
                let (a, v) = (self.r(rn), self.r(rm));
                let v = self.b.ins().uextend(I64, v);
                let (c, n) = (self.ctx, self.k(if b { 1 } else { 4 } | 2 << 8));
                let r = self.call(H_EXCL, &[c, a, v, n]).unwrap();
                let r = self.b.ins().ireduce(I32, r);
                self.set(rt, r);
            }
            Op::Nop | Op::It(_) => {}
            Op::Mrs { rd } => {
                let (n, z, c, v, g) = (self.var(NF), self.var(ZF), self.var(CF), self.var(VF), self.var(GE));
                let q = self.ld(I32, O_Q);
                let n = self.b.ins().band_imm_u(n, 0x8000_0000);
                let z = self.b.ins().icmp_imm_u(IntCC::Equal, z, 0);
                let z = self.b2i(z);
                let z = self.b.ins().ishl_imm_u(z, 30);
                let c = self.b.ins().ishl_imm_u(c, 29);
                let v = self.b.ins().ushr_imm_u(v, 31);
                let v = self.b.ins().ishl_imm_u(v, 28);
                let q = self.b.ins().ishl_imm_u(q, 27);
                let g = self.b.ins().ishl_imm_u(g, 16);
                let mut r = self.b.ins().bor_imm_u(n, 0x10);
                for x in [z, c, v, q, g] {
                    r = self.b.ins().bor(r, x);
                }
                self.set(rd, r);
            }
            Op::Msr { mask, sh } => {
                let (v, _) = self.operand(sh, false);
                if mask & 1 != 0 {
                    self.nzcv_from(v);
                    let q = self.b.ins().ushr_imm_u(v, 27);
                    let q = self.b.ins().band_imm_u(q, 1);
                    self.st(q, O_Q);
                }
                if mask & 2 != 0 {
                    let g = self.b.ins().ushr_imm_u(v, 16);
                    let g = self.b.ins().band_imm_u(g, 15);
                    self.set_var(GE, g);
                }
            }
            Op::MrcTls { rd, rw } => {
                let v = self.ld(I32, S + if rw { offset_of!(Regs, tls_rw) } else { offset_of!(Regs, tls_ro) } as i32);
                self.set(rd, v);
            }
            Op::McrTls { rd } => {
                let v = self.r(rd);
                self.st(v, S + offset_of!(Regs, tls_rw) as i32);
            }
            Op::Vfp { op: o, dbl, d, n, m, imm } => self.vfp(op, o, dbl, d, n, m, imm),
            Op::VmovImm { dbl, d, bits } => {
                if dbl {
                    let v = self.b.ins().f64const(f64::from_bits(bits));
                    self.set_d(d, v);
                } else {
                    let v = self.b.ins().f32const(f32::from_bits(bits as u32));
                    self.set_s(d, v);
                }
            }
            Op::VmovS { to_core, rt, s } => {
                if to_core {
                    let v = self.s(s);
                    let v = self.bits(v);
                    self.set(rt, v);
                } else {
                    let v = self.r(rt);
                    let v = self.fbits(v);
                    self.set_s(s, v);
                }
            }
            Op::Vmov2 { to_core, dbl, rt, rt2, m } => {
                if dbl {
                    if to_core {
                        let v = self.d64(m);
                        self.set_pair(rt, rt2, v);
                    } else {
                        let v = self.pair(rt, rt2);
                        self.set_d64(m, v);
                    }
                } else if to_core {
                    let (a, b) = (self.s(m), self.s(m + 1));
                    let (a, b) = (self.bits(a), self.bits(b));
                    self.set(rt, a);
                    self.set(rt2, b);
                } else {
                    let (a, b) = (self.r(rt), self.r(rt2));
                    let (a, b) = (self.fbits(a), self.fbits(b));
                    self.set_s(m, a);
                    self.set_s(m + 1, b);
                }
            }
            Op::VmovLane { to_core, u, size, rt, d, idx } => {
                let bits = 8i64 << size;
                let sh = bits * idx as i64;
                if to_core {
                    let v = self.d64(d);
                    let v = self.b.ins().ushr_imm_u(v, sh);
                    let v = self.b.ins().ireduce(I32, v);
                    let v = match (size, u) {
                        (0, true) => self.b.ins().band_imm_u(v, 255),
                        (1, true) => self.b.ins().band_imm_u(v, 0xFFFF),
                        (0, false) => {
                            let t = self.b.ins().ireduce(I8, v);
                            self.b.ins().sextend(I32, t)
                        }
                        (1, false) => {
                            let t = self.b.ins().ireduce(I16, v);
                            self.b.ins().sextend(I32, t)
                        }
                        _ => v,
                    };
                    self.set(rt, v);
                } else {
                    let mask = ((1u64 << bits) - 1) << sh;
                    let v = self.r(rt);
                    let v = self.b.ins().uextend(I64, v);
                    let v = self.b.ins().ishl_imm_u(v, sh);
                    let (k, nk) = (self.k64(mask), self.k64(!mask));
                    let v = self.b.ins().band(v, k);
                    let o = self.d64(d);
                    let o = self.b.ins().band(o, nk);
                    let v = self.b.ins().bor(o, v);
                    self.set_d64(d, v);
                }
            }
            Op::VdupR { q, size, rt, d } => {
                let v = self.r(rt);
                let x = self.splat(v, size);
                self.set_v(q, d, x);
            }
            Op::Vmrs { rt, reg } => {
                if reg != 1 {
                    let v = interp::vmrs(&Regs::new(), reg);
                    let v = self.k(v);
                    self.set(rt, v);
                    return;
                }
                let f = self.var(FN);
                if rt == 15 {
                    let k = self.fcmp;
                    self.nzcv_from(f);
                    if let Some((a, b)) = k {
                        self.last = Last::Fp(a, b);
                    }
                    self.fcmp = k;
                    return;
                }
                let s = self.ld(I32, O_FPSCR);
                let q = self.ld(I32, O_QC);
                let q = self.b.ins().icmp_imm_u(IntCC::NotEqual, q, 0);
                let q = self.b2i(q);
                let q = self.b.ins().ishl_imm_u(q, 27);
                let v = self.b.ins().bor(s, f);
                let v = self.b.ins().bor(v, q);
                self.set(rt, v);
            }
            Op::Vldr { load, dbl, d, rn, off, pc } => {
                let base = if rn == 15 { self.k(pc) } else { self.r(rn) };
                let a = if off != 0 { self.b.ins().iadd_imm_s(base, off as i64) } else { base };
                let n = if dbl { 8 } else { 4 };
                if !load {
                    self.note(a, n);
                }
                let p = self.addr(a, n);
                self.fmem(load, dbl, d, p, 0);
            }
            Op::Vldm { load, dbl, d, n, rn, inc, wb, words } => {
                let base = self.r(rn);
                let bytes = 4 * words as i64;
                let a = if inc { base } else { self.b.ins().iadd_imm_s(base, -bytes) };
                let eb = if dbl { 8 } else { 4 };
                if !load {
                    self.note(a, eb * n as u32);
                }
                let p = self.addr(a, eb * n as u32);
                for k in 0..n {
                    self.fmem(load, dbl, d + k, p, k as i32 * eb as i32);
                }
                if wb {
                    let m = if inc { self.b.ins().iadd_imm_s(base, bytes) } else { a };
                    self.set(rn, m);
                }
            }
            Op::Neon(n) => self.neon(op, &n),
            Op::NeonImm { k, q, d, imm } => {
                if k < 2 {
                    let v = self.vk64(imm);
                    self.set_v(q, d, v);
                } else {
                    let o = self.v(q, d);
                    let v = self.vk64(if k == 2 { imm } else { !imm });
                    let r = if k == 2 { self.b.ins().bor(o, v) } else { self.b.ins().band(o, v) };
                    self.set_v(q, d, r);
                }
            }
            Op::NeonLd(n) => self.neon_ls(op, &n),
            Op::B { .. } | Op::Bx { .. } | Op::Cbz { .. } | Op::Tb { .. } | Op::Svc(_) | Op::Bkpt(_) | Op::Udf | Op::Vmsr { .. } => unreachable!(),
        }
    }

    fn nzcv_from(&mut self, v: Value) {
        let z = self.b.ins().ushr_imm_u(v, 30);
        let z = self.b.ins().band_imm_u(z, 1);
        let z = self.b.ins().bxor_imm_u(z, 1);
        let c = self.b.ins().ushr_imm_u(v, 29);
        let c = self.b.ins().band_imm_u(c, 1);
        let o = self.b.ins().ishl_imm_u(v, 3);
        let n = self.b.ins().band_imm_u(v, 0x8000_0000);
        let o = self.b.ins().band_imm_u(o, 0x8000_0000);
        self.set_var(NF, n);
        self.set_var(ZF, z);
        self.set_var(CF, c);
        self.set_var(VF, o);
    }

    fn fmem(&mut self, load: bool, dbl: bool, d: u8, p: Value, off: i32) {
        match (load, dbl) {
            (true, false) => {
                let v = self.b.ins().load(F32, Self::mf(), p, off);
                self.set_s(d, v);
            }
            (true, true) => {
                let v = self.b.ins().load(F64, Self::mf(), p, off);
                self.set_d(d, v);
            }
            _ => {
                let v = self.f(dbl, d);
                self.b.ins().store(Self::mf(), v, p, off);
            }
        }
    }

    // --- VFP ---

    /// Bits d'un flottant, sur 64 bits.
    fn wide(&mut self, v: Value) -> Value {
        if self.b.func.dfg.value_type(v) == F64 {
            self.b.ins().bitcast(I64, MemFlagsData::new(), v)
        } else {
            let v = self.bits(v);
            self.b.ins().uextend(I64, v)
        }
    }
    fn unwide(&mut self, v: Value, dbl: bool) -> Value {
        if dbl {
            self.b.ins().bitcast(F64, MemFlagsData::new(), v)
        } else {
            let v = self.b.ins().ireduce(I32, v);
            self.fbits(v)
        }
    }
    /// Résultat de la routine logicielle.
    fn soft(&mut self, op: V, dbl: bool, d: Value, n: Value, m: Value, out_dbl: bool) -> Value {
        let (d, n, m) = (self.wide(d), self.wide(n), self.wide(m));
        let o = self.k(op as u32 | (dbl as u32) << 8);
        let c = self.ctx;
        let r = self.call(H_VFP, &[c, o, d, n, m]).unwrap();
        self.unwide(r, out_dbl)
    }
    /// `r` calculé par l'appareil ; refait par la routine s'il est NaN.
    fn nan_fix(&mut self, r: Value, op: V, dbl: bool, d: Value, n: Value, m: Value, out_dbl: bool) -> Value {
        let bad = self.b.ins().fcmp(FloatCC::Unordered, r, r);
        let (slow, done) = (self.b.create_block(), self.b.create_block());
        self.b.append_block_param(done, if out_dbl { F64 } else { F32 });
        self.b.set_cold_block(slow);
        self.b.ins().brif(bad, slow, &[], done, &[BlockArg::Value(r)]);
        self.b.switch_to_block(slow);
        let x = self.soft(op, dbl, d, n, m, out_dbl);
        self.b.ins().jump(done, &[BlockArg::Value(x)]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn vfp(&mut self, full: &Op, op: V, dbl: bool, d: u8, n: u8, m: u8, imm: u16) {
        match op {
            V::Mov => {
                let v = self.f(dbl, m);
                return self.set_f(dbl, d, v);
            }
            V::Abs => {
                let v = self.f(dbl, m);
                let r = self.b.ins().fabs(v);
                return self.set_f(dbl, d, r);
            }
            V::Neg => {
                let v = self.f(dbl, m);
                let r = self.b.ins().fneg(v);
                return self.set_f(dbl, d, r);
            }
            V::FromHalf | V::ToHalf => return self.by_helper(full, H_VFPX, pack_vfp(op, dbl, d, n, m, imm), None),
            _ => {}
        }
        if self.mode.soft {
            return match op {
                V::Cmp | V::CmpE | V::CmpZ | V::CmpZE | V::CvtDs | V::FromInt | V::ToInt | V::FromFix | V::ToFix => self.by_helper(full, H_VFPX, pack_vfp(op, dbl, d, n, m, imm), None),
                _ => {
                    let dv = self.f(dbl, if matches!(op, V::Mla | V::Mls | V::Nmla | V::Nmls) { d } else { m });
                    let nv = if op == V::Sqrt { dv } else { self.f(dbl, n) };
                    let mv = self.f(dbl, m);
                    let r = self.soft(op, dbl, dv, nv, mv, dbl);
                    self.set_f(dbl, d, r);
                }
            };
        }
        match op {
            V::Cmp | V::CmpE | V::CmpZ | V::CmpZE => {
                let a = self.f(dbl, d);
                let b = if matches!(op, V::Cmp | V::CmpE) {
                    self.f(dbl, m)
                } else if dbl {
                    self.b.ins().f64const(0.0)
                } else {
                    self.b.ins().f32const(0.0)
                };
                let lt = self.b.ins().fcmp(FloatCC::LessThan, a, b);
                let eq = self.b.ins().fcmp(FloatCC::Equal, a, b);
                let gt = self.b.ins().fcmp(FloatCC::GreaterThan, a, b);
                let (kl, ke, kg, ku) = (self.k(8 << 28), self.k(6 << 28), self.k(2 << 28), self.k(3 << 28));
                let r = self.b.ins().select(gt, kg, ku);
                let r = self.b.ins().select(eq, ke, r);
                let r = self.b.ins().select(lt, kl, r);
                self.set_var(FN, r);
                self.fcmp = Some((a, b));
            }
            V::CvtDs => {
                let v = self.f(dbl, m);
                let r = if dbl { self.b.ins().fdemote(F32, v) } else { self.b.ins().fpromote(F64, v) };
                let r = self.nan_fix(r, op, dbl, v, v, v, !dbl);
                self.set_f(!dbl, d, r);
            }
            V::FromInt => {
                let v = self.s(m);
                let v = self.bits(v);
                let t = if dbl { F64 } else { F32 };
                let r = if imm & 1 != 0 { self.b.ins().fcvt_from_sint(t, v) } else { self.b.ins().fcvt_from_uint(t, v) };
                self.set_f(dbl, d, r);
            }
            V::ToInt => {
                let v = self.f(dbl, m);
                let v = if imm & 2 == 0 { self.b.ins().nearest(v) } else { v };
                let r = if imm & 1 != 0 { self.b.ins().fcvt_to_sint_sat(I32, v) } else { self.b.ins().fcvt_to_uint_sat(I32, v) };
                let r = self.fbits(r);
                self.set_s(d, r);
            }
            V::FromFix => {
                let v = if dbl {
                    let v = self.d64(d);
                    self.b.ins().ireduce(I32, v)
                } else {
                    let v = self.s(d);
                    self.bits(v)
                };
                let u = imm & 0x200 != 0;
                let v = if imm & 0x100 != 0 {
                    v
                } else {
                    let h = self.b.ins().ireduce(I16, v);
                    if u { self.b.ins().uextend(I32, h) } else { self.b.ins().sextend(I32, h) }
                };
                let t = if dbl { F64 } else { F32 };
                let r = if u { self.b.ins().fcvt_from_uint(t, v) } else { self.b.ins().fcvt_from_sint(t, v) };
                let s = 0.5f64.powi(imm as i32 & 0xFF);
                let k = if dbl { self.b.ins().f64const(s) } else { self.b.ins().f32const(s as f32) };
                let r = self.b.ins().fmul(r, k);
                self.set_f(dbl, d, r);
            }
            V::ToFix => {
                let v = self.f(dbl, d);
                let s = 2f64.powi(imm as i32 & 0xFF);
                let k = if dbl { self.b.ins().f64const(s) } else { self.b.ins().f32const(s as f32) };
                let v = self.b.ins().fmul(v, k);
                let u = imm & 0x200 != 0;
                let mut r = if u { self.b.ins().fcvt_to_uint_sat(I32, v) } else { self.b.ins().fcvt_to_sint_sat(I32, v) };
                if imm & 0x100 == 0 {
                    if u {
                        let m = self.k(0xFFFF);
                        r = self.b.ins().umin(r, m);
                    } else {
                        let (h, l) = (self.k(32767), self.k(-32768i32 as u32));
                        r = self.b.ins().smin(r, h);
                        r = self.b.ins().smax(r, l);
                    }
                }
                if dbl {
                    let w = if u { self.b.ins().uextend(I64, r) } else { self.b.ins().sextend(I64, r) };
                    self.set_d64(d, w);
                } else {
                    let r = self.fbits(r);
                    self.set_s(d, r);
                }
            }
            V::Sqrt => {
                let v = self.f(dbl, m);
                let r = self.b.ins().sqrt(v);
                let r = self.nan_fix(r, op, dbl, v, v, v, dbl);
                self.set_f(dbl, d, r);
            }
            _ => {
                let (a, b) = (self.f(dbl, n), self.f(dbl, m));
                let mut dv = a;
                let r = match op {
                    V::Add => self.b.ins().fadd(a, b),
                    V::Sub => self.b.ins().fsub(a, b),
                    V::Mul => self.b.ins().fmul(a, b),
                    V::Nmul => {
                        let p = self.b.ins().fmul(a, b);
                        self.b.ins().fneg(p)
                    }
                    V::Div => self.b.ins().fdiv(a, b),
                    _ => {
                        dv = self.f(dbl, d);
                        let p = self.b.ins().fmul(a, b);
                        match op {
                            V::Mla => self.b.ins().fadd(dv, p),
                            V::Mls => self.b.ins().fsub(dv, p),
                            V::Nmls => self.b.ins().fsub(p, dv),
                            _ => {
                                let nd = self.b.ins().fneg(dv);
                                self.b.ins().fsub(nd, p)
                            }
                        }
                    }
                };
                let r = self.nan_fix(r, op, dbl, dv, a, b, dbl);
                self.set_f(dbl, d, r);
            }
        }
    }

    // --- NEON ---

    fn vt(sz: u8) -> Type {
        [I8X16, I16X8, I32X4, I64X2][sz as usize]
    }
    fn vk64(&mut self, v: u64) -> Value {
        let mut b = [0u8; 16];
        b[..8].copy_from_slice(&v.to_le_bytes());
        b[8..].copy_from_slice(&v.to_le_bytes());
        let c = self.b.func.dfg.constants.insert(ConstantData::from(&b[..]));
        self.b.ins().vconst(I8X16, c)
    }
    fn vk32(&mut self, v: u32) -> Value {
        let x = self.vk64(v as u64 | (v as u64) << 32);
        self.cast(I32X4, x)
    }
    /// Constante répétée sur des voies de 8 << sz bits.
    fn vk(&mut self, sz: u8, v: u64) -> Value {
        let mut w = v & if sz == 3 { u64::MAX } else { (1u64 << (8 << sz)) - 1 };
        let mut n = 8u32 << sz;
        while n < 64 {
            w |= w << n;
            n *= 2;
        }
        let x = self.vk64(w);
        self.cast(Self::vt(sz), x)
    }
    fn splat(&mut self, v: Value, sz: u8) -> Value {
        let x = match sz {
            0 => self.b.ins().ireduce(I8, v),
            1 => self.b.ins().ireduce(I16, v),
            _ => v,
        };
        let s = self.b.ins().splat(Self::vt(sz), x);
        self.cast(I8X16, s)
    }
    fn shuffle(&mut self, a: Value, b: Value, m: [u8; 16]) -> Value {
        let (a, b) = (self.cast(I8X16, a), self.cast(I8X16, b));
        let imm = self.b.func.dfg.immediates.push(ConstantData::from(&m[..]));
        self.b.ins().shuffle(a, b, imm)
    }
    fn set_qc(&mut self, a: Value, b: Value) {
        let (a, b) = (self.cast(I8X16, a), self.cast(I8X16, b));
        let x = self.b.ins().bxor(a, b);
        // Moitié haute sans importance : comparée aussi, les deux opérandes y sont égaux.
        let c = self.b.ins().vany_true(x);
        let c = self.b2i(c);
        let o = self.ld(I32, O_QC);
        let o = self.b.ins().bor(o, c);
        self.st(o, O_QC);
    }
    /// Dénormalisés mis à zéro.
    fn fin(&mut self, v: Value) -> Value {
        let v = self.cast(F32X4, v);
        if self.clean.contains(&v) {
            return v;
        }
        let i = self.cast(I32X4, v);
        let em = self.vk32(0x7F80_0000);
        let e = self.b.ins().band(i, em);
        let z = self.vk32(0);
        let tiny = self.b.ins().icmp(IntCC::Equal, e, z);
        let mm = self.vk32(0x7FFF_FFFF);
        let m = self.b.ins().band(tiny, mm);
        let r = self.b.ins().band_not(i, m);
        let r = self.cast(F32X4, r);
        self.clean.insert(r);
        r
    }
    /// Résultat : dénormalisés à zéro, NaN par défaut.
    fn fout(&mut self, v: Value) -> Value {
        let f = self.fin(v);
        let n = self.b.ins().fcmp(FloatCC::Unordered, f, f);
        let n = self.cast(I32X4, n);
        let q = self.vk32(0x7FC0_0000);
        let i = self.cast(I32X4, f);
        let r = self.b.ins().bitselect(n, q, i);
        let r = self.cast(F32X4, r);
        self.clean.insert(r);
        r
    }
    /// Une voie du produit tombe-t-elle juste sur le plus petit normalisé ? (minuscule avant arrondi ?)
    fn edge(&mut self, p: Value) -> Value {
        let i = self.cast(I32X4, p);
        let m = self.vk32(0x7FFF_FFFF);
        let i = self.b.ins().band(i, m);
        let k = self.vk32(0x0080_0000);
        let c = self.b.ins().icmp(IntCC::Equal, i, k);
        self.b.ins().vany_true(c)
    }
    /// Ne garde que la moitié basse pour les tests d'un D.
    fn low(&mut self, q: bool, v: Value) -> Value {
        if q {
            return v;
        }
        let t = self.b.func.dfg.value_type(v);
        let x = self.cast(I64X2, v);
        let l = self.b.ins().extractlane(x, 0);
        let s = self.b.ins().scalar_to_vector(I64X2, l);
        self.cast(t, s)
    }

    fn neon_helper(&mut self, op: &Op, n: &Nn) {
        self.by_helper(op, H_NEON, pack_neon(n), None);
    }

    /// Opérations flottantes.
    fn neon_float(&mut self, full: &Op, n: &Nn) -> bool {
        let q = n.q;
        macro_rules! m {
            () => {{
                let v = self.v(q && !n.scalar, n.m);
                if n.scalar {
                    let v = self.cast(I32X4, v);
                    let x = self.b.ins().extractlane(v, n.imm);
                    self.b.ins().splat(I32X4, x)
                } else {
                    v
                }
            }};
        }
        match n.op {
            N::FAdd | N::FSub | N::FAbd => {
                let a = self.v(q, n.n);
                let b = m!();
                let (a, b) = (self.fin(a), self.fin(b));
                let r = if n.op == N::FAdd { self.b.ins().fadd(a, b) } else { self.b.ins().fsub(a, b) };
                let mut r = self.fout(r);
                if n.op == N::FAbd {
                    r = self.b.ins().fabs(r);
                    self.clean.insert(r);
                }
                self.put_f(q, n.d, r);
            }
            N::FMul | N::FMla | N::FMls | N::FRecps | N::FRsqrts => {
                let a = self.v(q, n.n);
                let b = m!();
                let (a, b) = (self.low(q, a), self.low(q, b));
                let (a, b) = (self.fin(a), self.fin(b));
                let p = self.b.ins().fmul(a, b);
                let edge = self.edge(p);
                let (slow, fast, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
                self.b.set_cold_block(slow);
                let dirty = self.dirty;
                let clean = self.clean.clone();
                self.b.ins().brif(edge, slow, &[], fast, &[]);
                self.b.switch_to_block(slow);
                self.neon_helper(full, n);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(fast);
                self.dirty |= dirty;
                self.clean = clean.clone();
                let pf = self.fout(p);
                let r = match n.op {
                    N::FMul => pf,
                    N::FMla | N::FMls => {
                        let d = self.v(q, n.d);
                        let d = self.fin(d);
                        let s = if n.op == N::FMla { self.b.ins().fadd(d, pf) } else { self.b.ins().fsub(d, pf) };
                        self.fout(s)
                    }
                    _ => {
                        let k = self.vk32(if n.op == N::FRecps { 0x4000_0000 } else { 0x4040_0000 });
                        let k = self.cast(F32X4, k);
                        let s = self.b.ins().fsub(k, pf);
                        let mut r = self.fout(s);
                        if n.op == N::FRsqrts {
                            let h = self.vk32(0x3F00_0000);
                            let h = self.cast(F32X4, h);
                            r = self.b.ins().fmul(r, h);
                            r = self.fout(r);
                        }
                        // Infini × zéro : produit NaN sans opérande NaN.
                        let ord = self.b.ins().fcmp(FloatCC::Ordered, a, b);
                        let bad = self.b.ins().fcmp(FloatCC::Unordered, p, p);
                        let (ord, bad) = (self.cast(I32X4, ord), self.cast(I32X4, bad));
                        let sp = self.b.ins().band(ord, bad);
                        let v = self.vk32(if n.op == N::FRecps { 0x4000_0000 } else { 0x3FC0_0000 });
                        let i = self.cast(I32X4, r);
                        let r = self.b.ins().bitselect(sp, v, i);
                        self.cast(F32X4, r)
                    }
                };
                self.put_f(q, n.d, r);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(done);
                self.clean = clean;
            }
            N::FMax | N::FMin => {
                let a = self.v(q, n.n);
                let b = m!();
                let (a, b) = (self.fin(a), self.fin(b));
                let r = if n.op == N::FMax { self.b.ins().fmax(a, b) } else { self.b.ins().fmin(a, b) };
                let r = self.fout(r);
                self.put_f(q, n.d, r);
            }
            N::FCeq | N::FCge | N::FCgt | N::FAcge | N::FAcgt => {
                let a = self.v(q, n.n);
                let b = m!();
                let (mut a, mut b) = (self.fin(a), self.fin(b));
                if matches!(n.op, N::FAcge | N::FAcgt) {
                    a = self.b.ins().fabs(a);
                    b = self.b.ins().fabs(b);
                }
                let cc = match n.op {
                    N::FCeq => FloatCC::Equal,
                    N::FCge | N::FAcge => FloatCC::GreaterThanOrEqual,
                    _ => FloatCC::GreaterThan,
                };
                let r = self.b.ins().fcmp(cc, a, b);
                self.set_v(q, n.d, r);
            }
            N::FCgt0 | N::FCge0 | N::FCeq0 | N::FCle0 | N::FClt0 => {
                let a = self.v(q, n.m);
                let a = self.fin(a);
                let z = self.vk32(0);
                let z = self.cast(F32X4, z);
                let cc = match n.op {
                    N::FCgt0 => FloatCC::GreaterThan,
                    N::FCge0 => FloatCC::GreaterThanOrEqual,
                    N::FCeq0 => FloatCC::Equal,
                    N::FCle0 => FloatCC::LessThanOrEqual,
                    _ => FloatCC::LessThan,
                };
                let r = self.b.ins().fcmp(cc, a, z);
                self.set_v(q, n.d, r);
            }
            N::FAbs | N::FNeg => {
                let a = self.v(q, n.m);
                let a = self.cast(I32X4, a);
                let k = self.vk32(if n.op == N::FAbs { 0x7FFF_FFFF } else { 0x8000_0000 });
                let r = if n.op == N::FAbs { self.b.ins().band(a, k) } else { self.b.ins().bxor(a, k) };
                self.set_v(q, n.d, r);
            }
            N::CvtSf | N::CvtUf | N::FixToF => {
                let a = self.v(q, n.m);
                let a = self.cast(I32X4, a);
                let u = n.op == N::CvtUf || (n.op == N::FixToF && n.u);
                let mut r = if u { self.b.ins().fcvt_from_uint(F32X4, a) } else { self.b.ins().fcvt_from_sint(F32X4, a) };
                if n.op == N::FixToF {
                    let k = self.vk32(0.5f32.powi(n.imm as i32).to_bits());
                    let k = self.cast(F32X4, k);
                    r = self.b.ins().fmul(r, k);
                }
                self.clean.insert(r);
                self.put_f(q, n.d, r);
            }
            N::CvtFs | N::CvtFu | N::FToFix => {
                let a = self.v(q, n.m);
                // Dénormalisés nuls d'abord : multipliés par 2^n, ils compteraient.
                let mut a = self.fin(a);
                if n.op == N::FToFix {
                    let k = self.vk32(2f32.powi(n.imm as i32).to_bits());
                    let k = self.cast(F32X4, k);
                    a = self.b.ins().fmul(a, k);
                }
                let u = n.op == N::CvtFu || (n.op == N::FToFix && n.u);
                let r = if u { self.b.ins().fcvt_to_uint_sat(I32X4, a) } else { self.b.ins().fcvt_to_sint_sat(I32X4, a) };
                self.set_v(q, n.d, r);
            }
            N::FPadd | N::FPmax | N::FPmin => {
                let (a, b) = (self.v(false, n.n), self.v(false, n.m));
                let x = self.shuffle(a, b, [0, 1, 2, 3, 16, 17, 18, 19, 0, 1, 2, 3, 16, 17, 18, 19]);
                let y = self.shuffle(a, b, [4, 5, 6, 7, 20, 21, 22, 23, 4, 5, 6, 7, 20, 21, 22, 23]);
                let (x, y) = (self.fin(x), self.fin(y));
                let r = match n.op {
                    N::FPadd => self.b.ins().fadd(x, y),
                    N::FPmax => self.b.ins().fmax(x, y),
                    _ => self.b.ins().fmin(x, y),
                };
                let r = self.fout(r);
                self.set_v(false, n.d, r);
            }
            _ => return false,
        }
        true
    }
    /// Résultat flottant sans dénormalisé.
    fn put_f(&mut self, q: bool, d: u8, r: Value) {
        self.set_v(q, d, r);
    }

    fn neon(&mut self, full: &Op, n: &Nn) {
        if self.neon_float(full, n) {
            return;
        }
        let q = n.q;
        let sz = n.size;
        let t = Self::vt(sz);
        let bits = 8i64 << sz;
        macro_rules! get {
            ($q:expr, $i:expr, $t:expr) => {{
                let v = self.v($q, $i);
                self.cast($t, v)
            }};
        }
        macro_rules! m {
            ($t:expr) => {{
                if n.scalar {
                    let v = self.v(false, n.m);
                    let v = self.cast(t, v);
                    let x = self.b.ins().extractlane(v, n.imm);
                    self.b.ins().splat(t, x)
                } else {
                    get!(q, n.m, $t)
                }
            }};
        }
        let small = sz < 3;
        match n.op {
            N::And | N::Bic | N::Orr | N::Orn | N::Eor | N::Bsl | N::Bit | N::Bif => {
                let (a, b) = (self.v(q, n.n), self.v(q, n.m));
                let r = match n.op {
                    N::And => self.b.ins().band(a, b),
                    N::Bic => self.b.ins().band_not(a, b),
                    N::Orr => {
                        if n.n == n.m {
                            a
                        } else {
                            self.b.ins().bor(a, b)
                        }
                    }
                    N::Orn => {
                        let x = self.b.ins().bnot(b);
                        self.b.ins().bor(a, x)
                    }
                    N::Eor => self.b.ins().bxor(a, b),
                    N::Bsl => {
                        let d = self.v(q, n.d);
                        self.b.ins().bitselect(d, a, b)
                    }
                    N::Bit => {
                        let d = self.v(q, n.d);
                        self.b.ins().bitselect(b, a, d)
                    }
                    _ => {
                        let d = self.v(q, n.d);
                        self.b.ins().bitselect(b, d, a)
                    }
                };
                self.set_v(q, n.d, r);
            }
            N::Add | N::Sub => {
                let (a, b) = (get!(q, n.n, t), m!(t));
                let r = if n.op == N::Add { self.b.ins().iadd(a, b) } else { self.b.ins().isub(a, b) };
                self.set_v(q, n.d, r);
            }
            N::Mul | N::Mla | N::Mls if sz == 1 || sz == 2 => {
                let (a, b) = (get!(q, n.n, t), m!(t));
                let p = self.b.ins().imul(a, b);
                let r = match n.op {
                    N::Mul => p,
                    N::Mla => {
                        let d = get!(q, n.d, t);
                        self.b.ins().iadd(d, p)
                    }
                    _ => {
                        let d = get!(q, n.d, t);
                        self.b.ins().isub(d, p)
                    }
                };
                self.set_v(q, n.d, r);
            }
            N::Max | N::Min | N::Abd | N::Aba if small => {
                let (a, b) = (get!(q, n.n, t), m!(t));
                let (mx, mn) = if n.u { (self.b.ins().umax(a, b), self.b.ins().umin(a, b)) } else { (self.b.ins().smax(a, b), self.b.ins().smin(a, b)) };
                let r = match n.op {
                    N::Max => mx,
                    N::Min => mn,
                    _ => {
                        let r = self.b.ins().isub(mx, mn);
                        if n.op == N::Aba {
                            let d = get!(q, n.d, t);
                            self.b.ins().iadd(d, r)
                        } else {
                            r
                        }
                    }
                };
                self.set_v(q, n.d, r);
            }
            N::Ceq | N::Cgt | N::Cge | N::Tst if small => {
                let (a, b) = (get!(q, n.n, t), m!(t));
                let r = match (n.op, n.u) {
                    (N::Ceq, _) => self.b.ins().icmp(IntCC::Equal, a, b),
                    (N::Cgt, true) => self.b.ins().icmp(IntCC::UnsignedGreaterThan, a, b),
                    (N::Cgt, false) => self.b.ins().icmp(IntCC::SignedGreaterThan, a, b),
                    (N::Cge, true) => self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b),
                    (N::Cge, false) => self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                    _ => {
                        let x = self.b.ins().band(a, b);
                        let z = self.vk(sz, 0);
                        let e = self.b.ins().icmp(IntCC::Equal, x, z);
                        self.b.ins().bnot(e)
                    }
                };
                self.set_v(q, n.d, r);
            }
            N::Rhadd if n.u && sz < 2 => {
                let (a, b) = (get!(q, n.n, t), m!(t));
                let r = self.b.ins().avg_round(a, b);
                self.set_v(q, n.d, r);
            }
            N::Qadd | N::Qsub if sz < 2 => {
                let (a, b) = (self.v(q, n.n), self.v(q, n.m));
                let (a, b) = (self.low(q, a), self.low(q, b));
                let (a, b) = (self.cast(t, a), self.cast(t, b));
                let (r, w) = match (n.op, n.u) {
                    (N::Qadd, true) => (self.b.ins().uadd_sat(a, b), self.b.ins().iadd(a, b)),
                    (N::Qadd, false) => (self.b.ins().sadd_sat(a, b), self.b.ins().iadd(a, b)),
                    (_, true) => (self.b.ins().usub_sat(a, b), self.b.ins().isub(a, b)),
                    _ => (self.b.ins().ssub_sat(a, b), self.b.ins().isub(a, b)),
                };
                self.set_qc(r, w);
                self.set_v(q, n.d, r);
            }
            N::Padd if small => {
                let (a, b) = (self.v(false, n.n), self.v(false, n.m));
                let (mut e, mut o) = ([0u8; 16], [0u8; 16]);
                let w = 1usize << sz;
                for i in 0..16 {
                    let lane = i / w % (8 / w);
                    let (src, l) = if lane < 4 / w { (0, lane) } else { (16, lane - 4 / w) };
                    e[i] = (src + 2 * l * w + i % w) as u8;
                    o[i] = (src + (2 * l + 1) * w + i % w) as u8;
                }
                let (x, y) = (self.shuffle(a, b, e), self.shuffle(a, b, o));
                let (x, y) = (self.cast(t, x), self.cast(t, y));
                let r = self.b.ins().iadd(x, y);
                self.set_v(false, n.d, r);
            }
            // Longues.
            N::Addl | N::Subl | N::Addw | N::Subw | N::Abdl | N::Abal | N::Mull | N::Mlal | N::Mlsl if small => {
                let w = Self::vt(sz + 1);
                let wide = matches!(n.op, N::Addw | N::Subw);
                let b = if n.scalar { m!(t) } else { get!(false, n.m, t) };
                let a = if wide { get!(true, n.n, w) } else { get!(false, n.n, t) };
                let r = if matches!(n.op, N::Abdl | N::Abal) {
                    let (mx, mn) = if n.u { (self.b.ins().umax(a, b), self.b.ins().umin(a, b)) } else { (self.b.ins().smax(a, b), self.b.ins().smin(a, b)) };
                    let d = self.b.ins().isub(mx, mn);
                    self.b.ins().uwiden_low(d)
                } else {
                    let ext = |e: &mut Self, v: Value| if n.u { e.b.ins().uwiden_low(v) } else { e.b.ins().swiden_low(v) };
                    let bw = ext(self, b);
                    let aw = if wide { a } else { ext(self, a) };
                    match n.op {
                        N::Addl | N::Addw => self.b.ins().iadd(aw, bw),
                        N::Subl | N::Subw => self.b.ins().isub(aw, bw),
                        _ => self.b.ins().imul(aw, bw),
                    }
                };
                let r = match n.op {
                    N::Abal | N::Mlal => {
                        let d = get!(true, n.d, w);
                        self.b.ins().iadd(d, r)
                    }
                    N::Mlsl => {
                        let d = get!(true, n.d, w);
                        self.b.ins().isub(d, r)
                    }
                    _ => r,
                };
                self.set_v(true, n.d, r);
            }
            N::Addhn | N::Subhn | N::Raddhn | N::Rsubhn => {
                let w = Self::vt(sz + 1);
                let (a, b) = (get!(true, n.n, w), get!(true, n.m, w));
                let mut r = if matches!(n.op, N::Addhn | N::Raddhn) { self.b.ins().iadd(a, b) } else { self.b.ins().isub(a, b) };
                if matches!(n.op, N::Raddhn | N::Rsubhn) {
                    let k = self.vk(sz + 1, 1 << (bits - 1));
                    r = self.b.ins().iadd(r, k);
                }
                let v = self.narrow(r, sz, true);
                self.set_v(false, n.d, v);
            }
            N::Movn => {
                let v = self.v(true, n.m);
                let r = self.narrow(v, sz, false);
                self.set_v(false, n.d, r);
            }
            N::Shrn | N::Rshrn => {
                let w = Self::vt(sz + 1);
                let mut v = get!(true, n.m, w);
                if n.op == N::Rshrn {
                    let k = self.vk(sz + 1, 1 << (n.imm - 1));
                    v = self.b.ins().iadd(v, k);
                }
                let v = self.b.ins().ushr_imm_u(v, n.imm as i64);
                let r = self.narrow(v, sz, false);
                self.set_v(false, n.d, r);
            }
            N::Shll | N::ShllMax => {
                let v = get!(false, n.m, t);
                let w = if n.u { self.b.ins().uwiden_low(v) } else { self.b.ins().swiden_low(v) };
                let r = if n.imm != 0 { self.b.ins().ishl_imm_u(w, n.imm as i64) } else { w };
                self.set_v(true, n.d, r);
            }
            N::Shr | N::Sra | N::Rshr | N::Rsra => {
                let v = get!(q, n.m, t);
                let s = n.imm as i64;
                let shr = |e: &mut Self, v: Value, s: i64| if n.u { e.b.ins().ushr_imm_u(v, s) } else { e.b.ins().sshr_imm_u(v, s) };
                let full_shift = s == bits;
                let mut r = match (full_shift, n.u) {
                    (true, true) => self.vk(sz, 0),
                    (true, false) => shr(self, v, bits - 1),
                    _ => shr(self, v, s),
                };
                if matches!(n.op, N::Rshr | N::Rsra) {
                    // Bit d'arrondi : le dernier sorti.
                    let l = self.b.ins().ushr_imm_u(v, s - 1);
                    let one = self.vk(sz, 1);
                    let l = self.b.ins().band(l, one);
                    r = self.b.ins().iadd(r, l);
                }
                if matches!(n.op, N::Sra | N::Rsra) {
                    let d = get!(q, n.d, t);
                    r = self.b.ins().iadd(d, r);
                }
                self.set_v(q, n.d, r);
            }
            N::Shl => {
                let v = get!(q, n.m, t);
                let r = self.b.ins().ishl_imm_u(v, n.imm as i64);
                self.set_v(q, n.d, r);
            }
            N::Sli | N::Sri => {
                let v = get!(q, n.m, t);
                let d = get!(q, n.d, t);
                let s = n.imm as i64;
                let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let (r, keep) = if n.op == N::Sli {
                    (self.b.ins().ishl_imm_u(v, s), (1u64 << s) - 1)
                } else if s == bits {
                    (self.vk(sz, 0), mask)
                } else {
                    (self.b.ins().ushr_imm_u(v, s), mask & !(mask >> s))
                };
                let k = self.vk(sz, keep);
                let d = self.b.ins().band(d, k);
                let r = self.b.ins().bor(d, r);
                self.set_v(q, n.d, r);
            }
            N::Rev64 | N::Rev32 | N::Rev16 => {
                let v = self.v(q, n.m);
                let group = match n.op {
                    N::Rev64 => 8usize,
                    N::Rev32 => 4,
                    _ => 2,
                };
                let w = 1usize << sz;
                let m = std::array::from_fn(|i| (((i / w) ^ (group / w - 1)) * w + i % w) as u8);
                let r = self.shuffle(v, v, m);
                self.set_v(q, n.d, r);
            }
            N::Mvn => {
                let v = self.v(q, n.m);
                let r = self.b.ins().bnot(v);
                self.set_v(q, n.d, r);
            }
            N::Cgt0 | N::Cge0 | N::Ceq0 | N::Cle0 | N::Clt0 if small => {
                let v = get!(q, n.m, t);
                let z = self.vk(sz, 0);
                let cc = match n.op {
                    N::Cgt0 => IntCC::SignedGreaterThan,
                    N::Cge0 => IntCC::SignedGreaterThanOrEqual,
                    N::Ceq0 => IntCC::Equal,
                    N::Cle0 => IntCC::SignedLessThanOrEqual,
                    _ => IntCC::SignedLessThan,
                };
                let r = self.b.ins().icmp(cc, v, z);
                self.set_v(q, n.d, r);
            }
            N::Abs | N::Neg if small => {
                let v = get!(q, n.m, t);
                let r = if n.op == N::Abs { self.b.ins().iabs(v) } else { self.b.ins().ineg(v) };
                self.set_v(q, n.d, r);
            }
            N::Swp => {
                let (a, b) = (self.v(q, n.d), self.v(q, n.m));
                self.set_v(q, n.d, b);
                self.set_v(q, n.m, a);
            }
            N::Trn | N::Uzp | N::Zip => {
                let (a, b) = (self.v(q, n.d), self.v(q, n.m));
                let w = 1usize << sz;
                let lanes = (if q { 16 } else { 8 }) / w;
                // Voie k de la suite (a, b).
                let mk = |f: &dyn Fn(usize) -> usize| -> [u8; 16] {
                    std::array::from_fn(|i| {
                        let l = f(i / w % lanes);
                        let byte = if l < lanes { l * w } else { 16 + (l - lanes) * w };
                        (byte + i % w) as u8
                    })
                };
                let (x, y) = match n.op {
                    N::Trn => (mk(&|i| if i & 1 == 0 { i } else { i - 1 + lanes }), mk(&|i| if i & 1 == 0 { i + 1 } else { i + lanes })),
                    N::Uzp => (mk(&|i| 2 * i), mk(&|i| 2 * i + 1)),
                    _ => (mk(&|i| i / 2 + if i & 1 != 0 { lanes } else { 0 }), mk(&|i| (i + lanes) / 2 + if i & 1 != 0 { lanes } else { 0 })),
                };
                let (r, s) = (self.shuffle(a, b, x), self.shuffle(a, b, y));
                self.set_v(q, n.d, r);
                self.set_v(q, n.m, s);
            }
            N::Ext => {
                let (a, b) = (self.v(q, n.n), self.v(q, n.m));
                let w = if q { 16 } else { 8 };
                let m = std::array::from_fn(|i| {
                    let k = i % w + n.imm as usize;
                    (if k < w { k } else { 16 + k - w }) as u8
                });
                let r = self.shuffle(a, b, m);
                self.set_v(q, n.d, r);
            }
            N::DupS => {
                let v = get!(false, n.m, t);
                let x = self.b.ins().extractlane(v, n.imm);
                let r = self.b.ins().splat(t, x);
                self.set_v(q, n.d, r);
            }
            _ => self.neon_helper(full, n),
        }
    }
    /// Moitié basse (ou haute) de chaque voie large, dans la moitié basse du résultat.
    fn narrow(&mut self, v: Value, sz: u8, high: bool) -> Value {
        let w = 1usize << sz;
        let m = std::array::from_fn(|i| ((i / w % (8 / w)) * 2 * w + i % w + if high { w } else { 0 }) as u8);
        self.shuffle(v, v, m)
    }

    fn neon_ls(&mut self, full: &Op, n: &Nl) {
        let a = self.r(n.rn);
        let bytes = n.bytes();
        if n.kind == 0 && n.n == 1 {
            if !n.load {
                self.note(a, bytes);
            }
            let p = self.addr(a, bytes);
            let mut k = 0;
            while k < n.regs {
                let d = n.d + k;
                let q = d & 1 == 0 && k + 1 < n.regs && self.class[d as usize / 2] == 2;
                let off = 8 * k as i32;
                if q {
                    if n.load {
                        let v = self.b.ins().load(I8X16, Self::mf().with_endianness(Endianness::Little), p, off);
                        self.set_var(VQ + d as usize / 2, v);
                    } else {
                        let v = self.var(VQ + d as usize / 2);
                        self.b.ins().store(Self::mf().with_endianness(Endianness::Little), v, p, off);
                    }
                    k += 2;
                } else {
                    if n.load {
                        let v = self.b.ins().load(I64, Self::mf(), p, off);
                        self.set_d64(d, v);
                    } else {
                        let v = self.d64(d);
                        self.b.ins().store(Self::mf(), v, p, off);
                    }
                    k += 1;
                }
            }
        } else if n.n == 1 && n.kind != 0 {
            if !n.load {
                self.note(a, bytes);
            }
            let p = self.addr(a, bytes);
            let f = Self::mf();
            if n.load {
                let v = match n.size {
                    0 => self.b.ins().uload8(I32, f, p, 0),
                    1 => self.b.ins().uload16(I32, f, p, 0),
                    _ => self.b.ins().load(I32, f, p, 0),
                };
                if n.kind == 2 {
                    let x = self.splat(v, n.size);
                    for r in 0..n.regs {
                        self.set_v(false, n.d + r, x);
                    }
                } else {
                    self.set_lane(n.size, n.d, n.idx, v);
                }
            } else {
                let x = self.d64(n.d);
                let x = self.b.ins().ushr_imm_u(x, (8i64 << n.size) * n.idx as i64);
                let v = self.b.ins().ireduce(I32, x);
                match n.size {
                    0 => self.b.ins().istore8(f, v, p, 0),
                    1 => self.b.ins().istore16(f, v, p, 0),
                    _ => self.b.ins().store(f, v, p, 0),
                };
            }
        } else if n.kind == 0 && n.n == 2 && n.regs == 2 && n.d & 1 == 0 && n.size < 3 {
            // Deux quadruples mots entrelacés.
            let w = 1usize << n.size;
            if !n.load {
                self.note(a, 32);
            }
            let p = self.addr(a, 32);
            let f = Self::mf().with_endianness(Endianness::Little);
            if n.load {
                let (x, y) = (self.b.ins().load(I8X16, f, p, 0), self.b.ins().load(I8X16, f, p, 16));
                let e = std::array::from_fn(|i| (2 * (i / w) * w + i % w) as u8);
                let o = std::array::from_fn(|i| ((2 * (i / w) + 1) * w + i % w) as u8);
                let (r, s) = (self.shuffle(x, y, e), self.shuffle(x, y, o));
                self.set_q_any(n.d, r);
                self.set_q_any(n.d + 2, s);
            } else {
                let (x, y) = (self.q_any(n.d), self.q_any(n.d + 2));
                let lanes = 16 / w;
                let mk = |base: usize| -> [u8; 16] {
                    std::array::from_fn(|i| {
                        let k = i / w + base;
                        (k / 2 * w + i % w + if k & 1 != 0 { 16 } else { 0 }) as u8
                    })
                };
                let (r, s) = (self.shuffle(x, y, mk(0)), self.shuffle(x, y, mk(lanes)));
                self.b.ins().store(f, r, p, 0);
                self.b.ins().store(f, s, p, 16);
            }
        } else {
            self.by_helper(full, H_LS, pack_ls(n), Some(a));
        }
        if n.rm != 15 {
            let m = if n.rm == 13 {
                self.b.ins().iadd_imm_s(a, bytes as i64)
            } else {
                let o = self.r(n.rm);
                self.b.ins().iadd(a, o)
            };
            self.set(n.rn, m);
        }
    }
    /// Quadruple mot, quelle que soit sa forme.
    fn q_any(&mut self, d: u8) -> Value {
        if self.class[d as usize / 2] == 2 {
            return self.var(VQ + d as usize / 2);
        }
        let (l, h) = (self.d64(d), self.d64(d + 1));
        let v = self.b.ins().scalar_to_vector(I64X2, l);
        let v = self.b.ins().insertlane(v, h, 1);
        self.cast(I8X16, v)
    }
    fn set_q_any(&mut self, d: u8, v: Value) {
        if self.class[d as usize / 2] == 2 {
            return self.set_var(VQ + d as usize / 2, v);
        }
        let x = self.cast(I64X2, v);
        let (l, h) = (self.b.ins().extractlane(x, 0), self.b.ins().extractlane(x, 1));
        self.set_d64(d, l);
        self.set_d64(d + 1, h);
    }
    /// Voie d'un D remplacée par une valeur.
    fn set_lane(&mut self, size: u8, d: u8, idx: u8, v: Value) {
        let bits = 8i64 << size;
        let sh = bits * idx as i64;
        let mask = ((1u64 << bits) - 1) << sh;
        let v = self.b.ins().uextend(I64, v);
        let v = self.b.ins().ishl_imm_u(v, sh);
        let (k, nk) = (self.k64(mask), self.k64(!mask));
        let v = self.b.ins().band(v, k);
        let o = self.d64(d);
        let o = self.b.ins().band(o, nk);
        let v = self.b.ins().bor(o, v);
        self.set_d64(d, v);
    }
}
