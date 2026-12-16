//! Recompilateur de l'Allegrex : une région (les blocs de base atteints depuis l'adresse de départ par des
//! sauts à cible connue et proche) devient une fonction en code machine.
//!
//! - Registres généraux, FPU, HI/LO, condition : valeurs SSA dans toute la région (boucles comprises),
//!   rangées dans l'état aux sorties ; registres de la VFPU en mémoire (une colonne = 16 octets contigus).
//! - Les régions s'enchaînent par appels terminaux à travers la table des blocs.
//! - Flottants : résultats de la console, bit à bit. L'appareil calcule avec les dénormalisés à zéro (règle de
//!   la VFPU) ; un résultat qui peut différer (NaN, zéro ou très petit de la FPU, plus petit normalisé) est
//!   refait par la routine partagée de `cpu` ou `vfpu`, sur un chemin froid. Produits scalaires et fonctions
//!   rares : routines partagées. Préfixes de la VFPU résolus à la traduction.
//! - FCR31 : arrondi, FS ou drapeaux suivis (après un accès à FCR31) = variante où la FPU passe par le runtime.
//! - Code modifié : seules les opérations sur le cache d'instructions (et les chargements) invalident, comme
//!   sur la console. Sans elles le code traduit reste l'ancien : jamais d'état incohérent, car une région est
//!   une traduction complète du code lu à sa création.
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32, F32X4, F64, I32X4, I16, I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::mem::offset_of;

use super::cpu::{is_branch, is_compare, is_likely, Cpu, Mem, Regs, EV_BREAK, EV_SYSCALL, RAM_BASE};
use super::vfpu;

pub const MAX_INSTRUCTIONS: usize = 320;
/// Distance maximale suivie par un saut à l'intérieur d'une région.
pub const WINDOW: u32 = 0x1000;

/// (état, adresse, genre) → valeur.
pub const H_LOAD: usize = 0;
/// (état, adresse, valeur, genre).
pub const H_STORE: usize = 1;
/// (état, instruction) : VFPU.
pub const H_VFPU: usize = 2;
/// (état, opération, a, b) → résultat de la FPU.
pub const H_FPU: usize = 3;
/// (état, a, b, signé) → lo | hi << 32.
pub const H_DIV: usize = 4;
/// (état, adresse, écriture) : quatre mots entre la mémoire et `tmp`.
pub const H_QUAD: usize = 5;
/// (état, instruction, adresse) : lvl.q, lvr.q, svl.q, svr.q.
pub const H_LVLR: usize = 6;
/// (état, instruction) : produits scalaires de la VFPU.
pub const H_DOT: usize = 8;

pub const FK_CMP: u32 = 16;
pub const FK_CVTW: u32 = 32;
pub const FK_CVTS: u32 = 40;

const S: i32 = offset_of!(Cpu, s) as i32;
const O_V: i32 = S + offset_of!(Regs, v) as i32;
const O_VC: i32 = S + offset_of!(Regs, vc) as i32;
const O_R: i32 = S + offset_of!(Regs, r) as i32;
const O_F: i32 = S + offset_of!(Regs, f) as i32;
const O_HI: i32 = S + offset_of!(Regs, hi) as i32;
const O_LO: i32 = S + offset_of!(Regs, lo) as i32;
const O_PC: i32 = S + offset_of!(Regs, pc) as i32;
const O_FCR31: i32 = S + offset_of!(Regs, fcr31) as i32;
const O_FCOND: i32 = S + offset_of!(Regs, fcond) as i32;
const O_LL: i32 = S + offset_of!(Regs, ll) as i32;
const O_PFX: i32 = S + offset_of!(Regs, pfx) as i32;
const O_RAM: i32 = (offset_of!(Cpu, mem) + offset_of!(Mem, ram)) as i32;
const O_TABLE: i32 = offset_of!(Cpu, table) as i32;
const O_HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
const O_LEFT: i32 = offset_of!(Cpu, left) as i32;
const O_EVENT: i32 = offset_of!(Cpu, event) as i32;
const O_CODE: i32 = offset_of!(Cpu, code) as i32;
const O_C0: i32 = offset_of!(Cpu, c0) as i32;
const O_C0C: i32 = offset_of!(Cpu, c0c) as i32;
const O_IC: i32 = offset_of!(Cpu, ic) as i32;
const O_TRACK: i32 = offset_of!(Cpu, track) as i32;
const O_TMP: i32 = offset_of!(Cpu, tmp) as i32;

/// Registres tenus en SSA : 0-31 généraux, 32-63 FPU, puis HI, LO et condition.
const R_HI: usize = 64;
const R_LO: usize = 65;
const R_FC: usize = 66;
const N_VARS: usize = 67;

fn slot(i: usize) -> i32 {
    match i {
        0..=31 => O_R + 4 * i as i32,
        32..=63 => O_F + 4 * (i as i32 - 32),
        R_HI => O_HI,
        R_LO => O_LO,
        _ => O_FCOND,
    }
}
fn vty(i: usize) -> Type {
    if (32..64).contains(&i) {
        F32
    } else {
        I32
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    /// FCR31 : arrondi ou FS différent de zéro, ou drapeaux suivis ; opérations par le runtime.
    pub fpu_soft: bool,
    /// Un bloc de base, écritures notées, pas d'enchaînement.
    pub verify: bool,
    /// Taille de la mémoire vive.
    pub ram_size: u32,
}

/// Un bloc de base de la région.
struct Bb {
    pc: u32,
    /// Instructions (saut et créneau compris).
    n: u32,
    /// Saut final à cette adresse.
    branch: Option<u32>,
    ends: bool,
    header: bool,
    writes: u128,
    dirty_in: u128,
}

pub struct Region {
    pub start: u32,
    bbs: Vec<Bb>,
    /// Plages de code lues (adresse, octets).
    pub lo: u32,
    pub hi: u32,
    pub instructions: usize,
    pub hash: u64,
}

impl Region {
    /// Adresses connues où la région mène : sauts au-dehors, appels et leur retour, suite d'une région coupée.
    pub fn exits(&self, mem: &Mem) -> Vec<u32> {
        let mut v = Vec::new();
        for b in &self.bbs {
            let Some(p) = b.branch else {
                v.push(b.pc.wrapping_add(4 * b.n));
                continue;
            };
            let op = mem.r32(p);
            let call = match op >> 26 {
                0 => op & 63 == 9,
                1 => op >> 16 & 16 != 0,
                o => o == 3,
            };
            match op >> 26 {
                0 => {}
                1 => v.push(near(op, p)),
                3 => v.push((p.wrapping_add(4) & 0xF000_0000) | (op & 0x03FF_FFFF) << 2),
                _ => v.extend(static_target(op, p)),
            }
            if call || !always(op) {
                v.push(p.wrapping_add(8));
            }
        }
        v.retain(|t| !self.bbs.iter().any(|b| b.pc == *t));
        v.sort_unstable();
        v.dedup();
        v
    }
}

fn near(op: u32, pc: u32) -> u32 {
    pc.wrapping_add(4).wrapping_add(((op & 0xFFFF) as u16 as i16 as i32 as u32) << 2)
}

/// Instruction qui finit une région (hors sauts).
fn is_end(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 12 | 13),
        17 => matches!((op >> 21) & 31, 2 | 6) && (op >> 11) & 31 == 31,
        // eret, mtic
        16 => (op >> 21) & 31 >= 16 && op & 63 == 24,
        28 => op & 63 == 38,
        47 => (op >> 16) & 31 == 8,
        _ => false,
    }
}

/// Cible connue d'un saut conditionnel ou direct (sans lien).
fn static_target(op: u32, pc: u32) -> Option<u32> {
    match op >> 26 {
        1 if (op >> 16) & 16 == 0 => Some(near(op, pc)),
        2 => Some((pc.wrapping_add(4) & 0xF000_0000) | (op & 0x03FF_FFFF) << 2),
        4..=7 | 20..=23 | 17 | 18 => Some(near(op, pc)),
        _ => None,
    }
}

/// Saut sans condition (beq $0,$0 et bgez $0 compris).
fn always(op: u32) -> bool {
    match op >> 26 {
        0 | 2 | 3 => true,
        4 | 20 => (op >> 16) & 31 == (op >> 21) & 31,
        1 => (op >> 21) & 31 == 0 && (op >> 16) & 1 == 1,
        6 | 22 => (op >> 21) & 31 == 0,
        _ => false,
    }
}

/// Registres SSA écrits et lus (au plus) par une instruction.
fn access(op: u32) -> (u128, u128) {
    let rs = (op >> 21) & 31;
    let rt = (op >> 16) & 31;
    let rd = (op >> 11) & 31;
    let fd = (op >> 6) & 31;
    let r = |i: u32| 1u128 << i;
    let f = |i: u32| 1u128 << (32 + i);
    let (hi, lo, fc) = (1u128 << R_HI, 1u128 << R_LO, 1u128 << R_FC);
    let (w, rds) = match op >> 26 {
        0 => match op & 63 {
            17 => (hi, r(rs)),
            19 => (lo, r(rs)),
            16 => (r(rd), hi),
            18 => (r(rd), lo),
            24..=27 => (hi | lo, r(rs) | r(rt)),
            28 | 29 | 46 | 47 => (hi | lo, r(rs) | r(rt) | hi | lo),
            8 | 12 | 13 | 15 => (0, r(rs)),
            10 | 11 => (r(rd), r(rs) | r(rt) | r(rd)),
            _ => (r(rd), r(rs) | r(rt)),
        },
        1 => (if (op >> 16) & 16 != 0 { r(31) } else { 0 }, r(rs)),
        2 => (0, 0),
        3 => (r(31), 0),
        4..=7 | 20..=23 => (0, r(rs) | r(rt)),
        8..=15 => (r(rt), r(rs)),
        16 => (if matches!(rs, 0 | 2) { r(rt) } else { 0 }, r(rt)),
        28 => (if op & 63 == 36 { r(rt) } else { 0 }, r(rt)),
        17 => match rs {
            0 => (r(rt), f(rd)),
            2 => (r(rt), fc),
            4 => (f(rd), r(rt)),
            6 => (fc, r(rt)),
            8 => (0, fc),
            16 => match op & 63 {
                48..=63 => (fc, f(rd) | f(rt)),
                _ => (f(fd), f(rd) | f(rt)),
            },
            _ => (f(fd), f(rd)),
        },
        18 => (if rs == 3 { r(rt) } else { 0 }, r(rt)),
        31 => match op & 63 {
            0 => (r(rt), r(rs)),
            4 => (r(rt), r(rs) | r(rt)),
            _ => (r(rd), r(rt)),
        },
        32 | 33 | 35 | 36 | 37 | 48 => (r(rt), r(rs)),
        34 | 38 | 56 => (r(rt), r(rs) | r(rt)),
        40..=46 => (0, r(rs) | r(rt)),
        49 => (f(rt), r(rs)),
        57 => (0, r(rs) | f(rt)),
        50 | 53 | 54 | 58 | 61 | 62 | 47 => (0, r(rs)),
        _ => (0, 0),
    };
    (w & !1, rds & !1)
}

/// Cherche les blocs de base de la région qui commence en `start`.
pub fn discover(mem: &Mem, start: u32, mode: Mode) -> Region {
    let code = |pc: u32| mem.r32(pc);
    let limit = if mode.verify { 64 } else { MAX_INSTRUCTIONS };
    let mut leaders: Vec<u32> = vec![start];
    let mut visited = std::collections::BTreeSet::new();
    let mut queue = std::collections::VecDeque::from([start]);
    let inside = |t: u32| !mode.verify && t.wrapping_sub(start.wrapping_sub(WINDOW)) < 2 * WINDOW && mem.valid(t);
    let mut total = 0;
    while let Some(mut pc) = queue.pop_front() {
        loop {
            let op = code(pc);
            // Une comparaison et le saut qui la suit immédiatement ne sont jamais séparés.
            let pair = op >> 26 == 17 && is_branch(op) && pc != start && visited.contains(&pc.wrapping_sub(4)) && is_compare(code(pc.wrapping_sub(4)));
            if visited.contains(&pc) || (total >= limit && !pair) {
                break;
            }
            visited.insert(pc);
            total += 1;
            if is_branch(op) {
                total += 1;
                // Saut dans un créneau : toutes ses suites sortent de la région.
                if is_branch(code(pc.wrapping_add(4))) {
                    break;
                }
                if let Some(t) = static_target(op, pc) {
                    if inside(t) && !leaders.contains(&t) {
                        leaders.push(t);
                        queue.push_back(t);
                    }
                }
                let n = pc.wrapping_add(8);
                // La suite d'un appel forme sa propre région (elle est atteinte par un retour).
                if !always(op) && inside(n) && !leaders.contains(&n) {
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
    let (mut lo, mut hi) = (start, start);
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut instructions = 0;
    for &l in &set {
        let mut bb = Bb { pc: l, n: 0, branch: None, ends: false, header: l == start, writes: 0, dirty_in: 0 };
        let mut pc = l;
        loop {
            let op = code(pc);
            hash = (hash ^ (op as u64 | (pc as u64) << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            hash ^= hash >> 29;
            bb.n += 1;
            bb.writes |= access(op).0;
            hi = hi.max(pc.wrapping_add(4));
            if is_branch(op) {
                let d = code(pc.wrapping_add(4));
                hash = (hash ^ d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                bb.n += 1;
                bb.writes |= access(d).0;
                if is_branch(d) {
                    bb.writes |= access(code(pc.wrapping_add(8))).0;
                }
                if (op >> 26 == 0 && op & 63 == 9) || op >> 26 == 3 {
                    bb.writes |= 0xFFFF_FFFE & access(op).0;
                }
                bb.branch = Some(pc);
                hi = hi.max(pc.wrapping_add(8));
                break;
            }
            if is_end(op) {
                bb.ends = true;
                break;
            }
            pc = pc.wrapping_add(4);
            let pair = is_compare(op) && code(pc) >> 26 == 17 && is_branch(code(pc));
            if !pair && (set.contains(&pc) || !visited.contains(&pc)) {
                break;
            }
        }
        instructions += bb.n as usize;
        lo = lo.min(l);
        bbs.push(bb);
    }
    // En-têtes de boucle et registres peut-être changés à l'entrée de chaque bloc.
    let index: std::collections::HashMap<u32, usize> = bbs.iter().enumerate().map(|(i, b)| (b.pc, i)).collect();
    let mut succ: Vec<Vec<usize>> = Vec::new();
    for b in &bbs {
        let mut s = Vec::new();
        if let Some(p) = b.branch {
            let op = code(p);
            if is_branch(code(p.wrapping_add(4))) {
                succ.push(s);
                continue;
            }
            if let Some(&t) = static_target(op, p).and_then(|t| index.get(&t)) {
                s.push(t);
            }
            if !always(op) {
                if let Some(&t) = index.get(&p.wrapping_add(8)) {
                    s.push(t);
                }
            }
        } else if !b.ends {
            if let Some(&t) = index.get(&(b.pc.wrapping_add(4 * b.n))) {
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
    hash = (hash ^ mode.fpu_soft as u64 ^ (mode.verify as u64) << 2).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    Region { start, bbs, lo, hi, instructions, hash }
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

/// Préfixes de la VFPU connus à la traduction.
#[derive(Clone, Copy, PartialEq)]
enum Pfx {
    /// Inconnus (entrée d'un bloc) : rangés dans l'état.
    Unknown,
    /// Valeurs S, T, D ; `stored` : déjà dans l'état.
    Known([u32; 3], bool),
}
const PFX_DEF: [u32; 3] = [0xE4, 0xE4, 0];

struct Em<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    ram: Value,
    mode: Mode,
    vars: Vec<Variable>,
    left: Variable,
    dirty: u128,
    pfx: Pfx,
    sig_load: SigRef,
    sig_store: SigRef,
    sig_op: SigRef,
    sig_fpu: SigRef,
    sig_div: SigRef,
    sig_tail: SigRef,
    code: &'a dyn Fn(u32) -> u32,
    blocks: std::collections::HashMap<u32, Block>,
    /// Opération de la VFPU en cours : écritures retenues, et condition « à refaire par la routine ».
    guard: bool,
    held: Vec<(i32, Value)>,
    bad: Option<Value>,
    /// Condition de la FPU avant la comparaison qui vient d'être traduite.
    old_cond: Option<Value>,
}

pub fn build(isa: &dyn TargetIsa, mem: &Mem, region: &Region, mode: Mode) -> Function {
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
    let sig_load = mk(&mut b, &[I64, I32, I32], Some(I32));
    let sig_store = mk(&mut b, &[I64, I32, I32, I32], None);
    let sig_op = mk(&mut b, &[I64, I32], None);
    let sig_fpu = mk(&mut b, &[I64, I32, I32, I32], Some(I32));
    let sig_div = mk(&mut b, &[I64, I32, I32, I32], Some(I64));
    let sig_tail = b.import_signature(tail_sig());
    let fl = MemFlagsData::trusted();
    let ram = b.ins().load(I64, fl, ctx, O_RAM);
    let mut used = 0u128;
    for bb in &region.bbs {
        // Un saut dans un créneau peut exécuter l'instruction qui suit.
        let more = bb.branch.is_some_and(|p| is_branch(mem.r32(p.wrapping_add(4)))) as u32;
        for i in 0..bb.n + more {
            let (w, r) = access(mem.r32(bb.pc.wrapping_add(4 * i)));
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
    let code = |pc: u32| mem.r32(pc);
    let mut blocks = std::collections::HashMap::new();
    for bb in &region.bbs {
        blocks.insert(bb.pc, b.create_block());
    }
    let first = blocks[&region.start];
    b.ins().jump(first, &[]);
    let mut e = Em { b, ctx, ram, mode, vars, left, dirty: 0, pfx: Pfx::Unknown, sig_load, sig_store, sig_op, sig_fpu, sig_div, sig_tail, code: &code, blocks, guard: false, held: Vec::new(), bad: None, old_cond: None };
    for bb in &region.bbs {
        let blk = e.blocks[&bb.pc];
        e.b.switch_to_block(blk);
        e.dirty = bb.dirty_in;
        e.old_cond = None;
        e.pfx = Pfx::Unknown;
        if bb.header {
            let l = e.b.use_var(left);
            let z = e.k(0);
            let neg = e.b.ins().icmp(IntCC::SignedLessThan, l, z);
            let (out, cont) = (e.b.create_block(), e.b.create_block());
            e.b.set_cold_block(out);
            e.b.ins().brif(neg, out, &[], cont, &[]);
            e.b.switch_to_block(out);
            e.leave_to(bb.pc);
            e.b.switch_to_block(cont);
        }
        let l = e.b.use_var(left);
        let n = e.k(bb.n);
        let l = e.b.ins().isub(l, n);
        e.b.def_var(left, l);
        let end = bb.pc.wrapping_add(4 * bb.n);
        let mut pc = bb.pc;
        let body = bb.branch.unwrap_or(end);
        let mut done = false;
        while pc != body {
            let op = code(pc);
            if is_end(op) {
                e.end_op(op, pc);
                done = true;
                break;
            }
            e.old_cond = None;
            let before = if is_compare(op) { Some(e.var(R_FC)) } else { None };
            e.instr(op);
            e.old_cond = before;
            pc = pc.wrapping_add(4);
        }
        if done {
            continue;
        }
        match bb.branch {
            Some(p) => e.branch(code(p), p),
            None => e.goto(end),
        }
    }
    let Em { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

impl Em<'_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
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
    }
    fn r(&mut self, i: u32) -> Value {
        if i & 31 == 0 {
            self.k(0)
        } else {
            self.var((i & 31) as usize)
        }
    }
    fn set(&mut self, i: u32, v: Value) {
        if i & 31 != 0 {
            self.set_var((i & 31) as usize, v);
        }
    }
    fn f(&mut self, i: u32) -> Value {
        self.var(32 + (i & 31) as usize)
    }
    fn set_f(&mut self, i: u32, v: Value) {
        self.set_var(32 + (i & 31) as usize, v);
    }
    fn bits(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32, MemFlagsData::new(), v)
    }
    fn float(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32, MemFlagsData::new(), v)
    }
    fn helper(&mut self, i: usize) -> Value {
        self.ld(I64, O_HELPERS + 8 * i as i32)
    }
    fn call(&mut self, sig: SigRef, i: usize, args: &[Value]) -> Option<Value> {
        let p = self.helper(i);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c).first().copied()
    }
    fn b2i(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }

    // --- Sorties ---

    /// Registres changés (et compteur) rangés dans l'état.
    fn flush(&mut self) {
        for i in 1..N_VARS {
            if self.dirty >> i & 1 != 0 {
                let v = self.var(i);
                self.st(v, slot(i));
            }
        }
        let left = self.left;
        let l = self.b.use_var(left);
        self.st(l, O_LEFT);
        self.sync_pfx();
    }
    /// Préfixes connus mais pas encore rangés dans l'état (le bloc continue avec la même connaissance).
    fn sync_pfx(&mut self) {
        if let Pfx::Known(p, false) = self.pfx {
            self.store_pfx(p);
        }
    }
    fn store_pfx(&mut self, p: [u32; 3]) {
        for (i, x) in p.iter().enumerate() {
            let v = self.k(*x);
            self.st(v, O_VC + 4 * i as i32);
        }
        let v = self.k((p != PFX_DEF) as u32);
        self.st(v, O_PFX);
    }
    /// Sortie vers le répartiteur, PC posé.
    fn leave_to(&mut self, pc: u32) {
        self.flush();
        let v = self.k(pc);
        self.st(v, O_PC);
        self.b.ins().return_(&[]);
    }
    fn leave_dyn(&mut self, pc: Value) {
        self.flush();
        self.st(pc, O_PC);
        self.b.ins().return_(&[]);
    }
    /// Suite de l'exécution en `pc` : bloc de la région, ou autre région par la table.
    fn goto(&mut self, pc: u32) {
        if let Some(&blk) = self.blocks.get(&pc) {
            self.sync_pfx();
            self.b.ins().jump(blk, &[]);
            return;
        }
        let i = (pc & 0x3FFF_FFFF).wrapping_sub(RAM_BASE);
        if self.mode.verify || i >= self.mode.ram_size || pc & 3 != 0 {
            return self.leave_to(pc);
        }
        self.flush();
        let table = self.ld(I64, O_TABLE);
        let f = self.b.ins().load(I64, Self::fl(), table, (i as i32) * 2);
        let p = self.k(pc);
        self.chain(f, p);
    }
    fn chain(&mut self, f: Value, pc: Value) {
        let (go, out) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(f, go, &[], out, &[]);
        self.b.switch_to_block(out);
        self.st(pc, O_PC);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(go);
        let (s, c) = (self.sig_tail, self.ctx);
        self.b.ins().return_call_indirect(s, f, &[c]);
    }
    fn goto_dyn(&mut self, pc: Value) {
        if self.mode.verify {
            return self.leave_dyn(pc);
        }
        self.flush();
        let a = self.b.ins().band_imm_u(pc, 0x3FFF_FFFF);
        let i = self.b.ins().iadd_imm_s(a, -(RAM_BASE as i64));
        let lim = self.k(self.mode.ram_size);
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, i, lim);
        let (yes, no) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(no);
        self.b.ins().brif(ok, yes, &[], no, &[]);
        self.b.switch_to_block(no);
        self.st(pc, O_PC);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(yes);
        let table = self.ld(I64, O_TABLE);
        let i = self.b.ins().uextend(I64, i);
        let off = self.b.ins().ishl_imm_u(i, 1);
        let at = self.b.ins().iadd(table, off);
        let f = self.b.ins().load(I64, Self::fl(), at, 0);
        self.chain(f, pc);
    }
    fn event(&mut self, ev: u32, code: u32) {
        let v = self.k(ev);
        self.st(v, O_EVENT);
        let v = self.k(code);
        self.st(v, O_CODE);
    }
    /// Effet d'une instruction qui finit la région (sans la sortie).
    fn end_effect(&mut self, op: u32) {
        match op >> 26 {
            0 => self.event(if op & 63 == 12 { EV_SYSCALL } else { EV_BREAK }, (op >> 6) & 0xF_FFFF),
            47 => self.event(EV_SYSCALL, super::SYS_ICACHE),
            28 => {
                let v = self.r(op >> 16);
                self.st(v, O_IC);
            }
            16 => {}
            _ => {
                let one = self.k(1);
                self.st(one, O_TRACK);
                if (op >> 21) & 31 == 2 {
                    let m = self.ld(I32, O_FCR31);
                    let c = self.var(R_FC);
                    let c = self.b.ins().ishl_imm_u(c, 23);
                    let v = self.b.ins().bor(m, c);
                    self.set(op >> 16, v);
                    return;
                }
                let v = self.r(op >> 16);
                let m = self.b.ins().band_imm_u(v, 0x0101_FFFF);
                self.st(m, O_FCR31);
                let c = self.b.ins().ushr_imm_u(v, 23);
                let c = self.b.ins().band_imm_u(c, 1);
                self.set_var(R_FC, c);
            }
        }
    }
    fn end_op(&mut self, op: u32, pc: u32) {
        self.end_effect(op);
        if op >> 26 == 16 {
            let t = self.eret();
            return self.leave_dyn(t);
        }
        self.leave_to(pc.wrapping_add(4));
    }

    /// eret : adresse de retour (ErrorEPC si ERL, sinon EPC) ; l'état est mis à jour.
    fn eret(&mut self) -> Value {
        let st = self.ld(I32, O_C0 + 4 * 12);
        let erl = self.b.ins().band_imm_u(st, 4);
        let (a, b) = (self.ld(I32, O_C0 + 4 * 30), self.ld(I32, O_C0 + 4 * 14));
        let (x, y) = (self.b.ins().band_imm_u(st, 0xFFFF_FFFB), self.b.ins().band_imm_u(st, 0xFFFF_FFFD));
        let n = self.b.ins().select(erl, x, y);
        self.st(n, O_C0 + 4 * 12);
        let z = self.k(0);
        self.st(z, O_LL);
        self.b.ins().select(erl, a, b)
    }

    /// Condition d'un saut (None : toujours pris), cible constante ou calculée, registre de retour.
    fn eval_branch(&mut self, op: u32, pc: u32) -> (Option<Value>, u32, Option<Value>, Option<u32>) {
        let (rs, rt) = (op >> 21 & 31, op >> 16 & 31);
        let sv = self.r(rs);
        let tv = if op >> 26 != 1 { self.r(rt) } else { sv };
        let mut link = None;
        let mut dynamic = None;
        let mut target = near(op, pc);
        let z = self.k(0);
        let cond: Option<Value> = match op >> 26 {
            0 => {
                if op & 63 == 9 {
                    link = Some((op >> 11) & 31);
                }
                dynamic = Some(self.b.ins().band_imm_u(sv, 0xFFFF_FFFC));
                None
            }
            1 => {
                if rt & 16 != 0 {
                    link = Some(31);
                }
                Some(self.b.ins().icmp(if rt & 1 != 0 { IntCC::SignedGreaterThanOrEqual } else { IntCC::SignedLessThan }, sv, z))
            }
            2 | 3 => {
                if op >> 26 == 3 {
                    link = Some(31);
                }
                target = (pc.wrapping_add(4) & 0xF000_0000) | (op & 0x03FF_FFFF) << 2;
                None
            }
            4 | 20 => Some(self.b.ins().icmp(IntCC::Equal, sv, tv)),
            5 | 21 => Some(self.b.ins().icmp(IntCC::NotEqual, sv, tv)),
            6 | 22 => Some(self.b.ins().icmp(IntCC::SignedLessThanOrEqual, sv, z)),
            7 | 23 => Some(self.b.ins().icmp(IntCC::SignedGreaterThan, sv, z)),
            17 => {
                // Le résultat d'une comparaison n'est pas encore visible pour l'instruction qui la suit.
                let c = match self.old_cond {
                    Some(c) => c,
                    None => self.var(R_FC),
                };
                Some(self.b.ins().icmp(if op & 0x1_0000 != 0 { IntCC::NotEqual } else { IntCC::Equal }, c, z))
            }
            _ => {
                let cc = self.ld(I32, O_VC + 12);
                let bit = self.b.ins().band_imm_u(cc, 1 << ((op >> 18) & 7));
                Some(self.b.ins().icmp(if op & 0x1_0000 != 0 { IntCC::NotEqual } else { IntCC::Equal }, bit, z))
            }
        };
        (if always(op) { None } else { cond }, target, dynamic, link)
    }

    /// Saut dans le créneau d'un autre : mêmes règles que `Cpu::step_double`. Toutes les suites sortent.
    fn double(&mut self, op: u32, pc: u32, cond: Option<Value>, target: u32, dynamic: Option<Value>, d: u32) {
        let jump = |o: u32| matches!(o >> 26, 0 | 2 | 3);
        let spc = pc.wrapping_add(4);
        let (take, skip) = (self.b.create_block(), self.b.create_block());
        match cond {
            Some(c) => self.b.ins().brif(c, take, &[], skip, &[]),
            None => self.b.ins().jump(take, &[]),
        };
        let (dirty, pfx) = (self.dirty, self.pfx);
        self.b.switch_to_block(skip);
        if cond.is_none() {
            self.b.ins().trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
        } else if !is_likely(op) {
            self.exit_to(spc);
        } else if jump(d) {
            let (_, t, dy, _) = self.eval_branch(d, spc);
            let nd = (self.code)(pc.wrapping_add(8));
            if is_end(nd) {
                // Cas sans intérêt pratique : l'instruction de fin est faite par son propre bloc.
                self.end_effect(nd);
            } else if !is_branch(nd) {
                self.instr(nd);
            }
            match dy {
                Some(v) => self.leave_dyn(v),
                None => self.leave_to(t),
            }
        } else {
            self.exit_to(pc.wrapping_add(8));
        }
        self.b.switch_to_block(take);
        (self.dirty, self.pfx) = (dirty, pfx);
        self.old_cond = None;
        let (c2, t2, d2, link) = self.eval_branch(d, spc);
        let outer = match dynamic {
            Some(v) => v,
            None => self.k(target),
        };
        if let Some(l) = link {
            let v = if jump(op) { outer } else { self.k(spc.wrapping_add(8)) };
            self.set(l, v);
        }
        if !jump(op) && jump(d) {
            return self.leave_dyn(outer);
        }
        let inner = match d2 {
            Some(v) => v,
            None => self.k(t2),
        };
        let t = match c2 {
            Some(c) => self.b.ins().select(c, inner, outer),
            None => inner,
        };
        self.leave_dyn(t);
    }
    fn exit_to(&mut self, pc: u32) {
        self.leave_to(pc);
    }

    /// Saut et créneau de retard ; finit le bloc.
    fn branch(&mut self, op: u32, pc: u32) {
        let slot_pc = pc.wrapping_add(4);
        let d = (self.code)(slot_pc);
        let next = pc.wrapping_add(8);
        let (cond, target, dynamic, link) = self.eval_branch(op, pc);
        if let Some(l) = link {
            let v = self.k(next);
            self.set(l, v);
        }
        if is_branch(d) {
            return self.double(op, pc, cond, target, dynamic, d);
        }
        self.old_cond = None;
        let Some(c) = cond else {
            let ev = is_end(d);
            if ev {
                self.end_effect(d);
            } else if !is_branch(d) {
                self.instr(d);
            }
            if ev && d >> 26 == 16 {
                let t = self.eret();
                return self.leave_dyn(t);
            }
            match dynamic {
                Some(t) if ev => self.leave_dyn(t),
                Some(t) => self.goto_dyn(t),
                None if ev => self.leave_to(target),
                None => self.goto(target),
            }
            return;
        };
        if is_likely(op) {
            let (take, skip) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(c, take, &[], skip, &[]);
            let (dirty, pfx) = (self.dirty, self.pfx);
            self.b.switch_to_block(take);
            // Le créneau compte une instruction de moins s'il est annulé : sans importance pour l'horloge.
            if is_end(d) {
                self.end_effect(d);
                if d >> 26 == 16 {
                    let t = self.eret();
                    self.leave_dyn(t);
                } else {
                    self.leave_to(target);
                }
            } else {
                if !is_branch(d) {
                    self.instr(d);
                }
                self.goto(target);
            }
            self.b.switch_to_block(skip);
            (self.dirty, self.pfx) = (dirty, pfx);
            self.goto(next);
            return;
        }
        if is_end(d) {
            self.end_effect(d);
            let (a, n) = (self.k(target), self.k(next));
            let t = if d >> 26 == 16 { self.eret() } else { self.b.ins().select(c, a, n) };
            return self.leave_dyn(t);
        }
        if !is_branch(d) {
            self.instr(d);
        }
        // Préfixes rangés avant de séparer les chemins.
        self.sync_pfx();
        if let Pfx::Known(p, _) = self.pfx {
            self.pfx = Pfx::Known(p, true);
        }
        let (take, skip) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(c, take, &[], skip, &[]);
        self.b.switch_to_block(take);
        self.goto(target);
        self.b.switch_to_block(skip);
        self.goto(next);
    }

    // --- Mémoire ---

    fn addr(&mut self, op: u32) -> Value {
        let b = self.r(op >> 21);
        let i = (op & 0xFFFF) as u16 as i16 as i64;
        if i == 0 {
            b
        } else {
            self.b.ins().iadd_imm_s(b, i)
        }
    }
    /// (accès direct possible, adresse dans l'appareil).
    fn direct(&mut self, a: Value) -> (Value, Value) {
        let m = self.b.ins().band_imm_u(a, 0x3FFF_FFFF);
        let i = self.b.ins().iadd_imm_s(m, -(RAM_BASE as i64));
        let lim = self.k(self.mode.ram_size);
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, i, lim);
        let i = self.b.ins().uextend(I64, i);
        let ram = self.ram;
        let p = self.b.ins().iadd(ram, i);
        (ok, p)
    }
    /// Lecture ; `ty` I32 ou F32 (mot) ; genre : 0 b, 1 bu, 2 h, 3 hu, 4 w.
    fn load(&mut self, a: Value, kind: u32, ty: Type) -> Value {
        let (ok, p) = self.direct(a);
        let (fast, slow, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.append_block_param(done, ty);
        self.b.set_cold_block(slow);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let f = MemFlagsData::new().with_notrap();
        let v = match kind {
            0 => self.b.ins().sload8(I32, f, p, 0),
            1 => self.b.ins().uload8(I32, f, p, 0),
            2 => self.b.ins().sload16(I32, f, p, 0),
            3 => self.b.ins().uload16(I32, f, p, 0),
            _ => self.b.ins().load(ty, f, p, 0),
        };
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(slow);
        let k = self.k(kind);
        let (s, c) = (self.sig_load, self.ctx);
        let v = self.call(s, H_LOAD, &[c, a, k]).unwrap();
        let v = if ty == F32 { self.float(v) } else { v };
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    /// Écriture ; genre : 0 octet, 2 demi-mot, 4 mot.
    fn store(&mut self, a: Value, v: Value, kind: u32) {
        let (s, c) = (self.sig_store, self.ctx);
        if self.mode.verify {
            let iv = if self.b.func.dfg.value_type(v) == F32 { self.bits(v) } else { v };
            let k = self.k(kind);
            self.call(s, H_STORE, &[c, a, iv, k]);
            return;
        }
        let (ok, p) = self.direct(a);
        let (fast, slow, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let f = MemFlagsData::new().with_notrap();
        match kind {
            0 => self.b.ins().istore8(f, v, p, 0),
            2 => self.b.ins().istore16(f, v, p, 0),
            _ => self.b.ins().store(f, v, p, 0),
        };
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(slow);
        let iv = if self.b.func.dfg.value_type(v) == F32 { self.bits(v) } else { v };
        let k = self.k(kind);
        self.call(s, H_STORE, &[c, a, iv, k]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    // --- Instructions ---

    fn acc(&mut self) -> Value {
        let (h, l) = (self.var(R_HI), self.var(R_LO));
        let l = self.b.ins().uextend(I64, l);
        let h = self.b.ins().uextend(I64, h);
        let h = self.b.ins().ishl_imm_u(h, 32);
        self.b.ins().bor(l, h)
    }
    fn set_acc(&mut self, v: Value) {
        let l = self.b.ins().ireduce(I32, v);
        let h = self.b.ins().ushr_imm_u(v, 32);
        let h = self.b.ins().ireduce(I32, h);
        self.set_var(R_LO, l);
        self.set_var(R_HI, h);
    }
    fn wide(&mut self, v: Value, signed: bool) -> Value {
        if signed {
            self.b.ins().sextend(I64, v)
        } else {
            self.b.ins().uextend(I64, v)
        }
    }

    fn instr(&mut self, op: u32) {
        let (rs, rt, rd, sa) = (op >> 21 & 31, op >> 16 & 31, op >> 11 & 31, op >> 6 & 31);
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i64;
        match op >> 26 {
            0 => {
                let k = op & 63;
                match k {
                    0 | 2 | 3 | 4 | 6 | 7 => {
                        if rd == 0 {
                            return;
                        }
                        let t = self.r(rt);
                        let s = if k & 4 != 0 { self.r(rs) } else { self.k(sa) };
                        let s = if k & 4 != 0 { self.b.ins().band_imm_u(s, 31) } else { s };
                        let rot = if k == 2 { rs & 1 != 0 } else { k == 6 && sa & 1 != 0 };
                        let v = match k {
                            0 | 4 => self.b.ins().ishl(t, s),
                            _ if rot => self.b.ins().rotr(t, s),
                            2 | 6 => self.b.ins().ushr(t, s),
                            _ => self.b.ins().sshr(t, s),
                        };
                        self.set(rd, v);
                    }
                    10 | 11 => {
                        if rd == 0 {
                            return;
                        }
                        let (s, t, d) = (self.r(rs), self.r(rt), self.r(rd));
                        let v = if k == 10 { self.b.ins().select(t, d, s) } else { self.b.ins().select(t, s, d) };
                        self.set(rd, v);
                    }
                    16 => {
                        let v = self.var(R_HI);
                        self.set(rd, v);
                    }
                    18 => {
                        let v = self.var(R_LO);
                        self.set(rd, v);
                    }
                    17 => {
                        let v = self.r(rs);
                        self.set_var(R_HI, v);
                    }
                    19 => {
                        let v = self.r(rs);
                        self.set_var(R_LO, v);
                    }
                    22 | 23 => {
                        let v = self.r(rs);
                        let v = if k == 23 { self.b.ins().bnot(v) } else { v };
                        let v = self.b.ins().clz(v);
                        self.set(rd, v);
                    }
                    24 | 25 | 28 | 29 | 46 | 47 => {
                        let signed = k & 1 == 0;
                        let (s, t) = (self.r(rs), self.r(rt));
                        let (s, t) = (self.wide(s, signed), self.wide(t, signed));
                        let p = self.b.ins().imul(s, t);
                        let v = match k {
                            24 | 25 => p,
                            28 | 29 => {
                                let a = self.acc();
                                self.b.ins().iadd(a, p)
                            }
                            _ => {
                                let a = self.acc();
                                self.b.ins().isub(a, p)
                            }
                        };
                        self.set_acc(v);
                    }
                    26 | 27 => {
                        let (s, t) = (self.r(rs), self.r(rt));
                        let sg = self.k((k == 26) as u32);
                        let (g, c) = (self.sig_div, self.ctx);
                        let v = self.call(g, H_DIV, &[c, s, t, sg]).unwrap();
                        self.set_acc(v);
                    }
                    32..=39 | 42..=45 => {
                        if rd == 0 {
                            return;
                        }
                        let (s, t) = (self.r(rs), self.r(rt));
                        let v = match k {
                            32 | 33 if rs == 0 => t,
                            32 | 33 | 37 if rt == 0 => s,
                            32 | 33 => self.b.ins().iadd(s, t),
                            34 | 35 => self.b.ins().isub(s, t),
                            36 => self.b.ins().band(s, t),
                            37 => self.b.ins().bor(s, t),
                            38 => self.b.ins().bxor(s, t),
                            39 => {
                                let o = self.b.ins().bor(s, t);
                                self.b.ins().bnot(o)
                            }
                            42 | 43 => {
                                let c = self.b.ins().icmp(if k == 42 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan }, s, t);
                                self.b2i(c)
                            }
                            44 => self.b.ins().smax(s, t),
                            _ => self.b.ins().smin(s, t),
                        };
                        self.set(rd, v);
                    }
                    _ => {}
                }
            }
            8..=15 => {
                if rt == 0 {
                    return;
                }
                let k = op >> 26;
                let v = match k {
                    15 => self.k(imm << 16),
                    8 | 9 if rs == 0 => self.k(simm as u32),
                    13 if rs == 0 => self.k(imm),
                    _ => {
                        let s = self.r(rs);
                        match k {
                            8 | 9 => self.b.ins().iadd_imm_s(s, simm),
                            10 | 11 => {
                                let i = self.k(simm as u32);
                                let c = self.b.ins().icmp(if k == 10 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan }, s, i);
                                self.b2i(c)
                            }
                            12 => self.b.ins().band_imm_u(s, imm as i64),
                            13 => self.b.ins().bor_imm_u(s, imm as i64),
                            _ => self.b.ins().bxor_imm_u(s, imm as i64),
                        }
                    }
                };
                self.set(rt, v);
            }
            16 => match rs {
                0 | 2 => {
                    let v = self.ld(I32, if rs == 0 { O_C0 } else { O_C0C } + 4 * rd as i32);
                    self.set(rt, v);
                }
                4 | 6 => {
                    let v = self.r(rt);
                    self.st(v, if rs == 4 { O_C0 } else { O_C0C } + 4 * rd as i32);
                }
                _ => {}
            },
            28 => {
                if op & 63 == 36 {
                    let v = self.ld(I32, O_IC);
                    self.set(rt, v);
                }
            }
            17 => self.cop1(op, rs, rt),
            18 => {
                let i = (op & 0xFF) as usize;
                match rs {
                    3 => {
                        let v = if i < 128 {
                            self.ld(I32, O_V + 4 * vfpu::reg(i) as i32)
                        } else if i < 144 {
                            if i < 131 {
                                self.sync_pfx();
                            }
                            self.ld(I32, O_VC + 4 * (i as i32 - 128))
                        } else {
                            self.k(0)
                        };
                        self.set(rt, v);
                    }
                    7 => {
                        let v = self.r(rt);
                        if i < 128 {
                            self.st(v, O_V + 4 * vfpu::reg(i) as i32);
                        } else if i < 144 {
                            // Registre de contrôle : même routine que l'interpréteur.
                            self.sync_pfx();
                            let (g, c) = (self.sig_fpu, self.ctx);
                            let kind = self.k(48);
                            let iv = self.k(i as u32);
                            self.call(g, H_FPU, &[c, kind, iv, v]);
                            self.pfx = if i < 131 {
                                Pfx::Unknown
                            } else {
                                match self.pfx {
                                    Pfx::Known(p, _) => Pfx::Known(p, true),
                                    u => u,
                                }
                            };
                        }
                    }
                    _ => {}
                }
            }
            31 => match op & 63 {
                0 => {
                    let s = self.r(rs);
                    let v = if sa == 0 { s } else { self.b.ins().ushr_imm_u(s, sa as i64) };
                    let m = super::cpu::mask(rd + 1);
                    let v = if rd == 31 { v } else { self.b.ins().band_imm_u(v, m as i64) };
                    self.set(rt, v);
                }
                4 => {
                    if rd >= sa {
                        let m = super::cpu::mask(rd - sa + 1);
                        let (s, t) = (self.r(rs), self.r(rt));
                        let s = self.b.ins().band_imm_u(s, m as i64);
                        let s = self.b.ins().ishl_imm_u(s, sa as i64);
                        let t = self.b.ins().band_imm_u(t, !(m << sa) as i64);
                        let v = self.b.ins().bor(s, t);
                        self.set(rt, v);
                    }
                }
                32 => {
                    let t = self.r(rt);
                    let v = match sa {
                        0..=15 => {
                            let v = self.b.ins().bswap(t);
                            if sa & 1 != 0 {
                                v
                            } else {
                                self.b.ins().rotl_imm_u(v, 16)
                            }
                        }
                        16..=19 => {
                            let v = self.b.ins().ireduce(I8, t);
                            self.b.ins().sextend(I32, v)
                        }
                        24..=27 => {
                            let v = self.b.ins().ireduce(I16, t);
                            self.b.ins().sextend(I32, v)
                        }
                        _ => self.b.ins().bitrev(t),
                    };
                    self.set(rd, v);
                }
                _ => {}
            },
            32 | 33 | 35 | 36 | 37 | 48 => {
                let kind = match op >> 26 {
                    32 => 0,
                    36 => 1,
                    33 => 2,
                    37 => 3,
                    _ => 4,
                };
                let a = self.addr(op);
                let v = self.load(a, kind, I32);
                if op >> 26 == 48 {
                    let one = self.k(1);
                    self.st(one, O_LL);
                }
                self.set(rt, v);
            }
            34 | 38 => {
                let a = self.addr(op);
                let al = self.b.ins().band_imm_u(a, 0xFFFF_FFFC);
                let w = self.load(al, 4, I32);
                let k = self.b.ins().ishl_imm_u(a, 3);
                let k = self.b.ins().band_imm_u(k, 24);
                let t = self.r(rt);
                let ones = self.k(u32::MAX);
                let v = if op >> 26 == 34 {
                    let l = self.b.ins().bxor_imm_u(k, 24);
                    let hi = self.b.ins().ishl(w, l);
                    let m = self.b.ins().ishl(ones, l);
                    let keep = self.b.ins().band_not(t, m);
                    self.b.ins().bor(hi, keep)
                } else {
                    let lo = self.b.ins().ushr(w, k);
                    let m = self.b.ins().ushr(ones, k);
                    let keep = self.b.ins().band_not(t, m);
                    self.b.ins().bor(lo, keep)
                };
                self.set(rt, v);
            }
            40 | 41 | 43 => {
                let a = self.addr(op);
                let v = self.r(rt);
                self.store(a, v, [0, 2, 0, 4][(op >> 26 & 3) as usize]);
            }
            42 | 46 => {
                let a = self.addr(op);
                let al = self.b.ins().band_imm_u(a, 0xFFFF_FFFC);
                let w = self.load(al, 4, I32);
                let k = self.b.ins().ishl_imm_u(a, 3);
                let k = self.b.ins().band_imm_u(k, 24);
                let t = self.r(rt);
                let ones = self.k(u32::MAX);
                let v = if op >> 26 == 42 {
                    let l = self.b.ins().bxor_imm_u(k, 24);
                    let lo = self.b.ins().ushr(t, l);
                    let m = self.b.ins().ushr(ones, l);
                    let keep = self.b.ins().band_not(w, m);
                    self.b.ins().bor(lo, keep)
                } else {
                    let hi = self.b.ins().ishl(t, k);
                    let m = self.b.ins().ishl(ones, k);
                    let keep = self.b.ins().band_not(w, m);
                    self.b.ins().bor(hi, keep)
                };
                self.store(al, v, 4);
            }
            49 => {
                let a = self.addr(op);
                let v = self.load(a, 4, F32);
                self.set_f(rt, v);
            }
            56 => {
                let a = self.addr(op);
                let v = self.r(rt);
                let ll = self.ld(I32, O_LL);
                let (yes, done) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(ll, yes, &[], done, &[]);
                self.b.switch_to_block(yes);
                self.store(a, v, 4);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(done);
                self.set(rt, ll);
            }
            57 => {
                let a = self.addr(op);
                let v = self.f(rt);
                self.store(a, v, 4);
            }
            50 | 58 => {
                let a = self.vaddr(op);
                let off = O_V + 4 * vfpu::reg((rt | (op & 3) << 5) as usize) as i32;
                if op >> 26 == 50 {
                    let v = self.load(a, 4, F32);
                    self.st(v, off);
                } else {
                    let v = self.ld(F32, off);
                    self.store(a, v, 4);
                }
            }
            54 | 62 => self.quad(op),
            53 | 61 => {
                let a = self.vaddr(op);
                let (s, c) = (self.sig_load, self.ctx);
                let o = self.k(op);
                self.call(s, H_LVLR, &[c, a, o]);
            }
            24 | 25 | 27 | 52 | 55 | 60 => self.vfpu_op(op),
            _ => {}
        }
    }

    fn vaddr(&mut self, op: u32) -> Value {
        let b = self.r(op >> 21);
        self.b.ins().iadd_imm_s(b, (op & 0xFFFC) as u16 as i16 as i64)
    }

    /// lv.q, sv.q.
    fn quad(&mut self, op: u32) {
        let a = self.vaddr(op);
        let regs = vfpu::vec(((op >> 16 & 31) | (op & 1) << 5) as usize, 4);
        let contig = (0..4).all(|i| regs[i] == regs[0] + i);
        let store = op >> 26 == 62;
        let f = MemFlagsData::new().with_notrap();
        let (s, c) = (self.sig_load, self.ctx);
        let (ok, p) = if self.mode.verify && store { (self.k(0), self.ctx) } else { self.direct(a) };
        let (fast, slow, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        for (blk, base) in [(fast, p), (slow, c)] {
            self.b.switch_to_block(blk);
            let is_slow = blk == slow;
            let off = if is_slow { O_TMP } else { 0 };
            if is_slow && !store {
                let w = self.k(0);
                self.call(s, H_QUAD, &[c, a, w]);
            }
            if contig {
                if store {
                    let v = self.ld(F32X4, O_V + 4 * regs[0] as i32);
                    self.b.ins().store(f, v, base, off);
                } else {
                    let v = self.b.ins().load(F32X4, f, base, off);
                    self.st(v, O_V + 4 * regs[0] as i32);
                }
            } else {
                for (i, r) in regs.iter().enumerate() {
                    let ro = O_V + 4 * *r as i32;
                    if store {
                        let v = self.ld(I32, ro);
                        self.b.ins().store(f, v, base, off + 4 * i as i32);
                    } else {
                        let v = self.b.ins().load(I32, f, base, off + 4 * i as i32);
                        self.st(v, ro);
                    }
                }
            }
            if is_slow && store {
                let w = self.k(1);
                self.call(s, H_QUAD, &[c, a, w]);
            }
            self.b.ins().jump(done, &[]);
        }
        self.b.switch_to_block(done);
    }

    fn fpu_call(&mut self, kind: u32, a: Value, b: Value) -> Value {
        let (a, b) = (self.bits(a), self.bits(b));
        let k = self.k(kind);
        let (s, c) = (self.sig_fpu, self.ctx);
        self.call(s, H_FPU, &[c, k, a, b]).unwrap()
    }

    fn cop1(&mut self, op: u32, rs: u32, rt: u32) {
        let (fs, fd) = (op >> 11 & 31, op >> 6 & 31);
        match rs {
            0 => {
                let v = self.f(fs);
                let v = self.bits(v);
                self.set(rt, v);
            }
            2 => {
                let v = match fs {
                    31 => {
                        let m = self.ld(I32, O_FCR31);
                        let c = self.var(R_FC);
                        let c = self.b.ins().ishl_imm_u(c, 23);
                        self.b.ins().bor(m, c)
                    }
                    0 => self.k(0x3351),
                    _ => self.k(0),
                };
                self.set(rt, v);
            }
            4 => {
                let v = self.r(rt);
                let v = self.float(v);
                self.set_f(fs, v);
            }
            16 => {
                let k = op & 63;
                let soft = self.mode.fpu_soft;
                match k {
                    0..=4 => {
                        let a = self.f(fs);
                        let b = if k == 4 { a } else { self.f(rt) };
                        let v = if soft {
                            let v = self.fpu_call(k, a, b);
                            self.float(v)
                        } else {
                            let r = match k {
                                0 => self.b.ins().fadd(a, b),
                                1 => self.b.ins().fsub(a, b),
                                2 => self.b.ins().fmul(a, b),
                                3 => self.b.ins().fdiv(a, b),
                                _ => self.b.ins().sqrt(a),
                            };
                            // Sûr si l'exposant du résultat est entre 26 et 254 : aucun dénormalisé ne peut
                            // avoir compté, ni NaN, ni débordement. Sinon (zéro compris) : routine.
                            let i = self.bits(r);
                            let t = self.b.ins().ishl_imm_u(i, 1);
                            let t = self.b.ins().iadd_imm_s(t, -(26i64 << 24));
                            let lim = self.k(229 << 24);
                            let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, t, lim);
                            let (cold, done) = (self.b.create_block(), self.b.create_block());
                            self.b.append_block_param(done, F32);
                            self.b.set_cold_block(cold);
                            self.b.ins().brif(ok, done, &[BlockArg::Value(r)], cold, &[]);
                            self.b.switch_to_block(cold);
                            let v = self.fpu_call(k, a, b);
                            let v = self.float(v);
                            self.b.ins().jump(done, &[BlockArg::Value(v)]);
                            self.b.switch_to_block(done);
                            self.b.block_params(done)[0]
                        };
                        self.set_f(fd, v);
                    }
                    5..=7 => {
                        let a = self.f(fs);
                        let v = match k {
                            5 => self.b.ins().fabs(a),
                            6 => a,
                            _ => self.b.ins().fneg(a),
                        };
                        self.set_f(fd, v);
                    }
                    13 if !soft => {
                        let a = self.f(fs);
                        // Saturation : NaN donne 7FFFFFFF.
                        let v = self.b.ins().fcvt_to_sint_sat(I32, a);
                        let un = self.b.ins().fcmp(FloatCC::Unordered, a, a);
                        let m = self.k(0x7FFF_FFFF);
                        let v = self.b.ins().select(un, m, v);
                        let v = self.float(v);
                        self.set_f(fd, v);
                    }
                    12..=15 | 36 => {
                        let a = self.f(fs);
                        let kind = if k == 36 { FK_CVTW + 4 } else { FK_CVTW + k - 12 };
                        let v = self.fpu_call(kind, a, a);
                        let v = self.float(v);
                        self.set_f(fd, v);
                    }
                    48..=63 => {
                        let (a, b) = (self.f(fs), self.f(rt));
                        let v = if soft {
                            self.fpu_call(FK_CMP + (k & 15), a, b)
                        } else {
                            // Comparaison entière (dénormalisés exacts) : valeur absolue signée, NaN à part.
                            let (x, y) = (self.bits(a), self.bits(b));
                            let mut key = |x: Value| {
                                let sg = self.b.ins().sshr_imm_u(x, 31);
                                let m = self.b.ins().band_imm_u(x, 0x7FFF_FFFF);
                                let t = self.b.ins().bxor(m, sg);
                                self.b.ins().isub(t, sg)
                            };
                            let (ka, kb) = (key(x), key(y));
                            let un = self.b.ins().fcmp(FloatCC::Unordered, a, b);
                            let cc = match k & 6 {
                                2 => Some(IntCC::Equal),
                                4 => Some(IntCC::SignedLessThan),
                                6 => Some(IntCC::SignedLessThanOrEqual),
                                _ => None,
                            };
                            let r = match cc {
                                Some(cc) => {
                                    let c = self.b.ins().icmp(cc, ka, kb);
                                    self.b2i(c)
                                }
                                None => self.k(0),
                            };
                            let nan = self.k(k & 1);
                            self.b.ins().select(un, nan, r)
                        };
                        self.set_var(R_FC, v);
                    }
                    _ => {}
                }
            }
            20 if op & 63 == 32 => {
                let a = self.f(fs);
                let v = if self.mode.fpu_soft {
                    let v = self.fpu_call(FK_CVTS, a, a);
                    self.float(v)
                } else {
                    let i = self.bits(a);
                    self.b.ins().fcvt_from_sint(F32, i)
                };
                self.set_f(fd, v);
            }
            _ => {}
        }
    }

    // --- VFPU ---

    fn vld(&mut self, r: usize) -> Value {
        self.ld(F32, O_V + 4 * r as i32)
    }
    fn vst(&mut self, r: usize, v: Value) {
        self.hold(v, O_V + 4 * r as i32);
    }
    fn hold(&mut self, v: Value, off: i32) {
        if self.guard {
            self.held.push((off, v));
        } else {
            self.st(v, off);
        }
    }
    /// Le résultat sera refait par la routine si `c` (0 ou 1 sur 8 bits).
    fn doubt(&mut self, c: Value) {
        self.bad = Some(match self.bad {
            Some(x) => self.b.ins().bor(x, c),
            None => c,
        });
    }
    /// Résultat à refaire : NaN ; et pour un produit ou un quotient, le plus petit normalisé (arrondi).
    fn check(&mut self, v: Value, mul: bool) {
        let t = self.b.func.dfg.value_type(v);
        let u = self.b.ins().fcmp(FloatCC::Unordered, v, v);
        if t == F32 {
            self.doubt(u);
            if mul {
                let i = self.bits(v);
                let m = self.b.ins().band_imm_u(i, 0x7FFF_FFFF);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, m, 0x0080_0000);
                self.doubt(c);
            }
            return;
        }
        let mut w = u;
        if mul {
            let i = self.b.ins().bitcast(I32X4, MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little), v);
            let (m, n) = (self.k(0x7FFF_FFFF), self.k(0x0080_0000));
            let (m, n) = (self.b.ins().splat(I32X4, m), self.b.ins().splat(I32X4, n));
            let a = self.b.ins().band(i, m);
            let c = self.b.ins().icmp(IntCC::Equal, a, n);
            w = self.b.ins().bor(w, c);
        }
        let c = self.b.ins().vany_true(w);
        self.doubt(c);
    }
    fn fk(&mut self, bits: u32) -> Value {
        self.b.ins().f32const(f32::from_bits(bits))
    }
    fn vfpu_call(&mut self, op: u32) {
        self.sync_pfx();
        let o = self.k(op);
        let (s, c) = (self.sig_op, self.ctx);
        self.call(s, if is_dot(op) { H_DOT } else { H_VFPU }, &[c, o]);
        self.pfx = Pfx::Known(PFX_DEF, true);
    }
    /// Opération en ligne, refaite par la routine si son résultat est douteux. La routine lit les préfixes
    /// `p` dans l'état et les y remet par défaut.
    fn guarded(&mut self, op: u32, p: [u32; 3], stored: bool) {
        self.guard = true;
        self.bad = None;
        self.held.clear();
        self.inline(op, p);
        self.guard = false;
        let held = std::mem::take(&mut self.held);
        let Some(bad) = self.bad.take() else {
            for (off, v) in held {
                self.st(v, off);
            }
            return;
        };
        let (cold, ok, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(cold);
        self.b.ins().brif(bad, cold, &[], ok, &[]);
        self.b.switch_to_block(cold);
        if !stored {
            self.store_pfx(p);
        }
        let o = self.k(op);
        let (s, c) = (self.sig_op, self.ctx);
        self.call(s, H_VFPU, &[c, o]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(ok);
        for (off, v) in held {
            self.st(v, off);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    fn vfpu_op(&mut self, op: u32) {
        if op >> 26 == 55 && (op >> 24) & 3 < 3 {
            let k = ((op >> 24) & 3) as usize;
            let v = op & if k == 2 { 0xFFF } else { 0xF_FFFF };
            match self.pfx {
                Pfx::Known(mut p, _) => {
                    p[k] = v;
                    self.pfx = Pfx::Known(p, false);
                }
                Pfx::Unknown => {
                    let c = self.k(v);
                    self.st(c, O_VC + 4 * k as i32);
                    let one = self.k(1);
                    self.st(one, O_PFX);
                }
            }
            return;
        }
        if !self.can_inline(op) {
            return self.vfpu_call(op);
        }
        let p = match self.pfx {
            Pfx::Known(p, _) => p,
            Pfx::Unknown => {
                // Préfixe posé avant ce bloc : cas rare, par la routine partagée.
                let z = self.ld(I32, O_PFX);
                let (slow, fast, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
                self.b.set_cold_block(slow);
                self.b.ins().brif(z, slow, &[], fast, &[]);
                self.b.switch_to_block(slow);
                self.vfpu_call(op);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(fast);
                self.guarded(op, PFX_DEF, true);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(done);
                self.pfx = Pfx::Known(PFX_DEF, true);
                return;
            }
        };
        if !self.can_prefix(op, p) {
            return self.vfpu_call(op);
        }
        let stored = matches!(self.pfx, Pfx::Known(_, true)) && p == PFX_DEF;
        self.guarded(op, p, stored);
        // Les préfixes par défaut ne sont rangés que si l'état en tient d'autres.
        self.pfx = Pfx::Known(PFX_DEF, stored);
    }

    /// Opération traduite en ligne (sinon routine partagée).
    fn can_inline(&self, op: u32) -> bool {
        let n = vfpu::size(op);
        match op >> 26 {
            24 => matches!((op >> 23) & 7, 0 | 1 | 7),
            25 => matches!((op >> 23) & 7, 0 | 2 | 5),
            27 => match (op >> 23) & 7 {
                0 => matches!(op & 15, 0..=8 | 12),
                2 | 3 | 6 | 7 => true,
                _ => false,
            },
            52 => match (op >> 21) & 31 {
                0 => matches!((op >> 16) & 31, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 16 | 17 | 22),
                3 => (op >> 16) & 31 < 20,
                20 => true,
                21 => (op >> 16) & 7 < 7,
                _ => false,
            },
            55 => true,
            60 => match (op >> 21) & 31 {
                16..=19 => n > 1,
                28 => matches!((op >> 16) & 15, 0 | 3 | 6 | 7) && n > 1,
                _ => false,
            },
            _ => false,
        }
    }

    /// Préfixes non standard acceptés en ligne : opérations voie par voie simples.
    fn can_prefix(&self, op: u32, p: [u32; 3]) -> bool {
        if p == PFX_DEF {
            return true;
        }
        let sat_mask_only = (0..4).all(|i| (p[2] >> (2 * i)) & 3 != 2);
        if !sat_mask_only {
            return false;
        }
        // Voie hors du vecteur : résultat nul, par la routine partagée.
        let n = vfpu::size(op);
        if vfpu::invalid(p[0], n) | vfpu::invalid(p[1], n) != 0 {
            return false;
        }
        match op >> 26 {
            24 => matches!((op >> 23) & 7, 0 | 1),
            25 => (op >> 23) & 7 == 0,
            27 => true,
            52 => match (op >> 21) & 31 {
                0 => (op >> 16) & 31 == 0,
                20 | 21 => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Voies d'un opérande, préfixe appliqué ; hors du vecteur : None (zéro).
    fn lanes(&mut self, v: usize, n: usize, pfx: u32) -> [Option<Value>; 4] {
        let regs = vfpu::vec(v, n);
        let mut raw: [Option<Value>; 4] = [None; 4];
        let mut out = [None; 4];
        for i in 0..4 {
            let k = ((pfx >> (2 * i)) & 3) as usize;
            let (abs, cst, neg) = ((pfx >> (8 + i)) & 1, (pfx >> (12 + i)) & 1, (pfx >> (16 + i)) & 1);
            if cst != 0 {
                let c = vfpu::CONST_PFX[k + 4 * abs as usize] ^ neg << 31;
                out[i] = Some(self.fk(c));
                continue;
            }
            if k >= n {
                if i < n {
                    out[i] = Some(self.fk(neg << 31));
                }
                continue;
            }
            let x = match raw[k] {
                Some(x) => x,
                None => {
                    let x = self.vld(regs[k]);
                    raw[k] = Some(x);
                    x
                }
            };
            let x = if abs != 0 { self.b.ins().fabs(x) } else { x };
            out[i] = Some(if neg != 0 { self.b.ins().fneg(x) } else { x });
        }
        out
    }
    fn sat(&mut self, v: Value, mode: u32) -> Value {
        if mode != 1 && mode != 3 {
            return v;
        }
        // Sur les bits : un NaN reste tel quel, un dénormalisé positif aussi.
        let i = self.bits(v);
        let one = self.k(0x3F80_0000);
        let z = self.k(0);
        let m = self.b.ins().band_imm_u(i, 0x7FFF_FFFF);
        let r = if mode == 1 {
            let t = self.b.ins().smin(i, one);
            self.b.ins().smax(t, z)
        } else {
            let t = self.b.ins().umin(m, one);
            let sg = self.b.ins().band_imm_u(i, 0x8000_0000);
            self.b.ins().bor(t, sg)
        };
        let inf = self.k(0x7F80_0000);
        let nan = self.b.ins().icmp(IntCC::UnsignedGreaterThan, m, inf);
        let r = self.b.ins().select(nan, i, r);
        self.float(r)
    }
    fn put(&mut self, v: usize, n: usize, o: &[Value], pd: u32) {
        let regs = vfpu::vec(v, n);
        for i in 0..n {
            if (pd >> (8 + i)) & 1 == 0 {
                let x = self.sat(o[i], (pd >> (2 * i)) & 3);
                self.vst(regs[i], x);
            }
        }
    }
    fn contig(v: usize, n: usize) -> Option<usize> {
        let r = vfpu::vec(v, n);
        (n == 4 && (0..4).all(|i| r[i] == r[0] + i)).then_some(r[0])
    }
    fn qld(&mut self, r: usize) -> Value {
        self.ld(F32X4, O_V + 4 * r as i32)
    }
    fn qst(&mut self, r: usize, v: Value) {
        self.hold(v, O_V + 4 * r as i32);
    }
    fn lane_op(&mut self, k: u32, a: Value, b: Value) -> Value {
        match k {
            0 => self.b.ins().fadd(a, b),
            1 => self.b.ins().fsub(a, b),
            2 => self.b.ins().fmul(a, b),
            3 => self.b.ins().fdiv(a, b),
            _ => {
                // Choix sur les bits (dénormalisés gardés) ; un NaN se compare autrement : routine.
                let c = self.b.ins().fcmp(if k == 4 { FloatCC::LessThan } else { FloatCC::GreaterThan }, a, b);
                let u = self.b.ins().fcmp(FloatCC::Unordered, a, b);
                self.doubt(u);
                let (x, y) = (self.bits(a), self.bits(b));
                let r = self.b.ins().select(c, x, y);
                self.float(r)
            }
        }
    }
    /// Opération à deux opérandes, voie par voie (ou sur quatre voies contiguës).
    fn map2(&mut self, op: u32, k: u32, p: [u32; 3]) {
        let n = vfpu::size(op);
        let (vd, vs, vt) = ((op & 127) as usize, (op >> 8 & 127) as usize, (op >> 16 & 127) as usize);
        if p == PFX_DEF && k <= 3 {
            if let (Some(d), Some(s), Some(t)) = (Self::contig(vd, n), Self::contig(vs, n), Self::contig(vt, n)) {
                let (a, b) = (self.qld(s), self.qld(t));
                let v = self.lane_op(k, a, b);
                self.check(v, k >= 2);
                return self.qst(d, v);
            }
        }
        let (a, b) = (self.lanes(vs, n, p[0]), self.lanes(vt, n, p[1]));
        let o: Vec<Value> = (0..n).map(|i| self.lane_op(k, a[i].unwrap(), b[i].unwrap())).collect();
        if k < 4 {
            for &v in &o {
                self.check(v, k >= 2);
            }
        }
        self.put(vd, n, &o, p[2]);
    }
    fn inline(&mut self, op: u32, p: [u32; 3]) {
        let n = vfpu::size(op);
        let (vd, vs, vt) = ((op & 127) as usize, (op >> 8 & 127) as usize, (op >> 16 & 127) as usize);
        match op >> 26 {
            24 => match (op >> 23) & 7 {
                0 => self.map2(op, 0, p),
                1 => self.map2(op, 1, p),
                _ => self.map2(op, 3, p),
            },
            25 => match (op >> 23) & 7 {
                0 => self.map2(op, 2, p),
                2 => {
                    let t = self.vld(vfpu::reg(vt));
                    if let (Some(d), Some(s)) = (Self::contig(vd, n), Self::contig(vs, n)) {
                        let a = self.qld(s);
                        let t = self.b.ins().splat(F32X4, t);
                        let v = self.b.ins().fmul(a, t);
                        self.check(v, true);
                        return self.qst(d, v);
                    }
                    let a = self.lanes(vs, n, 0xE4);
                    let o: Vec<Value> = (0..n).map(|i| self.b.ins().fmul(a[i].unwrap(), t)).collect();
                    for &v in &o {
                        self.check(v, true);
                    }
                    self.put(vd, n, &o, 0);
                }
                _ => {
                    // vcrs : s.yzx · t.zxy
                    let a = self.lanes(vs, n, 0xE4 & !0x3F | 0x09);
                    let b = self.lanes(vt, n, 0xE4 & !0x3F | 0x12);
                    let o: Vec<Value> = (0..n).map(|i| self.b.ins().fmul(a[i].unwrap(), b[i].unwrap())).collect();
                    for &v in &o {
                        self.check(v, true);
                    }
                    self.put(vd, n, &o, 0);
                }
            },
            27 => match (op >> 23) & 7 {
                0 => self.vcmp(op, n, vs, vt, p),
                2 => self.map2(op, 4, p),
                3 => self.map2(op, 5, p),
                k => {
                    let (a, b) = (self.lanes(vs, n, p[0]), self.lanes(vt, n, p[1]));
                    let (one, z) = (self.fk(0x3F80_0000), self.fk(0));
                    let cc = if k == 6 { FloatCC::GreaterThanOrEqual } else { FloatCC::LessThan };
                    let o: Vec<Value> = (0..n)
                        .map(|i| {
                            let c = self.b.ins().fcmp(cc, a[i].unwrap(), b[i].unwrap());
                            self.b.ins().select(c, one, z)
                        })
                        .collect();
                    self.put(vd, n, &o, p[2]);
                }
            },
            52 => match (op >> 21) & 31 {
                0 => self.unary(op, n, vd, vs, p),
                3 => {
                    let v = self.fk(vfpu::VCST[(op >> 16 & 31) as usize]);
                    self.put(vd, n, &[v; 4], 0);
                }
                20 => {
                    let a = self.lanes(vs, n, p[0]);
                    let imm = op >> 16 & 31;
                    let scale = self.b.ins().f32const(1.0 / (1u64 << imm) as f32);
                    let o: Vec<Value> = (0..n)
                        .map(|i| {
                            let v = self.bits(a[i].unwrap());
                            let v = self.b.ins().fcvt_from_sint(F32, v);
                            if imm == 0 {
                                v
                            } else {
                                self.b.ins().fmul(v, scale)
                            }
                        })
                        .collect();
                    self.put(vd, n, &o, p[2]);
                }
                _ => {
                    // vcmov
                    let a = self.lanes(vs, n, p[0]);
                    let old = self.lanes(vd, n, p[1]);
                    let cc = self.ld(I32, O_VC + 12);
                    let tf = op >> 19 & 1;
                    let imm = op >> 16 & 7;
                    let o: Vec<Value> = (0..n)
                        .map(|i| {
                            let bit = if imm < 6 { imm } else { i as u32 };
                            let c = self.b.ins().band_imm_u(cc, 1 << bit);
                            if tf == 0 {
                                self.b.ins().select(c, a[i].unwrap(), old[i].unwrap())
                            } else {
                                self.b.ins().select(c, old[i].unwrap(), a[i].unwrap())
                            }
                        })
                        .collect();
                    self.put(vd, n, &o, p[2]);
                }
            },
            55 => {
                let v = if op & 0x80_0000 != 0 { vfpu::vfim(op & 0xFFFF) } else { ((op & 0xFFFF) as i16 as f32).to_bits() };
                let v = self.fk(v);
                self.vst(vfpu::reg(vt), v);
            }
            _ => self.matrix_op(op, n, vd, vs, vt),
        }
    }

    fn vcmp(&mut self, op: u32, n: usize, vs: usize, vt: usize, p: [u32; 3]) {
        let c = op & 15;
        let a = self.lanes(vs, n, p[0]);
        let b = self.lanes(vt, n, p[1]);
        let z = self.fk(0);
        let mut bits: Vec<Value> = Vec::new();
        for i in 0..n {
            let x = a[i].unwrap();
            let y = if c == 8 || c == 12 { z } else { b[i].unwrap() };
            let v = match c {
                0 => self.k(0),
                4 => self.k(1),
                _ => {
                    let cc = match c {
                        1 | 8 => FloatCC::Equal,
                        2 => FloatCC::LessThan,
                        3 => FloatCC::LessThanOrEqual,
                        5 | 12 => FloatCC::NotEqual,
                        6 => FloatCC::GreaterThanOrEqual,
                        _ => FloatCC::GreaterThan,
                    };
                    let r = self.b.ins().fcmp(cc, x, y);
                    self.b2i(r)
                }
            };
            bits.push(v);
        }
        let (mut any, mut all) = (bits[0], bits[0]);
        let mut cc = bits[0];
        for (i, &v) in bits.iter().enumerate().skip(1) {
            any = self.b.ins().bor(any, v);
            all = self.b.ins().band(all, v);
            let s = self.b.ins().ishl_imm_u(v, i as i64);
            cc = self.b.ins().bor(cc, s);
        }
        let any = self.b.ins().ishl_imm_u(any, 4);
        let all = self.b.ins().ishl_imm_u(all, 5);
        cc = self.b.ins().bor(cc, any);
        cc = self.b.ins().bor(cc, all);
        if n < 4 {
            let old = self.ld(I32, O_VC + 12);
            let keep = self.b.ins().band_imm_u(old, (0xF & !((1i64 << n) - 1)) & 0xF);
            cc = self.b.ins().bor(cc, keep);
        }
        self.st(cc, O_VC + 12);
    }

    fn unary(&mut self, op: u32, n: usize, vd: usize, vs: usize, p: [u32; 3]) {
        let k = op >> 16 & 31;
        match k {
            0 if p == PFX_DEF => {
                if let (Some(d), Some(s)) = (Self::contig(vd, n), Self::contig(vs, n)) {
                    let v = self.qld(s);
                    return self.qst(d, v);
                }
                let (rs, rd) = (vfpu::vec(vs, n), vfpu::vec(vd, n));
                let v: Vec<Value> = (0..n).map(|i| self.vld(rs[i])).collect();
                for i in 0..n {
                    self.vst(rd[i], v[i]);
                }
            }
            0 => {
                let a = self.lanes(vs, n, p[0]);
                let o: Vec<Value> = (0..n).map(|i| a[i].unwrap()).collect();
                self.put(vd, n, &o, p[2]);
            }
            3 => {
                let m = if n == 2 { 1 } else { 3 };
                let o: Vec<Value> = (0..n).map(|i| self.fk(if i == vd & m { 0x3F80_0000 } else { 0 })).collect();
                self.put(vd, n, &o, 0);
            }
            6 | 7 => {
                let v = self.fk(if k == 7 { 0x3F80_0000 } else { 0 });
                self.put(vd, n, &[v; 4], 0);
            }
            _ => {
                let a = self.lanes(vs, n, 0xE4);
                let o: Vec<Value> = (0..n)
                    .map(|i| {
                        let x = a[i].unwrap();
                        match k {
                            1 => self.b.ins().fabs(x),
                            2 => self.b.ins().fneg(x),
                            4 => self.sat(x, 1),
                            5 => self.sat(x, 3),
                            k => self.inverse(k, x),
                        }
                    })
                    .collect();
                self.put(vd, n, &o, 0);
            }
        }
    }
    /// vrcp, vrsq et vsqrt : calcul en double, mantisse tronquée à 22 bits (plus un bit d'arrondi pour les
    /// inverses) ; zéros, infinis, NaN, négatifs et résultats trop petits par la routine.
    fn inverse(&mut self, k: u32, x: Value) -> Value {
        let i = self.bits(x);
        let ok = if k == 16 {
            let t = self.b.ins().ishl_imm_u(i, 1);
            let t = self.b.ins().iadd_imm_s(t, -(1i64 << 24));
            let lim = self.k(251 << 24);
            self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, t, lim)
        } else {
            let t = self.b.ins().iadd_imm_s(i, -0x0080_0000);
            let lim = self.k(0x7F00_0000);
            self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, t, lim)
        };
        self.doubt(ok);
        let mut d = self.b.ins().fpromote(F64, x);
        if k != 16 {
            d = self.b.ins().sqrt(d);
        }
        if k != 22 {
            let one = self.b.ins().f64const(1.0);
            d = self.b.ins().fdiv(one, d);
        }
        // Troncature à 24 bits avant la conversion, qui devient exacte.
        let w = self.b.ins().bitcast(I64, MemFlagsData::new(), d);
        let w = self.b.ins().band_imm_s(w, !((1i64 << 29) - 1));
        let d = self.b.ins().bitcast(F64, MemFlagsData::new(), w);
        let f = self.b.ins().fdemote(F32, d);
        let b = self.bits(f);
        let b = if k == 22 { b } else { self.b.ins().iadd_imm_s(b, 1) };
        let b = self.b.ins().band_imm_u(b, 0xFFFF_FFFC);
        self.float(b)
    }

    /// Voies d'une matrice : out[colonne][ligne], lues à la demande.
    fn mat(&mut self, v: usize, n: usize) -> [[Option<Value>; 4]; 4] {
        let r = vfpu::mtx(v, n);
        let mut o = [[None; 4]; 4];
        for j in 0..n {
            for i in 0..n {
                o[j][i] = Some(self.vld(r[j * 4 + i]));
            }
        }
        o
    }

    fn matrix_op(&mut self, op: u32, n: usize, vd: usize, vs: usize, vt: usize) {
        match op >> 21 & 31 {
            16..=19 => {
                let a = self.mat(vs, n);
                let t = self.vld(vfpu::reg(vt));
                let rd = vfpu::mtx(vd, n);
                let mut o = Vec::new();
                for j in 0..n {
                    for i in 0..n {
                        let v = self.b.ins().fmul(a[j][i].unwrap(), t);
                        self.check(v, true);
                        o.push((rd[j * 4 + i], v));
                    }
                }
                for (r, v) in o {
                    self.vst(r, v);
                }
            }
            _ => {
                let rd = vfpu::mtx(vd, n);
                match op >> 16 & 15 {
                    0 => {
                        let rs = vfpu::mtx(vs, n);
                        let a: Vec<Value> = (0..n * 4).map(|i| if i % 4 < n { self.vld(rs[i]) } else { self.ctx }).collect();
                        for j in 0..n {
                            for i in 0..n {
                                self.vst(rd[j * 4 + i], a[j * 4 + i]);
                            }
                        }
                    }
                    k => {
                        for j in 0..n {
                            for i in 0..n {
                                let v = self.fk(if k == 7 || (k == 3 && i == j) { 0x3F80_0000 } else { 0 });
                                self.vst(rd[j * 4 + i], v);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Opérations de la famille des produits scalaires (`vfpu::exec_dot`).
fn is_dot(op: u32) -> bool {
    match op >> 26 {
        25 => matches!((op >> 23) & 7, 1 | 4),
        52 => (op >> 21) & 31 == 2 && matches!((op >> 16) & 31, 6 | 7),
        60 => matches!((op >> 21) & 31, 0..=15 | 20..=23),
        _ => false,
    }
}
