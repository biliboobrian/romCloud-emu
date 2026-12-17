//! Recompilateur du SH-4 : une région (les blocs de base atteints depuis l'adresse de départ par des sauts à
//! cible connue et proche) devient une fonction en code machine.
//!
//! - Registres généraux et flottants, T, M, Q, PR, MAC, GBR, FPUL : valeurs SSA dans toute la région (boucles
//!   comprises), rangées dans l'état aux sorties.
//! - PR et SZ de FPSCR sont connus à la traduction (FSCHG suivi dans la région).
//! - RAM et files d'attente (store queues) lues et écrites en ligne, le reste par les routines `H_*`.
//! - Constantes des zones de littéraux repliées (surveillées comme le code).
//! - Les régions s'enchaînent par appels terminaux à travers la table de leur mode.
//! - Mode spécial (pagination, mode utilisateur, FPU interdite) : état rangé avant chaque accès, exceptions
//!   exactes, pas d'enchaînement.
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32, F32X4, F64, I16, I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::mem::offset_of;

use super::cpu::*;
use super::decode::{decode, Ins, Op, Sys};

pub const MAX_INSTRUCTIONS: usize = 256;
const WINDOW: u32 = 0x800;

// Routines (a0 : cpu).
pub const H_LOAD: usize = 0;
pub const H_STORE: usize = 1;
pub const H_PREF: usize = 2;
pub const H_CODE: usize = 3;
pub const H_SETSR: usize = 4;
pub const H_FPSCR: usize = 5;
pub const H_TRAPA: usize = 6;
pub const H_EXC: usize = 7;
pub const H_SLEEP: usize = 8;
pub const H_LDTLB: usize = 9;
pub const H_LOADX: usize = 10;
pub const H_STOREX: usize = 11;
pub const H_PREFX: usize = 12;
pub const H_CHECK: usize = 13;
pub const H_MAC: usize = 14;

const S: i32 = offset_of!(Cpu, s) as i32;
const O_R: i32 = S + offset_of!(Regs, r) as i32;
const O_RB: i32 = S + offset_of!(Regs, rb) as i32;
const O_FR: i32 = S + offset_of!(Regs, fr) as i32;
const O_XF: i32 = S + offset_of!(Regs, xf) as i32;
const O_PC: i32 = S + offset_of!(Regs, pc) as i32;
const O_SR: i32 = S + offset_of!(Regs, sr) as i32;
const O_FPSCR: i32 = S + offset_of!(Regs, fpscr) as i32;
const O_SSR: i32 = S + offset_of!(Regs, ssr) as i32;
const O_SPC: i32 = S + offset_of!(Regs, spc) as i32;
const O_SGR: i32 = S + offset_of!(Regs, sgr) as i32;
const O_DBR: i32 = S + offset_of!(Regs, dbr) as i32;
const O_VBR: i32 = S + offset_of!(Regs, vbr) as i32;
const O_RAM: i32 = offset_of!(Cpu, ram) as i32;
const O_OC: i32 = offset_of!(Cpu, oc) as i32;
const O_OC_BIT: i32 = offset_of!(Cpu, oc_bit) as i32;
const O_CODE: i32 = offset_of!(Cpu, code_map) as i32;
const O_TABLES: i32 = offset_of!(Cpu, tables) as i32;
const O_HELPERS: i32 = offset_of!(Cpu, helpers) as i32;
const O_SINCOS: i32 = offset_of!(Cpu, sincos) as i32;
const O_SQ: i32 = offset_of!(Cpu, sq) as i32;
const O_LEFT: i32 = offset_of!(Cpu, left) as i32;
const O_FAULT: i32 = offset_of!(Cpu, fault) as i32;

// Registres tenus en SSA : 0-15 généraux, 16-31 flottants, puis :
const V_T: usize = 32;
const V_PR: usize = 33;
const V_MACH: usize = 34;
const V_MACL: usize = 35;
const V_GBR: usize = 36;
const V_FPUL: usize = 37;
const V_M: usize = 38;
const V_Q: usize = 39;
const N_VARS: usize = 40;

fn slot(i: usize) -> i32 {
    S + match i {
        0..=15 => offset_of!(Regs, r) + 4 * i,
        16..=31 => offset_of!(Regs, fr) + 4 * (i - 16),
        V_T => offset_of!(Regs, t),
        V_PR => offset_of!(Regs, pr),
        V_MACH => offset_of!(Regs, mach),
        V_MACL => offset_of!(Regs, macl),
        V_GBR => offset_of!(Regs, gbr),
        V_FPUL => offset_of!(Regs, fpul),
        V_M => offset_of!(Regs, m),
        _ => offset_of!(Regs, q),
    } as i32
}
fn vty(i: usize) -> Type {
    if (16..32).contains(&i) {
        F32
    } else {
        I32
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Mode {
    pub pr: bool,
    pub sz: bool,
    /// Pagination, mode utilisateur ou FPU interdite.
    pub special: bool,
    /// Accès notés.
    pub verify: bool,
    /// Un seul bloc de base, sans enchaînement (essais).
    pub single: bool,
    /// Littéraux repliés.
    pub fold: bool,
    pub limit: usize,
}
impl Mode {
    pub fn index(&self) -> usize {
        self.pr as usize | (self.sz as usize) << 1
    }
}

type Key = (u32, bool);

struct Bb {
    at: Key,
    n: u32,
    /// Saut final à cette adresse (créneau compris dans `n`).
    branch: Option<u32>,
    /// Dernière instruction : fin de région.
    ends: bool,
    header: bool,
    idle: bool,
    cost: u32,
    writes: u64,
    dirty_in: u64,
}

pub struct Region {
    pub start: u32,
    bbs: Vec<Bb>,
    /// Adresses virtuelles lues (code et littéraux), par demi-mots.
    pub words: BTreeSet<u32>,
    pub instructions: usize,
    pub hash: u64,
    literals: HashMap<u32, u32>,
}

/// Accès au code et aux littéraux, par adresse virtuelle.
pub trait Code {
    fn word(&self, pc: u32) -> Option<u16>;
    /// Littéral de 32 bits (aligné) que l'on peut replier.
    fn literal(&self, a: u32) -> Option<u32>;
}

impl Region {
    /// Adresses connues où la région mène (et SZ) : sauts au-dehors, appels (aussi par un littéral chargé dans un
    /// registre) et leur retour, suite d'une région coupée.
    pub fn exits(&self, code: &dyn Code) -> Vec<(u32, bool)> {
        let mut v = Vec::new();
        let mut lit = [None; 16];
        for b in &self.bbs {
            let (mut pc, mut sz) = b.at;
            for _ in 0..b.n {
                let Some(i) = code.word(pc).map(decode) else { break };
                match i.op {
                    Op::MovLPc => lit[i.n as usize & 15] = code.literal((pc & !3).wrapping_add(4).wrapping_add(i.imm as u32) & !3),
                    Op::Fschg => sz = !sz,
                    _ => {}
                }
                pc = pc.wrapping_add(2);
            }
            let Some(p) = b.branch else {
                v.push((pc, sz));
                continue;
            };
            let Some(i) = code.word(p).map(decode) else { continue };
            let reg = lit[i.n as usize & 15];
            match i.op {
                Op::Bsr => v.push((p.wrapping_add(4).wrapping_add(i.imm as u32), sz)),
                Op::Jsr | Op::Jmp => v.extend(reg.map(|t| (t, sz))),
                Op::Bsrf | Op::Braf => v.extend(reg.map(|t| (p.wrapping_add(4).wrapping_add(t), sz))),
                _ => v.extend(static_target(&i, p).map(|t| (t, sz))),
            }
            if conditional(&i) || matches!(i.op, Op::Bsr | Op::Jsr | Op::Bsrf) {
                v.push((p.wrapping_add(if i.delayed() { 4 } else { 2 }), sz));
            }
        }
        v.retain(|t| !self.bbs.iter().any(|b| b.at == *t));
        v.sort_unstable();
        v.dedup();
        v
    }
}

fn static_target(i: &Ins, pc: u32) -> Option<u32> {
    match i.op {
        Op::Bt | Op::Bf | Op::Bts | Op::Bfs => Some(pc.wrapping_add(4).wrapping_add((i.imm * 2) as u32)),
        Op::Bra => Some(pc.wrapping_add(4).wrapping_add(i.imm as u32)),
        _ => None,
    }
}
fn conditional(i: &Ins) -> bool {
    matches!(i.op, Op::Bt | Op::Bf | Op::Bts | Op::Bfs)
}

fn cost(i: &Ins, pr: bool) -> u32 {
    use Op::*;
    match i.op {
        Fdiv | Fsqrt => {
            if pr {
                22
            } else {
                10
            }
        }
        Ftrv => 4,
        MacL | MacW | Fipr | Fsrra | Tas | AndB | OrB | XorB => 2,
        Fsca => 3,
        _ => 1,
    }
}

/// Registres SSA écrits et lus (au plus) par une instruction.
fn access(i: &Ins, sz: bool, pr: bool) -> (u64, u64) {
    use Op::*;
    let (n, m) = (i.n as u32, i.m as u32);
    let r = |k: u32| 1u64 << k;
    let f = |k: u32| 1u64 << (16 + (k & 15));
    let d = |k: u32| f(k & 14) | f(k | 1);
    let v4 = |k: u32| 0xFu64 << (16 + k);
    let (t, prr, mac, gbr, ful, mq) = (1u64 << V_T, 1u64 << V_PR, 1u64 << V_MACH | 1 << V_MACL, 1u64 << V_GBR, 1u64 << V_FPUL, 1u64 << V_M | 1 << V_Q);
    // Opérande de FMOV : FR, DR, ou XD (en mémoire).
    let mv = |k: u32| {
        if !sz {
            f(k)
        } else if k & 1 == 0 {
            d(k)
        } else {
            0
        }
    };
    let a = |k: u32| if pr { d(k) } else { f(k) };
    let sys = |s: Sys| match s {
        Sys::Sr => t | mq,
        Sys::Gbr => gbr,
        Sys::Mach => 1 << V_MACH,
        Sys::Macl => 1 << V_MACL,
        Sys::Pr => prr,
        Sys::Fpul => ful,
        _ => 0,
    };
    match i.op {
        Illegal | Nop | Ocbi | Ocbp | Ocbwb | Clrs | Sets | Sleep | Ldtlb | Trapa | Fschg => (0, 0),
        // Toute la banque passe par la mémoire.
        Frchg => (0, 0),
        MovI => (r(n), 0),
        MovWPc | MovLPc => (r(n), 0),
        Mova => (r(0), 0),
        Mov | SwapB | SwapW | ExtsB | ExtsW | ExtuB | ExtuW | Neg | Not => (r(n), r(m)),
        Load(_) | LoadDisp(_) => (r(n), r(m)),
        LoadInc(_) => (r(n) | r(m), r(m)),
        LoadR0(_) => (r(n), r(m) | r(0)),
        LoadGbr(_) => (r(0), gbr),
        Store(_) | StoreDisp(_) => (0, r(n) | r(m)),
        StoreDec(_) => (r(n), r(n) | r(m)),
        StoreR0(_) => (0, r(n) | r(m) | r(0)),
        StoreGbr(_) => (0, r(0) | gbr),
        MovcaL => (0, r(n) | r(0)),
        Movt => (r(n), t),
        Xtrct | Add | Sub | And | Or | Xor | Shad | Shld => (r(n), r(n) | r(m)),
        AddI | ShllN(_) | ShlrN(_) => (r(n), r(n)),
        Addc | Subc => (r(n) | t, r(n) | r(m) | t),
        Addv | Subv => (r(n) | t, r(n) | r(m)),
        Negc => (r(n) | t, r(m) | t),
        CmpEqI | TstI => (t, r(0)),
        CmpEq | CmpHs | CmpGe | CmpHi | CmpGt | CmpStr | Tst => (t, r(n) | r(m)),
        CmpPl | CmpPz => (t, r(n)),
        Div1 => (r(n) | t | mq, r(n) | r(m) | t | mq),
        Div0s => (t | mq, r(n) | r(m)),
        Div0u => (t | mq, 0),
        Dmuls | Dmulu => (mac, r(n) | r(m)),
        MulL | MulsW | MuluW => (1 << V_MACL, r(n) | r(m)),
        MacL | MacW => (mac | r(n) | r(m), mac | r(n) | r(m)),
        Dt | Shar | Shll | Shlr | Rotl | Rotr => (r(n) | t, r(n)),
        Rotcl | Rotcr => (r(n) | t, r(n) | t),
        AndI | OrI | XorI => (r(0), r(0)),
        AndB | OrB | XorB => (0, r(0) | gbr),
        TstB => (t, r(0) | gbr),
        Tas => (t, r(n)),
        Bf | Bt | Bfs | Bts => (0, t),
        Bra => (0, 0),
        Bsr => (prr, 0),
        Braf | Jmp => (0, r(n)),
        Bsrf | Jsr => (prr, r(n)),
        Rts => (0, prr),
        Rte => (0xFF | t | mq, 0),
        Clrmac => (mac, 0),
        Clrt | Sett => (t, 0),
        Pref => (0, r(n)),
        Ldc(s) => (sys(s), r(n)),
        LdcL(s) => (sys(s) | r(n), r(n)),
        Stc(s) => (r(n), sys(s)),
        StcL(s) => (r(n), r(n) | sys(s)),
        FLoad => (mv(n), r(m)),
        FLoadInc => (mv(n) | r(m), r(m)),
        FLoadR0 => (mv(n), r(m) | r(0)),
        FStore => (0, r(n) | mv(m)),
        FStoreDec => (r(n), r(n) | mv(m)),
        FStoreR0 => (0, r(n) | r(0) | mv(m)),
        Fmov => (mv(n), mv(m)),
        Fadd | Fsub | Fmul | Fdiv => (a(n), a(n) | a(m)),
        FcmpEq | FcmpGt => (t, a(n) | a(m)),
        Fmac => (f(n), f(0) | f(n) | f(m)),
        Fsts => (f(n), ful),
        Flds => (ful, f(n)),
        Float => (a(n), ful),
        Ftrc => (ful, a(n)),
        Fneg | Fabs => {
            let k = if pr { n & 14 } else { n };
            (f(k), f(k))
        }
        Fsqrt => (a(n), a(n)),
        Fsrra => (f(n), f(n)),
        Fldi0 | Fldi1 => (f(n), 0),
        Fcnvsd => (d(n), ful),
        Fcnvds => (ful, d(n)),
        Fipr => (f(n + 3), v4(n) | v4(m)),
        Fsca => (d(n), ful),
        Ftrv => (v4(n), v4(n)),
    }
}

/// Instruction sans effet hors des registres (boucles d'attente).
fn pure(i: &Ins) -> bool {
    use Op::*;
    matches!(
        i.op,
        MovI | MovWPc | MovLPc | Mova | Mov | Load(_) | LoadR0(_) | LoadDisp(_) | LoadGbr(_) | Movt | SwapB | SwapW | Xtrct | Add | AddI | CmpEqI | CmpEq | CmpHs | CmpGe | CmpHi | CmpGt | CmpPl | CmpPz | ExtsB | ExtsW | ExtuB | ExtuW | Sub | And
            | AndI | Not | Or | OrI | Tst | TstI | TstB | Xor | XorI | Shll | Shlr | ShllN(_) | ShlrN(_) | Nop | Clrt | Sett | Shad | Shld | Neg
    )
}

fn mix(h: u64, v: u64) -> u64 {
    let h = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^ h >> 29
}

/// Cherche les blocs de base de la région qui commence en `start`. None si la première instruction est illisible.
pub fn discover(code: &dyn Code, start: u32, mode: Mode) -> Option<Region> {
    code.word(start)?;
    let inside = |t: u32| !mode.single && t.wrapping_sub(start.wrapping_sub(WINDOW)) < 2 * WINDOW && code.word(t).is_some() && (!mode.special || t >> 10 == start >> 10);
    let fits = |pc: u32| !mode.special || pc >> 10 == start >> 10;
    let first: Key = (start, mode.sz);
    let mut leaders: BTreeSet<Key> = BTreeSet::from([first]);
    let mut visited: BTreeMap<Key, Ins> = BTreeMap::new();
    let mut queue = VecDeque::from([first]);
    let mut total = 0;
    while let Some((mut pc, mut sz)) = queue.pop_front() {
        while !visited.contains_key(&(pc, sz)) && total < mode.limit {
            let Some(w) = code.word(pc) else { break };
            let i = decode(w);
            visited.insert((pc, sz), i);
            total += 1;
            if i.branch() {
                let mut out = sz;
                if i.delayed() {
                    total += 1;
                    let Some(d) = code.word(pc.wrapping_add(2)) else { break };
                    out ^= decode(d).op == Op::Fschg;
                }
                let mut add = |t: u32| {
                    if inside(t) && leaders.insert((t, out)) {
                        queue.push_back((t, out));
                    }
                };
                if let Some(t) = static_target(&i, pc) {
                    add(t);
                }
                if conditional(&i) {
                    add(pc.wrapping_add(if i.delayed() { 4 } else { 2 }));
                }
                break;
            }
            if i.ends() {
                break;
            }
            sz ^= i.op == Op::Fschg;
            pc = pc.wrapping_add(2);
            if !fits(pc) {
                break;
            }
        }
    }
    leaders.retain(|l| visited.contains_key(l));
    let mut words = BTreeSet::new();
    let mut literals = HashMap::new();
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut instructions = 0;
    let mut bbs: Vec<Bb> = Vec::new();
    for &at in &leaders {
        let mut bb = Bb { at, n: 0, branch: None, ends: false, header: at == first, idle: false, cost: 0, writes: 0, dirty_in: 0 };
        let (mut pc, mut sz) = at;
        // Boucle sur elle-même qui n'attend qu'une valeur : rien d'écrit qui serve au tour suivant.
        let (mut is_pure, mut live_in) = (true, 0u64);
        loop {
            let w = code.word(pc).unwrap();
            let i = decode(w);
            words.insert(pc);
            hash = mix(hash, w as u64 | (pc as u64) << 16 | (sz as u64) << 48);
            let mut one = |bb: &mut Bb, words: &mut BTreeSet<u32>, hash: &mut u64, i: &Ins, pc: u32, sz: bool| {
                let (w, r) = access(i, sz, mode.pr);
                live_in |= r & !bb.writes;
                bb.writes |= w;
                bb.n += 1;
                bb.cost += if mode.verify { 1 } else { cost(i, mode.pr) };
                is_pure &= pure(i) || i.branch();
                let lit = match i.op {
                    Op::MovWPc => Some(pc.wrapping_add(4).wrapping_add(i.imm as u32)),
                    Op::MovLPc => Some((pc & !3).wrapping_add(4).wrapping_add(i.imm as u32)),
                    _ => None,
                };
                if let Some(a) = lit.filter(|_| mode.fold && !mode.special && !mode.verify) {
                    if let Some(v) = code.literal(a & !3) {
                        literals.insert(a & !3, v);
                        words.insert(a & !3);
                        words.insert((a & !3) + 2);
                        *hash = mix(*hash, v as u64 | (a as u64) << 32);
                    }
                }
            };
            one(&mut bb, &mut words, &mut hash, &i, pc, sz);
            if i.branch() {
                if i.delayed() {
                    let d = pc.wrapping_add(2);
                    let Some(w) = code.word(d) else {
                        // Créneau illisible : la région s'arrête avant le saut.
                        bb.n -= 1;
                        break;
                    };
                    words.insert(d);
                    hash = mix(hash, w as u64);
                    one(&mut bb, &mut words, &mut hash, &decode(w), d, sz);
                }
                bb.branch = Some(pc);
                bb.idle = is_pure && live_in & bb.writes == 0 && static_target(&i, pc) == Some(at.0) && sz == at.1;
                break;
            }
            if i.ends() {
                bb.ends = true;
                break;
            }
            sz ^= i.op == Op::Fschg;
            pc = pc.wrapping_add(2);
            if leaders.contains(&(pc, sz)) || !visited.contains_key(&(pc, sz)) {
                break;
            }
        }
        instructions += bb.n as usize;
        bbs.push(bb);
    }
    let index: HashMap<Key, usize> = bbs.iter().enumerate().map(|(i, b)| (b.at, i)).collect();
    let mut succ: Vec<Vec<usize>> = Vec::new();
    for b in &bbs {
        let mut s = Vec::new();
        // SZ à la sortie.
        let (mut pc, mut sz) = b.at;
        for _ in 0..b.n {
            sz ^= decode(code.word(pc).unwrap()).op == Op::Fschg;
            pc = pc.wrapping_add(2);
        }
        if let Some(p) = b.branch {
            let i = decode(code.word(p).unwrap());
            if let Some(&t) = static_target(&i, p).and_then(|t| index.get(&(t, sz))) {
                s.push(t);
            }
            if conditional(&i) {
                if let Some(&t) = index.get(&(p.wrapping_add(if i.delayed() { 4 } else { 2 }), sz)) {
                    s.push(t);
                }
            }
        } else if !b.ends {
            if let Some(&t) = index.get(&(pc, sz)) {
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
    hash = mix(hash, mode.index() as u64 | (mode.special as u64) << 2 | (mode.verify as u64) << 3 | (mode.fold as u64) << 4 | (mode.single as u64) << 5 | (mode.limit as u64) << 8);
    Some(Region { start, bbs, words, instructions, hash, literals })
}

fn tail_sig() -> Signature {
    let mut s = Signature::new(CallConv::Tail);
    s.params.push(AbiParam::new(I64));
    s.params.push(AbiParam::new(I32));
    s
}

/// Fonction (convention C) qui appelle une région : (état, région, adresse).
pub fn trampoline(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.extend([I64, I64, I32].map(AbiParam::new));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e = b.create_block();
    b.append_block_params_for_function_params(e);
    b.switch_to_block(e);
    let ts = b.import_signature(tail_sig());
    let (c, f, pc) = (b.block_params(e)[0], b.block_params(e)[1], b.block_params(e)[2]);
    b.ins().call_indirect(ts, f, &[c, pc]);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

struct Em<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    ram: Value,
    mode: Mode,
    vars: Vec<Variable>,
    left: Variable,
    used: u64,
    dirty: u64,
    sz: bool,
    consts: [Option<u32>; 16],
    sig2: SigRef,
    sig3: SigRef,
    sig_mac: SigRef,
    sig_tail: SigRef,
    code: &'a dyn Code,
    literals: &'a HashMap<u32, u32>,
    blocks: HashMap<Key, Block>,
    /// Adresse à reprendre si l'instruction courante lève une exception.
    exc_pc: u32,
    exit: Option<Block>,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Code, region: &Region, mode: Mode) -> Function {
    let cc = isa.default_call_conv();
    let mut func = Function::with_name_signature(UserFuncName::default(), tail_sig());
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let (ctx, at) = (b.block_params(entry)[0], b.block_params(entry)[1]);
    let mk = |b: &mut FunctionBuilder, params: &[Type], ret: Option<Type>| -> SigRef {
        let mut s = Signature::new(cc);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.extend(ret.map(AbiParam::new));
        b.import_signature(s)
    };
    let sig2 = mk(&mut b, &[I64, I32, I32], Some(I32));
    let sig3 = mk(&mut b, &[I64, I32, I32, I32], Some(I32));
    let sig_mac = mk(&mut b, &[I64, I32, I32, I32, I64], Some(I64));
    let sig_tail = b.import_signature(tail_sig());
    let fl = MemFlagsData::trusted();
    if !mode.special && !mode.single {
        // Même adresse physique atteinte par un autre segment : le répartiteur s'en charge.
        let same = b.ins().icmp_imm_u(IntCC::Equal, at, region.start as i64);
        let (ok, other) = (b.create_block(), b.create_block());
        b.set_cold_block(other);
        b.ins().brif(same, ok, &[], other, &[]);
        b.switch_to_block(other);
        b.ins().store(fl, at, ctx, O_PC);
        b.ins().return_(&[]);
        b.switch_to_block(ok);
    }
    let ram = b.ins().load(I64, fl.with_readonly(true), ctx, O_RAM);
    let mut used = 0u64;
    for bb in &region.bbs {
        let (mut pc, mut sz) = bb.at;
        for _ in 0..bb.n {
            let i = decode(code.word(pc).unwrap());
            let (w, r) = access(&i, sz, mode.pr);
            used |= w | r;
            sz ^= i.op == Op::Fschg;
            pc = pc.wrapping_add(2);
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
    let mut blocks = HashMap::new();
    for bb in &region.bbs {
        blocks.insert(bb.at, b.create_block());
    }
    b.ins().jump(blocks[&(region.start, mode.sz)], &[]);
    let mut e = Em { b, ctx, ram, mode, vars, left, used, dirty: 0, sz: mode.sz, consts: [None; 16], sig2, sig3, sig_mac, sig_tail, code, literals: &region.literals, blocks, exc_pc: 0, exit: None };
    for bb in &region.bbs {
        let blk = e.blocks[&bb.at];
        e.b.switch_to_block(blk);
        e.dirty = bb.dirty_in;
        e.sz = bb.at.1;
        e.consts = [None; 16];
        if bb.header {
            let l = e.b.use_var(left);
            let neg = e.b.ins().icmp_imm_s(IntCC::SignedLessThan, l, 0);
            let (out, cont) = (e.b.create_block(), e.b.create_block());
            e.b.set_cold_block(out);
            e.b.ins().brif(neg, out, &[], cont, &[]);
            e.b.switch_to_block(out);
            e.leave_to(bb.at.0);
            e.b.switch_to_block(cont);
        }
        e.spend(bb.cost);
        let mut pc = bb.at.0;
        let mut done = false;
        let mut n = bb.n;
        while n > 0 && Some(pc) != bb.branch {
            let i = decode(code.word(pc).unwrap());
            e.exc_pc = pc;
            if i.ends() && bb.ends && n == 1 {
                e.end_op(&i, pc, false, None);
                done = true;
                break;
            }
            e.instr(&i, pc, false);
            pc = pc.wrapping_add(2);
            n -= 1;
        }
        if done {
            continue;
        }
        match bb.branch {
            Some(p) => e.branch(p, bb.idle),
            None => e.goto(pc),
        }
    }
    if let Some(x) = e.exit {
        e.b.switch_to_block(x);
        e.b.ins().return_(&[]);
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
        debug_assert!(self.used >> i & 1 != 0, "registre {i} non prévu");
        let v = self.vars[i];
        self.b.use_var(v)
    }
    fn set_var(&mut self, i: usize, x: Value) {
        debug_assert!(self.used >> i & 1 != 0, "registre {i} non prévu");
        let v = self.vars[i];
        self.b.def_var(v, x);
        self.dirty |= 1 << i;
        if i < 16 {
            self.consts[i] = None;
        }
    }
    fn r(&mut self, i: usize) -> Value {
        match self.consts[i] {
            Some(c) => self.k(c),
            None => self.var(i),
        }
    }
    fn set(&mut self, i: usize, v: Value) {
        self.set_var(i, v);
    }
    fn set_const(&mut self, i: usize, c: u32) {
        let v = self.k(c);
        self.set_var(i, v);
        self.consts[i] = Some(c);
    }
    fn f(&mut self, i: usize) -> Value {
        self.var(16 + i)
    }
    fn set_f(&mut self, i: usize, v: Value) {
        self.set_var(16 + i, v);
    }
    fn bits(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32, MemFlagsData::new(), v)
    }
    fn float(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32, MemFlagsData::new(), v)
    }
    fn fconst(&mut self, bits: u32) -> Value {
        let v = self.k(bits);
        self.float(v)
    }
    fn concat(&mut self, lo: Value, hi: Value) -> Value {
        let l = self.b.ins().uextend(I64, lo);
        let h = self.b.ins().uextend(I64, hi);
        let h = self.b.ins().ishl_imm_u(h, 32);
        self.b.ins().bor(h, l)
    }
    fn dr(&mut self, i: usize) -> Value {
        let (h, l) = (self.f(i & 14), self.f(i | 1));
        let (h, l) = (self.bits(h), self.bits(l));
        let v = self.concat(l, h);
        self.b.ins().bitcast(F64, MemFlagsData::new(), v)
    }
    /// Résultat en double précision, NaN ramené à celui de la console.
    fn set_dr(&mut self, i: usize, v: Value) {
        let nan = self.b.ins().fcmp(FloatCC::Unordered, v, v);
        let x = self.b.ins().bitcast(I64, MemFlagsData::new(), v);
        let q = self.b.ins().iconst(I64, NAN64 as i64);
        let x = self.b.ins().select(nan, q, x);
        let l = self.b.ins().ireduce(I32, x);
        let h = self.b.ins().ushr_imm_u(x, 32);
        let h = self.b.ins().ireduce(I32, h);
        let (h, l) = (self.float(h), self.float(l));
        self.set_f(i & 14, h);
        self.set_f(i | 1, l);
    }
    /// NaN ramené à celui de la console (les appareils en diffèrent par le signe).
    fn canon(&mut self, v: Value) -> Value {
        let nan = self.b.ins().fcmp(FloatCC::Unordered, v, v);
        let q = self.fconst(NAN32);
        self.b.ins().select(nan, q, v)
    }
    fn set_fc(&mut self, i: usize, v: Value) {
        let v = self.canon(v);
        self.set_f(i, v);
    }
    fn b2i(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn set_t(&mut self, c: Value) {
        let v = self.b2i(c);
        self.set_var(V_T, v);
    }
    fn call(&mut self, sig: SigRef, h: usize, args: &[Value]) -> Value {
        let p = self.ld(I64, O_HELPERS + 8 * h as i32);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c)[0]
    }
    fn call2(&mut self, h: usize, a: Value, b: Value) -> Value {
        let (s, c) = (self.sig2, self.ctx);
        self.call(s, h, &[c, a, b])
    }
    fn call3(&mut self, h: usize, a: Value, b: Value, d: Value) -> Value {
        let (s, c) = (self.sig3, self.ctx);
        self.call(s, h, &[c, a, b, d])
    }
    fn spend(&mut self, n: u32) {
        let left = self.left;
        let l = self.b.use_var(left);
        let l = self.b.ins().iadd_imm_s(l, -(n as i64));
        self.b.def_var(left, l);
    }
    fn save_left(&mut self) {
        let left = self.left;
        let l = self.b.use_var(left);
        self.st(l, O_LEFT);
    }
    fn load_left(&mut self) {
        let l = self.ld(I32, O_LEFT);
        let left = self.left;
        self.b.def_var(left, l);
    }

    // --- Sorties ---

    fn store_dirty(&mut self) {
        for i in 0..N_VARS {
            if self.dirty >> i & 1 != 0 && self.used >> i & 1 != 0 {
                let v = self.var(i);
                self.st(v, slot(i));
            }
        }
    }
    fn flush(&mut self) {
        self.store_dirty();
        self.save_left();
    }
    fn reload(&mut self, mask: u64) {
        for i in 0..N_VARS {
            if mask >> i & 1 != 0 && self.used >> i & 1 != 0 {
                let v = self.ld(vty(i), slot(i));
                let x = self.vars[i];
                self.b.def_var(x, v);
                if i < 16 {
                    self.consts[i] = None;
                }
            }
        }
    }
    fn leave_to(&mut self, pc: u32) {
        let v = self.k(pc);
        self.leave_dyn(v);
    }
    fn leave_dyn(&mut self, pc: Value) {
        self.flush();
        self.st(pc, O_PC);
        self.b.ins().return_(&[]);
    }
    fn chains(&self) -> bool {
        !self.mode.special && !self.mode.single
    }
    /// Suite de l'exécution en `pc` : bloc de la région, ou autre région par la table.
    fn goto(&mut self, pc: u32) {
        if let Some(&blk) = self.blocks.get(&(pc, self.sz)).filter(|_| !self.mode.single) {
            self.b.ins().jump(blk, &[]);
            return;
        }
        self.goto_out(pc);
    }
    /// Comme `goto`, hors de la région (appels : leur cible n'est pas une suite connue du bloc).
    fn goto_out(&mut self, pc: u32) {
        if !self.chains() || pc & 1 != 0 || pc >= 0xE000_0000 || pc & 0x1C00_0000 != 0x0C00_0000 {
            return self.leave_to(pc);
        }
        self.flush();
        let t = self.ld(I64, O_TABLES + 8 * (self.mode.pr as i32 | (self.sz as i32) << 1));
        let off = self.b.ins().iconst(I64, (pc & 0xFF_FFFE) as i64 * 4);
        let at = self.b.ins().iadd(t, off);
        let f = self.b.ins().load(I64, Self::fl(), at, 0);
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
        self.b.ins().return_call_indirect(s, f, &[c, pc]);
    }
    /// Adresse connue à l'exécution ; l'état est déjà rangé. `mode` : table à employer, None = lue dans FPSCR.
    fn chain_dyn(&mut self, pc: Value, mode: Option<usize>) {
        let a = self.b.ins().band_imm_u(pc, 0x1C00_0001);
        let ok = self.b.ins().icmp_imm_u(IntCC::Equal, a, 0x0C00_0000);
        let (yes, no) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(no);
        self.b.ins().brif(ok, yes, &[], no, &[]);
        self.b.switch_to_block(no);
        self.st(pc, O_PC);
        self.b.ins().return_(&[]);
        self.b.switch_to_block(yes);
        let t = match mode {
            Some(m) => self.ld(I64, O_TABLES + 8 * m as i32),
            None => {
                let f = self.ld(I32, O_FPSCR);
                let i = self.b.ins().ushr_imm_u(f, 16);
                let i = self.b.ins().band_imm_u(i, 0x18);
                let i = self.b.ins().uextend(I64, i);
                let at = self.b.ins().iadd(self.ctx, i);
                self.b.ins().load(I64, Self::fl(), at, O_TABLES)
            }
        };
        let i = self.b.ins().band_imm_u(pc, 0xFF_FFFE);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 2);
        let at = self.b.ins().iadd(t, i);
        let f = self.b.ins().load(I64, Self::fl(), at, 0);
        self.chain(f, pc);
    }
    fn goto_dyn(&mut self, pc: Value) {
        if !self.chains() {
            return self.leave_dyn(pc);
        }
        self.flush();
        let m = self.mode.pr as usize | (self.sz as usize) << 1;
        self.chain_dyn(pc, Some(m));
    }

    /// Sort si la routine vient de lever une exception (état déjà en place).
    fn check_fault(&mut self) {
        let f = self.ld(I32, O_FAULT);
        let out = match self.exit {
            Some(x) => x,
            None => {
                let x = self.b.create_block();
                self.b.set_cold_block(x);
                self.exit = Some(x);
                x
            }
        };
        let cont = self.b.create_block();
        self.b.ins().brif(f, out, &[], cont, &[]);
        self.b.switch_to_block(cont);
    }
    /// Mode spécial : état rangé, adresse de reprise posée.
    fn sync(&mut self) {
        self.flush();
        let v = self.k(self.exc_pc);
        self.st(v, O_PC);
    }
    /// Mode spécial : droit d'exécuter l'instruction (`slot` : dans un créneau).
    fn check(&mut self, i: &Ins, pc: u32, slot: bool) {
        if self.mode.special && (i.fpu() || i.privileged()) {
            self.sync();
            let w = self.k(self.code.word(pc).unwrap() as u32);
            let s = self.k(slot as u32);
            self.call2(H_CHECK, w, s);
            self.check_fault();
        }
    }

    /// Effet d'une instruction qui finit la région, état rangé. `slot` : dans un créneau.
    /// Rend false si l'adresse de reprise est déjà posée (exception).
    fn end_effect(&mut self, i: &Ins, pc: u32, slot: bool) -> bool {
        let z = self.k(0);
        match i.op {
            Op::Trapa => {
                self.flush();
                let (v, p) = (self.k(i.imm as u32), self.k(pc.wrapping_add(2)));
                self.call2(H_TRAPA, v, p);
                return false;
            }
            Op::Sleep => {
                self.flush();
                self.call2(H_SLEEP, z, z);
            }
            Op::Ldtlb => {
                self.flush();
                self.call2(H_LDTLB, z, z);
            }
            Op::Ldc(s) => {
                let v = self.r(i.n as usize);
                self.flush();
                self.call2(if s == Sys::Sr { H_SETSR } else { H_FPSCR }, v, z);
            }
            Op::LdcL(s) => {
                let a = self.r(i.n as usize);
                let v = self.load(a, 4, false, self.consts[i.n as usize]);
                let a = self.b.ins().iadd_imm_u(a, 4);
                self.set(i.n as usize, a);
                self.flush();
                self.call2(if s == Sys::Sr { H_SETSR } else { H_FPSCR }, v, z);
            }
            _ => {
                self.flush();
                let (c, p) = (self.k(if slot { E_SLOT } else { E_ILLEGAL }), self.k(self.exc_pc));
                self.call2(H_EXC, c, p);
                return false;
            }
        }
        true
    }
    /// Instruction qui finit la région ; `to` : suite si elle est dans un créneau.
    fn end_op(&mut self, i: &Ins, pc: u32, slot: bool, to: Option<Value>) {
        self.check(i, pc, slot);
        // H_SETSR pose r[0..8], T, M et Q : plus rien ne doit être rangé ensuite.
        if !self.end_effect(i, pc, slot) {
            self.b.ins().return_(&[]);
            return;
        }
        let next = match to {
            Some(v) => v,
            None => self.k(pc.wrapping_add(2)),
        };
        if self.chains() && matches!(i.op, Op::Ldc(Sys::Fpscr) | Op::LdcL(Sys::Fpscr)) {
            self.chain_dyn(next, None);
        } else {
            self.st(next, O_PC);
            self.b.ins().return_(&[]);
        }
    }

    /// Saut et créneau de retard ; finit le bloc.
    fn branch(&mut self, pc: u32, idle: bool) {
        let i = decode(self.code.word(pc).unwrap());
        self.exc_pc = pc;
        let rel = pc.wrapping_add(4);
        let n = i.n as usize;
        self.check(&i, pc, false);
        let target: Result<u32, Value>;
        let mut cond = None;
        match i.op {
            Op::Bt | Op::Bts | Op::Bf | Op::Bfs => {
                let t = self.var(V_T);
                let on = matches!(i.op, Op::Bt | Op::Bts);
                cond = Some(self.b.ins().icmp_imm_u(if on { IntCC::NotEqual } else { IntCC::Equal }, t, 0));
                target = Ok(rel.wrapping_add((i.imm * 2) as u32));
            }
            Op::Bra | Op::Bsr => target = Ok(rel.wrapping_add(i.imm as u32)),
            Op::Braf | Op::Bsrf => {
                target = match self.consts[n] {
                    Some(c) => Ok(rel.wrapping_add(c)),
                    None => {
                        let v = self.r(n);
                        Err(self.b.ins().iadd_imm_s(v, rel as i64))
                    }
                }
            }
            Op::Jmp | Op::Jsr => {
                target = match self.consts[n] {
                    Some(c) => Ok(c),
                    None => Err(self.r(n)),
                }
            }
            Op::Rts => target = Err(self.var(V_PR)),
            _ => {
                let t = self.ld(I32, O_SPC);
                let v = self.ld(I32, O_SSR);
                self.flush();
                let z = self.k(0);
                self.call2(H_SETSR, v, z);
                // Banque de registres et drapeaux changés.
                self.reload(0xFF | 1 << V_T | 1 << V_M | 1 << V_Q);
                self.consts = [None; 16];
                target = Err(t);
            }
        }
        if !i.delayed() {
            let next = pc.wrapping_add(2);
            return self.split(cond.unwrap(), target.unwrap(), next, idle);
        }
        if matches!(i.op, Op::Bsr | Op::Bsrf | Op::Jsr) {
            let v = self.k(rel);
            self.set_var(V_PR, v);
        }
        let dpc = pc.wrapping_add(2);
        let d = decode(self.code.word(dpc).unwrap());
        if d.ends() || d.slot_illegal() {
            let next = match (cond, target) {
                (Some(c), Ok(t)) => {
                    let (a, b) = (self.k(t), self.k(rel));
                    self.b.ins().select(c, a, b)
                }
                (_, Ok(t)) => self.k(t),
                (_, Err(v)) => v,
            };
            if d.slot_illegal() {
                let (c, p) = (self.k(E_SLOT), self.k(pc));
                self.flush();
                self.call2(H_EXC, c, p);
                self.b.ins().return_(&[]);
            } else {
                self.end_op(&d, dpc, true, Some(next));
            }
            return;
        }
        self.instr(&d, dpc, true);
        match (cond, target) {
            (Some(c), Ok(t)) => self.split(c, t, rel, idle),
            (_, Ok(t)) => {
                if idle {
                    self.spend(200);
                }
                if i.op == Op::Bra {
                    self.goto(t)
                } else {
                    self.goto_out(t)
                }
            }
            (_, Err(v)) => {
                if i.op == Op::Rte {
                    // SR a changé : interruptions à revoir.
                    self.leave_dyn(v)
                } else {
                    self.goto_dyn(v)
                }
            }
        }
    }
    fn split(&mut self, c: Value, t: u32, next: u32, idle: bool) {
        let (yes, no) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(c, yes, &[], no, &[]);
        self.b.switch_to_block(yes);
        let left = self.left;
        let l = self.b.use_var(left);
        if idle {
            self.spend(200);
        }
        self.goto(t);
        self.b.switch_to_block(no);
        self.b.def_var(left, l);
        self.goto(next);
    }

    // --- Mémoire ---

    fn is_ram(&mut self, a: Value) -> Value {
        let x = self.b.ins().band_imm_u(a, 0x1C00_0000);
        self.b.ins().icmp_imm_u(IntCC::Equal, x, 0x0C00_0000)
    }
    fn ram_at(&mut self, a: Value) -> Value {
        let x = self.b.ins().band_imm_u(a, 0xFF_FFFF);
        let x = self.b.ins().uextend(I64, x);
        let r = self.ram;
        self.b.ins().iadd(r, x)
    }
    /// Mémoire du cache d'opérandes : (l'adresse y tombe et elle existe, sa place).
    fn oc_at(&mut self, a: Value) -> (Value, Value) {
        let fl = Self::fl();
        let oc = self.b.ins().load(I64, fl, self.ctx, O_OC);
        let x = self.b.ins().ushr_imm_u(a, 26);
        let x = self.b.ins().icmp_imm_u(IntCC::Equal, x, 0x1F);
        let y = self.b.ins().icmp_imm_u(IntCC::NotEqual, oc, 0);
        let ok = self.b.ins().band(x, y);
        let bit = self.b.ins().load(I32, fl, self.ctx, O_OC_BIT);
        let k = self.b.ins().ushr(a, bit);
        let k = self.b.ins().band_imm_u(k, 1);
        let k = self.b.ins().ishl_imm_u(k, 12);
        let i = self.b.ins().band_imm_u(a, 0xFFF);
        let i = self.b.ins().bor(i, k);
        let i = self.b.ins().uextend(I64, i);
        (ok, self.b.ins().iadd(oc, i))
    }
    fn const_ram(&self, c: Option<u32>) -> Option<i32> {
        let c = c?;
        (c & 0x1C00_0000 == 0x0C00_0000 && c < 0xE000_0000).then_some((c & 0xFF_FFFF) as i32)
    }
    fn raw_load(&mut self, at: Value, off: i32, size: u32, signed: bool) -> Value {
        let fl = Self::fl();
        match (size, signed) {
            (1, true) => self.b.ins().sload8(I32, fl, at, off),
            (1, _) => self.b.ins().uload8(I32, fl, at, off),
            (2, true) => self.b.ins().sload16(I32, fl, at, off),
            (2, _) => self.b.ins().uload16(I32, fl, at, off),
            _ => self.b.ins().load(I32, fl, at, off),
        }
    }
    fn extend(&mut self, v: Value, size: u32, signed: bool) -> Value {
        match (size, signed) {
            (1, true) => {
                let x = self.b.ins().ireduce(I8, v);
                self.b.ins().sextend(I32, x)
            }
            (2, true) => {
                let x = self.b.ins().ireduce(I16, v);
                self.b.ins().sextend(I32, x)
            }
            _ => v,
        }
    }
    /// Lecture par une routine ; l'horloge est rangée et relue autour.
    fn slow_load(&mut self, a: Value, size: u32) -> Value {
        let s = self.k(size);
        self.save_left();
        let v = self.call2(H_LOAD, a, s);
        self.load_left();
        v
    }
    fn special_load(&mut self, a: Value, size: u32) -> Value {
        self.sync();
        let s = self.k(size);
        let v = self.call2(H_LOADX, a, s);
        self.check_fault();
        v
    }
    fn load(&mut self, a: Value, size: u32, signed: bool, known: Option<u32>) -> Value {
        if self.mode.special {
            let v = self.special_load(a, size);
            return self.extend(v, size, signed);
        }
        if self.mode.verify {
            let v = self.slow_load(a, size);
            return self.extend(v, size, signed);
        }
        if let Some(off) = self.const_ram(known) {
            let r = self.ram;
            return self.raw_load(r, off, size, signed);
        }
        if known.is_some() {
            let v = self.slow_load(a, size);
            return self.extend(v, size, signed);
        }
        let ok = self.is_ram(a);
        let (fast, slow, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.append_block_param(done, I32);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let at = self.ram_at(a);
        let v = self.raw_load(at, 0, size, signed);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(slow);
        let (ok, at) = self.oc_at(a);
        let (oc, slow) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(oc);
        self.b.set_cold_block(slow);
        self.b.ins().brif(ok, oc, &[], slow, &[]);
        self.b.switch_to_block(oc);
        let v = self.raw_load(at, 0, size, signed);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(slow);
        let v = self.slow_load(a, size);
        let v = self.extend(v, size, signed);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    /// Un ou deux flottants.
    fn load_f(&mut self, a: Value, two: bool, known: Option<u32>) -> [Value; 2] {
        let n = 1 + two as usize;
        let ram = self.const_ram(known);
        if self.mode.special || self.mode.verify || (known.is_some() && ram.is_none()) {
            let mut v = [self.ctx; 2];
            for (k, x) in v.iter_mut().enumerate().take(n) {
                let at = self.b.ins().iadd_imm_u(a, 4 * k as i64);
                let y = self.load(at, 4, false, known.map(|c| c.wrapping_add(4 * k as u32)));
                *x = self.float(y);
            }
            return v;
        }
        if let Some(off) = ram {
            let r = self.ram;
            let x = self.b.ins().load(F32, Self::fl(), r, off);
            let y = if two { self.b.ins().load(F32, Self::fl(), r, off + 4) } else { x };
            return [x, y];
        }
        let ok = self.is_ram(a);
        let (fast, slow, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        for _ in 0..n {
            self.b.append_block_param(done, F32);
        }
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let at = self.ram_at(a);
        let args: Vec<BlockArg> = (0..n).map(|k| BlockArg::Value(self.b.ins().load(F32, Self::fl(), at, 4 * k as i32))).collect();
        self.b.ins().jump(done, &args);
        self.b.switch_to_block(slow);
        let mut args = Vec::new();
        for k in 0..n {
            let at = self.b.ins().iadd_imm_u(a, 4 * k as i64);
            let v = self.slow_load(at, 4);
            args.push(BlockArg::Value(self.float(v)));
        }
        self.b.ins().jump(done, &args);
        self.b.switch_to_block(done);
        let p = self.b.block_params(done);
        [p[0], p[n - 1]]
    }
    fn slow_store(&mut self, a: Value, size: u32, v: Value) {
        let s = self.k(size);
        self.save_left();
        self.call3(H_STORE, a, v, s);
        self.load_left();
    }
    fn raw_store(&mut self, at: Value, off: i32, size: u32, v: Value) {
        let fl = Self::fl();
        match size {
            1 => self.b.ins().istore8(fl, v, at, off),
            2 => self.b.ins().istore16(fl, v, at, off),
            _ => self.b.ins().store(fl, v, at, off),
        };
    }
    /// Après une écriture en RAM : la tranche porte-t-elle du code traduit ?
    fn code_check(&mut self, a: Value, size: u32, known: Option<i32>) {
        let map = self.ld(I64, O_CODE);
        let c = match known {
            Some(off) => self.b.ins().uload8(I32, Self::fl(), map, off >> 8),
            None => {
                let i = self.b.ins().ushr_imm_u(a, 8);
                let i = self.b.ins().band_imm_u(i, 0xFFFF);
                let i = self.b.ins().uextend(I64, i);
                let at = self.b.ins().iadd(map, i);
                self.b.ins().uload8(I32, Self::fl(), at, 0)
            }
        };
        let (hit, cont) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(hit);
        self.b.ins().brif(c, hit, &[], cont, &[]);
        self.b.switch_to_block(hit);
        let s = self.k(size);
        self.save_left();
        self.call2(H_CODE, a, s);
        self.load_left();
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
    }
    /// Écrit un, ou deux (`v.len() == 2`, 32 bits chacun) mots ; `v` : I32, ou F32 (FMOV).
    fn store(&mut self, a: Value, size: u32, v: &[Value], known: Option<u32>) {
        let float = self.b.func.dfg.value_type(v[0]) == F32;
        let total = size * v.len() as u32;
        if self.mode.special || self.mode.verify || (known.is_some() && self.const_ram(known).is_none()) {
            for (k, &x) in v.iter().enumerate() {
                let x = if float { self.bits(x) } else { x };
                let at = self.b.ins().iadd_imm_u(a, 4 * k as i64);
                if self.mode.special {
                    self.sync();
                    let s = self.k(size);
                    self.call3(H_STOREX, at, x, s);
                    self.check_fault();
                } else {
                    self.slow_store(at, size, x);
                }
            }
            return;
        }
        if let Some(off) = self.const_ram(known) {
            let r = self.ram;
            for (k, &x) in v.iter().enumerate() {
                self.raw_store(r, off + 4 * k as i32, size, x);
            }
            return self.code_check(a, total, Some(off));
        }
        let ok = self.is_ram(a);
        let (fast, other, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.ins().brif(ok, fast, &[], other, &[]);
        self.b.switch_to_block(fast);
        let at = self.ram_at(a);
        for (k, &x) in v.iter().enumerate() {
            self.raw_store(at, 4 * k as i32, size, x);
        }
        self.code_check(a, total, None);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(other);
        if size == 4 {
            // File d'attente.
            let x = self.b.ins().ushr_imm_u(a, 26);
            let sq = self.b.ins().icmp_imm_u(IntCC::Equal, x, 0x38);
            let (yes, slow) = (self.b.create_block(), self.b.create_block());
            self.b.set_cold_block(slow);
            self.b.ins().brif(sq, yes, &[], slow, &[]);
            self.b.switch_to_block(yes);
            let x = self.b.ins().band_imm_u(a, if v.len() == 2 { 0x38 } else { 0x3C });
            let x = self.b.ins().uextend(I64, x);
            let at = self.b.ins().iadd(self.ctx, x);
            for (k, &x) in v.iter().enumerate() {
                self.b.ins().store(Self::fl(), x, at, O_SQ + 4 * k as i32);
            }
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(slow);
        }
        if v.len() == 1 {
            let (ok, at) = self.oc_at(a);
            let (oc, slow) = (self.b.create_block(), self.b.create_block());
            self.b.set_cold_block(slow);
            self.b.ins().brif(ok, oc, &[], slow, &[]);
            self.b.switch_to_block(oc);
            self.raw_store(at, 0, size, v[0]);
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(slow);
        }
        for (k, &x) in v.iter().enumerate() {
            let x = if float { self.bits(x) } else { x };
            let at = self.b.ins().iadd_imm_u(a, 4 * k as i64);
            self.slow_store(at, size, x);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }
    fn disp(&self, i: usize, d: u32) -> Option<u32> {
        self.consts[i].map(|c| c.wrapping_add(d))
    }
    fn sys_get(&mut self, s: Sys) -> Value {
        match s {
            Sys::Sr => {
                let v = self.ld(I32, O_SR);
                let (t, q, m) = (self.var(V_T), self.var(V_Q), self.var(V_M));
                let q = self.b.ins().ishl_imm_u(q, 8);
                let m = self.b.ins().ishl_imm_u(m, 9);
                let v = self.b.ins().bor(v, t);
                let v = self.b.ins().bor(v, q);
                self.b.ins().bor(v, m)
            }
            Sys::Gbr => self.var(V_GBR),
            Sys::Mach => self.var(V_MACH),
            Sys::Macl => self.var(V_MACL),
            Sys::Pr => self.var(V_PR),
            Sys::Fpul => self.var(V_FPUL),
            s => self.ld(I32, sys_slot(s)),
        }
    }
    fn sys_set(&mut self, s: Sys, v: Value) {
        match s {
            Sys::Gbr => self.set_var(V_GBR, v),
            Sys::Mach => self.set_var(V_MACH, v),
            Sys::Macl => self.set_var(V_MACL, v),
            Sys::Pr => self.set_var(V_PR, v),
            Sys::Fpul => self.set_var(V_FPUL, v),
            Sys::Ssr => {
                let v = self.b.ins().band_imm_u(v, 0x7000_83F3);
                self.st(v, O_SSR)
            }
            s => self.st(v, sys_slot(s)),
        }
    }

    // --- Instructions ---

    fn alu2(&mut self, n: usize, m: usize, f: impl Fn(&mut FunctionBuilder, Value, Value) -> Value) {
        let (a, b) = (self.r(n), self.r(m));
        let v = f(&mut self.b, a, b);
        self.set(n, v);
    }
    fn cmp(&mut self, cc: IntCC, n: usize, m: usize) {
        let (a, b) = (self.r(n), self.r(m));
        let c = self.b.ins().icmp(cc, a, b);
        self.set_t(c);
    }

    fn instr(&mut self, i: &Ins, pc: u32, slot: bool) {
        use Op::*;
        self.check(i, pc, slot);
        let (n, m, imm) = (i.n as usize, i.m as usize, i.imm as u32);
        match i.op {
            MovI => self.set_const(n, imm),
            MovWPc => {
                let a = pc.wrapping_add(4).wrapping_add(imm);
                match self.literals.get(&(a & !3)).copied() {
                    Some(v) => self.set_const(n, (v >> (8 * (a & 2))) as u16 as i16 as i32 as u32),
                    None => {
                        let k = self.k(a);
                        let v = self.load(k, 2, true, Some(a));
                        self.set(n, v);
                    }
                }
            }
            MovLPc => {
                let a = (pc & !3).wrapping_add(4).wrapping_add(imm);
                match self.literals.get(&a).copied() {
                    Some(v) => self.set_const(n, v),
                    None => {
                        let k = self.k(a);
                        let v = self.load(k, 4, false, Some(a));
                        self.set(n, v);
                    }
                }
            }
            Mova => self.set_const(0, (pc & !3).wrapping_add(4).wrapping_add(imm)),
            Mov => {
                let c = self.consts[m];
                let v = self.r(m);
                self.set(n, v);
                self.consts[n] = c;
            }
            Load(z) => {
                let a = self.r(m);
                let v = self.load(a, z as u32, true, self.consts[m]);
                self.set(n, v);
            }
            LoadInc(z) => {
                let a = self.r(m);
                let v = self.load(a, z as u32, true, self.consts[m]);
                let c = self.disp(m, z as u32);
                let a = self.b.ins().iadd_imm_u(a, z as i64);
                self.set(m, a);
                self.consts[m] = c;
                self.set(n, v);
            }
            LoadR0(z) => {
                let (a, b) = (self.r(m), self.r(0));
                let a = self.b.ins().iadd(a, b);
                let v = self.load(a, z as u32, true, None);
                self.set(n, v);
            }
            LoadDisp(z) => {
                let a = self.r(m);
                let a = self.b.ins().iadd_imm_u(a, imm as i64);
                let v = self.load(a, z as u32, true, self.disp(m, imm));
                self.set(n, v);
            }
            LoadGbr(z) => {
                let a = self.var(V_GBR);
                let a = self.b.ins().iadd_imm_u(a, imm as i64);
                let v = self.load(a, z as u32, true, None);
                self.set(0, v);
            }
            Store(z) => {
                let (a, v) = (self.r(n), self.r(m));
                self.store(a, z as u32, &[v], self.consts[n]);
            }
            StoreDec(z) => {
                let a = self.r(n);
                let a = self.b.ins().iadd_imm_s(a, -(z as i64));
                let v = self.r(m);
                let c = self.disp(n, (z as u32).wrapping_neg());
                self.store(a, z as u32, &[v], c);
                self.set(n, a);
                self.consts[n] = c;
            }
            StoreR0(z) => {
                let (a, b, v) = (self.r(n), self.r(0), self.r(m));
                let a = self.b.ins().iadd(a, b);
                self.store(a, z as u32, &[v], None);
            }
            StoreDisp(z) => {
                let (a, v) = (self.r(n), self.r(m));
                let a = self.b.ins().iadd_imm_u(a, imm as i64);
                self.store(a, z as u32, &[v], self.disp(n, imm));
            }
            StoreGbr(z) => {
                let (a, v) = (self.var(V_GBR), self.r(0));
                let a = self.b.ins().iadd_imm_u(a, imm as i64);
                self.store(a, z as u32, &[v], None);
            }
            MovcaL => {
                let (a, v) = (self.r(n), self.r(0));
                self.store(a, 4, &[v], self.consts[n]);
            }
            Movt => {
                let t = self.var(V_T);
                self.set(n, t);
            }
            SwapB => {
                let v = self.r(m);
                let hi = self.b.ins().band_imm_u(v, 0xFFFF_0000);
                let a = self.b.ins().ushr_imm_u(v, 8);
                let a = self.b.ins().band_imm_u(a, 0xFF);
                let b = self.b.ins().band_imm_u(v, 0xFF);
                let b = self.b.ins().ishl_imm_u(b, 8);
                let x = self.b.ins().bor(hi, a);
                let x = self.b.ins().bor(x, b);
                self.set(n, x);
            }
            SwapW => {
                let v = self.r(m);
                let x = self.b.ins().rotl_imm_u(v, 16);
                self.set(n, x);
            }
            Xtrct => {
                let (a, b) = (self.r(m), self.r(n));
                let a = self.b.ins().ishl_imm_u(a, 16);
                let b = self.b.ins().ushr_imm_u(b, 16);
                let x = self.b.ins().bor(a, b);
                self.set(n, x);
            }
            Add => {
                let c = self.consts[n].zip(self.consts[m]).map(|(a, b)| a.wrapping_add(b));
                self.alu2(n, m, |b, x, y| b.ins().iadd(x, y));
                self.consts[n] = c;
            }
            AddI => {
                let c = self.disp(n, imm);
                let a = self.r(n);
                let v = self.b.ins().iadd_imm_s(a, imm as i32 as i64);
                self.set(n, v);
                self.consts[n] = c;
            }
            Sub => self.alu2(n, m, |b, x, y| b.ins().isub(x, y)),
            And => self.alu2(n, m, |b, x, y| b.ins().band(x, y)),
            Or => self.alu2(n, m, |b, x, y| b.ins().bor(x, y)),
            Xor => self.alu2(n, m, |b, x, y| b.ins().bxor(x, y)),
            AndI | OrI | XorI => {
                let a = self.r(0);
                let v = match i.op {
                    AndI => self.b.ins().band_imm_u(a, imm as i64),
                    OrI => self.b.ins().bor_imm_u(a, imm as i64),
                    _ => self.b.ins().bxor_imm_u(a, imm as i64),
                };
                self.set(0, v);
            }
            Not => {
                let v = self.r(m);
                let v = self.b.ins().bnot(v);
                self.set(n, v);
            }
            Neg => {
                let v = self.r(m);
                let v = self.b.ins().ineg(v);
                self.set(n, v);
            }
            Addc => {
                let (a, b, t) = (self.r(n), self.r(m), self.var(V_T));
                let s = self.b.ins().iadd(a, b);
                let c1 = self.b.ins().icmp(IntCC::UnsignedLessThan, s, a);
                let v = self.b.ins().iadd(s, t);
                let c2 = self.b.ins().icmp(IntCC::UnsignedLessThan, v, s);
                let c = self.b.ins().bor(c1, c2);
                self.set(n, v);
                self.set_t(c);
            }
            Subc | Negc => {
                let (a, b, t) = (if i.op == Subc { self.r(n) } else { self.k(0) }, self.r(m), self.var(V_T));
                let s = self.b.ins().isub(a, b);
                let c1 = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
                let v = self.b.ins().isub(s, t);
                let c2 = self.b.ins().icmp(IntCC::UnsignedLessThan, s, t);
                let c = self.b.ins().bor(c1, c2);
                self.set(n, v);
                self.set_t(c);
            }
            Addv | Subv => {
                let (a, b) = (self.r(n), self.r(m));
                let (v, y) = if i.op == Addv {
                    let v = self.b.ins().iadd(a, b);
                    (v, self.b.ins().bxor(b, v))
                } else {
                    let v = self.b.ins().isub(a, b);
                    (v, self.b.ins().bxor(a, b))
                };
                let x = self.b.ins().bxor(a, v);
                let o = self.b.ins().band(x, y);
                let o = self.b.ins().ushr_imm_u(o, 31);
                self.set(n, v);
                self.set_var(V_T, o);
            }
            CmpEqI => {
                let a = self.r(0);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, a, imm as i64);
                self.set_t(c);
            }
            CmpEq => self.cmp(IntCC::Equal, n, m),
            CmpHs => self.cmp(IntCC::UnsignedGreaterThanOrEqual, n, m),
            CmpGe => self.cmp(IntCC::SignedGreaterThanOrEqual, n, m),
            CmpHi => self.cmp(IntCC::UnsignedGreaterThan, n, m),
            CmpGt => self.cmp(IntCC::SignedGreaterThan, n, m),
            CmpPl | CmpPz => {
                let a = self.r(n);
                let c = self.b.ins().icmp_imm_s(if i.op == CmpPl { IntCC::SignedGreaterThan } else { IntCC::SignedGreaterThanOrEqual }, a, 0);
                self.set_t(c);
            }
            CmpStr => {
                // Un octet nul dans a ^ b : (x - 0x01010101) & ~x & 0x80808080.
                let (a, b) = (self.r(n), self.r(m));
                let x = self.b.ins().bxor(a, b);
                let y = self.b.ins().iadd_imm_s(x, -0x0101_0101);
                let nx = self.b.ins().bnot(x);
                let z = self.b.ins().band(y, nx);
                let z = self.b.ins().band_imm_u(z, 0x8080_8080);
                let c = self.b.ins().icmp_imm_u(IntCC::NotEqual, z, 0);
                self.set_t(c);
            }
            Tst => {
                let (a, b) = (self.r(n), self.r(m));
                let v = if n == m { a } else { self.b.ins().band(a, b) };
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, v, 0);
                self.set_t(c);
            }
            TstI => {
                let a = self.r(0);
                let v = self.b.ins().band_imm_u(a, imm as i64);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, v, 0);
                self.set_t(c);
            }
            AndB | OrB | XorB | TstB => {
                let (g, r0) = (self.var(V_GBR), self.r(0));
                let a = self.b.ins().iadd(g, r0);
                let v = self.load(a, 1, false, None);
                match i.op {
                    TstB => {
                        let v = self.b.ins().band_imm_u(v, imm as i64);
                        let c = self.b.ins().icmp_imm_u(IntCC::Equal, v, 0);
                        self.set_t(c);
                    }
                    _ => {
                        let v = match i.op {
                            AndB => self.b.ins().band_imm_u(v, imm as i64),
                            OrB => self.b.ins().bor_imm_u(v, imm as i64),
                            _ => self.b.ins().bxor_imm_u(v, imm as i64),
                        };
                        self.store(a, 1, &[v], None);
                    }
                }
            }
            Tas => {
                let a = self.r(n);
                let c = self.consts[n];
                let v = self.load(a, 1, false, c);
                let w = self.b.ins().bor_imm_u(v, 0x80);
                self.store(a, 1, &[w], c);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, v, 0);
                self.set_t(c);
            }
            Div0u => {
                let z = self.k(0);
                for v in [V_T, V_M, V_Q] {
                    self.set_var(v, z);
                }
            }
            Div0s => {
                let (a, b) = (self.r(n), self.r(m));
                let q = self.b.ins().ushr_imm_u(a, 31);
                let mm = self.b.ins().ushr_imm_u(b, 31);
                let t = self.b.ins().bxor(q, mm);
                self.set_var(V_Q, q);
                self.set_var(V_M, mm);
                self.set_var(V_T, t);
            }
            Div1 => {
                let (a, b, t, q, mm) = (self.r(n), self.r(m), self.var(V_T), self.var(V_Q), self.var(V_M));
                let out = self.b.ins().ushr_imm_u(a, 31);
                let a = self.b.ins().ishl_imm_u(a, 1);
                let a = self.b.ins().bor(a, t);
                // Q == M : soustraction, sinon addition (masque nul ou plein appliqué au diviseur).
                let x = self.b.ins().bxor(q, mm);
                let sub = self.b.ins().iadd_imm_s(x, -1);
                let y = self.b.ins().bxor(b, sub);
                let y = self.b.ins().isub(y, sub);
                let v = self.b.ins().iadd(a, y);
                let borrow = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, v, a);
                let c = self.b.ins().select(x, carry, borrow);
                let c = self.b2i(c);
                let q = self.b.ins().bxor(out, mm);
                let q = self.b.ins().bxor(q, c);
                let t = self.b.ins().bxor(q, mm);
                let t = self.b.ins().bxor_imm_u(t, 1);
                self.set(n, v);
                self.set_var(V_Q, q);
                self.set_var(V_T, t);
            }
            Dmuls | Dmulu => {
                let (a, b) = (self.r(n), self.r(m));
                let (a, b) = if i.op == Dmuls { (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b)) } else { (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b)) };
                let p = self.b.ins().imul(a, b);
                self.set_mac(p);
            }
            MulL => {
                let (a, b) = (self.r(n), self.r(m));
                let v = self.b.ins().imul(a, b);
                self.set_var(V_MACL, v);
            }
            MulsW | MuluW => {
                let (a, b) = (self.r(n), self.r(m));
                let (a, b) = if i.op == MulsW {
                    (self.extend(a, 2, true), self.extend(b, 2, true))
                } else {
                    (self.b.ins().band_imm_u(a, 0xFFFF), self.b.ins().band_imm_u(b, 0xFFFF))
                };
                let v = self.b.ins().imul(a, b);
                self.set_var(V_MACL, v);
            }
            MacL | MacW => self.mac(i.op == MacL, n, m),
            Dt => {
                let a = self.r(n);
                let v = self.b.ins().iadd_imm_s(a, -1);
                self.set(n, v);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, v, 0);
                self.set_t(c);
            }
            ExtsB | ExtsW => {
                let v = self.r(m);
                let v = self.extend(v, if i.op == ExtsB { 1 } else { 2 }, true);
                self.set(n, v);
            }
            ExtuB | ExtuW => {
                let v = self.r(m);
                let v = self.b.ins().band_imm_u(v, if i.op == ExtuB { 0xFF } else { 0xFFFF });
                self.set(n, v);
            }
            Rotl => {
                let a = self.r(n);
                let v = self.b.ins().rotl_imm_u(a, 1);
                let t = self.b.ins().ushr_imm_u(a, 31);
                self.set(n, v);
                self.set_var(V_T, t);
            }
            Rotr => {
                let a = self.r(n);
                let v = self.b.ins().rotr_imm_u(a, 1);
                let t = self.b.ins().band_imm_u(a, 1);
                self.set(n, v);
                self.set_var(V_T, t);
            }
            Rotcl => {
                let (a, t) = (self.r(n), self.var(V_T));
                let v = self.b.ins().ishl_imm_u(a, 1);
                let v = self.b.ins().bor(v, t);
                let t = self.b.ins().ushr_imm_u(a, 31);
                self.set(n, v);
                self.set_var(V_T, t);
            }
            Rotcr => {
                let (a, t) = (self.r(n), self.var(V_T));
                let v = self.b.ins().ushr_imm_u(a, 1);
                let h = self.b.ins().ishl_imm_u(t, 31);
                let v = self.b.ins().bor(v, h);
                let t = self.b.ins().band_imm_u(a, 1);
                self.set(n, v);
                self.set_var(V_T, t);
            }
            Shar | Shlr => {
                let a = self.r(n);
                let t = self.b.ins().band_imm_u(a, 1);
                let v = if i.op == Shar { self.b.ins().sshr_imm_u(a, 1) } else { self.b.ins().ushr_imm_u(a, 1) };
                self.set(n, v);
                self.set_var(V_T, t);
            }
            Shll => {
                let a = self.r(n);
                let t = self.b.ins().ushr_imm_u(a, 31);
                let v = self.b.ins().ishl_imm_u(a, 1);
                self.set(n, v);
                self.set_var(V_T, t);
            }
            ShllN(k) => {
                let c = self.consts[n].map(|c| c << k);
                let a = self.r(n);
                let v = self.b.ins().ishl_imm_u(a, k as i64);
                self.set(n, v);
                self.consts[n] = c;
            }
            ShlrN(k) => {
                let a = self.r(n);
                let v = self.b.ins().ushr_imm_u(a, k as i64);
                self.set(n, v);
            }
            Shad | Shld => self.shift(i.op == Shad, n, m),
            Nop | Ocbi | Ocbp | Ocbwb => {}
            Clrmac => {
                let z = self.k(0);
                self.set_var(V_MACH, z);
                self.set_var(V_MACL, z);
            }
            Clrt | Sett => {
                let v = self.k((i.op == Sett) as u32);
                self.set_var(V_T, v);
            }
            Clrs | Sets => {
                let v = self.ld(I32, O_SR);
                let v = if i.op == Sets { self.b.ins().bor_imm_u(v, 2) } else { self.b.ins().band_imm_u(v, !2u32 as i64) };
                self.st(v, O_SR);
            }
            Pref => {
                let a = self.r(n);
                if self.mode.special {
                    self.sync();
                    let z = self.k(0);
                    self.call2(H_PREFX, a, z);
                    self.check_fault();
                    return;
                }
                if self.consts[n].is_some_and(|c| c >> 26 != 0x38) {
                    return;
                }
                let x = self.b.ins().ushr_imm_u(a, 26);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, x, 0x38);
                let (yes, no) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(c, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                let z = self.k(0);
                self.save_left();
                self.call2(H_PREF, a, z);
                self.load_left();
                self.b.ins().jump(no, &[]);
                self.b.switch_to_block(no);
            }
            Ldc(s) => {
                let v = self.r(n);
                self.sys_set(s, v);
            }
            LdcL(s) => {
                let a = self.r(n);
                let v = self.load(a, 4, false, self.consts[n]);
                let c = self.disp(n, 4);
                let a = self.b.ins().iadd_imm_u(a, 4);
                self.set(n, a);
                self.consts[n] = c;
                self.sys_set(s, v);
            }
            Stc(s) => {
                let v = self.sys_get(s);
                self.set(n, v);
            }
            StcL(s) => {
                let a = self.r(n);
                let a = self.b.ins().iadd_imm_s(a, -4);
                let v = self.sys_get(s);
                let c = self.disp(n, 4u32.wrapping_neg());
                self.store(a, 4, &[v], c);
                self.set(n, a);
                self.consts[n] = c;
            }
            _ => self.fpu(i),
        }
    }

    fn set_mac(&mut self, p: Value) {
        let l = self.b.ins().ireduce(I32, p);
        let h = self.b.ins().ushr_imm_u(p, 32);
        let h = self.b.ins().ireduce(I32, h);
        self.set_var(V_MACH, h);
        self.set_var(V_MACL, l);
    }
    fn mac(&mut self, long: bool, n: usize, m: usize) {
        let z = if long { 4u32 } else { 2 };
        let (an, am) = (self.r(n), self.r(m));
        let (cn, cm) = (self.consts[n], self.consts[m]);
        let b = self.load(an, z, true, cn);
        let (am, cm) = if n == m { (self.b.ins().iadd_imm_u(am, z as i64), cm.map(|c| c + z)) } else { (am, cm) };
        let a = self.load(am, z, true, cm);
        let v = self.b.ins().iadd_imm_u(an, z as i64);
        self.set(n, v);
        let v = self.b.ins().iadd_imm_u(am, z as i64);
        self.set(m, v);
        let (h, l) = (self.var(V_MACH), self.var(V_MACL));
        let acc = self.concat(l, h);
        let sr = self.ld(I32, O_SR);
        let s = self.b.ins().band_imm_u(sr, 2);
        let (sat, plain, done) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(sat);
        self.b.append_block_param(done, I64);
        self.b.ins().brif(s, sat, &[], plain, &[]);
        self.b.switch_to_block(sat);
        let k = self.k(long as u32);
        let (sig, c) = (self.sig_mac, self.ctx);
        let v = self.call(sig, H_MAC, &[c, a, b, k, acc]);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(plain);
        let (x, y) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b));
        let p = self.b.ins().imul(x, y);
        let v = self.b.ins().iadd(acc, p);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(done);
        let v = self.b.block_params(done)[0];
        self.set_mac(v);
    }
    /// SHAD, SHLD : à gauche si Rm >= 0, sinon à droite de 32 - (Rm & 31).
    fn shift(&mut self, arith: bool, n: usize, m: usize) {
        let (v, by) = (self.r(n), self.r(m));
        if let Some(c) = self.consts[m] {
            let x = if c as i32 >= 0 {
                self.b.ins().ishl_imm_u(v, (c & 31) as i64)
            } else if arith {
                self.b.ins().sshr_imm_u(v, if c & 31 == 0 { 31 } else { 32 - (c & 31) as i64 })
            } else if c & 31 == 0 {
                self.k(0)
            } else {
                self.b.ins().ushr_imm_u(v, 32 - (c & 31) as i64)
            };
            return self.set(n, x);
        }
        let k = self.b.ins().band_imm_u(by, 31);
        let left = self.b.ins().ishl(v, k);
        // 32 - k en deux temps : 1 puis 31 - k.
        let inv = self.b.ins().bxor_imm_u(k, 31);
        let right = if arith {
            let x = self.b.ins().sshr_imm_u(v, 1);
            self.b.ins().sshr(x, inv)
        } else {
            let x = self.b.ins().ushr_imm_u(v, 1);
            self.b.ins().ushr(x, inv)
        };
        let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, by, 0);
        let x = self.b.ins().select(neg, right, left);
        self.set(n, x);
    }

    // --- FPU ---

    /// Paire source de FMOV en double largeur.
    fn pair(&mut self, i: usize) -> [Value; 2] {
        let k = i & 14;
        if i & 1 == 0 {
            [self.f(k), self.f(k + 1)]
        } else {
            [self.ld(F32, O_XF + 4 * k as i32), self.ld(F32, O_XF + 4 * k as i32 + 4)]
        }
    }
    fn set_pair(&mut self, i: usize, v: [Value; 2]) {
        let k = i & 14;
        if i & 1 == 0 {
            self.set_f(k, v[0]);
            self.set_f(k + 1, v[1]);
        } else {
            self.st(v[0], O_XF + 4 * k as i32);
            self.st(v[1], O_XF + 4 * k as i32 + 4);
        }
    }
    fn fpu(&mut self, i: &Ins) {
        use Op::*;
        let (n, m) = (i.n as usize, i.m as usize);
        let dbl = self.mode.pr;
        let width = if self.sz { 8u32 } else { 4 };
        match i.op {
            FLoad | FLoadInc | FLoadR0 => {
                let mut a = self.r(m);
                let mut c = self.consts[m];
                if i.op == FLoadR0 {
                    let z = self.r(0);
                    a = self.b.ins().iadd(a, z);
                    c = None;
                }
                let v = self.load_f(a, self.sz, c);
                if self.sz {
                    self.set_pair(n, v);
                } else {
                    self.set_f(n, v[0]);
                }
                if i.op == FLoadInc {
                    let c = self.disp(m, width);
                    let a = self.b.ins().iadd_imm_u(a, width as i64);
                    self.set(m, a);
                    self.consts[m] = c;
                }
            }
            FStore | FStoreDec | FStoreR0 => {
                let mut a = self.r(n);
                let mut c = self.consts[n];
                match i.op {
                    FStoreR0 => {
                        let z = self.r(0);
                        a = self.b.ins().iadd(a, z);
                        c = None;
                    }
                    FStoreDec => {
                        a = self.b.ins().iadd_imm_s(a, -(width as i64));
                        c = self.disp(n, width.wrapping_neg());
                    }
                    _ => {}
                }
                if self.sz {
                    let p = self.pair(m);
                    self.store(a, 4, &p, c);
                } else {
                    let v = self.f(m);
                    self.store(a, 4, &[v], c);
                }
                if i.op == FStoreDec {
                    self.set(n, a);
                    self.consts[n] = c;
                }
            }
            Fmov if self.sz => {
                let v = self.pair(m);
                self.set_pair(n, v);
            }
            Fmov => {
                let v = self.f(m);
                self.set_f(n, v);
            }
            Fadd | Fsub | Fmul | Fdiv => {
                let (a, b) = if dbl { (self.dr(n), self.dr(m)) } else { (self.f(n), self.f(m)) };
                let v = match i.op {
                    Fadd => self.b.ins().fadd(a, b),
                    Fsub => self.b.ins().fsub(a, b),
                    Fmul => self.b.ins().fmul(a, b),
                    _ => self.b.ins().fdiv(a, b),
                };
                if dbl {
                    self.set_dr(n, v);
                } else {
                    self.set_fc(n, v);
                }
            }
            FcmpEq | FcmpGt => {
                let (a, b) = if dbl { (self.dr(n), self.dr(m)) } else { (self.f(n), self.f(m)) };
                let c = self.b.ins().fcmp(if i.op == FcmpEq { FloatCC::Equal } else { FloatCC::GreaterThan }, a, b);
                self.set_t(c);
            }
            Fmac => {
                let (z, a, c) = (self.f(0), self.f(m), self.f(n));
                let (z, a, c) = (self.b.ins().fpromote(F64, z), self.b.ins().fpromote(F64, a), self.b.ins().fpromote(F64, c));
                let p = self.b.ins().fmul(z, a);
                let v = self.b.ins().fadd(p, c);
                let v = self.b.ins().fdemote(F32, v);
                self.set_fc(n, v);
            }
            Fsts => {
                let v = self.var(V_FPUL);
                let v = self.float(v);
                self.set_f(n, v);
            }
            Flds => {
                let v = self.f(n);
                let v = self.bits(v);
                self.set_var(V_FPUL, v);
            }
            Float => {
                let v = self.var(V_FPUL);
                if dbl {
                    let v = self.b.ins().fcvt_from_sint(F64, v);
                    self.set_dr(n, v);
                } else {
                    let v = self.b.ins().fcvt_from_sint(F32, v);
                    self.set_f(n, v);
                }
            }
            Ftrc => {
                let v = if dbl { self.dr(n) } else { self.f(n) };
                let x = self.b.ins().fcvt_to_sint_sat(I32, v);
                let nan = self.b.ins().fcmp(FloatCC::Unordered, v, v);
                let k = self.k(0x8000_0000);
                let x = self.b.ins().select(nan, k, x);
                self.set_var(V_FPUL, x);
            }
            Fneg | Fabs => {
                let k = if dbl { n & 14 } else { n };
                let v = self.f(k);
                let v = if i.op == Fneg { self.b.ins().fneg(v) } else { self.b.ins().fabs(v) };
                self.set_f(k, v);
            }
            Fsqrt => {
                if dbl {
                    let v = self.dr(n);
                    let v = self.b.ins().sqrt(v);
                    self.set_dr(n, v);
                } else {
                    let v = self.f(n);
                    let v = self.b.ins().sqrt(v);
                    self.set_fc(n, v);
                }
            }
            Fsrra => {
                let v = self.f(n);
                let v = self.b.ins().fpromote(F64, v);
                let v = self.b.ins().sqrt(v);
                let one = self.b.ins().iconst(I64, 0x3FF0_0000_0000_0000);
                let one = self.b.ins().bitcast(F64, MemFlagsData::new(), one);
                let v = self.b.ins().fdiv(one, v);
                let v = self.b.ins().fdemote(F32, v);
                self.set_fc(n, v);
            }
            Fldi0 | Fldi1 => {
                let v = self.fconst(if i.op == Fldi0 { 0 } else { 0x3F80_0000 });
                self.set_f(n, v);
            }
            Fcnvsd => {
                let v = self.var(V_FPUL);
                let v = self.float(v);
                let v = self.b.ins().fpromote(F64, v);
                self.set_dr(n, v);
            }
            Fcnvds => {
                let v = self.dr(n);
                let v = self.b.ins().fdemote(F32, v);
                let v = self.canon(v);
                let v = self.bits(v);
                self.set_var(V_FPUL, v);
            }
            Fipr => {
                let p: [Value; 4] = std::array::from_fn(|k| {
                    let (a, b) = (self.f(n + k), self.f(m + k));
                    self.b.ins().fmul(a, b)
                });
                let x = self.b.ins().fadd(p[0], p[1]);
                let y = self.b.ins().fadd(p[2], p[3]);
                let v = self.b.ins().fadd(x, y);
                self.set_fc(n + 3, v);
            }
            Fsca => {
                let v = self.var(V_FPUL);
                let v = self.b.ins().band_imm_u(v, 0xFFFF);
                let v = self.b.ins().uextend(I64, v);
                let v = self.b.ins().ishl_imm_u(v, 3);
                let t = self.ld(I64, O_SINCOS);
                let at = self.b.ins().iadd(t, v);
                let s = self.b.ins().load(F32, Self::fl(), at, 0);
                let c = self.b.ins().load(F32, Self::fl(), at, 4);
                self.set_f(n & 14, s);
                self.set_f(n | 1, c);
            }
            Ftrv => {
                let mut p = [self.ctx; 4];
                for (k, x) in p.iter_mut().enumerate() {
                    let v = self.f(n + k);
                    let s = self.b.ins().splat(F32X4, v);
                    let col = self.ld(F32X4, O_XF + 16 * k as i32);
                    *x = self.b.ins().fmul(col, s);
                }
                let x = self.b.ins().fadd(p[0], p[1]);
                let y = self.b.ins().fadd(p[2], p[3]);
                let v = self.b.ins().fadd(x, y);
                for k in 0..4 {
                    let e = self.b.ins().extractlane(v, k as u8);
                    self.set_fc(n + k, e);
                }
            }
            Fschg => {
                let v = self.ld(I32, O_FPSCR);
                let v = self.b.ins().bxor_imm_u(v, FPSCR_SZ as i64);
                self.st(v, O_FPSCR);
                self.sz = !self.sz;
            }
            Frchg => {
                for i in 16..32 {
                    if self.dirty & self.used & 1 << i != 0 {
                        let v = self.var(i);
                        self.st(v, slot(i));
                    }
                }
                for k in (0..64).step_by(16) {
                    let (a, b) = (self.ld(F32X4, O_FR + k), self.ld(F32X4, O_XF + k));
                    self.st(b, O_FR + k);
                    self.st(a, O_XF + k);
                }
                self.reload(0xFFFF << 16);
                let v = self.ld(I32, O_FPSCR);
                let v = self.b.ins().bxor_imm_u(v, FPSCR_FR as i64);
                self.st(v, O_FPSCR);
            }
            _ => unreachable!("{:?}", i.op),
        }
    }
}

fn sys_slot(s: Sys) -> i32 {
    match s {
        Sys::Vbr => O_VBR,
        Sys::Ssr => O_SSR,
        Sys::Spc => O_SPC,
        Sys::Sgr => O_SGR,
        Sys::Dbr => O_DBR,
        Sys::Bank(i) => O_RB + 4 * i as i32,
        Sys::Fpscr => O_FPSCR,
        _ => O_R,
    }
}
