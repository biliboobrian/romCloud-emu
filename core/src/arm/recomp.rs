//! Traducteur des ARM7TDMI et ARM946E-S : une suite d'instructions d'une même page devient une fonction
//! qui rend les cycles passés (bit 31 : une demande est posée dans `pending`).
//!
//! - Registres et drapeaux en valeurs SSA pendant tout le bloc, sauts internes (boucles comprises,
//!   bornées par `budget`) et instructions conditionnelles compris.
//! - Drapeaux paresseux : le traducteur ne garde que les opérandes (`Flags`) ; ils ne sont calculés que
//!   pour un test, une sortie ou une jonction.
//! - Mémoire : table de pages (position dans l'arène) lue en ligne ; le reste par les routines `H_*`.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::decode::{self, Alu, Instr, Kind, Op2, Shift, Size, TAKEN};
use super::*;

pub const MAX_INSTRUCTIONS: usize = 32;

// Routines (processeur, a, b, c) → valeur.
/// (adresse, taille) → valeur.
pub const H_READ: usize = 0;
/// (adresse, taille, valeur) → le bloc doit sortir.
pub const H_WRITE: usize = 1;
/// (adresse, nombre) → `tmp`.
pub const H_LDM: usize = 2;
/// (adresse, nombre), valeurs dans `tmp` → le bloc doit sortir.
pub const H_STM: usize = 3;
pub const H_MRC: usize = 4;
pub const H_MCR: usize = 5;
/// (0 : lire le SPSR, 1 : l'écrire, 2 : lire le CPSR sans drapeaux, valeur).
pub const H_PSR: usize = 6;
/// Registre du mode utilisateur : (r, 0) lu, (r, 1, valeur) écrit.
pub const H_USER: usize = 7;

mod off {
    use super::Arm;
    use std::mem::offset_of;
    pub const R: i32 = offset_of!(Arm, r) as i32;
    pub const NF: i32 = offset_of!(Arm, nf) as i32;
    pub const ZF: i32 = offset_of!(Arm, zf) as i32;
    pub const C: i32 = offset_of!(Arm, c) as i32;
    pub const VF: i32 = offset_of!(Arm, vf) as i32;
    pub const Q: i32 = offset_of!(Arm, q) as i32;
    pub const T: i32 = offset_of!(Arm, t) as i32;
    pub const PENDING: i32 = offset_of!(Arm, pending) as i32;
    pub const TMP: i32 = offset_of!(Arm, tmp) as i32;
    pub const BUDGET: i32 = offset_of!(Arm, budget) as i32;
    pub const NOW: i32 = offset_of!(Arm, now) as i32;
    pub const INTERWORK: i32 = offset_of!(Arm, interwork) as i32;
    pub const READ_MAP: i32 = offset_of!(Arm, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(Arm, write_map) as i32;
    pub const WRITE8_MAP: i32 = offset_of!(Arm, write8_map) as i32;
    pub const ARENA: i32 = offset_of!(Arm, arena) as i32;
    pub const CODE_MAP: i32 = offset_of!(Arm, code_map) as i32;
    pub const HELPERS: i32 = offset_of!(Arm, helpers) as i32;
    pub const LEAD: i32 = offset_of!(Arm, lead) as i32;
    pub const AT: i32 = offset_of!(Arm, at) as i32;
    pub const WAIT: i32 = offset_of!(Arm, wait) as i32;
}

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Adresse qui suit la dernière instruction lue.
    pub end: u32,
    /// Cycles d'un passage sans détour (temps d'attente seulement, voir `Timing`).
    pub est: u32,
}

/// Temps d'attente de la région du code (GBA) : le bloc compte alors les vrais cycles du bus, préchargement
/// de la cartouche compris, au lieu de `decode::cost`. Les accès aux données lisent `Arm::wait`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Timing {
    /// Mot de code lu hors suite, puis à la suite.
    pub n: u32,
    pub s: u32,
    /// Mot de 32 bits lu dans la région (littéraux).
    pub word: u32,
    /// Code en cartouche.
    pub rom: bool,
    /// Tampon de préchargement de la cartouche en service.
    pub prefetch: bool,
    /// Bloc valable à toute adresse (celle donnée à `build_timed` doit être multiple de 4).
    pub rel: bool,
}
impl Timing {
    /// Avance la plus grande du préchargement (tampon de 8 demi-mots).
    pub fn cap(&self, thumb: bool) -> i32 {
        if thumb {
            7 * self.s as i32
        } else {
            3 * self.s as i32
        }
    }
}

/// Avance du préchargement : cycles écoulés depuis que le prochain mot de code est prêt (négatif : il
/// manque autant de cycles). Sans préchargement : 1 si le prochain mot est lu hors suite.
#[derive(Clone, Copy, PartialEq)]
enum Lead {
    Var,
    Known(i32),
}

#[derive(Clone, Copy)]
enum CSrc {

    Var,
    Val(Value),
    Const(u32),
    /// a + b = r : r < a.
    Add(Value, Value),
    /// a - b : a >= b.
    Sub(Value, Value),
}
#[derive(Clone, Copy)]
enum VSrc {
    Var,
    /// (a ^ r) & (b ^ r)
    Add(Value, Value, Value),
    /// (a ^ b) & (a ^ r)
    Sub(Value, Value, Value),
}
#[derive(Clone, Copy)]
enum Nz {
    Var,
    Val(Value),
    /// N et Z de valeurs distinctes.
    Two(Value, Value),
}
#[derive(Clone, Copy)]
struct Flags {
    nz: Nz,
    c: CSrc,
    v: VSrc,
    /// Les quatre drapeaux viennent de a - b.
    cmp: Option<(Value, Value)>,
}
const ALL_VAR: Flags = Flags { nz: Nz::Var, c: CSrc::Var, v: VSrc::Var, cmp: None };

/// Lecture des littéraux : adresse virtuelle de la page de code, position de la page dans l'arène.
pub type Literals = Option<(u32, u32)>;

struct Scan {
    list: Vec<(u32, Instr)>,
    labels: Vec<u32>,
    end: u32,
}

fn ends(i: &Instr) -> bool {
    let k = &i.kind;
    let jump = match *k {
        Kind::B { .. } | Kind::BlxImm { .. } | Kind::Bx { .. } | Kind::BlLo { .. } | Kind::Swi | Kind::Bkpt | Kind::Undef => true,
        Kind::Alu { op, rd: 15, .. } => !op.is_test(),
        Kind::Mem { load: true, rd: 15, .. } | Kind::Mem { load: true, size: Size::D, rd: 14, .. } => true,
        Kind::Multi { load: true, list, .. } => list & 0x8000 != 0 || list == 0,
        Kind::Swp { rd: 15, .. } => true,
        Kind::Msr { spsr: false, mask, .. } => mask & 0xFF != 0,
        _ => false,
    };
    // Les demandes et l'écriture du CPSR sortent toujours du bloc, même conditionnelles : la suite du
    // bloc reste atteinte par l'autre branche.
    jump && i.cond == 14
}

fn scan(code: &dyn Fn(u32) -> Option<u32>, start: u32, thumb: bool, v5: bool, limit: usize) -> Scan {
    let size = if thumb { 2 } else { 4 };
    let mut list = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    let mut pc = start;
    while list.len() < limit {
        let Some(w) = code(pc) else { break };
        let i = if thumb { decode::thumb(w, v5) } else { decode::arm(w, v5) };
        if let Kind::B { off, link: false } = i.kind {
            targets.push(pc.wrapping_add(size * 2).wrapping_add(off as u32));
        }
        list.push((pc, i));
        pc = pc.wrapping_add(size);
        if ends(&i) && !targets.contains(&pc) {
            break;
        }
    }
    let first = start;
    let last = list.last().map_or(start, |l| l.0);
    targets.retain(|&t| t >= first && t <= last && (t - first) % size == 0);
    targets.sort();
    targets.dedup();
    Scan { list, labels: targets, end: pc }
}

#[derive(Default)]
struct Uses {
    read: u32,
    written: u32,
    flags: bool,
    q: bool,
    load: bool,
    store: bool,
    store8: bool,
}

fn uses(k: &Kind, u: &mut Uses) {
    let rd_ = |u: &mut Uses, r: u8| u.read |= 1 << r;
    let wr = |u: &mut Uses, r: u8| u.written |= 1 << r;
    let op2 = |u: &mut Uses, o: Op2| match o {
        Op2::Imm(..) => {}
        Op2::Sh(r, ..) => u.read |= 1 << r,
        Op2::RegSh(r, _, s) => u.read |= 1 << r | 1 << s,
    };
    match *k {
        Kind::Alu { op, s, rd, rn, op2: o } => {
            op2(u, o);
            if !op.unary() {
                rd_(u, rn);
            }
            if !op.is_test() {
                wr(u, rd);
            }
            u.flags |= s;
            u.q |= s && rd == 15;
        }
        Kind::AddPc { rd, .. } => wr(u, rd),
        Kind::Mul { acc, s, rd, rn, rs, rm } => {
            u.read |= 1 << rs | 1 << rm;
            if acc {
                rd_(u, rn);
            }
            wr(u, rd);
            u.flags |= s;
        }
        Kind::MulLong { s, lo, hi, rs, rm, .. } => {
            u.read |= 1 << rs | 1 << rm | 1 << lo | 1 << hi;
            u.written |= 1 << lo | 1 << hi;
            u.flags |= s;
        }
        Kind::SmlaXy { rd, rn, rs, rm, .. } | Kind::SmlaW { rd, rn, rs, rm, .. } => {
            u.read |= 1 << rs | 1 << rm | 1 << rn;
            wr(u, rd);
            u.q = true;
        }
        Kind::SmlalXy { lo, hi, rs, rm, .. } => {
            u.read |= 1 << rs | 1 << rm | 1 << lo | 1 << hi;
            u.written |= 1 << lo | 1 << hi;
        }
        Kind::Clz { rd, rm } => {
            rd_(u, rm);
            wr(u, rd);
        }
        Kind::Qadd { rd, rm, rn, .. } => {
            u.read |= 1 << rm | 1 << rn;
            wr(u, rd);
            u.q = true;
        }
        Kind::Mem { load, size, rd, rn, off, wb, .. } => {
            op2(u, off);
            rd_(u, rn);
            if wb {
                wr(u, rn);
            }
            let two = if size == Size::D { 1 << (rd | 1) } else { 0 };
            if load {
                u.written |= 1 << rd | two;
                u.load = true;
            } else {
                u.read |= 1 << rd | two;
                u.store |= !matches!(size, Size::B | Size::Sb);
                u.store8 |= matches!(size, Size::B | Size::Sb);
            }
        }
        Kind::Multi { load, rn, list, wb, s, .. } => {
            rd_(u, rn);
            if wb {
                wr(u, rn);
            }
            if load {
                u.written |= list as u32;
                u.load = true;
            } else {
                u.read |= list as u32;
                u.store = true;
            }
            if s {
                // Registres de banque par les routines, l'état entier est rangé avant.
                u.read |= 0x7FFF;
                u.written |= 0x7FFF;
            }
        }
        Kind::Swp { byte, rd, rn, rm } => {
            u.read |= 1 << rn | 1 << rm;
            wr(u, rd);
            u.load = true;
            u.store |= !byte;
            u.store8 |= byte;
        }
        Kind::Mrs { rd, .. } => {
            wr(u, rd);
            u.q = true;
        }
        Kind::Msr { spsr, mask, op2: o } => {
            op2(u, o);
            if !spsr && mask >> 24 != 0 {
                u.flags = true;
                u.q = true;
            }
        }
        Kind::B { link, .. } => {
            if link {
                wr(u, 14)
            }
        }
        Kind::BlxImm { .. } => wr(u, 14),
        Kind::Bx { rm, link } => {
            rd_(u, rm);
            if link {
                wr(u, 14);
            }
        }
        Kind::BlHi { .. } => wr(u, 14),
        Kind::BlLo { .. } => {
            rd_(u, 14);
            wr(u, 14);
        }
        Kind::Mrc { rd, .. } => {
            wr(u, rd);
            u.flags |= rd == 15;
        }
        Kind::Mcr { rd, .. } => rd_(u, rd),
        Kind::Swi | Kind::Bkpt | Kind::Nop | Kind::Undef => {}
    }
}

/// L'instruction change N, Z, C ou V.
fn sets_flags(k: &Kind) -> bool {
    let mut u = Uses::default();
    uses(k, &mut u);
    u.flags
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    sig: SigRef,
    regs: [Variable; 15],
    nf: Variable,
    zf: Variable,
    cf: Variable,
    vf: Variable,
    qf: Variable,
    acc: Variable,
    cyc: u32,
    fl: Flags,
    flags_dirty: bool,
    epilogue: Block,
    read_map: Option<Value>,
    write_map: Option<Value>,
    write8_map: Option<Value>,
    arena: Value,
    code_map: Value,
    thumb: bool,
    v5: bool,
    start: u32,
    pc: u32,
    next: u32,
    lit: Literals,
    labels: Vec<(u32, Block)>,
    /// Le bloc Cranelift courant est déjà terminé.
    ended: bool,
    tm: Option<Timing>,
    /// Bloc valable à toute adresse : r15 à l'entrée.
    rel: Option<Value>,
    lead_var: Variable,
    lead: Lead,
    /// Mots de code pas encore comptés (préchargement).
    pend: u32,
    est: u32,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> Option<u32>, start: u32, thumb: bool, v5: bool, lit: Literals, limit: usize) -> Built {
    build_timed(isa, code, start, thumb, v5, lit, limit, None)
}

/// Comme `build`, avec les temps d'attente de la région du code.
#[allow(clippy::too_many_arguments)]
pub fn build_timed(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> Option<u32>, start: u32, thumb: bool, v5: bool, lit: Literals, limit: usize, tm: Option<Timing>) -> Built {
    let mut scan = scan(code, start, thumb, v5, limit);
    if tm.is_some_and(|t| t.rel) {
        scan.labels.clear();
    }
    let call_conv = isa.default_call_conv();
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let mut hs = Signature::new(call_conv);
    hs.params.extend([I64, I32, I32, I32].map(AbiParam::new));
    hs.returns.push(AbiParam::new(I32));
    let sig = b.import_signature(hs);
    let mut u = Uses::default();
    for (_, i) in &scan.list {
        uses(&i.kind, &mut u);
    }
    let regs: [Variable; 15] = std::array::from_fn(|_| b.declare_var(I32));
    let fv: [Variable; 6] = std::array::from_fn(|_| b.declare_var(I32));
    let lead_var = b.declare_var(I32);
    let t = MemFlagsData::trusted();
    let ro = MemFlagsData::trusted().with_readonly(true);
    let used = (u.read | u.written) & 0x7FFF;
    for (i, &v) in regs.iter().enumerate() {
        if used >> i & 1 != 0 {
            let x = b.ins().load(I32, t, ctx, off::R + 4 * i as i32);
            b.def_var(v, x);
        }
    }
    for (i, o) in [off::NF, off::ZF, off::C, off::VF].into_iter().enumerate() {
        let x = b.ins().load(I32, t, ctx, o);
        b.def_var(fv[i], x);
    }
    if u.q {
        let x = b.ins().load(I32, t, ctx, off::Q);
        b.def_var(fv[4], x);
    }
    let z = b.ins().iconst(I32, 0);
    b.def_var(fv[5], z);
    if tm.is_some() {
        let x = b.ins().load(I32, t, ctx, off::LEAD);
        b.def_var(lead_var, x);
    }
    let read_map = u.load.then(|| b.ins().load(I64, ro, ctx, off::READ_MAP));
    let write_map = u.store.then(|| b.ins().load(I64, ro, ctx, off::WRITE_MAP));
    let write8_map = u.store8.then(|| b.ins().load(I64, ro, ctx, off::WRITE8_MAP));
    let arena = b.ins().load(I64, ro, ctx, off::ARENA);
    let code_map = b.ins().load(I64, ro, ctx, off::CODE_MAP);
    let epilogue = b.create_block();
    b.append_block_param(epilogue, I32); // PC
    b.append_block_param(epilogue, I32); // T
    b.append_block_param(epilogue, I32); // cycles
    let labels: Vec<(u32, Block)> = scan.labels.iter().map(|&a| (a, b.create_block())).collect();
    let rel = tm.filter(|t| t.rel).map(|_| b.ins().load(I32, t, ctx, off::R + 60));
    let mut e = Emitter {
        b,
        ctx,
        sig,
        regs,
        nf: fv[0],
        zf: fv[1],
        cf: fv[2],
        vf: fv[3],
        qf: fv[4],
        acc: fv[5],
        cyc: 0,
        fl: ALL_VAR,
        flags_dirty: u.flags,
        epilogue,
        read_map,
        write_map,
        write8_map,
        arena,
        code_map,
        thumb,
        v5,
        start,
        pc: start,
        next: start,
        lit,
        labels,
        ended: false,
        tm,
        rel,
        lead_var,
        lead: Lead::Var,
        pend: 0,
        est: 0,
    };
    let size = if thumb { 2 } else { 4 };
    let n = scan.list.len();
    let mut k = 0;
    while k < n {
        let (pc, i) = scan.list[k];
        if let Some(l) = e.label(pc) {
            if !e.ended {
                e.materialize();
                e.sync_time();
                e.store_lead();
                e.sync_cycles(0);
                e.b.ins().jump(l, &[]);
            }
            e.lead = Lead::Var;
            e.pend = 0;
            e.b.switch_to_block(l);
            e.ended = false;
            e.fl = ALL_VAR;
            e.cyc = 0;
        }
        if e.ended {
            // Code jamais atteint dans ce bloc (entre un saut et une étiquette).
            k += 1;
            continue;
        }
        e.at(pc, size);
        e.est += e.estimate(&i.kind);
        if i.cond == 14 {
            e.begin(&i.kind);
            e.instr(&i.kind);
            k += 1;
            continue;
        }
        if i.cond == 15 {
            e.begin(&Kind::Nop);
            k += 1;
            continue;
        }
        // Saut conditionnel : directement vers sa cible.
        if let Kind::B { off, link: false } = i.kind {
            e.begin(&Kind::Nop);
            e.sync_time();
            let c = e.cond(i.cond);
            let target = pc.wrapping_add(size * 2).wrapping_add(off as u32);
            let taken = e.b.create_block();
            let cont = e.b.create_block();
            e.b.ins().brif(c, taken, &[], cont, &[]);
            e.b.switch_to_block(taken);
            let kept = e.lead;
            e.goto(target);
            e.b.switch_to_block(cont);
            e.ended = false;
            e.lead = kept;
            k += 1;
            continue;
        }
        // Suite d'instructions de même condition, sans étiquette ; celle qui change les drapeaux la finit.
        let mut m = k + 1;
        while m < n
            && scan.list[m].1.cond == i.cond
            && !sets_flags(&scan.list[m - 1].1.kind)
            && e.label(scan.list[m].0).is_none()
            && !matches!(scan.list[m].1.kind, Kind::B { link: false, .. })
        {
            m += 1;
        }
        let sets = sets_flags(&scan.list[m - 1].1.kind);
        let c = e.cond(i.cond);
        if sets {
            e.materialize();
        }
        if tm.is_some() {
            e.conditional(&scan.list[k..m], c, sets, size);
            k = m;
            continue;
        }
        let body = e.b.create_block();
        let skip = e.b.create_block();
        e.b.ins().brif(c, body, &[], skip, &[]);
        e.b.switch_to_block(body);
        for j in k..m {
            let (pc, i) = scan.list[j];
            e.cyc += decode::cost(&i.kind, v5);
            if !e.ended {
                e.at(pc, size);
                e.instr(&i.kind);
            }
        }
        if !e.ended {
            if sets {
                e.materialize();
            }
            e.b.ins().jump(skip, &[]);
        }
        if sets {
            e.fl = ALL_VAR;
        }
        e.b.switch_to_block(skip);
        e.ended = false;
        k = m;
    }
    if !e.ended {
        let p = e.kp(scan.end);
        let t = e.k(thumb as u32);
        e.exit(p, t, 0);
    }
    // Sortie commune.
    e.b.switch_to_block(epilogue);
    let [p, th, cy] = [0, 1, 2].map(|i| e.b.block_params(epilogue)[i]);
    for i in 0..15 {
        if u.written >> i & 1 != 0 {
            let v = e.b.use_var(e.regs[i]);
            e.b.ins().store(t, v, ctx, off::R + 4 * i as i32);
        }
    }
    e.b.ins().store(t, p, ctx, off::R + 60);
    e.b.ins().store(t, th, ctx, off::T);
    if u.flags {
        for (v, o) in [(e.nf, off::NF), (e.zf, off::ZF), (e.cf, off::C), (e.vf, off::VF)] {
            let x = e.b.use_var(v);
            e.b.ins().store(t, x, ctx, o);
        }
    }
    if u.q {
        let x = e.b.use_var(e.qf);
        e.b.ins().store(t, x, ctx, off::Q);
    }
    if tm.is_some() {
        let x = e.b.use_var(e.lead_var);
        e.b.ins().store(t, x, ctx, off::LEAD);
    }
    e.b.ins().return_(&[cy]);
    let est = e.est;
    let Emitter { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: n, end: scan.end, est }
}

impl Emitter<'_> {
    fn label(&self, pc: u32) -> Option<Block> {
        self.labels.iter().find(|l| l.0 == pc).map(|l| l.1)
    }
    fn at(&mut self, pc: u32, size: u32) {
        self.pc = pc;
        self.next = pc.wrapping_add(size);
    }
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    /// Adresse de code : constante, ou relative à l'entrée du bloc.
    fn kp(&mut self, v: u32) -> Value {
        match self.rel {
            Some(b) => {
                let d = v.wrapping_sub(self.start) as i32;
                self.b.ins().iadd_imm_s(b, d as i64)
            }
            None => self.k(v),
        }
    }
    /// PC aligné sur un mot, plus `imm` (Thumb).
    fn kp_word(&mut self, imm: u32) -> Value {
        if self.rel.is_none() {
            let v = (self.pipeline() & !3).wrapping_add(imm);
            return self.k(v);
        }
        let p = self.kp(self.pipeline());
        let p = self.and(p, !3);
        self.b.ins().iadd_imm_u(p, imm as i64)
    }
    fn and(&mut self, v: Value, m: u32) -> Value {
        self.b.ins().band_imm_u(v, m as i64)
    }
    fn b32(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn pipeline(&self) -> u32 {
        self.pc.wrapping_add(if self.thumb { 4 } else { 8 })
    }
    fn reg(&mut self, r: u8) -> Value {
        self.reg_pc(r, 0)
    }
    /// Registre ; pour r15, l'avance du pipeline + `extra`.
    fn reg_pc(&mut self, r: u8, extra: u32) -> Value {
        if r == 15 {
            let v = self.pipeline().wrapping_add(extra);
            self.kp(v)
        } else {
            self.b.use_var(self.regs[r as usize])
        }
    }
    fn set(&mut self, r: u8, v: Value) {
        if r != 15 {
            self.b.def_var(self.regs[r as usize], v);
        }
    }

    // --- Drapeaux ---

    fn n_val(&mut self) -> Value {
        match self.fl.nz {
            Nz::Var => self.b.use_var(self.nf),
            Nz::Val(v) | Nz::Two(v, _) => v,
        }
    }
    fn z_val(&mut self) -> Value {
        match self.fl.nz {
            Nz::Var => self.b.use_var(self.zf),
            Nz::Val(v) | Nz::Two(_, v) => v,
        }
    }
    /// Retenue : 0 ou 1.
    fn c_val(&mut self) -> Value {
        match self.fl.c {
            CSrc::Var => self.b.use_var(self.cf),
            CSrc::Val(v) => v,
            CSrc::Const(c) => self.k(c),
            CSrc::Add(a, r) => {
                let c = self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
                self.b32(c)
            }
            CSrc::Sub(a, b) => {
                let c = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
                self.b32(c)
            }
        }
    }
    fn c_bool(&mut self) -> Value {
        match self.fl.c {
            CSrc::Add(a, r) => self.b.ins().icmp(IntCC::UnsignedLessThan, r, a),
            CSrc::Sub(a, b) => self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b),
            _ => {
                let v = self.c_val();
                self.b.ins().icmp_imm_u(IntCC::NotEqual, v, 0)
            }
        }
    }
    /// Débordement au bit 31.
    fn v_val(&mut self) -> Value {
        match self.fl.v {
            VSrc::Var => self.b.use_var(self.vf),
            VSrc::Add(a, b, r) => {
                let x = self.b.ins().bxor(a, r);
                let y = self.b.ins().bxor(b, r);
                self.b.ins().band(x, y)
            }
            VSrc::Sub(a, b, r) => {
                let x = self.b.ins().bxor(a, b);
                let y = self.b.ins().bxor(a, r);
                self.b.ins().band(x, y)
            }
        }
    }
    /// Drapeaux calculés et rangés dans leurs variables, sans oublier leurs sources.
    fn store_flags(&mut self) {
        if !self.flags_dirty {
            return;
        }
        if !matches!(self.fl.nz, Nz::Var) {
            let (n, z) = (self.n_val(), self.z_val());
            self.b.def_var(self.nf, n);
            self.b.def_var(self.zf, z);
        }
        if !matches!(self.fl.c, CSrc::Var) {
            let c = self.c_val();
            self.b.def_var(self.cf, c);
        }
        if !matches!(self.fl.v, VSrc::Var) {
            let v = self.v_val();
            self.b.def_var(self.vf, v);
        }
    }
    fn materialize(&mut self) {
        self.store_flags();
        self.fl = ALL_VAR;
    }
    fn set_nz(&mut self, v: Value) {
        self.fl.nz = Nz::Val(v);
        self.fl.cmp = None;
    }
    fn set_sub(&mut self, a: Value, b: Value, r: Value) {
        self.fl = Flags { nz: Nz::Val(r), c: CSrc::Sub(a, b), v: VSrc::Sub(a, b, r), cmp: Some((a, b)) };
    }
    fn set_add(&mut self, a: Value, b: Value, r: Value) {
        self.fl = Flags { nz: Nz::Val(r), c: CSrc::Add(a, r), v: VSrc::Add(a, b, r), cmp: None };
    }
    fn neg(&mut self) -> Value {
        let n = self.n_val();
        self.b.ins().icmp_imm_s(IntCC::SignedLessThan, n, 0)
    }
    /// N différent de V.
    fn n_ne_v(&mut self) -> Value {
        let n = self.n_val();
        let v = self.v_val();
        let x = self.b.ins().bxor(n, v);
        self.b.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0)
    }
    fn not(&mut self, c: Value) -> Value {
        self.b.ins().icmp_imm_u(IntCC::Equal, c, 0)
    }
    /// Condition (valeur booléenne).
    fn cond(&mut self, c: u8) -> Value {
        if let Some((a, b)) = self.fl.cmp {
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
        match c {
            0 => {
                let z = self.z_val();
                self.b.ins().icmp_imm_u(IntCC::Equal, z, 0)
            }
            1 => {
                let z = self.z_val();
                self.b.ins().icmp_imm_u(IntCC::NotEqual, z, 0)
            }
            2 => self.c_bool(),
            3 => {
                let c = self.c_bool();
                self.not(c)
            }
            4 => self.neg(),
            5 => {
                let n = self.neg();
                self.not(n)
            }
            6 => {
                let v = self.v_val();
                self.b.ins().icmp_imm_s(IntCC::SignedLessThan, v, 0)
            }
            7 => {
                let v = self.v_val();
                self.b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v, 0)
            }
            8 | 9 => {
                let cf = self.c_bool();
                let z = self.z_val();
                let nz = self.b.ins().icmp_imm_u(IntCC::NotEqual, z, 0);
                let hi = self.b.ins().band(cf, nz);
                if c == 8 {
                    hi
                } else {
                    self.not(hi)
                }
            }
            10 => {
                let x = self.n_ne_v();
                self.not(x)
            }
            11 => self.n_ne_v(),
            _ => {
                let x = self.n_ne_v();
                let z = self.z_val();
                let z = self.b.ins().icmp_imm_u(IntCC::Equal, z, 0);
                let le = self.b.ins().bor(x, z);
                if c == 13 {
                    le
                } else {
                    self.not(le)
                }
            }
        }
    }

    // --- Sorties ---

    fn total(&mut self, extra: u32) -> Value {
        let a = self.b.use_var(self.acc);
        self.b.ins().iadd_imm_u(a, (self.cyc + extra) as i64)
    }
    fn sync_cycles(&mut self, extra: u32) {
        let t = self.total(extra);
        self.b.def_var(self.acc, t);
    }
    fn exit(&mut self, pc: Value, t: Value, extra: u32) {
        self.store_flags();
        let extra = self.exit_time(extra);
        let c = self.total(extra);
        self.b.ins().jump(self.epilogue, &[BlockArg::Value(pc), BlockArg::Value(t), BlockArg::Value(c)]);
        self.ended = true;
    }
    fn exit_const(&mut self, pc: u32, extra: u32) {
        let p = self.kp(pc);
        let t = self.k(self.thumb as u32);
        self.exit(p, t, extra);
    }
    /// Sortie vers l'adresse `v`, bit 0 : état Thumb.
    fn exit_bx(&mut self, v: Value) {
        let t = self.and(v, 1);
        let p = self.mask_pc(v, t);
        self.exit(p, t, TAKEN);
    }
    fn mask_pc(&mut self, v: Value, t: Value) -> Value {
        let m = self.b.ins().ishl_imm_u(t, 1);
        let m = self.b.ins().iadd_imm_s(m, -4);
        self.b.ins().band(v, m)
    }
    /// Valeur chargée dans PC.
    fn exit_load(&mut self, v: Value) {
        if self.v5 {
            let iw = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, off::INTERWORK);
            let t = self.b.ins().band(v, iw);
            let t = if self.thumb {
                // Sans changement d'état possible : reste en Thumb.
                let n = self.b.ins().bxor_imm_u(iw, 1);
                self.b.ins().bor(t, n)
            } else {
                t
            };
            let p = self.mask_pc(v, t);
            self.exit(p, t, TAKEN);
        } else {
            let p = self.and(v, if self.thumb { !1 } else { !3 });
            let t = self.k(self.thumb as u32);
            self.exit(p, t, TAKEN);
        }
    }
    /// Sortie avec une demande pour la machine.
    fn exit_pending(&mut self, code: u32, pc: Value, extra: u32) {
        let c = self.k(code);
        self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, off::PENDING);
        self.store_flags();
        let extra = self.exit_time(extra);
        let t = self.k(self.thumb as u32);
        let c = self.total(extra);
        let c = self.b.ins().bor_imm_u(c, PENDING_BIT as i64);
        self.b.ins().jump(self.epilogue, &[BlockArg::Value(pc), BlockArg::Value(t), BlockArg::Value(c)]);
        self.ended = true;
    }
    /// Saut vers une adresse fixe, dans le bloc si elle y est.
    fn goto(&mut self, target: u32) {
        let Some(l) = self.label(target) else {
            self.exit_const(target, TAKEN);
            return;
        };
        self.store_flags();
        if self.tm.is_some() {
            self.goto_timed(target, l);
            return;
        }
        if target <= self.pc {
            let total = self.total(TAKEN);
            let budget = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, off::BUDGET);
            let c = self.b.ins().icmp(IntCC::UnsignedLessThan, total, budget);
            let out = self.b.create_block();
            let back = self.b.create_block();
            self.b.ins().brif(c, back, &[], out, &[]);
            self.b.switch_to_block(out);
            self.exit_const(target, TAKEN);
            self.b.switch_to_block(back);
            self.b.def_var(self.acc, total);
            self.b.ins().jump(l, &[]);
        } else {
            self.sync_cycles(TAKEN);
            self.b.ins().jump(l, &[]);
        }
        self.ended = true;
    }

    // --- Mémoire ---

    fn call(&mut self, h: usize, a: Value, b: Value, c: Value) -> Value {
        let now = self.total(0);
        self.b.ins().store(MemFlagsData::trusted(), now, self.ctx, off::NOW);
        if self.tm.is_some() {
            let pc = self.kp(self.pc);
            self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, off::AT);
        }
        let p = self.b.ins().load(I64, MemFlagsData::trusted().with_readonly(true), self.ctx, off::HELPERS + 8 * h as i32);
        let i = self.b.ins().call_indirect(self.sig, p, &[self.ctx, a, b, c]);
        self.b.inst_results(i)[0]
    }
    fn page_entry(&mut self, map: Value, a: Value) -> Value {
        let page = self.b.ins().ushr_imm_u(a, PAGE_BITS as i64);
        let page = self.b.ins().uextend(I64, page);
        let o = self.b.ins().ishl_imm_u(page, 2);
        let p = self.b.ins().iadd(map, o);
        self.b.ins().load(I32, MemFlagsData::trusted().with_readonly(true), p, 0)
    }
    fn host(&mut self, e: Value, a: Value, size: u32) -> (Value, Value) {
        let o = self.and(a, 0x3FFF & !(size - 1));
        let o = self.b.ins().iadd(o, e);
        let o = self.b.ins().uextend(I64, o);
        (self.b.ins().iadd(self.arena, o), o)
    }
    fn ty(size: u32) -> Type {
        match size {
            1 => I8,
            2 => I16,
            _ => I32,
        }
    }
    /// Lecture alignée sans signe.
    fn read(&mut self, a: Value, size: u32) -> Value {
        let map = self.read_map.unwrap();
        let e = self.page_entry(map, a);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I32);
        let c = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, e, 0);
        self.b.ins().brif(c, slow, &[], fast, &[]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let al = if size > 1 && self.tm.is_none() { self.and(a, !(size - 1)) } else { a };
        let s = self.k(size);
        let v = self.call(H_READ, al, s, s);
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(fast);
        let (p, _) = self.host(e, a, size);
        let v = self.b.ins().load(Self::ty(size), MemFlagsData::trusted(), p, 0);
        let v = if size < 4 { self.b.ins().uextend(I32, v) } else { v };
        self.b.ins().jump(done, &[BlockArg::Value(v)]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    /// Sortie après l'instruction si la routine d'écriture le demande.
    fn exit_if(&mut self, c: Value, done: Block) {
        let out = self.b.create_block();
        self.b.set_cold_block(out);
        self.b.ins().brif(c, out, &[], done, &[]);
        self.b.switch_to_block(out);
        let next = self.next;
        self.exit_const(next, 0);
        self.ended = false;
    }
    fn write(&mut self, a: Value, size: u32, v: Value) {
        let map = if size == 1 { self.write8_map } else { self.write_map }.unwrap();
        let e = self.page_entry(map, a);
        let fast = self.b.create_block();
        let store = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        let c = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, e, 0);
        self.b.ins().brif(c, slow, &[], fast, &[]);
        self.b.switch_to_block(fast);
        let (p, o) = self.host(e, a, size);
        let g = self.b.ins().ushr_imm_u(o, 4);
        let g = self.b.ins().iadd(self.code_map, g);
        let m = self.b.ins().uload8(I32, MemFlagsData::trusted(), g, 0);
        self.b.ins().brif(m, slow, &[], store, &[]);
        self.b.switch_to_block(store);
        let x = if size < 4 { self.b.ins().ireduce(Self::ty(size), v) } else { v };
        self.b.ins().store(MemFlagsData::trusted(), x, p, 0);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let al = if size > 1 && self.tm.is_none() { self.and(a, !(size - 1)) } else { a };
        let s = self.k(size);
        let w = if size < 4 { self.and(v, (1u32 << (8 * size)) - 1) } else { v };
        let c = self.call(H_WRITE, al, s, w);
        self.exit_if(c, done);
        self.b.switch_to_block(done);
    }
    /// Page unique pour `n` mots depuis `a` : (entrée, condition « lent »).
    fn span(&mut self, map: Value, a: Value, n: u32) -> (Value, Value) {
        let e = self.page_entry(map, a);
        let o = self.and(a, 0x3FFC);
        let far = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, o, (0x4000 - 4 * n) as i64);
        let s = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, e, 0);
        (e, self.b.ins().bor(far, s))
    }
    fn read_multi(&mut self, a: Value, n: u32) -> Vec<Value> {
        let map = self.read_map.unwrap();
        let (e, c) = self.span(map, a, n);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        for _ in 0..n {
            self.b.append_block_param(done, I32);
        }
        self.b.ins().brif(c, slow, &[], fast, &[]);
        let t = MemFlagsData::trusted();
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let al = if self.tm.is_none() { self.and(a, !3) } else { a };
        let cnt = self.k(n);
        self.call(H_LDM, al, cnt, cnt);
        let vals: Vec<BlockArg> = (0..n).map(|i| BlockArg::Value(self.b.ins().load(I32, t, self.ctx, off::TMP + 4 * i as i32))).collect();
        self.b.ins().jump(done, &vals);
        self.b.switch_to_block(fast);
        let (p, _) = self.host(e, a, 4);
        let vals: Vec<BlockArg> = (0..n).map(|i| BlockArg::Value(self.b.ins().load(I32, t, p, 4 * i as i32))).collect();
        self.b.ins().jump(done, &vals);
        self.b.switch_to_block(done);
        self.b.block_params(done).to_vec()
    }
    fn write_multi(&mut self, a: Value, vals: &[Value]) {
        let n = vals.len() as u32;
        let map = self.write_map.unwrap();
        let (e, c) = self.span(map, a, n);
        let fast = self.b.create_block();
        let store = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        let t = MemFlagsData::trusted();
        self.b.ins().brif(c, slow, &[], fast, &[]);
        self.b.switch_to_block(fast);
        let (p, o) = self.host(e, a, 4);
        let g = self.b.ins().ushr_imm_u(o, 4);
        let g = self.b.ins().iadd(self.code_map, g);
        // Tranches touchées (2, 4 ou 8 octets de la carte : au moins autant).
        let ty = match n {
            0..=4 => I16,
            5..=12 => I32,
            _ => I64,
        };
        let m = self.b.ins().load(ty, MemFlagsData::new().with_notrap(), g, 0);
        self.b.ins().brif(m, slow, &[], store, &[]);
        self.b.switch_to_block(store);
        for (i, &v) in vals.iter().enumerate() {
            self.b.ins().store(t, v, p, 4 * i as i32);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        for (i, &v) in vals.iter().enumerate() {
            self.b.ins().store(t, v, self.ctx, off::TMP + 4 * i as i32);
        }
        let al = if self.tm.is_none() { self.and(a, !3) } else { a };
        let cnt = self.k(n);
        let c = self.call(H_STM, al, cnt, cnt);
        self.exit_if(c, done);
        self.b.switch_to_block(done);
    }

    // --- Calcul ---

    /// Opérande 2 : valeur et, si `s`, retenue du décaleur (None : inchangée).
    fn operand(&mut self, o: Op2, s: bool) -> (Value, Option<CSrc>) {
        match o {
            Op2::Imm(v, c) => (self.k(v), c.map(|c| CSrc::Const(c as u32))),
            Op2::Sh(rm, ty, n) => {
                let v = self.reg(rm);
                let n = n as i64;
                let bit = |e: &mut Self, at: i64| {
                    let x = e.b.ins().ushr_imm_u(v, at);
                    CSrc::Val(e.and(x, 1))
                };
                match ty {
                    Shift::Lsl if n == 0 => (v, None),
                    Shift::Lsl => {
                        let c = s.then(|| bit(self, 32 - n));
                        (self.b.ins().ishl_imm_u(v, n), c)
                    }
                    Shift::Lsr if n == 32 => {
                        let c = s.then(|| bit(self, 31));
                        (self.k(0), c)
                    }
                    Shift::Lsr => {
                        let c = s.then(|| bit(self, n - 1));
                        (self.b.ins().ushr_imm_u(v, n), c)
                    }
                    Shift::Asr => {
                        let c = s.then(|| bit(self, n - 1));
                        (self.b.ins().sshr_imm_u(v, n.min(31)), c)
                    }
                    Shift::Ror => {
                        let c = s.then(|| bit(self, n - 1));
                        (self.b.ins().rotr_imm_u(v, n), c)
                    }
                    Shift::Rrx => {
                        let cf = self.c_val();
                        let c = s.then(|| CSrc::Val(self.and(v, 1)));
                        let hi = self.b.ins().ishl_imm_u(cf, 31);
                        let lo = self.b.ins().ushr_imm_u(v, 1);
                        (self.b.ins().bor(hi, lo), c)
                    }
                }
            }
            Op2::RegSh(rm, ty, rs) => {
                let v = self.reg_pc(rm, 4);
                let n = self.reg(rs);
                let n = self.and(n, 0xFF);
                self.shift_reg(v, ty, n, s)
            }
        }
    }
    /// Décalage par un registre (0 à 255), en 64 bits pour que 32 et plus ne soient pas un cas à part.
    fn shift_reg(&mut self, v: Value, ty: Shift, n: Value, s: bool) -> (Value, Option<CSrc>) {
        let zero = self.b.ins().icmp_imm_u(IntCC::Equal, n, 0);
        if ty == Shift::Ror {
            let r = self.b.ins().rotr(v, n);
            let c = s.then(|| {
                let t = self.b.ins().ushr_imm_u(r, 31);
                let old = self.c_val();
                CSrc::Val(self.b.ins().select(zero, old, t))
            });
            return (r, c);
        }
        // Décalage borné à 33 (le résultat et la retenue n'y changent plus), 32 au plus pour ASR.
        let top = self.k(if ty == Shift::Asr { 32 } else { 33 });
        let n = self.b.ins().umin(n, top);
        let w = if ty == Shift::Asr { self.b.ins().sextend(I64, v) } else { self.b.ins().uextend(I64, v) };
        match ty {
            Shift::Lsl => {
                let r = self.b.ins().ishl(w, n);
                let c = s.then(|| {
                    let t = self.b.ins().ushr_imm_u(r, 32);
                    let t = self.b.ins().ireduce(I32, t);
                    let t = self.and(t, 1);
                    let old = self.c_val();
                    CSrc::Val(self.b.ins().select(zero, old, t))
                });
                (self.b.ins().ireduce(I32, r), c)
            }
            _ => {
                let r = if ty == Shift::Asr { self.b.ins().sshr(w, n) } else { self.b.ins().ushr(w, n) };
                let c = s.then(|| {
                    // Dernier bit sorti : (v << 1) >> n.
                    let d = self.b.ins().ishl_imm_u(w, 1);
                    let t = if ty == Shift::Asr { self.b.ins().sshr(d, n) } else { self.b.ins().ushr(d, n) };
                    let t = self.b.ins().ireduce(I32, t);
                    let t = self.and(t, 1);
                    let old = self.c_val();
                    CSrc::Val(self.b.ins().select(zero, old, t))
                });
                (self.b.ins().ireduce(I32, r), c)
            }
        }
    }
    /// a + b + retenue ; drapeaux si `s`.
    fn adc(&mut self, a: Value, b: Value, s: bool) -> Value {
        let c = self.c_val();
        if !s {
            let r = self.b.ins().iadd(a, b);
            return self.b.ins().iadd(r, c);
        }
        let (x, y, z) = (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b), self.b.ins().uextend(I64, c));
        let t = self.b.ins().iadd(x, y);
        let t = self.b.ins().iadd(t, z);
        let r = self.b.ins().ireduce(I32, t);
        let hi = self.b.ins().ushr_imm_u(t, 32);
        let c = self.b.ins().ireduce(I32, hi);
        self.fl = Flags { nz: Nz::Val(r), c: CSrc::Val(c), v: VSrc::Add(a, b, r), cmp: None };
        r
    }
    fn alu(&mut self, op: Alu, s: bool, rd: u8, rn: u8, o: Op2) {
        let restore = s && rd == 15 && !self.thumb;
        let fl = s && !(restore && !op.is_test());
        let (b, sc) = self.operand(o, fl && op.logical());
        let a = if op.unary() {
            b
        } else {
            self.reg_pc(rn, if matches!(o, Op2::RegSh(..)) { 4 } else { 0 })
        };
        let r = match op {
            Alu::And | Alu::Tst => self.b.ins().band(a, b),
            Alu::Eor | Alu::Teq => self.b.ins().bxor(a, b),
            Alu::Sub | Alu::Cmp => {
                let r = self.b.ins().isub(a, b);
                if fl {
                    self.set_sub(a, b, r);
                }
                r
            }
            Alu::Rsb => {
                let r = self.b.ins().isub(b, a);
                if fl {
                    self.set_sub(b, a, r);
                }
                r
            }
            Alu::Add | Alu::Cmn => {
                let r = self.b.ins().iadd(a, b);
                if fl {
                    self.set_add(a, b, r);
                }
                r
            }
            Alu::Adc => self.adc(a, b, fl),
            Alu::Sbc => {
                let nb = self.b.ins().bnot(b);
                self.adc(a, nb, fl)
            }
            Alu::Rsc => {
                let na = self.b.ins().bnot(a);
                self.adc(b, na, fl)
            }
            Alu::Orr => self.b.ins().bor(a, b),
            Alu::Mov => b,
            Alu::Bic => self.b.ins().band_not(a, b),
            Alu::Mvn => self.b.ins().bnot(b),
        };
        if fl && op.logical() {
            self.set_nz(r);
            if let Some(c) = sc {
                self.fl.c = c;
            }
        }
        if op.is_test() {
            if restore && !self.v5 {
                // Formes P d'ARMv4 : CPSR ← SPSR, sans saut (T inchangé).
                self.flags_to_state();
                let z = self.k(0);
                let sp = self.call(H_PSR, z, z, z);
                let m = self.b.ins().bor_imm_u(sp, 0x10);
                self.msr_cpsr(m, 0xFFFF_FFFF, true);
            }
        } else if rd == 15 {
            if restore {
                self.exit_pending(P_RESTORE, r, TAKEN);
            } else {
                let p = self.and(r, if self.thumb { !1 } else { !3 });
                let t = self.k(self.thumb as u32);
                self.exit(p, t, TAKEN);
            }
        } else {
            self.set(rd, r);
        }
    }
    fn msr_cpsr(&mut self, v: Value, mask: u32, all: bool) {
        // Formes P en mode utilisateur : SPSR lu = CPSR, rien ne change ; le masque y est sans danger.
        let _ = all;
        let m = self.k(mask);
        let t = MemFlagsData::trusted();
        self.b.ins().store(t, v, self.ctx, off::TMP);
        self.b.ins().store(t, m, self.ctx, off::TMP + 4);
        let p = self.kp(self.next);
        self.exit_pending(P_MSR, p, 0);
    }
    fn half(&mut self, v: Value, top: bool) -> Value {
        if top {
            self.b.ins().sshr_imm_u(v, 16)
        } else {
            let h = self.b.ins().ireduce(I16, v);
            self.b.ins().sextend(I32, h)
        }
    }
    fn set_q(&mut self, c: Value) {
        let c = self.b32(c);
        let q = self.b.use_var(self.qf);
        let q = self.b.ins().bor(q, c);
        self.b.def_var(self.qf, q);
    }
    /// Accumulation : Q en cas de dépassement, sans saturer.
    fn qacc(&mut self, p: Value, n: Value) -> Value {
        let r = self.b.ins().iadd(p, n);
        let x = self.b.ins().bxor(p, r);
        let y = self.b.ins().bxor(n, r);
        let o = self.b.ins().band(x, y);
        let c = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, o, 0);
        self.set_q(c);
        r
    }
    /// Valeur 64 bits saturée sur 32, Q si elle a changé.
    fn sat(&mut self, v: Value) -> Value {
        let lo = self.b.ins().iconst(I64, i32::MIN as i64);
        let hi = self.b.ins().iconst(I64, i32::MAX as i64);
        let r = self.b.ins().smax(v, lo);
        let r = self.b.ins().smin(r, hi);
        let c = self.b.ins().icmp(IntCC::NotEqual, r, v);
        self.set_q(c);
        self.b.ins().ireduce(I32, r)
    }
    fn pair(&mut self, lo: u8, hi: u8) -> Value {
        let (l, h) = (self.reg(lo), self.reg(hi));
        let (l, h) = (self.b.ins().uextend(I64, l), self.b.ins().uextend(I64, h));
        let h = self.b.ins().ishl_imm_u(h, 32);
        self.b.ins().bor(l, h)
    }
    fn set_pair(&mut self, lo: u8, hi: u8, v: Value) -> (Value, Value) {
        let l = self.b.ins().ireduce(I32, v);
        let h = self.b.ins().ushr_imm_u(v, 32);
        let h = self.b.ins().ireduce(I32, h);
        self.set(lo, l);
        self.set(hi, h);
        (l, h)
    }

    fn instr(&mut self, k: &Kind) {
        let t = MemFlagsData::trusted();
        match *k {
            Kind::Nop => {}
            Kind::Alu { op, s, rd, rn, op2 } => self.alu(op, s, rd, rn, op2),
            Kind::AddPc { rd, imm } => {
                let v = self.kp_word(imm);
                self.set(rd, v);
            }
            Kind::Mul { acc, s, rd, rn, rs, rm } => {
                let (a, b) = (self.reg(rm), self.reg(rs));
                self.mul_time(b, true, acc as u32);
                let mut r = self.b.ins().imul(a, b);
                if acc {
                    let n = self.reg(rn);
                    r = self.b.ins().iadd(r, n);
                }
                self.set(rd, r);
                if s {
                    self.set_nz(r);
                }
            }
            Kind::MulLong { signed, acc, s, lo, hi, rs, rm } => {
                let (a, b) = (self.reg(rm), self.reg(rs));
                self.mul_time(b, signed, 1 + acc as u32);
                let (a, b) = if signed {
                    (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b))
                } else {
                    (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b))
                };
                let mut r = self.b.ins().imul(a, b);
                if acc {
                    let p = self.pair(lo, hi);
                    r = self.b.ins().iadd(r, p);
                }
                let (l, h) = self.set_pair(lo, hi, r);
                if s {
                    let z = self.b.ins().bor(l, h);
                    self.fl.nz = Nz::Two(h, z);
                    self.fl.cmp = None;
                }
            }
            Kind::SmlaXy { acc, rd, rn, rs, rm, x, y } => {
                let (a, b) = (self.reg(rm), self.reg(rs));
                let (a, b) = (self.half(a, x), self.half(b, y));
                let mut r = self.b.ins().imul(a, b);
                if acc {
                    let n = self.reg(rn);
                    r = self.qacc(r, n);
                }
                self.set(rd, r);
            }
            Kind::SmlaW { acc, rd, rn, rs, rm, y } => {
                let (a, b) = (self.reg(rm), self.reg(rs));
                let b = self.half(b, y);
                let (a, b) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b));
                let p = self.b.ins().imul(a, b);
                let p = self.b.ins().sshr_imm_u(p, 16);
                let mut r = self.b.ins().ireduce(I32, p);
                if acc {
                    let n = self.reg(rn);
                    r = self.qacc(r, n);
                }
                self.set(rd, r);
            }
            Kind::SmlalXy { lo, hi, rs, rm, x, y } => {
                let (a, b) = (self.reg(rm), self.reg(rs));
                let (a, b) = (self.half(a, x), self.half(b, y));
                let p = self.b.ins().imul(a, b);
                let p = self.b.ins().sextend(I64, p);
                let n = self.pair(lo, hi);
                let r = self.b.ins().iadd(p, n);
                self.set_pair(lo, hi, r);
            }
            Kind::Clz { rd, rm } => {
                let v = self.reg(rm);
                let r = self.b.ins().clz(v);
                self.set(rd, r);
            }
            Kind::Qadd { sub, double, rd, rm, rn } => {
                let mut b = self.reg(rn);
                if double {
                    let w = self.b.ins().sextend(I64, b);
                    let w = self.b.ins().iadd(w, w);
                    b = self.sat(w);
                }
                let a = self.reg(rm);
                let (a, b) = (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b));
                let r = if sub { self.b.ins().isub(a, b) } else { self.b.ins().iadd(a, b) };
                let r = self.sat(r);
                self.set(rd, r);
            }
            Kind::Mem { load, size, rd, rn, off, up, pre, wb } => self.mem(load, size, rd, rn, off, up, pre, wb),
            Kind::Multi { load, rn, list, up, pre, wb, s } => self.multi(load, rn, list, up, pre, wb, s),
            Kind::Swp { byte, rd, rn, rm } => {
                let a = self.reg(rn);
                let src = self.reg_pc(rm, 4);
                let size = if byte { 1 } else { 4 };
                self.data_time(a, if byte { 0 } else { 2 }, 1, 0);
                let v = self.read(a, size);
                let v = if byte { v } else { self.rotate(v, a) };
                if rd == 15 {
                    // Destination non documentée : PC, après l'écriture.
                    let next = self.next;
                    self.data_time(a, if byte { 0 } else { 2 }, 1, 1);
                    self.write(a, size, src);
                    let _ = next;
                    let p = self.and(v, !3);
                    let t = self.k(0);
                    self.exit(p, t, TAKEN);
                    return;
                }
                self.set(rd, v);
                self.data_time(a, if byte { 0 } else { 2 }, 1, 1);
                self.write(a, size, src);
            }
            Kind::Mrs { spsr, rd } => {
                let z = self.k(0);
                let v = if spsr {
                    // En mode utilisateur, le SPSR lu est le CPSR : drapeaux à jour dans l'état.
                    self.flags_to_state();
                    self.call(H_PSR, z, z, z)
                } else {
                    self.flags_to_state();
                    let two = self.k(2);
                    self.call(H_PSR, two, z, z)
                };
                self.set(rd, v);
            }
            Kind::Msr { spsr, mask, op2 } => {
                let (v, _) = self.operand(op2, false);
                if spsr {
                    let one = self.k(1);
                    let m = self.k(mask);
                    self.call(H_PSR, one, v, m);
                } else {
                    self.msr_cpsr(v, mask, false);
                }
            }
            Kind::B { off, link } => {
                let target = self.pipeline().wrapping_add(off as u32);
                if link {
                    let l = self.kp(self.next);
                    self.set(14, l);
                    self.exit_const(target, TAKEN);
                } else {
                    self.goto(target);
                }
            }
            Kind::BlxImm { off } => {
                let l = self.kp(self.next);
                self.set(14, l);
                let p = self.kp(self.pipeline().wrapping_add(off as u32));
                let t = self.k(1);
                self.exit(p, t, TAKEN);
            }
            Kind::Bx { rm, link } => {
                let v = self.reg(rm);
                if link {
                    let l = self.kp(self.next | self.thumb as u32);
                    self.set(14, l);
                }
                self.exit_bx(v);
            }
            Kind::BlHi { off } => {
                let v = self.kp(self.pipeline().wrapping_add(off as u32));
                self.set(14, v);
            }
            Kind::BlLo { off, blx } => {
                let l = self.reg(14);
                let v = self.b.ins().iadd_imm_u(l, off as i64);
                let l = self.kp(self.next | 1);
                self.set(14, l);
                let p = self.and(v, if blx { !3 } else { !1 });
                let t = self.k(!blx as u32);
                self.exit(p, t, TAKEN);
            }
            Kind::Swi | Kind::Undef | Kind::Bkpt => {
                let code = match *k {
                    Kind::Swi => P_SWI,
                    Kind::Undef => P_UNDEF,
                    _ => P_PABT,
                };
                let p = self.kp(self.next);
                self.exit_pending(code, p, TAKEN);
            }
            Kind::Mrc { rd, reg } => {
                let r = self.k(reg);
                let v = self.call(H_MRC, r, r, r);
                if rd == 15 {
                    let z = self.b.ins().bnot(v);
                    let z = self.and(z, 0x4000_0000);
                    let c = self.b.ins().ushr_imm_u(v, 29);
                    let c = self.and(c, 1);
                    let o = self.b.ins().ishl_imm_u(v, 3);
                    self.b.def_var(self.nf, v);
                    self.b.def_var(self.zf, z);
                    self.b.def_var(self.cf, c);
                    self.b.def_var(self.vf, o);
                    self.fl = ALL_VAR;
                } else {
                    self.set(rd, v);
                }
            }
            Kind::Mcr { rd, reg } => {
                let v = self.reg(rd);
                // Entretien des caches : sans effet ici (le code réécrit est suivi par les écritures).
                let wait = reg == 0x704 || reg == 0x782;
                if reg >> 8 == 7 && !wait {
                    return;
                }
                let r = self.k(reg);
                let c = self.call(H_MCR, r, v, r);
                let done = self.b.create_block();
                self.exit_if(c, done);
                self.b.switch_to_block(done);
            }
        }
        let _ = t;
    }

    fn rotate(&mut self, v: Value, a: Value) -> Value {
        let s = self.b.ins().ishl_imm_u(a, 3);
        self.b.ins().rotr(v, s)
    }
    /// Drapeaux écrits dans l'état (lecture par une routine).
    fn flags_to_state(&mut self) {
        let t = MemFlagsData::trusted();
        let vals = [(self.n_val(), off::NF), (self.z_val(), off::ZF), (self.c_val(), off::C), (self.v_val(), off::VF)];
        for (v, o) in vals {
            self.b.ins().store(t, v, self.ctx, o);
        }
        let q = self.b.use_var(self.qf);
        self.b.ins().store(t, q, self.ctx, off::Q);
    }

    #[allow(clippy::too_many_arguments)]
    fn mem(&mut self, load: bool, size: Size, rd: u8, rn: u8, off: Op2, up: bool, pre: bool, wb: bool) {
        let t = MemFlagsData::trusted();
        // Littéral de la même page que le code : position connue.
        if let (true, Size::W, 15, Op2::Imm(o, _), true, Some((page, at))) = (load, size, rn, off, pre, self.lit) {
            let base = if self.thumb { self.pipeline() & !3 } else { self.pipeline() };
            let a = if up { base.wrapping_add(o) } else { base.wrapping_sub(o) };
            if a & 3 == 0 && a >> PAGE_BITS == page >> PAGE_BITS {
                self.literal_time();
                let v = self.b.ins().load(I32, t, self.arena, (at + (a & 0x3FFF)) as i32);
                if rd == 15 {
                    self.exit_load(v);
                } else {
                    self.set(rd, v);
                }
                return;
            }
        }
        let base = if self.thumb && rn == 15 { self.kp_word(0) } else { self.reg(rn) };
        let moved = match off {
            Op2::Imm(0, _) => base,
            Op2::Imm(o, _) => self.b.ins().iadd_imm_s(base, if up { o as i64 } else { -(o as i64) }),
            o => {
                let (o, _) = self.operand(o, false);
                if up {
                    self.b.ins().iadd(base, o)
                } else {
                    self.b.ins().isub(base, o)
                }
            }
        };
        let a = if pre { moved } else { base };
        self.data_time(a, if size == Size::W { 2 } else { 0 }, 1, load as u32);
        if load {
            let v = match size {
                Size::B => self.read(a, 1),
                Size::Sb => {
                    let v = self.read(a, 1);
                    self.sext8(v)
                }
                Size::H => {
                    let v = self.read(a, 2);
                    if self.v5 {
                        v
                    } else {
                        let o = self.and(a, 1);
                        let o = self.b.ins().ishl_imm_u(o, 3);
                        self.b.ins().rotr(v, o)
                    }
                }
                Size::Sh => {
                    let v = self.read(a, 2);
                    let s = self.b.ins().ireduce(I16, v);
                    let s = self.b.ins().sextend(I32, s);
                    if self.v5 {
                        s
                    } else {
                        // Adresse impaire : l'octet haut, étendu.
                        let o = self.and(a, 1);
                        let o = self.b.ins().ishl_imm_u(o, 3);
                        self.b.ins().sshr(s, o)
                    }
                }
                Size::W => {
                    let v = self.read(a, 4);
                    self.rotate(v, a)
                }
                Size::D => {
                    let vals = self.read_multi(a, 2);
                    if wb {
                        self.set(rn, moved);
                    }
                    self.set(rd, vals[0]);
                    if rd == 14 {
                        let p = self.and(vals[1], !3);
                        let t = self.k(0);
                        self.exit(p, t, TAKEN);
                    } else {
                        self.set(rd + 1, vals[1]);
                    }
                    return;
                }
            };
            if wb {
                self.set(rn, moved);
            }
            if rd != 15 {
                self.set(rd, v);
            } else if size == Size::W {
                self.exit_load(v);
            } else {
                let p = self.and(v, !3);
                let t = self.k(self.thumb as u32);
                self.exit(p, t, TAKEN);
            }
            return;
        }
        let v = self.reg_pc(rd, 4);
        if size == Size::D {
            let v2 = if rd == 14 { self.reg_pc(15, 4) } else { self.reg(rd + 1) };
            if wb {
                self.set(rn, moved);
            }
            self.write_multi(a, &[v, v2]);
            return;
        }
        if wb {
            self.set(rn, moved);
        }
        match size {
            Size::B | Size::Sb => self.write(a, 1, v),
            Size::H | Size::Sh => self.write(a, 2, v),
            _ => self.write(a, 4, v),
        }
    }
    fn sext8(&mut self, v: Value) -> Value {
        let s = self.b.ins().ireduce(I8, v);
        self.b.ins().sextend(I32, s)
    }

    /// Registres et drapeaux rangés dans l'état (routines qui les lisent ou les changent).
    fn regs_to_state(&mut self) {
        for i in 0..15 {
            let v = self.b.use_var(self.regs[i]);
            self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, off::R + 4 * i as i32);
        }
    }
    fn regs_from_state(&mut self) {
        for i in 0..15 {
            let v = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, off::R + 4 * i as i32);
            self.b.def_var(self.regs[i], v);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn multi(&mut self, load: bool, rn: u8, list: u16, up: bool, pre: bool, wb: bool, s: bool) {
        let empty = list == 0;
        let list = if empty && !self.v5 { 0x8000 } else { list };
        let n = if empty { 16 } else { list.count_ones() };
        let base = self.reg(rn);
        let end = self.b.ins().iadd_imm_s(base, if up { n as i64 * 4 } else { -(n as i64) * 4 });
        let a = match (up, pre) {
            (true, false) => base,
            (true, true) => self.b.ins().iadd_imm_s(base, 4),
            (false, true) => end,
            (false, false) => self.b.ins().iadd_imm_s(end, 4),
        };
        let inlist = list >> rn & 1 != 0;
        let user = s && !(load && list & 0x8000 != 0);
        self.data_time(a, 2, list.count_ones(), load as u32);
        if load {
            let after = self.v5 && inlist && !self.thumb && (list == 1 << rn || list >> rn > 1);
            let vals = if list == 0 { Vec::new() } else { self.read_multi(a, list.count_ones()) };
            if wb {
                self.set(rn, end);
            }
            if user {
                self.regs_to_state();
            }
            let mut pc = None;
            let mut it = vals.into_iter();
            for r in 0..16u8 {
                if list >> r & 1 == 0 {
                    continue;
                }
                let v = it.next().unwrap();
                if r == 15 {
                    pc = Some(v);
                } else if user {
                    let (rr, one) = (self.k(r as u32), self.k(1));
                    self.call(H_USER, rr, one, v);
                } else {
                    self.set(r, v);
                }
            }
            if user {
                self.regs_from_state();
            }
            if wb && after {
                self.set(rn, end);
            }
            if let Some(v) = pc {
                if s {
                    self.exit_pending(P_RESTORE, v, TAKEN);
                } else {
                    self.exit_load(v);
                }
            }
            return;
        }
        if user {
            self.regs_to_state();
        }
        let mut vals = Vec::new();
        for r in 0..16u8 {
            if list >> r & 1 == 0 {
                continue;
            }
            vals.push(if r == 15 {
                let p = self.pipeline().wrapping_add(if self.thumb { 2 } else { 4 });
                self.kp(p)
            } else if r == rn && !self.v5 && wb && list & ((1 << r) - 1) != 0 {
                end
            } else if user {
                let (rr, z) = (self.k(r as u32), self.k(0));
                self.call(H_USER, rr, z, z)
            } else {
                self.reg(r)
            });
        }
        if wb {
            self.set(rn, end);
        }
        if !vals.is_empty() {
            self.write_multi(a, &vals);
        }
    }
}


// --- Temps d'attente (GBA) ---
impl Emitter<'_> {
    /// Début d'une instruction : ses cycles, ou la lecture de son mot de code.
    fn begin(&mut self, k: &Kind) {
        let Some(tm) = self.tm else {
            self.cyc += decode::cost(k, self.v5);
            return;
        };
        if tm.rom && tm.prefetch {
            self.pend += 1;
        } else if tm.rom {
            match self.lead {
                Lead::Known(0) => self.cyc += tm.s,
                Lead::Known(_) => self.cyc += tm.n,
                Lead::Var => {
                    let l = self.b.use_var(self.lead_var);
                    let x = self.b.ins().imul_imm_s(l, tm.n as i64 - tm.s as i64);
                    self.add_time(x);
                    self.cyc += tm.s;
                }
            }
            self.lead = Lead::Known(0);
        } else {
            self.cyc += tm.s;
        }
        if let Kind::Alu { op2: Op2::RegSh(..), .. } = k {
            self.idle(1);
        }
    }
    fn add_time(&mut self, v: Value) {
        let a = self.b.use_var(self.acc);
        let a = self.b.ins().iadd(a, v);
        self.b.def_var(self.acc, a);
    }
    /// Cycles sans accès au bus.
    fn idle(&mut self, n: u32) {
        let tm = self.tm.unwrap();
        self.sync_time();
        self.cyc += n;
        if tm.rom && tm.prefetch {
            match self.lead {
                Lead::Known(l) => self.lead = Lead::Known((l + n as i32).min(tm.cap(self.thumb))),
                Lead::Var => {
                    let n = self.k(n);
                    self.advance(n);
                }
            }
        } else if tm.rom {
            self.lead = Lead::Known(1);
        }
    }
    /// Le préchargement continue pendant `n` cycles.
    fn advance(&mut self, n: Value) {
        let cap = self.k(self.tm.unwrap().cap(self.thumb) as u32);
        let l = self.lead_val();
        let l = self.b.ins().iadd(l, n);
        let l = self.b.ins().smin(l, cap);
        self.b.def_var(self.lead_var, l);
        self.lead = Lead::Var;
    }
    fn lead_val(&mut self) -> Value {
        match self.lead {
            Lead::Var => self.b.use_var(self.lead_var),
            Lead::Known(n) => self.k(n as u32),
        }
    }
    /// Mots de code en attente comptés. n mots à suivre : le dernier est prêt (n-1) × w après le premier,
    /// et le processeur en prend un par cycle au plus.
    fn sync_time(&mut self) {
        let Some(tm) = self.tm else { return };
        let n = std::mem::take(&mut self.pend) as i32;
        if n == 0 {
            return;
        }
        let w = tm.s as i32;
        match self.lead {
            Lead::Known(l) => {
                let t = n.max((n - 1) * w - l);
                self.cyc += t as u32;
                self.lead = Lead::Known(l + t - n * w);
            }
            Lead::Var => {
                let l = self.b.use_var(self.lead_var);
                let k = self.k(((n - 1) * w) as u32);
                let x = self.b.ins().isub(k, l);
                let k = self.k(n as u32);
                let t = self.b.ins().smax(k, x);
                self.add_time(t);
                let l = self.b.ins().iadd(l, t);
                let l = self.b.ins().iadd_imm_s(l, -(n * w) as i64);
                self.b.def_var(self.lead_var, l);
            }
        }
    }
    /// Avance rangée dans sa variable, sans l'oublier.
    fn store_lead(&mut self) {
        if let Lead::Known(n) = self.lead {
            let v = self.k(n as u32);
            self.b.def_var(self.lead_var, v);
        }
    }
    /// Sortie du bloc ; rend les cycles à ajouter. Un saut est payé par la machine (région d'arrivée).
    fn exit_time(&mut self, extra: u32) -> u32 {
        if self.tm.is_none() {
            return extra;
        }
        self.sync_time();
        if extra == TAKEN {
            let v = self.k(LEAD_JUMP);
            self.b.def_var(self.lead_var, v);
            // BIOS : dernière instruction exécutée (valeur relue ensuite sur le bus).
            if self.pc < 0x4000 || self.rel.is_some() {
                let pc = self.kp(self.pc);
                self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, off::AT);
            }
        } else {
            self.store_lead();
        }
        0
    }
    /// Saut dans le bloc.
    fn goto_timed(&mut self, target: u32, l: Block) {
        let tm = self.tm.unwrap();
        self.sync_time();
        if target <= self.pc {
            let total = self.total(0);
            let budget = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, off::BUDGET);
            let c = self.b.ins().icmp(IntCC::SignedLessThan, total, budget);
            let out = self.b.create_block();
            let back = self.b.create_block();
            self.b.ins().brif(c, back, &[], out, &[]);
            self.b.switch_to_block(out);
            self.exit_const(target, TAKEN);
            self.b.switch_to_block(back);
        }
        let extra = tm.n + tm.s;
        self.sync_cycles(extra);
        let lead = self.k(if tm.rom && tm.prefetch { -(tm.s as i32) as u32 } else { 0 });
        self.b.def_var(self.lead_var, lead);
        self.b.ins().jump(l, &[]);
        self.ended = true;
    }
    /// Instructions de même condition : exécutées, ou seulement lues.
    fn conditional(&mut self, list: &[(u32, Instr)], c: Value, sets: bool, size: u32) {
        self.sync_time();
        self.sync_cycles(0);
        self.cyc = 0;
        self.store_lead();
        let start = self.lead;
        if sets {
            self.materialize();
        }
        let flags = self.fl;
        let body = self.b.create_block();
        let skip = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().brif(c, body, &[], skip, &[]);
        self.b.switch_to_block(body);
        for (j, (pc, i)) in list.iter().enumerate() {
            if j > 0 {
                self.est += self.estimate(&i.kind);
            }
            if !self.ended {
                self.at(*pc, size);
                self.begin(&i.kind);
                self.instr(&i.kind);
            }
        }
        if !self.ended {
            if sets {
                self.materialize();
            }
            self.sync_time();
            self.store_lead();
            self.sync_cycles(0);
            self.b.ins().jump(done, &[]);
        }
        self.b.switch_to_block(skip);
        self.ended = false;
        self.cyc = 0;
        self.pend = 0;
        self.lead = start;
        for (pc, _) in list {
            self.at(*pc, size);
            self.begin(&Kind::Nop);
        }
        self.sync_time();
        self.store_lead();
        self.sync_cycles(0);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        self.cyc = 0;
        self.lead = Lead::Var;
        self.fl = if sets { ALL_VAR } else { flags };
    }
    /// Accès aux données : `n` mots depuis `a` (`w` : 0 pour 8 et 16 bits, 2 pour 32), puis `idle` cycles
    /// internes.
    fn data_time(&mut self, a: Value, w: i32, n: u32, idle: u32) {
        let Some(tm) = self.tm else { return };
        self.sync_time();
        let t = MemFlagsData::trusted();
        let region = self.b.ins().ushr_imm_u(a, 24);
        let o = self.b.ins().ishl_imm_u(region, 2);
        let o = self.b.ins().uextend(I64, o);
        let p = self.b.ins().iadd(self.ctx, o);
        let mut d = self.b.ins().uload8(I32, t, p, off::WAIT + w);
        if n > 1 {
            let s = self.b.ins().uload8(I32, t, p, off::WAIT + w + 1);
            let s = self.b.ins().imul_imm_u(s, (n - 1) as i64);
            d = self.b.ins().iadd(d, s);
        }
        if tm.rom && tm.prefetch {
            let cart = self.b.ins().iadd_imm_s(region, -8);
            let cart = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThan, cart, 8);
            let l = self.lead_val();
            let pen = self.penalty(l);
            let pen = self.b.ins().band(pen, cart);
            let pen = self.b32(pen);
            let x = self.b.ins().iadd(d, pen);
            self.add_time(x);
            let y = self.b.ins().iadd_imm_u(d, idle as i64);
            self.advance(y);
            let kept = self.b.use_var(self.lead_var);
            let reset = self.k(self.reset());
            let l = self.b.ins().select(cart, reset, kept);
            self.b.def_var(self.lead_var, l);
        } else {
            self.add_time(d);
            if tm.rom {
                self.lead = Lead::Known(1);
            }
        }
        self.cyc += idle;
    }
    /// Le préchargement est coupé : prochain mot lu hors suite.
    fn reset(&self) -> u32 {
        -(self.tm.unwrap().n as i32) as u32
    }
    /// Coupure pendant le dernier cycle d'un demi-mot préchargé : un cycle de plus.
    fn penalty(&mut self, l: Value) -> Value {
        let tm = self.tm.unwrap();
        let h = if self.thumb { tm.s } else { tm.s / 2 };
        // (l + 1) multiple de h, avec l dans [-N, cap).
        let x = self.b.ins().iadd_imm_s(l, 1 + 64 * h as i64);
        let q = self.b.ins().imul_imm_u(x, (65536 / h + 1) as i64);
        let q = self.b.ins().ushr_imm_u(q, 16);
        let q = self.b.ins().imul_imm_u(q, h as i64);
        let z = self.b.ins().icmp(IntCC::Equal, q, x);
        let cap = tm.cap(self.thumb);
        let f = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, l, cap as i64);
        self.b.ins().band(z, f)
    }
    /// Littéral de la même page que le code.
    fn literal_time(&mut self) {
        let Some(tm) = self.tm else { return };
        self.sync_time();
        if tm.rom && tm.prefetch {
            match self.lead {
                Lead::Known(l) => {
                    let h = if self.thumb { tm.s as i32 } else { tm.s as i32 / 2 };
                    self.cyc += (l < tm.cap(self.thumb) && (l + 1).rem_euclid(h) == 0) as u32;
                }
                Lead::Var => {
                    let l = self.b.use_var(self.lead_var);
                    let p = self.penalty(l);
                    let p = self.b32(p);
                    self.add_time(p);
                }
            }
            self.lead = Lead::Known(self.reset() as i32);
        } else if tm.rom {
            self.lead = Lead::Known(1);
        }
        self.cyc += tm.word + 1;
    }
    /// Multiplication : 1 à 4 cycles selon le multiplieur, plus `extra`.
    fn mul_time(&mut self, rs: Value, signed: bool, extra: u32) {
        let Some(tm) = self.tm else { return };
        self.sync_time();
        let x = if signed {
            let s = self.b.ins().sshr_imm_u(rs, 31);
            self.b.ins().bxor(rs, s)
        } else {
            rs
        };
        let x = self.b.ins().bor_imm_u(x, 1);
        let z = self.b.ins().clz(x);
        let m = self.b.ins().ushr_imm_u(z, 3);
        let four = self.k(4 + extra);
        let m = self.b.ins().isub(four, m);
        self.add_time(m);
        if tm.rom && tm.prefetch {
            self.advance(m);
        } else if tm.rom {
            self.lead = Lead::Known(1);
        }
    }
    /// Durée habituelle d'une instruction (choix du bloc avant un événement).
    fn estimate(&self, k: &Kind) -> u32 {
        let Some(tm) = self.tm else { return 0 };
        let d = match *k {
            Kind::Mem { .. } => 7,
            Kind::Multi { list, .. } => 4 * list.count_ones().max(1),
            Kind::Swp { .. } => 13,
            Kind::Mul { .. } | Kind::MulLong { .. } => 6,
            Kind::B { .. } | Kind::Bx { .. } | Kind::BlLo { .. } | Kind::Swi => tm.n + tm.s,
            _ => 0,
        };
        d + tm.s
    }
}

/// Routines communes à toutes les machines (H_PSR et H_USER).
pub extern "C" fn h_psr(c: *mut Arm, what: u32, v: u32, mask: u32) -> u32 {
    // SAFETY : pointeur passé par le bloc traduit.
    let c = unsafe { &mut *c };
    match what {
        0 => c.get_spsr(),
        1 => {
            let n = c.get_spsr() & !mask | v & mask;
            c.set_spsr(n);
            0
        }
        _ => c.cpsr(),
    }
}
pub extern "C" fn h_user(c: *mut Arm, r: u32, set: u32, v: u32) -> u32 {
    // SAFETY : pointeur passé par le bloc traduit.
    let c = unsafe { &mut *c };
    if set != 0 {
        c.set_user(r as usize, v);
        0
    } else {
        c.get_user(r as usize)
    }
}
