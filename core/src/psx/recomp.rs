//! Recompilateur du R3000A : un bloc (jusqu'au prochain saut et son créneau, ou `MAX_INSTRUCTIONS`)
//! devient une fonction en code machine.
//!
//! - Registres gardés en valeurs SSA pendant le bloc, rangés aux sorties (exceptions comprises).
//! - Créneaux de chargement suivis à la traduction (`old` : chargement arrivant à la fin de
//!   l'instruction en cours ; `pend` : celui qu'elle vient de lancer) ; en fin de bloc, rangé tout de
//!   suite si la première instruction de la suite ne le voit pas, sinon laissé dans l'état (variante de bloc).
//! - Mémoire vive et scratchpad lus et écrits directement ; le reste par le runtime.
//! - Commandes du GTE : appel direct de la routine choisie à la traduction.
//! - Les blocs s'enchaînent par appels terminaux tant qu'il reste des cycles (`left`).
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::gte;
use super::r3000::offsets as o;
use super::r3000::*;

pub const MAX_INSTRUCTIONS: usize = 64;
/// Durée d'un tour de l'attente d'image de la bibliothèque (14 instructions, 3 lectures).
const IDLE_CYCLES: u32 = 14 + 3 * LOAD_EXTRA;

/// (état, adresse, genre | cycles << 8) → valeur, bit 32 : exception.
pub const H_LOAD: usize = 0;
/// (état, adresse, valeur, genre | cycles << 8) → 1 exception | 2 code réécrit. Genres 3 et 4 : SWL, SWR.
pub const H_STORE: usize = 1;
/// (état, instruction, valeur de rt, cycles) → valeur, bit 32 : exception.
pub const H_COP: usize = 2;
/// (état, code | coprocesseur << 8) : exception.
pub const H_EXC: usize = 3;
/// (état, registre (+ 32 : contrôle), valeur).
pub const H_GTE_WRITE: usize = 4;
/// (état, registre) → valeur.
pub const H_GTE_READ: usize = 5;
/// Fonction d'entrée : bloc à exécuter.
pub const ENTRY: usize = 7;

/// Variante d'un bloc : chargement en attente à l'entrée (registre), créneau de saut.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Variant {
    pub ld_reg: u8,
    pub slot: bool,
    /// Cache isolé : toute écriture passe par le runtime.
    pub iso: bool,
}

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Adresse qui suit la dernière instruction lue.
    pub end: u32,
    /// Mots lus au-delà du bloc (premières instructions des suites) : adresse, contenu.
    pub peeks: Vec<(u32, u32)>,
}

enum Flow {
    Next,
    Ended,
}

#[derive(Clone, Copy)]
enum Target {
    Const(u32),
    Dyn(Value),
}

/// Créneau de saut : suite et drapeaux (`in_slot`) pour une exception.
#[derive(Clone, Copy)]
struct Slot {
    target: Value,
    flags: Value,
}

/// Fonction d'appel (convention C) : appelle le bloc dont l'adresse est dans `helpers[ENTRY]`.
pub fn build_entry(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let mut ts = Signature::new(CallConv::Tail);
    ts.params.push(AbiParam::new(I64));
    let ts = b.import_signature(ts);
    let f = b.ins().load(I64, MemFlagsData::trusted(), ctx, o::HELPERS + 8 * ENTRY as i32);
    b.ins().call_indirect(ts, f, &[ctx]);
    let z = b.ins().iconst(I32, 0);
    b.ins().return_(&[z]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

/// Bloc absent : rend la main (la machine le traduira).
pub fn build_miss(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

struct Emitter<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u32) -> Option<u32>,
    ctx: Value,
    sigs: Sigs,
    /// Registres gardés (valeur, changée).
    rc: [Option<(Value, bool)>; 34],
    /// Valeurs connues à la traduction.
    known: [Option<u32>; 32],
    old: Option<(usize, Value)>,
    pend: Option<(usize, Value)>,
    t: Timing,
    cop2_ok: bool,
    peeks: Vec<(u32, u32)>,
    iso: bool,
    /// Boucle d'attente : cible du saut qui la reprend (le temps passe d'un coup à la prochaine échéance),
    /// et place dans la pile du délai décompté à chaque tour.
    idle: Option<(u32, Option<u32>)>,
}

#[derive(Clone, Copy)]
struct Sigs {
    load: SigRef,
    store: SigRef,
    cop: SigRef,
    op: SigRef,
    gw: SigRef,
    gr: SigRef,
    cmd: SigRef,
    tail: SigRef,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> Option<u32>, start: u32, limit: usize, var: Variant, idle: bool) -> Built {
    let cc = isa.default_call_conv();
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let mk = |b: &mut FunctionBuilder, cc: CallConv, params: &[Type], ret: Option<Type>| -> SigRef {
        let mut s = Signature::new(cc);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.extend(ret.iter().map(|&t| AbiParam::new(t)));
        b.import_signature(s)
    };
    let sigs = Sigs {
        load: mk(&mut b, cc, &[I64, I32, I32], Some(I64)),
        store: mk(&mut b, cc, &[I64, I32, I32, I32], Some(I32)),
        cop: mk(&mut b, cc, &[I64, I32, I32, I32], Some(I64)),
        op: mk(&mut b, cc, &[I64, I32], None),
        gw: mk(&mut b, cc, &[I64, I32, I32], None),
        gr: mk(&mut b, cc, &[I64, I32], Some(I32)),
        cmd: mk(&mut b, cc, &[I64], None),
        tail: mk(&mut b, CallConv::Tail, &[I64], None),
    };
    let mut e = Emitter { b, code, ctx, sigs, rc: [None; 34], known: [None; 32], old: None, pend: None, t: Timing::default(), cop2_ok: false, peeks: Vec::new(), iso: var.iso, idle: None };
    if idle && var == Variant::default() {
        if let Some((t, mut p)) = idle_loop(code, start) {
            e.idle = Some(t);
            e.peeks.append(&mut p);
        }
    }
    e.known[0] = Some(0);
    let fl = MemFlagsData::trusted();
    if var.ld_reg != 0 {
        let v = e.b.ins().load(I32, fl, ctx, o::LD_VAL);
        let z = e.k(0);
        e.b.ins().store(fl, z, ctx, o::LD_REG);
        e.pend = Some((var.ld_reg as usize, v));
    }
    let fetch = fetch_cost(start);
    let mut pc = start;
    let mut count = 0usize;
    if var.slot {
        // Une seule instruction, dont la suite est dans l'état.
        let target = e.b.ins().load(I32, fl, ctx, o::NEXT_PC);
        let flags = e.b.ins().load(I32, fl, ctx, o::IN_SLOT);
        let z = e.k(0);
        e.b.ins().store(fl, z, ctx, o::IN_SLOT);
        let op = code(pc).unwrap_or(0);
        count = 1;
        e.t.account(op, fetch);
        if is_branch(op) {
            e.slot_branch(op, target);
        } else {
            e.begin();
            if let Flow::Next = e.instr(op, pc, Some(Slot { target, flags })) {
                e.end();
                e.exit_dyn(target, !ends_block(op));
            }
        }
        pc = pc.wrapping_add(4);
    } else {
        loop {
            let op = code(pc);
            let Some(op) = op.filter(|_| count < limit) else {
                e.exit_static(pc, true);
                break;
            };
            count += 1;
            e.t.account(op, fetch);
            e.begin();
            if is_branch(op) {
                count += e.branch(op, pc, fetch);
                pc = pc.wrapping_add(8);
                break;
            }
            match e.instr(op, pc, None) {
                Flow::Next => {
                    e.end();
                    pc = pc.wrapping_add(4);
                    if ends_block(op) {
                        e.exit_static(pc, false);
                        break;
                    }
                }
                Flow::Ended => {
                    pc = pc.wrapping_add(4);
                    break;
                }
            }
        }
    }
    let Emitter { mut b, peeks, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end: pc, peeks }
}

/// Boucle d'attente commençant en `start` : adresse reprise par son saut, et mots lus au-delà du bloc.
/// - boucle sur elle-même qui ne fait que relire la mémoire vive à des adresses fixes ;
/// - attente de l'image de la bibliothèque de la console : compteur relu, et à chaque tour un délai de
///   garde décompté dans la pile
#[allow(clippy::type_complexity)]
fn idle_loop(code: &dyn Fn(u32) -> Option<u32>, start: u32) -> Option<((u32, Option<u32>), Vec<(u32, u32)>)> {
    let w = |i: u32| code(start.wrapping_add(i * 4));
    // LUI r ; LW r ; NOP ; SLT r, r, a ; BNE r, zéro, t ; NOP
    let p = [w(0)?, w(1)?, w(2)?, w(3)?, w(4)?, w(5)?];
    let r = p[0] >> 16 & 31;
    let bne = |op: u32, at: u32| at.wrapping_add(4).wrapping_add(((op as u16 as i16 as i32) << 2) as u32);
    if p[0] >> 26 == 15 && p[1] & 0xFFFF_0000 == 35 << 26 | r << 21 | r << 16 && p[2] == 0 && p[3] & !(31 << 16) == r << 21 | r << 11 | 42 && p[4] & 0xFFFF_0000 == 5 << 26 | r << 21 && p[5] == 0 {
        let t = bne(p[4], start.wrapping_add(16));
        let mut peeks = Vec::new();
        for i in 0..8u32 {
            let a = t.wrapping_add(i * 4);
            peeks.push((a, code(a)?));
        }
        let q: Vec<u32> = peeks.iter().map(|x| x.1).collect();
        let off = q[0] & 0xFFFF;
        let k = q[0] >> 16 & 31;
        let lw = 35 << 26 | 29 << 21 | k << 16 | off;
        if q[0] == lw && q[1] == 0 && q[2] == 9 << 26 | k << 21 | k << 16 | 0xFFFF && q[3] == 43 << 26 | 29 << 21 | k << 16 | off && q[4] == lw && q[5] == 0 && q[6] >> 26 == 5 && bne(q[6], t.wrapping_add(24)) == start && q[7] == 0 {
            return Some(((t, Some(off)), peeks));
        }
    }
    let mut known: [Option<u32>; 32] = [None; 32];
    known[0] = Some(0);
    let (mut read, mut written) = (0u32, 0u32);
    for i in 0..12 {
        let op = w(i)?;
        let (s, t, d) = (op >> 21 & 31, op >> 16 & 31, op >> 11 & 31);
        let imm = op as u16 as i16 as i32 as u32;
        let (mut rd, mut wr) = (0u32, 0u32);
        let mut k = None;
        match op >> 26 {
            0 if op == 0 => {}
            0 if matches!(op & 63, 0 | 2 | 3) => (rd, wr) = (1 << t, 1 << d),
            0 if matches!(op & 63, 33 | 35..=39 | 42 | 43) => (rd, wr) = (1 << s | 1 << t, 1 << d),
            9..=14 => {
                (rd, wr) = (1 << s, 1 << t);
                if op >> 26 == 9 {
                    k = known[s as usize].map(|x| x.wrapping_add(imm));
                } else if op >> 26 == 13 {
                    k = known[s as usize].map(|x| x | op & 0xFFFF);
                }
            }
            15 => {
                wr = 1 << t;
                k = Some(op << 16);
            }
            32..=37 if op >> 26 != 34 => {
                let a = known[s as usize]?.wrapping_add(imm);
                if a & 0x5F80_0000 != 0 {
                    return None;
                }
                (rd, wr) = (1 << s, 1 << t);
            }
            4 | 5 if i > 0 && w(i + 1)? == 0 && bne(op, start.wrapping_add(i * 4)) == start => {
                read |= (1 << s | 1 << t) & !written;
                return (read & written & !1 == 0).then_some(((start, None), Vec::new()));
            }
            _ => return None,
        }
        read |= rd & !written;
        written |= wr & !1;
        for x in 1..32 {
            if wr & 1 << x != 0 {
                known[x as usize] = k;
            }
        }
    }
    None
}

/// Le registre `r` est lu ou écrit avec retard par `op` (le chargement en attente ne peut pas être rangé avant).
pub fn sees(op: u32, r: usize) -> bool {
    let rs = ((op >> 21) & 31) as usize;
    let rt = ((op >> 16) & 31) as usize;
    match op >> 26 {
        2 | 3 | 15 => false,
        1 | 6 | 7 | 8..=14 | 50 | 58 => rs == r,
        _ => rs == r || rt == r,
    }
}

impl Emitter<'_, '_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn gpr(&mut self, r: usize) -> Value {
        if r < 32 {
            if let Some(k) = self.known[r] {
                return self.k(k);
            }
        }
        if let Some((v, _)) = self.rc[r] {
            return v;
        }
        let v = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::GPR + 4 * r as i32);
        self.rc[r] = Some((v, false));
        v
    }
    fn set(&mut self, r: usize, v: Value) {
        if matches!(self.old, Some((o, _)) if o == r) {
            self.old = None;
        }
        if r != 0 {
            self.rc[r] = Some((v, true));
            if r < 32 {
                self.known[r] = None;
            }
        }
    }
    fn set_known(&mut self, r: usize, k: u32) {
        let v = self.k(k);
        self.set(r, v);
        if r != 0 {
            self.known[r] = Some(k);
        }
    }
    /// Chargement lancé par l'instruction en cours.
    fn set_delayed(&mut self, r: usize, v: Value) {
        if matches!(self.old, Some((o, _)) if o == r) {
            self.old = None;
        }
        self.pend = if r != 0 { Some((r, v)) } else { None };
    }
    fn begin(&mut self) {
        self.old = self.pend.take();
    }
    fn end(&mut self) {
        if let Some((r, v)) = self.old.take() {
            self.set(r, v);
        }
    }
    /// Registres changés écrits dans l'état (chargement arrivant compris) ; l'émetteur n'est pas changé :
    /// les autres chemins écrivent les leurs.
    fn flush(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 1..34 {
            if let Some((v, true)) = self.rc[r] {
                if matches!(self.old, Some((o, _)) if o == r) {
                    continue;
                }
                self.b.ins().store(fl, v, self.ctx, o::GPR + 4 * r as i32);
            }
        }
        if let Some((r, v)) = self.old {
            self.b.ins().store(fl, v, self.ctx, o::GPR + 4 * r as i32);
        }
    }
    fn store_state(&mut self, off: i32, v: Value) {
        self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, off);
    }
    /// Cycles du bloc retirés ; rend ce qui reste.
    fn charge(&mut self) -> Value {
        let l = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::LEFT);
        let l = self.b.ins().iadd_imm_s(l, -(self.t.cyc as i64));
        self.store_state(o::LEFT, l);
        l
    }
    fn ret(&mut self) {
        self.charge();
        self.b.ins().return_(&[]);
    }
    fn save_pend(&mut self) {
        if let Some((r, v)) = self.pend {
            let k = self.k(r as u32);
            self.store_state(o::LD_REG, k);
            self.store_state(o::LD_VAL, v);
        }
    }
    /// Sortie vers une adresse connue. `chain` : sans repasser par la machine.
    fn exit_static(&mut self, target: u32, chain: bool) {
        let saved = (self.rc, self.known, self.pend);
        let mut pending = false;
        if let Some((r, v)) = self.pend {
            let first = (self.code)(target);
            if let Some(op) = first.filter(|&op| !sees(op, r)) {
                self.peeks.push((target, op));
                self.pend = None;
                self.set(r, v);
            } else {
                self.save_pend();
                pending = true;
            }
        }
        self.flush();
        let p = self.k(target);
        self.store_state(o::PC, p);
        let l = if let Some((_, Some(off))) = self.idle.filter(|i| i.0 == target) {
            self.idle_stack(off)
        } else if self.idle.is_some_and(|i| i.0 == target) {
            // Rien ne change avant la prochaine échéance.
            let l = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::LEFT);
            let z = self.k(0);
            let l = self.b.ins().smin(l, z);
            self.store_state(o::LEFT, l);
            l
        } else {
            self.charge()
        };
        if chain && !pending && target & 3 == 0 {
            let fl = MemFlagsData::trusted();
            let go = self.b.create_block();
            let out = self.b.create_block();
            let z = self.k(0);
            let c = self.b.ins().icmp(IntCC::SignedGreaterThan, l, z);
            self.b.ins().brif(c, go, &[], out, &[]);
            self.b.switch_to_block(go);
            let banks = self.b.ins().load(I64, fl, self.ctx, o::BANKS);
            let t = self.b.ins().load(I64, fl, banks, ((target >> 20) * 8) as i32);
            let f = self.b.ins().load(I64, fl, t, ((target & 0xF_FFFC) * 2) as i32);
            self.b.ins().return_call_indirect(self.sigs.tail, f, &[self.ctx]);
            self.b.switch_to_block(out);
        }
        self.b.ins().return_(&[]);
        (self.rc, self.known, self.pend) = saved;
    }
    /// Attente avec délai dans la pile : tous les tours entiers qui tiennent avant l'échéance faits d'un
    /// coup (délai décompté d'autant, sans l'épuiser).
    fn idle_stack(&mut self, off: u32) -> Value {
        let l = self.charge();
        let sp = self.gpr(29);
        let a = self.b.ins().iadd_imm_s(sp, off as i16 as i64);
        let go = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I32);
        let m = self.b.ins().band_imm_u(a, 0x5F80_0003);
        self.b.ins().brif(m, done, &[l.into()], go, &[]);
        self.b.switch_to_block(go);
        let r = self.ram();
        let o = self.b.ins().band_imm_u(a, 0x1F_FFFF);
        let p = self.add_off(r, o);
        let fl = MemFlagsData::trusted();
        let cnt = self.b.ins().load(I32, fl, p, 0);
        let z = self.k(0);
        let pos = self.b.ins().smax(l, z);
        let k = self.k(IDLE_CYCLES);
        let n = self.b.ins().udiv(pos, k);
        let room = self.b.ins().iadd_imm_s(cnt, -2);
        let room = self.b.ins().smax(room, z);
        let n = self.b.ins().umin(n, room);
        let cnt = self.b.ins().isub(cnt, n);
        self.b.ins().store(fl, cnt, p, 0);
        let c = self.b.ins().imul(n, k);
        let l2 = self.b.ins().isub(l, c);
        self.store_state(o::LEFT, l2);
        self.b.ins().jump(done, &[l2.into()]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }

    fn exit_dyn(&mut self, target: Value, chain: bool) {
        self.save_pend();
        self.flush();
        self.store_state(o::PC, target);
        let l = self.charge();
        if chain && self.pend.is_none() {
            let fl = MemFlagsData::trusted();
            let go = self.b.create_block();
            let out = self.b.create_block();
            let z = self.k(0);
            let c = self.b.ins().icmp(IntCC::SignedGreaterThan, l, z);
            let a = self.b.ins().band_imm_u(target, 3);
            let a = self.b.ins().icmp(IntCC::Equal, a, z);
            let c = self.b.ins().band(c, a);
            self.b.ins().brif(c, go, &[], out, &[]);
            self.b.switch_to_block(go);
            let t64 = self.b.ins().uextend(I64, target);
            let banks = self.b.ins().load(I64, fl, self.ctx, o::BANKS);
            let i = self.b.ins().ushr_imm_s(t64, 20);
            let i = self.b.ins().ishl_imm_s(i, 3);
            let p = self.b.ins().iadd(banks, i);
            let t = self.b.ins().load(I64, fl, p, 0);
            let j = self.b.ins().band_imm_u(t64, 0xF_FFFC);
            let j = self.b.ins().ishl_imm_s(j, 1);
            let p = self.b.ins().iadd(t, j);
            let f = self.b.ins().load(I64, fl, p, 0);
            self.b.ins().return_call_indirect(self.sigs.tail, f, &[self.ctx]);
            self.b.switch_to_block(out);
        }
        self.b.ins().return_(&[]);
    }
    fn helper(&mut self, i: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * i as i32)
    }
    /// PC de l'instruction (et créneau) pour une exception éventuelle.
    fn set_fault(&mut self, pc: u32, slot: Option<Slot>) {
        let p = self.k(pc);
        self.store_state(o::PC, p);
        if let Some(s) = slot {
            self.store_state(o::NEXT_PC, s.target);
            self.store_state(o::IN_SLOT, s.flags);
        }
    }
    fn clear_fault(&mut self, slot: Option<Slot>) {
        if slot.is_some() {
            let z = self.k(0);
            self.store_state(o::IN_SLOT, z);
        }
    }
    /// Exception levée par l'instruction (termine le chemin en cours).
    fn raise(&mut self, code: u32, ce: u32, pc: u32, slot: Option<Slot>) {
        self.set_fault(pc, slot);
        let h = self.helper(H_EXC);
        let c = self.k(code | ce << 8);
        self.b.ins().call_indirect(self.sigs.op, h, &[self.ctx, c]);
        self.flush();
        self.ret();
    }
    fn cold(&mut self) -> cranelift_codegen::ir::Block {
        let b = self.b.create_block();
        self.b.set_cold_block(b);
        b
    }
    fn raise_if(&mut self, cond: Value, code: u32, pc: u32, slot: Option<Slot>) {
        let bad = self.cold();
        let ok = self.b.create_block();
        self.b.ins().brif(cond, bad, &[], ok, &[]);
        self.b.switch_to_block(bad);
        self.raise(code, 0, pc, slot);
        self.b.switch_to_block(ok);
    }
    /// Sortie si l'exception vient d'être prise par le runtime.
    fn exit_if_fault(&mut self, f: Value) {
        let bad = self.cold();
        let ok = self.b.create_block();
        self.b.ins().brif(f, bad, &[], ok, &[]);
        self.b.switch_to_block(bad);
        self.flush();
        self.ret();
        self.b.switch_to_block(ok);
    }
    fn ram(&mut self) -> Value {
        // Chargés dans le bloc courant : pas gardés d'un chemin à l'autre (`trusted` + readonly suffit à
        // l'optimiseur pour les regrouper).
        let mut fl = MemFlagsData::trusted();
        fl.set_readonly(true);
        self.b.ins().load(I64, fl, self.ctx, o::RAM)
    }
    fn lines(&mut self) -> Value {
        let mut fl = MemFlagsData::trusted();
        fl.set_readonly(true);
        self.b.ins().load(I64, fl, self.ctx, o::LINES)
    }
    fn scratch(&mut self) -> Value {
        let mut fl = MemFlagsData::trusted();
        fl.set_readonly(true);
        self.b.ins().load(I64, fl, self.ctx, o::SCRATCH)
    }

    fn host_load(&mut self, p: Value, kind: u32) -> Value {
        let fl = MemFlagsData::trusted();
        match kind {
            0 => self.b.ins().sload8(I32, fl, p, 0),
            1 => self.b.ins().uload8(I32, fl, p, 0),
            2 => self.b.ins().sload16(I32, fl, p, 0),
            3 => self.b.ins().uload16(I32, fl, p, 0),
            _ => self.b.ins().load(I32, fl, p, 0),
        }
    }
    fn add_off(&mut self, base: Value, off: Value) -> Value {
        let x = self.b.ins().uextend(I64, off);
        self.b.ins().iadd(base, x)
    }

    /// Lecture par le runtime ; l'exception éventuelle sort du bloc.
    fn slow_load(&mut self, va: Value, kind: u32, pc: u32, slot: Option<Slot>) -> Value {
        self.set_fault(pc, slot);
        let h = self.helper(H_LOAD);
        let info = self.k(kind | self.t.cyc << 8);
        let c = self.b.ins().call_indirect(self.sigs.load, h, &[self.ctx, va, info]);
        let r = self.b.inst_results(c)[0];
        let f = self.b.ins().ushr_imm_s(r, 32);
        self.exit_if_fault(f);
        self.clear_fault(slot);
        self.b.ins().ireduce(I32, r)
    }

    /// `ka` : adresse connue à la traduction.
    fn mem_load(&mut self, va: Value, ka: Option<u32>, kind: u32, pc: u32, slot: Option<Slot>) -> Value {
        let align = [0u32, 0, 1, 1, 3][kind as usize];
        if let Some(a) = ka {
            if a & align == 0 && a & 0x5F80_0000 == 0 {
                let r = self.ram();
                let p = self.b.ins().iadd_imm_u(r, (a & 0x1F_FFFF) as u64 as i64);
                return self.host_load(p, kind);
            }
            if a & 0x7FFF_FC00 != 0x1F80_0000 {
                return self.slow_load(va, kind, pc, slot);
            }
        }
        let fast = self.b.create_block();
        let next = self.cold();
        let sp = self.b.create_block();
        let slow = self.cold();
        let done = self.b.create_block();
        self.b.append_block_param(done, I32);
        let m = self.b.ins().band_imm_u(va, (0x5F80_0000u32 | align) as i64);
        self.b.ins().brif(m, next, &[], fast, &[]);
        self.b.switch_to_block(fast);
        let r = self.ram();
        let off = self.b.ins().band_imm_u(va, 0x1F_FFFF);
        let p = self.add_off(r, off);
        let v = self.host_load(p, kind);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(next);
        let m = self.b.ins().band_imm_u(va, (0x7FFF_FC00u32 | align) as i64);
        let c = self.b.ins().icmp_imm_u(IntCC::Equal, m, 0x1F80_0000);
        self.b.ins().brif(c, sp, &[], slow, &[]);
        self.b.switch_to_block(sp);
        let r = self.scratch();
        let off = self.b.ins().band_imm_u(va, 0x3FF);
        let p = self.add_off(r, off);
        let v = self.host_load(p, kind);
        // Scratchpad : sans l'attente de la mémoire vive.
        let l = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::LEFT);
        let l = self.b.ins().iadd_imm_s(l, LOAD_EXTRA as i64);
        self.store_state(o::LEFT, l);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(slow);
        let v = self.slow_load(va, kind, pc, slot);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }

    /// Écriture directe à l'adresse hôte `p` (genres 3 et 4 : SWL, SWR ; `va` : adresse de l'accès).
    fn host_store(&mut self, p: Value, va: Value, v: Value, kind: u32) {
        let fl = MemFlagsData::trusted();
        match kind {
            0 => {
                self.b.ins().istore8(fl, v, p, 0);
            }
            1 => {
                self.b.ins().istore16(fl, v, p, 0);
            }
            2 => {
                self.b.ins().store(fl, v, p, 0);
            }
            _ => {
                let w = self.b.ins().load(I32, fl, p, 0);
                let r = self.merge_store(kind == 3, va, v, w);
                self.b.ins().store(fl, r, p, 0);
            }
        }
    }
    fn merge_store(&mut self, left: bool, va: Value, v: Value, w: Value) -> Value {
        let a = self.b.ins().band_imm_u(va, 3);
        let sh = self.b.ins().ishl_imm_s(a, 3);
        let ones = self.k(u32::MAX);
        let (m, x) = if left {
            let k = self.k(24);
            let inv = self.b.ins().isub(k, sh);
            (self.b.ins().ushr(ones, inv), self.b.ins().ushr(v, inv))
        } else {
            (self.b.ins().ishl(ones, sh), self.b.ins().ishl(v, sh))
        };
        let keep = self.b.ins().band_not(w, m);
        self.b.ins().bor(keep, x)
    }
    fn merge_load(&mut self, left: bool, va: Value, cur: Value, w: Value) -> Value {
        let a = self.b.ins().band_imm_u(va, 3);
        let sh = self.b.ins().ishl_imm_s(a, 3);
        if left {
            let k = self.k(24);
            let inv = self.b.ins().isub(k, sh);
            let m = self.k(0x00FF_FFFF);
            let m = self.b.ins().ushr(m, sh);
            let keep = self.b.ins().band(cur, m);
            let x = self.b.ins().ishl(w, inv);
            self.b.ins().bor(keep, x)
        } else {
            let m = self.k(u32::MAX);
            let m = self.b.ins().ushr(m, sh);
            let keep = self.b.ins().band_not(cur, m);
            let x = self.b.ins().ushr(w, sh);
            self.b.ins().bor(keep, x)
        }
    }

    /// Rangement ; sort du bloc après l'instruction si du code traduit est réécrit.
    fn mem_store(&mut self, va: Value, ka: Option<u32>, v: Value, kind: u32, pc: u32, slot: Option<Slot>) {
        let align = [0u32, 1, 3, 0, 0][kind as usize];
        let keep = if kind >= 3 { !3u32 } else { !0 };
        let slow = self.cold();
        let done = self.b.create_block();
        let is_ram = !self.iso && ka.is_some_and(|a| a & align == 0 && a & 0x5F80_0000 == 0);
        let is_io = self.iso || (!is_ram && ka.is_some_and(|a| a & align != 0 || a & 0x7FFF_FC00 != 0x1F80_0000));
        if is_io {
            self.b.ins().jump(slow, &[]);
        } else {
            let check = self.b.create_block();
            let fast = self.b.create_block();
            let next = self.cold();
            if is_ram {
                self.b.ins().jump(check, &[]);
                self.b.switch_to_block(next);
                self.b.ins().jump(slow, &[]);
            } else {
                let m = self.b.ins().band_imm_u(va, (0x5F80_0000u32 | align) as i64);
                self.b.ins().brif(m, next, &[], check, &[]);
                self.b.switch_to_block(next);
                let m = self.b.ins().band_imm_u(va, (0x7FFF_FC00u32 | align) as i64);
                let c = self.b.ins().icmp_imm_u(IntCC::Equal, m, 0x1F80_0000);
                let sp = self.b.create_block();
                self.b.ins().brif(c, sp, &[], slow, &[]);
                self.b.switch_to_block(sp);
                let r = self.scratch();
                let off = self.b.ins().band_imm_u(va, (0x3FF & keep) as i64);
                let p = self.add_off(r, off);
                self.host_store(p, va, v, kind);
                self.b.ins().jump(done, &[]);
            }
            self.b.switch_to_block(check);
            let off = self.b.ins().band_imm_u(va, (0x1F_FFFF & keep) as i64);
            let off64 = self.b.ins().uextend(I64, off);
            let lines = self.lines();
            let i = self.b.ins().ushr_imm_s(off64, 6);
            let lp = self.b.ins().iadd(lines, i);
            let flag = self.b.ins().load(I8, MemFlagsData::trusted(), lp, 0);
            self.b.ins().brif(flag, slow, &[], fast, &[]);
            self.b.switch_to_block(fast);
            let r = self.ram();
            let p = self.b.ins().iadd(r, off64);
            self.host_store(p, va, v, kind);
            self.b.ins().jump(done, &[]);
        }
        self.b.switch_to_block(slow);
        self.set_fault(pc, slot);
        let h = self.helper(H_STORE);
        let info = self.k(kind | self.t.cyc << 8);
        let c = self.b.ins().call_indirect(self.sigs.store, h, &[self.ctx, va, v, info]);
        let r = self.b.inst_results(c)[0];
        if slot.is_some() {
            let f = self.b.ins().band_imm_u(r, 1);
            self.exit_if_fault(f);
            self.clear_fault(slot);
            self.b.ins().jump(done, &[]);
        } else {
            // Exception ou code réécrit : le runtime a placé le PC (vecteur, ou instruction suivante).
            self.exit_if_fault(r);
            self.b.ins().jump(done, &[]);
        }
        self.b.switch_to_block(done);
    }

    fn cop2_check(&mut self, pc: u32, slot: Option<Slot>) {
        if self.cop2_ok {
            return;
        }
        self.cop2_ok = true;
        let sr = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::COP0 + 4 * SR as i32);
        let u = self.b.ins().band_imm_u(sr, 1 << 30);
        let bad = self.cold();
        let ok = self.b.create_block();
        self.b.ins().brif(u, ok, &[], bad, &[]);
        self.b.switch_to_block(bad);
        self.raise(EXC_CPU, 2, pc, slot);
        self.b.switch_to_block(ok);
    }
    fn gte_read(&mut self, r: usize) -> Value {
        match r {
            28 | 29 => {
                let h = self.helper(H_GTE_READ);
                let k = self.k(r as u32);
                let c = self.b.ins().call_indirect(self.sigs.gr, h, &[self.ctx, k]);
                self.b.inst_results(c)[0]
            }
            _ => {
                let r = if r == 15 { 14 } else { r };
                self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::GTE + 4 * r as i32)
            }
        }
    }
    fn gte_write(&mut self, r: usize, ctrl: bool, v: Value) {
        let off = o::GTE + 4 * r as i32 + if ctrl { 128 } else { 0 };
        let v = match if ctrl { gte::ctrl_kind(r) } else { gte::data_kind(r) } {
            0 => v,
            1 => {
                let h = self.b.ins().ireduce(I16, v);
                self.b.ins().sextend(I32, h)
            }
            2 => self.b.ins().band_imm_u(v, 0xFFFF),
            _ => {
                let h = self.helper(H_GTE_WRITE);
                let k = self.k(r as u32 | (ctrl as u32) << 5);
                self.b.ins().call_indirect(self.sigs.gw, h, &[self.ctx, k, v]);
                return;
            }
        };
        self.store_state(off, v);
    }

    fn cond01(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }

    /// Une instruction sans saut.
    fn instr(&mut self, op: u32, pc: u32, slot: Option<Slot>) -> Flow {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i32 as u32;
        match op >> 26 {
            0 => match op & 63 {
                0 | 2 | 3 => {
                    if op == 0 {
                        return Flow::Next;
                    }
                    let t = self.gpr(rt);
                    let r = match op & 63 {
                        _ if sa == 0 => t,
                        0 => self.b.ins().ishl_imm_s(t, sa as i64),
                        2 => self.b.ins().ushr_imm_s(t, sa as i64),
                        _ => self.b.ins().sshr_imm_s(t, sa as i64),
                    };
                    self.set(rd, r);
                }
                4 | 6 | 7 => {
                    let t = self.gpr(rt);
                    let s = self.gpr(rs);
                    let s = self.b.ins().band_imm_u(s, 31);
                    let r = match op & 63 {
                        4 => self.b.ins().ishl(t, s),
                        6 => self.b.ins().ushr(t, s),
                        _ => self.b.ins().sshr(t, s),
                    };
                    self.set(rd, r);
                }
                12 => {
                    self.raise(EXC_SYS, 0, pc, slot);
                    return Flow::Ended;
                }
                13 => {
                    self.raise(EXC_BP, 0, pc, slot);
                    return Flow::Ended;
                }
                16 | 18 => {
                    let v = self.gpr(if op & 63 == 16 { HI } else { LO });
                    self.set(rd, v);
                }
                17 | 19 => {
                    let v = self.gpr(rs);
                    self.rc[if op & 63 == 17 { HI } else { LO }] = Some((v, true));
                }
                24 | 25 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let (a, b) = if op & 63 == 24 {
                        (self.b.ins().sextend(I64, s), self.b.ins().sextend(I64, t))
                    } else {
                        (self.b.ins().uextend(I64, s), self.b.ins().uextend(I64, t))
                    };
                    let p = self.b.ins().imul(a, b);
                    let lo = self.b.ins().ireduce(I32, p);
                    let hi = self.b.ins().ushr_imm_s(p, 32);
                    let hi = self.b.ins().ireduce(I32, hi);
                    self.rc[LO] = Some((lo, true));
                    self.rc[HI] = Some((hi, true));
                }
                26 | 27 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let zero = self.k(0);
                    let one = self.k(1);
                    let dz = self.b.ins().icmp(IntCC::Equal, t, zero);
                    let (q, r, qz) = if op & 63 == 26 {
                        // Diviseur −1 (0x80000000 / −1) : sur 64 bits, sans piège.
                        let d = self.b.ins().select(dz, one, t);
                        let (a, d) = (self.b.ins().sextend(I64, s), self.b.ins().sextend(I64, d));
                        let q = self.b.ins().sdiv(a, d);
                        let m = self.b.ins().imul(q, d);
                        let r = self.b.ins().isub(a, m);
                        let (q, r) = (self.b.ins().ireduce(I32, q), self.b.ins().ireduce(I32, r));
                        let neg = self.b.ins().icmp(IntCC::SignedLessThan, s, zero);
                        let m1 = self.k(u32::MAX);
                        let qz = self.b.ins().select(neg, one, m1);
                        (q, r, qz)
                    } else {
                        let d = self.b.ins().select(dz, one, t);
                        let q = self.b.ins().udiv(s, d);
                        let m = self.b.ins().imul(q, d);
                        let r = self.b.ins().isub(s, m);
                        let qz = self.k(u32::MAX);
                        (q, r, qz)
                    };
                    let q = self.b.ins().select(dz, qz, q);
                    let r = self.b.ins().select(dz, s, r);
                    self.rc[LO] = Some((q, true));
                    self.rc[HI] = Some((r, true));
                }
                32 | 34 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let (r, ov) = self.add_ov(s, t, op & 63 == 34);
                    self.raise_if(ov, EXC_OV, pc, slot);
                    self.set(rd, r);
                }
                33 | 35..=39 | 42 | 43 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let r = match op & 63 {
                        33 if rt == 0 => s,
                        33 if rs == 0 => t,
                        37 if rt == 0 => s,
                        37 if rs == 0 => t,
                        33 => self.b.ins().iadd(s, t),
                        35 => self.b.ins().isub(s, t),
                        36 => self.b.ins().band(s, t),
                        37 => self.b.ins().bor(s, t),
                        38 => self.b.ins().bxor(s, t),
                        39 => {
                            let x = self.b.ins().bor(s, t);
                            self.b.ins().bnot(x)
                        }
                        _ => {
                            let cc = if op & 63 == 42 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan };
                            let c = self.b.ins().icmp(cc, s, t);
                            self.cond01(c)
                        }
                    };
                    self.set(rd, r);
                }
                _ => {
                    self.raise(EXC_RI, 0, pc, slot);
                    return Flow::Ended;
                }
            },
            8 => {
                let s = self.gpr(rs);
                let i = self.k(simm);
                let (r, ov) = self.add_ov(s, i, false);
                self.raise_if(ov, EXC_OV, pc, slot);
                self.set(rt, r);
            }
            9 | 13 if self.known[rs].is_some() => {
                let k = self.known[rs].unwrap();
                self.set_known(rt, if op >> 26 == 9 { k.wrapping_add(simm) } else { k | imm });
            }
            9 => {
                let s = self.gpr(rs);
                let r = self.b.ins().iadd_imm_s(s, simm as i32 as i64);
                self.set(rt, r);
            }
            10 | 11 => {
                let s = self.gpr(rs);
                let cc = if op >> 26 == 10 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan };
                let i = self.k(simm);
                let c = self.b.ins().icmp(cc, s, i);
                let r = self.cond01(c);
                self.set(rt, r);
            }
            12..=14 => {
                let s = self.gpr(rs);
                let i = self.k(imm);
                let r = match op >> 26 {
                    12 => self.b.ins().band(s, i),
                    13 => self.b.ins().bor(s, i),
                    _ => self.b.ins().bxor(s, i),
                };
                self.set(rt, r);
            }
            15 => self.set_known(rt, imm << 16),
            18 if op & (1 << 25) != 0 => {
                self.cop2_check(pc, slot);
                let fl = MemFlagsData::trusted();
                let tb = self.b.ins().load(I64, fl, self.ctx, o::GTE_TABLE);
                let f = self.b.ins().load(I64, fl, tb, gte::table_index(op) as i32 * 8);
                let g = self.b.ins().iadd_imm_s(self.ctx, o::GTE as i64);
                self.b.ins().call_indirect(self.sigs.cmd, f, &[g]);
            }
            18 if matches!(rs, 0 | 2 | 4 | 6) => {
                self.cop2_check(pc, slot);
                match rs {
                    0 => {
                        let v = self.gte_read(rd);
                        self.set_delayed(rt, v);
                    }
                    2 => {
                        let v = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::GTE + 128 + 4 * rd as i32);
                        self.set_delayed(rt, v);
                    }
                    _ => {
                        let v = self.gpr(rt);
                        self.gte_write(rd, rs == 6, v);
                    }
                }
            }
            16..=19 => {
                // COP0 (et coprocesseurs absents) : routine du runtime partagée avec l'interpréteur.
                let v = self.gpr(rt);
                self.set_fault(pc, slot);
                let h = self.helper(H_COP);
                let (k, c) = (self.k(op), self.k(self.t.cyc));
                let call = self.b.ins().call_indirect(self.sigs.cop, h, &[self.ctx, k, v, c]);
                let r = self.b.inst_results(call)[0];
                let f = self.b.ins().ushr_imm_s(r, 32);
                self.exit_if_fault(f);
                self.clear_fault(slot);
                self.cop2_ok = false;
                if rs == 0 || rs == 2 {
                    let x = self.b.ins().ireduce(I32, r);
                    self.set_delayed(rt, x);
                }
            }
            32 | 33 | 35 | 36 | 37 => {
                let kind = match op >> 26 {
                    32 => 0,
                    36 => 1,
                    33 => 2,
                    37 => 3,
                    _ => 4,
                };
                let (va, ka) = self.vaddr(rs, simm);
                let v = self.mem_load(va, ka, kind, pc, slot);
                self.set_delayed(rt, v);
            }
            34 | 38 => {
                let (va, ka) = self.vaddr(rs, simm);
                let cur = match self.old {
                    Some((r, v)) if r == rt => v,
                    _ => self.gpr(rt),
                };
                let al = self.b.ins().band_imm_s(va, -4);
                let w = self.mem_load(al, ka.map(|a| a & !3), 4, pc, slot);
                let r = self.merge_load(op >> 26 == 34, va, cur, w);
                self.set_delayed(rt, r);
            }
            40 | 41 | 43 | 42 | 46 => {
                let kind = match op >> 26 {
                    40 => 0,
                    41 => 1,
                    43 => 2,
                    42 => 3,
                    _ => 4,
                };
                let (va, ka) = self.vaddr(rs, simm);
                let v = self.gpr(rt);
                self.mem_store(va, ka, v, kind, pc, slot);
            }
            50 => {
                self.cop2_check(pc, slot);
                let (va, ka) = self.vaddr(rs, simm);
                let v = self.mem_load(va, ka, 4, pc, slot);
                self.gte_write(rt, false, v);
            }
            58 => {
                self.cop2_check(pc, slot);
                let (va, ka) = self.vaddr(rs, simm);
                let v = self.gte_read(rt);
                self.mem_store(va, ka, v, 2, pc, slot);
            }
            48 | 49 | 51 | 56 | 57 | 59 => {
                // LWCz, SWCz d'un coprocesseur absent : autorisé, l'accès a lieu ; sinon exception.
                let n = (op >> 26) & 3;
                let sr = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::COP0 + 4 * SR as i32);
                let u = self.b.ins().band_imm_u(sr, 1i64 << (28 + n));
                let bad = self.cold();
                let ok = self.b.create_block();
                let (va, ka) = self.vaddr(rs, simm);
                self.b.ins().brif(u, ok, &[], bad, &[]);
                self.b.switch_to_block(bad);
                self.raise(EXC_CPU, n, pc, slot);
                self.b.switch_to_block(ok);
                if op >> 26 < 56 {
                    self.mem_load(va, ka, 4, pc, slot);
                } else {
                    let z = self.k(0);
                    self.mem_store(va, ka, z, 2, pc, slot);
                }
            }
            _ => {
                self.raise(EXC_RI, 0, pc, slot);
                return Flow::Ended;
            }
        }
        Flow::Next
    }

    fn vaddr(&mut self, rs: usize, simm: u32) -> (Value, Option<u32>) {
        if let Some(k) = self.known[rs] {
            let a = k.wrapping_add(simm);
            return (self.k(a), Some(a));
        }
        let s = self.gpr(rs);
        (if simm == 0 { s } else { self.b.ins().iadd_imm_s(s, simm as i32 as i64) }, None)
    }

    /// Somme ou différence et dépassement signé.
    fn add_ov(&mut self, s: Value, t: Value, sub: bool) -> (Value, Value) {
        let r = if sub { self.b.ins().isub(s, t) } else { self.b.ins().iadd(s, t) };
        let x = self.b.ins().bxor(s, r);
        let y = if sub { self.b.ins().bxor(s, t) } else { self.b.ins().bxor(t, r) };
        let z = self.b.ins().band(x, y);
        (r, self.b.ins().ushr_imm_s(z, 31))
    }

    /// Condition, cible et lien d'un saut ; `after` : adresse de l'instruction qui suit (le créneau).
    fn branch_parts(&mut self, op: u32, after: Target) -> (Option<Value>, Target, Option<usize>) {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let simm = (op & 0xFFFF) as u16 as i16 as i32 as u32;
        let rel = match after {
            Target::Const(a) => Target::Const(a.wrapping_add(simm << 2)),
            Target::Dyn(v) if matches!(op >> 26, 1 | 4..=7) => Target::Dyn(self.b.ins().iadd_imm_s(v, (simm << 2) as i32 as i64)),
            t => t,
        };
        match op >> 26 {
            0 => {
                let t = self.gpr(rs);
                (None, Target::Dyn(t), (op & 63 == 9).then_some(rd))
            }
            1 => {
                let s = self.gpr(rs);
                let cc = if rt & 1 == 0 { IntCC::SignedLessThan } else { IntCC::SignedGreaterThanOrEqual };
                let z = self.k(0);
                let c = self.b.ins().icmp(cc, s, z);
                (Some(c), rel, (rt & 30 == 16).then_some(31))
            }
            2 | 3 => {
                let low = (op & 0x03FF_FFFF) << 2;
                let t = match after {
                    Target::Const(a) => Target::Const(a & 0xF000_0000 | low),
                    Target::Dyn(v) => {
                        let h = self.b.ins().band_imm_u(v, 0xF000_0000);
                        Target::Dyn(self.b.ins().bor_imm_u(h, low as i64))
                    }
                };
                (None, t, (op >> 26 == 3).then_some(31))
            }
            4 | 5 => {
                let s = self.gpr(rs);
                let t = self.gpr(rt);
                if rs == rt && op >> 26 == 4 {
                    return (None, rel, None);
                }
                let cc = if op >> 26 == 4 { IntCC::Equal } else { IntCC::NotEqual };
                (Some(self.b.ins().icmp(cc, s, t)), rel, None)
            }
            _ => {
                let s = self.gpr(rs);
                let cc = if op >> 26 == 6 { IntCC::SignedLessThanOrEqual } else { IntCC::SignedGreaterThan };
                let z = self.k(0);
                (Some(self.b.ins().icmp(cc, s, z)), rel, None)
            }
        }
    }

    /// Saut en `pc` et son créneau ; termine le bloc. Rend le nombre d'instructions du créneau comptées.
    fn branch(&mut self, op: u32, pc: u32, fetch: u32) -> usize {
        let after = pc.wrapping_add(4);
        let (cond, target, link) = self.branch_parts(op, Target::Const(after));
        if let Some(r) = link {
            self.set_known(r, pc.wrapping_add(8));
        }
        self.end();
        let slot_op = (self.code)(after);
        let tv = match target {
            Target::Const(t) => self.k(t),
            Target::Dyn(v) => v,
        };
        let (next, flags) = match cond {
            None => (tv, self.k(3)),
            Some(c) => {
                let no = self.k(pc.wrapping_add(8));
                let n = self.b.ins().select(c, tv, no);
                let x = self.cond01(c);
                let x = self.b.ins().ishl_imm_s(x, 1);
                (n, self.b.ins().bor_imm_u(x, 1))
            }
        };
        let Some(slot_op) = slot_op.filter(|&s| !is_branch(s)) else {
            // Saut dans le créneau (ou créneau illisible) : variante « créneau » du bloc suivant.
            self.store_state(o::NEXT_PC, next);
            self.store_state(o::IN_SLOT, flags);
            self.save_pend();
            self.flush();
            let p = self.k(after);
            self.store_state(o::PC, p);
            self.ret();
            return 0;
        };
        self.t.account(slot_op, fetch);
        self.begin();
        if let Flow::Next = self.instr(slot_op, after, Some(Slot { target: next, flags })) {
            self.end();
            let chain = !ends_block(slot_op);
            match (cond, target) {
                (None, Target::Const(t)) => self.exit_static(t, chain),
                (None, Target::Dyn(v)) => self.exit_dyn(v, chain),
                (Some(c), _) => {
                    let yes = self.b.create_block();
                    let no = self.b.create_block();
                    self.b.ins().brif(c, yes, &[], no, &[]);
                    self.b.switch_to_block(yes);
                    match target {
                        Target::Const(t) => self.exit_static(t, chain),
                        Target::Dyn(v) => self.exit_dyn(v, chain),
                    }
                    self.b.switch_to_block(no);
                    self.exit_static(pc.wrapping_add(8), chain);
                }
            }
        }
        1
    }

    /// Saut placé dans un créneau de saut : son propre créneau est la cible du premier.
    fn slot_branch(&mut self, op: u32, target: Value) {
        self.begin();
        let (cond, t2, link) = self.branch_parts(op, Target::Dyn(target));
        let next = self.b.ins().iadd_imm_s(target, 4);
        if let Some(r) = link {
            self.set(r, next);
        }
        self.end();
        let tv = match t2 {
            Target::Const(t) => self.k(t),
            Target::Dyn(v) => v,
        };
        let (n, flags) = match cond {
            None => (tv, self.k(3)),
            Some(c) => {
                let n = self.b.ins().select(c, tv, next);
                let x = self.cond01(c);
                let x = self.b.ins().ishl_imm_s(x, 1);
                (n, self.b.ins().bor_imm_u(x, 1))
            }
        };
        self.store_state(o::NEXT_PC, n);
        self.store_state(o::IN_SLOT, flags);
        self.store_state(o::PC, target);
        self.flush();
        self.ret();
    }
}
