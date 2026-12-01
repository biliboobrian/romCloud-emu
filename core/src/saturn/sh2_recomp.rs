//! Recompilateur du SH-2 de la Saturn : un bloc (jusqu'au prochain saut inconditionnel, `MAX_INSTRUCTIONS` au
//! plus) devient une fonction en code machine de l'appareil.
//!
//! - Registres et drapeaux dans des variables de Cranelift ; seuls ceux modifiés sont rangés aux sorties.
//! - Accès mémoire par des tables de pages de 4 Ko sur l'adresse entière (32 bits) ; sinon par le runtime.
//! - Les constantes lues relativement au PC sont figées dans le code (elles comptent comme du code : leur
//!   réécriture oublie le bloc).
//! - Branchement retardé et instruction suivante traduits ensemble. Un saut arrière vers le début du bloc reste
//!   dans le bloc tant que la tranche de temps n'est pas épuisée ; une boucle d'attente (qui ne fait que lire)
//!   rend le bit `IDLE` : la tranche est finie.
//! - Un changement demandé par une écriture (interruption, code réécrit) est vu à la fin du bloc ; il met
//!   `limit` à zéro pour quitter les boucles.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Block, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::sh2::{offsets as o, GBR, IMASK, M, MACH, MACL, PR, Q, S, T, VBR};

pub const MAX_INSTRUCTIONS: usize = 64;
const MAX_BLOCKS: usize = 220;
const REGS: usize = 26;

/// Le bloc est une boucle d'attente : rien ne changera avant le prochain événement.
pub const IDLE: u32 = 0x8000_0000;

/// (processeur, adresse, taille) → valeur.
pub const H_READ: usize = 0;
/// (processeur, adresse, valeur).
pub const H_WRITE8: usize = 1;
pub const H_WRITE16: usize = 2;
pub const H_WRITE32: usize = 3;
/// (processeur, vecteur, PC à empiler) : registres rangés.
pub const H_EXCEPTION: usize = 4;
/// (accumulateur, x, y, taille) → accumulateur : MAC avec saturation.
pub const H_MAC_SAT: usize = 5;

/// Cycles d'une instruction (branchement non pris) : approchés, attentes de mémoire moyennes comprises.
pub fn cost(op: u32) -> u32 {
    let k = op & 15;
    match op >> 12 {
        0x0 => match k {
            4..=6 | 12..=14 => 2,
            7 => 2,
            15 => 4,
            0xB if op == 0x002B => 4,
            0xB if op == 0x001B => 3,
            0x3 => 2,
            0xB => 2,
            _ => 1,
        },
        0x1 | 0x5 => 2,
        0x2 => match k {
            0..=2 | 4..=6 => 2,
            _ => 1,
        },
        0x3 if k == 5 || k == 13 => 2,
        0x4 => match op & 0xFF {
            0x0B | 0x2B => 2,
            0x1B => 4,
            0x07 | 0x17 | 0x27 => 3,
            0x02 | 0x12 | 0x22 | 0x03 | 0x13 | 0x23 | 0x06 | 0x16 | 0x26 => 2,
            _ if k == 15 => 4,
            _ => 1,
        },
        0x6 => match k {
            0..=2 | 4..=6 => 2,
            _ => 1,
        },
        0x8 => match op >> 8 & 15 {
            0 | 1 | 4 | 5 => 2,
            _ => 1,
        },
        0xA | 0xB => 2,
        0xC => match op >> 8 & 15 {
            0..=2 | 4..=6 => 2,
            3 => 8,
            12..=15 => 3,
            _ => 1,
        },
        _ => 1,
    }
}
/// Cycles de plus d'un branchement conditionnel pris.
pub fn taken(op: u32) -> u32 {
    if op & 0x0400 != 0 {
        1
    } else {
        2
    }
}

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Adresses (exclues) de fin du code lu, et mots constants lus hors de celui-ci.
    pub end: u32,
    pub literals: Vec<(u32, u32)>,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u16, start: u32, limit: usize) -> Built {
    let (b, looped, mask) = build_pass(isa, code, start, limit, 0);
    if !looped {
        return b;
    }
    build_pass(isa, code, start, limit, mask).0
}

struct Tr<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u32) -> u16,
    ctx: Value,
    regs: [Variable; REGS],
    cyc: Variable,
    /// Cycles ajoutés à `cyc` depuis le début d'un tour du bloc.
    base: u32,
    dirty: u32,
    written: u32,
    sig_read: SigRef,
    sig_write: SigRef,
    sig_mac: SigRef,
    rmap: Value,
    wmap: Value,
    start: u32,
    /// Adresse de l'instruction qui suit celle en cours.
    pc: u32,
    end: u32,
    literals: Vec<(u32, u32)>,
    header: Block,
    looped: bool,
    /// Boucle d'attente possible : ni écriture, ni registre modifié qui est lu au tour suivant.
    pure: bool,
    waits: bool,
    /// Registres lus avant d'être écrits.
    live_in: u32,
    set_any: u32,
    pass2: bool,
    ended: bool,
    sr_written: bool,
    /// Boucle d'attente (connu au second passage).
    idle: bool,
}

const IDLE_MARK: u32 = 1 << 31;

fn build_pass(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u16, start: u32, limit: usize, mask: u32) -> (Built, bool, u32) {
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
    b.seal_block(entry);
    let ctx = b.block_params(entry)[0];
    let mk = |b: &mut FunctionBuilder, params: &[Type], ret: Option<Type>| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.extend(ret.map(AbiParam::new));
        b.import_signature(s)
    };
    let sig_read = mk(&mut b, &[I64, I32, I32], Some(I32));
    let sig_write = mk(&mut b, &[I64, I32, I32], None);
    let sig_mac = mk(&mut b, &[I64, I32, I32, I32], Some(I64));
    let regs: [Variable; REGS] = std::array::from_fn(|_| b.declare_var(I32));
    let cyc = b.declare_var(I32);
    let fl = MemFlagsData::trusted();
    for (r, var) in regs.iter().enumerate() {
        let v = b.ins().load(I32, fl, ctx, o::R + 4 * r as i32);
        b.def_var(*var, v);
    }
    let z = b.ins().iconst(I32, 0);
    b.def_var(cyc, z);
    let rmap = b.ins().load(I64, fl, ctx, o::READ_MAP);
    let wmap = b.ins().load(I64, fl, ctx, o::WRITE_MAP);
    let pass2 = mask != 0;
    let header = b.create_block();
    b.ins().jump(header, &[]);
    b.switch_to_block(header);
    if !pass2 {
        b.seal_block(header);
    }
    let dirty = if pass2 { mask & (1 << REGS) - 1 } else { 0 };
    let mut t = Tr { b, code, ctx, regs, cyc, base: 0, dirty, written: 0, sig_read, sig_write, sig_mac, rmap, wmap, start, pc: start, end: start, literals: Vec::new(), header, looped: false, pure: true, waits: true, live_in: 0, set_any: 0, pass2, ended: false, sr_written: false, idle: mask & IDLE_MARK != 0 };
    let mut count = 0;
    loop {
        let after_sr = t.sr_written;
        if count >= limit || t.b.func.dfg.num_blocks() > MAX_BLOCKS {
            let p = t.k(t.pc);
            t.exit(p);
            break;
        }
        count += 1;
        t.step();
        if t.ended {
            break;
        }
        // Interruption possible après l'instruction qui suit une écriture de SR.
        if after_sr {
            let p = t.k(t.pc);
            t.exit(p);
            break;
        }
    }
    let looped = t.looped;
    // Au moins un bit, pour distinguer le second passage.
    let mut mask = t.written | 1 << T;
    if t.waits {
        mask |= IDLE_MARK;
    }
    let (end, literals) = (t.end, std::mem::take(&mut t.literals));
    let Tr { mut b, .. } = t;
    if pass2 {
        b.seal_block(header);
    }
    b.finalize(isa.frontend_config());
    (Built { func, instructions: count, end, literals }, looped, mask)
}

impl Tr<'_, '_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn get(&mut self, r: usize) -> Value {
        if self.set_any & 1 << r == 0 {
            self.live_in |= 1 << r;
        }
        self.b.use_var(self.regs[r])
    }
    fn set(&mut self, r: usize, v: Value) {
        self.dirty |= 1 << r;
        self.written |= 1 << r;
        self.set_any |= 1 << r;
        self.b.def_var(self.regs[r], v);
    }
    fn addk(&mut self, a: Value, n: u32) -> Value {
        if n == 0 {
            return a;
        }
        self.b.ins().iadd_imm_u(a, n as i32 as i64)
    }
    fn andk(&mut self, a: Value, m: u32) -> Value {
        self.b.ins().band_imm_u(a, m as i64)
    }
    fn shl(&mut self, a: Value, n: u32) -> Value {
        self.b.ins().ishl_imm_u(a, n as i64)
    }
    fn shr(&mut self, a: Value, n: u32) -> Value {
        self.b.ins().ushr_imm_u(a, n as i64)
    }
    fn or(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().bor(a, b)
    }
    fn bit(&mut self, a: Value, n: u32) -> Value {
        match n {
            31 => self.shr(a, 31),
            0 => self.andk(a, 1),
            _ => {
                let t = self.shr(a, n);
                self.andk(t, 1)
            }
        }
    }
    fn cmp(&mut self, c: IntCC, a: Value, b: Value) -> Value {
        let r = self.b.ins().icmp(c, a, b);
        self.b.ins().uextend(I32, r)
    }
    fn cmp0(&mut self, c: IntCC, a: Value) -> Value {
        let z = self.k(0);
        self.cmp(c, a, z)
    }
    fn sext(&mut self, a: Value, bits: u32) -> Value {
        let t = self.b.ins().ireduce(if bits == 8 { cranelift_codegen::ir::types::I8 } else { I16 }, a);
        self.b.ins().sextend(I32, t)
    }

    // --- Mémoire ---

    /// Entrée de la table : adresse de l'hôte moins l'adresse de la page, ou 0.
    fn page(&mut self, map: Value, a: Value) -> Value {
        let i = self.shr(a, 12);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let slot = self.b.ins().iadd(map, i);
        self.b.ins().load(I64, MemFlagsData::trusted(), slot, 0)
    }
    fn note_cycles(&mut self) {
        let c = self.b.use_var(self.cyc);
        let c = self.addk(c, self.base);
        self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, o::CYCLES);
    }
    fn helper(&mut self, i: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * i as i32)
    }
    fn rd(&mut self, a: Value, n: u32, signed: bool) -> Value {
        let p = self.page(self.rmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        self.b.ins().brif(p, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let a64 = self.b.ins().uextend(I64, a);
        let at = self.b.ins().iadd(p, a64);
        let fl = MemFlagsData::new().with_notrap();
        let v = match (n, signed) {
            (1, true) => self.b.ins().sload8(I32, fl, at, 0),
            (1, false) => self.b.ins().uload8(I32, fl, at, 0),
            (2, _) => {
                let v = self.b.ins().load(I16, fl, at, 0);
                let v = self.b.ins().bswap(v);
                if signed {
                    self.b.ins().sextend(I32, v)
                } else {
                    self.b.ins().uextend(I32, v)
                }
            }
            _ => {
                let v = self.b.ins().load(I32, fl, at, 0);
                self.b.ins().bswap(v)
            }
        };
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.note_cycles();
        let f = self.helper(H_READ);
        let nk = self.k(n);
        let call = self.b.ins().call_indirect(self.sig_read, f, &[self.ctx, a, nk]);
        let mut v = self.b.inst_results(call)[0];
        if signed && n < 4 {
            v = self.sext(v, n * 8);
        }
        self.b.ins().jump(done, &[v.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    fn wr(&mut self, a: Value, v: Value, n: u32) {
        self.pure = false;
        let p = self.page(self.wmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.ins().brif(p, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let a64 = self.b.ins().uextend(I64, a);
        let at = self.b.ins().iadd(p, a64);
        let fl = MemFlagsData::new().with_notrap();
        match n {
            1 => {
                self.b.ins().istore8(fl, v, at, 0);
            }
            2 => {
                let t = self.b.ins().ireduce(I16, v);
                let t = self.b.ins().bswap(t);
                self.b.ins().store(fl, t, at, 0);
            }
            _ => {
                let t = self.b.ins().bswap(v);
                self.b.ins().store(fl, t, at, 0);
            }
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.note_cycles();
        let f = self.helper(match n {
            1 => H_WRITE8,
            2 => H_WRITE16,
            _ => H_WRITE32,
        });
        self.b.ins().call_indirect(self.sig_write, f, &[self.ctx, a, v]);
        self.b.ins().jump(done, &[]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
    }
    fn literal(&mut self, a: u32, n: u32) -> u32 {
        self.literals.push((a, n));
        let hi = (self.code)(a) as u32;
        if n == 2 {
            hi as u16 as i16 as i32 as u32
        } else {
            hi << 16 | (self.code)(a.wrapping_add(2)) as u32
        }
    }
    fn push(&mut self, r: usize, v: Value) {
        let a = self.get(r);
        let a = self.addk(a, -4i32 as u32);
        self.wr(a, v, 4);
        self.set(r, a);
    }
    fn pop(&mut self, r: usize) -> Value {
        let a = self.get(r);
        let v = self.rd(a, 4, false);
        let n = self.addk(a, 4);
        self.set(r, n);
        v
    }
    fn sr(&mut self) -> Value {
        let mut v = self.get(IMASK);
        v = self.shl(v, 4);
        for (r, b) in [(T, 0), (S, 1), (Q, 8), (M, 9)] {
            let mut f = self.get(r);
            if b != 0 {
                f = self.shl(f, b);
            }
            v = self.or(v, f);
        }
        v
    }
    fn set_sr(&mut self, v: Value) {
        for (r, b) in [(T, 0), (S, 1), (Q, 8), (M, 9)] {
            let f = self.bit(v, b);
            self.set(r, f);
        }
        let i = self.shr(v, 4);
        let i = self.andk(i, 15);
        self.set(IMASK, i);
        self.sr_written = true;
        self.pure = false;
    }

    // --- Sorties ---

    fn flush(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..REGS {
            if self.dirty & 1 << r != 0 {
                let v = self.b.use_var(self.regs[r]);
                self.b.ins().store(fl, v, self.ctx, o::R + 4 * r as i32);
            }
        }
    }
    fn ret(&mut self, idle: bool) {
        let c = self.b.use_var(self.cyc);
        let c = self.addk(c, self.base | if idle { IDLE } else { 0 });
        self.b.ins().return_(&[c]);
    }
    fn exit_with(&mut self, pc: Value, idle: bool) {
        self.flush();
        self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, o::PC);
        self.ret(idle);
    }
    fn exit(&mut self, pc: Value) {
        self.exit_with(pc, false);
        self.ended = true;
    }
    /// Sortie vers une adresse connue, peut-être le début du bloc.
    fn leave(&mut self, to: u32) {
        let p = self.k(to);
        if to != self.start {
            self.exit_with(p, false);
            return;
        }
        self.looped = true;
        // Seul le code jusqu'à ce saut est dans la boucle.
        self.waits &= self.pure && self.live_in & self.set_any == 0;
        if !self.pass2 {
            self.exit_with(p, false);
            return;
        }
        if self.idle {
            self.exit_with(p, true);
            return;
        }
        // Tour suivant tant que la tranche n'est pas finie.
        let c = self.b.use_var(self.cyc);
        let c = self.addk(c, self.base);
        let limit = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::LIMIT);
        let more = self.b.ins().icmp(IntCC::SignedLessThan, c, limit);
        let (again, out) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(more, again, &[], out, &[]);
        self.b.seal_block(again);
        self.b.seal_block(out);
        self.b.switch_to_block(again);
        let old = self.b.use_var(self.cyc);
        self.b.def_var(self.cyc, c);
        self.b.ins().jump(self.header, &[]);
        self.b.switch_to_block(out);
        self.b.def_var(self.cyc, old);
        self.exit_with(p, false);
    }
    /// Si `c` : saut à `to`, `n` cycles de plus.
    fn branch(&mut self, c: Value, n: u32, to: u32) {
        let (out, cont) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(c, out, &[], cont, &[]);
        self.b.seal_block(out);
        self.b.seal_block(cont);
        self.b.switch_to_block(out);
        self.base += n;
        self.leave(to);
        self.base -= n;
        self.b.switch_to_block(cont);
    }
    /// Exception : termine le bloc.
    fn exception(&mut self, vector: u32, pc: u32) {
        self.flush();
        self.pure = false;
        let f = self.helper(H_EXCEPTION);
        let (v, p) = (self.k(vector), self.k(pc));
        self.b.ins().call_indirect(self.sig_write, f, &[self.ctx, v, p]);
        self.ret(false);
        self.ended = true;
    }

    // --- Instructions ---

    fn fetch(&mut self) -> u32 {
        let op = (self.code)(self.pc) as u32;
        self.pc = self.pc.wrapping_add(2);
        self.end = self.end.max(self.pc);
        self.base += cost(op);
        op
    }
    fn step(&mut self) {
        let op = self.fetch();
        if super::sh2::branches(op) {
            self.branch_op(op);
        } else {
            self.exec(op);
        }
    }
    /// Instruction du créneau de retard ; faux si elle y est interdite (exception levée).
    fn delay(&mut self) -> bool {
        let at = self.pc.wrapping_sub(2);
        let op = self.fetch();
        if super::sh2::branches(op) {
            self.base -= cost(op);
            self.exception(6, at);
            return false;
        }
        self.exec_slot(op, at)
    }
    fn exec_slot(&mut self, op: u32, branch: u32) -> bool {
        if !super::sh2::legal(op) {
            self.exception(6, branch);
            return false;
        }
        self.exec(op);
        true
    }
    fn branch_op(&mut self, op: u32) {
        let n = (op >> 8 & 15) as usize;
        let next = self.pc.wrapping_add(2);
        match op >> 12 {
            0x0 => match op & 0xFF {
                0x03 | 0x23 => {
                    let r = self.get(n);
                    let to = self.addk(r, next);
                    if op & 0x20 == 0 {
                        let ret = self.k(next);
                        self.set(PR, ret);
                    }
                    self.jump(to);
                }
                0x0B => {
                    let pr = self.get(PR);
                    self.jump(pr);
                }
                _ => {
                    // RTE.
                    let pc = self.pop(15);
                    let sr = self.pop(15);
                    self.set_sr(sr);
                    self.jump(pc);
                }
            },
            0x4 => {
                let to = self.get(n);
                if op & 0x20 == 0 {
                    let ret = self.k(next);
                    self.set(PR, ret);
                }
                self.jump(to);
            }
            0x8 => {
                let to = next.wrapping_add((op as u8 as i8 as i32 as u32) << 1);
                let t = self.get(T);
                let c = if n & 2 == 0 { t } else { self.b.ins().bxor_imm_u(t, 1) };
                if n & 4 != 0 && !self.delay() {
                    return;
                }
                self.branch(c, taken(op), to);
            }
            0xA | 0xB => {
                let d = ((op << 20) as i32 >> 19) as u32;
                let to = next.wrapping_add(d);
                if op >> 12 == 0xB {
                    let ret = self.k(next);
                    self.set(PR, ret);
                }
                if self.delay() {
                    self.leave(to);
                    self.ended = true;
                }
            }
            _ => {
                // TRAPA.
                let pc = self.pc;
                self.exception(op & 0xFF, pc);
            }
        }
    }
    fn jump(&mut self, to: Value) {
        if self.delay() {
            self.exit(to);
        }
    }

    fn exec(&mut self, op: u32) {
        let n = (op >> 8 & 15) as usize;
        let m = (op >> 4 & 15) as usize;
        let i8_ = op & 0xFF;
        let si8 = op as u8 as i8 as i32 as u32;
        match op >> 12 {
            0x0 => match op & 0xF {
                0x2 if op >> 4 & 15 < 3 => {
                    let v = match op >> 4 & 3 {
                        0 => self.sr(),
                        1 => self.get(GBR),
                        _ => self.get(VBR),
                    };
                    self.set(n, v);
                }
                0x4..=0x6 => {
                    let (a, b) = (self.get(0), self.get(n));
                    let a = self.b.ins().iadd(a, b);
                    let v = self.get(m);
                    self.wr(a, v, 1 << (op & 3));
                }
                0x7 => {
                    let (a, b) = (self.get(n), self.get(m));
                    let v = self.b.ins().imul(a, b);
                    self.set(MACL, v);
                }
                0x8 if op & 0xFF0 < 0x30 => {
                    let v = self.k((op == 0x18) as u32);
                    if op == 0x28 {
                        self.set(MACH, v);
                        self.set(MACL, v);
                    } else {
                        self.set(T, v);
                    }
                }
                0x9 if op == 0x09 => {}
                0x9 if op == 0x19 => {
                    let z = self.k(0);
                    for r in [T, Q, M] {
                        self.set(r, z);
                    }
                }
                0x9 if op & 0xF0 == 0x20 => {
                    let t = self.get(T);
                    self.set(n, t);
                }
                0xA if op >> 4 & 15 < 3 => {
                    let v = self.get([MACH, MACL, PR][(op >> 4 & 3) as usize]);
                    self.set(n, v);
                }
                0xB if op == 0x1B => {
                    // SLEEP.
                    let one = self.k(1);
                    self.b.ins().store(MemFlagsData::trusted(), one, self.ctx, o::HALTED);
                    self.pure = false;
                    let p = self.k(self.pc);
                    self.exit(p);
                }
                0xC..=0xE => {
                    let (a, b) = (self.get(0), self.get(m));
                    let a = self.b.ins().iadd(a, b);
                    let v = self.rd(a, 1 << (op & 3), true);
                    self.set(n, v);
                }
                0xF => self.mac(n, m, 4),
                _ => self.illegal(),
            },
            0x1 => {
                let b = self.get(n);
                let a = self.addk(b, (op & 15) * 4);
                let v = self.get(m);
                self.wr(a, v, 4);
            }
            0x2 => self.group2(op, n, m),
            0x3 => self.group3(op, n, m),
            0x4 => self.group4(op, n, m),
            0x5 => {
                let b = self.get(m);
                let a = self.addk(b, (op & 15) * 4);
                let v = self.rd(a, 4, false);
                self.set(n, v);
            }
            0x6 => self.group6(op, n, m),
            0x7 => {
                let v = self.get(n);
                let v = self.addk(v, si8);
                self.set(n, v);
            }
            0x8 => {
                let d = op & 15;
                match n {
                    0 | 1 => {
                        let b = self.get(m);
                        let a = self.addk(b, d << n);
                        let v = self.get(0);
                        self.wr(a, v, 1 << n);
                    }
                    4 | 5 => {
                        let b = self.get(m);
                        let a = self.addk(b, d << (n - 4));
                        let v = self.rd(a, 1 << (n - 4), true);
                        self.set(0, v);
                    }
                    8 => {
                        let v = self.get(0);
                        let k = self.k(si8);
                        let t = self.cmp(IntCC::Equal, v, k);
                        self.set(T, t);
                    }
                    _ => self.illegal(),
                }
            }
            0x9 => {
                let v = self.literal(self.pc.wrapping_add(2).wrapping_add(i8_ * 2), 2);
                let v = self.k(v);
                self.set(n, v);
            }
            0xC => self.group_c(n, i8_),
            0xD => {
                let v = self.literal((self.pc.wrapping_add(2) & !3).wrapping_add(i8_ * 4), 4);
                let v = self.k(v);
                self.set(n, v);
            }
            0xE => {
                let v = self.k(si8);
                self.set(n, v);
            }
            _ => self.illegal(),
        }
    }

    fn group2(&mut self, op: u32, n: usize, m: usize) {
        match op & 15 {
            0..=2 => {
                let a = self.get(n);
                let v = self.get(m);
                self.wr(a, v, 1 << (op & 3));
            }
            4..=6 => {
                let size = 1 << (op & 3);
                let v = self.get(m);
                let a = self.get(n);
                let a = self.addk(a, (size as u32).wrapping_neg());
                self.wr(a, v, size);
                self.set(n, a);
            }
            7 => {
                let (a, b) = (self.get(n), self.get(m));
                let (q, mm) = (self.bit(a, 31), self.bit(b, 31));
                self.set(Q, q);
                self.set(M, mm);
                let t = self.b.ins().bxor(q, mm);
                self.set(T, t);
            }
            8 => {
                let (a, b) = (self.get(n), self.get(m));
                let t = self.b.ins().band(a, b);
                let t = self.cmp0(IntCC::Equal, t);
                self.set(T, t);
            }
            9 => {
                let (a, b) = (self.get(n), self.get(m));
                let v = self.b.ins().band(a, b);
                self.set(n, v);
            }
            10 => {
                let (a, b) = (self.get(n), self.get(m));
                let v = if n == m { self.k(0) } else { self.b.ins().bxor(a, b) };
                self.set(n, v);
            }
            11 => {
                let (a, b) = (self.get(n), self.get(m));
                let v = self.b.ins().bor(a, b);
                self.set(n, v);
            }
            12 => {
                // CMP/STR : octet nul dans l'un xor l'autre.
                let (a, b) = (self.get(n), self.get(m));
                let x = self.b.ins().bxor(a, b);
                let y = self.b.ins().iadd_imm_s(x, -0x0101_0101);
                let z = self.b.ins().bnot(x);
                let v = self.b.ins().band(y, z);
                let v = self.andk(v, 0x8080_8080);
                let t = self.cmp0(IntCC::NotEqual, v);
                self.set(T, t);
            }
            13 => {
                let (a, b) = (self.get(n), self.get(m));
                let (h, l) = (self.shl(b, 16), self.shr(a, 16));
                let v = self.or(h, l);
                self.set(n, v);
            }
            14 | 15 => {
                let (a, b) = (self.get(n), self.get(m));
                let (a, b) = if op & 1 != 0 { (self.sext(a, 16), self.sext(b, 16)) } else { (self.andk(a, 0xFFFF), self.andk(b, 0xFFFF)) };
                let v = self.b.ins().imul(a, b);
                self.set(MACL, v);
            }
            _ => self.illegal(),
        }
    }

    fn group3(&mut self, op: u32, n: usize, m: usize) {
        let cc = match op & 15 {
            0 => Some(IntCC::Equal),
            2 => Some(IntCC::UnsignedGreaterThanOrEqual),
            3 => Some(IntCC::SignedGreaterThanOrEqual),
            6 => Some(IntCC::UnsignedGreaterThan),
            7 => Some(IntCC::SignedGreaterThan),
            _ => None,
        };
        if matches!(op & 15, 1 | 9) {
            return self.illegal();
        }
        let (a, b) = (self.get(n), self.get(m));
        if let Some(cc) = cc {
            let t = self.cmp(cc, a, b);
            self.set(T, t);
            return;
        }
        match op & 15 {
            4 => {
                // DIV1 : Rn ← (Rn << 1 | T) ∓ Rm.
                let (q0, mm, t0) = (self.get(Q), self.get(M), self.get(T));
                let top = self.shr(a, 31);
                let sh = self.shl(a, 1);
                let x = self.or(sh, t0);
                let b = if n == m { x } else { b };
                // Q = M : soustraction, sinon addition ; retenue ou emprunt sur 33 bits.
                let diff = self.b.ins().bxor(q0, mm);
                let neg = self.b.ins().isub(x, b);
                let pos = self.b.ins().iadd(x, b);
                let borrow = self.b.ins().icmp(IntCC::UnsignedLessThan, x, b);
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, pos, x);
                let r = self.b.ins().select(diff, pos, neg);
                let cb = self.b.ins().select(diff, carry, borrow);
                let cb = self.b.ins().uextend(I32, cb);
                self.set(n, r);
                let q = self.b.ins().bxor(top, mm);
                let q = self.b.ins().bxor(q, cb);
                self.set(Q, q);
                let t = self.b.ins().bxor(q, mm);
                let t = self.b.ins().bxor_imm_u(t, 1);
                self.set(T, t);
            }
            5 | 13 => {
                let (a, b) = if op & 8 != 0 { (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b)) } else { (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b)) };
                let p = self.b.ins().imul(a, b);
                let h = self.b.ins().ushr_imm_u(p, 32);
                let (h, l) = (self.b.ins().ireduce(I32, h), self.b.ins().ireduce(I32, p));
                self.set(MACH, h);
                self.set(MACL, l);
            }
            8 => {
                let v = self.b.ins().isub(a, b);
                self.set(n, v);
            }
            10 => {
                let t = self.get(T);
                let x = self.b.ins().isub(a, b);
                let v = self.b.ins().isub(x, t);
                let c1 = self.cmp(IntCC::UnsignedLessThan, a, b);
                let c2 = self.cmp(IntCC::UnsignedLessThan, x, t);
                let c = self.or(c1, c2);
                self.set(n, v);
                self.set(T, c);
            }
            11 => {
                let v = self.b.ins().isub(a, b);
                let x = self.b.ins().bxor(a, b);
                let y = self.b.ins().bxor(a, v);
                let z = self.b.ins().band(x, y);
                let t = self.shr(z, 31);
                self.set(n, v);
                self.set(T, t);
            }
            12 => {
                let v = self.b.ins().iadd(a, b);
                self.set(n, v);
            }
            14 => {
                let t = self.get(T);
                let x = self.b.ins().iadd(a, b);
                let v = self.b.ins().iadd(x, t);
                let c1 = self.cmp(IntCC::UnsignedLessThan, x, a);
                let c2 = self.cmp(IntCC::UnsignedLessThan, v, x);
                let c = self.or(c1, c2);
                self.set(n, v);
                self.set(T, c);
            }
            _ => {
                let v = self.b.ins().iadd(a, b);
                let x = self.b.ins().bxor(a, v);
                let y = self.b.ins().bxor(b, v);
                let z = self.b.ins().band(x, y);
                let t = self.shr(z, 31);
                self.set(n, v);
                self.set(T, t);
            }
        }
    }

    fn mac(&mut self, n: usize, m: usize, size: u32) {
        let a = self.get(n);
        let x = self.rd(a, size, true);
        let a = self.addk(a, size);
        self.set(n, a);
        let b = self.get(m);
        let y = self.rd(b, size, true);
        let b = self.addk(b, size);
        self.set(m, b);
        let (h, l) = (self.get(MACH), self.get(MACL));
        let (h64, l64) = (self.b.ins().uextend(I64, h), self.b.ins().uextend(I64, l));
        let h64 = self.b.ins().ishl_imm_u(h64, 32);
        let acc = self.b.ins().bor(h64, l64);
        let s = self.get(S);
        let [plain, sat, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I64);
        self.b.ins().brif(s, sat, &[], plain, &[]);
        self.b.seal_block(plain);
        self.b.seal_block(sat);
        self.b.switch_to_block(plain);
        let (x64, y64) = (self.b.ins().sextend(I64, x), self.b.ins().sextend(I64, y));
        let p = self.b.ins().imul(x64, y64);
        let r = self.b.ins().iadd(acc, p);
        self.b.ins().jump(done, &[r.into()]);
        self.b.switch_to_block(sat);
        self.b.set_cold_block(sat);
        let f = self.helper(H_MAC_SAT);
        let nk = self.k(size);
        let call = self.b.ins().call_indirect(self.sig_mac, f, &[acc, x, y, nk]);
        let r = self.b.inst_results(call)[0];
        self.b.ins().jump(done, &[r.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        let r = self.b.block_params(done)[0];
        let h = self.b.ins().ushr_imm_u(r, 32);
        let (h, l) = (self.b.ins().ireduce(I32, h), self.b.ins().ireduce(I32, r));
        self.set(MACH, h);
        self.set(MACL, l);
    }

    fn group4(&mut self, op: u32, n: usize, m: usize) {
        match op & 0xFF {
            0x00 | 0x20 => {
                let v = self.get(n);
                let t = self.shr(v, 31);
                let r = self.shl(v, 1);
                self.set(n, r);
                self.set(T, t);
            }
            0x01 | 0x21 => {
                let v = self.get(n);
                let t = self.andk(v, 1);
                let r = if op & 0x20 == 0 { self.shr(v, 1) } else { self.b.ins().sshr_imm_u(v, 1) };
                self.set(n, r);
                self.set(T, t);
            }
            0x04 | 0x24 => {
                let v = self.get(n);
                let t = self.shr(v, 31);
                let r = if op & 0x20 == 0 {
                    self.b.ins().rotl_imm_u(v, 1)
                } else {
                    let c = self.get(T);
                    let r = self.shl(v, 1);
                    self.or(r, c)
                };
                self.set(n, r);
                self.set(T, t);
            }
            0x05 | 0x25 => {
                let v = self.get(n);
                let t = self.andk(v, 1);
                let r = if op & 0x20 == 0 {
                    self.b.ins().rotr_imm_u(v, 1)
                } else {
                    let c = self.get(T);
                    let r = self.shr(v, 1);
                    let h = self.shl(c, 31);
                    self.or(r, h)
                };
                self.set(n, r);
                self.set(T, t);
            }
            0x08 | 0x18 | 0x28 => {
                let v = self.get(n);
                let r = self.shl(v, [2, 8, 16][(op >> 4 & 3) as usize]);
                self.set(n, r);
            }
            0x09 | 0x19 | 0x29 => {
                let v = self.get(n);
                let r = self.shr(v, [2, 8, 16][(op >> 4 & 3) as usize]);
                self.set(n, r);
            }
            0x10 => {
                let v = self.get(n);
                let r = self.addk(v, u32::MAX);
                self.set(n, r);
                let t = self.cmp0(IntCC::Equal, r);
                self.set(T, t);
            }
            0x11 | 0x15 => {
                let v = self.get(n);
                let t = self.cmp0(if op & 4 != 0 { IntCC::SignedGreaterThan } else { IntCC::SignedGreaterThanOrEqual }, v);
                self.set(T, t);
            }
            0x02 | 0x12 | 0x22 => {
                let v = self.get([MACH, MACL, PR][(op >> 4 & 3) as usize]);
                self.push(n, v);
            }
            0x03 | 0x13 | 0x23 => {
                let v = match op >> 4 & 3 {
                    0 => self.sr(),
                    1 => self.get(GBR),
                    _ => self.get(VBR),
                };
                self.push(n, v);
            }
            0x06 | 0x16 | 0x26 => {
                let v = self.pop(n);
                self.set([MACH, MACL, PR][(op >> 4 & 3) as usize], v);
            }
            0x07 => {
                let v = self.pop(n);
                self.set_sr(v);
            }
            0x17 | 0x27 => {
                let v = self.pop(n);
                self.set(if op & 0x10 != 0 { GBR } else { VBR }, v);
            }
            0x0A | 0x1A | 0x2A => {
                let v = self.get(n);
                self.set([MACH, MACL, PR][(op >> 4 & 3) as usize], v);
            }
            0x0E => {
                let v = self.get(n);
                self.set_sr(v);
            }
            0x1E | 0x2E => {
                let v = self.get(n);
                self.set(if op & 0x10 != 0 { GBR } else { VBR }, v);
            }
            0x1B => {
                let a = self.get(n);
                let v = self.rd(a, 1, false);
                let t = self.cmp0(IntCC::Equal, v);
                self.set(T, t);
                let w = self.b.ins().bor_imm_u(v, 0x80);
                self.wr(a, w, 1);
            }
            _ if op & 15 == 15 => self.mac(n, m, 2),
            _ => self.illegal(),
        }
    }

    fn group6(&mut self, op: u32, n: usize, m: usize) {
        let k = op & 15;
        if matches!(k, 0..=2 | 4..=6) {
            let size = 1 << (k & 3);
            let a = self.get(m);
            let v = self.rd(a, size, true);
            if k >= 4 && n != m {
                let na = self.addk(a, size);
                self.set(m, na);
            }
            self.set(n, v);
            return;
        }
        let v = self.get(m);
        let r = match k {
            3 => v,
            7 => self.b.ins().bnot(v),
            8 => {
                let h = self.andk(v, 0xFFFF_0000);
                let l = self.b.ins().ireduce(I16, v);
                let l = self.b.ins().bswap(l);
                let l = self.b.ins().uextend(I32, l);
                self.or(h, l)
            }
            9 => self.b.ins().rotl_imm_u(v, 16),
            10 => {
                let t = self.get(T);
                let x = self.b.ins().ineg(v);
                let r = self.b.ins().isub(x, t);
                let c1 = self.cmp0(IntCC::NotEqual, v);
                let c2 = self.cmp(IntCC::UnsignedLessThan, x, t);
                let c = self.or(c1, c2);
                self.set(T, c);
                r
            }
            11 => self.b.ins().ineg(v),
            12 => self.andk(v, 0xFF),
            13 => self.andk(v, 0xFFFF),
            14 => self.sext(v, 8),
            _ => self.sext(v, 16),
        };
        self.set(n, r);
    }

    fn group_c(&mut self, n: usize, i: u32) {
        match n {
            0..=2 => {
                let b = self.get(GBR);
                let a = self.addk(b, i << n);
                let v = self.get(0);
                self.wr(a, v, 1 << n);
            }
            4..=6 => {
                let b = self.get(GBR);
                let a = self.addk(b, i << (n - 4));
                let v = self.rd(a, 1 << (n - 4), true);
                self.set(0, v);
            }
            7 => {
                let a = self.k((self.pc.wrapping_add(2) & !3).wrapping_add(i * 4));
                self.set(0, a);
            }
            8..=11 => {
                let v = self.get(0);
                match n {
                    8 => {
                        let t = self.andk(v, i);
                        let t = self.cmp0(IntCC::Equal, t);
                        self.set(T, t);
                    }
                    9 => {
                        let r = self.andk(v, i);
                        self.set(0, r);
                    }
                    10 => {
                        let r = self.b.ins().bxor_imm_u(v, i as i64);
                        self.set(0, r);
                    }
                    _ => {
                        let r = self.b.ins().bor_imm_u(v, i as i64);
                        self.set(0, r);
                    }
                }
            }
            _ => {
                let (g, r) = (self.get(GBR), self.get(0));
                let a = self.b.ins().iadd(g, r);
                let v = self.rd(a, 1, false);
                let w = match n {
                    12 => {
                        let t = self.andk(v, i);
                        let t = self.cmp0(IntCC::Equal, t);
                        self.set(T, t);
                        return;
                    }
                    13 => self.andk(v, i),
                    14 => self.b.ins().bxor_imm_u(v, i as i64),
                    _ => self.b.ins().bor_imm_u(v, i as i64),
                };
                self.wr(a, w, 1);
            }
        }
    }

    fn illegal(&mut self) {
        let at = self.pc.wrapping_sub(2);
        self.exception(4, at);
    }
}
