//! Processeurs décrits une seule fois : la sémantique de chaque instruction (`Isa::step`) est écrite sur des
//! opérations abstraites (`Sem`), dont `Trans` fait du code machine et `Interp` des valeurs. L'interpréteur ne
//! sert qu'aux essais et aux entrées d'interruption. Comme les deux partagent la description, les essais
//! comparent surtout la génération du code ; l'exactitude est vérifiée par des vecteurs publics indépendants.
use std::marker::PhantomData;
use std::path::Path;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::{Blocks, Check, Span};
use crate::jit::BlockFn;

pub const REGS: usize = 32;

/// État commun : registres (drapeaux compris, un par case), PC, tables de pages des accès directs.
#[repr(C)]
#[derive(Clone)]
pub struct State {
    pub r: [u32; REGS],
    pub pc: u32,
    /// Cycles écoulés dans le bloc, notés avant les accès lents.
    pub cycles: u32,
    pub halted: u32,
    helpers: [usize; 8],
    read_map: usize,
    write_map: usize,
}

impl Default for State {
    fn default() -> State {
        State { r: [0; REGS], pc: 0, cycles: 0, halted: 0, helpers: [0; 8], read_map: 0, write_map: 0 }
    }
}

mod off {
    use super::State;
    use std::mem::offset_of;
    pub const R: i32 = offset_of!(State, r) as i32;
    pub const PC: i32 = offset_of!(State, pc) as i32;
    pub const CYCLES: i32 = offset_of!(State, cycles) as i32;
    pub const HALTED: i32 = offset_of!(State, halted) as i32;
    pub const HELPERS: i32 = offset_of!(State, helpers) as i32;
    pub const READ_MAP: i32 = offset_of!(State, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(State, write_map) as i32;
}

/// Opérations dont sont faites les instructions. Les valeurs sont des entiers de 32 bits.
pub trait Sem {
    type V: Copy;
    fn k(&mut self, v: u32) -> Self::V;
    fn add(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn mul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn and(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn or(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// Décalages de 0 à 31 positions.
    fn shl(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn shr(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn sar(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// Produit complet : mots fort et faible.
    fn mul_wide(&mut self, a: Self::V, b: Self::V, signed: bool) -> (Self::V, Self::V);
    /// Comparaisons : 0 ou 1.
    fn eq(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn ltu(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn lts(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn popcnt(&mut self, a: Self::V) -> Self::V;
    fn select(&mut self, c: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn get(&mut self, r: usize) -> Self::V;
    fn set(&mut self, r: usize, v: Self::V);
    /// Octet (ou petit mot) à une adresse du processeur.
    fn read8(&mut self, a: Self::V) -> Self::V;
    fn write8(&mut self, a: Self::V, v: Self::V);
    /// Mot de `n` octets (1, 2 ou 4), poids fort d'abord.
    fn read_be(&mut self, a: Self::V, n: u32) -> Self::V;
    fn write_be(&mut self, a: Self::V, v: Self::V, n: u32);
    /// Port d'entrée-sortie (adresse au-delà de l'espace mémoire) : toujours par le bus.
    fn port_in(&mut self, a: Self::V) -> Self::V;
    fn port_out(&mut self, a: Self::V, v: Self::V);
    fn cycles(&mut self, n: u32);
    fn cycles_v(&mut self, n: Self::V);
    /// Fonction concrète du processeur (`Isa::call`), pour les opérations longues ; peut tout modifier.
    fn call(&mut self, f: u32, a: Self::V, b: Self::V) -> Self::V;
    /// Si `c` : `n` cycles de plus et saut à `to` (fin du bloc) ; sinon l'instruction continue.
    fn branch(&mut self, c: Self::V, n: u32, to: Self::V);
    /// Saut à `to` : termine le bloc.
    fn jump(&mut self, to: Self::V);
    /// Processeur arrêté jusqu'à une interruption.
    fn halt(&mut self);
    /// Octet du programme.
    fn code(&mut self, a: u32) -> u8;
    /// Registre connu à la traduction (mode du processeur), figé dans la clé du bloc.
    fn mode(&self) -> u32;

    // --- Raccourcis ---
    fn addk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.add(a, k)
    }
    fn andk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.and(a, k)
    }
    fn ork(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.or(a, k)
    }
    fn xork(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.xor(a, k)
    }
    fn shlk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.shl(a, k)
    }
    fn shrk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.shr(a, k)
    }
    fn bit(&mut self, a: Self::V, n: u32) -> Self::V {
        let t = if n == 0 { a } else { self.shrk(a, n) };
        self.andk(t, 1)
    }
    fn eqk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.eq(a, k)
    }
    fn not01(&mut self, a: Self::V) -> Self::V {
        self.xork(a, 1)
    }
    fn nek(&mut self, a: Self::V, n: u32) -> Self::V {
        let t = self.eqk(a, n);
        self.not01(t)
    }
    /// Extension de signe de `bits` bits.
    fn sext(&mut self, a: Self::V, bits: u32) -> Self::V {
        let k = self.k(32 - bits);
        let t = self.shl(a, k);
        self.sar(t, k)
    }
}

/// Un jeu d'instructions.
pub trait Isa: 'static {
    /// Taille des pages d'accès direct et des adresses (bits).
    const PAGE_BITS: u32;
    const ADDR_BITS: u32;
    /// Une instruction à `pc` : l'adresse de la suivante, et faux si elle termine le bloc.
    fn step<S: Sem>(s: &mut S, pc: u32) -> (u32, bool);
    /// Mode dont dépend la traduction (largeur de registres…), rangé dans la clé du bloc.
    fn mode(_: &State) -> u32 {
        0
    }
    /// Opération concrète `f` (division, décimal…).
    fn call(_f: u32, _st: &mut State, _a: u32, _b: u32) -> u32 {
        0
    }
    /// Adresse du programme : différente de l'adresse logique pour les processeurs à segments.
    fn code_addr(_: &State, pc: u32) -> u32 {
        pc
    }
}

/// Ce que la carte fournit.
pub trait Host: Clone {
    fn read(&mut self, a: u32) -> u8;
    fn write(&mut self, a: u32, v: u8);
    /// Mots de 16 et 32 bits, poids fort d'abord (registres à accès large).
    fn read_wide(&mut self, a: u32, n: u32) -> u32 {
        (0..n).fold(0, |v, i| v << 8 | self.read(a.wrapping_add(i)) as u32)
    }
    fn write_wide(&mut self, a: u32, v: u32, n: u32) {
        for i in 0..n {
            self.write(a.wrapping_add(i), (v >> (8 * (n - 1 - i))) as u8);
        }
    }
    fn span(&self, pc: u32) -> Span;
    fn code8(&self, a: u32) -> u8;
    fn mark_code(&mut self, from: u32, to: u32);
    fn take_code_dirty(&mut self) -> bool;
    fn sync_flag(&mut self) -> &mut bool;
    fn set_block_cycles(&mut self, c: u32);
    fn differs(&self, other: &Self) -> Option<String>;
}

// --- Interpréteur ---

pub struct Interp<'a, I, H> {
    pub st: &'a mut State,
    pub bus: &'a mut H,
    pub cyc: u32,
    /// Cycles du bloc avant cette instruction (essais).
    base: u32,
    /// Saut pris : l'instruction est finie.
    pub next: Option<u32>,
    isa: PhantomData<I>,
}

impl<'a, I: Isa, H: Host> Interp<'a, I, H> {
    pub fn new(st: &'a mut State, bus: &'a mut H) -> Self {
        Interp { st, bus, cyc: 0, base: 0, next: None, isa: PhantomData }
    }
    /// Une instruction ; rend ses cycles.
    pub fn step(st: &'a mut State, bus: &'a mut H) -> u32 {
        Self::step_at(st, bus, 0)
    }
    fn step_at(st: &'a mut State, bus: &'a mut H, base: u32) -> u32 {
        let pc = st.pc;
        let mut m = Interp::<I, H>::new(st, bus);
        m.base = base;
        let (next, _) = I::step(&mut m, pc);
        let (n, c) = (m.next.unwrap_or(next), m.cyc);
        m.st.pc = n;
        c
    }
    fn live(&self) -> bool {
        self.next.is_none()
    }
}

impl<I: Isa, H: Host> Sem for Interp<'_, I, H> {
    type V = u32;
    fn k(&mut self, v: u32) -> u32 {
        v
    }
    fn add(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }
    fn sub(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_sub(b)
    }
    fn mul(&mut self, a: u32, b: u32) -> u32 {
        a.wrapping_mul(b)
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        a & b
    }
    fn or(&mut self, a: u32, b: u32) -> u32 {
        a | b
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        a ^ b
    }
    fn shl(&mut self, a: u32, b: u32) -> u32 {
        a << (b & 31)
    }
    fn shr(&mut self, a: u32, b: u32) -> u32 {
        a >> (b & 31)
    }
    fn sar(&mut self, a: u32, b: u32) -> u32 {
        ((a as i32) >> (b & 31)) as u32
    }
    fn mul_wide(&mut self, a: u32, b: u32, signed: bool) -> (u32, u32) {
        let p = if signed { (a as i32 as i64 * b as i32 as i64) as u64 } else { a as u64 * b as u64 };
        ((p >> 32) as u32, p as u32)
    }
    fn eq(&mut self, a: u32, b: u32) -> u32 {
        (a == b) as u32
    }
    fn ltu(&mut self, a: u32, b: u32) -> u32 {
        (a < b) as u32
    }
    fn lts(&mut self, a: u32, b: u32) -> u32 {
        ((a as i32) < b as i32) as u32
    }
    fn popcnt(&mut self, a: u32) -> u32 {
        a.count_ones()
    }
    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        if c != 0 {
            a
        } else {
            b
        }
    }
    fn get(&mut self, r: usize) -> u32 {
        self.st.r[r]
    }
    fn set(&mut self, r: usize, v: u32) {
        if self.live() {
            self.st.r[r] = v;
        }
    }
    fn read8(&mut self, a: u32) -> u32 {
        if self.live() {
            self.bus.set_block_cycles(self.base + self.cyc);
            self.bus.read(a) as u32
        } else {
            0
        }
    }
    fn write8(&mut self, a: u32, v: u32) {
        if self.live() {
            self.bus.set_block_cycles(self.base + self.cyc);
            self.bus.write(a, v as u8);
        }
    }
    fn read_be(&mut self, a: u32, n: u32) -> u32 {
        if !self.live() {
            return 0;
        }
        self.bus.set_block_cycles(self.base + self.cyc);
        self.bus.read_wide(a, n)
    }
    fn write_be(&mut self, a: u32, v: u32, n: u32) {
        if self.live() {
            self.bus.set_block_cycles(self.base + self.cyc);
            self.bus.write_wide(a, v, n);
        }
    }
    fn port_in(&mut self, a: u32) -> u32 {
        self.read8(a)
    }
    fn port_out(&mut self, a: u32, v: u32) {
        self.write8(a, v)
    }
    fn cycles(&mut self, n: u32) {
        if self.live() {
            self.cyc += n;
        }
    }
    fn cycles_v(&mut self, n: u32) {
        self.cycles(n);
    }
    fn call(&mut self, f: u32, a: u32, b: u32) -> u32 {
        if self.live() {
            I::call(f, self.st, a, b)
        } else {
            0
        }
    }
    fn branch(&mut self, c: u32, n: u32, to: u32) {
        if c != 0 && self.live() {
            self.cyc += n;
            self.next = Some(to);
        }
    }
    fn jump(&mut self, to: u32) {
        if self.live() {
            self.next = Some(to);
        }
    }
    fn halt(&mut self) {
        if self.live() {
            self.st.halted = 1;
        }
    }
    fn code(&mut self, a: u32) -> u8 {
        self.bus.code8(I::code_addr(self.st, a))
    }
    fn mode(&self) -> u32 {
        I::mode(self.st)
    }
}

// --- Traducteur ---

pub const MAX_INSTRUCTIONS: usize = 40;

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Fin (exclue) du code lu.
    pub end: u32,
}

struct Trans<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u32) -> u8,
    ctx: Value,
    regs: [Option<Variable>; REGS],
    cyc: Variable,
    dirty: u32,
    sig: SigRef,
    sig_call: SigRef,
    rmap: Value,
    wmap: Value,
    page_bits: u32,
    addr_bits: u32,
    sync: Option<Value>,
    mode: u32,
    end: u32,
    ended: bool,
}

pub fn build<I: Isa>(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u8, start: u32, limit: usize, mode: u32) -> Built {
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
    let mk = |b: &mut FunctionBuilder, params: &[Type]| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(I32));
        b.import_signature(s)
    };
    let sig_h = mk(&mut b, &[I64, I32, I32]);
    let sig_call = mk(&mut b, &[I64, I32, I32, I32]);
    let cyc = b.declare_var(I32);
    let zero = b.ins().iconst(I32, 0);
    b.def_var(cyc, zero);
    let rmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, off::READ_MAP);
    let wmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, off::WRITE_MAP);
    let mut t = Trans { b, code, ctx, regs: [None; REGS], cyc, dirty: 0, sig: sig_h, sig_call, rmap, wmap, page_bits: I::PAGE_BITS, addr_bits: I::ADDR_BITS, sync: None, mode, end: start, ended: false };
    // Registres lus à l'entrée (ceux qui ne servent pas disparaissent).
    for r in 0..REGS {
        let var = t.b.declare_var(I32);
        let v = t.b.ins().load(I32, MemFlagsData::trusted(), ctx, off::R + 4 * r as i32);
        t.b.def_var(var, v);
        t.regs[r] = Some(var);
    }
    let mut pc = start;
    let mut count = 0;
    loop {
        if count >= limit || t.b.func.dfg.num_blocks() > 150 {
            let p = t.k(pc);
            t.exit(p);
            break;
        }
        count += 1;
        let (next, open) = I::step(&mut t, pc);
        if t.ended {
            break;
        }
        pc = next;
        if !open {
            let p = t.k(pc);
            t.exit(p);
            break;
        }
        // Synchronisation demandée par une écriture : le bloc s'arrête après l'instruction.
        if let Some(f) = t.sync.take() {
            let out = t.b.create_block();
            let cont = t.b.create_block();
            t.b.ins().brif(f, out, &[], cont, &[]);
            t.b.seal_block(out);
            t.b.seal_block(cont);
            t.b.switch_to_block(out);
            t.b.set_cold_block(out);
            let p = t.k(pc);
            t.exit(p);
            t.b.switch_to_block(cont);
        }
    }
    let end = t.end;
    let Trans { b, .. } = t;
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end }
}

impl Trans<'_, '_> {
    fn exit(&mut self, pc: Value) {
        let fl = MemFlagsData::trusted();
        for r in 0..REGS {
            if self.dirty & (1 << r) != 0 {
                let v = self.b.use_var(self.regs[r].unwrap());
                self.b.ins().store(fl, v, self.ctx, off::R + 4 * r as i32);
            }
        }
        self.b.ins().store(fl, pc, self.ctx, off::PC);
        let c = self.b.use_var(self.cyc);
        self.b.ins().return_(&[c]);
    }
    fn page(&mut self, map: Value, a: Value) -> (Value, Value) {
        let i = self.b.ins().ushr_imm_u(a, self.page_bits as i64);
        let i = self.b.ins().band_imm_u(i, (1i64 << (self.addr_bits - self.page_bits)) - 1);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let slot = self.b.ins().iadd(map, i);
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), slot, 0);
        let o = self.b.ins().band_imm_u(a, (1i64 << self.page_bits) - 1);
        let o = self.b.ins().uextend(I64, o);
        (p, o)
    }
    fn helper(&mut self, i: usize, a: Value, v: Value) -> Value {
        let c = self.b.use_var(self.cyc);
        self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, off::CYCLES);
        let f = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, off::HELPERS + 8 * i as i32);
        let call = self.b.ins().call_indirect(self.sig, f, &[self.ctx, a, v]);
        self.b.inst_results(call)[0]
    }
    fn b01(&mut self, v: Value) -> Value {
        self.b.ins().uextend(I32, v)
    }
}

impl Sem for Trans<'_, '_> {
    type V = Value;
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn add(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().iadd(a, b)
    }
    fn sub(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().isub(a, b)
    }
    fn mul(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().imul(a, b)
    }
    fn and(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().band(a, b)
    }
    fn or(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().bor(a, b)
    }
    fn xor(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().bxor(a, b)
    }
    fn shl(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().ishl(a, b)
    }
    fn shr(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().ushr(a, b)
    }
    fn sar(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().sshr(a, b)
    }
    fn mul_wide(&mut self, a: Value, b: Value, signed: bool) -> (Value, Value) {
        let (a, b) = if signed { (self.b.ins().sextend(I64, a), self.b.ins().sextend(I64, b)) } else { (self.b.ins().uextend(I64, a), self.b.ins().uextend(I64, b)) };
        let p = self.b.ins().imul(a, b);
        let h = self.b.ins().ushr_imm_u(p, 32);
        (self.b.ins().ireduce(I32, h), self.b.ins().ireduce(I32, p))
    }
    fn eq(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::Equal, a, b);
        self.b01(c)
    }
    fn ltu(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
        self.b01(c)
    }
    fn lts(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::SignedLessThan, a, b);
        self.b01(c)
    }
    fn popcnt(&mut self, a: Value) -> Value {
        self.b.ins().popcnt(a)
    }
    fn select(&mut self, c: Value, a: Value, b: Value) -> Value {
        self.b.ins().select(c, a, b)
    }
    fn get(&mut self, r: usize) -> Value {
        self.b.use_var(self.regs[r].unwrap())
    }
    fn set(&mut self, r: usize, v: Value) {
        if self.ended {
            return;
        }
        self.dirty |= 1 << r;
        self.b.def_var(self.regs[r].unwrap(), v);
    }
    fn read8(&mut self, a: Value) -> Value {
        let (p, o) = self.page(self.rmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        self.b.ins().brif(p, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, o);
        let v = self.b.ins().uload8(I32, MemFlagsData::new().with_notrap(), at, 0);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let v = self.helper(0, a, a);
        self.b.ins().jump(done, &[v.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    fn write8(&mut self, a: Value, v: Value) {
        let (p, o) = self.page(self.wmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        self.b.ins().brif(p, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, o);
        self.b.ins().istore8(MemFlagsData::new().with_notrap(), v, at, 0);
        let z = self.k(0);
        self.b.ins().jump(done, &[z.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let f = self.helper(1, a, v);
        self.b.ins().jump(done, &[f.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        let f = self.b.block_params(done)[0];
        self.sync = Some(match self.sync {
            Some(p) => self.b.ins().bor(p, f),
            None => f,
        });
    }
    fn read_be(&mut self, a: Value, n: u32) -> Value {
        let (p, o) = self.page(self.rmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        // Dans la page entièrement, sinon par le bus.
        let last = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThanOrEqual, o, (1i64 << self.page_bits) - n as i64);
        let z = self.b.ins().iconst(I64, 0);
        let ok = self.b.ins().select(last, p, z);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, o);
        let fl = MemFlagsData::new().with_notrap();
        let v = match n {
            1 => self.b.ins().uload8(I32, fl, at, 0),
            2 => {
                let v = self.b.ins().load(I16, fl, at, 0);
                let v = self.b.ins().bswap(v);
                self.b.ins().uextend(I32, v)
            }
            _ => {
                let v = self.b.ins().load(I32, fl, at, 0);
                self.b.ins().bswap(v)
            }
        };
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let nk = self.k(n);
        let v = self.helper(3, a, nk);
        self.b.ins().jump(done, &[v.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    fn write_be(&mut self, a: Value, v: Value, n: u32) {
        let (p, o) = self.page(self.wmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        let last = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThanOrEqual, o, (1i64 << self.page_bits) - n as i64);
        let z = self.b.ins().iconst(I64, 0);
        let ok = self.b.ins().select(last, p, z);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, o);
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
        let zero = self.k(0);
        self.b.ins().jump(done, &[zero.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let f = self.helper(if n == 1 { 4 } else if n == 2 { 5 } else { 6 }, a, v);
        self.b.ins().jump(done, &[f.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        let f = self.b.block_params(done)[0];
        self.sync = Some(match self.sync {
            Some(p) => self.b.ins().bor(p, f),
            None => f,
        });
    }
    fn port_in(&mut self, a: Value) -> Value {
        self.helper(0, a, a)
    }
    fn port_out(&mut self, a: Value, v: Value) {
        let f = self.helper(1, a, v);
        self.sync = Some(match self.sync {
            Some(p) => self.b.ins().bor(p, f),
            None => f,
        });
    }
    fn cycles(&mut self, n: u32) {
        let c = self.b.use_var(self.cyc);
        let c = self.b.ins().iadd_imm_u(c, n as i64);
        self.b.def_var(self.cyc, c);
    }
    fn cycles_v(&mut self, n: Value) {
        let c = self.b.use_var(self.cyc);
        let c = self.b.ins().iadd(c, n);
        self.b.def_var(self.cyc, c);
    }
    fn call(&mut self, f: u32, a: Value, b: Value) -> Value {
        let fl = MemFlagsData::trusted();
        for r in 0..REGS {
            if self.dirty & (1 << r) != 0 {
                let v = self.b.use_var(self.regs[r].unwrap());
                self.b.ins().store(fl, v, self.ctx, off::R + 4 * r as i32);
            }
        }
        let p = self.b.ins().load(I64, fl, self.ctx, off::HELPERS + 16);
        let fk = self.k(f);
        let call = self.b.ins().call_indirect(self.sig_call, p, &[self.ctx, fk, a, b]);
        let v = self.b.inst_results(call)[0];
        for r in 0..REGS {
            let x = self.b.ins().load(I32, fl, self.ctx, off::R + 4 * r as i32);
            self.b.def_var(self.regs[r].unwrap(), x);
        }
        self.dirty = 0;
        v
    }
    fn branch(&mut self, c: Value, n: u32, to: Value) {
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(c, out, &[], cont, &[]);
        self.b.seal_block(out);
        self.b.seal_block(cont);
        self.b.switch_to_block(out);
        if n > 0 {
            self.cycles(n);
        }
        self.exit(to);
        self.b.switch_to_block(cont);
    }
    fn jump(&mut self, to: Value) {
        if !self.ended {
            self.exit(to);
            self.ended = true;
        }
    }
    fn halt(&mut self) {
        let one = self.k(1);
        self.b.ins().store(MemFlagsData::trusted(), one, self.ctx, off::HALTED);
    }
    fn code(&mut self, a: u32) -> u8 {
        self.end = self.end.max(a + 1);
        (self.code)(a)
    }
    fn mode(&self) -> u32 {
        self.mode
    }
}

// --- Processeur d'une carte ---

#[repr(C)]
pub struct SemCore<I, H> {
    pub st: State,
    bus: *mut H,
    pub blocks: Blocks,
    pub check: Check,
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    suspended: Vec<(usize, usize)>,
    /// Nom dans les messages.
    name: String,
    isa: PhantomData<I>,
}

impl<I: Isa, H: Host> SemCore<I, H> {
    /// `bus` doit vivre aussi longtemps que le processeur, sans changer d'adresse.
    pub fn new(bus: *mut H, dir: Option<&Path>, name: &str, hash: u64) -> Result<Box<Self>, String> {
        let pages = 1usize << (I::ADDR_BITS - I::PAGE_BITS);
        let mut c = Box::new(SemCore { st: State::default(), bus, blocks: Blocks::new(dir, name, hash)?, check: Check::default(), read_map: vec![0; pages], write_map: vec![0; pages], suspended: Vec::new(), name: name.into(), isa: PhantomData });
        c.st.read_map = c.read_map.as_ptr() as usize;
        c.st.write_map = c.write_map.as_ptr() as usize;
        c.st.helpers = [h_read::<I, H> as *const () as usize, h_write::<I, H> as *const () as usize, h_call::<I> as *const () as usize, h_read_wide::<I, H> as *const () as usize, h_write_wide::<I, H, 1> as *const () as usize, h_write_wide::<I, H, 2> as *const () as usize, h_write_wide::<I, H, 4> as *const () as usize, 0];
        Ok(c)
    }
    pub fn bus(&mut self) -> &mut H {
        // SAFETY : adresse donnée par la carte, qui possède le bus et ce processeur.
        unsafe { &mut *self.bus }
    }
    /// Accès direct à `size` octets à partir de l'adresse `at` (pages entières).
    pub fn map(&mut self, at: u32, size: usize, read: Option<*const u8>, write: Option<*mut u8>) {
        for i in 0..size >> I::PAGE_BITS {
            let (p, o) = ((at as usize >> I::PAGE_BITS) + i, i << I::PAGE_BITS);
            // SAFETY : la mémoire donnée couvre `size` octets.
            self.read_map[p] = read.map_or(0, |r| unsafe { r.add(o) } as usize);
            self.write_map[p] = write.map_or(0, |w| unsafe { w.add(o) } as usize);
        }
    }
    /// Registres remis à `st` (tables et runtime gardés).
    pub fn set_state(&mut self, r: [u32; REGS], pc: u32) {
        self.st.r = r;
        self.st.pc = pc;
        self.st.halted = 0;
    }
    /// Opération concrète sur le processeur (interruptions) ; rend ses cycles.
    pub fn run<F: FnOnce(&mut Interp<I, H>)>(&mut self, f: F) -> u32 {
        // SAFETY : voir `bus`.
        let mut m = Interp::<I, H>::new(&mut self.st, unsafe { &mut *self.bus });
        f(&mut m);
        let (n, c) = (m.next, m.cyc);
        if let Some(n) = n {
            m.st.pc = n;
        }
        c
    }

    fn block(&mut self) -> BlockFn {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let pc = self.st.pc;
        let base = I::code_addr(&self.st, pc).wrapping_sub(pc);
        let span = bus.span(I::code_addr(&self.st, pc));
        let mode = I::mode(&self.st);
        let key = span.key ^ mode << 28;
        if let Some(f) = self.blocks.get(key) {
            return f;
        }
        let make = |n: usize| build::<I>(&*self.blocks.jit.isa, &|a| bus.code8(I::code_addr(&self.st, a)), pc, n, mode);
        let mut n = MAX_INSTRUCTIONS;
        let mut built = make(n);
        while built.end.wrapping_add(base) > span.end && n > 1 {
            n = (built.instructions - 1).clamp(1, n - 1);
            built = make(n);
        }
        let (from, to) = (pc.wrapping_add(base), built.end.wrapping_add(base));
        let keep = span.keep && to <= span.end;
        if !keep {
            bus.mark_code(from, to);
            for p in from as usize >> I::PAGE_BITS..=(to - 1) as usize >> I::PAGE_BITS {
                if let Some(w) = self.write_map.get_mut(p).map(std::mem::take) {
                    if w != 0 {
                        self.suspended.push((p, w));
                    }
                }
            }
        }
        self.blocks.add(key, built.func, keep)
    }

    /// Un bloc ; rend ses cycles.
    #[inline]
    pub fn exec(&mut self) -> u32 {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        if bus.take_code_dirty() {
            self.blocks.forget();
            for (p, w) in self.suspended.drain(..) {
                self.write_map[p] = w;
            }
        }
        let f = self.block();
        self.blocks.run += 1;
        *bus.sync_flag() = false;
        if self.check.on {
            return self.exec_checked(f);
        }
        // SAFETY : bloc traduit pour ce processeur, dont les pages directes sont valides.
        unsafe { f(self as *mut Self as *mut u8) }
    }

    fn exec_checked(&mut self, f: BlockFn) -> u32 {
        // SAFETY : voir `bus`.
        let bus = unsafe { &mut *self.bus };
        let (mut st, mut other) = (self.st.clone(), bus.clone());
        let pc = st.pc;
        let cycles = unsafe { f(self as *mut Self as *mut u8) };
        let mut done = 0;
        let mut n = 0;
        while done < cycles && st.halted == 0 && n < 200 {
            done += Interp::<I, H>::step_at(&mut st, &mut other, done);
            n += 1;
        }
        self.check.blocks += 1;
        let mem = bus.differs(&other);
        if st.r != self.st.r || st.pc != self.st.pc || st.halted != self.st.halted || mem.is_some() || done != cycles {
            let s = format!("{} bloc {pc:04X} ({n} instructions, {done} cycles contre {cycles}) {} : interpréteur {:04X?} {:04X}, traduit {:04X?} {:04X}", self.name, mem.unwrap_or_default(), st.r, st.pc, self.st.r, self.st.pc);
            self.check.note(s);
        }
        cycles
    }
}

extern "C" fn h_read<I: Isa, H: Host>(c: *mut SemCore<I, H>, a: u32, _: u32) -> u32 {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    let (st, bus) = unsafe { (&mut (*c).st, &mut *(*c).bus) };
    bus.set_block_cycles(st.cycles);
    bus.read(a) as u32
}
extern "C" fn h_write<I: Isa, H: Host>(c: *mut SemCore<I, H>, a: u32, v: u32) -> u32 {
    // SAFETY : voir `h_read`.
    let (st, bus) = unsafe { (&mut (*c).st, &mut *(*c).bus) };
    bus.set_block_cycles(st.cycles);
    bus.write(a, v as u8);
    *bus.sync_flag() as u32
}
extern "C" fn h_read_wide<I: Isa, H: Host>(c: *mut SemCore<I, H>, a: u32, n: u32) -> u32 {
    // SAFETY : voir `h_read`.
    let (st, bus) = unsafe { (&mut (*c).st, &mut *(*c).bus) };
    bus.set_block_cycles(st.cycles);
    bus.read_wide(a, n)
}
extern "C" fn h_write_wide<I: Isa, H: Host, const N: u32>(c: *mut SemCore<I, H>, a: u32, v: u32) -> u32 {
    // SAFETY : voir `h_read`.
    let (st, bus) = unsafe { (&mut (*c).st, &mut *(*c).bus) };
    bus.set_block_cycles(st.cycles);
    bus.write_wide(a, v, N);
    *bus.sync_flag() as u32
}
extern "C" fn h_call<I: Isa>(st: *mut State, f: u32, a: u32, b: u32) -> u32 {
    // SAFETY : voir `h_read` (l'état est en tête du processeur).
    I::call(f, unsafe { &mut *st }, a, b)
}

// --- Essais communs ---

#[cfg(test)]
pub mod testing {
    use super::*;

    /// Mémoire plate de 16 Mo au plus, pour les vecteurs et les programmes au hasard.
    #[derive(Clone)]
    pub struct Flat {
        pub ram: Vec<u8>,
        pub log: Vec<u32>,
        pub mask: u32,
        pub sync: bool,
        /// Lecture ou écriture d'un port (bit 31 de l'adresse) : valeurs attendues.
        pub ports: Vec<(u32, u8, bool)>,
        pub port_at: usize,
    }
    impl Flat {
        pub fn new(bits: u32) -> Flat {
            Flat { ram: vec![0; 1 << bits], log: Vec::new(), mask: (1 << bits) - 1, sync: false, ports: Vec::new(), port_at: 0 }
        }
        pub fn clear(&mut self) {
            for a in std::mem::take(&mut self.log) {
                self.ram[a as usize] = 0;
            }
        }
        pub fn set(&mut self, a: u32, v: u8) {
            let a = a & self.mask;
            self.log.push(a);
            self.ram[a as usize] = v;
        }
    }
    impl Host for Flat {
        fn read(&mut self, a: u32) -> u8 {
            if a >> 31 != 0 {
                let e = self.ports.get(self.port_at).copied();
                self.port_at += 1;
                return e.map_or(0xFF, |e| e.1);
            }
            self.ram[(a & self.mask) as usize]
        }
        fn write(&mut self, a: u32, v: u8) {
            if a >> 31 != 0 {
                self.port_at += 1;
                return;
            }
            self.set(a, v);
        }
        fn span(&self, pc: u32) -> Span {
            Span { key: pc, keep: false, end: u32::MAX }
        }
        fn code8(&self, a: u32) -> u8 {
            self.ram[(a & self.mask) as usize]
        }
        fn mark_code(&mut self, _: u32, _: u32) {}
        fn take_code_dirty(&mut self) -> bool {
            true
        }
        fn sync_flag(&mut self) -> &mut bool {
            &mut self.sync
        }
        fn set_block_cycles(&mut self, _: u32) {}
        fn differs(&self, o: &Flat) -> Option<String> {
            (self.ram != o.ram).then(|| "mémoire".into())
        }
    }

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
    }

    /// Banc d'essai du code recompilé, une page sur deux en accès direct.
    pub struct Rig<I: Isa> {
        pub core: Box<SemCore<I, Flat>>,
        pub bus: Box<Flat>,
        pub runs: u32,
    }
    impl<I: Isa> Rig<I> {
        pub fn new(bits: u32) -> Rig<I> {
            let mut bus = Box::new(Flat::new(bits));
            let core = SemCore::new(&mut *bus, None, "essai", 0).unwrap();
            let mut r = Rig { core, bus, runs: 0 };
            r.direct();
            r
        }
        fn direct(&mut self) {
            let size = 1usize << I::PAGE_BITS;
            for a in (0..self.bus.ram.len()).step_by(2 * size) {
                let p = self.bus.ram[a..].as_mut_ptr();
                self.core.map(a as u32, size, Some(p), Some(p));
            }
        }
        /// Un bloc de `limit` instructions au plus.
        pub fn block(&mut self, limit: usize) -> u32 {
            self.runs += 1;
            if self.runs % 1500 == 0 {
                // La mémoire exécutable n'est jamais libérée bloc par bloc.
                self.core.blocks = Blocks::new(None, "essai", 0).unwrap();
            }
            let bus = &self.bus;
            let st = &self.core.st;
            let b = build::<I>(&*self.core.blocks.jit.isa, &|a| bus.code8(I::code_addr(st, a)), self.core.st.pc, limit, I::mode(&self.core.st));
            let f = self.core.blocks.jit.compile_with(0, b.func, false).unwrap();
            unsafe { f(&mut *self.core as *mut _ as *mut u8) }
        }
    }

    /// Programmes au hasard : interpréteur contre code recompilé. `setup` prépare l'état, `code` donne les
    /// octets du programme.
    pub fn random_blocks<I: Isa>(bits: u32, rounds: u32, len: u32, mut setup: impl FnMut(&mut Rng, &mut State), mut code: impl FnMut(&mut Rng) -> u8) {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut rig = Rig::<I>::new(bits);
        let mut bus = Flat::new(bits);
        let (mut bad, mut steps, mut skipped) = (0, 0, 0);
        for round in 0..rounds {
            let mut st = State::default();
            setup(&mut rng, &mut st);
            let start = I::code_addr(&st, st.pc);
            for i in 0..len {
                let v = code(&mut rng);
                bus.set(start + i, v);
                rig.bus.set(start + i, v);
            }
            // Un peu de données au hasard dans les zones souvent visées.
            for _ in 0..16 {
                let (a, v) = (rng.next() & 0x3FF, rng.next() as u8);
                bus.set(a, v);
                rig.bus.set(a, v);
            }
            rig.core.st.r = st.r;
            rig.core.st.pc = st.pc;
            rig.core.st.halted = 0;
            let limit = 1 + (round % 6) as usize;
            let c = rig.block(limit);
            let mark = bus.log.len();
            let (mut done, mut n) = (0, 0);
            while done < c && n < 60 && st.halted == 0 {
                done += Interp::<I, Flat>::step(&mut st, &mut bus);
                n += 1;
            }
            steps += n;
            let wraps = start + len > bus.mask;
            let skip = wraps || bus.log[mark..].iter().any(|&a| a >= start && a < start + len);
            skipped += skip as u32;
            let j = &rig.core.st;
            let mut touched = bus.log.clone();
            touched.extend(&rig.bus.log);
            let same = st.r == j.r && st.pc == j.pc && st.halted == j.halted && done == c && touched.iter().all(|&a| bus.ram[a as usize] == rig.bus.ram[a as usize]);
            if !same && !skip {
                bad += 1;
                if bad <= 4 {
                    println!("limite {limit}, {n} pas, {done} cycles contre {c}, en {start:X} : {:02X?}", (0..len.min(16)).map(|i| rig.bus.ram[((start + i) & bus.mask) as usize]).collect::<Vec<_>>());
                    println!("   interpréteur {:X?} {:X}", st.r, st.pc);
                    println!("   recompilé    {:X?} {:X}", j.r, j.pc);
                }
            }
            bus.log.extend(&touched);
            rig.bus.log.extend(touched);
            bus.clear();
            rig.bus.clear();
        }
        println!("{rounds} blocs ({steps} instructions), {bad} différents, {skipped} écartés (programme qui se réécrit)");
        assert_eq!(bad, 0);
    }
}

#[cfg(test)]
mod arm64 {
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_codegen::Context;

    /// Le code de tous les processeurs se traduit aussi pour ARM64, sans relocalisation.
    #[test]
    fn compiles() {
        let Ok(b) = cranelift_codegen::isa::lookup_by_name("aarch64-unknown-linux-gnu") else { panic!("ARM64 absent") };
        let mut f = settings::builder();
        f.set("opt_level", "none").unwrap();
        f.set("enable_probestack", "false").unwrap();
        f.set("preserve_frame_pointers", "true").unwrap();
        let isa = b.finish(settings::Flags::new(f)).unwrap();
        let mut rng = super::testing::Rng(0x1234_5678_9ABC_DEF1);
        let mut n = 0;
        for _ in 0..1500 {
            let code: Vec<u8> = (0..64).map(|_| rng.next() as u8).collect();
            let byte = |a: u32| code[(a & 63) as usize];
            let word = |a: u32| (byte(a) as u16) << 8 | byte(a + 1) as u16;
            let funcs = [
                super::build::<super::super::m6502::M6502<0>>(&*isa, &byte, 0, 6, 0).func,
                super::build::<super::super::m6502::M6502<2>>(&*isa, &byte, 0, 6, 0).func,
                super::build::<super::super::m6809::M6809>(&*isa, &byte, 0, 6, 0).func,
                super::build::<super::super::sh2::Sh2>(&*isa, &byte, 0, 6, 0).func,
                super::build::<super::super::v30::V30>(&*isa, &|a| if byte(a) == 0xC8 { 0x90 } else { byte(a) }, 0, 6, 0).func,
                crate::md::recomp::build_opt(&*isa, &word, 0, 6, crate::md::recomp::Opts { exact: true, direct: true }).func,
                crate::md::z80_recomp::build_opt(&*isa, &|a| byte(a as u32), 0, 6, crate::md::z80_recomp::Opts { exact: true, direct: true }).func,
            ];
            for func in funcs {
                let mut ctx = Context::for_function(func);
                let c = ctx.compile(&*isa, &mut ControlPlane::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
                assert!(c.buffer.relocs().is_empty());
                n += 1;
            }
        }
        println!("{n} blocs traduits pour ARM64");
    }
}
