//! Cadre du TLCS-900/H : chaque instruction est décrite une seule fois (tlcs900.rs) sur des opérations
//! abstraites (`Sem`), dont `Trans` fait du code machine et `Interp` des valeurs. L'interpréteur ne sert
//! qu'aux essais et aux comparaisons (`--verify`). Même principe que `arcade/cpu/sem.rs`, avec les mots poids
//! faible d'abord, des pages d'accès direct de 256 octets et la file de lecture anticipée du processeur.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::tlcs900;

/// Registres : 0-15 bancs (4 par banc : XWA, XBC, XDE, XHL), 16-19 XIX, XIY, XIZ, XSP.
pub const XIX: usize = 16;
pub const XIY: usize = 17;
pub const XSP: usize = 19;
/// Drapeaux, un par case (0 ou 1).
pub const CF: usize = 20;
pub const NF: usize = 21;
pub const VF: usize = 22;
pub const HF: usize = 23;
pub const ZF: usize = 24;
pub const SF: usize = 25;
/// F' (octet).
pub const ALT: usize = 26;
pub const IFF: usize = 27;
pub const RFP: usize = 28;
pub const INTNEST: usize = 29;
/// Micro-DMA : 4 sources, 4 destinations, 4 compteurs (16 bits bas) et modes (bits 16-23).
pub const DMAS: usize = 30;
pub const DMAD: usize = 34;
pub const DMAC: usize = 38;
pub const REGS: usize = 42;

/// Pages d'accès direct.
pub const PAGE_BITS: u32 = 8;
pub const PAGES: usize = 1 << (24 - PAGE_BITS);

#[repr(C)]
#[derive(Clone)]
pub struct State {
    pub r: [u32; REGS],
    pub pc: u32,
    /// Cycles écoulés dans le bloc, notés avant les accès par le bus.
    pub cycles: u32,
    pub halted: u32,
    /// Octets du programme lus d'avance à la fin du dernier bloc, en cycles.
    pub credit: u32,
    /// Transfert par bloc : la mémoire vidéo n'ajoute pas d'attente.
    pub quiet: u32,
    pub helpers: [usize; 4],
    pub read_map: usize,
    pub write_map: usize,
}

impl Default for State {
    fn default() -> State {
        State { r: [0; REGS], pc: 0, cycles: 0, halted: 0, credit: 0, quiet: 0, helpers: [0; 4], read_map: 0, write_map: 0 }
    }
}

impl State {
    pub fn f(&self) -> u32 {
        let r = &self.r;
        r[CF] | r[NF] << 1 | r[VF] << 2 | r[HF] << 4 | r[ZF] << 6 | r[SF] << 7
    }
    pub fn set_f(&mut self, f: u32) {
        for (k, b) in [(CF, 0), (NF, 1), (VF, 2), (HF, 4), (ZF, 6), (SF, 7)] {
            self.r[k] = f >> b & 1;
        }
    }
    /// SR : mode système et mode maximum toujours posés.
    pub fn sr(&self) -> u32 {
        0x8800 | self.r[IFF] << 12 | self.r[RFP] << 8 | self.f()
    }
    pub fn set_sr(&mut self, v: u32) {
        self.set_f(v);
        self.r[IFF] = v >> 12 & 7;
        self.r[RFP] = v >> 8 & 3;
    }
}

mod off {
    use super::State;
    use std::mem::offset_of;
    pub const R: i32 = offset_of!(State, r) as i32;
    pub const PC: i32 = offset_of!(State, pc) as i32;
    pub const CYCLES: i32 = offset_of!(State, cycles) as i32;
    pub const CREDIT: i32 = offset_of!(State, credit) as i32;
    pub const QUIET: i32 = offset_of!(State, quiet) as i32;
    pub const HALTED: i32 = offset_of!(State, halted) as i32;
    pub const HELPERS: i32 = offset_of!(State, helpers) as i32;
    pub const READ_MAP: i32 = offset_of!(State, read_map) as i32;
    pub const WRITE_MAP: i32 = offset_of!(State, write_map) as i32;
}

pub const H_READ: usize = 0;
pub const H_WRITE: usize = 1;
pub const H_CALL: usize = 2;

/// Lecture du programme dans un bloc, compté à partir d'une file vide ; l'avance du bloc précédent réduit
/// ensuite les attentes faites avant que la file soit pleine.
#[derive(Clone, Default)]
pub struct Fetch {
    /// Retard sur l'exécution, en cycles (négatif : octets lus d'avance).
    pub debt: i32,
    /// Attentes que l'avance du bloc précédent peut encore effacer.
    pub early: u32,
    pub full: bool,
}

impl Fetch {
    /// Avance restante à la fin du bloc.
    pub fn left(&self) -> u32 {
        (-self.debt).max(0) as u32
    }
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
    /// Comparaisons : 0 ou 1.
    fn eq(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn ltu(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn popcnt(&mut self, a: Self::V) -> Self::V;
    fn select(&mut self, c: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn get(&mut self, r: usize) -> Self::V;
    fn set(&mut self, r: usize, v: Self::V);
    /// Donnée de `n` octets (1, 2 ou 4), poids faible d'abord.
    fn read(&mut self, a: Self::V, n: u32) -> Self::V;
    fn write(&mut self, a: Self::V, v: Self::V, n: u32);
    fn cycles(&mut self, n: u32);
    fn cycles_v(&mut self, n: Self::V);
    /// Opération concrète (`tlcs900::call`, ou appel du BIOS simulé) ; peut modifier tous les registres.
    fn call(&mut self, f: u32, a: Self::V, b: Self::V) -> Self::V;
    /// Si `c` : `n` cycles de plus et saut à `to` (fin du bloc) ; sinon l'instruction continue.
    fn branch(&mut self, c: Self::V, n: u32, to: Self::V);
    /// Saut à `to` : termine le bloc.
    fn jump(&mut self, to: Self::V);
    fn halt(&mut self);
    /// Octet du programme.
    fn code(&mut self, a: u32) -> u8;
    /// Banc de registres courant (connu à la traduction, figé dans la clé du bloc).
    fn bank(&self) -> usize;
    fn set_bank(&mut self, b: usize);
    fn set_fetch(&mut self, f: Fetch);
    fn quiet(&mut self, on: bool);
    /// Lecture du programme : retard sur l'exécution.
    fn fetch(&mut self) -> &mut Fetch;

    // --- Raccourcis ---
    fn addk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.add(a, k)
    }
    fn andk(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.and(a, k)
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
    fn sark(&mut self, a: Self::V, n: u32) -> Self::V {
        let k = self.k(n);
        self.sar(a, k)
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
    /// Extension de signe de `bits` bits.
    fn sext(&mut self, a: Self::V, bits: u32) -> Self::V {
        if bits == 32 {
            return a;
        }
        let t = self.shlk(a, 32 - bits);
        self.sark(t, 32 - bits)
    }
}

/// Ce que la machine fournit au processeur.
pub trait Host {
    fn read(&mut self, a: u32, n: u32) -> u32;
    fn write(&mut self, a: u32, v: u32, n: u32);
    fn code8(&self, a: u32) -> u8;
    fn set_block_cycles(&mut self, _c: u32) {}
}

// --- Interpréteur ---

pub struct Interp<'a, H> {
    pub st: &'a mut State,
    pub bus: &'a mut H,
    pub cyc: u32,
    /// Cycles du bloc avant cette instruction.
    base: u32,
    pub next: Option<u32>,
    fetch: Fetch,
}

impl<'a, H: Host> Interp<'a, H> {
    /// Une instruction à partir de l'état `st` ; rend ses cycles. `base` et `debt` : suite du bloc.
    pub fn step(st: &'a mut State, bus: &'a mut H, base: u32, fetch: &mut Fetch) -> u32 {
        let pc = st.pc;
        let mut m = Interp { st, bus, cyc: 0, base, next: None, fetch: fetch.clone() };
        let (next, _) = tlcs900::step(&mut m, pc);
        let n = m.next.unwrap_or(next);
        m.st.pc = n;
        *fetch = m.fetch;
        m.cyc
    }
    fn live(&self) -> bool {
        self.next.is_none()
    }
}

impl<H: Host> Sem for Interp<'_, H> {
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
    fn eq(&mut self, a: u32, b: u32) -> u32 {
        (a == b) as u32
    }
    fn ltu(&mut self, a: u32, b: u32) -> u32 {
        (a < b) as u32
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
    fn read(&mut self, a: u32, n: u32) -> u32 {
        if !self.live() {
            return 0;
        }
        self.bus.set_block_cycles(self.base + self.cyc);
        self.bus.read(a, n)
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        if self.live() {
            self.bus.set_block_cycles(self.base + self.cyc);
            self.bus.write(a, v, n);
        }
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
            tlcs900::call(f, self.st, a, b)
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
        self.bus.code8(a & 0xFF_FFFF)
    }
    fn bank(&self) -> usize {
        self.st.r[RFP] as usize
    }
    fn set_bank(&mut self, b: usize) {
        if self.live() {
            self.st.r[RFP] = b as u32;
        }
    }
    fn fetch(&mut self) -> &mut Fetch {
        &mut self.fetch
    }
    fn quiet(&mut self, on: bool) {
        self.st.quiet = on as u32;
    }
    fn set_fetch(&mut self, f: Fetch) {
        if self.live() {
            self.fetch = f;
        }
    }
}

// --- Traducteur ---

/// Un bloc s'arrête après ce nombre d'instructions ou ce nombre de cycles (interruptions à l'heure).
pub const MAX_INSTRUCTIONS: usize = 24;
const MAX_CYCLES: u32 = 160;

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
    regs: Vec<Variable>,
    /// Cycles : partie connue à la traduction, et partie calculée (décalages par A).
    known: u32,
    extra: Option<Variable>,
    dirty: u64,
    sig: SigRef,
    rmap: Value,
    wmap: Value,
    sync: Option<Value>,
    bank: usize,
    fetch: Fetch,
    credit: Value,
    end: u32,
    ended: bool,
}

/// Traduit le bloc qui commence en `start`, registres du banc `bank`.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u8, start: u32, limit: usize, bank: usize) -> Built {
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
    let sig = mk(&mut b, &[I64, I32, I32, I32]);
    let rmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, off::READ_MAP);
    let wmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, off::WRITE_MAP);
    // Registres lus à l'entrée (ceux qui ne servent pas disparaissent).
    let regs = (0..REGS)
        .map(|r| {
            let var = b.declare_var(I32);
            let v = b.ins().load(I32, MemFlagsData::trusted(), ctx, off::R + 4 * r as i32);
            b.def_var(var, v);
            var
        })
        .collect();
    let credit = b.ins().load(I32, MemFlagsData::trusted(), ctx, off::CREDIT);
    let mut t = Trans { b, code, ctx, regs, known: 0, extra: None, dirty: 0, sig, rmap, wmap, sync: None, bank, fetch: Fetch::default(), credit, end: start, ended: false };
    let mut pc = start;
    let mut count = 0;
    loop {
        if count >= limit || t.known >= MAX_CYCLES {
            let p = t.k(pc);
            t.exit(p, 0);
            break;
        }
        count += 1;
        let (next, open) = tlcs900::step(&mut t, pc);
        if t.ended {
            break;
        }
        pc = next;
        if !open {
            let p = t.k(pc);
            t.exit(p, 0);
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
            t.exit(p, 0);
            t.b.switch_to_block(cont);
        }
    }
    let end = t.end;
    let Trans { b, .. } = t;
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end }
}

impl Trans<'_, '_> {
    fn cycles_now(&mut self, more: u32) -> Value {
        let k = self.b.ins().iconst(I32, (self.known + more) as i64);
        let k = match self.extra {
            Some(v) => {
                let e = self.b.use_var(v);
                self.b.ins().iadd(k, e)
            }
            None => k,
        };
        if self.fetch.early == 0 {
            return k;
        }
        let early = self.b.ins().iconst(I32, self.fetch.early as i64);
        let off = self.b.ins().umin(self.credit, early);
        self.b.ins().isub(k, off)
    }
    fn store_regs(&mut self) {
        for r in 0..REGS {
            if self.dirty & (1 << r) != 0 {
                let v = self.b.use_var(self.regs[r]);
                self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, off::R + 4 * r as i32);
            }
        }
    }
    fn exit(&mut self, pc: Value, more: u32) {
        self.store_regs();
        self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, off::PC);
        let left = self.b.ins().iconst(I32, self.fetch.left() as i64);
        self.b.ins().store(MemFlagsData::trusted(), left, self.ctx, off::CREDIT);
        let c = self.cycles_now(more);
        self.b.ins().return_(&[c]);
    }
    fn helper(&mut self, i: usize, a: Value, v: Value, n: Value) -> Value {
        let c = self.cycles_now(0);
        self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, off::CYCLES);
        let f = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, off::HELPERS + 8 * i as i32);
        let call = self.b.ins().call_indirect(self.sig, f, &[self.ctx, a, v, n]);
        self.b.inst_results(call)[0]
    }
    fn b01(&mut self, v: Value) -> Value {
        self.b.ins().uextend(I32, v)
    }
    /// Accès direct par la table `map`, sinon par le bus.
    fn access(&mut self, map: Value, a: Value, n: u32, v: Option<Value>) -> Value {
        let i = self.b.ins().ushr_imm_u(a, PAGE_BITS as i64);
        let i = self.b.ins().band_imm_u(i, PAGES as i64 - 1);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let slot = self.b.ins().iadd(map, i);
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), slot, 0);
        let o = self.b.ins().band_imm_u(a, (1i64 << PAGE_BITS) - 1);
        let o = self.b.ins().uextend(I64, o);
        let ok = if n == 1 {
            p
        } else {
            // Dans la page entièrement, sinon par le bus.
            let last = self.b.ins().icmp_imm_u(IntCC::UnsignedLessThanOrEqual, o, (1i64 << PAGE_BITS) - n as i64);
            let z = self.b.ins().iconst(I64, 0);
            self.b.ins().select(last, p, z)
        };
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.seal_block(fast);
        self.b.seal_block(slow);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, o);
        let fl = MemFlagsData::new().with_notrap();
        let r = match (v, n) {
            (None, 1) => self.b.ins().uload8(I32, fl, at, 0),
            (None, 2) => {
                let v = self.b.ins().load(I16, fl, at, 0);
                self.b.ins().uextend(I32, v)
            }
            (None, _) => self.b.ins().load(I32, fl, at, 0),
            (Some(v), _) => {
                match n {
                    1 => self.b.ins().istore8(fl, v, at, 0),
                    2 => self.b.ins().istore16(fl, v, at, 0),
                    _ => self.b.ins().store(fl, v, at, 0),
                };
                self.k(0)
            }
        };
        self.b.ins().jump(done, &[r.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let nk = self.k(n);
        let r = match v {
            None => self.helper(H_READ, a, nk, nk),
            Some(v) => self.helper(H_WRITE, a, v, nk),
        };
        self.b.ins().jump(done, &[r.into()]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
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
    fn eq(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::Equal, a, b);
        self.b01(c)
    }
    fn ltu(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
        self.b01(c)
    }
    fn popcnt(&mut self, a: Value) -> Value {
        self.b.ins().popcnt(a)
    }
    fn select(&mut self, c: Value, a: Value, b: Value) -> Value {
        self.b.ins().select(c, a, b)
    }
    fn get(&mut self, r: usize) -> Value {
        self.b.use_var(self.regs[r])
    }
    fn set(&mut self, r: usize, v: Value) {
        if !self.ended {
            self.dirty |= 1 << r;
            self.b.def_var(self.regs[r], v);
        }
    }
    fn read(&mut self, a: Value, n: u32) -> Value {
        self.access(self.rmap, a, n, None)
    }
    fn write(&mut self, a: Value, v: Value, n: u32) {
        let f = self.access(self.wmap, a, n, Some(v));
        self.sync = Some(match self.sync {
            Some(p) => self.b.ins().bor(p, f),
            None => f,
        });
    }
    fn cycles(&mut self, n: u32) {
        self.known += n;
    }
    fn cycles_v(&mut self, n: Value) {
        let var = match self.extra {
            Some(v) => v,
            None => {
                let v = self.b.declare_var(I32);
                let z = self.k(0);
                self.b.def_var(v, z);
                self.extra = Some(v);
                v
            }
        };
        let e = self.b.use_var(var);
        let e = self.b.ins().iadd(e, n);
        self.b.def_var(var, e);
    }
    fn call(&mut self, f: u32, a: Value, b: Value) -> Value {
        self.store_regs();
        let fk = self.k(f);
        let v = self.helper(H_CALL, fk, a, b);
        for r in 0..REGS {
            let x = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, off::R + 4 * r as i32);
            self.b.def_var(self.regs[r], x);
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
        self.exit(to, n);
        self.b.switch_to_block(cont);
    }
    fn jump(&mut self, to: Value) {
        if !self.ended {
            self.exit(to, 0);
            self.ended = true;
        }
    }
    fn halt(&mut self) {
        let one = self.k(1);
        self.b.ins().store(MemFlagsData::trusted(), one, self.ctx, off::HALTED);
    }
    fn code(&mut self, a: u32) -> u8 {
        self.end = self.end.max(a + 1);
        (self.code)(a & 0xFF_FFFF)
    }
    fn bank(&self) -> usize {
        self.bank
    }
    fn set_bank(&mut self, b: usize) {
        self.bank = b;
        let k = self.k(b as u32);
        self.set(RFP, k);
    }
    fn set_fetch(&mut self, f: Fetch) {
        self.fetch = f;
    }
    fn quiet(&mut self, on: bool) {
        let k = self.k(on as u32);
        self.b.ins().store(MemFlagsData::trusted(), k, self.ctx, off::QUIET);
    }
    fn fetch(&mut self) -> &mut Fetch {
        &mut self.fetch
    }
}
