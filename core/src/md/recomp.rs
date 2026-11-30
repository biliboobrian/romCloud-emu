//! Recompilateur du 68000 : un bloc d'instructions (jusqu'au prochain saut, appel, retour, exception ou
//! changement de SR ; `MAX_INSTRUCTIONS` au plus) devient une fonction en code machine de l'appareil.
//!
//! - D0-D7, A0-A7 et les drapeaux (séparés) dans des variables de Cranelift, lus à l'entrée ; seuls les
//!   registres modifiés sont rangés aux sorties, et les drapeaux qui ne servent pas ne sont pas calculés.
//! - Les accès mémoire passent par le runtime (tableau `helpers` de l'état du processeur) ; en mode `direct`,
//!   d'abord par les tables de pages de l'état. Une écriture qui demande une synchronisation (bus du Z80,
//!   DMA, code modifié) termine le bloc.
//! - Les opérations rares et longues (division, BCD, ROXL/ROXR par registre, exceptions, SR) appellent des
//!   routines du runtime partagées avec l'interpréteur de référence (m68k.rs), qui ne sert qu'aux essais.
//! - Le bloc rend ses cycles, comptés comme l'interpréteur (vérifié bloc par bloc avec `--verify`).
//! - Mode `exact` (arcade) : durées du manuel, erreurs d'adresse, instructions invalides et privilégiées.
//!   La trace est faite par la machine (blocs d'une instruction).
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::collections::{HashMap, HashSet};

use super::m68k::offsets as o;
use super::m68k_info as info;

pub const MAX_INSTRUCTIONS: usize = 48;
const MAX_BLOCKS: usize = 120;

pub const H_READ8: usize = 0;
pub const H_READ16: usize = 1;
pub const H_WRITE8: usize = 2;
pub const H_WRITE16: usize = 3;
/// (machine, vecteur) → cycles ; état rangé, PC empilé = PC rangé.
pub const H_EXCEPTION: usize = 4;
/// (machine, rx | signé << 8, diviseur) → cycles | exception << 16.
pub const H_DIVIDE: usize = 5;
/// (genre | gauche << 2 | taille << 3, valeur, nombre, SR) → valeur | SR << 32.
pub const H_SHIFT: usize = 6;
/// (addition, d, s, SR) → résultat | SR << 16.
pub const H_BCD: usize = 7;
/// (machine, SR) : écriture de SR (changement de pile éventuel).
pub const H_SET_SR: usize = 8;
/// (machine, SR) : STOP.
pub const H_STOP: usize = 9;
/// (machine) : RTE ; non nul : erreur d'adresse (cycles).
pub const H_RTE: usize = 10;
/// (machine, adresse, instruction | lecture << 16 | programme << 17) → cycles : erreur d'adresse.
pub const H_FAULT: usize = 11;

const XF: u32 = 0x10;
const NF: u32 = 0x08;
const ZF: u32 = 0x04;
const VF: u32 = 0x02;
const CF: u32 = 0x01;
const SR_DIRTY: u32 = 1 << 16;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// Durées et exceptions du manuel (voir `M68k::exact`).
    pub exact: bool,
    /// Accès directs par les tables de pages (`M68k::read_map`, `write_map`).
    pub direct: bool,
}

fn mask(size: u32) -> u32 {
    match size {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => 0xFFFF_FFFF,
    }
}
fn size_bits(bits: u16) -> u32 {
    match bits {
        0 => 1,
        1 => 2,
        _ => 4,
    }
}

pub struct Built {
    pub func: Function,
    /// Adresses où l'exécution peut se poursuivre (traduction d'avance à l'import).
    pub successors: Vec<u32>,
    pub instructions: usize,
    /// Fin du code lu (adresse qui suit le dernier mot).
    pub end: u32,
}

#[derive(Clone, Copy)]
enum Ea {
    D(usize),
    A(usize),
    Mem(Value),
    /// Long (ou mot) postincrémenté en mode exact : registre avancé après le contrôle de l'adresse.
    Inc(Value, usize),
    Imm(Value),
}

/// Traduit le bloc qui commence en `start` ; `code` lit les mots de 16 bits du programme.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u16, start: u32, limit: usize) -> Built {
    build_opt(isa, code, start, limit, Opts::default())
}

pub fn build_opt(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u16, start: u32, limit: usize, opts: Opts) -> Built {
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

    let mk_sig = |b: &mut FunctionBuilder, params: &[Type], ret: Type| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(ret));
        b.import_signature(s)
    };
    let sig_c0 = mk_sig(&mut b, &[I64], I32);
    let sig_c1 = mk_sig(&mut b, &[I64, I32], I32);
    let sig_c2 = mk_sig(&mut b, &[I64, I32, I32], I32);
    let sig_shift = mk_sig(&mut b, &[I32, I32, I32, I32], I64);
    let sig_bcd = mk_sig(&mut b, &[I32, I32, I32, I32], I32);

    let d: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let a: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let [high, fx, fnn, fz, fv, fc, cyc]: [Variable; 7] = std::array::from_fn(|_| b.declare_var(I32));
    let (mut rmap, mut wmap) = (ctx, ctx);
    if opts.direct {
        rmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, o::READ_MAP);
        wmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, o::WRITE_MAP);
    }
    let mut e = Emitter {
        b,
        code,
        ctx,
        d,
        a,
        high,
        fx,
        fnn,
        fz,
        fv,
        fc,
        cyc,
        sig_c0,
        sig_c1,
        sig_c2,
        sig_shift,
        sig_bcd,
        pc: start,
        write_flag: None,
        successors: Vec::new(),
        opts,
        rmap,
        wmap,
        dirty: 0,
        consts: HashMap::new(),
        even: HashSet::new(),
        cyc0: ctx,
        op: 0,
        op_pc: start,
        program: false,
    };
    e.load_state();
    let zero = e.k(0);
    e.b.def_var(e.cyc, zero);

    let mut count = 0;
    let mut end = start;
    loop {
        // Beaucoup d'accès directs : le code grossit, le bloc s'arrête.
        if count >= limit || opts.direct && e.b.func.dfg.num_blocks() > MAX_BLOCKS {
            let pc = e.pc;
            e.successors.push(pc);
            e.exit_const(pc);
            break;
        }
        e.cyc0 = e.b.use_var(e.cyc);
        e.op_pc = e.pc;
        e.program = false;
        let op = e.fetch16();
        e.op = op;
        count += 1;
        let open = e.instr_exact(op);
        end = end.max(e.pc);
        if !open {
            break;
        }
        let next = e.pc;
        e.end_instruction(next);
    }
    let Emitter { mut b, successors, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, successors, instructions: count, end }
}

struct Emitter<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u32) -> u16,
    ctx: Value,
    d: [Variable; 8],
    a: [Variable; 8],
    /// SR sans les drapeaux, puis X, N, Z, V, C (0 ou 1).
    high: Variable,
    fx: Variable,
    fnn: Variable,
    fz: Variable,
    fv: Variable,
    fc: Variable,
    cyc: Variable,
    sig_c0: SigRef,
    sig_c1: SigRef,
    sig_c2: SigRef,
    sig_shift: SigRef,
    sig_bcd: SigRef,
    /// Adresse du prochain mot à lire (pendant la traduction).
    pc: u32,
    /// Écritures de l'instruction en cours : non nul si une synchronisation est demandée.
    write_flag: Option<Value>,
    successors: Vec<u32>,
    opts: Opts,
    rmap: Value,
    wmap: Value,
    /// Registres (bits 0-15) et SR (16) à ranger en sortie.
    dirty: u32,
    /// Valeurs constantes connues (adresses absolues).
    consts: HashMap<Value, u32>,
    /// Adresses déjà contrôlées paires.
    even: HashSet<Value>,
    /// Cycles au début de l'instruction, son mot et son adresse.
    cyc0: Value,
    op: u16,
    op_pc: u32,
    /// Opérande relatif au PC : accès à l'espace programme (pile d'une erreur d'adresse).
    program: bool,
}

impl Emitter<'_, '_> {
    // --- Briques ---

    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    /// Constante retenue (adresse) : pas de contrôle à l'exécution.
    fn addr(&mut self, v: u32) -> Value {
        let r = self.k(v);
        self.consts.insert(r, v);
        r
    }
    fn andk(&mut self, x: Value, m: u32) -> Value {
        if m == 0xFFFF_FFFF {
            return x;
        }
        let c = self.k(m);
        self.b.ins().band(x, c)
    }
    fn addk(&mut self, x: Value, n: u32) -> Value {
        if let Some(&c) = self.consts.get(&x) {
            return self.addr(c.wrapping_add(n));
        }
        if n == 0 {
            return x;
        }
        let c = self.k(n);
        let r = self.b.ins().iadd(x, c);
        if n & 1 == 0 && self.even.contains(&x) {
            self.even.insert(r);
        }
        r
    }
    fn shlk(&mut self, x: Value, n: u32) -> Value {
        let c = self.k(n);
        self.b.ins().ishl(x, c)
    }
    fn shrk(&mut self, x: Value, n: u32) -> Value {
        let c = self.k(n);
        self.b.ins().ushr(x, c)
    }
    fn or(&mut self, x: Value, y: Value) -> Value {
        self.b.ins().bor(x, y)
    }
    fn b01(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn ne0(&mut self, x: Value) -> Value {
        let z = self.k(0);
        let c = self.b.ins().icmp(IntCC::NotEqual, x, z);
        self.b01(c)
    }
    fn eq0(&mut self, x: Value) -> Value {
        let z = self.k(0);
        let c = self.b.ins().icmp(IntCC::Equal, x, z);
        self.b01(c)
    }
    fn not01(&mut self, x: Value) -> Value {
        let one = self.k(1);
        self.b.ins().bxor(x, one)
    }
    /// Bit de poids fort de `v` sur `size` octets.
    fn top(&mut self, v: Value, size: u32) -> Value {
        let t = self.shrk(v, size * 8 - 1);
        self.andk(t, 1)
    }
    fn sext(&mut self, v: Value, size: u32) -> Value {
        let n = match size {
            1 => 24,
            2 => 16,
            _ => return v,
        };
        let c = self.k(n);
        let t = self.b.ins().ishl(v, c);
        self.b.ins().sshr(t, c)
    }
    /// Cycles approchés (sans effet en mode exact).
    fn cyc_add(&mut self, n: u32) {
        if n == 0 || self.opts.exact {
            return;
        }
        self.cyc_force(n);
    }
    /// Cycles variables du mode exact.
    fn ex(&mut self, n: u32) {
        if self.opts.exact {
            self.cyc_force(n);
        }
    }
    fn cyc_force(&mut self, n: u32) {
        let c = self.b.use_var(self.cyc);
        let v = self.addk(c, n);
        self.b.def_var(self.cyc, v);
    }
    fn cyc_add_v(&mut self, n: Value) {
        let c = self.b.use_var(self.cyc);
        let v = self.b.ins().iadd(c, n);
        self.b.def_var(self.cyc, v);
    }

    fn fetch16(&mut self) -> u16 {
        let v = (self.code)(self.pc);
        self.pc = self.pc.wrapping_add(2);
        self.cyc_add(4);
        v
    }
    fn fetch32(&mut self) -> u32 {
        let hi = self.fetch16() as u32;
        (hi << 16) | self.fetch16() as u32
    }
    fn peek16(&self, at: u32) -> u16 {
        (self.code)(at)
    }

    fn getd(&mut self, r: usize) -> Value {
        self.b.use_var(self.d[r])
    }
    fn setd(&mut self, r: usize, v: Value) {
        self.dirty |= 1 << r;
        self.b.def_var(self.d[r], v);
    }
    fn geta(&mut self, r: usize) -> Value {
        self.b.use_var(self.a[r])
    }
    fn seta(&mut self, r: usize, v: Value) {
        self.dirty |= 0x100 << r;
        self.b.def_var(self.a[r], v);
    }
    /// SR entier, drapeaux compris.
    fn getsr(&mut self) -> Value {
        let mut v = self.b.use_var(self.high);
        for (var, sh) in [(self.fx, 4), (self.fnn, 3), (self.fz, 2), (self.fv, 1), (self.fc, 0)] {
            let f = self.b.use_var(var);
            let f = self.shlk(f, sh);
            v = self.or(v, f);
        }
        v
    }
    fn setsr(&mut self, v: Value) {
        self.dirty |= SR_DIRTY;
        self.def_sr(v);
    }
    fn def_sr(&mut self, v: Value) {
        for (var, sh) in [(self.fx, 4), (self.fnn, 3), (self.fz, 2), (self.fv, 1), (self.fc, 0)] {
            let f = self.shrk(v, sh);
            let f = self.andk(f, 1);
            self.b.def_var(var, f);
        }
        let h = self.andk(v, 0xFFE0);
        self.b.def_var(self.high, h);
    }
    /// Dn modifié sur `size` octets (le reste gardé).
    fn setd_sized(&mut self, r: usize, v: Value, size: u32) {
        if size == 4 {
            self.setd(r, v);
            return;
        }
        let m = mask(size);
        let old = self.getd(r);
        let hi = self.andk(old, !m);
        let lo = self.andk(v, m);
        let n = self.or(hi, lo);
        self.setd(r, n);
    }
    /// Registre 0-15 (D0-D7, A0-A7).
    fn getr(&mut self, i: usize) -> Value {
        if i < 8 {
            self.getd(i)
        } else {
            self.geta(i - 8)
        }
    }
    fn setr(&mut self, i: usize, v: Value) {
        if i < 8 {
            self.setd(i, v)
        } else {
            self.seta(i - 8, v)
        }
    }

    // --- État, sorties ---

    fn load_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            let v = self.b.ins().load(I32, fl, self.ctx, o::D + 4 * r as i32);
            self.b.def_var(self.d[r], v);
            let v = self.b.ins().load(I32, fl, self.ctx, o::A + 4 * r as i32);
            self.b.def_var(self.a[r], v);
        }
        let v = self.b.ins().uload16(I32, fl, self.ctx, o::SR);
        self.def_sr(v);
        self.dirty = 0;
    }
    /// Range les registres modifiés (la suite du bloc les tient toujours pour modifiés).
    fn store_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            if self.dirty & (1 << r) != 0 {
                let v = self.b.use_var(self.d[r]);
                self.b.ins().store(fl, v, self.ctx, o::D + 4 * r as i32);
            }
            if self.dirty & (0x100 << r) != 0 {
                let v = self.b.use_var(self.a[r]);
                self.b.ins().store(fl, v, self.ctx, o::A + 4 * r as i32);
            }
        }
        if self.dirty & SR_DIRTY != 0 {
            let v = self.getsr();
            self.b.ins().istore16(fl, v, self.ctx, o::SR);
        }
    }
    fn store_pc(&mut self, pc: Value) {
        self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, o::PC);
    }
    fn ret(&mut self) {
        let c = self.b.use_var(self.cyc);
        self.b.ins().return_(&[c]);
    }
    /// Sortie vers `pc` (erreur d'adresse s'il est impair, en mode exact).
    fn exit(&mut self, pc: Value) {
        self.guard(pc, 2, true, true);
        self.store_state();
        self.store_pc(pc);
        self.ret();
    }
    fn exit_const(&mut self, pc: u32) {
        let p = self.addr(pc);
        if self.opts.exact && pc & 1 != 0 {
            self.fault(p, true, true);
            return;
        }
        self.store_state();
        self.store_pc(p);
        self.ret();
    }
    /// Sortie avec le PC laissé par le runtime.
    fn exit_keep_pc(&mut self) {
        self.store_state();
        self.ret();
    }

    fn end_instruction(&mut self, next: u32) {
        if let Some(flag) = self.write_flag.take() {
            let out = self.b.create_block();
            let cont = self.b.create_block();
            self.b.ins().brif(flag, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.b.set_cold_block(out);
            self.successors.push(next);
            self.exit_const(next);
            self.b.switch_to_block(cont);
        }
    }

    // --- Runtime ---

    fn helper_ptr(&mut self, index: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32)
    }
    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.helper_ptr(index);
        let call = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(call)[0]
    }
    /// Appel du runtime avec l'état rangé (PC = `pc`) puis relu.
    fn sync_call(&mut self, sig: SigRef, index: usize, args: &[Value], pc: u32) -> Value {
        self.store_state();
        let p = self.k(pc);
        self.store_pc(p);
        let ctx = self.ctx;
        let mut all = vec![ctx];
        all.extend_from_slice(args);
        let r = self.call(sig, index, &all);
        self.load_state();
        r
    }
    /// Exception `vector` (PC empilé : `pc`) ; termine le chemin courant.
    fn exception(&mut self, vector: u32, pc: u32) {
        let v = self.k(vector);
        self.store_state();
        let p = self.k(pc);
        self.store_pc(p);
        let (sig, ctx) = (self.sig_c1, self.ctx);
        let c = self.call(sig, H_EXCEPTION, &[ctx, v]);
        self.cyc_add_v(c);
        self.ret();
    }
    /// Erreur d'adresse ; termine le chemin courant.
    fn fault(&mut self, addr: Value, read: bool, program: bool) {
        self.store_state();
        let p = self.k(self.pc);
        self.store_pc(p);
        let info = self.k(self.op as u32 | (read as u32) << 16 | (program as u32) << 17);
        let (sig, ctx) = (self.sig_c2, self.ctx);
        let c = self.call(sig, H_FAULT, &[ctx, addr, info]);
        let c = self.b.ins().iadd(self.cyc0, c);
        self.b.ins().return_(&[c]);
    }
    /// Mode exact : accès de `size` octets refusé si `addr` est impair.
    fn guard(&mut self, addr: Value, size: u32, read: bool, program: bool) {
        if !self.opts.exact || size == 1 {
            return;
        }
        if self.consts.get(&addr).is_some_and(|a| a & 1 == 0) || self.even.contains(&addr) {
            return;
        }
        let odd = self.andk(addr, 1);
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(odd, out, &[], cont, &[]);
        self.b.switch_to_block(out);
        self.b.set_cold_block(out);
        self.fault(addr, read, program);
        self.b.switch_to_block(cont);
        self.even.insert(addr);
    }
    /// Mode exact : exception 8 en mode utilisateur.
    fn privileged(&mut self) {
        let h = self.b.use_var(self.high);
        let s = self.andk(h, 0x2000);
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(s, cont, &[], out, &[]);
        self.b.switch_to_block(out);
        self.b.set_cold_block(out);
        let saved = self.b.use_var(self.cyc);
        let c0 = self.cyc0;
        self.b.def_var(self.cyc, c0);
        let pc = self.op_pc;
        self.exception(8, pc);
        self.b.switch_to_block(cont);
        self.b.def_var(self.cyc, saved);
    }

    /// Page directe de `addr` (0 si l'accès passe par le runtime) et décalage dans la page.
    fn page(&mut self, map: Value, addr: Value) -> (Value, Value) {
        let i = self.shrk(addr, 12);
        let i = self.andk(i, 0xFFF);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let slot = self.b.ins().iadd(map, i);
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), slot, 0);
        let off = self.andk(addr, 0xFFF);
        let off = self.b.ins().uextend(I64, off);
        (p, off)
    }
    /// Cycles écoulés, pour le matériel qui en dépend (accès lents seulement).
    fn note_cycles(&mut self) {
        if self.opts.direct {
            let c = self.b.use_var(self.cyc);
            self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, o::CYCLES);
        }
    }
    fn rd_slow(&mut self, size: u32, addr: Value) -> Value {
        self.note_cycles();
        let ctx = self.ctx;
        let sig = self.sig_c1;
        match size {
            1 => self.call(sig, H_READ8, &[ctx, addr]),
            2 => self.call(sig, H_READ16, &[ctx, addr]),
            _ => {
                let hi = self.call(sig, H_READ16, &[ctx, addr]);
                let a2 = self.addk(addr, 2);
                let lo = self.call(sig, H_READ16, &[ctx, a2]);
                let hi = self.shlk(hi, 16);
                self.or(hi, lo)
            }
        }
    }
    /// Lecture (adresse déjà contrôlée).
    fn rd(&mut self, size: u32, addr: Value) -> Value {
        if !self.opts.direct {
            return self.rd_slow(size, addr);
        }
        let (p, off) = self.page(self.rmap, addr);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I32);
        let ok = self.direct_ok(p, off, size);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, off);
        let fl = MemFlagsData::new().with_notrap();
        let v = match size {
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
        let v = self.rd_slow(size, addr);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    /// Page présente, et long qui n'en déborde pas.
    fn direct_ok(&mut self, p: Value, off: Value, size: u32) -> Value {
        if size < 4 {
            return p;
        }
        let z = self.b.ins().iconst(I64, 0);
        let there = self.b.ins().icmp(IntCC::NotEqual, p, z);
        let last = self.b.ins().iconst(I64, 0xFFC);
        let fits = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, off, last);
        self.b.ins().band(there, fits)
    }
    fn wr_slow(&mut self, size: u32, addr: Value, v: Value, low_first: bool) -> Value {
        self.note_cycles();
        let ctx = self.ctx;
        let sig = self.sig_c2;
        match size {
            1 => self.call(sig, H_WRITE8, &[ctx, addr, v]),
            2 => self.call(sig, H_WRITE16, &[ctx, addr, v]),
            _ => {
                let hi = self.shrk(v, 16);
                let a2 = self.addk(addr, 2);
                let (f1, f2);
                if low_first {
                    f1 = self.call(sig, H_WRITE16, &[ctx, a2, v]);
                    f2 = self.call(sig, H_WRITE16, &[ctx, addr, hi]);
                } else {
                    f1 = self.call(sig, H_WRITE16, &[ctx, addr, hi]);
                    f2 = self.call(sig, H_WRITE16, &[ctx, a2, v]);
                }
                self.or(f1, f2)
            }
        }
    }
    /// Écriture (adresse déjà contrôlée). `last` : plus rien ne suit dans l'instruction, le bloc peut
    /// s'arrêter juste après.
    fn wr_at(&mut self, size: u32, addr: Value, v: Value, low_first: bool, last: bool) {
        if !self.opts.direct {
            let flag = self.wr_slow(size, addr, v, low_first);
            self.write_flag = Some(match self.write_flag {
                Some(prev) => self.b.ins().bor(prev, flag),
                None => flag,
            });
            return;
        }
        let (p, off) = self.page(self.wmap, addr);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        if !last {
            self.b.append_block_param(done, I32);
        }
        let ok = self.direct_ok(p, off, size);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let at = self.b.ins().iadd(p, off);
        let fl = MemFlagsData::new().with_notrap();
        match size {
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
        if last {
            self.b.ins().jump(done, &[]);
        } else {
            let z = self.k(0);
            self.b.ins().jump(done, &[z.into()]);
        }
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        let flag = self.wr_slow(size, addr, v, low_first);
        if last {
            let out = self.b.create_block();
            self.b.set_cold_block(out);
            let flag = match self.write_flag {
                Some(prev) => self.b.ins().bor(prev, flag),
                None => flag,
            };
            self.b.ins().brif(flag, out, &[], done, &[]);
            self.b.switch_to_block(out);
            let next = self.pc;
            self.successors.push(next);
            self.exit_const(next);
            self.b.switch_to_block(done);
        } else {
            self.b.ins().jump(done, &[flag.into()]);
            self.b.switch_to_block(done);
            let flag = self.b.block_params(done)[0];
            self.write_flag = Some(match self.write_flag {
                Some(prev) => self.b.ins().bor(prev, flag),
                None => flag,
            });
        }
    }
    fn push32(&mut self, v: Value) {
        let sp = self.geta(7);
        let sp = self.addk(sp, (-4i32) as u32);
        // Comme l'interpréteur : la pile a déjà avancé si l'écriture échoue.
        self.seta(7, sp);
        self.guard(sp, 2, false, false);
        self.wr_at(4, sp, v, false, false);
    }
    fn pop16(&mut self) -> Value {
        let sp = self.geta(7);
        self.guard(sp, 2, true, false);
        let v = self.rd(2, sp);
        let sp = self.addk(sp, 2);
        self.seta(7, sp);
        v
    }
    fn pop32(&mut self) -> Value {
        let sp = self.geta(7);
        self.guard(sp, 2, true, false);
        let v = self.rd(4, sp);
        let sp = self.addk(sp, 4);
        self.seta(7, sp);
        v
    }

    // --- Opérandes ---

    fn index(&mut self, base: Value) -> Value {
        let ext = self.fetch16();
        let r = ((ext >> 12) & 7) as usize;
        let mut x = if ext & 0x8000 != 0 { self.geta(r) } else { self.getd(r) };
        if ext & 0x0800 == 0 {
            x = self.sext(x, 2);
        }
        self.cyc_add(2);
        let s = self.b.ins().iadd(base, x);
        self.addk(s, ext as u8 as i8 as i32 as u32)
    }

    fn ea(&mut self, mode: u16, reg: u16, size: u32) -> Ea {
        let r = reg as usize;
        self.program = mode == 7 && (reg == 2 || reg == 3);
        match mode {
            0 => Ea::D(r),
            1 => Ea::A(r),
            2 => Ea::Mem(self.geta(r)),
            3 => {
                let a = self.geta(r);
                if self.opts.exact && size == 4 {
                    return Ea::Inc(a, r);
                }
                let step = if size == 1 && r == 7 { 2 } else { size };
                let n = self.addk(a, step);
                self.seta(r, n);
                Ea::Mem(a)
            }
            4 => {
                let step = if size == 1 && r == 7 { 2 } else { size };
                let a = self.geta(r);
                let n = self.addk(a, step.wrapping_neg());
                self.seta(r, n);
                self.cyc_add(2);
                Ea::Mem(n)
            }
            5 => {
                let d = self.fetch16() as i16 as i32 as u32;
                let a = self.geta(r);
                Ea::Mem(self.addk(a, d))
            }
            6 => {
                let base = self.geta(r);
                Ea::Mem(self.index(base))
            }
            _ => match reg {
                0 => {
                    let v = self.fetch16() as i16 as i32 as u32;
                    Ea::Mem(self.addr(v))
                }
                1 => {
                    let v = self.fetch32();
                    Ea::Mem(self.addr(v))
                }
                2 => {
                    let pc = self.pc;
                    let d = self.fetch16() as i16 as i32 as u32;
                    Ea::Mem(self.addr(pc.wrapping_add(d)))
                }
                3 => {
                    let pc = self.pc;
                    let base = self.k(pc);
                    Ea::Mem(self.index(base))
                }
                _ => {
                    let v = if size == 4 { self.fetch32() } else { self.fetch16() as u32 & mask(size) };
                    Ea::Imm(self.k(v))
                }
            },
        }
    }

    fn read(&mut self, ea: Ea, size: u32) -> Value {
        match ea {
            Ea::D(r) => {
                let v = self.getd(r);
                self.andk(v, mask(size))
            }
            Ea::A(r) => {
                let v = self.geta(r);
                self.andk(v, mask(size))
            }
            Ea::Imm(v) => v,
            Ea::Mem(a) | Ea::Inc(a, _) => {
                self.cyc_add(if size == 4 { 8 } else { 4 });
                let p = self.program;
                self.guard(a, size, true, p);
                let v = self.rd(size, a);
                if let Ea::Inc(_, r) = ea {
                    let n = self.addk(a, 4);
                    self.seta(r, n);
                }
                v
            }
        }
    }

    /// Écriture du résultat (dernière action de l'instruction).
    fn write(&mut self, ea: Ea, size: u32, v: Value) {
        match ea {
            Ea::D(r) => self.setd_sized(r, v, size),
            Ea::A(r) => {
                let s = self.sext(v, size);
                self.seta(r, s);
            }
            Ea::Imm(_) => {}
            Ea::Mem(a) | Ea::Inc(a, _) => {
                self.cyc_add(if size == 4 { 8 } else { 4 });
                self.guard(a, size, false, false);
                if let Ea::Inc(_, r) = ea {
                    let n = self.addk(a, size);
                    self.seta(r, n);
                }
                self.wr_at(size, a, v, false, true);
            }
        }
    }

    // --- Drapeaux ---

    fn flag01(&mut self, bit: u32) -> Value {
        let var = match bit {
            XF => self.fx,
            NF => self.fnn,
            ZF => self.fz,
            VF => self.fv,
            _ => self.fc,
        };
        self.b.use_var(var)
    }
    fn set01(&mut self, bit: u32, v: Value) {
        self.dirty |= SR_DIRTY;
        let var = match bit {
            XF => self.fx,
            NF => self.fnn,
            ZF => self.fz,
            VF => self.fv,
            _ => self.fc,
        };
        self.b.def_var(var, v);
    }
    /// N et Z de `v`, V et C à 0.
    fn nz(&mut self, v: Value, size: u32) {
        let n = self.top(v, size);
        let m = self.andk(v, mask(size));
        let z = self.eq0(m);
        let zero = self.k(0);
        self.set01(NF, n);
        self.set01(ZF, z);
        self.set01(VF, zero);
        self.set01(CF, zero);
    }

    fn add(&mut self, d: Value, s: Value, size: u32, x: Option<Value>, addx: bool) -> Value {
        let m = mask(size);
        let d = self.andk(d, m);
        let s = self.andk(s, m);
        let mut r = self.b.ins().iadd(d, s);
        if let Some(x) = x {
            r = self.b.ins().iadd(r, x);
        }
        let c = if size < 4 {
            self.shrk(r, size * 8)
        } else {
            // Retenue : (d & s) | (~r & (d | s)), bit 31.
            let a = self.b.ins().band(d, s);
            let o = self.or(d, s);
            let nr = self.b.ins().bnot(r);
            let t = self.b.ins().band(nr, o);
            let t = self.or(a, t);
            self.shrk(t, 31)
        };
        let r = self.andk(r, m);
        let sr_ = self.b.ins().bxor(s, r);
        let dr = self.b.ins().bxor(d, r);
        let vv = self.b.ins().band(sr_, dr);
        let v = self.top(vv, size);
        let mut z = self.eq0(r);
        if addx {
            let oz = self.flag01(ZF);
            z = self.b.ins().band(z, oz);
        }
        let n = self.top(r, size);
        self.set01(XF, c);
        self.set01(CF, c);
        self.set01(VF, v);
        self.set01(ZF, z);
        self.set01(NF, n);
        r
    }

    fn sub(&mut self, d: Value, s: Value, size: u32, x: Option<Value>, subx: bool, cmp: bool) -> Value {
        let m = mask(size);
        let d = self.andk(d, m);
        let s = self.andk(s, m);
        let mut r = self.b.ins().isub(d, s);
        let c = match x {
            None => {
                let c = self.b.ins().icmp(IntCC::UnsignedLessThan, d, s);
                self.b01(c)
            }
            Some(x) => {
                r = self.b.ins().isub(r, x);
                // Emprunt : (~d & s) | (r & (~d | s)), bit fort.
                let nd = self.b.ins().bnot(d);
                let a = self.b.ins().band(nd, s);
                let o = self.or(nd, s);
                let t = self.b.ins().band(r, o);
                let t = self.or(a, t);
                self.top(t, size)
            }
        };
        let r = self.andk(r, m);
        let sd = self.b.ins().bxor(s, d);
        let rd = self.b.ins().bxor(r, d);
        let vv = self.b.ins().band(sd, rd);
        let v = self.top(vv, size);
        let z = self.b.ins().icmp(IntCC::Equal, d, s);
        let mut z = if x.is_none() { self.b01(z) } else { self.eq0(r) };
        if subx {
            let oz = self.flag01(ZF);
            z = self.b.ins().band(z, oz);
        }
        let n = self.top(r, size);
        if !cmp {
            self.set01(XF, c);
        }
        self.set01(CF, c);
        self.set01(VF, v);
        self.set01(ZF, z);
        self.set01(NF, n);
        r
    }

    /// Condition `c` : 0 ou 1.
    fn cond(&mut self, c: u16) -> Value {
        let one = self.k(1);
        let v = match c >> 1 {
            0 => one,
            1 => {
                let (z, cf) = (self.flag01(ZF), self.flag01(CF));
                let t = self.or(z, cf);
                self.not01(t)
            }
            2 => {
                let t = self.flag01(CF);
                self.not01(t)
            }
            3 => {
                let t = self.flag01(ZF);
                self.not01(t)
            }
            4 => {
                let t = self.flag01(VF);
                self.not01(t)
            }
            5 => {
                let t = self.flag01(NF);
                self.not01(t)
            }
            _ => {
                let (n, v) = (self.flag01(NF), self.flag01(VF));
                let mut t = self.b.ins().bxor(n, v);
                if c >= 14 {
                    let z = self.flag01(ZF);
                    t = self.or(t, z);
                }
                self.not01(t)
            }
        };
        if c & 1 != 0 {
            self.not01(v)
        } else {
            v
        }
    }

    // --- Instructions ---

    /// Mode exact : instruction définie et permise, durée fixe ; puis l'instruction.
    fn instr_exact(&mut self, op: u16) -> bool {
        if self.opts.exact {
            let vector = match op >> 12 {
                0xA => 10,
                0xF => 11,
                _ if !info::valid(op) => 4,
                _ => 0,
            };
            if vector != 0 {
                let pc = self.op_pc;
                self.exception(vector, pc);
                return false;
            }
            if info::privileged(op) {
                self.privileged();
            }
            self.cyc_force(info::cycles(op));
        }
        self.instr(op)
    }

    /// Traduit une instruction ; faux si elle termine le bloc.
    fn instr(&mut self, op: u16) -> bool {
        let mode = (op >> 3) & 7;
        let reg = op & 7;
        let rx = ((op >> 9) & 7) as usize;
        match op >> 12 {
            0x0 => self.group0(op, mode, reg, rx),
            0x1..=0x3 => {
                let size = match op >> 12 {
                    1 => 1,
                    3 => 2,
                    _ => 4,
                };
                let src = self.ea(mode, reg, size);
                let v = self.read(src, size);
                let dmode = (op >> 6) & 7;
                if dmode == 1 {
                    let s = self.sext(v, size);
                    self.seta(rx, s);
                } else if self.opts.exact && dmode == 4 && size == 4 {
                    let a = self.geta(rx);
                    let a = self.addk(a, (-4i32) as u32);
                    let a2 = self.addk(a, 2);
                    self.nz(v, size);
                    self.guard(a2, size, false, false);
                    self.seta(rx, a);
                    self.wr_at(4, a, v, true, true);
                } else {
                    let dst = if self.opts.exact && dmode == 3 && size == 2 { Ea::Inc(self.geta(rx), rx) } else { self.ea(dmode, rx as u16, size) };
                    self.nz(v, size);
                    self.write(dst, size, v);
                }
                true
            }
            0x4 => self.group4(op, mode, reg, rx),
            0x5 => self.group5(op, mode, reg, rx),
            0x6 => {
                let c = (op >> 8) & 0xF;
                let base = self.pc;
                let disp = if op & 0xFF == 0 { self.fetch16() as i16 as i32 as u32 } else { op as u8 as i8 as i32 as u32 };
                let target = base.wrapping_add(disp);
                let next = self.pc;
                self.successors.push(target);
                if c == 1 {
                    let ret = self.k(next);
                    self.push32(ret);
                    self.cyc_add(10);
                    self.successors.push(next);
                    self.exit_const(target);
                } else if c == 0 {
                    self.cyc_add(6);
                    self.exit_const(target);
                } else {
                    self.successors.push(next);
                    let t = self.cond(c);
                    let yes = self.b.create_block();
                    let no = self.b.create_block();
                    self.b.ins().brif(t, yes, &[], no, &[]);
                    self.b.switch_to_block(yes);
                    let saved = self.b.use_var(self.cyc);
                    self.cyc_add(6);
                    self.exit_const(target);
                    self.b.switch_to_block(no);
                    self.b.def_var(self.cyc, saved);
                    self.cyc_add(4);
                    if self.opts.exact {
                        // Branchement non pris : le bloc continue.
                        self.ex(if op & 0xFF == 0 { 2 } else { (-2i32) as u32 });
                        return true;
                    }
                    self.exit_const(next);
                }
                false
            }
            0x7 => {
                let v = self.k(op as u8 as i8 as i32 as u32);
                self.setd(rx, v);
                self.nz(v, 4);
                true
            }
            0x8 | 0xC => self.group8c(op, mode, reg, rx),
            0x9 | 0xD => {
                self.addsub(op, mode, reg, rx);
                true
            }
            0xB => {
                self.group_b(op, mode, reg, rx);
                true
            }
            0xE => {
                self.shifts(op, mode, reg, rx);
                true
            }
            0xA => {
                let pc = self.pc.wrapping_sub(2);
                self.exception(10, pc);
                false
            }
            _ => {
                let pc = self.pc.wrapping_sub(2);
                self.exception(11, pc);
                false
            }
        }
    }

    fn group0(&mut self, op: u16, mode: u16, reg: u16, rx: usize) -> bool {
        if op & 0x100 != 0 || (op >> 8) & 0xF == 8 {
            if mode == 1 && op & 0x100 != 0 {
                // MOVEP
                let disp = self.fetch16() as i16 as i32 as u32;
                let base = self.geta(reg as usize);
                let addr = self.addk(base, disp);
                let long = op & 0x40 != 0;
                let n = if long { 4 } else { 2 };
                if op & 0x80 == 0 {
                    let mut v = self.k(0);
                    for i in 0..n {
                        let a = self.addk(addr, i * 2);
                        let byte = self.rd(1, a);
                        let s = self.shlk(v, 8);
                        v = self.or(s, byte);
                    }
                    if long {
                        self.setd(rx, v);
                    } else {
                        self.setd_sized(rx, v, 2);
                    }
                } else {
                    let v = self.getd(rx);
                    for i in 0..n {
                        let a = self.addk(addr, i * 2);
                        let byte = self.shrk(v, 8 * (n - 1 - i));
                        let byte = self.andk(byte, 0xFF);
                        self.wr_at(1, a, byte, false, false);
                    }
                }
                self.cyc_add(8 * n);
                return true;
            }
            // BTST, BCHG, BCLR, BSET
            let bit = if op & 0x100 != 0 {
                self.getd(rx)
            } else {
                let v = self.fetch16() as u32;
                self.k(v)
            };
            let kind = (op >> 6) & 3;
            if mode == 0 {
                let r = reg as usize;
                let bn = self.andk(bit, 31);
                if self.opts.exact && kind != 0 {
                    let hi = self.shrk(bn, 4);
                    let t = self.shlk(hi, 1);
                    self.cyc_add_v(t);
                }
                let one = self.k(1);
                let m = self.b.ins().ishl(one, bn);
                let dv = self.getd(r);
                let t = self.b.ins().band(dv, m);
                let z = self.eq0(t);
                self.set01(ZF, z);
                let nv = match kind {
                    1 => Some(self.b.ins().bxor(dv, m)),
                    2 => {
                        let nm = self.b.ins().bnot(m);
                        Some(self.b.ins().band(dv, nm))
                    }
                    3 => Some(self.b.ins().bor(dv, m)),
                    _ => None,
                };
                if let Some(nv) = nv {
                    self.setd(r, nv);
                }
                self.cyc_add(2);
            } else {
                let ea = self.ea(mode, reg, 1);
                let bn = self.andk(bit, 7);
                let one = self.k(1);
                let m = self.b.ins().ishl(one, bn);
                let v = self.read(ea, 1);
                let t = self.b.ins().band(v, m);
                let z = self.eq0(t);
                self.set01(ZF, z);
                let nv = match kind {
                    1 => self.b.ins().bxor(v, m),
                    2 => {
                        let nm = self.b.ins().bnot(m);
                        self.b.ins().band(v, nm)
                    }
                    3 => self.b.ins().bor(v, m),
                    _ => return true,
                };
                self.write(ea, 1, nv);
            }
            return true;
        }
        let kind = (op >> 9) & 7;
        let sb = (op >> 6) & 3;
        if mode == 7 && reg == 4 {
            // vers CCR / SR
            let imm = self.fetch16() as u32;
            let target = if sb == 0 { 0x00FF } else { 0xFFFF };
            let sr = self.getsr();
            let cur = self.andk(sr, target);
            let immv = self.k(imm);
            let nv = match kind {
                0 => self.b.ins().bor(cur, immv),
                1 => self.b.ins().band(cur, immv),
                5 => self.b.ins().bxor(cur, immv),
                _ => cur,
            };
            let nv = self.andk(nv, target);
            let rest = self.andk(sr, !target & 0xFFFF);
            let full = self.or(rest, nv);
            if sb == 0 {
                let full = self.andk(full, 0xA71F);
                self.setsr(full);
                return true;
            }
            let next = self.pc;
            let sig = self.sig_c1;
            self.sync_call(sig, H_SET_SR, &[full], next);
            self.successors.push(next);
            self.exit_const(next);
            return false;
        }
        let size = size_bits(sb);
        let imm = if size == 4 { self.fetch32() } else { self.fetch16() as u32 & mask(size) };
        let immv = self.k(imm);
        let ea = self.ea(mode, reg, size);
        let d = self.read(ea, size);
        let r = match kind {
            0 => {
                let r = self.b.ins().bor(d, immv);
                self.nz(r, size);
                r
            }
            1 => {
                let r = self.b.ins().band(d, immv);
                self.nz(r, size);
                r
            }
            2 => self.sub(d, immv, size, None, false, false),
            3 => self.add(d, immv, size, None, false),
            5 => {
                let r = self.b.ins().bxor(d, immv);
                self.nz(r, size);
                r
            }
            6 => {
                self.sub(d, immv, size, None, false, true);
                return true;
            }
            _ => return true,
        };
        self.write(ea, size, r);
        true
    }

    fn group4(&mut self, op: u16, mode: u16, reg: u16, rx: usize) -> bool {
        if op & 0x1C0 == 0x1C0 {
            // LEA
            if let Ea::Mem(a) = self.ea(mode, reg, 4) {
                self.seta(rx, a);
            }
            return true;
        }
        if op & 0x1C0 == 0x180 {
            // CHK.W
            let ea = self.ea(mode, reg, 2);
            let bound = self.read(ea, 2);
            let bound = self.sext(bound, 2);
            let dv = self.getd(rx);
            let v = self.sext(dv, 2);
            let zero = self.k(0);
            let neg = self.b.ins().icmp(IntCC::SignedLessThan, v, zero);
            let over = self.b.ins().icmp(IntCC::SignedGreaterThan, v, bound);
            let fail = self.b.ins().bor(neg, over);
            let exc = self.b.create_block();
            let cont = self.b.create_block();
            let n01 = self.b01(neg);
            if self.opts.exact {
                let z = self.eq0(v);
                let n = self.k(0);
                self.set01(ZF, z);
                self.set01(VF, n);
                self.set01(CF, n);
                self.set01(NF, n);
            }
            self.dirty |= SR_DIRTY;
            let old_n = self.flag01(NF);
            let saved = self.b.use_var(self.cyc);
            self.b.ins().brif(fail, exc, &[], cont, &[]);
            self.b.switch_to_block(exc);
            self.b.set_cold_block(exc);
            self.set01(NF, n01);
            if self.opts.exact {
                // Deux cycles de moins quand la comparaison à la borne échoue.
                let diff = self.b.ins().isub(bound, v);
                let t = self.top(diff, 2);
                let o = self.b01(over);
                let early = self.or(t, o);
                let t = self.shlk(early, 1);
                let t = self.b.ins().ineg(t);
                let t = self.addk(t, (-4i32) as u32);
                self.cyc_add_v(t);
            }
            let next = self.pc;
            self.exception(6, next);
            self.b.switch_to_block(cont);
            self.b.def_var(self.cyc, saved);
            self.b.def_var(self.fnn, old_n);
            return true;
        }
        match op {
            0x4E70 => {
                self.cyc_add(128);
                return true;
            }
            0x4E71 => return true,
            0x4E72 => {
                let v = self.fetch16() as u32;
                let v = self.k(v);
                let next = self.pc;
                let sig = self.sig_c1;
                self.sync_call(sig, H_STOP, &[v], next);
                self.successors.push(next);
                self.exit_keep_pc();
                return false;
            }
            0x4E73 => {
                let next = self.pc;
                let sig = self.sig_c0;
                let c = self.sync_call(sig, H_RTE, &[], next);
                self.rte_exit(c);
                return false;
            }
            0x4E75 => {
                let pc = self.pop32();
                self.cyc_add(8);
                self.exit(pc);
                return false;
            }
            0x4E76 => {
                let v = self.flag01(VF);
                let exc = self.b.create_block();
                let cont = self.b.create_block();
                let saved = self.b.use_var(self.cyc);
                self.b.ins().brif(v, exc, &[], cont, &[]);
                self.b.switch_to_block(exc);
                self.b.set_cold_block(exc);
                let c0 = self.cyc0;
                if self.opts.exact {
                    self.b.def_var(self.cyc, c0);
                }
                let next = self.pc;
                self.exception(7, next);
                self.b.switch_to_block(cont);
                self.b.def_var(self.cyc, saved);
                return true;
            }
            0x4E77 => {
                let ccr = self.pop16();
                let ccr = self.andk(ccr, 0x1F);
                let high = self.b.use_var(self.high);
                let high = self.andk(high, 0xFF00);
                let sr = self.or(high, ccr);
                self.setsr(sr);
                let pc = self.pop32();
                self.exit(pc);
                return false;
            }
            0x4AFC => {
                let pc = self.pc.wrapping_sub(2);
                self.exception(4, pc);
                return false;
            }
            _ => {}
        }
        match op & 0xFFF0 {
            0x4E40 => {
                let next = self.pc;
                self.successors.push(next);
                if self.opts.exact {
                    let c0 = self.cyc0;
                    self.b.def_var(self.cyc, c0);
                }
                self.exception(32 + (op & 15) as u32, next);
                return false;
            }
            0x4E50 if op & 8 == 0 => {
                // LINK
                let r = reg as usize;
                let disp = self.fetch16() as i16 as i32 as u32;
                let v = self.geta(r);
                self.push32(v);
                let sp = self.geta(7);
                self.seta(r, sp);
                let sp = self.geta(7);
                let n = self.addk(sp, disp);
                self.seta(7, n);
                return true;
            }
            0x4E50 => {
                // UNLK
                let r = reg as usize;
                let sp = self.geta(r);
                self.guard(sp, 4, true, false);
                let v = self.rd(4, sp);
                let n = self.addk(sp, 4);
                self.seta(7, n);
                self.seta(r, v);
                return true;
            }
            0x4E60 => {
                // MOVE USP
                let fl = MemFlagsData::trusted();
                if op & 8 == 0 {
                    let v = self.geta(reg as usize);
                    self.b.ins().store(fl, v, self.ctx, o::OTHER_SP);
                } else {
                    let v = self.b.ins().load(I32, fl, self.ctx, o::OTHER_SP);
                    self.seta(reg as usize, v);
                }
                return true;
            }
            _ => {}
        }
        match op & 0xFFC0 {
            0x4E80 | 0x4EC0 => {
                // JSR, JMP
                let static_target = match (mode, reg) {
                    (7, 0) => Some(self.peek16(self.pc) as i16 as i32 as u32),
                    (7, 1) => Some(((self.peek16(self.pc) as u32) << 16) | self.peek16(self.pc + 2) as u32),
                    (7, 2) => Some(self.pc.wrapping_add(self.peek16(self.pc) as i16 as i32 as u32)),
                    _ => None,
                };
                let ea = self.ea(mode, reg, 4);
                if let Ea::Mem(a) = ea {
                    if let Some(t) = static_target {
                        self.successors.push(t);
                    }
                    self.guard(a, 2, true, true);
                    if op & 0x40 == 0 {
                        let next = self.pc;
                        self.successors.push(next);
                        let n = self.k(next);
                        self.push32(n);
                    }
                    self.cyc_add(4);
                    self.exit(a);
                    return false;
                }
                self.cyc_add(4);
                return true;
            }
            0x40C0 => {
                let ea = self.ea(mode, reg, 2);
                if self.opts.exact && mode != 0 {
                    self.read(ea, 2);
                }
                let sr = self.getsr();
                self.write(ea, 2, sr);
                return true;
            }
            0x44C0 => {
                let ea = self.ea(mode, reg, 2);
                let v = self.read(ea, 2);
                let v = self.andk(v, 0x1F);
                let high = self.b.use_var(self.high);
                let high = self.andk(high, 0xFF00);
                let sr = self.or(high, v);
                self.setsr(sr);
                return true;
            }
            0x46C0 => {
                let ea = self.ea(mode, reg, 2);
                let v = self.read(ea, 2);
                let next = self.pc;
                let sig = self.sig_c1;
                self.sync_call(sig, H_SET_SR, &[v], next);
                self.successors.push(next);
                self.exit_const(next);
                return false;
            }
            0x4800 => {
                // NBCD
                let ea = self.ea(mode, reg, 1);
                let d = self.read(ea, 1);
                let zero = self.k(0);
                let r = self.bcd(false, zero, d);
                self.write(ea, 1, r);
                return true;
            }
            0x4840 => {
                if mode == 0 {
                    let r = reg as usize;
                    let v = self.getd(r);
                    let s = self.k(16);
                    let v = self.b.ins().rotl(v, s);
                    self.setd(r, v);
                    self.nz(v, 4);
                } else if let Ea::Mem(a) = self.ea(mode, reg, 4) {
                    self.push32(a);
                }
                return true;
            }
            0x4AC0 => {
                // TAS
                let ea = self.ea(mode, reg, 1);
                let v = self.read(ea, 1);
                self.nz(v, 1);
                let n = self.k(0x80);
                let nv = self.or(v, n);
                self.write(ea, 1, nv);
                return true;
            }
            0x4880 | 0x48C0 if mode == 0 => {
                let r = reg as usize;
                let dv = self.getd(r);
                if op & 0x40 == 0 {
                    let v = self.sext(dv, 1);
                    let v = self.andk(v, 0xFFFF);
                    self.setd_sized(r, v, 2);
                    self.nz(v, 2);
                } else {
                    let v = self.sext(dv, 2);
                    self.setd(r, v);
                    self.nz(v, 4);
                }
                return true;
            }
            0x4880 | 0x48C0 | 0x4C80 | 0x4CC0 => {
                self.movem(op, mode, reg);
                return true;
            }
            _ => {}
        }
        // NEGX, CLR, NEG, NOT, TST
        let size = size_bits((op >> 6) & 3);
        let ea = self.ea(mode, reg, size);
        match op & 0xFF00 {
            0x4000 => {
                let d = self.read(ea, size);
                let x = self.flag01(XF);
                let zero = self.k(0);
                let r = self.sub(zero, d, size, Some(x), true, false);
                self.write(ea, size, r);
            }
            0x4200 => {
                self.read(ea, size);
                let zero = self.k(0);
                self.nz(zero, size);
                self.write(ea, size, zero);
            }
            0x4400 => {
                let d = self.read(ea, size);
                let zero = self.k(0);
                let r = self.sub(zero, d, size, None, false, false);
                self.write(ea, size, r);
            }
            0x4600 => {
                let d = self.read(ea, size);
                let n = self.b.ins().bnot(d);
                let n = self.andk(n, mask(size));
                self.nz(n, size);
                self.write(ea, size, n);
            }
            0x4A00 => {
                let d = self.read(ea, size);
                self.nz(d, size);
            }
            _ => {
                let pc = self.pc.wrapping_sub(2);
                self.exception(4, pc);
                return false;
            }
        }
        true
    }

    /// Retour d'exception fait par le runtime (PC rangé) ; `c` non nul : erreur d'adresse.
    fn rte_exit(&mut self, c: Value) {
        if self.opts.exact {
            let out = self.b.create_block();
            let cont = self.b.create_block();
            self.b.ins().brif(c, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.b.set_cold_block(out);
            let t = self.b.ins().iadd(self.cyc0, c);
            self.b.ins().return_(&[t]);
            self.b.switch_to_block(cont);
        }
        self.ret();
    }

    fn movem(&mut self, op: u16, mode: u16, reg: u16) {
        let list = self.fetch16();
        let size: u32 = if op & 0x40 != 0 { 4 } else { 2 };
        let to_regs = op & 0x400 != 0;
        let r = reg as usize;
        let n = list.count_ones();
        self.cyc_add(n * size * 2);
        self.ex(n * size * 2);
        // Registres dans l'ordre des adresses croissantes ; (An) prédécrémenté : liste inversée.
        let pre = !to_regs && mode == 4;
        let regs: Vec<usize> = (0..16).filter(|&i| list & (1 << if pre { 15 - i } else { i }) != 0).collect();
        let base = if pre {
            let a = self.geta(r);
            if n > 0 {
                let at = self.addk(a, (-2i32) as u32);
                self.guard(at, 2, false, false);
            }
            self.addk(a, (n * size).wrapping_neg())
        } else if mode == 3 {
            self.program = false;
            self.geta(r)
        } else {
            match self.ea(mode, reg, size) {
                Ea::Mem(a) => a,
                _ => return,
            }
        };
        if n > 0 && !pre {
            let p = self.program;
            self.guard(base, 2, to_regs, p);
        }
        if n > 0 {
            let values: Vec<Value> = if to_regs { Vec::new() } else { regs.iter().map(|&i| self.getr(i)).collect() };
            let loaded = self.movem_run(size, base, &values, if to_regs { regs.len() } else { 0 }, pre);
            for (&i, &v) in regs.iter().zip(&loaded) {
                let v = if size == 2 { self.sext(v, 2) } else { v };
                self.setr(i, v);
            }
        }
        if pre {
            self.seta(r, base);
        } else if mode == 3 {
            let end = self.addk(base, n * size);
            self.seta(r, end);
        }
    }

    /// Suite de `reads` lectures, ou écriture de `values`, à partir de `base`. Une seule recherche de page si
    /// tout y tient ; sinon chaque accès par le runtime. `down` : les écritures se font en descendant.
    fn movem_run(&mut self, size: u32, base: Value, values: &[Value], reads: usize, down: bool) -> Vec<Value> {
        let count = values.len().max(reads);
        let total = count as u32 * size;
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        let write = reads == 0;
        if self.opts.direct {
            let (p, off) = self.page(if write { self.wmap } else { self.rmap }, base);
            let z = self.b.ins().iconst(I64, 0);
            let there = self.b.ins().icmp(IntCC::NotEqual, p, z);
            let last = self.b.ins().iconst(I64, 0x1000 - total as i64);
            let fits = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, off, last);
            let ok = self.b.ins().band(there, fits);
            for _ in 0..if write { 1 } else { reads } {
                self.b.append_block_param(done, I32);
            }
            self.b.ins().brif(ok, fast, &[], slow, &[]);
            self.b.switch_to_block(fast);
            let at = self.b.ins().iadd(p, off);
            let fl = MemFlagsData::new().with_notrap();
            let mut out = Vec::new();
            for i in 0..count {
                let d = (i as u32 * size) as i32;
                if write {
                    if size == 4 {
                        let t = self.b.ins().bswap(values[i]);
                        self.b.ins().store(fl, t, at, d);
                    } else {
                        let t = self.b.ins().ireduce(I16, values[i]);
                        let t = self.b.ins().bswap(t);
                        self.b.ins().store(fl, t, at, d);
                    }
                } else if size == 4 {
                    let v = self.b.ins().load(I32, fl, at, d);
                    out.push(self.b.ins().bswap(v));
                } else {
                    let v = self.b.ins().load(I16, fl, at, d);
                    let v = self.b.ins().bswap(v);
                    out.push(self.b.ins().uextend(I32, v));
                }
            }
            if write {
                out.push(self.k(0));
            }
            let args: Vec<_> = out.iter().map(|&v| v.into()).collect();
            self.b.ins().jump(done, &args);
            self.b.switch_to_block(slow);
            self.b.set_cold_block(slow);
        }
        let mut out = vec![base; reads];
        let mut flags: Option<Value> = None;
        let order: Vec<usize> = if down { (0..count).rev().collect() } else { (0..count).collect() };
        for i in order {
            let a = self.addk(base, i as u32 * size);
            if write {
                let f = self.wr_slow(size, a, values[i], down && self.opts.exact);
                flags = Some(match flags {
                    Some(p) => self.b.ins().bor(p, f),
                    None => f,
                });
            } else {
                out[i] = self.rd_slow(size, a);
            }
        }
        if self.opts.direct {
            let args: Vec<_> = if write { vec![flags.unwrap().into()] } else { out.iter().map(|&v| v.into()).collect() };
            self.b.ins().jump(done, &args);
            self.b.switch_to_block(done);
            let params = self.b.block_params(done).to_vec();
            if write {
                flags = Some(params[0]);
            } else {
                out = params;
            }
        }
        if let Some(f) = flags {
            self.write_flag = Some(match self.write_flag {
                Some(p) => self.b.ins().bor(p, f),
                None => f,
            });
        }
        out
    }

    fn group5(&mut self, op: u16, mode: u16, reg: u16, rx: usize) -> bool {
        if (op >> 6) & 3 == 3 {
            let c = (op >> 8) & 0xF;
            if mode == 1 {
                // DBcc
                let disp = self.fetch16() as i16 as i32 as u32;
                let next = self.pc;
                let target = next.wrapping_sub(2).wrapping_add(disp);
                self.successors.push(target);
                self.successors.push(next);
                let t = self.cond(c);
                let yes = self.b.create_block();
                let no = self.b.create_block();
                let saved = self.b.use_var(self.cyc);
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                self.cyc_add(8);
                self.ex(2);
                self.exit_const(next);
                self.b.switch_to_block(no);
                self.b.def_var(self.cyc, saved);
                let r = reg as usize;
                let dv = self.getd(r);
                let lo = self.andk(dv, 0xFFFF);
                let v = self.addk(lo, 0xFFFF_FFFF);
                let v = self.andk(v, 0xFFFF);
                let ff = self.k(0xFFFF);
                let again = self.b.ins().icmp(IntCC::NotEqual, v, ff);
                let lp = self.b.create_block();
                let done = self.b.create_block();
                self.b.ins().brif(again, lp, &[], done, &[]);
                self.b.switch_to_block(lp);
                self.cyc_add(6);
                if !self.opts.exact || target & 1 == 0 {
                    self.setd_sized(r, v, 2);
                }
                self.exit_const(target);
                self.b.switch_to_block(done);
                self.b.def_var(self.cyc, saved);
                self.setd_sized(r, v, 2);
                self.cyc_add(10);
                self.ex(4);
                self.exit_const(next);
                return false;
            }
            // Scc
            let ea = self.ea(mode, reg, 1);
            let t = self.cond(c);
            if self.opts.exact {
                if mode != 0 {
                    self.read(ea, 1);
                } else {
                    let two = self.shlk(t, 1);
                    self.cyc_add_v(two);
                }
            }
            let ff = self.k(0xFF);
            let zero = self.k(0);
            let v = self.b.ins().select(t, ff, zero);
            self.write(ea, 1, v);
            return true;
        }
        // ADDQ / SUBQ
        let size = size_bits((op >> 6) & 3);
        let q = if rx == 0 { 8 } else { rx as u32 };
        if mode == 1 {
            let r = reg as usize;
            let a = self.geta(r);
            let n = if op & 0x100 == 0 { self.addk(a, q) } else { self.addk(a, q.wrapping_neg()) };
            self.seta(r, n);
            self.cyc_add(4);
        } else {
            let ea = self.ea(mode, reg, size);
            let d = self.read(ea, size);
            let qv = self.k(q);
            let r = if op & 0x100 == 0 { self.add(d, qv, size, None, false) } else { self.sub(d, qv, size, None, false, false) };
            self.write(ea, size, r);
        }
        true
    }

    fn bcd(&mut self, add: bool, d: Value, s: Value) -> Value {
        let a = self.k(add as u32);
        let sr = self.getsr();
        let sig = self.sig_bcd;
        let r = self.call(sig, H_BCD, &[a, d, s, sr]);
        let nsr = self.shrk(r, 16);
        self.setsr(nsr);
        self.andk(r, 0xFF)
    }

    fn group8c(&mut self, op: u16, mode: u16, reg: u16, rx: usize) -> bool {
        let is_and = op >> 12 == 0xC;
        let opmode = (op >> 6) & 7;
        if opmode == 3 || opmode == 7 {
            let ea = self.ea(mode, reg, 2);
            let s = self.read(ea, 2);
            let signed = opmode == 7;
            if is_and {
                let dv = self.getd(rx);
                let r = if signed {
                    let a = self.sext(dv, 2);
                    let b = self.sext(s, 2);
                    self.b.ins().imul(a, b)
                } else {
                    let a = self.andk(dv, 0xFFFF);
                    self.b.ins().imul(a, s)
                };
                if self.opts.exact {
                    let bits = if signed {
                        let s2 = self.shlk(s, 1);
                        let t = self.b.ins().bxor(s, s2);
                        self.andk(t, 0xFFFF)
                    } else {
                        s
                    };
                    let n = self.b.ins().popcnt(bits);
                    let n = self.shlk(n, 1);
                    self.cyc_add_v(n);
                }
                self.setd(rx, r);
                self.nz(r, 4);
                self.cyc_add(66);
            } else {
                let info = self.k(rx as u32 | (signed as u32) << 8);
                let next = self.pc;
                let sig = self.sig_c2;
                let r = self.sync_call(sig, H_DIVIDE, &[info, s], next);
                let c = self.andk(r, 0xFFFF);
                self.cyc_add_v(c);
                let exc = self.shrk(r, 16);
                let out = self.b.create_block();
                let cont = self.b.create_block();
                self.b.ins().brif(exc, out, &[], cont, &[]);
                self.b.switch_to_block(out);
                self.b.set_cold_block(out);
                self.exit_keep_pc();
                self.b.switch_to_block(cont);
            }
            return true;
        }
        if opmode == 4 && (mode == 0 || mode == 1) {
            // ABCD / SBCD
            if mode == 0 {
                let dv = self.getd(rx);
                let d = self.andk(dv, 0xFF);
                let sv = self.getd(reg as usize);
                let s = self.andk(sv, 0xFF);
                let r = self.bcd(is_and, d, s);
                self.setd_sized(rx, r, 1);
            } else {
                let src = self.ea(4, reg, 1);
                let s = self.read(src, 1);
                let dst = self.ea(4, rx as u16, 1);
                let d = self.read(dst, 1);
                let r = self.bcd(is_and, d, s);
                self.write(dst, 1, r);
            }
            return true;
        }
        if is_and && (opmode == 5 || opmode == 6) && (mode == 0 || mode == 1) {
            // EXG
            let ry = reg as usize;
            match (opmode, mode) {
                (5, 0) => {
                    let (x, y) = (self.getd(rx), self.getd(ry));
                    self.setd(rx, y);
                    self.setd(ry, x);
                }
                (5, 1) => {
                    let (x, y) = (self.geta(rx), self.geta(ry));
                    self.seta(rx, y);
                    self.seta(ry, x);
                }
                _ => {
                    let (x, y) = (self.getd(rx), self.geta(ry));
                    self.setd(rx, y);
                    self.seta(ry, x);
                }
            }
            return true;
        }
        let size = size_bits(opmode & 3);
        let ea = self.ea(mode, reg, size);
        if opmode < 4 {
            let s = self.read(ea, size);
            let dv = self.getd(rx);
            let r = if is_and { self.b.ins().band(dv, s) } else { self.b.ins().bor(dv, s) };
            let r = self.andk(r, mask(size));
            self.setd_sized(rx, r, size);
            self.nz(r, size);
        } else {
            let d = self.read(ea, size);
            let dv = self.getd(rx);
            let r = if is_and { self.b.ins().band(d, dv) } else { self.b.ins().bor(d, dv) };
            let r = self.andk(r, mask(size));
            self.nz(r, size);
            self.write(ea, size, r);
        }
        true
    }

    /// -(An) lu par ADDX et SUBX ; en long et en mode exact, mot faible d'abord, An modifié après.
    fn read_dec(&mut self, r: usize, size: u32) -> (Value, Value) {
        if size == 4 && self.opts.exact {
            let a = self.geta(r);
            let a = self.addk(a, (-4i32) as u32);
            let a2 = self.addk(a, 2);
            self.program = false;
            self.guard(a2, 4, true, false);
            let v = self.rd(4, a);
            self.seta(r, a);
            return (v, a);
        }
        let ea = self.ea(4, r as u16, size);
        let v = self.read(ea, size);
        let Ea::Mem(a) = ea else { unreachable!() };
        (v, a)
    }

    /// (An)+ lu par CMPM ; mode exact : sur une adresse impaire, An n'a avancé que de `partial`.
    fn read_inc(&mut self, r: usize, size: u32, partial: u32) -> Value {
        if size > 1 && self.opts.exact {
            let a = self.geta(r);
            self.program = false;
            let p = self.addk(a, partial);
            self.seta(r, p);
            self.guard(a, size, true, false);
            let v = self.rd(size, a);
            let n = self.addk(a, size);
            self.seta(r, n);
            return v;
        }
        let ea = self.ea(3, r as u16, size);
        self.read(ea, size)
    }

    fn addsub(&mut self, op: u16, mode: u16, reg: u16, rx: usize) {
        let sub = op >> 12 == 0x9;
        let opmode = (op >> 6) & 7;
        if opmode == 3 || opmode == 7 {
            let size = if opmode == 3 { 2 } else { 4 };
            let ea = self.ea(mode, reg, size);
            let v = self.read(ea, size);
            let s = self.sext(v, size);
            let a = self.geta(rx);
            let n = if sub { self.b.ins().isub(a, s) } else { self.b.ins().iadd(a, s) };
            self.seta(rx, n);
            self.cyc_add(4);
        } else if opmode >= 4 && (mode == 0 || mode == 1) {
            let size = size_bits(opmode - 4);
            let x = self.flag01(XF);
            if mode == 0 {
                let d = self.getd(rx);
                let s = self.getd(reg as usize);
                let r = if sub { self.sub(d, s, size, Some(x), true, false) } else { self.add(d, s, size, Some(x), true) };
                self.setd_sized(rx, r, size);
            } else {
                let (s, _) = self.read_dec(reg as usize, size);
                let (d, at) = self.read_dec(rx, size);
                let r = if sub { self.sub(d, s, size, Some(x), true, false) } else { self.add(d, s, size, Some(x), true) };
                self.write(Ea::Mem(at), size, r);
            }
        } else {
            let size = size_bits(opmode & 3);
            let ea = self.ea(mode, reg, size);
            if opmode < 4 {
                let s = self.read(ea, size);
                let d = self.getd(rx);
                let r = if sub { self.sub(d, s, size, None, false, false) } else { self.add(d, s, size, None, false) };
                self.setd_sized(rx, r, size);
            } else {
                let d = self.read(ea, size);
                let s = self.getd(rx);
                let r = if sub { self.sub(d, s, size, None, false, false) } else { self.add(d, s, size, None, false) };
                self.write(ea, size, r);
            }
        }
    }

    fn group_b(&mut self, op: u16, mode: u16, reg: u16, rx: usize) {
        let opmode = (op >> 6) & 7;
        if opmode == 3 || opmode == 7 {
            // CMPA
            let size = if opmode == 3 { 2 } else { 4 };
            let ea = self.ea(mode, reg, size);
            let v = self.read(ea, size);
            let s = self.sext(v, size);
            let d = self.geta(rx);
            self.sub(d, s, 4, None, false, true);
        } else if opmode >= 4 {
            let size = size_bits(opmode - 4);
            if mode == 1 {
                // CMPM
                let s = self.read_inc(reg as usize, size, 2);
                let d = self.read_inc(rx, size, 0);
                self.sub(d, s, size, None, false, true);
            } else {
                // EOR
                let ea = self.ea(mode, reg, size);
                let v = self.read(ea, size);
                let dv = self.getd(rx);
                let r = self.b.ins().bxor(v, dv);
                let r = self.andk(r, mask(size));
                self.nz(r, size);
                self.write(ea, size, r);
            }
        } else {
            let size = size_bits(opmode);
            let ea = self.ea(mode, reg, size);
            let s = self.read(ea, size);
            let d = self.getd(rx);
            self.sub(d, s, size, None, false, true);
        }
    }

    fn shifts(&mut self, op: u16, mode: u16, reg: u16, rx: usize) {
        let (kind, left, size, count, target) = if (op >> 6) & 3 == 3 {
            let ea = self.ea(mode, reg, 2);
            ((op >> 9) & 3, op & 0x100 != 0, 2, Some(1), Some(ea))
        } else {
            let count = if op & 0x20 != 0 { None } else { Some(if rx == 0 { 8 } else { rx as u32 }) };
            ((op >> 3) & 3, op & 0x100 != 0, size_bits((op >> 6) & 3), count, None)
        };
        let v = match target {
            Some(ea) => self.read(ea, 2),
            None => {
                let d = self.getd(reg as usize);
                self.andk(d, mask(size))
            }
        };
        let cv = match count {
            Some(n) => self.k(n),
            None => {
                let d = self.getd(rx);
                self.andk(d, 63)
            }
        };
        if !self.opts.exact {
            let c2 = self.shlk(cv, 1);
            let c2 = self.addk(c2, 2);
            self.cyc_add_v(c2);
        } else if target.is_none() {
            let c2 = self.shlk(cv, 1);
            self.cyc_add_v(c2);
        }
        let nv = if kind == 2 && count.is_none() {
            // ROXL, ROXR par registre : runtime.
            let packed = self.k(kind as u32 | (left as u32) << 2 | size << 3);
            let sr = self.getsr();
            let sig = self.sig_shift;
            let r = self.call(sig, H_SHIFT, &[packed, v, cv, sr]);
            let nv = self.b.ins().ireduce(I32, r);
            let s64 = self.b.ins().ushr_imm_u(r, 32);
            let nsr = self.b.ins().ireduce(I32, s64);
            self.setsr(nsr);
            nv
        } else {
            self.shift(kind, left, size, v, cv, count)
        };
        match target {
            Some(ea) => self.write(ea, 2, nv),
            None => self.setd_sized(reg as usize, nv, size),
        }
    }

    /// Décalage ou rotation sur 64 bits (`v` sans bits au-delà de la taille, 0 à 63 positions).
    fn shift(&mut self, kind: u16, left: bool, size: u32, v: Value, cv: Value, count: Option<u32>) -> Value {
        let n = size * 8;
        let w = self.b.ins().uextend(I64, v);
        let c = self.b.ins().uextend(I64, cv);
        let nk = self.b.ins().iconst(I64, n as i64);
        let m = mask(size);
        // Valeur étendue par son signe.
        let signed = |e: &mut Self, x: Value| {
            let t = e.b.ins().ishl_imm_u(x, 64 - n as i64);
            e.b.ins().sshr_imm_u(t, 64 - n as i64)
        };
        let low = |e: &mut Self, x: Value| {
            let t = e.b.ins().ireduce(I32, x);
            e.andk(t, 1)
        };
        let zero = self.k(0);
        let mut overflow = zero;
        let (r, carry) = match (kind, left) {
            (0, true) | (1, true) => {
                let t = self.b.ins().ishl(w, c);
                let cb = self.b.ins().ushr(t, nk);
                let cb = low(self, cb);
                if kind == 0 {
                    // V : un bit de signe a changé en route.
                    let s = signed(self, w);
                    let ts = signed(self, t);
                    let back = self.b.ins().sshr(ts, c);
                    let ne = self.b.ins().icmp(IntCC::NotEqual, back, s);
                    overflow = self.b01(ne);
                }
                (self.b.ins().ireduce(I32, t), cb)
            }
            (0, false) => {
                let s = signed(self, w);
                let t = self.b.ins().sshr(s, c);
                let s2 = self.b.ins().ishl_imm_u(s, 1);
                let cb = self.b.ins().sshr(s2, c);
                let cb = low(self, cb);
                (self.b.ins().ireduce(I32, t), cb)
            }
            (1, false) => {
                let t = self.b.ins().ushr(w, c);
                let w2 = self.b.ins().ishl_imm_u(w, 1);
                let cb = self.b.ins().ushr(w2, c);
                let cb = low(self, cb);
                (self.b.ins().ireduce(I32, t), cb)
            }
            (2, _) => {
                // Rotation de n + 1 bits, X compris (1 à 8 positions).
                let x = self.flag01(XF);
                let x = self.b.ins().uextend(I64, x);
                let x = self.b.ins().ishl_imm_u(x, n as i64);
                let w = self.b.ins().bor(w, x);
                let k = count.unwrap() as i64;
                let (a, b) = if left { (k, n as i64 + 1 - k) } else { (n as i64 + 1 - k, k) };
                let hi = self.b.ins().ishl_imm_u(w, a);
                let lo = self.b.ins().ushr_imm_u(w, b);
                let t = self.b.ins().bor(hi, lo);
                let cb = self.b.ins().ushr(t, nk);
                let cb = low(self, cb);
                (self.b.ins().ireduce(I32, t), cb)
            }
            _ => {
                let nm = self.b.ins().iconst(I64, n as i64 - 1);
                let k = self.b.ins().band(c, nm);
                let nk_ = self.b.ins().isub(nk, k);
                let (a, b) = if left { (k, nk_) } else { (nk_, k) };
                let hi = self.b.ins().ishl(w, a);
                let lo = self.b.ins().ushr(w, b);
                let t = self.b.ins().bor(hi, lo);
                let t = self.b.ins().ireduce(I32, t);
                let cb = if left { self.andk(t, 1) } else { self.top(t, size) };
                (t, cb)
            }
        };
        let r = self.andk(r, m);
        let (carry, newx) = if count.is_some() {
            (carry, carry)
        } else {
            let nz = self.ne0(cv);
            let old = self.flag01(XF);
            let cy = self.b.ins().band(carry, nz);
            let nx = self.b.ins().select(cv, carry, old);
            (cy, nx)
        };
        self.nz(r, size);
        self.set01(CF, carry);
        if kind != 3 {
            self.set01(XF, newx);
        }
        if kind == 0 && left {
            self.set01(VF, overflow);
        }
        r
    }
}
