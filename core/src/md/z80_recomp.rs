//! Recompilateur du Z80 (son de la Mega Drive) : un bloc d'instructions (jusqu'au prochain saut, appel,
//! retour, HALT ou EI ; `MAX_INSTRUCTIONS` au plus) devient une fonction en code machine de l'appareil.
//!
//! Registres dans des variables de Cranelift, rangés à chaque sortie ; mémoire et ports par le runtime
//! (tableau `helpers` de l'état du Z80). Le bloc rend ses cycles, comptés comme l'interpréteur de référence
//! (z80.rs), qui ne sert qu'aux essais (comparaison bloc par bloc).
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::z80::offsets as o;

pub const MAX_INSTRUCTIONS: usize = 48;

pub const H_READ: usize = 0;
pub const H_WRITE: usize = 1;
pub const H_IN: usize = 2;
pub const H_OUT: usize = 3;
/// (A, F) → A | F << 8.
pub const H_DAA: usize = 4;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// Durées et R exacts (voir `Z80::exact`) ; un branchement non pris n'arrête pas le bloc.
    pub exact: bool,
    /// Accès directs par les tables de pages (`Z80::read_map`, `write_map`).
    pub direct: bool,
}

const CF: u32 = 0x01;
const NF: u32 = 0x02;
const PF: u32 = 0x04;
const XF: u32 = 0x08;
const HF: u32 = 0x10;
const YF: u32 = 0x20;
const ZF: u32 = 0x40;
const SF: u32 = 0x80;

#[derive(Clone, Copy, PartialEq)]
enum Idx {
    Hl,
    Ix,
    Iy,
}

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Fin du code lu (adresse qui suit le dernier octet).
    pub end: u32,
    /// Octets d'opérandes relus en mémoire à l'exécution (voir `build_stretched`).
    pub dynamic: Vec<u16>,
}

/// Traduit le bloc qui commence en `start` ; `code` lit les octets du programme.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize) -> Built {
    build_opt(isa, code, start, limit, Opts::default())
}

pub fn build_opt(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize, opts: Opts) -> Built {
    build_with(isa, code, start, limit, opts, None, None)
}

/// Comme `build`, avec les opérandes réécrits par le programme relus à l'exécution (voir `build_stretched`).
pub fn build_dynamic(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize, dynamic: &dyn Fn(u16) -> bool) -> Built {
    build_with(isa, code, start, limit, Opts::default(), None, Some(dynamic))
}

/// Durées d'une machine qui étire les cycles du processeur (Amstrad : multiples d'une microseconde).
#[derive(Clone, Copy)]
pub struct Stretch {
    /// (Octets de l'instruction, durée exacte en cycles) → durée dans l'unité de la machine.
    pub time: fn(&[u8], u32) -> u32,
    /// Moment des accès au bus dans l'instruction, ajouté à `Z80::cycles` avant chaque appel du runtime.
    pub access: fn(&[u8]) -> u32,
}

/// Comme `build_opt`, avec les durées de `stretch` ; le bloc s'arrête aussi après l'instruction qui atteint
/// `Z80::limit` (interruptions prises à l'instruction près).
///
/// `dynamic` : adresses d'opérandes (valeurs, adresses, déplacements, cibles de JP et CALL) que le programme
/// réécrit ; ces octets sont relus en mémoire à l'exécution au lieu d'être figés dans le bloc, qui n'a donc
/// pas à être retraduit quand ils changent. Ceux qui ont été traités ainsi sont rendus dans `Built::dynamic`.
pub fn build_stretched(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize, opts: Opts, stretch: Stretch, dynamic: &dyn Fn(u16) -> bool) -> Built {
    build_with(isa, code, start, limit, opts, Some(stretch), Some(dynamic))
}

fn build_with(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize, opts: Opts, stretch: Option<Stretch>, dynamic: Option<&dyn Fn(u16) -> bool>) -> Built {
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
    let mk_sig = |b: &mut FunctionBuilder, params: &[Type]| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(I32));
        b.import_signature(s)
    };
    let sig1 = mk_sig(&mut b, &[I64, I32]);
    let sig2 = mk_sig(&mut b, &[I64, I32, I32]);
    let sig_daa = mk_sig(&mut b, &[I32, I32]);
    let r8: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let f = b.declare_var(I32);
    let ix = b.declare_var(I32);
    let iy = b.declare_var(I32);
    let sp = b.declare_var(I32);
    let rr = b.declare_var(I32);
    let cyc = b.declare_var(I32);
    let wz = b.declare_var(I32);
    let (mut rmap, mut wmap) = (ctx, ctx);
    if opts.direct {
        rmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, o::READ_MAP);
        wmap = b.ins().load(I64, MemFlagsData::trusted(), ctx, o::WRITE_MAP);
    }
    let q0 = b.ins().uload8(I32, MemFlagsData::trusted(), ctx, o::Q);
    let mut e = Emitter { b, code, ctx, r8, f, ix, iy, sp, rr, cyc, wz, sig1, sig2, sig_daa, pc: start, write_flag: None, opts, rmap, wmap, dirty: 0, q: Some(q0), flags_set: false, stretch, ins: [0; 6], pre: 0, dynamic, dyn_used: Vec::new() };
    e.load_state();
    let zero = e.k(0);
    e.b.def_var(e.cyc, zero);
    // L'instruction qui suit EI est passée : les interruptions sont de nouveau possibles après elle.
    e.b.ins().istore8(MemFlagsData::trusted(), zero, ctx, o::EI_DELAY);

    let mut count = 0;
    let mut end = start as u32;
    loop {
        if count >= limit {
            let pc = e.pc;
            e.exit_const(pc);
            break;
        }
        // F de l'instruction précédente, si elle l'a modifié (bits 3 et 5 de SCF et CCF).
        if count > 0 {
            e.q = if e.flags_set { Some(e.getf()) } else { None };
        }
        e.flags_set = false;
        if e.stretch.is_some() {
            e.ins = std::array::from_fn(|i| (e.code)(e.pc.wrapping_add(i as u16)));
            e.pre = 0;
        }
        count += 1;
        let open = e.step();
        end = end.max(e.pc as u32);
        if !open {
            break;
        }
        let next = e.pc;
        e.end_instruction(next);
    }
    let Emitter { mut b, dyn_used, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end, dynamic: dyn_used }
}

struct Emitter<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u16) -> u8,
    ctx: Value,
    /// B, C, D, E, H, L, (inutilisé), A : numérotation des instructions.
    r8: [Variable; 8],
    f: Variable,
    ix: Variable,
    iy: Variable,
    sp: Variable,
    rr: Variable,
    cyc: Variable,
    wz: Variable,
    sig1: SigRef,
    sig2: SigRef,
    sig_daa: SigRef,
    pc: u16,
    write_flag: Option<Value>,
    opts: Opts,
    rmap: Value,
    wmap: Value,
    /// Registres à ranger en sortie (bits 0-7 : B à A, 8 F, 9 IX, 10 IY, 11 SP, 12 R, 13 WZ).
    dirty: u32,
    q: Option<Value>,
    flags_set: bool,
    /// Durées étirées : octets de l'instruction en cours, cycles exacts de ses préfixes.
    stretch: Option<Stretch>,
    ins: [u8; 6],
    pre: u32,
    dynamic: Option<&'c dyn Fn(u16) -> bool>,
    dyn_used: Vec<u16>,
}

const REG_OFFSET: [i32; 8] = [o::B, o::C, o::D, o::E, o::H, o::L, -1, o::A];

impl Emitter<'_, '_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn andk(&mut self, x: Value, m: u32) -> Value {
        let c = self.k(m);
        self.b.ins().band(x, c)
    }
    fn addk(&mut self, x: Value, n: u32) -> Value {
        let c = self.k(n);
        self.b.ins().iadd(x, c)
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
    fn xor(&mut self, x: Value, y: Value) -> Value {
        self.b.ins().bxor(x, y)
    }
    fn b01(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn cmpk(&mut self, cc: IntCC, x: Value, n: u32) -> Value {
        let c = self.k(n);
        let t = self.b.ins().icmp(cc, x, c);
        self.b01(t)
    }
    /// `bit` si `c` (0 ou 1), sinon 0.
    fn flag_if(&mut self, c: Value, bit: u32) -> Value {
        let sh = bit.trailing_zeros();
        self.shlk(c, sh)
    }
    /// Cycles d'un préfixe : comptés avec ceux de l'instruction quand les durées sont étirées.
    fn cyc_pre(&mut self, n: u32) {
        if self.stretch.is_some() {
            self.pre += n;
        } else {
            self.cyc_add(n);
        }
    }
    fn cyc_add(&mut self, n: u32) {
        let n = match self.stretch {
            Some(s) => (s.time)(&self.ins, self.pre + n),
            None => n,
        };
        let c = self.b.use_var(self.cyc);
        let v = self.addk(c, n);
        self.b.def_var(self.cyc, v);
    }
    fn fetch(&mut self) -> u8 {
        let v = (self.code)(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }
    fn fetch16(&mut self) -> u16 {
        let lo = self.fetch() as u16;
        lo | ((self.fetch() as u16) << 8)
    }
    /// Les `n` prochains octets comptent-ils un opérande réécrit par le programme ?
    fn is_dynamic(&self, n: u16) -> bool {
        self.dynamic.is_some_and(|d| (0..n).any(|i| d(self.pc.wrapping_add(i))))
    }
    /// Octet d'opérande : constante, ou relu en mémoire s'il est réécrit par le programme.
    fn imm8(&mut self) -> Value {
        if !self.is_dynamic(1) {
            let v = self.fetch() as u32;
            return self.k(v);
        }
        self.dyn_used.push(self.pc);
        let a = self.k(self.pc as u32);
        self.pc = self.pc.wrapping_add(1);
        self.read(a)
    }
    fn imm16(&mut self) -> Value {
        if !self.is_dynamic(2) {
            let v = self.fetch16() as u32;
            return self.k(v);
        }
        let lo = self.imm8();
        let hi = self.imm8();
        let hi = self.shlk(hi, 8);
        self.or(hi, lo)
    }
    /// Déplacement signé de (IX+d).
    fn disp(&mut self) -> Value {
        if !self.is_dynamic(1) {
            let d = self.fetch() as i8 as i32 as u32;
            return self.k(d);
        }
        let v = self.imm8();
        let v = self.b.ins().ireduce(cranelift_codegen::ir::types::I8, v);
        self.b.ins().sextend(I32, v)
    }

    fn get(&mut self, r: usize) -> Value {
        self.b.use_var(self.r8[r])
    }
    fn set(&mut self, r: usize, v: Value) {
        self.dirty |= 1 << r;
        self.b.def_var(self.r8[r], v);
    }
    fn getf(&mut self) -> Value {
        self.b.use_var(self.f)
    }
    fn setf(&mut self, v: Value) {
        self.flags_set = true;
        self.setf_quiet(v);
    }
    /// F remplacé sans que l'instruction compte comme modifiant les drapeaux (POP AF, EX AF).
    fn setf_quiet(&mut self, v: Value) {
        self.dirty |= 1 << 8;
        self.b.def_var(self.f, v);
    }
    fn set_wz(&mut self, v: Value) {
        self.dirty |= 1 << 13;
        let v = self.andk(v, 0xFFFF);
        self.b.def_var(self.wz, v);
    }
    /// WZ = `v` + 1.
    fn set_wz1(&mut self, v: Value) {
        let t = self.addk(v, 1);
        self.set_wz(t);
    }
    /// WZ = A : (octet faible de `v` + 1).
    fn set_wz_a(&mut self, v: Value) {
        let lo = self.addk(v, 1);
        let lo = self.andk(lo, 0xFF);
        let a = self.get(7);
        let hi = self.shlk(a, 8);
        let t = self.or(hi, lo);
        self.set_wz(t);
    }
    fn set_sp(&mut self, v: Value) {
        self.dirty |= 1 << 11;
        self.b.def_var(self.sp, v);
    }
    fn set_rr(&mut self, v: Value) {
        self.dirty |= 1 << 12;
        self.b.def_var(self.rr, v);
    }
    fn not_exact(&self, n: u32, exact: u32) -> u32 {
        if self.opts.exact {
            exact
        } else {
            n
        }
    }
    fn pair(&mut self, hi: usize, lo: usize) -> Value {
        let h = self.get(hi);
        let l = self.get(lo);
        let h = self.shlk(h, 8);
        self.or(h, l)
    }
    fn set_pair(&mut self, hi: usize, lo: usize, v: Value) {
        let h = self.shrk(v, 8);
        let h = self.andk(h, 0xFF);
        let l = self.andk(v, 0xFF);
        self.set(hi, h);
        self.set(lo, l);
    }
    fn bc(&mut self) -> Value {
        self.pair(0, 1)
    }
    fn de(&mut self) -> Value {
        self.pair(2, 3)
    }
    fn hl(&mut self) -> Value {
        self.pair(4, 5)
    }
    fn idx(&mut self, x: Idx) -> Value {
        match x {
            Idx::Hl => self.hl(),
            Idx::Ix => self.b.use_var(self.ix),
            Idx::Iy => self.b.use_var(self.iy),
        }
    }
    fn set_idx(&mut self, x: Idx, v: Value) {
        let v = self.andk(v, 0xFFFF);
        match x {
            Idx::Hl => self.set_pair(4, 5, v),
            Idx::Ix => {
                self.dirty |= 1 << 9;
                self.b.def_var(self.ix, v)
            }
            Idx::Iy => {
                self.dirty |= 1 << 10;
                self.b.def_var(self.iy, v)
            }
        }
    }
    fn get_rp(&mut self, p: u8, x: Idx) -> Value {
        match p {
            0 => self.bc(),
            1 => self.de(),
            2 => self.idx(x),
            _ => self.b.use_var(self.sp),
        }
    }
    fn set_rp(&mut self, p: u8, x: Idx, v: Value) {
        let v = self.andk(v, 0xFFFF);
        match p {
            0 => self.set_pair(0, 1, v),
            1 => self.set_pair(2, 3, v),
            2 => self.set_idx(x, v),
            _ => self.set_sp(v),
        }
    }

    fn get_r(&mut self, r: u8, x: Idx, mem: Option<Value>) -> Value {
        match (r, x) {
            (6, _) => self.read(mem.expect("adresse")),
            (4, Idx::Ix) | (4, Idx::Iy) => {
                let v = self.idx(x);
                self.shrk(v, 8)
            }
            (5, Idx::Ix) | (5, Idx::Iy) => {
                let v = self.idx(x);
                self.andk(v, 0xFF)
            }
            _ => self.get(r as usize),
        }
    }
    fn set_r(&mut self, r: u8, x: Idx, mem: Option<Value>, v: Value) {
        let v = self.andk(v, 0xFF);
        match (r, x) {
            (6, _) => self.write(mem.expect("adresse"), v),
            (4, Idx::Ix) | (4, Idx::Iy) => {
                let old = self.idx(x);
                let lo = self.andk(old, 0xFF);
                let hi = self.shlk(v, 8);
                let n = self.or(hi, lo);
                self.set_idx(x, n);
            }
            (5, Idx::Ix) | (5, Idx::Iy) => {
                let old = self.idx(x);
                let hi = self.andk(old, 0xFF00);
                let n = self.or(hi, v);
                self.set_idx(x, n);
            }
            _ => self.set(r as usize, v),
        }
    }

    // --- État, sorties ---

    fn load_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            if r == 6 {
                let z = self.k(0);
                self.b.def_var(self.r8[r], z);
                continue;
            }
            let v = self.b.ins().uload8(I32, fl, self.ctx, REG_OFFSET[r]);
            self.b.def_var(self.r8[r], v);
        }
        let v = self.b.ins().uload8(I32, fl, self.ctx, o::F);
        self.b.def_var(self.f, v);
        let v = self.b.ins().uload8(I32, fl, self.ctx, o::R);
        self.b.def_var(self.rr, v);
        for (var, off) in [(self.ix, o::IX), (self.iy, o::IY), (self.sp, o::SP), (self.wz, o::WZ)] {
            let v = self.b.ins().uload16(I32, fl, self.ctx, off);
            self.b.def_var(var, v);
        }
    }
    fn store_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            if r != 6 && self.dirty & (1 << r) != 0 {
                let v = self.b.use_var(self.r8[r]);
                self.b.ins().istore8(fl, v, self.ctx, REG_OFFSET[r]);
            }
        }
        for (bit, var, off) in [(8, self.f, o::F), (12, self.rr, o::R)] {
            if self.dirty & (1 << bit) != 0 {
                let v = self.b.use_var(var);
                self.b.ins().istore8(fl, v, self.ctx, off);
            }
        }
        for (bit, var, off) in [(9, self.ix, o::IX), (10, self.iy, o::IY), (11, self.sp, o::SP), (13, self.wz, o::WZ)] {
            if self.dirty & (1 << bit) != 0 {
                let v = self.b.use_var(var);
                self.b.ins().istore16(fl, v, self.ctx, off);
            }
        }
        let q = if self.flags_set { self.getf() } else { self.k(0) };
        self.b.ins().istore8(fl, q, self.ctx, o::Q);
    }
    fn exit(&mut self, pc: Value) {
        self.store_state();
        self.b.ins().istore16(MemFlagsData::trusted(), pc, self.ctx, o::PC);
        let c = self.b.use_var(self.cyc);
        self.b.ins().return_(&[c]);
    }
    fn exit_const(&mut self, pc: u16) {
        let p = self.k(pc as u32);
        self.exit(p);
    }
    fn end_instruction(&mut self, next: u16) {
        if let Some(flag) = self.write_flag.take() {
            let out = self.b.create_block();
            let cont = self.b.create_block();
            self.b.ins().brif(flag, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.exit_const(next);
            self.b.switch_to_block(cont);
        }
        if self.stretch.is_some() {
            let out = self.b.create_block();
            let cont = self.b.create_block();
            let limit = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::LIMIT);
            let c = self.b.use_var(self.cyc);
            let over = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, c, limit);
            self.b.ins().brif(over, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.exit_const(next);
            self.b.switch_to_block(cont);
        }
    }
    fn store_u8(&mut self, v: Value, off: i32) {
        self.b.ins().istore8(MemFlagsData::trusted(), v, self.ctx, off);
    }
    fn load_u8(&mut self, off: i32) -> Value {
        self.b.ins().uload8(I32, MemFlagsData::trusted(), self.ctx, off)
    }

    // --- Runtime ---

    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32);
        let call = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(call)[0]
    }
    /// Page directe de l'adresse (0 : runtime).
    fn page(&mut self, map: Value, a: Value) -> Value {
        let i = self.shrk(a, 8);
        let i = self.b.ins().uextend(I64, i);
        let i = self.b.ins().ishl_imm_u(i, 3);
        let slot = self.b.ins().iadd(map, i);
        self.b.ins().load(I64, MemFlagsData::trusted(), slot, 0)
    }
    fn note_cycles(&mut self) {
        if let Some(s) = self.stretch {
            let c = self.b.use_var(self.cyc);
            let c = self.addk(c, (s.access)(&self.ins));
            self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, o::CYCLES);
        } else if self.opts.direct {
            let c = self.b.use_var(self.cyc);
            self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, o::CYCLES);
        }
    }
    fn read(&mut self, a: Value) -> Value {
        let ctx = self.ctx;
        let s = self.sig1;
        if !self.opts.direct {
            return self.call(s, H_READ, &[ctx, a]);
        }
        let p = self.page(self.rmap, a);
        let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
        self.b.append_block_param(done, I32);
        self.b.ins().brif(p, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let off = self.andk(a, 0xFF);
        let off = self.b.ins().uextend(I64, off);
        let at = self.b.ins().iadd(p, off);
        let v = self.b.ins().uload8(I32, MemFlagsData::new().with_notrap(), at, 0);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(slow);
        self.b.set_cold_block(slow);
        self.note_cycles();
        let v = self.call(s, H_READ, &[ctx, a]);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }
    fn write(&mut self, a: Value, v: Value) {
        let ctx = self.ctx;
        let s = self.sig2;
        let flag = if self.opts.direct {
            let p = self.page(self.wmap, a);
            let [fast, slow, done] = std::array::from_fn(|_| self.b.create_block());
            self.b.append_block_param(done, I32);
            self.b.ins().brif(p, fast, &[], slow, &[]);
            self.b.switch_to_block(fast);
            let off = self.andk(a, 0xFF);
            let off = self.b.ins().uextend(I64, off);
            let at = self.b.ins().iadd(p, off);
            self.b.ins().istore8(MemFlagsData::new().with_notrap(), v, at, 0);
            let z = self.k(0);
            self.b.ins().jump(done, &[z.into()]);
            self.b.switch_to_block(slow);
            self.b.set_cold_block(slow);
            self.note_cycles();
            let flag = self.call(s, H_WRITE, &[ctx, a, v]);
            self.b.ins().jump(done, &[flag.into()]);
            self.b.switch_to_block(done);
            self.b.block_params(done)[0]
        } else {
            self.call(s, H_WRITE, &[ctx, a, v])
        };
        self.write_flag = Some(match self.write_flag {
            Some(prev) => self.b.ins().bor(prev, flag),
            None => flag,
        });
    }
    fn port_in(&mut self, p: Value) -> Value {
        let ctx = self.ctx;
        let s = self.sig1;
        self.note_cycles();
        self.call(s, H_IN, &[ctx, p])
    }
    fn port_out(&mut self, p: Value, v: Value) {
        let ctx = self.ctx;
        let s = self.sig2;
        self.note_cycles();
        let flag = self.call(s, H_OUT, &[ctx, p, v]);
        // Mode exact : une écriture de port peut arrêter le bloc (changement de banque).
        if self.opts.exact {
            self.write_flag = Some(match self.write_flag {
                Some(prev) => self.b.ins().bor(prev, flag),
                None => flag,
            });
        }
    }
    fn read16(&mut self, a: Value) -> Value {
        let lo = self.read(a);
        let a1 = self.addk(a, 1);
        let a1 = self.andk(a1, 0xFFFF);
        let hi = self.read(a1);
        let hi = self.shlk(hi, 8);
        self.or(hi, lo)
    }
    fn write16(&mut self, a: Value, v: Value) {
        let lo = self.andk(v, 0xFF);
        self.write(a, lo);
        let a1 = self.addk(a, 1);
        let a1 = self.andk(a1, 0xFFFF);
        let hi = self.shrk(v, 8);
        let hi = self.andk(hi, 0xFF);
        self.write(a1, hi);
    }
    fn push(&mut self, v: Value) {
        let sp = self.b.use_var(self.sp);
        let sp = self.addk(sp, 0xFFFF_FFFE);
        let sp = self.andk(sp, 0xFFFF);
        self.set_sp(sp);
        self.write16(sp, v);
    }
    fn pop(&mut self) -> Value {
        let sp = self.b.use_var(self.sp);
        let v = self.read16(sp);
        let n = self.addk(sp, 2);
        let n = self.andk(n, 0xFFFF);
        self.set_sp(n);
        v
    }
    fn mem_addr(&mut self, x: Idx) -> Value {
        match x {
            Idx::Hl => self.hl(),
            _ => {
                let d = self.disp();
                let base = self.idx(x);
                let a = self.b.ins().iadd(base, d);
                let a = self.andk(a, 0xFFFF);
                self.set_wz(a);
                a
            }
        }
    }

    // --- Drapeaux ---

    fn szp(&mut self, v: Value) -> Value {
        let base = self.andk(v, SF | YF | XF);
        let z = self.cmpk(IntCC::Equal, v, 0);
        let z = self.flag_if(z, ZF);
        let pc = self.b.ins().popcnt(v);
        let odd = self.andk(pc, 1);
        let even = self.cmpk(IntCC::Equal, odd, 0);
        let p = self.flag_if(even, PF);
        let t = self.or(base, z);
        self.or(t, p)
    }
    fn cond(&mut self, c: u8) -> Value {
        let f = self.getf();
        let (bit, want_set) = match c {
            0 => (ZF, false),
            1 => (ZF, true),
            2 => (CF, false),
            3 => (CF, true),
            4 => (PF, false),
            5 => (PF, true),
            6 => (SF, false),
            _ => (SF, true),
        };
        let t = self.andk(f, bit);
        self.cmpk(if want_set { IntCC::NotEqual } else { IntCC::Equal }, t, 0)
    }

    fn alu(&mut self, op: u8, v: Value) {
        let a = self.get(7);
        match op {
            0 | 1 => {
                let c = if op == 1 {
                    let f = self.getf();
                    self.andk(f, CF)
                } else {
                    self.k(0)
                };
                let r = self.b.ins().iadd(a, v);
                let r = self.b.ins().iadd(r, c);
                let r8 = self.andk(r, 0xFF);
                let base = self.andk(r8, SF | YF | XF);
                let z = self.cmpk(IntCC::Equal, r8, 0);
                let z = self.flag_if(z, ZF);
                let al = self.andk(a, 0xF);
                let vl = self.andk(v, 0xF);
                let hs = self.b.ins().iadd(al, vl);
                let hs = self.b.ins().iadd(hs, c);
                let h = self.cmpk(IntCC::UnsignedGreaterThan, hs, 0xF);
                let h = self.flag_if(h, HF);
                let av = self.xor(a, v);
                let nav = self.b.ins().bnot(av);
                let ar = self.xor(a, r8);
                let ov = self.b.ins().band(nav, ar);
                let ov = self.andk(ov, 0x80);
                let p = self.cmpk(IntCC::NotEqual, ov, 0);
                let p = self.flag_if(p, PF);
                let cy = self.cmpk(IntCC::UnsignedGreaterThan, r, 0xFF);
                let t = self.or(base, z);
                let t = self.or(t, h);
                let t = self.or(t, p);
                let nf = self.or(t, cy);
                self.setf(nf);
                self.set(7, r8);
            }
            2 | 3 | 7 => {
                let c = if op == 3 {
                    let f = self.getf();
                    self.andk(f, CF)
                } else {
                    self.k(0)
                };
                let r = self.b.ins().isub(a, v);
                let r = self.b.ins().isub(r, c);
                let r8 = self.andk(r, 0xFF);
                let s = self.andk(r8, SF);
                let xy = if op == 7 { self.andk(v, YF | XF) } else { self.andk(r8, YF | XF) };
                let z = self.cmpk(IntCC::Equal, r8, 0);
                let z = self.flag_if(z, ZF);
                let al = self.andk(a, 0xF);
                let vl = self.andk(v, 0xF);
                let vc = self.b.ins().iadd(vl, c);
                let hl = self.b.ins().icmp(IntCC::UnsignedLessThan, al, vc);
                let h = self.b01(hl);
                let h = self.flag_if(h, HF);
                let av = self.xor(a, v);
                let ar = self.xor(a, r8);
                let ov = self.b.ins().band(av, ar);
                let ov = self.andk(ov, 0x80);
                let p = self.cmpk(IntCC::NotEqual, ov, 0);
                let p = self.flag_if(p, PF);
                let cy = self.cmpk(IntCC::UnsignedGreaterThan, r, 0xFF);
                let n = self.k(NF);
                let t = self.or(s, xy);
                let t = self.or(t, z);
                let t = self.or(t, h);
                let t = self.or(t, p);
                let t = self.or(t, n);
                let nf = self.or(t, cy);
                self.setf(nf);
                if op != 7 {
                    self.set(7, r8);
                }
            }
            4 => {
                let r = self.b.ins().band(a, v);
                self.set(7, r);
                let f = self.szp(r);
                let h = self.k(HF);
                let f = self.or(f, h);
                self.setf(f);
            }
            5 => {
                let r = self.xor(a, v);
                self.set(7, r);
                let f = self.szp(r);
                self.setf(f);
            }
            _ => {
                let r = self.or(a, v);
                self.set(7, r);
                let f = self.szp(r);
                self.setf(f);
            }
        }
    }
    fn inc8(&mut self, v: Value) -> Value {
        let r = self.addk(v, 1);
        let r = self.andk(r, 0xFF);
        let f = self.getf();
        let c = self.andk(f, CF);
        let base = self.andk(r, SF | YF | XF);
        let z = self.cmpk(IntCC::Equal, r, 0);
        let z = self.flag_if(z, ZF);
        let lo = self.andk(v, 0xF);
        let h = self.cmpk(IntCC::Equal, lo, 0xF);
        let h = self.flag_if(h, HF);
        let p = self.cmpk(IntCC::Equal, v, 0x7F);
        let p = self.flag_if(p, PF);
        let t = self.or(c, base);
        let t = self.or(t, z);
        let t = self.or(t, h);
        let nf = self.or(t, p);
        self.setf(nf);
        r
    }
    fn dec8(&mut self, v: Value) -> Value {
        let r = self.addk(v, 0xFFFF_FFFF);
        let r = self.andk(r, 0xFF);
        let f = self.getf();
        let c = self.andk(f, CF);
        let base = self.andk(r, SF | YF | XF);
        let z = self.cmpk(IntCC::Equal, r, 0);
        let z = self.flag_if(z, ZF);
        let lo = self.andk(v, 0xF);
        let h = self.cmpk(IntCC::Equal, lo, 0);
        let h = self.flag_if(h, HF);
        let p = self.cmpk(IntCC::Equal, v, 0x80);
        let p = self.flag_if(p, PF);
        let n = self.k(NF);
        let t = self.or(c, base);
        let t = self.or(t, z);
        let t = self.or(t, h);
        let t = self.or(t, p);
        let nf = self.or(t, n);
        self.setf(nf);
        r
    }
    fn add16(&mut self, a: Value, b: Value) -> Value {
        let r = self.b.ins().iadd(a, b);
        let f = self.getf();
        let keep = self.andk(f, SF | ZF | PF);
        let hi = self.shrk(r, 8);
        let xy = self.andk(hi, YF | XF);
        let al = self.andk(a, 0xFFF);
        let bl = self.andk(b, 0xFFF);
        let hs = self.b.ins().iadd(al, bl);
        let h = self.cmpk(IntCC::UnsignedGreaterThan, hs, 0xFFF);
        let h = self.flag_if(h, HF);
        let c = self.cmpk(IntCC::UnsignedGreaterThan, r, 0xFFFF);
        let t = self.or(keep, xy);
        let t = self.or(t, h);
        let nf = self.or(t, c);
        self.setf(nf);
        self.andk(r, 0xFFFF)
    }
    fn adc_sbc16(&mut self, a: Value, b: Value, sub: bool) -> Value {
        let f = self.getf();
        let c = self.andk(f, CF);
        let r = if sub {
            let t = self.b.ins().isub(a, b);
            self.b.ins().isub(t, c)
        } else {
            let t = self.b.ins().iadd(a, b);
            self.b.ins().iadd(t, c)
        };
        let r16 = self.andk(r, 0xFFFF);
        let hi = self.shrk(r16, 8);
        let sxy = self.andk(hi, SF | YF | XF);
        let z = self.cmpk(IntCC::Equal, r16, 0);
        let z = self.flag_if(z, ZF);
        let al = self.andk(a, 0xFFF);
        let bl = self.andk(b, 0xFFF);
        let h = if sub {
            let bc = self.b.ins().iadd(bl, c);
            let t = self.b.ins().icmp(IntCC::UnsignedLessThan, al, bc);
            self.b01(t)
        } else {
            let s = self.b.ins().iadd(al, bl);
            let s = self.b.ins().iadd(s, c);
            self.cmpk(IntCC::UnsignedGreaterThan, s, 0xFFF)
        };
        let h = self.flag_if(h, HF);
        let ab = self.xor(a, b);
        let ar = self.xor(a, r16);
        let ov = if sub {
            self.b.ins().band(ab, ar)
        } else {
            let nab = self.b.ins().bnot(ab);
            self.b.ins().band(nab, ar)
        };
        let ov = self.andk(ov, 0x8000);
        let p = self.cmpk(IntCC::NotEqual, ov, 0);
        let p = self.flag_if(p, PF);
        let cy = self.cmpk(IntCC::UnsignedGreaterThan, r, 0xFFFF);
        let t = self.or(sxy, z);
        let t = self.or(t, h);
        let t = self.or(t, p);
        let mut nf = self.or(t, cy);
        if sub {
            let n = self.k(NF);
            nf = self.or(nf, n);
        }
        self.setf(nf);
        r16
    }
    fn rot(&mut self, op: u8, v: Value) -> Value {
        let f = self.getf();
        let c = self.andk(f, CF);
        let v7 = self.shrk(v, 7);
        let v0 = self.andk(v, 1);
        let shl = self.shlk(v, 1);
        let shr = self.shrk(v, 1);
        let (r, co) = match op {
            0 => (self.or(shl, v7), v7),
            1 => {
                let t = self.shlk(v0, 7);
                (self.or(shr, t), v0)
            }
            2 => (self.or(shl, c), v7),
            3 => {
                let t = self.shlk(c, 7);
                (self.or(shr, t), v0)
            }
            4 => (shl, v7),
            5 => {
                let t = self.andk(v, 0x80);
                (self.or(shr, t), v0)
            }
            6 => {
                let one = self.k(1);
                (self.or(shl, one), v7)
            }
            _ => (shr, v0),
        };
        let r = self.andk(r, 0xFF);
        let f = self.szp(r);
        let nf = self.or(f, co);
        self.setf(nf);
        r
    }
    /// Bits 3 et 5 de SCF et CCF : A, et F si l'instruction précédente n'y a pas touché.
    fn scf_xy(&mut self) -> Value {
        let f = self.getf();
        let a = self.get(7);
        let t = match self.q {
            Some(q) => self.xor(q, f),
            None => f,
        };
        let t = self.or(t, a);
        self.andk(t, YF | XF)
    }
    fn r_inc(&mut self) {
        let r = self.b.use_var(self.rr);
        let hi = self.andk(r, 0x80);
        let n = self.addk(r, 1);
        let n = self.andk(n, 0x7F);
        let v = self.or(hi, n);
        self.set_rr(v);
    }

    // --- Instructions ---

    /// Une instruction ; faux si elle termine le bloc.
    fn step(&mut self) -> bool {
        self.r_inc();
        let op = self.fetch();
        if self.opts.exact && matches!(op, 0xCB | 0xDD | 0xFD | 0xED) {
            self.r_inc();
        }
        match op {
            0xCB => self.cb(Idx::Hl, None),
            0xDD => self.indexed(Idx::Ix),
            0xFD => self.indexed(Idx::Iy),
            0xED => self.ed(),
            _ => self.main(op, Idx::Hl),
        }
    }

    fn indexed(&mut self, x: Idx) -> bool {
        self.q = None;
        let op = self.fetch();
        match op {
            0xCB => {
                let d = self.disp();
                let base = self.idx(x);
                let m = self.b.ins().iadd(base, d);
                let m = self.andk(m, 0xFFFF);
                self.set_wz(m);
                self.cyc_pre(8);
                self.cb(x, Some(m))
            }
            0xDD | 0xFD | 0xED => {
                if self.opts.exact {
                    self.r_inc();
                    self.cyc_pre(4);
                }
                match op {
                    0xDD => self.indexed(Idx::Ix),
                    0xFD => self.indexed(Idx::Iy),
                    _ => self.ed(),
                }
            }
            _ => {
                self.cyc_pre(4);
                // Opérande (IX+d) : lecture du déplacement et calcul de l'adresse.
                let more = match op {
                    0x36 => 5,
                    0x34 | 0x35 => 8,
                    0x76 => 0,
                    0x40..=0xBF if op & 7 == 6 || op & 0xF8 == 0x70 => 8,
                    _ => 0,
                };
                if self.opts.exact {
                    self.cyc_pre(more);
                }
                self.main(op, x)
            }
        }
    }

    fn main(&mut self, op: u8, x: Idx) -> bool {
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;
        match op >> 6 {
            1 => {
                if op == 0x76 {
                    let one = self.k(1);
                    self.store_u8(one, o::HALTED);
                    self.cyc_add(4);
                    let pc = self.pc;
                    self.exit_const(pc);
                    return false;
                }
                if z == 6 {
                    let m = self.mem_addr(x);
                    let v = self.read(m);
                    self.set_r(y, Idx::Hl, Some(m), v);
                    self.cyc_add(7);
                } else if y == 6 {
                    let m = self.mem_addr(x);
                    let v = self.get_r(z, Idx::Hl, Some(m));
                    self.write(m, v);
                    self.cyc_add(7);
                } else {
                    let v = self.get_r(z, x, None);
                    self.set_r(y, x, None, v);
                    self.cyc_add(4);
                }
                return true;
            }
            2 => {
                let m = if z == 6 { Some(self.mem_addr(x)) } else { None };
                let v = self.get_r(z, x, m);
                self.alu(y, v);
                self.cyc_add(if z == 6 { 7 } else { 4 });
                return true;
            }
            _ => {}
        }
        let c = match op {
            0x00 => 4,
            0x08 => {
                let (a, f) = (self.get(7), self.getf());
                let a2 = self.load_u8(o::ALT);
                let f2 = self.load_u8(o::ALT + 1);
                self.store_u8(a, o::ALT);
                self.store_u8(f, o::ALT + 1);
                self.set(7, a2);
                self.setf_quiet(f2);
                4
            }
            0x10 => {
                let d = self.fetch() as i8 as i32 as u32;
                let next = self.pc;
                let target = (next as u32).wrapping_add(d) as u16;
                let b = self.get(0);
                let b = self.addk(b, 0xFFFF_FFFF);
                let b = self.andk(b, 0xFF);
                self.set(0, b);
                return self.branch(b, 13, target, 8, next, true);
            }
            0x18 => {
                let d = self.fetch() as i8 as i32 as u32;
                let target = (self.pc as u32).wrapping_add(d) as u16;
                let t = self.k(target as u32);
                self.set_wz(t);
                self.cyc_add(12);
                self.exit_const(target);
                return false;
            }
            0x20 | 0x28 | 0x30 | 0x38 => {
                let d = self.fetch() as i8 as i32 as u32;
                let next = self.pc;
                let target = (next as u32).wrapping_add(d) as u16;
                let t = self.cond(y - 4);
                return self.branch(t, 12, target, 7, next, true);
            }
            _ if z == 1 && q == 0 && op < 0x40 => {
                let v = self.imm16();
                self.set_rp(p, x, v);
                10
            }
            _ if z == 1 && q == 1 && op < 0x40 => {
                let a = self.idx(x);
                let b = self.get_rp(p, x);
                self.set_wz1(a);
                let r = self.add16(a, b);
                self.set_idx(x, r);
                11
            }
            0x02 | 0x12 => {
                let a = if op == 0x02 { self.bc() } else { self.de() };
                let v = self.get(7);
                self.write(a, v);
                self.set_wz_a(a);
                7
            }
            0x0A | 0x1A => {
                let a = if op == 0x0A { self.bc() } else { self.de() };
                let v = self.read(a);
                self.set(7, v);
                self.set_wz1(a);
                7
            }
            0x22 => {
                let a = self.imm16();
                let v = self.idx(x);
                self.write16(a, v);
                self.set_wz1(a);
                16
            }
            0x2A => {
                let a = self.imm16();
                let v = self.read16(a);
                self.set_idx(x, v);
                self.set_wz1(a);
                16
            }
            0x32 => {
                let a = self.imm16();
                let v = self.get(7);
                self.write(a, v);
                self.set_wz_a(a);
                13
            }
            0x3A => {
                let a = self.imm16();
                let v = self.read(a);
                self.set(7, v);
                self.set_wz1(a);
                13
            }
            _ if z == 3 && op < 0x40 => {
                let v = self.get_rp(p, x);
                let n = if q == 0 { self.addk(v, 1) } else { self.addk(v, 0xFFFF_FFFF) };
                self.set_rp(p, x, n);
                6
            }
            _ if (z == 4 || z == 5) && op < 0x40 => {
                let m = if y == 6 { Some(self.mem_addr(x)) } else { None };
                let v = self.get_r(y, x, m);
                let r = if z == 4 { self.inc8(v) } else { self.dec8(v) };
                self.set_r(y, x, m, r);
                if y == 6 {
                    11
                } else {
                    4
                }
            }
            _ if z == 6 && op < 0x40 => {
                let m = if y == 6 { Some(self.mem_addr(x)) } else { None };
                let v = self.imm8();
                self.set_r(y, x, m, v);
                if y == 6 {
                    10
                } else {
                    7
                }
            }
            0x07 | 0x0F | 0x17 | 0x1F => {
                let f = self.getf();
                let flags = self.andk(f, SF | ZF | PF);
                let a = self.get(7);
                let r = self.rot(y, a);
                self.set(7, r);
                let nf = self.getf();
                let c = self.andk(nf, CF);
                let xy = self.andk(r, YF | XF);
                let t = self.or(flags, c);
                let t = self.or(t, xy);
                self.setf(t);
                4
            }
            0x27 => {
                let a = self.get(7);
                let f = self.getf();
                let s = self.sig_daa;
                let r = self.call(s, H_DAA, &[a, f]);
                let na = self.andk(r, 0xFF);
                let nf = self.shrk(r, 8);
                self.set(7, na);
                self.setf(nf);
                4
            }
            0x2F => {
                let a = self.get(7);
                let na = self.b.ins().bnot(a);
                let na = self.andk(na, 0xFF);
                self.set(7, na);
                let f = self.getf();
                let keep = self.andk(f, SF | ZF | PF | CF);
                let hn = self.k(HF | NF);
                let xy = self.andk(na, YF | XF);
                let t = self.or(keep, hn);
                let t = self.or(t, xy);
                self.setf(t);
                4
            }
            0x37 => {
                let f = self.getf();
                let keep = self.andk(f, SF | ZF | PF);
                let xy = self.scf_xy();
                let c = self.k(CF);
                let t = self.or(keep, c);
                let t = self.or(t, xy);
                self.setf(t);
                4
            }
            0x3F => {
                let f = self.getf();
                let c = self.andk(f, CF);
                let keep = self.andk(f, SF | ZF | PF);
                let xy = self.scf_xy();
                // C mis : H, C effacé ; C effacé : C mis.
                let had = self.cmpk(IntCC::NotEqual, c, 0);
                let hf = self.k(HF);
                let cf = self.k(CF);
                let nb = self.b.ins().select(had, hf, cf);
                let t = self.or(keep, xy);
                let t = self.or(t, nb);
                self.setf(t);
                4
            }
            _ if op >> 6 == 3 && z == 0 => {
                let t = self.cond(y);
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                let (dirty, cyc) = (self.dirty, self.b.use_var(self.cyc));
                let pc = self.pop();
                self.set_wz(pc);
                self.cyc_add(11);
                self.exit(pc);
                self.dirty = dirty;
                self.b.switch_to_block(no);
                self.b.def_var(self.cyc, cyc);
                self.cyc_add(5);
                // Écritures de la pile : aucune sur ce chemin.
                self.write_flag = None;
                if self.opts.exact {
                    return true;
                }
                let next = self.pc;
                self.exit_const(next);
                return false;
            }
            _ if op >> 6 == 3 && z == 1 && q == 0 => {
                let v = self.pop();
                match p {
                    0 => self.set_rp(0, x, v),
                    1 => self.set_rp(1, x, v),
                    2 => self.set_idx(x, v),
                    _ => {
                        let a = self.shrk(v, 8);
                        let f = self.andk(v, 0xFF);
                        self.set(7, a);
                        self.setf_quiet(f);
                    }
                }
                10
            }
            0xC9 => {
                let pc = self.pop();
                self.set_wz(pc);
                self.cyc_add(10);
                self.exit(pc);
                return false;
            }
            0xD9 => {
                for (i, r) in [0usize, 1, 2, 3, 4, 5].into_iter().enumerate() {
                    let cur = self.get(r);
                    let alt = self.load_u8(o::ALT + 2 + i as i32);
                    self.store_u8(cur, o::ALT + 2 + i as i32);
                    self.set(r, alt);
                }
                4
            }
            0xE9 => {
                let t = self.idx(x);
                self.cyc_add(4);
                self.exit(t);
                return false;
            }
            0xF9 => {
                let v = self.idx(x);
                self.set_sp(v);
                6
            }
            _ if op >> 6 == 3 && z == 2 => {
                let a = self.fetch16();
                let next = self.pc;
                let t = self.cond(y);
                let w = self.k(a as u32);
                self.set_wz(w);
                return self.branch(t, 10, a, 10, next, false);
            }
            0xC3 if self.is_dynamic(2) => {
                let t = self.imm16();
                self.set_wz(t);
                self.cyc_add(10);
                self.exit(t);
                return false;
            }
            0xCD if self.is_dynamic(2) => {
                let t = self.imm16();
                let n = self.k(self.pc as u32);
                self.push(n);
                self.set_wz(t);
                self.cyc_add(17);
                self.exit(t);
                return false;
            }
            0xC3 => {
                let a = self.fetch16();
                let w = self.k(a as u32);
                self.set_wz(w);
                self.cyc_add(10);
                self.exit_const(a);
                return false;
            }
            0xD3 | 0xDB => {
                let nk = self.imm8();
                let a = self.get(7);
                let hi = self.shlk(a, 8);
                let port = self.or(nk, hi);
                if op == 0xD3 {
                    self.port_out(port, a);
                    self.set_wz_a(nk);
                } else {
                    let v = self.port_in(port);
                    let v = self.andk(v, 0xFF);
                    self.set_wz1(port);
                    self.set(7, v);
                }
                11
            }
            0xE3 => {
                let sp = self.b.use_var(self.sp);
                let v = self.read16(sp);
                let cur = self.idx(x);
                self.write16(sp, cur);
                self.set_idx(x, v);
                self.set_wz(v);
                19
            }
            0xEB => {
                let (de, hl) = (self.de(), self.hl());
                self.set_pair(2, 3, hl);
                self.set_pair(4, 5, de);
                4
            }
            0xF3 => {
                let zero = self.k(0);
                self.store_u8(zero, o::IFF1);
                self.store_u8(zero, o::IFF2);
                4
            }
            0xFB => {
                let one = self.k(1);
                self.store_u8(one, o::IFF1);
                self.store_u8(one, o::IFF2);
                self.store_u8(one, o::EI_DELAY);
                self.cyc_add(4);
                let next = self.pc;
                self.exit_const(next);
                return false;
            }
            _ if op >> 6 == 3 && z == 4 => {
                let a = self.fetch16();
                let next = self.pc;
                let t = self.cond(y);
                let w = self.k(a as u32);
                self.set_wz(w);
                let (dirty, cyc) = (self.dirty, self.b.use_var(self.cyc));
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                let n = self.k(next as u32);
                self.push(n);
                self.cyc_add(17);
                self.exit_const(a);
                self.dirty = dirty;
                self.write_flag = None;
                self.b.switch_to_block(no);
                self.b.def_var(self.cyc, cyc);
                self.cyc_add(10);
                if self.opts.exact {
                    return true;
                }
                self.exit_const(next);
                return false;
            }
            _ if op >> 6 == 3 && z == 5 && q == 0 => {
                let v = match p {
                    0 => self.bc(),
                    1 => self.de(),
                    2 => self.idx(x),
                    _ => {
                        let a = self.get(7);
                        let a = self.shlk(a, 8);
                        let f = self.getf();
                        self.or(a, f)
                    }
                };
                self.push(v);
                11
            }
            0xCD => {
                let a = self.fetch16();
                let next = self.pc;
                let n = self.k(next as u32);
                self.push(n);
                let w = self.k(a as u32);
                self.set_wz(w);
                self.cyc_add(17);
                self.exit_const(a);
                return false;
            }
            _ if op >> 6 == 3 && z == 6 => {
                let v = self.imm8();
                self.alu(y, v);
                7
            }
            _ if op >> 6 == 3 && z == 7 => {
                let next = self.pc;
                let n = self.k(next as u32);
                self.push(n);
                let w = self.k(y as u32 * 8);
                self.set_wz(w);
                self.cyc_add(11);
                self.exit_const(y as u16 * 8);
                return false;
            }
            _ => 4,
        };
        self.cyc_add(c);
        true
    }

    /// Branchement conditionnel : `t` non nul → `target` (`yes` cycles) ; sinon le bloc s'arrête en `next`
    /// ou, en mode exact, continue.
    fn branch(&mut self, t: Value, yes_cycles: u32, target: u16, no_cycles: u32, next: u16, wz: bool) -> bool {
        let yes = self.b.create_block();
        let no = self.b.create_block();
        let (dirty, cyc) = (self.dirty, self.b.use_var(self.cyc));
        self.b.ins().brif(t, yes, &[], no, &[]);
        self.b.switch_to_block(yes);
        if wz {
            let w = self.k(target as u32);
            self.set_wz(w);
        }
        self.cyc_add(yes_cycles);
        self.exit_const(target);
        self.dirty = dirty;
        self.b.switch_to_block(no);
        self.b.def_var(self.cyc, cyc);
        self.cyc_add(no_cycles);
        if self.opts.exact {
            return true;
        }
        self.exit_const(next);
        false
    }

    fn cb(&mut self, x: Idx, base: Option<Value>) -> bool {
        let op = self.fetch();
        let y = (op >> 3) & 7;
        let z = op & 7;
        let indexed = x != Idx::Hl;
        let m = if indexed { base.unwrap() } else { self.hl() };
        let v = if indexed { self.read(m) } else { self.get_r(z, Idx::Hl, Some(m)) };
        let r = match op >> 6 {
            0 => self.rot(y, v),
            1 => {
                let bit = self.andk(v, 1 << y);
                let zero = self.cmpk(IntCC::Equal, bit, 0);
                let f = self.getf();
                let c = self.andk(f, CF);
                let h = self.k(HF);
                let zp = self.flag_if(zero, ZF);
                let pp = self.flag_if(zero, PF);
                // Bits 3 et 5 : ceux de WZ pour un opérande en mémoire.
                let xy = if z == 6 || indexed {
                    let w = self.b.use_var(self.wz);
                    self.shrk(w, 8)
                } else {
                    v
                };
                let xy = self.andk(xy, YF | XF);
                let mut t = self.or(c, h);
                t = self.or(t, zp);
                t = self.or(t, pp);
                t = self.or(t, xy);
                if y == 7 {
                    let set = self.cmpk(IntCC::Equal, zero, 0);
                    let s = self.flag_if(set, SF);
                    t = self.or(t, s);
                }
                self.setf(t);
                self.cyc_add(if z == 6 || indexed { 12 } else { 8 });
                return true;
            }
            2 => self.andk(v, !(1u32 << y) & 0xFF),
            _ => {
                let bit = self.k(1 << y);
                self.or(v, bit)
            }
        };
        if indexed {
            self.write(m, r);
            if z != 6 {
                self.set_r(z, Idx::Hl, None, r);
            }
        } else {
            self.set_r(z, Idx::Hl, Some(m), r);
        }
        self.cyc_add(if z == 6 || indexed { 15 } else { 8 });
        true
    }

    fn ed(&mut self) -> bool {
        // Adresse de ED (une répétition y revient).
        let start = self.pc.wrapping_sub(1);
        let op = self.fetch();
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;
        let c = match op {
            0x40..=0x7F => match z {
                0 => {
                    let bc = self.bc();
                    let v = self.port_in(bc);
                    let v = self.andk(v, 0xFF);
                    self.set_wz1(bc);
                    if y != 6 {
                        self.set_r(y, Idx::Hl, None, v);
                    }
                    let f = self.getf();
                    let c = self.andk(f, CF);
                    let s = self.szp(v);
                    let nf = self.or(c, s);
                    self.setf(nf);
                    12
                }
                1 => {
                    let v = if y == 6 { self.k(0) } else { self.get_r(y, Idx::Hl, None) };
                    let bc = self.bc();
                    self.port_out(bc, v);
                    self.set_wz1(bc);
                    12
                }
                2 => {
                    let a = self.hl();
                    let b = self.get_rp(p, Idx::Hl);
                    self.set_wz1(a);
                    let r = self.adc_sbc16(a, b, q == 0);
                    self.set_pair(4, 5, r);
                    15
                }
                3 => {
                    let a = self.imm16();
                    if q == 0 {
                        let v = self.get_rp(p, Idx::Hl);
                        self.write16(a, v);
                    } else {
                        let v = self.read16(a);
                        self.set_rp(p, Idx::Hl, v);
                    }
                    self.set_wz1(a);
                    20
                }
                4 => {
                    let a = self.get(7);
                    let zero = self.k(0);
                    self.set(7, zero);
                    self.alu(2, a);
                    8
                }
                5 => {
                    let pc = self.pop();
                    self.set_wz(pc);
                    let iff2 = self.load_u8(o::IFF2);
                    self.store_u8(iff2, o::IFF1);
                    self.cyc_add(14);
                    self.exit(pc);
                    return false;
                }
                6 => {
                    let im = match y & 3 {
                        2 => 1,
                        3 => 2,
                        _ => 0,
                    };
                    let v = self.k(im);
                    self.store_u8(v, o::IM);
                    8
                }
                _ => {
                    match y {
                        0 => {
                            let a = self.get(7);
                            self.store_u8(a, o::I);
                        }
                        1 => {
                            let a = self.get(7);
                            self.set_rr(a);
                        }
                        2 | 3 => {
                            let v = if y == 2 { self.load_u8(o::I) } else { self.b.use_var(self.rr) };
                            self.set(7, v);
                            let f = self.getf();
                            let c = self.andk(f, CF);
                            let s = self.szp(v);
                            let s = self.andk(s, !PF & 0xFF);
                            let iff2 = self.load_u8(o::IFF2);
                            let pv = self.flag_if(iff2, PF);
                            let t = self.or(c, s);
                            let t = self.or(t, pv);
                            self.setf(t);
                        }
                        4 | 5 => {
                            let hl = self.hl();
                            let m = self.read(hl);
                            let a = self.get(7);
                            let ahi = self.andk(a, 0xF0);
                            let (na, nm) = if y == 4 {
                                let ml = self.andk(m, 0x0F);
                                let na = self.or(ahi, ml);
                                let al = self.shlk(a, 4);
                                let mh = self.shrk(m, 4);
                                let nm = self.or(al, mh);
                                (na, nm)
                            } else {
                                let mh = self.shrk(m, 4);
                                let na = self.or(ahi, mh);
                                let ms = self.shlk(m, 4);
                                let alo = self.andk(a, 0x0F);
                                let nm = self.or(ms, alo);
                                (na, nm)
                            };
                            let nm = self.andk(nm, 0xFF);
                            self.set(7, na);
                            self.set_wz1(hl);
                            self.write(hl, nm);
                            let f = self.getf();
                            let c = self.andk(f, CF);
                            let s = self.szp(na);
                            let t = self.or(c, s);
                            self.setf(t);
                        }
                        _ => {}
                    }
                    self.not_exact(9, if y < 4 { 9 } else if y < 6 { 18 } else { 8 })
                }
            },
            0xA0..=0xBB if z <= 3 && y >= 4 => {
                return self.block_op(y, z, start);
            }
            _ => 8,
        };
        self.cyc_add(c);
        true
    }

    /// LDI, CPI, INI, OUTI et leurs variantes (D, IR, DR).
    fn block_op(&mut self, y: u8, z: u8, start: u16) -> bool {
        let inc = y & 1 == 0;
        let repeat = y >= 6;
        let stepv = |e: &mut Self, v: Value| {
            let n = if inc { e.addk(v, 1) } else { e.addk(v, 0xFFFF_FFFF) };
            e.andk(n, 0xFFFF)
        };
        let (again, value) = match z {
            0 => {
                let hl = self.hl();
                let v = self.read(hl);
                let de = self.de();
                self.write(de, v);
                let nhl = stepv(self, hl);
                let nde = stepv(self, de);
                self.set_pair(4, 5, nhl);
                self.set_pair(2, 3, nde);
                let bc = self.bc();
                let bc = self.addk(bc, 0xFFFF_FFFF);
                let bc = self.andk(bc, 0xFFFF);
                self.set_pair(0, 1, bc);
                let f = self.getf();
                let keep = self.andk(f, SF | ZF | CF);
                let a = self.get(7);
                let n = self.b.ins().iadd(a, v);
                let xy = self.block_xy(n);
                let nz = self.cmpk(IntCC::NotEqual, bc, 0);
                let pv = self.flag_if(nz, PF);
                let t = self.or(keep, pv);
                let t = self.or(t, xy);
                self.setf(t);
                (nz, v)
            }
            1 => {
                let hl = self.hl();
                let v = self.read(hl);
                let a = self.get(7);
                let r = self.b.ins().isub(a, v);
                let r = self.andk(r, 0xFF);
                let nhl = stepv(self, hl);
                self.set_pair(4, 5, nhl);
                let bc = self.bc();
                let bc = self.addk(bc, 0xFFFF_FFFF);
                let bc = self.andk(bc, 0xFFFF);
                self.set_pair(0, 1, bc);
                let w = self.b.use_var(self.wz);
                let w = stepv(self, w);
                self.set_wz(w);
                let f = self.getf();
                let c = self.andk(f, CF);
                let n = self.k(NF);
                let s = self.andk(r, SF);
                let zr = self.cmpk(IntCC::Equal, r, 0);
                let zf = self.flag_if(zr, ZF);
                let al = self.andk(a, 0xF);
                let vl = self.andk(v, 0xF);
                let hl_ = self.b.ins().icmp(IntCC::UnsignedLessThan, al, vl);
                let h01 = self.b01(hl_);
                let h = self.flag_if(h01, HF);
                let m = self.b.ins().isub(r, h01);
                let xy = self.block_xy(m);
                let nz = self.cmpk(IntCC::NotEqual, bc, 0);
                let pv = self.flag_if(nz, PF);
                let mut t = self.or(c, n);
                for x in [s, zf, h, pv, xy] {
                    t = self.or(t, x);
                }
                self.setf(t);
                let rnz = self.cmpk(IntCC::NotEqual, r, 0);
                (self.b.ins().band(nz, rnz), v)
            }
            2 => {
                let bc = self.bc();
                let v = self.port_in(bc);
                let v = self.andk(v, 0xFF);
                let w = stepv(self, bc);
                self.set_wz(w);
                let hl = self.hl();
                self.write(hl, v);
                let nhl = stepv(self, hl);
                self.set_pair(4, 5, nhl);
                let b = self.get(0);
                let b = self.addk(b, 0xFFFF_FFFF);
                let b = self.andk(b, 0xFF);
                self.set(0, b);
                let c = self.get(1);
                let c = if inc { self.addk(c, 1) } else { self.addk(c, 0xFFFF_FFFF) };
                let c = self.andk(c, 0xFF);
                let t = self.b.ins().iadd(v, c);
                self.block_io_flags(v, t, b);
                (self.cmpk(IntCC::NotEqual, b, 0), v)
            }
            _ => {
                let hl = self.hl();
                let v = self.read(hl);
                let b = self.get(0);
                let b = self.addk(b, 0xFFFF_FFFF);
                let b = self.andk(b, 0xFF);
                self.set(0, b);
                let bc = self.bc();
                let w = stepv(self, bc);
                self.set_wz(w);
                self.port_out(bc, v);
                let nhl = stepv(self, hl);
                self.set_pair(4, 5, nhl);
                let l = self.get(5);
                let t = self.b.ins().iadd(v, l);
                self.block_io_flags(v, t, b);
                (self.cmpk(IntCC::NotEqual, b, 0), v)
            }
        };
        if !repeat {
            self.cyc_add(16);
            return true;
        }
        let lp = self.b.create_block();
        let done = self.b.create_block();
        let (dirty, cyc, f) = (self.dirty, self.b.use_var(self.cyc), self.getf());
        self.b.ins().brif(again, lp, &[], done, &[]);
        self.b.switch_to_block(lp);
        // Recommencée : bits 3 et 5 pris dans PC (parité et H retouchés pour les entrées-sorties).
        let keep = self.andk(f, !(YF | XF) & 0xFF);
        let xy = self.k((start >> 8) as u32 & (YF | XF));
        let mut nf = self.or(keep, xy);
        if z >= 2 {
            nf = self.block_io_again(nf, value);
        }
        self.setf(nf);
        let w = self.k(start.wrapping_add(1) as u32);
        self.set_wz(w);
        self.cyc_add(21);
        self.exit_const(start);
        self.dirty = dirty;
        self.b.switch_to_block(done);
        self.b.def_var(self.cyc, cyc);
        self.cyc_add(16);
        true
    }

    /// Bits 3 et 5 de LDI et CPI : bits 3 et 1 de la somme interne.
    fn block_xy(&mut self, n: Value) -> Value {
        let x = self.andk(n, XF);
        let y = self.shlk(n, 4);
        let y = self.andk(y, YF);
        self.or(x, y)
    }
    /// PF si `v` a un nombre pair de bits.
    fn even(&mut self, v: Value) -> Value {
        let n = self.b.ins().popcnt(v);
        let odd = self.andk(n, 1);
        let e = self.cmpk(IntCC::Equal, odd, 0);
        self.flag_if(e, PF)
    }
    fn block_io_flags(&mut self, v: Value, t: Value, b: Value) {
        let base = self.andk(b, SF | YF | XF);
        let zb = self.cmpk(IntCC::Equal, b, 0);
        let zf = self.flag_if(zb, ZF);
        let n = self.shrk(v, 6);
        let n = self.andk(n, NF);
        let over = self.cmpk(IntCC::UnsignedGreaterThan, t, 0xFF);
        let h = self.flag_if(over, HF);
        let low = self.andk(t, 7);
        let px = self.xor(low, b);
        let p = self.even(px);
        let mut f = self.or(base, zf);
        for x in [n, over, h, p] {
            f = self.or(f, x);
        }
        self.setf(f);
    }
    fn block_io_again(&mut self, f: Value, v: Value) -> Value {
        let b = self.get(0);
        let one = self.k(1);
        let odd = |e: &mut Self, x: Value| {
            let x = e.andk(x, 7);
            let p = e.even(x);
            let pf = e.k(PF);
            e.xor(p, pf)
        };
        let dec = self.b.ins().isub(b, one);
        let inc = self.b.ins().iadd(b, one);
        let neg = self.andk(v, 0x80);
        let (pd, pi, p0) = (odd(self, dec), odd(self, inc), odd(self, b));
        let carry_p = self.b.ins().select(neg, pd, pi);
        let lowb = self.andk(b, 0xF);
        let h0 = self.cmpk(IntCC::Equal, lowb, 0);
        let hf = self.cmpk(IntCC::Equal, lowb, 0xF);
        let h = self.b.ins().select(neg, h0, hf);
        let h = self.flag_if(h, HF);
        let c = self.andk(f, CF);
        let noh = self.andk(f, !HF & 0xFF);
        let with = self.xor(noh, carry_p);
        let with = self.or(with, h);
        let without = self.xor(f, p0);
        self.b.ins().select(c, with, without)
    }
}
