//! Recompilateur du 65816 : un bloc d'instructions devient une fonction en code machine de l'appareil.
//!
//! - La taille des registres (drapeaux M et X) et le mode émulation (E) font partie de la clé du bloc :
//!   chaque bloc est traduit pour un mode connu. REP et SEP (opérande constante) changent ce mode en cours
//!   de traduction ; PLP, RTI et XCE terminent le bloc (le mode suivant n'est connu qu'à l'exécution).
//! - A, X, Y, S, D, DB et P dans des variables de Cranelift, rangés à chaque sortie.
//! - Chaque accès (lecture du code compris) passe par le bus du runtime, qui compte le temps comme pour
//!   l'interpréteur ; les cycles internes aussi. Le bloc s'arrête dès qu'une interruption devient possible
//!   (indicateur `sync` du bus, relu après chaque instruction).
//! - Un branchement conditionnel non pris poursuit le bloc ; les autres sauts le terminent.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::cpu::offsets as o;
use super::cpu::Mode;

pub const MAX_INSTRUCTIONS: usize = 48;

/// (machine, adresse) → octet (le bus compte le temps).
pub const H_READ: usize = 0;
/// (machine, adresse, valeur).
pub const H_WRITE: usize = 1;
/// (machine) : cycle interne.
pub const H_IDLE: usize = 2;
/// (machine, adresse du premier octet, nombre) : lecture du code (temps compté).
pub const H_FETCH: usize = 3;
/// (A, P, valeur, SBC) → A | P << 16.
pub const H_ADC_SBC: usize = 4;
/// (machine, 0 = BRK, 1 = COP) : interruption logicielle, état rangé.
pub const H_SOFT_INT: usize = 5;

const C: u32 = 0x01;
const Z: u32 = 0x02;
const DF: u32 = 0x08;
const XF: u32 = 0x10;
const MF: u32 = 0x20;
const V: u32 = 0x40;
const N: u32 = 0x80;

/// Mode du processeur pour lequel un bloc est traduit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Flags {
    pub m8: bool,
    pub x8: bool,
    pub e: bool,
}

impl Flags {
    pub fn key(self, addr: u32) -> u32 {
        (addr & 0xFF_FFFF) | (self.m8 as u32) << 24 | (self.x8 as u32) << 25 | (self.e as u32) << 26
    }
}

pub struct Built {
    pub func: Function,
    /// Suites possibles (adresse sur 24 bits, mode) pour la traduction d'avance.
    pub successors: Vec<(u32, Flags)>,
    pub instructions: usize,
    /// Fin du code lu (adresse sur 24 bits qui suit le dernier octet).
    pub end: u32,
}

/// Traduit le bloc qui commence en `pb:pc` pour le mode `flags`. `code` lit un octet du programme sans
/// effet ; `sync_offset` : position de l'indicateur de synchronisation du bus depuis l'adresse reçue.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u8, pb: u8, pc: u16, flags: Flags, sync_offset: i32, limit: usize) -> Built {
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
    let mk = |b: &mut FunctionBuilder, params: &[Type]| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(I32));
        b.import_signature(s)
    };
    let sig0 = mk(&mut b, &[I64]);
    let sig1 = mk(&mut b, &[I64, I32]);
    let sig2 = mk(&mut b, &[I64, I32, I32]);
    let sig_adc = mk(&mut b, &[I32, I32, I32, I32]);
    let vars: [Variable; 7] = std::array::from_fn(|_| b.declare_var(I32));
    let mut e = Emitter { b, code, ctx, vars, sig0, sig1, sig2, sig_adc, pb, pc, f: flags, start_e: flags.e, sync_offset, successors: Vec::new(), pending: None };
    e.load_state();
    let start = ((pb as u32) << 16) | pc as u32;
    let mut end = start;
    let mut count = 0;
    loop {
        if count >= limit {
            let (pc, f) = (e.pc, e.f);
            e.successors.push((e.addr24(pc), f));
            e.exit_const(pc);
            break;
        }
        count += 1;
        let open = e.instr();
        e.flush();
        end = end.max(e.addr24(e.pc));
        if !open {
            break;
        }
        e.check_sync();
    }
    let Emitter { mut b, successors, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, successors, instructions: count, end }
}

const VA: usize = 0;
const VX: usize = 1;
const VY: usize = 2;
const VS: usize = 3;
const VD: usize = 4;
const VDB: usize = 5;
const VP: usize = 6;

struct Emitter<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u32) -> u8,
    ctx: Value,
    vars: [Variable; 7],
    sig0: SigRef,
    sig1: SigRef,
    sig2: SigRef,
    sig_adc: SigRef,
    pb: u8,
    pc: u16,
    f: Flags,
    start_e: bool,
    sync_offset: i32,
    successors: Vec<(u32, Flags)>,
    /// Lecture de code pas encore émise (premier octet, nombre) : les octets voisins partent en un appel.
    pending: Option<(u32, u32)>,
}

impl Emitter<'_, '_> {
    // --- Briques ---

    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn andk(&mut self, x: Value, m: u32) -> Value {
        let c = self.k(m);
        self.b.ins().band(x, c)
    }
    fn ork(&mut self, x: Value, m: u32) -> Value {
        let c = self.k(m);
        self.b.ins().bor(x, c)
    }
    fn addk(&mut self, x: Value, n: u32) -> Value {
        let c = self.k(n);
        self.b.ins().iadd(x, c)
    }
    fn add(&mut self, x: Value, y: Value) -> Value {
        self.b.ins().iadd(x, y)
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
    fn get(&mut self, v: usize) -> Value {
        self.b.use_var(self.vars[v])
    }
    fn set(&mut self, v: usize, x: Value) {
        self.b.def_var(self.vars[v], x);
    }
    fn addr24(&self, pc: u16) -> u32 {
        ((self.pb as u32) << 16) | pc as u32
    }
    /// `bit` si `c` (booléen de Cranelift), sinon 0.
    fn bit_if(&mut self, c: Value, bit: u32) -> Value {
        let one = self.b.ins().uextend(I32, c);
        self.shlk(one, bit.trailing_zeros())
    }
    fn eq0(&mut self, x: Value) -> Value {
        let z = self.k(0);
        self.b.ins().icmp(IntCC::Equal, x, z)
    }
    fn ne0(&mut self, x: Value) -> Value {
        let z = self.k(0);
        self.b.ins().icmp(IntCC::NotEqual, x, z)
    }

    // --- État ---

    fn load_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for (v, off) in [(VA, o::A), (VX, o::X), (VY, o::Y), (VS, o::S), (VD, o::D)] {
            let x = self.b.ins().uload16(I32, fl, self.ctx, off);
            self.set(v, x);
        }
        for (v, off) in [(VDB, o::DB), (VP, o::P)] {
            let x = self.b.ins().uload8(I32, fl, self.ctx, off);
            self.set(v, x);
        }
    }
    fn store_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for (v, off) in [(VA, o::A), (VX, o::X), (VY, o::Y), (VS, o::S), (VD, o::D)] {
            let x = self.get(v);
            self.b.ins().istore16(fl, x, self.ctx, off);
        }
        for (v, off) in [(VDB, o::DB), (VP, o::P)] {
            let x = self.get(v);
            self.b.ins().istore8(fl, x, self.ctx, off);
        }
        if self.f.e != self.start_e {
            let e = self.k(self.f.e as u32);
            self.b.ins().istore8(fl, e, self.ctx, o::E);
        }
    }
    fn ret(&mut self) {
        let z = self.k(0);
        self.b.ins().return_(&[z]);
    }
    /// Sortie vers `pc` (banque `pb` si donnée, sinon celle du bloc).
    fn exit(&mut self, pc: Value, pb: Option<Value>) {
        self.flush();
        self.store_state();
        let fl = MemFlagsData::trusted();
        self.b.ins().istore16(fl, pc, self.ctx, o::PC);
        let pb = match pb {
            Some(v) => v,
            None => self.k(self.pb as u32),
        };
        self.b.ins().istore8(fl, pb, self.ctx, o::PB);
        self.ret();
    }
    fn exit_const(&mut self, pc: u16) {
        let p = self.k(pc as u32);
        self.exit(p, None);
    }
    /// Après une instruction : sortie si le bus demande la main (interruption, code réécrit).
    fn check_sync(&mut self) {
        self.flush();
        let s = self.b.ins().uload8(I32, MemFlagsData::trusted(), self.ctx, self.sync_offset);
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(s, out, &[], cont, &[]);
        self.b.switch_to_block(out);
        let (pc, f) = (self.pc, self.f);
        self.successors.push((self.addr24(pc), f));
        self.exit_const(pc);
        self.b.switch_to_block(cont);
    }

    // --- Bus ---

    /// Émet la lecture de code en attente : avant tout autre accès au bus et tout branchement.
    fn flush(&mut self) {
        if let Some((first, n)) = self.pending.take() {
            let (first, count) = (self.k(first), self.k(n));
            let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * H_FETCH as i32);
            self.b.ins().call_indirect(self.sig2, p, &[self.ctx, first, count]);
        }
    }
    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        self.flush();
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32);
        let call = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(call)[0]
    }
    fn rd(&mut self, a: Value) -> Value {
        let a = self.andk(a, 0xFF_FFFF);
        let (ctx, s) = (self.ctx, self.sig1);
        self.call(s, H_READ, &[ctx, a])
    }
    fn wr(&mut self, a: Value, v: Value) {
        let a = self.andk(a, 0xFF_FFFF);
        let v = self.andk(v, 0xFF);
        let (ctx, s) = (self.ctx, self.sig2);
        self.call(s, H_WRITE, &[ctx, a, v]);
    }
    fn idle(&mut self) {
        let (ctx, s) = (self.ctx, self.sig0);
        self.call(s, H_IDLE, &[ctx]);
    }
    /// Cycle interne si `c` (booléen de Cranelift).
    fn idle_if(&mut self, c: Value) {
        let yes = self.b.create_block();
        let cont = self.b.create_block();
        self.flush();
        self.b.ins().brif(c, yes, &[], cont, &[]);
        self.b.switch_to_block(yes);
        self.idle();
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
    }
    fn fetch_n(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for i in 0..n {
            let a = self.addr24(self.pc.wrapping_add(i as u16));
            v |= ((self.code)(a) as u32) << (8 * i);
        }
        let first = self.addr24(self.pc);
        self.pending = match self.pending {
            // À la suite de la lecture en attente (même banque, compteur sur 16 bits).
            Some((f, m)) if first == (f & 0xFF_0000) | (f.wrapping_add(m) & 0xFFFF) => Some((f, m + n)),
            _ => {
                self.flush();
                Some((first, n))
            }
        };
        self.pc = self.pc.wrapping_add(n as u16);
        v
    }
    fn fetch8(&mut self) -> u32 {
        self.fetch_n(1)
    }
    fn fetch16(&mut self) -> u32 {
        self.fetch_n(2)
    }
    fn fetch24(&mut self) -> u32 {
        self.fetch_n(3)
    }
    /// Adresse suivante : dans la banque 0 (page directe, pile) ou sur 24 bits.
    fn next_addr(&mut self, a: Value, bank0: bool) -> Value {
        let n = self.addk(a, 1);
        if bank0 {
            self.andk(n, 0xFFFF)
        } else {
            n
        }
    }
    fn read_w(&mut self, a: Value, eight: bool, bank0: bool) -> Value {
        let lo = self.rd(a);
        if eight {
            return lo;
        }
        let a2 = self.next_addr(a, bank0);
        let hi = self.rd(a2);
        let hi = self.shlk(hi, 8);
        self.or(lo, hi)
    }
    fn write_w(&mut self, a: Value, v: Value, eight: bool, bank0: bool) {
        self.wr(a, v);
        if !eight {
            let a2 = self.next_addr(a, bank0);
            let hi = self.shrk(v, 8);
            self.wr(a2, hi);
        }
    }

    // --- Pile ---

    fn push8(&mut self, v: Value) {
        let s = self.get(VS);
        self.wr(s, v);
        let n = self.addk(s, 0xFFFF_FFFF);
        let n = if self.f.e {
            let t = self.andk(n, 0xFF);
            self.ork(t, 0x100)
        } else {
            self.andk(n, 0xFFFF)
        };
        self.set(VS, n);
    }
    fn pull8(&mut self) -> Value {
        let s = self.get(VS);
        let n = self.addk(s, 1);
        let n = if self.f.e {
            let t = self.andk(n, 0xFF);
            self.ork(t, 0x100)
        } else {
            self.andk(n, 0xFFFF)
        };
        self.set(VS, n);
        self.rd(n)
    }
    fn push16(&mut self, v: Value) {
        let hi = self.shrk(v, 8);
        self.push8(hi);
        self.push8(v);
    }
    fn pull16(&mut self) -> Value {
        let lo = self.pull8();
        let hi = self.pull8();
        let hi = self.shlk(hi, 8);
        self.or(lo, hi)
    }

    // --- Adressage ---

    fn dp_cond_idle(&mut self) {
        let d = self.get(VD);
        let lo = self.andk(d, 0xFF);
        let c = self.ne0(lo);
        self.idle_if(c);
    }
    fn dp(&mut self, off: Value) -> Value {
        self.dp_cond_idle();
        let d = self.get(VD);
        let a = self.add(d, off);
        self.andk(a, 0xFFFF)
    }
    fn dp_index(&mut self, idx: usize) -> Value {
        let ofs = self.fetch8();
        self.idle();
        let i = self.get(idx);
        if self.f.e {
            // Mode émulation, D sur une page : on reste dans la page.
            let d = self.get(VD);
            let lo = self.andk(d, 0xFF);
            let page = self.eq0(lo);
            let t = self.addk(i, ofs);
            let t = self.andk(t, 0xFF);
            let hi = self.andk(d, 0xFF00);
            let wrapped = self.or(hi, t);
            let not_page = self.ne0(lo);
            self.idle_if(not_page);
            let full = self.add(d, i);
            let full = self.addk(full, ofs);
            let full = self.andk(full, 0xFFFF);
            self.b.ins().select(page, wrapped, full)
        } else {
            let t = self.addk(i, ofs);
            self.dp(t)
        }
    }
    fn ptr16(&mut self, a: Value) -> Value {
        self.read_w(a, false, true)
    }
    fn ptr24(&mut self, a: Value) -> Value {
        let lo = self.ptr16(a);
        let a2 = self.addk(a, 2);
        let a2 = self.andk(a2, 0xFFFF);
        let bank = self.rd(a2);
        let bank = self.shlk(bank, 16);
        self.or(lo, bank)
    }
    fn db_addr(&mut self, a: Value) -> Value {
        let db = self.get(VDB);
        let hi = self.shlk(db, 16);
        self.or(hi, a)
    }
    /// Cycle supplémentaire des modes indexés : toujours en 16 bits, au changement de page en 8 bits.
    fn index_idle(&mut self, base: Value, i: Value) {
        if !self.f.x8 {
            self.idle();
            return;
        }
        let sum = self.add(base, i);
        let p1 = self.andk(sum, 0xFF00);
        let p0 = self.andk(base, 0xFF00);
        let c = self.b.ins().icmp(IntCC::NotEqual, p0, p1);
        self.idle_if(c);
    }

    fn addr(&mut self, mode: Mode) -> (Value, bool) {
        match mode {
            Mode::Dp => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                (self.dp(ofs), true)
            }
            Mode::DpX => (self.dp_index(VX), true),
            Mode::DpY => (self.dp_index(VY), true),
            Mode::DpInd => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                let p = self.dp(ofs);
                let a = self.ptr16(p);
                (self.db_addr(a), false)
            }
            Mode::DpIndLong => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                let p = self.dp(ofs);
                (self.ptr24(p), false)
            }
            Mode::DpXInd => {
                let p = self.dp_index(VX);
                let a = self.ptr16(p);
                (self.db_addr(a), false)
            }
            Mode::DpIndY => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                let p = self.dp(ofs);
                let a = self.ptr16(p);
                let base = self.db_addr(a);
                let y = self.get(VY);
                self.index_idle(a, y);
                let r = self.add(base, y);
                (self.andk(r, 0xFF_FFFF), false)
            }
            Mode::DpIndLongY => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                let p = self.dp(ofs);
                let t = self.ptr24(p);
                let y = self.get(VY);
                let r = self.add(t, y);
                (self.andk(r, 0xFF_FFFF), false)
            }
            Mode::Abs => {
                let a = self.fetch16();
                let a = self.k(a);
                (self.db_addr(a), false)
            }
            Mode::AbsX | Mode::AbsY => {
                let a = self.fetch16();
                let a = self.k(a);
                let i = self.get(if mode == Mode::AbsX { VX } else { VY });
                self.index_idle(a, i);
                let base = self.db_addr(a);
                let r = self.add(base, i);
                (self.andk(r, 0xFF_FFFF), false)
            }
            Mode::Long => {
                let a = self.fetch24();
                (self.k(a), false)
            }
            Mode::LongX => {
                let a = self.fetch24();
                let a = self.k(a);
                let x = self.get(VX);
                let r = self.add(a, x);
                (self.andk(r, 0xFF_FFFF), false)
            }
            Mode::Sr => {
                let ofs = self.fetch8();
                self.idle();
                let s = self.get(VS);
                let r = self.addk(s, ofs);
                (self.andk(r, 0xFFFF), true)
            }
            Mode::SrIndY => {
                let ofs = self.fetch8();
                self.idle();
                let s = self.get(VS);
                let p = self.addk(s, ofs);
                let p = self.andk(p, 0xFFFF);
                let a = self.ptr16(p);
                self.idle();
                let base = self.db_addr(a);
                let y = self.get(VY);
                let r = self.add(base, y);
                (self.andk(r, 0xFF_FFFF), false)
            }
        }
    }

    // --- Drapeaux ---

    fn set_nz(&mut self, v: Value, eight: bool) {
        let p = self.get(VP);
        let p = self.andk(p, !(N | Z) & 0xFF);
        let (n, zv) = if eight {
            let n = self.andk(v, 0x80);
            let zv = self.andk(v, 0xFF);
            (n, zv)
        } else {
            let t = self.shrk(v, 8);
            let n = self.andk(t, 0x80);
            let zv = self.andk(v, 0xFFFF);
            (n, zv)
        };
        let zc = self.eq0(zv);
        let zb = self.bit_if(zc, Z);
        let t = self.or(p, n);
        let t = self.or(t, zb);
        self.set(VP, t);
    }
    fn set_flag(&mut self, bit: u32, c: Value) {
        let p = self.get(VP);
        let p = self.andk(p, !bit & 0xFF);
        let b = self.bit_if(c, bit);
        let t = self.or(p, b);
        self.set(VP, t);
    }
    /// A avec la taille M : (valeur, masque).
    fn acc(&mut self) -> Value {
        let a = self.get(VA);
        if self.f.m8 {
            self.andk(a, 0xFF)
        } else {
            a
        }
    }
    fn set_acc(&mut self, v: Value) {
        let n = if self.f.m8 {
            let a = self.get(VA);
            let hi = self.andk(a, 0xFF00);
            let lo = self.andk(v, 0xFF);
            self.or(hi, lo)
        } else {
            self.andk(v, 0xFFFF)
        };
        self.set(VA, n);
    }
    fn cmp(&mut self, reg: Value, v: Value, eight: bool) {
        let mask = if eight { 0xFF } else { 0xFFFF };
        let r = self.andk(reg, mask);
        let w = self.andk(v, mask);
        let ge = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, w);
        self.set_flag(C, ge);
        let d = self.b.ins().isub(r, w);
        let d = self.andk(d, mask);
        self.set_nz(d, eight);
    }
    fn adc_sbc(&mut self, v: Value, sbc: bool) {
        let a = self.get(VA);
        let p = self.get(VP);
        let s = self.k(sbc as u32);
        let sig = self.sig_adc;
        let r = self.call(sig, H_ADC_SBC, &[a, p, v, s]);
        let na = self.andk(r, 0xFFFF);
        let np = self.shrk(r, 16);
        self.set(VA, na);
        self.set(VP, np);
    }
    fn alu(&mut self, kind: u8, v: Value) {
        let m8 = self.f.m8;
        match kind {
            0 | 2 => {
                let v = if m8 { self.andk(v, 0xFF) } else { v };
                let a = self.get(VA);
                let r = if kind == 0 { self.b.ins().bor(a, v) } else { self.b.ins().bxor(a, v) };
                self.set(VA, r);
                self.set_nz(r, m8);
            }
            1 => {
                let v = if m8 { self.ork(v, 0xFF00) } else { v };
                let a = self.get(VA);
                let r = self.b.ins().band(a, v);
                self.set(VA, r);
                self.set_nz(r, m8);
            }
            3 => self.adc_sbc(v, false),
            6 => {
                let a = self.get(VA);
                self.cmp(a, v, m8);
            }
            _ => self.adc_sbc(v, true),
        }
    }

    fn rmw_op(&mut self, kind: u8, v: Value, eight: bool) -> Value {
        let top = if eight { 0x80 } else { 0x8000 };
        let mask = if eight { 0xFF } else { 0xFFFF };
        let p = self.get(VP);
        let c = self.andk(p, C);
        let r = match kind {
            0 | 1 => {
                let t = self.andk(v, top);
                let cc = self.ne0(t);
                let sh = self.shlk(v, 1);
                let sh = if kind == 1 { self.or(sh, c) } else { sh };
                self.set_flag(C, cc);
                self.andk(sh, mask)
            }
            2 | 3 => {
                let t = self.andk(v, 1);
                let cc = self.ne0(t);
                let sh = self.shrk(v, 1);
                let sh = if kind == 3 {
                    let t = self.shlk(c, if eight { 7 } else { 15 });
                    self.or(sh, t)
                } else {
                    sh
                };
                self.set_flag(C, cc);
                sh
            }
            4 => {
                let t = self.addk(v, 1);
                self.andk(t, mask)
            }
            5 => {
                let t = self.addk(v, 0xFFFF_FFFF);
                self.andk(t, mask)
            }
            _ => {
                let a = self.get(VA);
                let a = self.andk(a, mask);
                let t = self.b.ins().band(v, a);
                let z = self.eq0(t);
                self.set_flag(Z, z);
                return if kind == 6 {
                    self.or(v, a)
                } else {
                    let na = self.b.ins().bnot(a);
                    let t = self.b.ins().band(v, na);
                    self.andk(t, mask)
                };
            }
        };
        self.set_nz(r, eight);
        r
    }
    fn rmw_mem(&mut self, kind: u8, mode: Mode) {
        let (a, b0) = self.addr(mode);
        let m8 = self.f.m8;
        let v = self.read_w(a, m8, b0);
        self.idle();
        let r = self.rmw_op(kind, v, m8);
        if m8 {
            self.wr(a, r);
        } else {
            let a2 = self.next_addr(a, b0);
            let hi = self.shrk(r, 8);
            self.wr(a2, hi);
            self.wr(a, r);
        }
    }
    fn rmw_acc(&mut self, kind: u8) {
        self.idle();
        let v = self.acc();
        let r = self.rmw_op(kind, v, self.f.m8);
        self.set_acc(r);
    }

    /// P écrit avec un mode connu à la traduction (REP, SEP) : rend le nouveau mode.
    fn set_p_static(&mut self, np: Value, m8: bool, x8: bool) {
        let np = if self.f.e { self.ork(np, MF | XF) } else { np };
        self.set(VP, np);
        let (m8, x8) = if self.f.e { (true, true) } else { (m8, x8) };
        if x8 {
            let x = self.get(VX);
            let x = self.andk(x, 0xFF);
            self.set(VX, x);
            let y = self.get(VY);
            let y = self.andk(y, 0xFF);
            self.set(VY, y);
        }
        self.f.m8 = m8;
        self.f.x8 = x8;
    }
    /// P écrit avec une valeur connue seulement à l'exécution (PLP, RTI, XCE) ; le bloc se termine ensuite.
    fn set_p_dynamic(&mut self, np: Value) {
        let np = if self.f.e { self.ork(np, MF | XF) } else { np };
        self.set(VP, np);
        let xb = self.andk(np, XF);
        let x8 = self.ne0(xb);
        for r in [VX, VY] {
            let v = self.get(r);
            let lo = self.andk(v, 0xFF);
            let n = self.b.ins().select(x8, lo, v);
            self.set(r, n);
        }
    }

    /// Branchement relatif : pris → sortie ; sinon le bloc continue.
    fn branch(&mut self, take: Option<Value>) -> bool {
        let ofs = self.fetch8() as u8 as i8 as u16;
        let next = self.pc;
        let target = next.wrapping_add(ofs);
        let (cross, f) = (self.f.e && (target & 0xFF00) != (next & 0xFF00), self.f);
        self.successors.push((self.addr24(target), f));
        match take {
            None => {
                self.idle();
                if cross {
                    self.idle();
                }
                self.exit_const(target);
                false
            }
            Some(t) => {
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.flush();
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                self.idle();
                if cross {
                    self.idle();
                }
                self.exit_const(target);
                self.b.switch_to_block(no);
                true
            }
        }
    }
    fn flag_test(&mut self, bit: u32, set: bool) -> Value {
        let p = self.get(VP);
        let t = self.andk(p, bit);
        if set {
            self.ne0(t)
        } else {
            self.eq0(t)
        }
    }

    // --- Instructions ---

    /// Une instruction ; faux si elle termine le bloc.
    fn instr(&mut self) -> bool {
        let op = self.fetch8() as u8;
        let m8 = self.f.m8;
        let x8 = self.f.x8;
        if op & 0x03 == 0x01 || matches!(op & 0x1F, 0x03 | 0x07 | 0x0F | 0x12 | 0x13 | 0x17 | 0x1F) {
            let kind = op >> 5;
            let mode = match op & 0x1F {
                0x01 => Mode::DpXInd,
                0x03 => Mode::Sr,
                0x05 => Mode::Dp,
                0x07 => Mode::DpIndLong,
                0x09 => {
                    let v = if m8 { self.fetch8() } else { self.fetch16() };
                    let v = self.k(v);
                    if kind == 4 {
                        let a = self.acc();
                        let t = self.b.ins().band(a, v);
                        let z = self.eq0(t);
                        self.set_flag(Z, z);
                    } else if kind == 5 {
                        self.set_acc(v);
                        self.set_nz(v, m8);
                    } else {
                        self.alu(kind, v);
                    }
                    return true;
                }
                0x0D => Mode::Abs,
                0x0F => Mode::Long,
                0x11 => Mode::DpIndY,
                0x12 => Mode::DpInd,
                0x13 => Mode::SrIndY,
                0x15 => Mode::DpX,
                0x17 => Mode::DpIndLongY,
                0x19 => Mode::AbsY,
                0x1D => Mode::AbsX,
                _ => Mode::LongX,
            };
            let (a, b0) = self.addr(mode);
            match kind {
                4 => {
                    let v = self.get(VA);
                    self.write_w(a, v, m8, b0);
                }
                5 => {
                    let v = self.read_w(a, m8, b0);
                    self.set_acc(v);
                    self.set_nz(v, m8);
                }
                k => {
                    let v = self.read_w(a, m8, b0);
                    self.alu(k, v);
                }
            }
            return true;
        }
        let quad = |op: u8| [Mode::Dp, Mode::Abs, Mode::DpX, Mode::AbsX][((op >> 3) & 3) as usize];
        match op {
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E | 0x46 | 0x4E | 0x56 | 0x5E | 0x66 | 0x6E | 0x76 | 0x7E => {
                let mode = match op & 0x1F {
                    0x06 => Mode::Dp,
                    0x0E => Mode::Abs,
                    0x16 => Mode::DpX,
                    _ => Mode::AbsX,
                };
                self.rmw_mem(op >> 5, mode);
            }
            0xE6 | 0xEE | 0xF6 | 0xFE => self.rmw_mem(4, quad(op)),
            0xC6 | 0xCE | 0xD6 | 0xDE => self.rmw_mem(5, quad(op)),
            0x04 | 0x0C => self.rmw_mem(6, if op == 0x04 { Mode::Dp } else { Mode::Abs }),
            0x14 | 0x1C => self.rmw_mem(7, if op == 0x14 { Mode::Dp } else { Mode::Abs }),
            0x0A => self.rmw_acc(0),
            0x2A => self.rmw_acc(1),
            0x4A => self.rmw_acc(2),
            0x6A => self.rmw_acc(3),
            0x1A => self.rmw_acc(4),
            0x3A => self.rmw_acc(5),
            0x24 | 0x2C | 0x34 | 0x3C => {
                let (a, b0) = self.addr(quad(op));
                let v = self.read_w(a, m8, b0);
                let acc = self.acc();
                let top = if m8 { self.andk(v, 0xFF) } else { self.shrk(v, 8) };
                let nv = self.andk(top, N | V);
                let t = self.b.ins().band(acc, v);
                let z = self.eq0(t);
                let zb = self.bit_if(z, Z);
                let p = self.get(VP);
                let p = self.andk(p, !(N | V | Z) & 0xFF);
                let p = self.or(p, nv);
                let p = self.or(p, zb);
                self.set(VP, p);
            }
            0xA2 | 0xA0 => {
                let v = if x8 { self.fetch8() } else { self.fetch16() };
                let v = self.k(v);
                self.set(if op == 0xA2 { VX } else { VY }, v);
                self.set_nz(v, x8);
            }
            0xA6 | 0xAE | 0xB6 | 0xBE => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpY, Mode::AbsY][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.read_w(a, x8, b0);
                self.set(VX, v);
                self.set_nz(v, x8);
            }
            0xA4 | 0xAC | 0xB4 | 0xBC => {
                let (a, b0) = self.addr(quad(op));
                let v = self.read_w(a, x8, b0);
                self.set(VY, v);
                self.set_nz(v, x8);
            }
            0x86 | 0x8E | 0x96 => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpY][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.get(VX);
                self.write_w(a, v, x8, b0);
            }
            0x84 | 0x8C | 0x94 => {
                let mode = [Mode::Dp, Mode::Abs, Mode::DpX][((op >> 3) & 3) as usize];
                let (a, b0) = self.addr(mode);
                let v = self.get(VY);
                self.write_w(a, v, x8, b0);
            }
            0x64 | 0x74 | 0x9C | 0x9E => {
                let mode = match op {
                    0x64 => Mode::Dp,
                    0x74 => Mode::DpX,
                    0x9C => Mode::Abs,
                    _ => Mode::AbsX,
                };
                let (a, b0) = self.addr(mode);
                let z = self.k(0);
                self.write_w(a, z, m8, b0);
            }
            0xE0 | 0xC0 => {
                let v = if x8 { self.fetch8() } else { self.fetch16() };
                let v = self.k(v);
                let r = self.get(if op == 0xE0 { VX } else { VY });
                self.cmp(r, v, x8);
            }
            0xE4 | 0xEC | 0xC4 | 0xCC => {
                let (a, b0) = self.addr(if op & 0x08 == 0 { Mode::Dp } else { Mode::Abs });
                let v = self.read_w(a, x8, b0);
                let r = self.get(if op & 0x20 != 0 { VX } else { VY });
                self.cmp(r, v, x8);
            }
            0xE8 | 0xC8 | 0xCA | 0x88 => {
                self.idle();
                let mask = if x8 { 0xFF } else { 0xFFFF };
                let reg = if op == 0xE8 || op == 0xCA { VX } else { VY };
                let v = self.get(reg);
                let n = if op == 0xE8 || op == 0xC8 { self.addk(v, 1) } else { self.addk(v, 0xFFFF_FFFF) };
                let n = self.andk(n, mask);
                self.set(reg, n);
                self.set_nz(n, x8);
            }
            0xAA | 0xA8 => {
                self.idle();
                let a = self.get(VA);
                let v = if x8 { self.andk(a, 0xFF) } else { a };
                self.set(if op == 0xAA { VX } else { VY }, v);
                self.set_nz(v, x8);
            }
            0x8A | 0x98 => {
                self.idle();
                let v = self.get(if op == 0x8A { VX } else { VY });
                self.set_acc(v);
                let a = self.get(VA);
                self.set_nz(a, m8);
            }
            0x9B | 0xBB => {
                self.idle();
                let (from, to) = if op == 0x9B { (VX, VY) } else { (VY, VX) };
                let v = self.get(from);
                self.set(to, v);
                self.set_nz(v, x8);
            }
            0xBA => {
                self.idle();
                let s = self.get(VS);
                let v = if x8 { self.andk(s, 0xFF) } else { s };
                self.set(VX, v);
                self.set_nz(v, x8);
            }
            0x9A | 0x1B => {
                self.idle();
                let src = self.get(if op == 0x9A { VX } else { VA });
                let v = if self.f.e {
                    let t = self.andk(src, 0xFF);
                    self.ork(t, 0x100)
                } else {
                    src
                };
                self.set(VS, v);
            }
            0x5B => {
                self.idle();
                let a = self.get(VA);
                self.set(VD, a);
                self.set_nz(a, false);
            }
            0x7B | 0x3B => {
                self.idle();
                let v = self.get(if op == 0x7B { VD } else { VS });
                self.set(VA, v);
                self.set_nz(v, false);
            }
            0xEB => {
                self.idle();
                self.idle();
                let a = self.get(VA);
                let hi = self.shrk(a, 8);
                let lo = self.andk(a, 0xFF);
                let lo = self.shlk(lo, 8);
                let n = self.or(hi, lo);
                self.set(VA, n);
                self.set_nz(hi, true);
            }
            0x48 => {
                self.idle();
                let a = self.get(VA);
                if m8 {
                    self.push8(a)
                } else {
                    self.push16(a)
                }
            }
            0x68 => {
                self.idle();
                self.idle();
                let v = if m8 { self.pull8() } else { self.pull16() };
                self.set_acc(v);
                self.set_nz(v, m8);
            }
            0xDA | 0x5A => {
                self.idle();
                let v = self.get(if op == 0xDA { VX } else { VY });
                if x8 {
                    self.push8(v)
                } else {
                    self.push16(v)
                }
            }
            0xFA | 0x7A => {
                self.idle();
                self.idle();
                let v = if x8 { self.pull8() } else { self.pull16() };
                self.set(if op == 0xFA { VX } else { VY }, v);
                self.set_nz(v, x8);
            }
            0x08 => {
                self.idle();
                let p = self.get(VP);
                self.push8(p);
            }
            0x28 => {
                self.idle();
                self.idle();
                let p = self.pull8();
                self.set_p_dynamic(p);
                let pc = self.pc;
                self.exit_const(pc);
                return false;
            }
            0x8B | 0x4B => {
                self.idle();
                let v = if op == 0x8B { self.get(VDB) } else { self.k(self.pb as u32) };
                self.push8(v);
            }
            0xAB => {
                self.idle();
                self.idle();
                let v = self.pull8();
                self.set(VDB, v);
                self.set_nz(v, true);
            }
            0x0B => {
                self.idle();
                let v = self.get(VD);
                self.push16(v);
            }
            0x2B => {
                self.idle();
                self.idle();
                let v = self.pull16();
                self.set(VD, v);
                self.set_nz(v, false);
            }
            0xF4 => {
                let v = self.fetch16();
                let v = self.k(v);
                self.push16(v);
            }
            0xD4 => {
                let ofs = self.fetch8();
                let ofs = self.k(ofs);
                let p = self.dp(ofs);
                let v = self.ptr16(p);
                self.push16(v);
            }
            0x62 => {
                let ofs = self.fetch16();
                self.idle();
                let v = self.k(self.pc.wrapping_add(ofs as u16) as u32);
                self.push16(v);
            }
            0x18 | 0x38 | 0x58 | 0x78 | 0xB8 | 0xD8 | 0xF8 => {
                self.idle();
                let p = self.get(VP);
                let n = match op {
                    0x18 => self.andk(p, !C & 0xFF),
                    0x38 => self.ork(p, C),
                    0x58 => self.andk(p, !0x04 & 0xFF),
                    0x78 => self.ork(p, 0x04),
                    0xB8 => self.andk(p, !V & 0xFF),
                    0xD8 => self.andk(p, !DF & 0xFF),
                    _ => self.ork(p, DF),
                };
                self.set(VP, n);
                if op == 0x58 {
                    // CLI : une interruption en attente passe tout de suite.
                    let pc = self.pc;
                    let f = self.f;
                    self.successors.push((self.addr24(pc), f));
                    self.exit_const(pc);
                    return false;
                }
            }
            0xC2 | 0xE2 => {
                let v = self.fetch8();
                self.idle();
                let p = self.get(VP);
                let (np, m8n, x8n) = if op == 0xC2 {
                    (self.andk(p, !v & 0xFF), m8 && v & MF == 0, x8 && v & XF == 0)
                } else {
                    (self.ork(p, v), m8 || v & MF != 0, x8 || v & XF != 0)
                };
                self.set_p_static(np, m8n, x8n);
                if op == 0xC2 && v & 0x04 != 0 {
                    // I effacé : une interruption en attente passe tout de suite.
                    let pc = self.pc;
                    let f = self.f;
                    self.successors.push((self.addr24(pc), f));
                    self.exit_const(pc);
                    return false;
                }
            }
            0xFB => {
                self.idle();
                // E ← C, C ← E : le mode suivant n'est connu qu'à l'exécution.
                let p = self.get(VP);
                let c = self.andk(p, C);
                let old_e = self.k(self.f.e as u32);
                let np = self.andk(p, !C & 0xFF);
                let np = self.or(np, old_e);
                self.set(VP, np);
                self.store_state();
                let fl = MemFlagsData::trusted();
                self.b.ins().istore8(fl, c, self.ctx, o::E);
                let em = self.b.create_block();
                let nat = self.b.create_block();
                self.flush();
                self.b.ins().brif(c, em, &[], nat, &[]);
                // Devenu émulation : pile en page 1, M et X à 1, index sur 8 bits.
                self.b.switch_to_block(em);
                let s = self.get(VS);
                let s = self.andk(s, 0xFF);
                let s = self.ork(s, 0x100);
                self.b.ins().istore16(fl, s, self.ctx, o::S);
                let p = self.get(VP);
                let p = self.ork(p, MF | XF);
                self.b.ins().istore8(fl, p, self.ctx, o::P);
                for off in [o::X, o::Y] {
                    let v = self.b.ins().uload16(I32, fl, self.ctx, off);
                    let v = self.andk(v, 0xFF);
                    self.b.ins().istore16(fl, v, self.ctx, off);
                }
                let pc = self.k(self.pc as u32);
                let pb = self.k(self.pb as u32);
                self.b.ins().istore16(fl, pc, self.ctx, o::PC);
                self.b.ins().istore8(fl, pb, self.ctx, o::PB);
                self.ret();
                self.b.switch_to_block(nat);
                let pc = self.k(self.pc as u32);
                let pb = self.k(self.pb as u32);
                self.b.ins().istore16(fl, pc, self.ctx, o::PC);
                self.b.ins().istore8(fl, pb, self.ctx, o::PB);
                self.ret();
                return false;
            }
            0x10 => {
                let t = self.flag_test(N, false);
                return self.branch(Some(t));
            }
            0x30 => {
                let t = self.flag_test(N, true);
                return self.branch(Some(t));
            }
            0x50 => {
                let t = self.flag_test(V, false);
                return self.branch(Some(t));
            }
            0x70 => {
                let t = self.flag_test(V, true);
                return self.branch(Some(t));
            }
            0x90 => {
                let t = self.flag_test(C, false);
                return self.branch(Some(t));
            }
            0xB0 => {
                let t = self.flag_test(C, true);
                return self.branch(Some(t));
            }
            0xD0 => {
                let t = self.flag_test(Z, false);
                return self.branch(Some(t));
            }
            0xF0 => {
                let t = self.flag_test(Z, true);
                return self.branch(Some(t));
            }
            0x80 => return self.branch(None),
            0x82 => {
                let ofs = self.fetch16();
                self.idle();
                let target = self.pc.wrapping_add(ofs as u16);
                let f = self.f;
                self.successors.push((self.addr24(target), f));
                self.exit_const(target);
                return false;
            }
            0x4C => {
                let a = self.fetch16() as u16;
                let f = self.f;
                self.successors.push((self.addr24(a), f));
                self.exit_const(a);
                return false;
            }
            0x5C => {
                let a = self.fetch24();
                let f = self.f;
                self.successors.push((a, f));
                let pc = self.k(a & 0xFFFF);
                let pb = self.k(a >> 16);
                self.exit(pc, Some(pb));
                return false;
            }
            0x6C => {
                let a = self.fetch16();
                let a = self.k(a);
                let t = self.read_w(a, false, true);
                self.exit(t, None);
                return false;
            }
            0x7C | 0xFC => {
                let a = self.fetch16();
                if op == 0xFC {
                    let r = self.k(self.pc.wrapping_sub(1) as u32);
                    self.push16(r);
                    let f = self.f;
                    self.successors.push((self.addr24(self.pc), f));
                }
                self.idle();
                let x = self.get(VX);
                let t = self.addk(x, a);
                let t = self.andk(t, 0xFFFF);
                let pbv = self.k((self.pb as u32) << 16);
                let p = self.or(pbv, t);
                let target = self.read_w(p, false, false);
                self.exit(target, None);
                return false;
            }
            0xDC => {
                let a = self.fetch16();
                let a = self.k(a);
                let t = self.ptr24(a);
                let pc = self.andk(t, 0xFFFF);
                let pb = self.shrk(t, 16);
                self.exit(pc, Some(pb));
                return false;
            }
            0x20 => {
                let a = self.fetch16() as u16;
                self.idle();
                let r = self.k(self.pc.wrapping_sub(1) as u32);
                self.push16(r);
                let f = self.f;
                self.successors.push((self.addr24(a), f));
                self.successors.push((self.addr24(self.pc), f));
                self.exit_const(a);
                return false;
            }
            0x22 => {
                let lo = self.fetch16();
                let pb = self.k(self.pb as u32);
                self.push8(pb);
                self.idle();
                let bank = self.fetch8();
                let r = self.k(self.pc.wrapping_sub(1) as u32);
                self.push16(r);
                let f = self.f;
                self.successors.push(((bank << 16) | lo, f));
                self.successors.push((self.addr24(self.pc), f));
                let pc = self.k(lo);
                let pb = self.k(bank);
                self.exit(pc, Some(pb));
                return false;
            }
            0x60 => {
                self.idle();
                self.idle();
                let v = self.pull16();
                let v = self.addk(v, 1);
                let v = self.andk(v, 0xFFFF);
                self.idle();
                self.exit(v, None);
                return false;
            }
            0x6B => {
                self.idle();
                self.idle();
                let v = self.pull16();
                let v = self.addk(v, 1);
                let v = self.andk(v, 0xFFFF);
                let pb = self.pull8();
                self.exit(v, Some(pb));
                return false;
            }
            0x40 => {
                self.idle();
                self.idle();
                let p = self.pull8();
                self.set_p_dynamic(p);
                let pc = self.pull16();
                let pb = if self.f.e { None } else { Some(self.pull8()) };
                self.exit(pc, pb);
                return false;
            }
            0x00 | 0x02 => {
                self.fetch8();
                // Interruption logicielle par le runtime, l'état rangé.
                self.store_state();
                let fl = MemFlagsData::trusted();
                let pc = self.k(self.pc as u32);
                let pb = self.k(self.pb as u32);
                self.b.ins().istore16(fl, pc, self.ctx, o::PC);
                self.b.ins().istore8(fl, pb, self.ctx, o::PB);
                let which = self.k((op == 0x02) as u32);
                let (ctx, s) = (self.ctx, self.sig1);
                self.call(s, H_SOFT_INT, &[ctx, which]);
                self.ret();
                return false;
            }
            0x54 | 0x44 => {
                let dst = self.fetch8();
                let src = self.fetch8();
                let dk = self.k(dst);
                self.set(VDB, dk);
                let x = self.get(VX);
                let sb = self.k(src << 16);
                let sa = self.or(sb, x);
                let v = self.rd(sa);
                let y = self.get(VY);
                let db = self.k(dst << 16);
                let da = self.or(db, y);
                self.wr(da, v);
                self.idle();
                self.idle();
                let mask = if x8 { 0xFF } else { 0xFFFF };
                let step = if op == 0x54 { 1 } else { 0xFFFF_FFFF };
                for r in [VX, VY] {
                    let v = self.get(r);
                    let n = self.addk(v, step);
                    let n = self.andk(n, mask);
                    self.set(r, n);
                }
                let a = self.get(VA);
                let a = self.addk(a, 0xFFFF_FFFF);
                let a = self.andk(a, 0xFFFF);
                self.set(VA, a);
                // Octet suivant : l'instruction recommence (le bloc se termine sur elle).
                let ff = self.k(0xFFFF);
                let more = self.b.ins().icmp(IntCC::NotEqual, a, ff);
                let again = self.pc.wrapping_sub(3);
                let lp = self.b.create_block();
                let done = self.b.create_block();
                self.flush();
                self.b.ins().brif(more, lp, &[], done, &[]);
                self.b.switch_to_block(lp);
                self.exit_const(again);
                self.b.switch_to_block(done);
            }
            0xEA => self.idle(),
            0x42 => {
                self.fetch8();
            }
            0xCB => {
                self.idle();
                let one = self.k(1);
                self.b.ins().istore8(MemFlagsData::trusted(), one, self.ctx, o::WAI);
                let pc = self.pc;
                self.exit_const(pc);
                return false;
            }
            0xDB => {
                let one = self.k(1);
                self.b.ins().istore8(MemFlagsData::trusted(), one, self.ctx, o::STP);
                let pc = self.pc;
                self.exit_const(pc);
                return false;
            }
            _ => unreachable!("65816 : code {op:02X} non traité"),
        }
        true
    }
}
