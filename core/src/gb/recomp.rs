//! Recompilateur du SM83 : un bloc d'instructions de la cartouche (jusqu'au prochain saut, appel, retour,
//! HALT, STOP ou EI ; 64 instructions au plus) devient une fonction en code machine de l'appareil.
//!
//! - Registres dans des variables de Cranelift, lus à l'entrée et rangés à chaque sortie (drapeaux
//!   calculés seulement s'ils servent).
//! - Accès mémoire par les fonctions du runtime (tableau `helpers` de l'état du processeur) : bus, banques,
//!   registres matériels. Une écriture dans la zone de la cartouche (changement de banque) termine le bloc.
//! - Le bloc rend ses cycles ; le matériel (vidéo, son, minuterie) avance entre les blocs, où les
//!   interruptions sont aussi prises.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::cpu::offsets as o;
use super::decode::{self, Kind};

pub const MAX_INSTRUCTIONS: usize = 64;

pub const HELPER_READ: usize = 0;
pub const HELPER_WRITE: usize = 1;
pub const HELPER_DAA: usize = 2;
pub const HELPER_STOP: usize = 3;

/// Bloc traduit : fonction de Cranelift et adresses où l'exécution peut se poursuivre (pour traduire
/// d'avance le code atteignable à l'import).
pub struct Built {
    pub func: Function,
    pub successors: Vec<u16>,
    pub instructions: usize,
    /// Fin du code lu (adresse qui suit la dernière instruction).
    pub end: u32,
}

/// Traduit le bloc qui commence en `start`. `code` lit les octets du programme (banque du bloc) ;
/// `end` : fin de la zone, jamais franchie par un bloc ; `limit` : instructions au plus.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, end: u16, limit: usize) -> Option<Built> {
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

    let helper_sig = |b: &mut FunctionBuilder, params: &[cranelift_codegen::ir::Type], ret: bool| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        if ret {
            s.returns.push(AbiParam::new(I32));
        }
        b.import_signature(s)
    };
    let read_sig = helper_sig(&mut b, &[I64, I32], true);
    let write_sig = helper_sig(&mut b, &[I64, I32, I32], true);
    let daa_sig = helper_sig(&mut b, &[I32, I32], true);
    let stop_sig = helper_sig(&mut b, &[I64], true);

    let regs: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let f = b.declare_var(I32);
    let sp = b.declare_var(I32);
    let mut e = Emitter { b, ctx, regs, f, sp, read_sig, write_sig, daa_sig, stop_sig, cycles: 0, write_flag: None, successors: Vec::new() };
    e.load_state();

    let mut pc = start;
    let mut code_end = start as u32;
    let mut count = 0;
    let mut open = true;
    while open {
        if count >= limit || pc >= end {
            e.successors.push(pc);
            e.exit_const(pc, e.cycles);
            break;
        }
        let op = code(pc);
        let len = decode::len(op);
        if count > 0 && pc as u32 + len as u32 > end as u32 {
            e.successors.push(pc);
            e.exit_const(pc, e.cycles);
            break;
        }
        let imm8 = if len >= 2 { code(pc.wrapping_add(1)) } else { 0 };
        let imm16 = if len == 3 { imm8 as u16 | ((code(pc.wrapping_add(2)) as u16) << 8) } else { 0 };
        let next = pc.wrapping_add(len);
        code_end = code_end.max(pc as u32 + len as u32);
        let (base, taken) = decode::cycles(op, imm8);
        count += 1;
        match decode::kind(op) {
            Kind::Normal => {
                e.cycles += base;
                e.normal(op, imm8, imm16);
                e.end_instruction(next);
            }
            Kind::Di => {
                e.cycles += base;
                let zero = e.k(0);
                e.b.ins().istore8(MemFlagsData::trusted(), zero, e.ctx, o::IME);
                e.b.ins().istore8(MemFlagsData::trusted(), zero, e.ctx, o::IME_PENDING);
            }
            Kind::Ei => {
                e.cycles += base;
                let one = e.k(1);
                e.b.ins().istore8(MemFlagsData::trusted(), one, e.ctx, o::IME_PENDING);
                e.successors.push(next);
                e.exit_const(next, e.cycles);
                open = false;
            }
            Kind::Halt => {
                e.cycles += base;
                let one = e.k(1);
                e.b.ins().istore8(MemFlagsData::trusted(), one, e.ctx, o::HALTED);
                e.successors.push(next);
                e.exit_const(next, e.cycles);
                open = false;
            }
            Kind::Stop => {
                e.cycles += base;
                let p = e.helper_ptr(HELPER_STOP);
                let ctx = e.ctx;
                e.b.ins().call_indirect(e.stop_sig, p, &[ctx]);
                e.successors.push(next);
                e.exit_const(next, e.cycles);
                open = false;
            }
            Kind::Illegal => {
                let two = e.k(2);
                e.b.ins().istore8(MemFlagsData::trusted(), two, e.ctx, o::HALTED);
                e.exit_const(pc, e.cycles + 4);
                open = false;
            }
            Kind::Jump { cond } => {
                e.successors.push(imm16);
                e.branch(cond.then_some(op), next, base, taken, |e| {
                    let t = e.k(imm16 as i64);
                    (t, Some(imm16))
                });
                open = false;
            }
            Kind::JumpRel { cond } => {
                let target = next.wrapping_add(imm8 as i8 as u16);
                e.successors.push(target);
                e.branch(cond.then_some(op), next, base, taken, |e| {
                    let t = e.k(target as i64);
                    (t, Some(target))
                });
                open = false;
            }
            Kind::Call { cond } => {
                e.successors.push(imm16);
                e.successors.push(next);
                e.branch(cond.then_some(op), next, base, taken, |e| {
                    let ret = e.k(next as i64);
                    e.push16(ret);
                    let t = e.k(imm16 as i64);
                    (t, Some(imm16))
                });
                open = false;
            }
            Kind::Rst(target) => {
                e.successors.push(target);
                e.successors.push(next);
                e.cycles += base;
                let ret = e.k(next as i64);
                e.push16(ret);
                e.exit_const(target, e.cycles);
                open = false;
            }
            Kind::Ret { cond } => {
                e.branch(cond.then_some(op), next, base, taken, |e| (e.pop16(), None));
                open = false;
            }
            Kind::Reti => {
                e.cycles += base;
                let t = e.pop16();
                let one = e.k(1);
                e.b.ins().istore8(MemFlagsData::trusted(), one, e.ctx, o::IME);
                e.exit(t, e.cycles);
                open = false;
            }
            Kind::JumpHl => {
                e.cycles += base;
                let t = e.hl();
                e.exit(t, e.cycles);
                open = false;
            }
        }
        if open {
            pc = next;
        }
    }
    let Emitter { mut b, successors, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Some(Built { func, successors, instructions: count, end: code_end })
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    /// B, C, D, E, H, L, (inutilisé), A : même numérotation que les instructions.
    regs: [Variable; 8],
    f: Variable,
    sp: Variable,
    read_sig: SigRef,
    write_sig: SigRef,
    daa_sig: SigRef,
    stop_sig: SigRef,
    /// Cycles du bloc jusqu'à l'instruction en cours comprise (chemin sans branche prise).
    cycles: u32,
    /// Écritures de l'instruction en cours : vrai si la banque de la cartouche a pu changer.
    write_flag: Option<Value>,
    successors: Vec<u16>,
}

/// Position du registre `r` (numérotation des instructions) dans l'état du processeur.
const REG_OFFSET: [i32; 8] = [o::B, o::C, o::D, o::E, o::H, o::L, -1, o::A];

impl Emitter<'_> {
    fn k(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I32, v)
    }
    fn and(&mut self, x: Value, m: i64) -> Value {
        let c = self.k(m);
        self.b.ins().band(x, c)
    }
    fn or(&mut self, x: Value, y: Value) -> Value {
        self.b.ins().bor(x, y)
    }
    fn shl(&mut self, x: Value, n: i64) -> Value {
        let c = self.k(n);
        self.b.ins().ishl(x, c)
    }
    fn shr(&mut self, x: Value, n: i64) -> Value {
        let c = self.k(n);
        self.b.ins().ushr(x, c)
    }
    fn add(&mut self, x: Value, n: i64) -> Value {
        let c = self.k(n);
        self.b.ins().iadd(x, c)
    }
    /// Comparaison rendue en 0 ou 1 (I32).
    fn cmp(&mut self, cc: IntCC, x: Value, y: Value) -> Value {
        let c = self.b.ins().icmp(cc, x, y);
        self.b.ins().uextend(I32, c)
    }
    fn cmp_k(&mut self, cc: IntCC, x: Value, n: i64) -> Value {
        let c = self.k(n);
        self.cmp(cc, x, c)
    }
    fn is_zero(&mut self, x: Value) -> Value {
        self.cmp_k(IntCC::Equal, x, 0)
    }

    fn load_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            if r == 6 {
                let z = self.k(0);
                self.b.def_var(self.regs[r], z);
                continue;
            }
            let v = self.b.ins().uload8(I32, fl, self.ctx, REG_OFFSET[r]);
            self.b.def_var(self.regs[r], v);
        }
        let v = self.b.ins().uload8(I32, fl, self.ctx, o::F);
        self.b.def_var(self.f, v);
        let v = self.b.ins().uload16(I32, fl, self.ctx, o::SP);
        self.b.def_var(self.sp, v);
    }

    fn store_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            if r == 6 {
                continue;
            }
            let v = self.b.use_var(self.regs[r]);
            self.b.ins().istore8(fl, v, self.ctx, REG_OFFSET[r]);
        }
        let v = self.b.use_var(self.f);
        self.b.ins().istore8(fl, v, self.ctx, o::F);
        let v = self.b.use_var(self.sp);
        self.b.ins().istore16(fl, v, self.ctx, o::SP);
    }

    /// Sortie du bloc : état rangé, pc, cycles rendus.
    fn exit(&mut self, pc: Value, cycles: u32) {
        self.store_state();
        self.b.ins().istore16(MemFlagsData::trusted(), pc, self.ctx, o::PC);
        let c = self.k(cycles as i64);
        self.b.ins().return_(&[c]);
    }
    fn exit_const(&mut self, pc: u16, cycles: u32) {
        let p = self.k(pc as i64);
        self.exit(p, cycles);
    }

    fn get(&mut self, r: u8) -> Value {
        self.b.use_var(self.regs[r as usize])
    }
    fn set(&mut self, r: u8, v: Value) {
        self.b.def_var(self.regs[r as usize], v);
    }
    fn pair(&mut self, hi: u8, lo: u8) -> Value {
        let h = self.get(hi);
        let l = self.get(lo);
        let h = self.shl(h, 8);
        self.or(h, l)
    }
    fn set_pair(&mut self, hi: u8, lo: u8, v: Value) {
        let h = self.shr(v, 8);
        let h = self.and(h, 0xFF);
        let l = self.and(v, 0xFF);
        self.set(hi, h);
        self.set(lo, l);
    }
    fn hl(&mut self) -> Value {
        self.pair(4, 5)
    }
    fn set_hl(&mut self, v: Value) {
        self.set_pair(4, 5, v);
    }
    /// Paire 16 bits d'index `i` : BC, DE, HL, SP.
    fn rr(&mut self, i: u8) -> Value {
        match i {
            0 => self.pair(0, 1),
            1 => self.pair(2, 3),
            2 => self.pair(4, 5),
            _ => self.b.use_var(self.sp),
        }
    }
    fn set_rr(&mut self, i: u8, v: Value) {
        let v = self.and(v, 0xFFFF);
        match i {
            0 => self.set_pair(0, 1, v),
            1 => self.set_pair(2, 3, v),
            2 => self.set_pair(4, 5, v),
            _ => self.b.def_var(self.sp, v),
        }
    }

    fn helper_ptr(&mut self, index: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32)
    }
    fn read(&mut self, addr: Value) -> Value {
        let p = self.helper_ptr(HELPER_READ);
        let ctx = self.ctx;
        let call = self.b.ins().call_indirect(self.read_sig, p, &[ctx, addr]);
        self.b.inst_results(call)[0]
    }
    fn write(&mut self, addr: Value, v: Value) {
        let p = self.helper_ptr(HELPER_WRITE);
        let ctx = self.ctx;
        let call = self.b.ins().call_indirect(self.write_sig, p, &[ctx, addr, v]);
        let flag = self.b.inst_results(call)[0];
        self.write_flag = Some(match self.write_flag {
            Some(prev) => self.b.ins().bor(prev, flag),
            None => flag,
        });
    }
    fn read_r8(&mut self, r: u8) -> Value {
        if r == 6 {
            let a = self.hl();
            self.read(a)
        } else {
            self.get(r)
        }
    }
    fn write_r8(&mut self, r: u8, v: Value) {
        if r == 6 {
            let a = self.hl();
            self.write(a, v);
        } else {
            self.set(r, v);
        }
    }
    fn push16(&mut self, v: Value) {
        let sp = self.b.use_var(self.sp);
        let sp1 = self.add(sp, -1);
        let sp1 = self.and(sp1, 0xFFFF);
        let hi = self.shr(v, 8);
        let hi = self.and(hi, 0xFF);
        self.write(sp1, hi);
        let sp2 = self.add(sp1, -1);
        let sp2 = self.and(sp2, 0xFFFF);
        let lo = self.and(v, 0xFF);
        self.write(sp2, lo);
        self.b.def_var(self.sp, sp2);
    }
    fn pop16(&mut self) -> Value {
        let sp = self.b.use_var(self.sp);
        let lo = self.read(sp);
        let sp1 = self.add(sp, 1);
        let sp1 = self.and(sp1, 0xFFFF);
        let hi = self.read(sp1);
        let sp2 = self.add(sp1, 1);
        let sp2 = self.and(sp2, 0xFFFF);
        self.b.def_var(self.sp, sp2);
        let hi = self.shl(hi, 8);
        self.or(hi, lo)
    }

    /// F = Z N H C (valeurs 0 ou 1).
    fn make_f(&mut self, z: Value, n: Value, h: Value, c: Value) -> Value {
        let z = self.shl(z, 7);
        let n = self.shl(n, 6);
        let h = self.shl(h, 5);
        let c = self.shl(c, 4);
        let zn = self.or(z, n);
        let hc = self.or(h, c);
        self.or(zn, hc)
    }
    fn flag(&mut self, mask: i64) -> Value {
        let f = self.b.use_var(self.f);
        let v = self.and(f, mask);
        self.cmp_k(IntCC::NotEqual, v, 0)
    }
    fn set_f(&mut self, v: Value) {
        self.b.def_var(self.f, v);
    }

    /// Fin d'une instruction ordinaire : si l'une de ses écritures a pu changer de banque, sortie du bloc.
    fn end_instruction(&mut self, next: u16) {
        if let Some(flag) = self.write_flag.take() {
            let out = self.b.create_block();
            let cont = self.b.create_block();
            self.b.ins().brif(flag, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.successors.push(next);
            self.exit_const(next, self.cycles);
            self.b.switch_to_block(cont);
        }
    }

    /// Condition NZ, Z, NC, C d'une instruction (valeur non nulle si vraie).
    fn condition(&mut self, op: u8) -> Value {
        match decode::cond_index(op) {
            0 => {
                let z = self.flag(0x80);
                self.is_zero(z)
            }
            1 => self.flag(0x80),
            2 => {
                let c = self.flag(0x10);
                self.is_zero(c)
            }
            _ => self.flag(0x10),
        }
    }

    /// Saut, appel ou retour, conditionnel ou non : `taken_path` produit la cible (et fait l'appel).
    fn branch(&mut self, cond: Option<u8>, next: u16, base: u32, taken: u32, taken_path: impl FnOnce(&mut Self) -> (Value, Option<u16>)) {
        let before = self.cycles;
        match cond {
            None => {
                let (t, _) = taken_path(self);
                self.exit(t, before + base);
            }
            Some(op) => {
                let c = self.condition(op);
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(c, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                let (t, _) = taken_path(self);
                self.exit(t, before + taken);
                self.b.switch_to_block(no);
                self.successors.push(next);
                self.exit_const(next, before + base);
            }
        }
    }

    /// ADD, ADC, SUB, SBC, AND, XOR, OR, CP : A et drapeaux.
    fn alu(&mut self, op: u8, v: Value) {
        let a = self.get(7);
        let zero = self.k(0);
        let one = self.k(1);
        match op & 7 {
            0 | 1 => {
                let cin = if op & 7 == 1 { self.flag(0x10) } else { zero };
                let s = self.b.ins().iadd(a, v);
                let s = self.b.ins().iadd(s, cin);
                let r = self.and(s, 0xFF);
                let z = self.is_zero(r);
                let al = self.and(a, 0xF);
                let vl = self.and(v, 0xF);
                let hs = self.b.ins().iadd(al, vl);
                let hs = self.b.ins().iadd(hs, cin);
                let h = self.cmp_k(IntCC::UnsignedGreaterThan, hs, 0xF);
                let c = self.cmp_k(IntCC::UnsignedGreaterThan, s, 0xFF);
                let f = self.make_f(z, zero, h, c);
                self.set(7, r);
                self.set_f(f);
            }
            2 | 3 | 7 => {
                let cin = if op & 7 == 3 { self.flag(0x10) } else { zero };
                let d = self.b.ins().isub(a, v);
                let d = self.b.ins().isub(d, cin);
                let r = self.and(d, 0xFF);
                let z = self.is_zero(r);
                let al = self.and(a, 0xF);
                let vl = self.and(v, 0xF);
                let hd = self.b.ins().isub(al, vl);
                let hd = self.b.ins().isub(hd, cin);
                let h = self.cmp_k(IntCC::SignedLessThan, hd, 0);
                let c = self.cmp_k(IntCC::SignedLessThan, d, 0);
                let f = self.make_f(z, one, h, c);
                if op & 7 != 7 {
                    self.set(7, r);
                }
                self.set_f(f);
            }
            4 => {
                let r = self.b.ins().band(a, v);
                let z = self.is_zero(r);
                let f = self.make_f(z, zero, one, zero);
                self.set(7, r);
                self.set_f(f);
            }
            5 | 6 => {
                let r = if op & 7 == 5 { self.b.ins().bxor(a, v) } else { self.b.ins().bor(a, v) };
                let z = self.is_zero(r);
                let f = self.make_f(z, zero, zero, zero);
                self.set(7, r);
                self.set_f(f);
            }
            _ => unreachable!(),
        }
    }

    /// Instructions du préfixe CB sur `v` : rend la nouvelle valeur (None pour BIT).
    fn cb(&mut self, op: u8, v: Value) -> Option<Value> {
        let bit = ((op >> 3) & 7) as i64;
        let zero = self.k(0);
        match op >> 6 {
            0 => {
                let cin = self.flag(0x10);
                let (r, c) = match bit {
                    0 => {
                        let c = self.shr(v, 7);
                        let s = self.shl(v, 1);
                        let s = self.or(s, c);
                        (self.and(s, 0xFF), c)
                    }
                    1 => {
                        let c = self.and(v, 1);
                        let s = self.shr(v, 1);
                        let t = self.shl(c, 7);
                        (self.or(s, t), c)
                    }
                    2 => {
                        let c = self.shr(v, 7);
                        let s = self.shl(v, 1);
                        let s = self.or(s, cin);
                        (self.and(s, 0xFF), c)
                    }
                    3 => {
                        let c = self.and(v, 1);
                        let s = self.shr(v, 1);
                        let t = self.shl(cin, 7);
                        (self.or(s, t), c)
                    }
                    4 => {
                        let c = self.shr(v, 7);
                        let s = self.shl(v, 1);
                        (self.and(s, 0xFF), c)
                    }
                    5 => {
                        let c = self.and(v, 1);
                        let s = self.shr(v, 1);
                        let t = self.and(v, 0x80);
                        (self.or(s, t), c)
                    }
                    6 => {
                        let lo = self.shl(v, 4);
                        let hi = self.shr(v, 4);
                        let s = self.or(lo, hi);
                        (self.and(s, 0xFF), zero)
                    }
                    _ => {
                        let c = self.and(v, 1);
                        (self.shr(v, 1), c)
                    }
                };
                let z = self.is_zero(r);
                let f = self.make_f(z, zero, zero, c);
                self.set_f(f);
                Some(r)
            }
            1 => {
                let t = self.shr(v, bit);
                let t = self.and(t, 1);
                let z = self.is_zero(t);
                let one = self.k(1);
                let c = self.flag(0x10);
                let f = self.make_f(z, zero, one, c);
                self.set_f(f);
                None
            }
            2 => Some(self.and(v, !(1i64 << bit) & 0xFF)),
            _ => {
                let m = self.k(1i64 << bit);
                Some(self.b.ins().bor(v, m))
            }
        }
    }

    /// Instructions sans effet sur le cours de l'exécution.
    fn normal(&mut self, op: u8, imm8: u8, imm16: u16) {
        match op {
            0x00 => {}
            0x01 | 0x11 | 0x21 | 0x31 => {
                let v = self.k(imm16 as i64);
                self.set_rr(op >> 4, v);
            }
            0x02 | 0x12 => {
                let addr = self.rr(op >> 4);
                let a = self.get(7);
                self.write(addr, a);
            }
            0x22 | 0x32 => {
                let hl = self.hl();
                let a = self.get(7);
                self.write(hl, a);
                let n = self.add(hl, if op == 0x22 { 1 } else { -1 });
                let n = self.and(n, 0xFFFF);
                self.set_hl(n);
            }
            0x0A | 0x1A => {
                let addr = self.rr(op >> 4);
                let v = self.read(addr);
                self.set(7, v);
            }
            0x2A | 0x3A => {
                let hl = self.hl();
                let v = self.read(hl);
                self.set(7, v);
                let n = self.add(hl, if op == 0x2A { 1 } else { -1 });
                let n = self.and(n, 0xFFFF);
                self.set_hl(n);
            }
            0x03 | 0x13 | 0x23 | 0x33 | 0x0B | 0x1B | 0x2B | 0x3B => {
                let i = (op >> 4) & 3;
                let v = self.rr(i);
                let n = self.add(v, if op & 8 == 0 { 1 } else { -1 });
                self.set_rr(i, n);
            }
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let r = op >> 3;
                let dec = op & 1 == 1;
                let v = self.read_r8(r);
                let n = self.add(v, if dec { -1 } else { 1 });
                let n = self.and(n, 0xFF);
                let z = self.is_zero(n);
                let low = self.and(v, 0xF);
                let h = self.cmp_k(IntCC::Equal, low, if dec { 0 } else { 0xF });
                let nf = self.k(dec as i64);
                let c = self.flag(0x10);
                let f = self.make_f(z, nf, h, c);
                self.set_f(f);
                self.write_r8(r, n);
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let v = self.k(imm8 as i64);
                self.write_r8(op >> 3, v);
            }
            0x07 | 0x0F | 0x17 | 0x1F => {
                let a = self.get(7);
                let r = self.cb(op & 0x18, a).unwrap();
                self.set(7, r);
                // Z toujours à 0 pour les rotations de A.
                let f = self.b.use_var(self.f);
                let f = self.and(f, 0x10);
                self.set_f(f);
            }
            0x08 => {
                let sp = self.b.use_var(self.sp);
                let lo = self.and(sp, 0xFF);
                let hi = self.shr(sp, 8);
                let a = self.k(imm16 as i64);
                self.write(a, lo);
                let a2 = self.k(imm16.wrapping_add(1) as i64);
                self.write(a2, hi);
            }
            0x09 | 0x19 | 0x29 | 0x39 => {
                let hl = self.hl();
                let v = self.rr(op >> 4);
                let s = self.b.ins().iadd(hl, v);
                let hl12 = self.and(hl, 0xFFF);
                let v12 = self.and(v, 0xFFF);
                let s12 = self.b.ins().iadd(hl12, v12);
                let h = self.cmp_k(IntCC::UnsignedGreaterThan, s12, 0xFFF);
                let c = self.cmp_k(IntCC::UnsignedGreaterThan, s, 0xFFFF);
                let z = self.flag(0x80);
                let zero = self.k(0);
                let f = self.make_f(z, zero, h, c);
                self.set_f(f);
                let s = self.and(s, 0xFFFF);
                self.set_hl(s);
            }
            0x27 => {
                let p = self.helper_ptr(HELPER_DAA);
                let a = self.get(7);
                let f = self.b.use_var(self.f);
                let call = self.b.ins().call_indirect(self.daa_sig, p, &[a, f]);
                let r = self.b.inst_results(call)[0];
                let na = self.and(r, 0xFF);
                let nf = self.shr(r, 8);
                self.set(7, na);
                self.set_f(nf);
            }
            0x2F => {
                let a = self.get(7);
                let m = self.k(0xFF);
                let n = self.b.ins().bxor(a, m);
                self.set(7, n);
                let f = self.b.use_var(self.f);
                let k = self.k(0x60);
                let f = self.b.ins().bor(f, k);
                self.set_f(f);
            }
            0x37 | 0x3F => {
                let f = self.b.use_var(self.f);
                let z = self.and(f, 0x80);
                let c = if op == 0x37 {
                    self.k(0x10)
                } else {
                    let c = self.and(f, 0x10);
                    let m = self.k(0x10);
                    self.b.ins().bxor(c, m)
                };
                let nf = self.or(z, c);
                self.set_f(nf);
            }
            0x40..=0x7F => {
                let v = self.read_r8(op & 7);
                self.write_r8((op >> 3) & 7, v);
            }
            0x80..=0xBF => {
                let v = self.read_r8(op & 7);
                self.alu((op >> 3) & 7, v);
            }
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let v = self.k(imm8 as i64);
                self.alu((op >> 3) & 7, v);
            }
            0xC1 | 0xD1 | 0xE1 => {
                let v = self.pop16();
                self.set_rr((op >> 4) & 3, v);
            }
            0xF1 => {
                let v = self.pop16();
                let a = self.shr(v, 8);
                let f = self.and(v, 0xF0);
                self.set(7, a);
                self.set_f(f);
            }
            0xC5 | 0xD5 | 0xE5 => {
                let v = self.rr((op >> 4) & 3);
                self.push16(v);
            }
            0xF5 => {
                let a = self.get(7);
                let a = self.shl(a, 8);
                let f = self.b.use_var(self.f);
                let v = self.or(a, f);
                self.push16(v);
            }
            0xCB => {
                let r = imm8 & 7;
                let v = self.read_r8(r);
                if let Some(n) = self.cb(imm8, v) {
                    self.write_r8(r, n);
                }
            }
            0xE0 => {
                let a = self.k(0xFF00 | imm8 as i64);
                let v = self.get(7);
                self.write(a, v);
            }
            0xF0 => {
                let a = self.k(0xFF00 | imm8 as i64);
                let v = self.read(a);
                self.set(7, v);
            }
            0xE2 => {
                let c = self.get(1);
                let k = self.k(0xFF00);
                let a = self.b.ins().bor(c, k);
                let v = self.get(7);
                self.write(a, v);
            }
            0xF2 => {
                let c = self.get(1);
                let k = self.k(0xFF00);
                let a = self.b.ins().bor(c, k);
                let v = self.read(a);
                self.set(7, v);
            }
            0xEA => {
                let a = self.k(imm16 as i64);
                let v = self.get(7);
                self.write(a, v);
            }
            0xFA => {
                let a = self.k(imm16 as i64);
                let v = self.read(a);
                self.set(7, v);
            }
            0xE8 | 0xF8 => {
                let sp = self.b.use_var(self.sp);
                let e = imm8 as i8 as i64;
                let r = self.add(sp, e);
                let r = self.and(r, 0xFFFF);
                let spl = self.and(sp, 0xF);
                let hs = self.add(spl, (imm8 & 0xF) as i64);
                let h = self.cmp_k(IntCC::UnsignedGreaterThan, hs, 0xF);
                let spb = self.and(sp, 0xFF);
                let cs = self.add(spb, imm8 as i64);
                let c = self.cmp_k(IntCC::UnsignedGreaterThan, cs, 0xFF);
                let zero = self.k(0);
                let f = self.make_f(zero, zero, h, c);
                self.set_f(f);
                if op == 0xE8 {
                    self.b.def_var(self.sp, r);
                } else {
                    self.set_hl(r);
                }
            }
            0xF9 => {
                let hl = self.hl();
                self.b.def_var(self.sp, hl);
            }
            _ => unreachable!("instruction {op:02X} hors des instructions ordinaires"),
        }
    }
}

