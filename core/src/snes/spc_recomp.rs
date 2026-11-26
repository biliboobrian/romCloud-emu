//! Recompilateur du SPC700 (programme son de la Super Nintendo, chargé en mémoire par le jeu) : un bloc
//! d'instructions devient une fonction en code machine de l'appareil, qui rend ses cycles.
//!
//! A, X, Y, SP et PSW dans des variables de Cranelift, rangés à chaque sortie ; la mémoire (registres du
//! DSP, ports, minuteries en 0xF0-0xFF) par le runtime. Un branchement conditionnel non pris poursuit le
//! bloc ; une écriture sur du code traduit le termine. L'interpréteur de spc.rs ne sert qu'aux essais.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::spc::offsets as o;

pub const MAX_INSTRUCTIONS: usize = 32;

/// (processeur, adresse) → octet.
pub const H_READ: usize = 0;
/// (processeur, adresse, valeur) → 1 si du code traduit a été réécrit.
pub const H_WRITE: usize = 1;
/// (processeur, adresse) → octet de la mémoire, sans effet (vecteurs de TCALL et BRK).
pub const H_PEEK: usize = 2;
/// (A, X, Y, PSW) → A | Y << 8 | PSW << 16.
pub const H_DIV: usize = 3;
/// (A, PSW, DAS) → A | PSW << 8.
pub const H_DAA: usize = 4;

const NN: u32 = 0x80;
const VV: u32 = 0x40;
const PP: u32 = 0x20;
const BB: u32 = 0x10;
const HH: u32 = 0x08;
const II: u32 = 0x04;
const ZZ: u32 = 0x02;
const CC: u32 = 0x01;

/// Cycles de chaque instruction (sans le branchement pris), comme l'interpréteur.
use super::spc::SPC_CYCLES;

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Fin du code lu (adresse qui suit le dernier octet).
    pub end: u32,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize) -> Built {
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
    let sig1 = mk(&mut b, &[I64, I32]);
    let sig2 = mk(&mut b, &[I64, I32, I32]);
    let sig3 = mk(&mut b, &[I32, I32, I32]);
    let sig4 = mk(&mut b, &[I32, I32, I32, I32]);
    let vars: [Variable; 6] = std::array::from_fn(|_| b.declare_var(I32));
    let mut e = Emitter { b, code, ctx, vars, sig1, sig2, sig3, sig4, pc: start, write_flag: None };
    e.load_state();
    let z = e.k(0);
    e.b.def_var(e.vars[VC], z);
    let mut count = 0;
    let mut end = start as u32;
    loop {
        if count >= limit || e.pc >= 0xFFC0 {
            let pc = e.pc;
            e.exit_const(pc);
            break;
        }
        count += 1;
        let open = e.instr();
        end = end.max(e.pc as u32);
        if !open {
            break;
        }
        let next = e.pc;
        e.end_instruction(next);
    }
    let Emitter { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end }
}

const VA: usize = 0;
const VX: usize = 1;
const VY: usize = 2;
const VSP: usize = 3;
const VPSW: usize = 4;
/// Cycles écoulés.
const VC: usize = 5;

struct Emitter<'a, 'c> {
    b: FunctionBuilder<'a>,
    code: &'c dyn Fn(u16) -> u8,
    ctx: Value,
    vars: [Variable; 6],
    sig1: SigRef,
    sig2: SigRef,
    sig3: SigRef,
    sig4: SigRef,
    pc: u16,
    write_flag: Option<Value>,
}

impl Emitter<'_, '_> {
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
    fn set8(&mut self, v: usize, x: Value) {
        let x = self.andk(x, 0xFF);
        self.set(v, x);
    }
    fn cyc(&mut self, n: u32) {
        let c = self.get(VC);
        let c = self.addk(c, n);
        self.set(VC, c);
    }
    fn fetch(&mut self) -> u32 {
        let v = (self.code)(self.pc) as u32;
        self.pc = self.pc.wrapping_add(1);
        v
    }
    fn fetch16(&mut self) -> u32 {
        let lo = self.fetch();
        lo | (self.fetch() << 8)
    }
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
        for (v, off) in [(VA, o::A), (VX, o::X), (VY, o::Y), (VSP, o::SP), (VPSW, o::PSW)] {
            let x = self.b.ins().uload8(I32, fl, self.ctx, off);
            self.set(v, x);
        }
    }
    fn exit(&mut self, pc: Value) {
        let fl = MemFlagsData::trusted();
        for (v, off) in [(VA, o::A), (VX, o::X), (VY, o::Y), (VSP, o::SP), (VPSW, o::PSW)] {
            let x = self.get(v);
            self.b.ins().istore8(fl, x, self.ctx, off);
        }
        self.b.ins().istore16(fl, pc, self.ctx, o::PC);
        let c = self.get(VC);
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
    }

    // --- Mémoire ---

    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32);
        let call = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(call)[0]
    }
    fn read(&mut self, a: Value) -> Value {
        let a = self.andk(a, 0xFFFF);
        let (ctx, s) = (self.ctx, self.sig1);
        self.call(s, H_READ, &[ctx, a])
    }
    fn write(&mut self, a: Value, v: Value) {
        let a = self.andk(a, 0xFFFF);
        let v = self.andk(v, 0xFF);
        let (ctx, s) = (self.ctx, self.sig2);
        let flag = self.call(s, H_WRITE, &[ctx, a, v]);
        self.write_flag = Some(match self.write_flag {
            Some(p) => self.b.ins().bor(p, flag),
            None => flag,
        });
    }
    fn peek(&mut self, a: u32) -> Value {
        let a = self.k(a);
        let (ctx, s) = (self.ctx, self.sig1);
        self.call(s, H_PEEK, &[ctx, a])
    }
    /// Page directe : page 0 ou 1 selon P.
    fn dp(&mut self, off: Value) -> Value {
        let off = self.andk(off, 0xFF);
        let psw = self.get(VPSW);
        let p = self.andk(psw, PP);
        let page = self.shlk(p, 3);
        self.or(off, page)
    }
    fn dpk(&mut self, off: u32) -> Value {
        let o = self.k(off);
        self.dp(o)
    }
    fn read16_dp(&mut self, off: Value) -> Value {
        let a = self.dp(off);
        let lo = self.read(a);
        let o2 = self.addk(off, 1);
        let a2 = self.dp(o2);
        let hi = self.read(a2);
        let hi = self.shlk(hi, 8);
        self.or(lo, hi)
    }
    fn push(&mut self, v: Value) {
        let sp = self.get(VSP);
        let a = self.ork(sp, 0x100);
        self.write(a, v);
        let n = self.addk(sp, 0xFFFF_FFFF);
        self.set8(VSP, n);
    }
    fn pop(&mut self) -> Value {
        let sp = self.get(VSP);
        let n = self.addk(sp, 1);
        self.set8(VSP, n);
        let n = self.get(VSP);
        let a = self.ork(n, 0x100);
        self.read(a)
    }

    // --- Drapeaux et opérations ---

    fn set_flag(&mut self, bit: u32, c: Value) {
        let p = self.get(VPSW);
        let p = self.andk(p, !bit & 0xFF);
        let b = self.bit_if(c, bit);
        let n = self.or(p, b);
        self.set(VPSW, n);
    }
    fn nz(&mut self, v: Value) {
        let v = self.andk(v, 0xFF);
        let p = self.get(VPSW);
        let p = self.andk(p, !(NN | ZZ) & 0xFF);
        let n = self.andk(v, NN);
        let zc = self.eq0(v);
        let z = self.bit_if(zc, ZZ);
        let t = self.or(p, n);
        let t = self.or(t, z);
        self.set(VPSW, t);
    }
    fn adc(&mut self, a: Value, b: Value) -> Value {
        let p = self.get(VPSW);
        let c = self.andk(p, CC);
        let r = self.b.ins().iadd(a, b);
        let r = self.b.ins().iadd(r, c);
        let cy = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, r, 0xFF);
        let r8 = self.andk(r, 0xFF);
        let ab = self.b.ins().bxor(a, b);
        let nab = self.b.ins().bnot(ab);
        let ar = self.b.ins().bxor(a, r8);
        let ov = self.b.ins().band(nab, ar);
        let ov = self.andk(ov, 0x80);
        let ovc = self.ne0(ov);
        let al = self.andk(a, 0xF);
        let bl = self.andk(b, 0xF);
        let hs = self.b.ins().iadd(al, bl);
        let hs = self.b.ins().iadd(hs, c);
        let hc = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, hs, 0xF);
        self.set_flag(CC, cy);
        self.set_flag(VV, ovc);
        self.set_flag(HH, hc);
        self.nz(r8);
        r8
    }
    fn cmp(&mut self, a: Value, b: Value) {
        let ge = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
        self.set_flag(CC, ge);
        let r = self.b.ins().isub(a, b);
        self.nz(r);
    }
    fn alu(&mut self, op: u8, a: Value, b: Value) -> Value {
        match op {
            0 | 1 | 2 => {
                let r = match op {
                    0 => self.b.ins().bor(a, b),
                    1 => self.b.ins().band(a, b),
                    _ => self.b.ins().bxor(a, b),
                };
                self.nz(r);
                r
            }
            3 => {
                self.cmp(a, b);
                a
            }
            4 => self.adc(a, b),
            _ => {
                let nb = self.b.ins().bnot(b);
                let nb = self.andk(nb, 0xFF);
                self.adc(a, nb)
            }
        }
    }
    fn shift(&mut self, kind: u8, v: Value) -> Value {
        let p = self.get(VPSW);
        let c = self.andk(p, CC);
        let r = match kind {
            0 | 1 => {
                let t = self.andk(v, 0x80);
                let cc = self.ne0(t);
                let sh = self.shlk(v, 1);
                let sh = if kind == 1 { self.or(sh, c) } else { sh };
                self.set_flag(CC, cc);
                sh
            }
            2 | 3 => {
                let t = self.andk(v, 1);
                let cc = self.ne0(t);
                let sh = self.shrk(v, 1);
                let sh = if kind == 3 {
                    let t = self.shlk(c, 7);
                    self.or(sh, t)
                } else {
                    sh
                };
                self.set_flag(CC, cc);
                sh
            }
            4 => self.addk(v, 0xFFFF_FFFF),
            _ => self.addk(v, 1),
        };
        let r = self.andk(r, 0xFF);
        self.nz(r);
        r
    }
    fn flag_test(&mut self, bit: u32, set: bool) -> Value {
        let p = self.get(VPSW);
        let t = self.andk(p, bit);
        if set {
            self.ne0(t)
        } else {
            self.eq0(t)
        }
    }

    /// Branchement relatif (déplacement lu ici) : pris → sortie (2 cycles de plus si `extra`), sinon le
    /// bloc continue. `base` : cycles de l'instruction.
    fn branch(&mut self, take: Option<Value>, base: u32, extra: bool) -> bool {
        let rel = self.fetch() as u8 as i8 as u16;
        let next = self.pc;
        let target = next.wrapping_add(rel);
        match take {
            None => {
                self.cyc(base);
                self.exit_const(target);
                false
            }
            Some(t) => {
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                self.cyc(base + if extra { 2 } else { 0 });
                self.exit_const(target);
                self.b.switch_to_block(no);
                self.cyc(base);
                true
            }
        }
    }

    fn alu_operand(&mut self, op: u8) -> Value {
        let odd = op & 0x10 != 0;
        match (op & 0x0F, odd) {
            (0x4, false) => {
                let off = self.fetch();
                let a = self.dpk(off);
                self.read(a)
            }
            (0x5, false) => {
                let a = self.fetch16();
                let a = self.k(a);
                self.read(a)
            }
            (0x6, false) => {
                let x = self.get(VX);
                let a = self.dp(x);
                self.read(a)
            }
            (0x7, false) => {
                let off = self.fetch();
                let x = self.get(VX);
                let ofs = self.addk(x, off);
                let ofs = self.andk(ofs, 0xFF);
                let a = self.read16_dp(ofs);
                self.read(a)
            }
            (0x8, false) => {
                let v = self.fetch();
                self.k(v)
            }
            (0x4, true) => {
                let off = self.fetch();
                let x = self.get(VX);
                let ofs = self.addk(x, off);
                let a = self.dp(ofs);
                self.read(a)
            }
            (0x5, true) | (0x6, true) => {
                let a = self.fetch16();
                let i = self.get(if op & 0x0F == 5 { VX } else { VY });
                let a = self.addk(i, a);
                self.read(a)
            }
            _ => {
                let off = self.fetch();
                let ofs = self.k(off);
                let p = self.read16_dp(ofs);
                let y = self.get(VY);
                let a = self.b.ins().iadd(p, y);
                self.read(a)
            }
        }
    }

    /// Une instruction ; faux si elle termine le bloc.
    fn instr(&mut self) -> bool {
        let op = self.fetch() as u8;
        let hi = op >> 4;
        let base = SPC_CYCLES[op as usize] as u32;
        let lo = op & 0x0F;
        if (4..=9).contains(&lo) && hi < 0xC {
            let kind = hi >> 1;
            let odd = hi & 1 != 0;
            match (lo, odd) {
                (0x9, false) | (0x8, true) | (0x9, true) => {
                    let (sv, da) = match (lo, odd) {
                        (0x9, false) => {
                            let s = self.fetch();
                            let d = self.fetch();
                            let sa = self.dpk(s);
                            let sv = self.read(sa);
                            (sv, self.dpk(d))
                        }
                        (0x8, true) => {
                            let i = self.fetch();
                            let d = self.fetch();
                            (self.k(i), self.dpk(d))
                        }
                        _ => {
                            let y = self.get(VY);
                            let sa = self.dp(y);
                            let sv = self.read(sa);
                            let x = self.get(VX);
                            (sv, self.dp(x))
                        }
                    };
                    let dv = self.read(da);
                    let r = self.alu(kind, dv, sv);
                    if kind != 3 {
                        self.write(da, r);
                    }
                }
                _ => {
                    let v = self.alu_operand(op);
                    let a = self.get(VA);
                    let r = self.alu(kind, a, v);
                    self.set8(VA, r);
                }
            }
            self.cyc(base);
            return true;
        }
        if lo == 0x01 {
            // TCALL n
            let pc = self.pc;
            let h = self.k((pc >> 8) as u32);
            self.push(h);
            let l = self.k((pc & 0xFF) as u32);
            self.push(l);
            let v = 0xFFDE - (hi as u32) * 2;
            let lo = self.peek(v);
            let hiv = self.peek(v + 1);
            let hiv = self.shlk(hiv, 8);
            let t = self.or(lo, hiv);
            self.cyc(base);
            self.exit(t);
            return false;
        }
        if lo == 0x02 {
            let off = self.fetch();
            let a = self.dpk(off);
            let bit = 1u32 << (op >> 5);
            let v = self.read(a);
            let n = if hi & 1 == 0 { self.ork(v, bit) } else { self.andk(v, !bit & 0xFF) };
            self.write(a, n);
            self.cyc(base);
            return true;
        }
        if lo == 0x03 {
            let off = self.fetch();
            let a = self.dpk(off);
            let v = self.read(a);
            let bit = 1u32 << (op >> 5);
            let t = self.andk(v, bit);
            let take = if hi & 1 == 0 { self.ne0(t) } else { self.eq0(t) };
            return self.branch(Some(take), base, true);
        }
        match op {
            0x00 => {}
            0x0A | 0x2A | 0x4A | 0x6A | 0x8A | 0xAA => {
                let v = self.fetch16();
                let (addr, b) = (v & 0x1FFF, v >> 13);
                let a = self.k(addr);
                let m = self.read(a);
                let m = self.shrk(m, b);
                let bit = self.andk(m, 1);
                let p = self.get(VPSW);
                let c = self.andk(p, CC);
                let nbit = self.b.ins().bxor_imm_u(bit, 1);
                let r = match op {
                    0x0A => self.or(c, bit),
                    0x2A => self.or(c, nbit),
                    0x4A => self.b.ins().band(c, bit),
                    0x6A => self.b.ins().band(c, nbit),
                    0x8A => self.b.ins().bxor(c, bit),
                    _ => bit,
                };
                let rc = self.ne0(r);
                self.set_flag(CC, rc);
            }
            0xCA | 0xEA => {
                let v = self.fetch16();
                let (addr, b) = (v & 0x1FFF, v >> 13);
                let a = self.k(addr);
                let m = self.read(a);
                let n = if op == 0xCA {
                    let p = self.get(VPSW);
                    let c = self.andk(p, CC);
                    let cs = self.ne0(c);
                    let set = self.ork(m, 1 << b);
                    let clr = self.andk(m, !(1u32 << b) & 0xFF);
                    self.b.ins().select(cs, set, clr)
                } else {
                    let k = self.k(1 << b);
                    self.b.ins().bxor(m, k)
                };
                self.write(a, n);
            }
            0x0B | 0x2B | 0x4B | 0x6B | 0x8B | 0xAB | 0x1B | 0x3B | 0x5B | 0x7B | 0x9B | 0xBB => {
                let kind = hi / 2;
                let off = self.fetch();
                let a = if hi & 1 == 0 {
                    self.dpk(off)
                } else {
                    let x = self.get(VX);
                    let t = self.addk(x, off);
                    self.dp(t)
                };
                let v = self.read(a);
                let r = self.shift(kind, v);
                self.write(a, r);
            }
            0x0C | 0x2C | 0x4C | 0x6C | 0x8C | 0xAC => {
                let a = self.fetch16();
                let a = self.k(a);
                let v = self.read(a);
                let r = self.shift(hi / 2, v);
                self.write(a, r);
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0x9C | 0xBC => {
                let a = self.get(VA);
                let r = self.shift(hi / 2, a);
                self.set(VA, r);
            }
            0x1D | 0x3D | 0xDC | 0xFC => {
                let reg = if op == 0x1D || op == 0x3D { VX } else { VY };
                let v = self.get(reg);
                let n = if op == 0x1D || op == 0xDC { self.addk(v, 0xFFFF_FFFF) } else { self.addk(v, 1) };
                self.set8(reg, n);
                let n = self.get(reg);
                self.nz(n);
            }
            0x1A | 0x3A => {
                let off = self.fetch();
                let ofs = self.k(off);
                let v = self.read16_dp(ofs);
                let r = if op == 0x1A { self.addk(v, 0xFFFF_FFFF) } else { self.addk(v, 1) };
                let r = self.andk(r, 0xFFFF);
                let a = self.dpk(off);
                self.write(a, r);
                let a2 = self.dpk((off + 1) & 0xFF);
                let h = self.shrk(r, 8);
                self.write(a2, h);
                let n = self.andk(r, 0x8000);
                let nc = self.ne0(n);
                self.set_flag(NN, nc);
                let zc = self.eq0(r);
                self.set_flag(ZZ, zc);
            }
            0x0D | 0x2D | 0x4D | 0x6D => {
                let v = self.get(match op {
                    0x0D => VPSW,
                    0x2D => VA,
                    0x4D => VX,
                    _ => VY,
                });
                self.push(v);
            }
            0x8E | 0xAE | 0xCE | 0xEE => {
                let v = self.pop();
                self.set(
                    match op {
                        0x8E => VPSW,
                        0xAE => VA,
                        0xCE => VX,
                        _ => VY,
                    },
                    v,
                );
            }
            0x0E | 0x4E => {
                let a = self.fetch16();
                let a = self.k(a);
                let v = self.read(a);
                let acc = self.get(VA);
                let d = self.b.ins().isub(acc, v);
                self.nz(d);
                let n = if op == 0x0E {
                    self.or(v, acc)
                } else {
                    let na = self.b.ins().bnot(acc);
                    let t = self.b.ins().band(v, na);
                    self.andk(t, 0xFF)
                };
                self.write(a, n);
            }
            0x0F => {
                let pc = self.pc;
                let h = self.k((pc >> 8) as u32);
                self.push(h);
                let l = self.k((pc & 0xFF) as u32);
                self.push(l);
                let p = self.get(VPSW);
                self.push(p);
                let p = self.get(VPSW);
                let p = self.ork(p, BB);
                let p = self.andk(p, !II & 0xFF);
                self.set(VPSW, p);
                let lo = self.peek(0xFFDE);
                let hv = self.peek(0xFFDF);
                let hv = self.shlk(hv, 8);
                let t = self.or(lo, hv);
                self.cyc(base);
                self.exit(t);
                return false;
            }
            0x10 | 0x30 | 0x50 | 0x70 | 0x90 | 0xB0 | 0xD0 | 0xF0 => {
                let (bit, set) = match op {
                    0x10 => (NN, false),
                    0x30 => (NN, true),
                    0x50 => (VV, false),
                    0x70 => (VV, true),
                    0x90 => (CC, false),
                    0xB0 => (CC, true),
                    0xD0 => (ZZ, false),
                    _ => (ZZ, true),
                };
                let t = self.flag_test(bit, set);
                return self.branch(Some(t), base, true);
            }
            0x2F => return self.branch(None, base, false),
            0x1F => {
                let a = self.fetch16();
                let x = self.get(VX);
                let a = self.addk(x, a);
                let a = self.andk(a, 0xFFFF);
                let lo = self.read(a);
                let a2 = self.addk(a, 1);
                let hv = self.read(a2);
                let hv = self.shlk(hv, 8);
                let t = self.or(lo, hv);
                self.cyc(base);
                self.exit(t);
                return false;
            }
            0x5F => {
                let a = self.fetch16();
                self.cyc(base);
                self.exit_const(a as u16);
                return false;
            }
            0x3F | 0x4F => {
                let target = if op == 0x3F { self.fetch16() } else { 0xFF00 | self.fetch() };
                let pc = self.pc;
                let h = self.k((pc >> 8) as u32);
                self.push(h);
                let l = self.k((pc & 0xFF) as u32);
                self.push(l);
                self.cyc(base);
                self.exit_const(target as u16);
                return false;
            }
            0x6F | 0x7F => {
                if op == 0x7F {
                    let p = self.pop();
                    self.set(VPSW, p);
                }
                let lo = self.pop();
                let hv = self.pop();
                let hv = self.shlk(hv, 8);
                let t = self.or(lo, hv);
                self.cyc(base);
                self.exit(t);
                return false;
            }
            0x2E | 0xDE => {
                let off = self.fetch();
                let a = if op == 0xDE {
                    let x = self.get(VX);
                    let t = self.addk(x, off);
                    self.dp(t)
                } else {
                    self.dpk(off)
                };
                let v = self.read(a);
                let acc = self.get(VA);
                let t = self.b.ins().icmp(IntCC::NotEqual, acc, v);
                return self.branch(Some(t), base, true);
            }
            0x6E => {
                let off = self.fetch();
                let a = self.dpk(off);
                let v = self.read(a);
                let v = self.addk(v, 0xFFFF_FFFF);
                let v = self.andk(v, 0xFF);
                self.write(a, v);
                // Écriture sur du code : le chemin non pris s'arrête après l'instruction (end_instruction).
                let t = self.ne0(v);
                return self.branch(Some(t), base, true);
            }
            0xFE => {
                let y = self.get(VY);
                let y = self.addk(y, 0xFFFF_FFFF);
                self.set8(VY, y);
                let y = self.get(VY);
                let t = self.ne0(y);
                return self.branch(Some(t), base, true);
            }
            0x1E | 0x3E | 0xC8 | 0x5E | 0x7E | 0xAD => {
                let v = match op {
                    0x1E | 0x5E => {
                        let a = self.fetch16();
                        let a = self.k(a);
                        self.read(a)
                    }
                    0x3E | 0x7E => {
                        let off = self.fetch();
                        let a = self.dpk(off);
                        self.read(a)
                    }
                    _ => {
                        let v = self.fetch();
                        self.k(v)
                    }
                };
                let r = self.get(if matches!(op, 0x1E | 0x3E | 0xC8) { VX } else { VY });
                self.cmp(r, v);
            }
            0x5A | 0x7A | 0x9A | 0xBA => {
                let off = self.fetch();
                let ofs = self.k(off);
                let v = self.read16_dp(ofs);
                let y = self.get(VY);
                let yh = self.shlk(y, 8);
                let a = self.get(VA);
                let ya = self.or(yh, a);
                match op {
                    0x5A => {
                        let ge = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, ya, v);
                        self.set_flag(CC, ge);
                        let r = self.b.ins().isub(ya, v);
                        let r = self.andk(r, 0xFFFF);
                        let n = self.andk(r, 0x8000);
                        let nc = self.ne0(n);
                        self.set_flag(NN, nc);
                        let zc = self.eq0(r);
                        self.set_flag(ZZ, zc);
                    }
                    0xBA => {
                        let lo = self.andk(v, 0xFF);
                        self.set(VA, lo);
                        let h = self.shrk(v, 8);
                        self.set(VY, h);
                        let n = self.andk(v, 0x8000);
                        let nc = self.ne0(n);
                        self.set_flag(NN, nc);
                        let zc = self.eq0(v);
                        self.set_flag(ZZ, zc);
                    }
                    _ => {
                        let (r, c, h, ov) = if op == 0x7A {
                            let r = self.b.ins().iadd(ya, v);
                            let c = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, r, 0xFFFF);
                            let yl = self.andk(ya, 0x0FFF);
                            let vl = self.andk(v, 0x0FFF);
                            let hs = self.b.ins().iadd(yl, vl);
                            let h = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, hs, 0x0FFF);
                            let r16 = self.andk(r, 0xFFFF);
                            let x1 = self.b.ins().bxor(ya, v);
                            let nx = self.b.ins().bnot(x1);
                            let x2 = self.b.ins().bxor(ya, r16);
                            let ov = self.b.ins().band(nx, x2);
                            (r16, c, h, ov)
                        } else {
                            let r = self.b.ins().isub(ya, v);
                            let c = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, ya, v);
                            let yl = self.andk(ya, 0x0FFF);
                            let vl = self.andk(v, 0x0FFF);
                            let h = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, yl, vl);
                            let r16 = self.andk(r, 0xFFFF);
                            let x1 = self.b.ins().bxor(ya, v);
                            let x2 = self.b.ins().bxor(ya, r16);
                            let ov = self.b.ins().band(x1, x2);
                            (r16, c, h, ov)
                        };
                        self.set_flag(CC, c);
                        self.set_flag(HH, h);
                        let ov = self.andk(ov, 0x8000);
                        let ovc = self.ne0(ov);
                        self.set_flag(VV, ovc);
                        let n = self.andk(r, 0x8000);
                        let nc = self.ne0(n);
                        self.set_flag(NN, nc);
                        let zc = self.eq0(r);
                        self.set_flag(ZZ, zc);
                        let lo = self.andk(r, 0xFF);
                        self.set(VA, lo);
                        let h = self.shrk(r, 8);
                        self.set(VY, h);
                    }
                }
            }
            0xDA => {
                let off = self.fetch();
                let a = self.get(VA);
                let y = self.get(VY);
                let d1 = self.dpk(off);
                self.write(d1, a);
                let d2 = self.dpk((off + 1) & 0xFF);
                self.write(d2, y);
            }
            0xCF => {
                let y = self.get(VY);
                let a = self.get(VA);
                let r = self.b.ins().imul(y, a);
                let lo = self.andk(r, 0xFF);
                self.set(VA, lo);
                let h = self.shrk(r, 8);
                let h = self.andk(h, 0xFF);
                self.set(VY, h);
                self.nz(h);
            }
            0x9E => {
                let (a, x, y, p) = (self.get(VA), self.get(VX), self.get(VY), self.get(VPSW));
                let s = self.sig4;
                let r = self.call(s, H_DIV, &[a, x, y, p]);
                let na = self.andk(r, 0xFF);
                let t = self.shrk(r, 8);
                let ny = self.andk(t, 0xFF);
                let np = self.shrk(r, 16);
                self.set(VA, na);
                self.set(VY, ny);
                self.set(VPSW, np);
            }
            0xDF | 0xBE => {
                let (a, p) = (self.get(VA), self.get(VPSW));
                let das = self.k((op == 0xBE) as u32);
                let s = self.sig3;
                let r = self.call(s, H_DAA, &[a, p, das]);
                let na = self.andk(r, 0xFF);
                let np = self.shrk(r, 8);
                self.set(VA, na);
                self.set(VPSW, np);
            }
            0x9F => {
                let a = self.get(VA);
                let l = self.shlk(a, 4);
                let h = self.shrk(a, 4);
                let r = self.or(l, h);
                self.set8(VA, r);
                let r = self.get(VA);
                self.nz(r);
            }
            0x20 | 0x40 | 0x60 | 0x80 | 0xA0 | 0xC0 | 0xE0 | 0xED => {
                let p = self.get(VPSW);
                let n = match op {
                    0x20 => self.andk(p, !PP & 0xFF),
                    0x40 => self.ork(p, PP),
                    0x60 => self.andk(p, !CC & 0xFF),
                    0x80 => self.ork(p, CC),
                    0xA0 => self.ork(p, II),
                    0xC0 => self.andk(p, !II & 0xFF),
                    0xE0 => self.andk(p, !(VV | HH) & 0xFF),
                    _ => self.b.ins().bxor_imm_u(p, CC as i64),
                };
                self.set(VPSW, n);
            }
            0x5D | 0x7D | 0xDD | 0xFD | 0x9D => {
                let (from, to) = match op {
                    0x5D => (VA, VX),
                    0x7D => (VX, VA),
                    0xDD => (VY, VA),
                    0xFD => (VA, VY),
                    _ => (VSP, VX),
                };
                let v = self.get(from);
                self.set(to, v);
                self.nz(v);
            }
            0xBD => {
                let x = self.get(VX);
                self.set(VSP, x);
            }
            0x8D | 0xCD | 0xE8 => {
                let v = self.fetch();
                let v = self.k(v);
                self.set(
                    match op {
                        0x8D => VY,
                        0xCD => VX,
                        _ => VA,
                    },
                    v,
                );
                self.nz(v);
            }
            0x8F => {
                let v = self.fetch();
                let off = self.fetch();
                let a = self.dpk(off);
                let v = self.k(v);
                self.write(a, v);
            }
            0xFA => {
                let s = self.fetch();
                let d = self.fetch();
                let sa = self.dpk(s);
                let v = self.read(sa);
                let da = self.dpk(d);
                self.write(da, v);
            }
            0xAF | 0xBF => {
                let x = self.get(VX);
                let a = self.dp(x);
                if op == 0xAF {
                    let v = self.get(VA);
                    self.write(a, v);
                } else {
                    let v = self.read(a);
                    self.set(VA, v);
                }
                let x = self.addk(x, 1);
                self.set8(VX, x);
                if op == 0xBF {
                    let v = self.get(VA);
                    self.nz(v);
                }
            }
            0xC4 | 0xC5 | 0xC6 | 0xC7 | 0xD4 | 0xD5 | 0xD6 | 0xD7 | 0xE4 | 0xE5 | 0xE6 | 0xE7 | 0xF4 | 0xF5 | 0xF6 | 0xF7 => {
                let a = match op & 0x1F {
                    0x04 => {
                        let off = self.fetch();
                        self.dpk(off)
                    }
                    0x05 => {
                        let a = self.fetch16();
                        self.k(a)
                    }
                    0x06 => {
                        let x = self.get(VX);
                        self.dp(x)
                    }
                    0x07 => {
                        let off = self.fetch();
                        let x = self.get(VX);
                        let t = self.addk(x, off);
                        let t = self.andk(t, 0xFF);
                        self.read16_dp(t)
                    }
                    0x14 => {
                        let off = self.fetch();
                        let x = self.get(VX);
                        let t = self.addk(x, off);
                        self.dp(t)
                    }
                    0x15 | 0x16 => {
                        let a = self.fetch16();
                        let i = self.get(if op & 0x1F == 0x15 { VX } else { VY });
                        let t = self.addk(i, a);
                        self.andk(t, 0xFFFF)
                    }
                    _ => {
                        let off = self.fetch();
                        let ofs = self.k(off);
                        let p = self.read16_dp(ofs);
                        let y = self.get(VY);
                        let t = self.b.ins().iadd(p, y);
                        self.andk(t, 0xFFFF)
                    }
                };
                if op < 0xE0 {
                    let v = self.get(VA);
                    self.write(a, v);
                } else {
                    let v = self.read(a);
                    self.set(VA, v);
                    self.nz(v);
                }
            }
            0xC9 | 0xD8 | 0xD9 | 0xCB | 0xCC | 0xDB => {
                let a = match op {
                    0xC9 | 0xCC => {
                        let a = self.fetch16();
                        self.k(a)
                    }
                    0xD8 | 0xCB => {
                        let off = self.fetch();
                        self.dpk(off)
                    }
                    0xD9 => {
                        let off = self.fetch();
                        let y = self.get(VY);
                        let t = self.addk(y, off);
                        self.dp(t)
                    }
                    _ => {
                        let off = self.fetch();
                        let x = self.get(VX);
                        let t = self.addk(x, off);
                        self.dp(t)
                    }
                };
                let v = self.get(if matches!(op, 0xC9 | 0xD8 | 0xD9) { VX } else { VY });
                self.write(a, v);
            }
            0xE9 | 0xF8 | 0xF9 | 0xEB | 0xEC | 0xFB => {
                let a = match op {
                    0xE9 | 0xEC => {
                        let a = self.fetch16();
                        self.k(a)
                    }
                    0xF8 | 0xEB => {
                        let off = self.fetch();
                        self.dpk(off)
                    }
                    0xF9 => {
                        let off = self.fetch();
                        let y = self.get(VY);
                        let t = self.addk(y, off);
                        self.dp(t)
                    }
                    _ => {
                        let off = self.fetch();
                        let x = self.get(VX);
                        let t = self.addk(x, off);
                        self.dp(t)
                    }
                };
                let v = self.read(a);
                self.set(if matches!(op, 0xE9 | 0xF8 | 0xF9) { VX } else { VY }, v);
                self.nz(v);
            }
            0xEF | 0xFF => {
                let one = self.k(1);
                self.b.ins().istore8(MemFlagsData::trusted(), one, self.ctx, o::HALTED);
                self.cyc(base);
                let pc = self.pc;
                self.exit_const(pc);
                return false;
            }
            _ => {}
        }
        self.cyc(base);
        true
    }
}
