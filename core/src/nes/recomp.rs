//! Recompilateur du 6502 : un bloc (jusqu'au prochain saut, ou `MAX_INSTRUCTIONS`) devient une fonction en
//! code machine. Registres en variables de Cranelift, rangés aux sorties ; page zéro et pile lues
//! directement, le reste par le runtime, qui connaît les cycles déjà passés (`cyc`) pour mettre le PPU à
//! l'heure. Mêmes cycles que l'interpréteur de référence (cpu.rs).
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::cpu::{self, offsets as o, Mode, Op, CF, DF, IF, NF, VF, ZF};

pub const MAX_INSTRUCTIONS: usize = 32;
pub const H_READ: usize = 0;
pub const H_WRITE: usize = 1;

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Fin du code lu (adresse qui suit le dernier octet).
    pub end: u32,
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    ram: Value,
    a: Variable,
    x: Variable,
    y: Variable,
    s: Variable,
    /// C, I, D, V à leur place ; N : bit 7 de `n` ; Z : `z` nul.
    p: Variable,
    n: Variable,
    z: Variable,
    cyc: Variable,
    sig_r: SigRef,
    sig_w: SigRef,
}

pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u16) -> u8, start: u16, limit: usize) -> Built {
    let cc = isa.default_call_conv();
    let mut sig = Signature::new(cc);
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let mk = |b: &mut FunctionBuilder, n: usize| {
        let mut s = Signature::new(cc);
        s.params.push(AbiParam::new(I64));
        for _ in 0..n {
            s.params.push(AbiParam::new(I32));
        }
        s.returns.push(AbiParam::new(I32));
        b.import_signature(s)
    };
    let (sig_r, sig_w) = (mk(&mut b, 1), mk(&mut b, 2));
    let [a, x, y, s, p, n, z, cyc]: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let fl = MemFlagsData::trusted();
    let ram = b.ins().load(I64, fl, ctx, o::RAM);
    for (v, off) in [(a, o::A), (x, o::X), (y, o::Y), (s, o::S), (p, o::P)] {
        let t = b.ins().uload8(I32, fl, ctx, off);
        b.def_var(v, t);
    }
    let pv = b.use_var(p);
    b.def_var(n, pv);
    let zf = b.ins().band_imm_u(pv, ZF as i64);
    let nz = b.ins().bxor_imm_u(zf, ZF as i64);
    b.def_var(z, nz);
    let zero = b.ins().iconst(I32, 0);
    b.def_var(cyc, zero);
    let mut e = Emitter { b, ctx, ram, a, x, y, s, p, n, z, cyc, sig_r, sig_w };
    let mut pc = start;
    let mut count = 0;
    let mut end = start as u32;
    loop {
        if count >= limit {
            e.exit_const(pc);
            break;
        }
        let (op, m) = cpu::decode(code(pc));
        let l = cpu::len(m);
        let b1 = if l > 1 { code(pc.wrapping_add(1)) } else { 0 };
        let b2 = if l > 2 { code(pc.wrapping_add(2)) } else { 0 };
        end = end.max(pc as u32 + l as u32);
        count += 1;
        let next = pc.wrapping_add(l);
        if !e.instr(op, m, b1, b2, next) {
            break;
        }
        pc = next;
    }
    let Emitter { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count, end }
}

impl Emitter<'_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn get(&mut self, v: Variable) -> Value {
        self.b.use_var(v)
    }
    fn set(&mut self, var: Variable, v: Value) {
        self.b.def_var(var, v);
    }
    fn and(&mut self, v: Value, m: u32) -> Value {
        self.b.ins().band_imm_u(v, m as i64)
    }
    fn add(&mut self, v: Value, n: i32) -> Value {
        self.b.ins().iadd_imm_s(v, n as i64)
    }
    fn cond(&mut self, cc: IntCC, v: Value, n: u32) -> Value {
        let c = self.b.ins().icmp_imm_u(cc, v, n as i64);
        self.b.ins().uextend(I32, c)
    }
    /// N et Z du résultat `v` (8 bits).
    fn nz(&mut self, v: Value) {
        self.set(self.n, v);
        self.set(self.z, v);
    }
    /// Drapeau de `p` (0 ou 1 dans `on`).
    fn flag(&mut self, f: u8, on: Value) {
        let p = self.get(self.p);
        let p = self.and(p, !f as u32);
        let t = self.b.ins().ishl_imm_u(on, f.trailing_zeros() as i64);
        let p = self.b.ins().bor(p, t);
        self.set(self.p, p);
    }
    fn packed_p(&mut self) -> Value {
        let p = self.get(self.p);
        let p = self.and(p, (CF | IF | DF | VF) as u32);
        let n = self.get(self.n);
        let n = self.and(n, NF as u32);
        let z = self.get(self.z);
        let z = self.cond(IntCC::Equal, z, 0);
        let z = self.b.ins().ishl_imm_u(z, 1);
        let p = self.b.ins().bor(p, n);
        self.b.ins().bor(p, z)
    }
    fn unpack_p(&mut self, v: Value) {
        let v = self.and(v, 0xCF);
        self.set(self.p, v);
        self.set(self.n, v);
        let z = self.and(v, ZF as u32);
        let z = self.b.ins().bxor_imm_u(z, ZF as i64);
        self.set(self.z, z);
    }
    fn cyc_add(&mut self, n: u32) {
        let c = self.get(self.cyc);
        let c = self.add(c, n as i32);
        self.set(self.cyc, c);
    }
    fn exit(&mut self, pc: Value) {
        let fl = MemFlagsData::trusted();
        for (v, off) in [(self.a, o::A), (self.x, o::X), (self.y, o::Y), (self.s, o::S)] {
            let t = self.get(v);
            self.b.ins().istore8(fl, t, self.ctx, off);
        }
        let p = self.packed_p();
        self.b.ins().istore8(fl, p, self.ctx, o::P);
        self.b.ins().istore16(fl, pc, self.ctx, o::PC);
        let c = self.get(self.cyc);
        self.b.ins().return_(&[c]);
    }
    fn exit_const(&mut self, pc: u16) {
        let pc = self.k(pc as u32);
        self.exit(pc);
    }
    /// Cycles à l'accès en cours (dernier cycle de l'instruction, déjà comptée).
    fn note_cyc(&mut self) {
        let c = self.get(self.cyc);
        let c = self.add(c, -1);
        self.b.ins().store(MemFlagsData::trusted(), c, self.ctx, o::CYC);
    }
    fn helper(&mut self, i: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * i as i32)
    }
    /// Lecture en RAM interne (`a` < 0x800).
    fn ram8(&mut self, a: Value) -> Value {
        let a = self.b.ins().uextend(I64, a);
        let p = self.b.ins().iadd(self.ram, a);
        self.b.ins().uload8(I32, MemFlagsData::trusted(), p, 0)
    }
    fn read(&mut self, a: Value) -> Value {
        let f = self.helper(H_READ);
        let c = self.b.ins().call_indirect(self.sig_r, f, &[self.ctx, a]);
        self.b.inst_results(c)[0]
    }
    /// Rend le drapeau « fin de bloc demandée ».
    fn write(&mut self, a: Value, v: Value) -> Value {
        let f = self.helper(H_WRITE);
        let c = self.b.ins().call_indirect(self.sig_w, f, &[self.ctx, a, v]);
        self.b.inst_results(c)[0]
    }
    fn push(&mut self, v: Value) {
        let s = self.get(self.s);
        let a = self.b.ins().bor_imm_u(s, 0x100);
        self.write(a, v);
        let s = self.add(s, -1);
        let s = self.and(s, 0xFF);
        self.set(self.s, s);
    }
    fn pull(&mut self) -> Value {
        let s = self.get(self.s);
        let s = self.add(s, 1);
        let s = self.and(s, 0xFF);
        self.set(self.s, s);
        let a = self.b.ins().bor_imm_u(s, 0x100);
        self.ram8(a)
    }
    fn zp16(&mut self, z: Value) -> Value {
        let lo = self.ram8(z);
        let z1 = self.add(z, 1);
        let z1 = self.and(z1, 0xFF);
        let hi = self.ram8(z1);
        let hi = self.b.ins().ishl_imm_u(hi, 8);
        self.b.ins().bor(lo, hi)
    }
    fn adc(&mut self, v: Value) {
        let a = self.get(self.a);
        let p = self.get(self.p);
        let c = self.and(p, 1);
        let r = self.b.ins().iadd(a, v);
        let r = self.b.ins().iadd(r, c);
        let co = self.b.ins().ushr_imm_u(r, 8);
        self.flag(CF, co);
        let t = self.b.ins().bxor(a, r);
        let u = self.b.ins().bxor(v, r);
        let t = self.b.ins().band(t, u);
        let t = self.b.ins().ushr_imm_u(t, 7);
        let t = self.and(t, 1);
        self.flag(VF, t);
        let r = self.and(r, 0xFF);
        self.set(self.a, r);
        self.nz(r);
    }
    fn sbc(&mut self, v: Value) {
        let v = self.b.ins().bxor_imm_u(v, 0xFF);
        self.adc(v);
    }
    fn cmp(&mut self, r: Value, v: Value) {
        let c = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, v);
        let c = self.b.ins().uextend(I32, c);
        self.flag(CF, c);
        let d = self.b.ins().isub(r, v);
        let d = self.and(d, 0xFF);
        self.nz(d);
    }
    fn load(&mut self, var: Variable, v: Value) {
        self.set(var, v);
        self.nz(v);
    }
    fn logic(&mut self, o: Op, v: Value) {
        let a = self.get(self.a);
        let r = match o {
            Op::Ora => self.b.ins().bor(a, v),
            Op::And => self.b.ins().band(a, v),
            _ => self.b.ins().bxor(a, v),
        };
        self.load(self.a, r);
    }
    fn shift(&mut self, o: Op, v: Value) -> Value {
        let left = matches!(o, Op::Asl | Op::Rol | Op::Slo | Op::Rla);
        let p = self.get(self.p);
        let c = self.and(p, 1);
        let (r, co) = if left {
            let r = self.b.ins().ishl_imm_u(v, 1);
            let co = self.b.ins().ushr_imm_u(v, 7);
            (r, co)
        } else {
            let r = self.b.ins().ushr_imm_u(v, 1);
            let co = self.and(v, 1);
            (r, co)
        };
        let r = match o {
            Op::Rol | Op::Rla => self.b.ins().bor(r, c),
            Op::Ror | Op::Rra => {
                let c = self.b.ins().ishl_imm_u(c, 7);
                self.b.ins().bor(r, c)
            }
            _ => r,
        };
        let r = self.and(r, 0xFF);
        self.flag(CF, co);
        self.nz(r);
        r
    }

    /// Une instruction ; faux si elle termine le bloc.
    fn instr(&mut self, op: Op, m: Mode, b1: u8, b2: u8, next: u16) -> bool {
        let (base, penalty) = cpu::cycles(op, m);
        self.cyc_add(base);
        let abs = u16::from_le_bytes([b1, b2]);
        // Adresse constante (page zéro, absolue) ou calculée.
        let mut zp = false;
        let ea = match m {
            Mode::Zp => {
                zp = true;
                self.k(b1 as u32)
            }
            Mode::Zpx | Mode::Zpy => {
                zp = true;
                let i = self.get(if m == Mode::Zpx { self.x } else { self.y });
                let t = self.add(i, b1 as i32);
                self.and(t, 0xFF)
            }
            Mode::Abs => {
                zp = abs < 0x800;
                self.k(abs as u32)
            }
            Mode::Abx | Mode::Aby | Mode::Iny => {
                let i = self.get(if m == Mode::Abx { self.x } else { self.y });
                let b = if m == Mode::Iny {
                    let z = self.k(b1 as u32);
                    self.zp16(z)
                } else {
                    self.k(abs as u32)
                };
                let t = self.b.ins().iadd(b, i);
                if penalty {
                    let x = self.b.ins().bxor(t, b);
                    let x = self.b.ins().ushr_imm_u(x, 8);
                    let x = self.cond(IntCC::NotEqual, x, 0);
                    let c = self.get(self.cyc);
                    let c = self.b.ins().iadd(c, x);
                    self.set(self.cyc, c);
                }
                self.and(t, 0xFFFF)
            }
            Mode::Inx => {
                let x = self.get(self.x);
                let z = self.add(x, b1 as i32);
                let z = self.and(z, 0xFF);
                self.zp16(z)
            }
            _ => self.k(abs as u32),
        };
        let memory = !matches!(m, Mode::Imp | Mode::Acc | Mode::Imm | Mode::Rel);
        if memory || matches!(op, Op::Brk | Op::Php | Op::Pha) {
            self.note_cyc();
        }
        let reads = memory && !cpu::is_store(op) && !matches!(op, Op::Jmp | Op::Jsr);
        let v = if m == Mode::Imm {
            self.k(b1 as u32)
        } else if reads {
            if zp {
                self.ram8(ea)
            } else {
                self.read(ea)
            }
        } else {
            self.k(0)
        };
        let mut stop = None;
        match op {
            Op::Ora | Op::And | Op::Eor => self.logic(op, v),
            Op::Adc => self.adc(v),
            Op::Sbc => self.sbc(v),
            Op::Cmp | Op::Cpx | Op::Cpy => {
                let r = match op {
                    Op::Cmp => self.a,
                    Op::Cpx => self.x,
                    _ => self.y,
                };
                let r = self.get(r);
                self.cmp(r, v);
            }
            Op::Lda => self.load(self.a, v),
            Op::Ldx => self.load(self.x, v),
            Op::Ldy => self.load(self.y, v),
            Op::Lax => {
                self.load(self.a, v);
                self.set(self.x, v);
            }
            Op::Sta | Op::Stx | Op::Sty | Op::Sax => {
                let r = match op {
                    Op::Sta | Op::Sax => self.get(self.a),
                    Op::Stx => self.get(self.x),
                    _ => self.get(self.y),
                };
                let r = if op == Op::Sax {
                    let x = self.get(self.x);
                    self.b.ins().band(r, x)
                } else {
                    r
                };
                stop = Some(self.write(ea, r));
            }
            Op::Bit => {
                let a = self.get(self.a);
                let z = self.b.ins().band(a, v);
                self.set(self.z, z);
                self.set(self.n, v);
                let t = self.b.ins().ushr_imm_u(v, 6);
                let t = self.and(t, 1);
                self.flag(VF, t);
            }
            Op::Asl | Op::Rol | Op::Lsr | Op::Ror | Op::Slo | Op::Rla | Op::Sre | Op::Rra => {
                let src = if m == Mode::Acc { self.get(self.a) } else { v };
                let r = self.shift(op, src);
                if m == Mode::Acc {
                    self.set(self.a, r);
                } else {
                    stop = Some(self.write(ea, r));
                }
                match op {
                    Op::Slo => self.logic(Op::Ora, r),
                    Op::Rla => self.logic(Op::And, r),
                    Op::Sre => self.logic(Op::Eor, r),
                    Op::Rra => self.adc(r),
                    _ => {}
                }
            }
            Op::Dec | Op::Inc | Op::Dcp | Op::Isb => {
                let r = self.add(v, if matches!(op, Op::Dec | Op::Dcp) { -1 } else { 1 });
                let r = self.and(r, 0xFF);
                stop = Some(self.write(ea, r));
                match op {
                    Op::Dcp => {
                        let a = self.get(self.a);
                        self.cmp(a, r);
                    }
                    Op::Isb => self.sbc(r),
                    _ => self.nz(r),
                }
            }
            Op::Anc => {
                self.logic(Op::And, v);
                let a = self.get(self.a);
                let c = self.b.ins().ushr_imm_u(a, 7);
                self.flag(CF, c);
            }
            Op::Alr => {
                let a = self.get(self.a);
                let t = self.b.ins().band(a, v);
                let r = self.shift(Op::Lsr, t);
                self.set(self.a, r);
            }
            Op::Arr => {
                let a = self.get(self.a);
                let t = self.b.ins().band(a, v);
                let t = self.b.ins().ushr_imm_u(t, 1);
                let p = self.get(self.p);
                let c = self.and(p, 1);
                let c = self.b.ins().ishl_imm_u(c, 7);
                let r = self.b.ins().bor(t, c);
                self.load(self.a, r);
                let b6 = self.b.ins().ushr_imm_u(r, 6);
                let b6 = self.and(b6, 1);
                self.flag(CF, b6);
                let b5 = self.b.ins().ushr_imm_u(r, 5);
                let b5 = self.and(b5, 1);
                let x = self.b.ins().bxor(b6, b5);
                self.flag(VF, x);
            }
            Op::Sbx => {
                let a = self.get(self.a);
                let x = self.get(self.x);
                let t = self.b.ins().band(a, x);
                self.cmp(t, v);
                let d = self.b.ins().isub(t, v);
                let d = self.and(d, 0xFF);
                self.set(self.x, d);
            }
            Op::Brk => {
                let r = next.wrapping_add(1);
                for b in [r >> 8, r & 0xFF] {
                    let b = self.k(b as u32);
                    self.push(b);
                }
                let p = self.packed_p();
                let p = self.b.ins().bor_imm_u(p, 0x30);
                self.push(p);
                let one = self.k(1);
                self.flag(IF, one);
                let (l, h) = (self.k(0xFFFE), self.k(0xFFFF));
                let lo = self.read(l);
                let hi = self.read(h);
                let hi = self.b.ins().ishl_imm_u(hi, 8);
                let pc = self.b.ins().bor(lo, hi);
                self.exit(pc);
                return false;
            }
            Op::Jsr => {
                let r = next.wrapping_sub(1);
                for b in [r >> 8, r & 0xFF] {
                    let b = self.k(b as u32);
                    self.push(b);
                }
                self.exit(ea);
                return false;
            }
            Op::Rts | Op::Rti => {
                if op == Op::Rti {
                    let p = self.pull();
                    self.unpack_p(p);
                }
                let lo = self.pull();
                let hi = self.pull();
                let hi = self.b.ins().ishl_imm_u(hi, 8);
                let pc = self.b.ins().bor(lo, hi);
                let pc = if op == Op::Rts { self.add(pc, 1) } else { pc };
                self.exit(pc);
                return false;
            }
            Op::Jmp => {
                let pc = if m == Mode::Ind {
                    let h = self.k(((abs & 0xFF00) | (abs as u8).wrapping_add(1) as u16) as u32);
                    let lo = self.read(ea);
                    let hi = self.read(h);
                    let hi = self.b.ins().ishl_imm_u(hi, 8);
                    self.b.ins().bor(lo, hi)
                } else {
                    ea
                };
                self.exit(pc);
                return false;
            }
            Op::Php => {
                let p = self.packed_p();
                let p = self.b.ins().bor_imm_u(p, 0x30);
                self.push(p);
            }
            Op::Pha => {
                let a = self.get(self.a);
                self.push(a);
            }
            Op::Plp => {
                let p = self.pull();
                self.unpack_p(p);
                // Interruptions peut-être permises : examinées avant l'instruction suivante.
                self.exit_const(next);
                return false;
            }
            Op::Pla => {
                let v = self.pull();
                self.load(self.a, v);
            }
            Op::Dey | Op::Dex | Op::Iny | Op::Inx => {
                let r = if matches!(op, Op::Dey | Op::Iny) { self.y } else { self.x };
                let t = self.get(r);
                let t = self.add(t, if matches!(op, Op::Dey | Op::Dex) { -1 } else { 1 });
                let t = self.and(t, 0xFF);
                self.load(r, t);
            }
            Op::Tay | Op::Tax | Op::Tya | Op::Txa | Op::Tsx | Op::Txs => {
                let (from, to) = match op {
                    Op::Tay => (self.a, self.y),
                    Op::Tax => (self.a, self.x),
                    Op::Tya => (self.y, self.a),
                    Op::Txa => (self.x, self.a),
                    Op::Tsx => (self.s, self.x),
                    _ => (self.x, self.s),
                };
                let t = self.get(from);
                self.set(to, t);
                if op != Op::Txs {
                    self.nz(t);
                }
            }
            Op::Nop => {}
            Op::Kil => {
                let one = self.k(1);
                self.b.ins().istore8(MemFlagsData::trusted(), one, self.ctx, o::JAMMED);
                self.exit_const(next.wrapping_sub(1));
                return false;
            }
            Op::Flag(f, on) => {
                let t = self.k(on as u32);
                self.flag(f, t);
                if f == IF && !on {
                    self.exit_const(next);
                    return false;
                }
            }
            Op::Branch(f, on) => {
                let c = match f {
                    NF => {
                        let n = self.get(self.n);
                        self.and(n, 0x80)
                    }
                    ZF => {
                        let z = self.get(self.z);
                        self.cond(IntCC::Equal, z, 0)
                    }
                    _ => {
                        let p = self.get(self.p);
                        self.and(p, f as u32)
                    }
                };
                let (yes, no) = (self.b.create_block(), self.b.create_block());
                self.b.ins().brif(c, if on { yes } else { no }, &[], if on { no } else { yes }, &[]);
                self.b.switch_to_block(yes);
                let t = next.wrapping_add(b1 as i8 as u16);
                let before = self.get(self.cyc);
                self.cyc_add(1 + ((t ^ next) & 0xFF00 != 0) as u32);
                self.exit_const(t);
                self.b.switch_to_block(no);
                self.set(self.cyc, before);
                self.exit_const(next);
                return false;
            }
        }
        if let Some(stop) = stop {
            let (out, cont) = (self.b.create_block(), self.b.create_block());
            self.b.ins().brif(stop, out, &[], cont, &[]);
            self.b.switch_to_block(out);
            self.exit_const(next);
            self.b.switch_to_block(cont);
        }
        true
    }
}
