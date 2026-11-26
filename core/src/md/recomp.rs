//! Recompilateur du 68000 : un bloc d'instructions (jusqu'au prochain saut, appel, retour, exception ou
//! changement de SR ; `MAX_INSTRUCTIONS` au plus) devient une fonction en code machine de l'appareil.
//!
//! - D0-D7, A0-A7 et SR dans des variables de Cranelift, lus Ã  l'entrÃ©e et rangÃ©s Ã  chaque sortie ; les
//!   drapeaux sont calculÃ©s Ã  chaque instruction et Cranelift supprime ceux qui ne servent pas.
//! - Les accÃ¨s mÃ©moire passent par le runtime (tableau `helpers` de l'Ã©tat du processeur). Une Ã©criture qui
//!   demande une synchronisation (bus du Z80, DMA, code modifiÃ©) termine le bloc.
//! - Les opÃ©rations rares et longues (division, BCD, dÃ©calages, exceptions, SR) appellent des routines du
//!   runtime partagÃ©es avec l'interprÃ©teur de rÃ©fÃ©rence (m68k.rs), qui ne sert qu'aux essais.
//! - Le bloc rend ses cycles, comptÃ©s comme l'interprÃ©teur (vÃ©rifiÃ© bloc par bloc avec `--verify`).
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::m68k::offsets as o;

pub const MAX_INSTRUCTIONS: usize = 48;

pub const H_READ8: usize = 0;
pub const H_READ16: usize = 1;
pub const H_WRITE8: usize = 2;
pub const H_WRITE16: usize = 3;
/// (machine, vecteur) â†’ cycles ; Ã©tat rangÃ©, PC empilÃ© = PC rangÃ©.
pub const H_EXCEPTION: usize = 4;
/// (machine, rx | signÃ© << 8, diviseur) â†’ cycles | exception << 16.
pub const H_DIVIDE: usize = 5;
/// (genre | gauche << 2 | taille << 3, valeur, nombre, SR) â†’ valeur | SR << 32.
pub const H_SHIFT: usize = 6;
/// (addition, d, s, SR) â†’ rÃ©sultat | SR << 16.
pub const H_BCD: usize = 7;
/// (machine, SR) : Ã©criture de SR (changement de pile Ã©ventuel).
pub const H_SET_SR: usize = 8;
/// (machine, SR) : STOP.
pub const H_STOP: usize = 9;
/// (machine) : RTE.
pub const H_RTE: usize = 10;

const XF: u32 = 0x10;
const NF: u32 = 0x08;
const ZF: u32 = 0x04;
const VF: u32 = 0x02;
const CF: u32 = 0x01;

fn mask(size: u32) -> u32 {
    match size {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => 0xFFFF_FFFF,
    }
}
fn msb(size: u32) -> u32 {
    match size {
        1 => 0x80,
        2 => 0x8000,
        _ => 0x8000_0000,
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
    /// Adresses oÃ¹ l'exÃ©cution peut se poursuivre (traduction d'avance Ã  l'import).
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
    Imm(Value),
}

/// Traduit le bloc qui commence en `start` ; `code` lit les mots de 16 bits du programme.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u16, start: u32, limit: usize) -> Built {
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
    let sr = b.declare_var(I32);
    let cyc = b.declare_var(I32);
    let mut e = Emitter { b, code, ctx, d, a, sr, cyc, sig_c0, sig_c1, sig_c2, sig_shift, sig_bcd, pc: start, write_flag: None, successors: Vec::new() };
    e.load_state();
    let zero = e.k(0);
    e.b.def_var(e.cyc, zero);

    let mut count = 0;
    let mut end = start;
    loop {
        if count >= limit {
            let pc = e.pc;
            e.successors.push(pc);
            e.exit_const(pc);
            break;
        }
        let op = e.fetch16();
        count += 1;
        let open = e.instr(op);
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
    sr: Variable,
    cyc: Variable,
    sig_c0: SigRef,
    sig_c1: SigRef,
    sig_c2: SigRef,
    sig_shift: SigRef,
    sig_bcd: SigRef,
    /// Adresse du prochain mot Ã  lire (pendant la traduction).
    pc: u32,
    /// Ã‰critures de l'instruction en cours : non nul si une synchronisation est demandÃ©e.
    write_flag: Option<Value>,
    successors: Vec<u32>,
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
    fn cyc_add(&mut self, n: u32) {
        if n == 0 {
            return;
        }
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
        self.b.def_var(self.d[r], v);
    }
    fn geta(&mut self, r: usize) -> Value {
        self.b.use_var(self.a[r])
    }
    fn seta(&mut self, r: usize, v: Value) {
        self.b.def_var(self.a[r], v);
    }
    fn getsr(&mut self) -> Value {
        self.b.use_var(self.sr)
    }
    fn setsr(&mut self, v: Value) {
        self.b.def_var(self.sr, v);
    }
    /// Dn modifiÃ© sur `size` octets (le reste gardÃ©).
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

    // --- Ã‰tat, sorties ---

    fn load_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            let v = self.b.ins().load(I32, fl, self.ctx, o::D + 4 * r as i32);
            self.b.def_var(self.d[r], v);
            let v = self.b.ins().load(I32, fl, self.ctx, o::A + 4 * r as i32);
            self.b.def_var(self.a[r], v);
        }
        let v = self.b.ins().uload16(I32, fl, self.ctx, o::SR);
        self.b.def_var(self.sr, v);
    }
    fn store_state(&mut self) {
        let fl = MemFlagsData::trusted();
        for r in 0..8 {
            let v = self.b.use_var(self.d[r]);
            self.b.ins().store(fl, v, self.ctx, o::D + 4 * r as i32);
            let v = self.b.use_var(self.a[r]);
            self.b.ins().store(fl, v, self.ctx, o::A + 4 * r as i32);
        }
        let v = self.b.use_var(self.sr);
        self.b.ins().istore16(fl, v, self.ctx, o::SR);
    }
    fn store_pc(&mut self, pc: Value) {
        self.b.ins().store(MemFlagsData::trusted(), pc, self.ctx, o::PC);
    }
    fn ret(&mut self) {
        let c = self.b.use_var(self.cyc);
        self.b.ins().return_(&[c]);
    }
    fn exit(&mut self, pc: Value) {
        self.store_state();
        self.store_pc(pc);
        self.ret();
    }
    fn exit_const(&mut self, pc: u32) {
        let p = self.k(pc);
        self.store_state();
        self.store_pc(p);
        self.ret();
    }
    /// Sortie avec le PC laissÃ© par le runtime.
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
    /// Appel du runtime avec l'Ã©tat rangÃ© (PC = `pc`) puis relu.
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
    /// Exception `vector` (PC empilÃ© : `pc`) ; termine le bloc.
    fn exception(&mut self, vector: u32, pc: u32) {
        let v = self.k(vector);
        let sig = self.sig_c1;
        let c = self.sync_call(sig, H_EXCEPTION, &[v], pc);
        self.cyc_add_v(c);
        self.exit_keep_pc();
    }

    fn rd(&mut self, size: u32, addr: Value) -> Value {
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
    fn wr(&mut self, size: u32, addr: Value, v: Value) {
        let ctx = self.ctx;
        let sig = self.sig_c2;
        let flag = match size {
            1 => self.call(sig, H_WRITE8, &[ctx, addr, v]),
            2 => self.call(sig, H_WRITE16, &[ctx, addr, v]),
            _ => {
                let hi = self.shrk(v, 16);
                let f1 = self.call(sig, H_WRITE16, &[ctx, addr, hi]);
                let a2 = self.addk(addr, 2);
                let f2 = self.call(sig, H_WRITE16, &[ctx, a2, v]);
                self.or(f1, f2)
            }
        };
        self.write_flag = Some(match self.write_flag {
            Some(prev) => self.b.ins().bor(prev, flag),
            None => flag,
        });
    }
    fn push32(&mut self, v: Value) {
        let sp = self.geta(7);
        let sp = self.addk(sp, (-4i32) as u32);
        self.seta(7, sp);
        self.wr(4, sp, v);
    }
    fn pop16(&mut self) -> Value {
        let sp = self.geta(7);
        let v = self.rd(2, sp);
        let sp = self.addk(sp, 2);
        self.seta(7, sp);
        v
    }
    fn pop32(&mut self) -> Value {
        let sp = self.geta(7);
        let v = self.rd(4, sp);
        let sp = self.addk(sp, 4);
        self.seta(7, sp);
        v
    }

    // --- OpÃ©randes ---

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
        match mode {
            0 => Ea::D(r),
            1 => Ea::A(r),
            2 => Ea::Mem(self.geta(r)),
            3 => {
                let a = self.geta(r);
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
                    Ea::Mem(self.k(v))
                }
                1 => {
                    let v = self.fetch32();
                    Ea::Mem(self.k(v))
                }
                2 => {
                    let pc = self.pc;
                    let d = self.fetch16() as i16 as i32 as u32;
                    Ea::Mem(self.k(pc.wrapping_add(d)))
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
            Ea::Mem(a) => {
                self.cyc_add(if size == 4 { 8 } else { 4 });
                self.rd(size, a)
            }
        }
    }

    fn write(&mut self, ea: Ea, size: u32, v: Value) {
        match ea {
            Ea::D(r) => self.setd_sized(r, v, size),
            Ea::A(r) => {
                let s = self.sext(v, size);
                self.seta(r, s);
            }
            Ea::Imm(_) => {}
            Ea::Mem(a) => {
                self.cyc_add(if size == 4 { 8 } else { 4 });
                self.wr(size, a, v);
            }
        }
    }

    // --- Drapeaux ---

    /// SR = (SR & !clear) | add.
    fn set_flags(&mut self, clear: u32, add: Value) {
        let sr = self.getsr();
        let kept = self.andk(sr, !clear & 0xFFFF);
        let n = self.or(kept, add);
        self.setsr(n);
    }
    fn flag01(&mut self, bit: u32) -> Value {
        let sr = self.getsr();
        let v = self.andk(sr, bit);
        self.ne0(v)
    }
    fn nz(&mut self, v: Value, size: u32) {
        let t = self.andk(v, msb(size));
        let n = self.ne0(t);
        let n = self.shlk(n, 3);
        let m = self.andk(v, mask(size));
        let z = self.eq0(m);
        let z = self.shlk(z, 2);
        let add = self.or(n, z);
        self.set_flags(NF | ZF | VF | CF, add);
    }

    fn add(&mut self, d: Value, s: Value, size: u32, x: Option<Value>, addx: bool) -> Value {
        let m = mask(size);
        let d = self.andk(d, m);
        let s = self.andk(s, m);
        let d64 = self.b.ins().uextend(I64, d);
        let s64 = self.b.ins().uextend(I64, s);
        let mut r64 = self.b.ins().iadd(d64, s64);
        if let Some(x) = x {
            let x64 = self.b.ins().uextend(I64, x);
            r64 = self.b.ins().iadd(r64, x64);
        }
        let r = self.b.ins().ireduce(I32, r64);
        let r = self.andk(r, m);
        let mk = self.b.ins().iconst(I64, m as i64);
        let c = self.b.ins().icmp(IntCC::UnsignedGreaterThan, r64, mk);
        let c = self.b01(c);
        let sr_ = self.b.ins().bxor(s, r);
        let dr = self.b.ins().bxor(d, r);
        let vv = self.b.ins().band(sr_, dr);
        let vv = self.andk(vv, msb(size));
        let v = self.ne0(vv);
        let mut z = self.eq0(r);
        if addx {
            let oz = self.flag01(ZF);
            z = self.b.ins().band(z, oz);
        }
        let nb = self.andk(r, msb(size));
        let n = self.ne0(nb);
        let cx = self.shlk(c, 4);
        let cx = self.or(cx, c);
        let v = self.shlk(v, 1);
        let z = self.shlk(z, 2);
        let n = self.shlk(n, 3);
        let t = self.or(cx, v);
        let t = self.or(t, z);
        let add = self.or(t, n);
        self.set_flags(XF | NF | ZF | VF | CF, add);
        r
    }

    fn sub(&mut self, d: Value, s: Value, size: u32, x: Option<Value>, subx: bool, cmp: bool) -> Value {
        let m = mask(size);
        let d = self.andk(d, m);
        let s = self.andk(s, m);
        let mut r = self.b.ins().isub(d, s);
        let d64 = self.b.ins().uextend(I64, d);
        let mut s64 = self.b.ins().uextend(I64, s);
        if let Some(x) = x {
            r = self.b.ins().isub(r, x);
            let x64 = self.b.ins().uextend(I64, x);
            s64 = self.b.ins().iadd(s64, x64);
        }
        let r = self.andk(r, m);
        let c = self.b.ins().icmp(IntCC::UnsignedGreaterThan, s64, d64);
        let c = self.b01(c);
        let sd = self.b.ins().bxor(s, d);
        let rd = self.b.ins().bxor(r, d);
        let vv = self.b.ins().band(sd, rd);
        let vv = self.andk(vv, msb(size));
        let v = self.ne0(vv);
        let mut z = self.eq0(r);
        if subx {
            let oz = self.flag01(ZF);
            z = self.b.ins().band(z, oz);
        }
        let nb = self.andk(r, msb(size));
        let n = self.ne0(nb);
        let keep_x = if cmp {
            let sr = self.getsr();
            self.andk(sr, XF)
        } else {
            self.shlk(c, 4)
        };
        let v = self.shlk(v, 1);
        let z = self.shlk(z, 2);
        let n = self.shlk(n, 3);
        let t = self.or(keep_x, c);
        let t = self.or(t, v);
        let t = self.or(t, z);
        let add = self.or(t, n);
        self.set_flags(XF | NF | ZF | VF | CF, add);
        r
    }

    /// Condition `c` : 0 ou 1.
    fn cond(&mut self, c: u16) -> Value {
        let sr = self.getsr();
        let bit = |e: &mut Self, sh: u32| {
            let t = e.shrk(sr, sh);
            e.andk(t, 1)
        };
        match c {
            0 => self.k(1),
            1 => self.k(0),
            2 => {
                let t = self.andk(sr, CF | ZF);
                self.eq0(t)
            }
            3 => {
                let t = self.andk(sr, CF | ZF);
                self.ne0(t)
            }
            4 => {
                let t = self.andk(sr, CF);
                self.eq0(t)
            }
            5 => bit(self, 0),
            6 => {
                let t = self.andk(sr, ZF);
                self.eq0(t)
            }
            7 => bit(self, 2),
            8 => {
                let t = self.andk(sr, VF);
                self.eq0(t)
            }
            9 => bit(self, 1),
            10 => {
                let t = self.andk(sr, NF);
                self.eq0(t)
            }
            11 => bit(self, 3),
            12 | 13 | 14 | 15 => {
                let n = bit(self, 3);
                let v = bit(self, 1);
                let nv = self.b.ins().bxor(n, v);
                match c {
                    12 => self.eq0(nv),
                    13 => nv,
                    _ => {
                        let z = bit(self, 2);
                        let t = self.or(z, nv);
                        if c == 14 {
                            self.eq0(t)
                        } else {
                            t
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    // --- Instructions ---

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
                } else {
                    let dst = self.ea(dmode, rx as u16, size);
                    self.write(dst, size, v);
                    self.nz(v, size);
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
                    self.cyc_add(6);
                    self.exit_const(target);
                    self.b.switch_to_block(no);
                    self.cyc_add(4);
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
                        self.wr(1, a, byte);
                    }
                }
                self.cyc_add(8 * n);
                return true;
            }
            // BTST, BCHG, BCLR, BSET
            let bit = if op & 0x100 != 0 { self.getd(rx) } else { let v = self.fetch16() as u32; self.k(v) };
            let kind = (op >> 6) & 3;
            if mode == 0 {
                let r = reg as usize;
                let bn = self.andk(bit, 31);
                let one = self.k(1);
                let m = self.b.ins().ishl(one, bn);
                let dv = self.getd(r);
                let t = self.b.ins().band(dv, m);
                let z = self.eq0(t);
                let z = self.shlk(z, 2);
                self.set_flags(ZF, z);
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
                let z = self.shlk(z, 2);
                self.set_flags(ZF, z);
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
            self.b.ins().brif(fail, exc, &[], cont, &[]);
            self.b.switch_to_block(exc);
            let n = self.b01(neg);
            let n = self.shlk(n, 3);
            self.set_flags(NF, n);
            let next = self.pc;
            self.exception(6, next);
            self.b.switch_to_block(cont);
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
                self.sync_call(sig, H_RTE, &[], next);
                self.exit_keep_pc();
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
                self.b.ins().brif(v, exc, &[], cont, &[]);
                self.b.switch_to_block(exc);
                let next = self.pc;
                self.exception(7, next);
                self.b.switch_to_block(cont);
                return true;
            }
            0x4E77 => {
                let ccr = self.pop16();
                let ccr = self.andk(ccr, 0x1F);
                self.set_flags(0xFF, ccr);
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
                let v = self.geta(r);
                self.seta(7, v);
                let p = self.pop32();
                self.seta(r, p);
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
                let sr = self.getsr();
                self.write(ea, 2, sr);
                return true;
            }
            0x44C0 => {
                let ea = self.ea(mode, reg, 2);
                let v = self.read(ea, 2);
                let v = self.andk(v, 0x1F);
                self.set_flags(0xFF, v);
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
                self.write(ea, size, zero);
                self.nz(zero, size);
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

    fn movem(&mut self, op: u16, mode: u16, reg: u16) {
        let list = self.fetch16();
        let size: u32 = if op & 0x40 != 0 { 4 } else { 2 };
        let to_regs = op & 0x400 != 0;
        let r = reg as usize;
        if !to_regs && mode == 4 {
            let mut a = self.geta(r);
            for i in (0..16).rev() {
                if list & (1 << (15 - i)) != 0 {
                    a = self.addk(a, size.wrapping_neg());
                    let v = self.getr(i);
                    self.wr(size, a, v);
                    self.cyc_add(size * 2);
                }
            }
            self.seta(r, a);
            return;
        }
        let mut a = match mode {
            3 => self.geta(r),
            _ => match self.ea(mode, reg, size) {
                Ea::Mem(a) => a,
                _ => return,
            },
        };
        for i in 0..16 {
            if list & (1 << i) == 0 {
                continue;
            }
            if to_regs {
                let v = self.rd(size, a);
                let v = if size == 2 { self.sext(v, 2) } else { v };
                self.setr(i, v);
            } else {
                let v = self.getr(i);
                self.wr(size, a, v);
            }
            a = self.addk(a, size);
            self.cyc_add(size * 2);
        }
        if mode == 3 {
            self.seta(r, a);
        }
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
                self.b.ins().brif(t, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                self.cyc_add(8);
                self.exit_const(next);
                self.b.switch_to_block(no);
                let r = reg as usize;
                let dv = self.getd(r);
                let lo = self.andk(dv, 0xFFFF);
                let v = self.addk(lo, 0xFFFF_FFFF);
                let v = self.andk(v, 0xFFFF);
                self.setd_sized(r, v, 2);
                let ff = self.k(0xFFFF);
                let again = self.b.ins().icmp(IntCC::NotEqual, v, ff);
                let lp = self.b.create_block();
                let done = self.b.create_block();
                self.b.ins().brif(again, lp, &[], done, &[]);
                self.b.switch_to_block(lp);
                self.cyc_add(6);
                self.exit_const(target);
                self.b.switch_to_block(done);
                self.cyc_add(10);
                self.exit_const(next);
                return false;
            }
            // Scc
            let ea = self.ea(mode, reg, 1);
            let t = self.cond(c);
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
                let src = self.ea(4, reg, size);
                let s = self.read(src, size);
                let dst = self.ea(4, rx as u16, size);
                let d = self.read(dst, size);
                let r = if sub { self.sub(d, s, size, Some(x), true, false) } else { self.add(d, s, size, Some(x), true) };
                self.write(dst, size, r);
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
                let src = self.ea(3, reg, size);
                let s = self.read(src, size);
                let dst = self.ea(3, rx as u16, size);
                let d = self.read(dst, size);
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
            let one = self.k(1);
            ((op >> 9) & 3, op & 0x100 != 0, 2, one, Some(ea))
        } else {
            let count = if op & 0x20 != 0 {
                let d = self.getd(rx);
                self.andk(d, 63)
            } else {
                self.k(if rx == 0 { 8 } else { rx as u32 })
            };
            ((op >> 3) & 3, op & 0x100 != 0, size_bits((op >> 6) & 3), count, None)
        };
        let v = match target {
            Some(ea) => self.read(ea, 2),
            None => {
                let d = self.getd(reg as usize);
                self.andk(d, mask(size))
            }
        };
        let c2 = self.shlk(count, 1);
        let c2 = self.addk(c2, 2);
        self.cyc_add_v(c2);
        let packed = self.k(kind as u32 | (left as u32) << 2 | size << 3);
        let sr = self.getsr();
        let sig = self.sig_shift;
        let r = self.call(sig, H_SHIFT, &[packed, v, count, sr]);
        let nv = self.b.ins().ireduce(I32, r);
        let hi = self.b.ins().iconst(I64, 32);
        let s64 = self.b.ins().ushr(r, hi);
        let nsr = self.b.ins().ireduce(I32, s64);
        self.setsr(nsr);
        match target {
            Some(ea) => self.write(ea, 2, nv),
            None => self.setd_sized(reg as usize, nv, size),
        }
    }
}
