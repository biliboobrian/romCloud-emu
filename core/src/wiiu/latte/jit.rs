//! Traduction du microcode : chaque composante de registre est un vecteur de quatre fils (valeurs SSA, ou mémoire si le
//! programme adresse des registres par AR). Les branches deviennent des masques ; seules les boucles sautent vraiment.
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32X4, I32, I32X4, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::mem::offset_of;

use super::interp::{is_float, is_kill, is_pred};
use super::isa::*;
use super::*;

const V_M: u32 = 512;
const V_LIVE: u32 = 513;
const V_BROKE: u32 = 514;
const V_PRED: u32 = 515;
const V_KILLED: u32 = 516;
const V_AR: u32 = 520;
const V_PV: u32 = 524;
const V_PS: u32 = 528;
const V_STACK: u32 = 540;
const DEPTH: u32 = 32;

struct T<'a, 'b> {
    b: FunctionBuilder<'b>,
    p: &'a Program,
    ctx: Value,
    ptr: cranelift_codegen::ir::Type,
    sig2: SigRef,
    sig3: SigRef,
    memory: bool,
    vars: Vec<Variable>,
    depth: u32,
    /// Tous les fils sont actifs (hors de toute branche et de toute boucle).
    full: bool,
    fulls: Vec<bool>,
    loops: u32,
    unknown: &'a mut Vec<String>,
    cf: usize,
    tex: usize,
    calls: u32,
}

fn fl() -> MemFlagsData {
    MemFlagsData::trusted()
}

pub fn build(isa: &dyn TargetIsa, p: &Program, unknown: &mut Vec<String>) -> Function {
    let ptr = isa.pointer_type();
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(ptr));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e = b.create_block();
    b.append_block_params_for_function_params(e);
    b.switch_to_block(e);
    let mut s2 = Signature::new(isa.default_call_conv());
    s2.params.extend([AbiParam::new(ptr), AbiParam::new(I32)]);
    let mut s3 = s2.clone();
    s3.params.push(AbiParam::new(I32));
    let (sig2, sig3) = (b.import_signature(s2), b.import_signature(s3));
    let ctx = b.block_params(e)[0];
    let vars = (0..V_STACK + DEPTH).map(|_| b.declare_var(I32X4)).collect();
    let mut t = T { b, p, ctx, ptr, sig2, sig3, memory: p.rel_gpr, vars, depth: 0, full: true, fulls: Vec::new(), loops: 0, unknown, cf: 0, tex: 0, calls: 0 };
    let zero = t.k(0);
    let ones = t.k(u32::MAX);
    for v in V_M..V_STACK + DEPTH {
        t.set(v, zero);
    }
    let m = t.ld(offset_of!(Ctx, mask) as i32);
    t.set(V_M, m);
    t.set(V_LIVE, ones);
    t.set(V_PRED, ones);
    if !t.memory {
        for r in 0..p.gprs {
            for c in 0..4 {
                let v = t.ld(gpr_off(r, c));
                t.set(r * 4 + c, v);
            }
        }
    }
    t.run(0, p.cf.len());
    if p.kill {
        let k = t.get(V_KILLED);
        t.st(k, offset_of!(Ctx, killed) as i32);
    }
    t.b.ins().return_(&[]);
    t.b.seal_all_blocks();
    t.b.finalize(isa.frontend_config());
    func
}

fn gpr_off(r: u32, c: u32) -> i32 {
    (offset_of!(Ctx, gpr) as u32 + r * 64 + c * 16) as i32
}

impl T<'_, '_> {
    fn k(&mut self, v: u32) -> Value {
        let s = self.b.ins().iconst(I32, v as i64);
        self.b.ins().splat(I32X4, s)
    }
    fn set(&mut self, i: u32, v: Value) {
        let x = self.vars[i as usize];
        self.b.def_var(x, v);
    }
    fn get(&mut self, i: u32) -> Value {
        let x = self.vars[i as usize];
        self.b.use_var(x)
    }
    fn ld(&mut self, off: i32) -> Value {
        self.b.ins().load(I32X4, fl(), self.ctx, off)
    }
    fn st(&mut self, v: Value, off: i32) {
        self.b.ins().store(fl(), v, self.ctx, off);
    }
    fn f(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32X4, MemFlagsData::new(), v)
    }
    fn i(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32X4, MemFlagsData::new(), v)
    }
    fn kf(&mut self, v: f32) -> Value {
        let k = self.k(v.to_bits());
        self.f(k)
    }
    /// `m` ? a : b, par fil (masque plein ou nul).
    fn sel(&mut self, m: Value, a: Value, b: Value) -> Value {
        self.b.ins().bitselect(m, a, b)
    }
    fn gpr(&mut self, r: u32, c: u32) -> Value {
        if self.memory {
            self.ld(gpr_off(r, c))
        } else {
            self.get(r * 4 + c)
        }
    }
    /// Écrit une composante pour les fils de `m` (None : tous).
    fn set_gpr(&mut self, r: u32, c: u32, v: Value, m: Option<Value>) {
        let v = match m {
            Some(m) => {
                let old = self.gpr(r, c);
                self.sel(m, v, old)
            }
            None => v,
        };
        if self.memory {
            self.st(v, gpr_off(r, c));
        } else {
            self.set(r * 4 + c, v);
        }
    }
    fn mask(&mut self) -> Option<Value> {
        (!self.full).then(|| self.get(V_M))
    }
    fn helper(&mut self, i: usize) -> Value {
        self.b.ins().load(self.ptr, fl(), self.ctx, (offset_of!(Ctx, helpers) + 8 * i) as i32)
    }
    fn call2(&mut self, h: usize, a: u32) {
        let f = self.helper(h);
        let a = self.b.ins().iconst(I32, a as i64);
        self.b.ins().call_indirect(self.sig2, f, &[self.ctx, a]);
    }
    fn call3(&mut self, h: usize, a: u32, x: u32) {
        let f = self.helper(h);
        let a = self.b.ins().iconst(I32, a as i64);
        let x = self.b.ins().iconst(I32, x as i64);
        self.b.ins().call_indirect(self.sig3, f, &[self.ctx, a, x]);
    }
    const TIN: i32 = offset_of!(Ctx, tin) as i32;
    const TOUT: i32 = offset_of!(Ctx, tout) as i32;

    /// Un mot par fil, à l'adresse `base` + (indice de chaque fil, borné) × 16 + c × 4.
    fn gather(&mut self, base: Value, idx: Value, first: i32, max: i32, c: u32) -> Value {
        let mut v = self.k(0);
        for l in 0..4u8 {
            let i = self.b.ins().extractlane(idx, l);
            let i = self.b.ins().iadd_imm_s(i, first as i64);
            let (z, m) = (self.b.ins().iconst(I32, 0), self.b.ins().iconst(I32, max as i64));
            let i = self.b.ins().smax(i, z);
            let i = self.b.ins().smin(i, m);
            let i = self.b.ins().ishl_imm_u(i, 4);
            let i = self.b.ins().uextend(I64, i);
            let a = self.b.ins().iadd(base, i);
            let x = self.b.ins().load(I32, fl(), a, 4 * c as i32);
            v = self.b.ins().insertlane(v, x, l);
        }
        v
    }

    fn src(&mut self, o: &Alu, s: &Src, g: &Group) -> Value {
        let mut v = match s.sel {
            0..=127 if s.rel => {
                let ar = self.get(V_AR + (o.index & 3));
                // Registre de chaque fil : [r][c][fil].
                let mut v = self.k(0);
                for l in 0..4u8 {
                    let i = self.b.ins().extractlane(ar, l);
                    let i = self.b.ins().iadd_imm_s(i, s.sel as i64);
                    let (z, m) = (self.b.ins().iconst(I32, 0), self.b.ins().iconst(I32, 127));
                    let i = self.b.ins().smax(i, z);
                    let i = self.b.ins().smin(i, m);
                    let i = self.b.ins().ishl_imm_u(i, 6);
                    let i = self.b.ins().uextend(I64, i);
                    let a = self.b.ins().iadd(self.ctx, i);
                    let x = self.b.ins().load(I32, fl(), a, gpr_off(0, s.chan) + 4 * l as i32);
                    v = self.b.ins().insertlane(v, x, l);
                }
                v
            }
            0..=127 => self.gpr(s.sel, s.chan),
            249 => self.k(1f32.to_bits()),
            250 => self.k(1),
            251 => self.k(u32::MAX),
            252 => self.k(0.5f32.to_bits()),
            253 => self.k(g.lit[s.chan as usize]),
            254 => self.get(V_PV + s.chan),
            255 => self.get(V_PS),
            256..=511 => {
                let base = self.b.ins().load(self.ptr, fl(), self.ctx, offset_of!(Ctx, cfile) as i32);
                let i = s.sel as i32 - 256;
                if s.rel {
                    let ar = self.get(V_AR + (o.index & 3));
                    self.gather(base, ar, i, 255, s.chan)
                } else {
                    let x = self.b.ins().load(I32, fl(), base, i * 16 + 4 * s.chan as i32);
                    self.b.ins().splat(I32X4, x)
                }
            }
            0x1_0000.. => {
                let (bank, idx) = (s.sel >> 12 & 15, (s.sel & 0xFFF) as i32);
                let base = self.b.ins().load(self.ptr, fl(), self.ctx, offset_of!(Ctx, blocks) as i32 + 8 * bank as i32);
                if s.rel {
                    let ar = self.get(V_AR + (o.index & 3));
                    self.gather(base, ar, idx, 4095, s.chan)
                } else {
                    let x = self.b.ins().load(I32, fl(), base, idx * 16 + 4 * s.chan as i32);
                    self.b.ins().splat(I32X4, x)
                }
            }
            _ => self.k(0),
        };
        if s.abs {
            let m = self.k(0x7FFF_FFFF);
            v = self.b.ins().band(v, m);
        }
        if s.neg {
            let m = self.k(0x8000_0000);
            v = self.b.ins().bxor(v, m);
        }
        v
    }

    fn fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Value {
        let (x, y) = (self.f(a), self.f(b));
        self.b.ins().fcmp(cc, x, y)
    }
    fn icmp(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        self.b.ins().icmp(cc, a, b)
    }
    /// Produit DX9 : zéro fois n'importe quoi vaut zéro.
    fn mul0(&mut self, a: Value, b: Value) -> Value {
        let (x, y) = (self.f(a), self.f(b));
        let r = self.b.ins().fmul(x, y);
        let z = self.kf(0.0);
        let p = self.b.ins().fcmp(FloatCC::NotEqual, x, z);
        let q = self.b.ins().fcmp(FloatCC::NotEqual, y, z);
        let m = self.b.ins().band(p, q);
        let r = self.i(r);
        self.b.ins().band(r, m)
    }
    fn scale(&mut self, v: Value, k: u32) -> Value {
        if k == 0 {
            return v;
        }
        let m = self.kf([1.0, 2.0, 4.0, 0.5][k as usize & 3]);
        let x = self.f(v);
        let r = self.b.ins().fmul(x, m);
        self.i(r)
    }
    /// Par fil, par la routine commune.
    fn math(&mut self, op: u32, a: Value, b: Value) -> Value {
        self.st(a, Self::TIN);
        self.st(b, Self::TIN + 16);
        self.call2(H_MATH, op);
        self.ld(Self::TOUT)
    }
    fn div1(&mut self, x: Value) -> Value {
        let one = self.kf(1.0);
        let r = self.b.ins().fdiv(one, x);
        self.i(r)
    }
    /// Infinis ramenés au plus grand flottant, ou à zéro (`ff`).
    fn clamp_inf(&mut self, v: Value, ff: bool) -> Value {
        let m = self.k(0x7FFF_FFFF);
        let a = self.b.ins().band(v, m);
        let inf = self.k(f32::INFINITY.to_bits());
        let is = self.icmp(IntCC::Equal, a, inf);
        let s = self.k(0x8000_0000);
        let sign = self.b.ins().band(v, s);
        let r = if ff {
            sign
        } else {
            let mx = self.k(f32::MAX.to_bits());
            self.b.ins().bor(sign, mx)
        };
        self.sel(is, r, v)
    }

    fn alu(&mut self, op: u32, a: Value, b: Value, c: Value) -> Value {
        use FloatCC::*;
        macro_rules! ff {
            ($f:ident) => {{
                let (x, y) = (self.f(a), self.f(b));
                let r = self.b.ins().$f(x, y);
                self.i(r)
            }};
        }
        macro_rules! f1 {
            ($f:ident) => {{
                let x = self.f(a);
                let r = self.b.ins().$f(x);
                self.i(r)
            }};
        }
        match op {
            0x00 => ff!(fadd),
            0x01 => self.mul0(a, b),
            0x02 => ff!(fmul),
            0x03 | 0x05 => {
                let m = self.fcmp(GreaterThanOrEqual, a, b);
                self.sel(m, a, b)
            }
            0x04 | 0x06 => {
                let m = self.fcmp(LessThan, a, b);
                self.sel(m, a, b)
            }
            0x08..=0x0F => {
                let cc = [Equal, GreaterThan, GreaterThanOrEqual, NotEqual][op as usize & 3];
                let m = self.fcmp(cc, a, b);
                if op < 0x0C {
                    let one = self.k(1f32.to_bits());
                    self.b.ins().band(m, one)
                } else {
                    m
                }
            }
            0x10 => {
                let x = self.f(a);
                let fl = self.b.ins().floor(x);
                let r = self.b.ins().fsub(x, fl);
                self.i(r)
            }
            0x11 => f1!(trunc),
            0x12 => f1!(ceil),
            0x13 => f1!(nearest),
            0x14 => f1!(floor),
            0x19 => a,
            0x30 => self.b.ins().band(a, b),
            0x31 => self.b.ins().bor(a, b),
            0x32 => self.b.ins().bxor(a, b),
            0x33 => self.b.ins().bnot(a),
            0x34 => self.b.ins().iadd(a, b),
            0x35 => self.b.ins().isub(a, b),
            0x36 => self.b.ins().smax(a, b),
            0x37 => self.b.ins().smin(a, b),
            0x38 => self.b.ins().umax(a, b),
            0x39 => self.b.ins().umin(a, b),
            0x3A => self.icmp(IntCC::Equal, a, b),
            0x3B => self.icmp(IntCC::SignedGreaterThan, a, b),
            0x3C => self.icmp(IntCC::SignedGreaterThanOrEqual, a, b),
            0x3D => self.icmp(IntCC::NotEqual, a, b),
            0x3E => self.icmp(IntCC::UnsignedGreaterThan, a, b),
            0x3F => self.icmp(IntCC::UnsignedGreaterThanOrEqual, a, b),
            0x1010..=0x1017 => {
                let m = if op < 0x1014 { self.mul0(a, b) } else { ff!(fmul) };
                let (x, y) = (self.f(m), self.f(c));
                let r = self.b.ins().fadd(x, y);
                let r = self.i(r);
                self.scale(r, op & 3)
            }
            0x1018..=0x101A => {
                let z = self.k(0);
                let cc = [Equal, GreaterThan, GreaterThanOrEqual][(op - 0x1018) as usize];
                let m = self.fcmp(cc, a, z);
                self.sel(m, b, c)
            }
            0x101C..=0x101E => {
                let z = self.k(0);
                let cc = [IntCC::Equal, IntCC::SignedGreaterThan, IntCC::SignedGreaterThanOrEqual][(op - 0x101C) as usize];
                let m = self.icmp(cc, a, z);
                self.sel(m, b, c)
            }
            0x100C..=0x100F => {
                let (mn, z) = (self.k(f32::MIN.to_bits()), self.k(0));
                let inf = self.k(f32::NEG_INFINITY.to_bits());
                let p = self.fcmp(Equal, b, mn);
                let q = self.fcmp(Equal, b, inf);
                let n = self.fcmp(Unordered, b, b);
                // src2 > 0 faux : nul, négatif ou NaN.
                let g = self.fcmp(GreaterThan, c, z);
                let g = self.b.ins().bnot(g);
                let bad = self.b.ins().bor(p, q);
                let bad = self.b.ins().bor(bad, n);
                let bad = self.b.ins().bor(bad, g);
                let m = self.mul0(a, b);
                let r = self.sel(bad, mn, m);
                self.scale(r, op & 3)
            }
            0x64..=0x66 => {
                let x = self.f(a);
                let r = self.div1(x);
                if op == 0x66 { r } else { self.clamp_inf(r, op == 0x65) }
            }
            0x67..=0x69 => {
                let x = self.f(a);
                let s = self.b.ins().sqrt(x);
                let r = self.div1(s);
                if op == 0x69 { r } else { self.clamp_inf(r, op == 0x68) }
            }
            0x6A => f1!(sqrt),
            0x6C => {
                let r = self.b.ins().fcvt_from_sint(F32X4, a);
                self.i(r)
            }
            0x6B => {
                let x = self.f(a);
                self.b.ins().fcvt_to_sint_sat(I32X4, x)
            }
            0x73 | 0x75 => self.b.ins().imul(a, b),
            _ => self.math(op, a, b),
        }
    }

    /// Condition d'un PRED_SET ou d'un KILL : masque.
    fn test(&mut self, op: u32, a: Value, b: Value) -> Value {
        use FloatCC::*;
        use IntCC::*;
        match op {
            0x1E | 0x40 => self.icmp(UnsignedGreaterThan, a, b),
            0x1F | 0x41 => self.icmp(UnsignedGreaterThanOrEqual, a, b),
            0x20 | 0x2C | 0x28 => self.fcmp(FloatCC::Equal, a, b),
            0x21 | 0x2D | 0x29 => self.fcmp(GreaterThan, a, b),
            0x22 | 0x2E | 0x2A => self.fcmp(GreaterThanOrEqual, a, b),
            0x23 | 0x2F | 0x2B => self.fcmp(FloatCC::NotEqual, a, b),
            0x24 => {
                let one = self.k(1f32.to_bits());
                self.fcmp(FloatCC::Equal, a, one)
            }
            0x25 => self.fcmp(LessThanOrEqual, a, b),
            0x26 => self.k(0),
            0x27 => {
                let z = self.k(0);
                self.fcmp(FloatCC::Equal, a, z)
            }
            0x42 | 0x46 | 0x4A => self.icmp(IntCC::Equal, a, b),
            0x43 | 0x47 | 0x4B => self.icmp(SignedGreaterThan, a, b),
            0x44 | 0x48 | 0x4C => self.icmp(SignedGreaterThanOrEqual, a, b),
            0x45 | 0x49 | 0x4D => self.icmp(IntCC::NotEqual, a, b),
            0x4E => self.icmp(SignedLessThan, a, b),
            _ => self.icmp(SignedLessThanOrEqual, a, b),
        }
    }

    fn cube(&mut self, x: Value, y: Value, z: Value, chan: u32) -> Value {
        use FloatCC::*;
        let am = self.k(0x7FFF_FFFF);
        let sm = self.k(0x8000_0000);
        let (ax, ay, az) = (self.b.ins().band(x, am), self.b.ins().band(y, am), self.b.ins().band(z, am));
        let p = self.fcmp(GreaterThanOrEqual, az, ax);
        let q = self.fcmp(GreaterThanOrEqual, az, ay);
        let mz = self.b.ins().band(p, q);
        let my = self.fcmp(GreaterThanOrEqual, ay, ax);
        let zero = self.k(0);
        let (nx, ny, nz) = (self.b.ins().bxor(x, sm), self.b.ins().bxor(y, sm), self.b.ins().bxor(z, sm));
        let (lx, ly, lz) = (self.fcmp(LessThan, x, zero), self.fcmp(LessThan, y, zero), self.fcmp(LessThan, z, zero));
        let pick = |t: &mut Self, vz: Value, vy: Value, vx: Value| {
            let r = t.sel(my, vy, vx);
            t.sel(mz, vz, r)
        };
        match chan {
            0 => {
                let v = self.sel(ly, nz, z);
                pick(self, ny, v, ny)
            }
            1 => {
                let vz = self.sel(lz, nx, x);
                let vx = self.sel(lx, z, nz);
                pick(self, vz, x, vx)
            }
            2 => {
                let m = pick(self, z, y, x);
                self.scale(m, 1)
            }
            _ => {
                let mut f = |t: &mut Self, l: Value, a: f32| {
                    let (p, q) = (t.k((a + 1.0).to_bits()), t.k(a.to_bits()));
                    t.sel(l, p, q)
                };
                let (vz, vy, vx) = (f(self, lz, 4.0), f(self, ly, 2.0), f(self, lx, 0.0));
                pick(self, vz, vy, vx)
            }
        }
    }

    fn group(&mut self, g: &Group, next: &mut Option<Value>) {
        let mut writes: Vec<(usize, Value)> = Vec::new();
        let mut state: Vec<(u32, Value)> = Vec::new();
        let srcs: Vec<[Value; 3]> = g.ops.iter().map(|o| std::array::from_fn(|i| if i < operands(o.op) { self.src(o, &o.src[i], g) } else { self.k(0) })).collect();
        let mut reduced: Option<(u32, Value)> = None;
        for (i, o) in g.ops.iter().enumerate() {
            let [a, b, c] = srcs[i];
            let mut r = if matches!(o.op, 0x50 | 0x51 | 0x53) {
                match reduced {
                    Some((op, v)) if op == o.op => v,
                    _ => {
                        let mut t = self.k(if o.op == 0x53 { f32::NEG_INFINITY.to_bits() } else { 0 });
                        for j in 0..g.ops.len() {
                            if g.ops[j].trans || g.ops[j].op != o.op {
                                continue;
                            }
                            let [x, y, _] = srcs[j];
                            t = if o.op == 0x53 {
                                let m = self.fcmp(FloatCC::GreaterThanOrEqual, x, t);
                                self.sel(m, x, t)
                            } else {
                                let m = if o.op == 0x50 {
                                    self.mul0(x, y)
                                } else {
                                    let (p, q) = (self.f(x), self.f(y));
                                    let r = self.b.ins().fmul(p, q);
                                    self.i(r)
                                };
                                let (p, q) = (self.f(t), self.f(m));
                                let r = self.b.ins().fadd(p, q);
                                self.i(r)
                            };
                        }
                        reduced = Some((o.op, t));
                        t
                    }
                }
            } else if o.op == 0x52 {
                let z = self.k(0);
                let by = |c: u32| (0..g.ops.len()).find(|&j| !g.ops[j].trans && g.ops[j].chan == c).map_or(z, |j| srcs[j][0]);
                let (x, y, z) = (by(2), by(3), by(0));
                self.cube(x, y, z, o.chan)
            } else if is_pred(o.op) || is_kill(o.op) {
                let t = self.test(o.op, a, b);
                let one = if is_pred(o.op) && (o.op >= 0x42 || o.op < 0x20) { 1 } else { 1f32.to_bits() };
                let one = self.k(one);
                if is_kill(o.op) {
                    let k = self.masked(o, t);
                    let old = self.get(V_KILLED);
                    let n = self.b.ins().bor(old, k);
                    self.set(V_KILLED, n);
                    self.b.ins().band(t, one)
                } else {
                    if o.update_pred {
                        state.push((V_PRED, t));
                    }
                    if o.update_exec {
                        let m = self.get(V_M);
                        *next = Some(self.b.ins().band(m, t));
                    }
                    let n = self.b.ins().bnot(t);
                    self.b.ins().band(n, one)
                }
            } else if matches!(o.op, 0x18 | 0x60) {
                let (lo, hi) = (self.k(-256i32 as u32), self.k(255));
                let v = self.b.ins().smax(a, lo);
                self.b.ins().smin(v, hi)
            } else {
                self.alu(o.op, a, b, c)
            };
            if matches!(o.op, 0x15 | 0x16 | 0x18) {
                state.push((V_AR + o.chan, r));
            }
            if is_float(o.op) {
                if o.op < OP3 && o.op != 0x52 {
                    r = self.scale(r, o.omod);
                }
                if o.clamp && !(o.op == 0x52 && o.chan == 3) {
                    let (z, one) = (self.k(0), self.k(1f32.to_bits()));
                    let m = self.fcmp(FloatCC::GreaterThanOrEqual, r, z);
                    r = self.b.ins().band(r, m);
                    let m = self.fcmp(FloatCC::LessThan, r, one);
                    r = self.sel(m, r, one);
                }
            }
            state.push((if o.trans { V_PS } else { V_PV + o.chan }, r));
            if o.write {
                writes.push((i, r));
            }
        }
        // Écritures : après toutes les lectures du groupe ; masque du début du groupe.
        for (i, r) in writes {
            let o = &g.ops[i];
            let m = match o.pred {
                2 | 3 => {
                    let p = self.get(V_PRED);
                    let p = if o.pred == 2 { self.b.ins().bnot(p) } else { p };
                    Some(match self.mask() {
                        Some(m) => self.b.ins().band(m, p),
                        None => p,
                    })
                }
                _ => self.mask(),
            };
            if o.dst_rel {
                let m = match m {
                    Some(m) => m,
                    None => self.k(u32::MAX),
                };
                let ar = self.get(V_AR + (o.index & 3));
                for l in 0..4u8 {
                    let i = self.b.ins().extractlane(ar, l);
                    let i = self.b.ins().iadd_imm_s(i, o.dst as i64);
                    let (z, mx) = (self.b.ins().iconst(I32, 0), self.b.ins().iconst(I32, 127));
                    let i = self.b.ins().smax(i, z);
                    let i = self.b.ins().smin(i, mx);
                    let i = self.b.ins().ishl_imm_u(i, 6);
                    let i = self.b.ins().uextend(I64, i);
                    let a = self.b.ins().iadd(self.ctx, i);
                    let off = gpr_off(0, o.chan) + 4 * l as i32;
                    let old = self.b.ins().load(I32, fl(), a, off);
                    let (x, t) = (self.b.ins().extractlane(r, l), self.b.ins().extractlane(m, l));
                    let v = self.b.ins().bitselect(t, x, old);
                    self.b.ins().store(fl(), v, a, off);
                }
            } else {
                self.set_gpr(o.dst, o.chan, r, m);
            }
        }
        for (i, v) in state {
            self.set(i, v);
        }
    }
    fn masked(&mut self, o: &Alu, t: Value) -> Value {
        let t = match o.pred {
            2 | 3 => {
                let p = self.get(V_PRED);
                let p = if o.pred == 2 { self.b.ins().bnot(p) } else { p };
                self.b.ins().band(t, p)
            }
            _ => t,
        };
        match self.mask() {
            Some(m) => self.b.ins().band(t, m),
            None => t,
        }
    }

    fn push(&mut self) {
        let m = self.get(V_M);
        if self.depth < DEPTH {
            self.set(V_STACK + self.depth, m);
        } else {
            self.unknown.push("pile trop profonde".into());
        }
        self.depth += 1;
        self.fulls.push(self.full);
    }
    fn top(&mut self) -> Value {
        if self.depth == 0 {
            return self.k(u32::MAX);
        }
        self.get(V_STACK + (self.depth - 1).min(DEPTH - 1))
    }
    fn pop(&mut self, n: u32) {
        for _ in 0..n {
            let t = self.top();
            self.depth = self.depth.saturating_sub(1);
            let l = self.get(V_LIVE);
            let m = self.b.ins().band(t, l);
            self.set(V_M, m);
            self.full = self.fulls.pop().unwrap_or(false);
        }
    }

    fn fetched(&mut self, dst: u32, sel: [u32; 4], one: u32) {
        let m = self.mask();
        let vals: Vec<Option<Value>> = sel.iter().map(|&s| match s {
            0..=3 => Some(self.ld(Self::TOUT + 16 * s as i32)),
            4 => Some(self.k(0)),
            5 => Some(self.k(one)),
            _ => None,
        }).collect();
        for (i, v) in vals.into_iter().enumerate() {
            if let Some(v) = v {
                self.set_gpr(dst, i as u32, v, m);
            }
        }
    }

    /// Partie qui ne s'exécute que pour les fils actifs en `i` : passée d'un coup s'il n'y en a aucun (sans effet alors).
    /// Rend l'indice de la dernière instruction traduite.
    fn skip(&mut self, i: usize) -> usize {
        let (mut depth, mut loops) = (0i32, 0);
        let mut j = i + 1;
        while let Some(c) = self.p.cf.get(j) {
            match c {
                Cf::Alu { push, pops, .. } => {
                    depth += *push as i32;
                    if depth < *pops as i32 {
                        break;
                    }
                    depth -= *pops as i32;
                }
                Cf::Push => depth += 1,
                Cf::Pop { pops } => {
                    if depth < *pops as i32 {
                        break;
                    }
                    depth -= *pops as i32;
                }
                Cf::Else { .. } if depth == 0 => break,
                Cf::LoopStart { .. } => loops += 1,
                Cf::LoopEnd if loops == 0 => break,
                Cf::LoopEnd => loops -= 1,
                Cf::Return => break,
                _ => {}
            }
            j += 1;
        }
        // ALU_PUSH_BEFORE qui dépilerait aussi : cas non produit, laissé tel quel.
        if j <= i + 1 {
            return i;
        }
        let (body, next) = (self.b.create_block(), self.b.create_block());
        let m = self.get(V_M);
        let any = self.b.ins().vany_true(m);
        self.b.ins().brif(any, body, &[], next, &[]);
        self.b.switch_to_block(body);
        self.run(i + 1, j);
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        self.full = false;
        j - 1
    }

    /// Traduit depuis `i` jusqu'à un retour, une fin de boucle ou la fin ; rend l'indice suivant.
    fn run(&mut self, mut i: usize, end: usize) -> usize {
        let p = self.p;
        while i < end {
            self.cf = i;
            match &p.cf[i] {
                Cf::Alu { groups, push, pops, kind } => {
                    if *push {
                        self.push();
                    }
                    let (z, o) = (self.k(0), self.k(u32::MAX));
                    for v in V_AR..=V_PS {
                        self.set(v, z);
                    }
                    self.set(V_PRED, o);
                    let mut next = None;
                    for g in groups {
                        self.group(g, &mut next);
                    }
                    if let Some(n) = next {
                        let before = self.get(V_M);
                        self.set(V_M, n);
                        self.full = false;
                        if matches!(kind, 13 | 14) {
                            let gone = self.b.ins().band_not(before, n);
                            self.leave(gone, *kind == 14);
                        }
                    }
                    if *kind == 15 {
                        self.invert();
                    }
                    self.pop(*pops);
                }
                Cf::Fetch(v) => {
                    for (k, f) in v.iter().enumerate() {
                        match f {
                            Fetch::Tex(t) => {
                                for c in 0..4 {
                                    let x = match t.src_sel[c] {
                                        s @ 0..=3 => self.gpr(t.src, s),
                                        5 => self.k(1f32.to_bits()),
                                        _ => self.k(0),
                                    };
                                    self.st(x, Self::TIN + 16 * c as i32);
                                }
                                let index = self.tex_index(i, k);
                                self.call2(H_TEX, index);
                                if !matches!(t.op, 0x0B | 0x0C) {
                                    self.fetched(t.dst, t.dst_sel, 1f32.to_bits());
                                }
                            }
                            Fetch::Vtx(v) => {
                                let x = self.gpr(v.src, v.src_chan);
                                self.st(x, Self::TIN);
                                self.call3(H_VTX, i as u32, k as u32);
                                self.fetched(v.dst, v.dst_sel, if v.num == 1 { 1 } else { 1f32.to_bits() });
                            }
                        }
                    }
                }
                Cf::Export { ty, base, gpr, sel, burst } => {
                    for n in 0..*burst {
                        let o = match (*ty, base + n) {
                            (0, b @ 0..=7) => offset_of!(Ctx, color) as u32 + 64 * b,
                            (0, 61) => offset_of!(Ctx, depth) as u32,
                            (1, b @ 60..=63) => offset_of!(Ctx, pos) as u32 + 64 * (b - 60),
                            (2, b @ 0..=31) => offset_of!(Ctx, param) as u32 + 64 * b,
                            _ => continue,
                        } as i32;
                        for j in 0..4 {
                            let v = match sel[j] {
                                s @ 0..=3 => self.gpr((gpr + n) & 127, s),
                                4 => self.k(0),
                                5 => self.k(1f32.to_bits()),
                                _ => continue,
                            };
                            let at = o + 16 * j as i32;
                            let v = match self.mask() {
                                Some(m) => {
                                    let old = self.ld(at);
                                    self.sel(m, v, old)
                                }
                                None => v,
                            };
                            self.st(v, at);
                        }
                    }
                }
                Cf::Mem { op, base, gpr, mask, burst, elem, .. } => {
                    if *op == 0x26 {
                        for n in 0..*burst {
                            for c in 0..4 {
                                let v = self.gpr((gpr + n) & 127, c);
                                self.st(v, Self::TIN + 16 * c as i32);
                            }
                            self.call3(H_RING, base / 4 + n * (elem + 1) / 4, *mask);
                        }
                    }
                }
                Cf::LoopStart { count, konst } => i = self.looped(i, *count, *konst),
                Cf::LoopEnd => return i,
                Cf::Break | Cf::Continue => {
                    let m = self.get(V_M);
                    self.leave(m, p.cf[i] == Cf::Break);
                    let z = self.k(0);
                    self.set(V_M, z);
                    self.full = false;
                }
                Cf::Push => self.push(),
                Cf::Else { .. } => {
                    self.invert();
                    i = self.skip(i);
                }
                Cf::Jump => i = self.skip(i),
                Cf::Pop { pops } => self.pop(*pops),
                Cf::Call(a) => {
                    self.calls += 1;
                    if self.calls < 64 {
                        self.run(*a as usize, p.cf.len());
                    }
                    self.calls -= 1;
                }
                Cf::Return => return i,
                Cf::Emit { cut, emit } => {
                    let m = self.get(V_M);
                    self.st(m, Self::TIN);
                    self.call2(H_EMIT, *cut as u32 | (*emit as u32) << 1);
                }
                Cf::Kill => {
                    let (m, k) = (self.get(V_M), self.get(V_KILLED));
                    let k = self.b.ins().bor(m, k);
                    self.set(V_KILLED, k);
                }
                Cf::Nop | Cf::CallFs => {}
            }
            i += 1;
        }
        i
    }
    fn tex_index(&mut self, cf: usize, k: usize) -> u32 {
        // Rang de la lecture parmi celles du programme.
        let mut n = 0;
        for (i, c) in self.p.cf.iter().enumerate() {
            if let Cf::Fetch(v) = c {
                for (j, f) in v.iter().enumerate() {
                    if (i, j) == (cf, k) {
                        return n;
                    }
                    n += matches!(f, Fetch::Tex(_)) as u32;
                }
            }
        }
        self.tex as u32
    }
    /// Fils qui quittent le tour (ou la boucle).
    fn leave(&mut self, gone: Value, broke: bool) {
        let l = self.get(V_LIVE);
        let l = self.b.ins().band_not(l, gone);
        self.set(V_LIVE, l);
        if broke {
            let b = self.get(V_BROKE);
            let b = self.b.ins().bor(b, gone);
            self.set(V_BROKE, b);
        }
    }
    fn invert(&mut self) {
        let (t, m, l) = (self.top(), self.get(V_M), self.get(V_LIVE));
        let n = self.b.ins().band_not(t, m);
        let n = self.b.ins().band(n, l);
        self.set(V_M, n);
        self.full = false;
    }

    fn looped(&mut self, i: usize, count: bool, konst: u32) -> usize {
        self.full = false;
        self.loops += 1;
        let (m0, l0, b0) = (self.get(V_M), self.get(V_LIVE), self.get(V_BROKE));
        let n = if count {
            let base = self.b.ins().load(self.ptr, fl(), self.ctx, offset_of!(Ctx, loops) as i32);
            let v = self.b.ins().load(I32, fl(), base, 4 * konst as i32);
            self.b.ins().band_imm_u(v, 0xFFF)
        } else {
            self.b.ins().iconst(I32, 4096)
        };
        let (head, body, exit) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.append_block_param(head, I32X4);
        self.b.append_block_param(head, I32);
        use cranelift_codegen::ir::BlockArg;
        self.b.ins().jump(head, &[BlockArg::Value(m0), BlockArg::Value(n)]);
        self.b.switch_to_block(head);
        let (alive, left) = (self.b.block_params(head)[0], self.b.block_params(head)[1]);
        let any = self.b.ins().vany_true(alive);
        let any = self.b.ins().uextend(I32, any);
        let some = self.b.ins().icmp_imm_s(IntCC::NotEqual, left, 0);
        let some = self.b.ins().uextend(I32, some);
        let go = self.b.ins().band(any, some);
        self.b.ins().brif(go, body, &[], exit, &[]);
        self.b.switch_to_block(body);
        self.set(V_M, alive);
        self.set(V_LIVE, alive);
        let z = self.k(0);
        self.set(V_BROKE, z);
        let d = self.depth;
        let end = self.run(i + 1, self.p.cf.len());
        self.depth = d;
        self.fulls.truncate(d as usize);
        self.full = false;
        let b = self.get(V_BROKE);
        let alive = self.b.ins().band_not(alive, b);
        let left = self.b.ins().iadd_imm_s(left, -1);
        self.b.ins().jump(head, &[BlockArg::Value(alive), BlockArg::Value(left)]);
        self.b.switch_to_block(exit);
        self.set(V_M, m0);
        self.set(V_LIVE, l0);
        self.set(V_BROKE, b0);
        self.loops -= 1;
        end
    }
}
