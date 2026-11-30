//! Programmes de sommets du NV2A : décodage, interpréteur de référence, traduction en code machine (Cranelift).
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::types::{F32, F32X4, I32, I32X4, I64, I8X16};
use cranelift_codegen::ir::{AbiParam, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

pub type V4 = [f32; 4];

/// Zones de travail d'un programme (lues et écrites par le code traduit).
#[repr(C, align(16))]
pub struct VpState {
    pub v: [V4; 16],
    pub c: [V4; 192],
    /// Sorties : 0 position, 3 diffuse, 4 spéculaire, 5 brouillard, 6 point, 7-8 dos, 9-12 textures.
    pub o: [V4; 16],
    pub helpers: [usize; 4],
    pub tmp: [V4; 2],
}

impl VpState {
    pub fn new() -> Box<VpState> {
        Box::new(VpState { v: [[0.0, 0.0, 0.0, 1.0]; 16], c: [[0.0; 4]; 192], o: [[0.0, 0.0, 0.0, 1.0]; 16], helpers: [h_exp as *const () as usize, h_log as *const () as usize, h_lit as *const () as usize, h_rsq as *const () as usize], tmp: [[0.0; 4]; 2] })
    }
    /// Sorties avant l'exécution.
    pub fn reset_out(&mut self) {
        self.o = [[0.0, 0.0, 0.0, 1.0]; 16];
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Src {
    /// 1 temporaire, 2 entrée, 3 constante.
    pub mux: u32,
    pub r: u32,
    pub neg: bool,
    pub swz: [u8; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub mac: u32,
    pub ilu: u32,
    pub cst: u32,
    pub v: u32,
    pub a: Src,
    pub b: Src,
    pub c: Src,
    pub out_r: u32,
    pub mac_mask: u32,
    pub ilu_mask: u32,
    pub o_mask: u32,
    /// Sortie (vrai) ou constante.
    pub orb: bool,
    pub o_addr: u32,
    pub o_ilu: bool,
    pub a0x: bool,
    pub last: bool,
}

pub fn decode(w: [u32; 4]) -> Op {
    let f = |t: usize, at: u32, n: u32| w[t] >> at & ((1 << n) - 1);
    let swz = |t: usize, at: u32| [f(t, at, 2) as u8, f(t, at - 2, 2) as u8, f(t, at - 4, 2) as u8, f(t, at - 6, 2) as u8];
    Op {
        ilu: f(1, 25, 3),
        mac: f(1, 21, 4),
        cst: f(1, 13, 8),
        v: f(1, 9, 4),
        a: Src { mux: f(2, 26, 2), r: f(2, 28, 4), neg: f(1, 8, 1) != 0, swz: swz(1, 6) },
        b: Src { mux: f(2, 11, 2), r: f(2, 13, 4), neg: f(2, 25, 1) != 0, swz: swz(2, 23) },
        c: Src { mux: f(3, 28, 2), r: f(2, 0, 2) << 2 | f(3, 30, 2), neg: f(2, 10, 1) != 0, swz: swz(2, 8) },
        mac_mask: f(3, 24, 4),
        out_r: f(3, 20, 4),
        ilu_mask: f(3, 16, 4),
        o_mask: f(3, 12, 4),
        orb: f(3, 11, 1) != 0,
        o_addr: f(3, 3, 8),
        o_ilu: f(3, 2, 1) != 0,
        a0x: f(3, 1, 1) != 0,
        last: f(3, 0, 1) != 0,
    }
}

// ILU : résultats sur quatre voies.
fn rcp(x: f32) -> f32 {
    if x == 1.0 {
        1.0
    } else {
        1.0 / x
    }
}
fn rcc(x: f32) -> f32 {
    let r = 1.0 / x;
    if r >= 0.0 || (x == 0.0 && x.is_sign_positive()) {
        r.clamp(5.421_01e-20, 1.884_467e19)
    } else {
        r.clamp(-1.884_467e19, -5.421_01e-20)
    }
}
fn rsq(x: f32) -> f32 {
    let x = x.abs();
    if x == 1.0 {
        1.0
    } else {
        1.0 / x.sqrt()
    }
}
fn exp(x: f32) -> V4 {
    let f = x.floor();
    [f.clamp(-126.0, 128.0).exp2(), x - f, x.exp2(), 1.0]
}
fn log(x: f32) -> V4 {
    let a = x.abs();
    if a == 0.0 {
        return [f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY, 1.0];
    }
    if a.is_infinite() {
        return [f32::INFINITY, 1.0, f32::INFINITY, 1.0];
    }
    let l = a.log2();
    let e = l.floor();
    [e, a / e.exp2(), l, 1.0]
}
fn lit(s: V4) -> V4 {
    let w = s[3].clamp(-127.996_1, 127.996_1);
    let mut r = [1.0, 0.0, 0.0, 1.0];
    if s[0] > 0.0 {
        r[1] = s[0];
        r[2] = if s[1] > 0.0 { (w * s[1].log2()).exp2() } else if w == 0.0 { 1.0 } else { 0.0 };
    }
    r
}

unsafe extern "C" fn h_exp(s: *mut VpState) {
    (*s).tmp[1] = exp((*s).tmp[0][0]);
}
unsafe extern "C" fn h_log(s: *mut VpState) {
    (*s).tmp[1] = log((*s).tmp[0][0]);
}
unsafe extern "C" fn h_lit(s: *mut VpState) {
    (*s).tmp[1] = lit((*s).tmp[0]);
}
unsafe extern "C" fn h_rsq(s: *mut VpState) {
    (*s).tmp[1] = [rsq((*s).tmp[0][0]); 4];
}

/// Interpréteur de référence.
pub fn run(code: &[[u32; 4]], start: usize, s: &mut VpState) {
    let mut r = [[0.0f32; 4]; 12];
    let mut a0 = 0i32;
    for w in code.iter().skip(start) {
        let op = decode(*w);
        let ci = if op.a0x { op.cst as i32 + a0 } else { op.cst as i32 };
        let cst = if (0..192).contains(&ci) { s.c[ci as usize] } else { [0.0; 4] };
        let get = |x: &Src, r: &[V4; 12], o: &[V4; 16], v: &[V4; 16]| -> V4 {
            let b = match x.mux {
                1 if x.r < 12 => r[x.r as usize],
                1 => o[0],
                2 => v[op.v as usize],
                _ => cst,
            };
            std::array::from_fn(|k| if x.neg { -b[x.swz[k] as usize] } else { b[x.swz[k] as usize] })
        };
        let (a, b, c) = (get(&op.a, &r, &s.o, &s.v), get(&op.b, &r, &s.o, &s.v), get(&op.c, &r, &s.o, &s.v));
        let dot = |n: usize| (0..n).map(|k| a[k] * b[k]).sum::<f32>();
        let m: V4 = match op.mac {
            1 => a,
            2 => std::array::from_fn(|k| a[k] * b[k]),
            3 => std::array::from_fn(|k| a[k] + c[k]),
            4 => std::array::from_fn(|k| a[k] * b[k] + c[k]),
            5 => [dot(3); 4],
            6 => [dot(3) + b[3]; 4],
            7 => [dot(4); 4],
            8 => [1.0, a[1] * b[1], a[2], b[3]],
            9 => std::array::from_fn(|k| if a[k] < b[k] { a[k] } else { b[k] }),
            10 => std::array::from_fn(|k| if a[k] > b[k] { a[k] } else { b[k] }),
            11 => std::array::from_fn(|k| if a[k] < b[k] { 1.0 } else { 0.0 }),
            12 => std::array::from_fn(|k| if a[k] >= b[k] { 1.0 } else { 0.0 }),
            13 => {
                a0 = (a[0] + 0.001).floor() as i32;
                [0.0; 4]
            }
            _ => [0.0; 4],
        };
        let i: V4 = match op.ilu {
            1 => c,
            2 => [rcp(c[0]); 4],
            3 => [rcc(c[0]); 4],
            4 => [rsq(c[0]); 4],
            5 => exp(c[0]),
            6 => log(c[0]),
            7 => lit(c),
            _ => [0.0; 4],
        };
        let wr = |d: &mut V4, v: V4, mask: u32| {
            for k in 0..4 {
                if mask >> (3 - k) & 1 != 0 {
                    d[k] = v[k];
                }
            }
        };
        if op.mac != 0 && op.mac != 13 && op.mac_mask != 0 {
            if op.out_r < 12 {
                wr(&mut r[op.out_r as usize], m, op.mac_mask);
            } else if op.out_r == 12 {
                wr(&mut s.o[0], m, op.mac_mask);
            }
        }
        if op.ilu != 0 && op.ilu_mask != 0 {
            let d = if op.mac != 0 { 1 } else { op.out_r };
            if d < 12 {
                wr(&mut r[d as usize], i, op.ilu_mask);
            } else if d == 12 {
                wr(&mut s.o[0], i, op.ilu_mask);
            }
        }
        if op.o_mask != 0 {
            let v = if op.o_ilu { i } else { m };
            if op.orb {
                wr(&mut s.o[(op.o_addr & 15) as usize], v, op.o_mask);
            } else if op.o_addr < 192 {
                wr(&mut s.c[op.o_addr as usize], v, op.o_mask);
            }
        }
        if op.last {
            break;
        }
    }
}

pub const O_V: i32 = std::mem::offset_of!(VpState, v) as i32;
pub const O_C: i32 = std::mem::offset_of!(VpState, c) as i32;
pub const O_O: i32 = std::mem::offset_of!(VpState, o) as i32;
pub const O_H: i32 = std::mem::offset_of!(VpState, helpers) as i32;
pub const O_T: i32 = std::mem::offset_of!(VpState, tmp) as i32;

struct E<'a> {
    b: FunctionBuilder<'a>,
    s: Value,
    sig: SigRef,
}

fn fl() -> MemFlagsData {
    MemFlagsData::new().with_notrap().with_endianness(Endianness::Little)
}

impl E<'_> {
    fn shuffle(&mut self, x: Value, y: Value, m: [u8; 4]) -> Value {
        let bytes: [u8; 16] = std::array::from_fn(|k| m[k / 4] * 4 + (k % 4) as u8);
        let imm = self.b.func.dfg.immediates.push(ConstantData::from(&bytes[..]));
        let le = MemFlagsData::new().with_endianness(Endianness::Little);
        let (x, y) = (self.b.ins().bitcast(I8X16, le, x), self.b.ins().bitcast(I8X16, le, y));
        let r = self.b.ins().shuffle(x, y, imm);
        self.b.ins().bitcast(F32X4, le, r)
    }
    fn splat(&mut self, f: f32) -> Value {
        let v = self.b.ins().f32const(f);
        self.b.ins().splat(F32X4, v)
    }
    /// Voies de `v` choisies par le masque (bit 3 : x), les autres de `d`.
    fn merge(&mut self, d: Value, v: Value, mask: u32) -> Value {
        if mask == 15 {
            return v;
        }
        let m: [u8; 4] = std::array::from_fn(|k| if mask >> (3 - k) & 1 != 0 { 4 + k as u8 } else { k as u8 });
        self.shuffle(d, v, m)
    }
    fn call(&mut self, h: i32, x: Value) -> Value {
        self.b.ins().store(fl(), x, self.s, O_T);
        let p = self.b.ins().load(I64, fl(), self.s, O_H + 8 * h);
        let s = self.s;
        self.b.ins().call_indirect(self.sig, p, &[s]);
        self.b.ins().load(F32X4, fl(), self.s, O_T + 16)
    }
    fn bool_vec(&mut self, c: Value) -> Value {
        // Masque de voies → 1,0 / 0,0.
        let one = self.splat(1.0);
        let le = MemFlagsData::new().with_endianness(Endianness::Little);
        let o = self.b.ins().bitcast(I32X4, le, one);
        let r = self.b.ins().band(c, o);
        self.b.ins().bitcast(F32X4, le, r)
    }
    fn sel(&mut self, c: Value, x: Value, y: Value) -> Value {
        let le = MemFlagsData::new().with_endianness(Endianness::Little);
        let (x, y) = (self.b.ins().bitcast(I32X4, le, x), self.b.ins().bitcast(I32X4, le, y));
        let r = self.b.ins().bitselect(c, x, y);
        self.b.ins().bitcast(F32X4, le, r)
    }
}

/// Traduit le programme qui commence en `start` : fn(*mut VpState) -> u32.
pub fn build(isa: &dyn TargetIsa, code: &[[u32; 4]], start: usize) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e0 = b.create_block();
    b.append_block_params_for_function_params(e0);
    b.switch_to_block(e0);
    let s = b.block_params(e0)[0];
    let mut hs = Signature::new(isa.default_call_conv());
    hs.params.push(AbiParam::new(I64));
    let sig = b.import_signature(hs);
    let mut e = E { b, s, sig };
    let zero = e.splat(0.0);
    let mut r = [zero; 12];
    let mut o: [Option<Value>; 16] = [None; 16];
    let mut a0 = e.b.ins().iconst(I32, 0);
    for w in code.iter().skip(start) {
        let op = decode(*w);
        let uses_c = |x: &Src| x.mux == 3 || x.mux == 0;
        let need_c = [op.a, op.b, op.c].iter().any(uses_c);
        let cst = if !need_c {
            zero
        } else if op.a0x {
            let i = e.b.ins().iadd_imm_s(a0, op.cst as i64);
            let ok = e.b.ins().icmp_imm_u(cranelift_codegen::ir::condcodes::IntCC::UnsignedLessThan, i, 192);
            let z = e.b.ins().iconst(I32, 0);
            let j = e.b.ins().select(ok, i, z);
            let j = e.b.ins().uextend(I64, j);
            let off = e.b.ins().ishl_imm_u(j, 4);
            let p = e.b.ins().iadd(e.s, off);
            let v = e.b.ins().load(F32X4, fl(), p, O_C);
            e.b.ins().select(ok, v, zero)
        } else {
            e.b.ins().load(F32X4, fl(), e.s, O_C + 16 * (op.cst.min(191)) as i32)
        };
        let mut get = |e: &mut E, x: &Src| -> Value {
            let b = match x.mux {
                1 if x.r < 12 => r[x.r as usize],
                1 => match o[0] {
                    Some(v) => v,
                    None => {
                        let v = e.b.ins().load(F32X4, fl(), e.s, O_O);
                        o[0] = Some(v);
                        v
                    }
                },
                2 => e.b.ins().load(F32X4, fl(), e.s, O_V + 16 * op.v as i32),
                _ => cst,
            };
            let b = if x.swz == [0, 1, 2, 3] { b } else { e.shuffle(b, b, x.swz) };
            if x.neg {
                e.b.ins().fneg(b)
            } else {
                b
            }
        };
        let ua = !matches!(op.mac, 0);
        let ub = matches!(op.mac, 2 | 4..=12);
        let uc = matches!(op.mac, 3 | 4) || op.ilu != 0;
        let a = if ua { get(&mut e, &op.a) } else { zero };
        let b = if ub { get(&mut e, &op.b) } else { zero };
        let c = if uc { get(&mut e, &op.c) } else { zero };
        let dot = |e: &mut E, n: usize| -> Value {
            // Somme dans l'ordre de l'interpréteur (x, y, z, w) en partant de −0.
            let p = e.b.ins().fmul(a, b);
            let mut t = e.b.ins().f32const(-0.0);
            for k in 0..n as u8 {
                let x = e.b.ins().extractlane(p, k);
                t = e.b.ins().fadd(t, x);
            }
            t
        };
        let m = match op.mac {
            1 => a,
            2 => e.b.ins().fmul(a, b),
            3 => e.b.ins().fadd(a, c),
            4 => {
                let t = e.b.ins().fmul(a, b);
                e.b.ins().fadd(t, c)
            }
            5 | 7 => {
                let t = dot(&mut e, if op.mac == 5 { 3 } else { 4 });
                e.b.ins().splat(F32X4, t)
            }
            6 => {
                let t = dot(&mut e, 3);
                let w = e.b.ins().extractlane(b, 3u8);
                let t = e.b.ins().fadd(t, w);
                e.b.ins().splat(F32X4, t)
            }
            8 => {
                let p = e.b.ins().fmul(a, b);
                let one = e.splat(1.0);
                // (1, a.y·b.y, a.z, b.w)
                let x = e.shuffle(one, p, [0, 5, 0, 0]);
                let y = e.shuffle(a, b, [0, 0, 2, 7]);
                e.shuffle(x, y, [0, 1, 6, 7])
            }
            9 | 10 => {
                let c = e.b.ins().fcmp(if op.mac == 9 { FloatCC::LessThan } else { FloatCC::GreaterThan }, a, b);
                e.sel(c, a, b)
            }
            11 | 12 => {
                let c = e.b.ins().fcmp(if op.mac == 11 { FloatCC::LessThan } else { FloatCC::GreaterThanOrEqual }, a, b);
                e.bool_vec(c)
            }
            13 => {
                let x = e.b.ins().extractlane(a, 0u8);
                let k = e.b.ins().f32const(0.001);
                let x = e.b.ins().fadd(x, k);
                let x = e.b.ins().floor(x);
                a0 = e.b.ins().fcvt_to_sint_sat(I32, x);
                zero
            }
            _ => zero,
        };
        let i = match op.ilu {
            1 => c,
            2 => {
                let x = e.b.ins().extractlane(c, 0u8);
                let one = e.b.ins().f32const(1.0);
                let q = e.b.ins().fdiv(one, x);
                e.b.ins().splat(F32X4, q)
            }
            3 => {
                // 1/x borné, signe gardé.
                let x = e.b.ins().extractlane(c, 0u8);
                let one = e.b.ins().f32const(1.0);
                let q = e.b.ins().fdiv(one, x);
                let m = e.b.ins().fabs(q);
                let (lo, hi) = (e.b.ins().f32const(5.421_01e-20), e.b.ins().f32const(1.884_467e19));
                let c1 = e.b.ins().fcmp(FloatCC::LessThan, m, lo);
                let m = e.b.ins().select(c1, lo, m);
                let c2 = e.b.ins().fcmp(FloatCC::GreaterThan, m, hi);
                let m = e.b.ins().select(c2, hi, m);
                let q = e.b.ins().fcopysign(m, q);
                e.b.ins().splat(F32X4, q)
            }
            4 => e.call(3, c),
            5 => e.call(0, c),
            6 => e.call(1, c),
            7 => e.call(2, c),
            _ => zero,
        };
        let out = |e: &mut E, o: &mut [Option<Value>; 16], k: usize, v: Value, mask: u32| {
            let d = match o[k] {
                Some(d) => d,
                None if mask == 15 => v,
                None => e.b.ins().load(F32X4, fl(), e.s, O_O + 16 * k as i32),
            };
            o[k] = Some(e.merge(d, v, mask));
        };
        if op.mac != 0 && op.mac != 13 && op.mac_mask != 0 {
            if op.out_r < 12 {
                r[op.out_r as usize] = e.merge(r[op.out_r as usize], m, op.mac_mask);
            } else if op.out_r == 12 {
                out(&mut e, &mut o, 0, m, op.mac_mask);
            }
        }
        if op.ilu != 0 && op.ilu_mask != 0 {
            let d = if op.mac != 0 { 1 } else { op.out_r };
            if d < 12 {
                r[d as usize] = e.merge(r[d as usize], i, op.ilu_mask);
            } else if d == 12 {
                out(&mut e, &mut o, 0, i, op.ilu_mask);
            }
        }
        if op.o_mask != 0 {
            let v = if op.o_ilu { i } else { m };
            if op.orb {
                out(&mut e, &mut o, (op.o_addr & 15) as usize, v, op.o_mask);
            } else if op.o_addr < 192 {
                let p = O_C + 16 * op.o_addr as i32;
                let d = e.b.ins().load(F32X4, fl(), e.s, p);
                let x = e.merge(d, v, op.o_mask);
                e.b.ins().store(fl(), x, e.s, p);
            }
        }
        if op.last {
            break;
        }
    }
    for (k, v) in o.iter().enumerate() {
        if let Some(v) = v {
            e.b.ins().store(fl(), *v, e.s, O_O + 16 * k as i32);
        }
    }
    let z = e.b.ins().iconst(I32, 0);
    e.b.ins().return_(&[z]);
    let mut b = e.b;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    let _ = F32;
    func
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Programmes au hasard : code traduit contre interpréteur, bit à bit (NaN confondus).
    #[test]
    fn jit_vs_interp() {
        let mut jit = crate::jit::Jit::new(None, 0).unwrap();
        let mut x = 0x1234_5678_9ABC_DEFu64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 16) as u32
        };
        let (mut bad, mut n) = (0, 0);
        for t in 0..1500u32 {
            let len = 1 + rnd() % 12;
            let code: Vec<[u32; 4]> = (0..len)
                .map(|k| {
                    let mut w = [rnd(), rnd(), rnd(), rnd()];
                    w[3] = w[3] & !1 | (k + 1 == len) as u32;
                    // Constante dans les 192.
                    let c = (w[1] >> 13 & 0xFF) % 192;
                    w[1] = w[1] & !(0xFF << 13) | c << 13;
                    // Source nulle : constante.
                    if w[3] >> 11 & 1 == 0 && rnd() % 2 == 0 {
                        w[3] |= 1 << 11;
                    }
                    w
                })
                .collect();
            let f = build(&*jit.isa, &code, 0);
            assert!(super::super::arm64_compiles(f.clone()));
            let (f, _) = jit.compile_code(t, f).unwrap();
            for _ in 0..4 {
                let mut a = VpState::new();
                let mut b = VpState::new();
                for k in 0..192 {
                    a.c[k] = std::array::from_fn(|_| (rnd() as i32 as f32) / 1e8);
                }
                for k in 0..16 {
                    a.v[k] = std::array::from_fn(|_| (rnd() % 400) as f32 / 10.0 - 20.0);
                }
                b.c = a.c;
                b.v = a.v;
                run(&code, 0, &mut a);
                unsafe { f(&mut *b as *mut VpState as *mut u8) };
                n += 1;
                let same = |x: &[V4], y: &[V4]| x.iter().flatten().zip(y.iter().flatten()).all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()) || (*p == 0.0 && *q == 0.0));
                if !same(&a.o, &b.o) || !same(&a.c, &b.c) {
                    bad += 1;
                    if bad < 5 {
                        println!("{code:08x?}\n{:?}\n{:?}", a.o, b.o);
                    }
                }
            }
        }
        println!("programmes de sommets : {n} exécutions, {bad} différences");
        assert_eq!(bad, 0);
    }

    /// Le programme de l'exemple « triangle » de nxdk : transformation par les constantes 96 à 99.
    #[test]
    fn nxdk_triangle() {
        let code = [
            [0, 0x004c2055, 0x0836186c, 0x2f0007f8],
            [0, 0x008c0000, 0x0836186c, 0x1f0007f8],
            [0, 0x008c40aa, 0x0836186c, 0x1f0007f8],
            [0, 0x006c601b, 0x0436106c, 0x3f0007f8],
            [0, 0x0400001b, 0x08361300, 0x101807f8],
            [0, 0x0040001b, 0x0400286c, 0x2070e800],
            [0, 0x0020061b, 0x0836106c, 0x2070f818],
            [0, 0x0020001b, 0x0436106c, 0x20701801u32],
        ];
        let mut s = VpState::new();
        s.c[96] = [320.0, 0.0, 0.0, 0.0];
        s.c[97] = [0.0, -240.0, 0.0, 0.0];
        s.c[98] = [0.0, 0.0, 65536.0, 0.0];
        s.c[99] = [320.0, 240.0, 0.0, 1.0];
        s.v[0] = [-1.0, 1.0, 1.0, 1.0];
        s.v[3] = [0.25, 0.5, 0.75, 1.0];
        run(&code, 0, &mut s);
        assert_eq!(s.o[0], [0.0, 0.0, 65536.0, 1.0]);
        assert_eq!(s.o[3], [0.25, 0.5, 0.75, 1.0]);
    }
}
