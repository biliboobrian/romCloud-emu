//! Combineurs de registres du NV2A : interpréteur de référence et traduction en code machine (Cranelift).
//! Les textures sont lues avant (registres T0 à T3 déjà remplis).
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::types::{F32, F32X4, I32, I32X4, I64, I8X16};
use cranelift_codegen::ir::{AbiParam, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::vp::V4;

/// Registres : 0 nul, 1 C0, 2 C1, 3 brouillard, 4 diffuse, 5 spéculaire, 8-11 textures, 12-13 temporaires.
#[repr(C, align(16))]
#[derive(Clone)]
pub struct PsState {
    pub r: [V4; 16],
    pub c0: [V4; 8],
    pub c1: [V4; 8],
    pub f0: V4,
    pub f1: V4,
    pub out: V4,
}

impl Default for PsState {
    fn default() -> Self {
        PsState { r: [[0.0; 4]; 16], c0: [[0.0; 4]; 8], c1: [[0.0; 4]; 8], f0: [0.0; 4], f1: [0.0; 4], out: [0.0; 4] }
    }
}

/// Réglages qui choisissent la traduction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Config {
    pub color_i: [u32; 8],
    pub color_o: [u32; 8],
    pub alpha_i: [u32; 8],
    pub alpha_o: [u32; 8],
    pub control: u32,
    pub fin0: u32,
    pub fin1: u32,
}

#[cfg(test)]
fn map(m: u32, x: f32) -> f32 {
    let p = x.max(0.0);
    match m {
        0 => p,
        1 => 1.0 - p.min(1.0),
        2 => 2.0 * p - 1.0,
        3 => 1.0 - 2.0 * p,
        4 => p - 0.5,
        5 => 0.5 - p,
        6 => x,
        _ => -x,
    }
}
#[cfg(test)]
fn scale(op: u32, x: f32) -> f32 {
    let x = if op & 1 != 0 { x - 0.5 } else { x };
    let x = match op >> 1 & 3 {
        1 => x * 2.0,
        2 => x * 4.0,
        3 => x * 0.5,
        _ => x,
    };
    x.clamp(-1.0, 1.0)
}

/// Interpréteur de référence (essais).
#[cfg(test)]
pub fn run(c: &Config, s: &mut PsState) {
    let n = (c.control & 15).min(8) as usize;
    let mut r = s.r;
    r[0] = [0.0; 4];
    for k in 0..n {
        r[1] = s.c0[if c.control & 0x1000 != 0 { k } else { 0 }];
        r[2] = s.c1[if c.control & 0x10000 != 0 { k } else { 0 }];
        let byte = |w: u32, i: u32| w >> (24 - 8 * i) & 0xFF;
        let rgb = |b: u32| -> [f32; 3] {
            let v = r[(b & 15) as usize];
            std::array::from_fn(|j| map(b >> 5, if b & 16 != 0 { v[3] } else { v[j] }))
        };
        let al = |b: u32| -> f32 {
            let v = r[(b & 15) as usize];
            map(b >> 5, if b & 16 != 0 { v[3] } else { v[2] })
        };
        let ci = c.color_i[k];
        let (a, b, cc, d) = (rgb(byte(ci, 0)), rgb(byte(ci, 1)), rgb(byte(ci, 2)), rgb(byte(ci, 3)));
        let ai = c.alpha_i[k];
        let (aa, ab, ac, ad) = (al(byte(ai, 0)), al(byte(ai, 1)), al(byte(ai, 2)), al(byte(ai, 3)));
        let co = c.color_o[k];
        let ao = c.alpha_o[k];
        let prod = |x: [f32; 3], y: [f32; 3], dot: bool| -> [f32; 3] {
            let p: [f32; 3] = std::array::from_fn(|j| x[j] * y[j]);
            if dot {
                [p[0] + p[1] + p[2]; 3]
            } else {
                p
            }
        };
        let pab = prod(a, b, co >> 13 & 1 != 0);
        let pcd = prod(cc, d, co >> 12 & 1 != 0);
        let mux = r[12][3] >= 0.5;
        let sum: [f32; 3] = std::array::from_fn(|j| if co >> 14 & 1 != 0 { if mux { pcd[j] } else { pab[j] } } else { pab[j] + pcd[j] });
        let (xab, xcd) = (aa * ab, ac * ad);
        let xsum = if ao >> 14 & 1 != 0 { if mux { xcd } else { xab } } else { xab + xcd };
        let (op, aop) = (co >> 15 & 7, ao >> 15 & 7);
        let mut w = r;
        for (v, at) in [(pcd, 0), (pab, 4), (sum, 8)] {
            let d = (co >> at & 15) as usize;
            if d != 0 {
                for j in 0..3 {
                    w[d][j] = scale(op, v[j]);
                }
                // Bleu recopié dans l'alpha.
                if (at == 0 && co >> 18 & 1 != 0) || (at == 4 && co >> 19 & 1 != 0) {
                    w[d][3] = scale(op, v[2]);
                }
            }
        }
        for (v, at) in [(xcd, 0), (xab, 4), (xsum, 8)] {
            let d = (ao >> at & 15) as usize;
            if d != 0 {
                w[d][3] = scale(aop, v);
            }
        }
        r = w;
        r[0] = [0.0; 4];
    }
    // Combineur final : A·B + (1 − A)·C + D ; alpha = G.
    r[1] = s.f0;
    r[2] = s.f1;
    if c.fin0 == 0 && c.fin1 == 0 {
        s.out = std::array::from_fn(|j| r[12][j].clamp(0.0, 1.0));
        return;
    }
    let fmap = |m: u32, x: f32| {
        let p = x.clamp(0.0, 1.0);
        if m & 1 != 0 {
            1.0 - p
        } else {
            p
        }
    };
    let byte = |w: u32, i: u32| w >> (24 - 8 * i) & 0xFF;
    let get = |r: &[V4; 16], b: u32| -> [f32; 3] {
        let v = r[(b & 15) as usize];
        std::array::from_fn(|j| fmap(b >> 5, if b & 16 != 0 { v[3] } else { v[j] }))
    };
    // EF : produit E·F ; V1 + R0.
    let (e, f) = (get(&r, byte(c.fin1, 0)), get(&r, byte(c.fin1, 1)));
    let flags = byte(c.fin1, 3);
    let r12: [f32; 3] = std::array::from_fn(|j| if flags & 0x20 != 0 { 1.0 - r[12][j].clamp(0.0, 1.0) } else { r[12][j].max(0.0) });
    let v1: [f32; 3] = std::array::from_fn(|j| if flags & 0x40 != 0 { 1.0 - r[5][j].clamp(0.0, 1.0) } else { r[5][j].max(0.0) });
    r[15] = [e[0] * f[0], e[1] * f[1], e[2] * f[2], 0.0];
    r[14] = std::array::from_fn(|j| if j < 3 { let x = r12[j] + v1[j]; if flags & 0x80 != 0 { x.min(1.0) } else { x } } else { 0.0 });
    let (a, b, cc, d) = (get(&r, byte(c.fin0, 0)), get(&r, byte(c.fin0, 1)), get(&r, byte(c.fin0, 2)), get(&r, byte(c.fin0, 3)));
    let g = byte(c.fin1, 2);
    let gv = r[(g & 15) as usize];
    let ga = fmap(g >> 5, if g & 16 != 0 { gv[3] } else { gv[2] });
    s.out = std::array::from_fn(|j| if j < 3 { (a[j] * b[j] + (1.0 - a[j]) * cc[j] + d[j]).clamp(0.0, 1.0) } else { ga });
}

const O_R: i32 = std::mem::offset_of!(PsState, r) as i32;
const O_C0: i32 = std::mem::offset_of!(PsState, c0) as i32;
const O_C1: i32 = std::mem::offset_of!(PsState, c1) as i32;
const O_F0: i32 = std::mem::offset_of!(PsState, f0) as i32;
const O_F1: i32 = std::mem::offset_of!(PsState, f1) as i32;
const O_OUT: i32 = std::mem::offset_of!(PsState, out) as i32;

fn fl() -> MemFlagsData {
    MemFlagsData::new().with_notrap().with_endianness(Endianness::Little)
}

struct E<'a> {
    b: FunctionBuilder<'a>,
}
impl E<'_> {
    fn k(&mut self, f: f32) -> Value {
        let v = self.b.ins().f32const(f);
        self.b.ins().splat(F32X4, v)
    }
    fn cast(&mut self, t: cranelift_codegen::ir::Type, v: Value) -> Value {
        self.b.ins().bitcast(t, MemFlagsData::new().with_endianness(Endianness::Little), v)
    }
    fn min(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().fcmp(FloatCC::LessThan, a, b);
        let (x, y) = (self.cast(I32X4, a), self.cast(I32X4, b));
        let r = self.b.ins().bitselect(c, x, y);
        self.cast(F32X4, r)
    }
    fn max(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().fcmp(FloatCC::GreaterThan, a, b);
        let (x, y) = (self.cast(I32X4, a), self.cast(I32X4, b));
        let r = self.b.ins().bitselect(c, x, y);
        self.cast(F32X4, r)
    }
    fn shuffle(&mut self, x: Value, y: Value, m: [u8; 4]) -> Value {
        let bytes: [u8; 16] = std::array::from_fn(|k| m[k / 4] * 4 + (k % 4) as u8);
        let imm = self.b.func.dfg.immediates.push(ConstantData::from(&bytes[..]));
        let (x, y) = (self.cast(I8X16, x), self.cast(I8X16, y));
        let r = self.b.ins().shuffle(x, y, imm);
        self.cast(F32X4, r)
    }
    fn map(&mut self, m: u32, x: Value) -> Value {
        if m == 6 {
            return x;
        }
        if m == 7 {
            return self.b.ins().fneg(x);
        }
        let z = self.k(0.0);
        let p = self.max(x, z);
        match m {
            0 => p,
            1 => {
                let one = self.k(1.0);
                let q = self.min(p, one);
                self.b.ins().fsub(one, q)
            }
            2 => {
                let t = self.b.ins().fadd(p, p);
                let one = self.k(1.0);
                self.b.ins().fsub(t, one)
            }
            3 => {
                let t = self.b.ins().fadd(p, p);
                let one = self.k(1.0);
                self.b.ins().fsub(one, t)
            }
            4 => {
                let h = self.k(0.5);
                self.b.ins().fsub(p, h)
            }
            _ => {
                let h = self.k(0.5);
                self.b.ins().fsub(h, p)
            }
        }
    }
    fn scale(&mut self, op: u32, x: Value) -> Value {
        let mut x = x;
        if op & 1 != 0 {
            let h = self.k(0.5);
            x = self.b.ins().fsub(x, h);
        }
        match op >> 1 & 3 {
            0 => {}
            k => {
                let f = self.k([1.0, 2.0, 4.0, 0.5][k as usize]);
                x = self.b.ins().fmul(x, f);
            }
        }
        let (one, m) = (self.k(1.0), self.k(-1.0));
        let x = self.max(x, m);
        self.min(x, one)
    }
    /// Les voies rgb de `v`, l'alpha de `d`.
    fn rgb_of(&mut self, d: Value, v: Value) -> Value {
        self.shuffle(v, d, [0, 1, 2, 7])
    }
}

/// Traduit les combineurs : fn(*mut PsState) -> u32.
pub fn build(isa: &dyn TargetIsa, c: &Config) -> Function {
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
    let mut e = E { b };
    let zero = e.k(0.0);
    let mut r: [Option<Value>; 16] = [None; 16];
    r[0] = Some(zero);
    fn reg(e: &mut E, s: Value, r: &mut [Option<Value>; 16], k: u32) -> Value {
        match r[k as usize] {
            Some(v) => v,
            None => {
                let v = e.b.ins().load(F32X4, fl(), s, O_R + 16 * k as i32);
                r[k as usize] = Some(v);
                v
            }
        }
    }
    let byte = |w: u32, i: u32| w >> (24 - 8 * i) & 0xFF;
    let n = (c.control & 15).min(8) as usize;
    for k in 0..n {
        let i0 = if c.control & 0x1000 != 0 { k as i32 } else { 0 };
        let i1 = if c.control & 0x10000 != 0 { k as i32 } else { 0 };
        r[1] = Some(e.b.ins().load(F32X4, fl(), s, O_C0 + 16 * i0));
        r[2] = Some(e.b.ins().load(F32X4, fl(), s, O_C1 + 16 * i1));
        let (ci, ai, co, ao) = (c.color_i[k], c.alpha_i[k], c.color_o[k], c.alpha_o[k]);
        // Couleur : vecteur (voie alpha sans objet) ; alpha : vecteur dont seule la voie 3 compte.
        let mut input = |e: &mut E, b: u32, alpha: bool| -> Value {
            let v = reg(e, s, &mut r, b & 15);
            let v = if alpha {
                if b & 16 != 0 { v } else { e.shuffle(v, v, [2, 2, 2, 2]) }
            } else if b & 16 != 0 {
                e.shuffle(v, v, [3, 3, 3, 3])
            } else {
                v
            };
            e.map(b >> 5, v)
        };
        let uses_color = co & 0xFFF != 0;
        let uses_alpha = ao & 0xFFF != 0;
        let mux_r = if (co | ao) >> 14 & 1 != 0 {
            let v = input(&mut e, 12 | 16 | 6 << 5, false);
            let h = e.k(0.5);
            Some(e.b.ins().fcmp(FloatCC::GreaterThanOrEqual, v, h))
        } else {
            None
        };
        let sum = |e: &mut E, ab: Value, cd: Value, mux: bool| -> Value {
            if mux {
                let (x, y) = (e.cast(I32X4, cd), e.cast(I32X4, ab));
                let r = e.b.ins().bitselect(mux_r.unwrap(), x, y);
                e.cast(F32X4, r)
            } else {
                e.b.ins().fadd(ab, cd)
            }
        };
        let mut writes: Vec<(usize, Value, bool)> = Vec::new();
        if uses_color {
            let a = input(&mut e, byte(ci, 0), false);
            let b = input(&mut e, byte(ci, 1), false);
            let cc = input(&mut e, byte(ci, 2), false);
            let d = input(&mut e, byte(ci, 3), false);
            let prod = |e: &mut E, x: Value, y: Value, dot: bool| -> Value {
                let p = e.b.ins().fmul(x, y);
                if !dot {
                    return p;
                }
                let (q, w, v) = (e.b.ins().extractlane(p, 0u8), e.b.ins().extractlane(p, 1u8), e.b.ins().extractlane(p, 2u8));
                let t = e.b.ins().fadd(q, w);
                let t = e.b.ins().fadd(t, v);
                e.b.ins().splat(F32X4, t)
            };
            let pab = prod(&mut e, a, b, co >> 13 & 1 != 0);
            let pcd = prod(&mut e, cc, d, co >> 12 & 1 != 0);
            let op = co >> 15 & 7;
            if co & 15 != 0 {
                let mut v = e.scale(op, pcd);
                if co >> 18 & 1 != 0 {
                    v = e.shuffle(v, v, [0, 1, 2, 2]);
                }
                writes.push(((co & 15) as usize, v, co >> 18 & 1 != 0));
            }
            if co >> 4 & 15 != 0 {
                let mut v = e.scale(op, pab);
                if co >> 19 & 1 != 0 {
                    v = e.shuffle(v, v, [0, 1, 2, 2]);
                }
                writes.push(((co >> 4 & 15) as usize, v, co >> 19 & 1 != 0));
            }
            if co >> 8 & 15 != 0 {
                let t = sum(&mut e, pab, pcd, co >> 14 & 1 != 0);
                let v = e.scale(op, t);
                writes.push(((co >> 8 & 15) as usize, v, false));
            }
        }
        let mut alphas: Vec<(usize, Value)> = Vec::new();
        if uses_alpha {
            let a = input(&mut e, byte(ai, 0), true);
            let b = input(&mut e, byte(ai, 1), true);
            let cc = input(&mut e, byte(ai, 2), true);
            let d = input(&mut e, byte(ai, 3), true);
            let xab = e.b.ins().fmul(a, b);
            let xcd = e.b.ins().fmul(cc, d);
            let op = ao >> 15 & 7;
            if ao & 15 != 0 {
                let v = e.scale(op, xcd);
                alphas.push(((ao & 15) as usize, v));
            }
            if ao >> 4 & 15 != 0 {
                let v = e.scale(op, xab);
                alphas.push(((ao >> 4 & 15) as usize, v));
            }
            if ao >> 8 & 15 != 0 {
                let t = sum(&mut e, xab, xcd, ao >> 14 & 1 != 0);
                let v = e.scale(op, t);
                alphas.push(((ao >> 8 & 15) as usize, v));
            }
        }
        for (d, v, all) in writes {
            let old = reg(&mut e, s, &mut r, d as u32);
            r[d] = Some(if all { v } else { e.rgb_of(old, v) });
        }
        for (d, v) in alphas {
            let old = reg(&mut e, s, &mut r, d as u32);
            r[d] = Some(e.rgb_of(v, old));
        }
        r[0] = Some(zero);
    }
    let one = e.k(1.0);
    r[1] = Some(e.b.ins().load(F32X4, fl(), s, O_F0));
    r[2] = Some(e.b.ins().load(F32X4, fl(), s, O_F1));
    let out = if c.fin0 == 0 && c.fin1 == 0 {
        let v = reg(&mut e, s, &mut r, 12);
        let v = e.max(v, zero);
        e.min(v, one)
    } else {
        let clamp = |e: &mut E, v: Value| {
            let v = e.max(v, zero);
            e.min(v, one)
        };
        let get = |e: &mut E, r: &mut [Option<Value>; 16], b: u32| -> Value {
            let v = reg(e, s, r, b & 15);
            let v = if b & 16 != 0 { e.shuffle(v, v, [3, 3, 3, 3]) } else { v };
            let p = clamp(e, v);
            if b >> 5 & 1 != 0 {
                e.b.ins().fsub(one, p)
            } else {
                p
            }
        };
        let ef = get(&mut e, &mut r, byte(c.fin1, 0));
        let ff = get(&mut e, &mut r, byte(c.fin1, 1));
        let flags = byte(c.fin1, 3);
        let side = |e: &mut E, r: &mut [Option<Value>; 16], k: u32, inv: bool| -> Value {
            let v = reg(e, s, r, k);
            if inv {
                let p = clamp(e, v);
                e.b.ins().fsub(one, p)
            } else {
                e.max(v, zero)
            }
        };
        let r12 = side(&mut e, &mut r, 12, flags & 0x20 != 0);
        let v1 = side(&mut e, &mut r, 5, flags & 0x40 != 0);
        let mut sl = e.b.ins().fadd(r12, v1);
        if flags & 0x80 != 0 {
            sl = e.min(sl, one);
        }
        let efp = e.b.ins().fmul(ef, ff);
        r[15] = Some(e.rgb_of(zero, efp));
        r[14] = Some(e.rgb_of(zero, sl));
        let a = get(&mut e, &mut r, byte(c.fin0, 0));
        let b = get(&mut e, &mut r, byte(c.fin0, 1));
        let cc = get(&mut e, &mut r, byte(c.fin0, 2));
        let d = get(&mut e, &mut r, byte(c.fin0, 3));
        let x = e.b.ins().fmul(a, b);
        let na = e.b.ins().fsub(one, a);
        let y = e.b.ins().fmul(na, cc);
        let t = e.b.ins().fadd(x, y);
        let t = e.b.ins().fadd(t, d);
        let rgb = clamp(&mut e, t);
        let g = byte(c.fin1, 2);
        let gv = reg(&mut e, s, &mut r, g & 15);
        let gv = if g & 16 != 0 { gv } else { e.shuffle(gv, gv, [2, 2, 2, 2]) };
        let mut ga = clamp(&mut e, gv);
        if g >> 5 & 1 != 0 {
            ga = e.b.ins().fsub(one, ga);
        }
        e.rgb_of(ga, rgb)
    };
    e.b.ins().store(fl(), out, s, O_OUT);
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

    #[test]
    fn jit_vs_interp() {
        let mut jit = crate::jit::Jit::new(None, 0).unwrap();
        let mut x = 0x9876_5432_1ABC_DEFu64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as u32
        };
        let (mut bad, mut n) = (0, 0);
        for t in 0..1500u32 {
            let mut c = Config { control: (1 + rnd() % 8) | rnd() & 0x11000, fin0: rnd(), fin1: rnd(), ..Default::default() };
            for k in 0..8 {
                (c.color_i[k], c.alpha_i[k]) = (rnd(), rnd());
                (c.color_o[k], c.alpha_o[k]) = (rnd() & 0xFFFFF, rnd() & 0x3FFFF);
                // Destinations différentes (écritures simultanées au même registre : indéfinies).
                if rnd() % 2 == 0 {
                    c.color_o[k] = c.color_o[k] & !0xFFF | 0xDC0;
                }
            }
            if rnd() % 8 == 0 {
                c.fin0 = 0;
                c.fin1 = 0;
            }
            let f = build(&*jit.isa, &c);
            assert!(super::super::arm64_compiles(f.clone()));
            let (f, _) = jit.compile_code(t, f).unwrap();
            for _ in 0..4 {
                let mut a = PsState::default();
                for v in a.r.iter_mut().chain(a.c0.iter_mut()).chain(a.c1.iter_mut()).chain([&mut a.f0, &mut a.f1]) {
                    *v = std::array::from_fn(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0);
                }
                let mut b = a.clone();
                run(&c, &mut a);
                unsafe { f(&mut b as *mut PsState as *mut u8) };
                n += 1;
                if a.out.iter().zip(b.out).any(|(p, q)| (p - q).abs() > 1e-6) {
                    bad += 1;
                    if bad < 4 {
                        println!("{c:x?}\n{:?} / {:?}", a.out, b.out);
                    }
                }
            }
        }
        println!("combineurs : {n} exécutions, {bad} différences");
        assert_eq!(bad, 0);
    }
}
