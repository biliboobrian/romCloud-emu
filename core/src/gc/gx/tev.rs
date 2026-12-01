//! Combineurs (TEV) : jusqu'à 16 étages, traduits en code machine pour chaque réglage, huit pixels à la fois (voies
//! de 16 bits). Les textures sont lues avant ; l'interpréteur de référence sert aux essais.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I16X8, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use crate::jit::Jit;

pub type Lanes = [i16; 8];

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Ctx {
    /// Couleurs interpolées (deux canaux).
    pub ras: [[Lanes; 4]; 2],
    /// Couleur lue par chaque étage.
    pub tex: [[Lanes; 4]; 16],
    /// Alpha de relief (étages indirects).
    pub bump: [Lanes; 16],
    pub out: [Lanes; 4],
    /// Voies qui passent le test d'alpha (0 ou −1).
    pub pass: Lanes,
    pub regs: [[i16; 4]; 4],
    pub konst: [[i16; 4]; 4],
    pub refs: [i16; 8],
}
impl Ctx {
    pub fn new() -> Ctx {
        Ctx { ras: [[[0; 8]; 4]; 2], tex: [[[0; 8]; 4]; 16], bump: [[0; 8]; 16], out: [[0; 8]; 4], pass: [0; 8], regs: [[0; 4]; 4], konst: [[0; 4]; 4], refs: [0; 8] }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Stage {
    pub color: u32,
    pub alpha: u32,
    /// Canal de couleur interpolée (0, 1 ; 5, 6 relief ; 7 nul).
    pub chan: u8,
    pub kc: u8,
    pub ka: u8,
    /// Permutations (2 bits par composante) des couleurs interpolées et de la texture.
    pub rs: u8,
    pub ts: u8,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Key {
    pub n: u8,
    pub s: [Stage; 16],
    /// Comparaisons d'alpha : comp0, comp1, opération.
    pub alpha: (u8, u8, u8),
}

impl Key {
    pub fn new(bp: &[u32; 256]) -> Key {
        let n = (bp[0] >> 10 & 15) as usize + 1;
        let mut k = Key { n: n as u8, ..Default::default() };
        let swap = |t: u32| -> u8 {
            let (x, y) = (bp[0xF6 + 2 * t as usize], bp[0xF7 + 2 * t as usize]);
            (x & 15 | (y & 15) << 4) as u8
        };
        for i in 0..n {
            let o = bp[0x28 + i / 2] >> (12 * (i & 1));
            let ks = bp[0xF6 + i / 2] >> (4 + 10 * (i & 1));
            let (c, a) = (bp[0xC0 + 2 * i], bp[0xC1 + 2 * i]);
            k.s[i] = Stage { color: c, alpha: a & !15, chan: (o >> 7 & 7) as u8, kc: (ks & 31) as u8, ka: (ks >> 5 & 31) as u8, rs: swap(a & 3), ts: swap(a >> 2 & 3) };
        }
        let f = bp[0xF3];
        k.alpha = ((f >> 16 & 7) as u8, (f >> 19 & 7) as u8, (f >> 22 & 3) as u8);
        k
    }
}

fn konst_frac(s: u8) -> i16 {
    [255, 223, 191, 159, 128, 96, 64, 32][(s & 7) as usize]
}

/// Interpréteur de référence d'une voie : rend (couleur, test d'alpha).
pub fn reference(k: &Key, c: &Ctx, l: usize) -> ([i16; 4], bool) {
    let mut r = c.regs;
    for i in 0..k.n as usize {
        let s = k.s[i];
        let ras: [i16; 4] = match s.chan {
            0 | 1 => std::array::from_fn(|j| c.ras[s.chan as usize][(s.rs >> (2 * j) & 3) as usize][l]),
            5 => [c.bump[i][l]; 4],
            6 => [c.bump[i][l] | c.bump[i][l] >> 5; 4],
            _ => [0; 4],
        };
        let tex: [i16; 4] = std::array::from_fn(|j| c.tex[i][(s.ts >> (2 * j) & 3) as usize][l]);
        let kc: [i16; 3] = match s.kc {
            0..=7 => [konst_frac(s.kc); 3],
            12..=15 => std::array::from_fn(|j| c.konst[s.kc as usize - 12][j]),
            16..=31 => [c.konst[(s.kc & 3) as usize][(s.kc as usize - 16) >> 2]; 3],
            _ => [0; 3],
        };
        let ka = match s.ka {
            0..=7 => konst_frac(s.ka),
            16..=31 => c.konst[(s.ka & 3) as usize][(s.ka as usize - 16) >> 2],
            _ => 0,
        };
        let cin = |x: u32, j: usize| -> i32 {
            (match x {
                0 | 2 | 4 | 6 => r[x as usize / 2][j],
                1 | 3 | 5 | 7 => r[x as usize / 2][3],
                8 => tex[j],
                9 => tex[3],
                10 => ras[j],
                11 => ras[3],
                12 => 255,
                13 => 128,
                14 => kc[j],
                _ => 0,
            }) as i32
        };
        let ain = |x: u32| -> i32 {
            (match x {
                0..=3 => r[x as usize][3],
                4 => tex[3],
                5 => ras[3],
                6 => ka,
                _ => 0,
            }) as i32
        };
        let (ce, ae) = (s.color, s.alpha);
        let sel = |e: u32, a: bool| if a { [e >> 13 & 7, e >> 10 & 7, e >> 7 & 7, e >> 4 & 7] } else { [e >> 12 & 15, e >> 8 & 15, e >> 4 & 15, e & 15] };
        let (cs, als) = (sel(ce, false), sel(ae, true));
        let ca: [[i32; 3]; 4] = std::array::from_fn(|q| std::array::from_fn(|j| if q < 3 { cin(cs[q], j) & 255 } else { cin(cs[q], j) }));
        let aa: [i32; 4] = std::array::from_fn(|q| if q < 3 { ain(als[q]) & 255 } else { ain(als[q]) });
        let combine = |e: u32, a: i32, b: i32, cc: i32, d: i32| -> i32 {
            let (bias, op, sc) = (e >> 16 & 3, e >> 18 & 1, e >> 20 & 3);
            let cc = cc + (cc >> 7);
            let sh = [0, 1, 2, 0][sc as usize];
            let t = (a * 256 + (b - a) * cc) << sh;
            let t = (t + if sc == 3 { 0 } else if op != 0 { 127 } else { 128 }) >> 8;
            let v = ((d + [0, 128, -128, 0][bias as usize]) << sh) + if op != 0 { -t } else { t };
            if sc == 3 {
                v >> 1
            } else {
                v
            }
        };
        let clamp = |e: u32, v: i32| if e >> 19 & 1 != 0 { v.clamp(0, 255) } else { v.clamp(-1024, 1023) };
        // Comparaison : mot formé des composantes choisies.
        let wide = |m: u32, q: usize| match m {
            0 => ca[q][0],
            1 => ca[q][1] << 8 | ca[q][0],
            _ => ca[q][2] << 16 | ca[q][1] << 8 | ca[q][0],
        };
        let test = |e: u32, x: i32, y: i32| if e >> 18 & 1 != 0 { x == y } else { x > y };
        let mut nc = [0i32; 3];
        for (j, v) in nc.iter_mut().enumerate() {
            let x = if ce >> 16 & 3 == 3 {
                let m = ce >> 20 & 3;
                let t = if m == 3 { test(ce, ca[0][j], ca[1][j]) } else { test(ce, wide(m, 0), wide(m, 1)) };
                ca[3][j] + if t { ca[2][j] } else { 0 }
            } else {
                combine(ce, ca[0][j], ca[1][j], ca[2][j], ca[3][j])
            };
            *v = clamp(ce, x);
        }
        let x = if ae >> 16 & 3 == 3 {
            let m = ae >> 20 & 3;
            let t = if m == 3 { test(ae, aa[0], aa[1]) } else { test(ae, wide(m, 0), wide(m, 1)) };
            aa[3] + if t { aa[2] } else { 0 }
        } else {
            combine(ae, aa[0], aa[1], aa[2], aa[3])
        };
        let na = clamp(ae, x);
        for j in 0..3 {
            r[(ce >> 22 & 3) as usize][j] = nc[j] as i16;
        }
        r[(ae >> 22 & 3) as usize][3] = na as i16;
    }
    let last = k.s[k.n as usize - 1];
    let (cd, ad) = ((last.color >> 22 & 3) as usize, (last.alpha >> 22 & 3) as usize);
    let o = [r[cd][0] & 255, r[cd][1] & 255, r[cd][2] & 255, r[ad][3] & 255];
    let t = |f: u8, x: i16| match f {
        0 => false,
        1 => o[3] < x,
        2 => o[3] == x,
        3 => o[3] <= x,
        4 => o[3] > x,
        5 => o[3] != x,
        6 => o[3] >= x,
        _ => true,
    };
    let (p, q) = (t(k.alpha.0, c.refs[0]), t(k.alpha.1, c.refs[1]));
    let pass = match k.alpha.2 {
        0 => p && q,
        1 => p || q,
        2 => p != q,
        _ => p == q,
    };
    (o, pass)
}

pub type TevFn = unsafe extern "C" fn(*mut Ctx);

struct Em<'a> {
    b: FunctionBuilder<'a>,
    c: Value,
    /// Valeurs déjà lues du contexte.
    loads: HashMap<i32, Value>,
    splats: HashMap<i32, Value>,
    consts: HashMap<i16, Value>,
}

impl Em<'_> {
    fn load(&mut self, off: usize) -> Value {
        let off = off as i32;
        if let Some(&v) = self.loads.get(&off) {
            return v;
        }
        let v = self.b.ins().load(I16X8, MemFlagsData::trusted(), self.c, off);
        self.loads.insert(off, v);
        v
    }
    fn splat_at(&mut self, off: usize) -> Value {
        let off = off as i32;
        if let Some(&v) = self.splats.get(&off) {
            return v;
        }
        let x = self.b.ins().load(I16, MemFlagsData::trusted(), self.c, off);
        let v = self.b.ins().splat(I16X8, x);
        self.splats.insert(off, v);
        v
    }
    fn k(&mut self, x: i16) -> Value {
        if let Some(&v) = self.consts.get(&x) {
            return v;
        }
        let i = self.b.ins().iconst(I16, x as u16 as i64);
        let v = self.b.ins().splat(I16X8, i);
        self.consts.insert(x, v);
        v
    }
    fn and(&mut self, v: Value, m: i16) -> Value {
        let k = self.k(m);
        self.b.ins().band(v, k)
    }
    fn clamp(&mut self, e: u32, v: Value) -> Value {
        let (lo, hi) = if e >> 19 & 1 != 0 { (0, 255) } else { (-1024, 1023) };
        let (lo, hi) = (self.k(lo), self.k(hi));
        let v = self.b.ins().smax(v, lo);
        self.b.ins().smin(v, hi)
    }
    /// Mélange ordinaire. `a`, `b`, `c` : 8 bits ; None : zéro connu.
    fn combine(&mut self, e: u32, a: Option<Value>, b: Option<Value>, c: Option<Value>, d: Option<Value>) -> Value {
        let (bias, op, sc) = (e >> 16 & 3, e >> 18 & 1, e >> 20 & 3);
        let sh = [0i64, 1, 2, 0][sc as usize];
        // t = a × (256 − c') + b × c', sur 16 bits sans signe.
        let cc = c.map(|c| {
            let h = self.b.ins().ushr_imm_u(c, 7);
            self.b.ins().iadd(c, h)
        });
        let t = match (a, b, cc) {
            (Some(a), Some(b), Some(cc)) => {
                let x = self.b.ins().ishl_imm_u(a, 8);
                let d = self.b.ins().isub(b, a);
                let m = self.b.ins().imul(d, cc);
                Some(self.b.ins().iadd(x, m))
            }
            (None, Some(b), Some(cc)) => Some(self.b.ins().imul(b, cc)),
            (Some(a), None, Some(cc)) => {
                let x = self.b.ins().ishl_imm_u(a, 8);
                let m = self.b.ins().imul(a, cc);
                Some(self.b.ins().isub(x, m))
            }
            (Some(a), _, None) => Some(self.b.ins().ishl_imm_u(a, 8)),
            (None, _, None) | (None, None, _) => None,
        };
        let t = t.map(|t| {
            let round = if sc == 3 { 0 } else if op != 0 { 127 >> sh } else { 128 >> sh };
            let t = if round != 0 {
                let k = self.k(round);
                self.b.ins().iadd(t, k)
            } else {
                t
            };
            self.b.ins().ushr_imm_u(t, 8 - sh)
        });
        let bv = [0i16, 128, -128, 0][bias as usize];
        let d = match (d, bv) {
            (d, 0) => d,
            (None, v) => Some(self.k(v)),
            (Some(d), v) => {
                let k = self.k(v);
                Some(self.b.ins().iadd(d, k))
            }
        };
        let d = if sh != 0 { d.map(|d| self.b.ins().ishl_imm_u(d, sh)) } else { d };
        let v = match (d, t) {
            (Some(d), Some(t)) if op != 0 => self.b.ins().isub(d, t),
            (Some(d), Some(t)) => self.b.ins().iadd(d, t),
            (None, Some(t)) if op != 0 => self.b.ins().ineg(t),
            (None, Some(t)) => t,
            (Some(d), None) => d,
            (None, None) => self.k(0),
        };
        if sc == 3 {
            self.b.ins().sshr_imm_u(v, 1)
        } else {
            v
        }
    }
    /// Comparaison de deux mots de 1 à 3 composantes : masque.
    fn test(&mut self, e: u32, n: usize, x: [Value; 3], y: [Value; 3]) -> Value {
        let eq = e >> 18 & 1 != 0;
        if n == 1 {
            return self.b.ins().icmp(if eq { IntCC::Equal } else { IntCC::UnsignedGreaterThan }, x[0], y[0]);
        }
        let join = |s: &mut Self, v: [Value; 3]| {
            let h = s.b.ins().ishl_imm_u(v[1], 8);
            s.b.ins().bor(h, v[0])
        };
        let (p, q) = (join(self, x), join(self, y));
        let low = self.b.ins().icmp(if eq { IntCC::Equal } else { IntCC::UnsignedGreaterThan }, p, q);
        if n == 2 {
            return low;
        }
        let same = self.b.ins().icmp(IntCC::Equal, x[2], y[2]);
        let m = self.b.ins().band(low, same);
        if eq {
            return m;
        }
        let gt = self.b.ins().icmp(IntCC::UnsignedGreaterThan, x[2], y[2]);
        self.b.ins().bor(m, gt)
    }
}

pub fn build(k: &Key, isa: &dyn TargetIsa) -> Function {
    use std::mem::offset_of;
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e = b.create_block();
    b.append_block_params_for_function_params(e);
    b.switch_to_block(e);
    let c = b.block_params(e)[0];
    let mut m = Em { b, c, loads: HashMap::new(), splats: HashMap::new(), consts: HashMap::new() };
    let o_regs = offset_of!(Ctx, regs);
    let mut r: Vec<[Value; 4]> = (0..4).map(|i| std::array::from_fn(|j| m.splat_at(o_regs + 8 * i + 2 * j))).collect();
    // Registres dont la valeur tient sur 8 bits (résultat borné d'un étage).
    let mut small = [[false; 4]; 4];
    for i in 0..k.n as usize {
        let s = k.s[i];
        let ras = |m: &mut Em, j: usize| match s.chan {
            0 | 1 => Some(m.load(offset_of!(Ctx, ras) + 64 * s.chan as usize + 16 * (s.rs as usize >> (2 * j) & 3))),
            5 => Some(m.load(offset_of!(Ctx, bump) + 16 * i)),
            6 => {
                let x = m.load(offset_of!(Ctx, bump) + 16 * i);
                let h = m.b.ins().ushr_imm_u(x, 5);
                Some(m.b.ins().bor(x, h))
            }
            _ => None,
        };
        let tex = |m: &mut Em, j: usize| m.load(offset_of!(Ctx, tex) + 64 * i + 16 * (s.ts as usize >> (2 * j) & 3));
        let kon = |m: &mut Em, q: usize, j: usize| m.splat_at(offset_of!(Ctx, konst) + 8 * q + 2 * j);
        let kc = |m: &mut Em, j: usize| match s.kc {
            0..=7 => Some(m.k(konst_frac(s.kc))),
            12..=15 => Some(kon(m, s.kc as usize - 12, j)),
            16..=31 => Some(kon(m, s.kc as usize & 3, (s.kc as usize - 16) >> 2)),
            _ => None,
        };
        // Valeur d'une entrée, et si elle tient sur 8 bits.
        let cin = |m: &mut Em, x: u32, j: usize| -> (Option<Value>, bool) {
            match x {
                0 | 2 | 4 | 6 => (Some(r[x as usize / 2][j]), small[x as usize / 2][j]),
                1 | 3 | 5 | 7 => (Some(r[x as usize / 2][3]), small[x as usize / 2][3]),
                8 => (Some(tex(m, j)), true),
                9 => (Some(tex(m, 3)), true),
                10 => (ras(m, j), true),
                11 => (ras(m, 3), true),
                12 => (Some(m.k(255)), true),
                13 => (Some(m.k(128)), true),
                14 => (kc(m, j), true),
                _ => (None, true),
            }
        };
        let ain = |m: &mut Em, x: u32| -> (Option<Value>, bool) {
            match x {
                0..=3 => (Some(r[x as usize][3]), small[x as usize][3]),
                4 => (Some(tex(m, 3)), true),
                5 => (ras(m, 3), true),
                6 => match s.ka {
                    0..=7 => (Some(m.k(konst_frac(s.ka))), true),
                    16..=31 => (Some(kon(m, s.ka as usize & 3, (s.ka as usize - 16) >> 2)), true),
                    _ => (None, true),
                },
                _ => (None, true),
            }
        };
        let byte = |m: &mut Em, v: (Option<Value>, bool)| v.0.map(|x| if v.1 { x } else { m.and(x, 255) });
        let (ce, ae) = (s.color, s.alpha);
        let cs = [ce >> 12 & 15, ce >> 8 & 15, ce >> 4 & 15, ce & 15];
        let als = [ae >> 13 & 7, ae >> 10 & 7, ae >> 7 & 7, ae >> 4 & 7];
        let mut ca = [[None; 3]; 4];
        for q in 0..4 {
            for j in 0..3 {
                let v = cin(&mut m, cs[q], j);
                ca[q][j] = if q < 3 { byte(&mut m, v) } else { v.0 };
            }
        }
        let mut aa = [None; 4];
        for q in 0..4 {
            let v = ain(&mut m, als[q]);
            aa[q] = if q < 3 { byte(&mut m, v) } else { v.0 };
        }
        let zero = m.k(0);
        let full = |q: usize| -> [Value; 3] { std::array::from_fn(|j| ca[q][j].unwrap_or(zero)) };
        let mut masks: [Option<Value>; 3] = [None; 3];
        if ce >> 16 & 3 == 3 {
            let n = ce >> 20 & 3;
            let (x, y) = (full(0), full(1));
            if n == 3 {
                for j in 0..3 {
                    masks[j] = Some(m.test(ce, 1, [x[j]; 3], [y[j]; 3]));
                }
            } else {
                let t = m.test(ce, n as usize + 1, x, y);
                masks = [Some(t); 3];
            }
        }
        let cmp_add = |m: &mut Em, t: Value, c: Option<Value>, d: Option<Value>| {
            let c = c.unwrap_or(zero);
            let x = m.b.ins().band(t, c);
            match d {
                Some(d) => m.b.ins().iadd(d, x),
                None => x,
            }
        };
        let mut nc = [zero; 3];
        for j in 0..3 {
            let v = match masks[j] {
                Some(t) => cmp_add(&mut m, t, ca[2][j], ca[3][j]),
                None => m.combine(ce, ca[0][j], ca[1][j], ca[2][j], ca[3][j]),
            };
            nc[j] = m.clamp(ce, v);
        }
        let na = if ae >> 16 & 3 == 3 {
            let n = ae >> 20 & 3;
            let t = if n == 3 {
                let (x, y) = (aa[0].unwrap_or(zero), aa[1].unwrap_or(zero));
                m.test(ae, 1, [x; 3], [y; 3])
            } else {
                m.test(ae, n as usize + 1, full(0), full(1))
            };
            cmp_add(&mut m, t, aa[2], aa[3])
        } else {
            m.combine(ae, aa[0], aa[1], aa[2], aa[3])
        };
        let na = m.clamp(ae, na);
        let (cd, ad) = ((ce >> 22 & 3) as usize, (ae >> 22 & 3) as usize);
        for j in 0..3 {
            r[cd][j] = nc[j];
            small[cd][j] = ce >> 19 & 1 != 0;
        }
        r[ad][3] = na;
        small[ad][3] = ae >> 19 & 1 != 0;
    }
    let last = k.s[k.n as usize - 1];
    let (cd, ad) = ((last.color >> 22 & 3) as usize, (last.alpha >> 22 & 3) as usize);
    let o = [m.and(r[cd][0], 255), m.and(r[cd][1], 255), m.and(r[cd][2], 255), m.and(r[ad][3], 255)];
    for (j, v) in o.into_iter().enumerate() {
        m.b.ins().store(MemFlagsData::trusted(), v, c, (offset_of!(Ctx, out) + 16 * j) as i32);
    }
    let t = |m: &mut Em, f: u8, i: usize| -> Value {
        let x = m.splat_at(offset_of!(Ctx, refs) + 2 * i);
        let cc = match f {
            0 => return m.k(0),
            1 => IntCC::SignedLessThan,
            2 => IntCC::Equal,
            3 => IntCC::SignedLessThanOrEqual,
            4 => IntCC::SignedGreaterThan,
            5 => IntCC::NotEqual,
            6 => IntCC::SignedGreaterThanOrEqual,
            _ => return m.k(-1),
        };
        m.b.ins().icmp(cc, o[3], x)
    };
    let (p, q) = (t(&mut m, k.alpha.0, 0), t(&mut m, k.alpha.1, 1));
    let v = match k.alpha.2 {
        0 => m.b.ins().band(p, q),
        1 => m.b.ins().bor(p, q),
        2 => m.b.ins().bxor(p, q),
        _ => {
            let x = m.b.ins().bxor(p, q);
            m.b.ins().bnot(x)
        }
    };
    m.b.ins().store(MemFlagsData::trusted(), v, c, offset_of!(Ctx, pass) as i32);
    m.b.ins().return_(&[]);
    let Em { mut b, .. } = m;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

/// Programme traduit (ou réglage, si la traduction est impossible).
pub struct Program {
    pub key: Key,
    f: Option<TevFn>,
}
unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Program {
    #[inline]
    pub fn run(&self, c: &mut Ctx) {
        match self.f {
            // SAFETY : code produit pour cette structure.
            Some(f) => unsafe { f(c) },
            None => {
                for l in 0..8 {
                    let (o, p) = reference(&self.key, c, l);
                    for j in 0..4 {
                        c.out[j][l] = o[j];
                    }
                    c.pass[l] = -(p as i16);
                }
            }
        }
    }
}

#[derive(Default)]
struct Inner {
    map: HashMap<Key, Arc<Program>>,
    jit: Option<Jit>,
    dir: Option<std::path::PathBuf>,
    /// Programme du dernier réglage.
    last: Option<Arc<Program>>,
}
unsafe impl Send for Inner {}

/// Programmes traduits d'une machine.
#[derive(Default, Clone)]
pub struct Programs(Arc<Mutex<Inner>>);

impl Programs {
    pub fn set_dir(&self, d: Option<&std::path::Path>) {
        self.0.lock().unwrap().dir = d.map(|d| d.to_path_buf());
    }
    pub fn get(&self, k: &Key) -> Arc<Program> {
        let mut g = self.0.lock().unwrap();
        if let Some(p) = &g.last {
            if p.key == *k {
                return p.clone();
            }
        }
        if let Some(p) = g.map.get(k).cloned() {
            g.last = Some(p.clone());
            return p;
        }
        if g.jit.is_none() {
            g.jit = Jit::new(g.dir.clone().as_deref(), 0).ok();
        }
        let f = g.jit.as_mut().and_then(|j| {
            let func = build(k, &*j.isa);
            let (f, _) = j.compile_code(0, func).ok()?;
            Some(unsafe { std::mem::transmute::<crate::jit::BlockFn, TevFn>(f) })
        });
        let p = Arc::new(Program { key: k.clone(), f });
        g.map.insert(k.clone(), p.clone());
        p
    }
    pub fn len(&self) -> usize {
        self.0.lock().unwrap().map.len()
    }
}
