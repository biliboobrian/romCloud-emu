//! DSP du SCSP : 128 pas exécutés à chaque échantillon, recompilés en une fonction. Les conversions flottantes
//! 16 ↔ 24 bits sont des routines du runtime ; l'interpréteur ne sert qu'aux essais.
use std::collections::HashMap;
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use crate::jit::{BlockFn, Jit};

#[repr(C)]
#[derive(Clone)]
pub struct Dsp {
    pub temp: [i32; 128],
    pub mems: [i32; 32],
    /// Entrées : mélange des voies (20 bits), puis CD (16 bits).
    pub mixs: [i32; 16],
    pub exts: [i32; 2],
    pub efreg: [i32; 16],
    pub coef: [i32; 64],
    pub madrs: [u32; 32],
    pub dec: u32,
    /// Masque et base (mots) du tampon circulaire.
    pub ring_mask: u32,
    pub ring_base: u32,
    pub ram: usize,
    unpack_fn: usize,
    pack_fn: usize,
    pub mpro: [u64; 128],
    pub changed: bool,
}

pub extern "C" fn unpack(v: u32) -> i32 {
    let sign = v >> 15 & 1;
    let mut e = v >> 11 & 15;
    let mut u = (v & 0x7FF) << 11;
    if e > 11 {
        e = 11;
        u |= sign << 22;
    } else {
        u |= (sign ^ 1) << 22;
    }
    u |= sign << 23;
    ((u << 8) as i32 >> 8) >> e
}
pub extern "C" fn pack(v: i32) -> u32 {
    let sign = (v >> 23 & 1) as u32;
    let t = ((v ^ v << 1) & 0xFF_FFFF) as u32;
    let e = (t.leading_zeros() - 8).min(12);
    let m = v << e.min(11);
    (m >> 11) as u32 & 0x7FF | sign << 15 | e << 11
}

fn s24(v: i32) -> i32 {
    v << 8 >> 8
}

impl Dsp {
    pub fn new() -> Box<Dsp> {
        Box::new(Dsp { temp: [0; 128], mems: [0; 32], mixs: [0; 16], exts: [0; 2], efreg: [0; 16], coef: [0; 64], madrs: [0; 32], dec: 0, ring_mask: 0x1FFF, ring_base: 0, ram: 0, unpack_fn: unpack as *const () as usize, pack_fn: pack as *const () as usize, mpro: [0; 128], changed: true })
    }
    /// Dernier pas non nul.
    fn last(&self) -> usize {
        self.mpro.iter().rposition(|&m| m != 0).map_or(0, |i| i + 1)
    }

    /// Interpréteur de référence.
    pub fn interpret(&mut self) {
        let (mut acc, mut frc, mut y_reg, mut adrs, mut memval) = (0i32, 0i32, 0i32, 0i32, 0i32);
        self.efreg = [0; 16];
        for step in 0..self.last() {
            let f = Fields::new(self.mpro[step]);
            let mut inputs = match f.ira {
                0..=0x1F => self.mems[f.ira],
                0x20..=0x2F => self.mixs[f.ira - 0x20] << 4,
                0x30 | 0x31 => self.exts[f.ira - 0x30] << 8,
                _ => 0,
            };
            inputs = s24(inputs);
            if f.iwt {
                self.mems[f.iwa] = memval;
                if f.ira == f.iwa {
                    inputs = memval;
                }
            }
            let t = self.temp[(f.tra + self.dec as usize) & 127];
            let mut b = if f.zero {
                0
            } else if f.bsel {
                acc
            } else {
                t
            };
            if f.negb {
                b = b.wrapping_neg();
            }
            let x = if f.xsel { inputs } else { t };
            let y = match f.ysel {
                0 => frc,
                1 => self.coef[f.coef],
                2 => y_reg >> 11 & 0x1FFF,
                _ => y_reg >> 4 & 0xFFF,
            };
            if f.yrl {
                y_reg = inputs;
            }
            let shifted = match f.shift {
                0 => acc.clamp(-0x80_0000, 0x7F_FFFF),
                1 => acc.wrapping_mul(2).clamp(-0x80_0000, 0x7F_FFFF),
                2 => s24(acc.wrapping_mul(2)),
                _ => s24(acc),
            };
            let y = y << 19 >> 19;
            acc = ((x as i64 * y as i64) >> 12) as i32;
            acc = acc.wrapping_add(b);
            if f.twt {
                self.temp[(f.twa + self.dec as usize) & 127] = shifted;
            }
            if f.frcl {
                frc = if f.shift == 3 { shifted & 0xFFF } else { shifted >> 11 & 0x1FFF };
            }
            if (f.mrd || f.mwt) && step & 1 != 0 {
                let mut a = self.madrs[f.masa];
                if !f.table {
                    a = a.wrapping_add(self.dec);
                }
                if f.adreb {
                    a = a.wrapping_add(adrs as u32 & 0xFFF);
                }
                if f.nxadr {
                    a = a.wrapping_add(1);
                }
                a &= if f.table { 0xFFFF } else { self.ring_mask };
                a = a.wrapping_add(self.ring_base) & 0x3FFFF;
                // SAFETY : RAM du son, 512 Ko.
                let p = unsafe { (self.ram as *mut u16).add(a as usize) };
                if f.mrd {
                    let w = unsafe { p.read().swap_bytes() } as u32;
                    memval = if f.nofl { s24((w << 8) as i32) } else { unpack(w) };
                }
                if f.mwt {
                    let w = if f.nofl { (shifted >> 8) as u32 } else { pack(shifted) };
                    unsafe { p.write((w as u16).swap_bytes()) };
                }
            }
            if f.adrl {
                adrs = if f.shift == 3 { shifted >> 12 & 0xFFF } else { inputs >> 16 };
            }
            if f.ewt {
                self.efreg[f.ewa] += shifted >> 8;
            }
        }
        self.dec = self.dec.wrapping_sub(1);
    }
}

struct Fields {
    tra: usize,
    twt: bool,
    twa: usize,
    xsel: bool,
    ysel: u32,
    ira: usize,
    iwt: bool,
    iwa: usize,
    table: bool,
    mwt: bool,
    mrd: bool,
    ewt: bool,
    ewa: usize,
    adrl: bool,
    frcl: bool,
    shift: u32,
    yrl: bool,
    negb: bool,
    zero: bool,
    bsel: bool,
    nofl: bool,
    coef: usize,
    masa: usize,
    adreb: bool,
    nxadr: bool,
}

impl Fields {
    /// Mots 0 à 3 du pas, le premier en tête.
    fn new(m: u64) -> Fields {
        let w = |i: u32| (m >> (48 - 16 * i)) as u16;
        let (a, b, c, d) = (w(0), w(1), w(2), w(3));
        let bit = |v: u16, n: u32| v >> n & 1 != 0;
        Fields {
            tra: (a >> 8 & 0x7F) as usize,
            twt: bit(a, 7),
            twa: (a & 0x7F) as usize,
            xsel: bit(b, 15),
            ysel: (b >> 13 & 3) as u32,
            ira: (b >> 6 & 0x3F) as usize,
            iwt: bit(b, 5),
            iwa: (b & 0x1F) as usize,
            table: bit(c, 15),
            mwt: bit(c, 14),
            mrd: bit(c, 13),
            ewt: bit(c, 12),
            ewa: (c >> 8 & 15) as usize,
            adrl: bit(c, 7),
            frcl: bit(c, 6),
            shift: (c >> 4 & 3) as u32,
            yrl: bit(c, 3),
            negb: bit(c, 2),
            zero: bit(c, 1),
            bsel: bit(c, 0),
            nofl: bit(d, 15),
            coef: (d >> 9 & 0x3F) as usize,
            masa: (d >> 2 & 0x1F) as usize,
            adreb: bit(d, 1),
            nxadr: bit(d, 0),
        }
    }
}

macro_rules! off {
    ($f:ident) => {
        offset_of!(Dsp, $f) as i32
    };
}

pub fn build(isa: &dyn TargetIsa, d: &Dsp) -> Function {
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
    b.seal_block(entry);
    let ctx = b.block_params(entry)[0];
    let mut s = Signature::new(call_conv);
    s.params.push(AbiParam::new(I32));
    s.returns.push(AbiParam::new(I32));
    let conv = b.import_signature(s);
    let fl = MemFlagsData::trusted();
    let dec = b.ins().load(I32, fl, ctx, off!(dec));
    let ram = b.ins().load(I64, fl, ctx, off!(ram));
    let rmask = b.ins().load(I32, fl, ctx, off!(ring_mask));
    let rbase = b.ins().load(I32, fl, ctx, off!(ring_base));
    let zero = b.ins().iconst(I32, 0);
    let lo = b.ins().iconst(I32, -0x80_0000);
    let hi = b.ins().iconst(I32, 0x7F_FFFF);
    for i in 0..16 {
        b.ins().store(fl, zero, ctx, off!(efreg) + 4 * i);
    }
    let sx24 = |b: &mut FunctionBuilder, v: Value| {
        let t = b.ins().ishl_imm_u(v, 8);
        b.ins().sshr_imm_u(t, 8)
    };
    let clamp = |b: &mut FunctionBuilder, v: Value| {
        let t = b.ins().smax(v, lo);
        b.ins().smin(t, hi)
    };
    let temp_at = |b: &mut FunctionBuilder, n: usize| {
        let a = b.ins().iadd_imm_s(dec, n as i64);
        let a = b.ins().band_imm_u(a, 127);
        let a = b.ins().uextend(I64, a);
        let a = b.ins().ishl_imm_u(a, 2);
        b.ins().iadd(ctx, a)
    };
    let (mut acc, mut frc, mut y_reg, mut adrs, mut memval) = (zero, zero, zero, zero, zero);
    for step in 0..d.last() {
        let f = Fields::new(d.mpro[step]);
        let needs_inputs = f.xsel || f.yrl || f.adrl && f.shift != 3;
        let mut inputs = zero;
        if needs_inputs {
            inputs = match f.ira {
                0..=0x1F => b.ins().load(I32, fl, ctx, off!(mems) + 4 * f.ira as i32),
                0x20..=0x2F => {
                    let v = b.ins().load(I32, fl, ctx, off!(mixs) + 4 * (f.ira as i32 - 0x20));
                    b.ins().ishl_imm_u(v, 4)
                }
                0x30 | 0x31 => {
                    let v = b.ins().load(I32, fl, ctx, off!(exts) + 4 * (f.ira as i32 - 0x30));
                    b.ins().ishl_imm_u(v, 8)
                }
                _ => zero,
            };
            inputs = sx24(&mut b, inputs);
        }
        if f.iwt {
            b.ins().store(fl, memval, ctx, off!(mems) + 4 * f.iwa as i32);
            if f.ira == f.iwa {
                inputs = memval;
            }
        }
        let t = if !f.xsel || !f.zero && !f.bsel {
            let a = temp_at(&mut b, f.tra);
            b.ins().load(I32, fl, a, off!(temp))
        } else {
            zero
        };
        let mut bv = if f.zero {
            zero
        } else if f.bsel {
            acc
        } else {
            t
        };
        if f.negb && !f.zero {
            bv = b.ins().ineg(bv);
        }
        let x = if f.xsel { inputs } else { t };
        let y = match f.ysel {
            0 => frc,
            1 => b.ins().load(I32, fl, ctx, off!(coef) + 4 * f.coef as i32),
            2 => {
                let v = b.ins().sshr_imm_u(y_reg, 11);
                b.ins().band_imm_u(v, 0x1FFF)
            }
            _ => {
                let v = b.ins().sshr_imm_u(y_reg, 4);
                b.ins().band_imm_u(v, 0xFFF)
            }
        };
        if f.yrl {
            y_reg = inputs;
        }
        let shifted = match f.shift {
            0 => clamp(&mut b, acc),
            1 => {
                let v = b.ins().ishl_imm_u(acc, 1);
                clamp(&mut b, v)
            }
            2 => {
                let v = b.ins().ishl_imm_u(acc, 1);
                sx24(&mut b, v)
            }
            _ => sx24(&mut b, acc),
        };
        let y = b.ins().ishl_imm_u(y, 19);
        let y = b.ins().sshr_imm_u(y, 19);
        let (x64, y64) = (b.ins().sextend(I64, x), b.ins().sextend(I64, y));
        let p = b.ins().imul(x64, y64);
        let p = b.ins().sshr_imm_u(p, 12);
        let p = b.ins().ireduce(I32, p);
        acc = b.ins().iadd(p, bv);
        if f.twt {
            let a = temp_at(&mut b, f.twa);
            b.ins().store(fl, shifted, a, off!(temp));
        }
        if f.frcl {
            frc = if f.shift == 3 {
                b.ins().band_imm_u(shifted, 0xFFF)
            } else {
                let v = b.ins().sshr_imm_u(shifted, 11);
                b.ins().band_imm_u(v, 0x1FFF)
            };
        }
        if (f.mrd || f.mwt) && step & 1 != 0 {
            let mut a = b.ins().load(I32, fl, ctx, off!(madrs) + 4 * f.masa as i32);
            if !f.table {
                a = b.ins().iadd(a, dec);
            }
            if f.adreb {
                let v = b.ins().band_imm_u(adrs, 0xFFF);
                a = b.ins().iadd(a, v);
            }
            if f.nxadr {
                a = b.ins().iadd_imm_s(a, 1);
            }
            a = if f.table { b.ins().band_imm_u(a, 0xFFFF) } else { b.ins().band(a, rmask) };
            a = b.ins().iadd(a, rbase);
            a = b.ins().band_imm_u(a, 0x3FFFF);
            let a = b.ins().uextend(I64, a);
            let a = b.ins().ishl_imm_u(a, 1);
            let a = b.ins().iadd(ram, a);
            let before = if f.mwt && f.mrd { Some(()) } else { None };
            let _ = before;
            if f.mrd {
                let w = b.ins().load(I16, fl, a, 0);
                let w = b.ins().bswap(w);
                let w = b.ins().uextend(I32, w);
                memval = if f.nofl {
                    let v = b.ins().ishl_imm_u(w, 8);
                    sx24(&mut b, v)
                } else {
                    let p = b.ins().load(I64, fl, ctx, off!(unpack_fn));
                    let call = b.ins().call_indirect(conv, p, &[w]);
                    b.inst_results(call)[0]
                };
            }
            if f.mwt {
                let w = if f.nofl {
                    b.ins().sshr_imm_u(shifted, 8)
                } else {
                    let p = b.ins().load(I64, fl, ctx, off!(pack_fn));
                    let call = b.ins().call_indirect(conv, p, &[shifted]);
                    b.inst_results(call)[0]
                };
                let w = b.ins().ireduce(I16, w);
                let w = b.ins().bswap(w);
                b.ins().store(fl, w, a, 0);
            }
        }
        if f.adrl {
            adrs = if f.shift == 3 {
                let v = b.ins().sshr_imm_u(shifted, 12);
                b.ins().band_imm_u(v, 0xFFF)
            } else {
                b.ins().sshr_imm_u(inputs, 16)
            };
        }
        if f.ewt {
            let v = b.ins().sshr_imm_u(shifted, 8);
            let o = b.ins().load(I32, fl, ctx, off!(efreg) + 4 * f.ewa as i32);
            let v = b.ins().iadd(o, v);
            b.ins().store(fl, v, ctx, off!(efreg) + 4 * f.ewa as i32);
        }
    }
    let nd = b.ins().iadd_imm_s(dec, -1);
    b.ins().store(fl, nd, ctx, off!(dec));
    let one = b.ins().icmp_imm_s(IntCC::Equal, zero, 0);
    let one = b.ins().uextend(I32, one);
    b.ins().return_(&[one]);
    b.finalize(isa.frontend_config());
    func
}

pub struct Core {
    pub d: Box<Dsp>,
    f: Option<BlockFn>,
    known: HashMap<u64, BlockFn>,
    pub compiled: u32,
}

impl Core {
    pub fn new() -> Core {
        Core { d: Dsp::new(), f: None, known: HashMap::new(), compiled: 0 }
    }
    /// Un échantillon.
    pub fn run(&mut self, jit: &mut Jit) {
        if self.d.changed {
            self.d.changed = false;
            if self.d.last() == 0 {
                self.f = None;
            } else {
                // SAFETY : mots simples.
                let b = unsafe { std::slice::from_raw_parts(self.d.mpro.as_ptr() as *const u8, 1024) };
                let h = crate::jit::hash_fast(b);
                self.f = Some(match self.known.get(&h) {
                    Some(f) => *f,
                    None => {
                        let func = build(&*jit.isa, &self.d);
                        let (f, _) = jit.compile_code(0xFFFE_0000, func).expect("programme du DSP du SCSP");
                        self.known.insert(h, f);
                        self.compiled += 1;
                        f
                    }
                });
            }
        }
        match self.f {
            // SAFETY : fonction traduite pour cet état.
            Some(f) => unsafe {
                f(&mut *self.d as *mut Dsp as *mut u8);
            },
            None => self.d.dec = self.d.dec.wrapping_sub(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Programmes au hasard : interpréteur contre code recompilé, plusieurs échantillons de suite.
    #[test]
    fn random() {
        let jit = &mut Jit::with_opt(None, 0, "none").unwrap();
        let mut x = 0xDEAD_BEEF_1234_5678u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 12) as u32
        };
        let mut bad = 0;
        for round in 0..400 {
            let mut d = Dsp::new();
            let n = 1 + rnd() % 128;
            for i in 0..n as usize {
                d.mpro[i] = (rnd() as u64) << 32 | rnd() as u64;
            }
            d.mpro[n as usize - 1] |= 1;
            for v in d.temp.iter_mut().chain(d.mems.iter_mut()) {
                *v = s24(rnd() as i32);
            }
            for v in d.mixs.iter_mut() {
                *v = (rnd() as i32) << 12 >> 12;
            }
            for v in d.exts.iter_mut() {
                *v = rnd() as i16 as i32;
            }
            for v in d.coef.iter_mut() {
                *v = rnd() as i16 as i32 >> 3;
            }
            for v in d.madrs.iter_mut() {
                *v = rnd() & 0xFFFF;
            }
            d.dec = rnd();
            d.ring_base = rnd() & 0x3F000;
            d.ring_mask = 0x1FFF << (rnd() & 3);
            d.ring_mask |= 0x1FFF;
            let mut ram: Vec<u16> = (0..0x40000).map(|_| rnd() as u16).collect();
            let mut ram2 = ram.clone();
            let mut e = d.clone();
            d.ram = ram.as_mut_ptr() as usize;
            e.ram = ram2.as_mut_ptr() as usize;
            let func = build(&*jit.isa, &e);
            let (f, _) = jit.compile_code(round, func).unwrap();
            for _ in 0..4 {
                d.interpret();
                unsafe { f(&mut *e as *mut Dsp as *mut u8) };
                let same = d.temp == e.temp && d.mems == e.mems && d.efreg == e.efreg && d.dec == e.dec;
                if !same || ram != ram2 {
                    bad += 1;
                    break;
                }
            }
        }
        println!("DSP du SCSP : {bad} programmes différents sur 400");
        assert_eq!(bad, 0);
    }
    #[test]
    fn floats() {
        // Aller et retour : jamais plus d'une unité de la mantisse d'écart.
        for v in (-0x80_0000..0x80_0000).step_by(37) {
            let w = unpack(pack(v));
            let tol = (v.abs() >> 10).max(2);
            assert!((w - v).abs() <= tol, "{v:X} → {w:X}");
        }
    }
}
