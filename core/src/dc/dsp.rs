//! DSP du son (AICA) : 128 pas par échantillon. Le programme est traduit en code machine (Cranelift) ;
//! l'interpréteur sert de référence aux essais.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::mem::offset_of;

use crate::jit::{BlockFn, Jit};

pub const STEPS: usize = 128;

#[repr(C)]
#[derive(Clone)]
pub struct Dsp {
    pub temp: [i32; 128],
    pub mems: [i32; 32],
    pub mixs: [i32; 16],
    pub exts: [i32; 2],
    pub efreg: [i32; 16],
    pub coef: [i32; 128],
    pub madrs: [u32; 64],
    pub memval: [i32; 4],
    pub acc: i32,
    pub y_reg: i32,
    pub frc: i32,
    pub adrs: i32,
    pub dec: u32,
    /// Taille et début du tampon circulaire, en mots de 16 bits.
    pub rbl: u32,
    pub rbp: u32,
    pub ram: *mut u8,
    pub pack: usize,
    pub mpro: [u16; 512],
}

/// Un pas, champs séparés.
#[derive(Clone, Copy)]
struct Step {
    tra: u32,
    twt: bool,
    twa: u32,
    xsel: bool,
    ysel: u32,
    ira: u32,
    iwt: bool,
    iwa: u32,
    table: bool,
    mwt: bool,
    mrd: bool,
    ewt: bool,
    ewa: u32,
    adrl: bool,
    frcl: bool,
    shift: u32,
    yrl: bool,
    negb: bool,
    zero: bool,
    bsel: bool,
    nofl: bool,
    masa: u32,
    adreb: bool,
    nxadr: bool,
}

fn step(w: &[u16]) -> Step {
    let f = |i: usize, s: u32, m: u32| (w[i] as u32 >> s) & m;
    let b = |i: usize, s: u32| f(i, s, 1) != 0;
    Step {
        tra: f(0, 9, 0x7F),
        twt: b(0, 8),
        twa: f(0, 1, 0x7F),
        xsel: b(1, 15),
        ysel: f(1, 13, 3),
        ira: f(1, 7, 0x3F),
        iwt: b(1, 6),
        iwa: f(1, 1, 0x1F),
        table: b(2, 15),
        mwt: b(2, 14),
        mrd: b(2, 13),
        ewt: b(2, 12),
        ewa: f(2, 8, 15),
        adrl: b(2, 7),
        frcl: b(2, 6),
        shift: f(2, 4, 3),
        yrl: b(2, 3),
        negb: b(2, 2),
        zero: b(2, 1),
        bsel: b(2, 0),
        nofl: b(3, 15),
        masa: f(3, 9, 0x3F),
        adreb: b(3, 8),
        nxadr: b(3, 7),
    }
}

fn sext24(v: i32) -> i32 {
    v << 8 >> 8
}
/// Flottant de 16 bits de la mémoire → 24 bits.
pub fn unpack(v: u16) -> i32 {
    let v = v as u32;
    let sign = v >> 15 & 1;
    let mut exp = v >> 11 & 15;
    let mut u = (v & 0x7FF) << 11;
    if exp > 11 {
        exp = 11;
        u |= sign << 22;
    } else {
        u |= (sign ^ 1) << 22;
    }
    u |= sign << 23;
    sext24(u as i32) >> exp
}
pub fn pack(val: i32) -> u16 {
    let sign = val >> 23 & 1;
    let mut t = (val ^ (val << 1)) & 0xFF_FFFF;
    let mut exp = 0;
    while exp < 12 && t & 0x80_0000 == 0 {
        t <<= 1;
        exp += 1;
    }
    let v = if exp < 12 { (val << exp) & 0x3F_FFFF } else { val << 11 };
    let v = v >> 11 & 0x7FF;
    (v | sign << 15 | exp << 11) as u16
}
extern "C" fn h_pack(v: i32, unpacking: u32) -> i32 {
    if unpacking != 0 {
        unpack(v as u16)
    } else {
        pack(v) as i32
    }
}

impl Dsp {
    pub fn new(ram: *mut u8) -> Dsp {
        Dsp { temp: [0; 128], mems: [0; 32], mixs: [0; 16], exts: [0; 2], efreg: [0; 16], coef: [0; 128], madrs: [0; 64], memval: [0; 4], acc: 0, y_reg: 0, frc: 0, adrs: 0, dec: 0, rbl: 0x2000, rbp: 0, ram, pack: h_pack as *const () as usize, mpro: [0; 512] }
    }
    /// Nombre de pas jusqu'au dernier qui fait quelque chose.
    fn len(&self) -> usize {
        (0..STEPS).rev().find(|&i| self.mpro[4 * i..4 * i + 4].iter().any(|&w| w != 0)).map_or(0, |i| i + 1)
    }
    pub fn empty(&self) -> bool {
        self.mpro.iter().all(|&w| w == 0)
    }

    /// Interpréteur de référence.
    pub fn interpret(&mut self) {
        self.efreg = [0; 16];
        self.acc = 0;
        self.frc = 0;
        self.y_reg = 0;
        self.adrs = 0;
        for i in 0..self.len() {
            let s = step(&self.mpro[4 * i..]);
            let mut inp = match s.ira {
                0..=0x1F => self.mems[s.ira as usize],
                0x20..=0x2F => sext24(self.mixs[s.ira as usize - 0x20] << 4),
                0x30 | 0x31 => sext24(self.exts[s.ira as usize - 0x30] << 8),
                _ => 0,
            };
            if s.iwt {
                let v = self.memval[i & 3];
                self.mems[s.iwa as usize] = v;
                if s.ira == s.iwa {
                    inp = v;
                }
            }
            let b = if s.zero {
                0
            } else {
                let v = if s.bsel { self.acc } else { self.temp[(s.tra.wrapping_add(self.dec) & 127) as usize] };
                if s.negb {
                    v.wrapping_neg()
                } else {
                    v
                }
            };
            let x = if s.xsel { inp } else { self.temp[(s.tra.wrapping_add(self.dec) & 127) as usize] };
            let y = match s.ysel {
                0 => self.frc,
                1 => self.coef[i],
                2 => self.y_reg >> 11 & 0x1FFF,
                _ => self.y_reg >> 4 & 0xFFF,
            };
            if s.yrl {
                self.y_reg = inp;
            }
            let shifted = match s.shift {
                0 => self.acc.clamp(-0x80_0000, 0x7F_FFFF),
                1 => self.acc.wrapping_mul(2).clamp(-0x80_0000, 0x7F_FFFF),
                2 => sext24(self.acc.wrapping_mul(2)),
                _ => sext24(self.acc),
            };
            let y = y << 19 >> 19;
            self.acc = ((x as i64 * y as i64) >> 12) as i32;
            self.acc = self.acc.wrapping_add(b);
            if s.twt {
                self.temp[(s.twa.wrapping_add(self.dec) & 127) as usize] = shifted;
            }
            if s.frcl {
                self.frc = if s.shift == 3 { shifted & 0xFFF } else { shifted >> 11 & 0x1FFF };
            }
            if (s.mrd || s.mwt) && i & 1 != 0 {
                let mut a = self.madrs[s.masa as usize];
                if !s.table {
                    a = a.wrapping_add(self.dec);
                }
                if s.adreb {
                    a = a.wrapping_add((self.adrs & 0xFFF) as u32);
                }
                if s.nxadr {
                    a = a.wrapping_add(1);
                }
                a = if s.table { a & 0xFFFF } else { a & (self.rbl - 1) };
                let p = ((a.wrapping_add(self.rbp) & 0xF_FFFF) * 2) as usize;
                // SAFETY : position dans les 2 Mo de la mémoire du son.
                unsafe {
                    let at = self.ram.add(p) as *mut u16;
                    if s.mrd {
                        let v = at.read_unaligned();
                        self.memval[(i + 2) & 3] = if s.nofl { (v as i16 as i32) << 8 } else { unpack(v) };
                    }
                    if s.mwt {
                        at.write_unaligned(if s.nofl { (shifted >> 8) as u16 } else { pack(shifted) });
                    }
                }
            }
            if s.adrl {
                self.adrs = if s.shift == 3 { shifted >> 12 & 0xFFF } else { inp >> 16 };
            }
            if s.ewt {
                self.efreg[s.ewa as usize] = self.efreg[s.ewa as usize].wrapping_add(shifted >> 8);
            }
        }
        self.dec = self.dec.wrapping_sub(1);
    }

    /// Traduit le programme courant.
    pub fn compile(&self, jit: &mut Jit) -> Result<BlockFn, String> {
        let f = self.build(&*jit.isa);
        Ok(jit.compile_code(0, f)?.0)
    }

    fn build(&self, isa: &dyn TargetIsa) -> Function {
        let mut sig = Signature::new(isa.default_call_conv());
        sig.params.push(AbiParam::new(I64));
        sig.returns.push(AbiParam::new(I32));
        let mut func = Function::with_name_signature(UserFuncName::default(), sig);
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let e = b.create_block();
        b.append_block_params_for_function_params(e);
        b.switch_to_block(e);
        let c = b.block_params(e)[0];
        let mut hs = Signature::new(isa.default_call_conv());
        hs.params.extend([I32, I32].map(AbiParam::new));
        hs.returns.push(AbiParam::new(I32));
        let hs = b.import_signature(hs);
        let fl = MemFlagsData::trusted();
        macro_rules! off {
            ($f:ident) => {
                offset_of!(Dsp, $f) as i32
            };
        }
        let zero = b.ins().iconst(I32, 0);
        for i in 0..16 {
            b.ins().store(fl, zero, c, off!(efreg) + 4 * i);
        }
        let dec = b.ins().load(I32, fl, c, off!(dec));
        let ram = b.ins().load(I64, fl, c, off!(ram));
        let packf = b.ins().load(I64, fl, c, off!(pack));
        let rbl = b.ins().load(I32, fl, c, off!(rbl));
        let rbp = b.ins().load(I32, fl, c, off!(rbp));
        let (mut acc, mut frc, mut yreg, mut adrs) = (zero, zero, zero, zero);
        let sx24 = |b: &mut FunctionBuilder, v: Value| {
            let x = b.ins().ishl_imm_u(v, 8);
            b.ins().sshr_imm_u(x, 8)
        };
        // Case de TEMP à l'indice variable.
        let temp = |b: &mut FunctionBuilder, k: u32| {
            let i = b.ins().iadd_imm_u(dec, k as i64);
            let i = b.ins().band_imm_u(i, 127);
            let i = b.ins().uextend(I64, i);
            let i = b.ins().ishl_imm_u(i, 2);
            b.ins().iadd(c, i)
        };
        for i in 0..self.len() {
            let s = step(&self.mpro[4 * i..]);
            let mut inp = match s.ira {
                0..=0x1F => b.ins().load(I32, fl, c, off!(mems) + 4 * s.ira as i32),
                0x20..=0x2F => {
                    let v = b.ins().load(I32, fl, c, off!(mixs) + 4 * (s.ira as i32 - 0x20));
                    let v = b.ins().ishl_imm_u(v, 4);
                    sx24(&mut b, v)
                }
                0x30 | 0x31 => {
                    let v = b.ins().load(I32, fl, c, off!(exts) + 4 * (s.ira as i32 - 0x30));
                    let v = b.ins().ishl_imm_u(v, 8);
                    sx24(&mut b, v)
                }
                _ => zero,
            };
            if s.iwt {
                let v = b.ins().load(I32, fl, c, off!(memval) + 4 * (i as i32 & 3));
                b.ins().store(fl, v, c, off!(mems) + 4 * s.iwa as i32);
                if s.ira == s.iwa {
                    inp = v;
                }
            }
            let t = if (!s.zero && !s.bsel) || !s.xsel {
                let p = temp(&mut b, s.tra);
                b.ins().load(I32, fl, p, off!(temp))
            } else {
                zero
            };
            let bv = if s.zero {
                zero
            } else {
                let v = if s.bsel { acc } else { t };
                if s.negb {
                    b.ins().ineg(v)
                } else {
                    v
                }
            };
            let x = if s.xsel { inp } else { t };
            let y = match s.ysel {
                0 => frc,
                1 => b.ins().load(I32, fl, c, off!(coef) + 4 * i as i32),
                2 => {
                    let v = b.ins().sshr_imm_u(yreg, 11);
                    b.ins().band_imm_u(v, 0x1FFF)
                }
                _ => {
                    let v = b.ins().sshr_imm_u(yreg, 4);
                    b.ins().band_imm_u(v, 0xFFF)
                }
            };
            if s.yrl {
                yreg = inp;
            }
            let shifted = match s.shift {
                0 | 1 => {
                    let v = if s.shift == 1 { b.ins().ishl_imm_u(acc, 1) } else { acc };
                    let (lo, hi) = (b.ins().iconst(I32, -0x80_0000i64 as u32 as i64), b.ins().iconst(I32, 0x7F_FFFF));
                    let v = b.ins().smax(v, lo);
                    b.ins().smin(v, hi)
                }
                2 => {
                    let v = b.ins().ishl_imm_u(acc, 1);
                    sx24(&mut b, v)
                }
                _ => sx24(&mut b, acc),
            };
            let y = b.ins().ishl_imm_u(y, 19);
            let y = b.ins().sshr_imm_u(y, 19);
            let (x, y) = (b.ins().sextend(I64, x), b.ins().sextend(I64, y));
            let p = b.ins().imul(x, y);
            let p = b.ins().sshr_imm_u(p, 12);
            let p = b.ins().ireduce(I32, p);
            acc = b.ins().iadd(p, bv);
            if s.twt {
                let p = temp(&mut b, s.twa);
                b.ins().store(fl, shifted, p, off!(temp));
            }
            if s.frcl {
                frc = if s.shift == 3 {
                    b.ins().band_imm_u(shifted, 0xFFF)
                } else {
                    let v = b.ins().sshr_imm_u(shifted, 11);
                    b.ins().band_imm_u(v, 0x1FFF)
                };
            }
            if (s.mrd || s.mwt) && i & 1 != 0 {
                let mut a = b.ins().load(I32, fl, c, off!(madrs) + 4 * s.masa as i32);
                if !s.table {
                    a = b.ins().iadd(a, dec);
                }
                if s.adreb {
                    let v = b.ins().band_imm_u(adrs, 0xFFF);
                    a = b.ins().iadd(a, v);
                }
                if s.nxadr {
                    a = b.ins().iadd_imm_u(a, 1);
                }
                a = if s.table {
                    b.ins().band_imm_u(a, 0xFFFF)
                } else {
                    let m = b.ins().iadd_imm_s(rbl, -1);
                    b.ins().band(a, m)
                };
                let a = b.ins().iadd(a, rbp);
                let a = b.ins().band_imm_u(a, 0xF_FFFF);
                let a = b.ins().uextend(I64, a);
                let a = b.ins().ishl_imm_u(a, 1);
                let at = b.ins().iadd(ram, a);
                if s.mrd {
                    let v = if s.nofl {
                        let v = b.ins().sload16(I32, fl, at, 0);
                        b.ins().ishl_imm_u(v, 8)
                    } else {
                        let v = b.ins().uload16(I32, fl, at, 0);
                        let one = b.ins().iconst(I32, 1);
                        let k = b.ins().call_indirect(hs, packf, &[v, one]);
                        b.inst_results(k)[0]
                    };
                    b.ins().store(fl, v, c, off!(memval) + 4 * ((i as i32 + 2) & 3));
                }
                if s.mwt {
                    let v = if s.nofl {
                        b.ins().sshr_imm_u(shifted, 8)
                    } else {
                        let k = b.ins().call_indirect(hs, packf, &[shifted, zero]);
                        b.inst_results(k)[0]
                    };
                    let v = b.ins().ireduce(I16, v);
                    b.ins().store(fl, v, at, 0);
                }
            }
            if s.adrl {
                adrs = if s.shift == 3 {
                    let v = b.ins().sshr_imm_u(shifted, 12);
                    b.ins().band_imm_u(v, 0xFFF)
                } else {
                    b.ins().sshr_imm_u(inp, 16)
                };
            }
            if s.ewt {
                let o = off!(efreg) + 4 * s.ewa as i32;
                let v = b.ins().load(I32, fl, c, o);
                let k = b.ins().sshr_imm_u(shifted, 8);
                let v = b.ins().iadd(v, k);
                b.ins().store(fl, v, c, o);
            }
        }
        let d = b.ins().iadd_imm_s(dec, -1);
        b.ins().store(fl, d, c, off!(dec));
        for (v, o) in [(acc, off!(acc)), (frc, off!(frc)), (yreg, off!(y_reg)), (adrs, off!(adrs))] {
            b.ins().store(fl, v, c, o);
        }
        let _ = IntCC::Equal;
        b.ins().return_(&[zero]);
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
        func
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flottants() {
        for v in 0..=0xFFFFu32 {
            let x = unpack(v as u16);
            assert_eq!(unpack(pack(x)), x, "{v:04x}");
        }
    }

    /// Programmes au hasard : traduits et interprétés.
    #[test]
    fn traduit_contre_interprete() {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 16) as u32
        };
        let mut jit = Jit::new(None, 0).unwrap();
        for round in 0..400 {
            let mut ram: Vec<u8> = (0..0x20_0000u32).map(|i| (i.wrapping_mul(0x9E37_79B9) >> 13) as u8).collect();
            let mut d = Dsp::new(ram.as_mut_ptr());
            let n = 1 + rnd() as usize % 128;
            for w in &mut d.mpro[..4 * n] {
                *w = rnd() as u16;
            }
            for v in d.temp.iter_mut().chain(&mut d.mems).chain(&mut d.memval) {
                *v = sext24(rnd() as i32);
            }
            for v in &mut d.mixs {
                *v = (rnd() as i32) << 12 >> 12;
            }
            d.exts = [rnd() as i16 as i32, rnd() as i16 as i32];
            for v in &mut d.coef {
                *v = (rnd() as i32) << 19 >> 19;
            }
            for v in &mut d.madrs {
                *v = rnd() & 0xFFFF;
            }
            d.dec = rnd();
            d.rbl = 0x2000 << (rnd() & 3);
            d.rbp = (rnd() & 0x1FF) << 10;
            let f = d.compile(&mut jit).unwrap();
            let mut ram2 = ram.clone();
            let mut e = d.clone();
            e.ram = ram2.as_mut_ptr();
            for k in 0..4 {
                unsafe { f(&mut d as *mut Dsp as *mut u8) };
                e.interpret();
                assert!(d.temp == e.temp && d.mems == e.mems && d.efreg == e.efreg && d.memval == e.memval && d.dec == e.dec && d.acc == e.acc, "tour {round} passage {k}");
                assert!(ram == ram2, "tour {round} : mémoire");
            }
        }
    }
}
