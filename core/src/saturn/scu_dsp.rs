//! DSP de la SCU : programme de 256 mots, recompilé par blocs. L'interpréteur ne sert qu'aux essais. Les DMA
//! passent par un appel du runtime.
use std::collections::HashMap;
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use crate::jit::{BlockFn, Jit};

#[repr(C)]
#[derive(Clone)]
pub struct Dsp {
    /// Accumulateur, produit (48 bits étendus en signe), multiplicandes.
    pub ac: i64,
    pub p: i64,
    pub alu: i64,
    pub rx: u32,
    pub ry: u32,
    pub ra: u32,
    pub wa: u32,
    pub lop: u32,
    pub top: u32,
    pub pc: u32,
    pub ct: [u32; 4],
    pub s: u32,
    pub z: u32,
    pub c: u32,
    pub v: u32,
    /// En marche, fin signalée, interruption demandée par ENDI.
    pub ex: u32,
    pub e: u32,
    pub int: u32,
    /// DMA en cours : instructions restantes.
    pub t0: i32,
    pub ram: [u32; 256],
    pub dma_fn: usize,
    pub owner: usize,
    pub prog: [u32; 256],
    pub data_addr: u32,
    pub pause: bool,
    pub changed: bool,
}

impl Default for Dsp {
    fn default() -> Dsp {
        Dsp { ac: 0, p: 0, alu: 0, rx: 0, ry: 0, ra: 0, wa: 0, lop: 0, top: 0, pc: 0, ct: [0; 4], s: 0, z: 0, c: 0, v: 0, ex: 0, e: 0, int: 0, t0: 0, ram: [0; 256], dma_fn: 0, owner: 0, prog: [0; 256], data_addr: 0, pause: false, changed: true }
    }
}

fn sx48(v: i64) -> i64 {
    v << 16 >> 16
}
fn sx(v: u32, bits: u32) -> u32 {
    ((v << (32 - bits)) as i32 >> (32 - bits)) as u32
}

/// Le DSP vu de la DMA : (DSP, instruction, nombre) ; rend sa durée en instructions.
pub type DmaFn = extern "C" fn(*mut Dsp, u32, u32);

impl Dsp {
    pub fn cond(&self, c: u32) -> bool {
        let any = c & 1 != 0 && self.z != 0 || c & 2 != 0 && self.s != 0 || c & 4 != 0 && self.c != 0 || c & 8 != 0 && self.t0 > 0;
        any == (c & 0x20 != 0)
    }
    fn src(&self, s: u32, inc: &mut u32) -> u32 {
        let b = s & 3;
        if s & 4 != 0 {
            *inc |= 1 << b;
        }
        self.ram[(b * 64 + self.ct[b as usize]) as usize]
    }
    fn dest(&mut self, d: u32, v: u32, inc: &mut u32) {
        match d {
            0..=3 => {
                self.ram[(d * 64 + self.ct[d as usize]) as usize] = v;
                *inc |= 1 << d;
            }
            4 => self.rx = v,
            5 => self.p = v as i32 as i64,
            6 => self.ra = v & 0x1FF_FFFF,
            7 => self.wa = v & 0x1FF_FFFF,
            10 => self.lop = v & 0xFFF,
            11 => self.top = v & 0xFF,
            12..=15 => {
                self.ct[(d - 12) as usize] = v & 63;
                *inc &= !(1 << (d - 12));
            }
            _ => {}
        }
    }
    fn step_inc(&mut self, inc: u32) {
        for i in 0..4 {
            if inc & 1 << i != 0 {
                self.ct[i] = self.ct[i] + 1 & 63;
            }
        }
    }

    // --- Interpréteur de référence ---

    fn alu_op(&mut self, op: u32) {
        let (a, p) = (self.ac as u32, self.p as u32);
        let hi = self.ac & !0xFFFF_FFFFi64;
        let set = |d: &mut Dsp, r: u32, c: u32| {
            d.alu = hi | r as i64;
            d.z = (r == 0) as u32;
            d.s = r >> 31;
            d.c = c;
        };
        match op >> 26 & 15 {
            1 => set(self, a & p, 0),
            2 => set(self, a | p, 0),
            3 => set(self, a ^ p, 0),
            4 => {
                let (r, c) = a.overflowing_add(p);
                set(self, r, c as u32);
                self.v |= (!(a ^ p) & (a ^ r)) >> 31;
            }
            5 => {
                let (r, c) = a.overflowing_sub(p);
                set(self, r, c as u32);
                self.v |= ((a ^ p) & (a ^ r)) >> 31;
            }
            6 => {
                let m = (1i64 << 48) - 1;
                let r = (self.ac & m) + (self.p & m);
                let x = sx48(r);
                self.alu = x;
                self.z = (x == 0) as u32;
                self.s = (x < 0) as u32;
                self.c = (r >> 48 & 1) as u32;
                self.v |= ((!(self.ac ^ self.p) & (self.ac ^ x)) >> 47 & 1) as u32;
            }
            8 => set(self, (a as i32 >> 1) as u32, a & 1),
            9 => set(self, a.rotate_right(1), a & 1),
            10 => set(self, a << 1, a >> 31),
            11 => set(self, a.rotate_left(1), a >> 31),
            15 => set(self, a.rotate_left(8), a >> 24 & 1),
            _ => self.alu = self.ac,
        }
    }
    fn operate(&mut self, op: u32) {
        self.alu_op(op);
        let mut inc = 0;
        let mul = sx48(self.rx as i32 as i64 * self.ry as i32 as i64);
        let x = self.src(op >> 20 & 7, &mut 0);
        if op >> 22 & 1 != 0 && (op >> 25 & 1 != 0 || op >> 23 & 3 == 3) {
            inc |= 1 << (op >> 20 & 3);
        }
        let y = self.src(op >> 14 & 7, &mut 0);
        if op >> 16 & 1 != 0 && (op >> 19 & 1 != 0 || op >> 17 & 3 == 3) {
            inc |= 1 << (op >> 14 & 3);
        }
        if op >> 25 & 1 != 0 {
            self.rx = x;
        }
        match op >> 23 & 3 {
            2 => self.p = mul,
            3 => self.p = x as i32 as i64,
            _ => {}
        }
        if op >> 19 & 1 != 0 {
            self.ry = y;
        }
        match op >> 17 & 3 {
            1 => self.ac = 0,
            2 => self.ac = self.alu,
            3 => self.ac = y as i32 as i64,
            _ => {}
        }
        match op >> 12 & 3 {
            1 => {
                let v = op as u8 as i8 as i32 as u32;
                self.dest(op >> 8 & 15, v, &mut inc);
            }
            3 => {
                let s = op & 15;
                let v = match s {
                    0..=7 => self.src(s, &mut inc),
                    9 => self.alu as u32,
                    10 => (self.alu >> 16) as u32,
                    _ => u32::MAX,
                };
                self.dest(op >> 8 & 15, v, &mut inc);
            }
            _ => {}
        }
        self.step_inc(inc);
    }
    /// Instruction sans effet sur l'enchaînement (créneau de retard, LPS).
    fn simple(&mut self, op: u32) {
        match op >> 30 {
            0 => self.operate(op),
            2 => {
                self.mvi(op);
            }
            3 => match op >> 28 {
                12 => self.dma(op),
                15 => self.end(op),
                _ => {}
            },
            _ => {}
        }
    }
    fn mvi(&mut self, op: u32) -> Option<u32> {
        let v = if op >> 25 & 1 != 0 {
            if !self.cond(op >> 19 & 63) {
                return None;
            }
            sx(op, 19)
        } else {
            sx(op, 25)
        };
        let d = op >> 26 & 15;
        if d == 12 {
            return Some(v & 0xFF);
        }
        if d < 8 || d == 10 {
            let mut inc = 0;
            self.dest(d, v, &mut inc);
            self.step_inc(inc);
        }
        None
    }
    fn dma(&mut self, op: u32) {
        let n = if op & 0x2000 != 0 {
            let mut inc = 0;
            let v = self.src(op & 7, &mut inc);
            self.step_inc(inc);
            v
        } else {
            op
        } & 0xFF;
        // SAFETY : fonction donnée par la machine.
        let f: DmaFn = unsafe { std::mem::transmute(self.dma_fn) };
        f(self, op, n);
    }
    fn end(&mut self, op: u32) {
        self.ex = 0;
        if op >> 27 & 1 != 0 {
            self.e = 1;
            self.int = 1;
        }
    }
    /// Une instruction (avec son créneau) ; rend ses cycles.
    pub fn step(&mut self) -> u32 {
        let op = self.prog[self.pc as usize & 255];
        let next = self.pc + 1 & 255;
        let slot = self.prog[next as usize];
        let mut to = None;
        match op >> 28 {
            8..=11 => to = self.mvi(op).inspect(|_| self.top = next),
            13 => {
                if op >> 25 & 1 == 0 || self.cond(op >> 19 & 63) {
                    to = Some(op & 0xFF);
                }
            }
            14 => {
                if op >> 27 & 1 == 0 {
                    if self.lop != 0 {
                        self.lop -= 1;
                        to = Some(self.top);
                    }
                } else {
                    let mut n = 2;
                    loop {
                        self.simple(slot);
                        if self.lop == 0 {
                            break;
                        }
                        self.lop -= 1;
                        n += 1;
                    }
                    self.pc = next + 1 & 255;
                    return n;
                }
            }
            _ => self.simple(op),
        }
        match to {
            Some(t) => {
                self.simple(slot);
                self.pc = t;
                2
            }
            None => {
                self.pc = next;
                1
            }
        }
    }
}

// --- Traducteur ---

struct Tr<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    sig: SigRef,
}

macro_rules! off {
    ($f:ident) => {
        offset_of!(Dsp, $f) as i32
    };
}
const TRUSTED: fn() -> MemFlagsData = MemFlagsData::trusted;

impl Tr<'_> {
    fn ld(&mut self, o: i32) -> Value {
        self.b.ins().load(I32, TRUSTED(), self.ctx, o)
    }
    fn st(&mut self, o: i32, v: Value) {
        self.b.ins().store(TRUSTED(), v, self.ctx, o);
    }
    fn ld64(&mut self, o: i32) -> Value {
        self.b.ins().load(I64, TRUSTED(), self.ctx, o)
    }
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn b01(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }
    fn addr(&mut self, bank: u32) -> Value {
        let ct = self.ld(off!(ct) + 4 * bank as i32);
        let o = self.b.ins().ishl_imm_u(ct, 2);
        let o = self.b.ins().uextend(I64, o);
        let at = self.b.ins().iadd(self.ctx, o);
        self.b.ins().iadd_imm_s(at, (off!(ram) + 256 * bank as i32) as i64)
    }
    fn ram(&mut self, bank: u32) -> Value {
        let a = self.addr(bank);
        self.b.ins().load(I32, TRUSTED(), a, 0)
    }
    fn s48(&mut self, v: Value) -> Value {
        let t = self.b.ins().ishl_imm_u(v, 16);
        self.b.ins().sshr_imm_u(t, 16)
    }
    fn dest(&mut self, d: u32, v: Value, inc: &mut u32) {
        match d {
            0..=3 => {
                let a = self.addr(d);
                self.b.ins().store(TRUSTED(), v, a, 0);
                *inc |= 1 << d;
            }
            4 => self.st(off!(rx), v),
            5 => {
                let t = self.b.ins().sextend(I64, v);
                self.st(off!(p), t);
            }
            6 | 7 => {
                let t = self.b.ins().band_imm_u(v, 0x1FF_FFFF);
                self.st(if d == 6 { off!(ra) } else { off!(wa) }, t);
            }
            10 => {
                let t = self.b.ins().band_imm_u(v, 0xFFF);
                self.st(off!(lop), t);
            }
            11 => {
                let t = self.b.ins().band_imm_u(v, 0xFF);
                self.st(off!(top), t);
            }
            12..=15 => {
                let t = self.b.ins().band_imm_u(v, 63);
                self.st(off!(ct) + 4 * (d as i32 - 12), t);
                *inc &= !(1 << (d - 12));
            }
            _ => {}
        }
    }
    fn step_inc(&mut self, inc: u32) {
        for i in 0..4 {
            if inc & 1 << i != 0 {
                let c = self.ld(off!(ct) + 4 * i);
                let c = self.b.ins().iadd_imm_s(c, 1);
                let c = self.b.ins().band_imm_u(c, 63);
                self.st(off!(ct) + 4 * i, c);
            }
        }
    }
    /// Résultat de l'UAL (64 bits) ; drapeaux rangés.
    fn alu_op(&mut self, op: u32) -> Value {
        let ac = self.ld64(off!(ac));
        let kind = op >> 26 & 15;
        if !matches!(kind, 1..=6 | 8..=11 | 15) {
            self.st(off!(alu), ac);
            return ac;
        }
        let p64 = self.ld64(off!(p));
        if kind == 6 {
            let m = (1i64 << 48) - 1;
            let a = self.b.ins().band_imm_u(ac, m);
            let p = self.b.ins().band_imm_u(p64, m);
            let r = self.b.ins().iadd(a, p);
            let x = self.s48(r);
            self.st(off!(alu), x);
            let z = self.b.ins().icmp_imm_s(IntCC::Equal, x, 0);
            let z = self.b01(z);
            self.st(off!(z), z);
            let s = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
            let s = self.b01(s);
            self.st(off!(s), s);
            let c = self.b.ins().ushr_imm_u(r, 48);
            let c = self.b.ins().ireduce(I32, c);
            self.st(off!(c), c);
            let t1 = self.b.ins().bxor(ac, p64);
            let t1 = self.b.ins().bnot(t1);
            let t2 = self.b.ins().bxor(ac, x);
            let t = self.b.ins().band(t1, t2);
            let t = self.b.ins().ushr_imm_u(t, 47);
            let t = self.b.ins().ireduce(I32, t);
            let t = self.b.ins().band_imm_u(t, 1);
            let v = self.ld(off!(v));
            let v = self.b.ins().bor(v, t);
            self.st(off!(v), v);
            return x;
        }
        let a = self.b.ins().ireduce(I32, ac);
        let p = self.b.ins().ireduce(I32, p64);
        let zero = self.k(0);
        let (r, c) = match kind {
            1 => (self.b.ins().band(a, p), zero),
            2 => (self.b.ins().bor(a, p), zero),
            3 => (self.b.ins().bxor(a, p), zero),
            4 | 5 => {
                let (r, c) = if kind == 4 {
                    let r = self.b.ins().iadd(a, p);
                    let c = self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
                    (r, c)
                } else {
                    let r = self.b.ins().isub(a, p);
                    let c = self.b.ins().icmp(IntCC::UnsignedLessThan, a, p);
                    (r, c)
                };
                let c = self.b01(c);
                let mut t1 = self.b.ins().bxor(a, p);
                if kind == 4 {
                    t1 = self.b.ins().bnot(t1);
                }
                let t2 = self.b.ins().bxor(a, r);
                let t = self.b.ins().band(t1, t2);
                let t = self.b.ins().ushr_imm_u(t, 31);
                let v = self.ld(off!(v));
                let v = self.b.ins().bor(v, t);
                self.st(off!(v), v);
                (r, c)
            }
            8 => (self.b.ins().sshr_imm_u(a, 1), self.b.ins().band_imm_u(a, 1)),
            9 => (self.b.ins().rotr_imm_u(a, 1), self.b.ins().band_imm_u(a, 1)),
            10 => (self.b.ins().ishl_imm_u(a, 1), self.b.ins().ushr_imm_u(a, 31)),
            11 => (self.b.ins().rotl_imm_u(a, 1), self.b.ins().ushr_imm_u(a, 31)),
            _ => {
                let t = self.b.ins().ushr_imm_u(a, 24);
                (self.b.ins().rotl_imm_u(a, 8), self.b.ins().band_imm_u(t, 1))
            }
        };
        let hi = self.b.ins().ushr_imm_u(ac, 32);
        let hi = self.b.ins().ishl_imm_u(hi, 32);
        let r64 = self.b.ins().uextend(I64, r);
        let out = self.b.ins().bor(hi, r64);
        self.st(off!(alu), out);
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
        let z = self.b01(z);
        self.st(off!(z), z);
        let s = self.b.ins().ushr_imm_u(r, 31);
        self.st(off!(s), s);
        self.st(off!(c), c);
        out
    }
    fn operate(&mut self, op: u32) {
        let alu = self.alu_op(op);
        let mut inc = 0;
        let use_x = op >> 25 & 1 != 0 || op >> 23 & 3 == 3;
        let use_y = op >> 19 & 1 != 0 || op >> 17 & 3 == 3;
        let mul = (op >> 23 & 3 == 2).then(|| {
            let (x, y) = (self.ld(off!(rx)), self.ld(off!(ry)));
            let (x, y) = (self.b.ins().sextend(I64, x), self.b.ins().sextend(I64, y));
            let m = self.b.ins().imul(x, y);
            self.s48(m)
        });
        let x = use_x.then(|| self.ram(op >> 20 & 3));
        let y = use_y.then(|| self.ram(op >> 14 & 3));
        if use_x && op >> 22 & 1 != 0 {
            inc |= 1 << (op >> 20 & 3);
        }
        if use_y && op >> 16 & 1 != 0 {
            inc |= 1 << (op >> 14 & 3);
        }
        if op >> 25 & 1 != 0 {
            self.st(off!(rx), x.unwrap());
        }
        match op >> 23 & 3 {
            2 => self.st(off!(p), mul.unwrap()),
            3 => {
                let t = self.b.ins().sextend(I64, x.unwrap());
                self.st(off!(p), t);
            }
            _ => {}
        }
        if op >> 19 & 1 != 0 {
            self.st(off!(ry), y.unwrap());
        }
        match op >> 17 & 3 {
            1 => {
                let z = self.b.ins().iconst(I64, 0);
                self.st(off!(ac), z);
            }
            2 => self.st(off!(ac), alu),
            3 => {
                let t = self.b.ins().sextend(I64, y.unwrap());
                self.st(off!(ac), t);
            }
            _ => {}
        }
        match op >> 12 & 3 {
            1 => {
                let v = self.k(op as u8 as i8 as i32 as u32);
                self.dest(op >> 8 & 15, v, &mut inc);
            }
            3 => {
                let s = op & 15;
                let v = match s {
                    0..=7 => {
                        if s & 4 != 0 {
                            inc |= 1 << (s & 3);
                        }
                        self.ram(s & 3)
                    }
                    9 => self.b.ins().ireduce(I32, alu),
                    10 => {
                        let t = self.b.ins().ushr_imm_u(alu, 16);
                        self.b.ins().ireduce(I32, t)
                    }
                    _ => self.k(u32::MAX),
                };
                self.dest(op >> 8 & 15, v, &mut inc);
            }
            _ => {}
        }
        self.step_inc(inc);
    }
    /// Condition (I32 non nul : vraie).
    fn cond(&mut self, c: u32) -> Value {
        let mut any = self.k(0);
        for (bit, o) in [(1, off!(z)), (2, off!(s)), (4, off!(c))] {
            if c & bit != 0 {
                let f = self.ld(o);
                any = self.b.ins().bor(any, f);
            }
        }
        if c & 8 != 0 {
            let t = self.ld(off!(t0));
            let t = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, t, 0);
            let t = self.b01(t);
            any = self.b.ins().bor(any, t);
        }
        let r = self.b.ins().icmp_imm_s(if c & 0x20 != 0 { IntCC::NotEqual } else { IntCC::Equal }, any, 0);
        self.b01(r)
    }
    /// Suite exécutée si la condition est vraie.
    fn when(&mut self, c: Value, f: impl FnOnce(&mut Self)) {
        let (yes, cont) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(c, yes, &[], cont, &[]);
        self.b.seal_block(yes);
        self.b.switch_to_block(yes);
        f(self);
        self.b.ins().jump(cont, &[]);
        self.b.seal_block(cont);
        self.b.switch_to_block(cont);
    }
    fn simple(&mut self, op: u32) {
        match op >> 28 {
            0..=3 => self.operate(op),
            8..=11 => self.mvi(op),
            12 => {
                let n = if op & 0x2000 != 0 {
                    let s = op & 7;
                    let v = self.ram(s & 3);
                    if s & 4 != 0 {
                        self.step_inc(1 << (s & 3));
                    }
                    self.b.ins().band_imm_u(v, 0xFF)
                } else {
                    self.k(op & 0xFF)
                };
                let f = self.ld64(off!(dma_fn));
                let o = self.k(op);
                self.b.ins().call_indirect(self.sig, f, &[self.ctx, o, n]);
            }
            15 => {
                let z = self.k(0);
                self.st(off!(ex), z);
                if op >> 27 & 1 != 0 {
                    let one = self.k(1);
                    self.st(off!(e), one);
                    self.st(off!(int), one);
                }
            }
            _ => {}
        }
    }
    fn mvi(&mut self, op: u32) {
        let d = op >> 26 & 15;
        if !(d < 8 || d == 10) {
            return;
        }
        let put = |t: &mut Self, v: u32| {
            let v = t.k(v);
            let mut inc = 0;
            t.dest(d, v, &mut inc);
            t.step_inc(inc);
        };
        if op >> 25 & 1 != 0 {
            let c = self.cond(op >> 19 & 63);
            self.when(c, |t| put(t, sx(op, 19)));
        } else {
            put(self, sx(op, 25));
        }
    }
    fn exit(&mut self, pc: u32, n: u32) {
        let p = self.k(pc);
        self.st(off!(pc), p);
        let n = self.k(n);
        self.b.ins().return_(&[n]);
    }
}

/// Traduit le bloc qui commence en `pc`, jusqu'au prochain saut, DMA ou fin.
pub fn build(isa: &dyn TargetIsa, prog: &[u32; 256], pc: u32) -> Function {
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
    s.params.extend([I64, I32, I32].map(AbiParam::new));
    let sig = b.import_signature(s);
    let mut t = Tr { b, ctx, sig };
    let mut pc = pc & 255;
    let mut n = 0;
    loop {
        let op = prog[pc as usize];
        let next = pc + 1 & 255;
        let slot = prog[next as usize];
        n += 1;
        match op >> 28 {
            8..=11 if op >> 26 & 15 == 12 => {
                let go = if op >> 25 & 1 != 0 { t.cond(op >> 19 & 63) } else { t.k(1) };
                let v = sx(op, if op >> 25 & 1 != 0 { 19 } else { 25 }) & 0xFF;
                let (yes, no) = (t.b.create_block(), t.b.create_block());
                t.b.ins().brif(go, yes, &[], no, &[]);
                t.b.seal_block(yes);
                t.b.seal_block(no);
                t.b.switch_to_block(yes);
                let top = t.k(next);
                t.st(off!(top), top);
                t.simple(slot);
                t.exit(v, n + 1);
                t.b.switch_to_block(no);
                t.exit(next, n);
                break;
            }
            13 => {
                if op >> 25 & 1 == 0 {
                    t.simple(slot);
                    t.exit(op & 0xFF, n + 1);
                } else {
                    let c = t.cond(op >> 19 & 63);
                    let (yes, no) = (t.b.create_block(), t.b.create_block());
                    t.b.ins().brif(c, yes, &[], no, &[]);
                    t.b.seal_block(yes);
                    t.b.seal_block(no);
                    t.b.switch_to_block(yes);
                    t.simple(slot);
                    t.exit(op & 0xFF, n + 1);
                    t.b.switch_to_block(no);
                    t.exit(next, n);
                }
                break;
            }
            14 if op >> 27 & 1 == 0 => {
                // BTM.
                let lop = t.ld(off!(lop));
                let (yes, no) = (t.b.create_block(), t.b.create_block());
                t.b.ins().brif(lop, yes, &[], no, &[]);
                t.b.seal_block(yes);
                t.b.seal_block(no);
                t.b.switch_to_block(yes);
                let l = t.b.ins().iadd_imm_s(lop, -1);
                t.st(off!(lop), l);
                let top = t.ld(off!(top));
                t.simple(slot);
                t.st(off!(pc), top);
                let c = t.k(n + 1);
                t.b.ins().return_(&[c]);
                t.b.switch_to_block(no);
                t.exit(next, n);
                break;
            }
            14 => {
                // LPS : l'instruction suivante, LOP + 1 fois.
                let cyc0 = t.k(n + 1);
                let head = t.b.create_block();
                t.b.append_block_param(head, I32);
                let (more, out) = (t.b.create_block(), t.b.create_block());
                t.b.ins().jump(head, &[cyc0.into()]);
                t.b.switch_to_block(head);
                let cyc = t.b.block_params(head)[0];
                t.simple(slot);
                let lop = t.ld(off!(lop));
                t.b.ins().brif(lop, more, &[], out, &[]);
                t.b.seal_block(more);
                t.b.seal_block(out);
                t.b.switch_to_block(more);
                let l = t.b.ins().iadd_imm_s(lop, -1);
                t.st(off!(lop), l);
                let c = t.b.ins().iadd_imm_s(cyc, 1);
                t.b.ins().jump(head, &[c.into()]);
                t.b.seal_block(head);
                t.b.switch_to_block(out);
                let p = t.k(next + 1 & 255);
                t.st(off!(pc), p);
                t.b.ins().return_(&[cyc]);
                break;
            }
            12 | 15 => {
                t.simple(op);
                t.exit(next, n);
                break;
            }
            _ => {
                t.simple(op);
                if n >= 48 {
                    t.exit(next, n);
                    break;
                }
            }
        }
        pc = next;
    }
    let Tr { b, .. } = t;
    b.finalize(isa.frontend_config());
    func
}

/// DSP et ses blocs traduits (repris d'après le contenu du programme).
pub struct Core {
    pub d: Box<Dsp>,
    table: Vec<Option<BlockFn>>,
    known: HashMap<u64, BlockFn>,
    hash: u64,
    pub verify: bool,
    pub bad: u64,
    pub checked: u64,
}

impl Core {
    pub fn new() -> Core {
        Core { d: Default::default(), table: vec![None; 256], known: HashMap::new(), hash: 0, verify: false, bad: 0, checked: 0 }
    }
    /// Exécute `n` instructions au plus (la DMA est comptée).
    pub fn run(&mut self, jit: &mut Jit, n: i32) {
        let mut left = n;
        if self.d.ex == 0 {
            self.d.t0 = 0;
        }
        while left > 0 && self.d.ex != 0 {
            if self.d.changed {
                self.d.changed = false;
                // SAFETY : mots simples.
                let b = unsafe { std::slice::from_raw_parts(self.d.prog.as_ptr() as *const u8, 1024) };
                self.hash = crate::jit::hash_fast(b);
                self.table.fill(None);
            }
            let pc = self.d.pc as usize & 255;
            let f = match self.table[pc] {
                Some(f) => f,
                None => {
                    let key = self.hash.wrapping_add(pc as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let f = match self.known.get(&key) {
                        Some(f) => *f,
                        None => {
                            let func = build(&*jit.isa, &self.d.prog, pc as u32);
                            let (f, _) = jit.compile_code(0xFFFF_0000 | pc as u32, func).expect("programme du DSP de la SCU");
                            self.known.insert(key, f);
                            f
                        }
                    };
                    self.table[pc] = Some(f);
                    f
                }
            };
            let before = (self.verify && !self.uses_dma(pc)).then(|| self.d.clone());
            // SAFETY : bloc traduit pour cet état.
            let c = unsafe { f(&mut *self.d as *mut Dsp as *mut u8) };
            if let Some(mut r) = before {
                let mut done = 0;
                while done < c {
                    done += r.step();
                }
                self.checked += 1;
                if !same(&r, &self.d) || done != c {
                    self.bad += 1;
                }
            }
            left -= c as i32;
            self.d.t0 = (self.d.t0 - c as i32).max(0);
        }
    }
    fn uses_dma(&self, pc: usize) -> bool {
        (0..60).any(|i| self.d.prog[pc + i & 255] >> 28 == 12)
    }
}

pub fn same(a: &Dsp, b: &Dsp) -> bool {
    (a.ac, a.p, a.alu, a.rx, a.ry, a.ra, a.wa, a.lop, a.top, a.pc, a.ct) == (b.ac, b.p, b.alu, b.rx, b.ry, b.ra, b.wa, b.lop, b.top, b.pc, b.ct) && (a.s, a.z, a.c, a.v, a.ex, a.e, a.int) == (b.s, b.z, b.c, b.v, b.ex, b.e, b.int) && a.ram == b.ram
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" fn fake_dma(d: *mut Dsp, op: u32, n: u32) {
        // SAFETY : donné par l'essai.
        let d = unsafe { &mut *d };
        d.ram[(op & 255) as usize] ^= n.wrapping_mul(0x1234_5679);
        d.t0 = n as i32;
    }

    /// Programmes au hasard : interpréteur contre code recompilé.
    #[test]
    fn random() {
        let mut jit = Jit::with_opt(None, 0, "none").unwrap();
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 16) as u32
        };
        let (mut bad, mut steps) = (0, 0);
        let mut families = [0u32; 16];
        for round in 0..6000 {
            let mut d = Dsp { dma_fn: fake_dma as *const () as usize, ex: 1, ..Default::default() };
            for v in d.prog.iter_mut() {
                *v = rnd();
                if *v >> 30 == 1 {
                    *v &= 0x3FFF_FFFF;
                }
            }
            // LPS : pas d'écriture de LOP par l'instruction répétée (boucle sans fin).
            for i in 0..256 {
                if d.prog[i] >> 27 == 0x1D {
                    let o = &mut d.prog[i + 1 & 255];
                    if *o >> 30 == 0 && *o >> 12 & 1 != 0 && *o >> 8 & 15 == 10 {
                        *o ^= 0x100;
                    } else if *o >> 26 == 0x2A {
                        *o ^= 1 << 26;
                    }
                }
            }
            for v in d.ram.iter_mut() {
                *v = if rnd() & 1 != 0 { rnd() } else { rnd() & 0xFF };
            }
            d.ac = sx48((rnd() as i64) << 20 ^ rnd() as i64);
            d.p = sx48((rnd() as i64) << 20 ^ rnd() as i64);
            (d.rx, d.ry, d.ra, d.wa) = (rnd(), rnd(), rnd() & 0x1FF_FFFF, rnd() & 0x1FF_FFFF);
            (d.lop, d.top, d.pc) = (rnd() & 7, rnd() & 255, rnd() & 255);
            d.ct = [rnd() & 63, rnd() & 63, rnd() & 63, rnd() & 63];
            (d.s, d.z, d.c, d.v) = (rnd() & 1, rnd() & 1, rnd() & 1, rnd() & 1);
            d.t0 = (rnd() & 1) as i32;
            families[(d.prog[d.pc as usize] >> 28) as usize] += 1;
            if round % 1000 == 0 {
                jit = Jit::with_opt(None, 0, "none").unwrap();
            }
            let func = build(&*jit.isa, &d.prog, d.pc);
            let (f, _) = jit.compile_code(0, func).unwrap();
            let mut t = d.clone();
            let c = unsafe { f(&mut t as *mut Dsp as *mut u8) };
            let mut n = 0;
            while n < c {
                n += d.step();
                steps += 1;
            }
            if !same(&d, &t) || n != c || d.t0 != t.t0 {
                bad += 1;
            }
        }
        println!("DSP de la SCU : {steps} instructions, {bad} blocs différents, familles {families:?}");
        assert_eq!(bad, 0);
    }
}
