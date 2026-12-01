//! DSP recompilé : blocs d'instructions de la mémoire de programme (IRAM) traduits en code machine d'après la
//! description de `dsp_ops` ; matériel du DSP (boîtes aux lettres, DMA, accélérateur). La ROM du DSP n'est pas
//! disponible : un programme qui y saute est arrêté et signalé.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::mem::offset_of;

use super::dsp_ops::{ends, exec, size, At, State, M, SR_EXT, SR_INT};
use crate::jit::Jit;

/// Accélérateur : lecture d'échantillons de l'ARAM.
#[derive(Clone, Default, PartialEq, Debug)]
struct Acc {
    start: u32,
    end: u32,
    cur: u32,
    fmt: u16,
    gain: u16,
    ps: u16,
    y1: u16,
    y2: u16,
    input: u16,
    stopped: bool,
}

#[repr(C)]
pub struct Ctx {
    pub s: State,
    helpers: [usize; 5],
    pub dram: Vec<u16>,
    pub iram: Vec<u16>,
    ifx: [u16; 256],
    acc: Acc,
    /// Boîtes : 0 du DSP vers le processeur, 1 du processeur vers le DSP (bit 31 : pleine).
    mbox: [u32; 2],
    exceptions: u32,
    ext: bool,
    irq: bool,
    iram_changed: bool,
    ram: (*mut u8, usize),
    aram: (*mut u8, usize),
    pub log: Vec<String>,
}

// SAFETY : pointeurs valables pendant `run` seulement, sur le fil de la machine.
unsafe impl Send for Ctx {}

unsafe extern "C" fn h_read(c: *mut Ctx, a: u32) -> u32 {
    unsafe { &mut *c }.read(a as u16) as u32
}
unsafe extern "C" fn h_write(c: *mut Ctx, a: u32, v: u32) {
    unsafe { &mut *c }.write(a as u16, v as u16)
}
unsafe extern "C" fn h_iread(c: *mut Ctx, a: u32) -> u32 {
    unsafe { &*c }.iread(a as u16) as u32
}
unsafe extern "C" fn h_push(c: *mut Ctx, s: u32, v: u32) {
    unsafe { &mut *c }.s.push(s as usize, v as u16)
}
unsafe extern "C" fn h_pop(c: *mut Ctx, s: u32) -> u32 {
    unsafe { &mut *c }.s.pop(s as usize) as u32
}

impl Ctx {
    fn new() -> Ctx {
        Ctx {
            s: State::default(),
            helpers: [h_read as *const () as usize, h_write as *const () as usize, h_iread as *const () as usize, h_push as *const () as usize, h_pop as *const () as usize],
            dram: vec![0; 0x1000],
            iram: vec![0; 0x1000],
            ifx: [0; 256],
            acc: Acc::default(),
            mbox: [0; 2],
            exceptions: 0,
            ext: false,
            irq: false,
            iram_changed: false,
            ram: (std::ptr::null_mut(), 0),
            aram: (std::ptr::null_mut(), 0),
            log: Vec::new(),
        }
    }
    fn iread(&self, a: u16) -> u16 {
        if a < 0x1000 {
            self.iram[a as usize]
        } else {
            0
        }
    }
    fn read(&mut self, a: u16) -> u16 {
        match a >> 12 {
            0 => self.dram[a as usize],
            15 => self.ifx_read(a as u8),
            _ => 0,
        }
    }
    fn write(&mut self, a: u16, v: u16) {
        match a >> 12 {
            0 => self.dram[a as usize] = v,
            15 => self.ifx_write(a as u8, v),
            _ => {}
        }
    }

    fn ifx_read(&mut self, a: u8) -> u16 {
        match a {
            0xFC => (self.mbox[0] >> 16) as u16,
            0xFD => {
                self.mbox[0] &= 0x7FFF_FFFF;
                self.mbox[0] as u16
            }
            0xFE => (self.mbox[1] >> 16) as u16,
            0xFF => {
                let v = self.mbox[1] as u16;
                self.mbox[1] &= 0x7FFF_FFFF;
                v
            }
            0xD1 => self.acc.fmt,
            0xD3 => self.acc_raw(),
            0xD4 => (self.acc.start >> 16) as u16,
            0xD5 => self.acc.start as u16,
            0xD6 => (self.acc.end >> 16) as u16,
            0xD7 => self.acc.end as u16,
            0xD8 => (self.acc.cur >> 16) as u16,
            0xD9 => self.acc.cur as u16,
            0xDA => self.acc.ps,
            0xDB => self.acc.y1,
            0xDC => self.acc.y2,
            0xDD => self.acc_sample(),
            0xDE => self.acc.gain,
            0xDF => self.acc.input,
            _ => self.ifx[a as usize],
        }
    }
    fn ifx_write(&mut self, a: u8, v: u16) {
        let hi = |o: u32, m: u32| (o & 0xFFFF | (v as u32) << 16) & m;
        let lo = |o: u32, m: u32| (o & 0xFFFF_0000 | v as u32) & m;
        const A: u32 = 0x3FFF_FFFF;
        const C: u32 = 0xBFFF_FFFF;
        match a {
            0xFB => self.irq |= v & 1 != 0,
            0xFC => self.mbox[0] = self.mbox[0] & 0xFFFF | (v as u32 & 0x7FFF) << 16,
            0xFD => self.mbox[0] = self.mbox[0] & 0xFFFF_0000 | v as u32 | 0x8000_0000,
            0xFE => self.mbox[1] = self.mbox[1] & 0xFFFF | (v as u32 & 0x7FFF) << 16,
            0xFF => self.mbox[1] = self.mbox[1] & 0xFFFF_0000 | v as u32 | 0x8000_0000,
            0xCB => {
                self.ifx[0xCB] = v;
                if self.ifx[0xEF] == 0 {
                    self.dma();
                }
                self.ifx[0xC9] &= !4;
                self.ifx[0xCB] = 0;
            }
            0xD1 => self.acc.fmt = v,
            0xD3 => {
                if self.acc.cur >> 31 != 0 {
                    let p = self.acc.cur.wrapping_mul(2) as usize & 0x0FFF_FFFF;
                    if p + 2 <= self.aram.1 {
                        // SAFETY : borné à l'ARAM de la machine.
                        unsafe {
                            *self.aram.0.add(p) = (v >> 8) as u8;
                            *self.aram.0.add(p + 1) = v as u8;
                        }
                    }
                    self.acc.cur = self.acc.cur.wrapping_add(1) & C;
                    self.exceptions |= 1 << 4;
                }
            }
            0xD4 => self.acc.start = hi(self.acc.start, A),
            0xD5 => self.acc.start = lo(self.acc.start, A),
            0xD6 => self.acc.end = hi(self.acc.end, A),
            0xD7 => self.acc.end = lo(self.acc.end, A),
            0xD8 => self.acc.cur = hi(self.acc.cur, C),
            0xD9 => self.acc.cur = lo(self.acc.cur, C),
            0xDA => self.acc.ps = v & 0x7F,
            0xDB => self.acc.y1 = v,
            0xDC => {
                self.acc.y2 = v;
                self.acc.stopped = false;
            }
            0xDE => self.acc.gain = v,
            0xDF => self.acc.input = v,
            _ => self.ifx[a as usize] = v,
        }
    }

    /// Copie entre la mémoire vive et les mémoires du DSP (longueur en octets).
    fn dma(&mut self) {
        let addr = ((self.ifx[0xCE] as u32) << 16 | self.ifx[0xCF] as u32) as usize & 0x03FF_FFFF;
        let (ctl, at, n) = (self.ifx[0xC9], self.ifx[0xCD] as usize, self.ifx[0xCB] as usize / 2);
        for i in 0..n {
            let p = addr + 2 * i;
            if p + 2 > self.ram.1 {
                break;
            }
            let k = (at + i) & 0xFFF;
            // SAFETY : borné à la mémoire vive de la machine.
            unsafe {
                let q = self.ram.0.add(p) as *mut u16;
                match ctl & 3 {
                    0 => self.dram[k] = u16::from_be(q.read_unaligned()),
                    1 => q.write_unaligned(self.dram[k].to_be()),
                    2 => {
                        self.iram[k] = u16::from_be(q.read_unaligned());
                        self.iram_changed = true;
                    }
                    _ => {}
                }
            }
        }
    }

    fn byte(&self, a: u32) -> u16 {
        let a = a as usize & 0x7FFF_FFFF;
        if a < self.aram.1 {
            // SAFETY : borné à l'ARAM de la machine.
            unsafe { *self.aram.0.add(a) as u16 }
        } else {
            0
        }
    }
    fn acc_value(&self) -> u16 {
        let c = self.acc.cur;
        match self.acc.fmt & 3 {
            0 => {
                let b = self.byte(c >> 1);
                if c & 1 != 0 {
                    b & 15
                } else {
                    b >> 4
                }
            }
            1 => self.byte(c),
            2 => self.byte(c.wrapping_mul(2)) << 8 | self.byte(c.wrapping_mul(2) + 1),
            _ => 0,
        }
    }
    fn acc_raw(&mut self) -> u16 {
        let v = self.acc_value();
        let c = self.acc.cur;
        self.acc.cur = if self.acc.fmt & 3 != 3 { c.wrapping_add(1) } else { c & !3 | (c + 1) & 3 };
        if self.acc.cur.wrapping_sub(1) == self.acc.end {
            self.acc.cur = self.acc.start;
            self.exceptions |= 1 << 3;
        }
        v
    }
    fn acc_sample(&mut self) -> u16 {
        if self.acc.stopped {
            return 0;
        }
        let decode = self.acc.fmt >> 2 & 3;
        let raw = if decode & 1 != 0 { self.acc.input } else { self.acc_value() };
        let k = (self.acc.ps >> 4 & 7) as usize;
        let (c1, c2) = (self.ifx[0xA0 + 2 * k] as i16 as i64, self.ifx[0xA1 + 2 * k] as i16 as i64);
        let (y1, y2) = (self.acc.y1 as i16 as i64, self.acc.y2 as i16 as i64);
        let mut step = 2;
        let v;
        if decode == 0 {
            let n = ((raw & 15) as i64) << 60 >> 60;
            v = ((n << (self.acc.ps & 15)) + ((0x400 + c1 * y1 + c2 * y2) >> 11)).clamp(-0x8000, 0x7FFF) as u16;
            self.acc.cur = self.acc.cur.wrapping_add(1);
            let (s, e, c) = (self.acc.start, self.acc.end, self.acc.cur);
            if e & 15 == 0 && c == e {
                self.acc.cur = s + 1;
            } else if e & 15 == 1 && c == e - 1 {
                self.acc.cur = s;
            } else if c & 15 == 0 {
                self.acc.ps = self.byte((c & !15) >> 1);
                self.acc.cur = c + 2;
                step += 2;
            }
        } else {
            let sh = [11, 0, 16, 11][(self.acc.fmt >> 4 & 3) as usize];
            let t = ((self.acc.gain as i16 as i64 * raw as i16 as i64) >> sh) + ((c1 * y1) >> sh) + ((c2 * y2) >> sh);
            v = t as u16;
            if decode != 1 {
                self.acc.cur = self.acc.cur.wrapping_add(1);
            }
        }
        self.acc.y2 = self.acc.y1;
        self.acc.y1 = v;
        if self.acc.cur == self.acc.end.wrapping_add(step - 1) {
            self.acc.cur = self.acc.start;
            self.acc.stopped = true;
            self.exceptions |= 1 << 5;
        }
        self.acc.cur &= 0xBFFF_FFFF;
        v
    }
}

/// Interpréteur de référence : exécute la description.
pub struct Interp<'a>(pub &'a mut Ctx);
impl M for Interp<'_> {
    type V = u64;
    fn k(&mut self, v: i64) -> u64 {
        v as u64
    }
    fn get(&mut self, a: At) -> u64 {
        match a {
            At::R(i) => self.0.s.r[i],
            At::Ac(i) => self.0.s.ac[i] as u64,
            At::Pc => self.0.s.pc,
            At::Halt => self.0.s.halt,
        }
    }
    fn set(&mut self, a: At, v: u64) {
        match a {
            At::R(i) => self.0.s.r[i] = v,
            At::Ac(i) => self.0.s.ac[i] = v as i64,
            At::Pc => self.0.s.pc = v,
            At::Halt => self.0.s.halt = v,
        }
    }
    fn add(&mut self, a: u64, b: u64) -> u64 {
        a.wrapping_add(b)
    }
    fn sub(&mut self, a: u64, b: u64) -> u64 {
        a.wrapping_sub(b)
    }
    fn mul(&mut self, a: u64, b: u64) -> u64 {
        a.wrapping_mul(b)
    }
    fn and(&mut self, a: u64, b: u64) -> u64 {
        a & b
    }
    fn or(&mut self, a: u64, b: u64) -> u64 {
        a | b
    }
    fn xor(&mut self, a: u64, b: u64) -> u64 {
        a ^ b
    }
    fn shl(&mut self, a: u64, b: u64) -> u64 {
        a << (b & 63)
    }
    fn shr(&mut self, a: u64, b: u64) -> u64 {
        a >> (b & 63)
    }
    fn sar(&mut self, a: u64, b: u64) -> u64 {
        ((a as i64) >> (b & 63)) as u64
    }
    fn eq(&mut self, a: u64, b: u64) -> u64 {
        (a == b) as u64
    }
    fn lt(&mut self, a: u64, b: u64) -> u64 {
        ((a as i64) < b as i64) as u64
    }
    fn ltu(&mut self, a: u64, b: u64) -> u64 {
        (a < b) as u64
    }
    fn sel(&mut self, c: u64, a: u64, b: u64) -> u64 {
        if c != 0 {
            a
        } else {
            b
        }
    }
    fn read(&mut self, a: u64) -> u64 {
        self.0.read(a as u16) as u64
    }
    fn write(&mut self, a: u64, v: u64) {
        self.0.write(a as u16, v as u16)
    }
    fn iread(&mut self, a: u64) -> u64 {
        self.0.iread(a as u16) as u64
    }
    fn push(&mut self, s: usize, v: u64) {
        self.0.s.push(s, v as u16)
    }
    fn pop(&mut self, s: usize) -> u64 {
        self.0.s.pop(s) as u64
    }
    fn when(&mut self, c: u64, f: &mut dyn FnMut(&mut Self)) {
        if c != 0 {
            f(self)
        }
    }
}

/// Traducteur : mêmes opérations en code machine.
struct Trans<'a> {
    b: FunctionBuilder<'a>,
    c: Value,
    sigs: [SigRef; 4],
    consts: std::collections::HashMap<i64, Value>,
}
impl Trans<'_> {
    fn off(a: At) -> i32 {
        let s = offset_of!(Ctx, s);
        (match a {
            At::R(i) => s + offset_of!(State, r) + 8 * i,
            At::Ac(i) => s + offset_of!(State, ac) + 8 * i,
            At::Pc => s + offset_of!(State, pc),
            At::Halt => s + offset_of!(State, halt),
        }) as i32
    }
    fn call(&mut self, h: usize, sig: usize, args: &[Value]) -> Option<Value> {
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.c, (offset_of!(Ctx, helpers) + 8 * h) as i32);
        let mut v = vec![self.c];
        for &a in args {
            v.push(self.b.ins().ireduce(I32, a));
        }
        let i = self.b.ins().call_indirect(self.sigs[sig], p, &v);
        let r = self.b.inst_results(i).first().copied();
        r.map(|r| self.b.ins().uextend(I64, r))
    }
    fn bool(&mut self, v: Value) -> Value {
        self.b.ins().uextend(I64, v)
    }
}
impl M for Trans<'_> {
    type V = Value;
    fn k(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I64, v)
    }
    fn get(&mut self, a: At) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.c, Self::off(a))
    }
    fn set(&mut self, a: At, v: Value) {
        self.b.ins().store(MemFlagsData::trusted(), v, self.c, Self::off(a));
    }
    fn add(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().iadd(a, b)
    }
    fn sub(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().isub(a, b)
    }
    fn mul(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().imul(a, b)
    }
    fn and(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().band(a, b)
    }
    fn or(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().bor(a, b)
    }
    fn xor(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().bxor(a, b)
    }
    fn shl(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().ishl(a, b)
    }
    fn shr(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().ushr(a, b)
    }
    fn sar(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().sshr(a, b)
    }
    fn eq(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::Equal, a, b);
        self.bool(c)
    }
    fn lt(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::SignedLessThan, a, b);
        self.bool(c)
    }
    fn ltu(&mut self, a: Value, b: Value) -> Value {
        let c = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
        self.bool(c)
    }
    fn sel(&mut self, c: Value, a: Value, b: Value) -> Value {
        self.b.ins().select(c, a, b)
    }
    fn read(&mut self, a: Value) -> Value {
        self.call(0, 0, &[a]).unwrap()
    }
    fn write(&mut self, a: Value, v: Value) {
        self.call(1, 1, &[a, v]);
    }
    fn iread(&mut self, a: Value) -> Value {
        self.call(2, 0, &[a]).unwrap()
    }
    fn push(&mut self, s: usize, v: Value) {
        let k = self.k(s as i64);
        self.call(3, 1, &[k, v]);
    }
    fn pop(&mut self, s: usize) -> Value {
        let k = self.k(s as i64);
        self.call(4, 0, &[k]).unwrap()
    }
    fn when(&mut self, c: Value, f: &mut dyn FnMut(&mut Self)) {
        let (yes, join) = (self.b.create_block(), self.b.create_block());
        self.b.ins().brif(c, yes, &[], join, &[]);
        self.b.switch_to_block(yes);
        f(self);
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
    }
}

type BlockFn = unsafe extern "C" fn(*mut Ctx);

struct Block {
    f: BlockFn,
    n: u32,
}

pub struct Lle {
    pub c: Box<Ctx>,
    jit: Option<Jit>,
    blocks: Vec<Option<Block>>,
    /// Fins de boucles matérielles (d'après les LOOP et BLOOP présents).
    ends: Vec<bool>,
    running: bool,
    pub dead: bool,
    /// Dossier de la mémoire exécutable.
    pub dir: Option<std::path::PathBuf>,
    pub executed: u64,
}

impl Default for Lle {
    fn default() -> Lle {
        Lle { c: Box::new(Ctx::new()), jit: None, blocks: Vec::new(), ends: Vec::new(), running: false, dead: false, dir: None, executed: 0 }
    }
}

impl Lle {
    /// Programme chargé en IRAM, exécution à `pc`.
    pub fn boot(&mut self, code: &[u8], iram: u16, pc: u16) {
        let c = &mut self.c;
        *c.as_mut() = Ctx::new();
        for (i, w) in code.chunks_exact(2).enumerate() {
            c.iram[(iram as usize + i) & 0xFFF] = u16::from_be_bytes([w[0], w[1]]);
        }
        for i in 8..12 {
            c.s.r[i] = 0xFFFF;
        }
        c.s.r[18] = 0xFF;
        c.s.r[19] = SR_INT | 0x2060;
        c.s.pc = pc as u64;
        self.running = true;
        self.dead = false;
        self.reload();
    }

    fn reload(&mut self) {
        self.blocks = (0..0x1000).map(|_| None).collect();
        self.ends = vec![false; 0x1000];
        let m = &self.c.iram;
        let mut p = 0;
        while p < 0x1000 {
            let op = m[p];
            let n = size(op) as usize;
            match op {
                0x0040..=0x005F | 0x1000..=0x10FF => {
                    if p + 1 < 0x1000 {
                        let e = p + size(m[p + 1]) as usize;
                        self.ends[e & 0xFFF] = true;
                        self.ends[(p + 1) & 0xFFF] = true;
                    }
                }
                0x0060..=0x007F | 0x1100..=0x11FF => {
                    if p + 1 < 0x1000 {
                        self.ends[(m[p + 1] & 0xFFF) as usize] = true;
                    }
                }
                _ => {}
            }
            p += n;
        }
        self.c.iram_changed = false;
    }

    /// Fin d'une boucle matérielle juste après l'instruction à `at` (dernier mot).
    fn loop_end(s: &mut State) {
        let (end, n) = (s.r[14], s.r[15]);
        if end > 0 && n > 0 && s.pc.wrapping_sub(1) == end {
            s.r[15] = n - 1;
            if n > 1 {
                s.pc = s.r[12];
            } else {
                s.pop(0);
                s.pop(2);
                s.pop(3);
            }
        }
    }

    /// Une instruction par la description (essais). Rend si elle finit un bloc.
    pub fn step(c: &mut Ctx) {
        let pc = c.s.pc as u16;
        let op = c.iread(pc);
        let imm = c.iread(pc.wrapping_add(1));
        let n = size(op);
        let next = pc.wrapping_add(n);
        c.s.pc = next as u64;
        let after = match op {
            0x0060..=0x007F | 0x1100..=0x11FF => c.iread(imm),
            _ => c.iread(next),
        };
        exec(&mut Interp(c), op, imm, next, size(after));
        Self::loop_end(&mut c.s);
    }

    fn build(c: &Ctx, ends_at: &[bool], pc: u16, isa: &dyn TargetIsa) -> (Function, u32) {
        let cc = isa.default_call_conv();
        let mut sig = Signature::new(cc);
        sig.params.push(AbiParam::new(I64));
        let mut func = Function::with_name_signature(UserFuncName::default(), sig);
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let e = b.create_block();
        b.append_block_params_for_function_params(e);
        b.switch_to_block(e);
        let ctx = b.block_params(e)[0];
        let mut mk = |n: usize, ret: bool| {
            let mut s = Signature::new(cc);
            s.params.push(AbiParam::new(I64));
            for _ in 0..n {
                s.params.push(AbiParam::new(I32));
            }
            if ret {
                s.returns.push(AbiParam::new(I32));
            }
            b.import_signature(s)
        };
        let sigs = [mk(1, true), mk(2, false), mk(1, false), mk(0, false)];
        let mut t = Trans { b, c: ctx, sigs, consts: Default::default() };
        t.consts.clear();
        let (mut p, mut n) = (pc, 0);
        loop {
            let op = c.iread(p);
            let imm = c.iread(p.wrapping_add(1));
            let next = p.wrapping_add(size(op));
            let after = match op {
                0x0060..=0x007F | 0x1100..=0x11FF => c.iread(imm),
                _ => c.iread(next),
            };
            let end = ends(op);
            if end {
                let k = t.k(next as i64);
                t.set(At::Pc, k);
            }
            exec(&mut t, op, imm, next, size(after));
            n += 1;
            let hw = ends_at[next.wrapping_sub(1) as usize & 0xFFF];
            if end || hw || n >= 48 || next >= 0x1000 {
                if !end {
                    let k = t.k(next as i64);
                    t.set(At::Pc, k);
                }
                break;
            }
            p = next;
        }
        let Trans { mut b, .. } = t;
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
        (func, n)
    }

    /// Bloc traduit à `pc` (instructions, fonction).
    fn block(&mut self, pc: u16) -> Option<(BlockFn, u32)> {
        if let Some(b) = self.blocks.get(pc as usize)?.as_ref() {
            return Some((b.f, b.n));
        }
        if self.jit.is_none() {
            self.jit = Jit::new(self.dir.as_deref(), 0).ok();
        }
        let jit = self.jit.as_mut()?;
        let (func, n) = Self::build(&self.c, &self.ends, pc, &*jit.isa);
        let (f, _) = jit.compile_code(0, func).ok()?;
        // SAFETY : code produit pour cette structure.
        let f = unsafe { std::mem::transmute::<crate::jit::BlockFn, BlockFn>(f) };
        self.blocks[pc as usize] = Some(Block { f, n });
        Some((f, n))
    }

    fn interrupts(c: &mut Ctx) {
        if c.ext && c.s.r[19] & SR_EXT != 0 {
            c.exceptions |= 1 << 7;
            c.ext = false;
        }
        if c.exceptions == 0 {
            return;
        }
        for i in (1..8).rev() {
            if c.exceptions >> i & 1 != 0 && (c.s.r[19] & SR_INT != 0 || i == 7) {
                let (pc, sr) = (c.s.pc as u16, c.s.r[19] as u16);
                c.s.push(0, pc);
                c.s.push(1, sr);
                c.s.pc = 2 * i;
                c.exceptions &= !(1 << i);
                c.s.r[19] &= !if i == 7 { SR_EXT } else { SR_INT };
                break;
            }
        }
    }

    /// Exécute environ `cycles` instructions.
    pub fn run(&mut self, cycles: u32, ram: &mut [u8], aram: &mut [u8]) {
        if !self.running || self.dead {
            return;
        }
        self.c.ram = (ram.as_mut_ptr(), ram.len() - 64);
        self.c.aram = (aram.as_mut_ptr(), aram.len());
        let mut left = cycles as i64;
        while left > 0 && self.c.s.halt == 0 {
            Self::interrupts(&mut self.c);
            let pc = self.c.s.pc;
            if pc >= 0x1000 {
                // ROM du DSP : absente.
                self.dead = true;
                self.c.log.push(format!("le programme du DSP appelle la ROM ({pc:04x}), absente"));
                break;
            }
            let Some((f, n)) = self.block(pc as u16) else {
                self.dead = true;
                break;
            };
            unsafe { f(&mut *self.c) };
            Self::loop_end(&mut self.c.s);
            self.executed += n as u64;
            left -= n as i64;
            if self.c.iram_changed {
                self.reload();
            }
        }
        self.c.ram = (std::ptr::null_mut(), 0);
        self.c.aram = (std::ptr::null_mut(), 0);
    }

    pub fn take_irq(&mut self) -> bool {
        std::mem::take(&mut self.c.irq)
    }
    pub fn cpu_mbox_hi(&self) -> u16 {
        (self.c.mbox[1] >> 16) as u16
    }
    pub fn dsp_mbox_hi(&self) -> u16 {
        (self.c.mbox[0] >> 16) as u16
    }
    pub fn dsp_mbox_lo(&mut self) -> u16 {
        let v = self.c.mbox[0] as u16;
        self.c.mbox[0] &= 0x7FFF_FFFF;
        v
    }
    pub fn cpu_write_hi(&mut self, v: u16) {
        self.c.mbox[1] = self.c.mbox[1] & 0xFFFF | (v as u32 & 0x7FFF) << 16;
    }
    pub fn cpu_write_lo(&mut self, v: u16) {
        self.c.mbox[1] = self.c.mbox[1] & 0xFFFF_0000 | v as u32 | 0x8000_0000;
    }
    pub fn set_control(&mut self, v: u16) {
        if v & 2 != 0 {
            self.c.ext = true;
        }
        self.running = v & 4 == 0;
        if v & 4 == 0 {
            self.c.s.halt = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
    }

    fn random_state(r: &mut Rng, s: &mut State) {
        for i in 0..32 {
            s.r[i] = (match r.next() % 5 {
                0 => [0, 0xFFFF, 0x8000, 0x7FFF, 1][r.next() as usize % 5],
                _ => r.next(),
            } & 0xFFFF) as u64;
        }
        for i in 0..4 {
            s.r[i] &= 0xFFF;
            s.r[8 + i] = [0xFFFF, 0, 0x1F, 0x3F, 7, 0xFF][r.next() as usize % 6];
            s.r[12 + i] &= 0xFFF;
            if r.next() & 1 == 0 {
                s.r[4 + i] = (r.next() as i32 % 20) as u16 as u64;
            }
        }
        s.r[16] = 0;
        s.r[17] = 0;
        s.r[18] = 0;
        s.r[22] &= 0xFF;
        s.r[19] &= 0xFEFF;
        for a in &mut s.ac {
            let v = (r.next() as u64) << 32 | r.next() as u64;
            *a = match r.next() % 6 {
                0 => 0,
                1 => -0x80_0000_0000,
                2 => (v as i32) as i64,
                _ => (v << 24) as i64 >> 24,
            };
        }
        // Boucle matérielle inactive, pile remplie.
        s.r[14] = 0;
        s.r[15] = 0;
        s.halt = 0;
    }

    /// Toutes les instructions, opérandes au hasard : traduites et interprétées.
    #[test]
    fn traduit_contre_interprete() {
        let mut r = Rng(0xD5B_1234_5678);
        let mut jit = Jit::new(None, 0).unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut n = 0u32;
        while n < 12_000 {
            let op = match r.next() % 4 {
                0 => r.next() as u16 & 0x1FFF,
                1 => r.next() as u16 & 0x03FF,
                _ => r.next() as u16,
            };
            if !crate::gc::dsp_ops::known(op) {
                continue;
            }
            n += 1;
            seen.insert(op & 0xFF00);
            let mut c = Ctx::new();
            random_state(&mut r, &mut c.s);
            for w in c.dram.iter_mut() {
                *w = r.next() as u16;
            }
            for (i, v) in c.s.stacks.iter_mut().flatten().enumerate() {
                *v = i as u16 & 0xFFF;
            }
            c.iram[0x100] = op;
            c.iram[0x101] = r.next() as u16;
            c.iram[0x102] = r.next() as u16;
            if matches!(op, 0x00C0..=0x00FF) {
                c.iram[0x101] &= 0xFFF;
            }
            c.s.pc = 0x100;
            let mut d = Ctx::new();
            d.s = c.s.clone();
            d.dram = c.dram.clone();
            d.iram = c.iram.clone();
            let before = c.s.clone();
            let none = vec![true; 0x1000];
            let (func, k) = Lle::build(&c, &none, 0x100, &*jit.isa);
            assert_eq!(k, 1);
            let (f, _) = jit.compile_code(0, func).unwrap();
            unsafe { std::mem::transmute::<crate::jit::BlockFn, BlockFn>(f)(&mut c) };
            Lle::loop_end(&mut c.s);
            Lle::step(&mut d);
            assert_eq!(c.s, d.s, "{op:04x} {:04x}\navant {before:?}", c.iram[0x101]);
            assert!(c.dram == d.dram && c.ifx == d.ifx && c.acc == d.acc && c.mbox == d.mbox, "{op:04x} : mémoire");
        }
        eprintln!("{n} instructions, {} codes principaux", seen.len());
    }

    /// Toutes les instructions se traduisent pour l'ARM64, sans relocalisation.
    #[test]
    fn traduction_arm64() {
        use cranelift_codegen::settings;
        let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(settings::builder())).unwrap();
        let all = vec![true; 0x1000];
        for op in (0..=0xFFFFu32).step_by(13) {
            let mut c = Ctx::new();
            c.iram[0] = op as u16;
            let (f, _) = Lle::build(&c, &all, 0, &*isa);
            let mut ctx = cranelift_codegen::Context::for_function(f);
            let code = ctx.compile(&*isa, &mut Default::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
            assert!(code.buffer.relocs().is_empty());
        }
    }

    /// Valeurs calculées à la main (multiplications, retenues, repli des adresses, piles, boucles).
    #[test]
    fn valeurs_connues() {
        let run = |prog: &[u16], steps: usize, f: &dyn Fn(&mut State)| -> State {
            let mut c = Ctx::new();
            c.iram[..prog.len()].copy_from_slice(prog);
            for i in 8..12 {
                c.s.r[i] = 0xFFFF;
            }
            f(&mut c.s);
            for _ in 0..steps {
                Lle::step(&mut c);
            }
            c.s
        };
        // MUL ax0 : 0x4000 × 0x4000 × 2 = 0x2000_0000.
        let s = run(&[0x9000, 0x6E00], 2, &|s| {
            s.r[24] = 0x4000;
            s.r[26] = 0x4000;
        });
        assert_eq!(s.ac[0], 0x2000_0000);
        // ADDI à la limite : 0x7F_FFFF_0000 + 1 << 16 déborde sur 40 bits.
        let s = run(&[0x0200, 1], 1, &|s| s.ac[0] = 0x7F_FFFF_0000);
        assert_eq!(s.ac[0], -0x80_0000_0000);
        assert_eq!(s.r[19] & 0xBF, 0x80 | 0x20 | 0x10 | 8 | 2, "{:x}", s.r[19]);
        // Retenue : −1 + 1 en partie médiane.
        let s = run(&[0x0200, 1], 1, &|s| s.ac[0] = -0x1_0000);
        assert_eq!((s.ac[0], s.r[19] & 0x3F), (0, 1 | 4 | 0x20));
        // Tampon circulaire de 8 mots (wr = 7) à l'adresse 0x10 : 0x17 puis 0x10.
        let s = run(&[0x0008], 1, &|s| {
            s.r[0] = 0x17;
            s.r[8] = 7;
        });
        assert_eq!(s.r[0], 0x10);
        let s = run(&[0x0004], 1, &|s| {
            s.r[0] = 0x10;
            s.r[8] = 7;
        });
        assert_eq!(s.r[0], 0x17);
        // LOOPI #5 ; INC ac0.
        let s = run(&[0x1005, 0x7600, 0x0000], 6, &|_| {});
        assert_eq!((s.ac[0], s.pc), (5, 2));
        // BLOOPI #3 jusqu'à 3 : INC, INCM.
        let s = run(&[0x1103, 0x0003, 0x7600, 0x7400], 7, &|_| {});
        assert_eq!((s.ac[0], s.pc), (0x3_0003, 4));
        // CALL puis RET.
        let s = run(&[0x02BF, 5, 0, 0, 0, 0x7600, 0x02DF], 3, &|_| {});
        assert_eq!((s.ac[0], s.pc), (1, 2));
        // Lecture saturée en mode 40 bits (SET40, MRR ax0.l, ac0.m).
        let s = run(&[0x8F00, 0x1F1E], 2, &|s| s.ac[0] = 0x1_0000_0000);
        assert_eq!(s.r[24], 0x7FFF);
        // MOVPZ : arrondi au pair de 0x1_8000 et de 0x0_8000.
        for (p, w) in [(0x1_8000u64, 0x2_0000), (0x8000, 0), (0x8001, 0x1_0000)] {
            let s = run(&[0xFE00], 1, &|s| {
                s.r[20] = p & 0xFFFF;
                s.r[21] = p >> 16;
            });
            assert_eq!(s.ac[0], w, "{p:x}");
        }
    }
}
