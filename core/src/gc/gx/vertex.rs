//! Sommets : lecture (traduite en code machine pour chaque description), transformations, éclairage, coordonnées de
//! texture (XF).
use std::collections::HashMap;
use std::sync::Arc;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{F32, I16, I32, I64};
use cranelift_codegen::ir::{AbiParam, BlockArg, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::CpRegs;
use crate::jit::Jit;

/// Sommet lu : composantes converties.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InVertex {
    pub pos: [f32; 3],
    pub nrm: [[f32; 3]; 3],
    /// 0xAABBGGRR.
    pub col: [u32; 2],
    pub tex: [[f32; 2]; 8],
    pub pn: u32,
    pub texmtx: [u32; 8],
}

/// Sommet transformé.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OutVertex {
    pub clip: [f32; 4],
    pub col: [[f32; 4]; 2],
    pub tex: [[f32; 3]; 8],
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Indice de matrice (0 position, 1 à 8 textures).
    Mtx(usize),
    Pos,
    Nrm,
    Col(usize),
    Tex(usize),
}
/// Un attribut dans l'ordre du flux.
#[derive(Clone, Copy, Debug)]
struct Attr {
    kind: Kind,
    /// 1 direct, 2 indice sur 8 bits, 3 indice sur 16 bits.
    mode: u32,
    /// Format des composantes (0 u8, 1 s8, 2 u16, 3 s16, 4 f32 ; couleurs : 0 à 5).
    fmt: u32,
    comps: u32,
    shift: u32,
    /// Trois indices (normale, tangente, binormale séparées).
    idx3: bool,
}

impl Attr {
    fn array(&self) -> usize {
        match self.kind {
            Kind::Pos | Kind::Mtx(_) => 0,
            Kind::Nrm => 1,
            Kind::Col(i) => 2 + i,
            Kind::Tex(i) => 4 + i,
        }
    }
    fn data_size(&self) -> usize {
        match self.kind {
            Kind::Mtx(_) => 1,
            Kind::Col(_) => [2, 3, 4, 2, 3, 4, 4, 4][self.fmt as usize],
            _ => self.comps as usize * [1, 1, 2, 2, 4, 4, 4, 4][self.fmt as usize],
        }
    }
    fn stream_size(&self) -> usize {
        match self.mode {
            1 => self.data_size(),
            2 => 1 + if self.idx3 { 2 } else { 0 },
            _ => 2 * (1 + if self.idx3 { 2 } else { 0 }),
        }
    }
}

type LoadFn = unsafe extern "C" fn(*const LoadCtx, *const u8, *mut InVertex, u64);

#[repr(C)]
pub struct LoadCtx {
    ram: *const u8,
    limit: u64,
    base: [u64; 16],
    stride: [u64; 16],
}

pub struct Loader {
    pub size: usize,
    attrs: Vec<Attr>,
    f: Option<LoadFn>,
    pub ncol: usize,
}

fn attrs(cp: &CpRegs, vat: usize) -> Vec<Attr> {
    let (lo, hi) = (cp.vcd[0], cp.vcd[1]);
    let [a, b, c] = cp.vat[vat];
    let mut v = Vec::new();
    for i in 0..9 {
        if lo >> i & 1 != 0 {
            v.push(Attr { kind: Kind::Mtx(i), mode: 1, fmt: 0, comps: 1, shift: 0, idx3: false });
        }
    }
    let dequant = a >> 30 & 1 != 0;
    // Décalage : ignoré pour les octets si ByteDequant est nul.
    let sh = |fmt: u32, s: u32| if fmt == 4 || (fmt < 2 && !dequant) { 0 } else { s };
    let m = lo >> 9 & 3;
    if m != 0 {
        let f = a >> 1 & 7;
        v.push(Attr { kind: Kind::Pos, mode: m, fmt: f, comps: 2 + (a & 1), shift: sh(f, a >> 4 & 31), idx3: false });
    }
    let m = lo >> 11 & 3;
    if m != 0 {
        let f = a >> 10 & 7;
        let nbt = a >> 9 & 1 != 0;
        let shift = match f {
            1 | 0 => 6 + (f == 0) as u32,
            2 | 3 => 14 + (f == 2) as u32,
            _ => 0,
        };
        v.push(Attr { kind: Kind::Nrm, mode: m, fmt: f, comps: if nbt { 9 } else { 3 }, shift, idx3: nbt && a >> 31 != 0 && m != 1 });
    }
    for i in 0..2 {
        let m = lo >> (13 + 2 * i) & 3;
        if m != 0 {
            v.push(Attr { kind: Kind::Col(i), mode: m, fmt: a >> (14 + 4 * i) & 7, comps: 1, shift: 0, idx3: false });
        }
    }
    let t = [
        (a >> 21 & 1, a >> 22 & 7, a >> 25 & 31),
        (b & 1, b >> 1 & 7, b >> 4 & 31),
        (b >> 9 & 1, b >> 10 & 7, b >> 13 & 31),
        (b >> 18 & 1, b >> 19 & 7, b >> 22 & 31),
        (b >> 27 & 1, b >> 28 & 7, c & 31),
        (c >> 5 & 1, c >> 6 & 7, c >> 9 & 31),
        (c >> 14 & 1, c >> 15 & 7, c >> 18 & 31),
        (c >> 23 & 1, c >> 24 & 7, c >> 27 & 31),
    ];
    for (i, (n, f, s)) in t.into_iter().enumerate() {
        let m = hi >> (2 * i) & 3;
        if m != 0 {
            v.push(Attr { kind: Kind::Tex(i), mode: m, fmt: f, comps: 1 + n, shift: sh(f, s), idx3: false });
        }
    }
    v
}

/// Couleur du flux → 0xAABBGGRR.
fn color(fmt: u32, p: &[u8]) -> u32 {
    let e = |v: u32, n: u32| match n {
        4 => v * 17,
        5 => v << 3 | v >> 2,
        _ => v << 2 | v >> 4,
    };
    let (r, g, b, a) = match fmt {
        0 => {
            let w = (p[0] as u32) << 8 | p[1] as u32;
            (e(w >> 11, 5), e(w >> 5 & 63, 6), e(w & 31, 5), 255)
        }
        1 | 2 => (p[0] as u32, p[1] as u32, p[2] as u32, 255),
        3 => {
            let w = (p[0] as u32) << 8 | p[1] as u32;
            (e(w >> 12, 4), e(w >> 8 & 15, 4), e(w >> 4 & 15, 4), e(w & 15, 4))
        }
        4 => {
            let w = (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32;
            (e(w >> 18, 6), e(w >> 12 & 63, 6), e(w >> 6 & 63, 6), e(w & 63, 6))
        }
        _ => (p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32),
    };
    r | g << 8 | b << 16 | a << 24
}

/// Sommet vide : couleurs blanches, matrices par défaut.
fn blank(cp: &CpRegs) -> InVertex {
    let m = cp.mtx;
    InVertex {
        pos: [0.0; 3],
        nrm: [[0.0; 3]; 3],
        col: [0xFFFF_FFFF; 2],
        tex: [[0.0; 2]; 8],
        pn: m[0] & 63,
        texmtx: std::array::from_fn(|i| if i < 4 { m[0] >> (6 + 6 * i) & 63 } else { m[1] >> (6 * (i - 4)) & 63 }),
    }
}

impl Loader {
    /// Lecture de référence (essais).
    pub fn fetch_ref(&self, cp: &CpRegs, d: &[u8], ram: &[u8]) -> InVertex {
        let mut v = blank(cp);
        let mut p = 0;
        for a in &self.attrs {
            let mut srcs: Vec<Vec<u8>> = Vec::new();
            let n = if a.idx3 { 3 } else { 1 };
            let size = a.data_size();
            if a.mode == 1 {
                srcs.push(d[p..p + size].to_vec());
                p += size;
            } else {
                for k in 0..n {
                    let i = if a.mode == 2 { d[p] as usize } else { (d[p] as usize) << 8 | d[p + 1] as usize };
                    p += a.mode as usize - 1;
                    let o = cp.base[a.array()] as usize + i * cp.stride[a.array()] as usize;
                    let o = if a.idx3 { o + k * size / 3 } else { o };
                    let o = o.min(ram.len() - 64);
                    srcs.push(ram[o..o + size / n].to_vec());
                }
            }
            let s: Vec<u8> = srcs.concat();
            let scale = 1.0 / (1u32 << a.shift) as f32;
            let comp = |i: usize| -> f32 {
                match a.fmt {
                    0 => s[i] as f32 * scale,
                    1 => s[i] as i8 as f32 * scale,
                    2 => u16::from_be_bytes([s[2 * i], s[2 * i + 1]]) as f32 * scale,
                    3 => i16::from_be_bytes([s[2 * i], s[2 * i + 1]]) as f32 * scale,
                    _ => f32::from_be_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]),
                }
            };
            match a.kind {
                Kind::Mtx(0) => v.pn = s[0] as u32 & 63,
                Kind::Mtx(i) => v.texmtx[i - 1] = s[0] as u32 & 63,
                Kind::Pos => (0..a.comps as usize).for_each(|i| v.pos[i] = comp(i)),
                Kind::Nrm => (0..a.comps as usize).for_each(|i| v.nrm[i / 3][i % 3] = comp(i)),
                Kind::Col(i) => v.col[i] = color(a.fmt, &s),
                Kind::Tex(k) => (0..a.comps as usize).for_each(|i| v.tex[k][i] = comp(i)),
            }
        }
        v
    }

    fn build(attrs: &[Attr], size: usize, isa: &dyn TargetIsa) -> Function {
        let mut sig = Signature::new(isa.default_call_conv());
        for _ in 0..4 {
            sig.params.push(AbiParam::new(I64));
        }
        let mut func = Function::with_name_signature(UserFuncName::default(), sig);
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let e = b.create_block();
        b.append_block_params_for_function_params(e);
        b.switch_to_block(e);
        let ps = b.block_params(e).to_vec();
        let (ctx, data, out, n) = (ps[0], ps[1], ps[2], ps[3]);
        let fl = MemFlagsData::new().with_notrap();
        let ram = b.ins().load(I64, fl, ctx, 0);
        let limit = b.ins().load(I64, fl, ctx, 8);
        let (head, body, done) = (b.create_block(), b.create_block(), b.create_block());
        for _ in 0..3 {
            b.append_block_param(head, I64);
        }
        b.ins().jump(head, &[BlockArg::Value(data), BlockArg::Value(out), BlockArg::Value(n)]);
        b.switch_to_block(head);
        let hp = b.block_params(head).to_vec();
        let (p, o, left) = (hp[0], hp[1], hp[2]);
        let go = b.ins().icmp_imm_u(IntCC::NotEqual, left, 0);
        b.ins().brif(go, body, &[], done, &[]);
        b.switch_to_block(body);
        let mut off = 0i32;
        let o_pos = std::mem::offset_of!(InVertex, pos) as i32;
        let o_nrm = std::mem::offset_of!(InVertex, nrm) as i32;
        let o_col = std::mem::offset_of!(InVertex, col) as i32;
        let o_tex = std::mem::offset_of!(InVertex, tex) as i32;
        let o_pn = std::mem::offset_of!(InVertex, pn) as i32;
        let o_tm = std::mem::offset_of!(InVertex, texmtx) as i32;
        for a in attrs {
            let parts = if a.idx3 { 3 } else { 1 };
            let size = a.data_size();
            let mut src: Vec<(Value, i32)> = Vec::new();
            for k in 0..parts {
                if a.mode == 1 {
                    src.push((p, off));
                } else {
                    let i = if a.mode == 2 {
                        b.ins().uload8(I64, fl, p, off)
                    } else {
                        let h = b.ins().load(I16, fl, p, off);
                        let h = b.ins().bswap(h);
                        b.ins().uextend(I64, h)
                    };
                    off += a.mode as i32 - 1;
                    let base = b.ins().load(I64, fl, ctx, 16 + 8 * a.array() as i32);
                    let st = b.ins().load(I64, fl, ctx, 16 + 128 + 8 * a.array() as i32);
                    let m = b.ins().imul(i, st);
                    let x = b.ins().iadd(base, m);
                    let x = if k > 0 { b.ins().iadd_imm_s(x, (k * size / 3) as i64) } else { x };
                    let x = b.ins().umin(x, limit);
                    let x = b.ins().iadd(ram, x);
                    src.push((x, 0));
                }
            }
            if a.mode == 1 {
                off += size as i32;
            }
            match a.kind {
                Kind::Mtx(i) => {
                    let (s, so) = src[0];
                    let v = b.ins().uload8(I32, fl, s, so);
                    let v = b.ins().band_imm_u(v, 63);
                    b.ins().store(fl, v, o, if i == 0 { o_pn } else { o_tm + 4 * (i as i32 - 1) });
                }
                Kind::Col(i) => {
                    let (s, so) = src[0];
                    let byte = |b: &mut FunctionBuilder, k: i32| b.ins().uload8(I32, fl, s, so + k);
                    let pack = |b: &mut FunctionBuilder, c: [Value; 4]| {
                        let mut v = c[0];
                        for (k, x) in c.into_iter().enumerate().skip(1) {
                            let t = b.ins().ishl_imm_u(x, 8 * k as i64);
                            v = b.ins().bor(v, t);
                        }
                        v
                    };
                    let field = |b: &mut FunctionBuilder, w: Value, sh: i64, n: i64| {
                        let t = if sh > 0 { b.ins().ushr_imm_u(w, sh) } else { w };
                        let t = b.ins().band_imm_u(t, (1 << n) - 1);
                        let h = b.ins().ishl_imm_u(t, 8 - n);
                        let l = match n {
                            4 => t,
                            5 => b.ins().ushr_imm_u(t, 2),
                            _ => b.ins().ushr_imm_u(t, 4),
                        };
                        b.ins().bor(h, l)
                    };
                    let v = match a.fmt {
                        1 | 2 => {
                            let c = [byte(&mut b, 0), byte(&mut b, 1), byte(&mut b, 2), b.ins().iconst(I32, 255)];
                            pack(&mut b, c)
                        }
                        0 | 3 => {
                            let h = b.ins().load(I16, fl, s, so);
                            let h = b.ins().bswap(h);
                            let w = b.ins().uextend(I32, h);
                            let c = if a.fmt == 0 {
                                [field(&mut b, w, 11, 5), field(&mut b, w, 5, 6), field(&mut b, w, 0, 5), b.ins().iconst(I32, 255)]
                            } else {
                                [field(&mut b, w, 12, 4), field(&mut b, w, 8, 4), field(&mut b, w, 4, 4), field(&mut b, w, 0, 4)]
                            };
                            pack(&mut b, c)
                        }
                        4 => {
                            let (x, y, z) = (byte(&mut b, 0), byte(&mut b, 1), byte(&mut b, 2));
                            let x = b.ins().ishl_imm_u(x, 16);
                            let y = b.ins().ishl_imm_u(y, 8);
                            let w = b.ins().bor(x, y);
                            let w = b.ins().bor(w, z);
                            let c = [field(&mut b, w, 18, 6), field(&mut b, w, 12, 6), field(&mut b, w, 6, 6), field(&mut b, w, 0, 6)];
                            pack(&mut b, c)
                        }
                        _ => b.ins().load(I32, fl, s, so),
                    };
                    b.ins().store(fl, v, o, o_col + 4 * i as i32);
                }
                Kind::Pos | Kind::Nrm | Kind::Tex(_) => {
                    let dst = match a.kind {
                        Kind::Pos => o_pos,
                        Kind::Nrm => o_nrm,
                        Kind::Tex(k) => o_tex + 8 * k as i32,
                        _ => 0,
                    };
                    let cs = [1, 1, 2, 2, 4, 4, 4, 4][a.fmt as usize];
                    for i in 0..a.comps as i32 {
                        let (s, so) = if a.idx3 { src[i as usize / 3] } else { src[0] };
                        let so = so + cs * if a.idx3 { i % 3 } else { i };
                        let v = match a.fmt {
                            0..=3 => {
                                let x = match a.fmt {
                                    0 => b.ins().uload8(I32, fl, s, so),
                                    1 => b.ins().sload8(I32, fl, s, so),
                                    _ => {
                                        let h = b.ins().load(I16, fl, s, so);
                                        let h = b.ins().bswap(h);
                                        if a.fmt == 2 {
                                            b.ins().uextend(I32, h)
                                        } else {
                                            b.ins().sextend(I32, h)
                                        }
                                    }
                                };
                                let f = b.ins().fcvt_from_sint(F32, x);
                                if a.shift == 0 {
                                    f
                                } else {
                                    let m = b.ins().f32const(1.0 / (1u32 << a.shift) as f32);
                                    b.ins().fmul(f, m)
                                }
                            }
                            _ => {
                                let w = b.ins().load(I32, fl, s, so);
                                let w = b.ins().bswap(w);
                                b.ins().bitcast(F32, MemFlagsData::new(), w)
                            }
                        };
                        b.ins().store(fl, v, o, dst + 4 * i);
                    }
                }
            }
        }
        let p = b.ins().iadd_imm_s(p, size as i64);
        let o = b.ins().iadd_imm_s(o, std::mem::size_of::<InVertex>() as i64);
        let left = b.ins().iadd_imm_s(left, -1);
        b.ins().jump(head, &[BlockArg::Value(p), BlockArg::Value(o), BlockArg::Value(left)]);
        b.switch_to_block(done);
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
        func
    }

    pub fn fetch(&self, cp: &CpRegs, d: &[u8], n: usize, ram: &[u8], out: &mut Vec<InVertex>) {
        out.clear();
        self.fetch_append(cp, d, n, ram, out);
    }
    /// Sommets ajoutés à `out`.
    pub fn fetch_append(&self, cp: &CpRegs, d: &[u8], n: usize, ram: &[u8], out: &mut Vec<InVertex>) {
        let at = out.len();
        out.resize(at + n, blank(cp));
        let out = &mut out[at..];
        match self.f {
            Some(f) => {
                let ctx = LoadCtx { ram: ram.as_ptr(), limit: ram.len() as u64 - 64, base: cp.base.map(u64::from), stride: cp.stride.map(u64::from) };
                // SAFETY : `d` couvre n sommets, les lectures indexées sont bornées à la mémoire vive.
                unsafe { f(&ctx, d.as_ptr(), out.as_mut_ptr(), n as u64) }
            }
            None => {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = self.fetch_ref(cp, &d[i * self.size..], ram);
                }
            }
        }
    }
}

/// Lecteurs déjà traduits, par description.
#[derive(Default)]
pub struct LoaderCache {
    map: HashMap<([u32; 2], [u32; 3]), Arc<Loader>>,
    jit: Option<Jit>,
    failed: bool,
    pub dir: Option<std::path::PathBuf>,
}

// SAFETY : utilisé par le seul fil de la machine.
unsafe impl Send for LoaderCache {}
unsafe impl Send for Loader {}
unsafe impl Sync for Loader {}

impl LoaderCache {
    pub fn get(&mut self, cp: &CpRegs, vat: usize) -> Arc<Loader> {
        let key = (cp.vcd, cp.vat[vat]);
        if let Some(l) = self.map.get(&key) {
            return l.clone();
        }
        let at = attrs(cp, vat);
        let size = at.iter().map(Attr::stream_size).sum();
        if self.jit.is_none() && !self.failed {
            self.jit = Jit::new(self.dir.as_deref(), 0).ok();
            self.failed = self.jit.is_none();
        }
        let f = self.jit.as_mut().and_then(|j| {
            let func = Loader::build(&at, size, &*j.isa);
            let (f, _) = j.compile_code(0, func).ok()?;
            Some(unsafe { std::mem::transmute::<crate::jit::BlockFn, LoadFn>(f) })
        });
        let ncol = at.iter().filter(|a| matches!(a.kind, Kind::Col(_))).count();
        let l = Arc::new(Loader { size, attrs: at, f, ncol });
        self.map.insert(key, l.clone());
        l
    }
}

/// Mémoire et registres XF (mots et flottants).
pub struct Xf {
    pub u: Vec<u32>,
    pub f: Vec<f32>,
    pub mtx: [u32; 2],
    tmp: Vec<InVertex>,
}

impl Xf {
    pub fn new() -> Xf {
        Xf { u: vec![0; 0x1058], f: vec![0.0; 0x1058], mtx: [0; 2], tmp: Vec::new() }
    }
    pub fn write(&mut self, a: usize, v: u32) {
        match a {
            0x1018 => self.mtx[0] = v,
            0x1019 => self.mtx[1] = v,
            _ => {}
        }
        if a < self.u.len() {
            self.u[a] = v;
            self.f[a] = f32::from_bits(v);
        }
    }
    fn mat4(&self, base: usize, p: [f32; 3]) -> [f32; 3] {
        let m = &self.f[base..base + 12];
        std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3])
    }
    fn mat3(&self, base: usize, n: [f32; 3]) -> [f32; 3] {
        let m = &self.f[base..base + 9];
        std::array::from_fn(|r| m[3 * r] * n[0] + m[3 * r + 1] * n[1] + m[3 * r + 2] * n[2])
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a);
    if l > 0.0 {
        let k = 1.0 / l.sqrt();
        a.map(|x| x * k)
    } else {
        a
    }
}
fn rgba(c: u32) -> [f32; 4] {
    [(c & 255) as f32, (c >> 8 & 255) as f32, (c >> 16 & 255) as f32, (c >> 24) as f32]
}
/// Registre de couleur XF (0xRRGGBBAA).
fn reg_rgba(c: u32) -> [f32; 4] {
    rgba(c.swap_bytes())
}

struct Light {
    col: [f32; 4],
    a: [f32; 3],
    k: [f32; 3],
    pos: [f32; 3],
    dir: [f32; 3],
}

/// Contrôle d'un canal : lumières et fonctions.
fn channel(c: u32, mat: [f32; 4], amb: [f32; 4], l: &[Light], pos: [f32; 3], n: [f32; 3], range: std::ops::Range<usize>, out: &mut [f32; 4]) {
    if c & 2 == 0 {
        for i in range {
            out[i] = mat[i];
        }
        return;
    }
    let mut acc = amb;
    let mask = c >> 2 & 15 | (c >> 11 & 15) << 4;
    for (i, l) in l.iter().enumerate() {
        if mask >> i & 1 == 0 {
            continue;
        }
        let (dir, att);
        if c >> 9 & 1 == 0 {
            // Sans atténuation.
            dir = norm([l.pos[0] - pos[0], l.pos[1] - pos[1], l.pos[2] - pos[2]]);
            att = 1.0;
        } else if c >> 10 & 1 == 0 {
            // Spéculaire.
            dir = norm(l.pos);
            let x = if dot(n, dir) >= 0.0 { dot(n, l.dir).max(0.0) } else { 0.0 };
            let num = (l.a[0] + l.a[1] * x + l.a[2] * x * x).max(0.0);
            let k = if c >> 7 & 3 == 0 { l.k } else { norm(l.k) };
            let den = k[0] + k[1] * x + k[2] * x * x;
            att = if den != 0.0 { num / den } else { 0.0 };
        } else {
            let v = [l.pos[0] - pos[0], l.pos[1] - pos[1], l.pos[2] - pos[2]];
            let d2 = dot(v, v);
            let d = d2.sqrt();
            dir = if d > 0.0 { v.map(|x| x / d) } else { n };
            let x = dot(dir, l.dir).max(0.0);
            let num = (l.a[0] + l.a[1] * x + l.a[2] * x * x).max(0.0);
            let den = l.k[0] + l.k[1] * d + l.k[2] * d2;
            att = if den != 0.0 { num / den } else { 0.0 };
        }
        let diff = match c >> 7 & 3 {
            0 => 1.0,
            1 => dot(dir, n),
            _ => dot(dir, n).max(0.0),
        };
        let k = att * diff;
        for i in range.clone() {
            acc[i] += (k * l.col[i]).round_ties_even();
        }
    }
    for i in range {
        let a = acc[i].clamp(0.0, 255.0) as i32;
        out[i] = ((mat[i] as i32 * (a + (a >> 7))) >> 8) as f32;
    }
}

/// Lit et transforme `n` sommets.
#[allow(clippy::too_many_arguments)]
pub fn process(l: &Loader, cp: &CpRegs, xf: &mut Xf, data: &[u8], n: usize, ram: &[u8], ngen: usize, out: &mut Vec<OutVertex>) {
    let mut tmp = std::mem::take(&mut xf.tmp);
    l.fetch(cp, data, n, ram, &mut tmp);
    transform(xf, &tmp, ngen, out);
    xf.tmp = tmp;
}

/// Sommets lus, transformés.
pub fn transform(xf: &Xf, tmp: &[InVertex], ngen: usize, out: &mut Vec<OutVertex>) {
    let n = tmp.len();
    let nchan = (xf.u[0x1009] & 3).min(2) as usize;
    let lights_used = (0..nchan).any(|i| (xf.u[0x100E + i] | xf.u[0x1010 + i]) & 2 != 0);
    let all: [Light; 8] = std::array::from_fn(|i| {
        if !lights_used {
            return Light { col: [0.0; 4], a: [0.0; 3], k: [0.0; 3], pos: [0.0; 3], dir: [0.0; 3] };
        }
        let b = 0x600 + 16 * i;
        let f = |o: usize| [xf.f[b + o], xf.f[b + o + 1], xf.f[b + o + 2]];
        Light { col: reg_rgba(xf.u[b + 3]), a: f(4), k: f(7), pos: f(10), dir: f(13) }
    });
    let lights = &all[..];
    let gens: [(u32, u32); 8] = std::array::from_fn(|i| (xf.u[0x1040 + i], xf.u[0x1050 + i]));
    let gens = &gens[..ngen.min(8)];
    let need_n = lights_used || gens.iter().any(|g| matches!(g.0 >> 7 & 31, 1 | 3 | 4) || g.0 >> 4 & 7 == 1);
    let dual = xf.u[0x1012] & 1 != 0;
    let proj: [f32; 6] = std::array::from_fn(|i| xf.f[0x1020 + i]);
    let ortho = xf.u[0x1026] & 1 != 0;
    out.reserve(n);
    for v in tmp {
        let pm = (v.pn as usize * 4).min(0xF4);
        let p = xf.mat4(pm, v.pos);
        let mut o = OutVertex::default();
        o.clip = if ortho {
            [proj[0] * p[0] + proj[1], proj[2] * p[1] + proj[3], proj[4] * p[2] + proj[5], 1.0]
        } else {
            [proj[0] * p[0] + proj[1] * p[2], proj[2] * p[1] + proj[3] * p[2], proj[4] * p[2] + proj[5], -p[2]]
        };
        let nm = 0x400 + (v.pn as usize & 31) * 3;
        let nrm = if need_n { norm(xf.mat3(nm.min(0x457), v.nrm[0])) } else { [0.0; 3] };
        for c in 0..2 {
            if c >= nchan {
                o.col[c] = rgba(v.col[c]);
                continue;
            }
            let vc = rgba(v.col[c]);
            let (mr, ar) = (reg_rgba(xf.u[0x100C + c]), reg_rgba(xf.u[0x100A + c]));
            for (k, r) in [(xf.u[0x100E + c], 0..3), (xf.u[0x1010 + c], 3..4)] {
                let mat = if k & 1 != 0 { vc } else { mr };
                let amb = if k & 0x40 != 0 { vc } else { ar };
                let mut t = o.col[c];
                channel(k, mat, amb, lights, p, nrm, r, &mut t);
                o.col[c] = t;
            }
        }
        for (i, &(g, post)) in gens.iter().enumerate() {
            let t = match g >> 4 & 7 {
                2 | 3 => {
                    let c = o.col[(g as usize >> 4 & 7) - 2];
                    [c[0] / 255.0, c[1] / 255.0, 1.0]
                }
                1 => {
                    // Relief : coordonnée source déplacée selon la lumière.
                    let s = o.tex[(g >> 12 & 7) as usize];
                    let li = (g >> 15 & 7) as usize;
                    let lp = [xf.f[0x60A + 16 * li], xf.f[0x60B + 16 * li], xf.f[0x60C + 16 * li]];
                    let d = norm([lp[0] - p[0], lp[1] - p[1], lp[2] - p[2]]);
                    let (tt, bb) = (xf.mat3(nm.min(0x457), v.nrm[1]), xf.mat3(nm.min(0x457), v.nrm[2]));
                    [s[0] + dot(d, tt), s[1] + dot(d, bb), s[2]]
                }
                _ => {
                    let mut src = match g >> 7 & 31 {
                        0 => v.pos,
                        1 => v.nrm[0],
                        3 => v.nrm[1],
                        4 => v.nrm[2],
                        2 => {
                            let c = rgba(v.col[0]);
                            [c[0], c[1], c[2]]
                        }
                        k @ 5..=12 => [v.tex[k as usize - 5][0], v.tex[k as usize - 5][1], 1.0],
                        _ => [0.0; 3],
                    };
                    if g & 4 == 0 {
                        src[2] = 1.0;
                    }
                    let tm = (v.texmtx[i] as usize * 4).min(0xF4);
                    let r = xf.mat4(tm, src);
                    if g & 2 != 0 {
                        r
                    } else {
                        [r[0], r[1], 1.0]
                    }
                }
            };
            let t = if dual && g >> 4 & 7 == 0 {
                let t = if post & 0x100 != 0 { norm(t) } else { t };
                xf.mat4((0x500 + (post as usize & 63) * 4).min(0x5F4), t)
            } else {
                t
            };
            o.tex[i] = t;
        }
        out.push(o);
    }
}

/// Essais : lecteurs au hasard.
#[cfg(test)]
pub fn random_cp(mut r: impl FnMut() -> u32) -> CpRegs {
    let mut cp = CpRegs::default();
    cp.vcd = [r() & 0x1FFFF | 0x600, r() & 0xFFFF];
    for v in &mut cp.vat {
        *v = [r(), r(), r()];
        // Formats valides seulement.
        let fix = |w: &mut u32, at: u32, max: u32| {
            if *w >> at & 7 > max {
                *w = *w & !(7 << at) | 4 << at;
            }
        };
        for at in [1, 10, 22] {
            fix(&mut v[0], at, 4);
        }
        for at in [14, 18] {
            fix(&mut v[0], at, 5);
        }
        for at in [1, 10, 19, 28] {
            fix(&mut v[1], at, 4);
        }
        for at in [6, 15, 24] {
            fix(&mut v[2], at, 4);
        }
    }
    for i in 0..16 {
        cp.base[i] = r() & 0xFFFF;
        cp.stride[i] = r() & 0xFF;
    }
    cp.mtx = [r(), r()];
    cp
}

/// Essais : fonction d'une description, pour une autre architecture.
#[cfg(test)]
pub fn build_for(cp: &CpRegs, vat: usize, isa: &dyn TargetIsa) -> Function {
    let at = attrs(cp, vat);
    let size = at.iter().map(Attr::stream_size).sum();
    Loader::build(&at, size, isa)
}
