//! Programmes de la carte graphique (USSE, PowerVR SGX543) : décodage, exécution par groupes de quatre (sommets ou
//! pixels), traduction en code machine.
//!
//! Une seule description des opérations (`Lower`) sur un moteur abstrait (`Back`) : l'interpréteur de référence
//! et le traducteur (Cranelift, vecteurs de quatre voies) en sont deux réalisations. Les registres sont rangés par
//! mot et par voie. Codages : documentation publique du SGX543 (wiki de HENkaku, décodeurs publiés).
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F32X4, I32, I32X4, I64, I8X16};
use cranelift_codegen::ir::{AbiParam, Block, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::collections::{BTreeMap, BTreeSet};
use std::mem::offset_of;

pub type W = [u32; 4];

/// Zones de travail d'un programme.
#[repr(C, align(16))]
pub struct Ctx {
    pub temp: [W; 256],
    pub pa: [W; 256],
    pub out: [W; 64],
    pub sa: [W; 256],
    /// Registres internes : quatre composantes flottantes chacun.
    pub int: [W; 16],
    pub idx: [W; 4],
    pub pred: [W; 4],
    pub active: W,
    pub kill: W,
    pub depth: W,
    /// Attentes aux étiquettes des sauts.
    pub wait: [W; 64],
    /// Arguments et résultats des routines.
    pub tmp: [W; 24],
    pub helpers: [usize; 2],
    pub user: usize,
    pub pad: usize,
}

impl Ctx {
    pub fn new() -> Box<Ctx> {
        // SAFETY : que des entiers.
        unsafe { Box::new(std::mem::zeroed()) }
    }
}

// --- Décodage ---

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bank {
    Temp,
    Out,
    Pa,
    Sa,
    Int,
    Const,
    Imm,
    Idx,
    Global,
    /// Adresse calculée : registre d'index, zone, décalage dans `num`.
    Dyn(u8, u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty {
    F32,
    F16,
    C10,
    U8,
    S8,
    O8,
    U16,
    S16,
    U32,
    S32,
}
impl Ty {
    fn float(self) -> bool {
        matches!(self, Ty::F32 | Ty::F16 | Ty::C10)
    }
    fn signed(self) -> bool {
        matches!(self, Ty::S8 | Ty::S16 | Ty::S32)
    }
}

/// Composantes : 0-3 x y z w, 4 zéro, 5 un, 6 deux, 7 un demi.
pub type Swz = [u8; 4];
const XYZW: Swz = [0, 1, 2, 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opnd {
    pub bank: Bank,
    pub num: u32,
    pub ty: Ty,
    pub swz: Swz,
    pub neg: bool,
    pub abs: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A {
    Mov,
    Mul,
    Add,
    Mad,
    Frc,
    Dsx,
    Dsy,
    Min,
    Max,
    /// Produits scalaires (nombre de composantes dans `n`), résultat répété.
    Dp,
    Rcp,
    Rsq,
    Log,
    Exp,
    /// a - partie entière de b.
    SubFlr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum C {
    Ne,
    Lt,
    Gt,
    Eq,
    Le,
    Ge,
}

#[derive(Clone, Debug, PartialEq)]
pub enum U {
    /// Opération composante par composante (`n` : composantes lues par `Dp`).
    Alu { op: A, d: Opnd, mask: u8, s: [Opnd; 3], n: u8 },
    /// Deux opérations dont les sources sont lues avant les deux écritures.
    Dual(Box<[U; 2]>),
    /// test ? a : b.
    Cond { cmp: C, d: Opnd, mask: u8, t: Opnd, a: Opnd, b: Opnd },
    /// Conversion de format.
    Pack { d: Opnd, mask: u8, s: Opnd, s2: Opnd, scale: bool },
    Bits { op: u8, d: Opnd, a: Opnd, b: Opnd, inv: bool, rot: u8, half: bool },
    /// Multiplication-addition entière : d = a × b + c (composantes lues : `ca`, `cb`, `cc`).
    Imad { d: Opnd, a: Opnd, b: Opnd, c: Opnd, comp: [u8; 3], n: u8, negc: bool },
    /// Mélange de couleurs : (facteurs, opérations) sur des composantes de 8 bits.
    Sop { d: Opnd, s: [Opnd; 3], rgb: (u8, bool, u8, bool), alpha: (u8, bool, u8, bool), cop: u8, aop: u8, comp1: bool, mask: u8 },
    Test { p: u8, op: A, cmp: C, a: Opnd, b: Opnd, sub: bool, comp: u8, int: u8 },
    TestMask { d: Opnd, op: A, cmp: C, a: Opnd, b: Opnd, sub: bool, n: u8, int: u8 },
    Sample { d: Opnd, coord: Opnd, dim: u8, sampler: Opnd, lod: u8, extra: Opnd, fmt: u8 },
    Load { d: Opnd, base: Opnd, off: Opnd, off2: Opnd, n: u8, pre: bool, size: u8 },
    Store { s: Opnd, base: Opnd, off: Opnd, n: u8, pre: bool, size: u8 },
    Imm { d: Opnd, v: u32 },
    Branch(usize),
    Kill,
    Depth(Opnd),
    Nop,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    /// Prédicat : 0 aucun, 1 à 4 p0-p3, 5 et 6 inverses de p0 et p1, 7 par composante.
    pub pred: u8,
    pub u: U,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub ops: Vec<Op>,
    /// Cibles des sauts (position dans `ops`).
    pub labels: BTreeSet<usize>,
    pub masked: bool,
    pub unknown: Vec<u64>,
    pub kills: bool,
    pub derivatives: bool,
    pub dyn_write: bool,
}

fn sw4(i: u32, ext: bool) -> Swz {
    const S: [Swz; 16] = [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [0, 1, 2, 3], [1, 2, 3, 3], [0, 1, 2, 2], [0, 0, 1, 2], [0, 1, 0, 1], [0, 1, 3, 2], [2, 0, 1, 3], [2, 3, 2, 3], [1, 2, 0, 2], [0, 0, 1, 1], [0, 2, 3, 3], [0, 1, 2, 5]];
    const E: [Swz; 16] = [[1, 2, 0, 3], [2, 3, 0, 1], [0, 2, 3, 1], [1, 1, 3, 3], [3, 1, 2, 3], [3, 2, 3, 2], [0, 1, 2, 0], [2, 2, 3, 3], [0, 3, 2, 0], [1, 1, 1, 0], [1, 1, 1, 2], [0, 2, 1, 3], [0, 0, 0, 1], [2, 1, 0, 3], [1, 1, 2, 2], [2, 2, 2, 1]];
    if ext { E[i as usize & 15] } else { S[i as usize & 15] }
}
fn sw3(i: u32, ext: bool) -> Swz {
    const S: [Swz; 16] = [[0, 0, 0, 3], [1, 1, 1, 3], [2, 2, 2, 3], [3, 3, 3, 3], [0, 1, 2, 3], [1, 2, 3, 3], [0, 0, 1, 3], [0, 1, 0, 3], [1, 1, 0, 3], [1, 1, 2, 3], [2, 0, 1, 3], [0, 2, 1, 3], [1, 2, 0, 3], [2, 1, 0, 3], [2, 2, 1, 3], [0, 1, 5, 3]];
    const E: [Swz; 16] = [[0, 1, 1, 3], [1, 0, 1, 3], [0, 0, 2, 3], [1, 0, 0, 3], [0, 1, 4, 3], [0, 5, 4, 3], [4, 4, 4, 3], [5, 5, 5, 3], [7, 7, 7, 3], [6, 6, 6, 3], [0, 4, 4, 3], XYZW, XYZW, XYZW, XYZW, XYZW];
    if ext { E[i as usize & 15] } else { S[i as usize & 15] }
}
fn sw_dual(i: u32, ext: bool, v4: bool) -> Swz {
    const S4: [Swz; 4] = [[4; 4], [7; 4], [5; 4], [6; 4]];
    const E4: [Swz; 5] = [[2, 3, 2, 3], [1, 2, 0, 2], [0, 0, 1, 1], [0, 2, 3, 3], [0, 1, 2, 5]];
    const E3: [Swz; 5] = [[0, 2, 1, 3], [1, 2, 0, 3], [2, 1, 0, 3], [2, 2, 1, 3], [0, 1, 5, 3]];
    let i = i & 15;
    match (v4, ext) {
        (true, false) if i >= 12 => S4[i as usize - 12],
        (true, true) if i >= 11 => E4[i as usize - 11],
        (true, e) => sw4(i, e),
        (false, false) if i >= 12 => S4[i as usize - 12],
        (false, true) if (6..11).contains(&i) => E3[i as usize - 6],
        (false, e) => sw3(i, e),
    }
}

struct Dec {
    second: bool,
    /// Pas des répétitions (SMLSI) : sources 0 à 2, puis destination.
    inc: [[i32; 17]; 4],
}

fn bits(w: u64, hi: u32, lo: u32) -> u32 {
    (w >> lo & ((1 << (hi - lo + 1)) - 1)) as u32
}

impl Dec {
    fn fin(&self, mut bank: Bank, num: u32, double: bool, nbits: u32) -> Opnd {
        let (temps, limit) = if double { (8, (1 << nbits) - 8) } else { (4, (1 << nbits) - 4) };
        let _ = temps;
        let mut num = num;
        if bank == Bank::Temp && num >= limit {
            num -= limit;
            if double {
                num >>= 1;
            }
            bank = Bank::Int;
            num *= 4;
        } else if bank == Bank::Const {
            if num & 0x40 != 0 {
                bank = Bank::Global;
                num &= 0x3F;
            }
        } else if let Bank::Dyn(i, _) = bank {
            bank = Bank::Dyn(i, (num >> 5 & 3) as u8);
            num &= 31;
        }
        if self.second && matches!(bank, Bank::Temp | Bank::Out | Bank::Pa) {
            bank = Bank::Sa;
        }
        Opnd { bank, num, ty: Ty::F32, swz: XYZW, neg: false, abs: false }
    }
    fn dbl(n: u32, bank: Bank) -> u32 {
        if matches!(bank, Bank::Const | Bank::Imm) { n } else { n << 1 & 0xFF }
    }
    fn dest(&self, n: u32, b: u32, ext: bool, double: bool, nbits: u32) -> Opnd {
        let bank = match (ext, b) {
            (false, 0) => Bank::Temp,
            (false, 1) => Bank::Out,
            (false, 2) => Bank::Pa,
            (false, _) => Bank::Dyn(0, 0),
            (true, 0) => Bank::Sa,
            (true, 1) => Bank::Const,
            (true, 2) => Bank::Idx,
            _ => Bank::Dyn(1, 0),
        };
        self.fin(bank, if double { Self::dbl(n, bank) } else { n }, double, nbits)
    }
    fn src0(&self, n: u32, b: u32, ext: bool, double: bool, nbits: u32) -> Opnd {
        let bank = match (ext, b) {
            (false, 0) => Bank::Temp,
            (false, _) => Bank::Pa,
            (true, 0) => Bank::Out,
            _ => Bank::Sa,
        };
        self.fin(bank, if double { Self::dbl(n, bank) } else { n }, double, nbits)
    }
    fn src12(&self, n: u32, b: u32, ext: bool, double: bool, nbits: u32) -> Opnd {
        let bank = match (ext, b) {
            (false, 0) => Bank::Temp,
            (false, 1) => Bank::Out,
            (false, 2) => Bank::Pa,
            (false, _) => Bank::Sa,
            (true, 0) => Bank::Dyn(0, 0),
            (true, 1) => Bank::Const,
            (true, 2) => Bank::Imm,
            _ => Bank::Dyn(1, 0),
        };
        self.fin(bank, if double { Self::dbl(n, bank) } else { n }, double, nbits)
    }
    /// Décalage d'une répétition (en mots).
    fn step(&self, o: &Opnd, slot: usize, k: usize, mul: i32) -> Opnd {
        let mut o = *o;
        let i = self.inc[slot][k] * mul;
        match o.bank {
            Bank::Imm | Bank::Const | Bank::Global => {}
            Bank::Int => o.num = (o.num as i32 + self.inc[slot][k] * 4).max(0) as u32,
            _ => o.num = (o.num as i32 + i).max(0) as u32,
        }
        o
    }
}

/// Masque d'écriture : le deuxième mot des destinations en double.
fn wmask(bank: Bank, m: u32, f16: bool) -> u8 {
    if bank == Bank::Int {
        return m as u8;
    }
    if f16 {
        return (if m & 1 != 0 { 3 } else { 0 } | if m & 4 != 0 { 12 } else { 0 }) as u8;
    }
    (m & 3) as u8
}

/// Décode un programme. `second` : programme secondaire (une fois par dessin, écrit les SA).
pub fn decode(code: &[u64], second: bool) -> Program {
    let mut p = Program::default();
    let mut d = Dec { second, inc: [std::array::from_fn(|i| i as i32); 4] };
    // Position de chaque instruction dans la liste, pour les sauts.
    let mut at = Vec::new();
    let mut branches: Vec<(usize, i64)> = Vec::new();
    for (pc, &w) in code.iter().enumerate() {
        at.push(p.ops.len());
        one(&mut d, w, pc, &mut p, &mut branches);
    }
    at.push(p.ops.len());
    for (op, target) in branches {
        let t = at[(target.clamp(0, code.len() as i64)) as usize];
        p.ops[op].u = U::Branch(t);
        p.labels.insert(t);
        // Suite d'un saut arrière : les voies qui ne sautent pas y attendent.
        if t <= op {
            p.labels.insert(op + 1);
        }
    }
    p.masked = !p.labels.is_empty() || p.ops.iter().any(|o| o.pred != 0);
    p.kills = p.ops.iter().any(|o| matches!(o.u, U::Kill));
    p.derivatives = p.ops.iter().any(|o| matches!(o.u, U::Alu { op: A::Dsx | A::Dsy, .. } | U::Sample { .. }));
    p
}

/// Prédicats courts (2 bits) et vectoriels vers la numérotation de `Op`.
fn pred2(v: u32) -> u8 {
    [0, 1, 2, 5][v as usize & 3]
}
fn predv(v: u32) -> u8 {
    [0, 1, 2, 3, 5, 6, 8, 7][v as usize & 7]
}

fn modif(o: &mut Opnd, m: u32) {
    o.neg = m & 1 != 0;
    o.abs = m & 2 != 0;
}

fn one(d: &mut Dec, w: u64, pc: usize, p: &mut Program, br: &mut Vec<(usize, i64)>) {
    let b = |hi: u32, lo: u32| bits(w, hi, lo);
    let f = |i: u32| w >> i & 1 != 0;
    let nop = Opnd { bank: Bank::Imm, num: 0, ty: Ty::F32, swz: XYZW, neg: false, abs: false };
    let mut push = |pred: u8, u: U| p.ops.push(Op { pred, u });
    match b(63, 59) {
        0 => {
            // VMAD2
            let f16 = f(58);
            let ty = if f16 { Ty::F16 } else { Ty::F32 };
            const S0: [Swz; 8] = [[0; 4], [1; 4], [2; 4], [3; 4], XYZW, [1, 2, 0, 3], [0, 1, 3, 3], [2, 3, 0, 1]];
            const S1: [Swz; 8] = [[0; 4], [1; 4], [2; 4], [3; 4], XYZW, [0, 1, 1, 2], [1, 1, 3, 3], [3, 1, 2, 3]];
            const S2: [Swz; 8] = [[0; 4], [1; 4], [2; 4], [3; 4], XYZW, [0, 2, 3, 3], [0, 0, 1, 2], [0, 1, 2, 2]];
            let mut dst = d.dest(b(27, 22), b(33, 32), false, true, 7);
            let mut s0 = d.src0(b(17, 12), b(34, 34), false, true, 7);
            let mut s1 = d.src12(b(11, 6), b(31, 30), f(49), true, 7);
            let mut s2 = d.src12(b(5, 0), b(29, 28), f(48), true, 7);
            for o in [&mut dst, &mut s0, &mut s1, &mut s2] {
                o.ty = ty;
            }
            s0.swz = S0[(b(19, 18) | b(53, 53) << 2) as usize];
            s1.swz = S1[(b(21, 20) | b(44, 44) << 2) as usize];
            s2.swz = S2[b(47, 45) as usize];
            s0.abs = f(50);
            modif(&mut s1, b(38, 37));
            modif(&mut s2, b(36, 35));
            let mask = wmask(dst.bank, b(42, 39), f16);
            push(pred2(b(57, 56)), U::Alu { op: A::Mad, d: dst, mask, s: [s0, s1, s2], n: 0 });
        }
        1 | 2 => {
            let f32_ = f(59);
            let ty = if f32_ { Ty::F32 } else { Ty::F16 };
            let op = [A::Mul, A::Add, A::Frc, A::Dsx, A::Dsy, A::Min, A::Max, A::Dp][b(14, 12) as usize];
            let mut dst = d.dest(b(27, 22), b(33, 32), f(51), true, 7);
            let mut s1 = d.src12(b(11, 6), b(31, 30), f(49), true, 7);
            let mut s2 = d.src12(b(5, 0), b(29, 28), f(48), true, 7);
            dst.ty = ty;
            s1.ty = ty;
            s2.ty = ty;
            modif(&mut s1, b(38, 37));
            s2.abs = f(36);
            let e = b(21, 15) | b(35, 34) << 7 | b(50, 50) << 9 | b(54, 53) << 10;
            s1.swz = std::array::from_fn(|i| (e >> (3 * i) & 7) as u8);
            s2.swz = sw4(b(47, 44), false);
            let mask = b(42, 39) as u8;
            push(b(58, 56) as u8, U::Alu { op, d: dst, mask, s: [s1, s2, nop], n: 4 });
            let l = p.ops.last_mut().unwrap();
            l.pred = predv(b(58, 56));
        }
        3 => {
            // VMAD (bit 53 à 1) et VDP.
            let v4 = f(52);
            let pred = predv(b(58, 56));
            let mode = b(48, 47);
            let count = b(45, 44) as usize + 1;
            let mask = b(42, 39) as u8;
            // Répétitions : 0 SMLSI, 1 interne, 2 externe, 3 les deux.
            let shift = |d: &Dec, o: &Opnd, slot: usize, gpi: bool, k: usize, mul: i32| -> Opnd {
                let mut r = *o;
                match mode {
                    0 if !gpi => return d.step(o, slot, k, mul),
                    0 => {}
                    1 => {
                        if o.bank == Bank::Int {
                            r.num += 4 * k as u32
                        }
                    }
                    _ => {
                        if !(gpi && mode == 2) && !matches!(o.bank, Bank::Const | Bank::Imm | Bank::Global) {
                            r.num += 4 * k as u32
                        }
                    }
                }
                r
            };
            let int = |n: u32| Opnd { bank: Bank::Int, num: 4 * n, ..nop };
            if f(53) {
                let mut s1 = d.src12(b(5, 0), b(31, 30), f(49), true, 7);
                let dst = d.dest(b(27, 22), b(33, 32), f(51), true, 7);
                let mut g0 = int(b(29, 28));
                let mut g1 = int(b(13, 12));
                let sw = |i: u32, e: bool| if v4 { sw4(i, e) } else { sw3(i, e) };
                s1.swz = sw(b(9, 6), f(10));
                g0.swz = sw(b(21, 18), f(34));
                g1.swz = sw(b(17, 14), f(54));
                s1.neg = f(38);
                s1.abs = f(37);
                g0.neg = f(11);
                g0.abs = f(46);
                g1.neg = f(36);
                g1.abs = f(35);
                for k in 0..count {
                    let (a, x, y, z) = (shift(d, &dst, 3, false, k, 4), shift(d, &g0, 0, true, k, 2), shift(d, &s1, 1, false, k, 2), shift(d, &g1, 2, true, k, 2));
                    p.ops.push(Op { pred, u: U::Alu { op: A::Mad, d: a, mask, s: [x, y, z], n: 0 } });
                }
            } else {
                let mut s1 = d.src12(b(5, 0), b(31, 30), f(49), true, 7);
                let dst = d.dest(b(27, 22), b(33, 32), f(51), true, 7);
                let mut g = int(b(29, 28));
                g.swz = if v4 { sw4(b(21, 18), false) } else { sw3(b(21, 18), false) };
                g.abs = f(46);
                s1.swz = [b(8, 6) as u8, b(11, 9) as u8, b(14, 12) as u8, b(17, 15) as u8];
                s1.neg = f(38);
                s1.abs = f(37);
                let mut m = mask as u32;
                for k in 0..count {
                    let (x, y) = (shift(d, &s1, 1, false, k, 1), shift(d, &g, 2, true, k, 1));
                    p.ops.push(Op { pred, u: U::Alu { op: A::Dp, d: dst, mask: m as u8, s: [x, y, nop], n: if v4 { 4 } else { 3 } } });
                    m = (m << 1 | m >> 3) & 15;
                }
            }
        }
        4 | 5 => dual(d, w, p),
        6 => {
            // VCOMP
            let op = [A::Rcp, A::Rsq, A::Log, A::Exp][b(42, 41) as usize];
            let ty = [Ty::F32, Ty::F16, Ty::C10, Ty::F32];
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), true, 8);
            let mut s1 = d.src12(b(13, 7), b(31, 30), f(49), true, 8);
            dst.ty = ty[b(54, 53) as usize];
            s1.ty = ty[b(40, 39) as usize];
            modif(&mut s1, b(38, 37));
            s1.swz = [b(36, 35) as u8; 4];
            for k in 0..b(47, 44) as usize + 1 {
                let (x, y) = (d.step(&dst, 3, k, 1), d.step(&s1, 1, k, 1));
                push(b(58, 56) as u8, U::Alu { op, d: x, mask: b(3, 0) as u8, s: [y, nop, nop], n: 1 });
            }
        }
        7 => {
            // VMOV
            let kind = b(47, 46);
            let ty = [Ty::S8, Ty::S16, Ty::S32, Ty::C10, Ty::F16, Ty::F32, Ty::F32, Ty::F32][b(42, 40) as usize];
            let dr = ty.float();
            let nb = if dr { 7 } else { 6 };
            let mut dst = d.dest(b(23, 18), b(33, 32), f(51), dr, nb);
            let mut a = d.src12(b(11, 6), b(31, 30), f(49), dr, nb);
            a.ty = ty;
            dst.ty = ty;
            let mut mask = b(27, 24);
            mask = if matches!(ty, Ty::F16 | Ty::F32) {
                wmask(dst.bank, mask, ty == Ty::F16) as u32
            } else if !dr {
                1
            } else {
                mask
            };
            if dr {
                a.swz = sw4(b(38, 35), false);
            }
            let cmp = [C::Eq, C::Ne, C::Lt, C::Le][(b(54, 54) << 1 | b(39, 39)) as usize];
            let mut t = d.src0(b(17, 12), b(34, 34), f(50), dr, nb);
            let mut bb = d.src12(b(5, 0), b(29, 28), f(48), dr, nb);
            t.ty = if kind == 2 { Ty::U8 } else { ty };
            bb.ty = ty;
            bb.swz = a.swz;
            if f(53) {
                t.swz = a.swz;
            }
            let mul = if matches!(ty, Ty::F16 | Ty::F32) { 2 } else { 1 };
            for k in 0..b(45, 44) as usize + 1 {
                let (x, y) = (d.step(&dst, 3, k, mul), d.step(&a, 1, k, mul));
                let u = if kind == 0 { U::Alu { op: A::Mov, d: x, mask: mask as u8, s: [y, nop, nop], n: 0 } } else { U::Cond { cmp, d: x, mask: mask as u8, t: d.step(&t, 0, k, mul), a: y, b: d.step(&bb, 2, k, mul) } };
                p.ops.push(Op { pred: b(58, 56) as u8, u });
            }
        }
        8 => {
            // VPCK
            let tys = [Ty::U8, Ty::S8, Ty::O8, Ty::U16, Ty::S16, Ty::F16, Ty::F32, Ty::C10];
            let (st, dt) = (tys[b(43, 41) as usize], tys[b(40, 38) as usize]);
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            dst.ty = dt;
            let c0b1 = b(7, 7);
            let (n1, dbl) = if st.float() { (b(13, 8), true) } else { (b(13, 8) << 1 | c0b1, false) };
            let mut s1 = d.src12(n1, b(31, 30), f(49), dbl, 7);
            let mut s2 = d.src12(b(6, 1), b(29, 28), f(48), true, 7);
            s1.ty = st;
            s2.ty = st;
            let c0 = b(0, 0) | (if st == Ty::F32 { c0b1 } else { b(1, 1) }) << 1;
            let sel = [c0 as u8, b(17, 16) as u8, b(15, 14) as u8, b(20, 19) as u8];
            let scale = f(18);
            let mask = b(37, 34) as u8;
            let direct = (st.float() && dt.float()) || (scale && (st == Ty::U8 || dt == Ty::U8));
            let mut swz = sel;
            if !direct {
                // Les sélections sont prises dans l'ordre des composantes écrites.
                let two = st == Ty::U8 || dt == Ty::U8;
                let mut k = 0;
                for (i, s) in swz.iter_mut().enumerate() {
                    if mask >> i & 1 != 0 {
                        *s = if two && mask == 15 { sel[i % 2] } else { sel[k] };
                        k += 1;
                    }
                }
            }
            s1.swz = swz;
            s2.swz = swz;
            // Source de 32 bits : composantes 0-1 dans la première, 2-3 dans la seconde.
            let pair = st == Ty::F32 && s2.bank != Bank::Imm && s1.bank != Bank::Int;
            let s2 = if pair { s2 } else { Opnd { num: s1.num + 2, ..s1 } };
            let sm = if st.float() { 2 } else { 1 };
            for k in 0..b(47, 44) as usize + 1 {
                push(b(58, 56) as u8, U::Pack { d: d.step(&dst, 3, k, 1), mask, s: d.step(&s1, 1, k, sm), s2: d.step(&s2, 2, k, sm), scale });
            }
        }
        9 | 15 => test(d, w, p),
        10..=14 if b(63, 62) == 1 => {
            // VBW : opérations sur les bits.
            let op = match (b(61, 59), f(35)) {
                (2, false) => 0,
                (2, true) => 1,
                (3, _) => 2,
                (4, false) => 3,
                (4, true) => 6,
                (5, false) => 4,
                (5, true) => 5,
                _ => {
                    p.unknown.push(w);
                    return;
                }
            };
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut a = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut bb = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            let half = f(34);
            for o in [&mut dst, &mut a, &mut bb] {
                o.ty = if half { Ty::U16 } else { Ty::U32 };
            }
            let (mut inv, mut rot) = (f(43), b(42, 38) as u8);
            if bb.bank == Bank::Imm {
                let mut v = b(6, 0) | b(20, 14) << 7 | b(37, 36) << 14;
                if half {
                    let r = rot as u32 & 15;
                    v = (v & 0xFFFF) << r | (v & 0xFFFF) >> ((16 - r) & 15);
                    v &= 0xFFFF;
                } else {
                    v = v.rotate_left(rot as u32);
                }
                if inv {
                    v = !v;
                }
                bb.num = if half { v & 0xFFFF } else { v };
                inv = false;
                rot = 0;
            }
            for k in 0..b(47, 44) as usize + 1 {
                push(b(58, 56) as u8, U::Bits { op, d: d.step(&dst, 3, k, 1), a: d.step(&a, 1, k, 1), b: d.step(&bb, 2, k, 1), inv, rot, half });
            }
        }
        16 => {
            // SOP2
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut s1 = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut s2 = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            for o in [&mut dst, &mut s1, &mut s2] {
                o.ty = Ty::U8;
            }
            let rgb = (b(40, 38) as u8, f(56), b(37, 35) as u8, f(47));
            let alpha = ([0u8, 3, 4, 8][b(53, 52) as usize], f(43), [0u8, 3, 4, 9][b(42, 41) as usize], f(34));
            for k in 0..b(46, 44) as usize + 1 {
                push(pred2(b(58, 57)), U::Sop { d: d.step(&dst, 3, k, 1), s: [nop, d.step(&s1, 1, k, 1), d.step(&s2, 2, k, 1)], rgb, alpha, cop: b(19, 18) as u8, aop: b(17, 16) as u8, comp1: f(20), mask: 15 });
            }
        }
        18 => {
            // SOP2M
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut s1 = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut s2 = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            for o in [&mut dst, &mut s1, &mut s2] {
                o.ty = Ty::U8;
            }
            let m = b(46, 43);
            let mask = (m >> 1 & 7 | (m & 1) << 3) as u8;
            // Sélecteurs : 0 zéro, 1 alpha saturé, 2 couleur 1, 3 alpha 1, 6 couleur 2, 7 alpha 2.
            let sel = |k: u32| [0u8, 5, 1, 3, 0, 0, 2, 4][k as usize & 7];
            let x = (sel(b(40, 38)), f(56), sel(b(37, 35)), f(47));
            push(pred2(b(58, 57)), U::Sop { d: dst, s: [nop, s1, s2], rgb: x, alpha: x, cop: b(53, 52) as u8, aop: b(42, 41) as u8, comp1: false, mask });
        }
        17 => {
            // SOP3 : d = src0 mêlé par les facteurs de src1 et src2.
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut s0 = d.src0(b(20, 14), b(34, 34), false, false, 7);
            let mut s1 = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut s2 = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            for o in [&mut dst, &mut s0, &mut s1, &mut s2] {
                o.ty = Ty::U8;
            }
            let sel = |k: u32| [0u8, 10, 1, 2, 11, 3, 4, 5][k as usize & 7];
            let rgb = (sel(b(40, 38)), f(56), sel(b(37, 35)), f(47));
            let alpha = ([0u8, 11, 3, 4][b(45, 44) as usize], f(46), [0u8, 11, 3, 4][b(45, 44) as usize], f(47));
            push(pred2(b(58, 57)), U::Sop { d: dst, s: [s0, s1, s2], rgb, alpha, cop: b(53, 52) as u8, aop: b(42, 41) as u8, comp1: false, mask: 15 });
        }
        19 => {
            // I8MAD
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut c = d.src0(b(20, 14), b(34, 34), false, false, 7);
            let mut a = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut bb = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            for o in [&mut dst, &mut a, &mut bb, &mut c] {
                o.ty = Ty::U8;
            }
            if f(37) {
                a.swz = [3; 4];
            }
            if f(36) {
                bb.swz = [3; 4];
            }
            if b(53, 52) & 2 != 0 {
                c.swz = [3; 4];
            }
            for k in 0..b(46, 44) as usize + 1 {
                push(pred2(b(58, 57)), U::Imad { d: d.step(&dst, 3, k, 1), a: d.step(&a, 1, k, 1), b: d.step(&bb, 2, k, 1), c: d.step(&c, 0, k, 1), comp: [0; 3], n: 4, negc: f(35) });
            }
        }
        20 => {
            // I16MAD
            let signed = b(43, 42) >= 2;
            let ty = if signed { Ty::S16 } else { Ty::U16 };
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut a = d.src0(b(20, 14), b(34, 34), false, false, 7);
            let mut bb = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut c = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            for o in [&mut dst, &mut a, &mut bb, &mut c] {
                o.ty = ty;
            }
            let half = |f: u32| if f == 1 { if signed { Ty::S8 } else { Ty::U8 } } else { ty };
            bb.ty = half(b(39, 38));
            c.ty = half(b(41, 40));
            let comp = [0, (b(39, 38) != 0 && f(52)) as u8, (b(41, 40) != 0 && f(37)) as u8];
            for k in 0..b(46, 44) as usize + 1 {
                push(pred2(b(58, 57)), U::Imad { d: d.step(&dst, 3, k, 1), a: d.step(&a, 0, k, 1), b: d.step(&bb, 1, k, 1), c: d.step(&c, 2, k, 1), comp, n: 1, negc: f(53) });
            }
        }
        21 | 26 => {
            // I32MAD, I32MAD2
            let wide = b(63, 59) == 26;
            let signed = if wide { f(41) } else { f(43) };
            let (t32, t16) = if signed { (Ty::S32, Ty::S16) } else { (Ty::U32, Ty::U16) };
            let mut dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
            let mut a = d.src0(b(20, 14), b(34, 34), wide && f(47), false, 7);
            let mut bb = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut c = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            dst.ty = t32;
            let comp;
            if wide {
                a.ty = t32;
                bb.ty = t32;
                c.ty = t32;
                bb.neg = f(40);
                c.neg = f(39);
                comp = [0; 3];
            } else {
                a.ty = t16;
                bb.ty = t16;
                c.ty = if b(39, 38) == 2 { t32 } else { t16 };
                comp = [f(56) as u8, f(53) as u8, (b(39, 38) != 2 && f(52)) as u8];
            }
            let (pred, n) = if wide { (b(58, 56) as u8, b(46, 44)) } else { (pred2(b(58, 57)), b(46, 44)) };
            for k in 0..n as usize + 1 {
                push(pred, U::Imad { d: d.step(&dst, 3, k, 1), a: d.step(&a, 0, k, 1), b: d.step(&bb, 1, k, 1), c: d.step(&c, 2, k, 1), comp, n: 1, negc: false });
            }
        }
        28 => {
            // SMP
            let mut c = d.src0(b(20, 14), b(34, 34), f(50), true, 8);
            c.ty = [Ty::F32, Ty::F16, Ty::C10, Ty::F32][b(36, 35) as usize];
            let s = d.src12(b(13, 7), b(31, 30), f(49), true, 8);
            let mut x = d.src12(b(6, 0), b(29, 28), f(48), true, 8);
            x.ty = c.ty;
            let bank = match (f(39), d.second) {
                (true, true) => Bank::Sa,
                (true, false) => Bank::Pa,
                _ => Bank::Temp,
            };
            let dst = Opnd { bank, num: b(27, 21), ty: [Ty::U8, Ty::U8, Ty::F16, Ty::F32][b(47, 46) as usize], ..nop };
            if b(38, 37) != 0 {
                p.unknown.push(w);
            }
            push(b(58, 56) as u8, U::Sample { d: dst, coord: c, dim: b(43, 42) as u8 + 1, sampler: s, lod: b(41, 40) as u8, extra: x, fmt: b(47, 46) as u8 });
        }
        29 | 30 => {
            // LDR (29), STR (30)
            let store = b(60, 59) == 2;
            let size = match b(37, 36) {
                0 => 4u8,
                1 => 2,
                _ => 1,
            };
            let mut base = d.src0(b(20, 14), b(34, 34), f(50), false, 7);
            let mut off = d.src12(b(13, 7), b(31, 30), f(49), false, 7);
            let mut s2 = d.src12(b(6, 0), b(29, 28), f(48), false, 7);
            base.ty = Ty::U32;
            off.ty = Ty::U32;
            s2.ty = Ty::U32;
            if off.bank == Bank::Imm {
                off.num *= size as u32;
            }
            let n = b(47, 44) as u8 + 1;
            let pre = !f(53);
            if store {
                for k in 0..n as usize {
                    push(b(58, 56) as u8, U::Store { s: d.step(&s2, 2, k, 1), base: d.step(&base, 0, k, 1), off: d.step(&off, 3, k, 1), n: 1, pre, size });
                }
            } else {
                let bank = match (f(39), d.second) {
                    (_, true) => Bank::Sa,
                    (true, _) => Bank::Pa,
                    _ => Bank::Temp,
                };
                let dst = Opnd { bank, num: b(27, 21), ty: Ty::U32, ..nop };
                push(b(58, 56) as u8, U::Load { d: dst, base, off, off2: s2, n, pre, size });
            }
        }
        31 => {
            let op2 = b(58, 56);
            if b(54, 52) == 0 && b(40, 38) == 5 {
                // NOP
            } else if op2 == 2 && b(53, 52) == 1 {
                // SMLSI : pas des répétitions.
                for (slot, mode, v) in [(3, f(35), b(31, 24)), (0, f(34), b(23, 16)), (1, f(33), b(15, 8)), (2, f(32), b(7, 0))] {
                    for i in 0..17 {
                        d.inc[slot][i] = if mode { (v >> (2 * (i & 3)) & 3) as i32 } else { i as i32 * v as u8 as i8 as i32 };
                    }
                }
            } else if op2 == 3 && b(53, 52) == 1 {
                // SMBO : départ des répétitions.
                for (slot, v) in [(3, b(47, 36)), (0, b(35, 24)), (1, b(23, 12)), (2, b(11, 0))] {
                    for i in 0..17 {
                        d.inc[slot][i] = i as i32 + v as i32;
                    }
                }
            } else if op2 == 1 && b(53, 52) == 3 {
                // Le prédicat désigne les voies conservées : le test opposé, de 1 à 3.
                let v = b(42, 41);
                push([0, 5, 6, 1][v as usize & 3], U::Kill);
            } else if op2 == 4 && b(53, 52) == 2 {
                // LIMM
                let dst = d.dest(b(27, 21), b(33, 32), f(51), false, 7);
                push(0, U::Imm { d: Opnd { ty: Ty::U32, ..dst }, v: b(20, 0) | b(40, 36) << 21 | b(49, 44) << 26 });
                let l = p.ops.last_mut().unwrap();
                l.pred = b(43, 41) as u8;
            } else if op2 == 3 && b(53, 52) == 3 {
                // DEPTHF
                let s = d.src0(b(20, 14), b(34, 34), f(51), true, 7);
                push(pred2(b(42, 41)), U::Depth(s));
            } else if b(54, 52) == 0 && b(40, 39) == 0 {
                // BR
                let mut off = b(19, 0) as i64;
                if f(38) && off & 1 << 19 != 0 {
                    off -= 1 << 20;
                }
                let i = p.ops.len();
                p.ops.push(Op { pred: op2 as u8, u: U::Branch(0) });
                br.push((i, pc as i64 + off));
            }
            // PHAS, SPEC (émission du sommet) : sans effet ici.
        }
        _ => p.unknown.push(w),
    }
}

fn dual(d: &mut Dec, w: u64, p: &mut Program) {
    let b = |hi: u32, lo: u32| bits(w, hi, lo);
    let f = |i: u32| w >> i & 1 != 0;
    let nop = Opnd { bank: Bank::Imm, num: 0, ty: Ty::F32, swz: XYZW, neg: false, abs: false };
    // Champs, du bit de poids fort : 0010 c g ss k d t p uuuu n aaa l r iiii wwww mm ff ee bbbbbbb ooo hh j q vv xx yyy z(7).
    let v4 = f(59);
    let g1neg = f(58);
    let pred = b(57, 56);
    let ext = f(54);
    let f16 = f(53);
    let g1ext = f(52);
    let uswz = b(51, 48);
    let uneg = f(47);
    let (o1, o2x) = (b(46, 44), f(43));
    let prim_u = f(42);
    let g0swz = b(41, 38);
    let g1swz = b(37, 34);
    let ubank_d = b(33, 32);
    let ubank = b(31, 30);
    let gd = b(29, 28);
    let dn = b(27, 21);
    let o2 = b(20, 18);
    let cfg = b(17, 16);
    let g2hi = f(15);
    let g2lo = f(14);
    let g1 = b(13, 12);
    let g0 = b(11, 10);
    let wm = b(9, 7);
    let un = b(6, 0);
    // Opération : (code, sources, vectorielle en lecture, en écriture).
    const K: [(Option<A>, usize, bool, bool); 14] = [
        (Some(A::Mad), 3, true, true),
        (Some(A::Dp), 2, true, false),
        (Some(A::Dp), 1, true, false),
        (Some(A::Mul), 2, true, true),
        (Some(A::Add), 2, true, true),
        (Some(A::Mov), 1, true, true),
        (Some(A::Rsq), 1, false, false),
        (Some(A::Rcp), 1, false, false),
        (Some(A::Mad), 3, false, false),
        (Some(A::Add), 2, false, false),
        (Some(A::Mul), 2, false, false),
        (Some(A::SubFlr), 2, false, false),
        (Some(A::Exp), 1, false, false),
        (Some(A::Log), 1, false, false),
    ];
    let i1 = ((!v4 && ext) as u32) << 3 | o1;
    let i2 = (o2x as u32) << 3 | o2;
    if i1 > 13 || i2 > 13 || i2 == 0 {
        p.unknown.push(w);
        return;
    }
    let (k1, k2) = (K[i1 as usize], K[i2 as usize]);
    let ty = if f16 { Ty::F16 } else { Ty::F32 };
    let uvec = if prim_u { k1.3 } else { k2.3 };
    let mut ud = d.dest(dn, ubank_d, false, uvec, if uvec { 8 } else { 7 });
    ud.ty = ty;
    let id = Opnd { bank: Bank::Int, num: 4 * gd, ty, ..nop };
    let (d1, d2) = if prim_u { (ud, id) } else { (id, ud) };
    // Sources : U unifiée, 0 à 2 internes.
    #[derive(Clone, Copy, PartialEq)]
    enum S {
        Un,
        I0,
        I1,
        I2,
    }
    use S::*;
    let l1: Option<Vec<S>> = match (k1.1, cfg) {
        (1, 0) => Some(vec![Un]),
        (1, 1) => Some(vec![I0]),
        (1, 2) => Some(vec![I1]),
        (1, 3) => Some(vec![I2]),
        (2, 0) => Some(vec![Un, I1]),
        (2, 1) => Some(vec![I0, Un]),
        (2, 2) => Some(vec![I0, I1]),
        (3, 0) => Some(vec![Un, I1, I2]),
        (3, 1) => Some(vec![I0, Un, I2]),
        (3, 2) => Some(vec![I0, I1, Un]),
        (3, 3) => Some(vec![I0, I1, I2]),
        _ => None,
    };
    let l2: Option<Vec<S>> = match (k1.1, k2.1, cfg) {
        (1, 1, 0) => Some(vec![I0]),
        (1, 1, _) => Some(vec![Un]),
        (1, 2, 0) => Some(vec![I0, I1]),
        (1, 2, 1) => Some(vec![Un, I1]),
        (1, 2, 2) => Some(vec![I0, Un]),
        (1, 2, _) => Some(vec![I1, Un]),
        (1, 3, 0) => Some(vec![I0, I1, I2]),
        (1, 3, 1) => Some(vec![Un, I1, I2]),
        (1, 3, 2) => Some(vec![I0, Un, I2]),
        (1, 3, _) => Some(vec![I0, Un, I1]),
        (2, 1, 0) => Some(vec![I0]),
        (2, 1, 1) => Some(vec![I1]),
        (2, 1, 2) => Some(vec![Un]),
        (2, 2, 0) => Some(vec![I0, I2]),
        (2, 2, 1) => Some(vec![I1, I2]),
        (2, 2, 2) => Some(vec![I2, Un]),
        (3, 1, 0) => Some(vec![I0]),
        (3, 1, 1) => Some(vec![I1]),
        (3, 1, 2) => Some(vec![I2]),
        (3, 1, 3) => Some(vec![Un]),
        _ => None,
    };
    let (Some(l1), Some(l2)) = (l1, l2) else {
        p.unknown.push(w);
        return;
    };
    let get = |l: &[S], k: &(Option<A>, usize, bool, bool)| -> [Opnd; 3] {
        let mut out = [nop; 3];
        for (i, s) in l.iter().enumerate() {
            let mut o = match s {
                Un => {
                    let mut o = d.src12(un, ubank, false, k.2, if k.2 { 8 } else { 7 });
                    o.swz = sw_dual(uswz, k1.1 < 2 && g2hi, v4);
                    o.abs = k1.1 < 2 && g2lo;
                    o.neg = uneg;
                    o
                }
                I0 => Opnd { bank: Bank::Int, num: 4 * g0, swz: sw_dual(g0swz, false, v4), ..nop },
                I1 => Opnd { bank: Bank::Int, num: 4 * g1, swz: sw_dual(g1swz, g1ext, v4), neg: g1neg, ..nop },
                I2 => Opnd { bank: Bank::Int, num: 4 * if k1.1 >= 2 { (g2hi as u32) << 1 | g2lo as u32 } else { 2 }, ..nop },
            };
            o.ty = ty;
            out[i] = o;
        }
        out
    };
    let full = wm as u8 | ((v4 && ext) as u8) << 3;
    let other = |k: &(Option<A>, usize, bool, bool), dst: &Opnd| -> u8 {
        if dst.bank == Bank::Int {
            return if v4 { 15 } else { 7 };
        }
        match (k.3, f16) {
            (true, true) => 15,
            (true, false) => 3,
            (false, true) => 3,
            (false, false) => 1,
        }
    };
    let m1 = if prim_u { other(&k1, &d1) } else { full };
    let m2 = if prim_u { full } else { other(&k2, &d2) };
    let mk = |k: &(Option<A>, usize, bool, bool), i: u32, dst: Opnd, mask: u8, mut s: [Opnd; 3]| -> U {
        let n = if v4 { 4 } else { 3 };
        // VSSQ : produit scalaire d'un vecteur par lui-même.
        if i == 2 {
            s[1] = s[0];
        }
        if !k.2 {
            // Scalaire : première composante choisie, répétée.
            for o in s.iter_mut() {
                o.swz = [o.swz[0]; 4];
            }
        }
        U::Alu { op: k.0.unwrap(), d: dst, mask, s, n: if k.0 == Some(A::Dp) { n } else { 1 } }
    };
    let a = mk(&k1, i1, d1, m1, get(&l1, &k1));
    let c = mk(&k2, i2, d2, m2, get(&l2, &k2));
    p.ops.push(Op { pred: pred2(pred), u: U::Dual(Box::new([a, c])) });
}

fn test(d: &mut Dec, w: u64, p: &mut Program) {
    let b = |hi: u32, lo: u32| bits(w, hi, lo);
    let f = |i: u32| w >> i & 1 != 0;
    let masked = b(63, 59) == 15;
    // VTST : 01001 ppp s - o y d r c e a v tt ii zz m hhh nn bb kk ff g(7) w ll uuuu j(7) q(7)
    let (alu, aop) = (b(19, 18), b(17, 14));
    let prec = f(47);
    let mut int = 0u8;
    let (op, ty, sub) = match alu {
        0 => {
            let ty = if prec { Ty::F32 } else { Ty::F16 };
            match aop {
                2 => (A::Add, ty, false),
                3 => (A::Frc, ty, false),
                4 => (A::Rcp, ty, false),
                5 => (A::Rsq, ty, false),
                6 => (A::Log, ty, false),
                7 => (A::Exp, ty, false),
                8 => (A::Dp, ty, false),
                9 => (A::Min, ty, false),
                10 => (A::Max, ty, false),
                11 => (A::Dsx, ty, false),
                12 => (A::Dsy, ty, false),
                13 => (A::Mul, ty, false),
                14 => (A::Add, ty, true),
                _ => {
                    p.unknown.push(w);
                    return;
                }
            }
        }
        1 => match aop {
            6 => (A::Add, Ty::S16, false),
            7 => (A::Add, Ty::S16, true),
            8 => (A::Mul, Ty::S16, false),
            9 => (A::Add, Ty::U16, false),
            10 => (A::Add, Ty::U16, true),
            11 => (A::Mul, Ty::U16, false),
            12 => (A::Add, Ty::S32, false),
            13 => (A::Add, Ty::U32, false),
            14 => (A::Add, Ty::S32, true),
            15 => (A::Add, Ty::U32, true),
            _ => {
                p.unknown.push(w);
                return;
            }
        },
        2 => match aop {
            0 => (A::Add, Ty::S8, false),
            1 => (A::Add, Ty::S8, true),
            2 | 7 => (A::Add, Ty::U8, false),
            3 | 8 => (A::Add, Ty::U8, true),
            4 => (A::Mul, Ty::S8, false),
            5 | 6 => (A::Mul, Ty::U8, false),
            _ => {
                p.unknown.push(w);
                return;
            }
        },
        _ => {
            // Opérations sur les bits : 1 et, 2 ou, 3 ou exclusif, 4 gauche, 5 droite, 6 rotation, 8 droite signée.
            if !matches!(aop, 0..=5 | 7) {
                p.unknown.push(w);
                return;
            }
            int = aop as u8 + 1;
            (A::Mov, Ty::U32, false)
        }
    };
    if int == 0 && !ty.float() {
        int = 32;
    }
    let dbl = alu == 0;
    let nb = if dbl { 8 } else { 7 };
    let mut s1 = d.src12(b(13, 7), b(31, 30), f(49), dbl, nb);
    let mut s2 = d.src12(b(6, 0), b(29, 28), f(48), dbl, nb);
    s1.ty = ty;
    s2.ty = ty;
    s1.neg = f(50);
    if f(46) && dbl {
        s2.swz = [0; 4];
    }
    let (sign, zero) = (b(43, 42), b(41, 40));
    let cmp = match (zero == 1, sign) {
        (false, 0) => C::Ne,
        (false, 1) => C::Lt,
        (false, _) => C::Gt,
        (true, 0) => C::Eq,
        (true, 1) => C::Le,
        (true, _) => C::Ge,
    };
    let pred = b(58, 56) as u8;
    if masked {
        let mut dst = d.dest(b(27, 21), b(33, 32), f(51), dbl, nb);
        dst.ty = ty;
        let n = if op == A::Dp || (alu == 0 && b(37, 36) == 2) { 4 } else { 1 };
        p.ops.push(Op { pred, u: U::TestMask { d: dst, op, cmp, a: s1, b: s2, sub, n, int } });
    } else {
        let comp = b(38, 36);
        if comp > 3 {
            p.unknown.push(w);
        }
        p.ops.push(Op { pred, u: U::Test { p: b(35, 34) as u8 & 3, op, cmp, a: s1, b: s2, sub, comp: comp as u8 & 3, int } });
    }
}

// --- Moteur abstrait ---

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Fc {
    Eq,
    Ne,
    Lt,
    Le,
    #[allow(dead_code)]
    Uno,
}

/// Opérations sur quatre voies de 32 bits. Les masques valent 0 ou tous les bits à 1.
pub(crate) trait Back {
    type V: Copy;
    fn k(&mut self, v: u32) -> Self::V;
    fn ld(&mut self, off: usize) -> Self::V;
    fn st(&mut self, off: usize, v: Self::V);
    fn iadd(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn isub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn imul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn and(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn or(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn xor(&mut self, a: Self::V, b: Self::V) -> Self::V;
    /// Décalages constants : 0 gauche, 1 droite, 2 droite signée.
    fn shi(&mut self, k: u8, a: Self::V, n: u32) -> Self::V;
    /// Décalages par voie (quantités de 0 à 31).
    fn shv(&mut self, k: u8, a: Self::V, n: Self::V) -> Self::V;
    fn fadd(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn fsub(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn fmul(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn fdiv(&mut self, a: Self::V, b: Self::V) -> Self::V;
    fn fsqrt(&mut self, a: Self::V) -> Self::V;
    fn floor(&mut self, a: Self::V) -> Self::V;
    fn nearest(&mut self, a: Self::V) -> Self::V;
    fn fcmp(&mut self, c: Fc, a: Self::V, b: Self::V) -> Self::V;
    /// 0 égal, 1 inférieur signé, 2 inférieur non signé.
    fn icmp(&mut self, c: u8, a: Self::V, b: Self::V) -> Self::V;
    fn sel(&mut self, m: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn f2i(&mut self, a: Self::V) -> Self::V;
    fn i2f(&mut self, a: Self::V) -> Self::V;
    fn u2f(&mut self, a: Self::V) -> Self::V;
    /// Permutation des voies.
    fn perm(&mut self, a: Self::V, p: [usize; 4]) -> Self::V;
    /// Routine : 0 texture, 1 mémoire et accès calculés, 2 log2, 3 exp2 (voir `helper`).
    fn call(&mut self, kind: u32, arg: u32, arg2: u32);
    /// Conversions directes, si la réalisation en a : flottant vers demi-précision (`to`) ou retour.
    fn half(&mut self, _to: bool, _a: Self::V) -> Option<Self::V> {
        None
    }
    /// `v` rangé dans les `n` bits de `old` à partir de `sh`, et bits relus.
    fn join(&mut self, _old: Self::V, _v: Self::V, _sh: u32, _n: u32) -> Option<Self::V> {
        None
    }
    fn part(&mut self, _w: Self::V, _sh: u32, _n: u32) -> Option<Self::V> {
        None
    }
}

const O_TMP: usize = offset_of!(Ctx, tmp);
fn reg_off(bank: Bank, num: u32) -> usize {
    let n = num as usize;
    match bank {
        Bank::Temp => offset_of!(Ctx, temp) + 16 * (n & 255),
        Bank::Pa => offset_of!(Ctx, pa) + 16 * (n & 255),
        Bank::Out => offset_of!(Ctx, out) + 16 * (n & 63),
        Bank::Sa => offset_of!(Ctx, sa) + 16 * (n & 255),
        Bank::Int => offset_of!(Ctx, int) + 16 * (n & 15),
        Bank::Idx => offset_of!(Ctx, idx) + 16 * (n & 3),
        _ => offset_of!(Ctx, tmp),
    }
}

const K0: [u32; 64] = [
    0x0000_0000, 0x0000_0000, 0x3F80_0000, 0x3F80_0000, 0x4000_0000, 0x4100_0000, 0x4200_0000, 0x4300_0000, 0x4400_0000, 0x4500_0000, 0x4600_0000, 0x4700_0000, 0x3F00_0000, 0x3E00_0000, 0x3D00_0000, 0x3C00_0000, 0x3B00_0000, 0x3A00_0000, 0x3900_0000,
    0x3800_0000, 0x402D_F854, 0x3FB5_04F3, 0x4049_0FDB, 0x3F49_0FDB, 0x40C9_0FDB, 0x41C9_0FDB, 0x3780_0000, 0x3780_0080, 0x35D0_0D01, 0x3988_8889, 0x3CAA_AAAB, 0x3F00_0000, 0x0000_0000, 0x0000_0000, 0x3C00_3C00, 0x4400_4000, 0x5400_5000, 0x6400_6000,
    0x7400_7000, 0x3400_3800, 0x2400_2800, 0x1400_1800, 0x0400_0800, 0x35E2_416F, 0x39A8_3DA8, 0x3E48_4248, 0x4A48_4648, 0x0000_0000, 0x0000_0000, 0x3000_2555, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0xFFFF_FFFF,
    0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0x7FFF_7FFF, 0x7FFF_7FFF, 0x7FFF_7FFF, 0x7FFF_7FFF,
];
const K1: [u32; 64] = [
    0x0000_0000, 0x3F80_0000, 0x0000_0000, 0x3F80_0000, 0x4080_0000, 0x4180_0000, 0x4280_0000, 0x4380_0000, 0x4480_0000, 0x4580_0000, 0x4680_0000, 0x4780_0000, 0x3E80_0000, 0x3D80_0000, 0x3C80_0000, 0x3B80_0000, 0x3A80_0000, 0x3980_0000, 0x3880_0000,
    0x3780_0000, 0x3EBC_5AB2, 0x3F35_04F3, 0x3FC9_0FDB, 0x3EC9_0FDB, 0x4149_0FDB, 0x0000_0000, 0x3800_0000, 0x3800_0100, 0x37B6_0B61, 0x3B2A_AAAB, 0x3E00_0000, 0x3F80_0000, 0x3C00_0000, 0x0000_0000, 0x3C00_3C00, 0x4C00_4800, 0x5C00_5800, 0x6C00_6800,
    0x0000_7800, 0x2C00_3000, 0x1C00_2000, 0x0C00_1000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x3648_3A48, 0x0000_4E48, 0x0000_0000, 0x1955_0C44, 0x3C00_3800, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
    0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
];

/// Décode une demi-précision (constantes).
pub fn half(h: u32) -> f32 {
    let s = (h & 0x8000) << 16;
    let m = h & 0x7FFF;
    let a = if m < 0x400 {
        m as f32 * f32::from_bits(0x3380_0000)
    } else if m >= 0x7C00 {
        f32::from_bits(0x7F80_0000 | (m & 0x3FF) << 13)
    } else {
        f32::from_bits((m << 13) + 0x3800_0000)
    };
    f32::from_bits(a.to_bits() | s)
}

/// Routines appelées : arguments et résultats dans `tmp`.
pub struct Env<'a> {
    /// (contexte, échantillonneur, genre) : coordonnées en tmp[0..3], complément en tmp[3..9] ; résultat en tmp[16..20].
    pub sample: &'a dyn Fn(&mut Ctx, u32, u32, u32),
    /// (adresse) → octet.
    pub read: &'a dyn Fn(u32, u32) -> u32,
    pub write: &'a dyn Fn(u32, u32, u32),
}

pub unsafe extern "C" fn helper(c: *mut Ctx, kind: u32, arg: u32, arg2: u32) {
    let c = unsafe { &mut *c };
    let env = unsafe { &*(c.user as *const Env) };
    match kind {
        0 => (env.sample)(c, arg, arg2, 0),
        // Lecture mémoire : adresses en tmp[0] ; arg octets ; vers tmp[16].
        1 => {
            for l in 0..4 {
                c.tmp[16][l] = if c.tmp[1][l] != 0 { (env.read)(c.tmp[0][l], arg) } else { 0 };
            }
        }
        2 => {
            for l in 0..4 {
                if c.tmp[1][l] != 0 {
                    (env.write)(c.tmp[0][l], c.tmp[2][l], arg);
                }
            }
        }
        3 => {
            for l in 0..4 {
                c.tmp[16][l] = log2(f32::from_bits(c.tmp[0][l])).to_bits();
            }
        }
        4 => {
            for l in 0..4 {
                c.tmp[16][l] = exp2(f32::from_bits(c.tmp[0][l])).to_bits();
            }
        }
        // Accès calculé : numéros de registre en tmp[0], arg = zone ; lecture (5) ou écriture masquée (6).
        _ => {
            for l in 0..4 {
                let n = c.tmp[0][l] as usize & 255;
                let r = match arg {
                    0 => &mut c.temp[n],
                    1 => &mut c.out[n & 63],
                    2 => &mut c.pa[n],
                    _ => &mut c.sa[n],
                };
                if kind == 5 {
                    c.tmp[16][l] = r[l];
                } else if c.tmp[1][l] != 0 {
                    r[l] = c.tmp[2][l];
                }
            }
        }
    }
}

/// log2 et exp2 calculés par polynômes : mêmes résultats sur toutes les machines.
pub fn log2(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let d = x as f64;
    let b = d.to_bits();
    let mut e = (b >> 52 & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits(b & 0x000F_FFFF_FFFF_FFFF | 1023 << 52);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln(m) = 2 atanh((m-1)/(m+1))
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut s = 0.0;
    let mut k = 21;
    while k >= 1 {
        s = s * t2 + 1.0 / k as f64;
        k -= 2;
    }
    (e as f64 + 2.0 * t * s * std::f64::consts::LOG2_E) as f32
}
pub fn exp2(x: f32) -> f32 {
    if x.is_nan() {
        return 1.0;
    }
    let d = (x as f64).clamp(-200.0, 200.0);
    let n = (d + 0.5).floor();
    let r = (d - n) * std::f64::consts::LN_2;
    let mut s = 1.0;
    let mut k = 14;
    while k >= 1 {
        s = 1.0 + s * r / k as f64;
        k -= 1;
    }
    (s * f64::from_bits(((n as i64 + 1023) as u64) << 52)) as f32
}

pub(crate) struct Lower<'a, B: Back> {
    pub(crate) b: &'a mut B,
    /// Programme avec prédicats ou sauts : écritures masquées.
    pub(crate) masked: bool,
    pub(crate) branches: bool,
}

impl<B: Back> Lower<'_, B> {
    fn kf(&mut self, v: f32) -> B::V {
        self.b.k(v.to_bits())
    }
    fn word(&mut self, o: &Opnd, i: u32) -> B::V {
        match o.bank {
            Bank::Const => {
                let n = o.num as usize & 63;
                self.b.k(if i & 1 != 0 { K1[n] } else { K0[n] })
            }
            Bank::Imm => self.b.k(o.num),
            Bank::Global => self.b.k(0),
            Bank::Dyn(x, z) => {
                let idx = self.b.ld(reg_off(Bank::Idx, x as u32));
                let two = self.b.shi(0, idx, 1);
                let k = self.b.k(o.num + i);
                let n = self.b.iadd(two, k);
                self.b.st(O_TMP, n);
                self.b.call(5, z as u32, 0);
                self.b.ld(O_TMP + 16 * 16)
            }
            b => self.b.ld(reg_off(b, o.num + i)),
        }
    }
    fn store_word(&mut self, o: &Opnd, i: u32, v: B::V, m: Option<B::V>) {
        match o.bank {
            Bank::Const | Bank::Imm | Bank::Global => {}
            Bank::Dyn(x, z) => {
                let idx = self.b.ld(reg_off(Bank::Idx, x as u32));
                let two = self.b.shi(0, idx, 1);
                let k = self.b.k(o.num + i);
                let n = self.b.iadd(two, k);
                let all = self.b.k(u32::MAX);
                self.b.st(O_TMP, n);
                self.b.st(O_TMP + 16, m.unwrap_or(all));
                self.b.st(O_TMP + 32, v);
                self.b.call(6, z as u32, 0);
            }
            b => {
                let off = reg_off(b, o.num + i);
                let v = match m {
                    Some(m) => {
                        let old = self.b.ld(off);
                        self.b.sel(m, v, old)
                    }
                    None => v,
                };
                self.b.st(off, v);
            }
        }
    }
    fn h2f(&mut self, h: B::V) -> B::V {
        if let Some(v) = self.b.half(false, h) {
            return v;
        }
        let k = self.b.k(0x8000);
        let s = self.b.and(h, k);
        let s = self.b.shi(0, s, 16);
        let k = self.b.k(0x7FFF);
        let m = self.b.and(h, k);
        let f = self.b.u2f(m);
        let tiny = self.kf(f32::from_bits(0x3380_0000));
        let den = self.b.fmul(f, tiny);
        let sh = self.b.shi(0, m, 13);
        let k = self.b.k(0x3800_0000);
        let nor = self.b.iadd(sh, k);
        let k = self.b.k(0x7F80_0000);
        let inf = self.b.or(sh, k);
        let k = self.b.k(0x400);
        let small = self.b.icmp(2, m, k);
        let k = self.b.k(0x7C00);
        let fin = self.b.icmp(2, m, k);
        let r = self.b.sel(fin, nor, inf);
        let r = self.b.sel(small, den, r);
        self.b.or(r, s)
    }
    /// Arrondi au plus proche (pair), comme l'IEEE.
    fn f2h(&mut self, f: B::V) -> B::V {
        if let Some(v) = self.b.half(true, f) {
            return v;
        }
        let k = self.b.k(0x8000_0000);
        let s = self.b.and(f, k);
        let s = self.b.shi(1, s, 16);
        let k = self.b.k(0x7FFF_FFFF);
        let a = self.b.and(f, k);
        let l = self.b.shi(1, a, 13);
        let k = self.b.k(1);
        let l = self.b.and(l, k);
        let k = self.b.k(0x0FFF);
        let r = self.b.iadd(a, k);
        let r = self.b.iadd(r, l);
        let k = self.b.k(0x3800_0000);
        let r = self.b.isub(r, k);
        let nor = self.b.shi(1, r, 13);
        let k = self.kf(16_777_216.0);
        let d = self.b.fmul(a, k);
        let d = self.b.nearest(d);
        let den = self.b.f2i(d);
        let k = self.b.k(0x3880_0000);
        let small = self.b.icmp(2, a, k);
        let k = self.b.k(0x4780_0000);
        let fin = self.b.icmp(2, a, k);
        let k = self.b.k(0x7F80_0001);
        let num = self.b.icmp(2, a, k);
        let (ki, kn) = (self.b.k(0x7C00), self.b.k(0x7E00));
        let big = self.b.sel(num, ki, kn);
        let r = self.b.sel(fin, nor, big);
        let r = self.b.sel(small, den, r);
        self.b.or(r, s)
    }
    /// Composante en valeur entière étendue (types entiers) ou flottante.
    pub(crate) fn raw(&mut self, o: &Opnd, c: u32) -> B::V {
        match o.ty {
            Ty::F32 | Ty::U32 | Ty::S32 => self.word(o, c),
            Ty::F16 => {
                if o.bank == Bank::Int {
                    return self.word(o, c);
                }
                if o.bank == Bank::Const {
                    let n = o.num as usize & 63;
                    let w = if c >= 2 { K1[n] } else { K0[n] };
                    return self.kf(half(w >> (16 * (c & 1)) & 0xFFFF));
                }
                let w = self.word(o, c / 2);
                let h = if let Some(h) = self.b.part(w, 16 * (c & 1), 16) {
                    h
                } else if c & 1 != 0 {
                    self.b.shi(1, w, 16)
                } else {
                    let k = self.b.k(0xFFFF);
                    self.b.and(w, k)
                };
                self.h2f(h)
            }
            Ty::C10 => {
                if o.bank == Bank::Int {
                    return self.word(o, c);
                }
                // Dix bits signés, huit de fraction ; la quatrième composante commence le mot suivant.
                let w = self.word(o, c / 3);
                let l = self.b.shi(0, w, 22 - 10 * (c % 3));
                let v = self.b.shi(2, l, 22);
                let f = self.b.i2f(v);
                let k = self.kf(1.0 / 256.0);
                self.b.fmul(f, k)
            }
            Ty::U8 | Ty::O8 => {
                let w = self.word(o, c / 4);
                if let Some(v) = self.b.part(w, 8 * (c & 3), 8) {
                    return v;
                }
                let v = self.b.shi(1, w, 8 * (c & 3));
                let k = self.b.k(255);
                self.b.and(v, k)
            }
            Ty::S8 => {
                let w = self.word(o, c / 4);
                let v = self.b.shi(0, w, 24 - 8 * (c & 3));
                self.b.shi(2, v, 24)
            }
            Ty::U16 => {
                let w = self.word(o, c / 2);
                let v = self.b.shi(1, w, 16 * (c & 1));
                let k = self.b.k(0xFFFF);
                self.b.and(v, k)
            }
            Ty::S16 => {
                let w = self.word(o, c / 2);
                let v = self.b.shi(0, w, 16 - 16 * (c & 1));
                self.b.shi(2, v, 16)
            }
        }
    }
    /// Composante `i` d'un opérande, avec permutation et modificateurs.
    fn get(&mut self, o: &Opnd, i: usize) -> B::V {
        let s = o.swz[i & 3];
        let mut v = match s {
            0..=3 => self.raw(o, s as u32),
            4 => self.b.k(0),
            5 => {
                if o.ty.float() { self.kf(1.0) } else { self.b.k(1) }
            }
            6 => {
                if o.ty.float() { self.kf(2.0) } else { self.b.k(2) }
            }
            _ => self.kf(0.5),
        };
        if o.ty.float() {
            if o.abs {
                let k = self.b.k(0x7FFF_FFFF);
                v = self.b.and(v, k);
            }
            if o.neg {
                let k = self.b.k(0x8000_0000);
                v = self.b.xor(v, k);
            }
        } else if o.neg {
            let z = self.b.k(0);
            v = self.b.isub(z, v);
        }
        v
    }
    /// Écrit la composante `c`.
    pub(crate) fn put(&mut self, o: &Opnd, c: u32, v: B::V, m: Option<B::V>) {
        match o.ty {
            Ty::F32 | Ty::U32 | Ty::S32 => self.store_word(o, c, v, m),
            Ty::F16 => {
                if o.bank == Bank::Int {
                    // Précision de la demi-précision, gardée en 32 bits.
                    let h = self.f2h(v);
                    let f = self.h2f(h);
                    return self.store_word(o, c, f, m);
                }
                let h = self.f2h(v);
                self.put_bits(o, c, h, 16, m);
            }
            Ty::C10 => {
                if o.bank == Bank::Int {
                    return self.store_word(o, c, v, m);
                }
                let k = self.kf(256.0);
                let x = self.b.fmul(v, k);
                let x = self.b.nearest(x);
                let x = self.b.f2i(x);
                let (lo, hi) = (self.b.k(-512i32 as u32), self.b.k(511));
                let l = self.b.icmp(1, x, lo);
                let x = self.b.sel(l, lo, x);
                let g = self.b.icmp(1, hi, x);
                let x = self.b.sel(g, hi, x);
                let (w, sh) = (c / 3, 10 * (c % 3));
                let old = self.word(o, w);
                let k = self.b.k(0x3FF << sh);
                let nk = self.b.k(!(0x3FF << sh));
                let n = self.b.shi(0, x, sh);
                let n = self.b.and(n, k);
                let o2 = self.b.and(old, nk);
                let r = self.b.or(o2, n);
                self.store_word(o, w, r, m);
            }
            Ty::U8 | Ty::S8 | Ty::O8 => self.put_bits(o, c, v, 8, m),
            Ty::U16 | Ty::S16 => self.put_bits(o, c, v, 16, m),
        }
    }
    fn put_bits(&mut self, o: &Opnd, c: u32, v: B::V, n: u32, m: Option<B::V>) {
        let per = 32 / n;
        let (w, sh) = (c / per, n * (c % per));
        let mask = ((1u64 << n) - 1) as u32;
        let old = self.word(o, w);
        if let Some(r) = self.b.join(old, v, sh, n) {
            return self.store_word(o, w, r, m);
        }
        let k = self.b.k(mask << sh);
        let nk = self.b.k(!(mask << sh));
        let x = self.b.shi(0, v, sh);
        let x = self.b.and(x, k);
        let o2 = self.b.and(old, nk);
        let r = self.b.or(o2, x);
        self.store_word(o, w, r, m);
    }
    fn not(&mut self, a: B::V) -> B::V {
        let k = self.b.k(u32::MAX);
        self.b.xor(a, k)
    }
    fn fc(&mut self, c: C, a: B::V, b: B::V) -> B::V {
        match c {
            C::Eq => self.b.fcmp(Fc::Eq, a, b),
            C::Ne => self.b.fcmp(Fc::Ne, a, b),
            C::Lt => self.b.fcmp(Fc::Lt, a, b),
            C::Le => self.b.fcmp(Fc::Le, a, b),
            C::Gt => self.b.fcmp(Fc::Lt, b, a),
            C::Ge => self.b.fcmp(Fc::Le, b, a),
        }
    }
    fn ic(&mut self, c: C, a: B::V, b: B::V, signed: bool) -> B::V {
        let lt = if signed { 1 } else { 2 };
        match c {
            C::Eq => self.b.icmp(0, a, b),
            C::Ne => {
                let e = self.b.icmp(0, a, b);
                self.not(e)
            }
            C::Lt => self.b.icmp(lt, a, b),
            C::Gt => self.b.icmp(lt, b, a),
            C::Le => {
                let g = self.b.icmp(lt, b, a);
                self.not(g)
            }
            C::Ge => {
                let l = self.b.icmp(lt, a, b);
                self.not(l)
            }
        }
    }
    fn cmp(&mut self, c: C, a: B::V, b: B::V, ty: Ty) -> B::V {
        if ty.float() { self.fc(c, a, b) } else { self.ic(c, a, b, ty.signed()) }
    }
    fn fmin(&mut self, a: B::V, b: B::V, max: bool) -> B::V {
        // Le deuxième si l'un est NaN.
        let c = if max { self.b.fcmp(Fc::Lt, b, a) } else { self.b.fcmp(Fc::Lt, a, b) };
        self.b.sel(c, a, b)
    }
    fn scalar_fn(&mut self, op: A, a: B::V) -> B::V {
        match op {
            A::Rcp => {
                let one = self.kf(1.0);
                self.b.fdiv(one, a)
            }
            A::Rsq => {
                let k = self.b.k(0x7FFF_FFFF);
                let x = self.b.and(a, k);
                let s = self.b.fsqrt(x);
                let one = self.kf(1.0);
                self.b.fdiv(one, s)
            }
            _ => {
                let a = if op == A::Log {
                    let k = self.b.k(0x7FFF_FFFF);
                    self.b.and(a, k)
                } else {
                    a
                };
                self.b.st(O_TMP, a);
                self.b.call(if op == A::Log { 3 } else { 4 }, 0, 0);
                self.b.ld(O_TMP + 16 * 16)
            }
        }
    }
    fn alu(&mut self, op: A, s: &[Opnd; 3], i: usize, n: u8) -> B::V {
        match op {
            A::Mov => self.get(&s[0], i),
            A::Mul => {
                let (a, b) = (self.get(&s[0], i), self.get(&s[1], i));
                self.b.fmul(a, b)
            }
            A::Add => {
                let (a, b) = (self.get(&s[0], i), self.get(&s[1], i));
                self.b.fadd(a, b)
            }
            A::Mad => {
                let (a, b, c) = (self.get(&s[0], i), self.get(&s[1], i), self.get(&s[2], i));
                let p = self.b.fmul(a, b);
                self.b.fadd(p, c)
            }
            A::Frc => {
                let a = self.get(&s[0], i);
                let f = self.b.floor(a);
                self.b.fsub(a, f)
            }
            A::Dsx => {
                let a = self.get(&s[0], i);
                let (l, r) = (self.b.perm(a, [0, 0, 2, 2]), self.b.perm(a, [1, 1, 3, 3]));
                self.b.fsub(r, l)
            }
            A::Dsy => {
                let a = self.get(&s[0], i);
                let (t, b) = (self.b.perm(a, [0, 1, 0, 1]), self.b.perm(a, [2, 3, 2, 3]));
                self.b.fsub(b, t)
            }
            A::Min | A::Max => {
                let (a, b) = (self.get(&s[0], i), self.get(&s[1], i));
                self.fmin(a, b, op == A::Max)
            }
            A::Dp => {
                let mut r = None;
                for k in 0..n as usize {
                    let (a, b) = (self.get(&s[0], k), self.get(&s[1], k));
                    let p = self.b.fmul(a, b);
                    r = Some(match r {
                        None => p,
                        Some(x) => self.b.fadd(x, p),
                    });
                }
                r.unwrap()
            }
            A::SubFlr => {
                let (a, b) = (self.get(&s[0], 0), self.get(&s[1], 0));
                let f = self.b.floor(b);
                self.b.fsub(a, f)
            }
            _ => {
                let a = self.get(&s[0], 0);
                self.scalar_fn(op, a)
            }
        }
    }
    /// Valeurs d'une opération, sans les écrire.
    fn eval(&mut self, u: &U) -> Vec<(u32, B::V)> {
        let U::Alu { op, mask, s, n, .. } = u else { return Vec::new() };
        let once = matches!(op, A::Dp | A::Rcp | A::Rsq | A::Log | A::Exp | A::SubFlr);
        let mut r = None;
        let mut out = Vec::new();
        for i in 0..4 {
            if mask >> i & 1 != 0 {
                let v = match r {
                    Some(v) if once => v,
                    _ => self.alu(*op, s, i, *n),
                };
                r = Some(v);
                out.push((i as u32, v));
            }
        }
        out
    }
    fn write(&mut self, d: &Opnd, vals: &[(u32, B::V)], m: &[Option<B::V>; 4]) {
        for &(c, v) in vals {
            self.put(d, c, v, m[c as usize]);
        }
    }

    /// Masques d'écriture, par composante.
    pub(crate) fn masks(&mut self, pred: u8) -> [Option<B::V>; 4] {
        let act = if self.branches { Some(self.b.ld(offset_of!(Ctx, active))) } else { None };
        let p = |s: &mut Self, i: usize, inv: bool| {
            let v = s.b.ld(offset_of!(Ctx, pred) + 16 * i);
            if inv { s.not(v) } else { v }
        };
        let join = |s: &mut Self, v: B::V| match act {
            Some(a) => s.b.and(a, v),
            None => v,
        };
        match pred {
            0 => [act; 4],
            1..=4 => {
                let v = p(self, pred as usize - 1, false);
                [Some(join(self, v)); 4]
            }
            5 | 6 | 8 => {
                let v = p(self, if pred == 8 { 2 } else { pred as usize - 5 }, true);
                [Some(join(self, v)); 4]
            }
            _ => std::array::from_fn(|i| {
                let v = p(self, i, false);
                Some(join(self, v))
            }),
        }
    }

    fn int_op(&mut self, k: u8, a: B::V, b: B::V) -> B::V {
        match k {
            0 => self.b.and(a, b),
            1 => self.b.or(a, b),
            2 => self.b.xor(a, b),
            _ => {
                let m = self.b.k(31);
                let n = self.b.and(b, m);
                match k {
                    3 => self.b.shv(0, a, n),
                    4 => self.b.shv(1, a, n),
                    5 => self.b.shv(2, a, n),
                    _ => {
                        let l = self.b.shv(0, a, n);
                        let z = self.b.k(0);
                        let c = self.b.isub(z, n);
                        let c = self.b.and(c, m);
                        let r = self.b.shv(1, a, c);
                        self.b.or(l, r)
                    }
                }
            }
        }
    }
    /// Valeur testée et valeur de comparaison.
    fn test_vals(&mut self, op: A, a: &Opnd, b: &Opnd, sub: bool, i: usize, int: u8) -> (B::V, B::V, Ty) {
        if int != 0 && int < 32 {
            let (x, y) = (self.get(a, i), self.get(b, i));
            let k = [0u8, 1, 2, 3, 4, 6, 0, 5][int as usize - 1];
            let v = self.int_op(k, x, y);
            return (v, self.b.k(0), Ty::U32);
        }
        if sub {
            return (self.get(a, i), self.get(b, i), a.ty);
        }
        let z = self.b.k(0);
        let v = if int == 32 {
            let (x, y) = (self.get(a, i), self.get(b, i));
            let r = if op == A::Mul { self.b.imul(x, y) } else { self.b.iadd(x, y) };
            // Tronqué à la taille du type.
            match a.ty {
                Ty::S8 | Ty::S16 => {
                    let n = if a.ty == Ty::S8 { 24 } else { 16 };
                    let l = self.b.shi(0, r, n);
                    self.b.shi(2, l, n)
                }
                Ty::U8 | Ty::U16 => {
                    let k = self.b.k(if a.ty == Ty::U8 { 255 } else { 0xFFFF });
                    self.b.and(r, k)
                }
                _ => r,
            }
        } else {
            let nop = Opnd { bank: Bank::Imm, num: 0, ty: Ty::F32, swz: XYZW, neg: false, abs: false };
            match op {
                A::Rcp | A::Rsq | A::Log | A::Exp => {
                    let x = self.get(a, i);
                    self.scalar_fn(op, x)
                }
                _ => self.alu(op, &[*a, *b, nop], i, 4),
            }
        };
        (v, z, a.ty)
    }

    fn clamp01(&mut self, v: B::V) -> B::V {
        let (z, o) = (self.b.k(0), self.kf(1.0));
        let v = self.fmin(v, z, true);
        self.fmin(v, o, false)
    }
    pub(crate) fn to_u8(&mut self, v: B::V) -> B::V {
        let c = self.clamp01(v);
        let k = self.kf(255.0);
        let x = self.b.fmul(c, k);
        let x = self.b.nearest(x);
        self.b.f2i(x)
    }
    fn unorm8(&mut self, v: B::V) -> B::V {
        let f = self.b.u2f(v);
        let k = self.kf(1.0 / 255.0);
        self.b.fmul(f, k)
    }

    pub(crate) fn op(&mut self, o: &Op) {
        let m = self.masks(o.pred);
        match &o.u {
            U::Nop | U::Branch(_) => {}
            u @ U::Alu { d, .. } => {
                let v = self.eval(u);
                self.write(d, &v, &m);
            }
            U::Dual(x) => {
                let (a, b) = (self.eval(&x[0]), self.eval(&x[1]));
                for (u, v) in x.iter().zip([a, b]) {
                    if let U::Alu { d, .. } = u {
                        self.write(d, &v, &m);
                    }
                }
            }
            U::Cond { cmp, d, mask, t, a, b } => {
                let mut out = Vec::new();
                for i in 0..4 {
                    if mask >> i & 1 != 0 {
                        let x = self.get(t, i);
                        let z = self.b.k(0);
                        let c = self.cmp(*cmp, x, z, t.ty);
                        let (p, q) = (self.get(a, i), self.get(b, i));
                        out.push((i as u32, self.b.sel(c, p, q)));
                    }
                }
                self.write(d, &out, &m);
            }
            U::Pack { d, mask, s, s2, scale } => {
                let mut out = Vec::new();
                for i in 0..4 {
                    if mask >> i & 1 == 0 {
                        continue;
                    }
                    // Composantes 2 et 3 d'une source de 32 bits : deuxième registre.
                    let c = s.swz[i];
                    let v = if s.ty == Ty::F32 && c >= 2 && s.bank != Bank::Int && s.bank != Bank::Const {
                        self.raw(s2, c as u32 - 2)
                    } else {
                        self.raw(s, c as u32)
                    };
                    let v = match (s.ty.float(), d.ty.float()) {
                        (true, true) | (false, false) => v,
                        (false, true) => {
                            let f = if s.ty.signed() { self.b.i2f(v) } else { self.b.u2f(v) };
                            if *scale {
                                let k = match s.ty {
                                    Ty::U8 | Ty::O8 => 1.0 / 255.0,
                                    Ty::S8 => 1.0 / 127.0,
                                    Ty::U16 => 1.0 / 65535.0,
                                    _ => 1.0 / 32767.0,
                                };
                                let k = self.kf(k);
                                self.b.fmul(f, k)
                            } else {
                                f
                            }
                        }
                        (true, false) => {
                            let (lo, hi) = match d.ty {
                                Ty::U8 | Ty::O8 => (0.0, 255.0),
                                Ty::S8 => (-128.0, 127.0),
                                Ty::U16 => (0.0, 65535.0),
                                _ => (-32768.0, 32767.0),
                            };
                            let x = if *scale {
                                let k = self.kf(hi);
                                let x = self.b.fmul(v, k);
                                self.b.nearest(x)
                            } else {
                                v
                            };
                            let (l, h) = (self.kf(lo), self.kf(hi));
                            let x = self.fmin(x, l, true);
                            let x = self.fmin(x, h, false);
                            self.b.f2i(x)
                        }
                    };
                    out.push((i as u32, v));
                }
                self.write(d, &out, &m);
            }
            U::Bits { op, d, a, b, inv, rot, half } => {
                let x = self.get(a, 0);
                let mut y = self.get(b, 0);
                if *rot != 0 {
                    let n = if *half { *rot as u32 & 15 } else { *rot as u32 };
                    let l = self.b.shi(0, y, n);
                    let r = self.b.shi(1, y, (if *half { 16 } else { 32 }) - n);
                    y = if n == 0 { y } else { self.b.or(l, r) };
                }
                if *inv {
                    y = self.not(y);
                }
                if *half {
                    let k = self.b.k(0xFFFF);
                    y = self.b.and(y, k);
                }
                let x = if *op == 5 && *half {
                    let l = self.b.shi(0, x, 16);
                    self.b.shi(2, l, 16)
                } else {
                    x
                };
                let r = self.int_op(*op, x, y);
                self.write(d, &[(0, r)], &m);
            }
            U::Imad { d, a, b, c, comp, n, negc } => {
                let mut out = Vec::new();
                for i in 0..*n as usize {
                    let (x, y, z) = (self.get(a, i + comp[0] as usize), self.get(b, i + comp[1] as usize), self.get(c, i + comp[2] as usize));
                    let p = self.b.imul(x, y);
                    let r = if *negc { self.b.isub(p, z) } else { self.b.iadd(p, z) };
                    out.push((i as u32, r));
                }
                self.write(d, &out, &m);
            }
            U::Sop { d, s, rgb, alpha, cop, aop, comp1, mask } => {
                let mut v: [[Option<B::V>; 4]; 3] = [[None; 4]; 3];
                for k in 0..3 {
                    if k == 0 && s[0].bank == Bank::Imm {
                        continue;
                    }
                    for i in 0..4 {
                        let x = self.get(&s[k], i);
                        let mut x = self.unorm8(x);
                        if k == 1 && *comp1 {
                            let o = self.kf(1.0);
                            x = self.b.fsub(o, x);
                        }
                        v[k][i] = Some(x);
                    }
                }
                let one = self.kf(1.0);
                let zero = self.b.k(0);
                let mut out = Vec::new();
                for i in 0..4usize {
                    if mask >> i & 1 == 0 {
                        continue;
                    }
                    let (f, op) = if i < 3 { (rgb, *cop) } else { (alpha, *aop) };
                    let sel = |s: &mut Self, k: u8, comp: bool| {
                        let x = match k {
                            0 => zero,
                            1 => v[1][i].unwrap(),
                            2 => v[2][i].unwrap(),
                            3 => v[1][3].unwrap(),
                            4 => v[2][3].unwrap(),
                            // Alpha saturé : min(alpha 1, 1 - alpha 2).
                            5 => {
                                let n = s.b.fsub(one, v[2][3].unwrap());
                                s.fmin(v[1][3].unwrap(), n, false)
                            }
                            10 => v[0][i].unwrap_or(zero),
                            11 => v[0][3].unwrap_or(zero),
                            _ => zero,
                        };
                        if comp { s.b.fsub(one, x) } else { x }
                    };
                    let (a, b) = (sel(self, f.0, f.1), sel(self, f.2, f.3));
                    let (x, y) = (self.b.fmul(a, v[1][i].unwrap()), self.b.fmul(b, v[2][i].unwrap()));
                    let r = match op {
                        0 => self.b.fadd(x, y),
                        1 => self.b.fsub(x, y),
                        2 => self.fmin(x, y, false),
                        _ => self.fmin(x, y, true),
                    };
                    let r = self.to_u8(r);
                    out.push((i as u32, r));
                }
                self.write(d, &out, &m);
            }
            U::Test { p, op, cmp, a, b, sub, comp, int } => {
                let (x, y, ty) = self.test_vals(*op, a, b, *sub, *comp as usize, *int);
                let c = self.cmp(*cmp, x, y, ty);
                let off = offset_of!(Ctx, pred) + 16 * *p as usize;
                let c = match m[0] {
                    Some(k) => {
                        let old = self.b.ld(off);
                        self.b.sel(k, c, old)
                    }
                    None => c,
                };
                self.b.st(off, c);
            }
            U::TestMask { d, op, cmp, a, b, sub, n, int } => {
                let one = match d.ty {
                    Ty::F32 | Ty::F16 | Ty::C10 => 1.0f32.to_bits(),
                    Ty::U8 | Ty::O8 => 255,
                    Ty::S8 => 127,
                    Ty::U16 => 0xFFFF,
                    Ty::S16 => 0x7FFF,
                    Ty::U32 => u32::MAX,
                    Ty::S32 => 0x7FFF_FFFF,
                };
                let mut out = Vec::new();
                for i in 0..*n as usize {
                    let (x, y, ty) = self.test_vals(*op, a, b, *sub, i, *int);
                    let c = self.cmp(*cmp, x, y, ty);
                    let (k, z) = (self.b.k(one), self.b.k(0));
                    out.push((i as u32, self.b.sel(c, k, z)));
                }
                self.write(d, &out, &m);
            }
            U::Sample { d, coord, dim, sampler, lod, extra, fmt } => {
                for i in 0..3 {
                    let v = if i < *dim as usize { self.get(coord, i) } else { self.b.k(0) };
                    self.b.st(O_TMP + 16 * i, v);
                }
                match lod {
                    1 | 2 => {
                        let v = self.get(extra, 0);
                        self.b.st(O_TMP + 16 * 3, v);
                    }
                    3 => {
                        for i in 0..4 {
                            let v = self.get(extra, i);
                            self.b.st(O_TMP + 16 * (3 + i), v);
                        }
                    }
                    _ => {}
                }
                let idx = if sampler.bank == Bank::Sa { sampler.num } else { 0xFFFF };
                self.b.call(0, idx, *lod as u32 | (*dim as u32) << 4 | (*fmt as u32) << 8);
                let v: Vec<(u32, B::V)> = (0..4).map(|i| (i as u32, self.b.ld(O_TMP + 16 * (16 + i)))).collect();
                match fmt {
                    2 | 3 => self.write(d, &v, &m),
                    _ => {
                        // Texel dans son format : composantes de 8 bits.
                        let v: Vec<(u32, B::V)> = v.into_iter().map(|(i, x)| (i, self.to_u8(x))).collect();
                        self.write(d, &v, &m);
                    }
                }
            }
            U::Load { d, base, off, off2, n, pre, size } => {
                let a = self.addr(base, off, *pre);
                let o2 = self.get(off2, 0);
                let a = self.b.iadd(a, o2);
                let all = self.b.k(u32::MAX);
                for k in 0..*n as u32 {
                    let kk = self.b.k(k * *size as u32);
                    let x = self.b.iadd(a, kk);
                    self.b.st(O_TMP, x);
                    self.b.st(O_TMP + 16, m[0].unwrap_or(all));
                    self.b.call(1, *size as u32, 0);
                    let v = self.b.ld(O_TMP + 16 * 16);
                    if *size == 4 {
                        self.store_word(d, k, v, m[0]);
                    } else {
                        let t = Opnd { ty: if *size == 2 { Ty::U16 } else { Ty::U8 }, ..*d };
                        self.put(&t, k, v, m[0]);
                    }
                }
            }
            U::Store { s, base, off, pre, size, .. } => {
                let a = self.addr(base, off, *pre);
                let v = self.get(s, 0);
                let all = self.b.k(u32::MAX);
                self.b.st(O_TMP, a);
                self.b.st(O_TMP + 16, m[0].unwrap_or(all));
                self.b.st(O_TMP + 32, v);
                self.b.call(2, *size as u32, 0);
            }
            U::Imm { d, v } => {
                let x = self.b.k(*v);
                self.write(d, &[(0, x)], &m);
            }
            U::Kill => {
                let all = self.b.k(u32::MAX);
                let old = self.b.ld(offset_of!(Ctx, kill));
                let r = self.b.or(old, m[0].unwrap_or(all));
                self.b.st(offset_of!(Ctx, kill), r);
            }
            U::Depth(s) => {
                let v = self.get(s, 0);
                let off = offset_of!(Ctx, depth);
                let v = match m[0] {
                    Some(k) => {
                        let o = self.b.ld(off);
                        self.b.sel(k, v, o)
                    }
                    None => v,
                };
                self.b.st(off, v);
            }
        }
        let _ = self.masked;
    }
    fn addr(&mut self, base: &Opnd, off: &Opnd, pre: bool) -> B::V {
        let (a, o) = (self.get(base, 0), self.get(off, 0));
        let o = if off.bank == Bank::Imm {
            o
        } else {
            // Moitié haute : limite de l'accès.
            let k = self.b.k(0x1_0000);
            self.b.isub(o, k)
        };
        let a = self.b.iadd(a, o);
        if pre {
            let k = self.b.k(4);
            self.b.iadd(a, k)
        } else {
            a
        }
    }
}

// --- Interpréteur de référence ---

struct Interp<'a>(&'a mut Ctx);
fn ff(f: impl Fn(f32, f32) -> f32, a: W, b: W) -> W {
    std::array::from_fn(|i| f(f32::from_bits(a[i]), f32::from_bits(b[i])).to_bits())
}
fn ii(f: impl Fn(u32, u32) -> u32, a: W, b: W) -> W {
    std::array::from_fn(|i| f(a[i], b[i]))
}
fn mk(c: bool) -> u32 {
    if c { u32::MAX } else { 0 }
}
impl Back for Interp<'_> {
    type V = W;
    fn k(&mut self, v: u32) -> W {
        [v; 4]
    }
    fn ld(&mut self, off: usize) -> W {
        // SAFETY : décalages d'un champ de Ctx.
        unsafe { *((self.0 as *const Ctx as *const u8).add(off) as *const W) }
    }
    fn st(&mut self, off: usize, v: W) {
        unsafe { *((self.0 as *mut Ctx as *mut u8).add(off) as *mut W) = v }
    }
    fn iadd(&mut self, a: W, b: W) -> W {
        ii(u32::wrapping_add, a, b)
    }
    fn isub(&mut self, a: W, b: W) -> W {
        ii(u32::wrapping_sub, a, b)
    }
    fn imul(&mut self, a: W, b: W) -> W {
        ii(u32::wrapping_mul, a, b)
    }
    fn and(&mut self, a: W, b: W) -> W {
        ii(|x, y| x & y, a, b)
    }
    fn or(&mut self, a: W, b: W) -> W {
        ii(|x, y| x | y, a, b)
    }
    fn xor(&mut self, a: W, b: W) -> W {
        ii(|x, y| x ^ y, a, b)
    }
    fn shi(&mut self, k: u8, a: W, n: u32) -> W {
        self.shv(k, a, [n; 4])
    }
    fn shv(&mut self, k: u8, a: W, n: W) -> W {
        ii(
            |x, n| match k {
                0 => x << n,
                1 => x >> n,
                _ => (x as i32 >> n) as u32,
            },
            a,
            n,
        )
    }
    fn fadd(&mut self, a: W, b: W) -> W {
        ff(|x, y| x + y, a, b)
    }
    fn fsub(&mut self, a: W, b: W) -> W {
        ff(|x, y| x - y, a, b)
    }
    fn fmul(&mut self, a: W, b: W) -> W {
        ff(|x, y| x * y, a, b)
    }
    fn fdiv(&mut self, a: W, b: W) -> W {
        ff(|x, y| x / y, a, b)
    }
    fn fsqrt(&mut self, a: W) -> W {
        ff(|x, _| x.sqrt(), a, a)
    }
    fn floor(&mut self, a: W) -> W {
        ff(|x, _| x.floor(), a, a)
    }
    fn nearest(&mut self, a: W) -> W {
        ff(|x, _| x.round_ties_even(), a, a)
    }
    fn fcmp(&mut self, c: Fc, a: W, b: W) -> W {
        std::array::from_fn(|i| {
            let (x, y) = (f32::from_bits(a[i]), f32::from_bits(b[i]));
            mk(match c {
                Fc::Eq => x == y,
                Fc::Ne => x != y,
                Fc::Lt => x < y,
                Fc::Le => x <= y,
                Fc::Uno => x.is_nan() || y.is_nan(),
            })
        })
    }
    fn icmp(&mut self, c: u8, a: W, b: W) -> W {
        ii(
            |x, y| {
                mk(match c {
                    0 => x == y,
                    1 => (x as i32) < y as i32,
                    _ => x < y,
                })
            },
            a,
            b,
        )
    }
    fn sel(&mut self, m: W, a: W, b: W) -> W {
        std::array::from_fn(|i| if m[i] != 0 { a[i] } else { b[i] })
    }
    fn f2i(&mut self, a: W) -> W {
        a.map(|x| f32::from_bits(x) as i32 as u32)
    }
    fn i2f(&mut self, a: W) -> W {
        a.map(|x| (x as i32 as f32).to_bits())
    }
    fn u2f(&mut self, a: W) -> W {
        a.map(|x| (x as f32).to_bits())
    }
    fn perm(&mut self, a: W, p: [usize; 4]) -> W {
        p.map(|i| a[i])
    }
    fn call(&mut self, kind: u32, arg: u32, arg2: u32) {
        unsafe { helper(self.0, kind, arg, arg2) }
    }
}

/// Numéro d'attente d'une étiquette.
pub(crate) fn slot_of(p: &Program) -> BTreeMap<usize, usize> {
    p.labels.iter().enumerate().map(|(i, &l)| (l, i & 63)).collect()
}

pub fn interpret(p: &Program, c: &mut Ctx) {
    let slots = slot_of(p);
    let branches = !p.labels.is_empty();
    let mut pc = 0;
    let mut guard = 0;
    while pc <= p.ops.len() {
        guard += 1;
        if guard > 2_000_000 {
            return;
        }
        if let Some(&s) = slots.get(&pc) {
            for l in 0..4 {
                c.active[l] |= c.wait[s][l];
            }
            c.wait[s] = [0; 4];
        }
        let Some(o) = p.ops.get(pc) else { return };
        if let U::Branch(t) = o.u {
            let mut b = Interp(c);
            let m = Lower { b: &mut b, masked: p.masked, branches }.masks(o.pred)[0].unwrap();
            let s = slots[&t];
            for l in 0..4 {
                c.wait[s][l] |= m[l];
                c.active[l] &= !m[l];
            }
            if t <= pc && c.wait[s] != [0; 4] {
                let n = slots[&(pc + 1)];
                for l in 0..4 {
                    c.wait[n][l] |= c.active[l];
                    c.active[l] = 0;
                }
                pc = t;
                continue;
            }
        } else {
            let mut b = Interp(c);
            Lower { b: &mut b, masked: p.masked, branches }.op(o);
        }
        pc += 1;
    }
}

// --- Traducteur ---

struct Emit<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    sig: SigRef,
}
fn le() -> MemFlagsData {
    MemFlagsData::new().with_notrap().with_endianness(Endianness::Little)
}
impl Emit<'_> {
    fn f(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32X4, MemFlagsData::new().with_endianness(Endianness::Little), v)
    }
    fn i(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32X4, MemFlagsData::new().with_endianness(Endianness::Little), v)
    }
}
impl Back for Emit<'_> {
    type V = Value;
    fn k(&mut self, v: u32) -> Value {
        let b: Vec<u8> = (0..4).flat_map(|_| v.to_le_bytes()).collect();
        let c = self.b.func.dfg.constants.insert(ConstantData::from(&b[..]));
        self.b.ins().vconst(I32X4, c)
    }
    fn ld(&mut self, off: usize) -> Value {
        let c = self.ctx;
        self.b.ins().load(I32X4, le(), c, off as i32)
    }
    fn st(&mut self, off: usize, v: Value) {
        let c = self.ctx;
        self.b.ins().store(le(), v, c, off as i32);
    }
    fn iadd(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().iadd(a, b)
    }
    fn isub(&mut self, a: Value, b: Value) -> Value {
        self.b.ins().isub(a, b)
    }
    fn imul(&mut self, a: Value, b: Value) -> Value {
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
    fn shi(&mut self, k: u8, a: Value, n: u32) -> Value {
        if n == 0 {
            return a;
        }
        match k {
            0 => self.b.ins().ishl_imm_u(a, n as i64),
            1 => self.b.ins().ushr_imm_u(a, n as i64),
            _ => self.b.ins().sshr_imm_u(a, n as i64),
        }
    }
    fn shv(&mut self, k: u8, a: Value, n: Value) -> Value {
        let mut r = a;
        for l in 0..4u8 {
            let (x, s) = (self.b.ins().extractlane(a, l), self.b.ins().extractlane(n, l));
            let y = match k {
                0 => self.b.ins().ishl(x, s),
                1 => self.b.ins().ushr(x, s),
                _ => self.b.ins().sshr(x, s),
            };
            r = self.b.ins().insertlane(r, y, l);
        }
        r
    }
    fn fadd(&mut self, a: Value, b: Value) -> Value {
        let (a, b) = (self.f(a), self.f(b));
        let r = self.b.ins().fadd(a, b);
        self.i(r)
    }
    fn fsub(&mut self, a: Value, b: Value) -> Value {
        let (a, b) = (self.f(a), self.f(b));
        let r = self.b.ins().fsub(a, b);
        self.i(r)
    }
    fn fmul(&mut self, a: Value, b: Value) -> Value {
        let (a, b) = (self.f(a), self.f(b));
        let r = self.b.ins().fmul(a, b);
        self.i(r)
    }
    fn fdiv(&mut self, a: Value, b: Value) -> Value {
        let (a, b) = (self.f(a), self.f(b));
        let r = self.b.ins().fdiv(a, b);
        self.i(r)
    }
    fn fsqrt(&mut self, a: Value) -> Value {
        let a = self.f(a);
        let r = self.b.ins().sqrt(a);
        self.i(r)
    }
    fn floor(&mut self, a: Value) -> Value {
        let a = self.f(a);
        let r = self.b.ins().floor(a);
        self.i(r)
    }
    fn nearest(&mut self, a: Value) -> Value {
        let a = self.f(a);
        let r = self.b.ins().nearest(a);
        self.i(r)
    }
    fn fcmp(&mut self, c: Fc, a: Value, b: Value) -> Value {
        let (a, b) = (self.f(a), self.f(b));
        let cc = match c {
            Fc::Eq => FloatCC::Equal,
            Fc::Ne => FloatCC::NotEqual,
            Fc::Lt => FloatCC::LessThan,
            Fc::Le => FloatCC::LessThanOrEqual,
            Fc::Uno => FloatCC::Unordered,
        };
        self.b.ins().fcmp(cc, a, b)
    }
    fn icmp(&mut self, c: u8, a: Value, b: Value) -> Value {
        let cc = match c {
            0 => IntCC::Equal,
            1 => IntCC::SignedLessThan,
            _ => IntCC::UnsignedLessThan,
        };
        self.b.ins().icmp(cc, a, b)
    }
    fn sel(&mut self, m: Value, a: Value, b: Value) -> Value {
        self.b.ins().bitselect(m, a, b)
    }
    fn f2i(&mut self, a: Value) -> Value {
        let a = self.f(a);
        self.b.ins().fcvt_to_sint_sat(I32X4, a)
    }
    fn i2f(&mut self, a: Value) -> Value {
        let r = self.b.ins().fcvt_from_sint(F32X4, a);
        self.i(r)
    }
    fn u2f(&mut self, a: Value) -> Value {
        let r = self.b.ins().fcvt_from_uint(F32X4, a);
        self.i(r)
    }
    fn perm(&mut self, a: Value, p: [usize; 4]) -> Value {
        let m: Vec<u8> = p.iter().flat_map(|&l| (0..4).map(move |k| (4 * l + k) as u8)).collect();
        let x = self.b.ins().bitcast(I8X16, MemFlagsData::new().with_endianness(Endianness::Little), a);
        let imm = self.b.func.dfg.immediates.push(ConstantData::from(&m[..]));
        let r = self.b.ins().shuffle(x, x, imm);
        self.i(r)
    }
    fn call(&mut self, kind: u32, arg: u32, arg2: u32) {
        let c = self.ctx;
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), c, offset_of!(Ctx, helpers) as i32);
        let (k, a, b) = (self.b.ins().iconst(I32, kind as i64), self.b.ins().iconst(I32, arg as i64), self.b.ins().iconst(I32, arg2 as i64));
        self.b.ins().call_indirect(self.sig, p, &[c, k, a, b]);
    }
}

/// Fonction (contexte) qui exécute le programme sur quatre voies.
pub fn translate(p: &Program, isa: &dyn TargetIsa) -> Function {
    let cc = isa.default_call_conv();
    let mut sig = Signature::new(cc);
    sig.params.push(AbiParam::new(I64));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let mut hs = Signature::new(cc);
    for t in [I64, I32, I32, I32] {
        hs.params.push(AbiParam::new(t));
    }
    let hs = b.import_signature(hs);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let slots = slot_of(p);
    let blocks: BTreeMap<usize, Block> = p.labels.iter().map(|&l| (l, b.create_block())).collect();
    let mut e = Emit { b, ctx, sig: hs };
    let branches = !p.labels.is_empty();
    let o_active = offset_of!(Ctx, active);
    let o_wait = |s: usize| offset_of!(Ctx, wait) + 16 * s;
    for pc in 0..=p.ops.len() {
        if let Some(&blk) = blocks.get(&pc) {
            e.b.ins().jump(blk, &[]);
            e.b.switch_to_block(blk);
            let s = slots[&pc];
            let (a, w) = (e.ld(o_active), e.ld(o_wait(s)));
            let r = e.or(a, w);
            e.st(o_active, r);
            let z = e.k(0);
            e.st(o_wait(s), z);
        }
        let Some(o) = p.ops.get(pc) else { break };
        if let U::Branch(t) = o.u {
            let m = Lower { b: &mut e, masked: p.masked, branches }.masks(o.pred)[0].unwrap();
            let s = slots[&t];
            let w = e.ld(o_wait(s));
            let w = e.or(w, m);
            e.st(o_wait(s), w);
            let a = e.ld(o_active);
            let a = e.b.ins().band_not(a, m);
            e.st(o_active, a);
            if t <= pc {
                let any = e.b.ins().vany_true(w);
                let (go, next) = (e.b.create_block(), e.b.create_block());
                e.b.ins().brif(any, go, &[], next, &[]);
                e.b.switch_to_block(go);
                let n = slots[&(pc + 1)];
                let x = e.ld(o_wait(n));
                let a = e.ld(o_active);
                let x = e.or(x, a);
                e.st(o_wait(n), x);
                let z = e.k(0);
                e.st(o_active, z);
                e.b.ins().jump(blocks[&t], &[]);
                e.b.switch_to_block(next);
            } else if let Some((&l, &blk)) = blocks.range(pc + 1..).next() {
                // Plus aucune voie : droit à la prochaine étiquette.
                if l > pc + 1 {
                    let any = e.b.ins().vany_true(a);
                    let go = e.b.create_block();
                    e.b.ins().brif(any, go, &[], blk, &[]);
                    e.b.switch_to_block(go);
                }
            }
        } else {
            Lower { b: &mut e, masked: p.masked, branches }.op(o);
        }
    }
    e.b.ins().return_(&[]);
    let Emit { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

pub type RunFn = unsafe extern "C" fn(*mut Ctx);

/// État de départ d'un groupe.
pub fn reset(c: &mut Ctx) {
    c.active = [u32::MAX; 4];
    c.kill = [0; 4];
    c.pred = [[0; 4]; 4];
    c.idx = [[0; 4]; 4];
}
