//! Recompilateur IA-32 : une région (blocs reliés par des sauts directs, `MAX_INSNS` instructions au plus)
//! devient une fonction en code machine de l'appareil.
//!
//! - Les huit registres et les drapeaux paresseux vivent en SSA dans toute la région ; ils sont écrits dans
//!   l'état à chaque sortie (faute comprise : état exact, sauf les drapeaux morts) et autour des routines.
//! - Accès mémoire directs par la table de pages ; chemin lent hors de la ligne droite.
//! - x87 : quand les exceptions sont masquées, ce qui tient exactement dans un double est calculé en double
//!   (même résultat que le registre de 80 bits en précision 53 ou 24 bits, garanti par des tests ; sinon
//!   sortie `EXIT_SLOW` : l'instruction est refaite par la routine exacte). Le sommet de pile est connu à la
//!   traduction. Non tenus sur cette voie : PE et C1 (arrondi).
//! - SSE : opérations vectorielles directes quand MXCSR est à sa valeur ordinaire (non tenus alors : bits
//!   d'exception de MXCSR) ; sinon routine exacte.
//! - Instructions rares : routine partagée avec l'interpréteur, opérandes décodés à la traduction.
//! - Les régions s'enchaînent par appel terminal à travers une table indexée par l'adresse.
use std::collections::{BTreeMap, HashMap, HashSet};

use cranelift_codegen::ir::condcodes::{CondCode, FloatCC, IntCC};
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::ir::types::{F32, F32X4, F64, I16, I16X8, I32, I32X4, I64, I64X2, I8, I8X16};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use super::decode::{ends_block, Insn, SEG_NONE};
use super::offsets as o;
use super::*;

pub const MAX_INSNS: usize = 160;

/// (cpu, adresse, taille) → valeur | (faute << 32).
pub const H_LOAD: usize = 0;
/// (cpu, adresse, valeur, taille) → code de sortie (0 : fait).
pub const H_STORE: usize = 1;
/// (cpu, adresse) → valeur de 64 bits dans `tmp` ; code de sortie.
pub const H_LOAD64: usize = 2;
pub const H_STORE64: usize = 3;
/// (cpu, adresse, aligné) → valeur dans `tmp`.
pub const H_LOAD128: usize = 4;
/// (cpu, adresse, aligné), valeur dans `tmp`.
pub const H_STORE128: usize = 5;
/// (cpu, instruction rangée, immédiats, adresse) → code de sortie.
pub const H_EXEC: usize = 6;
/// (cpu, registre physique) → 1 si sa valeur est maintenant dans la forme double.
pub const H_TODBL: usize = 7;
/// (cpu) : formes doubles reportées dans la forme étendue.
pub const H_MATERIALIZE: usize = 8;
/// (cpu, opération << 8 | taille, a, compte | CF << 8) → résultat | drapeaux << 32.
pub const H_SHIFT: usize = 9;
/// (cpu, opération, a, b) → MMX.
pub const H_MMX: usize = 10;
/// (cpu, genre, valeur) → RCPSS / RSQRTSS / CVT*.
pub const H_SSE1: usize = 11;
/// (cpu, taille << 4 | gauche, a, b | compte << 32) → SHLD/SHRD.
pub const H_SHIFT2: usize = 12;

/// Variante d'une région : ce que sa traduction suppose de la FPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default, PartialOrd, Ord)]
pub struct Mode {
    /// x87 tout par routines exactes (exceptions non masquées, ou hypothèses souvent fausses).
    pub fslow: bool,
    pub top: u8,
    /// Arrondi et précision (bits 8-11 du mot de contrôle).
    pub ctl: u8,
    /// SSE par routines exactes.
    pub sslow: bool,
    /// Une seule instruction, sans enchaînement.
    pub single: bool,
}

impl Mode {
    pub fn of(c: &Cpu) -> Mode {
        Mode { fslow: c.fcw & 0x3F != 0x3F, top: c.ftop as u8, ctl: (c.fcw >> 8 & 15) as u8, sslow: c.mxcsr & 0xFFC0 != 0x1F80, single: false }
    }
    pub fn key(self) -> u32 {
        self.fslow as u32 | (self.top as u32) << 1 | (self.ctl as u32) << 4 | (self.sslow as u32) << 8 | (self.single as u32) << 9
    }
}

pub struct Built {
    pub func: Function,
    pub insns: usize,
    /// Étendues d'adresses lues (début, longueur).
    pub ranges: Vec<(u32, u32)>,
    /// La région dépend de l'état x87 (sommet, contrôle) ou de MXCSR.
    pub x87: bool,
    pub sse: bool,
}

/// Ce qui identifie une région, sans la traduire (voir `Built`), et les adresses où elle mène.
pub struct Shape {
    pub ranges: Vec<(u32, u32)>,
    pub insns: usize,
    pub x87: bool,
    pub sse: bool,
    pub exits: Vec<u32>,
}

pub fn shape(fetch: &mut dyn FnMut(u32) -> R<Insn>, start: u32) -> Option<Shape> {
    let bbs = discover(fetch, start, MAX_INSNS);
    if bbs.is_empty() {
        return None;
    }
    let all = || bbs.iter().flat_map(|b| &b.insns);
    let mut exits: Vec<u32> = Vec::new();
    for b in &bbs {
        exits.extend(&b.succ);
        let Some((pc, i)) = b.insns.last() else { continue };
        if b.succ.is_empty() {
            match i.op {
                0xE8 => exits.extend([target(i, *pc), b.next]),
                // RET, IRET, JMP indirect.
                0xC2 | 0xC3 | 0xCA | 0xCB | 0xCF => {}
                0xFF if matches!(i.reg(), 4 | 5) => {}
                _ => exits.push(b.next),
            }
        }
    }
    exits.retain(|t| !bbs.iter().any(|b| b.start == *t));
    exits.sort_unstable();
    exits.dedup();
    Some(Shape { ranges: ranges(&bbs), insns: all().count(), x87: all().any(|(_, i)| is_x87(i) || is_mmx(i)), sse: all().any(|(_, i)| is_sse(i)), exits })
}

fn ranges(bbs: &[Bb]) -> Vec<(u32, u32)> {
    let one = |b: &Bb| {
        let (s, (l, i)) = (b.insns.first()?.0, b.insns.last()?);
        Some((s, l.wrapping_add(i.len as u32).wrapping_sub(s)))
    };
    bbs.iter().filter_map(one).collect()
}

pub fn block_sig() -> Signature {
    let mut s = Signature::new(CallConv::Tail);
    s.params.push(AbiParam::new(I64));
    s.returns.push(AbiParam::new(I32));
    s
}

/// Point d'entrée depuis le runtime : (cpu, fonction) → code de sortie.
pub fn build_entry(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let e = b.create_block();
    b.append_block_params_for_function_params(e);
    b.switch_to_block(e);
    let (ctx, f) = (b.block_params(e)[0], b.block_params(e)[1]);
    let ts = b.import_signature(block_sig());
    let c = b.ins().call_indirect(ts, f, &[ctx]);
    let r = b.inst_results(c)[0];
    b.ins().return_(&[r]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

// ---------------------------------------------------------------------------------------------------
// Analyse des instructions

/// Registres touchés (lus ou écrits) et écrits ; large par prudence.
fn reg_effects(i: &Insn) -> (u8, u8) {
    let m = |r: usize| 1u8 << r;
    let m8 = |r: usize| 1u8 << (r & 3);
    let mut u = 0u8;
    if i.has_modrm && i.is_mem() || i.op == 0x8D {
        if i.base < 8 {
            u |= m(i.base as usize);
        }
        if i.index < 8 {
            u |= m(i.index as usize);
        }
    }
    let byte = i.op & 1 == 0;
    let (g, e) = if byte { (m8(i.reg()), m8(i.rm())) } else { (m(i.reg()), m(i.rm())) };
    let em = if i.is_mem() { 0 } else { e };
    let acc = m(EAX);
    let r = (i.op & 7) as usize;
    let (x, w) = match i.op {
        0x00..=0x3F if i.op & 7 < 6 => match i.op & 7 {
            0 | 1 => (g | em, em),
            2 | 3 => (g | em, g),
            _ => (acc, acc),
        },
        0x40..=0x4F => (m(r), m(r)),
        0x50..=0x57 => (m(r) | m(ESP), m(ESP)),
        0x58..=0x5F => (m(r) | m(ESP), m(r) | m(ESP)),
        0x68 | 0x6A => (m(ESP), m(ESP)),
        0x69 | 0x6B | 0x1AF => (m(i.reg()) | if i.is_mem() { 0 } else { m(i.rm()) }, m(i.reg())),
        0x70..=0x7F | 0x180..=0x18F | 0xE9 | 0xEB => (0, 0),
        0x80..=0x83 => (em, em),
        0x84 | 0x85 => (g | em, 0),
        0x86 | 0x87 => (g | em, g | em),
        0x88 | 0x89 => (g | em, em),
        0x8A | 0x8B => (g | em, g),
        0x8D => (m(i.reg()), m(i.reg())),
        0x8F => (m(ESP) | if i.is_mem() { 0 } else { m(i.rm()) }, m(ESP) | if i.is_mem() { 0 } else { m(i.rm()) }),
        0x90 if i.rep == 0 || true && r == 0 => (0, 0),
        0x91..=0x97 => (acc | m(r), acc | m(r)),
        0x98 => (acc, acc),
        0x99 => (acc | m(EDX), m(EDX)),
        0x9E | 0x9F => (acc, acc),
        0xA0..=0xA3 => (acc, acc),
        0xA4 | 0xA5 | 0xAA..=0xAD if i.rep == 0 && !i.a16 => (acc | m(ESI) | m(EDI), acc | m(ESI) | m(EDI)),
        0xA8 | 0xA9 => (acc, 0),
        0xB0..=0xB7 => (m8(r), m8(r)),
        0xB8..=0xBF => (m(r), m(r)),
        0xC0 | 0xC1 | 0xD0 | 0xD1 => (em, em),
        0xD2 | 0xD3 => (em | m(ECX), em),
        0xC2 | 0xC3 => (m(ESP), m(ESP)),
        0xC6 | 0xC7 => (em, em),
        0xC9 => (m(ESP) | m(EBP), m(ESP) | m(EBP)),
        0xD7 => (acc | m(EBX), acc),
        0xE0..=0xE3 => (m(ECX), m(ECX)),
        0xE8 => (m(ESP), m(ESP)),
        0xF5 | 0xF8 | 0xF9 | 0xFA..=0xFD | 0xD6 => (acc, acc),
        0xF6 | 0xF7 => match i.reg() {
            0 | 1 => (em, 0),
            2 | 3 => (em, em),
            _ => (em | acc | m(EDX), acc | m(EDX)),
        },
        0xFE | 0xFF => match i.reg() {
            0 | 1 => (em, em),
            2 => (em | m(ESP), m(ESP)),
            4 => (em, 0),
            6 => (em | m(ESP), m(ESP)),
            _ => (0xFF, 0xFF),
        },
        0x140..=0x14F => (m(i.reg()) | if i.is_mem() { 0 } else { m(i.rm()) }, m(i.reg())),
        0x190..=0x19F => (if i.is_mem() { 0 } else { m8(i.rm()) }, if i.is_mem() { 0 } else { m8(i.rm()) }),
        0x1A3 | 0x1AB | 0x1B3 | 0x1BB | 0x1BA => {
            let em = if i.is_mem() { 0 } else { m(i.rm()) };
            (m(i.reg()) | em, em)
        }
        0x1A4 | 0x1A5 | 0x1AC | 0x1AD => {
            let em = if i.is_mem() { 0 } else { m(i.rm()) };
            (m(i.reg()) | em | m(ECX), em)
        }
        0x1B0 | 0x1B1 => (g | em | acc, em | acc),
        0x1B6 | 0x1BE => (m(i.reg()) | if i.is_mem() { 0 } else { m8(i.rm()) }, m(i.reg())),
        0x1B7 | 0x1BF => (m(i.reg()) | if i.is_mem() { 0 } else { m(i.rm()) }, m(i.reg())),
        0x1BC | 0x1BD => (m(i.reg()) | if i.is_mem() { 0 } else { m(i.rm()) }, m(i.reg())),
        0x1C0 | 0x1C1 => (g | em, g | em),
        0x1C8..=0x1CF => (m(r), m(r)),
        0xD8..=0xDF => (if i.modrm == 0xE0 && i.op == 0xDF { acc } else { 0 }, if i.modrm == 0xE0 && i.op == 0xDF { acc } else { 0 }),
        0x12A | 0x16E | 0x1C4 if !i.is_mem() => (m(i.rm()), 0),
        0x17E if !i.is_mem() => (m(i.rm()), m(i.rm())),
        0x12C | 0x12D if i.rep == 0xF3 => (m(i.reg()), m(i.reg())),
        0x150 | 0x1D7 | 0x1C5 => (m(i.reg()), m(i.reg())),
        0x1F7 => (m(EDI), 0),
        _ if simd::is_simd(i.op) => (0, 0),
        _ => (0xFF, 0xFF),
    };
    (u | x | w, w)
}

/// Drapeaux lus par une condition.
fn cc_uses(cc: u32) -> u32 {
    match cc >> 1 {
        0 => OF,
        1 => CF,
        2 => ZF,
        3 => CF | ZF,
        4 => SF,
        5 => PF,
        6 => SF | OF,
        _ => SF | OF | ZF,
    }
}

/// (drapeaux lus, drapeaux sûrement écrits).
fn flag_effects(i: &Insn) -> (u32, u32) {
    let cc = i.op as u32 & 15;
    match i.op {
        0x00..=0x3F if i.op & 7 < 6 => match i.op >> 3 {
            2 | 3 => (CF, ARITH),
            _ => (0, ARITH),
        },
        0x80..=0x83 => match i.reg() {
            2 | 3 => (CF, ARITH),
            _ => (0, ARITH),
        },
        0x40..=0x4F => (0, ARITH & !CF),
        0xFE | 0xFF if i.reg() < 2 => (0, ARITH & !CF),
        0xFF if matches!(i.reg(), 2 | 4 | 6) => (0, 0),
        0x84 | 0x85 | 0xA8 | 0xA9 | 0x69 | 0x6B | 0x1AF | 0x1BC | 0x1BD | 0x1B0 | 0x1B1 | 0x1C0 | 0x1C1 => (0, ARITH),
        0xF6 | 0xF7 => match i.reg() {
            0 | 1 | 3 | 4 | 5 => (0, ARITH),
            _ => (0, 0),
        },
        0x70..=0x7F | 0x180..=0x18F | 0x140..=0x14F | 0x190..=0x19F => (cc_uses(cc), 0),
        0xC0 | 0xC1 | 0xD0 | 0xD1 => {
            let n = if i.op < 0xD0 { i.imm & 31 } else { 1 };
            if n == 0 {
                (0, 0)
            } else {
                match i.reg() {
                    0 | 1 => (0, CF | OF),
                    2 | 3 => (CF, CF | OF),
                    _ => (0, ARITH),
                }
            }
        }
        0xD2 | 0xD3 => (if matches!(i.reg(), 2 | 3) { CF } else { 0 }, 0),
        0x1A4 | 0x1AC if i.imm & 31 != 0 => (0, ARITH),
        0x1A4 | 0x1AC => (0, 0),
        0x1A5 | 0x1AD => (0, 0),
        0x1A3 | 0x1AB | 0x1B3 | 0x1BB | 0x1BA => (0, CF),
        0xF8 | 0xF9 => (0, CF),
        0xF5 | 0xD6 => (CF, 0),
        0x9E => (0, ARITH & !OF),
        0x9F => (ARITH, 0),
        0xE0 | 0xE1 => (ZF, 0),
        0x12E | 0x12F => (0, ARITH),
        0xDB | 0xDF if !i.is_mem() && matches!(i.reg(), 5 | 6) => (0, ARITH),
        0xDA | 0xDB if !i.is_mem() && i.reg() < 4 => (ARITH, 0),
        0xD8..=0xDF => (0, 0),
        0x50..=0x5F | 0x68 | 0x6A | 0x86..=0x8D | 0x8F | 0x90..=0x99 | 0xA0..=0xA5 | 0xAA..=0xAD | 0xB0..=0xBF | 0xC2 | 0xC3 | 0xC6 | 0xC7 | 0xC9 | 0xD7 | 0xE2 | 0xE3 | 0xE8 | 0xE9 | 0xEB | 0xFA..=0xFD | 0x1B6 | 0x1B7 | 0x1BE | 0x1BF | 0x1C8..=0x1CF => (0, 0),
        op if simd::is_simd(op) => (0, 0),
        _ => (ARITH, 0),
    }
}

pub fn is_x87(i: &Insn) -> bool {
    matches!(i.op, 0xD8..=0xDF | 0x9B)
}
fn is_mmx(i: &Insn) -> bool {
    match i.op {
        0x160..=0x177 | 0x17E | 0x17F | 0x1C4 | 0x1C5 | 0x1D0..=0x1FF => true,
        0x12A | 0x12C | 0x12D => i.rep != 0xF3,
        _ => false,
    }
}
fn is_sse(i: &Insn) -> bool {
    simd::is_simd(i.op) && !is_mmx(i)
}

struct Bb {
    start: u32,
    insns: Vec<(u32, Insn)>,
    /// Adresse qui suit (si le bloc ne finit pas par un saut).
    next: u32,
    succ: Vec<u32>,
    live_out: u32,
    dirty_in: u8,
    fl_in: bool,
    block: Block,
    top: Option<u8>,
}

/// Cible d'un saut direct.
fn target(i: &Insn, pc: u32) -> u32 {
    let t = pc.wrapping_add(i.len as u32).wrapping_add(i.imm);
    if i.o16 {
        t & 0xFFFF
    } else {
        t
    }
}

/// Découpe la région à partir de `start`.
fn discover(fetch: &mut dyn FnMut(u32) -> R<Insn>, start: u32, limit: usize) -> Vec<Bb> {
    let mut code: BTreeMap<u32, Insn> = BTreeMap::new();
    let mut work = vec![start];
    let mut leaders = vec![start];
    let mut at = 0;
    while at < work.len() {
        let mut pc = work[at];
        at += 1;
        loop {
            if code.contains_key(&pc) {
                break;
            }
            if code.len() >= limit {
                break;
            }
            let Ok(i) = fetch(pc) else { break };
            code.insert(pc, i);
            let next = pc.wrapping_add(i.len as u32);
            match i.op {
                0x70..=0x7F | 0x180..=0x18F | 0xE0..=0xE3 => {
                    let t = target(&i, pc);
                    for a in [next, t] {
                        if !leaders.contains(&a) {
                            leaders.push(a);
                        }
                        work.push(a);
                    }
                    break;
                }
                0xE9 | 0xEB => {
                    let t = target(&i, pc);
                    if !leaders.contains(&t) {
                        leaders.push(t);
                    }
                    work.push(t);
                    break;
                }
                _ if ends_block(&i) || ends_region(&i) => break,
                _ => {}
            }
            pc = next;
        }
    }
    let mut out = Vec::new();
    for &l in &leaders {
        if !code.contains_key(&l) {
            continue;
        }
        let mut bb = Bb { start: l, insns: Vec::new(), next: l, succ: Vec::new(), live_out: 0, dirty_in: 0, fl_in: false, block: Block::from_u32(0), top: None };
        let mut pc = l;
        loop {
            let Some(i) = code.get(&pc) else { break };
            if pc != l && leaders.contains(&pc) {
                break;
            }
            bb.insns.push((pc, *i));
            let next = pc.wrapping_add(i.len as u32);
            bb.next = next;
            match i.op {
                0x70..=0x7F | 0x180..=0x18F | 0xE0..=0xE3 => {
                    bb.succ = vec![next, target(i, pc)];
                    break;
                }
                0xE9 | 0xEB => {
                    bb.succ = vec![target(i, pc)];
                    break;
                }
                _ if ends_block(i) || ends_region(i) => break,
                _ => {}
            }
            pc = next;
            if !code.contains_key(&pc) || leaders.contains(&pc) {
                bb.succ = vec![pc];
                break;
            }
        }
        out.push(bb);
    }
    out
}

/// Instructions après lesquelles la région sort toujours (état de la FPU ou du système changé).
fn ends_region(i: &Insn) -> bool {
    match i.op {
        // FLDCW, FLDENV, FRSTOR, FNSTENV, FNSAVE, FNINIT, FPTAN, FSINCOS, FXTRACT
        0xD9 => {
            if i.is_mem() {
                matches!(i.reg(), 4..=6)
            } else {
                matches!(i.modrm, 0xF2 | 0xFB | 0xF4)
            }
        }
        0xDD if i.is_mem() => matches!(i.reg(), 4 | 6),
        0xDB => i.modrm == 0xE3,
        0x1AE => i.is_mem() && i.reg() <= 2,
        0x1AA | 0x100 | 0x101 | 0x106 | 0x120..=0x123 | 0x130 | 0x9D | 0x62 | 0xCE => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------------
// Émission

/// Drapeaux courants dans un bloc.
#[derive(Clone, Copy)]
enum Fl {
    /// Dans les variables.
    Var,
    /// Opérandes étendus par des zéros.
    Add(Value, Value, Value, u32),
    Sub(Value, Value, Value, u32),
    /// Résultat étendu par des zéros.
    Logic(Value, u32),
    Pair(Value, Value),
    /// Comparaison de flottants (UCOMISS, FCOMI).
    Fcmp(Value, Value),
}

#[derive(Clone, Copy, PartialEq)]
enum Tag {
    Unknown,
    Full,
    Empty,
}

#[derive(Clone, Copy)]
struct Fv {
    v: Value,
    dirty: bool,
    /// Tient exactement en simple précision.
    is24: bool,
}

/// État x87 connu dans un bloc.
#[derive(Clone)]
struct Fp {
    on: bool,
    top: u8,
    top_dirty: bool,
    tag: [Tag; 8],
    set: u8,
    clear: u8,
    c: [Option<Fv>; 8],
    /// Registres pleins et sous forme double au début (valeur lue une fois).
    ready: Option<Value>,
}

struct E<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    rd: Value,
    wr: Value,
    v: [Variable; 8],
    vres: Variable,
    vaux: Variable,
    vbud: Variable,
    used: u8,
    dirty: u8,
    fl_dirty: bool,
    fl: Fl,
    /// Drapeaux vivants après l'instruction en cours, et avant.
    live: u32,
    live_before: u32,
    count: u32,
    pc: u32,
    next: u32,
    mode: Mode,
    f: Fp,
    /// XMM : valeur (I32X4) et changée.
    x: [Option<(Value, bool)>; 8],
    /// MMX.
    m: [Option<(Value, bool)>; 8],
    mmx_on: bool,
    sig: HashMap<usize, SigRef>,
    cc: CallConv,
    tail: SigRef,
    done: bool,
    end: bool,
    /// Accès mémoire lents par appel d'une routine (instruction seule, ou adresse souvent hors de la
    /// mémoire directe) ; sinon sortie `EXIT_MEM` (pas d'appel : meilleure allocation des registres).
    calls: bool,
}

const FL: MemFlagsData = MemFlagsData::trusted();

pub fn build(isa: &dyn TargetIsa, fetch: &mut dyn FnMut(u32) -> R<Insn>, start: u32, mode: Mode, sites: &HashSet<u32>, all_calls: bool) -> Option<Built> {
    let limit = if mode.single { 1 } else { MAX_INSNS };
    let mut bbs = discover(fetch, start, limit);
    if bbs.is_empty() {
        return None;
    }
    let n_insns: usize = bbs.iter().map(|b| b.insns.len()).sum();
    let mut used = 0u8;
    let (mut x87, mut sse, mut flags_touched) = (false, false, false);
    for bb in &bbs {
        for (_, i) in &bb.insns {
            used |= reg_effects(i).0;
            x87 |= is_x87(i) || (is_mmx(i));
            sse |= is_sse(i);
            let (u, d) = flag_effects(i);
            flags_touched |= u | d != 0;
        }
    }
    let _ = flags_touched;
    // Vie des drapeaux, à rebours ; registres changés, en avant.
    let index: HashMap<u32, usize> = bbs.iter().enumerate().map(|(k, b)| (b.start, k)).collect();
    let mut live_in = vec![0u32; bbs.len()];
    loop {
        let mut changed = false;
        for k in (0..bbs.len()).rev() {
            let mut live = if bbs[k].succ.is_empty() { ARITH } else { 0 };
            for s in &bbs[k].succ {
                live |= index.get(s).map_or(ARITH, |&j| live_in[j]);
            }
            bbs[k].live_out = live;
            for (_, i) in bbs[k].insns.iter().rev() {
                let (u, d) = flag_effects(i);
                live = live & !d | u;
            }
            if live != live_in[k] {
                live_in[k] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    loop {
        let mut changed = false;
        for k in 0..bbs.len() {
            let mut w = bbs[k].dirty_in;
            let mut f = bbs[k].fl_in;
            for (_, i) in &bbs[k].insns {
                w |= reg_effects(i).1;
                let (_, d) = flag_effects(i);
                f |= d != 0 || may_write_flags(i);
            }
            for s in bbs[k].succ.clone() {
                if let Some(&j) = index.get(&s) {
                    if bbs[j].dirty_in | w != bbs[j].dirty_in || (f && !bbs[j].fl_in) {
                        bbs[j].dirty_in |= w;
                        bbs[j].fl_in |= f;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let cc = isa.default_call_conv();
    let mut func = Function::with_name_signature(UserFuncName::default(), block_sig());
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let ctx = b.block_params(entry)[0];
    // Pointeurs des tables : fixes pendant la vie de la machine.
    let ro = MemFlagsData::trusted();
    let rd = b.ins().load(I64, ro, ctx, o::RD);
    let wr = b.ins().load(I64, ro, ctx, o::WR);
    let v: [Variable; 8] = std::array::from_fn(|_| b.declare_var(I32));
    let (vres, vaux, vbud) = (b.declare_var(I32), b.declare_var(I32), b.declare_var(I32));
    let tail = b.import_signature(block_sig());
    let f0 = Fp { on: false, top: mode.top, top_dirty: false, tag: [Tag::Unknown; 8], set: 0, clear: 0, c: [None; 8], ready: None };
    let mut e = E {
        b,
        ctx,
        rd,
        wr,
        v,
        vres,
        vaux,
        vbud,
        used,
        dirty: 0,
        fl_dirty: false,
        fl: Fl::Var,
        live: ARITH,
        live_before: ARITH,
        count: 0,
        pc: start,
        next: start,
        mode,
        f: f0.clone(),
        x: [None; 8],
        m: [None; 8],
        mmx_on: false,
        sig: HashMap::new(),
        cc,
        tail,
        done: false,
        end: false,
        calls: mode.single,
    };
    // Hypothèses de la variante.
    if x87 {
        let cw = e.ld32(o::FCW);
        let bad = if mode.fslow {
            None
        } else {
            let a = e.b.ins().band_imm_u(cw, 0xF3F);
            let a = e.b.ins().bxor_imm_u(a, ((mode.ctl as i64) << 8 | 0x3F) as i64);
            let t = e.ld32(o::FTOP);
            let t = e.b.ins().bxor_imm_u(t, mode.top as i64);
            Some(e.b.ins().bor(a, t))
        };
        if let Some(x) = bad {
            e.variant_exit(x);
        }
    }
    if sse && !mode.sslow {
        let m = e.ld32(o::MXCSR);
        let a = e.b.ins().band_imm_u(m, 0xFFC0);
        let a = e.b.ins().bxor_imm_u(a, 0x1F80);
        e.variant_exit(a);
    }
    for r in 0..8 {
        if used >> r & 1 != 0 {
            let x = e.ld32(o::R + 4 * r as i32);
            e.b.def_var(e.v[r], x);
        }
    }
    let x = e.ld32(o::FRES);
    e.b.def_var(vres, x);
    let x = e.ld32(o::FAUX);
    e.b.def_var(vaux, x);
    let x = e.ld32(o::BUDGET);
    e.b.def_var(vbud, x);
    for bb in bbs.iter_mut() {
        bb.block = e.b.create_block();
    }
    bbs[0].top = Some(mode.top);
    e.b.ins().jump(bbs[0].block, &[]);

    // Ordre de visite : un bloc dont le sommet de pile est connu.
    let mut pending: Vec<usize> = (0..bbs.len()).collect();
    while let Some(p) = pending.iter().position(|&k| bbs[k].top.is_some()) {
        let k = pending.remove(p);
        e.b.switch_to_block(bbs[k].block);
        e.dirty = bbs[k].dirty_in;
        e.fl_dirty = bbs[k].fl_in;
        e.fl = Fl::Var;
        e.f = f0.clone();
        e.f.top = bbs[k].top.unwrap();
        e.x = [None; 8];
        e.m = [None; 8];
        e.mmx_on = false;
        e.count = 0;
        e.done = false;
        // Drapeaux vivants après chaque instruction.
        let n = bbs[k].insns.len();
        let mut lives = vec![0; n + 1];
        let mut live = bbs[k].live_out;
        for j in (0..n).rev() {
            lives[j + 1] = live;
            let (u, d) = flag_effects(&bbs[k].insns[j].1);
            live = live & !d | u;
        }
        lives[0] = live;
        let mut end_region = false;
        for j in 0..n {
            let (pc, i) = bbs[k].insns[j];
            e.pc = pc;
            e.next = pc.wrapping_add(i.len as u32);
            e.live = lives[j + 1];
            e.live_before = lives[j];
            e.end = false;
            e.calls = all_calls || mode.single || sites.contains(&(pc >> 8));
            match i.op {
                0x70..=0x7F | 0x180..=0x18F | 0xE0..=0xE3 => {
                    let t = target(&i, pc);
                    let c = e.branch_cond(&i);
                    e.count += 1;
                    e.live = bbs[k].live_out;
                    e.end_bb();
                    let (yes, no) = (e.b.create_block(), e.b.create_block());
                    e.b.ins().brif(c, yes, &[], no, &[]);
                    e.enter(no);
                    e.goto(&mut bbs, &index, pc, e.next, mode.single);
                    e.enter(yes);
                    e.goto(&mut bbs, &index, pc, t, mode.single);
                    e.done = true;
                }
                0xE9 | 0xEB => {
                    e.count += 1;
                    e.end_bb();
                    e.goto(&mut bbs, &index, pc, target(&i, pc), mode.single);
                    e.done = true;
                }
                _ => {
                    e.insn(&i);
                    if ends_region(&i) {
                        end_region = true;
                    }
                }
            }
            if e.done {
                break;
            }
            e.count += 1;
        }
        if !e.done {
            let next = bbs[k].next;
            e.live = bbs[k].live_out;
            e.end_bb();
            if end_region || mode.single {
                let t = e.k32(next);
                e.chain(t);
            } else {
                e.goto(&mut bbs, &index, e.pc, next, mode.single);
            }
        }
    }
    // Blocs jamais atteints avec un sommet connu : vides.
    for &k in &pending {
        e.b.switch_to_block(bbs[k].block);
        let c = e.b.ins().iconst(I32, EXIT_NEXT as i64);
        e.b.ins().return_(&[c]);
    }
    let mut b = e.b;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Some(Built { func, insns: n_insns, ranges: ranges(&bbs), x87, sse })
}

fn may_write_flags(i: &Insn) -> bool {
    matches!(i.op, 0xD2 | 0xD3 | 0x1A5 | 0x1AD | 0xF5 | 0xFC..=0xFD) || flag_effects(i) == (ARITH, 0)
}

impl E<'_> {
    /// Passe à un bloc dont tous les prédécesseurs sont déjà émis (sans attendre la fin : moins de travail).
    fn enter(&mut self, b: Block) {
        self.b.switch_to_block(b);
        self.b.seal_block(b);
    }
    fn k32(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn k64(&mut self, v: u64) -> Value {
        self.b.ins().iconst(I64, v as i64)
    }
    fn ld32(&mut self, off: i32) -> Value {
        self.b.ins().load(I32, FL, self.ctx, off)
    }
    fn st32(&mut self, off: i32, v: Value) {
        self.b.ins().store(FL, v, self.ctx, off);
    }
    fn variant_exit(&mut self, bad: Value) {
        let (out, go) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(bad, out, &[], go, &[]);
        self.enter(out);
        let pc = self.k32(self.pc);
        self.st32(o::EIP, pc);
        let c = self.k32(EXIT_VARIANT);
        self.b.ins().return_(&[c]);
        self.enter(go);
    }
    fn helper(&mut self, idx: usize, args: &[Value], ret: Type) -> Value {
        let key = idx;
        let sig = match self.sig.get(&key) {
            Some(s) => *s,
            None => {
                let mut s = Signature::new(self.cc);
                s.params.push(AbiParam::new(I64));
                for a in args {
                    s.params.push(AbiParam::new(self.b.func.dfg.value_type(*a)));
                }
                s.returns.push(AbiParam::new(ret));
                let r = self.b.import_signature(s);
                self.sig.insert(key, r);
                r
            }
        };
        let p = self.b.ins().load(I64, FL, self.ctx, o::HELPERS + 8 * idx as i32);
        let mut a = vec![self.ctx];
        a.extend_from_slice(args);
        let c = self.b.ins().call_indirect(sig, p, &a);
        self.b.inst_results(c)[0]
    }

    // --- Registres ---
    fn get32(&mut self, r: usize) -> Value {
        self.b.use_var(self.v[r])
    }
    fn set32(&mut self, r: usize, v: Value) {
        self.dirty |= 1 << r;
        self.b.def_var(self.v[r], v);
    }
    /// Valeur étendue par des zéros.
    fn get(&mut self, r: usize, size: u32) -> Value {
        match size {
            1 => {
                if r < 4 {
                    let v = self.get32(r);
                    self.b.ins().band_imm_u(v, 0xFF)
                } else {
                    let v = self.get32(r - 4);
                    let v = self.b.ins().ushr_imm_u(v, 8);
                    self.b.ins().band_imm_u(v, 0xFF)
                }
            }
            2 => {
                let v = self.get32(r);
                self.b.ins().band_imm_u(v, 0xFFFF)
            }
            _ => self.get32(r),
        }
    }
    /// `v` : valeur étendue par des zéros.
    fn set(&mut self, r: usize, size: u32, v: Value) {
        match size {
            1 if r < 4 => {
                let old = self.get32(r);
                let a = self.b.ins().band_imm_u(old, 0xFFFF_FF00);
                let n = self.b.ins().bor(a, v);
                self.set32(r, n);
            }
            1 => {
                let old = self.get32(r - 4);
                let a = self.b.ins().band_imm_u(old, 0xFFFF_00FF);
                let s = self.b.ins().ishl_imm_u(v, 8);
                let n = self.b.ins().bor(a, s);
                self.set32(r - 4, n);
            }
            2 => {
                let old = self.get32(r);
                let a = self.b.ins().band_imm_u(old, 0xFFFF_0000);
                let n = self.b.ins().bor(a, v);
                self.set32(r, n);
            }
            _ => self.set32(r, v),
        }
    }
    fn mask(&mut self, v: Value, size: u32) -> Value {
        match size {
            1 => self.b.ins().band_imm_u(v, 0xFF),
            2 => self.b.ins().band_imm_u(v, 0xFFFF),
            _ => v,
        }
    }
    fn sext(&mut self, v: Value, size: u32) -> Value {
        match size {
            1 => {
                let x = self.b.ins().ireduce(I8, v);
                self.b.ins().sextend(I32, x)
            }
            2 => {
                let x = self.b.ins().ireduce(I16, v);
                self.b.ins().sextend(I32, x)
            }
            _ => v,
        }
    }
    fn narrow(&mut self, v: Value, size: u32) -> Value {
        match size {
            1 => self.b.ins().ireduce(I8, v),
            2 => self.b.ins().ireduce(I16, v),
            _ => v,
        }
    }
    /// Booléen (I8) en 0/1 sur 32 bits.
    fn b32(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I32, c)
    }

    // --- Sorties ---
    /// Écrit dans l'état tout ce qui a changé, sans l'oublier (sortie latérale).
    fn spill(&mut self) {
        for r in 0..8 {
            if self.dirty >> r & 1 != 0 {
                let v = self.get32(r);
                self.st32(o::R + 4 * r as i32, v);
            }
        }
        if self.fl_dirty && self.live_before != 0 {
            let (r, a) = self.pair();
            self.st32(o::FRES, r);
            self.st32(o::FAUX, a);
        }
        self.f_spill();
        for k in 0..8 {
            if let Some((v, true)) = self.x[k] {
                self.b.ins().store(FL, v, self.ctx, o::XMM + 16 * k as i32);
            }
            if let Some((v, true)) = self.m[k] {
                self.mm_write(k, v);
            }
        }
        let bud = self.b.use_var(self.vbud);
        let n = self.count;
        let bud = if n > 0 { self.b.ins().iadd_imm_s(bud, -(n as i64)) } else { bud };
        self.st32(o::BUDGET, bud);
    }
    fn mm_write(&mut self, k: usize, v: Value) {
        self.b.ins().store(FL, v, self.ctx, o::FM + 8 * k as i32);
        let t = self.b.ins().iconst(I16, 0xFFFF);
        self.b.ins().store(FL, t, self.ctx, o::FE + 2 * k as i32);
    }
    /// Sortie si `code` (valeur I32) n'est pas nul : l'instruction en cours est à refaire ou en faute.
    fn exit_if(&mut self, code: Value) {
        let (out, go) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(code, out, &[], go, &[]);
        self.enter(out);
        self.side_exit(code);
        self.enter(go);
    }
    fn side_exit(&mut self, code: Value) {
        self.spill();
        let pc = self.k32(self.pc);
        self.st32(o::EIP, pc);
        self.b.ins().return_(&[code]);
    }
    /// Sortie `code` si `cond` (I8).
    fn exit_code_if(&mut self, cond: Value, code: u32) {
        let (out, go) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(cond, out, &[], go, &[]);
        self.enter(out);
        let c = self.k32(code);
        self.side_exit(c);
        self.enter(go);
    }
    fn fault_if(&mut self, cond: Value, vector: u32) {
        let (out, go) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        self.b.ins().brif(cond, out, &[], go, &[]);
        self.enter(out);
        let x = self.k32(vector);
        self.st32(o::FAULT, x);
        let c = self.k32(EXIT_FAULT);
        self.side_exit(c);
        self.enter(go);
    }
    /// Fin de bloc : drapeaux dans les variables, FPU et vecteurs dans l'état.
    fn end_bb(&mut self) {
        if !matches!(self.fl, Fl::Var) {
            if self.live != 0 {
                let (r, a) = self.pair();
                self.b.def_var(self.vres, r);
                self.b.def_var(self.vaux, a);
            }
            // `fl` reste connu jusqu'au bout du bloc : les sorties froides en tirent les drapeaux.
        }
        self.f_spill();
        self.f_forget();
        for k in 0..8 {
            if let Some((v, true)) = self.x[k] {
                self.b.ins().store(FL, v, self.ctx, o::XMM + 16 * k as i32);
            }
            self.x[k] = None;
            if let Some((v, true)) = self.m[k] {
                self.mm_write(k, v);
            }
            self.m[k] = None;
        }
        let bud = self.b.use_var(self.vbud);
        let n = self.count;
        let bud = self.b.ins().iadd_imm_s(bud, -(n as i64));
        self.b.def_var(self.vbud, bud);
        self.count = 0;
    }
    /// Va à `to` (après `end_bb`) : bloc de la région, ou enchaînement.
    fn goto(&mut self, bbs: &mut [Bb], index: &HashMap<u32, usize>, from: u32, to: u32, single: bool) {
        self.live_before = ARITH;
        if single {
            return self.exit(to, EXIT_NEXT);
        }
        if let Some(&k) = index.get(&to) {
            let top_ok = match bbs[k].top {
                None => {
                    bbs[k].top = Some(self.f.top);
                    true
                }
                Some(t) => t == self.f.top,
            };
            if top_ok {
                if to <= from {
                    // Boucle : rend la main quand la tranche est finie.
                    let bud = self.b.use_var(self.vbud);
                    let c = self.b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, bud, 0);
                    let (out, go) = (self.b.create_block(), self.b.create_block());
                    self.b.set_cold_block(out);
                    self.b.ins().brif(c, out, &[], go, &[]);
                    self.enter(out);
                    self.exit(to, EXIT_NEXT);
                    self.enter(go);
                }
                self.b.ins().jump(bbs[k].block, &[]);
                return;
            }
        }
        let t = self.k32(to);
        self.chain(t);
    }
    fn exit(&mut self, to: u32, code: u32) {
        self.live_before = ARITH;
        self.spill();
        let pc = self.k32(to);
        self.st32(o::EIP, pc);
        let c = self.k32(code);
        self.b.ins().return_(&[c]);
    }
    /// Enchaîne sur la région traduite de `to`, ou rend la main.
    fn chain(&mut self, to: Value) {
        self.live_before = ARITH;
        self.spill();
        self.st32(o::EIP, to);
        if self.mode.single {
            let c = self.k32(EXIT_NEXT);
            self.b.ins().return_(&[c]);
            return;
        }
        let (go, hit, out) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(out);
        let bud = self.b.use_var(self.vbud);
        let c = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, bud, 0);
        self.b.ins().brif(c, go, &[], out, &[]);
        self.enter(go);
        let fast = self.b.ins().load(I64, FL, self.ctx, o::FAST);
        let idx = self.b.ins().band_imm_u(to, (1 << FAST_BITS) - 1);
        let idx = self.b.ins().ishl_imm_u(idx, 4);
        let idx = self.b.ins().uextend(I64, idx);
        let p = self.b.ins().iadd(fast, idx);
        let tag = self.b.ins().load(I64, FL, p, 0);
        let t64 = self.b.ins().uextend(I64, to);
        let same = self.b.ins().icmp(IntCC::Equal, tag, t64);
        self.b.ins().brif(same, hit, &[], out, &[]);
        self.enter(hit);
        let f = self.b.ins().load(I64, FL, p, 8);
        let (ts, ctx) = (self.tail, self.ctx);
        self.b.ins().return_call_indirect(ts, f, &[ctx]);
        self.enter(out);
        let c = self.k32(EXIT_NEXT);
        self.b.ins().return_(&[c]);
    }

    // --- Drapeaux ---
    fn set_fl(&mut self, f: Fl) {
        self.fl = f;
        self.fl_dirty = true;
    }
    /// Forme paresseuse commune (fres, faux).
    fn pair(&mut self) -> (Value, Value) {
        match self.fl {
            Fl::Var => (self.b.use_var(self.vres), self.b.use_var(self.vaux)),
            Fl::Pair(r, a) => (r, a),
            Fl::Logic(r, s) => {
                let r = self.sext(r, s);
                let a = self.k32(0);
                (r, a)
            }
            Fl::Add(a, b, r, s) => {
                let aux = self.carry_add(a, b, r, s);
                (self.sext(r, s), aux)
            }
            Fl::Sub(a, b, r, s) => {
                let aux = self.carry_sub(a, b, r, s);
                (self.sext(r, s), aux)
            }
            Fl::Fcmp(a, b) => {
                // ZF = égal ou non ordonné, PF = non ordonné, CF = inférieur ou non ordonné.
                let z = self.b.ins().fcmp(FloatCC::UnorderedOrEqual, a, b);
                let p = self.b.ins().fcmp(FloatCC::Unordered, a, b);
                let c = self.b.ins().fcmp(FloatCC::UnorderedOrLessThan, a, b);
                let (z, p, c) = (self.b32(z), self.b32(p), self.b32(c));
                // fres = !ZF (0 : parité paire ; 1 : impaire) ; correction si PF diffère de ZF.
                let res = self.b.ins().bxor_imm_u(z, 1);
                let d = self.b.ins().bxor(z, p);
                let d = self.b.ins().ishl_imm_u(d, 8);
                let c = self.b.ins().imul_imm_s(c, 0xC000_0000u32 as i32 as i64);
                let aux = self.b.ins().bor(c, d);
                (res, aux)
            }
        }
    }
    fn carry_fold(&mut self, cv: Value, s: u32) -> Value {
        let hi = if s == 4 { cv } else { self.b.ins().ishl_imm_u(cv, 32 - 8 * s as i64) };
        let hi = if s == 4 { self.b.ins().band_imm_u(hi, 0xC000_0008) } else { self.b.ins().band_imm_u(hi, 0xC000_0000) };
        if s == 4 {
            return hi;
        }
        let lo = self.b.ins().band_imm_u(cv, 8);
        self.b.ins().bor(hi, lo)
    }
    fn carry_add(&mut self, a: Value, b: Value, r: Value, s: u32) -> Value {
        // (a & b) | ((a | b) & ~r)
        let x = self.b.ins().band(a, b);
        let y = self.b.ins().bor(a, b);
        let y = self.b.ins().band_not(y, r);
        let cv = self.b.ins().bor(x, y);
        self.carry_fold(cv, s)
    }
    fn carry_sub(&mut self, a: Value, b: Value, r: Value, s: u32) -> Value {
        // (~a & b) | (~(a ^ b) & r)
        let x = self.b.ins().band_not(b, a);
        let y = self.b.ins().bxor(a, b);
        let y = self.b.ins().band_not(r, y);
        let cv = self.b.ins().bor(x, y);
        self.carry_fold(cv, s)
    }
    /// CF (I8 0/1).
    fn cf(&mut self) -> Value {
        match self.fl {
            Fl::Add(a, _, r, s) => {
                let (a, r) = (self.narrow(a, s), self.narrow(r, s));
                self.b.ins().icmp(IntCC::UnsignedLessThan, r, a)
            }
            Fl::Sub(a, b, _, s) => {
                let (a, b) = (self.narrow(a, s), self.narrow(b, s));
                self.b.ins().icmp(IntCC::UnsignedLessThan, a, b)
            }
            Fl::Logic(..) => self.b.ins().iconst(I8, 0),
            Fl::Fcmp(a, b) => self.b.ins().fcmp(FloatCC::UnorderedOrLessThan, a, b),
            _ => {
                let (_, a) = self.pair();
                self.b.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0)
            }
        }
    }
    fn parity(&mut self, v: Value) -> Value {
        let v = self.b.ins().band_imm_u(v, 0xFF);
        let n = self.b.ins().popcnt(v);
        let n = self.b.ins().band_imm_u(n, 1);
        self.b.ins().icmp_imm_s(IntCC::Equal, n, 0)
    }
    /// Condition `cc` (I8 0/1).
    fn cond(&mut self, cc: u32) -> Value {
        let inv = cc & 1 != 0;
        let k = cc >> 1;
        let no = |e: &mut Self, v: Value| if inv { e.b.ins().bxor_imm_u(v, 1) } else { v };
        match (self.fl, k) {
            (Fl::Sub(a, b, _, s), 1 | 2 | 3 | 6 | 7) => {
                let (a, b) = (self.narrow(a, s), self.narrow(b, s));
                let c = match k {
                    1 => IntCC::UnsignedLessThan,
                    2 => IntCC::Equal,
                    3 => IntCC::UnsignedLessThanOrEqual,
                    6 => IntCC::SignedLessThan,
                    _ => IntCC::SignedLessThanOrEqual,
                };
                return self.b.ins().icmp(if inv { c.complement() } else { c }, a, b);
            }
            (Fl::Sub(_, _, r, s), 4) | (Fl::Add(_, _, r, s), 4) | (Fl::Logic(r, s), 4 | 6) => {
                let r = self.narrow(r, s);
                return self.b.ins().icmp_imm_s(if inv { IntCC::SignedGreaterThanOrEqual } else { IntCC::SignedLessThan }, r, 0);
            }
            (Fl::Logic(r, s), 7) => {
                let r = self.narrow(r, s);
                return self.b.ins().icmp_imm_s(if inv { IntCC::SignedGreaterThan } else { IntCC::SignedLessThanOrEqual }, r, 0);
            }
            (Fl::Add(_, _, r, s), 2) | (Fl::Logic(r, s), 2 | 3) => {
                let r = self.narrow(r, s);
                return self.b.ins().icmp_imm_s(if inv { IntCC::NotEqual } else { IntCC::Equal }, r, 0);
            }
            (Fl::Logic(..), 0 | 1) => return self.b.ins().iconst(I8, inv as i64),
            (Fl::Sub(_, _, r, _) | Fl::Add(_, _, r, _) | Fl::Logic(r, _), 5) => {
                let p = self.parity(r);
                return no(self, p);
            }
            (Fl::Fcmp(a, b), 1 | 2 | 3 | 5) => {
                let c = match k {
                    1 => FloatCC::UnorderedOrLessThan,
                    2 => FloatCC::UnorderedOrEqual,
                    3 => FloatCC::UnorderedOrLessThanOrEqual,
                    _ => FloatCC::Unordered,
                };
                return self.b.ins().fcmp(if inv { c.complement() } else { c }, a, b);
            }
            _ => {}
        }
        if k == 1 {
            let c = self.cf();
            return no(self, c);
        }
        let (r, a) = self.pair();
        let of = |e: &mut Self| {
            let t = e.b.ins().ishl_imm_u(a, 1);
            e.b.ins().bxor(a, t)
        };
        let sf = |e: &mut Self| {
            let t = e.b.ins().ishl_imm_u(a, 31);
            e.b.ins().bxor(r, t)
        };
        let neg = |e: &mut Self, v: Value| e.b.ins().icmp_imm_s(IntCC::SignedLessThan, v, 0);
        let v = match k {
            0 => {
                let x = of(self);
                neg(self, x)
            }
            2 => self.b.ins().icmp_imm_s(IntCC::Equal, r, 0),
            3 => {
                let z = self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
                let c = neg(self, a);
                self.b.ins().bor(z, c)
            }
            4 => {
                let x = sf(self);
                neg(self, x)
            }
            5 => {
                let t = self.b.ins().ushr_imm_u(a, 8);
                let t = self.b.ins().bxor(r, t);
                self.parity(t)
            }
            _ => {
                let (x, y) = (of(self), sf(self));
                let d = self.b.ins().bxor(x, y);
                let l = neg(self, d);
                if k == 6 {
                    l
                } else {
                    let z = self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
                    self.b.ins().bor(l, z)
                }
            }
        };
        no(self, v)
    }
    /// Les six bits d'EFLAGS.
    fn flag_bits(&mut self) -> Value {
        let (r, a) = self.pair();
        let mut f = self.b.ins().ushr_imm_u(a, 31);
        let t = self.b.ins().ushr_imm_u(a, 8);
        let t = self.b.ins().bxor(r, t);
        let p = self.parity(t);
        let p = self.b32(p);
        let p = self.b.ins().ishl_imm_u(p, 2);
        f = self.b.ins().bor(f, p);
        let x = self.b.ins().band_imm_u(a, 8);
        let x = self.b.ins().ishl_imm_u(x, 1);
        f = self.b.ins().bor(f, x);
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, r, 0);
        let z = self.b32(z);
        let z = self.b.ins().ishl_imm_u(z, 6);
        f = self.b.ins().bor(f, z);
        let s = self.b.ins().ushr_imm_u(r, 31);
        let d = self.b.ins().band_imm_u(a, 1);
        let s = self.b.ins().bxor(s, d);
        let s = self.b.ins().ishl_imm_u(s, 7);
        f = self.b.ins().bor(f, s);
        let t = self.b.ins().ishl_imm_u(a, 1);
        let t = self.b.ins().bxor(a, t);
        let t = self.b.ins().ushr_imm_u(t, 31);
        let t = self.b.ins().ishl_imm_u(t, 11);
        self.b.ins().bor(f, t)
    }
    /// Drapeaux depuis leurs six bits.
    fn set_flag_bits(&mut self, f: Value) {
        let bit = |e: &mut Self, n: i64| {
            let x = e.b.ins().ushr_imm_u(f, n);
            e.b.ins().band_imm_u(x, 1)
        };
        let z = bit(self, 6);
        let res = self.b.ins().bxor_imm_u(z, 1);
        let c = bit(self, 0);
        let of = bit(self, 11);
        let mut aux = self.b.ins().ishl_imm_u(c, 31);
        let t = self.b.ins().bxor(c, of);
        let t = self.b.ins().ishl_imm_u(t, 30);
        aux = self.b.ins().bor(aux, t);
        let a = bit(self, 4);
        let a = self.b.ins().ishl_imm_u(a, 3);
        aux = self.b.ins().bor(aux, a);
        let s = bit(self, 7);
        aux = self.b.ins().bor(aux, s);
        let p = bit(self, 2);
        let d = self.b.ins().bxor(z, p);
        let d = self.b.ins().ishl_imm_u(d, 8);
        aux = self.b.ins().bor(aux, d);
        self.set_fl(Fl::Pair(res, aux));
    }
    /// Remplace CF (I8) sans toucher aux autres drapeaux (OF compris).
    fn set_cf(&mut self, c: Value) {
        if self.live & ARITH == 0 {
            return;
        }
        let (r, a) = self.pair();
        // OF = bit 31 ^ bit 30 : changer CF change les deux bits ensemble.
        let c = self.b32(c);
        let c = self.b.ins().ishl_imm_u(c, 31);
        let d = self.b.ins().bxor(a, c);
        let d = self.b.ins().sshr_imm_u(d, 31);
        let d = self.b.ins().band_imm_u(d, 0xC000_0000);
        let a = self.b.ins().bxor(a, d);
        self.set_fl(Fl::Pair(r, a));
    }
    /// CF et OF (I32 0/1) remplacés.
    fn set_cf_of(&mut self, c: Value, of: Value) {
        if self.live & ARITH == 0 {
            return;
        }
        let (r, a) = self.pair();
        let a = self.b.ins().band_imm_u(a, 0x3FFF_FFFF);
        let x = self.b.ins().ishl_imm_u(c, 31);
        let a = self.b.ins().bor(a, x);
        let y = self.b.ins().bxor(c, of);
        let y = self.b.ins().ishl_imm_u(y, 30);
        let a = self.b.ins().bor(a, y);
        self.set_fl(Fl::Pair(r, a));
    }

    // --- Mémoire ---
    fn lea(&mut self, i: &Insn) -> Value {
        let mut v = None;
        if i.base < 8 {
            v = Some(self.get32(i.base as usize));
        }
        if i.index < 8 {
            let x = self.get32(i.index as usize);
            let x = if i.scale > 0 { self.b.ins().ishl_imm_u(x, i.scale as i64) } else { x };
            v = Some(match v {
                Some(a) => self.b.ins().iadd(a, x),
                None => x,
            });
        }
        let mut a = match v {
            Some(a) if i.disp != 0 => self.b.ins().iadd_imm_s(a, i.disp as i32 as i64),
            Some(a) => a,
            None => self.k32(i.disp),
        };
        if i.a16 {
            a = self.b.ins().band_imm_u(a, 0xFFFF);
        }
        a
    }
    fn seg(&mut self, a: Value, seg: u8) -> Value {
        // ES, CS, SS, DS : bases nulles.
        if seg == SEG_NONE || seg < 4 {
            return a;
        }
        let s = self.ld32(o::SEG_BASE + 4 * seg as i32);
        self.b.ins().iadd(a, s)
    }
    fn ea(&mut self, i: &Insn) -> Value {
        if matches!(i.op, 0xA0..=0xA3) {
            let a = self.k32(i.disp);
            return self.seg(a, i.seg);
        }
        if !i.has_modrm || !i.is_mem() {
            return self.k32(0);
        }
        let a = self.lea(i);
        let a = if i.op == 0x8F && i.base == ESP as u8 { self.b.ins().iadd_imm_s(a, i.vsize() as i64) } else { a };
        self.seg(a, i.seg)
    }
    /// Adresse de l'hôte et condition du chemin lent.
    fn probe(&mut self, addr: Value, size: u32, write: bool) -> (Value, Value) {
        let t = if write { self.wr } else { self.rd };
        let pg = self.b.ins().ushr_imm_u(addr, 12);
        let pg = self.b.ins().uextend(I64, pg);
        let pg = self.b.ins().ishl_imm_u(pg, 3);
        let p = self.b.ins().iadd(t, pg);
        let e = self.b.ins().load(I64, FL, p, 0);
        let bad = self.b.ins().icmp_imm_s(IntCC::Equal, e, 0);
        let a64 = self.b.ins().uextend(I64, addr);
        let host = self.b.ins().iadd(e, a64);
        if size == 1 {
            return (host, bad);
        }
        let aligned = size & 0x100 != 0;
        let size = size & 0xFF;
        let off = if aligned { self.b.ins().band_imm_u(addr, 15) } else { self.b.ins().band_imm_u(addr, 0xFFF) };
        let cross = if aligned { self.b.ins().icmp_imm_s(IntCC::NotEqual, off, 0) } else { self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, off, 0x1000 - size as i64) };
        (host, self.b.ins().bor(bad, cross))
    }
    fn mf() -> MemFlagsData {
        MemFlagsData::new().with_notrap().with_endianness(Endianness::Little)
    }
    /// Lit `size` octets (1, 2, 4) étendus par des zéros.
    fn load(&mut self, addr: Value, size: u32) -> Value {
        let (host, bad) = self.probe(addr, size, false);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            return match size {
                1 => self.b.ins().uload8(I32, Self::mf(), host, 0),
                2 => self.b.ins().uload16(I32, Self::mf(), host, 0),
                _ => self.b.ins().load(I32, Self::mf(), host, 0),
            };
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        let r = self.b.append_block_param(cont, I32);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        let v = match size {
            1 => self.b.ins().uload8(I32, Self::mf(), host, 0),
            2 => self.b.ins().uload16(I32, Self::mf(), host, 0),
            _ => self.b.ins().load(I32, Self::mf(), host, 0),
        };
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(slow);
        let s = self.k32(size);
        let v = self.helper(H_LOAD, &[addr, s], I64);
        let f = self.b.ins().ushr_imm_u(v, 32);
        let f = self.b.ins().ireduce(I32, f);
        self.exit_if(f);
        let v = self.b.ins().ireduce(I32, v);
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(cont);
        r
    }
    fn store(&mut self, addr: Value, size: u32, v: Value) {
        let (host, bad) = self.probe(addr, size, true);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            match size {
                1 => self.b.ins().istore8(Self::mf(), v, host, 0),
                2 => self.b.ins().istore16(Self::mf(), v, host, 0),
                _ => self.b.ins().store(Self::mf(), v, host, 0),
            };
            return;
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        match size {
            1 => self.b.ins().istore8(Self::mf(), v, host, 0),
            2 => self.b.ins().istore16(Self::mf(), v, host, 0),
            _ => self.b.ins().store(Self::mf(), v, host, 0),
        };
        self.b.ins().jump(cont, &[]);
        self.enter(slow);
        let s = self.k32(size);
        let c = self.helper(H_STORE, &[addr, v, s], I32);
        self.exit_if(c);
        self.b.ins().jump(cont, &[]);
        self.enter(cont);
    }
    fn load64(&mut self, addr: Value) -> Value {
        let (host, bad) = self.probe(addr, 8, false);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            return self.b.ins().load(I64, Self::mf(), host, 0);
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        let r = self.b.append_block_param(cont, I64);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        let v = self.b.ins().load(I64, Self::mf(), host, 0);
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(slow);
        let c = self.helper(H_LOAD64, &[addr], I32);
        self.exit_if(c);
        let v = self.b.ins().load(I64, FL, self.ctx, o::TMP);
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(cont);
        r
    }
    fn store64(&mut self, addr: Value, v: Value) {
        let (host, bad) = self.probe(addr, 8, true);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            self.b.ins().store(Self::mf(), v, host, 0);
            return;
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        self.b.ins().store(Self::mf(), v, host, 0);
        self.b.ins().jump(cont, &[]);
        self.enter(slow);
        let c = self.helper(H_STORE64, &[addr, v], I32);
        self.exit_if(c);
        self.b.ins().jump(cont, &[]);
        self.enter(cont);
    }
    /// Vecteur de 16 octets.
    fn load128(&mut self, addr: Value, aligned: bool) -> Value {
        let (host, bad) = self.probe(addr, if aligned { 16 | 0x100 } else { 16 }, false);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            return self.b.ins().load(I32X4, Self::mf(), host, 0);
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        let r = self.b.append_block_param(cont, I32X4);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        let v = self.b.ins().load(I32X4, Self::mf(), host, 0);
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(slow);
        let al = self.k32(aligned as u32);
        let c = self.helper(H_LOAD128, &[addr, al], I32);
        self.exit_if(c);
        let v = self.b.ins().load(I32X4, Self::mf(), self.ctx, o::TMP);
        self.b.ins().jump(cont, &[BlockArg::Value(v)]);
        self.enter(cont);
        r
    }
    fn store128(&mut self, addr: Value, v: Value, aligned: bool) {
        let (host, bad) = self.probe(addr, if aligned { 16 | 0x100 } else { 16 }, true);
        if !self.calls {
            self.exit_code_if(bad, EXIT_MEM);
            self.b.ins().store(Self::mf(), v, host, 0);
            return;
        }
        let (slow, fast, cont) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(bad, slow, &[], fast, &[]);
        self.enter(fast);
        self.b.ins().store(Self::mf(), v, host, 0);
        self.b.ins().jump(cont, &[]);
        self.enter(slow);
        self.b.ins().store(Self::mf(), v, self.ctx, o::TMP);
        let al = self.k32(aligned as u32);
        let c = self.helper(H_STORE128, &[addr, al], I32);
        self.exit_if(c);
        self.b.ins().jump(cont, &[]);
        self.enter(cont);
    }
    /// Opérande r/m : (valeur, adresse si en mémoire).
    fn rm(&mut self, i: &Insn, size: u32) -> (Value, Option<Value>) {
        if i.is_mem() {
            let a = self.ea(i);
            (self.load(a, size), Some(a))
        } else {
            (self.get(i.rm(), size), None)
        }
    }
    fn set_rm(&mut self, i: &Insn, size: u32, a: Option<Value>, v: Value) {
        match a {
            Some(a) => self.store(a, size, v),
            None => self.set(i.rm(), size, v),
        }
    }
    fn push(&mut self, size: u32, v: Value) {
        let sp = self.get32(ESP);
        let sp = self.b.ins().iadd_imm_s(sp, -(size as i64));
        self.store(sp, size, v);
        self.set32(ESP, sp);
    }

    // --- Routine partagée avec l'interpréteur ---
    /// Toute l'instruction par `interp::exec` : état écrit avant, relu après.
    fn exec(&mut self, i: &Insn, ea: Value) {
        self.f_spill();
        self.f_forget();
        self.flush_vec();
        for r in 0..8 {
            if self.dirty >> r & 1 != 0 {
                let v = self.get32(r);
                self.st32(o::R + 4 * r as i32, v);
            }
        }
        let (r, a) = self.pair();
        self.st32(o::FRES, r);
        self.st32(o::FAUX, a);
        self.b.def_var(self.vres, r);
        self.b.def_var(self.vaux, a);
        self.fl = Fl::Var;
        let bud = self.b.use_var(self.vbud);
        let n = self.count as i64;
        let bud2 = self.b.ins().iadd_imm_s(bud, -n);
        self.st32(o::BUDGET, bud2);
        let pc = self.k32(self.pc);
        self.st32(o::EIP, pc);
        let c = self.call_exec(i, ea);
        // Registres relus avant la sortie éventuelle (REP interrompu : compteurs avancés).
        for r in 0..8 {
            if self.used >> r & 1 != 0 {
                let v = self.ld32(o::R + 4 * r as i32);
                self.b.def_var(self.v[r], v);
            }
        }
        let x = self.ld32(o::FRES);
        self.b.def_var(self.vres, x);
        let x = self.ld32(o::FAUX);
        self.b.def_var(self.vaux, x);
        self.fl_dirty = true;
        self.exit_if(c);
        // Un port ou un périphérique peut vouloir rendre la main : la tranche est relue.
        let x = self.ld32(o::BUDGET);
        let x = self.b.ins().iadd_imm_s(x, n);
        self.b.def_var(self.vbud, x);
    }
    fn call_exec(&mut self, i: &Insn, ea: Value) -> Value {
        let p = self.k32(i.pack());
        let im = self.k64(i.imm as u64 | (i.imm2 as u64) << 32);
        self.helper(H_EXEC, &[p, im, ea], I32)
    }
    fn flush_vec(&mut self) {
        for k in 0..8 {
            if let Some((v, true)) = self.x[k] {
                self.b.ins().store(FL, v, self.ctx, o::XMM + 16 * k as i32);
            }
            self.x[k] = None;
            if let Some((v, true)) = self.m[k] {
                self.mm_write(k, v);
            }
            self.m[k] = None;
        }
        self.mmx_on = false;
    }
    /// Routine x87/MMX/SSE : ne touche ni aux registres généraux ni aux drapeaux.
    fn exec_fp(&mut self, i: &Insn, ea: Value) {
        self.f_spill();
        self.f_forget();
        self.flush_vec();
        let pc = self.k32(self.pc);
        self.st32(o::EIP, pc);
        let c = self.call_exec(i, ea);
        self.exit_if(c);
    }

    /// Condition d'un saut (I8) ; LOOP et JCXZ compris.
    fn branch_cond(&mut self, i: &Insn) -> Value {
        match i.op {
            0xE0..=0xE3 => {
                let c = self.get32(ECX);
                let mut n = c;
                if i.op != 0xE3 {
                    if i.a16 {
                        let lo = self.b.ins().iadd_imm_s(c, -1);
                        let lo = self.b.ins().band_imm_u(lo, 0xFFFF);
                        let hi = self.b.ins().band_imm_u(c, 0xFFFF_0000);
                        n = self.b.ins().bor(hi, lo);
                    } else {
                        n = self.b.ins().iadd_imm_s(c, -1);
                    }
                    self.set32(ECX, n);
                }
                let t = if i.a16 { self.b.ins().band_imm_u(n, 0xFFFF) } else { n };
                let nz = self.b.ins().icmp_imm_s(if i.op == 0xE3 { IntCC::Equal } else { IntCC::NotEqual }, t, 0);
                match i.op {
                    0xE0 => {
                        let z = self.cond(5);
                        self.b.ins().band(nz, z)
                    }
                    0xE1 => {
                        let z = self.cond(4);
                        self.b.ins().band(nz, z)
                    }
                    _ => nz,
                }
            }
            op => self.cond(op as u32 & 15),
        }
    }

    fn alu(&mut self, k: u16, a: Value, b: Value, size: u32) -> Option<Value> {
        match k {
            0 => {
                let r = self.b.ins().iadd(a, b);
                let r = self.mask(r, size);
                self.set_fl(Fl::Add(a, b, r, size));
                Some(r)
            }
            5 | 7 => {
                let r = self.b.ins().isub(a, b);
                let r = self.mask(r, size);
                self.set_fl(Fl::Sub(a, b, r, size));
                (k == 5).then_some(r)
            }
            2 | 3 => {
                let c = self.cf();
                let c = self.b32(c);
                let r = if k == 2 {
                    let t = self.b.ins().iadd(a, b);
                    self.b.ins().iadd(t, c)
                } else {
                    let t = self.b.ins().isub(a, b);
                    self.b.ins().isub(t, c)
                };
                let r = self.mask(r, size);
                if self.live & ARITH != 0 {
                    let aux = if k == 2 { self.carry_add(a, b, r, size) } else { self.carry_sub(a, b, r, size) };
                    let s = self.sext(r, size);
                    self.set_fl(Fl::Pair(s, aux));
                }
                Some(r)
            }
            _ => {
                let r = match k {
                    1 => self.b.ins().bor(a, b),
                    4 => self.b.ins().band(a, b),
                    _ => self.b.ins().bxor(a, b),
                };
                self.set_fl(Fl::Logic(r, size));
                Some(r)
            }
        }
    }
    /// INC / DEC : CF gardé.
    fn incdec(&mut self, a: Value, dec: bool, size: u32) -> Value {
        let cf = if self.live & CF != 0 { Some(self.cf()) } else { None };
        let one = self.k32(1);
        let r = self.alu(if dec { 5 } else { 0 }, a, one, size).unwrap();
        if let Some(c) = cf {
            let keep = self.live;
            self.set_cf(c);
            self.live = keep;
        }
        r
    }
    fn shift(&mut self, k: usize, a: Value, n: u32, size: u32) -> Value {
        // n constant, 1..31.
        let bits = 8 * size;
        let msb = |e: &mut Self, v: Value| {
            let t = e.b.ins().ushr_imm_u(v, bits as i64 - 1);
            e.b.ins().band_imm_u(t, 1)
        };
        match k {
            0 | 1 => {
                let t = self.narrow(a, size);
                let s = (n % bits) as i64;
                let r = if k == 0 { self.b.ins().rotl_imm_u(t, s) } else { self.b.ins().rotr_imm_u(t, s) };
                let r = if size == 4 { r } else { self.b.ins().uextend(I32, r) };
                if self.live & (CF | OF) != 0 {
                    let (cf, of);
                    let m = msb(self, r);
                    if k == 0 {
                        cf = self.b.ins().band_imm_u(r, 1);
                        of = self.b.ins().bxor(m, cf);
                    } else {
                        cf = m;
                        let t = self.b.ins().ushr_imm_u(r, bits as i64 - 2);
                        let t = self.b.ins().band_imm_u(t, 1);
                        of = self.b.ins().bxor(m, t);
                    }
                    self.set_cf_of(cf, of);
                }
                r
            }
            2 | 3 if n == 1 => {
                let c = self.cf();
                let c = self.b32(c);
                let (r, cf, of);
                if k == 2 {
                    let t = self.b.ins().ishl_imm_u(a, 1);
                    let t = self.b.ins().bor(t, c);
                    r = self.mask(t, size);
                    cf = msb(self, a);
                    let m = msb(self, r);
                    of = self.b.ins().bxor(m, cf);
                } else {
                    let t = self.b.ins().ushr_imm_u(a, 1);
                    let h = self.b.ins().ishl_imm_u(c, bits as i64 - 1);
                    r = self.b.ins().bor(t, h);
                    cf = self.b.ins().band_imm_u(a, 1);
                    let m = msb(self, a);
                    of = self.b.ins().bxor(m, c);
                }
                self.set_cf_of(cf, of);
                r
            }
            2 | 3 => {
                let n = self.k32(n);
                self.rot_carry(k, a, n, size)
            }
            4 | 6 => {
                let (r, cf);
                if n >= bits {
                    // Au-delà de la taille : 0 ; CF = bit 0 pour n = taille, sinon 0.
                    r = self.k32(0);
                    cf = if n == bits { self.b.ins().band_imm_u(a, 1) } else { self.k32(0) };
                } else {
                    let t = self.b.ins().ishl_imm_u(a, n as i64);
                    r = self.mask(t, size);
                    let t = self.b.ins().ushr_imm_u(a, (bits - n) as i64);
                    cf = self.b.ins().band_imm_u(t, 1);
                }
                if self.live & ARITH != 0 {
                    let aux = self.b.ins().ishl_imm_u(cf, 31);
                    let m = msb(self, r);
                    let m = self.b.ins().ishl_imm_u(m, 30);
                    let aux = self.b.ins().bor(aux, m);
                    let s = self.sext(r, size);
                    self.set_fl(Fl::Pair(s, aux));
                }
                r
            }
            5 => {
                let r = self.b.ins().ushr_imm_u(a, n as i64);
                if self.live & ARITH != 0 {
                    let t = self.b.ins().ushr_imm_u(a, n as i64 - 1);
                    let cf = self.b.ins().band_imm_u(t, 1);
                    let m = msb(self, r);
                    let l = self.b.ins().ushr_imm_u(r, bits as i64 - 2);
                    let l = self.b.ins().band_imm_u(l, 1);
                    let of = self.b.ins().bxor(m, l);
                    let lo = self.b.ins().bxor(cf, of);
                    let x = self.b.ins().ishl_imm_u(cf, 31);
                    let y = self.b.ins().ishl_imm_u(lo, 30);
                    let aux = self.b.ins().bor(x, y);
                    let s = self.sext(r, size);
                    self.set_fl(Fl::Pair(s, aux));
                }
                r
            }
            _ => {
                let s = self.sext(a, size);
                let t = self.b.ins().sshr_imm_u(s, n as i64);
                let r = self.mask(t, size);
                if self.live & ARITH != 0 {
                    let u = self.b.ins().sshr_imm_u(s, n as i64 - 1);
                    let cf = self.b.ins().band_imm_u(u, 1);
                    let x = self.b.ins().ishl_imm_u(cf, 31);
                    let y = self.b.ins().ishl_imm_u(cf, 30);
                    let aux = self.b.ins().bor(x, y);
                    self.set_fl(Fl::Pair(t, aux));
                }
                r
            }
        }
    }
    /// RCL / RCR de plusieurs bits : routine ; `n` peut être nul (rien ne change).
    fn rot_carry(&mut self, k: usize, a: Value, n: Value, size: u32) -> Value {
        let c = self.cf();
        let c = self.b32(c);
        let c8 = self.b.ins().ishl_imm_u(c, 8);
        let arg = self.b.ins().bor(n, c8);
        let op = self.k32((k as u32) << 8 | size);
        // Drapeaux courants : OF gardé si le compte est nul.
        let of = self.cond(0);
        let of = self.b32(of);
        let of = self.b.ins().ishl_imm_u(of, 9);
        let arg = self.b.ins().bor(arg, of);
        let x = self.helper(H_SHIFT, &[op, a, arg], I64);
        let r = self.b.ins().ireduce(I32, x);
        let f = self.b.ins().ushr_imm_u(x, 32);
        let f = self.b.ins().ireduce(I32, f);
        let cf = self.b.ins().band_imm_u(f, 1);
        let of = self.b.ins().ushr_imm_u(f, 11);
        let of = self.b.ins().band_imm_u(of, 1);
        self.set_cf_of(cf, of);
        r
    }
    /// Décalage par CL.
    fn shift_var(&mut self, k: usize, a: Value, size: u32) -> Value {
        let cl = self.get32(ECX);
        let n = self.b.ins().band_imm_u(cl, 31);
        if k == 2 || k == 3 {
            return self.rot_carry(k, a, n, size);
        }
        let bits = 8 * size;
        let r = match k {
            0 | 1 => {
                let t = self.narrow(a, size);
                let s = self.narrow(n, size);
                let r = if k == 0 { self.b.ins().rotl(t, s) } else { self.b.ins().rotr(t, s) };
                if size == 4 {
                    r
                } else {
                    self.b.ins().uextend(I32, r)
                }
            }
            4 | 6 => {
                let t = self.b.ins().ishl(a, n);
                self.mask(t, size)
            }
            5 => self.b.ins().ushr(a, n),
            _ => {
                let s = self.sext(a, size);
                let t = self.b.ins().sshr(s, n);
                self.mask(t, size)
            }
        };
        if self.live & ARITH == 0 || (k < 2 && self.live & (CF | OF) == 0) {
            return r;
        }
        let (r0, a0) = self.pair();
        let zero = self.b.ins().icmp_imm_s(IntCC::Equal, n, 0);
        let m = self.b.ins().ushr_imm_u(r, bits as i64 - 1);
        let m = self.b.ins().band_imm_u(m, 1);
        let l = self.b.ins().ushr_imm_u(r, bits as i64 - 2);
        let l = self.b.ins().band_imm_u(l, 1);
        let n1 = self.b.ins().iadd_imm_s(n, -1);
        let (res, aux);
        match k {
            0 | 1 => {
                let (cf, of) = if k == 0 {
                    let c = self.b.ins().band_imm_u(r, 1);
                    (c, self.b.ins().bxor(m, c))
                } else {
                    (m, self.b.ins().bxor(m, l))
                };
                let base = self.b.ins().band_imm_u(a0, 0x3FFF_FFFF);
                let x = self.b.ins().ishl_imm_u(cf, 31);
                let y = self.b.ins().bxor(cf, of);
                let y = self.b.ins().ishl_imm_u(y, 30);
                let t = self.b.ins().bor(x, y);
                aux = self.b.ins().bor(base, t);
                res = r0;
            }
            4 | 6 => {
                // Dernier bit sorti : bit (taille) de a << n (calcul sur 64 bits).
                let w = self.b.ins().uextend(I64, a);
                let w = self.b.ins().ishl(w, n);
                let w = self.b.ins().ushr_imm_u(w, bits as i64);
                let c = self.b.ins().ireduce(I32, w);
                let c = self.b.ins().ishl_imm_u(c, 31);
                let y = self.b.ins().ishl_imm_u(m, 30);
                aux = self.b.ins().bor(c, y);
                res = self.sext(r, size);
            }
            5 => {
                let c = self.b.ins().ushr(a, n1);
                let c = self.b.ins().band_imm_u(c, 1);
                let of = self.b.ins().bxor(m, l);
                let lo = self.b.ins().bxor(c, of);
                let x = self.b.ins().ishl_imm_u(c, 31);
                let y = self.b.ins().ishl_imm_u(lo, 30);
                aux = self.b.ins().bor(x, y);
                res = self.sext(r, size);
            }
            _ => {
                let s = self.sext(a, size);
                let c = self.b.ins().sshr(s, n1);
                let c = self.b.ins().band_imm_u(c, 1);
                let x = self.b.ins().ishl_imm_u(c, 31);
                let y = self.b.ins().ishl_imm_u(c, 30);
                aux = self.b.ins().bor(x, y);
                res = self.sext(r, size);
            }
        }
        let res = self.b.ins().select(zero, r0, res);
        let aux = self.b.ins().select(zero, a0, aux);
        self.set_fl(Fl::Pair(res, aux));
        r
    }
    fn imul2(&mut self, a: Value, b: Value, v: u32) -> Value {
        let (sa, sb) = (self.sext(a, v), self.sext(b, v));
        if self.live & ARITH == 0 {
            let r = self.b.ins().imul(sa, sb);
            return self.mask(r, v);
        }
        let (x, y) = (self.b.ins().sextend(I64, sa), self.b.ins().sextend(I64, sb));
        let p = self.b.ins().imul(x, y);
        let lo = self.b.ins().ireduce(I32, p);
        let r = self.mask(lo, v);
        let s = self.sext(r, v);
        let s64 = self.b.ins().sextend(I64, s);
        let over = self.b.ins().icmp(IntCC::NotEqual, p, s64);
        let over = self.b32(over);
        let aux = self.b.ins().ishl_imm_u(over, 31);
        self.set_fl(Fl::Pair(s, aux));
        r
    }

    /// Une instruction qui n'est pas un saut direct.
    fn insn(&mut self, i: &Insn) {
        let v = i.vsize();
        let bw = if i.op & 1 == 0 { 1 } else { v };
        match i.op {
            0x00..=0x3F if i.op & 7 < 6 => {
                let k = i.op >> 3;
                match i.op & 7 {
                    0 | 1 => {
                        // XOR r, r : zéro sans lire r.
                        let (a, m) = self.rm(i, bw);
                        let b = self.get(i.reg(), bw);
                        let (before, fd) = (self.fl, self.fl_dirty);
                        if let Some(r) = self.alu(k, a, b, bw) {
                            self.commit_rm(i, bw, m, r, before, fd);
                        }
                    }
                    2 | 3 => {
                        let (b, _) = self.rm(i, bw);
                        let a = self.get(i.reg(), bw);
                        if let Some(r) = self.alu(k, a, b, bw) {
                            self.set(i.reg(), bw, r);
                        }
                    }
                    _ => {
                        let a = self.get(EAX, bw);
                        let b = self.k32(i.imm);
                        if let Some(r) = self.alu(k, a, b, bw) {
                            self.set(EAX, bw, r);
                        }
                    }
                }
            }
            0x80..=0x83 => {
                let (a, m) = self.rm(i, bw);
                let imm = match bw {
                    1 => i.imm & 0xFF,
                    2 => i.imm & 0xFFFF,
                    _ => i.imm,
                };
                let b = self.k32(imm);
                let (before, fd) = (self.fl, self.fl_dirty);
                if let Some(r) = self.alu(i.reg() as u16, a, b, bw) {
                    self.commit_rm(i, bw, m, r, before, fd);
                }
            }
            0x40..=0x4F => {
                let r = (i.op & 7) as usize;
                let a = self.get(r, v);
                let x = self.incdec(a, i.op >= 0x48, v);
                self.set(r, v, x);
            }
            0x50..=0x57 => {
                let x = self.get((i.op & 7) as usize, v);
                self.push(v, x);
            }
            0x58..=0x5F => {
                let sp = self.get32(ESP);
                let x = self.load(sp, v);
                let n = self.b.ins().iadd_imm_s(sp, v as i64);
                self.set32(ESP, n);
                self.set((i.op & 7) as usize, v, x);
            }
            0x68 | 0x6A => {
                let x = self.k32(if v == 2 { i.imm & 0xFFFF } else { i.imm });
                self.push(v, x);
            }
            0x69 | 0x6B => {
                let (a, _) = self.rm(i, v);
                let b = self.k32(i.imm);
                let r = self.imul2(a, b, v);
                self.set(i.reg(), v, r);
            }
            0x1AF => {
                let (b, _) = self.rm(i, v);
                let a = self.get(i.reg(), v);
                let r = self.imul2(a, b, v);
                self.set(i.reg(), v, r);
            }
            0x84 | 0x85 => {
                let (a, _) = self.rm(i, bw);
                let b = self.get(i.reg(), bw);
                self.alu(4, a, b, bw);
            }
            0xA8 | 0xA9 => {
                let a = self.get(EAX, bw);
                let b = self.k32(i.imm);
                self.alu(4, a, b, bw);
            }
            0x86 | 0x87 => {
                let (a, m) = self.rm(i, bw);
                let b = self.get(i.reg(), bw);
                self.set_rm(i, bw, m, b);
                self.set(i.reg(), bw, a);
            }
            0x88 | 0x89 => {
                let x = self.get(i.reg(), bw);
                let m = if i.is_mem() { Some(self.ea(i)) } else { None };
                self.set_rm(i, bw, m, x);
            }
            0x8A | 0x8B => {
                let (x, _) = self.rm(i, bw);
                self.set(i.reg(), bw, x);
            }
            0x8D => {
                let a = self.lea(i);
                let a = self.mask(a, v);
                self.set(i.reg(), v, a);
            }
            0x8F => {
                let sp = self.get32(ESP);
                let x = self.load(sp, v);
                if i.is_mem() {
                    let a = self.ea(i);
                    self.store(a, v, x);
                    let n = self.b.ins().iadd_imm_s(sp, v as i64);
                    self.set32(ESP, n);
                } else {
                    let n = self.b.ins().iadd_imm_s(sp, v as i64);
                    self.set32(ESP, n);
                    self.set(i.rm(), v, x);
                }
            }
            0x90 => {}
            0x91..=0x97 => {
                let r = (i.op & 7) as usize;
                let (a, b) = (self.get(EAX, v), self.get(r, v));
                self.set(EAX, v, b);
                self.set(r, v, a);
            }
            0x98 => {
                let a = self.get32(EAX);
                if i.o16 {
                    let x = self.sext(a, 1);
                    let x = self.mask(x, 2);
                    self.set(EAX, 2, x);
                } else {
                    let x = self.sext(a, 2);
                    self.set32(EAX, x);
                }
            }
            0x99 => {
                let a = self.get(EAX, v);
                let s = self.sext(a, v);
                let d = self.b.ins().sshr_imm_u(s, 31);
                let d = self.mask(d, v);
                self.set(EDX, v, d);
            }
            0x9E => {
                let ah = self.get(4, 1);
                let of = self.cond(0);
                let of = self.b32(of);
                let of = self.b.ins().ishl_imm_u(of, 11);
                let f = self.b.ins().bor(ah, of);
                self.set_flag_bits(f);
            }
            0x9F => {
                let f = self.flag_bits();
                let f = self.b.ins().band_imm_u(f, 0xD5);
                let f = self.b.ins().bor_imm_u(f, 2);
                self.set(4, 1, f);
            }
            0xA0 | 0xA1 => {
                let a = self.ea(i);
                let x = self.load(a, bw);
                self.set(EAX, bw, x);
            }
            0xA2 | 0xA3 => {
                let a = self.ea(i);
                let x = self.get(EAX, bw);
                self.store(a, bw, x);
            }
            0xA4 | 0xA5 | 0xAA..=0xAD if i.rep == 0 && !i.a16 => {
                let fl = self.ld32(o::EFLAGS);
                let d = self.b.ins().band_imm_u(fl, DF as i64);
                let d = self.b.ins().ushr_imm_u(d, 9);
                // +taille ou −taille.
                let s = self.k32(1);
                let s = self.b.ins().isub(s, d);
                let step = self.b.ins().imul_imm_s(s, bw as i64);
                let (si, di) = (self.get32(ESI), self.get32(EDI));
                match i.op {
                    0xA4 | 0xA5 => {
                        let a = self.seg(si, i.seg);
                        let x = self.load(a, bw);
                        self.store(di, bw, x);
                        let n = self.b.ins().iadd(si, step);
                        self.set32(ESI, n);
                        let n = self.b.ins().iadd(di, step);
                        self.set32(EDI, n);
                    }
                    0xAA | 0xAB => {
                        let x = self.get(EAX, bw);
                        self.store(di, bw, x);
                        let n = self.b.ins().iadd(di, step);
                        self.set32(EDI, n);
                    }
                    _ => {
                        let a = self.seg(si, i.seg);
                        let x = self.load(a, bw);
                        let n = self.b.ins().iadd(si, step);
                        self.set32(ESI, n);
                        self.set(EAX, bw, x);
                    }
                }
            }
            0xB0..=0xB7 => {
                let x = self.k32(i.imm);
                self.set((i.op & 7) as usize, 1, x);
            }
            0xB8..=0xBF => {
                let x = self.k32(i.imm);
                self.set((i.op & 7) as usize, v, x);
            }
            0xC0 | 0xC1 | 0xD0 | 0xD1 => {
                let n = if i.op < 0xD0 { i.imm & 31 } else { 1 };
                let (a, m) = self.rm(i, bw);
                let (before, fd) = (self.fl, self.fl_dirty);
                let r = if n == 0 { a } else { self.shift(i.reg(), a, n, bw) };
                self.commit_rm(i, bw, m, r, before, fd);
            }
            0xD2 | 0xD3 => {
                let (a, m) = self.rm(i, bw);
                let (before, fd) = (self.fl, self.fl_dirty);
                let r = self.shift_var(i.reg(), a, bw);
                self.commit_rm(i, bw, m, r, before, fd);
            }
            0xC2 | 0xC3 => {
                let sp = self.get32(ESP);
                let t = self.load(sp, v);
                let n = self.b.ins().iadd_imm_s(sp, (v + i.imm) as i64);
                self.set32(ESP, n);
                self.jump_dyn(t);
            }
            0xC6 | 0xC7 => {
                let x = self.k32(if bw == 2 { i.imm & 0xFFFF } else { i.imm });
                let m = if i.is_mem() { Some(self.ea(i)) } else { None };
                self.set_rm(i, bw, m, x);
            }
            0xC9 => {
                let bp = self.get32(EBP);
                let x = self.load(bp, v);
                let n = self.b.ins().iadd_imm_s(bp, v as i64);
                self.set32(ESP, n);
                self.set(EBP, v, x);
            }
            0xD6 => {
                let c = self.cf();
                let c = self.b32(c);
                let x = self.b.ins().imul_imm_s(c, 0xFF);
                self.set(EAX, 1, x);
            }
            0xD7 => {
                let al = self.get(EAX, 1);
                let bx = self.get32(EBX);
                let mut a = self.b.ins().iadd(bx, al);
                if i.a16 {
                    a = self.b.ins().band_imm_u(a, 0xFFFF);
                }
                let a = self.seg(a, i.seg);
                let x = self.load(a, 1);
                self.set(EAX, 1, x);
            }
            0xE8 => {
                let t = self.k32(target(i, self.pc));
                let r = self.k32(if v == 2 { self.next & 0xFFFF } else { self.next });
                self.push(v, r);
                self.jump_dyn(t);
            }
            0xF5 => {
                let c = self.cf();
                let c = self.b.ins().bxor_imm_u(c, 1);
                self.set_cf(c);
            }
            0xF8 | 0xF9 => {
                let c = self.b.ins().iconst(I8, (i.op & 1) as i64);
                self.set_cf(c);
            }
            0xFA..=0xFD => {
                let bit = if i.op < 0xFC { IF } else { DF };
                let f = self.ld32(o::EFLAGS);
                let f = if i.op & 1 == 0 { self.b.ins().band_imm_u(f, !bit as i64) } else { self.b.ins().bor_imm_u(f, bit as i64) };
                self.st32(o::EFLAGS, f);
            }
            0xF6 | 0xF7 => self.grp3(i, bw),
            0xFE | 0xFF => match i.reg() {
                0 | 1 => {
                    let (a, m) = self.rm(i, bw);
                    let (before, fd) = (self.fl, self.fl_dirty);
                    let r = self.incdec(a, i.reg() == 1, bw);
                    self.commit_rm(i, bw, m, r, before, fd);
                }
                2 => {
                    let (t, _) = self.rm(i, v);
                    let r = self.k32(if v == 2 { self.next & 0xFFFF } else { self.next });
                    self.push(v, r);
                    self.jump_dyn(t);
                }
                4 => {
                    let (t, _) = self.rm(i, v);
                    self.jump_dyn(t);
                }
                6 => {
                    let (x, _) = self.rm(i, v);
                    self.push(v, x);
                }
                _ => self.rare(i),
            },
            0x108 | 0x109 | 0x10D | 0x118..=0x11F => {}
            0x140..=0x14F => {
                let (x, _) = self.rm(i, v);
                let old = self.get(i.reg(), v);
                let c = self.cond(i.op as u32 & 15);
                let r = self.b.ins().select(c, x, old);
                self.set(i.reg(), v, r);
            }
            0x190..=0x19F => {
                let c = self.cond(i.op as u32 & 15);
                let c = self.b32(c);
                let m = if i.is_mem() { Some(self.ea(i)) } else { None };
                self.set_rm(i, 1, m, c);
            }
            0x1A3 | 0x1AB | 0x1B3 | 0x1BB | 0x1BA => self.bits(i, v),
            0x1A4 | 0x1A5 | 0x1AC | 0x1AD => {
                let (a, m) = self.rm(i, v);
                let b = self.get(i.reg(), v);
                let left = i.op < 0x1A8;
                let n = if i.op & 1 == 0 {
                    self.k32(i.imm & 31)
                } else {
                    let c = self.get32(ECX);
                    self.b.ins().band_imm_u(c, 31)
                };
                let (before, fd) = (self.fl, self.fl_dirty);
                if i.op & 1 == 0 && v == 4 && i.imm & 31 != 0 {
                    let k = (i.imm & 31) as i64;
                    let (x, y) = if left { (self.b.ins().ishl_imm_u(a, k), self.b.ins().ushr_imm_u(b, 32 - k)) } else { (self.b.ins().ushr_imm_u(a, k), self.b.ins().ishl_imm_u(b, 32 - k)) };
                    let r = self.b.ins().bor(x, y);
                    if self.live & ARITH != 0 {
                        let c = if left { self.b.ins().ushr_imm_u(a, 32 - k) } else { self.b.ins().ushr_imm_u(a, k - 1) };
                        let c = self.b.ins().band_imm_u(c, 1);
                        // OF = changement de signe ; bit 30 = CF ^ OF.
                        let of = self.b.ins().bxor(r, a);
                        let of = self.b.ins().ushr_imm_u(of, 31);
                        let lo = self.b.ins().bxor(c, of);
                        let x = self.b.ins().ishl_imm_u(c, 31);
                        let y = self.b.ins().ishl_imm_u(lo, 30);
                        let aux = self.b.ins().bor(x, y);
                        self.set_fl(Fl::Pair(r, aux));
                    }
                    self.commit_rm(i, v, m, r, before, fd);
                } else {
                    let f0 = self.flag_bits();
                    let k = self.k32(v << 4 | left as u32);
                    let nn = self.b.ins().ishl_imm_u(n, 16);
                    let k = self.b.ins().bor(k, nn);
                    let b64 = self.b.ins().uextend(I64, b);
                    let f64_ = self.b.ins().uextend(I64, f0);
                    let f64_ = self.b.ins().ishl_imm_u(f64_, 32);
                    let arg = self.b.ins().bor(b64, f64_);
                    let x = self.helper(H_SHIFT2, &[k, a, arg], I64);
                    let r = self.b.ins().ireduce(I32, x);
                    let f = self.b.ins().ushr_imm_u(x, 32);
                    let f = self.b.ins().ireduce(I32, f);
                    self.set_flag_bits(f);
                    self.commit_rm(i, v, m, r, before, fd);
                }
            }
            0x1B0 | 0x1B1 => {
                let (a, m) = self.rm(i, bw);
                let acc = self.get(EAX, bw);
                let x = self.get(i.reg(), bw);
                let (before, fd) = (self.fl, self.fl_dirty);
                self.alu(7, acc, a, bw);
                let eq = self.b.ins().icmp(IntCC::Equal, acc, a);
                let w = self.b.ins().select(eq, x, a);
                // La destination d'abord : une faute laisse l'accumulateur.
                self.commit_rm(i, bw, m, w, before, fd);
                // CMPXCHG AL, … : la destination registre peut être l'accumulateur lui-même.
                if m.is_none() && i.rm() == EAX {
                    return;
                }
                if bw == 1 && m.is_none() && i.rm() == 4 {
                    let cur = self.get(EAX, 1);
                    let n = self.b.ins().select(eq, cur, a);
                    self.set(EAX, 1, n);
                    return;
                }
                let n = self.b.ins().select(eq, acc, a);
                self.set(EAX, bw, n);
            }
            0x1B6 | 0x1B7 => {
                let s = if i.op == 0x1B6 { 1 } else { 2 };
                let (x, _) = self.rm(i, s);
                self.set(i.reg(), v, x);
            }
            0x1BE | 0x1BF => {
                let s = if i.op == 0x1BE { 1 } else { 2 };
                let (x, _) = self.rm(i, s);
                let x = self.sext(x, s);
                let x = self.mask(x, v);
                self.set(i.reg(), v, x);
            }
            0x1BC | 0x1BD => {
                let (x, _) = self.rm(i, v);
                let old = self.get(i.reg(), v);
                let n = if i.op == 0x1BC {
                    self.b.ins().ctz(x)
                } else {
                    let z = self.b.ins().clz(x);
                    let k = self.k32(31);
                    self.b.ins().isub(k, z)
                };
                let z = self.b.ins().icmp_imm_s(IntCC::Equal, x, 0);
                let r = self.b.ins().select(z, old, n);
                self.set_fl(Fl::Logic(x, v));
                self.set(i.reg(), v, r);
            }
            0x1C0 | 0x1C1 => {
                let (a, m) = self.rm(i, bw);
                let b = self.get(i.reg(), bw);
                let (before, fd) = (self.fl, self.fl_dirty);
                let r = self.alu(0, a, b, bw).unwrap();
                if m.is_some() {
                    self.commit_rm(i, bw, m, r, before, fd);
                    self.set(i.reg(), bw, a);
                } else {
                    self.set(i.reg(), bw, a);
                    self.set(i.rm(), bw, r);
                }
            }
            0x1C8..=0x1CF => {
                let r = (i.op & 7) as usize;
                if i.o16 {
                    let z = self.k32(0);
                    self.set(r, 2, z);
                } else {
                    let x = self.get32(r);
                    let x = self.b.ins().bswap(x);
                    self.set32(r, x);
                }
            }
            0xD8..=0xDF => self.x87(i),
            0x9B => {
                // FWAIT : rien si les exceptions sont masquées.
                if self.mode.fslow {
                    let z = self.k32(0);
                    self.exec_fp(i, z);
                }
            }
            _ if is_mmx(i) => self.mmx(i),
            _ if is_sse(i) => self.sse(i),
            _ => self.rare(i),
        }
    }
    /// Instruction rare : routine ; sortie si elle finit le bloc.
    fn rare(&mut self, i: &Insn) {
        let ea = self.ea(i);
        self.exec(i, ea);
        if ends_block(i) {
            // L'adresse suivante est dans l'état.
            self.count += 1;
            self.end_bb();
            let t = self.ld32(o::EIP);
            self.chain(t);
            self.done = true;
        }
    }
    fn jump_dyn(&mut self, t: Value) {
        self.count += 1;
        self.live = ARITH;
        self.end_bb();
        self.chain(t);
        self.done = true;
    }
    /// Écrit la destination ; en mémoire, une faute doit voir les drapeaux d'avant.
    fn commit_rm(&mut self, i: &Insn, size: u32, m: Option<Value>, r: Value, before: Fl, fd: bool) {
        match m {
            Some(a) => {
                let (after, d) = (self.fl, self.fl_dirty);
                self.fl = before;
                self.fl_dirty = fd;
                self.store(a, size, r);
                self.fl = after;
                self.fl_dirty = d;
            }
            None => self.set(i.rm(), size, r),
        }
    }
    fn bits(&mut self, i: &Insn, v: u32) {
        let (k, off) = if i.op == 0x1BA { (i.reg() as u32 & 3, self.k32(i.imm & (8 * v - 1))) } else { (i.op as u32 >> 3 & 3, self.get(i.reg(), v)) };
        let bit = self.b.ins().band_imm_u(off, 8 * v as i64 - 1);
        let (a, m) = if i.is_mem() {
            let mut at = self.ea(i);
            if i.op != 0x1BA {
                let s = self.sext(off, v);
                let s = self.b.ins().sshr_imm_u(s, if v == 4 { 5 } else { 4 });
                let s = self.b.ins().imul_imm_s(s, v as i64);
                at = self.b.ins().iadd(at, s);
            }
            (self.load(at, v), Some(at))
        } else {
            (self.get(i.rm(), v), None)
        };
        let t = self.b.ins().ushr(a, bit);
        let c = self.b.ins().band_imm_u(t, 1);
        let c8 = self.b.ins().ireduce(I8, c);
        if k != 0 {
            let one = self.k32(1);
            let mask = self.b.ins().ishl(one, bit);
            let r = match k {
                1 => self.b.ins().bor(a, mask),
                2 => self.b.ins().band_not(a, mask),
                _ => self.b.ins().bxor(a, mask),
            };
            self.set_rm(i, v, m, r);
        }
        self.set_cf(c8);
    }
    fn grp3(&mut self, i: &Insn, s: u32) {
        let (a, m) = self.rm(i, s);
        let bits = 8 * s;
        match i.reg() {
            0 | 1 => {
                let b = self.k32(i.imm);
                self.alu(4, a, b, s);
            }
            2 => {
                let r = self.b.ins().bnot(a);
                let r = self.mask(r, s);
                self.set_rm(i, s, m, r);
            }
            3 => {
                let z = self.k32(0);
                let (before, fd) = (self.fl, self.fl_dirty);
                let r = self.alu(5, z, a, s).unwrap();
                self.commit_rm(i, s, m, r, before, fd);
            }
            k @ (4 | 5) => {
                let x = self.get(EAX, s);
                let (x, y) = if k == 4 {
                    (self.b.ins().uextend(I64, x), self.b.ins().uextend(I64, a))
                } else {
                    let (p, q) = (self.sext(x, s), self.sext(a, s));
                    (self.b.ins().sextend(I64, p), self.b.ins().sextend(I64, q))
                };
                let p = self.b.ins().imul(x, y);
                let lo32 = self.b.ins().ireduce(I32, p);
                let lo = self.mask(lo32, s);
                let hi = self.b.ins().ushr_imm_u(p, bits as i64);
                let hi = self.b.ins().ireduce(I32, hi);
                let hi = self.mask(hi, s);
                if s == 1 {
                    let w = self.mask(lo32, 2);
                    self.set(EAX, 2, w);
                } else {
                    self.set(EAX, s, lo);
                    self.set(EDX, s, hi);
                }
                if self.live & ARITH != 0 {
                    let sl = self.sext(lo, s);
                    let over = if k == 4 {
                        self.b.ins().icmp_imm_s(IntCC::NotEqual, hi, 0)
                    } else {
                        let w = self.b.ins().sextend(I64, sl);
                        self.b.ins().icmp(IntCC::NotEqual, p, w)
                    };
                    let over = self.b32(over);
                    let aux = self.b.ins().ishl_imm_u(over, 31);
                    self.set_fl(Fl::Pair(sl, aux));
                }
            }
            k => {
                let n = match s {
                    1 => {
                        let x = self.get(EAX, 2);
                        if k == 6 {
                            self.b.ins().uextend(I64, x)
                        } else {
                            let x = self.sext(x, 2);
                            self.b.ins().sextend(I64, x)
                        }
                    }
                    2 => {
                        let (l, h) = (self.get(EAX, 2), self.get(EDX, 2));
                        let h = self.b.ins().ishl_imm_u(h, 16);
                        let x = self.b.ins().bor(l, h);
                        if k == 6 {
                            self.b.ins().uextend(I64, x)
                        } else {
                            self.b.ins().sextend(I64, x)
                        }
                    }
                    _ => {
                        let (l, h) = (self.get32(EAX), self.get32(EDX));
                        let l = self.b.ins().uextend(I64, l);
                        let h = self.b.ins().uextend(I64, h);
                        let h = self.b.ins().ishl_imm_u(h, 32);
                        self.b.ins().bor(l, h)
                    }
                };
                let z = self.b.ins().icmp_imm_s(IntCC::Equal, a, 0);
                self.fault_if(z, EXC_DE);
                let (q, r);
                if k == 6 {
                    let d = self.b.ins().uextend(I64, a);
                    q = self.b.ins().udiv(n, d);
                    let t = self.b.ins().imul(q, d);
                    r = self.b.ins().isub(n, t);
                    let h = self.b.ins().ushr_imm_u(q, bits as i64);
                    let over = self.b.ins().icmp_imm_s(IntCC::NotEqual, h, 0);
                    self.fault_if(over, EXC_DE);
                } else {
                    let d = self.sext(a, s);
                    let d = self.b.ins().sextend(I64, d);
                    if s == 4 {
                        let x = self.b.ins().icmp_imm_s(IntCC::Equal, n, i64::MIN);
                        let y = self.b.ins().icmp_imm_s(IntCC::Equal, d, -1);
                        let c = self.b.ins().band(x, y);
                        self.fault_if(c, EXC_DE);
                    }
                    q = self.b.ins().sdiv(n, d);
                    let t = self.b.ins().imul(q, d);
                    r = self.b.ins().isub(n, t);
                    let l = self.b.ins().ireduce(I32, q);
                    let l = self.mask(l, s);
                    let l = self.sext(l, s);
                    let l = self.b.ins().sextend(I64, l);
                    let over = self.b.ins().icmp(IntCC::NotEqual, l, q);
                    self.fault_if(over, EXC_DE);
                }
                let (q, r) = (self.b.ins().ireduce(I32, q), self.b.ins().ireduce(I32, r));
                if s == 1 {
                    let (q, r) = (self.mask(q, 1), self.mask(r, 1));
                    let h = self.b.ins().ishl_imm_u(r, 8);
                    let w = self.b.ins().bor(h, q);
                    self.set(EAX, 2, w);
                } else {
                    let (q, r) = (self.mask(q, s), self.mask(r, s));
                    self.set(EAX, s, q);
                    self.set(EDX, s, r);
                }
            }
        }
    }

    // --- x87 ---
    fn fp(&self, i: usize) -> usize {
        (self.f.top as usize + i) & 7
    }
    /// Écrit dans l'état ce que le bloc sait de la pile x87.
    fn f_spill(&mut self) {
        if !self.f.on {
            return;
        }
        let mut mask = 0u32;
        for p in 0..8 {
            if let Some(Fv { v, dirty: true, .. }) = self.f.c[p] {
                if self.f.tag[p] != Tag::Empty {
                    self.b.ins().store(FL, v, self.ctx, o::FD + 8 * p as i32);
                    mask |= 1 << p;
                }
            }
        }
        if mask != 0 {
            let d = self.ld32(o::FDBL);
            let d = self.b.ins().bor_imm_u(d, mask as i64);
            self.st32(o::FDBL, d);
        }
        if self.f.set | self.f.clear != 0 {
            let x = self.ld32(o::FVALID);
            let keep = !((self.f.set | self.f.clear) as u32);
            let x = self.b.ins().band_imm_u(x, (keep & 0xFF) as i64);
            let x = self.b.ins().bor_imm_u(x, self.f.set as i64);
            self.st32(o::FVALID, x);
        }
        if self.f.top_dirty {
            let t = self.k32(self.f.top as u32);
            self.st32(o::FTOP, t);
        }
    }
    /// L'état fait foi (après `f_spill`).
    fn f_forget(&mut self) {
        let top = self.f.top;
        self.f = Fp { on: self.f.on, top, top_dirty: false, tag: [Tag::Unknown; 8], set: 0, clear: 0, c: [None; 8], ready: None };
    }
    fn slow_if(&mut self, cond: Value) {
        self.exit_code_if(cond, EXIT_SLOW);
    }
    /// Valeur double du registre physique `p` ; sortie lente s'il est vide ou non représentable.
    fn f_get(&mut self, p: usize) -> Fv {
        self.f.on = true;
        if self.f.tag[p] == Tag::Empty {
            let c = self.b.ins().iconst(I8, 1);
            self.slow_if(c);
            let z = self.b.ins().f64const(0.0);
            return Fv { v: z, dirty: false, is24: false };
        }
        if let Some(v) = self.f.c[p] {
            return v;
        }
        let r = match self.f.ready {
            Some(r) => r,
            None => {
                let a = self.ld32(o::FVALID);
                let b = self.ld32(o::FDBL);
                let r = self.b.ins().band(a, b);
                self.f.ready = Some(r);
                r
            }
        };
        let bit = self.b.ins().band_imm_u(r, 1 << p);
        let (slow, cont) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(slow);
        self.b.ins().brif(bit, cont, &[], slow, &[]);
        self.enter(slow);
        let k = self.k32(p as u32);
        let ok = self.helper(H_TODBL, &[k], I32);
        let bad = self.b.ins().icmp_imm_s(IntCC::Equal, ok, 0);
        self.slow_if(bad);
        self.b.ins().jump(cont, &[]);
        self.enter(cont);
        let v = self.b.ins().load(F64, FL, self.ctx, o::FD + 8 * p as i32);
        let f = Fv { v, dirty: false, is24: false };
        self.f.c[p] = Some(f);
        self.f.tag[p] = Tag::Full;
        f
    }
    fn f_put(&mut self, p: usize, v: Value, is24: bool) {
        self.f.on = true;
        self.f.c[p] = Some(Fv { v, dirty: true, is24 });
        self.f.tag[p] = Tag::Full;
        self.f.set |= 1 << p;
        self.f.clear &= !(1 << p);
    }
    fn f_pop(&mut self) {
        let p = self.fp(0);
        self.f.tag[p] = Tag::Empty;
        self.f.clear |= 1 << p;
        self.f.set &= !(1 << p);
        self.f.c[p] = None;
        self.f.top = (self.f.top + 1) & 7;
        self.f.top_dirty = true;
    }
    /// Place pour empiler : sortie lente si le registre n'est pas vide.
    fn f_room(&mut self) {
        self.f.on = true;
        let p = (self.f.top as usize + 7) & 7;
        match self.f.tag[p] {
            Tag::Empty => {}
            Tag::Full => {
                let c = self.b.ins().iconst(I8, 1);
                self.slow_if(c);
            }
            Tag::Unknown => {
                let a = self.ld32(o::FVALID);
                let x = self.b.ins().band_imm_u(a, 1 << p);
                self.slow_if(x);
                self.f.tag[p] = Tag::Empty;
            }
        }
    }
    fn f_push(&mut self, v: Value, is24: bool) {
        self.f.top = (self.f.top + 7) & 7;
        self.f.top_dirty = true;
        let p = self.fp(0);
        self.f_put(p, v, is24);
    }
    /// Efface C1 (et `more`) du mot d'état.
    fn f_sw(&mut self, clear: u32, set: Option<Value>) {
        let s = self.ld32(o::FSW);
        let mut s = self.b.ins().band_imm_u(s, !(clear | fpu::C1) as i64 & 0xFFFF_FFFF);
        if let Some(x) = set {
            s = self.b.ins().bor(s, x);
        }
        self.st32(o::FSW, s);
    }
    /// Vrai (I8) si le double n'est ni infini, ni NaN, ni dénormal non nul.
    fn f_odd(&mut self, v: Value) -> Value {
        let b = self.b.ins().bitcast(I64, MemFlagsData::new(), v);
        let t = self.b.ins().ishl_imm_u(b, 1);
        // Nul : accepté.
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, t, 0);
        let m = self.k64(1 << 53);
        let t2 = self.b.ins().isub(t, m);
        let lim = self.k64(0xFFE0_0000_0000_0000 - (1 << 53));
        let odd = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, t2, lim);
        self.b.ins().band_not(odd, z)
    }
    fn f_load32(&mut self, bits: Value) -> Value {
        // Dénormal, infini ou NaN : voie lente (drapeaux).
        let t = self.b.ins().ishl_imm_u(bits, 1);
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, t, 0);
        let t2 = self.b.ins().iadd_imm_s(t, -(1 << 24));
        let odd = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, t2, 0xFF00_0000 - (1 << 24));
        let bad = self.b.ins().band_not(odd, z);
        self.slow_if(bad);
        let f = self.b.ins().bitcast(F32, MemFlagsData::new(), bits);
        self.b.ins().fpromote(F64, f)
    }
    fn f_load64(&mut self, bits: Value) -> Value {
        let f = self.b.ins().bitcast(F64, MemFlagsData::new(), bits);
        let bad = self.f_odd(f);
        self.slow_if(bad);
        f
    }
    fn f_int64(&mut self, x: Value) -> Value {
        let f = self.b.ins().fcvt_from_sint(F64, x);
        let back = self.b.ins().fcvt_to_sint_sat(I64, f);
        let bad = self.b.ins().icmp(IntCC::NotEqual, back, x);
        // 2^63 arrondi : le retour saturé peut coïncider.
        let m = self.k64(i64::MAX as u64);
        let edge = self.b.ins().icmp(IntCC::Equal, x, m);
        let bad = self.b.ins().bor(bad, edge);
        self.slow_if(bad);
        f
    }
    /// Opération arithmétique `k` (champ reg) : a op b, résultat arrondi selon la précision ; None : pas
    /// sur la voie rapide.
    fn f_arith(&mut self, k: usize, a: Fv, b: Fv) -> Value {
        let (x, y) = match k {
            5 | 7 => (b, a),
            _ => (a, b),
        };
        let pc24 = self.mode.ctl & 3 == 0;
        if pc24 {
            for q in [x, y] {
                if !q.is24 {
                    let d = self.b.ins().fdemote(F32, q.v);
                    let u = self.b.ins().fpromote(F64, d);
                    let ne = self.b.ins().fcmp(FloatCC::NotEqual, u, q.v);
                    self.slow_if(ne);
                }
            }
        }
        let mut r = match k {
            0 => self.b.ins().fadd(x.v, y.v),
            1 => self.b.ins().fmul(x.v, y.v),
            4 | 5 => self.b.ins().fsub(x.v, y.v),
            _ => self.b.ins().fdiv(x.v, y.v),
        };
        if pc24 {
            r = self.f_round24(r);
        }
        let exact_zero = match k {
            0 | 4 | 5 => None,
            1 => Some((x.v, Some(y.v))),
            _ => Some((x.v, None)),
        };
        self.f_check(r, exact_zero, pc24);
        r
    }
    /// Arrondi à 24 bits (résultat hors des normaux simples : voie lente).
    fn f_round24(&mut self, r: Value) -> Value {
        let d = self.b.ins().fdemote(F32, r);
        let u = self.b.ins().fpromote(F64, d);
        let b = self.b.ins().bitcast(I32, MemFlagsData::new(), d);
        let t = self.b.ins().ishl_imm_u(b, 1);
        let t2 = self.b.ins().iadd_imm_s(t, -(1 << 24));
        let odd = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, t2, 0xFF00_0000 - (1 << 24));
        // Nul exact admis (le résultat double est nul aussi).
        let z = self.b.ins().f64const(0.0);
        let nz = self.b.ins().fcmp(FloatCC::NotEqual, r, z);
        let bad = self.b.ins().band(odd, nz);
        self.slow_if(bad);
        u
    }
    /// Résultat normal (ou zéro exact), sinon voie lente.
    fn f_check(&mut self, r: Value, zero: Option<(Value, Option<Value>)>, pc24: bool) {
        let b = self.b.ins().bitcast(I64, MemFlagsData::new(), r);
        let t = self.b.ins().ishl_imm_u(b, 1);
        match zero {
            None => {
                let _ = pc24;
                let lim = self.k64(0xFFE0_0000_0000_0000);
                let bad = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, t, lim);
                self.slow_if(bad);
            }
            Some((x, y)) => {
                let m = self.k64(1 << 53);
                let t2 = self.b.ins().isub(t, m);
                let lim = self.k64(0xFFE0_0000_0000_0000 - (1 << 53));
                let odd = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, t2, lim);
                let (chk, go) = (self.b.create_block(), self.b.create_block());
                self.b.set_cold_block(chk);
                self.b.ins().brif(odd, chk, &[], go, &[]);
                self.enter(chk);
                let z = self.b.ins().f64const(0.0);
                let mut ok = self.b.ins().fcmp(FloatCC::Equal, x, z);
                if let Some(y) = y {
                    let q = self.b.ins().fcmp(FloatCC::Equal, y, z);
                    ok = self.b.ins().bor(ok, q);
                }
                let rz = self.b.ins().fcmp(FloatCC::Equal, r, z);
                let ok = self.b.ins().band(ok, rz);
                let bad = self.b.ins().bxor_imm_u(ok, 1);
                self.slow_if(bad);
                self.b.ins().jump(go, &[]);
                self.enter(go);
            }
        }
    }
    /// Arithmétique possible en double : arrondi au plus près, précision 53 ou 24 bits.
    fn f_fast(&self) -> bool {
        matches!(self.mode.ctl, 2 | 0)
    }
    fn f_compare(&mut self, a: Value, b: Value) {
        let lt = self.b.ins().fcmp(FloatCC::LessThan, a, b);
        let eq = self.b.ins().fcmp(FloatCC::Equal, a, b);
        let (lt, eq) = (self.b32(lt), self.b32(eq));
        let x = self.b.ins().ishl_imm_u(lt, 8);
        let y = self.b.ins().ishl_imm_u(eq, 14);
        let s = self.b.ins().bor(x, y);
        self.f_sw(fpu::C0 | fpu::C2 | fpu::C3, Some(s));
    }
    /// Instruction x87 par la routine exacte, `top` ajusté de `delta`.
    fn x87_slow(&mut self, i: &Insn) {
        let delta = x87_delta(i);
        let touches_flags = matches!(i.op, 0xDA | 0xDB | 0xDF) && !i.is_mem();
        let ax = i.op == 0xDF && i.modrm == 0xE0;
        self.f.on = true;
        let ea = self.ea(i);
        if touches_flags || ax {
            self.exec(i, ea);
        } else {
            self.exec_fp(i, ea);
        }
        self.f.top = (self.f.top as i32 + delta) as u8 & 7;
    }
    fn x87(&mut self, i: &Insn) {
        if self.mode.fslow {
            return self.x87_slow(i);
        }
        let k = i.reg();
        let n = i.rm();
        let st0 = self.fp(0);
        let fast = self.f_fast();
        if i.is_mem() {
            match (i.op, k) {
                (0xD8 | 0xDA | 0xDC | 0xDE, _) => {
                    if !fast && k != 2 && k != 3 {
                        return self.x87_slow(i);
                    }
                    let a = self.ea(i);
                    let (v, is24) = match i.op {
                        0xD8 => {
                            let x = self.load(a, 4);
                            (self.f_load32(x), true)
                        }
                        0xDC => {
                            let x = self.load64(a);
                            (self.f_load64(x), false)
                        }
                        0xDA => {
                            let x = self.load(a, 4);
                            (self.b.ins().fcvt_from_sint(F64, x), false)
                        }
                        _ => {
                            let x = self.load(a, 2);
                            let x = self.sext(x, 2);
                            (self.b.ins().fcvt_from_sint(F64, x), true)
                        }
                    };
                    let s = self.f_get(st0);
                    if k == 2 || k == 3 {
                        self.f_compare(s.v, v);
                        if k == 3 {
                            self.f_pop();
                        }
                    } else {
                        let r = self.f_arith(k, s, Fv { v, dirty: false, is24 });
                        self.f_sw(0, None);
                        self.f_put(st0, r, self.mode.ctl & 3 == 0);
                    }
                }
                (0xD9, 0) | (0xDD, 0) | (0xDB, 0) | (0xDF, 0) | (0xDF, 5) => {
                    let a = self.ea(i);
                    let (v, is24) = match (i.op, k) {
                        (0xD9, _) => {
                            let x = self.load(a, 4);
                            (self.f_load32(x), true)
                        }
                        (0xDD, _) => {
                            let x = self.load64(a);
                            (self.f_load64(x), false)
                        }
                        (0xDB, _) => {
                            let x = self.load(a, 4);
                            (self.b.ins().fcvt_from_sint(F64, x), false)
                        }
                        (_, 0) => {
                            let x = self.load(a, 2);
                            let x = self.sext(x, 2);
                            (self.b.ins().fcvt_from_sint(F64, x), true)
                        }
                        _ => {
                            let x = self.load64(a);
                            (self.f_int64(x), false)
                        }
                    };
                    self.f_room();
                    self.f_sw(0, None);
                    self.f_push(v, is24);
                }
                (0xD9, 2 | 3) => {
                    let s = self.f_get(st0);
                    if !s.is24 && self.mode.ctl >> 2 != 0 {
                        // Arrondi dirigé.
                        return self.x87_slow(i);
                    }
                    let d = self.b.ins().fdemote(F32, s.v);
                    let bits = self.b.ins().bitcast(I32, MemFlagsData::new(), d);
                    if !s.is24 {
                        // Débordement ou dénormal : drapeaux, voie lente.
                        let t = self.b.ins().ishl_imm_u(bits, 1);
                        let z = self.b.ins().f64const(0.0);
                        let nz = self.b.ins().fcmp(FloatCC::NotEqual, s.v, z);
                        let t2 = self.b.ins().iadd_imm_s(t, -(1 << 24));
                        let odd = self.b.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, t2, 0xFF00_0000 - (1 << 24));
                        let bad = self.b.ins().band(odd, nz);
                        self.slow_if(bad);
                    }
                    let a = self.ea(i);
                    self.store(a, 4, bits);
                    self.f_sw(0, None);
                    if k == 3 {
                        self.f_pop();
                    }
                }
                (0xDD, 2 | 3) => {
                    let s = self.f_get(st0);
                    // Dénormal du double (reste d'une soustraction) : UE, voie lente.
                    let bad = self.f_odd(s.v);
                    self.slow_if(bad);
                    let bits = self.b.ins().bitcast(I64, MemFlagsData::new(), s.v);
                    let a = self.ea(i);
                    self.store64(a, bits);
                    self.f_sw(0, None);
                    if k == 3 {
                        self.f_pop();
                    }
                }
                (0xDB, 2 | 3) | (0xDF, 2 | 3 | 7) => {
                    let s = self.f_get(st0);
                    let r = match self.mode.ctl >> 2 {
                        0 => self.b.ins().nearest(s.v),
                        1 => self.b.ins().floor(s.v),
                        2 => self.b.ins().ceil(s.v),
                        _ => self.b.ins().trunc(s.v),
                    };
                    let (ibits, lim) = match (i.op, k) {
                        (0xDB, _) => (4, 2147483648.0),
                        (_, 7) => (8, 9.2e18),
                        _ => (2, 32768.0),
                    };
                    // |r| < limite (−limite exacte : voie lente, sans gravité).
                    let ab = self.b.ins().fabs(r);
                    let l = self.b.ins().f64const(lim);
                    let ok = self.b.ins().fcmp(FloatCC::LessThan, ab, l);
                    let bad = self.b.ins().bxor_imm_u(ok, 1);
                    self.slow_if(bad);
                    let a = self.ea(i);
                    if ibits == 8 {
                        let x = self.b.ins().fcvt_to_sint_sat(I64, r);
                        self.store64(a, x);
                    } else {
                        let x = self.b.ins().fcvt_to_sint_sat(I32, r);
                        self.store(a, ibits, x);
                    }
                    self.f_sw(0, None);
                    if k != 2 {
                        self.f_pop();
                    }
                }
                (0xD9, 7) => {
                    let a = self.ea(i);
                    let w = self.ld32(o::FCW);
                    self.store(a, 2, w);
                }
                (0xDD, 7) => {
                    let a = self.ea(i);
                    let w = self.f_status();
                    self.store(a, 2, w);
                }
                (0xD9, 5) => {
                    // FLDCW : la région s'arrête après (le mode change).
                    let a = self.ea(i);
                    let w = self.load(a, 2);
                    let w = self.b.ins().band_imm_u(w, 0x1F7F);
                    let w = self.b.ins().bor_imm_u(w, 0x40);
                    // Exception démasquée en suspens : routine.
                    let nm = self.b.ins().bnot(w);
                    let sw = self.ld32(o::FSW);
                    let p = self.b.ins().band(sw, nm);
                    let p = self.b.ins().band_imm_u(p, 0x3F);
                    self.slow_if(p);
                    self.st32(o::FCW, w);
                }
                _ => self.x87_slow(i),
            }
            return;
        }
        match (i.op, k) {
            (0xD8, 2 | 3) | (0xDC, 2 | 3) | (0xDD, 4 | 5) => {
                let a = self.f_get(st0);
                let p = self.fp(n);
                let b = self.f_get(p);
                self.f_compare(a.v, b.v);
                if k & 1 != 0 {
                    self.f_pop();
                }
            }
            (0xDE, 2) => {
                let a = self.f_get(st0);
                let p = self.fp(n);
                let b = self.f_get(p);
                self.f_compare(a.v, b.v);
                self.f_pop();
            }
            (0xDE, 3) | (0xDA, 5) => {
                let a = self.f_get(st0);
                let p = self.fp(1);
                let b = self.f_get(p);
                self.f_compare(a.v, b.v);
                self.f_pop();
                self.f_pop();
            }
            (0xD8, _) | (0xDC, _) | (0xDE, _) if fast => {
                let p = self.fp(n);
                let a = self.f_get(st0);
                let b = self.f_get(p);
                let r = if i.op == 0xD8 { self.f_arith(k, a, b) } else { self.f_arith(k ^ (k >> 2 & 1), b, a) };
                self.f_sw(0, None);
                let dst = if i.op == 0xD8 { st0 } else { p };
                self.f_put(dst, r, self.mode.ctl & 3 == 0);
                if i.op == 0xDE {
                    self.f_pop();
                }
            }
            (0xD9, 0) => {
                let p = self.fp(n);
                let v = self.f_get(p);
                self.f_room();
                self.f_sw(0, None);
                self.f_push(v.v, v.is24);
            }
            (0xD9, 1) | (0xDD, 1) | (0xDF, 1) => {
                let p = self.fp(n);
                let (a, b) = (self.f_get(st0), self.f_get(p));
                self.f_sw(0, None);
                self.f_put(st0, b.v, b.is24);
                self.f_put(p, a.v, a.is24);
            }
            (0xDD, 2 | 3) | (0xDF, 2 | 3) => {
                let v = self.f_get(st0);
                let p = self.fp(n);
                self.f_sw(0, None);
                if p != st0 {
                    self.f_put(p, v.v, v.is24);
                }
                if k == 3 || i.op == 0xDF {
                    self.f_pop();
                }
            }
            (0xDD, 0) => {
                let p = self.fp(n);
                self.f.on = true;
                self.f_sw(0, None);
                self.f.tag[p] = Tag::Empty;
                self.f.clear |= 1 << p;
                self.f.set &= !(1 << p);
                self.f.c[p] = None;
            }
            (0xD9, _) => match i.modrm {
                0xD0 => {}
                0xE0 | 0xE1 => {
                    let a = self.f_get(st0);
                    let r = if i.modrm == 0xE0 { self.b.ins().fneg(a.v) } else { self.b.ins().fabs(a.v) };
                    self.f_sw(0, None);
                    self.f_put(st0, r, a.is24);
                }
                0xE4 => {
                    let a = self.f_get(st0);
                    let z = self.b.ins().f64const(0.0);
                    self.f_compare(a.v, z);
                }
                0xE8 | 0xEE => {
                    self.f_room();
                    self.f_sw(0, None);
                    let c = self.b.ins().f64const(if i.modrm == 0xE8 { 1.0 } else { 0.0 });
                    self.f_push(c, true);
                }
                0xFA if fast => {
                    let a = self.f_get(st0);
                    // Négatif : invalide (−0 compris : voie lente, rare).
                    let b = self.b.ins().bitcast(I64, MemFlagsData::new(), a.v);
                    let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, b, 0);
                    self.slow_if(neg);
                    let pc24 = self.mode.ctl & 3 == 0;
                    if pc24 && !a.is24 {
                        let d = self.b.ins().fdemote(F32, a.v);
                        let u = self.b.ins().fpromote(F64, d);
                        let ne = self.b.ins().fcmp(FloatCC::NotEqual, u, a.v);
                        self.slow_if(ne);
                    }
                    let mut r = self.b.ins().sqrt(a.v);
                    if pc24 {
                        r = self.f_round24(r);
                    }
                    self.f_sw(0, None);
                    self.f_put(st0, r, pc24);
                }
                0xFC => {
                    let a = self.f_get(st0);
                    let r = match self.mode.ctl >> 2 {
                        0 => self.b.ins().nearest(a.v),
                        1 => self.b.ins().floor(a.v),
                        2 => self.b.ins().ceil(a.v),
                        _ => self.b.ins().trunc(a.v),
                    };
                    self.f_sw(0, None);
                    self.f_put(st0, r, false);
                }
                _ => self.x87_slow(i),
            },
            (0xDB, 5 | 6) | (0xDF, 5 | 6) => {
                let a = self.f_get(st0);
                let p = self.fp(n);
                let b = self.f_get(p);
                if i.op == 0xDF {
                    self.f_pop();
                }
                self.set_fl(Fl::Fcmp(a.v, b.v));
            }
            (0xDA | 0xDB, 0..=3) => {
                let a = self.f_get(st0);
                let p = self.fp(n);
                let b = self.f_get(p);
                let cc = [2, 4, 6, 10][k] ^ if i.op == 0xDB { 1 } else { 0 };
                let c = self.cond(cc);
                let r = self.b.ins().select(c, b.v, a.v);
                self.f_put(st0, r, a.is24 && b.is24);
            }
            (0xDF, 4) => {
                let w = self.f_status();
                self.set(EAX, 2, w);
            }
            _ => self.x87_slow(i),
        }
    }
    fn f_status(&mut self) -> Value {
        let s = self.ld32(o::FSW);
        let s = self.b.ins().band_imm_u(s, 0xC7FF);
        self.b.ins().bor_imm_u(s, (self.f.top as i64) << 11)
    }

    // --- MMX ---
    fn mmx_flat(&mut self) {
        if self.mmx_on {
            return;
        }
        self.mmx_on = true;
        self.f_spill();
        self.f_forget();
        // Exception en suspens : routine.
        let s = self.ld32(o::FSW);
        let s = self.b.ins().band_imm_u(s, fpu::SW_ES as i64);
        self.slow_if(s);
        let d = self.ld32(o::FDBL);
        let (mat, cont) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(mat);
        self.b.ins().brif(d, mat, &[], cont, &[]);
        self.enter(mat);
        self.helper(H_MATERIALIZE, &[], I32);
        self.b.ins().jump(cont, &[]);
        self.enter(cont);
    }
    /// Pile à plat, une fois l'instruction sûre d'aboutir.
    fn mmx_tag(&mut self) {
        let z = self.k32(0);
        self.st32(o::FTOP, z);
        let x = self.k32(0xFF);
        self.st32(o::FVALID, x);
        self.f.top = 0;
        self.f.top_dirty = false;
        self.f.on = true;
        self.f.tag = [Tag::Full; 8];
        self.f.set = 0;
        self.f.clear = 0;
        self.f.c = [None; 8];
        self.f.ready = None;
    }
    fn mm(&mut self, r: usize) -> Value {
        if let Some((v, _)) = self.m[r] {
            return v;
        }
        let v = self.b.ins().load(I64, FL, self.ctx, o::FM + 8 * r as i32);
        self.m[r] = Some((v, false));
        v
    }
    fn set_mm(&mut self, r: usize, v: Value) {
        self.m[r] = Some((v, true));
    }
    fn mm_rm(&mut self, i: &Insn) -> Value {
        if i.is_mem() {
            let a = self.ea(i);
            self.load64(a)
        } else {
            self.mm(i.rm())
        }
    }
    /// Opération vectorielle sur les 64 bits bas.
    fn mm_vec(&mut self, t: Type, a: Value, b: Value, f: impl Fn(&mut Self, Value, Value) -> Value) -> Value {
        let (x, y) = (self.b.ins().scalar_to_vector(I64X2, a), self.b.ins().scalar_to_vector(I64X2, b));
        let le = MemFlagsData::new().with_endianness(Endianness::Little);
        let (x, y) = (self.b.ins().bitcast(t, le, x), self.b.ins().bitcast(t, le, y));
        let r = f(self, x, y);
        let r = self.b.ins().bitcast(I64X2, le, r);
        self.b.ins().extractlane(r, 0u8)
    }
    fn mmx(&mut self, i: &Insn) {
        let d = i.reg();
        // Tout par la routine quand la variante est lente.
        let general = match i.op {
            0x12A | 0x12C | 0x12D | 0x1F7 => true,
            _ => self.mode.fslow,
        };
        if general {
            let ea = if i.op == 0x1F7 {
                let a = self.get32(EDI);
                let a = if i.a16 { self.b.ins().band_imm_u(a, 0xFFFF) } else { a };
                self.seg(a, i.seg)
            } else {
                self.ea(i)
            };
            if matches!(i.op, 0x16E | 0x17E | 0x1C4 | 0x1C5 | 0x1D7) && !i.is_mem() {
                self.exec(i, ea);
            } else {
                self.exec_fp(i, ea);
            }
            // CVTPI2PS depuis la mémoire laisse la pile ; les autres la mettent à plat.
            if !(i.op == 0x12A && i.is_mem()) {
                self.f.top = 0;
            }
            return;
        }
        if i.op == 0x177 {
            // EMMS : pile vide.
            for k in 0..8 {
                if let Some((v, true)) = self.m[k] {
                    self.mm_write(k, v);
                }
                self.m[k] = None;
            }
            self.mmx_flat();
            self.mmx_on = false;
            self.mmx_tag();
            let z = self.k32(0);
            self.st32(o::FVALID, z);
            self.f.tag = [Tag::Empty; 8];
            return;
        }
        self.mmx_flat();
        match i.op {
            0x16E => {
                let x = if i.is_mem() {
                    let a = self.ea(i);
                    self.load(a, 4)
                } else {
                    self.get32(i.rm())
                };
                let x = self.b.ins().uextend(I64, x);
                self.mmx_tag();
                self.set_mm(d, x);
            }
            0x17E => {
                let x = self.mm(d);
                let x = self.b.ins().ireduce(I32, x);
                if i.is_mem() {
                    let a = self.ea(i);
                    self.store(a, 4, x);
                } else {
                    self.set32(i.rm(), x);
                }
                self.mmx_tag();
            }
            0x16F => {
                let x = self.mm_rm(i);
                self.mmx_tag();
                self.set_mm(d, x);
            }
            0x17F | 0x1E7 => {
                let x = self.mm(d);
                if i.is_mem() {
                    let a = self.ea(i);
                    self.store64(a, x);
                    self.mmx_tag();
                } else {
                    self.mmx_tag();
                    self.set_mm(i.rm(), x);
                }
            }
            0x171..=0x173 => {
                let r = i.rm();
                let a = self.mm(r);
                let bits = [16, 32, 64][(i.op - 0x171) as usize];
                let x = self.mm_shift(a, i.imm, bits, d);
                self.mmx_tag();
                self.set_mm(r, x);
            }
            0x1C4 => {
                let x = if i.is_mem() {
                    let a = self.ea(i);
                    self.load(a, 2)
                } else {
                    self.get(i.rm(), 2)
                };
                let x = self.b.ins().uextend(I64, x);
                let s = 16 * (i.imm & 3) as i64;
                let x = self.b.ins().ishl_imm_u(x, s);
                let old = self.mm(d);
                let m = self.k64(!(0xFFFFu64 << s));
                let old = self.b.ins().band(old, m);
                let r = self.b.ins().bor(old, x);
                self.mmx_tag();
                self.set_mm(d, r);
            }
            0x1C5 => {
                let x = self.mm(i.rm());
                let x = self.b.ins().ushr_imm_u(x, 16 * (i.imm & 3) as i64);
                let x = self.b.ins().ireduce(I32, x);
                let x = self.b.ins().band_imm_u(x, 0xFFFF);
                self.mmx_tag();
                self.set32(d, x);
            }
            0x1D7 => {
                // Bit haut de chaque octet rassemblé par multiplication.
                let x = self.mm(i.rm());
                let x = self.b.ins().ushr_imm_u(x, 7);
                let m = self.k64(0x0101_0101_0101_0101);
                let x = self.b.ins().band(x, m);
                let k = self.k64(0x0102_0408_1020_4080);
                let x = self.b.ins().imul(x, k);
                let x = self.b.ins().ushr_imm_u(x, 56);
                let x = self.b.ins().ireduce(I32, x);
                self.mmx_tag();
                self.set32(d, x);
            }
            0x170 => {
                let b = self.mm_rm(i);
                let mut r = self.k64(0);
                for j in 0..4 {
                    let s = 16 * (i.imm >> (2 * j) & 3) as i64;
                    let x = self.b.ins().ushr_imm_u(b, s);
                    let x = self.b.ins().band_imm_u(x, 0xFFFF);
                    let x = self.b.ins().ishl_imm_u(x, 16 * j as i64);
                    r = self.b.ins().bor(r, x);
                }
                self.mmx_tag();
                self.set_mm(d, r);
            }
            _ => {
                let b = if i.is_mem() && matches!(i.op, 0x160..=0x162) {
                    let a = self.ea(i);
                    let x = self.load(a, 4);
                    self.b.ins().uextend(I64, x)
                } else {
                    self.mm_rm(i)
                };
                let a = self.mm(d);
                let r = self.mmx_op(i.op, a, b);
                self.mmx_tag();
                self.set_mm(d, r);
            }
        }
    }
    fn mm_shift(&mut self, a: Value, n: u32, bits: u32, kind: usize) -> Value {
        if kind == 4 {
            let n = n.min(bits - 1) as i64;
            let t = if bits == 16 { I16X8 } else { I32X4 };
            return self.mm_vec(t, a, a, |e, x, _| {
                let k = e.b.ins().iconst(I32, n);
                e.b.ins().sshr(x, k)
            });
        }
        if n >= bits {
            return self.k64(0);
        }
        if bits == 64 {
            return if kind == 2 { self.b.ins().ushr_imm_u(a, n as i64) } else { self.b.ins().ishl_imm_u(a, n as i64) };
        }
        let t = if bits == 16 { I16X8 } else { I32X4 };
        self.mm_vec(t, a, a, |e, x, _| {
            let k = e.b.ins().iconst(I32, n as i64);
            if kind == 2 {
                e.b.ins().ushr(x, k)
            } else {
                e.b.ins().ishl(x, k)
            }
        })
    }
    fn mmx_op(&mut self, op: u16, a: Value, b: Value) -> Value {
        macro_rules! vec {
            ($t:expr, $f:ident) => {
                return self.mm_vec($t, a, b, |e, x, y| e.b.ins().$f(x, y))
            };
        }
        macro_rules! cmp {
            ($t:expr, $c:expr) => {
                return self.mm_vec($t, a, b, |e, x, y| e.b.ins().icmp($c, x, y))
            };
        }
        match op {
            0x1DB => return self.b.ins().band(a, b),
            0x1DF => return self.b.ins().band_not(b, a),
            0x1EB => return self.b.ins().bor(a, b),
            0x1EF => return self.b.ins().bxor(a, b),
            0x1FC => vec!(I8X16, iadd),
            0x1FD => vec!(I16X8, iadd),
            0x1FE => vec!(I32X4, iadd),
            0x1F8 => vec!(I8X16, isub),
            0x1F9 => vec!(I16X8, isub),
            0x1FA => vec!(I32X4, isub),
            0x1D5 => vec!(I16X8, imul),
            0x1EC => vec!(I8X16, sadd_sat),
            0x1ED => vec!(I16X8, sadd_sat),
            0x1DC => vec!(I8X16, uadd_sat),
            0x1DD => vec!(I16X8, uadd_sat),
            0x1E8 => vec!(I8X16, ssub_sat),
            0x1E9 => vec!(I16X8, ssub_sat),
            0x1D8 => vec!(I8X16, usub_sat),
            0x1D9 => vec!(I16X8, usub_sat),
            0x1DA => vec!(I8X16, umin),
            0x1DE => vec!(I8X16, umax),
            0x1EA => vec!(I16X8, smin),
            0x1EE => vec!(I16X8, smax),
            0x1E0 => vec!(I8X16, avg_round),
            0x1E3 => vec!(I16X8, avg_round),
            0x174 => cmp!(I8X16, IntCC::Equal),
            0x175 => cmp!(I16X8, IntCC::Equal),
            0x176 => cmp!(I32X4, IntCC::Equal),
            0x164 => cmp!(I8X16, IntCC::SignedGreaterThan),
            0x165 => cmp!(I16X8, IntCC::SignedGreaterThan),
            0x166 => cmp!(I32X4, IntCC::SignedGreaterThan),
            0x162 => {
                let lo = self.b.ins().band_imm_u(a, 0xFFFF_FFFF);
                let hi = self.b.ins().ishl_imm_u(b, 32);
                return self.b.ins().bor(lo, hi);
            }
            0x16A => {
                let lo = self.b.ins().ushr_imm_u(a, 32);
                let m = self.k64(0xFFFF_FFFF_0000_0000);
                let hi = self.b.ins().band(b, m);
                return self.b.ins().bor(lo, hi);
            }
            0x160 | 0x161 | 0x168 | 0x169 => {
                // Entrelacement : octets choisis dans a (0-7) et b (16-23).
                let w = if op & 1 == 0 { 1 } else { 2 };
                let base = if op >= 0x168 { 4u8 } else { 0 };
                let mut m = [0u8; 16];
                for (k, x) in m.iter_mut().enumerate().take(8) {
                    let elem = (k / (2 * w)) as u8 * w as u8 + (k % w) as u8 + base;
                    *x = elem + if k / w % 2 == 1 { 16 } else { 0 };
                }
                return self.mm_vec(I8X16, a, b, |e, x, y| e.shuffle(x, y, m));
            }
            _ => {}
        }
        let k = self.k32(op as u32);
        self.helper(H_MMX, &[k, a, b], I64)
    }
    fn shuffle(&mut self, x: Value, y: Value, m: [u8; 16]) -> Value {
        let imm = self.b.func.dfg.immediates.push(ConstantData::from(V128Imm(m).as_slice()));
        self.b.ins().shuffle(x, y, imm)
    }

    // --- SSE ---
    fn xm(&mut self, r: usize) -> Value {
        if let Some((v, _)) = self.x[r] {
            return v;
        }
        let v = self.b.ins().load(I32X4, Self::mf(), self.ctx, o::XMM + 16 * r as i32);
        self.x[r] = Some((v, false));
        v
    }
    fn set_xm(&mut self, r: usize, v: Value) {
        self.x[r] = Some((v, true));
    }
    fn cast(&mut self, t: Type, v: Value) -> Value {
        if self.b.func.dfg.value_type(v) == t {
            return v;
        }
        self.b.ins().bitcast(t, MemFlagsData::new().with_endianness(Endianness::Little), v)
    }
    fn xm_rm(&mut self, i: &Insn) -> Value {
        if i.is_mem() {
            let a = self.ea(i);
            self.load128(a, true)
        } else {
            self.xm(i.rm())
        }
    }
    /// Voie basse, en entier de 32 bits.
    fn xs_rm(&mut self, i: &Insn) -> Value {
        if i.is_mem() {
            let a = self.ea(i);
            self.load(a, 4)
        } else {
            let v = self.xm(i.rm());
            self.b.ins().extractlane(v, 0u8)
        }
    }
    fn ins0(&mut self, v: Value, s: Value, lane: u8) -> Value {
        self.b.ins().insertlane(v, s, lane)
    }
    fn fl32(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(F32, MemFlagsData::new(), v)
    }
    fn i32_of(&mut self, v: Value) -> Value {
        self.b.ins().bitcast(I32, MemFlagsData::new(), v)
    }
    fn lanes(m: [u8; 4]) -> [u8; 16] {
        std::array::from_fn(|k| m[k / 4] * 4 + (k % 4) as u8)
    }
    fn shuf32(&mut self, a: Value, b: Value, m: [u8; 4]) -> Value {
        let (x, y) = (self.cast(I8X16, a), self.cast(I8X16, b));
        let r = self.shuffle(x, y, Self::lanes(m));
        self.cast(I32X4, r)
    }
    fn sse_op(&mut self, op: u16, t_vec: bool, a: Value, b: Value) -> Value {
        // Opérandes flottants (F32X4 ou F32).
        match op {
            0x158 => self.b.ins().fadd(a, b),
            0x159 => self.b.ins().fmul(a, b),
            0x15C => self.b.ins().fsub(a, b),
            0x15E => self.b.ins().fdiv(a, b),
            0x151 => self.b.ins().sqrt(b),
            _ => {
                // MIN, MAX : le second opérande si la comparaison est fausse (NaN, zéros).
                let c = self.b.ins().fcmp(if op == 0x15D { FloatCC::LessThan } else { FloatCC::GreaterThan }, a, b);
                if t_vec {
                    let (x, y) = (self.cast(I32X4, a), self.cast(I32X4, b));
                    let r = self.b.ins().bitselect(c, x, y);
                    self.cast(F32X4, r)
                } else {
                    self.b.ins().select(c, a, b)
                }
            }
        }
    }
    fn sse(&mut self, i: &Insn) {
        let d = i.reg();
        let scalar = i.rep == 0xF3;
        let moves = matches!(i.op, 0x110..=0x117 | 0x128 | 0x129 | 0x12B | 0x150 | 0x154..=0x157 | 0x1C6);
        if self.mode.sslow && !moves || i.op == 0x1AE {
            // Routine exacte ; certaines touchent un registre général ou les drapeaux.
            let ea = self.ea(i);
            if i.op == 0x1AE && i.is_mem() && i.reg() < 2 {
                self.f.on = true;
            }
            if i.op == 0x1AE && !i.is_mem() {
                return;
            }
            if matches!(i.op, 0x12A | 0x12C | 0x12D | 0x12E | 0x12F) {
                self.exec(i, ea);
            } else {
                self.exec_fp(i, ea);
            }
            return;
        }
        match i.op {
            0x110 if scalar => {
                if i.is_mem() {
                    let a = self.ea(i);
                    let x = self.load(a, 4);
                    let z = self.b.ins().scalar_to_vector(I32X4, x);
                    self.set_xm(d, z);
                } else {
                    let s = self.xm(i.rm());
                    let x = self.b.ins().extractlane(s, 0u8);
                    let o = self.xm(d);
                    let r = self.ins0(o, x, 0);
                    self.set_xm(d, r);
                }
            }
            0x111 if scalar => {
                let s = self.xm(d);
                let x = self.b.ins().extractlane(s, 0u8);
                if i.is_mem() {
                    let a = self.ea(i);
                    self.store(a, 4, x);
                } else {
                    let o = self.xm(i.rm());
                    let r = self.ins0(o, x, 0);
                    self.set_xm(i.rm(), r);
                }
            }
            0x110 | 0x128 => {
                let v = if i.is_mem() {
                    let a = self.ea(i);
                    self.load128(a, i.op == 0x128)
                } else {
                    self.xm(i.rm())
                };
                self.set_xm(d, v);
            }
            0x111 | 0x129 | 0x12B => {
                let v = self.xm(d);
                if i.is_mem() {
                    let a = self.ea(i);
                    self.store128(a, v, i.op != 0x111);
                } else {
                    self.set_xm(i.rm(), v);
                }
            }
            0x112 | 0x116 => {
                let old = self.xm(d);
                let r = if i.is_mem() {
                    let a = self.ea(i);
                    let x = self.load64(a);
                    let o2 = self.cast(I64X2, old);
                    let r = self.b.ins().insertlane(o2, x, if i.op == 0x112 { 0u8 } else { 1 });
                    self.cast(I32X4, r)
                } else {
                    let s = self.xm(i.rm());
                    if i.op == 0x112 {
                        self.shuf32(old, s, [6, 7, 2, 3])
                    } else {
                        self.shuf32(old, s, [0, 1, 4, 5])
                    }
                };
                self.set_xm(d, r);
            }
            0x113 | 0x117 => {
                let v = self.xm(d);
                let v = self.cast(I64X2, v);
                let x = self.b.ins().extractlane(v, if i.op == 0x113 { 0u8 } else { 1 });
                let a = self.ea(i);
                self.store64(a, x);
            }
            0x114 | 0x115 => {
                let b = self.xm_rm(i);
                let a = self.xm(d);
                let r = self.shuf32(a, b, if i.op == 0x114 { [0, 4, 1, 5] } else { [2, 6, 3, 7] });
                self.set_xm(d, r);
            }
            0x1C6 => {
                let b = self.xm_rm(i);
                let a = self.xm(d);
                let k = i.imm as u8;
                let r = self.shuf32(a, b, [k & 3, k >> 2 & 3, 4 + (k >> 4 & 3), 4 + (k >> 6)]);
                self.set_xm(d, r);
            }
            0x154..=0x157 => {
                let b = self.xm_rm(i);
                let a = self.xm(d);
                let r = match i.op {
                    0x154 => self.b.ins().band(a, b),
                    0x155 => self.b.ins().band_not(b, a),
                    0x156 => self.b.ins().bor(a, b),
                    _ => self.b.ins().bxor(a, b),
                };
                self.set_xm(d, r);
            }
            0x150 => {
                let v = self.xm(i.rm());
                let r = self.b.ins().vhigh_bits(I32, v);
                self.set32(d, r);
            }
            0x151 | 0x158 | 0x159 | 0x15C..=0x15F => {
                if scalar {
                    let b = self.xs_rm(i);
                    let b = self.fl32(b);
                    let o = self.xm(d);
                    let a = self.b.ins().extractlane(o, 0u8);
                    let a = self.fl32(a);
                    let r = self.sse_op(i.op, false, a, b);
                    let r = self.i32_of(r);
                    let r = self.ins0(o, r, 0);
                    self.set_xm(d, r);
                } else {
                    let b = self.xm_rm(i);
                    let a = self.xm(d);
                    let (a, b) = (self.cast(F32X4, a), self.cast(F32X4, b));
                    let r = self.sse_op(i.op, true, a, b);
                    let r = self.cast(I32X4, r);
                    self.set_xm(d, r);
                }
            }
            0x152 | 0x153 => {
                let g = self.k32(if i.op == 0x152 { 1 } else { 0 });
                if scalar {
                    let b = self.xs_rm(i);
                    let o = self.xm(d);
                    let r = self.helper(H_SSE1, &[g, b], I32);
                    let r = self.ins0(o, r, 0);
                    self.set_xm(d, r);
                } else {
                    let b = self.xm_rm(i);
                    let mut v = b;
                    for k in 0..4u8 {
                        let x = self.b.ins().extractlane(b, k);
                        let r = self.helper(H_SSE1, &[g, x], I32);
                        v = self.ins0(v, r, k);
                    }
                    self.set_xm(d, v);
                }
            }
            0x1C2 => {
                let cc = [FloatCC::Equal, FloatCC::LessThan, FloatCC::LessThanOrEqual, FloatCC::Unordered, FloatCC::NotEqual, FloatCC::UnorderedOrGreaterThanOrEqual, FloatCC::UnorderedOrGreaterThan, FloatCC::Ordered][(i.imm & 7) as usize];
                if scalar {
                    let b = self.xs_rm(i);
                    let b = self.fl32(b);
                    let o = self.xm(d);
                    let a = self.b.ins().extractlane(o, 0u8);
                    let a = self.fl32(a);
                    let c = self.b.ins().fcmp(cc, a, b);
                    let c = self.b32(c);
                    let r = self.b.ins().ineg(c);
                    let r = self.ins0(o, r, 0);
                    self.set_xm(d, r);
                } else {
                    let b = self.xm_rm(i);
                    let a = self.xm(d);
                    let (a, b) = (self.cast(F32X4, a), self.cast(F32X4, b));
                    let r = match i.imm & 7 {
                        3 | 7 => {
                            let x = self.b.ins().fcmp(FloatCC::Equal, a, a);
                            let y = self.b.ins().fcmp(FloatCC::Equal, b, b);
                            let ord = self.b.ins().band(x, y);
                            if i.imm & 7 == 7 {
                                ord
                            } else {
                                self.b.ins().bnot(ord)
                            }
                        }
                        5 => {
                            let x = self.b.ins().fcmp(FloatCC::LessThan, a, b);
                            self.b.ins().bnot(x)
                        }
                        6 => {
                            let x = self.b.ins().fcmp(FloatCC::LessThanOrEqual, a, b);
                            self.b.ins().bnot(x)
                        }
                        _ => self.b.ins().fcmp(cc, a, b),
                    };
                    self.set_xm(d, r);
                }
            }
            0x12E | 0x12F => {
                let b = self.xs_rm(i);
                let b = self.fl32(b);
                let o = self.xm(d);
                let a = self.b.ins().extractlane(o, 0u8);
                let a = self.fl32(a);
                self.set_fl(Fl::Fcmp(a, b));
            }
            // CVTSI2SS
            0x12A => {
                let (x, _) = self.rm(i, 4);
                let f = self.b.ins().fcvt_from_sint(F32, x);
                let f = self.i32_of(f);
                let o = self.xm(d);
                let r = self.ins0(o, f, 0);
                self.set_xm(d, r);
            }
            0x12C | 0x12D => {
                let b = self.xs_rm(i);
                let f = self.fl32(b);
                let f = if i.op == 0x12D { self.b.ins().nearest(f) } else { f };
                let x = self.b.ins().fcvt_to_sint_sat(I32, f);
                // Hors limites : 0x80000000.
                let ab = self.b.ins().fabs(f);
                let l = self.b.ins().f32const(2147483648.0);
                let ok = self.b.ins().fcmp(FloatCC::LessThan, ab, l);
                let ind = self.k32(0x8000_0000);
                let r = self.b.ins().select(ok, x, ind);
                self.set32(d, r);
            }
            _ => {
                let ea = self.ea(i);
                self.exec_fp(i, ea);
            }
        }
    }
}

/// Déplacement du sommet de pile d'une instruction x87 (exceptions masquées).
fn x87_delta(i: &Insn) -> i32 {
    let k = i.reg();
    if i.is_mem() {
        return match (i.op, k) {
            (0xD8 | 0xDA | 0xDC | 0xDE, 3) => 1,
            (0xD9, 0) | (0xDD, 0) | (0xDB, 0 | 5) | (0xDF, 0 | 4 | 5) => -1,
            (0xD9, 3) | (0xDD, 3) | (0xDB, 3 | 7) | (0xDF, 3 | 6 | 7) => 1,
            _ => 0,
        };
    }
    match (i.op, k) {
        (0xD8 | 0xDC, 3) => 1,
        (0xD9, 0) => -1,
        (0xD9, 3) => 1,
        (0xD9, 5) if i.modrm != 0xEF => -1,
        (0xD9, _) => match i.modrm {
            0xF1 | 0xF3 | 0xF9 => 1,
            0xF6 => -1,
            0xF7 => 1,
            _ => 0,
        },
        (0xDA, 5) => 2,
        (0xDD, 3 | 5) => 1,
        (0xDE, 3) => 2,
        (0xDE, _) => 1,
        (0xDF, 0 | 2 | 3) => 1,
        (0xDF, 5 | 6) => 1,
        _ => 0,
    }
}
