//! Recompilateur du RSP : un bloc d'instructions du microcode (jusqu'au prochain saut et son créneau de
//! retard, BREAK ou écriture d'un registre du COP0 ; `MAX_INSTRUCTIONS` au plus) devient une fonction en
//! code machine de l'appareil, qui rend le nombre d'instructions exécutées.
//!
//! Registres scalaires dans l'état du RSP en mémoire ; calcul scalaire et sauts traduits ; mémoire de
//! données, COP0 (registres du RSP et du RDP, DMA) et unité vectorielle (COP2 : opérations, transferts,
//! chargements et rangements) par des routines du runtime partagées avec l'interpréteur de référence.
//! Les blocs sont indexés par le contenu de la mémoire de code (empreinte) et l'adresse : chaque microcode
//! n'est traduit qu'une fois, même quand le jeu les alterne.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::rsp::offsets as o;

pub const MAX_INSTRUCTIONS: usize = 64;

/// (RSP, adresse, genre : 0 LB, 1 LBU, 2 LH, 3 LHU, 4 LW) → valeur.
pub const H_LOAD: usize = 0;
/// (RSP, adresse, valeur, genre : 0 SB, 1 SH, 2 SW).
pub const H_STORE: usize = 1;
/// (RSP, registre) → valeur.
pub const H_MFC0: usize = 2;
/// (RSP, registre, valeur).
pub const H_MTC0: usize = 3;
/// (RSP, instruction) : COP2 (opération vectorielle ou transfert).
pub const H_COP2: usize = 4;
/// (RSP, instruction) : LWC2.
pub const H_LWC2: usize = 5;
/// (RSP, instruction) : SWC2.
pub const H_SWC2: usize = 6;
/// (RSP) : BREAK.
pub const H_BREAK: usize = 7;

pub struct Built {
    pub func: Function,
    pub instructions: usize,
}

enum Flow {
    Next,
    EndAfter,
    Ended,
}

/// Traduit le bloc qui commence en `start` ; `code` lit un mot de la mémoire de code.
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u32) -> u32, start: u32, limit: usize) -> Built {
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
    let ctx = b.block_params(entry)[0];
    let mk = |b: &mut FunctionBuilder, params: &[Type]| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(I32));
        b.import_signature(s)
    };
    let sig0 = mk(&mut b, &[I64]);
    let sig1 = mk(&mut b, &[I64, I32]);
    let sig2 = mk(&mut b, &[I64, I32, I32]);
    let sig3 = mk(&mut b, &[I64, I32, I32, I32]);
    let mut e = Emitter { b, ctx, sig0, sig1, sig2, sig3 };
    let mut pc = start & 0xFFC;
    let mut count: u32 = 0;
    loop {
        if count as usize >= limit || (count > 0 && pc == 0) {
            e.exit_const(pc, count);
            break;
        }
        let op = code(pc);
        if is_branch(op) {
            count += 1;
            e.branch(op, pc, code((pc + 4) & 0xFFC), count);
            break;
        }
        count += 1;
        match e.instr(op) {
            Flow::Next => pc = (pc + 4) & 0xFFC,
            Flow::EndAfter => {
                e.exit_const((pc + 4) & 0xFFC, count);
                break;
            }
            Flow::Ended => {
                e.exit_const((pc + 4) & 0xFFC, count);
                break;
            }
        }
    }
    let Emitter { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count as usize }
}

fn is_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 8 | 9),
        1 => matches!((op >> 16) & 31, 0 | 1 | 16 | 17),
        2..=7 => true,
        _ => false,
    }
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    sig0: SigRef,
    sig1: SigRef,
    sig2: SigRef,
    sig3: SigRef,
}

impl Emitter<'_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn r(&mut self, i: usize) -> Value {
        if i == 0 {
            return self.k(0);
        }
        self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::R + 4 * i as i32)
    }
    fn set_r(&mut self, i: usize, v: Value) {
        if i != 0 {
            self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, o::R + 4 * i as i32);
        }
    }
    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c)[0]
    }
    fn exit_dyn(&mut self, target: Value, count: u32) {
        let m = self.k(0xFFC);
        let t = self.b.ins().band(target, m);
        let fl = MemFlagsData::trusted();
        self.b.ins().store(fl, t, self.ctx, o::PC);
        let four = self.k(4);
        let n = self.b.ins().iadd(t, four);
        let n = self.b.ins().band(n, m);
        self.b.ins().store(fl, n, self.ctx, o::NEXT_PC);
        let z = self.b.ins().iconst(I8, 0);
        self.b.ins().store(fl, z, self.ctx, o::DELAY_SLOT);
        let c = self.k(count);
        self.b.ins().return_(&[c]);
    }
    fn exit_const(&mut self, target: u32, count: u32) {
        let t = self.k(target);
        self.exit_dyn(t, count);
    }

    fn instr(&mut self, op: u32) -> Flow {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as i16 as i32 as u32;
        let ctx = self.ctx;
        match op >> 26 {
            0 => match op & 63 {
                0 | 2 | 3 => {
                    if op == 0 {
                        return Flow::Next;
                    }
                    let t = self.r(rt);
                    let s = self.k(sa);
                    let v = match op & 63 {
                        0 => self.b.ins().ishl(t, s),
                        2 => self.b.ins().ushr(t, s),
                        _ => self.b.ins().sshr(t, s),
                    };
                    self.set_r(rd, v);
                }
                4 | 6 | 7 => {
                    let t = self.r(rt);
                    let s = self.r(rs);
                    let m = self.k(31);
                    let sh = self.b.ins().band(s, m);
                    let v = match op & 63 {
                        4 => self.b.ins().ishl(t, sh),
                        6 => self.b.ins().ushr(t, sh),
                        _ => self.b.ins().sshr(t, sh),
                    };
                    self.set_r(rd, v);
                }
                13 => {
                    let s = self.sig0;
                    self.call(s, H_BREAK, &[ctx]);
                    return Flow::Ended;
                }
                32..=39 | 42 | 43 => {
                    let s = self.r(rs);
                    let t = self.r(rt);
                    let v = match op & 63 {
                        32 | 33 => self.b.ins().iadd(s, t),
                        34 | 35 => self.b.ins().isub(s, t),
                        36 => self.b.ins().band(s, t),
                        37 => self.b.ins().bor(s, t),
                        38 => self.b.ins().bxor(s, t),
                        39 => {
                            let x = self.b.ins().bor(s, t);
                            self.b.ins().bnot(x)
                        }
                        42 => {
                            let c = self.b.ins().icmp(IntCC::SignedLessThan, s, t);
                            self.b.ins().uextend(I32, c)
                        }
                        _ => {
                            let c = self.b.ins().icmp(IntCC::UnsignedLessThan, s, t);
                            self.b.ins().uextend(I32, c)
                        }
                    };
                    self.set_r(rd, v);
                }
                _ => {}
            },
            8..=15 => {
                let s = self.r(rs);
                let v = match op >> 26 {
                    8 | 9 => {
                        let i = self.k(simm);
                        self.b.ins().iadd(s, i)
                    }
                    10 | 11 => {
                        let i = self.k(simm);
                        let cc = if op >> 26 == 10 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan };
                        let c = self.b.ins().icmp(cc, s, i);
                        self.b.ins().uextend(I32, c)
                    }
                    12 => {
                        let i = self.k(imm);
                        self.b.ins().band(s, i)
                    }
                    13 => {
                        let i = self.k(imm);
                        self.b.ins().bor(s, i)
                    }
                    14 => {
                        let i = self.k(imm);
                        self.b.ins().bxor(s, i)
                    }
                    _ => self.k(imm << 16),
                };
                self.set_r(rt, v);
            }
            16 => match rs {
                0 => {
                    let reg = self.k((rd & 15) as u32);
                    let s = self.sig1;
                    let v = self.call(s, H_MFC0, &[ctx, reg]);
                    self.set_r(rt, v);
                }
                4 => {
                    let reg = self.k((rd & 15) as u32);
                    let v = self.r(rt);
                    let s = self.sig2;
                    self.call(s, H_MTC0, &[ctx, reg, v]);
                    return Flow::EndAfter;
                }
                _ => {}
            },
            18 => {
                let opv = self.k(op);
                let s = self.sig1;
                self.call(s, H_COP2, &[ctx, opv]);
            }
            32 | 33 | 35 | 36 | 37 | 39 => {
                let kind = match op >> 26 {
                    32 => 0,
                    36 => 1,
                    33 => 2,
                    37 => 3,
                    _ => 4,
                };
                let s = self.r(rs);
                let i = self.k(simm);
                let a = self.b.ins().iadd(s, i);
                let kv = self.k(kind);
                let sig = self.sig2;
                let v = self.call(sig, H_LOAD, &[ctx, a, kv]);
                self.set_r(rt, v);
            }
            40 | 41 | 43 => {
                let kind = match op >> 26 {
                    40 => 0,
                    41 => 1,
                    _ => 2,
                };
                let s = self.r(rs);
                let i = self.k(simm);
                let a = self.b.ins().iadd(s, i);
                let v = self.r(rt);
                let kv = self.k(kind);
                let sig = self.sig3;
                self.call(sig, H_STORE, &[ctx, a, v, kv]);
            }
            50 | 58 => {
                let opv = self.k(op);
                let s = self.sig1;
                self.call(s, if op >> 26 == 50 { H_LWC2 } else { H_SWC2 }, &[ctx, opv]);
            }
            _ => {}
        }
        Flow::Next
    }

    fn branch(&mut self, op: u32, pc: u32, slot: u32, count: u32) {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let simm = (op & 0xFFFF) as i16 as i32 as u32;
        let bt = pc.wrapping_add(4).wrapping_add(simm << 2) & 0xFFC;
        let link = (pc + 8) & 0xFFC;
        let slot_count = count + 1;
        let (cond, target, link_reg): (Option<Value>, Option<u32>, Option<usize>) = match op >> 26 {
            0 => (None, None, if op & 63 == 9 { Some(rd) } else { None }),
            1 => {
                let s = self.r(rs);
                let z = self.k(0);
                let c = if rt & 1 == 0 { self.b.ins().icmp(IntCC::SignedLessThan, s, z) } else { self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, s, z) };
                (Some(c), Some(bt), if rt & 16 != 0 { Some(31) } else { None })
            }
            2 | 3 => (None, Some((op << 2) & 0xFFC), if op >> 26 == 3 { Some(31) } else { None }),
            4 | 5 => {
                let s = self.r(rs);
                let t = self.r(rt);
                let c = self.b.ins().icmp(if op >> 26 == 4 { IntCC::Equal } else { IntCC::NotEqual }, s, t);
                (Some(c), Some(bt), None)
            }
            _ => {
                let s = self.r(rs);
                let z = self.k(0);
                let c = self.b.ins().icmp(if op >> 26 == 6 { IntCC::SignedLessThanOrEqual } else { IntCC::SignedGreaterThan }, s, z);
                (Some(c), Some(bt), None)
            }
        };
        // Cible d'un saut par registre, lue avant le créneau de retard.
        let dyn_target = if target.is_none() { Some(self.r(rs)) } else { None };
        if let Some(r) = link_reg {
            let l = self.k(link);
            self.set_r(r, l);
        }
        let flow = self.instr(slot);
        if let Flow::Ended = flow {
            // BREAK dans le créneau : le RSP s'arrête ; on range quand même la suite.
        }
        let go = |e: &mut Self| match (target, dyn_target) {
            (Some(t), _) => e.exit_const(t, slot_count),
            (None, Some(v)) => e.exit_dyn(v, slot_count),
            _ => unreachable!(),
        };
        match cond {
            None => go(self),
            Some(c) => {
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(c, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                go(self);
                self.b.switch_to_block(no);
                self.exit_const(link, slot_count);
            }
        }
    }
}
