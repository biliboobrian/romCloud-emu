//! Recompilateur du VR4300 : un bloc d'instructions MIPS (jusqu'au prochain saut et son créneau de
//! retard, ou la fin de la page de 4 Ko ; `MAX_INSTRUCTIONS` au plus) devient une fonction en code machine
//! de l'appareil, qui rend le nombre d'instructions exécutées.
//!
//! - Les registres restent dans l'état du processeur en mémoire : une exception (TLB, adresse,
//!   dépassement, appel système) laisse un état exact, sans rien à ranger.
//! - Calcul entier, décalages, multiplications 32 bits, sauts (créneau de retard, sauts « likely ») et
//!   accès mémoire alignés sont traduits ; les opérations rares ou complexes (FPU, COP0, divisions, accès
//!   non alignés, LL/SC, pièges) appellent une routine du runtime partagée avec l'interpréteur de référence.
//! - Avant tout appel qui peut lever une exception, le PC (et le drapeau de créneau de retard) est rangé ;
//!   après, l'indicateur `fault` est relu et le bloc sort aussitôt si besoin.
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::vr4300::offsets as o;
use super::vr4300::{EXC_BP, EXC_OV, EXC_SYS};

pub const MAX_INSTRUCTIONS: usize = 64;

/// (machine, adresse, genre) → valeur ; exception : `fault`.
pub const H_LOAD: usize = 0;
/// (machine, adresse, valeur, genre) → 1 exception | 2 code réécrit.
pub const H_STORE: usize = 1;
/// (machine, instruction) → 1 exception | 2 code réécrit : instruction rare par le runtime.
pub const H_RUNTIME: usize = 2;
/// (machine, code) : exception.
pub const H_EXCEPTION: usize = 3;

pub struct Built {
    pub func: Function,
    pub instructions: usize,
    /// Adresse virtuelle qui suit la dernière instruction lue.
    pub end: u64,
    /// Boucle d'attente (saut sur lui-même, créneau vide) : rien ne change tant qu'aucune interruption
    /// n'arrive ; la machine peut avancer l'horloge d'un coup.
    pub idle: bool,
}

/// Fin d'une instruction ordinaire.
enum Flow {
    Next,
    /// Sortie vers l'instruction suivante (état du processeur changé : COP0…).
    EndAfter,
    /// Le bloc est déjà terminé (exception levée).
    Ended,
}

/// Traduit le bloc qui commence en `start` (adresse virtuelle) ; `code` lit le mot à l'adresse virtuelle
/// donnée (même page).
pub fn build(isa: &dyn TargetIsa, code: &dyn Fn(u64) -> u32, start: u64, limit: usize) -> Built {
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
    let mk = |b: &mut FunctionBuilder, params: &[Type], ret: Type| -> SigRef {
        let mut s = Signature::new(call_conv);
        s.params.extend(params.iter().map(|&t| AbiParam::new(t)));
        s.returns.push(AbiParam::new(ret));
        b.import_signature(s)
    };
    let sig_load = mk(&mut b, &[I64, I32, I32], I64);
    let sig_store = mk(&mut b, &[I64, I32, I64, I32], I32);
    let sig_op = mk(&mut b, &[I64, I32], I32);
    let mut e = Emitter { b, ctx, sig_load, sig_store, sig_op };
    let zero8 = e.b.ins().iconst(I8, 0);
    e.b.ins().store(MemFlagsData::trusted(), zero8, ctx, o::FAULT);

    let mut pc = start;
    let mut count: u32 = 0;
    loop {
        if count as usize >= limit || (count > 0 && pc & 0xFFF == 0) {
            e.exit_const(pc, count);
            break;
        }
        let op = code(pc);
        if is_branch(op) {
            count += 1;
            e.branch(op, pc, code(pc + 4), count);
            pc += 8;
            break;
        }
        count += 1;
        match e.instr(op, pc, false, count) {
            Flow::Next => pc += 4,
            Flow::EndAfter => {
                e.exit_const(pc + 4, count);
                pc += 4;
                break;
            }
            Flow::Ended => {
                pc += 4;
                break;
            }
        }
    }
    let first = code(start);
    let self_target = match first >> 26 {
        2 => (start.wrapping_add(4) & 0xFFFF_FFFF_F000_0000) | ((first as u64 & 0x03FF_FFFF) << 2) == start,
        4 => (first >> 16) & 0x3FF == 0 && start.wrapping_add(4).wrapping_add(((first & 0xFFFF) as u16 as i16 as i64 as u64) << 2) == start,
        _ => false,
    };
    let idle = self_target && code(start + 4) == 0;
    let Emitter { mut b, .. } = e;
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    Built { func, instructions: count as usize, end: pc, idle }
}

/// Instruction de saut (avec créneau de retard).
fn is_branch(op: u32) -> bool {
    match op >> 26 {
        0 => matches!(op & 63, 8 | 9),
        1 => matches!((op >> 16) & 31, 0..=3 | 16..=19),
        2..=7 | 20..=23 => true,
        17 => (op >> 21) & 31 == 8,
        _ => false,
    }
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    ctx: Value,
    sig_load: SigRef,
    sig_store: SigRef,
    sig_op: SigRef,
}

impl Emitter<'_> {
    fn k64(&mut self, v: u64) -> Value {
        self.b.ins().iconst(I64, v as i64)
    }
    fn k32(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn gpr(&mut self, r: usize) -> Value {
        if r == 0 {
            return self.k64(0);
        }
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::GPR + 8 * r as i32)
    }
    fn set_gpr(&mut self, r: usize, v: Value) {
        if r != 0 {
            self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, o::GPR + 8 * r as i32);
        }
    }
    fn load_at(&mut self, off: i32) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, off)
    }
    fn store_at(&mut self, off: i32, v: Value) {
        self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, off);
    }
    /// Valeur 32 bits étendue en signe sur 64 bits.
    fn sext32(&mut self, v32: Value) -> Value {
        self.b.ins().sextend(I64, v32)
    }
    fn lo32(&mut self, v: Value) -> Value {
        self.b.ins().ireduce(I32, v)
    }
    fn b01_64(&mut self, c: Value) -> Value {
        self.b.ins().uextend(I64, c)
    }

    fn ret(&mut self, count: u32) {
        let c = self.k32(count);
        self.b.ins().return_(&[c]);
    }
    /// Sortie vers `target` (instruction ordinaire suivante).
    fn exit_dyn(&mut self, target: Value, count: u32) {
        self.store_at(o::PC, target);
        let four = self.k64(4);
        let n = self.b.ins().iadd(target, four);
        self.store_at(o::NEXT_PC, n);
        let z = self.b.ins().iconst(I8, 0);
        self.b.ins().store(MemFlagsData::trusted(), z, self.ctx, o::DELAY_SLOT);
        self.ret(count);
    }
    fn exit_const(&mut self, target: u64, count: u32) {
        let t = self.k64(target);
        self.exit_dyn(t, count);
    }
    /// PC et créneau de retard de l'instruction en cours, pour une exception éventuelle.
    fn set_fault_pc(&mut self, pc: u64, delay: bool) {
        let p = self.k64(pc);
        self.store_at(o::PC, p);
        let d = self.b.ins().iconst(I8, delay as i64);
        self.b.ins().store(MemFlagsData::trusted(), d, self.ctx, o::DELAY_SLOT);
    }
    /// Sortie si une exception vient d'être prise (le runtime a déjà placé le PC sur le vecteur).
    fn check_fault(&mut self, count: u32) {
        let f = self.b.ins().uload8(I32, MemFlagsData::trusted(), self.ctx, o::FAULT);
        self.exit_if(f, count);
    }
    fn exit_if(&mut self, cond: Value, count: u32) {
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(cond, out, &[], cont, &[]);
        self.b.switch_to_block(out);
        self.ret(count);
        self.b.switch_to_block(cont);
    }
    fn helper(&mut self, index: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32)
    }
    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.helper(index);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c)[0]
    }

    /// Exception `code` levée par l'instruction en `pc` ; termine le bloc.
    fn raise(&mut self, code: u32, pc: u64, delay: bool, count: u32) {
        self.set_fault_pc(pc, delay);
        let c = self.k32(code);
        let (ctx, s) = (self.ctx, self.sig_op);
        self.call(s, H_EXCEPTION, &[ctx, c]);
        self.ret(count);
    }

    /// Instruction rare par le runtime ; sortie si exception ; rend le drapeau « code réécrit ».
    fn runtime(&mut self, op: u32, pc: u64, delay: bool, count: u32) -> Value {
        self.set_fault_pc(pc, delay);
        let opv = self.k32(op);
        let (ctx, s) = (self.ctx, self.sig_op);
        let r = self.call(s, H_RUNTIME, &[ctx, opv]);
        let one = self.k32(1);
        let f = self.b.ins().band(r, one);
        self.exit_if(f, count);
        let two = self.k32(2);
        self.b.ins().band(r, two)
    }

    /// Adresse virtuelle d'un accès : base + déplacement, sur 32 bits.
    fn vaddr(&mut self, base: usize, imm: u32) -> Value {
        let b = self.gpr(base);
        let off = self.k64(imm as u16 as i16 as i64 as u64);
        let a = self.b.ins().iadd(b, off);
        self.lo32(a)
    }

    /// Une instruction sans saut. `count` : instructions du bloc, celle-ci comprise.
    fn instr(&mut self, op: u32, pc: u64, delay: bool, count: u32) -> Flow {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i64 as u64;
        match op >> 26 {
            0 => match op & 63 {
                0 | 2 | 3 => {
                    if op == 0 {
                        return Flow::Next;
                    }
                    let t = self.gpr(rt);
                    let t32 = self.lo32(t);
                    let s = self.k32(sa);
                    let r = match op & 63 {
                        0 => self.b.ins().ishl(t32, s),
                        2 => self.b.ins().ushr(t32, s),
                        _ => self.b.ins().sshr(t32, s),
                    };
                    let r = self.sext32(r);
                    self.set_gpr(rd, r);
                }
                4 | 6 | 7 => {
                    let t = self.gpr(rt);
                    let t32 = self.lo32(t);
                    let s = self.gpr(rs);
                    let s32 = self.lo32(s);
                    let m = self.k32(31);
                    let sh = self.b.ins().band(s32, m);
                    let r = match op & 63 {
                        4 => self.b.ins().ishl(t32, sh),
                        6 => self.b.ins().ushr(t32, sh),
                        _ => self.b.ins().sshr(t32, sh),
                    };
                    let r = self.sext32(r);
                    self.set_gpr(rd, r);
                }
                12 => {
                    self.raise(EXC_SYS, pc, delay, count);
                    return Flow::Ended;
                }
                13 => {
                    self.raise(EXC_BP, pc, delay, count);
                    return Flow::Ended;
                }
                15 => {}
                16 => {
                    let v = self.load_at(o::HI);
                    self.set_gpr(rd, v);
                }
                17 => {
                    let v = self.gpr(rs);
                    self.store_at(o::HI, v);
                }
                18 => {
                    let v = self.load_at(o::LO);
                    self.set_gpr(rd, v);
                }
                19 => {
                    let v = self.gpr(rs);
                    self.store_at(o::LO, v);
                }
                20 | 22 | 23 => {
                    let t = self.gpr(rt);
                    let s = self.gpr(rs);
                    let m = self.k64(63);
                    let sh = self.b.ins().band(s, m);
                    let r = match op & 63 {
                        20 => self.b.ins().ishl(t, sh),
                        22 => self.b.ins().ushr(t, sh),
                        _ => self.b.ins().sshr(t, sh),
                    };
                    self.set_gpr(rd, r);
                }
                24 | 25 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let (s32, t32) = (self.lo32(s), self.lo32(t));
                    let (a, b) = if op & 63 == 24 {
                        (self.b.ins().sextend(I64, s32), self.b.ins().sextend(I64, t32))
                    } else {
                        (self.b.ins().uextend(I64, s32), self.b.ins().uextend(I64, t32))
                    };
                    let p = self.b.ins().imul(a, b);
                    let lo = self.lo32(p);
                    let lo = self.sext32(lo);
                    let k32 = self.k64(32);
                    let hi = self.b.ins().ushr(p, k32);
                    let hi = self.lo32(hi);
                    let hi = self.sext32(hi);
                    self.store_at(o::LO, lo);
                    self.store_at(o::HI, hi);
                }
                32 | 34 => {
                    // ADD, SUB : exception en cas de dépassement sur 32 bits.
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let (s32, t32) = (self.lo32(s), self.lo32(t));
                    let (a, b) = (self.sext32(s32), self.sext32(t32));
                    let r = if op & 63 == 32 { self.b.ins().iadd(a, b) } else { self.b.ins().isub(a, b) };
                    let r32 = self.lo32(r);
                    let rs64 = self.sext32(r32);
                    let ov = self.b.ins().icmp(IntCC::NotEqual, r, rs64);
                    self.overflow_check(ov, pc, delay, count);
                    self.set_gpr(rd, rs64);
                }
                33 | 35 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let (s32, t32) = (self.lo32(s), self.lo32(t));
                    let r = if op & 63 == 33 { self.b.ins().iadd(s32, t32) } else { self.b.ins().isub(s32, t32) };
                    let r = self.sext32(r);
                    self.set_gpr(rd, r);
                }
                36..=39 | 42 | 43 | 45 | 47 => {
                    let s = self.gpr(rs);
                    let t = self.gpr(rt);
                    let r = match op & 63 {
                        36 => self.b.ins().band(s, t),
                        37 => self.b.ins().bor(s, t),
                        38 => self.b.ins().bxor(s, t),
                        39 => {
                            let o_ = self.b.ins().bor(s, t);
                            self.b.ins().bnot(o_)
                        }
                        42 => {
                            let c = self.b.ins().icmp(IntCC::SignedLessThan, s, t);
                            self.b01_64(c)
                        }
                        43 => {
                            let c = self.b.ins().icmp(IntCC::UnsignedLessThan, s, t);
                            self.b01_64(c)
                        }
                        45 => self.b.ins().iadd(s, t),
                        _ => self.b.ins().isub(s, t),
                    };
                    self.set_gpr(rd, r);
                }
                56 | 58 | 59 | 60 | 62 | 63 => {
                    let t = self.gpr(rt);
                    let n = if op & 63 >= 60 { sa + 32 } else { sa };
                    let k = self.k64(n as u64);
                    let r = match op & 63 {
                        56 | 60 => self.b.ins().ishl(t, k),
                        58 | 62 => self.b.ins().ushr(t, k),
                        _ => self.b.ins().sshr(t, k),
                    };
                    self.set_gpr(rd, r);
                }
                _ => {
                    // Divisions, multiplications 64 bits, DADD/DSUB, pièges.
                    self.runtime(op, pc, delay, count);
                }
            },
            1 => {
                // Pièges immédiats (les sauts sont traités à part).
                self.runtime(op, pc, delay, count);
            }
            8 => {
                let s = self.gpr(rs);
                let s32 = self.lo32(s);
                let a = self.sext32(s32);
                let i = self.k64(simm);
                let r = self.b.ins().iadd(a, i);
                let r32 = self.lo32(r);
                let r64 = self.sext32(r32);
                let ov = self.b.ins().icmp(IntCC::NotEqual, r, r64);
                self.overflow_check(ov, pc, delay, count);
                self.set_gpr(rt, r64);
            }
            9 => {
                let s = self.gpr(rs);
                let s32 = self.lo32(s);
                let i = self.k32(simm as u32);
                let r = self.b.ins().iadd(s32, i);
                let r = self.sext32(r);
                self.set_gpr(rt, r);
            }
            10 | 11 => {
                let s = self.gpr(rs);
                let i = self.k64(simm);
                let cc = if op >> 26 == 10 { IntCC::SignedLessThan } else { IntCC::UnsignedLessThan };
                let c = self.b.ins().icmp(cc, s, i);
                let r = self.b01_64(c);
                self.set_gpr(rt, r);
            }
            12..=14 => {
                let s = self.gpr(rs);
                let i = self.k64(imm as u64);
                let r = match op >> 26 {
                    12 => self.b.ins().band(s, i),
                    13 => self.b.ins().bor(s, i),
                    _ => self.b.ins().bxor(s, i),
                };
                self.set_gpr(rt, r);
            }
            15 => {
                let v = self.k64(((imm << 16) as i32) as i64 as u64);
                self.set_gpr(rt, v);
            }
            16 => {
                // COP0 : MTC0, TLB, ERET… ; le bloc s'arrête ensuite (interruptions, traduction).
                self.runtime(op, pc, delay, count);
                return Flow::EndAfter;
            }
            25 => {
                let s = self.gpr(rs);
                let i = self.k64(simm);
                let r = self.b.ins().iadd(s, i);
                self.set_gpr(rt, r);
            }
            32 | 33 | 35 | 36 | 37 | 39 | 55 => {
                let kind = match op >> 26 {
                    32 => 0,
                    36 => 1,
                    33 => 2,
                    37 => 3,
                    35 => 4,
                    39 => 5,
                    _ => 6,
                };
                self.set_fault_pc(pc, delay);
                let va = self.vaddr(rs, imm);
                let k = self.k32(kind);
                let (ctx, s) = (self.ctx, self.sig_load);
                let v = self.call(s, H_LOAD, &[ctx, va, k]);
                self.check_fault(count);
                self.set_gpr(rt, v);
            }
            40 | 41 | 43 | 63 => {
                let kind = match op >> 26 {
                    40 => 0,
                    41 => 1,
                    43 => 2,
                    _ => 3,
                };
                self.set_fault_pc(pc, delay);
                let va = self.vaddr(rs, imm);
                let v = self.gpr(rt);
                let k = self.k32(kind);
                let (ctx, s) = (self.ctx, self.sig_store);
                let r = self.call(s, H_STORE, &[ctx, va, v, k]);
                let one = self.k32(1);
                let f = self.b.ins().band(r, one);
                self.exit_if(f, count);
                // Code réécrit (cette page ou une autre traduite) : sortie après l'instruction.
                let two = self.k32(2);
                let d = self.b.ins().band(r, two);
                let out = self.b.create_block();
                let cont = self.b.create_block();
                self.b.ins().brif(d, out, &[], cont, &[]);
                self.b.switch_to_block(out);
                if delay {
                    // Dans un créneau de retard, le saut décide de la suite : rien à faire ici.
                    self.b.ins().jump(cont, &[]);
                } else {
                    self.exit_const(pc + 4, count);
                }
                self.b.switch_to_block(cont);
            }
            47 => {}
            _ => {
                // FPU (sauf BC1), COP2/3, accès non alignés, LL/SC, DADDI…
                let dirty = self.runtime(op, pc, delay, count);
                if !delay && matches!(op >> 26, 42 | 44 | 45 | 46 | 56 | 57 | 60 | 61) {
                    let out = self.b.create_block();
                    let cont = self.b.create_block();
                    self.b.ins().brif(dirty, out, &[], cont, &[]);
                    self.b.switch_to_block(out);
                    self.exit_const(pc + 4, count);
                    self.b.switch_to_block(cont);
                }
            }
        }
        Flow::Next
    }

    fn overflow_check(&mut self, ov: Value, pc: u64, delay: bool, count: u32) {
        let out = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(ov, out, &[], cont, &[]);
        self.b.switch_to_block(out);
        self.raise(EXC_OV, pc, delay, count);
        self.b.switch_to_block(cont);
    }

    /// Saut en `pc` et son créneau de retard `slot` ; termine le bloc.
    fn branch(&mut self, op: u32, pc: u64, slot: u32, count: u32) {
        let rs = ((op >> 21) & 31) as usize;
        let rt = ((op >> 16) & 31) as usize;
        let rd = ((op >> 11) & 31) as usize;
        let simm = (op & 0xFFFF) as u16 as i16 as i64 as u64;
        let link = pc.wrapping_add(8);
        let bt = pc.wrapping_add(4).wrapping_add(simm << 2);
        let after = pc.wrapping_add(8);
        let slot_count = count + 1;
        // Condition (et cible dynamique) lues avant le créneau de retard.
        enum Target {
            Const(u64),
            Dyn(Value),
        }
        let (cond, likely, target, link_reg): (Option<Value>, bool, Target, Option<usize>) = match op >> 26 {
            0 => {
                let t = self.gpr(rs);
                (None, false, Target::Dyn(t), if op & 63 == 9 { Some(rd) } else { None })
            }
            1 => {
                let s = self.gpr(rs);
                let z = self.k64(0);
                let c = if rt & 1 == 0 { self.b.ins().icmp(IntCC::SignedLessThan, s, z) } else { self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, s, z) };
                (Some(c), rt & 2 != 0, Target::Const(bt), if rt & 16 != 0 { Some(31) } else { None })
            }
            2 | 3 => {
                let t = (pc.wrapping_add(4) & 0xFFFF_FFFF_F000_0000) | ((op as u64 & 0x03FF_FFFF) << 2);
                (None, false, Target::Const(t), if op >> 26 == 3 { Some(31) } else { None })
            }
            4 | 5 | 20 | 21 => {
                let s = self.gpr(rs);
                let t = self.gpr(rt);
                let cc = if op >> 26 & 1 == 0 { IntCC::Equal } else { IntCC::NotEqual };
                let c = self.b.ins().icmp(cc, s, t);
                (Some(c), op >> 26 >= 20, Target::Const(bt), None)
            }
            6 | 7 | 22 | 23 => {
                let s = self.gpr(rs);
                let z = self.k64(0);
                let cc = if op >> 26 & 1 == 0 { IntCC::SignedLessThanOrEqual } else { IntCC::SignedGreaterThan };
                let c = self.b.ins().icmp(cc, s, z);
                (Some(c), op >> 26 >= 22, Target::Const(bt), None)
            }
            _ => {
                // BC1F, BC1T, BC1FL, BC1TL
                let f = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::FCR31);
                let bit = self.k32(1 << 23);
                let v = self.b.ins().band(f, bit);
                let z = self.k32(0);
                let c = if rt & 1 != 0 { self.b.ins().icmp(IntCC::NotEqual, v, z) } else { self.b.ins().icmp(IntCC::Equal, v, z) };
                (Some(c), rt & 2 != 0, Target::Const(bt), None)
            }
        };
        if let Some(r) = link_reg {
            let l = self.k64(link);
            self.set_gpr(r, l);
        }
        let go = |e: &mut Self, target: &Target| match target {
            Target::Const(t) => e.exit_const(*t, slot_count),
            Target::Dyn(v) => e.exit_dyn(*v, slot_count),
        };
        match (cond, likely) {
            (None, _) => {
                if let Flow::Next | Flow::EndAfter = self.instr(slot, pc + 4, true, slot_count) {
                    go(self, &target);
                }
            }
            (Some(c), false) => {
                if let Flow::Next | Flow::EndAfter = self.instr(slot, pc + 4, true, slot_count) {
                    let yes = self.b.create_block();
                    let no = self.b.create_block();
                    self.b.ins().brif(c, yes, &[], no, &[]);
                    self.b.switch_to_block(yes);
                    go(self, &target);
                    self.b.switch_to_block(no);
                    self.exit_const(after, slot_count);
                }
            }
            (Some(c), true) => {
                // Saut « likely » : le créneau de retard n'est exécuté que si le saut est pris.
                let yes = self.b.create_block();
                let no = self.b.create_block();
                self.b.ins().brif(c, yes, &[], no, &[]);
                self.b.switch_to_block(yes);
                if let Flow::Next | Flow::EndAfter = self.instr(slot, pc + 4, true, slot_count) {
                    go(self, &target);
                }
                self.b.switch_to_block(no);
                self.exit_const(after, count);
            }
        }
    }
}
