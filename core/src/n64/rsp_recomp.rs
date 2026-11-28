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
use cranelift_codegen::ir::types::{I16, I16X8, I32, I32X4, I64, I8, I8X16};
use cranelift_codegen::ir::{AbiParam, ConstantData, Endianness, Function, InstBuilder, MemFlagsData, SigRef, Signature, Type, UserFuncName, Value};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

use super::rsp::offsets as o;

pub const MAX_INSTRUCTIONS: usize = 64;
/// Instructions au plus par appel depuis la boucle : au-delà, un bloc rend la main au lieu d'enchaîner
/// (le RDP et les autres composants avancent dans la boucle).
const CHAIN_BUDGET: i64 = 2048;

/// Signature des blocs : (RSP, instructions déjà faites dans l'appel) → instructions faites ; convention
/// « tail » (un bloc saute au suivant par un appel terminal).
fn block_sig() -> Signature {
    let mut sig = Signature::new(cranelift_codegen::isa::CallConv::Tail);
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I32));
    sig.returns.push(AbiParam::new(I32));
    sig
}

/// Entrée appelée depuis Rust (convention C) : (RSP, bloc) → instructions faites.
pub fn build_entry(isa: &dyn TargetIsa) -> Function {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(I64));
    sig.params.push(AbiParam::new(I64));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let (ctx, f) = (b.block_params(entry)[0], b.block_params(entry)[1]);
    let ts = b.import_signature(block_sig());
    let zero = b.ins().iconst(I32, 0);
    let c = b.ins().call_indirect(ts, f, &[ctx, zero]);
    let r = b.inst_results(c)[0];
    b.ins().return_(&[r]);
    b.seal_all_blocks();
    b.finalize(isa.frontend_config());
    func
}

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
/// (RSP, entrée) → réciproque (VRCP) sur 32 bits, sans effet sur l'état.
pub const H_RCP: usize = 8;
/// (RSP, entrée) → inverse de la racine (VRSQ), sans effet sur l'état.
pub const H_RSQ: usize = 9;
/// Première des 64 fonctions vectorielles (indice + champ de fonction) : (RSP, e, vt, vs, vd).
pub const H_VU: usize = 16;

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
    let mut func = Function::with_name_signature(UserFuncName::default(), block_sig());
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];
    let acc = b.block_params(entry)[1];
    let tail_sig = b.import_signature(block_sig());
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
    let sig4 = mk(&mut b, &[I64, I32, I32, I32, I32]);
    let mut e = Emitter { b, ctx, sig0, sig1, sig2, sig3, sig4, rc: [None; 32], vc: [None; 32], ac: [None; 2], fl: [None; 5], acc, tail_sig };
    let mut pc = start & 0xFFC;
    let mut count: u32 = 0;
    loop {
        if count as usize >= limit || (count > 0 && pc == 0) {
            e.exit_const(pc, count, true);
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
                e.exit_const((pc + 4) & 0xFFC, count, false);
                break;
            }
            Flow::Ended => {
                e.exit_const((pc + 4) & 0xFFC, count, false);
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
    sig4: SigRef,
    /// Valeurs gardées pendant le bloc (registres scalaires, vectoriels, accumulateur haut/milieu et bas)
    /// et drapeau « changée » : écrites dans l'état avant un appel au runtime et à la sortie du bloc.
    rc: [Option<(Value, bool)>; 32],
    vc: [Option<(Value, bool)>; 32],
    ac: [Option<([Value; 2], bool)>; 2],
    /// Drapeaux VCO_C, VCO_NE, VCC_LO, VCC_HI, VCE gardés en masques par élément (I16X8) et drapeau
    /// « changé » : octets écrits dans l'état aux mêmes moments que les registres.
    fl: [Option<(Value, bool)>; 5],
    /// Instructions déjà faites dans cet appel (blocs enchaînés).
    acc: Value,
    tail_sig: SigRef,
}

impl Emitter<'_> {
    fn k(&mut self, v: u32) -> Value {
        self.b.ins().iconst(I32, v as i64)
    }
    fn r(&mut self, i: usize) -> Value {
        if i == 0 {
            return self.k(0);
        }
        if let Some((v, _)) = self.rc[i] {
            return v;
        }
        let v = self.b.ins().load(I32, MemFlagsData::trusted(), self.ctx, o::R + 4 * i as i32);
        self.rc[i] = Some((v, false));
        v
    }
    fn set_r(&mut self, i: usize, v: Value) {
        if i != 0 {
            self.rc[i] = Some((v, true));
        }
    }
    /// Registre scalaire changé écrit dans l'état (gardé).
    fn flush_r(&mut self, i: usize) {
        if let Some((v, true)) = self.rc[i] {
            self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, o::R + 4 * i as i32);
            self.rc[i] = Some((v, false));
        }
    }
    fn flush_v(&mut self, i: usize) {
        if let Some((v, true)) = self.vc[i] {
            self.b.ins().store(Self::vfl(), v, self.ctx, o::VR + 16 * i as i32);
            self.vc[i] = Some((v, false));
        }
    }
    /// Valeurs changées écrites dans l'état ; `mark` : elles comptent ensuite comme écrites (faux à une
    /// sortie : les autres chemins du bloc écrivent les leurs).
    fn flush_all(&mut self, mark: bool) {
        for i in 1..32 {
            if let Some((v, true)) = self.rc[i] {
                self.b.ins().store(MemFlagsData::trusted(), v, self.ctx, o::R + 4 * i as i32);
                if mark {
                    self.rc[i] = Some((v, false));
                }
            }
        }
        for i in 0..32 {
            if let Some((v, true)) = self.vc[i] {
                self.b.ins().store(Self::vfl(), v, self.ctx, o::VR + 16 * i as i32);
                if mark {
                    self.vc[i] = Some((v, false));
                }
            }
        }
        for k in 0..5 {
            if let Some((m, true)) = self.fl[k] {
                let b = self.b.ins().vhigh_bits(I8, m);
                self.b.ins().store(MemFlagsData::trusted(), b, self.ctx, Self::FLAG_OFF[k]);
                if mark {
                    self.fl[k] = Some((m, false));
                }
            }
        }
        for (k, off) in [o::ACC_HM, o::ACC_L].into_iter().enumerate() {
            if let Some((v, true)) = self.ac[k] {
                self.b.ins().store(Self::vfl(), v[0], self.ctx, off);
                self.b.ins().store(Self::vfl(), v[1], self.ctx, off + 16);
                if mark {
                    self.ac[k] = Some((v, false));
                }
            }
        }
    }
    fn forget_all(&mut self) {
        self.rc = [None; 32];
        self.vc = [None; 32];
        self.ac = [None; 2];
        self.fl = [None; 5];
    }
    /// Appel d'une routine du runtime qui lit et change l'état : valeurs gardées écrites avant, relues
    /// après (à n'appeler que sur le chemin principal du bloc).
    fn call(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        self.flush_all(true);
        let r = self.call_raw(sig, index, args);
        self.forget_all();
        r
    }
    /// Appel d'une routine qui ne touche pas aux registres gardés (DMEM, ou registre préparé à part).
    fn call_raw(&mut self, sig: SigRef, index: usize, args: &[Value]) -> Value {
        let p = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::HELPERS + 8 * index as i32);
        let c = self.b.ins().call_indirect(sig, p, args);
        self.b.inst_results(c)[0]
    }
    /// Accès à la DMEM : direct si l'adresse ne déborde pas de la fin (grand-boutiste), sinon par le
    /// runtime (octets repliés sur 4 Ko). `store` : valeur à ranger ; sinon chargement (valeur rendue).
    fn dmem_access(&mut self, addr: Value, size: u32, store: Option<Value>, kind: u32) -> Value {
        let m = self.k(0xFFF);
        let a = self.b.ins().band(addr, m);
        let limit = self.k(0x1000 - size);
        let fits = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, limit);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I32);
        self.b.ins().brif(fits, fast, &[], slow, &[]);
        // Direct.
        self.b.switch_to_block(fast);
        let base = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::DMEM_PTR);
        let a64 = self.b.ins().uextend(I64, a);
        let p = self.b.ins().iadd(base, a64);
        let fl = MemFlagsData::trusted();
        let fast_v = match (store, size) {
            (Some(v), 1) => {
                self.b.ins().istore8(fl, v, p, 0);
                self.k(0)
            }
            (Some(v), 2) => {
                let v16 = self.b.ins().ireduce(cranelift_codegen::ir::types::I16, v);
                let sw = self.b.ins().bswap(v16);
                self.b.ins().store(fl, sw, p, 0);
                self.k(0)
            }
            (Some(v), _) => {
                let sw = self.b.ins().bswap(v);
                self.b.ins().store(fl, sw, p, 0);
                self.k(0)
            }
            (None, 1) => {
                if kind == 0 {
                    self.b.ins().sload8(I32, fl, p, 0)
                } else {
                    self.b.ins().uload8(I32, fl, p, 0)
                }
            }
            (None, 2) => {
                let h = self.b.ins().load(cranelift_codegen::ir::types::I16, fl, p, 0);
                let h = self.b.ins().bswap(h);
                if kind == 2 {
                    self.b.ins().sextend(I32, h)
                } else {
                    self.b.ins().uextend(I32, h)
                }
            }
            (None, _) => {
                let w = self.b.ins().load(I32, fl, p, 0);
                self.b.ins().bswap(w)
            }
        };
        self.b.ins().jump(done, &[fast_v.into()]);
        // Débordement : par le runtime.
        self.b.switch_to_block(slow);
        let ctx = self.ctx;
        let kv = self.k(kind);
        let slow_v = match store {
            Some(v) => {
                let sig = self.sig3;
                self.call_raw(sig, H_STORE, &[ctx, addr, v, kv]);
                self.k(0)
            }
            None => {
                let sig = self.sig2;
                self.call_raw(sig, H_LOAD, &[ctx, addr, kv])
            }
        };
        self.b.ins().jump(done, &[slow_v.into()]);
        self.b.switch_to_block(done);
        self.b.block_params(done)[0]
    }

    /// Chargement ou rangement vectoriel direct pour les cas courants (LSV, LLV, LDV, LQV et leurs
    /// rangements, élément pair, sans débordement) ; faux si le cas passe par le runtime.
    fn vec_mem(&mut self, op: u32, load: bool) -> bool {
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as i32;
        let base = ((op >> 21) & 31) as usize;
        let vt = ((op >> 16) & 31) as i32;
        match (kind, load) {
            (4 | 5, true) => return self.vec_load_qr(op),
            (6 | 7, true) => return self.vec_load_pu(op),
            (0..=3, _) if kind == 0 || e & 1 != 0 || e as u32 + (1 << kind) > 16 => return self.vec_mem_bytes(op, load),
            (6 | 7, false) => return self.vec_mem_bytes(op, load),
            _ => {}
        }
        let size: u32 = match kind {
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            _ => return false,
        };
        if e & 1 != 0 || (kind == 4 && e != 0) || (e as u32 + size > 16) {
            return false;
        }
        let off = (((op & 0x7F) as i32) << 25 >> 25) * size as i32;
        // La routine (chemin lent) relit le registre de base dans l'état.
        self.flush_r(base);
        let b = self.r(base);
        let o_ = self.k(off as u32);
        let addr = self.b.ins().iadd(b, o_);
        let m = self.k(0xFFF);
        let a = self.b.ins().band(addr, m);
        let lim = self.k(0x1000 - size);
        let mut ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, lim);
        if kind == 4 {
            let m15 = self.k(15);
            let lo = self.b.ins().band(a, m15);
            let z = self.k(0);
            let al = self.b.ins().icmp(IntCC::Equal, lo, z);
            ok = self.b.ins().band(ok, al);
        }
        // Chemin direct en SIMD sur le registre gardé : octet b du registre à la place b^1 de son image
        // (éléments de 16 bits petits-boutistes), un seul shuffle.
        let vtu = vt as u32;
        let old = self.load_v(vtu);
        let cached = self.vc[vt as usize].is_some_and(|c| c.1);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I16X8);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let dp = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::DMEM_PTR);
        let a64 = self.b.ins().uextend(I64, a);
        let p = self.b.ins().iadd(dp, a64);
        let fl = MemFlagsData::trusted();
        let (ity, vty) = match size {
            2 => (I16, I16X8),
            4 => (I32, I32X4),
            8 => (I64, cranelift_codegen::ir::types::I64X2),
            _ => (I64, I8X16),
        };
        let old8 = self.b.ins().bitcast(I8X16, Self::le(), old);
        let (e, n) = (e as usize, size as usize);
        let r = if load {
            let x = self.b.ins().load(ity, fl, p, 0);
            let v = self.b.ins().splat(vty, x);
            let v8 = self.b.ins().bitcast(I8X16, Self::le(), v);
            let idx: Vec<u8> = (0..16usize).map(|k| { let bb = k ^ 1; if bb >= e && bb < e + n { (bb - e) as u8 } else { 16 + k as u8 } }).collect();
            let imm = self.b.func.dfg.immediates.push(ConstantData::from(idx));
            let r8 = self.b.ins().shuffle(v8, old8, imm);
            self.b.ins().bitcast(I16X8, Self::le(), r8)
        } else {
            let idx: Vec<u8> = (0..16usize).map(|j| if j < n { ((e + j) ^ 1) as u8 } else { 0 }).collect();
            let imm = self.b.func.dfg.immediates.push(ConstantData::from(idx));
            let s8 = self.b.ins().shuffle(old8, old8, imm);
            if n == 16 {
                self.b.ins().store(Self::vfl(), s8, p, 0);
            } else {
                let sv = self.b.ins().bitcast(vty, Self::le(), s8);
                let x = self.b.ins().extractlane(sv, 0);
                self.b.ins().store(fl, x, p, 0);
            }
            old
        };
        self.b.ins().jump(done, &[r.into()]);
        self.b.switch_to_block(slow);
        if cached {
            // Valeur gardée et changée : écrite pour la routine (l'état gardé ne change pas).
            self.b.ins().store(Self::vfl(), old, self.ctx, o::VR + 16 * vt);
        }
        let opv = self.k(op);
        let ctx = self.ctx;
        let s = self.sig1;
        self.call_raw(s, if load { H_LWC2 } else { H_SWC2 }, &[ctx, opv]);
        let v = if load { self.b.ins().load(I16X8, Self::vfl(), self.ctx, o::VR + 16 * vt) } else { old };
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(done);
        if load {
            let r = self.b.block_params(done)[0];
            self.store_v(vtu, r);
        }
        true
    }

    // --- Unité vectorielle en SIMD ---
    //
    // Registres : 8 éléments de 16 bits (I16X8, élément 0 en tête). Accumulateur : bits 47-16 et 15-0
    // de chaque élément dans deux tableaux de 8 × i32, traités en deux moitiés I32X4 (éléments 0-3 et
    // 4-7). Mêmes résultats que `Rsp::vu_exec` (vérifiable avec N64_VERIFY_RSP).

    /// Adresse en DMEM (12 bits) d'un LWC2/SWC2 : base + décalage × `scale` ; le registre de base est
    /// écrit dans l'état (le runtime le relit sur le chemin lent).
    fn vec_addr(&mut self, op: u32, scale: i32) -> Value {
        let base = ((op >> 21) & 31) as usize;
        let off = (((op & 0x7F) as i32) << 25 >> 25) * scale;
        self.flush_r(base);
        let b = self.r(base);
        let o_ = self.k(off as u32);
        let addr = self.b.ins().iadd(b, o_);
        let m = self.k(0xFFF);
        self.b.ins().band(addr, m)
    }

    fn bytes16(&mut self, bytes: [u8; 16]) -> Value {
        let c = self.b.func.dfg.constants.insert(ConstantData::from(bytes.to_vec()));
        self.b.ins().vconst(I8X16, c)
    }

    fn splat8(&mut self, v: Value) -> Value {
        let v8 = self.b.ins().ireduce(I8, v);
        self.b.ins().splat(I8X16, v8)
    }

    fn le() -> MemFlagsData {
        MemFlagsData::new().with_endianness(Endianness::Little)
    }

    /// LQV / LRV, tout élément et tout alignement : la ligne de 16 octets de la DMEM qui les contient,
    /// octets choisis par `swizzle` (octet b du registre dans l'octet b^1 de son image en mémoire, éléments
    /// de 16 bits petits-boutistes), les autres gardés. Jamais de débordement : la ligne est alignée.
    fn vec_load_qr(&mut self, op: u32) -> bool {
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as u32;
        let vt = (op >> 16) & 31;
        let a = self.vec_addr(op, 16);
        let m15 = self.k(15);
        let o_ = self.b.ins().band(a, m15);
        let mf0 = self.k(0xFF0);
        let line = self.b.ins().band(a, mf0);
        let dp = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::DMEM_PTR);
        let l64 = self.b.ins().uextend(I64, line);
        let p = self.b.ins().iadd(dp, l64);
        let mem = self.b.ins().load(I8X16, Self::vfl(), p, 0);
        let kk: [u8; 16] = std::array::from_fn(|k| (k ^ 1) as u8);
        let kv = self.bytes16(kk);
        let (idx, mask) = if kind == 4 {
            // Octet b ← mémoire[o + b − e] pour 0 ≤ b − e < 16 − o.
            let ke = self.bytes16(std::array::from_fn(|k| ((k ^ 1) as u8).wrapping_sub(e as u8)));
            let os = self.splat8(o_);
            let idx = self.b.ins().iadd(ke, os);
            let s16 = self.k(16);
            let lim = self.b.ins().isub(s16, o_);
            let lim = self.splat8(lim);
            let mask = self.b.ins().icmp(IntCC::UnsignedLessThan, ke, lim);
            (idx, mask)
        } else {
            // LRV : octet b ← mémoire[b − (16 − o + e)] pour b ≥ 16 − o + e.
            let c = self.k(16 + e);
            let first = self.b.ins().isub(c, o_);
            let fs = self.splat8(first);
            let idx = self.b.ins().isub(kv, fs);
            let os = self.splat8(o_);
            let mask = self.b.ins().icmp(IntCC::UnsignedLessThan, idx, os);
            (idx, mask)
        };
        let got = self.b.ins().swizzle(mem, idx);
        let old16 = self.load_v(vt);
        let old = self.b.ins().bitcast(I8X16, Self::le(), old16);
        let r = self.b.ins().bitselect(mask, got, old);
        let r16 = self.b.ins().bitcast(I16X8, Self::le(), r);
        self.store_v(vt, r16);
        true
    }

    /// LPV / LUV : huit octets (à partir de l'adresse alignée sur 8, tournés de o − e) en haut de chaque
    /// élément (LPV), ou décalés de 7 (LUV). Runtime si les 16 octets lus dépassent la DMEM.
    fn vec_load_pu(&mut self, op: u32) -> bool {
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as u32;
        let vt = (op >> 16) & 31;
        let a = self.vec_addr(op, 8);
        let m7 = self.k(7);
        let o_ = self.b.ins().band(a, m7);
        let al = self.b.ins().isub(a, o_);
        let lim = self.k(0xFF0);
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, al, lim);
        self.flush_v(vt as usize);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.append_block_param(done, I16X8);
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let dp = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::DMEM_PTR);
        let a64 = self.b.ins().uextend(I64, al);
        let p = self.b.ins().iadd(dp, a64);
        let mem = self.b.ins().load(I8X16, Self::vfl(), p, 0);
        // Octet 2i+1 (haut de l'élément i) ← mémoire[(o − e + i) & 15] ; octets bas à zéro (indice ≥ 16).
        let q = self.bytes16(std::array::from_fn(|k| if k & 1 == 1 { ((k >> 1) as u8).wrapping_add(16).wrapping_sub(e as u8) } else { 0 }));
        let os = self.splat8(o_);
        let idx = self.b.ins().iadd(q, os);
        let f15 = self.bytes16([15; 16]);
        let idx = self.b.ins().band(idx, f15);
        let z = self.bytes16(std::array::from_fn(|k| if k & 1 == 0 { 0xFF } else { 0 }));
        let idx = self.b.ins().bor(idx, z);
        let got = self.b.ins().swizzle(mem, idx);
        let mut r16 = self.b.ins().bitcast(I16X8, Self::le(), got);
        if kind == 7 {
            let one = self.k(1);
            r16 = self.b.ins().ushr(r16, one);
        }
        self.b.ins().jump(done, &[r16.into()]);
        self.b.switch_to_block(slow);
        let opv = self.k(op);
        let ctx = self.ctx;
        let s = self.sig1;
        self.call_raw(s, H_LWC2, &[ctx, opv]);
        let v = self.b.ins().load(I16X8, Self::vfl(), self.ctx, o::VR + 16 * vt as i32);
        self.b.ins().jump(done, &[v.into()]);
        self.b.switch_to_block(done);
        let r = self.b.block_params(done)[0];
        self.store_v(vt, r);
        true
    }

    /// LBV … LDV / SBV … SDV de tout élément, SPV / SUV : octet par octet entre la DMEM et l'image du
    /// registre dans l'état. Runtime si l'accès dépasse la DMEM.
    fn vec_mem_bytes(&mut self, op: u32, load: bool) -> bool {
        let kind = (op >> 11) & 31;
        let e = ((op >> 7) & 15) as usize;
        let vt = ((op >> 16) & 31) as usize;
        let n: u32 = if kind >= 6 { 8 } else { 1 << kind };
        let a = self.vec_addr(op, n as i32);
        let lim = self.k(0x1000 - n);
        let ok = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, a, lim);
        self.flush_v(vt);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().brif(ok, fast, &[], slow, &[]);
        self.b.switch_to_block(fast);
        let dp = self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, o::DMEM_PTR);
        let a64 = self.b.ins().uextend(I64, a);
        let p = self.b.ins().iadd(dp, a64);
        let fl = MemFlagsData::trusted();
        let vbase = o::VR + 16 * vt as i32;
        for i in 0..n as usize {
            if kind >= 6 {
                let idx = (e + i) & 15;
                let h = self.b.ins().load(I16, fl, self.ctx, vbase + 2 * (idx & 7) as i32);
                let sh = if (idx < 8) == (kind == 6) { 8 } else { 7 };
                let s = self.b.ins().iconst(I16, sh);
                let h = self.b.ins().ushr(h, s);
                let byte = self.b.ins().ireduce(I8, h);
                self.b.ins().store(fl, byte, p, i as i32);
            } else if load {
                if e + i < 16 {
                    let byte = self.b.ins().load(I8, fl, p, i as i32);
                    self.b.ins().store(fl, byte, self.ctx, vbase + ((e + i) ^ 1) as i32);
                }
            } else {
                let byte = self.b.ins().load(I8, fl, self.ctx, vbase + (((e + i) & 15) ^ 1) as i32);
                self.b.ins().store(fl, byte, p, i as i32);
            }
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(slow);
        let opv = self.k(op);
        let ctx = self.ctx;
        let s = self.sig1;
        self.call_raw(s, if load { H_LWC2 } else { H_SWC2 }, &[ctx, opv]);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        if load {
            self.vc[vt] = None;
        }
        true
    }

    /// MFC2 (tout élément), MTC2 (élément pair), CFC2, CTC2 traduits (mêmes effets que `Rsp::cop2`) ;
    /// faux si le cas passe par le runtime.
    fn cop2_move(&mut self, op: u32) -> bool {
        let rs = (op >> 21) & 31;
        let rt = ((op >> 16) & 31) as usize;
        let rd = (op >> 11) & 31;
        let e = (op >> 7) & 15;
        let fl = MemFlagsData::trusted();
        let flags = |rd: u32| match rd & 3 {
            0 => (o::VCO_NE, Some(o::VCO_C)),
            1 => (o::VCC_HI, Some(o::VCC_LO)),
            _ => (o::VCE, None),
        };
        match rs {
            0 => {
                let v = self.load_v(rd);
                let x = if e & 1 == 0 {
                    let h = self.b.ins().extractlane(v, (e >> 1) as u8);
                    self.b.ins().sextend(I32, h)
                } else {
                    // Octet bas de l'élément e/2 en haut, octet haut de l'élément suivant (modulo 8) en bas.
                    let a = self.b.ins().extractlane(v, (e >> 1) as u8);
                    let b = self.b.ins().extractlane(v, (((e + 1) & 15) >> 1) as u8);
                    let a = self.b.ins().uextend(I32, a);
                    let b = self.b.ins().uextend(I32, b);
                    let s8 = self.k(8);
                    let hi = self.b.ins().ishl(a, s8);
                    let lo = self.b.ins().ushr(b, s8);
                    let w = self.b.ins().bor(hi, lo);
                    let s16 = self.k(16);
                    let w = self.b.ins().ishl(w, s16);
                    self.b.ins().sshr(w, s16)
                };
                self.set_r(rt, x);
                true
            }
            4 if e & 1 == 0 => {
                let t = self.r(rt);
                let h = self.b.ins().ireduce(I16, t);
                let v = self.load_v(rd);
                let v = self.b.ins().insertlane(v, h, (e >> 1) as u8);
                self.store_v(rd, v);
                true
            }
            2 => {
                let (hi_off, lo_off) = flags(rd);
                let x = match lo_off {
                    Some(lo_off) => {
                        let hi = self.flag_byte(hi_off);
                        let lo = self.flag_byte(lo_off);
                        let s8 = self.k(8);
                        let hi = self.b.ins().ishl(hi, s8);
                        let w = self.b.ins().bor(hi, lo);
                        let s16 = self.k(16);
                        let w = self.b.ins().ishl(w, s16);
                        self.b.ins().sshr(w, s16)
                    }
                    None => self.flag_byte(hi_off),
                };
                self.set_r(rt, x);
                true
            }
            6 => {
                let t = self.r(rt);
                let (hi_off, lo_off) = flags(rd);
                // Écrits dans l'état : les masques gardés de ces drapeaux sont oubliés.
                self.fl[Self::flag_index(hi_off)] = None;
                if let Some(lo_off) = lo_off {
                    self.fl[Self::flag_index(lo_off)] = None;
                }
                match lo_off {
                    Some(lo_off) => {
                        self.b.ins().istore8(fl, t, self.ctx, lo_off);
                        let s8 = self.k(8);
                        let hi = self.b.ins().ushr(t, s8);
                        self.b.ins().istore8(fl, hi, self.ctx, hi_off);
                    }
                    None => {
                        self.b.ins().istore8(fl, t, self.ctx, hi_off);
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn vfl() -> MemFlagsData {
        MemFlagsData::new().with_notrap()
    }
    fn load_v(&mut self, reg: u32) -> Value {
        if let Some((v, _)) = self.vc[reg as usize] {
            return v;
        }
        let v = self.b.ins().load(I16X8, Self::vfl(), self.ctx, o::VR + 16 * reg as i32);
        self.vc[reg as usize] = Some((v, false));
        v
    }
    fn store_v(&mut self, reg: u32, v: Value) {
        self.vc[reg as usize] = Some((v, true));
    }
    /// Accumulateur : `off` vaut o::ACC_HM ou o::ACC_L.
    fn load_pair(&mut self, off: i32) -> [Value; 2] {
        debug_assert!(off == o::ACC_HM || off == o::ACC_L);
        let k = (off == o::ACC_L) as usize;
        if let Some((v, _)) = self.ac[k] {
            return v;
        }
        let v = [self.b.ins().load(I32X4, Self::vfl(), self.ctx, off), self.b.ins().load(I32X4, Self::vfl(), self.ctx, off + 16)];
        self.ac[k] = Some((v, false));
        v
    }
    fn store_pair(&mut self, off: i32, v: [Value; 2]) {
        debug_assert!(off == o::ACC_HM || off == o::ACC_L);
        self.ac[(off == o::ACC_L) as usize] = Some((v, true));
    }
    fn vconst16(&mut self, lanes: [u16; 8]) -> Value {
        let bytes: Vec<u8> = lanes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let c = self.b.func.dfg.constants.insert(ConstantData::from(bytes));
        self.b.ins().vconst(I16X8, c)
    }
    fn splat32(&mut self, v: i32) -> Value {
        let k = self.b.ins().iconst(I32, v as u32 as i64);
        self.b.ins().splat(I32X4, k)
    }
    /// `vt` vu par chaque élément selon le sélecteur `e`.
    fn sel_t(&mut self, vt: u32, e: u32) -> Value {
        match e {
            0 | 1 => self.load_v(vt),
            8..=15 => {
                let v = self.load_v(vt);
                let x = self.b.ins().extractlane(v, (e & 7) as u8);
                self.b.ins().splat(I16X8, x)
            }
            _ => {
                let v16 = self.load_v(vt);
                let v = self.b.ins().bitcast(I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v16);
                let mut mask = Vec::with_capacity(16);
                for i in 0..8usize {
                    let src = super::rsp::sel(e, i) as u8;
                    mask.push(2 * src);
                    mask.push(2 * src + 1);
                }
                let imm = self.b.func.dfg.immediates.push(ConstantData::from(mask));
                let sh = self.b.ins().shuffle(v, v, imm);
                self.b.ins().bitcast(I16X8, MemFlagsData::new().with_endianness(Endianness::Little), sh)
            }
        }
    }
    fn widen(&mut self, v: Value, signed: bool) -> [Value; 2] {
        if signed {
            [self.b.ins().swiden_low(v), self.b.ins().swiden_high(v)]
        } else {
            [self.b.ins().uwiden_low(v), self.b.ins().uwiden_high(v)]
        }
    }
    /// Deux moitiés I32X4 ramenées en I16X8 en gardant les 16 bits bas (sans saturation).
    fn trunc16(&mut self, v: [Value; 2]) -> Value {
        let sh = self.k(16);
        let a = self.b.ins().ishl(v[0], sh);
        let a = self.b.ins().sshr(a, sh);
        let b = self.b.ins().ishl(v[1], sh);
        let b = self.b.ins().sshr(b, sh);
        self.b.ins().snarrow(a, b)
    }
    fn clamp_s(&mut self, hm: [Value; 2]) -> Value {
        self.b.ins().snarrow(hm[0], hm[1])
    }
    fn clamp_u(&mut self, hm: [Value; 2]) -> Value {
        let lim = self.splat32(0x7FFF);
        let ff = self.splat32(0xFFFF);
        let mut h = [hm[0]; 2];
        for k in 0..2 {
            let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, hm[k], lim);
            h[k] = self.b.ins().bitselect(gt, ff, hm[k]);
        }
        self.b.ins().unarrow(h[0], h[1])
    }
    /// Bas de l'accumulateur, saturé selon le haut (VMADN, VMADL).
    fn clamp_lo(&mut self, hm: [Value; 2], l: [Value; 2]) -> Value {
        let lo = self.trunc16(l);
        let mn = self.splat32(-32768);
        let mx = self.splat32(32767);
        let lt = [self.b.ins().icmp(IntCC::SignedLessThan, hm[0], mn), self.b.ins().icmp(IntCC::SignedLessThan, hm[1], mn)];
        let gt = [self.b.ins().icmp(IntCC::SignedGreaterThan, hm[0], mx), self.b.ins().icmp(IntCC::SignedGreaterThan, hm[1], mx)];
        let lt16 = self.b.ins().snarrow(lt[0], lt[1]);
        let gt16 = self.b.ins().snarrow(gt[0], gt[1]);
        let zero = self.vconst16([0; 8]);
        let ones = self.vconst16([0xFFFF; 8]);
        let r = self.b.ins().bitselect(lt16, zero, lo);
        self.b.ins().bitselect(gt16, ones, r)
    }
    /// Masque par élément (-1 ou 0) d'un octet de drapeaux de l'état.
    const FLAG_OFF: [i32; 5] = [o::VCO_C, o::VCO_NE, o::VCC_LO, o::VCC_HI, o::VCE];
    fn flag_index(off: i32) -> usize {
        Self::FLAG_OFF.iter().position(|&o| o == off).expect("drapeau")
    }
    /// Masque par élément d'un octet de drapeaux (gardé dans le bloc, sinon lu dans l'état).
    fn flag_mask(&mut self, off: i32) -> Value {
        let k = Self::flag_index(off);
        if let Some((m, _)) = self.fl[k] {
            return m;
        }
        let f = self.b.ins().uload8(I32, MemFlagsData::trusted(), self.ctx, off);
        let f16 = self.b.ins().ireduce(I16, f);
        let v = self.b.ins().splat(I16X8, f16);
        let bits = self.vconst16([1, 2, 4, 8, 16, 32, 64, 128]);
        let m = self.b.ins().band(v, bits);
        let zero = self.vconst16([0; 8]);
        let m = self.b.ins().icmp(IntCC::NotEqual, m, zero);
        self.fl[k] = Some((m, false));
        m
    }
    /// Octet de drapeaux (bit i : élément i) en entier de 32 bits (CFC2).
    fn flag_byte(&mut self, off: i32) -> Value {
        match self.fl[Self::flag_index(off)] {
            Some((m, _)) => {
                let b = self.b.ins().vhigh_bits(I8, m);
                self.b.ins().uextend(I32, b)
            }
            None => self.b.ins().uload8(I32, MemFlagsData::trusted(), self.ctx, off),
        }
    }
    /// Drapeaux d'un masque par élément (gardés, écrits dans l'état plus tard).
    fn store_bits(&mut self, mask: Value, off: i32) {
        self.fl[Self::flag_index(off)] = Some((mask, true));
    }
    fn store_zero8(&mut self, off: i32) {
        let z = self.vconst16([0; 8]);
        self.fl[Self::flag_index(off)] = Some((z, true));
    }
    fn clear_vco(&mut self) {
        self.store_zero8(o::VCO_C);
        self.store_zero8(o::VCO_NE);
    }
    fn set_acc_l16(&mut self, r: Value) {
        let l = self.widen(r, false);
        self.store_pair(o::ACC_L, l);
    }

    /// Opération vectorielle traduite en SIMD ; faux si elle passe par le runtime.
    fn vu_inline(&mut self, op: u32) -> bool {
        let f = op & 63;
        if !matches!(f, 0 | 1 | 4..=9 | 12..=17 | 19..=21 | 29 | 32..=45 | 48..=54) {
            return false;
        }
        let e = (op >> 21) & 15;
        let vt = (op >> 16) & 31;
        let vs = (op >> 11) & 31;
        let vd = (op >> 6) & 31;
        if matches!(f, 48..=54) {
            // VRCP(L), VRSQ(L), VMOV, VRCPH, VRSQH : accumulateur bas = vt (sélecteur), un seul élément
            // de vd écrit.
            let t = self.sel_t(vt, e);
            self.set_acc_l16(t);
            let de = (vs & 7) as i32;
            let fl = MemFlagsData::trusted();
            let x = if matches!(f, 48 | 49 | 52 | 53) {
                // Entrée : élément étendu, ou (moitié basse après VRCPH/VRSQH) haut gardé | élément.
                let tv = self.load_v(vt);
                let x = self.b.ins().extractlane(tv, (e & 7) as u8);
                let xs = self.b.ins().sextend(I32, x);
                let input = if f == 49 || f == 53 {
                    let xu = self.b.ins().uextend(I32, x);
                    let din = self.b.ins().load(I32, fl, self.ctx, o::DIV_IN);
                    let hl = self.b.ins().bor(din, xu);
                    let dp = self.b.ins().uload8(I32, fl, self.ctx, o::DIV_DP);
                    self.b.ins().select(dp, hl, xs)
                } else {
                    xs
                };
                let zero8 = self.b.ins().iconst(I8, 0);
                self.b.ins().store(fl, zero8, self.ctx, o::DIV_DP);
                let ctx = self.ctx;
                let s = self.sig1;
                let r = self.call_raw(s, if f < 52 { H_RCP } else { H_RSQ }, &[ctx, input]);
                let sh = self.k(16);
                let hi = self.b.ins().ushr(r, sh);
                let hi = self.b.ins().ireduce(I16, hi);
                self.b.ins().store(fl, hi, self.ctx, o::DIV_OUT);
                self.b.ins().ireduce(I16, r)
            } else if f == 51 {
                self.b.ins().extractlane(t, de as u8)
            } else {
                let tv = self.load_v(vt);
                let x = self.b.ins().extractlane(tv, (e & 7) as u8);
                let x = self.b.ins().uextend(I32, x);
                let sh = self.k(16);
                let x = self.b.ins().ishl(x, sh);
                self.b.ins().store(fl, x, self.ctx, o::DIV_IN);
                let one = self.b.ins().iconst(I8, 1);
                self.b.ins().store(fl, one, self.ctx, o::DIV_DP);
                self.b.ins().load(I16, fl, self.ctx, o::DIV_OUT)
            };
            let d = self.load_v(vd);
            let d = self.b.ins().insertlane(d, x, de as u8);
            self.store_v(vd, d);
            return true;
        }
        let s = self.load_v(vs);
        let t = self.sel_t(vt, e);
        let out = match f {
            19 => {
                // VABS : −t (saturé à 32767 en sortie, 0x8000 dans l'accumulateur) si s < 0, 0 si s = 0, t sinon.
                let zero = self.vconst16([0; 8]);
                let neg = self.b.ins().icmp(IntCC::SignedLessThan, s, zero);
                let z = self.b.ins().icmp(IntCC::Equal, s, zero);
                let pos = self.b.ins().bitselect(z, zero, t);
                let nt = self.b.ins().ineg(t);
                let acc = self.b.ins().bitselect(neg, nt, pos);
                self.set_acc_l16(acc);
                let ns = self.b.ins().ssub_sat(zero, t);
                self.b.ins().bitselect(neg, ns, pos)
            }
            29 => {
                // VSAR : une tranche de 16 bits de l'accumulateur (haute, moyenne, basse), 0 sinon.
                match e {
                    8 => {
                        let hm = self.load_pair(o::ACC_HM);
                        let sh = self.k(16);
                        let h = [self.b.ins().sshr(hm[0], sh), self.b.ins().sshr(hm[1], sh)];
                        self.trunc16(h)
                    }
                    9 => {
                        let hm = self.load_pair(o::ACC_HM);
                        self.trunc16(hm)
                    }
                    10 => {
                        let l = self.load_pair(o::ACC_L);
                        self.trunc16(l)
                    }
                    _ => self.vconst16([0; 8]),
                }
            }
            20 | 21 => {
                // VADDC / VSUBC : retenue (et différence pour VSUBC) par élément.
                let r = if f == 20 { self.b.ins().iadd(s, t) } else { self.b.ins().isub(s, t) };
                let c = if f == 20 { self.b.ins().icmp(IntCC::UnsignedLessThan, r, s) } else { self.b.ins().icmp(IntCC::UnsignedLessThan, s, t) };
                self.store_bits(c, o::VCO_C);
                if f == 21 {
                    let ne = self.b.ins().icmp(IntCC::NotEqual, s, t);
                    self.store_bits(ne, o::VCO_NE);
                } else {
                    self.store_zero8(o::VCO_NE);
                }
                self.set_acc_l16(r);
                r
            }
            36 => {
                // VCL : découpe (partie basse), d'après les drapeaux laissés par VCH.
                let sign = self.flag_mask(o::VCO_C);
                let ne = self.flag_mask(o::VCO_NE);
                let vce = self.flag_mask(o::VCE);
                let old_lo = self.flag_mask(o::VCC_LO);
                let old_hi = self.flag_mask(o::VCC_HI);
                let sum = self.b.ins().iadd(s, t);
                let carry = self.b.ins().icmp(IntCC::UnsignedLessThan, sum, s);
                let zero = self.vconst16([0; 8]);
                let z = self.b.ins().icmp(IntCC::Equal, sum, zero);
                let nc = self.b.ins().bnot(carry);
                let a = self.b.ins().bor(z, nc);
                let b = self.b.ins().band(z, nc);
                let le_calc = self.b.ins().bitselect(vce, a, b);
                let le = self.b.ins().bitselect(ne, old_lo, le_calc);
                let ge_calc = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, s, t);
                let ge = self.b.ins().bitselect(ne, old_hi, ge_calc);
                let lo = self.b.ins().bitselect(sign, le, old_lo);
                let hi = self.b.ins().bitselect(sign, old_hi, ge);
                let negt = self.b.ins().ineg(t);
                let rs = self.b.ins().bitselect(le, negt, s);
                let rn = self.b.ins().bitselect(ge, t, s);
                let r = self.b.ins().bitselect(sign, rs, rn);
                self.store_bits(lo, o::VCC_LO);
                self.store_bits(hi, o::VCC_HI);
                self.clear_vco();
                self.store_zero8(o::VCE);
                self.set_acc_l16(r);
                r
            }
            37 | 38 => {
                // VCH (complément à deux) et VCR (complément à un) : signes opposés → somme, même
                // signe → différence (jamais de débordement sur 16 bits).
                let zero = self.vconst16([0; 8]);
                let x = self.b.ins().bxor(s, t);
                let sign = self.b.ins().icmp(IntCC::SignedLessThan, x, zero);
                let tneg = self.b.ins().icmp(IntCC::SignedLessThan, t, zero);
                let sum = self.b.ins().iadd(s, t);
                let diff = self.b.ins().isub(s, t);
                let le_s = if f == 37 { self.b.ins().icmp(IntCC::SignedLessThanOrEqual, sum, zero) } else { self.b.ins().icmp(IntCC::SignedLessThan, sum, zero) };
                let le = self.b.ins().bitselect(sign, le_s, tneg);
                let ge_d = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, diff, zero);
                let ge = self.b.ins().bitselect(sign, tneg, ge_d);
                let nt = if f == 37 { self.b.ins().ineg(t) } else { self.b.ins().bnot(t) };
                let rs = self.b.ins().bitselect(le, nt, s);
                let rn = self.b.ins().bitselect(ge, t, s);
                let r = self.b.ins().bitselect(sign, rs, rn);
                self.store_bits(le, o::VCC_LO);
                self.store_bits(ge, o::VCC_HI);
                if f == 37 {
                    let m1 = self.vconst16([0xFFFF; 8]);
                    let is_m1 = self.b.ins().icmp(IntCC::Equal, sum, m1);
                    let is_0 = self.b.ins().icmp(IntCC::Equal, sum, zero);
                    let vce = self.b.ins().band(sign, is_m1);
                    let z_or = self.b.ins().bor(is_0, is_m1);
                    let ne_s = self.b.ins().bnot(z_or);
                    let ne_d = self.b.ins().icmp(IntCC::NotEqual, diff, zero);
                    let ne = self.b.ins().bitselect(sign, ne_s, ne_d);
                    self.store_bits(sign, o::VCO_C);
                    self.store_bits(ne, o::VCO_NE);
                    self.store_bits(vce, o::VCE);
                } else {
                    self.clear_vco();
                    self.store_zero8(o::VCE);
                }
                self.set_acc_l16(r);
                r
            }
            32..=35 => {
                // VLT, VEQ, VNE, VGE.
                let c = self.flag_mask(o::VCO_C);
                let ne = self.flag_mask(o::VCO_NE);
                let eq = self.b.ins().icmp(IntCC::Equal, s, t);
                let flag = match f {
                    32 => {
                        let lt = self.b.ins().icmp(IntCC::SignedLessThan, s, t);
                        let nc = self.b.ins().band(ne, c);
                        let x = self.b.ins().band(eq, nc);
                        self.b.ins().bor(lt, x)
                    }
                    33 => {
                        let nn = self.b.ins().bnot(ne);
                        self.b.ins().band(eq, nn)
                    }
                    34 => {
                        let neq = self.b.ins().bnot(eq);
                        self.b.ins().bor(neq, ne)
                    }
                    _ => {
                        let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, s, t);
                        let nc = self.b.ins().band(ne, c);
                        let nnc = self.b.ins().bnot(nc);
                        let x = self.b.ins().band(eq, nnc);
                        self.b.ins().bor(gt, x)
                    }
                };
                let r = self.b.ins().bitselect(flag, s, t);
                self.store_bits(flag, o::VCC_LO);
                self.store_zero8(o::VCC_HI);
                self.clear_vco();
                self.set_acc_l16(r);
                r
            }
            40..=45 => {
                let r = match f {
                    40 => self.b.ins().band(s, t),
                    41 => {
                        let x = self.b.ins().band(s, t);
                        self.b.ins().bnot(x)
                    }
                    42 => self.b.ins().bor(s, t),
                    43 => {
                        let x = self.b.ins().bor(s, t);
                        self.b.ins().bnot(x)
                    }
                    44 => self.b.ins().bxor(s, t),
                    _ => {
                        let x = self.b.ins().bxor(s, t);
                        self.b.ins().bnot(x)
                    }
                };
                self.set_acc_l16(r);
                r
            }
            39 => {
                let m = self.flag_mask(o::VCC_LO);
                let r = self.b.ins().bitselect(m, s, t);
                self.set_acc_l16(r);
                self.clear_vco();
                r
            }
            16 | 17 => {
                let c = self.flag_mask(o::VCO_C);
                let sw = self.widen(s, true);
                let tw = self.widen(t, true);
                let cw = self.widen(c, true);
                let mut r = [sw[0]; 2];
                for k in 0..2 {
                    // c vaut -1 quand la retenue est posée.
                    r[k] = if f == 16 {
                        let x = self.b.ins().iadd(sw[k], tw[k]);
                        self.b.ins().isub(x, cw[k])
                    } else {
                        let x = self.b.ins().isub(sw[k], tw[k]);
                        self.b.ins().iadd(x, cw[k])
                    };
                }
                let ff = self.splat32(0xFFFF);
                let l = [self.b.ins().band(r[0], ff), self.b.ins().band(r[1], ff)];
                self.store_pair(o::ACC_L, l);
                self.clear_vco();
                self.b.ins().snarrow(r[0], r[1])
            }
            _ => {
                // Multiplications : produit de 32 bits par élément.
                let (s_signed, t_signed) = match f {
                    4 | 12 => (false, false),
                    5 | 13 => (true, false),
                    6 | 14 => (false, true),
                    _ => (true, true),
                };
                let sw = self.widen(s, s_signed);
                let tw = self.widen(t, t_signed);
                let p = [self.b.ins().imul(sw[0], tw[0]), self.b.ins().imul(sw[1], tw[1])];
                let ff = self.splat32(0xFFFF);
                let k16 = self.k(16);
                let k15 = self.k(15);
                let k1 = self.k(1);
                let accumulate = matches!(f, 8 | 9 | 12..=15);
                let (hm0, l0) = if accumulate { (self.load_pair(o::ACC_HM), self.load_pair(o::ACC_L)) } else { ([p[0]; 2], [p[0]; 2]) };
                let mut hm = [p[0]; 2];
                let mut l = [p[0]; 2];
                for k in 0..2 {
                    let pk = p[k];
                    let (h, lo) = match f {
                        0 | 1 => {
                            let r = self.splat32(16384);
                            let x = self.b.ins().iadd(pk, r);
                            let h = self.b.ins().sshr(x, k15);
                            let d = self.b.ins().ishl(pk, k1);
                            let r8 = self.splat32(0x8000);
                            let d = self.b.ins().iadd(d, r8);
                            (h, self.b.ins().band(d, ff))
                        }
                        4 => (self.splat32(0), self.b.ins().ushr(pk, k16)),
                        5 | 6 => (self.b.ins().sshr(pk, k16), self.b.ins().band(pk, ff)),
                        7 => (pk, self.splat32(0)),
                        15 => (self.b.ins().iadd(hm0[k], pk), l0[k]),
                        _ => {
                            // Somme sur 48 bits : (haut ajouté, bas ajouté) puis retenue du bas.
                            let (add_h, add_l) = match f {
                                8 | 9 => {
                                    let d = self.b.ins().ishl(pk, k1);
                                    (self.b.ins().sshr(pk, k15), self.b.ins().band(d, ff))
                                }
                                12 => (self.splat32(0), self.b.ins().ushr(pk, k16)),
                                _ => (self.b.ins().sshr(pk, k16), self.b.ins().band(pk, ff)),
                            };
                            let lsum = self.b.ins().iadd(l0[k], add_l);
                            let carry = self.b.ins().ushr(lsum, k16);
                            let h = self.b.ins().iadd(hm0[k], add_h);
                            let h = self.b.ins().iadd(h, carry);
                            (h, self.b.ins().band(lsum, ff))
                        }
                    };
                    hm[k] = h;
                    l[k] = lo;
                }
                self.store_pair(o::ACC_HM, hm);
                self.store_pair(o::ACC_L, l);
                match f {
                    0 | 7 | 8 | 13 | 15 => self.clamp_s(hm),
                    1 | 9 => self.clamp_u(hm),
                    4 | 6 => self.trunc16(l),
                    5 => self.trunc16(hm),
                    _ => self.clamp_lo(hm, l),
                }
            }
        };
        self.store_v(vd, out);
        true
    }

    /// Sortie du bloc vers `target` ; `chain` : le suivant peut être enchaîné (faux après une écriture du
    /// COP0 ou BREAK : arrêt, DMA, RDP à faire avancer par la boucle).
    fn exit_dyn(&mut self, target: Value, count: u32, chain: bool) {
        self.flush_all(false);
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
        let total = self.b.ins().iadd(self.acc, c);
        if !chain {
            self.b.ins().return_(&[total]);
            return;
        }
        // Bloc suivant déjà traduit (table rapide) et budget pas épuisé : enchaîné par un appel terminal.
        let lim = self.b.ins().iconst(I32, CHAIN_BUDGET);
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, total, lim);
        let look = self.b.create_block();
        let go = self.b.create_block();
        let out = self.b.create_block();
        self.b.ins().brif(more, look, &[], out, &[]);
        self.b.switch_to_block(look);
        let fp = self.b.ins().load(I64, fl, self.ctx, o::FAST_PTR);
        let t64 = self.b.ins().uextend(I64, t);
        let one = self.b.ins().iconst(I64, 1);
        let off = self.b.ins().ishl(t64, one);
        let a = self.b.ins().iadd(fp, off);
        let f = self.b.ins().load(I64, fl, a, 0);
        let zero = self.b.ins().iconst(I64, 0);
        let nz = self.b.ins().icmp(IntCC::NotEqual, f, zero);
        self.b.ins().brif(nz, go, &[], out, &[]);
        self.b.switch_to_block(go);
        let ts = self.tail_sig;
        let ctx = self.ctx;
        self.b.ins().return_call_indirect(ts, f, &[ctx, total]);
        self.b.switch_to_block(out);
        self.b.ins().return_(&[total]);
    }
    fn exit_const(&mut self, target: u32, count: u32, chain: bool) {
        let t = self.k(target);
        self.exit_dyn(t, count, chain);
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
                if op & (1 << 25) != 0 && self.vu_inline(op) {
                    // Opération vectorielle traduite en SIMD.
                } else if op & (1 << 25) != 0 {
                    // Opération vectorielle : fonction dédiée, champs décodés ici.
                    let a = [(op >> 21) & 15, (op >> 16) & 31, (op >> 11) & 31, (op >> 6) & 31].map(|v| self.k(v));
                    let s = self.sig4;
                    self.call(s, H_VU + (op & 63) as usize, &[ctx, a[0], a[1], a[2], a[3]]);
                } else if self.cop2_move(op) {
                    // Transfert avec un registre scalaire traduit.
                } else {
                    let opv = self.k(op);
                    let s = self.sig1;
                    self.call(s, H_COP2, &[ctx, opv]);
                }
            }
            32 | 33 | 35 | 36 | 37 | 39 => {
                let (kind, size) = match op >> 26 {
                    32 => (0, 1),
                    36 => (1, 1),
                    33 => (2, 2),
                    37 => (3, 2),
                    _ => (4, 4),
                };
                let s = self.r(rs);
                let i = self.k(simm);
                let a = self.b.ins().iadd(s, i);
                let v = self.dmem_access(a, size, None, kind);
                self.set_r(rt, v);
            }
            40 | 41 | 43 => {
                let (kind, size) = match op >> 26 {
                    40 => (0, 1),
                    41 => (1, 2),
                    _ => (2, 4),
                };
                let s = self.r(rs);
                let i = self.k(simm);
                let a = self.b.ins().iadd(s, i);
                let v = self.r(rt);
                self.dmem_access(a, size, Some(v), kind);
            }
            50 | 58 => {
                if !self.vec_mem(op, op >> 26 == 50) {
                    let opv = self.k(op);
                    let s = self.sig1;
                    self.call(s, if op >> 26 == 50 { H_LWC2 } else { H_SWC2 }, &[ctx, opv]);
                }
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
        let chain = matches!(flow, Flow::Next);
        let go = |e: &mut Self| match (target, dyn_target) {
            (Some(t), _) => e.exit_const(t, slot_count, chain),
            (None, Some(v)) => e.exit_dyn(v, slot_count, chain),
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
                self.exit_const(link, slot_count, chain);
            }
        }
    }
}
