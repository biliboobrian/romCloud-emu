//! Décodage A32 et T32 vers `Inst` (opérandes déjà extraits, adresses relatives au PC déjà calculées).

/// Deuxième opérande. Décalages normalisés : 0 LSL (0 = aucun), 1 LSR 1-32, 2 ASR 1-32, 3 ROR 1-31, 4 RRX.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sh {
    /// Valeur ; retenue : 0, 1, ou 2 = inchangée.
    Imm(u32, u8),
    Reg(u8, u8, u8),
    /// Décalage par registre.
    RegReg(u8, u8, u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum D {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Tst,
    Teq,
    Cmp,
    Cmn,
    Orr,
    Mov,
    Bic,
    Mvn,
    Orn,
}
impl D {
    pub fn logical(self) -> bool {
        matches!(self, D::And | D::Eor | D::Tst | D::Teq | D::Orr | D::Mov | D::Bic | D::Mvn | D::Orn)
    }
    pub fn no_rd(self) -> bool {
        matches!(self, D::Tst | D::Teq | D::Cmp | D::Cmn)
    }
    pub fn no_rn(self) -> bool {
        matches!(self, D::Mov | D::Mvn)
    }
}

/// Genre d'un accès : taille et signe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sz {
    B,
    Sb,
    H,
    Sh,
    W,
    D,
}
impl Sz {
    pub fn bytes(self) -> u32 {
        match self {
            Sz::B | Sz::Sb => 1,
            Sz::H | Sz::Sh => 2,
            Sz::W => 4,
            Sz::D => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Off {
    Imm(i32),
    /// Registre, type et quantité du décalage, soustrait.
    Reg(u8, u8, u8, bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum V {
    Mla,
    Mls,
    Nmla,
    Nmls,
    Mul,
    Nmul,
    Add,
    Sub,
    Div,
    Mov,
    Abs,
    Neg,
    Sqrt,
    Cmp,
    CmpE,
    CmpZ,
    CmpZE,
    /// f64 vers f32 et retour (`dbl` : taille de la source).
    CvtDs,
    /// Entier vers flottant (bit 0 de `imm` : signé).
    FromInt,
    /// Flottant vers entier (bit 0 : signé ; bit 1 : vers zéro).
    ToInt,
    /// Virgule fixe : `imm` = bits de fraction | 0x100 si 32 bits | 0x200 si non signé.
    FromFix,
    ToFix,
    /// Demi-précision : `imm` = 1 moitié haute.
    FromHalf,
    ToHalf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum N {
    Hadd,
    Qadd,
    Rhadd,
    And,
    Bic,
    Orr,
    Orn,
    Eor,
    Bsl,
    Bit,
    Bif,
    Hsub,
    Qsub,
    Cgt,
    Cge,
    ShlR,
    QshlR,
    RshlR,
    QrshlR,
    Max,
    Min,
    Abd,
    Aba,
    Add,
    Sub,
    Tst,
    Ceq,
    Mla,
    Mls,
    Mul,
    MulP,
    Pmax,
    Pmin,
    Qdmulh,
    Qrdmulh,
    Padd,
    FAdd,
    FSub,
    FPadd,
    FAbd,
    FMla,
    FMls,
    FMul,
    FCeq,
    FCge,
    FCgt,
    FAcge,
    FAcgt,
    FMax,
    FMin,
    FPmax,
    FPmin,
    FRecps,
    FRsqrts,
    // Trois registres de tailles différentes.
    Addl,
    Addw,
    Subl,
    Subw,
    Addhn,
    Raddhn,
    Abal,
    Subhn,
    Rsubhn,
    Abdl,
    Mlal,
    Mlsl,
    Qdmlal,
    Qdmlsl,
    Mull,
    Qdmull,
    MullP,
    // Décalages immédiats (`imm`).
    Shr,
    Sra,
    Rshr,
    Rsra,
    Sri,
    Shl,
    Sli,
    Qshlu,
    Qshl,
    Shrn,
    Rshrn,
    Qshrun,
    Qrshrun,
    Qshrn,
    Qrshrn,
    Shll,
    FixToF,
    FToFix,
    // Deux registres.
    Rev64,
    Rev32,
    Rev16,
    Paddl,
    Padal,
    Cls,
    Clz,
    Cnt,
    Mvn,
    Qabs,
    Qneg,
    Cgt0,
    Cge0,
    Ceq0,
    Cle0,
    Clt0,
    Abs,
    Neg,
    FCgt0,
    FCge0,
    FCeq0,
    FCle0,
    FClt0,
    FAbs,
    FNeg,
    Swp,
    Trn,
    Uzp,
    Zip,
    Movn,
    Qmovun,
    Qmovn,
    ShllMax,
    CvtHs,
    CvtSh,
    Recpe,
    Rsqrte,
    FRecpe,
    FRsqrte,
    CvtSf,
    CvtUf,
    CvtFs,
    CvtFu,
    // Divers.
    Ext,
    Tbl,
    Tbx,
    /// Copie d'une voie (`imm`).
    DupS,
}

/// Opération NEON. `scalar` : l'opérande m est la voie `imm` de `m`, répétée.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nn {
    pub op: N,
    pub q: bool,
    pub size: u8,
    pub u: bool,
    pub scalar: bool,
    pub d: u8,
    pub n: u8,
    pub m: u8,
    pub imm: u8,
}

/// Chargement ou rangement de structures NEON.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nl {
    pub load: bool,
    /// 0 plusieurs structures, 1 une voie, 2 une structure répétée sur toutes les voies.
    pub kind: u8,
    pub n: u8,
    /// Groupes de `n` registres (`kind` 0) ou registres écrits (VLD1 répété).
    pub regs: u8,
    pub inc: u8,
    pub size: u8,
    pub idx: u8,
    pub d: u8,
    pub rn: u8,
    pub rm: u8,
}
impl Nl {
    /// Octets transférés.
    pub fn bytes(&self) -> u32 {
        match self.kind {
            0 => self.n as u32 * self.regs as u32 * 8,
            _ => (self.n as u32) << self.size,
        }
    }
}

/// Opérations entières pures (a, b) → résultat, GE et Q au besoin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum M {
    /// Additions et soustractions parallèles : `imm` = préfixe (1 S, 2 Q, 3 SH, 5 U, 6 UQ, 7 UH) << 3 | opération
    /// (0 add16, 1 asx, 2 sax, 3 sub16, 4 add8, 7 sub8).
    Par,
    Sel,
    Usad8,
    Qadd,
    Qsub,
    Qdadd,
    Qdsub,
    /// Saturations : `imm` = borne.
    Ssat,
    Usat,
    Ssat16,
    Usat16,
    PkhBt,
    PkhTb,
    Clz,
    Rev,
    Rev16,
    Revsh,
    Rbit,
    Sdiv,
    Udiv,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Dp { op: D, s: bool, rd: u8, rn: u8, sh: Sh },
    Movt { rd: u8, imm: u16 },
    Mul { s: bool, rd: u8, rn: u8, rm: u8 },
    /// `sub` : MLS.
    Mla { s: bool, sub: bool, rd: u8, rn: u8, rm: u8, ra: u8 },
    /// 0 UMULL, 1 UMLAL, 2 SMULL, 3 SMLAL, 4 UMAAL.
    Mull { k: u8, s: bool, lo: u8, hi: u8, rn: u8, rm: u8 },
    /// SMLAxy (`ra` 15 : SMULxy).
    SmlaXy { rd: u8, rn: u8, rm: u8, ra: u8, x: bool, y: bool },
    SmlaW { rd: u8, rn: u8, rm: u8, ra: u8, y: bool },
    SmlalXy { lo: u8, hi: u8, rn: u8, rm: u8, x: bool, y: bool },
    /// SMLAD, SMLSD (`ra` 15 : SMUAD, SMUSD).
    Smlad { sub: bool, x: bool, rd: u8, rn: u8, rm: u8, ra: u8 },
    Smlald { sub: bool, x: bool, lo: u8, hi: u8, rn: u8, rm: u8 },
    /// SMMLA, SMMLS (`ra` 15 : SMMUL).
    Smmla { sub: bool, r: bool, rd: u8, rn: u8, rm: u8, ra: u8 },
    Usada8 { rd: u8, rn: u8, rm: u8, ra: u8 },
    /// rd = op(rn, rm décalé).
    Media { op: M, imm: u8, rd: u8, rn: u8, rm: u8, ty: u8, amt: u8 },
    /// Extensions : `k` 0 SXTB16, 2 SXTB, 3 SXTH, 4 UXTB16, 6 UXTB, 7 UXTH ; `rn` 15 : sans addition.
    Ext { k: u8, rd: u8, rn: u8, rm: u8, rot: u8 },
    Bf { rd: u8, rn: u8, lsb: u8, w: u8 },
    Bfx { signed: bool, rd: u8, rn: u8, lsb: u8, w: u8 },
    /// `rn` 15 : adresse littérale `lit` (PC aligné + décalage si immédiat).
    Mem { load: bool, sz: Sz, rt: u8, rt2: u8, rn: u8, off: Off, pre: bool, wb: bool, pc: u32 },
    Ldm { load: bool, rn: u8, list: u16, inc: bool, before: bool, wb: bool },
    Ldrex { sz: Sz, rt: u8, rt2: u8, rn: u8, imm: u16 },
    Strex { sz: Sz, rd: u8, rt: u8, rt2: u8, rn: u8, imm: u16 },
    Clrex,
    Swp { b: bool, rt: u8, rm: u8, rn: u8 },
    /// Branchement vers `target` (bit 0 : Thumb).
    B { target: u32, link: bool },
    Bx { rm: u8, link: bool },
    Cbz { nz: bool, rn: u8, target: u32 },
    Tb { h: bool, rn: u8, rm: u8 },
    Svc(u32),
    Bkpt(u32),
    Udf,
    Nop,
    It(u8),
    Mrs { rd: u8 },
    /// `mask` : 1 nzcvq, 2 ge.
    Msr { mask: u8, sh: Sh },
    /// Registre de fil : `rw` TPIDRURW, sinon TPIDRURO.
    MrcTls { rd: u8, rw: bool },
    McrTls { rd: u8 },
    Vfp { op: V, dbl: bool, d: u8, n: u8, m: u8, imm: u16 },
    VmovImm { dbl: bool, d: u8, bits: u64 },
    /// Registre général et registre simple.
    VmovS { to_core: bool, rt: u8, s: u8 },
    /// Deux registres généraux et S/S+1 (`dbl` faux) ou D.
    Vmov2 { to_core: bool, dbl: bool, rt: u8, rt2: u8, m: u8 },
    VmovLane { to_core: bool, u: bool, size: u8, rt: u8, d: u8, idx: u8 },
    VdupR { q: bool, size: u8, rt: u8, d: u8 },
    /// `reg` : 1 FPSCR, 0 FPSID, 6/7 MVFR, 8 FPEXC ; `rt` 15 : indicateurs.
    Vmrs { rt: u8, reg: u8 },
    Vmsr { rt: u8, reg: u8 },
    Vldr { load: bool, dbl: bool, d: u8, rn: u8, off: i32, pc: u32 },
    /// `n` registres à partir de `d`.
    Vldm { load: bool, dbl: bool, d: u8, n: u8, rn: u8, inc: bool, wb: bool, words: u8 },
    Neon(Nn),
    /// Immédiat : 0 VMOV, 1 VMVN (déjà inversé), 2 VORR, 3 VBIC.
    NeonImm { k: u8, q: bool, d: u8, imm: u64 },
    NeonLd(Nl),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inst {
    pub op: Op,
    /// 14 : toujours.
    pub cond: u8,
    pub len: u8,
}

fn b(w: u32, hi: u32, lo: u32) -> u32 {
    (w >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}
fn bit(w: u32, i: u32) -> bool {
    w >> i & 1 != 0
}
fn sx(v: u32, n: u32) -> i32 {
    ((v << (32 - n)) as i32) >> (32 - n)
}

fn imm_shift(ty: u32, n: u32) -> (u8, u8) {
    match ty & 3 {
        0 => (0, n as u8),
        1 => (1, if n == 0 { 32 } else { n as u8 }),
        2 => (2, if n == 0 { 32 } else { n as u8 }),
        _ => {
            if n == 0 {
                (4, 1)
            } else {
                (3, n as u8)
            }
        }
    }
}

fn arm_imm(w: u32) -> Sh {
    let rot = b(w, 11, 8) * 2;
    let v = (w & 0xFF).rotate_right(rot);
    Sh::Imm(v, if rot == 0 { 2 } else { (v >> 31) as u8 })
}

/// Immédiat modifié T32 (12 bits).
fn thumb_imm(i: u32) -> Sh {
    if i & 0xC00 == 0 {
        let x = i & 0xFF;
        let v = match i >> 8 & 3 {
            0 => x,
            1 => x << 16 | x,
            2 => x << 24 | x << 8,
            _ => x * 0x0101_0101,
        };
        Sh::Imm(v, 2)
    } else {
        let v = (0x80 | i & 0x7F).rotate_right(i >> 7);
        Sh::Imm(v, (v >> 31) as u8)
    }
}

/// Immédiat flottant du VFP (8 bits).
fn vfp_imm(i: u32, dbl: bool) -> u64 {
    let s = (i >> 7 & 1) as u64;
    let b6 = (i >> 6 & 1) as u64;
    let r = (i & 0x3F) as u64;
    if dbl {
        s << 63 | (b6 ^ 1) << 62 | (if b6 != 0 { 0xFF } else { 0 }) << 54 | r << 48
    } else {
        s << 31 | (b6 ^ 1) << 30 | (if b6 != 0 { 0x1F } else { 0 }) << 25 | r << 19
    }
}

/// Immédiat NEON ; None si non défini.
fn neon_imm(op: bool, cmode: u32, i: u64) -> u64 {
    let r32 = |v: u64| v | v << 32;
    let r16 = |v: u64| r32(v | v << 16);
    match cmode >> 1 {
        0 => r32(i),
        1 => r32(i << 8),
        2 => r32(i << 16),
        3 => r32(i << 24),
        4 => r16(i),
        5 => r16(i << 8),
        6 => r32(if cmode & 1 == 0 { i << 8 | 0xFF } else { i << 16 | 0xFFFF }),
        _ => match (cmode & 1, op) {
            (0, false) => i * 0x0101_0101_0101_0101,
            (0, true) => (0..8).map(|k| if i >> k & 1 != 0 { 0xFFu64 << (8 * k) } else { 0 }).sum(),
            (_, false) => r32(vfp_imm(i as u32, false)),
            _ => 0,
        },
    }
}

/// Décode l'instruction à `pc` (bit 0 : Thumb). `rd16` lit un demi-mot ; `it` : ITSTATE courant.
pub fn decode(pc: u32, it: u32, rd16: &dyn Fn(u32) -> u16) -> Inst {
    if pc & 1 == 0 {
        let w = rd16(pc) as u32 | (rd16(pc.wrapping_add(2)) as u32) << 16;
        return decode_arm(pc, w);
    }
    let a = pc & !1;
    let h = rd16(a) as u32;
    let cond = if it & 15 != 0 { (it >> 4 & 15) as u8 } else { 14 };
    // Dans un bloc IT, la condition 15 vaut « toujours ».
    let cond = if cond == 15 { 14 } else { cond };
    if h >> 11 >= 0x1D {
        let l = rd16(a.wrapping_add(2)) as u32;
        let mut i = thumb32(a, h, l);
        if i.cond == 14 {
            i.cond = cond;
        }
        return i;
    }
    let mut i = thumb16(a, h, it & 15 != 0);
    if i.cond == 14 && !matches!(i.op, Op::It(_) | Op::Bkpt(_)) {
        i.cond = cond;
    }
    i
}

/// ITSTATE après une instruction.
pub fn it_next(op: &Op, it: u32) -> u32 {
    match op {
        Op::It(v) => *v as u32,
        _ => {
            if it & 7 == 0 {
                0
            } else {
                it & 0xE0 | (it << 1) & 0x1F
            }
        }
    }
}

pub fn decode_arm(pc: u32, w: u32) -> Inst {
    let cond = (w >> 28) as u8;
    let mk = |op: Op| Inst { op, cond: if cond == 15 { 14 } else { cond }, len: 4 };
    if cond == 15 {
        return mk(arm_uncond(pc, w));
    }
    mk(arm_op(pc, w))
}

fn arm_uncond(pc: u32, w: u32) -> Op {
    match b(w, 27, 25) {
        0b001 => neon_dp(w),
        0b101 => Op::B { target: pc.wrapping_add(8).wrapping_add((sx(w & 0xFF_FFFF, 24) << 2) as u32).wrapping_add(if bit(w, 24) { 2 } else { 0 }) | 1, link: true },
        0b010 if !bit(w, 20) => neon_ls(w),
        0b010 | 0b011 => {
            if b(w, 27, 20) == 0x57 {
                return match b(w, 7, 4) {
                    1 => Op::Clrex,
                    4..=6 => Op::Nop,
                    _ => Op::Udf,
                };
            }
            // PLD, PLDW, PLI.
            if b(w, 24, 20) & 0b00111 == 0b00101 || b(w, 24, 20) & 0b10111 == 0b10001 {
                Op::Nop
            } else {
                Op::Udf
            }
        }
        _ => Op::Udf,
    }
}

fn arm_op(pc: u32, w: u32) -> Op {
    let (rn, rd, rs, rm) = (b(w, 19, 16) as u8, b(w, 15, 12) as u8, b(w, 11, 8) as u8, b(w, 3, 0) as u8);
    let s = bit(w, 20);
    match b(w, 27, 25) {
        0 => {
            if bit(w, 7) && bit(w, 4) {
                return arm_mul_ls(pc, w);
            }
            if b(w, 24, 23) == 2 && !s {
                return arm_misc(w);
            }
            let sh = if bit(w, 4) {
                Sh::RegReg(rm, b(w, 6, 5) as u8, rs)
            } else {
                let (t, n) = imm_shift(b(w, 6, 5), b(w, 11, 7));
                Sh::Reg(rm, t, n)
            };
            dp(b(w, 24, 21), s, rd, rn, sh)
        }
        1 => {
            if b(w, 24, 23) == 2 && !s {
                let imm16 = (b(w, 19, 16) << 12 | b(w, 11, 0)) as u16;
                return match b(w, 22, 21) {
                    0 => Op::Dp { op: D::Mov, s: false, rd, rn: 0, sh: Sh::Imm(imm16 as u32, 2) },
                    2 => Op::Movt { rd, imm: imm16 },
                    _ => {
                        let mask = b(w, 19, 16);
                        if mask == 0 && !bit(w, 22) {
                            return Op::Nop;
                        }
                        if bit(w, 22) {
                            return Op::Udf;
                        }
                        Op::Msr { mask: (bit(w, 19) as u8) | (bit(w, 18) as u8) << 1, sh: arm_imm(w) }
                    }
                };
            }
            dp(b(w, 24, 21), s, rd, rn, arm_imm(w))
        }
        2 | 3 => {
            if bit(w, 25) && bit(w, 4) {
                return arm_media(w);
            }
            let (p, wb) = (bit(w, 24), bit(w, 21));
            let up = bit(w, 23);
            let off = if bit(w, 25) {
                let (t, n) = imm_shift(b(w, 6, 5), b(w, 11, 7));
                Off::Reg(rm, t, n, !up)
            } else {
                let i = b(w, 11, 0) as i32;
                Off::Imm(if up { i } else { -i })
            };
            Op::Mem { load: s, sz: if bit(w, 22) { Sz::B } else { Sz::W }, rt: rd, rt2: 0, rn, off, pre: p, wb: !p || wb, pc: pc.wrapping_add(8) & !3 }
        }
        4 => {
            if bit(w, 22) {
                return Op::Udf;
            }
            Op::Ldm { load: s, rn, list: w as u16, inc: bit(w, 23), before: bit(w, 24), wb: bit(w, 21) }
        }
        5 => Op::B { target: pc.wrapping_add(8).wrapping_add((sx(w & 0xFF_FFFF, 24) << 2) as u32), link: bit(w, 24) },
        6 => vfp_ls(w, pc.wrapping_add(8) & !3),
        _ => {
            if bit(w, 24) {
                return Op::Svc(w & 0xFF_FFFF);
            }
            coproc(w)
        }
    }
}

fn dp(code: u32, s: bool, rd: u8, rn: u8, sh: Sh) -> Op {
    let op = [D::And, D::Eor, D::Sub, D::Rsb, D::Add, D::Adc, D::Sbc, D::Rsc, D::Tst, D::Teq, D::Cmp, D::Cmn, D::Orr, D::Mov, D::Bic, D::Mvn][code as usize & 15];
    // Retour d'exception : non défini en mode utilisateur.
    if s && rd == 15 && !op.no_rd() {
        return Op::Udf;
    }
    Op::Dp { op, s: s || op.no_rd(), rd, rn, sh }
}

fn arm_misc(w: u32) -> Op {
    let (rn, rd, rs, rm) = (b(w, 19, 16) as u8, b(w, 15, 12) as u8, b(w, 11, 8) as u8, b(w, 3, 0) as u8);
    let o = b(w, 22, 21);
    match b(w, 7, 4) {
        0 => match o {
            0 if b(w, 19, 16) == 15 => Op::Mrs { rd },
            1 => Op::Msr { mask: (bit(w, 19) as u8) | (bit(w, 18) as u8) << 1, sh: Sh::Reg(rm, 0, 0) },
            _ => Op::Udf,
        },
        1 if o == 1 => Op::Bx { rm, link: false },
        1 if o == 3 => Op::Media { op: M::Clz, imm: 0, rd, rn: 0, rm, ty: 0, amt: 0 },
        // BXJ : comme BX.
        2 if o == 1 => Op::Bx { rm, link: false },
        3 if o == 1 => Op::Bx { rm, link: true },
        5 => Op::Media { op: [M::Qadd, M::Qsub, M::Qdadd, M::Qdsub][o as usize], imm: 0, rd, rn, rm, ty: 0, amt: 0 },
        7 if o == 1 => Op::Bkpt(b(w, 19, 8) << 4 | b(w, 3, 0)),
        k if k & 9 == 8 => {
            // Multiplications 16 bits : rd = bits 19:16, ra = 15:12.
            let (x, y) = (bit(w, 5), bit(w, 6));
            match o {
                0 => Op::SmlaXy { rd: rn, rn: rm, rm: rs, ra: rd, x, y },
                1 if !x => Op::SmlaW { rd: rn, rn: rm, rm: rs, ra: rd, y },
                1 => Op::SmlaW { rd: rn, rn: rm, rm: rs, ra: 16, y },
                2 => Op::SmlalXy { lo: rd, hi: rn, rn: rm, rm: rs, x, y },
                _ => Op::SmlaXy { rd: rn, rn: rm, rm: rs, ra: 16, x, y },
            }
        }
        _ => Op::Udf,
    }
}

fn arm_mul_ls(pc: u32, w: u32) -> Op {
    let (rn, rd, rs, rm) = (b(w, 19, 16) as u8, b(w, 15, 12) as u8, b(w, 11, 8) as u8, b(w, 3, 0) as u8);
    let s = bit(w, 20);
    let op2 = b(w, 6, 5);
    if op2 == 0 {
        if !bit(w, 24) {
            return match b(w, 23, 21) {
                0 => Op::Mul { s, rd: rn, rn: rm, rm: rs },
                1 => Op::Mla { s, sub: false, rd: rn, rn: rm, rm: rs, ra: rd },
                2 if !s => Op::Mull { k: 4, s: false, lo: rd, hi: rn, rn: rm, rm: rs },
                3 if !s => Op::Mla { s: false, sub: true, rd: rn, rn: rm, rm: rs, ra: rd },
                4 => Op::Mull { k: 0, s, lo: rd, hi: rn, rn: rm, rm: rs },
                5 => Op::Mull { k: 1, s, lo: rd, hi: rn, rn: rm, rm: rs },
                6 => Op::Mull { k: 2, s, lo: rd, hi: rn, rn: rm, rm: rs },
                7 => Op::Mull { k: 3, s, lo: rd, hi: rn, rn: rm, rm: rs },
                _ => Op::Udf,
            };
        }
        if !bit(w, 23) {
            return if b(w, 21, 20) == 0 { Op::Swp { b: bit(w, 22), rt: rd, rm, rn } } else { Op::Udf };
        }
        let sz = [Sz::W, Sz::D, Sz::B, Sz::H][b(w, 22, 21) as usize];
        return if s { Op::Ldrex { sz, rt: rd, rt2: rd.wrapping_add(1) & 15, rn, imm: 0 } } else { Op::Strex { sz, rd, rt: rm, rt2: rm.wrapping_add(1) & 15, rn, imm: 0 } };
    }
    let (p, wb, up) = (bit(w, 24), bit(w, 21), bit(w, 23));
    let off = if bit(w, 22) {
        let i = (b(w, 11, 8) << 4 | b(w, 3, 0)) as i32;
        Off::Imm(if up { i } else { -i })
    } else {
        Off::Reg(rm, 0, 0, !up)
    };
    let (load, sz) = match (s, op2) {
        (false, 1) => (false, Sz::H),
        (true, 1) => (true, Sz::H),
        (false, 2) => (true, Sz::D),
        (true, 2) => (true, Sz::Sb),
        (false, _) => (false, Sz::D),
        (true, _) => (true, Sz::Sh),
    };
    Op::Mem { load, sz, rt: rd, rt2: rd.wrapping_add(1) & 15, rn, off, pre: p, wb: !p || wb, pc: pc.wrapping_add(8) & !3 }
}

fn arm_media(w: u32) -> Op {
    let (rn, rd, rs, rm) = (b(w, 19, 16) as u8, b(w, 15, 12) as u8, b(w, 11, 8) as u8, b(w, 3, 0) as u8);
    let (o1, o2) = (b(w, 24, 20), b(w, 7, 5));
    let med = |op, imm: u32| Op::Media { op, imm: imm as u8, rd, rn, rm, ty: 0, amt: 0 };
    match o1 {
        0..=7 => {
            if o1 & 3 == 0 || matches!(o2, 5 | 6) {
                return Op::Udf;
            }
            med(M::Par, o1 << 3 | o2)
        }
        8..=15 => {
            let (t, n) = imm_shift(if bit(w, 6) { 2 } else { 0 }, b(w, 11, 7));
            let sat = b(w, 20, 16);
            match (o1 & 7, o2) {
                (0, x) if x & 1 == 0 => Op::Media { op: if bit(w, 6) { M::PkhTb } else { M::PkhBt }, imm: 0, rd, rn, rm, ty: t, amt: n },
                (2 | 3, x) if x & 1 == 0 => Op::Media { op: M::Ssat, imm: sat as u8 + 1, rd, rn: 0, rm, ty: t, amt: n },
                (6 | 7, x) if x & 1 == 0 => Op::Media { op: M::Usat, imm: sat as u8, rd, rn: 0, rm, ty: t, amt: n },
                (2, 1) => med(M::Ssat16, b(w, 19, 16) + 1),
                (6, 1) => med(M::Usat16, b(w, 19, 16)),
                (0, 5) => med(M::Sel, 0),
                (3, 1) => med(M::Rev, 0),
                (3, 5) => med(M::Rev16, 0),
                (7, 1) => med(M::Rbit, 0),
                (7, 5) => med(M::Revsh, 0),
                (k, 3) if k != 1 && k != 5 => Op::Ext { k: k as u8, rd, rn, rm, rot: b(w, 11, 10) as u8 * 8 },
                _ => Op::Udf,
            }
        }
        0x10 | 0x14 | 0x15 | 0x11 | 0x13 => {
            let (x, sub) = (bit(w, 5), bit(w, 6));
            match (o1 & 7, o2) {
                (0, 0..=3) => Op::Smlad { sub, x, rd: rn, rn: rm, rm: rs, ra: if rd == 15 { 16 } else { rd } },
                (4, 0..=3) => Op::Smlald { sub, x, lo: rd, hi: rn, rn: rm, rm: rs },
                (5, 0 | 1) => Op::Smmla { sub: false, r: x, rd: rn, rn: rm, rm: rs, ra: if rd == 15 { 16 } else { rd } },
                (5, 6 | 7) => Op::Smmla { sub: true, r: x, rd: rn, rn: rm, rm: rs, ra: rd },
                (1, 0) => Op::Media { op: M::Sdiv, imm: 0, rd: rn, rn: rm, rm: rs, ty: 0, amt: 0 },
                (3, 0) => Op::Media { op: M::Udiv, imm: 0, rd: rn, rn: rm, rm: rs, ty: 0, amt: 0 },
                _ => Op::Udf,
            }
        }
        0x18 if o2 == 0 => Op::Usada8 { rd: rn, rn: rm, rm: rs, ra: if rd == 15 { 16 } else { rd } },
        0x1A | 0x1B if o2 & 3 == 2 => Op::Bfx { signed: true, rd, rn: rm, lsb: b(w, 11, 7) as u8, w: b(w, 20, 16) as u8 + 1 },
        0x1E | 0x1F if o2 & 3 == 2 => Op::Bfx { signed: false, rd, rn: rm, lsb: b(w, 11, 7) as u8, w: b(w, 20, 16) as u8 + 1 },
        0x1C | 0x1D if o2 & 3 == 0 => bfi(rd, if rm == 15 { 16 } else { rm }, b(w, 11, 7), b(w, 20, 16)),
        _ => Op::Udf,
    }
}

/// BFI, BFC (`rn` 16 : zéro).
fn bfi(rd: u8, rn: u8, lsb: u32, msb: u32) -> Op {
    if msb < lsb {
        return Op::Udf;
    }
    Op::Bf { rd, rn, lsb: lsb as u8, w: (msb - lsb + 1) as u8 }
}

// --- Coprocesseurs, communs à A32 et T32 ---

/// Transferts et opérations (bits 27:24 = 1110).
fn coproc(w: u32) -> Op {
    let cp = b(w, 11, 8);
    if cp & 0xE == 10 {
        return if bit(w, 4) { vfp_xfer(w) } else { vfp_dp(w) };
    }
    if cp == 15 && bit(w, 4) {
        let (o1, crn, rt, o2, crm) = (b(w, 23, 21), b(w, 19, 16), b(w, 15, 12) as u8, b(w, 7, 5), b(w, 3, 0));
        return match (bit(w, 20), o1, crn, crm, o2) {
            (true, 0, 13, 0, 3) => Op::MrcTls { rd: rt, rw: false },
            (true, 0, 13, 0, 2) => Op::MrcTls { rd: rt, rw: true },
            (false, 0, 13, 0, 2) => Op::McrTls { rd: rt },
            // Barrières et préchargement de l'ARMv6.
            (false, 0, 7, 5, 4) | (false, 0, 7, 10, 4 | 5) | (false, 0, 7, 13, 1) => Op::Nop,
            _ => Op::Udf,
        };
    }
    Op::Udf
}

fn vfp_dp(w: u32) -> Op {
    let dbl = bit(w, 8);
    let reg = |v: u32, x: u32| if dbl { b(w, v + 3, v) | (bit(w, x) as u32) << 4 } else { b(w, v + 3, v) << 1 | bit(w, x) as u32 } as u8;
    let sreg = |v: u32, x: u32| (b(w, v + 3, v) << 1 | bit(w, x) as u32) as u8;
    let dreg = |v: u32, x: u32| (b(w, v + 3, v) | (bit(w, x) as u32) << 4) as u8;
    let (d, n, m) = (reg(12, 22), reg(16, 7), reg(0, 5));
    let o = bit(w, 6);
    let op3 = |op| Op::Vfp { op, dbl, d, n, m, imm: 0 };
    let op2 = |op, imm| Op::Vfp { op, dbl, d, n: 0, m, imm };
    match (b(w, 23, 20) & 0b1011, o) {
        (0, false) => op3(V::Mla),
        (0, true) => op3(V::Mls),
        (1, false) => op3(V::Nmls),
        (1, true) => op3(V::Nmla),
        (2, false) => op3(V::Mul),
        (2, true) => op3(V::Nmul),
        (3, false) => op3(V::Add),
        (3, true) => op3(V::Sub),
        (8, false) => op3(V::Div),
        (11, false) => Op::VmovImm { dbl, d, bits: vfp_imm(b(w, 19, 16) << 4 | b(w, 3, 0), dbl) },
        (11, true) => {
            let t = bit(w, 7);
            match b(w, 19, 16) {
                0 if !t => op2(V::Mov, 0),
                0 => op2(V::Abs, 0),
                1 if !t => op2(V::Neg, 0),
                1 => op2(V::Sqrt, 0),
                2 if !dbl => op2(V::FromHalf, t as u16),
                3 if !dbl => op2(V::ToHalf, t as u16),
                4 => op2(if t { V::CmpE } else { V::Cmp }, 0),
                5 => op2(if t { V::CmpZE } else { V::CmpZ }, 0),
                7 if t => Op::Vfp { op: V::CvtDs, dbl, d: if dbl { sreg(12, 22) } else { dreg(12, 22) }, n: 0, m, imm: 0 },
                8 => Op::Vfp { op: V::FromInt, dbl, d, n: 0, m: sreg(0, 5), imm: t as u16 },
                12 | 13 => Op::Vfp { op: V::ToInt, dbl, d: sreg(12, 22), n: 0, m, imm: bit(w, 16) as u16 | (t as u16) << 1 },
                10 | 11 | 14 | 15 => {
                    let size = if t { 32 } else { 16 };
                    let i = b(w, 3, 0) << 1 | bit(w, 5) as u32;
                    if i > size {
                        return Op::Udf;
                    }
                    let imm = (size - i) as u16 | (t as u16) << 8 | (bit(w, 16) as u16) << 9;
                    Op::Vfp { op: if bit(w, 18) { V::ToFix } else { V::FromFix }, dbl, d, n: 0, m: d, imm }
                }
                _ => Op::Udf,
            }
        }
        _ => Op::Udf,
    }
}

fn vfp_xfer(w: u32) -> Op {
    let rt = b(w, 15, 12) as u8;
    let a = b(w, 23, 21);
    let c = bit(w, 8);
    let l = bit(w, 20);
    if !c {
        return match a {
            0 => Op::VmovS { to_core: l, rt, s: (b(w, 19, 16) << 1 | bit(w, 7) as u32) as u8 },
            7 if l => Op::Vmrs { rt, reg: b(w, 19, 16) as u8 },
            7 => Op::Vmsr { rt, reg: b(w, 19, 16) as u8 },
            _ => Op::Udf,
        };
    }
    let d = (b(w, 19, 16) | (bit(w, 7) as u32) << 4) as u8;
    if !l && bit(w, 23) {
        if bit(w, 6) {
            return Op::Udf;
        }
        let size = match (bit(w, 22), bit(w, 5)) {
            (false, false) => 2,
            (false, true) => 1,
            (true, false) => 0,
            _ => return Op::Udf,
        };
        if bit(w, 21) && d & 1 != 0 {
            return Op::Udf;
        }
        return Op::VdupR { q: bit(w, 21), size, rt, d };
    }
    let o = b(w, 22, 21) << 2 | b(w, 6, 5);
    let (size, idx) = if o & 8 != 0 {
        (0, o & 7)
    } else if o & 1 != 0 {
        (1, o >> 1 & 3)
    } else if o & 2 == 0 {
        (2, o >> 2 & 1)
    } else {
        return Op::Udf;
    };
    Op::VmovLane { to_core: l, u: bit(w, 23), size, rt, d, idx: idx as u8 }
}

fn vfp_ls(w: u32, pc: u32) -> Op {
    let cp = b(w, 11, 8);
    if cp & 0xE != 10 {
        return Op::Udf;
    }
    let dbl = bit(w, 8);
    let rn = b(w, 19, 16) as u8;
    let l = bit(w, 20);
    let (p, u, wb) = (bit(w, 24), bit(w, 23), bit(w, 21));
    let d = if dbl { b(w, 15, 12) | (bit(w, 22) as u32) << 4 } else { b(w, 15, 12) << 1 | bit(w, 22) as u32 } as u8;
    let imm = b(w, 7, 0);
    if !p && !u && !wb {
        if !bit(w, 22) || b(w, 7, 6) != 0 || !bit(w, 4) {
            return Op::Udf;
        }
        let m = if dbl { b(w, 3, 0) | (bit(w, 5) as u32) << 4 } else { b(w, 3, 0) << 1 | bit(w, 5) as u32 } as u8;
        return Op::Vmov2 { to_core: l, dbl, rt: b(w, 15, 12) as u8, rt2: rn, m };
    }
    if p && !wb {
        let o = imm as i32 * 4;
        return Op::Vldr { load: l, dbl, d, rn, off: if u { o } else { -o }, pc };
    }
    if (p == u) || imm == 0 {
        return Op::Udf;
    }
    let n = if dbl { imm / 2 } else { imm };
    if d as u32 + n > 32 || n == 0 {
        return Op::Udf;
    }
    Op::Vldm { load: l, dbl, d, n: n as u8, rn, inc: u, wb, words: imm as u8 }
}

// --- NEON ---

fn neon_dp(w: u32) -> Op {
    let u = bit(w, 24);
    let q = bit(w, 6);
    let d = (b(w, 15, 12) | (bit(w, 22) as u32) << 4) as u8;
    let n = (b(w, 19, 16) | (bit(w, 7) as u32) << 4) as u8;
    let m = (b(w, 3, 0) | (bit(w, 5) as u32) << 4) as u8;
    let size = b(w, 21, 20) as u8;
    let a = b(w, 11, 8);
    let nn = |op: N, size: u8| Nn { op, q, size, u, scalar: false, d, n, m, imm: 0 };
    let odd = |x: u8| q && x & 1 != 0;
    if !bit(w, 23) {
        // Trois registres de même taille.
        if odd(d) || odd(n) || odd(m) {
            return Op::Udf;
        }
        let f = size & 2 != 0;
        let fl = |op: N| if size & 1 != 0 { Op::Udf } else { Op::Neon(nn(op, 2)) };
        let i = |op: N| Op::Neon(nn(op, size));
        let i3 = |op: N| if size == 3 { Op::Udf } else { Op::Neon(nn(op, size)) };
        let one = bit(w, 4);
        return match (a, one) {
            (0, false) => i3(N::Hadd),
            (0, true) => i(N::Qadd),
            (1, false) => i3(N::Rhadd),
            (1, true) => i([N::And, N::Bic, N::Orr, N::Orn, N::Eor, N::Bsl, N::Bit, N::Bif][size as usize + if u { 4 } else { 0 }]),
            (2, false) => i3(N::Hsub),
            (2, true) => i(N::Qsub),
            (3, false) => i3(N::Cgt),
            (3, true) => i3(N::Cge),
            (4, false) => i(N::ShlR),
            (4, true) => i(N::QshlR),
            (5, false) => i(N::RshlR),
            (5, true) => i(N::QrshlR),
            (6, false) => i3(N::Max),
            (6, true) => i3(N::Min),
            (7, false) => i3(N::Abd),
            (7, true) => i3(N::Aba),
            (8, false) => i(if u { N::Sub } else { N::Add }),
            (8, true) => i3(if u { N::Ceq } else { N::Tst }),
            (9, false) => i3(if u { N::Mls } else { N::Mla }),
            (9, true) if u => {
                if size == 0 {
                    i(N::MulP)
                } else {
                    Op::Udf
                }
            }
            (9, true) => i3(N::Mul),
            (10, o) if !q => i3(if o { N::Pmin } else { N::Pmax }),
            (11, false) if size == 1 || size == 2 => i(if u { N::Qrdmulh } else { N::Qdmulh }),
            (11, true) if !u && !q => i3(N::Padd),
            (13, false) => match (u, f) {
                (false, false) => fl(N::FAdd),
                (false, true) => fl(N::FSub),
                (true, false) if !q => fl(N::FPadd),
                (true, true) => fl(N::FAbd),
                _ => Op::Udf,
            },
            (13, true) => match (u, f) {
                (false, false) => fl(N::FMla),
                (false, true) => fl(N::FMls),
                (true, false) => fl(N::FMul),
                _ => Op::Udf,
            },
            (14, false) => match (u, f) {
                (false, false) => fl(N::FCeq),
                (true, false) => fl(N::FCge),
                (true, true) => fl(N::FCgt),
                _ => Op::Udf,
            },
            (14, true) if u => fl(if f { N::FAcgt } else { N::FAcge }),
            (15, false) => match (u, f) {
                (false, false) => fl(N::FMax),
                (false, true) => fl(N::FMin),
                (true, false) if !q => fl(N::FPmax),
                (true, true) if !q => fl(N::FPmin),
                _ => Op::Udf,
            },
            (15, true) if !u => fl(if f { N::FRsqrts } else { N::FRecps }),
            _ => Op::Udf,
        };
    }
    if bit(w, 4) {
        let i6 = b(w, 21, 16);
        if i6 >> 3 == 0 && !bit(w, 7) {
            // Immédiat modifié.
            if odd(d) {
                return Op::Udf;
            }
            let i8 = (u as u64) << 7 | (b(w, 18, 16) as u64) << 4 | b(w, 3, 0) as u64;
            let op = bit(w, 5);
            if a == 15 && op {
                return Op::Udf;
            }
            let imm = neon_imm(op, a, i8);
            let k = if a < 12 && a & 1 != 0 {
                if op { 3 } else { 2 }
            } else if a == 14 || !op {
                0
            } else {
                1
            };
            return Op::NeonImm { k, q, d, imm: if k == 1 { !imm } else { imm } };
        }
        // Décalages.
        let l = bit(w, 7);
        let (size, right, left) = if l {
            (3u8, 64 - i6, i6)
        } else {
            let size = 31 - (i6 >> 3).leading_zeros();
            (size as u8, (16 << size) - i6, i6 - (8 << size))
        };
        let same = |op: N, imm: u32| if odd(d) || odd(m) { Op::Udf } else { Op::Neon(Nn { op, q, size, u, scalar: false, d, n: 0, m, imm: imm as u8 }) };
        let narrow = |op: N| if l || m & 1 != 0 { Op::Udf } else { Op::Neon(Nn { op, q: false, size, u, scalar: false, d, n: 0, m, imm: right as u8 }) };
        return match a {
            0 => same(N::Shr, right),
            1 => same(N::Sra, right),
            2 => same(N::Rshr, right),
            3 => same(N::Rsra, right),
            4 if u => same(N::Sri, right),
            5 => same(if u { N::Sli } else { N::Shl }, left),
            6 if u => same(N::Qshlu, left),
            7 => same(N::Qshl, left),
            8 => narrow(match (u, q) {
                (false, false) => N::Shrn,
                (false, true) => N::Rshrn,
                (true, false) => N::Qshrun,
                _ => N::Qrshrun,
            }),
            9 => narrow(if q { N::Qrshrn } else { N::Qshrn }),
            10 if !q && !l && d & 1 == 0 => Op::Neon(Nn { op: N::Shll, q: false, size, u, scalar: false, d, n: 0, m, imm: left as u8 }),
            14 | 15 if !l && size == 2 => {
                if odd(d) || odd(m) {
                    return Op::Udf;
                }
                Op::Neon(Nn { op: if a & 1 != 0 { N::FToFix } else { N::FixToF }, q, size: 2, u, scalar: false, d, n: 0, m, imm: (64 - i6) as u8 })
            }
            _ => Op::Udf,
        };
    }
    if size != 3 {
        if !q {
            // Tailles différentes.
            let x = |op: N, dq: bool, nq: bool| {
                if (dq && d & 1 != 0) || (nq && n & 1 != 0) {
                    Op::Udf
                } else {
                    Op::Neon(Nn { op, q: false, size, u, scalar: false, d, n, m, imm: 0 })
                }
            };
            let nm = |op: N| if n & 1 != 0 || m & 1 != 0 { Op::Udf } else { Op::Neon(Nn { op, q: false, size, u, scalar: false, d, n, m, imm: 0 }) };
            return match a {
                0 => x(N::Addl, true, false),
                1 => x(N::Addw, true, true),
                2 => x(N::Subl, true, false),
                3 => x(N::Subw, true, true),
                4 => nm(if u { N::Raddhn } else { N::Addhn }),
                5 => x(N::Abal, true, false),
                6 => nm(if u { N::Rsubhn } else { N::Subhn }),
                7 => x(N::Abdl, true, false),
                8 => x(N::Mlal, true, false),
                10 => x(N::Mlsl, true, false),
                9 if !u && size != 0 => x(N::Qdmlal, true, false),
                11 if !u && size != 0 => x(N::Qdmlsl, true, false),
                12 => x(N::Mull, true, false),
                13 if !u && size != 0 => x(N::Qdmull, true, false),
                14 if !u && size == 0 => x(N::MullP, true, false),
                _ => Op::Udf,
            };
        }
        // Avec une voie. U : deux quadruples mots pour les opérations de même taille.
        if size == 0 {
            return Op::Udf;
        }
        let (dm, idx) = if size == 1 { (b(w, 2, 0) as u8, (bit(w, 5) as u32) << 1 | bit(w, 3) as u32) } else { (b(w, 3, 0) as u8, bit(w, 5) as u32) };
        let same = |op: N| if u && (d & 1 != 0 || n & 1 != 0) { Op::Udf } else { Op::Neon(Nn { op, q: u, size, u: false, scalar: true, d, n, m: dm, imm: idx as u8 }) };
        let fl = |op: N| if size != 2 { Op::Udf } else { same(op) };
        let long = |op: N| if d & 1 != 0 { Op::Udf } else { Op::Neon(Nn { op, q: false, size, u, scalar: true, d, n, m: dm, imm: idx as u8 }) };
        return match a {
            0 => same(N::Mla),
            1 => fl(N::FMla),
            2 => long(N::Mlal),
            3 if !u => long(N::Qdmlal),
            4 => same(N::Mls),
            5 => fl(N::FMls),
            6 => long(N::Mlsl),
            7 if !u => long(N::Qdmlsl),
            8 => same(N::Mul),
            9 => fl(N::FMul),
            10 => long(N::Mull),
            11 if !u => long(N::Qdmull),
            12 => same(N::Qdmulh),
            13 => same(N::Qrdmulh),
            _ => Op::Udf,
        };
    }
    if !u {
        let i = b(w, 11, 8) as u8;
        if odd(d) || odd(n) || odd(m) || (!q && i > 7) {
            return Op::Udf;
        }
        return Op::Neon(Nn { op: N::Ext, q, size: 0, u: false, scalar: false, d, n, m, imm: i });
    }
    if !bit(w, 11) {
        return neon_misc(w, q, d, m);
    }
    if !bit(w, 10) {
        let len = b(w, 9, 8) as u8 + 1;
        if n + len > 32 {
            return Op::Udf;
        }
        return Op::Neon(Nn { op: if q { N::Tbx } else { N::Tbl }, q: false, size: 0, u: false, scalar: false, d, n, m, imm: len });
    }
    if b(w, 11, 7) == 0b11000 {
        let i = b(w, 19, 16);
        if i & 7 == 0 || odd(d) {
            return Op::Udf;
        }
        let size = i.trailing_zeros() as u8;
        return Op::Neon(Nn { op: N::DupS, q, size, u: false, scalar: false, d, n: 0, m, imm: (i >> (size + 1)) as u8 });
    }
    Op::Udf
}

fn neon_misc(w: u32, q: bool, d: u8, m: u8) -> Op {
    let size = b(w, 19, 18) as u8;
    let o = b(w, 10, 7);
    let f = bit(w, 10);
    let mk = |op: N, u: bool| if q && (d & 1 != 0 || m & 1 != 0) { Op::Udf } else { Op::Neon(Nn { op, q, size, u, scalar: false, d, n: 0, m, imm: 0 }) };
    let i = |op: N, u: bool| if size == 3 { Op::Udf } else { mk(op, u) };
    match b(w, 17, 16) {
        0 => match o {
            0 if size < 3 => mk(N::Rev64, false),
            1 if size < 2 => mk(N::Rev32, false),
            2 if size < 1 => mk(N::Rev16, false),
            4 | 5 => i(N::Paddl, o & 1 != 0),
            8 => i(N::Cls, false),
            9 => i(N::Clz, false),
            10 if size == 0 => mk(N::Cnt, false),
            11 if size == 0 => mk(N::Mvn, false),
            12 | 13 => i(N::Padal, o & 1 != 0),
            14 => i(N::Qabs, false),
            15 => i(N::Qneg, false),
            _ => Op::Udf,
        },
        1 => {
            let sel = |a: N, fl: N| {
                if f {
                    if size == 2 { mk(fl, false) } else { Op::Udf }
                } else {
                    i(a, false)
                }
            };
            match o & 7 {
                0 => sel(N::Cgt0, N::FCgt0),
                1 => sel(N::Cge0, N::FCge0),
                2 => sel(N::Ceq0, N::FCeq0),
                3 => sel(N::Cle0, N::FCle0),
                4 => sel(N::Clt0, N::FClt0),
                6 => sel(N::Abs, N::FAbs),
                7 => sel(N::Neg, N::FNeg),
                _ => Op::Udf,
            }
        }
        2 => match o {
            0 if size == 0 => mk(N::Swp, false),
            1 => i(N::Trn, false),
            2 if size < 2 || (q && size == 2) => mk(N::Uzp, false),
            3 if size < 2 || (q && size == 2) => mk(N::Zip, false),
            4 | 5 if size < 3 && m & 1 == 0 => {
                let (op, u) = match (o, q) {
                    (4, false) => (N::Movn, false),
                    (4, true) => (N::Qmovun, false),
                    (_, u) => (N::Qmovn, u),
                };
                Op::Neon(Nn { op, q: false, size, u, scalar: false, d, n: 0, m, imm: 0 })
            }
            6 if !q && size < 3 && d & 1 == 0 => Op::Neon(Nn { op: N::ShllMax, q: false, size, u: false, scalar: false, d, n: 0, m, imm: 8 << size }),
            12 if !q && size == 1 && m & 1 == 0 => Op::Neon(Nn { op: N::CvtHs, q: false, size, u: false, scalar: false, d, n: 0, m, imm: 0 }),
            14 if !q && size == 1 && d & 1 == 0 => Op::Neon(Nn { op: N::CvtSh, q: false, size, u: false, scalar: false, d, n: 0, m, imm: 0 }),
            _ => Op::Udf,
        },
        _ if size == 2 => match o {
            8 => mk(N::Recpe, false),
            10 => mk(N::FRecpe, false),
            9 => mk(N::Rsqrte, false),
            11 => mk(N::FRsqrte, false),
            12 => mk(N::CvtSf, false),
            13 => mk(N::CvtUf, false),
            14 => mk(N::CvtFs, false),
            15 => mk(N::CvtFu, false),
            _ => Op::Udf,
        },
        _ => Op::Udf,
    }
}

fn neon_ls(w: u32) -> Op {
    let load = bit(w, 21);
    let d = (b(w, 15, 12) | (bit(w, 22) as u32) << 4) as u8;
    let (rn, rm) = (b(w, 19, 16) as u8, b(w, 3, 0) as u8);
    let a = b(w, 11, 8);
    let mk = |kind: u8, n: u8, regs: u8, inc: u8, size: u8, idx: u32| {
        let last = d as u32 + (n as u32 - 1) * inc as u32 + if kind == 0 { (regs as u32 - 1) * if n == 1 { 1 } else { 1 } } else if n == 1 { regs as u32 - 1 } else { 0 };
        if last > 31 {
            return Op::Udf;
        }
        Op::NeonLd(Nl { load, kind, n, regs, inc, size, idx: idx as u8, d, rn, rm })
    };
    if !bit(w, 23) {
        let size = b(w, 7, 6) as u8;
        let al = b(w, 5, 4);
        return match a {
            2 => mk(0, 1, 4, 1, size, 0),
            6 if al & 2 == 0 => mk(0, 1, 3, 1, size, 0),
            7 if al & 2 == 0 => mk(0, 1, 1, 1, size, 0),
            10 if al != 3 => mk(0, 1, 2, 1, size, 0),
            _ if size == 3 => Op::Udf,
            8 if al != 3 => mk(0, 2, 1, 1, size, 0),
            9 if al != 3 => mk(0, 2, 1, 2, size, 0),
            3 => mk(0, 2, 2, 2, size, 0),
            4 if al & 2 == 0 => mk(0, 3, 1, 1, size, 0),
            5 if al & 2 == 0 => mk(0, 3, 1, 2, size, 0),
            0 => mk(0, 4, 1, 1, size, 0),
            1 => mk(0, 4, 1, 2, size, 0),
            _ => Op::Udf,
        };
    }
    let n = b(w, 9, 8) as u8 + 1;
    if b(w, 11, 10) == 3 {
        if !load {
            return Op::Udf;
        }
        let size = b(w, 7, 6) as u8;
        let t = bit(w, 5) as u8;
        // VLD4 de mots alignés : taille codée 3.
        let size = if size == 3 {
            if n == 4 && bit(w, 4) { 2 } else { return Op::Udf }
        } else {
            size
        };
        if n == 3 && bit(w, 4) || n == 1 && size == 0 && bit(w, 4) {
            return Op::Udf;
        }
        return if n == 1 { mk(2, 1, t + 1, 1, size, 0) } else { mk(2, n, 1, t + 1, size, 0) };
    }
    let size = b(w, 11, 10) as u8;
    let ia = b(w, 7, 4);
    let (idx, inc) = match size {
        0 => (ia >> 1, 1),
        1 => (ia >> 2, 1 + (ia >> 1 & 1)),
        _ => (ia >> 3, 1 + (ia >> 2 & 1)),
    };
    mk(1, n, 1, if n == 1 { 1 } else { inc as u8 }, size, idx)
}

// --- Thumb ---

fn thumb16(a: u32, h: u32, in_it: bool) -> Inst {
    let i = |op: Op| Inst { op, cond: 14, len: 2 };
    let s = !in_it;
    let r = |lo: u32| b(h, lo + 2, lo) as u8;
    let dp = |op: D, rd: u8, rn: u8, sh: Sh| Op::Dp { op, s, rd, rn, sh };
    let pc = a.wrapping_add(4);
    let mem = |load, sz, rt: u8, rn: u8, off: u32| Op::Mem { load, sz, rt, rt2: 0, rn, off: Off::Imm(off as i32), pre: true, wb: false, pc: pc & !3 };
    match h >> 10 {
        0..=15 => match h >> 11 & 7 {
            k @ 0..=2 => {
                let (t, n) = imm_shift(k, b(h, 10, 6));
                i(dp(D::Mov, r(0), 0, Sh::Reg(r(3), t, n)))
            }
            3 => {
                let sh = if bit(h, 10) { Sh::Imm(b(h, 8, 6), 2) } else { Sh::Reg(r(6), 0, 0) };
                i(dp(if bit(h, 9) { D::Sub } else { D::Add }, r(0), r(3), sh))
            }
            4 => i(dp(D::Mov, r(8), 0, Sh::Imm(h & 0xFF, 2))),
            5 => i(Op::Dp { op: D::Cmp, s: true, rd: 0, rn: r(8), sh: Sh::Imm(h & 0xFF, 2) }),
            6 => i(dp(D::Add, r(8), r(8), Sh::Imm(h & 0xFF, 2))),
            _ => i(dp(D::Sub, r(8), r(8), Sh::Imm(h & 0xFF, 2))),
        },
        16 => {
            let (d, m) = (r(0), r(3));
            let rr = |t: u8| dp(D::Mov, d, 0, Sh::RegReg(d, t, m));
            let reg = Sh::Reg(m, 0, 0);
            i(match b(h, 9, 6) {
                0 => dp(D::And, d, d, reg),
                1 => dp(D::Eor, d, d, reg),
                2 => rr(0),
                3 => rr(1),
                4 => rr(2),
                5 => dp(D::Adc, d, d, reg),
                6 => dp(D::Sbc, d, d, reg),
                7 => rr(3),
                8 => Op::Dp { op: D::Tst, s: true, rd: 0, rn: d, sh: reg },
                9 => dp(D::Rsb, d, m, Sh::Imm(0, 2)),
                10 => Op::Dp { op: D::Cmp, s: true, rd: 0, rn: d, sh: reg },
                11 => Op::Dp { op: D::Cmn, s: true, rd: 0, rn: d, sh: reg },
                12 => dp(D::Orr, d, d, reg),
                13 => Op::Mul { s, rd: d, rn: m, rm: d },
                14 => dp(D::Bic, d, d, reg),
                _ => dp(D::Mvn, d, 0, reg),
            })
        }
        17 => {
            let rd = (h & 7 | h >> 4 & 8) as u8;
            let rm = b(h, 6, 3) as u8;
            i(match b(h, 9, 8) {
                0 => Op::Dp { op: D::Add, s: false, rd, rn: rd, sh: Sh::Reg(rm, 0, 0) },
                1 => Op::Dp { op: D::Cmp, s: true, rd: 0, rn: rd, sh: Sh::Reg(rm, 0, 0) },
                2 => Op::Dp { op: D::Mov, s: false, rd, rn: 0, sh: Sh::Reg(rm, 0, 0) },
                _ => Op::Bx { rm, link: bit(h, 7) },
            })
        }
        18 | 19 => i(mem(true, Sz::W, r(8), 15, (h & 0xFF) * 4)),
        20..=23 => {
            let (load, sz) = [(false, Sz::W), (false, Sz::H), (false, Sz::B), (true, Sz::Sb), (true, Sz::W), (true, Sz::H), (true, Sz::B), (true, Sz::Sh)][b(h, 11, 9) as usize];
            i(Op::Mem { load, sz, rt: r(0), rt2: 0, rn: r(3), off: Off::Reg(r(6), 0, 0, false), pre: true, wb: false, pc: pc & !3 })
        }
        24..=27 => i(mem(bit(h, 11), Sz::W, r(0), r(3), b(h, 10, 6) * 4)),
        28..=31 => i(mem(bit(h, 11), Sz::B, r(0), r(3), b(h, 10, 6))),
        32..=35 => i(mem(bit(h, 11), Sz::H, r(0), r(3), b(h, 10, 6) * 2)),
        36..=39 => i(mem(bit(h, 11), Sz::W, r(8), 13, (h & 0xFF) * 4)),
        40 | 41 => i(Op::Dp { op: D::Mov, s: false, rd: r(8), rn: 0, sh: Sh::Imm((pc & !3).wrapping_add((h & 0xFF) * 4), 2) }),
        42 | 43 => i(Op::Dp { op: D::Add, s: false, rd: r(8), rn: 13, sh: Sh::Imm((h & 0xFF) * 4, 2) }),
        44..=47 => i(match b(h, 11, 8) {
            0 => Op::Dp { op: if bit(h, 7) { D::Sub } else { D::Add }, s: false, rd: 13, rn: 13, sh: Sh::Imm((h & 0x7F) * 4, 2) },
            1 | 3 | 9 | 11 => Op::Cbz { nz: bit(h, 11), rn: r(0), target: pc.wrapping_add((h >> 9 & 1) << 6 | b(h, 7, 3) << 1) | 1 },
            2 => Op::Ext { k: [3, 2, 7, 6][b(h, 7, 6) as usize], rd: r(0), rn: 15, rm: r(3), rot: 0 },
            4 | 5 => Op::Ldm { load: false, rn: 13, list: (h & 0xFF | (h >> 8 & 1) << 14) as u16, inc: false, before: true, wb: true },
            12 | 13 => Op::Ldm { load: true, rn: 13, list: (h & 0xFF | (h >> 8 & 1) << 15) as u16, inc: true, before: false, wb: true },
            10 => match b(h, 7, 6) {
                0 => Op::Media { op: M::Rev, imm: 0, rd: r(0), rn: 0, rm: r(3), ty: 0, amt: 0 },
                1 => Op::Media { op: M::Rev16, imm: 0, rd: r(0), rn: 0, rm: r(3), ty: 0, amt: 0 },
                3 => Op::Media { op: M::Revsh, imm: 0, rd: r(0), rn: 0, rm: r(3), ty: 0, amt: 0 },
                _ => Op::Udf,
            },
            14 => Op::Bkpt(h & 0xFF),
            15 => {
                if h & 15 != 0 {
                    Op::It(h as u8)
                } else {
                    Op::Nop
                }
            }
            _ => Op::Udf,
        }),
        48..=51 => {
            let list = (h & 0xFF) as u16;
            let rn = r(8);
            let load = bit(h, 11);
            i(Op::Ldm { load, rn, list, inc: true, before: false, wb: !load || list >> rn & 1 == 0 })
        }
        52..=55 => match b(h, 11, 8) {
            15 => i(Op::Svc(h & 0xFF)),
            14 => i(Op::Udf),
            c => Inst { op: Op::B { target: pc.wrapping_add((sx(h & 0xFF, 8) << 1) as u32) | 1, link: false }, cond: c as u8, len: 2 },
        },
        56 | 57 => i(Op::B { target: pc.wrapping_add((sx(h & 0x7FF, 11) << 1) as u32) | 1, link: false }),
        _ => i(Op::Udf),
    }
}

fn thumb32(a: u32, h: u32, l: u32) -> Inst {
    let pc = a.wrapping_add(4);
    let i = |op: Op| Inst { op, cond: 14, len: 4 };
    let rn = b(h, 3, 0) as u8;
    let (rt, rd, rm) = (b(l, 15, 12) as u8, b(l, 11, 8) as u8, b(l, 3, 0) as u8);
    let op2 = b(h, 10, 4);
    match b(h, 12, 11) {
        1 => match op2 {
            k if k & 0x64 == 0 => {
                // Plusieurs registres.
                match b(h, 8, 7) {
                    1 => i(Op::Ldm { load: bit(h, 4), rn, list: l as u16, inc: true, before: false, wb: bit(h, 5) }),
                    2 => i(Op::Ldm { load: bit(h, 4), rn, list: l as u16, inc: false, before: true, wb: bit(h, 5) }),
                    _ => i(Op::Udf),
                }
            }
            k if k & 0x64 == 4 => i(t32_dual(pc, h, l)),
            k if k & 0x60 == 0x20 => {
                let (t, n) = imm_shift(b(l, 5, 4), b(l, 14, 12) << 2 | b(l, 7, 6));
                let s = bit(h, 4);
                if b(h, 8, 5) == 6 {
                    // PKH.
                    if s || bit(l, 4) {
                        return i(Op::Udf);
                    }
                    return i(Op::Media { op: if bit(l, 5) { M::PkhTb } else { M::PkhBt }, imm: 0, rd, rn, rm, ty: t, amt: n });
                }
                i(t32_dp(b(h, 8, 5), s, rd, rn, Sh::Reg(rm, t, n)))
            }
            _ => i(t32_coproc(pc, h, l)),
        },
        2 => {
            if bit(l, 15) {
                return t32_branch(pc, h, l);
            }
            let i12 = (h >> 10 & 1) << 11 | b(l, 14, 12) << 8 | b(l, 7, 0);
            let s = bit(h, 4);
            if !bit(h, 9) {
                return i(t32_dp(b(h, 8, 5), s, rd, rn, thumb_imm(i12)));
            }
            let imm16 = (rn as u32) << 12 | i12;
            let lsb = b(l, 14, 12) << 2 | b(l, 7, 6);
            let w5 = b(l, 4, 0);
            i(match b(h, 8, 4) {
                0 if rn == 15 => Op::Dp { op: D::Mov, s: false, rd, rn: 0, sh: Sh::Imm((pc & !3).wrapping_add(i12), 2) },
                0 => Op::Dp { op: D::Add, s: false, rd, rn, sh: Sh::Imm(i12, 2) },
                4 => Op::Dp { op: D::Mov, s: false, rd, rn: 0, sh: Sh::Imm(imm16, 2) },
                10 if rn == 15 => Op::Dp { op: D::Mov, s: false, rd, rn: 0, sh: Sh::Imm((pc & !3).wrapping_sub(i12), 2) },
                10 => Op::Dp { op: D::Sub, s: false, rd, rn, sh: Sh::Imm(i12, 2) },
                12 => Op::Movt { rd, imm: imm16 as u16 },
                k @ (16 | 18 | 24 | 26) => {
                    let u = k & 8 != 0;
                    if k & 2 != 0 && lsb == 0 {
                        Op::Media { op: if u { M::Usat16 } else { M::Ssat16 }, imm: (l & 15) as u8 + !u as u8, rd, rn: 0, rm: rn, ty: 0, amt: 0 }
                    } else {
                        let (t, n) = imm_shift(if k & 2 != 0 { 2 } else { 0 }, lsb);
                        Op::Media { op: if u { M::Usat } else { M::Ssat }, imm: w5 as u8 + !u as u8, rd, rn: 0, rm: rn, ty: t, amt: n }
                    }
                }
                20 => Op::Bfx { signed: true, rd, rn, lsb: lsb as u8, w: w5 as u8 + 1 },
                28 => Op::Bfx { signed: false, rd, rn, lsb: lsb as u8, w: w5 as u8 + 1 },
                22 => bfi(rd, if rn == 15 { 16 } else { rn }, lsb, w5),
                _ => Op::Udf,
            })
        }
        _ => match op2 {
            k if k & 0x71 == 0 => i(t32_store(h, l, pc)),
            k if k & 0x71 == 0x10 => i(neon_ls(0xF400_0000 | (h & 0xFF) << 16 | l)),
            k if k & 0x67 == 1 => i(t32_load(h, l, Sz::B, pc)),
            k if k & 0x67 == 3 => i(t32_load(h, l, Sz::H, pc)),
            k if k & 0x67 == 5 => i(t32_load(h, l, Sz::W, pc)),
            k if k & 0x70 == 0x20 => i(t32_reg(h, l)),
            k if k & 0x78 == 0x30 => i(t32_mul(h, l)),
            k if k & 0x78 == 0x38 => {
                let (lo, hi) = (rt, rd);
                i(match (b(h, 6, 4), b(l, 7, 4)) {
                    (0, 0) => Op::Mull { k: 2, s: false, lo, hi, rn, rm },
                    (1, 15) => Op::Media { op: M::Sdiv, imm: 0, rd, rn, rm, ty: 0, amt: 0 },
                    (2, 0) => Op::Mull { k: 0, s: false, lo, hi, rn, rm },
                    (3, 15) => Op::Media { op: M::Udiv, imm: 0, rd, rn, rm, ty: 0, amt: 0 },
                    (4, 0) => Op::Mull { k: 3, s: false, lo, hi, rn, rm },
                    (4, k) if k & 12 == 8 => Op::SmlalXy { lo, hi, rn, rm, x: k & 2 != 0, y: k & 1 != 0 },
                    (4, k) if k & 14 == 12 => Op::Smlald { sub: false, x: k & 1 != 0, lo, hi, rn, rm },
                    (5, k) if k & 14 == 12 => Op::Smlald { sub: true, x: k & 1 != 0, lo, hi, rn, rm },
                    (6, 0) => Op::Mull { k: 1, s: false, lo, hi, rn, rm },
                    (6, 6) => Op::Mull { k: 4, s: false, lo, hi, rn, rm },
                    _ => Op::Udf,
                })
            }
            k if k & 0x40 != 0 => i(t32_coproc(pc, h, l)),
            _ => i(Op::Udf),
        },
    }
}

fn t32_dp(k: u32, s: bool, rd: u8, rn: u8, sh: Sh) -> Op {
    let t = s && rd == 15;
    let op = match k {
        0 => if t { D::Tst } else { D::And },
        1 => D::Bic,
        2 => if rn == 15 { D::Mov } else { D::Orr },
        3 => if rn == 15 { D::Mvn } else { D::Orn },
        4 => if t { D::Teq } else { D::Eor },
        8 => if t { D::Cmn } else { D::Add },
        10 => D::Adc,
        11 => D::Sbc,
        13 => if t { D::Cmp } else { D::Sub },
        14 => D::Rsb,
        _ => return Op::Udf,
    };
    if t && !op.no_rd() {
        return Op::Udf;
    }
    Op::Dp { op, s, rd, rn, sh }
}

/// Doubles, exclusifs, TBB et TBH.
fn t32_dual(pc: u32, h: u32, l: u32) -> Op {
    let rn = b(h, 3, 0) as u8;
    let (rt, rt2, rd) = (b(l, 15, 12) as u8, b(l, 11, 8) as u8, b(l, 3, 0) as u8);
    let (o1, o2, o3) = (b(h, 8, 7), b(h, 5, 4), b(l, 7, 4));
    let imm = b(l, 7, 0);
    if o1 == 0 && o2 == 0 {
        return Op::Strex { sz: Sz::W, rd: rt2, rt, rt2: 0, rn, imm: imm as u16 * 4 };
    }
    if o1 == 0 && o2 == 1 {
        return Op::Ldrex { sz: Sz::W, rt, rt2: 0, rn, imm: imm as u16 * 4 };
    }
    if o1 == 1 && o2 < 2 {
        return match (o2, o3) {
            (0, 4) => Op::Strex { sz: Sz::B, rd, rt, rt2: 0, rn, imm: 0 },
            (0, 5) => Op::Strex { sz: Sz::H, rd, rt, rt2: 0, rn, imm: 0 },
            (0, 7) => Op::Strex { sz: Sz::D, rd, rt, rt2, rn, imm: 0 },
            (1, 0 | 1) => Op::Tb { h: o3 == 1, rn, rm: rd },
            (1, 4) => Op::Ldrex { sz: Sz::B, rt, rt2: 0, rn, imm: 0 },
            (1, 5) => Op::Ldrex { sz: Sz::H, rt, rt2: 0, rn, imm: 0 },
            (1, 7) => Op::Ldrex { sz: Sz::D, rt, rt2, rn, imm: 0 },
            _ => Op::Udf,
        };
    }
    let (p, up, wb, load) = (bit(h, 8), bit(h, 7), bit(h, 5), bit(h, 4));
    let o = imm as i32 * 4;
    Op::Mem { load, sz: Sz::D, rt, rt2, rn, off: Off::Imm(if up { o } else { -o }), pre: p, wb, pc: pc & !3 }
}

fn t32_store(h: u32, l: u32, pc: u32) -> Op {
    let rn = b(h, 3, 0) as u8;
    let rt = b(l, 15, 12) as u8;
    let sz = match b(h, 6, 5) {
        0 => Sz::B,
        1 => Sz::H,
        2 => Sz::W,
        _ => return Op::Udf,
    };
    t32_addr(h, l, false, sz, rt, rn, pc)
}

fn t32_addr(h: u32, l: u32, load: bool, sz: Sz, rt: u8, rn: u8, pc: u32) -> Op {
    let pc = pc & !3;
    if rn == 15 {
        let o = b(l, 11, 0) as i32;
        return Op::Mem { load, sz, rt, rt2: 0, rn, off: Off::Imm(if bit(h, 7) { o } else { -o }), pre: true, wb: false, pc };
    }
    if bit(h, 7) {
        return Op::Mem { load, sz, rt, rt2: 0, rn, off: Off::Imm(b(l, 11, 0) as i32), pre: true, wb: false, pc };
    }
    if bit(l, 11) {
        let (p, up, wb) = (bit(l, 10), bit(l, 9), bit(l, 8));
        if !p && !wb {
            return Op::Udf;
        }
        // P=1 U=1 W=0 : accès non privilégié (LDRT), pareil en mode utilisateur.
        let o = b(l, 7, 0) as i32;
        return Op::Mem { load, sz, rt, rt2: 0, rn, off: Off::Imm(if up { o } else { -o }), pre: p, wb, pc };
    }
    if b(l, 10, 6) != 0 {
        return Op::Udf;
    }
    Op::Mem { load, sz, rt, rt2: 0, rn, off: Off::Reg(b(l, 3, 0) as u8, 0, b(l, 5, 4) as u8, false), pre: true, wb: false, pc }
}

fn t32_load(h: u32, l: u32, sz: Sz, pc: u32) -> Op {
    let rn = b(h, 3, 0) as u8;
    let rt = b(l, 15, 12) as u8;
    let signed = bit(h, 8);
    let sz = match (sz, signed) {
        (Sz::B, true) => Sz::Sb,
        (Sz::H, true) => Sz::Sh,
        (Sz::W, true) => return Op::Udf,
        (s, _) => s,
    };
    // Préchargements.
    if rt == 15 && sz != Sz::W && (rn == 15 || bit(h, 7) || !bit(l, 11) || b(l, 10, 8) == 4) {
        return Op::Nop;
    }
    t32_addr(h, l, true, sz, rt, rn, pc)
}

fn t32_reg(h: u32, l: u32) -> Op {
    let rn = b(h, 3, 0) as u8;
    let (rd, rm) = (b(l, 11, 8) as u8, b(l, 3, 0) as u8);
    let (o1, o2) = (b(h, 7, 4), b(l, 7, 4));
    if b(l, 15, 12) != 15 {
        return Op::Udf;
    }
    let med = |op, imm: u32| Op::Media { op, imm: imm as u8, rd, rn, rm, ty: 0, amt: 0 };
    if o1 < 8 && o2 == 0 {
        let s = bit(h, 4);
        return Op::Dp { op: D::Mov, s, rd, rn: 0, sh: Sh::RegReg(rn, b(h, 6, 5) as u8, rm) };
    }
    if o1 < 8 && o2 & 8 != 0 {
        let k = match o1 {
            0 => 3,
            1 => 7,
            2 => 0,
            3 => 4,
            4 => 2,
            5 => 6,
            _ => return Op::Udf,
        };
        return Op::Ext { k, rd, rn, rm, rot: b(l, 5, 4) as u8 * 8 };
    }
    if o1 >= 8 && o2 < 8 {
        let k = match o1 & 7 {
            0 => 4,
            1 => 0,
            2 => 1,
            4 => 7,
            5 => 3,
            6 => 2,
            _ => return Op::Udf,
        };
        let p = match o2 {
            0 => 1,
            1 => 2,
            2 => 3,
            4 => 5,
            5 => 6,
            6 => 7,
            _ => return Op::Udf,
        };
        return med(M::Par, p << 3 | k);
    }
    if o1 >= 8 && o2 & 12 == 8 {
        return match (o1 & 7, o2 & 3) {
            // QADD Rd, Rm, Rn : Rn est le deuxième opérande (doublé), comme en A32.
            (0, 0) => med(M::Qadd, 0),
            (0, 1) => med(M::Qdadd, 0),
            (0, 2) => med(M::Qsub, 0),
            (0, 3) => med(M::Qdsub, 0),
            (1, 0) => med(M::Rev, 0),
            (1, 1) => med(M::Rev16, 0),
            (1, 2) => med(M::Rbit, 0),
            (1, 3) => med(M::Revsh, 0),
            (2, 0) => med(M::Sel, 0),
            (3, 0) => med(M::Clz, 0),
            _ => Op::Udf,
        };
    }
    Op::Udf
}

fn t32_mul(h: u32, l: u32) -> Op {
    let rn = b(h, 3, 0) as u8;
    let (ra, rd, rm) = (b(l, 15, 12) as u8, b(l, 11, 8) as u8, b(l, 3, 0) as u8);
    let o2 = b(l, 5, 4);
    let ra16 = if ra == 15 { 16 } else { ra };
    if b(l, 7, 6) != 0 {
        return Op::Udf;
    }
    let (x, y) = (o2 & 2 != 0, o2 & 1 != 0);
    match b(h, 6, 4) {
        0 if o2 == 0 && ra == 15 => Op::Mul { s: false, rd, rn, rm },
        0 if o2 == 0 => Op::Mla { s: false, sub: false, rd, rn, rm, ra },
        0 if o2 == 1 => Op::Mla { s: false, sub: true, rd, rn, rm, ra },
        1 => Op::SmlaXy { rd, rn, rm, ra: ra16, x, y },
        2 if o2 < 2 => Op::Smlad { sub: false, x: y, rd, rn, rm, ra: ra16 },
        3 if o2 < 2 => Op::SmlaW { rd, rn, rm, ra: ra16, y },
        4 if o2 < 2 => Op::Smlad { sub: true, x: y, rd, rn, rm, ra: ra16 },
        5 if o2 < 2 => Op::Smmla { sub: false, r: y, rd, rn, rm, ra: ra16 },
        6 if o2 < 2 => Op::Smmla { sub: true, r: y, rd, rn, rm, ra },
        7 if o2 == 0 => Op::Usada8 { rd, rn, rm, ra: ra16 },
        _ => Op::Udf,
    }
}

fn t32_coproc(pc: u32, h: u32, l: u32) -> Op {
    let w = (h & 0xFFF) << 16 | l;
    if b(h, 9, 8) == 3 {
        // NEON, opérations : U est le bit 12.
        return neon_dp(0xF200_0000 | (h >> 12 & 1) << 24 | (h & 0xFF) << 16 | l);
    }
    // T2 (1111) : coprocesseurs étendus, absents.
    if bit(h, 12) {
        return Op::Udf;
    }
    match b(h, 9, 8) {
        0 | 1 => vfp_ls(w, pc & !3),
        _ => coproc(w),
    }
}

fn t32_branch(pc: u32, h: u32, l: u32) -> Inst {
    let i = |op: Op| Inst { op, cond: 14, len: 4 };
    let s = h >> 10 & 1;
    let (j1, j2) = (l >> 13 & 1, l >> 11 & 1);
    let far = || {
        let (i1, i2) = (!(j1 ^ s) & 1, !(j2 ^ s) & 1);
        sx(s << 24 | i1 << 23 | i2 << 22 | b(h, 9, 0) << 12 | b(l, 10, 0) << 1, 25) as u32
    };
    match (bit(l, 14), bit(l, 12)) {
        (false, true) => i(Op::B { target: pc.wrapping_add(far()) | 1, link: false }),
        (true, true) => i(Op::B { target: pc.wrapping_add(far()) | 1, link: true }),
        (true, false) if !bit(l, 0) => i(Op::B { target: (pc & !3).wrapping_add(far()), link: true }),
        (false, false) => {
            let c = b(h, 9, 6);
            if c < 14 {
                let o = sx(s << 20 | j2 << 19 | j1 << 18 | b(h, 5, 0) << 12 | b(l, 10, 0) << 1, 21) as u32;
                return Inst { op: Op::B { target: pc.wrapping_add(o) | 1, link: false }, cond: c as u8, len: 4 };
            }
            i(match b(h, 10, 4) {
                0x38 => Op::Msr { mask: (bit(l, 11) as u8) | (bit(l, 10) as u8) << 1, sh: Sh::Reg(b(h, 3, 0) as u8, 0, 0) },
                0x3A => Op::Nop,
                0x3B => match b(l, 7, 4) {
                    2 => Op::Clrex,
                    4..=6 => Op::Nop,
                    _ => Op::Udf,
                },
                0x3C => Op::Bx { rm: b(h, 3, 0) as u8, link: false },
                0x3E if b(h, 3, 0) == 15 => Op::Mrs { rd: b(l, 11, 8) as u8 },
                _ => Op::Udf,
            })
        }
        _ => i(Op::Udf),
    }
}

/// Fin de bloc : écrit PC, ou rend la main.
pub fn ends(op: &Op) -> bool {
    match *op {
        Op::B { .. } | Op::Bx { .. } | Op::Cbz { .. } | Op::Tb { .. } | Op::Svc(_) | Op::Bkpt(_) | Op::Udf => true,
        Op::Dp { op, rd, .. } => rd == 15 && !op.no_rd(),
        Op::Mem { load, rt, sz, .. } => load && rt == 15 && sz == Sz::W,
        Op::Ldm { load, list, .. } => load && list & 0x8000 != 0,
        _ => false,
    }
}
