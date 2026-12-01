//! Décodage du SH-4.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Op {
    Illegal,
    // Transferts
    MovI,
    MovWPc,
    MovLPc,
    Mova,
    Mov,
    /// Chargement @Rm, taille en octets.
    Load(u8),
    LoadInc(u8),
    LoadR0(u8),
    /// @(disp,Rm) ; `imm` déjà multiplié.
    LoadDisp(u8),
    LoadGbr(u8),
    Store(u8),
    StoreDec(u8),
    StoreR0(u8),
    StoreDisp(u8),
    StoreGbr(u8),
    MovcaL,
    Movt,
    SwapB,
    SwapW,
    Xtrct,
    // Arithmétique
    Add,
    AddI,
    Addc,
    Addv,
    CmpEqI,
    CmpEq,
    CmpHs,
    CmpGe,
    CmpHi,
    CmpGt,
    CmpPl,
    CmpPz,
    CmpStr,
    Div1,
    Div0s,
    Div0u,
    Dmuls,
    Dmulu,
    Dt,
    ExtsB,
    ExtsW,
    ExtuB,
    ExtuW,
    MacL,
    MacW,
    MulL,
    MulsW,
    MuluW,
    Neg,
    Negc,
    Sub,
    Subc,
    Subv,
    // Logique
    And,
    AndI,
    AndB,
    Not,
    Or,
    OrI,
    OrB,
    Tas,
    Tst,
    TstI,
    TstB,
    Xor,
    XorI,
    XorB,
    // Décalages
    Rotl,
    Rotr,
    Rotcl,
    Rotcr,
    Shad,
    Shar,
    Shld,
    Shll,
    Shlr,
    /// Décalage constant (2, 8, 16).
    ShllN(u8),
    ShlrN(u8),
    // Sauts
    Bf,
    Bfs,
    Bt,
    Bts,
    Bra,
    Braf,
    Bsr,
    Bsrf,
    Jmp,
    Jsr,
    Rts,
    Rte,
    Trapa,
    Sleep,
    // Système
    Nop,
    Clrmac,
    Clrs,
    Clrt,
    Sets,
    Sett,
    Ldtlb,
    Ocbi,
    Ocbp,
    Ocbwb,
    Pref,
    /// LDC, LDS (registre `Sys`), depuis Rn ou @Rn+.
    Ldc(Sys),
    LdcL(Sys),
    Stc(Sys),
    StcL(Sys),
    // FPU
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    FcmpEq,
    FcmpGt,
    FLoadR0,
    FStoreR0,
    FLoad,
    FLoadInc,
    FStore,
    FStoreDec,
    Fmov,
    Fmac,
    Fsts,
    Flds,
    Float,
    Ftrc,
    Fneg,
    Fabs,
    Fsqrt,
    Fsrra,
    Fldi0,
    Fldi1,
    Fcnvsd,
    Fcnvds,
    Fipr,
    Fsca,
    Ftrv,
    Fschg,
    Frchg,
}

/// Registres de contrôle et système.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Sys {
    Sr,
    Gbr,
    Vbr,
    Ssr,
    Spc,
    Sgr,
    Dbr,
    Bank(u8),
    Mach,
    Macl,
    Pr,
    Fpul,
    Fpscr,
}
impl Sys {
    /// Instruction réservée au mode privilégié.
    pub fn privileged(self) -> bool {
        use Sys::*;
        matches!(self, Sr | Vbr | Ssr | Spc | Sgr | Dbr | Bank(_))
    }
    /// Registre de la FPU (interdit quand SR.FD est posé).
    pub fn fpu(self) -> bool {
        matches!(self, Sys::Fpul | Sys::Fpscr)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ins {
    pub op: Op,
    pub n: u8,
    pub m: u8,
    pub imm: i32,
}

/// Registre du champ m (bits 4-7) des instructions de transfert de contrôle.
fn control(m: u8) -> Option<Sys> {
    Some(match m {
        0 => Sys::Sr,
        1 => Sys::Gbr,
        2 => Sys::Vbr,
        3 => Sys::Ssr,
        4 => Sys::Spc,
        8..=15 => Sys::Bank(m & 7),
        _ => return None,
    })
}
fn system(m: u8) -> Option<Sys> {
    Some(match m {
        0 => Sys::Mach,
        1 => Sys::Macl,
        2 => Sys::Pr,
        5 => Sys::Fpul,
        6 => Sys::Fpscr,
        15 => Sys::Dbr,
        _ => return None,
    })
}

pub fn decode(w: u16) -> Ins {
    use Op::*;
    let w = w as u32;
    let n = (w >> 8 & 15) as u8;
    let m = (w >> 4 & 15) as u8;
    let mut imm = w as u8 as i8 as i32;
    let d4 = (w & 15) as i32;
    let d8 = (w & 255) as i32;
    let sz = |v: u32| 1u8 << (v & 3);
    let or = |o: Option<Sys>, f: fn(Sys) -> Op| o.map_or(Illegal, f);
    let sgr = |m: u8| if m == 3 { Some(Sys::Sgr) } else { system(m) };
    let (mut rn, mut rm) = (n, m);
    let op = match w >> 12 {
        0 => match w & 15 {
            2 => or(control(m), Stc),
            3 => match m {
                0 => Bsrf,
                2 => Braf,
                8 => Pref,
                9 => Ocbi,
                10 => Ocbp,
                11 => Ocbwb,
                12 => MovcaL,
                _ => Illegal,
            },
            4..=6 => StoreR0(sz(w)),
            7 => MulL,
            8 => match (n, m) {
                (0, 0) => Clrt,
                (0, 1) => Sett,
                (0, 2) => Clrmac,
                (0, 3) => Ldtlb,
                (0, 4) => Clrs,
                (0, 5) => Sets,
                _ => Illegal,
            },
            9 => match (n, m) {
                (0, 0) => Nop,
                (0, 1) => Div0u,
                (_, 2) => Movt,
                _ => Illegal,
            },
            10 => or(sgr(m), Stc),
            11 => match (n, m) {
                (0, 0) => Rts,
                (0, 1) => Sleep,
                (0, 2) => Rte,
                _ => Illegal,
            },
            12..=14 => LoadR0(sz(w)),
            15 => MacL,
            _ => Illegal,
        },
        1 => {
            imm = d4 * 4;
            StoreDisp(4)
        }
        2 => match w & 15 {
            0..=2 => Store(sz(w)),
            4..=6 => StoreDec(sz(w)),
            7 => Div0s,
            8 => Tst,
            9 => And,
            10 => Xor,
            11 => Or,
            12 => CmpStr,
            13 => Xtrct,
            14 => MuluW,
            15 => MulsW,
            _ => Illegal,
        },
        3 => match w & 15 {
            0 => CmpEq,
            2 => CmpHs,
            3 => CmpGe,
            4 => Div1,
            5 => Dmulu,
            6 => CmpHi,
            7 => CmpGt,
            8 => Sub,
            10 => Subc,
            11 => Subv,
            12 => Add,
            13 => Dmuls,
            14 => Addc,
            15 => Addv,
            _ => Illegal,
        },
        4 => match (w & 15, m) {
            // SHLL et SHAL sont identiques.
            (0, 0 | 2) => Shll,
            (0, 1) => Dt,
            (1, 0) => Shlr,
            (1, 1) => CmpPz,
            (1, 2) => Shar,
            (2, _) => or(sgr(m), StcL),
            (3, _) => or(control(m), StcL),
            (4, 0) => Rotl,
            (4, 2) => Rotcl,
            (5, 0) => Rotr,
            (5, 1) => CmpPl,
            (5, 2) => Rotcr,
            (6, _) => or(system(m), LdcL),
            (7, _) => or(control(m), LdcL),
            (8, 0) => ShllN(2),
            (8, 1) => ShllN(8),
            (8, 2) => ShllN(16),
            (9, 0) => ShlrN(2),
            (9, 1) => ShlrN(8),
            (9, 2) => ShlrN(16),
            (10, _) => or(system(m), Ldc),
            (11, 0) => Jsr,
            (11, 1) => Tas,
            (11, 2) => Jmp,
            (12, _) => Shad,
            (13, _) => Shld,
            (14, _) => or(control(m), Ldc),
            (15, _) => MacW,
            _ => Illegal,
        },
        5 => {
            imm = d4 * 4;
            LoadDisp(4)
        }
        6 => match w & 15 {
            0..=2 => Load(sz(w)),
            3 => Mov,
            4..=6 => LoadInc(sz(w)),
            7 => Not,
            8 => SwapB,
            9 => SwapW,
            10 => Negc,
            11 => Neg,
            12 => ExtuB,
            13 => ExtuW,
            14 => ExtsB,
            _ => ExtsW,
        },
        7 => AddI,
        8 => match n {
            0 | 1 => {
                (rn, rm) = (m, 0);
                imm = d4 << n;
                StoreDisp(1 << n)
            }
            4 | 5 => {
                rn = 0;
                imm = d4 << (n - 4);
                LoadDisp(1 << (n - 4))
            }
            8 => {
                rn = 0;
                CmpEqI
            }
            9 => Bt,
            11 => Bf,
            13 => Bts,
            15 => Bfs,
            _ => Illegal,
        },
        9 => {
            imm = d8 * 2;
            MovWPc
        }
        10 | 11 => {
            imm = ((w << 20) as i32 >> 20) * 2;
            if w >> 12 == 10 {
                Bra
            } else {
                Bsr
            }
        }
        12 => {
            (rn, rm) = (0, 0);
            match n {
                0..=2 => {
                    imm = d8 << n;
                    StoreGbr(1 << n)
                }
                4..=6 => {
                    imm = d8 << (n - 4);
                    LoadGbr(1 << (n - 4))
                }
                7 => {
                    imm = d8 * 4;
                    Mova
                }
                _ => {
                    imm = d8;
                    match n {
                        3 => Trapa,
                        8 => TstI,
                        9 => AndI,
                        10 => XorI,
                        11 => OrI,
                        12 => TstB,
                        13 => AndB,
                        14 => XorB,
                        _ => OrB,
                    }
                }
            }
        }
        13 => {
            imm = d8 * 4;
            MovLPc
        }
        14 => MovI,
        _ => match w & 15 {
            0 => Fadd,
            1 => Fsub,
            2 => Fmul,
            3 => Fdiv,
            4 => FcmpEq,
            5 => FcmpGt,
            6 => FLoadR0,
            7 => FStoreR0,
            8 => FLoad,
            9 => FLoadInc,
            10 => FStore,
            11 => FStoreDec,
            12 => Fmov,
            14 => Fmac,
            13 => match m {
                0 => Fsts,
                1 => Flds,
                2 => Float,
                3 => Ftrc,
                4 => Fneg,
                5 => Fabs,
                6 => Fsqrt,
                7 => Fsrra,
                8 => Fldi0,
                9 => Fldi1,
                10 => Fcnvsd,
                11 => Fcnvds,
                14 => {
                    (rn, rm) = (n & 12, (n & 3) << 2);
                    Fipr
                }
                15 if n & 1 == 0 => Fsca,
                15 if n & 3 == 1 => {
                    rn = n & 12;
                    Ftrv
                }
                15 if n == 3 => Fschg,
                15 if n == 11 => Frchg,
                _ => Illegal,
            },
            _ => Illegal,
        },
    };
    Ins { op, n: rn, m: rm, imm }
}

impl Ins {
    /// Saut suivi d'un créneau de retard.
    pub fn delayed(&self) -> bool {
        use Op::*;
        matches!(self.op, Bfs | Bts | Bra | Braf | Bsr | Bsrf | Jmp | Jsr | Rts | Rte)
    }
    pub fn branch(&self) -> bool {
        self.delayed() || matches!(self.op, Op::Bf | Op::Bt)
    }
    /// Interdite dans un créneau de retard.
    pub fn slot_illegal(&self) -> bool {
        use Op::*;
        self.branch() || matches!(self.op, Trapa | Illegal | Ldc(Sys::Sr) | LdcL(Sys::Sr) | MovWPc | MovLPc | Mova)
    }
    /// Instruction de la FPU (exception si SR.FD).
    pub fn fpu(&self) -> bool {
        use Op::*;
        match self.op {
            Ldc(s) | LdcL(s) | Stc(s) | StcL(s) => s.fpu(),
            Fadd | Fsub | Fmul | Fdiv | FcmpEq | FcmpGt | FLoadR0 | FStoreR0 | FLoad | FLoadInc | FStore | FStoreDec | Fmov | Fmac | Fsts | Flds | Float | Ftrc | Fneg | Fabs | Fsqrt | Fsrra | Fldi0 | Fldi1 | Fcnvsd
            | Fcnvds | Fipr | Fsca | Ftrv | Fschg | Frchg => true,
            _ => false,
        }
    }
    pub fn privileged(&self) -> bool {
        use Op::*;
        match self.op {
            Ldc(s) | LdcL(s) | Stc(s) | StcL(s) => s.privileged(),
            Rte | Sleep | Ldtlb => true,
            _ => false,
        }
    }
    /// Instruction qui finit une région sans être un saut : SR, FPSCR, pagination, exception.
    pub fn ends(&self) -> bool {
        use Op::*;
        matches!(self.op, Illegal | Trapa | Sleep | Ldtlb | Ldc(Sys::Sr | Sys::Fpscr) | LdcL(Sys::Sr | Sys::Fpscr))
    }
}
