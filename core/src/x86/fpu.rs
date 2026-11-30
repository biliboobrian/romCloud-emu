//! x87 : toutes les instructions, en 80 bits exacts (routines partagées par l'interpréteur et le code
//! traduit ; ce dernier en traduit les plus courantes sur place, en double précision, quand le résultat est
//! le même au bit près). Non tenus : pointeurs d'instruction et d'opérande (FIP, FDP, FOP lus à 0).
use super::decode::Insn;
use super::soft::*;
use super::{trans, Cpu, Stop, CF, EAX, EXC_MF, OF, PF, R, ZF};

pub const SW_SF: u32 = 0x40;
pub const SW_ES: u32 = 0x80;
pub const C0: u32 = 0x100;
pub const C1: u32 = 0x200;
pub const C2: u32 = 0x400;
pub const C3: u32 = 0x4000;
const SW_B: u32 = 0x8000;

/// Instruction sans attente (ne signale pas une exception en suspens).
fn no_wait(i: &Insn) -> bool {
    match i.op {
        0xD9 => i.is_mem() && matches!(i.reg(), 6 | 7),
        0xDD => i.is_mem() && matches!(i.reg(), 6 | 7),
        0xDB => matches!(i.modrm, 0xE0..=0xE4),
        0xDF => i.modrm == 0xE0,
        _ => false,
    }
}

impl Cpu {
    #[inline]
    fn phys(&self, i: u32) -> usize {
        (self.ftop.wrapping_add(i) & 7) as usize
    }
    pub fn f_phys(&self, p: usize) -> F80 {
        if self.fdbl >> p & 1 != 0 {
            F80::from_f64(self.fd[p])
        } else {
            F80 { m: self.fm[p], e: self.fe[p] }
        }
    }
    pub fn f_set_phys(&mut self, p: usize, v: F80) {
        self.fdbl &= !(1 << p);
        self.fm[p] = v.m;
        self.fe[p] = v.e;
        self.fvalid |= 1 << p;
    }
    /// Toutes les formes doubles reportées dans la forme étendue.
    pub fn f_materialize(&mut self) {
        if self.fdbl != 0 {
            for p in 0..8 {
                if self.fdbl >> p & 1 != 0 {
                    let v = F80::from_f64(self.fd[p]);
                    self.fm[p] = v.m;
                    self.fe[p] = v.e;
                }
            }
            self.fdbl = 0;
        }
    }
    fn empty(&self, i: u32) -> bool {
        self.fvalid >> self.phys(i) & 1 == 0
    }
    fn st(&self, i: u32) -> F80 {
        self.f_phys(self.phys(i))
    }
    fn set_st(&mut self, i: u32, v: F80) {
        let p = self.phys(i);
        self.f_set_phys(p, v);
    }
    fn pop(&mut self) {
        let p = self.phys(0);
        self.fvalid &= !(1 << p);
        self.ftop = (self.ftop + 1) & 7;
    }
    fn push_raw(&mut self, v: F80) {
        self.ftop = (self.ftop + 7) & 7;
        self.set_st(0, v);
    }
    pub fn fsw_full(&self) -> u32 {
        (self.fsw & !0x3800) | self.ftop << 11
    }
    fn set_fsw_full(&mut self, v: u32) {
        self.ftop = v >> 11 & 7;
        self.fsw = v & 0xC7FF & !(SW_ES | SW_B);
        self.f_summary();
    }
    fn f_summary(&mut self) {
        if self.fsw & !self.fcw & 0x3F != 0 {
            self.fsw |= SW_ES | SW_B;
        } else {
            self.fsw &= !(SW_ES | SW_B);
        }
    }
    pub fn set_fcw(&mut self, v: u32) {
        self.fcw = v & 0x1F7F | 0x40;
        self.f_summary();
    }
    /// Range les drapeaux d'une opération ; vrai si le résultat peut être écrit (pas d'exception non
    /// masquée détectée avant le calcul).
    fn commit(&mut self, env: &Env) -> bool {
        // Exception non masquée avant le calcul : rien de ce qui suit (PE, C1) n'est annoncé.
        let pre = env.flags & !self.fcw & (IE | DE | ZE) != 0;
        let (fl, up) = if pre { (env.flags & 7, false) } else { (env.flags & 0x3F, env.up) };
        self.fsw = self.fsw & !C1 | fl | if up { C1 } else { 0 };
        self.f_summary();
        env.flags & !self.fcw & (IE | DE | ZE) == 0
    }
    /// Pile vide (`over` faux) ou pleine ; vrai si la réponse masquée s'applique.
    fn stack_fault(&mut self, over: bool) -> bool {
        self.fsw = self.fsw & !C1 | SW_SF | IE | if over { C1 } else { 0 };
        self.f_summary();
        self.fcw & IE != 0
    }
    fn env(&self) -> Env {
        Env::from_cw(self.fcw)
    }
    fn f_push(&mut self, v: F80) {
        if !self.empty(7) {
            if self.stack_fault(true) {
                self.push_raw(INDEF);
            }
            return;
        }
        self.fsw &= !C1;
        self.push_raw(v);
    }
    fn set_cc(&mut self, c: Cmp) {
        self.fsw = self.fsw & !(C0 | C2 | C3)
            | match c {
                Cmp::Greater => 0,
                Cmp::Less => C0,
                Cmp::Equal => C3,
                Cmp::Unordered => C0 | C2 | C3,
            };
    }

    /// Opérande entier ou réel en mémoire d'une opération D8/DA/DC/DE : (valeur, dénormal).
    fn f_mem(&mut self, op: u16, ea: u32) -> R<(F80, bool)> {
        Ok(match op {
            0xD8 => {
                let b = self.rd32(ea)?;
                raw32(b)
            }
            0xDC => {
                let b = self.rd64(ea)?;
                raw64(b)
            }
            0xDA => (F80::from_i64(self.rd32(ea)? as i32 as i64), false),
            _ => (F80::from_i64(self.rd16(ea)? as u16 as i16 as i64), false),
        })
    }
}

/// Réel court tel quel (SNaN gardé), et s'il est dénormal.
pub fn raw32(b: u32) -> (F80, bool) {
    let mut e = Env::exact();
    let mut v = F80::from_f32_raw(b, &mut e);
    if e.flags & IE != 0 {
        v.m &= !(1 << 62);
    }
    (v, e.flags & DE != 0)
}
fn raw64(b: u64) -> (F80, bool) {
    let mut e = Env::exact();
    let mut v = F80::from_f64_raw(b, &mut e);
    if e.flags & IE != 0 {
        v.m &= !(1 << 62);
    }
    (v, e.flags & DE != 0)
}

/// Opération `k` (champ reg) : 0 ADD, 1 MUL, 4 SUB, 5 SUBR, 6 DIV, 7 DIVR, entre `a` et `b`.
fn arith(k: usize, a: F80, b: F80, env: &mut Env) -> F80 {
    match k {
        0 => add(a, b, env),
        1 => mul(a, b, env),
        4 => sub(a, b, env),
        5 => sub(b, a, env),
        6 => div(a, b, env),
        _ => div(b, a, env),
    }
}

/// Exécute une instruction x87 (`ea` : adresse de son opérande en mémoire).
pub fn exec(c: &mut Cpu, i: &Insn, ea: u32) -> R<()> {
    if c.fsw & SW_ES != 0 && !no_wait(i) {
        return Err(Stop::Fault(EXC_MF));
    }
    if i.is_mem() {
        mem_op(c, i, ea)
    } else {
        reg_op(c, i)
    }
}

/// Résultat rangé dans ST(i) ; `pop` ensuite.
fn finish(c: &mut Cpu, dst: u32, v: F80, env: &Env, pop: bool) {
    if c.commit(env) {
        c.set_st(dst, v);
        if pop {
            c.pop();
        }
    }
}

fn mem_op(c: &mut Cpu, i: &Insn, ea: u32) -> R<()> {
    let k = i.reg();
    match i.op {
        0xD8 | 0xDA | 0xDC | 0xDE => {
            let (v, den) = c.f_mem(i.op, ea)?;
            if c.empty(0) {
                if k == 2 || k == 3 {
                    let ok = c.stack_fault(false);
                    c.set_cc(Cmp::Unordered);
                    if k == 3 && ok {
                        c.pop();
                    }
                } else if c.stack_fault(false) {
                    c.set_st(0, INDEF);
                }
                return Ok(());
            }
            let a = c.st(0);
            let mut env = c.env();
            if k == 2 || k == 3 {
                let r = compare(a, v, false, &mut env);
                if den && r != Cmp::Unordered {
                    env.flags |= DE;
                }
                let ok = c.commit(&env);
                c.set_cc(r);
                if k == 3 && ok {
                    c.pop();
                }
            } else {
                let r = arith(k, a, v, &mut env);
                if den && env.flags & (IE | ZE) == 0 && !a.is_nan() {
                    env.flags |= DE;
                }
                finish(c, 0, r, &env, false);
            }
        }
        0xD9 => match k {
            0 => {
                let b = c.rd32(ea)?;
                let mut env = c.env();
                let v = F80::from_f32_raw(b, &mut env);
                load(c, v, env);
            }
            2 | 3 => {
                let Some((v, env)) = store_val(c, |v, e| to_f32(v, e) as u64, 0xFFC0_0000) else { return Ok(()) };
                c.wr32(ea, v as u32)?;
                stored(c, env, k == 3);
            }
            4 => load_env(c, ea, i.o16)?,
            5 => {
                let v = c.rd16(ea)?;
                c.set_fcw(v);
            }
            6 => {
                store_env(c, ea, i.o16)?;
                c.fcw |= 0x3F;
                c.f_summary();
            }
            _ => c.wr16(ea, c.fcw)?,
        },
        0xDB => match k {
            0 => {
                let v = c.rd32(ea)? as i32;
                c.f_push(F80::from_i64(v as i64));
            }
            2 | 3 => {
                let Some((v, env)) = store_val(c, |v, e| to_int(v, 32, e) as u64, 0x8000_0000) else { return Ok(()) };
                c.wr32(ea, v as u32)?;
                stored(c, env, k == 3);
            }
            5 => {
                let m = c.rd64(ea)?;
                let e = c.rd16(ea.wrapping_add(8))? as u16;
                c.f_push(F80 { m, e });
            }
            _ => {
                if c.empty(0) {
                    if c.stack_fault(false) {
                        put80(c, ea, INDEF)?;
                        c.pop();
                    }
                    return Ok(());
                }
                let v = c.st(0);
                put80(c, ea, v)?;
                c.fsw &= !C1;
                c.pop();
            }
        },
        0xDD => match k {
            0 => {
                let b = c.rd64(ea)?;
                let mut env = c.env();
                let v = F80::from_f64_raw(b, &mut env);
                load(c, v, env);
            }
            2 | 3 => {
                let Some((v, env)) = store_val(c, |v, e| to_f64(v, e), 0xFFF8_0000_0000_0000) else { return Ok(()) };
                c.wr64(ea, v)?;
                stored(c, env, k == 3);
            }
            4 => {
                let n = if i.o16 { 14 } else { 28 };
                let mut regs = [ZERO; 8];
                for (j, r) in regs.iter_mut().enumerate() {
                    let a = ea.wrapping_add(n + 10 * j as u32);
                    *r = F80 { m: c.rd64(a)?, e: c.rd16(a.wrapping_add(8))? as u16 };
                }
                load_env(c, ea, i.o16)?;
                c.fdbl = 0;
                for (j, r) in regs.iter().enumerate() {
                    let p = c.phys(j as u32);
                    c.fm[p] = r.m;
                    c.fe[p] = r.e;
                }
            }
            6 => {
                let n = if i.o16 { 14 } else { 28 };
                c.pre_write(ea, n + 80)?;
                store_env(c, ea, i.o16)?;
                for j in 0..8 {
                    let v = c.st(j);
                    put80(c, ea.wrapping_add(n + 10 * j), v)?;
                }
                init(c);
            }
            _ => c.wr16(ea, c.fsw_full())?,
        },
        _ => match k {
            0 => {
                let v = c.rd16(ea)? as u16 as i16;
                c.f_push(F80::from_i64(v as i64));
            }
            2 | 3 => {
                let Some((v, env)) = store_val(c, |v, e| to_int(v, 16, e) as u64, 0x8000) else { return Ok(()) };
                c.wr16(ea, v as u32)?;
                stored(c, env, k == 3);
            }
            4 => {
                let mut n: u64 = 0;
                let d = c.rd_bytes(ea, 10)?;
                for &b in d[..9].iter().rev() {
                    n = n * 100 + (b >> 4) as u64 * 10 + (b & 15) as u64;
                }
                let v = F80::from_i64(n as i64);
                c.f_push(if d[9] & 0x80 != 0 { v.neg() } else { v });
            }
            5 => {
                let v = c.rd64(ea)? as i64;
                c.f_push(F80::from_i64(v));
            }
            6 => {
                if c.empty(0) {
                    if c.stack_fault(false) {
                        c.wr_bytes(ea, &[0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF])?;
                        c.pop();
                    }
                    return Ok(());
                }
                let v = c.st(0);
                let mut env = c.env();
                let n = to_int(v, 64, &mut env);
                let mut d = [0u8; 10];
                let mag = n.unsigned_abs();
                if env.flags & IE != 0 || mag > 999_999_999_999_999_999 {
                    env.flags = IE;
                    env.up = false;
                    d = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];
                } else {
                    let mut m = mag;
                    for b in d[..9].iter_mut() {
                        let t = m % 100;
                        *b = ((t / 10) << 4 | t % 10) as u8;
                        m /= 100;
                    }
                    d[9] = if v.sign() { 0x80 } else { 0 };
                }
                if env.flags & !c.fcw & IE != 0 {
                    c.commit(&env);
                    return Ok(());
                }
                c.wr_bytes(ea, &d)?;
                c.commit(&env);
                c.pop();
            }
            _ => {
                let Some((v, env)) = store_val(c, |v, e| to_int(v, 64, e) as u64, 1 << 63) else { return Ok(()) };
                c.wr64(ea, v)?;
                stored(c, env, true);
            }
        },
    }
    Ok(())
}

fn put80(c: &mut Cpu, ea: u32, v: F80) -> R<()> {
    c.pre_write(ea, 10)?;
    c.wr64(ea, v.m)?;
    c.wr16(ea.wrapping_add(8), v.e as u32)
}

fn load(c: &mut Cpu, v: F80, env: Env) {
    if !c.empty(7) {
        if c.stack_fault(true) {
            c.push_raw(INDEF);
        }
        return;
    }
    // Un dénormal non masqué est signalé, mais chargé.
    if c.commit(&env) || env.flags & !c.fcw & (IE | ZE) == 0 {
        c.push_raw(v);
    }
}

/// Valeur convertie de ST(0) ; None : rien à écrire (exception non masquée).
fn store_val(c: &mut Cpu, f: impl Fn(F80, &mut Env) -> u64, indef: u64) -> Option<(u64, Option<Env>)> {
    if c.empty(0) {
        return if c.stack_fault(false) { Some((indef, None)) } else { None };
    }
    let v = c.st(0);
    let mut env = c.env();
    let r = f(v, &mut env);
    // Débordement vers le bas non masqué : signalé même exact.
    if env.flags & !c.fcw & (IE | OE | UE) != 0 {
        // Rien n'est écrit : ni PE ni C1.
        env.flags &= !PE;
        env.up = false;
        c.commit(&env);
        return None;
    }
    Some((r, Some(env)))
}

fn stored(c: &mut Cpu, env: Option<Env>, pop: bool) {
    if let Some(e) = env {
        c.commit(&e);
    }
    if pop {
        c.pop();
    }
}

pub fn init(c: &mut Cpu) {
    c.f_materialize();
    c.fcw = 0x37F;
    c.fsw = 0;
    c.ftop = 0;
    c.fvalid = 0;
}

fn tag(c: &Cpu, p: usize) -> u32 {
    if c.fvalid >> p & 1 == 0 {
        return 3;
    }
    match c.f_phys(p).class() {
        Class::Zero => 1,
        Class::Normal => 0,
        _ => 2,
    }
}

fn store_env(c: &mut Cpu, ea: u32, o16: bool) -> R<()> {
    let tw = (0..8).fold(0, |t, p| t | tag(c, p) << (2 * p));
    let w = [c.fcw, c.fsw_full(), tw];
    if o16 {
        c.pre_write(ea, 14)?;
        for (j, v) in w.iter().enumerate() {
            c.wr16(ea.wrapping_add(2 * j as u32), *v)?;
        }
        for j in 3..7 {
            c.wr16(ea.wrapping_add(2 * j), 0)?;
        }
    } else {
        c.pre_write(ea, 28)?;
        for (j, v) in w.iter().enumerate() {
            c.wr32(ea.wrapping_add(4 * j as u32), v | 0xFFFF_0000)?;
        }
        for j in 3..7 {
            c.wr32(ea.wrapping_add(4 * j), if j == 6 { 0xFFFF_0000 } else { 0 })?;
        }
    }
    Ok(())
}

fn load_env(c: &mut Cpu, ea: u32, o16: bool) -> R<()> {
    let s = if o16 { 2 } else { 4 };
    let (cw, sw, tw) = (c.rd16(ea)?, c.rd16(ea.wrapping_add(s))?, c.rd16(ea.wrapping_add(2 * s))?);
    c.f_materialize();
    c.fcw = cw & 0x1F7F | 0x40;
    c.set_fsw_full(sw);
    c.fvalid = (0..8).fold(0, |v, p| v | ((tw >> (2 * p) & 3 != 3) as u32) << p);
    Ok(())
}

/// Opération ST(dst) = ST(dst) op ST(src).
fn binary(c: &mut Cpu, k: usize, dst: u32, src: u32, pop: bool) {
    if c.empty(dst) || c.empty(src) {
        if c.stack_fault(false) {
            c.set_st(dst, INDEF);
            if pop {
                c.pop();
            }
        }
        return;
    }
    let mut env = c.env();
    let (a, b) = (c.st(dst), c.st(src));
    let r = arith(k, a, b, &mut env);
    finish(c, dst, r, &env, pop);
}

fn fcom(c: &mut Cpu, i: u32, quiet: bool, pops: u32) {
    if c.empty(0) || c.empty(i) {
        let ok = c.stack_fault(false);
        c.set_cc(Cmp::Unordered);
        if ok {
            for _ in 0..pops {
                c.pop();
            }
        }
        return;
    }
    let mut env = c.env();
    let r = compare(c.st(0), c.st(i), quiet, &mut env);
    let ok = c.commit(&env);
    c.set_cc(r);
    if ok {
        for _ in 0..pops {
            c.pop();
        }
    }
}

fn fcomi(c: &mut Cpu, i: u32, quiet: bool, pop: bool) {
    let mut ok;
    let r;
    if c.empty(0) || c.empty(i) {
        ok = c.stack_fault(false);
        r = Cmp::Unordered;
    } else {
        let mut env = c.env();
        r = compare(c.st(0), c.st(i), quiet, &mut env);
        // C1 reste en place (sauf pile vide).
        let c1 = c.fsw & C1;
        ok = c.commit(&env);
        c.fsw |= c1;
    }
    if !ok && r != Cmp::Unordered {
        ok = false;
    }
    c.set_arith(match r {
        Cmp::Greater => 0,
        Cmp::Less => CF,
        Cmp::Equal => ZF,
        Cmp::Unordered => ZF | PF | CF,
    });
    let _ = OF;
    if ok && pop {
        c.pop();
    }
}

fn reg_op(c: &mut Cpu, i: &Insn) -> R<()> {
    let (k, n) = (i.reg(), i.rm() as u32);
    match i.op {
        0xD8 => match k {
            2 => fcom(c, n, false, 0),
            3 => fcom(c, n, false, 1),
            _ => binary(c, k, 0, n, false),
        },
        // DC et DE : destination ST(i), soustraction et division inversées (E0 = FSUBR, E8 = FSUB).
        0xDC => match k {
            2 => fcom(c, n, false, 0),
            3 => fcom(c, n, false, 1),
            _ => binary(c, k ^ (k >> 2 & 1), n, 0, false),
        },
        0xDE => match k {
            2 => fcom(c, n, false, 1),
            3 => fcom(c, 1, false, 2),
            _ => binary(c, k ^ (k >> 2 & 1), n, 0, true),
        },
        0xD9 => return d9_reg(c, i),
        0xDA => {
            if i.modrm == 0xE9 {
                fcom(c, 1, true, 2);
            } else {
                fcmov(c, k, n, true);
            }
        }
        0xDB => match i.modrm {
            0xE0 | 0xE1 | 0xE4 => {}
            0xE2 => c.fsw &= !(0x80FF),
            0xE3 => init(c),
            _ if k == 5 => fcomi(c, n, true, false),
            _ if k == 6 => fcomi(c, n, false, false),
            _ => fcmov(c, k, n, false),
        },
        0xDD => match k {
            0 => {
                let p = c.phys(n);
                c.fvalid &= !(1 << p);
                c.fsw &= !C1;
            }
            1 => fxch(c, n),
            2 | 3 => fst_reg(c, n, k == 3),
            4 => fcom(c, n, true, 0),
            _ => fcom(c, n, true, 1),
        },
        _ => match k {
            0 => {
                let p = c.phys(n);
                c.fvalid &= !(1 << p);
                c.fsw &= !C1;
                c.pop();
            }
            1 => fxch(c, n),
            2 | 3 => fst_reg(c, n, true),
            4 => c.r[EAX] = c.r[EAX] & 0xFFFF_0000 | c.fsw_full(),
            5 => fcomi(c, n, true, true),
            _ => fcomi(c, n, false, true),
        },
    }
    Ok(())
}

fn fst_reg(c: &mut Cpu, n: u32, pop: bool) {
    if c.empty(0) {
        if c.stack_fault(false) {
            c.set_st(n, INDEF);
            if pop {
                c.pop();
            }
        }
        return;
    }
    let v = c.st(0);
    c.fsw &= !C1;
    c.set_st(n, v);
    if pop {
        c.pop();
    }
}

fn fxch(c: &mut Cpu, n: u32) {
    if c.empty(0) || c.empty(n) {
        if !c.stack_fault(false) {
            return;
        }
        for j in [0, n] {
            if c.empty(j) {
                c.set_st(j, INDEF);
            }
        }
    } else {
        c.fsw &= !C1;
    }
    let (a, b) = (c.st(0), c.st(n));
    c.set_st(0, b);
    c.set_st(n, a);
}

fn fcmov(c: &mut Cpu, k: usize, n: u32, want: bool) {
    let f = c.arith();
    let t = match k {
        0 => f & CF != 0,
        1 => f & ZF != 0,
        2 => f & (CF | ZF) != 0,
        _ => f & PF != 0,
    };
    if c.empty(0) || c.empty(n) {
        if c.stack_fault(false) {
            c.set_st(0, INDEF);
        }
        return;
    }
    if t == want {
        let v = c.st(n);
        c.set_st(0, v);
    }
}

fn constant(c: &mut Cpu, m: u64, e: u16, m_down: u64, m_up: u64) {
    let m = match c.fcw >> 10 & 3 {
        0 => m,
        2 => m_up,
        _ => m_down,
    };
    c.f_push(F80 { m, e });
}

fn unary(c: &mut Cpu, f: impl Fn(F80, &mut Env) -> F80) {
    if c.empty(0) {
        if c.stack_fault(false) {
            c.set_st(0, INDEF);
        }
        return;
    }
    let mut env = c.env();
    let r = f(c.st(0), &mut env);
    finish(c, 0, r, &env, false);
}

/// Opération à deux opérandes qui range dans ST(1) et dépile (FYL2X, FPATAN, FYL2XP1).
fn binary_pop(c: &mut Cpu, f: impl Fn(F80, F80, &mut Env) -> F80) {
    if c.empty(0) || c.empty(1) {
        if c.stack_fault(false) {
            c.set_st(1, INDEF);
            c.pop();
        }
        return;
    }
    let mut env = c.env();
    let r = f(c.st(0), c.st(1), &mut env);
    finish(c, 1, r, &env, true);
}

/// Pile pleine ou vide pour les opérations qui empilent un second résultat.
fn push2_fault(c: &mut Cpu) -> bool {
    let (under, over) = (c.empty(0), !c.empty(7));
    if !under && !over {
        return false;
    }
    if c.stack_fault(over && !under) {
        c.set_st(0, INDEF);
        c.push_raw(INDEF);
    }
    true
}

fn d9_reg(c: &mut Cpu, i: &Insn) -> R<()> {
    let n = i.rm() as u32;
    match i.modrm {
        0xC0..=0xC7 => {
            if c.empty(n) {
                if c.stack_fault(false) {
                    if !c.empty(7) {
                        // Déborde aussi : même réponse.
                    }
                    c.push_raw(INDEF);
                }
                return Ok(());
            }
            let v = c.st(n);
            c.f_push(v);
        }
        0xC8..=0xCF => fxch(c, n),
        0xD0 => {}
        0xD8..=0xDF => {
            // FSTP1 (non documentée) : une pile vide n'est pas signalée.
            let v = c.st(0);
            if !c.empty(0) {
                c.set_st(n, v);
            }
            c.fsw &= !C1;
            c.pop();
        }
        0xE0 | 0xE1 => {
            if c.empty(0) {
                if c.stack_fault(false) {
                    c.set_st(0, INDEF);
                }
            } else {
                c.fsw &= !C1;
                let v = c.st(0);
                c.set_st(0, if i.modrm == 0xE0 { v.neg() } else { v.abs() });
            }
        }
        0xE4 => {
            if c.empty(0) {
                c.stack_fault(false);
                c.set_cc(Cmp::Unordered);
            } else {
                let mut env = c.env();
                let r = compare(c.st(0), ZERO, false, &mut env);
                c.commit(&env);
                c.set_cc(r);
            }
        }
        0xE5 => {
            let v = c.st(0);
            let mut s = if v.sign() { C1 } else { 0 };
            s |= if c.empty(0) {
                C3 | C0
            } else {
                match v.class() {
                    Class::Invalid => 0,
                    Class::QNan | Class::SNan => C0,
                    Class::Normal => C2,
                    Class::Inf => C2 | C0,
                    Class::Zero => C3,
                    Class::Denormal => C3 | C2,
                }
            };
            c.fsw = c.fsw & !(C0 | C1 | C2 | C3) | s;
        }
        0xE8 => c.f_push(ONE),
        0xE9 => constant(c, 0xD49A784BCD1B8AFE, 0x4000, 0xD49A784BCD1B8AFE, 0xD49A784BCD1B8AFF),
        0xEA => constant(c, 0xB8AA3B295C17F0BC, 0x3FFF, 0xB8AA3B295C17F0BB, 0xB8AA3B295C17F0BC),
        0xEB => constant(c, 0xC90FDAA22168C235, 0x4000, 0xC90FDAA22168C234, 0xC90FDAA22168C235),
        0xEC => constant(c, 0x9A209A84FBCFF799, 0x3FFD, 0x9A209A84FBCFF798, 0x9A209A84FBCFF799),
        0xED => constant(c, 0xB17217F7D1CF79AC, 0x3FFE, 0xB17217F7D1CF79AB, 0xB17217F7D1CF79AC),
        0xEE => c.f_push(ZERO),
        0xF0 => unary(c, trans::f2xm1),
        0xF1 => binary_pop(c, |x, y, e| trans::yl2x(x, y, e)),
        0xF2 => trig(c, 2),
        0xF3 => binary_pop(c, |x, y, e| trans::atan2(y, x, e)),
        0xF4 => {
            if push2_fault(c) {
                return Ok(());
            }
            let mut env = c.env();
            let (e, m) = xtract(c.st(0), &mut env);
            if c.commit(&env) {
                c.set_st(0, e);
                c.push_raw(m);
            }
        }
        0xF5 | 0xF8 => {
            c.fsw &= !C2;
            if c.empty(0) || c.empty(1) {
                if c.stack_fault(false) {
                    c.set_st(0, INDEF);
                }
                return Ok(());
            }
            let mut env = c.env();
            let (r, q, done) = prem(c.st(0), c.st(1), i.modrm == 0xF5, &mut env);
            env.up = false;
            let ok = c.commit(&env);
            c.fsw &= !C1;
            if ok && r.is_nan() {
                c.set_st(0, r);
            } else if ok {
                c.fsw &= !(C0 | C3);
                if done {
                    c.fsw |= if q & 4 != 0 { C0 } else { 0 } | if q & 2 != 0 { C3 } else { 0 } | if q & 1 != 0 { C1 } else { 0 };
                } else {
                    c.fsw |= C2;
                }
                c.set_st(0, r);
            }
        }
        0xF6 => {
            c.fsw &= !C1;
            c.ftop = (c.ftop + 7) & 7;
        }
        0xF7 => {
            c.fsw &= !C1;
            c.ftop = (c.ftop + 1) & 7;
        }
        0xF9 => binary_pop(c, |x, y, e| trans::yl2xp1(x, y, e)),
        0xFA => unary(c, sqrt),
        0xFB => trig(c, 3),
        0xFC => unary(c, rndint),
        0xFD => {
            if c.empty(0) || c.empty(1) {
                if c.stack_fault(false) {
                    c.set_st(0, INDEF);
                }
                return Ok(());
            }
            let mut env = c.env();
            let r = scale(c.st(0), c.st(1), &mut env);
            finish(c, 0, r, &env, false);
        }
        0xFE => trig(c, 0),
        _ => trig(c, 1),
    }
    Ok(())
}

/// 0 FSIN, 1 FCOS, 2 FPTAN, 3 FSINCOS.
fn trig(c: &mut Cpu, k: u32) {
    use trans::Trig;
    c.fsw &= !C2;
    if k >= 2 {
        if push2_fault(c) {
            return;
        }
    } else if c.empty(0) {
        if c.stack_fault(false) {
            c.set_st(0, INDEF);
        }
        return;
    }
    let a = c.st(0);
    let mut env = c.env();
    let r = match k {
        0 | 3 => trans::sin(a, &mut env),
        1 => trans::cos(a, &mut env),
        _ => trans::tan(a, &mut env),
    };
    let Trig::Value(v) = r else {
        c.fsw = c.fsw & !C1 | C2;
        return;
    };
    let second = match k {
        3 => {
            let mut e2 = c.env();
            let r = match trans::cos(a, &mut e2) {
                Trig::Value(v) => v,
                Trig::Range => unreachable!(),
            };
            env.flags |= e2.flags;
            env.up = e2.up;
            Some(r)
        }
        // NaN : FPTAN empile le NaN, sinon 1.
        2 => Some(if v.is_nan() { v } else { ONE }),
        _ => None,
    };
    if c.commit(&env) {
        c.set_st(0, v);
        if let Some(s) = second {
            c.push_raw(s);
        }
    }
}
