//! NEC V20 / V30 / V33 (mode natif) : jeu du 8086, ajouts du 80186 et instructions NEC (bits, champs de bits, BCD en
//! chaîne, REPC / REPNC). Le mode 8080 n'y est pas ; durées approchées.
use super::sem::{Host, Interp, Isa, Sem, State};

pub const AX: usize = 0;
pub const CX: usize = 1;
pub const DX: usize = 2;
pub const BX: usize = 3;
pub const SP: usize = 4;
pub const BP: usize = 5;
pub const SI: usize = 6;
pub const DI: usize = 7;
pub const ES: usize = 8;
pub const CS: usize = 9;
pub const SS: usize = 10;
pub const DS: usize = 11;
pub const CF: usize = 12;
pub const PF: usize = 13;
pub const AF: usize = 14;
pub const ZF: usize = 15;
pub const SF: usize = 16;
pub const TF: usize = 17;
pub const IF: usize = 18;
pub const DF: usize = 19;
pub const OF: usize = 20;
/// Passages d'une instruction BCD en chaîne : compteur, retenue, zéro.
const LOOP: usize = 22;
/// Adresse d'un port : bit 31.
pub const PORT: u32 = 0x8000_0000;
const FLAGS: [(usize, u32); 9] = [(CF, 0), (PF, 2), (AF, 4), (ZF, 6), (SF, 7), (TF, 8), (IF, 9), (DF, 10), (OF, 11)];

pub struct V30;

/// Opérandes d'une instruction à octet ModRM.
#[derive(Clone, Copy)]
enum Rm<V> {
    Reg(usize),
    /// Segment (base déjà décalée) et décalage.
    Mem(V, V),
}

struct Cpu<'a, S: Sem> {
    s: &'a mut S,
    pc: u32,
    start: u32,
    /// Segment forcé par un préfixe.
    seg: Option<usize>,
    /// Répétition : 0 aucune, 0xF2, 0xF3, 0x64, 0x65.
    rep: u8,
}

impl<S: Sem> Cpu<'_, S> {
    fn fetch(&mut self) -> u32 {
        let v = self.s.code(self.pc) as u32;
        self.pc = (self.pc + 1) & 0xFFFF;
        v
    }
    fn fetch16(&mut self) -> u32 {
        let l = self.fetch();
        l | self.fetch() << 8
    }
    fn imm(&mut self, w: u32) -> S::V {
        let v = if w == 16 { self.fetch16() } else { self.fetch() };
        self.s.k(v)
    }
    fn segv(&mut self, r: usize) -> S::V {
        let v = self.s.get(r);
        self.s.shlk(v, 4)
    }
    fn data_seg(&mut self, def: usize) -> S::V {
        let r = self.seg.unwrap_or(def);
        self.segv(r)
    }
    fn lin(&mut self, seg: S::V, off: S::V) -> S::V {
        let a = self.s.add(seg, off);
        self.s.andk(a, 0xF_FFFF)
    }
    fn rd(&mut self, seg: S::V, off: S::V, w: u32) -> S::V {
        let a = self.lin(seg, off);
        let l = self.s.read8(a);
        if w == 8 {
            return l;
        }
        let o = self.s.addk(off, 1);
        let o = self.s.andk(o, 0xFFFF);
        let a = self.lin(seg, o);
        let h = self.s.read8(a);
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn wr(&mut self, seg: S::V, off: S::V, v: S::V, w: u32) {
        let a = self.lin(seg, off);
        let l = self.s.andk(v, 0xFF);
        self.s.write8(a, l);
        if w == 8 {
            return;
        }
        let o = self.s.addk(off, 1);
        let o = self.s.andk(o, 0xFFFF);
        let a = self.lin(seg, o);
        let h = self.s.shrk(v, 8);
        let h = self.s.andk(h, 0xFF);
        self.s.write8(a, h);
    }
    /// Registre 8 bits (AL CL DL BL AH CH DH BH) ou 16 bits.
    fn reg(&mut self, r: usize, w: u32) -> S::V {
        if w == 16 {
            return self.s.get(r);
        }
        let v = self.s.get(r & 3);
        let v = if r & 4 != 0 { self.s.shrk(v, 8) } else { v };
        self.s.andk(v, 0xFF)
    }
    fn set_reg(&mut self, r: usize, v: S::V, w: u32) {
        if w == 16 {
            let v = self.s.andk(v, 0xFFFF);
            return self.s.set(r, v);
        }
        let old = self.s.get(r & 3);
        let v = self.s.andk(v, 0xFF);
        let n = if r & 4 != 0 {
            let k = self.s.andk(old, 0xFF);
            let h = self.s.shlk(v, 8);
            self.s.or(k, h)
        } else {
            let k = self.s.andk(old, 0xFF00);
            self.s.or(k, v)
        };
        self.s.set(r & 3, n);
    }
    fn modrm(&mut self) -> (usize, Rm<S::V>) {
        let m = self.fetch();
        let reg = (m >> 3 & 7) as usize;
        let rm = m & 7;
        if m >> 6 == 3 {
            return (reg, Rm::Reg(rm as usize));
        }
        self.s.cycles(4);
        let mut def = DS;
        let mut off = match rm {
            6 if m >> 6 == 0 => {
                let d = self.fetch16();
                let o = self.s.k(d);
                let seg = self.data_seg(DS);
                return (reg, Rm::Mem(seg, o));
            }
            0 | 1 => {
                let (a, b) = (self.s.get(BX), self.s.get(if rm == 0 { SI } else { DI }));
                self.s.add(a, b)
            }
            2 | 3 => {
                def = SS;
                let (a, b) = (self.s.get(BP), self.s.get(if rm == 2 { SI } else { DI }));
                self.s.add(a, b)
            }
            4 => self.s.get(SI),
            5 => self.s.get(DI),
            6 => {
                def = SS;
                self.s.get(BP)
            }
            _ => self.s.get(BX),
        };
        match m >> 6 {
            1 => {
                let d = self.fetch() as u8 as i8 as u32;
                off = self.s.addk(off, d);
            }
            2 => {
                let d = self.fetch16();
                off = self.s.addk(off, d);
            }
            _ => {}
        }
        let off = self.s.andk(off, 0xFFFF);
        let seg = self.data_seg(def);
        (reg, Rm::Mem(seg, off))
    }
    fn get_rm(&mut self, rm: Rm<S::V>, w: u32) -> S::V {
        match rm {
            Rm::Reg(r) => self.reg(r, w),
            Rm::Mem(s, o) => self.rd(s, o, w),
        }
    }
    fn set_rm(&mut self, rm: Rm<S::V>, v: S::V, w: u32) {
        match rm {
            Rm::Reg(r) => self.set_reg(r, v, w),
            Rm::Mem(s, o) => self.wr(s, o, v, w),
        }
    }
    fn push(&mut self, v: S::V) {
        let sp = self.s.get(SP);
        let sp = self.s.addk(sp, 0xFFFE);
        let sp = self.s.andk(sp, 0xFFFF);
        self.s.set(SP, sp);
        let ss = self.segv(SS);
        self.wr(ss, sp, v, 16);
    }
    fn pop(&mut self) -> S::V {
        let sp = self.s.get(SP);
        let ss = self.segv(SS);
        let v = self.rd(ss, sp, 16);
        let n = self.s.addk(sp, 2);
        let n = self.s.andk(n, 0xFFFF);
        self.s.set(SP, n);
        v
    }
    fn flag(&mut self, r: usize, v: u32) {
        let k = self.s.k(v);
        self.s.set(r, k);
    }
    fn pack(&mut self) -> S::V {
        let mut v = self.s.k(0xF002);
        for (r, b) in FLAGS {
            let f = self.s.get(r);
            let f = self.s.shlk(f, b);
            v = self.s.or(v, f);
        }
        v
    }
    fn unpack(&mut self, v: S::V, word: bool) {
        for (r, b) in FLAGS {
            if word || b < 8 {
                let f = self.s.bit(v, b);
                self.s.set(r, f);
            }
        }
    }
    fn mask(w: u32) -> u32 {
        (1u32 << w) - 1
    }
    fn szp(&mut self, v: S::V, w: u32) {
        let s = self.s.bit(v, w - 1);
        self.s.set(SF, s);
        let z = self.s.eqk(v, 0);
        self.s.set(ZF, z);
        let l = self.s.andk(v, 0xFF);
        let n = self.s.popcnt(l);
        let odd = self.s.andk(n, 1);
        let p = self.s.not01(odd);
        self.s.set(PF, p);
    }
    fn logic(&mut self, v: S::V, w: u32) {
        self.szp(v, w);
        self.flag(CF, 0);
        self.flag(OF, 0);
        self.flag(AF, 0);
    }
    fn add(&mut self, a: S::V, b: S::V, c: Option<S::V>, w: u32) -> S::V {
        let mut t = self.s.add(a, b);
        if let Some(c) = c {
            t = self.s.add(t, c);
        }
        let co = self.s.bit(t, w);
        self.s.set(CF, co);
        let x = self.s.xor(a, t);
        let y = self.s.xor(b, t);
        let o = self.s.and(x, y);
        let o = self.s.bit(o, w - 1);
        self.s.set(OF, o);
        let h = self.s.xor(x, b);
        let h = self.s.bit(h, 4);
        self.s.set(AF, h);
        let r = self.s.andk(t, Self::mask(w));
        self.szp(r, w);
        r
    }
    fn sub(&mut self, a: S::V, b: S::V, c: Option<S::V>, w: u32) -> S::V {
        let mut t = self.s.sub(a, b);
        if let Some(c) = c {
            t = self.s.sub(t, c);
        }
        let co = self.s.bit(t, w);
        self.s.set(CF, co);
        let x = self.s.xor(a, b);
        let y = self.s.xor(a, t);
        let o = self.s.and(x, y);
        let o = self.s.bit(o, w - 1);
        self.s.set(OF, o);
        let h = self.s.xor(x, t);
        let h = self.s.bit(h, 4);
        self.s.set(AF, h);
        let r = self.s.andk(t, Self::mask(w));
        self.szp(r, w);
        r
    }
    /// ADD OR ADC SBB AND SUB XOR CMP ; None : pas d'écriture.
    fn alu(&mut self, op: u32, a: S::V, b: S::V, w: u32) -> Option<S::V> {
        let c = self.s.get(CF);
        Some(match op {
            0 => self.add(a, b, None, w),
            1 => {
                let r = self.s.or(a, b);
                self.logic(r, w);
                r
            }
            2 => self.add(a, b, Some(c), w),
            3 => self.sub(a, b, Some(c), w),
            4 => {
                let r = self.s.and(a, b);
                self.logic(r, w);
                r
            }
            5 => self.sub(a, b, None, w),
            6 => {
                let r = self.s.xor(a, b);
                self.logic(r, w);
                r
            }
            _ => {
                self.sub(a, b, None, w);
                return None;
            }
        })
    }
    /// INC (vrai) ou DEC : C gardé.
    fn incdec(&mut self, v: S::V, inc: bool, w: u32) -> S::V {
        let c = self.s.get(CF);
        let one = self.s.k(1);
        let r = if inc { self.add(v, one, None, w) } else { self.sub(v, one, None, w) };
        self.s.set(CF, c);
        r
    }
    fn cond(&mut self, c: u32) -> S::V {
        let f = match c >> 1 {
            0 => self.s.get(OF),
            1 => self.s.get(CF),
            2 => self.s.get(ZF),
            3 => {
                let (a, b) = (self.s.get(CF), self.s.get(ZF));
                self.s.or(a, b)
            }
            4 => self.s.get(SF),
            5 => self.s.get(PF),
            6 => {
                let (a, b) = (self.s.get(SF), self.s.get(OF));
                self.s.xor(a, b)
            }
            _ => {
                let (a, b) = (self.s.get(SF), self.s.get(OF));
                let t = self.s.xor(a, b);
                let z = self.s.get(ZF);
                self.s.or(t, z)
            }
        };
        if c & 1 != 0 {
            self.s.not01(f)
        } else {
            f
        }
    }
    fn jump_far(&mut self, cs: S::V, ip: S::V) -> bool {
        self.s.set(CS, cs);
        self.s.jump(ip);
        false
    }
    fn interrupt(&mut self, n: u32) -> bool {
        let f = self.pack();
        self.push(f);
        self.flag(IF, 0);
        self.flag(TF, 0);
        let cs = self.s.get(CS);
        self.push(cs);
        let pc = self.pc;
        let ip = self.s.k(pc);
        self.push(ip);
        let zero = self.s.k(0);
        let a = self.s.k(n * 4);
        let ip = self.rd(zero, a, 16);
        let a = self.s.k(n * 4 + 2);
        let cs = self.rd(zero, a, 16);
        self.s.cycles(30);
        self.jump_far(cs, ip)
    }
    /// Interruption conditionnelle : l'instruction suivante si `c` est nul. Termine le bloc.
    fn trap_if(&mut self, c: S::V, n: u32) -> bool {
        let next = self.pc;
        let nc = self.s.not01(c);
        let t = self.s.k(next);
        self.s.branch(nc, 0, t);
        self.interrupt(n)
    }
    /// Décalages et rotations (op 0 à 7), nombre quelconque : routine concrète.
    fn shift(&mut self, op: u32, v: S::V, n: S::V, w: u32) -> S::V {
        self.s.call(op | if w == 16 { 8 } else { 0 }, v, n)
    }

    fn string(&mut self, op: u32) -> bool {
        let w = if op & 1 != 0 { 16 } else { 8 };
        let next = self.pc;
        self.s.cycles(4);
        if self.rep != 0 {
            let cx = self.s.get(CX);
            let z = self.s.eqk(cx, 0);
            let t = self.s.k(next);
            self.s.branch(z, 0, t);
            let n = self.s.addk(cx, 0xFFFF);
            let n = self.s.andk(n, 0xFFFF);
            self.s.set(CX, n);
        }
        let (si, di) = (self.s.get(SI), self.s.get(DI));
        let d = self.s.get(DF);
        let (p, m) = (self.s.k(w / 8), self.s.k((w / 8).wrapping_neg()));
        let step = self.s.select(d, m, p);
        let adv = |c: &mut Self, r: usize, v: S::V| {
            let t = c.s.add(v, step);
            let t = c.s.andk(t, 0xFFFF);
            c.s.set(r, t);
        };
        let es = self.segv(ES);
        match op & !1 {
            0xA4 => {
                let ds = self.data_seg(DS);
                let v = self.rd(ds, si, w);
                self.wr(es, di, v, w);
                adv(self, SI, si);
                adv(self, DI, di);
            }
            0xA6 => {
                let ds = self.data_seg(DS);
                let a = self.rd(ds, si, w);
                let b = self.rd(es, di, w);
                self.sub(a, b, None, w);
                adv(self, SI, si);
                adv(self, DI, di);
            }
            0xAA => {
                let v = self.reg(AX, w);
                self.wr(es, di, v, w);
                adv(self, DI, di);
            }
            0xAC => {
                let ds = self.data_seg(DS);
                let v = self.rd(ds, si, w);
                self.set_reg(AX, v, w);
                adv(self, SI, si);
            }
            0xAE => {
                let a = self.reg(AX, w);
                let b = self.rd(es, di, w);
                self.sub(a, b, None, w);
                adv(self, DI, di);
            }
            0x6C => {
                let dx = self.s.get(DX);
                let v = self.port_in(dx, w);
                self.wr(es, di, v, w);
                adv(self, DI, di);
            }
            _ => {
                let ds = self.data_seg(DS);
                let v = self.rd(ds, si, w);
                let dx = self.s.get(DX);
                self.port_out(dx, v, w);
                adv(self, SI, si);
            }
        }
        if self.rep != 0 {
            let cx = self.s.get(CX);
            let mut more = self.s.nek(cx, 0);
            let compare = matches!(op & !1, 0xA6 | 0xAE);
            let io = matches!(op & !1, 0x6C | 0x6E);
            let cond = match self.rep {
                0xF3 if compare => Some((ZF, true)),
                0xF2 if compare => Some((ZF, false)),
                0x65 if !io => Some((CF, true)),
                0x64 if !io => Some((CF, false)),
                _ => None,
            };
            // REPC / REPNC ne regardent la retenue que pour les comparaisons.
            if let (Some((r, want)), true) = (cond, compare) {
                let f = self.s.get(r);
                let f = if want { f } else { self.s.not01(f) };
                more = self.s.and(more, f);
            }
            let t = self.s.k(self.start);
            self.s.branch(more, 0, t);
        }
        true
    }
    fn port_in(&mut self, p: S::V, w: u32) -> S::V {
        let a = self.s.ork(p, PORT);
        let l = self.s.port_in(a);
        if w == 8 {
            return l;
        }
        let p1 = self.s.addk(p, 1);
        let p1 = self.s.andk(p1, 0xFFFF);
        let a = self.s.ork(p1, PORT);
        let h = self.s.port_in(a);
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn port_out(&mut self, p: S::V, v: S::V, w: u32) {
        let a = self.s.ork(p, PORT);
        let l = self.s.andk(v, 0xFF);
        self.s.port_out(a, l);
        if w == 8 {
            return;
        }
        let p1 = self.s.addk(p, 1);
        let p1 = self.s.andk(p1, 0xFFFF);
        let a = self.s.ork(p1, PORT);
        let h = self.s.shrk(v, 8);
        self.s.port_out(a, h);
    }

    fn mul(&mut self, v: S::V, signed: bool, w: u32) {
        let a = self.reg(AX, w);
        let (x, y) = if signed { (self.s.sext(a, w), self.s.sext(v, w)) } else { (a, v) };
        let p = self.s.mul(x, y);
        let over;
        if w == 8 {
            let r = self.s.andk(p, 0xFFFF);
            self.s.set(AX, r);
            over = if signed {
                let l = self.s.sext(p, 8);
                let l = self.s.andk(l, 0xFFFF);
                let e = self.s.eq(l, r);
                self.s.not01(e)
            } else {
                let h = self.s.shrk(r, 8);
                self.s.nek(h, 0)
            };
        } else {
            let l = self.s.andk(p, 0xFFFF);
            let h = self.s.shrk(p, 16);
            self.s.set(AX, l);
            self.s.set(DX, h);
            over = if signed {
                let e = self.s.sext(p, 16);
                let e = self.s.eq(e, p);
                self.s.not01(e)
            } else {
                self.s.nek(h, 0)
            };
        }
        self.s.set(CF, over);
        self.s.set(OF, over);
        self.s.cycles(20);
    }
    fn imul3(&mut self, r: usize, a: S::V, b: S::V) {
        let x = self.s.sext(a, 16);
        let y = self.s.sext(b, 16);
        let p = self.s.mul(x, y);
        let e = self.s.sext(p, 16);
        let e = self.s.eq(e, p);
        let o = self.s.not01(e);
        self.s.set(CF, o);
        self.s.set(OF, o);
        self.set_reg(r, p, 16);
        self.s.cycles(20);
    }
    fn group3(&mut self, w: u32) -> bool {
        let (op, rm) = self.modrm();
        let v = self.get_rm(rm, w);
        match op {
            0 | 1 => {
                let i = self.imm(w);
                let r = self.s.and(v, i);
                self.logic(r, w);
            }
            2 => {
                let r = self.s.xork(v, Self::mask(w));
                self.set_rm(rm, r, w);
            }
            3 => {
                let z = self.s.k(0);
                let r = self.sub(z, v, None, w);
                self.set_rm(rm, r, w);
            }
            4 | 5 => self.mul(v, op == 5, w),
            _ => {
                // Division : 1 si elle déborde (interruption 0).
                let e = self.s.call(16 | if w == 16 { 8 } else { 0 } | (op as u32 & 1), v, v);
                self.s.cycles(20);
                return self.trap_if(e, 0);
            }
        }
        true
    }

    /// Préfixe 0F : instructions NEC.
    fn nec(&mut self) -> bool {
        let op = self.fetch();
        match op {
            0x10..=0x1F => {
                // TEST1, CLR1, SET1, NOT1 ; numéro dans CL ou immédiat.
                let w = if op & 1 != 0 { 16 } else { 8 };
                let (_, rm) = self.modrm();
                let v = self.get_rm(rm, w);
                let n = if op & 8 != 0 {
                    let i = self.fetch();
                    self.s.k(i & (w - 1))
                } else {
                    let c = self.reg(CX, 8);
                    self.s.andk(c, w - 1)
                };
                let one = self.s.k(1);
                let m = self.s.shl(one, n);
                let r = match op >> 1 & 3 {
                    0 => {
                        let t = self.s.and(v, m);
                        self.logic(t, w);
                        return true;
                    }
                    1 => {
                        let nm = self.s.xork(m, 0xFFFF);
                        self.s.and(v, nm)
                    }
                    2 => self.s.or(v, m),
                    _ => self.s.xor(v, m),
                };
                self.set_rm(rm, r, w);
            }
            0x28 | 0x2A => {
                // ROL4, ROR4 entre AL et l'opérande (quartet fort d'AL : relevé sur le circuit).
                let (_, rm) = self.modrm();
                let v = self.get_rm(rm, 8);
                let al = self.reg(AX, 8);
                if op == 0x28 {
                    let l = self.s.andk(al, 15);
                    let t = self.s.shlk(v, 4);
                    let r = self.s.or(t, l);
                    let h = self.s.shrk(v, 4);
                    let keep = self.s.shlk(l, 4);
                    let na = self.s.or(keep, h);
                    let r = self.s.andk(r, 0xFF);
                    self.set_rm(rm, r, 8);
                    self.set_reg(AX, na, 8);
                } else {
                    let l = self.s.andk(v, 15);
                    let t = self.s.shrk(v, 4);
                    let h = self.s.shlk(al, 4);
                    let r = self.s.or(t, h);
                    let r = self.s.andk(r, 0xFF);
                    let keep = self.s.andk(v, 0xF0);
                    let na = self.s.or(keep, l);
                    self.set_rm(rm, r, 8);
                    self.set_reg(AX, na, 8);
                }
                self.s.cycles(20);
            }
            0x20 | 0x22 | 0x26 => return self.bcd_string(op),
            0x31 | 0x39 | 0x33 | 0x3B => {
                // INS, EXT : champ de bits à ES:DI ou DS:SI.
                let (r, rm) = self.modrm();
                let Rm::Reg(r8) = rm else { return true };
                let pos = self.reg(r8, 8);
                let pos = self.s.andk(pos, 15);
                let len = if op & 8 != 0 {
                    let i = self.fetch();
                    self.s.k(i & 15)
                } else {
                    let l = self.reg(r, 8);
                    self.s.andk(l, 15)
                };
                let insert = op & 2 == 0;
                let (seg, idx) = if insert { (self.segv(ES), DI) } else { (self.data_seg(DS), SI) };
                let off = self.s.get(idx);
                let off2 = self.s.addk(off, 2);
                let off2 = self.s.andk(off2, 0xFFFF);
                let lo = self.rd(seg, off, 16);
                let hi = self.rd(seg, off2, 16);
                let end = self.s.add(pos, len);
                let fifteen = self.s.k(15);
                // Le champ déborde sur le mot suivant.
                let over = self.s.ltu(fifteen, end);
                let two = self.s.k(2);
                let m = self.s.shl(two, len);
                let m = self.s.addk(m, 0xFFFF_FFFF);
                let sixteen = self.s.k(16);
                let inv = self.s.sub(sixteen, pos);
                if insert {
                    let ax = self.s.get(AX);
                    let v = self.s.and(ax, m);
                    let vl = self.s.shl(v, pos);
                    let ml = self.s.shl(m, pos);
                    let nml = self.s.xork(ml, 0xFFFF_FFFF);
                    let keep = self.s.and(lo, nml);
                    let nl = self.s.or(keep, vl);
                    let nl = self.s.andk(nl, 0xFFFF);
                    self.wr(seg, off, nl, 16);
                    let vh = self.s.shr(v, inv);
                    let mh = self.s.shr(m, inv);
                    let nmh = self.s.xork(mh, 0xFFFF_FFFF);
                    let keep = self.s.and(hi, nmh);
                    let nh = self.s.or(keep, vh);
                    let nh = self.s.andk(nh, 0xFFFF);
                    let nh = self.s.select(over, nh, hi);
                    // Réécrit tel quel si le champ tient dans un mot.
                    self.wr(seg, off2, nh, 16);
                } else {
                    let a = self.s.shr(lo, pos);
                    let b = self.s.shl(hi, inv);
                    let v = self.s.or(a, b);
                    let v = self.s.and(v, m);
                    self.set_reg(AX, v, 16);
                }
                // Registre de position avancé ; index au mot suivant si le champ atteint sa fin.
                let np = self.s.addk(end, 1);
                let carry = self.s.ltu(fifteen, np);
                let next = self.s.select(carry, off2, off);
                self.s.set(idx, next);
                let np = self.s.andk(np, 15);
                self.set_reg(r8, np, 8);
                self.s.cycles(40);
            }
            0xFF => {
                self.fetch();
            }
            _ => {}
        }
        true
    }

    /// ADD4S, SUB4S, CMP4S : un octet BCD par passage.
    fn bcd_string(&mut self, op: u32) -> bool {
        let i = self.s.get(LOOP);
        let first = self.s.eqk(i, 0);
        let one = self.s.k(1);
        let zero = self.s.k(0);
        let idx = self.s.addk(i, 0xFFFF_FFFF);
        let idx = self.s.select(first, zero, idx);
        let c0 = self.s.get(CF);
        let carry = self.s.select(first, zero, c0);
        let z0 = self.s.get(ZF);
        let z = self.s.select(first, one, z0);
        let (si, di) = (self.s.get(SI), self.s.get(DI));
        let so = self.s.add(si, idx);
        let so = self.s.andk(so, 0xFFFF);
        let d = self.s.add(di, idx);
        let d = self.s.andk(d, 0xFFFF);
        let ds = self.data_seg(DS);
        let es = self.segv(ES);
        let a = self.rd(ds, so, 8);
        let b = self.rd(es, d, 8);
        // Octet BCD : routine concrète (retenue dans le bit 8, drapeau A dans le bit 9).
        self.s.set(CF, carry);
        let h = self.s.shlk(a, 8);
        let packed = self.s.or(h, b);
        let r = self.s.call(if op == 0x20 { 32 } else { 33 }, packed, zero);
        let v = self.s.andk(r, 0xFF);
        let nc = self.s.bit(r, 8);
        let nz = self.s.eqk(v, 0);
        let nz = self.s.and(nz, z);
        self.s.set(CF, nc);
        self.s.set(ZF, nz);
        if op != 0x26 {
            self.wr(es, d, v, 8);
        }
        let cl = self.reg(CX, 8);
        let n = self.s.addk(cl, 1);
        let n = self.s.shrk(n, 1);
        let done = self.s.addk(idx, 1);
        let more = self.s.ltu(done, n);
        let ni = self.s.addk(done, 1);
        let ni = self.s.select(more, ni, zero);
        self.s.set(LOOP, ni);
        self.s.cycles(19);
        let t = self.s.k(self.start);
        self.s.branch(more, 0, t);
        true
    }

    fn exec(&mut self, op: u32) -> bool {
        self.s.cycles(2);
        let w = if op & 1 != 0 { 16 } else { 8 };
        match op {
            0x0F => return self.nec(),
            0x00..=0x3F if op & 7 < 6 => {
                let alu = op >> 3;
                match op & 7 {
                    0 | 1 => {
                        let (r, rm) = self.modrm();
                        let a = self.get_rm(rm, w);
                        let b = self.reg(r, w);
                        if let Some(v) = self.alu(alu, a, b, w) {
                            self.set_rm(rm, v, w);
                        }
                    }
                    2 | 3 => {
                        let (r, rm) = self.modrm();
                        let b = self.get_rm(rm, w);
                        let a = self.reg(r, w);
                        if let Some(v) = self.alu(alu, a, b, w) {
                            self.set_reg(r, v, w);
                        }
                    }
                    _ => {
                        let b = self.imm(w);
                        let a = self.reg(AX, w);
                        if let Some(v) = self.alu(alu, a, b, w) {
                            self.set_reg(AX, v, w);
                        }
                    }
                }
            }
            0x06 | 0x0E | 0x16 | 0x1E => {
                let v = self.s.get(ES + (op >> 3) as usize);
                self.push(v);
            }
            0x07 | 0x17 | 0x1F => {
                let v = self.pop();
                self.s.set(ES + (op >> 3) as usize, v);
            }
            0x27 | 0x2F | 0x37 | 0x3F => {
                // DAA, DAS, AAA, AAS.
                let z = self.s.k(0);
                self.s.call(40 + (op >> 3 & 3), z, z);
            }
            0x40..=0x4F => {
                let r = (op & 7) as usize;
                let v = self.s.get(r);
                let n = self.incdec(v, op < 0x48, 16);
                self.s.set(r, n);
            }
            0x50..=0x57 => {
                // PUSH SP : valeur déjà décrémentée.
                let r = (op & 7) as usize;
                let mut v = self.s.get(r);
                if r == SP {
                    v = self.s.addk(v, 0xFFFE);
                    v = self.s.andk(v, 0xFFFF);
                }
                self.push(v);
            }
            0x58..=0x5F => {
                let v = self.pop();
                self.s.set((op & 7) as usize, v);
            }
            0x60 => {
                let sp = self.s.get(SP);
                for r in 0..8 {
                    let v = if r == SP { sp } else { self.s.get(r) };
                    self.push(v);
                }
            }
            0x61 => {
                for r in (0..8).rev() {
                    let v = self.pop();
                    if r != SP {
                        self.s.set(r, v);
                    }
                }
            }
            0x62 => {
                // BOUND.
                let (r, rm) = self.modrm();
                let Rm::Mem(s, o) = rm else { return true };
                let lo = self.rd(s, o, 16);
                let o2 = self.s.addk(o, 2);
                let o2 = self.s.andk(o2, 0xFFFF);
                let hi = self.rd(s, o2, 16);
                let v = self.s.get(r);
                let (v, lo, hi) = (self.s.sext(v, 16), self.s.sext(lo, 16), self.s.sext(hi, 16));
                let a = self.s.lts(v, lo);
                let b = self.s.lts(hi, v);
                let t = self.s.or(a, b);
                return self.trap_if(t, 5);
            }
            0x63 | 0x66 | 0x67 | 0xD8..=0xDF => {
                // Coprocesseur absent : l'opérande est lu et oublié.
                self.modrm();
            }
            0x68 | 0x6A => {
                let v = if op == 0x68 { self.fetch16() } else { self.fetch() as u8 as i8 as u32 & 0xFFFF };
                let v = self.s.k(v);
                self.push(v);
            }
            0x69 | 0x6B => {
                let (r, rm) = self.modrm();
                let a = self.get_rm(rm, 16);
                let i = if op == 0x69 { self.fetch16() } else { self.fetch() as u8 as i8 as u32 & 0xFFFF };
                let b = self.s.k(i);
                self.imul3(r, a, b);
            }
            0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF => return self.string(op),
            0x70..=0x7F => {
                let d = self.fetch() as u8 as i8 as u32;
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                let c = self.cond(op & 15);
                let t = self.s.k(to);
                self.s.branch(c, 8, t);
            }
            0x80..=0x83 => {
                let (o, rm) = self.modrm();
                let a = self.get_rm(rm, w);
                let b = match op {
                    0x83 => {
                        let i = self.fetch() as u8 as i8 as u32 & 0xFFFF;
                        self.s.k(i)
                    }
                    _ => self.imm(w),
                };
                if let Some(v) = self.alu(o as u32, a, b, w) {
                    self.set_rm(rm, v, w);
                }
            }
            0x84 | 0x85 => {
                let (r, rm) = self.modrm();
                let a = self.get_rm(rm, w);
                let b = self.reg(r, w);
                let v = self.s.and(a, b);
                self.logic(v, w);
            }
            0x86 | 0x87 => {
                let (r, rm) = self.modrm();
                let a = self.get_rm(rm, w);
                let b = self.reg(r, w);
                self.set_rm(rm, b, w);
                self.set_reg(r, a, w);
            }
            0x88 | 0x89 => {
                let (r, rm) = self.modrm();
                let v = self.reg(r, w);
                self.set_rm(rm, v, w);
            }
            0x8A | 0x8B => {
                let (r, rm) = self.modrm();
                let v = self.get_rm(rm, w);
                self.set_reg(r, v, w);
            }
            0x8C => {
                let (r, rm) = self.modrm();
                let v = self.s.get(ES + (r & 3));
                self.set_rm(rm, v, 16);
            }
            0x8D => {
                if let (r, Rm::Mem(_, o)) = self.modrm() {
                    self.set_reg(r, o, 16);
                }
            }
            0x8E => {
                let (r, rm) = self.modrm();
                let v = self.get_rm(rm, 16);
                self.s.set(ES + (r & 3), v);
                return r & 3 != 1;
            }
            0x8F => {
                // POP r/m : l'adresse est calculée avant, SP avancé avant l'écriture.
                let (_, rm) = self.modrm();
                let v = self.pop();
                self.set_rm(rm, v, 16);
            }
            0x90..=0x97 => {
                let r = (op & 7) as usize;
                let (a, b) = (self.s.get(AX), self.s.get(r));
                self.s.set(AX, b);
                self.s.set(r, a);
            }
            0x98 => {
                let v = self.reg(AX, 8);
                let v = self.s.sext(v, 8);
                self.set_reg(AX, v, 16);
            }
            0x99 => {
                let v = self.s.get(AX);
                let v = self.s.sext(v, 16);
                let h = self.s.shrk(v, 16);
                self.s.set(DX, h);
            }
            0x9A => {
                let (ip, cs) = (self.fetch16(), self.fetch16());
                let old = self.s.get(CS);
                self.push(old);
                let r = self.s.k(self.pc);
                self.push(r);
                let (cs, ip) = (self.s.k(cs), self.s.k(ip));
                return self.jump_far(cs, ip);
            }
            0x9B => {}
            0x9C => {
                let v = self.pack();
                self.push(v);
            }
            0x9D => {
                let v = self.pop();
                self.unpack(v, true);
                return false;
            }
            0x9E => {
                let v = self.reg(4, 8);
                self.unpack(v, false);
            }
            0x9F => {
                let v = self.pack();
                let v = self.s.andk(v, 0xFF);
                self.set_reg(4, v, 8);
            }
            0xA0..=0xA3 => {
                let o = self.fetch16();
                let o = self.s.k(o);
                let seg = self.data_seg(DS);
                if op < 0xA2 {
                    let v = self.rd(seg, o, w);
                    self.set_reg(AX, v, w);
                } else {
                    let v = self.reg(AX, w);
                    self.wr(seg, o, v, w);
                }
            }
            0xA8 | 0xA9 => {
                let i = self.imm(w);
                let a = self.reg(AX, w);
                let v = self.s.and(a, i);
                self.logic(v, w);
            }
            0xB0..=0xBF => {
                let w = if op < 0xB8 { 8 } else { 16 };
                let i = self.imm(w);
                self.set_reg((op & 7) as usize, i, w);
            }
            0xC0 | 0xC1 | 0xD0..=0xD3 => {
                let (o, rm) = self.modrm();
                let v = self.get_rm(rm, w);
                let n = match op {
                    0xC0 | 0xC1 => self.imm(8),
                    0xD0 | 0xD1 => self.s.k(1),
                    _ => self.reg(CX, 8),
                };
                let r = self.shift(o as u32, v, n, w);
                self.set_rm(rm, r, w);
            }
            0xC2 | 0xC3 => {
                let n = if op == 0xC2 { self.fetch16() } else { 0 };
                let ip = self.pop();
                let sp = self.s.get(SP);
                let sp = self.s.addk(sp, n);
                let sp = self.s.andk(sp, 0xFFFF);
                self.s.set(SP, sp);
                self.s.jump(ip);
                return false;
            }
            0xC4 | 0xC5 => {
                let (r, rm) = self.modrm();
                let Rm::Mem(s, o) = rm else { return true };
                let v = self.rd(s, o, 16);
                let o2 = self.s.addk(o, 2);
                let o2 = self.s.andk(o2, 0xFFFF);
                let seg = self.rd(s, o2, 16);
                self.set_reg(r, v, 16);
                self.s.set(if op == 0xC4 { ES } else { DS }, seg);
            }
            0xC6 | 0xC7 => {
                let (_, rm) = self.modrm();
                let i = self.imm(w);
                self.set_rm(rm, i, w);
            }
            0xC8 => {
                // ENTER (PREPARE).
                let size = self.fetch16();
                let level = self.fetch();
                let bp = self.s.get(BP);
                self.push(bp);
                let frame = self.s.get(SP);
                let mut p = bp;
                let ss = self.segv(SS);
                for _ in 1..level.min(256) {
                    p = self.s.addk(p, 0xFFFE);
                    p = self.s.andk(p, 0xFFFF);
                    let v = self.rd(ss, p, 16);
                    self.push(v);
                }
                if level > 0 {
                    self.push(frame);
                }
                self.s.set(BP, frame);
                let sp = self.s.get(SP);
                let sp = self.s.addk(sp, size.wrapping_neg());
                let sp = self.s.andk(sp, 0xFFFF);
                self.s.set(SP, sp);
            }
            0xC9 => {
                let bp = self.s.get(BP);
                self.s.set(SP, bp);
                let v = self.pop();
                self.s.set(BP, v);
            }
            0xCA | 0xCB => {
                let n = if op == 0xCA { self.fetch16() } else { 0 };
                let ip = self.pop();
                let cs = self.pop();
                let sp = self.s.get(SP);
                let sp = self.s.addk(sp, n);
                let sp = self.s.andk(sp, 0xFFFF);
                self.s.set(SP, sp);
                return self.jump_far(cs, ip);
            }
            0xCC => return self.interrupt(3),
            0xCD => {
                let n = self.fetch();
                return self.interrupt(n);
            }
            0xCE => {
                let o = self.s.get(OF);
                return self.trap_if(o, 4);
            }
            0xCF => {
                let ip = self.pop();
                let cs = self.pop();
                let f = self.pop();
                self.unpack(f, true);
                return self.jump_far(cs, ip);
            }
            0xD4 => {
                // AAM : la base est celle de l'octet suivant, comme sur le circuit.
                let base = self.fetch();
                let al = self.reg(AX, 8);
                let k = self.s.k(base);
                let e = self.s.call(48, al, k);
                self.s.cycles(15);
                return self.trap_if(e, 0);
            }
            0xD5 => {
                self.fetch();
                let al = self.reg(AX, 8);
                let ah = self.reg(4, 8);
                let ten = self.s.k(10);
                let m = self.s.mul(ah, ten);
                let m = self.s.andk(m, 0xFF);
                let r = self.add(al, m, None, 8);
                self.s.set(AX, r);
            }
            0xD6 | 0xD7 => {
                // XLAT (D6 : alias sur le V20).
                let bx = self.s.get(BX);
                let al = self.reg(AX, 8);
                let o = self.s.add(bx, al);
                let o = self.s.andk(o, 0xFFFF);
                let ds = self.data_seg(DS);
                let v = self.rd(ds, o, 8);
                self.set_reg(AX, v, 8);
            }
            0xE0..=0xE3 => {
                let d = self.fetch() as u8 as i8 as u32;
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                let t = self.s.k(to);
                let cx = self.s.get(CX);
                let c = if op == 0xE3 {
                    self.s.eqk(cx, 0)
                } else {
                    let n = self.s.addk(cx, 0xFFFF);
                    let n = self.s.andk(n, 0xFFFF);
                    self.s.set(CX, n);
                    let nz = self.s.nek(n, 0);
                    match op {
                        0xE0 => {
                            let z = self.s.get(ZF);
                            let z = self.s.not01(z);
                            self.s.and(nz, z)
                        }
                        0xE1 => {
                            let z = self.s.get(ZF);
                            self.s.and(nz, z)
                        }
                        _ => nz,
                    }
                };
                self.s.branch(c, 8, t);
            }
            0xE4 | 0xE5 | 0xEC | 0xED => {
                let p = if op < 0xE8 { self.imm(8) } else { self.s.get(DX) };
                let v = self.port_in(p, w);
                self.set_reg(AX, v, w);
            }
            0xE6 | 0xE7 | 0xEE | 0xEF => {
                let p = if op < 0xE8 { self.imm(8) } else { self.s.get(DX) };
                let v = self.reg(AX, w);
                self.port_out(p, v, w);
            }
            0xE8 | 0xE9 | 0xEB => {
                let d = if op == 0xEB { self.fetch() as u8 as i8 as u32 } else { self.fetch16() };
                let pc = self.pc;
                if op == 0xE8 {
                    let r = self.s.k(pc);
                    self.push(r);
                }
                let t = self.s.k(pc.wrapping_add(d) & 0xFFFF);
                self.s.cycles(6);
                self.s.jump(t);
                return false;
            }
            0xEA => {
                let (ip, cs) = (self.fetch16(), self.fetch16());
                let (cs, ip) = (self.s.k(cs), self.s.k(ip));
                return self.jump_far(cs, ip);
            }
            0xF4 => {
                self.s.halt();
                return false;
            }
            0xF5 => {
                let c = self.s.get(CF);
                let c = self.s.not01(c);
                self.s.set(CF, c);
            }
            0xF6 | 0xF7 => return self.group3(w),
            0xF8 | 0xF9 => self.flag(CF, op & 1),
            0xFA | 0xFB => {
                self.flag(IF, op & 1);
                return false;
            }
            0xFC | 0xFD => self.flag(DF, op & 1),
            0xFE | 0xFF => {
                let (o, rm) = self.modrm();
                match o {
                    0 | 1 => {
                        let v = self.get_rm(rm, w);
                        let r = self.incdec(v, o == 0, w);
                        self.set_rm(rm, r, w);
                    }
                    2 | 4 => {
                        let t = self.get_rm(rm, 16);
                        if o == 2 {
                            let r = self.s.k(self.pc);
                            self.push(r);
                        }
                        self.s.jump(t);
                        return false;
                    }
                    3 | 5 => {
                        let Rm::Mem(s, off) = rm else { return true };
                        let ip = self.rd(s, off, 16);
                        let o2 = self.s.addk(off, 2);
                        let o2 = self.s.andk(o2, 0xFFFF);
                        let cs = self.rd(s, o2, 16);
                        if o == 3 {
                            let old = self.s.get(CS);
                            self.push(old);
                            let r = self.s.k(self.pc);
                            self.push(r);
                        }
                        return self.jump_far(cs, ip);
                    }
                    _ => {
                        let v = self.get_rm(rm, 16);
                        let v = if let Rm::Reg(SP) = rm {
                            let t = self.s.addk(v, 0xFFFE);
                            self.s.andk(t, 0xFFFF)
                        } else {
                            v
                        };
                        self.push(v);
                    }
                }
            }
            _ => {}
        }
        true
    }
}

impl Isa for V30 {
    const PAGE_BITS: u32 = 8;
    const ADDR_BITS: u32 = 20;
    fn code_addr(st: &State, pc: u32) -> u32 {
        (st.r[CS] << 4).wrapping_add(pc & 0xFFFF) & 0xF_FFFF
    }
    fn step<S: Sem>(s: &mut S, pc: u32) -> (u32, bool) {
        let mut c = Cpu { s, pc, start: pc, seg: None, rep: 0 };
        for _ in 0..16 {
            let op = c.fetch();
            match op {
                0x26 | 0x2E | 0x36 | 0x3E => c.seg = Some(ES + (op >> 3 & 3) as usize),
                0x64 | 0x65 | 0xF2 | 0xF3 => c.rep = op as u8,
                0xF0 | 0xF1 => {}
                _ => {
                    let open = c.exec(op);
                    return (c.pc, open);
                }
            }
        }
        (c.pc, true)
    }

    fn call(f: u32, st: &mut State, a: u32, b: u32) -> u32 {
        let r = &mut st.r;
        let set_szp = |r: &mut [u32; 32], v: u32, w: u32| {
            r[SF] = v >> (w - 1) & 1;
            r[ZF] = (v == 0) as u32;
            r[PF] = (v as u8).count_ones() & 1 ^ 1;
        };
        match f {
            0..=15 => {
                // Décalages et rotations ; a : valeur, b : nombre (non masqué).
                let w = if f & 8 != 0 { 16 } else { 8 };
                let m = (1u32 << w) - 1;
                let top = w - 1;
                let mut v = a;
                if b == 0 {
                    return v;
                }
                let old_c = r[CF];
                let mut c = old_c;
                let op = f & 7;
                let mut before = v;
                for _ in 0..b {
                    before = v;
                    match op {
                        0 => {
                            c = v >> top & 1;
                            v = (v << 1 | c) & m;
                        }
                        1 => {
                            c = v & 1;
                            v = v >> 1 | c << top;
                        }
                        2 => {
                            let n = v >> top & 1;
                            v = (v << 1 | c) & m;
                            c = n;
                        }
                        3 => {
                            let n = v & 1;
                            v = v >> 1 | c << top;
                            c = n;
                        }
                        4 | 6 => {
                            c = v >> top & 1;
                            v = v << 1 & m;
                        }
                        5 => {
                            c = v & 1;
                            v >>= 1;
                        }
                        _ => {
                            c = v & 1;
                            v = v >> 1 | v & 1 << top;
                        }
                    }
                }
                r[CF] = c;
                r[OF] = (v ^ before) >> top & 1;
                if op >= 4 {
                    r[AF] = 0;
                    set_szp(r, v, w);
                }
                v
            }
            16 | 17 | 24 | 25 => {
                let signed = f & 1 != 0;
                if f & 8 == 0 {
                    let n = r[AX];
                    if b == 0 {
                        return 1;
                    }
                    if signed {
                        let (n, d) = (n as i16 as i32, b as i8 as i32);
                        let (q, m) = (n / d, n % d);
                        if !(-127..=127).contains(&q) {
                            return 1;
                        }
                        r[AX] = (m as u32 & 0xFF) << 8 | q as u32 & 0xFF;
                    } else {
                        let (q, m) = (n / b, n % b);
                        if q > 0xFF {
                            return 1;
                        }
                        r[AX] = m << 8 | q;
                    }
                } else {
                    let n = r[DX] << 16 | r[AX];
                    if b == 0 {
                        return 1;
                    }
                    if signed {
                        let (n, d) = (n as i32 as i64, b as i16 as i64);
                        let (q, m) = (n / d, n % d);
                        if !(-32767..=32767).contains(&q) {
                            return 1;
                        }
                        r[AX] = q as u32 & 0xFFFF;
                        r[DX] = m as u32 & 0xFFFF;
                    } else {
                        let (q, m) = (n / b, n % b);
                        if q > 0xFFFF {
                            return 1;
                        }
                        r[AX] = q;
                        r[DX] = m;
                    }
                }
                0
            }
            48 => {
                if b == 0 {
                    return 1;
                }
                r[AX] = a / b << 8 | a % b;
                set_szp(r, a % b, 8);
                0
            }
            32 | 33 => {
                // Octet BCD : destination ± source ± retenue.
                let (src, dst) = (a >> 8, a & 0xFF);
                let c = r[CF];
                if f == 32 {
                    let t = dst + src + c;
                    let (v, c) = daa(t & 0xFF, (dst & 15) + (src & 15) + c > 15, t > 0xFF, (dst & 15) + (src & 15) + c > 15, t > 0xFF);
                    v | c << 8
                } else {
                    let t = dst.wrapping_sub(src).wrapping_sub(c);
                    let half = (dst & 15) < (src & 15) + c;
                    let borrow = dst < src + c;
                    let old = t & 0xFF;
                    let mut v = old;
                    let mut co = borrow;
                    if half || old & 15 > 9 {
                        v = v.wrapping_sub(6);
                    }
                    if borrow || old > if half { 0x9F } else { 0x99 } {
                        v = v.wrapping_sub(0x60);
                        co = true;
                    }
                    v & 0xFF | (co as u32) << 8
                }
            }
            40 => {
                // DAA.
                let al = r[AX] & 0xFF;
                let (v, c) = daa(al, r[AF] != 0, r[CF] != 0, r[AF] != 0, r[CF] != 0);
                r[AF] = (r[AF] != 0 || al & 15 > 9) as u32;
                r[CF] = c;
                r[OF] = (v ^ al) & (v ^ (v.wrapping_sub(al) & 0xFF)) >> 7 & 1;
                r[AX] = r[AX] & 0xFF00 | v;
                set_szp(r, v, 8);
                0
            }
            41 => {
                // DAS.
                let al = r[AX] & 0xFF;
                let mut v = al;
                let half = r[AF] != 0 || al & 15 > 9;
                let high = r[CF] != 0 || al > if r[AF] != 0 { 0x9F } else { 0x99 };
                if half {
                    v = v.wrapping_sub(6);
                }
                if high {
                    v = v.wrapping_sub(0x60);
                }
                r[AF] = half as u32;
                r[CF] = high as u32;
                r[AX] = r[AX] & 0xFF00 | v & 0xFF;
                set_szp(r, v & 0xFF, 8);
                0
            }
            _ => {
                // AAA, AAS.
                let al = r[AX] & 0xFF;
                let fix = r[AF] != 0 || al & 15 > 9;
                if fix {
                    let (l, h) = if f == 42 { (al.wrapping_add(6), (r[AX] >> 8).wrapping_add(1)) } else { (al.wrapping_sub(6), (r[AX] >> 8).wrapping_sub(1)) };
                    r[AX] = (h & 0xFF) << 8 | l & 15;
                } else {
                    r[AX] = r[AX] & 0xFF00 | al & 15;
                }
                r[AF] = fix as u32;
                r[CF] = fix as u32;
                0
            }
        }
    }
}

/// Correction décimale de l'addition : (octet, retenue).
fn daa(al: u32, af: bool, cf: bool, _: bool, _: bool) -> (u32, u32) {
    let mut v = al;
    let half = af || al & 15 > 9;
    let high = cf || al > if af { 0x9F } else { 0x99 };
    if half {
        v += 6;
    }
    if high {
        v += 0x60;
    }
    (v & 0xFF, high as u32)
}

/// Interruption matérielle de vecteur `n` (IF déjà vérifié).
pub fn interrupt<H: Host>(m: &mut Interp<V30, H>, n: u32) {
    m.st.halted = 0;
    let pc = m.st.pc;
    let mut c = Cpu { s: m, pc, start: pc, seg: None, rep: 0 };
    c.interrupt(n);
}

#[cfg(test)]
mod tests {
    use super::super::sem::testing::*;
    use super::*;

    /// Vecteurs SingleStepTests/v20 (relevés sur un NEC D70108C, licence MIT).
    #[test]
    fn sst() {
        let Ok(path) = std::env::var("SST_V20") else { return };
        let meta = std::fs::read_to_string(path.replace("v20.bin", "v20meta.txt")).unwrap_or_default();
        let masks: std::collections::HashMap<String, (String, u32)> = meta.lines().filter_map(|l| l.split_once(' ').and_then(|(k, v)| v.split_once(' ').map(|(s, m)| (k.to_string(), (s.to_string(), m.parse().unwrap()))))).collect();
        let only = std::env::var("SST_ONLY").unwrap_or_default();
        let d = std::fs::read(path).unwrap();
        let u16_at = |i: usize| d[i] as u32 | (d[i + 1] as u32) << 8;
        let mut rig = Rig::<V30>::new(20);
        let mut bus = Flat::new(20);
        const ORDER: [usize; 12] = [AX, BX, CX, DX, CS, SS, DS, ES, SP, BP, SI, DI];
        let (mut at, mut total, mut failed, mut jit) = (0, 0, 0, 0);
        loop {
            let l = d[at] as usize;
            let n = u16_at(at + 1);
            if n == 0 {
                break;
            }
            let name = String::from_utf8_lossy(&d[at + 3..at + 3 + l]).into_owned();
            at += 3 + l;
            let (status, mask) = masks.get(&name).cloned().unwrap_or(("normal".into(), 0xFFFF));
            let (mut bad, mut badj) = (0, 0);
            for k in 0..n {
                let state = |at: &mut usize| {
                    let i = *at;
                    let m = u16_at(i + 28) as usize;
                    let ram: Vec<(u32, u8)> = (0..m).map(|j| (u32::from_le_bytes(d[i + 30 + 5 * j..i + 34 + 5 * j].try_into().unwrap()), d[i + 34 + 5 * j])).collect();
                    *at += 30 + 5 * m;
                    (std::array::from_fn::<u32, 14, _>(|j| u16_at(i + 2 * j)), ram)
                };
                let (b, a) = (state(&mut at), state(&mut at));
                if !name.starts_with(&only) || status == "undefined" {
                    continue;
                }
                // INS et EXT : AL ou AH en position n'est pas permis.
                if let ("0F31" | "0F39", Some(i)) = (&name[..], b.1.iter().position(|&(_, v)| v == 0x0F)) {
                    if b.1[i + 2].1 & 3 == 0 {
                        continue;
                    }
                }
                let mut st = State::default();
                for (j, &r) in ORDER.iter().enumerate() {
                    st.r[r] = b.0[j];
                }
                st.pc = b.0[12];
                for (r, sh) in FLAGS {
                    st.r[r] = b.0[13] >> sh & 1;
                }
                bus.clear();
                for &(x, v) in &b.1 {
                    bus.set(x, v);
                }
                let before = st.clone();
                let start = st.pc;
                // Une instruction répétée se fait en plusieurs passages. Un saut sur soi-même ne compte pas.
                let string = b.1.iter().take(8).any(|&(_, v)| matches!(v, 0x64 | 0x65 | 0xF2 | 0xF3 | 0x0F));
                for _ in 0..70_000 {
                    Interp::<V30, Flat>::step(&mut st, &mut bus);
                    if !string || st.pc != start || name.len() == 2 && !matches!(name.as_bytes()[0], b'6' | b'A') {
                        break;
                    }
                }
                let check = |st: &State, ram: &[u8]| {
                    let mut e = Vec::new();
                    for (j, &r) in ORDER.iter().enumerate() {
                        if st.r[r] != a.0[j] {
                            e.push(format!("{} {:04X} au lieu de {:04X}", ["AX", "BX", "CX", "DX", "CS", "SS", "DS", "ES", "SP", "BP", "SI", "DI"][j], st.r[r], a.0[j]));
                        }
                    }
                    if st.pc != a.0[12] {
                        e.push(format!("IP {:04X} au lieu de {:04X}", st.pc, a.0[12]));
                    }
                    let f = FLAGS.iter().fold(0xF002, |f, &(r, sh)| f | st.r[r] << sh);
                    if (f ^ a.0[13]) & mask & 0xFD5 != 0 {
                        e.push(format!("F {f:04X} au lieu de {:04X}", a.0[13]));
                    }
                    for &(x, v) in &a.1 {
                        // Drapeaux empilés par une exception de division : indéfinis.
                        let sp = (a.0[5] << 4).wrapping_add(a.0[8]) & 0xF_FFFF;
                        if mask != 0xFFFF && name.starts_with('F') && (x == sp + 4 || x == sp + 5) {
                            continue;
                        }
                        if ram[x as usize] != v {
                            e.push(format!("[{x:05X}] {:02X} au lieu de {v:02X}", ram[x as usize]));
                        }
                    }
                    e
                };
                let e = check(&st, &bus.ram);
                total += 1;
                if !e.is_empty() {
                    bad += 1;
                    if bad <= 1 {
                        let x: Vec<String> = b.1.iter().take(8).map(|(_, v)| format!("{v:02X}")).collect();
                        println!("  {name} n° {k} ({} ; F {:04X}) : {}", x.join(" "), b.0[13], e.join(", "));
                    }
                } else if k < 12 && !string {
                    rig.bus.clear();
                    for &(x, v) in &b.1 {
                        rig.bus.set(x, v);
                    }
                    rig.core.st.r = before.r;
                    rig.core.st.pc = before.pc;
                    rig.core.st.halted = 0;
                    rig.block(1);
                    jit += 1;
                    badj += (!check(&rig.core.st, &rig.bus.ram).is_empty()) as u32;
                    let log = bus.log.clone();
                    rig.bus.log.extend(log);
                }
            }
            if bad + badj > 0 {
                println!("{name} : {bad}/{n} par l'interpréteur, {badj} recompilés");
            }
            failed += bad + badj;
        }
        println!("V20 : {total} vecteurs interprétés, {jit} recompilés, {failed} différents");
        assert_eq!(failed, 0);
    }

    #[test]
    fn random() {
        random_blocks::<V30>(
            20,
            30_000,
            32,
            |g, st| {
                for r in AX..=DI {
                    st.r[r] = g.next() & 0xFFFF;
                }
                st.r[CX] &= 3;
                for r in [ES, SS, DS] {
                    st.r[r] = 0x8000 + (g.next() & 0x3FFF);
                }
                st.r[CS] = 0x1000 + (g.next() & 0xFFF);
                for (r, _) in FLAGS {
                    st.r[r] = g.next() & 1;
                }
                st.pc = 0x100 + (g.next() & 0x3FFF);
            },
            |g| loop {
                let v = g.next() as u8;
                // ENTER à plusieurs niveaux : blocs trop longs pour l'essai.
                if v != 0xC8 {
                    break v;
                }
            },
        );
    }
}
