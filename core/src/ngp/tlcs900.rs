//! Jeu d'instructions du TLCS-900/H (Toshiba), d'après le manuel du processeur (annexes A, B et C) : toutes
//! les instructions documentées, tous les modes d'adressage, les quatre bancs de registres.
//!
//! Durées : états du manuel (un état : deux cycles), plus le coût de la lecture du programme. Celui-ci vient
//! de mesures publiées faites sur la console (cartouche : 4 cycles par octet, lus d'avance sur 4 octets ;
//! 4 cycles par donnée et par saut pris). Les zones sans matériel ne coûtent rien de plus que le manuel.
use super::sem::{Fetch, Sem, State, *};

/// Opérations concrètes (`Sem::call`).
pub const C_DIV8: u32 = 0;
pub const C_DIV16: u32 = 1;
pub const C_DIVS8: u32 = 2;
pub const C_DIVS16: u32 = 3;
pub const C_BS1F: u32 = 4;
pub const C_BS1B: u32 = 5;
pub const C_MIRR: u32 = 6;
pub const C_DAA: u32 = 7;
pub const C_MULA: u32 = 8;
/// SR réécrit (POP SR, RETI) ; IFF changé (EI).
pub const C_SET_SR: u32 = 9;
pub const C_GET_F: u32 = 10;
pub const C_SET_F: u32 = 11;
pub const C_RETI: u32 = 12;
/// Appel du BIOS simulé : traité par la machine.
pub const C_HLE: u32 = 13;

/// Avance de la lecture du programme : 4 octets de cartouche.
const QUEUE: i32 = 16;

/// Cycles de lecture d'un octet du programme.
pub fn fetch_cost(pc: u32) -> u32 {
    match pc {
        0x20_0000..=0x3F_FFFF | 0x80_0000..=0x9F_FFFF => 4,
        0xFF_0000..=0xFF_FFFF => 4,
        0x4000..=0x7FFF => 2,
        _ => 0,
    }
}
fn is_cart(pc: u32) -> bool {
    matches!(pc, 0x20_0000..=0x3F_FFFF | 0x80_0000..=0x9F_FFFF)
}

/// Un registre : case et décalage ; aucun pour un code qui n'en désigne pas.
#[derive(Clone, Copy)]
struct Reg {
    slot: usize,
    shift: u32,
}
const NONE: usize = usize::MAX;

struct Op<'a, S: Sem> {
    s: &'a mut S,
    start: u32,
    pc: u32,
    /// États ajoutés par le mode d'adressage.
    ea_states: u32,
    /// Accès aux données.
    accesses: u32,
}

fn mask(sz: u32) -> u32 {
    match sz {
        0 => 0xFF,
        1 => 0xFFFF,
        _ => u32::MAX,
    }
}

impl<S: Sem> Op<'_, S> {
    fn byte(&mut self) -> u32 {
        let v = self.s.code(self.pc & 0xFF_FFFF) as u32;
        self.pc = self.pc.wrapping_add(1) & 0xFF_FFFF;
        v
    }
    fn imm(&mut self, bytes: u32) -> u32 {
        (0..bytes).fold(0, |v, i| v | self.byte() << (8 * i))
    }
    fn imm_sz(&mut self, sz: u32) -> S::V {
        let v = self.imm(1 << sz);
        self.s.k(v)
    }
    /// Fin de l'instruction : `states` du manuel (mode d'adressage non compris), `more` cycles mesurés en plus.
    fn done(&mut self, states: u32) {
        self.done_more(states, 0)
    }
    fn done_more(&mut self, states: u32, more: u32) {
        let mut f = self.s.fetch().clone();
        let c = self.cost(&mut f, states, more);
        self.s.set_fetch(f);
        self.s.cycles(c);
    }
    /// Cycles de l'instruction, et lecture du programme après elle.
    fn cost(&self, f: &mut Fetch, states: u32, more: u32) -> u32 {
        let mut exec = 2 * (states + self.ea_states);
        let per = fetch_cost(self.start);
        if per != 0 {
            exec += more;
            let len = self.pc.wrapping_sub(self.start) & 0xFF_FFFF;
            f.debt += (per * len) as i32 - exec as i32;
            let stall = f.debt.max(0);
            f.full |= f.debt <= -QUEUE;
            f.debt = (f.debt - stall).max(-QUEUE);
            if !f.full {
                f.early += stall as u32;
            }
            exec += stall as u32;
            if is_cart(self.start) {
                exec += 4 * self.accesses;
            }
        }
        exec
    }
    /// Cycles d'un saut pris, en plus de ses états.
    fn taken(&self) -> u32 {
        4 * is_cart(self.start) as u32
    }

    // --- Registres ---
    fn full(&self, code: u32, sz: u32) -> Reg {
        let i = (code >> 2 & 3) as usize;
        let bank = self.s.bank();
        let slot = match code >> 4 {
            g @ 0..=3 => g as usize * 4 + i,
            0xD => (bank + 3 & 3) * 4 + i,
            0xE => bank * 4 + i,
            0xF => XIX + i,
            _ => NONE,
        };
        let shift = match sz {
            0 => (code & 3) * 8,
            1 => (code & 2) * 8,
            _ => 0,
        };
        Reg { slot, shift }
    }
    /// Registre désigné par trois bits.
    fn cur(&self, n: u32, sz: u32) -> Reg {
        let bank = self.s.bank() * 4;
        if sz == 0 {
            Reg { slot: bank + (n as usize >> 1), shift: if n & 1 != 0 { 0 } else { 8 } }
        } else if n < 4 {
            Reg { slot: bank + n as usize, shift: 0 }
        } else {
            Reg { slot: XIX + n as usize - 4, shift: 0 }
        }
    }
    fn a(&self) -> Reg {
        self.cur(1, 0)
    }
    fn bc(&self) -> Reg {
        self.cur(1, 1)
    }
    fn rd(&mut self, r: Reg, sz: u32) -> S::V {
        if r.slot == NONE {
            return self.s.k(0);
        }
        let v = self.s.get(r.slot);
        if sz == 2 {
            return v;
        }
        let v = if r.shift != 0 { self.s.shrk(v, r.shift) } else { v };
        self.s.andk(v, mask(sz))
    }
    fn wr(&mut self, r: Reg, sz: u32, v: S::V) {
        if r.slot == NONE {
            return;
        }
        if sz == 2 {
            return self.s.set(r.slot, v);
        }
        let m = mask(sz) << r.shift;
        let old = self.s.get(r.slot);
        let old = self.s.andk(old, !m);
        let v = if r.shift != 0 { self.s.shlk(v, r.shift) } else { v };
        let v = self.s.andk(v, m);
        let v = self.s.or(old, v);
        self.s.set(r.slot, v);
    }
    fn addr(&mut self, v: S::V) -> S::V {
        self.s.andk(v, 0xFF_FFFF)
    }
    fn load(&mut self, a: S::V, sz: u32) -> S::V {
        self.accesses += 1;
        let a = self.addr(a);
        self.s.read(a, 1 << sz)
    }
    fn store(&mut self, a: S::V, sz: u32, v: S::V) {
        self.accesses += 1;
        let a = self.addr(a);
        self.s.write(a, v, 1 << sz)
    }
    fn push(&mut self, sz: u32, v: S::V) {
        let sp = self.s.get(XSP);
        let sp = self.s.addk(sp, (1u32 << sz).wrapping_neg());
        self.s.set(XSP, sp);
        self.store(sp, sz, v);
    }
    /// La pile descend avant que le registre soit lu (PUSH SP range sa nouvelle valeur)...
    fn push_reg(&mut self, r: Reg, sz: u32) {
        let sp = self.s.get(XSP);
        let sp = self.s.addk(sp, (1u32 << sz).wrapping_neg());
        self.s.set(XSP, sp);
        let v = self.rd(r, sz);
        self.store(sp, sz, v);
    }
    /// ... et remonte une fois le registre écrit.
    fn pop_reg(&mut self, r: Reg, sz: u32) {
        let sp = self.s.get(XSP);
        let v = self.load(sp, sz);
        self.wr(r, sz, v);
        let sp = self.s.get(XSP);
        let n = self.s.addk(sp, 1 << sz);
        self.s.set(XSP, n);
    }
    fn pop(&mut self, sz: u32) -> S::V {
        let sp = self.s.get(XSP);
        let v = self.load(sp, sz);
        let n = self.s.addk(sp, 1 << sz);
        self.s.set(XSP, n);
        v
    }

    // --- Adresses ---
    fn disp(&mut self, base: S::V, d: u32) -> S::V {
        self.s.addk(base, d)
    }
    /// Adresse effective des modes C0-C5, D0-D5, E0-E5, F0-F5.
    fn ea(&mut self, mode: u32) -> Option<S::V> {
        Some(match mode {
            0 => {
                self.ea_states = 1;
                let n = self.imm(1);
                self.s.k(n)
            }
            1 => {
                self.ea_states = 2;
                let n = self.imm(2);
                self.s.k(n)
            }
            2 => {
                self.ea_states = 3;
                let n = self.imm(3);
                self.s.k(n)
            }
            3 => {
                let m = self.byte();
                match m & 3 {
                    0 => {
                        self.ea_states = 1;
                        let r = self.full(m, 2);
                        self.rd(r, 2)
                    }
                    1 => {
                        self.ea_states = 3;
                        let d = self.imm(2) as i16 as u32;
                        let r = self.full(m, 2);
                        let b = self.rd(r, 2);
                        self.disp(b, d)
                    }
                    3 if m == 3 || m == 7 => {
                        self.ea_states = 3;
                        let (rb, ri) = (self.byte(), self.byte());
                        let sz = (m == 7) as u32;
                        let r = self.full(rb, 2);
                        let b = self.rd(r, 2);
                        let i = self.full(ri, sz);
                        let i = self.rd(i, sz);
                        let i = self.s.sext(i, 8 << sz);
                        self.s.add(b, i)
                    }
                    3 if m == 0x13 => {
                        self.ea_states = 3;
                        let d = self.imm(2) as i16 as u32;
                        let t = self.pc.wrapping_add(d);
                        self.s.k(t)
                    }
                    _ => return None,
                }
            }
            4 | 5 => {
                self.ea_states = 1;
                let m = self.byte();
                let step = match m & 3 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    _ => return None,
                };
                let r = self.full(m, 2);
                let b = self.rd(r, 2);
                if mode == 4 {
                    let n = self.s.addk(b, 0u32.wrapping_sub(step));
                    self.wr(r, 2, n);
                    n
                } else {
                    let n = self.s.addk(b, step);
                    self.wr(r, 2, n);
                    b
                }
            }
            _ => return None,
        })
    }

    // --- Drapeaux ---
    fn flag(&mut self, f: usize, v: S::V) {
        self.s.set(f, v);
    }
    fn flagk(&mut self, f: usize, v: u32) {
        let k = self.s.k(v);
        self.s.set(f, k);
    }
    fn sz_flags(&mut self, v: S::V, sz: u32) {
        let z = self.s.eqk(v, 0);
        self.flag(ZF, z);
        let t = self.s.bit(v, (8 << sz) - 1);
        self.flag(SF, t);
    }
    /// V : parité (paire : 1), sur 8 ou 16 bits ; indéfinie sur 32.
    fn parity(&mut self, v: S::V, sz: u32) {
        if sz == 2 {
            return self.flagk(VF, 0);
        }
        let p = self.s.popcnt(v);
        let p = self.s.andk(p, 1);
        let p = self.s.not01(p);
        self.flag(VF, p);
    }
    fn add_flags(&mut self, a: S::V, b: S::V, c: Option<S::V>, sz: u32) -> S::V {
        let top = (8 << sz) - 1;
        let t = self.s.add(a, b);
        let t = match c {
            Some(c) => self.s.add(t, c),
            None => t,
        };
        let r = if sz < 2 { self.s.andk(t, mask(sz)) } else { t };
        let carry = if sz < 2 {
            self.s.bit(t, 8 << sz)
        } else {
            let lt = self.s.ltu(t, a);
            match c {
                Some(c) => {
                    let eq = self.s.eq(t, a);
                    let eq = self.s.and(eq, c);
                    self.s.or(lt, eq)
                }
                None => lt,
            }
        };
        self.arith(a, b, r, sz);
        let x = self.s.xor(a, r);
        let y = self.s.xor(b, r);
        let v = self.s.and(x, y);
        let v = self.s.bit(v, top);
        self.flag(VF, v);
        self.flagk(NF, 0);
        self.flag(CF, carry);
        r
    }
    fn sub_flags(&mut self, a: S::V, b: S::V, c: Option<S::V>, sz: u32) -> S::V {
        let top = (8 << sz) - 1;
        let t = self.s.sub(a, b);
        let t = match c {
            Some(c) => self.s.sub(t, c),
            None => t,
        };
        let r = if sz < 2 { self.s.andk(t, mask(sz)) } else { t };
        let carry = if sz < 2 {
            self.s.bit(t, 8 << sz)
        } else {
            let lt = self.s.ltu(a, b);
            match c {
                Some(c) => {
                    let eq = self.s.eq(a, b);
                    let eq = self.s.and(eq, c);
                    self.s.or(lt, eq)
                }
                None => lt,
            }
        };
        self.arith(a, b, r, sz);
        let x = self.s.xor(a, b);
        let y = self.s.xor(a, r);
        let v = self.s.and(x, y);
        let v = self.s.bit(v, top);
        self.flag(VF, v);
        self.flagk(NF, 1);
        self.flag(CF, carry);
        r
    }
    /// S, Z et H d'une addition ou d'une soustraction.
    fn arith(&mut self, a: S::V, b: S::V, r: S::V, sz: u32) {
        self.sz_flags(r, sz);
        // H est indéfini sur 32 bits.
        if sz == 2 {
            return self.flagk(HF, 0);
        }
        let h = self.s.xor(a, b);
        let h = self.s.xor(h, r);
        let h = self.s.bit(h, 4);
        self.flag(HF, h);
    }
    fn alu(&mut self, op: u32, a: S::V, b: S::V, sz: u32) -> Option<S::V> {
        Some(match op {
            0 => self.add_flags(a, b, None, sz),
            1 => {
                let c = self.s.get(CF);
                self.add_flags(a, b, Some(c), sz)
            }
            2 => self.sub_flags(a, b, None, sz),
            3 => {
                let c = self.s.get(CF);
                self.sub_flags(a, b, Some(c), sz)
            }
            4 | 5 | 6 => {
                let r = match op {
                    4 => self.s.and(a, b),
                    5 => self.s.xor(a, b),
                    _ => self.s.or(a, b),
                };
                self.sz_flags(r, sz);
                self.flagk(HF, (op == 4) as u32);
                self.parity(r, sz);
                self.flagk(NF, 0);
                self.flagk(CF, 0);
                r
            }
            _ => {
                self.sub_flags(a, b, None, sz);
                return None;
            }
        })
    }
    fn cond(&mut self, cc: u32) -> S::V {
        let v = match cc & 7 {
            0 => self.s.k(0),
            1 => {
                let (a, b) = (self.s.get(SF), self.s.get(VF));
                self.s.xor(a, b)
            }
            2 => {
                let (a, b) = (self.s.get(SF), self.s.get(VF));
                let t = self.s.xor(a, b);
                let z = self.s.get(ZF);
                self.s.or(t, z)
            }
            3 => {
                let (a, b) = (self.s.get(CF), self.s.get(ZF));
                self.s.or(a, b)
            }
            4 => self.s.get(VF),
            5 => self.s.get(SF),
            6 => self.s.get(ZF),
            _ => self.s.get(CF),
        };
        if cc & 8 != 0 {
            self.s.not01(v)
        } else {
            v
        }
    }
    /// INC et DEC de 1 à 8 ; drapeaux si `flags` (C inchangé).
    fn inc(&mut self, v: S::V, n: u32, dec: bool, sz: u32, flags: bool) -> S::V {
        let n = if n == 0 { 8 } else { n };
        let k = self.s.k(n);
        if !flags {
            return if dec { self.s.sub(v, k) } else { self.s.add(v, k) };
        }
        let c = self.s.get(CF);
        let r = if dec { self.sub_flags(v, k, None, sz) } else { self.add_flags(v, k, None, sz) };
        self.flag(CF, c);
        r
    }
    /// Décalages et rotations : `n` de 1 à 16.
    fn shift(&mut self, op: u32, a: S::V, n: S::V, sz: u32) -> S::V {
        let bits = 8u32 << sz;
        let m = mask(sz);
        let s = &mut *self.s;
        let nm1 = s.addk(n, u32::MAX);
        let (r, c) = match op {
            // RLC, RRC
            0 | 1 => {
                let k = s.andk(n, bits - 1);
                let full = s.k(bits);
                let other = s.sub(full, k);
                let other = s.andk(other, 31);
                let (l, rr) = if op == 0 { (k, other) } else { (other, k) };
                // n = 16 sur 8 ou 16 bits : tour complet (décalages de 0 et de `bits` positions).
                let x = s.shl(a, l);
                let y = s.shr(a, rr);
                let r = s.or(x, y);
                let r = s.andk(r, m);
                let c = if op == 0 { s.bit(r, 0) } else { s.bit(r, bits - 1) };
                (r, c)
            }
            // RL, RR : à travers C.
            2 | 3 if sz < 2 => {
                let w = bits + 1;
                let c = s.get(CF);
                let c = s.shlk(c, bits);
                let x = s.or(a, c);
                // Nombre de positions modulo 9 ou 17.
                let k = if sz == 0 {
                    let t = s.k(8);
                    let big = s.ltu(t, n);
                    let less = s.addk(n, 9u32.wrapping_neg());
                    s.select(big, less, n)
                } else {
                    n
                };
                let full = s.k(w);
                let other = s.sub(full, k);
                let (l, rr) = if op == 2 { (k, other) } else { (other, k) };
                let p = s.shl(x, l);
                let q = s.shr(x, rr);
                let t = s.or(p, q);
                let r = s.andk(t, m);
                let c = s.bit(t, bits);
                (r, c)
            }
            2 => {
                let c = s.get(CF);
                let p = s.shl(a, n);
                let q = s.shl(c, nm1);
                let k32 = s.k(32);
                let inv = s.sub(k32, n);
                let t = s.shrk(a, 1);
                let t = s.shr(t, inv);
                let r = s.or(p, q);
                let r = s.or(r, t);
                let c = s.shr(a, inv);
                let c = s.andk(c, 1);
                (r, c)
            }
            3 => {
                let c = s.get(CF);
                let k32 = s.k(32);
                let inv = s.sub(k32, n);
                let p = s.shr(a, n);
                let q = s.shl(c, inv);
                let t = s.shlk(a, 1);
                let t = s.shl(t, inv);
                let r = s.or(p, q);
                let r = s.or(r, t);
                let c = s.shr(a, nm1);
                let c = s.andk(c, 1);
                (r, c)
            }
            // SLA, SLL
            4 | 6 => {
                let t = s.shl(a, n);
                let c = if sz < 2 {
                    s.bit(t, bits)
                } else {
                    let k32 = s.k(32);
                    let inv = s.sub(k32, n);
                    let c = s.shr(a, inv);
                    s.andk(c, 1)
                };
                (s.andk(t, m), c)
            }
            // SRA
            5 => {
                let x = s.sext(a, bits);
                let c = s.sar(x, nm1);
                let c = s.andk(c, 1);
                let r = s.sar(x, n);
                (s.andk(r, m), c)
            }
            // SRL
            _ => {
                let c = s.shr(a, nm1);
                let c = s.andk(c, 1);
                (s.shr(a, n), c)
            }
        };
        self.sz_flags(r, sz);
        self.flagk(HF, 0);
        self.parity(r, sz);
        self.flagk(NF, 0);
        self.flag(CF, c);
        r
    }
    /// Opérations sur C : 0 ANDCF, 1 ORCF, 2 XORCF, 3 LDCF.
    fn carry_op(&mut self, op: u32, bit: S::V) {
        let c = self.s.get(CF);
        let r = match op {
            0 => self.s.and(c, bit),
            1 => self.s.or(c, bit),
            2 => self.s.xor(c, bit),
            _ => bit,
        };
        self.flag(CF, r);
    }
    /// Bit `n` de `v`, `n` calculé : 0 au-delà de la taille.
    fn bit_v(&mut self, v: S::V, n: S::V) -> S::V {
        let t = self.s.shr(v, n);
        self.s.andk(t, 1)
    }
    /// Z : complément du bit ; H = 1, N = 0 (S et V indéfinis : mis à 0).
    fn test_bit(&mut self, v: S::V, n: u32) {
        let t = self.s.bit(v, n);
        let z = self.s.not01(t);
        self.flag(ZF, z);
        self.flagk(HF, 1);
        self.flagk(NF, 0);
        self.flagk(SF, 0);
        self.flagk(VF, 0);
    }
    /// RES, SET, CHG, BIT, TSET dans l'ordre des codes ; rend la valeur à ranger.
    fn bit_op(&mut self, op: u32, v: S::V, n: u32) -> Option<S::V> {
        Some(match op {
            0 => self.s.andk(v, !(1 << n)),
            1 => {
                let k = self.s.k(1 << n);
                self.s.or(v, k)
            }
            2 => self.s.xork(v, 1 << n),
            3 => {
                self.test_bit(v, n);
                return None;
            }
            _ => {
                self.test_bit(v, n);
                let k = self.s.k(1 << n);
                self.s.or(v, k)
            }
        })
    }
    /// MUL, MULS, DIV, DIVS : `a` opérande double (ou simple pour les produits), résultat double.
    fn muldiv(&mut self, op: u32, a: S::V, b: S::V, sz: u32) -> S::V {
        let bits = 8 << sz;
        match op {
            0 => {
                let a = self.s.andk(a, mask(sz));
                self.s.mul(a, b)
            }
            1 => {
                let a = self.s.sext(a, bits);
                let b = self.s.sext(b, bits);
                self.s.mul(a, b)
            }
            _ => self.s.call(if op == 2 { C_DIV8 } else { C_DIVS8 } + sz, a, b),
        }
    }
    fn muldiv_done(&mut self, op: u32, sz: u32, extra: u32) {
        let st = [[11, 14], [9, 12], [15, 23], [18, 26]][op as usize][sz as usize];
        // Mesurés un peu plus lents que le manuel sur la console.
        let more = [[2, 10], [2, 8], [2, 12], [3, 12]][op as usize][sz as usize];
        self.done_more(st + extra, more);
    }

    // --- Sauts ---
    fn jump_to(&mut self, t: S::V, states: u32) {
        self.done(states);
        let n = self.taken();
        self.s.cycles(n);
        let t = self.addr(t);
        self.s.jump(t);
    }
    /// Saut conditionnel de `states.0` (pris) ou `states.1` états.
    fn jump_cc(&mut self, cc: u32, t: S::V, states: (u32, u32)) -> bool {
        match cc {
            0 => self.done(states.1),
            8 => {
                self.jump_to(t, states.0);
                return false;
            }
            _ => {
                let c = self.cond(cc);
                let t = self.addr(t);
                self.branch(c, t, states);
            }
        }
        true
    }
    /// Saut à `t` si `c` : chaque issue a ses états et sa lecture du programme.
    fn branch(&mut self, c: S::V, t: S::V, states: (u32, u32)) {
        let (mut yes, mut no) = (self.s.fetch().clone(), self.s.fetch().clone());
        let cost_yes = self.cost(&mut yes, states.0, 0) + self.taken();
        let cost_no = self.cost(&mut no, states.1, 0);
        self.s.set_fetch(yes);
        self.s.branch(c, cost_yes, t);
        self.s.set_fetch(no);
        self.s.cycles(cost_no);
    }
    /// Rien à faire si la condition est fausse ; le bloc finit dans les deux cas.
    fn unless(&mut self, cc: u32, states: (u32, u32)) -> bool {
        if cc == 0 {
            self.done(states.1);
            return true;
        }
        if cc != 8 {
            let c = self.cond(cc);
            let c = self.s.not01(c);
            // Accès comptés seulement si la condition est vraie.
            let (mut yes, mut no) = (self.s.fetch().clone(), self.s.fetch().clone());
            let cost_yes = self.cost(&mut yes, states.0, 0);
            let cost_no = self.cost(&mut no, states.1, 0) - 4 * self.accesses * is_cart(self.start) as u32;
            let k = self.s.k(self.pc);
            self.s.set_fetch(no);
            self.s.branch(c, cost_no, k);
            self.s.set_fetch(yes);
            self.s.cycles(cost_yes);
        } else {
            self.done(states.0);
        }
        false
    }
    fn swi(&mut self, n: u32) -> bool {
        self.accesses = 0;
        self.done(19);
        let pc = self.s.k(self.pc);
        self.push(2, pc);
        let sr = self.s.call(C_GET_F, pc, pc);
        self.push(1, sr);
        let nest = self.s.get(INTNEST);
        let nest = self.s.addk(nest, 1);
        let nest = self.s.andk(nest, 0xFFFF);
        self.s.set(INTNEST, nest);
        let v = self.s.k(0xFF_FF00 + 4 * n);
        let t = self.load(v, 2);
        let t = self.addr(t);
        self.s.jump(t);
        false
    }
    /// Code indéfini : interruption logicielle 2 (INTUNDEF).
    fn undefined(&mut self) -> bool {
        self.swi(2)
    }
}

/// Une instruction à `pc` : l'adresse de la suivante, et faux si elle termine le bloc.
pub fn step<S: Sem>(s: &mut S, pc: u32) -> (u32, bool) {
    let mut o = Op { s, start: pc, pc, ea_states: 0, accesses: 0 };
    let open = exec(&mut o);
    (o.pc, open)
}

fn exec<S: Sem>(o: &mut Op<S>) -> bool {
    let op = o.byte();
    match op {
        0x00 | 0x01 | 0x04 => {
            o.done(2);
            true
        }
        // PUSH SR, POP SR
        0x02 => {
            let z = o.s.k(0);
            let sr = o.s.call(C_GET_F, z, z);
            o.push(1, sr);
            o.done(3);
            true
        }
        0x03 => {
            let v = o.pop(1);
            o.done(4);
            o.s.call(C_SET_SR, v, v);
            false
        }
        0x05 => {
            o.done(6);
            o.s.halt();
            false
        }
        // EI #3 (DI : 7)
        0x06 => {
            let n = o.byte() & 7;
            o.done(if n == 7 { 4 } else { 3 });
            let k = o.s.k(n);
            o.s.set(IFF, k);
            false
        }
        // RETI
        0x07 => {
            o.accesses = 2;
            o.done(12);
            let sr = o.pop(1);
            let t = o.pop(2);
            let t = o.addr(t);
            o.s.call(C_RETI, sr, sr);
            o.s.jump(t);
            false
        }
        // LD (n),#
        0x08 | 0x0A => {
            let sz = op >> 1 & 1;
            let a = o.imm(1);
            let v = o.imm_sz(sz);
            let a = o.s.k(a);
            o.store(a, sz, v);
            o.done(5 + sz);
            true
        }
        0x09 | 0x0B => {
            let sz = op >> 1 & 1;
            let v = o.imm_sz(sz);
            o.push(sz, v);
            o.done(4 + sz);
            true
        }
        // INCF, DECF, LDF
        0x0C | 0x0D | 0x17 => {
            let b = match op {
                0x0C => o.s.bank() + 1,
                0x0D => o.s.bank() + 3,
                _ => o.byte() as usize,
            };
            o.done(2);
            o.s.set_bank(b & 3);
            true
        }
        0x0E | 0x0F => {
            let d = if op == 0x0F { o.imm(2) as i16 as u32 } else { 0 };
            o.accesses = 1;
            o.done(if op == 0x0F { 11 } else { 9 });
            let n = o.taken();
            o.s.cycles(n);
            let t = o.pop(2);
            if op == 0x0F {
                let sp = o.s.get(XSP);
                let sp = o.s.addk(sp, d);
                o.s.set(XSP, sp);
            }
            let t = o.addr(t);
            o.s.jump(t);
            false
        }
        // RCF, SCF, CCF, ZCF
        0x10..=0x13 => {
            match op {
                0x10 | 0x11 => {
                    o.flagk(CF, op & 1);
                    o.flagk(HF, 0);
                }
                0x12 => {
                    let c = o.s.get(CF);
                    let c = o.s.not01(c);
                    o.flag(CF, c);
                }
                _ => {
                    let z = o.s.get(ZF);
                    let z = o.s.not01(z);
                    o.flag(CF, z);
                }
            }
            o.flagk(HF, 0);
            o.flagk(NF, 0);
            o.done(2);
            true
        }
        0x14 => {
            let a = o.a();
            let v = o.rd(a, 0);
            o.push(0, v);
            o.done(3);
            true
        }
        0x15 => {
            let v = o.pop(0);
            let a = o.a();
            o.wr(a, 0, v);
            o.done(4);
            true
        }
        // EX F,F'
        0x16 => {
            let z = o.s.k(0);
            let f = o.s.call(C_GET_F, z, z);
            let alt = o.s.get(ALT);
            o.s.call(C_SET_F, alt, alt);
            let f = o.s.andk(f, 0xD7);
            o.s.set(ALT, f);
            o.done(2);
            true
        }
        0x18 => {
            let z = o.s.k(0);
            let f = o.s.call(C_GET_F, z, z);
            let f = o.s.andk(f, 0xFF);
            o.push(0, f);
            o.done(3);
            true
        }
        0x19 => {
            let v = o.pop(0);
            o.s.call(C_SET_F, v, v);
            o.done(4);
            true
        }
        0x1A | 0x1B => {
            let t = o.imm(op - 0x18);
            let t = o.s.k(t);
            o.jump_to(t, if op == 0x1A { 5 } else { 6 });
            false
        }
        0x1C | 0x1D | 0x1E => {
            let t = match op {
                0x1C => o.imm(2),
                0x1D => o.imm(3),
                _ => {
                    let d = o.imm(2) as i16 as u32;
                    o.pc.wrapping_add(d)
                }
            };
            o.accesses = 1;
            o.done(if op == 0x1C { 9 } else { 10 });
            let n = o.taken();
            o.s.cycles(n);
            let pc = o.s.k(o.pc);
            o.push(2, pc);
            let t = o.s.k(t & 0xFF_FFFF);
            o.s.jump(t);
            false
        }
        // Indéfini : appel du BIOS simulé, dans la zone du BIOS seulement.
        0x1F if o.start >= 0xFF_0000 => {
            let n = o.byte();
            o.done(2);
            let k = o.s.k(n);
            o.s.call(C_HLE, k, k);
            false
        }
        0x1F => o.undefined(),
        0x20..=0x27 | 0x30..=0x37 | 0x40..=0x47 => {
            let sz = (op >> 4) - 2;
            let v = o.imm_sz(sz);
            let r = o.cur(op & 7, sz);
            o.wr(r, sz, v);
            o.done([2, 3, 5][sz as usize]);
            true
        }
        0x28..=0x2F | 0x38..=0x3F => {
            let sz = (op >> 4) - 1;
            let r = o.cur(op & 7, sz);
            o.push_reg(r, sz);
            o.done(if sz == 1 { 3 } else { 5 });
            true
        }
        0x48..=0x4F | 0x58..=0x5F => {
            let sz = (op >> 4) - 3;
            let r = o.cur(op & 7, sz);
            o.pop_reg(r, sz);
            o.done(if sz == 1 { 4 } else { 6 });
            true
        }
        0x50..=0x57 => o.undefined(),
        // JR, JRL
        0x60..=0x7F => {
            let d = if op < 0x70 { o.imm(1) as i8 as u32 } else { o.imm(2) as i16 as u32 };
            let t = o.pc.wrapping_add(d) & 0xFF_FFFF;
            let t = o.s.k(t);
            o.jump_cc(op & 15, t, (5, 2))
        }
        // (R), (R+d8)
        0x80..=0xBF => {
            let r = o.cur(op & 7, 2);
            let mut a = o.rd(r, 2);
            if op & 8 != 0 {
                o.ea_states = 1;
                let d = o.imm(1) as i8 as u32;
                a = o.disp(a, d);
            }
            if op < 0xB0 {
                src(o, a, (op >> 4) - 8, op)
            } else {
                dst(o, a)
            }
        }
        0xF7 => {
            // LDX (n),#
            o.byte();
            let a = o.byte();
            o.byte();
            let v = o.byte();
            o.byte();
            let a = o.s.k(a);
            let v = o.s.k(v);
            o.store(a, 0, v);
            o.done(8);
            true
        }
        0xF8..=0xFF => o.swi(op & 7),
        _ => match op & 15 {
            7 if op < 0xF0 => {
                let sz = (op >> 4) - 12;
                let c = o.byte();
                let r = o.full(c, sz);
                o.ea_states = 1;
                reg(o, r, sz, Some(c))
            }
            8..=15 if op < 0xF0 => {
                let sz = (op >> 4) - 12;
                let r = o.cur(op & 7, sz);
                reg(o, r, sz, None)
            }
            m => match o.ea(m) {
                Some(a) if op < 0xF0 => src(o, a, (op >> 4) - 12, 0),
                Some(a) => dst(o, a),
                None => o.undefined(),
            },
        },
    }
}

/// Registre double des multiplications et divisions (code de trois bits).
fn double<S: Sem>(o: &Op<S>, n: u32, sz: u32) -> Reg {
    if sz == 0 {
        o.cur(n >> 1, 1)
    } else {
        o.cur(n, 2)
    }
}

/// Instructions « src » : opérande de taille `sz` en mémoire, à l'adresse `a`. `first` : premier octet du code.
fn src<S: Sem>(o: &mut Op<S>, a: S::V, sz: u32, first: u32) -> bool {
    let op = o.byte();
    match op {
        0x04 if sz < 2 => {
            let v = o.load(a, sz);
            o.push(sz, v);
            o.done(6);
            true
        }
        // RLD, RRD
        0x06 | 0x07 if sz == 0 => {
            let m = o.load(a, 0);
            let ra = o.a();
            let v = o.rd(ra, 0);
            let (lo, hi) = (o.s.andk(m, 15), o.s.shrk(m, 4));
            let vl = o.s.andk(v, 15);
            let vh = o.s.andk(v, 0xF0);
            let (na, nm) = if op == 6 {
                let t = o.s.shlk(lo, 4);
                (o.s.or(vh, hi), o.s.or(t, vl))
            } else {
                let t = o.s.shlk(vl, 4);
                (o.s.or(vh, lo), o.s.or(t, hi))
            };
            o.wr(ra, 0, na);
            o.store(a, 0, nm);
            o.sz_flags(na, 0);
            o.flagk(HF, 0);
            o.parity(na, 0);
            o.flagk(NF, 0);
            o.done(14);
            true
        }
        // LDI, LDIR, LDD, LDDR
        0x10..=0x13 if sz < 2 && first & 0xF8 & 0x88 == 0x80 => {
            let n = 1u32 << sz;
            let d = if op & 2 != 0 { n.wrapping_neg() } else { n };
            // XIX et XIY, ou XDE et XHL.
            let (rs, rd) = if first & 7 == 5 { (o.cur(5, 2), o.cur(4, 2)) } else { (o.cur(3, 2), o.cur(2, 2)) };
            let (vs, vd) = (o.rd(rs, 2), o.rd(rd, 2));
            o.s.quiet(true);
            let v = o.load(vs, sz);
            let nd = o.s.addk(vd, d);
            o.wr(rd, 2, nd);
            let ns = o.s.addk(vs, d);
            o.wr(rs, 2, ns);
            o.store(vd, sz, v);
            o.s.quiet(false);
            block_end(o, sz, None, Some(vs))
        }
        // CPI, CPIR, CPD, CPDR
        0x14..=0x17 if sz < 2 && first & 0xF8 & 0x88 == 0x80 => {
            let n = 1u32 << sz;
            let d = if op & 2 != 0 { n.wrapping_neg() } else { n };
            let rs = o.cur(first & 7, 2);
            let vs = o.rd(rs, 2);
            let v = o.load(vs, sz);
            let ns = o.s.addk(vs, d);
            let acc = if sz == 0 { o.a() } else { o.cur(0, 1) };
            let x = o.rd(acc, sz);
            let c = o.s.get(CF);
            o.sub_flags(x, v, None, sz);
            o.flag(CF, c);
            o.wr(rs, 2, ns);
            block_end(o, sz, Some(op & 1 != 0), None)
        }
        0x19 if sz < 2 => {
            let to = o.imm(2);
            let v = o.load(a, sz);
            let to = o.s.k(to);
            o.store(to, sz, v);
            o.done(8);
            true
        }
        0x20..=0x27 => {
            let v = o.load(a, sz);
            let r = o.cur(op & 7, sz);
            o.wr(r, sz, v);
            o.done(if sz == 2 { 6 } else { 4 });
            true
        }
        0x30..=0x37 if sz < 2 => {
            let v = o.load(a, sz);
            let r = o.cur(op & 7, sz);
            let w = o.rd(r, sz);
            o.store(a, sz, w);
            o.wr(r, sz, v);
            o.done(6);
            true
        }
        0x38..=0x3F if sz < 2 => {
            let i = o.imm_sz(sz);
            let v = o.load(a, sz);
            let r = o.alu(op & 7, v, i, sz);
            if let Some(r) = r {
                o.store(a, sz, r);
                o.done(7 + sz);
            } else {
                o.done(6);
            }
            true
        }
        0x40..=0x5F if sz < 2 => {
            let v = o.load(a, sz);
            let rr = double(o, op & 7, sz);
            let k = op >> 3 & 3;
            let c = o.cur(op & 7, sz);
            let x = if k < 2 { o.rd(c, sz) } else { o.rd(rr, sz + 1) };
            let r = o.muldiv(k, x, v, sz);
            o.wr(rr, sz + 1, r);
            o.muldiv_done(k, sz, [2, 2, 1, 1][k as usize]);
            true
        }
        0x60..=0x6F if sz < 2 => {
            let v = o.load(a, sz);
            let r = o.inc(v, op & 7, op & 8 != 0, sz, true);
            o.store(a, sz, r);
            o.done(6);
            true
        }
        0x78..=0x7F if sz < 2 => {
            let v = o.load(a, sz);
            let one = o.s.k(1);
            let r = o.shift(op & 7, v, one, sz);
            o.store(a, sz, r);
            o.done(6);
            true
        }
        0x80..=0xFF => {
            let v = o.load(a, sz);
            let r = o.cur(op & 7, sz);
            let w = o.rd(r, sz);
            let k = op >> 4 & 7;
            if op & 8 == 0 {
                if let Some(x) = o.alu(k, w, v, sz) {
                    o.wr(r, sz, x);
                }
                o.done(if sz == 2 { 6 } else { 4 });
            } else if let Some(x) = o.alu(k, v, w, sz) {
                o.store(a, sz, x);
                o.done(if sz == 2 { 10 } else { 6 });
            } else {
                o.done(6);
            }
            true
        }
        _ => o.undefined(),
    }
}

/// Fin des transferts et des recherches par bloc : BC, drapeau V, répétition (une itération par passage, pour
/// que les interruptions soient servies entre deux).
fn block_end<S: Sem>(o: &mut Op<S>, sz: u32, compare: Option<bool>, from: Option<S::V>) -> bool {
    let repeat = match compare {
        None => o.s.code(o.start + 1) & 1 != 0,
        Some(r) => r,
    };
    let bc = o.bc();
    let n = o.rd(bc, 1);
    let n = o.s.addk(n, 0xFFFF);
    let n = o.s.andk(n, 0xFFFF);
    o.wr(bc, 1, n);
    let z = o.s.eqk(n, 0);
    let more = o.s.not01(z);
    o.flag(VF, more);
    if compare.is_none() {
        o.flagk(HF, 0);
        o.flagk(NF, 0);
    }
    // Les durées de bloc comprennent déjà leurs accès ; la source en cartouche coûte 2 cycles par octet.
    o.accesses = 0;
    if let (Some(a), true) = (from, fetch_cost(o.start) != 0) {
        let a = o.addr(a);
        let t = o.s.addk(a, 0x20_0000u32.wrapping_neg());
        let k = o.s.k(0x20_0000);
        let cart = o.s.ltu(t, k);
        let n = o.s.shlk(cart, 1 + sz);
        o.s.cycles_v(n);
    }
    let one = if compare.is_none() { 7 } else { 6 };
    if !repeat {
        o.done(if compare.is_none() { 8 } else { 6 });
        return true;
    }
    // 7n + 1 (ou 6n + 1) états ; le transfert occupe le bus, la file se vide.
    o.done(one);
    let f = o.s.fetch();
    f.debt = 0;
    f.full = true;
    let again = match compare {
        None => more,
        Some(_) => {
            let f = o.s.get(ZF);
            let f = o.s.not01(f);
            o.s.and(more, f)
        }
    };
    let k = o.s.k(o.start);
    o.s.branch(again, 0, k);
    o.s.cycles(2);
    true
}

/// Instructions « dst » : `a` adresse de la destination.
fn dst<S: Sem>(o: &mut Op<S>, a: S::V) -> bool {
    let op = o.byte();
    match op {
        0x00 | 0x02 => {
            let sz = op >> 1;
            let v = o.imm_sz(sz);
            o.store(a, sz, v);
            o.done(5 + sz);
            true
        }
        0x04 | 0x06 => {
            let sz = op >> 1 & 1;
            let v = o.pop(sz);
            o.store(a, sz, v);
            o.done(7);
            true
        }
        0x14 | 0x16 => {
            let sz = op >> 1 & 1;
            let from = o.imm(2);
            let from = o.s.k(from);
            let v = o.load(from, sz);
            o.store(a, sz, v);
            o.done(8);
            true
        }
        // LDA
        0x20..=0x27 | 0x30..=0x37 => {
            let sz = (op >> 4) - 1;
            let r = o.cur(op & 7, sz);
            o.wr(r, sz, a);
            o.done(4);
            true
        }
        0x28..=0x2B => {
            let v = o.load(a, 0);
            let ra = o.a();
            let ra = o.rd(ra, 0);
            let n = o.s.andk(ra, 7);
            let old = o.s.get(CF);
            let b = o.bit_v(v, n);
            o.carry_op(op & 3, b);
            let new = o.s.get(CF);
            let none = o.s.bit(ra, 3);
            let k = o.s.select(none, old, new);
            o.flag(CF, k);
            o.done(6);
            true
        }
        // STCF A,(mem)
        0x2C => {
            let v = o.load(a, 0);
            let ra = o.a();
            let ra = o.rd(ra, 0);
            let n = o.s.andk(ra, 7);
            let r = put_bit(o, v, n);
            let none = o.s.bit(ra, 3);
            let r = o.s.select(none, v, r);
            o.store(a, 0, r);
            o.done(7);
            true
        }
        0x40..=0x47 | 0x50..=0x57 | 0x60..=0x67 => {
            let sz = (op >> 4) - 4;
            let r = o.cur(op & 7, sz);
            let v = o.rd(r, sz);
            o.store(a, sz, v);
            o.done(if sz == 2 { 6 } else { 4 });
            true
        }
        0x80..=0x9F => {
            let v = o.load(a, 0);
            let b = o.s.bit(v, op & 7);
            o.carry_op(op >> 3 & 3, b);
            o.done(6);
            true
        }
        0xA0..=0xA7 => {
            let v = o.load(a, 0);
            let n = o.s.k(op & 7);
            let r = put_bit(o, v, n);
            o.store(a, 0, r);
            o.done(7);
            true
        }
        // TSET, RES, SET, CHG, BIT
        0xA8..=0xCF => {
            let v = o.load(a, 0);
            let k = match op >> 3 {
                0x15 => 4,
                0x16 => 0,
                0x17 => 1,
                0x18 => 2,
                _ => 3,
            };
            match o.bit_op(k, v, op & 7) {
                Some(r) => {
                    o.store(a, 0, r);
                    o.done(7);
                }
                None => o.done(6),
            }
            true
        }
        0xD0..=0xDF => o.jump_cc(op & 15, a, (7, 4)),
        0xE0..=0xEF => {
            o.accesses = 1;
            if o.unless(op & 15, (12, 4)) {
                return true;
            }
            let n = o.taken();
            o.s.cycles(n);
            let pc = o.s.k(o.pc);
            o.push(2, pc);
            let t = o.addr(a);
            o.s.jump(t);
            false
        }
        0xF0..=0xFF => {
            o.accesses = 1;
            if o.unless(op & 15, (12, 4)) {
                return true;
            }
            let n = o.taken();
            o.s.cycles(n);
            let t = o.pop(2);
            let t = o.addr(t);
            o.s.jump(t);
            false
        }
        _ => o.undefined(),
    }
}

/// Bit `n` de `v` remplacé par C.
fn put_bit<S: Sem>(o: &mut Op<S>, v: S::V, n: S::V) -> S::V {
    let one = o.s.k(1);
    let m = o.s.shl(one, n);
    let inv = o.s.xork(m, u32::MAX);
    let v = o.s.and(v, inv);
    let c = o.s.get(CF);
    let c = o.s.shl(c, n);
    o.s.or(v, c)
}

/// Moitié basse d'un registre (EXTZ, EXTS).
fn half<S: Sem>(o: &Op<S>, r: Reg, code: Option<u32>, sz: u32) -> Reg {
    code.map_or(r, |c| o.full(c, sz - 1))
}

/// Instructions « reg » : registre `r` de taille `sz` ; `code` : code complet du registre, s'il est donné.
fn reg<S: Sem>(o: &mut Op<S>, r: Reg, sz: u32, code: Option<u32>) -> bool {
    let first = if code.is_some() { o.s.code(o.start + 1) as u32 } else { o.s.code(o.start) as u32 & 7 };
    let op = o.byte();
    let bits = 8u32 << sz;
    match op {
        0x03 => {
            let v = o.imm_sz(sz);
            o.wr(r, sz, v);
            o.done([3, 4, 6][sz as usize]);
        }
        0x04 => {
            o.push_reg(r, sz);
            o.done([4, 4, 6][sz as usize]);
        }
        0x05 => {
            o.pop_reg(r, sz);
            o.done([5, 5, 7][sz as usize]);
        }
        0x06 if sz < 2 => {
            let v = o.rd(r, sz);
            let v = o.s.xork(v, mask(sz));
            o.wr(r, sz, v);
            o.flagk(HF, 1);
            o.flagk(NF, 1);
            o.done(2);
        }
        0x07 if sz < 2 => {
            let v = o.rd(r, sz);
            let z = o.s.k(0);
            let v = o.sub_flags(z, v, None, sz);
            o.wr(r, sz, v);
            o.done(2);
        }
        0x08..=0x0B if sz < 2 => {
            let i = o.imm_sz(sz);
            let rr = match code {
                Some(c) => o.full(c, sz + 1),
                None => double(o, first, sz),
            };
            let k = op & 3;
            let x = if k < 2 { o.rd(r, sz) } else { o.rd(rr, sz + 1) };
            let v = o.muldiv(k, x, i, sz);
            o.wr(rr, sz + 1, v);
            o.muldiv_done(k, sz, [1, 1, 0, 0][k as usize]);
        }
        0x0C if sz == 2 => {
            let d = o.imm(2) as i16 as u32;
            o.push_reg(r, 2);
            let sp = o.s.get(XSP);
            o.wr(r, 2, sp);
            let sp = o.s.get(XSP);
            let sp = o.s.addk(sp, d);
            o.s.set(XSP, sp);
            o.done(8);
        }
        0x0D if sz == 2 => {
            let v = o.rd(r, 2);
            o.s.set(XSP, v);
            o.pop_reg(r, 2);
            o.done(7);
        }
        0x0E | 0x0F if sz == 1 => {
            let v = o.rd(r, 1);
            let a = o.a();
            let old = o.rd(a, 0);
            let n = o.s.call(if op == 0x0E { C_BS1F } else { C_BS1B }, v, old);
            o.wr(a, 0, n);
            o.done(3);
        }
        0x10 if sz == 0 => {
            let v = o.rd(r, 0);
            let v = o.s.call(C_DAA, v, v);
            o.wr(r, 0, v);
            o.done(6);
        }
        0x12 if sz > 0 => {
            let h = half(o, r, code, sz);
            let v = o.rd(h, sz - 1);
            o.wr(r, sz, v);
            o.done(3);
        }
        0x13 if sz > 0 => {
            let h = half(o, r, code, sz);
            let v = o.rd(h, sz - 1);
            let v = o.s.sext(v, bits / 2);
            o.wr(r, sz, v);
            o.done(3);
        }
        0x14 if sz > 0 => {
            let v = o.rd(r, sz);
            let b = o.s.andk(v, 1);
            let v = o.s.add(v, b);
            o.wr(r, sz, v);
            o.done(4);
        }
        0x16 if sz == 1 => {
            let v = o.rd(r, 1);
            let v = o.s.call(C_MIRR, v, v);
            o.wr(r, 1, v);
            o.done(3);
        }
        // MULA rr
        0x19 if sz == 1 => {
            let rr = match code {
                Some(c) => o.full(c, 2),
                None => o.cur(first, 2),
            };
            let (de, hl) = (o.cur(2, 2), o.cur(3, 2));
            let a = o.rd(de, 2);
            let x = o.load(a, 1);
            let a = o.rd(hl, 2);
            let y = o.load(a, 1);
            let (x, y) = (o.s.sext(x, 16), o.s.sext(y, 16));
            let p = o.s.mul(x, y);
            let v = o.rd(rr, 2);
            let v = o.s.call(C_MULA, v, p);
            o.wr(rr, 2, v);
            let back = o.rd(rr, 2);
            o.sz_flags(back, 2);
            let h = o.rd(hl, 2);
            let h = o.s.addk(h, 2u32.wrapping_neg());
            o.wr(hl, 2, h);
            o.done(19);
        }
        0x1C if sz < 2 => {
            let d = o.imm(1) as i8 as u32;
            let v = o.rd(r, sz);
            let v = o.s.addk(v, u32::MAX);
            let v = o.s.andk(v, mask(sz));
            o.wr(r, sz, v);
            let z = o.s.eqk(v, 0);
            let nz = o.s.not01(z);
            let t = o.pc.wrapping_add(d) & 0xFF_FFFF;
            let t = o.s.k(t);
            o.branch(nz, t, (6, 4));
        }
        // ANDCF, ORCF, XORCF, LDCF, STCF
        0x20..=0x24 | 0x28..=0x2C if sz < 2 => {
            let store = op & 7 == 4;
            let (n, none) = if op & 8 == 0 {
                let n = o.byte() & 15;
                // STCF sur un bit de 8 à 15 d'un octet : rien ne change ; les autres le réduisent.
                let skip = store && n >= bits;
                (o.s.k(n & (bits - 1)), skip.then(|| o.s.k(1)))
            } else {
                let a = o.a();
                let a = o.rd(a, 0);
                let none = (sz == 0).then(|| o.s.bit(a, 3));
                (o.s.andk(a, bits - 1), none)
            };
            let v = o.rd(r, sz);
            if store {
                let w = put_bit(o, v, n);
                let w = match none {
                    Some(c) => o.s.select(c, v, w),
                    None => w,
                };
                o.wr(r, sz, w);
            } else {
                let old = o.s.get(CF);
                let b = o.bit_v(v, n);
                o.carry_op(op & 7, b);
                if let Some(c) = none {
                    let new = o.s.get(CF);
                    let k = o.s.select(c, old, new);
                    o.flag(CF, k);
                }
            }
            o.done(3);
        }
        0x2E | 0x2F => {
            let cr = o.byte();
            let i = (cr >> 2 & 3) as usize;
            let shift = match sz {
                0 => (cr & 3) * 8,
                1 => (cr & 2) * 8,
                _ => 0,
            };
            let c = match cr {
                _ if sz == 2 && cr & 2 != 0 => Reg { slot: NONE, shift: 0 },
                0x00..=0x0F => Reg { slot: DMAS + i, shift },
                0x10..=0x1F => Reg { slot: DMAD + i, shift },
                0x20..=0x2F => Reg { slot: DMAC + i, shift },
                0x3C..=0x3D => Reg { slot: INTNEST, shift: (cr & 1) * 8 * (sz == 0) as u32 },
                _ => Reg { slot: NONE, shift: 0 },
            };
            if op == 0x2E {
                let v = o.rd(r, sz);
                o.wr(c, sz, v);
            } else {
                let v = o.rd(c, sz);
                o.wr(r, sz, v);
            }
            o.done(3);
        }
        // RES, SET, CHG, BIT, TSET
        0x30..=0x34 if sz < 2 => {
            let n = o.byte() & 15;
            let v = o.rd(r, sz);
            let k = op & 7;
            // Bit 8 à 15 d'un octet : 0 pour BIT, numéro réduit pour les autres.
            let n = if k == 3 { n } else { n & (bits - 1) };
            if let Some(w) = o.bit_op(k, v, n) {
                o.wr(r, sz, w);
            }
            o.done(if k == 4 { 4 } else { 3 });
        }
        // MINC, MDEC
        0x38 | 0x39 | 0x3A | 0x3C | 0x3D | 0x3E if sz == 1 => {
            let n = 1u32 << (op & 3);
            let m = o.imm(2);
            let v = o.rd(r, 1);
            let dec = op & 4 != 0;
            // Immédiat : modulo moins le pas.
            let low = o.s.andk(v, m.wrapping_add(n).wrapping_sub(1));
            let edge = o.s.eqk(low, if dec { 0 } else { m });
            let (plain, wrap) = if dec { (n.wrapping_neg(), m) } else { (n, m.wrapping_neg()) };
            let p = o.s.addk(v, plain);
            let w = o.s.addk(v, wrap);
            let v = o.s.select(edge, w, p);
            o.wr(r, 1, v);
            o.done(if dec { 4 } else { 5 });
        }
        0x40..=0x5F if sz < 2 => {
            let v = o.rd(r, sz);
            let rr = double(o, op & 7, sz);
            let k = op >> 3 & 3;
            let c = o.cur(op & 7, sz);
            let x = if k < 2 { o.rd(c, sz) } else { o.rd(rr, sz + 1) };
            let v = o.muldiv(k, x, v, sz);
            o.wr(rr, sz + 1, v);
            o.muldiv_done(k, sz, 0);
        }
        0x60..=0x6F => {
            let v = o.rd(r, sz);
            let v = o.inc(v, op & 7, op & 8 != 0, sz, sz == 0);
            o.wr(r, sz, v);
            o.done(2);
        }
        0x70..=0x7F if sz < 2 => {
            let c = o.cond(op & 15);
            o.wr(r, sz, c);
            o.done(2);
        }
        0x88..=0x8F => {
            let v = o.rd(r, sz);
            let c = o.cur(op & 7, sz);
            o.wr(c, sz, v);
            o.done(2);
        }
        0x98..=0x9F => {
            let c = o.cur(op & 7, sz);
            let v = o.rd(c, sz);
            o.wr(r, sz, v);
            o.done(2);
        }
        0xA8..=0xAF => {
            let v = o.s.k(op & 7);
            o.wr(r, sz, v);
            o.done(2);
        }
        0xB8..=0xBF if sz < 2 => {
            let c = o.cur(op & 7, sz);
            let (x, y) = (o.rd(c, sz), o.rd(r, sz));
            o.wr(r, sz, x);
            o.wr(c, sz, y);
            o.done(3);
        }
        0xC8..=0xCF => {
            let i = o.imm_sz(sz);
            let v = o.rd(r, sz);
            if let Some(w) = o.alu(op & 7, v, i, sz) {
                o.wr(r, sz, w);
            }
            o.done([3, 4, 6][sz as usize]);
        }
        0xD8..=0xDF if sz < 2 => {
            let i = o.s.k(op & 7);
            let v = o.rd(r, sz);
            o.alu(7, v, i, sz);
            o.done(2);
        }
        0xE8..=0xEF => {
            let n = o.byte() & 15;
            let n = if n == 0 { 16 } else { n };
            let v = o.rd(r, sz);
            let k = o.s.k(n);
            let w = o.shift(op & 7, v, k, sz);
            o.wr(r, sz, w);
            o.done(3 + n / 4);
        }
        0xF8..=0xFF => {
            let a = o.a();
            let n = o.rd(a, 0);
            let n = o.s.addk(n, 15);
            let n = o.s.andk(n, 15);
            let n = o.s.addk(n, 1);
            let v = o.rd(r, sz);
            let w = o.shift(op & 7, v, n, sz);
            o.wr(r, sz, w);
            o.done(3);
            let t = o.s.shrk(n, 2);
            let t = o.s.shlk(t, 1);
            o.s.cycles_v(t);
        }
        0x80..=0x87 | 0x90..=0x97 | 0xA0..=0xA7 | 0xB0..=0xB7 | 0xC0..=0xC7 | 0xD0..=0xD7 | 0xE0..=0xE7 | 0xF0..=0xF7 => {
            let v = o.rd(r, sz);
            let c = o.cur(op & 7, sz);
            let w = o.rd(c, sz);
            if let Some(x) = o.alu(op >> 4 & 7, w, v, sz) {
                o.wr(c, sz, x);
            }
            o.done(2);
        }
        _ => return o.undefined(),
    }
    true
}

/// Opérations concrètes.
pub fn call(f: u32, st: &mut State, a: u32, b: u32) -> u32 {
    match f {
        C_DIV8 => div(st, a & 0xFFFF, b, 8),
        C_DIV16 => div(st, a, b, 16),
        C_DIVS8 => divs(st, a as i16 as i64, b as i8 as i64, a & 0xFFFF, 8),
        C_DIVS16 => divs(st, a as i32 as i64, b as i16 as i64, a, 16),
        C_BS1F | C_BS1B => {
            st.r[VF] = (a == 0) as u32;
            match (a, f) {
                (0, _) => b,
                (_, C_BS1F) => a.trailing_zeros(),
                _ => 31 - a.leading_zeros(),
            }
        }
        C_MIRR => (a as u16).reverse_bits() as u32,
        C_DAA => {
            let (c, h, n) = (st.r[CF] != 0, st.r[HF] != 0, st.r[NF] != 0);
            let mut fix = 0;
            if h || a & 15 > 9 {
                fix |= 6;
            }
            if c || a > 0x99 {
                fix |= 0x60;
            }
            let r = if n { a.wrapping_sub(fix) } else { a + fix } & 0xFF;
            st.r[CF] = (c || if n { r > a } else { r < a }) as u32;
            st.r[HF] = (a ^ r) >> 4 & 1;
            st.r[SF] = r >> 7;
            st.r[ZF] = (r == 0) as u32;
            st.r[VF] = (r.count_ones() & 1) ^ 1;
            r
        }
        C_MULA => {
            let r = a.wrapping_add(b);
            st.r[SF] = r >> 31;
            st.r[ZF] = (r == 0) as u32;
            st.r[VF] = ((a ^ r) & (b ^ r)) >> 31;
            r
        }
        C_GET_F => st.sr(),
        C_SET_F => {
            st.set_f(a);
            0
        }
        C_SET_SR => {
            st.set_sr(a);
            0
        }
        C_RETI => {
            st.set_sr(a);
            st.r[INTNEST] = st.r[INTNEST].wrapping_sub(1) & 0xFFFF;
            0
        }
        _ => 0,
    }
}

fn div(st: &mut State, a: u32, b: u32, bits: u32) -> u32 {
    let m = (1u32 << bits) - 1;
    if b == 0 {
        st.r[VF] = 1;
        return (a << bits) | ((a >> bits) ^ m);
    }
    let (q, r) = (a / b, a % b);
    st.r[VF] = (q > m) as u32;
    (q & m) | (r & m) << bits
}

fn divs(st: &mut State, a: i64, b: i64, raw: u32, bits: u32) -> u32 {
    let m = (1u32 << bits) - 1;
    if b == 0 {
        st.r[VF] = 1;
        return (raw << bits) | ((raw >> bits) ^ m);
    }
    let (q, r) = (a / b, a % b);
    let max = 1i64 << (bits - 1);
    st.r[VF] = (q >= max || q < -max) as u32;
    (q as u32 & m) | (r as u32 & m) << bits
}
