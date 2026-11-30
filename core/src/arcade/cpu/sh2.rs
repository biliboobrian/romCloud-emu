//! Hitachi SH-2 : jeu d'instructions entier. Un branchement retardé et l'instruction qui le suit sont traduits
//! ensemble. Durées approchées (un cycle par instruction, davantage pour les multiplications et les sauts).
use super::sem::{Host, Interp, Isa, Sem, State};

pub const R: usize = 0;
pub const T: usize = 16;
pub const S: usize = 17;
pub const Q: usize = 18;
pub const M: usize = 19;
/// Masque d'interruption (0 à 15).
pub const IMASK: usize = 20;
pub const GBR: usize = 21;
pub const VBR: usize = 22;
pub const MACH: usize = 23;
pub const MACL: usize = 24;
pub const PR: usize = 25;

/// Espace d'adresses vu par les tables de pages : 29 bits.
pub const ADDR_MASK: u32 = 0x1FFF_FFFF;

pub struct Sh2;

struct Cpu<'a, X: Sem> {
    s: &'a mut X,
    pc: u32,
    /// Instruction placée après un branchement retardé.
    slot: bool,
}

fn op_at<X: Sem>(s: &mut X, pc: u32) -> u32 {
    (s.code(pc) as u32) << 8 | s.code(pc.wrapping_add(1)) as u32
}

impl<X: Sem> Cpu<'_, X> {
    fn rd(&mut self, a: X::V, n: u32) -> X::V {
        let a = self.s.andk(a, ADDR_MASK);
        self.s.read_be(a, n)
    }
    fn rds(&mut self, a: X::V, n: u32) -> X::V {
        let v = self.rd(a, n);
        if n == 4 {
            v
        } else {
            self.s.sext(v, n * 8)
        }
    }
    fn wr(&mut self, a: X::V, v: X::V, n: u32) {
        let a = self.s.andk(a, ADDR_MASK);
        self.s.write_be(a, v, n)
    }
    fn push(&mut self, r: usize, v: X::V) {
        let a = self.s.get(r);
        let a = self.s.addk(a, (-4i32) as u32);
        self.wr(a, v, 4);
        self.s.set(r, a);
    }
    fn pop(&mut self, r: usize) -> X::V {
        let a = self.s.get(r);
        let v = self.rd(a, 4);
        let n = self.s.addk(a, 4);
        self.s.set(r, n);
        v
    }
    fn sr(&mut self) -> X::V {
        let mut v = self.s.get(IMASK);
        v = self.s.shlk(v, 4);
        for (r, b) in [(T, 0), (S, 1), (Q, 8), (M, 9)] {
            let f = self.s.get(r);
            let f = self.s.shlk(f, b);
            v = self.s.or(v, f);
        }
        v
    }
    fn set_sr(&mut self, v: X::V) {
        for (r, b) in [(T, 0), (S, 1), (Q, 8), (M, 9)] {
            let f = self.s.bit(v, b);
            self.s.set(r, f);
        }
        let i = self.s.shrk(v, 4);
        let i = self.s.andk(i, 15);
        self.s.set(IMASK, i);
    }
    fn set_t(&mut self, v: X::V) {
        self.s.set(T, v);
    }
    /// Exécute l'instruction du créneau de retard (PC de la suivante).
    fn delay(&mut self) {
        let op = op_at(self.s, self.pc);
        let mut c = Cpu { s: &mut *self.s, pc: self.pc.wrapping_add(2), slot: true };
        c.s.cycles(1);
        c.exec(op);
        self.pc = self.pc.wrapping_add(2);
    }
    fn delayed_jump(&mut self, to: X::V) -> bool {
        // La cible est calculée avant le créneau, qui peut changer les registres.
        if self.slot {
            return true;
        }
        self.delay();
        self.s.cycles(1);
        self.s.jump(to);
        false
    }
    fn cmp(&mut self, n: X::V, m: X::V, signed: bool, strict: bool) {
        // n > m (strict), n >= m.
        let t = match (signed, strict) {
            (true, true) => self.s.lts(m, n),
            (false, true) => self.s.ltu(m, n),
            (true, false) => {
                let t = self.s.lts(n, m);
                self.s.not01(t)
            }
            _ => {
                let t = self.s.ltu(n, m);
                self.s.not01(t)
            }
        };
        self.set_t(t);
    }

    /// Vrai si le bloc continue.
    fn exec(&mut self, op: u32) -> bool {
        let n = (op >> 8 & 15) as usize;
        let m = (op >> 4 & 15) as usize;
        let i8_ = op & 0xFF;
        let si8 = op as u8 as i8 as u32;
        match op >> 12 {
            0x0 => match op & 0xF {
                0x2 => {
                    let v = match op >> 4 & 3 {
                        0 => self.sr(),
                        1 => self.s.get(GBR),
                        _ => self.s.get(VBR),
                    };
                    self.s.set(n, v);
                }
                0x3 => {
                    // BSRF, BRAF.
                    let r = self.s.get(n);
                    let to = self.s.addk(r, self.pc.wrapping_add(2));
                    if op & 0x20 == 0 {
                        let ret = self.s.k(self.pc.wrapping_add(2));
                        self.s.set(PR, ret);
                    }
                    return self.delayed_jump(to);
                }
                0x4 | 0x5 | 0x6 => {
                    let size = 1 << (op & 3);
                    let (a, b) = (self.s.get(0), self.s.get(n));
                    let a = self.s.add(a, b);
                    let v = self.s.get(m);
                    self.wr(a, v, size);
                }
                0x7 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let v = self.s.mul(a, b);
                    self.s.set(MACL, v);
                    self.s.cycles(1);
                }
                0x8 => match op >> 4 & 3 {
                    0 => {
                        let z = self.s.k(0);
                        self.set_t(z);
                    }
                    1 => {
                        let o = self.s.k(1);
                        self.set_t(o);
                    }
                    _ => {
                        let z = self.s.k(0);
                        self.s.set(MACH, z);
                        self.s.set(MACL, z);
                    }
                },
                0x9 => match op >> 4 & 3 {
                    0 => {}
                    1 => {
                        let z = self.s.k(0);
                        for r in [T, Q, M] {
                            self.s.set(r, z);
                        }
                    }
                    _ => {
                        let t = self.s.get(T);
                        self.s.set(n, t);
                    }
                },
                0xA => {
                    let v = self.s.get([MACH, MACL, PR, PR][(op >> 4 & 3) as usize]);
                    self.s.set(n, v);
                }
                0xB => match op >> 4 & 3 {
                    0 => {
                        let pr = self.s.get(PR);
                        return self.delayed_jump(pr);
                    }
                    1 => {
                        self.s.cycles(2);
                        self.s.halt();
                        return false;
                    }
                    _ => {
                        let pc = self.pop(15);
                        let sr = self.pop(15);
                        self.set_sr(sr);
                        self.s.cycles(2);
                        return self.delayed_jump(pc);
                    }
                },
                0xC | 0xD | 0xE => {
                    let size = 1 << (op & 3);
                    let (a, b) = (self.s.get(0), self.s.get(m));
                    let a = self.s.add(a, b);
                    let v = self.rds(a, size);
                    self.s.set(n, v);
                }
                0xF => self.mac(n, m, 4),
                _ => return self.illegal(),
            },
            0x1 => {
                let b = self.s.get(n);
                let a = self.s.addk(b, (op & 15) * 4);
                let v = self.s.get(m);
                self.wr(a, v, 4);
            }
            0x2 => match op & 0xF {
                0..=2 => {
                    let a = self.s.get(n);
                    let v = self.s.get(m);
                    self.wr(a, v, 1 << (op & 3));
                }
                4..=6 => {
                    let size = 1 << (op & 3);
                    let v = self.s.get(m);
                    let a = self.s.get(n);
                    let a = self.s.addk(a, (size as u32).wrapping_neg());
                    self.wr(a, v, size);
                    self.s.set(n, a);
                }
                7 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let q = self.s.bit(a, 31);
                    let mm = self.s.bit(b, 31);
                    self.s.set(Q, q);
                    self.s.set(M, mm);
                    let t = self.s.xor(q, mm);
                    self.set_t(t);
                }
                8 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let t = self.s.and(a, b);
                    let t = self.s.eqk(t, 0);
                    self.set_t(t);
                }
                k @ 9..=11 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let v = match k {
                        9 => self.s.and(a, b),
                        10 => self.s.xor(a, b),
                        _ => self.s.or(a, b),
                    };
                    self.s.set(n, v);
                }
                12 => {
                    // CMP/STR : un octet égal.
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let x = self.s.xor(a, b);
                    let mut t = self.s.k(0);
                    for i in 0..4 {
                        let y = self.s.shrk(x, 8 * i);
                        let y = self.s.andk(y, 0xFF);
                        let e = self.s.eqk(y, 0);
                        t = self.s.or(t, e);
                    }
                    self.set_t(t);
                }
                13 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let h = self.s.shlk(b, 16);
                    let l = self.s.shrk(a, 16);
                    let v = self.s.or(h, l);
                    self.s.set(n, v);
                }
                14 | 15 => {
                    let (a, b) = (self.s.get(n), self.s.get(m));
                    let (a, b) = if op & 1 != 0 { (self.s.sext(a, 16), self.s.sext(b, 16)) } else { (self.s.andk(a, 0xFFFF), self.s.andk(b, 0xFFFF)) };
                    let v = self.s.mul(a, b);
                    self.s.set(MACL, v);
                }
                _ => return self.illegal(),
            },
            0x3 => {
                let (a, b) = (self.s.get(n), self.s.get(m));
                match op & 0xF {
                    0 => {
                        let t = self.s.eq(a, b);
                        self.set_t(t);
                    }
                    2 => self.cmp(a, b, false, false),
                    3 => self.cmp(a, b, true, false),
                    6 => self.cmp(a, b, false, true),
                    7 => self.cmp(a, b, true, true),
                    4 => {
                        // DIV1.
                        let (q0, mm, t0) = (self.s.get(Q), self.s.get(M), self.s.get(T));
                        let top = self.s.bit(a, 31);
                        let sh = self.s.shlk(a, 1);
                        let x = self.s.or(sh, t0);
                        // Rm est lu après le décalage de Rn.
                        let b = if n == m { x } else { b };
                        let same = self.s.eq(q0, mm);
                        let sub = self.s.sub(x, b);
                        let add = self.s.add(x, b);
                        let borrow = self.s.ltu(x, b);
                        let carry = self.s.ltu(add, x);
                        let r = self.s.select(same, sub, add);
                        let cb = self.s.select(same, borrow, carry);
                        self.s.set(n, r);
                        let q = self.s.xor(top, mm);
                        let q = self.s.xor(q, cb);
                        self.s.set(Q, q);
                        let t = self.s.eq(q, mm);
                        self.set_t(t);
                    }
                    5 | 13 => {
                        let (h, l) = self.s.mul_wide(a, b, op & 8 != 0);
                        self.s.set(MACH, h);
                        self.s.set(MACL, l);
                        self.s.cycles(1);
                    }
                    8 => {
                        let v = self.s.sub(a, b);
                        self.s.set(n, v);
                    }
                    10 => {
                        let t = self.s.get(T);
                        let x = self.s.sub(a, b);
                        let v = self.s.sub(x, t);
                        let c1 = self.s.ltu(a, b);
                        let c2 = self.s.ltu(x, t);
                        let c = self.s.or(c1, c2);
                        self.s.set(n, v);
                        self.set_t(c);
                    }
                    11 => {
                        let v = self.s.sub(a, b);
                        let x = self.s.xor(a, b);
                        let y = self.s.xor(a, v);
                        let o = self.s.and(x, y);
                        let o = self.s.bit(o, 31);
                        self.s.set(n, v);
                        self.set_t(o);
                    }
                    12 => {
                        let v = self.s.add(a, b);
                        self.s.set(n, v);
                    }
                    14 => {
                        let t = self.s.get(T);
                        let x = self.s.add(a, b);
                        let v = self.s.add(x, t);
                        let c1 = self.s.ltu(x, a);
                        let c2 = self.s.ltu(v, x);
                        let c = self.s.or(c1, c2);
                        self.s.set(n, v);
                        self.set_t(c);
                    }
                    15 => {
                        let v = self.s.add(a, b);
                        let x = self.s.xor(a, v);
                        let y = self.s.xor(b, v);
                        let o = self.s.and(x, y);
                        let o = self.s.bit(o, 31);
                        self.s.set(n, v);
                        self.set_t(o);
                    }
                    _ => return self.illegal(),
                }
            }
            0x4 => return self.group4(op, n, m),
            0x5 => {
                let b = self.s.get(m);
                let a = self.s.addk(b, (op & 15) * 4);
                let v = self.rd(a, 4);
                self.s.set(n, v);
            }
            0x6 => match op & 0xF {
                k @ (0..=2 | 4..=6) => {
                    let size = 1 << (k & 3);
                    let a = self.s.get(m);
                    let v = self.rds(a, size);
                    if k >= 4 && n != m {
                        let na = self.s.addk(a, size);
                        self.s.set(m, na);
                    }
                    self.s.set(n, v);
                }
                k => {
                    let v = self.s.get(m);
                    let r = match k {
                        3 => v,
                        7 => self.s.xork(v, 0xFFFF_FFFF),
                        8 => {
                            let h = self.s.andk(v, 0xFFFF_0000);
                            let a = self.s.shlk(v, 8);
                            let a = self.s.andk(a, 0xFF00);
                            let b = self.s.shrk(v, 8);
                            let b = self.s.andk(b, 0xFF);
                            let t = self.s.or(h, a);
                            self.s.or(t, b)
                        }
                        9 => {
                            let a = self.s.shlk(v, 16);
                            let b = self.s.shrk(v, 16);
                            self.s.or(a, b)
                        }
                        10 => {
                            let t = self.s.get(T);
                            let z = self.s.k(0);
                            let x = self.s.sub(z, v);
                            let r = self.s.sub(x, t);
                            let c1 = self.s.nek(v, 0);
                            let c2 = self.s.ltu(x, t);
                            let c = self.s.or(c1, c2);
                            self.set_t(c);
                            r
                        }
                        11 => {
                            let z = self.s.k(0);
                            self.s.sub(z, v)
                        }
                        12 => self.s.andk(v, 0xFF),
                        13 => self.s.andk(v, 0xFFFF),
                        14 => self.s.sext(v, 8),
                        _ => self.s.sext(v, 16),
                    };
                    self.s.set(n, r);
                }
            },
            0x7 => {
                let v = self.s.get(n);
                let v = self.s.addk(v, si8);
                self.s.set(n, v);
            }
            0x8 => {
                let d = op & 15;
                match n {
                    0 | 1 => {
                        let size = 1 << n;
                        let b = self.s.get(m);
                        let a = self.s.addk(b, d * size);
                        let v = self.s.get(0);
                        self.wr(a, v, size);
                    }
                    4 | 5 => {
                        let size = 1 << (n - 4);
                        let b = self.s.get(m);
                        let a = self.s.addk(b, d * size);
                        let v = self.rds(a, size);
                        self.s.set(0, v);
                    }
                    8 => {
                        let v = self.s.get(0);
                        let t = self.s.eqk(v, si8);
                        self.set_t(t);
                    }
                    9 | 11 | 13 | 15 => {
                        let to = self.pc.wrapping_add(2).wrapping_add(si8 << 1);
                        let t = self.s.get(T);
                        let c = if n & 2 == 0 { t } else { self.s.not01(t) };
                        if self.slot {
                            return true;
                        }
                        if n & 4 != 0 {
                            self.delay();
                        }
                        let k = self.s.k(to);
                        self.s.branch(c, 1, k);
                    }
                    _ => return self.illegal(),
                }
            }
            0x9 => {
                let a = self.s.k(self.pc.wrapping_add(2).wrapping_add(i8_ * 2));
                let v = self.rds(a, 2);
                self.s.set(n, v);
            }
            0xA | 0xB => {
                let d = ((op << 20) as i32 >> 19) as u32;
                let to = self.s.k(self.pc.wrapping_add(2).wrapping_add(d));
                if op >> 12 == 0xB {
                    let ret = self.s.k(self.pc.wrapping_add(2));
                    self.s.set(PR, ret);
                }
                return self.delayed_jump(to);
            }
            0xC => return self.group_c(n, i8_),
            0xD => {
                let a = self.s.k((self.pc.wrapping_add(2) & !3).wrapping_add(i8_ * 4));
                let v = self.rd(a, 4);
                self.s.set(n, v);
            }
            0xE => {
                let k = self.s.k(si8);
                self.s.set(n, k);
            }
            _ => return self.illegal(),
        }
        true
    }

    fn illegal(&mut self) -> bool {
        if self.slot {
            return true;
        }
        self.exception(4, self.pc.wrapping_sub(2))
    }
    fn exception(&mut self, vector: u32, pc: u32) -> bool {
        let sr = self.sr();
        self.push(15, sr);
        let pc = self.s.k(pc);
        self.push(15, pc);
        let v = self.s.get(VBR);
        let a = self.s.addk(v, vector * 4);
        let to = self.rd(a, 4);
        self.s.cycles(7);
        self.s.jump(to);
        false
    }

    fn mac(&mut self, n: usize, m: usize, size: u32) {
        let a = self.s.get(n);
        let x = self.rds(a, size);
        let a = self.s.addk(a, size);
        self.s.set(n, a);
        let b = self.s.get(m);
        let y = self.rds(b, size);
        let b = self.s.addk(b, size);
        self.s.set(m, b);
        self.s.call(size, x, y);
        self.s.cycles(1);
    }

    fn group4(&mut self, op: u32, n: usize, m: usize) -> bool {
        match op & 0xFF {
            0x00 | 0x20 => {
                let v = self.s.get(n);
                let t = self.s.bit(v, 31);
                let r = self.s.shlk(v, 1);
                self.s.set(n, r);
                self.set_t(t);
            }
            0x01 | 0x21 => {
                let v = self.s.get(n);
                let t = self.s.bit(v, 0);
                let one = self.s.k(1);
                let r = if op & 0x20 == 0 { self.s.shr(v, one) } else { self.s.sar(v, one) };
                self.s.set(n, r);
                self.set_t(t);
            }
            0x04 | 0x24 => {
                let v = self.s.get(n);
                let t = self.s.bit(v, 31);
                let c = if op & 0x20 == 0 { t } else { self.s.get(T) };
                let r = self.s.shlk(v, 1);
                let r = self.s.or(r, c);
                self.s.set(n, r);
                self.set_t(t);
            }
            0x05 | 0x25 => {
                let v = self.s.get(n);
                let t = self.s.bit(v, 0);
                let c = if op & 0x20 == 0 { t } else { self.s.get(T) };
                let r = self.s.shrk(v, 1);
                let h = self.s.shlk(c, 31);
                let r = self.s.or(r, h);
                self.s.set(n, r);
                self.set_t(t);
            }
            0x08 | 0x18 | 0x28 => {
                let v = self.s.get(n);
                let r = self.s.shlk(v, [2, 8, 16][(op >> 4 & 3) as usize]);
                self.s.set(n, r);
            }
            0x09 | 0x19 | 0x29 => {
                let v = self.s.get(n);
                let r = self.s.shrk(v, [2, 8, 16][(op >> 4 & 3) as usize]);
                self.s.set(n, r);
            }
            0x10 => {
                let v = self.s.get(n);
                let r = self.s.addk(v, 0xFFFF_FFFF);
                self.s.set(n, r);
                let t = self.s.eqk(r, 0);
                self.set_t(t);
            }
            0x11 | 0x15 => {
                let v = self.s.get(n);
                let z = self.s.k(0);
                self.cmp(v, z, true, op & 4 != 0);
            }
            0x02 | 0x12 | 0x22 => {
                let v = self.s.get([MACH, MACL, PR][(op >> 4 & 3) as usize]);
                self.push(n, v);
            }
            0x03 | 0x13 | 0x23 => {
                let v = match op >> 4 & 3 {
                    0 => self.sr(),
                    1 => self.s.get(GBR),
                    _ => self.s.get(VBR),
                };
                self.push(n, v);
            }
            0x06 | 0x16 | 0x26 => {
                let v = self.pop(n);
                self.s.set([MACH, MACL, PR][(op >> 4 & 3) as usize], v);
            }
            0x07 => {
                let v = self.pop(n);
                self.set_sr(v);
                return self.slot;
            }
            0x17 | 0x27 => {
                let v = self.pop(n);
                self.s.set(if op & 0x10 != 0 { GBR } else { VBR }, v);
            }
            0x0A | 0x1A | 0x2A => {
                let v = self.s.get(n);
                self.s.set([MACH, MACL, PR][(op >> 4 & 3) as usize], v);
            }
            0x0E => {
                let v = self.s.get(n);
                self.set_sr(v);
                return self.slot;
            }
            0x1E | 0x2E => {
                let v = self.s.get(n);
                self.s.set(if op & 0x10 != 0 { GBR } else { VBR }, v);
            }
            0x0B | 0x2B => {
                let to = self.s.get(n);
                if op & 0x20 == 0 {
                    let ret = self.s.k(self.pc.wrapping_add(2));
                    self.s.set(PR, ret);
                }
                return self.delayed_jump(to);
            }
            0x1B => {
                // TAS.B.
                let a = self.s.get(n);
                let v = self.rd(a, 1);
                let t = self.s.eqk(v, 0);
                self.set_t(t);
                let w = self.s.ork(v, 0x80);
                self.wr(a, w, 1);
                self.s.cycles(3);
            }
            _ if op & 15 == 15 => self.mac(n, m, 2),
            _ => return self.illegal(),
        }
        true
    }

    fn group_c(&mut self, n: usize, i: u32) -> bool {
        match n {
            0..=2 => {
                let b = self.s.get(GBR);
                let a = self.s.addk(b, i << n);
                let v = self.s.get(0);
                self.wr(a, v, 1 << n);
            }
            4..=6 => {
                let b = self.s.get(GBR);
                let a = self.s.addk(b, i << (n - 4));
                let v = self.rds(a, 1 << (n - 4));
                self.s.set(0, v);
            }
            3 => {
                // TRAPA.
                if self.slot {
                    return true;
                }
                let pc = self.pc;
                return self.exception(i, pc);
            }
            7 => {
                let a = self.s.k((self.pc.wrapping_add(2) & !3).wrapping_add(i * 4));
                self.s.set(0, a);
            }
            8..=11 => {
                let v = self.s.get(0);
                match n {
                    8 => {
                        let t = self.s.andk(v, i);
                        let t = self.s.eqk(t, 0);
                        self.set_t(t);
                    }
                    9 => {
                        let r = self.s.andk(v, i);
                        self.s.set(0, r);
                    }
                    10 => {
                        let r = self.s.xork(v, i);
                        self.s.set(0, r);
                    }
                    _ => {
                        let r = self.s.ork(v, i);
                        self.s.set(0, r);
                    }
                }
            }
            _ => {
                let (g, r) = (self.s.get(GBR), self.s.get(0));
                let a = self.s.add(g, r);
                let v = self.rd(a, 1);
                let w = match n {
                    12 => {
                        let t = self.s.andk(v, i);
                        let t = self.s.eqk(t, 0);
                        self.set_t(t);
                        return true;
                    }
                    13 => self.s.andk(v, i),
                    14 => self.s.xork(v, i),
                    _ => self.s.ork(v, i),
                };
                self.wr(a, w, 1);
                self.s.cycles(2);
            }
        }
        true
    }
}

/// Branchement suivi d'un créneau de retard.
pub fn delayed(op: u32) -> bool {
    matches!(op >> 12, 0xA | 0xB) || op & 0xFD00 == 0x8D00 || matches!(op & 0xF0FF, 0x0003 | 0x0023 | 0x400B | 0x402B) || matches!(op, 0x000B | 0x002B)
}

impl Isa for Sh2 {
    const PAGE_BITS: u32 = 16;
    const ADDR_BITS: u32 = 29;
    fn code_addr(_: &State, pc: u32) -> u32 {
        pc & ADDR_MASK
    }
    fn step<X: Sem>(s: &mut X, pc: u32) -> (u32, bool) {
        let op = op_at(s, pc);
        let mut c = Cpu { s, pc: pc.wrapping_add(2), slot: false };
        c.s.cycles(1);
        let open = c.exec(op);
        (c.pc, open)
    }
    fn call(f: u32, st: &mut State, a: u32, b: u32) -> u32 {
        let r = &mut st.r;
        let p = a as i32 as i64 * b as i32 as i64;
        if f == 4 {
            // MAC.L : saturation sur 48 bits.
            let mac = ((r[MACH] as u64) << 32 | r[MACL] as u64) as i64;
            let sum = if r[S] != 0 {
                // Accumulateur vu sur 48 bits.
                let m = (mac << 16) >> 16;
                (m as i128 + p as i128).clamp(-(1i128 << 47), (1i128 << 47) - 1) as i64
            } else {
                mac.wrapping_add(p)
            };
            r[MACL] = sum as u32;
            r[MACH] = (sum >> 32) as u32;
        } else if r[S] != 0 {
            // MAC.W : saturation sur 32 bits, débordement noté dans MACH.
            let s = r[MACL] as i32 as i64 + p;
            let c = s.clamp(i32::MIN as i64, i32::MAX as i64);
            if c != s {
                r[MACH] |= 1;
            }
            r[MACL] = c as u32;
        } else {
            let mac = ((r[MACH] as u64) << 32 | r[MACL] as u64) as i64;
            let s = mac.wrapping_add(p);
            r[MACL] = s as u32;
            r[MACH] = (s >> 32) as u32;
        }
        0
    }
}

/// Interruption de niveau `level` et de vecteur `vector` ; vrai si elle est prise.
pub fn interrupt<H: Host>(m: &mut Interp<Sh2, H>, level: u32, vector: u32) -> bool {
    if level <= m.st.r[IMASK] && level != 16 {
        return false;
    }
    m.st.halted = 0;
    let pc = m.st.pc;
    let mut c = Cpu { s: m, pc, slot: false };
    c.exception(vector, pc);
    let k = level.min(15);
    m.st.r[IMASK] = k;
    true
}

#[cfg(test)]
mod tests {
    use super::super::sem::testing::*;
    use super::*;

    fn run(st: &mut State, bus: &mut Flat, count: u32) {
        let mut n = 0;
        while n < count {
            let a = st.pc & ADDR_MASK;
            let op = (bus.ram[(a & bus.mask) as usize] as u32) << 8 | bus.ram[(a + 1 & bus.mask) as usize] as u32;
            n += 1 + delayed(op) as u32;
            Interp::<Sh2, Flat>::step(st, bus);
        }
    }

    /// Vecteurs SingleStepTests/sh4 (licence MIT), limités aux instructions que le SH-2 a aussi.
    #[test]
    fn sst() {
        let Ok(dir) = std::env::var("SST_SH4") else { return };
        let only = std::env::var("SST_ONLY").unwrap_or_default();
        let mut rig = Rig::<Sh2>::new(24);
        let mut bus = Flat::new(24);
        let (mut files, mut total, mut failed, mut jit, mut skipped, mut clashes) = (0, 0, 0, 0, 0, 0);
        let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
        names.sort();
        for p in names {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let d = std::fs::read(&p).unwrap();
            let u32_at = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
            let bits = name.split('_').next().unwrap().to_string();
            // Instructions absentes du SH-2, ou SR différent.
            let fixed = |pat: &str| bits == pat;
            let not_sh2 = ["0000nnnn1mmm0010", "0100nnnn1mmm0011", "0100mmmm1nnn0111", "0100mmmm1nnn1110", "0100nnnnmmmm1100", "0100nnnnmmmm1101", "0100nnnn00110010", "0100nnnn00110011", "0100nnnn01000011", "0100mmmm00110110", "0100mmmm00110111", "0100mmmm00111010", "0100mmmm00111110", "0100mmmm01000111", "0100mmmm01001110"];
            let sr = ["0000nnnn00000010", "0100nnnn00000011", "0100mmmm00000111", "0100mmmm00001110", "0000000000101011", "0000000000011011", "11000011iiiiiiii"];
            if !bits.contains(&only) || bits.len() != 16 || bits.starts_with("1111") || not_sh2.iter().any(|p| fixed(p)) || sr.iter().any(|p| fixed(p)) {
                skipped += 1;
                continue;
            }
            // Autres ajouts du SH-3 et du SH-4 : opérations sur le cache, la pagination, les flottants, SSR, SPC, DBR.
            let code = u32::from_str_radix(&bits.replace(|c| c != '0' && c != '1', "0"), 2).unwrap();
            let sh3 = matches!(code, 0x0038 | 0x0048 | 0x0058) || matches!(code, 0x0083 | 0x0093 | 0x00A3 | 0x00B3 | 0x00C3 | 0x0032 | 0x0042 | 0x003A | 0x00FA | 0x405A | 0x406A | 0x005A | 0x006A | 0x4052 | 0x4062 | 0x4056 | 0x4066 | 0x40FA | 0x40F2 | 0x40F6 | 0x4032);
            if sh3 {
                skipped += 1;
                continue;
            }
            files += 1;
            let (mut bad, mut badj) = (0, 0);
            let mut at = 0;
            let mut k = 0;
            while at + 4 < d.len() {
                let size = u32_at(at) as usize;
                let state = |at: usize| (u32_at(at) as usize, std::array::from_fn::<u32, 69, _>(|i| u32_at(at + 8 + 4 * i)));
                let (s1, b) = state(at + 4);
                let (s2, a) = state(at + 4 + s1);
                let cy = at + 4 + s1 + s2 + 12;
                at += size;
                // Programme et données qui se recouvrent (valeurs contradictoires) : vecteur inutilisable.
                let mut seen: std::collections::HashMap<u32, u32> = Default::default();
                let mut clash = false;
                for c in 0..4 {
                    let o = cy + 44 * c;
                    if u32_at(o) & 4 != 0 {
                        clash |= *seen.entry(u32_at(o + 4) & 0xFF_FFFE).or_insert(u32_at(o + 8)) != u32_at(o + 8);
                    }
                }
                for c in 0..4 {
                    let o = cy + 44 * c;
                    if u32_at(o) & 1 != 0 {
                        clash |= (0..4).any(|i| seen.contains_key(&(u32_at(o + 28).wrapping_add(i) & 0xFF_FFFE)));
                    }
                }
                if clash {
                    clashes += 1;
                    continue;
                }
                let put = |bus: &mut Flat| {
                    for c in 0..4 {
                        let o = cy + 44 * c;
                        let act = u32_at(o);
                        let bytes = |v: u64, n: usize| -> Vec<u8> { (0..n).rev().map(|i| (v >> (8 * i)) as u8).collect() };
                        let u64_at = |i: usize| u32_at(i) as u64 | (u32_at(i + 4) as u64) << 32;
                        if act & 1 != 0 {
                            let (ra, n) = (u32_at(o + 28), u32_at(o + 40) as usize);
                            for (i, v) in bytes(u64_at(o + 32), n).into_iter().enumerate() {
                                bus.set((ra & ADDR_MASK).wrapping_add(i as u32), v);
                            }
                        }
                    }
                    for c in 0..4 {
                        let o = cy + 44 * c;
                        if u32_at(o) & 4 != 0 {
                            let (fa, fv) = (u32_at(o + 4), u32_at(o + 8));
                            bus.set(fa & ADDR_MASK, (fv >> 8) as u8);
                            bus.set((fa & ADDR_MASK) + 1, fv as u8);
                        }
                    }
                };
                let mut st = State::default();
                st.r[..16].copy_from_slice(&b[..16]);
                (st.pc, st.r[GBR], st.r[VBR], st.r[MACL], st.r[MACH], st.r[PR]) = (b[56], b[57], b[61], b[64], b[65], b[66]);
                let sr = b[58];
                (st.r[T], st.r[S], st.r[Q], st.r[M], st.r[IMASK]) = (sr & 1, sr >> 1 & 1, sr >> 8 & 1, sr >> 9 & 1, sr >> 4 & 15);
                bus.clear();
                put(&mut bus);
                let before = st.clone();
                run(&mut st, &mut bus, 4);
                let check = |st: &State, ram: &[u8]| {
                    let mut e = Vec::new();
                    for i in 0..16 {
                        if st.r[i] != a[i] {
                            e.push(format!("R{i} {:08X} au lieu de {:08X}", st.r[i], a[i]));
                        }
                    }
                    for (n, x, y) in [("PC", st.pc, a[56]), ("GBR", st.r[GBR], a[57]), ("VBR", st.r[VBR], a[61]), ("MACL", st.r[MACL], a[64]), ("MACH", st.r[MACH], a[65]), ("PR", st.r[PR], a[66])] {
                        if x != y {
                            e.push(format!("{n} {x:08X} au lieu de {y:08X}"));
                        }
                    }
                    let f = st.r[T] | st.r[S] << 1 | st.r[Q] << 8 | st.r[M] << 9;
                    if f != a[58] & 0x303 {
                        e.push(format!("SR {f:03X} au lieu de {:03X}", a[58] & 0x303));
                    }
                    for c in 0..4 {
                        let o = cy + 44 * c;
                        if u32_at(o) & 2 != 0 {
                            let (wa, n) = (u32_at(o + 12) & ADDR_MASK, u32_at(o + 24) as usize);
                            let v = u32_at(o + 16);
                            for i in 0..n.min(4) {
                                let want = (v >> (8 * (n.min(4) - 1 - i))) as u8;
                                let g = ram[(wa.wrapping_add(i as u32) & 0xFF_FFFF) as usize];
                                if g != want {
                                    e.push(format!("[{:08X}] {g:02X} au lieu de {want:02X}", wa + i as u32));
                                }
                            }
                        }
                    }
                    e
                };
                let e = check(&st, &bus.ram);
                total += 1;
                k += 1;
                if !e.is_empty() {
                    bad += 1;
                    if bad <= 1 {
                        println!("  {bits} n° {k} (SR {sr:08X}) : {}", e.join(", "));
                    }
                } else if k < 20 {
                    rig.bus.clear();
                    put(&mut rig.bus);
                    rig.core.st.r = before.r;
                    rig.core.st.pc = before.pc;
                    let mut n = 0;
                    while n < 4 {
                        let x = rig.core.st.pc & 0xFF_FFFF;
                        let op = (rig.bus.ram[x as usize] as u32) << 8 | rig.bus.ram[x as usize + 1 & 0xFF_FFFF] as u32;
                        n += 1 + delayed(op) as u32;
                        rig.block(1);
                    }
                    jit += 1;
                    badj += (!check(&rig.core.st, &rig.bus.ram).is_empty()) as u32;
                    let log = bus.log.clone();
                    rig.bus.log.extend(log);
                }
            }
            if bad + badj > 0 {
                println!("{bits} : {bad}/{k} par l'interpréteur, {badj} recompilés");
            }
            failed += bad + badj;
        }
        println!("SH-2 : {files} instructions ({skipped} fichiers écartés, {clashes} vecteurs contradictoires), {total} vecteurs interprétés, {jit} recompilés, {failed} différents");
        assert_eq!(failed, 0);
    }

    #[test]
    fn random() {
        random_blocks::<Sh2>(
            24,
            30_000,
            24,
            |g, st| {
                for r in 0..16 {
                    st.r[r] = if g.next() & 1 == 0 { g.next() } else { g.next() & 0xFF_FFFC };
                }
                for r in [T, S, Q, M] {
                    st.r[r] = g.next() & 1;
                }
                st.r[IMASK] = g.next() & 15;
                for r in [GBR, VBR, MACH, MACL, PR] {
                    st.r[r] = g.next();
                }
                st.pc = 0x4000 + (g.next() & 0xFF00);
            },
            |g| g.next() as u8,
        );
    }
}
