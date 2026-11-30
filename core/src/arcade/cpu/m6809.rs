//! Motorola 6809 (jeu d'instructions documenté, pages 0x10 et 0x11 ; SYNC, CWAI, interruptions NMI, FIRQ, IRQ).
use super::sem::{Host, Interp, Isa, Sem, REGS};

pub const A: usize = 0;
pub const B: usize = 1;
pub const X: usize = 2;
pub const Y: usize = 3;
pub const U: usize = 4;
pub const S: usize = 5;
pub const DP: usize = 6;
pub const E: usize = 7;
pub const F: usize = 8;
pub const H: usize = 9;
pub const I: usize = 10;
pub const N: usize = 11;
pub const Z: usize = 12;
pub const V: usize = 13;
pub const C: usize = 14;
/// 1 : attente de SYNC ; 2 : attente de CWAI (registres déjà empilés).
pub const WAIT: usize = 15;

pub struct M6809;

struct Cpu<'a, T: Sem> {
    s: &'a mut T,
    pc: u32,
}

const CYC: [u8; 256] = [
    6, 2, 2, 6, 6, 2, 6, 6, 6, 6, 6, 2, 6, 6, 3, 6, 0, 0, 2, 4, 2, 2, 5, 9, 2, 2, 3, 2, 3, 2, 8, 6, //
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 2, 5, 3, 6, 20, 11, 2, 19, //
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    6, 2, 2, 6, 6, 2, 6, 6, 6, 6, 6, 2, 6, 6, 3, 6, 7, 2, 2, 7, 7, 2, 7, 7, 7, 7, 7, 2, 7, 7, 4, 7, //
    2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 4, 7, 3, 2, 4, 4, 4, 6, 4, 4, 4, 4, 4, 4, 4, 4, 6, 7, 5, 5, //
    4, 4, 4, 6, 4, 4, 4, 4, 4, 4, 4, 4, 6, 7, 5, 5, 5, 5, 5, 7, 5, 5, 5, 5, 5, 5, 5, 5, 7, 8, 6, 6, //
    2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 3, 2, 4, 4, 4, 6, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, //
    4, 4, 4, 6, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 7, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6,
];

impl<T: Sem> Cpu<'_, T> {
    fn fetch(&mut self) -> u32 {
        let v = self.s.code(self.pc) as u32;
        self.pc = (self.pc + 1) & 0xFFFF;
        v
    }
    fn fetch16(&mut self) -> u32 {
        let h = self.fetch();
        h << 8 | self.fetch()
    }
    fn rd16(&mut self, a: T::V) -> T::V {
        let h = self.s.read8(a);
        let a1 = self.s.addk(a, 1);
        let a1 = self.s.andk(a1, 0xFFFF);
        let l = self.s.read8(a1);
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn wr16(&mut self, a: T::V, v: T::V) {
        let h = self.s.shrk(v, 8);
        let h = self.s.andk(h, 0xFF);
        self.s.write8(a, h);
        let a1 = self.s.addk(a, 1);
        let a1 = self.s.andk(a1, 0xFFFF);
        let l = self.s.andk(v, 0xFF);
        self.s.write8(a1, l);
    }
    fn d(&mut self) -> T::V {
        let (a, b) = (self.s.get(A), self.s.get(B));
        let a = self.s.shlk(a, 8);
        self.s.or(a, b)
    }
    fn set_d(&mut self, v: T::V) {
        let h = self.s.shrk(v, 8);
        let h = self.s.andk(h, 0xFF);
        let l = self.s.andk(v, 0xFF);
        self.s.set(A, h);
        self.s.set(B, l);
    }
    fn push8(&mut self, st: usize, v: T::V) {
        let p = self.s.get(st);
        let p = self.s.addk(p, 0xFFFF);
        let p = self.s.andk(p, 0xFFFF);
        self.s.set(st, p);
        self.s.write8(p, v);
    }
    fn push16(&mut self, st: usize, v: T::V) {
        let l = self.s.andk(v, 0xFF);
        self.push8(st, l);
        let h = self.s.shrk(v, 8);
        self.push8(st, h);
    }
    fn pull8(&mut self, st: usize) -> T::V {
        let p = self.s.get(st);
        let v = self.s.read8(p);
        let n = self.s.addk(p, 1);
        let n = self.s.andk(n, 0xFFFF);
        self.s.set(st, n);
        v
    }
    fn pull16(&mut self, st: usize) -> T::V {
        let h = self.pull8(st);
        let l = self.pull8(st);
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn cc(&mut self) -> T::V {
        let mut v = self.s.k(0);
        for (r, b) in [(E, 7), (F, 6), (H, 5), (I, 4), (N, 3), (Z, 2), (V, 1), (C, 0)] {
            let f = self.s.get(r);
            let f = self.s.shlk(f, b);
            v = self.s.or(v, f);
        }
        v
    }
    fn set_cc(&mut self, v: T::V) {
        for (r, b) in [(E, 7), (F, 6), (H, 5), (I, 4), (N, 3), (Z, 2), (V, 1), (C, 0)] {
            let f = self.s.bit(v, b);
            self.s.set(r, f);
        }
    }
    fn flag(&mut self, r: usize, v: u32) {
        let k = self.s.k(v);
        self.s.set(r, k);
    }
    fn nz(&mut self, v: T::V, bits: u32) {
        let n = self.s.bit(v, bits - 1);
        self.s.set(N, n);
        let z = self.s.eqk(v, 0);
        self.s.set(Z, z);
    }
    /// Chargement, rangement, logique : N, Z, V = 0.
    fn nz0(&mut self, v: T::V, bits: u32) {
        self.nz(v, bits);
        self.flag(V, 0);
    }
    fn mask(bits: u32) -> u32 {
        (1u32 << bits) - 1
    }
    fn add(&mut self, a: T::V, b: T::V, carry: bool, bits: u32) -> T::V {
        let mut t = self.s.add(a, b);
        if carry {
            let c = self.s.get(C);
            t = self.s.add(t, c);
        }
        let c = self.s.bit(t, bits);
        self.s.set(C, c);
        let x = self.s.xor(a, t);
        let y = self.s.xor(b, t);
        let o = self.s.and(x, y);
        let o = self.s.bit(o, bits - 1);
        self.s.set(V, o);
        if bits == 8 {
            let h = self.s.xor(a, b);
            let h = self.s.xor(h, t);
            let h = self.s.bit(h, 4);
            self.s.set(H, h);
        }
        let r = self.s.andk(t, Self::mask(bits));
        self.nz(r, bits);
        r
    }
    fn sub(&mut self, a: T::V, b: T::V, carry: bool, bits: u32) -> T::V {
        let mut t = self.s.sub(a, b);
        if carry {
            let c = self.s.get(C);
            t = self.s.sub(t, c);
        }
        let c = self.s.bit(t, bits);
        self.s.set(C, c);
        let x = self.s.xor(a, b);
        let y = self.s.xor(a, t);
        let o = self.s.and(x, y);
        let o = self.s.bit(o, bits - 1);
        self.s.set(V, o);
        let r = self.s.andk(t, Self::mask(bits));
        self.nz(r, bits);
        r
    }
    fn reg16(&mut self, i: u32) -> usize {
        [X, Y, U, S][i as usize & 3]
    }

    /// Adresse indexée (octet suivant et ses prolongements).
    fn indexed(&mut self) -> T::V {
        let p = self.fetch();
        let r = self.reg16(p >> 5);
        let base = self.s.get(r);
        let off = |c: &mut Self, v: u32| {
            let t = c.s.addk(base, v);
            c.s.andk(t, 0xFFFF)
        };
        if p & 0x80 == 0 {
            self.s.cycles(1);
            return off(self, ((p & 0x1F) << 27) as i32 as u32 >> 27 | if p & 0x10 != 0 { 0xFFFF_FFE0 } else { 0 });
        }
        let ind = p & 0x10 != 0;
        let a = match p & 15 {
            0 | 1 => {
                let n = (p & 1) + 1;
                let t = off(self, n);
                self.s.set(r, t);
                self.s.cycles(1 + n);
                base
            }
            2 | 3 => {
                let n = (p & 1) + 1;
                let t = off(self, n.wrapping_neg());
                self.s.set(r, t);
                self.s.cycles(1 + n);
                t
            }
            4 => base,
            5 | 6 => {
                self.s.cycles(1);
                let v = self.s.get(if p & 15 == 5 { B } else { A });
                let v = self.s.sext(v, 8);
                let t = self.s.add(base, v);
                self.s.andk(t, 0xFFFF)
            }
            8 => {
                self.s.cycles(1);
                let d = self.fetch() as u8 as i8 as u32;
                off(self, d)
            }
            9 => {
                self.s.cycles(4);
                let d = self.fetch16();
                off(self, d)
            }
            11 => {
                self.s.cycles(4);
                let d = self.d();
                let t = self.s.add(base, d);
                self.s.andk(t, 0xFFFF)
            }
            12 => {
                self.s.cycles(1);
                let d = self.fetch() as u8 as i8 as u32;
                let t = self.pc.wrapping_add(d) & 0xFFFF;
                self.s.k(t)
            }
            13 => {
                self.s.cycles(5);
                let d = self.fetch16();
                let t = self.pc.wrapping_add(d) & 0xFFFF;
                self.s.k(t)
            }
            15 => {
                self.s.cycles(2);
                let d = self.fetch16();
                self.s.k(d)
            }
            _ => base,
        };
        if ind {
            self.s.cycles(3);
            self.rd16(a)
        } else {
            a
        }
    }
    fn direct(&mut self) -> T::V {
        let l = self.fetch();
        let d = self.s.get(DP);
        let h = self.s.shlk(d, 8);
        self.s.ork(h, l)
    }
    /// Adresse selon la colonne : 1 directe, 2 indexée, 3 étendue.
    fn addr(&mut self, m: u32) -> T::V {
        match m {
            1 => self.direct(),
            2 => self.indexed(),
            _ => {
                let a = self.fetch16();
                self.s.k(a)
            }
        }
    }
    fn arg8(&mut self, m: u32) -> T::V {
        if m == 0 {
            let v = self.fetch();
            return self.s.k(v);
        }
        let a = self.addr(m);
        self.s.read8(a)
    }
    fn arg16(&mut self, m: u32) -> T::V {
        if m == 0 {
            let v = self.fetch16();
            return self.s.k(v);
        }
        let a = self.addr(m);
        self.rd16(a)
    }

    /// Condition de branchement 0 à 15.
    fn cond(&mut self, c: u32) -> T::V {
        let (n, z, v, cf) = (self.s.get(N), self.s.get(Z), self.s.get(V), self.s.get(C));
        let t = match c >> 1 {
            0 => self.s.k(1),
            1 => {
                let t = self.s.or(cf, z);
                self.s.not01(t)
            }
            2 => self.s.not01(cf),
            3 => self.s.not01(z),
            4 => self.s.not01(v),
            5 => self.s.not01(n),
            6 => {
                let t = self.s.xor(n, v);
                self.s.not01(t)
            }
            _ => {
                let t = self.s.xor(n, v);
                let t = self.s.or(t, z);
                self.s.not01(t)
            }
        };
        if c & 1 != 0 {
            self.s.not01(t)
        } else {
            t
        }
    }

    /// Opérations à un opérande (colonne 0 à 15) ; None : pas d'écriture.
    fn unary(&mut self, op: u32, v: T::V) -> Option<T::V> {
        Some(match op {
            0x0 | 0x1 => {
                let z = self.s.k(0);
                self.sub(z, v, false, 8)
            }
            0x3 => {
                let r = self.s.xork(v, 0xFF);
                self.nz0(r, 8);
                self.flag(C, 1);
                r
            }
            0x4 | 0x5 | 0x6 | 0x7 => {
                let c = self.s.get(C);
                let co = self.s.bit(v, 0);
                let t = self.s.shrk(v, 1);
                let r = match op {
                    6 => {
                        let h = self.s.shlk(c, 7);
                        self.s.or(t, h)
                    }
                    7 => {
                        let h = self.s.andk(v, 0x80);
                        self.s.or(t, h)
                    }
                    _ => t,
                };
                self.s.set(C, co);
                self.nz(r, 8);
                r
            }
            0x8 | 0x9 => {
                let c = self.s.get(C);
                let t = self.s.shlk(v, 1);
                let t = if op == 9 { self.s.or(t, c) } else { t };
                let co = self.s.bit(v, 7);
                self.s.set(C, co);
                let x = self.s.xor(v, t);
                let o = self.s.bit(x, 7);
                self.s.set(V, o);
                let r = self.s.andk(t, 0xFF);
                self.nz(r, 8);
                r
            }
            0xA | 0xB => {
                let t = self.s.addk(v, 0xFF);
                let r = self.s.andk(t, 0xFF);
                let o = self.s.eqk(v, 0x80);
                self.s.set(V, o);
                self.nz(r, 8);
                r
            }
            0xC => {
                let t = self.s.addk(v, 1);
                let r = self.s.andk(t, 0xFF);
                let o = self.s.eqk(v, 0x7F);
                self.s.set(V, o);
                self.nz(r, 8);
                r
            }
            0xD => {
                self.nz0(v, 8);
                return None;
            }
            0xF => {
                let z = self.s.k(0);
                self.nz0(z, 8);
                self.flag(C, 0);
                z
            }
            _ => return None,
        })
    }

    fn get_tfr(&mut self, r: u32) -> T::V {
        match r {
            0 => self.d(),
            1 => self.s.get(X),
            2 => self.s.get(Y),
            3 => self.s.get(U),
            4 => self.s.get(S),
            5 => {
                let pc = self.pc;
                self.s.k(pc)
            }
            8 | 9 | 11 => {
                // Registre de 8 bits lu sur 16 : octet fort à 1.
                let v = self.s.get([A, B, 0, DP][r as usize - 8]);
                self.s.ork(v, 0xFF00)
            }
            10 => {
                let v = self.cc();
                let h = self.s.shlk(v, 8);
                self.s.or(h, v)
            }
            _ => self.s.k(0xFFFF),
        }
    }
    /// Rend vrai si PC est écrit (saut).
    fn set_tfr(&mut self, r: u32, v: T::V) -> bool {
        let l = self.s.andk(v, 0xFF);
        match r {
            0 => self.set_d(v),
            1 => self.s.set(X, v),
            2 => self.s.set(Y, v),
            3 => self.s.set(U, v),
            4 => self.s.set(S, v),
            5 => {
                self.s.jump(v);
                return true;
            }
            8 => self.s.set(A, l),
            9 => self.s.set(B, l),
            10 => self.set_cc(l),
            11 => self.s.set(DP, l),
            _ => {}
        }
        false
    }
    fn push_list(&mut self, st: usize, other: usize, m: u32) {
        if m & 0x80 != 0 {
            let pc = self.pc;
            let v = self.s.k(pc);
            self.push16(st, v);
        }
        for (b, r) in [(0x40, other), (0x20, Y), (0x10, X)] {
            if m & b != 0 {
                let v = self.s.get(r);
                self.push16(st, v);
            }
        }
        for (b, r) in [(8, DP), (4, B), (2, A)] {
            if m & b != 0 {
                let v = self.s.get(r);
                self.push8(st, v);
            }
        }
        if m & 1 != 0 {
            let v = self.cc();
            self.push8(st, v);
        }
        self.s.cycles((m & 0x0F).count_ones() + 2 * (m >> 4).count_ones());
    }
    /// Rend le PC dépilé, s'il l'est.
    fn pull_list(&mut self, st: usize, other: usize, m: u32) -> Option<T::V> {
        self.s.cycles((m & 0x0F).count_ones() + 2 * (m >> 4).count_ones());
        if m & 1 != 0 {
            let v = self.pull8(st);
            self.set_cc(v);
        }
        for (b, r) in [(2, A), (4, B), (8, DP)] {
            if m & b != 0 {
                let v = self.pull8(st);
                self.s.set(r, v);
            }
        }
        let mut new = None;
        for (b, r) in [(0x10, X), (0x20, Y), (0x40, other)] {
            if m & b != 0 {
                let v = self.pull16(st);
                self.s.set(r, v);
            }
        }
        if m & 0x80 != 0 {
            new = Some(self.pull16(st));
        }
        new
    }
    fn vector(&mut self, a: u32) {
        let a = self.s.k(a);
        let t = self.rd16(a);
        self.s.jump(t);
    }
    /// SWI : 1, 2 ou 3.
    fn swi(&mut self, n: u32) -> bool {
        self.flag(E, 1);
        self.push_list(S, U, 0xFF);
        self.s.cycles(19 - 12);
        if n == 1 {
            self.flag(I, 1);
            self.flag(F, 1);
        }
        self.vector([0, 0xFFFA, 0xFFF4, 0xFFF2][n as usize]);
        false
    }
    fn long_branch(&mut self, c: u32) -> bool {
        let d = self.fetch16();
        let to = self.pc.wrapping_add(d) & 0xFFFF;
        let t = self.s.k(to);
        self.s.cycles(5);
        if c == 0 {
            self.s.jump(t);
            return false;
        }
        let v = self.cond(c);
        self.s.branch(v, 1, t);
        true
    }
    fn cmp16(&mut self, r: usize, m: u32, base: u32) {
        self.s.cycles(base);
        let v = self.arg16(m);
        let a = if r == 100 { self.d() } else { self.s.get(r) };
        self.sub(a, v, false, 16);
    }
    /// Cycles des opérations de 16 bits selon la colonne (immédiat, direct, indexé, étendu).
    fn c16(m: u32, imm: u32) -> u32 {
        imm + [0, 2, 2, 3][m as usize]
    }

    fn page10(&mut self) -> bool {
        let op = self.fetch();
        match op {
            0x10 | 0x11 => {
                self.s.cycles(1);
                return true;
            }
            0x20..=0x2F => return self.long_branch(op & 15),
            0x3F => {
                self.s.cycles(1);
                return self.swi(2);
            }
            _ => {}
        }
        let m = op >> 4 & 3;
        match op & 0xCF {
            0x83 => self.cmp16(100, m, Self::c16(m, 5)),
            0x8C => self.cmp16(Y, m, Self::c16(m, 5)),
            0x8E | 0xCE => {
                self.s.cycles(Self::c16(m, 4));
                let v = self.arg16(m);
                self.nz0(v, 16);
                self.s.set(if op & 0x40 != 0 { S } else { Y }, v);
            }
            0x8F | 0xCF if m != 0 => {
                self.s.cycles(Self::c16(m, 4));
                let a = self.addr(m);
                let v = self.s.get(if op & 0x40 != 0 { S } else { Y });
                self.nz0(v, 16);
                self.wr16(a, v);
            }
            _ => self.s.cycles(2),
        }
        true
    }
    fn page11(&mut self) -> bool {
        let op = self.fetch();
        if op == 0x3F {
            self.s.cycles(1);
            return self.swi(3);
        }
        let m = op >> 4 & 3;
        match op & 0xCF {
            0x83 => self.cmp16(U, m, Self::c16(m, 5)),
            0x8C => self.cmp16(S, m, Self::c16(m, 5)),
            _ => self.s.cycles(2),
        }
        true
    }

    fn exec(&mut self, op: u32) -> bool {
        match op {
            0x10 => return self.page10(),
            0x11 => return self.page11(),
            0x00..=0x0F | 0x60..=0x7F => {
                let m = match op >> 4 {
                    0 => 1,
                    6 => 2,
                    _ => 3,
                };
                let a = self.addr(m);
                if op & 15 == 0xE {
                    self.s.jump(a);
                    return false;
                }
                let v = self.s.read8(a);
                if let Some(r) = self.unary(op & 15, v) {
                    self.s.write8(a, r);
                }
            }
            0x40..=0x5F => {
                let r = if op & 0x10 == 0 { A } else { B };
                let v = self.s.get(r);
                if let Some(t) = self.unary(op & 15, v) {
                    self.s.set(r, t);
                }
            }
            0x12 => {}
            0x13 => {
                // SYNC : attend une interruption (même masquée).
                self.flag(WAIT, 1);
                self.s.halt();
                return false;
            }
            0x16 => {
                let d = self.fetch16();
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                let t = self.s.k(to);
                self.s.jump(t);
                return false;
            }
            0x17 | 0x8D => {
                let d = if op == 0x17 { self.fetch16() } else { self.fetch() as u8 as i8 as u32 };
                let pc = self.pc;
                let r = self.s.k(pc);
                self.push16(S, r);
                let t = self.s.k(pc.wrapping_add(d) & 0xFFFF);
                self.s.jump(t);
                return false;
            }
            0x19 => {
                // DAA.
                let a = self.s.get(A);
                let (h, c) = (self.s.get(H), self.s.get(C));
                let lo = self.s.andk(a, 15);
                let hi = self.s.shrk(a, 4);
                let nine = self.s.k(9);
                let eight = self.s.k(8);
                let l9 = self.s.ltu(nine, lo);
                let h9 = self.s.ltu(nine, hi);
                let h8 = self.s.ltu(eight, hi);
                let l = self.s.or(l9, h);
                let t = self.s.and(h8, l9);
                let t = self.s.or(t, h9);
                let t = self.s.or(t, c);
                let six = self.s.k(6);
                let x = self.s.mul(l, six);
                let k60 = self.s.k(0x60);
                let y = self.s.mul(t, k60);
                let r = self.s.add(a, x);
                let r = self.s.add(r, y);
                let co = self.s.bit(r, 8);
                let co = self.s.or(co, c);
                self.s.set(C, co);
                let r = self.s.andk(r, 0xFF);
                self.s.set(A, r);
                self.nz(r, 8);
            }
            0x1A | 0x1C => {
                let i = self.fetch();
                let v = self.cc();
                let r = if op == 0x1A { self.s.ork(v, i) } else { self.s.andk(v, i) };
                self.set_cc(r);
                return false;
            }
            0x1D => {
                let b = self.s.get(B);
                let t = self.s.sext(b, 8);
                let t = self.s.andk(t, 0xFFFF);
                self.set_d(t);
                self.nz(t, 16);
            }
            0x1E | 0x1F => {
                let p = self.fetch();
                let (r1, r2) = (p >> 4, p & 15);
                let a = self.get_tfr(r1);
                if op == 0x1F {
                    if self.set_tfr(r2, a) {
                        return false;
                    }
                    return r2 != 10;
                }
                let b = self.get_tfr(r2);
                // PC en dernier : c'est un saut.
                if r1 == 5 {
                    self.set_tfr(r2, a);
                    self.set_tfr(r1, b);
                    return false;
                }
                self.set_tfr(r1, b);
                if self.set_tfr(r2, a) {
                    return false;
                }
                return r1 != 10 && r2 != 10;
            }
            0x20..=0x2F => {
                let d = self.fetch() as u8 as i8 as u32;
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                let t = self.s.k(to);
                if op == 0x20 {
                    self.s.jump(t);
                    return false;
                }
                let c = self.cond(op & 15);
                self.s.branch(c, 0, t);
            }
            0x30..=0x33 => {
                let a = self.indexed();
                let r = self.reg16(match op & 3 {
                    0 => 0,
                    1 => 1,
                    2 => 3,
                    _ => 2,
                });
                self.s.set(r, a);
                if op < 0x32 {
                    let z = self.s.eqk(a, 0);
                    self.s.set(Z, z);
                }
            }
            0x34 | 0x36 => {
                let m = self.fetch();
                let (st, o) = if op == 0x34 { (S, U) } else { (U, S) };
                self.push_list(st, o, m);
            }
            0x35 | 0x37 => {
                let m = self.fetch();
                let (st, o) = if op == 0x35 { (S, U) } else { (U, S) };
                if let Some(pc) = self.pull_list(st, o, m) {
                    self.s.jump(pc);
                    return false;
                }
                // CC changé : une interruption peut devenir permise.
                return m & 1 == 0;
            }
            0x39 => {
                let t = self.pull16(S);
                self.s.jump(t);
                return false;
            }
            0x3A => {
                let (x, b) = (self.s.get(X), self.s.get(B));
                let t = self.s.add(x, b);
                let t = self.s.andk(t, 0xFFFF);
                self.s.set(X, t);
            }
            0x3B => {
                // RTI : tout (E) ou seulement PC.
                let v = self.pull8(S);
                self.set_cc(v);
                let e = self.s.bit(v, 7);
                let sp = self.s.get(S);
                // E nul : PC seul.
                let pc_short = self.rd16(sp);
                let ne = self.s.not01(e);
                let two = self.s.addk(sp, 2);
                let two = self.s.andk(two, 0xFFFF);
                let keep = self.s.select(ne, two, sp);
                self.s.set(S, keep);
                self.s.branch(ne, 2, pc_short);
                let pc = self.pull_list(S, U, 0xFE).unwrap();
                self.s.jump(pc);
                return false;
            }
            0x3C => {
                let i = self.fetch();
                let v = self.cc();
                let r = self.s.andk(v, i);
                let r = self.s.ork(r, 0x80);
                self.set_cc(r);
                self.push_list(S, U, 0xFF);
                self.flag(WAIT, 2);
                self.s.halt();
                return false;
            }
            0x3D => {
                let (a, b) = (self.s.get(A), self.s.get(B));
                let r = self.s.mul(a, b);
                self.set_d(r);
                let z = self.s.eqk(r, 0);
                self.s.set(Z, z);
                let c = self.s.bit(r, 7);
                self.s.set(C, c);
            }
            0x3F => return self.swi(1),
            0x80..=0xFF => {
                let m = op >> 4 & 3;
                let r = if op & 0x40 == 0 { A } else { B };
                match op & 15 {
                    0x3 => {
                        let v = self.arg16(m);
                        let d = self.d();
                        let t = if r == A { self.sub(d, v, false, 16) } else { self.add(d, v, false, 16) };
                        self.set_d(t);
                    }
                    0x7 => {
                        if m == 0 {
                            self.fetch();
                            return true;
                        }
                        let a = self.addr(m);
                        let v = self.s.get(r);
                        self.nz0(v, 8);
                        self.s.write8(a, v);
                    }
                    0xC if r == A => {
                        let v = self.arg16(m);
                        let x = self.s.get(X);
                        self.sub(x, v, false, 16);
                    }
                    0xC => {
                        let v = self.arg16(m);
                        self.nz0(v, 16);
                        self.set_d(v);
                    }
                    0xD if r == A => {
                        // JSR (BSR traité plus haut).
                        let a = self.addr(m);
                        let pc = self.pc;
                        let p = self.s.k(pc);
                        self.push16(S, p);
                        self.s.jump(a);
                        return false;
                    }
                    0xD => {
                        if m == 0 {
                            return true;
                        }
                        let a = self.addr(m);
                        let v = self.d();
                        self.nz0(v, 16);
                        self.wr16(a, v);
                    }
                    0xE => {
                        let v = self.arg16(m);
                        self.nz0(v, 16);
                        self.s.set(if r == A { X } else { U }, v);
                    }
                    0xF => {
                        if m == 0 {
                            self.fetch16();
                            return true;
                        }
                        let a = self.addr(m);
                        let v = self.s.get(if r == A { X } else { U });
                        self.nz0(v, 16);
                        self.wr16(a, v);
                    }
                    n => {
                        let v = self.arg8(m);
                        let a = self.s.get(r);
                        let t = match n {
                            0x0 => self.sub(a, v, false, 8),
                            0x1 => {
                                self.sub(a, v, false, 8);
                                return true;
                            }
                            0x2 => self.sub(a, v, true, 8),
                            0x4 | 0x5 => {
                                let t = self.s.and(a, v);
                                self.nz0(t, 8);
                                if n == 5 {
                                    return true;
                                }
                                t
                            }
                            0x6 => {
                                self.nz0(v, 8);
                                v
                            }
                            0x8 => {
                                let t = self.s.xor(a, v);
                                self.nz0(t, 8);
                                t
                            }
                            0x9 => self.add(a, v, true, 8),
                            0xA => {
                                let t = self.s.or(a, v);
                                self.nz0(t, 8);
                                t
                            }
                            _ => self.add(a, v, false, 8),
                        };
                        self.s.set(r, t);
                    }
                }
            }
            _ => {}
        }
        true
    }
}

impl Isa for M6809 {
    const PAGE_BITS: u32 = 8;
    const ADDR_BITS: u32 = 16;
    fn step<T: Sem>(s: &mut T, pc: u32) -> (u32, bool) {
        let mut c = Cpu { s, pc };
        let op = c.fetch();
        let n = match op {
            // Durée comptée avec les registres empilés.
            0x3B => 4,
            0x3C => 8,
            0x3F => 0,
            _ => CYC[op as usize] as u32,
        };
        c.s.cycles(n);
        let open = c.exec(op);
        (c.pc, open)
    }
}

pub fn reset_regs() -> [u32; REGS] {
    let mut r = [0; REGS];
    r[I] = 1;
    r[F] = 1;
    r
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Irq {
    Nmi,
    Firq,
    Irq,
}

/// Interruption (vrai si elle est prise ; SYNC est réveillé même si elle est masquée).
pub fn interrupt<H_: Host>(m: &mut Interp<M6809, H_>, kind: Irq) -> bool {
    let masked = match kind {
        Irq::Nmi => false,
        Irq::Firq => m.st.r[F] != 0,
        Irq::Irq => m.st.r[I] != 0,
    };
    let wait = m.st.r[WAIT];
    if masked {
        if wait == 1 {
            m.st.halted = 0;
            m.st.r[WAIT] = 0;
        }
        return false;
    }
    m.st.halted = 0;
    m.st.r[WAIT] = 0;
    let pc = m.st.pc;
    let mut c = Cpu { s: m, pc };
    if wait != 2 {
        c.flag(E, (kind != Irq::Firq) as u32);
        c.push_list(S, U, if kind == Irq::Firq { 0x81 } else { 0xFF });
        c.s.cycles(7);
    } else {
        c.s.cycles(7);
    }
    c.flag(I, 1);
    if kind != Irq::Irq {
        c.flag(F, 1);
    }
    c.vector(match kind {
        Irq::Nmi => 0xFFFC,
        Irq::Firq => 0xFFF6,
        Irq::Irq => 0xFFF8,
    });
    true
}

#[cfg(test)]
mod tests {
    use super::super::sem::testing::*;
    use super::super::sem::State;
    use super::*;

    #[test]
    fn random() {
        random_blocks::<M6809>(
            16,
            40_000,
            24,
            |g, st: &mut State| {
                for r in [A, B, DP] {
                    st.r[r] = g.next() & 0xFF;
                }
                for r in [X, Y, U, S] {
                    st.r[r] = g.next() & 0xFFFF;
                }
                for r in E..=C {
                    st.r[r] = g.next() & 1;
                }
                st.pc = 0x4000 + (g.next() & 0x1F00);
            },
            |g| g.next() as u8,
        );
    }

    /// Durées et résultats relevés dans le manuel de Motorola (MC6809E).
    #[test]
    fn manual() {
        let run = |code: &[u8], set: &dyn Fn(&mut State, &mut Flat)| {
            let mut bus = Flat::new(16);
            for (i, &b) in code.iter().enumerate() {
                bus.ram[0x1000 + i] = b;
            }
            let mut st = State::default();
            st.pc = 0x1000;
            st.r[S] = 0x8000;
            st.r[U] = 0x7000;
            set(&mut st, &mut bus);
            let c = Interp::<M6809, Flat>::step(&mut st, &mut bus);
            (c, st, bus)
        };
        let t = |code: &[u8], cycles: u32| {
            let (c, _, _) = run(code, &|_, _| {});
            assert_eq!(c, cycles, "{code:02X?}");
        };
        for (code, n) in [
            (&[0x86u8, 1][..], 2), (&[0x96, 1], 4), (&[0xB6, 1, 2], 5), (&[0xA6, 0x84], 4), (&[0xA6, 0x01], 5), (&[0xA6, 0x80], 6), (&[0xA6, 0x81], 7), (&[0xA6, 0x88, 1], 5), (&[0xA6, 0x89, 1, 2], 8),
            (&[0xA6, 0x8B], 8), (&[0xA6, 0x8C, 1], 5), (&[0xA6, 0x8D, 0, 1], 9), (&[0xA6, 0x9F, 1, 2], 9), (&[0xA6, 0x94], 7), (&[0xA6, 0x91], 10), (&[0xA6, 0x86], 5), (&[0x8E, 1, 2], 3), (&[0x10, 0x8E, 1, 2], 4),
            (&[0x10, 0x83, 1, 2], 5), (&[0x10, 0xB3, 1, 2], 8), (&[0x11, 0x93, 1], 7), (&[0xC3, 1, 2], 4), (&[0xF3, 1, 2], 7), (&[0x3D], 11), (&[0x34, 0xFF], 17), (&[0x35, 0x7F], 15), (&[0x39], 5), (&[0x17, 0, 0], 9),
            (&[0x8D, 0], 7), (&[0xBD, 1, 2], 8), (&[0x9D, 2], 7), (&[0x7E, 1, 2], 4), (&[0x10, 0x26, 0, 1], 6), (&[0x10, 0x27, 0, 1], 5), (&[0x16, 0, 1], 5), (&[0x3F], 19), (&[0x10, 0x3F], 20), (&[0x3C, 0xFF], 20), (&[0x1E, 0x12], 8), (&[0x1F, 0x12], 6),
            (&[0x0F, 1], 6), (&[0x7F, 1, 2], 7), (&[0x6F, 0x84], 6), (&[0x4F], 2), (&[0x1A, 0], 3), (&[0x1C, 0], 3), (&[0x30, 0x01], 5), (&[0xCC, 1, 2], 3), (&[0xFD, 1, 2], 6), (&[0x10, 0xBF, 1, 2], 7), (&[0x20, 0], 3), (&[0x3A], 3), (&[0x13], 4),
        ] {
            t(code, n);
        }
        // RTI : 15 cycles (tout), 6 (PC seul).
        assert_eq!(run(&[0x3B], &|_, b| b.ram[0x8000] = 0x80).0, 15);
        assert_eq!(run(&[0x3B], &|_, _| {}).0, 6);
        // DAA : 45 + 38 = 83.
        let (_, st, _) = run(&[0x19], &|st, _| st.r[A] = 0x7D);
        assert_eq!((st.r[A], st.r[C]), (0x83, 0));
        // MUL : C = bit 7.
        let (_, st, _) = run(&[0x3D], &|st, _| (st.r[A], st.r[B]) = (12, 100));
        assert_eq!((st.r[A], st.r[B], st.r[C]), (4, 0xB0, 1));
        // ABX, LEAX -1,X, TFR A,X (0xFF en octet fort).
        assert_eq!(run(&[0x30, 0x1F], &|st, _| st.r[X] = 1).1.r[Z], 1);
        assert_eq!(run(&[0x1F, 0x81], &|st, _| st.r[A] = 0x12).1.r[X], 0xFF12);
        // SUBD : drapeaux.
        let (_, st, _) = run(&[0x83, 0x80, 0x00], &|st, _| (st.r[A], st.r[B]) = (0x7F, 0xFF));
        assert_eq!((st.r[A], st.r[B], st.r[N], st.r[Z], st.r[V], st.r[C]), (0xFF, 0xFF, 1, 0, 1, 1));
    }
}
