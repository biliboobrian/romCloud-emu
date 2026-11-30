//! Famille 6502 : NMOS (décimal et instructions non documentées compris), 65C02 (WDC : bits, WAI, STP) et
//! HuC6280 (MMU, T, transferts de blocs). Le mode décimal fait partie de la clé des blocs.
use super::sem::{Host, Interp, Isa, Sem, State, REGS};

pub const A: usize = 0;
pub const X: usize = 1;
pub const Y: usize = 2;
pub const S: usize = 3;
pub const C: usize = 4;
pub const Z: usize = 5;
pub const I: usize = 6;
pub const D: usize = 7;
pub const V: usize = 8;
pub const N: usize = 9;
/// HuC6280 : drapeau T, registres de pages (8), vitesse (1 : rapide).
pub const T: usize = 10;
pub const MPR: usize = 11;
pub const SPEED: usize = 19;

pub const NMOS: u8 = 0;
pub const CMOS: u8 = 1;
pub const HUC: u8 = 2;

pub struct M6502<const K: u8>;

const CYC_NMOS: [u8; 256] = [
    7, 6, 2, 8, 3, 3, 5, 5, 3, 2, 2, 2, 4, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7, //
    6, 6, 2, 8, 3, 3, 5, 5, 4, 2, 2, 2, 4, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7, //
    6, 6, 2, 8, 3, 3, 5, 5, 3, 2, 2, 2, 3, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7, //
    6, 6, 2, 8, 3, 3, 5, 5, 4, 2, 2, 2, 5, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7, //
    2, 6, 2, 6, 3, 3, 3, 3, 2, 2, 2, 2, 4, 4, 4, 4, 2, 6, 2, 6, 4, 4, 4, 4, 2, 5, 2, 5, 5, 5, 5, 5, //
    2, 6, 2, 6, 3, 3, 3, 3, 2, 2, 2, 2, 4, 4, 4, 4, 2, 5, 2, 5, 4, 4, 4, 4, 2, 4, 2, 4, 4, 4, 4, 4, //
    2, 6, 2, 8, 3, 3, 5, 5, 2, 2, 2, 2, 4, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7, //
    2, 6, 2, 8, 3, 3, 5, 5, 2, 2, 2, 2, 4, 4, 6, 6, 2, 5, 2, 8, 4, 4, 6, 6, 2, 4, 2, 7, 4, 4, 7, 7,
];
const CYC_CMOS: [u8; 256] = [
    7, 6, 2, 1, 5, 3, 5, 5, 3, 2, 2, 1, 6, 4, 6, 5, 2, 5, 5, 1, 5, 4, 6, 5, 2, 4, 2, 1, 6, 4, 6, 5, //
    6, 6, 2, 1, 3, 3, 5, 5, 4, 2, 2, 1, 4, 4, 6, 5, 2, 5, 5, 1, 4, 4, 6, 5, 2, 4, 2, 1, 4, 4, 6, 5, //
    6, 6, 2, 1, 3, 3, 5, 5, 3, 2, 2, 1, 3, 4, 6, 5, 2, 5, 5, 1, 4, 4, 6, 5, 2, 4, 3, 1, 8, 4, 6, 5, //
    6, 6, 2, 1, 3, 3, 5, 5, 4, 2, 2, 1, 6, 4, 6, 5, 2, 5, 5, 1, 4, 4, 6, 5, 2, 4, 4, 1, 6, 4, 6, 5, //
    2, 6, 2, 1, 3, 3, 3, 5, 2, 2, 2, 1, 4, 4, 4, 5, 2, 6, 5, 1, 4, 4, 4, 5, 2, 5, 2, 1, 4, 5, 5, 5, //
    2, 6, 2, 1, 3, 3, 3, 5, 2, 2, 2, 1, 4, 4, 4, 5, 2, 5, 5, 1, 4, 4, 4, 5, 2, 4, 2, 1, 4, 4, 4, 5, //
    2, 6, 2, 1, 3, 3, 5, 5, 2, 2, 2, 3, 4, 4, 6, 5, 2, 5, 5, 1, 4, 4, 6, 5, 2, 4, 3, 3, 4, 4, 7, 5, //
    2, 6, 2, 1, 3, 3, 5, 5, 2, 2, 2, 1, 4, 4, 6, 5, 2, 5, 5, 1, 4, 4, 6, 5, 2, 4, 4, 1, 4, 4, 7, 5,
];
const CYC_HUC: [u8; 256] = [
    8, 7, 3, 4, 6, 4, 6, 7, 3, 2, 2, 2, 7, 5, 7, 6, 2, 7, 7, 4, 6, 4, 6, 7, 2, 5, 2, 2, 7, 5, 7, 6, //
    7, 7, 3, 4, 4, 4, 6, 7, 4, 2, 2, 2, 5, 5, 7, 6, 2, 7, 7, 2, 4, 4, 6, 7, 2, 5, 2, 2, 5, 5, 7, 6, //
    7, 7, 3, 4, 8, 4, 6, 7, 3, 2, 2, 2, 4, 5, 7, 6, 2, 7, 7, 5, 3, 4, 6, 7, 2, 5, 3, 2, 2, 5, 7, 6, //
    7, 7, 2, 2, 4, 4, 6, 7, 4, 2, 2, 2, 7, 5, 7, 6, 2, 7, 7, 0, 4, 4, 6, 7, 2, 5, 4, 2, 7, 5, 7, 6, //
    4, 7, 2, 7, 4, 4, 4, 7, 2, 2, 2, 2, 5, 5, 5, 6, 2, 7, 7, 8, 4, 4, 4, 7, 2, 5, 2, 2, 5, 5, 5, 6, //
    2, 7, 2, 7, 4, 4, 4, 7, 2, 2, 2, 2, 5, 5, 5, 6, 2, 7, 7, 8, 4, 4, 4, 7, 2, 5, 2, 2, 5, 5, 5, 6, //
    2, 7, 2, 0, 4, 4, 6, 7, 2, 2, 2, 2, 5, 5, 7, 6, 2, 7, 7, 0, 3, 4, 6, 7, 2, 5, 3, 2, 2, 5, 7, 6, //
    2, 7, 2, 0, 4, 4, 6, 7, 2, 2, 2, 2, 5, 5, 7, 6, 2, 7, 7, 0, 2, 4, 6, 7, 2, 5, 4, 2, 2, 5, 7, 6,
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Am {
    Imp,
    Imm,
    Zp,
    Zpx,
    Zpy,
    Abs,
    Abx,
    Aby,
    Inx,
    Iny,
    /// (zp) du 65C02.
    Inz,
}

/// Mode d'adressage des colonnes régulières du jeu d'instructions.
fn am(op: u8, k: u8) -> Am {
    let y = op & 0x10 != 0;
    match op & 0x1F {
        0x01 | 0x03 => Am::Inx,
        0x11 | 0x13 => Am::Iny,
        0x12 if k != NMOS => Am::Inz,
        0x04..=0x07 => Am::Zp,
        0x14..=0x17 => {
            if matches!(op & 0xC0, 0x80) && op & 3 >= 2 {
                Am::Zpy
            } else {
                Am::Zpx
            }
        }
        0x09 | 0x0B | 0x00 | 0x02 => Am::Imm,
        0x0C..=0x0F => Am::Abs,
        0x19 | 0x1B => Am::Aby,
        0x1C..=0x1F => {
            if matches!(op & 0xC0, 0x80) && op & 3 >= 2 {
                Am::Aby
            } else {
                Am::Abx
            }
        }
        _ => {
            let _ = y;
            Am::Imp
        }
    }
}

struct Cpu<'a, S: Sem, const K: u8> {
    s: &'a mut S,
    pc: u32,
    /// Bit 0 : décimal, 1 : T (HuC6280), au début de l'instruction.
    mode: u32,
}

impl<S: Sem, const K: u8> Cpu<'_, S, K> {
    fn fetch(&mut self) -> u32 {
        let v = self.s.code(self.pc) as u32;
        self.pc = (self.pc + 1) & 0xFFFF;
        v
    }
    fn fetch16(&mut self) -> u32 {
        let l = self.fetch();
        l | self.fetch() << 8
    }
    /// Adresse physique (HuC6280 : registres de pages).
    fn phys(&mut self, a: S::V) -> S::V {
        if K != HUC {
            return a;
        }
        let p = self.s.shrk(a, 13);
        let mut m = self.s.get(MPR);
        for i in 1..8 {
            let c = self.s.eqk(p, i as u32);
            let v = self.s.get(MPR + i);
            m = self.s.select(c, v, m);
        }
        let h = self.s.shlk(m, 13);
        let l = self.s.andk(a, 0x1FFF);
        self.s.or(h, l)
    }
    /// Adresse physique d'une page logique connue à la traduction.
    fn phys_page(&mut self, page: usize, a: S::V) -> S::V {
        if K != HUC {
            return a;
        }
        let m = self.s.get(MPR + page);
        let h = self.s.shlk(m, 13);
        let l = self.s.andk(a, 0x1FFF);
        self.s.or(h, l)
    }
    fn rd(&mut self, a: S::V) -> S::V {
        let a = self.phys(a);
        self.s.read8(a)
    }
    fn wr(&mut self, a: S::V, v: S::V) {
        let a = self.phys(a);
        self.s.write8(a, v)
    }
    /// Page zéro (0x2000 sur le HuC6280).
    fn rdz(&mut self, a: S::V) -> S::V {
        let a = self.phys_page(1, a);
        self.s.read8(a)
    }
    fn wrz(&mut self, a: S::V, v: S::V) {
        let a = self.phys_page(1, a);
        self.s.write8(a, v)
    }
    fn zp16(&mut self, z: S::V) -> S::V {
        let l = self.rdz(z);
        let z1 = self.s.addk(z, 1);
        let z1 = self.s.andk(z1, 0xFF);
        let h = self.rdz(z1);
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn push(&mut self, v: S::V) {
        let sp = self.s.get(S);
        let a = self.s.ork(sp, 0x100);
        self.wrz(a, v);
        let n = self.s.addk(sp, 0xFF);
        let n = self.s.andk(n, 0xFF);
        self.s.set(S, n);
    }
    fn pull(&mut self) -> S::V {
        let sp = self.s.get(S);
        let n = self.s.addk(sp, 1);
        let n = self.s.andk(n, 0xFF);
        self.s.set(S, n);
        let a = self.s.ork(n, 0x100);
        self.rdz(a)
    }
    fn push16k(&mut self, v: u32) {
        let h = self.s.k(v >> 8);
        self.push(h);
        let l = self.s.k(v & 0xFF);
        self.push(l);
    }
    fn pull16(&mut self) -> S::V {
        let l = self.pull();
        let h = self.pull();
        let h = self.s.shlk(h, 8);
        self.s.or(h, l)
    }
    fn nz(&mut self, v: S::V) {
        let n = self.s.bit(v, 7);
        self.s.set(N, n);
        let z = self.s.eqk(v, 0);
        self.s.set(Z, z);
    }
    fn load(&mut self, r: usize, v: S::V) {
        self.s.set(r, v);
        self.nz(v);
    }
    /// P empilé (B selon `brk`).
    fn pack(&mut self, brk: bool) -> S::V {
        let mut p = self.s.k(if K == HUC { 0 } else { 0x20 } | if brk { 0x10 } else { 0 });
        for (r, b) in [(C, 0), (Z, 1), (I, 2), (D, 3), (V, 6), (N, 7)] {
            let v = self.s.get(r);
            let v = self.s.shlk(v, b);
            p = self.s.or(p, v);
        }
        if K == HUC {
            let t = self.s.get(T);
            let t = self.s.shlk(t, 5);
            p = self.s.or(p, t);
        }
        p
    }
    fn unpack(&mut self, p: S::V) {
        for (r, b) in [(C, 0), (Z, 1), (I, 2), (D, 3), (V, 6), (N, 7)] {
            let v = self.s.bit(p, b);
            self.s.set(r, v);
        }
        if K == HUC {
            let v = self.s.bit(p, 5);
            self.s.set(T, v);
        }
    }

    /// Adresse de l'opérande ; `penalty` : un cycle de plus si la page change.
    fn ea(&mut self, m: Am, penalty: bool) -> (S::V, bool) {
        let cross = |c: &mut Self, base: S::V, t: S::V| {
            if penalty && K != HUC {
                let x = c.s.xor(base, t);
                let x = c.s.shrk(x, 8);
                let n = c.s.nek(x, 0);
                c.s.cycles_v(n);
            }
        };
        match m {
            Am::Zp => {
                let a = self.fetch();
                (self.s.k(a), true)
            }
            Am::Zpx | Am::Zpy => {
                let a = self.fetch();
                let i = self.s.get(if m == Am::Zpx { X } else { Y });
                let t = self.s.addk(i, a);
                (self.s.andk(t, 0xFF), true)
            }
            Am::Abs => {
                let a = self.fetch16();
                (self.s.k(a), false)
            }
            Am::Abx | Am::Aby => {
                let a = self.fetch16();
                let b = self.s.k(a);
                let i = self.s.get(if m == Am::Abx { X } else { Y });
                let t = self.s.add(b, i);
                cross(self, b, t);
                (self.s.andk(t, 0xFFFF), false)
            }
            Am::Inx => {
                let z = self.fetch();
                let x = self.s.get(X);
                let t = self.s.addk(x, z);
                let t = self.s.andk(t, 0xFF);
                (self.zp16(t), false)
            }
            Am::Iny => {
                let z = self.fetch();
                let z = self.s.k(z);
                let b = self.zp16(z);
                let y = self.s.get(Y);
                let t = self.s.add(b, y);
                cross(self, b, t);
                (self.s.andk(t, 0xFFFF), false)
            }
            Am::Inz => {
                let z = self.fetch();
                let z = self.s.k(z);
                (self.zp16(z), false)
            }
            Am::Imm | Am::Imp => unreachable!(),
        }
    }
    fn value(&mut self, m: Am) -> S::V {
        if m == Am::Imm {
            let v = self.fetch();
            return self.s.k(v);
        }
        let (a, z) = self.ea(m, true);
        if z {
            self.rdz(a)
        } else {
            self.rd(a)
        }
    }
    fn store(&mut self, (a, z): (S::V, bool), v: S::V) {
        if z {
            self.wrz(a, v)
        } else {
            self.wr(a, v)
        }
    }

    fn adc_bin(&mut self, a: S::V, v: S::V) -> S::V {
        let c = self.s.get(C);
        let t = self.s.add(a, v);
        let t = self.s.add(t, c);
        let co = self.s.shrk(t, 8);
        self.s.set(C, co);
        let x = self.s.xor(a, t);
        let y = self.s.xor(v, t);
        let o = self.s.and(x, y);
        let o = self.s.bit(o, 7);
        self.s.set(V, o);
        self.s.andk(t, 0xFF)
    }
    /// ADC décimal : résultat ; drapeaux selon le circuit.
    fn adc(&mut self, a: S::V, v: S::V) -> S::V {
        if self.mode & 1 == 0 {
            let r = self.adc_bin(a, v);
            self.nz(r);
            return r;
        }
        let c = self.s.get(C);
        let (al, vl) = (self.s.andk(a, 15), self.s.andk(v, 15));
        let lo = self.s.add(al, vl);
        let lo = self.s.add(lo, c);
        let nine = self.s.k(9);
        let adj = self.s.ltu(nine, lo);
        let six = self.s.addk(lo, 6);
        let lo2 = self.s.select(adj, six, lo);
        let (ah, vh) = (self.s.shrk(a, 4), self.s.shrk(v, 4));
        let hi = self.s.add(ah, vh);
        let hc = self.s.shrk(lo2, 4);
        let hc = self.s.nek(hc, 0);
        let hi = self.s.add(hi, hc);
        let bin = self.s.add(a, v);
        let bin = self.s.add(bin, c);
        // V et N : avant la correction du chiffre fort.
        let h4 = self.s.shlk(hi, 4);
        let x = self.s.xor(a, h4);
        let y = self.s.xor(a, v);
        let ny = self.s.xork(y, 0xFF);
        let o = self.s.and(x, ny);
        let o = self.s.bit(o, 7);
        if K == HUC {
            // V : celui de l'addition binaire (non touché par la correction).
            let _ = o;
        } else {
            self.s.set(V, o);
        }
        if K == NMOS {
            let n = self.s.bit(h4, 7);
            self.s.set(N, n);
            let z = self.s.andk(bin, 0xFF);
            let z = self.s.eqk(z, 0);
            self.s.set(Z, z);
        }
        let hadj = self.s.ltu(nine, hi);
        let h6 = self.s.addk(hi, 6);
        let hi = self.s.select(hadj, h6, hi);
        let co = self.s.shrk(hi, 4);
        let co = self.s.nek(co, 0);
        self.s.set(C, co);
        let r = self.s.shlk(hi, 4);
        let l = self.s.andk(lo2, 15);
        let r = self.s.or(r, l);
        let r = self.s.andk(r, 0xFF);
        if K != NMOS {
            self.nz(r);
            self.s.cycles(1);
        }
        r
    }
    fn sbc(&mut self, a: S::V, v: S::V) -> S::V {
        let nv = self.s.xork(v, 0xFF);
        if self.mode & 1 == 0 {
            let r = self.adc_bin(a, nv);
            self.nz(r);
            return r;
        }
        let c = self.s.get(C);
        let nc = self.s.not01(c);
        let (al, vl) = (self.s.andk(a, 15), self.s.andk(v, 15));
        let lo = self.s.sub(al, vl);
        let lo = self.s.sub(lo, nc);
        let zero = self.s.k(0);
        let lneg = self.s.lts(lo, zero);
        let (ah, vh) = (self.s.shrk(a, 4), self.s.shrk(v, 4));
        let old_v = self.s.get(V);
        let bin = self.adc_bin(a, nv);
        if K == HUC {
            self.s.set(V, old_v);
        }
        let r = if K != CMOS {
            self.nz(bin);
            let l6 = self.s.addk(lo, 0xFFFF_FFFA);
            let lo2 = self.s.select(lneg, l6, lo);
            let hi = self.s.sub(ah, vh);
            let hi = self.s.sub(hi, lneg);
            let hneg = self.s.lts(hi, zero);
            let h6 = self.s.addk(hi, 0xFFFF_FFFA);
            let hi = self.s.select(hneg, h6, hi);
            let r = self.s.shlk(hi, 4);
            let l = self.s.andk(lo2, 15);
            self.s.or(r, l)
        } else {
            // 65C02 : résultat binaire corrigé de 0x60 (emprunt) puis de 6.
            let full = self.s.sub(a, v);
            let full = self.s.sub(full, nc);
            let neg = self.s.lts(full, zero);
            let f60 = self.s.addk(full, 0xFFFF_FFA0);
            let t = self.s.select(neg, f60, full);
            let t6 = self.s.addk(t, 0xFFFF_FFFA);
            self.s.select(lneg, t6, t)
        };
        let r = self.s.andk(r, 0xFF);
        if K != NMOS {
            self.nz(r);
            self.s.cycles(1);
        }
        r
    }
    fn cmp(&mut self, r: S::V, v: S::V) {
        let lt = self.s.ltu(r, v);
        let c = self.s.not01(lt);
        self.s.set(C, c);
        let d = self.s.sub(r, v);
        let d = self.s.andk(d, 0xFF);
        self.nz(d);
    }
    /// ASL, ROL, LSR, ROR (0 à 3).
    fn shift(&mut self, k: u8, v: S::V) -> S::V {
        let c = self.s.get(C);
        let (r, co) = match k & 3 {
            0 | 1 => {
                let t = self.s.shlk(v, 1);
                let co = self.s.bit(v, 7);
                let t = if k == 1 { self.s.or(t, c) } else { t };
                (self.s.andk(t, 0xFF), co)
            }
            _ => {
                let t = self.s.shrk(v, 1);
                let co = self.s.bit(v, 0);
                let t = if k == 3 {
                    let h = self.s.shlk(c, 7);
                    self.s.or(t, h)
                } else {
                    t
                };
                (t, co)
            }
        };
        self.s.set(C, co);
        self.nz(r);
        r
    }
    /// ORA, AND, EOR (0 à 2) avec A ; T du HuC6280 : avec la mémoire pointée par X.
    fn logic(&mut self, k: u8, v: S::V) {
        let f = |c: &mut Self, a: S::V, v: S::V| match k {
            0 => c.s.or(a, v),
            1 => c.s.and(a, v),
            _ => c.s.xor(a, v),
        };
        if K == HUC && self.mode & 2 != 0 {
            let x = self.s.get(X);
            let m = self.rdz(x);
            let r = f(self, m, v);
            self.wrz(x, r);
            self.nz(r);
            self.s.cycles(3);
            return;
        }
        let a = self.s.get(A);
        let r = f(self, a, v);
        self.load(A, r);
    }
    fn adc_op(&mut self, v: S::V) {
        if K == HUC && self.mode & 2 != 0 {
            let x = self.s.get(X);
            let m = self.rdz(x);
            let r = self.adc(m, v);
            self.wrz(x, r);
            self.s.cycles(3);
            return;
        }
        let a = self.s.get(A);
        let r = self.adc(a, v);
        self.s.set(A, r);
    }
    /// Branchement si `c` : 1 cycle de plus, 2 si la page change (HuC6280 : 2).
    fn branch(&mut self, c: S::V) {
        let d = self.fetch() as u8 as i8 as u32;
        let to = self.pc.wrapping_add(d) & 0xFFFF;
        let n = if K == HUC { 2 } else { 1 + ((to ^ self.pc) & 0xFF00 != 0) as u32 };
        let t = self.s.k(to);
        self.s.branch(c, n, t);
    }
    fn transfer_block(&mut self, op: u8) {
        // TII, TDD, TIN, TIA, TAI : un octet par passage, le bloc revient sur lui-même. Registres internes :
        // source, destination, longueur et alternance dans les cases 20 à 23.
        let (src, dst, len) = (self.fetch16(), self.fetch16(), self.fetch16());
        let start = (self.pc + 0x1_0000 - 7) & 0xFFFF;
        const ON: usize = 20;
        let on = self.s.get(ON);
        let first = self.s.eqk(on, 0);
        // Début : Y, A, X empilés (et dépilés à la fin).
        let idx = |c: &mut Self, r: usize, k: u32| {
            let kk = c.s.k(k);
            let cur = c.s.get(r);
            c.s.select(first, kk, cur)
        };
        let (cs, cd, cl) = (idx(self, 21, src), idx(self, 22, dst), idx(self, 23, len));
        let alt = {
            let z = self.s.k(0);
            let cur = self.s.get(24);
            self.s.select(first, z, cur)
        };
        let sp0 = self.s.get(S);
        for (r, i) in [(Y, 0u32), (A, 0xFF), (X, 0xFE)] {
            // Aux passages suivants, la pile est réécrite telle quelle.
            let a = self.s.addk(sp0, i);
            let a = self.s.andk(a, 0xFF);
            let a = self.s.ork(a, 0x100);
            let v = self.s.get(r);
            let old = self.rdz(a);
            let v = self.s.select(first, v, old);
            self.wrz(a, v);
        }
        let sa = if op == 0xF3 { self.s.add(cs, alt) } else { cs };
        let da = if op == 0xE3 { self.s.add(cd, alt) } else { cd };
        let sa = self.s.andk(sa, 0xFFFF);
        let da = self.s.andk(da, 0xFFFF);
        let v = self.rd(sa);
        self.wr(da, v);
        let step = |c: &mut Self, v: S::V, d: u32| {
            let t = c.s.addk(v, d);
            c.s.andk(t, 0xFFFF)
        };
        let ns = match op {
            0xC3 => step(self, cs, 0xFFFF),
            0xF3 => cs,
            _ => step(self, cs, 1),
        };
        let nd = match op {
            0xC3 => step(self, cd, 0xFFFF),
            0xD3 | 0xE3 => cd,
            _ => step(self, cd, 1),
        };
        let nl = step(self, cl, 0xFFFF);
        let nalt = self.s.not01(alt);
        self.s.set(21, ns);
        self.s.set(22, nd);
        self.s.set(23, nl);
        self.s.set(24, nalt);
        let seventeen = self.s.k(17);
        let zero = self.s.k(0);
        let base = self.s.select(first, seventeen, zero);
        self.s.cycles_v(base);
        self.s.cycles(6);
        let more = self.s.nek(nl, 0);
        self.s.set(ON, more);
        let t = self.s.k(start);
        self.s.branch(more, 0, t);
    }
}

impl<const K: u8> Isa for M6502<K> {
    const PAGE_BITS: u32 = 8;
    const ADDR_BITS: u32 = if K == HUC { 21 } else { 16 };

    fn mode(st: &State) -> u32 {
        st.r[D] & 1 | if K == HUC { (st.r[T] & 1) << 1 } else { 0 }
    }
    fn code_addr(st: &State, pc: u32) -> u32 {
        if K == HUC {
            st.r[MPR + (pc as usize >> 13 & 7)] << 13 | pc & 0x1FFF
        } else {
            pc
        }
    }

    fn step<S_: Sem>(s: &mut S_, pc: u32) -> (u32, bool) {
        let mode = s.mode();
        let mut c = Cpu::<S_, K> { s, pc, mode };
        let op = c.fetch() as u8;
        c.s.cycles(match K {
            NMOS => CYC_NMOS,
            CMOS => CYC_CMOS,
            _ => CYC_HUC,
        }[op as usize] as u32);
        // T ne dure qu'une instruction.
        let huc_t = K == HUC && c.mode & 2 != 0;
        if huc_t {
            let z = c.s.k(0);
            c.s.set(T, z);
        }
        let open = c.exec(op);
        let pc = c.pc;
        (pc, open && !huc_t)
    }
}

impl<S_: Sem, const K: u8> Cpu<'_, S_, K> {
    fn flag(&mut self, r: usize, v: u32) {
        let k = self.s.k(v);
        self.s.set(r, k);
    }
    fn moved(&mut self, from: usize, to: usize) {
        let v = self.s.get(from);
        self.load(to, v);
    }
    fn swap(&mut self, a: usize, b: usize) {
        let (x, y) = (self.s.get(a), self.s.get(b));
        self.s.set(a, y);
        self.s.set(b, x);
    }
    fn bump(&mut self, r: usize, d: u32) {
        let v = self.s.get(r);
        let v = self.s.addk(v, d);
        let v = self.s.andk(v, 0xFF);
        self.load(r, v);
    }
    /// Lecture, modification, écriture.
    fn rmw(&mut self, m: Am, f: impl FnOnce(&mut Self, S_::V) -> S_::V) -> S_::V {
        let ea = self.ea(m, false);
        let v = if ea.1 { self.rdz(ea.0) } else { self.rd(ea.0) };
        let r = f(self, v);
        self.store(ea, r);
        r
    }
    fn inc(&mut self, v: S_::V, d: u32) -> S_::V {
        let t = self.s.addk(v, d);
        self.s.andk(t, 0xFF)
    }

    fn exec(&mut self, op: u8) -> bool {
        let k = K;
        let m = am(op, k);
        // Colonne 1 (et 2 du 65C02) : ORA, AND, EOR, ADC, STA, LDA, CMP, SBC.
        if op & 3 == 1 && op != 0x89 || (k != NMOS && op & 0x1F == 0x12) {
            match op >> 5 {
                0 => {
                    let v = self.value(m);
                    self.logic(0, v)
                }
                1 => {
                    let v = self.value(m);
                    self.logic(1, v)
                }
                2 => {
                    let v = self.value(m);
                    self.logic(2, v)
                }
                3 => {
                    let v = self.value(m);
                    self.adc_op(v)
                }
                4 => {
                    let ea = self.ea(m, false);
                    let a = self.s.get(A);
                    self.store(ea, a)
                }
                5 => {
                    let v = self.value(m);
                    self.load(A, v)
                }
                6 => {
                    let v = self.value(m);
                    let a = self.s.get(A);
                    self.cmp(a, v)
                }
                _ => {
                    let v = self.value(m);
                    let a = self.s.get(A);
                    let r = self.sbc(a, v);
                    self.s.set(A, r)
                }
            }
            return true;
        }
        match op {
            0x00 => {
                let ret = self.pc + 1 & 0xFFFF;
                self.push16k(ret);
                let p = self.pack(true);
                self.push(p);
                self.flag(I, 1);
                if k != NMOS {
                    self.flag(D, 0);
                }
                if k == HUC {
                    self.flag(T, 0);
                }
                let a = self.s.k(if k == HUC { 0xFFF6 } else { 0xFFFE });
                let l = self.rd(a);
                let a1 = self.s.addk(a, 1);
                let h = self.rd(a1);
                let h = self.s.shlk(h, 8);
                let to = self.s.or(h, l);
                self.s.jump(to);
                return false;
            }
            0x20 => {
                // L'octet fort est lu après l'empilement (visible si la pile recouvre le programme).
                let to = self.fetch16();
                let ret = self.pc.wrapping_sub(1) & 0xFFFF;
                self.push16k(ret);
                let t = self.s.k(to);
                self.s.jump(t);
                return false;
            }
            0x40 => {
                let p = self.pull();
                self.unpack(p);
                let to = self.pull16();
                self.s.jump(to);
                return false;
            }
            0x60 => {
                let t = self.pull16();
                let t = self.s.addk(t, 1);
                let t = self.s.andk(t, 0xFFFF);
                self.s.jump(t);
                return false;
            }
            0x4C => {
                let to = self.fetch16();
                let t = self.s.k(to);
                self.s.jump(t);
                return false;
            }
            0x6C => {
                let p = self.fetch16();
                // NMOS : l'octet fort est lu dans la même page.
                let p1 = if k == NMOS { p & 0xFF00 | (p + 1) & 0xFF } else { (p + 1) & 0xFFFF };
                let (a, b) = (self.s.k(p), self.s.k(p1));
                let l = self.rd(a);
                let h = self.rd(b);
                let h = self.s.shlk(h, 8);
                let to = self.s.or(h, l);
                self.s.jump(to);
                return false;
            }
            0x08 => {
                let p = self.pack(true);
                self.push(p);
            }
            0x28 => {
                let p = self.pull();
                self.unpack(p);
                return false;
            }
            0x48 => {
                let a = self.s.get(A);
                self.push(a);
            }
            0x68 => {
                let v = self.pull();
                self.load(A, v);
            }
            0x10 | 0x30 | 0x50 | 0x70 | 0x90 | 0xB0 | 0xD0 | 0xF0 => {
                let r = [N, V, C, Z][(op >> 6) as usize];
                let f = self.s.get(r);
                let c = if op & 0x20 != 0 { f } else { self.s.not01(f) };
                self.branch(c);
            }
            0x18 => self.flag(C, 0),
            0x38 => self.flag(C, 1),
            0x58 | 0x78 => {
                self.flag(I, (op == 0x78) as u32);
                return false;
            }
            0xB8 => self.flag(V, 0),
            0xD8 | 0xF8 => {
                self.flag(D, (op == 0xF8) as u32);
                return false;
            }
            0x88 => self.bump(Y, 0xFF),
            0xC8 => self.bump(Y, 1),
            0xCA => self.bump(X, 0xFF),
            0xE8 => self.bump(X, 1),
            0x8A => self.moved(X, A),
            0x98 => self.moved(Y, A),
            0x9A => {
                let v = self.s.get(X);
                self.s.set(S, v);
            }
            0xA8 => self.moved(A, Y),
            0xAA => self.moved(A, X),
            0xBA => self.moved(S, X),
            0xEA => {}
            0x0A | 0x2A | 0x4A | 0x6A => {
                let a = self.s.get(A);
                let r = self.shift(op >> 5, a);
                self.s.set(A, r);
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E | 0x46 | 0x4E | 0x56 | 0x5E | 0x66 | 0x6E | 0x76 | 0x7E => {
                if k == CMOS && m == Am::Abx {
                    // 65C02 : le cycle de page n'est compté que s'il y a lieu.
                    let ea = self.ea(m, true);
                    let v = self.rd(ea.0);
                    let r = self.shift(op >> 5, v);
                    self.store(ea, r);
                } else {
                    self.rmw(m, |c, v| c.shift(op >> 5, v));
                }
            }
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                self.rmw(m, |c, v| {
                    let r = c.inc(v, if op & 0x20 != 0 { 1 } else { 0xFF });
                    c.nz(r);
                    r
                });
            }
            0x24 | 0x2C => {
                let v = self.value(m);
                self.bit_flags(v);
            }
            0x84 | 0x8C | 0x94 | 0x86 | 0x8E | 0x96 => {
                let ea = self.ea(m, false);
                let v = self.s.get(if op & 2 != 0 { X } else { Y });
                self.store(ea, v);
            }
            0xA0 | 0xA4 | 0xAC | 0xB4 | 0xBC => {
                let v = self.value(m);
                self.load(Y, v);
            }
            0xA2 | 0xA6 | 0xAE | 0xB6 | 0xBE => {
                let v = self.value(m);
                self.load(X, v);
            }
            0xC0 | 0xC4 | 0xCC | 0xE0 | 0xE4 | 0xEC => {
                let v = self.value(m);
                let r = self.s.get(if op & 0x20 != 0 { X } else { Y });
                self.cmp(r, v);
            }
            _ if k == NMOS => return self.undocumented(op, m),
            _ => return self.cmos(op),
        }
        true
    }

    fn bit_flags(&mut self, v: S_::V) {
        let a = self.s.get(A);
        let t = self.s.and(a, v);
        let z = self.s.eqk(t, 0);
        self.s.set(Z, z);
        let n = self.s.bit(v, 7);
        self.s.set(N, n);
        let o = self.s.bit(v, 6);
        self.s.set(V, o);
    }

    /// Instructions propres au 65C02 et au HuC6280.
    fn cmos(&mut self, op: u8) -> bool {
        let k = K;
        match op {
            // BIT immédiat : seul Z.
            0x89 => {
                let v = self.value(Am::Imm);
                if k == HUC {
                    self.bit_flags(v);
                } else {
                    let a = self.s.get(A);
                    let t = self.s.and(a, v);
                    let z = self.s.eqk(t, 0);
                    self.s.set(Z, z);
                }
            }
            0x34 | 0x3C => {
                let v = self.value(if op == 0x34 { Am::Zpx } else { Am::Abx });
                self.bit_flags(v);
            }
            0x04 | 0x0C | 0x14 | 0x1C => {
                // TSB, TRB.
                let set = op & 0x10 == 0;
                self.rmw(if op & 8 != 0 { Am::Abs } else { Am::Zp }, |c, v| {
                    let a = c.s.get(A);
                    let t = c.s.and(a, v);
                    let z = c.s.eqk(t, 0);
                    c.s.set(Z, z);
                    if k == HUC {
                        let n = c.s.bit(v, 7);
                        c.s.set(N, n);
                        let o = c.s.bit(v, 6);
                        c.s.set(V, o);
                    }
                    if set {
                        c.s.or(v, a)
                    } else {
                        let na = c.s.xork(a, 0xFF);
                        c.s.and(v, na)
                    }
                });
            }
            0x1A => self.bump(A, 1),
            0x3A => self.bump(A, 0xFF),
            0x5A | 0xDA => {
                let v = self.s.get(if op == 0x5A { Y } else { X });
                self.push(v);
            }
            0x7A | 0xFA => {
                let v = self.pull();
                self.load(if op == 0x7A { Y } else { X }, v);
            }
            0x64 | 0x74 | 0x9C | 0x9E => {
                let ea = self.ea(
                    match op {
                        0x64 => Am::Zp,
                        0x74 => Am::Zpx,
                        0x9C => Am::Abs,
                        _ => Am::Abx,
                    },
                    false,
                );
                let z = self.s.k(0);
                self.store(ea, z);
            }
            0x7C => {
                let p = self.fetch16();
                let x = self.s.get(X);
                let a = self.s.addk(x, p);
                let a = self.s.andk(a, 0xFFFF);
                let l = self.rd(a);
                let a1 = self.s.addk(a, 1);
                let a1 = self.s.andk(a1, 0xFFFF);
                let h = self.rd(a1);
                let h = self.s.shlk(h, 8);
                let to = self.s.or(h, l);
                self.s.jump(to);
                return false;
            }
            0x80 => {
                let d = self.fetch() as u8 as i8 as u32;
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                if k == CMOS {
                    self.s.cycles(1 + ((to ^ self.pc) & 0xFF00 != 0) as u32);
                }
                let t = self.s.k(to);
                self.s.jump(t);
                return false;
            }
            // RMB, SMB, BBR, BBS.
            _ if op & 7 == 7 && op & 8 == 0 => {
                let b = 1u32 << (op >> 4 & 7);
                self.rmw(Am::Zp, |c, v| if op & 0x80 != 0 { c.s.ork(v, b) } else { c.s.andk(v, !b & 0xFF) });
            }
            _ if op & 15 == 15 => {
                let z = self.fetch();
                let z = self.s.k(z);
                let v = self.rdz(z);
                let t = self.s.bit(v, (op >> 4 & 7) as u32);
                let c = if op & 0x80 != 0 { t } else { self.s.not01(t) };
                self.branch(c);
            }
            0xCB | 0xDB if k == CMOS => {
                // WAI, STP : arrêt (STP jusqu'au reset : la machine ne réveille que WAI).
                self.s.halt();
                return false;
            }
            _ if k == HUC => return self.huc(op),
            0x44 => {
                self.fetch();
            }
            0x54 | 0xD4 | 0xF4 | 0x02 | 0x22 | 0x42 | 0x62 | 0x82 | 0xC2 | 0xE2 => {
                self.fetch();
            }
            0x5C | 0xDC | 0xFC => {
                self.fetch16();
            }
            _ => {}
        }
        true
    }

    fn huc(&mut self, op: u8) -> bool {
        match op {
            0x02 => self.swap(X, Y),
            0x22 => self.swap(A, X),
            0x42 => self.swap(A, Y),
            0x62 => self.flag(A, 0),
            0x82 => self.flag(X, 0),
            0xC2 => self.flag(Y, 0),
            0x54 => self.flag(SPEED, 0),
            0xD4 => self.flag(SPEED, 1),
            0xF4 => {
                self.flag(T, 1);
                return false;
            }
            0x44 => {
                // BSR.
                let d = self.fetch() as u8 as i8 as u32;
                let to = self.pc.wrapping_add(d) & 0xFFFF;
                let ret = self.pc.wrapping_sub(1) & 0xFFFF;
                self.push16k(ret);
                let t = self.s.k(to);
                self.s.jump(t);
                return false;
            }
            0x03 | 0x13 | 0x23 => {
                // ST0, ST1, ST2 : écriture directe dans le VDC.
                let v = self.fetch();
                let a = self.s.k(0x1F_E000 | [0, 2, 3][(op >> 4) as usize]);
                let v = self.s.k(v);
                self.s.write8(a, v);
            }
            0x43 => {
                // TMA : registre de page désigné (plusieurs : réunis).
                let m = self.fetch();
                if m != 0 {
                    let mut v = self.s.k(0);
                    for i in 0..8 {
                        if m & (1 << i) != 0 {
                            let p = self.s.get(MPR + i);
                            v = self.s.or(v, p);
                        }
                    }
                    self.s.set(A, v);
                }
            }
            0x53 => {
                let m = self.fetch();
                let a = self.s.get(A);
                for i in 0..8 {
                    if m & (1 << i) != 0 {
                        self.s.set(MPR + i, a);
                    }
                }
                return false;
            }
            0x83 | 0x93 | 0xA3 | 0xB3 => {
                // TST #,ea.
                let i = self.fetch();
                let m = match op {
                    0x83 => Am::Zp,
                    0x93 => Am::Abs,
                    0xA3 => Am::Zpx,
                    _ => Am::Abx,
                };
                let v = self.value(m);
                let t = self.s.andk(v, i);
                let z = self.s.eqk(t, 0);
                self.s.set(Z, z);
                let n = self.s.bit(v, 7);
                self.s.set(N, n);
                let o = self.s.bit(v, 6);
                self.s.set(V, o);
            }
            0x73 | 0xC3 | 0xD3 | 0xE3 | 0xF3 => self.transfer_block(op),
            _ => {}
        }
        true
    }

    /// Instructions non documentées du NMOS.
    fn undocumented(&mut self, op: u8, m: Am) -> bool {
        match op {
            // JAM.
            0x02 | 0x12 | 0x22 | 0x32 | 0x42 | 0x52 | 0x62 | 0x72 | 0x92 | 0xB2 | 0xD2 | 0xF2 => {
                self.s.halt();
                return false;
            }
            // NOP à opérande.
            0x80 | 0x82 | 0x89 | 0xC2 | 0xE2 => {
                self.fetch();
            }
            0x04 | 0x44 | 0x64 | 0x14 | 0x34 | 0x54 | 0x74 | 0xD4 | 0xF4 => {
                self.fetch();
            }
            0x0C | 0x1C | 0x3C | 0x5C | 0x7C | 0xDC | 0xFC => {
                self.value(m);
            }
            0x1A | 0x3A | 0x5A | 0x7A | 0xDA | 0xFA => {}
            0xEB => {
                let v = self.value(Am::Imm);
                let a = self.s.get(A);
                let r = self.sbc(a, v);
                self.s.set(A, r);
            }
            // SAX.
            0x83 | 0x87 | 0x8F | 0x97 => {
                let ea = self.ea(m, false);
                let (a, x) = (self.s.get(A), self.s.get(X));
                let v = self.s.and(a, x);
                self.store(ea, v);
            }
            // LAX.
            0xA3 | 0xA7 | 0xAF | 0xB3 | 0xB7 | 0xBF => {
                let v = self.value(m);
                self.s.set(X, v);
                self.load(A, v);
            }
            // SLO, RLA, SRE, RRA, DCP, ISC.
            _ if op & 3 == 3 && op & 0x1F != 0x0B && !matches!(op & 0xE0, 0x80 | 0xA0) => match op >> 5 {
                n @ 0..=2 => {
                    let r = self.rmw(m, |c, v| c.shift(n, v));
                    self.logic(n, r);
                }
                3 => {
                    let r = self.rmw(m, |c, v| c.shift(3, v));
                    let a = self.s.get(A);
                    let r = self.adc(a, r);
                    self.s.set(A, r);
                }
                6 => {
                    let r = self.rmw(m, |c, v| c.inc(v, 0xFF));
                    let a = self.s.get(A);
                    self.cmp(a, r);
                }
                _ => {
                    let r = self.rmw(m, |c, v| c.inc(v, 1));
                    let a = self.s.get(A);
                    let r = self.sbc(a, r);
                    self.s.set(A, r);
                }
            },
            // ANC.
            0x0B | 0x2B => {
                let v = self.value(Am::Imm);
                self.logic(1, v);
                let n = self.s.get(N);
                self.s.set(C, n);
            }
            // ALR.
            0x4B => {
                let v = self.value(Am::Imm);
                let a = self.s.get(A);
                let t = self.s.and(a, v);
                let r = self.shift(2, t);
                self.s.set(A, r);
            }
            0x6B => {
                // ARR.
                let v = self.value(Am::Imm);
                let a = self.s.get(A);
                let t = self.s.and(a, v);
                let c = self.s.get(C);
                let r = self.s.shrk(t, 1);
                let h = self.s.shlk(c, 7);
                let r = self.s.or(r, h);
                self.nz(r);
                let b6 = self.s.bit(r, 6);
                let b5 = self.s.bit(r, 5);
                let o = self.s.xor(b6, b5);
                if self.mode & 1 == 0 {
                    self.s.set(C, b6);
                    self.s.set(V, o);
                    self.s.set(A, r);
                } else {
                    let x = self.s.xor(r, t);
                    let o = self.s.bit(x, 6);
                    self.s.set(V, o);
                    let tl = self.s.andk(t, 15);
                    let tl1 = self.s.andk(t, 1);
                    let five = self.s.k(5);
                    let sum = self.s.add(tl, tl1);
                    let fix = self.s.ltu(five, sum);
                    let r6 = self.s.addk(r, 6);
                    let r6 = self.s.andk(r6, 15);
                    let rh = self.s.andk(r, 0xF0);
                    let rf = self.s.or(rh, r6);
                    let r = self.s.select(fix, rf, r);
                    let th = self.s.andk(t, 0xF0);
                    let t10 = self.s.andk(t, 0x10);
                    let sum = self.s.add(th, t10);
                    let k50 = self.s.k(0x50);
                    let co = self.s.ltu(k50, sum);
                    self.s.set(C, co);
                    let r60 = self.s.addk(r, 0x60);
                    let r60 = self.s.andk(r60, 0xFF);
                    let r = self.s.select(co, r60, r);
                    self.s.set(A, r);
                }
            }
            0x8B | 0xAB => {
                // ANE, LXA (constante 0xEE).
                let v = self.value(Am::Imm);
                let a = self.s.get(A);
                let t = self.s.ork(a, 0xEE);
                let t = self.s.and(t, v);
                let r = if op == 0x8B {
                    let x = self.s.get(X);
                    self.s.and(t, x)
                } else {
                    self.s.set(X, t);
                    t
                };
                self.load(A, r);
            }
            0xCB => {
                // AXS.
                let v = self.value(Am::Imm);
                let (a, x) = (self.s.get(A), self.s.get(X));
                let t = self.s.and(a, x);
                self.cmp(t, v);
                let r = self.s.sub(t, v);
                let r = self.s.andk(r, 0xFF);
                self.s.set(X, r);
            }
            0xBB => {
                // LAS.
                let v = self.value(m);
                let sp = self.s.get(S);
                let r = self.s.and(v, sp);
                self.s.set(S, r);
                self.s.set(X, r);
                self.load(A, r);
            }
            0x93 | 0x9B | 0x9C | 0x9E | 0x9F => {
                // SHA, TAS, SHY, SHX : registre ET octet fort + 1 ; l'adresse en souffre si la page change.
                let (base, i) = if op == 0x93 {
                    let z = self.fetch();
                    let z = self.s.k(z);
                    (self.zp16(z), Y)
                } else {
                    let a = self.fetch16();
                    (self.s.k(a), if op == 0x9C { X } else { Y })
                };
                let idx = self.s.get(i);
                let t = self.s.add(base, idx);
                let (a, x) = (self.s.get(A), self.s.get(X));
                let reg = match op {
                    0x9C => self.s.get(Y),
                    0x9E => x,
                    _ => self.s.and(a, x),
                };
                if op == 0x9B {
                    self.s.set(S, reg);
                }
                let h = self.s.shrk(base, 8);
                let h = self.s.addk(h, 1);
                let v = self.s.and(reg, h);
                let v = self.s.andk(v, 0xFF);
                let d = self.s.xor(base, t);
                let d = self.s.shrk(d, 8);
                let lo = self.s.andk(t, 0xFF);
                let hi = self.s.shlk(v, 8);
                let odd = self.s.or(hi, lo);
                let t = self.s.andk(t, 0xFFFF);
                let at = self.s.select(d, odd, t);
                self.wr(at, v);
            }
            _ => {}
        }
        true
    }
}

// --- Utilisation par les cartes ---

/// Registres à la mise sous tension.
pub fn reset_regs() -> [u32; REGS] {
    let mut r = [0; REGS];
    r[S] = 0xFD;
    r[I] = 1;
    r
}

/// Interruption par le vecteur `vector` (IRQ : déjà filtrée par le drapeau I).
pub fn interrupt<H: Host, const K: u8>(m: &mut Interp<M6502<K>, H>, vector: u32) {
    let pc = m.st.pc;
    m.st.halted = 0;
    let mode = m.mode();
    let mut c = Cpu::<_, K> { s: m, pc, mode };
    c.push16k(pc);
    let p = c.pack(false);
    c.push(p);
    c.flag(I, 1);
    if K != NMOS {
        c.flag(D, 0);
    }
    let a = c.s.k(vector);
    let l = c.rd(a);
    let h = c.rd(a + 1);
    c.s.cycles(7);
    c.s.jump(h << 8 | l);
}

#[cfg(test)]
mod tests {
    use super::super::sem::testing::*;
    use super::*;

    fn p_of(st: &State, k: u8) -> u8 {
        let r = &st.r;
        (r[C] | r[Z] << 1 | r[I] << 2 | r[D] << 3 | r[V] << 6 | r[N] << 7 | if k == HUC { r[T] << 5 } else { 0 }) as u8
    }
    fn set_p(st: &mut State, p: u8, k: u8) {
        for (r, b) in [(C, 0), (Z, 1), (I, 2), (D, 3), (V, 6), (N, 7)] {
            st.r[r] = (p >> b & 1) as u32;
        }
        if k == HUC {
            st.r[T] = (p >> 5 & 1) as u32;
        }
    }

    /// Vecteurs SingleStepTests/65x02 (licence MIT), mis en binaire : interpréteur, puis code recompilé.
    fn vectors<const K: u8>(var: &str, skip: &[u8]) {
        let Ok(path) = std::env::var(var) else { return };
        let d = std::fs::read(path).unwrap();
        let u16_at = |i: usize| d[i] as u32 | (d[i + 1] as u32) << 8;
        let mut rig = Rig::<M6502<K>>::new(16);
        let mut bus = Flat::new(16);
        let (mut at, mut total, mut failed, mut skipped, mut jit) = (0, 0, 0, 0, 0);
        loop {
            let op = d[at];
            let n = u16_at(at + 1);
            at += 3;
            if n == 0 {
                break;
            }
            let (mut bad, mut badj) = (0, 0);
            for k in 0..n {
                let state = |at: &mut usize| {
                    let i = *at;
                    let m = d[i + 7] as usize;
                    let ram: Vec<(u32, u8)> = (0..m).map(|j| (u16_at(i + 8 + 3 * j), d[i + 10 + 3 * j])).collect();
                    *at += 8 + 3 * m;
                    (u16_at(i), [d[i + 2], d[i + 3], d[i + 4], d[i + 5], d[i + 6]], ram)
                };
                let (b, a) = (state(&mut at), state(&mut at));
                let cycles = d[at] as u32;
                at += 1;
                if skip.contains(&op) {
                    skipped += 1;
                    continue;
                }
                let mut st = State::default();
                st.pc = b.0;
                [st.r[S], st.r[A], st.r[X], st.r[Y]] = [b.1[0], b.1[1], b.1[2], b.1[3]].map(|v| v as u32);
                set_p(&mut st, b.1[4], K);
                bus.clear();
                for &(x, v) in &b.2 {
                    bus.set(x, v);
                }
                let before = st.clone();
                let c = Interp::<M6502<K>, Flat>::step(&mut st, &mut bus);
                let check = |st: &State, ram: &[u8], c: u32| {
                    let mut e = Vec::new();
                    let got = [st.r[S], st.r[A], st.r[X], st.r[Y]].map(|v| v as u8);
                    if st.pc != a.0 && st.halted == 0 {
                        e.push(format!("PC {:04X} au lieu de {:04X}", st.pc, a.0));
                    }
                    if got != a.1[..4] {
                        e.push(format!("S A X Y {got:02X?} au lieu de {:02X?}", &a.1[..4]));
                    }
                    if p_of(st, K) & 0xCF != a.1[4] & 0xCF {
                        e.push(format!("P {:02X} au lieu de {:02X}", p_of(st, K), a.1[4]));
                    }
                    for &(x, v) in &a.2 {
                        if ram[x as usize] != v {
                            e.push(format!("[{x:04X}] {:02X} au lieu de {v:02X}", ram[x as usize]));
                        }
                    }
                    if c != cycles && st.halted == 0 {
                        e.push(format!("{c} cycles au lieu de {cycles}"));
                    }
                    e
                };
                let e = check(&st, &bus.ram, c);
                total += 1;
                if !e.is_empty() {
                    bad += 1;
                    if bad <= 1 {
                        println!("  {op:02X} n° {k} (P {:02X}) : {}", b.1[4], e.join(", "));
                    }
                }
                if k < 25 {
                    rig.bus.clear();
                    for &(x, v) in &b.2 {
                        rig.bus.set(x, v);
                    }
                    rig.core.st.r = before.r;
                    rig.core.st.pc = before.pc;
                    rig.core.st.halted = 0;
                    let c = rig.block(1);
                    jit += 1;
                    badj += (!check(&rig.core.st, &rig.bus.ram, c).is_empty()) as u32;
                    let log = bus.log.clone();
                    rig.bus.log.extend(log);
                }
            }
            if bad + badj > 0 {
                println!("{op:02X} : {bad}/{n} par l'interpréteur, {badj}/25 recompilés");
            }
            failed += bad + badj;
        }
        println!("variante {K} : {total} vecteurs interprétés, {jit} recompilés, {failed} différents, {skipped} écartés");
        assert_eq!(failed, 0);
    }

    #[test]
    fn sst_nmos() {
        vectors::<NMOS>("SST_6502", &[]);
    }
    #[test]
    fn sst_cmos() {
        // 5C : 8 cycles dans la documentation, 4 dans les vecteurs.
        vectors::<CMOS>("SST_65C02", &[0x5C]);
    }

    /// Vecteurs SingleStepTests/huc6280 (licence MIT). SST_HUC : dossier des fichiers « 00.bin » à « ff.bin ».
    #[test]
    fn sst_huc() {
        let Ok(dir) = std::env::var("SST_HUC") else { return };
        let only = std::env::var("SST_ONLY").unwrap_or_default();
        let mut rig = Rig::<M6502<HUC>>::new(21);
        let mut bus = Flat::new(21);
        let (mut total, mut failed, mut jit) = (0, 0, 0);
        for op in 0..256u32 {
            let Ok(d) = std::fs::read(format!("{dir}/{op:02x}.bin")) else { continue };
            if !format!("{op:02x}").contains(&only) {
                continue;
            }
            let u32_at = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
            let n = u32_at(0);
            let (mut at, mut bad, mut badj) = (4, 0, 0);
            for k in 0..n {
                let size = u32_at(at) as usize;
                let state = |at: usize| {
                    let m = u32_at(at + 19) as usize;
                    let ram: Vec<(u32, u8)> = (0..m).map(|j| (u32_at(at + 23 + 5 * j), d[at + 27 + 5 * j])).collect();
                    (d[at + 4..at + 9].to_vec(), d[at + 9] as u32 | (d[at + 10] as u32) << 8, d[at + 11..at + 19].to_vec(), ram, at + u32_at(at) as usize)
                };
                let b = state(at + 58);
                let a = state(b.4);
                let cycles = u32_at(a.4);
                at += size;
                // Transferts longs : le générateur des vecteurs ne garde que 500 octets de mémoire. TMA de
                // plusieurs registres ou d'aucun : résultat non défini.
                if cycles > 1000 || op == 0x43 && b.3.iter().any(|&(x, v)| x & 0x1FFF == (b.1 + 1) & 0x1FFF && v.count_ones() != 1) {
                    continue;
                }
                let mut st = State::default();
                st.pc = b.1;
                [st.r[A], st.r[X], st.r[Y], st.r[S]] = [b.0[0], b.0[1], b.0[2], b.0[3]].map(|v| v as u32);
                set_p(&mut st, b.0[4], HUC);
                for i in 0..8 {
                    st.r[MPR + i] = b.2[i] as u32;
                }
                bus.clear();
                for &(x, v) in &b.3 {
                    bus.set(x, v);
                }
                let before = st.clone();
                let mut c = 0;
                // Transfert de bloc : un octet par passage.
                for _ in 0..70_000 {
                    c += Interp::<M6502<HUC>, Flat>::step(&mut st, &mut bus);
                    if st.r[20] == 0 || total == usize::MAX {
                        break;
                    }
                }
                let check = |st: &State, ram: &[u8], c: u32| {
                    let mut e = Vec::new();
                    let got = [st.r[A], st.r[X], st.r[Y], st.r[S], p_of(st, HUC) as u32].map(|v| v as u8);
                    if st.pc != a.1 {
                        e.push(format!("PC {:04X} au lieu de {:04X}", st.pc, a.1));
                    }
                    if got[..4] != a.0[..4] || (got[4] ^ a.0[4]) & 0xEF != 0 {
                        e.push(format!("A X Y S P {got:02X?} au lieu de {:02X?}", a.0));
                    }
                    if (0..8).any(|i| st.r[MPR + i] != a.2[i] as u32) {
                        e.push(format!("pages {:02X?} au lieu de {:02X?}", &st.r[MPR..MPR + 8], a.2));
                    }
                    for &(x, v) in &a.3 {
                        if ram[x as usize] != v {
                            e.push(format!("[{x:06X}] {:02X} au lieu de {v:02X}", ram[x as usize]));
                        }
                    }
                    if c != cycles {
                        e.push(format!("{c} cycles au lieu de {cycles}"));
                    }
                    e
                };
                let e = check(&st, &bus.ram, c);
                total += 1;
                if !e.is_empty() {
                    bad += 1;
                    if bad <= 1 {
                        println!("  {op:02X} n° {k} (P {:02X}) : {}", b.0[4], e.join(", "));
                    }
                }
                if k < 20 && !matches!(op, 0x73 | 0xC3 | 0xD3 | 0xE3 | 0xF3) {
                    rig.bus.clear();
                    for &(x, v) in &b.3 {
                        rig.bus.set(x, v);
                    }
                    rig.core.st.r = before.r;
                    rig.core.st.pc = before.pc;
                    rig.core.st.halted = 0;
                    let mut c = 0;
                    for _ in 0..70_000 {
                        c += rig.block(1);
                        if rig.core.st.r[20] == 0 {
                            break;
                        }
                    }
                    jit += 1;
                    badj += (!check(&rig.core.st, &rig.bus.ram, c).is_empty()) as usize;
                    let log = bus.log.clone();
                    rig.bus.log.extend(log);
                }
            }
            if bad + badj > 0 {
                println!("{op:02X} : {bad}/{n} par l'interpréteur, {badj}/20 recompilés");
            }
            failed += bad + badj;
        }
        println!("HuC6280 : {total} vecteurs interprétés, {jit} recompilés, {failed} différents");
        assert_eq!(failed, 0);
    }

    #[test]
    fn random() {
        fn go<const K: u8>() {
            random_blocks::<M6502<K>>(
                if K == HUC { 21 } else { 16 },
                20_000,
                24,
                |g, st| {
                    for r in [A, X, Y, S] {
                        st.r[r] = g.next() & 0xFF;
                    }
                    set_p(st, g.next() as u8, K);
                    for i in 0..8 {
                        st.r[MPR + i] = if K == HUC { (g.next() & 0x7F) | 0x80 * (i == 7) as u32 * 0 } else { 0 };
                    }
                    if K == HUC {
                        st.r[T] &= (g.next() & 3 == 0) as u32;
                    }
                    st.pc = 0x4000 + (g.next() & 0x1F00);
                },
                |g| g.next() as u8,
            );
        }
        go::<NMOS>();
        go::<CMOS>();
        go::<HUC>();
    }
}
