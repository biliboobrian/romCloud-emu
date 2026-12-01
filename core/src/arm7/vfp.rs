//! Virgule flottante de l'ARMv7, en logiciel : IEEE 754, modes d'arrondi, mise à zéro des dénormalisés (avant
//! arrondi, comme l'ARM), NaN par défaut. Sert d'interpréteur de référence et de chemin rare au code traduit.
//! Les indicateurs d'exception cumulés du FPSCR ne sont pas tenus.
use super::decode::V;
use super::Regs;

pub const FZ: u32 = 1 << 24;
pub const DN: u32 = 1 << 25;
pub const AHP: u32 = 1 << 26;
/// FPSCR des opérations NEON.
pub const STD: u32 = FZ | DN;

/// Format : bits d'exposant, bits de mantisse.
#[derive(Clone, Copy)]
pub struct Fmt {
    e: u32,
    m: u32,
}
pub const F16: Fmt = Fmt { e: 5, m: 10 };
pub const F32: Fmt = Fmt { e: 8, m: 23 };
pub const F64: Fmt = Fmt { e: 11, m: 52 };

impl Fmt {
    fn sign(self, v: u64) -> bool {
        v >> (self.e + self.m) & 1 != 0
    }
    fn exp(self, v: u64) -> u64 {
        v >> self.m & ((1 << self.e) - 1)
    }
    fn frac(self, v: u64) -> u64 {
        v & ((1 << self.m) - 1)
    }
    fn emax(self) -> u64 {
        (1 << self.e) - 1
    }
    fn zero(self, s: bool) -> u64 {
        (s as u64) << (self.e + self.m)
    }
    fn inf(self, s: bool) -> u64 {
        self.zero(s) | self.emax() << self.m
    }
    fn qnan(self) -> u64 {
        self.inf(false) | 1 << (self.m - 1)
    }
    pub fn is_nan(self, v: u64) -> bool {
        self.exp(v) == self.emax() && self.frac(v) != 0
    }
    fn is_snan(self, v: u64) -> bool {
        self.is_nan(v) && v >> (self.m - 1) & 1 == 0
    }
    fn is_inf(self, v: u64) -> bool {
        self.exp(v) == self.emax() && self.frac(v) == 0
    }
    fn bias(self) -> i32 {
        (1 << (self.e - 1)) - 1
    }
    fn flush(self, v: u64, fp: u32) -> u64 {
        if fp & FZ != 0 && self.exp(v) == 0 {
            self.zero(self.sign(v))
        } else {
            v
        }
    }
    /// Valeur = mantisse × 2^exposant (nombre fini).
    fn unpack(self, v: u64) -> (bool, i32, u64) {
        let (e, f) = (self.exp(v), self.frac(v));
        if e == 0 {
            (self.sign(v), 1 - self.bias() - self.m as i32, f)
        } else {
            (self.sign(v), e as i32 - self.bias() - self.m as i32, f | 1 << self.m)
        }
    }
    /// Arrondi de mant × 2^exp (le bit 0 peut porter un reste non nul).
    fn pack(self, s: bool, exp: i32, mant: u128, fp: u32) -> u64 {
        if mant == 0 {
            return self.zero(s);
        }
        let msb = 127 - mant.leading_zeros() as i32;
        let e = exp + msb;
        let emin = 1 - self.bias();
        if e < emin && fp & FZ != 0 {
            return self.zero(s);
        }
        let lsb = e.max(emin) - self.m as i32;
        let sh = lsb - exp;
        let (mut m, up) = if sh <= 0 {
            (mant << -sh, false)
        } else if sh > 127 {
            (0, match fp >> 22 & 3 {
                0 => false,
                1 => !s,
                2 => s,
                _ => false,
            })
        } else {
            let m = mant >> sh;
            let rem = mant & ((1u128 << sh) - 1);
            let half = 1u128 << (sh - 1);
            let up = match fp >> 22 & 3 {
                0 => rem > half || (rem == half && m & 1 != 0),
                1 => rem != 0 && !s,
                2 => rem != 0 && s,
                _ => false,
            };
            (m, up)
        };
        m += up as u128;
        let mut e = e.max(emin);
        if m >> (self.m + 1) != 0 {
            m >>= 1;
            e += 1;
        }
        if m >> self.m == 0 {
            return self.zero(s) | m as u64;
        }
        let be = e + self.bias();
        if be >= self.emax() as i32 {
            let inf = match fp >> 22 & 3 {
                0 => true,
                1 => !s,
                2 => s,
                _ => false,
            };
            return if inf { self.inf(s) } else { self.inf(s) - 1 };
        }
        self.zero(s) | (be as u64) << self.m | self.frac(m as u64)
    }
    fn quiet(self, v: u64, fp: u32) -> u64 {
        if fp & DN != 0 { self.qnan() } else { v | 1 << (self.m - 1) }
    }
    fn nan2(self, a: u64, b: u64, fp: u32) -> Option<u64> {
        if !self.is_nan(a) && !self.is_nan(b) {
            return None;
        }
        let pick = if self.is_snan(a) {
            a
        } else if self.is_snan(b) {
            b
        } else if self.is_nan(a) {
            a
        } else {
            b
        };
        Some(self.quiet(pick, fp))
    }
}

pub fn add(f: Fmt, a: u64, b: u64, fp: u32) -> u64 {
    let (a, b) = (f.flush(a, fp), f.flush(b, fp));
    if let Some(n) = f.nan2(a, b, fp) {
        return n;
    }
    match (f.is_inf(a), f.is_inf(b)) {
        (true, true) if f.sign(a) != f.sign(b) => return f.qnan(),
        (true, _) => return a,
        (_, true) => return b,
        _ => {}
    }
    let (x, y) = (f.unpack(a), f.unpack(b));
    // Le plus grand exposant en tête ; la plus petite mantisse est alignée avec son reste.
    let (x, y) = if x.1 >= y.1 { (x, y) } else { (y, x) };
    let d = (x.1 - y.1) as u32;
    let mx = (x.2 as u128) << 64;
    let my = (y.2 as u128) << 64;
    let my = if d > 126 { (my != 0) as u128 } else { my >> d | ((my & ((1u128 << d) - 1)) != 0) as u128 };
    if x.0 == y.0 {
        return f.pack(x.0, x.1 - 64, mx + my, fp);
    }
    if mx == my {
        return f.zero(fp >> 22 & 3 == 2);
    }
    if mx > my { f.pack(x.0, x.1 - 64, mx - my, fp) } else { f.pack(y.0, x.1 - 64, my - mx, fp) }
}
pub fn neg(f: Fmt, a: u64) -> u64 {
    a ^ f.zero(true)
}
pub fn sub(f: Fmt, a: u64, b: u64, fp: u32) -> u64 {
    // Le signe du NaN ne change pas.
    if f.is_nan(b) { add(f, a, b, fp) } else { add(f, a, neg(f, b), fp) }
}
pub fn mul(f: Fmt, a: u64, b: u64, fp: u32) -> u64 {
    let (a, b) = (f.flush(a, fp), f.flush(b, fp));
    if let Some(n) = f.nan2(a, b, fp) {
        return n;
    }
    let s = f.sign(a) != f.sign(b);
    let za = a & !f.zero(true) == 0;
    let zb = b & !f.zero(true) == 0;
    if f.is_inf(a) || f.is_inf(b) {
        return if za || zb { f.qnan() } else { f.inf(s) };
    }
    let (x, y) = (f.unpack(a), f.unpack(b));
    f.pack(s, x.1 + y.1, x.2 as u128 * y.2 as u128, fp)
}
pub fn div(f: Fmt, a: u64, b: u64, fp: u32) -> u64 {
    let (a, b) = (f.flush(a, fp), f.flush(b, fp));
    if let Some(n) = f.nan2(a, b, fp) {
        return n;
    }
    let s = f.sign(a) != f.sign(b);
    let (za, zb) = (a & !f.zero(true) == 0, b & !f.zero(true) == 0);
    match (f.is_inf(a), f.is_inf(b)) {
        (true, true) => return f.qnan(),
        (true, _) => return f.inf(s),
        (_, true) => return f.zero(s),
        _ => {}
    }
    if zb {
        return if za { f.qnan() } else { f.inf(s) };
    }
    if za {
        return f.zero(s);
    }
    let (x, y) = (f.unpack(a), f.unpack(b));
    // Dividende aligné en haut : au moins 64 bits de quotient.
    let l = (x.2 as u128).leading_zeros();
    let n = (x.2 as u128) << l;
    let q = n / y.2 as u128;
    let r = n % y.2 as u128;
    f.pack(s, x.1 - l as i32 - y.1, q | (r != 0) as u128, fp)
}
pub fn sqrt(f: Fmt, a: u64, fp: u32) -> u64 {
    let a = f.flush(a, fp);
    if f.is_nan(a) {
        return f.quiet(a, fp);
    }
    if a & !f.zero(true) == 0 {
        return a;
    }
    if f.sign(a) {
        return f.qnan();
    }
    if f.is_inf(a) {
        return a;
    }
    let (_, e, m) = f.unpack(a);
    let mut l = (m as u128).leading_zeros() as i32 - 1;
    if (e - l) & 1 != 0 {
        l -= 1;
    }
    let v = (m as u128) << l;
    let r = v.isqrt();
    f.pack(false, (e - l) / 2, r | (r * r != v) as u128, fp)
}
/// Comparaison : NZCV (8 inférieur, 6 égal, 2 supérieur, 3 non ordonné).
pub fn cmp(f: Fmt, a: u64, b: u64, fp: u32) -> u32 {
    let (a, b) = (f.flush(a, fp), f.flush(b, fp));
    if f.is_nan(a) || f.is_nan(b) {
        return 3;
    }
    let key = |v: u64| {
        let m = (v & !f.zero(true)) as i64;
        if f.sign(v) { -m } else { m }
    };
    match key(a).cmp(&key(b)) {
        std::cmp::Ordering::Less => 8,
        std::cmp::Ordering::Equal => 6,
        _ => 2,
    }
}
/// Changement de format (simple et double).
pub fn convert(from: Fmt, to: Fmt, a: u64, fp: u32) -> u64 {
    let a = from.flush(a, fp);
    if from.is_nan(a) {
        if fp & DN != 0 {
            return to.qnan();
        }
        let fr = from.frac(a);
        let fr = if to.m > from.m { fr << (to.m - from.m) } else { fr >> (from.m - to.m) };
        return to.inf(from.sign(a)) | 1 << (to.m - 1) | fr;
    }
    if from.is_inf(a) {
        return to.inf(from.sign(a));
    }
    let (s, e, m) = from.unpack(a);
    to.pack(s, e, m as u128, fp)
}
/// Demi-précision vers simple.
pub fn half_to(a: u64, fp: u32) -> u64 {
    if fp & AHP != 0 && F16.exp(a) == 31 {
        // Format alternatif : ni infini ni NaN.
        return F32.pack(F16.sign(a), 16 - 10, (F16.frac(a) | 1 << 10) as u128, fp & !FZ);
    }
    convert(F16, F32, a, fp & !FZ)
}
pub fn to_half(a: u64, fp: u32) -> u64 {
    let a = F32.flush(a, fp);
    if fp & AHP != 0 {
        let s = F32.sign(a);
        if F32.is_nan(a) {
            return F16.zero(s);
        }
        let max = F16.zero(s) | 0x7FFF;
        if F32.is_inf(a) {
            return max;
        }
        // Sans valeurs réservées, 31 est un exposant ordinaire : arrondi refait avec un exposant plus large.
        let (s, e, m) = F32.unpack(a);
        let v = F16.pack(s, e, m as u128, fp & !FZ);
        let wide = Fmt { e: 6, m: 10 }.pack(s, e, m as u128, fp & !FZ);
        return match wide >> 10 & 63 {
            47 => F16.zero(s) | 31 << 10 | wide & 0x3FF,
            x if x > 47 => max,
            _ => v,
        };
    }
    convert(F32, F16, a, fp & !FZ)
}
/// Entier vers flottant, divisé par 2^fbits.
pub fn from_int(f: Fmt, v: i64, fbits: u32, fp: u32) -> u64 {
    f.pack(v < 0, -(fbits as i32), v.unsigned_abs() as u128, fp)
}
/// Flottant multiplié par 2^fbits vers entier saturé ; `rm` : mode d'arrondi.
pub fn to_int(f: Fmt, a: u64, fbits: u32, size: u32, signed: bool, rm: u32, fp: u32) -> u64 {
    let a = f.flush(a, fp);
    if f.is_nan(a) {
        return 0;
    }
    let s = f.sign(a);
    let (lo, hi) = if signed { (-(1i128 << (size - 1)), (1i128 << (size - 1)) - 1) } else { (0, (1i128 << size) - 1) };
    let v: i128 = if f.is_inf(a) {
        if s { lo } else { hi }
    } else {
        let (_, e, m) = f.unpack(a);
        let e = e + fbits as i32;
        let mag: i128 = if m == 0 {
            0
        } else if e >= 0 {
            (m as i128) << e.min(70)
        } else if e < -100 {
            match rm {
                1 if !s => 1,
                2 if s => 1,
                _ => 0,
            }
        } else {
            let sh = -e as u32;
            let q = (m as u128) >> sh;
            let r = (m as u128) & ((1u128 << sh) - 1);
            let h = 1u128 << (sh - 1);
            let up = match rm {
                0 => r > h || (r == h && q & 1 != 0),
                1 => r != 0 && !s,
                2 => r != 0 && s,
                _ => false,
            };
            (q + up as u128) as i128
        };
        if s { -mag } else { mag }
    };
    let v = v.clamp(lo, hi);
    (v as u64) & if size == 64 { u64::MAX } else { (1u64 << size) - 1 }
}

pub fn get(s: &Regs, dbl: bool, i: u8) -> u64 {
    if dbl { s.d[i as usize] } else { s.s(i as usize) as u64 }
}
pub fn set(s: &mut Regs, dbl: bool, i: u8, v: u64) {
    if dbl {
        s.d[i as usize] = v
    } else {
        s.set_s(i as usize, v as u32)
    }
}

/// Opération à résultat flottant : (d, n, m) → d.
pub fn arith(op: V, dbl: bool, d: u64, n: u64, m: u64, fp: u32) -> u64 {
    let f = if dbl { F64 } else { F32 };
    match op {
        V::Add => add(f, n, m, fp),
        V::Sub => sub(f, n, m, fp),
        V::Mul => mul(f, n, m, fp),
        V::Nmul => neg(f, mul(f, n, m, fp)),
        V::Div => div(f, n, m, fp),
        V::Mla => add(f, d, mul(f, n, m, fp), fp),
        V::Mls => add(f, d, neg(f, mul(f, n, m, fp)), fp),
        V::Nmla => add(f, neg(f, d), neg(f, mul(f, n, m, fp)), fp),
        V::Nmls => add(f, neg(f, d), mul(f, n, m, fp), fp),
        V::Sqrt => sqrt(f, m, fp),
        V::Mov => m,
        V::Abs => m & !f.zero(true),
        V::Neg => neg(f, m),
        V::CvtDs => convert(f, if dbl { F32 } else { F64 }, m, fp),
        _ => 0,
    }
}

/// Instruction VFP complète.
pub fn exec(s: &mut Regs, op: V, dbl: bool, d: u8, n: u8, m: u8, imm: u16) {
    let fp = s.fpscr;
    let f = if dbl { F64 } else { F32 };
    let mask = if dbl { u64::MAX } else { 0xFFFF_FFFF };
    match op {
        V::Cmp | V::CmpE | V::CmpZ | V::CmpZE => {
            let b = if matches!(op, V::Cmp | V::CmpE) { get(s, dbl, m) } else { 0 };
            s.fnzcv = cmp(f, get(s, dbl, d), b, fp) << 28;
        }
        V::CvtDs => {
            let v = arith(op, dbl, 0, 0, get(s, dbl, m), fp);
            set(s, !dbl, d, v);
        }
        V::FromInt => {
            let x = s.s(m as usize);
            let v = if imm & 1 != 0 { x as i32 as i64 } else { x as i64 };
            set(s, dbl, d, from_int(f, v, 0, fp));
        }
        V::ToInt => {
            let rm = if imm & 2 != 0 { 3 } else { fp >> 22 & 3 };
            let v = to_int(f, get(s, dbl, m), 0, 32, imm & 1 != 0, rm, fp);
            s.set_s(d as usize, v as u32);
        }
        V::FromFix => {
            let x = get(s, dbl, d);
            let v = match (imm & 0x100 != 0, imm & 0x200 != 0) {
                (true, true) => x as u32 as i64,
                (true, false) => x as i32 as i64,
                (false, true) => x as u16 as i64,
                (false, false) => x as i16 as i64,
            };
            // Toujours au plus proche.
            set(s, dbl, d, from_int(f, v, imm as u32 & 0xFF, fp & !(3 << 22)));
        }
        V::ToFix => {
            let signed = imm & 0x200 == 0;
            let v = to_int(f, get(s, dbl, d), imm as u32 & 0xFF, if imm & 0x100 != 0 { 32 } else { 16 }, signed, 3, fp);
            // Étendu à la taille du registre.
            let v = match (imm & 0x100 != 0, signed) {
                (true, true) => v as i32 as i64 as u64,
                (true, false) => v as u32 as u64,
                (false, true) => v as i16 as i64 as u64,
                (false, false) => v as u16 as u64,
            };
            set(s, dbl, d, v & mask);
        }
        V::FromHalf => {
            let v = s.s(m as usize) >> (16 * imm) & 0xFFFF;
            s.set_s(d as usize, half_to(v as u64, fp) as u32);
        }
        V::ToHalf => {
            let v = to_half(s.s(m as usize) as u64, fp) as u32;
            let old = s.s(d as usize);
            s.set_s(d as usize, if imm != 0 { old & 0xFFFF | v << 16 } else { old & 0xFFFF_0000 | v });
        }
        _ => {
            let v = arith(op, dbl, get(s, dbl, d), get(s, dbl, n), get(s, dbl, m), fp);
            set(s, dbl, d, v & mask);
        }
    }
}
