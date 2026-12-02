//! Interpréteur de référence du PowerPC (essais, `--verify`). Le code traduit s'en sert aussi, instruction par
//! instruction, pour celles qui sont rares ou complexes (registres spéciaux, chaînes, exceptions, arrondis spéciaux).
use super::fpu;
use super::*;

/// Exception levée : `npc` est déjà son vecteur.
type Res = Result<(), ()>;

#[derive(Clone, Copy)]
pub struct Op(pub u32);
impl Op {
    pub fn pri(self) -> u32 {
        self.0 >> 26
    }
    pub fn d(self) -> usize {
        (self.0 >> 21 & 31) as usize
    }
    pub fn a(self) -> usize {
        (self.0 >> 16 & 31) as usize
    }
    pub fn b(self) -> usize {
        (self.0 >> 11 & 31) as usize
    }
    pub fn c(self) -> usize {
        (self.0 >> 6 & 31) as usize
    }
    pub fn rc(self) -> bool {
        self.0 & 1 != 0
    }
    pub fn oe(self) -> bool {
        self.0 & 0x400 != 0
    }
    pub fn simm(self) -> u32 {
        self.0 as u16 as i16 as i32 as u32
    }
    pub fn uimm(self) -> u32 {
        self.0 & 0xFFFF
    }
    pub fn xo10(self) -> u32 {
        self.0 >> 1 & 0x3FF
    }
    pub fn xo5(self) -> u32 {
        self.0 >> 1 & 31
    }
    pub fn crfd(self) -> usize {
        (self.0 >> 23 & 7) as usize
    }
    pub fn spr(self) -> usize {
        ((self.0 >> 16 & 31) | (self.0 >> 6 & 0x3E0)) as usize
    }
    /// Déplacement des psq_l / psq_st.
    pub fn simm12(self) -> u32 {
        ((self.0 << 20) as i32 >> 20) as u32
    }
}

pub fn mask(mb: u32, me: u32) -> u32 {
    let a = 0xFFFF_FFFFu32 >> mb;
    let b = 0xFFFF_FFFFu32 << (31 - me);
    if mb <= me {
        a & b
    } else {
        a | b
    }
}

/// Valeur lue par psq_l d'un élément entier (types 4 à 7).
pub fn dequant(ty: u32, scale: u32, raw: u64) -> u64 {
    let v = match ty {
        4 => raw as u8 as f32,
        5 => raw as u16 as f32,
        6 => raw as u8 as i8 as f32,
        _ => raw as u16 as i16 as f32,
    };
    ((v * pow2(0i32.wrapping_sub(sext6(scale)))) as f64).to_bits()
}
pub fn sext6(s: u32) -> i32 {
    (s << 26) as i32 >> 26
}
pub fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}
/// Élément écrit par psq_st (types 4 à 7) : conversion tronquée et bornée.
pub fn quant(ty: u32, scale: u32, v: u64) -> u64 {
    let x = f64::from_bits(v) as f32 * pow2(sext6(scale));
    match ty {
        4 => x as u8 as u64,
        5 => x as u16 as u64,
        6 => x as i8 as u8 as u64,
        _ => x as i16 as u16 as u64,
    }
}
/// Octets d'un élément selon le type d'un GQR.
pub fn qsize(ty: u32) -> u32 {
    match ty {
        4 | 6 => 1,
        5 | 7 => 2,
        _ => 4,
    }
}

impl Cpu {
    /// Une instruction à `pc`.
    pub fn step(&mut self) {
        let pc = self.s.pc;
        self.npc = pc.wrapping_add(4);
        match self.fetch(pc) {
            Ok(op) => {
                let _ = self.exec(op);
            }
            Err(b) => self.exception(0x400, pc, b),
        }
        self.s.pc = self.npc;
    }

    fn cr0(&mut self, v: u32) {
        let n = if (v as i32) < 0 {
            8
        } else if v > 0 {
            4
        } else {
            2
        };
        self.s.cr[0] = cr_make(n | self.s.so);
    }
    fn rc(&mut self, o: Op, v: u32) {
        if o.rc() {
            self.cr0(v);
        }
    }
    pub fn cr_bit(&self, i: u32) -> u32 {
        cr_bits(self.s.cr[(i >> 2) as usize]) >> (3 - (i & 3)) & 1
    }
    fn set_cr_bit(&mut self, i: u32, v: u32) {
        let f = (i >> 2) as usize;
        let sh = 3 - (i & 3);
        let n = cr_bits(self.s.cr[f]) & !(1 << sh) | (v & 1) << sh;
        self.s.cr[f] = cr_make(n);
    }
    pub fn cr(&self) -> u32 {
        (0..8).fold(0, |v, i| v << 4 | cr_bits(self.s.cr[i]))
    }
    pub fn set_cr(&mut self, v: u32) {
        for i in 0..8 {
            self.s.cr[i] = cr_make(v >> (28 - 4 * i) & 15);
        }
    }
    pub fn xer(&self) -> u32 {
        self.s.so << 31 | self.s.ov << 30 | self.s.ca << 29 | self.s.xer
    }
    pub fn set_xer(&mut self, v: u32) {
        self.s.so = v >> 31;
        self.s.ov = v >> 30 & 1;
        self.s.ca = v >> 29 & 1;
        self.s.xer = v & 0x7F;
    }
    fn set_ov(&mut self, o: bool) {
        self.s.ov = o as u32;
        self.s.so |= o as u32;
    }
    fn illegal(&mut self, op: u32) -> Res {
        if self.unknown.len() < 100 {
            self.unknown.push((self.s.pc, op));
        }
        self.exception(0x700, self.s.pc, 0x8_0000);
        Err(())
    }
    fn privileged(&mut self) -> Res {
        if self.s.msr & MSR_PR != 0 {
            self.exception(0x700, self.s.pc, 0x4_0000);
            return Err(());
        }
        Ok(())
    }
    fn align(&mut self, ea: u32) -> Res {
        self.sprs[SPR_DAR] = ea;
        self.exception(0x600, self.s.pc, 0);
        Err(())
    }
    fn need_fp(&mut self) -> Res {
        if self.s.msr & MSR_FP == 0 {
            self.exception(0x800, self.s.pc, 0);
            return Err(());
        }
        Ok(())
    }
    pub fn pse(&self) -> bool {
        self.cfg.paired && self.sprs[SPR_HID2] & HID2_PSE != 0
    }
    fn ra0(&self, a: usize) -> u32 {
        if a == 0 {
            0
        } else {
            self.s.r[a]
        }
    }

    /// Addition avec retenue : rD, CA si `ca`, OV si demandé.
    fn add3(&mut self, o: Op, x: u32, y: u32, c: u32, ca: bool) {
        let t = x as u64 + y as u64 + c as u64;
        let r = t as u32;
        if ca {
            self.s.ca = (t >> 32) as u32;
        }
        if o.oe() {
            self.set_ov((x ^ r) & (y ^ r) & 0x8000_0000 != 0);
        }
        self.s.r[o.d()] = r;
        self.rc(o, r);
    }

    /// Exécute `op` (à `pc`, `npc` = pc + 4).
    pub fn exec(&mut self, op: u32) -> Res {
        let o = Op(op);
        let (d, a, b) = (o.d(), o.a(), o.b());
        match o.pri() {
            1 if self.cfg.hle => {
                self.npc = self.s.lr & !3;
                unsafe { (self.bus.hle)(self.bus.ctx, op) };
                return Ok(());
            }
            3 => self.trap(d as u32, self.s.r[a], o.simm())?,
            4 => return self.exec_ps(o),
            7 => self.s.r[d] = self.s.r[a].wrapping_mul(o.simm()),
            8 => {
                let t = !self.s.r[a] as u64 + o.simm() as u64 + 1;
                self.s.ca = (t >> 32) as u32;
                self.s.r[d] = t as u32;
            }
            10 => {
                let (x, y) = (self.s.r[a], o.uimm());
                self.cmp(o.crfd(), x < y, x > y);
            }
            11 => {
                let (x, y) = (self.s.r[a] as i32, o.simm() as i32);
                self.cmp(o.crfd(), x < y, x > y);
            }
            12 | 13 => {
                let t = self.s.r[a] as u64 + o.simm() as u64;
                self.s.ca = (t >> 32) as u32;
                self.s.r[d] = t as u32;
                if o.pri() == 13 {
                    self.cr0(t as u32);
                }
            }
            14 => self.s.r[d] = self.ra0(a).wrapping_add(o.simm()),
            15 => self.s.r[d] = self.ra0(a).wrapping_add(op << 16),
            16 => {
                let ok = self.bc_taken(d as u32, a as u32);
                let t = (op & 0xFFFC) as u16 as i16 as i32 as u32;
                let t = if op & 2 != 0 { t } else { self.s.pc.wrapping_add(t) };
                if op & 1 != 0 {
                    self.s.lr = self.s.pc.wrapping_add(4);
                }
                if ok {
                    self.npc = t;
                }
            }
            17 => {
                self.exception(0xC00, self.s.pc.wrapping_add(4), 0);
                return Err(());
            }
            18 => {
                let t = ((op & 0x03FF_FFFC) << 6) as i32 as u32;
                let t = ((t as i32) >> 6) as u32;
                let t = if op & 2 != 0 { t } else { self.s.pc.wrapping_add(t) };
                if op & 1 != 0 {
                    self.s.lr = self.s.pc.wrapping_add(4);
                }
                self.npc = t;
            }
            19 => return self.exec19(o),
            20 => {
                let m = mask(op >> 6 & 31, op >> 1 & 31);
                let r = self.s.r[d].rotate_left(b as u32) & m | self.s.r[a] & !m;
                self.s.r[a] = r;
                self.rc(o, r);
            }
            21 | 23 => {
                let sh = if o.pri() == 21 { b as u32 } else { self.s.r[b] & 31 };
                let r = self.s.r[d].rotate_left(sh) & mask(op >> 6 & 31, op >> 1 & 31);
                self.s.r[a] = r;
                self.rc(o, r);
            }
            24 => self.s.r[a] = self.s.r[d] | o.uimm(),
            25 => self.s.r[a] = self.s.r[d] | op << 16,
            26 => self.s.r[a] = self.s.r[d] ^ o.uimm(),
            27 => self.s.r[a] = self.s.r[d] ^ op << 16,
            28 | 29 => {
                let r = self.s.r[d] & if o.pri() == 28 { o.uimm() } else { op << 16 };
                self.s.r[a] = r;
                self.cr0(r);
            }
            31 => return self.exec31(o),
            32..=47 => {
                let k = o.pri() - 32;
                let ea = self.ra0(a).wrapping_add(o.simm());
                match k {
                    14 | 15 => {
                        let mut ea = ea;
                        if ea & 3 != 0 {
                            return self.align(ea);
                        }
                        for i in d..32 {
                            if k == 14 {
                                let v = self.load(ea, 4)? as u32;
                                if i != a || a == 0 {
                                    self.s.r[i] = v;
                                }
                            } else {
                                self.store(ea, 4, self.s.r[i] as u64)?;
                            }
                            ea = ea.wrapping_add(4);
                        }
                    }
                    _ => {
                        let (kind, upd) = (k >> 1, k & 1 != 0);
                        self.int_ls(kind, d, a, ea, upd)?;
                    }
                }
            }
            48..=55 => {
                self.need_fp()?;
                let k = o.pri() - 48;
                let ea = self.ra0(a).wrapping_add(o.simm());
                self.fp_ls(k >> 1, d, ea)?;
                if k & 1 != 0 {
                    self.s.r[a] = ea;
                }
            }
            56 | 57 | 60 | 61 => {
                if !self.cfg.paired {
                    return self.illegal(op);
                }
                self.need_fp()?;
                let ea = self.ra0(a).wrapping_add(o.simm12());
                let (w, i) = (op >> 15 & 1 != 0, (op >> 12 & 7) as usize);
                if o.pri() < 58 {
                    self.psq_l(d, ea, w, i, op)?;
                } else {
                    self.psq_st(d, ea, w, i, op)?;
                }
                if o.pri() & 1 != 0 {
                    self.s.r[a] = ea;
                }
            }
            59 => return self.exec59(o),
            63 => return self.exec63(o),
            _ => return self.illegal(op),
        }
        Ok(())
    }

    fn cmp(&mut self, f: usize, lt: bool, gt: bool) {
        let n = if lt {
            8
        } else if gt {
            4
        } else {
            2
        };
        self.s.cr[f] = cr_make(n | self.s.so);
    }

    fn trap(&mut self, to: u32, x: u32, y: u32) -> Res {
        let (sx, sy) = (x as i32, y as i32);
        if (to & 16 != 0 && sx < sy) || (to & 8 != 0 && sx > sy) || (to & 4 != 0 && x == y) || (to & 2 != 0 && x < y) || (to & 1 != 0 && x > y) {
            self.exception(0x700, self.s.pc, 0x2_0000);
            return Err(());
        }
        Ok(())
    }

    /// Condition d'un branchement (CTR décrémenté si besoin).
    fn bc_taken(&mut self, bo: u32, bi: u32) -> bool {
        let mut ok = true;
        if bo & 4 == 0 {
            self.s.ctr = self.s.ctr.wrapping_sub(1);
            ok = (self.s.ctr != 0) != (bo & 2 != 0);
        }
        if bo & 16 == 0 {
            ok &= self.cr_bit(bi) == bo >> 3 & 1;
        }
        ok
    }

    /// Entiers : 0 lwz, 1 lbz, 2 stw, 3 stb, 4 lhz, 5 lha, 6 sth.
    fn int_ls(&mut self, kind: u32, d: usize, a: usize, ea: u32, upd: bool) -> Res {
        match kind {
            0 => self.s.r[d] = self.load(ea, 4)? as u32,
            1 => self.s.r[d] = self.load(ea, 1)? as u32,
            2 => self.store(ea, 4, self.s.r[d] as u64)?,
            3 => self.store(ea, 1, self.s.r[d] as u64 & 0xFF)?,
            4 => self.s.r[d] = self.load(ea, 2)? as u32,
            5 => self.s.r[d] = self.load(ea, 2)? as u16 as i16 as i32 as u32,
            _ => self.store(ea, 2, self.s.r[d] as u64 & 0xFFFF)?,
        }
        if upd {
            self.s.r[a] = ea;
        }
        Ok(())
    }

    /// Flottants : 0 lfs, 1 lfd, 2 stfs, 3 stfd.
    fn fp_ls(&mut self, kind: u32, d: usize, ea: u32) -> Res {
        match kind {
            0 => {
                let v = fpu::to_double(self.load(ea, 4)? as u32);
                self.s.f[d][0] = v;
                if self.pse() {
                    self.s.f[d][1] = v;
                }
            }
            1 => self.s.f[d][0] = self.load(ea, 8)?,
            2 => self.store(ea, 4, fpu::to_single(self.s.f[d][0]) as u64)?,
            _ => self.store(ea, 8, self.s.f[d][0])?,
        }
        Ok(())
    }

    pub fn psq_l(&mut self, d: usize, ea: u32, w: bool, i: usize, op: u32) -> Res {
        if self.sprs[SPR_HID2] & HID2_LSQE == 0 {
            return self.illegal(op);
        }
        let g = self.gqr[i] >> 16;
        let (ty, sc) = (g & 7, g >> 8 & 63);
        let n = qsize(ty);
        let mut v = [1.0f64.to_bits(); 2];
        // Les deux éléments sont lus ensemble.
        let total = if w { n } else { 2 * n };
        let raw = self.load(ea, total)?;
        for (k, x) in v.iter_mut().enumerate().take(if w { 1 } else { 2 }) {
            let e = raw >> (8 * (total - (k as u32 + 1) * n));
            *x = if n == 4 { fpu::to_double(e as u32) } else { dequant(ty, sc, e) };
        }
        self.s.f[d] = v;
        Ok(())
    }
    pub fn psq_st(&mut self, d: usize, ea: u32, w: bool, i: usize, op: u32) -> Res {
        if self.sprs[SPR_HID2] & HID2_LSQE == 0 {
            return self.illegal(op);
        }
        let g = self.gqr[i];
        let (ty, sc) = (g & 7, g >> 8 & 63);
        let n = qsize(ty);
        let mut all = 0;
        for k in 0..if w { 1 } else { 2 } {
            let x = self.s.f[d][k];
            let raw = if n == 4 { fpu::to_single_ftz(x) as u64 } else { quant(ty, sc, x) };
            all = all << (8 * n) | raw;
        }
        self.store(ea, if w { n } else { 2 * n }, all)
    }

    fn exec19(&mut self, o: Op) -> Res {
        let op = o.0;
        match o.xo10() {
            0 => self.s.cr[o.crfd()] = cr_make(cr_bits(self.s.cr[(op >> 18 & 7) as usize])),
            16 => {
                let t = self.s.lr & !3;
                let ok = self.bc_taken(op >> 21 & 31, op >> 16 & 31);
                if op & 1 != 0 {
                    self.s.lr = self.s.pc.wrapping_add(4);
                }
                if ok {
                    self.npc = t;
                }
            }
            528 => {
                let t = self.s.ctr & !3;
                let ok = op >> 21 & 16 != 0 || self.cr_bit(op >> 16 & 31) == op >> 24 & 1;
                if op & 1 != 0 {
                    self.s.lr = self.s.pc.wrapping_add(4);
                }
                if ok {
                    self.npc = t;
                }
            }
            50 => {
                self.privileged()?;
                let v = self.sprs[SPR_SRR1];
                let m = 0x87C0_FF73;
                self.s.msr = (self.s.msr & !m | v & m) & !0x4_0000;
                self.npc = self.sprs[SPR_SRR0] & !3;
                self.event |= EV_MODE;
                self.mode_changed();
            }
            150 => {}
            k @ (33 | 129 | 193 | 225 | 257 | 289 | 417 | 449) => {
                let (x, y) = (self.cr_bit(op >> 16 & 31), self.cr_bit(op >> 11 & 31));
                let v = match k {
                    33 => !(x | y),
                    129 => x & !y,
                    193 => x ^ y,
                    225 => !(x & y),
                    257 => x & y,
                    289 => !(x ^ y),
                    417 => x | !y,
                    _ => x | y,
                };
                self.set_cr_bit(op >> 21 & 31, v);
            }
            _ => return self.illegal(op),
        }
        Ok(())
    }

    fn exec31(&mut self, o: Op) -> Res {
        let op = o.0;
        let (d, a, b) = (o.d(), o.a(), o.b());
        let (ra, rb) = (self.s.r[a], self.s.r[b]);
        let xo = o.xo10();
        // Additions et produits : bit OE à part.
        match xo & 0x1FF {
            8 => {
                self.add3(o, !ra, rb, 1, true);
                return Ok(());
            }
            10 => {
                self.add3(o, ra, rb, 0, true);
                return Ok(());
            }
            40 => {
                self.add3(o, !ra, rb, 1, false);
                return Ok(());
            }
            104 => {
                self.add3(o, !ra, 0, 1, false);
                return Ok(());
            }
            136 => {
                self.add3(o, !ra, rb, self.s.ca, true);
                return Ok(());
            }
            138 => {
                self.add3(o, ra, rb, self.s.ca, true);
                return Ok(());
            }
            200 => {
                self.add3(o, !ra, 0, self.s.ca, true);
                return Ok(());
            }
            202 => {
                self.add3(o, ra, 0, self.s.ca, true);
                return Ok(());
            }
            232 => {
                self.add3(o, !ra, !0, self.s.ca, true);
                return Ok(());
            }
            234 => {
                self.add3(o, ra, !0, self.s.ca, true);
                return Ok(());
            }
            266 => {
                self.add3(o, ra, rb, 0, false);
                return Ok(());
            }
            11 | 75 if xo < 512 => {
                let r = if xo == 11 { (ra as u64 * rb as u64 >> 32) as u32 } else { ((ra as i32 as i64 * rb as i32 as i64) >> 32) as u32 };
                self.s.r[d] = r;
                self.rc(o, r);
                return Ok(());
            }
            235 => {
                let p = ra as i32 as i64 * rb as i32 as i64;
                if o.oe() {
                    self.set_ov(p != p as i32 as i64);
                }
                self.s.r[d] = p as u32;
                self.rc(o, p as u32);
                return Ok(());
            }
            459 => {
                let r = if rb == 0 { 0 } else { ra / rb };
                if o.oe() {
                    self.set_ov(rb == 0);
                }
                self.s.r[d] = r;
                self.rc(o, r);
                return Ok(());
            }
            491 => {
                let bad = rb == 0 || (ra == 0x8000_0000 && rb == !0);
                let r = if bad { (ra as i32 >> 31) as u32 } else { (ra as i32 / rb as i32) as u32 };
                if o.oe() {
                    self.set_ov(bad);
                }
                self.s.r[d] = r;
                self.rc(o, r);
                return Ok(());
            }
            _ => {}
        }
        let ea = self.ra0(a).wrapping_add(rb);
        match xo {
            0 => self.cmp(o.crfd(), (ra as i32) < rb as i32, ra as i32 > rb as i32),
            32 => self.cmp(o.crfd(), ra < rb, ra > rb),
            4 => self.trap(d as u32, ra, rb)?,
            19 => self.s.r[d] = self.cr(),
            144 => {
                let m = op >> 12 & 0xFF;
                for i in 0..8 {
                    if m >> (7 - i) & 1 != 0 {
                        self.s.cr[i] = cr_make(self.s.r[d] >> (28 - 4 * i) & 15);
                    }
                }
            }
            512 => {
                let x = self.xer() >> 28;
                self.s.cr[o.crfd()] = cr_make(x);
                self.set_xer(self.xer() & 0x0FFF_FFFF);
            }
            20 => {
                if ea & 3 != 0 {
                    return self.align(ea);
                }
                let v = self.load(ea, 4)? as u32;
                self.s.r[d] = v;
                self.s.reserve = 1;
                self.s.reserve_addr = ea;
            }
            150 => {
                if ea & 3 != 0 {
                    return self.align(ea);
                }
                let ok = self.s.reserve != 0 && self.s.reserve_addr == ea;
                if ok {
                    self.store(ea, 4, self.s.r[d] as u64)?;
                }
                self.s.reserve = 0;
                self.s.cr[0] = cr_make((ok as u32) << 1 | self.s.so);
            }
            23 => self.int_ls(0, d, a, ea, false)?,
            55 => self.int_ls(0, d, a, ea, true)?,
            87 => self.int_ls(1, d, a, ea, false)?,
            119 => self.int_ls(1, d, a, ea, true)?,
            151 => self.int_ls(2, d, a, ea, false)?,
            183 => self.int_ls(2, d, a, ea, true)?,
            215 => self.int_ls(3, d, a, ea, false)?,
            247 => self.int_ls(3, d, a, ea, true)?,
            279 => self.int_ls(4, d, a, ea, false)?,
            311 => self.int_ls(4, d, a, ea, true)?,
            343 => self.int_ls(5, d, a, ea, false)?,
            375 => self.int_ls(5, d, a, ea, true)?,
            407 => self.int_ls(6, d, a, ea, false)?,
            439 => self.int_ls(6, d, a, ea, true)?,
            534 => self.s.r[d] = (self.load(ea, 4)? as u32).swap_bytes(),
            790 => self.s.r[d] = (self.load(ea, 2)? as u16).swap_bytes() as u32,
            662 => self.store(ea, 4, self.s.r[d].swap_bytes() as u64)?,
            918 => self.store(ea, 2, (self.s.r[d] as u16).swap_bytes() as u64)?,
            535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 => {
                self.need_fp()?;
                self.fp_ls((xo >> 6 & 3) & 3, d, ea)?;
                if xo & 32 != 0 {
                    self.s.r[a] = ea;
                }
            }
            983 => {
                self.need_fp()?;
                self.store(ea, 4, self.s.f[d][0] & 0xFFFF_FFFF)?;
            }
            533 | 597 => {
                let (mut ea, n) = if xo == 597 { (self.ra0(a), if b == 0 { 32 } else { b as u32 }) } else { (ea, self.s.xer & 127) };
                let mut r = d;
                for i in 0..n {
                    let sh = 24 - 8 * (i & 3);
                    if i & 3 == 0 {
                        if i != 0 {
                            r = (r + 1) & 31;
                        }
                        self.s.r[r] = 0;
                    }
                    self.s.r[r] |= (self.load(ea, 1)? as u32) << sh;
                    ea = ea.wrapping_add(1);
                }
            }
            661 | 725 => {
                let (mut ea, n) = if xo == 725 { (self.ra0(a), if b == 0 { 32 } else { b as u32 }) } else { (ea, self.s.xer & 127) };
                let mut r = d;
                for i in 0..n {
                    if i & 3 == 0 && i != 0 {
                        r = (r + 1) & 31;
                    }
                    self.store(ea, 1, (self.s.r[r] >> (24 - 8 * (i & 3)) & 0xFF) as u64)?;
                    ea = ea.wrapping_add(1);
                }
            }
            24 => self.logic(o, if rb & 32 != 0 { 0 } else { self.s.r[d] << (rb & 31) }),
            536 => self.logic(o, if rb & 32 != 0 { 0 } else { self.s.r[d] >> (rb & 31) }),
            792 | 824 => {
                let n = if xo == 824 { b as u32 } else { rb & 63 };
                let v = self.s.r[d] as i32;
                let (r, lost) = if n > 31 { (v >> 31, v) } else { (v >> n, v & ((1i64 << n) - 1) as i32) };
                self.s.ca = (v < 0 && lost != 0) as u32;
                self.logic(o, r as u32);
            }
            26 => self.logic(o, self.s.r[d].leading_zeros()),
            28 => self.logic(o, self.s.r[d] & rb),
            60 => self.logic(o, self.s.r[d] & !rb),
            124 => self.logic(o, !(self.s.r[d] | rb)),
            284 => self.logic(o, !(self.s.r[d] ^ rb)),
            316 => self.logic(o, self.s.r[d] ^ rb),
            412 => self.logic(o, self.s.r[d] | !rb),
            444 => self.logic(o, self.s.r[d] | rb),
            476 => self.logic(o, !(self.s.r[d] & rb)),
            922 => self.logic(o, self.s.r[d] as i16 as i32 as u32),
            954 => self.logic(o, self.s.r[d] as i8 as i32 as u32),
            54 | 86 | 246 | 278 | 566 | 598 | 854 | 758 => {}
            470 => self.privileged()?,
            982 => {
                if self.replay.is_none() {
                    self.code.invalidate_line(ea);
                    self.event |= EV_MODE;
                }
            }
            1014 => {
                let e = ea & !31;
                for k in 0..4 {
                    self.store(e + 8 * k, 8, 0)?;
                }
            }
            310 | 438 => {
                self.sprs[SPR_DAR] = ea;
                self.sprs[SPR_DSISR] = 0x0010_0000;
                self.exception(0x300, self.s.pc, 0);
                return Err(());
            }
            83 => {
                self.privileged()?;
                self.s.r[d] = self.s.msr;
            }
            146 => {
                self.privileged()?;
                self.s.msr = self.s.r[d];
                self.event |= EV_MODE;
                self.mode_changed();
            }
            210 | 242 => {
                self.privileged()?;
                let i = if xo == 210 { a & 15 } else { (rb >> 28) as usize };
                if self.sr[i] != self.s.r[d] {
                    self.sr[i] = self.s.r[d];
                    self.tlb.fill(Tlb::default());
                self.gather_va = u32::MAX;
                    if self.sprs[SPR_SDR1] != 0 {
                        self.code.clear();
                        self.event |= EV_MODE;
                    }
                }
            }
            595 | 659 => {
                self.privileged()?;
                let i = if xo == 595 { a & 15 } else { (rb >> 28) as usize };
                self.s.r[d] = self.sr[i];
            }
            306 => {
                self.privileged()?;
                self.tlb.fill(Tlb::default());
                self.gather_va = u32::MAX;
            }
            339 => {
                let s = o.spr();
                if s & 16 != 0 {
                    self.privileged()?;
                }
                self.s.r[d] = self.read_spr(s);
            }
            371 => {
                self.s.r[d] = self.read_spr(o.spr());
            }
            467 => {
                let s = o.spr();
                if s & 16 != 0 {
                    self.privileged()?;
                }
                self.write_spr(s, self.s.r[d]);
            }
            _ => return self.illegal(op),
        }
        Ok(())
    }

    fn logic(&mut self, o: Op, r: u32) {
        self.s.r[o.a()] = r;
        self.rc(o, r);
    }

    /// Registre lu d'une horloge ou de la machine : noté, rejoué.
    fn volatile(&mut self, s: usize, f: impl FnOnce(&mut Cpu) -> u32) -> u32 {
        if let Some(q) = &mut self.replay {
            return match q.pop_front() {
                Some(Log::Spr(n, v)) if n as usize == s => v,
                _ => {
                    self.replay_bad = Some(format!("registre spécial {s} non attendu"));
                    0
                }
            };
        }
        let v = f(self);
        if let Some(l) = &mut self.log {
            l.push(Log::Spr(s as u32, v));
        }
        v
    }

    pub fn read_spr(&mut self, s: usize) -> u32 {
        let s = self.spr_alias(s);
        match s {
            1 => self.xer(),
            8 => self.s.lr,
            9 => self.s.ctr,
            SPR_DEC => self.volatile(s, |c| c.dec()),
            268 | 284 => self.volatile(s, |c| c.tb() as u32),
            269 | 285 => self.volatile(s, |c| (c.tb() >> 32) as u32),
            SPR_PVR => self.cfg.pvr,
            SPR_UPIR if self.cfg.cores > 1 => self.cfg.core,
            912..=919 if self.cfg.paired => self.gqr[s - 912],
            _ if self.cfg.extra_sprs.contains(&(s as u16)) => self.volatile(s, |c| unsafe { (c.bus.spr)(c.bus.ctx, s as u32, 0, 0) }),
            _ => self.sprs[s],
        }
    }

    pub fn write_spr(&mut self, s: usize, v: u32) {
        let s = self.spr_alias(s);
        match s {
            1 => self.set_xer(v),
            8 => self.s.lr = v,
            9 => self.s.ctr = v,
            912..=919 if self.cfg.paired => self.gqr[s - 912] = v,
            // Effets déjà produits par le code traduit.
            _ if self.replay.is_some() => {
                self.sprs[s] = match s {
                    SPR_WPAR => v & !31,
                    SPR_DMAL => v & !3,
                    SPR_HID0 => v & !0xC00,
                    _ => v,
                }
            }
            SPR_DEC => self.set_dec(v),
            284 => self.set_tb(None, Some(v)),
            285 => self.set_tb(Some(v), None),
            SPR_PVR => {}
            SPR_UPIR if self.cfg.cores > 1 => {}
            SPR_HID2 if self.cfg.paired => {
                self.sprs[s] = v;
                self.event |= EV_MODE;
                self.mode_changed();
            }
            SPR_WPAR if self.cfg.paired => {
                self.sprs[s] = v & !31;
                self.gather_n = 0;
                self.mode_changed();
            }
            SPR_DMAL if self.cfg.paired => {
                self.sprs[s] = v & !3;
                if v & 2 != 0 {
                    self.lc_dma(v);
                }
            }
            SPR_HID0 => {
                self.sprs[s] = v & !0xC00;
                // HID0[ICFI] : tout le cache d'instructions est oublié.
                if v & 0x800 != 0 {
                    self.code.clear();
                    self.event |= EV_MODE;
                }
            }
            SPR_SDR1 => {
                self.sprs[s] = v;
                self.rebuild(true);
            }
            528..=543 => {
                if self.sprs[s] != v {
                    self.sprs[s] = v;
                    self.rebuild(true);
                }
            }
            560..=575 if self.cfg.bats8 => {
                if self.sprs[s] != v {
                    self.sprs[s] = v;
                    self.rebuild(true);
                }
            }
            _ if self.cfg.extra_sprs.contains(&(s as u16)) => {
                unsafe { (self.bus.spr)(self.bus.ctx, s as u32, v, 1) };
            }
            _ => self.sprs[s] = v,
        }
    }

    /// Copie entre la mémoire et le cache verrouillé (DMAU, DMAL).
    fn lc_dma(&mut self, l: u32) {
        let u = self.sprs[SPR_DMAU];
        let n = match (u & 31) << 2 | l >> 2 & 3 {
            0 => 128,
            n => n,
        } * 32;
        let (mem, lc) = (u & !31, l & !31);
        let lc = self.translate(lc, false, false).unwrap_or(lc);
        let (src, dst) = if l & 0x10 != 0 { (mem, lc) } else { (lc, mem) };
        for i in (0..n).step_by(32) {
            if let (Some(s), Some(d)) = (self.phys(src.wrapping_add(i)), self.phys(dst.wrapping_add(i))) {
                unsafe { std::ptr::copy(s, d, 32) };
            }
        }
    }

    // --- Virgule flottante ---

    /// Exception d'un résultat flottant permise (FEX et MSR[FE]) ?
    fn fp_trap(&mut self) -> Res {
        if self.s.fpscr & fpu::FEX != 0 && self.s.msr & MSR_FE != 0 {
            self.exception(0x700, self.s.pc, 0x10_0000);
            return Err(());
        }
        Ok(())
    }
    fn fp_rc(&mut self, o: Op) {
        if o.rc() {
            self.s.cr[1] = cr_make(self.s.fpscr >> 28);
        }
    }
    fn fp_end(&mut self, o: Op) -> Res {
        self.fp_rc(o);
        self.fp_trap()
    }
    /// Résultat en simple précision : les deux moitiés du registre.
    fn set_single(&mut self, d: usize, v: u64) {
        self.s.f[d][0] = v;
        if self.pse() {
            self.s.f[d][1] = v;
        }
    }

    fn exec59(&mut self, o: Op) -> Res {
        let op = o.0;
        self.need_fp()?;
        let k = o.xo5();
        if !matches!(k, 18 | 20 | 21 | 24 | 25 | 28..=31) {
            return self.illegal(op);
        }
        sync_fprf(&mut self.s);
        let f = &mut self.s.fpscr;
        let (a, b, c) = (self.s.f[o.a()][0], self.s.f[o.b()][0], self.s.f[o.c()][0]);
        if let Some(r) = arith(f, k, a, b, c, true) {
            fpu::set_fprf(f, r, true);
            self.set_single(o.d(), r);
        }
        self.fp_end(o)
    }

    fn exec63(&mut self, o: Op) -> Res {
        let op = o.0;
        self.need_fp()?;
        sync_fprf(&mut self.s);
        let d = o.d();
        let (a, b, c) = (self.s.f[o.a()][0], self.s.f[o.b()][0], self.s.f[o.c()][0]);
        match o.xo5() {
            k @ (18 | 20 | 21 | 25 | 28..=31) => {
                if let Some(r) = arith(&mut self.s.fpscr, k, a, b, c, false) {
                    fpu::set_fprf(&mut self.s.fpscr, r, false);
                    self.s.f[d][0] = r;
                }
                return self.fp_end(o);
            }
            23 => {
                self.s.f[d][0] = sel(a, b, c);
                self.fp_rc(o);
                return Ok(());
            }
            26 => {
                if let Some(r) = fpu::rsqrte(&mut self.s.fpscr, b) {
                    fpu::set_fprf(&mut self.s.fpscr, r, false);
                    self.s.f[d][0] = r;
                }
                return self.fp_end(o);
            }
            _ => {}
        }
        match o.xo10() {
            0 | 32 => {
                let r = fpu::compare(&mut self.s.fpscr, a, b, o.xo10() == 32);
                self.s.cr[o.crfd()] = cr_make(r);
                return self.fp_trap();
            }
            12 => {
                if let Some(r) = fpu::rsp(&mut self.s.fpscr, b) {
                    fpu::set_fprf(&mut self.s.fpscr, r, true);
                    self.set_single(d, r);
                }
                return self.fp_end(o);
            }
            14 | 15 => {
                let rn = if o.xo10() == 15 { 1 } else { self.s.fpscr & 3 };
                if let Some(r) = fpu::ctiw(&mut self.s.fpscr, b, rn) {
                    self.s.f[d][0] = r;
                }
                return self.fp_end(o);
            }
            40 => self.s.f[d][0] = b ^ 1 << 63,
            72 => self.s.f[d][0] = b,
            136 => self.s.f[d][0] = b | 1 << 63,
            264 => self.s.f[d][0] = b & !(1 << 63),
            38 | 70 => {
                let bit = 1u32 << (31 - d as u32);
                if o.xo10() == 38 {
                    if bit & (fpu::FEX | fpu::VX) == 0 {
                        fpu::raise(&mut self.s.fpscr, bit);
                    }
                } else if bit & (fpu::FEX | fpu::VX) == 0 {
                    self.s.fpscr &= !bit;
                }
                return self.fpscr_changed(o);
            }
            64 => {
                let s = op >> 18 & 7;
                let v = self.s.fpscr >> (28 - 4 * s) & 15;
                self.s.cr[o.crfd()] = cr_make(v);
                // Les drapeaux collants lus sont effacés.
                let clear = (15 << (28 - 4 * s)) & (fpu::FX | fpu::OX | fpu::UX | fpu::ZX | fpu::XX | fpu::VX_ALL);
                self.s.fpscr &= !clear;
                fpu::summary(&mut self.s.fpscr);
                return Ok(());
            }
            134 => {
                let sh = 28 - 4 * o.crfd() as u32;
                let m = (15 << sh) & !(fpu::FEX | fpu::VX);
                let v = (op >> 12 & 15) << sh;
                self.s.fpscr = self.s.fpscr & !m | v & m;
                return self.fpscr_changed(o);
            }
            583 => self.s.f[d][0] = 0xFFF8_0000_0000_0000 | self.s.fpscr as u64,
            711 => {
                let fm = op >> 17 & 0xFF;
                let mut m = 0;
                for i in 0..8 {
                    if fm >> i & 1 != 0 {
                        m |= 15 << (4 * i);
                    }
                }
                m &= !(fpu::FEX | fpu::VX);
                self.s.fpscr = self.s.fpscr & !m | b as u32 & m;
                return self.fpscr_changed(o);
            }
            _ => return self.illegal(op),
        }
        self.fp_rc(o);
        Ok(())
    }

    fn fpscr_changed(&mut self, o: Op) -> Res {
        self.s.fpscr &= !0x800;
        fpu::summary(&mut self.s.fpscr);
        self.event |= EV_MODE;
        self.mode_changed();
        self.fp_end(o)
    }

    fn exec_ps(&mut self, o: Op) -> Res {
        let op = o.0;
        if !self.pse() {
            return self.illegal(op);
        }
        let d = o.d();
        match op >> 1 & 63 {
            6 | 7 | 38 | 39 => {
                self.need_fp()?;
                let ea = self.ra0(o.a()).wrapping_add(self.s.r[o.b()]);
                let (w, i) = (op >> 10 & 1 != 0, (op >> 7 & 7) as usize);
                if op & 2 == 0 {
                    self.psq_l(d, ea, w, i, op)?;
                } else {
                    self.psq_st(d, ea, w, i, op)?;
                }
                if op & 0x40 != 0 {
                    self.s.r[o.a()] = ea;
                }
                return Ok(());
            }
            _ => {}
        }
        if o.xo10() == 1014 {
            let ea = self.ra0(o.a()).wrapping_add(self.s.r[o.b()]) & !31;
            for k in 0..4 {
                self.store(ea + 8 * k, 8, 0)?;
            }
            return Ok(());
        }
        self.need_fp()?;
        sync_fprf(&mut self.s);
        let (a, b, c) = (self.s.f[o.a()], self.s.f[o.b()], self.s.f[o.c()]);
        let f = &mut self.s.fpscr;
        let k = o.xo5();
        // Opérandes des deux moitiés : (a, b, c).
        let two: Option<(u32, [[u64; 3]; 2])> = match k {
            18 | 20 | 21 | 25 | 28..=31 => Some((k, [[a[0], b[0], c[0]], [a[1], b[1], c[1]]])),
            12 => Some((25, [[a[0], 0, c[0]], [a[1], 0, c[0]]])),
            13 => Some((25, [[a[0], 0, c[1]], [a[1], 0, c[1]]])),
            14 => Some((29, [[a[0], b[0], c[0]], [a[1], b[1], c[0]]])),
            15 => Some((29, [[a[0], b[0], c[1]], [a[1], b[1], c[1]]])),
            24 => Some((24, [[0, b[0], 0], [0, b[1], 0]])),
            _ => None,
        };
        if let Some((k, v)) = two {
            let r1 = arith(f, k, v[1][0], v[1][1], v[1][2], true);
            let r0 = arith(f, k, v[0][0], v[0][1], v[0][2], true);
            if let (Some(x), Some(y)) = (r0, r1) {
                fpu::set_fprf(f, x, true);
                self.s.f[d] = [x, y];
            }
            return self.fp_end(o);
        }
        match k {
            10 | 11 => {
                let (other, r);
                {
                    let mut g = *f & (3 | fpu::NI);
                    let x = if k == 10 { c[1] } else { c[0] };
                    other = fpu::rsp(&mut g, x).unwrap_or(x);
                    r = fpu::add(f, a[0], b[1], false, true);
                }
                if let Some(r) = r {
                    fpu::set_fprf(f, r, true);
                    self.s.f[d] = if k == 10 { [r, other] } else { [other, r] };
                }
                return self.fp_end(o);
            }
            23 => {
                self.s.f[d] = [sel(a[0], b[0], c[0]), sel(a[1], b[1], c[1])];
                self.fp_rc(o);
                return Ok(());
            }
            26 => {
                let mut half = |x: u64| {
                    let r = fpu::rsqrte(f, x)?;
                    let mut g = *f & (3 | fpu::NI);
                    Some(fpu::rsp(&mut g, r).unwrap_or(r))
                };
                let r1 = half(b[1]);
                let r0 = half(b[0]);
                if let (Some(x), Some(y)) = (r0, r1) {
                    fpu::set_fprf(f, x, true);
                    self.s.f[d] = [x, y];
                }
                return self.fp_end(o);
            }
            _ => {}
        }
        const SG: u64 = 1 << 63;
        match o.xo10() {
            x @ (0 | 32 | 64 | 96) => {
                let h = (x >> 6) as usize;
                let r = fpu::compare(f, a[h], b[h], x & 32 != 0);
                self.s.cr[o.crfd()] = cr_make(r);
                return self.fp_trap();
            }
            40 => self.s.f[d] = [b[0] ^ SG, b[1] ^ SG],
            72 => self.s.f[d] = b,
            136 => self.s.f[d] = [b[0] | SG, b[1] | SG],
            264 => self.s.f[d] = [b[0] & !SG, b[1] & !SG],
            528 => self.s.f[d] = [a[0], b[0]],
            560 => self.s.f[d] = [a[0], b[1]],
            592 => self.s.f[d] = [a[1], b[0]],
            624 => self.s.f[d] = [a[1], b[1]],
            _ => return self.illegal(op),
        }
        self.fp_rc(o);
        Ok(())
    }
}

/// Opération arithmétique (code étendu sur 5 bits) ; None : résultat non écrit (exception permise).
pub fn arith(f: &mut u32, k: u32, a: u64, b: u64, c: u64, single: bool) -> Option<u64> {
    match k {
        18 => fpu::div(f, a, b, single),
        20 => fpu::add(f, a, b, true, single),
        21 => fpu::add(f, a, b, false, single),
        24 => fpu::res(f, b),
        25 => fpu::mul(f, a, c, single),
        28 => fpu::madd(f, a, c, b, true, false, single),
        29 => fpu::madd(f, a, c, b, false, false, single),
        30 => fpu::madd(f, a, c, b, true, true, single),
        _ => fpu::madd(f, a, c, b, false, true, single),
    }
}

pub fn sel(a: u64, b: u64, c: u64) -> u64 {
    if f64::from_bits(a) >= 0.0 {
        c
    } else {
        b
    }
}
