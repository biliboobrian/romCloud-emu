//! GTE (COP2) : registres, commandes et leurs particularités (saturations, drapeaux, division UNR,
//! files). Les commandes sont des routines spécialisées à la compilation de Rust (une par combinaison de
//! champs : sf, lm, et pour MVMVA matrice, vecteur, translation) ; le traducteur choisit la bonne et
//! l'appelle directement.

/// Registres dans leur forme lue par le processeur (16 bits déjà étendus).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Gte {
    pub d: [u32; 32],
    pub c: [u32; 32],
}

impl Default for Gte {
    fn default() -> Self {
        Gte { d: [0; 32], c: [0; 32] }
    }
}

pub type GteFn = unsafe extern "C" fn(*mut Gte);

const ERROR_BITS: u32 = 0x7F87_E000;

/// Durée d'une commande.
pub fn cycles(op: u32) -> u32 {
    match op & 63 {
        0x01 => 15,
        0x06 => 8,
        0x0C => 6,
        0x10 | 0x11 | 0x12 | 0x29 => 8,
        0x13 => 19,
        0x14 => 13,
        0x16 => 44,
        0x1B => 17,
        0x1C => 11,
        0x1E => 14,
        0x20 => 30,
        0x28 | 0x2D | 0x3D | 0x3E => 5,
        0x2A => 17,
        0x2E => 6,
        0x30 => 23,
        0x3F => 39,
        _ => 1,
    }
}

/// Place dans `TABLE` de la routine d'une commande.
pub fn table_index(op: u32) -> usize {
    if op & 63 == 0x12 {
        (256 + ((op >> 19) & 1) * 128 + ((op >> 10) & 1) * 64 + ((op >> 17) & 3) * 16 + ((op >> 15) & 3) * 4 + ((op >> 13) & 3)) as usize
    } else {
        ((op & 63) * 4 + ((op >> 19) & 1) * 2 + ((op >> 10) & 1)) as usize
    }
}

const fn sx(v: u32) -> i64 {
    v as i16 as i64
}

/// Écriture du registre de données `r` : 0 simple, 1 étendu en signe (16 bits), 2 étendu par des zéros,
/// 3 effet particulier.
pub fn data_kind(r: usize) -> u8 {
    match r {
        1 | 3 | 5 | 8..=11 => 1,
        7 | 16..=19 => 2,
        15 | 28..=31 => 3,
        _ => 0,
    }
}
/// Idem, registre de contrôle.
pub fn ctrl_kind(r: usize) -> u8 {
    match r {
        4 | 12 | 20 | 26 | 27 | 29 | 30 => 1,
        31 => 3,
        _ => 0,
    }
}

const UNR: [u8; 257] = {
    let mut t = [0u8; 257];
    let mut i = 0;
    while i < 257 {
        let v = (0x40000 / (i as i32 + 0x100) + 1) / 2 - 0x101;
        t[i] = if v < 0 { 0 } else { v as u8 };
        i += 1;
    }
    t
};

fn divide(h: u32, sz: u32) -> Option<u32> {
    if h >= sz * 2 {
        return None;
    }
    let z = (sz as u16).leading_zeros();
    let n = (h << z) as u64;
    let d = sz << z;
    let u = UNR[((d - 0x7FC0) >> 7) as usize] as u32 + 0x101;
    let d = 0x200_0080u32.wrapping_sub(d * u) >> 8;
    let d = (0x80 + d * u) >> 8;
    Some(((n * d as u64 + 0x8000) >> 16).min(0x1FFFF) as u32)
}

impl Gte {
    pub fn read_data(&self, r: usize) -> u32 {
        match r {
            15 => self.d[14],
            28 | 29 => {
                let f = |v: u32| (v as i32 >> 7).clamp(0, 31) as u32;
                f(self.d[9]) | f(self.d[10]) << 5 | f(self.d[11]) << 10
            }
            _ => self.d[r],
        }
    }

    pub fn write_data(&mut self, r: usize, v: u32) {
        match r {
            15 => {
                self.d[12] = self.d[13];
                self.d[13] = self.d[14];
                self.d[14] = v;
            }
            28 => {
                self.d[9] = (v & 31) << 7;
                self.d[10] = (v >> 5 & 31) << 7;
                self.d[11] = (v >> 10 & 31) << 7;
            }
            29 | 31 => {}
            30 => {
                self.d[30] = v;
                self.d[31] = if v as i32 >= 0 { v.leading_zeros() } else { v.leading_ones() };
            }
            _ => {
                self.d[r] = match data_kind(r) {
                    1 => v as i16 as i32 as u32,
                    2 => v & 0xFFFF,
                    _ => v,
                }
            }
        }
    }

    pub fn write_ctrl(&mut self, r: usize, v: u32) {
        self.c[r] = match ctrl_kind(r) {
            1 => v as i16 as i32 as u32,
            3 => {
                let f = v & 0x7FFF_F000;
                f | ((f & ERROR_BITS != 0) as u32) << 31
            }
            _ => v,
        };
    }

    /// Commande (interpréteur).
    pub fn command(&mut self, op: u32) {
        let i = table_index(op);
        let f = TABLE[i >> 4][i & 15];
        // SAFETY : la routine ne touche que ces registres.
        unsafe { f(self) }
    }

    #[inline(always)]
    fn flag(&mut self, b: u32) {
        self.c[31] |= b;
    }

    /// Somme partielle sur 44 bits du canal `i` (1 à 3).
    #[inline(always)]
    fn check44(&mut self, i: usize, v: i64) {
        if v > 0x7FF_FFFF_FFFF {
            self.flag(1 << (31 - i));
        }
        if v < -0x800_0000_0000 {
            self.flag(1 << (28 - i));
        }
    }
    #[inline(always)]
    fn wrap44(&mut self, i: usize, v: i64) -> i64 {
        self.check44(i, v);
        (v << 20) >> 20
    }
    #[inline(always)]
    fn set_mac(&mut self, i: usize, v: i64, sh: u32) -> i32 {
        self.check44(i, v);
        let r = (v >> sh) as i32;
        self.d[24 + i] = r as u32;
        r
    }
    #[inline(always)]
    fn set_ir(&mut self, i: usize, v: i32, lm: bool) {
        let lo = if lm { 0 } else { -0x8000 };
        let c = v.clamp(lo, 0x7FFF);
        if c != v {
            self.flag(1 << (25 - i));
        }
        self.d[8 + i] = c as u32;
    }
    #[inline(always)]
    fn mac_ir(&mut self, i: usize, v: i64, sh: u32, lm: bool) {
        let m = self.set_mac(i, v, sh);
        self.set_ir(i, m, lm);
    }
    #[inline(always)]
    fn set_mac0(&mut self, v: i64) {
        self.check_mac0(v);
        self.d[24] = v as u32;
    }
    #[inline(always)]
    fn check_mac0(&mut self, v: i64) {
        if v > 0x7FFF_FFFF {
            self.flag(1 << 16);
        }
        if v < -0x8000_0000 {
            self.flag(1 << 15);
        }
    }
    #[inline(always)]
    fn set_ir0(&mut self, v: i32) {
        let c = v.clamp(0, 0x1000);
        if c != v {
            self.flag(1 << 12);
        }
        self.d[8] = c as u32;
    }
    #[inline(always)]
    fn set_otz(&mut self, v: i32) {
        let c = v.clamp(0, 0xFFFF);
        if c != v {
            self.flag(1 << 18);
        }
        self.d[7] = c as u32;
    }
    #[inline(always)]
    fn push_sz(&mut self, v: i32) {
        let c = v.clamp(0, 0xFFFF);
        if c != v {
            self.flag(1 << 18);
        }
        self.d[16] = self.d[17];
        self.d[17] = self.d[18];
        self.d[18] = self.d[19];
        self.d[19] = c as u32;
    }
    #[inline(always)]
    fn push_sxy(&mut self, x: i32, y: i32) {
        let cx = x.clamp(-0x400, 0x3FF);
        let cy = y.clamp(-0x400, 0x3FF);
        if cx != x {
            self.flag(1 << 14);
        }
        if cy != y {
            self.flag(1 << 13);
        }
        self.d[12] = self.d[13];
        self.d[13] = self.d[14];
        self.d[14] = cx as u32 & 0xFFFF | (cy as u32) << 16;
    }
    #[inline(always)]
    fn push_rgb(&mut self) {
        let mut out = self.d[6] & 0xFF00_0000;
        for i in 0..3 {
            let v = self.d[25 + i] as i32 >> 4;
            let c = v.clamp(0, 255);
            if c != v {
                self.flag(1 << (21 - i));
            }
            out |= (c as u32) << (8 * i);
        }
        self.d[20] = self.d[21];
        self.d[21] = self.d[22];
        self.d[22] = out;
    }

    /// Ligne `r` de la matrice placée en `base` (0 RT, 8 L, 16 LC).
    #[inline(always)]
    fn row(&self, base: usize, r: usize) -> [i64; 3] {
        let c = &self.c[base..base + 5];
        match r {
            0 => [sx(c[0]), sx(c[0] >> 16), sx(c[1])],
            1 => [sx(c[1] >> 16), sx(c[2]), sx(c[2] >> 16)],
            _ => [sx(c[3]), sx(c[3] >> 16), sx(c[4])],
        }
    }
    #[inline(always)]
    fn vec(&self, v: usize) -> [i64; 3] {
        if v < 3 {
            let a = self.d[v * 2];
            [sx(a), sx(a >> 16), sx(self.d[v * 2 + 1])]
        } else {
            self.ir()
        }
    }
    #[inline(always)]
    fn ir(&self) -> [i64; 3] {
        [self.d[9] as i32 as i64, self.d[10] as i32 as i64, self.d[11] as i32 as i64]
    }
    #[inline(always)]
    fn trans(&self, base: usize, i: usize) -> i64 {
        (self.c[base + i] as i32 as i64) << 12
    }
    /// Produit ligne × vecteur + translation, dépassements vérifiés à chaque somme.
    #[inline(always)]
    fn dot(&mut self, i: usize, m: [i64; 3], v: [i64; 3], t: i64) -> i64 {
        let a = self.wrap44(i + 1, t + m[0] * v[0]);
        let b = self.wrap44(i + 1, a + m[1] * v[1]);
        b + m[2] * v[2]
    }
    #[inline(always)]
    fn mul_matrix(&mut self, base: usize, v: [i64; 3], t: Option<usize>, sh: u32, lm: bool) {
        for i in 0..3 {
            let m = self.row(base, i);
            let tr = match t {
                Some(b) => self.trans(b, i),
                None => 0,
            };
            let r = self.dot(i, m, v, tr);
            self.mac_ir(i + 1, r, sh, lm);
        }
    }

    #[inline(always)]
    fn rtp(&mut self, v: usize, sh: u32, lm: bool, last: bool) {
        let vec = self.vec(v);
        let mut z = 0;
        for i in 0..3 {
            let m = self.row(0, i);
            let t = self.trans(5, i);
            let r = self.dot(i, m, vec, t);
            if i < 2 {
                self.mac_ir(i + 1, r, sh, lm);
            } else {
                let m3 = self.set_mac(3, r, sh);
                z = (r >> 12) as i32;
                // Drapeau d'après la valeur décalée de 12 bits, quel que soit sf.
                if !(-0x8000..=0x7FFF).contains(&z) {
                    self.flag(1 << 22);
                }
                self.d[11] = m3.clamp(if lm { 0 } else { -0x8000 }, 0x7FFF) as u32;
            }
        }
        self.push_sz(z);
        let n = match divide(self.c[26] & 0xFFFF, self.d[19]) {
            Some(n) => n,
            None => {
                self.flag(1 << 17);
                0x1FFFF
            }
        } as i64;
        let x = n * self.d[9] as i32 as i64 + self.c[24] as i32 as i64;
        self.check_mac0(x);
        let y = n * self.d[10] as i32 as i64 + self.c[25] as i32 as i64;
        self.check_mac0(y);
        self.push_sxy((x >> 16) as i32, (y >> 16) as i32);
        if last {
            let q = n * self.c[27] as i32 as i64 + self.c[28] as i32 as i64;
            self.set_mac0(q);
            self.set_ir0((q >> 12) as i32);
        }
    }

    /// Couleur × IR, sur 12 bits de fraction (avant décalage).
    #[inline(always)]
    fn rgb_ir(&self) -> [i64; 3] {
        let c = self.d[6];
        let ir = self.ir();
        [((c & 255) as i64 * ir[0]) << 4, ((c >> 8 & 255) as i64 * ir[1]) << 4, ((c >> 16 & 255) as i64 * ir[2]) << 4]
    }
    /// Interpolation de `v` vers la couleur lointaine selon IR0.
    #[inline(always)]
    fn interpolate(&mut self, v: [i64; 3], sh: u32, lm: bool) {
        for i in 0..3 {
            let t = self.trans(21, i) - v[i];
            self.mac_ir(i + 1, t, sh, false);
        }
        let ir0 = self.d[8] as i32 as i64;
        for i in 0..3 {
            let t = self.d[9 + i] as i32 as i64 * ir0 + v[i];
            self.mac_ir(i + 1, t, sh, lm);
        }
    }
    #[inline(always)]
    fn put3(&mut self, v: [i64; 3], sh: u32, lm: bool) {
        for i in 0..3 {
            self.mac_ir(i + 1, v[i], sh, lm);
        }
    }
    #[inline(always)]
    fn light(&mut self, v: usize, sh: u32, lm: bool) {
        let vec = self.vec(v);
        self.mul_matrix(8, vec, None, sh, lm);
        let ir = self.ir();
        self.mul_matrix(16, ir, Some(13), sh, lm);
    }
    #[inline(always)]
    fn ncs(&mut self, v: usize, sh: u32, lm: bool) {
        self.light(v, sh, lm);
        self.push_rgb();
    }
    #[inline(always)]
    fn nccs(&mut self, v: usize, sh: u32, lm: bool) {
        self.light(v, sh, lm);
        let c = self.rgb_ir();
        self.put3(c, sh, lm);
        self.push_rgb();
    }
    #[inline(always)]
    fn ncds(&mut self, v: usize, sh: u32, lm: bool) {
        self.light(v, sh, lm);
        let c = self.rgb_ir();
        self.interpolate(c, sh, lm);
        self.push_rgb();
    }
    #[inline(always)]
    fn dpc(&mut self, c: u32, sh: u32, lm: bool) {
        let v = [((c & 255) as i64) << 16, ((c >> 8 & 255) as i64) << 16, ((c >> 16 & 255) as i64) << 16];
        self.interpolate(v, sh, lm);
        self.push_rgb();
    }

    #[inline(always)]
    fn mvmva(&mut self, sh: u32, lm: bool, mx: usize, v: usize, cv: usize) {
        let vec = self.vec(v);
        for i in 0..3 {
            let m = if mx < 3 {
                self.row(mx * 8, i)
            } else {
                // Matrice inexistante : valeurs lues ailleurs.
                match i {
                    0 => {
                        let r = ((self.d[6] & 0xFF) << 4) as i64;
                        [-r, r, self.d[8] as i32 as i64]
                    }
                    1 => [sx(self.c[1]); 3],
                    _ => [sx(self.c[2]); 3],
                }
            };
            match cv {
                0 | 1 => {
                    let t = self.trans(if cv == 0 { 5 } else { 13 }, i);
                    let r = self.dot(i, m, vec, t);
                    self.mac_ir(i + 1, r, sh, lm);
                }
                2 => {
                    // Défaut du matériel : la couleur lointaine et le premier produit ne comptent que
                    // pour les drapeaux.
                    let t = self.trans(21, i);
                    let a = self.wrap44(i + 1, t + m[0] * vec[0]);
                    self.set_ir(i + 1, (a >> sh) as i32, false);
                    let b = self.wrap44(i + 1, m[1] * vec[1]);
                    self.mac_ir(i + 1, b + m[2] * vec[2], sh, lm);
                }
                _ => {
                    let r = self.dot(i, m, vec, 0);
                    self.mac_ir(i + 1, r, sh, lm);
                }
            }
        }
    }

    #[inline(always)]
    fn run(&mut self, func: usize, sh: u32, lm: bool) {
        match func {
            0x01 => self.rtp(0, sh, lm, true),
            0x06 => {
                let p = |v: u32| (sx(v), sx(v >> 16));
                let ((x0, y0), (x1, y1), (x2, y2)) = (p(self.d[12]), p(self.d[13]), p(self.d[14]));
                self.set_mac0(x0 * y1 + x1 * y2 + x2 * y0 - x0 * y2 - x1 * y0 - x2 * y1);
            }
            0x0C => {
                let d = [sx(self.c[0]), sx(self.c[2]), sx(self.c[4])];
                let r = self.ir();
                self.put3([r[2] * d[1] - r[1] * d[2], r[0] * d[2] - r[2] * d[0], r[1] * d[0] - r[0] * d[1]], sh, lm);
            }
            0x10 => {
                let c = self.d[6];
                self.dpc(c, sh, lm)
            }
            0x11 => {
                let r = self.ir();
                self.interpolate([r[0] << 12, r[1] << 12, r[2] << 12], sh, lm);
                self.push_rgb();
            }
            0x13 => self.ncds(0, sh, lm),
            0x14 => {
                let ir = self.ir();
                self.mul_matrix(16, ir, Some(13), sh, lm);
                let c = self.rgb_ir();
                self.interpolate(c, sh, lm);
                self.push_rgb();
            }
            0x16 => {
                for v in 0..3 {
                    self.ncds(v, sh, lm);
                }
            }
            0x1B => self.nccs(0, sh, lm),
            0x1C => {
                let ir = self.ir();
                self.mul_matrix(16, ir, Some(13), sh, lm);
                let c = self.rgb_ir();
                self.put3(c, sh, lm);
                self.push_rgb();
            }
            0x1E => self.ncs(0, sh, lm),
            0x20 => {
                for v in 0..3 {
                    self.ncs(v, sh, lm);
                }
            }
            0x28 => {
                let r = self.ir();
                self.put3([r[0] * r[0], r[1] * r[1], r[2] * r[2]], sh, lm);
            }
            0x29 => {
                let c = self.rgb_ir();
                self.interpolate(c, sh, lm);
                self.push_rgb();
            }
            0x2A => {
                for _ in 0..3 {
                    let c = self.d[20];
                    self.dpc(c, sh, lm);
                }
            }
            0x2D => {
                let v = self.c[29] as i32 as i64 * (self.d[17] + self.d[18] + self.d[19]) as i64;
                self.set_mac0(v);
                self.set_otz((v >> 12) as i32);
            }
            0x2E => {
                let v = self.c[30] as i32 as i64 * (self.d[16] + self.d[17] + self.d[18] + self.d[19]) as i64;
                self.set_mac0(v);
                self.set_otz((v >> 12) as i32);
            }
            0x30 => {
                self.rtp(0, sh, lm, false);
                self.rtp(1, sh, lm, false);
                self.rtp(2, sh, lm, true);
            }
            0x3D => {
                let r = self.ir();
                let k = self.d[8] as i32 as i64;
                self.put3([r[0] * k, r[1] * k, r[2] * k], sh, lm);
                self.push_rgb();
            }
            0x3E => {
                let r = self.ir();
                let k = self.d[8] as i32 as i64;
                let m = |g: &Gte, i: usize| (g.d[25 + i] as i32 as i64) << sh;
                let v = [m(self, 0) + r[0] * k, m(self, 1) + r[1] * k, m(self, 2) + r[2] * k];
                self.put3(v, sh, lm);
                self.push_rgb();
            }
            0x3F => {
                for v in 0..3 {
                    self.nccs(v, sh, lm);
                }
            }
            _ => {}
        }
    }
}

unsafe extern "C" fn cmd<const N: usize>(g: *mut Gte) {
    // SAFETY : l'appelant donne l'état GTE de la machine.
    let g = unsafe { &mut *g };
    g.c[31] = 0;
    if N >= 256 {
        let sh = if N & 128 != 0 { 12 } else { 0 };
        g.mvmva(sh, N & 64 != 0, (N >> 4) & 3, (N >> 2) & 3, N & 3);
    } else {
        g.run(N >> 2, if N & 2 != 0 { 12 } else { 0 }, N & 1 != 0);
    }
    if g.c[31] & ERROR_BITS != 0 {
        g.c[31] |= 1 << 31;
    }
}

macro_rules! r16 {
    ($b:expr) => {
        [
            cmd::<{ $b }>, cmd::<{ $b + 1 }>, cmd::<{ $b + 2 }>, cmd::<{ $b + 3 }>, cmd::<{ $b + 4 }>, cmd::<{ $b + 5 }>, cmd::<{ $b + 6 }>, cmd::<{ $b + 7 }>,
            cmd::<{ $b + 8 }>, cmd::<{ $b + 9 }>, cmd::<{ $b + 10 }>, cmd::<{ $b + 11 }>, cmd::<{ $b + 12 }>, cmd::<{ $b + 13 }>, cmd::<{ $b + 14 }>, cmd::<{ $b + 15 }>,
        ]
    };
}

/// Routines des commandes, par `table_index`.
pub static TABLE: [[GteFn; 16]; 32] = [
    r16!(0), r16!(16), r16!(32), r16!(48), r16!(64), r16!(80), r16!(96), r16!(112),
    r16!(128), r16!(144), r16!(160), r16!(176), r16!(192), r16!(208), r16!(224), r16!(240),
    r16!(256), r16!(272), r16!(288), r16!(304), r16!(320), r16!(336), r16!(352), r16!(368),
    r16!(384), r16!(400), r16!(416), r16!(432), r16!(448), r16!(464), r16!(480), r16!(496),
];
