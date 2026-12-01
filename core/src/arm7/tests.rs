//! Essais différentiels : instructions et états au hasard, code traduit contre interpréteur, pour chaque famille.
use super::decode::*;
use super::engine::{diff, Engine};
use super::*;

pub const BASE: u32 = 0x8000_0000;
pub const SIZE: u32 = 0x10_0000;

pub struct Ram(pub Vec<u8>);
impl Ram {
    pub fn new(size: u32) -> Ram {
        Ram(vec![0; size as usize + SLACK])
    }
    pub fn mem(&mut self) -> Mem {
        Mem { ram: self.0.as_mut_ptr(), base: BASE, size: (self.0.len() - SLACK) as u32 }
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
    pub fn u32(&mut self) -> u32 {
        self.u64() as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        (self.u64() % n as u64) as u32
    }
    pub fn int(&mut self) -> u32 {
        const K: [u32; 14] = [0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x8000_7FFF, 0x7FFF_8000];
        match self.below(4) {
            0 => K[self.below(14) as usize],
            1 => self.below(70),
            _ => self.u32(),
        }
    }
    pub fn f32(&mut self) -> u32 {
        const K: [u32; 20] = [
            0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, 0x8080_0000, 0x0080_0001, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC1_2345, 0x7F81_2345, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF, 0x4F00_0000,
            0xCF00_0000, 0x3F00_0000, 0x3FFF_FFFF,
        ];
        match self.below(4) {
            0 => K[self.below(20) as usize],
            1 => (self.u32() & 0x807F_FFFF) | (0x60 + self.below(0x40)) << 23,
            2 => (self.u32() & 0x807F_FFFF) | (0x3C + self.below(8)) << 23,
            _ => self.u32(),
        }
    }
    pub fn f64(&mut self) -> u64 {
        const K: [u64; 12] = [0, 1 << 63, 1, 0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000, 0x7FF8_0000_0000_0000, 0x7FF0_0000_0000_1234, 0x3FF0_0000_0000_0000, 0x41E0_0000_0000_0000, 0x7FEF_FFFF_FFFF_FFFF];
        match self.below(4) {
            0 => K[self.below(12) as usize],
            1 => (self.u64() & 0x800F_FFFF_FFFF_FFFF) | (0x3E0 + self.below(0x40) as u64) << 52,
            2 => (self.f32() as u64) << 32 | self.f32() as u64,
            _ => self.u64(),
        }
    }
    pub fn d(&mut self) -> u64 {
        match self.below(5) {
            0 => self.f64(),
            1 | 2 => self.f32() as u64 | (self.f32() as u64) << 32,
            3 => self.int() as u64 | (self.int() as u64) << 32,
            _ => self.u64(),
        }
    }
    pub fn regs(&mut self) -> Regs {
        let mut s = Regs::new();
        for i in 0..15 {
            s.r[i] = if self.below(2) == 0 { self.int() } else { BASE + 0x8000 + (self.below(0x8000) & !3) };
        }
        for i in 0..32 {
            s.d[i] = self.d();
        }
        let f = self.u32();
        s.set_nzcv(f);
        s.q = f & 1;
        s.ge = f >> 8 & 15;
        s.fnzcv = self.u32() & 0xF000_0000;
        s.qc = f >> 2 & 1;
        s.tls_ro = self.u32();
        s.tls_rw = self.u32();
        if self.below(4) == 0 {
            s.fpscr = self.u32() & (3 << 22 | vfp::FZ | vfp::DN | vfp::AHP);
        }
        s
    }
}

pub struct Pair {
    pub a: Engine,
    pub b: Engine,
    ra: Ram,
    rb: Ram,
}
impl Pair {
    pub fn new() -> Pair {
        let (mut ra, mut rb) = (Ram::new(SIZE), Ram::new(SIZE));
        let a = Engine::new(ra.mem(), None).unwrap();
        let mut b = Engine::new(rb.mem(), None).unwrap();
        b.interp = true;
        Pair { a, b, ra, rb }
    }
    /// Exécute `code` (demi-mots) par les deux ; None si une faute mémoire a eu lieu.
    pub fn run(&mut self, at: u32, code: &[u16], s: &Regs, rng: &mut Rng) -> Option<Option<String>> {
        let fill = rng.u64();
        let mut r2 = Rng(fill);
        for i in 0..0x9000 / 8 {
            let v = r2.u64().to_le_bytes();
            let o = 0x8000 + 8 * i;
            self.ra.0[o..o + 8].copy_from_slice(&v);
            self.rb.0[o..o + 8].copy_from_slice(&v);
        }
        for e in [&mut self.a, &mut self.b] {
            for (i, h) in code.iter().enumerate() {
                e.cpu.mem.w16((at & !1) + 2 * i as u32, *h);
            }
            e.cpu.s = s.clone();
            e.cpu.s.r[15] = at;
            e.cpu.left = 2000;
            e.cpu.event = 0;
            e.cpu.faulted = 0;
            e.cpu.code = 0;
            e.cpu.ex_on = 0;
        }
        self.a.invalidate();
        self.a.run().unwrap();
        self.b.run().unwrap();
        if self.a.cpu.event == EV_FAULT || self.b.cpu.event == EV_FAULT {
            return if self.a.cpu.event == self.b.cpu.event { None } else { Some(Some("faute d'un seul côté".into())) };
        }
        if (self.a.cpu.event, self.a.cpu.code) != (self.b.cpu.event, self.b.cpu.code) {
            return Some(Some(format!("événement {} {:x} / {} {:x}", self.a.cpu.event, self.a.cpu.code, self.b.cpu.event, self.b.cpu.code)));
        }
        if let Some(d) = diff(&self.a.cpu.s, &self.b.cpu.s) {
            return Some(Some(d));
        }
        if self.ra.0[0x8000..0x11000] != self.rb.0[0x8000..0x11000] {
            let k = (0x8000..0x11000).find(|&i| self.ra.0[i] != self.rb.0[i]).unwrap();
            return Some(Some(format!("mémoire {:x} : {:02x} au lieu de {:02x}", k, self.ra.0[k], self.rb.0[k])));
        }
        Some(None)
    }
}

/// Nom d'une instruction pour le compte de ce qui a été essayé.
pub fn name(op: &Op) -> String {
    let s = format!("{op:?}");
    let pick = |k: &str| s.split(k).nth(1).map(|x| x.split([',', ' ', '}']).next().unwrap_or("").to_string()).unwrap_or_default();
    let head = s.split([' ', '(', '{']).next().unwrap().to_string();
    match op {
        Op::Dp { s, .. } => format!("Dp.{}{}", pick("op: "), if *s { "s" } else { "" }),
        Op::Media { op: M::Par, imm, .. } => format!("Par.{}.{}", imm >> 3, imm & 7),
        Op::Media { .. } => format!("Media.{}", pick("op: ")),
        Op::Vfp { dbl, .. } => format!("Vfp.{}.{}", pick("op: "), if *dbl { 64 } else { 32 }),
        Op::Neon(n) => format!("Neon.{:?}.{}{}{}", n.op, 8 << n.size, if n.q { "q" } else { "" }, if n.scalar { "s" } else { "" }),
        Op::NeonLd(n) => format!("{}{}.{}", if n.load { "Vld" } else { "Vst" }, n.n, n.kind),
        Op::Mem { sz, load, .. } => format!("{}.{sz:?}", if *load { "Ldr" } else { "Str" }),
        _ => head,
    }
}

/// Prépare les registres d'adresse des accès pour qu'ils tombent en mémoire.
fn aim(op: &Op, s: &mut Regs, rng: &mut Rng) {
    let mut p = |s: &mut Regs, i: u8| {
        if i < 15 {
            s.r[i as usize] = BASE + 0xA000 + rng.below(0x4000)
        }
    };
    match *op {
        Op::Mem { rn, off, .. } => {
            if let Off::Reg(m, _, _, _) = off {
                if m < 15 && m != rn {
                    s.r[m as usize] = s.r[m as usize] & 0x3F;
                }
            }
            p(s, rn);
        }
        Op::Ldm { rn, .. } | Op::Ldrex { rn, .. } | Op::Strex { rn, .. } | Op::Swp { rn, .. } | Op::Vldr { rn, .. } | Op::Vldm { rn, .. } => p(s, rn),
        Op::NeonLd(n) => p(s, n.rn),
        _ => {}
    }
}

/// Formes déclarées non prévisibles par l'architecture : PC comme registre de données, destinations confondues,
/// retour d'adresse dans un registre transféré.
pub fn unpredictable(op: &Op) -> bool {
    let pc = |l: &[u8]| l.contains(&15);
    match *op {
        Op::Dp { rd, rn, sh, .. } => matches!(sh, Sh::RegReg(m, _, r) if pc(&[m, r, rd, rn])),
        Op::Movt { rd, .. } | Op::Mrs { rd } | Op::MrcTls { rd, .. } | Op::McrTls { rd } => pc(&[rd]),
        Op::Mul { rd, rn, rm, .. } => pc(&[rd, rn, rm]),
        Op::Mla { rd, rn, rm, ra, .. } | Op::SmlaXy { rd, rn, rm, ra, .. } | Op::SmlaW { rd, rn, rm, ra, .. } | Op::Smlad { rd, rn, rm, ra, .. } | Op::Smmla { rd, rn, rm, ra, .. } | Op::Usada8 { rd, rn, rm, ra } => pc(&[rd, rn, rm, ra]),
        Op::Mull { lo, hi, rn, rm, .. } | Op::SmlalXy { lo, hi, rn, rm, .. } | Op::Smlald { lo, hi, rn, rm, .. } => lo == hi || pc(&[lo, hi, rn, rm]),
        Op::Media { rd, rn, rm, .. } => pc(&[rd, rn, rm]),
        Op::Ext { rd, rm, .. } => pc(&[rd, rm]),
        Op::Bf { rd, rn, lsb, w } => pc(&[rd, rn]) || lsb + w > 32,
        Op::Bfx { rd, rn, lsb, w, .. } => pc(&[rd, rn]) || lsb + w > 32,
        Op::Mem { rt, rt2, rn, sz, off, wb, load, .. } => {
            let m = if let Off::Reg(m, ..) = off { m } else { 0 };
            (!load && rn == 15) || (wb && (rn == 15 || rn == rt || (sz == Sz::D && rn == rt2))) || m == 15 || (rt == 15 && (load || sz != Sz::W)) || (sz == Sz::D && (pc(&[rt, rt2]) || rt == rt2)) || (wb && matches!(off, Off::Reg(m, ..) if m == rn))
        }
        Op::Ldm { rn, list, wb, load, .. } => rn == 15 || list == 0 || (wb && list >> rn & 1 != 0 && (load || list.trailing_zeros() != rn as u32)) || (!load && list & 0x8000 != 0),
        Op::Ldrex { rt, rt2, rn, sz, .. } => pc(&[rt, rn]) || (sz == Sz::D && (rt2 == 15 || rt == rt2)),
        Op::Strex { rd, rt, rt2, rn, sz, .. } => pc(&[rd, rt, rn]) || rd == rn || rd == rt || (sz == Sz::D && (rd == rt2 || rt2 == 15)),
        Op::Swp { rt, rm, rn, .. } => pc(&[rt, rm, rn]) || rn == rt || rn == rm,
        Op::Msr { mask, sh } => mask == 0 || matches!(sh, Sh::Reg(15, ..)),
        Op::VmovS { rt, .. } | Op::VmovLane { rt, .. } | Op::VdupR { rt, .. } | Op::Vmsr { rt, .. } => rt == 15,
        Op::Vmrs { rt, reg } => rt == 15 && reg != 1,
        Op::Vmov2 { rt, rt2, m, dbl, to_core } => pc(&[rt, rt2]) || (to_core && rt == rt2) || (!dbl && m == 31),
        // Rangement relatif à PC : il écrirait sur le code de l essai.
        Op::Vldr { load, rn, .. } => !load && rn == 15,
        Op::Vldm { rn, wb, load, .. } => rn == 15 && (wb || !load),
        Op::Neon(n) => matches!(n.op, N::Swp | N::Trn | N::Uzp | N::Zip) && n.d == n.m,
        Op::NeonLd(n) => n.rn == 15 || n.rm == n.rn,
        _ => false,
    }
}

fn bad(i: &Inst) -> bool {
    ends(&i.op) || matches!(i.op, Op::It(_))
}

/// Une famille : `gen` rend un mot au hasard ; suites de 1 à `max` instructions.
fn family(title: &str, thumb: bool, n: u32, max: u32, seed: u64, gen: &dyn Fn(&mut Rng) -> u32) {
    let mut p = Pair::new();
    let mut rng = Rng(seed);
    let mut seen: std::collections::BTreeMap<String, u32> = Default::default();
    let (mut done, mut faults, mut tries) = (0, 0, 0u64);
    let mut errors = Vec::new();
    while done < n {
        let mut s = rng.regs();
        let len = 1 + rng.below(max);
        let mut code: Vec<u16> = Vec::new();
        let at = BASE + 0x1000 + (rng.below(0x100) << 2) | thumb as u32;
        let mut names = Vec::new();
        let mut it = 0u32;
        if thumb && rng.below(3) == 0 {
            // Bloc IT de longueur et conditions au hasard.
            let v = rng.below(14) << 4 | 1 + rng.below(15);
            code.push(0xBF00 | v as u16);
            it = v;
        }
        while names.len() < len as usize || it & 15 != 0 {
            tries += 1;
            assert!(tries < 200_000_000, "{title} : rien à essayer");
            let w = gen(&mut rng);
            let (h, l) = if thumb { ((w >> 16) as u16, w as u16) } else { (w as u16, (w >> 16) as u16) };
            let pc = at + 2 * code.len() as u32;
            let i = decode(pc, it, &|a| if a == pc & !1 { h } else { l });
            if bad(&i) || unpredictable(&i.op) {
                continue;
            }
            aim(&i.op, &mut s, &mut rng);
            names.push(name(&i.op));
            code.push(h);
            if i.len == 4 {
                code.push(l);
            }
            it = it_next(&i.op, it);
        }
        if thumb {
            code.extend([0xDF05, 0xDF06]);
        } else {
            code.extend([0x0005, 0xEF00]);
        }
        match p.run(at, &code, &s, &mut rng) {
            None => faults += 1,
            Some(r) => {
                done += 1;
                for k in &names {
                    *seen.entry(k.clone()).or_default() += 1;
                }
                if let Some(d) = r {
                    errors.push(format!("{d} : {names:?} {code:04x?} fpscr {:08x}", s.fpscr));
                    if errors.len() > 8 {
                        break;
                    }
                }
            }
        }
    }
    println!("{title} : {done} suites, {faults} fautes, {} formes", seen.len());
    if std::env::var("ARM7_LIST").is_ok() {
        println!("  {seen:?}");
    }
    assert!(errors.is_empty(), "{title} :\n{}", errors.join("\n"));
}

const N: u32 = 4000;
fn cond(r: &mut Rng) -> u32 {
    if r.below(3) == 0 { r.below(15) << 28 } else { 14 << 28 }
}

#[test]
fn a32_calcul() {
    family("A32 calcul", false, 4 * N, 10, 1, &|r| {
        let w = cond(r) | r.u32() & 0x03FF_FFFF;
        // Sans les accès à la mémoire, qui pourraient toucher le code de l essai.
        if w & 0x0200_0090 == 0x90 { w & !0x80 } else { w }
    });
}
#[test]
fn a32_multiplications() {
    family("A32 multiplications", false, N, 8, 2, &|r| cond(r) | r.u32() & 0x01FF_FF0F | 0x90);
    family("A32 demi-mots", false, N, 8, 3, &|r| cond(r) | 0x0100_0080 | r.u32() & 0x0060_0F6F | r.u32() & 0x000F_F000);
}
#[test]
fn a32_media() {
    family("A32 média", false, 2 * N, 8, 4, &|r| cond(r) | 0x0600_0010 | r.u32() & 0x01FF_FFEF);
}
#[test]
fn a32_memoire() {
    family("A32 mots et octets", false, N, 1, 5, &|r| cond(r) | 0x0400_0000 | r.u32() & 0x03FF_FFFF);
    family("A32 demi-mots et doubles", false, N, 1, 6, &|r| cond(r) | 0x90 | r.u32() & 0x01FF_FF6F);
    family("A32 multiples", false, N, 1, 7, &|r| cond(r) | 0x0800_0000 | r.u32() & 0x01FF_FFFF);
}
#[test]
fn a32_exclusifs() {
    family("A32 exclusifs", false, N / 2, 4, 8, &|r| 0xE180_0F90 | r.u32() & 0x0071_F00F | 0x0003_0000);
}
#[test]
fn vfp_calcul() {
    family("VFP", false, 3 * N, 6, 9, &|r| cond(r) | 0x0E00_0A00 | r.u32() & 0x00FF_F1EF);
}
#[test]
fn vfp_transferts() {
    family("VFP transferts", false, N, 6, 10, &|r| cond(r) | 0x0E00_0A10 | r.u32() & 0x00FF_F1EF);
    family("VFP deux registres", false, N / 2, 6, 11, &|r| cond(r) | 0x0C40_0A10 | r.u32() & 0x001F_F12F);
    family("VFP mémoire", false, N, 1, 12, &|r| cond(r) | 0x0C00_0A00 | r.u32() & 0x01FF_F1FF);
}
#[test]
fn neon_calcul() {
    family("NEON trois registres", false, 4 * N, 4, 13, &|r| 0xF200_0000 | r.u32() & 0x017F_FFFF);
    family("NEON décalages et immédiats", false, 3 * N, 4, 14, &|r| 0xF280_0010 | r.u32() & 0x017F_FFEF);
    family("NEON longues, voies", false, 3 * N, 4, 15, &|r| 0xF280_0000 | r.u32() & 0x017F_FFEF);
    family("NEON deux registres, tables", false, 3 * N, 4, 16, &|r| 0xF3B0_0000 | r.u32() & 0x004F_FFEF);
}
#[test]
fn neon_memoire() {
    family("NEON mémoire", false, 2 * N, 1, 17, &|r| 0xF400_0000 | r.u32() & 0x00EF_FFFF);
}
#[test]
fn neon_vfp_melanges() {
    family("NEON et VFP mêlés", false, N, 16, 18, &|r| match r.below(4) {
        0 => 0xF200_0000 | r.u32() & 0x01FF_FFFF,
        1 => 0xEE00_0A00 | r.u32() & 0x00FF_F1EF,
        2 => 0xEE00_0A10 | r.u32() & 0x00FF_F1EF,
        _ => cond(r) | r.u32() & 0x03FF_FFFF,
    });
}
#[test]
fn t16() {
    family("T16 calcul", true, 2 * N, 10, 19, &|r| (r.u32() & 0x47FF) << 16);
    family("T16 mémoire", true, N, 1, 20, &|r| (0x4800 + r.below(0x8000)) << 16);
    family("T16 divers", true, N, 4, 21, &|r| (0xB000 | r.u32() & 0xFFF) << 16);
}
#[test]
fn t32_calcul() {
    family("T32 registres décalés", true, N, 8, 22, &|r| 0xEA00_0000 | r.u32() & 0x01FF_FFFF);
    family("T32 immédiats", true, N, 8, 23, &|r| 0xF000_0000 | r.u32() & 0x07FF_7FFF);
    family("T32 registres et multiplications", true, 2 * N, 8, 24, &|r| 0xFA00_0000 | r.u32() & 0x01FF_FFFF);
}
#[test]
fn t32_memoire() {
    family("T32 mémoire", true, 2 * N, 1, 25, &|r| 0xF800_0000 | r.u32() & 0x01FF_FFFF);
    family("T32 multiples et doubles", true, N, 1, 26, &|r| 0xE800_0000 | r.u32() & 0x01FF_FFFF);
}
#[test]
fn t32_neon_vfp() {
    family("T32 NEON", true, 2 * N, 4, 27, &|r| 0xEF00_0000 | r.u32() & 0x10FF_FFFF);
    family("T32 VFP", true, N, 6, 28, &|r| 0xEE00_0A00 | r.u32() & 0x00FF_F1FF);
}

/// Sauts : un bloc, en mode vérification (PC et lien comparés par le moteur).
#[test]
fn sauts() {
    let mut ram = Ram::new(SIZE);
    let mut e = Engine::new(ram.mem(), None).unwrap();
    e.set_verify(true);
    let mut rng = Rng(30);
    let mut seen: std::collections::BTreeMap<String, u32> = Default::default();
    for k in 0..6 * N {
        let thumb = k & 1 != 0;
        let w = match (thumb, rng.below(6)) {
            (false, 0) => cond(&mut rng) | 0x0A00_0000 | rng.u32() & 0x01FF_FFFF,
            (false, 1) => 0xFA00_0000 | rng.u32() & 0x01FF_FFFF,
            (false, 2) => cond(&mut rng) | 0x012F_FF10 | rng.u32() & 0x2F,
            (false, 3) => cond(&mut rng) | 0x0000_F000 | rng.u32() & 0x03EF_0FFF,
            (false, 4) => cond(&mut rng) | 0x0410_F000 | rng.u32() & 0x03EF_0FEF,
            (false, _) => cond(&mut rng) | 0x0810_8000 | rng.u32() & 0x01AF_7FFF,
            (true, 0) => 0xF000_8000 | rng.u32() & 0x07FF_7FFF,
            (true, 1) => (0xD000 | rng.u32() & 0x0FFF) << 16,
            (true, 2) => (0x4700 | rng.u32() & 0xF8) << 16,
            (true, 3) => (0xB100 | rng.u32() & 0x0AFF) << 16,
            (true, 4) => 0xE8D0_F000 | rng.u32() & 0x000F_001F,
            (true, _) => (0xE000 | rng.u32() & 0x7FF) << 16,
        };
        let (h, l) = if thumb { ((w >> 16) as u16, w as u16) } else { (w as u16, (w >> 16) as u16) };
        let at = BASE + 0x8_0000 | thumb as u32;
        let it = if thumb && rng.below(4) == 0 { rng.below(14) << 4 | 8 } else { 0 };
        let i = decode(at, it, &|a| if a == at & !1 { h } else { l });
        if !ends(&i.op) || (it != 0 && matches!(i.op, Op::B { .. }) && i.cond as u32 != it >> 4) {
            continue;
        }
        let mut s = rng.regs();
        aim(&i.op, &mut s, &mut rng);
        if let Op::Tb { rn, rm, .. } = i.op {
            if rn < 15 {
                s.r[rn as usize] = BASE + 0xA000;
            }
            if rm < 15 {
                s.r[rm as usize] = rng.below(64);
            }
        }
        for j in 0..0x1000 {
            e.cpu.mem.w32(BASE + 0xA000 + 4 * j, rng.0 as u32 ^ j.wrapping_mul(0x9E37_79B9));
        }
        e.cpu.mem.w16(at & !1, h);
        e.cpu.mem.w16((at & !1) + 2, l);
        e.invalidate();
        e.cpu.s = s;
        e.cpu.s.r[15] = at;
        e.cpu.s.it = it;
        e.cpu.left = 1;
        e.cpu.event = 0;
        e.cpu.faulted = 0;
        e.run().unwrap();
        *seen.entry(name(&i.op)).or_default() += 1;
    }
    println!("sauts : {} blocs, {} formes {seen:?}", e.checked, seen.len());
    assert!(e.mismatches == 0, "{}", e.report.join("\n"));
}

/// Boucles : la même fonction, régions en chaîne, contre l'interpréteur.
#[test]
fn boucles() {
    let mut p = Pair::new();
    let mut rng = Rng(31);
    for _ in 0..600 {
        // mov r12,#n ; corps au hasard ; subs r12,r12,#1 ; bne corps ; svc
        let at = BASE + 0x2000;
        let n = 1 + rng.below(6);
        let mut w = vec![0xE3A0_C000 | n];
        let body = w.len();
        let mut s = rng.regs();
        let len = 2 + rng.below(8);
        while w.len() < body + len as usize {
            let x = match rng.below(4) {
                0 => 0xF200_0000 | rng.u32() & 0x01FF_FFFF,
                1 => 0xEE00_0A00 | rng.u32() & 0x00FF_F1EF,
                _ => cond(&mut rng) | rng.u32() & 0x03FF_FFFF,
            };
            let i = decode_arm(at, x);
            let core12 = matches!(i.op, Op::Dp { rd: 12 | 15, .. } | Op::Movt { rd: 12, .. } | Op::Msr { .. } | Op::Media { rd: 12, .. } | Op::Mul { rd: 12, .. } | Op::Mla { rd: 12, .. } | Op::Mull { .. } | Op::SmlaXy { rd: 12, .. } | Op::SmlaW { rd: 12, .. } | Op::SmlalXy { .. } | Op::Mrs { rd: 12 });
            if bad(&i) || unpredictable(&i.op) || core12 || matches!(i.op, Op::Mem { .. } | Op::Ldrex { .. } | Op::Strex { .. } | Op::Swp { .. } | Op::Ldm { .. } | Op::Vmsr { .. }) {
                continue;
            }
            w.push(x);
        }
        w.push(0xE25C_C001);
        let back = (body as i32 - (w.len() as i32 + 2)) as u32 & 0xFF_FFFF;
        w.push(0x1A00_0000 | back);
        w.push(0xEF00_0005);
        let code: Vec<u16> = w.iter().flat_map(|x| [*x as u16, (*x >> 16) as u16]).collect();
        s.r[12] = 0;
        let r = p.run(at, &code, &s, &mut rng);
        assert_eq!(r, Some(None), "{w:08x?}");
    }
}

/// Faute : hors de la mémoire, l'exécution s'arrête avec l'adresse.
#[test]
fn fautes() {
    let mut p = Pair::new();
    let mut rng = Rng(32);
    let mut s = rng.regs();
    s.r[1] = 0x1234;
    p.run(BASE + 0x2000, &[0x0000, 0xE591, 0x0005, 0xEF00], &s, &mut rng);
    assert_eq!((p.a.cpu.event, p.a.cpu.code), (EV_FAULT, 0x1234));
    s.r[1] = BASE + SIZE - 2;
    p.run(BASE + 0x2000, &[0x0000, 0xE591, 0x0005, 0xEF00], &s, &mut rng);
    assert_eq!((p.a.cpu.event, p.a.cpu.code), (EV_FAULT, BASE + SIZE - 2));
}

/// Arithmétique VFP contre celle de l'appareil (IEEE 754), dans le mode ordinaire.
#[test]
fn vfp_ieee() {
    let mut rng = Rng(33);
    for _ in 0..400_000 {
        let (a, b) = (rng.f32(), rng.f32());
        let (x, y) = (f32::from_bits(a), f32::from_bits(b));
        let same = |r: u64, h: f32| if h.is_nan() { vfp::F32.is_nan(r) } else { r as u32 == h.to_bits() };
        let (wa, wb) = (a as u64, b as u64);
        assert!(same(vfp::add(vfp::F32, wa, wb, 0), x + y), "{a:x}+{b:x}");
        assert!(same(vfp::sub(vfp::F32, wa, wb, 0), x - y), "{a:x}-{b:x}");
        assert!(same(vfp::mul(vfp::F32, wa, wb, 0), x * y), "{a:x}*{b:x}");
        assert!(same(vfp::div(vfp::F32, wa, wb, 0), x / y), "{a:x}/{b:x}");
        assert!(same(vfp::sqrt(vfp::F32, wa, 0), x.sqrt()), "sqrt {a:x}");
        let (da, db) = (rng.f64(), rng.f64());
        let (u, v) = (f64::from_bits(da), f64::from_bits(db));
        let same = |r: u64, h: f64| if h.is_nan() { vfp::F64.is_nan(r) } else { r == h.to_bits() };
        assert!(same(vfp::add(vfp::F64, da, db, 0), u + v));
        assert!(same(vfp::sub(vfp::F64, da, db, 0), u - v));
        assert!(same(vfp::mul(vfp::F64, da, db, 0), u * v));
        assert!(same(vfp::div(vfp::F64, da, db, 0), u / v));
        assert!(same(vfp::sqrt(vfp::F64, da, 0), u.sqrt()));
        let c = vfp::convert(vfp::F64, vfp::F32, da, 0);
        let h = u as f32;
        assert!(if h.is_nan() { vfp::F32.is_nan(c) } else { c as u32 == h.to_bits() }, "{da:x}");
        assert!(same(vfp::convert(vfp::F32, vfp::F64, wa, 0), x as f64));
        for (sg, m) in [(true, u as i32 as u32), (false, u as u32)] {
            assert_eq!(vfp::to_int(vfp::F64, da, 0, 32, sg, 3, 0) as u32, m);
        }
        assert_eq!(vfp::to_int(vfp::F32, wa, 0, 32, true, 3, 0) as u32, x as i32 as u32);
        assert_eq!(vfp::from_int(vfp::F32, a as i32 as i64, 0, 0) as u32, (a as i32 as f32).to_bits());
        assert_eq!(vfp::from_int(vfp::F32, a as i64, 0, 0) as u32, (a as f32).to_bits());
        let k = vfp::cmp(vfp::F32, wa, wb, 0);
        assert_eq!(k, if x < y { 8 } else if x == y { 6 } else if x > y { 2 } else { 3 });
    }
}
/// Arrondis dirigés et mise à zéro, contre le processeur de l'appareil (x86-64 : MXCSR).
#[cfg(target_arch = "x86_64")]
#[test]
#[allow(deprecated)]
fn vfp_arrondis() {
    use std::arch::x86_64::*;
    let mut rng = Rng(34);
    // RMode de l'ARM : 1 vers +inf, 2 vers -inf, 3 vers zéro ; MXCSR : 1 bas, 2 haut, 3 zéro.
    for (rm, mx) in [(1u32, 2u32), (2, 1), (3, 3)] {
        for _ in 0..100_000 {
            let (a, b) = (rng.f32(), rng.f32());
            let h = |op: u32| unsafe {
                let old = _mm_getcsr();
                _mm_setcsr(old & !0x6000 | mx << 13);
                let (x, y) = (_mm_set_ss(f32::from_bits(std::hint::black_box(a))), _mm_set_ss(f32::from_bits(std::hint::black_box(b))));
                let r = std::hint::black_box(match op {
                    0 => _mm_add_ss(x, y),
                    1 => _mm_mul_ss(x, y),
                    2 => _mm_div_ss(x, y),
                    _ => _mm_sqrt_ss(x),
                });
                _mm_setcsr(old);
                _mm_cvtss_f32(r)
            };
            let fp = rm << 22;
            let r = [vfp::add(vfp::F32, a as u64, b as u64, fp), vfp::mul(vfp::F32, a as u64, b as u64, fp), vfp::div(vfp::F32, a as u64, b as u64, fp), vfp::sqrt(vfp::F32, a as u64, fp)];
            for (k, r) in r.iter().enumerate() {
                let w = h(k as u32);
                assert!(if w.is_nan() { vfp::F32.is_nan(*r) } else { w.to_bits() == *r as u32 }, "mode {rm} op {k} {a:08x} {b:08x} : {r:08x} au lieu de {:08x}", w.to_bits());
            }
        }
    }
}

/// NEON : produits autour du plus petit normalisé (minuscules avant arrondi, normalisés après).
#[test]
fn neon_bord_des_denormalises() {
    let mut p = Pair::new();
    let mut rng = Rng(35);
    let mut edge = 0;
    for _ in 0..6000 {
        let mut s = rng.regs();
        for l in 0..4 {
            // b proche de 2^-126 / a : le produit tombe à un ulp près du plus petit normalisé.
            let a = (rng.u32() & 0x7F_FFFF) | (0x20 + rng.below(0x40)) << 23;
            let b = (f32::from_bits(0x0080_0000) as f64 / f32::from_bits(a) as f64) as f32;
            let b = (b.to_bits() as i64 + rng.below(5) as i64 - 2) as u32;
            let x = f32::from_bits(a) as f64 * f32::from_bits(b) as f64;
            edge += (x < f32::MIN_POSITIVE as f64 && x as f32 == f32::MIN_POSITIVE) as u32;
            s.set_s(l, a);
            s.set_s(4 + l, b ^ (rng.u32() & 0x8000_0000));
        }
        // vmul.f32 q8,q0,q1 ; vmla.f32 q9,q0,q1 ; vmls.f32 q10,q0,q1 ; vrecps.f32 q11,q0,q1 ; vrsqrts.f32 q12,q0,q1 ; svc
        let w = [0xF340_0D52u32, 0xF240_2D52, 0xF260_4D52, 0xF240_6F52, 0xF260_8F52, 0xEF00_0005];
        let code: Vec<u16> = w.iter().flat_map(|x| [*x as u16, (*x >> 16) as u16]).collect();
        assert_eq!(p.run(BASE + 0x2000, &code, &s, &mut rng), Some(None));
    }
    println!("produits juste sous le plus petit normalisé : {edge}");
    assert!(edge > 100);
}
