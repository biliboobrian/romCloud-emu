//! Essais : vecteurs publics (dingusppc, variable PPC_TESTS), FPU de l'appareil, code traduit contre interpréteur.
use super::engine::Engine;
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn n64(&mut self) -> u64 {
        (self.next() as u64) << 32 | self.next() as u64
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn pick(&mut self, l: &[u32]) -> u32 {
        l[self.below(l.len() as u32) as usize]
    }
    fn gpr(&mut self) -> u32 {
        match self.below(6) {
            0 => self.pick(&[0, 1, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 31, 32, 63, 0xFFFF_FFE0]),
            1 => self.below(64),
            2 => (self.below(200) as i32 - 100) as u32,
            _ => self.next(),
        }
    }
    /// Double : souvent une simple, parfois une valeur spéciale.
    fn fpr(&mut self) -> u64 {
        match self.below(16) {
            0 => [0, 1 << 63, 0x7FF0 << 48, 0xFFF0 << 48, 0x7FF8 << 48, 0x7FF4_1234_5678_9ABC, 0xFFF8_0000_2000_0001, 1, 0x000F_FFFF_FFFF_FFFF, 0x8000_0000_0000_0001][self.below(10) as usize],
            1 => self.n64(),
            2 => fpu::to_double(self.next()),
            3 => fpu::to_double(self.next() & 0x807F_FFFF),
            4 => [0x3810_0000_0000_0000, 0x380F_FFFF_E000_0000, 0x3690_0000_0000_0000, 0x47EF_FFFF_E000_0000, 0x47EF_FFFF_F000_0000, 0x0010_0000_0000_0000, 0x7FEF_FFFF_FFFF_FFFF, 0x41DF_FFFF_FFC0_0000, 0xC1E0_0000_0000_0000, 0x3FE0_0000_0000_0000][self.below(10) as usize],
            5 | 6 => ((self.next() as i32) as f64 / 256.0).to_bits(),
            7 => fpu::to_double(self.below(0x0200_0000) | self.next() & 0x8000_0000),
            _ => (((self.below(40000) as f32) - 20000.0) / 64.0 * (1.0 + self.below(1000) as f32 / 7919.0)) .to_bits() as u64,
        }
        .pipe(|v| if v < 1 << 32 && v > 0x1000 { fpu::to_double(v as u32) } else { v })
    }
}
trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}
impl Pipe for u64 {}

fn machine(ram: &mut Vec<u8>) -> Engine {
    machine_cfg(ram, Config::GEKKO)
}
fn machine_cfg(ram: &mut Vec<u8>, cfg: Config) -> Engine {
    let area = Area { pa: 0, len: ram.len() as u32 - 64, ptr: ram.as_mut_ptr() };
    let mut c = Cpu::new(cfg, vec![area], Bus::default());
    c.sprs[SPR_HID2] = HID2_LSQE | HID2_PSE;
    c.s.msr = MSR_FP;
    c.rebuild(true);
    // Chaque vecteur d'exception boucle sur lui-même.
    for v in 1..16 {
        c.store(v * 0x100, 4, B_SELF as u64).unwrap();
    }
    Engine::new(c, None).unwrap()
}
const B_SELF: u32 = 0x4800_0000;

fn run_jit(e: &mut Engine, base: u32, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        e.cpu.store(base + 4 * i as u32, 4, *w as u64).unwrap();
    }
    e.cpu.code.clear();
    e.cpu.mode_changed();
    e.cpu.s.pc = base;
    let t = e.cpu.now();
    e.run(t + 4 * words.len() as u64 + 100).unwrap();
}

fn vectors(name: &str) -> Option<String> {
    let dir = std::env::var("PPC_TESTS").ok()?;
    Some(std::fs::read_to_string(std::path::Path::new(&dir).join(name)).expect("vecteurs"))
}

/// Masques de rlwinm d'après le manuel (une borne, masque replié, masque plein).
#[test]
fn masques() {
    let mut ram = vec![0u8; 0x20_0000 + 64];
    let mut e = machine(&mut ram);
    for (mb, me, want) in [(5u32, 5u32, 0x0400_0000u32), (0, 0, 0x8000_0000), (31, 31, 1), (0, 31, !0), (6, 5, !0), (30, 1, 0xC000_0003), (8, 15, 0x00FF_0000), (16, 31, 0xFFFF), (31, 0, 0x8000_0001)] {
        assert_eq!(interp::mask(mb, me), want, "{mb} {me}");
        e.cpu.s.r[3] = !0;
        run_jit(&mut e, 0x1000, &[21 << 26 | 3 << 21 | 4 << 16 | mb << 6 | me << 1, B_SELF]);
        assert_eq!(e.cpu.s.r[4], want, "traduit {mb} {me}");
    }
}

#[test]
fn vecteurs_dingusppc() {
    let Some(ints) = vectors("ppcinttests.csv") else {
        eprintln!("PPC_TESTS absent : vecteurs publics non essayés");
        return;
    };
    let floats = vectors("ppcfloattests.csv").unwrap();
    let mut ram = vec![0u8; 0x20_0000 + 64];
    let mut e = machine(&mut ram);
    let (mut n, mut bad) = (0, Vec::new());
    for jit in [false, true] {
        for (float, line) in ints.lines().map(|l| (false, l)).chain(floats.lines().map(|l| (true, l))) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.trim().split(',').collect();
            let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
            let get = |k: &str| f.iter().find_map(|x| x.strip_prefix(k).and_then(|r| r.strip_prefix('=')));
            let op = hex(f[1]) as u32;
            let num = |k: &str| -> u64 {
                match get(k) {
                    None => 0,
                    Some("snan") => 0x7FF4_0000_0000_0000,
                    Some("qnan") => 0x7FF8_0000_0000_0000,
                    Some("FLT_MAX") => (f32::MAX as f64).to_bits(),
                    Some("-FLT_MAX") => (-f32::MAX as f64).to_bits(),
                    Some("FLT_MIN") => (f32::MIN_POSITIVE as f64).to_bits(),
                    Some("-FLT_MIN") => (-f32::MIN_POSITIVE as f64).to_bits(),
                    Some("DBL_MAX") => f64::MAX.to_bits(),
                    Some("-DBL_MAX") => (-f64::MAX).to_bits(),
                    Some("DBL_MIN") => f64::MIN_POSITIVE.to_bits(),
                    Some("-DBL_MIN") => (-f64::MIN_POSITIVE).to_bits(),
                    Some(s) => s.parse::<f64>().unwrap().to_bits(),
                }
            };
            let c = &mut *e.cpu;
            c.set_cr(0);
            c.set_xer(0);
            c.s.fpscr = 0;
            c.s.fprf_kind = 0;
            c.s.fcc = u64::MAX;
            c.s.msr = MSR_FP;
            if float {
                c.s.f[3] = [0; 2];
                c.s.f[4][0] = num("frA");
                c.s.f[5][0] = num("frB");
                c.s.f[6][0] = num("frC");
                c.s.fpscr = match get("round") {
                    None | Some("RTN") => 0,
                    Some("RTZ") => 1,
                    Some("RPI") => 2,
                    Some("RNI") => 3,
                    _ => fpu::VE,
                };
            } else {
                c.s.r[3] = get("rA").map_or(0, hex) as u32;
                c.s.r[4] = get("rB").map_or(0, hex) as u32;
            }
            if jit {
                // Le mode exact du traducteur tient tout FPSCR.
                e.cpu.exact = float;
                run_jit(&mut e, 0x1000, &[op, B_SELF]);
            } else {
                c.s.pc = 0x1000;
                c.npc = 0x1004;
                let _ = c.exec(op);
            }
            let c = &mut *e.cpu;
            sync_fprf(&mut c.s);
            n += 1;
            let cmp = f[0].contains("CMP");
            let want_cr = hex(get("CR").unwrap()) as u32;
            let (ok, got) = if float {
                let w = (hex(get("frD").unwrap_or("0")), hex(get("FPSCR").unwrap()) as u32, want_cr);
                let g = (c.s.f[3][0], c.s.fpscr, c.cr());
                ((cmp || w.0 == g.0) && w.1 == g.1 && w.2 == g.2, format!("{:016x} {:08x} {:08x}", g.0, g.1, g.2))
            } else {
                let w = (hex(get("rD").unwrap_or("0")) as u32, hex(get("XER").unwrap()) as u32, want_cr);
                let g = (c.s.r[3], c.xer(), c.cr());
                ((cmp || w.0 == g.0) && w.1 == g.1 && w.2 == g.2, format!("{:08x} {:08x} {:08x}", g.0, g.1, g.2))
            };
            if !ok {
                bad.push(format!("{} {line} : {got}", if jit { "traduit" } else { "interp" }));
            }
        }
    }
    for b in bad.iter().take(30) {
        eprintln!("{b}");
    }
    eprintln!("{n} vecteurs, {} différences", bad.len());
    assert!(bad.is_empty());
}

/// Les routines en entiers contre la FPU de l'appareil (arrondi au plus près, valeurs sans NaN).
#[test]
fn fpu_contre_appareil() {
    let mut r = Rng(0x1234_5678_9ABC);
    for i in 0..3_000_000u32 {
        let (a, b, c) = (r.fpr(), r.fpr(), r.fpr());
        let (x, y, z) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
        let mut f = 0;
        let k = r.pick(&[18, 20, 21, 25, 28, 29, 30, 31]);
        let single = i & 1 != 0;
        let want = if single {
            let (p, q, s) = (x as f32, y as f32, z as f32);
            if (p as f64).to_bits() != a || (q as f64).to_bits() != b || (s as f64).to_bits() != c {
                continue;
            }
            (match k {
                18 => p / q,
                20 => p - q,
                21 => p + q,
                25 => p * s,
                28 => p.mul_add(s, -q),
                29 => p.mul_add(s, q),
                30 => -p.mul_add(s, -q),
                _ => -p.mul_add(s, q),
            }) as f64
        } else {
            match k {
                18 => x / y,
                20 => x - y,
                21 => x + y,
                25 => x * z,
                28 => x.mul_add(z, -y),
                29 => x.mul_add(z, y),
                30 => -x.mul_add(z, -y),
                _ => -x.mul_add(z, y),
            }
        };
        let got = interp::arith(&mut f, k, a, b, c, single).unwrap();
        if want.is_nan() {
            assert!(fpu::is_nan(got), "{k} {a:x} {b:x} {c:x}");
        } else {
            assert_eq!(got, want.to_bits(), "{k} simple {single} {a:016x} {b:016x} {c:016x}");
        }
        let d = fpu::rsp(&mut f, a).unwrap();
        if !x.is_nan() {
            assert_eq!(d, (x as f32 as f64).to_bits(), "frsp {a:x}");
        }
        let t = fpu::ctiw(&mut f, a, 1).unwrap() as u32;
        assert_eq!(t, if x.is_nan() { 0x8000_0000 } else { x as i32 as u32 }, "fctiwz {a:x}");
        assert_eq!(fpu::to_double(a as u32) , { let v = f32::from_bits(a as u32); if v.is_nan() { fpu::to_double(a as u32) } else { (v as f64).to_bits() } });
    }
}

/// Estimations : erreur relative bornée (1/256 pour fres, 1/32 pour frsqrte d'après le manuel), et bords.
#[test]
fn estimations() {
    let mut r = Rng(77);
    for _ in 0..500_000 {
        let x = f32::from_bits(0x0100_0000 + r.below(0x7C00_0000)) as f64;
        let mut f = 0;
        let q = f64::from_bits(fpu::rsqrte(&mut f, x.to_bits()).unwrap());
        assert!((q * x.sqrt() - 1.0).abs() < 1.0 / 2000.0, "frsqrte {x} {q}");
        if x < 1e37 && x > 1e-37 {
            let q = f64::from_bits(fpu::res(&mut f, x.to_bits()).unwrap());
            assert!((q * x - 1.0).abs() < 1.0 / 2000.0, "fres {x} {q}");
        }
    }
}

const ADDR: u32 = 4;

/// Instruction au hasard d'une famille. r4 (adresse) n'est jamais écrit.
fn random_op(r: &mut Rng, kind: u32) -> u32 {
    let g = |r: &mut Rng| match r.below(31) {
        ADDR => 5,
        v => v,
    };
    let any = |r: &mut Rng| r.below(32);
    match kind {
        // Entiers à registres (OE et Rc au hasard).
        0 => {
            let k = r.pick(&[8, 10, 40, 104, 136, 138, 200, 202, 232, 234, 266, 235, 459, 491, 11, 75]);
            let oe = if matches!(k, 11 | 75) { 0 } else { r.below(2) << 10 };
            31 << 26 | g(r) << 21 | any(r) << 16 | any(r) << 11 | oe | k << 1 | r.below(2)
        }
        1 => {
            let k = r.pick(&[24, 536, 792, 824, 26, 28, 60, 124, 284, 316, 412, 444, 476, 922, 954]);
            31 << 26 | any(r) << 21 | g(r) << 16 | any(r) << 11 | k << 1 | r.below(2)
        }
        2 => match r.below(3) {
            0 => r.pick(&[7, 8, 12, 13, 14, 15]) << 26 | g(r) << 21 | any(r) << 16 | r.next() & 0xFFFF,
            1 => r.pick(&[24, 25, 26, 27, 28, 29]) << 26 | any(r) << 21 | g(r) << 16 | r.next() & 0xFFFF,
            _ => r.pick(&[20, 21, 23]) << 26 | any(r) << 21 | g(r) << 16 | r.next() & 0xFFFF,
        },
        // Comparaisons, champs CR, XER.
        3 => match r.below(8) {
            0 => r.pick(&[10, 11]) << 26 | r.below(8) << 23 | any(r) << 16 | r.next() & 0xFFFF,
            1 => 31 << 26 | r.below(8) << 23 | any(r) << 16 | any(r) << 11 | r.pick(&[0, 32]) << 1,
            2 | 3 => 19 << 26 | r.next() & 0x03FF_F800 | r.pick(&[33, 129, 193, 225, 257, 289, 417, 449]) << 1,
            4 => 19 << 26 | r.below(8) << 23 | r.below(8) << 18,
            5 => 31 << 26 | g(r) << 21 | r.below(256) << 12 | r.pick(&[19, 144]) << 1,
            6 => 31 << 26 | g(r) << 21 | r.pick(&[1 << 16, 8 << 16, 9 << 16]) | r.pick(&[339, 467]) << 1,
            _ => 31 << 26 | r.below(8) << 23 | 512 << 1,
        },
        // Accès entiers : déplacement ou index (r5 petit), avec ou sans mise à jour (rA = r6, recalé avant).
        4 => {
            let off = r.below(256).wrapping_sub(128) & 0xFFFF;
            match r.below(3) {
                0 => r.pick(&[32, 34, 36, 38, 40, 42, 44]) << 26 | g(r) << 21 | ADDR << 16 | off,
                1 => 31 << 26 | g(r) << 21 | ADDR << 16 | 31 << 11 | r.pick(&[23, 87, 151, 215, 279, 343, 407, 534, 790, 662, 918, 20]) << 1,
                _ => r.pick(&[33, 35, 37, 39, 41, 43, 45]) << 26 | g(r) << 21 | 30 << 16 | off,
            }
        }
        5 => match r.below(4) {
            0 => r.pick(&[46, 47]) << 26 | (14 + r.below(16)) << 21 | ADDR << 16 | r.below(64) << 2,
            1 => 31 << 26 | (14 + r.below(8)) << 21 | ADDR << 16 | (1 + r.below(31)) << 11 | r.pick(&[597, 725]) << 1,
            2 => 31 << 26 | ADDR << 16 | 31 << 11 | r.pick(&[1014]) << 1,
            _ => 31 << 26 | g(r) << 21 | ADDR << 16 | 31 << 11 | 150 << 1 | 1,
        },
        // Flottants.
        6 => {
            let k = r.pick(&[18, 20, 21, 25, 28, 29, 30, 31]);
            r.pick(&[59, 63]) << 26 | any(r) << 21 | any(r) << 16 | any(r) << 11 | any(r) << 6 | k << 1
        }
        7 => match r.below(6) {
            0 => 63 << 26 | r.below(8) << 23 | any(r) << 16 | any(r) << 11 | r.pick(&[0, 32]) << 1,
            1 => 63 << 26 | any(r) << 21 | any(r) << 11 | r.pick(&[12, 14, 15, 40, 72, 136, 264]) << 1,
            2 => 63 << 26 | any(r) << 21 | any(r) << 11 | 26 << 1,
            3 => 59 << 26 | any(r) << 21 | any(r) << 11 | 24 << 1,
            4 => 63 << 26 | any(r) << 21 | any(r) << 16 | any(r) << 11 | any(r) << 6 | 23 << 1,
            _ => 63 << 26 | any(r) << 21 | 583 << 1,
        },
        8 => {
            let off = r.below(256).wrapping_sub(128) & 0xFFFF;
            match r.below(3) {
                0 => r.pick(&[48, 50, 52, 54]) << 26 | any(r) << 21 | ADDR << 16 | off,
                1 => 31 << 26 | any(r) << 21 | ADDR << 16 | 31 << 11 | r.pick(&[535, 599, 663, 727, 983]) << 1,
                _ => r.pick(&[49, 51, 53, 55]) << 26 | any(r) << 21 | 30 << 16 | off,
            }
        }
        // Paires.
        9 => {
            let k = r.pick(&[10, 11, 12, 13, 14, 15, 18, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31]);
            4 << 26 | any(r) << 21 | any(r) << 16 | any(r) << 11 | any(r) << 6 | k << 1
        }
        10 => match r.below(3) {
            0 => 4 << 26 | r.below(8) << 23 | any(r) << 16 | any(r) << 11 | r.pick(&[0, 32, 64, 96]) << 1,
            1 => 4 << 26 | any(r) << 21 | any(r) << 11 | r.pick(&[40, 72, 136, 264]) << 1,
            _ => 4 << 26 | any(r) << 21 | any(r) << 16 | any(r) << 11 | r.pick(&[528, 560, 592, 624]) << 1,
        },
        11 => match r.below(3) {
            0 => r.pick(&[56, 60]) << 26 | any(r) << 21 | ADDR << 16 | r.below(16) << 12 | r.below(128),
            1 => r.pick(&[57, 61]) << 26 | any(r) << 21 | 30 << 16 | r.below(16) << 12 | r.below(128),
            _ => 4 << 26 | any(r) << 21 | ADDR << 16 | 31 << 11 | r.below(16) << 7 | r.pick(&[6, 7]) << 1,
        },
        // FPSCR.
        _ => match r.below(5) {
            0 => 63 << 26 | r.pick(&[3, 4, 5, 6, 7, 10, 24, 25, 26, 27, 28]) << 21 | r.pick(&[38, 70]) << 1,
            1 => 63 << 26 | r.below(8) << 23 | r.below(8) << 18 | 64 << 1,
            2 => 63 << 26 | r.below(6) << 23 | r.below(16) << 12 | 134 << 1,
            3 => 63 << 26 | (r.below(256) & 0xFE) << 17 | any(r) << 11 | 711 << 1,
            _ => 63 << 26 | any(r) << 21 | 583 << 1,
        },
    }
}

/// Blocs au hasard : traduits (une région, avec branchements) et interprétés, puis comparés.
fn run_random(seed: u64, rounds: u32, kinds: &[u32], exact: bool, cfg: Config) -> u64 {
    let mut ram = vec![0u8; 0x20_0000 + 64];
    let mut e = machine_cfg(&mut ram, cfg);
    e.cpu.exact = exact;
    let mut r = Rng(seed);
    let mut total = 0;
    for round in 0..rounds {
        let base = 0x1_0000 + (round % 64) * 0x1000;
        let n = 1 + r.below(24);
        // Mode normal : UX, XX, FR et FI d'un calcul ne sont pas tenus, donc pas relus par mffs ni mcrfs.
        let lazy = !exact && kinds.iter().any(|k| matches!(k, 6 | 7 | 9));
        let ops: Vec<u32> = (0..n)
            .map(|_| {
                let k = r.pick(kinds);
                loop {
                    let op = random_op(&mut r, k);
                    if !(lazy && op >> 26 == 63 && matches!(op >> 1 & 1023, 583 | 64)) {
                        break op;
                    }
                }
            })
            .collect();
        let br = r.below(2 * n);
        let mut words = Vec::new();
        for (i, &op) in ops.iter().enumerate() {
            if i as u32 == br {
                let skip = (r.below(n - br) + 1) * 4 + 4;
                // bc : toutes les formes de BO, vers l'avant.
                words.push(16 << 26 | r.pick(&[0, 2, 4, 8, 10, 12, 16, 18, 20]) << 21 | r.below(32) << 16 | skip);
            }
            // Accès avec mise à jour : r30 recalé juste avant.
            if matches!(op >> 26, 33 | 35 | 37 | 39 | 41 | 43 | 45 | 49 | 51 | 53 | 55 | 57 | 61) {
                words.push(14 << 26 | 30 << 21 | ADDR << 16);
            }
            words.push(op);
        }
        words.push(B_SELF);
        let c = &mut *e.cpu;
        let mut s = c.s.clone();
        for i in 0..32 {
            s.r[i] = r.gpr();
            s.f[i] = if r.below(3) == 0 { let v = r.fpr(); [v, v] } else { [r.fpr(), r.fpr()] };
        }
        for i in 0..8 {
            s.cr[i] = cr_make(r.below(16));
            c.gqr[i] = match i {
                0 => 0,
                1 => r.pick(&[0, 4, 5, 6, 7]) | r.below(64) << 8 | r.pick(&[0, 4, 5, 6, 7]) << 16 | r.below(64) << 24,
                _ => r.pick(&[4, 5, 6, 7]) | r.pick(&[0, 4, 8, 60]) << 8 | r.pick(&[4, 5, 6, 7]) << 16 | r.pick(&[0, 4, 8, 60]) << 24,
            };
        }
        s.lr = r.next();
        s.ctr = r.gpr();
        s.ca = r.below(2);
        s.ov = r.below(2);
        s.so = r.below(2);
        s.xer = r.below(64);
        s.reserve = r.below(2);
        s.fprf_kind = 0;
        s.fcc = u64::MAX;
        s.fpscr = match r.below(8) {
            0 => r.pick(&[1, 2, 3]),
            1 => r.pick(&[fpu::OE, fpu::UE, fpu::VE, fpu::ZE, fpu::XE]),
            2 | 3 => fpu::NI,
            _ => 0,
        };
        s.fpscr |= r.next() & 0x1_F000;
        // Adresse non alignée une fois sur quatre.
        s.r[ADDR as usize] = 0x8_0400 + if r.below(4) == 0 { r.below(8) } else { 0 };
        s.r[31] = r.below(64) * 4;
        s.reserve_addr = s.r[ADDR as usize].wrapping_add(s.r[31]);
        s.msr = MSR_FP;
        s.pc = base;
        // Les registres changés par le bloc ne doivent pas être ceux d'une adresse : r31 recalé.
        words.insert(0, 14 << 26 | 31 << 21 | s.r[31]);
        let mem: Vec<u8> = (0..0x800).map(|_| if r.below(4) == 0 { r.next() as u8 } else { (r.fpr() >> 48) as u8 }).collect();
        let put = |c: &Cpu, m: &[u8]| unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), c.phys(0x8_0000).unwrap(), m.len()) };
        let get = |c: &Cpu| unsafe { std::slice::from_raw_parts(c.phys(0x8_0000).unwrap(), 0x800).to_vec() };
        put(c, &mem);
        c.s = s.clone();
        run_jit(&mut e, base, &words);
        let after = e.cpu.s.clone();
        let m1 = get(&e.cpu);
        let c = &mut *e.cpu;
        put(c, &mem);
        c.s = s.clone();
        c.mode_changed();
        let end = base + 4 * (words.len() as u32 - 1);
        let mut g = 0;
        c.event = 0;
        while c.s.pc != end && c.s.pc >= 0x1_0000 && g < 1000 {
            c.step();
            g += 1;
        }
        total += g as u64;
        let m2 = get(c);
        let list = || words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ");
        if c.s.pc < 0x1_0000 {
            // Exception (accès mal aligné) : même vecteur attendu.
            assert_eq!(after.pc, c.s.pc, "tour {round} {}", list());
            continue;
        }
        if let Some(d) = diff(&after, &c.s, exact) {
            panic!("graine {seed:x} {kinds:?} tour {round} exact {exact} fpscr {:x} : {d}\n{}", s.fpscr, list());
        }
        if let Some(i) = (0..0x800).find(|&i| m1[i] != m2[i]) {
            panic!("graine {seed:x} {kinds:?} tour {round} : mémoire +{i:x} {:02x} au lieu de {:02x}\n{}", m1[i], m2[i], list());
        }
    }
    total
}

#[test]
fn traduit_contre_interprete() {
    let mut n = 0;
    let rounds: u32 = std::env::var("PPC_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let families: &[&[u32]] = &[&[0], &[1], &[2], &[3], &[0, 1, 2, 3], &[4], &[5], &[2, 4, 5], &[6], &[7], &[6, 7, 8], &[8], &[9], &[10], &[9, 10, 11], &[11], &[12], &[6, 7, 9, 10, 12], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]];
    let seeds: u64 = std::env::var("PPC_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let base: u64 = std::env::var("PPC_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for seed in base..base + seeds {
        for (i, k) in families.iter().enumerate() {
            for exact in [false, true] {
                n += run_random(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed) ^ i as u64, rounds, k, exact, Config::GEKKO);
                n += run_random(0xE5B4_E550u64.wrapping_mul(seed) ^ i as u64, rounds / 3, k, exact, Config { core: 1 + (i & 1) as u32, ..Config::ESPRESSO });
            }
        }
    }
    eprintln!("{n} instructions comparées");
}

/// Programmes à plusieurs blocs : boucles comptées, branchements, appels internes (bl … blr), par petites tranches de
/// temps (sorties aux en-têtes de boucle).
#[test]
fn regions_boucles_et_appels() {
    let rounds: u32 = std::env::var("PPC_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(300) * 4;
    let mut ram = vec![0u8; 0x20_0000 + 64];
    let mut e = machine(&mut ram);
    let mut r = Rng(0xC0FF_EE11_2233);
    let mut total = 0u64;
    for round in 0..rounds {
        let exact = round & 1 != 0;
        e.cpu.exact = exact;
        let base = 0x1_0000 + (round % 64) * 0x1000;
        // Opérations sans effet sur CTR, LR, les adresses et la FPSCR.
        let ops = |r: &mut Rng, w: &mut Vec<u32>| {
            for _ in 0..1 + r.below(6) {
                let k = r.pick(&[0, 1, 2, 3, 6, 7, 9, 10]);
                loop {
                    let op = random_op(r, k);
                    let bad = (op >> 26 == 31 && matches!(op >> 1 & 1023, 467)) || (op >> 26 == 63 && matches!(op >> 1 & 1023, 583));
                    if !bad {
                        w.push(op);
                        break;
                    }
                }
            }
        };
        let mut w = Vec::new();
        w.push(14 << 26 | 29 << 21 | 1 + r.below(5));
        w.push(0x7FA9_03A6);
        // LR = adresse de retour de l'appel : la fonction est aussi atteinte par un saut conditionnel (même région).
        let lr = w.len();
        w.extend([0, 0, 0x7FA8_03A6]);
        let top = w.len();
        ops(&mut r, &mut w);
        // Branchement conditionnel par-dessus une partie du corps.
        let at = w.len();
        w.push(0);
        ops(&mut r, &mut w);
        w[at] = 16 << 26 | r.pick(&[4, 12]) << 21 | r.below(32) << 16 | ((w.len() - at) as u32 * 4);
        // Appel interne, ou saut conditionnel vers la fonction.
        let jump = w.len();
        w.push(0);
        ops(&mut r, &mut w);
        let call = w.len();
        w.push(0);
        let back = base + 4 * w.len() as u32;
        w[lr] = 15 << 26 | 29 << 21 | back >> 16;
        w[lr + 1] = 24 << 26 | 29 << 21 | 29 << 16 | back & 0xFFFF;
        ops(&mut r, &mut w);
        w.push(16 << 26 | 16 << 21 | ((top as i32 - w.len() as i32) * 4) as u32 & 0xFFFC);
        ops(&mut r, &mut w);
        let end = w.len();
        w.push(B_SELF);
        let f = w.len();
        ops(&mut r, &mut w);
        if r.below(2) == 0 {
            let at = w.len();
            w.push(0);
            ops(&mut r, &mut w);
            w[at] = 16 << 26 | r.pick(&[4, 12]) << 21 | r.below(32) << 16 | ((w.len() - at) as u32 * 4);
        }
        w.push(0x4E80_0020);
        w[jump] = 16 << 26 | r.pick(&[4, 12]) << 21 | r.below(32) << 16 | (f - jump) as u32 * 4;
        w[call] = 18 << 26 | ((f - call) as u32 * 4) | 1;
        let c = &mut *e.cpu;
        let mut s = c.s.clone();
        for i in 0..32 {
            s.r[i] = r.gpr();
            s.f[i] = [r.fpr(), r.fpr()];
        }
        for i in 0..8 {
            s.cr[i] = cr_make(r.below(16));
        }
        (s.ca, s.ov, s.so, s.xer) = (r.below(2), r.below(2), r.below(2), 0);
        s.fprf_kind = 0;
        s.fcc = u64::MAX;
        s.fpscr = if r.below(3) == 0 { fpu::NI } else { 0 };
        s.msr = MSR_FP;
        s.pc = base;
        for (i, x) in w.iter().enumerate() {
            c.store(base + 4 * i as u32, 4, *x as u64).unwrap();
        }
        c.s = s.clone();
        c.code.clear();
        c.mode_changed();
        for _ in 0..4000 {
            let t = e.cpu.now();
            let n = 1 + r.below(40) as u64;
            e.run(t + n).unwrap();
            if e.cpu.s.pc == base + 4 * end as u32 {
                break;
            }
        }
        let after = e.cpu.s.clone();
        let c = &mut *e.cpu;
        c.s = s.clone();
        c.mode_changed();
        let mut g = 0;
        while c.s.pc != base + 4 * end as u32 && g < 5000 {
            c.step();
            g += 1;
        }
        total += g;
        if let Some(d) = diff(&after, &c.s, exact) {
            panic!("tour {round} : {d}\n{}", w.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "));
        }
    }
    eprintln!("boucles et appels : {total} instructions comparées");
}

/// Adresses traduites par segments et pages : même résultat traduit et interprété, fautes comprises.
#[test]
fn pages_et_fautes() {
    let mut ram = vec![0u8; 0x40_0000 + 64];
    let mut e = machine(&mut ram);
    let mut r = Rng(0xFACE_0FF0);
    let c = &mut *e.cpu;
    // Table de 64 Ko en 0x20_0000 ; segment 4 : VSID 0x123 ; pages 0 à 63 → 0x30_0000, une sur quatre absente.
    let table = 0x20_0000u32;
    for p in 0..64u32 {
        if p & 3 == 3 {
            continue;
        }
        let h = 0x123 ^ p;
        let g = table + ((h & 0x3FF) << 6);
        let k = (p >> 4) & 7;
        // Page 5 : lecture seule.
        let pp = if p == 5 { 3 } else { 2 };
        c.store(g + 8 * k, 4, (0x8000_0000u32 | 0x123 << 7) as u64).unwrap();
        c.store(g + 8 * k + 4, 4, (0x30_0000 + p * 0x1000 | pp) as u64).unwrap();
    }
    // Code et vecteurs par BAT (adresses basses), données par pages.
    c.sprs[SPR_IBAT0] = 0x1FFF;
    c.sprs[SPR_IBAT0 + 1] = 2;
    c.sr[4] = 0x123;
    c.sprs[SPR_SDR1] = table;
    let (mut ok, mut faults) = (0, 0);
    for round in 0..4000u32 {
        let c = &mut *e.cpu;
        c.s.msr = 0;
        c.rebuild(false);
        let base = 0x1_0000 + (round % 64) * 0x1000;
        let ea = 0x4000_0000 + r.below(64) * 0x1000 + r.below(0xFF8);
        let mut words = Vec::new();
        for _ in 0..4 {
            let op = r.pick(&[32, 34, 36, 38, 40, 42, 44, 48, 50, 52, 54, 33, 37]);
            let d = if op >= 48 { r.below(32) } else { 5 + r.below(8) };
            words.push(op << 26 | d << 21 | 4 << 16 | r.below(64));
        }
        words.push(B_SELF);
        for (i, w) in words.iter().enumerate() {
            c.store(base + 4 * i as u32, 4, *w as u64).unwrap();
        }
        for i in 0..32 {
            c.s.r[i] = r.next();
            c.s.f[i] = [fpu::to_double(r.next() & 0x3FFF_FFFF); 2];
        }
        c.s.r[4] = ea;
        c.s.fprf_kind = 0;
        c.s.fcc = u64::MAX;
        c.s.msr = MSR_FP | MSR_DR | MSR_IR;
        c.s.pc = base;
        let s = c.s.clone();
        let save = unsafe { std::slice::from_raw_parts(c.phys(0x30_0000).unwrap(), 0x4_0000).to_vec() };
        c.code.clear();
        c.rebuild(true);
        let t = c.now();
        e.run(t + 200).unwrap();
        let c = &mut *e.cpu;
        let (a, sa) = (c.s.clone(), [c.sprs[SPR_DAR], c.sprs[SPR_DSISR], c.sprs[SPR_SRR0], c.sprs[SPR_SRR1]]);
        let ma = unsafe { std::slice::from_raw_parts(c.phys(0x30_0000).unwrap(), 0x4_0000).to_vec() };
        unsafe { std::ptr::copy_nonoverlapping(save.as_ptr(), c.phys(0x30_0000).unwrap(), save.len()) };
        c.s = s;
        c.mode_changed();
        let mut g = 0;
        while c.s.pc != base + 16 && c.s.pc >= 0x1_0000 && g < 100 {
            c.step();
            g += 1;
        }
        let sb = [c.sprs[SPR_DAR], c.sprs[SPR_DSISR], c.sprs[SPR_SRR0], c.sprs[SPR_SRR1]];
        let mb = unsafe { std::slice::from_raw_parts(c.phys(0x30_0000).unwrap(), 0x4_0000) };
        assert!(ma == mb, "tour {round} : mémoire");
        if c.s.pc < 0x1_0000 {
            faults += 1;
            assert_eq!(sa, sb, "tour {round} {words:08x?} ea {ea:x}");
        } else {
            ok += 1;
        }
        if let Some(d) = diff(&a, &c.s, false) {
            panic!("tour {round} : {d} {words:08x?} ea {ea:08x}");
        }
    }
    eprintln!("pages : {ok} suites sans faute, {faults} avec");
    assert!(ok > 500 && faults > 500);
}

/// Le même code se traduit pour l'ARM64 (téléphone), sans relocalisation.
#[test]
fn traduction_arm64() {
    use super::recomp::{build, discover, trampoline, Mode};
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    for (k, v) in [("opt_level", "speed"), ("enable_probestack", "false"), ("preserve_frame_pointers", "true")] {
        flags.set(k, v).unwrap();
    }
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(flags)).unwrap();
    let check = |f: cranelift_codegen::ir::Function| {
        let mut ctx = cranelift_codegen::Context::for_function(f);
        let c = ctx.compile(&*isa, &mut Default::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
        assert!(c.buffer.relocs().is_empty());
        c.code_buffer().len()
    };
    check(trampoline(&*isa));
    let mut r = Rng(0xA64);
    let (mut n, mut bytes) = (0, 0);
    for round in 0..300 {
        let words: Vec<u32> = (0..24).map(|_| { let k = r.below(13); random_op(&mut r, k) }).chain([0x7C60_0124, 0x7C60_00A6, 0x4C00_0064]).collect();
        let mode = Mode { index: (round * 7) % super::recomp::MODES, verify: round % 5 == 0, faults: round % 3 == 0, cpi: 1, paired: true, yield_idle: true, gqr: [0, 0x0707_0707, 0x0404_0404, 0x0505_0505, 0x0606_0606, 7, 4, 0] };
        let g = discover(&mut |a| words.get(a.wrapping_sub(0x1_0000) as usize / 4).copied(), 0x1_0000, mode);
        bytes += check(build(&*isa, &g, mode));
        n += g.instructions;
    }
    eprintln!("ARM64 : {n} instructions, {bytes} octets");
}

/// Espresso : registres spéciaux du mode utilisateur, numéro de cœur, BAT 4 à 7, par l'interpréteur et traduits.
#[test]
fn espresso_registres() {
    let spr = |s: u32| (s & 31) << 16 | (s >> 5) << 11;
    let mt = |s: u32, r: u32| 31 << 26 | r << 21 | spr(s) | 467 << 1;
    let mf = |s: u32, r: u32| 31 << 26 | r << 21 | spr(s) | 339 << 1;
    for interp in [false, true] {
        for core in 0..3 {
            let mut ram = vec![0u8; 0x20_0000 + 64];
            let mut e = machine_cfg(&mut ram, Config { core, ..Config::ESPRESSO });
            e.interp = interp;
            let hid2 = e.cpu.sprs[SPR_HID2];
            e.cpu.s.r[3] = 0x0707_0504;
            e.cpu.s.r[4] = 0x1234_5678;
            e.cpu.s.r[5] = 0x00C0_0000;
            run_jit(&mut e, 0x1000, &[mt(897, 3), mf(913, 6), mf(897, 7), mf(904, 8), mt(1007, 4), mf(1007, 9), mf(287, 10), mt(905, 4), mf(921, 11), mt(944, 5), mf(944, 12), mt(906, 4), mf(922, 13), B_SELF]);
            let r = &e.cpu.s.r;
            assert_eq!((r[6], r[7], r[8], r[9], r[10] >> 16, r[11], r[12], r[13]), (0x0707_0504, 0x0707_0504, hid2, core, 0x7001, 0x1234_5660, 0x00C0_0000, 0x1234_5678), "cœur {core} interp {interp}");
            // DBAT4 : 0xE000_0000 vers 0x0002_0000 ; mode utilisateur : les copies restent permises, pas les originaux.
            let words = [mt(568, 14), mt(569, 15), mt(569, 15), 31 << 26 | 16 << 21 | 146 << 1, 34 << 26 | 17 << 21 | 18 << 16 | 5, mf(897, 19), mf(1007, 20), mf(913, 21), B_SELF];
            e.cpu.s.r[14] = 0xE000_0003;
            e.cpu.s.r[15] = 0x0002_0002;
            e.cpu.s.r[16] = MSR_FP | MSR_DR | MSR_PR;
            e.cpu.s.r[18] = 0xE000_0000;
            e.cpu.s.r[21] = 77;
            e.cpu.store(0x2_0004, 4, 0x0011_2233).unwrap();
            run_jit(&mut e, 0x2000, &words);
            let r = &e.cpu.s.r;
            assert_eq!((r[17], r[19], r[20], r[21]), (0x11, 0x0707_0504, core, 77));
            assert_eq!((e.cpu.s.pc, e.cpu.sprs[SPR_SRR0]), (0x700, 0x2000 + 7 * 4), "mfspr privilégié en mode utilisateur");
        }
    }
}

/// Trois cœurs sur la même mémoire : compteur incrémenté par lwarx/stwcx., tranches de longueurs variées, réservation
/// perdue au changement de cœur ; puis interruption d'un cœur à l'autre par SCR.
#[test]
fn espresso_coeurs() {
    let code: [u32; 10] = [
        0x7C60_2028, // lwarx r3, 0, r4
        0x3863_0001, // addi r3, r3, 1
        0x7C60_212D, // stwcx. r3, 0, r4
        0x40A2_FFF4, // bne- -12
        0x3400_0000 | 5 << 21 | 5 << 16 | 0xFFFF, // addic. r5, r5, -1
        0x4082_FFEC, // bne -20
        B_SELF, 0, 0, 0,
    ];
    for drop in [true, false] {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mut cores: Vec<Engine> = (0..3).map(|k| { let mut e = machine_cfg(&mut ram, Config { core: k, ..Config::ESPRESSO }); for (i, w) in code.iter().enumerate() { e.cpu.store(0x1000 + 4 * i as u32, 4, *w as u64).unwrap(); } e.cpu.s.pc = 0x1000; e.cpu.s.r[4] = 0x8000; e.cpu.s.r[5] = 1000; e.interp = true; e }).collect();
        let mut t = [0u64; 3];
        let mut r = Rng(0xE55);
        while cores.iter().any(|e| e.cpu.s.pc != 0x1018) {
            for k in 0..3 {
                t[k] += 1 + r.below(7) as u64;
                if drop {
                    cores[k].cpu.s.reserve = 0;
                }
                cores[k].run(t[k]).unwrap();
            }
        }
        let n = cores[0].cpu.load(0x8000, 4).unwrap();
        // Sans perte de la réservation, des incréments se perdent : l'essai voit bien le partage.
        assert_eq!(n == 3000, drop, "{n}");
    }
    unsafe fn spr(ctx: *mut c_void, s: u32, v: u32, w: u32) -> u32 {
        if s as usize == SPR_SCR && w != 0 {
            *(ctx as *mut u32) |= v;
        }
        0
    }
    let mut ram = vec![0u8; 0x20_0000 + 64];
    let mut scr = 0u32;
    let mut a = machine_cfg(&mut ram, Config { core: 0, ..Config::ESPRESSO });
    a.cpu.bus = Bus { ctx: &mut scr as *mut u32 as *mut c_void, spr, ..Bus::default() };
    a.cpu.s.r[3] = 0x4_0000 >> 2;
    run_jit(&mut a, 0x1000, &[31 << 26 | 3 << 21 | 19 << 16 | 29 << 11 | 467 << 1, B_SELF]);
    for k in 1..3 {
        let mut e = machine_cfg(&mut ram, Config { core: k, ..Config::ESPRESSO });
        e.cpu.store(0x1700, 4, B_SELF as u64).unwrap();
        e.cpu.store(0x3000, 4, B_SELF as u64).unwrap();
        e.cpu.s.pc = 0x3000;
        e.cpu.s.msr |= MSR_EE;
        e.cpu.ici = scr & 0x4_0000 >> k != 0;
        e.run(100).unwrap();
        assert_eq!(e.cpu.s.pc, if k == 2 { 0x1700 } else { 0x3000 });
    }
}

/// Noyau simulé : l'opération 1 appelle la machine, qui peut changer tous les registres, et l'exécution continue.
#[test]
fn appel_de_la_machine() {
    unsafe fn hle(ctx: *mut c_void, op: u32) {
        let c = &mut **(ctx as *mut *mut Cpu);
        match op & 0xFFFF {
            7 => c.s.r[3] = c.s.r[3].wrapping_mul(3).wrapping_add(c.s.r[4]),
            8 => c.npc = 0x1100,
            _ => {
                c.stop = true;
                c.yield_now();
            }
        }
    }
    for (interp, verify) in [(false, false), (true, false), (false, true)] {
        let mut ram = vec![0u8; 0x20_0000 + 64];
        let mut e = machine_cfg(&mut ram, Config { hle: true, ..Config::ESPRESSO });
        let mut p: *mut Cpu = &mut *e.cpu;
        e.cpu.bus = Bus { ctx: &mut p as *mut *mut Cpu as *mut c_void, hle, ..Bus::default() };
        (e.interp, e.verify) = (interp, verify);
        for (a, w) in [(0x2000, 1 << 26 | 7u32), (0x2004, 1 << 26 | 8), (0x2008, 1 << 26 | 9), (0x1100, 0x3863_0005), (0x1104, 0x4800_0001 | 0x2008 - 0x1104)] {
            e.cpu.store(a, 4, w as u64).unwrap();
        }
        e.cpu.s.r[3] = 5;
        e.cpu.s.r[4] = 100;
        let bl = |from: u32, to: u32| 0x4800_0001 | to - from;
        run_jit(&mut e, 0x1000, &[bl(0x1000, 0x2000), 0x3863_0001, bl(0x1008, 0x2000), bl(0x100C, 0x2004), B_SELF]);
        assert_eq!(e.cpu.s.r[3], ((5 * 3 + 100) + 1) * 3 + 100 + 5);
        assert!(e.cpu.stop && e.cpu.s.pc == 0x1108 && e.cpu.now() < 60, "{} {:x} {}", e.cpu.stop, e.cpu.s.pc, e.cpu.now());
    }
}
