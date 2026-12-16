//! Essais des nuanceurs : traduit contre interprété sur des programmes au hasard, désassemblages publics, ARM64.
use super::isa::*;
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn word(&mut self) -> u32 {
        match self.below(12) {
            0 => [0, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000][self.below(8) as usize],
            1 => self.below(40),
            2 => (self.below(40) as i32 - 20) as u32,
            3 => self.next(),
            _ => ((self.below(4000) as f32 - 2000.0) / 64.0).to_bits(),
        }
    }
}

const OP2: &[u32] = &[
    0, 1, 2, 3, 4, 5, 6, 8, 9, 0xA, 0xB, 0xC, 0xD, 0xE, 0xF, 0x10, 0x11, 0x12, 0x13, 0x14, 0x19, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70,
    0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x15, 0x16, 0x18,
];
const PRED: &[u32] = &[0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x27, 0x42, 0x43, 0x44, 0x45];
const KILL: &[u32] = &[0x2C, 0x2D, 0x2E, 0x2F, 0x40, 0x41, 0x46, 0x47, 0x48, 0x49];
const OP3S: &[u32] = &[0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1C, 0x1D, 0x1E, 0x0C, 0x0D, 0x0E, 0x0F];

fn rnd_src(r: &mut Rng, rel: bool) -> Src {
    let sel = match r.below(14) {
        0 => 248 + r.below(5),
        1 => 253,
        2 | 3 => 254,
        4 => 255,
        5 => 256 + r.below(16),
        6 => 0x1_0000 | r.below(3) << 12 | r.below(8),
        _ => r.below(8),
    };
    Src { sel, chan: r.below(4), rel: rel && (sel < 128 || sel >= 256) && r.below(4) == 0, neg: r.below(4) == 0, abs: r.below(6) == 0 }
}
fn rnd_group(r: &mut Rng, rel: bool, pred: bool) -> Group {
    let mut g = Group { lit: std::array::from_fn(|_| r.word()), ops: Vec::new() };
    if r.below(8) == 0 {
        let op = [0x50, 0x51, 0x52, 0x53][r.below(4) as usize];
        let (omod, clamp) = (r.below(4), r.below(3) == 0);
        for c in 0..4 {
            g.ops.push(Alu { op, src: [rnd_src(r, false), rnd_src(r, false), Src { sel: 248, ..Src::default() }], write: r.below(3) != 0, omod, clamp, dst: r.below(8), chan: c, ..Alu::default() });
        }
    } else {
        for c in 0..4 {
            if r.below(3) == 0 {
                continue;
            }
            let op = match r.below(10) {
                0..=2 => OP3 + OP3S[r.below(OP3S.len() as u32) as usize],
                3 if pred => PRED[r.below(PRED.len() as u32) as usize],
                4 if pred && r.below(4) == 0 => KILL[r.below(KILL.len() as u32) as usize],
                _ => OP2[r.below(OP2.len() as u32) as usize],
            };
            let trans = matches!(op, 0x60..=0x79 | 0x100C..=0x100F);
            if trans && g.ops.iter().any(|o| o.trans) {
                continue;
            }
            let n = operands(op);
            let src = std::array::from_fn(|i| if i < n { rnd_src(r, rel) } else { Src { sel: 248, ..Src::default() } });
            let is_pred = PRED.contains(&op);
            g.ops.push(Alu { op, src, index: r.below(4), pred: if pred { [0, 0, 0, 2, 3][r.below(5) as usize] } else { 0 }, update_exec: is_pred && r.below(2) == 0, update_pred: is_pred && r.below(2) == 0, write: r.below(6) != 0, omod: if op < OP3 && !is_pred { r.below(4) } else { 0 }, dst: r.below(8), dst_rel: rel && r.below(6) == 0, chan: c, clamp: r.below(5) == 0, trans });
        }
    }
    // ABS n'existe pas avec trois opérandes.
    for o in &mut g.ops {
        if o.op >= OP3 {
            o.src.iter_mut().for_each(|s| s.abs = false);
        }
    }
    g
}
fn rnd_body(r: &mut Rng, rel: bool, depth: u32, in_loop: bool, out: &mut Vec<Cf>) {
    for _ in 0..1 + r.below(4) {
        let groups: Vec<Group> = (0..1 + r.below(4)).map(|_| rnd_group(r, rel, true)).collect();
        match r.below(if depth < 3 { 9 } else { 4 }) {
            5 | 6 => {
                out.push(Cf::Alu { groups, push: true, pops: 0, kind: 9 });
                if r.below(2) == 0 {
                    out.push(Cf::Jump);
                }
                rnd_body(r, rel, depth + 1, in_loop, out);
                if r.below(2) == 0 {
                    out.push(Cf::Else { pops: 0 });
                    rnd_body(r, rel, depth + 1, in_loop, out);
                }
                if r.below(2) == 0 {
                    out.push(Cf::Pop { pops: 1 });
                } else {
                    out.push(Cf::Alu { groups: vec![rnd_group(r, rel, false)], push: false, pops: 1, kind: 10 });
                }
            }
            7 if !in_loop => {
                out.push(Cf::LoopStart { count: true, konst: r.below(4) });
                rnd_body(r, rel, depth + 1, true, out);
                out.push(Cf::LoopEnd);
            }
            8 if in_loop => out.push(Cf::Alu { groups, push: false, pops: 0, kind: 13 + r.below(2) }),
            4 if in_loop && depth > 1 => out.push(if r.below(2) == 0 { Cf::Break } else { Cf::Continue }),
            3 => out.push(Cf::Export { ty: r.below(3), base: [r.below(8), 60 + r.below(4), r.below(8)][r.below(3) as usize], gpr: r.below(8), sel: std::array::from_fn(|_| [0, 1, 2, 3, 4, 5, 7][r.below(7) as usize]), burst: 1 }),
            _ => out.push(Cf::Alu { groups, push: false, pops: 0, kind: 8 }),
        }
    }
}

fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}
fn compare(a: &Ctx, b: &Ctx) -> Option<String> {
    let check = |n: &str, x: &[V; 4], y: &[V; 4]| {
        for c in 0..4 {
            for l in 0..4 {
                if !same(x[c][l], y[c][l]) {
                    return Some(format!("{n}.{c} fil {l} : {:08x} au lieu de {:08x}", x[c][l], y[c][l]));
                }
            }
        }
        None
    };
    for i in 0..8 {
        if let Some(e) = check(&format!("couleur {i}"), &a.color[i], &b.color[i]).or_else(|| check(&format!("paramètre {i}"), &a.param[i], &b.param[i])) {
            return Some(e);
        }
    }
    for i in 0..4 {
        if let Some(e) = check(&format!("position {i}"), &a.pos[i], &b.pos[i]) {
            return Some(e);
        }
    }
    if a.killed != b.killed {
        return Some(format!("tués {:x?} au lieu de {:x?}", a.killed, b.killed));
    }
    if let Some(e) = check("depth", &a.depth, &b.depth) {
        return Some(e);
    }
    (a.emitted.len() != b.emitted.len()).then(|| "sommets émis".into())
}

#[test]
fn traduit_contre_interprete() {
    let mut jit = crate::jit::Jit::new(None, 0).unwrap();
    let rounds: u32 = std::env::var("LATTE_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seed: u64 = std::env::var("LATTE_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut r = Rng(0x1A77E ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (mut n, mut bad) = (0u64, Vec::new());
    for round in 0..rounds {
        let rel = round % 3 == 0;
        let mut p = Program { gprs: 128, rel_gpr: rel, kill: true, ..Program::default() };
        rnd_body(&mut r, rel, 0, false, &mut p.cf);
        // Tout l'état est exporté à la fin.
        for i in 0..8 {
            p.cf.push(Cf::Export { ty: 0, base: i, gpr: i, sel: [0, 1, 2, 3], burst: 1 });
        }
        n += p.cf.iter().map(|c| if let Cf::Alu { groups, .. } = c { groups.iter().map(|g| g.ops.len() as u64).sum() } else { 1 }).sum::<u64>();
        let mut unk = Vec::new();
        let func = jit::build(&*jit.isa, &p, &mut unk);
        let (f, _) = jit.compile_code(0, func).unwrap();
        let f: Fn = unsafe { std::mem::transmute(f) };
        let binds = Binds { cfile: (0..1024).map(|_| r.word()).collect(), blocks: (0..16).map(|_| (0..4096 * 4).map(|_| 0).collect()).collect(), loops: (0..32).map(|_| r.below(5)).collect(), ..Default::default() };
        let mut binds = binds;
        for b in binds.blocks.iter_mut().take(3) {
            for x in b.iter_mut().take(2048) {
                *x = r.word();
            }
        }
        for _ in 0..3 {
            let (mut a, mut b) = (Ctx::new(), Ctx::new());
            for c in [&mut a, &mut b] {
                c.bind(&binds, &p);
            }
            for g in 0..12 {
                for c in 0..4 {
                    for l in 0..4 {
                        let v = r.word();
                        a.gpr[g][c][l] = v;
                        b.gpr[g][c][l] = v;
                    }
                }
            }
            a.mask = ONES;
            b.mask = ONES;
            unsafe { f(&mut *a) };
            interp::run(&mut b, &p);
            if let Some(e) = compare(&a, &b) {
                bad.push(format!("tour {round} : {e}"));
                if bad.len() == 1 {
                    eprintln!("{:?}", p.cf);
                }
                break;
            }
        }
    }
    for b in bad.iter().take(10) {
        eprintln!("{b}");
    }
    eprintln!("{n} opérations, {} différences", bad.len());
    assert!(bad.is_empty());
}

/// Microcode de wiiu-examples (licence libre), désassemblé par latte-assembler dans les sources : mêmes instructions ici.
#[test]
fn desassemblage_connu() {
    let vs = [0u32, 0x0980_0000, 0x0001_203C, 0x9400_0688, 0x0000_C000, 0x1420_0688];
    let p = decode(&vs, false);
    assert_eq!(p.cf, vec![Cf::CallFs, Cf::Export { ty: 1, base: 60, gpr: 2, sel: [0, 1, 2, 3], burst: 1 }, Cf::Export { ty: 2, base: 0, gpr: 1, sel: [0, 1, 2, 3], burst: 1 }]);
    let ps = decode(&[0, 0x9420_0688], false);
    assert_eq!(ps.cf, vec![Cf::Export { ty: 0, base: 0, gpr: 0, sel: [0, 1, 2, 3], burst: 1 }]);
    // Assemblé à la main d'après le manuel : MULADD R127.x, R1.z, C2.x, PV0.x puis MUL ____, R1.w, C3.x.
    let alu = |g: &Group| (g.ops[0].op, g.ops[0].dst, g.ops[0].src[0].sel, g.ops[0].src[0].chan, g.ops[0].src[1].sel);
    let w = [0x0000_0002, 0xA004_0000, 0, 0, 0x8020_6C01 & !0 | 0, 0x0000_0080, 0x0020_4801 | 0x8000_0000, 0x0FE2_00FE];
    let p = decode(&w, false);
    let Cf::Alu { groups, push, .. } = &p.cf[0] else { panic!() };
    assert!(!push && groups.len() == 2);
    assert_eq!(alu(&groups[0]), (1, 0, 1, 3, 259));
    assert_eq!(alu(&groups[1]), (OP3 + 0x10, 127, 1, 2, 258));
    assert_eq!((groups[1].ops[0].src[2].sel, groups[0].ops[0].write), (254, false));
}

/// Valeurs calculées à la main d'après le manuel.
#[test]
fn valeurs_connues() {
    use super::interp::*;
    let f = |v: f32| v.to_bits();
    assert_eq!(alu(1, f(0.0), f(f32::INFINITY), 0), 0);
    assert!(f32::from_bits(alu(2, f(0.0), f(f32::INFINITY), 0)).is_nan());
    assert_eq!(alu(0x10, f(-1.25), 0, 0), f(0.75));
    assert_eq!(alu(0x13, f(2.5), 0, 0), f(2.0));
    assert_eq!(alu(0x62, 0, 0, 0), f(f32::MIN));
    assert_eq!(alu(0x64, 0, 0, 0), f(f32::MAX));
    assert_eq!(alu(0x65, 0, 0, 0), 0);
    assert_eq!(alu(0x63, f(8.0), 0, 0), f(3.0));
    assert_eq!(alu(0x61, f(-2.0), 0, 0), f(0.25));
    assert_eq!(alu(0x69, f(4.0), 0, 0), f(0.5));
    assert_eq!(alu(0x1018, f(0.0), 5, 6), 5);
    assert_eq!(alu(0x1012, f(2.0), f(3.0), f(1.0)), f(28.0));
    assert_eq!(math(0x16, f(-0.5), 0) as i32, -1);
    assert_eq!(math(0x15, f(1.6), 0), 2);
    assert_eq!(math(0x16, f(300.0), 0) as i32, -256);
    assert_eq!(math(0x6B, f(-3.7), 0) as i32, -3);
    assert_eq!(math(0x6E, f(std::f32::consts::FRAC_PI_2), 0), f(1.0));
    assert_eq!(cube(1.0, 0.2, 0.1), [-0.2, -0.1, 2.0, 0.0]);
    assert_eq!(cube(0.1, -2.0, 0.5), [-0.5, 0.1, -4.0, 3.0]);
    assert_eq!(cube(0.3, 0.2, -1.0), [-0.2, -0.3, -2.0, 5.0]);
}

/// Les fonctions transcendantes en arithmétique seule (identiques sur toutes les machines) contre celles de l'appareil.
#[test]
fn transcendantes() {
    let mut r = Rng(0x51);
    let mut worst = [0f64; 4];
    for _ in 0..200_000 {
        let x = (r.below(2_000_000) as f64 - 1_000_000.0) / 50_000.0;
        let y = (r.below(1_000_000) as f64 + 1.0) / 1000.0;
        for (i, (a, b)) in [(super::super::fmath::sin(x), x.sin()), (super::super::fmath::cos(x), x.cos()), (super::super::fmath::exp2(x), x.exp2()), (super::super::fmath::log2(y), y.log2())].into_iter().enumerate() {
            worst[i] = worst[i].max((a - b).abs() / b.abs().max(1.0));
        }
    }
    eprintln!("écarts {worst:?}");
    assert!(worst.iter().all(|&w| w < 1e-12));
}

#[test]
fn traduction_arm64() {
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    for (k, v) in [("opt_level", "speed"), ("enable_probestack", "false"), ("preserve_frame_pointers", "true")] {
        flags.set(k, v).unwrap();
    }
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(flags)).unwrap();
    let mut r = Rng(0xA64);
    let mut bytes = 0;
    for round in 0..60 {
        let mut p = Program { gprs: 128, rel_gpr: round % 3 == 0, kill: true, ..Program::default() };
        rnd_body(&mut r, round % 3 == 0, 0, false, &mut p.cf);
        let f = jit::build(&*isa, &p, &mut Vec::new());
        let mut ctx = cranelift_codegen::Context::for_function(f);
        let c = ctx.compile(&*isa, &mut Default::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
        assert!(c.buffer.relocs().is_empty());
        bytes += c.code_buffer().len();
    }
    eprintln!("ARM64 : {bytes} octets");
}

/// Les formats de sommets traités à part rendent les mêmes bits que le chemin général.
#[test]
fn sommets_courants() {
    let mut s = 0x1234_5678_9ABC_DEF1u64;
    for _ in 0..200_000 {
        let p: [u8; 16] = std::array::from_fn(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        });
        for (fmt, n) in [(30, 8), (48, 12), (35, 16), (26, 4)] {
            for (num, signed) in [(0, false), (0, true), (1, false), (2, false), (2, true)] {
                let (a, b) = (super::vertex_element(&p[..n], fmt, num, signed, 2), super::vertex_element_any(&p[..n], fmt, num, signed, 2));
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "format {fmt}, type {num}, signé {signed}");
            }
        }
    }
}
