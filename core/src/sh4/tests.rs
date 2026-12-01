//! Essais du SH-4 : vecteurs SingleStepTests/sh4 (licence MIT, dossier donné par SST_SH4) pour l'interpréteur
//! et le code traduit, puis programmes au hasard, traduits et interprétés.
use std::collections::BTreeMap;

use super::cpu::*;
use super::decode::decode;
use super::engine::{diff, Engine, RAM_SIZE};
use super::recomp::{self, Code, Mode};

/// Mémoire hors de la RAM : octets écrits, sinon un contenu tiré de l'adresse.
struct World {
    bytes: BTreeMap<u32, u8>,
    bursts: Vec<(u32, [u32; 8])>,
}
fn byte(a: u32) -> u8 {
    (a.wrapping_mul(0x9E37_79B9) >> 21) as u8
}
unsafe extern "C" fn rd(c: *mut Cpu, a: u32, size: u32) -> u32 {
    let c = unsafe { &mut *c };
    let w = unsafe { &*(c.owner as *const World) };
    (0..size).fold(0, |v, i| {
        let x = a.wrapping_add(i);
        let b = if a & 0x1C00_0000 == 0x0C00_0000 { unsafe { *c.ram.add((a & 0xFF_FFFF) as usize + i as usize) } } else { *w.bytes.get(&x).unwrap_or(&byte(x)) };
        v | (b as u32) << (8 * i)
    })
}
unsafe extern "C" fn wr(c: *mut Cpu, a: u32, v: u32, size: u32) {
    let c = unsafe { &mut *c };
    let w = unsafe { &mut *(c.owner as *mut World) };
    if a >> 26 == 0x38 && size == 4 {
        c.sq[(a >> 2 & 15) as usize] = v;
        return;
    }
    for i in 0..size {
        let b = (v >> (8 * i)) as u8;
        if a & 0x1C00_0000 == 0x0C00_0000 {
            unsafe { *c.ram.add((a & 0xFF_FFFF) as usize + i as usize) = b };
        } else {
            w.bytes.insert(a.wrapping_add(i), b);
        }
    }
}
unsafe extern "C" fn burst(c: *mut Cpu, a: u32, q: *const u32) {
    let w = unsafe { &mut *((*c).owner as *mut World) };
    w.bursts.push((a, std::array::from_fn(|i| unsafe { *q.add(i) })));
}

struct Rig {
    e: Box<Engine>,
    world: Box<World>,
    ram: Vec<u8>,
}
fn rig() -> Rig {
    let mut ram = vec![0u8; RAM_SIZE + 64];
    let mut world = Box::new(World { bytes: BTreeMap::new(), bursts: Vec::new() });
    let mut e = Engine::new(ram.as_mut_ptr(), (std::ptr::null(), 0), None, rd, wr, burst).unwrap();
    e.cpu.owner = &mut *world as *mut World as usize;
    Rig { e, world, ram }
}

struct Ops(u32, [u16; 5]);
impl Code for Ops {
    fn word(&self, pc: u32) -> Option<u16> {
        let i = pc.wrapping_sub(self.0) / 2;
        Some(self.1[if i < 4 { i as usize } else { 4 }])
    }
    fn literal(&self, _: u32) -> Option<u32> {
        None
    }
}

/// Flottants égaux à l'arrondi près (la référence des vecteurs est un autre émulateur).
fn close(a: u32, b: u32) -> bool {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    a == b || (x.is_nan() && y.is_nan()) || (x == y) || ((x - y).abs() <= x.abs().max(y.abs()) * 1e-6)
}

#[test]
fn sst() {
    let Ok(dir) = std::env::var("SST_SH4") else { return };
    let only = std::env::var("SST_ONLY").unwrap_or_default();
    let max_jit: usize = std::env::var("SST_JIT").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let mut g = rig();
    g.e.cpu.lenient = true;
    let tramp = {
        let f = recomp::trampoline(&*g.e.jit.isa);
        g.e.jit.compile_code(1, f).unwrap().0 as usize
    };
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    names.sort();
    let (mut total, mut bad, mut jit, mut badj, mut clashes, mut excluded, mut user_sr) = (0, 0, 0, 0, 0, 0, false);
    for p in &names {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        if !name.contains(&only) {
            continue;
        }
        let d = std::fs::read(p).unwrap();
        let u32_at = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
        let (mut at, mut k, mut fb, mut fj) = (0, 0, 0, 0);
        while at + 4 < d.len() {
            let size = u32_at(at) as usize;
            let state = |at: usize| (u32_at(at) as usize, std::array::from_fn::<u32, 69, _>(|i| u32_at(at + 8 + 4 * i)));
            let (s1, b) = state(at + 4);
            let (s2, a) = state(at + 4 + s1);
            let cy = at + 4 + s1 + s2 + 12;
            let o5 = at + 4 + s1 + s2 + u32_at(at + 4 + s1 + s2) as usize + 8;
            let ops: [u16; 5] = std::array::from_fn(|i| u32_at(o5 + 4 * i) as u16);
            at += size;
            let load = |v: &[u32; 69]| {
                let mut s = g.e.cpu.s.clone();
                s.r.copy_from_slice(&v[..16]);
                s.rb.copy_from_slice(&v[16..24]);
                // La banque courante est rangée en second.
                let (x, y) = (40, 24);
                s.fr.copy_from_slice(&v[x..x + 16]);
                s.xf.copy_from_slice(&v[y..y + 16]);
                (s.pc, s.gbr, s.ssr, s.spc, s.vbr, s.sgr, s.dbr) = (v[56], v[57], v[59], v[60], v[61], v[62], v[63]);
                (s.macl, s.mach, s.pr, s.fpscr, s.fpul) = (v[64], v[65], v[66], v[67] & FPSCR_MASK, v[68]);
                s.sr = v[58] & 0x7000_80F2;
                (s.t, s.q, s.m) = (v[58] & 1, v[58] >> 8 & 1, v[58] >> 9 & 1);
                s
            };
            let (before, mut want) = (load(&b), load(&a));
            // Écarts connus de la référence (Reicast), contraires au manuel du SH7750 ou hors de ce qu'il définit :
            let bits = &name[..16];
            let skip = match bits {
                // SLEEP, TRAPA : la référence continue ; RTE : créneau exécuté avant le changement de banque.
                "0000000000011011" | "11000011iiiiiiii" => true,
                "0000000000101011" => Regs::bank(before.sr) != Regs::bank(before.ssr),
                // DIV1 Rn,Rn : le manuel lit le diviseur avant le décalage.
                "0011nnnnmmmm0100" => ops[1] >> 8 & 15 == ops[1] >> 4 & 15,
                // FCNVDS et FCNVSD avec PR = 0 : non défini.
                "1111mmm010111101" | "1111nnn010101101" => true,
                // FTRC : dépassement positif arrondi à 7FFFFF80.
                "1111mmmm00111101" => want.fpul == 0x7FFF_FF80,
                _ => false,
            };
            if skip {
                excluded += 1;
                k += 1;
                continue;
            }
            // LDC SR : la référence efface RB en mode utilisateur ; SSR : bits inexistants gardés.
            if matches!(bits, "0100mmmm00000111" | "0100mmmm00001110" | "0000000000101011") && want.sr & SR_MD == 0 {
                user_sr = true;
            } else {
                user_sr = false;
            }
            if matches!(bits, "0100mmmm00110111" | "0100mmmm00111110") {
                want.ssr &= 0x7000_83F3;
            }
            let mut reads: Vec<(u32, u32, u64)> = Vec::new();
            let mut writes: Vec<(u32, u32, u64)> = Vec::new();
            for c in 0..4 {
                let o = cy + 44 * c;
                let u64_at = |i: usize| u32_at(i) as u64 | (u32_at(i + 4) as u64) << 32;
                if u32_at(o) & 1 != 0 {
                    reads.push((u32_at(o + 28), u32_at(o + 40), u64_at(o + 32)));
                }
                if u32_at(o) & 2 != 0 {
                    writes.push((u32_at(o + 12), u32_at(o + 24), u64_at(o + 16)));
                }
            }
            // Lecture et écriture qui se recouvrent : la valeur lue est celle du vecteur, l'ordre suffit.
            let put = |g: &mut Rig| {
                g.world.bytes.clear();
                for &(a, n, v) in &reads {
                    for i in 0..n {
                        unsafe { wr(&mut *g.e.cpu, a.wrapping_add(i), (v >> (8 * i)) as u32 & 0xFF, 1) };
                    }
                }
            };
            let fails = |g: &mut Rig| -> Vec<String> {
                let s = &g.e.cpu.s;
                let mut e = Vec::new();
                let (x, mut y) = (s.clone(), want.clone());
                if user_sr {
                    y.sr |= x.sr & SR_RB;
                }
                let same: Vec<bool> = (0..16).map(|i| close(x.fr[i], y.fr[i])).collect();
                for i in 0..16 {
                    if same[i] {
                        y.fr[i] = x.fr[i];
                    } else {
                        e.push(format!("fr{i} {:08x} au lieu de {:08x}", x.fr[i], y.fr[i]));
                        y.fr[i] = x.fr[i];
                    }
                }
                // Double : la paire se compare en 64 bits.
                if x.fpscr & FPSCR_PR != 0 && !e.is_empty() {
                    let ok = (0..16).step_by(2).all(|i| {
                        let (p, q) = (x.dr(i), want.dr(i));
                        p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()) || p == q || (p - q).abs() <= p.abs().max(q.abs()) * 1e-14
                    });
                    if ok {
                        e.clear();
                    }
                }
                if let Some(d) = diff(&x, &y) {
                    e.push(d);
                }
                for &(a, n, v) in &writes {
                    let mut got = 0u64;
                    for i in 0..n {
                        let w = unsafe { rd(&mut *g.e.cpu, a.wrapping_add(i), 1) };
                        let w = if a >> 26 == 0x38 && n >= 4 { g.e.cpu.sq[(a.wrapping_add(i) >> 2 & 15) as usize] >> (8 * (a.wrapping_add(i) & 3)) & 0xFF } else { w };
                        got |= (w as u64) << (8 * i);
                    }
                    let m = if n >= 8 { !0 } else { (1u64 << (8 * n)) - 1 };
                    if got != v & m {
                        e.push(format!("[{a:08x}] {got:x} au lieu de {:x}", v & m));
                    }
                }
                e
            };
            // Adresses non alignées dans les files d'attente : propres à la mémoire plate de la référence.
            if writes.iter().any(|w| w.0 >> 26 == 0x38 && w.0 & (w.1 - 1) != 0) {
                clashes += 1;
                k += 1;
                continue;
            }
            total += 1;
            put(&mut g);
            g.e.cpu.s = before.clone();
            g.e.cpu.special = false;
            set_host_fp(before.fpscr & 3 == 1, before.fpscr & 0x4_0000 != 0);
            let code = Ops(before.pc, ops);
            let mut n = 0;
            while n < 4 {
                n += g.e.cpu.step(&|_, a| Ok(code.word(a).unwrap()));
                g.e.cpu.special = false;
            }
            let e = fails(&mut g);
            set_host_fp(false, false);
            if !e.is_empty() {
                bad += 1;
                fb += 1;
                if fb == 1 {
                    println!("  {name} n° {k} interprété : {}", e.join(", "));
                }
            } else if k < max_jit {
                jit += 1;
                put(&mut g);
                g.e.cpu.s = before.clone();
                let mut n = 0;
                while n < 4 {
                    let s = &g.e.cpu.s;
                    let mode = Mode { pr: s.fpscr & FPSCR_PR != 0, sz: s.fpscr & FPSCR_SZ != 0, special: false, verify: false, single: true, fold: false, limit: 4 - n };
                    let r = recomp::discover(&code, s.pc, mode).unwrap();
                    let f = recomp::build(&*g.e.jit.isa, &code, &r, mode);
                    let (f, _) = g.e.jit.compile_code(2, f).unwrap();
                    g.e.cpu.left = 1000;
                    g.e.cpu.host_fp();
                    let pc = g.e.cpu.s.pc;
                    unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Cpu, usize, u32)>(tramp)(&mut *g.e.cpu, f as usize, pc) };
                    n += r.instructions;
                    g.e.cpu.special = false;
                }
                let e = fails(&mut g);
                set_host_fp(false, false);
                if !e.is_empty() {
                    badj += 1;
                    fj += 1;
                    if fj == 1 {
                        println!("  {name} n° {k} traduit : {}", e.join(", "));
                    }
                }
            }
            k += 1;
        }
        if fb + fj > 0 {
            println!("  {name} : {fb} interprétés et {fj} traduits différents");
        }
    }
    println!("SST sh4 : {} fichiers, {total} vecteurs, {bad} différents ; traduits {jit}, {badj} différents ; {clashes} inutilisables, {excluded} exclus", names.len());
    assert!(std::env::var("SST_STRICT").is_err() || bad + badj == 0);
}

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
    fn pick(&mut self, l: &[u32]) -> u32 {
        l[self.below(l.len() as u32) as usize]
    }
}

const CODE: u32 = 0x8C01_0000;
const DATA: u32 = 0x8C40_0000;
const STOP: u32 = 0x8C00_8000;

/// Instruction au hasard. r8-r14 : adresses, jamais écrites ; r15 : pile, jamais écrite non plus.
fn random_op(r: &mut Rng, kind: u32, pr: bool, env: Env) -> Vec<u16> {
    let g = |r: &mut Rng| r.below(8);
    let any = |r: &mut Rng| r.below(16);
    let p = |r: &mut Rng| 8 + r.below(6);
    let one = |v: u32| vec![v as u16];
    // VBR n'est changé que par les essais sans exception.
    if kind == 3 && env != Env::Normal && r.below(4) != 0 {
        return vec![(r.pick(&[0x400A, 0x401A, 0x402A, 0x405A, 0x403E, 0x404E, 0x40FA, 0x408E]) | any(r) << 8) as u16];
    }
    match kind {
        3 if env != Env::Normal => vec![0x0009],
        // Entiers
        0 => {
            let (n, m) = (g(r) << 8, any(r) << 4);
            let k = r.pick(&[0x2007, 0x2008, 0x2009, 0x200A, 0x200B, 0x200C, 0x200D, 0x3000, 0x3002, 0x3003, 0x3004, 0x3006, 0x3007, 0x3008, 0x300A, 0x300B, 0x300C, 0x300E, 0x300F, 0x6003, 0x6007, 0x6008, 0x6009, 0x600A, 0x600B, 0x600C, 0x600D, 0x600E, 0x600F, 0x400C, 0x400D, 0x3004]);
            one(k | n | m)
        }
        1 => {
            let n = g(r) << 8;
            match r.below(4) {
                0 => one(r.pick(&[0x7000, 0xE000]) | n | r.below(256)),
                1 => one(r.pick(&[0xC800, 0xC900, 0xCA00, 0xCB00, 0x8800]) | r.below(256)),
                _ => one(r.pick(&[0x4000, 0x4010, 0x4020, 0x4001, 0x4011, 0x4021, 0x4004, 0x4005, 0x4015, 0x4024, 0x4025, 0x4008, 0x4018, 0x4028, 0x4009, 0x4019, 0x4029, 0x0029]) | n),
            }
        }
        2 => match r.below(3) {
            0 => one(r.pick(&[0x0007, 0x200E, 0x200F, 0x300D, 0x3005]) | any(r) << 8 | any(r) << 4),
            1 => one(r.pick(&[0x0008, 0x0018, 0x0028, 0x0048, 0x0058, 0x0009, 0x0019])),
            _ => one(r.pick(&[0x000A, 0x001A, 0x002A, 0x005A, 0x0012, 0x0022, 0x0032, 0x0042, 0x003A, 0x00FA, 0x0082, 0x00F2, 0x0002, 0x006A]) | g(r) << 8),
        },
        3 => one(r.pick(&[0x400A, 0x401A, 0x402A, 0x405A, 0x402E, 0x403E, 0x404E, 0x40FA, 0x408E, 0x40BE, 0x40FE]) | any(r) << 8),
        // Mémoire
        4 => {
            let (a, v) = (p(r), any(r));
            let w = g(r);
            match r.below(8) {
                0 => one(0x2000 | a << 8 | v << 4 | r.below(3)),
                1 => one(0x6000 | w << 8 | a << 4 | r.below(3)),
                2 => one(0x1000 | a << 8 | v << 4 | r.below(16)),
                3 => one(0x5000 | w << 8 | a << 4 | r.below(16)),
                4 => one(r.pick(&[0x8000, 0x8100, 0x8400, 0x8500]) | a << 4 | r.below(16)),
                5 => one(r.pick(&[0xC000, 0xC100, 0xC200, 0xC400, 0xC500, 0xC600]) | r.below(64)),
                // Indexé : index petit et pair.
                6 => vec![(0xE000 | r.below(16) * 4) as u16, (0x0004 | a << 8 | v << 4 | r.below(3)) as u16, (0x000C | w << 8 | a << 4 | r.below(3)) as u16],
                _ => vec![(0xE000 | r.below(64)) as u16, (r.pick(&[0xCC00, 0xCD00, 0xCE00, 0xCF00]) | r.below(256)) as u16],
            }
        }
        // Mémoire avec mise à jour : copie de l'adresse d'abord.
        5 => {
            let (a, t, v) = (p(r), r.below(8), any(r));
            let mv = (0x6003 | t << 8 | a << 4) as u16;
            let op = match r.below(6) {
                0 => 0x2004 | t << 8 | v << 4 | r.below(3),
                1 => 0x6004 | g(r) << 8 | t << 4 | r.below(3),
                2 => r.pick(&[0x4002, 0x4012, 0x4022, 0x4052, 0x4062, 0x4003, 0x4013, 0x4023, 0x4033, 0x4043, 0x4032, 0x40F2, 0x4083, 0x40F3]) | t << 8,
                3 => r.pick(&[0x4006, 0x4016, 0x4026, 0x4056, 0x4016, 0x4037, 0x4047, 0x40F6, 0x4087, 0x40E7]) | t << 8,
                4 => r.pick(&[0x401B, 0x00C3, 0x0093, 0x00A3, 0x00B3]) | a << 8,
                _ => {
                    let u = (t + 1) & 7;
                    let mv2 = (0x6003 | u << 8 | p(r) << 4) as u16;
                    return vec![mv, mv2, (r.pick(&[0x000F, 0x400F]) | t << 8 | u << 4) as u16];
                }
            };
            vec![mv, op as u16]
        }
        // Flottants
        6 => {
            let e = |r: &mut Rng| if pr { r.below(8) * 2 } else { r.below(16) };
            let (n, m) = (e(r) << 8, e(r) << 4);
            match r.below(4) {
                0 | 1 => one(r.pick(&[0xF000, 0xF001, 0xF002, 0xF003, 0xF004, 0xF005]) | n | m),
                2 => one(r.pick(&[0xF02D, 0xF03D, 0xF04D, 0xF05D, 0xF06D]) | n),
                _ if pr => one(r.pick(&[0xF0AD, 0xF0BD]) | n),
                _ => one(r.pick(&[0xF00E, 0xF07D, 0xF08D, 0xF09D, 0xF00E, 0xF06D]) | n | if r.below(2) == 0 { 0 } else { 0 }),
            }
        }
        7 => one(match r.below(6) {
            0 => 0xF00E | r.below(16) << 8 | r.below(16) << 4,
            1 => 0xF0ED | r.below(16) << 8,
            2 => 0xF1FD | r.below(4) << 10,
            3 => 0xF0FD | r.below(8) << 9,
            4 => 0xF00D | r.below(2) << 4 | r.below(16) << 8,
            _ => 0xF07D | r.below(16) << 8,
        }),
        // Transferts de flottants
        8 => {
            let (a, v) = (p(r), any(r));
            match r.below(6) {
                0 => one(0xF008 | v << 8 | a << 4),
                1 => one(0xF00A | a << 8 | v << 4),
                2 => one(0xF00C | v << 8 | any(r) << 4),
                3 => vec![(0xE000 | r.below(8) * 8) as u16, (0xF006 | v << 8 | a << 4) as u16, (0xF007 | a << 8 | any(r) << 4) as u16],
                4 => vec![(0x6003 | a << 4) as u16 | (r.below(8) << 8) as u16],
                _ => {
                    let t = r.below(8);
                    vec![(0x6003 | t << 8 | a << 4) as u16, if r.below(2) == 0 { (0xF009 | v << 8 | t << 4) as u16 } else { (0xF00B | t << 8 | v << 4) as u16 }]
                }
            }
        }
        9 => one(if r.below(2) == 0 { 0xF3FD } else { 0xFBFD }),
        // PREF et littéraux
        _ => match r.below(3) {
            0 => one(0x0083 | p(r) << 8),
            1 => one(0x9000 | g(r) << 8 | r.below(32)),
            _ => one(r.pick(&[0xD000, 0xC700]) | g(r) << 8 & 0xF00 * (1) | r.below(16)),
        },
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Env {
    Normal,
    Fd,
    User,
    Mmu,
}

/// Programmes au hasard : traduits (une région avec ses sauts) et interprétés.
fn run_random(seed: u64, rounds: u32, kinds: &[u32], env: Env) -> u32 {
    let mut g = rig();
    let mut r = Rng(seed);
    let mut compared = 0;
    for round in 0..rounds {
        let pr = kinds.contains(&6) && r.below(3) == 0;
        let n = 1 + r.below(20);
        let mut words: Vec<u16> = Vec::new();
        let mut marks: Vec<usize> = Vec::new();
        for _ in 0..n {
            let k = r.pick(kinds);
            if pr && k == 7 {
                continue;
            }
            marks.push(words.len());
            let ops = random_op(&mut r, k, pr, env);
            // Parfois un branchement en avant, dont le créneau est l'instruction.
            let fpscr = |w: &u16| matches!(decode(*w).op, super::decode::Op::Ldc(super::decode::Sys::Fpscr) | super::decode::Op::LdcL(super::decode::Sys::Fpscr));
            if r.below(5) == 0 && ops.len() == 1 && !decode(ops[0]).slot_illegal() && !fpscr(&ops[0]) {
                words.push((r.pick(&[0x8900, 0x8B00, 0x8D00, 0x8F00, 0xA000, 0xB000]) | 0x0F0F) as u16);
            }
            words.extend(ops);
        }
        marks.push(words.len());
        let end = words.len();
        for i in 0..end {
            if words[i] & 0xFF == 0x0F && words[i] & 0xF00 == 0xF00 || words[i] == 0xAF0F || words[i] == 0xBF0F {
                // Cible : une instruction plus loin.
                let after: Vec<usize> = marks.iter().copied().filter(|&m| m >= i + 2).collect();
                if after.is_empty() {
                    words[i] = 0x0009;
                    continue;
                }
                let t = after[r.below(after.len() as u32) as usize] - (i + 2);
                words[i] = match words[i] & 0xF000 {
                    0xA000 => 0xA000 | t as u16,
                    0xB000 => 0xB000 | t as u16,
                    // 8Fxx : le choix se refait parmi les quatre conditionnels.
                    0x8000 => [0x8900u16, 0x8B00, 0x8D00, 0x8F00][r.below(4) as usize] | t as u16,
                    _ => words[i],
                };
            }
        }
        // Retour : jmp @r14 (arrêt).
        words.extend([0x4E2B, 0x0009, 0x0009, 0x0009]);
        let base = if env == Env::Mmu || env == Env::User { 0x0C01_0000 + (round % 64) * 0x1000 } else { CODE + (round % 64) * 0x1000 };
        for i in 0..0x400usize {
            let w = words.get(i).copied().unwrap_or(0x0009 + (i as u16 & 1) * 0x10);
            g.ram[(base & 0xFF_FFFF) as usize + 2 * i..][..2].copy_from_slice(&w.to_le_bytes());
        }
        // Arrêt : SLEEP, aussi aux vecteurs d'exception.
        for a in [STOP, STOP + 0x100, STOP + 0x400, STOP + 0x600] {
            g.ram[(a & 0xFF_FFFF) as usize..][..2].copy_from_slice(&0x001Bu16.to_le_bytes());
        }
        let mut s = g.e.cpu.s.clone();
        let special = r.below(3) == 0;
        let val = |r: &mut Rng| match r.below(8) {
            0 => r.pick(&[0, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x1234, 0x8040_0000, 0xFFFF_FFFF, 0x7FFF_FFFF, 1]),
            1 => r.below(64),
            2..=5 => ((r.below(4000) as f32 - 2000.0) / 64.0).to_bits(),
            _ if special => r.next(),
            _ => 0x3FF0_0000 | r.next() & 0x000F_FFFF,
        };
        for i in 0..16 {
            s.r[i] = val(&mut r);
            s.fr[i] = val(&mut r);
            s.xf[i] = val(&mut r);
            if i < 8 {
                s.rb[i] = val(&mut r);
            }
        }
        for i in 8..14 {
            s.r[i] = match env {
                Env::Normal | Env::Fd => r.pick(&[DATA, DATA + 0x200, 0xE000_0000, 0xE200_0020, 0xA500_0100, 0x0C40_0400, 0xAC40_0100]),
                Env::User => r.pick(&[0x0C40_0000, 0x0C40_0200, 0xE000_0020, 0x0C40_0101, 0x8C40_0000]),
                Env::Mmu => r.pick(&[0x0C40_0000, 0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0100, 0x0C40_0302, 0x8C40_0000, 0xE000_0000]),
            };
        }
        s.r[14] = if env == Env::User || env == Env::Mmu { STOP & 0x1FFF_FFFF } else { STOP };
        s.r[15] = DATA + 0x800;
        s.gbr = if env == Env::Normal || env == Env::Fd { r.pick(&[DATA + 0x100, 0xA600_0000]) } else { 0x0C40_0100 };
        (s.pr, s.mach, s.macl, s.fpul) = (r.next(), val(&mut r), val(&mut r), val(&mut r));
        (s.t, s.m, s.q) = (r.below(2), r.below(2), r.below(2));
        (s.ssr, s.spc, s.sgr, s.dbr, s.vbr) = (r.next() & 0x7000_83F3, r.next(), r.next(), r.next(), STOP);
        s.sr = SR_MD | 0xF0 | r.below(2) << 1 | r.below(2) << 29;
        s.fpscr = 0x4_0000 | r.below(2) | if pr { FPSCR_PR } else { 0 } | r.below(2) << 20 | r.below(2) << 21;
        s.pc = base;
        let c = &mut g.e.cpu;
        c.mmu.mmucr = 0;
        c.mmu.pteh = 5;
        c.mmu.qacr = [0x10, 0x10];
        match env {
            Env::Normal => {}
            Env::Fd => s.sr |= if r.below(2) == 0 { SR_FD } else { 0 },
            Env::User => {
                // Mode utilisateur : banque 0.
                s.sr &= !(SR_MD | SR_RB);
            }
            Env::Mmu => {
                c.mmu.mmucr = 1 | r.below(2) << 8;
                if r.below(2) == 0 {
                    s.sr &= !(SR_MD | SR_RB);
                }
                c.mmu.utlb = [Tlb::default(); 64];
                // (adresse virtuelle, physique, droits, modifiée, taille)
                let list = [(0x0C00_0000u32, 0x0C00_0000u32, 3u32, 1u32, 3u32), (0x0C40_0000, 0x0C40_0000, 3, 1, 3), (0x1000_0000, 0x0C41_0000, 3, 0, 1), (0x2000_0000, 0x0C42_0000, 2, 1, 1), (0x3000_0000, 0x0C43_0000, 1, 1, 0), (0xE000_0000, 0x1000_0000, 3, 1, 3)];
                for (k, &(va, pa, pr, d, sz)) in list.iter().enumerate() {
                    if k < 2 || r.below(4) != 0 {
                        let asid = if k >= 2 && r.below(4) == 0 { 9 } else { 5 };
                        c.mmu.utlb[k * 3] = Tlb { hi: va | asid, lo: pa | 0x100 | pr << 5 | d << 2 | (sz & 1) << 4 | (sz & 2) << 6, assist: 0 };
                    }
                }
            }
        }
        let data: Vec<u8> = (0..0x1000).flat_map(|_| val(&mut r).to_le_bytes()).take(0x1000).collect();
        let start_sq: [u32; 16] = std::array::from_fn(|_| r.next());
        let mmu = g.e.cpu.mmu.clone();
        let mut out = Vec::new();
        for pass in 0..2 {
            for z in [0x40_0000usize, 0x41_0000, 0x42_0000, 0x43_0000] {
                g.ram[z..z + 0x1000].copy_from_slice(&data);
            }
            g.world.bytes.clear();
            g.world.bursts.clear();
            g.e.forget_all();
            let c = &mut g.e.cpu;
            c.s = s.clone();
            c.mmu = mmu.clone();
            c.sq = start_sq;
            c.sleeping = 0;
            c.left = 5000;
            c.update_special();
            g.e.interp = pass == 1;
            let mut guard = 0;
            while g.e.cpu.sleeping == 0 && guard < 50 {
                g.e.cpu.left = g.e.cpu.left.max(2000);
                g.e.run().unwrap();
                guard += 1;
            }
            let mem: Vec<u8> = [0x40_0000usize, 0x41_0000, 0x42_0000, 0x43_0000].iter().flat_map(|&z| g.ram[z..z + 0x1000].to_vec()).collect();
            let m = &g.e.cpu.mmu;
            out.push((g.e.cpu.s.clone(), g.e.cpu.sq, mem, g.world.bytes.clone(), g.world.bursts.clone(), (m.tea, m.pteh, m.expevt, g.e.cpu.sleeping, guard < 50)));
        }
        let list = words.iter().map(|w| format!("{w:04x}")).collect::<Vec<_>>().join(" ");
        if let Some(d) = diff(&out[0].0, &out[1].0) {
            panic!("{kinds:?} graine {seed:x} tour {round} : {d}\n{list}");
        }
        assert!(out[0].5 == out[1].5, "tour {round} : exceptions {:x?} {:x?}\n{list}", out[0].5, out[1].5);
        assert!(out[0].1 == out[1].1 && out[0].2 == out[1].2 && out[0].3 == out[1].3 && out[0].4 == out[1].4, "{kinds:?} tour {round} : mémoire\n{list}");
        compared += out[0].5 .4 as u32;
    }
    compared
}

#[test]
fn traduit_contre_interprete() {
    let mut n = 0;
    for seed in 1..4u64 {
        for kinds in [&[0u32, 1][..], &[0, 1, 2, 3], &[4, 5, 0], &[6], &[6, 8], &[7, 6, 8], &[8, 9, 6], &[10, 4], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] {
            n += run_random(0x9E37_79B9_7F4A * seed + kinds.len() as u64 * 77 + kinds[0] as u64, 700, kinds, Env::Normal);
        }
    }
    println!("{n} programmes comparés");
}

#[test]
fn traduit_contre_interprete_exceptions() {
    let mut n = 0;
    for seed in 1..3u64 {
        for env in [Env::Fd, Env::User, Env::Mmu] {
            for kinds in [&[0u32, 1, 2, 3][..], &[4, 5, 0], &[8, 6], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] {
                n += run_random(0x1234_5678_9ABC * seed + kinds.len() as u64 * 31 + env as u64 * 7, 700, kinds, env);
            }
        }
    }
    println!("{n} programmes comparés");
}

/// Code modifié par le programme lui-même, et littéral modifié : la traduction est refaite.
#[test]
fn code_modifie() {
    let mut g = rig();
    // mov.w r1,@r2 (réécrit la 1re instruction de la sous-routine) ; jsr @r3 ; nop ; sleep
    let main = [0x2211u16, 0x430B, 0x0009, 0x001B];
    let sub = [0xE001u16, 0x000B, 0x0009];
    for (a, p) in [(0x1_0000, &main[..]), (0x1_1000, &sub[..])] {
        for (i, w) in p.iter().enumerate() {
            g.ram[a + 2 * i..a + 2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
    }
    for v in [0xE001u32, 0xE007, 0xE009, 0xE001] {
        let c = &mut g.e.cpu;
        c.reset();
        c.s.pc = 0x8C01_0000;
        (c.s.r[1], c.s.r[2], c.s.r[3]) = (v, 0x8C01_1000, 0x8C01_1000);
        c.left = 1000;
        g.e.run().unwrap();
        assert_eq!(g.e.cpu.s.r[0], v & 0xFF);
        assert_eq!(g.e.cpu.sleeping, 1);
    }
    assert!(g.e.invalidated > 0);
}

/// Le même code atteint par plusieurs segments (P0, P1, P2).
#[test]
fn segments() {
    let mut g = rig();
    // mova @(0,pc),r0 ; nop ; sleep
    for (i, w) in [0xC700u16, 0x0009, 0x001B].iter().enumerate() {
        g.ram[0x2_0000 + 2 * i..0x2_0002 + 2 * i].copy_from_slice(&w.to_le_bytes());
    }
    for seg in [0x8000_0000u32, 0xA000_0000, 0, 0x8000_0000, 0xA000_0000] {
        g.e.cpu.reset();
        g.e.cpu.s.pc = seg | 0x0C02_0000;
        g.e.cpu.left = 100;
        g.e.run().unwrap();
        assert_eq!((g.e.cpu.sleeping, g.e.cpu.s.r[0]), (1, seg | 0x0C02_0004));
    }
}

struct One(u16);
impl Code for One {
    fn word(&self, pc: u32) -> Option<u16> {
        Some([self.0, 0x0009, 0x000B, 0x0009][(pc >> 1 & 3) as usize])
    }
    fn literal(&self, _: u32) -> Option<u32> {
        Some(0x8C01_0000)
    }
}

/// Les 65536 codes d'instruction, dans chaque mode, se traduisent pour l'ARM64 sans relocalisation.
#[test]
fn arm64() {
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    flags.set("opt_level", "none").unwrap();
    flags.set("enable_probestack", "false").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(flags)).unwrap();
    let mut n = 0;
    for w in 0..=0xFFFFu32 {
        // Les opérandes ne changent pas la forme du code : tous les modes pour un registre sur 16.
        let all = w & 0x0FF0 == 0x0110 || w >> 12 == 15 && w & 0x0F00 <= 0x0300;
        for k in 0..if all { 8 } else { 1 } {
            let mode = Mode { pr: k & 1 != 0, sz: k & 2 != 0, special: k & 4 != 0, verify: false, single: false, fold: true, limit: 8 };
            let c = One(w as u16);
            let r = recomp::discover(&c, 0x8C01_0000, mode).unwrap();
            let f = recomp::build(&*isa, &c, &r, mode);
            let mut ctx = cranelift_codegen::Context::for_function(f);
            let code = ctx.compile(&*isa, &mut cranelift_codegen::control::ControlPlane::default()).unwrap_or_else(|e| panic!("{w:04x} : {:?}", e.inner));
            assert!(code.buffer.relocs().is_empty(), "{w:04x}");
            n += 1;
        }
    }
    println!("{n} traductions ARM64");
}

/// Valeurs limites sur toutes les instructions entières à un ou deux registres (drapeaux compris).
#[test]
fn limites() {
    let mut g = rig();
    const V: [u32; 14] = [0, 1, 2, 31, 32, 0x7F, 0x80, 0xFFFF, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFE0, 0xFFFF_FFFE, 0xFFFF_FFFF];
    let mut ops: Vec<u16> = Vec::new();
    for w in 0..=0xFFFFu32 {
        // Rn = r1, Rm = r2 ou r1.
        let two = matches!(w >> 12, 2 | 3 | 6) || (w >> 12 == 0 && w & 15 == 7) || (w >> 12 == 4 && matches!(w & 15, 12 | 13));
        let one = w >> 12 == 4 && w & 0xF00 == 0x100 && w & 15 <= 9 && !matches!(w & 15, 2 | 3 | 6 | 7);
        if (two && w & 0xF00 == 0x100 && matches!(w >> 4 & 15, 1 | 2)) || one {
            let i = decode(w as u16);
            if i.op != super::decode::Op::Illegal && !matches!(i.op, super::decode::Op::Load(_) | super::decode::Op::LoadInc(_) | super::decode::Op::Store(_) | super::decode::Op::StoreDec(_)) {
                ops.push(w as u16);
            }
        }
    }
    let (mut n, mut first) = (0u32, true);
    for &w in &ops {
        g.e.forget_all();
        for (i, x) in [w, 0x001B].iter().enumerate() {
            g.ram[0x1_0000 + 2 * i..0x1_0002 + 2 * i].copy_from_slice(&x.to_le_bytes());
        }
        for &a in &V {
            for &b in &V {
                for f in 0..8 {
                    let mut out = Vec::new();
                    for pass in 0..2 {
                        let c = &mut g.e.cpu;
                        if first {
                            c.reset();
                            first = false;
                        }
                        let s = &mut c.s;
                        (s.r[1], s.r[2], s.t, s.m, s.q, s.mach, s.macl) = (a, b, f & 1, f >> 1 & 1, f >> 2, 5, 7);
                        s.pc = CODE;
                        c.sleeping = 0;
                        c.left = 100;
                        g.e.interp = pass == 1;
                        g.e.run().unwrap();
                        out.push(g.e.cpu.s.clone());
                    }
                    n += 1;
                    if let Some(d) = diff(&out[0], &out[1]) {
                        panic!("{w:04x} {a:08x} {b:08x} TMQ {f} : {d}");
                    }
                }
            }
        }
    }
    println!("{} instructions, {n} cas", ops.len());
}

/// RTE : le créneau s'exécute avec le SR restauré (banque de registres, T, M, Q).
#[test]
fn retour_exception() {
    let mut g = rig();
    let mut r = Rng(77);
    for round in 0..600u32 {
        let slot = [0x301Cu16, 0x0012, 0x0029, 0x300E, 0x0002, 0xE105, 0x0082][round as usize % 7];
        for (i, w) in [0x312Cu16, 0x002B, slot, 0x0009].iter().enumerate() {
            g.ram[0x1_0000 + 2 * i..0x1_0002 + 2 * i].copy_from_slice(&w.to_le_bytes());
        }
        g.ram[0x8000..0x8002].copy_from_slice(&0x001Bu16.to_le_bytes());
        let mut s = g.e.cpu.s.clone();
        (0..16).for_each(|i| s.r[i] = r.next());
        (0..8).for_each(|i| s.rb[i] = r.next());
        (s.ssr, s.spc, s.pc, s.vbr) = (r.next() & 0x3000_03F3 | SR_MD, STOP, CODE, STOP);
        s.sr = SR_MD | r.next() & 0x2000_00F2;
        let mut out = Vec::new();
        for pass in 0..2 {
            g.e.forget_all();
            let c = &mut g.e.cpu;
            c.s = s.clone();
            (c.sleeping, c.left) = (0, 100);
            c.update_special();
            g.e.interp = pass == 1;
            g.e.run().unwrap();
            out.push(g.e.cpu.s.clone());
        }
        if let Some(d) = diff(&out[0], &out[1]) {
            panic!("tour {round} créneau {slot:04x} : {d}");
        }
    }
}
