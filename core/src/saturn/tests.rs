//! Essais du SH-2 recompilé : programmes au hasard contre la description commune, vecteurs publics, division.
use super::sh2::{self, Ref, RefBus, Sh2, GBR, IMASK, M, MACH, MACL, PR, Q, S, T, VBR};
use super::sh2_recomp as recomp;
use crate::jit::Jit;

/// Mémoire plate de 16 Mo, une page sur deux en accès direct.
struct Flat {
    ram: Vec<u8>,
    log: Vec<u32>,
}
const MASK: u32 = 0xFF_FFFF;

impl Flat {
    fn new() -> Flat {
        Flat { ram: vec![0; 0x100_0010], log: Vec::new() }
    }
    fn set(&mut self, a: u32, v: u8) {
        self.log.push(a & MASK);
        self.ram[(a & MASK) as usize] = v;
    }
    fn clear(&mut self) {
        for a in self.log.drain(..) {
            self.ram[a as usize] = 0;
        }
    }
}
impl RefBus for Flat {
    fn read(&mut self, a: u32, n: u32) -> u32 {
        (0..n).fold(0, |v, i| v << 8 | self.ram[(a.wrapping_add(i) & MASK) as usize] as u32)
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        for i in 0..n {
            self.set(a.wrapping_add(i), (v >> (8 * (n - 1 - i))) as u8);
        }
    }
    fn code(&mut self, a: u32) -> u8 {
        self.ram[(a & MASK) as usize]
    }
}

struct Rig {
    cpu: Box<Sh2>,
    bus: Box<Flat>,
    jit: Jit,
    runs: u32,
}
extern "C" fn t_read(c: *mut Sh2, a: u32, n: u32) -> u32 {
    unsafe { (*((*c).sys as *mut Flat)).read(a, n) }
}
extern "C" fn t_write8(c: *mut Sh2, a: u32, v: u32) {
    unsafe { (*((*c).sys as *mut Flat)).write(a, v & 0xFF, 1) }
}
extern "C" fn t_write16(c: *mut Sh2, a: u32, v: u32) {
    unsafe { (*((*c).sys as *mut Flat)).write(a, v & 0xFFFF, 2) }
}
extern "C" fn t_write32(c: *mut Sh2, a: u32, v: u32) {
    unsafe { (*((*c).sys as *mut Flat)).write(a, v, 4) }
}
extern "C" fn t_exc(c: *mut Sh2, vector: u32, pc: u32) {
    // SAFETY : l'essai possède le processeur et sa mémoire (à la place de la machine).
    unsafe {
        let c = &mut *c;
        let b = &mut *(c.sys as *mut Flat);
        let sr = c.sr();
        let sp = c.r[15].wrapping_sub(4);
        b.write(sp, sr, 4);
        b.write(sp.wrapping_sub(4), pc, 4);
        c.r[15] = sp.wrapping_sub(4);
        c.pc = b.read(c.r[VBR].wrapping_add(vector * 4), 4);
    }
}

impl Rig {
    fn new() -> Rig {
        let mut bus = Box::new(Flat::new());
        let mut cpu = Sh2::new(0);
        cpu.sys = &mut *bus as *mut Flat as *mut super::Sys;
        let mac = cpu.helpers[recomp::H_MAC_SAT];
        cpu.helpers = [t_read as *const () as usize, t_write8 as *const () as usize, t_write16 as *const () as usize, t_write32 as *const () as usize, t_exc as *const () as usize, mac, 0, 0];
        cpu.reads.fill(0);
        cpu.writes.fill(0);
        let p = bus.ram.as_mut_ptr() as usize;
        for page in (0..1usize << 20).step_by(2) {
            let e = (p + ((page << 12) & MASK as usize)).wrapping_sub(page << 12);
            cpu.reads[page] = e;
            cpu.writes[page] = e;
        }
        Rig { cpu, bus, jit: Jit::with_opt(None, 0, "none").unwrap(), runs: 0 }
    }
    fn block(&mut self, limit: usize) -> u32 {
        self.runs += 1;
        if self.runs % 4000 == 0 {
            self.jit = Jit::with_opt(None, 0, "none").unwrap();
        }
        let ram = &self.bus.ram;
        let word = |a: u32| (ram[(a & MASK) as usize] as u16) << 8 | ram[(a.wrapping_add(1) & MASK) as usize] as u16;
        let b = recomp::build(&*self.jit.isa, &word, self.cpu.pc, limit);
        let (f, _) = self.jit.compile_code(0, b.func).unwrap();
        unsafe { f(&mut *self.cpu as *mut Sh2 as *mut u8) & !recomp::IDLE }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

/// Familles d'instructions : toutes y passent, programmes de 1 à 8 instructions.
#[test]
fn random() {
    let mut g = Rng(0x9E37_79B9_7F4A_7C15);
    let mut rig = Rig::new();
    let mut bus = Flat::new();
    let rounds: u32 = std::env::var("SATURN_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(100_000);
    let (mut bad, mut steps, mut loops, mut skipped) = (0u32, 0u32, 0u32, 0u32);
    let mut seen = std::collections::HashSet::new();
    for round in 0..rounds {
        let pc = 0x4000 + (g.next() & 0xFF00);
        let mut r = [0u32; 32];
        for v in &mut r[..16] {
            *v = match g.next() & 3 {
                0 => g.next(),
                1 => g.next() & 0xF_FFFC | 0x10_0000,
                2 => (g.next() as i32 >> 20) as u32,
                _ => [0, 1, u32::MAX, 0x8000_0000, 0x7FFF_FFFF, 0x8000, 0xFFFF_8000, 0x00FF_00FF][g.next() as usize & 7],
            };
        }
        for k in [T, S, Q, M] {
            r[k] = g.next() & 1;
        }
        r[IMASK] = g.next() & 15;
        for k in [GBR, VBR, MACH, MACL, PR] {
            r[k] = g.next();
        }
        // Instructions définies, pas de saut dans un créneau (exception 6, essayée à part).
        let mut prev = 0;
        for i in 0..12u32 {
            let op = loop {
                let mut op = g.next() & 0xFFFF;
                // Familles à encodage étroit (groupe 0, 4) plus fréquentes.
                if g.next() & 3 == 0 {
                    op = op & 0x0FFF | if g.next() & 1 == 0 { 0 } else { 0x4000 };
                }
                // Boucle vers le début du bloc.
                if i == 5 && round % 16 == 7 && !sh2::delayed(prev) {
                    op = 0x8BF9 ^ (g.next() & 1) << 9;
                }
                if sh2::legal(op) && !(sh2::branches(op) && sh2::delayed(prev)) && op != 0x1B {
                    break op;
                }
            };
            prev = op;
            for b in [&mut bus, &mut *rig.bus] {
                b.set(pc + 2 * i, (op >> 8) as u8);
                b.set(pc + 2 * i + 1, op as u8);
            }
        }
        for _ in 0..16 {
            let (a, v) = (0x10_0000 + (g.next() & 0xFF), g.next() as u8);
            for b in [&mut bus, &mut *rig.bus] {
                b.set(a, v);
            }
        }
        rig.cpu.r = r;
        rig.cpu.pc = pc;
        rig.cpu.halted = 0;
        rig.cpu.limit = 40;
        let c = rig.block(1 + (round % 8) as usize);
        let mark = bus.log.len();
        let mut m = Ref::new(&r, pc, &mut bus);
        let mut n = 0;
        while m.cycles < c && n < 200 {
            let p = m.st.pc;
            let op = (m.bus.code(p) as u32) << 8 | m.bus.code(p.wrapping_add(1)) as u32;
            seen.insert(match op >> 12 {
                0 | 4 => op & 0xF0FF,
                2 | 3 | 6 => op & 0xF00F,
                8 | 0xC => op & 0xFF00,
                _ => op & 0xF000,
            });
            m.step();
            n += 1;
        }
        steps += n;
        loops += (n > 8) as u32;
        let (st, cyc) = (m.st.clone(), m.cycles);
        // Programme qui se réécrit ou lit ses propres écritures comme constantes : écarté.
        let own = bus.log[mark..].iter().any(|&a| a >= pc && a < pc + 24 + 1100);
        if own {
            skipped += 1;
        } else {
            let mut t: Vec<u32> = bus.log.clone();
            t.extend(&rig.bus.log);
            let mem = t.iter().find(|&&a| bus.ram[a as usize] != rig.bus.ram[a as usize]);
            if st.r[..26] != rig.cpu.r[..26] || st.pc != rig.cpu.pc || cyc != c || mem.is_some() {
                bad += 1;
                if bad <= 5 {
                    let ops: Vec<String> = (0..12).map(|i| format!("{:02X}{:02X}", bus.ram[(pc + 2 * i) as usize], bus.ram[(pc + 2 * i + 1) as usize])).collect();
                    println!("{} ({n} pas) cycles {cyc}/{c} PC {:X}/{:X} mémoire {mem:X?}\n  {:X?}\n  {:X?}", ops.join(" "), st.pc, rig.cpu.pc, &st.r[..26], &rig.cpu.r[..26]);
                }
            }
        }
        // La mémoire écrite en direct par le code traduit n'est pas au journal : celle de l'interpréteur la couvre.
        let l = bus.log.clone();
        rig.bus.log.extend(l);
        if own {
            rig.bus.ram.copy_from_slice(&bus.ram);
        }
        bus.clear();
        rig.bus.clear();
    }
    println!("SH-2 : {rounds} blocs, {steps} instructions, {} formes différentes exécutées, {loops} blocs avec boucle, {bad} différents, {skipped} écartés (programme qui se réécrit)", seen.len());
    assert_eq!(bad, 0);
}

/// Saut dans un créneau, instruction indéfinie, TRAPA, SLEEP.
#[test]
fn exceptions() {
    let mut rig = Rig::new();
    let run = |rig: &mut Rig, ops: &[u16]| {
        rig.bus.clear();
        for (i, w) in ops.iter().enumerate() {
            rig.bus.set(0x1000 + 2 * i as u32, (w >> 8) as u8);
            rig.bus.set(0x1001 + 2 * i as u32, *w as u8);
        }
        for v in [4u32, 6, 0x21] {
            rig.bus.write(0x8000 + 4 * v, 0x2000 + v * 0x10, 4);
        }
        rig.cpu.r = [0; 32];
        rig.cpu.r[VBR] = 0x8000;
        rig.cpu.r[15] = 0x9000;
        rig.cpu.r[IMASK] = 9;
        rig.cpu.r[T] = 1;
        rig.cpu.pc = 0x1000;
        rig.cpu.halted = 0;
        rig.block(8);
        (rig.cpu.pc, rig.cpu.r[15], rig.bus.read(0x8FFC, 4), rig.bus.read(0x8FF8, 4))
    };
    assert_eq!(run(&mut rig, &[0xFFFF]), (0x2040, 0x8FF8, 0x91, 0x1000));
    assert_eq!(run(&mut rig, &[0x0009, 0xC321]), (0x2210, 0x8FF8, 0x91, 0x1004));
    assert_eq!(run(&mut rig, &[0xA000, 0xA000]), (0x2060, 0x8FF8, 0x91, 0x1000));
    run(&mut rig, &[0x0009, 0x001B]);
    assert_eq!((rig.cpu.halted, rig.cpu.pc), (1, 0x1004));
}

/// Le diviseur câblé contre l'arithmétique exacte, et contre DIV1 pour ses trois pas au débordement.
#[test]
fn divider() {
    let mut g = Rng(0x1357_9BDF_2468_ACE1);
    for _ in 0..200_000 {
        let n = match g.next() & 1 {
            0 => ((g.next() as u64) << 32 | g.next() as u64) as i64,
            _ => g.next() as i32 as i64,
        };
        let d = if g.next() & 1 == 0 { g.next() as i32 } else { (g.next() as i32) >> (g.next() & 31) };
        let exact = if d == 0 { None } else { (n as i128).checked_div(d as i128).filter(|q| *q as i32 as i128 == *q) };
        let (r, q, over) = sh2::divide(n, d, true);
        match exact {
            Some(x) => assert!(!over && q == x as u32 && r == (n as i128 % d as i128) as u32),
            None => {
                assert!(over);
                let s = sh2::divide(n, d, false);
                assert_eq!(s.1, if (n < 0) != (d < 0) { 0x8000_0000 } else { 0x7FFF_FFFF });
            }
        }
    }
}

/// Vecteurs SingleStepTests/sh4 (licence MIT), instructions communes au SH-2, sur le code RECOMPILÉ.
/// SST_SH4 : dossier des fichiers .bin.
#[test]
fn vectors() {
    let Ok(dir) = std::env::var("SST_SH4") else { return };
    let mut rig = Rig::new();
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    names.sort();
    let per: usize = std::env::var("SST_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let (mut files, mut total, mut failed, mut clashes, mut skipped) = (0, 0, 0, 0, 0);
    for p in names {
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        let bits = name.split('_').next().unwrap().to_string();
        if bits.len() != 16 {
            continue;
        }
        let pattern = u32::from_str_radix(&bits.replace(|c| c != '0' && c != '1', "0"), 2).unwrap();
        // SR du SH-4 différent (banques, RB, MD) ; RTE, SLEEP et TRAPA y changent d'autres registres.
        let sr = matches!(pattern, 0x0002 | 0x4003 | 0x4007 | 0x400E | 0x002B | 0x001B | 0xC300);
        // Propres au SH-3 et au SH-4 : la banque de registres garde le bit 7 à 1.
        let bank = matches!(pattern & 0xF08F, 0x0082 | 0x4083 | 0x4087 | 0x408E) || pattern & 0xF00F == 0x400C || pattern & 0xF00F == 0x400D;
        if sr || bank || !sh2::legal(pattern) || bits.starts_with("1111") {
            skipped += 1;
            continue;
        }
        files += 1;
        let d = std::fs::read(&p).unwrap();
        let u = |i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap());
        let (mut at, mut k, mut bad) = (0, 0, 0);
        while at + 4 < d.len() && k < per {
            let size = u(at) as usize;
            let state = |at: usize| (u(at) as usize, std::array::from_fn::<u32, 69, _>(|i| u(at + 8 + 4 * i)));
            let (s1, b) = state(at + 4);
            let (s2, a) = state(at + 4 + s1);
            let cy = at + 4 + s1 + s2 + 12;
            at += size;
            let mut code: std::collections::HashMap<u32, u32> = Default::default();
            let mut clash = false;
            for c in 0..4 {
                let o = cy + 44 * c;
                if u(o) & 4 != 0 {
                    clash |= *code.entry(u(o + 4) & 0xFF_FFFE).or_insert(u(o + 8)) != u(o + 8);
                }
            }
            for c in 0..4 {
                let o = cy + 44 * c;
                for (bit, off) in [(1, 28), (2, 12)] {
                    if u(o) & bit != 0 {
                        clash |= (0..4).any(|i| code.contains_key(&(u(o + off).wrapping_add(i) & 0xFF_FFFE)));
                    }
                }
            }
            if clash {
                clashes += 1;
                continue;
            }
            rig.bus.clear();
            for c in 0..4 {
                let o = cy + 44 * c;
                if u(o) & 1 != 0 {
                    let (ra, n) = (u(o + 28), u(o + 40) as usize);
                    let v = u(o + 32) as u64 | (u(o + 36) as u64) << 32;
                    for i in 0..n {
                        rig.bus.set(ra.wrapping_add(i as u32), (v >> (8 * (n - 1 - i))) as u8);
                    }
                }
            }
            for c in 0..4 {
                let o = cy + 44 * c;
                if u(o) & 4 != 0 {
                    rig.bus.set(u(o + 4), (u(o + 8) >> 8) as u8);
                    rig.bus.set(u(o + 4).wrapping_add(1), u(o + 8) as u8);
                }
            }
            let r = &mut rig.cpu.r;
            *r = [0; 32];
            r[..16].copy_from_slice(&b[..16]);
            (r[GBR], r[VBR], r[MACL], r[MACH], r[PR]) = (b[57], b[61], b[64], b[65], b[66]);
            let sr = b[58];
            (r[T], r[S], r[Q], r[M], r[IMASK]) = (sr & 1, sr >> 1 & 1, sr >> 8 & 1, sr >> 9 & 1, sr >> 4 & 15);
            rig.cpu.pc = b[56];
            rig.cpu.limit = 0;
            let mut n = 0;
            while n < 4 {
                let x = rig.cpu.pc & MASK;
                let op = (rig.bus.ram[x as usize] as u32) << 8 | rig.bus.ram[x as usize + 1] as u32;
                n += 1 + sh2::delayed(op) as u32;
                rig.block(1);
            }
            k += 1;
            total += 1;
            let c = &rig.cpu;
            let flags = c.r[T] | c.r[S] << 1 | c.r[Q] << 8 | c.r[M] << 9;
            let mut ok = c.r[..16] == a[..16] && (c.pc, c.r[GBR], c.r[VBR], c.r[MACL], c.r[MACH], c.r[PR], flags) == (a[56], a[57], a[61], a[64], a[65], a[66], a[58] & 0x303);
            for c in 0..4 {
                let o = cy + 44 * c;
                if u(o) & 2 != 0 {
                    let (wa, n) = (u(o + 12), u(o + 24).min(4));
                    for i in 0..n {
                        let x = (wa.wrapping_add(i) & MASK) as usize;
                        ok &= rig.bus.ram[x] == (u(o + 16) >> (8 * (n - 1 - i))) as u8;
                        rig.bus.log.push(x as u32);
                    }
                }
            }
            if !ok {
                bad += 1;
            }
        }
        if bad > 0 {
            println!("{bits} : {bad}/{k}");
        }
        failed += bad;
    }
    println!("SH-2 recompilé : {files} fichiers ({skipped} écartés : SR ou instructions propres au SH-4), {total} vecteurs ({clashes} contradictoires), {failed} différents");
    assert_eq!(failed, 0);
}

/// Le code traduit se compile aussi pour ARM64, sans relocalisation.
#[test]
fn arm64() {
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::settings::{self, Configurable};
    let mut f = settings::builder();
    f.set("opt_level", "none").unwrap();
    f.set("enable_probestack", "false").unwrap();
    f.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-unknown-linux-gnu").unwrap().finish(settings::Flags::new(f)).unwrap();
    let mut g = Rng(0xABCD_EF12_3456_7891);
    for i in 0..1500 {
        let code: Vec<u16> = (0..64)
            .map(|_| loop {
                let op = g.next() & 0xFFFF;
                if sh2::legal(op) {
                    break op as u16;
                }
            })
            .collect();
        let mut funcs = vec![recomp::build(&*isa, &|a| code[(a >> 1) as usize & 63], 0, 12).func];
        if i % 10 == 0 {
            let mut p = [0u32; 256];
            p.iter_mut().for_each(|v| *v = g.next());
            funcs.push(super::scu_dsp::build(&*isa, &p, 0));
            let mut d = super::scsp_dsp::Dsp::new();
            d.mpro.iter_mut().for_each(|v| *v = (g.next() as u64) << 32 | g.next() as u64);
            funcs.push(super::scsp_dsp::build(&*isa, &d));
        }
        for f in funcs {
            let mut ctx = cranelift_codegen::Context::for_function(f);
            let c = ctx.compile(&*isa, &mut ControlPlane::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
            assert!(c.buffer.relocs().is_empty());
        }
    }
}

/// Musique du disque retrouvée dans le son produit. SATURN_CDDA : « image;secteur;son.wav ».
#[test]
fn cd_audio() {
    let Ok(v) = std::env::var("SATURN_CDDA") else { return };
    let p: Vec<&str> = v.split(';').collect();
    let mut d = crate::psx::disc::Disc::open(p[0].as_ref()).unwrap();
    let lba: i32 = p[1].parse().unwrap();
    let mono = |b: &[u8]| -> Vec<f64> { b.chunks_exact(4).map(|c| i16::from_le_bytes([c[0], c[1]]) as f64 + i16::from_le_bytes([c[2], c[3]]) as f64).collect() };
    // Une seconde, quatre secondes après le début du morceau.
    let mut want = Vec::new();
    for i in 300..375 {
        want.extend(mono(&d.read(lba + i)[..]));
    }
    let wav = mono(&std::fs::read(p[2]).unwrap()[44..]);
    let energy = |s: &[f64]| s.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dot = |at: usize, step: usize| want.iter().zip(&wav[at..]).step_by(step).map(|(a, b)| a * b).sum::<f64>();
    let n = wav.len() - want.len();
    let best = (0..n).map(|k| (dot(k, 37).abs(), k)).fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a }).1;
    let c = dot(best, 1) / (energy(&want) * energy(&wav[best..best + want.len()]));
    println!("musique retrouvée à {:.2} s, corrélation {c:.3}", best as f64 / 44100.0);
}
