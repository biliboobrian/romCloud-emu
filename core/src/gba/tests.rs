//! Essais de la GBA :
//! - temps d'attente : blocs, états et régions tirés au hasard, traduit (formules) contre interprété (bus joué
//!   cycle par cycle), cycles et avance du préchargement compris ;
//! - appels du BIOS : remplacement contre le BIOS de la console (GBA_BIOS = son dossier) ;
//! - code ARM64 produit sans relocalisation.
use super::time::{self, Traced};
use super::*;
use crate::arm::{FIQ, IRQ, USR};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
    }
}

#[derive(Default)]
struct Mem {
    log: Vec<(u32, u32, u32)>,
    data: Vec<(u32, u32)>,
    code: Vec<u32>,
    start: u32,
}
fn value(a: u32, size: u32) -> u32 {
    let v = (a & !3).wrapping_mul(0x9E37_79B1) >> (8 * (a & 3));
    if size == 4 {
        v
    } else {
        v & ((1 << (8 * size)) - 1)
    }
}
impl Bus for Mem {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        self.data.push((a, size));
        value(a, size)
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        self.data.push((a, size));
        self.log.push((a, size, v));
    }
    fn fetch(&mut self, a: u32, thumb: bool) -> u32 {
        self.code[(a.wrapping_sub(self.start) / if thumb { 2 } else { 4 }) as usize]
    }
    fn cp15_read(&mut self, _: &mut Arm, _: u32) -> u32 {
        0
    }
    fn cp15_write(&mut self, _: &mut Arm, _: u32, _: u32) {}
}
impl Traced for Mem {
    fn data(&mut self) -> &mut Vec<(u32, u32)> {
        &mut self.data
    }
}

#[repr(C)]
struct M {
    cpu: Arm,
    log: Vec<(u32, u32, u32)>,
}
extern "C" fn t_read(_: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    value(a & !(size - 1), size)
}
extern "C" fn t_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    unsafe { &mut *(c as *mut M) }.log.push((a & !(size - 1), size, v));
    0
}
extern "C" fn t_ldm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    for i in 0..n {
        unsafe { (*c).tmp[i as usize] = value((a & !3).wrapping_add(4 * i), 4) };
    }
    0
}
extern "C" fn t_stm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    for i in 0..n {
        let v = unsafe { (*c).tmp[i as usize] };
        t_write(c, (a & !3).wrapping_add(4 * i), 4, v);
    }
    0
}

fn random_arm(r: &mut Rng) -> u32 {
    let x = r.next();
    let cond = if r.next() % 3 == 0 { r.next() % 15 } else { 14 };
    cond << 28
        | match r.next() % 12 {
            0..=3 => x & 0x03FF_FFFF,
            4 => x & 0x01FF_FF0F | 0x90,
            5 => x & 0x01FF_FFFF | 0x90,
            6 | 7 => x & 0x03FF_FFFF | 0x0400_0000,
            8 => x & 0x01FF_FFFF | 0x0800_0000,
            9 => 0x0A00_0000 | (x % 8).wrapping_sub(6) & 0xFF_FFFF,
            10 => x & 0x00FF_FFFF | 0x0A00_0000,
            _ => x & 0x01FF_FFEF | 0x0600_0000,
        }
}

/// Régions possibles du code, avec leurs temps.
fn random_timing(r: &mut Rng, thumb: bool) -> (Timing, u32) {
    let waits = |n16: u32, s16: u32| if thumb { (n16, s16) } else { (n16 + s16, 2 * s16) };
    let (n16, s16, rom, prefetch, start) = match r.next() % 8 {
        0 => (1, 1, false, false, 0x0300_0000),
        1 => (3, 3, false, false, 0x0200_0000),
        k => ([5, 4, 3, 9][r.next() as usize % 4], [2, 3, 5, 9][r.next() as usize % 4], true, k & 1 != 0, 0x0800_0000),
    };
    let (n, s) = waits(n16, s16);
    (Timing { n, s, word: n16 + s16, rom, prefetch, rel: r.next() % 3 == 0 }, start)
}

fn differential(thumb: bool, rounds: u32, seed: u64) {
    let mut jit = Jit::with_opt(None, 0, "fast").unwrap();
    let slow = vec![SLOW; 1 << 18];
    let mut rng = Rng(seed);
    let modes = [USR, FIQ, IRQ, SVC, SYS];
    let (mut bad, mut runs, mut covered) = (0, 0u32, [0u32; 4]);
    for round in 0..rounds {
        let n = 1 + rng.next() % 8;
        let code: Vec<u32> = (0..n).map(|_| if thumb { rng.next() & 0xFFFF } else { random_arm(&mut rng) }).collect();
        let (tm, base) = random_timing(&mut rng, thumb);
        let start = base + (rng.next() & 0xFFF) * 4;
        let size = if thumb { 2 } else { 4 };
        let at = if tm.rel { 0x4000_0000 } else { start };
        let rd = |a: u32| code.get((a.wrapping_sub(at) / size) as usize).copied();
        let built = recomp::build_timed(&*jit.isa, &rd, at, thumb, false, None, n as usize, Some(tm));
        let f = jit.compile_code(0, built.func).expect("bloc").0;
        for _ in 0..4 {
            let mut c = Arm::new(false);
            (c.read_map, c.write_map, c.write8_map) = (slow.as_ptr(), slow.as_ptr(), slow.as_ptr());
            c.helpers = [
                t_read as *const () as usize,
                t_write as *const () as usize,
                t_ldm as *const () as usize,
                t_stm as *const () as usize,
                0,
                0,
                recomp::h_psr as *const () as usize,
                recomp::h_user as *const () as usize,
            ];
            for w in c.wait.iter_mut() {
                *w = std::array::from_fn(|_| 1 + (rng.next() % 18) as u8);
            }
            for i in 0..15 {
                c.r[i] = match rng.next() % 3 {
                    0 => rng.next() >> (rng.next() % 32),
                    1 => !0 << (rng.next() % 32),
                    _ => (rng.next() % 16) << 24 | rng.next() & 0xFFF0,
                };
            }
            for x in c.spsr.iter_mut() {
                *x = rng.next() & 0xF000_00E0 | modes[rng.next() as usize % 5];
            }
            c.set_cpsr(rng.next() & 0xF000_00C0 | modes[rng.next() as usize % 5]);
            c.t = thumb as u32;
            c.r[15] = start;
            let cap = tm.cap(thumb);
            c.lead = if tm.prefetch {
                (rng.next() % (cap as u32 + tm.n + 1)) as i32 - tm.n as i32
            } else if tm.rom {
                (rng.next() & 1) as i32
            } else {
                0
            } as u32;
            let mut b = c.clone();
            let mut x = M { cpu: c.clone(), log: Vec::new() };
            x.cpu.budget = 1 + rng.next() % 200;
            let r = unsafe { f(&mut x.cpu as *mut Arm as *mut u8) };
            if r & PENDING_BIT != 0 {
                x.cpu.do_pending();
            }
            let cycles = r & !PENDING_BIT;
            let mut mem = Mem { code: code.clone(), start, ..Mem::default() };
            let mut clock = time::Clock::new(tm, thumb, c.lead, c.wait);
            let mut steps = 0;
            while clock.cycles < cycles && steps < 5000 {
                let off = b.r[15].wrapping_sub(start) / size;
                if off >= n || (b.t != 0) != thumb || b.r[15] % size != 0 {
                    break;
                }
                time::step(&mut b, &mut mem, &mut clock);
                steps += 1;
            }
            runs += 1;
            covered[(tm.rom as usize) * 2 + tm.prefetch as usize] += 1;
            let regs = |a: &Arm| (a.r, a.cpsr(), a.usr, a.fiq, a.bank, a.spsr);
            if regs(&x.cpu) != regs(&b) || x.log != mem.log || cycles != clock.cycles || x.cpu.lead != clock.lead() {
                bad += 1;
                if bad <= 4 {
                    println!("manche {round} {tm:?} {start:08X} lead {} code {code:08X?}", c.lead as i32);
                    for w in &code {
                        println!("   {:?}", if thumb { crate::arm::decode::thumb(*w, false) } else { crate::arm::decode::arm(*w, false) });
                    }
                    println!("  avant      {:08X?} {:08X}", c.r, c.cpsr());
                    println!("  traduit    {:08X?} {:08X} cycles {cycles} lead {}", x.cpu.r, x.cpu.cpsr(), x.cpu.lead as i32);
                    println!("  interprété {:08X?} {:08X} cycles {} lead {}", b.r, b.cpsr(), clock.cycles, clock.lead() as i32);
                }
                break;
            }
        }
    }
    println!("{runs} exécutions ({covered:?}), {bad} différences");
    assert!(covered[0] > 0 && covered[2] > 0 && covered[3] > 0);
    assert_eq!(bad, 0);
}

#[test]
fn diff_temps_arm() {
    differential(false, 6000, 0x1357_2468_ACE0);
}
#[test]
fn diff_temps_thumb() {
    differential(true, 6000, 0x2222_7777_0001);
}

#[test]
fn arm64_temps_sans_relocalisation() {
    use cranelift_codegen::settings::Configurable;
    let mut flags = cranelift_codegen::settings::builder();
    flags.set("opt_level", "none").unwrap();
    flags.set("regalloc_algorithm", "single_pass").unwrap();
    flags.set("enable_probestack", "false").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(cranelift_codegen::settings::Flags::new(flags)).unwrap();
    let mut rng = Rng(0x7777_1234_5678);
    for k in 0..3000 {
        let thumb = k % 2 == 1;
        let (tm, _) = random_timing(&mut rng, thumb);
        let n = 1 + rng.next() as usize % 12;
        let code: Vec<u32> = (0..n).map(|_| if thumb { rng.next() & 0xFFFF } else { random_arm(&mut rng) }).collect();
        let size = if thumb { 2 } else { 4 };
        let rd = |a: u32| code.get((a.wrapping_sub(0x4000_0000) / size) as usize).copied();
        let lit = (!tm.rel).then_some((0x4000_0000, 0));
        let b = recomp::build_timed(&*isa, &rd, 0x4000_0000, thumb, false, lit, n, Some(tm));
        let mut ctx = cranelift_codegen::Context::for_function(b.func);
        let c = ctx.compile(&*isa, &mut Default::default()).unwrap_or_else(|e| panic!("{:?} {code:08X?}", e.inner));
        assert!(c.buffer.relocs().is_empty());
    }
}

// --- BIOS ---

fn bios_machine(bios: Option<Vec<u8>>) -> Box<Gba> {
    let mut rom = vec![0u8; 0x1000];
    rom[0..4].copy_from_slice(&0xEAFF_FFFEu32.to_le_bytes());
    Gba::with_bios(rom, None, bios).unwrap()
}
fn fill(g: &mut Gba, a: u32, d: &[u8]) {
    for (i, &b) in d.iter().enumerate() {
        let o = match a >> 24 {
            2 => sys::EWRAM + (a & 0x3_FFFF),
            3 => sys::IWRAM + (a & 0x7FFF),
            _ => sys::VRAM + (a & 0x1_FFFF),
        } as usize;
        g.sys.bytes_mut()[o + i] = b;
    }
}
/// `swi n` : r0-r3 et la mémoire au retour.
fn swi(g: &mut Gba, n: u32, r: [u32; 4], src: &[u8]) -> ([u32; 4], Vec<u8>) {
    g.boot_registers();
    for a in g.sys.bytes_mut()[sys::EWRAM as usize + 0x1_0000..sys::EWRAM as usize + 0x2_0000].iter_mut() {
        *a = 0x5A;
    }
    g.sys.bytes_mut()[sys::VRAM as usize..sys::VRAM as usize + 0x8000].fill(0x5A);
    fill(g, 0x0200_0000, src);
    // swi n ; b . en mémoire interne.
    let mut code = (0xEF00_0000 | n << 16).to_le_bytes().to_vec();
    code.extend_from_slice(&0xEAFF_FFFEu32.to_le_bytes());
    fill(g, 0x0300_4000, &code);
    g.sys.dirty_code.push((sys::IWRAM + 0x4000, 8));
    g.cpu.r[..4].copy_from_slice(&r);
    g.cpu.r[15] = 0x0300_4000;
    g.cpu.t = 0;
    g.cpu.lead = 0;
    for _ in 0..2_000_000 {
        if g.cpu.r[15] == 0x0300_4004 {
            break;
        }
        g.step();
    }
    assert_eq!(g.cpu.r[15], 0x0300_4004, "SWI {n:02X} {r:08X?} sans retour");
    let b = g.sys.bytes();
    let mut m = b[sys::EWRAM as usize + 0x1_0000..sys::EWRAM as usize + 0x2_0000].to_vec();
    m.extend_from_slice(&b[sys::VRAM as usize..sys::VRAM as usize + 0x8000]);
    (g.cpu.r[..4].try_into().unwrap(), m)
}

/// Flux LZ77 valide, de longueur `n`, tiré au hasard.
fn lz(rng: &mut Rng, n: usize, vram: bool) -> Vec<u8> {
    let mut s = ((n as u32) << 8 | 0x10).to_le_bytes().to_vec();
    let mut done = 0;
    while done < n {
        let at = s.len();
        s.push(0);
        for k in (0..8).rev() {
            if done >= n {
                break;
            }
            if done > 2 && rng.next() & 1 != 0 {
                let len = 3 + (rng.next() % 16) as usize;
                let max = done.min(4096) as u32;
                let back = if vram { 2 + rng.next() % (max - 1).max(1) } else { 1 + rng.next() % max };
                let back = back.min(max);
                s[at] |= 1 << k;
                let c = ((len as u32 - 3) << 12) | (back - 1);
                s.extend_from_slice(&[(c >> 8) as u8, c as u8]);
                done += len;
            } else {
                s.push(rng.next() as u8);
                done += 1;
            }
        }
    }
    s
}
fn rl(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut s = ((n as u32) << 8 | 0x30).to_le_bytes().to_vec();
    let mut done = 0;
    while done < n {
        if rng.next() & 1 != 0 {
            let k = rng.next() % 128;
            s.extend_from_slice(&[0x80 | k as u8, rng.next() as u8]);
            done += k as usize + 3;
        } else {
            let k = rng.next() % 128;
            s.push(k as u8);
            (0..=k).for_each(|_| s.push(rng.next() as u8));
            done += k as usize + 1;
        }
    }
    s
}

#[test]
fn bios_remplace() {
    let Some(bios) = std::env::var("GBA_BIOS").ok().and_then(|d| std::fs::read(Path::new(&d).join("gba_bios.bin")).ok()) else { return };
    let mut real = bios_machine(Some(bios));
    let mut hle = bios_machine(None);
    let mut rng = Rng(0xB105_B105_1234);
    let (s, d, v) = (0x0200_0000u32, 0x0201_0000u32, 0x0600_0000u32);
    let mut totals: Vec<(u32, u32, u32)> = Vec::new();
    let mut check = |n: u32, r: [u32; 4], src: &[u8], regs: usize| {
        let a = swi(&mut real, n, r, src);
        let b = swi(&mut hle, n, r, src);
        let ok = a.0[..regs] == b.0[..regs] && a.1 == b.1;
        match totals.iter_mut().find(|t| t.0 == n) {
            Some(t) => {
                t.1 += 1;
                t.2 += !ok as u32;
            }
            None => totals.push((n, 1, !ok as u32)),
        }
        let t = totals.iter().find(|t| t.0 == n).unwrap();
        if !ok && t.2 <= 3 {
            let k = a.1.iter().zip(&b.1).position(|(x, y)| x != y);
            println!("SWI {n:02X} {r:08X?} : console {:08X?}, remplacement {:08X?}, mémoire {k:?} {:02X?} {:02X?}", a.0, b.0, k.map(|k| &a.1[k..(k + 8).min(a.1.len())]), k.map(|k| &b.1[k..(k + 8).min(b.1.len())]));
        }
    };
    let val = |rng: &mut Rng| {
        let s = rng.next() % 32;
        (rng.next() as i32 >> s) as u32
    };
    for _ in 0..300 {
        let (a, mut b) = (val(&mut rng), val(&mut rng));
        if b == 0 {
            b = 3;
        }
        check(6, [a, b, 0, 0], &[], 4);
        check(7, [b, a, 0, 0], &[], 4);
        check(8, [val(&mut rng), 0, 0, 0], &[], 1);
        check(9, [(rng.next() as i32 >> 16) as u32, 0, 0, 0], &[], 4);
        check(10, [(rng.next() as i16) as u32, (rng.next() as i16) as u32, 0, 0], &[], 1);
        let wave: Vec<u8> = (0..16).map(|_| rng.next() as u8).collect();
        check(0x1F, [s, rng.next() % 200, rng.next() & 0xFF, 0], &wave, 1);
    }
    for a in 0..256u32 {
        let e: Vec<u8> = [rng.next(), rng.next(), rng.next(), rng.next(), a << 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        check(0xE, [s, d, 1, 0], &e, 0);
        let mut e: Vec<u8> = [rng.next(), a << 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        e.resize(16, 0);
        check(0xF, [s, d, 1, if a & 1 != 0 { 2 } else { 8 }], &e, 0);
    }
    for i in 0..60 {
        let data: Vec<u8> = (0..0x1000).map(|_| rng.next() as u8).collect();
        let n = 1 + rng.next() % 200;
        check(0xB, [s, d, n | (rng.next() & 1) << 24 | (rng.next() & 1) << 26, 0], &data, 0);
        check(0xC, [s, d, n | (rng.next() & 1) << 24, 0], &data, 0);
        let mut e = data.clone();
        let (sw, dw) = [(1u32, 4u32), (2, 4), (4, 8), (1, 8), (8, 16), (4, 16), (1, 32), (2, 2)][i % 8];
        let info: Vec<u8> = [64 | sw << 16 | dw << 24, (rng.next() % 7) | (rng.next() & 1) << 31].iter().flat_map(|v| v.to_le_bytes()).collect();
        e[0x800..0x808].copy_from_slice(&info);
        check(0x10, [s, d, s + 0x800, 0], &e, 0);
        let n = 16 + (rng.next() % 64) as usize * 4;
        let z = lz(&mut rng, n, false);
        check(0x11, [s, d, 0, 0], &z, 0);
        let z = lz(&mut rng, n, true);
        check(0x12, [s, v, 0, 0], &z, 0);
        let z = rl(&mut rng, n);
        check(0x14, [s, d, 0, 0], &z, 0);
        check(0x15, [s, v, 0, 0], &z, 0);
        // Arbre de Huffman fixe de 8 feuilles.
        let mut z = ((n as u32) << 8 | if i & 1 != 0 { 0x28 } else { 0x24 }).to_le_bytes().to_vec();
        z.extend_from_slice(&[7, 0, 0, 1, 0xC0, 0xC1, 0xC2, 0xC3]);
        (0..8).for_each(|_| z.push(rng.next() as u8 & if i & 1 != 0 { 255 } else { 15 }));
        z.truncate(4 + 16);
        (0..0x800).for_each(|_| z.push(rng.next() as u8));
        check(0x13, [s, d, 0, 0], &z, 0);
        for (k, h) in [(0x16, 0x81u32), (0x17, 0x81), (0x18, 0x82)] {
            let mut z = ((n as u32) << 8 | h).to_le_bytes().to_vec();
            z.extend_from_slice(&data);
            check(k, [s, if k == 0x17 { v } else { d }, 0, 0], &z, 0);
        }
    }
    check(0xD, [0; 4], &[], 1);
    println!("(appel, essais, différences) : {totals:02X?}");
    assert!(totals.iter().all(|t| t.2 == 0));
}

// --- Son, sauvegardes, horloge ---

/// Fréquence d'une voie : fronts montants comptés sur une seconde.
fn edges(setup: &[(usize, u8)]) -> usize {
    let mut a = apu::Apu::new();
    for &(r, v) in [(0x84, 0x80), (0x80, 0x77), (0x81, 0xFF), (0x82, 2), (0x83, 0)].iter().chain(setup) {
        a.write(r, v);
    }
    a.sync(1 << 24);
    assert_eq!(a.out.len(), 2 * apu::RATE as usize);
    let l: Vec<i16> = a.out.iter().step_by(2).copied().collect();
    let mut up = false;
    let mut n = 0;
    for &s in &l {
        if s > 100 && !up {
            n += 1;
            up = true;
        } else if s < -100 {
            up = false;
        }
    }
    n
}
#[test]
fn frequences_du_son() {
    // 131072 / (2048 - f) Hz.
    for (f, hz) in [(1024u32, 128), (1792, 512), (0, 64)] {
        for (b, l) in [(0x62, 0x64), (0x68, 0x6C)] {
            let n = edges(&[(b, 0x80), (b + 1, 0xF0), (l, f as u8), (l + 1, 0x80 | (f >> 8) as u8)]);
            assert!(n.abs_diff(hz) <= 1, "carré {f} : {n} Hz au lieu de {hz}");
        }
    }
    // Onde : 2097152 / (2048 - f) échantillons par seconde, 32 par période.
    let mut w = vec![(0x70, 0x40)];
    w.extend((0..8).map(|i| (0x90 + i, 0xFF)));
    w.extend((8..16).map(|i| (0x90 + i, 0x00)));
    w.extend([(0x70, 0x80), (0x73, 0x20), (0x74, 0), (0x75, 0x84)]);
    let n = edges(&w);
    assert!(n.abs_diff(64) <= 1, "onde : {n} Hz");
    // Longueur : 64 pas de 1/256 s, coupée à 1/4 s.
    let n = edges(&[(0x62, 0x80), (0x63, 0xF0), (0x64, 0), (0x65, 0xC4)]);
    assert!(n.abs_diff(32) <= 1, "longueur : {n}");
}

#[test]
fn eeprom_deux_tailles() {
    for (abits, size, count) in [(6usize, 512, 9), (14, 8192, 17)] {
        let mut s = save::Save::new(save::Kind::Eeprom);
        s.eeprom_size(count);
        assert_eq!(s.data.len(), size);
        let mut t = 1_000_000;
        let send = |s: &mut save::Save, v: u64, n: usize, t: u64| (0..n).rev().for_each(|k| s.eeprom_write((v >> k) as u32 & 1, t));
        for a in [0u64, 1, size as u64 / 8 - 1] {
            let d = 0x0123_4567_89AB_CDEFu64.rotate_left(a as u32 & 63);
            send(&mut s, 2, 2, t);
            send(&mut s, a, abits, t);
            send(&mut s, d, 64, t);
            send(&mut s, 0, 1, t);
            assert_eq!(s.eeprom_read(t + 10), 0);
            t += 200_000;
            assert_eq!(s.eeprom_read(t), 1);
            send(&mut s, 3, 2, t);
            send(&mut s, a, abits, t);
            send(&mut s, 0, 1, t);
            (0..4).for_each(|_| assert_eq!(s.eeprom_read(t), 0));
            let got = (0..64).fold(0u64, |v, _| v << 1 | s.eeprom_read(t) as u64);
            assert_eq!(got, d, "adresse {a}");
        }
    }
}

#[test]
fn horloge() {
    let mut r = save::Rtc::at(true, 1_700_000_000);
    r.write(0xC8, 1);
    r.write(0xC6, 7);
    r.write(0xC4, 1);
    r.write(0xC4, 5);
    // Commande 0x65 (date et heure, lecture), bit de poids fort d'abord.
    for k in (0..8).rev() {
        let b = (0x65u16 >> k & 1) << 1;
        r.write(0xC4, 4 | b);
        r.write(0xC4, 5 | b);
    }
    r.write(0xC6, 5);
    let mut out = Vec::new();
    for _ in 0..7 {
        let mut v = 0;
        for k in 0..8 {
            r.write(0xC4, 4);
            r.write(0xC4, 5);
            v |= (r.read(0xC4) >> 1 & 1) << k;
        }
        out.push(v as u8);
    }
    // 14 novembre 2023, mardi, 22:13:20 (bit 7 : après-midi).
    assert_eq!(out, [0x23, 0x11, 0x14, 2, 0xA2, 0x13, 0x20]);
}
