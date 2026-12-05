//! Essais de la GX4000 : durées des instructions, code recompilé contre l'interpréteur (blocs au hasard, durées
//! étirées, arrêt à la limite, opérandes relus en mémoire), et petits programmes en cartouche.
use super::timing::m_cycles::{micros, M, M::*};
use super::*;

// --- Durées ---

/// Découpages possibles (saut non pris, pris) de l'instruction en cycles machine, d'après le manuel du Z80.
fn m_list(b: &[u8]) -> Vec<Vec<M>> {
    let one = |l: &[M]| vec![l.to_vec()];
    let with = |first: &[M], rest: Vec<Vec<M>>| rest.into_iter().map(|r| [first, &r[..]].concat()).collect::<Vec<_>>();
    let (y, z) = ((b[1] >> 3) & 7, b[1] & 7);
    match b[0] {
        0xCB if z != 6 => one(&[Mem(4), Mem(4)]),
        0xCB if b[1] & 0xC0 == 0x40 => one(&[Mem(4), Mem(4), Mem(4)]),
        0xCB => one(&[Mem(4), Mem(4), Mem(4), Mem(3)]),
        0xED => match b[1] {
            0x40..=0x7F => match z {
                0 | 1 => one(&[Mem(4), Mem(4), Io(4)]),
                2 => one(&[Mem(4), Mem(4), Idle(4), Idle(3)]),
                3 => one(&[Mem(4), Mem(4), Mem(3), Mem(3), Mem(3), Mem(3)]),
                5 => one(&[Mem(4), Mem(4), Mem(3), Mem(3)]),
                7 if y < 4 => one(&[Mem(4), Mem(5)]),
                7 if y < 6 => one(&[Mem(4), Mem(4), Mem(3), Idle(4), Mem(3)]),
                _ => one(&[Mem(4), Mem(4)]),
            },
            0xA0..=0xBB if z <= 3 && y >= 4 => {
                let base: &[M] = match z {
                    0 => &[Mem(4), Mem(4), Mem(3), Mem(5)],
                    1 => &[Mem(4), Mem(4), Mem(3), Idle(5)],
                    2 => &[Mem(4), Mem(5), Io(4), Mem(3)],
                    _ => &[Mem(4), Mem(5), Mem(3), Io(4)],
                };
                vec![base.to_vec(), [base, &[Idle(5)]].concat()]
            }
            _ => one(&[Mem(4), Mem(4)]),
        },
        0xDD | 0xFD => match b[1] {
            0xCB if b[3] & 0xC0 == 0x40 => one(&[Mem(4), Mem(4), Mem(3), Mem(5), Mem(4)]),
            0xCB => one(&[Mem(4), Mem(4), Mem(3), Mem(5), Mem(4), Mem(3)]),
            0x34 | 0x35 => one(&[Mem(4), Mem(4), Mem(3), Idle(5), Mem(4), Mem(3)]),
            0x36 => one(&[Mem(4), Mem(4), Mem(3), Mem(5), Mem(3)]),
            op @ 0x40..=0xBF if op != 0x76 && (z == 6 || op & 0xF8 == 0x70) => one(&[Mem(4), Mem(4), Mem(3), Idle(5), Mem(3)]),
            _ => with(&[Mem(4)], m_list(&b[1..])),
        },
        op => {
            let (y, z) = ((op >> 3) & 7, op & 7);
            let jump = &[Mem(4), Mem(3), Mem(3)];
            match op {
                0x76 => one(&[Mem(4)]),
                0x40..=0xBF if z == 6 || (op < 0x80 && y == 6) => one(&[Mem(4), Mem(3)]),
                0x40..=0xBF => one(&[Mem(4)]),
                0x10 => vec![vec![Mem(5), Mem(3)], vec![Mem(5), Mem(3), Idle(5)]],
                0x18 => one(&[Mem(4), Mem(3), Idle(5)]),
                0x20 | 0x28 | 0x30 | 0x38 => vec![vec![Mem(4), Mem(3)], vec![Mem(4), Mem(3), Idle(5)]],
                0x22 | 0x2A => one(&[Mem(4), Mem(3), Mem(3), Mem(3), Mem(3)]),
                0x32 | 0x3A => one(&[Mem(4), Mem(3), Mem(3), Mem(3)]),
                0x34 | 0x35 => one(&[Mem(4), Mem(4), Mem(3)]),
                0x36 => one(jump),
                0x00..=0x3F => match z {
                    1 if y & 1 == 0 => one(jump),
                    1 => one(&[Mem(4), Idle(4), Idle(3)]),
                    2 | 6 => one(&[Mem(4), Mem(3)]),
                    3 => one(&[Mem(6)]),
                    _ => one(&[Mem(4)]),
                },
                0xC9 => one(jump),
                0xCD => one(&[Mem(4), Mem(3), Mem(4), Mem(3), Mem(3)]),
                0xD3 | 0xDB => one(&[Mem(4), Mem(3), Io(4)]),
                0xD9 | 0xE9 | 0xEB | 0xF3 | 0xFB => one(&[Mem(4)]),
                0xE3 => one(&[Mem(4), Mem(3), Mem(4), Mem(3), Mem(5)]),
                0xF9 => one(&[Mem(6)]),
                _ => match z {
                    0 => vec![vec![Mem(5)], vec![Mem(5), Mem(3), Mem(3)]],
                    1 | 2 | 3 => one(jump),
                    4 => vec![jump.to_vec(), vec![Mem(4), Mem(3), Mem(4), Mem(3), Mem(3)]],
                    6 => one(&[Mem(4), Mem(3)]),
                    _ => one(&[Mem(5), Mem(3), Mem(3)]),
                },
            }
        }
    }
}

struct Ram(Vec<u8>);
impl BusZ80 for Ram {
    fn read(&mut self, a: u16) -> u8 {
        self.0[a as usize]
    }
    fn write(&mut self, a: u16, v: u8) {
        self.0[a as usize] = v;
    }
}

/// Toutes les instructions (préfixes compris), dans quatre états (sauts pris ou non, répétitions) : la durée
/// en cycles de l'interpréteur (vérifié par les vecteurs SingleStepTests) est celle du découpage en cycles
/// machine, et la table des durées étirées est ce que la règle du WAIT donne pour ce découpage.
#[test]
fn stretched_durations() {
    let mut programs: Vec<Vec<u8>> = Vec::new();
    for op in 0..=255u8 {
        programs.push(vec![op, 0x10, 0x20, 0x30, 0, 0]);
        for prefix in [0xCB, 0xED, 0xDD, 0xFD] {
            programs.push(vec![prefix, op, 0x10, 0x20, 0x30, 0]);
        }
        for prefix in [0xDD, 0xFD] {
            programs.push(vec![prefix, 0xCB, 0x05, op, 0, 0]);
            programs.push(vec![prefix, 0xDD, op, 0x10, 0x20, 0x30]);
            programs.push(vec![prefix, 0xED, op, 0x10, 0x20, 0x30]);
        }
    }
    let (mut checked, mut both) = (0, 0);
    for p in &programs {
        // Préfixes CB, DD, ED, FD doublés au-delà de ce que la fenêtre de 6 octets décrit : écartés.
        if matches!(p[0], 0xDD | 0xFD) && matches!(p[1], 0xDD | 0xFD) && matches!(p[2], 0xCB | 0xDD | 0xED | 0xFD) {
            continue;
        }
        let mut seen = Vec::new();
        for (f, b, c) in [(0x00, 1, 1), (0xFF, 1, 1), (0x00, 2, 2), (0xFF, 0, 1)] {
            let mut z = Z80::default();
            (z.exact, z.pc, z.sp, z.a, z.f, z.b, z.c) = (true, 0x1000, 0x8000, 0x55, f, b, c);
            (z.h, z.l, z.d, z.ix, z.iy) = (0x40, 0x80, 0x50, 0x6000, 0x7000);
            let mut ram = Ram(vec![0; 0x10000]);
            ram.0[0x1000..0x1006].copy_from_slice(p);
            let t = z.step(&mut ram);
            let lists = m_list(p);
            let list = lists.iter().find(|l| l.iter().map(|m| match m {
                Mem(n) | Io(n) | Idle(n) => *n,
            }).sum::<u32>() == t);
            let Some(list) = list else { panic!("{p:02X?} : {t} cycles, découpages {}", lists.len()) };
            assert_eq!(timing::nops(p, t), micros(list), "{p:02X?} ({t} cycles)");
            assert!(timing::access(p) < timing::nops(p, t));
            if !seen.contains(&t) {
                seen.push(t);
            }
            checked += 1;
        }
        both += (seen.len() > 1) as u32;
    }
    // Sauts relatifs et DJNZ, RET cc, CALL cc (seuls ou préfixés), répétitions : les deux durées ont été vues.
    println!("{checked} durées vérifiées, {both} instructions à deux durées");
    assert!(checked > 8000 && both >= 5 * (1 + 4 + 8 + 8) + 3 * 8);
    // Quelques valeurs connues des programmeurs de l'Amstrad.
    for (bytes, t, micros) in [(&[0x00u8, 0][..], 4, 1), (&[0xC5, 0], 11, 4), (&[0xED, 0x79], 12, 4), (&[0xD3, 0], 11, 3), (&[0xE3, 0], 19, 6), (&[0xED, 0xB0], 21, 6), (&[0xED, 0xB0], 16, 5), (&[0x10, 0], 13, 4), (&[0x10, 0], 8, 3), (&[0xC9, 0], 10, 3), (&[0xCD, 0], 17, 5), (&[0x09, 0], 11, 3), (&[0xDD, 0x36, 0, 0], 19, 6)] {
        assert_eq!(timing::nops(bytes, t), micros, "{bytes:02X?}");
    }
}

// --- Code recompilé contre l'interpréteur ---

#[repr(C)]
struct Rig {
    z: Z80,
    ram: Vec<u8>,
    rmap: Vec<usize>,
    wmap: Vec<usize>,
    /// Accès passés par le runtime : moment, nature, adresse, valeur.
    log: Vec<(u32, u8, u16, u8)>,
}
/// Le même bus pour l'interpréteur : mêmes pages directes (non notées), mêmes valeurs lues sur les ports.
struct RigBus<'a> {
    ram: &'a mut Vec<u8>,
    wmap: &'a [usize],
    at: u32,
    log: Vec<(u32, u8, u16, u8)>,
    written: Vec<u16>,
}
fn port_value(p: u16) -> u8 {
    (p as u32).wrapping_mul(0x9E37_79B1).rotate_left(11) as u8
}
impl BusZ80 for RigBus<'_> {
    fn read(&mut self, a: u16) -> u8 {
        let v = self.ram[a as usize];
        if self.wmap[a as usize >> 8] == 0 {
            self.log.push((self.at, 0, a, v));
        }
        v
    }
    fn write(&mut self, a: u16, v: u8) {
        self.written.push(a);
        if self.wmap[a as usize >> 8] == 0 {
            self.log.push((self.at, 1, a, v));
        }
        self.ram[a as usize] = v;
    }
    fn port_in(&mut self, p: u16) -> u8 {
        self.log.push((self.at, 2, p, 0));
        port_value(p)
    }
    fn port_out(&mut self, p: u16, v: u8) {
        self.log.push((self.at, 3, p, v));
    }
}
extern "C" fn rd(r: *mut Rig, a: u32) -> u32 {
    let r = unsafe { &mut *r };
    let v = r.ram[a as usize];
    r.log.push((r.z.cycles, 0, a as u16, v));
    v as u32
}
extern "C" fn wr(r: *mut Rig, a: u32, v: u32) -> u32 {
    let r = unsafe { &mut *r };
    r.log.push((r.z.cycles, 1, a as u16, v as u8));
    r.ram[a as usize] = v as u8;
    0
}
extern "C" fn pin(r: *mut Rig, p: u32) -> u32 {
    let r = unsafe { &mut *r };
    r.log.push((r.z.cycles, 2, p as u16, 0));
    port_value(p as u16) as u32
}
extern "C" fn pout(r: *mut Rig, p: u32, v: u32) -> u32 {
    let r = unsafe { &mut *r };
    r.log.push((r.z.cycles, 3, p as u16, v as u8));
    0
}

/// Blocs d'instructions au hasard, traduits avec les durées étirées, une limite de durée et des opérandes
/// relus en mémoire au hasard : registres, mémoire, durée, accès au bus (moment, ordre, valeurs) comme
/// l'interpréteur, et aucun bloc ne continue après l'instruction qui atteint la limite.
#[test]
fn stretched_blocks() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };
    let mut jit = crate::jit::Jit::with_opt(None, 0, "fast").unwrap();
    let mut r = Box::new(Rig { z: Z80::default(), ram: vec![0; 0x10000], rmap: vec![0; 256], wmap: vec![0; 256], log: Vec::new() });
    // Une page sur deux en accès direct : les deux chemins sont essayés.
    for p in (0..256).step_by(2) {
        r.rmap[p] = r.ram.as_ptr() as usize + p * 256;
        r.wmap[p] = r.rmap[p];
    }
    let mut reference = vec![0u8; 0x10000];
    let (mut bad, mut skipped, mut cut, mut dynamic_seen, mut steps) = (0, 0, 0, 0, 0);
    const N: u32 = 40_000;
    for round in 0..N {
        if round % 4000 == 0 {
            // La mémoire exécutable n'est jamais libérée bloc par bloc.
            jit = crate::jit::Jit::with_opt(None, 0, "fast").unwrap();
        }
        let mut z = Z80::default();
        z.exact = true;
        for x in [&mut z.a, &mut z.f, &mut z.b, &mut z.c, &mut z.d, &mut z.e, &mut z.h, &mut z.l, &mut z.i, &mut z.r, &mut z.q] {
            *x = rnd() as u8;
        }
        [z.ix, z.iy, z.sp, z.wz] = std::array::from_fn(|_| rnd() as u16);
        // Le code en page d'accès direct : ses lectures ne passent pas par le runtime.
        z.pc = rnd() as u16 & 0xFEE0;
        z.limit = rnd() % 24;
        for i in 0..24 {
            let v = match rnd() & 7 {
                0 => [0xCB, 0xDD, 0xED, 0xFD][rnd() as usize & 3],
                _ => rnd() as u8,
            };
            reference[z.pc.wrapping_add(i) as usize] = v;
        }
        r.ram.copy_from_slice(&reference);
        z.helpers = [rd as *const () as usize, wr as *const () as usize, pin as *const () as usize, pout as *const () as usize, h_daa as *const () as usize, 0, 0, 0];
        (z.read_map, z.write_map) = (r.rmap.as_ptr() as usize, r.wmap.as_ptr() as usize);
        r.z = z.clone();
        r.log.clear();
        let (start, count, salt) = (z.pc, 1 + (round % 6) as usize, rnd());
        let dynamic = |a: u16| (a as u32 ^ salt).wrapping_mul(0x9E37_79B1) >> 30 == 0;
        let code = |a: u16| reference[a as usize];
        let built = z80_recomp::build_stretched(&*jit.isa, &code, start, count, Opts { exact: true, direct: true }, STRETCH, &dynamic);
        let (end, dynamic_used) = (built.end, built.dynamic.clone());
        let f = jit.compile_with(0, built.func, false).unwrap();
        let c = unsafe { f(&mut *r as *mut Rig as *mut u8) };
        // L'interpréteur, sur la mémoire d'avant.
        let mut bus = RigBus { ram: &mut reference, wmap: &r.wmap, at: 0, log: Vec::new(), written: Vec::new() };
        let (mut done, mut n, mut late) = (0, 0, false);
        while done < c && n < 60 {
            // Le bloc aurait dû s'arrêter : la limite était atteinte avant cette instruction.
            late |= n > 0 && done >= z.limit;
            let bytes: [u8; 6] = std::array::from_fn(|i| bus.ram[z.pc.wrapping_add(i as u16) as usize]);
            bus.at = done + timing::access(&bytes);
            let t = z.step(&mut bus);
            done += timing::nops(&bytes, t);
            n += 1;
            if z.halted || z.ei_delay {
                break;
            }
        }
        steps += n;
        cut += (n < count && done >= z.limit) as u32;
        dynamic_seen += !dynamic_used.is_empty() as u32;
        // Programme qui réécrit ses propres instructions (hors opérandes relus) : le bloc figé ne peut pas suivre.
        let skip = bus.written.iter().any(|&a| (a.wrapping_sub(start) as u32) < end.wrapping_sub(start as u32).max(1) && !dynamic_used.contains(&a));
        let regs = |z: &Z80| ([z.a, z.f, z.b, z.c, z.d, z.e, z.h, z.l, z.r, z.i, z.im, z.q], z.alt, [z.ix, z.iy, z.sp, z.pc, z.wz], [z.iff1, z.iff2, z.halted, z.ei_delay]);
        let same = regs(&z) == regs(&r.z) && done == c && !late && bus.log == r.log && *bus.ram == r.ram;
        if skip {
            skipped += 1;
            reference.copy_from_slice(&r.ram);
        } else if !same {
            bad += 1;
            if bad <= 4 {
                println!("limite {} sur {count} instructions, {n} pas, {done} µs contre {c}, en retard {late} : {:02X?}", z.limit, (0..12).map(|i| r.ram[start.wrapping_add(i) as usize]).collect::<Vec<_>>());
                println!("   interpréteur {:04X?} {:02X?}", regs(&z), bus.log);
                println!("   recompilé    {:04X?} {:02X?}", regs(&r.z), r.log);
            }
            reference.copy_from_slice(&r.ram);
        }
    }
    println!("{N} blocs ({steps} instructions) : {bad} différents, {skipped} écartés, {cut} arrêtés par la limite, {dynamic_seen} avec opérandes relus");
    assert_eq!(bad, 0);
    assert!(cut > N / 20 && dynamic_seen > N / 20 && skipped < N / 10);
}

// --- Programmes en cartouche ---

const SEQUENCE: [u8; 17] = [0xFF, 0x00, 0xFF, 0x77, 0xB3, 0x51, 0xA8, 0xD4, 0x62, 0x39, 0x9C, 0x46, 0x2B, 0x15, 0x8A, 0xCD, 0xEE];

/// Cartouche d'une page : saut en 0100 ; en 0038, `handler` ; en 0100, pile en C000, registres de l'ASIC
/// ouverts et placés en 4000, puis `body` et une boucle sur place ; en 0200, `extra`.
fn cart(handler: &[u8], body: &[u8], extra: &[u8]) -> Vec<u8> {
    let mut c = vec![0; 0x4000];
    c[..3].copy_from_slice(&[0xC3, 0x00, 0x01]);
    c[0x38..0x38 + handler.len()].copy_from_slice(handler);
    c[0x80..0x80 + 17].copy_from_slice(&SEQUENCE);
    // DI ; LD SP,C000 ; LD HL,0080 ; LD E,17 ; boucle : LD A,(HL) ; INC HL ; LD B,BC ; OUT (C),A ; DEC E ; JR NZ ;
    // LD BC,7FB8 ; OUT (C),C
    let mut code = vec![0xF3, 0x31, 0x00, 0xC0, 0x21, 0x80, 0x00, 0x1E, 17, 0x7E, 0x23, 0x06, 0xBC, 0xED, 0x79, 0x1D, 0x20, 0xF7, 0x01, 0xB8, 0x7F, 0xED, 0x49];
    code.extend(body);
    code.extend([0x18, 0xFE]);
    assert!(code.len() <= 0x100);
    c[0x100..0x100 + code.len()].copy_from_slice(&code);
    c[0x200..0x200 + extra.len()].copy_from_slice(extra);
    c
}
/// PUSH AF ; LD A,(addr) ; INC A ; LD (addr),A ; POP AF ; EI ; RET
fn counter(addr: u16) -> Vec<u8> {
    let [lo, hi] = addr.to_le_bytes();
    vec![0xF5, 0x3A, lo, hi, 0x3C, 0x32, lo, hi, 0xF1, 0xFB, 0xC9]
}
fn machine(cart: Vec<u8>, verify: bool) -> Box<Gx4000> {
    let mut m = Gx4000::new(cart, None).unwrap();
    m.set_verify(verify);
    m
}
fn frames(m: &mut Gx4000, n: u32, buttons: u32) {
    for _ in 0..n {
        m.run_frame(buttons);
    }
    assert_eq!(m.mismatches, 0, "{:?}", m.log);
}

/// Démarrage : séquence d'ouverture par le programme, interruptions du mode 1 (six par image), HALT.
#[test]
fn boot_and_interrupts() {
    // IM 1 ; EI ; HALT ; JR -3
    let mut m = machine(cart(&counter(0x8000), &[0xED, 0x56, 0xFB, 0x76, 0x18, 0xFD], &[]), true);
    frames(&mut m, 10, 0);
    assert!(m.bus.unlocked && m.bus.rmr2 == 0x18 && m.z80.im == 1);
    let before = m.bus.ram[0x8000];
    frames(&mut m, 10, 0);
    assert_eq!(m.bus.ram[0x8000].wrapping_sub(before), 60);
    // Une image dure 312 lignes de 64 µs, à quelques instructions près ; 44,1 kHz.
    let clock = m.bus.clock;
    frames(&mut m, 10, 0);
    assert!((m.bus.clock as i64 - clock as i64 - 10 * 19968).abs() < 64, "{}", m.bus.clock - clock);
    let info = m.info();
    assert_eq!((info.width, info.height, info.sample_rate), (384, 272, 44_100));
    let mut audio = Vec::new();
    m.take_audio(&mut audio);
    assert!((audio.len() as i64 / 2 - m.bus.clock as i64 * 441 / 10_000).abs() < 4, "{} {}", m.bus.clock, audio.len());
}

/// Mode 2 : vecteur fourni par l'ASIC (interruption programmable : 6 ; voie de son 0 : 4), demande de la voie
/// effacée par l'acquittement (bit 0 du registre du vecteur à 0).
#[test]
fn vectored_interrupts() {
    let mut body = Vec::new();
    // LD HL,v ; LD (a),HL
    let mut word = |v: u16, a: u16| body.extend([0x21, v as u8, (v >> 8) as u8, 0x22, a as u8, (a >> 8) as u8]);
    word(0x0200, 0x8126);
    word(0x0210, 0x8124);
    word(0x0220, 0x8122);
    word(0x0220, 0x8120);
    word(0x4010, 0x9000);
    word(0x4020, 0x9002);
    word(0x9000, 0x6C00);
    // LD A,v ; LD (a),A
    let mut byte = |v: u8, a: u16| body.extend([0x3E, v, 0x32, a as u8, (a >> 8) as u8]);
    byte(0, 0x6C02);
    byte(0x20, 0x6805);
    byte(0x40, 0x6800);
    byte(1, 0x6C0F);
    // LD A,81 ; LD I,A ; IM 2 ; EI ; HALT ; JR -3
    body.extend([0x3E, 0x81, 0xED, 0x47, 0xED, 0x5E, 0xFB, 0x76, 0x18, 0xFD]);
    let mut extra = vec![0; 0x30];
    for (at, addr) in [(0x00, 0x8000), (0x10, 0x8001), (0x20, 0x8002)] {
        extra[at..at + 11].copy_from_slice(&counter(addr));
    }
    let mut m = machine(cart(&[], &body, &extra), true);
    frames(&mut m, 10, 0);
    let c = &m.bus.ram[0x8000..0x8003];
    assert!((9..=10).contains(&c[0]) && c[1] == 1 && c[2] == 0, "{c:?}");
    assert_eq!((m.z80.im, m.z80.i, m.bus.dcsr & 0x7F), (2, 0x81, 0));
}

/// Manette 1 et PAUSE, lues par le PPI et le générateur de son comme le font les jeux.
#[test]
fn joypad() {
    let mut body = Vec::new();
    // LD BC,v ; OUT (C),C
    let out = |body: &mut Vec<u8>, v: u16| body.extend([0x01, v as u8, (v >> 8) as u8, 0xED, 0x49]);
    for (line, to) in [(9u16, 0x8000u16), (3, 0x8001)] {
        for v in [0xF782, 0xF40E, 0xF6C0, 0xF600, 0xF792, 0xF640 | line] {
            out(&mut body, v);
        }
        // LD B,F4 ; IN A,(C) ; LD (to),A
        body.extend([0x06, 0xF4, 0xED, 0x78, 0x32, to as u8, (to >> 8) as u8]);
    }
    // JP 0117 : recommence après l'ouverture des registres.
    body.extend([0xC3, 0x17, 0x01]);
    let mut m = machine(cart(&[], &body, &[]), true);
    frames(&mut m, 3, 0);
    assert_eq!(m.bus.ram[0x8000..0x8002], [0xFF, 0xFF]);
    for (buttons, joy, pause) in [(0x01, 0xFE, 0xFF), (0x02, 0xFD, 0xFF), (0x04, 0xFB, 0xFF), (0x08, 0xF7, 0xFF), (0x10, 0xEF, 0xFF), (0x20, 0xDF, 0xFF), (0x40, 0xFF, 0xF7), (0x7F, 0xC0, 0xF7)] {
        frames(&mut m, 2, buttons);
        assert_eq!(m.bus.ram[0x8000..0x8002], [joy, pause], "{buttons:02X}");
    }
}

/// Code en mémoire vive qui se réécrit : opérande servant de variable (relu à l'exécution, sans retraduction),
/// code d'opération échangé (les deux traductions sont gardées), programme recopié par-dessus un autre.
#[test]
fn self_modifying_code() {
    // En 8100 : LD A,0 ; INC A ; LD (8101),A ; LD (8000),A ; LD A,(8112) ; XOR 1 ; LD (8112),A ; NOP ;
    // INC B (ou DEC B) ; LD A,B ; LD (8001),A ; JP 8100
    let routine = [0x3E, 0x00, 0x3C, 0x32, 0x01, 0x81, 0x32, 0x00, 0x80, 0x3A, 0x12, 0x81, 0xEE, 0x01, 0x32, 0x12, 0x81, 0x00, 0x04, 0x78, 0x32, 0x01, 0x80, 0xC3, 0x00, 0x81];
    // LD HL,0200 ; LD DE,8100 ; LD BC,40 ; LDIR ; LD B,0 ; JP 8100
    let body = [0x21, 0x00, 0x02, 0x11, 0x00, 0x81, 0x01, 0x40, 0x00, 0xED, 0xB0, 0x06, 0x00, 0xC3, 0x00, 0x81];
    let mut m = machine(cart(&[], &body, &routine), true);
    frames(&mut m, 4, 0);
    let (a, b) = (m.bus.ram[0x8000], m.bus.ram[0x8001]);
    // Le compteur tenu dans l'opérande avance ; B monte et descend d'un tour sur l'autre.
    assert!(a != 0 && a == m.bus.ram[0x8101] && (b == 0 || b == 0xFF), "{a} {b}");
    let compiled = m.jit.compiled;
    frames(&mut m, 20, 0);
    assert!(m.jit.compiled - compiled <= 2 && m.reused > 100, "{} traductions de plus, {} reprises", m.jit.compiled - compiled, m.reused);
    // Sans vérification : même état au bout du même nombre d'images.
    let mut n = machine(cart(&[], &body, &routine), false);
    frames(&mut n, 24, 0);
    assert_eq!((m.bus.ram[0x8000], m.bus.ram[0x8001], m.z80.pc, m.bus.clock), (n.bus.ram[0x8000], n.bus.ram[0x8001], n.z80.pc, n.bus.clock));
}

/// Interruption prise à l'instruction près, écritures de port à leur microseconde : la couleur du fond,
/// changée par le programme d'interruption, change à l'écran à un pixel précis.
#[test]
fn interrupt_to_the_microsecond() {
    // LD BC,7F00 ; OUT (C),C ; LD BC,7F4B ; OUT (C),C ; LD C,54 ; OUT (C),C ; EI ; RET
    let handler = [0x01, 0x00, 0x7F, 0xED, 0x49, 0x01, 0x4B, 0x7F, 0xED, 0x49, 0x0E, 0x54, 0xED, 0x49, 0xFB, 0xC9];
    for (waiting, shift) in [(&[0x76u8, 0x18, 0xFD][..], 0), (&[0xE3, 0xE3, 0x18, 0xFC][..], 0)] {
        // IM 1 ; EI ; puis l'attente : HALT, ou une boucle d'instructions longues (EX (SP),HL : 6 µs).
        let mut m = machine(cart(&handler, &[&[0xED, 0x56, 0xFB][..], waiting].concat(), &[]), true);
        frames(&mut m, 4, 0);
        let row = |y: usize| &m.frame()[(36 + y) * 384 + 32..][..320];
        // Interruption née à la fin de HSYNC (caractère 59) de la ligne 33 ; acquittement (5 µs), deux
        // instructions (3 et 4 µs), LD BC (3 µs), et la sortie prend effet à la 4e microseconde de OUT (C),C :
        // 19 µs plus tard, au caractère 14 de la ligne 34.
        let change = (0..320).position(|x| row(34)[x] == 0xFFFF_FFFF);
        if shift == 0 && waiting[0] == 0x76 {
            assert_eq!(change, Some(14 * 8), "{waiting:02X?}");
        } else {
            // Instruction en cours finie d'abord : de 0 à 5 µs de plus.
            assert!(change.is_some_and(|x| x % 8 == 0 && (14 * 8..=19 * 8).contains(&x)), "{change:?}");
        }
        // Blanc pendant LD C,54 et OUT (C),C : 6 µs, 48 pixels.
        let width = row(34).iter().filter(|&&p| p == 0xFFFF_FFFF).count();
        assert_eq!(width, 48);
        assert!(row(33).iter().all(|&p| p != 0xFFFF_FFFF) && row(35).iter().all(|&p| p != 0xFFFF_FFFF));
    }
}

/// Deux exécutions donnent la même image et le même son, avec ou sans vérification.
#[test]
fn reproducible() {
    let run = |verify: bool| {
        let handler = [0x01, 0x00, 0x7F, 0xED, 0x49, 0x01, 0x4B, 0x7F, 0xED, 0x49, 0xFB, 0xC9];
        // Son : registre 7 = 38, registre 8 = 0F, registre 0 = 80 (PPI : F4 valeur, F6 C0 / 80 puis 0).
        let mut body = vec![0x01, 0x82, 0xF7, 0xED, 0x49];
        for (r, v) in [(7u16, 0x38u16), (8, 0x0F), (0, 0x80)] {
            for x in [0xF400 | r, 0xF6C0, 0xF600, 0xF400 | v, 0xF680, 0xF600] {
                body.extend([0x01, x as u8, (x >> 8) as u8, 0xED, 0x49]);
            }
        }
        body.extend([0xED, 0x56, 0xFB, 0x76, 0x18, 0xFD]);
        let mut m = machine(cart(&handler, &body, &[]), verify);
        frames(&mut m, 6, 0);
        let mut audio = Vec::new();
        m.take_audio(&mut audio);
        (m.frame().to_vec(), audio)
    };
    let (a, b, c) = (run(false), run(false), run(true));
    assert!(a == b && a == c);
    // Une note sur la voie A : à gauche seulement, non nulle.
    let level = |k: usize| a.1.iter().skip(k).step_by(2).map(|x| x.unsigned_abs() as u64).sum::<u64>();
    assert!(level(0) > 1_000_000 && level(1) == 0, "{} {}", level(0), level(1));
}
