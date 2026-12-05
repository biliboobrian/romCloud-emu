//! Z80 : vecteurs publics SingleStepTests/z80 (licence MIT), par l'interpréteur de référence puis par le code
//! recompilé ; zexdoc / zexall. SST_Z80 : vecteurs mis en binaire (registres, mémoire, ports, durée).
use super::z80::*;

pub struct Mem {
    pub ram: Vec<u8>,
    pub log: Vec<u16>,
    pub ports: Vec<(u16, u8, bool)>,
    next: usize,
    io_ok: bool,
}
impl Mem {
    fn new() -> Mem {
        Mem { ram: vec![0; 0x10000], log: Vec::new(), ports: Vec::new(), next: 0, io_ok: true }
    }
}
impl BusZ80 for Mem {
    fn read(&mut self, a: u16) -> u8 {
        self.ram[a as usize]
    }
    fn write(&mut self, a: u16, v: u8) {
        self.log.push(a);
        self.ram[a as usize] = v;
    }
    fn port_in(&mut self, p: u16) -> u8 {
        let e = self.ports.get(self.next).copied().unwrap_or((0, 0xFF, true));
        self.next += 1;
        self.io_ok &= e.0 == p && !e.2;
        e.1
    }
    fn port_out(&mut self, p: u16, v: u8) {
        let e = self.ports.get(self.next).copied();
        self.next += 1;
        self.io_ok &= e == Some((p, v, true));
    }
}

#[derive(Clone)]
struct State {
    w: [u16; 9],
    b: [u8; 14],
    ram: Vec<(u16, u8)>,
}
struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn u8(&mut self) -> u8 {
        self.1 += 1;
        self.0[self.1 - 1]
    }
    fn u16(&mut self) -> u16 {
        self.u8() as u16 | (self.u8() as u16) << 8
    }
    fn state(&mut self) -> State {
        let w = std::array::from_fn(|_| self.u16());
        let b = std::array::from_fn(|_| self.u8());
        let n = self.u16();
        State { w, b, ram: (0..n).map(|_| (self.u16(), self.u8())).collect() }
    }
}

fn load(z: &mut Z80, m: &mut Mem, s: &State) {
    [z.pc, z.sp, z.wz, z.ix, z.iy] = s.w[..5].try_into().unwrap();
    for i in 0..4 {
        [z.alt[2 * i], z.alt[2 * i + 1]] = s.w[5 + i].to_be_bytes();
    }
    [z.a, z.b, z.c, z.d, z.e, z.f, z.h, z.l, z.i, z.r, z.im, z.q] = s.b[..12].try_into().unwrap();
    (z.iff1, z.iff2, z.halted) = (s.b[12] != 0, s.b[13] != 0, false);
    m.log.clear();
    for &(a, v) in &s.ram {
        m.ram[a as usize] = v;
    }
}
fn save(z: &Z80) -> ([u16; 9], [u8; 14]) {
    let alt = |i: usize| u16::from_be_bytes([z.alt[2 * i], z.alt[2 * i + 1]]);
    ([z.pc, z.sp, z.wz, z.ix, z.iy, alt(0), alt(1), alt(2), alt(3)], [z.a, z.b, z.c, z.d, z.e, z.f, z.h, z.l, z.i, z.r, z.im, z.q, z.iff1 as u8, z.iff2 as u8])
}
const WN: [&str; 9] = ["PC", "SP", "WZ", "IX", "IY", "AF'", "BC'", "DE'", "HL'"];
const BN: [&str; 14] = ["A", "B", "C", "D", "E", "F", "H", "L", "I", "R", "IM", "Q", "IFF1", "IFF2"];

/// Fait passer les vecteurs à `run` (une instruction ; rend ses cycles).
fn single_step(per_file: usize, run: &mut dyn FnMut(&mut Z80, &mut Mem, &State) -> u32) -> (usize, usize) {
    let Ok(path) = std::env::var("SST_Z80") else { return (0, 0) };
    let only = std::env::var("SST_ONLY").unwrap_or_default();
    let data = std::fs::read(path).unwrap();
    let mut rd = Rd(&data, 0);
    let mut mem = Mem::new();
    let mut z = Z80::default();
    z.exact = true;
    let (mut total, mut failed, mut files) = (0, 0, 0);
    loop {
        let len = rd.u8() as usize;
        let n = rd.u16() as usize;
        if n == 0 {
            break;
        }
        let name = String::from_utf8_lossy(&rd.0[rd.1..rd.1 + len]).into_owned();
        rd.1 += len;
        files += 1;
        let mut bad = 0;
        for k in 0..n {
            let before = rd.state();
            let after = rd.state();
            let cycles = rd.u8() as u32;
            let np = rd.u8();
            let ports: Vec<_> = (0..np).map(|_| (rd.u16(), rd.u8(), rd.u8() != 0)).collect();
            if k >= per_file || !name.starts_with(&only) {
                continue;
            }
            (mem.ports, mem.next, mem.io_ok) = (ports, 0, true);
            load(&mut z, &mut mem, &before);
            let c = run(&mut z, &mut mem, &before);
            let (w, b) = save(&z);
            let mut d = Vec::new();
            for i in 0..9 {
                if w[i] != after.w[i] {
                    d.push(format!("{} {:04X} au lieu de {:04X}", WN[i], w[i], after.w[i]));
                }
            }
            for i in 0..14 {
                if b[i] != after.b[i] {
                    d.push(format!("{} {:02X} au lieu de {:02X}", BN[i], b[i], after.b[i]));
                }
            }
            for &(a, v) in &after.ram {
                if mem.ram[a as usize] != v {
                    d.push(format!("[{a:04X}] {:02X} au lieu de {v:02X}", mem.ram[a as usize]));
                }
            }
            if !mem.io_ok || mem.next != mem.ports.len() {
                d.push("ports".into());
            }
            if c != cycles {
                d.push(format!("{c} cycles au lieu de {cycles}"));
            }
            total += 1;
            if !d.is_empty() {
                bad += 1;
                if bad <= 1 {
                    println!("  {name} n° {k} (F {:02X}, Q {:02X}) : {}", before.b[5], before.b[11], d.join(", "));
                }
            }
        }
        if bad > 0 {
            println!("{name} : {bad}/{n}");
        }
        failed += bad;
    }
    println!("{files} fichiers, {total} vecteurs, {failed} différents");
    (total, failed)
}

#[test]
fn sst_interpreter() {
    let (_, failed) = single_step(usize::MAX, &mut |z, m, _| z.step(m));
    assert_eq!(failed, 0);
}

#[repr(C)]
struct Rig {
    z: Z80,
    mem: Mem,
    rmap: Vec<usize>,
    wmap: Vec<usize>,
}
extern "C" fn rd(m: *mut Rig, a: u32) -> u32 {
    unsafe { (*m).mem.read(a as u16) as u32 }
}
extern "C" fn wr(m: *mut Rig, a: u32, v: u32) -> u32 {
    unsafe { (*m).mem.write(a as u16, v as u8) };
    0
}
extern "C" fn pin(m: *mut Rig, a: u32) -> u32 {
    unsafe { (*m).mem.port_in(a as u16) as u32 }
}
extern "C" fn pout(m: *mut Rig, a: u32, v: u32) -> u32 {
    unsafe { (*m).mem.port_out(a as u16, v as u8) };
    0
}
extern "C" fn hdaa(a: u32, f: u32) -> u32 {
    let (a, f) = daa(a as u8, f as u8);
    a as u32 | (f as u32) << 8
}

fn rig(exact: bool, direct: bool) -> Box<Rig> {
    use super::z80_recomp::*;
    let mut r = Box::new(Rig { z: Z80::default(), mem: Mem::new(), rmap: vec![0; 256], wmap: vec![0; 256] });
    r.z.exact = exact;
    let h = &mut r.z.helpers;
    h[H_READ] = rd as *const () as usize;
    h[H_WRITE] = wr as *const () as usize;
    h[H_IN] = pin as *const () as usize;
    h[H_OUT] = pout as *const () as usize;
    h[H_DAA] = hdaa as *const () as usize;
    if direct {
        // Une page sur deux : les deux chemins sont essayés.
        for p in (0..256).step_by(2) {
            r.rmap[p] = r.mem.ram.as_ptr() as usize + p * 256;
            r.wmap[p] = r.rmap[p];
        }
    }
    r.z.read_map = r.rmap.as_ptr() as usize;
    r.z.write_map = r.wmap.as_ptr() as usize;
    r
}

fn compile(jit: &mut crate::jit::Jit, r: &Rig, limit: usize, opts: super::z80_recomp::Opts) -> (crate::jit::BlockFn, u32) {
    let code = |a: u16| r.mem.ram[a as usize];
    let b = super::z80_recomp::build_opt(&*jit.isa, &code, r.z.pc, limit, opts);
    (jit.compile_with(0, b.func, false).unwrap(), b.end)
}

/// Les mêmes vecteurs par le code recompilé (SST_COUNT par fichier, 25 sinon).
#[test]
fn sst_recompiled() {
    let count: usize = std::env::var("SST_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    for direct in [false, true] {
        let mut jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
        let mut r = rig(true, direct);
        let mut n = 0;
        let (_, failed) = single_step(count, &mut |z, m, _| {
            n += 1;
            if n % 2000 == 0 {
                // La mémoire exécutable n'est jamais libérée bloc par bloc.
                jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
            }
            let keep = (r.z.helpers, r.z.read_map, r.z.write_map);
            r.z = z.clone();
            (r.z.helpers, r.z.read_map, r.z.write_map) = keep;
            // Même mémoire, à la même adresse (tables de pages).
            r.mem.ram.copy_from_slice(&m.ram);
            r.mem.ports = m.ports.clone();
            (r.mem.next, r.mem.io_ok) = (0, true);
            let (f, _) = compile(&mut jit, &r, 1, super::z80_recomp::Opts { exact: true, direct });
            let c = unsafe { f(&mut *r as *mut Rig as *mut u8) };
            *z = r.z.clone();
            m.ram.copy_from_slice(&r.mem.ram);
            (m.next, m.io_ok) = (r.mem.next, r.mem.io_ok);
            c
        });
        println!("accès directs {direct}");
        assert_eq!(failed, 0);
    }
}

/// Les mêmes vecteurs par la traduction à durées étirées (Amstrad), tous les opérandes relus en mémoire à
/// l'exécution ; la fonction de durée rend ici les cycles tels quels, comparés à ceux des vecteurs.
#[test]
fn sst_stretched() {
    use super::z80_recomp::*;
    let count: usize = std::env::var("SST_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    for (direct, all) in [(false, true), (true, true), (true, false)] {
        let mut jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
        let mut r = rig(true, direct);
        let (mut n, mut reread) = (0, 0);
        let (total, failed) = single_step(count, &mut |z, m, _| {
            n += 1;
            if n % 2000 == 0 {
                jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
            }
            let keep = (r.z.helpers, r.z.read_map, r.z.write_map);
            r.z = z.clone();
            (r.z.helpers, r.z.read_map, r.z.write_map) = keep;
            r.z.limit = 0;
            r.mem.ram.copy_from_slice(&m.ram);
            r.mem.ports = m.ports.clone();
            (r.mem.next, r.mem.io_ok) = (0, true);
            let code = |a: u16| r.mem.ram[a as usize];
            let stretch = Stretch { time: |_, t| t, access: |_| 0 };
            let dynamic = |a: u16| all || a & 1 == 0;
            let b = build_stretched(&*jit.isa, &code, r.z.pc, 1, Opts { exact: true, direct }, stretch, &dynamic);
            reread += !b.dynamic.is_empty() as usize;
            let f = jit.compile_with(0, b.func, false).unwrap();
            let c = unsafe { f(&mut *r as *mut Rig as *mut u8) };
            *z = r.z.clone();
            m.ram.copy_from_slice(&r.mem.ram);
            (m.next, m.io_ok) = (r.mem.next, r.mem.io_ok);
            c
        });
        println!("accès directs {direct}, tous les opérandes {all} : {reread} instructions à opérande relu");
        assert_eq!(failed, 0);
        assert!(total == 0 || reread > total / 20);
    }
}

/// Programmes au hasard, blocs de plusieurs instructions : interpréteur contre code recompilé, dans les deux
/// modes (exact : arcade ; approché : Mega Drive et Master System).
#[test]
fn random_blocks() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };
    for (exact, direct) in [(false, false), (true, false), (true, true)] {
        let mut jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
        let mut r = rig(exact, direct);
        let mut m = Mem::new();
        let (mut bad, mut steps, mut skipped) = (0, 0, 0);
        const N: u32 = 30_000;
        for round in 0..N {
            let mut z = Z80::default();
            z.exact = exact;
            for x in [&mut z.a, &mut z.f, &mut z.b, &mut z.c, &mut z.d, &mut z.e, &mut z.h, &mut z.l, &mut z.i, &mut z.r, &mut z.q] {
                *x = rnd() as u8;
            }
            [z.ix, z.iy, z.sp, z.wz] = std::array::from_fn(|_| rnd() as u16);
            z.pc = rnd() as u16;
            for i in 0..16 {
                let v = match rnd() & 7 {
                    0 => [0xCB, 0xDD, 0xED, 0xFD][rnd() as usize & 3],
                    _ => rnd() as u8,
                };
                m.ram[z.pc.wrapping_add(i) as usize] = v;
            }
            r.mem.ram.copy_from_slice(&m.ram);
            let keep = (r.z.helpers, r.z.read_map, r.z.write_map);
            r.z = z.clone();
            (r.z.helpers, r.z.read_map, r.z.write_map) = keep;
            let (start, limit) = (z.pc, 1 + (round % 6) as usize);
            let (f, end) = compile(&mut jit, &r, limit, super::z80_recomp::Opts { exact, direct });
            let c = unsafe { f(&mut *r as *mut Rig as *mut u8) };
            m.log.clear();
            let mut done = 0;
            let mut n = 0;
            while done < c && n < 60 {
                done += z.step(&mut m);
                n += 1;
                if z.halted || z.ei_delay {
                    break;
                }
            }
            steps += n;
            let skip = m.log.iter().any(|&a| (a.wrapping_sub(start) as u32) < end.wrapping_sub(start as u32).max(1));
            skipped += skip as u32;
            let same = save(&z) == save(&r.z) && (z.halted, z.ei_delay, done) == (r.z.halted, r.z.ei_delay, c) && m.ram == r.mem.ram;
            if !same && !skip {
                bad += 1;
                if bad <= 4 {
                    println!("exact {exact} direct {direct} limite {limit}, {n} pas, {done} cycles contre {c} : {:02X?}", (0..12).map(|i| r.mem.ram[start.wrapping_add(i) as usize]).collect::<Vec<_>>());
                    println!("   interpréteur {:04X?}", save(&z));
                    println!("   recompilé    {:04X?}", save(&r.z));
                }
            }
            if skip {
                m.ram.copy_from_slice(&r.mem.ram);
            }
        }
        println!("exact {exact}, direct {direct} : {N} blocs ({steps} instructions), {bad} différents, {skipped} écartés (programme qui se réécrit)");
        assert_eq!(bad, 0);
    }
}

/// zexdoc, zexall (CP/M ; ZEX : chemin du .com) par le code recompilé : les blocs sont gardés comme dans une
/// machine, l'appel du BDOS (affichage) est fait ici.
#[test]
fn zex() {
    let Ok(path) = std::env::var("ZEX") else { return };
    let mut r = rig(true, true);
    let prog = std::fs::read(path).unwrap();
    r.mem.ram[0x100..0x100 + prog.len()].copy_from_slice(&prog);
    r.mem.ram[5] = 0xC9;
    r.mem.ram[6] = 0x00;
    r.mem.ram[7] = 0xF0;
    r.z.pc = 0x100;
    r.z.sp = 0xF000;
    for p in 0..256 {
        r.rmap[p] = r.mem.ram.as_ptr() as usize + p * 256;
        r.wmap[p] = r.rmap[p];
    }
    let mut jit = crate::jit::Jit::with_opt(None, 0, "speed").unwrap();
    let mut blocks: std::collections::HashMap<(u16, [u8; 16]), crate::jit::BlockFn> = Default::default();
    let (mut cycles, mut out) = (0u64, String::new());
    let t = std::time::Instant::now();
    loop {
        let pc = r.z.pc;
        if pc == 0 {
            break;
        }
        if pc == 5 {
            match r.z.c {
                2 => out.push(r.z.e as char),
                9 => {
                    let mut a = u16::from_be_bytes([r.z.d, r.z.e]);
                    while r.mem.ram[a as usize] != b'$' {
                        out.push(r.mem.ram[a as usize] as char);
                        a = a.wrapping_add(1);
                    }
                }
                _ => {}
            }
            while let Some(i) = out.find('\n') {
                println!("{}", out[..i].trim_end());
                out.drain(..=i);
            }
        }
        // Bloc court, repris tant que les octets lus sont les mêmes (le programme réécrit ses instructions).
        let bytes: [u8; 16] = std::array::from_fn(|i| r.mem.ram[pc.wrapping_add(i as u16) as usize]);
        let f = *blocks.entry((pc, bytes)).or_insert_with(|| compile(&mut jit, &r, 4, super::z80_recomp::Opts { exact: true, direct: true }).0);
        cycles += unsafe { f(&mut *r as *mut Rig as *mut u8) } as u64;
    }
    println!("{out}");
    println!("{cycles} cycles en {:.1} s", t.elapsed().as_secs_f64());
}
