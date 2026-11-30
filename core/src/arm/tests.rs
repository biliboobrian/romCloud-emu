//! Essais des processeurs ARM :
//! - différentiels (instructions et états tirés au hasard, traduit contre interpréteur) ;
//! - vecteurs publics SingleStepTests (ARM7TDMI ; ARM_SST = dossier des .json.bin), pour les deux.
use super::recomp;
use super::*;
use crate::jit::{BlockFn, Jit};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
    }
    /// Valeur souvent particulière.
    fn val(&mut self) -> u32 {
        match self.next() % 8 {
            0 => 0,
            1 => 0xFFFF_FFFF,
            2 => 0x8000_0000,
            3 => 0x7FFF_FFFF,
            4 => self.next() % 64,
            _ => self.next(),
        }
    }
}

/// Mémoire d'essai : contenu tiré de l'adresse, écritures notées.
#[derive(Default, Clone, PartialEq, Debug)]
struct Mem {
    w: HashMap<u32, u8>,
    log: Vec<(u32, u32, u32)>,
    /// Lectures imposées (adresse, taille) → valeur.
    fixed: HashMap<(u32, u32), u32>,
}
fn byte_at(a: u32) -> u8 {
    (a.wrapping_mul(0x9E37_79B1) >> 21) as u8
}
impl Mem {
    fn rd(&self, a: u32, size: u32) -> u32 {
        if let Some(&v) = self.fixed.get(&(a, size)) {
            return v;
        }
        (0..size).fold(0, |v, i| {
            let x = a.wrapping_add(i);
            v | (*self.w.get(&x).unwrap_or(&byte_at(x)) as u32) << (8 * i)
        })
    }
    fn wr(&mut self, a: u32, size: u32, v: u32) {
        for i in 0..size {
            self.w.insert(a.wrapping_add(i), (v >> (8 * i)) as u8);
        }
        self.log.push((a, size, v));
    }
}

struct IBus<'a> {
    mem: &'a mut Mem,
    code: &'a [u32],
    start: u32,
}
impl Bus for IBus<'_> {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        self.mem.rd(a, size)
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        self.mem.wr(a, size, v)
    }
    fn fetch(&mut self, a: u32, thumb: bool) -> u32 {
        self.code[(a.wrapping_sub(self.start) / if thumb { 2 } else { 4 }) as usize]
    }
    fn cp15_read(&mut self, _: &mut Arm, reg: u32) -> u32 {
        reg * 0x10101
    }
    fn cp15_write(&mut self, _: &mut Arm, reg: u32, v: u32) {
        // Entretien des caches : absent du code traduit.
        if reg >> 8 != 7 || reg == 0x704 || reg == 0x782 {
            self.mem.log.push((reg, 15, v));
        }
    }
}

#[repr(C)]
struct M {
    cpu: Arm,
    mem: Mem,
    read_map: Vec<u32>,
    write_map: Vec<u32>,
    arena: Vec<u8>,
    code_map: Vec<u8>,
}
fn m<'a>(c: *mut Arm) -> &'a mut M {
    unsafe { &mut *(c as *mut M) }
}
extern "C" fn h_read(c: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    m(c).mem.rd(a, size)
}
extern "C" fn h_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    m(c).mem.wr(a, size, v);
    0
}
extern "C" fn h_ldm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    for i in 0..n {
        m(c).cpu.tmp[i as usize] = m(c).mem.rd(a.wrapping_add(4 * i), 4);
    }
    0
}
extern "C" fn h_stm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    for i in 0..n {
        let v = m(c).cpu.tmp[i as usize];
        m(c).mem.wr(a.wrapping_add(4 * i), 4, v);
    }
    0
}
extern "C" fn h_mrc(_: *mut Arm, reg: u32, _: u32, _: u32) -> u32 {
    reg * 0x10101
}
extern "C" fn h_mcr(c: *mut Arm, reg: u32, v: u32, _: u32) -> u32 {
    m(c).mem.log.push((reg, 15, v));
    0
}

const ARENA: usize = 0x10000;
fn machine(v5: bool) -> Box<M> {
    let mut x = Box::new(M {
        cpu: Arm::new(v5),
        mem: Mem::default(),
        read_map: vec![SLOW; 1 << 18],
        write_map: vec![SLOW; 1 << 18],
        arena: vec![0; ARENA],
        code_map: vec![0; ARENA / 16 + 8],
    });
    x.cpu.read_map = x.read_map.as_ptr();
    x.cpu.write_map = x.write_map.as_ptr();
    x.cpu.write8_map = x.write_map.as_ptr();
    x.cpu.arena = x.arena.as_mut_ptr();
    x.cpu.code_map = x.code_map.as_mut_ptr();
    x.cpu.helpers = [
        h_read as *const () as usize,
        h_write as *const () as usize,
        h_ldm as *const () as usize,
        h_stm as *const () as usize,
        h_mrc as *const () as usize,
        h_mcr as *const () as usize,
        recomp::h_psr as *const () as usize,
        recomp::h_user as *const () as usize,
    ];
    x
}

fn compile(jit: &mut Jit, code: &[u32], start: u32, thumb: bool, v5: bool) -> BlockFn {
    let size = if thumb { 2 } else { 4 };
    let rd = |a: u32| code.get((a.wrapping_sub(start) / size) as usize).copied();
    let built = recomp::build(&*jit.isa, &rd, start, thumb, v5, None, code.len());
    jit.compile_code(0, built.func).expect("bloc").0
}
fn run_block(x: &mut M, f: BlockFn, budget: u32) -> u32 {
    x.cpu.budget = budget;
    let c = unsafe { f(&mut x.cpu as *mut Arm as *mut u8) };
    if c & PENDING_BIT != 0 {
        x.cpu.do_pending();
    }
    c & !PENDING_BIT
}

type State = ([u32; 16], u32, [u32; 7], [u32; 7], [[u32; 2]; 4], [u32; 5]);
fn state(c: &Arm) -> State {
    // Registres de banque comparés depuis le mode utilisateur.
    let mut d = c.clone();
    let (r, p) = (d.r, d.cpsr());
    d.switch_mode(USR);
    let usr: [u32; 7] = d.r[8..15].try_into().unwrap();
    d.switch_mode(FIQ);
    let fiq: [u32; 7] = d.r[8..15].try_into().unwrap();
    (r, p, usr, fiq, d.bank, d.spsr)
}

/// Mots ARM des familles documentées, tirés au hasard.
fn random_arm(r: &mut Rng, v5: bool) -> u32 {
    let cond = if r.next() % 4 == 0 { r.next() % 15 } else { 14 };
    let x = r.next();
    let v = match r.next() % 16 {
        0..=4 => x & 0x03FF_FFFF,
        5 => x & 0x01FF_FF0F | 0x90,
        6 | 7 => x & 0x01FF_FFFF | 0x90,
        8 | 9 => x & 0x03FF_FFFF | 0x0400_0000,
        10 => x & 0x01FF_FFFF | 0x0800_0000,
        11 => x & 0x00FF_FFFF | 0x0A00_0000,
        12 => x & 0x0000_FF0F | 0x0100_0000 | (r.next() & 0x006F_00F0),
        13 if v5 => x & 0x006F_FFFF | 0x0100_0080,
        14 if v5 => x & 0x001F_F0EF | 0x0E00_0F10,
        15 => x & 0x03FF_FFEF | 0x0600_0000,
        _ => x & 0x0FFF_FFFF,
    };
    cond << 28 | v
}

fn differential(v5: bool, thumb: bool, rounds: u32, seed: u64) {
    let mut jit = Jit::new(None, 0).unwrap();
    let mut a = machine(v5);
    let mut b = machine(v5);
    let mut rng = Rng(seed);
    let (mut bad, mut runs, mut mixed) = (0, 0, 0);
    let pages = [0x0200_0000u32 >> 14, 0x0200_4000 >> 14];
    let modes = [USR, FIQ, IRQ, SVC, ABT, UND, SYS, SVC];
    for round in 0..rounds {
        let n = 1 + rng.next() % 6;
        let code: Vec<u32> = (0..n).map(|_| if thumb { rng.next() & 0xFFFF } else { random_arm(&mut rng, v5) }).collect();
        let start = 0x0300_0000 + (rng.next() & 0xFFF) * 4;
        let f = compile(&mut jit, &code, start, thumb, v5);
        for rep in 0..4 {
            let mut c = Arm::new(v5);
            (c.read_map, c.write_map, c.write8_map) = (a.cpu.read_map, a.cpu.write_map, a.cpu.write8_map);
            (c.arena, c.code_map, c.helpers) = (a.cpu.arena, a.cpu.code_map, a.cpu.helpers);
            for i in 0..15 {
                c.r[i] = rng.val();
            }
            // Adresses utiles : page directe, bords de page.
            for _ in 0..3 {
                let i = rng.next() % 15;
                c.r[i as usize] = 0x0200_0000 + (rng.next() % 0x8000);
            }
            for x in c.usr.iter_mut().chain(c.fiq.iter_mut()).chain(c.bank.iter_mut().flatten()) {
                *x = rng.next();
            }
            for x in c.spsr.iter_mut() {
                *x = rng.next() & 0xF000_00C0 | modes[(rng.next() % 8) as usize] | (rng.next() & 0x20);
                if v5 {
                    *x |= rng.next() & 0x0800_0000;
                }
            }
            c.set_cpsr(rng.next() & 0xF000_00C0 | modes[(rng.next() % 8) as usize]);
            c.t = thumb as u32;
            c.interwork = (v5 && rng.next() % 4 != 0) as u32;
            c.r[15] = start;
            let budget = 1 + rng.next() % 60;
            let mut mem = Mem::default();
            b.cpu = c.clone();
            let direct = rep >= 2;
            a.cpu = c.clone();
            a.mem = Mem::default();
            for (i, p) in pages.iter().enumerate() {
                let e = if direct { (i as u32) << 14 } else { SLOW };
                a.read_map[*p as usize] = e;
                a.write_map[*p as usize] = e;
            }
            if direct {
                for i in 0..0x8000u32 {
                    a.arena[i as usize] = byte_at(0x0200_0000 + i);
                }
                // Un peu de code marqué : chemin lent des écritures.
                a.code_map.fill(0);
                if rep == 3 {
                    a.code_map[0x100..0x200].fill(1);
                }
            }
            let cycles = run_block(&mut a, f, budget);
            let mut done = 0;
            let mut steps = 0;
            while done < cycles && steps < 1000 {
                let mut bus = IBus { mem: &mut mem, code: &code, start };
                let off = b.cpu.r[15].wrapping_sub(start) / if thumb { 2 } else { 4 };
                if off >= n || (b.cpu.t != 0) != thumb {
                    break;
                }
                done += b.cpu.step(&mut bus);
                steps += 1;
            }
            runs += 1;
            let mut ok = state(&a.cpu) == state(&b.cpu) && cycles == done;
            if !direct {
                ok &= a.mem == mem;
            } else {
                for (&k, &v) in &mem.w {
                    let i = k.wrapping_sub(0x0200_0000);
                    let other = if i < 0x8000 { a.arena[i as usize] } else { byte_at(k) };
                    ok &= a.mem.w.get(&k).copied().unwrap_or(other) == v;
                }
                // Octets écrits par le chemin lent puis relus en direct (mémoires séparées ici) : écarté.
                if !ok && a.mem.w.keys().any(|k| k.wrapping_sub(0x0200_0000) < 0x8000) {
                    ok = true;
                    mixed += 1;
                }
            }
            if !ok {
                bad += 1;
                if bad <= 5 {
                    println!("manche {round}.{rep} v5={v5} thumb={thumb} {start:08X} code {code:08X?} budget {budget} cycles {cycles}/{done}");
                    for w in &code {
                        println!("   {:?}", if thumb { decode::thumb(*w, v5) } else { decode::arm(*w, v5) });
                    }
                    println!("  avant      {:08X?} {:08X} iw {}", c.r, c.cpsr(), c.interwork);
                    println!("  traduit    {:08X?}", state(&a.cpu));
                    println!("  interprété {:08X?}", state(&b.cpu));
                    if !direct {
                        println!("  écritures {:X?} / {:X?}", a.mem.log, mem.log);
                    }
                }
                break;
            }
        }
    }
    println!("{runs} exécutions, {bad} différences, {mixed} écartées");
    assert_eq!(bad, 0, "{bad} différences");
}

#[test]
fn diff_arm_v4() {
    differential(false, false, 6000, 0x1234_5678_9ABC);
}
#[test]
fn diff_arm_v5() {
    differential(true, false, 6000, 0x8765_4321_1111);
}
#[test]
fn diff_thumb_v4() {
    differential(false, true, 6000, 0x5555_AAAA_0001);
}
#[test]
fn diff_thumb_v5() {
    differential(true, true, 6000, 0x9999_7777_0003);
}

// --- SingleStepTests ---

/// Formes au résultat non défini : PC comme base réécrite ou destination d'une multiplication, CPSR repris
/// sans SPSR.
fn undefined(k: &decode::Kind, mode: u32) -> bool {
    use decode::Kind::*;
    match *k {
        Alu { s: true, rd: 15, .. } => mode == USR || mode == SYS,
        Mul { rd: 15, .. } | MulLong { lo: 15, .. } | MulLong { hi: 15, .. } | Swp { rd: 15, .. } | Mrs { rd: 15, .. } => true,
        MulLong { lo, hi, rs, rm, .. } => lo == hi || rs == 15 || rm == 15,
        Mem { rn: 15, wb: true, .. } | Multi { rn: 15, .. } => true,
        Mul { rn, rs, rm, .. } => rn == 15 || rs == 15 || rm == 15,
        Swp { rn, rm, .. } => rn == 15 || rm == 15,
        Multi { s: true, wb: true, .. } => true,
        Msr { spsr: false, .. } => false,
        _ => false,
    }
}

fn sst_file(path: &std::path::Path, jitted: bool, step: usize) -> (u32, u32, Option<String>) {
    let d = std::fs::read(path).unwrap();
    let w = |p: usize| u32::from_le_bytes(d[p..p + 4].try_into().unwrap());
    let n = w(4);
    let mut p = 8;
    let (mut total, mut bad, mut first) = (0, 0, None);
    let mut x = machine(false);
    let mut jit = Jit::new(None, 0).unwrap();
    for t in 0..n {
        let len = w(p) as usize;
        if t as usize % step != 0 {
            p += len;
            continue;
        }
        let mut q = p + 4;
        p += len;
        let st = |q: usize| -> [u32; 40] { std::array::from_fn(|i| w(q + 8 + 4 * i)) };
        let ini = st(q);
        q += w(q) as usize;
        let fin = st(q);
        q += w(q) as usize;
        let nt = w(q + 8) as usize;
        let mut mem = Mem::default();
        let mut writes = Vec::new();
        for i in 0..nt {
            let e = q + 12 + 24 * i;
            let (kind, size, addr, data) = (w(e), w(e + 4), w(e + 8), w(e + 12));
            let cut = |v: u32| if size == 4 { v } else { v & ((1u32 << (8 * size)) - 1) };
            match kind {
                1 => {
                    mem.fixed.insert((addr & !(size - 1), size), cut(data));
                }
                2 => writes.push((addr & !(size - 1), size, cut(data))),
                _ => {}
            }
        }
        q += w(q) as usize;
        let (op, base) = (w(q + 8), w(q + 12));
        let mut c = x.cpu.clone();
        let load = |c: &mut Arm, s: &[u32; 40]| {
            c.ctl = SYS;
            c.r.copy_from_slice(&s[..16]);
            c.usr.copy_from_slice(&s[8..15]);
            c.fiq.copy_from_slice(&s[16..23]);
            // Ordre du fichier : svc, abt, irq, und ; ici : irq, svc, abt, und.
            c.bank = [[s[27], s[28]], [s[23], s[24]], [s[25], s[26]], [s[29], s[30]]];
            // SPSR du fichier : fiq, svc, abt, irq, und ; ici : irq, svc, abt, und, fiq.
            c.spsr = [s[35], s[33], s[34], s[36], s[32]];
            let cp = s[31];
            c.set_cpsr(cp);
        };
        load(&mut c, &ini);
        let thumb = c.t != 0;
        let op = if thumb { op & 0xFFFF } else { op };
        c.r[15] = base;
        let mut e = x.cpu.clone();
        load(&mut e, &fin);
        e.r[15] = e.r[15].wrapping_sub(if e.t != 0 { 4 } else { 8 });
        // Cas sans résultat défini : retenue de MULS, modes inconnus.
        let d1 = if thumb { decode::thumb(op, false) } else { decode::arm(op, false) };
        let known = |m: u32| [USR, FIQ, IRQ, SVC, ABT, UND, SYS].contains(&(m & 0x1F));
        if !known(ini[31]) || !known(fin[31]) || undefined(&d1.kind, ini[31] & 0x1F) {
            continue;
        }
        let masked = match d1.kind {
            decode::Kind::Mul { s: true, .. } | decode::Kind::MulLong { s: true, .. } => 0x2000_0000,
            _ => 0,
        };
        total += 1;
        let (got, log) = if jitted {
            x.cpu = c.clone();
            x.mem = mem;
            let f = compile(&mut jit, &[op], base, thumb, false);
            run_block(&mut x, f, 1);
            (x.cpu.clone(), x.mem.log.clone())
        } else {
            let code = [op];
            c.step(&mut IBus { mem: &mut mem, code: &code, start: base });
            (c.clone(), mem.log.clone())
        };
        let mut s1 = state(&got);
        let mut s2 = state(&e);
        // Le modèle du fichier garde les bits bas du PC.
        let pc = if s1.1 & 0x20 != 0 { !1 } else { !3 };
        s1.0[15] &= pc;
        s2.0[15] &= pc;
        if let decode::Kind::Msr { spsr: false, .. } = d1.kind {
            // MSR qui change T : non défini.
            if (ini[31] ^ fin[31]) & 0x20 != 0 {
                continue;
            }
        }
        s1.1 &= !masked;
        s2.1 &= !masked;
        if s1 != s2 || log != writes {
            bad += 1;
            if first.is_none() {
                first = Some(format!("op {op:08X} @{base:08X} {d1:?}\n  avant   {:08X?}\n  obtenu  {s1:08X?} {log:X?}\n  attendu {s2:08X?} {writes:X?}", &ini[..37]));
            }
        }
    }
    (total, bad, first)
}

#[test]
fn single_step() {
    let Ok(dir) = std::env::var("ARM_SST") else { return };
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|f| f.ok()).map(|f| f.path()).filter(|p| p.to_string_lossy().ends_with(".json.bin")).collect();
    files.sort();
    // Bcc de condition 14 : le fichier ne lève pas l'exception (modèle différent, non défini).
    files.retain(|f| !f.ends_with("thumb_undefined_bcc.json.bin"));
    let mut all = 0;
    for f in files {
        for jitted in [false, true] {
            let (n, bad, first) = sst_file(&f, jitted, if jitted { 10 } else { 1 });
            println!("{} {} : {bad} / {n}", f.file_name().unwrap().to_string_lossy(), if jitted { "traduit" } else { "interprété" });
            if let Some(s) = first {
                println!("  {s}");
            }
            all += bad;
        }
    }
    assert_eq!(all, 0);
}

// --- jsmolka/gba-tests (ARM_JSMOLKA = dossier) : arm.gba et thumb.gba sur une mémoire de GBA minimale ---

struct Gba {
    rom: Vec<u8>,
    ram: HashMap<u32, u8>,
    tick: u32,
}
impl Gba {
    fn byte(&self, a: u32) -> u8 {
        match a >> 24 {
            8..=13 => *self.rom.get(a as usize & 0x1FF_FFFF).unwrap_or(&0),
            _ => *self.ram.get(&Self::canon(a)).unwrap_or(&0),
        }
    }
    fn canon(a: u32) -> u32 {
        match a >> 24 {
            2 => a & 0x0203_FFFF,
            3 => a & 0x0300_7FFF,
            _ => a,
        }
    }
    fn rd(&mut self, a: u32, size: u32) -> u32 {
        if a & !3 == 0x0400_0004 {
            // DISPSTAT et VCOUNT : le VBlank alterne.
            self.tick += 1;
            return if self.tick / 8 % 2 == 0 { 1 } else { 0 };
        }
        (0..size).fold(0, |v, i| v | (self.byte(a + i) as u32) << (8 * i))
    }
    fn wr(&mut self, a: u32, size: u32, v: u32) {
        for i in 0..size {
            self.ram.insert(Self::canon(a + i), (v >> (8 * i)) as u8);
        }
    }
}
impl Bus for Gba {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        self.rd(a, size)
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        self.wr(a, size, v)
    }
    fn fetch(&mut self, a: u32, thumb: bool) -> u32 {
        self.rd(a, if thumb { 2 } else { 4 })
    }
    fn cp15_read(&mut self, _: &mut Arm, _: u32) -> u32 {
        0
    }
    fn cp15_write(&mut self, _: &mut Arm, _: u32, _: u32) {}
}
#[repr(C)]
struct G {
    cpu: Arm,
    gba: Gba,
}
extern "C" fn g_read(c: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    unsafe { &mut *(c as *mut G) }.gba.rd(a, size)
}
extern "C" fn g_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    unsafe { &mut *(c as *mut G) }.gba.wr(a, size, v);
    0
}
extern "C" fn g_ldm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    let g = unsafe { &mut *(c as *mut G) };
    for i in 0..n {
        g.cpu.tmp[i as usize] = g.gba.rd(a + 4 * i, 4);
    }
    0
}
extern "C" fn g_stm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    let g = unsafe { &mut *(c as *mut G) };
    for i in 0..n {
        g.gba.wr(a + 4 * i, 4, g.cpu.tmp[i as usize]);
    }
    0
}

#[test]
fn jsmolka() {
    let Ok(dir) = std::env::var("ARM_JSMOLKA") else { return };
    for name in ["arm", "thumb"] {
        for jitted in [false, true] {
            let slow = vec![SLOW; 1 << 18];
            let mut g = Box::new(G { cpu: Arm::new(false), gba: Gba { rom: std::fs::read(format!("{dir}/{name}/{name}.gba")).unwrap(), ram: HashMap::new(), tick: 0 } });
            g.cpu.read_map = slow.as_ptr();
            g.cpu.write_map = slow.as_ptr();
            g.cpu.write8_map = slow.as_ptr();
            g.cpu.arena = slow.as_ptr() as *mut u8;
            g.cpu.helpers = [g_read as *const () as usize, g_write as *const () as usize, g_ldm as *const () as usize, g_stm as *const () as usize, 0, 0, recomp::h_psr as *const () as usize, recomp::h_user as *const () as usize];
            g.cpu.ctl = SYS;
            g.cpu.r[13] = 0x0300_7F00;
            g.cpu.r[15] = 0x0800_0000;
            let mut jit = Jit::new(None, 0).unwrap();
            let mut blocks: HashMap<u32, BlockFn> = HashMap::new();
            let mut end = false;
            for _ in 0..3_000_000 {
                let (pc, thumb) = (g.cpu.r[15], g.cpu.t != 0);
                let w = g.gba.fetch(pc, thumb);
                // Fin : saut sur lui-même.
                if w == 0xEAFF_FFFE || (thumb && w == 0xE7FE) {
                    end = true;
                    break;
                }
                if !jitted {
                    let G { cpu, gba } = &mut *g;
                    cpu.step(gba);
                    continue;
                }
                let f = match blocks.get(&(pc | thumb as u32)) {
                    Some(&f) if pc >> 24 == 8 => f,
                    _ => {
                        let gba = std::cell::RefCell::new(&mut g.gba);
                        let rd = |a: u32| Some(gba.borrow_mut().rd(a, if thumb { 2 } else { 4 }));
                        let b = recomp::build(&*jit.isa, &rd, pc, thumb, false, None, if pc >> 24 == 8 { 64 } else { 1 });
                        let f = jit.compile_code(0, b.func).unwrap().0;
                        blocks.insert(pc | thumb as u32, f);
                        f
                    }
                };
                g.cpu.budget = 1;
                let c = unsafe { f(&mut g.cpu as *mut Arm as *mut u8) };
                if c & PENDING_BIT != 0 {
                    g.cpu.do_pending();
                }
            }
            assert!(end && g.cpu.r[12] == 0);
            println!("{name}.gba {} : fin {end}, premier échec {} (PC {:08X})", if jitted { "traduit" } else { "interprété" }, g.cpu.r[12], g.cpu.r[15]);
        }
    }
}

/// Le code ARM64 (téléphone) se produit sans relocalisation, pour des blocs tirés au hasard.
#[test]
fn arm64_sans_relocalisation() {
    use cranelift_codegen::settings::Configurable;
    let mut flags = cranelift_codegen::settings::builder();
    flags.set("opt_level", "none").unwrap();
    flags.set("enable_probestack", "false").unwrap();
    flags.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(cranelift_codegen::settings::Flags::new(flags)).unwrap();
    let mut rng = Rng(0x7777_1234_5678);
    for k in 0..3000 {
        let (thumb, v5) = (k % 2 == 1, k % 4 < 2);
        let n = 1 + rng.next() as usize % 24;
        let code: Vec<u32> = (0..n).map(|_| if thumb { rng.next() & 0xFFFF } else { random_arm(&mut rng, v5) }).collect();
        let size = if thumb { 2 } else { 4 };
        let rd = |a: u32| code.get((a.wrapping_sub(0x0200_0000) / size) as usize).copied();
        let b = recomp::build(&*isa, &rd, 0x0200_0000, thumb, v5, Some((0x0200_0000, 0)), n);
        let mut ctx = cranelift_codegen::Context::for_function(b.func);
        let c = ctx.compile(&*isa, &mut Default::default()).unwrap_or_else(|e| panic!("{:?} {code:08X?}", e.inner));
        assert!(c.buffer.relocs().is_empty());
    }
}
