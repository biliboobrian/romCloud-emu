//! Essais différentiels : blocs tirés au hasard, traduits, contre l'interpréteur de référence.
use super::r3000::*;
use super::recomp::{self, Variant};
use super::runtime::Runner;
use crate::jit::Jit;

#[derive(Clone)]
struct TestMem {
    ram: Vec<u8>,
    scratch: Vec<u8>,
    log: Vec<(u32, u32, u32)>,
}

impl TestMem {
    fn new() -> TestMem {
        TestMem { ram: vec![0; 0x20_0000], scratch: vec![0; 0x400], log: Vec::new() }
    }
    fn slot(&mut self, a: u32) -> Option<&mut [u8]> {
        if a & 0x5F80_0000 == 0 {
            Some(&mut self.ram[(a & 0x1F_FFFF) as usize..])
        } else if a & 0x7FFF_FC00 == 0x1F80_0000 {
            Some(&mut self.scratch[(a & 0x3FF) as usize..])
        } else {
            None
        }
    }
    fn word(&self, pc: u32) -> u32 {
        let i = (pc & 0x1F_FFFC) as usize;
        u32::from_le_bytes(self.ram[i..i + 4].try_into().unwrap())
    }
}

impl Mem for TestMem {
    fn fetch(&mut self, pc: u32) -> Option<u32> {
        (pc & 0x5F80_0000 == 0).then(|| self.word(pc))
    }
    fn load(&mut self, cpu: &mut Cpu, a: u32, kind: u32, cyc: u32) -> Option<u32> {
        let sp = a & 0x7FFF_FC00 == 0x1F80_0000;
        if let Some(m) = self.slot(a) {
            let v = match kind {
                0 => m[0] as i8 as i32 as u32,
                1 => m[0] as u32,
                2 => i16::from_le_bytes([m[0], m[1]]) as i32 as u32,
                3 => u16::from_le_bytes([m[0], m[1]]) as u32,
                _ => u32::from_le_bytes([m[0], m[1], m[2], m[3]]),
            };
            if sp {
                cpu.left += LOAD_EXTRA as i32;
            }
            return Some(v);
        }
        self.log.push((a, kind, cyc));
        if a >> 28 == 5 {
            return None;
        }
        Some(a.wrapping_mul(0x9E37_79B9) ^ kind)
    }
    fn store(&mut self, _cpu: &mut Cpu, a: u32, v: u32, kind: u32, cyc: u32) -> u32 {
        if let Some(m) = self.slot(a) {
            let n = [1, 2, 4][kind as usize];
            m[..n].copy_from_slice(&v.to_le_bytes()[..n]);
            return 0;
        }
        self.log.push((a, v, kind | cyc << 4));
        (a >> 28 == 5) as u32
    }
    fn status_changed(&mut self, _cpu: &mut Cpu, cyc: u32) {
        self.log.push((1, 1, cyc));
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn value(&mut self) -> u32 {
        match self.below(6) {
            0 => [0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX, 0x7FFF, 0x8000, 31][self.below(8) as usize],
            1 => self.below(256),
            2 => self.next() as i8 as i32 as u32,
            _ => self.next(),
        }
    }
    fn addr(&mut self) -> u32 {
        let low = self.below(0x8000) + 0x4000;
        match self.below(12) {
            0..=3 => 0x8000_0000 | low,
            4 => 0xA000_0000 | low,
            5 => low,
            6..=8 => 0x1F80_0000 | self.below(0x400),
            9 => 0x9F80_0000 | self.below(0x400),
            10 => 0x1F80_1000 | self.below(0x100),
            _ => 0x5000_0000 | low,
        }
    }
}

/// Instruction au hasard de la famille `fam`. Registres 1 à 7 : valeurs ; 8 à 11 : adresses.
fn random_op(r: &mut Rng, fam: u32) -> u32 {
    let (s, t, d) = (r.below(8), r.below(8), r.below(8));
    let imm = r.value() & 0xFFFF;
    let base = 8 + r.below(4);
    let off = if r.below(3) == 0 { r.below(64) } else { (r.below(16) * 4).wrapping_sub(32) & 0xFFFF };
    match fam {
        0 => s << 21 | t << 16 | d << 11 | r.below(32) << 6 | [0, 2, 3, 4, 6, 7][r.below(6) as usize],
        1 => s << 21 | t << 16 | d << 11 | [16, 17, 18, 19, 24, 25, 26, 27][r.below(8) as usize],
        2 => s << 21 | t << 16 | d << 11 | [32, 33, 34, 35, 36, 37, 38, 39, 42, 43][r.below(10) as usize],
        3 => (8 + r.below(8)) << 26 | s << 21 | t << 16 | imm,
        4 => [32u32, 33, 35, 36, 37, 34, 38][r.below(7) as usize] << 26 | base << 21 | t << 16 | off,
        5 => [40u32, 41, 43, 42, 46][r.below(5) as usize] << 26 | base << 21 | t << 16 | off,
        6 => {
            let f = [0u32, 2, 4, 6][r.below(4) as usize];
            18 << 26 | f << 21 | t << 16 | r.below(32) << 11
        }
        7 => {
            let f = [1u32, 6, 0xC, 0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x1B, 0x1C, 0x1E, 0x20, 0x28, 0x29, 0x2A, 0x2D, 0x2E, 0x30, 0x3D, 0x3E, 0x3F];
            18 << 26 | 1 << 25 | r.next() & 0x1F_FFC0 | f[r.below(f.len() as u32) as usize]
        }
        8 => [50u32, 58][r.below(2) as usize] << 26 | base << 21 | r.below(32) << 16 | off,
        9 => match r.below(8) {
            0 => r.below(1 << 20) << 6 | 12,
            1 => r.below(1 << 20) << 6 | 13,
            2 => 16 << 26 | 16 << 21 | 16,
            3 => 16 << 26 | 4 << 21 | t << 16 | [3, 5, 7, 9, 11, 13][r.below(6) as usize] << 11,
            4 => 16 << 26 | 4 << 21 | t << 16 | 12 << 11,
            5 => [17u32, 19][r.below(2) as usize] << 26 | [0, 2, 4, 6][r.below(4) as usize] << 21 | t << 16 | d << 11,
            6 => [48u32, 49, 51, 56, 57, 59][r.below(6) as usize] << 26 | base << 21 | t << 16 | off & 0xFFFC,
            _ => r.next() & 0x3F | s << 21 | t << 16,
        },
        10 => 16 << 26 | t << 16 | r.below(32) << 11,
        11 => match r.below(9) {
            0 => 2 << 26 | r.next() & 0x3_FFFF,
            1 => 3 << 26 | r.next() & 0x3_FFFF,
            2 => s << 21 | 8,
            3 => s << 21 | d << 11 | 9,
            4 => 1 << 26 | s << 21 | [0, 1, 16, 17, 2, 18, 19][r.below(7) as usize] << 16 | imm,
            _ => (4 + r.below(4)) << 26 | s << 21 | t << 16 | imm,
        },
        12 => r.next(),
        _ => 15 << 26 | base << 16 | [0x8000, 0x1F80, 0xA000][r.below(3) as usize],
    }
}

struct Rig {
    a: Box<Runner<TestMem>>,
    b: Box<Runner<TestMem>>,
    jit: Jit,
    entry: crate::jit::BlockFn,
    /// Gardés en vie : pointés par l'état du processeur.
    _tables: (Vec<u8>, Vec<usize>, Vec<usize>),
    n: u32,
}

impl Rig {
    fn new() -> Rig {
        let mut jit = Jit::new(None, 0).unwrap();
        let entry = jit.compile(0xFFFF_FFFF, recomp::build_entry(&*jit.isa)).unwrap();
        let miss = jit.compile(0xFFFF_FFFE, recomp::build_miss(&*jit.isa)).unwrap();
        let mut a = Box::new(Runner { cpu: Cpu::default(), mem: TestMem::new() });
        let b = Box::new(Runner { cpu: Cpu::default(), mem: TestMem::new() });
        let lines = vec![0u8; 0x8000];
        let misses = vec![miss as usize; 0x40000];
        let banks = vec![misses.as_ptr() as usize; 4096];
        a.install_helpers();
        a.cpu.ram = a.mem.ram.as_mut_ptr();
        a.cpu.scratch = a.mem.scratch.as_mut_ptr();
        a.cpu.lines = lines.as_ptr();
        a.cpu.banks = banks.as_ptr() as *const *const usize;
        Rig { a, b, jit, entry, _tables: (lines, misses, banks), n: 0 }
    }

    /// Un bloc au hasard exécuté des deux façons ; panique à la première différence.
    fn trial(&mut self, r: &mut Rng, fams: &[u32]) {
        let start = 0x8010_0000 + self.n % 0x1000 * 4;
        self.n += 1;
        let len = 1 + r.below(12);
        let mut prog = Vec::new();
        for _ in 0..len {
            let f = fams[r.below(fams.len() as u32) as usize];
            prog.push(random_op(r, f));
        }
        prog.push(random_op(r, 11));
        prog.push(random_op(r, fams[0]));
        prog.push(random_op(r, 2));
        for m in [&mut self.a.mem, &mut self.b.mem] {
            for (i, w) in prog.iter().enumerate() {
                let p = (start as usize & 0x1F_FFFF) + i * 4;
                m.ram[p..p + 4].copy_from_slice(&w.to_le_bytes());
            }
            m.log.clear();
        }
        let mut gpr = [0u32; 34];
        for (i, g) in gpr.iter_mut().enumerate().skip(1) {
            *g = if (8..12).contains(&i) { r.addr() } else { r.value() };
        }
        // Cibles de sauts par registre alignées le plus souvent.
        if r.below(4) != 0 {
            gpr[1] = 0x8000_0000 | r.below(0x4_0000) << 2;
            gpr[2] = 0x8000_0000 | r.below(0x4_0000) << 2;
        }
        let mut cop0 = self.b.cpu.cop0;
        cop0[SR] = if r.below(8) == 0 { r.next() } else { 0x4000_0000 } & 0xF27F_FF3F & !2;
        let mut gte = self.b.cpu.gte;
        for i in 0..32 {
            if r.below(4) == 0 {
                gte.write_data(i, r.value());
                gte.write_ctrl(i, r.value());
            }
        }
        let mut var = Variant::default();
        let ld_val = r.value();
        if r.below(3) == 0 {
            var.ld_reg = 1 + r.below(7) as u8;
        }
        if r.below(6) == 0 {
            var.slot = true;
        }
        let next = 0x8000_0000 | r.below(0x1000) << 2;
        let flags = if r.below(2) == 0 { 1 } else { 3 };
        for c in [&mut self.a.cpu, &mut self.b.cpu] {
            c.gpr = gpr;
            c.cop0 = cop0;
            c.gte = gte;
            c.pc = start;
            c.left = 1 << 20;
            c.ld_reg = var.ld_reg as u32;
            c.ld_val = ld_val;
            c.in_slot = if var.slot { flags } else { 0 };
            c.next_pc = next;
        }
        let built = {
            let m = &self.a.mem;
            let code = |pc: u32| (pc & 0x5F80_0000 == 0).then(|| m.word(pc));
            recomp::build(&*self.jit.isa, &code, start, recomp::MAX_INSTRUCTIONS, var, false)
        };
        let clif = built.func.display().to_string();
        let (f, _) = self.jit.compile_code(0, built.func).unwrap_or_else(|e| panic!("{e}\n{clif}"));
        self.a.cpu.helpers[recomp::ENTRY] = f as usize;
        let entry = self.entry;
        // SAFETY : bloc et état valides.
        unsafe { entry(&mut *self.a as *mut Runner<TestMem> as *mut u8) };
        // Référence : les mêmes instructions, une par une.
        let mut t = Timing::default();
        for _ in 0..built.instructions {
            let b = &mut *self.b;
            if b.cpu.step(&mut b.mem, &mut t) == Step::Exception {
                break;
            }
        }
        self.b.cpu.left -= t.cyc as i32;
        let (a, b) = (&mut self.a, &mut self.b);
        // Chargement en attente : rangé d'avance par le traducteur si la suite ne le voit pas.
        if a.cpu.ld_reg == 0 {
            b.cpu.commit_load();
        }
        if a.cpu.in_slot == 0 && b.cpu.in_slot == 0 {
            a.cpu.next_pc = b.cpu.next_pc;
        }
        // Bloc arrêté avant le créneau : l'interpréteur a seulement posé la suite.
        let bad = |what: &str, x: String, y: String| -> ! {
            let words: Vec<String> = prog.iter().map(|w| format!("{w:08X}")).collect();
            panic!("{what} : traduit {x}, interprété {y}\n{var:?} start {start:08X} {}\ngpr {gpr:08X?}\n{clif}", words.join(" "));
        };
        for i in 1..34 {
            if a.cpu.gpr[i] != b.cpu.gpr[i] {
                bad(&format!("registre {i}"), format!("{:08X}", a.cpu.gpr[i]), format!("{:08X}", b.cpu.gpr[i]));
            }
        }
        macro_rules! same {
            ($f:ident) => {
                if a.cpu.$f != b.cpu.$f {
                    bad(stringify!($f), format!("{:X?}", a.cpu.$f), format!("{:X?}", b.cpu.$f));
                }
            };
        }
        same!(pc);
        same!(ld_reg);
        if a.cpu.ld_reg != 0 {
            same!(ld_val);
        }
        same!(in_slot);
        same!(next_pc);
        same!(cop0);
        same!(gte);
        same!(left);
        if a.mem.log != b.mem.log {
            bad("accès", format!("{:X?}", a.mem.log), format!("{:X?}", b.mem.log));
        }
        if a.mem.ram[0x3000..0xD000] != b.mem.ram[0x3000..0xD000] || a.mem.scratch != b.mem.scratch {
            bad("mémoire", String::new(), String::new());
        }
    }
}

fn family(fams: &[u32], n: u32, seed: u64) {
    let mut rig = Rig::new();
    let mut r = Rng(seed * 0x9E37_79B9_7F4A_7C15 + 1);
    for i in 0..0x8000usize {
        let v = r.next() as u8;
        rig.a.mem.ram[0x4000 + i] = v;
        rig.b.mem.ram[0x4000 + i] = v;
    }
    for _ in 0..n {
        rig.trial(&mut r, fams);
    }
}

#[test]
fn shifts() {
    family(&[0], 5000, 1);
}
#[test]
fn muldiv() {
    family(&[1, 1, 3], 5000, 2);
}
#[test]
fn alu() {
    family(&[2, 3], 5000, 3);
}
#[test]
fn loads() {
    family(&[4, 4, 4, 2], 8000, 4);
}
#[test]
fn stores() {
    family(&[5, 5, 4, 2], 8000, 5);
}
#[test]
fn gte_regs() {
    family(&[6, 8, 2], 8000, 6);
}
#[test]
fn gte_commands() {
    family(&[7, 6], 8000, 7);
}
#[test]
fn system() {
    family(&[9, 10, 2], 8000, 8);
}
#[test]
fn constants() {
    family(&[13, 4, 5, 3], 8000, 9);
}
#[test]
fn everything() {
    family(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13], 20000, 10);
}
#[test]
fn any_word() {
    family(&[12, 2, 4], 20000, 11);
}
#[test]
fn unaligned_round_trip() {
    for a in 0..4u32 {
        for (v, w) in [(0x1122_3344u32, 0xAABB_CCDDu32), (0x8000_0001, 0x0102_0304)] {
            let bytes: Vec<u8> = [w, v].iter().flat_map(|x| x.to_le_bytes()).collect();
            let at = |p: u32| u32::from_le_bytes(bytes[p as usize..p as usize + 4].try_into().unwrap());
            let hi = a + 3;
            let x = unaligned_load(true, hi, 0, at(hi & !3));
            let x = unaligned_load(false, a, x, at(0));
            assert_eq!(x, at(a));
        }
    }
}
/// Un chargement rangé d'avance (suite qui ne le voit pas) ne change pas la première instruction de la suite.
#[test]
fn early_commit() {
    let mut r = Rng(77);
    let mut a = Runner { cpu: Cpu::default(), mem: TestMem::new() };
    for i in 0..0x8000usize {
        a.mem.ram[0x4000 + i] = r.next() as u8;
    }
    for n in 0..60000u32 {
        let op = random_op(&mut r, n % 14);
        let reg = 1 + r.below(7) as usize;
        if recomp::sees(op, reg) {
            continue;
        }
        a.mem.ram[0x10_0000..0x10_0004].copy_from_slice(&op.to_le_bytes());
        for i in 1..34 {
            a.cpu.gpr[i] = if (8..12).contains(&i) { r.addr() & !3 } else { r.value() };
        }
        a.cpu.cop0[SR] = 0x4000_0000;
        a.cpu.pc = 0x8010_0000;
        a.cpu.in_slot = 0;
        a.cpu.ld_reg = reg as u32;
        a.cpu.ld_val = r.value();
        let mut early = a.cpu.clone();
        early.commit_load();
        let saved = a.mem.ram[0x4000..0xC100].to_vec();
        a.cpu.step(&mut a.mem, &mut Timing::default());
        a.mem.ram[0x4000..0xC100].copy_from_slice(&saved);
        early.step(&mut a.mem, &mut Timing::default());
        assert!(a.cpu.gpr == early.gpr && a.cpu.pc == early.pc && a.cpu.ld_reg == early.ld_reg && a.cpu.next_pc == early.next_pc, "{op:08X} {reg}");
    }
}

/// Disques réels (PSX_DISCS : dossier de CHD) : somme EDC de chaque secteur de données lu, un bloc sur sept ;
/// pistes de son : sommes des trames FLAC (vérifiées par le décodeur).
#[test]
fn disc_edc() {
    let Ok(dir) = std::env::var("PSX_DISCS") else { return };
    let mut table = [0u32; 256];
    for (i, t) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = c >> 1 ^ if c & 1 != 0 { 0xD801_8001 } else { 0 };
        }
        *t = c;
    }
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        if e.path().extension().is_none_or(|x| x != "chd") {
            continue;
        }
        let mut d = super::disc::Disc::open(&e.path()).unwrap();
        let (mut ok, mut bad, mut form2, mut audio) = (0, 0, 0, 0);
        let mut lba = 0;
        while lba < d.lead_out {
            let t = d.tracks[d.track_at(lba)].clone();
            let s = *d.read(lba);
            lba += if lba % 8 == 7 { 49 } else { 1 };
            if t.audio {
                audio += 1;
                continue;
            }
            if s[15] != 2 || s[18] & 0x20 != 0 {
                form2 += 1;
                continue;
            }
            let mut c = 0u32;
            for &b in &s[16..2072] {
                c = c >> 8 ^ table[((c ^ b as u32) & 255) as usize];
            }
            if c.to_le_bytes() == s[2072..2076] {
                ok += 1;
            } else {
                bad += 1;
            }
        }
        println!("{} : {} pistes, région {}, EDC justes {ok}, fausses {bad}, forme 2 {form2}, son {audio}", e.path().display(), d.tracks.len(), d.region());
        assert_eq!(bad, 0);
    }
}

/// Carte mémoire : un secteur écrit puis relu par le protocole.
#[test]
fn memory_card() {
    use super::pad::Sio;
    let mut s = Sio::new();
    let mut now = 0u64;
    let mut talk = |s: &mut Sio, bytes: &[u8]| -> Vec<u8> {
        s.write(0xA, 0x1003, now);
        let mut out = Vec::new();
        for &b in bytes {
            s.write(0, b as u32, now);
            while s.next_event() != u64::MAX {
                now = s.next_event();
                s.run(now);
            }
            out.push(s.read(0, now) as u8);
        }
        s.write(0xA, 0, now);
        out
    };
    let data: Vec<u8> = (0..128u32).map(|i| (i * 7 + 3) as u8).collect();
    let chk = data.iter().fold(0x01 ^ 0x23, |a, b| a ^ b);
    let mut w = vec![0x81, 0x57, 0, 0, 0x01, 0x23];
    w.extend(&data);
    w.extend([chk, 0, 0, 0]);
    let r = talk(&mut s, &w);
    assert_eq!(r[r.len() - 3..], [0x5C, 0x5D, 0x47]);
    let mut q = vec![0x81, 0x52, 0, 0, 0x01, 0x23];
    q.resize(6 + 4 + 128 + 2, 0);
    let r = talk(&mut s, &q);
    assert_eq!(r[6..10], [0x5C, 0x5D, 0x01, 0x23]);
    assert_eq!(r[10..138], data[..]);
    assert_eq!(r[138..], [chk, 0x47]);
    assert!(s.cards[0].changed);
}
