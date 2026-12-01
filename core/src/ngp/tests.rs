//! Essais du TLCS-900/H.
//! - `sst` (TLCS900H_SST=dossier v1) : vecteurs publics SingleStepTests/tlcs900h, sur le code recompilé et sur
//!   l'interpréteur ;
//! - `random_programs` : programmes au hasard, code recompilé contre interpréteur ;
//! - `manual` : tables du manuel retranscrites à part (codes, longueurs, états, drapeaux) ;
//! - `examples` : exemples d'exécution donnés par le manuel.
use super::cpu::{Board, Core};
use super::sem::*;

pub struct Flat {
    pub ram: Vec<u8>,
    pub log: Vec<u32>,
    sync: bool,
}
impl Flat {
    pub fn new() -> Flat {
        Flat { ram: vec![0; 1 << 24], log: Vec::new(), sync: false }
    }
    pub fn set(&mut self, a: u32, v: u8) {
        let a = a & 0xFF_FFFF;
        self.log.push(a);
        self.ram[a as usize] = v;
    }
    pub fn clear(&mut self) {
        for a in std::mem::take(&mut self.log) {
            self.ram[a as usize] = 0;
        }
    }
}
impl Host for Flat {
    fn read(&mut self, a: u32, n: u32) -> u32 {
        (0..n).fold(0, |v, i| v | (self.ram[(a.wrapping_add(i) & 0xFF_FFFF) as usize] as u32) << (8 * i))
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        for i in 0..n {
            self.set(a.wrapping_add(i), (v >> (8 * i)) as u8);
        }
    }
    fn code8(&self, a: u32) -> u8 {
        self.ram[(a & 0xFF_FFFF) as usize]
    }
}
impl Board for Flat {
    fn span(&self, _: u32) -> (bool, u32) {
        (false, u32::MAX)
    }
    fn mark_code(&mut self, _: u32, _: u32) {}
    fn take_code_dirty(&mut self) -> bool {
        true
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.sync
    }
    fn hle(&mut self, _: &mut State, _: u32) {}
}

/// Banc d'essai du code recompilé, une page sur deux en accès direct.
struct Rig {
    core: Box<Core<Flat>>,
    bus: Box<Flat>,
    runs: u32,
}
impl Rig {
    fn new() -> Rig {
        let mut bus = Box::new(Flat::new());
        let core = Core::new(&mut *bus, None, 0).unwrap();
        let mut r = Rig { core, bus, runs: 0 };
        r.direct();
        r
    }
    fn direct(&mut self) {
        for a in (0..1usize << 24).step_by(512) {
            let p = self.bus.ram[a..].as_mut_ptr();
            self.core.map(a as u32, 256, Some(p), Some(p));
        }
    }
    /// Le dernier bloc, encore.
    fn again(&mut self) {
        let f = self.core.jit.get(0).unwrap();
        unsafe { f(&mut *self.core as *mut _ as *mut u8) };
    }
    fn block(&mut self, limit: usize) -> u32 {
        self.runs += 1;
        if self.runs % 4000 == 0 {
            // La mémoire exécutable n'est jamais libérée bloc par bloc.
            let bus: *mut Flat = &mut *self.bus;
            let st = self.core.st.clone();
            self.core = Core::new(bus, None, 0).unwrap();
            let maps = (self.core.st.read_map, self.core.st.write_map, self.core.st.helpers);
            self.core.st = st;
            (self.core.st.read_map, self.core.st.write_map, self.core.st.helpers) = maps;
            self.direct();
        }
        let bus = &self.bus;
        let st = &self.core.st;
        let b = build(&*self.core.jit.isa, &|a| bus.code8(a), st.pc, limit, st.r[RFP] as usize);
        let f = self.core.jit.compile_with(0, b.func, false).unwrap();
        unsafe { f(&mut *self.core as *mut _ as *mut u8) }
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
}

// --- Vecteurs publics ---

struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into().unwrap());
        self.1 += 4;
        v
    }
    fn bytes(&mut self) -> Vec<u8> {
        let n = self.u32() as usize;
        let v = self.0[self.1..self.1 + n].to_vec();
        self.1 += n;
        v
    }
    fn ram(&mut self) -> Vec<(u32, u32)> {
        (0..self.u32()).map(|_| (self.u32(), self.u32())).collect()
    }
    fn state(&mut self) -> Vec<u32> {
        (0..4 * 4 + 5 + 13 + 12 + 3 + 3 + 4 + 2).map(|_| self.u32()).collect()
    }
}

fn to_state(v: &[u32]) -> State {
    let mut st = State::default();
    for b in 0..4 {
        for i in 0..4 {
            st.r[b * 4 + i] = v[i * 4 + b];
        }
    }
    st.r[16..20].copy_from_slice(&v[16..20]);
    st.pc = v[20] & 0xFF_FFFF;
    st.r[DMAS..DMAS + 4].copy_from_slice(&v[21..25]);
    st.r[DMAD..DMAD + 4].copy_from_slice(&v[25..29]);
    for i in 0..4 {
        st.r[DMAC + i] = v[29 + i];
    }
    st.r[INTNEST] = v[33];
    let f = &v[34..40];
    st.r[CF] = f[0];
    st.r[NF] = f[1];
    st.r[VF] = f[2];
    st.r[HF] = f[3];
    st.r[ZF] = f[4];
    st.r[SF] = f[5];
    let a = &v[40..46];
    st.r[ALT] = a[0] | a[1] << 1 | a[2] << 2 | a[3] << 4 | a[4] << 6 | a[5] << 7;
    st.r[RFP] = v[46];
    st.r[IFF] = v[47];
    st.halted = v[48];
    st
}

/// Différences entre deux états : (registres hors drapeaux et mémoire, drapeaux qui diffèrent).
fn diff(got: &State, want: &State, excluded: u32) -> (bool, u32) {
    let mut other = got.pc & 0xFF_FFFF != want.pc || got.halted != want.halted;
    let mut flags = 0;
    for i in 0..REGS {
        let m = if i == INTNEST { 0xFFFF } else { u32::MAX };
        if got.r[i] & m != want.r[i] & m {
            if (CF..=SF).contains(&i) {
                flags |= 1 << (i - CF);
            } else {
                other = true;
            }
        }
    }
    (other, flags & !excluded)
}

/// Drapeaux écartés : V de DIV et DIVS (le manuel le tire du quotient, ares du reste) ; voir `division`.
fn excluded(family: &str) -> u32 {
    if family.contains("_DIV") {
        1 << (VF - CF)
    } else {
        0
    }
}

/// Vecteurs écartés, où ares s'éloigne du manuel ou code ce qu'il ne définit pas.
fn skipped(family: &str, op: &[u8], st: &State) -> bool {
    let last = *op.last().unwrap();
    let a = st.r[st.r[RFP] as usize * 4] as u8;
    // LDI, CPI... : définis pour (R) seulement.
    let block = ["_LDI", "_LDD", "_CPI", "_CPD"].iter().any(|b| family.ends_with(b) || family.ends_with(&format!("{b}R")));
    (block && (op[0] >= 0xC0 || op[0] & 8 != 0))
        // (-R), (R+) : pas 3 indéfini.
        || (op[0] >= 0xC0 && op[0] & 15 >= 4 && op[0] & 15 <= 5 && op[1] & 3 == 3)
        // MDEC : ares teste (r & m) == m, le manuel r mod # = 0 ; MINC2, MINC4 : bits sous le pas ignorés.
        || family.contains("MDEC")
        || family.contains("MINC2")
        || family.contains("MINC4")
        // STCF : numéro de bit non réduit à 4 bits.
        || (family.starts_with("REG") && family.ends_with("STCF_IMM") && last & 0xF0 != 0)
        || (family.contains("STCF_A") && a & 0xF0 != 0)
        // DMAM3 (2E) : range dans l'octet suivant.
        || (family.starts_with("REG_B") && family.contains("LDC") && last == 0x2E)
}

#[derive(Default, Clone)]
struct Tally {
    n: u32,
    bad: u32,
    flags_only: u32,
    flags: u32,
    skipped: u32,
    sample: Option<String>,
}

fn sst_form(path: &std::path::Path, rig: &mut Rig, flat: &mut Flat, limit: u32, jit: bool) -> (String, Tally) {
    let data = std::fs::read(path).unwrap();
    let mut r = Rd(&data, 8);
    assert_eq!(&data[..8], b"T9SSTB1\0");
    r.u32();
    let count = r.u32();
    let family = String::from_utf8(r.bytes()).unwrap();
    let mut t = Tally::default();
    for k in 0..count {
        let name = String::from_utf8(r.bytes()).unwrap();
        let op = r.bytes();
        let (a, b) = (r.state(), r.state());
        let (ra, rb) = (r.ram(), r.ram());
        let n = r.u32() as usize;
        r.1 += n * (8 + 5 * 4);
        if k >= limit {
            continue;
        }
        let (st, mut want) = (to_state(&a), to_state(&b));
        if skipped(&family, &op, &st) {
            t.skipped += 1;
            continue;
        }
        // Manuel : Z prend le complément du bit ; ares range le bit lui-même.
        if family.contains("TSET") {
            want.r[ZF] ^= 1;
        }
        let start = st.pc;
        let repeat = ["LDIR", "LDDR", "CPIR", "CPDR"].iter().any(|f| family.ends_with(f));
        let (got, mem) = if jit {
            for &(x, v) in &ra {
                rig.bus.set(x, v as u8);
            }
            let maps = (rig.core.st.read_map, rig.core.st.write_map, rig.core.st.helpers);
            rig.core.st = st;
            (rig.core.st.read_map, rig.core.st.write_map, rig.core.st.helpers) = maps;
            rig.block(1);
            // Transferts et recherches répétés : une itération par bloc.
            let mut left = 70_000;
            while repeat && rig.core.st.pc == start && left > 0 {
                left -= 1;
                rig.again();
            }
            let m: Vec<u8> = rb.iter().map(|&(x, _)| rig.bus.ram[x as usize]).collect();
            (rig.core.st.clone(), m)
        } else {
            for &(x, v) in &ra {
                flat.set(x, v as u8);
            }
            let mut s = st;
            Interp::step(&mut s, flat, 0, &mut Fetch::default());
            let mut left = 70_000;
            while repeat && s.pc == start && left > 0 {
                left -= 1;
                Interp::step(&mut s, flat, 0, &mut Fetch::default());
            }
            let m: Vec<u8> = rb.iter().map(|&(x, _)| flat.ram[x as usize]).collect();
            (s, m)
        };
        let bad_mem = rb.iter().zip(&mem).find(|((_, v), m)| *v as u8 != **m);
        let (other, flags) = diff(&got, &want, excluded(&family));
        t.n += 1;
        if other || bad_mem.is_some() {
            t.bad += 1;
            if t.sample.is_none() {
                let regs: Vec<String> = (0..REGS).filter(|&i| got.r[i] != want.r[i]).map(|i| format!("r{i}: {:X} attendu {:X}", got.r[i], want.r[i])).collect();
                t.sample = Some(format!("{name} {op:02X?} pc {:06X}/{:06X} halt {}/{} {regs:?} mem {bad_mem:X?}", got.pc, want.pc, got.halted, want.halted));
            }
        } else if flags != 0 {
            t.flags_only += 1;
            t.flags |= flags;
            if t.sample.is_none() {
                t.sample = Some(format!("{name} {op:02X?} F {:02X} attendu {:02X}, avant {:02X}", got.f(), want.f(), to_state(&a).f()));
            }
        }
        if jit {
            rig.bus.clear();
            // Écritures directes : remises à zéro d'après les vecteurs.
            for &(x, _) in &rb {
                rig.bus.ram[x as usize] = 0;
            }
        } else {
            flat.clear();
        }
    }
    (family, t)
}

/// Vecteurs publics (dérivés d'ares) : chaque forme d'instruction.
#[test]
fn sst() {
    let Ok(dir) = std::env::var("TLCS900H_SST") else { return };
    let limit: u32 = std::env::var("SST_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX);
    let jit = std::env::var("SST_INTERP").is_err();
    let only = std::env::var("SST_ONLY").unwrap_or_default();
    let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_string_lossy().contains(&only)).collect();
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let (mut rig, mut flat) = (Rig::new(), Flat::new());
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    let r = sst_form(f, &mut rig, &mut flat, limit, jit);
                    out.lock().unwrap().push(r);
                }
            });
        }
    });
    let mut out = out.into_inner().unwrap();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    let (mut n, mut bad, mut flags, mut skip) = (0, 0, 0, 0);
    let mut forms = 0;
    let max: usize = std::env::var("SST_SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    for (name, t) in &out {
        n += t.n;
        bad += t.bad;
        flags += t.flags_only;
        skip += t.skipped;
        if t.bad + t.flags_only > 0 {
            forms += 1;
            if forms <= max {
                println!("{name} : {} faux, {} drapeaux ({:06b}) sur {} ; {}", t.bad, t.flags_only, t.flags, t.n, t.sample.as_deref().unwrap_or(""));
            }
        }
    }
    println!("{} formes, {n} vecteurs ({skip} écartés) : {bad} faux, {flags} drapeaux seuls ; {forms} formes touchées", out.len());
    assert_eq!(bad + flags, 0);
}

// --- Programmes au hasard ---

pub fn random_state(rng: &mut Rng) -> State {
    let mut st = State::default();
    for i in 0..20 {
        st.r[i] = match rng.next() % 4 {
            0 => rng.next() & 0xFFFF,
            1 => rng.next() & 0xFF,
            2 => rng.next() & 0x3FFF | 0x10_0000,
            _ => rng.next(),
        };
    }
    for i in CF..=SF {
        st.r[i] = rng.next() & 1;
    }
    st.r[ALT] = rng.next() & 0xD7;
    st.r[IFF] = rng.next() & 7;
    st.r[RFP] = rng.next() & 3;
    st.credit = rng.next() % 17;
    st.r[INTNEST] = rng.next() & 0xFF;
    for i in 0..4 {
        st.r[DMAS + i] = rng.next();
        st.r[DMAD + i] = rng.next();
        st.r[DMAC + i] = rng.next() & 0xFF_FFFF;
    }
    // Code tantôt en cartouche, en RAM, en zone neutre (trois barèmes de durée).
    st.pc = match rng.next() % 3 {
        0 => 0x20_0000 + (rng.next() & 0xFFFF),
        1 => 0x5000 + (rng.next() & 0xFFF),
        _ => 0x12_0000 + (rng.next() & 0xFFFF),
    };
    st
}

/// Une suite d'octets qui tombe souvent sur des instructions valides.
fn random_code(rng: &mut Rng) -> Vec<u8> {
    let mut v = Vec::new();
    while v.len() < 32 {
        match rng.next() % 8 {
            0 => v.push(rng.next() as u8 & 0x7F),
            1 | 2 | 3 => {
                v.push(0xC8 + (rng.next() % 3 * 16 + rng.next() % 8) as u8);
                v.push(rng.next() as u8);
                v.push(rng.next() as u8);
            }
            4 | 5 => {
                v.push(0x80 + (rng.next() % 64) as u8);
                v.push(rng.next() as u8);
                v.push(rng.next() as u8);
            }
            6 => {
                v.push(0xC0 + (rng.next() % 4 * 16 + [0, 1, 2, 3, 4, 5, 7][rng.next() as usize % 7]) as u8);
                v.push([0xE0, 0xE4, 0xF0, 0xE1, 0x03, 0x07, 0xE8, 0x31, 0xD4][rng.next() as usize % 9]);
                for _ in 0..3 {
                    v.push(rng.next() as u8);
                }
            }
            _ => {
                v.push(0xC0 + (rng.next() % 4 * 16) as u8 + 1);
                v.push(rng.next() as u8);
                v.push(0x41);
                v.push(rng.next() as u8);
            }
        }
    }
    v
}

#[test]
fn random_programs() {
    let rounds: u32 = std::env::var("NGP_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(60_000);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut rig = Rig::new();
    let mut bus = Flat::new();
    let (mut bad, mut steps, mut skipped) = (0, 0u64, 0);
    for round in 0..rounds {
        let mut st = random_state(&mut rng);
        let code = random_code(&mut rng);
        let start = st.pc;
        for (i, &v) in code.iter().enumerate() {
            bus.set(start + i as u32, v);
            rig.bus.set(start + i as u32, v);
        }
        for _ in 0..32 {
            let (a, v) = (0x10_0000 + (rng.next() & 0x3FFF), rng.next() as u8);
            bus.set(a, v);
            rig.bus.set(a, v);
        }
        let maps = (rig.core.st.read_map, rig.core.st.write_map, rig.core.st.helpers);
        rig.core.st = st.clone();
        (rig.core.st.read_map, rig.core.st.write_map, rig.core.st.helpers) = maps;
        let limit = 1 + (round % 8) as usize;
        let c = rig.block(limit);
        let mark = bus.log.len();
        let (mut done, mut fetch, mut n) = (0, Fetch::default(), 0);
        let credit = st.credit;
        while done - credit.min(fetch.early) < c && n < limit && st.halted == 0 {
            done += Interp::step(&mut st, &mut bus, done, &mut fetch);
            n += 1;
        }
        done -= credit.min(fetch.early);
        st.credit = fetch.left();
        steps += n as u64;
        let end = start + code.len() as u32 + 16;
        let skip = bus.log[mark..].iter().any(|&a| a >= start && a < end);
        skipped += skip as u32;
        let j = &rig.core.st;
        let mut touched = bus.log.clone();
        touched.extend(&rig.bus.log);
        let mem = touched.iter().find(|&&a| bus.ram[a as usize] != rig.bus.ram[a as usize]);
        let same = st.r == j.r && st.pc == j.pc && st.halted == j.halted && st.credit == j.credit && done == c && mem.is_none();
        if !same && !skip {
            bad += 1;
            if bad <= 4 {
                println!("limite {limit}, {n} pas, {done} cycles contre {c}, en {start:X} : {:02X?} mémoire {mem:X?}", &code[..24]);
                println!("   interpréteur {:X?} {:X}", st.r, st.pc);
                println!("   recompilé    {:X?} {:X}", j.r, j.pc);
            }
        }
        for a in touched {
            bus.ram[a as usize] = 0;
            rig.bus.ram[a as usize] = 0;
        }
        bus.log.clear();
        rig.bus.log.clear();
    }
    println!("{rounds} blocs ({steps} instructions), {bad} différents, {skipped} écartés (programme qui se réécrit)");
    assert_eq!(bad, 0);
}

/// Le code se traduit aussi pour ARM64, sans relocalisation.
#[test]
fn arm64() {
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::settings::{self, Configurable};
    let mut f = settings::builder();
    f.set("opt_level", "none").unwrap();
    f.set("enable_probestack", "false").unwrap();
    f.set("preserve_frame_pointers", "true").unwrap();
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-unknown-linux-gnu").unwrap().finish(settings::Flags::new(f)).unwrap();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for _ in 0..4000 {
        let code = random_code(&mut rng);
        let b = build(&*isa, &|a| code[a as usize & 31], 0x20_0000, 8, (rng.next() & 3) as usize);
        let mut ctx = cranelift_codegen::Context::for_function(b.func);
        let c = ctx.compile(&*isa, &mut ControlPlane::default()).map_err(|e| format!("{:?}", e.inner)).unwrap();
        assert!(c.buffer.relocs().is_empty());
    }
}
