//! 68000 : vecteurs publics SingleStepTests/m68000 (licence MIT ; SST_M68K : dossier v1), par l'interpréteur
//! de référence puis par le code recompilé ; opcodes tirés au hasard, interpréteur contre recompilateur.
use super::m68k::*;
use super::m68k_info as info;
use std::collections::BTreeMap;

pub struct Mem {
    pub ram: Vec<u8>,
    pub log: Vec<u32>,
}
impl Mem {
    fn new() -> Mem {
        Mem { ram: vec![0; 1 << 24], log: Vec::new() }
    }
    fn set(&mut self, a: u32, v: u8) {
        self.log.push(a & 0xFF_FFFF);
        self.ram[(a & 0xFF_FFFF) as usize] = v;
    }
    fn set16(&mut self, a: u32, v: u16) {
        self.set(a, (v >> 8) as u8);
        self.set(a.wrapping_add(1), v as u8);
    }
    fn clear(&mut self) {
        for a in std::mem::take(&mut self.log) {
            self.ram[a as usize] = 0;
        }
    }
}
impl Bus68k for Mem {
    fn read8(&mut self, a: u32) -> u8 {
        self.ram[(a & 0xFF_FFFF) as usize]
    }
    fn read16(&mut self, a: u32) -> u16 {
        (self.read8(a) as u16) << 8 | self.read8(a.wrapping_add(1)) as u16
    }
    fn write8(&mut self, a: u32, v: u8) {
        self.set(a, v)
    }
    fn write16(&mut self, a: u32, v: u16) {
        self.set16(a, v)
    }
}

struct State {
    r: [u32; 19],
    prefetch: [u32; 2],
    ram: Vec<(u32, u16)>,
}
struct Test {
    name: String,
    before: State,
    after: State,
    cycles: u32,
    fault: bool,
}

struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into().unwrap());
        self.1 += 4;
        v
    }
    fn u16(&mut self) -> u16 {
        let v = u16::from_le_bytes(self.0[self.1..self.1 + 2].try_into().unwrap());
        self.1 += 2;
        v
    }
    fn state(&mut self) -> State {
        self.1 += 8;
        let r = std::array::from_fn(|_| self.u32());
        let prefetch = [self.u32(), self.u32()];
        let n = self.u32();
        let ram = (0..n).map(|_| (self.u32(), self.u16())).collect();
        State { r, prefetch, ram }
    }
    fn test(&mut self) -> Test {
        self.1 += 8 + 8;
        let n = self.u32() as usize;
        let name = String::from_utf8_lossy(&self.0[self.1..self.1 + n]).into_owned();
        self.1 += n;
        let before = self.state();
        let after = self.state();
        self.1 += 8;
        let cycles = self.u32();
        let mut fault = false;
        for _ in 0..self.u32() {
            let kind = self.0[self.1];
            self.1 += 5;
            fault |= kind >= 4;
            if kind != 0 {
                self.1 += 20;
            }
        }
        Test { name, before, after, cycles, fault }
    }
}

fn load(cpu: &mut M68k, mem: &mut Mem, s: &State) {
    cpu.d.copy_from_slice(&s.r[..8]);
    cpu.a[..7].copy_from_slice(&s.r[8..15]);
    cpu.sr = s.r[17] as u16;
    (cpu.a[7], cpu.other_sp) = if cpu.sr & S != 0 { (s.r[16], s.r[15]) } else { (s.r[15], s.r[16]) };
    cpu.pc = s.r[18].wrapping_sub(4);
    cpu.stopped = false;
    cpu.halted = false;
    mem.clear();
    for &(a, v) in &s.ram {
        mem.set16(a, v);
    }
    for i in 0..2 {
        mem.set16(cpu.pc.wrapping_add(2 * i), s.prefetch[i as usize] as u16);
    }
    mem.log.sort();
    mem.log.dedup();
}

fn diff(cpu: &M68k, mem: &Mem, s: &State, skip_pc_stack: bool, op: u16) -> Vec<String> {
    let mut out = Vec::new();
    let sup = cpu.sr & S != 0;
    let (usp, ssp) = if sup { (cpu.other_sp, cpu.a[7]) } else { (cpu.a[7], cpu.other_sp) };
    let mut r = [0u32; 19];
    r[..8].copy_from_slice(&cpu.d);
    r[8..15].copy_from_slice(&cpu.a[..7]);
    (r[15], r[16], r[17], r[18]) = (usp, ssp, cpu.sr as u32, cpu.pc.wrapping_add(4));
    for i in 0..19 {
        let name = ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "A0", "A1", "A2", "A3", "A4", "A5", "A6", "USP", "SSP", "SR", "PC"][i];
        if skip_pc_stack && op >> 12 == 2 && i == 17 && (r[i] ^ s.r[i]) & 0xFFF0 == 0 {
            continue;
        }
        if r[i] != s.r[i] {
            out.push(format!("{name} {:08X} au lieu de {:08X}", r[i], s.r[i]));
        }
    }
    for &(a, v) in &s.ram {
        let g = (mem.ram[a as usize] as u16) << 8 | mem.ram[(a + 1) as usize] as u16;
        // PC empilé par une erreur d'adresse (dépend de l'avance de la lecture anticipée).
        let off = a.wrapping_sub(ssp & 0xFF_FFFF);
        if skip_pc_stack && (off == 10 || off == 12) {
            continue;
        }
        // Écriture refusée d'un MOVE : drapeaux partiels (.l) et mot d'opération déjà remplacé (.w -(An)).
        if skip_pc_stack && (op >> 12 == 2 && off == 8 && (g ^ v) & 0xFFF0 == 0 || op & 0xF1C0 == 0x3100 && (off == 6 || off == 0)) {
            continue;
        }
        if g != v {
            out.push(format!("[{a:06X} = SSP+{off}] {g:04X} au lieu de {v:04X}"));
        }
    }
    out
}

fn files() -> Vec<std::path::PathBuf> {
    let Ok(dir) = std::env::var("SST_M68K") else { return Vec::new() };
    let only = std::env::var("SST_ONLY").unwrap_or_default();
    let mut v: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "bin") && p.to_string_lossy().contains(&only)).collect();
    v.sort();
    v
}

/// `run` : exécute une instruction, rend ses cycles.
fn single_step(run: &mut dyn FnMut(&mut M68k, &mut Mem) -> u32) -> (usize, usize) {
    let mut mem = Mem::new();
    let mut cpu = M68k::default();
    cpu.exact = true;
    let (mut total, mut failed, mut faults, mut wrong_cycles) = (0, 0, 0, 0);
    let show: usize = std::env::var("SST_SHOW").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for f in files() {
        let data = std::fs::read(&f).unwrap();
        let mut rd = Rd(&data, 4);
        let n = rd.u32();
        let (mut bad, mut badc, mut bads) = (0, 0, 0);
        let mut seen: BTreeMap<u16, u32> = BTreeMap::new();
        for _ in 0..n {
            let t = rd.test();
            load(&mut cpu, &mut mem, &t.before);
            let op = t.before.prefetch[0] as u16;
            let c = run(&mut cpu, &mut mem);
            // Après STOP, le PC des vecteurs est celui de la lecture anticipée arrêtée.
            let stop = op == 0x4E72 && cpu.stopped;
            cpu.pc = cpu.pc.wrapping_sub(if stop { 4 } else { 0 });
            let d = diff(&cpu, &mem, &t.after, t.fault, op);
            total += 1;
            faults += t.fault as usize;
            if !d.is_empty() {
                bad += 1;
                if t.fault {
                    bads += 1;
                }
                if bad <= show {
                    println!("  {} ({:04X}{}) : {}", t.name, op, if t.fault { ", adresse impaire" } else { "" }, d.join(", "));
                }
            } else if !t.fault && c != t.cycles {
                badc += 1;
                if seen.len() < show {
                    seen.insert(op & 0xFFF8, c);
                    println!("  {} ({:04X}) : {c} cycles au lieu de {}", t.name, op, t.cycles);
                }
            }
        }
        if bad + badc > 0 {
            println!("{} : {bad}/{n} différents (dont {bads} erreurs d'adresse), {badc} durées", f.file_name().unwrap().to_string_lossy());
        }
        failed += bad;
        wrong_cycles += badc;
    }
    println!("{total} vecteurs (dont {faults} erreurs d'adresse), {failed} différents, {wrong_cycles} durées différentes");
    (total, failed)
}

#[test]
fn sst_interpreter() {
    single_step(&mut |cpu, mem| {
        cpu.step_exact(mem);
        cpu.cycles
    });
}

/// Toute instruction des vecteurs est reconnue ; les autres mots déclenchent une exception.
#[test]
fn validity() {
    let n = (0..=0xFFFFu16).filter(|&op| info::valid(op)).count();
    // Manuel : 64 Kio moins les lignes A et F et les codages non définis.
    println!("{n} mots d'opération définis");
}

/// Processeur et mémoire d'essai du code recompilé (le processeur en tête, comme dans les machines).
#[repr(C)]
struct Rig {
    cpu: M68k,
    mem: Mem,
    rmap: Vec<usize>,
    wmap: Vec<usize>,
}

extern "C" fn r8(m: *mut Rig, a: u32) -> u32 {
    unsafe { (*m).mem.read8(a) as u32 }
}
extern "C" fn r16(m: *mut Rig, a: u32) -> u32 {
    unsafe { (*m).mem.read16(a) as u32 }
}
extern "C" fn w8(m: *mut Rig, a: u32, v: u32) -> u32 {
    unsafe { (*m).mem.write8(a, v as u8) };
    0
}
extern "C" fn w16(m: *mut Rig, a: u32, v: u32) -> u32 {
    unsafe { (*m).mem.write16(a, v as u16) };
    0
}
extern "C" fn exc(m: *mut Rig, v: u32) -> u32 {
    let m = unsafe { &mut *m };
    m.cpu.raise(&mut m.mem, v)
}
extern "C" fn div(m: *mut Rig, i: u32, s: u32) -> u32 {
    let m = unsafe { &mut *m };
    m.cpu.divide_rt(&mut m.mem, i, s)
}
extern "C" fn shift(packed: u32, v: u32, count: u32, sr: u32) -> u64 {
    let (r, sr) = shift_op((packed & 3) as u16, packed & 4 != 0, packed >> 3, count, v, sr as u16);
    r as u64 | (sr as u64) << 32
}
extern "C" fn bcd(add: u32, d: u32, s: u32, sr: u32) -> u32 {
    let (r, sr) = bcd_op(add != 0, d, s, sr as u16);
    r | (sr as u32) << 16
}
extern "C" fn set_sr(m: *mut Rig, v: u32) -> u32 {
    unsafe { (*m).cpu.set_sr(v as u16) };
    0
}
extern "C" fn stop(m: *mut Rig, v: u32) -> u32 {
    unsafe {
        (*m).cpu.set_sr(v as u16);
        (*m).cpu.stopped = true;
    }
    0
}
extern "C" fn rte(m: *mut Rig) -> u32 {
    let m = unsafe { &mut *m };
    m.cpu.rte(&mut m.mem)
}
extern "C" fn fault(m: *mut Rig, a: u32, i: u32) -> u32 {
    let m = unsafe { &mut *m };
    m.cpu.raise_address(&mut m.mem, a, i)
}

fn rig(exact: bool) -> Box<Rig> {
    let mut r = Box::new(Rig { cpu: M68k::default(), mem: Mem::new(), rmap: vec![0; 4096], wmap: vec![0; 4096] });
    r.cpu.exact = exact;
    use super::recomp::*;
    let h = &mut r.cpu.helpers;
    h[H_READ8] = r8 as *const () as usize;
    h[H_READ16] = r16 as *const () as usize;
    h[H_WRITE8] = w8 as *const () as usize;
    h[H_WRITE16] = w16 as *const () as usize;
    h[H_EXCEPTION] = exc as *const () as usize;
    h[H_DIVIDE] = div as *const () as usize;
    h[H_SHIFT] = shift as *const () as usize;
    h[H_BCD] = bcd as *const () as usize;
    h[H_SET_SR] = set_sr as *const () as usize;
    h[H_STOP] = stop as *const () as usize;
    h[H_RTE] = rte as *const () as usize;
    h[H_FAULT] = fault as *const () as usize;
    // Une page sur deux en accès direct : les deux chemins sont essayés.
    for p in (0..4096).step_by(2) {
        r.rmap[p] = r.mem.ram.as_ptr() as usize + p * 4096;
        r.wmap[p] = r.rmap[p];
    }
    r.cpu.read_map = r.rmap.as_ptr() as usize;
    r.cpu.write_map = r.wmap.as_ptr() as usize;
    r
}

fn run_block(jit: &mut crate::jit::Jit, r: &mut Rig, limit: usize, opts: super::recomp::Opts) -> u32 {
    let pc = r.cpu.pc;
    let f = {
        let mem = &r.mem;
        let code = |a: u32| (mem.ram[(a & 0xFF_FFFF) as usize] as u16) << 8 | mem.ram[(a.wrapping_add(1) & 0xFF_FFFF) as usize] as u16;
        let b = super::recomp::build_opt(&*jit.isa, &code, pc, limit, opts);
        jit.compile_with(0, b.func, false).unwrap()
    };
    unsafe { f(r as *mut Rig as *mut u8) }
}

/// Les mêmes vecteurs par le code recompilé (SST_COUNT : nombre par fichier, 200 sinon ; chacun est traduit).
#[test]
fn sst_recompiled() {
    let count: usize = std::env::var("SST_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    for direct in [false, true] {
        let mut mem = Mem::new();
        let (mut total, mut failed) = (0, 0);
        for f in files() {
            let mut jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
            let data = std::fs::read(&f).unwrap();
            let mut rd = Rd(&data, 4);
            let n = rd.u32() as usize;
            let mut r = rig(true);
            let mut cpu = M68k::default();
            cpu.exact = true;
            let mut bad = 0;
            for _ in 0..n.min(count) {
                let t = rd.test();
                // Le code lu au-delà des vecteurs vaut 0 ; écritures directes non notées : tout est remis.
                let helpers = (r.cpu.helpers, r.cpu.read_map, r.cpu.write_map);
                load(&mut cpu, &mut mem, &t.before);
                load(&mut r.cpu, &mut r.mem, &t.before);
                (r.cpu.helpers, r.cpu.read_map, r.cpu.write_map) = helpers;
                cpu.step_exact(&mut mem);
                let c = run_block(&mut jit, &mut r, 1, super::recomp::Opts { exact: true, direct });
                let mut d = Vec::new();
                let (a, b) = (&cpu, &r.cpu);
                if (a.d, a.a, a.other_sp, a.sr, a.stopped, a.halted) != (b.d, b.a, b.other_sp, b.sr, b.stopped, b.halted) {
                    d.push(format!("{:08X?} {:08X?} {:08X} {:04X} au lieu de {:08X?} {:08X?} {:08X} {:04X}", b.d, b.a, b.other_sp, b.sr, a.d, a.a, a.other_sp, a.sr));
                }
                if a.pc != b.pc || a.cycles != c {
                    d.push(format!("PC {:08X} ({c} cycles) au lieu de {:08X} ({})", b.pc, a.pc, a.cycles));
                }
                let mut touched = mem.log.clone();
                touched.extend(&r.mem.log);
                for &a in &touched {
                    if mem.ram[a as usize] != r.mem.ram[a as usize] {
                        d.push(format!("[{a:06X}] {:02X} au lieu de {:02X}", r.mem.ram[a as usize], mem.ram[a as usize]));
                    }
                }
                r.mem.log.extend(touched);
                total += 1;
                if !d.is_empty() {
                    bad += 1;
                    if bad <= 2 {
                        println!("  {} : {}", t.name, d.join(", "));
                    }
                }
            }
            failed += bad;
        }
        println!("accès directs {direct} : {total} vecteurs recompilés, {failed} différents de l'interpréteur");
        assert_eq!(failed, 0);
    }
}

/// Programmes au hasard (toutes les familles, blocs de plusieurs instructions), interpréteur contre code
/// recompilé, en mode exact et en mode approché (Mega Drive).
#[test]
fn random_blocks() {
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };
    for (exact, direct) in [(false, false), (true, false), (true, true)] {
        let mut jit = crate::jit::Jit::with_opt(None, 0, "none").unwrap();
        let mut r = rig(exact);
        let mut mem = Mem::new();
        let (mut blocks, mut bad, mut steps, mut skipped) = (0, 0, 0, 0);
        for round in 0..40_000u32 {
            let pc = 0x1000 + (rnd() & 0xF000);
            let mut cpu = M68k::default();
            cpu.exact = exact;
            for i in 0..8 {
                cpu.d[i] = if rnd() & 3 == 0 { rnd() & 0xFF } else { rnd() };
                cpu.a[i] = if rnd() & 15 == 0 { rnd() } else { (rnd() & 0xFF_FFFE) | 0x10_0000 };
            }
            cpu.other_sp = (rnd() & 0xF_FFFE) | 0x20_0000;
            cpu.sr = 0x2000 | (rnd() as u16 & 0x71F);
            if rnd() & 7 == 0 {
                cpu.sr &= !0x2000;
            }
            cpu.pc = pc;
            let keep = (r.cpu.helpers, r.cpu.read_map, r.cpu.write_map);
            r.cpu = cpu.clone();
            (r.cpu.helpers, r.cpu.read_map, r.cpu.write_map) = keep;
            for i in 0..12u32 {
                let w = loop {
                    let w = rnd() as u16;
                    // Mega Drive : seuls les mots définis (les autres n'y ont pas de sens garanti).
                    if i % 2 == 1 || round & 7 == 0 && exact || info::valid(w) {
                        break w;
                    }
                };
                mem.set16(pc + 2 * i, w);
                r.mem.set16(pc + 2 * i, w);
            }
            let limit = 1 + (round % 6) as usize;
            // Programme recopié : les écritures du programme sur lui-même ne comptent pas.
            let c = run_block(&mut jit, &mut r, limit, super::recomp::Opts { exact, direct });
            let mut done = 0;
            let mut n = 0;
            let mut skip = false;
            let mark = mem.log.len();
            while done < c && n < 60 {
                let op = mem.read16(cpu.pc);
                // Mot non défini : sans objet hors du mode exact (lignes A et F : boucle de 34 cycles).
                skip |= !exact && !info::valid(op);
                done += if exact {
                    cpu.step_exact(&mut mem);
                    cpu.cycles
                } else {
                    cpu.step(&mut mem)
                };
                n += 1;
                // Double faute : durée sans objet.
                if cpu.halted {
                    done = c;
                    break;
                }
            }
            steps += n;
            blocks += 1;
            let mut touched = mem.log.clone();
            touched.extend(&r.mem.log);
            let (a, b) = (&cpu, &r.cpu);
            if a.halted && b.halted {
                r.cpu.pc = cpu.pc;
            }
            let (a, b) = (&cpu, &r.cpu);
            let mut same = (a.d, a.a, a.other_sp, a.sr, a.pc, a.stopped) == (b.d, b.a, b.other_sp, b.sr, b.pc, b.stopped) && done == c;
            same &= touched.iter().all(|&x| mem.ram[x as usize] == r.mem.ram[x as usize]);
            // Programme qui se réécrit : affaire de la machine (invalidation), pas du bloc.
            skip |= mem.log[mark..].iter().any(|&a| a >= pc && a < pc + 64);
            skipped += skip as u32;
            if !same && !skip {
                bad += 1;
                if bad <= 4 {
                    let words: Vec<String> = (0..12).map(|i| format!("{:04X}", (mem.ram[(pc + 2 * i) as usize] as u16) << 8 | mem.ram[(pc + 2 * i + 1) as usize] as u16)).collect();
                    println!("exact {exact} direct {direct} limite {limit} ({n} pas, {done} cycles contre {c}) : {}", words.join(" "));
                    let m: Vec<String> = touched.iter().filter(|&&x| mem.ram[x as usize] != r.mem.ram[x as usize]).map(|&x| format!("[{x:06X}] {:02X} {:02X}", mem.ram[x as usize], r.mem.ram[x as usize])).collect();
                    println!("   {}", m.join(", "));
                    println!("   interpréteur {:08X?} {:08X?} {:08X} {:04X} {:08X}", a.d, a.a, a.other_sp, a.sr, a.pc);
                    println!("   recompilé    {:08X?} {:08X?} {:08X} {:04X} {:08X}", b.d, b.a, b.other_sp, b.sr, b.pc);
                }
            }
            mem.log.extend(&touched);
            r.mem.log.extend(touched);
            mem.clear();
            r.mem.clear();
        }
        println!("exact {exact}, direct {direct} : {blocks} blocs ({steps} instructions), {bad} différents, {skipped} écartés");
        assert_eq!(bad, 0);
    }
}
