//! Exécution du code traduit : table des régions, traduction à la demande, cache par jeu (d'après le contenu du
//! code), vérification par l'interpréteur.
//!
//! Le code ARM modifié doit être signalé par le programme (synchronisation des caches) : `invalidate`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::decode::{M, V};
use super::recomp::{self, Mode};
use super::*;
use crate::jit::{hash, Jit};

type RegionFn = unsafe extern "C" fn(*mut Cpu, usize);

pub struct Engine {
    pub cpu: Box<Cpu>,
    pub jit: Jit,
    table: Vec<Slot>,
    /// Toutes les régions connues, par clé.
    regions: HashMap<u64, usize>,
    /// Régions traduites, par contenu.
    by_hash: HashMap<(u64, u64), usize>,
    code: std::collections::BTreeMap<(u64, u64), Vec<u8>>,
    unsaved: usize,
    dir: Option<PathBuf>,
    tramp: usize,
    pub verify: bool,
    /// Essais : interpréteur seul.
    pub interp: bool,
    pub checked: u64,
    pub mismatches: u64,
    pub report: Vec<String>,
    pub compiled: u64,
    pub translated: u64,
    pub compile_time: f64,
}

unsafe extern "C" fn h_fault(c: *mut Cpu, a: u32) {
    unsafe { (*c).fault(a) }
}
unsafe extern "C" fn h_vfp(c: *mut Cpu, op: u32, d: u64, n: u64, m: u64) -> u64 {
    let v: V = unsafe { std::mem::transmute(op as u8) };
    vfp::arith(v, op >> 8 & 1 != 0, d, n, m, unsafe { (*c).s.fpscr })
}
unsafe extern "C" fn h_vfpx(c: *mut Cpu, op: u64) {
    let (o, dbl, d, n, m, imm) = recomp::unpack_vfp(op);
    vfp::exec(unsafe { &mut (*c).s }, o, dbl, d, n, m, imm);
}
unsafe extern "C" fn h_neon(c: *mut Cpu, op: u64) {
    neon::exec(unsafe { &mut (*c).s }, &recomp::unpack_neon(op));
}
unsafe extern "C" fn h_ls(c: *mut Cpu, op: u64, a: u32) {
    neon::load_store(unsafe { &mut *c }, &recomp::unpack_ls(op), a);
}
unsafe extern "C" fn h_media(op: u32, imm: u32, a: u32, b: u32, ge: u32) -> u64 {
    let m: M = unsafe { std::mem::transmute(op as u8) };
    interp::media(m, imm, a, b, ge)
}
unsafe extern "C" fn h_note(c: *mut Cpu, a: u32, n: u32) {
    let c = unsafe { &mut *c };
    if c.mem.ok(a, n) {
        c.note(a, n)
    }
}
/// Genres : 0 LDREX, 1 STREX, 2 SWP.
unsafe extern "C" fn h_excl(c: *mut Cpu, a: u32, v: u64, k: u32) -> u64 {
    let c = unsafe { &mut *c };
    let n = k & 255;
    if !c.check(a, n) {
        return 0;
    }
    let rd = |c: &Cpu| match n {
        1 => c.mem.r8(a) as u64,
        2 => c.mem.r16(a) as u64,
        4 => c.mem.r32(a) as u64,
        _ => c.mem.r64(a),
    };
    let wr = |c: &mut Cpu| {
        c.note(a, n);
        match n {
            1 => c.mem.w8(a, v as u8),
            2 => c.mem.w16(a, v as u16),
            4 => c.mem.w32(a, v as u32),
            _ => c.mem.w64(a, v),
        }
    };
    match k >> 8 {
        0 => {
            c.ex_on = 1;
            c.ex_addr = a;
            rd(c)
        }
        1 => {
            let ok = c.ex_on != 0 && c.ex_addr == a;
            if ok {
                wr(c);
            }
            c.ex_on = 0;
            !ok as u64
        }
        _ => {
            let o = rd(c);
            wr(c);
            o
        }
    }
}

impl Engine {
    pub fn new(mem: Mem, dir: Option<&Path>) -> Result<Engine, String> {
        if let Some(d) = dir {
            let _ = std::fs::create_dir_all(d);
        }
        let mut jit = Jit::new(dir, 0)?;
        let f = recomp::trampoline(&*jit.isa);
        let (t, _) = jit.compile_code(0, f)?;
        let mut cpu = Box::new(Cpu::new(mem));
        cpu.helpers = [
            h_fault as *const () as usize,
            h_vfp as *const () as usize,
            h_vfpx as *const () as usize,
            h_neon as *const () as usize,
            h_ls as *const () as usize,
            h_media as *const () as usize,
            h_note as *const () as usize,
            h_excl as *const () as usize,
        ];
        let mut table = vec![Slot { key: u64::MAX, f: 0 }; SLOTS];
        cpu.table = table.as_mut_ptr();
        let mut e = Engine {
            cpu,
            jit,
            table,
            regions: HashMap::new(),
            by_hash: HashMap::new(),
            code: Default::default(),
            unsaved: 0,
            dir: dir.map(Path::to_path_buf),
            tramp: t as usize,
            verify: false,
            interp: false,
            checked: 0,
            mismatches: 0,
            report: Vec::new(),
            compiled: 0,
            translated: 0,
            compile_time: 0.0,
        };
        e.load_cache();
        Ok(e)
    }

    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        self.invalidate();
    }

    /// Le code a pu changer : les régions sont retrouvées par leur contenu au prochain passage.
    pub fn invalidate(&mut self) {
        self.table.fill(Slot { key: u64::MAX, f: 0 });
        self.regions.clear();
    }

    fn mode(&self) -> Mode {
        Mode { soft: self.cpu.s.fpscr & recomp::SOFT_BITS != 0, verify: self.verify, base: self.cpu.mem.base, size: self.cpu.mem.size }
    }

    fn translate(&mut self, pc: u32, it: u32, mode: Mode) -> Result<usize, String> {
        let t = std::time::Instant::now();
        let region = recomp::discover(&self.cpu.mem, pc, it, mode);
        let k = (recomp::key(pc, it, mode.soft), region.hash);
        if let Some(&f) = self.by_hash.get(&k) {
            return Ok(f);
        }
        let func = recomp::build(&*self.jit.isa, &region, mode);
        let (f, bytes) = self.jit.compile_code(0, func)?;
        if !mode.verify {
            self.code.insert(k, bytes);
            self.unsaved += 1;
        }
        self.compiled += 1;
        self.translated += region.instructions as u64;
        self.by_hash.insert(k, f as usize);
        self.compile_time += t.elapsed().as_secs_f64();
        Ok(f as usize)
    }

    fn lookup(&mut self) -> Result<usize, String> {
        let (pc, it) = (self.cpu.s.r[15], self.cpu.s.it);
        let mode = self.mode();
        let k = recomp::key(pc, it, mode.soft);
        let s = self.table[recomp::index(pc)];
        if s.key == k {
            return Ok(s.f as usize);
        }
        let f = match self.regions.get(&k) {
            Some(&f) => f,
            None => {
                let f = self.translate(pc, it, mode)?;
                self.regions.insert(k, f);
                f
            }
        };
        self.table[recomp::index(pc)] = Slot { key: k, f: f as u64 };
        Ok(f)
    }

    /// Exécute jusqu'à ce que `left` soit épuisé ou qu'un événement se produise.
    pub fn run(&mut self) -> Result<(), String> {
        while self.cpu.left > 0 && self.cpu.event == EV_NONE {
            let pc = self.cpu.s.r[15];
            if !self.cpu.mem.ok(pc & !1, 2) || pc & 3 == 2 {
                self.cpu.event = EV_BAD;
                self.cpu.code = pc;
                return Ok(());
            }
            if self.interp {
                self.cpu.step();
                self.cpu.left -= 1;
                continue;
            }
            let f = self.lookup()?;
            if self.verify {
                self.run_verified(f);
            } else {
                // SAFETY : code produit par le traducteur pour cet état.
                unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(&mut *self.cpu, f) }
            }
            if self.cpu.faulted != 0 {
                self.cpu.event = EV_FAULT;
                self.cpu.code = self.cpu.fault_addr;
            }
        }
        Ok(())
    }

    /// Bloc traduit, puis les mêmes instructions par l'interpréteur, et comparaison.
    fn run_verified(&mut self, f: usize) {
        let before = self.cpu.s.clone();
        let ex = (self.cpu.ex_on, self.cpu.ex_addr);
        self.cpu.log.clear();
        self.cpu.logging = true;
        let left = self.cpu.left;
        unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(&mut *self.cpu, f) }
        let mut n = left - self.cpu.left;
        let (after, mut ev, code) = (self.cpu.s.clone(), self.cpu.event, self.cpu.code);
        if self.cpu.faulted != 0 {
            ev = EV_FAULT;
        }
        let log = std::mem::take(&mut self.cpu.log);
        let new: Vec<u8> = log.iter().map(|e| self.cpu.mem.r8(e.0)).collect();
        for &(a, o) in log.iter().rev() {
            self.cpu.mem.w8(a, o);
        }
        self.cpu.logging = false;
        self.cpu.s = before.clone();
        (self.cpu.ex_on, self.cpu.ex_addr) = ex;
        self.cpu.event = EV_NONE;
        while n > 0 && self.cpu.event == EV_NONE {
            self.cpu.step();
            n -= 1;
        }
        self.checked += 1;
        let mut d = None;
        if ev != self.cpu.event {
            d = Some(format!("événement {ev} au lieu de {}", self.cpu.event));
        } else if ev != EV_FAULT {
            if let Some(k) = log.iter().zip(&new).position(|(e, v)| self.cpu.mem.r8(e.0) != *v) {
                d = Some(format!("mémoire {:08x} : {:02x} au lieu de {:02x}", log[k].0, new[k], self.cpu.mem.r8(log[k].0)));
            } else {
                d = diff(&after, &self.cpu.s);
            }
        }
        if let Some(d) = d {
            self.mismatches += 1;
            if self.report.len() < 20 {
                let pc = before.r[15];
                let ops: Vec<String> = (0..12).map(|i| format!("{:04x}", self.cpu.mem.r16((pc & !1) + 2 * i))).collect();
                self.report.push(format!("bloc {pc:08x} : {d} [{}]", ops.join(" ")));
            }
        }
        self.cpu.event = ev;
        self.cpu.code = code;
    }

    // --- Cache ---

    fn cache_file(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("arm7-{}.bin", std::env::consts::ARCH)))
    }
    fn version() -> u64 {
        let mut h = 0u64;
        for s in [include_str!("recomp.rs"), include_str!("decode.rs"), include_str!("mod.rs"), include_str!("engine.rs"), include_str!("interp.rs"), include_str!("vfp.rs"), include_str!("neon.rs"), include_str!("../jit/mod.rs")] {
            h = h.rotate_left(7) ^ hash(s.as_bytes());
        }
        h
    }
    fn load_cache(&mut self) {
        let Some(p) = self.cache_file() else { return };
        let Ok(d) = std::fs::read(p) else { return };
        if d.len() < 8 || d[..8] != (Self::version() ^ self.cpu.mem.size as u64 ^ (self.cpu.mem.base as u64) << 32).to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 20 <= d.len() {
            let k = u64::from_le_bytes(d[at..at + 8].try_into().unwrap());
            let h = u64::from_le_bytes(d[at + 8..at + 16].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 16..at + 20].try_into().unwrap()) as usize;
            at += 20;
            if at + n > d.len() {
                break;
            }
            if let Ok(f) = self.jit.place(&d[at..at + n]) {
                self.by_hash.insert((k, h), f as usize);
                self.code.insert((k, h), d[at..at + n].to_vec());
            }
            at += n;
        }
    }
    pub fn save_cache(&mut self) {
        let Some(p) = self.cache_file() else { return };
        if self.unsaved == 0 {
            return;
        }
        let mut out = (Self::version() ^ self.cpu.mem.size as u64 ^ (self.cpu.mem.base as u64) << 32).to_le_bytes().to_vec();
        for ((k, h), b) in &self.code {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, out).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
            self.unsaved = 0;
        }
    }
    pub fn blocks(&self) -> usize {
        self.by_hash.len()
    }
}

/// Première différence entre deux états.
pub fn diff(a: &Regs, b: &Regs) -> Option<String> {
    let (a, b) = (a.normal(), b.normal());
    for i in 0..16 {
        if a.r[i] != b.r[i] {
            return Some(format!("r{i} {:08x} au lieu de {:08x}", a.r[i], b.r[i]));
        }
    }
    for i in 0..32 {
        if a.d[i] != b.d[i] {
            return Some(format!("d{i} {:016x} au lieu de {:016x}", a.d[i], b.d[i]));
        }
    }
    let l = |r: &Regs| [("apsr", r.apsr()), ("it", r.it), ("fpscr", r.fpscr), ("fnzcv", r.fnzcv), ("qc", r.qc), ("tls", r.tls_rw)];
    l(&a).iter().zip(&l(&b)).find(|(x, y)| x.1 != y.1).map(|(x, y)| format!("{} {:08x} au lieu de {:08x}", x.0, x.1, y.1))
}
