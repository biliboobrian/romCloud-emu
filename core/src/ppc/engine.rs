//! Exécution du code traduit : dispatch, traduction à la demande, cache par jeu (d'après le contenu du code),
//! vérification bloc par bloc par l'interpréteur.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::recomp::{self, Mode};
use super::*;
use crate::jit::ahead::{Ahead, Live};
use crate::jit::{hash, kept, Jit};

type RegionFn = unsafe extern "C" fn(*mut Cpu, usize);

pub struct Engine {
    pub cpu: Box<Cpu>,
    jit: Jit,
    /// Régions déjà traduites, par contenu.
    by_hash: HashMap<(u32, u64), usize>,
    code: kept::Kept<kept::CodeMap>,
    /// Instructions du bloc d'une région (vérification).
    counts: HashMap<usize, u32>,
    file: Option<PathBuf>,
    tramp: usize,
    pub verify: bool,
    pub interp: bool,
    pub mismatches: u64,
    pub checked: u64,
    pub report: Vec<String>,
    pub compiled: u64,
    /// Traduction d'avance (`start_ahead`).
    pub ahead: Option<Ahead<super::ahead::Code>>,
    /// Attentes (`waiting`) : par adresse (adresse, passages, échecs), tours passés, tampons.
    waits: [(u32, i32, u32); 64],
    pub waits_skipped: u64,
    wait_log: Vec<Log>,
    wait_seen: HashMap<usize, u8>,
    /// Profil (PPC_PROF) : temps (ns) et passages par adresse d'entrée.
    pub prof: Option<HashMap<u32, (u64, u64)>>,
    pub translated: u64,
    pub loaded: u64,
    pub compile_time: f64,
    /// Essais (PPC_TRACE) : registres écrits à chaque passage à cette adresse.
    trace_pc: u32,
}

/// Faute d'accès hors du mode `faults` : l'accès est ignoré, l'état d'exception remis.
fn unfault(c: &mut Cpu, before: (u32, u32, [u32; 4])) {
    if c.faults {
        return;
    }
    c.s.msr = before.0;
    c.s.pc = before.1;
    for (i, s) in [SPR_DSISR, SPR_DAR, SPR_SRR0, SPR_SRR1].into_iter().enumerate() {
        c.sprs[s] = before.2[i];
    }
    c.event &= !EV_EXC;
    c.mode_changed();
}
fn before(c: &Cpu) -> (u32, u32, [u32; 4]) {
    (c.s.msr, c.s.pc, [c.sprs[SPR_DSISR], c.sprs[SPR_DAR], c.sprs[SPR_SRR0], c.sprs[SPR_SRR1]])
}

unsafe extern "C" fn h_load(c: *mut Cpu, ea: u32, n: u32) -> u64 {
    let c = unsafe { &mut *c };
    let b = before(c);
    match c.load(ea, n) {
        Ok(v) => v,
        Err(()) => {
            unfault(c, b);
            0
        }
    }
}
unsafe extern "C" fn h_store(c: *mut Cpu, ea: u32, n: u32, v: u64) {
    let c = unsafe { &mut *c };
    let b = before(c);
    if c.store(ea, n, v).is_err() {
        unfault(c, b);
    }
}
unsafe extern "C" fn h_interp(c: *mut Cpu, op: u32, pc: u32) -> u32 {
    let c = unsafe { &mut *c };
    c.slow_ops += 1;
    if let Some(m) = &mut c.slow_map {
        *m.entry(op).or_default() += 1;
    }
    c.s.pc = pc;
    c.npc = pc.wrapping_add(4);
    let _ = c.exec(op);
    c.s.pc = c.npc;
    c.event
}
unsafe extern "C" fn h_fp(c: *mut Cpu, k: u32, a: f64, b: f64, x: f64) -> f64 {
    let f = unsafe { &mut (*c).s.fpscr };
    let (a, b, x) = (a.to_bits(), b.to_bits(), x.to_bits());
    let r = match k {
        recomp::FK_PASS => {
            let mut g = *f & (3 | fpu::NI);
            fpu::rsp(&mut g, b)
        }
        recomp::FK_RSP => fpu::rsp(f, b),
        recomp::FK_CTIW => fpu::ctiw(f, b, 0),
        recomp::FK_CTIWZ => fpu::ctiw(f, b, 1),
        recomp::FK_RSQRTE => fpu::rsqrte(f, b),
        _ => interp::arith(f, k & 31, a, b, x, k & recomp::FK_DOUBLE == 0),
    };
    f64::from_bits(r.unwrap_or(fpu::DNAN))
}
unsafe extern "C" fn h_fcmp(c: *mut Cpu, ordered: u32, a: f64, b: f64) {
    let f = unsafe { &mut (*c).s.fpscr };
    let keep = *f & 0xF000;
    fpu::compare(f, a.to_bits(), b.to_bits(), ordered != 0);
    *f = *f & !0xF000 | keep;
}
unsafe extern "C" fn h_yield(c: *mut Cpu) {
    let c = unsafe { &mut *c };
    if c.yielded() {
        c.left = c.left.min(0);
    }
}
unsafe extern "C" fn h_tos(_: *mut Cpu, a: f64) -> u32 {
    fpu::to_single(a.to_bits())
}

impl Engine {
    pub fn new(cpu: Cpu, dir: Option<&Path>) -> Result<Engine, String> {
        if let Some(d) = dir {
            let _ = std::fs::create_dir_all(d);
        }
        // Sans optimisation de Cranelift : traduction 15 à 40 % plus courte, même vitesse ensuite (mesuré, PC et téléphone).
        let mut jit = Jit::with_opt(dir, 0, "none")?;
        let f = recomp::trampoline(&*jit.isa);
        let (t, _) = jit.compile_code(0, f)?;
        let file = dir.map(|d| d.join(format!("ppc-{}.bin", std::env::consts::ARCH)));
        let mut cpu = Box::new(cpu);
        cpu.helpers[recomp::H_LOAD] = h_load as *const () as usize;
        cpu.helpers[recomp::H_STORE] = h_store as *const () as usize;
        cpu.helpers[recomp::H_INTERP] = h_interp as *const () as usize;
        cpu.helpers[recomp::H_FP] = h_fp as *const () as usize;
        cpu.helpers[recomp::H_FCMP] = h_fcmp as *const () as usize;
        cpu.helpers[recomp::H_TOS] = h_tos as *const () as usize;
        cpu.helpers[recomp::H_YIELD] = h_yield as *const () as usize;
        let mut e = Engine {
            cpu,
            jit,
            by_hash: HashMap::new(),
            code: kept::code_map(file.clone(), Self::version()),
            counts: HashMap::new(),
            file,
            tramp: t as usize,
            verify: false,
            interp: false,
            mismatches: 0,
            checked: 0,
            report: Vec::new(),
            compiled: 0,
            ahead: None,
            waits: [(0, 0, 0); 64],
            waits_skipped: 0,
            wait_log: Vec::new(),
            wait_seen: HashMap::new(),
            prof: std::env::var_os("PPC_PROF").map(|_| HashMap::new()),
            translated: 0,
            loaded: 0,
            compile_time: 0.0,
            trace_pc: std::env::var("PPC_TRACE").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()).unwrap_or(1),
        };
        e.load_cache();
        Ok(e)
    }

    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        self.cpu.code.clear();
    }

    fn mode(&self) -> Mode {
        let c = &*self.cpu;
        Mode { index: recomp::mode_index(c), verify: self.verify, faults: c.faults, cpi: c.cfg.cpi, paired: c.cfg.paired, yield_idle: c.cfg.yield_idle, gqr: c.gqr }
    }

    /// Régions traduites d'avance par d'autres fils ; `text` : où chercher des fonctions (adresses physiques). Au
    /// premier lancement du jeu, tout son programme est traduit sans attendre qu'il s'en serve.
    ///
    /// # Safety
    /// La mémoire de la console reste en place tant que ce moteur existe.
    pub unsafe fn start_ahead(&mut self, text: std::ops::Range<u32>) {
        let areas = self.cpu.areas.iter().map(|a| (a.pa, unsafe { Live::new(a.ptr, a.len) })).collect();
        let mode = self.mode();
        let code = super::ahead::Code { areas, text, isa: self.jit.isa.clone(), mode: std::sync::Mutex::new(mode) };
        self.ahead = Ahead::new(code, self.by_hash.keys().copied());
        if let Some(a) = self.ahead.as_ref().filter(|_| self.by_hash.len() < 1000) {
            a.kick((self.cpu.s.pc, mode));
        }
    }

    fn translate(&mut self, pc: u32) -> Result<usize, String> {
        let t = std::time::Instant::now();
        let mode = self.mode();
        let index = mode.index;
        let c = &mut *self.cpu;
        let region = recomp::discover(&mut |a| c.fetch(a).ok(), pc, mode);
        if region.instructions == 0 {
            return Ok(0);
        }
        let key = (pc, region.hash);
        let f = match self.by_hash.get(&key) {
            Some(&f) => f,
            None => {
                let ready = match &mut self.ahead {
                    Some(a) if !self.verify => {
                        *a.guest().mode.lock().unwrap() = mode;
                        a.take((pc, mode), &key)
                    }
                    _ => None,
                };
                let (f, bytes) = match ready {
                    Some(b) => (self.jit.place(&b)?, b),
                    None => self.jit.compile_code(0, recomp::build(&*self.jit.isa, &region, mode))?,
                };
                if !self.verify {
                    self.code.add(|m| drop(m.insert(key, bytes.into())));
                }
                self.compiled += 1;
                self.translated += region.instructions as u64;
                self.by_hash.insert(key, f as usize);
                f as usize
            }
        };
        if self.verify {
            self.counts.insert(f, region.instructions as u32);
        }
        if self.trace_pc != pc {
            self.cpu.code.set(index, pc, f, &region.lines);
        }
        self.compile_time += t.elapsed().as_secs_f64();
        Ok(f)
    }

    /// Exécute jusqu'à l'instant `until` (cycles), ou jusqu'à ce que la machine demande l'arrêt.
    pub fn run(&mut self, until: u64) -> Result<(), String> {
        loop {
            let now = self.cpu.now();
            self.cpu.end = now;
            self.cpu.left = 0;
            if now >= until || self.cpu.stop {
                return Ok(());
            }
            let dl = self.cpu.dec_deadline();
            if dl <= now {
                self.cpu.dec_pending = true;
                // Passé sous zéro : `dec` est négatif au prochain calcul.
            }
            let dl = if dl <= now { now + self.cpu.cfg.tb_div } else { dl };
            let end = until.min(dl).min(now + (1 << 24));
            self.cpu.end = end;
            self.cpu.left = (end - now) as i32;
            while self.cpu.left > 0 {
                self.cpu.event = 0;
                self.cpu.interrupts();
                if self.interp {
                    let l = self.cpu.cfg.cpi as i32;
                    self.cpu.left -= l;
                    self.cpu.step();
                    continue;
                }
                if self.cpu.cfg.yield_idle && !self.verify && self.waiting() {
                    continue;
                }
                if self.prof.is_none() {
                    self.dispatch()?;
                    continue;
                }
                let (pc0, t0) = (self.cpu.s.pc, std::time::Instant::now());
                self.dispatch()?;
                if let Some(p) = &mut self.prof {
                    let e = p.entry(pc0).or_default();
                    e.0 += t0.elapsed().as_nanos() as u64;
                    e.1 += 1;
                }
            }
            if self.cpu.now() >= dl {
                self.cpu.dec_pending = true;
            }
        }
    }

    /// Boucle d'attente qui appelle des fonctions (attente de l'image suivante par lecture répétée d'un compteur) : le
    /// traducteur ne la voit pas. Quand la tranche reprend souvent à la même adresse, un tour est fait par l'interpréteur,
    /// ses accès notés. S'il revient à cette adresse avec les mêmes registres, sans lire ni matériel ni horloge, et en
    /// laissant la mémoire telle qu'elle était, rien ne changera avant le prochain événement : le reste de la tranche est
    /// passé d'un coup. Vrai : le tour a été fait ici (attente ou non).
    fn waiting(&mut self) -> bool {
        let pc = self.cpu.s.pc;
        let w = &mut self.waits[(pc >> 2) as usize & 63];
        if w.0 != pc {
            *w = (pc, 0, 0);
        }
        w.1 += 1;
        if w.1 < 8 {
            return false;
        }
        let c = &mut *self.cpu;
        let before = c.s.clone();
        let (sprs, gqr, sr) = (c.sprs.clone(), c.gqr, c.sr);
        let pending = c.ext || c.ici || c.dec_pending;
        c.log = Some(std::mem::take(&mut self.wait_log));
        let mut back = false;
        for _ in 0..160 {
            c.step();
            c.left -= c.cfg.cpi as i32;
            if c.event & EV_EXC != 0 || (pending && c.s.msr & super::MSR_EE != 0) {
                break;
            }
            if c.s.pc == pc {
                back = true;
                break;
            }
        }
        let mut log = c.log.take().unwrap();
        // Mémoire : chaque octet écrit a retrouvé sa valeur du début du tour.
        let mut same = back && c.sprs == sprs && c.gqr == gqr && c.sr == sr && super::diff(&before, &c.s, true).is_none();
        if same {
            let seen = &mut self.wait_seen;
            seen.clear();
            for l in &log {
                let Log::Ram(p, n, old) = *l else {
                    same = false;
                    break;
                };
                for i in 0..n as usize {
                    seen.entry(p as usize + i).or_insert((old >> (8 * (n as usize - 1 - i))) as u8);
                }
            }
            // SAFETY : adresses de la mémoire vive, notées par les écritures elles-mêmes.
            same = same && seen.iter().all(|(&p, &v)| unsafe { *(p as *const u8) } == v);
        }
        log.clear();
        self.wait_log = log;
        c.mode_changed();
        if same {
            c.left = c.left.min(0);
            self.waits_skipped += 1;
            // Prochaine tranche à cette adresse : preuve refaite aussitôt.
            self.waits[(pc >> 2) as usize & 63].1 = 8;
        } else {
            // Pas une attente : essais espacés.
            let w = &mut self.waits[(pc >> 2) as usize & 63];
            w.2 = (w.2 + 1).min(10);
            w.1 = -(64i32 << w.2);
        }
        true
    }

    fn dispatch(&mut self) -> Result<(), String> {
        let pc = self.cpu.s.pc;
        if pc == self.trace_pc {
            let s = &self.cpu.s;
            eprintln!("passage {pc:08x} à {} M lr {:08x} r3-10 {:x?} r1 {:x} r13 {:x}", self.cpu.now() / 1_000_000, s.lr, &s.r[3..11], s.r[1], s.r[13]);
        }
        let m = recomp::mode_index(&self.cpu);
        let mut f = self.cpu.code.get(m, pc);
        if f == 0 {
            f = self.translate(pc)?;
            if f == 0 {
                // Code inaccessible : exception d'instruction.
                let b = self.cpu.fetch(pc).err().unwrap_or(0x4000_0000);
                if self.cpu.bad.len() < 100 {
                    self.cpu.bad.push((pc, pc));
                }
                self.cpu.left -= 100;
                self.cpu.exception(0x400, pc, b);
                return Ok(());
            }
        }
        self.cpu.event = 0;
        if self.verify && !(self.cpu.cfg.hle && self.cpu.fetch(pc).is_ok_and(|o| o >> 26 == 1)) {
            self.run_verified(f);
        } else {
            // SAFETY : code produit par le traducteur pour cet état.
            unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(&mut *self.cpu, f) }
        }
        Ok(())
    }

    /// Bloc traduit, puis les mêmes instructions par l'interpréteur, et comparaison.
    fn run_verified(&mut self, f: usize) {
        let c = &mut *self.cpu;
        let before = c.s.clone();
        let (sprs, gqr, sr) = (c.sprs.clone(), c.gqr, c.sr);
        c.log = Some(Vec::new());
        unsafe { std::mem::transmute::<usize, RegionFn>(self.tramp)(c, f) }
        let log = c.log.take().unwrap();
        let (after, ev, left, end) = (c.s.clone(), c.event, c.left, c.end);
        let (sprs2, gqr2, sr2) = (c.sprs.clone(), c.gqr, c.sr);
        c.sprs.copy_from_slice(&sprs);
        c.gqr = gqr;
        c.sr = sr;
        let rd = |l: &Log| match l {
            Log::Ram(p, n, _) => unsafe { rd_be(*p, *n) },
            _ => 0,
        };
        let new: Vec<u64> = log.iter().map(rd).collect();
        for l in log.iter().rev() {
            if let Log::Ram(p, n, old) = l {
                unsafe { wr_be(*p, *n, *old) };
            }
        }
        c.s = before.clone();
        c.event = 0;
        c.replay = Some(log.iter().filter(|l| !matches!(l, Log::Ram(..))).copied().collect());
        c.replay_bad = None;
        for _ in 0..self.counts[&f] {
            let op = c.fetch(c.s.pc).unwrap_or(0);
            c.step();
            // mtmsr rend parfois la main avant la fin du bloc.
            let left_early = op & 0xFC00_07FE == 0x7C00_0124 && c.s.pc == after.pc;
            if c.event & EV_EXC != 0 || left_early {
                break;
            }
        }
        self.checked += 1;
        let rest = c.replay.take().unwrap();
        let mut d = c.replay_bad.take();
        if d.is_none() && !rest.is_empty() {
            d = Some("accès au matériel en trop".into());
        }
        if d.is_none() {
            if let Some(k) = log.iter().zip(&new).position(|(l, v)| rd(l) != *v) {
                d = Some(format!("mémoire : {:x} au lieu de {:x}", new[k], rd(&log[k])));
            }
        }
        if d.is_none() {
            d = diff(&after, &c.s, c.exact);
        }
        if let Some(d) = d {
            self.mismatches += 1;
            if self.report.len() < 20 {
                let pc = before.pc;
                let ops: Vec<String> = (0..self.counts[&f]).map(|i| format!("{:08x}", c.fetch(pc.wrapping_add(4 * i)).unwrap_or(0))).collect();
                self.report.push(format!("bloc {pc:08x} : {d} [{}]", ops.join(" ")));
            }
        }
        // L'état du code traduit est gardé ; les écritures sont refaites telles quelles.
        for (l, v) in log.iter().zip(&new) {
            if let Log::Ram(p, n, _) = l {
                unsafe { wr_be(*p, *n, *v) };
            }
        }
        c.s = after;
        c.sprs.copy_from_slice(&sprs2);
        c.gqr = gqr2;
        c.sr = sr2;
        c.event = ev;
        c.left = left;
        c.end = end;
        c.mode_changed();
    }

    // --- Cache ---

    fn version() -> u64 {
        hash(include_str!("recomp.rs").as_bytes()) ^ hash(include_str!("mod.rs").as_bytes()).rotate_left(1) ^ hash(include_str!("interp.rs").as_bytes()).rotate_left(2)
    }
    fn load_cache(&mut self) {
        let Some(p) = &self.file else { return };
        let Ok(d) = std::fs::read(p) else { return };
        if d.len() < 8 || d[..8] != Self::version().to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 16 <= d.len() {
            let pc = u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
            let h = u64::from_le_bytes(d[at + 4..at + 12].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 12..at + 16].try_into().unwrap()) as usize;
            at += 16;
            if at + n > d.len() {
                break;
            }
            if let Ok(f) = self.jit.place(&d[at..at + n]) {
                self.by_hash.insert((pc, h), f as usize);
                self.code.get().insert((pc, h), d[at..at + n].into());
                self.loaded += 1;
            }
            at += n;
        }
    }
    pub fn save_cache(&mut self) {
        self.code.save();
    }
    /// Profil : les entrées les plus coûteuses (adresse, cycles, passages).
    pub fn profile(&self) -> Vec<(u32, u64, u64)> {
        let mut v: Vec<_> = self.prof.iter().flatten().map(|(&pc, &(c, n))| (pc, c, n)).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v.truncate(25);
        v
    }
    pub fn blocks(&self) -> usize {
        self.by_hash.len()
    }
}
