//! Processeur principal : blocs traduits, accès directs, comparaison avec l'interpréteur (`--verify`).
use std::collections::HashMap;
use std::path::Path;

use super::sem::{self, Host, Interp, State, H_CALL, H_READ, H_WRITE, PAGES, PAGE_BITS, RFP};
use super::tlcs900;
use crate::jit::{BlockFn, Jit};

/// Ce que la machine fournit en plus des accès mémoire.
pub trait Board: Host {
    /// Code constant à `pc` (gardé dans le cache du jeu), et fin (exclue) de sa zone.
    fn span(&self, pc: u32) -> (bool, u32);
    /// Adresse physique de repli des blocs : zones en double.
    fn mark_code(&mut self, from: u32, to: u32);
    /// Code réécrit depuis le dernier appel : blocs non gardés à oublier.
    fn take_code_dirty(&mut self) -> bool;
    /// Écriture qui demande l'arrêt du bloc.
    fn sync_flag(&mut self) -> &mut bool;
    /// Accès d'un transfert par bloc.
    fn set_quiet(&mut self, _on: bool) {}
    /// Appel du BIOS simulé.
    fn hle(&mut self, st: &mut State, n: u32);
}

const VOLATILE: u32 = 0x8000_0000;
const TABLE: usize = 1 << 13;

#[repr(C)]
pub struct Core<B> {
    pub st: State,
    bus: *mut B,
    pub jit: Jit,
    table: Vec<(u32, usize)>,
    volatile: Vec<u32>,
    read_map: Vec<usize>,
    write_map: Vec<usize>,
    /// Pages dont l'écriture directe est suspendue : elles portent du code traduit.
    suspended: Vec<(usize, usize)>,
    /// Traductions des blocs non gardés : octets traduits, code ; reprises si le contenu est le même.
    known: HashMap<u32, Vec<(Vec<u8>, usize)>>,
    count: u32,
    pub run: u64,
    region: u32,
    // --- Comparaison avec l'interpréteur ---
    verify: bool,
    /// Accès du bloc : (adresse, taille, valeur, écriture).
    log: Vec<(u32, u32, u32, bool)>,
    pub bad: u64,
    pub notes: Vec<String>,
}

impl<B: Board> Core<B> {
    /// `bus` doit vivre aussi longtemps que le processeur, sans changer d'adresse.
    pub fn new(bus: *mut B, dir: Option<&Path>, hash: u64) -> Result<Box<Core<B>>, String> {
        let version = crate::jit::hash(concat!(include_str!("sem.rs"), include_str!("tlcs900.rs"), include_str!("cpu.rs")).as_bytes());
        let mut c = Box::new(Core {
            st: State::default(),
            bus,
            jit: Jit::with_opt(dir, hash ^ version, "none")?,
            table: vec![(u32::MAX, 0); TABLE],
            volatile: Vec::new(),
            read_map: vec![0; PAGES],
            write_map: vec![0; PAGES],
            suspended: Vec::new(),
            known: HashMap::new(),
            count: 0,
            run: 0,
            region: 0,
            verify: false,
            log: Vec::new(),
            bad: 0,
            notes: Vec::new(),
        });
        c.st.read_map = c.read_map.as_ptr() as usize;
        c.st.write_map = c.write_map.as_ptr() as usize;
        c.st.helpers[H_READ] = h_read::<B> as *const () as usize;
        c.st.helpers[H_WRITE] = h_write::<B> as *const () as usize;
        c.st.helpers[H_CALL] = h_call::<B> as *const () as usize;
        Ok(c)
    }
    /// Accès direct à `size` octets (pages entières) à partir de l'adresse `at`.
    pub fn map(&mut self, at: u32, size: usize, read: Option<*const u8>, write: Option<*mut u8>) {
        if self.verify {
            return;
        }
        for i in 0..size >> PAGE_BITS {
            let (p, o) = ((at as usize >> PAGE_BITS) + i, i << PAGE_BITS);
            // SAFETY : la mémoire donnée couvre `size` octets.
            self.read_map[p] = read.map_or(0, |r| unsafe { r.add(o) } as usize);
            self.write_map[p] = write.map_or(0, |w| unsafe { w.add(o) } as usize);
        }
    }
    /// Comparaison : tous les accès passent par le bus et sont notés.
    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        if on {
            self.read_map.fill(0);
            self.write_map.fill(0);
            self.suspended.clear();
        }
    }
    fn slot(key: u32) -> usize {
        (key ^ key >> 13 ^ key >> 24) as usize & (TABLE - 1)
    }
    /// Blocs non gardés oubliés (code réécrit, ou mémoire changée sous eux).
    pub fn forget(&mut self) {
        for k in self.volatile.drain(..) {
            self.table[Self::slot(k)].0 = u32::MAX;
        }
        for (p, w) in self.suspended.drain(..) {
            self.write_map[p] = w;
        }
    }

    /// Cartouche reprogrammée : les blocs gardés ne valent que là où elle est intacte.
    pub fn forget_cart(&mut self) {
        for e in &mut self.table {
            e.0 = u32::MAX;
        }
    }

    fn block(&mut self) -> BlockFn {
        let (pc, bank) = (self.st.pc, self.st.r[RFP]);
        let key = pc | bank << 24;
        let e = self.table[Self::slot(key)];
        if e.0 == key {
            // SAFETY : adresse d'un bloc rangée ci-dessous.
            return unsafe { std::mem::transmute::<usize, BlockFn>(e.1) };
        }
        // SAFETY : voir `new`.
        let bus = unsafe { &mut *self.bus };
        let (constant, end) = bus.span(pc);
        // Un bloc de code qui peut changer a sa propre clé.
        let known = if constant { self.jit.get(key) } else { None };
        if let Some(f) = known {
            self.table[Self::slot(key)] = (key, f as usize);
            return f;
        }
        let old = self.known.get(&key).and_then(|l| l.iter().find(|(code, _)| code.iter().enumerate().all(|(i, &b)| bus.code8(pc + i as u32) == b)));
        if let Some((n, f)) = old.map(|(code, f)| (code.len() as u32, *f)) {
            self.watch(key, pc, pc + n);
            self.table[Self::slot(key)] = (key, f);
            // SAFETY : adresse d'un bloc traduit plus bas.
            return unsafe { std::mem::transmute::<usize, BlockFn>(f) };
        }
        let make = |n: usize| sem::build(&*self.jit.isa, &|a| bus.code8(a), pc, n, bank as usize);
        let mut n = sem::MAX_INSTRUCTIONS;
        let mut built = make(n);
        while built.end > end && n > 1 {
            n = (built.instructions - 1).clamp(1, n - 1);
            built = make(n);
        }
        let keep = constant && built.end <= end;
        if !keep {
            self.watch(key, pc, built.end);
            self.count += 1;
        }
        let jit_key = if keep { key } else { self.count & 0xFF_FFFF | VOLATILE };
        let f = self.jit.compile_with(jit_key, built.func, keep).unwrap_or_else(|e| panic!("TLCS-900 : bloc {pc:06X} non traduit : {e}"));
        if !keep {
            let code = (pc..built.end).map(|a| bus.code8(a)).collect();
            self.known.entry(key).or_default().push((code, f as usize));
        }
        self.table[Self::slot(key)] = (key, f as usize);
        f
    }
    /// Code de RAM à surveiller : ses pages ne sont plus écrites directement.
    fn watch(&mut self, key: u32, from: u32, to: u32) {
        // SAFETY : voir `new`.
        unsafe { (*self.bus).mark_code(from, to) };
        for p in from as usize >> PAGE_BITS..=(to - 1) as usize >> PAGE_BITS {
            let w = std::mem::take(&mut self.write_map[p & (PAGES - 1)]);
            if w != 0 {
                self.suspended.push((p & (PAGES - 1), w));
            }
        }
        self.volatile.push(key);
    }

    /// Un bloc ; rend ses cycles.
    pub fn exec(&mut self) -> u32 {
        // SAFETY : voir `new`.
        let bus = unsafe { &mut *self.bus };
        if bus.take_code_dirty() {
            self.forget();
        }
        let f = self.block();
        self.run += 1;
        // L'avance prise en lisant une zone ne sert pas dans une autre.
        let region = self.st.pc >> 20;
        if region != self.region {
            self.region = region;
            self.st.credit = 0;
        }
        *bus.sync_flag() = false;
        if self.verify {
            return self.exec_verified(f);
        }
        // SAFETY : bloc traduit pour ce processeur, dont les pages directes sont valides.
        unsafe { f(self as *mut Self as *mut u8) }
    }

    /// Le bloc, puis l'interpréteur depuis le même état sur les accès notés.
    fn exec_verified(&mut self, f: BlockFn) -> u32 {
        // SAFETY : voir `new`.
        let bus = unsafe { &mut *self.bus };
        let pc = self.st.pc;
        let mut st = self.st.clone();
        self.log.clear();
        let cycles = unsafe { f(self as *mut Self as *mut u8) };
        // Les appels du BIOS simulé agissent sur la machine : ils ne sont pas rejoués.
        if bus.code8(pc) == 0x1F {
            return cycles;
        }
        let mut replay = Replay { bus: bus as *mut B, log: &self.log, at: 0, wrong: None };
        let (mut done, mut fetch, mut n) = (0, sem::Fetch::default(), 0);
        let credit = st.credit;
        while done - credit.min(fetch.early) < cycles && st.halted == 0 && n < 200 {
            done += Interp::step(&mut st, &mut replay, done, &mut fetch);
            n += 1;
        }
        done -= credit.min(fetch.early);
        st.credit = fetch.left();
        let wrong = replay.wrong.take().or_else(|| (replay.at != self.log.len()).then(|| format!("{} accès sur {}", replay.at, self.log.len())));
        if wrong.is_some() || st.r != self.st.r || st.pc != self.st.pc || st.halted != self.st.halted || st.credit != self.st.credit || done != cycles {
            self.bad += 1;
            if self.notes.len() < 20 {
                self.notes.push(format!("bloc {pc:06X} ({n} instructions, {done} cycles contre {cycles}) {} : interpréteur {:X?} {:06X}, traduit {:X?} {:06X}", wrong.unwrap_or_default(), st.r, st.pc, self.st.r, self.st.pc));
            }
        }
        cycles
    }
}

/// Bus de la comparaison : rend les valeurs lues par le bloc, contrôle celles qu'il a écrites.
struct Replay<'a, B> {
    bus: *mut B,
    log: &'a [(u32, u32, u32, bool)],
    at: usize,
    wrong: Option<String>,
}

impl<B: Board> Host for Replay<'_, B> {
    fn read(&mut self, a: u32, n: u32) -> u32 {
        let e = self.log.get(self.at).copied();
        self.at += 1;
        match e {
            Some((x, m, v, false)) if x == a && m == n => v,
            _ => {
                self.wrong.get_or_insert(format!("lecture {a:06X}/{n}, le bloc a fait {e:X?}"));
                0
            }
        }
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        let v = if n < 4 { v & ((1 << (8 * n)) - 1) } else { v };
        let e = self.log.get(self.at).copied();
        self.at += 1;
        if e != Some((a, n, v, true)) {
            self.wrong.get_or_insert(format!("écriture {a:06X}/{n} = {v:X}, le bloc a fait {e:X?}"));
        }
    }
    fn code8(&self, a: u32) -> u8 {
        // SAFETY : adresse du bus de la machine.
        unsafe { (*self.bus).code8(a) }
    }
}

// --- Runtime du code recompilé (reçoit l'adresse du processeur) ---

extern "C" fn h_read<B: Board>(c: *mut Core<B>, a: u32, n: u32, _: u32) -> u32 {
    // SAFETY : appelé par le code recompilé avec l'adresse du processeur qui l'exécute.
    let (core, bus) = unsafe { (&mut *c, &mut *(*c).bus) };
    bus.set_block_cycles(core.st.cycles);
    bus.set_quiet(core.st.quiet != 0);
    let v = bus.read(a, n);
    if core.verify {
        core.log.push((a, n, v, false));
    }
    v
}
extern "C" fn h_write<B: Board>(c: *mut Core<B>, a: u32, v: u32, n: u32) -> u32 {
    // SAFETY : voir `h_read`.
    let (core, bus) = unsafe { (&mut *c, &mut *(*c).bus) };
    let v = if n < 4 { v & ((1 << (8 * n)) - 1) } else { v };
    bus.set_block_cycles(core.st.cycles);
    bus.set_quiet(core.st.quiet != 0);
    bus.write(a, v, n);
    if core.verify {
        core.log.push((a, n, v, true));
    }
    *bus.sync_flag() as u32
}
extern "C" fn h_call<B: Board>(c: *mut Core<B>, f: u32, a: u32, b: u32) -> u32 {
    // SAFETY : voir `h_read`.
    let (core, bus) = unsafe { (&mut *c, &mut *(*c).bus) };
    if f == tlcs900::C_HLE {
        bus.set_block_cycles(core.st.cycles);
        bus.hle(&mut core.st, a);
        return 0;
    }
    tlcs900::call(f, &mut core.st, a, b)
}
