//! Noyau simulé de Cafe OS : fils, ordonnancement déterministe des trois cœurs sur un seul fil de l'hôte, appels des
//! fonctions importées (une instruction d'opération 1 par talon), rappels dans le code du programme, échéances.
//!
//! Chaque cœur avance d'une tranche à son tour ; un fil qui en réveille un autre ailleurs abrège la tranche. La
//! réservation de lwarx est perdue à chaque changement de cœur ou de fil (ce que l'architecture permet).
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};

use super::mem::*;
use crate::ppc::{Cpu, Regs};

/// Cycles d'un cœur par seconde, et par pas de la base de temps.
pub const CLOCK: u64 = 1_243_125_000;
pub const TB_DIV: u64 = 20;
pub const TB_HZ: u64 = CLOCK / TB_DIV;
/// Cycles par image (59,94 Hz).
pub const FRAME: u64 = CLOCK * 1001 / 60000;
/// Durée d'une tranche quand plusieurs cœurs travaillent.
pub const SLICE: u64 = 40_000;

pub type Hle = fn(&mut Os);

/// Décalages de OSThread (en-têtes publics de wut).
pub const T_TAG: u32 = 0x320;
pub const T_STATE: u32 = 0x324;
pub const T_ATTR: u32 = 0x325;
pub const T_ID: u32 = 0x326;
pub const T_SUSPEND: u32 = 0x328;
pub const T_PRIO: u32 = 0x32C;
pub const T_BASE_PRIO: u32 = 0x330;
pub const T_EXIT: u32 = 0x334;
pub const T_STACK0: u32 = 0x394;
pub const T_STACK1: u32 = 0x398;
pub const T_ENTRY: u32 = 0x39C;
pub const T_SPECIFIC: u32 = 0x57C;
pub const T_TYPE: u32 = 0x5BC;
pub const T_NAME: u32 = 0x5C0;
pub const T_CLEANUP: u32 = 0x5CC;
pub const T_DEALLOC: u32 = 0x5D0;
pub const T_CANCEL_STATE: u32 = 0x5D4;
pub const T_REQUEST: u32 = 0x5D8;
pub const T_SIZE: u32 = 0x6A0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Ready,
    Running,
    Waiting,
    Dead,
}

/// Ce qu'un fil attend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wait {
    None,
    Queue(u32),
    Mutex(u32),
    FastMutex(u32),
    /// Condition, mutex à reprendre, profondeur (rapide : fast).
    Cond(u32, u32, u32, bool),
    Event(u32),
    Sem(u32),
    /// File de messages, message à remplir.
    Recv(u32, u32),
    /// File, message, drapeaux.
    Send(u32, [u32; 4], u32),
    Join(u32),
    Sleep,
    Alarm(u32),
    Rendezvous(u32, u32),
    TaskQ(u32, u32),
    Vsync,
    Service,
    Forever,
}

/// Appel d'une fonction du programme par la machine : registres à rendre, puis suite.
pub struct Call {
    regs: Box<Regs>,
    gqr: [u32; 8],
    then: Box<dyn FnOnce(&mut Os, u32) + Send>,
}

pub struct Thread {
    pub addr: u32,
    pub ctx: Box<Regs>,
    pub gqr: [u32; 8],
    pub state: State,
    pub prio: i32,
    pub affinity: u32,
    pub suspend: i32,
    pub wait: Wait,
    /// Ordre d'arrivée parmi les fils de même priorité.
    pub seq: u64,
    /// Numéro de l'attente (échéance périmée si elle a changé).
    pub token: u64,
    pub calls: Vec<Call>,
    pub detached: bool,
    pub tls: BTreeMap<u32, u32>,
    pub service: bool,
    pub core: usize,
    /// Le réveil doit rendre ceci dans r3.
    pub on_wake: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Event {
    Timeout(usize, u64),
    Alarm(u32, u64),
    Vsync,
    Ax,
    /// Commande de fichier terminée.
    Io(u32),
}

/// Alarme armée.
pub struct Alarm {
    pub token: u64,
    pub at: u64,
}

pub struct Os {
    pub cpu: *mut Cpu,
    pub mem: Mem,
    pub fns: Vec<(&'static str, String, Hle)>,
    pub fn_index: HashMap<String, u32>,
    pub stubs: HashMap<u32, u32>,
    stub_next: u32,
    sys_next: u32,
    pub threads: Vec<Thread>,
    /// Fil de chaque cœur.
    pub current: [Option<usize>; 3],
    pub core: usize,
    core_time: [u64; 3],
    pub time: u64,
    pub events: BinaryHeap<Reverse<(u64, u64, Event)>>,
    seq: u64,
    resched: bool,
    blocked: bool,
    pub alarms: HashMap<u32, Alarm>,
    /// Rappels en attente, par cœur : (fonction, arguments).
    pub services: [VecDeque<(u32, [u32; 4])>; 3],
    pub svc_thread: [usize; 3],
    stub_svc: u32,
    stub_ret: u32,
    pub stub_exit: u32,
    pub sda: (u32, u32),
    pub base_time: u64,
    pub main: usize,
    pub exited: Option<String>,
    pub log: Vec<String>,
    pub unknown: BTreeMap<String, u64>,
    pub trace: bool,
    trace_core: bool,
    pub frame_done: bool,
    pub frames: u64,
    pub calls: u64,
    pub heap: super::heap::Heaps,
    pub ld: super::loader::Loader,
    pub fs: super::fsapi::Fs,
    pub io: super::misc::Io,
    pub net: super::net::Net,
    pub ax: super::ax::Ax,
    pub gx: super::gx2::Gx2,
    pub warned: std::collections::HashSet<String>,
}

// SAFETY : utilisé par un seul fil à la fois ; les pointeurs désignent ce que la machine possède.
unsafe impl Send for Os {}

/// Fonctions internes : retour d'un rappel, d'un appel imbriqué, d'un fil.
pub const TABLE: &[(&str, &str, Hle)] = &[("os", "svc_ret", svc_ret), ("os", "call_ret", call_ret), ("os", "thread_exit", |os| {
    let v = os.a(0);
    super::coreinit::exit_thread(os, v)
})];

fn svc_ret(os: &mut Os) {
    os.service_next();
}
fn call_ret(os: &mut Os) {
    let t = os.cur();
    let r = os.a(0);
    if let Some(c) = os.threads[t].calls.pop() {
        let cpu = os.c();
        cpu.s = *c.regs;
        cpu.gqr = c.gqr;
        cpu.npc = cpu.s.lr & !3;
        cpu.mode_changed();
        (c.then)(os, r);
    }
}
fn unimpl(os: &mut Os) {
    let n = os.c().s.pc;
    let i = os.mem.r32(n) & 0x3FF_FFFF;
    let k = format!("{}.{}", os.fns[i as usize].0, os.fns[i as usize].1);
    *os.unknown.entry(k).or_default() += 1;
    os.ret(0);
}

impl Os {
    pub fn new(content: super::fs::Content, dir: Option<&std::path::Path>) -> Box<Os> {
        // Date de départ : fixe si WIIU_CLOCK est donné (secondes depuis 1970), sinon celle de l'appareil.
        let unix = std::env::var("WIIU_CLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
        let mut os = Box::new(Os {
            cpu: std::ptr::null_mut(),
            mem: Mem::new(),
            fns: Vec::new(),
            fn_index: HashMap::new(),
            stubs: HashMap::new(),
            stub_next: 0x01C0_0000,
            sys_next: 0x0120_0000,
            threads: Vec::new(),
            current: [None; 3],
            core: 1,
            core_time: [0; 3],
            time: 0,
            events: BinaryHeap::new(),
            seq: 0,
            resched: false,
            blocked: false,
            alarms: HashMap::new(),
            services: Default::default(),
            svc_thread: [0; 3],
            stub_svc: 0,
            stub_ret: 0,
            stub_exit: 0,
            sda: (0, 0),
            // Cafe compte depuis le 1er janvier 2000.
            base_time: unix.saturating_sub(946_684_800) * TB_HZ,
            main: 0,
            exited: None,
            log: Vec::new(),
            unknown: BTreeMap::new(),
            trace: std::env::var("WIIU_TRACE").is_ok(),
            trace_core: std::env::var("WIIU_TRACE").is_ok_and(|v| v == "2"),
            frame_done: false,
            frames: 0,
            calls: 0,
            heap: Default::default(),
            ld: Default::default(),
            fs: super::fsapi::Fs::new(content, dir),
            io: super::misc::Io::new(),
            net: Default::default(),
            ax: super::ax::Ax::new(),
            gx: super::gx2::Gx2::new(dir),
            warned: Default::default(),
        });
        for t in [TABLE, super::coreinit::TABLE, super::heap::TABLE, super::loader::TABLE, super::fsapi::TABLE, super::fsapi::FS, super::misc::TABLE, super::net::TABLE, super::ax::TABLE, super::gx2::TABLE, super::osscreen::TABLE] {
            for (lib, name, f) in t {
                let i = os.fns.len() as u32;
                os.fns.push((lib, name.to_string(), *f));
                os.fn_index.insert(format!("{lib}.{name}"), i);
            }
        }
        os.stub_svc = os.stub("os", "svc_ret");
        os.stub_ret = os.stub("os", "call_ret");
        os.stub_exit = os.stub("os", "thread_exit");
        for k in 0..3 {
            let a = os.sys_alloc(T_SIZE, 64);
            let sp = os.sys_alloc(0x2_0000, 64) + 0x2_0000;
            let n = os.sys_str(&format!("{{SYS Callback Core {k}}}"));
            let t = os.add_thread(a, 0, sp, 0x2_0000, -100 + 0, 1 << k);
            os.mem.w32(a + T_NAME, n);
            os.threads[t].service = true;
            os.threads[t].state = State::Waiting;
            os.threads[t].wait = Wait::Service;
            os.threads[t].suspend = 0;
            os.svc_thread[k] = t;
        }
        os.push_event(FRAME, Event::Vsync);
        os
    }

    // --- Accès aux registres ---

    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn c(&self) -> &'static mut Cpu {
        // SAFETY : le processeur vit aussi longtemps que la machine.
        unsafe { &mut *self.cpu }
    }
    /// Argument entier.
    pub fn a(&self, i: usize) -> u32 {
        let c = self.c();
        if i < 8 {
            c.s.r[3 + i]
        } else {
            self.mem.r32(c.s.r[1] + 8 + 4 * (i as u32 - 8))
        }
    }
    /// Argument de 64 bits, à la paire de registres `i` (pair).
    pub fn a64(&self, i: usize) -> u64 {
        (self.a(i) as u64) << 32 | self.a(i + 1) as u64
    }
    /// Argument flottant (0 : f1).
    pub fn f(&self, i: usize) -> f32 {
        f64::from_bits(self.c().s.f[1 + i][0]) as f32
    }
    pub fn ret(&mut self, v: u32) {
        self.c().s.r[3] = v;
    }
    pub fn ret64(&mut self, v: u64) {
        self.c().s.r[3] = (v >> 32) as u32;
        self.c().s.r[4] = v as u32;
    }
    pub fn retf(&mut self, v: f32) {
        self.c().s.f[1] = [(v as f64).to_bits(); 2];
    }
    pub fn now(&self) -> u64 {
        self.c().now()
    }
    pub fn tb(&self) -> u64 {
        self.now() / TB_DIV
    }
    pub fn cur(&self) -> usize {
        self.current[self.core].unwrap_or(self.main)
    }
    pub fn cur_addr(&self) -> u32 {
        self.threads[self.cur()].addr
    }
    pub fn note(&mut self, s: String) {
        if self.trace {
            eprintln!("[{:.6}] {s}", self.now() as f64 / CLOCK as f64);
        }
        if self.log.len() < 200 {
            self.log.push(s);
        }
    }
    /// Message donné une seule fois.
    pub fn warn(&mut self, s: &str) {
        if self.warned.insert(s.to_string()) {
            self.note(s.to_string());
        }
    }

    // --- Mémoire du système ---

    pub fn sys_alloc(&mut self, n: u32, align: u32) -> u32 {
        let a = (self.sys_next + align - 1) & !(align - 1);
        self.sys_next = a + n;
        assert!(self.sys_next < 0x01C0_0000, "mémoire du système épuisée");
        a
    }
    pub fn sys_str(&mut self, s: &str) -> u32 {
        let a = self.sys_alloc(s.len() as u32 + 1, 4);
        self.mem.put(a, s.as_bytes());
        a
    }
    /// Adresse du talon d'une fonction importée (inconnue : journal, rend 0).
    pub fn stub(&mut self, lib: &str, name: &str) -> u32 {
        let key = format!("{lib}.{name}");
        let i = match self.fn_index.get(&key) {
            Some(&i) => i,
            None => {
                let i = self.fns.len() as u32;
                self.fns.push((Box::leak(lib.to_string().into_boxed_str()), name.to_string(), unimpl));
                self.fn_index.insert(key, i);
                i
            }
        };
        if let Some(&a) = self.stubs.get(&i) {
            return a;
        }
        let a = self.stub_next;
        self.stub_next += 8;
        self.mem.w32(a, 1 << 26 | i);
        self.mem.w32(a + 4, 0x4E80_0020);
        self.stubs.insert(i, a);
        a
    }
    pub fn has_fn(&self, lib: &str, name: &str) -> bool {
        self.fn_index.get(&format!("{lib}.{name}")).is_some_and(|&i| self.fns[i as usize].2 as usize != unimpl as *const () as usize)
    }
    pub fn has_lib(&self, lib: &str) -> bool {
        self.fns.iter().any(|f| f.0 == lib)
    }

    // --- Fils ---

    /// Fil neuf, suspendu. `sp` : haut de la pile.
    pub fn add_thread(&mut self, addr: u32, entry: u32, sp: u32, stack: u32, prio: i32, affinity: u32) -> usize {
        self.mem.fill(addr, 0, T_SIZE);
        self.mem.put(addr, b"OSContxt");
        self.mem.put(addr + T_TAG, b"tHrD");
        self.mem.w8(addr + T_STATE, 1);
        self.mem.w8(addr + T_ATTR, affinity as u8);
        self.mem.w32(addr + T_SUSPEND, 1);
        self.mem.w32(addr + T_PRIO, prio as u32);
        self.mem.w32(addr + T_BASE_PRIO, prio as u32);
        self.mem.w32(addr + T_EXIT, u32::MAX);
        self.mem.w32(addr + T_STACK0, sp);
        self.mem.w32(addr + T_STACK1, sp.wrapping_sub(stack));
        self.mem.w32(addr + T_ENTRY, entry);
        self.mem.w32(addr + T_TYPE, 2);
        self.mem.w32(addr + T_CANCEL_STATE, 1);
        self.mem.w32(sp.wrapping_sub(stack), 0xDEAD_BABE);
        let mut ctx = Box::new(Regs { f: [[0; 2]; 32], cr: [crate::ppc::cr_make(0); 8], r: [0; 32], pc: entry, lr: self.stub_exit, ctr: 0, ca: 0, ov: 0, so: 0, xer: 0, fpscr: 4, fprf_kind: 0, fcc: u64::MAX, fprf_val: 0, msr: crate::ppc::MSR_FP | crate::ppc::MSR_EE, reserve: 0, reserve_addr: 0 });
        ctx.r[1] = (sp & !7) - 16;
        self.mem.w32(ctx.r[1], 0);
        self.mem.w32(ctx.r[1] + 4, 0);
        (ctx.r[13], ctx.r[2]) = self.sda;
        // Un fil mort recréé à la même adresse reprend sa place.
        let old = self.threads.iter().position(|t| t.addr == addr && t.state == State::Dead);
        self.seq += 1;
        let t = Thread { addr, ctx, gqr: [0, 0, 0x0004_0004, 0x0005_0005, 0x0006_0006, 0x0007_0007, 0, 0], state: State::Ready, prio, affinity: affinity & 7, suspend: 1, wait: Wait::None, seq: self.seq, token: self.seq, calls: Vec::new(), detached: affinity & 8 != 0, tls: BTreeMap::new(), service: false, core: 0, on_wake: None };
        let i = match old {
            Some(i) => {
                self.threads[i] = t;
                i
            }
            None => {
                self.threads.push(t);
                self.threads.len() - 1
            }
        };
        self.mem.w16(addr + T_ID, i as u16);
        i
    }
    pub fn thread(&self, addr: u32) -> Option<usize> {
        self.threads.iter().position(|t| t.addr == addr && t.state != State::Dead)
    }
    pub fn any_thread(&self, addr: u32) -> Option<usize> {
        self.threads.iter().position(|t| t.addr == addr)
    }
    fn set_state(&mut self, t: usize, s: State) {
        self.threads[t].state = s;
        let v = match s {
            State::Ready => 1,
            State::Running => 2,
            State::Waiting => 4,
            State::Dead => {
                if self.threads[t].detached {
                    0
                } else {
                    8
                }
            }
        };
        self.mem.w8(self.threads[t].addr + T_STATE, v);
    }
    fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }
    /// Meilleur fil prêt pour un cœur.
    fn best(&self, core: usize) -> Option<usize> {
        self.threads.iter().enumerate().filter(|(_, t)| t.state == State::Ready && t.suspend <= 0 && t.affinity >> core & 1 != 0).min_by_key(|(_, t)| (t.prio, t.seq)).map(|x| x.0)
    }
    fn save(&mut self) {
        if let Some(t) = self.current[self.core] {
            let cpu = self.c();
            *self.threads[t].ctx = cpu.s.clone();
            self.threads[t].gqr = cpu.gqr;
        }
    }
    fn restore(&mut self, t: usize) {
        let cpu = self.c();
        cpu.s = (*self.threads[t].ctx).clone();
        cpu.gqr = self.threads[t].gqr;
        cpu.s.reserve = 0;
        cpu.npc = cpu.s.pc;
        cpu.mode_changed();
    }
    /// Donne le cœur au meilleur fil prêt ; le fil courant a déjà été rangé.
    fn take(&mut self) {
        let best = self.best(self.core);
        self.current[self.core] = best;
        match best {
            Some(t) => {
                self.set_state(t, State::Running);
                self.threads[t].core = self.core;
                if self.trace_core {
                    eprintln!("[{:.6}] cœur {} : fil {t} (priorité {}) pc {:08x}", self.now() as f64 / CLOCK as f64, self.core, self.threads[t].prio, self.threads[t].ctx.pc);
                }
                self.restore(t);
            }
            None => {
                let c = self.c();
                c.stop = true;
                c.event |= crate::ppc::EV_MODE;
                c.yield_now();
            }
        }
    }
    /// Le fil courant attend ; `timeout` : instant absolu (cycles). Dans un gestionnaire seulement.
    pub fn block(&mut self, w: Wait, timeout: Option<u64>) {
        let Some(t) = self.current[self.core] else { return };
        self.c().s.pc = self.c().npc;
        self.save();
        self.set_state(t, State::Waiting);
        self.threads[t].wait = w;
        let k = self.next_seq();
        self.threads[t].token = k;
        self.threads[t].seq = k;
        if let Some(at) = timeout {
            self.push_event(at, Event::Timeout(t, k));
        }
        self.blocked = true;
        if self.trace_core {
            eprintln!("  fil {t} attend {w:?} {timeout:?}");
        }
        self.take();
    }
    /// Le fil courant sera rejoué depuis la même instruction après avoir cédé le reste de sa tranche (attente active).
    pub fn spin(&mut self) {
        let c = self.c();
        c.npc = c.s.pc;
        c.s.reserve = 0;
        c.event |= crate::ppc::EV_MODE;
        c.left = c.left.min(0);
    }
    /// Réveille un fil qui attend ; `r` : valeur rendue par son appel.
    pub fn wake(&mut self, t: usize, r: Option<u32>) {
        if self.threads[t].state != State::Waiting {
            return;
        }
        let k = self.next_seq();
        let th = &mut self.threads[t];
        th.wait = Wait::None;
        th.token = k;
        th.seq = k;
        if let Some(v) = r {
            th.ctx.r[3] = v;
        }
        self.set_state(t, State::Ready);
        self.ready(t);
    }
    /// Un fil vient de devenir prêt : l'un des cœurs doit peut-être changer de fil.
    pub fn ready(&mut self, t: usize) {
        let (p, a, s) = (self.threads[t].prio, self.threads[t].affinity, self.threads[t].suspend);
        if s > 0 || self.threads[t].state != State::Ready {
            return;
        }
        let worse = |k: usize| a >> k & 1 != 0 && self.current[k].is_none_or(|c| self.threads[c].prio > p);
        if worse(self.core) {
            self.resched = true;
        } else if (0..3).any(worse) {
            self.end_slice();
        }
    }
    /// Fils qui attendent `pred`, du plus prioritaire au moins prioritaire (ordre d'arrivée ensuite).
    pub fn waiters(&self, pred: impl Fn(Wait) -> bool) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.threads.len()).filter(|&i| self.threads[i].state == State::Waiting && pred(self.threads[i].wait)).collect();
        v.sort_by_key(|&i| (self.threads[i].prio, self.threads[i].seq));
        v
    }
    /// Cède le cœur à un fil de même priorité.
    pub fn yield_thread(&mut self) {
        let Some(t) = self.current[self.core] else { return };
        let p = self.threads[t].prio;
        if self.best(self.core).is_some_and(|b| self.threads[b].prio <= p) {
            self.c().s.pc = self.c().npc;
            self.save();
            self.set_state(t, State::Ready);
            self.threads[t].seq = self.next_seq();
            self.take();
            self.blocked = true;
        }
    }
    /// Cède si un fil plus prioritaire est prêt.
    fn preempt(&mut self) {
        if self.io.ints_off[self.core] && self.current[self.core].is_some() {
            return;
        }
        match self.current[self.core] {
            None => {
                if self.best(self.core).is_some() {
                    self.take();
                }
            }
            Some(t) => {
                let p = self.threads[t].prio;
                let gone = self.threads[t].suspend > 0 || self.threads[t].affinity >> self.core & 1 == 0;
                if gone || self.best(self.core).is_some_and(|b| self.threads[b].prio < p) {
                    self.save();
                    self.set_state(t, State::Ready);
                    if gone {
                        self.threads[t].seq = self.next_seq();
                    }
                    self.take();
                }
            }
        }
    }
    /// Le fil courant ne doit plus tourner ici (suspendu, affinité changée).
    pub fn recheck(&mut self) {
        self.resched = true;
    }
    pub fn end_slice(&mut self) {
        let c = self.c();
        c.stop = true;
        c.event |= crate::ppc::EV_MODE;
        c.yield_now();
    }
    /// Fin du fil courant : le cœur passe au suivant.
    pub fn finish_current(&mut self) {
        if let Some(t) = self.current[self.core] {
            self.set_state(t, State::Dead);
            self.threads[t].wait = Wait::None;
            self.threads[t].calls.clear();
            self.blocked = true;
            self.take();
        }
    }

    // --- Échéances ---

    pub fn push_event(&mut self, at: u64, e: Event) {
        self.seq += 1;
        self.events.push(Reverse((at, self.seq, e)));
        if !self.cpu.is_null() && at < self.c().end {
            self.end_slice();
        }
    }

    // --- Appels du programme ---

    /// Appelle `f` sur le fil courant ; `then` reçoit ce qu'elle rend, registres d'avant remis.
    pub fn call(&mut self, f: u32, args: &[u32], then: Box<dyn FnOnce(&mut Os, u32) + Send>) {
        let t = self.cur();
        let c = self.c();
        let mut regs = Box::new(c.s.clone());
        // Reprise à l'adresse où l'appel en cours devait rendre la main.
        regs.lr = c.npc;
        self.threads[t].calls.push(Call { regs, gqr: c.gqr, then });
        let sp = (c.s.r[1] - 0x100) & !15;
        self.mem.w32(sp, c.s.r[1]);
        c.s.r[1] = sp;
        c.s.r[3..3 + args.len()].copy_from_slice(args);
        (c.s.r[13], c.s.r[2]) = self.sda;
        c.s.lr = self.stub_ret;
        c.npc = f;
    }
    /// Rappel à exécuter par le fil de service d'un cœur.
    pub fn service(&mut self, core: usize, f: u32, args: [u32; 4]) {
        if f == 0 {
            return;
        }
        self.services[core].push_back((f, args));
        let t = self.svc_thread[core];
        if self.threads[t].state == State::Waiting && self.threads[t].wait == Wait::Service {
            let (f, a) = self.services[core].pop_front().unwrap();
            let th = &mut self.threads[t];
            th.ctx.pc = f;
            th.ctx.lr = self.stub_svc;
            th.ctx.r[1] = self.mem.r32(th.addr + T_STACK0) - 64;
            th.ctx.r[3..7].copy_from_slice(&a);
            (th.ctx.r[13], th.ctx.r[2]) = self.sda;
            self.wake(t, None);
        }
    }
    fn service_next(&mut self) {
        let t = self.cur();
        let k = self.svc_thread.iter().position(|&x| x == t).unwrap_or(0);
        match self.services[k].pop_front() {
            Some((f, a)) => {
                let c = self.c();
                c.s.r[1] = self.mem.r32(self.threads[t].addr + T_STACK0) - 64;
                c.s.r[3..7].copy_from_slice(&a);
                (c.s.r[13], c.s.r[2]) = self.sda;
                c.s.lr = self.stub_svc;
                c.npc = f;
            }
            None => self.block(Wait::Service, None),
        }
    }

    /// Une instruction d'opération 1 : appel de fonction importée.
    pub fn hle(&mut self, op: u32) {
        let i = (op & 0x3FF_FFFF) as usize;
        let Some(f) = self.fns.get(i) else { return };
        self.calls += 1;
        // Un appel du système coûte quelques dizaines de cycles.
        self.c().left -= 30;
        self.blocked = false;
        let h = f.2;
        if self.trace {
            let s = format!("[{:.6}] {}/{} {}.{} {:x?} lr {:08x}", self.now() as f64 / CLOCK as f64, self.core, self.cur(), f.0, f.1, &self.c().s.r[3..9], self.c().s.lr);
            h(self);
            eprintln!("{s} -> {:x}", self.c().s.r[3]);
        } else {
            h(self);
        }
        if self.resched {
            self.resched = false;
            if self.current[self.core].is_some() {
                let c = self.c();
                c.s.pc = c.npc;
                self.preempt();
            } else {
                self.preempt();
            }
        }
    }

    /// Prépare le fil principal : fonctions à appeler d'abord, puis le point d'entrée.
    pub fn start_main(&mut self, first: Vec<(u32, [u32; 3])>) {
        fn step(os: &mut Os, mut l: Vec<(u32, [u32; 3])>) {
            let (f, a) = l.remove(0);
            if l.is_empty() {
                let c = os.c();
                c.s.r[3..6].copy_from_slice(&a);
                c.s.lr = os.stub_exit;
                c.npc = f;
            } else {
                os.call(f, &a, Box::new(move |os, _| step(os, l)));
            }
        }
        let t = self.main;
        let entry = self.threads[t].ctx.pc;
        let mut l = first;
        l.push((entry, [0; 3]));
        self.core = 1;
        self.current[1] = Some(t);
        self.restore(t);
        step(self, l);
        let c = self.c();
        c.s.pc = c.npc;
        self.save();
        self.set_state(t, State::Running);
    }

    // --- Boucle ---

    /// Avance jusqu'à la fin de l'image.
    pub fn run_frame(&mut self, engine: &mut crate::ppc::engine::Engine) -> Result<(), String> {
        self.frame_done = false;
        while !self.frame_done && self.exited.is_none() {
            self.fire();
            if self.frame_done {
                break;
            }
            let next = self.events.peek().map_or(u64::MAX, |e| e.0 .0);
            // Un seul cœur occupé : tranches longues.
            let busy = (0..3).filter(|&k| self.current[k].is_some() || self.best(k).is_some()).count();
            if busy == 0 {
                self.time = next.max(self.time);
                continue;
            }
            let mut end = next.min(self.time + if busy == 1 { 10 * SLICE } else { SLICE });
            let mut last = self.time;
            for k in 0..3 {
                let from = self.core_time[k].max(self.time);
                if from >= end {
                    continue;
                }
                self.core = k;
                let c = self.c();
                c.cfg.core = k as u32;
                c.end = from;
                c.left = 0;
                match self.current[k] {
                    Some(t) => self.restore(t),
                    None => {
                        if self.best(k).is_none() {
                            continue;
                        }
                    }
                }
                self.resched = false;
                c.stop = false;
                self.preempt();
                c.s.pc = c.npc;
                if self.current[k].is_some() {
                    c.stop = false;
                    if let Err(e) = engine.run(end) {
                        return Err(e);
                    }
                    if let Some((v, pc, bits)) = c.fault.take() {
                        let t = self.cur();
                        self.exited = Some(format!("exception {v:x} en {pc:08x} (instruction {:08x}, SRR1 {bits:08x}), lr {:08x}, fil {t}", self.mem.r32(pc), c.s.lr));
                        return Ok(());
                    }
                }
                self.save();
                self.core_time[k] = c.now();
                last = last.max(c.now());
                // Tranche abrégée (réveil ailleurs, échéance proche) : les cœurs suivants s'arrêtent là aussi.
                if c.stop && self.current[k].is_some() {
                    end = end.min(c.now().max(self.time + 1));
                }
                let n = self.events.peek().map_or(u64::MAX, |e| e.0 .0);
                end = end.min(n.max(self.time + 1));
                if self.exited.is_some() {
                    break;
                }
            }
            // Plus aucun travail : le temps reprend où le dernier cœur s'est arrêté.
            let busy = (0..3).any(|k| self.current[k].is_some() || self.best(k).is_some());
            self.time = if busy { end } else { end.min(last) };
        }
        Ok(())
    }

    /// Échéances passées.
    fn fire(&mut self) {
        while let Some(&Reverse((at, _, e))) = self.events.peek() {
            if at > self.time {
                break;
            }
            self.events.pop();
            let c = self.c();
            c.end = self.time;
            c.left = 0;
            match e {
                Event::Timeout(t, k) => {
                    if self.threads[t].state == State::Waiting && self.threads[t].token == k {
                        super::coreinit::timed_out(self, t);
                    }
                }
                Event::Alarm(a, k) => super::coreinit::alarm_fired(self, a, k, at),
                Event::Vsync => {
                    self.push_event(at + FRAME, Event::Vsync);
                    self.frames += 1;
                    self.frame_done = true;
                    super::gx2::vsync(self);
                    return;
                }
                Event::Ax => super::ax::tick(self, at),
                Event::Io(id) => super::fsapi::done(self, id),
            }
        }
    }

    pub fn describe(&self) -> String {
        let mut o = String::new();
        for (i, t) in self.threads.iter().enumerate() {
            if t.state != State::Dead && !t.service {
                o += &format!("\nfil {i} {:08x} « {} » {:?} {:?} priorité {} affinité {} suspendu {} pc {:08x} lr {:08x} r1 {:08x}", t.addr, self.mem.str(self.mem.r32(t.addr + T_NAME)), t.state, t.wait, t.prio, t.affinity, t.suspend, t.ctx.pc, t.ctx.lr, t.ctx.r[1]);
            }
        }
        o
    }
}

/// # Safety
/// `ctx` est l'`Os` de la machine.
pub unsafe fn bus_hle(ctx: *mut std::ffi::c_void, op: u32) {
    (*(ctx as *mut Os)).hle(op)
}
/// # Safety
/// Voir `bus_hle`.
pub unsafe fn bus_read(ctx: *mut std::ffi::c_void, a: u32, n: u32) -> u64 {
    let os = &mut *(ctx as *mut Os);
    // Accès à cheval sur la fin d'une zone, ou dans une zone courte.
    let mut v = 0;
    for i in 0..n {
        v = v << 8 | os.mem.r8(a.wrapping_add(i)) as u64;
    }
    os.bad_access(a, n, false);
    v
}
/// # Safety
/// Voir `bus_hle`.
pub unsafe fn bus_write(ctx: *mut std::ffi::c_void, a: u32, n: u32, v: u64) {
    let os = &mut *(ctx as *mut Os);
    for i in 0..n {
        os.mem.w8(a.wrapping_add(i), (v >> (8 * (n - 1 - i))) as u8);
    }
    os.bad_access(a, n, true);
}

impl Os {
    fn bad_access(&mut self, a: u32, n: u32, write: bool) {
        if self.mem.ptr(a, n).is_some() {
            return;
        }
        self.mem.bad += 1;
        if self.mem.bad <= 10 {
            let c = self.c();
            let s = format!("accès invalide ({}) en {a:08x}, pc {:08x} lr {:08x} fil {}", if write { "écriture" } else { "lecture" }, c.s.pc, c.s.lr, self.cur());
            self.note(s);
        }
        // Programme perdu : il ne fait plus que des accès invalides.
        if self.mem.bad > 2_000_000 && self.exited.is_none() {
            self.exited = Some("trop d'accès invalides".into());
            self.end_slice();
        }
    }
}
