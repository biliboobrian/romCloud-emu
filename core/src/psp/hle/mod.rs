//! Noyau et bibliothèques simulés : objets, appels système, interruptions.
//!
//! Les fonctions sont retrouvées par NID, calculé d'après leur nom (quatre premiers octets de son SHA-1).
use std::collections::HashMap;
use std::path::PathBuf;

use super::cpu::Regs;
use super::disc::Disc;
use super::*;

pub mod atrac;
pub mod atrac3;
pub mod atrac3p;
pub mod atrac3p_tab;
pub mod audio;
pub mod h264;
pub mod h264_mb;
pub mod h264_rec;
pub mod h264_tab;
#[cfg(test)]
mod h264_test;
pub mod io;
pub mod media;
pub mod memory;
pub mod misc;
pub mod sas;
pub mod sync;
pub mod thread;
pub mod utility;

pub use memory::{Heap, Where};

pub type F = fn(&mut Psp);

pub mod err {
    pub const ERROR: u32 = 0x8002_0001;
    pub const ILLEGAL_CONTEXT: u32 = 0x8002_0064;
    pub const ILLEGAL_ARGUMENT: u32 = 0x8002_00D2;
    pub const ILLEGAL_ADDR: u32 = 0x8002_00D3;
    pub const NO_MEMORY: u32 = 0x8002_0190;
    pub const ILLEGAL_ATTR: u32 = 0x8002_0191;
    pub const ILLEGAL_ENTRY: u32 = 0x8002_0192;
    pub const ILLEGAL_PRIORITY: u32 = 0x8002_0193;
    pub const ILLEGAL_STACK: u32 = 0x8002_0194;
    pub const ILLEGAL_MODE: u32 = 0x8002_0195;
    pub const ILLEGAL_THID: u32 = 0x8002_0197;
    pub const UNKNOWN_THID: u32 = 0x8002_0198;
    pub const UNKNOWN_SEMID: u32 = 0x8002_0199;
    pub const UNKNOWN_EVFID: u32 = 0x8002_019A;
    pub const UNKNOWN_MBXID: u32 = 0x8002_019B;
    pub const UNKNOWN_VPLID: u32 = 0x8002_019C;
    pub const UNKNOWN_FPLID: u32 = 0x8002_019D;
    pub const UNKNOWN_MPPID: u32 = 0x8002_019E;
    pub const UNKNOWN_ALMID: u32 = 0x8002_019F;
    pub const UNKNOWN_TEID: u32 = 0x8002_01A0;
    pub const UNKNOWN_CBID: u32 = 0x8002_01A1;
    pub const DORMANT: u32 = 0x8002_01A2;
    pub const SUSPEND: u32 = 0x8002_01A3;
    pub const NOT_DORMANT: u32 = 0x8002_01A4;
    pub const NOT_SUSPEND: u32 = 0x8002_01A5;
    pub const NOT_WAIT: u32 = 0x8002_01A6;
    pub const CAN_NOT_WAIT: u32 = 0x8002_01A7;
    pub const WAIT_TIMEOUT: u32 = 0x8002_01A8;
    pub const WAIT_CANCEL: u32 = 0x8002_01A9;
    pub const RELEASE_WAIT: u32 = 0x8002_01AA;
    pub const THREAD_TERMINATED: u32 = 0x8002_01AC;
    pub const SEMA_ZERO: u32 = 0x8002_01AD;
    pub const SEMA_OVF: u32 = 0x8002_01AE;
    pub const EVF_COND: u32 = 0x8002_01AF;
    pub const EVF_MULTI: u32 = 0x8002_01B0;
    pub const EVF_ILPAT: u32 = 0x8002_01B1;
    pub const MBOX_NOMSG: u32 = 0x8002_01B2;
    pub const MPP_FULL: u32 = 0x8002_01B3;
    pub const MPP_EMPTY: u32 = 0x8002_01B4;
    pub const WAIT_DELETE: u32 = 0x8002_01B5;
    pub const ILLEGAL_MEMBLOCK: u32 = 0x8002_01B6;
    pub const ILLEGAL_MEMSIZE: u32 = 0x8002_01B7;
    pub const ILLEGAL_SIZE: u32 = 0x8002_01BC;
    pub const ILLEGAL_COUNT: u32 = 0x8002_01BD;
    pub const UNKNOWN_VTID: u32 = 0x8002_01BE;
    pub const ILLEGAL_VTID: u32 = 0x8002_01BF;
    pub const MUTEX_NOT_FOUND: u32 = 0x8002_01C3;
    pub const MUTEX_LOCKED: u32 = 0x8002_01C4;
    pub const MUTEX_UNLOCKED: u32 = 0x8002_01C5;
    pub const MUTEX_OVF: u32 = 0x8002_01C6;
    pub const MUTEX_UDF: u32 = 0x8002_01C7;
    pub const MUTEX_RECURSIVE: u32 = 0x8002_01C8;
    pub const MBOX_DUP: u32 = 0x8002_01C9;
    pub const LWMUTEX_NOT_FOUND: u32 = 0x8002_01CA;
    pub const LWMUTEX_LOCKED: u32 = 0x8002_01CB;
    pub const LWMUTEX_UNLOCKED: u32 = 0x8002_01CC;
    pub const LWMUTEX_OVF: u32 = 0x8002_01CD;
    pub const LWMUTEX_UDF: u32 = 0x8002_01CE;
    pub const LWMUTEX_RECURSIVE: u32 = 0x8002_01CF;
    pub const UNKNOWN_TLSPL: u32 = 0x8002_01D0;
    pub const TOO_MANY_TLSPL: u32 = 0x8002_01D1;
    pub const TLSPL_IN_USE: u32 = 0x8002_01D2;
    pub const UNKNOWN_UID: u32 = 0x8002_00CB;
    pub const ILLEGAL_PARTITION: u32 = 0x8002_00D6;
    pub const PARTITION_IN_USE: u32 = 0x8002_00D7;
    pub const ILLEGAL_MEMBLOCKTYPE: u32 = 0x8002_00D8;
    pub const MEMBLOCK_ALLOC: u32 = 0x8002_00D9;
}

pub struct Import {
    pub lib: String,
    pub nid: u32,
    pub name: String,
    pub f: Option<F>,
    pub stubs: Vec<u32>,
    pub calls: u64,
    pub forbidden: bool,
}

pub struct Module {
    pub name: String,
    pub path: String,
    pub attr: u32,
    pub version: u32,
    pub gp: u32,
    pub base: u32,
    pub size: u32,
    pub entry: u32,
    pub start: u32,
    pub stop: u32,
    pub start_params: u32,
    pub stop_params: u32,
    /// 4 chargé, 1 démarré, 3 arrêté.
    pub status: u32,
    pub block: u32,
    pub segs: Vec<(u32, u32)>,
    pub fake: bool,
    pub text: u32,
    pub data: u32,
    pub bss: u32,
}

pub enum Obj {
    Thread(Box<thread::Thread>),
    Sema(sync::Sema),
    Evf(sync::Evf),
    Mutex(sync::Mutex),
    LwMutex(sync::LwMutex),
    Mbx(sync::Mbx),
    Pipe(sync::Pipe),
    Fpl(sync::Fpl),
    Vpl(sync::Vpl),
    Tls(sync::Tls),
    Alarm(sync::Alarm),
    VTimer(sync::VTimer),
    Callback(sync::Callback),
    EventHandler(sync::EventHandler),
    Block(memory::Block),
    Module(Box<Module>),
    Other,
}

/// Programme interrompu par un gestionnaire d'interruption.
pub struct IntrFrame {
    pub regs: Regs,
    pub done: IntrDone,
}

#[derive(Clone, Debug)]
pub enum IntrDone {
    None,
    Alarm(u32),
    VTimer(u32, u64),
    Ge(u32, u32),
    Sub(u32, u32),
}

#[derive(Clone, Debug)]
pub struct IntrCall {
    pub entry: u32,
    pub args: [u32; 4],
    pub gp: u32,
    pub done: IntrDone,
}

pub struct Display {
    pub addr: u32,
    pub stride: u32,
    pub fmt: u32,
    /// Valeurs à prendre au prochain retour de trame.
    pub next: Option<(u32, u32, u32)>,
    pub mode: u32,
    pub w: u32,
    pub h: u32,
    pub flips: u64,
    pub brightness: u32,
    pub set: bool,
}

pub struct SubIntr {
    pub func: u32,
    pub arg: u32,
    pub enabled: bool,
    pub gp: u32,
}

pub struct State {
    pub user: Heap,
    pub kernel: Heap,
    pub volatile: Heap,
    pub display: Display,
    pub host_dir: PathBuf,
    pub ms_boot: Option<PathBuf>,
    pub disc: Option<Disc>,
    pub disc_id: String,
    pub boot_path: String,
    pub cwd: String,
    pub main_module: u32,
    pub io: io::Io,
    pub audio: audio::Audio,
    pub util: utility::Util,
    pub media: media::Media,
    pub ctrl: misc::Ctrl,
    pub subintr: HashMap<(u32, u32), SubIntr>,
    pub sdk_version: u32,
    pub umd_cb: u32,
    pub umd_active: bool,
    pub umd_err: u32,
    pub exit_cb: u32,
    pub power_cbs: [u32; 16],
    pub ms_cb: u32,
    pub volatile_locked: bool,
    pub tls_used: [bool; 16],
    pub lang: u32,
    pub pll: u32,
    pub bus: u32,
    pub cpu_clk: u32,
    pub heaps: HashMap<u32, Heap>,
    pub hcount_base: u64,
    pub intr_wait: Vec<u32>,
    pub rtc_offset: u64,
    pub wait_seq: u64,
    pub compiler: u32,
    pub thread_handlers_depth: u32,
    pub sysclock_wake: u64,
    pub mt: HashMap<u32, misc::Mt>,
    pub net: HashMap<String, u32>,
    pub last_syscall: u32,
    pub dispatch_reasons: u32,
    pub sas: HashMap<u32, sas::Core>,
}

impl State {
    pub fn new() -> State {
        State {
            user: Heap::new(super::USER_BASE, 0x0180_0000),
            volatile: Heap::new(0x0840_0000, 0x40_0000),
            kernel: Heap::new(0x0810_0000, 0x0070_0000),
            display: Display { addr: 0, stride: 0, fmt: 0, next: None, mode: 0, w: 480, h: 272, flips: 0, brightness: 64, set: false },
            host_dir: PathBuf::new(),
            ms_boot: None,
            disc: None,
            disc_id: String::new(),
            boot_path: String::new(),
            cwd: "ms0:".into(),
            main_module: 0,
            io: io::Io::new(),
            audio: audio::Audio::new(),
            util: utility::Util::new(),
            media: media::Media::new(),
            ctrl: misc::Ctrl::new(),
            subintr: HashMap::new(),
            sdk_version: 0,
            umd_cb: 0,
            umd_active: false,
            umd_err: 0,
            exit_cb: 0,
            power_cbs: [0; 16],
            ms_cb: 0,
            volatile_locked: false,
            tls_used: [false; 16],
            lang: 2,
            pll: 222,
            bus: 111,
            cpu_clk: 222,
            heaps: HashMap::new(),
            hcount_base: 0,
            intr_wait: Vec::new(),
            rtc_offset: 0,
            wait_seq: 0,
            compiler: 0,
            thread_handlers_depth: 0,
            sysclock_wake: 0,
            mt: HashMap::new(),
            net: HashMap::new(),
            last_syscall: 0,
            dispatch_reasons: 0,
            sas: HashMap::new(),
        }
    }
}

/// SHA-1 (NID des fonctions).
pub fn sha1(d: &[u8]) -> [u8; 20] {
    let mut h = [0x6745_2301u32, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut m = d.to_vec();
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&((d.len() as u64) * 8).to_be_bytes());
    for c in m.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(c[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut cc, mut dd, mut e] = h;
        for (i, &x) in w.iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => (b & cc | !b & dd, 0x5A82_7999),
                1 => (b ^ cc ^ dd, 0x6ED9_EBA1),
                2 => (b & cc | b & dd | cc & dd, 0x8F1B_BCDC),
                _ => (b ^ cc ^ dd, 0xCA62_C1D6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(x);
            e = dd;
            dd = cc;
            cc = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, cc, dd, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut o = [0; 20];
    for (i, x) in h.iter().enumerate() {
        o[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    o
}

pub fn nid(name: &str) -> u32 {
    let h = sha1(name.as_bytes());
    u32::from_le_bytes([h[0], h[1], h[2], h[3]])
}

/// Toutes les fonctions connues, par NID. Nom « 0xNID nom » : NID sans rapport avec le nom.
pub fn build_table() -> HashMap<u32, (&'static str, F)> {
    let mut t: HashMap<u32, (&'static str, F)> = HashMap::new();
    for l in [thread::TABLE, sync::TABLE, memory::TABLE, io::TABLE, audio::TABLE, misc::TABLE, sas::TABLE, utility::TABLE, media::TABLE, crate::psp::ge::list::TABLE] {
        for &(n, f) in l {
            match n.strip_prefix("0x") {
                Some(r) => {
                    let (h, name) = r.split_once(' ').unwrap_or((r, r));
                    t.insert(u32::from_str_radix(h, 16).unwrap(), (name, f));
                }
                None => {
                    t.insert(nid(n), (n, f));
                }
            }
        }
    }
    t
}

impl Psp {
    pub fn hle_init(&mut self) {
        // Zone basse réservée par le système.
        self.k.user.alloc_at(super::USER_BASE, 0x4000, "usersystemlib");
        // PSP_TIME (secondes depuis 1970) : heure fixe, essais reproductibles.
        if let Some(t) = std::env::var("PSP_TIME").ok().and_then(|v| v.parse::<u64>().ok()) {
            self.k.rtc_offset = t * 1_000_000;
            return;
        }
        self.k.rtc_offset = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros() as u64).unwrap_or(0);
    }

    // --- Arguments et résultat ---

    pub fn a(&self, i: usize) -> u32 {
        let r = &self.e.cpu.s.r;
        if i < 8 {
            r[4 + i]
        } else {
            self.mem.r32(r[29].wrapping_add(4 * (i as u32 - 8)))
        }
    }
    pub fn a64(&self, i: usize) -> u64 {
        self.a(i) as u64 | (self.a(i + 1) as u64) << 32
    }
    pub fn fa(&self, i: usize) -> f32 {
        f32::from_bits(self.e.cpu.s.f[12 + i])
    }
    pub fn ret(&mut self, v: u32) {
        self.e.cpu.s.r[2] = v;
    }
    pub fn ret64(&mut self, v: u64) {
        self.e.cpu.s.r[2] = v as u32;
        self.e.cpu.s.r[3] = (v >> 32) as u32;
    }
    pub fn fret(&mut self, v: f32) {
        self.e.cpu.s.f[0] = v.to_bits();
    }
    pub fn gp(&self) -> u32 {
        self.e.cpu.s.r[28]
    }

    pub fn new_obj(&mut self, o: Obj) -> u32 {
        let id = self.next_uid;
        self.next_uid += 2;
        self.objs.insert(id, o);
        id
    }

    pub fn syscall(&mut self, code: u32) {
        match code {
            SYS_ICACHE => {
                let pc = self.e.cpu.s.pc;
                let _ = pc;
                self.e.invalidate_all();
                return;
            }
            SYS_RET_INTR => return self.end_intr(),
            SYS_RET_CB => return self.end_callback(),
            SYS_THREAD_EXIT => {
                let v = self.e.cpu.s.r[2];
                let ext = self.thread(self.cur).is_some_and(|t| !t.ext.is_empty());
                let v = if (v as i32) < 0 && !ext { err::ILLEGAL_ARGUMENT } else { v };
                return self.exit_thread(v, false);
            }
            _ => {}
        }
        // L'appel rompt la paire LL/SC.
        self.e.cpu.s.ll = 0;
        let Some(imp) = self.imports.get_mut(code as usize) else {
            self.warn(&format!("appel système {code:x} inconnu"));
            return;
        };
        imp.calls += 1;
        let name = if self.debug { imp.name.clone() } else { String::new() };
        match imp.f {
            Some(f) => {
                let log = self.debug.then(|| (name, [self.a(0), self.a(1), self.a(2), self.a(3)]));
                let th = self.cur;
                let ra = self.e.cpu.s.r[31];
                self.eat(120);
                // Créations et suppressions d'objets : interdites dans une interruption.
                if self.in_intr.is_some() && self.imports[code as usize].forbidden {
                    self.ret(err::ILLEGAL_CONTEXT);
                } else {
                    f(self);
                }
                if let Some((n, a)) = log {
                    eprintln!("[{}] {:08x} {n}({:x}, {:x}, {:x}, {:x}) = {:x} ra {ra:08x}", self.now_us(), th, a[0], a[1], a[2], a[3], if self.cur == th { self.e.cpu.s.r[2] } else { 0xDEAD });
                }
            }
            None => {
                let m = format!("fonction inconnue {} {} ({:x}, {:x}, {:x}) ra {:08x}", imp.lib, imp.name, self.e.cpu.s.r[4], self.e.cpu.s.r[5], self.e.cpu.s.r[6], self.e.cpu.s.r[31]);
                let key = format!("fonction inconnue {} {}", imp.lib, imp.name);
                if !self.warned.contains_key(&key) {
                    self.warned.insert(key, 1);
                    if self.log_unknown {
                        eprintln!("[psp] {m}");
                    }
                }
                self.ret(0);
            }
        }
        if self.e.cpu.s.r[0] != 0 {
            self.e.cpu.s.r[0] = 0;
        }
    }

    // --- Interruptions ---

    pub fn queue_intr(&mut self, c: IntrCall) {
        self.intr_queue.push_back(c);
    }

    pub fn start_intr(&mut self) {
        let Some(c) = self.intr_queue.pop_front() else { return };
        let saved = self.e.cpu.s.clone();
        let s = &mut self.e.cpu.s;
        if self.cur == 0 {
            s.r[29] = INTR_STACK;
        } else {
            s.r[29] = INTR_STACK - 0x100;
        }
        s.r[4..8].copy_from_slice(&c.args);
        s.r[31] = RET_INTR;
        s.r[28] = c.gp;
        s.pc = c.entry;
        s.ll = 0;
        s.fcr31 = 0xE00;
        self.in_intr = Some(IntrFrame { regs: saved, done: c.done });
    }

    fn end_intr(&mut self) {
        let Some(f) = self.in_intr.take() else { return };
        let v0 = self.e.cpu.s.r[2];
        let ll_break = 0;
        self.e.cpu.s = f.regs;
        self.e.cpu.s.ll = ll_break;
        match f.done {
            IntrDone::Alarm(id) => self.alarm_returned(id, v0),
            IntrDone::VTimer(id, gen) => self.vtimer_returned(id, gen, v0),
            IntrDone::Ge(id, gen) => self.ge_callback_returned(id, gen),
            _ => {}
        }
    }

    /// Gestionnaires secondaires de l'interruption `n`.
    pub fn queue_subintr(&mut self, n: u32) {
        let mut l: Vec<(u32, u32, u32, u32)> = self.k.subintr.iter().filter(|(k, s)| k.0 == n && s.enabled && s.func != 0).map(|(k, s)| (k.1, s.func, s.arg, s.gp)).collect();
        l.sort();
        for (sub, func, arg, gp) in l {
            self.queue_intr(IntrCall { entry: func, args: [sub, arg, 0, 0], gp, done: IntrDone::Sub(n, sub) });
        }
    }
}
