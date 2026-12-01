//! Noyau et bibliothèques simulés. Les fonctions sont retrouvées par NID, d'après la base publique de vitasdk.
use std::collections::{BTreeMap, HashMap};

use super::Vita;

pub mod clib;
pub mod io;
pub mod memory;
pub mod misc;
pub mod sync;
pub mod thread;

/// Fonction simulée : rend r0 (ignoré si le fil a été mis en attente).
pub type F = fn(&mut Vita) -> u32;

pub mod err {
    pub const ILLEGAL_ADDR: u32 = 0x8002_0006;
    pub const ILLEGAL_SIZE: u32 = 0x8002_000B;
    pub const ILLEGAL_ATTR: u32 = 0x8002_000E;
    pub const ILLEGAL_COUNT: u32 = 0x8002_000F;
    pub const ILLEGAL_PATTERN: u32 = 0x8002_000D;
    pub const INVALID_ARGUMENT: u32 = 0x8002_0005;
    pub const INVALID_UID: u32 = 0x8002_4501;
    pub const NO_FREE_PHYSICAL: u32 = 0x8002_4308;
    pub const BLOCK_ERROR: u32 = 0x8002_4700;
    pub const ILLEGAL_PRIORITY: u32 = 0x8002_8023;
    pub const DORMANT: u32 = 0x8002_8027;
    pub const NOT_DORMANT: u32 = 0x8002_8028;
    pub const UNKNOWN_THREAD: u32 = 0x8002_8021;
    pub const WAIT_TIMEOUT: u32 = 0x8002_8005;
    pub const WAIT_CANCEL: u32 = 0x8002_8006;
    pub const WAIT_DELETE: u32 = 0x8002_8008;
    pub const UNKNOWN_CB: u32 = 0x8002_80A1;
    pub const UNKNOWN_EVF: u32 = 0x8002_80E1;
    pub const EVF_MULTI: u32 = 0x8002_80E2;
    pub const EVF_COND: u32 = 0x8002_80E3;
    pub const UNKNOWN_SEMA: u32 = 0x8002_8101;
    pub const SEMA_ZERO: u32 = 0x8002_8102;
    pub const SEMA_OVF: u32 = 0x8002_8103;
    pub const SIGNAL_SENT: u32 = 0x8002_8121;
    pub const UNKNOWN_MUTEX: u32 = 0x8002_8141;
    pub const MUTEX_RECURSIVE: u32 = 0x8002_8142;
    pub const MUTEX_OVF: u32 = 0x8002_8143;
    pub const MUTEX_UDF: u32 = 0x8002_8144;
    pub const MUTEX_OWN: u32 = 0x8002_8145;
    pub const MUTEX_NOT_OWNED: u32 = 0x8002_8146;
    /// Écart entre les codes des mutex et ceux des mutex légers.
    pub const LW: u32 = 0x40;
    pub const UNKNOWN_COND: u32 = 0x8002_81A1;
    pub const UNKNOWN_LWCOND: u32 = 0x8002_81C1;
    pub const UNKNOWN_RW: u32 = 0x8002_81E1;
    pub const RW_RECURSIVE: u32 = 0x8002_81E2;
    pub const RW_NOT_OWNED: u32 = 0x8002_81E4;
    pub const RW_LOCK: u32 = 0x8002_81E6;
    pub const UNKNOWN_PIPE: u32 = 0x8002_8221;
    pub const PIPE_FULL: u32 = 0x8002_8222;
    pub const PIPE_EMPTY: u32 = 0x8002_8223;
    pub const UNKNOWN_TIMER: u32 = 0x8002_8241;
    pub const MODULE_NOT_FOUND: u32 = 0x8002_D01E;
    pub const MODULE_ERROR: u32 = 0x8002_D000;
}

pub enum Obj {
    Thread(Box<thread::Thread>),
    Sema(sync::Sema),
    Evf(sync::Evf),
    Mutex(sync::Mutex),
    Cond(sync::Cond),
    Rw(sync::Rw),
    Pipe(sync::Pipe),
    Timer(sync::Timer),
    Callback(sync::Callback),
    Block(memory::Block),
}

pub struct Display {
    pub base: u32,
    pub pitch: u32,
    pub format: u32,
    pub w: u32,
    pub h: u32,
    /// Prise au prochain retour de trame.
    pub next: Option<[u32; 5]>,
    pub flips: u64,
    pub callbacks: Vec<u32>,
}

pub struct Kernel {
    pub process_param: u32,
    /// Modèle de la zone propre à chaque fil (adresse, octets, taille).
    pub tls: (u32, u32, u32),
    pub vars: BTreeMap<u32, u32>,
    pub pool: (u32, u32),
    pub display: Display,
    pub audio: misc::Audio,
    /// Microsecondes depuis 1970 au démarrage.
    pub rtc: u64,
    /// Zone morte, inclinaison, magnétomètre, angle (f32).
    pub motion: [u32; 4],
    pub ctrl_mode: u32,
    pub touch_on: [bool; 2],
    pub dialogs: misc::Dialogs,
    pub sysmodules: std::collections::BTreeSet<u32>,
    /// Mutex et conditions légers : adresse de la structure → objet.
    pub lw: HashMap<u32, u32>,
    pub lwcond: HashMap<u32, u32>,
    pub spaces: BTreeMap<u32, memory::Heap>,
    pub random: u64,
}

impl Kernel {
    pub fn new() -> Kernel {
        // Horloge : VITA_RTC (secondes depuis 1970) la fixe ; sinon celle de l'appareil.
        let secs = std::env::var("VITA_RTC").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
        Kernel {
            process_param: 0,
            tls: (0, 0, 0),
            vars: BTreeMap::new(),
            pool: (0, 0),
            display: Display { base: 0, pitch: 960, format: 0, w: 960, h: 544, next: None, flips: 0, callbacks: Vec::new() },
            audio: misc::Audio::new(),
            rtc: secs * 1_000_000,
            motion: [1, 1, 0, 0],
            ctrl_mode: 0,
            touch_on: [false; 2],
            dialogs: misc::Dialogs::default(),
            sysmodules: Default::default(),
            lw: HashMap::new(),
            lwcond: HashMap::new(),
            spaces: BTreeMap::new(),
            random: 0x1234_5678_9ABC_DEF1,
        }
    }
}

/// NID → nom, d'après la base publique (vita-headers, licence MIT).
pub fn names() -> HashMap<u32, &'static str> {
    let mut m = HashMap::new();
    for l in include_str!("../nids.txt").lines() {
        if let Some((h, n)) = l.split_once(' ') {
            if h.len() == 8 {
                if let Ok(v) = u32::from_str_radix(h, 16) {
                    m.entry(v).or_insert(n.trim_start_matches('='));
                }
            }
        }
    }
    m
}

pub fn table() -> HashMap<&'static str, F> {
    let mut t: HashMap<&'static str, F> = HashMap::new();
    for l in [thread::TABLE, sync::TABLE, memory::TABLE, io::TABLE, misc::TABLE, clib::TABLE, super::gxm::TABLE] {
        for &(n, f) in l {
            t.insert(n, f);
        }
    }
    t
}
