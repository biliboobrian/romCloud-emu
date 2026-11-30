//! Noyau de la Xbox en HLE : objets, fils, attentes, mémoire, interruptions, DPC, temporisateurs,
//! exceptions (SEH). Les fonctions exportées (par numéro) sont dans `exports`.
use std::collections::{BTreeMap, HashMap, VecDeque};

use super::fs::{Node, Volume};
use crate::x86::engine::{Engine, Event};
use crate::x86::{self, Cpu, EAX, EBP, EBX, ECX, EDI, EDX, ESI, ESP};

/// Routines du système : adresse = base + 4 × numéro (zone jamais projetée).
pub const HLE_BASE: u32 = 0x8FF0_0000;
/// Retours spéciaux (fin d'un appel fait par le système, gestionnaire d'exception, fin d'un fil).
pub const RET_NESTED: u32 = HLE_BASE + 0x1000;
pub const RET_EXCEPTION: u32 = HLE_BASE + 0x1004;
pub const RET_THREAD: u32 = HLE_BASE + 0x1008;
pub const RET_APC: u32 = HLE_BASE + 0x100C;
pub const HLE_END: u32 = HLE_BASE + 0x2000;

/// Données exportées du noyau (projetées en 0x80010000, comme l'image du noyau).
pub const KDATA: u32 = 0x8001_0000;

pub const RAM: usize = 64 << 20;
pub const CPU_HZ: u64 = 733_333_333;

pub const STATUS_SUCCESS: u32 = 0;
pub const STATUS_TIMEOUT: u32 = 0x102;
pub const STATUS_PENDING: u32 = 0x103;
pub const STATUS_USER_APC: u32 = 0xC0;
pub const STATUS_ALERTED: u32 = 0x101;
pub const STATUS_ABANDONED: u32 = 0x80;
pub const STATUS_NO_MORE_FILES: u32 = 0x8000_0006;
pub const STATUS_UNSUCCESSFUL: u32 = 0xC000_0001;
pub const STATUS_NOT_IMPLEMENTED: u32 = 0xC000_0002;
pub const STATUS_INVALID_HANDLE: u32 = 0xC000_0008;
pub const STATUS_INVALID_PARAMETER: u32 = 0xC000_000D;
pub const STATUS_NO_SUCH_FILE: u32 = 0xC000_000F;
pub const STATUS_END_OF_FILE: u32 = 0xC000_0011;
pub const STATUS_NO_MEMORY: u32 = 0xC000_0017;
pub const STATUS_ACCESS_DENIED: u32 = 0xC000_0022;
pub const STATUS_OBJECT_NAME_NOT_FOUND: u32 = 0xC000_0034;
pub const STATUS_OBJECT_NAME_COLLISION: u32 = 0xC000_0035;
pub const STATUS_OBJECT_PATH_NOT_FOUND: u32 = 0xC000_003A;
pub const STATUS_MUTANT_NOT_OWNED: u32 = 0xC000_0046;
pub const STATUS_SEMAPHORE_LIMIT: u32 = 0xC000_0047;
pub const STATUS_FILE_IS_A_DIRECTORY: u32 = 0xC000_00BA;
pub const STATUS_NOT_A_DIRECTORY: u32 = 0xC000_0103;
pub const STATUS_CANCELLED: u32 = 0xC000_0120;

// Types des objets de synchronisation (octet 0 de l'en-tête).
pub const T_NOTIF_EVENT: u32 = 0;
pub const T_SYNC_EVENT: u32 = 1;
pub const T_MUTANT: u32 = 2;
pub const T_QUEUE: u32 = 4;
pub const T_SEMAPHORE: u32 = 5;
pub const T_THREAD: u32 = 6;
pub const T_NOTIF_TIMER: u32 = 8;
pub const T_SYNC_TIMER: u32 = 9;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Event,
    Mutant,
    Semaphore,
    Timer,
    Thread,
    File,
    Symlink,
    Directory,
    IoCompletion,
    Other,
}

pub struct Object {
    pub kind: Kind,
    pub refs: u32,
    pub name: Option<String>,
    /// Corps alloué par le système (à libérer).
    pub owned: bool,
    pub target: String,
}

pub struct FileState {
    pub volume: Volume,
    pub path: String,
    pub node: Node,
    pub dir: bool,
    pub pos: u64,
    /// Parcours d'un dossier : entrées restantes.
    pub list: Option<VecDeque<super::fs::Entry>>,
    pub delete: bool,
}

#[derive(Clone)]
pub struct Context {
    pub r: [u32; 8],
    pub eip: u32,
    pub eflags: u32,
    fres: u32,
    faux: u32,
    xmm: [[u32; 4]; 8],
    fm: [u64; 8],
    fe: [u16; 8],
    fd: [f64; 8],
    fdbl: u32,
    fvalid: u32,
    ftop: u32,
    fcw: u32,
    fsw: u32,
    mxcsr: u32,
}

impl Context {
    pub fn save(c: &Cpu) -> Context {
        Context { r: c.r, eip: c.eip, eflags: c.eflags, fres: c.fres, faux: c.faux, xmm: c.xmm, fm: c.fm, fe: c.fe, fd: c.fd, fdbl: c.fdbl, fvalid: c.fvalid, ftop: c.ftop, fcw: c.fcw, fsw: c.fsw, mxcsr: c.mxcsr }
    }
    pub fn load(&self, c: &mut Cpu) {
        c.r = self.r;
        c.eip = self.eip;
        c.eflags = self.eflags;
        c.fres = self.fres;
        c.faux = self.faux;
        c.xmm = self.xmm;
        c.fm = self.fm;
        c.fe = self.fe;
        c.fd = self.fd;
        c.fdbl = self.fdbl;
        c.fvalid = self.fvalid;
        c.ftop = self.ftop;
        c.fcw = self.fcw;
        c.fsw = self.fsw;
        c.mxcsr = self.mxcsr;
    }
    fn fresh() -> Context {
        Context { r: [0; 8], eip: 0, eflags: 0x202, fres: 1, faux: 0x100, xmm: [[0; 4]; 8], fm: [0; 8], fe: [0; 8], fd: [0.0; 8], fdbl: 0, fvalid: 0, ftop: 0, fcw: 0x27F, fsw: 0, mxcsr: 0x1F80 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Ready,
    Waiting,
    Suspended,
    Dead,
}

pub struct Wait {
    pub objs: Vec<u32>,
    pub all: bool,
    /// Échéance (unités de 100 ns depuis le démarrage).
    pub deadline: Option<u64>,
    pub alertable: bool,
}

#[derive(Clone, Copy)]
pub struct Apc {
    pub kernel: u32,
    pub normal: u32,
    pub ctx: u32,
    pub arg1: u32,
    pub arg2: u32,
}

pub struct Thread {
    /// KTHREAD (mémoire de la console).
    pub kt: u32,
    pub ctx: Context,
    pub state: State,
    pub prio: i32,
    pub base_prio: i32,
    pub wait: Option<Wait>,
    pub suspend: i32,
    pub stack_base: u32,
    pub stack_limit: u32,
    pub id: u32,
    pub seh: u32,
    pub apcs: VecDeque<Apc>,
    /// Contextes interrompus par une APC ou une exception.
    pub saved: Vec<Context>,
    pub exit_status: u32,
}

pub struct Timer {
    pub addr: u32,
    pub due: u64,
    pub period: u32,
    pub dpc: u32,
    pub apc: Option<(usize, u32, u32)>,
}

/// Résultat d'une fonction exportée.
pub enum Act {
    /// Retour : EAX et nombre d'arguments sur la pile.
    Ret(u32, u32),
    /// Retour de 64 bits (EDX:EAX).
    Ret64(u64, u32),
    /// Le contexte a été remplacé (autre fil, exception) : rien à dépiler.
    Switched,
}

pub struct Kernel {
    pub objects: HashMap<u32, Object>,
    pub handles: BTreeMap<u32, u32>,
    pub next_handle: u32,
    pub files: HashMap<u32, FileState>,
    pub threads: Vec<Thread>,
    pub cur: usize,
    pub timers: Vec<Timer>,
    pub dpcs: VecDeque<u32>,
    /// Interruptions branchées (numéro de ligne → KINTERRUPT).
    pub irqs: BTreeMap<u32, u32>,
    pub in_dpc: bool,
    pub nested: u32,
    pub links: BTreeMap<String, String>,
    pub volumes: BTreeMap<String, Volume>,
    /// Pages physiques libres.
    pub phys: Vec<bool>,
    /// Allocations contiguës : adresse physique → pages.
    pub contiguous: BTreeMap<u32, u32>,
    /// Zones réservées (NtAllocateVirtualMemory) : adresse → taille.
    pub regions: BTreeMap<u32, u32>,
    pub system: BTreeMap<u32, u32>,
    /// Petites allocations (pool) : adresse → taille, et listes libres par taille.
    pub pool: HashMap<u32, u32>,
    pool_free: HashMap<u32, Vec<u32>>,
    pool_at: u32,
    pool_end: u32,
    pub next_system: u32,
    pub next_id: u32,
    pub unknown: BTreeMap<u32, u32>,
    pub calls: u64,
    pub debug: String,
    pub trace: bool,
    pub halted: Option<String>,
    pub xbe: super::xbe::Xbe,
    pub saved_data: u32,
    pub sha: HashMap<u32, super::crypto::Sha1>,
    pub reboot: bool,
    pub irql_dirty: bool,
    pub shutdown: Vec<u32>,
    pub completions: HashMap<u32, VecDeque<[u32; 4]>>,
    pub notify: Vec<u32>,
    pub priority_boost: bool,
}

pub struct Sys<'a> {
    pub cpu: &'a mut Cpu,
    pub eng: &'a mut Engine,
    pub k: &'a mut Kernel,
}

impl Kernel {
    pub fn new(xbe: super::xbe::Xbe) -> Kernel {
        Kernel {
            objects: HashMap::new(),
            handles: BTreeMap::new(),
            next_handle: 0x10,
            files: HashMap::new(),
            threads: Vec::new(),
            cur: 0,
            timers: Vec::new(),
            dpcs: VecDeque::new(),
            irqs: BTreeMap::new(),
            in_dpc: false,
            nested: 0,
            links: BTreeMap::new(),
            volumes: BTreeMap::new(),
            phys: vec![true; RAM / 4096],
            contiguous: BTreeMap::new(),
            regions: BTreeMap::new(),
            system: BTreeMap::new(),
            pool: HashMap::new(),
            pool_free: HashMap::new(),
            pool_at: 0,
            pool_end: 0,
            next_system: 0xD010_0000,
            next_id: 4,
            unknown: BTreeMap::new(),
            calls: 0,
            debug: String::new(),
            trace: std::env::var_os("XBOX_TRACE").is_some(),
            halted: None,
            xbe,
            saved_data: 0,
            sha: HashMap::new(),
            reboot: false,
            irql_dirty: false,
            shutdown: Vec::new(),
            completions: HashMap::new(),
            notify: Vec::new(),
            priority_boost: false,
        }
    }
    /// `n` pages physiques libres à la suite, du haut vers le bas (contigu) ou une à une.
    pub fn take_contiguous(&mut self, n: usize, lo: usize, hi: usize, align: usize) -> Option<u32> {
        let align = align.max(1);
        let hi = hi.min(self.phys.len());
        if n == 0 || n > hi {
            return None;
        }
        let mut p = (hi - n) / align * align;
        loop {
            if p < lo.max(1) {
                return None;
            }
            match (p..p + n).rev().find(|&k| !self.phys[k]) {
                None => {
                    self.phys[p..p + n].fill(false);
                    return Some((p as u32) << 12);
                }
                Some(k) if k < n => return None,
                Some(k) => p = (k - n) / align * align,
            }
        }
    }
    pub fn take_page(&mut self) -> Option<u32> {
        let p = self.phys.iter().position(|&f| f)?;
        self.phys[p] = false;
        Some((p as u32) << 12)
    }
    pub fn free_page(&mut self, phys: u32) {
        if let Some(f) = self.phys.get_mut((phys >> 12) as usize) {
            *f = true;
        }
    }
    pub fn free_pages(&self) -> u32 {
        self.phys.iter().filter(|&&f| f).count() as u32
    }
}

/// Temps écoulé en unités de 100 ns.
pub fn now100(c: &Cpu) -> u64 {
    (c.cycles() as u128 * 10_000_000 / CPU_HZ as u128) as u64
}

impl Sys<'_> {
    // --- Accès à la mémoire de la console ---
    pub fn r8(&mut self, a: u32) -> u32 {
        self.cpu.mem.r8(a)
    }
    pub fn r16(&mut self, a: u32) -> u32 {
        self.cpu.mem.r16(a)
    }
    pub fn r32(&mut self, a: u32) -> u32 {
        self.cpu.mem.r32(a)
    }
    pub fn w8(&mut self, a: u32, v: u32) {
        self.cpu.mem.w8(a, v & 0xFF)
    }
    pub fn w16(&mut self, a: u32, v: u32) {
        self.cpu.mem.w16(a, v & 0xFFFF)
    }
    pub fn w32(&mut self, a: u32, v: u32) {
        self.cpu.mem.w32(a, v)
    }
    pub fn w64(&mut self, a: u32, v: u64) {
        self.cpu.mem.w64(a, v)
    }
    pub fn r64(&mut self, a: u32) -> u64 {
        self.r32(a) as u64 | (self.r32(a.wrapping_add(4)) as u64) << 32
    }
    /// Argument `n` de la fonction appelée (convention stdcall).
    pub fn arg(&mut self, n: u32) -> u32 {
        let sp = self.cpu.r[ESP];
        self.r32(sp.wrapping_add(4 + 4 * n))
    }
    pub fn cstr(&mut self, a: u32) -> String {
        let mut s = String::new();
        let mut p = a;
        while a != 0 && s.len() < 4096 {
            let b = self.r8(p);
            if b == 0 {
                break;
            }
            s.push(b as u8 as char);
            p = p.wrapping_add(1);
        }
        s
    }
    /// ANSI_STRING {longueur, capacité, adresse}.
    pub fn ansi(&mut self, a: u32) -> String {
        if a == 0 {
            return String::new();
        }
        let n = self.r16(a);
        let p = self.r32(a + 4);
        (0..n).map(|k| self.r8(p.wrapping_add(k)) as u8 as char).collect()
    }
    pub fn unicode(&mut self, a: u32) -> Vec<u16> {
        let n = self.r16(a) / 2;
        let p = self.r32(a + 4);
        (0..n).map(|k| self.r16(p.wrapping_add(2 * k)) as u16).collect()
    }

    // --- Mémoire ---
    /// Projette `n` pages physiques quelconques à `virt`, remises à zéro.
    pub fn commit(&mut self, virt: u32, n: u32) -> bool {
        if self.k.free_pages() < n {
            return false;
        }
        for i in 0..n {
            let v = virt + i * 4096;
            if self.cpu.mem.phys(v).is_none() {
                let Some(p) = self.k.take_page() else { return false };
                self.cpu.mem.ram[p as usize..p as usize + 4096].fill(0);
                self.cpu.mem.map(v, p, 1, true);
            }
        }
        true
    }
    pub fn decommit(&mut self, virt: u32, n: u32) {
        for i in 0..n {
            let v = virt + i * 4096;
            if let Some(p) = self.cpu.mem.phys(v) {
                self.forget_code(p);
                self.cpu.mem.unmap(v, 1);
                self.k.free_page(p);
            }
        }
    }
    /// Le code traduit d'une page physique rendue est oublié.
    pub fn forget_code(&mut self, p: u32) {
        let lines = self.cpu.mem.code[(p >> 12) as usize];
        if lines != 0 {
            self.cpu.mem.dirty.push((p >> 12, lines));
            self.eng.flush_dirty(self.cpu);
        }
    }
    /// Pages du système (piles, pool) à partir de 0xD0100000.
    pub fn system_alloc(&mut self, size: u32) -> u32 {
        let n = size.div_ceil(4096).max(1);
        let a = self.k.next_system;
        if a.wrapping_add(n * 4096) > 0xEFFF_0000 || !self.commit(a, n) {
            return 0;
        }
        // Une page de garde entre deux allocations.
        self.k.next_system = a + (n + 1) * 4096;
        self.k.system.insert(a, n);
        a
    }
    pub fn system_free(&mut self, a: u32) -> u32 {
        match self.k.system.remove(&a) {
            Some(n) => {
                self.decommit(a, n);
                n
            }
            None => 0,
        }
    }
    pub fn pool_alloc(&mut self, size: u32) -> u32 {
        let size = size.max(1);
        if size > 2048 {
            let a = self.system_alloc(size);
            if a != 0 {
                self.k.pool.insert(a, size);
            }
            return a;
        }
        let class = size.next_power_of_two().max(16);
        let a = match self.k.pool_free.get_mut(&class).and_then(Vec::pop) {
            Some(a) => a,
            None => {
                let at = self.k.pool_at.next_multiple_of(class.min(16).max(16));
                if at + class > self.k.pool_end || self.k.pool_at == 0 {
                    let b = self.system_alloc(0x10000);
                    if b == 0 {
                        return 0;
                    }
                    self.k.pool_at = b;
                    self.k.pool_end = b + 0x10000;
                }
                let a = self.k.pool_at.next_multiple_of(16);
                self.k.pool_at = a + class;
                a
            }
        };
        self.k.pool.insert(a, size);
        for k in (0..size).step_by(4) {
            self.w32(a + k, 0);
        }
        a
    }
    pub fn pool_release(&mut self, a: u32) {
        if let Some(size) = self.k.pool.remove(&a) {
            if size > 2048 {
                self.system_free(a);
            } else {
                self.k.pool_free.entry(size.next_power_of_two().max(16)).or_default().push(a);
            }
        }
    }

    // --- Objets et poignées ---
    /// Nouvel objet : corps de `size` octets dans la mémoire de la console, précédé de son en-tête.
    pub fn object(&mut self, kind: Kind, size: u32, name: Option<String>) -> u32 {
        let h = self.pool_alloc(size + 16);
        if h == 0 {
            return 0;
        }
        self.w32(h, 1);
        self.w32(h + 4, 0);
        let ty = KDATA + type_offset(kind);
        self.w32(h + 8, ty);
        let a = h + 16;
        self.k.objects.insert(a, Object { kind, refs: 1, name, owned: true, target: String::new() });
        a
    }
    pub fn handle(&mut self, obj: u32) -> u32 {
        let h = self.k.next_handle;
        self.k.next_handle += 4;
        self.k.handles.insert(h, obj);
        h
    }
    /// Objet d'une poignée (−2 : fil courant).
    pub fn by_handle(&mut self, h: u32) -> Option<u32> {
        match h {
            0xFFFF_FFFE => Some(self.k.threads[self.k.cur].kt),
            _ => self.k.handles.get(&h).copied(),
        }
    }
    pub fn reference(&mut self, obj: u32) {
        if let Some(o) = self.k.objects.get_mut(&obj) {
            o.refs += 1;
            self.w32(obj - 16, 0);
            let n = self.k.objects[&obj].refs;
            self.w32(obj - 16, n);
        }
    }
    pub fn dereference(&mut self, obj: u32) {
        let Some(o) = self.k.objects.get_mut(&obj) else { return };
        o.refs = o.refs.saturating_sub(1);
        let n = o.refs;
        if n == 0 && o.kind != Kind::Thread {
            let owned = o.owned;
            self.k.objects.remove(&obj);
            if let Some(f) = self.k.files.remove(&obj) {
                if f.delete {
                    let FileState { volume, path, node, .. } = f;
                    drop(node);
                    volume.delete(&path);
                }
            }
            self.k.timers.retain(|t| t.addr != obj);
            if owned {
                self.pool_release(obj - 16);
            }
        } else {
            self.w32(obj - 16, n);
        }
    }
    pub fn close(&mut self, h: u32) -> u32 {
        match self.k.handles.remove(&h) {
            Some(o) => {
                self.dereference(o);
                STATUS_SUCCESS
            }
            None => STATUS_INVALID_HANDLE,
        }
    }
    /// Objet nommé existant.
    pub fn named(&self, name: &str, kind: Kind) -> Option<u32> {
        self.k.objects.iter().find(|(_, o)| o.kind == kind && o.name.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(name))).map(|(a, _)| *a)
    }
    /// Nom d'un OBJECT_ATTRIBUTES {racine, nom, drapeaux}.
    pub fn oa_name(&mut self, oa: u32) -> (u32, String) {
        if oa == 0 {
            return (0, String::new());
        }
        let root = self.r32(oa);
        let n = self.r32(oa + 4);
        (root, self.ansi(n))
    }

    // --- Attentes ---
    pub fn init_header(&mut self, a: u32, ty: u32, size: u32, signal: u32) {
        self.w32(a, ty | size << 16);
        self.w32(a + 4, signal);
        self.w32(a + 8, a + 8);
        self.w32(a + 12, a + 8);
    }
    /// En-tête de synchronisation d'un objet (fichier : son événement).
    pub fn header(&mut self, obj: u32) -> u32 {
        match self.k.objects.get(&obj).map(|o| o.kind) {
            Some(Kind::File) => obj + 0x38,
            _ => obj,
        }
    }
    fn signaled(&mut self, obj: u32, kt: u32) -> bool {
        let s = self.r32(obj + 4) as i32;
        match self.r8(obj) {
            T_MUTANT => s > 0 || self.r32(obj + 0x18) == kt,
            _ => s > 0,
        }
    }
    /// Effet d'une attente satisfaite ; vrai si le mutant était abandonné.
    fn consume(&mut self, obj: u32, kt: u32) -> bool {
        let s = self.r32(obj + 4);
        match self.r8(obj) {
            T_SYNC_EVENT | T_SYNC_TIMER => self.w32(obj + 4, 0),
            T_SEMAPHORE => self.w32(obj + 4, s.wrapping_sub(1)),
            T_MUTANT => {
                self.w32(obj + 4, s.wrapping_sub(1));
                self.w32(obj + 0x18, kt);
                if self.r8(obj + 0x1C) != 0 {
                    self.w8(obj + 0x1C, 0);
                    return true;
                }
            }
            _ => {}
        }
        false
    }
    /// Attente satisfaite tout de suite ? Rend l'état à donner au fil.
    fn try_wait(&mut self, objs: &[u32], all: bool, kt: u32) -> Option<u32> {
        if all {
            if !objs.is_empty() && objs.iter().all(|&o| self.signaled(o, kt)) {
                let ab = objs.iter().map(|&o| self.consume(o, kt)).fold(false, |a, b| a | b);
                return Some(if ab { STATUS_ABANDONED } else { STATUS_SUCCESS });
            }
            return None;
        }
        for (k, &o) in objs.iter().enumerate() {
            if self.signaled(o, kt) {
                let ab = self.consume(o, kt);
                return Some(k as u32 + if ab { STATUS_ABANDONED } else { 0 });
            }
        }
        None
    }
    /// Attend ; `timeout` : pointeur sur un LARGE_INTEGER (0 : sans fin). `nargs` : arguments à dépiler.
    pub fn wait(&mut self, objs: Vec<u32>, all: bool, timeout: u32, alertable: bool, nargs: u32) -> Act {
        let kt = self.k.threads[self.k.cur].kt;
        if alertable && !self.k.threads[self.k.cur].apcs.is_empty() {
            self.ret(STATUS_USER_APC, nargs);
            self.deliver_apcs();
            return Act::Switched;
        }
        if let Some(s) = self.try_wait(&objs, all, kt) {
            return Act::Ret(s, nargs);
        }
        let deadline = if timeout == 0 { None } else { Some(self.deadline(timeout)) };
        let now = now100(self.cpu);
        if deadline.is_some_and(|d| d <= now) {
            // Attente nulle : laisse passer les autres fils prêts de même priorité.
            self.ret(if objs.is_empty() { STATUS_SUCCESS } else { STATUS_TIMEOUT }, nargs);
            self.yield_now();
            return Act::Switched;
        }
        if self.k.nested > 0 {
            // Une routine d'interruption ne peut pas attendre.
            return Act::Ret(STATUS_TIMEOUT, nargs);
        }
        self.ret(STATUS_SUCCESS, nargs);
        let cur = self.k.cur;
        self.k.threads[cur].wait = Some(Wait { objs, all, deadline, alertable });
        self.k.threads[cur].state = State::Waiting;
        self.switch();
        Act::Switched
    }
    /// Échéance d'un LARGE_INTEGER : négatif, relatif ; positif, heure absolue du système.
    pub fn deadline(&mut self, p: u32) -> u64 {
        let v = self.r64(p) as i64;
        let now = now100(self.cpu);
        if v <= 0 {
            now.saturating_add(v.unsigned_abs())
        } else {
            (v as u64).saturating_sub(super::exports::BOOT_TIME)
        }
    }
    /// Fils dont l'attente est devenue possible.
    pub fn wake(&mut self) {
        for t in 0..self.k.threads.len() {
            if self.k.threads[t].state != State::Waiting {
                continue;
            }
            let Some(w) = self.k.threads[t].wait.take() else { continue };
            let kt = self.k.threads[t].kt;
            match self.try_wait(&w.objs, w.all, kt) {
                Some(s) => self.ready(t, s),
                None => self.k.threads[t].wait = Some(w),
            }
        }
    }
    /// Fin de l'attente d'un fil avec le résultat `status`.
    pub fn ready(&mut self, t: usize, status: u32) {
        let th = &mut self.k.threads[t];
        th.wait = None;
        th.state = if th.suspend > 0 { State::Suspended } else { State::Ready };
        if t == self.k.cur {
            self.cpu.r[EAX] = status;
        }
        self.k.threads[t].ctx.r[EAX] = status;
    }
    pub fn set_event(&mut self, obj: u32, state: u32) -> u32 {
        let old = self.r32(obj + 4);
        self.w32(obj + 4, state);
        if state != 0 {
            self.wake();
        }
        old
    }

    // --- Fils ---
    /// Crée un fil ; rend son rang.
    pub fn create_thread(&mut self, ext: u32, stack: u32, tls: u32, start: u32, arg: u32, suspended: bool, system_routine: u32) -> usize {
        let kt = self.object(Kind::Thread, 0x140 + ext, None);
        let size = (stack.max(0x4000) + 0xFFF) & !0xFFF;
        let limit = self.system_alloc(size);
        let top = limit + size;
        self.k.next_id += 4;
        let id = self.k.next_id;
        // Données locales en haut de la pile.
        let tls_at = (top - tls) & !15;
        let tls_data = if tls > 0 { top - tls.next_multiple_of(4) } else { top };
        let _ = tls_at;
        self.init_header(kt, T_THREAD, 0x44, 0);
        self.w32(kt + 0x1C, top);
        self.w32(kt + 0x20, limit);
        self.w32(kt + 0x24, tls_data);
        self.w32(kt + 0x28, if tls > 0 { tls_data } else { 0 });
        self.w8(kt + 0x32, 8);
        self.w8(kt + 0x70, 8);
        self.w32(kt + 0x10, kt + 0x10);
        self.w32(kt + 0x14, kt + 0x10);
        self.w32(kt + 0x34, kt + 0x34);
        self.w32(kt + 0x38, kt + 0x34);
        self.w32(kt + 0x3C, kt + 0x3C);
        self.w32(kt + 0x40, kt + 0x3C);
        self.w32(kt + 0x12C, id);
        self.w32(kt + 0x130, start);
        let mut ctx = Context::fresh();
        // Zone FPU sous les données locales (comme le noyau), puis les arguments de la routine de départ.
        let mut sp = (tls_data - 0x210) & !15;
        let mut push = |s: &mut Self, v: u32| {
            sp -= 4;
            s.w32(sp, v);
        };
        if system_routine != 0 {
            push(self, arg);
            push(self, start);
            push(self, RET_THREAD);
            ctx.eip = system_routine;
        } else {
            push(self, arg);
            push(self, RET_THREAD);
            ctx.eip = start;
        }
        ctx.r[ESP] = sp;
        self.k.threads.push(Thread {
            kt,
            ctx,
            state: if suspended { State::Suspended } else { State::Ready },
            prio: 8,
            base_prio: 8,
            wait: None,
            suspend: suspended as i32,
            stack_base: top,
            stack_limit: limit,
            id,
            seh: !0,
            apcs: VecDeque::new(),
            saved: Vec::new(),
            exit_status: 0,
        });
        self.k.threads.len() - 1
    }
    pub fn thread_of(&self, kt: u32) -> Option<usize> {
        self.k.threads.iter().position(|t| t.kt == kt)
    }
    fn fs(&self) -> u32 {
        self.cpu.seg_base[x86::FS]
    }
    pub fn irql(&mut self) -> u32 {
        let a = self.fs() + 0x24;
        self.r8(a)
    }
    pub fn set_irql(&mut self, v: u32) {
        let a = self.fs() + 0x24;
        self.w8(a, v);
        self.k.irql_dirty = true;
    }
    /// Range le fil courant.
    fn park(&mut self) {
        let cur = self.k.cur;
        let fs = self.fs();
        let seh = self.r32(fs);
        if let Some(t) = self.k.threads.get_mut(cur) {
            t.ctx = Context::save(self.cpu);
            t.seh = seh;
        }
    }
    /// Reprend le fil `t`.
    pub fn resume(&mut self, t: usize) {
        self.k.cur = t;
        let th = &self.k.threads[t];
        let (kt, base, limit, seh) = (th.kt, th.stack_base, th.stack_limit, th.seh);
        th.ctx.clone().load(self.cpu);
        let fs = self.fs();
        self.w32(fs, seh);
        let tls = self.r32(kt + 0x28);
        // NtTib.StackBase : sommet de la pile sous les données locales.
        self.w32(fs + 4, if tls != 0 { base } else { base });
        self.w32(fs + 8, limit);
        self.w32(fs + 0x28, kt);
        let n = self.r32(kt + 0x4C);
        self.w32(kt + 0x4C, n + 1);
        self.w8(kt + 0x2C, 2);
    }
    /// Fil prêt le plus prioritaire, à partir du suivant du courant (tour de rôle).
    pub fn pick(&self) -> Option<usize> {
        let n = self.k.threads.len();
        let mut best: Option<usize> = None;
        for k in 1..=n {
            let t = (self.k.cur + k) % n;
            if self.k.threads[t].state == State::Ready && best.is_none_or(|b| self.k.threads[t].prio > self.k.threads[b].prio) {
                best = Some(t);
            }
        }
        best
    }
    /// Passe à un autre fil (le courant n'est plus prêt) ; sans fil prêt, la machine attend.
    pub fn switch(&mut self) {
        self.park();
        if let Some(t) = self.pick() {
            self.resume(t);
        }
    }
    /// Laisse la place à un fil prêt de priorité au moins égale.
    pub fn yield_now(&mut self) {
        if self.k.nested > 0 {
            return;
        }
        if let Some(t) = self.pick() {
            if t != self.k.cur && self.k.threads[t].prio >= self.k.threads[self.k.cur].prio {
                self.park();
                self.resume(t);
            }
        }
    }
    /// Un fil plus prioritaire est devenu prêt ?
    pub fn preempt(&mut self) {
        if self.k.nested > 0 || self.irql() >= 2 {
            return;
        }
        if let Some(t) = self.pick() {
            let cur = &self.k.threads[self.k.cur];
            if t != self.k.cur && (cur.state != State::Ready || self.k.threads[t].prio > cur.prio) {
                self.park();
                self.resume(t);
            }
        }
    }
    pub fn any_ready(&self) -> bool {
        self.k.threads.iter().any(|t| t.state == State::Ready)
    }
    pub fn running(&self) -> bool {
        self.k.threads.get(self.k.cur).is_some_and(|t| t.state == State::Ready)
    }
    pub fn end_thread(&mut self, t: usize, status: u32) {
        let kt = self.k.threads[t].kt;
        self.k.threads[t].state = State::Dead;
        self.k.threads[t].wait = None;
        self.k.threads[t].exit_status = status;
        self.w32(kt + 0x120, status);
        self.w8(kt + 0x77, 1);
        self.w32(kt + 4, 1);
        // Mutants tenus : abandonnés.
        let held: Vec<u32> = self.k.objects.iter().filter(|(_, o)| o.kind == Kind::Mutant).map(|(a, _)| *a).collect();
        for m in held {
            if self.r32(m + 0x18) == kt && (self.r32(m + 4) as i32) <= 0 {
                self.w32(m + 4, 1);
                self.w32(m + 0x18, 0);
                self.w8(m + 0x1C, 1);
            }
        }
        let limit = self.k.threads[t].stack_limit;
        for r in self.k.notify.clone() {
            let id = self.k.threads[t].id;
            self.call_guest(r, &[kt, id, 0]);
        }
        self.wake();
        if t == self.k.cur {
            self.switch();
        }
        self.system_free(limit);
    }
    /// Retour de fonction : EAX, adresse dépilée, arguments retirés.
    pub fn ret(&mut self, v: u32, nargs: u32) {
        let sp = self.cpu.r[ESP];
        self.cpu.eip = self.r32(sp);
        self.cpu.r[ESP] = sp.wrapping_add(4 + 4 * nargs);
        self.cpu.r[EAX] = v;
    }

    // --- Appels vers la console (interruptions, DPC, rappels) ---
    /// Appelle une routine stdcall de la console et rend EAX ; l'état du fil est gardé.
    pub fn call_guest(&mut self, f: u32, args: &[u32]) -> u32 {
        if f == 0 {
            return 0;
        }
        let save = Context::save(self.cpu);
        let mut sp = self.cpu.r[ESP].wrapping_sub(64) & !15;
        for a in args.iter().rev() {
            sp -= 4;
            self.w32(sp, *a);
        }
        sp -= 4;
        self.w32(sp, RET_NESTED);
        self.cpu.r[ESP] = sp;
        self.cpu.eip = f;
        self.cpu.eflags &= !x86::DF;
        self.k.nested += 1;
        let r = self.run_nested(&|_| false);
        self.k.nested -= 1;
        save.load(self.cpu);
        r
    }
    /// Exécute jusqu'au retour de l'appel imbriqué.
    fn run_nested(&mut self, _stop: &dyn Fn(&Cpu) -> bool) -> u32 {
        let mut guard = 0u32;
        loop {
            if self.cpu.budget <= 0 {
                // L'horloge continue d'avancer pendant une routine longue.
                let spent = (self.cpu.budget0 - self.cpu.budget) as i64 as u64;
                self.cpu.tsc += spent;
                self.cpu.budget = 100_000;
                self.cpu.budget0 = 100_000;
                guard += 1;
                if guard > 20_000 {
                    self.halt("routine d'interruption sans fin".into());
                }
            }
            if self.k.halted.is_some() {
                return 0;
            }
            match self.eng.run(self.cpu) {
                Event::Budget => {}
                Event::Hle(RET_NESTED) => return self.cpu.r[EAX],
                Event::Hle(a) => self.hle(a),
                Event::Fault(v) => {
                    self.fault(v);
                }
            }
        }
    }
    pub fn halt(&mut self, why: String) {
        if self.k.halted.is_none() {
            self.k.debug.push_str(&format!("arrêt : {why}\n"));
            self.k.halted = Some(why);
        }
        self.cpu.budget = 0;
    }

    /// Interruptions en attente, DPC, temporisateurs. `lines` : lignes d'interruption actives.
    pub fn service(&mut self, lines: u32) {
        let irql = self.irql();
        if self.cpu.eflags & x86::IF != 0 && lines != 0 {
            for (&line, &ki) in self.k.irqs.clone().iter() {
                if lines >> line & 1 != 0 && irql < 26u32.saturating_sub(line).max(3) {
                    let (f, ctx) = (self.r32(ki), self.r32(ki + 4));
                    self.set_irql(26 - line.min(23));
                    let n = self.r32(ki + 0x14);
                    self.w32(ki + 0x14, n + 1);
                    self.call_guest(f, &[ki, ctx]);
                    self.set_irql(irql);
                }
            }
        }
        if irql < 2 {
            self.run_dpcs();
        }
    }
    pub fn run_dpcs(&mut self) {
        if self.k.in_dpc {
            return;
        }
        let mut n = 0;
        while let Some(d) = self.k.dpcs.pop_front() {
            let irql = self.irql();
            self.k.in_dpc = true;
            self.set_irql(2);
            let fs = self.fs();
            self.w32(fs + 0x28 + 0x2C, 1);
            let (f, c, a1, a2) = (self.r32(d + 0xC), self.r32(d + 0x10), self.r32(d + 0x14), self.r32(d + 0x18));
            self.w8(d + 2, 0);
            self.call_guest(f, &[d, c, a1, a2]);
            let fs = self.fs();
            self.w32(fs + 0x28 + 0x2C, 0);
            self.set_irql(irql);
            self.k.in_dpc = false;
            n += 1;
            if n > 1000 {
                break;
            }
        }
    }
    /// Met le DPC en file ; faux s'il y était déjà.
    pub fn queue_dpc(&mut self, d: u32, a1: u32, a2: u32) -> bool {
        if self.r8(d + 2) != 0 {
            return false;
        }
        self.w8(d + 2, 1);
        self.w32(d + 0x14, a1);
        self.w32(d + 0x18, a2);
        self.k.dpcs.push_back(d);
        // Servi au prochain passage de l'ordonnanceur.
        self.cpu.budget = self.cpu.budget.min(0);
        true
    }
    /// Temporisateurs et délais échus.
    pub fn tick(&mut self) {
        let now = now100(self.cpu);
        let mut k = 0;
        while k < self.k.timers.len() {
            if self.k.timers[k].due <= now {
                let (a, dpc, period, apc) = {
                    let t = &self.k.timers[k];
                    (t.addr, t.dpc, t.period, t.apc)
                };
                if period > 0 {
                    self.k.timers[k].due = now + period as u64 * 10_000;
                    k += 1;
                } else {
                    self.k.timers.swap_remove(k);
                    self.w8(a + 3, 0);
                }
                self.w32(a + 4, 1);
                if dpc != 0 {
                    let t = now as u32;
                    self.queue_dpc(dpc, t, (now >> 32) as u32);
                }
                if let Some((th, f, c)) = apc {
                    self.k.threads[th].apcs.push_back(Apc { kernel: 0, normal: f, ctx: c, arg1: now as u32, arg2: (now >> 32) as u32 });
                    self.kick_apc(th);
                }
                self.wake();
            } else {
                k += 1;
            }
        }
        for t in 0..self.k.threads.len() {
            let due = self.k.threads[t].state == State::Waiting && self.k.threads[t].wait.as_ref().is_some_and(|w| w.deadline.is_some_and(|d| d <= now));
            if due {
                let empty = self.k.threads[t].wait.as_ref().unwrap().objs.is_empty();
                self.ready(t, if empty { STATUS_SUCCESS } else { STATUS_TIMEOUT });
            }
        }
    }
    /// Prochaine échéance (temporisateur ou délai).
    pub fn next_deadline(&self) -> Option<u64> {
        let a = self.k.timers.iter().map(|t| t.due).min();
        let b = self.k.threads.iter().filter(|t| t.state == State::Waiting).filter_map(|t| t.wait.as_ref().and_then(|w| w.deadline)).min();
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        }
    }
    /// Réveille un fil en attente « alertable » pour ses APC.
    pub fn kick_apc(&mut self, t: usize) {
        let ok = self.k.threads[t].state == State::Waiting && self.k.threads[t].wait.as_ref().is_some_and(|w| w.alertable);
        if ok {
            self.ready(t, STATUS_USER_APC);
            // Le fil exécute ses APC à sa reprise.
            let cur = self.k.cur;
            if t == cur {
                self.deliver_apcs();
            } else {
                let save = Context::save(self.cpu);
                let fs = self.fs();
                let seh = self.r32(fs);
                self.k.threads[cur].ctx = save;
                self.k.threads[cur].seh = seh;
                self.resume(t);
                self.deliver_apcs();
                self.park();
                self.resume(cur);
            }
        }
    }
    /// Prépare le fil courant à exécuter ses APC puis à reprendre où il en est.
    pub fn deliver_apcs(&mut self) {
        let cur = self.k.cur;
        if let Some(a) = self.k.threads[cur].apcs.pop_front() {
            let ctx = Context::save(self.cpu);
            self.k.threads[cur].saved.push(ctx);
            let mut sp = self.cpu.r[ESP].wrapping_sub(32) & !15;
            for v in [a.arg2, a.arg1, a.ctx, RET_APC] {
                sp -= 4;
                self.w32(sp, v);
            }
            self.cpu.r[ESP] = sp;
            self.cpu.eip = a.normal;
        }
    }

    // --- Exceptions ---
    /// Exception du processeur dans le code de la console.
    pub fn fault(&mut self, v: u32) {
        let eip = self.cpu.eip;
        if v == x86::EXC_INT | 0x1F4 {
            // HLT : attend une interruption.
            self.cpu.eip = eip.wrapping_add(1);
            self.cpu.budget = 0;
            return;
        }
        if v == x86::EXC_INT | 0x2D {
            // Service de débogage : EAX = 1 (impression), ECX = ANSI_STRING.
            if self.cpu.r[EAX] == 1 {
                let s = self.cpu.r[ECX];
                let t = self.ansi(s);
                self.k.debug.push_str(&t);
            }
            self.cpu.eip = eip.wrapping_add(2);
            if self.r8(eip.wrapping_add(2)) == 0xCC {
                self.cpu.eip = eip.wrapping_add(3);
            }
            self.cpu.r[EAX] = 0;
            return;
        }
        if v == x86::EXC_INT | 0x20 {
            self.cpu.eip = eip.wrapping_add(2);
            return;
        }
        let (code, params): (u32, Vec<u32>) = match v {
            x86::EXC_PF => (0xC000_0005, vec![(self.cpu.fault_err >> 1) & 1, self.cpu.fault_addr]),
            x86::EXC_GP => (0xC000_0005, vec![0, 0xFFFF_FFFF]),
            x86::EXC_DE => (if self.div_by_zero() { 0xC000_0094 } else { 0xC000_0095 }, vec![]),
            x86::EXC_UD => (0xC000_001D, vec![]),
            x86::EXC_BP => (0x8000_0003, vec![0]),
            x86::EXC_DB => (0x8000_0004, vec![]),
            x86::EXC_OF => (0xC000_0095, vec![]),
            x86::EXC_BR => (0xC000_008C, vec![]),
            x86::EXC_MF => (0xC000_0090, vec![0]),
            x86::EXC_XM => (0xC000_02B4, vec![0]),
            _ => (0xC000_001D, vec![]),
        };
        if self.k.trace {
            eprintln!("exception {code:08x} en {eip:08x} adresse {:08x}", self.cpu.fault_addr);
        }
        if v == x86::EXC_BP {
            // INT3 laisse l'adresse de l'instruction suivante au gestionnaire… le contexte garde celle-ci.
            let seh = self.r32(self.fs());
            if seh == !0 {
                self.cpu.eip = eip.wrapping_add(1);
                return;
            }
        }
        self.raise(code, 0, eip, &params);
    }
    fn div_by_zero(&mut self) -> bool {
        // Diviseur nul : relu dans l'instruction (registre ou mémoire).
        let eip = self.cpu.eip;
        match self.cpu.fetch(eip) {
            Ok(i) if !i.is_mem() => self.cpu.reg(i.rm(), if i.op & 1 == 0 { 1 } else { i.vsize() }) == 0,
            Ok(i) => {
                let ea = self.cpu.ea(&i);
                self.cpu.rd_n(ea, if i.op & 1 == 0 { 1 } else { i.vsize() }).unwrap_or(0) == 0
            }
            _ => true,
        }
    }
    /// Écrit un CONTEXT (forme de la Xbox : drapeaux, zone FXSAVE, entiers, contrôle).
    pub fn write_context(&mut self, a: u32) {
        self.w32(a, 0x0001_0007);
        let c = &*self.cpu;
        let (fcw, fsw, ftw, mx) = (c.fcw, c.fsw_full(), c.fvalid, c.mxcsr);
        self.w16(a + 4, fcw);
        self.w16(a + 6, fsw);
        self.w16(a + 8, ftw);
        self.w32(a + 4 + 24, mx);
        let r = self.cpu.r;
        let f = self.cpu.flags();
        let eip = self.cpu.eip;
        // Entiers : EDI ESI EBX EDX ECX EAX EBP EIP CS EFLAGS ESP SS.
        for (k, v) in [r[EDI], r[ESI], r[EBX], r[EDX], r[ECX], r[EAX], r[EBP], eip, 8, f, r[ESP], 0x10].into_iter().enumerate() {
            self.w32(a + 0x208 + 4 * k as u32, v);
        }
    }
    pub fn read_context(&mut self, a: u32) {
        let v: Vec<u32> = (0..12).map(|k| self.r32(a + 0x208 + 4 * k)).collect();
        let c = &mut *self.cpu;
        c.r[EDI] = v[0];
        c.r[ESI] = v[1];
        c.r[EBX] = v[2];
        c.r[EDX] = v[3];
        c.r[ECX] = v[4];
        c.r[EAX] = v[5];
        c.r[EBP] = v[6];
        c.eip = v[7];
        c.set_flags(v[9]);
        c.r[ESP] = v[10];
    }
    /// Lève une exception logicielle ou matérielle : premier gestionnaire de la chaîne FS:[0].
    pub fn raise(&mut self, code: u32, flags: u32, addr: u32, params: &[u32]) {
        let seh = self.r32(self.fs());
        let mut sp = self.cpu.r[ESP].wrapping_sub(0x400) & !15;
        let ctx = sp;
        self.write_context(ctx);
        sp -= 0x60;
        let rec = sp;
        self.w32(rec, code);
        self.w32(rec + 4, flags);
        self.w32(rec + 8, 0);
        self.w32(rec + 12, addr);
        self.w32(rec + 16, params.len() as u32);
        for (k, p) in params.iter().enumerate() {
            self.w32(rec + 20 + 4 * k as u32, *p);
        }
        self.cpu.r[ESP] = sp;
        self.next_handler(rec, ctx, seh);
    }
    /// Appelle le gestionnaire `reg` (EXCEPTION_REGISTRATION {suivant, routine}).
    fn next_handler(&mut self, rec: u32, ctx: u32, reg: u32) {
        if reg == !0 || reg == 0 || self.cpu.mem.phys(reg).is_none() {
            let (code, addr) = (self.r32(rec), self.r32(rec + 12));
            let p = self.r32(rec + 24);
            self.halt(format!("exception {code:08x} non traitée en {addr:08x} (adresse {p:08x})"));
            return;
        }
        let f = self.r32(reg + 4);
        let mut sp = self.cpu.r[ESP].wrapping_sub(64) & !15;
        // Cadre du répartiteur : retrouvé au retour du gestionnaire.
        for v in [reg, ctx, rec, 0u32, ctx, reg, rec, RET_EXCEPTION] {
            sp -= 4;
            self.w32(sp, v);
        }
        // Le DispatcherContext (4e argument) pointe sur le mot nul du cadre.
        self.w32(sp + 16, sp + 16);
        self.cpu.r[ESP] = sp;
        self.cpu.eip = f;
    }
    /// Retour d'un gestionnaire (convention cdecl : arguments encore en place).
    pub fn handler_returned(&mut self) {
        let sp = self.cpu.r[ESP];
        let (rec, reg, ctx) = (self.r32(sp), self.r32(sp + 4), self.r32(sp + 8));
        match self.cpu.r[EAX] {
            0 => self.read_context(ctx),
            _ => {
                let next = self.r32(reg);
                self.next_handler(rec, ctx, next);
            }
        }
    }
    /// RtlUnwind(cadre, adresse, enregistrement, valeur) : appelle les gestionnaires jusqu'au cadre visé.
    pub fn unwind(&mut self, frame: u32, rec: u32) {
        let mut own = [0u32; 1];
        let rec = if rec != 0 {
            rec
        } else {
            let a = self.cpu.r[ESP].wrapping_sub(0x80) & !15;
            self.w32(a, 0xC000_0027);
            self.w32(a + 4, 0);
            self.w32(a + 8, 0);
            self.w32(a + 12, 0);
            self.w32(a + 16, 0);
            own[0] = a;
            a
        };
        let f = self.r32(rec + 4);
        self.w32(rec + 4, f | 2 | if frame == 0 { 4 } else { 0 });
        let fs = self.fs();
        let mut n = 0;
        loop {
            let reg = self.r32(fs);
            if reg == !0 || reg == frame || self.cpu.mem.phys(reg).is_none() || n > 1000 {
                break;
            }
            n += 1;
            let h = self.r32(reg + 4);
            let next = self.r32(reg);
            let sp = self.cpu.r[ESP];
            // La pile sous le gestionnaire reste libre ; contexte courant fourni.
            self.cpu.r[ESP] = sp.wrapping_sub(0x500);
            let ctx = self.cpu.r[ESP] + 0x100;
            self.write_context(ctx);
            let d = ctx - 16;
            self.call_guest(h, &[rec, reg, ctx, d]);
            self.cpu.r[ESP] = sp;
            self.w32(fs, next);
        }
    }

    /// Appel d'une routine du système.
    pub fn hle(&mut self, a: u32) {
        match a {
            RET_EXCEPTION => return self.handler_returned(),
            RET_THREAD => {
                let s = self.cpu.r[EAX];
                let cur = self.k.cur;
                return self.end_thread(cur, s);
            }
            RET_APC => {
                let cur = self.k.cur;
                if let Some(c) = self.k.threads[cur].saved.pop() {
                    c.load(self.cpu);
                }
                return self.deliver_apcs();
            }
            RET_NESTED => return,
            _ => {}
        }
        let ord = (a - HLE_BASE) / 4;
        self.k.calls += 1;
        let id = self.k.threads[self.k.cur].id;
        let (ra, a0, a1, a2) = (self.r32(self.cpu.r[ESP]), self.arg(0), self.arg(1), self.arg(2));
        let act = self.export(ord);
        if self.k.trace {
            let r = match act {
                Act::Ret(v, _) => format!("{v:x}"),
                Act::Ret64(v, _) => format!("{v:x}"),
                Act::Switched => "…".into(),
            };
            eprintln!("[{id}] {} ({a0:x}, {a1:x}, {a2:x}) depuis {ra:x} = {r}", super::exports::name(ord));
        }
        match act {
            Act::Ret(v, n) => self.ret(v, n),
            Act::Ret64(v, n) => {
                self.ret(v as u32, n);
                self.cpu.r[EDX] = (v >> 32) as u32;
            }
            Act::Switched => {}
        }
        if self.k.nested == 0 {
            if self.k.irql_dirty && self.irql() < 2 && !self.k.dpcs.is_empty() {
                self.run_dpcs();
            }
            self.k.irql_dirty = false;
            self.preempt();
        }
    }
}

/// Décalage (dans les données du noyau) du type d'objet.
pub fn type_offset(k: Kind) -> u32 {
    0x400
        + 0x20
            * match k {
                Kind::Event => 0,
                Kind::Mutant => 1,
                Kind::Semaphore => 2,
                Kind::Timer => 3,
                Kind::Thread => 4,
                Kind::File => 5,
                Kind::Symlink => 6,
                Kind::Directory => 7,
                Kind::IoCompletion => 8,
                Kind::Other => 9,
            }
}
