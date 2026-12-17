//! PowerPC 32 bits (famille 750 : Gekko, Espresso) : état, mémoire (BAT, segments, pages), exceptions, horloges.
//! Rien ici ne connaît la console : la machine donne ses zones de mémoire vive et deux fonctions pour le reste.
//! - `fpu` : virgule flottante exacte en entiers ;
//! - `interp` : interpréteur de référence (essais), dont les routines servent aussi aux instructions rares ;
//! - `recomp` : traducteur ; `engine` : tables des régions, cache par jeu, vérification.
pub mod ahead;
pub mod engine;
pub mod fpu;
pub mod interp;
pub mod recomp;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::ffi::c_void;

pub const MSR_EE: u32 = 0x8000;
pub const MSR_PR: u32 = 0x4000;
pub const MSR_FP: u32 = 0x2000;
pub const MSR_FE: u32 = 0x900;
pub const MSR_IP: u32 = 0x40;
pub const MSR_IR: u32 = 0x20;
pub const MSR_DR: u32 = 0x10;

pub const SPR_DSISR: usize = 18;
pub const SPR_DAR: usize = 19;
pub const SPR_DEC: usize = 22;
pub const SPR_SDR1: usize = 25;
pub const SPR_SRR0: usize = 26;
pub const SPR_SRR1: usize = 27;
pub const SPR_PVR: usize = 287;
pub const SPR_IBAT0: usize = 528;
pub const SPR_DBAT0: usize = 536;
/// BAT supplémentaires (Gekko, Espresso).
pub const SPR_IBAT4: usize = 560;
pub const SPR_DBAT4: usize = 568;
pub const SPR_GQR0: usize = 912;
pub const SPR_HID2: usize = 920;
pub const SPR_WPAR: usize = 921;
pub const SPR_DMAU: usize = 922;
pub const SPR_DMAL: usize = 923;
pub const SPR_HID0: usize = 1008;
/// Espresso : interruptions entre cœurs (bits 0x4_0000 >> cœur), numéro du cœur.
pub const SPR_SCR: usize = 947;
pub const SPR_UPIR: usize = 1007;

pub const HID2_LSQE: u32 = 1 << 31;
pub const HID2_WPE: u32 = 1 << 30;
pub const HID2_PSE: u32 = 1 << 29;
pub const HID2_LCE: u32 = 1 << 28;

/// Ce qui change d'un processeur de la famille à l'autre.
#[derive(Clone, Copy)]
pub struct Config {
    pub pvr: u32,
    /// Paires de simples, GQR, WPAR, cache verrouillé.
    pub paired: bool,
    /// BAT 4 à 7 (Espresso ; Gekko : non).
    pub bats8: bool,
    /// Numéro de ce cœur et nombre de cœurs (Espresso : 3).
    pub core: u32,
    pub cores: u32,
    /// Cycles du processeur par pas de la base de temps.
    pub tb_div: u64,
    /// Cycles comptés par instruction.
    pub cpi: u32,
    /// Passer le temps jusqu'au prochain événement quand les fils ne font que se céder la main.
    pub yield_idle: bool,
    /// Registres spéciaux propres au modèle, tenus par la machine (lecture ou écriture rapportée à `Bus::spr`).
    pub extra_sprs: &'static [u16],
    /// Noyau simulé : le code d'opération primaire 1 appelle la machine (`Bus::hle`), une exception arrête le cœur.
    pub hle: bool,
}

impl Config {
    pub const GEKKO: Config = Config { pvr: 0x0008_3214, paired: true, bats8: false, core: 0, cores: 1, tb_div: 12, cpi: 1, yield_idle: true, extra_sprs: &[], hle: false };
    /// Espresso (Wii U) : trois cœurs, BAT 4 à 7, copies des registres spéciaux pour le mode utilisateur (896 à 907).
    pub const ESPRESSO: Config = Config { pvr: 0x7001_0201, paired: true, bats8: true, core: 0, cores: 3, tb_div: 20, cpi: 1, yield_idle: false, extra_sprs: &[SPR_SCR as u16], hle: false };
}

/// Zone de mémoire vive (ou de cache verrouillé) vue du processeur, gros-boutiste ; `ptr` reste valable.
#[derive(Clone, Copy)]
pub struct Area {
    pub pa: u32,
    pub len: u32,
    pub ptr: *mut u8,
}

/// Ce qui n'est pas de la mémoire vive.
#[derive(Clone, Copy)]
pub struct Bus {
    pub ctx: *mut c_void,
    pub read: unsafe fn(*mut c_void, u32, u32) -> u64,
    pub write: unsafe fn(*mut c_void, u32, u32, u64),
    /// 32 octets de la file d'écriture (WPAR).
    pub gather: unsafe fn(*mut c_void, u32, *const u8, u32),
    /// (registre, valeur, écriture) → valeur.
    pub spr: unsafe fn(*mut c_void, u32, u32, u32) -> u32,
    /// Appel de la machine (`Config::hle`) : l'instruction. Les registres sont à jour ; `npc` : suite (LR par défaut).
    pub hle: unsafe fn(*mut c_void, u32),
}

unsafe fn no_read(_: *mut c_void, _: u32, _: u32) -> u64 {
    0
}
unsafe fn no_write(_: *mut c_void, _: u32, _: u32, _: u64) {}
unsafe fn no_gather(_: *mut c_void, _: u32, _: *const u8, _: u32) {}
unsafe fn no_spr(_: *mut c_void, _: u32, v: u32, _: u32) -> u32 {
    v
}
unsafe fn no_hle(_: *mut c_void, _: u32) {}
impl Default for Bus {
    fn default() -> Bus {
        Bus { ctx: std::ptr::null_mut(), read: no_read, write: no_write, gather: no_gather, spr: no_spr, hle: no_hle }
    }
}

/// Registres comparés par la vérification.
#[repr(C)]
#[derive(Clone)]
pub struct Regs {
    /// Paires : [ps0, ps1], en double précision.
    pub f: [[u64; 2]; 32],
    /// Champs CR : GT ⇔ c ≥ 2 (signé) ; EQ ⇔ bits 1 à 32 nuls ; LT ⇔ bit 62 ; SO ⇔ bit 0.
    pub cr: [u64; 8],
    pub r: [u32; 32],
    pub pc: u32,
    pub lr: u32,
    pub ctr: u32,
    pub ca: u32,
    pub ov: u32,
    pub so: u32,
    /// Reste de XER (compte d'octets des instructions de chaîne, bits réservés).
    pub xer: u32,
    pub fpscr: u32,
    /// Classe du dernier résultat à reporter dans FPRF : 0 rien, 1 double, 2 simple.
    pub fprf_kind: u32,
    /// Champ CR d'une comparaison plus récente que `fprf_val` (u64::MAX : aucune).
    pub fcc: u64,
    pub fprf_val: u64,
    pub msr: u32,
    pub reserve: u32,
    pub reserve_addr: u32,
}

/// Première différence entre deux états ; `fi` : drapeaux UX, XX, FR et FI comparés aussi.
pub fn diff(a: &Regs, b: &Regs, fi: bool) -> Option<String> {
    let (mut a, mut b) = (a.clone(), b.clone());
    sync_fprf(&mut a);
    sync_fprf(&mut b);
    for i in 0..32 {
        if a.r[i] != b.r[i] {
            return Some(format!("r{i} {:08x} au lieu de {:08x}", a.r[i], b.r[i]));
        }
        for k in 0..2 {
            if a.f[i][k] != b.f[i][k] {
                return Some(format!("f{i}.{k} {:016x} au lieu de {:016x}", a.f[i][k], b.f[i][k]));
            }
        }
    }
    for i in 0..8 {
        let (x, y) = (cr_bits(a.cr[i]), cr_bits(b.cr[i]));
        if x != y {
            return Some(format!("cr{i} {x:x} au lieu de {y:x}"));
        }
    }
    let m = if fi { !0 } else { !LAZY };
    // FX suit les drapeaux non tenus hors du mode exact.
    // FEX aussi, si XE ou UE viennent d'être permis après un calcul du mode normal.
    let lazy = fpu::FX | if b.fpscr & (fpu::XE | fpu::UE) != 0 { fpu::FEX } else { 0 };
    let fp = |r: &Regs| r.fpscr & m & if fi { !0 } else { !lazy };
    for (n, x, y) in [("pc", a.pc, b.pc), ("lr", a.lr, b.lr), ("ctr", a.ctr, b.ctr), ("ca", a.ca, b.ca), ("ov", a.ov, b.ov), ("so", a.so, b.so), ("xer", a.xer, b.xer), ("fpscr", fp(&a), fp(&b)), ("msr", a.msr, b.msr), ("reserve", a.reserve, b.reserve)] {
        if x != y {
            return Some(format!("{n} {x:08x} au lieu de {y:08x}"));
        }
    }
    None
}
/// Bits de FPSCR que le code traduit ne tient pas à jour pour un résultat fini en mode normal.
pub const LAZY: u32 = fpu::UX | fpu::XX | fpu::FR | fpu::FI;

pub fn sync_fprf(s: &mut Regs) {
    if s.fprf_kind != 0 {
        fpu::set_fprf(&mut s.fpscr, s.fprf_val, s.fprf_kind == 2);
        s.fprf_kind = 0;
    }
    if s.fcc != u64::MAX {
        s.fpscr = s.fpscr & !0xF000 | cr_bits(s.fcc) << 12;
        s.fcc = u64::MAX;
    }
}

pub fn cr_bits(c: u64) -> u32 {
    (c >> 62 & 1) as u32 * 8 | (c as i64 >= 2) as u32 * 4 | (c & 0x1_FFFF_FFFE == 0) as u32 * 2 | (c & 1) as u32
}
pub fn cr_make(v: u32) -> u64 {
    (v & 1) as u64 | if v & 2 == 0 { 2 } else { 0 } | 1 << 40 | if v & 8 != 0 { 1 << 62 } else { 0 } | if v & 4 == 0 { 1 << 63 } else { 0 }
}

pub const PAGE: u32 = 17;
pub const PAGES: usize = 1 << (32 - PAGE);
/// Mots de 4 octets par page de 128 Ko.
pub const PAGE_WORDS: usize = 1 << (PAGE - 2);
pub type CodePage = [usize; PAGE_WORDS];

/// Table des régions traduites d'un mode.
pub struct CodeTable {
    pub l1: Vec<*mut usize>,
}

#[derive(Clone, Copy)]
pub struct RegionRef {
    pub mode: u8,
    pub pc: u32,
}

/// Régions vivantes, et lignes de 32 octets qu'elles couvrent.
pub struct CodeMap {
    pub tables: Vec<Option<CodeTable>>,
    zero: Box<CodePage>,
    pages: Vec<Box<CodePage>>,
    bits: Vec<u64>,
    lines: HashMap<u32, Vec<RegionRef>>,
    pub invalidated: u64,
}

const LINE_BITS: u32 = 20;

impl CodeMap {
    fn new() -> CodeMap {
        let zero: Box<CodePage> = vec![0usize; PAGE_WORDS].into_boxed_slice().try_into().unwrap();
        CodeMap { tables: (0..recomp::MODES).map(|_| None).collect(), zero, pages: Vec::new(), bits: vec![0; 1 << (LINE_BITS - 6)], lines: HashMap::new(), invalidated: 0 }
    }
    pub fn table(&mut self, mode: usize) -> *const *mut usize {
        let z = self.zero.as_mut_ptr();
        self.tables[mode].get_or_insert_with(|| CodeTable { l1: vec![z; PAGES] }).l1.as_ptr()
    }
    pub fn get(&mut self, mode: usize, pc: u32) -> usize {
        let t = self.table(mode);
        // SAFETY : index bornés par construction.
        unsafe { *(*t.add((pc >> PAGE) as usize)).add((pc >> 2) as usize & (PAGE_WORDS - 1)) }
    }
    fn slot(&mut self, mode: usize, pc: u32) -> *mut usize {
        self.table(mode);
        let z = self.zero.as_mut_ptr();
        let l1 = &mut self.tables[mode].as_mut().unwrap().l1;
        let i = (pc >> PAGE) as usize;
        if l1[i] == z {
            let mut p: Box<CodePage> = vec![0usize; PAGE_WORDS].into_boxed_slice().try_into().unwrap();
            l1[i] = p.as_mut_ptr();
            self.pages.push(p);
        }
        unsafe { l1[i].add((pc >> 2) as usize & (PAGE_WORDS - 1)) }
    }
    /// `lines` : lignes de 32 octets couvertes par la région.
    pub fn set(&mut self, mode: usize, pc: u32, f: usize, lines: &[u32]) {
        unsafe { *self.slot(mode, pc) = f };
        for &l in lines {
            let b = l & ((1 << LINE_BITS) - 1);
            self.bits[(b >> 6) as usize] |= 1 << (b & 63);
            self.lines.entry(l).or_default().push(RegionRef { mode: mode as u8, pc });
        }
    }
    /// Ligne de 32 octets modifiée (icbi).
    pub fn invalidate_line(&mut self, ea: u32) {
        let l = ea >> 5;
        let b = l & ((1 << LINE_BITS) - 1);
        if self.bits[(b >> 6) as usize] >> (b & 63) & 1 == 0 {
            return;
        }
        if let Some(v) = self.lines.remove(&l) {
            for r in v {
                unsafe { *self.slot(r.mode as usize, r.pc) = 0 };
                self.invalidated += 1;
            }
        }
    }
    pub fn clear(&mut self) {
        let lines = std::mem::take(&mut self.lines);
        for r in lines.into_values().flatten() {
            unsafe { *self.slot(r.mode as usize, r.pc) = 0 };
        }
        self.bits.fill(0);
    }
}

/// Écriture (ou lecture d'un registre matériel) notée en mode vérification.
#[derive(Clone, Copy)]
pub enum Log {
    /// Mémoire vive : pointeur, octets, ancienne valeur.
    Ram(*mut u8, u32, u64),
    /// Matériel : adresse, octets, valeur lue.
    IoRead(u32, u32, u64),
    IoWrite(u32, u32, u64),
    Gather(u32, u64),
    /// Valeur lue d'un registre spécial tenu par la machine ou par l'horloge.
    Spr(u32, u32),
}

#[repr(C)]
pub struct Cpu {
    pub s: Regs,
    /// Cycles restant dans la tranche.
    pub left: i32,
    /// Raison de rendre la main au répartiteur (0 : aucune).
    pub event: u32,
    /// Page de 128 Ko → adresse de l'hôte moins adresse effective (0 : chemin lent).
    pub dtab: *const usize,
    /// Pages → tables des régions du mode courant.
    pub ctab: *const *mut usize,
    pub helpers: [usize; 24],
    pub tmp: [u64; 4],
    /// Adresse de `sprs` (registres spéciaux sans effet, lus et écrits directement).
    pub sprs_ptr: *mut u32,
    pub gqr: [u32; 8],
    /// Page physique de la file d'écriture (WPAR) si elle est permise ; u32::MAX sinon.
    pub gather_ea: u32,
    /// Adresse virtuelle vue pour la file (remise à zéro à tout changement de traduction).
    pub gather_va: u32,
    pub gather_n: u32,
    pub gather_buf: [u8; 64],
    pub sprs: Vec<u32>,
    pub sr: [u32; 16],
    pub npc: u32,
    pub cfg: Config,
    pub bus: Bus,
    pub areas: Vec<Area>,
    pub code: CodeMap,
    dtabs: [Vec<usize>; 2],
    tlb: Vec<Tlb>,
    /// Temps (cycles) à la fin de la tranche.
    pub end: u64,
    pub(crate) tb_off: u64,
    dec_base: u64,
    dec_set: u64,
    /// Décrémenteur passé sous zéro et pas encore servi.
    pub dec_pending: bool,
    /// Ligne d'interruption externe.
    pub ext: bool,
    /// Interruption venue d'un autre cœur (Espresso).
    pub ici: bool,
    /// Exception levée en mode `hle` : (vecteur, adresse, SRR1).
    pub fault: Option<(u32, u32, u32)>,
    /// La machine veut reprendre la main (événement plus proche que prévu).
    pub stop: bool,
    /// Traductions par pages possibles : le code traduit surveille les fautes d'accès.
    pub faults: bool,
    /// Le mode (MSR, FPSCR, HID2) a peut-être changé.
    pub exact: bool,
    pub log: Option<Vec<Log>>,
    pub replay: Option<std::collections::VecDeque<Log>>,
    pub replay_bad: Option<String>,
    pub bad: Vec<(u32, u32)>,
    pub unknown: Vec<(u32, u32)>,
    /// Instructions passées par l'interpréteur depuis le code traduit (statistique).
    pub slow_ops: u64,
    /// Contextes repris par rfi depuis le dernier événement, et reprises consécutives déjà vues.
    yields: [u64; 16],
    yield_at: usize,
    yield_n: u32,
    pub yields_skipped: u64,
    /// Essais (PPC_SLOW) : instructions passées par l'interpréteur.
    pub slow_map: Option<HashMap<u32, u64>>,
}

#[derive(Clone, Copy, Default)]
struct Tlb {
    ea: u32,
    pa: u32,
    ok: bool,
    write: bool,
}

/// Raisons de sortie.
pub const EV_EXC: u32 = 1;
pub const EV_MODE: u32 = 2;

impl Cpu {
    pub fn new(cfg: Config, areas: Vec<Area>, bus: Bus) -> Cpu {
        let mut sprs = vec![0u32; 1024];
        sprs[SPR_PVR] = cfg.pvr;
        sprs[SPR_HID0] = 0;
        let mut code = CodeMap::new();
        let ctab = code.table(0);
        let mut c = Cpu {
            s: Regs { f: [[0; 2]; 32], cr: [cr_make(0); 8], r: [0; 32], pc: 0xFFF0_0100, lr: 0, ctr: 0, ca: 0, ov: 0, so: 0, xer: 0, fpscr: 0, fprf_kind: 0, fcc: u64::MAX, fprf_val: 0, msr: MSR_IP, reserve: 0, reserve_addr: 0 },
            left: 0,
            event: 0,
            dtab: std::ptr::null(),
            ctab,
            helpers: [0; 24],
            tmp: [0; 4],
            sprs_ptr: sprs.as_mut_ptr(),
            gqr: [0; 8],
            gather_ea: u32::MAX,
            gather_va: u32::MAX,
            gather_n: 0,
            gather_buf: [0; 64],
            sprs,
            sr: [0; 16],
            npc: 0,
            cfg,
            bus,
            areas,
            code,
            dtabs: [vec![0; PAGES], vec![0; PAGES]],
            tlb: vec![Tlb::default(); 256],
            end: 0,
            tb_off: 0,
            dec_base: 0,
            dec_set: 0xFFFF_FFFF,
            dec_pending: false,
            ext: false,
            ici: false,
            fault: None,
            stop: false,
            faults: false,
            exact: false,
            log: None,
            replay: None,
            replay_bad: None,
            bad: Vec::new(),
            unknown: Vec::new(),
            slow_ops: 0,
            yields: [0; 16],
            yield_at: 0,
            yield_n: 0,
            yields_skipped: 0,
            slow_map: std::env::var("PPC_SLOW").is_ok().then(HashMap::new),
        };
        c.rebuild(true);
        c
    }

    /// Temps écoulé, en cycles.
    pub fn now(&self) -> u64 {
        self.end.wrapping_sub(self.left as i64 as u64)
    }
    /// Fin de tranche tout de suite (une interruption vient peut-être de se lever).
    pub fn yield_now(&mut self) {
        self.end = self.now();
        self.left = 0;
    }

    // --- Horloges ---

    pub fn tb(&self) -> u64 {
        (self.now() / self.cfg.tb_div).wrapping_add(self.tb_off)
    }
    pub fn set_tb(&mut self, hi: Option<u32>, lo: Option<u32>) {
        let t = self.tb();
        let n = (hi.unwrap_or((t >> 32) as u32) as u64) << 32 | lo.unwrap_or(t as u32) as u64;
        self.tb_off = self.tb_off.wrapping_add(n.wrapping_sub(t));
    }
    pub fn dec(&self) -> u32 {
        (self.dec_set as u32).wrapping_sub((self.now() / self.cfg.tb_div - self.dec_base) as u32)
    }
    pub fn set_dec(&mut self, v: u32) {
        if self.dec() as i32 >= 0 && (v as i32) < 0 {
            self.dec_pending = true;
        }
        self.dec_set = v as u64;
        self.dec_base = self.now() / self.cfg.tb_div;
        if self.replay.is_none() {
            self.yield_now();
        }
    }
    /// Instant où le décrémenteur passera sous zéro.
    pub fn dec_deadline(&self) -> u64 {
        let d = self.dec();
        if (d as i32) < 0 {
            u64::MAX
        } else {
            (self.now() / self.cfg.tb_div + d as u64 + 1) * self.cfg.tb_div
        }
    }

    // --- Traduction d'adresses ---

    /// Mémoire vive : pointeur de l'hôte.
    pub fn phys(&self, pa: u32) -> Option<*mut u8> {
        for a in &self.areas {
            if pa.wrapping_sub(a.pa) < a.len {
                return Some(unsafe { a.ptr.add((pa - a.pa) as usize) });
            }
        }
        None
    }

    fn bat(&self, ea: u32, fetch: bool, write: bool) -> Option<Result<u32, ()>> {
        let n = if self.cfg.bats8 { 8 } else { 4 };
        let pr = self.s.msr & MSR_PR != 0;
        for i in 0..n {
            let base = match (fetch, i < 4) {
                (true, true) => SPR_IBAT0 + 2 * i,
                (true, false) => SPR_IBAT4 + 2 * (i - 4),
                (false, true) => SPR_DBAT0 + 2 * i,
                (false, false) => SPR_DBAT4 + 2 * (i - 4),
            };
            let (u, l) = (self.sprs[base], self.sprs[base + 1]);
            if u & if pr { 1 } else { 2 } == 0 {
                continue;
            }
            let mask = !((u >> 2 & 0x7FF) << 17 | 0x1_FFFF);
            if ea & mask == u & mask & 0xFFFE_0000 {
                let pp = l & 3;
                if pp == 0 || (write && pp != 2) {
                    return Some(Err(()));
                }
                return Some(Ok(l & mask & 0xFFFE_0000 | ea & !mask));
            }
        }
        None
    }

    /// Adresse effective → physique. Err : bits de DSISR/SRR1.
    pub fn translate(&mut self, ea: u32, fetch: bool, write: bool) -> Result<u32, u32> {
        if self.s.msr & if fetch { MSR_IR } else { MSR_DR } == 0 {
            return Ok(ea);
        }
        match self.bat(ea, fetch, write) {
            Some(Ok(p)) => return Ok(p),
            Some(Err(())) => return Err(0x0800_0000),
            None => {}
        }
        if self.sprs[SPR_SDR1] == 0 {
            // Aucune table de pages installée.
            return Err(0x4000_0000);
        }
        let t = self.tlb[(ea >> 12 & 255) as usize];
        if t.ok && t.ea == ea >> 12 && (!write || t.write) && !fetch {
            return Ok(t.pa | ea & 0xFFF);
        }
        self.walk(ea, fetch, write)
    }

    fn walk(&mut self, ea: u32, fetch: bool, write: bool) -> Result<u32, u32> {
        let sr = self.sr[(ea >> 28) as usize];
        if sr & 0x8000_0000 != 0 || (fetch && sr & 0x1000_0000 != 0) {
            return Err(if fetch { 0x1000_0000 } else { 0x0800_0000 });
        }
        let vsid = sr & 0xFF_FFFF;
        let key = if self.s.msr & MSR_PR != 0 { sr >> 29 & 1 } else { sr >> 30 & 1 };
        let pi = ea >> 12 & 0xFFFF;
        let h1 = (vsid & 0x7_FFFF) ^ pi;
        let sdr1 = self.sprs[SPR_SDR1];
        for (k, h) in [h1, !h1 & 0x7_FFFF].into_iter().enumerate() {
            let group = sdr1 & 0xFE00_0000 | (sdr1 & 0x01FF_0000 | (h >> 10 & (sdr1 & 0x1FF)) << 16) | (h & 0x3FF) << 6;
            let want = 0x8000_0000 | vsid << 7 | (k as u32) << 6 | pi >> 10;
            for i in 0..8 {
                let Some(p) = self.phys(group + 8 * i) else { continue };
                let rd = |o: usize| unsafe { u32::from_be(std::ptr::read_unaligned(p.add(o) as *const u32)) };
                if rd(0) != want {
                    continue;
                }
                let lo = rd(4);
                let pp = lo & 3;
                let (r, w) = match (key, pp) {
                    (0, 3) => (true, false),
                    (0, _) => (true, true),
                    (_, 0) => (false, false),
                    (_, 2) => (true, true),
                    _ => (true, false),
                };
                if !r || (write && !w) {
                    return Err(0x0800_0000);
                }
                let n = lo | 0x100 | if write { 0x80 } else { 0 };
                if n != lo && self.replay.is_none() {
                    unsafe { std::ptr::write_unaligned(p.add(4) as *mut u32, n.to_be()) };
                }
                let pa = lo & 0xFFFF_F000;
                if !fetch {
                    self.tlb[(ea >> 12 & 255) as usize] = Tlb { ea: ea >> 12, pa, ok: true, write };
                }
                return Ok(pa | ea & 0xFFF);
            }
        }
        Err(0x4000_0000)
    }

    /// Tables des pages refaites (BAT, MSR ou segments changés) ; `code` : les régions sont oubliées.
    pub fn rebuild(&mut self, code: bool) {
        let save = self.s.msr;
        for dr in 0..2 {
            let mut t = std::mem::take(&mut self.dtabs[dr]);
            t.fill(0);
            for (i, e) in t.iter_mut().enumerate() {
                let ea = (i as u32) << PAGE;
                let pa = if dr == 0 {
                    ea
                } else {
                    match self.bat(ea, false, true) {
                        Some(Ok(p)) => p,
                        _ => continue,
                    }
                };
                for a in &self.areas {
                    let o = pa.wrapping_sub(a.pa);
                    if o < a.len && a.len - o >= 1 << PAGE {
                        *e = (a.ptr as usize).wrapping_add(o as usize).wrapping_sub(ea as usize);
                    }
                }
            }
            self.dtabs[dr] = t;
        }
        self.s.msr = save;
        self.tlb.fill(Tlb::default());
        if self.sprs[SPR_SDR1] != 0 {
            self.faults = true;
        }
        if code {
            self.code.clear();
        }
        self.event |= EV_MODE;
        self.mode_changed();
    }

    /// MSR, FPSCR ou HID2 changés : tables du nouveau mode.
    pub fn mode_changed(&mut self) {
        self.dtab = self.dtabs[(self.s.msr & MSR_DR != 0) as usize].as_ptr();
        let m = recomp::mode_index(self);
        self.ctab = self.code.table(m);
        self.gather_va = u32::MAX;
        self.gather_ea = if self.cfg.paired && self.sprs[SPR_HID2] & HID2_WPE != 0 { self.sprs[SPR_WPAR] & !31 } else { u32::MAX };
    }

    // --- Accès à la mémoire ---

    #[inline]
    fn fast(&self, ea: u32) -> Option<*mut u8> {
        let e = unsafe { *self.dtab.add((ea >> PAGE) as usize) };
        if e == 0 {
            None
        } else {
            Some(e.wrapping_add(ea as usize) as *mut u8)
        }
    }

    fn dsi(&mut self, ea: u32, bits: u32, write: bool) {
        self.sprs[SPR_DAR] = ea;
        self.sprs[SPR_DSISR] = bits | if write { 0x0200_0000 } else { 0 };
        if self.bad.len() < 100 {
            if std::env::var("PPC_BAD").is_ok() {
                let mut sp = self.s.r[1];
                let mut chain = String::new();
                for _ in 0..10 {
                    let Some(p) = self.phys(sp & 0x01FF_FFFC) else { break };
                    let (next, lr) = unsafe { (rd_be(p, 4) as u32, rd_be(p.add(4), 4)) };
                    chain += &format!(" {lr:08x}");
                    sp = next;
                }
                if let (Ok(f), true) = (std::env::var("PPC_BAD_DUMP"), ea < 0x100) {
                    let a = self.areas[0];
                    let _ = std::fs::write(f, unsafe { std::slice::from_raw_parts(a.ptr, a.len as usize) });
                    eprintln!("regs {:x?}", self.s.r);
                    std::process::exit(3);
                }
                eprintln!("accès invalide {ea:08x} en {:08x} lr {:08x} à {} M, r1{chain}", self.s.pc, self.s.lr, self.now() / 1_000_000);
            }
            self.bad.push((self.s.pc, ea));
        }
        self.exception(0x300, self.s.pc, 0);
    }

    /// Lecture de `n` octets (1, 2, 4, 8), gros-boutiste. Err : exception levée.
    pub fn load(&mut self, ea: u32, n: u32) -> Result<u64, ()> {
        let p = match self.fast(ea) {
            Some(p) => p,
            None => {
                if n > 1 && ea & 0xFFF > 0x1000 - n && self.s.msr & MSR_DR != 0 {
                    // À cheval sur deux pages.
                    let mut v = 0;
                    for i in 0..n {
                        v = v << 8 | self.load(ea.wrapping_add(i), 1)?;
                    }
                    return Ok(v);
                }
                let pa = match self.translate(ea, false, false) {
                    Ok(p) => p,
                    Err(b) => {
                        self.dsi(ea, b, false);
                        return Err(());
                    }
                };
                match self.phys(pa) {
                    Some(p) => p,
                    None => return Ok(self.io_read(pa, n)),
                }
            }
        };
        Ok(unsafe { rd_be(p, n) })
    }

    fn io_read(&mut self, pa: u32, n: u32) -> u64 {
        if let Some(q) = &mut self.replay {
            return match q.pop_front() {
                Some(Log::IoRead(a, k, v)) if a == pa && k == n => v,
                _ => {
                    self.replay_bad = Some(format!("lecture {pa:08x} non attendue"));
                    0
                }
            };
        }
        let v = unsafe { (self.bus.read)(self.bus.ctx, pa, n) };
        if let Some(l) = &mut self.log {
            l.push(Log::IoRead(pa, n, v));
        }
        v
    }

    pub fn store(&mut self, ea: u32, n: u32, v: u64) -> Result<(), ()> {
        let p = match self.fast(ea) {
            Some(p) => p,
            None => {
                // File d'écriture (commandes de dessin) : adresse déjà traduite.
                if ea & !31 == self.gather_va && self.replay.is_none() && self.log.is_none() {
                    self.gather(n, v);
                    return Ok(());
                }
                let pa = match self.translate(ea, false, true) {
                    Ok(p) => p,
                    Err(b) => {
                        self.dsi(ea, b, true);
                        return Err(());
                    }
                };
                if pa & !31 == self.gather_ea {
                    self.gather_va = ea & !31;
                    self.gather(n, v);
                    return Ok(());
                }
                if n > 1 && ea & 0xFFF > 0x1000 - n && self.s.msr & MSR_DR != 0 {
                    for i in 0..n {
                        self.store(ea.wrapping_add(i), 1, v >> (8 * (n - 1 - i)) & 0xFF)?;
                    }
                    return Ok(());
                }
                match self.phys(pa) {
                    Some(p) => p,
                    None => {
                        self.io_write(pa, n, v);
                        return Ok(());
                    }
                }
            }
        };
        if let Some(l) = &mut self.log {
            l.push(Log::Ram(p, n, unsafe { rd_be(p, n) }));
        }
        unsafe { wr_be(p, n, v) };
        Ok(())
    }

    fn io_write(&mut self, pa: u32, n: u32, v: u64) {
        if let Some(q) = &mut self.replay {
            match q.pop_front() {
                Some(Log::IoWrite(a, k, w)) if a == pa && k == n && w == v => {}
                _ => self.replay_bad = Some(format!("écriture {pa:08x} = {v:x} non attendue")),
            }
            return;
        }
        self.activity();
        if let Some(l) = &mut self.log {
            l.push(Log::IoWrite(pa, n, v));
        }
        unsafe { (self.bus.write)(self.bus.ctx, pa, n, v) };
    }

    /// File d'écriture : envoyée par paquets de 32 octets.
    pub fn gather(&mut self, n: u32, v: u64) {
        if let Some(q) = &mut self.replay {
            match q.pop_front() {
                Some(Log::Gather(k, w)) if k == n && w == v => {}
                _ => self.replay_bad = Some(format!("file d'écriture : {v:x} non attendu")),
            }
            return;
        }
        if let Some(l) = &mut self.log {
            l.push(Log::Gather(n, v));
        }
        self.yield_n = 0;
        let g = self.gather_n as usize;
        unsafe { wr_be(self.gather_buf.as_mut_ptr().add(g), n, v) };
        self.gather_n += n;
        if self.gather_n >= 32 {
            self.gather_flush();
        }
    }
    pub fn gather_flush(&mut self) {
        let a = self.gather_ea;
        while self.gather_n >= 32 {
            let mut b = [0u8; 32];
            b.copy_from_slice(&self.gather_buf[..32]);
            unsafe { (self.bus.gather)(self.bus.ctx, a, b.as_ptr(), 32) };
            self.gather_n -= 32;
            let n = self.gather_n as usize;
            self.gather_buf.copy_within(32..32 + n, 0);
        }
    }

    pub fn fetch(&mut self, ea: u32) -> Result<u32, u32> {
        let pa = self.translate(ea, true, false)?;
        match self.phys(pa) {
            Some(p) => Ok(unsafe { rd_be(p, 4) as u32 }),
            None => Err(0x4000_0000),
        }
    }

    // --- Exceptions ---

    /// Entre dans une exception ; `srr0` : adresse de retour ; `bits` : ajoutés à SRR1.
    pub fn exception(&mut self, vector: u32, srr0: u32, bits: u32) {
        if self.cfg.hle {
            if self.fault.is_none() && (self.faults || vector != 0x300) {
                self.fault = Some((vector, srr0, bits));
                self.stop = true;
                self.yield_now();
            }
            self.event |= EV_EXC;
            return;
        }
        self.sprs[SPR_SRR0] = srr0;
        self.sprs[SPR_SRR1] = self.s.msr & 0x87C0_FFFF | bits;
        let m = self.s.msr;
        self.s.msr = m & (0x1_0000 | 0x1000 | MSR_IP) | m >> 16 & 1;
        self.npc = vector | if m & MSR_IP != 0 { 0xFFF0_0000 } else { 0 };
        self.s.pc = self.npc;
        self.event |= EV_EXC;
        self.mode_changed();
    }

    /// Numéro canonique d'un registre spécial (Espresso : copies pour le mode utilisateur).
    #[inline]
    pub fn spr_alias(&self, s: usize) -> usize {
        if self.cfg.cores > 1 && (896..=907).contains(&s) {
            s + 16
        } else {
            s
        }
    }

    /// Quelque chose a pu changer pour les fils qui attendent.
    fn activity(&mut self) {
        self.yields = [0; 16];
        self.yield_n = 0;
    }
    /// Reprise d'un fil (rfi). Vrai : les seize dernières reprises ont toutes été vues avec les mêmes registres depuis
    /// le dernier événement ; aucun fil n'avance.
    pub fn yielded(&mut self) -> bool {
        let mut h = self.sprs[SPR_SRR0] as u64 ^ 0x9E37_79B9_7F4A_7C15;
        for p in self.s.r.chunks_exact(2) {
            h = (h ^ (p[0] as u64) << 32 ^ p[1] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 29;
        }
        if self.yields.contains(&h) {
            self.yield_n += 1;
        } else {
            self.yields[self.yield_at] = h;
            self.yield_at = (self.yield_at + 1) & 15;
            self.yield_n = 0;
        }
        if self.yield_n >= 16 {
            self.yields_skipped += 1;
            return true;
        }
        false
    }

    /// Interruption à servir avant l'instruction courante.
    pub fn interrupts(&mut self) {
        if self.s.msr & MSR_EE == 0 {
            return;
        }
        if self.ext || self.ici || self.dec_pending {
            self.activity();
        }
        if self.ext {
            self.exception(0x500, self.s.pc, 0);
        } else if self.ici {
            self.ici = false;
            self.exception(0x1700, self.s.pc, 0);
        } else if self.dec_pending {
            self.dec_pending = false;
            self.exception(0x900, self.s.pc, 0);
        }
    }
}

/// # Safety
/// `p` couvre `n` octets.
#[inline]
pub unsafe fn rd_be(p: *const u8, n: u32) -> u64 {
    match n {
        1 => *p as u64,
        2 => u16::from_be(std::ptr::read_unaligned(p as *const u16)) as u64,
        4 => u32::from_be(std::ptr::read_unaligned(p as *const u32)) as u64,
        _ => u64::from_be(std::ptr::read_unaligned(p as *const u64)),
    }
}
/// # Safety
/// `p` couvre `n` octets.
#[inline]
pub unsafe fn wr_be(p: *mut u8, n: u32, v: u64) {
    match n {
        1 => *p = v as u8,
        2 => std::ptr::write_unaligned(p as *mut u16, (v as u16).to_be()),
        4 => std::ptr::write_unaligned(p as *mut u32, (v as u32).to_be()),
        _ => std::ptr::write_unaligned(p as *mut u64, v.to_be()),
    }
}
