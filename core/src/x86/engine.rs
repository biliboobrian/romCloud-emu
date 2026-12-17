//! Exécution du code traduit : régions par adresse et variante, table d'enchaînement, code réécrit, cache
//! par jeu (régions retrouvées par le contenu de leur code), vérification contre l'interpréteur.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::interp;
use super::mem::Log;
use super::recomp::{self, Mode};
use super::*;
use crate::jit::ahead::{Ahead, Live};
use crate::jit::kept::Kept;
use crate::jit::{hash_fast, BlockFn, Jit};

/// Pourquoi `run` rend la main.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Tranche finie.
    Budget,
    /// Adresse de la zone des routines du système.
    Hle(u32),
    /// Exception du processeur (numéro), `eip` sur l'instruction.
    Fault(u32),
}

/// Empreinte du contenu d'étendues de code.
pub fn hash_of(ranges: &[(u32, u32)], byte: impl Fn(u32) -> Option<u8>) -> Option<u64> {
    let mut data = Vec::new();
    for &(s, l) in ranges {
        data.extend_from_slice(&l.to_le_bytes());
        for k in 0..l {
            data.push(byte(s.wrapping_add(k))?);
        }
    }
    Some(hash_fast(&data))
}
/// Empreinte des blocs de `ranges` qui sont dans `sites`.
pub fn sites_of(ranges: &[(u32, u32)], sites: &HashSet<u32>) -> u32 {
    let mut h = 0u32;
    for &(s, l) in ranges {
        for b in s >> 8..=s.wrapping_add(l.max(1) - 1) >> 8 {
            if sites.contains(&b) {
                h = (h ^ b).wrapping_mul(0x0100_0193);
            }
        }
    }
    h
}

struct Region {
    eip: u32,
    key: u32,
    func: usize,
    /// Étendues physiques (page, lignes).
    pages: Vec<(u32, u64)>,
    alive: bool,
    insns: u32,
}

/// Région gardée sur disque : variante, étendues (décalage depuis le début, longueur), code.
#[derive(Clone)]
struct Saved {
    key: u32,
    /// Blocs de code à accès par routines lors de la traduction (empreinte).
    sites: u32,
    ranges: Arc<[(u32, u32)]>,
    code: Arc<[u8]>,
}

/// Contenu du fichier de code : blocs de code à accès par routines, régions de chaque adresse.
#[derive(Clone, Default)]
struct Cache {
    sites: HashSet<u32>,
    regions: HashMap<(u32, u32), Vec<Saved>>,
}

pub struct Engine {
    jit: Jit,
    entry: unsafe extern "C" fn(*mut Cpu, usize) -> u32,
    fast: Box<[FastEntry]>,
    regions: Vec<Region>,
    by_key: HashMap<(u32, u32), usize>,
    /// Régions par page physique.
    by_page: HashMap<u32, Vec<usize>>,
    /// Adresses dont la voie rapide FPU échoue souvent.
    slow: HashMap<u32, u32>,
    /// Blocs de 256 octets de code dont des accès mémoire sortent souvent de la voie directe.
    sites: HashSet<u32>,
    site_hits: HashMap<u32, u32>,
    /// Zone d'adresses des routines du système.
    pub hle: std::ops::Range<u32>,
    pub verify: bool,
    pub verified: u64,
    pub mismatches: u64,
    pub report: Vec<String>,
    pub compiled: u64,
    pub loaded: u64,
    pub slow_exits: u64,
    pub smc_exits: u64,
    pub mem_exits: u64,
    pub compile_ns: u64,
    cache: Kept<Cache>,
    cache_path: Option<PathBuf>,
    cache_tag: u64,
    /// Traduction d'avance (`start_ahead`).
    pub ahead: Option<Ahead<super::ahead::Code>>,
    pub no_chain: bool,
    /// Essais : toutes les instructions x87 (SSE) par les routines exactes.
    pub force_slow: bool,
}

const CACHE_MAGIC: u32 = 0x5836_3834;

unsafe extern "C" fn h_load(c: *mut Cpu, a: u32, size: u32) -> u64 {
    let c = &mut *c;
    match c.rd_n(a, size) {
        Ok(v) => v as u64,
        Err(e) => (stop_code(c, e) as u64) << 32,
    }
}
fn stop_code(c: &mut Cpu, e: Stop) -> u32 {
    match e {
        Stop::Fault(v) => {
            c.fault = v;
            EXIT_FAULT
        }
        Stop::Smc => EXIT_SMC,
    }
}
fn done(c: &mut Cpu, r: R<()>) -> u32 {
    match r {
        Ok(()) => 0,
        Err(e) => stop_code(c, e),
    }
}
unsafe extern "C" fn h_store(c: *mut Cpu, a: u32, v: u32, size: u32) -> u32 {
    let c = &mut *c;
    let r = c.wr_n(a, size, v);
    done(c, r)
}
unsafe extern "C" fn h_load64(c: *mut Cpu, a: u32) -> u32 {
    let c = &mut *c;
    match c.rd64(a) {
        Ok(v) => {
            c.tmp[0] = v as u32;
            c.tmp[1] = (v >> 32) as u32;
            0
        }
        Err(e) => stop_code(c, e),
    }
}
unsafe extern "C" fn h_store64(c: *mut Cpu, a: u32, v: u64) -> u32 {
    let c = &mut *c;
    let r = c.wr64(a, v);
    done(c, r)
}
unsafe extern "C" fn h_load128(c: *mut Cpu, a: u32, aligned: u32) -> u32 {
    let c = &mut *c;
    if aligned != 0 && a & 15 != 0 {
        return stop_code(c, Stop::Fault(EXC_GP));
    }
    for k in 0..4 {
        match c.rd32(a.wrapping_add(4 * k)) {
            Ok(v) => c.tmp[k as usize] = v,
            Err(e) => return stop_code(c, e),
        }
    }
    0
}
unsafe extern "C" fn h_store128(c: *mut Cpu, a: u32, aligned: u32) -> u32 {
    let c = &mut *c;
    if aligned != 0 && a & 15 != 0 {
        return stop_code(c, Stop::Fault(EXC_GP));
    }
    let t = c.tmp;
    let mut go = || -> R<()> {
        c.pre_write(a, 16)?;
        for k in 0..4 {
            c.wr32(a.wrapping_add(4 * k), t[k as usize])?;
        }
        Ok(())
    };
    let r = go();
    done(c, r)
}
unsafe extern "C" fn h_exec(c: *mut Cpu, pack: u32, imm: u64, ea: u32) -> u32 {
    let c = &mut *c;
    let i = decode::Insn::unpack(pack, imm as u32, (imm >> 32) as u16);
    match interp::exec(c, &i, ea) {
        Ok(next) => {
            c.eip = next;
            0
        }
        Err(e) => stop_code(c, e),
    }
}
unsafe extern "C" fn h_todbl(c: *mut Cpu, p: u32) -> u32 {
    let c = &mut *c;
    let p = p as usize;
    if c.fvalid >> p & 1 == 0 {
        return 0;
    }
    match c.f_phys(p).to_f64_exact() {
        Some(v) => {
            c.fd[p] = v;
            c.fdbl |= 1 << p;
            1
        }
        None => 0,
    }
}
unsafe extern "C" fn h_materialize(c: *mut Cpu) -> u32 {
    (*c).f_materialize();
    0
}
unsafe extern "C" fn h_shift(_: *mut Cpu, op: u32, a: u32, n: u32) -> u64 {
    let f = (n >> 8 & 1) | if n >> 9 & 1 != 0 { OF } else { 0 };
    let (r, f) = interp::shift(op >> 8, a, n & 31, op & 0xFF, f);
    r as u64 | (f as u64) << 32
}
unsafe extern "C" fn h_shift2(_: *mut Cpu, op: u32, a: u32, b: u64) -> u64 {
    let (r, f) = interp::shift_double(op & 1 != 0, a, b as u32, op >> 16, op >> 4 & 15, (b >> 32) as u32);
    r as u64 | (f as u64) << 32
}
unsafe extern "C" fn h_mmx(_: *mut Cpu, op: u32, a: u64, b: u64) -> u64 {
    simd::mmx_op(op as u16, a, b)
}
unsafe extern "C" fn h_sse1(_: *mut Cpu, kind: u32, v: u32) -> u32 {
    if kind == 0 {
        simd::rcp(v)
    } else {
        simd::rsqrt(v)
    }
}

impl Engine {
    /// `dir` : dossier du jeu (cache du code traduit) ; `tag` : empreinte du jeu.
    pub fn new(cpu: &mut Cpu, dir: Option<&Path>, tag: u64) -> Result<Engine, String> {
        // Mémoire exécutable dans le dossier du jeu ; le cache générique n'est pas employé (clés par contenu).
        // Sans les passes d'optimisation de Cranelift : traduction près de deux fois plus rapide, même code à
        // l'arrivée (mesuré sur les programmes d'essai).
        let mut jit = Jit::with_opt(dir, tag, "none")?;
        let f = recomp::build_entry(&*jit.isa);
        let (entry, _) = jit.compile_code(u32::MAX, f)?;
        let entry = unsafe { std::mem::transmute::<BlockFn, unsafe extern "C" fn(*mut Cpu, usize) -> u32>(entry) };
        let h: [(usize, usize); 13] = [
            (recomp::H_LOAD, h_load as *const () as usize),
            (recomp::H_STORE, h_store as *const () as usize),
            (recomp::H_LOAD64, h_load64 as *const () as usize),
            (recomp::H_STORE64, h_store64 as *const () as usize),
            (recomp::H_LOAD128, h_load128 as *const () as usize),
            (recomp::H_STORE128, h_store128 as *const () as usize),
            (recomp::H_EXEC, h_exec as *const () as usize),
            (recomp::H_TODBL, h_todbl as *const () as usize),
            (recomp::H_MATERIALIZE, h_materialize as *const () as usize),
            (recomp::H_SHIFT, h_shift as *const () as usize),
            (recomp::H_MMX, h_mmx as *const () as usize),
            (recomp::H_SSE1, h_sse1 as *const () as usize),
            (recomp::H_SHIFT2, h_shift2 as *const () as usize),
        ];
        for (k, p) in h {
            cpu.helpers[k] = p;
        }
        let src = concat!(include_str!("recomp.rs"), include_str!("decode.rs"), include_str!("mod.rs"), include_str!("engine.rs"));
        let cache_tag = crate::jit::hash(src.as_bytes()) ^ tag;
        let path = dir.map(|d| d.join(format!("x86-{}.bin", std::env::consts::ARCH)));
        let mut e = Engine {
            jit,
            entry,
            fast: vec![FastEntry { tag: !0, func: 0 }; 1 << FAST_BITS].into_boxed_slice(),
            regions: Vec::new(),
            by_key: HashMap::new(),
            by_page: HashMap::new(),
            slow: HashMap::new(),
            sites: HashSet::new(),
            site_hits: HashMap::new(),
            hle: 0..0,
            verify: false,
            verified: 0,
            mismatches: 0,
            report: Vec::new(),
            compiled: 0,
            loaded: 0,
            slow_exits: 0,
            smc_exits: 0,
            mem_exits: 0,
            compile_ns: 0,
            cache: Kept::new(path.clone(), Cache::default(), move |m: &Cache| {
                let mut out: Vec<u8> = Vec::new();
                out.extend_from_slice(&CACHE_MAGIC.to_le_bytes());
                out.extend_from_slice(&cache_tag.to_le_bytes());
                out.extend_from_slice(&(m.sites.len() as u32).to_le_bytes());
                for b in &m.sites {
                    out.extend_from_slice(&b.to_le_bytes());
                }
                for ((eip, _), v) in &m.regions {
                    for s in v {
                        out.extend_from_slice(&eip.to_le_bytes());
                        out.extend_from_slice(&s.key.to_le_bytes());
                        out.extend_from_slice(&s.sites.to_le_bytes());
                        out.extend_from_slice(&(s.ranges.len() as u32).to_le_bytes());
                        for (o, l) in s.ranges.iter() {
                            out.extend_from_slice(&o.to_le_bytes());
                            out.extend_from_slice(&l.to_le_bytes());
                        }
                        out.extend_from_slice(&(s.code.len() as u32).to_le_bytes());
                        out.extend_from_slice(&s.code);
                        out.resize(out.len().next_multiple_of(4), 0);
                    }
                }
                out
            }),
            cache_path: path,
            cache_tag,
            ahead: None,
            no_chain: false,
            force_slow: false,
        };
        cpu.fast = e.fast.as_ptr();
        e.load_cache();
        Ok(e)
    }

    /// Régions traduites d'avance par d'autres fils ; `text` : sections de code, où chercher des fonctions. Au premier
    /// lancement du jeu, tout son programme est traduit sans attendre qu'il s'en serve.
    ///
    /// # Safety
    /// La mémoire de `c` reste en place tant que ce moteur existe.
    pub unsafe fn start_ahead(&mut self, c: &Cpu, text: Vec<std::ops::Range<u32>>, entry: u32) {
        let mode = Mode { fslow: self.force_slow, sslow: self.force_slow, ..Mode::of(c) };
        let m = &c.mem;
        let (ram, pages) = unsafe { (Live::new(m.ram.as_ptr(), m.ram.len() as u32), Live::new(m.pt.as_ptr() as *const u8, 4 * m.pt.len() as u32)) };
        let code = super::ahead::Code { ram, pages, text, hle: self.hle.clone(), isa: self.jit.isa.clone(), sites: Mutex::new(Arc::new(self.sites.clone())), mode: Mutex::new(mode) };
        let known: Vec<super::ahead::Key> = {
            let g = self.cache.get();
            let one = |eip: u32, s: &Saved| (eip, s.key, s.ranges.iter().map(|r| (eip.wrapping_add(r.0), r.1)).collect(), s.sites, u64::from_le_bytes(s.code[s.code.len() - 8..].try_into().unwrap()));
            g.regions.iter().flat_map(|(k, v)| v.iter().map(move |s| one(k.0, s))).collect()
        };
        let first = known.len() < 1000;
        self.ahead = Ahead::new(code, known.into_iter());
        if let Some(a) = self.ahead.as_ref().filter(|_| first) {
            a.kick((entry, mode));
        }
    }

    /// Vérification : aucun accès direct, chaque écriture est notée.
    pub fn set_verify(&mut self, c: &mut Cpu, on: bool) {
        self.verify = on;
        c.mem.set_direct(!on);
    }

    pub fn stats(&self) -> String {
        format!("x86 : {} régions traduites, {} reprises du cache, {} sorties lentes FPU, {} accès hors voie directe, {} écritures sur du code, traduction {} ms, d'avance {:?}", self.compiled, self.loaded, self.slow_exits, self.mem_exits, self.smc_exits, self.compile_ns / 1_000_000, self.ahead.as_ref().map(|a| a.stats))
    }

    fn mode(&self, c: &Cpu, eip: u32) -> Mode {
        let mut m = Mode::of(c);
        if self.force_slow {
            m.fslow = true;
            m.sslow = true;
        }
        if self.slow.get(&eip).is_some_and(|&n| n > 64) {
            m.fslow = true;
        }
        if m.fslow {
            m.top = 0;
            m.ctl = 0;
        }
        m
    }

    /// Fonction de la région à `eip` pour l'état courant de la FPU.
    fn lookup(&mut self, c: &mut Cpu, eip: u32, mode: Mode) -> R<usize> {
        // Région qui ne dépend ni du x87 ni du SSE : clé 0xFFFF.
        if !mode.single {
            if let Some(&r) = self.by_key.get(&(eip, 0xFFFF)) {
                return Ok(r);
            }
        }
        // Dépendance au seul SSE ou au seul x87 : clés réduites.
        for k in Self::keys(mode) {
            if let Some(&r) = self.by_key.get(&(eip, k)) {
                return Ok(r);
            }
        }
        self.translate(c, eip, mode)
    }
    /// Clés possibles d'une variante, selon ce dont la région dépend.
    fn keys(mode: Mode) -> [u32; 3] {
        let x = Mode { sslow: false, ..mode }.key();
        let s = Mode { fslow: false, top: 0, ctl: 0, ..mode }.key();
        [mode.key() | 0x400, x | 0x800, s | 0xC00]
    }
    pub fn key_for(mode: Mode, x87: bool, sse: bool) -> u32 {
        if mode.single {
            return Self::keys(mode)[0];
        }
        match (x87, sse) {
            (true, true) => Self::keys(mode)[0],
            (true, false) => Self::keys(mode)[1],
            (false, true) => Self::keys(mode)[2],
            _ => 0xFFFF,
        }
    }

    fn translate(&mut self, c: &mut Cpu, eip: u32, mode: Mode) -> R<usize> {
        // La première instruction doit être lisible.
        c.fetch(eip)?;
        if !mode.single {
            if let Some(r) = self.from_cache(c, eip, mode) {
                return Ok(r);
            }
        }
        let t = std::time::Instant::now();
        let ready = self.from_ahead(c, eip, mode);
        let isa: *const dyn cranelift_codegen::isa::TargetIsa = &*self.jit.isa;
        // SAFETY : `isa` vit autant que `jit` ; `build` ne touche pas au moteur.
        // Une région ne traverse pas la zone des routines du système.
        let hle = self.hle.clone();
        let mut fetch = |pc: u32| if hle.contains(&pc) { Err(Stop::Fault(EXC_PF)) } else { c.fetch(pc) };
        let (f, code, key, ranges, insns) = match ready.and_then(|(k, code)| Some((self.jit.place(&code).ok()?, k, code))) {
            Some((f, k, code)) => {
                let n = recomp::shape(&mut fetch, eip).map_or(0, |s| s.insns);
                (f, code, k.1, k.2.to_vec(), n)
            }
            None => {
                let built = recomp::build(unsafe { &*isa }, &mut fetch, eip, mode, &self.sites, self.verify).ok_or(Stop::Fault(EXC_UD))?;
                let (f, code) = match self.jit.compile_code(0xFFFF_FFFE, built.func) {
                    Ok(x) => x,
                    Err(e) => panic!("région {eip:08x} non traduite : {e}"),
                };
                let key = Self::key_for(mode, built.x87, built.sse);
                if let Some(a) = self.ahead.as_ref().filter(|_| !mode.single && !self.verify) {
                    if let Some(h) = self.content_hash(c, &built.ranges) {
                        a.known((eip, key, built.ranges.clone().into(), self.sites_of(&built.ranges), h));
                    }
                }
                (f, code, key, built.ranges, built.insns)
            }
        };
        self.compile_ns += t.elapsed().as_nanos() as u64;
        self.compiled += 1;
        let r = self.install(c, eip, key, f as usize, &ranges, insns as u32);
        if !mode.single && self.cache_path.is_some() {
            if let Some(h) = self.content_hash(c, &ranges) {
                let sites = self.sites_of(&ranges);
                let rel: Vec<(u32, u32)> = ranges.iter().map(|&(s, l)| (s.wrapping_sub(eip), l)).collect();
                let mut code = code;
                code.extend_from_slice(&h.to_le_bytes());
                self.cache.add(|m| {
                    let v = m.regions.entry((eip, 0)).or_default();
                    // Même code, autres accès : l'ancienne traduction est remplacée.
                    v.retain(|s| s.key != key || *s.ranges != *rel || s.code[s.code.len() - 8..] != h.to_le_bytes());
                    v.push(Saved { key, sites, ranges: rel.into(), code: code.into() });
                });
            }
        }
        Ok(r)
    }

    fn install(&mut self, c: &mut Cpu, eip: u32, key: u32, func: usize, ranges: &[(u32, u32)], insns: u32) -> usize {
        let mut pages: Vec<(u32, u64)> = Vec::new();
        for &(s, l) in ranges {
            let mut a = s;
            let end = s.wrapping_add(l);
            while a != end {
                if let Some(p) = c.mem.phys(a) {
                    let bit = 1u64 << ((p >> 6) & 63);
                    c.mem.mark_code(p, 1);
                    match pages.iter_mut().find(|x| x.0 == p >> 12) {
                        Some(x) => x.1 |= bit,
                        None => pages.push((p >> 12, bit)),
                    }
                }
                a = a.wrapping_add(1);
            }
        }
        let id = self.regions.len();
        for (p, _) in &pages {
            self.by_page.entry(*p).or_default().push(id);
        }
        self.regions.push(Region { eip, key, func, pages, alive: true, insns });
        self.by_key.insert((eip, key), id);
        id
    }

    fn content_hash(&self, c: &mut Cpu, ranges: &[(u32, u32)]) -> Option<u64> {
        hash_of(ranges, |a| c.mem.phys(a).map(|p| c.mem.ram[p as usize]))
    }

    /// Empreinte des blocs de `ranges` dont les accès passent par des routines.
    fn sites_of(&self, ranges: &[(u32, u32)]) -> u32 {
        sites_of(ranges, &self.sites)
    }

    /// Région traduite d'avance par un autre fil, si elle est prête et que son contenu est bien celui de la mémoire.
    fn from_ahead(&mut self, c: &mut Cpu, eip: u32, mode: Mode) -> Option<(super::ahead::Key, Vec<u8>)> {
        let a = self.ahead.as_mut().filter(|_| !mode.single && !self.verify)?;
        *a.guest().mode.lock().unwrap() = mode;
        let (keys, sites) = (Self::keys(mode), &self.sites);
        // (Le plus souvent, la région ne dépend pas de la FPU : la variante explorée peut être une autre.)
        let base = Mode { top: 0, ..mode };
        a.take_if(&[(eip, mode), (eip, base)], |k| {
            (k.1 == 0xFFFF || keys.contains(&k.1)) && k.3 == sites_of(&k.2, sites) && hash_of(&k.2, |a| c.mem.phys(a).map(|p| c.mem.ram[p as usize])) == Some(k.4)
        })
    }

    fn from_cache(&mut self, c: &mut Cpu, eip: u32, mode: Mode) -> Option<usize> {
        let v = self.cache.get().regions.get(&(eip, 0))?.clone();
        let keys = Self::keys(mode);
        for s in &v {
            if s.key != 0xFFFF && !keys.contains(&s.key) {
                continue;
            }
            let n = s.code.len() - 8;
            let h = u64::from_le_bytes(s.code[n..].try_into().unwrap());
            let ranges: Vec<(u32, u32)> = s.ranges.iter().map(|&(o, l)| (eip.wrapping_add(o), l)).collect();
            if s.sites == self.sites_of(&ranges) && self.content_hash(c, &ranges) == Some(h) {
                let key = s.key;
                let f = self.jit.place(&s.code[..n]).ok()? as usize;
                self.loaded += 1;
                return Some(self.install(c, eip, key, f, &ranges, 0));
            }
        }
        None
    }

    fn load_cache(&mut self) {
        let Some(p) = &self.cache_path else { return };
        let Ok(d) = std::fs::read(p) else { return };
        let mut at = 0;
        let mut r32 = |d: &[u8]| -> Option<u32> {
            let v = u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?);
            at += 4;
            Some(v)
        };
        if r32(&d) != Some(CACHE_MAGIC) {
            return;
        }
        let (a, b) = (r32(&d).unwrap_or(0), r32(&d).unwrap_or(0));
        if a as u64 | (b as u64) << 32 != self.cache_tag {
            return;
        }
        for _ in 0..r32(&d).unwrap_or(0) {
            let Some(b) = r32(&d) else { return };
            self.sites.insert(b);
            self.cache.get().sites.insert(b);
        }
        while let Some(eip) = r32(&d) {
            let (Some(key), Some(sites), Some(n)) = (r32(&d), r32(&d), r32(&d)) else { return };
            let mut ranges = Vec::new();
            for _ in 0..n {
                let (Some(o), Some(l)) = (r32(&d), r32(&d)) else { return };
                ranges.push((o, l));
            }
            let Some(len) = r32(&d) else { return };
            let mut code = Vec::with_capacity(len as usize);
            for _ in 0..len.div_ceil(4) {
                let Some(w) = r32(&d) else { return };
                code.extend_from_slice(&w.to_le_bytes());
            }
            code.truncate(len as usize);
            self.cache.get().regions.entry((eip, 0)).or_default().push(Saved { key, sites, ranges: ranges.into(), code: code.into() });
        }
    }

    /// Écrit le cache du jeu s'il a des régions nouvelles.
    pub fn save_cache(&mut self) {
        self.cache.save();
    }

    /// Oublie le code traduit des pages réécrites.
    pub fn flush_dirty(&mut self, c: &mut Cpu) {
        while let Some((page, lines)) = c.mem.dirty.pop() {
            let Some(ids) = self.by_page.get(&page) else { continue };
            let hit: Vec<usize> = ids.iter().copied().filter(|&i| self.regions[i].pages.iter().any(|&(p, l)| p == page && l & lines != 0)).collect();
            for i in hit {
                let (eip, key) = (self.regions[i].eip, self.regions[i].key);
                self.regions[i].alive = false;
                if self.by_key.get(&(eip, key)) == Some(&i) {
                    self.by_key.remove(&(eip, key));
                }
                let f = &mut self.fast[eip as usize & ((1 << FAST_BITS) - 1)];
                if f.tag == eip as u64 {
                    f.tag = !0;
                }
                for (p, _) in std::mem::take(&mut self.regions[i].pages) {
                    if let Some(v) = self.by_page.get_mut(&p) {
                        v.retain(|&x| x != i);
                    }
                    self.recount(c, p);
                }
            }
        }
    }
    /// Lignes de code restantes d'une page.
    fn recount(&mut self, c: &mut Cpu, page: u32) {
        let lines = self.by_page.get(&page).map_or(0, |v| v.iter().fold(0, |a, &i| a | self.regions[i].pages.iter().filter(|x| x.0 == page).fold(0, |b, x| b | x.1)));
        if lines == 0 {
            c.mem.clear_code(page);
        } else {
            c.mem.code[page as usize] = lines;
        }
    }

    fn fast_set(&mut self, eip: u32, r: usize) {
        if !self.no_chain && !self.verify {
            self.fast[eip as usize & ((1 << FAST_BITS) - 1)] = FastEntry { tag: eip as u64, func: self.regions[r].func };
        }
    }

    /// Une instruction seule, recompilée (essais, et code réécrit sous soi).
    pub fn run_one(&mut self, c: &mut Cpu) -> R<()> {
        self.flush_dirty(c);
        let eip = c.eip;
        let mut mode = self.mode(c, eip);
        mode.single = true;
        loop {
            let r = self.lookup(c, eip, mode)?;
            let f = self.regions[r].func;
            let old = std::mem::replace(&mut c.mem.smc_ok, true);
            // SAFETY : code produit par le traducteur pour cet état.
            let code = unsafe { (self.entry)(c, f) };
            c.mem.smc_ok = old;
            match code {
                EXIT_FAULT => return Err(Stop::Fault(c.fault)),
                EXIT_SLOW => {
                    self.slow_exits += 1;
                    mode.fslow = true;
                    mode.sslow = true;
                    mode.top = 0;
                    mode.ctl = 0;
                }
                EXIT_VARIANT => {
                    mode = self.mode(c, eip);
                    mode.single = true;
                }
                EXIT_SMC => unreachable!("écriture de code permise"),
                _ => break,
            }
        }
        self.flush_dirty(c);
        Ok(())
    }

    pub fn run(&mut self, c: &mut Cpu) -> Event {
        loop {
            if !c.mem.dirty.is_empty() {
                self.flush_dirty(c);
            }
            if c.budget <= 0 {
                return Event::Budget;
            }
            let eip = c.eip;
            if self.hle.contains(&eip) {
                return Event::Hle(eip);
            }
            let mode = self.mode(c, eip);
            let r = match self.lookup(c, eip, mode) {
                Ok(r) => r,
                Err(Stop::Fault(v)) => return Event::Fault(v),
                Err(Stop::Smc) => unreachable!(),
            };
            self.fast_set(eip, r);
            let f = self.regions[r].func;
            let code = if self.verify {
                self.run_verify(c, f)
            } else {
                // SAFETY : code produit par le traducteur pour cet état.
                unsafe { (self.entry)(c, f) }
            };
            match code {
                EXIT_NEXT | EXIT_VARIANT => {
                    if code == EXIT_VARIANT {
                        // La variante en table ne convient pas à l'état courant : la bonne la remplace.
                        let f = &mut self.fast[c.eip as usize & ((1 << FAST_BITS) - 1)];
                        if f.tag == c.eip as u64 {
                            f.tag = !0;
                        }
                    }
                }
                EXIT_FAULT => return Event::Fault(c.fault),
                EXIT_SMC => {
                    self.smc_exits += 1;
                    if let Err(Stop::Fault(v)) = self.run_one(c) {
                        return Event::Fault(v);
                    }
                }
                EXIT_MEM => {
                    self.mem_exits += 1;
                    let at = c.eip;
                    // Périphérique : la région est retraduite tout de suite avec des appels.
                    if !self.sites.contains(&(at >> 8)) && Self::device_access(c, at) {
                        self.add_site(c, at);
                        continue;
                    }
                    let n = self.site_hits.entry(at).or_default();
                    *n += 1;
                    if *n == 8 {
                        self.add_site(c, at);
                    }
                    if let Some(e) = self.run_single(c) {
                        return e;
                    }
                }
                EXIT_SLOW => {
                    self.slow_exits += 1;
                    let n = self.slow.entry(eip).or_default();
                    *n += 1;
                    if *n == 65 {
                        // Trop d'échecs : la région passe en voie lente.
                        let f = &mut self.fast[eip as usize & ((1 << FAST_BITS) - 1)];
                        if f.tag == eip as u64 {
                            f.tag = !0;
                        }
                    }
                    let mut mode = self.mode(c, c.eip);
                    mode.fslow = true;
                    mode.sslow = true;
                    mode.top = 0;
                    mode.ctl = 0;
                    mode.single = true;
                    let r = match self.lookup(c, c.eip, mode) {
                        Ok(r) => r,
                        Err(_) => return Event::Fault(EXC_PF),
                    };
                    let f = self.regions[r].func;
                    let code = if self.verify { self.run_verify(c, f) } else { unsafe { (self.entry)(c, f) } };
                    match code {
                        EXIT_FAULT => return Event::Fault(c.fault),
                        EXIT_SMC => {
                            if let Err(Stop::Fault(v)) = self.run_one(c) {
                                return Event::Fault(v);
                            }
                        }
                        _ => {}
                    }
                }
                x => unreachable!("sortie {x}"),
            }
        }
    }

    /// L'instruction à `eip` seule, accès par routines ; faute : événement.
    fn run_single(&mut self, c: &mut Cpu) -> Option<Event> {
        let mut mode = self.mode(c, c.eip);
        mode.single = true;
        for _ in 0..3 {
            let r = match self.lookup(c, c.eip, mode) {
                Ok(r) => r,
                Err(Stop::Fault(v)) => return Some(Event::Fault(v)),
                Err(Stop::Smc) => unreachable!(),
            };
            let f = self.regions[r].func;
            // SAFETY : code produit par le traducteur pour cet état.
            let code = if self.verify { self.run_verify(c, f) } else { unsafe { (self.entry)(c, f) } };
            match code {
                EXIT_FAULT => return Some(Event::Fault(c.fault)),
                EXIT_SMC => {
                    self.smc_exits += 1;
                    if let Err(Stop::Fault(v)) = self.run_one(c) {
                        return Some(Event::Fault(v));
                    }
                    return None;
                }
                EXIT_SLOW => {
                    mode.fslow = true;
                    mode.sslow = true;
                    mode.top = 0;
                    mode.ctl = 0;
                }
                _ => return None,
            }
        }
        None
    }

    /// L'opérande en mémoire de l'instruction à `at` est-il hors de la mémoire vive ?
    fn device_access(c: &mut Cpu, at: u32) -> bool {
        match c.fetch(at) {
            Ok(i) if matches!(i.op, 0xA0..=0xA3) || (i.has_modrm && i.is_mem()) => {
                let ea = c.ea(&i);
                c.mem.pt[(ea >> 12) as usize] & super::mem::P_PRESENT == 0
            }
            _ => false,
        }
    }

    /// L'instruction à `at` accède souvent hors de la mémoire directe : ses régions sont retraduites.
    fn add_site(&mut self, c: &mut Cpu, at: u32) {
        self.sites.insert(at >> 8);
        self.cache.get().sites.insert(at >> 8);
        if let Some(a) = &self.ahead {
            *a.guest().sites.lock().unwrap() = Arc::new(self.sites.clone());
        }
        if let Some(p) = c.mem.phys(at) {
            c.mem.dirty.push((p >> 12, 1 << ((p >> 6) & 63)));
            self.flush_dirty(c);
        }
    }

    /// Exécute une région puis la refait par l'interpréteur depuis le même état, et compare.
    fn run_verify(&mut self, c: &mut Cpu, f: usize) -> u32 {
        let snap = Snap::take(c);
        c.mem.log = Some(Log::default());
        // SAFETY : code produit par le traducteur pour cet état.
        let code = unsafe { (self.entry)(c, f) };
        let log = c.mem.log.take().unwrap();
        let after = Snap::take(c);
        let n = snap.budget.wrapping_sub(after.budget);
        // Mémoire après, puis retour à l'état d'avant.
        let mut wrote: Vec<(u32, u8)> = log.writes.iter().map(|&(a, _)| (a, c.mem.ram[a as usize])).collect();
        wrote.sort();
        wrote.dedup();
        for &(a, old) in log.writes.iter().rev() {
            c.mem.ram[a as usize] = old;
        }
        snap.put(c);
        c.mem.log = Some(Log { writes: Vec::new(), io: log.io.clone(), replay: Some(0), diverged: false });
        let mut err = None;
        for _ in 0..n {
            if let Err(e) = c.step() {
                err = Some(format!("{e:?} dans l'interpréteur à {:08x}", c.eip));
                break;
            }
        }
        let ilog = c.mem.log.take().unwrap();
        let mut iw: Vec<(u32, u8)> = ilog.writes.iter().map(|&(a, _)| (a, c.mem.ram[a as usize])).collect();
        iw.sort();
        iw.dedup();
        let got = Snap::take(c);
        if err.is_none() {
            err = after.diff(&got, code == EXIT_NEXT);
        }
        if err.is_none() && iw != wrote && code == EXIT_NEXT {
            // Une écriture identique à l'ancienne valeur compte aussi : différence sur l'ensemble.
            err = Some("mémoire écrite différente".into());
        }
        if ilog.diverged && err.is_none() {
            err = Some("accès aux périphériques différents".into());
        }
        self.verified += 1;
        if let Some(e) = err {
            self.mismatches += 1;
            if self.report.len() < 24 {
                self.report.push(format!("{:08x} ({n} instructions, sortie {code}) : {e}", snap.eip));
            }
        }
        // L'état du code traduit fait foi.
        for &(a, old) in ilog.writes.iter().rev() {
            c.mem.ram[a as usize] = old;
        }
        for &(a, v) in &wrote {
            c.mem.ram[a as usize] = v;
        }
        after.put(c);
        code
    }

    pub fn avg_insns(&self) -> f64 {
        self.regions.iter().map(|r| r.insns as f64).sum::<f64>() / self.regions.len().max(1) as f64
    }
}

/// État du processeur hors mémoire.
#[derive(Clone)]
struct Snap {
    xmm: [[u32; 4]; 8],
    r: [u32; 8],
    eip: u32,
    eflags: u32,
    fres: u32,
    faux: u32,
    seg: [u16; 8],
    budget: i32,
    fm: [u64; 8],
    fe: [u16; 8],
    fd: [f64; 8],
    fdbl: u32,
    fvalid: u32,
    ftop: u32,
    fcw: u32,
    fsw: u32,
    mxcsr: u32,
    cr: [u32; 5],
    fault: (u32, u32, u32),
}

impl Snap {
    fn take(c: &Cpu) -> Snap {
        Snap {
            xmm: c.xmm,
            r: c.r,
            eip: c.eip,
            eflags: c.eflags,
            fres: c.fres,
            faux: c.faux,
            seg: c.seg,
            budget: c.budget,
            fm: c.fm,
            fe: c.fe,
            fd: c.fd,
            fdbl: c.fdbl,
            fvalid: c.fvalid,
            ftop: c.ftop,
            fcw: c.fcw,
            fsw: c.fsw,
            mxcsr: c.mxcsr,
            cr: c.cr,
            fault: (c.fault, c.fault_addr, c.fault_err),
        }
    }
    fn put(&self, c: &mut Cpu) {
        c.xmm = self.xmm;
        c.r = self.r;
        c.eip = self.eip;
        c.eflags = self.eflags;
        c.fres = self.fres;
        c.faux = self.faux;
        c.seg = self.seg;
        c.budget = self.budget;
        c.fm = self.fm;
        c.fe = self.fe;
        c.fd = self.fd;
        c.fdbl = self.fdbl;
        c.fvalid = self.fvalid;
        c.ftop = self.ftop;
        c.fcw = self.fcw;
        c.fsw = self.fsw;
        c.mxcsr = self.mxcsr;
        c.cr = self.cr;
        (c.fault, c.fault_addr, c.fault_err) = self.fault;
    }
    fn st(&self, p: usize) -> soft::F80 {
        if self.fdbl >> p & 1 != 0 {
            soft::F80::from_f64(self.fd[p])
        } else {
            soft::F80 { m: self.fm[p], e: self.fe[p] }
        }
    }
    fn arith(&self) -> u32 {
        let (r, a) = (self.fres, self.faux);
        (a >> 31) | ((((r ^ (a >> 8)) as u8).count_ones() & 1 ^ 1) << 2) | (a & 8) << 1 | ((r == 0) as u32) << 6 | ((r >> 31) ^ (a & 1)) << 7 | ((a ^ (a << 1)) >> 31) << 11
    }
    /// Première différence (self : code traduit ; o : interpréteur).
    fn diff(&self, o: &Snap, flags: bool) -> Option<String> {
        for k in 0..8 {
            if self.r[k] != o.r[k] {
                return Some(format!("r{k} {:08x} au lieu de {:08x}", self.r[k], o.r[k]));
            }
        }
        if self.eip != o.eip {
            return Some(format!("eip {:08x} au lieu de {:08x}", self.eip, o.eip));
        }
        if flags && (self.arith() != o.arith() || self.eflags & !ARITH != o.eflags & !ARITH) {
            return Some(format!("drapeaux {:x} au lieu de {:x}", self.arith() | self.eflags & !ARITH, o.arith() | o.eflags & !ARITH));
        }
        if self.ftop != o.ftop || self.fvalid != o.fvalid || self.fcw != o.fcw || (self.fsw ^ o.fsw) & !(soft::PE | fpu::C1) != 0 {
            return Some(format!("x87 top {} {:02x} cw {:x} sw {:x} au lieu de {} {:02x} {:x} {:x}", self.ftop, self.fvalid, self.fcw, self.fsw, o.ftop, o.fvalid, o.fcw, o.fsw));
        }
        for p in 0..8 {
            if self.fvalid >> p & 1 != 0 && self.st(p) != o.st(p) {
                return Some(format!("registre x87 {p} {:x?} au lieu de {:x?}", self.st(p), o.st(p)));
            }
        }
        if self.xmm != o.xmm {
            return Some(format!("xmm {:08x?} au lieu de {:08x?}", self.xmm, o.xmm));
        }
        if (self.mxcsr ^ o.mxcsr) & !0x3F != 0 || self.seg != o.seg || self.cr != o.cr {
            return Some("mxcsr, segment ou CRx".into());
        }
        None
    }
}
