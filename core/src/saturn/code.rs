//! Blocs traduits des SH-2 : recherche, oubli quand leur code change, reprise d'après le contenu et cache du jeu.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::sh2::{Ref, RefBus, Sh2};
use super::sh2_recomp as recomp;
use super::Sys;
use crate::jit::ahead::{Ahead, Live};
use crate::jit::kept::Kept;
use crate::jit::{BlockFn, Jit};

/// Blocs d'une adresse, d'après le contenu du code.
struct Known {
    end: u32,
    literals: Vec<(u32, u32)>,
    hash: u64,
    f: BlockFn,
}

/// Bloc gardé : adresse, fin, littéraux (adresse, taille), empreinte, code.
type Entry = (u32, u32, Vec<(u32, u32)>, u64, Vec<u8>);

pub struct Code {
    pub jit: Jit,
    /// Blocs valides (adresse complète).
    live: HashMap<u32, BlockFn>,
    known: HashMap<u32, Vec<Known>>,
    /// Blocs qui touchent une page physique de 4 Ko.
    pages: HashMap<u32, Vec<u32>>,
    /// Rangs de 32 octets qui portent du code (HWRAM, LWRAM, cartouche).
    lines: [Vec<u8>; 3],
    file: Option<PathBuf>,
    hash: u64,
    saved: Kept<Vec<Arc<Entry>>>,
    pub invalidations: u64,
    pub loaded: usize,
    /// Traduction d'avance (`Sys::start_ahead`).
    pub ahead: Option<Ahead<super::ahead::Code>>,
}

/// Zone surveillée d'une adresse physique : (zone, décalage, adresse physique ramenée).
pub fn zone(a: u32) -> Option<(usize, u32, u32)> {
    let p = a & 0x07FF_FFFF;
    match p >> 24 {
        6 | 7 => Some((0, p & 0xF_FFFF, 0x0600_0000 | p & 0xF_FFFF)),
        0 if p >> 20 == 2 => Some((1, p & 0xF_FFFF, p)),
        2 if (0x0240_0000..0x0280_0000).contains(&p) => Some((2, p & 0x3F_FFFF, p)),
        _ => None,
    }
}

impl Code {
    pub fn new(jit: Jit, file: Option<PathBuf>, hash: u64) -> Code {
        let saved = Kept::new(file.clone(), Vec::new(), move |v: &Vec<Arc<Entry>>| {
            let mut out = hash.to_le_bytes().to_vec();
            for e in v {
                let (pc, end, lits, h, code) = &**e;
                out.extend_from_slice(&pc.to_le_bytes());
                out.extend_from_slice(&end.to_le_bytes());
                out.extend_from_slice(&h.to_le_bytes());
                out.extend_from_slice(&(lits.len() as u32).to_le_bytes());
                out.extend_from_slice(&(code.len() as u32).to_le_bytes());
                for (a, n) in lits {
                    out.extend_from_slice(&a.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                out.extend_from_slice(code);
            }
            out
        });
        let mut c = Code { jit, live: HashMap::new(), known: HashMap::new(), pages: HashMap::new(), lines: [vec![0; 0x8000], vec![0; 0x8000], vec![0; 0x2_0000]], file, hash, saved, invalidations: 0, loaded: 0, ahead: None };
        c.load();
        c
    }
    fn load(&mut self) {
        let Some(d) = self.file.as_ref().and_then(|f| std::fs::read(f).ok()) else { return };
        let u32_at = |i: usize| d.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let u64_at = |i: usize| d.get(i..i + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
        if u64_at(0) != Some(self.hash) {
            return;
        }
        let mut at = 8;
        let mut entry = || -> Option<Entry> {
            let (pc, end, h, n, len) = (u32_at(at)?, u32_at(at + 4)?, u64_at(at + 8)?, u32_at(at + 16)? as usize, u32_at(at + 20)? as usize);
            at += 24;
            let mut lits = Vec::with_capacity(n);
            for _ in 0..n {
                lits.push((u32_at(at)?, u32_at(at + 4)?));
                at += 8;
            }
            let code = d.get(at..at + len)?.to_vec();
            at += len;
            Some((pc, end, lits, h, code))
        };
        while let Some((pc, end, literals, hash, code)) = entry() {
            let Ok(f) = self.jit.place(&code) else { break };
            self.known.entry(pc).or_default().push(Known { end, literals: literals.clone(), hash, f });
            self.saved.get().push(Arc::new((pc, end, literals, hash, code)));
            self.loaded += 1;
        }
    }
    pub fn save(&mut self) {
        self.saved.save();
    }
    /// Écriture de `n` octets dans une zone : vrai si elle touche du code.
    #[inline]
    pub fn touches(&self, z: usize, o: u32, n: u32) -> bool {
        let l = &self.lines[z];
        l[(o >> 5) as usize] != 0 || l[((o + n - 1) >> 5) as usize % l.len()] != 0
    }
}

/// Empreinte d'un bloc et de ses littéraux.
pub fn code_hash(code: &dyn Fn(u32) -> u16, pc: u32, end: u32, lits: &[(u32, u32)]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut one = |a: u32| {
        h = (h ^ code(a) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    };
    let mut a = pc;
    while a < end {
        one(a);
        a += 2;
    }
    for &(l, n) in lits {
        for k in 0..n / 2 {
            one(l.wrapping_add(2 * k));
        }
    }
    h
}

impl Sys {
    /// Blocs des mémoires de travail traduits d'avance par d'autres fils. Au premier lancement du jeu, tout son
    /// programme est traduit sans attendre qu'il s'en serve.
    pub fn start_ahead(&mut self) {
        let live = |m: &[u8]| {
            // SAFETY : `code` est détruit avant ces mémoires, qui ne sont jamais remplacées.
            unsafe { Live::new(m.as_ptr(), m.len() as u32) }
        };
        let code = super::ahead::Code { zones: [live(&self.hwram), live(&self.lwram), live(&self.cart)], isa: self.code.jit.isa.clone() };
        let known: Vec<super::ahead::Key> = self.code.saved.get().iter().map(|e| (e.0, e.1, e.2.clone().into(), e.3)).collect();
        let first = known.len() < 1000;
        self.code.ahead = Ahead::new(code, known.into_iter());
        if let Some(a) = self.code.ahead.as_ref().filter(|_| first) {
            a.kick(0x0600_4000);
        }
    }
    /// Octet du programme, sans effet sur le matériel.
    pub fn code8(&self, cpu: usize, a: u32) -> u8 {
        let e = self.cpus[cpu.min(1)].reads[(a >> 12) as usize];
        if e != 0 {
            // SAFETY : page en accès direct.
            return unsafe { *((e.wrapping_add(a as usize)) as *const u8) };
        }
        self.peek8(a)
    }
    fn code16(&self, cpu: usize, a: u32) -> u16 {
        (self.code8(cpu, a) as u16) << 8 | self.code8(cpu, a.wrapping_add(1)) as u16
    }
    fn code_hash(&self, cpu: usize, pc: u32, end: u32, lits: &[(u32, u32)]) -> u64 {
        code_hash(&|a| self.code16(cpu, a), pc, end, lits)
    }
    /// Bloc à exécuter en `c.pc` : repris d'après son contenu, ou traduit.
    pub fn block(&mut self, c: &mut Sh2) -> BlockFn {
        let pc = c.pc;
        // Mémoire non surveillée : jamais dans la table, le contenu est vérifié à chaque passage.
        let rom = pc & 0x07FF_FFFF < 0x10_0000 && pc >> 29 <= 1;
        let tracked = rom || pc >> 29 <= 1 && zone(pc).is_some();
        if tracked {
            if let Some(f) = self.code.live.get(&pc) {
                c.table[Sh2::slot(pc)] = (pc, Some(*f));
                return *f;
            }
        }
        let mut found = None;
        if let Some(list) = self.code.known.get(&pc) {
            for k in list {
                if self.code_hash(c.id, pc, k.end, &k.literals) == k.hash {
                    found = Some((k.f, k.end, k.literals.clone()));
                    break;
                }
            }
        }
        let (f, end, literals) = match found {
            Some(x) => x,
            None => {
                let mut ahead = self.code.ahead.take();
                let ready = ahead.as_mut().filter(|_| tracked && !rom).and_then(|a| a.take_if(&[pc], |k| self.code_hash(c.id, pc, k.1, &k.2) == k.3));
                let ready = ready.and_then(|(k, bytes)| Some((self.code.jit.place(&bytes).ok()?, bytes, k.1, k.2.to_vec(), k.3)));
                let (f, bytes, end, literals, h) = ready.unwrap_or_else(|| {
                    let b = recomp::build(&*self.code.jit.isa, &|a| self.code16(c.id, a), pc, recomp::MAX_INSTRUCTIONS);
                    let h = self.code_hash(c.id, pc, b.end, &b.literals);
                    let (f, bytes) = self.code.jit.compile_code(pc, b.func).unwrap_or_else(|e| panic!("bloc {pc:08X} non traduit : {e}"));
                    if let Some(a) = ahead.as_ref().filter(|_| tracked && !rom) {
                        a.known((pc, b.end, b.literals.clone().into(), h));
                    }
                    (f, bytes, b.end, b.literals, h)
                });
                self.code.ahead = ahead;
                let list = self.code.known.entry(pc).or_default();
                // Code sans cesse réécrit : les plus vieilles formes sont oubliées.
                if list.len() >= 64 {
                    list.remove(0);
                }
                list.push(Known { end, literals: literals.clone(), hash: h, f });
                if self.code.file.is_some() && self.code.saved.get().len() < 60_000 {
                    self.code.saved.add(|v| v.push(Arc::new((pc, end, literals.clone(), h, bytes))));
                }
                (f, end, literals)
            }
        };
        if tracked {
            self.code.live.insert(pc, f);
            c.table[Sh2::slot(pc)] = (pc, Some(f));
            if !rom {
                self.watch(pc, pc, end);
                for &(a, n) in &literals {
                    self.watch(pc, a, a.wrapping_add(n));
                }
            }
        }
        if pc >> 12 >= 0xC_0000 && pc >> 12 < 0xC_0010 {
            let mut r = vec![(pc, end)];
            r.extend(literals.iter().filter(|l| l.0 >> 29 == 6).map(|l| (l.0, l.0.wrapping_add(l.1))));
            c.own_code(pc, &r);
            c.table[Sh2::slot(pc)] = (pc, Some(f));
        }
        f
    }
    /// Le bloc `pc` dépend de `from..to` : écritures surveillées.
    fn watch(&mut self, pc: u32, from: u32, to: u32) {
        let mut a = from & !31;
        while a < to {
            if let Some((z, o, p)) = zone(a) {
                self.code.lines[z][(o >> 5) as usize] = 1;
                let page = p >> 12;
                let l = self.code.pages.entry(page).or_default();
                if l.last() != Some(&pc) && !l.contains(&pc) {
                    if l.is_empty() {
                        self.protect(page, true);
                    }
                    self.code.pages.get_mut(&page).unwrap().push(pc);
                }
            }
            a += 32;
        }
    }
    /// Écritures directes d'une page permises ou non.
    fn protect(&mut self, page: u32, on: bool) {
        for c in &mut self.cpus {
            for part in [0u32, 0x2_0000] {
                let i = (page | part) as usize;
                c.writes[i] = if on { 0 } else { c.reads[i] };
            }
        }
    }
    /// Du code a été réécrit dans la page physique de `a` : ses blocs sont oubliés.
    pub fn invalidate(&mut self, a: u32) {
        let Some((z, o, p)) = zone(a) else { return };
        self.code.invalidations += 1;
        let page = p >> 12;
        let Some(list) = self.code.pages.remove(&page) else { return };
        for pc in &list {
            self.code.live.remove(pc);
            for c in &mut self.cpus {
                let s = Sh2::slot(*pc);
                if c.table[s].0 == *pc {
                    c.table[s] = (1, None);
                }
            }
        }
        let first = (o >> 12 << 7) as usize;
        self.code.lines[z][first..first + 128].fill(0);
        self.protect(page, false);
        for c in &mut self.cpus {
            c.limit = 0;
        }
    }

    // --- Vérification ---

    /// Bloc exécuté puis comparé à l'interpréteur de référence (accès au matériel exclus).
    pub fn checked(&mut self, c: &mut Sh2, f: BlockFn) -> u32 {
        let (r0, pc0) = (c.r, c.pc);
        // Les 20 premiers passages de chaque bloc, puis un sur 97.
        let seen = self.seen.entry(pc0).or_insert(0);
        *seen += 1;
        if *seen > 20 && *seen % 97 != 0 {
            // SAFETY : bloc traduit pour ce processeur.
            return unsafe { f(c as *mut Sh2 as *mut u8) };
        }
        let mut bus = Shadow { sys: self, id: c.id, mem: HashMap::new(), log: Vec::new(), hw: false };
        let mut steps = Vec::new();
        {
            let mut m = Ref::new(&r0, pc0, &mut bus);
            let bound = c.limit as u32 + 400;
            for _ in 0..600 {
                let op = (m.bus.code(m.st.pc) as u32) << 8 | m.bus.code(m.st.pc.wrapping_add(1)) as u32;
                // TRAPA, instructions indéfinies et SLEEP : hors comparaison.
                if op & 0xFF00 == 0xC300 || !super::sh2::legal(op) || op == 0x1B {
                    break;
                }
                m.step();
                if m.bus.hw || m.cycles > bound {
                    break;
                }
                steps.push((m.cycles, m.st.pc, m.st.r, m.bus.log.len()));
            }
        }
        let log = bus.log;
        // SAFETY : bloc traduit pour ce processeur.
        let n = unsafe { f(c as *mut Sh2 as *mut u8) };
        let cyc = n & !recomp::IDLE;
        let ck = &mut self.check;
        ck.0 += 1;
        match steps.iter().find(|s| s.0 == cyc) {
            None => {
                if steps.last().is_none_or(|s| s.0 < cyc) {
                    ck.1 += 1;
                    return n;
                }
                ck.2 += 1;
                if ck.3.len() < 20 {
                    ck.3.push(format!("SH-2 {} bloc {pc0:08X} : {cyc} cycles absents de l'interpréteur", c.id));
                }
            }
            Some(s) => {
                let mut last: HashMap<u32, u8> = HashMap::new();
                for &(a, v) in &log[..s.3] {
                    last.insert(a, v);
                }
                let mem = last.iter().find(|(a, v)| self.code8(c.id, **a) != **v);
                if s.1 != c.pc || s.2[..26] != c.r[..26] || mem.is_some() {
                    let ck = &mut self.check;
                    ck.2 += 1;
                    if ck.3.len() < 20 {
                        ck.3.push(format!("SH-2 {} bloc {pc0:08X} : PC {:08X} contre {:08X}, {:X?} contre {:X?}, mémoire {mem:X?}", c.id, c.pc, s.1, &c.r[..26], &s.2[..26]));
                    }
                }
            }
        }
        n
    }
}

struct Shadow<'a> {
    sys: &'a Sys,
    id: usize,
    mem: HashMap<u32, u8>,
    log: Vec<(u32, u8)>,
    /// Accès au matériel : la suite n'est plus comparable.
    hw: bool,
}

impl Shadow<'_> {
    /// Adresse sans la partition (cache ou non).
    fn norm(&self, a: u32) -> u32 {
        if a >> 29 <= 1 {
            a & 0x1FFF_FFFF
        } else {
            a
        }
    }
    fn plain(&mut self, a: u32) -> bool {
        let ok = self.sys.cpus[self.id].reads[(a >> 12) as usize] != 0;
        self.hw |= !ok;
        ok
    }
}

impl RefBus for Shadow<'_> {
    fn read(&mut self, a: u32, n: u32) -> u32 {
        if !self.plain(a) {
            return 0;
        }
        (0..n).fold(0, |v, i| {
            let k = self.norm(a.wrapping_add(i));
            v << 8 | self.mem.get(&k).copied().unwrap_or_else(|| self.sys.code8(self.id, a.wrapping_add(i))) as u32
        })
    }
    fn write(&mut self, a: u32, v: u32, n: u32) {
        // Écritures en ROM (sans effet) : hors comparaison.
        if !self.plain(a) || a & 0x07FF_FFFF < 0x10_0000 && a >> 29 <= 1 {
            self.hw = true;
            return;
        }
        for i in 0..n {
            let k = self.norm(a.wrapping_add(i));
            let b = (v >> (8 * (n - 1 - i))) as u8;
            self.mem.insert(k, b);
            self.log.push((k, b));
        }
    }
    fn code(&mut self, a: u32) -> u8 {
        self.sys.code8(self.id, a)
    }
}

pub fn file(dir: Option<&std::path::Path>) -> Option<PathBuf> {
    dir.map(|d| d.join(format!("sh2-{}.bin", std::env::consts::ARCH)))
}
