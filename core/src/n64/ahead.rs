//! Traduction d'avance : quand du code nouveau arrive, les blocs que le jeu peut atteindre ensuite (sauts,
//! appels, retours) sont traduits par d'autres fils pendant que le fil principal traduit celui qu'il lui faut.
//! OoT en découvre 3 000 en une image : 0,85 s d'arrêt quand un seul fil les traduisait.
//!
//! Aucun effet sur la console : un bloc n'est pris que si ses mots sont exactement ceux de la mémoire.
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

use cranelift_codegen::isa::OwnedTargetIsa;

use super::{recomp, rsp_recomp};

type Map<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<crate::jit::MixHasher>>;

/// Suite de blocs explorée au-delà d'un bloc rencontré.
pub const REACH: u8 = 16;
/// Rangs de la file : les suites, puis les fonctions trouvées dans la mémoire.
pub const DEPTH: u8 = REACH + 1;
/// Blocs en attente et code gardé (octets) au plus.
const MAX_QUEUE: usize = 20_000;
const MAX_BYTES: usize = 48 << 20;

/// Genre de bloc (mode de la FPU ou RSP) et adresse ; empreinte de ses mots.
pub type Key = (u64, u64);

pub fn vr_tag(va: u32, fr: bool) -> u64 {
    va as u64 | (fr as u64) << 32
}
pub fn rsp_tag(pc: u32) -> u64 {
    pc as u64 | 1 << 33
}

pub fn key(tag: u64, words: &[u32]) -> Key {
    let h = words.iter().fold(tag, |h, &w| (h.rotate_left(23) ^ w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (tag, h)
}

/// Bloc traduit : code, et longueur (octets de code du jeu pour le VR4300, instructions pour le RSP).
pub struct Done {
    words: Vec<u32>,
    pub bytes: Vec<u8>,
    pub len: u32,
}

enum State {
    /// Demandé, avec sa place dans la file.
    Queued(u8),
    Busy,
    Ready(Done),
}

#[derive(Default)]
struct Inner {
    state: Map<Key, State>,
    /// Par éloignement du code en cours (les plus proches d'abord) ; les derniers demandés en tête.
    queue: Vec<VecDeque<(Key, Vec<u32>)>>,
    queued: usize,
    bytes: usize,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    m: Mutex<Inner>,
    work: Condvar,
    done: Condvar,
}

pub struct Ahead {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Adresses du VR4300 déjà explorées : empreinte des mots, profondeur qu'il restait.
    visited: Map<u64, (u64, u8)>,
    /// Exploration laissée pour plus tard (reprise à chaque image).
    pub later: VecDeque<(u32, u8)>,
    /// Fonctions trouvées dans la mémoire (voir `N64::sweep`) : à explorer, déjà vues, où en est la lecture,
    /// octets qu'il reste à lire.
    pub found: VecDeque<u32>,
    seen: Map<u64, u64>,
    pub sweep_at: usize,
    pub sweep_left: usize,
    /// Blocs pris tout prêts, attendus, non prévus, prévus mais pas encore traduits (essais).
    pub stats: [u64; 4],
}

impl Ahead {
    pub fn new(isa: &OwnedTargetIsa) -> Ahead {
        let shared = Arc::new(Shared::default());
        shared.m.lock().unwrap().queue.resize_with(DEPTH as usize + 1, VecDeque::new);
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 3);
        let threads = (0..n)
            .filter_map(|_| {
                let (s, isa) = (shared.clone(), isa.clone());
                std::thread::Builder::new().name("traduction n64".into()).spawn(move || work(&s, &isa)).ok()
            })
            .collect();
        Ahead { shared, threads, visited: Map::default(), later: VecDeque::new(), found: VecDeque::new(), seen: Map::default(), sweep_at: 0, sweep_left: 0, stats: [0; 4] }
    }

    /// Bloc déjà traduit d'avance (attendu s'il est en cours) ; None : à traduire par l'appelant.
    pub fn take(&mut self, key: Key, words: &[u32]) -> Option<Done> {
        let mut g = self.shared.m.lock().unwrap();
        let mut waited = false;
        while let Some(State::Busy) = g.state.get(&key) {
            waited = true;
            g = self.shared.done.wait(g).unwrap();
        }
        let (got, how) = match g.state.remove(&key) {
            Some(State::Ready(d)) => {
                g.bytes -= d.bytes.len();
                ((d.words == words).then_some(d), waited as usize)
            }
            s => (None, 2 + s.is_some() as usize),
        };
        self.stats[how] += 1;
        got
    }

    /// Blocs à traduire, avec leur éloignement (0 : suite directe du code en cours), les plus proches d'abord.
    pub fn submit(&mut self, jobs: Vec<(u8, Key, Vec<u32>)>) {
        if jobs.is_empty() {
            return;
        }
        let mut g = self.shared.m.lock().unwrap();
        if g.bytes > MAX_BYTES {
            g.state.retain(|_, s| !matches!(s, State::Ready(_)));
            g.bytes = 0;
        }
        let mut new = 0;
        for (far, k, words) in jobs.into_iter().rev() {
            let far = far.min(DEPTH);
            // (Déjà demandé mais plus loin : remis plus près, l'ancienne demande sera sautée.)
            let wanted = match g.state.get(&k) {
                None => true,
                Some(State::Queued(f)) => *f > far,
                _ => false,
            };
            if !wanted || g.queued >= MAX_QUEUE {
                continue;
            }
            g.state.insert(k, State::Queued(far));
            g.queue[far as usize].push_front((k, words));
            g.queued += 1;
            new += 1;
        }
        drop(g);
        for _ in 0..new.min(self.threads.len()) {
            self.shared.work.notify_one();
        }
    }

    /// Comme `visit`, pour les fonctions trouvées dans la mémoire.
    pub fn see(&mut self, k: Key) -> bool {
        self.seen.insert(k.0, k.1) != Some(k.1)
    }

    /// Blocs en attente.
    pub fn waiting(&self) -> usize {
        self.shared.m.lock().unwrap().queued
    }

    /// À explorer : pas encore vu avec ces mots à cette profondeur.
    pub fn visit(&mut self, k: Key, depth: u8) -> bool {
        let v = self.visited.entry(k.0).or_insert((!k.1, 0));
        if v.0 == k.1 && v.1 >= depth {
            return false;
        }
        *v = (k.1, depth);
        true
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.shared.m.lock().unwrap().stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work(s: &Shared, isa: &OwnedTargetIsa) {
    let mut g = s.m.lock().unwrap();
    loop {
        if g.stop {
            return;
        }
        let Some((k, words)) = g.queue.iter_mut().find_map(|q| q.pop_front()) else {
            g = s.work.wait(g).unwrap();
            continue;
        };
        g.queued -= 1;
        // Pris entre-temps par le fil principal : plus rien à faire.
        if !matches!(g.state.get(&k), Some(State::Queued(_))) {
            continue;
        }
        g.state.insert(k, State::Busy);
        drop(g);
        // (Un échec, même brutal, rend le bloc au fil principal, qui attend peut-être.)
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| translate(isa, k.0, &words))).ok().flatten();
        g = s.m.lock().unwrap();
        match r {
            Some((bytes, len)) => {
                g.bytes += bytes.len();
                g.state.insert(k, State::Ready(Done { words, bytes, len }));
            }
            None => drop(g.state.remove(&k)),
        }
        s.done.notify_all();
    }
}

fn translate(isa: &OwnedTargetIsa, tag: u64, words: &[u32]) -> Option<(Vec<u8>, u32)> {
    // Un mot lu hors du bloc relevé : le relevé ne suffit pas, bloc abandonné.
    let out = std::cell::Cell::new(false);
    let word = |i: usize| {
        words.get(i).copied().unwrap_or_else(|| {
            out.set(true);
            0
        })
    };
    let (func, len) = if tag >> 33 & 1 != 0 {
        let pc = tag as u32;
        let b = rsp_recomp::build(&**isa, &|a| word((a.wrapping_sub(pc) & 0xFFC) as usize >> 2), pc, rsp_recomp::MAX_INSTRUCTIONS);
        (b.func, b.instructions as u32)
    } else {
        let start = tag as u32 as i32 as i64 as u64;
        let b = recomp::build(&**isa, &|a| word(a.wrapping_sub(start) as usize >> 2), start, recomp::MAX_INSTRUCTIONS, tag >> 32 & 1 != 0);
        (b.func, b.end.wrapping_sub(start) as u32)
    };
    if out.get() {
        return None;
    }
    crate::jit::emit(&**isa, func).ok().map(|b| (b, len))
}

/// Mots du bloc du VR4300 qui commence en `va` (créneau de retard compris) et adresses où il peut mener ;
/// mêmes fins de bloc que `recomp::build`.
pub fn scan_vr(code: &dyn Fn(u32) -> u32, va: u32) -> (Vec<u32>, [Option<u32>; 2]) {
    let mut w = Vec::with_capacity(16);
    let mut pc = va;
    loop {
        if w.len() >= recomp::MAX_INSTRUCTIONS || (!w.is_empty() && pc & 0xFFF == 0) {
            return (w, [Some(pc), None]);
        }
        let op = code(pc);
        let next = pc.wrapping_add(4);
        if recomp::is_branch(op) {
            if pc & 0xFFF == 0xFFC && !w.is_empty() {
                w.push(op);
                return (w, [Some(pc), None]);
            }
            w.push(op);
            w.push(code(next));
            return (w, targets(op, pc, (next & 0xF000_0000) | (op & 0x03FF_FFFF) << 2));
        }
        w.push(op);
        match op >> 26 {
            // SYSCALL, BREAK, ERET : la suite n'est pas connue.
            0 if matches!(op & 63, 12 | 13) => return (w, [None; 2]),
            16 => return (w, [(op >> 25 & 1 == 0 || op & 63 != 24).then_some(next), None]),
            _ => pc = next,
        }
    }
}

/// Comme `scan_vr`, pour le RSP.
pub fn scan_rsp(code: &dyn Fn(u32) -> u32, start: u32) -> (Vec<u32>, [Option<u32>; 2]) {
    let mut w = Vec::with_capacity(16);
    let mut pc = start & 0xFFC;
    loop {
        if w.len() >= rsp_recomp::MAX_INSTRUCTIONS || (!w.is_empty() && pc == 0) {
            return (w, [Some(pc), None]);
        }
        let op = code(pc);
        let next = (pc + 4) & 0xFFC;
        w.push(op);
        if rsp_recomp::is_branch(op) {
            w.push(code(next));
            return (w, targets(op, pc, op << 2).map(|t| t.map(|t| t & 0xFFC)));
        }
        match op >> 26 {
            0 if op & 63 == 13 => return (w, [None; 2]),
            16 if (op >> 21) & 31 == 4 => return (w, [Some(next), None]),
            _ => pc = next,
        }
    }
}

/// Suites d'un saut : sa cible si elle est connue (`far` pour J et JAL), et l'instruction après le créneau
/// s'il n'est pas toujours pris ou si c'est un appel.
fn targets(op: u32, pc: u32, far: u32) -> [Option<u32>; 2] {
    let after = Some(pc.wrapping_add(8));
    match op >> 26 {
        0 => [None, if op & 63 == 9 { after } else { None }],
        2 => [Some(far), None],
        3 => [Some(far), after],
        _ => {
            let t = pc.wrapping_add(4).wrapping_add((op as u16 as i16 as i32 as u32) << 2);
            // BEQ d'un registre avec lui-même : toujours pris.
            let always = op >> 26 == 4 && (op >> 21) & 31 == (op >> 16) & 31;
            [Some(t), if always { None } else { after }]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocs au hasard : traduits d'avance, ils donnent le même code que traduits sur place.
    #[test]
    fn meme_code() {
        let isa = crate::jit::make_isa_opt("none").unwrap();
        let mut x = 0x2545_F491u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut a = Ahead::new(&isa);
        let mut jobs = Vec::new();
        for n in 0..400u32 {
            let mem: Vec<u32> = (0..1024).map(|_| if rnd() % 5 == 0 { rnd() % 0x2000_0000 } else { 0x2400_0000 | rnd() % 0x0400_0000 }).collect();
            let (rsp, at) = (n % 4 == 0, (rnd() % 1024) * 4);
            let code = |a: u32| mem[(a as usize >> 2) & 1023];
            let (tag, w) = if rsp { (rsp_tag(at), scan_rsp(&code, at).0) } else { (vr_tag(0x8010_0000 + at, n % 2 == 0), scan_vr(&code, 0x8010_0000 + at).0) };
            let want = if rsp {
                crate::jit::emit(&*isa, rsp_recomp::build(&*isa, &code, at, rsp_recomp::MAX_INSTRUCTIONS).func)
            } else {
                crate::jit::emit(&*isa, recomp::build(&*isa, &|a| code(a as u32), tag as u32 as i32 as i64 as u64, recomp::MAX_INSTRUCTIONS, n % 2 == 0).func)
            };
            jobs.push((key(tag, &w), w, want.unwrap()));
        }
        a.submit(jobs.iter().enumerate().map(|(i, j)| (i as u8, j.0, j.1.clone())).collect());
        while a.shared.m.lock().unwrap().queued > 0 {
            std::thread::yield_now();
        }
        for (k, w, want) in &jobs {
            assert_eq!(&a.take(*k, w).expect("bloc traduit d'avance").bytes, want, "{k:X?}");
        }
    }
}
