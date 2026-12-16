//! Traduction d'avance : les régions que le jeu peut atteindre depuis celle qu'il vient de découvrir, puis les
//! fonctions trouvées dans la mémoire, sont traduites par d'autres fils (Ridge Racer 2 : 11 000 régions et 7 s
//! de traduction au premier lancement, par arrêts allant jusqu'à 0,7 s).
//!
//! Ces fils recopient le code depuis la mémoire de la console pendant qu'elle tourne. Aucun effet sur elle : une
//! région n'est prise que si son empreinte est celle que le fil principal calcule au moment de s'en servir.
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

use cranelift_codegen::isa::OwnedTargetIsa;

use super::cpu::{Mem, RAM_BASE};
use super::recomp::{self, Mode};

type Map<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<crate::jit::MixHasher>>;
/// Adresse et empreinte d'une région (voir `Engine::by_hash`).
pub type Key = (u32, u64);

/// Suite de régions explorée au-delà de celle que le jeu demande ; le rang suivant est celui des fonctions
/// trouvées dans la mémoire.
const REACH: usize = 12;
const FOUND: usize = REACH + 1;
/// Octets de code prêt gardés au plus.
const MAX_BYTES: usize = 48 << 20;
/// Début de la mémoire des programmes (avant : le système).
const USER: u32 = 0x80_0000;
const STEP: u32 = 64 << 10;

enum State {
    /// Traduite par le fil principal, ou d'une partie précédente.
    Known,
    Busy,
    Ready(Vec<u8>),
}

#[derive(Default)]
struct Inner {
    state: Map<Key, State>,
    /// (adresse, arrondi spécial de la FPU), par éloignement.
    queue: Vec<VecDeque<(u32, bool)>>,
    /// Régions explorées : empreinte, éloignement.
    seen: Map<(u32, u32), (u64, usize)>,
    bytes: usize,
    /// Lecture de la mémoire : où elle en est, octets qu'il reste à lire.
    at: u32,
    left: u32,
    stop: bool,
}

struct Shared {
    m: Mutex<Inner>,
    work: Condvar,
    done: Condvar,
    ram: *const u8,
    ram_size: u32,
    isa: OwnedTargetIsa,
}
// SAFETY : `ram` n'est lue que par les fils arrêtés dans `Ahead::drop`, avant la mémoire de la console.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

pub struct Ahead {
    s: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Régions prises toutes prêtes, attendues, traduites sur place (essais).
    pub stats: [u64; 3],
}

impl Ahead {
    /// `known` : régions déjà traduites.
    ///
    /// # Safety
    /// La mémoire de `mem` reste en place tant que la valeur rendue existe.
    pub unsafe fn new(isa: &OwnedTargetIsa, mem: &Mem, known: impl Iterator<Item = Key>) -> Ahead {
        let inner = Inner { state: known.map(|k| (k, State::Known)).collect(), queue: vec![VecDeque::new(); FOUND + 1], at: USER, ..Default::default() };
        let s = Arc::new(Shared { m: Mutex::new(inner), work: Condvar::new(), done: Condvar::new(), ram: mem.ram, ram_size: mem.ram_size, isa: isa.clone() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 3);
        let threads = (0..n)
            .filter_map(|_| {
                let s = s.clone();
                std::thread::Builder::new().name("traduction psp".into()).spawn(move || work(&s)).ok()
            })
            .collect();
        Ahead { s, threads, stats: [0; 3] }
    }

    /// Programme du jeu chargé : toute la mémoire est lue, depuis son entrée `pc`.
    pub fn kick(&self, pc: u32) {
        let mut g = self.s.m.lock().unwrap();
        g.queue[0].push_back((pc, false));
        (g.at, g.left) = (USER, self.s.ram_size);
        self.s.work.notify_all();
    }

    /// Région que le jeu demande : son code s'il est prêt (attendu s'il est en cours) ; None : à traduire par
    /// l'appelant. `next` : les adresses où elle mène.
    pub fn take(&mut self, key: Key, soft: bool, next: &[u32]) -> Option<Vec<u8>> {
        let mut g = self.s.m.lock().unwrap();
        for &pc in next.iter().rev() {
            g.queue[0].push_front((pc, soft));
        }
        g.left = (g.left + 2 * STEP).min(self.s.ram_size);
        self.s.work.notify_all();
        let mut waited = 0;
        while let Some(State::Busy) = g.state.get(&key) {
            waited = 1;
            g = self.s.done.wait(g).unwrap();
        }
        match g.state.insert(key, State::Known) {
            Some(State::Ready(b)) => {
                g.bytes -= b.len();
                self.stats[waited] += 1;
                Some(b)
            }
            _ => {
                self.stats[2] += 1;
                None
            }
        }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.s.m.lock().unwrap().stop = true;
        self.s.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Shared {
    /// Mot de la mémoire de la console, qui peut changer à tout moment.
    fn word(&self, at: u32) -> u32 {
        // SAFETY : dans la mémoire (vérifié par les appelants), alignée ; lecture en une fois.
        unsafe { (*(self.ram.add(at as usize) as *const AtomicU32)).load(Relaxed) }
    }
}

fn work(s: &Shared) {
    // Copie privée de la mémoire : seule la zone autour de la région en cours y est à jour.
    let mut own = vec![0u32; s.ram_size as usize / 4];
    let mem = Mem { ram: own.as_mut_ptr() as *mut u8, vram: std::ptr::null_mut(), scratch: std::ptr::null_mut(), ram_size: s.ram_size, pad: 0, watch: std::ptr::null() };
    let mut g = s.m.lock().unwrap();
    while !g.stop {
        let full = g.bytes > MAX_BYTES;
        let Some((far, (pc, soft))) = g.queue.iter_mut().enumerate().find_map(|(i, q)| if full { None } else { Some((i, q.pop_front()?)) }) else {
            if g.left == 0 || full {
                g = s.work.wait(g).unwrap();
                continue;
            }
            // Plus rien à suivre : fonctions pas encore appelées, d'après leur première instruction
            // (ADDIU SP, SP, -n), pour celles que le jeu appelle par des tables.
            let at = g.at;
            g.left = g.left.saturating_sub(STEP);
            g.at = if at + STEP >= s.ram_size { USER } else { at + STEP };
            drop(g);
            let found: Vec<_> = (at..(at + STEP).min(s.ram_size)).step_by(4).filter(|&a| s.word(a) & 0xFFFF_8007 == 0x27BD_8000).map(|a| (RAM_BASE + a, false)).collect();
            g = s.m.lock().unwrap();
            g.queue[FOUND].extend(found);
            continue;
        };
        drop(g);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(s, &mem, pc, soft, far)));
        g = s.m.lock().unwrap();
    }
}

/// Une région : reconnue, ses suites demandées, et traduite si elle ne l'est pas déjà.
fn one(s: &Shared, mem: &Mem, pc: u32, soft: bool, far: usize) -> Option<()> {
    let a = (pc & 0x3FFF_FFFF).wrapping_sub(RAM_BASE);
    if pc & 3 != 0 || a >= s.ram_size {
        return None;
    }
    // Tout ce que `discover` et `build` peuvent lire.
    let (lo, hi) = (a.saturating_sub(recomp::WINDOW + 16), (a + recomp::WINDOW + 4 * recomp::MAX_INSTRUCTIONS as u32 + 64).min(s.ram_size));
    for o in (lo..hi).step_by(4) {
        // SAFETY : copie privée de ce fil, de la taille de la mémoire de la console.
        unsafe { (mem.ram.add(o as usize) as *mut u32).write(s.word(o)) }
    }
    if mem.r32(pc) == 0 && mem.r32(pc + 4) == 0 {
        return None;
    }
    let mode = Mode { fpu_soft: soft, verify: false, ram_size: s.ram_size };
    let region = recomp::discover(mem, pc, mode);
    let key = (pc, region.hash);
    {
        let mut g = s.m.lock().unwrap();
        let e = g.seen.entry((pc, soft as u32)).or_insert((!region.hash, 0));
        if e.0 == region.hash && e.1 <= far {
            return None;
        }
        *e = (region.hash, far);
        // (Les fonctions trouvées dans la mémoire suivent toutes leurs suites au même rang.)
        let to = if far >= REACH { FOUND } else { far + 1 };
        if far != REACH {
            g.queue[to].extend(region.exits(mem).into_iter().map(|p| (p, soft)));
            s.work.notify_one();
        }
        if g.state.contains_key(&key) {
            return None;
        }
        g.state.insert(key, State::Busy);
    }
    let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::jit::emit(&*s.isa, recomp::build(&*s.isa, mem, &region, mode)).ok()));
    let mut g = s.m.lock().unwrap();
    match code {
        Ok(Some(b)) => {
            g.bytes += b.len();
            g.state.insert(key, State::Ready(b));
        }
        _ => drop(g.state.remove(&key)),
    }
    s.done.notify_all();
    Some(())
}
