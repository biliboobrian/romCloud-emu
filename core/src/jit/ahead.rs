//! Traduction d'avance, commune aux consoles : les régions que le jeu peut atteindre depuis celle qu'il vient de
//! découvrir, puis les fonctions trouvées dans la mémoire, sont traduites par d'autres fils (Ridge Racer 2 :
//! 11 000 régions et 7 s de traduction au premier lancement, par arrêts allant jusqu'à 0,7 s).
//!
//! Ces fils lisent le code dans la mémoire de la console pendant qu'elle tourne. Aucun effet sur elle : une région
//! n'est prise que si le contenu traduit est celui que le fil principal lit au moment de s'en servir.
use std::cell::RefCell;
use std::collections::VecDeque;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

use super::MixMap;

/// Suite de régions explorée au-delà de celle que le jeu demande ; le rang suivant est celui des fonctions
/// trouvées dans la mémoire.
const REACH: usize = 12;
const FOUND: usize = REACH + 1;
/// Octets de code prêt gardés au plus.
const MAX_BYTES: usize = 48 << 20;
/// Morceau de mémoire où l'on cherche des fonctions.
pub const STEP: u32 = 64 << 10;

/// Processeur dont le code est traduit.
pub trait Guest: Send + Sync + 'static {
    /// Adresse et mode.
    type At: Copy + Eq + Hash + Send;
    /// Région : adresse, mode et contenu.
    type Key: Clone + Eq + Hash + Send;
    type Region;
    /// Mémoire privée d'un fil.
    type Own;
    fn own(&self) -> Self::Own;
    /// Région reconnue à cette adresse, et les adresses où elle mène.
    fn find(&self, own: &mut Self::Own, at: Self::At) -> Option<(Self::Key, Self::Region, Vec<Self::At>)>;
    fn emit(&self, own: &mut Self::Own, at: Self::At, region: Self::Region) -> Option<Vec<u8>>;
    /// Nombre de morceaux de `STEP` octets où chercher.
    fn steps(&self) -> u32;
    /// Débuts de fonctions d'un morceau.
    fn scan(&self, step: u32) -> Vec<Self::At>;
}

enum State {
    /// Traduite par le fil principal, ou d'une partie précédente.
    Known,
    Busy,
    Ready(Vec<u8>),
}

struct Inner<G: Guest> {
    state: MixMap<G::Key, State>,
    /// Adresses à explorer, par éloignement.
    queue: Vec<VecDeque<G::At>>,
    /// Régions explorées, et leur éloignement.
    seen: MixMap<G::At, (G::Key, usize)>,
    bytes: usize,
    /// Lecture de la mémoire : morceau suivant, morceaux restants.
    at: u32,
    left: u32,
    stop: bool,
}

struct Shared<G: Guest> {
    m: Mutex<Inner<G>>,
    work: Condvar,
    done: Condvar,
    g: G,
}

pub struct Ahead<G: Guest> {
    s: Arc<Shared<G>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// Régions prises toutes prêtes, attendues, traduites sur place (essais).
    pub stats: [u64; 3],
}

impl<G: Guest> Ahead<G> {
    /// `known` : régions déjà traduites. La mémoire que lit `g` reste en place tant que la valeur rendue existe.
    /// JIT_AHEAD=0 : rien n'est traduit d'avance.
    pub fn new(g: G, known: impl Iterator<Item = G::Key>) -> Option<Ahead<G>> {
        if std::env::var("JIT_AHEAD").as_deref() == Ok("0") {
            return None;
        }
        let inner = Inner { state: known.map(|k| (k, State::Known)).collect(), queue: vec![VecDeque::new(); FOUND + 1], seen: MixMap::default(), bytes: 0, at: 0, left: 0, stop: false };
        let s = Arc::new(Shared { m: Mutex::new(inner), work: Condvar::new(), done: Condvar::new(), g });
        // (Téléphones : des cœurs restent au dessin et au son.)
        let n = std::thread::available_parallelism().map_or(2, |n| n.get());
        let n = if n > 8 { (n / 3).min(6) } else { (n / 2).clamp(1, 3) };
        let threads = (0..n)
            .filter_map(|_| {
                let s = s.clone();
                std::thread::Builder::new().name("traduction".into()).spawn(move || work(&s)).ok()
            })
            .collect();
        Some(Ahead { s, threads, stats: [0; 3] })
    }
    pub fn guest(&self) -> &G {
        &self.s.g
    }

    /// Programme du jeu chargé : toute la mémoire est lue, depuis son entrée.
    pub fn kick(&self, at: G::At) {
        let mut g = self.s.m.lock().unwrap();
        g.queue[0].push_back(at);
        (g.at, g.left) = (0, self.s.g.steps());
        self.s.work.notify_all();
    }

    /// Région que le jeu demande : son code s'il est prêt (attendu s'il est en cours) ; None : à traduire par
    /// l'appelant. La suite est explorée depuis `at`.
    pub fn take(&mut self, at: G::At, key: &G::Key) -> Option<Vec<u8>> {
        let mut g = self.s.m.lock().unwrap();
        g.queue[0].push_front(at);
        g.left = (g.left + 2).min(self.s.g.steps());
        self.s.work.notify_all();
        let mut waited = 0;
        while let Some(State::Busy) = g.state.get(key) {
            waited = 1;
            g = self.s.done.wait(g).unwrap();
        }
        match g.state.insert(key.clone(), State::Known) {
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
    /// Comme `take`, pour une région dont l'étendue n'est connue qu'une fois traduite : `fits` dit si le contenu
    /// exploré à l'une de ces adresses est celui de la mémoire. La suite est explorée depuis la première.
    pub fn take_if(&mut self, at: &[G::At], fits: impl Fn(&G::Key) -> bool) -> Option<(G::Key, Vec<u8>)> {
        for a in at {
            let seen = self.s.m.lock().unwrap().seen.get(a).map(|e| e.0.clone());
            if let Some(k) = seen.filter(|k| fits(k)) {
                return self.take(at[0], &k).map(|b| (k, b));
            }
        }
        self.stats[2] += 1;
        let mut g = self.s.m.lock().unwrap();
        g.queue[0].push_front(at[0]);
        g.left = (g.left + 2).min(self.s.g.steps());
        self.s.work.notify_all();
        None
    }
    /// Région traduite par l'appelant.
    pub fn known(&self, key: G::Key) {
        self.s.m.lock().unwrap().state.entry(key).or_insert(State::Known);
    }
}

impl<G: Guest> Drop for Ahead<G> {
    fn drop(&mut self) {
        self.s.m.lock().unwrap().stop = true;
        self.s.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work<G: Guest>(s: &Shared<G>) {
    let mut own = s.g.own();
    let mut g = s.m.lock().unwrap();
    while !g.stop {
        let full = g.bytes > MAX_BYTES;
        let Some((far, at)) = g.queue.iter_mut().enumerate().find_map(|(i, q)| if full { None } else { Some((i, q.pop_front()?)) }) else {
            if g.left == 0 || full {
                g = s.work.wait(g).unwrap();
                continue;
            }
            // Plus rien à suivre : fonctions pas encore appelées, pour celles que le jeu appelle par des tables.
            let at = g.at;
            g.left -= 1;
            g.at = if at + 1 >= s.g.steps() { 0 } else { at + 1 };
            drop(g);
            let found = s.g.scan(at);
            g = s.m.lock().unwrap();
            g.queue[FOUND].extend(found);
            continue;
        };
        drop(g);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| one(s, &mut own, at, far)));
        g = s.m.lock().unwrap();
    }
}

/// Une région : reconnue, ses suites demandées, et traduite si elle ne l'est pas déjà.
fn one<G: Guest>(s: &Shared<G>, own: &mut G::Own, at: G::At, far: usize) -> Option<()> {
    let (key, region, next) = s.g.find(own, at)?;
    {
        let mut g = s.m.lock().unwrap();
        if g.seen.get(&at).is_some_and(|e| e.0 == key && e.1 <= far) {
            return None;
        }
        g.seen.insert(at, (key.clone(), far));
        // (Les fonctions trouvées dans la mémoire suivent toutes leurs suites au même rang.)
        let to = if far >= REACH { FOUND } else { far + 1 };
        if far != REACH {
            g.queue[to].extend(next);
            s.work.notify_one();
        }
        if g.state.contains_key(&key) {
            return None;
        }
        g.state.insert(key.clone(), State::Busy);
    }
    let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.g.emit(own, at, region)));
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

/// Mémoire de la console, qui peut changer à tout moment : lue mot par mot, en une fois.
#[derive(Clone, Copy)]
pub struct Live {
    ptr: *const u8,
    pub len: u32,
}
// SAFETY : seulement lue, par des fils arrêtés avant la fin de la mémoire (`Live::new`).
unsafe impl Send for Live {}
unsafe impl Sync for Live {}
impl Live {
    /// # Safety
    /// `len` octets lisibles à `ptr` (aligné sur 4) tant que la valeur rendue est utilisée.
    pub unsafe fn new(ptr: *const u8, len: u32) -> Live {
        assert!(ptr as usize & 3 == 0);
        Live { ptr, len: len & !3 }
    }
    /// Mot aligné qui contient l'octet `at` (petit-boutiste).
    #[inline]
    pub fn word(&self, at: u32) -> Option<u32> {
        // SAFETY : dans la mémoire, aligné.
        (at < self.len).then(|| u32::from_le(unsafe { (*(self.ptr.add((at & !3) as usize) as *const AtomicU32)).load(Relaxed) }))
    }
}

/// Lectures d'une région : un mot relu garde sa première valeur, pour que la reconnaissance et la traduction voient
/// le même code.
#[derive(Default)]
pub struct Memo(RefCell<MixMap<u32, u32>>);
impl Memo {
    pub fn clear(&self) {
        self.0.borrow_mut().clear();
    }
    pub fn word(&self, m: &Live, at: u32) -> Option<u32> {
        if let Some(&v) = self.0.borrow().get(&(at >> 2)) {
            return Some(v);
        }
        let v = m.word(at)?;
        self.0.borrow_mut().insert(at >> 2, v);
        Some(v)
    }
    pub fn half(&self, m: &Live, at: u32) -> Option<u16> {
        self.word(m, at).map(|w| (w >> (8 * (at & 2))) as u16)
    }
    pub fn byte(&self, m: &Live, at: u32) -> Option<u8> {
        self.word(m, at).map(|w| (w >> (8 * (at & 3))) as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Régions d'un mot, dont la valeur est l'adresse de la suivante.
    struct Toy(Live);
    impl Guest for Toy {
        type At = u32;
        type Key = (u32, u32);
        type Region = u32;
        type Own = Memo;
        fn own(&self) -> Memo {
            Memo::default()
        }
        fn find(&self, own: &mut Memo, at: u32) -> Option<((u32, u32), u32, Vec<u32>)> {
            own.clear();
            let w = own.word(&self.0, at)?;
            Some(((at, w), w, vec![w]))
        }
        fn emit(&self, _: &mut Memo, _: u32, w: u32) -> Option<Vec<u8>> {
            Some(w.to_le_bytes().to_vec())
        }
        fn steps(&self) -> u32 {
            1
        }
        fn scan(&self, _: u32) -> Vec<u32> {
            vec![400]
        }
    }

    #[test]
    fn follows_and_checks_content() {
        let mut ram = vec![0u32; 128];
        for i in 0..20 {
            ram[i] = 4 * (i as u32 + 1);
        }
        ram[100] = 404;
        ram[101] = 999_999;
        let mut a = Ahead::new(Toy(unsafe { Live::new(ram.as_ptr() as *const u8, 512) }), [(0, 4)].into_iter()).unwrap();
        a.kick(0);
        std::thread::sleep(std::time::Duration::from_millis(300));
        // Déjà connue ; suites prêtes ; autre contenu refusé ; trouvées par la lecture de la mémoire.
        assert_eq!(a.take(0, &(0, 4)), None);
        assert_eq!(a.take(8, &(8, 12)), Some(vec![12, 0, 0, 0]));
        assert_eq!(a.take(12, &(12, 17)), None);
        assert_eq!(a.take_if(&[17, 16], |k| k.1 == 20).map(|x| x.1), Some(vec![20, 0, 0, 0]));
        assert!(a.take_if(&[20], |_| false).is_none());
        assert!(a.take(404, &(404, 999_999)).is_some());
        // Une région prise n'est plus à prendre.
        assert_eq!(a.take(8, &(8, 12)), None);
    }
}
