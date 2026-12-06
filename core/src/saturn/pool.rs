//! Petit groupe de fils : `run(n, f)` appelle `f(0..n)` réparti, et rend la main quand tout est fait.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

struct State {
    /// Travail en cours : fonction (adresse d'une référence), nombre, numéro.
    job: Option<(usize, usize)>,
    n: usize,
    epoch: u64,
    /// Fils encore dans le travail.
    inside: usize,
    quit: bool,
}

struct Shared {
    st: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    next: AtomicUsize,
}

pub struct Pool {
    s: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// Références de fonctions passées par leurs deux mots.
type Job<'a> = &'a (dyn Fn(usize) + Sync);

impl Pool {
    pub fn new() -> Pool {
        let s = Arc::new(Shared { st: Mutex::new(State { job: None, n: 0, epoch: 0, inside: 0, quit: false }), wake: Condvar::new(), done: Condvar::new(), next: AtomicUsize::new(0) });
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Téléphone : des fils seulement s'ils peuvent être tenus sur les cœurs rapides. Mesuré (Snapdragon
        // 865, Sega Rally) : 6,6 × la vitesse réelle sans fil, 7,6 avec trois fils sur les cœurs rapides,
        // 4,8 quand le système les place où il veut (réveils, petits cœurs).
        let default = if cfg!(target_os = "android") { crate::pool::fast_count().saturating_sub(1).min(3) } else { cores.saturating_sub(1).min(3) };
        let want = std::env::var("SATURN_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let mut threads = Vec::new();
        for _ in 0..want {
            let s = s.clone();
            if let Ok(t) = std::thread::Builder::new().name("vdp2".into()).spawn(move || worker(&s)) {
                threads.push(t);
            }
        }
        Pool { s, threads }
    }
    pub fn run(&self, n: usize, f: Job) {
        if n <= 6 || self.threads.is_empty() {
            (0..n).for_each(f);
            return;
        }
        // SAFETY : la référence n'est utilisée que pendant cet appel (attente de `inside` ci-dessous).
        let raw: (usize, usize) = unsafe { std::mem::transmute::<Job, (usize, usize)>(f) };
        {
            let mut st = self.s.st.lock().unwrap();
            self.s.next.store(0, Ordering::Relaxed);
            st.job = Some(raw);
            st.n = n;
            st.epoch += 1;
            self.s.wake.notify_all();
        }
        loop {
            let i = self.s.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        let mut st = self.s.st.lock().unwrap();
        st.job = None;
        while st.inside > 0 {
            st = self.s.done.wait(st).unwrap();
        }
    }
}

fn worker(s: &Shared) {
    crate::pool::worker_thread();
    let mut seen = 0;
    loop {
        let (raw, n);
        {
            let mut st = s.st.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if st.epoch != seen {
                    seen = st.epoch;
                    if let Some(j) = st.job {
                        raw = j;
                        n = st.n;
                        st.inside += 1;
                        break;
                    }
                }
                st = s.wake.wait(st).unwrap();
            }
        }
        // SAFETY : voir `Pool::run`.
        let f: Job = unsafe { std::mem::transmute::<(usize, usize), Job>(raw) };
        loop {
            let i = s.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        let mut st = s.st.lock().unwrap();
        st.inside -= 1;
        if st.inside == 0 {
            s.done.notify_all();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.s.st.lock().unwrap().quit = true;
        self.s.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
