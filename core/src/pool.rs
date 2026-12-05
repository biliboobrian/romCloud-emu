//! Fils persistants pour les boucles parallèles courtes (lissage d'une image) : créer des fils à chaque
//! image coûte plus que le travail lui-même sur un téléphone.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
}
// SAFETY : `f` reste valide tant que `run` n'a pas rendu la main, et `run` attend tous les fils.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.tasks {
                break;
            }
            // SAFETY : voir `Job`.
            unsafe { (*self.f)(i) };
        }
    }
}

#[derive(Default)]
struct State {
    job: Option<Arc<Job>>,
    serial: u64,
    active: usize,
}

struct Pool {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
    /// Un seul appel à la fois ; un appel pendant un autre (ou depuis un fil du groupe) se fait sur place.
    busy: Mutex<()>,
}

fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).clamp(1, 8) - 1;
        for _ in 0..n {
            let _ = std::thread::Builder::new().name("lissage".into()).spawn(|| {
                // Priorité relevée : de courtes rafales à chaque image, que le système laisserait sinon sur
                // les cœurs lents.
                #[cfg(target_os = "android")]
                // SAFETY : appel système sur le fil courant.
                unsafe {
                    libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, -8);
                }
                let p = pool();
                let mut seen = 0;
                loop {
                    let job = {
                        let mut s = p.state.lock().unwrap();
                        while s.job.is_none() || s.serial == seen {
                            s = p.start.wait(s).unwrap();
                        }
                        seen = s.serial;
                        s.active += 1;
                        s.job.clone().unwrap()
                    };
                    job.work();
                    let mut s = p.state.lock().unwrap();
                    s.active -= 1;
                    if s.active == 0 {
                        p.done.notify_all();
                    }
                }
            });
        }
        Pool { state: Mutex::default(), start: Condvar::new(), done: Condvar::new(), busy: Mutex::new(()) }
    })
}

/// Appelle `f(0)` à `f(tasks - 1)`, chacun une fois, répartis sur les fils du groupe et celui-ci ; rend la
/// main quand tous ont fini.
pub fn run(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    let p = pool();
    let Ok(_guard) = p.busy.try_lock() else {
        return (0..tasks).for_each(f);
    };
    // SAFETY : durée de vie effacée ; le travail est retiré et tous les fils attendus avant de rendre la main.
    let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
    let job = Arc::new(Job { f, tasks, next: AtomicUsize::new(0) });
    {
        let mut s = p.state.lock().unwrap();
        s.job = Some(job.clone());
        s.serial += 1;
    }
    p.start.notify_all();
    job.work();
    let mut s = p.state.lock().unwrap();
    s.job = None;
    while s.active != 0 {
        s = p.done.wait(s).unwrap();
    }
}

#[test]
fn every_task_once() {
    for tasks in [0usize, 1, 7, 1000] {
        let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..50 {
            run(tasks, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                // Appel imbriqué : fait sur place.
                run(2, &|_| {});
            });
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 50));
    }
}
