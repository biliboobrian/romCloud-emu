//! Fils persistants pour les boucles parallèles courtes (lissage d'une image) : créer des fils à chaque
//! image coûte plus que le travail lui-même sur un téléphone.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
    done: AtomicUsize,
}
// SAFETY : `f` n'est appelée que pour une tâche prise, et `run` attend la fin de toutes les tâches ; un fil
// réveillé après coup ne trouve plus de tâche et n'appelle rien.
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
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Pool {
    job: Mutex<Option<Arc<Job>>>,
    /// Numéro du dernier travail posé (lu sans verrou par les fils qui viennent de finir).
    serial: AtomicUsize,
    start: Condvar,
    /// Un seul appel à la fois ; un appel pendant un autre (ou depuis un fil du groupe) se fait sur place.
    busy: Mutex<()>,
}

/// Tours d'attente active d'un fil après un travail : les étapes d'une même image se suivent de près, et
/// un fil endormi met plus de temps à se réveiller qu'elles n'en demandent.
const SPIN: u32 = 20_000;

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
                    let mut spins = 0;
                    while p.serial.load(Ordering::Acquire) == seen && spins < SPIN {
                        std::hint::spin_loop();
                        spins += 1;
                    }
                    let job = {
                        let mut j = p.job.lock().unwrap();
                        while p.serial.load(Ordering::Acquire) == seen {
                            j = p.start.wait(j).unwrap();
                        }
                        seen = p.serial.load(Ordering::Acquire);
                        j.clone()
                    };
                    if let Some(job) = job {
                        job.work();
                    }
                }
            });
        }
        Pool { job: Mutex::new(None), serial: AtomicUsize::new(0), start: Condvar::new(), busy: Mutex::new(()) }
    })
}

/// Appelle `f(0)` à `f(tasks - 1)`, chacun une fois, répartis sur les fils du groupe et celui-ci ; rend la
/// main quand tous ont fini.
pub fn run(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    if tasks <= 1 {
        return (0..tasks).for_each(f);
    }
    let p = pool();
    let Ok(_guard) = p.busy.try_lock() else {
        return (0..tasks).for_each(f);
    };
    // SAFETY : durée de vie effacée ; toutes les tâches sont attendues avant de rendre la main.
    let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
    let job = Arc::new(Job { f, tasks, next: AtomicUsize::new(0), done: AtomicUsize::new(0) });
    {
        let mut j = p.job.lock().unwrap();
        *j = Some(job.clone());
        p.serial.fetch_add(1, Ordering::Release);
    }
    p.start.notify_all();
    job.work();
    // Tâches encore en cours sur d'autres fils : brèves.
    let mut spins = 0u32;
    while job.done.load(Ordering::Acquire) < tasks {
        spins += 1;
        if spins % 64 == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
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
