//! Code traduit gardé sur disque : écrit aussi en cours de partie, par un autre fil, pour qu'un arrêt brutal
//! ne le perde pas.
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// Écrit après ce temps sans ajout…
const QUIET: Duration = Duration::from_secs(3);
/// … ou ce temps après le premier ajout.
const LONGEST: Duration = Duration::from_secs(30);

#[derive(Default)]
struct State {
    /// Premier et dernier ajouts pas encore écrits.
    at: Option<(Instant, Instant)>,
    added: u64,
    written: u64,
    /// Un fil attend le moment d'écrire.
    waiting: bool,
}

type Encode<T> = Box<dyn Fn(&T) -> Vec<u8> + Send + Sync>;

struct Inner<T> {
    data: Mutex<T>,
    state: Mutex<State>,
    /// Une seule écriture à la fois.
    file: Mutex<()>,
    path: Option<PathBuf>,
    encode: Encode<T>,
}

/// Données `T` d'un fichier. `T` doit se copier vite : le code y est partagé (`Arc<[u8]>`).
pub struct Kept<T>(Arc<Inner<T>>);

impl<T: Clone + Send + 'static> Kept<T> {
    /// `path` absent : rien n'est écrit.
    pub fn new(path: Option<PathBuf>, data: T, encode: impl Fn(&T) -> Vec<u8> + Send + Sync + 'static) -> Kept<T> {
        Kept(Arc::new(Inner { data: Mutex::new(data), state: Mutex::default(), file: Mutex::new(()), path, encode: Box::new(encode) }))
    }
    /// Accès sans rien à écrire (relecture du fichier, recherche).
    pub fn get(&self) -> MutexGuard<'_, T> {
        self.0.data.lock().unwrap()
    }
    /// Ajout, écrit un peu plus tard.
    pub fn add(&self, f: impl FnOnce(&mut T)) {
        self.add_after(f, QUIET, LONGEST);
    }
    fn add_after(&self, f: impl FnOnce(&mut T), quiet: Duration, longest: Duration) {
        f(&mut self.get());
        if self.0.path.is_none() {
            return;
        }
        let mut s = self.0.state.lock().unwrap();
        let now = Instant::now();
        s.at = Some((s.at.map_or(now, |t| t.0), now));
        s.added += 1;
        if !s.waiting {
            let w = Arc::downgrade(&self.0);
            s.waiting = std::thread::Builder::new().name("cache code".into()).spawn(move || wait(w, quiet, longest)).is_ok();
        }
    }
    /// Écrit maintenant ce qui ne l'est pas encore (sortie du jeu).
    pub fn save(&self) {
        self.0.write();
    }
}

impl<T: Clone> Inner<T> {
    fn write(&self) {
        let Some(path) = &self.path else { return };
        let _one = self.file.lock().unwrap();
        let n = {
            let mut s = self.state.lock().unwrap();
            if s.added == s.written {
                return;
            }
            s.at = None;
            s.added
        };
        let data = self.data.lock().unwrap().clone();
        let out = (self.encode)(&data);
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, out).is_ok() && std::fs::rename(&tmp, path).is_ok() {
            self.state.lock().unwrap().written = n;
        }
    }
}

fn wait<T: Clone>(w: Weak<Inner<T>>, quiet: Duration, longest: Duration) {
    loop {
        std::thread::sleep(quiet / 3);
        // Jeu fermé : il a écrit lui-même.
        let Some(k) = w.upgrade() else { return };
        let due = {
            let mut s = k.state.lock().unwrap();
            match s.at {
                Some((first, last)) => last.elapsed() >= quiet || first.elapsed() >= longest,
                None => {
                    s.waiting = false;
                    return;
                }
            }
        };
        if due {
            k.write();
        }
    }
}

/// Régions d'après leur adresse et l'empreinte de leur contenu.
pub type CodeMap = HashMap<(u32, u64), Arc<[u8]>>;

/// Fichier d'une `CodeMap` : version, puis adresse, empreinte, longueur et code de chaque région.
pub fn code_map(path: Option<PathBuf>, version: u64) -> Kept<CodeMap> {
    Kept::new(path, CodeMap::new(), move |m| {
        let mut out = version.to_le_bytes().to_vec();
        for ((pc, h), b) in m {
            out.extend_from_slice(&pc.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_during_the_game() {
        let dir = std::env::temp_dir().join(format!("kept-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.bin");
        let k = Kept::new(Some(p.clone()), Vec::<u8>::new(), |v| v.clone());
        let (q, l) = (Duration::from_millis(60), Duration::from_millis(400));
        k.add_after(|v| v.push(1), q, l);
        assert!(!p.exists());
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(std::fs::read(&p).unwrap(), [1]);
        // Le fil s'est arrêté ; un nouvel ajout le relance.
        k.add_after(|v| v.push(2), q, l);
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(std::fs::read(&p).unwrap(), [1, 2]);
        // Sortie : écrit tout de suite ; rien de neuf, rien d'écrit.
        k.add(|v| v.push(3));
        k.save();
        assert_eq!(std::fs::read(&p).unwrap(), [1, 2, 3]);
        std::fs::remove_file(&p).unwrap();
        k.save();
        assert!(!p.exists());
        drop(k);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
