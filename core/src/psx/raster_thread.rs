//! Dessin sur un fil à part : les commandes partent par paquets, dans l'ordre ; `sync` attend la fin de
//! tout ce qui est parti (lecture de la VRAM, image affichée). PSX_GPU_SYNC=1 : dessin sur place (essais).
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::raster::Raster;

const EXEC: u32 = 0;
const UPLOAD: u32 = 1;
const SKIP: u32 = 2;
/// Taille à partir de laquelle un paquet part sans attendre.
const BATCH: usize = 1024;

struct Shared {
    raster: Mutex<Raster>,
    done: Mutex<u64>,
    wake: Condvar,
}

pub struct RasterThread {
    shared: Arc<Shared>,
    tx: Option<Sender<Vec<u32>>>,
    buf: Vec<u32>,
    sent: u64,
}

fn play(r: &mut Raster, b: &[u32]) {
    let mut i = 0;
    while i < b.len() {
        let (kind, n) = (b[i] >> 28, (b[i] & 0xFFF_FFFF) as usize);
        let d = &b[i + 1..i + 1 + n];
        match kind {
            EXEC => r.exec(d),
            UPLOAD => r.upload(d),
            _ => r.skip = d[0] as i32,
        }
        i += 1 + n;
    }
}

impl RasterThread {
    pub fn new() -> RasterThread {
        let shared = Arc::new(Shared { raster: Mutex::new(Raster::new()), done: Mutex::new(0), wake: Condvar::new() });
        let mut tx = None;
        if std::env::var_os("PSX_GPU_SYNC").is_none() {
            let (t, rx) = channel::<Vec<u32>>();
            let s = shared.clone();
            let ok = std::thread::Builder::new().name("dessin psx".into()).spawn(move || {
                crate::pool::worker_thread();
                while let Ok(b) = rx.recv() {
                    play(&mut s.raster.lock().unwrap(), &b);
                    *s.done.lock().unwrap() += 1;
                    s.wake.notify_all();
                }
            });
            if ok.is_ok() {
                tx = Some(t);
            }
        }
        RasterThread { shared, tx, buf: Vec::with_capacity(BATCH * 2), sent: 0 }
    }

    fn push(&mut self, kind: u32, d: &[u32]) {
        self.buf.push(kind << 28 | d.len() as u32);
        self.buf.extend_from_slice(d);
        if self.buf.len() >= BATCH {
            self.flush();
        }
    }
    pub fn exec(&mut self, d: &[u32]) {
        self.push(EXEC, d);
    }
    pub fn upload(&mut self, d: &[u32]) {
        self.push(UPLOAD, d);
    }
    pub fn set_skip(&mut self, v: i32) {
        self.push(SKIP, &[v as u32]);
    }

    fn flush(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        let b = std::mem::replace(&mut self.buf, Vec::with_capacity(BATCH * 2));
        match &self.tx {
            Some(tx) => {
                self.sent += 1;
                let _ = tx.send(b);
            }
            None => play(&mut self.shared.raster.lock().unwrap(), &b),
        }
    }

    /// Attend la fin du dessin et donne la VRAM.
    pub fn sync(&mut self) -> MutexGuard<'_, Raster> {
        self.flush();
        if self.tx.is_some() {
            let mut d = self.shared.done.lock().unwrap();
            while *d < self.sent {
                d = self.shared.wake.wait(d).unwrap();
            }
        }
        self.shared.raster.lock().unwrap()
    }
}
