//! Dessin sur un fil à part : les commandes partent par paquets, dans l'ordre ; `sync` attend la fin de
//! tout ce qui est parti (lecture de la VRAM, image affichée). PSX_GPU_SYNC=1 : dessin sur place (essais).
//! Le fil dessine lui-même (raster.rs) ou prépare les primitives du processeur graphique (hw) : dans ce
//! cas la VRAM ne revient en mémoire que par `sync` (rectangle demandé) et l'image par `present`.
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::hw::GpuRaster;
use super::raster::Raster;
use crate::gpu_view::GpuView;

const EXEC: u32 = 0;
const UPLOAD: u32 = 1;
const SKIP: u32 = 2;
/// Processeur graphique : image affichée, rectangle de VRAM à ramener, résolution interne.
const PRESENT: u32 = 3;
const READ: u32 = 4;
const SCALE: u32 = 5;
/// Taille à partir de laquelle un paquet part sans attendre.
const BATCH: usize = 1024;

struct Shared {
    raster: Mutex<Raster>,
    gpu: Mutex<Option<Box<GpuRaster>>>,
    /// Image ramenée par `present` (sans affichage sur le processeur graphique) et sa taille.
    frame: Mutex<(Vec<u32>, u32, u32)>,
    done: Mutex<u64>,
    wake: Condvar,
}

pub struct RasterThread {
    shared: Arc<Shared>,
    tx: Option<Sender<Vec<u32>>>,
    buf: Vec<u32>,
    sent: u64,
    gpu: bool,
    k: u32,
    view: Option<Arc<GpuView>>,
    /// Paquets partis à chacune des dernières images (l'émulation n'en prend pas plus de deux d'avance).
    marks: std::collections::VecDeque<u64>,
}

fn play(s: &Shared, b: &[u32]) {
    let r = &mut *s.raster.lock().unwrap();
    let mut g = s.gpu.lock().unwrap();
    let mut i = 0;
    while i < b.len() {
        let (kind, n) = (b[i] >> 28, (b[i] & 0xFFF_FFFF) as usize);
        let d = &b[i + 1..i + 1 + n];
        match (kind, g.as_mut()) {
            (EXEC, None) => r.exec(d),
            (UPLOAD, None) => r.upload(d),
            (EXEC, Some(g)) => g.exec(r, d),
            (UPLOAD, Some(g)) => g.upload(r, d),
            (SKIP, _) => r.skip = d[0] as i32,
            (PRESENT, Some(g)) => {
                let seq = (d[7] == 0).then_some(d[5] as u64 | (d[6] as u64) << 32);
                let mut f = s.frame.lock().unwrap();
                let (w, h) = g.present(r, d[0], d[1], d[2], d[3], d[4], seq, Some(&mut f.0));
                (f.1, f.2) = (w, h);
            }
            (READ, Some(g)) => g.download(r, d[0], d[1], d[2], d[3]),
            (SCALE, Some(g)) => g.set_scale(r, d[0]),
            _ => {}
        }
        i += 1 + n;
    }
}

impl RasterThread {
    pub fn new() -> RasterThread {
        let shared = Arc::new(Shared { raster: Mutex::new(Raster::new()), gpu: Mutex::new(None), frame: Mutex::new((Vec::new(), 0, 0)), done: Mutex::new(0), wake: Condvar::new() });
        let mut tx = None;
        if std::env::var_os("PSX_GPU_SYNC").is_none() {
            let (t, rx) = channel::<Vec<u32>>();
            let s = shared.clone();
            let ok = std::thread::Builder::new().name("dessin psx".into()).spawn(move || {
                crate::pool::worker_thread();
                while let Ok(b) = rx.recv() {
                    play(&s, &b);
                    *s.done.lock().unwrap() += 1;
                    s.wake.notify_all();
                }
            });
            if ok.is_ok() {
                tx = Some(t);
            }
        }
        RasterThread { shared, tx, buf: Vec::with_capacity(BATCH * 2), sent: 0, gpu: false, k: 1, view: None, marks: Default::default() }
    }

    /// Dessin sur le processeur graphique (Err : aucun utilisable, le dessin logiciel reste) ; rend son nom.
    pub fn enable_gpu(&mut self, dir: Option<&std::path::Path>) -> Result<String, String> {
        let mut g = GpuRaster::new(dir)?;
        let name = g.name.clone();
        g.load(&self.sync().vram);
        *self.shared.gpu.lock().unwrap() = Some(g);
        self.gpu = true;
        Ok(name)
    }
    pub fn is_gpu(&self) -> bool {
        self.gpu
    }
    /// Résolution interne (1 à 4, selon le processeur graphique) ; rend celle retenue.
    pub fn set_scale(&mut self, k: u32) -> u32 {
        if self.gpu {
            self.push(SCALE, &[k]);
            self.flush();
            self.wait();
            self.k = self.shared.gpu.lock().unwrap().as_ref().map_or(1, |g| g.k);
        }
        self.k
    }
    /// Affichage sur le processeur graphique : les images de `present` y restent.
    pub fn view(&mut self) -> Option<Arc<GpuView>> {
        if self.gpu && self.view.is_none() {
            self.view = self.shared.gpu.lock().unwrap().as_mut().map(|g| g.view());
        }
        self.view.clone()
    }
    /// Compteurs du dessin sur le processeur graphique, et programmes compilés gardés.
    pub fn gpu_stats(&self) -> Option<super::hw::Stats> {
        self.shared.gpu.lock().unwrap().as_ref().map(|g| g.st)
    }
    pub fn save(&self) {
        if let Some(g) = self.shared.gpu.lock().unwrap().as_ref() {
            g.save();
        }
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
            None => play(&self.shared, &b),
        }
    }

    /// Attend que le fil ait fini les paquets jusqu'au numéro `upto`.
    fn wait_for(&self, upto: u64) {
        if self.tx.is_some() {
            let mut d = self.shared.done.lock().unwrap();
            while *d < upto {
                d = self.shared.wake.wait(d).unwrap();
            }
        }
    }
    fn wait(&self) {
        self.wait_for(self.sent);
    }

    /// Attend la fin du dessin et donne la VRAM (ramenée du processeur graphique s'il dessine).
    pub fn sync(&mut self) -> MutexGuard<'_, Raster> {
        self.sync_rect(0, 0, 1024, 512)
    }

    /// Comme `sync` ; seul le rectangle donné de la VRAM est garanti à jour.
    pub fn sync_rect(&mut self, x: u32, y: u32, w: u32, h: u32) -> MutexGuard<'_, Raster> {
        if self.gpu {
            self.push(READ, &[x, y, w, h]);
        }
        self.flush();
        self.wait();
        self.shared.raster.lock().unwrap()
    }

    /// Processeur graphique : image affichée (`mode` 0 quinze bits, 1 vingt-quatre bits, 2 écran éteint)
    /// prise à `start`, de `w × h` pixels de la console. Avec un affichage sur le processeur graphique elle
    /// y reste (sans attendre) et `out` n'est pas tenue à jour ; sinon elle revient dans `out`, en
    /// résolution interne. Rend la taille de l'image de `out`.
    pub fn present(&mut self, mode: u32, start: (u32, u32), w: usize, h: usize, out: &mut Vec<u32>) -> (usize, usize) {
        let seq = self.view.as_ref().map(|v| v.request());
        let s = seq.unwrap_or(0);
        self.push(PRESENT, &[mode, start.0, start.1, w as u32, h as u32, s as u32, (s >> 32) as u32, seq.is_none() as u32]);
        self.flush();
        if seq.is_some() {
            self.marks.push_back(self.sent);
            while self.marks.len() > 2 {
                let m = self.marks.pop_front().unwrap();
                self.wait_for(m);
            }
            if out.len() != w * h {
                out.clear();
                out.resize(w * h, 0xFF00_0000);
            }
            return (w, h);
        }
        self.wait();
        let mut f = self.shared.frame.lock().unwrap();
        std::mem::swap(out, &mut f.0);
        (f.1 as usize, f.2 as usize)
    }
}
