//! GX sur le processeur graphique (wgpu). Le fil de l'émulation (`Front`) lit les sommets et les registres, tient les
//! textures et la table des copies de l'EFB ; un fil à part (`core`) transforme, découpe, dessine et affiche.
//! - `state` : réglages d'un dessin ; `shader` : programmes ; `pipes` : leur compilation ; `core` : le dessin.
//!
//! Copies de l'EFB et image affichée : gardées sur le processeur graphique, la mémoire vive ne reçoit que des marques
//! (une zone qui a changé depuis, d'après son contenu, n'est plus une copie). Une copie relue autrement (autre format,
//! autre taille, palette, TMEM) est alors écrite en mémoire vive, octet pour octet comme le fait `copy`.
pub mod core;
mod pipes;
pub mod shader;
pub mod state;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};

use self::core::{ClearParams, Core, CopyParams, Field, Gpu, Show, XfbParams};
use self::state::{Caps, GState, TexRef};
use super::tex::Cache;
use super::vertex::{InVertex, OutVertex, Xf};
use super::{CpRegs, EFB_H, EFB_W};
use crate::gpu_view::GpuView;

#[derive(Clone, Copy, PartialEq)]
pub enum Api {
    Auto,
    Vulkan,
    Dx12,
}

#[derive(Clone, Copy)]
pub struct Opts {
    pub backend: Api,
    /// Filtrage et mélange calculés par le programme, comme le dessin logiciel (essais).
    pub exact_tex: bool,
    pub exact_blend: bool,
    /// Programmes : 0 ordinaire, 1 toujours celui du réglage (attendu), 2 toujours le général.
    pub mode: u8,
    /// Sans deux sources de mélange, sans test de profondeur forcé avant le programme (essais des replis).
    pub no_dual: bool,
    pub no_early: bool,
    /// Copies de l'EFB écrites tout de suite en mémoire vive.
    pub ram: bool,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { backend: Api::Auto, exact_tex: false, exact_blend: false, mode: 0, no_dual: false, no_early: false, ram: false }
    }
}

impl Opts {
    /// Réglages d'essai : GC_GPU_API (vulkan, dx12), GC_GPU_OPTS (exact, blend, spec, uber, nodual, noearly, ram).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("GC_GPU_API").as_deref() {
            Ok("vulkan") => o.backend = Api::Vulkan,
            Ok("dx12") => o.backend = Api::Dx12,
            _ => {}
        }
        for w in std::env::var("GC_GPU_OPTS").unwrap_or_default().split(',') {
            match w {
                "exact" => o.exact_tex = true,
                "blend" => o.exact_blend = true,
                "spec" => o.mode = 1,
                "uber" => o.mode = 2,
                "nodual" => o.no_dual = true,
                "noearly" => o.no_early = true,
                "ram" => o.ram = true,
                _ => {}
            }
        }
        o
    }
}

/// Ligne de mesure ou d'erreur : journal d'Android (étiquette romcloud-emu), sortie d'erreur ailleurs.
fn log(s: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        if let Ok(text) = std::ffi::CString::new(s) {
            // SAFETY : chaînes terminées par un zéro, valables pendant l'appel.
            unsafe { __android_log_write(4, c"romcloud-emu".as_ptr(), text.as_ptr()) };
        }
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("{s}");
}

fn caps_tag(c: &Caps) -> u32 {
    c.dual as u32 | (c.early as u32) << 1 | (c.bbox as u32) << 2 | (c.exact_tex as u32) << 3 | (c.exact_blend as u32) << 4
}

enum Cmd {
    Xf(u32),
    State(Arc<GState>),
    Draw { prim: u8, n: u32, ngen: u8 },
    Copy(u64, CopyParams, Option<ClearParams>),
    Xfb(u64, XfbParams, Option<ClearParams>),
    Clear(ClearParams),
    Poke(u32, u32, bool, u32),
    Drop(u64),
    Scale(u32),
    Show(Show, Arc<GpuView>, u64),
    Upload(Vec<u32>, u32, u32, Arc<GpuView>, u64),
    ShowRead(Show, Sender<Vec<u32>>),
    ReadEfb([u32; 4], bool, Sender<Vec<u32>>),
    ReadImage(u64, Sender<(u32, u32, Vec<u32>)>),
    ResetBounds,
    Bounds(Sender<[u16; 4]>),

    Frame,
    Save,
    Wait(Sender<usize>),
    Stats(Sender<String>),
}

#[derive(Default)]
struct Packet {
    cmds: Vec<Cmd>,
    verts: Vec<InVertex>,
    xf: Vec<(u32, u32)>,
}

/// Zone de la mémoire vive tenue par le processeur graphique.
#[derive(Clone)]
struct Zone {
    addr: usize,
    row: usize,
    stride: usize,
    rows: usize,
    hash: u64,
}

impl Zone {
    fn end(&self) -> usize {
        self.addr + (self.rows - 1) * self.stride + self.row
    }
    fn touches(&self, a: usize, n: usize) -> bool {
        a < self.end() && self.addr < a + n
    }
    fn compute(&self, ram: &[u8]) -> u64 {
        if self.stride == self.row {
            return crate::jit::hash_fast(&ram[self.addr..self.end()]);
        }
        (0..self.rows).fold(0u64, |h, r| h.rotate_left(5) ^ crate::jit::hash_fast(&ram[self.addr + r * self.stride..][..self.row]))
    }
    /// Marques propres à cette copie (une réécriture par le processeur des mêmes octets qu'avant se voit aussi).
    fn mark(&self, ram: &mut [u8], n: u64) {
        let m = (n | 0xEFB0 << 48).to_be_bytes();
        for r in 0..self.rows {
            let line = &mut ram[self.addr + r * self.stride..][..self.row];
            line.chunks_mut(1024).filter(|c| c.len() >= 8).for_each(|c| c[..8].copy_from_slice(&m));
        }
    }
}

struct CopyEnt {
    id: u64,
    zone: Zone,
    w: u32,
    h: u32,
    /// Format de texture équivalent.
    fmt: u32,
    stamp: (u64, u64),
    in_ram: bool,
}
struct XfbEnt {
    id: u64,
    zone: Zone,
    w: u32,
    lines: u32,
}

/// Registres VI utiles à l'affichage.
pub struct Scan {
    pub top: usize,
    pub bottom: usize,
    pub stride: usize,
    pub interlaced: bool,
    pub double: bool,
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub shown: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Default, Clone)]
pub struct FrontStats {
    pub states: u64,
    pub draws: u64,
    pub copies: u64,
    pub ram_writes: u64,
    pub t_wait: f64,
    /// Attentes des lectures de la boîte englobante.
    pub t_bounds: f64,
}

pub struct Front {
    gpu: Arc<Gpu>,
    tx: Option<Sender<Box<Packet>>>,
    back: Receiver<Box<Packet>>,
    pkt: Box<Packet>,
    state: Option<Arc<GState>>,
    copies: Vec<CopyEnt>,
    xfbs: Vec<XfbEnt>,
    next: u64,
    marks: u64,
    pub k: u32,
    max_k: u32,
    ram_mode: bool,
    view: Option<Arc<GpuView>>,
    /// Images envoyées ; images faites par le fil de dessin.
    sent: u64,
    done: Arc<(Mutex<u64>, Condvar)>,
    peeks: HashMap<(u32, u32, bool), Vec<u32>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub stats: FrontStats,
    pub name: String,
    last_show: Option<Show>,
    /// Dessins depuis la dernière lecture ou remise à zéro de la boîte englobante.
    drawn: bool,
}

/// Côté des carrés relus par les lectures du processeur dans l'EFB.
const TILE: u32 = 32;

impl Front {
    pub fn new(opts: &Opts, dir: Option<&std::path::Path>) -> Result<Front, String> {
        let gpu = Arc::new(Gpu::open(opts)?);
        let (tx, rx) = channel::<Box<Packet>>();
        let (ptx, back) = channel::<Box<Packet>>();
        let done = Arc::new((Mutex::new(0u64), Condvar::new()));
        let (g, d, o, dir) = (gpu.clone(), done.clone(), *opts, dir.map(|d| d.to_path_buf()));
        let thread = std::thread::Builder::new()
            .name("gx dessin".into())
            .spawn(move || {
                // Même en cas de panique, l'émulation ne doit pas rester bloquée.
                struct Free(Arc<(Mutex<u64>, Condvar)>);
                impl Drop for Free {
                    fn drop(&mut self) {
                        *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) = u64::MAX;
                        self.0 .1.notify_all();
                    }
                }
                let _free = Free(d.clone());
                // Comme le fil de l'émulation : sur un cœur rapide.
                #[cfg(target_os = "android")]
                // SAFETY : appel sans pointeur ; un refus est sans effet.
                unsafe {
                    libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, -8);
                }
                let mut w = Worker { core: Core::new(g.clone(), 1, &o, dir.as_deref()), xf: Xf::new(), out: Vec::new(), done: d, tag: caps_tag(&g.caps), setup: 0.0 };
                w.core.init_bbox();
                for mut p in rx {
                    w.run(&mut p);
                    p.cmds.clear();
                    p.verts.clear();
                    p.xf.clear();
                    let _ = ptx.send(p);
                }
            })
            .map_err(|e| e.to_string())?;
        let max_k = gpu.device.limits().max_texture_dimension_2d / EFB_W as u32;
        let name = gpu.name.clone();
        Ok(Front {
            gpu,
            tx: Some(tx),
            back,
            pkt: Box::default(),
            state: None,
            copies: Vec::new(),
            xfbs: Vec::new(),
            next: 1,
            marks: 0,
            k: 1,
            max_k,
            ram_mode: opts.ram,
            view: None,
            sent: 0,
            done,
            peeks: HashMap::new(),
            thread: Some(thread),
            stats: FrontStats::default(),
            name,
            last_show: None,
            drawn: false,
        })
    }

    fn send(&mut self) {
        if self.pkt.cmds.is_empty() {
            return;
        }
        let next = self.back.try_recv().unwrap_or_default();
        let p = std::mem::replace(&mut self.pkt, next);
        if let Some(t) = &self.tx {
            let _ = t.send(p);
        }
    }
    /// Commande avec réponse, attendue.
    fn ask<T: Default>(&mut self, f: impl FnOnce(Sender<T>) -> Cmd) -> T {
        let (tx, rx) = channel();
        self.pkt.cmds.push(f(tx));
        self.send();
        let t = std::time::Instant::now();
        let r = rx.recv().unwrap_or_default();
        self.stats.t_wait += t.elapsed().as_secs_f64();
        r
    }

    pub fn xf(&mut self, a: u32, v: u32) {
        match self.pkt.cmds.last_mut() {
            Some(Cmd::Xf(n)) => *n += 1,
            _ => self.pkt.cmds.push(Cmd::Xf(1)),
        }
        self.pkt.xf.push((a, v));
    }

    /// Réglages refaits (un registre a changé) ; rien si le résultat est le même.
    #[allow(clippy::too_many_arguments)]
    pub fn set_state(&mut self, bp: &[u32; 256], regs: &[[i16; 4]; 4], konst: &[[i16; 4]; 4], cache: &mut Cache, tmem: &[u8], ram: &mut [u8]) {
        let caps = self.gpu.caps;
        let s = state::build(bp, regs, konst, cache, tmem, ram, &caps, self);
        if self.state.as_ref().is_some_and(|o| **o == s) {
            return;
        }
        self.stats.states += 1;
        let s = Arc::new(s);
        self.pkt.cmds.push(Cmd::State(s.clone()));
        self.state = Some(s);
    }

    /// Dessin : les sommets sont lus maintenant (mémoire vive), transformés par l'autre fil.
    pub fn draw(&mut self, prim: u8, l: &super::vertex::Loader, cp: &CpRegs, data: &[u8], n: usize, ram: &[u8], ngen: usize) {
        l.fetch_append(cp, data, n, ram, &mut self.pkt.verts);
        self.pkt.cmds.push(Cmd::Draw { prim, n: n as u32, ngen: ngen as u8 });
        self.stats.draws += 1;
        self.drawn = true;
        if !self.peeks.is_empty() {
            self.peeks.clear();
        }
        // L'autre fil avance pendant que le jeu continue.
        if self.pkt.verts.len() > 3000 {
            self.send();
        }
    }

    /// Zone de la mémoire vive lue telle quelle (TMEM, palettes) : copies de l'EFB qui s'y trouvent écrites d'abord.
    pub fn need_ram(&mut self, a: usize, n: usize, ram: &mut [u8], cache: &mut Cache) {
        let ids: Vec<u64> = self.copies.iter().filter(|c| !c.in_ram && c.zone.touches(a, n)).map(|c| c.id).collect();
        for id in ids {
            self.write_ram(id, ram, cache);
        }
    }

    /// Copie de l'EFB écrite en mémoire vive (si la zone n'a pas changé depuis).
    fn write_ram(&mut self, id: u64, ram: &mut [u8], cache: &mut Cache) {
        let i = self.copies.iter().position(|c| c.id == id).unwrap();
        if self.copies[i].zone.compute(ram) != self.copies[i].zone.hash {
            self.pkt.cmds.push(Cmd::Drop(id));
            self.copies.remove(i);
            return;
        }
        let (w, h, px) = self.ask(|tx| Cmd::ReadImage(id, tx));
        let c = &mut self.copies[i];
        encode(c.fmt, &px, w as usize, h as usize, ram, c.zone.addr, c.zone.stride);
        c.zone.hash = c.zone.compute(ram);
        c.in_ram = true;
        self.stats.ram_writes += 1;
        cache.invalidate();
        self.copies[i].stamp = cache.stamp();
    }

    /// Copie de l'EFB (registre 0x52) : vers une texture ou l'image affichée, puis effacement. Rend l'image affichée.
    pub fn copy(&mut self, bp: &[u32; 256], ram: &mut [u8], cache: &mut Cache) -> Option<(u32, u32, u32)> {
        self.stats.copies += 1;
        self.peeks.clear();
        let v = bp[0x52];
        let (x0, y0) = (bp[0x49] & 0x3FF, bp[0x49] >> 10 & 0x3FF);
        let (w, h) = ((bp[0x4A] & 0x3FF) + 1, (bp[0x4A] >> 10 & 0x3FF) + 1);
        let dst = ((bp[0x4B] & 0xFF_FFFF) << 5) as usize & 0x01FF_FFE0;
        let stride = ((bp[0x4D] & 0x3FF) << 5) as usize;
        let pf = bp[0x43] & 7;
        let clear = (v >> 11 & 1 != 0).then(|| {
            let (ar, gb) = (bp[0x4F], bp[0x50]);
            let c = ar & 255 | (gb >> 8 & 255) << 8 | (gb & 255) << 16 | (ar >> 8 & 255) << 24;
            ClearParams { x0, y0, w, h, color: super::raster::quant(pf, c), z: bp[0x51] & 0xFF_FFFF, cw: bp[0x41] >> 3 & 1 != 0, aw: bp[0x41] >> 4 & 1 != 0, zw: bp[0x40] >> 4 & 1 != 0 }
        });
        let mut shown = None;
        let before = self.pkt.cmds.len();
        if v >> 14 & 1 != 0 {
            let f = (bp[0x53], bp[0x54]);
            let filter = [(f.0 & 63) + (f.0 >> 6 & 63), (f.0 >> 12 & 63) + (f.0 >> 18 & 63) + (f.1 & 63), (f.1 >> 6 & 63) + (f.1 >> 12 & 63)];
            let ys = (bp[0x4E] & 0x1FF).max(1);
            let lines = if v >> 10 & 1 != 0 && ys < 256 { (h - 1) * 256 / ys + 1 } else { h } as usize;
            let w = w.min((EFB_W as u32).saturating_sub(x0)) & !1;
            let row = 2 * w as usize;
            if w > 0 && dst + row <= ram.len() && stride >= row {
                let lines = lines.min((ram.len() - dst - row) / stride + 1);
                let mut z = Zone { addr: dst, row, stride, rows: lines, hash: 0 };
                self.marks += 1;
                z.mark(ram, self.marks);
                z.hash = z.compute(ram);
                let id = self.take_xfb(&z, w, lines as u32);
                self.forget(&z);
                let p = XfbParams { x0, y0, w, h, lines: lines as u32, ys, top: v & 1 != 0, bottom: v & 2 != 0, filter, gamma: (v >> 7 & 3).min(2) };
                self.pkt.cmds.push(Cmd::Xfb(id, p, clear));
                shown = Some((dst as u32, w, lines as u32));
            }
        } else {
            self.texture(v, x0, y0, w, h, dst, stride, pf, clear, ram, cache);
        }
        if let (true, Some(c)) = (self.pkt.cmds.len() == before, clear) {
            self.pkt.cmds.push(Cmd::Clear(c));
        }
        self.send();
        shown
    }

    /// Copies recouvertes par une nouvelle zone.
    fn forget(&mut self, z: &Zone) {
        let (pkt, copies) = (&mut self.pkt, &mut self.copies);
        copies.retain(|c| {
            let gone = c.zone.addr >= z.addr && c.zone.end() <= z.end();
            if gone {
                pkt.cmds.push(Cmd::Drop(c.id));
            }
            !gone
        });
    }

    fn take_xfb(&mut self, z: &Zone, w: u32, lines: u32) -> u64 {
        let id = match self.xfbs.iter().position(|x| x.zone.addr == z.addr) {
            Some(i) => self.xfbs.remove(i).id,
            None => {
                self.next += 1;
                self.next
            }
        };
        let pkt = &mut self.pkt;
        self.xfbs.retain(|x| {
            let gone = x.zone.addr >= z.addr && x.zone.end() <= z.end();
            if gone {
                pkt.cmds.push(Cmd::Drop(x.id));
            }
            !gone
        });
        if self.xfbs.len() >= 8 {
            let x = self.xfbs.remove(0);
            self.pkt.cmds.push(Cmd::Drop(x.id));
        }
        self.xfbs.push(XfbEnt { id, zone: z.clone(), w, lines });
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn texture(&mut self, v: u32, x0: u32, y0: u32, w: u32, h: u32, dst: usize, stride: usize, pf: u32, clear: Option<ClearParams>, ram: &mut [u8], cache: &mut Cache) {
        let fmt = v >> 4 & 7 | v & 8;
        let half = v >> 9 & 1 != 0;
        let depth = pf == 3;
        let (ow, oh) = if half { (w / 2, h / 2) } else { (w, h) };
        if ow == 0 || oh == 0 {
            return;
        }
        let tf = match fmt {
            0 => 0,
            1 | 7..=10 => 1,
            2 => 2,
            4..=6 => fmt,
            _ => 3,
        };
        let (bw, bh, bytes) = super::tex::block(tf);
        let row = (ow as usize).div_ceil(bw) * bytes;
        let mut rows = (oh as usize).div_ceil(bh);
        let stride = if stride == 0 { row } else { stride };
        if dst + row > ram.len() {
            return;
        }
        rows = rows.min((ram.len() - dst - row) / stride + 1);
        let mut zone = Zone { addr: dst, row: row.min(stride), stride, rows, hash: 0 };
        let same = self.copies.iter().position(|c| c.zone.addr == dst && (c.w, c.h) == (ow, oh));
        let id = match same {
            Some(i) => self.copies.remove(i).id,
            None => {
                self.next += 1;
                self.next
            }
        };
        self.forget(&zone);
        if self.copies.len() >= 64 {
            let c = self.copies.remove(0);
            self.pkt.cmds.push(Cmd::Drop(c.id));
        }
        self.marks += 1;
        if !self.ram_mode {
            zone.mark(ram, self.marks);
        }
        zone.hash = zone.compute(ram);
        let lum = v >> 15 & 1 != 0 && !depth && fmt < 4;
        let p = CopyParams { x0, y0, w, h, fmt, half, lum, depth, pf };
        self.pkt.cmds.push(Cmd::Copy(id, p, clear));
        self.copies.push(CopyEnt { id, zone, w: ow, h: oh, fmt: tf, stamp: cache.stamp(), in_ram: false });
        if self.ram_mode {
            self.write_ram(id, ram, cache);
        }
    }

    pub fn poke(&mut self, x: u32, y: u32, z: bool, v: u32) {
        self.peeks.clear();
        let v = if z { v & 0xFF_FFFF } else { v & 0xFF00_FF00 | v >> 16 & 0xFF | (v & 0xFF) << 16 };
        self.pkt.cmds.push(Cmd::Poke(x, y, z, v));
    }
    /// Pixel de l'EFB (0xAABBGGRR, ou profondeur).
    pub fn peek(&mut self, x: u32, y: u32, z: bool) -> u32 {
        let (tx, ty) = (x / TILE, y / TILE);
        if !self.peeks.contains_key(&(tx, ty, z)) {
            let h = TILE.min(EFB_H as u32 - ty * TILE);
            let d = self.read_efb([tx * TILE, ty * TILE, TILE, h], z);
            self.peeks.insert((tx, ty, z), d);
        }
        self.peeks[&(tx, ty, z)].get(((y % TILE) * TILE + x % TILE) as usize).copied().unwrap_or(0)
    }
    pub fn read_efb(&mut self, r: [u32; 4], z: bool) -> Vec<u32> {
        self.ask(|t| Cmd::ReadEfb(r, z, t))
    }
    pub fn reset_bounds(&mut self) {
        self.drawn = false;
        self.pkt.cmds.push(Cmd::ResetBounds);
    }
    pub fn bounds(&mut self) -> [u16; 4] {
        // Les quatre registres se lisent à la suite : une seule attente.
        if !std::mem::take(&mut self.drawn) {
            return core::NO_BOUNDS;
        }
        let r: Vec<u16> = {
            let t = std::time::Instant::now();
            let (tx, rx) = channel();
            self.pkt.cmds.push(Cmd::Bounds(tx));
            self.send();
            let r = rx.recv().unwrap_or(core::NO_BOUNDS).to_vec();
            self.stats.t_bounds += t.elapsed().as_secs_f64();
            r
        };
        [r[0], r[1], r[2], r[3]]
    }
    /// Fin d'un dessin demandée : ce qui est enregistré part vers le processeur graphique.
    pub fn kick(&mut self) {
        self.send();
    }

    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, self.max_k);
        if k != self.k {
            self.k = k;
            self.pkt.cmds.push(Cmd::Scale(k));
        }
    }

    pub fn view(&mut self) -> Arc<GpuView> {
        let g = &self.gpu;
        self.view.get_or_insert_with(|| Arc::new(GpuView::new(g.instance.clone(), g.adapter.clone(), g.device.clone(), g.queue.clone()))).clone()
    }
    /// Affichage donné à l'application, s'il y en a un ; ses images en attente sont réputées faites.
    pub fn taken_view(&mut self) -> Option<Arc<GpuView>> {
        let v = self.view.take()?;
        v.presented(u64::MAX >> 1);
        Some(v)
    }
    /// Le fil de dessin s'est arrêté (erreur) : il faut dessiner autrement.
    pub fn dead(&self) -> bool {
        *self.done.0.lock().unwrap_or_else(|e| e.into_inner()) == u64::MAX
    }

    /// Image à composer d'après les registres VI ; None si elle n'est pas (ou plus) sur le processeur graphique.
    fn find_show(&self, s: &Scan, ram: &[u8]) -> Option<Show> {
        let field = |a: usize| -> Option<(Field, usize)> {
            let x = self.xfbs.iter().rev().find(|x| x.zone.addr <= a && a < x.zone.addr + x.zone.stride * x.lines as usize)?;
            let o = a - x.zone.addr;
            if s.stride % x.zone.stride != 0 || o % x.zone.stride / 2 >= x.w as usize {
                return None;
            }
            if x.zone.compute(ram) != x.zone.hash {
                return None;
            }
            Some((Field { id: x.id, x: (o % x.zone.stride / 2) as u32, line: (o / x.zone.stride) as u32, step: (s.stride / x.zone.stride) as u32 }, x.zone.stride))
        };
        let (a, st) = field(s.top)?;
        let mut b = None;
        if s.interlaced {
            if s.bottom != s.top + st || s.stride != 2 * st {
                b = Some(field(s.bottom)?.0);
            }
        } else if a.step != 1 {
            return None;
        }
        Some(Show { w: s.width, h: s.height, x0: s.x0, y0: s.y0, vw: s.w, vh: s.shown, double: s.double, a, b })
    }

    /// Image de la trame. Avec l'affichage sur le processeur graphique : rien n'est relu ; sinon elle est rendue par
    /// `frame` (w·k × h·k). `cpu` : image faite par le processeur, si celle-ci n'est pas sur le processeur graphique.
    pub fn present(&mut self, scan: Option<&Scan>, ram: &[u8], w: u32, h: u32, frame: &mut Vec<u32>, cpu: impl FnOnce(&mut Vec<u32>)) {
        let show = scan.and_then(|s| self.find_show(s, ram));
        if let Some(v) = self.view.clone() {
            let seq = v.request();
            match show {
                Some(s) => self.pkt.cmds.push(Cmd::Show(s, v, seq)),
                None => {
                    frame.resize((w * h) as usize, 0);
                    cpu(frame);
                    self.pkt.cmds.push(Cmd::Upload(frame.clone(), w, h, v, seq));
                }
            }
        } else {
            match show {
                Some(s) => *frame = self.ask(|t| Cmd::ShowRead(s, t)),
                None => {
                    let mut f = vec![0; (w * h) as usize];
                    cpu(&mut f);
                    let k = self.k as usize;
                    if k > 1 {
                        let (w, h) = (w as usize, h as usize);
                        f = (0..w * k * h * k).map(|i| f[i / (w * k) / k * w + i % (w * k) / k]).collect();
                    }
                    *frame = f;
                }
            }
        }
        self.last_show = show;
        self.pkt.cmds.push(Cmd::Frame);
        self.send();
        self.sent += 1;
        // Le fil de dessin a au plus une image de retard (au-delà, le travail s'entasserait).
        let t = std::time::Instant::now();
        let mut d = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        while *d != u64::MAX && *d + 1 < self.sent {
            d = self.done.1.wait(d).unwrap_or_else(|e| e.into_inner());
        }
        drop(d);
        self.stats.t_wait += t.elapsed().as_secs_f64();
    }

    /// Programmes gardés d'une partie à l'autre, écrits.
    pub fn save(&mut self) {
        self.pkt.cmds.push(Cmd::Save);
        self.send();
        if cfg!(target_os = "android") {
            log(&self.report());
        }
    }
    /// Attend la compilation des programmes connus ; rend leur nombre.
    pub fn precompile(&mut self) -> usize {
        self.ask(Cmd::Wait)
    }
    pub fn report(&self) -> String {
        let (tx, rx) = channel();
        let p = Packet { cmds: vec![Cmd::Stats(tx)], ..Default::default() };
        let _ = self.tx.as_ref().map(|t| t.send(Box::new(p)));
        let s: String = rx.recv().unwrap_or_default();
        let f = &self.stats;
        format!("{} ; {} réglages, {} dessins, {} copies, {} écrites en mémoire vive, attente {:.2} s, boîtes {:.2} s ; {s}", self.name, f.states, f.draws, f.copies, f.ram_writes, f.t_wait, f.t_bounds)
    }
    /// Emplacement de la dernière image montrée (essais) : venait-elle du processeur graphique ?
    pub fn shown_on_gpu(&self) -> bool {
        self.last_show.is_some()
    }
}

impl state::Copies for Front {
    fn find(&mut self, a: u32, w: u32, h: u32, f: u32, levels: usize, ram: &mut [u8], cache: &mut Cache) -> Option<TexRef> {
        let a = a as usize;
        let total: usize = (0..levels).map(|l| super::tex::size((w as usize >> l).max(1), (h as usize >> l).max(1), f)).sum();
        if !self.copies.iter().any(|c| c.zone.touches(a, total)) {
            return None;
        }
        // Copies dont la mémoire a changé : oubliées.
        let stamp = cache.stamp();
        let pkt = &mut self.pkt;
        self.copies.retain_mut(|c| {
            if !c.zone.touches(a, total) || c.stamp == stamp {
                return true;
            }
            c.stamp = stamp;
            let live = c.zone.compute(ram) == c.zone.hash;
            if !live {
                pkt.cmds.push(Cmd::Drop(c.id));
            }
            live
        });
        let over: Vec<usize> = (0..self.copies.len()).filter(|&i| self.copies[i].zone.touches(a, total)).collect();
        let last = *over.last()?;
        let c = &self.copies[last];
        if c.zone.addr == a && c.fmt == f && levels == 1 && (c.w, c.h) == (w, h) && c.zone.row == c.zone.stride {
            return Some(TexRef::Copy(c.id, w, h));
        }
        let ids: Vec<u64> = over.iter().filter(|&&i| !self.copies[i].in_ram).map(|&i| self.copies[i].id).collect();
        for id in ids {
            self.write_ram(id, ram, cache);
        }
        None
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        self.send();
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Worker {
    core: Core,
    xf: Xf,
    out: Vec<OutVertex>,
    done: Arc<(Mutex<u64>, Condvar)>,
    tag: u32,
    setup: f64,
}

impl Worker {
    fn run(&mut self, p: &mut Packet) {
        let (mut v, mut x) = (0, 0);
        // Temps du paquet entier (une mesure par dessin coûtait autant que de petits dessins).
        let t = std::time::Instant::now();
        for c in p.cmds.drain(..) {
            match c {
                Cmd::Xf(n) => {
                    for &(a, w) in &p.xf[x..x + n as usize] {
                        self.xf.write(a as usize, w);
                    }
                    x += n as usize;
                }
                Cmd::State(s) => self.core.set_state(s),
                Cmd::Draw { prim, n, ngen } => {
                    self.out.clear();
                    super::vertex::transform(&self.xf, &p.verts[v..v + n as usize], ngen as usize, &mut self.out);
                    v += n as usize;
                    self.core.draw(prim, &self.out, &self.xf);
                }
                Cmd::Copy(id, c, next) => {
                    self.core.copy(id, &c, next.as_ref());
                    next.iter().for_each(|c| self.core.clear(c));
                }
                Cmd::Xfb(id, c, next) => {
                    self.core.xfb(id, &c, next.as_ref());
                    next.iter().for_each(|c| self.core.clear(c));
                }
                Cmd::Clear(c) => self.core.clear(&c),
                Cmd::Poke(x, y, z, v) => self.core.poke(x, y, z, v),
                Cmd::Drop(id) => self.core.drop_image(id),
                Cmd::Scale(k) => self.core.set_scale(k),
                Cmd::Show(s, view, seq) => {
                    let b = view.target(s.w * self.core.k, s.h * self.core.k);
                    self.core.present(&s, &b);
                    view.presented(seq);
                }
                Cmd::Upload(px, w, h, view, seq) => {
                    self.core.submit();
                    view.upload(&px, w, h);
                    view.presented(seq);
                }
                Cmd::ShowRead(s, tx) => drop(tx.send(self.core.present_read(&s))),
                Cmd::ReadEfb(r, z, tx) => drop(tx.send(self.core.read_efb(r[0], r[1], r[2], r[3], z))),
                Cmd::ReadImage(id, tx) => drop(tx.send(self.core.read_image(id))),
                Cmd::ResetBounds => self.core.reset_bounds(),
                Cmd::Bounds(tx) => drop(tx.send(self.core.bounds())),

                Cmd::Frame => {
                    *self.done.0.lock().unwrap() += 1;
                    self.done.1.notify_all();
                }
                Cmd::Save => self.core.pipes.save(self.tag, self.core.track, false),
                Cmd::Wait(tx) => drop(tx.send(self.core.pipes.wait_all())),
                Cmd::Stats(tx) => {
                    let t = &self.core.t;
                    drop(tx.send(format!("{} ; {} passes, {} suites, {} envois, {} relectures ; fil de dessin : travail {:.2} s, dont passes {:.2} s", self.core.pipes.stats(), t.passes, t.runs, t.submits, t.reads, self.setup, t.encode)));
                }
            }
        }
        self.setup += t.elapsed().as_secs_f64();
    }
}

/// Pixels d'une copie (valeurs qu'une texture de ce format rendrait) remis en octets.
pub fn encode(fmt: u32, px: &[u32], w: usize, h: usize, ram: &mut [u8], dst: usize, stride: usize) {
    let (bw, bh, bytes) = super::tex::block(fmt);
    if w == 0 || h == 0 {
        return;
    }
    for by in 0..h.div_ceil(bh) {
        let mut d = dst + by * stride;
        for bx in 0..w.div_ceil(bw) {
            if d + bytes > ram.len() {
                break;
            }
            let mut buf = [0u8; 64];
            for i in 0..bw * bh {
                let (x, y) = ((bx * bw + i % bw).min(w - 1), (by * bh + i / bw).min(h - 1));
                let p = px[y * w + x];
                let (r, g, b, a) = (p & 255, p >> 8 & 255, p >> 16 & 255, p >> 24);
                let v16 = match fmt {
                    3 => a << 8 | r,
                    4 => (r >> 3) << 11 | (g >> 2) << 5 | b >> 3,
                    _ if a >= 0xE0 => 0x8000 | (r >> 3) << 10 | (g >> 3) << 5 | b >> 3,
                    _ => (a >> 5) << 12 | (r >> 4) << 8 | (g >> 4) << 4 | b >> 4,
                };
                match fmt {
                    0 => buf[i / 2] |= ((r >> 4) as u8) << if i & 1 == 0 { 4 } else { 0 },
                    1 => buf[i] = r as u8,
                    2 => buf[i] = (a & 0xF0 | r >> 4) as u8,
                    6 => {
                        buf[2 * i] = a as u8;
                        buf[2 * i + 1] = r as u8;
                        buf[32 + 2 * i] = g as u8;
                        buf[32 + 2 * i + 1] = b as u8;
                    }
                    _ => {
                        buf[2 * i] = (v16 >> 8) as u8;
                        buf[2 * i + 1] = v16 as u8;
                    }
                }
            }
            ram[d..d + bytes].copy_from_slice(&buf[..bytes]);
            d += bytes;
        }
    }
}
