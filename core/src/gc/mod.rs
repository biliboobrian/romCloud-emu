//! Nintendo GameCube : Gekko recompilé (`ppc`), GX logiciel (`gx`), DSP simulé ou recompilé, disque lu au fur et à mesure.
pub mod ax;
pub mod boot;
pub mod disc;
pub mod dsp;
pub mod dsp_lle;
pub mod dsp_ops;
pub mod dtk;
pub mod exi;
pub mod font;
pub mod gx;
pub mod hw;
pub mod si;

use std::path::{Path, PathBuf};

use crate::ppc::engine::Engine;
use crate::ppc::{Area, Bus, Config, Cpu};
use crate::system::{Machine, SystemInfo};
use hw::*;

/// Image rendue : largeur fixe, 480 lignes (60 Hz) ou 576 (50 Hz).
pub const WIDTH: usize = 640;

pub struct GameCube {
    pub engine: Engine,
    pub hw: Box<Hw>,
    dir: Option<PathBuf>,
    pub title: String,
    height: usize,
    frame: Vec<u32>,
    frames: u64,
    error: Option<String>,
    fps: f64,
    /// Affichage gardé après l'arrêt du dessin par le processeur graphique.
    view: Option<std::sync::Arc<crate::gpu_view::GpuView>>,
}

// SAFETY : la machine possède tout ce que ses pointeurs désignent.
unsafe impl Send for GameCube {}

impl GameCube {
    pub fn open(path: &Path, dir: Option<&Path>) -> Result<Box<GameCube>, String> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext == "dol" || ext == "elf" {
            let data = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
            let mut m = GameCube::machine(None, false, dir)?;
            m.boot_file(&data)?;
            m.start_ahead();
            return Ok(m);
        }
        let mut disc = disc::Disc::open(path)?;
        let mut h = [0u8; 0x440];
        disc.read(0, &mut h)?;
        let mut bi2 = [0u8; 0x20];
        disc.read(0x440, &mut bi2)?;
        // Région : 0 Japon, 1 États-Unis, 2 Europe.
        let pal = be32(&bi2, 0x18) == 2;
        let mut m = GameCube::machine(Some(disc), pal, dir)?;
        m.title = String::from_utf8_lossy(&h[0x20..0x60]).trim_end_matches('\0').to_string();
        m.boot_disc()?;
        m.start_ahead();
        if let Ok(v) = std::env::var("GC_DISC") {
            let f: Vec<&str> = v.split(',').collect();
            let n = |i: usize| usize::from_str_radix(f[i], 16).unwrap();
            let mut b = vec![0; n(1)];
            m.hw.disc.as_mut().unwrap().read(n(0) as u64, &mut b)?;
            let _ = std::fs::write(f[2], b);
        }
        Ok(m)
    }

    fn machine(disc: Option<disc::Disc>, pal: bool, dir: Option<&Path>) -> Result<Box<GameCube>, String> {
        let mut hw = Hw::new(disc, pal);
        let areas = vec![Area { pa: 0, len: RAM_SIZE, ptr: hw.ram.as_mut_ptr() }, Area { pa: LC_BASE, len: 0x2_0000, ptr: hw.lc.as_mut_ptr() }];
        let bus = Bus { ctx: &mut *hw as *mut Hw as *mut _, read: bus_read, write: bus_write, gather: bus_gather, ..Bus::default() };
        let mut cpu = Cpu::new(Config::GEKKO, areas, bus);
        boot::init_regs(&mut cpu);
        let mut engine = Engine::new(cpu, dir)?;
        hw.cpu = &mut *engine.cpu;
        hw.next = *hw.when.iter().min().unwrap();
        hw.gx.cache_dir(dir);
        // Dessin : processeur graphique s'il y en a un (GC_GPU=0 : logiciel).
        let gpu = if std::env::var("GC_GPU").is_ok_and(|v| v == "0") { Err("dessin logiciel demandé".to_string()) } else { gx::gpu::Front::new(&gx::gpu::Opts::from_env(), dir) };
        match gpu {
            Ok(g) => hw.gx.gpu = Some(Box::new(g)),
            Err(_) => hw.gx.use_soft(),
        }
        hw.dsp.lle.dir = dir.map(Path::to_path_buf);
        if let Some(d) = dir.and_then(|d| std::fs::read(d.join("carte_a.raw")).ok()) {
            if d.len() == exi::CARD_SIZE {
                hw.exi.card.data = d;
            }
        }
        let height = if pal { 576 } else { 480 };
        let fps = if pal { 50.0 } else { 60000.0 / 1001.0 };
        Ok(Box::new(GameCube { engine, hw, dir: dir.map(Path::to_path_buf), title: String::new(), height, frame: vec![0xFF00_0000; WIDTH * height], frames: 0, error: None, fps, view: None }))
    }

    fn start_ahead(&mut self) {
        // SAFETY : `engine` est le premier champ de la machine, donc détruit avant la mémoire.
        unsafe { self.engine.start_ahead(0x3000..RAM_SIZE) }
    }

    /// Avance d'un champ vidéo.
    fn run_field(&mut self) {
        self.hw.field = false;
        while !self.hw.field && self.error.is_none() {
            let t = self.hw.next;
            if self.hw.trace && self.frames == 8 { eprintln!("now {} next {} pc {:08x} left {} {:?}", self.engine.cpu.now(), t, self.engine.cpu.s.pc, self.engine.cpu.left, self.hw.when); }
            if let Err(e) = self.engine.run(t) {
                self.error = Some(e);
            }
            self.engine.cpu.stop = false;
            let now = self.engine.cpu.now();
            self.hw.run_events(now);
            self.engine.cpu.stop = false;
        }
    }

    /// Image de la trame, par le processeur graphique s'il l'a, sinon par `scan_out`.
    fn show(&mut self) {
        if self.hw.gx.gpu.is_none() {
            self.scan_out();
            if let Some(v) = &self.view {
                v.upload(&self.frame, WIDTH as u32, self.height as u32);
            }
            return;
        }
        let scan = self.scan();
        let mut g = self.hw.gx.gpu.take().unwrap();
        let mut frame = std::mem::take(&mut self.frame);
        let (w, h) = (WIDTH as u32, self.height as u32);
        let hw = &*self.hw;
        g.present(scan.as_ref(), &hw.ram, w, h, &mut frame, |f| scan_out(hw, h as usize, f));
        self.frame = frame;
        self.hw.gx.gpu = Some(g);
        // Fil de dessin arrêté par une erreur : dessin logiciel, l'affichage gardé s'il y en a un.
        if self.hw.gx.gpu.as_ref().is_some_and(|g| g.dead()) {
            self.view = self.hw.gx.gpu.as_mut().and_then(|g| g.taken_view());
            self.hw.gx.use_soft();
            self.frame = vec![0xFF00_0000; WIDTH * self.height];
        }
    }

    /// Ce que montre VI ; None si l'affichage est coupé.
    fn scan(&self) -> Option<gx::gpu::Scan> {
        let h = &*self.hw;
        let r = &h.vi.r;
        if r[1] & 1 == 0 {
            return None;
        }
        let acv = h.vi_acv() as usize;
        let addr = |i: usize| {
            let v = (r[i] as u32) << 16 | r[i + 1] as u32;
            let a = v & 0xFF_FFFF;
            (if v & 0x1000_0000 != 0 { a << 5 } else { a }) as usize & 0x01FF_FFFF
        };
        let interlaced = h.vi_interlaced();
        let lines = if interlaced { 2 * acv } else { acv };
        let w = ((r[0x24] as usize >> 8 & 0x7F) * 16).min(WIDTH);
        let double = !interlaced && acv <= 300;
        let shown = if double { 2 * lines } else { lines }.min(self.height);
        Some(gx::gpu::Scan { top: addr(0x0E), bottom: addr(0x12), stride: (r[0x24] & 0xFF) as usize * 32, interlaced, double, x0: ((WIDTH - w) / 2) as u32, y0: ((self.height - shown) / 2) as u32, w: w as u32, shown: shown as u32, width: WIDTH as u32, height: self.height as u32 })
    }

    fn scan_out(&mut self) {
        let mut f = std::mem::take(&mut self.frame);
        scan_out(&self.hw, self.height, &mut f);
        self.frame = f;
    }
}

/// Image affichée, lue de la mémoire vive (YUYV) selon les registres de VI.
fn scan_out(h: &Hw, height: usize, frame: &mut Vec<u32>) {
    let r = &h.vi.r;
    if r[1] & 1 == 0 {
        frame.fill(0xFF00_0000);
        return;
    }
    let acv = h.vi_acv() as usize;
    let addr = |i: usize| {
        let v = (r[i] as u32) << 16 | r[i + 1] as u32;
        let a = v & 0xFF_FFFF;
        (if v & 0x1000_0000 != 0 { a << 5 } else { a }) as usize & 0x01FF_FFFF
    };
    let (top, bot) = (addr(0x0E), addr(0x12));
    let std = (r[0x24] & 0xFF) as usize * 32;
    let wpl = ((r[0x24] >> 8) & 0x7F) as usize * 16;
    let inter = h.vi_interlaced();
    let lines = if inter { 2 * acv } else { acv };
    let w = wpl.min(WIDTH);
    let x0 = (WIDTH - w) / 2;
    frame.fill(0xFF00_0000);
    let double = !inter && acv <= 300;
    let shown = if double { 2 * lines } else { lines }.min(height);
    let y0 = (height - shown) / 2;
    for y in 0..shown {
        let l = if double { y / 2 } else { y };
        let base = if inter && l & 1 != 0 { bot } else { top };
        let a = base + if inter { l / 2 } else { l } * std;
        if a + 2 * w > RAM_SIZE as usize {
            break;
        }
        let row = &mut frame[(y0 + y) * WIDTH + x0..][..w];
        for (x, o) in row.chunks_exact_mut(2).enumerate() {
            let s = &h.ram[a + 4 * x..a + 4 * x + 4];
            let (u, v) = (s[1] as i32 - 128, s[3] as i32 - 128);
            for (k, p) in o.iter_mut().enumerate() {
                let c = (s[2 * k] as i32 - 16) * 76310;
                let cl = |v: i32| (v >> 16).clamp(0, 255) as u32;
                *p = cl(c + 104635 * v + 32768) | cl(c - 25690 * u - 53294 * v + 32768) << 8 | cl(c + 132278 * u + 32768) << 16 | 0xFF00_0000;
            }
        }
    }
}

impl Machine for GameCube {
    fn info(&self) -> SystemInfo {
        // Sans affichage sur le processeur graphique, `frame` a la résolution interne.
        let k = self.hw.gx.gpu.as_ref().map_or(1, |g| g.k);
        SystemInfo { width: WIDTH as u32 * k, height: self.height as u32 * k, fps: self.fps, sample_rate: dsp::RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.hw.si.buttons = buttons;
        if std::env::var("GC_TRACE_FROM").ok().and_then(|v| v.parse().ok()) == Some(self.frames) {
            self.hw.trace = true;
        }
        if std::env::var("GC_VERIFY_FROM").ok().and_then(|v| v.parse().ok()) == Some(self.frames) {
            self.engine.set_verify(true);
        }
        self.run_field();
        self.frames += 1;
        self.show();
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.hw.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        Some(self.hw.exi.card.data.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        if data.len() == exi::CARD_SIZE {
            self.hw.exi.card.data = data.to_vec();
        }
    }
    fn precompile(&mut self) -> usize {
        self.hw.gx.gpu.as_mut().map_or(0, |g| g.precompile())
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = &mut self.hw.gx.gpu {
            g.set_scale(k);
            // Image de la taille annoncée, même avant la trame suivante.
            let n = WIDTH * self.height * (g.k * g.k) as usize;
            self.frame = vec![0xFF00_0000; n];
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.hw.gx.gpu.as_mut().map(|g| g.view())
    }
    fn flush(&mut self) {
        self.engine.save_cache();
        if let Some(g) = &mut self.hw.gx.gpu {
            g.save();
        }
        if let Some(d) = &self.dir {
            if std::mem::take(&mut self.hw.exi.card.dirty) {
                let t = d.join("carte_a.tmp");
                if std::fs::write(&t, &self.hw.exi.card.data).is_ok() {
                    let _ = std::fs::rename(&t, d.join("carte_a.raw"));
                }
            }
        }
    }
    fn set_verify(&mut self, on: bool) {
        self.engine.set_verify(on);
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("vérification : {} blocs, {} différences", self.engine.checked, self.engine.mismatches)];
        v.extend(self.engine.report.iter().cloned());
        v
    }
    fn stats(&self) -> String {
        let (e, h) = (&self.engine, &self.hw);
        let s = &h.gx.stats;
        let mut o = format!(
            "{} : {} régions traduites ({} instructions, {:.2} s, d'avance {:?}), {} du cache, {} blocs lents, {} attentes passées ; GX : {} dessins, {} sommets, {} triangles, {} copies, {} programmes TEV, {} textures ; sommets {:.2} s, dessin {:.2} s, copies {:.2} s",
            self.title, e.compiled, e.translated, e.compile_time, e.ahead.as_ref().map(|a| a.stats), e.loaded, e.cpu.slow_ops, e.cpu.yields_skipped + e.waits_skipped, s.draws, s.vertices, s.triangles, s.copies, h.gx.back.programs().len(), h.gx.textures.decoded, s.t_parse, s.t_raster, s.t_copy
        );
        if let Some(r) = &h.gx.gpu {
            o += &format!("\nGX sur le processeur graphique : {}", r.report());
        }
        if h.dsp.lle.executed > 0 {
            o += &format!("
DSP recompilé : {} instructions, pc {:04x}, {:?}", h.dsp.lle.executed, h.dsp.lle.c.s.pc, h.dsp.lle.c.log);
        }
        for l in h.dsp.log.iter().take(6) {
            o += &format!("\nDSP : {l}");
        }
        if let dsp::Ucode::Ax(a) = &h.dsp.ucode {
            o += &format!("\nAX : {} ms de voix, commandes inconnues {:?}", a.voices, a.unknown);
        }
        if e.checked > 0 {
            o += &format!(" vérifiés {} différences {} {:?}", e.checked, e.mismatches, e.report);
        }
        if let Ok(p) = std::env::var("GC_RAM") {
            let _ = std::fs::write(p, &h.ram);
            o += &format!(" regs {:x?}", e.cpu.s.r);
        }
        if std::env::var("GC_VI").is_ok() {
            o += &format!(" VI {:04x?} xfb {:x?}", &h.vi.r[..0x40], h.gx.xfb);
        }
        let prof = e.profile();
        let total: u64 = e.prof.iter().flatten().map(|(_, v)| v.0).sum();
        for (pc, c, n) in prof {
            o += &format!("
profil {pc:08x} {:5.1} % {n} passages", c as f64 * 100.0 / total.max(1) as f64);
        }
        if let Some(m) = &e.cpu.slow_map {
            let mut v: Vec<_> = m.iter().collect();
            v.sort_by_key(|x| std::cmp::Reverse(*x.1));
            for (k, n) in v.iter().take(25) {
                o += &format!(" {k:08x}({}/{}):{n}", *k >> 26, *k >> 1 & 1023);
            }
        }
        if !e.cpu.bad.is_empty() {
            o += &format!("\naccès invalides (pc, adresse) : {:x?}", &e.cpu.bad[..e.cpu.bad.len().min(6)]);
        }
        if !e.cpu.unknown.is_empty() {
            o += &format!("\ninstructions inconnues : {:x?}", &e.cpu.unknown[..e.cpu.unknown.len().min(6)]);
        }
        if !h.unknown.is_empty() {
            o += &format!("\nregistres inconnus : {:x?}", h.unknown.iter().take(10).collect::<Vec<_>>());
        }
        for l in &h.gx.log {
            o += &format!("\nGX : {l}");
        }
        if let Some(x) = &self.error {
            o += &format!("\nERREUR : {x}");
        }
        if let Some(a) = std::env::var("GC_PEEK").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()) {
            for i in 0..48u32 {
                let p = (a as usize & 0x01FF_FFFC) + 4 * i as usize;
                o += &format!("{}{:08x}", if i % 8 == 0 { "\n" } else { " " }, be32(&h.ram, p));
            }
        }
        o += &format!("\npc {:08x} lr {:08x} msr {:08x} fpscr {:08x} hid2 {:08x} ; champs {} ; intsr {:x} intmr {:x}", e.cpu.s.pc, e.cpu.s.lr, e.cpu.s.msr, e.cpu.s.fpscr, e.cpu.sprs[crate::ppc::SPR_HID2], h.vi.fields, h.intsr, h.intmr);
        o
    }
}
