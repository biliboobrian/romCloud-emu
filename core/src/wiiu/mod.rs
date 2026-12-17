//! Nintendo Wii U : trois cœurs Espresso recompilés (`ppc`), Cafe OS simulé, GX2 et nuanceurs Latte (Cranelift),
//! dessin logiciel. Aucun micrologiciel de la console ; titres déjà déchiffrés et programmes libres seulement.
pub mod ax;
pub mod coreinit;
pub mod fmath;
pub mod font;
pub mod fs;
pub mod fsapi;
pub mod gfx;
pub mod gpu;
pub mod gx2;
pub mod heap;
pub mod latte;
pub mod loader;
pub mod mem;
pub mod misc;
pub mod net;
pub mod os;
pub mod osscreen;
pub mod raster;
#[cfg(test)]
mod tests;
pub mod tex;
pub mod tile;

use std::path::Path;

use crate::ppc::engine::Engine;
use crate::ppc::{Bus, Config, Cpu};
use crate::system::{Machine, SystemInfo};
use os::Os;

pub const WIDTH: usize = 1280;
pub const HEIGHT: usize = 720;
/// Médaillon du GamePad.
pub const INSET: (u32, u32) = (427, 240);

pub struct WiiU {
    pub engine: Engine,
    pub os: Box<Os>,
    frame: Vec<u32>,
    error: Option<String>,
}

// SAFETY : la machine possède tout ce que ses pointeurs désignent.
unsafe impl Send for WiiU {}

/// Programme ou titre Wii U (fichier rpx, wuhb, elf PowerPC hors du noyau GameCube, dossier de titre déchiffré).
pub fn is_wiiu(path: &Path) -> bool {
    use std::io::Read;
    if path.is_dir() {
        return path.join("code").is_dir() && path.join("meta").is_dir();
    }
    let mut h = [0u8; 0x34];
    if std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut h)).is_err() {
        return false;
    }
    h.starts_with(b"WUHB") || loader::is_rpl(&h) || loader::is_elf(&h) && h[0x18] < 0x80
}

impl WiiU {
    pub fn open(path: &Path, dir: Option<&Path>) -> Result<Box<WiiU>, String> {
        let content = fs::Content::open(path)?;
        if let Some(d) = dir {
            let _ = std::fs::create_dir_all(d);
        }
        let mut os = Os::new(content, dir);
        if !cfg!(test) && std::env::var("WIIU_GPU").as_deref() != Ok("0") {
            if let Err(e) = os.gx.gpu.enable_hw(dir, &gfx::Opts::from_env()) {
                gfx::log(&format!("[wiiu] dessin logiciel : {e}"));
            }
        }
        let bus = Bus { ctx: &mut *os as *mut Os as *mut _, read: os::bus_read, write: os::bus_write, hle: os::bus_hle, ..Bus::default() };
        let mut cpu = Cpu::new(Config { hle: true, ..Config::ESPRESSO }, os.mem.areas(), bus);
        cpu.sprs[crate::ppc::SPR_HID2] = crate::ppc::HID2_LSQE | crate::ppc::HID2_PSE | crate::ppc::HID2_LCE;
        cpu.s.msr = crate::ppc::MSR_FP | crate::ppc::MSR_EE;
        cpu.mode_changed();
        let mut engine = Engine::new(cpu, dir)?;
        os.cpu = &mut *engine.cpu;
        let d = os.fs.program().ok_or("programme illisible")?;
        let name = path.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        let m = os.load_module(&name, &d)?;
        let (entry, stack) = (os.ld.modules[m].entry, os.ld.modules[m].stack);
        os.sda = os.ld.modules[m].sda;
        misc::init(&mut os);
        coreinit::default_threads(&mut os, entry, stack);
        heap::init(&mut os);
        // Modules liés : leur point d'entrée (poignée, chargement) d'abord, puis __preinit_user, puis le programme.
        let mut first: Vec<(u32, [u32; 3])> = os.ld.modules.iter().enumerate().filter(|(i, k)| *i != m && !k.hle && k.entry != 0).map(|(_, k)| (k.entry, [k.handle, 1, 0])).collect();
        if let Some(&f) = os.ld.modules[m].exports.get("__preinit_user") {
            let p = os.sys_alloc(16, 16);
            for (i, b) in [0usize, 2, 1].into_iter().enumerate() {
                let h = os.heap.base[b];
                os.mem.w32(p + 4 * i as u32, h);
            }
            first.push((f, [p, p + 4, p + 8]));
        }
        os.start_main(first);
        // SAFETY : `engine` est le premier champ de la machine, donc détruit avant la mémoire.
        unsafe { engine.start_ahead(mem::CODE..os.ld.code_next.clamp(mem::CODE, mem::CODE + mem::CODE_LEN)) };
        Ok(Box::new(WiiU { engine, os, frame: vec![0xFF00_0000; WIDTH * HEIGHT], error: None }))
    }

    /// Copie une image, agrandie ou réduite au plus près, dans un rectangle (x, y, l, h) de l'image montrée.
    fn blit(frame: &mut [u32], src: &[u32], (sw, sh): (usize, usize), (x0, y0, w, h): (usize, usize, usize, usize)) {
        for y in 0..h {
            let row = &src[(y * sh / h) * sw..][..sw];
            let out = &mut frame[(y0 + y) * WIDTH + x0..][..w];
            if sw == w {
                out.copy_from_slice(row);
            } else {
                for (x, o) in out.iter_mut().enumerate() {
                    *o = row[x * sw / w];
                }
            }
        }
    }

    /// Image d'un écran (0 TV, 1 GamePad) : largeur, hauteur, pixels 0xAABBGGRR.
    fn screen(&self, k: usize) -> Option<gx2::Image> {
        if let Some(a) = osscreen::front(&self.os, k) {
            let (pitch, w, h) = osscreen::DIM[k];
            let mut v = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for p in self.os.mem.bytes(a + 4 * y * pitch, 4 * w).chunks_exact(4) {
                    v.push(p[0] as u32 | (p[1] as u32) << 8 | (p[2] as u32) << 16 | 0xFF00_0000);
                }
            }
            return (v.len() == (w * h) as usize).then_some(gx2::Image::Cpu(w as usize, h as usize, std::sync::Arc::new(v)));
        }
        self.os.gx.shown(k)
    }

    fn compose(&mut self) {
        use gx2::Image;
        let view = self.os.io.view;
        let main = (view == 1) as usize;
        // L'écran demandé, ou l'autre s'il ne montre rien ; le GamePad en médaillon.
        let a = self.screen(main).or_else(|| self.screen(main ^ 1));
        let b = if view == 2 { self.screen(1) } else { None };
        let (iw, ih) = (INSET.0 as usize, INSET.1 as usize);
        let inset = (WIDTH - iw - 16, HEIGHT - ih - 16, iw, ih);
        let hw = matches!(a, Some(Image::Hw(_))) || matches!(b, Some(Image::Hw(_)));
        if let (true, Some(h)) = (hw, self.os.gx.gpu.hw.as_mut()) {
            // Images gardées par le processeur graphique : composées là-bas.
            fn src(i: &Image) -> gfx::Src<'_> {
                match i {
                    Image::Hw(s) => gfx::Src::Shot(s),
                    Image::Cpu(w, h, p) => gfx::Src::Cpu(p, *w as u32, *h as u32),
                }
            }
            let mut items = Vec::new();
            if let Some(i) = &a {
                items.push((src(i), [0, 0, WIDTH as u32, HEIGHT as u32]));
            }
            if let Some(i) = &b {
                items.push((src(i), [inset.0 as u32, inset.1 as u32, iw as u32, ih as u32]));
            }
            h.compose(&items, WIDTH as u32, HEIGHT as u32, &mut self.frame);
            return;
        }
        match &a {
            Some(Image::Cpu(w, h, p)) => Self::blit(&mut self.frame, p, (*w, *h), (0, 0, WIDTH, HEIGHT)),
            _ => self.frame.fill(0xFF00_0000),
        }
        if let Some(Image::Cpu(w, h, p)) = &b {
            Self::blit(&mut self.frame, p, (*w, *h), inset);
        }
        if let Some(v) = self.os.gx.gpu.hw.as_ref().and_then(|h| h.has_view()) {
            v.upload(&self.frame, WIDTH as u32, HEIGHT as u32);
        }
    }
}

impl Machine for WiiU {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: WIDTH as u32, height: HEIGHT as u32, fps: 60000.0 / 1001.0, sample_rate: ax::RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.os.io.set_buttons(buttons);
        if self.error.is_none() && self.os.exited.is_none() {
            if let Err(e) = self.os.run_frame(&mut self.engine) {
                self.error = Some(e);
            }
        }
        self.compose();
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.os.ax.out);
    }
    /// Les sauvegardes sont des fichiers du dossier du jeu.
    fn save_ram(&self) -> Option<Vec<u8>> {
        None
    }
    fn load_ram(&mut self, _data: &[u8]) {}
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.engine.save_cache();
        self.os.gx.flush();
    }
    fn set_internal_scale(&mut self, k: u32) {
        self.os.gx.gpu.set_scale(k);
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.os.gx.gpu.hw.as_mut().map(|h| h.view())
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
        let (e, o) = (&self.engine, &self.os);
        let mut s = format!("{} : {} régions traduites ({} instructions, {:.2} s, d'avance {:?}), {} du cache, {} appels du système, {} instructions lentes", o.fs.title(), e.compiled, e.translated, e.compile_time, e.ahead.as_ref().map(|a| a.stats), e.loaded, o.calls, e.cpu.slow_ops.saturating_sub(o.calls));
        s += &o.gx.describe();
        s += &format!(" ; son : {} pas, {} pas de voix", o.ax.ticks, o.ax.played);
        if let Some(x) = &o.exited {
            s += &format!("\nFIN : {x}");
        }
        if let Some(x) = &self.error {
            s += &format!("\nERREUR : {x}");
        }
        for l in o.log.iter().take(30) {
            s += &format!("\n{l}");
        }
        for l in o.io.reports.iter().take(30) {
            s += &format!("\nOSReport : {l}");
        }
        if !o.unknown.is_empty() {
            s += "\nfonctions non gérées :";
            for (k, n) in &o.unknown {
                s += &format!(" {k} ×{n}");
            }
        }
        if !e.cpu.unknown.is_empty() {
            s += &format!("\ninstructions inconnues : {:x?}", &e.cpu.unknown[..e.cpu.unknown.len().min(6)]);
        }
        if o.mem.bad > 0 {
            s += &format!("\naccès invalides : {}", o.mem.bad);
        }
        if std::env::var("WIIU_THREADS").is_ok() {
            s += &o.describe();
        }
        if let Some(m) = &e.cpu.slow_map {
            let mut v: Vec<_> = m.iter().filter(|x| x.0 >> 26 != 1).collect();
            v.sort_by_key(|x| std::cmp::Reverse(*x.1));
            for (k, n) in v.iter().take(16) {
                s += &format!(" {k:08x}({}/{}):{n}", *k >> 26, *k >> 1 & 1023);
            }
        }
        s
    }
}
