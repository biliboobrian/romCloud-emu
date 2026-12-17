//! Xbox : processeur recompilé (`x86`), noyau en HLE, NV2A (file de commandes, programmes de sommets et
//! combineurs traduits), son AC97. Aucun BIOS : les fonctions du noyau sont fournies par `exports`.
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use crate::system::{Machine, SystemInfo};
use crate::x86::engine::{Engine, Event};
use crate::x86::mem::Device;
use crate::x86::{self, Cpu};

mod ac97;
mod crypto;
pub mod exports;
pub mod fs;
pub mod gpu;
pub mod kernel;
mod names;
pub mod nv2a;
mod ohci;
mod ps;
mod raster;
mod vp;
pub mod xbe;

use fs::{Volume, Xiso};
use kernel::{Kernel, State, Sys, CPU_HZ, HLE_BASE, HLE_END, KDATA, RAM};

/// Jeu d'instructions ARM64, pour vérifier à la compilation que le code traduit y est géré.
#[cfg(test)]
fn arm64_compiles(f: cranelift_codegen::ir::Function) -> bool {
    use cranelift_codegen::settings;
    let isa = cranelift_codegen::isa::lookup_by_name("aarch64-linux-android").unwrap().finish(settings::Flags::new(settings::builder())).unwrap();
    let mut ctx = cranelift_codegen::Context::for_function(f);
    let ok = ctx.compile(&*isa, &mut Default::default()).is_ok_and(|c| c.buffer.relocs().is_empty());
    ok
}

pub const WIDTH: usize = 640;
pub const HEIGHT: usize = 480;

/// Périphériques vus par le processeur.
struct Bus {
    nv: Rc<RefCell<nv2a::Nv2a>>,
    ac: Rc<RefCell<ac97::Ac97>>,
    usb: Rc<RefCell<ohci::Ohci>>,
    apu: Vec<u32>,
    clock: Rc<RefCell<u64>>,
}

impl Device for Bus {
    fn read(&mut self, a: u32, size: u32) -> Option<u32> {
        Some(match a {
            0xFD00_0000..=0xFDFF_FFFF => self.nv.borrow_mut().read(a, size),
            0xFE80_0000..=0xFE87_FFFF => {
                let v = self.apu[(a as usize & 0x7_FFFF) / 4];
                v >> (8 * (a & 3)) & if size == 4 { !0 } else { (1 << (8 * size)) - 1 }
            }
            0xFEC0_0000..=0xFEC0_0FFF => self.ac.borrow_mut().read(a & 0xFFF, size),
            0xFED0_0000..=0xFED0_0FFF => self.usb.borrow_mut().read(a & 0xFFF),
            0xFED0_8000..=0xFED0_8FFF => 0,
            0xFEF0_0000..=0xFEF0_0FFF => 0,
            0xFF00_0000..=0xFFFF_FFFF => 0,
            _ => return None,
        })
    }
    fn write(&mut self, a: u32, size: u32, v: u32) -> bool {
        match a {
            0xFD00_0000..=0xFDFF_FFFF => self.nv.borrow_mut().write(a, size, v),
            0xFE80_0000..=0xFE87_FFFF => {
                let w = &mut self.apu[(a as usize & 0x7_FFFF) / 4];
                let m = (if size == 4 { !0 } else { (1u32 << (8 * size)) - 1 }) << (8 * (a & 3));
                *w = *w & !m | v << (8 * (a & 3)) & m;
            }
            0xFEC0_0000..=0xFEC0_0FFF => self.ac.borrow_mut().write(a & 0xFFF, size, v),
            0xFED0_0000..=0xFED0_0FFF => self.usb.borrow_mut().write(a & 0xFFF, v),
            0xFED0_8000..=0xFED0_8FFF | 0xFEF0_0000..=0xFEF0_0FFF | 0xFF00_0000..=0xFFFF_FFFF => {}
            _ => return false,
        }
        true
    }
    fn port_in(&mut self, port: u16, _size: u32) -> u32 {
        match port {
            // Horloge ACPI : 3,375 MHz.
            0x8008 => (*self.clock.borrow() as u128 * 3_375_000 / CPU_HZ as u128) as u32,
            _ => 0,
        }
    }
    fn port_out(&mut self, _port: u16, _size: u32, _v: u32) {}
    fn guard_hit(&mut self, page: u32) {
        if let Some(g) = self.nv.borrow_mut().gpu.as_mut() {
            g.page_hit(page);
        }
    }
    fn guard_changes(&mut self, out: &mut Vec<(u32, u32, bool)>) {
        if let Some(g) = self.nv.borrow_mut().gpu.as_mut() {
            g.take_guards(out);
        }
    }
}

pub struct Xbox {
    /// (Avant `cpu`, dont il lit la mémoire par d'autres fils.)
    pub eng: Engine,
    pub cpu: Box<Cpu>,
    pub k: Kernel,
    nv: Rc<RefCell<nv2a::Nv2a>>,
    ac: Rc<RefCell<ac97::Ac97>>,
    usb: Rc<RefCell<ohci::Ohci>>,
    clock: Rc<RefCell<u64>>,
    frame: Vec<u32>,
    frames: u64,
    audio: Vec<i16>,
    dir: Option<PathBuf>,
    cpu_ns: u64,
    total_ns: u64,
    idle_cycles: u64,
    last_slice: u64,
}

// SAFETY : une machine n'est utilisée que par un fil à la fois ; les Rc ne sortent pas d'elle.
unsafe impl Send for Xbox {}

impl Xbox {
    /// Jeu depuis un fichier : image XDVDFS (lue au fil du disque) ou exécutable XBE (son dossier devient le
    /// disque).
    pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
        Ok(Self::from_path(path, dir)?)
    }
    pub fn from_path(path: &Path, dir: Option<&Path>) -> Result<Box<Xbox>, String> {
        let is_xbe = {
            let mut h = [0u8; 4];
            let mut f = std::fs::File::open(path).map_err(|e| format!("{} : {e}", path.display()))?;
            std::io::Read::read_exact(&mut f, &mut h).map_err(|e| e.to_string())?;
            &h == b"XBEH"
        };
        if is_xbe {
            let data = std::fs::read(path).map_err(|e| e.to_string())?;
            let vol = Volume::Dir { path: path.parent().unwrap_or(Path::new(".")).to_path_buf(), write: false };
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or("default.xbe".into());
            Self::start(data, vol, &name, dir)
        } else {
            let vol = Volume::Iso(Arc::new(Xiso::open(path)?));
            let (mut n, _, _) = vol.open("default.xbe", Default::default()).map_err(|_| "default.xbe absent du disque".to_string())?;
            let size = n.size();
            let data = n.read(0, size as usize);
            Self::start(data, vol, "default.xbe", dir)
        }
    }
    pub fn new(data: Vec<u8>, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
        Ok(Self::start(data, Volume::Ram(Arc::new(Mutex::new(Default::default()))), "default.xbe", dir)?)
    }

    fn start(data: Vec<u8>, disc: Volume, name: &str, dir: Option<&Path>) -> Result<Box<Xbox>, String> {
        let tag = crate::jit::hash_fast(&data);
        let image = xbe::Xbe::parse(data)?;
        let mut cpu = Cpu::new(RAM);
        // Mémoire vive : fenêtre du noyau, et fenêtre de la carte graphique.
        cpu.mem.map(0x8000_0000, 0, RAM / 4096, true);
        cpu.mem.map(0xF000_0000, 0, RAM / 4096, true);
        let eng = Engine::new(&mut cpu, dir, tag)?;
        let nv = Rc::new(RefCell::new(nv2a::Nv2a::new(cpu.mem.ram.as_ptr() as usize, RAM)?));
        let ac = Rc::new(RefCell::new(ac97::Ac97::new(cpu.mem.ram.as_ptr() as usize, RAM)));
        let usb = Rc::new(RefCell::new(ohci::Ohci::new(cpu.mem.ram.as_ptr() as usize, RAM)));
        let clock = Rc::new(RefCell::new(0));
        cpu.mem.dev = Box::new(Bus { nv: nv.clone(), ac: ac.clone(), usb: usb.clone(), apu: vec![0; 0x8_0000 / 4], clock: clock.clone() });
        let mut k = Kernel::new(image);
        // Pages basses (données du noyau) et hautes (instance graphique) réservées.
        k.phys[..0x20].fill(false);
        let top = RAM / 4096;
        k.phys[top - 16..].fill(false);
        let part = |n: u32| match dir {
            Some(d) => {
                let p = d.join("hdd").join(format!("partition{n}"));
                let _ = std::fs::create_dir_all(&p);
                Volume::Dir { path: p, write: true }
            }
            None => Volume::Ram(Arc::new(Mutex::new(Default::default()))),
        };
        k.volumes.insert("\\device\\cdrom0".into(), disc);
        for n in 0..=7 {
            k.volumes.insert(format!("\\device\\harddisk0\\partition{n}"), part(n));
        }
        k.links.insert("\\??\\d:".into(), "\\Device\\CdRom0".into());
        k.links.insert("\\??\\cdrom0:".into(), "\\Device\\CdRom0".into());
        let mut x = Box::new(Xbox { cpu, eng, k, nv, ac, usb, clock, frame: vec![0xFF00_0000; WIDTH * HEIGHT], frames: 0, audio: Vec::new(), dir: dir.map(Path::to_path_buf), cpu_ns: 0, total_ns: 0, idle_cycles: 0, last_slice: 0 });
        x.eng.hle = HLE_BASE..HLE_END;
        if !cfg!(test) && std::env::var("XBOX_GPU").as_deref() != Ok("0") {
            if let Err(e) = x.enable_gpu(&gpu::Opts::from_env()) {
                gpu::log(&format!("[xbox] dessin logiciel : {e}"));
            }
        }
        x.load(&format!("\\Device\\CdRom0\\{name}"))?;
        let text = x.k.xbe.sections.iter().filter(|s| s.flags & 4 != 0).map(|s| s.vaddr..s.vaddr.saturating_add(s.vsize)).collect();
        let entry = x.k.xbe.entry;
        // SAFETY : `eng` est détruit avant `cpu`.
        unsafe { x.eng.start_ahead(&x.cpu, text, entry) };
        Ok(x)
    }

    /// Dessin du NV2A sur le processeur graphique (Err : aucun utilisable, le dessin logiciel reste).
    pub fn enable_gpu(&mut self, o: &gpu::Opts) -> Result<(), String> {
        let g = gpu::Gpu::new(self.cpu.mem.ram.as_ptr() as usize, RAM, self.dir.as_deref(), o)?;
        gpu::log(&format!("[xbox] dessin sur le processeur graphique : {}", g.name));
        self.nv.borrow_mut().gpu = Some(g);
        Ok(())
    }

    fn sys(&mut self) -> Sys<'_> {
        Sys { cpu: &mut self.cpu, eng: &mut self.eng, k: &mut self.k }
    }

    fn load(&mut self, image_path: &str) -> Result<(), String> {
        let fs = KDATA + 0x2000;
        self.cpu.seg_base[x86::FS] = fs;
        let mut s = self.sys();
        s.init_data(image_path);
        s.w32(fs, !0);
        s.w32(fs + 0x1C, fs);
        s.w32(fs + 0x20, fs + 0x28);
        let x = s.k.xbe.clone();
        let image = x.image.max(x.headers);
        if !s.commit(x.base, image.div_ceil(4096)) {
            return Err("image trop grande".into());
        }
        let h: Vec<u8> = x.data[..(x.headers as usize).min(x.data.len())].to_vec();
        s.cpu.mem.put_bytes(x.base, &h);
        for (i, sec) in x.sections.iter().enumerate() {
            // Toutes les sections, préchargées ou non (XeLoadSection ne fait plus que compter).
            s.load_section(i);
            let n = s.r32(sec.header + 0x18);
            s.w32(sec.header + 0x18, n + 1);
        }
        // Table des imports.
        let mut a = x.thunks;
        loop {
            let v = s.r32(a);
            if v == 0 {
                break;
            }
            let ord = v & 0x1FF;
            let t = match exports::DATA.iter().find(|d| d.0 == ord) {
                Some(d) => KDATA + d.1,
                None => HLE_BASE + 4 * ord,
            };
            s.w32(a, t);
            a += 4;
        }
        let t = s.create_thread(0, x.stack.max(0x1_0000), 0, x.entry, 0, false, 0);
        s.resume(t);
        Ok(())
    }

    /// Avance jusqu'à `target` cycles.
    fn run_until(&mut self, target: u64) {
        loop {
            let now = self.cpu.tsc;
            if now >= target || self.k.halted.is_some() {
                break;
            }
            *self.clock.borrow_mut() = now;
            self.nv.borrow_mut().timer = now;
            self.sys().tick();
            self.sys().update_clock();
            let mut lines = 0;
            if self.nv.borrow().irq() {
                lines |= 1 << 3;
            }
            if self.ac.borrow().irq() {
                lines |= 1 << 6;
            }
            if self.usb.borrow().irq() {
                lines |= 1 << 1;
            }
            self.sys().service(lines);
            self.sys().wake();
            self.sys().preempt();
            let ms = CPU_HZ / 1000;
            if now / ms != self.last_slice {
                self.last_slice = now / ms;
                self.sys().yield_now();
                self.usb.borrow_mut().frame();
            }
            if !self.sys().running() {
                if self.sys().any_ready() {
                    self.sys().switch();
                    continue;
                }
                // Tout attend : avance jusqu'à la prochaine échéance (au plus 1 ms, trame USB).
                let due = self.sys().next_deadline().map_or(u64::MAX, |d| (d as u128 * CPU_HZ as u128 / 10_000_000) as u64 + 1);
                let next = due.max(now + 1).min(target).min((now / ms + 1) * ms);
                self.idle_cycles += next - now;
                self.cpu.tsc = next;
                continue;
            }
            // Tranche : jusqu'à la milliseconde suivante au plus.
            let slice = ((now / ms + 1) * ms).min(target).saturating_sub(now).clamp(1, 1_000_000) as i32;
            self.cpu.budget0 = slice;
            self.cpu.budget = slice;
            let t0 = std::time::Instant::now();
            while self.cpu.budget > 0 && self.k.halted.is_none() {
                match self.eng.run(&mut self.cpu) {
                    Event::Budget => break,
                    Event::Hle(a) => self.sys().hle(a),
                    Event::Fault(v) => self.sys().fault(v),
                }
                if !self.sys().running() {
                    break;
                }
                // Une interruption demandée pendant la tranche n'attend pas sa fin.
                if self.nv.borrow().irq() && self.k.irqs.contains_key(&3) && self.sys().irql() < 23 && self.cpu.eflags & x86::IF != 0 {
                    break;
                }
                if !self.k.dpcs.is_empty() {
                    break;
                }
            }
            self.cpu_ns += t0.elapsed().as_nanos() as u64;
            let spent = (self.cpu.budget0 as i64 - self.cpu.budget as i64).max(0) as u64;
            self.cpu.tsc += spent;
            self.cpu.budget = 0;
            self.cpu.budget0 = 0;
        }
    }

    pub fn debug_text(&self) -> &str {
        &self.k.debug
    }
    pub fn halted(&self) -> Option<&str> {
        self.k.halted.as_deref()
    }
}

impl Machine for Xbox {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: WIDTH as u32, height: HEIGHT as u32, fps: 60.0, sample_rate: 48000 }
    }
    fn run_frame(&mut self, buttons: u32) {
        let t0 = std::time::Instant::now();
        self.usb.borrow_mut().buttons = buttons;
        let start = self.frames as u128 * CPU_HZ as u128 / 60;
        self.frames += 1;
        let end = (self.frames as u128 * CPU_HZ as u128 / 60) as u64;
        // Son par quarts d'image : les tampons AC97 avancent au fil du temps.
        for q in 1..=4u64 {
            let t = start as u64 + (end - start as u64) * q / 4;
            self.run_until(t);
            self.ac.borrow_mut().run(200, &mut self.audio);
        }
        self.nv.borrow_mut().vblank();
        self.nv.borrow_mut().end_frame(&mut self.frame, WIDTH, HEIGHT);
        self.cpu.mem.sync_guards();
        self.total_ns += t0.elapsed().as_nanos() as u64;
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        None
    }
    fn load_ram(&mut self, _data: &[u8]) {}
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        if self.dir.is_some() {
            self.eng.save_cache();
        }
        if let Some(g) = self.nv.borrow_mut().gpu.as_mut() {
            g.save();
        }
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = self.nv.borrow_mut().gpu.as_mut() {
            g.set_scale(k);
        }
        self.cpu.mem.sync_guards();
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        self.nv.borrow_mut().gpu.as_mut().map(|g| g.view())
    }
    fn stats(&self) -> String {
        let nv = self.nv.borrow();
        let ms = |n: u64| n as f64 / 1e6 / self.frames.max(1) as f64;
        let insns = self.cpu.tsc - self.idle_cycles;
        let mut s = format!(
            "{} ; {}\n{} appels du noyau, {} fils ; {:.0} M instructions ({:.0} MIPS hors dessin) ; par image : {:.2} ms dont processeur et noyau {:.2} ms (dessin compris {:.2} ms)\nNV2A : {} dessins, {} triangles, {} pixels, {} images affichées",
            self.k.xbe.title,
            self.eng.stats(),
            self.k.calls,
            self.k.threads.len(),
            insns as f64 / 1e6,
            insns as f64 / (self.cpu_ns.saturating_sub(nv.draw_ns) as f64 / 1e3).max(1.0),
            ms(self.total_ns),
            ms(self.cpu_ns),
            ms(nv.draw_ns),
            nv.draws,
            nv.triangles,
            nv.pixels,
            nv.frame
        );
        if let Some(g) = &nv.gpu {
            s.push_str(&format!("\n{}", g.stats_line()));
        }
        if !self.k.unknown.is_empty() {
            s.push_str(&format!("\nfonctions du noyau non fournies : {:?}", self.k.unknown.iter().map(|(o, n)| (exports::name(*o), n)).collect::<Vec<_>>()));
        }
        if let Some(h) = &self.k.halted {
            s.push_str(&format!("\narrêtée : {h}"));
        }
        if !self.k.debug.is_empty() {
            s.push_str(&format!("\nsortie de débogage : {}", self.k.debug.trim_end()));
        }
        if std::env::var_os("XBOX_THREADS").is_some() {
            for t in &self.k.threads {
                s.push_str(&format!("\nfil {} {:?} prio {} eip {:08x} esp {:08x} attente {:x?}", t.id, t.state, t.prio, t.ctx.eip, t.ctx.r[4], t.wait.as_ref().map(|w| (&w.objs, w.deadline))));
            }
            s.push_str(&format!("\ncourant {} eip {:08x} fs:24 {:?}", self.k.cur, self.cpu.eip, self.k.threads.iter().filter(|t| t.state == State::Ready).count()));
        }
        s
    }
    fn set_verify(&mut self, on: bool) {
        if on {
            let cpu: *mut Cpu = &mut *self.cpu;
            // SAFETY : `eng` et `cpu` sont deux champs distincts.
            self.eng.set_verify(unsafe { &mut *cpu }, true);
        }
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("{} régions vérifiées, {} différences", self.eng.verified, self.eng.mismatches)];
        v.extend(self.eng.report.iter().cloned());
        v
    }
}
