//! Sega Dreamcast : SH-4 (module `sh4`), ARM7DI et DSP du son recompilés, PowerVR2, GD-ROM, Maple.
//!
//! - `bus` : plan mémoire, Holly, DMA, périphériques internes du SH-4 ;
//! - `pvr`, `tex`, `render` : accélérateur de tuiles, textures, dessin logiciel à plusieurs fils ;
//! - `gpu` : le même dessin par le processeur graphique, employé s'il y en a un (DC_GPU=0 l'écarte) ;
//! - `aica`, `dsp` : son ; `gdrom`, `disc` : lecteur et images ; `maple` : manette et carte mémoire ;
//! - `hle` : démarrage et appels système sans le programme de la console.
//!
//! Programme de la console (dc_boot.bin, dc_nvmem.bin) : dossier des BIOS, DC_BIOS, ou dossier du jeu.
//! Il n'est exécuté qu'avec DC_BOOT=1 ; sinon seuls ses réglages et sa police servent. DC_HLE=1 l'écarte.
use std::path::{Path, PathBuf};

use crate::sh4::Engine;
use crate::system::{Machine, SystemInfo};

pub mod aica;
pub mod bus;
pub mod disc;
pub mod dsp;
pub mod gdrom;
pub mod gpu;
pub mod hle;
pub mod maple;
pub mod pvr;
pub mod render;
pub mod tex;

use bus::{OnChip, CLOCK};

/// Événements datés, par ordre de priorité à date égale.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(usize)]
pub enum Ev {
    Line,
    Sound,
    T0,
    T1,
    T2,
    Gd,
    GdDma,
    Maple,
    Ch2,
    Sort,
    List,
    RenderIsp,
    RenderDone,
    G2a,
    G2b,
    G2c,
    G2d,
}
const N_EV: usize = 17;
const NEVER: u64 = u64::MAX;
/// Échantillons de son produits à la fois.
const SOUND_BATCH: u64 = 16;
/// Tranche maximale du processeur (cycles).
const SLICE: u64 = 20_000;

pub struct Dc {
    pub e: Box<Engine>,
    ram: Vec<u8>,
    bios: Vec<u8>,
    flash: Vec<u8>,
    flash_state: u32,
    flash_dirty: bool,
    oc: Vec<u8>,
    sb: Vec<u32>,
    g: Vec<u32>,
    istnrm: u32,
    istext: u32,
    isterr: u32,
    list_ints: u32,
    pub pvr: pvr::Pvr,
    pub aica: Box<aica::Aica>,
    pub gd: gdrom::GdRom,
    pub maple: maple::Maple,
    maple_out: Vec<(u32, Vec<u8>)>,
    pub on: OnChip,
    hle: hle::Hle,
    /// Câble : 0 VGA, 2 RVB, 3 composite.
    cable: u32,
    time: [u64; N_EV],
    slice_base: u64,
    slice_len: i64,
    line: u32,
    line_start: u64,
    line_cycles: u64,
    lines: u32,
    pub frame: Vec<u32>,
    /// Finesse du dessin, affichage sur le processeur graphique, dernière image montrée (None : lue en
    /// mémoire vidéo).
    scale: u32,
    view: Option<std::sync::Arc<crate::gpu_view::GpuView>>,
    last_show: Option<gpu::Show>,
    shown: u64,
    scanned: u64,
    frame_done: bool,
    pub frames: u64,
    samples: u64,
    rtc0: u32,
    reset_wanted: bool,
    halted: bool,
    echo: bool,
    log_aica: bool,
    /// Essais : compteur de tranches, affiché de temps en temps (DC_TRACE).
    trace: u64,
    fatal: Option<String>,
    dir: Option<PathBuf>,
    title: String,
    gd_bytes: u64,
    fps: f64,
    cpu_time: f64,
    scan_time: f64,
    sound_time: f64,
}

// SAFETY : les pointeurs internes ne visent que des champs alloués de cette machine.
unsafe impl Send for Dc {}

fn bios_files(dir: Option<&Path>) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = std::env::var_os("DC_BIOS") {
        dirs.push(d.into());
    }
    if let Some(d) = crate::system::bios_dir() {
        dirs.extend([d.join("dc"), d]);
    }
    if let Some(d) = dir {
        dirs.push(d.to_path_buf());
        dirs.extend(d.parent().map(Path::to_path_buf));
    }
    if cfg!(windows) {
        dirs.push("D:/Documents/RomCloud/_bios/dc".into());
    }
    let find = |n: &[&str], size: usize| dirs.iter().flat_map(|d| n.iter().map(move |n| d.join(n))).find_map(|p| std::fs::read(p).ok().filter(|b| b.len() == size));
    if std::env::var_os("DC_HLE").is_some() {
        return (None, None);
    }
    (find(&["dc_boot.bin"], 0x20_0000), find(&["dc_nvmem.bin", "dc_flash.bin"], 0x2_0000))
}

/// Mémoire flash d'une console neuve : région et norme vidéo du jeu.
/// En-têtes des partitions à blocs (2 : réglages, 3 : jeux) : nom, numéro, version. Les jeux vérifient les trois.
fn flash_heads(f: &mut [u8]) {
    for (at, n) in [(0x1_C000, 2), (0x1_0000, 3)] {
        if matches!(f[at], b'K' | 0xFF) && f[at + 16] == 0xFF {
            f[at..at + 16].copy_from_slice(b"KATANA_FLASH____");
            f[at + 16..at + 18].copy_from_slice(&[n, 0]);
        }
    }
}
fn new_flash(region: u8, pal: bool) -> Vec<u8> {
    let mut f = vec![0xFF; 0x2_0000];
    let sys = [b'0', b'0', region, if region == b'0' { b'0' } else { b'1' }, if pal { b'1' } else { b'0' }];
    f[0x1_A000..0x1_A005].copy_from_slice(&sys);
    f[0x1_A0A0..0x1_A0A5].copy_from_slice(&sys);
    f[0x1_A056..0x1_A05E].copy_from_slice(&[0, 0, 0, 0x12, 0x34, 0x56, 0x78, 0]);
    // Réglages (partition 2) : en-tête et un bloc de réglages (langue anglaise, stéréo, démarrage direct).
    flash_heads(&mut f);
    let mut b = [0xFFu8; 64];
    b[0..2].copy_from_slice(&5u16.to_le_bytes());
    b[2..6].fill(0);
    b[6] = 0;
    b[7] = 1;
    b[8] = 0;
    b[9] = 1;
    b[62..64].fill(0);
    let mut c = 0xFFFFu32;
    for &x in &b[..62] {
        c ^= (x as u32) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { c << 1 ^ 0x1021 } else { c << 1 };
        }
    }
    b[62..64].copy_from_slice(&(!c as u16).to_le_bytes());
    f[0x1_C040..0x1_C080].copy_from_slice(&b);
    // Plan des blocs : le premier est pris.
    f[0x1_FFC0] = 0x7F;
    f
}

impl Dc {
    fn empty(dir: Option<&Path>, disc: disc::Disc) -> Result<Box<Dc>, String> {
        let mut ram = vec![0u8; 0x100_0000 + 64];
        let (bios, flash) = bios_files(dir);
        let bios = bios.unwrap_or_default();
        let e = Engine::new(ram.as_mut_ptr(), (bios.as_ptr(), bios.len() as u32), dir, bus::h_read, bus::h_write, bus::h_burst)?;
        let mut d = Box::new(Dc {
            e,
            ram,
            bios,
            flash: flash.unwrap_or_default(),
            flash_state: 0,
            flash_dirty: false,
            oc: vec![0; 0x2000 + 8],
            sb: vec![0; 0x400],
            g: vec![0; 0x400],
            istnrm: 0,
            istext: 0,
            isterr: 0,
            list_ints: 0,
            pvr: pvr::Pvr::new(),
            aica: aica::Aica::new(dir)?,
            gd: gdrom::GdRom::new(disc),
            maple: maple::Maple::new(),
            maple_out: Vec::new(),
            on: OnChip::new(),
            hle: hle::Hle::new(),
            cable: 0,
            time: [NEVER; N_EV],
            slice_base: 0,
            slice_len: 0,
            line: 0,
            line_start: 0,
            line_cycles: 6355,
            lines: 525,
            frame: vec![0xFF00_0000; 640 * 480],
            scale: 1,
            view: None,
            last_show: None,
            shown: 0,
            scanned: 0,
            frame_done: false,
            frames: 0,
            samples: 0,
            // Horloge fixe : parties reproductibles (voir `prepare`).
            rtc0: 1_609_459_200,
            reset_wanted: false,
            halted: false,
            trace: std::env::var_os("DC_TRACE").is_some() as u64,
            log_aica: std::env::var_os("DC_AICALOG").is_some(),
            echo: std::env::var_os("DC_SERIAL").is_some(),
            fatal: None,
            dir: dir.map(Path::to_path_buf),
            title: String::new(),
            gd_bytes: 0,
            fps: 60.0,
            cpu_time: 0.0,
            scan_time: 0.0,
            sound_time: 0.0,
        });
        let o = &*d as *const Dc as usize;
        d.e.cpu.owner = o;
        d.e.cpu.oc = d.oc.as_mut_ptr();
        d.e.interp = std::env::var_os("DC_INTERP").is_some();
        match gpu::Gpu::new(dir) {
            Ok(g) => d.pvr.gpu = Some(g),
            Err(e) => eprintln!("Dreamcast : dessin logiciel ({e})"),
        }
        d.sb[0x880 / 4] = 0x1;
        d.aica.rtc = d.rtc0;
        d.spg_setup();
        let t = d.line_cycles;
        d.schedule(Ev::Line, t);
        d.schedule(Ev::Sound, CLOCK * SOUND_BATCH / 44100);
        Ok(d)
    }

    pub fn open_path(path: &Path, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
        Ok(Self::open(path, dir)?)
    }

    pub fn open(path: &Path, dir: Option<&Path>) -> Result<Box<Dc>, String> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut d = match ext.as_str() {
            "elf" | "bin" => {
                let mut d = Dc::empty(dir, disc::Disc::empty())?;
                let data = std::fs::read(path).map_err(|e| format!("{} : {e}", path.display()))?;
                d.prepare(b'1', false, true);
                if ext == "elf" || data.starts_with(b"\x7FELF") {
                    d.hle_elf(&data)?;
                } else {
                    d.hle_bin(&data);
                }
                d
            }
            _ => {
                let image = if ext == "zip" {
                    let to = match dir {
                        Some(d) => d.join("disque"),
                        None => std::env::temp_dir().join(format!("romcloud-dc-{:016x}", crate::jit::hash(path.to_string_lossy().as_bytes()))),
                    };
                    disc::unpack(path, &to)?
                } else {
                    path.to_path_buf()
                };
                let mut disc = disc::Disc::open(&image)?;
                let head = disc.header().ok_or("ce n'est pas un disque Dreamcast")?;
                let mut d = Dc::empty(dir, disc)?;
                d.title = String::from_utf8_lossy(&head[0x80..0x100]).trim().to_string();
                let area = String::from_utf8_lossy(&head[0x30..0x38]).to_string();
                let per = u32::from_str_radix(String::from_utf8_lossy(&head[0x38..0x40]).trim(), 16).unwrap_or(0);
                // Région du jeu : 0 Japon, 1 Amérique, 2 Europe.
                let (region, pal) = if area.contains('U') { (b'1', false) } else if area.contains('E') { (b'2', true) } else { (b'0', false) };
                let vga = per & 0x10 != 0 && std::env::var_os("DC_TV").is_none();
                d.prepare(region, pal, vga);
                // Par le programme de la console : seulement à la demande (il s'arrête au contrôle du disque par le
                // lecteur, dont la réponse n'est pas imitée).
                if d.bios.is_empty() || std::env::var_os("DC_BOOT").is_none() {
                    d.hle_boot()?;
                }
                d
            }
        };
        if let Some(dir) = &d.dir {
            if let Ok(v) = std::fs::read(dir.join("vmu_a1.bin")) {
                if v.len() == maple::VMU_SIZE {
                    d.maple.vmu = v;
                }
            }
            if let Ok(v) = std::fs::read(dir.join("flash.bin")) {
                if v.len() == 0x2_0000 {
                    d.flash = v;
                    flash_heads(&mut d.flash);
                    // Réglages effacés (aucun bloc pris) : ceux d'origine, sans quoi certains jeux attendent sans fin.
                    if d.flash[0x1_FFC0] == 0xFF {
                        d.flash[0x1_C000..].copy_from_slice(&new_flash(b'2', true)[0x1_C000..]);
                    }
                }
            }
        }
        // SAFETY : `e` est le premier champ de la machine, donc détruit avant la mémoire.
        unsafe { d.e.start_ahead() };
        Ok(d)
    }

    fn prepare(&mut self, region: u8, pal: bool, vga: bool) {
        if self.flash.is_empty() {
            self.flash = new_flash(region, pal);
        }
        // Une minute après la date gardée avec les réglages (sinon la console redemande l'heure) ; à défaut,
        // 1er janvier 2001 (origine en 1950).
        let last = (1..=254).map(|k| 0x1_C000 + 64 * k).filter(|&o| self.flash[o..o + 2] == [5, 0]).last();
        if let Some(o) = last {
            let t = u32::from_le_bytes(self.flash[o + 2..o + 6].try_into().unwrap());
            if t != 0 && t != u32::MAX {
                self.rtc0 = t.wrapping_add(60);
            }
        }
        self.aica.rtc = self.rtc0;
        self.cable = if vga { 0 } else { 2 };
        self.fps = if pal && !vga { 50.0 } else { 59.94 };
    }

    // --- Temps ---

    pub fn now(&self) -> u64 {
        (self.slice_base as i64 + self.slice_len - self.e.cpu.left as i64) as u64
    }
    pub fn schedule(&mut self, ev: Ev, at: u64) {
        self.time[ev as usize] = at;
        // La tranche en cours ne dépasse pas l'échéance.
        let end = (self.slice_base as i64 + self.slice_len) as u64;
        if at < end {
            let cut = (end - at.max(self.now())) as i64;
            self.slice_len -= cut;
            self.e.cpu.left -= cut as i32;
        }
    }
    fn cancel(&mut self, ev: Ev) {
        self.time[ev as usize] = NEVER;
    }
    pub fn break_slice(&mut self) {
        let left = self.e.cpu.left;
        if left > 0 {
            self.slice_len -= left as i64;
            self.e.cpu.left = 0;
        }
    }

    fn step(&mut self) {
        loop {
            let now = self.slice_base;
            let (k, t) = self.time.iter().copied().enumerate().min_by_key(|&(i, t)| (t, i)).unwrap();
            if t > now {
                break;
            }
            self.time[k] = NEVER;
            self.fire(k, t);
            if self.frame_done {
                return;
            }
        }
        let next = *self.time.iter().min().unwrap();
        let n = (next - self.slice_base).min(SLICE);
        if self.halted || self.fatal.is_some() || (self.e.cpu.sleeping != 0 && !self.e.cpu.irq_ready()) {
            // Processeur endormi : le temps saute à l'échéance.
            self.slice_base = if self.halted { next } else { self.slice_base + n };
            return;
        }
        self.slice_len = n as i64;
        self.e.cpu.left = n as i32;
        if self.trace != 0 {
            self.trace += 1;
            if self.trace % 20_000 == 0 {
                eprintln!("[{}] {} n {n} pc {:08x} sr {:08x} ist {:x} ext {:x} irq {} ev {:?}", self.frames, self.slice_base, self.e.cpu.s.pc, self.e.cpu.s.get_sr(), self.istnrm, self.istext, self.e.cpu.irq_level, self.time.iter().position(|&t| t == next));
            }
        }
        if let Err(m) = self.e.run() {
            self.fatal = Some(m);
        }
        // `left` peut finir négatif : le dépassement compte.
        let used = (self.slice_len - self.e.cpu.left as i64).max(1);
        self.slice_base += used as u64;
        self.slice_len = 0;
        self.e.cpu.left = 0;
        if self.e.cpu.hook != 0 {
            let k = self.e.cpu.hook - 1;
            self.e.cpu.hook = 0;
            self.hle_call(k);
            let used = -(self.e.cpu.left as i64);
            self.slice_base += used.max(0) as u64;
            self.e.cpu.left = 0;
            self.slice_len = 0;
        }
        if std::mem::take(&mut self.reset_wanted) && !self.hle.on {
            self.e.cpu.reset();
        }
    }

    fn fire(&mut self, k: usize, at: u64) {
        const T0: usize = Ev::T0 as usize;
        const T1: usize = Ev::T1 as usize;
        const T2: usize = Ev::T2 as usize;
        const G2A: usize = Ev::G2a as usize;
        const G2D: usize = Ev::G2d as usize;
        match k {
            T0 | T1 | T2 => self.timer_fire(k - T0, at),
            G2A..=G2D => self.g2_end((k - G2A) as u32),
            k if k == Ev::Line as usize => self.next_line(at),
            k if k == Ev::Sound as usize => self.sound(at),
            k if k == Ev::Gd as usize => {
                self.gd.fire();
                self.gd_irq();
            }
            k if k == Ev::GdDma as usize => self.gd_dma(),
            k if k == Ev::Maple as usize => self.maple_end(),
            k if k == Ev::Ch2 as usize => self.ch2_end(),
            k if k == Ev::Sort as usize => {
                self.sb[0x820 / 4] = 0;
                self.raise(bus::I_SORT);
            }
            k if k == Ev::List as usize => {
                let l = std::mem::take(&mut self.list_ints);
                self.istnrm |= l;
                self.update_irq();
            }
            k if k == Ev::RenderIsp as usize => {
                self.istnrm |= 1 << bus::I_RENDER_ISP | 1 << bus::I_RENDER_TSP;
                self.update_irq();
                self.schedule(Ev::RenderDone, at + 2000);
            }
            _ => {
                self.pvr.finish();
                self.raise(bus::I_RENDER_VIDEO);
            }
        }
    }

    fn start_render(&mut self) {
        self.pvr.start_render();
        // Durée : proportionnelle à l'image et aux triangles.
        let t = self.now() + 400_000 + self.pvr.last_tris as u64 * 60;
        self.schedule(Ev::RenderIsp, t);
    }

    // --- Balayage ---

    fn spg_setup(&mut self) {
        let load = self.pvr.reg(pvr::SPG_LOAD);
        let ctl = self.pvr.reg(pvr::SPG_CONTROL);
        let h = (load & 0x3FF) as u64 + 1;
        self.lines = (load >> 16 & 0x3FF) + 1;
        // Horloge des points : 27 MHz (VGA) ou 13,5 MHz.
        let div = self.pvr.regs[0x44 / 4] >> 23 & 1;
        let clock = if div != 0 { 27_000_000 } else { 13_500_000 };
        self.line_cycles = (h * CLOCK / clock).max(100);
        if ctl >> 4 & 1 != 0 {
            // Entrelacé : deux champs ; les lignes comptées valent une demi-ligne.
            self.line_cycles /= 2;
        }
        self.fps = CLOCK as f64 / (self.line_cycles * self.lines as u64) as f64;
        if !(40.0..=80.0).contains(&self.fps) {
            self.fps = 60.0;
        }
    }
    fn spg_status(&self) -> u32 {
        let now = self.now();
        let vb = self.pvr.reg(pvr::SPG_VBLANK);
        let blank = self.in_vblank();
        let pos = now.saturating_sub(self.line_start);
        let hs = pos * 20 < self.line_cycles;
        let _ = vb;
        self.line & 0x3FF | (self.pvr.field & 1) << 10 | (blank as u32) << 11 | (hs as u32) << 12 | (blank as u32) << 13
    }
    fn in_vblank(&self) -> bool {
        let vb = self.pvr.reg(pvr::SPG_VBLANK);
        let (start, end) = (vb & 0x3FF, vb >> 16 & 0x3FF);
        if start <= end {
            self.line >= start && self.line < end
        } else {
            self.line >= start || self.line < end
        }
    }
    fn next_line(&mut self, at: u64) {
        self.spg_setup();
        self.line += 1;
        if self.line >= self.lines {
            self.line = 0;
            self.pvr.field ^= self.pvr.interlaced() as u32;
        }
        self.line_start = at;
        self.schedule(Ev::Line, at + self.line_cycles);
        let vi = self.pvr.reg(pvr::SPG_VBLANK_INT);
        if self.line == (vi & 0x3FF).min(self.lines - 1) {
            self.raise(bus::I_VBLANK_IN);
            self.maple_vblank();
            self.frame_done = true;
        }
        if self.line == (vi >> 16 & 0x3FF).min(self.lines - 1) {
            self.raise(bus::I_VBLANK_OUT);
        }
        let hi = self.pvr.reg(pvr::SPG_HBLANK_INT);
        let comp = hi & 0x3FF;
        let hit = match hi >> 12 & 3 {
            0 => self.line == comp,
            1 => comp != 0 && self.line % comp == 0,
            2 => true,
            _ => false,
        };
        if hit {
            self.raise(bus::I_HBLANK);
        }
    }

    fn sound(&mut self, at: u64) {
        let t = std::time::Instant::now();
        for _ in 0..SOUND_BATCH {
            let c = self.gd.cdda();
            self.aica.sample(c);
        }
        self.samples += SOUND_BATCH;
        if self.samples % 44112 < SOUND_BATCH {
            self.aica.rtc = self.aica.rtc.wrapping_add(1);
        }
        self.aica_irq();
        // Dates exactes, sans dérive.
        let next = (self.samples + SOUND_BATCH) * CLOCK / 44100;
        self.schedule(Ev::Sound, next.max(at + 1));
        self.sound_time += t.elapsed().as_secs_f64();
    }

    /// Image de l'écran : celle du processeur graphique si l'affichage en montre une, sinon la mémoire vidéo.
    fn show(&mut self) {
        let want = match &self.pvr.gpu {
            Some(_) => self.pvr.shown(),
            None => Err(false),
        };
        match want {
            Ok(s) => {
                self.shown += 1;
                if self.last_show == Some(s) {
                    return;
                }
                self.last_show = Some(s);
                let g = self.pvr.gpu.as_ref().unwrap();
                if self.view.is_some() {
                    g.show(s);
                } else if let Some((px, _, _)) = g.grab(s) {
                    self.frame = px;
                }
            }
            Err(black) => {
                self.last_show = None;
                if !black && self.pvr.gpu.is_some() {
                    self.scanned += 1;
                    self.pvr.fb_scan();
                }
                let mut f = std::mem::take(&mut self.frame);
                let k = if self.view.is_some() { 1 } else { self.scale as usize };
                f.resize(640 * 480 * k * k, 0);
                if k == 1 {
                    self.pvr.scan_out(&mut f);
                } else {
                    let mut one = vec![0; 640 * 480];
                    self.pvr.scan_out(&mut one);
                    f.iter_mut().enumerate().for_each(|(i, o)| *o = one[i / (640 * k) / k * 640 + i % (640 * k) / k]);
                }
                if let (Some(_), Some(g)) = (&self.view, &self.pvr.gpu) {
                    g.show_pixels(&f);
                }
                self.frame = f;
            }
        }
    }

    fn write_saves(&mut self) {
        let Some(dir) = self.dir.clone() else { return };
        let put = |n: &str, d: &[u8]| {
            let tmp = dir.join(format!("{n}.tmp"));
            std::fs::write(&tmp, d).is_ok() && std::fs::rename(&tmp, dir.join(n)).is_ok()
        };
        if self.maple.dirty && put("vmu_a1.bin", &self.maple.vmu) {
            self.maple.dirty = false;
        }
        if self.flash_dirty && put("flash.bin", &self.flash) {
            self.flash_dirty = false;
        }
    }
}

/// Boutons de l'application → bits de la manette.
/// 0 A, 1 B, 2 X, 3 Y, 4 Start, 5 haut, 6 bas, 7 gauche, 8 droite, 9 gâchette gauche, 10 gâchette droite ;
/// 16-23 et 24-31 : stick (octets signés, X puis Y).
fn pad(b: u32) -> maple::Pad {
    let mut p = maple::Pad { x: 128, y: 128, ..Default::default() };
    for (i, k) in [(0, 2), (1, 1), (2, 10), (3, 9), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7)] {
        if b >> i & 1 != 0 {
            p.buttons |= 1 << k;
        }
    }
    p.lt = if b >> 9 & 1 != 0 { 255 } else { 0 };
    p.rt = if b >> 10 & 1 != 0 { 255 } else { 0 };
    p.x = ((b >> 16) as u8 as i8 as i32 + 128) as u8;
    p.y = ((b >> 24) as u8 as i8 as i32 + 128) as u8;
    p
}

impl Machine for Dc {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 640 * self.scale, height: 480 * self.scale, fps: self.fps, sample_rate: 44100 }
    }
    fn run_frame(&mut self, buttons: u32) {
        let t = std::time::Instant::now();
        self.maple.pad = pad(buttons);
        self.frame_done = false;
        let limit = self.slice_base + CLOCK / 20;
        while !self.frame_done && self.slice_base < limit {
            self.step();
        }
        self.cpu_time += t.elapsed().as_secs_f64();
        self.frames += 1;
        let t = std::time::Instant::now();
        self.show();
        self.scan_time += t.elapsed().as_secs_f64();
        if self.frames % 300 == 0 {
            self.write_saves();
        }
    }
    fn set_internal_scale(&mut self, k: u32) {
        if let Some(g) = &mut self.pvr.gpu {
            g.set_scale(k);
            self.scale = g.k;
            self.last_show = None;
            if self.view.is_none() {
                self.frame = vec![0xFF00_0000; (640 * 480 * self.scale * self.scale) as usize];
            }
        }
    }
    fn gpu_view(&mut self) -> Option<std::sync::Arc<crate::gpu_view::GpuView>> {
        let v = self.pvr.gpu.as_ref()?.view();
        self.view = Some(v.clone());
        self.last_show = None;
        // Image gardée à la taille de la console : elle ne sert plus qu'aux écrans lus en mémoire vidéo.
        self.frame = vec![0xFF00_0000; 640 * 480];
        self.pvr.gpu.as_ref()?.show_pixels(&self.frame);
        Some(v)
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.aica.out);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        Some(self.maple.vmu.clone())
    }
    fn load_ram(&mut self, data: &[u8]) {
        if data.len() == maple::VMU_SIZE {
            self.maple.vmu = data.to_vec();
        }
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.write_saves();
        self.e.save_cache();
        if let Some(g) = &self.pvr.gpu {
            g.save_cache();
        }
    }
    fn stats(&self) -> String {
        let s = &self.e.cpu.s;
        let mut t = format!(
            "Dreamcast « {} » : {} images, {} ; SH-4 pc {:08X} pr {:08X} sr {:08X}, {} régions ({} traduites, {} instructions, {:.2} s, d'avance {:?}, {} invalidées, {} attentes passées) ; {} ; PVR {} dessins, {} triangles, scènes {:.2} s, attente {:.2} s, écriture {:.2} s, affichage {:.2} s ; total {:.2} s ; son {:.2} s ; disque {} Ko",
            self.title,
            self.frames,
            if self.hle.on { "démarrage simulé" } else { "programme de la console" },
            s.pc,
            s.pr,
            s.get_sr(),
            self.e.blocks(),
            self.e.translated,
            self.e.instructions,
            self.e.compile_time,
            self.e.ahead.as_ref().map(|a| a.stats),
            self.e.invalidated,
            self.e.waits_skipped,
            self.aica.stats(),
            self.pvr.renders,
            self.pvr.tri_count,
            self.pvr.build_time,
            self.pvr.wait_time,
            self.pvr.pack_time,
            self.scan_time,
            self.cpu_time,
            self.sound_time,
            self.gd_bytes / 1024
        );
        t += &format!(" ; ISTNRM {:08X} EXT {:X} IML6 {:08X} IML4 {:08X} IML2 {:08X}", self.istnrm, self.istext, self.sb[0x930 / 4], self.sb[0x920 / 4], self.sb[0x910 / 4]);
        if let Some(g) = &self.pvr.gpu {
            t += &format!("\n{} : {} images montrées, {} écrans lus en mémoire, {} images ramenées ; {}", g.name, self.shown, self.scanned, self.pvr.gpu_reads, g.sync());
        }
        if let Some(f) = std::env::var_os("DC_RAM") {
            let _ = std::fs::write(f, &self.ram);
        }
        if let Some(p) = &self.e.profile {
            let mut l: Vec<_> = p.iter().collect();
            l.sort_by_key(|x| std::cmp::Reverse(x.1));
            for (pc, n) in l.iter().take(12) {
                t += &format!("\n  {pc:08X} : {n}");
            }
        }
        if let Some(m) = &self.fatal {
            t += &format!(" ; ARRÊT : {m}");
        }
        t
    }
    fn set_verify(&mut self, on: bool) {
        self.e.set_verify(on);
        self.aica.set_verify(on);
    }
    fn verify_report(&self) -> Vec<String> {
        let mut v = vec![format!("SH-4 : {} blocs vérifiés, {} différents ; ARM7 : {} blocs, {} différents", self.e.checked, self.e.mismatches, self.aica.checked, self.aica.mismatches)];
        v.extend(self.e.report.iter().cloned());
        v
    }
}
