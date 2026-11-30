//! Gridlee (Videa, 1982) : 6809 à 1,25 MHz, image de 4 bits par point en RAM, 32 sprites, boule. Son : le
//! générateur de tons ; les effets analogiques n'y sont pas.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::cpu::m6809::{self, Irq, M6809};
use super::cpu::sem::{Host, SemCore};
use super::cpu::{translators_hash, Span};
use super::romset::RomSet;
use super::Driver;
use crate::system::{Machine, SystemInfo};

const CLOCK: u32 = 1_250_000;
const LINE: u32 = 80;
const LINES: u32 = 264;
const RATE: u32 = 44_100;
const H: usize = 240;

#[derive(Clone)]
struct Bus {
    mem: Vec<u8>,
    buttons: u32,
    flip: bool,
    palette: u8,
    vblank: bool,
    track: [u8; 4],
    last_in: [u8; 2],
    last_out: [u8; 2],
    rand: Arc<Vec<u8>>,
    time: u64,
    block: u32,
    watchdog: u32,
    tone_step: u32,
    tone_volume: u8,
    sync: bool,
    dirty: bool,
    nvram_dirty: bool,
    code_map: Vec<bool>,
}

impl Bus {
    /// Déplacement de la boule : signe et somme des amplitudes.
    fn analog(&mut self, i: usize) -> u8 {
        let v = self.track[i + if self.flip { 2 } else { 0 }];
        let d = v.wrapping_sub(self.last_in[i]) as i8;
        if !(-1..=1).contains(&d) {
            self.last_in[i] = v;
            self.last_out[i] = self.last_out[i].wrapping_add(d.unsigned_abs());
            return self.last_out[i] & 15 | if d < 0 { 0x10 } else { 0 };
        }
        self.last_out[i]
    }
}

impl Host for Bus {
    fn read(&mut self, a: u32) -> u8 {
        let a = a & 0xFFFF;
        let b = self.buttons;
        match a {
            0x9500 | 0x9501 => self.analog((a & 1) as usize),
            0x9502 => !((b >> 4 & 1) as u8 | (b >> 20 & 1) as u8) & 0xFD | !((b >> 20 & 1) as u8) << 1 & 2,
            0x9503 => !((b >> 9 & 1) as u8 | (b >> 25 & 1) as u8 * 2 | (b >> 8 & 1) as u8 * 4 | (b >> 24 & 1) as u8 * 8) & 0xCF,
            // 10000 points, 3 vies, une pièce par partie.
            0x9600 => 0x05,
            0x9700 => 0x7F & !((b >> 10 & 1) as u8) << 6 | 0x3F | (self.vblank as u8) << 7,
            0x9820 => {
                let c = (self.time + self.block as u64) as u32;
                self.rand[((c << 3).wrapping_add(c << 2).wrapping_add(c >> 1) & 0x1FFFF) as usize]
            }
            0x8000..=0x9BFF | 0x9D00..=0x9FFF => 0xFF,
            _ => self.mem[a as usize],
        }
    }
    fn write(&mut self, a: u32, v: u8) {
        let a = a & 0xFFFF;
        match a {
            0x0000..=0x7FFF => {
                self.mem[a as usize] = v;
                if self.code_map[a as usize] {
                    self.dirty = true;
                    self.sync = true;
                }
            }
            0x9000..=0x907F => {
                if a >> 4 & 7 == 7 {
                    self.flip = v & 1 != 0;
                }
            }
            0x9200 => {
                self.palette = v & 0x3F;
                self.sync = true;
            }
            0x9380 => self.watchdog = 0,
            0x9838 => {
                self.tone_step = v as u32 * 5;
                self.sync = true;
            }
            0x9839 => {
                self.tone_volume = v;
                self.sync = true;
            }
            0x9C00..=0x9CFF => {
                self.mem[a as usize] = v;
                self.nvram_dirty = true;
            }
            _ => {}
        }
    }
    fn span(&self, pc: u32) -> Span {
        Span { key: pc, keep: pc >= 0xA000, end: 0x1_0000 }
    }
    fn code8(&self, a: u32) -> u8 {
        self.mem[(a & 0xFFFF) as usize]
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to.min(0x8000) {
            self.code_map[a as usize] = true;
        }
    }
    fn take_code_dirty(&mut self) -> bool {
        let d = std::mem::take(&mut self.dirty);
        if d {
            self.code_map.fill(false);
        }
        d
    }
    fn sync_flag(&mut self) -> &mut bool {
        &mut self.sync
    }
    fn set_block_cycles(&mut self, c: u32) {
        self.block = c;
    }
    fn differs(&self, o: &Bus) -> Option<String> {
        self.mem.iter().zip(&o.mem).position(|(a, b)| a != b).map(|i| format!("[{i:04X}]")).or_else(|| (self.palette != o.palette || self.last_out != o.last_out).then(|| "registres".into()))
    }
}

pub struct Gridlee {
    bus: Box<Bus>,
    cpu: Box<SemCore<M6809, Bus>>,
    gfx: Vec<u8>,
    colors: Vec<u32>,
    frame: Vec<u32>,
    frames: u64,
    audio: Vec<i16>,
    frac: u32,
    phase: u32,
    dc: f32,
    irq: bool,
    firq: bool,
    dir: Option<PathBuf>,
}

pub fn open(set: &mut RomSet, d: &Driver, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let mut mem = d.region(set, "main")?;
    mem.resize(0x1_0000, 0xFF);
    mem[..0xA000].fill(0);
    if let Some(n) = dir.and_then(|d| std::fs::read(d.join("sauvegarde.nv")).ok()) {
        let k = n.len().min(0x100);
        mem[0x9C00..0x9C00 + k].copy_from_slice(&n[..k]);
    }
    let prom = d.region(set, "prom")?;
    let colors = (0..0x800)
        .map(|i| {
            let c = |o: usize| (prom[o + i] & 15) as u32 * 17;
            0xFF00_0000 | c(0x1000) << 16 | c(0x800) << 8 | c(0)
        })
        .collect();
    // Bruit à 17 bits (MM5837).
    let mut x = 0u32;
    let mut rand = vec![0u8; 0x2_0000];
    for r in rand.iter_mut().take(0x1_FFFF) {
        *r = (x >> 3) as u8;
        x = (x << 7).wrapping_add(x >> 10).wrapping_add(0x1_8000) & 0x1_FFFF;
    }
    let hash = crate::jit::hash(&mem[0xA000..]) ^ translators_hash();
    let mut bus = Box::new(Bus {
        mem,
        buttons: 0,
        flip: false,
        palette: 0,
        vblank: false,
        track: [0; 4],
        last_in: [0; 2],
        last_out: [0; 2],
        rand: Arc::new(rand),
        time: 0,
        block: 0,
        watchdog: 0,
        tone_step: 0,
        tone_volume: 0,
        sync: false,
        dirty: false,
        nvram_dirty: false,
        code_map: vec![false; 0x8000],
    });
    let mut cpu = SemCore::new(&mut *bus as *mut Bus, dir, "6809", hash)?;
    let p = bus.mem.as_mut_ptr();
    // SAFETY : `mem` fait 64 Ko et n'est jamais déplacée.
    unsafe {
        cpu.map(0, 0x8000, Some(p), Some(p));
        cpu.map(0xA000, 0x6000, Some(p.add(0xA000)), None);
    }
    let start = (bus.mem[0xFFFE] as u32) << 8 | bus.mem[0xFFFF] as u32;
    cpu.set_state(m6809::reset_regs(), start);
    let gfx = d.region(set, "gfx")?;
    Ok(Box::new(Gridlee { bus, cpu, gfx, colors, frame: vec![0xFF00_0000; 256 * H], frames: 0, audio: Vec::new(), frac: 0, phase: 0, dc: 0.0, irq: false, firq: false, dir: dir.map(Path::to_path_buf) }))
}

impl Gridlee {
    fn run_until(&mut self, t: u64) {
        while self.bus.time < t {
            let mut c = 0;
            if self.firq {
                let mut taken = false;
                c = self.cpu.run(|m| taken = m6809::interrupt(m, Irq::Firq));
                self.firq &= !taken;
            }
            if c == 0 && self.irq {
                let mut taken = false;
                c = self.cpu.run(|m| taken = m6809::interrupt(m, Irq::Irq));
                self.irq &= !taken;
            }
            if c == 0 {
                c = if self.cpu.st.halted != 0 { (t - self.bus.time) as u32 } else { self.cpu.exec() };
            }
            self.bus.time += c as u64;
            self.bus.block = 0;
            self.frac += c * RATE;
            while self.frac >= CLOCK {
                self.frac -= CLOCK;
                self.phase = self.phase.wrapping_add(((self.bus.tone_step as u64) << 24).wrapping_div(RATE as u64) as u32);
                let v = if self.phase & 0x80_0000 != 0 { self.bus.tone_volume as f32 * 40.0 } else { 0.0 };
                self.dc += (v - self.dc) * 0.002;
                let s = (v - self.dc).clamp(-32768.0, 32767.0) as i16;
                self.audio.extend([s, s]);
            }
        }
    }

    /// Ligne visible `y` (0 à 239) : fond, puis sprites.
    fn draw_line(&mut self, y: usize) {
        let pens = &self.colors[self.bus.palette as usize * 32..][..32];
        let m = &self.bus.mem;
        let row = &mut self.frame[y * 256..(y + 1) * 256];
        for (p, &b) in row.chunks_exact_mut(2).zip(&m[0x800 + y * 128..0x880 + y * 128]) {
            p[0] = pens[16 + (b >> 4) as usize];
            p[1] = pens[16 + (b & 15) as usize];
        }
        // Les sprites n'apparaissent qu'à partir de la seizième ligne visible.
        if y < 16 {
            return;
        }
        for s in m[..0x80].chunks_exact(4) {
            let dy = (y as i32 + 16 - (s[2] as i32 + 33)) & 255;
            if dy >= 16 {
                continue;
            }
            let src = &self.gfx[s[0] as usize * 64 + dy as usize * 4..][..4];
            for (i, &b) in src.iter().enumerate() {
                for (j, p) in [(0, b >> 4), (1, b & 15)] {
                    let x = s[3] as usize + i * 2 + j;
                    if p != 0 && x < 256 {
                        row[x] = pens[p as usize];
                    }
                }
            }
        }
    }
}

impl Machine for Gridlee {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 256, height: H as u32, fps: CLOCK as f64 / (LINE * LINES) as f64, sample_rate: RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.bus.buttons = buttons;
        // Boule : quatre crans par image dans la direction tenue (X inversé, comme sur la borne).
        for (p, sh) in [(0, 0), (2, 16)] {
            let b = buttons >> sh;
            let t = &mut self.bus.track;
            let step = |neg: bool, pos: bool| (pos as u8).wrapping_sub(neg as u8).wrapping_mul(4);
            t[p] = t[p].wrapping_add(step(b & 1 != 0, b & 2 != 0));
            t[p + 1] = t[p + 1].wrapping_add(step(b & 8 != 0, b & 4 != 0));
        }
        let start = self.bus.time - self.bus.time % LINE as u64;
        for line in 0..LINES {
            let t = start + (line * LINE) as u64;
            self.bus.vblank = !(16..256).contains(&line);
            if line % 64 == 0 {
                self.irq = true;
            }
            if line == 92 {
                self.firq = true;
            }
            // Les demandes retombent au retour de ligne.
            self.run_until(t + 64);
            self.irq = false;
            self.firq = false;
            self.run_until(t + LINE as u64);
            if (16..256).contains(&line) {
                self.draw_line(line as usize - 16);
            }
        }
        self.bus.watchdog += 1;
        if self.bus.watchdog > 180 {
            self.bus.watchdog = 0;
            let start = (self.bus.mem[0xFFFE] as u32) << 8 | self.bus.mem[0xFFFF] as u32;
            self.cpu.set_state(m6809::reset_regs(), start);
        }
        self.frames += 1;
    }
    fn frame(&self) -> &[u32] {
        &self.frame
    }
    fn take_audio(&mut self, out: &mut Vec<i16>) {
        out.append(&mut self.audio);
    }
    fn save_ram(&self) -> Option<Vec<u8>> {
        Some(self.bus.mem[0x9C00..0x9D00].to_vec())
    }
    fn load_ram(&mut self, d: &[u8]) {
        let n = d.len().min(0x100);
        self.bus.mem[0x9C00..0x9C00 + n].copy_from_slice(&d[..n]);
    }
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.cpu.blocks.jit.save_cache();
        if let (true, Some(d)) = (self.bus.nvram_dirty, &self.dir) {
            self.bus.nvram_dirty = std::fs::write(d.join("sauvegarde.nv"), &self.bus.mem[0x9C00..0x9D00]).is_err();
        }
    }
    fn stats(&self) -> String {
        format!("Gridlee : {} images ; 6809 : {} ; PC {:04X}", self.frames, self.cpu.blocks.stats(), self.cpu.st.pc)
    }
    fn set_verify(&mut self, on: bool) {
        self.cpu.check.on = on;
    }
    fn verify_report(&self) -> Vec<String> {
        self.cpu.check.report("6809")
    }
}
