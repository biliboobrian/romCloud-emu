//! Exidy (1979-1980) : 6502, caractères et deux sprites d'un bit par point. Side Trak, Targ, Spectar. Son : sortie
//! d'un bit et générateur de tons ; les effets analogiques (explosions, tirs) n'y sont pas.
use std::path::Path;
use std::sync::Arc;

use super::cpu::m6502::{self, M6502, NMOS};
use super::cpu::sem::{Host, SemCore};
use super::cpu::{translators_hash, Span};
use super::romset::RomSet;
use super::Driver;
use crate::system::{Machine, SystemInfo};

const CLOCK: u32 = 11_289_000 / 16;
const LINE: i32 = 42;
const LINES: u32 = 280;
const VBLANK: u32 = 256;
const RATE: u32 = 44_100;

#[derive(Clone)]
struct Bus {
    mem: Vec<u8>,
    gfx: Arc<Vec<u8>>,
    prom: Arc<Vec<u8>>,
    targ: bool,
    /// Caractères en ROM (Side Trak).
    char_rom: bool,
    buttons: u32,
    irq: bool,
    cond: u8,
    sprite: [u8; 4],
    spriteno: u8,
    enable: u8,
    color: [u8; 3],
    dsw: u8,
    // Son.
    port1: u8,
    port2: u8,
    tone: u8,
    tone_on: bool,
    pointer: u8,
    sync: bool,
    dirty: bool,
    code_map: Vec<bool>,
}

impl Bus {
    fn in0(&self) -> u8 {
        let b = self.buttons;
        let bit = |n: u32| (b >> n & 1) as u8;
        !(bit(8) | bit(24) << 1 | bit(3) << 2 | bit(2) << 3 | bit(4) << 4 | bit(0) << 5 | bit(1) << 6 | bit(9) << 7)
    }
    fn latch(&mut self) {
        let src = if self.char_rom { 0xFF } else { ((!self.in0() >> 7) << 1 | (!self.dsw & 1)) << 5 };
        self.cond = src & !0x1C & !0x80;
    }
    fn rom(a: u32) -> bool {
        (0x800..0x4000).contains(&a) || a >= 0xFF00
    }
}

impl Host for Bus {
    fn read(&mut self, a: u32) -> u8 {
        let a = a & 0xFFFF;
        match a {
            0x4000..=0x47FF => self.mem[(a & 0x43FF) as usize],
            0x5100..=0x51FF => match a & 3 {
                0 => self.dsw,
                1 => self.in0(),
                3 => {
                    self.irq = false;
                    self.cond
                }
                _ => 0xFF,
            },
            0x5213 => 0xFF,
            0x5000..=0x5FFF => 0xFF,
            _ => self.mem[a as usize],
        }
    }
    fn write(&mut self, a: u32, v: u8) {
        let a = a & 0xFFFF;
        match a {
            0x0000..=0x03FF => {
                self.mem[a as usize] = v;
                if self.code_map[a as usize] {
                    self.dirty = true;
                    self.sync = true;
                }
            }
            0x4000..=0x47FF => self.mem[(a & 0x43FF) as usize] = v,
            0x4800..=0x4FFF if !self.char_rom => self.mem[a as usize] = v,
            0x5000..=0x50FF => self.sprite[(a >> 6 & 3) as usize] = v,
            0x5100..=0x51FF => match a & 3 {
                0 => self.spriteno = v,
                1 => self.enable = v,
                _ => {}
            },
            0x5200 => {
                // Bit 0 : haut-parleur ; bit 7 : générateur de tons.
                if self.port1 & !v & 0x80 != 0 {
                    self.pointer = 0;
                    self.tone_on = false;
                } else if v & !self.port1 & 0x80 != 0 {
                    self.tone_on = true;
                }
                self.port1 = v;
                self.sync = true;
            }
            0x5201 => {
                if self.targ {
                    if v & !self.port2 & 1 != 0 {
                        self.pointer = (self.pointer + 1) & 15;
                        self.tone = self.prom[((v as usize & 2) << 3 | self.pointer as usize) % self.prom.len()];
                    }
                } else {
                    self.tone = v;
                }
                self.port2 = v;
                self.sync = true;
            }
            0x5210..=0x5212 => self.color[(a - 0x5210) as usize] = v,
            _ => {}
        }
    }
    fn span(&self, pc: u32) -> Span {
        if Bus::rom(pc) {
            Span { key: pc, keep: true, end: if pc < 0x4000 { 0x4000 } else { 0x1_0000 } }
        } else {
            Span { key: pc, keep: false, end: 0x1_0000 }
        }
    }
    fn code8(&self, a: u32) -> u8 {
        self.mem[(a & 0xFFFF) as usize]
    }
    fn mark_code(&mut self, from: u32, to: u32) {
        for a in from..to.min(0x400) {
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
    fn set_block_cycles(&mut self, _: u32) {}
    fn differs(&self, o: &Bus) -> Option<String> {
        (self.mem != o.mem || self.sprite != o.sprite || self.irq != o.irq).then(|| "mémoire".into())
    }
}

pub struct Exidy {
    bus: Box<Bus>,
    cpu: Box<SemCore<M6502<NMOS>, Bus>>,
    title: &'static str,
    frame: Vec<u32>,
    frames: u64,
    budget: i32,
    audio: Vec<i16>,
    frac: u32,
    phase: f32,
    max_freq: f32,
    dc: f32,
}

pub fn open(set: &mut RomSet, d: &Driver, dir: Option<&Path>) -> Result<Box<dyn Machine>, String> {
    let mut mem = d.region(set, "main")?;
    mem.resize(0x1_0000, 0xFF);
    mem.copy_within(0x3F00..0x4000, 0xFF00);
    mem[..0x800].fill(0);
    mem[0x4000..0x4800].fill(0);
    let mut gfx = d.region(set, "gfx")?;
    // Spectar : ROM de 2 Ko dont seule la seconde moitié sert.
    if gfx.len() == 0x800 {
        gfx.drain(..0x400);
    }
    let sidetrac = d.name == "sidetrac";
    if !sidetrac {
        mem[0x4800..0x5000].fill(0);
    }
    let prom = d.region(set, "prom")?;
    let hash = crate::jit::hash(&mem) ^ translators_hash();
    let mut bus = Box::new(Bus {
        mem,
        gfx: Arc::new(gfx),
        prom: Arc::new(prom),
        targ: d.name == "targ",
        char_rom: sidetrac,
        buttons: 0,
        irq: false,
        cond: 0,
        sprite: [0; 4],
        spriteno: 0,
        enable: 0,
        color: match d.name {
            "sidetrac" => [0xB8, 0xDC, 0xF8],
            "targ" => [0x6B, 0xEE, 0x54],
            _ => [0x61, 0xEE, 0xDA],
        },
        dsw: if sidetrac { 0x15 } else { 0xC9 },
        port1: 0,
        port2: 0,
        tone: 0,
        tone_on: false,
        pointer: 0,
        sync: false,
        dirty: false,
        code_map: vec![false; 0x400],
    });
    let mut cpu = SemCore::new(&mut *bus as *mut Bus, dir, "6502", hash)?;
    let p = bus.mem.as_mut_ptr();
    // SAFETY : `mem` fait 64 Ko et n'est jamais déplacée.
    unsafe {
        cpu.map(0, 0x400, Some(p), Some(p));
        cpu.map(0x800, 0x3800, Some(p.add(0x800)), None);
        cpu.map(0x4000, 0x400, Some(p.add(0x4000)), Some(p.add(0x4000)));
        cpu.map(0x4800, 0x800, Some(p.add(0x4800)), (!sidetrac).then(|| p.add(0x4800)));
        cpu.map(0xFF00, 0x100, Some(p.add(0xFF00)), None);
    }
    let start = bus.mem[0xFFFC] as u32 | (bus.mem[0xFFFD] as u32) << 8;
    cpu.set_state(m6502::reset_regs(), start);
    Ok(Box::new(Exidy { bus, cpu, title: d.title, frame: vec![0xFF00_0000; 256 * 256], frames: 0, budget: 0, audio: Vec::new(), frac: 0, phase: 0.0, max_freq: if d.name == "targ" { 125_000.0 } else { 525_000.0 }, dc: 0.0 }))
}

impl Exidy {
    fn sound(&mut self, cycles: u32) {
        self.frac += cycles * RATE;
        while self.frac >= CLOCK {
            self.frac -= CLOCK;
            let b = &self.bus;
            let mut v = if b.port1 & 1 != 0 { 6000.0 } else { 0.0 };
            if b.tone_on && b.tone != 0xFF && b.tone != 0 {
                // Onde de 32 pas lue à max / (255 − ton).
                self.phase = (self.phase + self.max_freq / (255.0 - b.tone as f32) / 32.0 / RATE as f32).fract();
                v += if self.phase < 0.5 { 2500.0 } else { -2500.0 };
            }
            self.dc += (v - self.dc) * 0.002;
            let s = (v - self.dc) as i16;
            self.audio.extend([s, s]);
        }
    }

    fn draw(&mut self) {
        let b = &self.bus;
        let pen = |n: u32| {
            let c = |i: usize| if b.color[i] >> n & 1 != 0 { 0xFF } else { 0 };
            0xFF00_0000 | c(0) << 16 | c(1) << 8 | c(2)
        };
        let chars = [pen(4), pen(3), pen(2), pen(1)];
        let off = pen(0);
        for (i, &code) in b.mem[0x4000..0x4400].iter().enumerate() {
            let on = chars[(code >> 6) as usize];
            for y in 0..8 {
                let bits = b.mem[0x4800 | (code as usize) << 3 | y];
                for x in 0..8 {
                    self.frame[((i >> 5) * 8 + y) * 256 + (i & 31) * 8 + x] = if bits & (0x80 >> x) != 0 { on } else { off };
                }
            }
        }
        let n = b.gfx.len() / 32;
        let e = b.enable;
        // Sprite 2, puis sprite 1 par-dessus (toujours visible sur ce matériel).
        for (code, color, x, y) in [
            ((b.spriteno >> 4) as usize + 32 + 16 * (e >> 6 & 1) as usize, pen(6), b.sprite[2], b.sprite[3]),
            ((b.spriteno & 15) as usize + 16 * (e >> 5 & 1) as usize, pen(7), b.sprite[0], b.sprite[1]),
        ] {
            let g = &b.gfx[code % n * 32..][..32];
            let (sx, sy) = (232 - x as i32, 240 - y as i32);
            for row in 0..16 {
                for col in 0..16 {
                    let byte = g[row + if col < 8 { 0 } else { 16 }];
                    let (px, py) = (sx + col as i32, sy + row as i32);
                    if byte & (0x80 >> (col & 7)) != 0 && (0..256).contains(&px) && (0..256).contains(&py) {
                        self.frame[py as usize * 256 + px as usize] = color;
                    }
                }
            }
        }
    }
}

impl Machine for Exidy {
    fn info(&self) -> SystemInfo {
        SystemInfo { width: 256, height: 256, fps: CLOCK as f64 / (LINE as f64 * LINES as f64), sample_rate: RATE }
    }
    fn run_frame(&mut self, buttons: u32) {
        self.bus.buttons = buttons;
        for line in 0..LINES {
            if line == VBLANK {
                self.bus.latch();
                self.bus.irq = true;
                self.draw();
            }
            self.budget += LINE;
            while self.budget > 0 {
                let mut c = 0;
                if self.bus.irq && self.cpu.st.r[m6502::I] == 0 {
                    c = self.cpu.run(|m| m6502::interrupt(m, 0xFFFE));
                }
                if c == 0 {
                    c = if self.cpu.st.halted != 0 { 42 } else { self.cpu.exec() };
                }
                self.budget -= c as i32;
                self.sound(c);
            }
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
        None
    }
    fn load_ram(&mut self, _: &[u8]) {}
    fn precompile(&mut self) -> usize {
        0
    }
    fn flush(&mut self) {
        self.cpu.blocks.jit.save_cache();
    }
    fn stats(&self) -> String {
        format!("{} : {} images ; 6502 : {} ; PC {:04X}", self.title, self.frames, self.cpu.blocks.stats(), self.cpu.st.pc)
    }
    fn set_verify(&mut self, on: bool) {
        self.cpu.check.on = on;
    }
    fn verify_report(&self) -> Vec<String> {
        self.cpu.check.report("6502")
    }
}
