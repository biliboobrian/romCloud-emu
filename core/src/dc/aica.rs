//! AICA : 64 voies (PCM, ADPCM, enveloppes, oscillateur lent, filtre), DSP, minuteries, horloge, et l'ARM7DI
//! qui les commande (recompilé par `arm`, en mode ARMv4 sans Thumb).
use crate::arm::{self, recomp, Arm, SLOW};
use crate::jit::{BlockFn, Jit};
use std::path::Path;

use super::dsp::Dsp;

pub const RAM: usize = 0x20_0000;
/// Cycles de l'ARM par échantillon, dans le compte du traducteur (les accès à la mémoire du son, lents,
/// ramènent les 512 cycles réels à environ 100 instructions).
const ARM_PER_SAMPLE: i32 = 128;

const ADPCM: [i32; 8] = [230, 230, 230, 230, 307, 409, 512, 614];
const QTABLE: [i32; 32] = [
    0x0E00, 0x0E80, 0x0F00, 0x0F80, 0x1000, 0x1080, 0x1100, 0x1180, 0x1200, 0x1280, 0x1300, 0x1380, 0x1400, 0x1480, 0x1500, 0x1580, 0x1600, 0x1680, 0x1700, 0x1780, 0x1800, 0x1880, 0x1900, 0x1980, 0x1A00, 0x1A80, 0x1B00, 0x1B80, 0x1C00, 0x1D00,
    0x1E00, 0x1F00,
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Env {
    Attack,
    Decay1,
    Decay2,
    Release,
}

#[derive(Clone)]
struct Voice {
    on: bool,
    key: bool,
    /// Position : échantillon, et fraction sur 10 bits.
    pos: u32,
    frac: u32,
    cur: i32,
    prev: i32,
    /// ADPCM : pas, dernier échantillon décodé, et leur valeur au début de la boucle.
    step: i32,
    last: i32,
    loop_step: i32,
    loop_last: i32,
    env: Env,
    /// Atténuation de l'enveloppe, 0 à 3FF.
    level: i32,
    fenv: Env,
    flevel: i32,
    y1: i32,
    y2: i32,
    lfo: u32,
    lfo_cnt: u32,
    looped: bool,
}

/// Écriture remise à la prochaine occasion (code de l'ARM modifié).
struct Block {
    at: u32,
    len: u32,
    f: BlockFn,
    alive: bool,
}

pub struct Aica {
    pub ram: Vec<u8>,
    pub regs: Vec<u16>,
    voices: Vec<Voice>,
    pub arm: Box<Arm>,
    jit: Jit,
    map: Vec<u32>,
    code_map: Vec<u8>,
    blocks: Vec<Block>,
    table: Vec<u32>,
    debt: i32,
    pub dsp: Box<Dsp>,
    dsp_code: Option<BlockFn>,
    dsp_dirty: bool,
    pub arm_on: bool,
    timers: [u32; 3],
    /// Interruptions demandées : SCIPD, MCIPD (bits).
    scipd: u32,
    mcipd: u32,
    counter: u32,
    eg: u32,
    gain: Vec<i32>,
    noise: u32,
    pub out: Vec<i16>,
    /// Ligne d'interruption vers Holly.
    pub main_irq: bool,
    pub rtc: u32,
    rtc_write: bool,
    pub samples: u64,
    pub executed: u64,
    pub verify: bool,
    pub mismatches: u64,
    pub checked: u64,
    log: Vec<(u32, u32, u32)>,
    stop: bool,
    slow_map: Vec<u32>,
}

fn owner(c: *mut Arm) -> &'static mut Aica {
    // SAFETY : `owner` est l'Aica qui possède ce processeur, en vie pendant l'exécution.
    unsafe { &mut *((*c).owner as *mut Aica) }
}
extern "C" fn h_read(c: *mut Arm, a: u32, size: u32, _: u32) -> u32 {
    let o = owner(c);
    let v = o.arm_read(a, size);
    if o.verify {
        o.log.push((a, size, v));
    }
    v
}
extern "C" fn h_write(c: *mut Arm, a: u32, size: u32, v: u32) -> u32 {
    let o = owner(c);
    if o.verify {
        o.log.push((a, size | 8, v));
    }
    o.arm_write(a, size, v);
    std::mem::take(&mut o.stop) as u32
}
extern "C" fn h_ldm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    for k in 0..n {
        let v = h_read(c, a.wrapping_add(4 * k), 4, 0);
        unsafe { (*c).tmp[k as usize] = v };
    }
    0
}
extern "C" fn h_stm(c: *mut Arm, a: u32, n: u32, _: u32) -> u32 {
    let mut r = 0;
    for k in 0..n {
        let v = unsafe { (*c).tmp[k as usize] };
        r |= h_write(c, a.wrapping_add(4 * k), 4, v);
    }
    r
}
extern "C" fn h_none(_: *mut Arm, _: u32, _: u32, _: u32) -> u32 {
    0
}

/// Accès de l'interpréteur rejoués d'après le journal du bloc traduit.
struct Replay<'a> {
    log: &'a [(u32, u32, u32)],
    pos: usize,
    bad: bool,
    base: u32,
    code: &'a [u32],
}
impl arm::Bus for Replay<'_> {
    fn read(&mut self, a: u32, size: u32) -> u32 {
        let e = self.log.get(self.pos).copied();
        self.pos += 1;
        match e {
            Some((x, s, v)) if x == a && s == size => v,
            _ => {
                self.bad = true;
                0
            }
        }
    }
    fn write(&mut self, a: u32, size: u32, v: u32) {
        let e = self.log.get(self.pos).copied();
        self.pos += 1;
        self.bad |= e != Some((a, size | 8, v));
    }
    fn fetch(&mut self, a: u32, _: bool) -> u32 {
        *self.code.get((a.wrapping_sub(self.base) / 4) as usize).unwrap_or(&0)
    }
    fn cp15_read(&mut self, _: &mut Arm, _: u32) -> u32 {
        0
    }
    fn cp15_write(&mut self, _: &mut Arm, _: u32, _: u32) {}
}

impl Aica {
    pub fn new(dir: Option<&Path>) -> Result<Box<Aica>, String> {
        let mut ram = vec![0u8; RAM + 64];
        let base = ram.as_mut_ptr();
        // L'ARM voit les 2 Mo répétés sur 8 Mo.
        let map: Vec<u32> = (0..1u32 << 18).map(|p| if p < 0x80_0000 >> 14 { (p << 14) & (RAM as u32 - 1) } else { SLOW }).collect();
        let v = Voice { on: false, key: false, pos: 0, frac: 0, cur: 0, prev: 0, step: 127, last: 0, loop_step: 127, loop_last: 0, env: Env::Release, level: 0x3FF, fenv: Env::Release, flevel: 0x1FFF, y1: 0, y2: 0, lfo: 0, lfo_cnt: 0, looped: false };
        let mut a = Box::new(Aica {
            ram,
            regs: vec![0; 0x8000 / 4],
            voices: vec![v; 64],
            arm: Box::new(Arm::new(false)),
            jit: Jit::new(dir.map(|d| d.join("arm")).inspect(|d| drop(std::fs::create_dir_all(d))).as_deref(), 0)?,
            map,
            code_map: vec![0; RAM / 16 + 64],
            blocks: Vec::new(),
            table: vec![u32::MAX; RAM / 4],
            debt: 0,
            dsp: Box::new(Dsp::new(base)),
            dsp_code: None,
            dsp_dirty: true,
            arm_on: false,
            timers: [0; 3],
            scipd: 0,
            mcipd: 0,
            counter: 0,
            eg: 0,
            // Gain sur 15 bits pour une atténuation en 64es de 6 dB.
            gain: gain_table(),
            noise: 1,
            out: Vec::new(),
            main_irq: false,
            rtc: 0,
            rtc_write: false,
            samples: 0,
            executed: 0,
            verify: false,
            mismatches: 0,
            checked: 0,
            log: Vec::new(),
            stop: false,
            slow_map: Vec::new(),
        });
        let o = &*a as *const Aica as usize;
        a.arm.owner = o;
        a.arm.arena = base;
        a.arm.code_map = a.code_map.as_mut_ptr();
        let m = a.map.as_ptr();
        [a.arm.read_map, a.arm.write_map, a.arm.write8_map] = [m; 3];
        a.arm.helpers = [
            h_read as *const () as usize,
            h_write as *const () as usize,
            h_ldm as *const () as usize,
            h_stm as *const () as usize,
            h_none as *const () as usize,
            h_none as *const () as usize,
            recomp::h_psr as *const () as usize,
            recomp::h_user as *const () as usize,
        ];
        a.regs[0x2800 / 4] = 0x10;
        Ok(a)
    }

    pub fn set_verify(&mut self, on: bool) {
        self.verify = on;
        self.slow_map = vec![SLOW; 1 << 18];
        let m = if on { self.slow_map.as_ptr() } else { self.map.as_ptr() };
        [self.arm.read_map, self.arm.write_map, self.arm.write8_map] = [m; 3];
        self.forget(0, RAM as u32);
    }

    // --- Mémoire ---

    pub fn ram_read(&self, a: u32, size: u32) -> u32 {
        let p = a as usize & (RAM - 1);
        match size {
            1 => self.ram[p] as u32,
            2 => u16::from_le_bytes([self.ram[p], self.ram[p + 1]]) as u32,
            _ => u32::from_le_bytes(self.ram[p..p + 4].try_into().unwrap()),
        }
    }
    pub fn ram_write(&mut self, a: u32, size: u32, v: u32) {
        let p = a as usize & (RAM - 1);
        self.ram[p..p + size as usize].copy_from_slice(&v.to_le_bytes()[..size as usize]);
        if self.code_map[p >> 4] != 0 {
            self.forget(p as u32, size);
        }
    }
    pub fn ram_copy(&mut self, a: u32, d: &[u8]) {
        for (i, b) in d.iter().enumerate() {
            let p = (a as usize + i) & (RAM - 1);
            self.ram[p] = *b;
            if i & 15 == 0 || p & 15 == 0 {
                if self.code_map[p >> 4] != 0 {
                    self.forget(p as u32 & !15, 16);
                }
            }
        }
    }
    /// Oublie le code de l'ARM traduit depuis cette plage.
    fn forget(&mut self, at: u32, len: u32) {
        for b in &mut self.blocks {
            if b.alive && b.at < at + len && at < b.at + b.len {
                b.alive = false;
                self.table[b.at as usize / 4] = u32::MAX;
            }
        }
        for g in at as usize >> 4..=((at + len - 1) as usize >> 4) {
            self.code_map[g] = 0;
        }
        let (lo, hi) = (at & !15, (at + len + 15) & !15);
        let code = &mut self.code_map;
        for b in &self.blocks {
            if b.alive && b.at < hi && lo < b.at + b.len {
                for h in b.at / 2..(b.at + b.len) / 2 {
                    code[h as usize >> 3] |= 1 << (h & 7);
                }
            }
        }
        self.blocks_trim();
    }
    fn blocks_trim(&mut self) {
        let dead = self.blocks.iter().filter(|b| !b.alive).count();
        if dead > 256 && dead > self.blocks.len() / 2 {
            self.blocks.retain(|b| b.alive);
            for (i, b) in self.blocks.iter().enumerate() {
                self.table[b.at as usize / 4] = i as u32;
            }
        }
    }

    fn arm_read(&mut self, a: u32, size: u32) -> u32 {
        if a & 0x80_0000 == 0 {
            return self.ram_read(a, size);
        }
        let v = self.read_reg(a & 0x7FFC);
        v >> (8 * (a & 3))
    }
    fn arm_write(&mut self, a: u32, size: u32, v: u32) {
        if a & 0x80_0000 == 0 {
            return self.ram_write(a, size, v);
        }
        self.write_reg(a & 0x7FFF, size, v);
    }

    // --- Registres ---

    pub fn read_reg(&mut self, a: u32) -> u32 {
        let a = a & 0x7FFC;
        match a {
            0x2808 => 0x0900,
            0x280C => self.regs[0x280C / 4] as u32,
            0x2810 => {
                let ch = (self.regs[0x280C / 4] >> 8 & 63) as usize;
                let v = &mut self.voices[ch];
                let sgc = match v.env {
                    Env::Attack => 0,
                    Env::Decay1 => 1,
                    Env::Decay2 => 2,
                    Env::Release => 3,
                };
                // Filtre (AFSEL) ou amplitude.
                let eg = if self.regs[0x280C / 4] >> 14 & 1 != 0 { v.flevel as u32 } else { (v.level as u32) << 3 & 0x1FFF };
                (std::mem::take(&mut v.looped) as u32) << 15 | sgc << 13 | eg
            }
            0x2814 => {
                let ch = (self.regs[0x280C / 4] >> 8 & 63) as usize;
                self.voices[ch].pos & 0xFFFF
            }
            0x2890 | 0x2894 | 0x2898 => self.regs[a as usize / 4] as u32 & 0x700 | self.timers[(a as usize - 0x2890) / 4] & 255,
            0x28A0 => self.scipd,
            0x28B8 => self.mcipd,
            0x2D00 => self.level(),
            0x2D04 => 0,
            // Mémoires du DSP.
            0x4000..=0x43FF => {
                let i = (a - 0x4000) as usize / 8;
                let v = self.dsp.temp[i & 127] as u32;
                if a & 4 == 0 {
                    v & 255
                } else {
                    v >> 8 & 0xFFFF
                }
            }
            0x4400..=0x44FF => {
                let v = self.dsp.mems[(a - 0x4400) as usize / 8 & 31] as u32;
                if a & 4 == 0 {
                    v & 255
                } else {
                    v >> 8 & 0xFFFF
                }
            }
            0x4500..=0x457F => {
                let v = self.dsp.mixs[(a - 0x4500) as usize / 8 & 15] as u32;
                if a & 4 == 0 {
                    v & 15
                } else {
                    v >> 4 & 0xFFFF
                }
            }
            0x4580..=0x45BF => self.dsp.efreg[(a - 0x4580) as usize / 4] as u32 & 0xFFFF,
            0x45C0..=0x45C7 => self.dsp.exts[(a - 0x45C0) as usize / 4] as u32 & 0xFFFF,
            _ => self.regs[a as usize / 4] as u32,
        }
    }

    pub fn write_reg(&mut self, at: u32, size: u32, v: u32) {
        let a = (at & 0x7FFC) as usize;
        let old = self.regs[a / 4] as u32;
        let v = if size == 1 {
            let s = 8 * (at & 3);
            if s > 8 {
                return;
            }
            old & !(0xFF << s) | (v & 0xFF) << s
        } else {
            v & 0xFFFF
        };
        match a {
            0..=0x1FFF => {
                self.regs[a / 4] = v as u16;
                if a & 0x7F == 0 && v & 0x8000 != 0 {
                    self.regs[a / 4] &= 0x7FFF;
                    self.key_all();
                }
            }
            0x2800 => self.regs[a / 4] = v as u16 & 0x820F | 0x10,
            0x2804 => {
                self.regs[a / 4] = v as u16;
                self.dsp.rbl = 0x2000 << (v >> 13 & 3);
                self.dsp.rbp = (v & 0xFFF) << 10;
            }
            0x288C => {
                // DMA interne : immédiat.
                self.regs[a / 4] = v as u16 & !1;
                if v & 1 != 0 {
                    self.dma(v);
                }
            }
            0x2890 | 0x2894 | 0x2898 => {
                self.regs[a / 4] = v as u16 & 0x700;
                self.timers[(a - 0x2890) / 4] = v & 255;
            }
            0x289C => {
                self.regs[a / 4] = v as u16;
                self.update();
            }
            0x28A0 => {
                // Seule la demande du logiciel s'écrit.
                self.scipd |= v & 0x20;
                self.update();
            }
            0x28A4 => {
                self.scipd &= !v;
                self.update();
            }
            0x28B4 => {
                self.regs[a / 4] = v as u16;
                self.update();
            }
            0x28B8 => {
                self.mcipd |= v & 0x20;
                self.update();
            }
            0x28BC => {
                self.mcipd &= !v;
                self.update();
            }
            0x2C00 => {
                self.regs[a / 4] = v as u16;
                let on = v & 1 == 0;
                if on != self.arm_on {
                    self.arm_on = on;
                    if on {
                        let a = &mut self.arm;
                        a.set_cpsr(0xD3);
                        a.r[15] = 0;
                        a.pending = 0;
                        self.debt = 0;
                    }
                    self.stop = true;
                }
            }
            0x2D00 => {}
            0x2D04 => self.update(),
            0x3000..=0x31FF => {
                self.regs[a / 4] = v as u16;
                // Coefficient de 13 bits dans les bits forts.
                self.dsp.coef[(a - 0x3000) / 4] = ((v as u16 as i16) >> 3) as i32;
            }
            0x3200..=0x32FF => {
                self.regs[a / 4] = v as u16;
                self.dsp.madrs[(a - 0x3200) / 4] = v;
            }
            0x3400..=0x3BFF => {
                self.regs[a / 4] = v as u16;
                let i = (a - 0x3400) / 4;
                if self.dsp.mpro[i] != v as u16 {
                    self.dsp.mpro[i] = v as u16;
                    self.dsp_dirty = true;
                }
            }
            0x4000..=0x43FF => {
                let t = &mut self.dsp.temp[(a - 0x4000) / 8 & 127];
                *t = (if a & 4 == 0 { *t & !255 | v as i32 & 255 } else { *t & 255 | (v as i32) << 8 }) << 8 >> 8;
            }
            0x4400..=0x44FF => {
                let t = &mut self.dsp.mems[(a - 0x4400) / 8 & 31];
                *t = (if a & 4 == 0 { *t & !255 | v as i32 & 255 } else { *t & 255 | (v as i32) << 8 }) << 8 >> 8;
            }
            _ => self.regs[a / 4] = v as u16,
        }
    }

    fn dma(&mut self, v: u32) {
        let r = |a: usize| self.regs[a / 4] as u32;
        let dmea = (r(0x2880) & 0xFE00) << 7 | r(0x2884) & 0xFFFC;
        let drga = r(0x2888) & 0x7FFC;
        let len = v & 0x7FFC;
        let gate = r(0x2888) >> 15 & 1 != 0;
        let dir = v >> 15 & 1 != 0;
        for k in (0..len).step_by(4) {
            if dir {
                let d = if gate { 0 } else { self.read_reg(drga + k) };
                self.ram_write(dmea + k, 4, d);
            } else {
                let d = if gate { 0 } else { self.ram_read(dmea + k, 4) };
                self.write_reg(drga + k, 2, d);
            }
        }
        self.scipd |= 0x10;
        self.mcipd |= 0x10;
        self.update();
    }

    /// Niveau de la demande d'interruption la plus prioritaire de l'ARM.
    fn level(&self) -> u32 {
        let p = self.scipd & self.regs[0x289C / 4] as u32 & 0x7FF;
        let r = |a: usize| self.regs[a / 4] as u32;
        (0..11)
            .filter(|k| p >> k & 1 != 0)
            .map(|k| {
                let b = k.min(7);
                r(0x28A8) >> b & 1 | (r(0x28AC) >> b & 1) << 1 | (r(0x28B0) >> b & 1) << 2
            })
            .max()
            .unwrap_or(0)
    }
    fn update(&mut self) {
        self.arm.irq = (self.level() != 0) as u32;
        self.main_irq = self.mcipd & self.regs[0x28B4 / 4] as u32 & 0x7FF != 0;
        self.stop = true;
    }
    /// Interruption d'une minuterie ou autre : vers l'ARM et vers le SH-4.
    fn raise(&mut self, bit: u32) {
        self.scipd |= 1 << bit;
        self.mcipd |= 1 << bit;
        self.update();
    }

    // --- ARM ---

    fn run_arm(&mut self, budget: i32) {
        self.debt += budget;
        while self.debt > 0 && self.arm_on {
            if self.arm.irq != 0 && self.arm.ctl & 0x40 == 0 {
                let lr = self.arm.r[15].wrapping_add(4);
                self.arm.exception(0x1C, arm::FIQ, lr);
                self.arm.ctl |= 0x40;
                self.debt -= 3;
            }
            let pc = self.arm.r[15];
            if pc >= 0x80_0000 || pc & 3 != 0 {
                // Saut hors de la mémoire : adresse ramenée dans la RAM.
                self.arm.r[15] = pc & 0x7F_FFFC;
                self.debt -= 1;
                continue;
            }
            let Some(f) = self.find(pc) else {
                self.arm_on = false;
                break;
            };
            self.arm.budget = self.debt as u32;
            let r = if self.verify {
                self.run_verified(f)
            } else {
                // SAFETY : bloc traduit pour ce processeur.
                unsafe { f(&mut *self.arm as *mut Arm as *mut u8) }
            };
            let n = r & !arm::PENDING_BIT;
            self.debt -= n.max(1) as i32;
            self.executed += n as u64;
            if r & arm::PENDING_BIT != 0 {
                self.arm.do_pending();
            }
        }
        if !self.arm_on {
            self.debt = 0;
        }
    }
    fn find(&mut self, pc: u32) -> Option<BlockFn> {
        let at = pc & (RAM as u32 - 1);
        // Blocs partagés entre les répétitions de la mémoire : seul le premier exemplaire est gardé.
        if pc != at {
            self.arm.r[15] = at;
        }
        let k = self.table[at as usize / 4];
        if k != u32::MAX {
            return Some(self.blocks[k as usize].f);
        }
        let ram = &self.ram;
        let code = |a: u32| -> Option<u32> { (a >> 14 == at >> 14).then(|| u32::from_le_bytes(ram[a as usize..a as usize + 4].try_into().unwrap())) };
        let lit = (!self.verify).then_some((at & !0x3FFF, at & !0x3FFF));
        let mut limit = recomp::MAX_INSTRUCTIONS;
        let (f, len) = loop {
            let b = recomp::build(&*self.jit.isa, &code, at, false, false, lit, limit);
            let len = b.end.wrapping_sub(at);
            match self.jit.compile_code(0, b.func) {
                Ok((f, _)) => break (f, len),
                Err(_) if limit == 1 => return None,
                Err(_) => limit /= 2,
            }
        };
        let k = self.blocks.len() as u32;
        self.blocks.push(Block { at, len, f, alive: true });
        self.table[at as usize / 4] = k;
        for h in at / 2..(at + len) / 2 {
            self.code_map[h as usize >> 3] |= 1 << (h & 7);
        }
        Some(f)
    }
    fn run_verified(&mut self, f: BlockFn) -> u32 {
        let mut reference = (*self.arm).clone();
        self.log.clear();
        // Code du bloc avant son exécution (il peut s'écrire dessus).
        let base = reference.r[15];
        let code: Vec<u32> = (0..recomp::MAX_INSTRUCTIONS as u32 + 1).map(|i| self.ram_read(base.wrapping_add(4 * i), 4)).collect();
        let r = unsafe { f(&mut *self.arm as *mut Arm as *mut u8) };
        let cycles = r & !arm::PENDING_BIT;
        let mut got = (*self.arm).clone();
        if r & arm::PENDING_BIT != 0 {
            got.do_pending();
        }
        let mut bus = Replay { log: &self.log, pos: 0, bad: false, base, code: &code };
        let mut done = 0;
        while done < cycles {
            done += reference.step(&mut bus);
        }
        let regs = |a: &Arm| (a.r, a.cpsr(), a.usr, a.fiq, a.bank, a.spsr);
        self.checked += 1;
        if bus.bad || bus.pos != self.log.len() || regs(&got) != regs(&reference) || done != cycles {
            self.mismatches += 1;
        }
        r
    }

    // --- Voies ---

    fn r(&self, ch: usize, a: usize) -> u32 {
        self.regs[ch * 0x20 + a / 4] as u32
    }
    fn key_all(&mut self) {
        for ch in 0..64 {
            let on = self.r(ch, 0) & 0x4000 != 0;
            let v = &mut self.voices[ch];
            if on && (!v.key || !v.on || v.env == Env::Release) {
                v.key = true;
                v.on = true;
                v.pos = 0;
                v.frac = 0;
                v.cur = 0;
                v.prev = 0;
                (v.step, v.last) = (127, 0);
                (v.loop_step, v.loop_last) = (127, 0);
                v.env = Env::Attack;
                v.level = 0x280;
                v.fenv = Env::Attack;
                v.looped = false;
                (v.y1, v.y2) = (0, 0);
                let flv0 = self.r(ch, 0x2C) as i32 & 0x1FFF;
                self.voices[ch].flevel = flv0;
                // Attaque la plus rapide : immédiate.
                if self.rate(ch, self.r(ch, 0x10) & 31) >= 62 {
                    self.voices[ch].level = 0;
                    self.voices[ch].env = Env::Decay1;
                }
                self.fetch(ch);
            } else if !on && v.key {
                v.key = false;
                v.env = Env::Release;
                v.fenv = Env::Release;
            }
        }
    }
    /// Vitesse d'enveloppe effective (0-63).
    fn rate(&self, ch: usize, r: u32) -> u32 {
        if r == 0 {
            return 0;
        }
        let krs = self.r(ch, 0x14) >> 10 & 15;
        let pitch = self.r(ch, 0x18);
        let oct = (pitch >> 11 & 15) as i32;
        let oct = if oct & 8 != 0 { oct - 16 } else { oct };
        let mut e = r as i32 * 2;
        if krs != 15 {
            e += (krs as i32 + oct) * 2 + (pitch >> 9 & 1) as i32;
        }
        e.clamp(0, 63) as u32
    }
    /// Pas d'enveloppe à cet échantillon pour une vitesse (0 : rien).
    fn inc(&self, rate: u32) -> i32 {
        if rate < 2 {
            return 0;
        }
        const PAT: [[i32; 8]; 4] = [[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 1], [0, 1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]];
        let shift = 12i32 - (rate as i32 >> 2);
        if shift > 0 {
            if self.eg & ((1 << shift) - 1) != 0 {
                return 0;
            }
            PAT[(rate & 3) as usize][(self.eg >> shift & 7) as usize]
        } else {
            PAT[(rate & 3) as usize][(self.eg & 7) as usize] << -shift
        }
    }

    /// Échantillon suivant de la voie (position déjà avancée).
    fn fetch(&mut self, ch: usize) {
        let sa = (self.r(ch, 0) & 0x7F) << 16 | self.r(ch, 4);
        let fmt = self.r(ch, 0) >> 7 & 3;
        let pos = self.voices[ch].pos;
        let s = match fmt {
            0 => self.ram_read((sa & !1).wrapping_add(pos * 2), 2) as i16 as i32,
            1 => (self.ram_read(sa.wrapping_add(pos), 1) as i8 as i32) << 8,
            _ => {
                let b = self.ram_read(sa.wrapping_add(pos / 2), 1);
                let n = b >> (4 * (pos & 1)) & 15;
                let lsa = self.r(ch, 8);
                let v = &mut self.voices[ch];
                if pos == lsa && !v.looped {
                    (v.loop_step, v.loop_last) = (v.step, v.last);
                }
                let d = v.step * (2 * (n as i32 & 7) + 1) / 8;
                v.last = (v.last + if n & 8 != 0 { -d } else { d }).clamp(-32768, 32767);
                v.step = ((v.step * ADPCM[n as usize & 7]) >> 8).clamp(127, 24576);
                v.last
            }
        };
        let v = &mut self.voices[ch];
        v.prev = v.cur;
        v.cur = s;
    }

    fn advance(&mut self, ch: usize) {
        let (lsa, lea) = (self.r(ch, 8), self.r(ch, 0xC));
        let r0 = self.r(ch, 0);
        let lslink = self.r(ch, 0x14) & 0x4000 != 0;
        let v = &mut self.voices[ch];
        v.pos += 1;
        if lslink && v.env == Env::Attack && v.pos >= lsa {
            v.env = Env::Decay1;
        }
        if v.pos >= lea.max(1) {
            if r0 & 0x200 != 0 {
                v.pos = lsa;
                v.looped = true;
                if r0 >> 7 & 3 == 2 {
                    (v.step, v.last) = (v.loop_step, v.loop_last);
                }
            } else {
                v.looped = true;
                v.on = false;
                v.level = 0x3FF;
                v.env = Env::Release;
                return;
            }
        }
        self.fetch(ch);
    }

    fn envelopes(&mut self, ch: usize) {
        let (r10, r14) = (self.r(ch, 0x10), self.r(ch, 0x14));
        let (state, fstate) = (self.voices[ch].env, self.voices[ch].fenv);
        let rate = match state {
            Env::Attack => r10 & 31,
            Env::Decay1 => r10 >> 6 & 31,
            Env::Decay2 => r10 >> 11 & 31,
            Env::Release => r14 & 31,
        };
        let e = self.rate(ch, rate);
        let i = self.inc(e);
        let dl = (r14 >> 5 & 31) as i32;
        let v = &mut self.voices[ch];
        if i != 0 {
            match state {
                Env::Attack => {
                    v.level += (!v.level * i) >> 4;
                    if v.level <= 0 {
                        v.level = 0;
                        if r14 & 0x4000 == 0 {
                            v.env = Env::Decay1;
                        }
                    }
                }
                _ => {
                    v.level += i;
                    if state == Env::Decay1 && v.level >> 5 >= dl {
                        v.env = Env::Decay2;
                    }
                    if v.level >= 0x3FF {
                        v.level = 0x3FF;
                        v.on = false;
                        v.env = Env::Release;
                    }
                }
            }
        } else if state == Env::Decay1 && v.level >> 5 >= dl {
            v.env = Env::Decay2;
        }
        // Filtre.
        if self.r(ch, 0x28) & 0x20 != 0 {
            return;
        }
        let (rate, target) = match fstate {
            Env::Attack => (self.r(ch, 0x40) >> 8 & 31, self.r(ch, 0x30)),
            Env::Decay1 => (self.r(ch, 0x40) & 31, self.r(ch, 0x34)),
            Env::Decay2 => (self.r(ch, 0x44) >> 8 & 31, self.r(ch, 0x38)),
            Env::Release => (self.r(ch, 0x44) & 31, self.r(ch, 0x3C)),
        };
        let e = self.rate(ch, rate);
        let i = self.inc(e);
        let target = target as i32 & 0x1FFF;
        let v = &mut self.voices[ch];
        if v.flevel < target {
            v.flevel = (v.flevel + i).min(target);
        } else {
            v.flevel = (v.flevel - i).max(target);
        }
        if v.flevel == target {
            v.fenv = match fstate {
                Env::Attack => Env::Decay1,
                Env::Decay1 => Env::Decay2,
                s => s,
            };
        }
    }

    /// Oscillateur lent : (décalage de hauteur, atténuation).
    fn lfo(&mut self, ch: usize) -> (i32, i32) {
        let r = self.r(ch, 0x1C);
        let noise = self.noise;
        let v = &mut self.voices[ch];
        if r & 0x8000 != 0 {
            v.lfo = 0;
            v.lfo_cnt = 0;
        }
        if r & 0xE7 == 0 {
            return (0, 0);
        }
        // Période d'un des 256 pas, en échantillons.
        let f = r >> 10 & 31;
        let period = {
            let g = f >> 2;
            let l = 4 - (f & 3);
            let base = 128u32 >> g;
            (l * base).max(1) * 2
        };
        v.lfo_cnt += 1;
        if v.lfo_cnt >= period.max(1) {
            v.lfo_cnt = 0;
            v.lfo = (v.lfo + 1) & 255;
        }
        let wave = |k: u32, p: u32| -> (i32, u32) {
            // (signée pour la hauteur, positive pour l'amplitude)
            match k {
                0 => (p as i8 as i32, p),
                1 => (if p < 128 { 127 } else { -128 }, if p < 128 { 255 } else { 0 }),
                2 => {
                    let t = p & 63;
                    let s = match p >> 6 {
                        0 => t as i32 * 2,
                        1 => 127 - t as i32 * 2,
                        2 => -(t as i32 * 2),
                        _ => t as i32 * 2 - 128,
                    };
                    (s, if p < 128 { p * 2 } else { 510 - p * 2 })
                }
                _ => ((noise & 255) as i8 as i32, noise & 255),
            }
        };
        let (ps, pw, as_, aw) = (r >> 5 & 7, r >> 8 & 3, r & 7, r >> 3 & 3);
        let p = if ps != 0 { (wave(pw, v.lfo).0 << ps) >> 8 } else { 0 };
        // Profondeurs : 0,4 à 24 dB en unités de 3/32 dB.
        let a = if as_ != 0 { (wave(aw, v.lfo).1 >> (7 - as_)) as i32 } else { 0 };
        (p, a)
    }

    /// Un échantillon stéréo ; `cdda` : son du disque.
    pub fn sample(&mut self, cdda: [i16; 2]) {
        self.samples += 1;
        if self.arm_on {
            self.run_arm(ARM_PER_SAMPLE);
        }
        self.tick_timers();
        self.eg = self.eg.wrapping_add(1);
        self.noise = (self.noise >> 1) ^ ((self.noise & 1).wrapping_neg() & 0x1_2000);
        let mut mix = [0i64; 2];
        self.dsp.mixs = [0; 16];
        for ch in 0..64 {
            if !self.voices[ch].on {
                continue;
            }
            let (dp, da) = self.lfo(ch);
            let r18 = self.r(ch, 0x18);
            let oct = (r18 >> 11 & 15) as i32;
            let oct = if oct & 8 != 0 { oct - 16 } else { oct };
            let base = ((r18 & 0x3FF | 0x400) as i32 + dp).max(0) as u32;
            // Pas en 1/1024 d'échantillon, deux bits de plus pour les octaves basses.
            let inc = if oct >= 0 { base << oct } else { base >> -oct };
            let v = &self.voices[ch];
            // Échantillon interpolé entre le précédent et le courant.
            let mut s = v.prev + (((v.cur - v.prev) * v.frac as i32) >> 10);
            if self.r(ch, 0) & 0x400 != 0 {
                // Source : bruit.
                s = (self.noise & 0xFFFF) as i16 as i32;
            }
            let r28 = self.r(ch, 0x28);
            if r28 & 0x20 == 0 {
                let fv = self.voices[ch].flevel;
                let f = (((fv & 0xFF) | 0x100) << 4) >> ((fv >> 8) ^ 0x1F).clamp(0, 31);
                let q = QTABLE[(r28 & 31) as usize];
                let v = &mut self.voices[ch];
                let y = ((f as i64 * s as i64 + (0x2000 - f + q) as i64 * v.y1 as i64 - q as i64 * v.y2 as i64) >> 13) as i32;
                s = y.clamp(-32768, 32767);
                v.y2 = v.y1;
                v.y1 = s;
            }
            let v = &self.voices[ch];
            let att = if r28 & 0x40 != 0 { 0 } else { v.level + (r28 >> 8) as i32 * 4 + da };
            let s = if att >= 0x3FF { 0 } else { (s * self.gain[att as usize]) >> 15 };
            // Envoi direct.
            let r24 = self.r(ch, 0x24);
            let (dl, dr) = pan(r24 >> 8 & 15, r24 & 31);
            mix[0] += ((s as i64) * self.send(dl)) >> 15;
            mix[1] += ((s as i64) * self.send(dr)) >> 15;
            // Vers le DSP.
            let r20 = self.r(ch, 0x20);
            let im = r20 >> 4 & 15;
            if im != 0 {
                let m = &mut self.dsp.mixs[(r20 & 15) as usize];
                let g = self.gain[((15 - im) * 32) as usize] as i64;
                *m = (*m as i64 + (((s as i64) << 4) * g >> 15)).clamp(-0x8_0000, 0x7_FFFF) as i32;
            }
            self.envelopes(ch);
            let f = self.voices[ch].frac + inc;
            self.voices[ch].frac = f & 1023;
            for _ in 0..f >> 10 {
                if !self.voices[ch].on {
                    break;
                }
                self.advance(ch);
            }
        }
        // DSP.
        self.dsp.exts = [cdda[0] as i32, cdda[1] as i32];
        if self.dsp_dirty {
            self.dsp_dirty = false;
            self.dsp_code = if self.dsp.empty() { None } else { self.dsp.compile(&mut self.jit).ok() };
            if self.dsp_code.is_none() {
                self.dsp.efreg = [0; 16];
            }
        }
        if let Some(f) = self.dsp_code {
            // SAFETY : programme traduit pour cet état.
            unsafe { f(&mut *self.dsp as *mut Dsp as *mut u8) };
        }
        for k in 0..18 {
            let r = self.regs[(0x2000 + 4 * k) / 4] as u32;
            let s = if k < 16 { self.dsp.efreg[k].clamp(-32768, 32767) as i64 } else { cdda[k - 16] as i64 };
            if s != 0 {
                let (l, rr) = pan(r >> 8 & 15, r & 31);
                mix[0] += (s * self.send(l)) >> 15;
                mix[1] += (s * self.send(rr)) >> 15;
            }
        }
        let mvol = self.regs[0x2800 / 4] as u32;
        let g = self.send(mvol & 15);
        let mut o = mix.map(|m| ((m * g) >> 15).clamp(-32768, 32767) as i16);
        if mvol & 0x8000 != 0 {
            let m = ((o[0] as i32 + o[1] as i32) / 2) as i16;
            o = [m; 2];
        }
        self.out.extend_from_slice(&o);
    }
    /// Gain d'un niveau d'envoi (0 : muet, 15 : plein, 3 dB par pas).
    fn send(&self, l: u32) -> i64 {
        if l == 0 {
            0
        } else {
            self.gain[((15 - l) * 32) as usize] as i64
        }
    }

    fn tick_timers(&mut self) {
        self.counter = self.counter.wrapping_add(1);
        for i in 0..3 {
            let p = self.regs[0x2890 / 4 + i] as u32 >> 8 & 7;
            if self.counter & ((1 << p) - 1) == 0 {
                self.timers[i] += 1;
                if self.timers[i] >= 256 {
                    self.timers[i] = 0;
                    self.raise(6 + i as u32);
                }
            }
        }
        // Un échantillon passé.
        if (self.regs[0x289C / 4] | self.regs[0x28B4 / 4]) & 0x400 != 0 {
            self.raise(10);
        }
    }

    // --- Horloge ---

    pub fn rtc_read(&self, a: u32) -> u32 {
        match a & 0xFF {
            0 => self.rtc >> 16,
            4 => self.rtc & 0xFFFF,
            _ => 0,
        }
    }
    pub fn rtc_write(&mut self, a: u32, v: u32) {
        match a & 0xFF {
            0 if self.rtc_write => {
                self.rtc = self.rtc & 0xFFFF | v << 16;
                self.rtc_write = false;
            }
            4 if self.rtc_write => self.rtc = self.rtc & 0xFFFF_0000 | v & 0xFFFF,
            8 => self.rtc_write = v & 1 != 0,
            _ => {}
        }
    }
    pub fn stats(&self) -> String {
        format!("ARM7 {:.1} M cycles, {} blocs, DSP {}, {} échantillons", self.executed as f64 / 1e6, self.blocks.len(), if self.dsp_code.is_some() { "actif" } else { "arrêté" }, self.samples)
    }
}

/// Niveaux gauche et droit d'un envoi : `l` niveau (0-15), `p` position (bit 4 : côté atténué).
fn pan(l: u32, p: u32) -> (u32, u32) {
    let k = p & 15;
    let low = if k == 15 { 0 } else { l.saturating_sub(k) };
    if l == 0 {
        (0, 0)
    } else if p & 16 != 0 {
        (l, low)
    } else {
        (low, l)
    }
}

/// 2^(-i/64) sur 15 bits, sans fonction mathématique de l'appareil.
fn gain_table() -> Vec<i32> {
    // Racine 64e de 2 par racines carrées successives (exactes en IEEE).
    let mut root = 2.0f64;
    for _ in 0..6 {
        root = root.sqrt();
    }
    let mut v = Vec::with_capacity(0x400);
    let mut x = 32768.0f64;
    for _ in 0..0x400 {
        v.push(x as i32);
        x /= root;
    }
    v
}
