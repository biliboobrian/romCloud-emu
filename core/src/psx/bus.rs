//! Mémoire, registres, interruptions, DMA, compteurs et échéances.
//!
//! Le temps est compté en cycles du processeur (`u64`). `deadline` : instant où `cpu.left` atteint zéro ;
//! toute échéance plus proche raccourcit `left` pour rendre la main à temps.
use super::cdrom::Cdrom;
use super::code::CodeMap;
use super::gpu::{Gpu, VIDEO_NTSC, VIDEO_PAL};
use super::mdec::Mdec;
use super::pad::Sio;
use super::r3000::*;
use super::spu::Spu;

pub const NEVER: u64 = u64::MAX;
pub const RAM_SIZE: usize = 0x20_0000;
pub const LINE_SHIFT: u32 = 6;

const IRQ_VBLANK: u32 = 0;
const IRQ_GPU: u32 = 1;
const IRQ_CDROM: u32 = 2;
const IRQ_DMA: u32 = 3;
const IRQ_TMR0: u32 = 4;
const IRQ_SIO0: u32 = 7;
const IRQ_SPU: u32 = 9;

/// Cycles d'un échantillon du SPU.
const SPU_CYCLES: u64 = 768;

#[derive(Clone, Copy, Default)]
struct Timer {
    count: u32,
    target: u32,
    mode: u32,
    /// Reste des divisions (cycles, ou cycles vidéo en 32.32).
    frac: u64,
    fired: bool,
    /// Arrêté par la synchronisation.
    paused: bool,
}

#[derive(Clone, Copy, Default)]
struct Chan {
    madr: u32,
    bcr: u32,
    chcr: u32,
    /// Instant de fin (NEVER : rien en cours).
    done: u64,
}

pub struct Bus {
    pub ram: Vec<u8>,
    pub scratch: Vec<u8>,
    pub bios: Vec<u8>,
    pub code: CodeMap,
    pub deadline: u64,
    pub istat: u32,
    pub imask: u32,
    dma: [Chan; 7],
    dpcr: u32,
    dicr: u32,
    timers: [Timer; 3],
    t_timers: u64,
    pub gpu: Gpu,
    pub spu: Spu,
    t_spu: u64,
    pub cd: Cdrom,
    pub sio: Sio,
    pub mdec: Mdec,
    t_mdec: u64,
    memctrl: [u32; 9],
    ram_size: u32,
    pub cache_ctrl: u32,
    /// Prochain événement vidéo, et position du balayage.
    t_video: u64,
    video_frac: u64,
    pub line: u32,
    in_hblank: bool,
    pub frame_done: bool,
    pub tty: Vec<u8>,
    /// Essais : sortie d'un programme (port d'extension 2).
    pub exit_code: Option<u32>,
    sio1: [u32; 4],
    gp0_buf: Vec<u32>,
    /// Essais : journal des transferts et du lecteur.
    pub trace: bool,
    prof_spu: u64,
    prof_cd: u64,
    pub prof_events: u64,
    pub prof_scan: u64,
}

impl Bus {
    pub fn new(bios: Vec<u8>, cd: Cdrom, code: CodeMap) -> Bus {
        Bus {
            ram: vec![0; RAM_SIZE],
            scratch: vec![0; 0x400],
            bios,
            code,
            deadline: 0,
            istat: 0,
            imask: 0,
            dma: [Chan { done: NEVER, ..Chan::default() }; 7],
            dpcr: 0x0765_4321,
            dicr: 0,
            timers: [Timer { mode: 0x400, ..Timer::default() }; 3],
            t_timers: 0,
            gpu: Gpu::new(),
            spu: Spu::new(),
            t_spu: 0,
            cd,
            sio: Sio::new(),
            mdec: Mdec::new(),
            t_mdec: NEVER,
            memctrl: [0; 9],
            ram_size: 0x0B88,
            cache_ctrl: 0,
            t_video: 2000,
            video_frac: 0,
            line: 0,
            in_hblank: false,
            frame_done: false,
            tty: Vec::new(),
            exit_code: None,
            sio1: [0; 4],
            gp0_buf: Vec::new(),
            trace: std::env::var_os("PSX_LOG").is_some(),
            prof_spu: 0,
            prof_cd: 0,
            prof_events: 0,
            prof_scan: 0,
        }
    }

    #[inline]
    fn now(&self, cpu: &Cpu, cyc: u32) -> u64 {
        (self.deadline as i64 - cpu.left as i64 + cyc as i64) as u64
    }

    // --- Échéances ---

    fn next_event(&self) -> u64 {
        let mut t = self.video_horizon().min(self.cd.next_event()).min(self.sio.next_event()).min(self.t_mdec);
        for c in &self.dma {
            t = t.min(c.done);
        }
        t = t.min(self.timer_event());
        // SPU : par paquets, plus courts si une interruption est attendue.
        let step = if self.spu.irq_enabled() { 2 } else { 128 };
        t.min(self.t_spu + step * SPU_CYCLES)
    }

    /// Après un accès à un registre : interruptions et échéance revues.
    fn touch(&mut self, cpu: &mut Cpu, cyc: u32) {
        self.lines_to_cause(cpu);
        let now = self.now(cpu, cyc);
        let mut t = self.next_event();
        if cpu.irq_pending() {
            t = now;
        }
        if t < self.deadline {
            let t = t.max(now);
            let d = (self.deadline - t) as i64;
            self.deadline = t;
            cpu.left -= d as i32;
        }
    }

    fn lines_to_cause(&mut self, cpu: &mut Cpu) {
        if self.gpu.irq {
            self.gpu.irq = false;
            self.irq(IRQ_GPU);
        }
        if self.cd.irq {
            self.cd.irq = false;
            self.irq(IRQ_CDROM);
        }
        if self.sio.irq {
            self.sio.irq = false;
            self.irq(IRQ_SIO0);
        }
        if self.spu.irq {
            self.spu.irq = false;
            self.irq(IRQ_SPU);
        }
        let on = self.istat & self.imask != 0;
        cpu.cop0[CAUSE] = cpu.cop0[CAUSE] & !0x400 | (on as u32) << 10;
    }

    fn irq(&mut self, n: u32) {
        self.istat |= 1 << n;
    }

    /// Essais : état des interruptions et du lecteur.
    pub fn state(&self) -> String {
        let d: Vec<String> = self.dma.iter().map(|c| format!("{:X}/{:X}", c.chcr, c.bcr)).collect();
        let prof = self.gpu.prof.map(|p| format!("
dessin {:.0} ms ({} commandes), son {:.0} ms, disque {:.0} ms, échéances {:.0} ms (son et disque compris), image {:.0} ms", p.0 as f64 / 1e6, p.1, self.prof_spu as f64 / 1e6, self.prof_cd as f64 / 1e6, self.prof_events as f64 / 1e6, self.prof_scan as f64 / 1e6)).unwrap_or_default();
        format!("{prof}
IRQ {:X} masque {:X}, DPCR {:X}, DICR {:X}, DMA {}, {}", self.istat, self.imask, self.dpcr, self.dicr, d.join(" "), self.cd.state())
    }

    pub fn events_reset(&mut self, cpu: &mut Cpu) {
        cpu.left = 0;
        self.deadline = 0;
    }

    /// `left` épuisé : traite les événements passés et fixe l'échéance suivante.
    pub fn events(&mut self, cpu: &mut Cpu) {
        let now = self.now(cpu, 0);
        for _ in 0..64 {
            while self.t_video <= now {
                self.video_event();
            }
            self.sync_timers(now);
            if self.cd.next_event() <= now {
                let t = self.gpu.prof.map(|_| std::time::Instant::now());
                self.cd.run(now);
                if let Some(t) = t {
                    self.prof_cd += t.elapsed().as_nanos() as u64;
                }
            }
            if self.sio.next_event() <= now {
                self.sio.run(now);
            }
            for i in 0..7 {
                if self.dma[i].done <= now {
                    self.dma[i].done = NEVER;
                    self.dma_finish(i);
                }
            }
            if self.t_mdec <= now {
                self.t_mdec = NEVER;
                self.mdec_pump(now);
            }
            self.sync_spu(now);
            if self.next_event() > now {
                break;
            }
        }
        self.lines_to_cause(cpu);
        let t = self.next_event().max(now + 1).min(now + 100_000);
        self.deadline = t;
        cpu.left = (t - now) as i32;
    }

    // --- Vidéo ---

    fn video_rate(&self) -> (u64, u64, u32) {
        // (cycles vidéo par cycle, 32.32 ; cycles vidéo par ligne ; lignes par trame)
        if self.gpu.pal() {
            (VIDEO_PAL, 3406, 314)
        } else {
            (VIDEO_NTSC, 3413, 263)
        }
    }

    /// Prochain événement vidéo qui compte : début ou fin du retour vertical, ou chaque demi-ligne si un
    /// compteur en dépend. Les autres sont rattrapés quand un registre est lu ou écrit.
    fn video_horizon(&self) -> u64 {
        let t = &self.timers;
        if t[0].mode & 1 != 0 || (t[1].mode & 0x100 != 0 && t[1].mode & 0x30 != 0) {
            return self.t_video;
        }
        let (_, _, lines) = self.video_rate();
        let d = |l: u32| if l > self.line { l - self.line } else { l + lines - self.line };
        let n = d(self.gpu.y_range.0.min(lines - 1)).min(d(self.gpu.y_range.1.min(lines - 1)));
        // Au plus 2168 cycles par ligne (PAL), au moins 2150 : on arrive toujours avant.
        self.t_video + (n.saturating_sub(1)) as u64 * 2150
    }

    /// Deux événements par ligne : début (affichage) et retour horizontal.
    fn video_event(&mut self) {
        let t = self.t_video;
        if (self.timers[0].mode | self.timers[1].mode) & 1 != 0 {
            self.sync_timers(t);
        }
        let (rate, line_len, lines) = self.video_rate();
        let hstart = 2560u64 + 260;
        let hlen = line_len - hstart;
        let span;
        if !self.in_hblank {
            // Fin de la partie visible : retour horizontal.
            self.in_hblank = true;
            span = hlen;
            self.hblank(true);
        } else {
            self.in_hblank = false;
            span = hstart;
            self.hblank(false);
            self.line += 1;
            if self.line >= lines {
                self.line = 0;
            }
            let (top, bottom) = (self.gpu.y_range.0, self.gpu.y_range.1.min(lines - 1));
            self.gpu.line = self.line;
            if self.line == bottom {
                self.gpu.in_vblank = true;
                self.vblank(true);
                self.irq(IRQ_VBLANK);
                self.gpu.field = if self.gpu.interlaced() { self.gpu.field ^ 1 } else { 0 };
                self.gpu.update_skip();
                self.frame_done = true;
            } else if self.line == top && self.gpu.in_vblank {
                self.gpu.in_vblank = false;
                self.vblank(false);
            }
        }
        // Durée en cycles du processeur, reste gardé.
        let num = (span << 32) + self.video_frac;
        self.video_frac = num % rate;
        self.t_video = t + num / rate;
    }

    fn hblank(&mut self, on: bool) {
        if on {
            let m = self.timers[1].mode;
            if m & 0x100 != 0 && !self.timers[1].paused {
                self.advance(1, 1);
            }
        }
        self.gate(0, on);
    }
    fn vblank(&mut self, on: bool) {
        self.gate(1, on);
    }

    /// Entrée ou sortie d'un retour (synchronisation des compteurs 0 et 1).
    fn gate(&mut self, i: usize, on: bool) {
        let t = &mut self.timers[i];
        if t.mode & 1 == 0 {
            return;
        }
        match t.mode >> 1 & 3 {
            0 => t.paused = on,
            1 => {
                if on {
                    t.count = 0;
                }
            }
            2 => {
                if on {
                    t.count = 0;
                }
                t.paused = !on;
            }
            _ => {
                if on {
                    t.paused = false;
                    t.mode &= !1;
                }
            }
        }
    }

    // --- Compteurs ---

    fn sync_timers(&mut self, now: u64) {
        if now <= self.t_timers {
            return;
        }
        let dt = now - self.t_timers;
        self.t_timers = now;
        for i in 0..3 {
            if self.timers[i].paused {
                continue;
            }
            let m = self.timers[i].mode;
            let n = match i {
                0 if m & 0x100 != 0 => {
                    let (rate, _, _) = self.video_rate();
                    let div = (self.gpu.dot_div() as u64) << 32;
                    let v = self.timers[0].frac + dt * rate;
                    self.timers[0].frac = v % div;
                    v / div
                }
                1 if m & 0x100 != 0 => 0,
                2 if m & 0x200 != 0 => {
                    let v = self.timers[2].frac + dt;
                    self.timers[2].frac = v & 7;
                    v >> 3
                }
                _ => dt,
            };
            if n > 0 {
                self.advance(i, n);
            }
        }
    }

    fn advance(&mut self, i: usize, n: u64) {
        let t = &mut self.timers[i];
        let mut left = n;
        let mut fire = false;
        let zret = t.mode & 8 != 0;
        while left > 0 {
            let limit = if zret && t.count <= t.target { t.target } else { 0xFFFF };
            if t.count >= limit {
                t.count = 0;
                left -= 1;
                let period = t.target as u64 + 1;
                // Périodes entières sautées d'un coup.
                if zret && limit == t.target && left > 2 * period {
                    left %= period;
                }
            } else {
                let stop = if t.count < t.target { t.target } else { 0xFFFF };
                let d = ((stop - t.count) as u64).min(left);
                t.count += d as u32;
                left -= d;
            }
            if t.count == t.target {
                t.mode |= 0x800;
                fire |= t.mode & 0x10 != 0;
                if zret && t.target == 0 {
                    break;
                }
            }
            if t.count == 0xFFFF {
                t.mode |= 0x1000;
                fire |= t.mode & 0x20 != 0;
            }
        }
        if fire && !(t.fired && t.mode & 0x40 == 0) {
            t.fired = true;
            if t.mode & 0x80 != 0 {
                t.mode ^= 0x400;
                if t.mode & 0x400 == 0 {
                    self.irq(IRQ_TMR0 + i as u32);
                }
            } else {
                self.irq(IRQ_TMR0 + i as u32);
            }
        }
    }

    /// Instant de la prochaine interruption d'un compteur.
    fn timer_event(&self) -> u64 {
        let mut best = NEVER;
        for (i, t) in self.timers.iter().enumerate() {
            if t.paused || t.mode & 0x30 == 0 || (t.fired && t.mode & 0x40 == 0) || (i == 1 && t.mode & 0x100 != 0) {
                continue;
            }
            let mut n = u64::MAX;
            if t.mode & 0x10 != 0 {
                n = if t.count < t.target { t.target - t.count } else { 0x1_0000 - t.count + t.target } as u64;
                if t.mode & 8 != 0 && t.count == t.target {
                    n = t.target as u64 + 1;
                }
            }
            if t.mode & 0x20 != 0 {
                let m = if t.count < 0xFFFF { 0xFFFF - t.count } else { 0x1_0000 };
                n = n.min(m as u64);
            }
            if n == u64::MAX {
                continue;
            }
            let n = n.max(1);
            let dt = match i {
                0 if t.mode & 0x100 != 0 => {
                    let (rate, _, _) = self.video_rate();
                    let div = self.gpu.dot_div() as u64;
                    (((n * div) << 32).saturating_sub(t.frac)).div_ceil(rate)
                }
                2 if t.mode & 0x200 != 0 => n * 8 - t.frac.min(7),
                _ => n,
            };
            best = best.min(self.t_timers + dt.max(1));
        }
        best
    }

    fn timer_read(&mut self, off: u32) -> u32 {
        let i = (off >> 4 & 3).min(2) as usize;
        let t = &mut self.timers[i];
        match off & 15 {
            0 => t.count,
            4 => {
                let m = t.mode;
                t.mode &= !0x1800;
                m
            }
            8 => t.target,
            _ => 0,
        }
    }

    fn timer_write(&mut self, off: u32, v: u32) {
        let i = (off >> 4 & 3).min(2) as usize;
        let vblank = self.gpu.in_vblank;
        let hblank = self.in_hblank;
        let t = &mut self.timers[i];
        match off & 15 {
            0 => {
                t.count = v & 0xFFFF;
            }
            4 => {
                t.mode = v & 0x3FF | 0x400 | t.mode & 0x1800;
                t.count = 0;
                t.frac = 0;
                t.fired = false;
                let sync = v & 1 != 0;
                let k = v >> 1 & 3;
                t.paused = sync
                    && match i {
                        2 => k == 0 || k == 3,
                        _ => {
                            let on = if i == 0 { hblank } else { vblank };
                            match k {
                                0 => on,
                                1 => false,
                                2 => !on,
                                _ => true,
                            }
                        }
                    };
            }
            8 => t.target = v & 0xFFFF,
            _ => {}
        }
    }

    // --- SPU ---

    fn sync_spu(&mut self, now: u64) {
        if self.t_spu + SPU_CYCLES > now {
            return;
        }
        let t = self.gpu.prof.map(|_| std::time::Instant::now());
        while self.t_spu + SPU_CYCLES <= now {
            self.t_spu += SPU_CYCLES;
            let cd = self.cd.sample();
            self.spu.tick(cd);
        }
        if let Some(t) = t {
            self.prof_spu += t.elapsed().as_nanos() as u64;
        }
    }

    // --- DMA ---

    fn dma_read_reg(&self, off: u32) -> u32 {
        let c = (off >> 4 & 15) as usize;
        match off {
            0x70 => self.dpcr,
            0x74 => self.dicr,
            _ if c < 7 => match off & 12 {
                0 => self.dma[c].madr,
                4 => self.dma[c].bcr,
                _ => self.dma[c].chcr,
            },
            0x78 => 0x7FFA_C68B,
            _ => 0x00FF_FFF7,
        }
    }

    fn dma_write_reg(&mut self, cpu: &mut Cpu, off: u32, v: u32, now: u64) {
        let c = (off >> 4 & 15) as usize;
        match off {
            0x70 => {
                self.dpcr = v;
                for c in 0..7 {
                    self.dma_start(cpu, c, now);
                }
            }
            0x74 => {
                let ack = v & 0x7F00_0000;
                self.dicr = self.dicr & !ack & 0xFF00_0000 | v & 0x00FF_803F;
                self.dicr_update();
            }
            _ if c < 7 => match off & 12 {
                0 => self.dma[c].madr = v & 0xFF_FFFF,
                4 => self.dma[c].bcr = v,
                _ => {
                    let v = if c == 6 { v & 0x5100_0000 | 2 } else { v & 0x7177_0703 };
                    self.dma[c].chcr = v;
                    // Canal relancé pendant un transfert (déjà fait ici) : le nouveau le remplace.
                    if v & (1 << 24) == 0 {
                        self.dma[c].done = NEVER;
                    } else {
                        self.dma[c].done = NEVER;
                        self.dma_start(cpu, c, now);
                    }
                }
            },
            _ => {}
        }
    }

    fn dicr_update(&mut self) {
        let flags = self.dicr >> 24 & 0x7F;
        let en = self.dicr >> 16 & 0x7F;
        let master = self.dicr & (1 << 15) != 0 || (self.dicr & (1 << 23) != 0 && flags & en != 0);
        let old = self.dicr & (1 << 31) != 0;
        self.dicr = self.dicr & 0x7FFF_FFFF | (master as u32) << 31;
        if master && !old {
            self.irq(IRQ_DMA);
        }
    }

    fn dma_finish(&mut self, c: usize) {
        self.dma[c].chcr &= !(1 << 24 | 1 << 28);
        if self.dicr & (1 << (16 + c)) != 0 {
            self.dicr |= 1 << (24 + c);
        }
        self.dicr_update();
    }

    fn word(&self, a: u32) -> u32 {
        let i = (a & 0x1F_FFFC) as usize;
        u32::from_le_bytes(self.ram[i..i + 4].try_into().unwrap())
    }
    fn set_word(&mut self, a: u32, v: u32) {
        let i = (a & 0x1F_FFFC) as usize;
        self.ram[i..i + 4].copy_from_slice(&v.to_le_bytes());
        self.code.written(a & 0x1F_FFFC);
    }

    /// Lance le transfert du canal s'il est prêt.
    fn dma_start(&mut self, cpu: &mut Cpu, c: usize, now: u64) {
        let ch = self.dma[c];
        if ch.chcr & (1 << 24) == 0 || ch.done != NEVER || self.dpcr & (8 << (c * 4)) == 0 {
            return;
        }
        let sync = ch.chcr >> 9 & 3;
        // Départ manuel attendu, sauf pour le MDEC et le SPU (demandé par le matériel).
        if sync == 0 && ch.chcr & (1 << 28) == 0 && c > 1 && c != 4 {
            return;
        }
        self.dma[c].chcr &= !(1 << 28);
        let back = ch.chcr & 2 != 0;
        let step: u32 = if back { 0xFFFF_FFFC } else { 4 };
        let words = match sync {
            0 => match ch.bcr & 0xFFFF {
                0 => 0x1_0000,
                n => n,
            },
            1 => {
                let b = match ch.bcr & 0xFFFF {
                    0 => 0x1_0000,
                    n => n,
                };
                let n = match ch.bcr >> 16 {
                    0 => 0x1_0000,
                    n => n,
                };
                b.wrapping_mul(n).min(0x20_0000)
            }
            _ => 0,
        };
        let from_ram = ch.chcr & 1 != 0;
        let mut a = ch.madr & 0x1F_FFFC;
        if self.trace {
            eprintln!("dma {c} madr {:X} bcr {:X} chcr {:X} t {now} busy {}", ch.madr, ch.bcr, ch.chcr, self.gpu.busy);
        }
        match c {
            0 | 1 => {
                self.mdec_pump(now);
                return;
            }
            2 => {
                if sync == 2 {
                    self.dma_list(now);
                    return;
                }
                if from_ram {
                    let mut buf = std::mem::take(&mut self.gp0_buf);
                    buf.clear();
                    for _ in 0..words {
                        buf.push(self.word(a));
                        a = a.wrapping_add(step);
                    }
                    self.gpu.gp0_block(&buf, now);
                    self.gp0_buf = buf;
                } else {
                    for _ in 0..words {
                        let v = self.gpu.read();
                        self.set_word(a, v);
                        a = a.wrapping_add(step);
                    }
                }
                let t = now + words as u64;
                self.dma[2].done = t.max(self.gpu.busy.saturating_sub(4000));
                // Le bus est pris par blocs : le processeur avance un peu moins vite.
                if sync == 0 {
                    self.stall(cpu, words);
                }
            }
            3 => {
                for _ in 0..words {
                    let v = self.cd.dma_read();
                    self.set_word(a, v);
                    a = a.wrapping_add(step);
                }
                // Lecture du lecteur : environ 24 cycles par mot.
                self.dma[3].done = now + words as u64 * 24;
                if sync == 0 {
                    self.stall(cpu, words * 24);
                }
            }
            4 => {
                self.sync_spu(now);
                for _ in 0..words {
                    if from_ram {
                        let v = self.word(a);
                        self.spu.dma_write(v);
                    } else {
                        let v = self.spu.dma_read();
                        self.set_word(a, v);
                    }
                    a = a.wrapping_add(step);
                }
                self.dma[4].done = now + words as u64 * 16 + 16;
            }
            6 => {
                for k in 0..words {
                    let v = if k + 1 == words { 0xFF_FFFF } else { a.wrapping_sub(4) & 0x1F_FFFF };
                    self.set_word(a, v);
                    a = a.wrapping_sub(4) & 0x1F_FFFC;
                }
                self.dma[6].done = now + words as u64;
                self.stall(cpu, words);
            }
            _ => self.dma[c].done = now + 10,
        }
        if sync == 1 {
            self.dma[c].madr = a & 0xFF_FFFF;
            self.dma[c].bcr &= 0xFFFF;
        }
    }

    fn stall(&mut self, cpu: &mut Cpu, n: u32) {
        cpu.left -= n as i32;
    }

    /// Liste chaînée vers le GPU.
    fn dma_list(&mut self, now: u64) {
        let mut a = self.dma[2].madr;
        let mut buf = std::mem::take(&mut self.gp0_buf);
        let mut words = 0u64;
        let mut nodes = 0;
        loop {
            let h = self.word(a);
            let n = h >> 24;
            buf.clear();
            for k in 0..n {
                buf.push(self.word(a + 4 + k * 4));
            }
            self.gpu.gp0_block(&buf, now);
            words += n as u64 + 1;
            nodes += 1;
            a = h & 0xFF_FFFF;
            // Fin de liste (bit 23), ou liste qui boucle.
            if a & 0x80_0000 != 0 || nodes > 0x10_0000 || words > 0x20_0000 {
                break;
            }
        }
        self.gp0_buf = buf;
        self.dma[2].madr = 0xFF_FFFF;
        // Le GPU consomme la liste en dessinant : le DMA finit avec les derniers dessins.
        let t = now + words * 2;
        self.dma[2].done = t.max(self.gpu.busy.saturating_sub(4000));
    }

    /// MDEC : données d'entrée (canal 0) et de sortie (canal 1), tant que l'un et l'autre avancent.
    fn mdec_pump(&mut self, now: u64) {
        if self.t_mdec != NEVER {
            return;
        }
        let on = |s: &Bus, c: usize| s.dma[c].chcr & (1 << 24) != 0 && s.dma[c].done == NEVER && s.dpcr & (8 << (c * 4)) != 0;
        let total = |s: &Bus, c: usize| {
            let b = s.dma[c].bcr;
            if s.dma[c].chcr >> 9 & 3 == 1 {
                (b & 0xFFFF) * (b >> 16).max(1)
            } else {
                b & 0xFFFF
            }
        };
        self.mdec.produced = 0;
        let mut moved = 0u64;
        loop {
            let mut progress = false;
            // Sortie d'abord : elle libère la place.
            if on(self, 1) && self.mdec.dma_out && !self.mdec.out.is_empty() {
                let block = (self.dma[1].bcr & 0xFFFF).max(1);
                let single = self.dma[1].chcr >> 9 & 3 != 1;
                let n = if single { (self.mdec.out.len() as u32).min(total(self, 1)) } else { block };
                if self.mdec.out.len() as u32 >= n.min(total(self, 1)) {
                    let mut a = self.dma[1].madr;
                    for _ in 0..n {
                        let v = self.mdec.read();
                        self.set_word(a, v);
                        a = a.wrapping_add(4);
                    }
                    moved += n as u64;
                    self.dma[1].madr = a & 0xFF_FFFF;
                    progress = true;
                    let end = if single {
                        let r = total(self, 1) - n;
                        self.dma[1].bcr = r;
                        r == 0
                    } else {
                        let k = (self.dma[1].bcr >> 16).max(1) - 1;
                        self.dma[1].bcr = self.dma[1].bcr & 0xFFFF | k << 16;
                        k == 0
                    };
                    if end {
                        self.dma[1].done = now + moved * 2 + 64;
                    }
                }
            }
            if on(self, 0) && self.mdec.dma_in && self.mdec.wants_input() && self.mdec.produced < 1 {
                let block = (self.dma[0].bcr & 0xFFFF).max(1);
                let single = self.dma[0].chcr >> 9 & 3 != 1;
                let mut a = self.dma[0].madr;
                for _ in 0..block {
                    let v = self.word(a);
                    self.mdec.write(v);
                    a = a.wrapping_add(4);
                }
                moved += block as u64;
                self.dma[0].madr = a & 0xFF_FFFF;
                progress = true;
                let k = if single { 0 } else { (self.dma[0].bcr >> 16).max(1) - 1 };
                self.dma[0].bcr = self.dma[0].bcr & 0xFFFF | k << 16;
                if k == 0 {
                    self.dma[0].done = now + moved * 2 + 64;
                }
            }
            if !progress {
                break;
            }
        }
        // Un macrobloc à la fois : environ 9000 par seconde.
        if self.mdec.produced > 0 && (on(self, 0) || on(self, 1)) {
            self.t_mdec = now + self.mdec.produced as u64 * 3000;
        }
    }

    // --- Mémoire et registres ---

    fn io_read(&mut self, cpu: &mut Cpu, p: u32, kind: u32, cyc: u32) -> u32 {
        let now = self.now(cpu, cyc);
        while self.t_video <= now {
            self.video_event();
        }
        let off = p & 0xFFF;
        match off {
            0x000..=0x020 => self.memctrl[(off >> 2) as usize % 9] >> ((off & 3) * 8),
            0x040..=0x04F => self.sio.read(off, now),
            0x050..=0x05F => match off & 14 {
                4 => 5,
                8 => self.sio1[0],
                10 => self.sio1[1],
                14 => self.sio1[2],
                _ => 0,
            },
            0x060..=0x063 => self.ram_size,
            0x070..=0x073 => {
                self.lines_to_cause(cpu);
                self.istat >> ((off & 3) * 8)
            }
            0x074..=0x077 => self.imask >> ((off & 3) * 8),
            0x080..=0x0FF => self.dma_read_reg(off - 0x80 & !3) >> ((off & 3) * 8),
            0x100..=0x12F => {
                self.sync_timers(now);
                let v = self.timer_read((off - 0x100) & !3) >> ((off & 3) * 8);
                self.touch(cpu, cyc);
                v
            }
            0x800..=0x803 => {
                self.cd.run(now);
                let n = [1, 1, 2, 2, 4][kind as usize];
                let mut v = 0;
                for k in 0..n {
                    // Registre de données : lu plusieurs fois de suite sur 16 ou 32 bits.
                    let r = if off & 3 == 2 { 2 } else { (off & 3) + k };
                    v |= (self.cd.read(r) as u32) << (8 * k);
                }
                self.touch(cpu, cyc);
                v
            }
            0x810..=0x813 => self.gpu.read(),
            0x814..=0x817 => {
                let mut s = self.gpu.status(now);
                // Transfert d'image en cours : pas prêt.
                if self.dma[2].done > now && self.dma[2].done != NEVER {
                    s &= !(1 << 26);
                    if self.dma[2].chcr >> 9 & 3 == 1 {
                        s &= !(1 << 28);
                    }
                }
                s >> ((off & 3) * 8)
            }
            0x820..=0x823 => {
                let v = self.mdec.read();
                self.mdec_pump(now);
                self.touch(cpu, cyc);
                v
            }
            0x824..=0x827 => self.mdec.status(),
            0xC00..=0xFFF => {
                self.sync_spu(now);
                let lo = self.spu.read(off & 0x3FE) as u32;
                if kind == 4 {
                    lo | (self.spu.read((off & 0x3FC) + 2) as u32) << 16
                } else {
                    lo >> ((off & 1) * 8)
                }
            }
            _ => 0xFFFF_FFFF,
        }
    }

    fn io_write(&mut self, cpu: &mut Cpu, p: u32, v: u32, kind: u32, cyc: u32) {
        let now = self.now(cpu, cyc);
        while self.t_video <= now {
            self.video_event();
        }
        let off = p & 0xFFF;
        match off {
            0x000..=0x020 => self.memctrl[(off >> 2) as usize % 9] = v,
            0x040..=0x04F => {
                self.sio.run(now);
                self.sio.write(off, v, now);
            }
            0x050..=0x05F => match off & 14 {
                8 => self.sio1[0] = v & 0xFF,
                10 => self.sio1[1] = v & 0xFFFF,
                14 => self.sio1[2] = v & 0xFFFF,
                _ => {}
            },
            0x060..=0x063 => self.ram_size = v,
            0x070..=0x073 => {
                self.lines_to_cause(cpu);
                self.istat &= v << ((off & 3) * 8) | if kind == 2 { 0 } else { !(0xFFFFu32 << ((off & 3) * 8)) };
            }
            0x074..=0x077 => self.imask = v & 0x7FF,
            0x080..=0x0FF => {
                let r = off - 0x80 & !3;
                let v = v << ((off & 3) * 8);
                self.dma_write_reg(cpu, r, v, now);
            }
            0x100..=0x12F => {
                self.sync_timers(now);
                self.timer_write((off - 0x100) & !3, v);
            }
            0x800..=0x803 => {
                self.cd.run(now);
                self.cd.write(off, v as u8, now);
            }
            0x810..=0x813 => {
                if self.trace {
                    eprintln!("gp0 {v:08X} field {} line {}", self.gpu.field, self.line);
                }
                self.gpu.gp0(v, now);
            }
            0x814..=0x817 => {
                if self.trace {
                    eprintln!("gp1 {v:08X} field {} line {}", self.gpu.field, self.line);
                }
                self.sync_timers(now);
                self.gpu.gp1(v, now);
            }
            0x820..=0x823 => {
                self.mdec.write(v);
                self.mdec_pump(now);
            }
            0x824..=0x827 => {
                self.mdec.control(v);
                self.mdec_pump(now);
            }
            0xC00..=0xFFF => {
                self.sync_spu(now);
                let o = off & 0x3FE;
                if kind == 2 {
                    self.spu.write(o, v as u16);
                    self.spu.write(o + 2, (v >> 16) as u16);
                } else if off & 1 == 0 {
                    self.spu.write(o, v as u16);
                }
            }
            _ => {}
        }
        self.touch(cpu, cyc);
    }

    /// Temps d'accès des registres et des autres zones (cycles en plus de la lecture ordinaire).
    fn extra(p: u32, kind: u32) -> i32 {
        let n = [1, 1, 2, 2, 4][kind as usize];
        let t = match p {
            0x1F80_1800..=0x1F80_180F => 6 * n + 2,
            0x1F80_1C00..=0x1F80_1FFF => {
                if n == 4 {
                    38
                } else {
                    17
                }
            }
            0x1FC0_0000.. => 6 * n + 1,
            0x1F00_0000..=0x1F7F_FFFF => 6 * n + 1,
            0x1F80_2000..=0x1F80_2FFF => 12 * n,
            _ => 3,
        };
        t - 1 - LOAD_EXTRA as i32
    }
}

impl Mem for Bus {
    fn fetch(&mut self, pc: u32) -> Option<u32> {
        fetch_word(&self.ram, &self.bios, pc)
    }

    fn load(&mut self, cpu: &mut Cpu, a: u32, kind: u32, cyc: u32) -> Option<u32> {
        let get = |m: &[u8], i: usize| match kind {
            0 => m[i] as i8 as i32 as u32,
            1 => m[i] as u32,
            2 => i16::from_le_bytes([m[i], m[i + 1]]) as i32 as u32,
            3 => u16::from_le_bytes([m[i], m[i + 1]]) as u32,
            _ => u32::from_le_bytes([m[i], m[i + 1], m[i + 2], m[i + 3]]),
        };
        if a & 0x5F80_0000 == 0 {
            return Some(get(&self.ram, (a & 0x1F_FFFF) as usize));
        }
        if a & 0x7FFF_FC00 == 0x1F80_0000 {
            cpu.left += LOAD_EXTRA as i32;
            return Some(get(&self.scratch, (a & 0x3FF) as usize));
        }
        if a == 0xFFFE_0130 {
            return Some(self.cache_ctrl);
        }
        if a >= 0xC000_0000 || (0x2000_0000..0x8000_0000).contains(&a) {
            return None;
        }
        let p = a & 0x1FFF_FFFF;
        cpu.left -= Bus::extra(p, kind);
        match p {
            0x1FC0_0000..=0x1FC7_FFFF => Some(get(&self.bios, (p & 0x7_FFFF) as usize)),
            0x1F80_1000..=0x1F80_1FFF => {
                let v = self.io_read(cpu, p, kind, cyc);
                Some(match kind {
                    0 => v as i8 as i32 as u32,
                    1 => v & 0xFF,
                    2 => v as i16 as i32 as u32,
                    3 => v & 0xFFFF,
                    _ => v,
                })
            }
            // Extensions 1, 2 et 3 : rien de branché.
            0x1F00_0000..=0x1F7F_FFFF | 0x1F80_2000..=0x1F80_3FFF | 0x1FA0_0000..=0x1FBF_FFFF => Some(match kind {
                1 => 0xFF,
                3 => 0xFFFF,
                _ => u32::MAX,
            }),
            _ => None,
        }
    }

    fn store(&mut self, cpu: &mut Cpu, a: u32, v: u32, kind: u32, cyc: u32) -> u32 {
        let n = [1, 2, 4][kind as usize];
        if cpu.cop0[SR] & 0x1_0000 != 0 && a < 0xC000_0000 {
            // Cache isolé : l'écriture n'atteint pas la mémoire.
            return 0;
        }
        if a & 0x5F80_0000 == 0 {
            let i = (a & 0x1F_FFFF) as usize;
            self.ram[i..i + n].copy_from_slice(&v.to_le_bytes()[..n]);
            return if self.code.written(i as u32) { 2 } else { 0 };
        }
        if a & 0x7FFF_FC00 == 0x1F80_0000 {
            let i = (a & 0x3FF) as usize;
            self.scratch[i..i + n].copy_from_slice(&v.to_le_bytes()[..n]);
            return 0;
        }
        if a == 0xFFFE_0130 {
            self.cache_ctrl = v;
            return 0;
        }
        if a >= 0xC000_0000 || (0x2000_0000..0x8000_0000).contains(&a) {
            return 1;
        }
        let p = a & 0x1FFF_FFFF;
        match p {
            0x1F80_1000..=0x1F80_1FFF => self.io_write(cpu, p, v, kind, cyc),
            0x1F80_2000..=0x1F80_3FFF => match p {
                // Ports de mise au point : sortie de texte, fin d'un programme d'essai.
                0x1F80_2023 | 0x1F80_2080 => self.tty.push(v as u8),
                0x1F80_2082 => self.exit_code = Some(v),
                _ => {}
            },
            0x1F00_0000..=0x1F7F_FFFF | 0x1FA0_0000..=0x1FC7_FFFF => {}
            _ => return 1,
        }
        0
    }

    fn status_changed(&mut self, cpu: &mut Cpu, cyc: u32) {
        if cpu.irq_pending() {
            let now = self.now(cpu, cyc);
            if now < self.deadline {
                cpu.left -= (self.deadline - now) as i32;
                self.deadline = now;
            }
        }
    }
}

/// Mot de code en `pc` (RAM ou BIOS).
#[inline]
pub fn fetch_word(ram: &[u8], bios: &[u8], pc: u32) -> Option<u32> {
    let (m, i) = if pc & 0x5F80_0000 == 0 {
        (ram, (pc & 0x1F_FFFC) as usize)
    } else if pc & 0x1FFF_FFFF >= 0x1FC0_0000 && pc & 0x1FFF_FFFF < 0x1FC8_0000 && pc < 0xC000_0000 && !(0x2000_0000..0x8000_0000).contains(&pc) {
        (bios, (pc & 0x7_FFFC) as usize)
    } else {
        return None;
    };
    Some(u32::from_le_bytes(m[i..i + 4].try_into().unwrap()))
}
