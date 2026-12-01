//! Interface du DSP (boîtes aux lettres, DMA de l'ARAM et du son) et choix de ce qui tient lieu de DSP :
//! programmes connus simulés (`ax`), ou programme de l'utilisateur recompilé (`dsp_lle`).
use super::ax::Ax;
use super::hw::*;
use std::collections::VecDeque;

/// Fréquence du son rendu.
pub const RATE: u32 = 48000;

pub const DSP_INIT: u32 = 0xDCD1_0000;
pub const DSP_RESUME: u32 = 0xDCD1_0001;
pub const DSP_YIELD: u32 = 0xDCD1_0002;
pub const DSP_DONE: u32 = 0xDCD1_0003;

/// Programme en place.
pub enum Ucode {
    /// ROM de démarrage : attend l'adresse d'un programme.
    Rom { param: u32, addr: u32, len: u32, iram: u32, pc: u32 },
    /// Petit programme d'initialisation du système.
    Init,
    Card,
    Ax(Box<Ax>),
    /// Programme recompilé.
    Lle,
}

pub struct Mail {
    pub v: u32,
    pub int: bool,
    pub delay: u64,
}

pub struct Dsp {
    pub csr: u16,
    pub ucode: Ucode,
    /// Courrier vers le processeur.
    pub out: VecDeque<Mail>,
    /// Premier courrier visible.
    ready: bool,
    last: u32,
    in_hi: u16,
    /// Changement de programme en cours : mots reçus.
    pub next: Vec<u32>,
    pub switching: bool,
    /// Programme suspendu par un autre (CARD pendant AX).
    pub saved: Option<Ucode>,
    ar: [u16; 32],
    /// DMA du son : adresse courante, blocs restants.
    ai_addr: u32,
    ai_left: u32,
    pub ai_ctl: u16,
    /// Position de rééchantillonnage, dernier échantillon.
    frac: u32,
    prev: [i32; 2],
    stream_prev: [i32; 2],
    stream_frac: u32,
    pub log: Vec<String>,
    pub lle: super::dsp_lle::Lle,
}

/// Empreinte d'un programme.
pub fn crc(b: &[u8]) -> u32 {
    b.iter().fold(0u32, |c, &x| (c ^ x as u32).rotate_left(3))
}

impl Dsp {
    pub fn new() -> Dsp {
        Dsp {
            csr: 0x0804,
            ucode: Ucode::Rom { param: 0, addr: 0, len: 0, iram: 0, pc: 0 },
            out: VecDeque::new(),
            ready: false,
            last: 0,
            in_hi: 0,
            next: Vec::new(),
            switching: false,
            saved: None,
            ar: [0; 32],
            ai_addr: 0,
            ai_left: 0,
            ai_ctl: 0,
            frac: 0,
            prev: [0; 2],
            stream_prev: [0; 2],
            stream_frac: 0,
            log: Vec::new(),
            lle: super::dsp_lle::Lle::default(),
        }
    }
    fn rom() -> Ucode {
        Ucode::Rom { param: 0, addr: 0, len: 0, iram: 0, pc: 0 }
    }
}

impl Hw {
    /// Courrier du DSP ; `int` : interruption quand il devient visible.
    pub fn dsp_push(&mut self, v: u32, int: bool, delay: u64) {
        self.dsp.out.push_back(Mail { v, int, delay });
        if self.dsp.out.len() == 1 {
            self.dsp_show();
        }
    }
    fn dsp_show(&mut self) {
        let Some(m) = self.dsp.out.front() else { return };
        let d = m.delay;
        if d == 0 {
            self.dsp_mail();
        } else {
            self.after(Ev::DspMail, d);
        }
    }
    pub fn dsp_mail(&mut self) {
        if let Some(m) = self.dsp.out.front() {
            self.dsp.ready = true;
            if m.int {
                self.dsp.csr |= 0x80;
                self.dsp_irq();
            }
        }
    }
    pub fn dsp_irq(&mut self) {
        let c = self.dsp.csr;
        self.irq(INT_DSP, c & 0x18 == 0x18 || c & 0x60 == 0x60 || c & 0x180 == 0x180);
    }

    pub fn dsp_read(&mut self, o: usize) -> u16 {
        match o {
            0 => {
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    self.dsp.lle.cpu_mbox_hi()
                } else {
                    0
                }
            }
            2 => 0,
            4 => {
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    return self.dsp.lle.dsp_mbox_hi();
                }
                match self.dsp.out.front() {
                    Some(m) if self.dsp.ready => (m.v >> 16) as u16 | 0x8000,
                    _ => (self.dsp.last >> 16) as u16 & 0x7FFF,
                }
            }
            6 => {
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    return self.dsp.lle.dsp_mbox_lo();
                }
                if !self.dsp.ready {
                    return self.dsp.last as u16;
                }
                self.dsp.ready = false;
                let m = self.dsp.out.pop_front().unwrap();
                self.dsp.last = m.v;
                self.dsp_show();
                m.v as u16
            }
            0xA => self.dsp.csr,
            0x16 => 1,
            0x1A => 156,
            0x36 => self.dsp.ai_ctl,
            0x3A => self.dsp.ai_left as u16,
            _ => self.dsp.ar.get(o / 2).copied().unwrap_or(0),
        }
    }

    pub fn dsp_write(&mut self, o: usize, v: u16) {
        match o {
            0 => {
                self.dsp.in_hi = v;
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    self.dsp.lle.cpu_write_hi(v);
                }
            }
            2 => {
                let m = (self.dsp.in_hi as u32) << 16 | v as u32;
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    self.dsp.lle.cpu_write_lo(v);
                    self.dsp_slice();
                } else {
                    self.dsp_handle(m);
                }
            }
            0xA => {
                let old = self.dsp.csr;
                // Interruptions 3, 5 et 7 effacées par l'écriture d'un 1.
                let ints = old & 0xA8 & !v;
                self.dsp.csr = v & 0x0954 | ints | old & 0x200;
                if v & 1 != 0 {
                    self.dsp_reset();
                }
                if old & 0x800 != 0 && v & 0x800 == 0 {
                    // Programme d'initialisation lu de l'ARAM : simulé.
                    self.dsp.ucode = Ucode::Init;
                    self.dsp.out.clear();
                    self.dsp.ready = false;
                    self.dsp_push(0x8054_4348, false, 0);
                }
                if matches!(self.dsp.ucode, Ucode::Lle) {
                    self.dsp.lle.set_control(v);
                    self.dsp_slice();
                }
                self.dsp_irq();
            }
            0x30 | 0x32 => {
                self.dsp.ar[o / 2] = v;
            }
            0x36 => {
                let old = self.dsp.ai_ctl;
                self.dsp.ai_ctl = v;
                if old & 0x8000 == 0 && v & 0x8000 != 0 {
                    self.dsp.ai_addr = self.ai_start();
                    self.dsp.ai_left = v as u32 & 0x7FFF;
                    // Le premier bloc est pris tout de suite : l'interruption annonce la lecture des registres.
                    self.dsp.csr |= 8;
                    self.dsp_irq();
                    if self.when[Ev::Audio as usize] == NEVER {
                        let c = self.audio_period();
                        self.after(Ev::Audio, c);
                    }
                }
            }
            0x28 => self.dsp.ar[o / 2] = v,
            0x2A => {
                self.dsp.ar[o / 2] = v;
                self.aram_dma();
            }
            _ => {
                if let Some(r) = self.dsp.ar.get_mut(o / 2) {
                    *r = v;
                }
            }
        }
    }

    fn dsp_reset(&mut self) {
        self.dsp.ucode = Dsp::rom();
        self.dsp.out.clear();
        self.dsp.ready = false;
        self.dsp.next.clear();
        self.dsp.switching = false;
        self.dsp.saved = None;
        self.dsp_push(0x8071_FEED, false, 0);
    }

    fn aram_dma(&mut self) {
        let a = &self.dsp.ar;
        let w = |i: usize| (a[i] as u32) << 16 | a[i + 1] as u32;
        let (mm, ar, cnt) = (w(0x10) & 0x03FF_FFE0, w(0x12) & 0x03FF_FFE0, w(0x14));
        let n = (cnt & 0x03FF_FFE0) as usize;
        let to_ram = cnt >> 31 != 0;
        for i in (0..n).step_by(32) {
            let m = mm as usize + i;
            let r = ar as usize + i;
            if m + 32 > RAM_SIZE as usize {
                break;
            }
            if r + 32 <= ARAM_SIZE as usize {
                if to_ram {
                    let (x, y) = (&mut self.ram, &self.aram);
                    x[m..m + 32].copy_from_slice(&y[r..r + 32]);
                } else {
                    let (x, y) = (&self.ram, &mut self.aram);
                    y[r..r + 32].copy_from_slice(&x[m..m + 32]);
                }
            } else if to_ram {
                // Au-delà de l'ARAM interne : aucune extension.
                self.ram[m..m + 32].fill(0);
            }
        }
        let end = |v: u32| (v + n as u32) & 0x03FF_FFE0;
        let (m2, a2) = (end(mm), end(ar));
        self.dsp.ar[0x10] = (m2 >> 16) as u16;
        self.dsp.ar[0x11] = m2 as u16;
        self.dsp.ar[0x12] = (a2 >> 16) as u16;
        self.dsp.ar[0x13] = a2 as u16;
        self.dsp.ar[0x14] &= 0x8000;
        self.dsp.ar[0x15] = 0;
        self.dsp.csr |= 0x200;
        // 246 cycles pour 32 octets.
        self.after(Ev::Aram, 200 + (n as u64 / 32) * 246);
    }
    pub fn dsp_aram_done(&mut self) {
        self.dsp.csr = self.dsp.csr & !0x200 | 0x20;
        self.dsp_irq();
    }

    // --- Son ---

    fn ai_start(&self) -> u32 {
        ((self.dsp.ar[0x18] as u32) << 16 | self.dsp.ar[0x19] as u32) & 0x03FF_FFE0
    }
    fn audio_rate(&self) -> u64 {
        if self.ai[0] & 0x40 != 0 {
            32000
        } else {
            48000
        }
    }
    fn audio_period(&self) -> u64 {
        8 * CLOCK / self.audio_rate()
    }
    /// Un bloc de 32 octets (8 échantillons stéréo).
    pub fn dsp_audio(&mut self, w: u64) {
        let on = self.dsp.ai_ctl & 0x8000 != 0;
        let mut s = [[0i32; 2]; 8];
        if on {
            let a = self.dsp.ai_addr as usize;
            if a + 32 <= RAM_SIZE as usize {
                for (i, e) in s.iter_mut().enumerate() {
                    // Droite puis gauche.
                    let g = |k: usize| i16::from_be_bytes([self.ram[a + 4 * i + k], self.ram[a + 4 * i + k + 1]]) as i32;
                    *e = [g(2), g(0)];
                }
            }
            self.dsp.ai_addr = self.dsp.ai_addr.wrapping_add(32);
            self.dsp.ai_left = self.dsp.ai_left.wrapping_sub(1);
            if self.dsp.ai_left == 0 || self.dsp.ai_left > 0x7FFF {
                self.dsp.ai_addr = self.ai_start();
                self.dsp.ai_left = self.dsp.ai_ctl as u32 & 0x7FFF;
                self.dsp.csr |= 8;
                self.dsp_irq();
            }
        }
        let rate = self.audio_rate() as u32;
        let vol = [(self.ai[1] & 0xFF) as i32, (self.ai[1] >> 8 & 0xFF) as i32];
        let srate = if self.ai[0] & 2 != 0 { 48000 } else { 32000 };
        for e in s {
            self.dsp.frac += RATE;
            while self.dsp.frac >= rate {
                self.dsp.frac -= rate;
                // Interpolation linéaire entre l'échantillon précédent et celui-ci.
                let t = RATE - self.dsp.frac.min(RATE);
                let mut o = [0i32; 2];
                for (k, v) in o.iter_mut().enumerate() {
                    *v = ((self.dsp.prev[k] as i64 * (RATE - t) as i64 + e[k] as i64 * t as i64) / RATE as i64) as i32;
                }
                self.dsp.stream_frac += srate;
                if self.dsp.stream_frac >= RATE {
                    self.dsp.stream_frac -= RATE;
                    let x = self.stream.sample(&mut self.disc);
                    self.dsp.stream_prev = [x[0] as i32, x[1] as i32];
                }
                for k in 0..2 {
                    let v = o[k] + self.dsp.stream_prev[k] * vol[k] / 255;
                    self.out.push(v.clamp(-32768, 32767) as i16);
                }
            }
            self.dsp.prev = e;
        }
        let t = w + self.audio_period();
        self.at(Ev::Audio, t);
    }

    // --- Programmes simulés ---

    fn dsp_boot(&mut self, addr: u32, len: u32, iram: u32, pc: u32) {
        let a = addr as usize & 0x01FF_FFFF;
        let code = self.ram.get(a..a + len as usize).unwrap_or(&[]).to_vec();
        let c = crc(&code);
        if self.dsp.log.len() < 50 {
            self.dsp.log.push(format!("programme {c:08x} ({len} octets)"));
        }
        if let Ok(dir) = std::env::var("GC_DSP_DUMP") {
            let _ = std::fs::write(format!("{dir}/dsp_{c:08x}.bin"), &code);
        }
        let force = std::env::var("GC_DSP_LLE").is_ok();
        match c {
            _ if force => {
                self.dsp.lle.boot(&code, iram as u16, pc as u16);
                self.dsp.ucode = Ucode::Lle;
                self.after(Ev::Dsp, 1000);
            }
            0x65D6_CC6F => {
                self.dsp.ucode = Ucode::Card;
                self.dsp_push(DSP_INIT, true, 0);
            }
            _ if Ax::knows(c) => {
                self.dsp.ucode = Ucode::Ax(Box::new(Ax::new(c)));
                self.dsp_push(DSP_INIT, true, 0);
            }
            _ => {
                // Programme inconnu : exécuté tel quel, recompilé.
                self.dsp.lle.boot(&code, iram as u16, pc as u16);
                self.dsp.ucode = Ucode::Lle;
                self.after(Ev::Dsp, 1000);
            }
        }
    }

    fn dsp_handle(&mut self, m: u32) {
        if self.trace {
            eprintln!("courrier vers le DSP {m:08x}");
        }
        if self.dsp.switching {
            self.dsp.next.push(m);
            if self.dsp.next.len() == 10 {
                let n = std::mem::take(&mut self.dsp.next);
                self.dsp.switching = false;
                let old = std::mem::replace(&mut self.dsp.ucode, Dsp::rom());
                // Retour au programme suspendu, ou nouveau programme qui suspend celui-ci.
                let a = n[3] as usize & 0x01FF_FFFF;
                let c = crc(self.ram.get(a..a + (n[4] & 0xFFFF) as usize).unwrap_or(&[]));
                match self.dsp.saved.take() {
                    Some(Ucode::Ax(x)) if x.crc == c => {
                        self.dsp.ucode = Ucode::Ax(x);
                        self.dsp_push(DSP_RESUME, true, 0);
                    }
                    _ => {
                        self.dsp.saved = Some(old);
                        self.dsp_boot(n[3], n[4] & 0xFFFF, n[5] & 0xFFFF, n[6] & 0xFFFF);
                    }
                }
            }
            return;
        }
        match &mut self.dsp.ucode {
            Ucode::Rom { param, addr, len, iram, pc } => {
                if *param == 0 {
                    if m >> 16 == 0x80F3 {
                        *param = m;
                    } else {
                        self.dsp_push(0xFEEE_0000 | m & 0xFFFF, false, 0);
                    }
                    return;
                }
                match std::mem::take(param) {
                    0x80F3_A001 => *addr = m,
                    0x80F3_A002 => *len = m & 0xFFFF,
                    0x80F3_C002 => *iram = m & 0xFFFF,
                    0x80F3_D001 => {
                        *pc = m & 0xFFFF;
                        let (a, l, i, p) = (*addr, *len, *iram, *pc);
                        self.dsp_boot(a, l, i, p);
                    }
                    _ => {}
                }
            }
            Ucode::Init => {}
            Ucode::Card => {
                self.dsp_push(DSP_DONE, true, 0);
                self.dsp.ucode = Dsp::rom();
                self.dsp_push(0x8071_FEED, false, 0);
            }
            Ucode::Ax(_) => self.ax_mail(m),
            Ucode::Lle => {}
        }
    }

    fn ax_mail(&mut self, m: u32) {
        let Ucode::Ax(ax) = &mut self.dsp.ucode else { return };
        match ax.state {
            0 => {
                if m >> 16 == 0xBABE {
                    ax.size = m & 0xFFFF;
                    ax.state = 1;
                }
            }
            1 => {
                ax.state = 2;
                if std::env::var("GC_NOAX").is_err() {
                    ax.run(m, &mut self.ram, &self.aram);
                }
                // Durée minimale d'une liste (2500 cycles d'après les mesures publiées).
                self.dsp_push(DSP_YIELD, true, 60_000);
            }
            _ => match m & 0xFFFF {
                0 => {
                    ax.state = 0;
                    self.dsp_push(DSP_RESUME, true, 0);
                }
                1 => {
                    ax.state = 0;
                    self.dsp.switching = true;
                }
                2 => self.dsp_reset(),
                3 => ax.state = 0,
                _ => {}
            },
        }
    }

    /// Tranche d'exécution d'un programme recompilé.
    pub fn dsp_slice(&mut self) {
        if !matches!(self.dsp.ucode, Ucode::Lle) {
            return;
        }
        let mut lle = std::mem::take(&mut self.dsp.lle);
        // Le DSP va six fois moins vite que le processeur (81 MHz).
        lle.run(2000, &mut self.ram, &mut self.aram);
        let irq = lle.take_irq();
        self.dsp.lle = lle;
        if irq {
            self.dsp.csr |= 0x80;
            self.dsp_irq();
        }
        self.after(Ev::Dsp, 12_000);
    }
}
