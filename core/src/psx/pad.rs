//! Port série des manettes (SIO0) : DualShock dans le port 1, cartes mémoire dans les deux ports.

const NEVER: u64 = u64::MAX;
pub const CARD: usize = 128 * 1024;

#[derive(Clone, Copy, PartialEq)]
enum Dev {
    None,
    Pad,
    Card,
}

pub struct Card {
    pub data: Vec<u8>,
    pub changed: bool,
    flag: u8,
    buf: Vec<u8>,
    cmd: u8,
    sector: usize,
}

impl Card {
    fn new() -> Card {
        Card { data: blank_card(), changed: false, flag: 8, buf: Vec::new(), cmd: 0, sector: 0 }
    }

    /// Octet `n` de l'échange (0 : commande) ; rend la réponse et si la carte répond encore.
    fn byte(&mut self, n: usize, v: u8) -> (u8, bool) {
        if n == 0 {
            self.cmd = v;
            self.buf.clear();
            let f = self.flag;
            return (f, matches!(v, 0x52 | 0x57 | 0x53));
        }
        let sec = self.sector & 0x3FF;
        match (self.cmd, n) {
            (_, 1) => (0x5A, true),
            (_, 2) => (0x5D, true),
            (0x53, 3) => (0x5C, true),
            (0x53, 4) => (0x5D, true),
            (0x53, 5) => (4, true),
            (0x53, 6) => (0, true),
            (0x53, 7) => (0, true),
            (0x53, 8) => (0x80, false),
            (_, 3) => {
                self.sector = (v as usize) << 8;
                (0, true)
            }
            (_, 4) => {
                let msb = (self.sector >> 8) as u8;
                self.sector |= v as usize;
                (msb, true)
            }
            (0x52, 5) => (0x5C, true),
            (0x52, 6) => (0x5D, true),
            (0x52, 7) => (if self.sector < 0x400 { (self.sector >> 8) as u8 } else { 0xFF }, true),
            (0x52, 8) => (if self.sector < 0x400 { self.sector as u8 } else { 0xFF }, self.sector < 0x400),
            (0x52, 9..=136) => (self.data[sec * 128 + n - 9], true),
            (0x52, 137) => (self.data[sec * 128..sec * 128 + 128].iter().fold((sec >> 8) as u8 ^ sec as u8, |a, b| a ^ b), true),
            (0x52, 138) => (0x47, false),
            (0x57, 5..=132) => {
                self.buf.push(v);
                (self.buf.len().checked_sub(2).map(|i| self.buf[i]).unwrap_or(self.sector as u8), true)
            }
            (0x57, 133) => {
                let last = *self.buf.last().unwrap_or(&0);
                self.buf.push(v);
                (last, true)
            }
            (0x57, 134) => (0x5C, true),
            (0x57, 135) => (0x5D, true),
            (0x57, 136) => {
                let chk = self.buf[..128].iter().fold((self.sector >> 8) as u8 ^ self.sector as u8, |a, b| a ^ b);
                self.flag &= !8;
                if self.sector >= 0x400 {
                    (0xFF, false)
                } else if chk != self.buf[128] {
                    (0x4E, false)
                } else {
                    self.data[sec * 128..sec * 128 + 128].copy_from_slice(&self.buf[..128]);
                    self.changed = true;
                    (0x47, false)
                }
            }
            _ => (0xFF, false),
        }
    }
}

/// Carte vierge formatée (comme le fait le BIOS).
fn blank_card() -> Vec<u8> {
    let mut d = vec![0u8; CARD];
    let sum = |d: &mut [u8], s: usize| {
        let c = d[s * 128..s * 128 + 127].iter().fold(0, |a, b| a ^ b);
        d[s * 128 + 127] = c;
    };
    d[0] = b'M';
    d[1] = b'C';
    sum(&mut d, 0);
    for s in 1..16 {
        d[s * 128] = 0xA0;
        d[s * 128 + 8] = 0xFF;
        d[s * 128 + 9] = 0xFF;
        sum(&mut d, s);
    }
    for s in 16..36 {
        d[s * 128..s * 128 + 4].fill(0xFF);
        d[s * 128 + 8] = 0xFF;
        d[s * 128 + 9] = 0xFF;
        sum(&mut d, s);
    }
    d
}

pub struct Sio {
    /// Boutons du port 1 (ordre de la console, 1 : enfoncé) ; bits 16-23 et 24-31 : stick gauche x, y
    /// (signés, 0 : centre).
    pub buttons: u32,
    pub cards: [Card; 2],
    mode: u16,
    ctrl: u16,
    baud: u16,
    rx: Option<u8>,
    stat_irq: bool,
    t_rx: u64,
    t_ack: u64,
    t_ack_end: u64,
    pending: (u8, bool),
    dev: Dev,
    n: usize,
    pub irq: bool,
    // Manette.
    analog: bool,
    config: bool,
    cmd: u8,
    reply: [u8; 8],
    rumble: [u8; 6],
}

impl Sio {
    pub fn new() -> Sio {
        Sio {
            buttons: 0,
            cards: [Card::new(), Card::new()],
            mode: 0,
            ctrl: 0,
            baud: 0,
            rx: None,
            stat_irq: false,
            t_rx: NEVER,
            t_ack: NEVER,
            t_ack_end: 0,
            pending: (0xFF, false),
            dev: Dev::None,
            n: 0,
            irq: false,
            analog: false,
            config: false,
            cmd: 0,
            reply: [0; 8],
            rumble: [0xFF; 6],
        }
    }

    pub fn next_event(&self) -> u64 {
        self.t_rx.min(self.t_ack)
    }

    pub fn run(&mut self, now: u64) {
        if now >= self.t_rx {
            self.t_rx = NEVER;
            self.rx = Some(self.pending.0);
            if self.pending.1 {
                // La carte et la manette confirment peu après la fin de l'octet.
                self.t_ack = now + 170;
            }
        }
        if now >= self.t_ack {
            self.t_ack = NEVER;
            self.t_ack_end = now + 100;
            if self.ctrl & 0x1000 != 0 {
                self.stat_irq = true;
                self.irq = true;
            }
        }
    }

    pub fn read(&mut self, off: u32, now: u64) -> u32 {
        match off & 0xE {
            0 => self.rx.take().unwrap_or(0xFF) as u32,
            4 => {
                let mut s = 1;
                if self.rx.is_some() {
                    s |= 2;
                }
                if self.t_rx == NEVER {
                    s |= 4;
                }
                if now < self.t_ack_end {
                    s |= 1 << 7;
                }
                if self.stat_irq {
                    s |= 1 << 9;
                }
                s
            }
            8 => self.mode as u32,
            10 => self.ctrl as u32,
            14 => self.baud as u32,
            _ => 0,
        }
    }

    pub fn write(&mut self, off: u32, v: u32, now: u64) {
        match off & 0xE {
            0 => {
                if self.ctrl & 2 == 0 {
                    return;
                }
                let port = (self.ctrl >> 13 & 1) as usize;
                let (r, ack) = self.exchange(port, v as u8);
                self.pending = (r, ack);
                let factor = [1, 1, 16, 64][(self.mode & 3) as usize];
                self.t_rx = now + (self.baud.max(16) as u64 * factor * 8).clamp(200, 20_000);
            }
            8 => self.mode = v as u16 & 0x3F,
            10 => {
                let v = v as u16;
                if v & 0x40 != 0 {
                    self.mode = 0;
                    self.ctrl = 0;
                    self.baud = 0;
                    self.rx = None;
                    self.t_rx = NEVER;
                    self.t_ack = NEVER;
                    self.stat_irq = false;
                    self.dev = Dev::None;
                    self.n = 0;
                    return;
                }
                if v & 0x10 != 0 {
                    self.stat_irq = false;
                }
                let changed = (self.ctrl ^ v) & 0x2002 != 0;
                self.ctrl = v & !0x50;
                if v & 2 == 0 || changed {
                    self.dev = Dev::None;
                    self.n = 0;
                    if v & 2 == 0 {
                        self.t_ack = NEVER;
                    }
                }
            }
            14 => self.baud = v as u16,
            _ => {}
        }
    }

    fn exchange(&mut self, port: usize, v: u8) -> (u8, bool) {
        if self.n == 0 {
            self.n = 1;
            self.dev = match v {
                0x01 if port == 0 => Dev::Pad,
                0x81 => Dev::Card,
                _ => Dev::None,
            };
            return (0xFF, self.dev != Dev::None);
        }
        let n = self.n - 1;
        self.n += 1;
        let r = match self.dev {
            Dev::None => (0xFF, false),
            Dev::Card => self.cards[port].byte(n, v),
            Dev::Pad => self.pad(n, v),
        };
        if !r.1 {
            self.dev = Dev::None;
        }
        r
    }

    fn sticks(&self) -> [u8; 2] {
        let f = |s: u32| (((self.buttons >> s) as u8 as i8) as i32 + 0x80).clamp(0, 255) as u8;
        [f(16), f(24)]
    }

    fn pad(&mut self, n: usize, v: u8) -> (u8, bool) {
        let long = self.analog || self.config;
        let len = if long { 8 } else { 4 };
        match n {
            0 => {
                self.cmd = v;
                let id = if self.config {
                    0xF3
                } else if self.analog {
                    0x73
                } else {
                    0x41
                };
                let ok = matches!(v, 0x42 | 0x43) || (self.config && (0x40..=0x4F).contains(&v));
                let mut b = self.buttons;
                let st = self.sticks();
                if !long {
                    // Manette numérique : le stick vaut la croix ; pas de L3 ni R3.
                    b &= !6;
                    let x = st[0] as i32 - 128;
                    let y = st[1] as i32 - 128;
                    for (c, bit) in [(x > 50, 5), (x < -50, 7), (y > 50, 6), (y < -50, 4)] {
                        if c {
                            b |= 1 << bit;
                        }
                    }
                }
                self.reply = [0; 8];
                if matches!(v, 0x42) || (v == 0x43 && !self.config) {
                    self.reply = [!(b as u8), !((b >> 8) as u8), 0x80, 0x80, st[0], st[1], 0, 0];
                } else {
                    match v {
                        0x45 => self.reply = [1, 2, self.analog as u8, 2, 1, 0, 0, 0],
                        0x4D => self.reply[..6].copy_from_slice(&self.rumble),
                        _ => {}
                    }
                }
                (id, ok)
            }
            1 => (0x5A, true),
            _ => {
                let i = n - 2;
                let r = self.reply.get(i).copied().unwrap_or(0);
                if self.config || self.cmd == 0x43 {
                    match (self.cmd, i) {
                        (0x43, 0) => self.reply[7] = v,
                        (0x44, 0) if v < 2 => self.reply[7] = v + 1,
                        (0x46, 0) => {
                            if v == 0 {
                                self.reply[2..6].copy_from_slice(&[1, 2, 0, 0x0A]);
                            } else if v == 1 {
                                self.reply[2..6].copy_from_slice(&[1, 1, 1, 0x14]);
                            }
                        }
                        (0x47, 0) if v == 0 => self.reply[2..6].copy_from_slice(&[2, 0, 1, 0]),
                        (0x4C, 0) => {
                            self.reply[3] = match v {
                                0 => 4,
                                1 => 7,
                                _ => 0,
                            }
                        }
                        (0x4D, 0..=5) => self.rumble[i] = v,
                        _ => {}
                    }
                }
                let more = n + 1 < len;
                if !more {
                    match self.cmd {
                        0x43 => self.config = self.reply[7] == 1,
                        0x44 if self.config && self.reply[7] > 0 => self.analog = self.reply[7] == 2,
                        _ => {}
                    }
                }
                (r, more)
            }
        }
    }
}
