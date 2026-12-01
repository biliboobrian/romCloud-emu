//! Bus EXI : cartes mémoire (fente A), horloge, SRAM et port série de l'IPL.
use super::hw::*;

pub const CARD_SIZE: usize = 2 << 20;

#[derive(Default)]
struct Chan {
    csr: u32,
    mar: u32,
    len: u32,
    cr: u32,
    data: u32,
}

/// Carte mémoire de 251 blocs (16 Mbit).
pub struct Card {
    pub data: Vec<u8>,
    cmd: u8,
    n: u32,
    addr: u32,
    status: u8,
    int_on: bool,
    page: Vec<u8>,
    pub dirty: bool,
    irq: bool,
}

pub struct Exi {
    ch: [Chan; 3],
    pub card: Card,
    /// Commande en cours de l'IPL (horloge, SRAM, série) : mot reçu et nombre d'octets.
    ipl_cmd: u32,
    ipl_n: u32,
    pub sram: [u8; 64],
    /// Secondes depuis 2000 au démarrage.
    pub rtc: u32,
    font: Vec<u8>,
}

fn sums(b: &[u8]) -> (u16, u16) {
    let (mut x, mut y) = (0u16, 0u16);
    for w in b.chunks(2) {
        let v = u16::from_be_bytes([w[0], w[1]]);
        x = x.wrapping_add(v);
        y = y.wrapping_add(!v);
    }
    (if x == 0xFFFF { 0 } else { x }, if y == 0xFFFF { 0 } else { y })
}

/// Carte vierge formatée (en-tête, répertoires, table des blocs).
pub fn blank_card() -> Vec<u8> {
    let mut d = vec![0xFFu8; CARD_SIZE];
    let time = 0x0000_1234_5678_9ABCu64;
    // Numéro de série déduit de l'identifiant de la carte (nul dans la SRAM) et de la date.
    let mut r = time;
    for b in d.iter_mut().take(12) {
        r = r.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039) >> 16;
        *b = r as u8;
        r = (r.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039) >> 16) & 0x7FFF;
    }
    d[12..20].copy_from_slice(&time.to_be_bytes());
    d[0x14..0x22].fill(0);
    put16(&mut d, 0x22, (CARD_SIZE >> 17) as u16);
    put16(&mut d, 0x24, 0);
    let (a, b) = sums(&d[..0x1FC]);
    put16(&mut d, 0x1FC, a);
    put16(&mut d, 0x1FE, b);
    for k in 0..2 {
        let o = 0x2000 * (1 + k);
        put16(&mut d, o + 0x1FFA, k as u16);
        let (a, b) = sums(&d[o..o + 0x1FFC]);
        put16(&mut d, o + 0x1FFC, a);
        put16(&mut d, o + 0x1FFE, b);
        let o = 0x2000 * (3 + k);
        d[o..o + 0x2000].fill(0);
        put16(&mut d, o + 4, k as u16);
        put16(&mut d, o + 6, (CARD_SIZE / 0x2000 - 5) as u16);
        put16(&mut d, o + 8, 4);
        let (a, b) = sums(&d[o + 4..o + 0x2000]);
        put16(&mut d, o, a);
        put16(&mut d, o + 2, b);
    }
    d
}

impl Card {
    fn select(&mut self, on: bool) {
        if !on && self.n > 0 {
            let a = self.addr as usize & (CARD_SIZE - 1);
            match self.cmd {
                0xF1 => self.data[a & !0x1FFF..(a & !0x1FFF) + 0x2000].fill(0xFF),
                0xF4 => self.data.fill(0xFF),
                0xF2 => {
                    for (i, &b) in self.page.iter().enumerate() {
                        self.data[a & !127 | (a + i) & 127] = b;
                    }
                }
                _ => {}
            }
            if matches!(self.cmd, 0xF1 | 0xF2 | 0xF4) {
                self.dirty = true;
                self.irq = self.int_on;
            }
        }
        self.n = 0;
        self.cmd = 0;
        self.page.clear();
    }
    /// Octet échangé : `w` reçu de la console ; rend celui de la carte.
    fn byte(&mut self, w: u8) -> u8 {
        let n = self.n;
        self.n += 1;
        if n == 0 {
            self.cmd = w;
            if w == 0x89 {
                self.status &= !0x18;
            }
            return 0xFF;
        }
        match self.cmd {
            0 => {
                if n == 5 {
                    (CARD_SIZE >> 17) as u8
                } else {
                    0
                }
            }
            0x85 => [0xFF, 0xFF, 0xC2, 0x21][n.min(3) as usize],
            0x83 => self.status,
            0x81 => {
                if n == 1 {
                    self.int_on = w & 1 != 0;
                }
                0xFF
            }
            0x52 | 0xF1 | 0xF2 => {
                match n {
                    1 => self.addr = (w as u32 & 0x7F) << 17,
                    2 => self.addr |= (w as u32) << 9,
                    3 if self.cmd != 0xF1 => self.addr |= (w as u32 & 3) << 7,
                    4 if self.cmd != 0xF1 => self.addr |= w as u32 & 0x7F,
                    _ => {}
                }
                if n > 4 && self.cmd == 0xF2 {
                    self.page.push(w);
                }
                // Quatre octets d'attente après l'adresse en lecture.
                if n >= 9 && self.cmd == 0x52 {
                    let a = self.addr as usize;
                    let o = a & !511 | (a + (n - 9) as usize) & 511;
                    return self.data[o & (CARD_SIZE - 1)];
                }
                0xFF
            }
            _ => 0xFF,
        }
    }
}

impl Exi {
    pub fn new(pal: bool) -> Exi {
        let mut sram = [0u8; 64];
        // Langue anglaise, stéréo, mode vidéo de la région, réglages déjà faits.
        sram[0x13] = 0x2C | pal as u8;
        // Somme de l'identifiant (nul) des cartes.
        sram[0x3A] = 0xFF;
        sram[0x3B] = 0xFF;
        let (a, b) = sums(&sram[0xC..0x14]);
        put16(&mut sram, 0, a);
        put16(&mut sram, 2, b);
        // 1er décembre 2025 par défaut, pour des essais reproductibles ; l'application donne l'heure.
        let rtc = std::env::var("EMU_CLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(817_862_400);
        let card = Card { data: blank_card(), cmd: 0, n: 0, addr: 0, status: 0x41, int_on: false, page: Vec::new(), dirty: false, irq: false };
        Exi { ch: Default::default(), card, ipl_cmd: 0, ipl_n: 0, sram, rtc, font: Vec::new() }
    }
}

impl Hw {
    fn exi_irq(&mut self) {
        let on = self.exi.ch.iter().any(|c| c.csr & 3 == 3 || c.csr & 12 == 12 || c.csr & 0xC00 == 0xC00);
        self.irq(INT_EXI, on);
    }
    fn exi_byte(&mut self, c: usize, w: u8) -> u8 {
        match (c, self.exi.ch[c].csr >> 7 & 7) {
            (0, 1) => self.exi.card.byte(w),
            (0, 2) => self.ipl_byte(w),
            _ => 0xFF,
        }
    }
    fn ipl_byte(&mut self, w: u8) -> u8 {
        let n = self.exi.ipl_n;
        self.exi.ipl_n += 1;
        if n < 4 {
            self.exi.ipl_cmd = self.exi.ipl_cmd << 8 | w as u32;
            return 0xFF;
        }
        let cmd = self.exi.ipl_cmd;
        let write = cmd >> 31 != 0;
        let i = n - 4;
        // Adresse en octets × 64 dans les bits 6 et suivants.
        match cmd & 0x7FFF_FF00 {
            0x2000_0000 => {
                let t = self.exi.rtc.wrapping_add((self.now() / CLOCK) as u32);
                t.to_be_bytes()[(i & 3) as usize]
            }
            0x2000_0100..=0x2000_1000 => {
                let o = ((cmd & 0x7FFF_FFFF) - 0x2000_0100) >> 6;
                let o = (o + i) as usize & 63;
                if write {
                    self.exi.sram[o] = w;
                    0xFF
                } else {
                    self.exi.sram[o]
                }
            }
            0x2001_0000 => {
                if write {
                    if w == 13 || w == 10 {
                        if !self.uart.is_empty() && std::env::var("GC_UART").is_ok() {
                            eprintln!("UART {}", String::from_utf8_lossy(&self.uart));
                        }
                        self.uart.clear();
                    } else {
                        self.uart.push(w);
                    }
                }
                0
            }
            // ROM de l'IPL absente : seule une police de remplacement y est visible.
            _ => {
                let a = (cmd >> 6 & 0x1FF_FFFF) + i;
                if self.exi.font.is_empty() {
                    self.exi.font = super::font::rom();
                }
                self.exi.font.get(a.wrapping_sub(super::font::ADDR) as usize).copied().unwrap_or(0)
            }
        }
    }
    pub fn exi_read(&mut self, o: u32) -> u32 {
        let (c, r) = ((o / 0x14) as usize, o % 0x14 / 4);
        if c > 2 {
            return 0;
        }
        let ch = &self.exi.ch[c];
        match r {
            // Carte présente dans la fente A.
            0 => ch.csr | if c == 0 { 0x1000 } else { 0 },
            1 => ch.mar,
            2 => ch.len,
            3 => ch.cr,
            _ => ch.data,
        }
    }
    pub fn exi_write(&mut self, o: u32, v: u32) {
        let (c, r) = ((o / 0x14) as usize, o % 0x14 / 4);
        if c > 2 {
            return;
        }
        match r {
            0 => {
                let old = self.exi.ch[c].csr;
                let ints = old & 0x80A & !v;
                self.exi.ch[c].csr = v & 0x27F5 | ints;
                let (a, b) = (old >> 7 & 7, v >> 7 & 7);
                if a != b && c == 0 {
                    if a == 1 || b == 1 {
                        self.exi.card.select(b == 1);
                        if std::mem::take(&mut self.exi.card.irq) {
                            self.exi.ch[0].csr |= 2;
                        }
                    }
                    if b == 2 {
                        self.exi.ipl_n = 0;
                        self.exi.ipl_cmd = 0;
                    }
                }
                self.exi_irq();
            }
            1 => self.exi.ch[c].mar = v & 0x03FF_FFE0,
            2 => self.exi.ch[c].len = v & 0x03FF_FFE0,
            3 => {
                self.exi.ch[c].cr = v & 0x3F;
                if v & 1 != 0 {
                    self.exi_start(c);
                }
            }
            _ => self.exi.ch[c].data = v,
        }
    }
    fn exi_start(&mut self, c: usize) {
        let cr = self.exi.ch[c].cr;
        let rw = cr >> 2 & 3;
        let n;
        if cr & 2 != 0 {
            let (a, len) = (self.exi.ch[c].mar, self.exi.ch[c].len);
            n = len;
            for i in 0..len {
                let p = (a + i) as usize;
                if p >= RAM_SIZE as usize {
                    break;
                }
                if rw == 0 {
                    let b = self.exi_byte(c, 0xFF);
                    self.ram[p] = b;
                } else {
                    let w = self.ram[p];
                    self.exi_byte(c, w);
                }
            }
        } else {
            n = (cr >> 4 & 3) + 1;
            let mut out = 0u32;
            let d = self.exi.ch[c].data;
            for i in 0..n {
                let w = if rw == 0 { 0xFF } else { (d >> (24 - 8 * i)) as u8 };
                let b = self.exi_byte(c, w);
                out |= (b as u32) << (24 - 8 * i);
            }
            if rw != 1 {
                self.exi.ch[c].data = out;
            }
        }
        self.after([Ev::Exi0, Ev::Exi1, Ev::Exi2][c], 200 + n as u64 * 120);
    }
    pub fn exi_complete(&mut self, c: usize) {
        self.exi.ch[c].cr &= !1;
        self.exi.ch[c].csr |= 8;
        self.exi_irq();
    }
}
