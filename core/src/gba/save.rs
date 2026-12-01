//! Sauvegardes de la cartouche (SRAM, Flash 64 et 128 Ko, EEPROM 4 et 64 Kbit) et horloge (GPIO).

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    None,
    Sram,
    Flash64,
    Flash128,
    /// Taille connue au premier transfert.
    Eeprom,
}

/// Type d'après la marque que les bibliothèques de Nintendo laissent dans le jeu.
pub fn detect(rom: &[u8]) -> (Kind, bool) {
    let has = |m: &[u8]| rom.windows(m.len()).step_by(4).any(|w| w == m);
    let kind = if has(b"EEPROM_V") {
        Kind::Eeprom
    } else if has(b"FLASH1M_V") {
        Kind::Flash128
    } else if has(b"FLASH512_V") || has(b"FLASH_V") {
        Kind::Flash64
    } else if has(b"SRAM_V") || has(b"SRAM_F_V") {
        Kind::Sram
    } else {
        Kind::None
    };
    (kind, has(b"SIIRTC_V"))
}

pub struct Save {
    pub kind: Kind,
    pub data: Vec<u8>,
    pub dirty: bool,
    // Flash.
    step: u8,
    cmd: u8,
    bank: usize,
    // EEPROM : bits reçus, réponse.
    bits: Vec<u8>,
    addr: usize,
    reply: u32,
    ready_at: u64,
}

impl Save {
    pub fn new(kind: Kind) -> Save {
        let n = match kind {
            Kind::None => 0,
            Kind::Sram => 0x8000,
            Kind::Flash64 => 0x1_0000,
            Kind::Flash128 => 0x2_0000,
            Kind::Eeprom => 0,
        };
        Save { kind, data: vec![0xFF; n], dirty: false, step: 0, cmd: 0, bank: 0, bits: Vec::new(), addr: 0, reply: 0, ready_at: 0 }
    }
    pub fn load(&mut self, d: &[u8]) {
        if self.kind == Kind::Eeprom {
            if d.len() == 512 || d.len() == 8192 {
                self.data = d.to_vec();
            }
            return;
        }
        let n = self.data.len().min(d.len());
        self.data[..n].copy_from_slice(&d[..n]);
    }

    // --- SRAM et Flash (0E000000, 8 bits) ---

    pub fn read(&self, a: u32) -> u8 {
        let a = a as usize & 0xFFFF;
        match self.kind {
            Kind::Sram => self.data[a & 0x7FFF],
            Kind::Flash64 | Kind::Flash128 => {
                if self.cmd == 0x90 && a < 2 {
                    // Constructeur et modèle : Panasonic 64 Ko, Sanyo 128 Ko.
                    let id = if self.kind == Kind::Flash64 { [0x32, 0x1B] } else { [0x62, 0x13] };
                    return id[a];
                }
                self.data[self.bank << 16 | a]
            }
            _ => 0xFF,
        }
    }
    pub fn write(&mut self, a: u32, v: u8) {
        let a = a as usize & 0xFFFF;
        match self.kind {
            Kind::Sram => {
                let p = &mut self.data[a & 0x7FFF];
                self.dirty |= *p != v;
                *p = v;
            }
            Kind::Flash64 | Kind::Flash128 => self.flash(a, v),
            _ => {}
        }
    }
    fn flash(&mut self, a: usize, v: u8) {
        // Octet à programmer, banque : attendus après leur commande.
        if self.cmd == 0xA0 {
            let p = &mut self.data[self.bank << 16 | a];
            *p &= v;
            self.dirty = true;
            self.cmd = 0;
            return;
        }
        if self.cmd == 0xB0 {
            if a == 0 && self.kind == Kind::Flash128 {
                self.bank = v as usize & 1;
            }
            self.cmd = 0;
            return;
        }
        match (self.step, a, v) {
            (0, 0x5555, 0xAA) => self.step = 1,
            (1, 0x2AAA, 0x55) => self.step = 2,
            (2, 0x5555, _) => {
                self.step = 0;
                match v {
                    0x90 => self.cmd = 0x90,
                    0xF0 => self.cmd = 0,
                    0x80 => self.cmd = 0x80,
                    0x10 if self.cmd == 0x80 => {
                        self.data.fill(0xFF);
                        self.dirty = true;
                        self.cmd = 0;
                    }
                    0xA0 => self.cmd = 0xA0,
                    0xB0 if self.kind == Kind::Flash128 => self.cmd = 0xB0,
                    _ => {}
                }
            }
            (2, _, 0x30) if self.cmd == 0x80 => {
                let s = self.bank << 16 | a & 0xF000;
                self.data[s..s + 0x1000].fill(0xFF);
                self.dirty = true;
                self.step = 0;
                self.cmd = 0;
            }
            (_, _, 0xF0) => {
                self.step = 0;
                self.cmd = 0;
            }
            _ => self.step = 0,
        }
    }

    // --- EEPROM (un bit par demi-mot, par DMA) ---

    /// Longueur d'un transfert vers l'EEPROM : donne sa taille (6 ou 14 bits d'adresse).
    pub fn eeprom_size(&mut self, count: u32) {
        if self.kind == Kind::Eeprom && self.data.is_empty() {
            match count {
                9 | 73 => self.data = vec![0xFF; 512],
                17 | 81 => self.data = vec![0xFF; 8192],
                _ => {}
            }
        }
    }
    pub fn eeprom_write(&mut self, v: u32, t: u64) {
        if t < self.ready_at {
            return;
        }
        self.bits.push(v as u8 & 1);
        let abits = if self.data.len() == 512 { 6 } else { 14 };
        if self.bits[0] == 0 {
            self.bits.clear();
            return;
        }
        if self.bits.len() < 2 + abits {
            return;
        }
        let word = |b: &[u8]| b.iter().fold(0u64, |v, &x| v << 1 | x as u64);
        let addr = word(&self.bits[2..2 + abits]) as usize & 0x3FF;
        if self.bits[1] == 1 {
            // Lecture : adresse et bit final.
            if self.bits.len() == 3 + abits {
                self.addr = addr;
                self.reply = 68;
                self.bits.clear();
            }
        } else if self.bits.len() == 2 + abits + 65 {
            let d = word(&self.bits[2 + abits..2 + abits + 64]);
            self.bits.clear();
            self.reply = 0;
            if self.data.is_empty() {
                self.data = vec![0xFF; 8192];
            }
            if addr * 8 < self.data.len() {
                self.data[addr * 8..addr * 8 + 8].copy_from_slice(&d.to_be_bytes());
                self.dirty = true;
            }
            // Écriture : environ 6,5 ms.
            self.ready_at = t + 108_368;
        }
    }
    pub fn eeprom_read(&mut self, t: u64) -> u32 {
        if self.reply == 0 {
            return (t >= self.ready_at) as u32;
        }
        self.reply -= 1;
        if self.reply >= 64 {
            return 0;
        }
        let d = self.data.get(self.addr * 8..self.addr * 8 + 8).map_or(u64::MAX, |b| u64::from_be_bytes(b.try_into().unwrap()));
        (d >> self.reply) as u32 & 1
    }
}

/// Horloge S-3511A sur les broches de la cartouche (080000C4 à C8).
pub struct Rtc {
    pub present: bool,
    data: u16,
    dir: u16,
    pub readable: bool,
    /// Secondes depuis 2000 au départ, et depuis le départ.
    base: u64,
    pub elapsed: u64,
    status: u8,
    bits: u32,
    nbits: u32,
    cmd: Option<u8>,
    out: Vec<u8>,
    pos: usize,
    sio: u16,
}

impl Rtc {
    pub fn new(present: bool) -> Rtc {
        // GBA_CLOCK : secondes depuis 1970, pour des essais reproductibles.
        let unix = std::env::var("GBA_CLOCK").ok().and_then(|s| s.parse().ok()).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
        Self::at(present, unix)
    }
    /// Horloge partant de `unix` (secondes depuis 1970).
    pub fn at(present: bool, unix: u64) -> Rtc {
        Rtc { present, data: 0, dir: 0, readable: false, base: unix.saturating_sub(946_684_800), elapsed: 0, status: 0x40, bits: 0, nbits: 0, cmd: None, out: Vec::new(), pos: 0, sio: 0 }
    }
    fn now(&self) -> [u8; 7] {
        let s = self.base + self.elapsed;
        let (mut days, rest) = (s / 86400, s % 86400);
        let week = (days + 6) % 7;
        let mut year = 2000;
        let leap = |y: u64| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
        while days >= 365 + leap(year) as u64 {
            days -= 365 + leap(year) as u64;
            year += 1;
        }
        let mut month = 0;
        let len = |m: usize| [31, 28 + leap(year) as u64, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m];
        while days >= len(month) {
            days -= len(month);
            month += 1;
        }
        let bcd = |v: u64| (v / 10 * 16 + v % 10) as u8;
        let hour = rest / 3600;
        let h = if self.status & 0x40 != 0 { bcd(hour) } else { bcd(hour % 12) };
        let h = h | if hour >= 12 { 0x80 } else { 0 };
        [bcd(year % 100), bcd(month as u64 + 1), bcd(days + 1), week as u8, h, bcd(rest / 60 % 60), bcd(rest % 60)]
    }
    /// Relevé d'une broche ; rend Vrai si l'accès en lecture a changé.
    pub fn write(&mut self, a: u32, v: u16) -> bool {
        match a {
            0xC4 => {
                let old = self.data;
                self.data = v & 15 & self.dir | old & !self.dir;
                self.pins(old, self.data);
            }
            0xC6 => self.dir = v & 15,
            0xC8 => {
                let r = v & 1 != 0;
                let change = r != self.readable;
                self.readable = r;
                return change;
            }
            _ => {}
        }
        false
    }
    pub fn read(&self, a: u32) -> u16 {
        match a {
            0xC4 => self.data & self.dir & 7 | (if self.dir & 2 != 0 { self.data & 2 } else { self.sio << 1 }) | self.data & !self.dir & 5,
            0xC6 => self.dir,
            _ => self.readable as u16,
        }
    }
    /// SCK = bit 0, SIO = bit 1, CS = bit 2.
    fn pins(&mut self, old: u16, new: u16) {
        if new & 4 == 0 {
            self.cmd = None;
            self.nbits = 0;
            self.out.clear();
            return;
        }
        if old & 4 == 0 {
            self.bits = 0;
            self.nbits = 0;
            self.cmd = None;
            return;
        }
        // Donnée prise au front montant de SCK.
        if old & 1 != 0 || new & 1 == 0 {
            return;
        }
        match self.cmd {
            None => {
                self.bits = self.bits << 1 | (new >> 1 & 1) as u32;
                self.nbits += 1;
                if self.nbits == 8 {
                    let mut c = self.bits as u8;
                    if c >> 4 != 6 {
                        c = c.reverse_bits();
                    }
                    self.nbits = 0;
                    self.bits = 0;
                    self.pos = 0;
                    self.out.clear();
                    if c >> 4 != 6 {
                        return;
                    }
                    self.cmd = Some(c);
                    let now = self.now();
                    match c >> 1 & 7 {
                        0 => self.status = 0,
                        1 if c & 1 != 0 => self.out = vec![self.status],
                        2 if c & 1 != 0 => self.out = now.to_vec(),
                        3 if c & 1 != 0 => self.out = now[4..].to_vec(),
                        _ => {}
                    }
                }
            }
            Some(c) if c & 1 != 0 => {
                // Lecture, bit de poids faible d'abord.
                let b = self.out.get(self.pos >> 3).copied().unwrap_or(0);
                self.sio = (b >> (self.pos & 7) & 1) as u16;
                self.pos += 1;
            }
            Some(c) => {
                self.bits |= ((new >> 1 & 1) as u32) << self.nbits;
                self.nbits += 1;
                if self.nbits == 8 {
                    if c >> 1 & 7 == 1 {
                        self.status = self.bits as u8 & 0x6A;
                    }
                    // Mise à l'heure par le jeu : l'horloge de l'appareil reste la référence.
                    self.nbits = 0;
                    self.bits = 0;
                }
            }
        }
    }
}
