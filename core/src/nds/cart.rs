//! Cartouche : lecture de la ROM (démarrage direct : commandes de données en clair) et sauvegarde SPI
//! (EEPROM 512 o, 8 Ko, 64 Ko, 128 Ko ; FLASH jusqu'à 1 Mo). Le type n'est pas dans l'en-tête : il est
//! déduit de la première écriture (longueur de l'adresse), ou de la taille du fichier de sauvegarde.

pub struct Cart {
    pub rom: Vec<u8>,
    pub chip_id: u32,
    pub cmd: [u8; 8],
    pub romctrl: u32,
    pub auxcnt: u16,
    pub auxdata: u8,
    pub transfer: Transfer,
    pub backup: Backup,
}

#[derive(Default)]
pub struct Transfer {
    kind: u8,
    addr: u32,
    pub len: u32,
    pub pos: u32,
}

impl Cart {
    pub fn new(rom: Vec<u8>) -> Cart {
        let mb = (rom.len().next_power_of_two() >> 20).max(1) as u32;
        let code = if mb >= 0x100 { 0x100 - (mb >> 8) } else { mb - 1 };
        Cart { rom, chip_id: 0xC2 | code << 8, cmd: [0; 8], romctrl: 0x0080_0000 & 0, auxcnt: 0, auxdata: 0, transfer: Transfer::default(), backup: Backup::new() }
    }
    /// Bloc demandé par ROMCTRL ; rend sa taille en octets.
    pub fn start(&mut self) -> u32 {
        let len = match self.romctrl >> 24 & 7 {
            0 => 0,
            7 => 4,
            n => 0x100 << n,
        };
        let addr = u32::from_be_bytes([self.cmd[1], self.cmd[2], self.cmd[3], self.cmd[4]]);
        self.transfer = Transfer { kind: self.cmd[0], addr, len, pos: 0 };
        len
    }
    pub fn word(&mut self) -> u32 {
        let t = &mut self.transfer;
        let at = match t.kind {
            0xB7 => {
                let a = t.addr & 0xFFFF_F000 | (t.addr.wrapping_add(t.pos)) & 0xFFF;
                // La zone sécurisée n'est pas lisible par cette commande.
                Some(if a < 0x8000 { 0x8000 + (a & 0x1FF) } else { a })
            }
            0x00 => Some(t.pos & 0xFFF),
            _ => None,
        };
        let v = match (at, t.kind) {
            (Some(a), _) => (0..4).fold(0, |v, i| v | (*self.rom.get(a as usize + i).unwrap_or(&0xFF) as u32) << (8 * i)),
            (None, 0xB8 | 0x90) => self.chip_id,
            _ => 0xFFFF_FFFF,
        };
        t.pos += 4;
        v
    }
    pub fn done(&self) -> bool {
        self.transfer.pos >= self.transfer.len
    }
}

pub struct Backup {
    pub data: Vec<u8>,
    /// Octets d'adresse (0 : type encore inconnu).
    addr_len: usize,
    flash: bool,
    selected: bool,
    buf: Vec<u8>,
    wel: bool,
    pub dirty: bool,
}

impl Backup {
    fn new() -> Backup {
        Backup { data: Vec::new(), addr_len: 0, flash: false, selected: false, buf: Vec::new(), wel: false, dirty: false }
    }
    pub fn load(&mut self, d: &[u8]) {
        let size = match d.len() {
            0 => return,
            1..=512 => 512,
            513..=0x2000 => 0x2000,
            0x2001..=0x1_0000 => 0x1_0000,
            n => n.next_power_of_two().min(0x80_0000),
        };
        self.data = vec![0xFF; size];
        let n = d.len().min(size);
        self.data[..n].copy_from_slice(&d[..n]);
        self.addr_len = match size {
            512 => 1,
            0x2000 | 0x1_0000 => 2,
            _ => 3,
        };
        self.flash = size > 0x2_0000;
    }
    fn set(&mut self, addr_len: usize, size: usize, flash: bool) {
        self.addr_len = addr_len;
        self.flash = flash;
        if self.data.len() < size {
            self.data.resize(size, 0xFF);
        }
    }
    /// Type déduit d'une écriture (commande et octets).
    fn guess(&mut self) {
        let n = self.buf.len() - 1;
        match (self.buf[0], n) {
            (0x0A, 17) => self.set(1, 512, false),
            (0x0A | 0xDB | 0xD8, _) => self.set(3, 0x8_0000, true),
            (_, 0..=17) => self.set(1, 512, false),
            (_, 34) => self.set(2, 0x2000, false),
            (_, 18..=130) => self.set(2, 0x1_0000, false),
            _ => self.set(3, 0x8_0000, true),
        }
    }
    pub fn transfer(&mut self, v: u8, hold: bool) -> u8 {
        if !self.selected {
            self.selected = true;
            self.buf.clear();
        }
        self.buf.push(v);
        let n = self.buf.len() - 1;
        let cmd = self.buf[0];
        let mut out = 0xFF;
        match cmd {
            0x05 if n > 0 => out = (self.wel as u8) << 1 | if self.addr_len == 1 { 0xF0 } else { 0 },
            0x06 => self.wel = true,
            0x04 => self.wel = false,
            0x9F if n > 0 && self.flash => out = *[0x20, 0x40, 0x13].get(n - 1).unwrap_or(&0),
            0x03 | 0x0B if self.addr_len != 0 => {
                let skip = self.addr_len + (cmd == 0x0B && self.flash) as usize;
                if n > skip {
                    let a = self.addr(cmd) + (n - skip - 1);
                    out = self.data[a % self.data.len()];
                }
            }
            0x02 | 0x0A if self.addr_len != 0 => {
                if n > self.addr_len {
                    self.write(cmd, n - self.addr_len - 1, v);
                }
            }
            _ => {}
        }
        if !hold {
            self.deselect();
        }
        out
    }
    fn addr(&self, cmd: u8) -> usize {
        let a = self.buf[1..=self.addr_len].iter().fold(0usize, |a, &b| a << 8 | b as usize);
        // EEPROM de 512 octets : bit 8 de l'adresse dans la commande.
        a | if self.addr_len == 1 && cmd & 8 != 0 { 0x100 } else { 0 }
    }
    fn write(&mut self, cmd: u8, i: usize, v: u8) {
        if !self.wel {
            return;
        }
        let page = match (self.addr_len, self.data.len()) {
            (1, _) => 16,
            (2, 0x2000) => 32,
            (2, _) => 128,
            _ => 256,
        };
        let a = self.addr(cmd);
        let a = (a & !(page - 1) | (a + i) & (page - 1)) % self.data.len();
        // FLASH : 02 ne fait que baisser des bits, 0A efface et écrit.
        self.data[a] = if self.flash && cmd == 2 { self.data[a] & v } else { v };
        self.dirty = true;
    }
    pub fn deselect(&mut self) {
        if !self.selected {
            return;
        }
        self.selected = false;
        let Some(&cmd) = self.buf.first() else { return };
        if matches!(cmd, 0x02 | 0x0A | 0xDB | 0xD8) {
            if self.addr_len == 0 && self.buf.len() > 1 {
                self.guess();
                let b = std::mem::take(&mut self.buf);
                self.buf = b.clone();
                if matches!(cmd, 0x02 | 0x0A) {
                    for (i, &v) in b.iter().enumerate().skip(1 + self.addr_len) {
                        self.write(cmd, i - 1 - self.addr_len, v);
                    }
                }
            }
            if matches!(cmd, 0xDB | 0xD8) && self.wel && self.buf.len() > self.addr_len && self.addr_len == 3 {
                let size = if cmd == 0xDB { 0x100 } else { 0x1_0000 };
                let a = self.addr(cmd) & !(size - 1);
                let n = self.data.len();
                for i in 0..size {
                    self.data[(a + i) % n] = 0xFF;
                }
                self.dirty = true;
            }
            self.wel = false;
        }
    }
}
