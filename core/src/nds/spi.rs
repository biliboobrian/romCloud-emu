//! Bus SPI de l'ARM7 (alimentation, micrologiciel, écran tactile) et horloge. Le micrologiciel est
//! fabriqué ici : seuls les réglages de l'utilisateur servent au démarrage direct.

pub struct Spi {
    pub cnt: u16,
    pub data: u8,
    pub firmware: Vec<u8>,
    fw: Vec<u8>,
    fw_wel: bool,
    power: [u8; 8],
    power_index: Option<u8>,
    /// Stylet : position (écran du bas), ou levé.
    pub touch: Option<(u8, u8)>,
    conv: u16,
    tsc_pos: u32,
    pub off: bool,
}

pub fn crc16(data: &[u8], init: u16) -> u16 {
    data.iter().fold(init, |c, &b| (0..8).fold(c ^ b as u16, |c, _| if c & 1 != 0 { c >> 1 ^ 0xA001 } else { c >> 1 }))
}

/// Micrologiciel de 256 Ko : en-tête minimal et réglages (langue : 0 japonais, 1 anglais, 2 français…).
fn default_firmware(language: u8) -> Vec<u8> {
    let mut f = vec![0xFFu8; 0x4_0000];
    f[..0x200].fill(0);
    f[8..12].copy_from_slice(b"MACP");
    f[0x1D] = 0xFF;
    f[0x20..0x22].copy_from_slice(&0x7FC0u16.to_le_bytes());
    // Réglages du sans-fil : adresse fabriquée (plage locale), canaux 1 à 13.
    f[0x2C..0x2E].copy_from_slice(&0x138u16.to_le_bytes());
    f[0x36..0x3C].copy_from_slice(&[0x02, 0x09, 0xBF, 0x10, 0x20, 0x30]);
    f[0x3C..0x3E].copy_from_slice(&0x3FFEu16.to_le_bytes());
    f[0x3E..0x40].copy_from_slice(&0xFFFFu16.to_le_bytes());
    let c = crc16(&f[0x2C..0x2C + 0x138], 0);
    f[0x2A..0x2C].copy_from_slice(&c.to_le_bytes());
    let mut u = [0u8; 0x100];
    u[0] = 5;
    u[2] = 3;
    u[3] = 1;
    u[4] = 1;
    let name: Vec<u8> = "RomCloud".encode_utf16().flat_map(u16::to_le_bytes).collect();
    u[6..6 + name.len()].copy_from_slice(&name);
    u[0x1A] = 8;
    // Étalonnage : valeur de l'ADC = pixel × 16.
    u[0x5E..0x60].copy_from_slice(&(255u16 << 4).to_le_bytes());
    u[0x60..0x62].copy_from_slice(&(191u16 << 4).to_le_bytes());
    u[0x62] = 255;
    u[0x63] = 191;
    u[0x64..0x66].copy_from_slice(&(0xFC30u16 | language as u16 & 7).to_le_bytes());
    u[0x74..].fill(0xFF);
    let c = crc16(&u[..0x70], 0xFFFF);
    u[0x72..0x74].copy_from_slice(&c.to_le_bytes());
    f[0x3_FE00..0x3_FF00].copy_from_slice(&u);
    f[0x3_FF00..].copy_from_slice(&u);
    f
}

impl Spi {
    pub fn new() -> Spi {
        let language = std::env::var("NDS_LANG").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        Spi {
            cnt: 0,
            data: 0,
            firmware: default_firmware(language),
            fw: Vec::new(),
            fw_wel: false,
            power: [0x0D, 0, 0, 0, 0x40, 0, 0, 0],
            power_index: None,
            touch: None,
            conv: 0,
            tsc_pos: 0,
            off: false,
        }
    }
    pub fn write_cnt(&mut self, v: u16) {
        // Désactivé : le périphérique choisi est relâché.
        if self.cnt & 0x8000 != 0 && v & 0x8000 == 0 {
            self.release();
        }
        self.cnt = v & 0xCF03;
    }
    fn release(&mut self) {
        self.fw.clear();
        self.power_index = None;
        self.tsc_pos = 0;
    }
    pub fn write(&mut self, v: u8) {
        if self.cnt & 0x8000 == 0 {
            return;
        }
        self.data = match self.cnt >> 8 & 3 {
            0 => self.power(v),
            1 => self.flash(v),
            2 => self.tsc(v),
            _ => 0,
        };
        if self.cnt & 0x800 == 0 {
            self.release();
        }
    }
    fn power(&mut self, v: u8) -> u8 {
        match self.power_index {
            None => {
                self.power_index = Some(v);
                0
            }
            Some(i) => {
                let r = (i & 7) as usize;
                if i & 0x80 != 0 {
                    self.power[r]
                } else {
                    self.power[r] = v;
                    self.off |= r == 0 && v & 0x40 != 0;
                    0
                }
            }
        }
    }
    fn flash(&mut self, v: u8) -> u8 {
        self.fw.push(v);
        let n = self.fw.len() - 1;
        let size = self.firmware.len();
        let addr = |b: &[u8]| (b[1] as usize) << 16 | (b[2] as usize) << 8 | b[3] as usize;
        match self.fw[0] {
            0x03 if n > 3 => self.firmware[(addr(&self.fw) + n - 4) % size],
            0x0B if n > 4 => self.firmware[(addr(&self.fw) + n - 5) % size],
            0x05 => (self.fw_wel as u8) << 1,
            0x06 => {
                self.fw_wel = true;
                0
            }
            0x04 => {
                self.fw_wel = false;
                0
            }
            0x9F => [0, 0x20, 0x40, 0x12][n.min(3)],
            0x02 | 0x0A if n > 3 && self.fw_wel => {
                let a = addr(&self.fw);
                let a = (a & !0xFF | (a + n - 4) & 0xFF) % size;
                // Seuls les réglages se réécrivent.
                if a >= 0x3_FA00 {
                    self.firmware[a] = v;
                }
                0
            }
            _ => 0,
        }
    }
    fn tsc(&mut self, v: u8) -> u8 {
        let out = match self.tsc_pos {
            1 => (self.conv >> 5) as u8,
            2 => (self.conv << 3) as u8,
            _ => 0,
        };
        if v & 0x80 != 0 {
            self.conv = match (v >> 4 & 7, self.touch) {
                (1, Some((_, y))) => (y as u16) << 4,
                (1, None) => 0xFFF,
                (5, Some((x, _))) => (x as u16) << 4,
                (5, None) => 0,
                // Pression : plateau entre les deux sondes.
                (3, Some(_)) => 0x400,
                (4, Some(_)) => 0x800,
                (3, None) => 0,
                (4, None) => 0xFFF,
                (0, _) => 0x2FC,
                (7, _) => 0x359,
                // Micro : silence.
                _ => 0x800,
            };
            if v & 8 != 0 {
                self.conv &= 0xFF0;
            }
            self.tsc_pos = 1;
        } else {
            self.tsc_pos += 1;
        }
        out
    }
}

/// Horloge temps réel (S-35180) : bus série sur 0x4000138.
pub struct Rtc {
    pub io: u16,
    input: u8,
    bit: u32,
    pos: usize,
    out: [u8; 8],
    out_bit: u32,
    out_pos: usize,
    cmd: u8,
    status: [u8; 2],
    regs: [u8; 8],
    /// Secondes depuis le 1er janvier 1970 au démarrage.
    base: u64,
    pub elapsed: u64,
}

fn bcd(v: u64) -> u8 {
    (v / 10 * 16 + v % 10) as u8
}

impl Rtc {
    pub fn new() -> Rtc {
        // NDS_TIME : heure fixe (essais reproductibles).
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let base = std::env::var("NDS_TIME").ok().and_then(|v| v.parse().ok()).unwrap_or(now);
        Rtc { io: 0, input: 0, bit: 0, pos: 0, out: [0; 8], out_bit: 0, out_pos: 0, cmd: 0, status: [2, 0], regs: [0; 8], base, elapsed: 0 }
    }
    pub fn write(&mut self, v: u16) {
        if v & 4 != 0 {
            if self.io & 4 == 0 {
                self.input = 0;
                self.bit = 0;
                self.pos = 0;
                self.out = [0; 8];
                self.out_bit = 0;
                self.out_pos = 0;
            } else if v & 2 == 0 {
                if v & 0x10 != 0 {
                    self.input |= ((v & 1) << self.bit) as u8;
                    self.bit += 1;
                    if self.bit >= 8 {
                        self.bit = 0;
                        let b = std::mem::take(&mut self.input);
                        self.byte(b);
                        self.pos += 1;
                    }
                } else {
                    self.io = self.io & !1 | (self.out[self.out_pos] >> self.out_bit & 1) as u16;
                    self.out_bit += 1;
                    if self.out_bit >= 8 {
                        self.out_bit = 0;
                        self.out_pos = (self.out_pos + 1).min(7);
                    }
                }
            }
        }
        self.io = if v & 0x10 != 0 { v } else { self.io & 1 | v & !1 };
    }
    fn byte(&mut self, b: u8) {
        if self.pos == 0 {
            // Commande, bit de poids fort d'abord : 0110 ccc r.
            self.cmd = if b & 0xF0 == 0x60 { b.reverse_bits() } else { b };
            if self.cmd & 0x80 != 0 {
                match self.cmd & 0x70 {
                    0x00 => self.out[0] = self.status[0],
                    0x40 => self.out[0] = self.status[1],
                    0x20 => {
                        let d = self.date();
                        self.out[..7].copy_from_slice(&d);
                    }
                    0x60 => {
                        let d = self.date();
                        self.out[..3].copy_from_slice(&d[4..]);
                    }
                    n => self.out[0] = self.regs[(n >> 4) as usize],
                }
            }
            return;
        }
        if self.cmd & 0x80 == 0 && self.pos == 1 {
            match self.cmd & 0x70 {
                0x00 => self.status[0] = b & 0x0E,
                0x40 => self.status[1] = b & 0x4F,
                n => self.regs[(n >> 4) as usize] = b,
            }
        }
    }
    fn date(&self) -> [u8; 7] {
        let t = self.base + self.elapsed;
        let days = t / 86400;
        let s = t % 86400;
        // Date civile (algorithme de Hinnant).
        let z = days + 719_468;
        let era = z / 146_097;
        let doe = z % 146_097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = yoe + era * 400 + (m <= 2) as u64;
        let h = s / 3600;
        let hour = if self.status[0] & 2 != 0 { bcd(h) } else { bcd(h % 12) } | if h >= 12 { 0x40 } else { 0 };
        [bcd(y % 100), bcd(m), bcd(d), ((days + 4) % 7) as u8, hour, bcd(s / 60 % 60), bcd(s % 60)]
    }
}
