//! Interface série (manettes).
use super::hw::*;

pub struct Si {
    r: [u32; 16],
    buf: [u8; 128],
    /// Boutons : A 1, B 2, X 4, Y 8, Start 16, haut 32, bas 64, gauche 128, droite 256, L 512, R 1024, Z 2048 ;
    /// C haut 4096, bas 8192, gauche 16384, droite 32768 ; bâton gauche : octets signés, bits 16-23 (x) et 24-31 (y, positif vers le bas).
    pub buttons: u32,
}

impl Si {
    pub fn new() -> Si {
        Si { r: [0; 16], buf: [0; 128], buttons: 0 }
    }
    /// État de la manette : (boutons, bâton x, y, C x, y, gâchettes).
    fn pad(&self) -> (u16, [u8; 6]) {
        let b = self.buttons;
        let mut o = 0x0080u16;
        for (i, m) in [0x100u16, 0x200, 0x400, 0x800, 0x1000, 8, 4, 1, 2, 0x40, 0x20, 0x10].into_iter().enumerate() {
            if b >> i & 1 != 0 {
                o |= m;
            }
        }
        // Course utile du bâton : environ ±100 sur 128.
        let st = |v: u32| (128 + (v as u8 as i8 as i32) * 100 / 127) as u8;
        let dig = |p: u32, n: u32| (128 + ((b >> p & 1) as i32 - (b >> n & 1) as i32) * 90) as u8;
        let trig = |i: u32| if b >> i & 1 != 0 { 255 } else { 0 };
        (o, [st(b >> 16), (256 - st(b >> 24) as u32) as u8, dig(15, 14), dig(12, 13), trig(9), trig(10)])
    }
}

impl Hw {
    /// Lecture périodique des manettes (début de champ).
    pub fn si_poll(&mut self) {
        if self.si.r[12] & 0x80 == 0 {
            return;
        }
        let (b, s) = self.si.pad();
        let s = s.map(u32::from);
        self.si.r[1] = (b as u32) << 16 | s[0] << 8 | s[1];
        self.si.r[2] = match self.si.r[0] >> 8 & 7 {
            1 => (s[2] >> 4) << 28 | (s[3] >> 4) << 24 | s[4] << 16 | s[5] << 8,
            2 => (s[2] >> 4) << 28 | (s[3] >> 4) << 24 | (s[4] >> 4) << 20 | (s[5] >> 4) << 16,
            3 => s[2] << 24 | s[3] << 16 | s[4] << 8 | s[5],
            4 => s[2] << 24 | s[3] << 16,
            _ => s[2] << 24 | s[3] << 16 | (s[4] >> 4) << 12 | (s[5] >> 4) << 8,
        };
        self.si.r[14] |= 0x2000_0000;
        for ch in 1..4 {
            // Aucune manette : pas de réponse.
            self.si.r[3 * ch + 1] = 0x8000_0000;
            self.si.r[3 * ch + 2] = 0;
        }
        self.si_irq();
    }
    fn si_irq(&mut self) {
        if self.si.r[14] & 0x2020_2020 != 0 {
            self.si.r[13] |= 1 << 28;
        } else {
            self.si.r[13] &= !(1 << 28);
        }
        let c = self.si.r[13];
        self.irq(INT_SI, c >> 30 & 3 == 3 || c >> 27 & 3 == 3);
    }
    pub fn si_read(&mut self, o: u32) -> u32 {
        if o >= 0x80 {
            return be32(&self.si.buf, (o - 0x80) as usize & 0x7C);
        }
        let i = o as usize / 4;
        let v = self.si.r.get(i).copied().unwrap_or(0);
        // Lire une manette efface « données prêtes ».
        if matches!(i, 1 | 2 | 4 | 5 | 7 | 8 | 10 | 11) {
            self.si.r[14] &= !(0x2000_0000 >> (8 * (i as u32 / 3)));
            self.si_irq();
        }
        v
    }
    pub fn si_write(&mut self, o: u32, v: u32) {
        if o >= 0x80 {
            put32(&mut self.si.buf, (o - 0x80) as usize & 0x7C, v);
            return;
        }
        match o / 4 {
            13 => {
                let keep = self.si.r[13] & (0x3000_0000 | 0x8000_0000 & !v);
                self.si.r[13] = v & 0x487F_7F06 | keep | v & 1;
                if v & 1 != 0 {
                    self.si_command();
                    self.after(Ev::Si, 30_000);
                }
                self.si_irq();
            }
            14 => {
                // Erreurs effacées par l'écriture d'un 1.
                self.si.r[14] &= !(v & 0x0F0F_0F0F);
                self.si_irq();
            }
            i if i < 16 => self.si.r[i as usize] = v,
            _ => {}
        }
    }
    fn si_command(&mut self) {
        let ch = self.si.r[13] >> 1 & 3;
        let (b, s) = self.si.pad();
        self.si.r[13] &= !(1 << 29);
        let cmd = if ch == 0 { self.si.buf[0] } else { 0x80 };
        match cmd {
            0 | 0xFF => self.si.buf[..3].copy_from_slice(&[9, 0, 0]),
            0x41 | 0x42 => self.si.buf[..10].copy_from_slice(&[(b >> 8) as u8 & 0x1F, b as u8, 128, 128, 128, 128, 0, 0, 0, 0]),
            0x40 => self.si.buf[..8].copy_from_slice(&[(b >> 8) as u8, b as u8, s[0], s[1], s[2], s[3], s[4], s[5]]),
            _ => {
                self.si.r[14] |= 0x0800_0000 >> (8 * ch);
                self.si.r[13] |= 1 << 29;
            }
        }
    }
    pub fn si_complete(&mut self) {
        self.si.r[13] = self.si.r[13] & !1 | 1 << 31;
        self.si_irq();
    }
}
