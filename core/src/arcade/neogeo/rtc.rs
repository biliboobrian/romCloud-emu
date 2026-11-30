//! Horloge uPD4990A, en série. Le temps part d'une date fixe et avance avec l'émulation (essais répétables).

#[derive(Clone, Default)]
pub struct Rtc {
    /// 48 bits de date, puis 4 bits de commande.
    shift: u64,
    command: u8,
    mode: u8,
    clk: bool,
    stb: bool,
    din: bool,
    /// Période du signal TP (cycles du 68000).
    tp_period: u64,
}

const HZ: u64 = 12_000_000;

impl Rtc {
    /// Date : 24 bits de secondes du jour en BCD, jour, jour de semaine, mois, année.
    fn date(now: u64) -> u64 {
        let secs = now / HZ;
        let bcd = |v: u64| v / 10 << 4 | v % 10;
        let (s, m, h) = (secs % 60, secs / 60 % 60, (12 + secs / 3600) % 24);
        // Samedi 1er janvier 2000.
        bcd(s) | bcd(m) << 8 | bcd(h) << 16 | bcd(1) << 24 | 6 << 32 | 1 << 36 | bcd(0) << 40
    }

    /// Écriture : bit 0 DIN, 1 CLK, 2 STB.
    pub fn write(&mut self, v: u8, now: u64) {
        let (clk, stb) = (v & 2 != 0, v & 4 != 0);
        self.din = v & 1 != 0;
        if stb && !self.stb {
            self.mode = self.command & 15;
            match self.mode {
                3 => self.shift = Self::date(now),
                4 => self.tp_period = HZ / 64,
                5 => self.tp_period = HZ / 256,
                6 => self.tp_period = HZ / 2048,
                7 => self.tp_period = HZ / 4096,
                8 => self.tp_period = HZ,
                9 => self.tp_period = HZ * 10,
                10 => self.tp_period = HZ * 30,
                11 => self.tp_period = HZ * 60,
                _ => {}
            }
        }
        if clk && !self.clk && !stb {
            // Registre de commande à la suite de celui de date.
            if self.mode == 1 {
                self.shift = self.shift >> 1 | ((self.command & 1) as u64) << 47;
            }
            self.command = self.command >> 1 | (self.din as u8) << 3;
        }
        (self.clk, self.stb) = (clk, stb);
    }

    /// Bits 6 (TP) et 7 (sortie de données) du port d'état.
    pub fn read(&self, now: u64) -> u16 {
        let period = if self.tp_period == 0 { HZ / 64 } else { self.tp_period };
        let tp = now % period >= period / 2;
        let out = match self.mode {
            1 => self.shift & 1 != 0,
            // Autres modes : signal à 1 Hz.
            _ => now % HZ >= HZ / 2,
        };
        (tp as u16) << 6 | (out as u16) << 7
    }
}
