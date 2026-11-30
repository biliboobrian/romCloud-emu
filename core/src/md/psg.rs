//! Générateur sonore programmable (SN76489 de la Mega Drive) : trois voies carrées et une voie de bruit.

#[derive(Clone)]
pub struct Psg {
    /// Périodes (registres 0, 2, 4), bruit (6) et volumes (1, 3, 5, 7 ; 15 : muet).
    regs: [u16; 8],
    latch: usize,
    counters: [u16; 4],
    high: [bool; 4],
    lfsr: u16,
    volume: [i32; 16],
}

impl Psg {
    pub fn new() -> Psg {
        // Pas de 2 dB par cran de volume.
        let mut volume = [0i32; 16];
        for (i, v) in volume.iter_mut().enumerate().take(15) {
            *v = (1800.0 * 10f64.powf(-0.1 * i as f64)) as i32;
        }
        Psg { regs: [0, 15, 0, 15, 0, 15, 0, 15], latch: 0, counters: [1; 4], high: [true; 4], lfsr: 0x8000, volume }
    }

    pub fn write(&mut self, v: u8) {
        if v & 0x80 != 0 {
            self.latch = ((v >> 4) & 7) as usize;
            let r = self.latch;
            if r & 1 == 0 && r < 6 {
                self.regs[r] = (self.regs[r] & 0x3F0) | (v & 0x0F) as u16;
            } else {
                self.regs[r] = (v & 0x0F) as u16;
            }
            if r == 6 {
                self.lfsr = 0x8000;
            }
        } else {
            let r = self.latch;
            if r & 1 == 0 && r < 6 {
                self.regs[r] = (self.regs[r] & 0x0F) | (((v & 0x3F) as u16) << 4);
            } else {
                self.regs[r] = (v & 0x0F) as u16;
                if r == 6 {
                    self.lfsr = 0x8000;
                }
            }
        }
    }

    /// Un pas de l'horloge (horloge du Z80 / 16).
    pub fn clock(&mut self) {
        for i in 0..3 {
            self.counters[i] = self.counters[i].wrapping_sub(1);
            if self.counters[i] == 0 || self.counters[i] > 0x400 {
                let p = self.regs[i * 2];
                self.counters[i] = p.max(1);
                // Période 0 ou 1 : sortie fixe (utilisée pour jouer des échantillons par le volume).
                self.high[i] = if p <= 1 { true } else { !self.high[i] };
            }
        }
        self.counters[3] = self.counters[3].wrapping_sub(1);
        if self.counters[3] == 0 || self.counters[3] > 0x400 {
            let n = self.regs[6];
            self.counters[3] = match n & 3 {
                0 => 0x10,
                1 => 0x20,
                2 => 0x40,
                _ => self.regs[4].max(1),
            };
            self.high[3] = !self.high[3];
            if self.high[3] {
                let fb = if n & 4 != 0 { (self.lfsr ^ (self.lfsr >> 3)) & 1 } else { self.lfsr & 1 };
                self.lfsr = (self.lfsr >> 1) | (fb << 15);
            }
        }
    }

    /// Sortie stéréo de la Game Gear : `pan`, bits 4-7 voies à gauche, bits 0-3 à droite.
    pub fn output_stereo(&self, pan: u8) -> (i32, i32) {
        let (mut l, mut r) = (0, 0);
        for i in 0..4 {
            let v = self.volume[self.regs[i * 2 + 1] as usize];
            let v = if if i < 3 { self.high[i] } else { self.lfsr & 1 != 0 } { v } else { -v };
            l += if pan >> (4 + i) & 1 != 0 { v } else { 0 };
            r += if pan >> i & 1 != 0 { v } else { 0 };
        }
        (l, r)
    }

    pub fn output(&self) -> i32 {
        let mut s = 0;
        for i in 0..3 {
            let v = self.volume[self.regs[i * 2 + 1] as usize];
            s += if self.high[i] { v } else { -v };
        }
        let v = self.volume[self.regs[7] as usize];
        s += if self.lfsr & 1 != 0 { v } else { -v };
        s
    }
}
