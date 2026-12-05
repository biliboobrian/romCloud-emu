//! Son de la GX4000 : AY-3-8912 à 1 MHz (le générateur est celui du YM2610 des bornes, compatible), voie A à
//! gauche, B au centre, C à droite.
use crate::arcade::ym2610::Ssg;

pub const RATE: u32 = 44_100;

#[derive(Clone, Default)]
pub struct Psg {
    ssg: Ssg,
    /// Registre choisi par le PPI.
    pub sel: u8,
    /// Microseconde jusqu'à laquelle le son est fait.
    t: u64,
    frac: u32,
    /// Sorties cumulées depuis le dernier échantillon (gauche, droite, nombre de pas) : l'échantillon est
    /// leur moyenne (sons aigus sans repliement).
    acc: [i32; 3],
    /// Composante continue (× 65536), retirée comme par les condensateurs de sortie.
    dc: [i64; 2],
    pub out: Vec<i16>,
}

/// Bits utiles de chaque registre (les autres se relisent à 0).
const MASK: [u8; 16] = [0xFF, 0x0F, 0xFF, 0x0F, 0xFF, 0x0F, 0x1F, 0xFF, 0x1F, 0x1F, 0x1F, 0xFF, 0xFF, 0x0F, 0xFF, 0xFF];

impl Psg {
    pub fn write(&mut self, r: u8, v: u8) {
        if r < 16 {
            self.ssg.write(r as usize, v & MASK[r as usize]);
        }
    }
    pub fn read(&self, r: u8) -> u8 {
        if r < 16 {
            self.ssg.r[r as usize]
        } else {
            0xFF
        }
    }
    /// Son jusqu'à la microseconde `t` (un pas du générateur toutes les 8 µs).
    pub fn run_to(&mut self, t: u64) {
        while self.t + 8 <= t {
            self.t += 8;
            self.ssg.tick();
            let [a, b, c] = self.ssg.levels();
            self.acc[0] += 2 * a + b;
            self.acc[1] += 2 * c + b;
            self.acc[2] += 1;
            self.frac += RATE * 8;
            if self.frac >= 1_000_000 {
                self.frac -= 1_000_000;
                let [l, r, n] = std::mem::take(&mut self.acc);
                for (k, v) in [l, r].into_iter().enumerate() {
                    let v = (v * 2 / n) as i64;
                    self.dc[k] += ((v << 16) - self.dc[k]) >> 11;
                    self.out.push((v - (self.dc[k] >> 16)).clamp(-32768, 32767) as i16);
                }
            }
        }
    }
}
