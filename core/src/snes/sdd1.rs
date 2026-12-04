//! Puce S-DD1 (Street Fighter Alpha 2, Star Ocean) : mémoire morte par tranches de 1 Mo choisies par quatre
//! registres, et images décompressées au vol pendant un DMA. Compression : plans de bits prédits par contexte,
//! bits codés par longueurs de suites (codes de Golomb d'ordre 0 à 7) choisies par un automate à 33 états.

/// Automate : (ordre du code, état suivant si le bit probable sort, sinon).
const STATES: [(u8, u8, u8); 33] = [
    (0, 25, 25), (0, 2, 1), (0, 3, 1), (0, 4, 2), (0, 5, 3), (1, 6, 4), (1, 7, 5), (1, 8, 6), (1, 9, 7), (2, 10, 8), (2, 11, 9),
    (2, 12, 10), (2, 13, 11), (3, 14, 12), (3, 15, 13), (3, 16, 14), (3, 17, 15), (4, 18, 16), (4, 19, 17), (5, 20, 18),
    (5, 21, 19), (6, 22, 20), (6, 23, 21), (7, 24, 22), (7, 24, 23), (0, 26, 1), (1, 27, 2), (2, 28, 4), (3, 29, 8),
    (4, 30, 12), (5, 31, 16), (6, 32, 18), (7, 24, 22),
];

#[derive(Clone, Default)]
pub struct Sdd1 {
    /// 4800 : canaux de DMA permis ; 4801 : canaux dont le prochain transfert est à décompresser.
    pub enable: u8,
    pub pending: u8,
    /// 4804-4807 : tranche de 1 Mo vue dans les banques C0, D0, E0, F0.
    pub mmc: [u8; 4],
}

impl Sdd1 {
    pub fn new() -> Sdd1 {
        Sdd1 { pending: 0, enable: 0, mmc: [0, 1, 2, 3] }
    }
}

/// Longueur d'une suite écourtée : `k` sur `order` bits, lu à l'envers.
fn short_run(k: u8, order: u32) -> u8 {
    if order == 0 {
        0
    } else {
        k.reverse_bits() >> (8 - order)
    }
}

struct Decoder<'a> {
    rom: &'a [u8],
    at: usize,
    bit: u32,
    /// Par ordre de code : bits probables restants de la suite, et bit improbable à sa fin.
    run: [(u8, bool); 8],
    /// Par contexte : état de l'automate, bit probable.
    ctx: [(u8, u8); 32],
    planes: u8,
    context_bits: u8,
    plane: usize,
    count: u32,
    prev: [u16; 8],
}

impl Decoder<'_> {
    fn byte(&self, i: usize) -> u32 {
        self.rom[(self.at + i) % self.rom.len()] as u32
    }
    /// Mot de code suivant (aligné à gauche sur 8 bits) : un bit, puis `order` bits s'il vaut 1.
    fn codeword(&mut self, order: u32) -> u32 {
        let mut w = (self.byte(0) << self.bit) & 0xFF;
        self.bit += 1;
        if w & 0x80 != 0 {
            w |= self.byte(1) >> (9 - self.bit);
            self.bit += order;
        }
        if self.bit & 8 != 0 {
            self.at += 1;
            self.bit &= 7;
        }
        w
    }
    /// Bit du générateur d'ordre `order` ; vrai en plus à la fin d'une suite.
    fn run_bit(&mut self, order: usize) -> (u8, bool) {
        if self.run[order] == (0, false) {
            let w = self.codeword(order as u32);
            self.run[order] = if w & 0x80 != 0 {
                // Suite écourtée : les `order` bits suivants donnent sa longueur, inversés et lus à l'envers.
                let k = !(w >> (7 - order as u32)) as u8 & ((1u32 << order) - 1) as u8;
                (short_run(k, order as u32), true)
            } else {
                (1 << order, false)
            };
        }
        let r = &mut self.run[order];
        let bit = if r.0 > 0 {
            r.0 -= 1;
            0
        } else {
            r.1 = false;
            1
        };
        (bit, *r == (0, false))
    }
    fn model_bit(&mut self, c: usize) -> u8 {
        let (state, mps) = self.ctx[c];
        let (order, if_mps, if_lps) = STATES[state as usize];
        let (bit, end) = self.run_bit(order as usize);
        if end {
            if bit != 0 {
                if state < 2 {
                    self.ctx[c].1 ^= 1;
                }
                self.ctx[c].0 = if_lps;
            } else {
                self.ctx[c].0 = if_mps;
            }
        }
        bit ^ mps
    }
    fn bit(&mut self) -> u8 {
        match self.planes {
            0x00 => self.plane ^= 1,
            0x40 => {
                self.plane ^= 1;
                if self.count & 0x7F == 0 {
                    self.plane = (self.plane + 2) & 7;
                }
            }
            0x80 => {
                self.plane ^= 1;
                if self.count & 0x7F == 0 {
                    self.plane ^= 2;
                }
            }
            _ => self.plane = (self.count & 7) as usize,
        }
        let p = self.prev[self.plane];
        let c = (self.plane as u16 & 1) << 4
            | match self.context_bits {
                0x00 => (p & 0x1C0) >> 5 | p & 1,
                0x10 => (p & 0x180) >> 5 | p & 1,
                0x20 => (p & 0x0C0) >> 5 | p & 1,
                _ => (p & 0x180) >> 5 | p & 3,
            };
        let bit = self.model_bit(c as usize);
        self.prev[self.plane] = p << 1 | bit as u16;
        self.count += 1;
        bit
    }
}

/// `len` octets décompressés depuis l'octet `at` de la cartouche.
pub fn decompress(rom: &[u8], at: usize, len: usize) -> Vec<u8> {
    let first = rom[at % rom.len()];
    let planes = first & 0xC0;
    let mut d = Decoder { rom, at, bit: 4, run: [(0, false); 8], ctx: [(0, 0); 32], planes, context_bits: first & 0x30, plane: match planes {
        0x00 => 1,
        0x40 => 7,
        0x80 => 3,
        _ => 0,
    }, count: 0, prev: [0; 8] };
    let mut out = Vec::with_capacity(len + 1);
    while out.len() < len {
        if planes == 0xC0 {
            // Mode 7 : octets entiers, bit faible d'abord.
            out.push((0..8).fold(0, |v, i| v | d.bit() << i));
        } else {
            // Deux plans entrelacés, bit fort d'abord.
            let (mut a, mut b) = (0, 0);
            for i in (0..8).rev() {
                a |= d.bit() << i;
                b |= d.bit() << i;
            }
            out.extend([a, b]);
        }
    }
    out.truncate(len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Suites entières de bits probables : rien que des zéros, et l'entrée lue un bit par suite.
    #[test]
    fn zeros() {
        for first in [0x00, 0x40, 0x80, 0xC0, 0x30] {
            let mut rom = vec![0u8; 64];
            rom[0] = first;
            assert!(decompress(&rom, 0, 300).iter().all(|&b| b == 0));
        }
    }

    /// Longueurs des suites écourtées (début de la table connue, par ordre : 0 ; 1, 0 ; 3, 1, 2, 0 ; 7, 3, 5, 1, 6, 2, 4, 0).
    #[test]
    fn runs() {
        let t = |order: u32| (0..1u8 << order).map(|k| short_run(!k & ((1 << order) - 1) as u8, order)).collect::<Vec<_>>();
        assert_eq!(t(0), [0]);
        assert_eq!(t(1), [1, 0]);
        assert_eq!(t(2), [3, 1, 2, 0]);
        assert_eq!(t(3), [7, 3, 5, 1, 6, 2, 4, 0]);
    }
}
