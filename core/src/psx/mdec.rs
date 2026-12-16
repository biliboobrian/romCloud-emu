//! MDEC : macroblocs (RLE, déquantification, IDCT, couleurs).
use std::collections::VecDeque;

const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub struct Mdec {
    quant: [[u8; 64]; 2],
    scale: [i32; 64],
    /// Commande en cours : 1 décodage, 2 quantification, 3 matrice ; 0 aucune.
    cmd: u32,
    flags: u32,
    remaining: u32,
    params: Vec<u32>,
    pub out: VecDeque<u32>,
    partial: Vec<u8>,
    pub dma_in: bool,
    pub dma_out: bool,
    // Décodage en cours.
    block: usize,
    k: usize,
    q: i32,
    started: bool,
    coef: [i32; 64],
    blocks: [[i8; 64]; 6],
    /// Macroblocs (ou blocs) produits depuis la dernière remise à zéro du compte.
    pub produced: u32,
    /// Une commande a été reçue depuis la remise à zéro.
    used: bool,
}

fn clamp9(v: i32) -> i8 {
    (((v << 23) >> 23).clamp(-128, 127)) as i8
}

impl Mdec {
    pub fn new() -> Mdec {
        Mdec {
            quant: [[0; 64]; 2],
            scale: [0; 64],
            cmd: 0,
            flags: 0,
            remaining: 0,
            params: Vec::new(),
            out: VecDeque::new(),
            partial: Vec::new(),
            dma_in: false,
            dma_out: false,
            block: 0,
            k: 0,
            q: 0,
            started: false,
            coef: [0; 64],
            blocks: [[0; 64]; 6],
            produced: 0,
            used: false,
        }
    }

    pub fn control(&mut self, v: u32) {
        if v & (1 << 31) != 0 {
            let (q, s) = (self.quant, self.scale);
            *self = Mdec::new();
            (self.quant, self.scale) = (q, s);
        }
        self.dma_in = v & (1 << 30) != 0;
        self.dma_out = v & (1 << 29) != 0;
    }

    fn depth(&self) -> u32 {
        self.flags >> 27 & 3
    }

    /// Peut recevoir des données (peu de sortie en attente).
    pub fn wants_input(&self) -> bool {
        self.cmd == 0 || self.out.len() < 64
    }

    pub fn status(&self) -> u32 {
        let mut s = 0;
        if self.out.is_empty() {
            s |= 1 << 31;
        }
        if !self.wants_input() {
            s |= 1 << 30;
        }
        if self.cmd != 0 {
            s |= 1 << 29;
        }
        if self.dma_in && self.wants_input() {
            s |= 1 << 28;
        }
        if self.dma_out && !self.out.is_empty() {
            s |= 1 << 27;
        }
        s |= (self.flags >> 25 & 15) << 23;
        s |= ((self.block as u32 + 4) % 6) << 16;
        s | self.remaining.wrapping_sub(self.used as u32) & 0xFFFF
    }

    pub fn write(&mut self, v: u32) {
        if self.cmd == 0 {
            self.flags = v;
            self.params.clear();
            self.remaining = match v >> 29 {
                1 => v & 0xFFFF,
                2 => 16 + (v & 1) * 16,
                3 => 32,
                _ => 0,
            };
            self.cmd = v >> 29;
            self.used = true;
            self.block = 0;
            self.started = false;
            if self.remaining == 0 {
                self.cmd = 0;
            }
            return;
        }
        self.remaining -= 1;
        match self.cmd {
            1 => {
                self.rle(v as u16);
                self.rle((v >> 16) as u16);
            }
            _ => self.params.push(v),
        }
        if self.remaining == 0 {
            match self.cmd {
                2 => {
                    for (i, b) in self.params.iter().flat_map(|w| w.to_le_bytes()).enumerate().take(128) {
                        self.quant[i / 64][i % 64] = b;
                    }
                }
                3 => {
                    for (i, w) in self.params.iter().enumerate().take(32) {
                        self.scale[i * 2] = *w as i16 as i32;
                        self.scale[i * 2 + 1] = (*w >> 16) as i16 as i32;
                    }
                }
                _ => {}
            }
            self.cmd = 0;
        }
    }

    pub fn read(&mut self) -> u32 {
        self.out.pop_front().unwrap_or(0)
    }

    fn rle(&mut self, n: u16) {
        let luma_only = self.depth() < 2;
        let v10 = (((n & 0x3FF) << 6) as i16 >> 6) as i32;
        let qt = &self.quant[(!luma_only && self.block < 2) as usize];
        if !self.started {
            if n == 0xFE00 {
                return;
            }
            self.coef = [0; 64];
            self.started = true;
            self.k = 0;
            self.q = (n >> 10) as i32;
            let v = if self.q == 0 { v10 * 2 } else { v10 * qt[0] as i32 };
            self.coef[0] = v.clamp(-0x400, 0x3FF);
            return;
        }
        self.k += (n >> 10) as usize + 1;
        if self.k < 64 {
            if self.q == 0 {
                self.coef[self.k] = (v10 * 2).clamp(-0x400, 0x3FF);
            } else {
                let v = (v10 * qt[self.k] as i32 * self.q + 4) >> 3;
                self.coef[ZIGZAG[self.k] as usize] = v.clamp(-0x400, 0x3FF);
            }
        }
        if self.k >= 63 {
            self.started = false;
            self.blocks[self.block] = self.idct();
            self.block += 1;
            if luma_only {
                self.block = 0;
                self.emit_luma();
            } else if self.block == 6 {
                self.block = 0;
                self.emit_color();
            }
        }
    }

    /// Deux passes exactes, un seul arrondi à la fin. Huit colonnes à la fois ; coefficients et lignes nuls sautés.
    fn idct(&self) -> [i8; 64] {
        let mut out = [0i8; 64];
        // Première passe : |coefficient| ≤ 2^10, |matrice| ≤ 2^15, huit termes : 2^28 au plus.
        let mut t = [[0i32; 8]; 8];
        let mut used = [false; 8];
        for (v, t) in t.iter_mut().enumerate() {
            for u in 0..8 {
                let c = self.coef[v * 8 + u];
                if c != 0 {
                    used[v] = true;
                    let m: &[i32; 8] = self.scale[u * 8..u * 8 + 8].try_into().unwrap();
                    for x in 0..8 {
                        t[x] += c * m[x];
                    }
                }
            }
        }
        for (y, out) in out.chunks_exact_mut(8).enumerate() {
            let mut s = [0i64; 8];
            for v in (0..8).filter(|&v| used[v]) {
                let m = self.scale[v * 8 + y] as i64;
                for x in 0..8 {
                    s[x] += t[v][x] as i64 * m;
                }
            }
            for x in 0..8 {
                out[x] = clamp9(((s[x] >> 32) + (s[x] >> 31 & 1)) as i32);
            }
        }
        out
    }

    fn push(&mut self, b: &[u8]) {
        let mut b = b;
        if self.partial.is_empty() {
            let (w, r) = b.split_at(b.len() & !3);
            self.out.extend(w.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            b = r;
        }
        for &x in b {
            self.partial.push(x);
            if self.partial.len() == 4 {
                self.out.push_back(u32::from_le_bytes(self.partial[..4].try_into().unwrap()));
                self.partial.clear();
            }
        }
    }

    /// La formule, telle quelle.
    #[cfg(test)]
    fn idct_ref(&self) -> [i8; 64] {
        // Deux passes exactes, un seul arrondi à la fin.
        let mut t = [0i64; 64];
        let mut out = [0i8; 64];
        for v in 0..8 {
            for x in 0..8 {
                let mut s = 0i64;
                for u in 0..8 {
                    s += self.coef[v * 8 + u] as i64 * self.scale[u * 8 + x] as i64;
                }
                t[v * 8 + x] = s;
            }
        }
        for x in 0..8 {
            for y in 0..8 {
                let mut s = 0i64;
                for v in 0..8 {
                    s += t[v * 8 + x] * self.scale[v * 8 + y] as i64;
                }
                out[y * 8 + x] = clamp9(((s >> 32) + (s >> 31 & 1)) as i32);
            }
        }
        out
    }

    fn emit_luma(&mut self) {
        self.produced += 1;
        let flip = if self.flags & (1 << 26) != 0 { 0 } else { 0x80u8 };
        let b = self.blocks[0];
        if self.depth() == 1 {
            let d: Vec<u8> = b.iter().map(|&v| v as u8 ^ flip).collect();
            self.push(&d);
        } else {
            let d: Vec<u8> = b.chunks(2).map(|p| ((p[0] as u8 ^ flip) >> 4) | ((p[1] as u8 ^ flip) & 0xF0)).collect();
            self.push(&d);
        }
    }

    fn emit_color(&mut self) {
        self.produced += 1;
        let flip = if self.flags & (1 << 26) != 0 { 0 } else { 0x80u8 };
        let a = if self.flags & (1 << 25) != 0 { 0x8000u16 } else { 0 };
        let deep = self.depth() == 2;
        let mut d = Vec::with_capacity(768);
        for y in 0..16 {
            for x in 0..16 {
                let c = (y >> 1) * 8 + (x >> 1);
                let (cr, cb) = (self.blocks[0][c] as i32, self.blocks[1][c] as i32);
                let l = self.blocks[2 + (y >> 3) * 2 + (x >> 3)][(y & 7) * 8 + (x & 7)] as i32;
                let r = clamp9(l + ((359 * cr) >> 8)) as u8 ^ flip;
                let g = clamp9(l + ((((-88 * cb) & !0x1F) + ((-183 * cr) & !7)) >> 8)) as u8 ^ flip;
                let b = clamp9(l + ((454 * cb) >> 8)) as u8 ^ flip;
                if deep {
                    d.extend_from_slice(&[r, g, b]);
                } else {
                    let f = |v: u8| ((v as u16 + 4) >> 3).min(31);
                    d.extend_from_slice(&(f(r) | f(g) << 5 | f(b) << 10 | a).to_le_bytes());
                }
            }
        }
        self.push(&d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idct_exacte() {
        let mut x = 0x2545_F491u32;
        let mut r = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut m = Mdec::new();
        for i in 0..4000 {
            for v in m.scale.iter_mut() {
                *v = if i % 5 == 0 { [-0x8000, 0x7FFF][r() as usize & 1] } else { r() as i16 as i32 };
            }
            for v in m.coef.iter_mut() {
                *v = if r() % 4 < i % 5 { 0 } else if i % 7 == 0 { [-0x400, 0x3FF][r() as usize & 1] } else { (r() % 0x800) as i32 - 0x400 };
            }
            assert_eq!(m.idct(), m.idct_ref(), "cas {i}");
        }
    }
}
