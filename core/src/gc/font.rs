//! Police de remplacement pour celle de la ROM de la console (absente) : caractères latins 5 × 7 agrandis, rangés dans
//! le format attendu par le système (en-tête, largeurs, planche à 2 bits par point, le tout compressé en Yay0).

/// Colonnes (bit 0 en haut) des caractères 0x20 à 0x7E.
static GLYPHS: [[u8; 5]; 95] = [
    [0, 0, 0, 0, 0], [0, 0, 0x5F, 0, 0], [0, 7, 0, 7, 0], [0x14, 0x7F, 0x14, 0x7F, 0x14], [0x24, 0x2A, 0x7F, 0x2A, 0x12], [0x23, 0x13, 8, 0x64, 0x62],
    [0x36, 0x49, 0x55, 0x22, 0x50], [0, 5, 3, 0, 0], [0, 0x1C, 0x22, 0x41, 0], [0, 0x41, 0x22, 0x1C, 0], [0x14, 8, 0x3E, 8, 0x14], [8, 8, 0x3E, 8, 8],
    [0, 0x50, 0x30, 0, 0], [8, 8, 8, 8, 8], [0, 0x60, 0x60, 0, 0], [0x20, 0x10, 8, 4, 2], [0x3E, 0x51, 0x49, 0x45, 0x3E], [0, 0x42, 0x7F, 0x40, 0],
    [0x42, 0x61, 0x51, 0x49, 0x46], [0x21, 0x41, 0x45, 0x4B, 0x31], [0x18, 0x14, 0x12, 0x7F, 0x10], [0x27, 0x45, 0x45, 0x45, 0x39], [0x3C, 0x4A, 0x49, 0x49, 0x30], [1, 0x71, 9, 5, 3],
    [0x36, 0x49, 0x49, 0x49, 0x36], [6, 0x49, 0x49, 0x29, 0x1E], [0, 0x36, 0x36, 0, 0], [0, 0x56, 0x36, 0, 0], [8, 0x14, 0x22, 0x41, 0], [0x14, 0x14, 0x14, 0x14, 0x14],
    [0, 0x41, 0x22, 0x14, 8], [2, 1, 0x51, 9, 6], [0x32, 0x49, 0x79, 0x41, 0x3E], [0x7E, 0x11, 0x11, 0x11, 0x7E], [0x7F, 0x49, 0x49, 0x49, 0x36], [0x3E, 0x41, 0x41, 0x41, 0x22],
    [0x7F, 0x41, 0x41, 0x22, 0x1C], [0x7F, 0x49, 0x49, 0x49, 0x41], [0x7F, 9, 9, 9, 1], [0x3E, 0x41, 0x49, 0x49, 0x7A], [0x7F, 8, 8, 8, 0x7F], [0, 0x41, 0x7F, 0x41, 0],
    [0x20, 0x40, 0x41, 0x3F, 1], [0x7F, 8, 0x14, 0x22, 0x41], [0x7F, 0x40, 0x40, 0x40, 0x40], [0x7F, 2, 0xC, 2, 0x7F], [0x7F, 4, 8, 0x10, 0x7F], [0x3E, 0x41, 0x41, 0x41, 0x3E],
    [0x7F, 9, 9, 9, 6], [0x3E, 0x41, 0x51, 0x21, 0x5E], [0x7F, 9, 0x19, 0x29, 0x46], [0x46, 0x49, 0x49, 0x49, 0x31], [1, 1, 0x7F, 1, 1], [0x3F, 0x40, 0x40, 0x40, 0x3F],
    [0x1F, 0x20, 0x40, 0x20, 0x1F], [0x3F, 0x40, 0x38, 0x40, 0x3F], [0x63, 0x14, 8, 0x14, 0x63], [7, 8, 0x70, 8, 7], [0x61, 0x51, 0x49, 0x45, 0x43], [0, 0x7F, 0x41, 0x41, 0],
    [2, 4, 8, 0x10, 0x20], [0, 0x41, 0x41, 0x7F, 0], [4, 2, 1, 2, 4], [0x40, 0x40, 0x40, 0x40, 0x40], [0, 1, 2, 4, 0], [0x20, 0x54, 0x54, 0x54, 0x78],
    [0x7F, 0x48, 0x44, 0x44, 0x38], [0x38, 0x44, 0x44, 0x44, 0x20], [0x38, 0x44, 0x44, 0x48, 0x7F], [0x38, 0x54, 0x54, 0x54, 0x18], [8, 0x7E, 9, 1, 2], [0xC, 0x52, 0x52, 0x52, 0x3E],
    [0x7F, 8, 4, 4, 0x78], [0, 0x44, 0x7D, 0x40, 0], [0x20, 0x40, 0x44, 0x3D, 0], [0x7F, 0x10, 0x28, 0x44, 0], [0, 0x41, 0x7F, 0x40, 0], [0x7C, 4, 0x18, 4, 0x78],
    [0x7C, 8, 4, 4, 0x78], [0x38, 0x44, 0x44, 0x44, 0x38], [0x7C, 0x14, 0x14, 0x14, 8], [8, 0x14, 0x14, 0x18, 0x7C], [0x7C, 8, 4, 4, 8], [0x48, 0x54, 0x54, 0x54, 0x20],
    [4, 0x3F, 0x44, 0x40, 0x20], [0x3C, 0x40, 0x40, 0x20, 0x7C], [0x1C, 0x20, 0x40, 0x20, 0x1C], [0x3C, 0x40, 0x30, 0x40, 0x3C], [0x44, 0x28, 0x10, 0x28, 0x44], [0xC, 0x50, 0x50, 0x50, 0x3C],
    [0x44, 0x64, 0x54, 0x4C, 0x44], [0, 8, 0x36, 0x41, 0], [0, 0, 0x7F, 0, 0], [0, 0x41, 0x36, 8, 0], [0x10, 8, 8, 0x10, 8],
];

/// Colonnes d'un caractère ASCII (OSScreen de la Wii U).
pub fn glyph(c: u8) -> [u8; 5] {
    GLYPHS[(c.clamp(0x20, 0x7E) - 0x20) as usize]
}

/// Lettre de base d'un caractère accentué.
fn base(c: u8) -> u8 {
    match c {
        0xC0..=0xC6 => b'A',
        0xC7 => b'C',
        0xC8..=0xCB => b'E',
        0xCC..=0xCF => b'I',
        0xD0 => b'D',
        0xD1 => b'N',
        0xD2..=0xD6 | 0xD8 => b'O',
        0xD7 => b'x',
        0xD9..=0xDC => b'U',
        0xDD => b'Y',
        0xDF => b's',
        0xE0..=0xE6 => b'a',
        0xE7 => b'c',
        0xE8..=0xEB => b'e',
        0xEC..=0xEF => b'i',
        0xF1 => b'n',
        0xF0 | 0xF2..=0xF6 | 0xF8 => b'o',
        0xF9..=0xFC => b'u',
        0xFD | 0xFF => b'y',
        0xA1 => b'!',
        0xBF => b'?',
        0x20..=0x7E => c,
        _ => b' ',
    }
}

const COLS: usize = 21;
const ROWS: usize = 11;
const CELL: usize = 24;
const W: usize = 512;
const H: usize = CELL * ROWS;

/// Police décompressée (planche à 2 bits par point, en blocs de 8 × 8).
fn font() -> Vec<u8> {
    let n = 0x100 - 0x20;
    let widths = 48;
    let image = (widths + n + 31) & !31;
    let full = W * H / 2;
    let mut o = vec![0u8; image + full / 2];
    let mut p16 = |i: usize, v: usize| o[2 * i..2 * i + 2].copy_from_slice(&(v as u16).to_be_bytes());
    for (i, v) in [1, 0x20, 0xFF, 0x3F, 21, 3, CELL, CELL, CELL, CELL].into_iter().enumerate() {
        p16(i, v);
    }
    o[20..24].copy_from_slice(&(full as u32).to_be_bytes());
    let mut p16 = |i: usize, v: usize| o[2 * i..2 * i + 2].copy_from_slice(&(v as u16).to_be_bytes());
    for (i, v) in [0, COLS, ROWS, W, H, widths].into_iter().enumerate() {
        p16(12 + i, v);
    }
    o[36..40].copy_from_slice(&(image as u32).to_be_bytes());
    o[40..44].copy_from_slice(&(full as u32).to_be_bytes());
    // c0 à c3 : niveaux des quatre valeurs.
    o[44..48].copy_from_slice(&[0, 0x55, 0xAA, 0xFF]);
    let mut px = |x: usize, y: usize| {
        let (bx, by) = (x / 8, y / 8);
        let i = (by * (W / 8) + bx) * 64 + (y & 7) * 8 + (x & 7);
        o[image + i / 4] |= 3 << (6 - 2 * (i & 3));
    };
    for k in 0..n {
        let g = &GLYPHS[base(0x20 + k as u8) as usize - 0x20];
        let (cx, cy) = (k % COLS * CELL, k / COLS * CELL);
        for (x, col) in g.iter().enumerate() {
            for y in 0..7 {
                if col >> y & 1 != 0 {
                    for a in 0..6 {
                        px(cx + 1 + 2 * x + a % 2, cy + 1 + 3 * y + a / 2);
                    }
                }
            }
        }
    }
    o[widths..widths + n].fill(13);
    o
}

/// Compression Yay0 (répétitions courtes cherchées dans les 64 derniers octets).
fn yay0(d: &[u8]) -> Vec<u8> {
    let (mut bits, mut links, mut chunks) = (Vec::new(), Vec::new(), Vec::new());
    let mut i = 0;
    while i < d.len() {
        let (mut best, mut dist) = (0, 0);
        for k in 1..=i.min(64) {
            let n = (0..273.min(d.len() - i)).take_while(|&j| d[i + j] == d[i + j - k]).count();
            if n > best {
                (best, dist) = (n, k);
            }
        }
        if best >= 3 {
            bits.push(false);
            let w = (dist - 1) as u16;
            if best >= 18 {
                links.extend_from_slice(&w.to_be_bytes());
                chunks.push((best - 18) as u8);
            } else {
                links.extend_from_slice(&(w | ((best - 2) as u16) << 12).to_be_bytes());
            }
            i += best;
        } else {
            bits.push(true);
            chunks.push(d[i]);
            i += 1;
        }
    }
    let mut mask = Vec::new();
    for c in bits.chunks(32) {
        let w = c.iter().enumerate().fold(0u32, |w, (j, &b)| w | (b as u32) << (31 - j));
        mask.extend_from_slice(&w.to_be_bytes());
    }
    let mut o = b"Yay0".to_vec();
    o.extend_from_slice(&(d.len() as u32).to_be_bytes());
    o.extend_from_slice(&(16 + mask.len() as u32).to_be_bytes());
    o.extend_from_slice(&((16 + mask.len() + links.len()) as u32).to_be_bytes());
    o.extend_from_slice(&mask);
    o.extend_from_slice(&links);
    o.extend_from_slice(&chunks);
    o
}

/// Adresse de la police latine dans la ROM.
pub const ADDR: u32 = 0x1F_CF00;

pub fn rom() -> Vec<u8> {
    yay0(&font())
}

#[cfg(test)]
mod tests {
    #[test]
    fn compression() {
        let f = super::font();
        let c = super::yay0(&f);
        assert!(c.len() <= 0x3000, "{}", c.len());
        let be = |o: usize| u32::from_be_bytes(c[o..o + 4].try_into().unwrap()) as usize;
        let (n, mut l, mut k) = (be(4), be(8), be(12));
        let (m, mut bit, mut out) = (16, 0, Vec::new());
        while out.len() < n {
            if c[m + bit / 8] >> (7 - bit % 8) & 1 != 0 {
                out.push(c[k]);
                k += 1;
            } else {
                let w = (c[l] as usize) << 8 | c[l + 1] as usize;
                l += 2;
                let mut cnt = w >> 12;
                if cnt == 0 {
                    cnt = c[k] as usize + 18;
                    k += 1;
                } else {
                    cnt += 2;
                }
                for _ in 0..cnt {
                    out.push(out[out.len() - (w & 0xFFF) - 1]);
                }
            }
            bit += 1;
        }
        assert!(out == f);
    }
}
