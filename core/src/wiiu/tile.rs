//! Rangement des surfaces de la puce Latte (famille R700) : linéaire, microtuiles 8 × 8, macrotuiles (2 canaux,
//! 4 banques, entrelacement de 256 octets) ; tailles et alignements.

const PIPES: u32 = 2;
const BANKS: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub struct Layout {
    pub mode: u32,
    /// Bits par élément (bloc pour les formats compressés).
    pub bpp: u32,
    /// Éléments par ligne et lignes, alignement compris.
    pub pitch: u32,
    pub height: u32,
    /// Microtuiles d'une surface de profondeur.
    pub depth: bool,
    /// Canal (bit 0) et banque (bits 1 et 2) ajoutés.
    pub swizzle: u32,
}

pub fn thickness(mode: u32) -> u32 {
    match mode {
        3 | 7 | 11 | 13 | 15 => 4,
        _ => 1,
    }
}
pub fn is_macro(mode: u32) -> bool {
    (4..16).contains(&mode)
}
/// Macrotuile : largeur et hauteur en éléments.
fn macro_dim(mode: u32) -> (u32, u32) {
    match mode {
        5 | 9 => (16, 32),
        6 | 10 => (8, 64),
        _ => (32, 16),
    }
}

/// Rang d'un élément dans sa microtuile.
fn pixel_index(x: u32, y: u32, z: u32, l: &Layout) -> u32 {
    let b = |v: u32, i: u32| v >> i & 1;
    let (x0, x1, x2, y0, y1, y2) = (b(x, 0), b(x, 1), b(x, 2), b(y, 0), b(y, 1), b(y, 2));
    let o: [u32; 6] = if thickness(l.mode) > 1 {
        return x0 | y0 << 1 | b(z, 0) << 2 | x1 << 3 | y1 << 4 | b(z, 1) << 5 | x2 << 6 | y2 << 7;
    } else if l.depth {
        [x0, y0, x1, y1, x2, y2]
    } else {
        match l.bpp {
            8 => [x0, x1, x2, y1, y0, y2],
            16 => [x0, x1, x2, y0, y1, y2],
            64 => [x0, y0, x1, x2, y1, y2],
            128 => [y0, x0, x1, x2, y1, y2],
            _ => [x0, x1, y0, x2, y1, y2],
        }
    };
    o.iter().enumerate().map(|(i, v)| v << i).sum()
}

/// Largeur d'une alternance de banques (modes 2B et 3B).
fn bank_swap_width(l: &Layout) -> u32 {
    let bytes = 8 * l.bpp;
    let t = thickness(l.mode);
    let (mw, mh) = macro_dim(l.mode);
    let _ = mw;
    let swap_tiles = (256u32 >> 1).div_euclid(l.bpp.max(1)).max(1);
    let swap_width = swap_tiles * 8 * BANKS;
    let height_bytes = mh.min(8 * PIPES) * t * l.bpp / 8;
    let swap_max = PIPES * BANKS * 2048 / height_bytes.max(1);
    let swap_min = 256 * 8 * BANKS / bytes.max(1);
    let mut w = swap_max.min(swap_min.max(swap_width));
    while w >= 2 * l.pitch && w > 1 {
        w >>= 1;
    }
    w.max(1)
}

/// Décalage en octets d'un élément.
pub fn offset(l: &Layout, x: u32, y: u32, slice: u32) -> u32 {
    let bytes = |n: u64| (n * l.bpp as u64 / 8) as u32;
    let t = thickness(l.mode);
    match l.mode {
        0 | 1 | 16 => bytes((slice as u64 * l.height as u64 + y as u64) * l.pitch as u64 + x as u64),
        2 | 3 => {
            let tile = (y >> 3) * (l.pitch >> 3) + (x >> 3);
            bytes((slice / t) as u64 * (l.pitch * l.height * t) as u64 + (tile * 64 * t + pixel_index(x & 7, y & 7, slice & (t - 1), l)) as u64)
        }
        _ => {
            let elem = pixel_index(x & 7, y & 7, slice & (t - 1), l) * l.bpp / 8;
            let mut pipe = (y >> 3 ^ x >> 3) & 1;
            let mut bank = (y / (16 * PIPES) ^ x >> 3) & 1 | ((y / (8 * PIPES) ^ x >> 4) & 1) << 1;
            let rot = if l.mode >= 12 { 1 } else { PIPES * ((BANKS >> 1) - 1) };
            let bp = (pipe + PIPES * bank) ^ (l.swizzle + slice / t * rot);
            let bp = bp % (PIPES * BANKS);
            pipe = bp % PIPES;
            bank = bp / PIPES;
            let (mw, mh) = macro_dim(l.mode);
            let slice_off = bytes((slice / t) as u64 * (l.pitch * l.height * t) as u64);
            let tile_bytes = bytes((t * mw * mh) as u64);
            let mx = x / mw;
            let mo = (mx + l.pitch / mw * (y / mh)) * tile_bytes;
            if matches!(l.mode, 8..=11 | 14 | 15) {
                bank ^= [0, 1, 3, 2][(mw * mx / bank_swap_width(l)) as usize & 3];
            }
            let total = elem + ((mo + slice_off) >> 3);
            bank << 9 | pipe << 8 | total & 255 | (total & !255) << 3
        }
    }
}

/// Alignements d'une surface : (lignes d'éléments, hauteur, adresse).
pub fn alignments(mode: u32, bpp: u32) -> (u32, u32, u32) {
    let b = bpp.max(1);
    let t = thickness(mode);
    match mode {
        0 | 1 | 16 => (64.max(2048 / b), 1, 256),
        2 | 3 => (8.max(256 / b / t), 8, 256),
        _ => {
            let (mw, mh) = macro_dim(mode);
            let p = mw.max(mw * (256 / b / (8 * t)));
            let bytes = |w: u32| (t * w * mh * bpp).div_ceil(8);
            (p, mh, bytes(mw).max(bytes(p)).max(256))
        }
    }
}

/// Mode d'un niveau de mipmap (les petits niveaux passent en microtuiles).
pub fn level_mode(mode: u32, bpp: u32, level: u32, w: u32, h: u32, slices: u32) -> u32 {
    if level == 0 || !is_macro(mode) && mode != 3 {
        return mode;
    }
    // Modes à banques alternées ramenés au mode simple.
    let mut m = match mode {
        8..=11 => mode - 4,
        14 | 15 => mode - 2,
        _ => mode,
    };
    let (w, h) = (w.next_power_of_two(), h.next_power_of_two());
    for _ in 0..2 {
        let t = thickness(m);
        let micro = (bpp * 64 * t).div_ceil(8);
        let f = if micro < 256 { 256 / micro } else { 1 };
        if is_macro(m) {
            let (mw, mh) = macro_dim(m);
            if w < f * mw || h < mh {
                m = if t > 1 { 3 } else { 2 };
            }
        }
        if t > 1 && slices.next_power_of_two() < 4 {
            m = match m {
                3 => 2,
                7 => 4,
                13 => 12,
                _ => m,
            };
        }
    }
    m
}

/// Un niveau : mode, rangement, taille en octets, alignement.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub l: Layout,
    pub size: u32,
    pub align: u32,
    /// Éléments utiles.
    pub w: u32,
    pub h: u32,
}

/// Niveau d'une surface : `block` taille des blocs (1 ou 4), `w` × `h` × `slices` texels du niveau 0.
#[allow(clippy::too_many_arguments)]
pub fn level(mode: u32, bpp: u32, block: u32, w: u32, h: u32, slices: u32, volume: bool, lvl: u32, depth: bool) -> Level {
    let at = |v: u32| if lvl == 0 { v } else { (v >> lvl).max(1) };
    let up = |v: u32| if lvl == 0 { v } else { v.next_power_of_two() };
    let (lw, lh) = (at(w), at(h));
    let n = if volume { up(at(slices)) } else { slices };
    let (bw, bh) = (up(lw).div_ceil(block), up(lh).div_ceil(block));
    let m = level_mode(mode, bpp, lvl, bw, bh, n);
    let (pa, ha, ba) = alignments(m, bpp);
    let (pitch, height) = (bw.max(1).next_multiple_of(pa), bh.max(1).next_multiple_of(ha));
    let n = n.next_multiple_of(thickness(m));
    Level { l: Layout { mode: m, bpp, pitch, height, depth, swizzle: 0 }, size: (pitch as u64 * height as u64 * n as u64 * bpp as u64 / 8) as u32, align: ba, w: lw.div_ceil(block), h: lh.div_ceil(block) }
}

/// Copie d'une image entre la mémoire (rangée selon `l`) et un tableau linéaire de `w` × `h` éléments.
pub fn copy(mem: *mut u8, room: u32, l: &Layout, slice: u32, w: u32, h: u32, lin: &mut [u8], to_mem: bool) {
    let n = (l.bpp / 8) as usize;
    let row = w as usize * n;
    for y in 0..h {
        let line = &mut lin[y as usize * row..][..row];
        let linear = matches!(l.mode, 0 | 1 | 16);
        if linear {
            let o = offset(l, 0, y, slice);
            if o as usize + row <= room as usize {
                // SAFETY : borné par `room`.
                let m = unsafe { std::slice::from_raw_parts_mut(mem.add(o as usize), row) };
                if to_mem {
                    m.copy_from_slice(line);
                } else {
                    line.copy_from_slice(m);
                }
            }
            continue;
        }
        // Une ligne de microtuile : 8 éléments dont les décalages relatifs ne dépendent que de y et de la tuile.
        let t = thickness(l.mode);
        let idx: [usize; 8] = std::array::from_fn(|x| pixel_index(x as u32, y & 7, slice & (t - 1), l) as usize * n);
        let mut x = 0;
        while x < w {
            let k = 8.min(w - x) as usize;
            if l.mode < 4 || l.bpp * 64 * t <= 2048 {
                // La microtuile tient dans 256 octets contigus ou est contiguë : base commune.
                let base = offset(l, x & !7, y & !7, slice & !(t - 1)) as usize - pixel_index(0, 0, 0, l) as usize * n;
                for (i, &o) in idx.iter().enumerate().take(k) {
                    let a = base + o;
                    if a + n <= room as usize {
                        let p = &mut line[(x as usize + i) * n..][..n];
                        // SAFETY : borné par `room`.
                        unsafe {
                            if to_mem {
                                std::ptr::copy_nonoverlapping(p.as_ptr(), mem.add(a), n);
                            } else {
                                std::ptr::copy_nonoverlapping(mem.add(a), p.as_mut_ptr(), n);
                            }
                        }
                    }
                }
            } else {
                for i in 0..k {
                    let a = offset(l, x + i as u32, y, slice) as usize;
                    if a + n <= room as usize {
                        let p = &mut line[(x as usize + i) * n..][..n];
                        // SAFETY : borné par `room`.
                        unsafe {
                            if to_mem {
                                std::ptr::copy_nonoverlapping(p.as_ptr(), mem.add(a), n);
                            } else {
                                std::ptr::copy_nonoverlapping(mem.add(a), p.as_mut_ptr(), n);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Chaque mode est une bijection sur la surface, et `copy` suit `offset` dans les deux sens.
    #[test]
    fn bijections() {
        let mut n = 0;
        for mode in 1..16 {
            for bpp in [8, 16, 32, 64, 128] {
                for depth in [false, true] {
                    let t = thickness(mode);
                    let (pa, ha, _) = alignments(mode, bpp);
                    let (pitch, height) = (128u32.next_multiple_of(pa), 64u32.next_multiple_of(ha));
                    for swizzle in [0, 5] {
                        let l = Layout { mode, bpp, pitch, height, depth, swizzle };
                        let total = (pitch * height * 2 * t * bpp / 8) as usize;
                        let mut seen = vec![false; total];
                        for s in 0..2 * t {
                            for y in 0..height {
                                for x in 0..pitch {
                                    let o = offset(&l, x, y, s) as usize;
                                    assert!(o + bpp as usize / 8 <= total, "{l:?} {x} {y} {s} {o}");
                                    for b in 0..bpp as usize / 8 {
                                        assert!(!seen[o + b], "{l:?} {x},{y},{s}");
                                        seen[o + b] = true;
                                    }
                                }
                            }
                        }
                        let mut mem: Vec<u8> = (0..total).map(|i| (i * 7 + i / 251) as u8).collect();
                        let k = bpp as usize / 8;
                        let mut lin = vec![0u8; (pitch * height) as usize * k];
                        let s = t;
                        copy(mem.as_mut_ptr(), total as u32, &l, s, pitch, height, &mut lin, false);
                        for y in 0..height {
                            for x in 0..pitch {
                                let o = offset(&l, x, y, s) as usize;
                                let i = (y * pitch + x) as usize * k;
                                assert_eq!(&lin[i..i + k], &mem[o..o + k], "{l:?} {x} {y}");
                            }
                        }
                        let before = mem.clone();
                        for v in &mut lin {
                            *v = !*v;
                        }
                        copy(mem.as_mut_ptr(), total as u32, &l, s, pitch, height, &mut lin, true);
                        for y in (0..height).step_by(3) {
                            let o = offset(&l, 5, y, s) as usize;
                            assert_eq!(mem[o], !before[o]);
                        }
                        n += 1;
                    }
                }
            }
        }
        eprintln!("{n} rangements");
    }
    /// Valeurs tirées des formules publiées (macrotuile 32 × 16 à 32 bits : 2 Ko, banques et canaux).
    #[test]
    fn valeurs() {
        let l = Layout { mode: 4, bpp: 32, pitch: 64, height: 32, depth: false, swizzle: 0 };
        // Microtuile voisine en x : autre canal et autre banque ; en y : autre canal.
        assert_eq!((offset(&l, 0, 0, 0), offset(&l, 1, 0, 0), offset(&l, 0, 1, 0), offset(&l, 8, 0, 0), offset(&l, 0, 8, 0)), (0, 4, 16, 0x300, 0x100));
        assert_eq!(offset(&l, 16, 0, 0), 2 << 9);
        // Tranche suivante d'un tableau : banque décalée de la rotation (2 : une banque).
        assert_eq!(offset(&l, 0, 0, 1), 64 * 32 * 4 | 1 << 9);
        assert_eq!(alignments(4, 32), (32, 16, 2048));
        assert_eq!(alignments(4, 8), (128, 16, 2048));
        assert_eq!(alignments(1, 32), (64, 1, 256));
        let m = level(4, 32, 1, 256, 256, 1, false, 4, false);
        assert_eq!((m.l.mode, m.l.pitch, m.l.height, m.size), (2, 16, 16, 1024));
    }
}
