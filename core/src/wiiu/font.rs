//! Police TrueType de remplacement pour celle de la console (absente) : les lettres 5 × 7 en contours carrés, rendue
//! par OSGetSharedData.

fn be16(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&(x as u16).to_be_bytes());
}
fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}

const CELL: i32 = 100;

/// Caractère dessiné pour un code (lettres accentuées : lettre de base).
fn shape(c: u32) -> u8 {
    match c {
        0x20..=0x7E => c as u8,
        0xC0..=0xC5 => b'A',
        0xC7 => b'C',
        0xC8..=0xCB => b'E',
        0xCC..=0xCF => b'I',
        0xD1 => b'N',
        0xD2..=0xD6 => b'O',
        0xD9..=0xDC => b'U',
        0xE0..=0xE5 => b'a',
        0xE7 => b'c',
        0xE8..=0xEB => b'e',
        0xEC..=0xEF => b'i',
        0xF1 => b'n',
        0xF2..=0xF6 => b'o',
        0xF9..=0xFC => b'u',
        0xFD | 0xFF => b'y',
        _ => b' ',
    }
}

/// Contours d'une lettre : un rectangle par suite horizontale de points.
fn outline(c: u8) -> Vec<u8> {
    let g = crate::gc::font::glyph(c);
    let mut r: Vec<[i32; 4]> = Vec::new();
    for y in 0..8 {
        let mut x = 0;
        while x < 5 {
            let on = |x: i32| x < 5 && g[x as usize] >> y & 1 != 0;
            if on(x) {
                let s = x;
                while on(x) {
                    x += 1;
                }
                // La ligne 6 repose sur la ligne de base.
                r.push([s * CELL + 50, (6 - y) * CELL, x * CELL + 50, (7 - y) * CELL]);
            } else {
                x += 1;
            }
        }
    }
    let mut o = Vec::new();
    if r.is_empty() {
        return o;
    }
    be16(&mut o, r.len() as i32);
    for v in [r.iter().map(|a| a[0]).min(), r.iter().map(|a| a[1]).min(), r.iter().map(|a| a[2]).max(), r.iter().map(|a| a[3]).max()] {
        be16(&mut o, v.unwrap());
    }
    for i in 0..r.len() as i32 {
        be16(&mut o, 4 * i + 3);
    }
    be16(&mut o, 0);
    // Points sur le contour, coordonnées sur 16 bits, sens des aiguilles d'une montre.
    o.resize(o.len() + 4 * r.len(), 1);
    let (mut px, mut py) = (0, 0);
    let pts: Vec<(i32, i32)> = r.iter().flat_map(|a| [(a[0], a[1]), (a[0], a[3]), (a[2], a[3]), (a[2], a[1])]).collect();
    for p in &pts {
        be16(&mut o, p.0 - px);
        px = p.0;
    }
    for p in &pts {
        be16(&mut o, p.1 - py);
        py = p.1;
    }
    while o.len() & 3 != 0 {
        o.push(0);
    }
    o
}

pub fn ttf() -> Vec<u8> {
    let codes: Vec<u32> = (0x20..=0x7E).chain(0xA0..=0xFF).collect();
    let n = codes.len() as i32 + 1;
    let (mut glyf, mut loca, mut hmtx) = (Vec::new(), Vec::new(), Vec::new());
    // Glyphe 0 : vide.
    be32(&mut loca, 0);
    be32(&mut loca, 0);
    be16(&mut hmtx, 600);
    be16(&mut hmtx, 0);
    let (mut points, mut contours) = (0, 0);
    for &c in &codes {
        let g = outline(shape(c));
        if g.len() > 2 {
            let k = i16::from_be_bytes([g[0], g[1]]) as i32;
            contours = contours.max(k);
            points = points.max(4 * k);
        }
        glyf.extend(g);
        be32(&mut loca, glyf.len() as u32);
        be16(&mut hmtx, 600);
        be16(&mut hmtx, 50);
    }
    let mut cmap = Vec::new();
    for v in [0, 1, 3, 1] {
        be16(&mut cmap, v);
    }
    be32(&mut cmap, 12);
    // Format 4 : deux plages et la fin ; le numéro de glyphe est le code plus un écart.
    let segs = [(0x20, 0x7E, 1 - 0x20), (0xA0, 0xFF, 96 - 0xA0), (0xFFFF, 0xFFFF, 1)];
    for v in [4, 16 + 8 * segs.len() as i32, 0, 2 * segs.len() as i32, 4, 1, 2] {
        be16(&mut cmap, v);
    }
    segs.iter().for_each(|s| be16(&mut cmap, s.1));
    be16(&mut cmap, 0);
    segs.iter().for_each(|s| be16(&mut cmap, s.0));
    segs.iter().for_each(|s| be16(&mut cmap, s.2));
    segs.iter().for_each(|_| be16(&mut cmap, 0));
    let mut head = Vec::new();
    for v in [0x0001_0000, 0x0001_0000, 0, 0x5F0F_3CF5] {
        be32(&mut head, v);
    }
    be16(&mut head, 3);
    be16(&mut head, 1000);
    head.resize(head.len() + 16, 0);
    for v in [0, -100, 600, 700, 0, 8, 2, 1, 0] {
        be16(&mut head, v);
    }
    let mut hhea = Vec::new();
    be32(&mut hhea, 0x0001_0000);
    for v in [800, -200, 100, 600, 0, 0, 600, 1, 0, 0, 0, 0, 0, 0, 0, n] {
        be16(&mut hhea, v);
    }
    let mut maxp = Vec::new();
    be32(&mut maxp, 0x0001_0000);
    for v in [n, points, contours, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0] {
        be16(&mut maxp, v);
    }
    let mut post = Vec::new();
    be32(&mut post, 0x0003_0000);
    post.resize(32, 0);
    let mut name = Vec::new();
    let s: Vec<u8> = "RomCloud".encode_utf16().flat_map(|c| c.to_be_bytes()).collect();
    for v in [0, 3, 6 + 36] {
        be16(&mut name, v);
    }
    for id in [1, 4, 6] {
        for v in [3, 1, 0x409, id, s.len() as i32, 0] {
            be16(&mut name, v);
        }
    }
    name.extend(s);
    let mut os2 = Vec::new();
    for v in [3, 600, 400, 5, 0, 650, 600, 0, 75, 650, 600, 0, 350, 50, 300, 0] {
        be16(&mut os2, v);
    }
    os2.resize(os2.len() + 10 + 16, 0);
    os2.extend_from_slice(b"RMCL");
    for v in [0x40, 0x20, 0xFF, 800, -200, 100, 800, 200] {
        be16(&mut os2, v);
    }
    be32(&mut os2, 1);
    be32(&mut os2, 0);
    for v in [500, 700, 0, 0x20, 1] {
        be16(&mut os2, v);
    }
    let tables: [(&[u8; 4], Vec<u8>); 10] = [(b"OS/2", os2), (b"cmap", cmap), (b"glyf", glyf), (b"head", head), (b"hhea", hhea), (b"hmtx", hmtx), (b"loca", loca), (b"maxp", maxp), (b"name", name), (b"post", post)];
    let mut f = Vec::new();
    be32(&mut f, 0x0001_0000);
    for v in [tables.len() as i32, 128, 3, 32] {
        be16(&mut f, v);
    }
    let mut at = 12 + 16 * tables.len();
    for (t, d) in &tables {
        f.extend_from_slice(*t);
        let sum = d.chunks(4).fold(0u32, |a, c| {
            let mut w = [0; 4];
            w[..c.len()].copy_from_slice(c);
            a.wrapping_add(u32::from_be_bytes(w))
        });
        be32(&mut f, sum);
        be32(&mut f, at as u32);
        be32(&mut f, d.len() as u32);
        at += d.len().next_multiple_of(4);
    }
    for (_, d) in &tables {
        f.extend_from_slice(d);
        while f.len() & 3 != 0 {
            f.push(0);
        }
    }
    f
}
