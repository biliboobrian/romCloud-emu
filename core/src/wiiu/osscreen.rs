//! OSScreen : écrans texte de coreinit (RGBX, 1280 × 720 pour la TV, 896 × 480 dont 854 visibles pour le GamePad, deux
//! images alternées) et leur police.
use super::os::*;

/// Largeur d'une ligne en mémoire, largeur et hauteur visibles.
pub const DIM: [(u32, u32, u32); 2] = [(1280, 1280, 720), (896, 854, 480)];

#[derive(Default)]
pub struct Screen {
    pub buf: [u32; 2],
    /// Image en cours de dessin.
    back: [u32; 2],
    pub enabled: [bool; 2],
    /// Écrans basculés au moins une fois : OSScreen possède la sortie.
    pub active: [bool; 2],
}

fn size(k: usize) -> u32 {
    DIM[k].0 * DIM[k].2 * 4
}
/// Adresse de l'image montrée.
pub fn front(os: &Os, k: usize) -> Option<u32> {
    let s = &os.gx.screen;
    (s.active[k] && s.enabled[k] && s.buf[k] != 0).then(|| s.buf[k] + (s.back[k] ^ 1) * size(k))
}
fn put(os: &Os, k: usize, x: u32, y: u32, c: u32) {
    let (pitch, w, h) = DIM[k];
    if x < w && y < h {
        let s = &os.gx.screen;
        os.mem.w32(s.buf[k] + s.back[k] * size(k) + 4 * (y * pitch + x), c);
    }
}
/// Texte : cellules de 16 × 24 sur la TV (lettre 5 × 7 en points de 2 × 2,5), 12 × 24 sur le GamePad.
fn text(os: &Os, k: usize, col: u32, row: u32, s: &[u8]) {
    let (cw, ch) = if k == 0 { (16, 24) } else { (12, 24) };
    let (mut cx, mut cy) = (col * cw + if k == 0 { 48 } else { 24 }, row * ch + 8);
    for &c in s {
        if c == b'\n' {
            cx = col * cw + if k == 0 { 48 } else { 24 };
            cy += ch;
            continue;
        }
        if (0x20..0x7F).contains(&c) {
            let g = crate::gc::font::glyph(c);
            for y in 0..16u32 {
                for x in 0..10u32 {
                    let (gx, gy) = (x / 2, y * 7 / 16);
                    if g[gx as usize] >> gy & 1 != 0 {
                        put(os, k, cx + x, cy + y, 0xFFFF_FF00);
                    }
                }
            }
        }
        cx += cw;
    }
}

pub const TABLE: &[(&str, &str, Hle)] = &[
    ("coreinit", "OSScreenInit", |os| os.gx.screen = Screen::default()),
    ("coreinit", "OSScreenShutdown", |os| os.gx.screen = Screen::default()),
    ("coreinit", "OSScreenGetBufferSizeEx", |os| {
        let k = os.a(0) as usize & 1;
        os.ret(2 * size(k))
    }),
    ("coreinit", "OSScreenSetBufferEx", |os| {
        let (k, a) = (os.a(0) as usize & 1, os.a(1));
        os.gx.screen.buf[k] = a
    }),
    ("coreinit", "OSScreenEnableEx", |os| {
        let (k, e) = (os.a(0) as usize & 1, os.a(1) != 0);
        os.gx.screen.enabled[k] = e
    }),
    ("coreinit", "OSScreenClearBufferEx", |os| {
        let (k, c) = (os.a(0) as usize & 1, os.a(1));
        let a = os.gx.screen.buf[k] + os.gx.screen.back[k] * size(k);
        // Environ un octet par cycle sur la console.
        os.c().left -= size(k) as i32;
        for p in os.mem.bytes(a, size(k)).chunks_exact_mut(4) {
            p.copy_from_slice(&c.to_be_bytes());
        }
    }),
    ("coreinit", "OSScreenPutPixelEx", |os| {
        let (k, x, y, c) = (os.a(0) as usize & 1, os.a(1), os.a(2), os.a(3));
        put(os, k, x, y, c)
    }),
    ("coreinit", "OSScreenPutFontEx", |os| {
        let (k, c, r) = (os.a(0) as usize & 1, os.a(1), os.a(2));
        let s = os.mem.cstr(os.a(3));
        os.c().left -= 300 * s.len() as i32;
        text(os, k, c, r, &s)
    }),
    ("coreinit", "OSScreenFlipBuffersEx", |os| {
        let k = os.a(0) as usize & 1;
        os.gx.screen.back[k] ^= 1;
        os.gx.screen.active[k] = true
    }),
];
