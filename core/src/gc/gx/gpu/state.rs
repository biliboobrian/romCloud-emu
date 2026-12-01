//! Réglages d'un dessin, tirés des registres BP : programme (`Key`), constantes, textures, découpe.
use std::sync::Arc;

use super::super::tex::{Cache, Texture};
use super::super::{EFB_H, EFB_W};
use super::shader::*;

/// Mots des constantes (structure U de lib.wgsl).
pub const UW: usize = 152;
/// Tailles des textures ; agrandissement de l'image (1/k et k).
pub const U_TEXI: usize = 64;
pub const U_FOGF: usize = 128;

#[derive(Clone)]
pub enum TexRef {
    Cpu(Arc<Texture>),
    /// Copie de l'EFB gardée sur le processeur graphique : numéro, taille native.
    Copy(u64, u32, u32),
}
impl PartialEq for TexRef {
    fn eq(&self, o: &TexRef) -> bool {
        match (self, o) {
            (TexRef::Cpu(a), TexRef::Cpu(b)) => Arc::ptr_eq(a, b),
            (TexRef::Copy(a, ..), TexRef::Copy(b, ..)) => a == b,
            _ => false,
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct GState {
    pub key: Key,
    /// Constantes ; `texi.z` (agrandissement de chaque texture) et `fogf` z et w complétés par le fil de dessin.
    pub u: [u32; UW],
    pub units: [Option<TexRef>; 8],
    /// Modes de répétition de chaque unité.
    pub wraps: [u8; 8],
    pub scissor: [i32; 4],
    pub off: [f32; 2],
    pub cull: u32,
    pub line: f32,
    pub point: f32,
    pub zfreeze: bool,
    /// Test de profondeur permis avant le programme (boîte englobante suivie : il doit alors l'être).
    pub zbefore: bool,
    pub ssize: [[f32; 2]; 8],
}

/// Texture demandée en mémoire vive : unité, adresse, largeur, hauteur, format, niveaux ; rend la copie de l'EFB à
/// employer, s'il y en a une.
pub trait Copies {
    fn find(&mut self, a: u32, w: u32, h: u32, f: u32, levels: usize, ram: &mut [u8], cache: &mut Cache) -> Option<TexRef>;
}

/// Ce que sait faire le processeur graphique (choisit la façon d'écrire).
#[derive(Clone, Copy)]
pub struct Caps {
    pub dual: bool,
    pub early: bool,
    pub bbox: bool,
    /// Profondeur hors bornes ramenée aux bornes, pixel par pixel (plan gelé).
    pub clamp: bool,
    /// Filtrage calculé et mélange exact (essais).
    pub exact_tex: bool,
    pub exact_blend: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn build(bp: &[u32; 256], regs: &[[i16; 4]; 4], konst: &[[i16; 4]; 4], cache: &mut Cache, tmem: &[u8], ram: &mut [u8], caps: &Caps, copies: &mut dyn Copies) -> GState {
    let tk = super::super::tev::Key::new(bp);
    let n = tk.n as usize;
    let ngen = (bp[0] & 15).min(8) as usize;
    let nchan = (bp[0] >> 4 & 7).min(2) as usize;
    let nind = (bp[0] >> 16 & 7) as usize;
    let cl = |c: u32| c.min(ngen.saturating_sub(1) as u32);
    let mut key: Key = [0; KW];
    let mut used = 0u8;
    let mut any = false;
    for i in 0..n {
        let o = bp[0x28 + i / 2] >> (12 * (i & 1));
        let s = tk.s[i];
        let on = o >> 6 & 1;
        if on != 0 {
            used |= 1 << (o & 7);
        }
        let ind = bp[0x10 + i] & 0x1F_FFFF;
        any |= ind != 0 && nind > 0;
        let map = if on != 0 { o & 7 } else { 0 };
        key[4 * i] = s.color & 0xFF_FFFF;
        key[4 * i + 1] = s.alpha & 0xFF_FFF0;
        key[4 * i + 2] = s.chan as u32 | (s.kc as u32) << 3 | (s.ka as u32) << 8 | on << 13 | map << 14 | cl(o >> 3 & 7) << 17 | (s.rs as u32) << 20;
        key[4 * i + 3] = ind | (s.ts as u32) << 21;
    }
    if !any {
        for i in 0..n {
            key[4 * i + 3] &= !0x1F_FFFF;
        }
    }
    if any {
        for i in 0..nind.min(4) {
            let r = bp[0x27] >> (6 * i);
            used |= 1 << (r & 7);
            key[G_IREF] |= (r & 7 | cl(r >> 3 & 7) << 3) << (6 * i);
        }
    }
    key[G_TEV] = n as u32 | (tk.alpha.0 as u32) << 5 | (tk.alpha.1 as u32) << 8 | (tk.alpha.2 as u32) << 11 | if any { (nind.min(4) as u32) << 13 | 1 << 16 } else { 0 };
    key[G_LAYOUT] = nchan as u32 | (ngen as u32) << 2 | if caps.exact_tex { L_EXACT } else { 0 };
    let mut u = [0u32; UW];
    for q in 0..4 {
        for j in 0..4 {
            u[4 * q + j] = regs[q][j] as i32 as u32;
            u[16 + 4 * q + j] = konst[q][j] as i32 as u32;
        }
    }
    let f3 = bp[0xF3];
    u[32] = f3 & 255;
    u[33] = f3 >> 8 & 255;
    u[34] = bp[0x42] & 255;
    u[35] = bp[0xF4] & 0xFF_FFFF;
    let s11 = |x: u32| (x << 21) as i32 >> 21;
    for k in 0..3 {
        let mut sh = 0;
        for c in 0..3 {
            let v = bp[6 + 3 * k + c];
            u[36 + 8 * k + c] = s11(v & 0x7FF) as u32;
            u[40 + 8 * k + c] = s11(v >> 11 & 0x7FF) as u32;
            sh |= (v >> 22 & 3) << (2 * c);
        }
        u[39 + 8 * k] = sh;
    }
    u[60] = bp[0x25];
    u[61] = bp[0x26];
    let (texi, lodi) = (U_TEXI, 96);
    let mut units: [Option<TexRef>; 8] = Default::default();
    let mut wraps = [0u8; 8];
    for i in 0..8 {
        if used >> i & 1 == 0 {
            continue;
        }
        let b = |r: usize| if i < 4 { bp[0x80 + r + i] } else { bp[0xA0 + r + i - 4] };
        let (m0, m1, im0, im1, im2, im3, tl) = (b(0), b(4), b(8), b(12), b(16), b(20), b(24));
        let (w, h, f) = ((im0 & 0x3FF) as usize + 1, (im0 >> 10 & 0x3FF) as usize + 1, im0 >> 20 & 15);
        let levels = if m0 >> 5 & 3 != 0 { (((m1 >> 8 & 255) as usize).div_ceil(16) + 1).min(w.max(h).ilog2() as usize + 1) } else { 1 };
        let toff = ((tl & 0x3FF) << 9) as usize & 0xF_FFFF;
        let pal = match f {
            8 => 32,
            9 => 512,
            10 => 32768,
            _ => 0,
        };
        let pal = &tmem[toff..(toff + pal).min(tmem.len())];
        let r = if im1 >> 21 & 1 != 0 {
            let (e, o) = (((im1 & 0x7FFF) << 5) as usize, ((im2 & 0x7FFF) << 5) as usize);
            let odd = if f == 6 { Some(&tmem[o..]) } else { None };
            TexRef::Cpu(cache.get(i, 0xF000_0000 | e as u32, &tmem[e..], odd, w, h, f, levels, pal, tl >> 10 & 3))
        } else {
            let a = (im3 << 5) as usize & 0x01FF_FFE0;
            match copies.find(a as u32, w as u32, h as u32, f, levels, ram, cache) {
                Some(r) => r,
                None => TexRef::Cpu(cache.get(i, a as u32, ram.get(a..).unwrap_or(&[]), None, w, h, f, levels, pal, tl >> 10 & 3)),
            }
        };
        let n = match &r {
            TexRef::Cpu(t) => t.levels.len(),
            TexRef::Copy(..) => 1,
        };
        key[G_UNITS] |= unit_mode(m0 >> 4 & 1 != 0, m0 >> 5 & 7, n) << (4 * i);
        u[texi + 4 * i] = (w as f32).to_bits();
        u[texi + 4 * i + 1] = (h as f32).to_bits();
        u[texi + 4 * i + 3] = ((n - 1) as f32).to_bits();
        u[lodi + 4 * i] = ((m0 >> 9) as u8 as i8 as i32 / 2) as u32;
        u[lodi + 4 * i + 1] = m1 & 255;
        u[lodi + 4 * i + 2] = m1 >> 8 & 255;
        let wm = |m: u32| if m == 3 { 0 } else { m };
        wraps[i] = (wm(m0 & 3) | wm(m0 >> 2 & 3) << 2) as u8;
        u[lodi + 4 * i + 3] = wraps[i] as u32;
        units[i] = Some(r);
    }
    // Brouillard.
    let fp = |v: u32| (v >> 19 & 1) << 31 | (v >> 11 & 255) << 23 | (v & 0x7FF) << 12;
    let kind = bp[0xF1] >> 21 & 7;
    if kind != 0 {
        let range = bp[0xE8] >> 10 & 1;
        key[G_FOG] = kind | (bp[0xF1] >> 20 & 1) << 3 | range << 4;
        u[128] = fp(bp[0xEE]);
        u[129] = fp(bp[0xF1]);
        u[132] = bp[0xEF] & 0xFF_FFFF;
        u[133] = (bp[0xF0] & 31).min(24);
        u[134] = ((bp[0xE8] & 0x3FF) as i32 - 342) as u32;
        let c = bp[0xF2];
        for j in 0..3 {
            u[136 + j] = c >> (16 - 8 * j) & 255;
        }
        if range != 0 {
            for i in 0..10 {
                u[140 + i] = bp[0xE9 + i / 2] >> (12 * (i & 1)) & 0xFFF;
            }
        }
    }
    let ztex = bp[0xF5] >> 2 & 3;
    key[G_FOG] |= ztex << 5 | if ztex != 0 { (bp[0xF5] & 3) << 7 } else { 0 };
    // Écriture.
    let (c0, c1, fmt) = (bp[0x41], bp[0x42], bp[0x43] & 7);
    let fmt = if fmt == 1 || fmt == 2 { fmt } else { 0 };
    let (wc, wa) = (c0 >> 3 & 1, if fmt == 1 { c0 >> 4 & 1 } else { 1 });
    let consta = c1 >> 8 & 1 != 0 && fmt == 1;
    let mut out = fmt | wc * O_WC | wa * O_WA | if consta { O_CONSTA } else { 0 };
    let exact = caps.exact_blend && wc | wa != 0;
    if c0 & 1 != 0 {
        out |= O_BLEND;
        if c0 >> 11 & 1 != 0 {
            out |= O_SUB;
            if exact {
                out |= O_DST;
            }
        } else {
            let (ks, kd) = (c0 >> 8 & 7, c0 >> 5 & 7);
            out |= ks << 11 | kd << 14;
            let src_alpha = matches!(ks, 4 | 5) || matches!(kd, 4 | 5);
            if exact {
                out |= O_DST;
            } else if src_alpha && (consta || fmt != 1) {
                if caps.dual {
                    out |= O_DUAL;
                } else if consta && wa != 0 && wc != 0 {
                    out |= O_DST;
                } else if consta && wa != 0 {
                    // Alpha seul, constant : le mélange de la couleur n'a pas d'effet.
                    out = fmt | wa * O_WA | O_CONSTA;
                } else {
                    // Pas d'alpha dans l'image : il n'est pas écrit, l'alpha calculé sert au mélange.
                    out &= !(O_WA | O_CONSTA);
                }
            }
        }
    } else if c0 & 2 != 0 && wc | wa != 0 {
        let op = c0 >> 12 & 15;
        if op != 3 {
            out |= O_LOGIC | op << 17 | if matches!(op, 0 | 12 | 15) && !exact { 0 } else { O_DST };
        }
    }
    if wc | wa == 0 {
        out = fmt;
    }
    key[G_OUT] = out;
    let zm = bp[0x40];
    let on = zm & 1 != 0;
    let early = bp[0x43] >> 6 & 1 != 0 && ztex == 0;
    let write = on && zm >> 4 & 1 != 0;
    let mut dp = 0;
    if on {
        dp |= D_ON | (zm >> 1 & 7) << 1 | if write { D_WRITE } else { 0 };
        // Profondeur écrite même si le test d'alpha rejette le pixel.
        if early && caps.early && write && !alpha_always(&key) {
            dp |= D_EARLY;
        }
    }
    key[G_DEPTH] = dp;
    let off = [((bp[0x59] & 0x3FF) << 1) as i32, ((bp[0x59] >> 10 & 0x3FF) << 1) as i32];
    let (tl, br) = (bp[0x20], bp[0x21]);
    let scissor = [
        ((tl >> 12 & 0x7FF) as i32 - off[0]).max(0),
        ((tl & 0x7FF) as i32 - off[1]).max(0),
        ((br >> 12 & 0x7FF) as i32 - off[0] + 1).min(EFB_W as i32),
        ((br & 0x7FF) as i32 - off[1] + 1).min(EFB_H as i32),
    ];
    GState {
        key,
        u,
        units,
        wraps,
        scissor,
        off: [off[0] as f32, off[1] as f32],
        cull: bp[0] >> 14 & 3,
        line: (bp[0x22] & 255) as f32 / 6.0,
        point: (bp[0x22] >> 8 & 255) as f32 / 6.0,
        zfreeze: bp[0] >> 19 & 1 != 0,
        zbefore: on && caps.early && ztex == 0 && (early || !write || alpha_always(&key)),
        ssize: std::array::from_fn(|i| [((bp[0x30 + 2 * i] & 0xFFFF) + 1) as f32, ((bp[0x31 + 2 * i] & 0xFFFF) + 1) as f32]),
    }
}
