//! Scènes au hasard dessinées par le logiciel et par le processeur graphique, puis comparées. Tout est en
//! entiers des deux côtés : aucun écart n'est toléré à l'échelle 1. Sans processeur graphique, les essais
//! sont passés (message).
use super::*;
use crate::saturn::vdp1::Vdp1;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    pub fn range(&mut self, a: i32, b: i32) -> i32 {
        a + self.below((b - a + 1) as u32) as i32
    }
    pub fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
}

pub fn gpu_with(o: &Opts) -> Option<Box<Gpu>> {
    match Gpu::new(o) {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("essai passé, pas de processeur graphique : {e}");
            None
        }
    }
}

fn put(v: &mut Vdp1, at: usize, words: &[u16]) {
    for (i, w) in words.iter().enumerate() {
        v.vram[at + 2 * i..at + 2 * i + 2].copy_from_slice(&w.to_be_bytes());
    }
}

/// Mémoire du VDP1 : motifs (avec des points nuls et des codes de fin), tables de couleurs et d'ombrage.
pub fn fill_vram(r: &mut Rng, v: &mut Vdp1) {
    for a in 0x2000..0x8_0000 {
        let x = r.next();
        v.vram[a] = match x >> 8 & 15 {
            0 | 1 => 0,
            2 => 0xFF,
            3 => 0x7F,
            4 => 0xF0 | x as u8 & 15,
            _ => x as u8,
        };
    }
    // Zone sans code de fin ni point nul.
    for a in 0x6_0000..0x7_0000 {
        v.vram[a] = 0x11 + (r.next() % 0x6E) as u8 & 0x7E | 0x11;
    }
}

/// Liste de `n` commandes au hasard. `wild` : grandes coordonnées, formes tordues.
pub fn scene(r: &mut Rng, v: &mut Vdp1, n: usize, wild: bool, sw: i32, sh: i32) {
    let mut at = 0;
    put(v, at, &[9, 0, 0, 0, 0, 0, 0, 0, 0, 0, (sw - 1) as u16, (sh - 1) as u16]);
    at += 0x20;
    let (lx, ly) = if r.one_in(3) { (r.range(-20, 60), r.range(-20, 40)) } else { (0, 0) };
    put(v, at, &[10, 0, 0, 0, 0, 0, lx as u16, ly as u16]);
    at += 0x20;
    for _ in 0..n {
        if r.one_in(12) {
            let (x, y) = (r.range(0, sw - 40), r.range(0, sh - 40));
            put(v, at, &[8, 0, 0, 0, 0, 0, x as u16, y as u16, 0, 0, (x + r.range(0, 200)) as u16, (y + r.range(0, 150)) as u16]);
            at += 0x20;
            continue;
        }
        let kind = [0, 0, 1, 1, 2, 2, 2, 4, 4, 4, 5, 6, 6][r.below(13) as usize];
        let mut pmod = r.below(8) as u16;
        if r.one_in(3) {
            pmod &= 4;
        }
        if r.one_in(4) {
            pmod |= 0x100;
        }
        if r.one_in(25) {
            pmod |= 0x8000;
        }
        if r.one_in(2) {
            pmod |= 0x80;
        }
        if r.one_in(2) {
            pmod |= 0x40;
        }
        if r.one_in(4) {
            pmod |= 0x400 | (r.below(2) as u16) << 9;
        }
        let mode = r.below(8) as u16;
        pmod |= mode << 3;
        let ctrl = kind | (r.below(4) as u16) << 4 | if kind == 1 { [0, 0, 5, 6, 7, 9, 10, 11, 13, 14, 15][r.below(11) as usize] << 8 } else { 0 };
        let color = if mode == 1 { 0x800 + r.below(0x400) as u16 } else if kind >= 4 && r.one_in(2) { 0x8000 | r.next() as u16 } else { r.next() as u16 };
        let (w8, h) = (r.range(1, if wild { 12 } else { 6 }), r.range(1, if wild { 90 } else { 40 }));
        let bytes = (w8 * 8 * h * if mode < 2 { 1 } else if mode < 5 { 2 } else { 4 } / 2) as u32;
        let src = if r.one_in(3) { 0x6_0000 + r.below(0x1_0000 - bytes.min(0xF000)) } else { 0x4000 + r.below(0x7_0000) } & !7;
        let (cx, cy) = (r.range(-30, sw + 30), r.range(-30, sh + 30));
        let big = if wild { r.one_in(6) } else { r.one_in(40) };
        let ext = if big { if wild && r.one_in(8) { 3000 } else { 300 } } else { [4, 12, 30, 60][r.below(4) as usize] };
        let mut p: [(i32, i32); 4] = std::array::from_fn(|_| (0, 0));
        if kind == 1 || r.one_in(3) {
            // Rectangle, parfois retourné.
            let (w, h) = (r.range(0, ext), r.range(0, ext));
            p = [(cx, cy), (cx + w, cy), (cx + w, cy + h), (cx, cy + h)];
            if wild && r.one_in(6) {
                p.swap(0, 1);
                p.swap(2, 3);
            }
        } else {
            let (w, h) = (r.range(0, ext), r.range(0, ext));
            let j = (ext / 3).max(1);
            p = [(cx, cy), (cx + w, cy), (cx + w, cy + h), (cx, cy + h)];
            for q in &mut p {
                *q = (q.0 + r.range(-j, j), q.1 + r.range(-j, j));
            }
            // Triangle (deux sommets confondus) ou forme croisée.
            if r.one_in(4) {
                let i = r.below(4) as usize;
                p[i] = p[(i + 1) & 3];
            }
            if wild && r.one_in(8) {
                p.swap(1, 2);
            }
            let _ = (w, h);
        }
        let c = |x: i32| (x & 0x1FFF) as u16;
        let gt = 0x2000 + (r.below(0x200) as u16) * 8;
        let mut cmd = [ctrl, 0, pmod, color, (src >> 3) as u16, (w8 as u16) << 8 | h as u16, c(p[0].0), c(p[0].1), c(p[1].0), c(p[1].1), c(p[2].0), c(p[2].1), c(p[3].0), c(p[3].1), gt >> 3, 0];
        if kind == 1 && ctrl >> 8 != 0 {
            (cmd[8], cmd[9]) = (c(r.range(-10, ext)), c(r.range(-10, ext)));
        }
        put(v, at, &cmd);
        at += 0x20;
    }
    put(v, at, &[0x8000]);
}

/// Les deux images comparées mot à mot (l'image dessinée) ; rend le nombre de mots différents.
fn compare(a: &Vdp1, b: &mut Vdp1, what: &str) -> usize {
    let i = a.shown ^ 1;
    let Vdp1 { gpu, fb, .. } = b;
    let g = gpu.as_mut().unwrap();
    g.cpu(i, fb);
    let mut bad = 0;
    for (w, (x, y)) in a.fb[i].iter().zip(fb[i].iter()).enumerate() {
        if x != y {
            if bad < 6 {
                eprintln!("{what} : mot {w} ({}, {}) : logiciel {x:04X}, processeur graphique {y:04X}", w & 511, w >> 9);
            }
            bad += 1;
        }
    }
    bad
}

fn pair(o: &Opts) -> Option<(Vdp1, Vdp1)> {
    let g = gpu_with(o)?;
    let (a, mut b) = (Vdp1::new(), Vdp1::new());
    b.gpu = Some(g);
    Some((a, b))
}

/// Série de scènes : même image, même durée, même nombre de points ; rend le nombre de scènes différentes.
pub fn run_vdp1(o: &Opts, seed: u64, scenes: usize, wild: bool, modes: bool) -> Option<usize> {
    let (mut a, mut b) = pair(o)?;
    let mut r = Rng(seed);
    let mut failed = 0;
    for s in 0..scenes {
        if s % 4 == 0 {
            fill_vram(&mut r, &mut a);
            b.vram.copy_from_slice(&a.vram);
        }
        let (tvmr, fbcr) = if modes { ([0, 0, 1, 3][r.below(4) as usize], if r.one_in(3) { 8 | (r.below(2) as u16) << 2 } else { 0 }) } else { (0, 0) };
        let (sw, sh) = if tvmr == 1 { (704, 240) } else if tvmr == 3 { (512, 480) } else { ([320, 352][r.below(2) as usize], [224, 240, 256][r.below(3) as usize] * if fbcr != 0 { 2 } else { 1 }) };
        for v in [&mut a, &mut b] {
            v.tvmr = tvmr;
            v.fbcr = fbcr;
        }
        // Image de départ : parfois effacée, parfois écrite par le programme.
        match r.below(4) {
            0 => {
                for v in [&mut a, &mut b] {
                    v.ewdr = 0x8000 | s as u16;
                    v.ewlr = 0;
                    v.ewrr = (44 << 9) | 255;
                    v.shown ^= 1;
                    v.end_display();
                    v.shown ^= 1;
                }
            }
            1 => {
                for _ in 0..300 {
                    let (at, val) = (r.below(0x4_0000), r.next() as u8);
                    a.fb_write(at, val);
                    b.fb_write(at, val);
                }
            }
            _ => {}
        }
        let mut sub = Rng(r.next() as u64 | 1 << 40);
        scene(&mut sub, &mut a, 60, wild, sw, sh);
        b.vram.copy_from_slice(&a.vram);
        a.draw();
        b.draw();
        let bad = compare(&a, &mut b, &format!("scène {s} (TVMR {tvmr}, FBCR {fbcr})"));
        if bad != 0 || a.busy != b.busy || a.pixels != b.pixels {
            eprintln!("scène {s} : {bad} mots différents, durée {:?} et {:?}, points {} et {}", a.busy, b.busy, a.pixels, b.pixels);
            failed += 1;
        }
    }
    Some(failed)
}

#[test]
fn vdp1_scenes() {
    if let Some(bad) = run_vdp1(&Opts::default(), 0x1234_5678_9ABC, 40, false, false) {
        assert_eq!(bad, 0);
    }
}

#[test]
fn vdp1_wild() {
    if let Some(bad) = run_vdp1(&Opts::default(), 0xFEED_0000_BEEF, 40, true, false) {
        assert_eq!(bad, 0);
    }
}

#[test]
fn vdp1_modes() {
    if let Some(bad) = run_vdp1(&Opts::default(), 0x0BAD_CAFE_0001, 40, true, true) {
        assert_eq!(bad, 0);
    }
}
