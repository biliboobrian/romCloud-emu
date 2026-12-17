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
    match Gpu::new(None, o) {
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
        // Un motif sur quatre pris dans une courte liste : les mêmes reviennent d'une scène à l'autre, avec
        // une mémoire parfois changée (motifs gardés en cache par le processeur).
        let (w8, h, src, mode) = if r.one_in(4) {
            let i = r.below(8);
            (2 + i as i32 % 3, 8 + i as i32 * 3, 0x1_0000 + i * 0x2000, i as u16 % 6)
        } else {
            (w8, h, src, mode)
        };
        let pmod = pmod & !0x38 | mode << 3;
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
        if kind != 1 && r.one_in(4) {
            // Côtés parcourus un point par rang ou par colonne : trapèze, ou rectangle tourné d'un quart.
            let (w, h, m, n) = (r.range(0, ext), r.range(0, ext), r.range(-ext, ext), r.range(-ext, ext));
            let (m, n) = (m.clamp(-h, h), n.clamp(-h, h));
            p = [(cx, cy), (cx + w, cy), (cx + w + m, cy + h), (cx + n, cy + h)];
            if r.one_in(2) {
                p = p.map(|q| (cx + q.1 - cy, cy + q.0 - cx));
            }
            if r.one_in(3) {
                p.reverse();
            }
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
            // Parfois une liste vide juste après : les pages changées ne doivent pas être oubliées.
            if r.one_in(2) {
                for v in [&mut a, &mut b] {
                    v.vram[0] = 0x80;
                    v.vram[1] = 0;
                    v.draw();
                }
            }
        }
        let (tvmr, fbcr) = if modes { ([0, 0, 1, 3][r.below(4) as usize], if r.one_in(3) { 8 | (r.below(2) as u16) << 2 } else { 0 }) } else { (0, 0) };
        let (sw, sh) = if tvmr == 1 { (704, 240) } else if tvmr == 3 { (512, 480) } else { ([320, 352][r.below(2) as usize], [224, 240, 256][r.below(3) as usize] * if fbcr != 0 { 2 } else { 1 }) };
        for v in [&mut a, &mut b] {
            v.tvmr = tvmr;
            v.fbcr = fbcr;
        }
        // Image de départ : parfois effacée, parfois écrite par le programme.
        let er = if r.one_in(2) { (0, (44 << 9) | 255) } else { ((r.below(20) as u16) << 9 | r.below(100) as u16, (r.below(70) as u16) << 9 | r.below(400) as u16) };
        match r.below(4) {
            0 => {
                for v in [&mut a, &mut b] {
                    v.ewdr = 0x8000 | s as u16;
                    v.ewlr = er.0;
                    v.ewrr = er.1;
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

/// Banc, à la demande : empreinte de l'image fine et temps de dessin du VDP1 aux échelles 1 à 4, pour
/// comparer deux versions du programme. `... saturn::gpu::tests::banc -- --ignored --nocapture`
#[test]
#[ignore]
fn banc() {
    for k in 1..=4u32 {
        let Some(g) = gpu_with(&Opts::default()) else { return };
        let mut v = Vdp1::new();
        v.gpu = Some(g);
        {
            let Vdp1 { gpu, fb, .. } = &mut v;
            gpu.as_mut().unwrap().set_scale(k, fb);
        }
        let mut r = Rng(0xBA2C_5EED);
        fill_vram(&mut r, &mut v);
        let (mut hash, mut time) = (0xCBF2_9CE4_8422_2325u64, [0.0f64; 2]);
        for s in 0..80 {
            let wild = s % 2 == 0;
            scene(&mut r, &mut v, 60, wild, 352, 240);
            for pass in 0..4 {
                v.draw();
                let i = v.shown ^ 1;
                let g = v.gpu.as_mut().unwrap();
                let t = std::time::Instant::now();
                g.submit();
                let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
                time[wild as usize] += t.elapsed().as_secs_f64();
                if pass == 0 {
                    let dst = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: g.fb[i].size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                    let mut enc = g.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(&g.fb[i], 0, &dst, 0, dst.size());
                    g.queue.submit([enc.finish()]);
                    dst.slice(..).map_async(wgpu::MapMode::Read, |_| {});
                    let _ = g.device.poll(wgpu::PollType::wait_indefinitely());
                    for x in bytemuck::cast_slice::<u8, u32>(&dst.slice(..).get_mapped_range().unwrap()) {
                        hash = (hash ^ *x as u64).wrapping_mul(0x0100_0000_01B3);
                    }
                }
            }
        }
        eprintln!("échelle {k} : empreinte {hash:016X}, {:.3} ms par scène simple, {:.3} par grande scène", time[0] * 1e3 / 160.0, time[1] * 1e3 / 160.0);
    }
}

// --- VDP2 ---

use crate::saturn::vdp2::{Vdp2, MAX_W};

/// Registres au hasard (champs utiles gardés dans leurs bornes), mémoire, couleurs et image du VDP1 ; les
/// deux VDP2 composent les mêmes lignes. Rend le nombre de scènes différentes.
pub fn run_vdp2(o: &Opts, seed: u64, scenes: usize, sprites: bool) -> Option<usize> {
    let g = gpu_with(o)?;
    let (mut va, mut vb) = (Vdp1::new(), Vdp1::new());
    vb.gpu = Some(g);
    let (mut a, mut b) = (Vdp2::new(), Vdp2::new());
    let mut r = Rng(seed);
    let mut failed = 0;
    let mut shot = Vec::new();
    for s in 0..scenes {
        // Mémoire : tout la première fois, puis des morceaux.
        let spans = if s == 0 { vec![(0u32, 0x8_0000u32)] } else { (0..3).map(|_| (r.below(0x7_0000) & !3, 0x4000 + (r.below(0x8000) & !3))).collect() };
        for (at, n) in spans {
            let dense = r.one_in(2);
            for o in (at..at + n).step_by(4) {
                let x = r.next() ^ r.next() << 16;
                let v = if dense { x } else { x & r.next() & (r.next() | r.next() << 16) };
                a.write_vram(o, v, 4, &mut va);
                b.write_vram(o, v, 4, &mut vb);
            }
        }
        for o in (0..0x1000).step_by(2) {
            if s == 0 || r.one_in(4) {
                let v = r.next() & 0xFFFF;
                a.write_cram(o, v, 2, &mut va);
                b.write_cram(o, v, 2, &mut vb);
            }
        }
        let mut regs = [0u16; 144];
        for (i, x) in regs.iter_mut().enumerate() {
            *x = r.next() as u16;
            // Un champ sur trois laissé à zéro : états simples aussi.
            if i >= 0x10 && r.one_in(3) {
                *x = 0;
            }
        }
        let double = r.one_in(5);
        regs[0] = 0x8000 | (r.below(4) as u16) | (r.below(3) as u16) << 4 | if double { 0xC0 } else { 0 } | if r.one_in(10) { 0x100 } else { 0 };
        if r.one_in(15) {
            regs[0] &= 0x7FFF;
        }
        regs[7] = (r.below(3) as u16) << 12 | if r.one_in(4) { 0x8000 } else { 0 };
        // Plans allumés, priorités non nulles le plus souvent.
        regs[0x10] = r.next() as u16 & [0x1F3F, 0x0F0F, 0x001F, 0x0030, 0x003F][r.below(5) as usize];
        for i in 0x78..0x7F {
            regs[i] = r.next() as u16 & 0x0707;
            if r.one_in(2) {
                regs[i] |= 0x0101 << r.below(3);
            }
        }
        if sprites {
            // Série des sprites : tous les types, priorités non nulles, peu de plans devant.
            regs[0x70] = r.next() as u16;
            regs[0x71] = r.next() as u16;
            regs[0x10] &= 0x0F03;
            for i in 0x78..0x7C {
                regs[i] |= 0x0101 << r.below(3);
            }
            regs[0x76] = r.next() as u16;
        }
        // Mosaïque rare, fenêtres dans l'écran.
        if !r.one_in(4) {
            regs[0x11] = 0;
        }
        for k in 0..2 {
            let (x0, y0) = (r.below(600) as u16, r.below(200) as u16);
            regs[0x60 + 4 * k] = x0;
            regs[0x61 + 4 * k] = y0;
            regs[0x62 + 4 * k] = x0 + r.below(500) as u16;
            regs[0x63 + 4 * k] = y0 + r.below(200) as u16;
            if !r.one_in(3) {
                regs[0x6C + 2 * k] &= 0x7FFF;
            }
        }
        for v in [&mut a, &mut b] {
            for (i, x) in regs.iter().enumerate() {
                v.write_reg(i * 2, *x);
            }
        }
        // Image du VDP1.
        let tvm = if sprites { [0u16, 0, 0, 1][r.below(4) as usize] } else { [0u16, 0, 0, 1, 2, 3][r.below(6) as usize] };
        let die = double && r.one_in(2);
        let fb = va.shown ^ 1;
        let sparse = !sprites && r.one_in(2);
        for w in 0..0x2_0000u32 {
            if s == 0 || w >> 11 & 3 == s as u32 & 3 {
                let x = r.next();
                // Série des sprites : codes d'ombre (couleur nulle ou maximale moins un) fréquents.
                let v = if sparse && x >> 20 & 3 != 0 {
                    0
                } else if sprites && x >> 20 & 7 == 0 {
                    x as u16 & 0xF800 | [0, 0x7FE, 0x3FE, 0x1FE, 0xFE, 0x7E, 0x3E, 0][(x >> 24 & 7) as usize]
                } else {
                    x as u16
                };
                va.fb[fb][w as usize] = v;
                vb.fb_write(w * 2, (v >> 8) as u8);
                vb.fb_write(w * 2 + 1, v as u8);
            }
        }
        let h = a.height();
        for field in 0..if double { 2 } else { 1 } {
            a.field = field;
            b.field = field;
            for y in 0..h {
                // Registres changés en cours d'image, et mémoire écrite (lignes en attente dessinées avant).
                if r.one_in(40) {
                    let (i, x) = (0x38 + r.below(0x10) as usize, r.next() as u16 & 0x7FF);
                    a.write_reg(i * 2, x);
                    b.write_reg(i * 2, x);
                }
                if r.one_in(60) {
                    let (o, x) = (r.below(0x8_0000) & !3, r.next());
                    a.write_vram(o, x, 4, &mut va);
                    b.write_vram(o, x, 4, &mut vb);
                }
                a.line(y, fb, tvm, die);
                b.line(y, fb, tvm, die);
            }
            a.flush(&mut va);
            b.flush(&mut vb);
        }
        let g = vb.gpu.as_mut().unwrap();
        g.present(&mut shot);
        let (w, hh) = a.size;
        let mut bad = 0;
        for y in 0..hh.min(shot.len() / w.max(1)) {
            for x in 0..w {
                let (p, q) = (a.frame[y * MAX_W + x], shot[y * w + x]);
                if p != q {
                    if bad < 4 {
                        eprintln!("scène {s} ({w} × {hh}, TVM {tvm}) : point ({x}, {y}) : logiciel {p:08X}, processeur graphique {q:08X}");
                    }
                    bad += 1;
                }
            }
        }
        if std::env::var_os("SATURN_TEST_LOG").is_some() {
            let mut seen = std::collections::HashSet::new();
            seen.extend(shot.iter().copied());
            eprintln!("scène {s} : {w} × {hh}, TVM {tvm}, plans {:04X}, {} couleurs, {} points relus", regs[0x10], seen.len(), shot.len());
        }
        if bad != 0 || g.out_size() != (w, hh) || shot.len() != w * hh {
            eprintln!("scène {s} : {bad} points différents, registres {:04X?}", &regs[..0x20]);
            failed += 1;
        }
    }
    Some(failed)
}

#[test]
fn vdp2_scenes() {
    if let Some(bad) = run_vdp2(&Opts::default(), 0x5A7_0000_2222, 60, false) {
        assert_eq!(bad, 0);
    }
}

#[test]
fn vdp2_sprites() {
    if let Some(bad) = run_vdp2(&Opts::default(), 0x0051_7E50_0003, 80, true) {
        assert_eq!(bad, 0);
    }
}

/// Les mêmes scènes avec les plans calculés par le processeur (puces mobiles), sur la même puce.
#[test]
fn vdp2_mixed() {
    let o = Opts { mixed: Some(true), ..Default::default() };
    if let Some(bad) = run_vdp2(&o, 0x5A7_0000_2222, 60, false) {
        assert_eq!(bad, 0);
        assert_eq!(run_vdp2(&o, 0x0051_7E50_0003, 80, true), Some(0));
        assert_eq!(run_vdp2(&o, 0x3A11_7E50_0009, 80, false), Some(0));
    }
}

/// Fautes volontaires dans les nuanceurs (texte remplacé, sources intactes) : chacune doit être vue par au
/// moins une série. À lancer à la demande : `cargo test --release --lib saturn::gpu::tests::faults -- --ignored --nocapture`.
#[test]
#[ignore]
fn faults() {
    let (s1, s2) = (include_str!("vdp1.wgsl"), include_str!("vdp2.wgsl"));
    let list: [(&str, u8, &str, &str); 16] = [
        ("point doublé du mauvais côté", 1, "let before = (sg.x == sg.y) == xmaj;", "let before = (sg.x == sg.y) != xmaj;"),
        ("recherche des lignes trop étroite", 1, "select(1.5, 2.5, aa) * mmax + 8.0", "0.3 * mmax"),
        ("demi-transparence sans la retenue", 1, "(old & c & 0x421u)", "0u"),
        ("suite du rang dessinée après le deuxième code de fin", 1, "(f & F_ENDS) != 0u && x >= dat[dat[h + 5u] + v]", "false"),
        ("ombrage : pas calculé après le produit", 1, "div3(gb - ga, i32(line_n)) * jt", "(gb - ga) * jt / i32(line_n)"),
        ("trame inversée", 1, "((nx ^ ny) & 1) != 0", "((nx ^ ny) & 1) == 0"),
        ("pas du motif arrondi autrement", 1, "let ustep = (w << 16u) / (line_n + 1u)", "let ustep = (w << 16u) / max(line_n, 1u)"),
        ("découpe utilisateur : bord droit exclu", 1, "nx <= c1.x", "nx < c1.x"),
        ("effacement : un rang de trop", 1, "floor_div(wi - x3, rw) + 1", "floor_div(wi - x3, rw)"),
        ("mélange : proportion décalée", 2, "let p = 31u - r;", "let p = 32u - r;"),
        ("sprites : bit d'ombre du type 2 ignoré", 2, "let sd = kind >= 2u && kind <= 7u;", "let sd = kind >= 3u && kind <= 7u;"),
        ("rotation : produit sans le signe", 2, "    if a < 0 {\n        p.y -= b.x;\n    }", ""),
        ("fenêtre : bord droit exclu", 2, "x <= min(xe, LWD - 1u)", "x < min(xe, LWD - 1u)"),
        ("mosaïque ignorée sur les plans défilants", 2, "let xm = select(x, x - x % ms, ((mos >> i) & 1u) != 0u);", "let xm = x;"),
        ("cellule : retournement vertical ignoré", 2, "let fy = select(fy0, 7u - fy0, vf);", "let fy = fy0;"),
        ("décalage de couleur sur 8 bits", 2, "let o1 = bitcast<i32>(reg(ob + 2u) << 23u) >> 23u;", "let o1 = bitcast<i32>(reg(ob + 2u) << 24u) >> 24u;"),
    ];
    let mut missed = 0;
    for (name, which, from, to) in list {
        let src = if which == 1 { s1 } else { s2 };
        assert!(src.contains(from), "{name} : texte absent");
        let mut o = Opts::default();
        if which == 1 {
            o.v1 = Some(src.replacen(from, to, 1));
        } else {
            o.v2 = Some(src.replacen(from, to, 1));
        }
        let Some(a) = run_vdp1(&o, 0x1234_5678_9ABC, 40, false, false) else { return };
        let b = run_vdp1(&o, 0xFEED_0000_BEEF, 40, true, false).unwrap();
        let c = run_vdp1(&o, 0x0BAD_CAFE_0001, 40, true, true).unwrap();
        let d = run_vdp2(&o, 0x5A7_0000_2222, 60, false).unwrap();
        let e = run_vdp2(&o, 0x0051_7E50_0003, 80, true).unwrap();
        println!("FAUTE {name} : vdp1_scenes {a}/40, vdp1_wild {b}/40, vdp1_modes {c}/40, vdp2_scenes {d}/60, vdp2_sprites {e}/80");
        if a + b + c + d + e == 0 {
            missed += 1;
        }
    }
    assert_eq!(missed, 0);
}

/// Échelle k : des sprites droits non agrandis (sans ombrage) donnent des blocs de k × k points égaux ;
/// l'image ramenée à la taille de la console doit donc être celle du logiciel, mot pour mot. Vérifie les
/// sommets élargis, les découpes, les tuiles, l'effacement et la relecture à l'échelle k.
#[test]
fn vdp1_scale() {
    for k in [2, 3, 4] {
        let Some((mut a, mut b)) = pair(&Opts::default()) else { return };
        {
            let Vdp1 { gpu, fb, .. } = &mut b;
            gpu.as_mut().unwrap().set_scale(k, fb);
            if gpu.as_ref().unwrap().k != k {
                eprintln!("échelle {k} refusée par le processeur graphique");
                continue;
            }
        }
        let mut r = Rng(0x5CA1_E000 + k as u64);
        for s in 0..12 {
            fill_vram(&mut r, &mut a);
            let mut at = 0;
            put(&mut a, at, &[9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 351, 239]);
            at += 0x20;
            for _ in 0..50 {
                let mode = r.below(8) as u16;
                let mut pmod = [0u16, 0, 1, 2, 3][r.below(5) as usize] | mode << 3 | (r.below(4) as u16) << 6;
                if r.one_in(4) {
                    pmod |= 0x100;
                }
                let color = if mode == 1 { 0x800 + r.below(0x400) as u16 } else { r.next() as u16 };
                let (w8, h) = (r.range(1, 6), r.range(1, 50));
                let src = if r.one_in(2) { 0x6_0000 + r.below(0xC000) } else { 0x4000 + r.below(0x7_0000) } & !7;
                let c = |x: i32| (x & 0x1FFF) as u16;
                put(&mut a, at, &[(r.below(4) as u16) << 4, 0, pmod, color, (src >> 3) as u16, (w8 as u16) << 8 | h as u16, c(r.range(-30, 350)), c(r.range(-30, 240))]);
                at += 0x20;
            }
            put(&mut a, at, &[0x8000]);
            b.vram.copy_from_slice(&a.vram);
            for v in [&mut a, &mut b] {
                v.ewdr = 0x8000 | s as u16;
                v.ewlr = 0;
                v.ewrr = (44 << 9) | 255;
                v.shown ^= 1;
                v.end_display();
                v.shown ^= 1;
                v.draw();
            }
            let bad = compare(&a, &mut b, &format!("échelle {k}, scène {s}"));
            assert_eq!((bad, a.busy), (0, b.busy), "échelle {k}, scène {s}");
        }
    }
}
