//! Tracés : lecture des sommets, transformation, éclairage, découpe, surfaces, état du dessin.
use std::sync::Arc;

use super::{expand, f24, Ge};
use crate::psp::raster::{Kind, Prim, State, SV};

#[derive(Clone, Copy, Default, Debug)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub uv: [f32; 2],
    pub col: u32,
    pub w: [f32; 8],
}

/// Sommet transformé (espace de découpe).
#[derive(Clone, Copy, Default, Debug)]
pub struct TV {
    clip: [f32; 4],
    u: f32,
    v: f32,
    tq: f32,
    c: u32,
    s: u32,
    f: f32,
    /// Coordonnées d'écran directes.
    through: bool,
}

/// Passage du repère de découpe à l'écran.
struct Viewport {
    s: [f32; 3],
    t: [f32; 3],
    clamp: bool,
    ox: i32,
    oy: i32,
    tw: f32,
    th: f32,
}

impl Viewport {
    /// Position à l'écran, en seizièmes ; None si hors du repère.
    #[inline]
    fn screen(&self, t: &TV) -> Option<SV> {
        if t.through {
            let fx = |v: f32| (v * 16.0).floor() as i32;
            return Some(SV { x: fx(t.clip[0]), y: fx(t.clip[1]), z: t.clip[2], q: 1.0, u: t.u, v: t.v, c: t.c, s: t.s, f: t.f });
        }
        let q = 1.0 / t.clip[3];
        let x = t.clip[0] * q * self.s[0] + self.t[0];
        let y = t.clip[1] * q * self.s[1] + self.t[1];
        let mut z = t.clip[2] * q * self.s[2] + self.t[2];
        if !(-0.5..4096.0).contains(&x) || !(-0.5..4096.0).contains(&y) {
            return None;
        }
        if !(0.0..65536.0).contains(&z) {
            if !self.clamp {
                return None;
            }
            z = z.clamp(0.0, 65535.0);
        }
        let fx = |v: f32| (v * 16.0 + 0.375).floor() as i32;
        // Texture projetée : q de la texture compris.
        let tq = if t.tq == 1.0 { q } else { q * t.tq };
        Some(SV { x: fx(x) - self.ox, y: fx(y) - self.oy, z, q: tq, u: t.u * self.tw * q, v: t.v * self.th * q, c: t.c, s: t.s, f: t.f })
    }
}

/// Disposition d'un sommet en mémoire.
#[derive(Clone, Copy)]
pub struct Layout {
    w_off: u32,
    t_off: u32,
    c_off: u32,
    n_off: u32,
    p_off: u32,
    size: u32,
    wf: u32,
    wn: u32,
    tf: u32,
    cf: u32,
    nf: u32,
    pf: u32,
    morph: u32,
    through: bool,
}

impl Layout {
    pub fn new(t: u32) -> Layout {
        let (tf, cf, nf, pf, wf) = (t & 3, t >> 2 & 7, t >> 5 & 3, t >> 7 & 3, t >> 9 & 3);
        let wn = if wf != 0 { (t >> 14 & 7) + 1 } else { 0 };
        let sz = |f: u32| [0, 1, 2, 4][f as usize];
        let csz = match cf {
            4..=6 => 2,
            7 => 4,
            _ => 0,
        };
        let mut o = 0u32;
        let mut big = 1;
        let mut place = |s: u32, n: u32| -> u32 {
            if s == 0 || n == 0 {
                return 0;
            }
            o = o.div_ceil(s) * s;
            let a = o;
            o += s * n;
            big = big.max(s);
            a
        };
        let w_off = place(sz(wf), wn);
        let t_off = place(sz(tf), 2);
        let c_off = place(csz, 1);
        let n_off = place(sz(nf), 3);
        let p_off = place(sz(pf), 3);
        let size = o.div_ceil(big) * big;
        Layout { w_off, t_off, c_off, n_off, p_off, size, wf, wn, tf, cf, nf, pf, morph: (t >> 18 & 7) + 1, through: t >> 23 & 1 != 0 }
    }
    pub fn stride(&self) -> u32 {
        self.size * self.morph
    }
}

fn xform(m: &[f32], v: [f32; 3]) -> [f32; 3] {
    [m[0] * v[0] + m[3] * v[1] + m[6] * v[2] + m[9], m[1] * v[0] + m[4] * v[1] + m[7] * v[2] + m[10], m[2] * v[0] + m[5] * v[1] + m[8] * v[2] + m[11]]
}
fn rot(m: &[f32], v: [f32; 3]) -> [f32; 3] {
    [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2], m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}
fn rgb(c: u32) -> [f32; 3] {
    [(c & 255) as f32 / 255.0, (c >> 8 & 255) as f32 / 255.0, (c >> 16 & 255) as f32 / 255.0]
}
fn to_rgb(c: [f32; 3]) -> u32 {
    let f = |x: f32| (x.clamp(0.0, 1.0) * 255.0) as u32;
    f(c[0]) | f(c[1]) << 8 | f(c[2]) << 16
}

/// Tampons réutilisés d'un tracé à l'autre.
#[derive(Default)]
pub struct Bufs {
    v: Vec<Vertex>,
    tv: Vec<TV>,
    sv: Vec<Option<SV>>,
}

impl Ge {
    fn read_vertex(&self, l: &Layout, at: u32) -> Vertex {
        let mut out = self.read_one(l, at, l.morph <= 1);
        if l.morph > 1 {
            // Mélange des variantes du sommet.
            let mut acc = Vertex { w: out.w, ..Default::default() };
            let mut col = [0f32; 4];
            for i in 0..l.morph {
                let v = self.read_one(l, at.wrapping_add(i * l.size), false);
                let k = f24(self.c(0x2C + i as usize));
                for j in 0..3 {
                    acc.pos[j] += v.pos[j] * k;
                    acc.nrm[j] += v.nrm[j] * k;
                }
                for j in 0..2 {
                    acc.uv[j] += v.uv[j] * k;
                }
                for (j, c) in col.iter_mut().enumerate() {
                    *c += (v.col >> (8 * j) & 255) as f32 * k;
                }
            }
            acc.col = col.iter().enumerate().map(|(j, c)| (c.clamp(0.0, 255.0) as u32) << (8 * j)).sum();
            out = acc;
        }
        out
    }

    fn read_one(&self, l: &Layout, at: u32, _single: bool) -> Vertex {
        let m = &self.mem;
        let mut v = Vertex { col: u32::MAX, ..Default::default() };
        if l.wn > 0 {
            for i in 0..l.wn {
                v.w[i as usize] = match l.wf {
                    1 => m.r8(at + l.w_off + i) as f32 / 128.0,
                    2 => m.r16(at + l.w_off + 2 * i) as f32 / 32768.0,
                    _ => f32::from_bits(m.r32(at + l.w_off + 4 * i)),
                };
            }
        }
        match l.tf {
            1 => {
                let (a, b) = (m.r8(at + l.t_off) as f32, m.r8(at + l.t_off + 1) as f32);
                v.uv = if l.through { [a, b] } else { [a / 128.0, b / 128.0] };
            }
            2 => {
                let (a, b) = (m.r16(at + l.t_off) as f32, m.r16(at + l.t_off + 2) as f32);
                v.uv = if l.through { [a, b] } else { [a / 32768.0, b / 32768.0] };
            }
            3 => v.uv = [f32::from_bits(m.r32(at + l.t_off)), f32::from_bits(m.r32(at + l.t_off + 4))],
            _ => {}
        }
        match l.cf {
            4 => v.col = expand(m.r16(at + l.c_off) as u32, 0),
            5 => v.col = expand(m.r16(at + l.c_off) as u32, 1),
            6 => v.col = expand(m.r16(at + l.c_off) as u32, 2),
            7 => v.col = m.r32(at + l.c_off),
            _ => {}
        }
        for i in 0..3u32 {
            let k = i as usize;
            match l.nf {
                1 => v.nrm[k] = m.r8(at + l.n_off + i) as i8 as f32 / 128.0,
                2 => v.nrm[k] = m.r16(at + l.n_off + 2 * i) as i16 as f32 / 32768.0,
                3 => v.nrm[k] = f32::from_bits(m.r32(at + l.n_off + 4 * i)),
                _ => {}
            }
            match l.pf {
                1 => {
                    let x = m.r8(at + l.p_off + i);
                    v.pos[k] = if l.through {
                        if i == 2 {
                            x as f32
                        } else {
                            x as i8 as f32
                        }
                    } else {
                        x as i8 as f32 / 128.0
                    };
                }
                2 => {
                    let x = m.r16(at + l.p_off + 2 * i);
                    v.pos[k] = if l.through {
                        if i == 2 {
                            x as f32
                        } else {
                            x as i16 as f32
                        }
                    } else {
                        x as i16 as f32 / 32768.0
                    };
                }
                3 => v.pos[k] = f32::from_bits(m.r32(at + l.p_off + 4 * i)),
                _ => {}
            }
        }
        v
    }

    /// Indice du `i`-ème sommet.
    fn index(&self, t: u32, i: u32) -> u32 {
        match t >> 11 & 3 {
            0 => i,
            1 => self.mem.r8(self.iaddr.wrapping_add(i)) as u32,
            2 => self.mem.r16(self.iaddr.wrapping_add(2 * i)) as u32,
            _ => self.mem.r32(self.iaddr.wrapping_add(4 * i)),
        }
    }

    /// Sommet courant sans morphing ni formats rares, lu d'un pointeur vérifié.
    #[inline(always)]
    unsafe fn read_fast(l: &Layout, p: *const u8) -> Vertex {
        unsafe {
            let mut v = Vertex { col: u32::MAX, ..Default::default() };
            let f = |o: u32| (p.add(o as usize) as *const f32).read_unaligned();
            let h = |o: u32| (p.add(o as usize) as *const i16).read_unaligned();
            let b = |o: u32| *p.add(o as usize);
            for i in 0..l.wn {
                v.w[i as usize] = match l.wf {
                    1 => b(l.w_off + i) as f32 * (1.0 / 128.0),
                    2 => h(l.w_off + 2 * i) as u16 as f32 * (1.0 / 32768.0),
                    _ => f(l.w_off + 4 * i),
                };
            }
            match l.tf {
                1 => v.uv = [b(l.t_off) as f32 * (1.0 / 128.0), b(l.t_off + 1) as f32 * (1.0 / 128.0)],
                2 => v.uv = [h(l.t_off) as u16 as f32 * (1.0 / 32768.0), h(l.t_off + 2) as u16 as f32 * (1.0 / 32768.0)],
                3 => v.uv = [f(l.t_off), f(l.t_off + 4)],
                _ => {}
            }
            match l.cf {
                0..=3 => {}
                7 => v.col = (p.add(l.c_off as usize) as *const u32).read_unaligned(),
                k => v.col = expand(h(l.c_off) as u16 as u32, k - 4),
            }
            match l.nf {
                1 => v.nrm = [b(l.n_off) as i8 as f32 / 128.0, b(l.n_off + 1) as i8 as f32 / 128.0, b(l.n_off + 2) as i8 as f32 / 128.0],
                2 => v.nrm = [h(l.n_off) as f32 / 32768.0, h(l.n_off + 2) as f32 / 32768.0, h(l.n_off + 4) as f32 / 32768.0],
                3 => v.nrm = [f(l.n_off), f(l.n_off + 4), f(l.n_off + 8)],
                _ => {}
            }
            match l.pf {
                1 => v.pos = [b(l.p_off) as i8 as f32 / 128.0, b(l.p_off + 1) as i8 as f32 / 128.0, b(l.p_off + 2) as i8 as f32 / 128.0],
                2 => v.pos = [h(l.p_off) as f32 / 32768.0, h(l.p_off + 2) as f32 / 32768.0, h(l.p_off + 4) as f32 / 32768.0],
                3 => v.pos = [f(l.p_off), f(l.p_off + 4), f(l.p_off + 8)],
                _ => {}
            }
            v
        }
    }

    fn fetch(&mut self, n: u32) -> Vec<Vertex> {
        let t = self.c(0x12);
        let l = Layout::new(t);
        let st = l.stride();
        let base = self.vaddr;
        let mut v = std::mem::take(&mut self.bufs.v);
        v.clear();
        v.reserve(n as usize);
        let plain = !l.through && l.morph <= 1;
        if plain && t >> 11 & 3 != 0 {
            for i in 0..n {
                let at = base.wrapping_add(self.index(t, i).wrapping_mul(st));
                v.push(if self.mem.room(at) >= st {
                    // SAFETY : sommet entier en mémoire.
                    unsafe { Self::read_fast(&l, self.mem.ptr(at)) }
                } else {
                    self.read_vertex(&l, at)
                });
            }
        } else if plain && self.mem.room(base) >= n * st {
            let p = self.mem.ptr(base) as *const u8;
            for i in 0..n {
                // SAFETY : toute la plage est en mémoire.
                v.push(unsafe { Self::read_fast(&l, p.add((i * st) as usize)) });
            }
        } else {
            for i in 0..n {
                let k = self.index(t, i);
                v.push(self.read_vertex(&l, base.wrapping_add(k.wrapping_mul(st))));
            }
        }
        match t >> 11 & 3 {
            0 => self.vaddr = base.wrapping_add(n * st),
            k => self.iaddr = self.iaddr.wrapping_add(n << (k - 1)),
        }
        self.verts += n as u64;
        self.cost += n as u64 * 20;
        v
    }

    pub fn prim(&mut self, d: u32) {
        let (n, kind) = (d & 0xFFFF, d >> 16 & 7);
        if n == 0 {
            return;
        }
        self.prims += 1;
        let v = self.fetch(n);
        self.draw(kind, &v);
        self.bufs.v = v;
    }

    fn draw(&mut self, kind: u32, v: &[Vertex]) {
        let Some(st) = self.draw_state() else { return };
        let mut tv = std::mem::take(&mut self.bufs.tv);
        let mut sv = std::mem::take(&mut self.bufs.sv);
        tv.clear();
        sv.clear();
        let tr = Transform::new(self);
        tv.extend(v.iter().map(|x| tr.vertex(self, x)));
        let n = tv.len();
        // Triangles : chaque sommet passe une fois à l'écran (une bande s'en sert trois fois).
        if (3..=5).contains(&kind) {
            let vp = self.viewport(&st);
            sv.extend(tv.iter().map(|t| if t.through || t.clip[3] > 0.0 { vp.screen(t) } else { None }));
        }
        match kind {
            0 => {
                for p in &tv {
                    self.point(&st, p);
                }
            }
            1 => {
                for p in tv.chunks_exact(2) {
                    self.line(&st, &p[0], &p[1]);
                }
            }
            2 => {
                for i in 1..n {
                    self.line(&st, &tv[i - 1], &tv[i]);
                }
            }
            3 => {
                for (p, s) in tv.chunks_exact(3).zip(sv.chunks_exact(3)) {
                    self.tri(&st, [&p[0], &p[1], &p[2]], [&s[0], &s[1], &s[2]], 2, false);
                }
            }
            4 => {
                for i in 2..n {
                    self.tri(&st, [&tv[i - 2], &tv[i - 1], &tv[i]], [&sv[i - 2], &sv[i - 1], &sv[i]], 2, i & 1 != 0);
                }
            }
            5 => {
                for i in 2..n {
                    self.tri(&st, [&tv[0], &tv[i - 1], &tv[i]], [&sv[0], &sv[i - 1], &sv[i]], 2, false);
                }
            }
            6 => {
                for p in tv.chunks_exact(2) {
                    self.sprite(&st, &p[0], &p[1]);
                }
            }
            _ => {}
        }
        (self.bufs.tv, self.bufs.sv) = (tv, sv);
    }

    /// Repère de l'écran pour ce tracé.
    fn viewport(&self, st: &State) -> Viewport {
        let f = |i: usize| f32::from_bits(self.c(i) << 8);
        let (tw, th) = match &st.tex {
            Some(i) => (i.levels[0].w as f32, i.levels[0].h as f32),
            None => (1.0, 1.0),
        };
        Viewport { s: [f(0x42), f(0x43), f(0x44)], t: [f(0x45), f(0x46), f(0x47)], clamp: self.c(0x1C) & 1 != 0, ox: (self.c(0x4C) & 0xFFFF) as i32, oy: (self.c(0x4D) & 0xFFFF) as i32, tw, th }
    }
    fn screen(&self, st: &State, t: &TV) -> Option<SV> {
        self.viewport(st).screen(t)
    }

    fn lod(&self, st: &State, a: &SV, b: &SV, c: &SV) -> f32 {
        let Some(img) = &st.tex else { return 0.0 };
        let mode = self.c(0xC8);
        let bias = (mode >> 16 & 255) as i8 as f32 / 16.0;
        let auto = || {
            // Rapport des surfaces texture / écran.
            let uv = |v: &SV| (v.u / v.q, v.v / v.q);
            let (p, q, r) = (uv(a), uv(b), uv(c));
            let ta = ((q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)).abs();
            let sa = (((b.x - a.x) as f32 * (c.y - a.y) as f32 - (b.y - a.y) as f32 * (c.x - a.x) as f32) / 256.0).abs();
            if sa <= 0.0 || ta <= 0.0 {
                return 0.0;
            }
            0.5 * (ta / sa).log2()
        };
        // Un seul niveau et rien à ajouter : seul compte le signe, sans logarithme.
        if img.levels.len() == 1 && bias == 0.0 && !matches!(mode & 3, 1 | 2) {
            let uv = |v: &SV| (v.u / v.q, v.v / v.q);
            let (p, q, r) = (uv(a), uv(b), uv(c));
            let ta = ((q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)).abs();
            let sa = (((b.x - a.x) as f32 * (c.y - a.y) as f32 - (b.y - a.y) as f32 * (c.x - a.x) as f32) / 256.0).abs();
            return if !(sa <= 0.0 || ta <= 0.0) && ta / sa > 1.0 { 0.01 } else { -1.0 };
        }
        let l = match mode & 3 {
            1 => bias,
            2 => {
                let w = 1.0 / a.q;
                (1.0 + (f24(self.c(0xD0)) * w).max(1e-9).log2()) + bias
            }
            _ => auto() + bias,
        };
        if img.levels.len() == 1 {
            return if l > 0.0 { 0.01 } else { -1.0 };
        }
        l.min(img.levels.len() as f32 - 1.0)
    }

    fn tri(&mut self, st: &Arc<State>, v: [&TV; 3], at: [&Option<SV>; 3], prov: usize, odd: bool) {
        let flat = self.c(0x50) & 1 == 0;
        if v[0].through {
            let s = at.map(|s| s.unwrap());
            return self.emit_tri(st, s, flat, prov, odd);
        }
        // Découpe contre le plan proche (z = -w).
        let d = v.map(|t| t.clip[3] + t.clip[2]);
        let inside = d.map(|x| x >= 0.0);
        if inside.iter().all(|x| !x) || v.iter().all(|t| t.clip[3] <= 0.0) {
            return;
        }
        if inside.iter().all(|x| *x) && v.iter().all(|t| t.clip[3] > 0.0) {
            let (Some(a), Some(b), Some(c)) = (*at[0], *at[1], *at[2]) else { return };
            return self.emit_tri(st, [a, b, c], flat, prov, odd);
        }
        if self.c(0x1C) & 1 == 0 {
            return;
        }
        let mut poly: Vec<TV> = Vec::with_capacity(4);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if inside[i] {
                poly.push(*v[i]);
            }
            if inside[i] != inside[j] {
                let t = d[i] / (d[i] - d[j]);
                poly.push(lerp(v[i], v[j], t, flat.then_some(v[prov])));
            }
        }
        let s: Vec<SV> = poly.iter().filter(|t| t.clip[3] > 0.0).filter_map(|t| self.screen(st, t)).collect();
        if s.len() < poly.len() {
            return;
        }
        let pc = (v[prov].c, v[prov].s);
        for i in 2..s.len() {
            let mut t = [s[0], s[i - 1], s[i]];
            if flat {
                for x in t.iter_mut() {
                    (x.c, x.s) = pc;
                }
            }
            self.emit_tri(st, t, flat, 2, odd);
        }
    }

    fn emit_tri(&mut self, st: &Arc<State>, mut s: [SV; 3], flat: bool, prov: usize, odd: bool) {
        if self.c(0x1D) & 1 != 0 && !st.clear {
            let area = (s[1].x - s[0].x) as i64 * (s[2].y - s[0].y) as i64 - (s[1].y - s[0].y) as i64 * (s[2].x - s[0].x) as i64;
            let cw = (area > 0) != odd;
            // CULL : 1 garde les faces horaires, 0 les antihoraires.
            if cw != (self.c(0x9B) & 1 != 0) || area == 0 {
                return;
            }
        }
        if flat {
            let (c, sp) = (s[prov].c, s[prov].s);
            for v in s.iter_mut() {
                v.c = c;
                v.s = sp;
            }
        }
        if st.clear {
            let c = s[2].c;
            for v in s.iter_mut() {
                v.c = c;
                v.s = 0;
            }
        }
        let lod = if st.tex.is_some() { self.lod(st, &s[0], &s[1], &s[2]) } else { 0.0 };
        self.emit(st, Prim { kind: Kind::Tri, v: s, state: 0, flat, swap: false, lod });
    }

    fn sprite(&mut self, st: &Arc<State>, a: &TV, b: &TV) {
        if !a.through && (a.clip[3] <= 0.0 || b.clip[3] <= 0.0) {
            return;
        }
        let (Some(a), Some(mut b)) = (self.screen(st, a), self.screen(st, b)) else { return };
        if st.clear {
            b.s = 0;
        }
        // Coins dans l'autre diagonale : texture tournée d'un quart de tour.
        let swap = (a.x > b.x) != (a.y > b.y);
        let mut p = Prim { kind: Kind::Rect, v: [a, b, b], state: 0, flat: true, swap, lod: 0.0 };
        // Perspective : u et v des deux coins ramenés au même q.
        let (ka, kb) = (1.0 / p.v[0].q, 1.0 / p.v[1].q);
        p.v[0].u *= ka;
        p.v[0].v *= ka;
        p.v[1].u *= kb;
        p.v[1].v *= kb;
        p.v[0].q = 1.0;
        p.v[1].q = 1.0;
        if st.tex.is_some() {
            let c = SV { x: p.v[1].x, y: p.v[0].y, u: p.v[1].u, v: p.v[0].v, ..p.v[1] };
            p.lod = self.lod(st, &p.v[0], &p.v[1], &c);
        }
        self.emit(st, p);
    }

    fn line(&mut self, st: &Arc<State>, a: &TV, b: &TV) {
        if !a.through && (a.clip[3] <= 0.0 || b.clip[3] <= 0.0) {
            return;
        }
        let (Some(a), Some(b)) = (self.screen(st, a), self.screen(st, b)) else { return };
        let flat = self.c(0x50) & 1 == 0;
        self.emit(st, Prim { kind: Kind::Line, v: [a, b, b], state: 0, flat, swap: false, lod: 0.0 });
    }
    fn point(&mut self, st: &Arc<State>, a: &TV) {
        if !a.through && a.clip[3] <= 0.0 {
            return;
        }
        let Some(a) = self.screen(st, a) else { return };
        self.emit(st, Prim { kind: Kind::Point, v: [a, a, a], state: 0, flat: true, swap: false, lod: 0.0 });
    }

    /// Primitive remise au dessinateur ; avec le processeur graphique, le dessin logiciel ne tient que ses comptes.
    fn emit(&mut self, st: &Arc<State>, p: Prim) {
        if self.gpu.is_none() {
            return self.r.push(st, p);
        }
        self.r.count(st, &p);
        let cmd = self.prims;
        self.gpu.as_mut().unwrap().push(st, p, cmd);
    }

    /// État du dessin, refait si une commande l'a changé.
    fn draw_state(&mut self) -> Option<Arc<State>> {
        // Une texture peut avoir changé en mémoire depuis le dernier tracé.
        let textured = self.c(0x1E) & 1 != 0 && self.c(0xD3) & 1 == 0;
        if let Some(s) = &self.state {
            if s.through == (self.c(0x12) >> 23 & 1 != 0) {
                if !textured {
                    return Some(s.clone());
                }
                let s = s.clone();
                let img = self.texture(!self.soft_state);
                let same = match (&img, &s.tex) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                };
                if same {
                    return Some(s);
                }
            }
        }
        let through = self.c(0x12) >> 23 & 1 != 0;
        let on = |i: usize| self.c(i) & 1 != 0;
        let clear = on(0xD3);
        let cl = self.c(0xD3);
        let (r1, r2) = (self.c(0xD4), self.c(0xD5));
        let (g1, g2) = (self.c(0x15), self.c(0x16));
        // Région : taille x2, y2 à partir de x1, y1.
        let _ = (g1, g2);
        let sc = ((r1 & 0x3FF) as i32, (r1 >> 10 & 0x3FF) as i32, (r2 & 0x3FF) as i32, (r2 >> 10 & 0x3FF) as i32);
        let fb = 0x0400_0000 | self.c(0x9C) & 0x1F_FFF0;
        let zb = 0x0400_0000 | self.c(0x9E) & 0x1F_FFF0;
        let fmt = self.c(0xD2) & 3;
        let tf = self.c(0xC9);
        let blend = if on(0x21) && !clear {
            let a = self.c(0xDF);
            Some((a & 15, a >> 4 & 15, a >> 8 & 7))
        } else {
            None
        };
        let mut dither = None;
        if on(0x20) && !clear && fmt != 3 {
            let mut m = [0i8; 16];
            for y in 0..4 {
                let v = self.c(0xE2 + y);
                for x in 0..4 {
                    let n = (v >> (4 * x) & 15) as i8;
                    m[y * 4 + x] = if n >= 8 { n - 16 } else { n };
                }
            }
            dither = Some(m);
        }
        let mip_f = self.c(0xC6);
        let mut s = State {
            fb,
            fb_stride: self.c(0x9D) & 0x7FC,
            fmt,
            zb,
            zb_stride: self.c(0x9F) & 0x7FC,
            sc: (sc.0, sc.1, sc.2, sc.3),
            clear,
            clear_color: cl & 0x100 != 0,
            clear_alpha: cl & 0x200 != 0,
            clear_depth: cl & 0x400 != 0,
            tex: None,
            mag_linear: mip_f >> 8 & 1 != 0,
            min_linear: mip_f & 1 != 0,
            mip: match mip_f & 7 {
                4 | 5 => 1,
                6 | 7 => 2,
                _ => 0,
            },
            clamp_u: self.c(0xC7) & 1 != 0,
            clamp_v: self.c(0xC7) >> 8 & 1 != 0,
            func: tf & 7,
            tex_alpha: tf & 0x100 != 0,
            double: tf & 0x1_0000 != 0,
            env: self.c(0xCA),
            fog: on(0x1F) && !through && !clear,
            fog_col: self.c(0xCF),
            atest: on(0x22).then(|| {
                let a = self.c(0xDB);
                (a & 7, a >> 8 & 255, a >> 16 & 255)
            }),
            ctest: on(0x27).then(|| (self.c(0xD8) & 3, self.c(0xD9), self.c(0xDA))),
            stencil: on(0x24).then(|| {
                let (t, o) = (self.c(0xDC), self.c(0xDD));
                [t & 7, t >> 8 & 255, t >> 16 & 255, o & 7, o >> 8 & 7, o >> 16 & 7]
            }),
            ztest: on(0x23),
            zfunc: self.c(0xDE) & 7,
            zwrite: self.c(0xE7) & 1 == 0,
            zmin: if through { 0 } else { self.c(0xD6) & 0xFFFF },
            zmax: if through { 65535 } else { self.c(0xD7) & 0xFFFF },
            blend,
            fix: (self.c(0xE0), self.c(0xE1)),
            logic: (on(0x28) && !clear).then(|| self.c(0xE6) & 15),
            mask: self.c(0xE8) | (self.c(0xE9) & 255) << 24,
            dither,
            through,
        };
        self.soft_state = self.gpu.as_ref().is_some_and(|g| g.is_soft(&s));
        if textured {
            s.tex = self.texture(!self.soft_state);
        }
        if s.sc.0 > s.sc.2 || s.sc.1 > s.sc.3 {
            return None;
        }
        let a = Arc::new(s);
        self.state = Some(a.clone());
        Some(a)
    }

    // --- Surfaces ---

    pub fn patch(&mut self, d: u32, spline: bool) {
        let (nu, nv) = ((d & 255) as usize, (d >> 8 & 255) as usize);
        let (tu, tv) = (d >> 16 & 3, d >> 18 & 3);
        if nu < 4 || nv < 4 || nu * nv > 65536 {
            return;
        }
        let pts = self.fetch((nu * nv) as u32);
        let (du, dv) = (((self.c(0x36) & 0x7F) as usize).max(1), ((self.c(0x36) >> 8 & 0x7F) as usize).max(1));
        let l = Layout::new(self.c(0x12));
        let has_uv = l.tf != 0;
        let facing = self.c(0x38) & 1 != 0;
        let mut ku = Vec::new();
        let mut kv = Vec::new();
        if spline {
            ku = knots(nu, tu);
            kv = knots(nv, tv);
        }
        // Nappes : 3 points entre deux nappes de Bézier, 1 pour une spline.
        let (pu, pv) = if spline { (nu - 3, nv - 3) } else { ((nu - 1) / 3, (nv - 1) / 3) };
        let (cu, cv) = (pu * du + 1, pv * dv + 1);
        let mut grid: Vec<Vertex> = Vec::with_capacity(cu * cv);
        for j in 0..cv {
            for i in 0..cu {
                let (su, fu) = ((i / du).min(pu - 1), i);
                let (sv, fv) = ((j / dv).min(pv - 1), j);
                let (tu, tv) = ((fu - su * du) as f32 / du as f32, (fv - sv * dv) as f32 / dv as f32);
                let (wu, dwu) = if spline { bspline(&ku, su, su as f32 + tu) } else { bezier(tu) };
                let (wv, dwv) = if spline { bspline(&kv, sv, sv as f32 + tv) } else { bezier(tv) };
                let (bu, bv) = if spline { (su, sv) } else { (su * 3, sv * 3) };
                let mut o = Vertex::default();
                let (mut du3, mut dv3) = ([0f32; 3], [0f32; 3]);
                let mut col = [0f32; 4];
                for b in 0..4 {
                    for a in 0..4 {
                        let p = &pts[(bv + b) * nu + bu + a];
                        let w = wu[a] * wv[b];
                        for k in 0..3 {
                            o.pos[k] += p.pos[k] * w;
                            du3[k] += p.pos[k] * dwu[a] * wv[b];
                            dv3[k] += p.pos[k] * wu[a] * dwv[b];
                        }
                        for k in 0..2 {
                            o.uv[k] += p.uv[k] * w;
                        }
                        for (k, c) in col.iter_mut().enumerate() {
                            *c += (p.col >> (8 * k) & 255) as f32 * w;
                        }
                    }
                }
                o.col = col.iter().enumerate().map(|(k, c)| ((c + 0.001).clamp(0.0, 255.0) as u32) << (8 * k)).sum();
                if !has_uv {
                    o.uv = [su as f32 + tu, sv as f32 + tv];
                    if !spline {
                        o.uv = [su as f32 + tu, sv as f32 + tv];
                    }
                }
                let n = [du3[1] * dv3[2] - du3[2] * dv3[1], du3[2] * dv3[0] - du3[0] * dv3[2], du3[0] * dv3[1] - du3[1] * dv3[0]];
                o.nrm = norm(n);
                if facing {
                    o.nrm = o.nrm.map(|x| -x);
                }
                o.w = pts[(bv) * nu + bu].w;
                grid.push(o);
            }
        }
        let prim = self.c(0x37) & 3;
        let saved = self.cmd[0x12];
        // Les sommets calculés ont couleur, normale et texture.
        self.cmd[0x12] |= 3 | 3 << 5 | if l.cf == 0 { 0 } else { 7 << 2 };
        for j in 0..cv - 1 {
            for i in 0..cu - 1 {
                let k = |a: usize, b: usize| grid[(j + b) * cu + i + a];
                let q = [k(0, 0), k(1, 0), k(0, 1), k(1, 1)];
                match prim {
                    0 => {
                        let t = if facing { [q[2], q[1], q[0], q[1], q[2], q[3]] } else { [q[0], q[1], q[2], q[2], q[1], q[3]] };
                        self.draw(3, &t);
                    }
                    1 => self.draw(1, &[q[0], q[1], q[0], q[2], q[1], q[3], q[2], q[3]]),
                    _ => self.draw(0, &q),
                }
            }
        }
        self.cmd[0x12] = saved;
        self.cost += (cu * cv) as u64 * 20;
    }

    /// Boîte englobante : vue si un des points est du bon côté de chaque plan.
    pub fn bounding(&mut self, d: u32) {
        let n = d & 0xFFFF;
        if n == 0 {
            self.bbox = true;
            return;
        }
        let v = self.fetch(n);
        let t = Transform::new(self);
        let mut out = [true; 6];
        let (r1, r2) = (self.c(0x15), self.c(0x16));
        let _ = (r1, r2);
        for x in &v {
            let p = t.vertex(self, x);
            let [x, y, z, w] = p.clip;
            for (o, inside) in out.iter_mut().zip([x >= -w, x <= w, y >= -w, y <= w, z >= -w, z <= w]) {
                *o &= !inside;
            }
        }
        self.bbox = !out.iter().any(|o| *o);
    }
}

fn lerp(a: &TV, b: &TV, t: f32, flat: Option<&TV>) -> TV {
    let m = |x: f32, y: f32| x + (y - x) * t;
    let c = |x: u32, y: u32| (0..4).map(|i| (m((x >> (8 * i) & 255) as f32, (y >> (8 * i) & 255) as f32) as u32) << (8 * i)).sum();
    let mut o = TV { clip: [0.0; 4], u: m(a.u, b.u), v: m(a.v, b.v), tq: m(a.tq, b.tq), c: c(a.c, b.c), s: c(a.s, b.s), f: m(a.f, b.f), through: false };
    for i in 0..4 {
        o.clip[i] = m(a.clip[i], b.clip[i]);
    }
    if let Some(f) = flat {
        o.c = f.c;
        o.s = f.s;
    }
    o
}

fn bezier(t: f32) -> ([f32; 4], [f32; 4]) {
    let s = 1.0 - t;
    ([s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t], [-3.0 * s * s, 3.0 * s * (s - 2.0 * t), 3.0 * t * (2.0 * s - t), 3.0 * t * t])
}
/// Nœuds d'une spline : bords ouverts (points d'arrêt répétés) ou fermés.
fn knots(n: usize, kind: u32) -> Vec<f32> {
    let mut k: Vec<f32> = (0..n + 5).map(|i| i as f32 - 3.0).collect();
    if kind & 1 != 0 {
        for x in k.iter_mut().take(3) {
            *x = 0.0;
        }
    }
    if kind & 2 != 0 {
        let e = (n - 3) as f32;
        for x in k.iter_mut().skip(n) {
            *x = x.min(e);
        }
    }
    k
}
/// Poids (et dérivées) des quatre points de la travée `s` en `t`.
fn bspline(k: &[f32], s: usize, t: f32) -> ([f32; 4], [f32; 4]) {
    let i = s + 3;
    let mut w = [0f32; 4];
    w[3] = 1.0;
    let mut low = w;
    for d in 1..=3usize {
        if d == 3 {
            low = w;
        }
        let mut n = [0f32; 4];
        for j in 4 - 1 - d..4 {
            let g = i + j - 3;
            let mut v = 0.0;
            let a = k[g + d] - k[g];
            if a != 0.0 {
                v += (t - k[g]) / a * w[j];
            }
            if j + 1 < 4 {
                let b = k[g + d + 1] - k[g + 1];
                if b != 0.0 {
                    v += (k[g + d + 1] - t) / b * w[j + 1];
                }
            }
            n[j] = v;
        }
        w = n;
    }
    let mut dw = [0f32; 4];
    for j in 0..4 {
        let g = i + j - 3;
        let a = k[g + 3] - k[g];
        if a != 0.0 {
            dw[j] += 3.0 * low[j] / a;
        }
        if j + 1 < 4 {
            let b = k[g + 4] - k[g + 1];
            if b != 0.0 {
                dw[j] -= 3.0 * low[j + 1] / b;
            }
        }
    }
    (w, dw)
}

struct Light {
    kind: u32,
    spec: u32,
    pos: [f32; 3],
    dir: [f32; 3],
    att: [f32; 3],
    exp: f32,
    cut: f32,
    amb: [f32; 3],
    dif: [f32; 3],
    spc: [f32; 3],
}

/// Transformation et éclairage d'un tracé.
struct Transform {
    through: bool,
    skin: usize,
    lit: bool,
    lights: Vec<Light>,
    /// Produit monde · vue · projection n'est pas replié : la lumière se calcule dans le monde.
    vp: [f32; 16],
    su: f32,
    sv: f32,
    tu: f32,
    tv: f32,
    map: u32,
    src: u32,
    env: (usize, usize),
    fog: Option<(f32, f32)>,
    amb: [f32; 3],
    amb_a: f32,
    emc: [f32; 3],
    mat_a: [f32; 3],
    mat_aa: f32,
    mat_d: [f32; 3],
    mat_s: [f32; 3],
    cmat: u32,
    pow: f32,
    sep: bool,
    rev: bool,
    has_col: bool,
    clear: bool,
    view: [f32; 12],
}

impl Transform {
    fn new(g: &Ge) -> Transform {
        let t = g.c(0x12);
        let l = Layout::new(t);
        let lit = g.c(0x17) & 1 != 0 && !l.through;
        let mut lights = Vec::new();
        let env = ((g.c(0xC1) & 3) as usize, (g.c(0xC1) >> 8 & 3) as usize);
        if lit {
            for i in 0..4 {
                if g.c(0x18 + i) & 1 == 0 {
                    continue;
                }
                let v3 = |b: usize| [f24(g.c(b + 3 * i)), f24(g.c(b + 3 * i + 1)), f24(g.c(b + 3 * i + 2))];
                let ty = g.c(0x5F + i);
                lights.push(Light {
                    kind: ty >> 8 & 3,
                    spec: ty & 3,
                    pos: v3(0x63),
                    dir: v3(0x6F),
                    att: v3(0x7B),
                    exp: f24(g.c(0x87 + i)),
                    cut: f24(g.c(0x8B + i)),
                    amb: rgb(g.c(0x8F + 3 * i)),
                    dif: rgb(g.c(0x90 + 3 * i)),
                    spc: rgb(g.c(0x91 + 3 * i)),
                });
            }
        }
        let (v, p) = (&g.view, &g.proj);
        let mut vp = [0f32; 16];
        for c in 0..4 {
            let col = [v[c * 3], v[c * 3 + 1], v[c * 3 + 2], if c == 3 { 1.0 } else { 0.0 }];
            for r in 0..4 {
                vp[c * 4 + r] = p[r] * col[0] + p[4 + r] * col[1] + p[8 + r] * col[2] + p[12 + r] * col[3];
            }
        }
        Transform {
            through: l.through,
            skin: l.wn as usize,
            lit,
            lights,
            vp,
            su: f24(g.c(0x48)),
            sv: f24(g.c(0x49)),
            tu: f24(g.c(0x4A)),
            tv: f24(g.c(0x4B)),
            map: g.c(0xC0) & 3,
            src: g.c(0xC0) >> 8 & 3,
            env,
            fog: (g.c(0x1F) & 1 != 0).then(|| (f24(g.c(0xCD)), f24(g.c(0xCE)))),
            amb: rgb(g.c(0x5C)),
            amb_a: (g.c(0x5D) & 255) as f32 / 255.0,
            emc: rgb(g.c(0x54)),
            mat_a: rgb(g.c(0x55)),
            mat_aa: (g.c(0x58) & 255) as f32 / 255.0,
            mat_d: rgb(g.c(0x56)),
            mat_s: rgb(g.c(0x57)),
            cmat: g.c(0x53) & 7,
            pow: f24(g.c(0x5B)),
            sep: g.c(0x5E) & 1 != 0,
            rev: g.c(0x51) & 1 != 0,
            has_col: l.cf != 0,
            clear: g.c(0xD3) & 1 != 0,
            view: g.view,
        }
    }

    fn vertex(&self, g: &Ge, v: &Vertex) -> TV {
        let matcol = || g.c(0x55) | (g.c(0x58) & 255) << 24;
        let col = if self.has_col { v.col } else { matcol() };
        if self.through {
            return TV { clip: [v.pos[0], v.pos[1], v.pos[2], 1.0], u: v.uv[0], v: v.uv[1], tq: 1.0, c: col, s: 0, f: 1.0, through: true };
        }
        let (mut pos, mut nrm) = (v.pos, if self.rev { v.nrm.map(|x| -x) } else { v.nrm });
        if self.skin > 0 {
            // Matrice moyenne, puis une seule transformation.
            let mut a = [0f32; 12];
            for i in 0..self.skin {
                let w = v.w[i];
                if w == 0.0 {
                    continue;
                }
                let m = &g.bones[12 * i..12 * i + 12];
                for k in 0..12 {
                    a[k] += m[k] * w;
                }
            }
            (pos, nrm) = (xform(&a, pos), rot(&a, nrm));
        }
        let world = xform(&g.world, pos);
        let wn = if self.lit || self.map == 2 { norm(rot(&g.world, nrm)) } else { nrm };
        let m = &self.vp;
        let mut clip = [0f32; 4];
        for (r, c) in clip.iter_mut().enumerate() {
            *c = m[r] * world[0] + m[4 + r] * world[1] + m[8 + r] * world[2] + m[12 + r];
        }
        let f = match self.fog {
            Some((end, slope)) => {
                let z = self.view[2] * world[0] + self.view[5] * world[1] + self.view[8] * world[2] + self.view[11];
                let f = (z + end) * slope;
                if f.is_nan() {
                    1.0
                } else {
                    f.clamp(0.0, 1.0)
                }
            }
            None => 1.0,
        };
        let (mut u, mut t, mut tq) = (v.uv[0], v.uv[1], 1.0);
        match self.map {
            1 => {
                let s = match self.src {
                    0 => v.pos,
                    1 => [v.uv[0], v.uv[1], 0.0],
                    2 => norm(nrm),
                    _ => nrm,
                };
                let r = xform(&g.texm, s);
                u = r[0];
                t = r[1];
                tq = r[2];
            }
            2 => {
                let dir = |i: usize| norm([f24(g.c(0x63 + 3 * i)), f24(g.c(0x64 + 3 * i)), f24(g.c(0x65 + 3 * i))]);
                u = (1.0 + dot(dir(self.env.0), wn)) * 0.5;
                t = (1.0 + dot(dir(self.env.1), wn)) * 0.5;
            }
            _ => {
                u = u * self.su + self.tu;
                t = t * self.sv + self.tv;
            }
        }
        let (mut c, mut s) = (col, 0);
        if self.lit && !self.clear {
            let vc = rgb(col);
            let va = (col >> 24) as f32 / 255.0;
            let pick = |bit: u32, m: [f32; 3]| if self.cmat & bit != 0 && self.has_col { vc } else { m };
            let (ma, md, ms) = (pick(1, self.mat_a), pick(2, self.mat_d), pick(4, self.mat_s));
            let maa = if self.cmat & 1 != 0 && self.has_col { va } else { self.mat_aa };
            let mut out = [0f32; 3];
            let mut spec = [0f32; 3];
            for k in 0..3 {
                out[k] = self.emc[k] + self.amb[k] * ma[k];
            }
            for l in &self.lights {
                let mut att = 1.0;
                let dir;
                if l.kind == 0 {
                    dir = norm(l.pos);
                } else {
                    let d = [l.pos[0] - world[0], l.pos[1] - world[1], l.pos[2] - world[2]];
                    let dist = dot(d, d).sqrt();
                    dir = if dist > 0.0 { d.map(|x| x / dist) } else { [0.0, 0.0, 1.0] };
                    att = 1.0 / (l.att[0] + l.att[1] * dist + l.att[2] * dist * dist);
                    att = if att.is_nan() { 0.0 } else { att.clamp(0.0, 1.0) };
                    if l.kind >= 2 {
                        let a = dot(norm(l.dir), dir.map(|x| -x));
                        let a = if a >= l.cut { if l.exp == 0.0 { 1.0 } else { a.max(0.0).powf(l.exp) } } else { 0.0 };
                        att *= if a.is_nan() { 0.0 } else { a };
                    }
                }
                let mut nl = dot(wn, dir).max(0.0);
                if l.spec == 2 {
                    nl = if nl > 0.0 || self.pow <= 0.0 { nl.powf(self.pow) } else { 0.0 };
                    if nl.is_nan() {
                        nl = 0.0;
                    }
                }
                for k in 0..3 {
                    out[k] += att * (l.amb[k] * ma[k] + l.dif[k] * md[k] * nl);
                }
                if l.spec == 1 && dot(wn, dir) >= 0.0 {
                    // Vecteur médian avec la direction de vue (0, 0, 1) de la console.
                    let vdir = [self.view[2], self.view[5], self.view[8]];
                    let h = norm([dir[0] + vdir[0], dir[1] + vdir[1], dir[2] + vdir[2]]);
                    let nh = dot(wn, h);
                    let p = if self.pow <= 0.0 { 1.0 } else if nh > 0.0 { nh.powf(self.pow) } else { 0.0 };
                    for k in 0..3 {
                        spec[k] += att * l.spc[k] * ms[k] * p;
                    }
                }
            }
            let a = self.amb_a * maa;
            if !self.sep {
                for k in 0..3 {
                    out[k] = out[k].clamp(0.0, 1.0) + spec[k];
                }
            } else {
                s = to_rgb(spec);
            }
            c = to_rgb(out) | ((a.clamp(0.0, 1.0) * 255.0) as u32) << 24;
        }
        TV { clip, u, v: t, tq, c, s, f, through: false }
    }
}
