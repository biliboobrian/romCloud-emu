//! Réglages d'un tracé, enregistrement des passes et envoi au processeur graphique.
//!
//! Une passe réunit les tracés successifs d'une même cible (image et profondeur) ; elle n'est encodée qu'à sa
//! fin (changement de cible, lecture de la mémoire, fin d'image) : un effacement entier en tête devient alors
//! l'effacement de la passe elle-même, et la profondeur n'est attachée que si un tracé s'en sert.
use std::sync::Arc;

use super::pipes::VSIZE;
use super::shader::*;
use super::{Gpu, Surf};
use crate::psp::cpu::VRAM_SIZE;
use crate::psp::raster::{Kind, Prim, State, SV};

/// Stencil d'un réglage (formats avec alpha).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sten {
    func: u32,
    ops: [u32; 3],
    rmask: u32,
    wmask: u32,
    sref: u32,
    /// Le test lit le stencil.
    need_test: bool,
    /// Seule la réussite change le stencil : l'alpha est écrit avec la couleur.
    direct: bool,
    /// Le stencil du processeur graphique suit exactement.
    exact: bool,
}

/// Ce qui ne dépend que du réglage (ni de la texture, ni de l'état des surfaces).
#[derive(Clone, Copy, Default)]
pub(crate) struct Plan {
    skip: bool,
    m0: u32,
    m1: u32,
    f0: u32,
    alpha_out: f32,
    sten: Option<Sten>,
    uses_depth: bool,
    writes_depth: bool,
    /// Facteur de mélange tiré de l'alpha de l'image.
    needs_alpha: bool,
    /// Constante de mélange du matériel (u32::MAX : aucune).
    bc: u32,
    fix: (u32, u32),
    test: [u32; 4],
    clear: bool,
    clear_alpha: bool,
    /// Mélange tramé : les rectangles sont tracés deux fois (tramage positif avec le mélange, négatif ensuite).
    two: bool,
    /// Mélange (facteurs, équation) qu'un rectangle peut calculer lui-même d'après une copie de l'image.
    exact: Option<(u32, u32, u32)>,
}

fn quanta(a: u32, fmt: u32) -> u32 {
    match fmt {
        0 => 255,
        1 => (a >> 7 & 1) * 255,
        2 => (a >> 4 & 15) * 17,
        _ => a & 255,
    }
}
fn cmp(f: u32, a: u32, b: u32) -> bool {
    match f {
        0 => false,
        1 => true,
        2 => a == b,
        3 => a != b,
        4 => a < b,
        5 => a <= b,
        6 => a > b,
        _ => a >= b,
    }
}

/// Hauteur de l'image d'après la découpe (273 lignes : bord inclus compté en trop par le programme).
fn height_of(st: &State) -> u32 {
    let h = st.sc.3 as u32 + 1;
    let h = if h == 273 { 272 } else { h };
    let addr = st.fb & (VRAM_SIZE - 1);
    let bpp = if st.fmt == 3 { 4 } else { 2 };
    h.min((VRAM_SIZE - addr) / (st.fb_stride * bpp).max(1)).max(1)
}

/// Réglage fait par le processeur graphique ; None : dessin logiciel.
pub(crate) fn plan(st: &State, dual: bool, k: u32, max_dim: u32) -> Option<Plan> {
    let fmt = st.fmt;
    if st.fb_stride == 0 || st.fb_stride > 1024 || st.fb_stride * k > max_dim || (st.sc.3 as u32 + 1) * k > max_dim || st.zb_stride == 0 {
        return None;
    }
    let rel: [u32; 4] = match fmt {
        0 => [0xF8, 0xFC, 0xF8, 0],
        1 => [0xF8, 0xF8, 0xF8, 0x80],
        2 => [0xF0; 4],
        _ => [0xFF; 4],
    };
    let mut keep = st.mask;
    if st.clear {
        if !st.clear_color {
            keep |= 0xFF_FFFF;
        }
        if !st.clear_alpha {
            keep |= 0xFF00_0000;
        }
    }
    let mut wr = [false; 4];
    for c in 0..4 {
        let mk = keep >> (8 * c) & rel[c];
        if rel[c] != 0 && mk == 0 {
            wr[c] = true;
        } else if mk != rel[c] {
            return None;
        }
    }
    let mut p = Plan { m0: fmt << FMT_SHIFT, bc: u32::MAX, ..Default::default() };
    let mut rgbm = wr[0] as u32 | (wr[1] as u32) << 1 | (wr[2] as u32) << 2;
    if st.clear {
        let mask = rgbm | (wr[3] as u32) << 3;
        p.m0 |= CLEAR;
        p.clear = true;
        p.clear_alpha = wr[3];
        p.f0 = mask << F_MASK_SHIFT | 1 << F_ZFUNC_SHIFT | if st.clear_depth { F_ZWRITE } else { 0 } | (wr[3] as u32) << F_ALPHA_SHIFT;
        p.uses_depth = st.clear_depth;
        p.writes_depth = st.clear_depth;
        p.skip = mask == 0 && !st.clear_depth;
        return Some(p);
    }
    if let Some((f, rf, m)) = st.ctest {
        match f {
            0 => p.skip = true,
            1 => {}
            _ => {
                p.m0 |= CTEST | f << CFUNC_SHIFT;
                p.test[2] = rf & m & 0xFF_FFFF;
                p.test[3] = m & 0xFF_FFFF;
            }
        }
    }
    if let Some((f, rf, m)) = st.atest {
        match f {
            0 => p.skip = true,
            1 => {}
            _ => {
                p.m0 |= ATEST | f << AFUNC_SHIFT;
                p.test[0] = rf & m;
                p.test[1] = m;
            }
        }
    }
    if st.fog {
        p.m0 |= FOG;
    }
    let mut blend = st.blend.filter(|b| b.2 < 6);
    let (mut out, mut invert) = (0, false);
    match st.logic {
        None | Some(3) => {}
        Some(0) => (out, blend) = (1, None),
        Some(15) => (out, blend) = (2, None),
        Some(5) => (rgbm, blend) = (0, None),
        Some(10) => (out, blend, invert) = (2, None, true),
        Some(12) if blend.is_none() => out = 3,
        _ => return None,
    }
    p.m0 |= out << OUT_SHIFT;
    p.fix = st.fix;
    p.exact = blend;
    let mut df_alpha = false;
    match blend {
        None => {
            if fmt != 3 {
                p.m1 |= QUANT;
            }
            if st.dither.is_some() && k == 1 && (out == 0 || out == 3) {
                p.m0 |= DITHER;
            }
        }
        // Mélange tramé : tramage ajouté à la source (exact là où l'image ne compte pas, approché ailleurs).
        Some((_, _, eq)) if eq < 3 && st.dither.is_some() && k == 1 => {
            p.m0 |= DITHER;
            p.two = !(st.ztest && st.zwrite && matches!(st.zfunc, 3 | 4 | 6));
        }
        _ => {}
    }
    match blend {
        None => {}
        Some((_, _, eq)) if eq == 3 || eq == 4 => p.f0 |= (eq + 1) << F_OP_SHIFT,
        Some((_, _, 5)) => return None,
        Some((sf, df, eq)) => {
            let (mut sf, mut df, mut fa, mut fb) = (sf, df, st.fix.0, st.fix.1);
            if fmt == 0 {
                // Sans alpha dans l'image : il vaut toujours 255.
                match sf {
                    4 | 8 => (sf, fa) = (10, 0xFF_FFFF),
                    5 | 9 => (sf, fa) = (10, 0),
                    _ => {}
                }
                match df {
                    4 | 8 => (df, fb) = (10, 0xFF_FFFF),
                    5 | 9 => (df, fb) = (10, 0),
                    _ => {}
                }
            }
            let (bs, sfv, fsrc) = match sf {
                2 => (BS_PRE, 0, 0),
                3 => (BS_PRE, 1, 0),
                6 => (BS_PRE, 2, 0),
                7 => (BS_PRE, 3, 0),
                0 => (BS_HW, 0, 1),
                1 => (BS_HW, 0, 2),
                4 => (BS_HW, 0, 3),
                5 => (BS_HW, 0, 4),
                8 | 9 => return None,
                _ => (BS_PRE, 4, 0),
            };
            let (dfv, fdst) = match df {
                0 => (1, 1),
                1 => (2, 1),
                2 => (3, 1),
                3 => (4, 1),
                6 => (5, 1),
                7 => (6, 1),
                4 => (0, 4),
                5 => (0, 5),
                8 | 9 => return None,
                _ => (7, 1),
            };
            // Constante nulle ou entière : terme de l'image nul ou intact, sans arrondi.
            let (dfv, mut fdst) = match (dfv, fb & 0xFF_FFFF) {
                (7, 0) => (0, 0),
                (7, 0xFF_FFFF) => (0, 6),
                _ => (dfv, fdst),
            };
            if dfv != 0 && !dual {
                match dfv {
                    3..=6 => {
                        p.m1 |= DF_ALPHA;
                        fdst = 2;
                        df_alpha = true;
                    }
                    7 => {
                        fdst = 3;
                        p.bc = fb;
                    }
                    _ => return None,
                }
            }
            p.m1 |= bs | sfv << SFV_SHIFT | dfv << DFV_SHIFT;
            if bs == BS_PRE && dfv != 0 {
                p.m1 |= (if eq == 0 { 1 } else { 2 }) << OFFK_SHIFT;
            }
            p.f0 |= (eq + 1) << F_OP_SHIFT | fsrc << F_SRC_SHIFT | fdst << F_DST_SHIFT;
            p.needs_alpha = fmt != 0 && (matches!(sf, 4 | 5) || matches!(df, 4 | 5));
            p.fix = (fa, fb);
        }
    }
    if invert {
        p.f0 |= 1 << F_OP_SHIFT | 2 << F_SRC_SHIFT;
    }
    let mut alpha_mode = 0;
    if let Some([f, rf, m, sf, zf, zp]) = st.stencil {
        if fmt == 0 {
            if !cmp(f, rf & m, 255 & m) {
                p.skip = true;
            }
        } else {
            let am = st.mask >> 24 & rel[3];
            let norm = |o: u32| if o > 5 { 0 } else { o };
            let (mut sf, mut zf, mut zp) = (norm(sf), norm(zf), norm(zp));
            if am == rel[3] {
                (sf, zf, zp) = (0, 0, 0);
            } else if am != 0 && (sf | zf | zp) != 0 {
                return None;
            }
            if f == 1 {
                sf = 0;
            }
            if !(st.ztest && st.zfunc != 1) {
                zf = 0;
            }
            if f == 0 {
                (zf, zp) = (0, 0);
                if sf == 0 {
                    p.skip = true;
                }
            }
            let free = f == 1;
            let q = quanta(rf, fmt);
            // Opération du matériel qui donne le même stencil, et référence qu'elle impose.
            let mir = |op: u32| -> Option<(u32, Option<u32>)> {
                match op {
                    0 | 1 | 3 => Some((op, None)),
                    2 if q == rf & 255 => Some((2, None)),
                    2 if free => Some((2, Some(q))),
                    4 if fmt == 3 => Some((4, None)),
                    4 if fmt == 1 && rf & 255 == 255 => Some((2, None)),
                    4 if fmt == 1 && free => Some((2, Some(255))),
                    5 if fmt == 3 => Some((5, None)),
                    5 if fmt == 1 => Some((1, None)),
                    _ => None,
                }
            };
            let direct = sf == 0 && zf == 0;
            let need_test = f != 1;
            let wmask = if am == rel[3] { 0 } else { 0xFF };
            if direct {
                (alpha_mode, p.alpha_out) = match (zp, fmt) {
                    (0, _) => (0, 0.0),
                    (1, _) => (1, 0.0),
                    (2, _) => (1, q as f32 / 255.0),
                    (3, _) => (2, 1.0),
                    (4, 3) => (3, 1.0 / 255.0),
                    (4, 2) => (3, 17.0 / 255.0),
                    (4, _) => (1, 1.0),
                    (_, 3) => (4, 1.0 / 255.0),
                    (_, 2) => (4, 17.0 / 255.0),
                    _ => (1, 0.0),
                };
                if alpha_mode != 0 && df_alpha {
                    return None;
                }
                match mir(zp) {
                    Some((op, r)) => p.sten = Some(Sten { func: f, ops: [0, 0, op], rmask: m, wmask, sref: r.unwrap_or(rf & 255), need_test, direct, exact: true }),
                    None if need_test => return None,
                    None => p.sten = Some(Sten { func: 1, ops: [0; 3], rmask: m, wmask, sref: 0, need_test, direct, exact: false }),
                }
            } else {
                // L'alpha de l'image n'est plus tenu à jour pendant ces tracés : un mélange qui le lit, primitive
                // après primitive, reste au dessin logiciel.
                if p.needs_alpha {
                    return None;
                }
                let (a, b, c) = (mir(sf)?, mir(zf)?, mir(zp)?);
                let mut r = None;
                for x in [a.1, b.1, c.1].into_iter().flatten() {
                    if r.is_some_and(|y| y != x) {
                        return None;
                    }
                    r = Some(x);
                }
                p.sten = Some(Sten { func: f, ops: [a.0, b.0, c.0], rmask: m, wmask, sref: r.unwrap_or(rf & 255), need_test, direct, exact: true });
            }
        }
    }
    if alpha_mode != 0 {
        p.m1 |= AOUT;
    }
    // Le second tracé refait le test de stencil : celui-ci ne doit pas avoir changé là où le premier a réussi.
    if p.sten.is_some_and(|s| s.need_test && s.ops[2] != 0) {
        p.two = false;
    }
    if st.ztest {
        p.f0 |= st.zfunc << F_ZFUNC_SHIFT | if st.zwrite { F_ZWRITE } else { 0 };
        p.uses_depth = true;
        p.writes_depth = st.zwrite;
    } else {
        p.f0 |= 1 << F_ZFUNC_SHIFT;
    }
    p.f0 |= (rgbm | ((alpha_mode != 0) as u32) << 3) << F_MASK_SHIFT | alpha_mode << F_ALPHA_SHIFT;
    Some(p)
}

/// Effacement entier en tête de passe.
#[derive(Clone, Copy)]
struct Fc {
    color: u32,
    depth: Option<u32>,
}

struct Draw {
    key: Key,
    uni: u32,
    bg: wgpu::BindGroup,
    bg_id: u32,
    sc: [u32; 4],
    sref: u32,
    bc: u32,
    dst: Option<wgpu::BindGroup>,
    v0: u32,
    n: u32,
}

/// Réglage courant de la passe.
struct Cur {
    st: Arc<State>,
    cmd: u64,
    plan: Plan,
    key: Key,
    uni: u32,
    /// Bloc du second tracé (mélange tramé, rectangles).
    uni2: Option<u32>,
    rect: bool,
    bc: u32,
    /// Copie de l'image lue par le mélange exact, et pixels déjà tracés depuis qu'elle est faite.
    dst: Option<wgpu::BindGroup>,
    ebox: [u32; 4],
    /// Groupes de liaison : au plus proche, bilinéaire (None : pas encore demandé).
    bgs: [Option<(wgpu::BindGroup, u32)>; 2],
    surf: Option<(usize, bool)>,
    levels: u32,
    sc: [u32; 4],
    sref: u32,
    feedback: bool,
}

pub(crate) struct Pass {
    pub c: usize,
    pub d: Option<usize>,
    target: (u32, u32, u32, u32, u32),
    /// Effacements de tête gardés tant qu'ils peuvent couvrir toute l'image.
    collecting: bool,
    head: Vec<(Arc<State>, Prim)>,
    covered: i32,
    head_c: u32,
    head_z: Option<u32>,
    fc: Option<Fc>,
    draws: Vec<Draw>,
    verts: Vec<u8>,
    unis: Vec<u8>,
    cur: Option<Cur>,
    /// Pixels touchés : couleur, profondeur.
    bbox: [u32; 4],
    zbox: [u32; 4],
    depth_written: bool,
    /// Copie de l'image faite pour cette commande de tracé (texture d'elle-même).
    fb_cmd: u64,
}

impl Pass {
    /// Zones de la mémoire que la passe est en train de changer.
    pub fn zones(&self, surfs: &[Surf]) -> Vec<(u32, u32)> {
        let mut v = vec![surfs[self.c].range()];
        if let Some(d) = self.d {
            v.push(surfs[d].range());
        }
        v
    }
    /// Octets [r.0, r.1) changés par la passe, ou par une plus ancienne dans les mêmes images ? Exact : Ridge Racer 2
    /// range des textures dans la bande de droite de son image, et chacune coupait la passe.
    pub fn hits(&self, surfs: &[Surf], r: (u32, u32)) -> bool {
        if !self.head.is_empty() {
            return self.zones(surfs).iter().any(|z| z.0 < r.1 && r.0 < z.1);
        }
        let one = |s: &Surf, b: [u32; 4]| s.dirty_hits(r) || s.rect_hits(b, r);
        one(&surfs[self.c], self.bbox) || self.d.is_some_and(|d| one(&surfs[d], self.zbox))
    }
}

fn join(b: &mut [u32; 4], r: [u32; 4]) {
    if r[0] >= r[2] || r[1] >= r[3] {
        return;
    }
    if b[0] >= b[2] {
        *b = r;
    } else {
        *b = [b[0].min(r[0]), b[1].min(r[1]), b[2].max(r[2]), b[3].max(r[3])];
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn vtx(o: &mut Vec<u8>, x: f32, y: f32, z: f32, u: f32, v: f32, q: f32, c: u32, s: u32, f: f32, lod: f32) {
    let a = [x, y, z, u, v, q];
    o.extend_from_slice(bytemuck::cast_slice(&a));
    o.extend_from_slice(&c.to_le_bytes());
    o.extend_from_slice(&s.to_le_bytes());
    o.extend_from_slice(bytemuck::cast_slice(&[f, lod]));
}

impl Gpu {
    fn plan_of(&self, st: &State) -> Option<Plan> {
        plan(st, self.dual, self.k, self.max_dim())
    }

    /// Primitive à dessiner avec le réglage `st` ; `cmd` : numéro de la commande de tracé.
    pub fn push(&mut self, st: &Arc<State>, p: Prim, cmd: u64) {
        let rect = p.kind == Kind::Rect;
        // Mélange exact : un rectangle qui en recouvre un autre de la même commande demande une copie neuve.
        let pb = if rect { [(p.v[0].x.min(p.v[1].x) + 7) >> 4, (p.v[0].y.min(p.v[1].y) + 7) >> 4, (p.v[0].x.max(p.v[1].x) + 7) >> 4, (p.v[0].y.max(p.v[1].y) + 7) >> 4].map(|v| v.max(0) as u32) } else { [0; 4] };
        let is_same = |g: &Gpu| g.pass.as_ref().and_then(|x| x.cur.as_ref()).is_some_and(|c| Arc::ptr_eq(&c.st, st) && (c.cmd == cmd || !c.feedback && c.dst.is_none()) && (c.rect == rect || !c.plan.two && c.dst.is_none()) && !(c.dst.is_some() && c.ebox[0] < pb[2] && pb[0] < c.ebox[2] && c.ebox[1] < pb[3] && pb[1] < c.ebox[3]));
        let same = is_same(self);
        if !same || self.pass.as_ref().is_some_and(|x| x.collecting) {
            let Some(plan) = self.plan_of(st) else { return self.push_soft(st, p) };
            self.soft_flush();
            let target = (st.fb, st.fb_stride, st.fmt, st.zb, st.zb_stride);
            if self.pass.as_ref().map(|x| x.target) != Some(target) {
                self.end_pass();
                self.open_pass(st, true);
            }
            if self.pass.as_ref().unwrap().collecting {
                if self.head(st, &plan, &p) {
                    return;
                }
                self.resolve_head();
            }
            if plan.skip {
                return;
            }
            let same = is_same(self);
            if !same {
                // Copie neuve pour le rectangle qui en recouvre un autre ; sauf si la texture est l'image elle-même
                // (elle doit rester celle du début de la commande) : la suite de la commande revient au mélange
                // du matériel.
                let mut hw = false;
                if let Some(x) = self.pass.as_mut() {
                    if let Some(c) = x.cur.as_ref().filter(|c| c.dst.is_some() && c.cmd == cmd) {
                        if c.feedback {
                            hw = true;
                        } else {
                            x.fb_cmd = u64::MAX;
                        }
                    }
                }
                if hw {
                    self.hw_blend_cmd = cmd;
                }
                self.derive(st, plan, cmd, rect);
            }
        }
        self.record(&p);
    }

    /// Réglage rare : dessin logiciel, la mémoire d'abord mise à jour.
    fn push_soft(&mut self, st: &Arc<State>, p: Prim) {
        super::dbg(|| format!("soft {:?} fb {:08x}/{} fmt{} sc {:?} blend {:?} sten {:?} tramage {:?} logique {:?} masque {:08x} effacement {}", p.kind, st.fb, st.fb_stride, st.fmt, st.sc, st.blend, st.stencil, st.dither.is_some(), st.logic, st.mask, st.clear));
        self.end_pass();
        if !self.soft_target.as_ref().is_some_and(|s| Arc::ptr_eq(s, st)) {
            // Lignes que le dessin peut toucher (toute zone plus récente ici qui les recoupe revient en entier).
            let rows = st.sc.3 as u32 + 1;
            self.why = "dessin logiciel";
            self.need_write(st.fb, rows * st.fb_stride * if st.fmt == 3 { 4 } else { 2 });
            self.need_write(st.zb, rows * st.zb_stride * 2);
            self.soft_target = Some(st.clone());
        }
        self.soft.push(st, p);
        self.soft_pending = true;
        self.stats.soft += 1;
    }

    fn open_pass(&mut self, st: &State, collecting: bool) {
        self.open_target((st.fb, st.fb_stride, st.fmt, st.zb, st.zb_stride), height_of(st), collecting);
    }
    fn open_target(&mut self, target: (u32, u32, u32, u32, u32), h: u32, collecting: bool) {
        let c = self.color_surf(target.0 & (VRAM_SIZE - 1), target.1, target.2);
        self.grow(c, h);
        self.pass = Some(Pass {
            c,
            d: None,
            target,
            collecting,
            head: Vec::new(),
            covered: 0,
            head_c: 0,
            head_z: None,
            fc: None,
            draws: Vec::new(),
            verts: Vec::new(),
            unis: Vec::new(),
            cur: None,
            bbox: [0; 4],
            zbox: [0; 4],
            depth_written: false,
            fb_cmd: u64::MAX,
        });
        if !collecting {
            self.ready(c);
        }
        self.rewatch();
    }

    /// La passe est encodée et une autre commence sur la même cible.
    fn break_pass(&mut self, st: &State) {
        self.end_pass();
        self.open_pass(st, false);
    }
    /// De même sans réglage sous la main : avant de changer une image dont les tracés enregistrés se servent.
    pub(crate) fn reopen(&mut self) {
        let Some(p) = self.pass.as_ref() else { return };
        let (target, h) = (p.target, self.surfs[p.c].h);
        self.end_pass();
        self.open_target(target, h, false);
    }
    /// L'image `s` peut-elle tenir `h` lignes sans recouvrir une autre surface ?
    fn can_grow(&self, s: usize, h: u32) -> bool {
        let x = &self.surfs[s];
        let r = (x.addr, x.addr + h * x.pitch());
        r.1 <= VRAM_SIZE && h * self.k <= self.max_dim() && self.surfs.iter().enumerate().all(|(i, o)| i == s || o.h == 0 || !(r.0 < o.range().1 && o.range().0 < r.1))
    }
    /// La passe en cours a-t-elle des tracés, sur une autre image que `c` ?
    pub(crate) fn pass_busy(&self, c: usize) -> bool {
        self.pass.as_ref().is_some_and(|p| p.c != c && (!p.draws.is_empty() || p.fc.is_some() || !p.head.is_empty()))
    }

    /// Profondeur de la passe (attachée dès qu'un tracé s'en sert).
    fn pass_depth(&mut self) -> usize {
        let p = self.pass.as_ref().unwrap();
        if let Some(d) = p.d {
            return d;
        }
        let (c, zb, zs) = (p.c, p.target.3 & (VRAM_SIZE - 1), p.target.4);
        let (w, h) = (self.surfs[c].w, self.surfs[c].h);
        let d = self.depth_surf(zb, zs, w, h);
        self.pass.as_mut().unwrap().d = Some(d);
        self.rewatch();
        d
    }

    /// Effacement de tête : gardé s'il peut faire partie d'un effacement de toute l'image (vrai).
    fn head(&mut self, st: &Arc<State>, plan: &Plan, p: &Prim) -> bool {
        let pass = self.pass.as_mut().unwrap();
        let s = &self.surfs[pass.c];
        let full = plan.f0 >> F_MASK_SHIFT & 15 == if st.fmt == 0 { 7 } else { 15 };
        if !plan.clear || !full || p.kind != Kind::Rect {
            return false;
        }
        let (a, b) = (p.v[0], p.v[1]);
        let z = b.z.clamp(0.0, 65535.0) as u32;
        if z < st.zmin || z > st.zmax {
            return false;
        }
        let (l, r) = (((a.x.min(b.x) + 7) >> 4).max(st.sc.0), (((a.x.max(b.x) + 7) >> 4) - 1).min(st.sc.2));
        let (t, o) = (((a.y.min(b.y) + 7) >> 4).max(st.sc.1), (((a.y.max(b.y) + 7) >> 4) - 1).min(st.sc.3));
        let color = quant(b.c, st.fmt);
        let zc = st.clear_depth.then_some(z);
        if !pass.head.is_empty() && (pass.head_c != color || pass.head_z != zc) {
            return false;
        }
        if t > 0 || o + 1 < s.h as i32 || l > pass.covered || r < l {
            return false;
        }
        pass.covered = pass.covered.max(r + 1);
        pass.head_c = color;
        pass.head_z = zc;
        pass.head.push((st.clone(), Prim { kind: p.kind, v: p.v, state: 0, flat: p.flat, swap: p.swap, lod: p.lod }));
        if pass.covered >= s.w.min(480) as i32 {
            // Toute l'image : l'effacement sera celui de la passe.
            let c = pass.c;
            pass.collecting = false;
            pass.fc = Some(Fc { color, depth: zc });
            pass.bbox = [0, 0, pass.covered as u32, s.h];
            pass.head.clear();
            self.stats.clears += 1;
            self.surfs[c].alpha_ok = true;
            self.surfs[c].stencil_in = None;
            self.surfs[c].patches.clear();
            if zc.is_some() {
                let d = self.pass_depth();
                let pass = self.pass.as_mut().unwrap();
                pass.zbox = pass.bbox;
                pass.depth_written = true;
                if st.fmt != 0 {
                    self.claim(c, d);
                    self.surfs[c].stencil_in = Some(d);
                }
            }
            // Images compatibles entièrement recouvertes : leur contenu n'a plus cours.
            let xr = self.surfs[c].range();
            for y in 0..self.surfs.len() {
                if y != c && self.surfs[y].compat(&self.surfs[c]) && self.surfs[y].dirty_range().is_some_and(|d| d.0 >= xr.0 && d.1 <= xr.1) {
                    let s = &mut self.surfs[y];
                    s.dirty = None;
                    s.valid = false;
                }
            }
        }
        true
    }

    /// Les effacements de tête ne couvrent pas tout : dessinés comme les autres tracés.
    fn resolve_head(&mut self) {
        let pass = self.pass.as_mut().unwrap();
        pass.collecting = false;
        let head = std::mem::take(&mut pass.head);
        let c = pass.c;
        self.ready(c);
        for (st, p) in head {
            let plan = self.plan_of(&st).unwrap();
            self.derive(&st, plan, 0, true);
            self.record(&p);
        }
    }

    /// Réglage courant de la passe refait pour `st`.
    fn derive(&mut self, st: &Arc<State>, plan: Plan, cmd: u64, rect: bool) {
        let fmt = st.fmt;
        let mut c = self.pass.as_ref().unwrap().c;
        if height_of(st) > self.surfs[c].h {
            self.end_pass();
            self.open_pass(st, false);
            c = self.pass.as_ref().unwrap().c;
        }
        if plan.needs_alpha && !self.surfs[c].alpha_ok {
            self.break_pass(st);
            self.fix_alpha(c);
        }
        // Stencil : reflet de l'alpha tenu par le processeur graphique, refait s'il le faut.
        let (mut f0, mut f1, mut sref) = (plan.f0, 0, 0);
        // L'alpha de l'image ne suivra plus après ce tracé (noté à la fin : d'ici là il peut être refait).
        let mut stale = false;
        let mut sten = |s: &Sten| {
            f0 |= F_STENCIL | s.func << F_SFUNC_SHIFT | s.ops[0] << F_SFAIL_SHIFT | s.ops[1] << F_ZFAIL_SHIFT;
            f1 = s.ops[2] | s.rmask << 8 | s.wmask << 16;
            sref = s.sref;
        };
        if let Some(s) = &plan.sten {
            let d = self.pass_depth();
            let valid = self.surfs[c].stencil_in == Some(d);
            if s.need_test || !s.direct {
                if !valid && !self.fault(4) {
                    self.break_pass(st);
                    let d = self.pass_depth();
                    self.mirror(c, d);
                }
                sten(s);
                stale = !s.direct && !self.fault(5);
            } else if valid {
                if s.exact {
                    sten(s);
                } else {
                    // Le reflet est abandonné : l'alpha doit d'abord être juste partout.
                    if !self.surfs[c].alpha_ok {
                        self.break_pass(st);
                        self.fix_alpha(c);
                    }
                    self.surfs[c].stencil_in = None;
                }
            }
        } else if plan.clear && plan.clear_alpha && fmt != 0 {
            // L'effacement écrit l'alpha lui-même et peut abandonner le reflet (alpha qui varie) : alpha d'abord juste.
            if !self.surfs[c].alpha_ok && !self.fault(28) {
                self.break_pass(st);
                self.fix_alpha(c);
            }
            if let Some(d) = self.surfs[c].stencil_in {
                if self.pass_depth() == d && !self.fault(6) {
                    sten(&Sten { func: 1, ops: [0, 0, 2], rmask: 0xFF, wmask: 0xFF, ..Default::default() });
                } else {
                    self.surfs[c].stencil_in = None;
                }
            }
        }
        // Texture.
        let mut m0 = plan.m0;
        let mut ftex = [0f32; 4];
        let (mut surf, mut levels, mut feedback) = (None, 1, false);
        let mut bgs: [Option<(wgpu::BindGroup, u32)>; 2] = [None, None];
        if let (Some(img), false) = (&st.tex, plan.clear) {
            m0 |= st.func << FUNC_SHIFT | if st.tex_alpha { TEXA } else { 0 } | if st.double { DBL } else { 0 } | if st.clamp_u { CLAMP_U } else { 0 } | if st.clamp_v { CLAMP_V } else { 0 };
            match img.fb {
                Some((s, ox, oy)) => {
                    let s = s as usize;
                    m0 |= TEX_FB;
                    // La texture dépasse les lignes tenues ici : image agrandie si rien d'autre n'occupe la place.
                    let need = (oy + img.levels[0].h).min((VRAM_SIZE - self.surfs[s].addr) / self.surfs[s].pitch());
                    if need > self.surfs[s].h && self.can_grow(s, need) {
                        if s == c {
                            self.end_pass();
                            self.grow(s, need);
                            self.open_pass(st, false);
                        } else {
                            self.grow(s, need);
                        }
                    }
                    ftex = [ox as f32, oy as f32, img.levels[0].w as f32, img.levels[0].h as f32];
                    if s == c && !self.fault(7) {
                        // Texture de l'image où l'on dessine : copie faite à chaque commande de tracé.
                        feedback = true;
                        if self.pass.as_ref().unwrap().fb_cmd != cmd {
                            self.break_pass(st);
                            if !self.surfs[c].alpha_ok {
                                self.fix_alpha(c);
                            }
                            self.snapshot(c);
                            self.pass.as_mut().unwrap().fb_cmd = cmd;
                        }
                        surf = Some((s, true));
                    } else {
                        if self.surfs[s].tex.is_none() {
                            let h = self.surfs[s].h.max(1);
                            self.grow(s, h);
                        }
                        // Même mémoire que l'image où l'on dessine, vue sous un autre format : refaite d'après
                        // elle à chaque commande de tracé (voir `ready`).
                        let (rs, rc) = (self.surfs[s].range(), self.surfs[c].range());
                        feedback = self.surfs[s].compat(&self.surfs[c]) && rs.0 < rc.1 && rc.0 < rs.1;
                        self.ready(s);
                        surf = Some((s, false));
                    }
                }
                None => {
                    m0 |= TEX_CPU;
                    let sampler = (st.clamp_u as usize) << 1 | (st.clamp_v as usize) << 2;
                    let (bg, id, n) = self.tex_group(img, sampler);
                    bgs[0] = Some((bg, id));
                    levels = n.min(img.levels.len() as u32);
                    if st.mip == 2 && img.levels.len() > 1 {
                        m0 |= MIPBLEND;
                    }
                }
            }
        } else {
            bgs[0] = Some(self.white.clone());
            bgs[1] = bgs[0].clone();
        }
        // Mélange exact : rectangle d'un traitement d'image (texture dessinée ou aucune) ; le mélange est calculé
        // par le programme d'après une copie de l'image, faite une fois par commande de tracé et comptée par image
        // affichée. Le mélange du matériel, à une unité près, suffit ailleurs.
        let (mut m1, mut two, mut fix, mut bc, mut dst) = (plan.m1, plan.two && rect, plan.fix, plan.bc, None);
        if let (Some((sf, df, eq)), true) = (plan.exact, rect && (surf.is_some() || st.tex.is_none()) && self.hw_blend_cmd != cmd && !self.o.no_exact) {
            if self.pass.as_ref().unwrap().fb_cmd != cmd && self.exact_left > 0 {
                self.exact_left -= 1;
                self.break_pass(st);
                if !self.surfs[c].alpha_ok {
                    self.fix_alpha(c);
                }
                self.snapshot(c);
                self.pass.as_mut().unwrap().fb_cmd = cmd;
            }
            if self.pass.as_ref().unwrap().fb_cmd == cmd {
                m1 = EXACT | sf << 16 | df << 20 | eq << 24 | plan.m1 & AOUT;
                if st.dither.is_some() && self.k == 1 {
                    m0 |= DITHER;
                }
                f0 &= !(7 << F_OP_SHIFT | 7 << F_SRC_SHIFT | 7 << F_DST_SHIFT);
                (two, fix, bc) = (false, st.fix, u32::MAX);
                dst = Some(self.surf_group(c, false, true).0);
            }
        }
        // Profondeur attachée (après les ruptures de passe ci-dessus, qui la détachent).
        if plan.uses_depth || f0 & F_STENCIL != 0 {
            self.pass_depth();
        }
        if stale {
            self.surfs[c].alpha_ok = false;
        }
        if self.fault(14) {
            f0 &= !F_ZWRITE;
        }
        if self.fault(16) {
            m0 &= !(CLAMP_U | CLAMP_V);
        }
        // Bloc d'uniformes.
        let s = &self.surfs[c];
        let mut u = [0u32; UNI / 4];
        let f = |x: f32| x.to_bits();
        u[0] = f(2.0 / s.w as f32);
        u[1] = f(2.0 / s.h as f32);
        u[2] = f(self.k as f32);
        u[3] = f(surf.map_or(3, |(x, _)| self.surfs[x].fmt) as f32);
        u[4] = f(st.zmin as f32);
        u[5] = f(st.zmax as f32);
        u[6] = f(plan.alpha_out);
        u[8] = m0;
        let m1 = m1 | if two { DPOS } else { 0 };
        u[9] = m1;
        u[12..16].copy_from_slice(&plan.test);
        u[16] = st.fog_col & 0xFF_FFFF;
        u[17] = st.env & 0xFF_FFFF;
        u[18] = fix.0 & 0xFF_FFFF;
        u[19] = fix.1 & 0xFF_FFFF;
        if self.fault(15) {
            u[12] = u[12].wrapping_add(1) & 255;
        }
        if self.fault(20) {
            u[16] = u[16].swap_bytes() >> 8;
        }
        for i in 0..4 {
            u[20 + i] = f(ftex[i]);
        }
        if let Some(m) = &st.dither {
            for i in 0..16 {
                u[24 + i] = m[if self.fault(11) { i % 4 * 4 + i / 4 } else { i }] as i32 as u32;
            }
        }
        super::dbg(|| {
            format!("fb {:08x}/{} fmt{} z {:08x}/{} sc {:?} key {:08x} {:08x} {:08x} {:08x} fix {:06x} {:06x} test {:x?} ftex {:?} surf {:?} tex {:?} blend {:?} sten {:?} at {:?} ct {:?} thr {} clear {} mask {:08x}", st.fb, st.fb_stride, st.fmt, st.zb, st.zb_stride, st.sc, m0, plan.m1, f0, f1, plan.fix.0, plan.fix.1, plan.test, ftex, surf, st.tex.as_ref().map(|i| (i.levels[0].w, i.levels[0].h, i.levels.len())), st.blend, st.stencil, st.atest, st.ctest, st.through, st.clear, st.mask)
        });
        let fault12 = self.fault(12) as u32;
        let pass = self.pass.as_mut().unwrap();
        let uni = (pass.unis.len() / UNI) as u32;
        // Un bloc par filtre (le programme général y lit son réglage), puis ceux du second tracé.
        let nlin = if m0 & 3 != 0 { 2 } else { 1 };
        for m in if two { vec![m1, DNEG] } else { vec![m1] } {
            for l in 0..nlin {
                u[8] = m0 | l * LINEAR;
                u[9] = m;
                pass.unis.extend_from_slice(bytemuck::cast_slice(&u));
            }
        }
        let uni2 = two.then_some(uni + nlin);
        let x1 = (st.sc.2 as u32 + (fault12 == 0) as u32).min(s.w);
        let y1 = (st.sc.3 as u32 + 1).min(s.h);
        let sc = [(st.sc.0 as u32).min(x1), (st.sc.1 as u32).min(y1), x1, y1];
        pass.cur = Some(Cur { st: st.clone(), cmd, plan, key: [m0, m1, f0, f1], uni, uni2, rect, dst, ebox: [0; 4], bc, bgs, surf, levels, sc, sref, feedback });
    }

    /// Primitive ajoutée à la passe avec le réglage courant.
    fn record(&mut self, p: &Prim) {
        let (k, fault) = (self.k, if cfg!(test) { self.o.fault } else { 0 });
        let Some(pass) = self.pass.as_mut() else { return };
        let Some(cur) = pass.cur.as_mut() else { return };
        let st = &*cur.st;
        let v0 = (pass.verts.len() as u64 / VSIZE) as u32;
        let o = &mut pass.verts;
        // Niveau de la texture et filtre, constants sur la primitive comme en logiciel.
        // Lignes et points : toujours le niveau 0 et le filtre d'agrandissement, comme en logiciel.
        let plod = if matches!(p.kind, Kind::Line | Kind::Point) { 0.0 } else { p.lod };
        let lin = if plod > 0.0 { st.min_linear } else { st.mag_linear };
        let mut lod = 0.0;
        if plod > 0.0 && st.mip != 0 && st.tex.as_ref().is_some_and(|i| i.levels.len() > 1) {
            let n = st.tex.as_ref().unwrap().levels.len();
            if st.mip == 2 {
                let l = plod.min((n - 1) as f32);
                let (a, f) = (l as usize, ((l - l.floor()) * 16.0) as u32);
                let f = if a + 1 >= n.min(cur.levels as usize) { 0 } else { f };
                lod = a.min(cur.levels as usize - 1) as f32 + f as f32 / 16.0;
            } else {
                lod = ((plod + 0.5) as usize).min(n - 1).min(cur.levels as usize - 1) as f32;
            }
        }
        let zq = |z: f32| z.clamp(0.0, 65535.0) as u32 as f32;
        let mut sref = cur.sref;
        let mut unsync = false;
        // Rectangle de pixels touchés (pixels de la console).
        let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        let quad = |o: &mut Vec<u8>, xa: f32, ya: f32, xb: f32, yb: f32, z: f32, uv: [[f32; 2]; 4], c: u32, s: u32, f: f32| {
            let pts = [(xa, ya, uv[0]), (xb, ya, uv[1]), (xa, yb, uv[2]), (xb, ya, uv[1]), (xb, yb, uv[3]), (xa, yb, uv[2])];
            for (x, y, t) in pts {
                vtx(o, x, y, z, t[0], t[1], 1.0, c, s, f, lod);
            }
        };
        match p.kind {
            Kind::Tri => {
                let v = &p.v;
                let flat = v[0].z == v[1].z && v[0].z == v[2].z;
                for a in v {
                    x0 = x0.min((a.x + 7) >> 4);
                    y0 = y0.min((a.y + 7) >> 4);
                    x1 = x1.max((a.x + 8) >> 4);
                    y1 = y1.max((a.y + 8) >> 4);
                }
                // Hors du découpage : rien à écrire.
                let sc = cur.sc;
                if (x0.max(0) as u32).max(sc[0]) >= (x1.max(0) as u32).min(sc[2]) || (y0.max(0) as u32).max(sc[1]) >= (y1.max(0) as u32).min(sc[3]) {
                    return;
                }
                let one = |a: &SV| {
                    let z = if flat { zq(a.z) } else { a.z };
                    [(a.x as f32 / 16.0).to_bits(), (a.y as f32 / 16.0).to_bits(), z.to_bits(), a.u.to_bits(), a.v.to_bits(), a.q.to_bits(), a.c, a.s, a.f.to_bits(), lod.to_bits()]
                };
                o.extend_from_slice(bytemuck::cast_slice(&[one(&v[0]), one(&v[1]), one(&v[2])]));
                if cur.plan.clear {
                    sref = quanta(v[2].c >> 24, st.fmt);
                    // Alpha qui varie dans le triangle : une seule référence de stencil ne peut pas le suivre.
                    unsync = v.iter().any(|a| quanta(a.c >> 24, st.fmt) != sref);
                }
            }
            Kind::Rect => {
                let (a, b) = (p.v[0], p.v[1]);
                let (xa, xb, ua, ub) = if a.x <= b.x { (a.x, b.x, a.u, b.u) } else { (b.x, a.x, b.u, a.u) };
                let (ya, yb, va, vb) = if a.y <= b.y { (a.y, b.y, a.v, b.v) } else { (b.y, a.y, b.v, a.v) };
                if xa == xb || ya == yb {
                    return;
                }
                let uv = if p.swap && fault != 9 {
                    // Quart de tour : u suit y et v suit x.
                    let (u0, u1) = if a.y <= b.y { (a.u, b.u) } else { (b.u, a.u) };
                    let (w0, w1) = if a.x <= b.x { (a.v, b.v) } else { (b.v, a.v) };
                    [[u0, w0], [u0, w1], [u1, w0], [u1, w1]]
                } else {
                    [[ua, va], [ub, va], [ua, vb], [ub, vb]]
                };
                quad(o, xa as f32 / 16.0, ya as f32 / 16.0, xb as f32 / 16.0, yb as f32 / 16.0, zq(b.z), uv, if fault == 10 { a.c } else { b.c }, b.s, b.f);
                (x0, y0, x1, y1) = ((xa + 7) >> 4, (ya + 7) >> 4, (xb + 7) >> 4, (yb + 7) >> 4);
                if cur.plan.clear {
                    sref = if fault == 13 { b.c >> 24 } else { quanta(b.c >> 24, st.fmt) };
                }
            }
            Kind::Line => {
                // Mêmes pixels que le dessin logiciel, un carré par pixel.
                let (a, b) = (p.v[0], p.v[1]);
                unsync = cur.plan.clear && !p.flat && quanta(a.c >> 24, st.fmt) != quanta(b.c >> 24, st.fmt);
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                let n = (dx.abs().max(dy.abs()) >> 4).max(1);
                for i in (fault == 23) as i32..n {
                    let t = i as f32 / n as f32;
                    let (x, y) = ((a.x as f32 + dx as f32 * t) as i32 >> 4, (a.y as f32 + dy as f32 * t) as i32 >> 4);
                    if y < st.sc.1 || y > st.sc.3 || x < st.sc.0 || x > st.sc.2 {
                        continue;
                    }
                    let m = |p: f32, q: f32| p + (q - p) * t;
                    let mc = |p: u32, q: u32| {
                        let f = |i: u32| m((p >> (8 * i) & 255) as f32, (q >> (8 * i) & 255) as f32) as u32;
                        f(0) | f(1) << 8 | f(2) << 16 | f(3) << 24
                    };
                    let (c, s) = if p.flat { (b.c, b.s) } else { (mc(a.c, b.c), mc(a.s, b.s)) };
                    let q = 1.0 / m(a.q, b.q);
                    let (u, w) = (m(a.u, b.u) * q, m(a.v, b.v) * q);
                    quad(o, x as f32, y as f32, (x + 1) as f32, (y + 1) as f32, zq(m(a.z, b.z)), [[u, w]; 4], c, s, m(a.f, b.f));
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x + 1);
                    y1 = y1.max(y + 1);
                    if cur.plan.clear {
                        sref = quanta(c >> 24, st.fmt);
                    }
                }
            }
            Kind::Point => {
                let a = p.v[0];
                let (x, y) = (if fault == 24 { (a.x + 8) >> 4 } else { a.x >> 4 }, a.y >> 4);
                if y < st.sc.1 || y > st.sc.3 || x < st.sc.0 || x > st.sc.2 {
                    return;
                }
                quad(o, x as f32, y as f32, (x + 1) as f32, (y + 1) as f32, zq(a.z), [[a.u / a.q, a.v / a.q]; 4], a.c, a.s, a.f);
                (x0, y0, x1, y1) = (x, y, x + 1, y + 1);
                if cur.plan.clear {
                    sref = quanta(a.c >> 24, st.fmt);
                }
            }
        }
        let n = (o.len() as u64 / VSIZE) as u32 - v0;
        if n == 0 {
            return;
        }
        let sc = cur.sc;
        let r = [(x0.max(0) as u32).max(sc[0]), (y0.max(0) as u32).max(sc[1]), (x1.max(0) as u32).min(sc[2]), (y1.max(0) as u32).min(sc[3])];
        if r[0] >= r[2] || r[1] >= r[3] {
            o.truncate((v0 as u64 * VSIZE) as usize);
            return;
        }
        join(&mut pass.bbox, r);
        if unsync && cur.plan.clear_alpha {
            self.surfs[pass.c].stencil_in = None;
        }
        if cur.dst.is_some() {
            join(&mut cur.ebox, r);
        }
        if cur.plan.writes_depth {
            join(&mut pass.zbox, r);
            pass.depth_written = true;
        }
        let mut key = cur.key;
        let slot = lin as usize;
        if key[0] & 3 != 0 && lin {
            key[0] |= LINEAR;
        }
        let _ = k;
        self.stats.prims += 1;
        // Groupe de liaison de la texture (les deux filtres ne sont demandés que s'ils servent).
        if cur.bgs[slot].is_none() {
            let (surf, st) = (cur.surf, cur.st.clone());
            let g = match surf {
                Some((s, copy)) => self.surf_group(s, lin, copy),
                None => {
                    let sampler = lin as usize | (st.clamp_u as usize) << 1 | (st.clamp_v as usize) << 2;
                    let (bg, id, _) = self.tex_group(st.tex.as_ref().unwrap(), sampler);
                    (bg, id)
                }
            };
            self.pass.as_mut().unwrap().cur.as_mut().unwrap().bgs[slot] = Some(g);
        }
        let pass = self.pass.as_mut().unwrap();
        let cur = pass.cur.as_ref().unwrap();
        let bg_id = cur.bgs[slot].as_ref().unwrap().1;
        let lu = (key[0] & LINEAR != 0) as u32;
        let uni = cur.uni + lu;
        if cur.uni2.is_none() {
            // Suite du tracé précédent (le cas de presque tous les triangles).
            if let Some(d) = pass.draws.last_mut() {
                if d.key == key && d.uni == uni && d.bg_id == bg_id && d.sc == sc && d.sref == sref && d.v0 + d.n == v0 {
                    d.n += n;
                    return;
                }
            }
        }
        let bg = cur.bgs[slot].as_ref().unwrap().0.clone();
        if let Some(u2) = cur.uni2 {
            // Chaque rectangle : mélange, puis part négative du tramage retranchée (image − source).
            let f = key[2];
            let f0 = 3 << F_OP_SHIFT | 6 << F_DST_SHIFT | (f >> F_MASK_SHIFT & 7) << F_MASK_SHIFT | f & 7 << F_ZFUNC_SHIFT | if f & F_STENCIL != 0 { F_STENCIL | f & 7 << F_SFUNC_SHIFT } else { 0 };
            let key2 = [key[0], DNEG, f0, key[3] & 0xFF00];
            if self.o.mode != 2 {
                self.pipes.hint(&key);
                self.pipes.hint(&key2);
            }
            pass.draws.push(Draw { key, uni, bg: bg.clone(), bg_id, sc, sref, bc: cur.bc, dst: None, v0, n });
            pass.draws.push(Draw { key: key2, uni: u2 + lu, bg, bg_id, sc, sref, bc: u32::MAX, dst: None, v0, n });
            return;
        }
        if self.o.mode != 2 {
            self.pipes.hint(&key);
        }
        pass.draws.push(Draw { key, uni, bg, bg_id, sc, sref, bc: cur.bc, dst: cur.dst.clone(), v0, n });
    }

    /// Passe en cours encodée.
    pub fn end_pass(&mut self) {
        if self.pass.as_ref().is_some_and(|p| p.collecting && !p.head.is_empty()) {
            self.resolve_head();
        }
        let Some(pass) = self.pass.take() else { return };
        if pass.draws.is_empty() && pass.fc.is_none() {
            self.rewatch();
            return;
        }
        let t0 = std::time::Instant::now();
        let c = pass.c;
        super::dbg(|| format!("pass c {c} d {:?} draws {} fc {} bbox {:?} zbox {:?} ; surfaces {:?}", pass.d, pass.draws.len(), pass.fc.is_some(), pass.bbox, pass.zbox, self.surfs.iter().map(|s| format!("{:06x}/{} f{} {}x{} v{} d{:?}", s.addr, s.stride, s.fmt, s.w, s.h, s.valid as u8, s.dirty)).collect::<Vec<_>>()));
        // Profondeur : remise à jour depuis la mémoire, sauf si la passe commence par l'effacer.
        let mut up_depth = None;
        if let Some(d) = pass.d {
            if pass.fc.is_some_and(|f| f.depth.is_some()) {
                self.surfs[d].dirty = None;
            } else if self.refresh(d) {
                up_depth = Some(self.stage(d));
            }
        }
        let ualign = self.ualign;
        let nuni = pass.unis.len() / UNI;
        self.room(pass.verts.len(), (nuni + 2) * ualign);
        let vbase = self.verts.len() as u64;
        self.verts.extend_from_slice(&pass.verts);
        let ubase = self.unis.len();
        for b in pass.unis.chunks_exact(UNI) {
            self.uniform(b);
        }
        let up = up_depth.map(|v| (self.util_group(&self.dummy.clone(), Some(&v)), self.util_params([self.k as f32, 0.0, 0.0, 0.0]), self.util.up_depth.clone()));
        let mode = self.o.mode;
        let pipes: Vec<wgpu::RenderPipeline> = pass.draws.iter().map(|d| self.pipes.get(&d.key, mode).0).collect();
        let s = &self.surfs[c];
        let (cw, ch, k) = (s.w, s.h, self.k);
        let cview = s.tex.as_ref().unwrap().1.clone();
        let (dview, real) = match pass.d {
            Some(d) => (self.surfs[d].tex.as_ref().unwrap().1.clone(), true),
            None => (self.scratch_view(cw, ch), false),
        };
        let color4 = |c: u32| wgpu::Color { r: (c & 255) as f64 / 255.0, g: (c >> 8 & 255) as f64 / 255.0, b: (c >> 16 & 255) as f64 / 255.0, a: (c >> 24) as f64 / 255.0 };
        let load = match pass.fc {
            Some(f) => wgpu::LoadOp::Clear(color4(f.color)),
            None => wgpu::LoadOp::Load,
        };
        let (zl, sl, store) = match (real, pass.fc) {
            (false, _) => (wgpu::LoadOp::Clear(0.0), wgpu::LoadOp::Clear(0), wgpu::StoreOp::Discard),
            (true, Some(Fc { depth: Some(z), color })) => (wgpu::LoadOp::Clear(if self.fault(3) { 0.0 } else { z as f32 / 65535.0 }), wgpu::LoadOp::Clear(if self.fault(25) { 0 } else { color >> 24 }), wgpu::StoreOp::Store),
            (true, _) => (wgpu::LoadOp::Load, wgpu::LoadOp::Load, wgpu::StoreOp::Store),
        };
        let (vbuf, ubg, white) = (self.vbuf.clone(), self.ubg.clone(), self.white.0.clone());
        {
            let mut rp = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cview, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dview, depth_ops: Some(wgpu::Operations { load: zl, store }), stencil_ops: Some(wgpu::Operations { load: sl, store }) }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some((bg, off, pipe)) = &up {
                rp.set_pipeline(pipe);
                rp.set_bind_group(0, bg, &[*off]);
                rp.draw(0..3, 0..1);
            }
            rp.set_vertex_buffer(0, vbuf.slice(vbase..));
            rp.set_bind_group(2, &white, &[]);
            let (mut last_key, mut last_bg, mut last_uni, mut last_bc) = (None, u32::MAX, u32::MAX, u32::MAX);
            for (d, pipe) in pass.draws.iter().zip(&pipes) {
                let (w, h) = ((d.sc[2] - d.sc[0]) * k, (d.sc[3] - d.sc[1]) * k);
                super::dbg(|| format!("  tracé {:08x} {:08x} {:08x} {:08x} uni {} tex {} découpe {:?} réf {} sommets {}+{} : {:?}", d.key[0], d.key[1], d.key[2], d.key[3], d.uni, d.bg_id, d.sc, d.sref, d.v0, d.n, bytemuck::cast_slice::<u8, f32>(&pass.verts[d.v0 as usize * 40..(d.v0 as usize + d.n.min(12) as usize) * 40]).chunks(10).map(|v| (v[0], v[1], v[2], v[3], v[4], v[5])).collect::<Vec<_>>()));
                if w == 0 || h == 0 {
                    continue;
                }
                if last_key != Some(d.key) {
                    rp.set_pipeline(pipe);
                    last_key = Some(d.key);
                }
                if last_uni != d.uni {
                    rp.set_bind_group(0, &ubg, &[(ubase + d.uni as usize * ualign) as u32]);
                    last_uni = d.uni;
                }
                if last_bg != d.bg_id {
                    rp.set_bind_group(1, &d.bg, &[]);
                    last_bg = d.bg_id;
                }
                if d.bc != u32::MAX && last_bc != d.bc {
                    let f = |x: u32| ((x & 255) as f64 * 2.0 + 1.0) / 512.0;
                    rp.set_blend_constant(wgpu::Color { r: f(d.bc), g: f(d.bc >> 8), b: f(d.bc >> 16), a: 0.0 });
                    last_bc = d.bc;
                }
                if let Some(g) = &d.dst {
                    rp.set_bind_group(2, g, &[]);
                }
                rp.set_scissor_rect(d.sc[0] * k, d.sc[1] * k, w, h);
                rp.set_stencil_reference(d.sref);
                rp.draw(d.v0..d.v0 + d.n, 0..1);
            }
        }
        // Suites : ce qui est plus récent ici qu'en mémoire.
        self.seq += 1;
        let (seq, frame) = (self.seq, self.frame_no);
        let s = &mut self.surfs[c];
        s.valid = true;
        s.age = seq;
        s.version += 1;
        s.drawn = frame;
        let mut b = s.dirty.unwrap_or([0; 4]);
        join(&mut b, pass.bbox);
        s.dirty = (b[0] < b[2]).then_some(b);
        if let Some(d) = pass.d {
            let s = &mut self.surfs[d];
            s.valid = true;
            if up.is_some() {
                s.age = seq;
            }
            if pass.depth_written {
                let mut b = s.dirty.unwrap_or([0; 4]);
                join(&mut b, pass.zbox);
                s.dirty = (b[0] < b[2]).then_some(b);
                s.age = seq;
            }
        }
        self.stats.passes += 1;
        self.stats.draws += pass.draws.len() as u64;
        self.rewatch();
        self.stats.time += t0.elapsed().as_secs_f64();
    }
}

/// Couleur ramenée aux bits du format (comme écrite puis relue).
fn quant(c: u32, fmt: u32) -> u32 {
    if fmt == 3 {
        return c;
    }
    let e = crate::psp::ge::expand(crate::psp::ge::pack(c, fmt), fmt);
    if fmt == 0 {
        e | 0xFF00_0000
    } else {
        e
    }
}
