//! GXM : contextes, programmes, surfaces, textures, dessins, file d'affichage.
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::gpu;
use super::gxp::{self, Gxp};
use super::hle::thread::Wait;
use super::hle::F;
use super::raster::{self, Blend, DepthBuf, Draw, Fragment, Stencil, Target, Vert, VARS};
use super::tex::{self, Image, Sampler, TexWords};
use super::usse::{self, Ctx, Env, Program, RunFn};
use super::{Vita, DQ_LOOP};
use crate::arm7::Mem;
use crate::jit::{hash, Jit};

const E_ALREADY: u32 = 0x805B_0001;
const E_VALUE: u32 = 0x805B_0003;
const E_POINTER: u32 = 0x805B_0004;
const E_NOT_WITHIN: u32 = 0x805B_0006;
const E_WITHIN: u32 = 0x805B_0007;
const E_NULL_PROGRAM: u32 = 0x805B_0008;

pub struct VertexProgram {
    pub gxp: Arc<Gxp>,
    pub run: Option<RunFn>,
    /// (flux, décalage, format, composantes, premier PA, genre du paramètre, composantes du paramètre, brut).
    attrs: Vec<(u32, u32, u32, u32, u32, u32, u32, bool)>,
    /// (pas, source d'index).
    streams: Vec<(u32, u32)>,
}

#[derive(Clone)]
struct Side {
    depth_func: u32,
    depth_write: bool,
    stencil: Stencil,
    reference: u8,
    width: u32,
    bias: (i32, i32),
    enable: bool,
}

#[derive(Clone)]
struct Stage {
    tex: [TexWords; 16],
    buffers: [u32; 16],
    default: u32,
    ring: (u32, u32, u32),
}

pub struct Scene {
    target: Target,
    depth: DepthBuf,
    depth_key: u32,
    store: bool,
    /// Reprise de la profondeur gardée, valeurs de fond, vidages faits par le processeur graphique.
    load: bool,
    bg: (f32, u8),
    gpu_flushes: u32,
    draws: Vec<Draw>,
}

struct Cx {
    vprog: u32,
    fprog: u32,
    streams: [u32; 16],
    v: Stage,
    f: Stage,
    front: Side,
    back: Side,
    two_sided: bool,
    cull: u32,
    region: (u32, [i32; 4]),
    viewport: [f32; 6],
    viewport_on: bool,
    scene: Option<Scene>,
}

#[derive(Clone)]
struct Cached {
    hash: u64,
    scene: u64,
    img: Arc<Image>,
}

pub struct Gxm {
    jit: Jit,
    dir: Option<PathBuf>,
    /// Programmes traduits, par contenu.
    code: BTreeMap<u64, Vec<u8>>,
    ready: HashMap<u64, RunFn>,
    unsaved: usize,
    contexts: BTreeMap<u32, Cx>,
    gxps: HashMap<u32, Arc<Gxp>>,
    pub vprogs: BTreeMap<u32, Arc<VertexProgram>>,
    pub fprogs: BTreeMap<u32, Arc<Fragment>>,
    textures: HashMap<[u32; 5], Cached>,
    depths: HashMap<u32, DepthBuf>,
    scene_id: u64,
    notif: u32,
    init: bool,
    // File d'affichage.
    queue: super::DisplayQueue,
    pending: u32,
    max_pending: u32,
    callback: u32,
    data_size: u32,
    slots: Vec<u32>,
    next_slot: usize,
    thread: u32,
    pub verify: bool,
    pub checked: u64,
    pub mismatches: u64,
    pub report: Vec<String>,
    pub draws: u64,
    pub vertices: u64,
    pub triangles: u64,
    pub pixels: u64,
    pub scenes: u64,
    pub time: f64,
    pub compiled: u64,
    threads: usize,
    /// Dessin sur le processeur graphique (None : dessin logiciel).
    pub gpu: Option<Box<gpu::Gpu>>,
}

impl Gxm {
    pub fn new(dir: Option<&Path>) -> Result<Gxm, String> {
        let mut g = Gxm {
            jit: Jit::new(dir.map(|d| d.join("gxm")).as_deref().map(|d| {
                let _ = std::fs::create_dir_all(d);
                d
            }), 0)?,
            dir: dir.map(Path::to_path_buf),
            code: BTreeMap::new(),
            ready: HashMap::new(),
            unsaved: 0,
            contexts: BTreeMap::new(),
            gxps: HashMap::new(),
            vprogs: BTreeMap::new(),
            fprogs: BTreeMap::new(),
            textures: HashMap::new(),
            depths: HashMap::new(),
            scene_id: 1,
            notif: 0,
            init: false,
            queue: Default::default(),
            pending: 0,
            max_pending: 1,
            callback: 0,
            data_size: 0,
            slots: Vec::new(),
            next_slot: 0,
            thread: 0,
            verify: false,
            checked: 0,
            mismatches: 0,
            report: Vec::new(),
            draws: 0,
            vertices: 0,
            triangles: 0,
            pixels: 0,
            scenes: 0,
            time: 0.0,
            compiled: 0,
            threads: std::thread::available_parallelism().map_or(4, |n| n.get()).min(8),
            gpu: None,
        };
        g.load_cache();
        Ok(g)
    }
    pub fn stats(&self) -> String {
format!("GXM {:.2} s ({} scènes, {} dessins, {} sommets, {} triangles, {:.1} Mpixels, {} programmes traduits){}", self.time, self.scenes, self.draws, self.vertices, self.triangles, self.pixels as f64 / 1e6, self.compiled, self.gpu.as_ref().map_or(String::new(), |g| format!(", {}", g.stats_line())))
    }
    fn cache_file(&self) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("gxm-{}.bin", std::env::consts::ARCH)))
    }
    fn version() -> u64 {
        hash(include_str!("usse.rs").as_bytes()) ^ hash(include_str!("gxp.rs").as_bytes()).rotate_left(9)
    }
    fn load_cache(&mut self) {
        let Some(d) = self.cache_file().and_then(|p| std::fs::read(p).ok()) else { return };
        if d.len() < 8 || d[..8] != Self::version().to_le_bytes() {
            return;
        }
        let mut at = 8;
        while at + 12 <= d.len() {
            let k = u64::from_le_bytes(d[at..at + 8].try_into().unwrap());
            let n = u32::from_le_bytes(d[at + 8..at + 12].try_into().unwrap()) as usize;
            at += 12;
            let Some(b) = d.get(at..at + n) else { break };
            if let Ok(f) = self.jit.place(b) {
                // SAFETY : code produit par ce traducteur.
                self.ready.insert(k, unsafe { std::mem::transmute::<usize, RunFn>(f as usize) });
                self.code.insert(k, b.to_vec());
            }
            at += n;
        }
    }
    pub fn save_cache(&mut self) {
        let Some(p) = self.cache_file().filter(|_| self.unsaved > 0) else { return };
        let mut out = Self::version().to_le_bytes().to_vec();
        for (k, b) in &self.code {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, out).is_ok() && std::fs::rename(&tmp, &p).is_ok() {
            self.unsaved = 0;
        }
    }
    /// Code machine d'un programme.
    pub fn compile(&mut self, key: u64, p: &Program) -> Result<RunFn, String> {
        if let Some(&f) = self.ready.get(&key) {
            return Ok(f);
        }
        let func = usse::translate(p, &*self.jit.isa);
        let (f, b) = self.jit.compile_code(0, func)?;
        let f = unsafe { std::mem::transmute::<usize, RunFn>(f as usize) };
        self.compiled += 1;
        self.unsaved += 1;
        self.ready.insert(key, f);
        self.code.insert(key, b);
        Ok(f)
    }
    fn gxp(&mut self, m: &Mem, p: u32) -> Option<Arc<Gxp>> {
        if !gxp::valid(m, p) {
            return None;
        }
        let h = crate::jit::hash_fast(m.slice(p, m.r32(p + 8)));
        if let Some(g) = self.gxps.get(&p) {
            if g.hash == h {
                return Some(g.clone());
            }
        }
        let g = Arc::new(Gxp::parse(m, p)?);
        self.gxps.insert(p, g.clone());
        Some(g)
    }
    /// `direct` : la texture peut rester une image tenue sur le processeur graphique (lue par lui seul).
    fn texture(&mut self, m: &Mem, t: &TexWords, direct: bool) -> Option<Sampler> {
        let n = tex::size(t);
        if t.data() == 0 || !m.ok(t.data(), n.max(1)) {
            return None;
        }
        if let Some(g) = self.gpu.as_mut() {
            if let Some(id) = direct.then(|| g.direct(t)).flatten() {
                return Some(Sampler::surface(t, id));
            }
            g.need(t.data(), n);
        }
        let key = [t.0[0] & 0x87FE_0E06, t.0[1], t.0[2], t.0[3] & 0x7FFF_FFFF, 0];
        let hit = self.textures.get(&key).cloned();
        if let Some(c) = hit.as_ref().filter(|c| c.scene == self.scene_id) {
            return Some(Sampler::new(t, c.img.clone()));
        }
        let mut h = crate::jit::hash_mem(m.slice(t.data(), n));
        if matches!(t.format() >> 24, 0x94 | 0x95) {
            h = h.rotate_left(1) ^ crate::jit::hash_fast(m.slice(t.palette(), if t.format() >> 24 == 0x94 { 64 } else { 1024 }));
        }
        let img = match hit {
            Some(c) if c.hash == h => c.img,
            _ => {
                let i = tex::decode(m, t);
                if i.unknown && !self.report.iter().any(|r| r.contains("texture")) {
                    self.report.push(format!("texture de format {:08x} non gérée", t.format()));
                }
                Arc::new(i)
            }
        };
        if self.textures.len() > 2048 {
            self.textures.clear();
        }
        self.textures.insert(key, Cached { hash: h, scene: self.scene_id, img: img.clone() });
        Some(Sampler::new(t, img))
    }
    fn samplers(&mut self, m: &Mem, g: &Gxp, s: &Stage, direct: bool) -> Vec<Option<Sampler>> {
        let mut out: Vec<Option<Sampler>> = Vec::new();
        let mut units: Vec<u32> = g.samplers.iter().map(|s| s.1).collect();
        units.extend(g.inputs.iter().filter_map(|i| if let gxp::Input::Tex { unit, .. } = i { Some(*unit) } else { None }));
        units.sort_unstable();
        units.dedup();
        for u in units.into_iter().filter(|&u| u < 16) {
            if out.len() <= u as usize {
                out.resize(u as usize + 1, None);
            }
            out[u as usize] = self.texture(m, &s.tex[u as usize], direct);
        }
        out
    }
    /// Registres secondaires d'un dessin : uniformes, constantes, adresses, puis programme secondaire.
    fn secondary(&mut self, m: &Mem, g: &Gxp, s: &Stage, smp: &[Option<Sampler>]) -> Vec<u32> {
        let mut sa = vec![0u32; 256];
        for &(k, base, size) in &g.containers {
            let (src, n) = match k {
                14 => (s.default, size.min(g.default_size)),
                0..=13 if g.buffer_flags >> (2 * k) & 1 != 0 => (s.buffers[k as usize], size),
                _ => continue,
            };
            if src == 0 {
                continue;
            }
            for i in 0..n.min(256) {
                if let Some(w) = sa.get_mut((base + i) as usize) {
                    *w = m.r32(src + 4 * i);
                }
            }
        }
        for &(r, v) in &g.literals {
            if let Some(w) = sa.get_mut(r as usize) {
                *w = v;
            }
        }
        for &(k, r, off) in &g.ubufs {
            let a = match k {
                0..=13 => s.buffers[k as usize],
                14 => s.default,
                16 => g.literal_data,
                _ => 0,
            };
            if let Some(w) = sa.get_mut(r as usize) {
                *w = a.wrapping_add(off);
            }
        }
        if g.has_secondary {
            let mut c = Ctx::new();
            c.helpers[0] = usse::helper as *const () as usize;
            for (i, v) in sa.iter().enumerate() {
                c.sa[i] = [*v; 4];
            }
            self.run(m, g, &g.secondary, g.hash ^ 0x5EC0_0000, smp, &mut c);
            for (i, v) in sa.iter_mut().enumerate() {
                *v = c.sa[i][0];
            }
        }
        sa
    }
    fn run(&mut self, m: &Mem, g: &Gxp, p: &Program, key: u64, smp: &[Option<Sampler>], c: &mut Ctx) {
        usse::reset(c);
        let mem = *m;
        let rd = move |a: u32, n: u32| match n {
            1 => mem.r8(a) as u32,
            2 => mem.r16(a) as u32,
            _ => mem.r32(a),
        };
        let wr = move |a: u32, v: u32, n: u32| match n {
            1 => mem.w8(a, v as u8),
            2 => mem.w16(a, v as u16),
            _ => mem.w32(a, v),
        };
        // Sommets : pas de dérivées, niveau demandé ou le premier.
        let sample = |c: &mut Ctx, sa: u32, arg: u32, _: u32| {
            let unit = g.samplers.iter().find(|s| s.0 == sa).map_or(usize::MAX, |s| s.1 as usize);
            for l in 0..4 {
                let co: [f32; 3] = std::array::from_fn(|i| f32::from_bits(c.tmp[i][l]));
                let lod = if arg & 15 == 0 { 0.0 } else { f32::from_bits(c.tmp[3][l]) };
                let r = smp.get(unit).and_then(|s| s.as_ref()).map_or([0.0, 0.0, 0.0, 1.0], |s| s.sample(co, lod));
                for k in 0..4 {
                    c.tmp[16 + k][l] = r[k].to_bits();
                }
            }
        };
        let env = Env { sample: &sample, read: &rd, write: &wr };
        c.user = &env as *const Env as usize;
        match self.compile(key, p) {
            Ok(f) => {
                if self.verify {
                    let mut o = Ctx::new();
                    unsafe { std::ptr::copy_nonoverlapping(c as *const Ctx, &mut *o as *mut Ctx, 1) };
                    usse::interpret(p, &mut o);
                    unsafe { f(c) };
                    self.checked += 1;
                    if let Some(d) = raster::differ(c, &o) {
                        self.mismatches += 1;
                        if self.report.len() < 20 {
                            self.report.push(format!("programme {:08x} (sommets) : {d}", g.addr));
                        }
                    }
                } else {
                    unsafe { f(c) }
                }
            }
            Err(e) => self.report.push(e),
        }
        c.user = 0;
    }
}

/// Composante d'un attribut.
fn attribute(m: &Mem, a: u32, fmt: u32, i: u32) -> f32 {
    match fmt {
        0 => m.r8(a + i) as f32,
        1 => m.r8(a + i) as i8 as f32,
        2 => m.r16(a + 2 * i) as f32,
        3 => m.r16(a + 2 * i) as i16 as f32,
        4 => m.r8(a + i) as f32 / 255.0,
        5 => (m.r8(a + i) as i8 as f32 / 127.0).max(-1.0),
        6 => m.r16(a + 2 * i) as f32 / 65535.0,
        7 => (m.r16(a + 2 * i) as i16 as f32 / 32767.0).max(-1.0),
        8 => usse::half(m.r16(a + 2 * i) as u32),
        _ => m.rf32(a + 4 * i),
    }
}

impl Cx {
    fn new() -> Cx {
        let st = Stencil { func: 7, fail: 0, zfail: 0, pass: 0, cmask: 255, wmask: 255, reference: 0 };
        let side = Side { depth_func: 3, depth_write: true, stencil: st, reference: 0, width: 1, bias: (0, 0), enable: true };
        let stage = Stage { tex: [TexWords::default(); 16], buffers: [0; 16], default: 0, ring: (0, 0, 0) };
        Cx {
            vprog: 0,
            fprog: 0,
            streams: [0; 16],
            v: stage.clone(),
            f: stage,
            front: side.clone(),
            back: side,
            two_sided: false,
            cull: 0,
            region: (0x8000_0000, [0, 0, 4096, 4096]),
            viewport: [0.0; 6],
            viewport_on: true,
            scene: None,
        }
    }
    fn default_view(&mut self, w: i32, h: i32) {
        self.region = (0x8000_0000, [0, 0, w, h]);
        self.viewport = [w as f32 / 2.0, w as f32 / 2.0, h as f32 / 2.0, -h as f32 / 2.0, 0.5, 0.5];
    }
}

/// Coupe un triangle (espace de coupe) par les plans utiles.
fn clip(t: [([f32; 4], [[f32; 4]; VARS]); 3]) -> Vec<([f32; 4], [[f32; 4]; VARS])> {
    const G: f32 = 16.0;
    let dist = |p: &[f32; 4], k: usize| match k {
        0 => p[3] - 1e-5,
        1 => p[0] + G * p[3],
        2 => G * p[3] - p[0],
        3 => p[1] + G * p[3],
        _ => G * p[3] - p[1],
    };
    let mut poly = t.to_vec();
    for k in 0..5 {
        if poly.iter().all(|v| dist(&v.0, k) >= 0.0) {
            continue;
        }
        let mut out = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let (a, b) = (&poly[i], &poly[(i + 1) % poly.len()]);
            let (da, db) = (dist(&a.0, k), dist(&b.0, k));
            if da >= 0.0 {
                out.push(*a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let s = da / (da - db);
                out.push((std::array::from_fn(|i| a.0[i] + (b.0[i] - a.0[i]) * s), std::array::from_fn(|j| std::array::from_fn(|i| a.1[j][i] + (b.1[j][i] - a.1[j][i]) * s))));
            }
        }
        poly = out;
        if poly.len() < 3 {
            return Vec::new();
        }
    }
    poly
}

impl Vita {
    fn cx(&mut self) -> Option<&mut Cx> {
        let p = self.a(0);
        self.gxm.contexts.get_mut(&p)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(&mut self, cxp: u32, prim: u32, ifmt: u32, idata: u32, count: u32, wrap: u32) -> u32 {
        let t0 = std::time::Instant::now();
        let m = self.mem;
        let g = &mut self.gxm;
        let Some(cx) = g.contexts.get(&cxp) else { return E_POINTER };
        if cx.scene.is_none() {
            return E_NOT_WITHIN;
        }
        let (Some(vp), fp) = (g.vprogs.get(&cx.vprog).cloned(), g.fprogs.get(&cx.fprog).cloned()) else { return E_NULL_PROGRAM };
        if count == 0 || count > 1 << 22 {
            return 0;
        }
        let (v, f, streams) = (cx.v.clone(), cx.f.clone(), cx.streams);
        let verify_on = g.verify;
        let vs = g.samplers(&m, &vp.gxp, &v, false);
        let vsa = g.secondary(&m, &vp.gxp, &v, &vs);
        let (fsa, fs) = match &fp {
            Some(p) => {
                // Le programme secondaire tourne ici : s'il lit une texture, elle doit être décodée.
                let direct = !verify_on && !p.gxp.secondary.ops.iter().any(|o| matches!(o.u, usse::U::Sample { .. }));
                let s = g.samplers(&m, &p.gxp, &f, direct);
                let sa = g.secondary(&m, &p.gxp, &f, &s);
                (sa, s)
            }
            None => (Vec::new(), Vec::new()),
        };
        let cx = &g.contexts[&cxp];
        let (viewport, von, region, cull, two) = (cx.viewport, cx.viewport_on, cx.region, cx.cull, cx.two_sided);
        let (front, back) = (cx.front.clone(), cx.back.clone());
        let scene = cx.scene.as_ref().unwrap();
        let (tw, th) = (scene.target.w, scene.target.h);
        let wide = ifmt == 0x0100_0000;
        let wrap = if wrap == 0 { count } else { wrap };
        let mut ctx = Ctx::new();
        ctx.helpers[0] = usse::helper as *const () as usize;
        for (i, w) in vsa.iter().enumerate() {
            ctx.sa[i] = [*w; 4];
        }
        let mut lists: [Vec<[Vert; 3]>; 2] = [Vec::new(), Vec::new()];
        let mut verts_run = 0u64;
        for inst in 0..count.div_ceil(wrap) {
            let n = wrap.min(count - inst * wrap);
            let idx: Vec<u32> = (0..n).map(|i| if wide { m.r32(idata + 4 * i) } else { m.r16(idata + 2 * i) as u32 }).collect();
            // Sommets distincts, dans l'ordre croissant.
            let mut uniq = idx.clone();
            uniq.sort_unstable();
            uniq.dedup();
            let mut out: Vec<([f32; 4], [[f32; 4]; VARS])> = Vec::with_capacity(uniq.len());
            for group in uniq.chunks(4) {
                for l in 0..4 {
                    let i = group[l.min(group.len() - 1)];
                    for &(s, off, fmt, n, pa, ty, pn, raw) in &vp.attrs {
                        let Some(&(stride, src)) = vp.streams.get(s as usize) else { continue };
                        let k = if src & 2 != 0 { inst } else { i };
                        let a = streams[s as usize & 15].wrapping_add(k.wrapping_mul(stride)).wrapping_add(off);
                        if raw || fmt == 10 {
                            // Octets recopiés tels quels.
                            let size = match fmt {
                                0 | 1 | 4 | 5 => n,
                                2 | 3 | 6 | 7 | 8 => 2 * n,
                                _ => 4 * n,
                            };
                            for w in 0..size.div_ceil(4) {
                                let mut x = m.r32(a + 4 * w);
                                let left = size - 4 * w;
                                if left < 4 {
                                    x &= (1 << (8 * left)) - 1;
                                }
                                ctx.pa[(pa + w) as usize & 255][l] = x;
                            }
                            continue;
                        }
                        let val = |c: u32| {
                            if c < n {
                                attribute(&m, a, fmt, c)
                            } else if c == 3 {
                                1.0
                            } else {
                                0.0
                            }
                        };
                        match ty {
                            1 => {
                                for w in 0..pn.div_ceil(2) {
                                    ctx.pa[(pa + w) as usize & 255][l] = raster::to_half(val(2 * w)) | raster::to_half(val(2 * w + 1)) << 16;
                                }
                            }
                            3 | 4 => {
                                for c in 0..pn {
                                    ctx.pa[(pa + c) as usize & 255][l] = val(c) as i32 as u32;
                                }
                            }
                            _ => {
                                for c in 0..pn {
                                    ctx.pa[(pa + c) as usize & 255][l] = val(c).to_bits();
                                }
                            }
                        }
                    }
                    if vp.gxp.flags & gxp::INDEX_USED != 0 {
                        ctx.pa[vp.gxp.index_pa as usize & 255][l] = i;
                    }
                    if vp.gxp.flags & gxp::INSTANCE_USED != 0 {
                        ctx.pa[vp.gxp.instance_pa as usize & 255][l] = inst;
                    }
                }
                g.run(&m, &vp.gxp, &vp.gxp.primary, vp.gxp.hash, &vs, &mut ctx);
                verts_run += group.len() as u64;
                for l in 0..group.len() {
                    let mut v = [[0.0, 0.0, 0.0, 1.0f32]; VARS];
                    let mut pos = [0.0; 4];
                    for &(src, reg, n, half) in &vp.gxp.outputs {
                        for c in 0..n as usize {
                            let x = if half { usse::half(ctx.out[(reg as usize + c / 2) & 63][l] >> (16 * (c & 1)) & 0xFFFF) } else { f32::from_bits(ctx.out[(reg as usize + c) & 63][l]) };
                            if src == 0 {
                                pos[c] = x;
                            } else {
                                v[src as usize][c] = x;
                            }
                        }
                    }
                    out.push((pos, v));
                }
            }
            let get = |i: u32| out[uniq.binary_search(&idx[i as usize]).unwrap()];
            let screen = |c: &([f32; 4], [[f32; 4]; VARS])| -> Vert {
                let w = c.0[3];
                if !von {
                    return Vert { pos: [c.0[0], c.0[1], c.0[2], 1.0 / w], v: c.1 };
                }
                let iw = 1.0 / w;
                Vert { pos: [viewport[0] + viewport[1] * c.0[0] * iw, viewport[2] + viewport[3] * c.0[1] * iw, viewport[4] + viewport[5] * c.0[2] * iw, iw], v: c.1 }
            };
            let mut tri = |a: ([f32; 4], [[f32; 4]; VARS]), b: ([f32; 4], [[f32; 4]; VARS]), c: ([f32; 4], [[f32; 4]; VARS])| {
                if [a.0, b.0, c.0].iter().flatten().any(|x| !x.is_finite()) {
                    return;
                }
                let poly = if von { clip([a, b, c]) } else { vec![a, b, c] };
                if poly.len() < 3 {
                    return;
                }
                let s: Vec<Vert> = poly.iter().map(screen).collect();
                for i in 1..s.len() - 1 {
                    let (p, q, r) = (&s[0].pos, &s[i].pos, &s[i + 1].pos);
                    let area = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
                    // Écran vers le bas : aire positive = sens des aiguilles d'une montre.
                    if (cull == 1 && area > 0.0) || (cull == 2 && area < 0.0) {
                        continue;
                    }
                    lists[(two && area > 0.0) as usize].push([s[0], s[i], s[i + 1]]);
                }
            };
            match prim {
                0 | 0x1400_0000 => {
                    for i in 0..n / 3 {
                        tri(get(3 * i), get(3 * i + 1), get(3 * i + 2));
                    }
                }
                0x0C00_0000 => {
                    for i in 2..n {
                        if i & 1 == 0 {
                            tri(get(i - 2), get(i - 1), get(i));
                        } else {
                            tri(get(i - 1), get(i - 2), get(i));
                        }
                    }
                }
                0x1000_0000 => {
                    for i in 2..n {
                        tri(get(0), get(i - 1), get(i));
                    }
                }
                _ => {
                    // Lignes et points : rectangles à l'écran.
                    let lines = prim == 0x0400_0000;
                    for i in 0..if lines { n / 2 } else { n } {
                        let a = if lines { get(2 * i) } else { get(i) };
                        let b = if lines { get(2 * i + 1) } else { a };
                        if a.0[3] <= 1e-5 || b.0[3] <= 1e-5 {
                            continue;
                        }
                        let (p, q) = (screen(&a), screen(&b));
                        let psize = vp.gxp.outputs.iter().any(|o| o.0 == 14).then_some(a.1[14][0]);
                        let w = if lines { front.width as f32 } else { psize.unwrap_or(front.width as f32) }.max(1.0) / 2.0;
                        let (dx, dy) = (q.pos[0] - p.pos[0], q.pos[1] - p.pos[1]);
                        let len = (dx * dx + dy * dy).sqrt();
                        let at = |v: &Vert, x: f32, y: f32, u: f32, t: f32| {
                            let mut r = *v;
                            r.pos[0] += x;
                            r.pos[1] += y;
                            if !lines {
                                r.v[14] = [u, t, 0.0, 1.0];
                            }
                            r
                        };
                        let (nx, ny) = if lines && len > 0.0 { (-dy / len * w, dx / len * w) } else { (w, w) };
                        let quad = if lines {
                            if len == 0.0 {
                                continue;
                            }
                            [at(&p, nx, ny, 0.0, 0.0), at(&q, nx, ny, 0.0, 0.0), at(&q, -nx, -ny, 0.0, 0.0), at(&p, -nx, -ny, 0.0, 0.0)]
                        } else {
                            [at(&p, -w, -w, 0.0, 0.0), at(&p, w, -w, 1.0, 0.0), at(&p, w, w, 1.0, 1.0), at(&p, -w, w, 0.0, 1.0)]
                        };
                        lists[0].push([quad[0], quad[1], quad[2]]);
                        lists[0].push([quad[0], quad[2], quad[3]]);
                    }
                }
            }
        }
        let clip = match region.0 {
            // Tout coupé.
            0x4000_0000 => [0, 0, 0, 0],
            0x8000_0000 => [region.1[0].max(0), region.1[1].max(0), region.1[2].min(tw), region.1[3].min(th)],
            _ => [0, 0, tw, th],
        };
        let verify = g.verify;
        g.draws += 1;
        g.vertices += verts_run;
        let cx = g.contexts.get_mut(&cxp).unwrap();
        let scene = cx.scene.as_mut().unwrap();
        for (k, tris) in lists.into_iter().enumerate() {
            let s = if k == 1 { &back } else { &front };
            if tris.is_empty() {
                continue;
            }
            g.triangles += tris.len() as u64;
            let mut st = s.stencil;
            st.reference = s.reference;
            scene.draws.push(Draw {
                frag: if s.enable { fp.clone() } else { None },
                sa: fsa.clone(),
                samplers: fs.clone(),
                tris,
                depth_func: s.depth_func,
                depth_write: s.depth_write,
                bias: s.bias.1 as f32 * 5.960_464_5e-8,
                stencil: st,
                clip,
                verify,
            });
        }
        g.time += t0.elapsed().as_secs_f64();
        0
    }

    fn flush_scene(&mut self, cxp: u32, last: bool) {
        let t0 = std::time::Instant::now();
        let g = &mut self.gxm;
        let threads = g.threads;
        let (m, verify) = (self.mem, g.verify);
        let Some(s) = g.contexts.get_mut(&cxp).and_then(|c| c.scene.as_mut()) else { return };
        let mut draws = std::mem::take(&mut s.draws);
        let mut done = false;
        if let (Some(gpu), false) = (g.gpu.as_mut(), draws.is_empty()) {
            // La vérification des programmes traduits se fait dans le dessin logiciel.
            done = !verify && gpu.flush(&s.target, &draws, &gpu::DepthSpec { key: s.depth_key, load: s.load, z: s.bg.0, s: s.bg.1, first: s.gpu_flushes == 0, drop: last && !(s.store && s.depth_key != 0) });
            if done {
                s.gpu_flushes += 1;
            } else {
                // Repli : l'image et les textures prises d'une image reviennent en mémoire.
                gpu.stats.soft += 1;
                gpu.need_target(&s.target);
                for x in draws.iter_mut().flat_map(|d| d.samplers.iter_mut().flatten()).filter(|x| x.fb != 0) {
                    gpu.need(x.words.data(), tex::size(&x.words));
                    *x = Sampler::new(&x.words, Arc::new(tex::decode(&m, &x.words)));
                }
                if s.depth.z.is_empty() {
                    let (w, h) = (s.depth.w, s.depth.h);
                    let kept = if s.load { g.depths.remove(&s.depth_key).filter(|d| d.w == w && d.h == h) } else { None };
                    s.depth = kept.unwrap_or_else(|| DepthBuf { w, h, z: vec![s.bg.0; (w * h) as usize], s: vec![s.bg.1; (w * h) as usize] });
                }
            }
        }
        if !done && !draws.is_empty() {
            let r = raster::flush(&s.target, &mut s.depth, &draws, threads);
            g.pixels += r.pixels;
            g.checked += r.checked;
            g.mismatches += r.mismatches;
            if g.report.len() < 20 {
                g.report.extend(r.notes.into_iter().take(4));
            }
        }
        g.scene_id += 1;
        g.time += t0.elapsed().as_secs_f64();
    }

    fn notify_gpu(&mut self, p: u32) {
        if p != 0 {
            let (a, v) = (self.mem.r32(p), self.mem.r32(p + 4));
            if a != 0 {
                self.mem.w32(a, v);
            }
        }
    }

    // --- File d'affichage ---

    pub fn dq_next(&mut self) {
        if let Some(d) = self.gxm.queue.pop_front() {
            self.e.cpu.s.r[0] = d;
            self.e.cpu.s.r[1] = self.gxm.callback;
            return;
        }
        // Rien : l'appel sera refait au réveil.
        self.e.cpu.s.r[15] = self.e.cpu.s.r[15].wrapping_sub(4);
        self.wait(Wait::Queue, 0, false);
    }
    pub fn dq_done(&mut self) {
        self.gxm.pending = self.gxm.pending.saturating_sub(1);
        for t in self.waiters(|w| w == Wait::Gxm) {
            self.wake(t, 0);
        }
    }
    pub fn dq_vblank(&mut self) {}
    /// Attend que la file ait de la place ; l'appel est refait au réveil.
    fn dq_wait(&mut self, limit: u32) -> bool {
        if self.gxm.pending > limit && self.gxm.callback != 0 {
            self.e.cpu.s.r[15] = self.e.cpu.s.r[15].wrapping_sub(4);
            self.wait(Wait::Gxm, 0, false);
            return true;
        }
        false
    }
}

// --- Initialisation, contextes ---

/// sceGxmFinish, sceGxmNotificationWait : le programme attend la fin des dessins, souvent pour lire lui-même
/// une image. Celles tenues sur le processeur graphique reviennent en mémoire.
fn finish(v: &mut Vita) -> u32 {
    if let Some(g) = v.gxm.gpu.as_mut() {
        g.finish();
    }
    0
}
fn zero(_: &mut Vita) -> u32 {
    0
}
fn initialize(v: &mut Vita) -> u32 {
    if v.gxm.init {
        return E_ALREADY;
    }
    let p = v.a(0);
    let (max, cb, size) = (v.mem.r32(p + 4), v.mem.r32(p + 8), v.mem.r32(p + 12));
    v.gxm.init = true;
    v.gxm.max_pending = max.clamp(1, 8);
    v.gxm.callback = cb;
    v.gxm.data_size = size.min(4096);
    let n = v.kalloc(2048);
    v.gxm.notif = n;
    let t = v.create_thread("SceGxmDisplayQueue", DQ_LOOP, 64, 0x4000, 0);
    v.gxm.thread = t;
    v.start_thread(t, &[]);
    0
}
fn terminate(v: &mut Vita) -> u32 {
    let t = v.gxm.thread;
    v.gxm.init = false;
    v.gxm.queue.clear();
    v.gxm.pending = 0;
    if let Some(x) = v.thread_mut(t) {
        x.delete_on_exit = true;
    }
    let b = v.blocked;
    v.exit_thread(t, 0, true);
    v.blocked = b;
    0
}
fn notif_region(v: &mut Vita) -> u32 {
    v.gxm.notif
}
fn map_usse(v: &mut Vita) -> u32 {
    let p = v.a(2);
    v.mem.w32(p, 0);
    0
}
fn create_context(v: &mut Vita) -> u32 {
    let (p, out) = (v.a(0), v.a(1));
    let r = |o: u32| v.mem.r32(p + o);
    let (host, vr, fr) = (r(0), (r(16), r(20), 0), (r(24), r(28), 0));
    let mut c = Cx::new();
    c.v.ring = vr;
    c.f.ring = fr;
    let h = if host != 0 { host } else { v.kalloc(2048) };
    v.gxm.contexts.insert(h, c);
    v.mem.w32(out, h);
    0
}
fn destroy_context(v: &mut Vita) -> u32 {
    let p = v.a(0);
    v.gxm.contexts.remove(&p);
    0
}
fn sync_create(v: &mut Vita) -> u32 {
    let p = v.a(0);
    let a = v.kalloc(16);
    v.mem.w32(p, a);
    0
}
fn rt_create(v: &mut Vita) -> u32 {
    let (p, out) = (v.a(0), v.a(1));
    let a = v.kalloc(64);
    for i in 0..6 {
        let w = v.mem.r32(p + 4 * i);
        v.mem.w32(a + 4 * i, w);
    }
    v.mem.w32(out, a);
    0
}
fn rt_size(v: &mut Vita) -> u32 {
    let p = v.a(1);
    v.mem.w32(p, 0x10_0000);
    0
}

// --- Surfaces (nos propres champs dans la structure du programme) ---

/// Mots : 0 valide, 1 données, 2 format, 3 disposition, 4 pas, 5 largeur et hauteur, 6-7 découpe.
fn color_init(v: &mut Vita) -> u32 {
    let (s, fmt, kind, out, w, h, stride, data) = (v.a(0), v.a(1), v.a(2), v.a(4), v.a(5), v.a(6), v.a(7), v.a(8));
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return E_VALUE;
    }
    let _ = out;
    for (i, x) in [1, data, fmt, kind >> 26 & 3, stride, w | h << 16, (w - 1) << 16, (h - 1) << 16].into_iter().enumerate() {
        v.mem.w32(s + 4 * i as u32, x);
    }
    0
}
fn color_disable(v: &mut Vita) -> u32 {
    let s = v.a(0);
    v.mem.slice_mut(s, 48).fill(0);
    0
}
fn color_get_clip(v: &mut Vita) -> u32 {
    let s = v.a(0);
    let (x, y) = (v.mem.r32(s + 24), v.mem.r32(s + 28));
    for (i, w) in [x & 0xFFFF, y & 0xFFFF, x >> 16, y >> 16].into_iter().enumerate() {
        let p = v.a(1 + i);
        v.mem.w32(p, w);
    }
    0
}
fn color_set_clip(v: &mut Vita) -> u32 {
    let (s, x0, y0, x1, y1) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4));
    v.mem.w32(s + 24, x0 | x1 << 16);
    v.mem.w32(s + 28, y0 | y1 << 16);
    0
}
fn color_get_data(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 4)
}
fn color_set_data(v: &mut Vita) -> u32 {
    v.mem.w32(v.a(0) + 4, v.a(1));
    0
}
fn color_set_format(v: &mut Vita) -> u32 {
    v.mem.w32(v.a(0) + 8, v.a(1));
    0
}
fn color_get_format(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 8)
}
fn color_get_stride(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 16)
}
fn color_get_type(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 12) << 26
}
fn color_enabled(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0))
}
fn ds_init(v: &mut Vita) -> u32 {
    let (s, fmt, _kind, _stride, depth, stencil) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4), v.a(5));
    for (i, x) in [fmt, depth, stencil, 1.0f32.to_bits(), 0].into_iter().enumerate() {
        v.mem.w32(s + 4 * i as u32, x);
    }
    0
}
fn ds_disable(v: &mut Vita) -> u32 {
    let s = v.a(0);
    for (i, x) in [0, 0, 0, 1.0f32.to_bits(), 0].into_iter().enumerate() {
        v.mem.w32(s + 4 * i as u32, x);
    }
    0
}
fn ds_get_depth(v: &mut Vita) -> u32 {
    let x = v.mem.r32(v.a(0) + 12);
    v.e.cpu.s.set_s(0, x);
    x
}
fn ds_set_depth(v: &mut Vita) -> u32 {
    let (s, x) = (v.a(0), v.fa(0));
    v.mem.w32(s + 12, x.to_bits());
    0
}
fn ds_get_stencil(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 16) & 255
}
fn ds_set_stencil(v: &mut Vita) -> u32 {
    let (s, x) = (v.a(0), v.a(1));
    v.mem.w32(s + 16, x & 255);
    0
}
fn ds_load(v: &mut Vita) -> u32 {
    let (s, x) = (v.a(0), v.a(1));
    let o = v.mem.r32(s);
    v.mem.w32(s, o & !2 | x & 2);
    0
}
fn ds_store(v: &mut Vita) -> u32 {
    let (s, x) = (v.a(0), v.a(1));
    let o = v.mem.r32(s);
    v.mem.w32(s, o & !4 | x & 4);
    0
}

// --- Scènes ---

fn begin(v: &mut Vita) -> u32 {
    let (cxp, rt, cs, ds) = (v.a(0), v.a(2), v.a(6), v.a(7));
    let m = v.mem;
    if rt == 0 || (cs == 0 && ds == 0) {
        return E_POINTER;
    }
    let Some(cx) = v.gxm.contexts.get(&cxp) else { return E_POINTER };
    if cx.scene.is_some() {
        return E_WITHIN;
    }
    let (rw, rh) = (m.r16(rt + 4) as i32, m.r16(rt + 6) as i32);
    let on = cs != 0 && m.r32(cs) != 0;
    let (w, h) = if on {
        let x = m.r32(cs + 20);
        ((x & 0xFFFF) as i32, (x >> 16) as i32)
    } else {
        (rw, rh)
    };
    let (w, h) = (w.clamp(1, 4096), h.clamp(1, 4096));
    let target = Target { mem: m, color: if on { m.r32(cs + 4) } else { 0 }, format: if on { m.r32(cs + 8) } else { 0 }, layout: if on { m.r32(cs + 12) } else { 0 }, stride: if on { m.r32(cs + 16) } else { w as u32 }, w, h };
    let (flags, key) = if ds != 0 { (m.r32(ds), m.r32(ds + 4)) } else { (0, 0) };
    let (bz, bs) = if ds != 0 { (m.rf32(ds + 12), m.r32(ds + 16) as u8) } else { (1.0, 0) };
    // Avec le processeur graphique, la profondeur du dessin logiciel n'est faite que s'il sert (repli).
    let depth = if v.gxm.gpu.is_some() {
        DepthBuf { w, h, z: Vec::new(), s: Vec::new() }
    } else {
        let kept = if flags & 2 != 0 { v.gxm.depths.remove(&key).filter(|d| d.w == w && d.h == h) } else { None };
        kept.unwrap_or_else(|| DepthBuf { w, h, z: vec![bz; (w * h) as usize], s: vec![bs; (w * h) as usize] })
    };
    let cx = v.gxm.contexts.get_mut(&cxp).unwrap();
    cx.default_view(w, h);
    cx.scene = Some(Scene { target, depth, depth_key: key, store: flags & 4 != 0, load: flags & 2 != 0, bg: (bz, bs), gpu_flushes: 0, draws: Vec::new() });
    // Les uniformes et l'état restent ; les anneaux repartent de zéro.
    cx.v.ring.2 = 0;
    cx.f.ring.2 = 0;
    v.gxm.scenes += 1;
    v.gxm.scene_id += 1;
    0
}
fn end(v: &mut Vita) -> u32 {
    let (cxp, vn, fn_) = (v.a(0), v.a(1), v.a(2));
    if v.gxm.contexts.get(&cxp).is_none_or(|c| c.scene.is_none()) {
        return E_NOT_WITHIN;
    }
    v.flush_scene(cxp, true);
    let s = v.gxm.contexts.get_mut(&cxp).unwrap().scene.take().unwrap();
    if let Some(g) = v.gxm.gpu.as_mut() {
        g.end_scene(s.depth_key, s.store);
    }
    if s.store && s.depth_key != 0 && !s.depth.z.is_empty() {
        if v.gxm.depths.len() > 64 {
            v.gxm.depths.clear();
        }
        v.gxm.depths.insert(s.depth_key, s.depth);
    }
    v.notify_gpu(vn);
    v.notify_gpu(fn_);
    0
}
fn mid(v: &mut Vita) -> u32 {
    let (cxp, n) = (v.a(0), v.a(3));
    v.flush_scene(cxp, false);
    v.notify_gpu(n);
    0
}
fn draw(v: &mut Vita) -> u32 {
    let (c, p, f, d, n) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4));
    v.draw(c, p, f, d, n, 0)
}
fn draw_instanced(v: &mut Vita) -> u32 {
    let (c, p, f, d, n, w) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4), v.a(5));
    v.draw(c, p, f, d, n, w)
}

// --- État du contexte ---

macro_rules! set {
    ($($name:ident($c:ident, $v:ident) $body:block)*) => {
        $(fn $name($v: &mut Vita) -> u32 {
            let args: [u32; 8] = std::array::from_fn(|i| $v.a(i));
            let _ = args;
            let p = args[0];
            let Some($c) = $v.gxm.contexts.get_mut(&p) else { return E_POINTER };
            let a = |i: usize| args[i];
            let _ = a(0);
            #[allow(unused)]
            let $v = a;
            $body
            0
        })*
    };
}
set! {
    set_vp(c, a) { c.vprog = a(1); }
    set_fp(c, a) { c.fprog = a(1); }
    set_stream(c, a) { c.streams[a(1) as usize & 15] = a(2); }
    set_vub(c, a) { c.v.buffers[a(1) as usize & 15] = a(2); }
    set_fub(c, a) { c.f.buffers[a(1) as usize & 15] = a(2); }
    set_vdub(c, a) { c.v.default = a(1); }
    set_fdub(c, a) { c.f.default = a(1); }
    front_depth(c, a) { c.front.depth_func = a(1) >> 22 & 7; if !c.two_sided { c.back.depth_func = c.front.depth_func; } }
    back_depth(c, a) { c.back.depth_func = a(1) >> 22 & 7; }
    front_write(c, a) { c.front.depth_write = a(1) == 0; }
    back_write(c, a) { c.back.depth_write = a(1) == 0; }
    front_enable(c, a) { c.front.enable = a(1) & 0x20_0000 == 0; }
    back_enable(c, a) { c.back.enable = a(1) & 0x20_0000 == 0; }
    front_ref(c, a) { c.front.reference = a(1) as u8; }
    back_ref(c, a) { c.back.reference = a(1) as u8; }
    front_width(c, a) { c.front.width = a(1).clamp(1, 64); }
    back_width(c, a) { c.back.width = a(1).clamp(1, 64); }
    front_stencil(c, a) { c.front.stencil = stencil(a(1), a(2), a(3), a(4), a(5), a(6)); }
    back_stencil(c, a) { c.back.stencil = stencil(a(1), a(2), a(3), a(4), a(5), a(6)); }
    front_bias(c, a) { c.front.bias = (a(1) as i32, a(2) as i32); }
    back_bias(c, a) { c.back.bias = (a(1) as i32, a(2) as i32); }
    two_sided(c, a) { c.two_sided = a(1) != 0; }
    set_cull(c, a) { c.cull = a(1); }
    viewport_enable(c, a) { c.viewport_on = a(1) == 0; }
    region(c, a) { c.region = (a(1), [a(2) as i32, a(3) as i32, a(4) as i32 + 1, a(5) as i32 + 1]); }
    region_view(c, a) { c.default_view(a(1) as i32 + 1, a(2) as i32 + 1); }
}
fn stencil(func: u32, fail: u32, zfail: u32, pass: u32, c: u32, w: u32) -> Stencil {
    Stencil { func: func >> 25 & 7, fail: fail & 7, zfail: zfail & 7, pass: pass & 7, cmask: c as u8, wmask: w as u8, reference: 0 }
}
/// Nombres flottants dans les registres du VFP.
fn viewport(v: &mut Vita) -> u32 {
    let f: [f32; 6] = std::array::from_fn(|i| v.fa(i));
    if let Some(c) = v.cx() {
        c.viewport = f;
    }
    0
}
fn set_vtex(v: &mut Vita) -> u32 {
    let (i, t) = (v.a(1) as usize & 15, TexWords::read(&v.mem, v.a(2)));
    if let Some(c) = v.cx() {
        c.v.tex[i] = t;
    }
    0
}
fn set_ftex(v: &mut Vita) -> u32 {
    let (i, t) = (v.a(1) as usize & 15, TexWords::read(&v.mem, v.a(2)));
    if let Some(c) = v.cx() {
        c.f.tex[i] = t;
    }
    0
}
/// Place dans l'anneau du contexte pour les uniformes par défaut.
fn reserve(v: &mut Vita, vertex: bool) -> u32 {
    let (cp, out) = (v.a(0), v.a(1));
    let Some(c) = v.gxm.contexts.get(&cp) else { return E_POINTER };
    let size = if vertex { v.gxm.vprogs.get(&c.vprog).map(|p| p.gxp.default_size) } else { v.gxm.fprogs.get(&c.fprog).map(|p| p.gxp.default_size) };
    let Some(size) = size else { return E_NULL_PROGRAM };
    let n = (size * 4 + 15) & !15;
    let c = v.gxm.contexts.get_mut(&cp).unwrap();
    let s = if vertex { &mut c.v } else { &mut c.f };
    if n == 0 {
        v.mem.w32(out, 0);
        return 0;
    }
    if s.ring.0 == 0 || n > s.ring.1 {
        return 0x805B_000B;
    }
    if s.ring.2 + n > s.ring.1 {
        s.ring.2 = 0;
    }
    let a = s.ring.0 + s.ring.2;
    s.ring.2 += n;
    s.default = a;
    v.mem.w32(out, a);
    0
}
fn reserve_v(v: &mut Vita) -> u32 {
    reserve(v, true)
}
fn reserve_f(v: &mut Vita) -> u32 {
    reserve(v, false)
}

fn uniform(v: &mut Vita) -> u32 {
    let (buf, p, off, n, src) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4));
    if buf == 0 || p == 0 || src == 0 {
        return E_POINTER;
    }
    let m = v.mem;
    let w = m.r16(p + 4) as u32;
    let (ty, comps, res, array) = (w >> 4 & 15, (w >> 8 & 15).max(1), m.r32(p + 12), m.r32(p + 8));
    let size = match ty {
        0 | 3 | 4 => 4,
        1 | 5 | 6 => 2,
        2 => 0,
        _ => 1,
    };
    if off as u64 + n as u64 > comps as u64 * array.max(1) as u64 {
        return E_VALUE;
    }
    // Éléments alignés sur 8 octets (vecteurs flottants) ou 4.
    let raw = if ty == 2 { if comps == 4 { 8 } else { 4 } } else { size * comps };
    let stride = if matches!(ty, 0..=2) && comps != 1 { (raw + 7) & !7 } else { (raw + 3) & !3 };
    for k in 0..n {
        let c = off + k;
        let (e, i) = (c / comps, c % comps);
        let f = m.rf32(src + 4 * k);
        let base = buf + 4 * res + e * stride;
        match ty {
            0 => m.w32(base + 4 * i, f.to_bits()),
            1 => m.w16(base + 2 * i, raster::to_half(f) as u16),
            2 => {
                let x = ((f * 256.0).round_ties_even().clamp(-512.0, 511.0) as i32 & 0x3FF) as u32;
                let (a, sh) = if i < 3 { (base, 10 * i) } else { (base + 4, 0) };
                let o = m.r32(a);
                m.w32(a, o & !(0x3FF << sh) | x << sh);
            }
            3 => m.w32(base + 4 * i, f as u32),
            4 => m.w32(base + 4 * i, f as i32 as u32),
            5 => m.w16(base + 2 * i, f as u16),
            6 => m.w16(base + 2 * i, f as i16 as u16),
            7 => m.w8(base + i, f as u8),
            _ => m.w8(base + i, f as i8 as u8),
        }
    }
    0
}

// --- Programmes ---

fn prog_check(v: &mut Vita) -> u32 {
    let p = v.a(0);
    if gxp::valid(&v.mem, p) { 0 } else { E_POINTER }
}
fn prog_size(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 8)
}
fn prog_type(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x14) & 1
}
fn prog_default(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x64) * 4
}
fn prog_count(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x24)
}
fn prog_discard(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x14) >> 3 & 1
}
fn prog_depth(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x14) >> 4 & 1
}
fn prog_sprite(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x14) >> 5 & 1
}
fn prog_native(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 0x14) >> 6 & 1
}
fn params(v: &Vita, p: u32) -> (u32, u32) {
    (p.wrapping_add(0x28).wrapping_add(v.mem.r32(p + 0x28)), v.mem.r32(p + 0x24))
}
fn prog_param(v: &mut Vita) -> u32 {
    let (p, i) = (v.a(0), v.a(1));
    let (b, n) = params(v, p);
    if i < n { b + 16 * i } else { 0 }
}
fn param_name(v: &mut Vita) -> u32 {
    let p = v.a(0);
    p.wrapping_add(v.mem.r32(p))
}
fn prog_find(v: &mut Vita) -> u32 {
    let (p, name) = (v.a(0), v.mem.cstr(v.a(1)));
    let (b, n) = params(v, p);
    (0..n.min(1024)).map(|i| b + 16 * i).find(|&q| v.mem.cstr(q.wrapping_add(v.mem.r32(q))) == name).unwrap_or(0)
}
fn prog_find_sem(v: &mut Vita) -> u32 {
    let (p, s, k) = (v.a(0), v.a(1), v.a(2));
    let (b, n) = params(v, p);
    (0..n.min(1024)).map(|i| b + 16 * i).find(|&q| v.mem.r8(q + 6) as u32 == s && v.mem.r8(q + 7) as u32 & 15 == k).unwrap_or(0)
}
fn param_index(v: &mut Vita) -> u32 {
    let (p, q) = (v.a(0), v.a(1));
    let (b, _) = params(v, p);
    q.wrapping_sub(b) / 16
}
fn param_cat(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 4) as u32 & 15
}
fn param_type(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 4) as u32 >> 4
}
fn param_comps(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 5) as u32 & 15
}
fn param_cont(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 5) as u32 >> 4
}
fn param_sem(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 6) as u32
}
fn param_semi(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 7) as u32 & 15
}
fn param_array(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 8)
}
fn param_res(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 12)
}
fn param_cube(v: &mut Vita) -> u32 {
    v.mem.r8(v.a(0) + 7) as u32 >> 4 & 1
}

fn sp_create(v: &mut Vita) -> u32 {
    let (p, out) = (v.a(0), v.a(1));
    let a = v.kalloc(64);
    let u = v.mem.r32(p);
    v.mem.w32(a, u);
    v.mem.w32(out, a);
    0
}
fn sp_user(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0))
}
fn sp_set_user(v: &mut Vita) -> u32 {
    let (p, u) = (v.a(0), v.a(1));
    v.mem.w32(p, u);
    0
}
fn sp_register(v: &mut Vita) -> u32 {
    let (p, out) = (v.a(1), v.a(2));
    if !gxp::valid(&v.mem, p) {
        return E_POINTER;
    }
    let a = v.kalloc(16);
    v.mem.w32(a, p);
    v.mem.w32(out, a);
    0
}
fn sp_from_id(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0))
}
impl Vita {
    fn unknown(&mut self, g: &Gxp) {
        for p in [&g.primary, &g.secondary] {
            for w in &p.unknown {
                self.warn(&format!("instruction USSE {w:016x} non gérée (programme {:08x})", g.addr));
            }
        }
    }
}
fn sp_vertex(v: &mut Vita) -> u32 {
    let (id, at, na, st, ns, out) = (v.a(1), v.a(2), v.a(3), v.a(4), v.a(5), v.a(6));
    let m = v.mem;
    let p = m.r32(id);
    let Some(g) = v.gxm.gxp(&m, p) else { return E_POINTER };
    v.unknown(&g);
    let attrs = (0..na.min(16))
        .map(|i| {
            let q = at + 8 * i;
            let reg = m.r16(q + 6) as u32;
            let par = g.params.iter().find(|p| p.cat == 0 && p.res == reg);
            let raw = reg < 64 && g.untyped >> reg & 1 != 0;
            (m.r16(q) as u32, m.r16(q + 2) as u32, m.r8(q + 4) as u32, m.r8(q + 5) as u32, reg, par.map_or(0, |p| p.ty), par.map_or(4, |p| p.comps.max(1)), raw)
        })
        .collect();
    let streams = (0..ns.min(16)).map(|i| (m.r16(st + 4 * i) as u32, m.r16(st + 4 * i + 2) as u32)).collect();
    let run = match v.gxm.compile(g.hash, &g.primary) {
        Ok(f) => Some(f),
        Err(e) => {
            v.warn(&e);
            None
        }
    };
    let a = v.kalloc(64);
    v.mem.w32(a, p);
    v.gxm.vprogs.insert(a, Arc::new(VertexProgram { gxp: g, run, attrs, streams }));
    v.mem.w32(out, a);
    0
}
fn sp_fragment(v: &mut Vita) -> u32 {
    let (id, ofmt, bi, out) = (v.a(1), v.a(2), v.a(4), v.a(6));
    let m = v.mem;
    let p = m.r32(id);
    let Some(g) = v.gxm.gxp(&m, p) else { return E_POINTER };
    v.unknown(&g);
    let blend = if bi != 0 {
        let (c, a, s, d) = (m.r8(bi) as u32, m.r8(bi + 1) as u32, m.r8(bi + 2) as u32, m.r8(bi + 3) as u32);
        Blend { on: a != 0, mask: c, color: a & 15, alpha: a >> 4, src: s & 15, dst: s >> 4, asrc: d & 15, adst: d >> 4 }
    } else {
        Blend { on: false, mask: 15, color: 0, alpha: 0, src: 1, dst: 0, asrc: 1, adst: 0 }
    };
    // Format de sortie : celui du programme s'il est déclaré.
    let native = g.flags & gxp::NATIVE != 0;
    let ty = match (native, ofmt) {
        (true, 1) => 7,
        (true, 2) => 8,
        (true, 3) => 5,
        (true, 4) => 6,
        (true, 5 | 6) => 1,
        (true, 7 | 8) => 0,
        _ => g.out_ty,
    };
    let run = match v.gxm.compile(g.hash, &g.primary) {
        Ok(f) => Some(f),
        Err(e) => {
            v.warn(&e);
            None
        }
    };
    let a = v.kalloc(64);
    v.mem.w32(a, p);
    if let Some(gpu) = &v.gxm.gpu {
        gpu.pipes.register(&g, gpu::pipes::guess(g.hash, ty, &blend));
    }
    v.gxm.fprogs.insert(a, Arc::new(Fragment { gxp: g, run, blend, ty }));
    v.mem.w32(out, a);
    0
}
/// Programme de mise à jour de masque : n'écrit pas de couleur.
fn sp_mask(v: &mut Vita) -> u32 {
    let out = v.a(1);
    let a = v.kalloc(64);
    v.mem.w32(out, a);
    0
}
fn sp_release_v(v: &mut Vita) -> u32 {
    let p = v.a(1);
    v.gxm.vprogs.remove(&p);
    0
}
fn sp_release_f(v: &mut Vita) -> u32 {
    let p = v.a(1);
    v.gxm.fprogs.remove(&p);
    0
}
fn from_prog(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0))
}
fn refcount(v: &mut Vita) -> u32 {
    let p = v.a(2);
    v.mem.w32(p, 1);
    0
}

// --- Textures ---

fn tex_init(v: &mut Vita, kind: u32, strided: bool) -> u32 {
    let (p, data, fmt, w, h, n) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4), v.a(5));
    if p == 0 || w == 0 || h == 0 || w > 4096 || h > 4096 {
        return E_VALUE;
    }
    if matches!(kind, tex::T_SWIZZLED | tex::T_CUBE) && !(w.is_power_of_two() && h.is_power_of_two()) {
        return E_VALUE;
    }
    let mut t = TexWords::default();
    t.set(1, 29, 3, kind);
    t.set_format(fmt);
    t.set_width(w);
    t.set_height(h);
    t.set_data(data);
    t.set(0, 21, 6, 31);
    // Adressage : répété (sauf les textures à pas).
    if strided {
        t.set_stride(n);
        t.set(0, 3, 3, 2);
        t.set(0, 6, 3, 2);
    } else {
        t.set_mips(n.max(1));
        let a = if kind == tex::T_CUBE || kind == tex::T_CUBE_ARB { 2 } else { 0 };
        t.set(0, 3, 3, a);
        t.set(0, 6, 3, a);
    }
    t.write(&v.mem, p);
    0
}
fn tex_swz(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_SWIZZLED, false)
}
fn tex_swz_arb(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_SWIZZLED_ARB, false)
}
fn tex_linear(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_LINEAR, false)
}
fn tex_strided(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_STRIDED, true)
}
fn tex_tiled(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_TILED, false)
}
fn tex_cube(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_CUBE, false)
}
fn tex_cube_arb(v: &mut Vita) -> u32 {
    tex_init(v, tex::T_CUBE_ARB, false)
}
fn tex_do(v: &mut Vita, f: impl FnOnce(&mut TexWords, u32)) -> u32 {
    let (p, x) = (v.a(0), v.a(1));
    let mut t = TexWords::read(&v.mem, p);
    f(&mut t, x);
    t.write(&v.mem, p);
    0
}
fn tex_of(v: &Vita) -> TexWords {
    TexWords::read(&v.mem, v.a(0))
}
fn set_min(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| {
        if t.kind() != tex::T_STRIDED {
            t.set(0, 10, 2, x)
        }
    })
}
fn set_mag(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set(0, 12, 2, x))
}
fn set_mip(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| {
        if t.kind() != tex::T_STRIDED {
            t.set(0, 9, 1, (x != 0) as u32)
        }
    })
}
fn set_u(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set(0, 6, 3, x))
}
fn set_v(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set(0, 3, 3, x))
}
fn set_fmt(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_format(x))
}
fn set_bias(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| {
        if t.kind() != tex::T_STRIDED {
            t.set(0, 21, 6, x)
        }
    })
}
fn set_stride(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_stride(x))
}
fn set_w(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_width(x))
}
fn set_h(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_height(x))
}
fn set_data(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_data(x))
}
fn set_mips(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set_mips(x))
}
fn set_pal(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set(3, 0, 26, x >> 6))
}
fn set_gamma(v: &mut Vita) -> u32 {
    tex_do(v, |t, x| t.set(0, 27, 2, x >> 27))
}
fn get_w(v: &mut Vita) -> u32 {
    tex_of(v).width()
}
fn get_h(v: &mut Vita) -> u32 {
    tex_of(v).height()
}
fn get_fmt(v: &mut Vita) -> u32 {
    tex_of(v).format()
}
fn get_type(v: &mut Vita) -> u32 {
    tex_of(v).kind() << 29
}
fn get_data(v: &mut Vita) -> u32 {
    tex_of(v).data()
}
fn get_pal(v: &mut Vita) -> u32 {
    tex_of(v).palette()
}
fn get_mips(v: &mut Vita) -> u32 {
    tex_of(v).mips()
}
fn get_stride(v: &mut Vita) -> u32 {
    let t = tex_of(v);
    if t.kind() == tex::T_STRIDED { t.stride() } else { 0 }
}
fn get_bias(v: &mut Vita) -> u32 {
    tex_of(v).0[0] >> 21 & 63
}
fn get_min(v: &mut Vita) -> u32 {
    tex_of(v).0[0] >> 10 & 3
}
fn get_mag(v: &mut Vita) -> u32 {
    tex_of(v).0[0] >> 12 & 3
}
fn get_mipf(v: &mut Vita) -> u32 {
    (tex_of(v).0[0] >> 9 & 1) << 9
}
fn get_u(v: &mut Vita) -> u32 {
    tex_of(v).0[0] >> 6 & 7
}
fn get_v(v: &mut Vita) -> u32 {
    tex_of(v).0[0] >> 3 & 7
}

// --- États préparés : mots 0 programme, 1 bloc de mémoire, 2 uniformes ; bloc : textures puis tampons ---

fn pre_size(_: &mut Vita) -> u32 {
    16 * 16 + 16 * 4
}
fn pre_init(v: &mut Vita) -> u32 {
    let (p, prog, mem) = (v.a(0), v.a(1), v.a(2));
    v.mem.w32(p, prog);
    v.mem.w32(p + 4, mem);
    v.mem.w32(p + 8, 0);
    v.mem.slice_mut(mem, 320).fill(0);
    0
}
fn pre_default(v: &mut Vita) -> u32 {
    let (p, d) = (v.a(0), v.a(1));
    v.mem.w32(p + 8, d);
    0
}
fn pre_get_default(v: &mut Vita) -> u32 {
    v.mem.r32(v.a(0) + 8)
}
fn pre_tex(v: &mut Vita) -> u32 {
    let (p, i, t) = (v.a(0), v.a(1) & 15, TexWords::read(&v.mem, v.a(2)));
    let b = v.mem.r32(p + 4);
    t.write(&v.mem, b + 16 * i);
    0
}
fn pre_textures(v: &mut Vita) -> u32 {
    let (p, l) = (v.a(0), v.a(1));
    let b = v.mem.r32(p + 4);
    let prog = v.mem.r32(p);
    let n = v.gxm.vprogs.get(&prog).map(|p| p.gxp.clone()).or(v.gxm.fprogs.get(&prog).map(|p| p.gxp.clone())).map_or(0, |g| g.params.iter().filter(|p| p.cat == 2).map(|p| p.res + 1).max().unwrap_or(0));
    for i in 0..n.min(16) {
        TexWords::read(&v.mem, l + 16 * i).write(&v.mem, b + 16 * i);
    }
    0
}
fn pre_buffer(v: &mut Vita) -> u32 {
    let (p, i, d) = (v.a(0), v.a(1) & 15, v.a(2));
    let b = v.mem.r32(p + 4);
    v.mem.w32(b + 256 + 4 * i, d);
    0
}
fn pre_buffers(v: &mut Vita) -> u32 {
    let (p, l) = (v.a(0), v.a(1));
    let b = v.mem.r32(p + 4);
    for i in 0..14 {
        let d = v.mem.r32(l + 4 * i);
        v.mem.w32(b + 256 + 4 * i, d);
    }
    0
}
fn pre_apply(v: &mut Vita, vertex: bool) -> u32 {
    let (c, p) = (v.a(0), v.a(1));
    let m = v.mem;
    let Some(cx) = v.gxm.contexts.get_mut(&c) else { return E_POINTER };
    if p == 0 {
        return 0;
    }
    let (prog, b, d) = (m.r32(p), m.r32(p + 4), m.r32(p + 8));
    let s = if vertex {
        cx.vprog = prog;
        &mut cx.v
    } else {
        cx.fprog = prog;
        &mut cx.f
    };
    for i in 0..16 {
        s.tex[i as usize] = TexWords::read(&m, b + 16 * i);
        s.buffers[i as usize] = m.r32(b + 256 + 4 * i);
    }
    s.default = d;
    0
}
fn pre_set_v(v: &mut Vita) -> u32 {
    pre_apply(v, true)
}
fn pre_set_f(v: &mut Vita) -> u32 {
    pre_apply(v, false)
}
fn pd_size(_: &mut Vita) -> u32 {
    64
}
fn pd_init(v: &mut Vita) -> u32 {
    let (p, prog, mem) = (v.a(0), v.a(1), v.a(2));
    v.mem.w32(p, prog);
    v.mem.w32(p + 4, mem);
    0
}
fn pd_stream(v: &mut Vita) -> u32 {
    let (p, i, d) = (v.a(0), v.a(1) & 15, v.a(2));
    let b = v.mem.r32(p + 4);
    v.mem.w32(b + 4 * i, d);
    0
}
fn pd_streams(v: &mut Vita) -> u32 {
    let (p, l) = (v.a(0), v.a(1));
    let b = v.mem.r32(p + 4);
    let n = v.gxm.vprogs.get(&v.mem.r32(p)).map_or(0, |p| p.streams.len() as u32);
    for i in 0..n {
        let d = v.mem.r32(l + 4 * i);
        v.mem.w32(b + 4 * i, d);
    }
    0
}
fn pd_params(v: &mut Vita) -> u32 {
    let p = v.a(0);
    for i in 1..5 {
        let x = v.a(i);
        v.mem.w32(p + 4 + 4 * i as u32, x);
    }
    v.mem.w32(p + 24, 0);
    0
}
fn pd_params_inst(v: &mut Vita) -> u32 {
    pd_params(v);
    let (p, w) = (v.a(0), v.a(5));
    v.mem.w32(p + 24, w);
    0
}
fn pd_draw(v: &mut Vita) -> u32 {
    let (c, p) = (v.a(0), v.a(1));
    let m = v.mem;
    let (b, n) = (m.r32(p + 4), v.gxm.vprogs.get(&m.r32(p)).map_or(0, |p| p.streams.len() as u32));
    if let Some(cx) = v.gxm.contexts.get_mut(&c) {
        for i in 0..n.min(16) {
            cx.streams[i as usize] = m.r32(b + 4 * i);
        }
    }
    v.draw(c, m.r32(p + 8), m.r32(p + 12), m.r32(p + 16), m.r32(p + 20), m.r32(p + 24))
}

// --- File d'affichage ---

fn dq_add(v: &mut Vita) -> u32 {
    let data = v.a(2);
    let max = v.gxm.max_pending;
    // Au plus `max` images en attente, en plus de celle qui est affichée.
    if v.dq_wait(max) {
        return 0;
    }
    let n = v.gxm.data_size;
    // Anneau de données recopiées.
    if v.gxm.slots.is_empty() {
        for _ in 0..16 {
            let a = v.kalloc(n.max(16));
            v.gxm.slots.push(a);
        }
    }
    let slot = v.gxm.slots[v.gxm.next_slot % 16];
    v.gxm.next_slot += 1;
    let d = v.mem.slice(data, n).to_vec();
    v.mem.slice_mut(slot, d.len() as u32).copy_from_slice(&d);
    v.gxm.queue.push_back(slot);
    v.gxm.pending += 1;
    for t in v.waiters(|w| w == Wait::Queue) {
        v.wake(t, 0);
    }
    0
}
fn dq_finish(v: &mut Vita) -> u32 {
    v.dq_wait(0);
    0
}
fn fill(v: &mut Vita) -> u32 {
    let (color, fmt, dst, x, y, w, h, stride) = (v.a(0), v.a(1), v.a(2), v.a(3), v.a(4), v.a(5), v.a(6), v.a(7) as i32);
    // Formats de quatre octets seulement.
    if fmt != 0x000D_0000 && fmt != 0 {
        v.warn(&format!("sceGxmTransferFill : format {fmt:08x}"));
    }
    for j in 0..h.min(4096) {
        for i in 0..w.min(4096) {
            v.mem.w32(dst.wrapping_add(((y + j) as i32 * stride) as u32).wrapping_add(4 * (x + i)), color);
        }
    }
    0
}

pub const TABLE: &[(&str, F)] = &[
    ("sceGxmInitialize", initialize),
    ("sceGxmVshInitialize", initialize),
    ("sceGxmTerminate", terminate),
    ("sceGxmGetNotificationRegion", notif_region),
    ("sceGxmNotificationWait", finish),
    ("sceGxmMapMemory", zero),
    ("sceGxmUnmapMemory", zero),
    ("sceGxmMapVertexUsseMemory", map_usse),
    ("sceGxmUnmapVertexUsseMemory", zero),
    ("sceGxmMapFragmentUsseMemory", map_usse),
    ("sceGxmUnmapFragmentUsseMemory", zero),
    ("sceGxmCreateContext", create_context),
    ("sceGxmDestroyContext", destroy_context),
    ("sceGxmFinish", finish),
    ("sceGxmSyncObjectCreate", sync_create),
    ("sceGxmSyncObjectDestroy", zero),
    ("sceGxmCreateRenderTarget", rt_create),
    ("sceGxmDestroyRenderTarget", zero),
    ("sceGxmGetRenderTargetMemSize", rt_size),
    ("sceGxmPadHeartbeat", zero),
    ("sceGxmColorSurfaceInit", color_init),
    ("sceGxmColorSurfaceInitDisabled", color_disable),
    ("sceGxmColorSurfaceGetClip", color_get_clip),
    ("sceGxmColorSurfaceSetClip", color_set_clip),
    ("sceGxmColorSurfaceGetData", color_get_data),
    ("sceGxmColorSurfaceSetData", color_set_data),
    ("sceGxmColorSurfaceGetFormat", color_get_format),
    ("sceGxmColorSurfaceSetFormat", color_set_format),
    ("sceGxmColorSurfaceGetStrideInPixels", color_get_stride),
    ("sceGxmColorSurfaceGetType", color_get_type),
    ("sceGxmColorSurfaceIsEnabled", color_enabled),
    ("sceGxmColorSurfaceSetScaleMode", zero),
    ("sceGxmColorSurfaceSetGammaMode", zero),
    ("sceGxmColorSurfaceSetDitherMode", zero),
    ("sceGxmDepthStencilSurfaceInit", ds_init),
    ("sceGxmDepthStencilSurfaceInitDisabled", ds_disable),
    ("sceGxmDepthStencilSurfaceGetBackgroundDepth", ds_get_depth),
    ("sceGxmDepthStencilSurfaceSetBackgroundDepth", ds_set_depth),
    ("sceGxmDepthStencilSurfaceGetBackgroundStencil", ds_get_stencil),
    ("sceGxmDepthStencilSurfaceSetBackgroundStencil", ds_set_stencil),
    ("sceGxmDepthStencilSurfaceSetForceLoadMode", ds_load),
    ("sceGxmDepthStencilSurfaceSetForceStoreMode", ds_store),
    ("sceGxmBeginScene", begin),
    ("sceGxmEndScene", end),
    ("sceGxmMidSceneFlush", mid),
    ("sceGxmDraw", draw),
    ("sceGxmDrawInstanced", draw_instanced),
    ("sceGxmSetVertexProgram", set_vp),
    ("sceGxmSetFragmentProgram", set_fp),
    ("sceGxmSetVertexStream", set_stream),
    ("sceGxmSetVertexTexture", set_vtex),
    ("sceGxmSetFragmentTexture", set_ftex),
    ("sceGxmSetVertexUniformBuffer", set_vub),
    ("sceGxmSetFragmentUniformBuffer", set_fub),
    ("sceGxmSetVertexDefaultUniformBuffer", set_vdub),
    ("sceGxmSetFragmentDefaultUniformBuffer", set_fdub),
    ("sceGxmReserveVertexDefaultUniformBuffer", reserve_v),
    ("sceGxmReserveFragmentDefaultUniformBuffer", reserve_f),
    ("sceGxmSetUniformDataF", uniform),
    ("sceGxmSetFrontDepthFunc", front_depth),
    ("sceGxmSetBackDepthFunc", back_depth),
    ("sceGxmSetFrontDepthWriteEnable", front_write),
    ("sceGxmSetBackDepthWriteEnable", back_write),
    ("sceGxmSetFrontFragmentProgramEnable", front_enable),
    ("sceGxmSetBackFragmentProgramEnable", back_enable),
    ("sceGxmSetFrontStencilRef", front_ref),
    ("sceGxmSetBackStencilRef", back_ref),
    ("sceGxmSetFrontStencilFunc", front_stencil),
    ("sceGxmSetBackStencilFunc", back_stencil),
    ("sceGxmSetFrontPointLineWidth", front_width),
    ("sceGxmSetBackPointLineWidth", back_width),
    ("sceGxmSetFrontDepthBias", front_bias),
    ("sceGxmSetBackDepthBias", back_bias),
    ("sceGxmSetFrontPolygonMode", zero),
    ("sceGxmSetBackPolygonMode", zero),
    ("sceGxmSetFrontLineFillLastPixelEnable", zero),
    ("sceGxmSetBackLineFillLastPixelEnable", zero),
    ("sceGxmSetFrontVisibilityTestEnable", zero),
    ("sceGxmSetBackVisibilityTestEnable", zero),
    ("sceGxmSetFrontVisibilityTestIndex", zero),
    ("sceGxmSetBackVisibilityTestIndex", zero),
    ("sceGxmSetFrontVisibilityTestOp", zero),
    ("sceGxmSetBackVisibilityTestOp", zero),
    ("sceGxmSetVisibilityBuffer", zero),
    ("sceGxmSetTwoSidedEnable", two_sided),
    ("sceGxmSetCullMode", set_cull),
    ("sceGxmSetViewport", viewport),
    ("sceGxmSetViewportEnable", viewport_enable),
    ("sceGxmSetRegionClip", region),
    ("sceGxmSetDefaultRegionClipAndViewport", region_view),
    ("sceGxmSetWClampEnable", zero),
    ("sceGxmSetWClampValue", zero),
    ("sceGxmSetWBufferEnable", zero),
    ("sceGxmSetYuvProfile", zero),
    ("sceGxmSetValidationEnable", zero),
    ("sceGxmSetWarningEnabled", zero),
    ("sceGxmPushUserMarker", zero),
    ("sceGxmPopUserMarker", zero),
    ("sceGxmSetUserMarker", zero),
    ("sceGxmProgramCheck", prog_check),
    ("sceGxmProgramGetSize", prog_size),
    ("sceGxmProgramGetType", prog_type),
    ("sceGxmProgramGetDefaultUniformBufferSize", prog_default),
    ("sceGxmProgramGetParameterCount", prog_count),
    ("sceGxmProgramGetParameter", prog_param),
    ("sceGxmProgramFindParameterByName", prog_find),
    ("sceGxmProgramFindParameterBySemantic", prog_find_sem),
    ("sceGxmProgramIsDiscardUsed", prog_discard),
    ("sceGxmProgramIsDepthReplaceUsed", prog_depth),
    ("sceGxmProgramIsSpriteCoordUsed", prog_sprite),
    ("sceGxmProgramIsNativeColorUsed", prog_native),
    ("sceGxmProgramParameterGetIndex", param_index),
    ("sceGxmProgramParameterGetName", param_name),
    ("sceGxmProgramParameterGetCategory", param_cat),
    ("sceGxmProgramParameterGetType", param_type),
    ("sceGxmProgramParameterGetComponentCount", param_comps),
    ("sceGxmProgramParameterGetContainerIndex", param_cont),
    ("sceGxmProgramParameterGetSemantic", param_sem),
    ("sceGxmProgramParameterGetSemanticIndex", param_semi),
    ("sceGxmProgramParameterGetArraySize", param_array),
    ("sceGxmProgramParameterGetResourceIndex", param_res),
    ("sceGxmProgramParameterIsSamplerCube", param_cube),
    ("sceGxmVertexProgramGetProgram", from_prog),
    ("sceGxmFragmentProgramGetProgram", from_prog),
    ("sceGxmShaderPatcherCreate", sp_create),
    ("sceGxmShaderPatcherDestroy", zero),
    ("sceGxmShaderPatcherSetUserData", sp_set_user),
    ("sceGxmShaderPatcherGetUserData", sp_user),
    ("sceGxmShaderPatcherRegisterProgram", sp_register),
    ("sceGxmShaderPatcherUnregisterProgram", zero),
    ("sceGxmShaderPatcherForceUnregisterProgram", zero),
    ("sceGxmShaderPatcherGetProgramFromId", sp_from_id),
    ("sceGxmShaderPatcherCreateVertexProgram", sp_vertex),
    ("sceGxmShaderPatcherCreateFragmentProgram", sp_fragment),
    ("sceGxmShaderPatcherCreateMaskUpdateFragmentProgram", sp_mask),
    ("sceGxmShaderPatcherAddRefVertexProgram", zero),
    ("sceGxmShaderPatcherAddRefFragmentProgram", zero),
    ("sceGxmShaderPatcherGetVertexProgramRefCount", refcount),
    ("sceGxmShaderPatcherGetFragmentProgramRefCount", refcount),
    ("sceGxmShaderPatcherReleaseVertexProgram", sp_release_v),
    ("sceGxmShaderPatcherReleaseFragmentProgram", sp_release_f),
    ("sceGxmShaderPatcherGetHostMemAllocated", zero),
    ("sceGxmShaderPatcherGetBufferMemAllocated", zero),
    ("sceGxmShaderPatcherGetVertexUsseMemAllocated", zero),
    ("sceGxmShaderPatcherGetFragmentUsseMemAllocated", zero),
    ("sceGxmTextureInitSwizzled", tex_swz),
    ("sceGxmTextureInitSwizzledArbitrary", tex_swz_arb),
    ("sceGxmTextureInitLinear", tex_linear),
    ("sceGxmTextureInitLinearStrided", tex_strided),
    ("sceGxmTextureInitTiled", tex_tiled),
    ("sceGxmTextureInitCube", tex_cube),
    ("sceGxmTextureInitCubeArbitrary", tex_cube_arb),
    ("sceGxmTextureValidate", zero),
    ("sceGxmTextureSetMinFilter", set_min),
    ("sceGxmTextureSetMagFilter", set_mag),
    ("sceGxmTextureSetMipFilter", set_mip),
    ("sceGxmTextureSetUAddrMode", set_u),
    ("sceGxmTextureSetVAddrMode", set_v),
    ("sceGxmTextureSetUAddrModeSafe", set_u),
    ("sceGxmTextureSetVAddrModeSafe", set_v),
    ("sceGxmTextureSetFormat", set_fmt),
    ("sceGxmTextureSetLodBias", set_bias),
    ("sceGxmTextureSetStride", set_stride),
    ("sceGxmTextureSetWidth", set_w),
    ("sceGxmTextureSetHeight", set_h),
    ("sceGxmTextureSetData", set_data),
    ("sceGxmTextureSetMipmapCount", set_mips),
    ("sceGxmTextureSetPalette", set_pal),
    ("sceGxmTextureSetGammaMode", set_gamma),
    ("sceGxmTextureGetWidth", get_w),
    ("sceGxmTextureGetHeight", get_h),
    ("sceGxmTextureGetFormat", get_fmt),
    ("sceGxmTextureGetType", get_type),
    ("sceGxmTextureGetData", get_data),
    ("sceGxmTextureGetPalette", get_pal),
    ("sceGxmTextureGetMipmapCount", get_mips),
    ("sceGxmTextureGetStride", get_stride),
    ("sceGxmTextureGetLodBias", get_bias),
    ("sceGxmTextureGetMinFilter", get_min),
    ("sceGxmTextureGetMagFilter", get_mag),
    ("sceGxmTextureGetMipFilter", get_mipf),
    ("sceGxmTextureGetUAddrMode", get_u),
    ("sceGxmTextureGetVAddrMode", get_v),
    ("sceGxmGetPrecomputedVertexStateSize", pre_size),
    ("sceGxmPrecomputedVertexStateInit", pre_init),
    ("sceGxmPrecomputedVertexStateSetDefaultUniformBuffer", pre_default),
    ("sceGxmPrecomputedVertexStateGetDefaultUniformBuffer", pre_get_default),
    ("sceGxmPrecomputedVertexStateSetTexture", pre_tex),
    ("sceGxmPrecomputedVertexStateSetAllTextures", pre_textures),
    ("sceGxmPrecomputedVertexStateSetUniformBuffer", pre_buffer),
    ("sceGxmPrecomputedVertexStateSetAllUniformBuffers", pre_buffers),
    ("sceGxmSetPrecomputedVertexState", pre_set_v),
    ("sceGxmGetPrecomputedFragmentStateSize", pre_size),
    ("sceGxmPrecomputedFragmentStateInit", pre_init),
    ("sceGxmPrecomputedFragmentStateSetDefaultUniformBuffer", pre_default),
    ("sceGxmPrecomputedFragmentStateGetDefaultUniformBuffer", pre_get_default),
    ("sceGxmPrecomputedFragmentStateSetTexture", pre_tex),
    ("sceGxmPrecomputedFragmentStateSetAllTextures", pre_textures),
    ("sceGxmPrecomputedFragmentStateSetUniformBuffer", pre_buffer),
    ("sceGxmPrecomputedFragmentStateSetAllUniformBuffers", pre_buffers),
    ("sceGxmSetPrecomputedFragmentState", pre_set_f),
    ("sceGxmGetPrecomputedDrawSize", pd_size),
    ("sceGxmPrecomputedDrawInit", pd_init),
    ("sceGxmPrecomputedDrawSetVertexStream", pd_stream),
    ("sceGxmPrecomputedDrawSetAllVertexStreams", pd_streams),
    ("sceGxmPrecomputedDrawSetParams", pd_params),
    ("sceGxmPrecomputedDrawSetParamsInstanced", pd_params_inst),
    ("sceGxmDrawPrecomputed", pd_draw),
    ("sceGxmDisplayQueueAddEntry", dq_add),
    ("sceGxmDisplayQueueFinish", dq_finish),
    ("sceGxmTransferFill", fill),
    ("sceGxmTransferFinish", zero),
];
