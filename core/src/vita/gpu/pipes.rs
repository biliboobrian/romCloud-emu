//! Programmes de dessin : traduits et compilés par des fils à part, gardés par réglage (programme de pixels,
//! mélange, tests) ; la liste des réglages vus par ce jeu est gardée pour les préparer d'avance la fois suivante
//! (le pilote garde aussi son code compilé, si l'appareil le permet).
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use super::super::gxp::Gxp;
use super::super::raster::{Blend, Draw, Stencil};
use super::shader::{self, Built};

pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Réglage d'un tracé. `blend` : bit 0 mélange, 4-7 opération des couleurs, 8-11 de l'alpha, 12-27 facteurs,
/// 28-31 masque. `ds` : 0-2 test de profondeur, 3 écriture, 4 gabarit, 8-19 test et opérations, 24-39 masques.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    /// Somme du programme de pixels (0 : aucun, profondeur et gabarit seuls).
    pub prog: u64,
    pub ty: u32,
    pub blend: u32,
    pub ds: u64,
}

fn factor(k: u32) -> Option<wgpu::BlendFactor> {
    use wgpu::BlendFactor as F;
    Some(match k {
        0 => F::Zero,
        1 => F::One,
        2 => F::Src,
        3 => F::OneMinusSrc,
        4 => F::SrcAlpha,
        5 => F::OneMinusSrcAlpha,
        6 => F::Dst,
        7 => F::OneMinusDst,
        8 => F::DstAlpha,
        9 => F::OneMinusDstAlpha,
        10 => F::SrcAlphaSaturated,
        // min(alpha de l'image, 1 - alpha) : pas de facteur équivalent.
        _ => return None,
    })
}

fn component(op: u32, src: u32, dst: u32) -> Option<wgpu::BlendComponent> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    Some(match op {
        0 => C { src_factor: F::One, dst_factor: F::Zero, operation: Op::Add },
        1..=3 => C { src_factor: factor(src)?, dst_factor: factor(dst)?, operation: [Op::Add, Op::Subtract, Op::ReverseSubtract][op as usize - 1] },
        4 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Min },
        _ => C { src_factor: F::One, dst_factor: F::One, operation: Op::Max },
    })
}

fn blend_state(b: u32) -> Option<Option<wgpu::BlendState>> {
    if b & 1 == 0 {
        return Some(None);
    }
    let f = |s: u32| b >> s & 15;
    Some(Some(wgpu::BlendState { color: component(f(4), f(12), f(16))?, alpha: component(f(8), f(20), f(24))? }))
}

fn write_mask(b: u32) -> wgpu::ColorWrites {
    // Masque de la console : 1 alpha, 2 rouge, 4 vert, 8 bleu.
    let mut w = wgpu::ColorWrites::empty();
    for (bit, c) in [(29, wgpu::ColorWrites::RED), (30, wgpu::ColorWrites::GREEN), (31, wgpu::ColorWrites::BLUE), (28, wgpu::ColorWrites::ALPHA)] {
        if b >> bit & 1 != 0 {
            w |= c;
        }
    }
    w
}

fn compare(f: u64) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    [C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual, C::GreaterEqual, C::Always][(f & 7) as usize]
}

fn depth_state(ds: u64, format: wgpu::TextureFormat) -> wgpu::DepthStencilState {
    use wgpu::StencilOperation as S;
    let op = |v: u64| [S::Keep, S::Zero, S::Replace, S::IncrementClamp, S::DecrementClamp, S::Invert, S::IncrementWrap, S::DecrementWrap][(v & 7) as usize];
    let stencil = if ds >> 4 & 1 != 0 {
        let face = wgpu::StencilFaceState { compare: compare(ds >> 8), fail_op: op(ds >> 11), depth_fail_op: op(ds >> 14), pass_op: op(ds >> 17) };
        wgpu::StencilState { front: face, back: face, read_mask: (ds >> 24 & 255) as u32, write_mask: (ds >> 32 & 255) as u32 }
    } else {
        Default::default()
    };
    wgpu::DepthStencilState { format, depth_write_enabled: Some(ds >> 3 & 1 != 0), depth_compare: Some(compare(ds)), stencil, bias: Default::default() }
}

/// Réglage d'un dessin ; `color` : la scène a une image de couleur. None : mélange sans équivalent (repli).
pub fn key(d: &Draw, color: bool, fault: u32) -> Option<Key> {
    let st: &Stencil = &d.stencil;
    let on = !(st.func == 7 && st.fail == 0 && st.zfail == 0 && st.pass == 0);
    let mut ds = (d.depth_func & 7) as u64 | (d.depth_write as u64) << 3;
    if fault == 3 {
        ds ^= 1;
    }
    if on && fault != 4 {
        ds |= 1 << 4 | (st.func as u64 & 7) << 8 | (st.fail as u64 & 7) << 11 | (st.zfail as u64 & 7) << 14 | (st.pass as u64 & 7) << 17 | (st.cmask as u64) << 24 | (st.wmask as u64) << 32;
    }
    let Some(f) = &d.frag else { return Some(Key { prog: 0, ty: 0, blend: 0, ds }) };
    let mut blend = blend_bits(&f.blend, color && fault != 7);
    if fault == 2 && f.blend.on {
        blend ^= 1 << 12;
    }
    if fault == 7 {
        blend |= 15 << 28;
    }
    blend_state(blend)?;
    Some(Key { prog: f.gxp.hash, ty: f.ty, blend, ds })
}

fn blend_bits(b: &Blend, color: bool) -> u32 {
    let blend = if b.on { 1 | (b.color & 15) << 4 | (b.alpha & 15) << 8 | (b.src & 15) << 12 | (b.dst & 15) << 16 | (b.asrc & 15) << 20 | (b.adst & 15) << 24 } else { 0 };
    blend | if color { (b.mask & 15) << 28 } else { 0 }
}

/// Réglage le plus probable d'un programme qui vient d'être créé : tests du contexte à son départ.
pub fn guess(prog: u64, ty: u32, b: &Blend) -> Option<Key> {
    let blend = blend_bits(b, true);
    blend_state(blend)?;
    Some(Key { prog, ty, blend, ds: 3 | 1 << 3 })
}

/// Programme traduit et ses liaisons.
pub struct Prog {
    pub built: Built,
    module: wgpu::ShaderModule,
    pub bgl: Option<wgpu::BindGroupLayout>,
    layout: wgpu::PipelineLayout,
}

#[derive(Clone)]
pub struct Ready {
    pub pipe: wgpu::RenderPipeline,
    pub prog: Arc<Prog>,
}

type Layouts = (Option<wgpu::BindGroupLayout>, wgpu::PipelineLayout);

#[derive(Default)]
struct Work {
    /// Réglages demandés (None : pas encore prêts ; Err : programme sans traduction).
    map: HashMap<Key, Option<Result<Ready, String>>>,
    progs: HashMap<(u64, u32), Result<Arc<Prog>, String>>,
    gxps: HashMap<u64, Arc<Gxp>>,
    layouts: HashMap<(usize, bool), Layouts>,
    queue: VecDeque<Key>,
    /// Réglages gardés d'une autre fois, par programme : préparés quand le programme arrive.
    known: HashMap<u64, Vec<Key>>,
    stop: bool,
    fresh: usize,
    seconds: f64,
    built: usize,
}

struct Shared {
    device: wgpu::Device,
    bgl0: wgpu::BindGroupLayout,
    cache: Option<wgpu::PipelineCache>,
    depth: wgpu::TextureFormat,
    clamp: bool,
    w: Mutex<Work>,
    start: Condvar,
    done: Condvar,
}

pub struct Pipes {
    s: Arc<Shared>,
    cache_path: Option<PathBuf>,
    keys_path: Option<PathBuf>,
    pub waits: u64,
}

fn version() -> u64 {
    let t = [include_str!("shader.rs"), include_str!("pipes.rs"), include_str!("../usse.rs"), include_str!("../gxp.rs")];
    t.iter().fold(1, |h, s| h * 31 ^ crate::jit::hash_fast(s.as_bytes()))
}

fn layouts(s: &Shared, n: usize, native: bool) -> Layouts {
    if let Some(l) = s.w.lock().unwrap().layouts.get(&(n, native)) {
        return l.clone();
    }
    let fr = wgpu::ShaderStages::FRAGMENT;
    let mut e = Vec::new();
    for j in 0..n as u32 {
        e.push(wgpu::BindGroupLayoutEntry { binding: 2 * j, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None });
        e.push(wgpu::BindGroupLayoutEntry { binding: 2 * j + 1, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None });
    }
    if native {
        e.push(wgpu::BindGroupLayoutEntry { binding: 2 * n as u32, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None });
    }
    let bgl = (!e.is_empty()).then(|| s.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gxm textures"), entries: &e }));
    let pl = match &bgl {
        Some(b) => s.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&s.bgl0), Some(b)], ..Default::default() }),
        None => s.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&s.bgl0)], ..Default::default() }),
    };
    s.w.lock().unwrap().layouts.entry((n, native)).or_insert((bgl, pl)).clone()
}

/// Contrôle du texte produit avant de le confier au pilote : une erreur donne le repli logiciel, pas un tracé perdu.
pub fn check(src: &str) -> Result<(), String> {
    use wgpu::naga;
    let m = naga::front::wgsl::parse_str(src).map_err(|e| format!("WGSL : {}", e.emit_to_string(src)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).map_err(|e| format!("WGSL : {e:?}"))?;
    Ok(())
}

fn prog(s: &Shared, hash: u64, ty: u32) -> Result<Arc<Prog>, String> {
    let (hit, g) = {
        let w = s.w.lock().unwrap();
        (w.progs.get(&(hash, ty)).cloned(), w.gxps.get(&hash).cloned())
    };
    if let Some(p) = hit {
        return p;
    }
    let make = || -> Result<Arc<Prog>, String> {
        let built = if hash == 0 { shader::depth_only() } else { shader::build(&*g.ok_or("programme inconnu")?, ty)? };
        check(&built.wgsl)?;
        let module = s.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gxm"), source: wgpu::ShaderSource::Wgsl(built.wgsl.as_str().into()) });
        let (bgl, layout) = layouts(s, built.units.len(), built.native);
        Ok(Arc::new(Prog { built, module, bgl, layout }))
    };
    let r = make();
    s.w.lock().unwrap().progs.entry((hash, ty)).or_insert(r).clone()
}

fn build(s: &Shared, k: &Key) -> Result<Ready, String> {
    let p = prog(s, k.prog, k.ty)?;
    use wgpu::VertexFormat as V;
    let at: Vec<wgpu::VertexAttribute> = (0..=p.built.vars.len()).map(|i| wgpu::VertexAttribute { format: V::Float32x4, offset: 16 * i as u64, shader_location: i as u32 }).collect();
    let blend = blend_state(k.blend).ok_or("mélange sans équivalent")?;
    let pipe = s.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gxm"),
        layout: Some(&p.layout),
        vertex: wgpu::VertexState { module: &p.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: p.built.vsize() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })] },
        primitive: wgpu::PrimitiveState { unclipped_depth: s.clamp, ..Default::default() },
        depth_stencil: Some(depth_state(k.ds, s.depth)),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &p.module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend, write_mask: if k.prog == 0 { wgpu::ColorWrites::empty() } else { write_mask(k.blend) } })] }),
        multiview_mask: None,
        cache: s.cache.as_ref(),
    });
    Ok(Ready { pipe, prog: p })
}

impl Pipes {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo, bgl0: wgpu::BindGroupLayout, cache_ok: bool, dir: Option<&std::path::Path>, depth: wgpu::TextureFormat, clamp: bool) -> Pipes {
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("gxm_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let cache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("gxm"), data: data.as_deref(), fallback: true }) }
        });
        let s = Arc::new(Shared { device: device.clone(), bgl0, cache, depth, clamp, w: Default::default(), start: Condvar::new(), done: Condvar::new() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 3).clamp(1, 3);
        for _ in 0..n {
            let s = s.clone();
            let _ = std::thread::Builder::new().name("programmes gxm".into()).spawn(move || loop {
                let k = {
                    let mut w = s.w.lock().unwrap();
                    loop {
                        if w.stop {
                            return;
                        }
                        if let Some(k) = w.queue.pop_front() {
                            break k;
                        }
                        w = s.start.wait(w).unwrap();
                    }
                };
                let t = std::time::Instant::now();
                let p = build(&s, &k);
                let mut w = s.w.lock().unwrap();
                w.map.insert(k, Some(p));
                w.seconds += t.elapsed().as_secs_f64();
                w.built += 1;
                s.done.notify_all();
            });
        }
        let mut p = Pipes { s, cache_path, keys_path: dir.map(|d| d.join("programmes-gxm.bin")), waits: 0 };
        p.load();
        p
    }

    fn tag(&self) -> u64 {
        version() ^ self.s.clamp as u64 ^ (self.s.depth == wgpu::TextureFormat::Depth32FloatStencil8) as u64 * 2
    }

    fn load(&mut self) {
        let Some(b) = self.keys_path.as_ref().and_then(|p| std::fs::read(p).ok()) else { return };
        let v: Vec<u64> = b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        if v.is_empty() || v[0] != self.tag() {
            return;
        }
        let mut w = self.s.w.lock().unwrap();
        for c in v[1..].chunks_exact(3) {
            let k = Key { prog: c[0], ty: c[1] as u32, blend: (c[1] >> 32) as u32, ds: c[2] };
            w.known.entry(k.prog).or_default().push(k);
        }
        // Le programme sans couleur n'attend personne.
        if let Some(l) = w.known.remove(&0) {
            for k in l {
                w.map.insert(k, None);
                w.queue.push_back(k);
            }
        }
        drop(w);
        self.s.start.notify_all();
    }

    /// Réglages et code compilé gardés, s'il y en a de nouveaux.
    pub fn save(&self) {
        let keys = {
            let mut w = self.s.w.lock().unwrap();
            if std::mem::take(&mut w.fresh) == 0 {
                return;
            }
            let mut v = vec![self.tag()];
            let mut ks: Vec<Key> = w.map.iter().filter(|(_, r)| matches!(r, Some(Ok(_)))).map(|(k, _)| *k).collect();
            ks.extend(w.known.values().flatten().copied());
            ks.sort_by_key(|k| (k.prog, k.ty, k.blend, k.ds));
            ks.dedup();
            for k in ks {
                v.extend_from_slice(&[k.prog, k.ty as u64 | (k.blend as u64) << 32, k.ds]);
            }
            v
        };
        let put = |p: &PathBuf, d: &[u8]| {
            let t = p.with_extension("tmp");
            if std::fs::write(&t, d).is_ok() {
                let _ = std::fs::rename(&t, p);
            }
        };
        if let (Some(p), Some(d)) = (&self.cache_path, self.s.cache.as_ref().and_then(|c| c.get_data())) {
            put(p, &d);
        }
        if let Some(p) = &self.keys_path {
            put(p, bytemuck::cast_slice(&keys));
        }
    }

    /// Programme de pixels créé : ses réglages connus (et `guess`, le plus probable) sont préparés à part.
    pub fn register(&self, g: &Arc<Gxp>, guess: Option<Key>) {
        let mut w = self.s.w.lock().unwrap();
        w.gxps.entry(g.hash).or_insert_with(|| g.clone());
        let mut l = w.known.remove(&g.hash).unwrap_or_default();
        l.extend(guess);
        for k in l {
            if !w.map.contains_key(&k) {
                w.map.insert(k, None);
                w.queue.push_back(k);
                self.s.start.notify_one();
            }
        }
    }

    /// Programme du réglage `k` ; attend sa compilation s'il n'est pas prêt. Err : pas de traduction (repli).
    pub fn get(&mut self, k: &Key, g: Option<&Arc<Gxp>>) -> Result<Ready, String> {
        let mut w = self.s.w.lock().unwrap();
        if let Some(Some(r)) = w.map.get(k) {
            return r.clone();
        }
        if let Some(g) = g {
            w.gxps.entry(g.hash).or_insert_with(|| g.clone());
        }
        if !w.map.contains_key(k) {
            w.map.insert(*k, None);
            w.fresh += 1;
            w.queue.push_front(*k);
            self.s.start.notify_one();
        } else if let Some(i) = w.queue.iter().position(|q| q == k) {
            // Demande pas encore commencée : en tête.
            let q = w.queue.remove(i).unwrap();
            w.queue.push_front(q);
        }
        self.waits += 1;
        loop {
            if let Some(Some(r)) = w.map.get(k) {
                return r.clone();
            }
            w = self.s.done.wait(w).unwrap();
        }
    }

    pub fn stats(&self) -> String {
        let w = self.s.w.lock().unwrap();
        format!("{} programmes ({} compilés, {:.2} s), {} attentes", w.map.len(), w.built, w.seconds, self.waits)
    }
}

impl Drop for Pipes {
    fn drop(&mut self) {
        self.s.w.lock().unwrap().stop = true;
        self.s.start.notify_all();
    }
}
