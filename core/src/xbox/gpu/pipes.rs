//! Chaînes de dessin compilées : à la demande, par des fils à part, et d'avance d'après la liste gardée des
//! réglages déjà vus par ce programme (le pilote garde aussi son code compilé, si l'appareil le permet).
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use super::shader::*;

pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Profondeur en flottants : la conversion en entiers (16 ou 24 bits) se fait à la relecture, par un calcul
/// connu, et non par celle du matériel (qui diffère d'un pilote à l'autre). `z24` : avec stencil, en flottants si
/// l'appareil le permet (sinon 24 bits du matériel).
pub const Z16: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[derive(Default)]
struct Work {
    /// Réglages demandés (None : pas encore prêts).
    map: HashMap<Key, Option<wgpu::RenderPipeline>>,
    queue: VecDeque<Key>,
    stop: bool,
    /// Réglages nouveaux depuis la dernière écriture.
    fresh: usize,
    seconds: f64,
    built: usize,
}

struct Shared {
    device: wgpu::Device,
    layout: wgpu::PipelineLayout,
    cache: Option<wgpu::PipelineCache>,
    z24: wgpu::TextureFormat,
    w: Mutex<Work>,
    start: Condvar,
    done: Condvar,
}

pub struct Pipes {
    s: Arc<Shared>,
    cache_path: Option<PathBuf>,
    keys_path: Option<PathBuf>,
    pub waits: u64,
    pub wait_s: f64,
}

/// Version des programmes : les réglages gardés d'une autre version sont oubliés.
fn version() -> u32 {
    let t = [include_str!("shader.rs"), include_str!("pipes.rs")];
    t.iter().fold(1, |h, s| h * 31 ^ crate::jit::hash_fast(s.as_bytes())) as u32
}

pub fn compare(f: u32) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    [C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual, C::GreaterEqual, C::Always][(f & 7) as usize]
}

/// Facteur de mélange du NV2A réduit à 4 bits (voir `factor`).
pub fn factor_code(f: u32) -> u32 {
    match f {
        0 => 0,
        0x300..=0x308 => 2 + (f - 0x300),
        0x8001..=0x8004 => 11 + (f - 0x8001),
        _ => 1,
    }
}
fn factor(c: u32, no_alpha: bool) -> wgpu::BlendFactor {
    use wgpu::BlendFactor as F;
    match c {
        0 => F::Zero,
        2 => F::Src,
        3 => F::OneMinusSrc,
        4 => F::SrcAlpha,
        5 => F::OneMinusSrcAlpha,
        // Image sans alpha : il vaut 1 pour le mélange.
        6 if no_alpha => F::One,
        7 if no_alpha => F::Zero,
        10 if no_alpha => F::Zero,
        6 => F::DstAlpha,
        7 => F::OneMinusDstAlpha,
        8 => F::Dst,
        9 => F::OneMinusDst,
        10 => F::SrcAlphaSaturated,
        // Constante : couleur, ou son alpha recopié sur les quatre voies par l'appelant.
        11 | 13 => F::Constant,
        12 | 14 => F::OneMinusConstant,
        _ => F::One,
    }
}

pub fn blend_state(k: &Key) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    let b = k[K_BLEND];
    if b & B_ON == 0 {
        return None;
    }
    let no_alpha = b & B_NO_ALPHA != 0;
    let (sf, df) = (factor(b >> B_SF_SHIFT & 15, no_alpha), factor(b >> B_DF_SHIFT & 15, no_alpha));
    let color = match b >> B_EQ_SHIFT & 7 {
        1 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Min },
        2 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Max },
        3 => C { src_factor: sf, dst_factor: df, operation: Op::Subtract },
        4 => C { src_factor: sf, dst_factor: df, operation: Op::ReverseSubtract },
        _ => C { src_factor: sf, dst_factor: df, operation: Op::Add },
    };
    // Image sans alpha : la voie alpha de la texture garde le bit libre du format, remis à zéro par un tracé.
    let alpha = if no_alpha {
        C { src_factor: F::Zero, dst_factor: F::Zero, operation: Op::Add }
    } else {
        // Le facteur « alpha saturé » vaut 1 sur la voie alpha, comme dans le dessin logiciel.
        color
    };
    Some(wgpu::BlendState { color, alpha })
}

pub fn write_mask(k: &Key) -> wgpu::ColorWrites {
    let m = k[K_BLEND] >> B_MASK_SHIFT & 15;
    let mut w = wgpu::ColorWrites::empty();
    for (b, c) in [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA].into_iter().enumerate() {
        if m >> b & 1 != 0 {
            w |= c;
        }
    }
    w
}

/// Opération de stencil du NV2A réduite à 3 bits.
pub fn stencil_code(op: u32) -> u32 {
    match op {
        0 => 1,
        0x1E01 => 2,
        0x1E02 => 3,
        0x1E03 => 4,
        0x150A => 5,
        0x8507 => 6,
        0x8508 => 7,
        _ => 0,
    }
}

pub fn depth_state(k: &Key, z24: wgpu::TextureFormat) -> Option<wgpu::DepthStencilState> {
    use wgpu::StencilOperation as S;
    let zkind = k[K_BLEND] >> B_ZKIND_SHIFT & 3;
    if zkind == 0 {
        return None;
    }
    let d = k[K_DEPTH];
    let op = |v: u32| [S::Keep, S::Zero, S::Replace, S::IncrementClamp, S::DecrementClamp, S::Invert, S::IncrementWrap, S::DecrementWrap][(v & 7) as usize];
    let stencil = if d & D_STENCIL != 0 && zkind == 2 {
        let face = wgpu::StencilFaceState { compare: compare(d >> D_SFUNC_SHIFT), fail_op: op(d >> D_OPS_SHIFT), depth_fail_op: op(d >> (D_OPS_SHIFT + 3)), pass_op: op(d >> (D_OPS_SHIFT + 6)) };
        wgpu::StencilState { front: face, back: face, read_mask: k[K_SMASK] & 255, write_mask: k[K_SMASK] >> 8 & 255 }
    } else {
        Default::default()
    };
    Some(wgpu::DepthStencilState { format: if zkind == 1 { Z16 } else { z24 }, depth_write_enabled: Some(d & D_WRITE != 0), depth_compare: Some(compare(d)), stencil, bias: Default::default() })
}

fn build(s: &Shared, k: &Key) -> wgpu::RenderPipeline {
    let src = wgsl(k);
    let module = crate::gpu_cache::module(&s.device, wgpu::ShaderModuleDescriptor { label: Some("nv2a"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    use wgpu::VertexFormat as V;
    let mut at: Vec<wgpu::VertexAttribute> = (0..7).map(|j| wgpu::VertexAttribute { format: V::Float32x4, offset: 16 * j, shader_location: j as u32 }).collect();
    at.push(wgpu::VertexAttribute { format: V::Float32, offset: 112, shader_location: 7 });
    s.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("nv2a"),
        layout: Some(&s.layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: VSIZE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })] },
        primitive: wgpu::PrimitiveState { unclipped_depth: k[K_BLEND] & B_UNCLIPPED != 0, ..Default::default() },
        depth_stencil: depth_state(k, s.z24),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: blend_state(k), write_mask: write_mask(k) })] }),
        multiview_mask: None,
        cache: s.cache.as_ref(),
    })
}

impl Pipes {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo, layout: wgpu::PipelineLayout, cache_ok: bool, dir: Option<&std::path::Path>, tag: u32, z24: wgpu::TextureFormat) -> Pipes {
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("nv2a_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let cache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("nv2a"), data: data.as_deref(), fallback: true }) }
        });
        let s = Arc::new(Shared { device: device.clone(), layout, cache, z24, w: Default::default(), start: Condvar::new(), done: Condvar::new() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 3).clamp(1, 4);
        for _ in 0..n {
            let s = s.clone();
            let _ = std::thread::Builder::new().name("programmes nv2a".into()).spawn(move || loop {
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
        let mut p = Pipes { s, cache_path, keys_path: dir.map(|d| d.join(format!("programmes-nv2a-{tag:x}.bin"))), waits: 0, wait_s: 0.0 };
        p.load();
        p
    }

    /// Liste des réglages : version, puis les réglages.
    fn load(&mut self) {
        let Some(b) = self.keys_path.as_ref().and_then(|p| std::fs::read(p).ok()) else { return };
        let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if v.is_empty() || v[0] != version() {
            return;
        }
        let mut w = self.s.w.lock().unwrap();
        for c in v[1..].chunks_exact(KEY) {
            let k: Key = c.try_into().unwrap();
            w.map.insert(k, None);
            w.queue.push_back(k);
        }
        drop(w);
        self.s.start.notify_all();
    }

    /// Réglages et code compilé gardés, s'il y en a de nouveaux ; `background` : par un fil à part.
    pub fn save(&self, background: bool) {
        {
            let mut w = self.s.w.lock().unwrap();
            if std::mem::take(&mut w.fresh) == 0 {
                return;
            }
        }
        let (s, cp, kp) = (self.s.clone(), self.cache_path.clone(), self.keys_path.clone());
        let job = move || {
            let keys = {
                let w = s.w.lock().unwrap();
                let mut v = vec![version()];
                let mut ks: Vec<&Key> = w.map.keys().collect();
                ks.sort();
                ks.iter().for_each(|k| v.extend_from_slice(*k));
                v
            };
            let put = |p: &PathBuf, d: &[u8]| {
                let t = p.with_extension("tmp");
                if std::fs::write(&t, d).is_ok() {
                    let _ = std::fs::rename(&t, p);
                }
            };
            if let (Some(p), Some(d)) = (&cp, s.cache.as_ref().and_then(|c| c.get_data())) {
                put(p, &d);
            }
            if let Some(p) = &kp {
                put(p, bytemuck::cast_slice(&keys));
            }
        };
        if background {
            let _ = std::thread::Builder::new().name("programmes nv2a (écriture)".into()).spawn(job);
        } else {
            job();
        }
    }

    /// Chaîne du réglage `k` : demandée en tête de file si elle est nouvelle, attendue si elle n'est pas prête.
    pub fn get(&mut self, k: &Key) -> wgpu::RenderPipeline {
        let mut w = self.s.w.lock().unwrap();
        if let Some(Some(p)) = w.map.get(k) {
            return p.clone();
        }
        if !w.map.contains_key(k) {
            w.map.insert(*k, None);
            w.fresh += 1;
            w.queue.push_front(*k);
            self.s.start.notify_one();
        } else if let Some(i) = w.queue.iter().position(|q| q == k) {
            let q = w.queue.remove(i).unwrap();
            w.queue.push_front(q);
        }
        self.waits += 1;
        let t = std::time::Instant::now();
        loop {
            if let Some(Some(p)) = w.map.get(k) {
                self.wait_s += t.elapsed().as_secs_f64();
                return p.clone();
            }
            w = self.s.done.wait(w).unwrap();
        }
    }

    /// Chaîne du réglage `k` si elle est prête ; sinon demandée en tête de file, sans attendre.
    pub fn try_get(&mut self, k: &Key) -> Option<wgpu::RenderPipeline> {
        let mut w = self.s.w.lock().unwrap();
        match w.map.get(k) {
            Some(Some(p)) => return Some(p.clone()),
            Some(None) => {
                if let Some(i) = w.queue.iter().position(|q| q == k) {
                    let q = w.queue.remove(i).unwrap();
                    w.queue.push_front(q);
                }
            }
            None => {
                w.map.insert(*k, None);
                w.fresh += 1;
                w.queue.push_front(*k);
                self.s.start.notify_one();
            }
        }
        None
    }

    pub fn stats(&self) -> String {
        let w = self.s.w.lock().unwrap();
        format!("{} programmes ({} compilés, {:.2} s), {} attentes ({:.0} ms)", w.map.len(), w.built, w.seconds, self.waits, self.wait_s * 1000.0)
    }
}

impl Drop for Pipes {
    fn drop(&mut self) {
        self.s.w.lock().unwrap().stop = true;
        self.s.start.notify_all();
    }
}
