//! Programmes de dessin compilés : à la demande, par des fils à part, et d'avance d'après la liste gardée des
//! réglages déjà vus par ce jeu (le pilote garde aussi son code compilé, si l'appareil le permet).
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use super::shader::*;

pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;
/// Octets d'un sommet.
pub const VSIZE: u64 = 40;

#[derive(Default)]
struct Work {
    /// Réglages demandés (None : pas encore prêts).
    map: HashMap<Key, Option<wgpu::RenderPipeline>>,
    queue: VecDeque<Key>,
    stop: bool,
    /// Programmes nouveaux depuis la dernière écriture.
    fresh: usize,
    seconds: f64,
    built: usize,
}

struct Shared {
    device: wgpu::Device,
    layout: wgpu::PipelineLayout,
    cache: Option<wgpu::PipelineCache>,
    dual: bool,
    w: Mutex<Work>,
    start: Condvar,
    done: Condvar,
}

pub struct Pipes {
    s: Arc<Shared>,
    cache_path: Option<PathBuf>,
    keys_path: Option<PathBuf>,
    pub waits: u64,
    pub ubers: u64,
    /// Dernier réglage annoncé (`hint`).
    last: Key,
}

/// Version des programmes : les réglages gardés d'une autre version sont oubliés.
fn version() -> u32 {
    let t = [include_str!("shader.rs"), include_str!("pipes.rs"), include_str!("../../wgsl_spec.rs")];
    t.iter().fold(1, |h, s| h * 31 ^ crate::jit::hash_fast(s.as_bytes())) as u32
}

pub fn blend_state(k: &Key) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    let f = k[2];
    let (op, src, dst, am) = (f >> F_OP_SHIFT & 7, f >> F_SRC_SHIFT & 7, f >> F_DST_SHIFT & 7, f >> F_ALPHA_SHIFT & 7);
    if op == 0 && am <= 1 {
        return None;
    }
    let one = C { src_factor: F::One, dst_factor: F::Zero, operation: Op::Add };
    let color = match op {
        0 => one,
        4 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Min },
        5 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Max },
        _ => C {
            src_factor: [F::One, F::Dst, F::OneMinusDst, F::DstAlpha, F::OneMinusDstAlpha][src.min(4) as usize],
            dst_factor: [F::Zero, F::Src1, F::SrcAlpha, F::Constant, F::DstAlpha, F::OneMinusDstAlpha, F::One][dst.min(6) as usize],
            operation: [Op::Add, Op::Add, Op::Subtract, Op::ReverseSubtract][op.min(3) as usize],
        },
    };
    let alpha = match am {
        2 => C { src_factor: F::OneMinusDstAlpha, dst_factor: F::Zero, operation: Op::Add },
        3 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Add },
        4 => C { src_factor: F::One, dst_factor: F::One, operation: Op::ReverseSubtract },
        _ => one,
    };
    Some(wgpu::BlendState { color, alpha })
}

pub fn write_mask(k: &Key) -> wgpu::ColorWrites {
    let m = k[2] >> F_MASK_SHIFT & 15;
    let mut w = wgpu::ColorWrites::empty();
    for (b, c) in [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA].into_iter().enumerate() {
        if m >> b & 1 != 0 {
            w |= c;
        }
    }
    w
}

pub fn compare(f: u32) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    [C::Never, C::Always, C::Equal, C::NotEqual, C::Less, C::LessEqual, C::Greater, C::GreaterEqual][(f & 7) as usize]
}

pub fn depth_state(k: &Key) -> wgpu::DepthStencilState {
    use wgpu::StencilOperation as S;
    let (f, g) = (k[2], k[3]);
    let op = |v: u32| [S::Keep, S::Zero, S::Replace, S::Invert, S::IncrementClamp, S::DecrementClamp, S::Keep, S::Keep][(v & 7) as usize];
    let stencil = if f & F_STENCIL != 0 {
        let face = wgpu::StencilFaceState { compare: compare(f >> F_SFUNC_SHIFT), fail_op: op(f >> F_SFAIL_SHIFT), depth_fail_op: op(f >> F_ZFAIL_SHIFT), pass_op: op(g) };
        wgpu::StencilState { front: face, back: face, read_mask: g >> 8 & 255, write_mask: g >> 16 & 255 }
    } else {
        Default::default()
    };
    wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(f & F_ZWRITE != 0), depth_compare: Some(compare(f >> F_ZFUNC_SHIFT)), stencil, bias: Default::default() }
}

fn build(s: &Shared, k: &Key) -> wgpu::RenderPipeline {
    let src = wgsl(k, s.dual);
    let module = s.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ge"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    use wgpu::VertexFormat as V;
    let at = [
        wgpu::VertexAttribute { format: V::Float32x3, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: V::Float32x3, offset: 12, shader_location: 1 },
        wgpu::VertexAttribute { format: V::Unorm8x4, offset: 24, shader_location: 2 },
        wgpu::VertexAttribute { format: V::Unorm8x4, offset: 28, shader_location: 3 },
        wgpu::VertexAttribute { format: V::Float32x2, offset: 32, shader_location: 4 },
    ];
    s.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ge"),
        layout: Some(&s.layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: VSIZE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })] },
        primitive: Default::default(),
        depth_stencil: Some(depth_state(k)),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: blend_state(k), write_mask: write_mask(k) })] }),
        multiview_mask: None,
        cache: s.cache.as_ref(),
    })
}

impl Pipes {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo, layout: wgpu::PipelineLayout, cache_ok: bool, dir: Option<&std::path::Path>, dual: bool) -> Pipes {
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("ge_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let cache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("ge"), data: data.as_deref(), fallback: true }) }
        });
        let s = Arc::new(Shared { device: device.clone(), layout, cache, dual, w: Default::default(), start: Condvar::new(), done: Condvar::new() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 4);
        for _ in 0..n {
            let s = s.clone();
            let _ = std::thread::Builder::new().name("programmes ge".into()).spawn(move || loop {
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
        let mut p = Pipes { s, cache_path, keys_path: dir.map(|d| d.join("programmes-ge.bin")), waits: 0, ubers: 0, last: [u32::MAX; 4] };
        p.load();
        p
    }

    fn tag(&self) -> u32 {
        version() ^ self.s.dual as u32
    }

    /// Liste des réglages : version et capacités, puis les réglages.
    fn load(&mut self) {
        let Some(b) = self.keys_path.as_ref().and_then(|p| std::fs::read(p).ok()) else { return };
        let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if v.is_empty() || v[0] != self.tag() {
            return;
        }
        let mut w = self.s.w.lock().unwrap();
        for c in v[1..].chunks_exact(4) {
            let k: Key = c.try_into().unwrap();
            w.map.insert(k, None);
            w.queue.push_back(k);
        }
        drop(w);
        self.s.start.notify_all();
    }

    /// Réglages et code compilé gardés, s'il y en a de nouveaux ; `background` : par un fil à part (en cours de partie).
    pub fn save(&self, background: bool) {
        {
            let mut w = self.s.w.lock().unwrap();
            if std::mem::take(&mut w.fresh) == 0 {
                return;
            }
        }
        let (s, cp, kp, tag) = (self.s.clone(), self.cache_path.clone(), self.keys_path.clone(), self.tag());
        let job = move || {
            let keys = {
                let w = s.w.lock().unwrap();
                let mut v = vec![tag];
                let mut ks: Vec<&Key> = w.map.keys().collect();
                // Programmes généraux d'abord : ils servent en attendant les autres.
                ks.sort_by_key(|k| (k[0] & UBER == 0, **k));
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
            let _ = std::thread::Builder::new().name("programmes ge (écriture)".into()).spawn(job);
        } else {
            job();
        }
    }

    /// Réglage dont un tracé de la passe en cours aura besoin : préparé dès maintenant.
    pub fn hint(&mut self, k: &Key) {
        if self.last == *k {
            return;
        }
        self.last = *k;
        let mut w = self.s.w.lock().unwrap();
        if !w.map.contains_key(k) {
            w.map.insert(*k, None);
            w.fresh += 1;
            w.queue.push_front(*k);
            self.s.start.notify_one();
        }
    }

    /// Programme du réglage `k`, ou le programme général tant qu'il n'est pas prêt (rend vrai alors) ; attend si aucun
    /// des deux ne l'est. `mode` : 0 ordinaire, 1 toujours celui du réglage, 2 toujours le général.
    pub fn get(&mut self, k: &Key, mode: u8) -> (wgpu::RenderPipeline, bool) {
        let mut w = self.s.w.lock().unwrap();
        let u = uber_of(k);
        let ask = |w: &mut Work, k: &Key, first: bool| {
            if !w.map.contains_key(k) {
                w.map.insert(*k, None);
                w.fresh += 1;
                if first {
                    w.queue.push_front(*k);
                } else {
                    w.queue.push_back(*k);
                }
                self.s.start.notify_one();
            }
        };
        if mode != 2 {
            if let Some(Some(p)) = w.map.get(k) {
                return (p.clone(), false);
            }
            ask(&mut w, k, true);
        }
        if mode != 1 {
            ask(&mut w, &u, mode == 2);
        }
        // Demande pas encore commencée : en tête.
        if mode != 2 {
            if let Some(i) = w.queue.iter().position(|q| q == k) {
                let q = w.queue.remove(i).unwrap();
                w.queue.push_front(q);
            }
        }
        let mut waited = false;
        loop {
            if mode != 2 {
                if let Some(Some(p)) = w.map.get(k) {
                    return (p.clone(), false);
                }
            }
            if mode != 1 {
                if let Some(Some(p)) = w.map.get(&u) {
                    self.ubers += 1;
                    return (p.clone(), true);
                }
            }
            if !waited {
                waited = true;
                self.waits += 1;
            }
            w = self.s.done.wait(w).unwrap();
        }
    }

    /// Attend la fin des compilations demandées.
    pub fn wait_all(&self) -> usize {
        let mut w = self.s.w.lock().unwrap();
        while w.map.values().any(|p| p.is_none()) {
            w = self.s.done.wait(w).unwrap();
        }
        w.map.len()
    }

    pub fn stats(&self) -> String {
        let w = self.s.w.lock().unwrap();
        format!("{} programmes ({} compilés, {:.2} s), {} attentes, {} emplois du général", w.map.len(), w.built, w.seconds, self.waits, self.ubers)
    }
}

impl Drop for Pipes {
    fn drop(&mut self) {
        self.s.w.lock().unwrap().stop = true;
        self.s.start.notify_all();
    }
}
