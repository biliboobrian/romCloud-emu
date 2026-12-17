//! Programmes de dessin compilés : à la demande, par des fils à part, et d'avance d'après la liste gardée des réglages
//! déjà vus par ce jeu (le pilote garde aussi son code compilé, si l'appareil le permet).
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use super::shader::*;

pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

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
    clamp: bool,
    w: Mutex<Work>,
    start: Condvar,
    done: Condvar,
}

pub struct Pipes {
    s: Arc<Shared>,
    cache_path: Option<PathBuf>,
    keys_path: Option<PathBuf>,
    /// Boîte englobante lue par le jeu lors d'une partie précédente.
    pub bbox_seen: bool,
    pub waits: u64,
    pub ubers: u64,
}

/// Version des programmes : les réglages gardés d'une autre version sont oubliés.
fn version() -> u32 {
    let t = [include_str!("shader.rs"), include_str!("lib.wgsl"), include_str!("uber.wgsl"), include_str!("pipes.rs"), include_str!("state.rs")];
    t.iter().fold(1, |h, s| h * 31 ^ crate::jit::hash_fast(s.as_bytes())) as u32
}

fn blend_state(k: &Key) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    let w = k[G_OUT];
    if w & O_BLEND == 0 || w & O_DST != 0 {
        return None;
    }
    let one = C { src_factor: F::One, dst_factor: F::Zero, operation: Op::Add };
    let fixed = w & 7 != 1 || w & O_CONSTA != 0;
    let dual = w & O_DUAL != 0;
    if w & O_SUB != 0 {
        let c = C { src_factor: F::One, dst_factor: F::One, operation: Op::ReverseSubtract };
        return Some(wgpu::BlendState { color: c, alpha: if fixed { one } else { c } });
    }
    let noalpha = w & 7 != 1;
    let f = |x: u32, src: bool, alpha: bool| match (x, src, alpha) {
        (0, ..) => F::Zero,
        (1, ..) => F::One,
        (2, true, false) => F::Dst,
        (3, true, false) => F::OneMinusDst,
        (2, false, false) => F::Src,
        (3, false, false) => F::OneMinusSrc,
        (2, true, true) => F::DstAlpha,
        (3, true, true) => F::OneMinusDstAlpha,
        (2, false, true) => F::SrcAlpha,
        (3, false, true) => F::OneMinusSrcAlpha,
        (4, ..) => if dual { F::Src1Alpha } else { F::SrcAlpha },
        (5, ..) => if dual { F::OneMinusSrc1Alpha } else { F::OneMinusSrcAlpha },
        (6, ..) => if noalpha { F::One } else { F::DstAlpha },
        _ => if noalpha { F::Zero } else { F::OneMinusDstAlpha },
    };
    let (s, d) = (w >> 11 & 7, w >> 14 & 7);
    let c = |alpha: bool| C { src_factor: f(s, true, alpha), dst_factor: f(d, false, alpha), operation: Op::Add };
    Some(wgpu::BlendState { color: c(false), alpha: if fixed { one } else { c(true) } })
}

fn depth_state(k: &Key) -> wgpu::DepthStencilState {
    use wgpu::CompareFunction as C;
    let d = k[G_DEPTH];
    let f = if d & D_ON == 0 { C::Always } else { [C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual, C::GreaterEqual, C::Always][(d >> 1 & 7) as usize] };
    wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(d & D_WRITE != 0), depth_compare: Some(f), stencil: Default::default(), bias: Default::default() }
}

fn build(s: &Shared, k: &Key) -> wgpu::RenderPipeline {
    let src = wgsl(k);
    let module = crate::gpu_cache::module(&s.device, wgpu::ShaderModuleDescriptor { label: Some("gx"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let mut at = vec![wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }];
    let mut off = 12;
    for c in 0..nchan(k) as u32 {
        at.push(wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: off, shader_location: 1 + c });
        off += 4;
    }
    for g in 0..ngen(k) as u32 {
        at.push(wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: off, shader_location: 3 + g });
        off += 12;
    }
    let w = k[G_OUT];
    let mut mask = wgpu::ColorWrites::empty();
    if w & O_DST != 0 {
        mask = wgpu::ColorWrites::ALL;
    } else {
        if w & O_WC != 0 {
            mask |= wgpu::ColorWrites::COLOR;
        }
        if w & O_WA != 0 {
            mask |= wgpu::ColorWrites::ALPHA;
        }
    }
    s.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gx"),
        layout: Some(&s.layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: off, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })] },
        primitive: wgpu::PrimitiveState { unclipped_depth: s.clamp, ..Default::default() },
        depth_stencil: Some(depth_state(k)),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: blend_state(k), write_mask: mask })] }),
        multiview_mask: None,
        cache: s.cache.as_ref(),
    })
}

impl Pipes {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo, layout: wgpu::PipelineLayout, cache_ok: bool, dir: Option<&std::path::Path>, clamp: bool, caps_tag: u32) -> Pipes {
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("gx_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let cache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("gx"), data: data.as_deref(), fallback: true }) }
        });
        let s = Arc::new(Shared { device: device.clone(), layout, cache, clamp, w: Default::default(), start: Condvar::new(), done: Condvar::new() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 3).clamp(1, 4);
        for _ in 0..n {
            let s = s.clone();
            let _ = std::thread::Builder::new().name("programmes gx".into()).spawn(move || loop {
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
        let mut p = Pipes { s, cache_path, keys_path: dir.map(|d| d.join("programmes-gx.bin")), bbox_seen: false, waits: 0, ubers: 0 };
        p.load(caps_tag);
        p
    }

    /// Liste des réglages : version, capacités, boîte englobante, puis les réglages.
    fn load(&mut self, tag: u32) {
        let Some(b) = self.keys_path.as_ref().and_then(|p| std::fs::read(p).ok()) else { return };
        let v: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if v.len() < 3 || v[0] != version() ^ tag {
            return;
        }
        self.bbox_seen = v[1] & 1 != 0;
        let mut w = self.s.w.lock().unwrap();
        for c in v[2..].chunks_exact(KW) {
            let k: Key = c.try_into().unwrap();
            w.map.insert(k, None);
            w.queue.push_back(k);
        }
        drop(w);
        self.s.start.notify_all();
    }

    /// Réglages et code compilé gardés, s'il y en a de nouveaux ; `background` : par un fil à part (en cours de partie).
    pub fn save(&self, tag: u32, bbox: bool, background: bool) {
        {
            let mut w = self.s.w.lock().unwrap();
            if std::mem::take(&mut w.fresh) == 0 && bbox == self.bbox_seen {
                return;
            }
        }
        let (s, cp, kp) = (self.s.clone(), self.cache_path.clone(), self.keys_path.clone());
        let job = move || {
            let keys = {
                let w = s.w.lock().unwrap();
                let mut v = vec![version() ^ tag, bbox as u32];
                let mut ks: Vec<&Key> = w.map.keys().collect();
                ks.sort_by_key(|k| (k[G_FLAGS], **k));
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
            let _ = std::thread::Builder::new().name("programmes gx (écriture)".into()).spawn(job);
        } else {
            job();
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

    /// Le programme du réglage est-il prêt ?
    pub fn ready(&self, k: &Key) -> bool {
        matches!(self.s.w.lock().unwrap().map.get(k), Some(Some(_)))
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
        format!("{} programmes de dessin ({} compilés, {:.2} s de compilation), {} attentes, {} emplois du programme général", w.map.len(), w.built, w.seconds, self.waits, self.ubers)
    }
}

impl Drop for Pipes {
    fn drop(&mut self) {
        self.s.w.lock().unwrap().stop = true;
        self.s.start.notify_all();
    }
}
