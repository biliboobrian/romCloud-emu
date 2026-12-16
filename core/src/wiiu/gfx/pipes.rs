//! Programmes de dessin : un par nuanceur de pixels, par emploi (`Link`) et par réglage des cibles. Traduits en WGSL
//! et compilés par des fils à part ; le dessin attend celui dont il a besoin (le pilote garde son code compilé, si
//! l'appareil le permet, et la liste des programmes déjà vus par ce jeu est refaite d'avance au lancement suivant).
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use super::super::latte::wgsl::{self, Layout, Link, IN_FLAT};
use super::super::latte::Shader;

/// Réglage complet d'un programme.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// Microcode (0 : pas de nuanceur de pixels).
    pub ps: u64,
    pub link: Link,
    /// Par cible : format, mélange (`blend_bits`), masque d'écriture.
    pub colors: Vec<(wgpu::TextureFormat, u32, u8)>,
    /// Profondeur : format, tests (`depth_bits`), masques du gabarit (lecture, écriture << 8).
    pub depth: Option<(wgpu::TextureFormat, u32, u32)>,
}

/// Mélange : actif, source, destination, opération (couleur puis alpha).
pub fn blend_bits(b: &super::super::raster::Blend) -> u32 {
    if !b.on {
        return 0;
    }
    1 | (b.src & 31) << 1 | (b.dst & 31) << 6 | (b.op & 7) << 11 | (b.asrc & 31) << 14 | (b.adst & 31) << 19 | (b.aop & 7) << 24
}
/// Facteur de la puce → wgpu ; None : absent ici (deuxième sortie).
fn factor(f: u32, alpha: bool) -> Option<wgpu::BlendFactor> {
    use wgpu::BlendFactor as F;
    Some(match f {
        0 => F::Zero,
        2 => F::Src,
        3 => F::OneMinusSrc,
        4 => F::SrcAlpha,
        5 => F::OneMinusSrcAlpha,
        6 => F::DstAlpha,
        7 => F::OneMinusDstAlpha,
        8 => F::Dst,
        9 => F::OneMinusDst,
        10 if alpha => F::One,
        10 => F::SrcAlphaSaturated,
        13 => F::Constant,
        14 => F::OneMinusConstant,
        15..=18 => return None,
        // Alpha de la constante : n'existe à part que pour l'alpha, où il vaut la constante.
        19 if alpha => F::Constant,
        20 if alpha => F::OneMinusConstant,
        19 | 20 => return None,
        _ => F::One,
    })
}
pub fn blend_state(bits: u32) -> Result<Option<wgpu::BlendState>, String> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op};
    if bits & 1 == 0 {
        return Ok(None);
    }
    let comp = |s: u32, d: u32, op: u32, alpha: bool| -> Result<C, String> {
        Ok(match op {
            2 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Min },
            3 => C { src_factor: F::One, dst_factor: F::One, operation: Op::Max },
            _ => C { src_factor: factor(s, alpha).ok_or("facteur de mélange absent")?, dst_factor: factor(d, alpha).ok_or("facteur de mélange absent")?, operation: [Op::Add, Op::Subtract, Op::Add, Op::Add, Op::ReverseSubtract][op.min(4) as usize] },
        })
    };
    Ok(Some(wgpu::BlendState { color: comp(bits >> 1 & 31, bits >> 6 & 31, bits >> 11 & 7, false)?, alpha: comp(bits >> 14 & 31, bits >> 19 & 31, bits >> 24 & 7, true)? }))
}

/// Tests : comparaison de profondeur (0-2), écriture (3), gabarit (4), face avant (5-16), arrière (17-28) :
/// fonction, échec, réussite, échec de profondeur, sur trois bits chacun.
pub fn depth_bits(st: &super::super::raster::State) -> u32 {
    let z = if st.z_test { st.z_func & 7 } else { 7 };
    let mut b = z | ((st.z_test && st.z_write) as u32) << 3;
    if let Some(s) = &st.stencil {
        b |= 1 << 4;
        for (i, f) in s.iter().enumerate() {
            b |= ((f.func & 7) | (f.fail & 7) << 3 | (f.zpass & 7) << 6 | (f.zfail & 7) << 9) << (5 + 12 * i);
        }
    }
    b
}
pub fn compare(f: u32) -> wgpu::CompareFunction {
    use wgpu::CompareFunction as C;
    [C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual, C::GreaterEqual, C::Always][(f & 7) as usize]
}
fn depth_state(format: wgpu::TextureFormat, bits: u32, masks: u32) -> wgpu::DepthStencilState {
    use wgpu::StencilOperation as S;
    let op = |v: u32| [S::Keep, S::Zero, S::Replace, S::IncrementClamp, S::DecrementClamp, S::Invert, S::IncrementWrap, S::DecrementWrap][(v & 7) as usize];
    let face = |b: u32| wgpu::StencilFaceState { compare: compare(b), fail_op: op(b >> 3), pass_op: op(b >> 6), depth_fail_op: op(b >> 9) };
    let stencil = if bits >> 4 & 1 != 0 { wgpu::StencilState { front: face(bits >> 5), back: face(bits >> 17), read_mask: masks & 255, write_mask: masks >> 8 & 255 } } else { Default::default() };
    wgpu::DepthStencilState { format, depth_write_enabled: Some(bits >> 3 & 1 != 0), depth_compare: Some(compare(bits)), stencil, bias: Default::default() }
}

enum Slot {
    Pending,
    Ready(wgpu::RenderPipeline),
    Failed(String),
}
type Job = (Key, Option<Arc<Shader>>, Arc<Layout>);

#[derive(Default)]
struct Work {
    map: HashMap<Key, Slot>,
    queue: VecDeque<Job>,
    modules: HashMap<(u64, Link), wgpu::ShaderModule>,
    /// Programmes figés demandés, par programme général (`spec` vide).
    frozen: HashMap<Key, u32>,
    stop: bool,
    fresh: usize,
    seconds: f64,
    built: usize,
}

struct Shared {
    device: wgpu::Device,
    /// Dispositions selon le nombre de textures.
    layouts: Vec<wgpu::PipelineLayout>,
    cache: Option<wgpu::PipelineCache>,
    fault: u32,
    w: Mutex<Work>,
    start: Condvar,
    done: Condvar,
}

pub struct Pipes {
    s: Arc<Shared>,
    cache_path: Option<PathBuf>,
    /// Réglages des textures figés dans les programmes (`WIIU_GPU_SPEC=0` : non).
    pub freeze: bool,
    pub waits: u64,
    pub wait_time: f64,
}

fn build(s: &Shared, k: &Key, p: Option<&Shader>, lay: &Layout) -> Result<wgpu::RenderPipeline, String> {
    let scope = s.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let cached = s.w.lock().unwrap().modules.get(&(k.ps, k.link.clone())).cloned();
    let module = match cached {
        Some(m) => m,
        None => {
            let mut src = wgsl::module(p.map(|s| &s.program), lay, &k.link)?;
            if s.fault == 1 {
                // Faute volontaire (essais) : rouge et bleu échangés en sortie.
                if let Some(i) = src.rfind("return o;") {
                    src.insert_str(i, "o.c0 = o.c0.bgra;\n");
                }
            }
            if std::env::var_os("WIIU_GPU_WGSL").is_some() {
                eprintln!("--- nuanceur {:016x}\n{src}", k.ps);
            }
            let m = s.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gx2"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            s.w.lock().unwrap().modules.insert((k.ps, k.link.clone()), m.clone());
            m
        }
    };
    use wgpu::VertexFormat as V;
    let var = k.link.varyings();
    let mut at = vec![wgpu::VertexAttribute { format: V::Float32x4, offset: 0, shader_location: 0 }];
    for (n, (_, f)) in var.iter().enumerate() {
        at.push(wgpu::VertexAttribute { format: if f & IN_FLAT != 0 { V::Uint32x4 } else { V::Float32x4 }, offset: 16 * (n as u64 + 1), shader_location: n as u32 + 1 });
    }
    if k.link.zmode == 1 {
        at.push(wgpu::VertexAttribute { format: V::Float32x4, offset: 16 * (var.len() as u64 + 1), shader_location: var.len() as u32 + 1 });
    }
    let mut targets = Vec::new();
    for (format, blend, mask) in &k.colors {
        targets.push(Some(wgpu::ColorTargetState { format: *format, blend: blend_state(*blend)?, write_mask: wgpu::ColorWrites::from_bits_truncate(*mask as u32) }));
    }
    let p = s.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("gx2"),
        layout: Some(&s.layouts[lay.texs.len().min(16)]),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 4 * k.link.vertex_words() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })] },
        // Les triangles arrivent orientés : face avant dans le sens des aiguilles d'une montre à l'écran.
        primitive: wgpu::PrimitiveState { front_face: if s.fault == 2 { wgpu::FrontFace::Ccw } else { wgpu::FrontFace::Cw }, ..Default::default() },
        depth_stencil: k.depth.map(|(f, b, m)| depth_state(f, b, m)),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &targets }),
        multiview_mask: None,
        cache: s.cache.as_ref(),
    });
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(format!("programme refusé : {e}")),
        None => Ok(p),
    }
}

impl Pipes {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo, layouts: Vec<wgpu::PipelineLayout>, cache_ok: bool, dir: Option<&std::path::Path>, fault: u32) -> Pipes {
        let cache_path = match (cache_ok, dir, wgpu::util::pipeline_cache_key(info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("gx2_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let cache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("gx2"), data: data.as_deref(), fallback: true }) }
        });
        let s = Arc::new(Shared { device: device.clone(), layouts, cache, fault, w: Default::default(), start: Condvar::new(), done: Condvar::new() });
        let n = std::thread::available_parallelism().map_or(2, |n| n.get() / 3).clamp(1, 4);
        for _ in 0..n {
            let s = s.clone();
            let _ = std::thread::Builder::new().name("programmes gx2".into()).spawn(move || loop {
                let (k, p, lay) = {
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
                let r = build(&s, &k, p.as_deref(), &lay);
                let mut w = s.w.lock().unwrap();
                w.map.insert(k, match r {
                    Ok(p) => Slot::Ready(p),
                    Err(e) => Slot::Failed(e),
                });
                w.seconds += t.elapsed().as_secs_f64();
                w.built += 1;
                s.done.notify_all();
            });
        }
        Pipes { s, cache_path, freeze: !std::env::var("WIIU_GPU_SPEC").is_ok_and(|v| v == "0"), waits: 0, wait_time: 0.0 }
    }

    fn ask_locked(s: &Shared, w: &mut Work, k: &Key, p: Option<Arc<Shader>>, lay: &Arc<Layout>, first: bool) {
        if w.map.contains_key(k) {
            return;
        }
        w.map.insert(k.clone(), Slot::Pending);
        w.fresh += 1;
        let job = (k.clone(), p, lay.clone());
        if first {
            w.queue.push_front(job);
        } else {
            w.queue.push_back(job);
        }
        s.start.notify_one();
    }

    /// Programme d'un réglage, et s'il est définitif. Le programme figé n'est attendu que si le programme général manque
    /// aussi : celui-ci, compilé dès le deuxième réglage d'un même nuanceur, sert entre-temps (mêmes pixels).
    pub fn best(&mut self, k: &Key, sh: Option<&Arc<Shader>>, lay: &Arc<Layout>) -> Result<(wgpu::RenderPipeline, bool), String> {
        if k.link.spec.is_empty() {
            return self.get(k, sh, lay).map(|p| (p, true));
        }
        let mut any = k.clone();
        any.link.spec.clear();
        {
            let mut g = self.s.w.lock().unwrap();
            let w = &mut *g;
            match w.map.get(k) {
                Some(Slot::Ready(p)) => return Ok((p.clone(), true)),
                Some(Slot::Failed(_)) => {
                    drop(g);
                    return self.get(&any, sh, lay).map(|p| (p, true));
                }
                Some(Slot::Pending) => {}
                None => {
                    Self::ask_locked(&self.s, w, k, sh.cloned(), lay, true);
                    let n = w.frozen.entry(any.clone()).or_insert(0);
                    *n += 1;
                    if *n == 2 {
                        Self::ask_locked(&self.s, w, &any, sh.cloned(), lay, false);
                    }
                }
            }
            if let Some(Slot::Ready(p)) = w.map.get(&any) {
                return Ok((p.clone(), false));
            }
        }
        match self.get(k, sh, lay) {
            Ok(p) => Ok((p, true)),
            Err(_) => self.get(&any, sh, lay).map(|p| (p, true)),
        }
    }

    /// Programme du réglage ; attend sa compilation. Err : refusé (le dessin logiciel prend le relais).
    fn get(&mut self, k: &Key, sh: Option<&Arc<Shader>>, lay: &Arc<Layout>) -> Result<wgpu::RenderPipeline, String> {
        let mut w = self.s.w.lock().unwrap();
        match w.map.get(k) {
            Some(Slot::Ready(p)) => return Ok(p.clone()),
            Some(Slot::Failed(e)) => return Err(e.clone()),
            Some(Slot::Pending) => {
                // Demandé d'avance et pas encore commencé : en tête.
                if let Some(i) = w.queue.iter().position(|q| q.0 == *k) {
                    let q = w.queue.remove(i).unwrap();
                    w.queue.push_front(q);
                }
            }
            None => Self::ask_locked(&self.s, &mut w, k, sh.cloned(), lay, true),
        }
        self.waits += 1;
        let t = std::time::Instant::now();
        loop {
            match w.map.get(k) {
                Some(Slot::Ready(p)) => {
                    self.wait_time += t.elapsed().as_secs_f64();
                    return Ok(p.clone());
                }
                Some(Slot::Failed(e)) => return Err(e.clone()),
                _ => w = self.s.done.wait(w).unwrap(),
            }
        }
    }

    /// Code compilé du pilote gardé, s'il y a du nouveau.
    pub fn save(&self) {
        {
            let mut w = self.s.w.lock().unwrap();
            if std::mem::take(&mut w.fresh) == 0 {
                return;
            }
        }
        if let (Some(p), Some(d)) = (&self.cache_path, self.s.cache.as_ref().and_then(|c| c.get_data())) {
            let t = p.with_extension("tmp");
            if std::fs::write(&t, d).is_ok() {
                let _ = std::fs::rename(&t, p);
            }
        }
    }

    pub fn stats(&self) -> String {
        let w = self.s.w.lock().unwrap();
        let failed: Vec<&String> = w.map.values().filter_map(|s| if let Slot::Failed(e) = s { Some(e) } else { None }).collect();
        let mut s = format!("{} programmes ({} compilés, {:.2} s), {} attentes ({:.2} s)", w.map.len(), w.built, w.seconds, self.waits, self.wait_time);
        if let Some(e) = failed.first() {
            s += &format!(", {} refusés ({})", failed.len(), e.chars().take(300).collect::<String>());
        }
        s
    }
}

impl Drop for Pipes {
    fn drop(&mut self) {
        self.s.w.lock().unwrap().stop = true;
        self.s.start.notify_all();
    }
}
