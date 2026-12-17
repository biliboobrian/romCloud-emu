//! PowerVR2 dessiné par le processeur graphique (wgpu : Vulkan, Direct3D 12 sous Windows).
//!
//! Un fil à part reçoit les scènes (`render::Scene`), les prépare (`prep`) et les envoie ; l'émulation
//! continue. Une image par dessin, gardée dans un tampon (0xAARRGGBB, finesse k) : elle n'est ramenée en
//! mémoire vidéo que si la console ou une texture la lit (voir `pvr`).
//!
//! Transparents triés par pixel : listes chaînées dans un tampon (numéro de tête par pixel), remplies dans la
//! passe des opaques, puis triées et mélangées par un nuanceur de calcul. Choisi plutôt que l'épluchage par
//! couches : une seule passe de rendu (pas de va-et-vient entre la mémoire et celle des tuiles d'un Adreno),
//! aucune couche perdue, tous les mélanges, la seconde image et les volumes. Il faut des écritures et des
//! opérations atomiques dans le nuanceur de pixels (présentes depuis les Adreno 5xx) ; sans elles, le
//! dessinateur logiciel sert. Le tampon est borné : la scène est coupée en bandes d'après le nombre de
//! fragments que ses triangles peuvent donner, jamais tronquée, sauf une tuile qui déborderait seule.
pub mod fb;
mod prep;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use self::prep::{Bind, Opts, Pipe, Prep, VW};
use super::render::Scene;
use super::tex::Tex;
use crate::gpu_view::GpuView;

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const NONE: u32 = u32::MAX;
/// Scènes envoyées et pas encore finies, au plus.
const IN_FLIGHT: usize = 3;

/// Image à montrer : où la prendre et comment.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Show {
    /// Par champ : image, première ligne | colonne << 16, pas entre deux lignes.
    pub field: [(u64, u32, u32); 2],
    pub inter: bool,
    pub lines: u32,
    pub width: u32,
    pub depth: u32,
    pub concat: u32,
    /// FB_W_CTRL et SCALER_CTL du dessin.
    pub ctrl: u32,
    pub scaler: u32,
}

/// Texture prise dans une image : ce qu'il en faut.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Take {
    pub ctrl: u32,
    /// Pixels valables de l'image.
    pub w: u32,
    pub h: u32,
}

enum Cmd {
    Scene(Arc<Scene>, u64, Take),
    Free(u64),
    Show(Show, Option<u64>, Option<SyncSender<(Vec<u32>, u32, u32)>>),
    /// Image faite par le processeur (640 × 480).
    Upload(Vec<u32>, u64),
    Read(u64, SyncSender<Vec<u32>>),
    Scale(u32),
    Save,
    Sync(SyncSender<String>),
}

/// Poignée du dessinateur : tout passe par son fil.
pub struct Gpu {
    tx: Option<SyncSender<Cmd>>,
    thread: Option<std::thread::JoinHandle<()>>,
    view: Arc<Mutex<Option<Arc<GpuView>>>>,
    parts: (wgpu::Instance, wgpu::Adapter, wgpu::Device, wgpu::Queue),
    fixed: crate::gpu_cache::Shared,
    pub name: String,
    next: u64,
    pub k: u32,
    max_dim: u32,
}

/// Choix des essais ; le reste du temps, ceux de l'environnement (aucun).
#[derive(Clone, Default, Debug)]
pub struct Choices {
    /// « vulkan », « dx12 », « 0 » (aucun) ou rien.
    pub backend: String,
    /// Capacités facultatives écartées : « stencil », « early ».
    pub without: String,
    /// Chemin long partout.
    pub slow: bool,
    /// Éléments de listes au plus.
    pub nodes: Option<u64>,
}

impl Choices {
    fn env() -> Choices {
        let v = |n: &str| std::env::var(n).unwrap_or_default();
        Choices { backend: v("DC_GPU"), without: v("DC_GPU_WITHOUT"), slow: !v("DC_GPU_SLOW").is_empty(), nodes: v("DC_GPU_NODES").parse().ok() }
    }
}

impl Gpu {
    /// Err (avec la raison) si aucun processeur graphique utilisable.
    pub fn new(dir: Option<&Path>) -> Result<Gpu, String> {
        Self::with(dir, Choices::env())
    }
    pub fn with(dir: Option<&Path>, choices: Choices) -> Result<Gpu, String> {
        let on = choices.backend.clone();
        if on == "0" {
            return Err("écarté (DC_GPU=0)".into());
        }
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match on.as_str() {
            "dx12" => wgpu::Backends::DX12,
            "vulkan" => wgpu::Backends::VULKAN,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        // Essais : contrôles de l'API (couche de validation si elle est installée).
        if std::env::var_os("DC_GPU_CHECK").is_some() {
            desc.flags = wgpu::InstanceFlags::debugging();
        }
        // Pilote Vulkan fourni (Turnip), comme la Nintendo 64.
        let instance = match std::env::var("RCE_VULKAN_DRIVER") {
            Ok(p) if !p.is_empty() => crate::vk_driver::instance(&p).unwrap_or_else(|_| wgpu::Instance::new(desc)),
            _ => wgpu::Instance::new(desc),
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).map_err(|e| format!("aucun processeur graphique : {e}"))?;
        let need = wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE | wgpu::DownlevelFlags::COMPUTE_SHADERS;
        if !adapter.get_downlevel_capabilities().flags.contains(need) {
            return Err("écriture depuis les nuanceurs de pixels absente".into());
        }
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < 6 || limits.max_storage_buffer_binding_size < 32 << 20 {
            return Err("tampons trop petits ou trop peu nombreux".into());
        }
        // Facultatif : sans l'un ou l'autre, un autre chemin donne la même image.
        let mut want = wgpu::Features::PIPELINE_CACHE;
        for (n, f) in [("stencil", wgpu::Features::DEPTH32FLOAT_STENCIL8), ("early", wgpu::Features::SHADER_EARLY_DEPTH_TEST)] {
            if !choices.without.contains(n) {
                want |= f;
            }
        }
        if std::env::var_os("DC_GPU_TIME").is_some() {
            want |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let want = want & adapter.features();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("dreamcast"), required_limits: limits.clone(), required_features: want, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.set_device_lost_callback(|r, m| eprintln!("Dreamcast : processeur graphique perdu ({r:?} : {m})"));
        let info = adapter.get_info();
        let name = format!("{} ({:?}){}{}", info.name, info.backend, if want.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) { "" } else { ", sans stencil" }, if want.contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST) { "" } else { ", sans test anticipé" });
        let cache_path = match (want.contains(wgpu::Features::PIPELINE_CACHE), dir, wgpu::util::pipeline_cache_key(&info)) {
            (true, Some(d), Some(key)) => Some(d.join(format!("dc_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32))),
            _ => None,
        };
        let fixed = crate::gpu_cache::open(&device, &info, dir, "dc");
        let view = Arc::new(Mutex::new(None));
        // Peu de commandes en avance : le fil de l'émulation attend si le dessin ne suit pas.
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        let (d, q, v) = (device.clone(), queue.clone(), view.clone());
        let max_dim = limits.max_texture_dimension_2d;
        let thread = std::thread::Builder::new()
            .name("dessin dreamcast".into())
            .spawn(move || {
                crate::pool::worker_thread();
                Worker::new(d, q, limits, want, cache_path, v, choices).run(rx)
            })
            .map_err(|e| e.to_string())?;
        Ok(Gpu { tx: Some(tx), thread: Some(thread), view, parts: (instance, adapter, device, queue), fixed, name, next: 1, k: 1, max_dim })
    }
    fn send(&self, c: Cmd) {
        let _ = self.tx.as_ref().unwrap().send(c);
    }
    /// Lance le dessin d'une scène ; rend le numéro de son image.
    pub fn render(&mut self, s: Arc<Scene>, t: Take) -> u64 {
        let id = self.next;
        self.next += 1;
        self.send(Cmd::Scene(s, id, t));
        id
    }
    pub fn free(&self, id: u64) {
        self.send(Cmd::Free(id));
    }
    /// Image ramenée à la taille de la console (0xAARRGGBB) ; attend.
    pub fn read(&self, id: u64) -> Vec<u32> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.send(Cmd::Read(id, tx));
        rx.recv().unwrap_or_default()
    }
    pub fn set_scale(&mut self, k: u32) {
        self.k = k.clamp(1, 8).min(self.max_dim / 640);
        self.send(Cmd::Scale(self.k));
    }
    pub fn view(&self) -> Arc<GpuView> {
        let mut v = self.view.lock().unwrap();
        v.get_or_insert_with(|| {
            let (i, a, d, q) = self.parts.clone();
            Arc::new(GpuView::new(i, a, d, q, self.fixed.clone()))
        })
        .clone()
    }
    /// Image montrée par l'affichage (sans attendre).
    pub fn show(&self, s: Show) {
        let seq = self.view().request();
        self.send(Cmd::Show(s, Some(seq), None));
    }
    pub fn show_pixels(&self, px: &[u32]) {
        let seq = self.view().request();
        self.send(Cmd::Upload(px.to_vec(), seq));
    }
    /// Image relue (sans affichage) ; attend.
    pub fn grab(&self, s: Show) -> Option<(Vec<u32>, u32, u32)> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.send(Cmd::Show(s, None, Some(tx)));
        rx.recv().ok()
    }
    /// Travail en cours fini ; rend les statistiques.
    pub fn sync(&self) -> String {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.send(Cmd::Sync(tx));
        rx.recv().unwrap_or_default()
    }
    pub fn save_cache(&self) {
        self.send(Cmd::Save);
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Image d'un dessin.
struct Image {
    buf: wgpu::Buffer,
    cap: u64,
    w: u32,
    h: u32,
    k: u32,
    take: Take,
    /// Texture faite de cette image : (ligne, colonne, largeur, hauteur) et vue.
    tex: Option<((u32, u32, u32, u32), wgpu::TextureView)>,
}

struct Held {
    tex: Arc<Tex>,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    key: (u32, u32, u32),
    used: u64,
}

/// Cibles d'une taille.
struct Target {
    w: u32,
    h: u32,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    depth_only: wgpu::TextureView,
    heads: wgpu::Buffer,
    aux: Option<wgpu::Buffer>,
    used: u64,
}

#[derive(Default)]
struct Stats {
    scenes: u64,
    draws: u64,
    passes: u64,
    bands: u64,
    slow: u64,
    vols: u64,
    lists: u64,
    uploads: u64,
    reads: u64,
    prep: f64,
    encode: f64,
    wait: f64,
    start: f64,
    max_nodes: u64,
    over: u64,
    gpu: [f64; 3],
}

struct Worker {
    device: wgpu::Device,
    queue: wgpu::Queue,
    view: Arc<Mutex<Option<Arc<GpuView>>>>,
    stencil: bool,
    slow: bool,
    depth_format: wgpu::TextureFormat,
    frame_bgl: wgpu::BindGroupLayout,
    tex_bgl: wgpu::BindGroupLayout,
    res_bgl: wgpu::BindGroupLayout,
    util_bgl: wgpu::BindGroupLayout,
    dst_bgl: wgpu::BindGroupLayout,
    pipes: HashMap<Pipe, wgpu::RenderPipeline>,
    resolve: wgpu::ComputePipeline,
    present: wgpu::ComputePipeline,
    totex: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    pcache: Option<wgpu::PipelineCache>,
    cache_path: Option<PathBuf>,
    samplers: Vec<wgpu::Sampler>,
    dummy_tex: wgpu::TextureView,
    dummy_buf: wgpu::Buffer,
    frame: wgpu::Buffer,
    verts: (wgpu::Buffer, u64),
    info: (wgpu::Buffer, u64),
    rects: (wgpu::Buffer, u64),
    tiles: wgpu::Buffer,
    bases: (wgpu::Buffer, u64),
    nodes: (wgpu::Buffer, u64),
    cap: u64,
    targets: Vec<Target>,
    images: HashMap<u64, Image>,
    free: Vec<(wgpu::Buffer, u64)>,
    texs: HashMap<usize, Held>,
    tex_pool: Vec<((u32, u32, u32), wgpu::Texture, wgpu::TextureView)>,
    binds: HashMap<(usize, usize, [u8; 2]), wgpu::BindGroup>,
    prep: Prep,
    flight: VecDeque<wgpu::SubmissionIndex>,
    n: u64,
    k: u32,
    max_dim: u32,
    max_bind: u64,
    shown: Option<Show>,
    st: Stats,
    query: Option<(wgpu::QuerySet, wgpu::Buffer, wgpu::Buffer)>,
}

fn storage(binding: u32, vis: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn uniform(binding: u32, vis: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: dynamic.then(|| wgpu::BufferSize::new(32).unwrap()) },
        count: None,
    }
}
fn texture(binding: u32, vis: wgpu::ShaderStages, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None }
}
fn whole(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

/// Octets de l'uniforme d'une scène (voir `Frame` dans draw.wgsl).
const FRAME: u64 = 64 + 512 + 17 * 16 + 512;

impl Worker {
    fn new(device: wgpu::Device, queue: wgpu::Queue, limits: wgpu::Limits, feat: wgpu::Features, cache_path: Option<PathBuf>, view: Arc<Mutex<Option<Arc<GpuView>>>>, choices: Choices) -> Worker {
        let t0 = std::time::Instant::now();
        use wgpu::ShaderStages as S;
        let stencil = feat.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8);
        let depth_format = if stencil { wgpu::TextureFormat::Depth32FloatStencil8 } else { wgpu::TextureFormat::Depth32Float };
        let pcache = cache_path.as_ref().map(|p| {
            let data = std::fs::read(p).ok();
            // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; repli sur un cache
            // vide si elles ne conviennent pas.
            unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("dreamcast"), data: data.as_deref(), fallback: true }) }
        });
        let module = |label: &str, s: &str| crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(s.to_string().into()) });
        let early = feat.contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
        let draw_m = module("dessin", &include_str!("draw.wgsl").replace("/*TOT*/", if early { "@early_depth_test(force)" } else { "" }));
        let res_m = module("fin de passage", include_str!("resolve.wgsl"));
        let util_m = module("affichage", include_str!("util.wgsl"));
        let group = |e: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: e });
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let sampler = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: S::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let frame_bgl = group(&[uniform(0, S::VERTEX_FRAGMENT, false), storage(1, S::FRAGMENT, false), storage(2, S::FRAGMENT, false)]);
        let tex_bgl = group(&[texture(0, S::FRAGMENT, float), sampler(1), texture(2, S::FRAGMENT, float), sampler(3)]);
        let res_bgl = group(&[
            uniform(0, S::COMPUTE, true),
            storage(1, S::COMPUTE, false),
            storage(2, S::COMPUTE, false),
            storage(3, S::COMPUTE, true),
            storage(4, S::COMPUTE, false),
            storage(5, S::COMPUTE, false),
            storage(6, S::COMPUTE, true),
            texture(7, S::COMPUTE, wgpu::TextureSampleType::Float { filterable: false }),
            texture(8, S::COMPUTE, wgpu::TextureSampleType::Depth),
        ]);
        let cf = S::COMPUTE | S::FRAGMENT;
        let util_bgl = group(&[uniform(0, cf, false), storage(1, cf, true), storage(2, cf, true), storage(3, S::COMPUTE, false)]);
        let dst_bgl = group(&[wgpu::BindGroupLayoutEntry { binding: 0, visibility: S::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: COLOR, view_dimension: wgpu::TextureViewDimension::D2 }, count: None }]);
        let layout = |g: &[Option<&wgpu::BindGroupLayout>]| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: g, ..Default::default() });
        let draw_l = layout(&[Some(&frame_bgl), Some(&tex_bgl)]);
        let bare_l = layout(&[Some(&frame_bgl)]);
        let res_l = layout(&[Some(&res_bgl)]);
        let util_l = layout(&[Some(&util_bgl)]);
        let totex_l = layout(&[Some(&util_bgl), Some(&dst_bgl)]);
        let make = |p: Pipe| Self::pipeline(&device, &draw_m, &util_m, if p == Pipe::Back { &util_l } else if p.textured() { &draw_l } else { &bare_l }, depth_format, pcache.as_ref(), p);
        let compute = |l: &wgpu::PipelineLayout, m: &wgpu::ShaderModule, e: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(l), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: pcache.as_ref() });
        // Tous les programmes au chargement, par plusieurs fils : rien à compiler pendant le jeu.
        let list = Pipe::all(stencil);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = Mutex::new(HashMap::new());
        let (mut resolve, mut present, mut totex, mut down) = (None, None, None, None);
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(2, 6) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&p) = list.get(i) else { break };
                    let r = make(p);
                    done.lock().unwrap().insert(p, r);
                });
            }
            resolve = Some(compute(&res_l, &res_m, "main"));
            present = Some(compute(&util_l, &util_m, "present"));
            totex = Some(compute(&totex_l, &util_m, "totex"));
            down = Some(compute(&util_l, &util_m, "down"));
        });
        let pipes = done.into_inner().unwrap();
        let samplers = (0..32u32)
            .map(|k| {
                // Bits : filtre, pince v, pince u, miroir v, miroir u.
                let mode = |clamp: u32, flip: u32| if k >> clamp & 1 != 0 { wgpu::AddressMode::ClampToEdge } else if k >> flip & 1 != 0 { wgpu::AddressMode::MirrorRepeat } else { wgpu::AddressMode::Repeat };
                let f = if k & 1 != 0 { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
                device.create_sampler(&wgpu::SamplerDescriptor { label: None, address_mode_u: mode(2, 4), address_mode_v: mode(1, 3), mag_filter: f, min_filter: f, mipmap_filter: wgpu::MipmapFilterMode::Nearest, ..Default::default() })
            })
            .collect();
        let max_bind = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        // Listes : 256 Mo au plus, 128 sur un téléphone (moins si l'appareil ne permet pas de tampons si grands) .
        let cap = choices.nodes.unwrap_or((max_bind / 16).min(if cfg!(target_os = "android") { 8 << 20 } else { 16 << 20 }));
        let buffer = |size: u64, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        use wgpu::BufferUsages as B;
        let dummy_tex = device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let query = feat.contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
            let q = device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 4 });
            (q, buffer(256, B::QUERY_RESOLVE | B::COPY_SRC), device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256, usage: B::MAP_READ | B::COPY_DST, mapped_at_creation: false }))
        });
        let frame = buffer(FRAME, B::UNIFORM);
        let verts = (buffer(1 << 20, B::VERTEX), 1 << 20);
        let info = (buffer(1 << 16, B::STORAGE), 1 << 16);
        let rects = (buffer(1 << 14, B::UNIFORM), 1 << 14);
        let tiles = buffer(64 * 64 * 4 * 8, B::STORAGE);
        let bases = (buffer(1 << 14, B::COPY_SRC), 1 << 14);
        let n0 = cap.min(1 << 20).max(1024);
        let nodes = (buffer(n0 * 16, B::STORAGE), n0);
        let dummy_buf = buffer(16, B::STORAGE);
        let mut w = Worker {
            stencil,
            slow: choices.slow,
            depth_format,
            frame_bgl,
            tex_bgl,
            res_bgl,
            util_bgl,
            dst_bgl,
            pipes,
            resolve: resolve.unwrap(),
            present: present.unwrap(),
            totex: totex.unwrap(),
            down: down.unwrap(),
            pcache,
            cache_path,
            samplers,
            dummy_tex,
            dummy_buf,
            frame,
            verts,
            info,
            rects,
            tiles,
            bases,
            nodes,
            cap,
            targets: Vec::new(),
            images: HashMap::new(),
            free: Vec::new(),
            texs: HashMap::new(),
            tex_pool: Vec::new(),
            binds: HashMap::new(),
            prep: Prep::default(),
            flight: VecDeque::new(),
            n: 0,
            k: 1,
            max_dim: limits.max_texture_dimension_2d,
            max_bind,
            shown: None,
            st: Stats::default(),
            query,
            device,
            queue,
            view,
        };
        w.st.start = t0.elapsed().as_secs_f64();
        w.save();
        w
    }

    fn pipeline(device: &wgpu::Device, draw: &wgpu::ShaderModule, util: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, depth_format: wgpu::TextureFormat, cache: Option<&wgpu::PipelineCache>, p: Pipe) -> wgpu::RenderPipeline {
        use wgpu::{CompareFunction as C, StencilOperation as O, VertexFormat as F};
        let cmp = |m: u8| [C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual, C::GreaterEqual, C::Always][m as usize & 7];
        let keep = wgpu::StencilFaceState { compare: C::Always, fail_op: O::Keep, depth_fail_op: O::Keep, pass_op: O::Keep };
        // Programme de sommets, de pixels, comparaison, écriture de la profondeur, couleur écrite, stencil
        // (état, masques de lecture et d'écriture).
        let none = (keep, 0, 0);
        // Couleur à profondeur égale : 0x80 marque les pixels déjà colorés (à égalité, le premier « plus
        // grand » garde le pixel ; un « plus grand ou égal » le reprend).
        let equal = |mode: u8, k: u8| {
            let read = if k != 0 { 2 } else { 0 } | if mode == 4 { 0x80 } else { 0 };
            (wgpu::StencilFaceState { compare: if read == 0 { C::Always } else { C::Equal }, pass_op: if mode == 4 { O::Invert } else { O::Replace }, ..keep }, read, 0x80)
        };
        let (vs, fs, depth, zw, color, st) = match p {
            Pipe::Opaque(m, w) => ("vs", "fs", cmp(m), w, true, none),
            Pipe::Background => ("vs", "fs", C::Always, true, true, none),
            Pipe::Punch(w) => ("vs", "fs", C::GreaterEqual, w, true, none),
            Pipe::List(early) => ("vs_list", "fs_list", if early { C::GreaterEqual } else { C::Always }, false, false, none),
            Pipe::ListBackground => ("vs_list", "fs_list", C::Always, false, false, none),
            Pipe::Mark => ("vs_mark", "fs_mark", C::Greater, false, false, none),
            Pipe::MarkAll => ("vs_mark", "fs_mark", C::Always, false, false, none),
            Pipe::Depth(m) => ("vs_pos", "fs_none", cmp(m), true, false, none),
            Pipe::PunchDepth => ("vs", "fs_pt_depth", C::GreaterEqual, true, false, none),
            Pipe::VolXor => ("vs_pos", "fs_none", C::Greater, false, false, (wgpu::StencilFaceState { pass_op: O::Invert, ..keep }, 0xFF, 1)),
            // Inclusion : bit 0 (parité) reporté dans le bit 1. Exclusion : 3 devient 2, le reste 0.
            Pipe::VolClose(1) => ("vs_pos", "fs_none", C::Always, false, false, (wgpu::StencilFaceState { compare: C::NotEqual, pass_op: O::Replace, ..keep }, 1, 3)),
            Pipe::VolClose(_) => ("vs_pos", "fs_none", C::Always, false, false, (wgpu::StencilFaceState { compare: C::Equal, pass_op: O::DecrementClamp, fail_op: O::Zero, ..keep }, 3, 3)),
            Pipe::VolClear => ("vs_pos", "fs_none", C::Always, false, false, (wgpu::StencilFaceState { pass_op: O::Zero, ..keep }, 0xFF, 0xFF)),
            Pipe::Equal(m, k) => ("vs", "fs", C::Equal, false, true, equal(m, k)),
            Pipe::EqualBackground(k) => ("vs", "fs", C::Equal, false, true, equal(6, k)),
            Pipe::EqualPunch(k) => ("vs_list", "fs_pt_two", C::Equal, false, true, equal(6, k)),
            Pipe::Back => ("vs_full", "fs_back", C::Always, true, true, none),
        };
        let vol = matches!(p, Pipe::Equal(_, 2) | Pipe::EqualBackground(2) | Pipe::EqualPunch(2));
        let bg = matches!(p, Pipe::Background | Pipe::ListBackground | Pipe::EqualBackground(_));
        let consts = [("VOL", vol as u32 as f64), ("BG", bg as u32 as f64), ("PT", matches!(p, Pipe::Punch(_)) as u32 as f64)];
        let back = p == Pipe::Back;
        let opts = wgpu::PipelineCompilationOptions { constants: if back { &[] } else { &consts }, ..Default::default() };
        let a = |shader_location, offset, format| wgpu::VertexAttribute { shader_location, offset, format };
        let attrs = [a(0, 0, F::Float32x3), a(1, 12, F::Float32x2), a(2, 20, F::Unorm8x4), a(3, 24, F::Unorm8x4), a(4, 28, F::Float32x2), a(5, 36, F::Unorm8x4), a(6, 40, F::Unorm8x4), a(7, 44, F::Uint32x4), a(8, 60, F::Uint32x3)];
        let buffers = [Some(wgpu::VertexBufferLayout { array_stride: VW as u64 * 4, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })];
        let m = if back { util } else { draw };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dreamcast"),
            layout: Some(layout),
            vertex: wgpu::VertexState { module: m, entry_point: Some(vs), compilation_options: opts.clone(), buffers: if back { &[] } else { &buffers } },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: depth_format, depth_write_enabled: Some(zw), depth_compare: Some(depth), stencil: wgpu::StencilState { front: st.0, back: st.0, read_mask: st.1, write_mask: st.2 }, bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: m,
                entry_point: Some(fs),
                compilation_options: opts,
                targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: if color { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() } })],
            }),
            multiview_mask: None,
            cache,
        })
    }

    fn run(mut self, rx: Receiver<Cmd>) {
        while let Ok(c) = rx.recv() {
            match c {
                Cmd::Scene(s, id, t) => self.scene(&s, id, t),
                Cmd::Free(id) => {
                    if let Some(i) = self.images.remove(&id) {
                        if self.free.len() < 6 {
                            self.free.push((i.buf, i.cap));
                        }
                    }
                }
                Cmd::Show(s, seq, reply) => self.show(s, seq, reply),
                Cmd::Upload(px, seq) => {
                    self.shown = None;
                    let v = self.view.lock().unwrap().clone();
                    if let Some(v) = v {
                        v.upload(&px, 640, 480);
                        v.presented(seq);
                    }
                }
                Cmd::Read(id, reply) => {
                    let v = self.read(id);
                    let _ = reply.send(v);
                }
                Cmd::Scale(k) => self.k = k,
                Cmd::Save => self.save(),
                Cmd::Sync(reply) => {
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                    self.flight.clear();
                    let _ = reply.send(self.stats());
                }
            }
        }
        self.save();
    }

    fn stats(&self) -> String {
        let s = &self.st;
        format!(
            "GPU : {} programmes en {:.2} s, {} scènes ({} en chemin long, {} à volumes, {} à listes), {} dessins, {} passes, {} bandes de plus, {} textures, {} relectures, listes {} éléments au plus ({} débordements) ; préparation {:.2} s, envoi {:.2} s, attente {:.2} s{}",
            self.pipes.len() + 4,
            s.start,
            s.scenes,
            s.slow,
            s.vols,
            s.lists,
            s.draws,
            s.passes,
            s.bands,
            s.uploads,
            s.reads,
            s.max_nodes,
            s.over,
            s.prep,
            s.encode,
            s.wait,
            if self.query.is_some() { format!(" ; mesuré : dessin {:.2} s, listes {:.2} s, affichage {:.2} s", s.gpu[0], s.gpu[1], s.gpu[2]) } else { String::new() }
        )
    }

    /// Programmes compilés écrits sur disque, s'ils ont changé.
    fn save(&self) {
        if let (Some(c), Some(p)) = (&self.pcache, &self.cache_path) {
            if let Some(d) = c.get_data() {
                if std::fs::metadata(p).map_or(true, |m| m.len() != d.len() as u64) {
                    let tmp = p.with_extension("tmp");
                    if std::fs::write(&tmp, &d).is_ok() {
                        let _ = std::fs::rename(&tmp, p);
                    }
                }
            }
        }
    }

    fn submit(&mut self, enc: wgpu::CommandEncoder) {
        if let Some(i) = self.queue.submit([enc.finish()]) {
            self.flight.push_back(i);
        }
        if self.flight.len() > IN_FLIGHT {
            let t = std::time::Instant::now();
            let i = self.flight.pop_front();
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: i, timeout: None });
            self.st.wait += t.elapsed().as_secs_f64();
        }
    }

    fn grow(device: &wgpu::Device, b: &mut (wgpu::Buffer, u64), bytes: u64, usage: wgpu::BufferUsages) {
        if b.1 < bytes {
            let cap = bytes.next_power_of_two();
            *b = (device.create_buffer(&wgpu::BufferDescriptor { label: None, size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap);
        }
    }

    /// Texture d'une image dessinée (faite une fois par image).
    fn image_texture(&mut self, enc: &mut wgpu::CommandEncoder, t: &Tex, id: u64, at: (u32, u32)) -> Option<wgpu::TextureView> {
        let img = self.images.get(&id)?;
        let key = (at.0, at.1, t.w as u32, t.h as u32);
        if let Some((k, v)) = &img.tex {
            if *k == key {
                return Some(v.clone());
            }
        }
        let (w, h) = (t.w as u32 * img.k, t.h as u32 * img.k);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        let u = [t.w as u32, t.h as u32, img.w, img.k, img.take.w, img.take.h, img.take.ctrl, at.1 | at.0 << 16];
        let bg = self.util_group(&u, &img.buf, &self.dummy_buf, None);
        let dst = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.dst_bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }] });
        let mut p = enc.begin_compute_pass(&Default::default());
        p.set_pipeline(&self.totex);
        p.set_bind_group(0, &bg, &[]);
        p.set_bind_group(1, &dst, &[]);
        p.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        drop(p);
        self.images.get_mut(&id).unwrap().tex = Some((key, view.clone()));
        Some(view)
    }

    fn util_group(&self, u: &[u32], a: &wgpu::Buffer, b: &wgpu::Buffer, o: Option<&wgpu::Buffer>) -> wgpu::BindGroup {
        let mut w = [0u32; 16];
        w[..u.len()].copy_from_slice(u);
        let ub = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 64, usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: true });
        if let Ok(mut v) = ub.slice(..).get_mapped_range_mut() {
            v.copy_from_slice(bytemuck::cast_slice(&w));
        }
        ub.unmap();
        // Sans sortie : un petit tampon à part (le même ne peut être lu et écrit).
        let none;
        let o = match o {
            Some(o) => o,
            None => {
                none = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                &none
            }
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.util_bgl, entries: &[whole(0, &ub), whole(1, a), whole(2, b), whole(3, o)] })
    }

    /// Texture de la console envoyée au processeur graphique si elle n'y est pas.
    fn upload(&mut self, t: &Arc<Tex>) -> wgpu::TextureView {
        let id = Arc::as_ptr(t) as usize;
        if let Some(h) = self.texs.get_mut(&id) {
            h.used = self.n;
            return h.view.clone();
        }
        let key = (t.w as u32, t.h as u32, t.levels.len() as u32);
        let (texture, view) = match self.tex_pool.iter().position(|p| p.0 == key) {
            Some(i) => {
                let p = self.tex_pool.swap_remove(i);
                (p.1, p.2)
            }
            None => {
                let x = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: key.0, height: key.1, depth_or_array_layers: 1 },
                    mip_level_count: key.2.max(1),
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let v = x.create_view(&Default::default());
                (x, v)
            }
        };
        for (l, px) in t.levels.iter().enumerate() {
            let (w, h) = ((key.0 >> l).max(1), (key.1 >> l).max(1));
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: l as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(px),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        self.st.uploads += 1;
        let v = view.clone();
        self.texs.insert(id, Held { tex: t.clone(), texture, view, key, used: self.n });
        v
    }

    /// Textures que la console n'a plus, rendues à la réserve.
    fn trim(&mut self) {
        let n = self.n;
        let dead: Vec<usize> = self.texs.iter().filter(|(_, h)| Arc::strong_count(&h.tex) == 1 && h.used + 2 < n).map(|(k, _)| *k).collect();
        if !dead.is_empty() {
            let gone: std::collections::HashSet<usize> = dead.iter().copied().collect();
            self.binds.retain(|k, _| !gone.contains(&k.0) && !gone.contains(&k.1));
            for d in dead {
                let h = self.texs.remove(&d).unwrap();
                if self.tex_pool.len() < 64 {
                    self.tex_pool.push((h.key, h.texture, h.view));
                }
            }
        }
        if n % 256 == 0 {
            self.tex_pool.clear();
            self.binds.clear();
            self.targets.retain(|t| t.used + 256 > n);
        }
    }

    fn target(&mut self, w: u32, h: u32) -> usize {
        let n = self.n;
        if let Some(i) = self.targets.iter().position(|t| t.w == w && t.h == h) {
            self.targets[i].used = n;
            return i;
        }
        let tex = |format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[], texture_binding_view_dimension: None })
        };
        use wgpu::TextureUsages as T;
        let color = tex(COLOR, T::RENDER_ATTACHMENT | T::TEXTURE_BINDING).create_view(&Default::default());
        let d = tex(self.depth_format, T::RENDER_ATTACHMENT | T::TEXTURE_BINDING);
        let depth = d.create_view(&Default::default());
        let depth_only = d.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let heads = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (w * h + 4096) as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.targets.push(Target { w, h, color, depth, depth_only, heads, aux: None, used: n });
        self.targets.len() - 1
    }

    fn scene(&mut self, s: &Scene, id: u64, take: Take) {
        let t0 = std::time::Instant::now();
        self.n += 1;
        // Finesse : celle demandée, ou moins si l'image ne tient pas.
        let (sw, sh) = (s.width as u32, s.height as u32);
        let mut k = self.k;
        while k > 1 && (sw.max(sh) * k > self.max_dim || (sw * sh * k * k + 4096) as u64 * 4 > self.max_bind) {
            k -= 1;
        }
        let (w, h) = (sw * k, sh * k);
        let mut prep = std::mem::take(&mut self.prep);
        prep.run(s, &Opts { k, stencil: self.stencil, cap: self.cap - 4, force_slow: self.slow, w: sw, h: sh });
        self.st.prep += t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        self.st.scenes += 1;

        // Tampons.
        use wgpu::BufferUsages as B;
        Self::grow(&self.device, &mut self.verts, prep.verts.len() as u64 * 4, B::VERTEX);
        Self::grow(&self.device, &mut self.info, (prep.info.len() as u64 * 4).max(16), B::STORAGE);
        let need = prep.passes.iter().map(|p| p.nodes).max().unwrap_or(0) + 4;
        self.st.max_nodes = self.st.max_nodes.max(need);
        if need > self.cap {
            self.st.over += 1;
        }
        if need > self.nodes.1 && self.nodes.1 < self.cap {
            let c = need.next_power_of_two().min(self.cap);
            self.nodes = (self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: c * 16, usage: B::STORAGE | B::COPY_DST, mapped_at_creation: false }), c);
        }
        if !prep.verts.is_empty() {
            self.queue.write_buffer(&self.verts.0, 0, bytemuck::cast_slice(&prep.verts));
        }
        if !prep.info.is_empty() {
            self.queue.write_buffer(&self.info.0, 0, bytemuck::cast_slice(&prep.info));
        }
        self.write_frame(s, &prep, k, w);
        let multi = prep.passes.len() > 1;
        // Une place de 256 octets par bande ; tuiles : une table par passage (8 au plus, la dernière sert aux autres).
        let total: usize = prep.passes.iter().map(|p| p.bands.len()).sum();
        Self::grow(&self.device, &mut self.rects, total as u64 * 256, B::UNIFORM);
        let mut rects = vec![0u8; total * 256];
        let mut at = 0;
        for (i, p) in prep.passes.iter().enumerate() {
            let flags = if p.before { 8 } else { 0 } | if i > 0 { 2 } else { 0 } | if multi { 4 } else { 0 };
            for b in &p.bands {
                let v = [b.x0 * k, b.y0 * k, (b.x1 - b.x0) * k, (b.y1 - b.y0) * k, w, k, flags, 0];
                rects[at..at + 32].copy_from_slice(bytemuck::cast_slice(&v));
                at += 256;
            }
        }
        self.queue.write_buffer(&self.rects.0, 0, &rects);

        let mut enc = self.device.create_command_encoder(&Default::default());
        let views: Vec<(usize, wgpu::TextureView)> = prep
            .texs
            .iter()
            .map(|t| match t.image {
                Some((img, row, col)) => match self.image_texture(&mut enc, t, img, (row, col)) {
                    Some(v) => (0x8000_0000_0000 | img as usize, v),
                    None => (0, self.dummy_tex.clone()),
                },
                None => (Arc::as_ptr(t) as usize, self.upload(t)),
            })
            .collect();
        let mut groups: HashMap<Bind, wgpu::BindGroup> = HashMap::new();
        for p in &prep.passes {
            for d in &p.draws {
                if !d.pipe.textured() || groups.contains_key(&d.bind) {
                    continue;
                }
                let get = |i: u32| if i == NONE { (0, &self.dummy_tex) } else { (views[i as usize].0, &views[i as usize].1) };
                let (a, b) = (get(d.bind.tex[0]), get(d.bind.tex[1]));
                let make = || {
                    let r = |binding, resource| wgpu::BindGroupEntry { binding, resource };
                    use wgpu::BindingResource as R;
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.tex_bgl,
                        entries: &[r(0, R::TextureView(a.1)), r(1, R::Sampler(&self.samplers[d.bind.samp[0] as usize])), r(2, R::TextureView(b.1)), r(3, R::Sampler(&self.samplers[d.bind.samp[1] as usize]))],
                    })
                };
                let key = (a.0, b.0, d.bind.samp);
                // Les textures prises dans une image ne durent pas : pas gardées.
                let g = if (a.0 | b.0) & 0x8000_0000_0000 != 0 && (a.0 >> 47 == 1 || b.0 >> 47 == 1) { make() } else { self.binds.entry(key).or_insert_with(make).clone() };
                groups.insert(d.bind, g);
            }
        }

        // Image de sortie.
        let bytes = (w * h) as u64 * 4;
        let (buf, cap) = match self.free.iter().position(|f| f.1 == bytes) {
            Some(i) => self.free.swap_remove(i),
            None => (self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("image"), size: bytes, usage: B::STORAGE | B::COPY_SRC | B::COPY_DST, mapped_at_creation: false }), bytes),
        };
        let ti = self.target(w, h);
        if multi && self.targets[ti].aux.is_none() {
            let b = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes * 2, usage: B::STORAGE, mapped_at_creation: false });
            self.targets[ti].aux = Some(b);
        }
        let frame_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.frame_bgl, entries: &[whole(0, &self.frame), whole(1, &self.targets[ti].heads), whole(2, &self.nodes.0)] });
        let spare = if multi { self.targets[ti].aux.clone().unwrap() } else { self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: B::STORAGE, mapped_at_creation: false }) };
        let tile_bytes = 64 * 64 * 4u64;
        if prep.passes.len() as u64 * tile_bytes > self.tiles.size() {
            self.tiles = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: prep.passes.len() as u64 * tile_bytes, usage: B::STORAGE | B::COPY_DST, mapped_at_creation: false });
        }
        Self::grow(&self.device, &mut self.bases, prep.passes.iter().map(|p| p.bases.len() as u64 * 4).sum(), B::COPY_SRC);
        let t = &self.targets[ti];
        let mut bases_at = 0;
        let mut at = 0u32;
        for (i, p) in prep.passes.iter().enumerate() {
            if p.lists {
                self.queue.write_buffer(&self.bases.0, bases_at, bytemuck::cast_slice(&p.bases));
                self.queue.write_buffer(&self.tiles, i as u64 * tile_bytes, bytemuck::cast_slice(&p.tiles));
            }
            let res_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.res_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.rects.0, offset: 0, size: wgpu::BufferSize::new(32) }) },
                    whole(1, &t.heads),
                    whole(2, &self.nodes.0),
                    whole(3, &self.info.0),
                    whole(4, &buf),
                    whole(5, &spare),
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.tiles, offset: i as u64 * tile_bytes, size: wgpu::BufferSize::new(tile_bytes) }) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&t.color) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&t.depth_only) },
                ],
            });
            if std::env::var_os("DC_GPU_LOG").is_some() {
                let mut n: std::collections::BTreeMap<String, (u32, u32)> = Default::default();
                for d in &p.draws {
                    let e = n.entry(format!("{:?}", d.pipe)).or_default();
                    *e = (e.0 + 1, e.1 + d.count / 3);
                }
                eprintln!("gpu {} passage {i} : {} éléments, {} bandes, {n:?}, opaques mélangés {}", self.n, p.nodes, p.bands.len(), s.polys.iter().filter(|p| p.tsp[0] >> 24 != 0x20).count());
            }
            self.st.slow += p.slow as u64;
            self.st.vols += p.vols as u64;
            self.st.lists += p.lists as u64;
            self.st.draws += p.draws.len() as u64;
            self.st.bands += p.bands.len() as u64 - 1;
            let back = (i > 0).then(|| self.util_group(&[w], &buf, t.aux.as_ref().unwrap(), None));
            for (bi, b) in p.bands.iter().enumerate() {
                let first = bi == 0;
                let last_band = bi + 1 == p.bands.len();
                if p.lists {
                    enc.copy_buffer_to_buffer(&self.bases.0, bases_at + b.bases as u64 * 4, &t.heads, 0, 4096 * 4);
                }
                self.st.passes += 1;
                let timed = self.query.as_ref().filter(|_| i == 0 && first);
                {
                    let clear = first && i == 0;
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &t.color,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &t.depth,
                            depth_ops: Some(wgpu::Operations {
                                load: if clear { wgpu::LoadOp::Clear((s.background_d * prep.zscale).clamp(0.0, 1.0)) } else { wgpu::LoadOp::Load },
                                store: if p.lists || multi || !last_band { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                            }),
                            stencil_ops: self.stencil.then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }),
                        }),
                        timestamp_writes: timed.map(|q| wgpu::RenderPassTimestampWrites { query_set: &q.0, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) }),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    if let (Some(g), true) = (&back, first) {
                        rp.set_pipeline(&self.pipes[&Pipe::Back]);
                        rp.set_bind_group(0, g, &[]);
                        rp.draw(0..3, 0..1);
                    }
                    rp.set_bind_group(0, &frame_bg, &[]);
                    rp.set_vertex_buffer(0, self.verts.0.slice(..));
                    let (mut pipe, mut bind, mut sref, mut clip) = (None, None, 0, [0, 0, w, h]);
                    for d in &p.draws {
                        let list = d.pipe.list();
                        if !list && !first {
                            continue;
                        }
                        let mut c = match d.clip {
                            Some(c) => [c[0] as u32 * 32 * k, c[1] as u32 * 32 * k, (c[2] as u32 + 1) * 32 * k, (c[3] as u32 + 1) * 32 * k],
                            None => [0, 0, w, h],
                        };
                        if list {
                            c = [c[0].max(b.x0 * k), c[1].max(b.y0 * k), c[2].min(b.x1 * k), c[3].min(b.y1 * k)];
                        }
                        if c[0] >= c[2] || c[1] >= c[3] {
                            continue;
                        }
                        if pipe != Some(d.pipe) {
                            pipe = Some(d.pipe);
                            rp.set_pipeline(&self.pipes[&d.pipe]);
                            let r = d.pipe.stencil_ref();
                            if r != sref {
                                sref = r;
                                rp.set_stencil_reference(r);
                            }
                        }
                        if d.pipe.textured() && bind != Some(d.bind) {
                            bind = Some(d.bind);
                            rp.set_bind_group(1, &groups[&d.bind], &[]);
                        }
                        if c != clip {
                            clip = c;
                            rp.set_scissor_rect(c[0], c[1], c[2] - c[0], c[3] - c[1]);
                        }
                        rp.draw(d.first..d.first + d.count, 0..1);
                    }
                }
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: timed.map(|q| wgpu::ComputePassTimestampWrites { query_set: &q.0, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: Some(3) }) });
                cp.set_pipeline(&self.resolve);
                cp.set_bind_group(0, &res_bg, &[at * 256]);
                cp.dispatch_workgroups(((b.x1 - b.x0) * k).div_ceil(8), ((b.y1 - b.y0) * k).div_ceil(8), 1);
                at += 1;
            }
            bases_at += p.bases.len() as u64 * 4;
        }
        if let Some((q, a, b)) = &self.query {
            enc.resolve_query_set(q, 0..4, a, 0);
            enc.copy_buffer_to_buffer(a, 0, b, 0, 32);
        }
        self.images.insert(id, Image { buf, cap, w: sw, h: sh, k, take, tex: None });
        self.prep = prep;
        self.submit(enc);
        if self.query.is_some() {
            self.timing();
        }
        self.trim();
        self.st.encode += t1.elapsed().as_secs_f64();
    }

    /// Durées mesurées par le processeur graphique (attend : essais seulement).
    fn timing(&mut self) {
        let Some((_, _, b)) = &self.query else { return };
        b.slice(..32).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(v) = b.slice(..32).get_mapped_range() {
            let t: &[u64] = bytemuck::cast_slice(&v);
            let p = self.queue.get_timestamp_period() as f64 * 1.0e-9;
            if std::env::var_os("DC_GPU_LOG").is_some() {
                eprintln!("durée {} : {:.2} {:.2} ms", self.n, t[1].saturating_sub(t[0]) as f64 * p * 1e3, t[3].saturating_sub(t[2]) as f64 * p * 1e3);
            }
            self.st.gpu[0] += t[1].saturating_sub(t[0]) as f64 * p;
            self.st.gpu[1] += t[3].saturating_sub(t[2]) as f64 * p;
        }
        b.unmap();
    }

    fn write_frame(&self, s: &Scene, prep: &Prep, k: u32, w: u32) {
        let mut u = vec![0u32; FRAME as usize / 4];
        let f = f32::to_bits;
        u[..15].copy_from_slice(&[
            f(s.width as f32),
            f(s.height as f32),
            f(prep.zscale),
            k,
            w,
            self.nodes.1 as u32,
            s.pt_ref,
            s.shad_scale,
            s.clamp_max,
            s.clamp_min,
            s.fog_col[0],
            s.fog_col[1],
            f(s.fog_density),
            f(s.background_d * prep.zscale),
            32 * k,
        ]);
        u[16..144].copy_from_slice(&s.fog_table);
        for (i, v) in prep.bg.iter().flatten().enumerate() {
            u[144 + i] = f(*v);
        }
        u[144 + 68..].copy_from_slice(&prep.mask);
        self.queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&u));
    }

    fn show(&mut self, s: Show, seq: Option<u64>, reply: Option<SyncSender<(Vec<u32>, u32, u32)>>) {
        let (Some(a), Some(b)) = (self.images.get(&s.field[0].0), self.images.get(&s.field[1].0)) else {
            if let (Some(seq), Some(v)) = (seq, self.view.lock().unwrap().clone()) {
                v.presented(seq);
            }
            return;
        };
        let k = self.k;
        let (ow, oh) = (640 * k, 480 * k);
        let vs = s.scaler & 0xFFFF;
        let d = |i: usize, img: &Image| [s.field[i].1, s.field[i].2, s.ctrl & 0xFF_FFFF | (s.scaler >> 16 & 1) << 24, img.w | img.k << 16];
        let mut u = vec![ow, oh, k, s.inter as u32 | if matches!(vs, 0..=0xFF | 0x400 | 0x401) { 0 } else { vs << 8 }, s.lines, s.width, s.depth, s.concat];
        u.extend(d(0, a));
        u.extend(d(1, b));
        let view = self.view.lock().unwrap().clone();
        let out = match (seq, &view) {
            (Some(_), Some(v)) => v.target(ow, oh),
            _ => self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (ow * oh) as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
        };
        let bg = self.util_group(&u, &a.buf, &b.buf, Some(&out));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.present);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups(ow.div_ceil(8), oh.div_ceil(8), 1);
        }
        self.shown = Some(s);
        match reply {
            Some(r) => {
                let v = self.fetch(enc, &out, (ow * oh) as u64 * 4);
                let _ = r.send((v, ow, oh));
            }
            None => {
                self.submit(enc);
                if let (Some(seq), Some(v)) = (seq, &view) {
                    v.presented(seq);
                }
            }
        }
    }

    /// Tampon relu (attend).
    fn fetch(&mut self, mut enc: wgpu::CommandEncoder, src: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
        self.st.reads += 1;
        let t = std::time::Instant::now();
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.copy_buffer_to_buffer(src, 0, &dst, 0, bytes);
        self.queue.submit([enc.finish()]);
        dst.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.flight.clear();
        self.st.wait += t.elapsed().as_secs_f64();
        let v = match dst.slice(..).get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; bytes as usize / 4],
        };
        v
    }

    fn read(&mut self, id: u64) -> Vec<u32> {
        let Some(i) = self.images.get(&id) else { return Vec::new() };
        let (w, h, k, buf) = (i.w, i.h, i.k, i.buf.clone());
        let mut enc = self.device.create_command_encoder(&Default::default());
        let bytes = (w * h) as u64 * 4;
        if k == 1 {
            return self.fetch(enc, &buf, bytes);
        }
        let out = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let bg = self.util_group(&[w, h, k], &buf, &self.dummy_buf, Some(&out));
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.down);
            p.set_bind_group(0, &bg, &[]);
            p.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        self.fetch(enc, &out, bytes)
    }
}
