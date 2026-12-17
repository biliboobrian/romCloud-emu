//! Moteur 3D sur le processeur graphique (wgpu) : même image que le dessin logiciel (`raster`), qui reste la
//! référence et le repli (aucun processeur graphique utilisable, NDS_GPU=0, scène trop grosse).
//!
//! - `spans` : le processeur prépare les segments de chaque ligne (bords, pentes) comme le logiciel ;
//! - `raster.wgsl` : un nuanceur de calcul refait, pixel par pixel, tout le reste (profondeur, textures,
//!   modes, opacité, ombres, puis contours et brouillard), avec les mêmes bits ;
//! - l'image de 256 × 192 est relue à chaque rendu (le moteur 2D, sur le processeur, la compose en BG0 et la
//!   capture la copie en VRAM) ; à une échelle k > 1 un second rendu, k fois plus fin, reste sur le processeur
//!   graphique et `compose.wgsl` y refait la composition de la couche 3D pour l'affichage (`GpuView`).
//!
//! Un fil à part reçoit les scènes : le fil de la machine n'attend que la relecture.
pub mod spans;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use self::spans::Spans;
use super::geom::{Poly, RenderRegs, MAX_POLYS};
use super::gpu2d::{H, W};
use super::raster::{PAL, TEX};
use crate::gpu_view::GpuView;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Essais : faute volontaire.
    pub fault: u32,
}

impl Opts {
    /// NDS_GPU_API (vulkan, dx12).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("NDS_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        o
    }
}

/// Ligne d'information : journal d'Android (étiquette romcloud-emu), sortie d'erreur ailleurs.
pub fn log(s: &str) {
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_write(prio: i32, tag: *const std::ffi::c_char, text: *const std::ffi::c_char) -> i32;
        }
        if let Ok(text) = std::ffi::CString::new(s) {
            // SAFETY : chaînes terminées par un zéro, valables pendant l'appel.
            unsafe { __android_log_write(4, c"romcloud-emu".as_ptr(), text.as_ptr()) };
        }
    }
    #[cfg(not(target_os = "android"))]
    eprintln!("{s}");
}

/// Mots de la scène : réglages, polygones, débuts de lignes (échelle 4 au plus) et début des données.
const POLYS: usize = 80;
const STARTS: usize = POLYS + MAX_POLYS * 4;
const SCENE: usize = STARTS + H * MAX_K as usize + 2;
pub const MAX_K: u32 = 4;
/// Mots par pixel des couches de la composition (voir `compose.wgsl`).
pub const LAYER_WORDS: usize = 2;

/// Images d'une échelle.
struct Target {
    uni: wgpu::Buffer,
    bufs: [wgpu::Buffer; 4],
    /// Groupe de liaison, et tampon des segments avec lequel il a été fait.
    bind: Option<(wgpu::BindGroup, u64)>,
}

pub struct Core {
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    bgl: wgpu::BindGroupLayout,
    raster: wgpu::ComputePipeline,
    post: wgpu::ComputePipeline,
    compose_bgl: wgpu::BindGroupLayout,
    compose: wgpu::ComputePipeline,
    pcache: Option<(wgpu::PipelineCache, std::path::PathBuf)>,
    scene: wgpu::Buffer,
    vram: wgpu::Buffer,
    /// Segments : tampon, capacité en octets, numéro (change quand il est refait).
    spans: (wgpu::Buffer, u64, u64),
    max_spans: u64,
    targets: HashMap<u32, Target>,
    read: wgpu::Buffer,
    layers: wgpu::Buffer,
    compose_uni: wgpu::Buffer,
    cpu: Spans,
    words: Vec<u32>,
    vram_sent: bool,
    fault: u32,
    view: Option<Arc<GpuView>>,
    /// Échelle du dernier rendu fait pour l'affichage.
    shown_k: u32,
    /// Mesures : rendus, temps de préparation, d'attente.
    pub stats: (u64, f64, f64),
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

impl Core {
    pub fn new(dir: Option<&std::path::Path>, o: &Opts) -> Result<Core, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match o.api {
            1 => wgpu::Backends::VULKAN,
            2 => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        if std::env::var_os("NDS_GPU_CHECK").is_some() {
            desc.flags = wgpu::InstanceFlags::debugging();
        }
        // Pilote Vulkan fourni (Turnip), comme les autres consoles.
        let instance = match std::env::var("RCE_VULKAN_DRIVER") {
            Ok(p) if !p.is_empty() => crate::vk_driver::instance(&p).unwrap_or_else(|_| wgpu::Instance::new(desc)),
            _ => wgpu::Instance::new(desc),
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false, ..Default::default() })).map_err(|e| format!("aucun processeur graphique : {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("processeur graphique simulé".into());
        }
        if !adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            return Err("programmes de calcul absents".into());
        }
        let limits = adapter.limits();
        let max_bind = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        if limits.max_storage_buffers_per_shader_stage < 7 || max_bind < 16 << 20 {
            return Err("tampons trop petits ou trop peu nombreux".into());
        }
        let cache_ok = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("ds"), required_limits: limits, required_features: if cache_ok { wgpu::Features::PIPELINE_CACHE } else { wgpu::Features::empty() }, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("ds, processeur graphique : {e}"))));
        let fixed = crate::gpu_cache::open(&device, &info, dir, "ds");
        let name = format!("{} ({:?})", info.name, info.backend);
        // Programmes compilés gardés sur disque : leur création est longue la première fois.
        let pcache = match (cache_ok, dir, wgpu::util::pipeline_cache_key(&info)) {
            (true, Some(d), Some(key)) => {
                let p = d.join(format!("{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32));
                let data = std::fs::read(&p).ok();
                // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; repli sur un cache vide.
                Some((unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("ds"), data: data.as_deref(), fallback: true }) }, p))
            }
            _ => None,
        };
        let d = &device;
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ds"), entries: &[uniform(0), storage(1, true), storage(2, true), storage(3, true), storage(4, false), storage(5, false), storage(6, false), storage(7, false)] });
        let compose_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ds composition"), entries: &[uniform(0), storage(1, true), storage(2, true), storage(3, false)] });
        let pipe = |src: &str, label: &str, name: &str, layout: &wgpu::BindGroupLayout| {
            let module = crate::gpu_cache::module(d, wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
            for m in pollster::block_on(module.get_compilation_info()).messages {
                log(&format!("ds, programme {name} : {} ({:?})", m.message, m.location));
            }
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(layout)], ..Default::default() });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&pl), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: pcache.as_ref().map(|c| &c.0) })
        };
        // Programme refusé (pilote, traduction) : dessin logiciel.
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let raster = pipe(include_str!("raster.wgsl"), "ds", "raster", &bgl);
        let post = pipe(include_str!("raster.wgsl"), "ds", "post", &bgl);
        let compose = pipe(include_str!("compose.wgsl"), "ds composition", "compose", &compose_bgl);
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("programmes refusés : {e}"));
        }
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let spans_cap = 1u64 << 20;
        Ok(Core {
            scene: buf("scène", SCENE as u64 * 4, ro),
            vram: buf("textures", (TEX + PAL) as u64, ro),
            spans: (buf("segments", spans_cap, ro), spans_cap, 0),
            max_spans: max_bind.min(128 << 20),
            read: buf("lecture", (W * H * 4) as u64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            layers: buf("couches", (W * H * 2 * LAYER_WORDS * 4 + H * 2 * 4) as u64, ro),
            compose_uni: buf("composition", 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            targets: HashMap::new(),
            cpu: Spans { fault: o.fault, ..Default::default() },
            words: Vec::new(),
            vram_sent: false,
            fault: o.fault,
            view: None,
            shown_k: 1,
            stats: (0, 0.0, 0.0),
            name,
            bgl,
            raster,
            post,
            compose_bgl,
            compose,
            pcache,
            instance,
            fixed,
            adapter,
            device,
            queue,
        })
    }

    /// Programmes compilés écrits dans le dossier du jeu.
    pub fn save(&self) {
        if let Some((c, p)) = &self.pcache {
            if !p.exists() {
                if let Some(data) = c.get_data() {
                    let _ = std::fs::write(p, data);
                }
            }
        }
    }

    pub fn view(&mut self) -> Arc<GpuView> {
        if self.view.is_none() {
            self.view = Some(Arc::new(GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone())));
        }
        self.view.clone().unwrap()
    }

    /// Pages changées de la copie de VRAM (toutes la première fois).
    pub fn upload_vram(&mut self, vram: &[u8], dirty: u64) {
        if !self.vram_sent {
            self.queue.write_buffer(&self.vram, 0, vram);
            self.vram_sent = true;
            return;
        }
        let mut p = 0;
        while p < 40 {
            if dirty >> p & 1 == 0 {
                p += 1;
                continue;
            }
            let from = p;
            while p < 40 && dirty >> p & 1 != 0 {
                p += 1;
            }
            self.queue.write_buffer(&self.vram, (from as u64) << 14, &vram[from << 14..p << 14]);
        }
    }

    fn target(&mut self, k: u32) {
        if self.targets.contains_key(&k) {
            return;
        }
        let n = (W * H) as u64 * (k * k) as u64 * 4;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let bufs = ["couleur", "profondeur", "attributs", "image"].map(|l| self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: n, usage, mapped_at_creation: false }));
        let uni = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("échelle"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.queue.write_buffer(&uni, 0, bytemuck::cast_slice(&[W as u32 * k, H as u32 * k, k, 0, self.fault, 0, 0, 0]));
        self.targets.insert(k, Target { uni, bufs, bind: None });
    }

    /// Rendu de la scène à l'échelle `k` ; l'image relue si `read`. Err : scène trop grosse pour les tampons.
    pub fn render(&mut self, polys: &[Poly], regs: &RenderRegs, k: u32, read: bool) -> Result<Option<Vec<u32>>, ()> {
        let t0 = std::time::Instant::now();
        let k = k.clamp(1, MAX_K);
        self.cpu.build(polys, k as i32);
        let n = self.cpu.count();
        let bytes = ((n * (spans::HEAD + spans::DATA)).max(4) * 4) as u64;
        if bytes > self.max_spans {
            return Err(());
        }
        if bytes > self.spans.1 {
            let cap = bytes.next_power_of_two().min(self.max_spans);
            self.spans = (self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("segments"), size: cap, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap, self.spans.2 + 1);
        }
        // Scène : réglages, polygones, débuts des lignes, début des données.
        let s = &mut self.words;
        s.clear();
        s.extend_from_slice(&[regs.disp3dcnt as u32, regs.clear_color, regs.clear_depth as u32, regs.clear_offset as u32, regs.alpha_ref as u32, regs.fog_color, regs.fog_offset as u32, 0]);
        s.extend(regs.fog_table.iter().map(|&v| v as u32));
        s.extend(regs.edge.iter().map(|&v| v as u32));
        s.extend(regs.toon.iter().map(|&v| v as u32));
        for p in polys {
            s.extend_from_slice(&[p.attr, p.tex, p.pal, 0]);
        }
        s.resize(STARTS, 0);
        s.extend_from_slice(&self.cpu.starts);
        s.push((n * spans::HEAD) as u32);
        self.queue.write_buffer(&self.scene, 0, bytemuck::cast_slice(s));
        if n > 0 {
            self.queue.write_buffer(&self.spans.0, 0, bytemuck::cast_slice(&self.cpu.heads));
            self.queue.write_buffer(&self.spans.0, (n * spans::HEAD * 4) as u64, bytemuck::cast_slice(&self.cpu.data));
        }
        self.target(k);
        let gen = self.spans.2;
        let t = self.targets.get_mut(&k).unwrap();
        if t.bind.as_ref().is_none_or(|b| b.1 != gen) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ds"),
                layout: &self.bgl,
                entries: &[entry(0, &t.uni), entry(1, &self.scene), entry(2, &self.vram), entry(3, &self.spans.0), entry(4, &t.bufs[0]), entry(5, &t.bufs[1]), entry(6, &t.bufs[2]), entry(7, &t.bufs[3])],
            });
            t.bind = Some((bg, gen));
        }
        let bg = &t.bind.as_ref().unwrap().0;
        let (gx, gy) = ((W as u32 * k).div_ceil(8), (H as u32 * k).div_ceil(8));
        let mut enc = self.device.create_command_encoder(&Default::default());
        for pipe in [&self.raster, &self.post] {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.stats.0 += 1;
        self.stats.1 += t0.elapsed().as_secs_f64();
        if !read || k != 1 {
            self.queue.submit([enc.finish()]);
            return Ok(None);
        }
        let bytes = (W * H * 4) as u64;
        enc.copy_buffer_to_buffer(&t.bufs[3], 0, &self.read, 0, bytes);
        self.queue.submit([enc.finish()]);
        let t1 = std::time::Instant::now();
        let slice = self.read.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = match slice.get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; W * H],
        };
        self.read.unmap();
        self.stats.2 += t1.elapsed().as_secs_f64();
        Ok(Some(out))
    }

    /// Image d'origine donnée telle quelle (dessin logiciel, essais).
    pub fn put(&mut self, frame: &[u32]) {
        self.target(1);
        self.queue.write_buffer(&self.targets[&1].bufs[3], 0, bytemuck::cast_slice(&frame[..W * H]));
        self.shown_k = 1;
    }

    /// Essais : couche 3D donnée à l'échelle `k`.
    #[cfg(test)]
    pub fn put_at(&mut self, k: u32, frame: &[u32]) {
        self.target(k);
        self.queue.write_buffer(&self.targets[&k].bufs[3], 0, bytemuck::cast_slice(frame));
        self.shown_k = k;
    }

    /// Essais : plan `i` (0 couleur avant contours, 1 profondeur, 2 attributs, 3 image) de l'échelle `k`.
    #[cfg(test)]
    pub fn plane(&self, k: u32, i: usize) -> Vec<u32> {
        let src = &self.targets[&k].bufs[i];
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: src.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &dst, 0, src.size());
        self.queue.submit([enc.finish()]);
        dst.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let v = dst.slice(..).get_mapped_range().unwrap();
        bytemuck::cast_slice::<u8, u32>(&v).to_vec()
    }

    /// Composition des deux écrans à l'échelle `k` dans l'image de l'affichage : `layers` décrit chaque pixel
    /// (voir `gpu2d::Layers`), la couche 3D vient du dernier rendu à cette échelle.
    pub fn compose(&mut self, layers: &[u32]) {
        let Some(view) = self.view.clone() else { return };
        let k = self.shown_k;
        self.target(k);
        self.queue.write_buffer(&self.layers, 0, bytemuck::cast_slice(layers));
        self.queue.write_buffer(&self.compose_uni, 0, bytemuck::cast_slice(&[W as u32 * k, H as u32 * 2 * k, k, 0, self.fault, 0, 0, 0]));
        let (ow, oh) = (W as u32 * k, H as u32 * 2 * k);
        let out = view.target(ow, oh);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ds composition"), layout: &self.compose_bgl, entries: &[entry(0, &self.compose_uni), entry(1, &self.targets[&k].bufs[3]), entry(2, &self.layers), entry(3, &out)] });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.compose);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(ow.div_ceil(8), oh.div_ceil(8), 1);
        }
        view.submitted(self.queue.submit([enc.finish()]));
    }
}

enum Msg {
    Frame { polys: Arc<Vec<Poly>>, regs: RenderRegs, vram: Arc<Vec<u8>>, dirty: u64, k: u32 },
    Compose { layers: Vec<u32>, seq: u64 },
    Put(Vec<u32>),
    Save,
}

/// Le moteur vu par la machine : scènes envoyées au fil du dessin, image relue à l'attente.
pub struct Gpu3d {
    tx: Sender<Msg>,
    rx: Receiver<Option<Vec<u32>>>,
    spare_rx: Receiver<Vec<u32>>,
    pending: bool,
    pub name: String,
    view: Arc<Mutex<Option<Arc<GpuView>>>>,
    core: Arc<Mutex<Core>>,
    pub k: u32,
    /// Tampon des couches rendu par le fil (évite une allocation par image).
    spare: Vec<u32>,
}

impl Gpu3d {
    pub fn new(dir: Option<&std::path::Path>, o: &Opts) -> Result<Gpu3d, String> {
        let core = Core::new(dir, o)?;
        let name = core.name.clone();
        let core = Arc::new(Mutex::new(core));
        let (tx, jobs) = channel::<Msg>();
        let (done, rx) = channel();
        let (spare_tx, spare_rx) = channel();
        let c = core.clone();
        std::thread::Builder::new()
            .name("dessin ds".into())
            .spawn(move || {
                crate::pool::worker_thread();
                for m in jobs {
                    let mut core = c.lock().unwrap();
                    match m {
                        Msg::Frame { polys, regs, vram, dirty, k } => {
                            core.upload_vram(&vram, dirty);
                            let out = core.render(&polys, &regs, 1, true).ok().flatten();
                            // Rendu fin pour l'affichage ; refusé (trop de segments) : l'image d'origine sert.
                            core.shown_k = if k > 1 && out.is_some() && core.render(&polys, &regs, k, false).is_ok() { k } else { 1 };
                            drop((polys, vram));
                            let _ = done.send(out);
                        }
                        Msg::Compose { layers, seq } => {
                            core.compose(&layers);
                            if let Some(v) = &core.view {
                                v.presented(seq);
                            }
                            let _ = spare_tx.send(layers);
                        }
                        Msg::Put(frame) => core.put(&frame),
                        Msg::Save => core.save(),
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Gpu3d { tx, rx, spare_rx, pending: false, name, view: Arc::new(Mutex::new(None)), core, k: 1, spare: Vec::new() })
    }

    /// Scène envoyée au dessin (après `Raster::snapshot`).
    pub fn start(&mut self, polys: &Arc<Vec<Poly>>, regs: &RenderRegs, vram: &Arc<Vec<u8>>, dirty: u64) {
        let k = if self.view.lock().unwrap().is_some() { self.k } else { 1 };
        self.pending = self.tx.send(Msg::Frame { polys: polys.clone(), regs: regs.clone(), vram: vram.clone(), dirty, k }).is_ok();
    }

    pub fn busy(&self) -> bool {
        self.pending
    }

    /// Image du rendu en cours (None : rien en cours ; Err : scène refusée, au dessin logiciel de la faire).
    pub fn wait(&mut self) -> Option<Result<Vec<u32>, ()>> {
        if !std::mem::take(&mut self.pending) {
            return None;
        }
        Some(self.rx.recv().ok().flatten().ok_or(()))
    }

    /// Image faite par le dessin logiciel (scène refusée) : elle sert à la composition.
    pub fn put(&mut self, frame: &[u32]) {
        if self.viewing() {
            let _ = self.tx.send(Msg::Put(frame.to_vec()));
        }
    }

    pub fn view(&mut self) -> Arc<GpuView> {
        let v = self.core.lock().unwrap().view();
        *self.view.lock().unwrap() = Some(v.clone());
        v
    }

    pub fn viewing(&self) -> bool {
        self.view.lock().unwrap().is_some()
    }

    /// Tampon où décrire les couches de l'image suivante.
    pub fn layers_buf(&mut self) -> Vec<u32> {
        while let Ok(spare) = self.spare_rx.try_recv() {
            self.spare = spare;
        }
        std::mem::take(&mut self.spare)
    }

    /// Fin d'image : composition des deux écrans dans l'image de l'affichage.
    pub fn compose(&mut self, layers: Vec<u32>) {
        let Some(v) = self.view.lock().unwrap().clone() else { return };
        let seq = v.request();
        let _ = self.tx.send(Msg::Compose { layers, seq });
    }

    /// Image des deux écrans faite par le processeur, montrée telle quelle (échelle 1).
    pub fn upload(&mut self, frame: &[u32]) {
        if let Some(v) = self.view.lock().unwrap().as_ref() {
            v.upload(frame, W as u32, H as u32 * 2);
        }
    }

    /// Mesures : rendus, préparation (segments, envoi), attente de la relecture.
    pub fn stats(&self) -> String {
        let s = self.core.lock().unwrap().stats;
        format!("{} rendus, préparation {:.0} ms, relecture {:.0} ms", s.0, s.1 * 1e3, s.2 * 1e3)
    }

    pub fn save(&self) {
        let _ = self.tx.send(Msg::Save);
    }
}
