//! GE sur le processeur graphique (wgpu) : mêmes primitives à l'écran que le dessin logiciel (`raster`), qui
//! reste la référence et le repli (réglages rares, appareil sans processeur graphique utilisable, PSP_GPU=0).
//!
//! - `shader` : programmes (un par réglage, un général) ; `pipes` : leur compilation à part et leur garde ;
//!   `draw` : réglages d'un tracé, enregistrement des passes, envoi.
//!
//! Mémoire vidéo : chaque image ou profondeur dessinée ici est une surface, tenue à jour sur le processeur
//! graphique seulement. Ses octets ne reviennent en mémoire que si quelqu'un les lit : le programme ou le noyau
//! (pages surveillées, voir `cpu::Watch`), une texture décodée, une copie de blocs, le dessin logiciel de repli,
//! l'affichage sans vue. Une surface dont la mémoire a changé depuis (somme de contrôle) est renvoyée ici avant
//! de resservir. Deux surfaces de même disposition (octets par pixel, pas de ligne) qui se recouvrent passent
//! par la mémoire ; les autres recouvrements (image posée sur la profondeur, par exemple) sont tenus pour
//! indifférents tant que personne ne lit la mémoire.
mod draw;
pub mod pipes;
pub mod shader;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use self::draw::Pass;
use self::pipes::{Pipes, COLOR, DEPTH};
use super::cpu::{Mem, Watch, VRAM_BASE, VRAM_SIZE};
use super::ge::tex::{Image, Level};
use super::ge::{expand, pack};
use super::raster::{Raster, State};
use crate::gpu_view::GpuView;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Programmes : 0 ordinaire, 1 toujours celui du réglage, 2 toujours le général.
    pub mode: u8,
    /// Sans deuxième sortie de mélange (essai du repli).
    pub no_dual: bool,
    /// Sans mélange calculé par le programme (copies de l'image) : tout au mélange du matériel.
    pub no_exact: bool,
    /// Essais : faute volontaire.
    pub fault: u32,
}

impl Opts {
    /// PSP_GPU_API (vulkan, dx12), PSP_GPU_OPTS (spec, uber, nodual, noexact).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("PSP_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        for w in std::env::var("PSP_GPU_OPTS").unwrap_or_default().split(',') {
            match w {
                "spec" => o.mode = 1,
                "uber" => o.mode = 2,
                "nodual" => o.no_dual = true,
                "noexact" => o.no_exact = true,
                _ => {}
            }
        }
        o
    }
}

/// Ligne de mesure ou d'erreur : journal d'Android (étiquette romcloud-emu), sortie d'erreur ailleurs.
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

/// Image ou profondeur tenue sur le processeur graphique.
pub(crate) struct Surf {
    pub depth: bool,
    /// Décalage dans la mémoire vidéo, pixels par ligne en mémoire, format de couleur.
    pub addr: u32,
    pub stride: u32,
    pub fmt: u32,
    /// Taille en pixels de la console.
    pub w: u32,
    pub h: u32,
    pub tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// Profondeur seule (lecture par les programmes).
    pub zview: Option<wgpu::TextureView>,
    /// Copie de l'image pour s'en servir de texture pendant qu'on y dessine.
    pub copy: Option<wgpu::TextureView>,
    pub copy_tex: Option<wgpu::Texture>,
    /// Le contenu de la texture est défini.
    pub valid: bool,
    /// Rectangle plus récent ici qu'en mémoire (x0, y0, x1, y1 exclus).
    pub dirty: Option<[u32; 4]>,
    /// Date du dernier dessin ou de la dernière remise à jour.
    pub age: u64,
    /// Somme de la zone en mémoire quand elle égalait la texture.
    pub mem_hash: u64,
    /// L'alpha de l'image est à jour (sinon : le stencil de `stencil_in` fait foi).
    pub alpha_ok: bool,
    /// Profondeur dont le stencil est le reflet de l'alpha de cette image.
    pub stencil_in: Option<usize>,
    pub version: u64,
    /// Dernière image où l'on y a dessiné.
    pub drawn: u64,
    /// Petites écritures du programme (décalage dans la surface, octets) à reporter ici depuis la mémoire.
    pub patches: Vec<(u32, u32)>,
    /// Groupes de liaison comme texture : au plus proche, bilinéaire, puis de même pour la copie.
    pub bg: [Option<(wgpu::BindGroup, u32)>; 4],
}

impl Surf {
    pub fn bpp(&self) -> u32 {
        if self.depth || self.fmt != 3 {
            2
        } else {
            4
        }
    }
    pub fn pitch(&self) -> u32 {
        self.stride * self.bpp()
    }
    /// Colonnes et lignes présentes en mémoire.
    pub fn cols(&self) -> u32 {
        self.w.min(self.stride)
    }
    pub fn rows(&self) -> u32 {
        self.h.min((VRAM_SIZE - self.addr) / self.pitch().max(1))
    }
    pub fn range(&self) -> (u32, u32) {
        (self.addr, self.addr + self.rows() * self.pitch())
    }
    pub fn dirty_range(&self) -> Option<(u32, u32)> {
        let [x0, y0, x1, y1] = self.dirty?;
        let (x1, y1) = (x1.min(self.cols()), y1.min(self.rows()));
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some((self.addr + y0 * self.pitch() + x0 * self.bpp(), self.addr + (y1 - 1) * self.pitch() + x1 * self.bpp()))
    }
    /// Le rectangle plus récent ici touche-t-il les octets [r.0, r.1) ? Exact : les colonnes hors du rectangle
    /// (bande de droite d'une image de 512 colonnes, où des jeux rangent des palettes) ne comptent pas.
    pub fn dirty_hits(&self, r: (u32, u32)) -> bool {
        self.dirty.is_some_and(|d| self.rect_hits(d, r))
    }
    /// De même pour un rectangle quelconque de l'image.
    pub fn rect_hits(&self, [x0, y0, x1, y1]: [u32; 4], r: (u32, u32)) -> bool {
        let (x1, y1) = (x1.min(self.cols()), y1.min(self.rows()));
        if x0 >= x1 || y0 >= y1 || r.1 <= self.addr {
            return false;
        }
        let (pitch, bpp) = (self.pitch(), self.bpp());
        let a = r.0.max(self.addr) - self.addr;
        let b = r.1 - self.addr;
        let (ya, yb) = ((a / pitch).max(y0), ((b - 1) / pitch).min(y1 - 1));
        (ya..=yb.min(ya.saturating_add(2))).any(|y| {
            let row = (y * pitch + x0 * bpp, y * pitch + x1 * bpp);
            a < row.1 && row.0 < b
        }) || yb > ya.saturating_add(2)
    }
    /// Même disposition en mémoire : un recouvrement a un sens pixel par pixel.
    pub fn compat(&self, o: &Surf) -> bool {
        self.bpp() == o.bpp() && self.pitch() == o.pitch()
    }
}

/// Trace des synchronisations (PSP_GPU_DEBUG).
pub(crate) fn dbg(f: impl FnOnce() -> String) {
    if dbg_on() {
        eprintln!("GPU {}", f());
    }
}
/// Image en cours (pour la trace d'une seule image : PSP_GPU_DEBUG=numéro, 0 pour toutes).
pub(crate) static DBG_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) fn dbg_on() -> bool {
    static ON: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    match *ON.get_or_init(|| std::env::var("PSP_GPU_DEBUG").ok().and_then(|v| v.parse().ok())) {
        None => false,
        Some(0) => true,
        Some(n) => DBG_FRAME.load(std::sync::atomic::Ordering::Relaxed) >= n,
    }
}

fn hit(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Texture décodée envoyée.
struct GTex {
    _img: Arc<Image>,
    view: wgpu::TextureView,
    levels: u32,
    bg: [Option<(wgpu::BindGroup, u32)>; 8],
    used: u64,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub passes: u64,
    pub draws: u64,
    pub prims: u64,
    pub submits: u64,
    pub downloads: u64,
    pub uploads: u64,
    pub soft: u64,
    pub a2s: u64,
    pub s2a: u64,
    pub copies: u64,
    pub clears: u64,
    pub textures: u64,
    pub hooks: u64,
    pub patches: u64,
    pub time: f64,
    pub t_wait: f64,
}

pub struct Gpu {
    pub(crate) instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    pub(crate) adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub name: String,
    pub(crate) dual: bool,
    pub(crate) o: Opts,
    pub k: u32,
    pub max_k: u32,
    pub(crate) mem: Mem,
    watch: Box<Watch>,
    pub(crate) surfs: Vec<Surf>,
    pub(crate) pass: Option<Pass>,
    pub(crate) seq: u64,
    pub(crate) frame_no: u64,
    // Envoi
    pub(crate) enc: Option<wgpu::CommandEncoder>,
    pub(crate) verts: Vec<u8>,
    pub(crate) unis: Vec<u8>,
    pub(crate) vbuf: wgpu::Buffer,
    pub(crate) ubuf: wgpu::Buffer,
    pub(crate) ualign: usize,
    pub(crate) bgl0: wgpu::BindGroupLayout,
    pub(crate) bgl1: wgpu::BindGroupLayout,
    pub(crate) ubgl: wgpu::BindGroupLayout,
    cbgl: wgpu::BindGroupLayout,
    pub(crate) ubg: wgpu::BindGroup,
    pub(crate) pipes: Pipes,
    pub(crate) samplers: Vec<wgpu::Sampler>,
    pub(crate) white: (wgpu::BindGroup, u32),
    /// Copies encore permises dans l'image pour le mélange exact.
    pub(crate) exact_left: u32,
    /// Commande de tracé revenue au mélange du matériel.
    pub(crate) hw_blend_cmd: u64,
    pub(crate) dummy: wgpu::TextureView,
    pub(crate) dummy_u: wgpu::TextureView,
    dummy_z: wgpu::TextureView,
    pub(crate) next_id: u32,
    texs: HashMap<usize, GTex>,
    fb_images: HashMap<(u32, u32, u32, u32, u32), Arc<Image>>,
    /// Profondeurs de passage (passes sans profondeur), par taille.
    pub(crate) scratch: HashMap<(u32, u32), wgpu::TextureView>,
    /// Textures d'envoi de la mémoire : libres, puis prises depuis le dernier envoi.
    staging: Vec<(u32, u32, bool, wgpu::Texture, wgpu::TextureView)>,
    staging_used: Vec<(u32, u32, bool, wgpu::Texture, wgpu::TextureView)>,
    pub(crate) util: Util,
    read_pipe: wgpu::ComputePipeline,
    show_pipe: wgpu::ComputePipeline,
    storage: Option<(wgpu::Buffer, u64)>,
    readback: Option<(wgpu::Buffer, u64)>,
    // Repli logiciel
    pub(crate) soft: Raster,
    pub(crate) soft_pending: bool,
    pub(crate) soft_target: Option<Arc<State>>,
    view: Option<Arc<GpuView>>,
    shown: Option<(usize, u64)>,
    pub stats: Stats,
    /// Cause de la dernière demande de mémoire (trace).
    pub why: &'static str,
}

/// Programmes fixes : envoi de la mémoire, alpha ↔ stencil.
pub(crate) struct Util {
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    fixed: crate::gpu_cache::Shared,
    pub up_color: wgpu::RenderPipeline,
    pub up_depth: wgpu::RenderPipeline,
    pub a2s: Vec<wgpu::RenderPipeline>,
    pub s2a: Vec<wgpu::RenderPipeline>,
}

fn texture(d: &wgpu::Device, w: u32, h: u32, mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor { label: Some("ge"), size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 }, mip_level_count: mips, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[], texture_binding_view_dimension: None })
}

unsafe fn hook(data: *mut u8, off: u32, n: u32, kind: u8) {
    // SAFETY : `data` est le `Gpu` de la machine, appelé depuis son fil.
    let g = unsafe { &mut *(data as *mut Gpu) };
    g.stats.hooks += 1;
    g.why = "programme";
    dbg(|| format!("accès {off:06x} + {n}, genre {kind}"));
    g.soft_flush();
    g.need(VRAM_BASE + off, n, kind);
}

fn util_pipe(d: &wgpu::Device, fixed: &crate::gpu_cache::Shared, module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, fs: &str, color: Option<(wgpu::ColorWrites, Option<wgpu::BlendState>)>, depth: wgpu::DepthStencilState) -> wgpu::RenderPipeline {
    let targets = color.map(|(write_mask, blend)| [Some(wgpu::ColorTargetState { format: COLOR, blend, write_mask })]);
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: Some(depth),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: match &targets {
                Some(t) => t,
                None => &[],
            },
        }),
        multiview_mask: None,
        cache: crate::gpu_cache::of(fixed),
    })
}

impl Util {
    fn pipe(&self, d: &wgpu::Device, fs: &str, color: Option<(wgpu::ColorWrites, Option<wgpu::BlendState>)>, depth: wgpu::DepthStencilState) -> wgpu::RenderPipeline {
        util_pipe(d, &self.fixed, &self.module, &self.layout, fs, color, depth)
    }
    /// Programmes des synchronisations, faits à la première demande.
    pub fn sync_pipes(&mut self, d: &wgpu::Device) {
        if !self.a2s.is_empty() {
            return;
        }
        use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as Op, CompareFunction as Cmp, StencilOperation as S};
        let face = |compare, pass_op| wgpu::StencilFaceState { compare, fail_op: S::Keep, depth_fail_op: S::Keep, pass_op };
        let ds = |f: wgpu::StencilFaceState, read_mask, write_mask| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(false), depth_compare: Some(Cmp::Always), stencil: wgpu::StencilState { front: f, back: f, read_mask, write_mask }, bias: Default::default() };
        for b in 0..8 {
            let p = self.pipe(d, "a2s", None, ds(face(Cmp::Always, S::Replace), 0xFF, 1 << b));
            self.a2s.push(p);
        }
        let p = self.pipe(d, "s2a", Some((wgpu::ColorWrites::ALPHA, None)), ds(face(Cmp::Always, S::Keep), 0, 0));
        self.s2a.push(p);
        let add = wgpu::BlendState { color: C { src_factor: F::One, dst_factor: F::Zero, operation: Op::Add }, alpha: C { src_factor: F::One, dst_factor: F::One, operation: Op::Add } };
        for b in 0..8 {
            let p = self.pipe(d, "s2a", Some((wgpu::ColorWrites::ALPHA, Some(add))), ds(face(Cmp::Equal, S::Keep), 1 << b, 0));
            self.s2a.push(p);
        }
    }
}

impl Gpu {
    /// Err (avec la raison) si aucun processeur graphique utilisable.
    pub fn new(mem: Mem, dir: Option<&std::path::Path>, o: &Opts) -> Result<Box<Gpu>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match o.api {
            1 => wgpu::Backends::VULKAN,
            2 => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        // Essais : contrôles de l'API (couche de validation si elle est installée).
        if std::env::var_os("PSP_GPU_CHECK").is_some() {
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
        let f = adapter.features();
        let want = |x: wgpu::Features| if f.contains(x) { x } else { wgpu::Features::empty() };
        let features = want(wgpu::Features::PIPELINE_CACHE) | if o.no_dual { wgpu::Features::empty() } else { want(wgpu::Features::DUAL_SOURCE_BLENDING) };
        let limits = adapter.limits();
        if limits.max_texture_dimension_2d < 2048 {
            return Err("processeur graphique trop limité".into());
        }
        let ualign = shader::UNI.next_multiple_of(limits.min_uniform_buffer_offset_alignment.max(16) as usize);
        let max_k = (limits.max_texture_dimension_2d / 512).clamp(1, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("ge"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("ge, processeur graphique : {e}"))));
        let dual = features.contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let fixed = crate::gpu_cache::open(&device, &info, dir, "ge");
        let d = &device;
        let uni = |visibility, size: u64| wgpu::BindGroupLayoutEntry { binding: 0, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) }, count: None };
        let tex = |binding, visibility, sample_type| wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let cs = wgpu::ShaderStages::COMPUTE;
        let bgl0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ge réglage"), entries: &[uni(vf, shader::UNI as u64)] });
        let bgl1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ge texture"),
            entries: &[tex(0, fr, float), wgpu::BindGroupLayoutEntry { binding: 1, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }],
        });
        let ubgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ge copies"), entries: &[uni(fr, 16), tex(1, fr, float), tex(2, fr, wgpu::TextureSampleType::Uint)] });
        let cbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ge calcul"),
            entries: &[
                uni(cs, 32),
                tex(1, cs, float),
                tex(2, cs, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl0), Some(&bgl1), Some(&bgl1)], ..Default::default() });
        let upl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&ubgl)], ..Default::default() });
        let cpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&cbgl)], ..Default::default() });
        let um = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ge copies"), source: wgpu::ShaderSource::Wgsl(shader::UTIL.into()) });
        let cm = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ge calcul"), source: wgpu::ShaderSource::Wgsl(shader::CALC.into()) });
        let comp = |e: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&cpl), module: &cm, entry_point: Some(e), compilation_options: Default::default(), cache: crate::gpu_cache::of(&fixed) });
        let (read_pipe, show_pipe) = (comp("read"), comp("show"));
        let plain = |write: bool| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() };
        let up_color = util_pipe(d, &fixed, &um, &upl, "up_color", Some((wgpu::ColorWrites::ALL, None)), plain(false));
        let up_depth = util_pipe(d, &fixed, &um, &upl, "up_depth", Some((wgpu::ColorWrites::empty(), None)), plain(true));
        let util = Util { module: um, layout: upl, fixed: fixed.clone(), up_color, up_depth, a2s: Vec::new(), s2a: Vec::new() };
        let am = |c: bool| if c { wgpu::AddressMode::ClampToEdge } else { wgpu::AddressMode::Repeat };
        let samplers: Vec<wgpu::Sampler> = (0..8u32)
            .map(|i| {
                let f = if i & 1 != 0 { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
                d.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: am(i & 2 != 0), address_mode_v: am(i & 4 != 0), mag_filter: f, min_filter: f, mipmap_filter: wgpu::MipmapFilterMode::Nearest, ..Default::default() })
            })
            .collect();
        let wt = texture(d, 1, 1, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &wt, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, &[255; 4], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: None }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        let dummy = wt.create_view(&Default::default());
        let white = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&dummy) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&samplers[0]) }] });
        let dummy_u = texture(d, 1, 1, 1, wgpu::TextureFormat::R16Uint, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let dummy_z = texture(d, 1, 1, 1, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let vbuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("ge sommets"), size: 4 << 20, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ubuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("ge réglages"), size: 1 << 20, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ubg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl0, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ubuf, offset: 0, size: wgpu::BufferSize::new(shader::UNI as u64) }) }] });
        let pipes = Pipes::new(d, &info, pl, features.contains(wgpu::Features::PIPELINE_CACHE), dir, dual);
        let name = format!("{} ({:?}, {} {})", info.name, info.backend, info.driver, info.driver_info);
        let mut soft = Raster::new(mem);
        soft.virt = false;
        let mut g = Box::new(Gpu {
            instance,
            fixed,
            adapter,
            device,
            queue,
            name,
            dual,
            o: *o,
            k: 1,
            max_k,
            mem,
            watch: Box::new(Watch { pages: [0; (VRAM_SIZE >> 12) as usize], hook, data: std::ptr::null_mut() }),
            surfs: Vec::new(),
            pass: None,
            seq: 1,
            frame_no: 0,
            enc: None,
            verts: Vec::new(),
            unis: Vec::new(),
            vbuf,
            ubuf,
            ualign,
            bgl0,
            bgl1,
            ubgl,
            cbgl,
            ubg,
            pipes,
            samplers,
            white: (white, 0),
            exact_left: 32,
            hw_blend_cmd: u64::MAX,
            dummy,
            dummy_u,
            dummy_z,
            next_id: 1,
            texs: HashMap::new(),
            fb_images: HashMap::new(),
            scratch: HashMap::new(),
            staging: Vec::new(),
            staging_used: Vec::new(),
            util,
            read_pipe,
            show_pipe,
            storage: None,
            readback: None,
            soft,
            soft_pending: false,
            soft_target: None,
            view: None,
            shown: None,
            stats: Stats::default(),
            why: "",
        });
        g.watch.data = &mut *g as *mut Gpu as *mut u8;
        Ok(g)
    }

    /// À poser dans les `Mem` du processeur et du noyau.
    pub fn watch_ptr(&self) -> *const Watch {
        &*self.watch
    }

    #[inline]
    pub(crate) fn fault(&self, n: u32) -> bool {
        cfg!(test) && self.o.fault == n
    }

    // --- Envoi ---

    pub(crate) fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.enc.is_none() {
            self.enc = Some(self.device.create_command_encoder(&Default::default()));
        }
        self.enc.as_mut().unwrap()
    }
    /// Bloc d'uniformes ajouté ; rend son décalage.
    pub(crate) fn uniform(&mut self, d: &[u8]) -> u32 {
        let at = self.unis.len();
        self.unis.extend_from_slice(d);
        let n = self.unis.len().next_multiple_of(self.ualign);
        self.unis.resize(n, 0);
        at as u32
    }
    /// Place pour `v` octets de sommets et `u` d'uniformes dans l'envoi en cours (sinon : envoi d'abord).
    pub(crate) fn room(&mut self, v: usize, u: usize) {
        if self.verts.len() + v > self.vbuf.size() as usize || self.unis.len() + u + 4096 > self.ubuf.size() as usize {
            self.submit();
        }
        if v > self.vbuf.size() as usize {
            self.vbuf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ge sommets"), size: (v as u64).next_power_of_two(), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if u + 4096 > self.ubuf.size() as usize {
            self.ubuf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ge réglages"), size: (u as u64 + 4096).next_power_of_two(), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.ubg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl0, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(shader::UNI as u64) }) }] });
        }
    }
    /// Commandes encodées envoyées, avec leurs sommets et leurs réglages (une seule écriture de chaque).
    pub(crate) fn submit(&mut self) {
        let Some(enc) = self.enc.take() else { return };
        if !self.verts.is_empty() {
            self.queue.write_buffer(&self.vbuf, 0, &self.verts);
        }
        if !self.unis.is_empty() {
            self.queue.write_buffer(&self.ubuf, 0, &self.unis);
        }
        self.queue.submit([enc.finish()]);
        self.verts.clear();
        self.unis.clear();
        self.staging.append(&mut self.staging_used);
        self.stats.submits += 1;
    }

    // --- Surfaces ---

    /// Image de couleur à cette adresse (créée au besoin, sans texture encore).
    pub(crate) fn color_surf(&mut self, addr: u32, stride: u32, fmt: u32) -> usize {
        if let Some(i) = self.surfs.iter().position(|s| !s.depth && s.addr == addr && s.stride == stride && s.fmt == fmt) {
            return i;
        }
        self.surfs.push(Surf { depth: false, addr, stride, fmt, w: stride, h: 0, tex: None, zview: None, copy: None, copy_tex: None, valid: false, dirty: None, age: 0, mem_hash: 0, alpha_ok: true, stencil_in: None, version: 0, drawn: 0, patches: Vec::new(), bg: Default::default() });
        self.surfs.len() - 1
    }
    /// Profondeur à cette adresse, de la taille de l'image qu'elle accompagne.
    pub(crate) fn depth_surf(&mut self, addr: u32, stride: u32, w: u32, h: u32) -> usize {
        if let Some(i) = self.surfs.iter().position(|s| s.depth && s.addr == addr && s.stride == stride && s.w == w && s.h == h) {
            return i;
        }
        let mut s = Surf { depth: true, addr, stride, fmt: 4, w, h, tex: None, zview: None, copy: None, copy_tex: None, valid: false, dirty: None, age: 0, mem_hash: 0, alpha_ok: true, stencil_in: None, version: 0, drawn: 0, patches: Vec::new(), bg: Default::default() };
        self.alloc(&mut s);
        self.surfs.push(s);
        self.surfs.len() - 1
    }
    fn alloc(&self, s: &mut Surf) {
        let u = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let (w, h) = (s.w * self.k, s.h * self.k);
        if s.depth {
            let t = texture(&self.device, w, h, 1, DEPTH, u);
            s.zview = Some(t.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() }));
            let v = t.create_view(&Default::default());
            s.tex = Some((t, v));
        } else {
            let t = texture(&self.device, w, h, 1, COLOR, u | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST);
            let v = t.create_view(&Default::default());
            s.tex = Some((t, v));
        }
        s.copy = None;
        s.copy_tex = None;
        s.bg = Default::default();
        s.valid = false;
    }
    /// Image portée à `h` lignes : son contenu passe par la mémoire.
    pub(crate) fn grow(&mut self, i: usize, h: u32) {
        if self.surfs[i].tex.is_some() && self.surfs[i].h >= h {
            return;
        }
        if !self.surfs[i].alpha_ok {
            self.fix_alpha(i);
        }
        if self.surfs[i].dirty.is_some() {
            self.why = "agrandissement";
            self.materialize(vec![i]);
        }
        let mut s = std::mem::replace(&mut self.surfs[i], Surf { depth: false, addr: 0, stride: 1, fmt: 0, w: 0, h: 0, tex: None, zview: None, copy: None, copy_tex: None, valid: false, dirty: None, age: 0, mem_hash: 0, alpha_ok: true, stencil_in: None, version: 0, drawn: 0, patches: Vec::new(), bg: Default::default() });
        s.h = s.h.max(h);
        s.stencil_in = None;
        self.alloc(&mut s);
        self.surfs[i] = s;
        self.shown = None;
    }
    /// Profondeur de passage de la taille de l'image `c`.
    pub(crate) fn scratch_view(&mut self, w: u32, h: u32) -> wgpu::TextureView {
        let key = (w * self.k, h * self.k);
        if let Some(v) = self.scratch.get(&key) {
            return v.clone();
        }
        let v = texture(&self.device, key.0, key.1, 1, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        self.scratch.insert(key, v.clone());
        v
    }

    fn zone_hash(&self, i: usize) -> u64 {
        let (a, b) = self.surfs[i].range();
        crate::jit::hash_mem(self.mem.slice(VRAM_BASE + a, b - a))
    }

    /// Pages surveillées : zones plus récentes ici qu'en mémoire, et zones de la passe en cours.
    pub(crate) fn rewatch(&mut self) {
        let mut pages = [0u8; (VRAM_SIZE >> 12) as usize];
        let mut mark = |r: (u32, u32)| {
            if r.1 > r.0 {
                for p in r.0 >> 12..=(r.1 - 1).min(VRAM_SIZE - 1) >> 12 {
                    pages[p as usize] = 1;
                }
            }
        };
        for s in &self.surfs {
            if s.dirty.is_some() {
                mark(s.range());
            }
        }
        if let Some(p) = &self.pass {
            for r in p.zones(&self.surfs) {
                mark(r);
            }
        }
        self.watch.pages = pages;
    }

    /// Octets de [addr, addr + n) à jour en mémoire : quelqu'un va les lire.
    pub fn need_mem(&mut self, addr: u32, n: u32) {
        self.need(addr, n, 0);
    }
    /// De même avant une écriture : toute surface dont la zone est touchée revient en entier (la mémoire y fera
    /// foi, et la surface sera renvoyée ici avant de resservir).
    pub fn need_write(&mut self, addr: u32, n: u32) {
        self.need(addr, n, 1);
    }
    /// `kind` : 0 lecture, 1 lecture ou écriture, 2 écriture d'exactement ces octets.
    fn need(&mut self, addr: u32, n: u32, kind: u8) {
        let write = kind != 0;
        let a = addr & 0x3FFF_FFFF;
        if a.wrapping_sub(VRAM_BASE) >= 0x80_0000 || n == 0 {
            return;
        }
        if !write && self.fault(18) {
            return;
        }
        let o = a & (VRAM_SIZE - 1);
        let r = (o, o.saturating_add(n));
        if self.pass.as_ref().is_some_and(|p| if write { p.zones(&self.surfs).iter().any(|z| hit(*z, r)) } else { p.hits(&self.surfs, r) }) {
            self.end_pass();
        }
        let mut list: Vec<usize> = (0..self.surfs.len()).filter(|&i| if write { self.surfs[i].dirty.is_some() && hit(self.surfs[i].range(), r) } else { self.surfs[i].dirty_hits(r) }).collect();
        if kind == 2 {
            // Écriture pure du programme, en pixels entiers, dans une image plus récente ici (Ridge Racer 2 marque
            // le début de son image à chaque trame) : rien n'est relu ; les pixels écrits seront reportés ici
            // avant que l'image ne resserve.
            list.retain(|&i| {
                let s = &mut self.surfs[i];
                if s.depth || s.tex.is_none() || s.patches.len() >= 16 || r.0 < s.addr || r.1 > s.range().1 {
                    return true;
                }
                let (a, bpp) = (r.0 - s.addr, s.bpp());
                if a % bpp != 0 || n % bpp != 0 {
                    return true;
                }
                s.patches.push((a, n));
                false
            });
        }
        if !list.is_empty() {
            self.materialize(list);
        }
    }

    /// La mémoire va être récrite : `rows` lignes de `row` octets, espacées de `pitch`. Les surfaces entièrement
    /// couvertes sont oubliées sans relecture ; les autres reviennent d'abord en mémoire.
    pub fn mem_write(&mut self, addr: u32, pitch: u32, row: u32, rows: u32) {
        let a = addr & 0x3FFF_FFFF;
        if a.wrapping_sub(VRAM_BASE) >= 0x80_0000 || rows == 0 || row == 0 {
            return;
        }
        if self.fault(19) {
            return;
        }
        let o = a & (VRAM_SIZE - 1);
        let r = (o, o + (rows - 1) * pitch + row);
        if self.pass.as_ref().is_some_and(|p| p.zones(&self.surfs).iter().any(|z| hit(*z, r))) {
            self.end_pass();
        }
        for i in 0..self.surfs.len() {
            let s = &self.surfs[i];
            let Some([x0, y0, x1, y1]) = s.dirty else { continue };
            if !hit(s.range(), r) {
                continue;
            }
            // Rectangle sale entièrement dans les lignes récrites ?
            let covered = s.pitch() == pitch && s.addr >= o && {
                let (dy, dx) = ((s.addr - o) / pitch, (s.addr - o) % pitch);
                dy + y1.min(s.rows()) <= rows && dx + x1.min(s.cols()) * s.bpp() <= row && { let _ = (x0, y0); true }
            };
            if covered || self.fault(17) {
                let s = &mut self.surfs[i];
                s.dirty = None;
                s.valid = false;
                s.alpha_ok = true;
                s.stencil_in = None;
                s.patches.clear();
            } else {
                self.materialize(vec![i]);
            }
        }
        self.rewatch();
    }

    /// Surfaces ramenées en mémoire, de la plus ancienne à la plus récente.
    pub(crate) fn materialize(&mut self, mut list: Vec<usize>) {
        // Les surfaces compatibles plus anciennes qui recouvrent ce qui revient reviennent avec (et d'abord) :
        // relues seules plus tard, elles écraseraient en mémoire un contenu plus récent qu'elles.
        let mut k = 0;
        while k < list.len() && !self.fault(27) {
            let i = list[k];
            k += 1;
            let Some(r) = self.surfs[i].dirty_range() else { continue };
            for y in 0..self.surfs.len() {
                if !list.contains(&y) && self.surfs[y].age < self.surfs[i].age && self.surfs[y].compat(&self.surfs[i]) && self.surfs[y].dirty_range().is_some_and(|d| hit(d, r)) {
                    list.push(y);
                }
            }
        }
        list.sort_by_key(|&i| self.surfs[i].age);
        for &i in &list {
            self.apply_patches(i);
            if !self.surfs[i].depth && !self.surfs[i].alpha_ok {
                self.fix_alpha(i);
            }
            self.download(i);
            // Somme prise aussitôt : une surface plus récente écrite ensuite par-dessus la fera renvoyer.
            self.surfs[i].mem_hash = self.zone_hash(i);
        }
        self.rewatch();
    }

    fn calc(&mut self, pipe: wgpu::ComputePipeline, p: [u32; 8], a: &wgpu::TextureView, z: &wgpu::TextureView, out: &wgpu::Buffer, w: u32, h: u32) {
        self.room(0, 256);
        let off = self.uniform(bytemuck::cast_slice(&p));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.cbgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(32) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(z) },
                wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
            ],
        });
        let mut q = self.encoder().begin_compute_pass(&Default::default());
        q.set_pipeline(&pipe);
        q.set_bind_group(0, &bg, &[off]);
        q.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    /// Pixels (de la console) du rectangle (x, y, largeur, hauteur) d'une texture, relus : tout ce qui est encodé
    /// est envoyé, puis attendu.
    fn read(&mut self, cv: &wgpu::TextureView, zv: &wgpu::TextureView, depth: bool, r: [u32; 4]) -> Vec<u32> {
        let (w, h) = (r[2], r[3]);
        let bytes = (w * h) as u64 * 4;
        if self.storage.as_ref().is_none_or(|b| b.1 < bytes) {
            let n = bytes.next_power_of_two().max(1 << 20);
            self.storage = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ge lecture"), size: n, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }), n));
            self.readback = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ge lecture"), size: n, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), n));
        }
        let (st, rb) = (self.storage.as_ref().unwrap().0.clone(), self.readback.as_ref().unwrap().0.clone());
        self.calc(self.read_pipe.clone(), [r[0], r[1], w, h, self.k, depth as u32, 0, 0], cv, zv, &st, w, h);
        self.encoder().copy_buffer_to_buffer(&st, 0, &rb, 0, bytes);
        self.submit();
        let sl = rb.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = match sl.get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; (w * h) as usize],
        };
        rb.unmap();
        out
    }

    /// Contrôle (essais, mise au point) : le stencil qui reflète l'alpha de l'image `c` lui est-il égal ? Rend le
    /// nombre de pixels différents et le premier (x, y, alpha, stencil).
    pub fn mirror_errors(&mut self, c: usize) -> Option<(u32, [u32; 4])> {
        let d = self.surfs[c].stencil_in?;
        if !self.surfs[c].alpha_ok || self.surfs[c].tex.is_none() {
            return None;
        }
        self.end_pass();
        self.util.sync_pipes(&self.device);
        let (w, h) = (self.surfs[c].w, self.surfs[c].h);
        let t = texture(&self.device, w * self.k, h * self.k, 1, COLOR, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let tv = t.create_view(&Default::default());
        let dv = self.surfs[d].tex.as_ref().unwrap().1.clone();
        let bg = self.util_group(&self.dummy.clone(), None);
        let offs: Vec<u32> = (0..8).map(|b| self.util_params([1.0, 0.0, (1u32 << b) as f32 / 255.0, 0.0])).collect();
        let pipes = self.util.s2a.clone();
        {
            let mut p = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &tv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }) }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for b in 0..8usize {
                p.set_pipeline(&pipes[b + 1]);
                p.set_bind_group(0, &bg, &[offs[b]]);
                p.set_stencil_reference(1 << b);
                p.draw(0..3, 0..1);
            }
        }
        let z = self.dummy_z.clone();
        let sten = self.read(&tv, &z, false, [0, 0, w, h]);
        let cv = self.surfs[c].tex.as_ref().unwrap().1.clone();
        let col = self.read(&cv, &z, false, [0, 0, w, h]);
        let mut n = 0;
        let mut first = [0; 4];
        for (i, (a, b)) in col.iter().zip(&sten).enumerate() {
            if a >> 24 != b >> 24 {
                if n == 0 {
                    first = [i as u32 % w, i as u32 / w, a >> 24, b >> 24];
                }
                n += 1;
            }
        }
        Some((n, first))
    }

    /// De même pour la surface `c` si elle existe et a un reflet.
    pub fn mirror_check(&mut self, c: usize) -> Option<(u32, [u32; 4])> {
        if c >= self.surfs.len() || self.surfs[c].depth {
            return None;
        }
        self.soft_flush();
        self.end_pass();
        self.mirror_errors(c)
    }

    /// Rectangle sale de la surface écrit en mémoire.
    fn download(&mut self, i: usize) {
        dbg(|| format!("download {i} dirty {:?} depth {} {:06x}/{} cause {} image {}", self.surfs[i].dirty, self.surfs[i].depth, self.surfs[i].addr, self.surfs[i].stride, self.why, self.frame_no));
        let s = &self.surfs[i];
        let Some([x0, y0, x1, y1]) = s.dirty else { return };
        let (x1, y1) = (x1.min(s.cols()), y1.min(s.rows()));
        if s.tex.is_none() || x0 >= x1 || y0 >= y1 {
            self.surfs[i].dirty = None;
            return;
        }
        let t0 = std::time::Instant::now();
        let (w, h) = (x1 - x0, y1 - y0 - (self.fault(21) && y1 - y0 > 1) as u32);
        let s = &self.surfs[i];
        let depth = s.depth;
        let (cv, zv) = if depth { (self.dummy.clone(), s.zview.clone().unwrap()) } else { (s.tex.as_ref().unwrap().1.clone(), self.dummy_z.clone()) };
        let px = self.read(&cv, &zv, depth, [x0, y0, w, h]);
        let s = &self.surfs[i];
        let (base, pitch, fmt) = (VRAM_BASE + s.addr, s.pitch(), s.fmt);
        {
            for y in 0..h {
                let src = &px[(y * w) as usize..((y + 1) * w) as usize];
                let bpp = if depth || fmt != 3 { 2 } else { 4 };
                let dst = self.mem.slice(base + (y0 + y) * pitch + x0 * bpp, w * bpp);
                if depth {
                    for (d, c) in dst.chunks_exact_mut(2).zip(src) {
                        d.copy_from_slice(&(*c as u16).to_le_bytes());
                    }
                } else if fmt == 3 {
                    for (d, c) in dst.chunks_exact_mut(4).zip(src) {
                        d.copy_from_slice(&c.to_le_bytes());
                    }
                } else {
                    for (d, c) in dst.chunks_exact_mut(2).zip(src) {
                        d.copy_from_slice(&(pack(*c, fmt) as u16).to_le_bytes());
                    }
                }
            }
        }
        self.surfs[i].dirty = None;
        self.stats.downloads += 1;
        self.stats.t_wait += t0.elapsed().as_secs_f64();
    }

    /// Texture d'envoi remplie avec la zone de la surface en mémoire.
    pub(crate) fn stage(&mut self, i: usize) -> wgpu::TextureView {
        dbg(|| format!("upload {i} depth {}", self.surfs[i].depth));
        let s = &self.surfs[i];
        let (w, h, depth) = (s.w, s.h, s.depth);
        let at = self.staging.iter().position(|t| t.0 == w && t.1 == h && t.2 == depth);
        let t = match at {
            Some(k) => self.staging.swap_remove(k),
            None => {
                let x = texture(&self.device, w, h, 1, if depth { wgpu::TextureFormat::R16Uint } else { COLOR }, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
                let v = x.create_view(&Default::default());
                (w, h, depth, x, v)
            }
        };
        let (cols, rows, pitch, fmt, base) = (s.cols(), s.rows(), s.pitch(), s.fmt, VRAM_BASE + s.addr);
        let bytes = if depth { 2 } else { 4 };
        let mut data = vec![0u8; (w * h * bytes) as usize];
        for y in 0..rows {
            let src = self.mem.slice(base + y * pitch, cols * s.bpp());
            let dst = &mut data[(y * w * bytes) as usize..];
            if depth {
                dst[..src.len()].copy_from_slice(src);
            } else if fmt == 3 {
                dst[..src.len()].copy_from_slice(src);
            } else {
                for (d, c) in dst.chunks_exact_mut(4).zip(src.chunks_exact(2)) {
                    d.copy_from_slice(&expand(u16::from_le_bytes([c[0], c[1]]) as u32, fmt).to_le_bytes());
                }
            }
        }
        self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &t.3, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, &data, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bytes), rows_per_image: None }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        let v = t.4.clone();
        self.staging_used.push(t);
        self.stats.uploads += 1;
        v
    }

    /// La surface doit-elle être renvoyée depuis la mémoire ? Les surfaces compatibles plus récentes qui la
    /// recouvrent reviennent d'abord en mémoire.
    pub(crate) fn refresh(&mut self, x: usize) -> bool {
        let (xr, xage) = (self.surfs[x].range(), self.surfs[x].age);
        let mut list: Vec<usize> = (0..self.surfs.len()).filter(|&y| y != x && self.surfs[y].age > xage && self.surfs[y].compat(&self.surfs[x]) && self.surfs[y].dirty_range().is_some_and(|d| hit(d, xr))).collect();
        if !list.is_empty() {
            if self.surfs[x].dirty.is_some() {
                list.push(x);
            }
            self.why = "recouvrement";
            dbg(|| format!("recouvrement de {x} ({:06x}/{} fmt {} h {}) par {:?}", self.surfs[x].addr, self.surfs[x].stride, self.surfs[x].fmt, self.surfs[x].h, list.iter().map(|&i| (i, self.surfs[i].addr, self.surfs[i].stride, self.surfs[i].fmt, self.surfs[i].depth, self.surfs[i].w, self.surfs[i].h)).collect::<Vec<_>>()));
            self.materialize(list);
        }
        let s = &self.surfs[x];
        if !s.valid {
            let h = self.zone_hash(x);
            let s = &mut self.surfs[x];
            s.mem_hash = h;
            // Ce qui était plus récent ici est perdu (texture refaite) : la mémoire fait foi.
            s.dirty = None;
            return true;
        }
        if s.dirty.is_none() {
            let h = self.zone_hash(x);
            if h != self.surfs[x].mem_hash && !self.fault(1) {
                self.surfs[x].mem_hash = h;
                return true;
            }
        }
        false
    }

    /// Écritures du programme en attente reportées dans l'image `i` : les pixels touchés sont renvoyés depuis la
    /// mémoire (le reste de l'image, plus récent ici, ne bouge pas).
    pub(crate) fn apply_patches(&mut self, i: usize) {
        if self.surfs[i].patches.is_empty() {
            return;
        }
        let patches = std::mem::take(&mut self.surfs[i].patches);
        if self.surfs[i].tex.is_none() || self.surfs[i].depth || self.fault(29) {
            return;
        }
        if !self.surfs[i].alpha_ok {
            self.fix_alpha(i);
        }
        if self.pass_busy(i) {
            self.reopen();
        }
        let s = &self.surfs[i];
        let (pitch, bpp, cols, rows, k) = (s.pitch(), s.bpp(), s.cols(), s.rows(), self.k);
        let st = self.stage(i);
        let (w, h) = (self.surfs[i].w, self.surfs[i].h);
        let z = self.scratch_view(w, h);
        let view = self.surfs[i].tex.as_ref().unwrap().1.clone();
        let bg = self.util_group(&st, None);
        let off = self.util_params([k as f32, 0.0, 0.0, 0.0]);
        let pipe = self.util.up_color.clone();
        let mut p = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &z, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }) }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bg, &[off]);
        for (a, n) in patches {
            if n == 0 {
                continue;
            }
            // Première ligne (depuis le premier pixel touché), lignes entières, dernière ligne (jusqu'au dernier).
            let (y0, y1) = (a / pitch, (a + n - 1) / pitch);
            let (xa, xb) = (a % pitch / bpp, (a + n - 1) % pitch / bpp + 1);
            let rects = if y0 == y1 { [(xa, xb, y0, y0 + 1), (0, 0, 0, 0), (0, 0, 0, 0)] } else { [(xa, cols, y0, y0 + 1), (0, cols, y0 + 1, y1), (0, xb, y1, y1 + 1)] };
            for (x0, x1, y0, y1) in rects {
                let (x1, y1) = (x1.min(cols), y1.min(rows));
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                p.set_scissor_rect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k);
                p.draw(0..3, 0..1);
            }
        }
        drop(p);
        let s = &mut self.surfs[i];
        s.version += 1;
        s.stencil_in = None;
        self.stats.patches += 1;
    }

    /// Image prête à servir hors de sa passe (texture, affichage) : renvoyée depuis la mémoire au besoin.
    pub(crate) fn ready(&mut self, c: usize) {
        if self.surfs[c].tex.is_none() {
            return;
        }
        self.apply_patches(c);
        // La passe en cours dessine dans la même mémoire, vue sous un autre format : elle passe d'abord (son image
        // devient la plus récente, et celle-ci sera refaite d'après elle).
        if let Some(pc) = self.pass.as_ref().map(|p| p.c) {
            if pc != c && self.pass_busy(c) && self.surfs[pc].compat(&self.surfs[c]) && hit(self.surfs[pc].range(), self.surfs[c].range()) && !self.fault(26) {
                self.reopen();
            }
        }
        if !self.surfs[c].alpha_ok {
            self.fix_alpha(c);
        }
        if self.refresh(c) {
            // Les tracés déjà enregistrés qui lisent cette image passent d'abord (ils la lisent telle qu'elle était).
            if self.pass_busy(c) && !self.fault(8) {
                self.reopen();
            }
            let st = self.stage(c);
            let (w, h) = (self.surfs[c].w, self.surfs[c].h);
            let z = self.scratch_view(w, h);
            let view = self.surfs[c].tex.as_ref().unwrap().1.clone();
            let bg = self.util_group(&st, None);
            let off = self.util_params([self.k as f32, 0.0, 0.0, 0.0]);
            let pipe = self.util.up_color.clone();
            let mut p = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &z, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }) }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(&pipe);
            p.set_bind_group(0, &bg, &[off]);
            p.draw(0..3, 0..1);
            drop(p);
            self.uploaded(c);
        }
    }
    /// Suites d'un envoi de la mémoire vers l'image `c`.
    pub(crate) fn uploaded(&mut self, c: usize) {
        self.seq += 1;
        let s = &mut self.surfs[c];
        s.valid = true;
        s.age = self.seq;
        s.version += 1;
        if !s.depth && !(cfg!(test) && self.o.fault == 22) {
            s.alpha_ok = true;
            s.stencil_in = None;
        }
    }

    pub(crate) fn util_params(&mut self, p: [f32; 4]) -> u32 {
        self.room(0, 256);
        self.uniform(bytemuck::cast_slice(&p))
    }
    pub(crate) fn util_group(&self, c: &wgpu::TextureView, z: Option<&wgpu::TextureView>) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ubgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(16) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(c) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(z.unwrap_or(&self.dummy_u)) },
            ],
        })
    }

    /// Stencil de la profondeur `d` refait d'après l'alpha de l'image `c` (qui devient son reflet).
    pub(crate) fn mirror(&mut self, c: usize, d: usize) {
        dbg(|| format!("mirror {c} {d} alpha_ok {}", self.surfs[c].alpha_ok));
        if !self.surfs[c].alpha_ok {
            self.fix_alpha(c);
        }
        self.claim(c, d);
        self.util.sync_pipes(&self.device);
        let cv = self.surfs[c].tex.as_ref().unwrap().1.clone();
        let dv = self.surfs[d].tex.as_ref().unwrap().1.clone();
        let bg = self.util_group(&cv, None);
        let offs: Vec<u32> = (0..8).map(|b| self.util_params([1.0, (1u32 << b) as f32, 0.0, 0.0])).collect();
        let pipes = self.util.a2s.clone();
        // La profondeur elle-même n'est pas touchée ; si son contenu n'est pas encore défini, il le sera
        // (envoi de la mémoire) avant de servir.
        let mut p = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }) }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_stencil_reference(0xFF);
        for b in 0..8 {
            p.set_pipeline(&pipes[b]);
            p.set_bind_group(0, &bg, &[offs[b]]);
            p.draw(0..3, 0..1);
        }
        drop(p);
        self.surfs[c].stencil_in = Some(d);
        self.stats.a2s += 1;
    }

    /// Le stencil de `d` va servir à l'image `c` : les autres images qui s'y reflétaient le quittent.
    pub(crate) fn claim(&mut self, c: usize, d: usize) {
        for o in 0..self.surfs.len() {
            if o != c && self.surfs[o].stencil_in == Some(d) {
                if !self.surfs[o].alpha_ok {
                    self.fix_alpha(o);
                }
                self.surfs[o].stencil_in = None;
            }
        }
    }

    /// Alpha de l'image `c` refait d'après son stencil.
    pub(crate) fn fix_alpha(&mut self, c: usize) {
        dbg(|| format!("fix_alpha {c} stencil_in {:?}", self.surfs[c].stencil_in));
        self.surfs[c].alpha_ok = true;
        let Some(d) = self.surfs[c].stencil_in else { return };
        if self.fault(2) {
            return;
        }
        self.util.sync_pipes(&self.device);
        let cv = self.surfs[c].tex.as_ref().unwrap().1.clone();
        let dv = self.surfs[d].tex.as_ref().unwrap().1.clone();
        let bg = self.util_group(&self.dummy.clone(), None);
        let mut offs = vec![self.util_params([1.0, 0.0, 0.0, 0.0])];
        for b in 0..8 {
            let o = self.util_params([1.0, 0.0, (1u32 << b) as f32 / 255.0, 0.0]);
            offs.push(o);
        }
        let pipes = self.util.s2a.clone();
        let mut p = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }) }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for b in 0..9usize {
            p.set_pipeline(&pipes[b]);
            p.set_bind_group(0, &bg, &[offs[b]]);
            if b > 0 {
                p.set_stencil_reference(1 << (b - 1));
            }
            p.draw(0..3, 0..1);
        }
        drop(p);
        self.surfs[c].version += 1;
        self.stats.s2a += 1;
    }

    // --- Textures ---

    /// Texture décodée prête : groupe de liaison avec le filtre demandé (bit 0 bilinéaire, 1 et 2 bords tenus).
    pub(crate) fn tex_group(&mut self, img: &Arc<Image>, sampler: usize) -> (wgpu::BindGroup, u32, u32) {
        let key = Arc::as_ptr(img) as usize;
        if !self.texs.contains_key(&key) {
            let l0 = &img.levels[0];
            let mut n = 1;
            while n < img.levels.len() && img.levels[n].w == (l0.w >> n).max(1) && img.levels[n].h == (l0.h >> n).max(1) && img.levels[n].px.len() == (img.levels[n].w * img.levels[n].h) as usize {
                n += 1;
            }
            let x = texture(&self.device, l0.w, l0.h, n as u32, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            for (i, l) in img.levels[..n].iter().enumerate() {
                self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &x, mip_level: i as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, bytemuck::cast_slice(&l.px), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(l.w * 4), rows_per_image: None }, wgpu::Extent3d { width: l.w, height: l.h, depth_or_array_layers: 1 });
            }
            self.stats.textures += 1;
            self.texs.insert(key, GTex { _img: img.clone(), view: x.create_view(&Default::default()), levels: n as u32, bg: Default::default(), used: 0 });
        }
        let frame = self.frame_no;
        let id = self.next_id;
        let t = self.texs.get_mut(&key).unwrap();
        t.used = frame;
        if t.bg[sampler].is_none() {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.samplers[sampler]) }] });
            t.bg[sampler] = Some((bg, id));
            self.next_id += 1;
        }
        let (bg, id) = t.bg[sampler].clone().unwrap();
        (bg, id, t.levels)
    }

    /// Image `s` comme texture ; `copy` : sa copie (on y dessine en ce moment).
    pub(crate) fn surf_group(&mut self, s: usize, linear: bool, copy: bool) -> (wgpu::BindGroup, u32) {
        let slot = linear as usize | (copy as usize) << 1;
        if self.surfs[s].bg[slot].is_none() {
            let su = &self.surfs[s];
            let view = if copy { su.copy.as_ref().unwrap() } else { &su.tex.as_ref().unwrap().1 };
            // Bords tenus : le bilinéaire ne sort pas de l'image.
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.samplers[6 | linear as usize]) }] });
            self.surfs[s].bg[slot] = Some((bg, self.next_id));
            self.next_id += 1;
        }
        self.surfs[s].bg[slot].clone().unwrap()
    }

    /// Copie de l'image `c` faite maintenant (texture d'elle-même).
    pub(crate) fn snapshot(&mut self, c: usize) {
        dbg(|| format!("snapshot {c}"));
        if self.surfs[c].copy.is_none() {
            let (w, h) = (self.surfs[c].w * self.k, self.surfs[c].h * self.k);
            let t = texture(&self.device, w, h, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            self.surfs[c].copy = Some(t.create_view(&Default::default()));
            self.surfs[c].copy_tex = Some(t);
            self.surfs[c].bg[2] = None;
            self.surfs[c].bg[3] = None;
        }
        let s = &self.surfs[c];
        let (src, dst) = (s.tex.as_ref().unwrap().0.clone(), s.copy_tex.clone().unwrap());
        let size = wgpu::Extent3d { width: s.w * self.k, height: s.h * self.k, depth_or_array_layers: 1 };
        let at = |texture| wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All };
        self.encoder().copy_texture_to_texture(at(&src), at(&dst), size);
        self.stats.copies += 1;
    }

    /// Texture à (addr, largeur de ligne, format) : image restée ici, si elle est plus récente que la mémoire ou
    /// dessinée depuis peu ? Rend alors une image sans pixels qui la désigne.
    pub fn surface_image(&mut self, addr: u32, stride: u32, fmt: u32, w: u32, h: u32) -> Option<Arc<Image>> {
        let a = addr & 0x3FFF_FFFF;
        if a.wrapping_sub(VRAM_BASE) >= 0x80_0000 || fmt > 3 {
            return None;
        }
        let o = a & (VRAM_SIZE - 1);
        let frame = self.frame_no;
        let i = self.surfs.iter().position(|s| {
            !s.depth && s.fmt == fmt && s.stride == stride && s.h > 0 && o >= s.addr && o < s.addr + s.h * s.pitch() && (o - s.addr) % s.bpp() == 0 && (s.dirty.is_some() || s.drawn + 3 >= frame || self.pass.as_ref().is_some_and(|p| std::ptr::eq(&self.surfs[p.c], s)))
        })?;
        let s = &self.surfs[i];
        let off = o - s.addr;
        let (oy, ox) = (off / s.pitch(), off % s.pitch() / s.bpp());
        let key = (i as u32, ox, oy, w, h);
        Some(self.fb_images.entry(key).or_insert_with(|| Arc::new(Image { levels: vec![Level { w, h, px: Vec::new() }], fb: Some((i as u32, ox, oy)) })).clone())
    }

    // --- Affichage ---

    /// Vue pour montrer les images sans les relire (créée à la première demande).
    pub fn view(&mut self) -> Arc<GpuView> {
        if self.view.is_none() {
            self.view = Some(Arc::new(GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone())));
        }
        self.view.clone().unwrap()
    }
    pub fn has_view(&self) -> Option<&Arc<GpuView>> {
        self.view.as_ref()
    }

    /// Fin d'image : tout est envoyé. Avec une vue, l'image affichée y est copiée (vrai) ; faux si elle n'est
    /// pas ici (l'appelant la lit en mémoire).
    pub fn present(&mut self, addr: u32, stride: u32, fmt: u32) -> bool {
        let t0 = std::time::Instant::now();
        self.soft_flush();
        self.frame_no += 1;
        DBG_FRAME.store(self.frame_no, std::sync::atomic::Ordering::Relaxed);
        self.exact_left = 32;
        let o = addr & (VRAM_SIZE - 1);
        let surf = self.surfs.iter().position(|s| !s.depth && s.addr == o && s.stride == stride && s.fmt == fmt && s.tex.is_some());
        if let (Some(c), Some(p)) = (surf, &self.pass) {
            if p.c == c {
                self.end_pass();
            }
        }
        let mut done = false;
        if let (Some(c), Some(v)) = (surf, self.view.clone()) {
            // Image plus petite que l'écran : le reste vient de la mémoire.
            if self.surfs[c].h < 272 {
                self.grow(c, 272);
            }
            self.ready(c);
            if self.shown != Some((c, self.surfs[c].version)) {
                let (w, h) = (480 * self.k, 272 * self.k);
                let out = v.target(w, h);
                let cv = self.surfs[c].tex.as_ref().unwrap().1.clone();
                let z = self.dummy_z.clone();
                self.calc(self.show_pipe.clone(), [w, h, 0, 0, if self.k == 1 { self.surfs[c].fmt } else { 3 }, 0, 0, 0], &cv, &z, &out, w, h);
                self.shown = Some((c, self.surfs[c].version));
            }
            done = true;
        } else {
            self.shown = None;
        }
        self.submit();
        if self.frame_no % 64 == 0 {
            let frame = self.frame_no;
            self.texs.retain(|_, t| t.used + 120 >= frame || Arc::strong_count(&t._img) > 1);
        }
        if self.frame_no % 1024 == 0 {
            self.pipes.save(true);
        }
        self.stats.time += t0.elapsed().as_secs_f64();
        done
    }

    /// Résolution interne : k fois celle de la console. Les images en cours passent par la mémoire.
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, self.max_k);
        if k == self.k {
            return;
        }
        self.soft_flush();
        self.end_pass();
        let list: Vec<usize> = (0..self.surfs.len()).filter(|&i| self.surfs[i].dirty.is_some()).collect();
        self.materialize(list);
        self.submit();
        self.k = k;
        for s in self.surfs.iter_mut() {
            s.tex = None;
            s.zview = None;
            s.copy = None;
            s.copy_tex = None;
            s.bg = Default::default();
            s.valid = false;
            s.alpha_ok = true;
            s.stencil_in = None;
        }
        for i in 0..self.surfs.len() {
            if self.surfs[i].h > 0 {
                let mut s = std::mem::replace(&mut self.surfs[i], Surf { depth: false, addr: 0, stride: 1, fmt: 0, w: 0, h: 0, tex: None, zview: None, copy: None, copy_tex: None, valid: false, dirty: None, age: 0, mem_hash: 0, alpha_ok: true, stencil_in: None, version: 0, drawn: 0, patches: Vec::new(), bg: Default::default() });
                self.alloc(&mut s);
                self.surfs[i] = s;
            }
        }
        self.scratch.clear();
        self.shown = None;
    }

    /// Tout est oublié : la mémoire vidéo fait foi (essais : elle vient d'être récrite en entier).
    pub fn forget(&mut self) {
        self.soft_flush();
        self.pass = None;
        self.submit();
        self.surfs.clear();
        self.fb_images.clear();
        self.exact_left = if cfg!(test) { u32::MAX } else { 32 };
        self.shown = None;
        self.rewatch();
    }

    /// Réglages et code compilé gardés pour la prochaine fois.
    pub fn save(&mut self) {
        self.pipes.save(false);
        crate::gpu_cache::save(&self.fixed);
    }

    pub fn soft_flush(&mut self) {
        if self.soft_pending {
            self.soft.flush();
            self.soft_pending = false;
            self.soft_target = None;
        }
    }

    /// Tout le dessin en attente exécuté et toute la mémoire vidéo à jour (essais, arrêt).
    pub fn sync_all(&mut self) {
        self.soft_flush();
        self.end_pass();
        let list: Vec<usize> = (0..self.surfs.len()).filter(|&i| self.surfs[i].dirty.is_some()).collect();
        self.materialize(list);
        self.submit();
    }

    pub fn is_soft(&self, st: &State) -> bool {
        draw::plan(st, self.dual, self.k, self.max_dim()).is_none()
    }
    pub(crate) fn max_dim(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }

    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        format!(
            "{} ×{} : {} passes, {} tracés ({} primitives), {} envois, {} relectures ({:.2} s d'attente), {} envois de mémoire, {} primitives en logiciel, {} effacements entiers, alpha→stencil {}, stencil→alpha {}, {} copies, {} textures, {} accès surveillés, {} reports d'écritures, {:.2} s ; {}",
            self.name, self.k, s.passes, s.draws, s.prims, s.submits, s.downloads, s.t_wait, s.uploads, s.soft, s.clears, s.a2s, s.s2a, s.copies, s.textures, s.hooks, s.patches, s.time, self.pipes.stats()
        )
    }
}
