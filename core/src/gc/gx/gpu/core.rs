//! Dessin par le processeur graphique (fil à part) : découpage et triangles, passes de rendu, textures, copies.
//!
//! Les sommets sont en pixels de l'EFB avec w = 1 ; les coordonnées de texture divisées par w sont interpolées
//! linéairement puis divisées dans le programme, comme le fait `raster` : en résolution native, les pixels couverts
//! et la profondeur sont ceux du dessin logiciel. Les dessins d'une image sont gardés jusqu'à la prochaine copie : une
//! seule passe, dont on sait au début si elle commence par un effacement (chargement épargné aux GPU à tuiles) et à la
//! fin si la profondeur servira encore.
use std::collections::HashMap;
use std::sync::Arc;

use super::super::vertex::{OutVertex, Xf};
use super::super::{EFB_H, EFB_W};
use super::pipes::{Pipes, COLOR, DEPTH};
use super::shader::*;
use super::state::*;

const VCAP: usize = 32 << 20;
const ICAP: usize = 8 << 20;
const UCAP: usize = 8 << 20;
/// Place d'un bloc de constantes (alignement des décalages).
const ALIGN: usize = 256;
pub const NO_BOUNDS: [u16; 4] = [0x3FF, 0, 0x3FF, 0];

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub caps: Caps,
    pub cache_ok: bool,
    /// Programmes fixes (copies, affichage) gardés sur disque.
    pub fixed: crate::gpu_cache::Shared,
    pub name: String,
}

struct Efb {
    color: wgpu::Texture,
    cview: wgpu::TextureView,
    dview: wgpu::TextureView,
    /// Taille allouée, en pixels natifs.
    w: u32,
    h: u32,
}

struct Image {
    view: wgpu::TextureView,
    w: u32,
    h: u32,
    k: u32,
    /// Change quand la texture est refaite (groupes de liaisons).
    serial: u64,
}

/// État préparé : programme, constantes, textures.
#[derive(Clone)]
struct Ready {
    pipe: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    u: u32,
    k: u32,
}

enum Kind {
    Draw(Ready),
    /// Rectangles (effacement, écritures du processeur) : masque de couleur, profondeur écrite.
    Quad(usize),
}

struct Run {
    kind: Kind,
    scissor: [u32; 4],
    first: u32,
    count: u32,
    /// Mélange sur copie : rectangle (natif) des triangles.
    dst: Option<[i32; 4]>,
}

#[derive(Clone, Copy)]
struct Scr {
    x: f32,
    y: f32,
    z: f32,
    iw: f32,
    /// Position en seizièmes.
    p: [i32; 2],
}

pub struct CopyParams {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub fmt: u32,
    pub half: bool,
    pub lum: bool,
    pub depth: bool,
    /// Format de l'EFB (1 : RGBA6, 2 : RGB565).
    pub pf: u32,
}
pub struct XfbParams {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub lines: u32,
    pub ys: u32,
    pub top: bool,
    pub bottom: bool,
    pub filter: [u32; 3],
    pub gamma: u32,
}
#[derive(Clone, Copy, Default)]
pub struct ClearParams {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub color: u32,
    pub z: u32,
    pub cw: bool,
    pub aw: bool,
    pub zw: bool,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub id: u64,
    pub x: u32,
    pub line: u32,
    pub step: u32,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Show {
    pub w: u32,
    pub h: u32,
    pub x0: u32,
    pub y0: u32,
    pub vw: u32,
    pub vh: u32,
    pub double: bool,
    pub a: Field,
    pub b: Option<Field>,
}

#[derive(Default, Clone)]
pub struct Times {
    pub passes: u64,
    pub runs: u64,
    pub submits: u64,
    pub encode: f64,
    pub setup: f64,
    pub reads: u64,
}

pub struct Core {
    g: Arc<Gpu>,
    pub pipes: Pipes,
    pub k: u32,
    pub mode: u8,
    efb: Efb,
    /// Contenu de l'EFB hors de la partie allouée (dernier effacement complet).
    bg_val: (u32, u32),
    /// Effacement complet en attente : (couleur, profondeur).
    clear: (Option<u32>, Option<u32>),
    need: (u32, u32),
    v: Vec<u32>,
    i: Vec<u32>,
    ub: Vec<u8>,
    /// Début des rectangles et des triangles pas encore donnés à une passe.
    runs: Vec<Run>,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    ubuf: wgpu::Buffer,
    bg0: wgpu::BindGroup,
    quad_bg: wgpu::BindGroup,
    bgl1: wgpu::BindGroupLayout,
    bgs: HashMap<([u64; 8], u64), (wgpu::BindGroup, u64)>,
    samplers: Vec<wgpu::Sampler>,
    dummy: wgpu::TextureView,
    snap: Option<(wgpu::Texture, wgpu::TextureView)>,
    tex: HashMap<u64, (wgpu::TextureView, u64)>,
    images: HashMap<u64, Image>,
    serial: u64,
    frame: u64,
    cur: Option<(Arc<GState>, Option<Ready>)>,
    last_z: [Scr; 3],
    enc: Option<wgpu::CommandEncoder>,
    /// Sommets, indices et constantes déjà envoyés.
    sent: (usize, usize, usize),
    util: Util,
    bbox: Option<wgpu::Buffer>,
    /// Suivi des pixels (opérations atomiques, lentes sur les processeurs mobiles) seulement de la remise à zéro à la
    /// lecture ; `always` : le jeu relit sans remettre à zéro, suivi continu (`following` : commencé).
    armed: bool,
    always: bool,
    following: bool,
    /// Images affichées depuis la remise à zéro (au-delà de deux, le suivi cesse) ; dessins suivis depuis elle.
    age: u32,
    tracked: bool,
    /// Boîte englobante : suivie par le processeur graphique, ou rectangle des triangles.
    pub track: bool,
    rect: [u16; 4],
    readback: (wgpu::Buffer, u64),
    pub t: Times,
    scr: Vec<(Scr, u8)>,
    map: Vec<u32>,
    poly: (Vec<OutVertex>, Vec<OutVertex>),
    over: Vec<[[i32; 2]; 3]>,
}

struct Util {
    lean: Lean,
    bgl: wgpu::BindGroupLayout,
    cbgl: wgpu::BindGroupLayout,
    copy: wgpu::RenderPipeline,
    xfb: wgpu::RenderPipeline,
    blit: wgpu::RenderPipeline,
    quads: Vec<wgpu::RenderPipeline>,
    present: wgpu::ComputePipeline,
    read: wgpu::ComputePipeline,
    zdummy: wgpu::TextureView,
}

const NONE: u32 = u32::MAX;

fn texture(d: &wgpu::Device, w: u32, h: u32, mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor { label: Some("gx"), size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 }, mip_level_count: mips, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[], texture_binding_view_dimension: None })
}

impl Gpu {
    pub fn open(opts: &super::Opts, dir: Option<&std::path::Path>) -> Result<Gpu, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match opts.backend {
            super::Api::Auto => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            super::Api::Vulkan => wgpu::Backends::VULKAN,
            super::Api::Dx12 => wgpu::Backends::DX12,
        };
        let instance = match std::env::var("RCE_VULKAN_DRIVER") {
            Ok(path) if !path.is_empty() => crate::vk_driver::instance(&path).unwrap_or_else(|_| wgpu::Instance::new(desc)),
            _ => wgpu::Instance::new(desc),
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false, ..Default::default() })).map_err(|e| format!("aucun processeur graphique : {e}"))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("processeur graphique simulé".into());
        }
        let f = adapter.features();
        let want = |x: wgpu::Features| if f.contains(x) { x } else { wgpu::Features::empty() };
        let features = want(wgpu::Features::PIPELINE_CACHE) | want(wgpu::Features::DEPTH_CLIP_CONTROL) | if opts.no_dual { wgpu::Features::empty() } else { want(wgpu::Features::DUAL_SOURCE_BLENDING) } | if opts.no_early { wgpu::Features::empty() } else { want(wgpu::Features::SHADER_EARLY_DEPTH_TEST) };
        let limits = adapter.limits();
        if limits.max_sampled_textures_per_shader_stage < 9 || limits.max_samplers_per_shader_stage < 8 || limits.max_texture_dimension_2d < 2048 {
            return Err("processeur graphique trop limité".into());
        }
        let down = adapter.get_downlevel_capabilities().flags;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("gx"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| super::log(&format!("gx, processeur graphique : {e}"))));
        let fixed = crate::gpu_cache::open(&device, &info, dir, "gx");
        let caps = Caps {
            dual: features.contains(wgpu::Features::DUAL_SOURCE_BLENDING),
            early: features.contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST),
            clamp: features.contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            bbox: down.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE),
            exact_tex: opts.exact_tex,
            exact_blend: opts.exact_blend,
        };
        Ok(Gpu { instance, adapter, device, queue, caps, fixed, cache_ok: features.contains(wgpu::Features::PIPELINE_CACHE), name: format!("{} ({:?}, {} {})", info.name, info.backend, info.driver, info.driver_info) })
    }
}

/// Copies réduites à un réglage (format, drapeaux, affichage) : préparées à part, la version générale sert en attendant.
struct Lean {
    device: wgpu::Device,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    cache: crate::gpu_cache::Shared,
    made: Arc<std::sync::Mutex<HashMap<[u32; 3], Option<wgpu::RenderPipeline>>>>,
}

impl Lean {
    fn get(&self, k: [u32; 3]) -> Option<wgpu::RenderPipeline> {
        let mut made = self.made.lock().unwrap();
        if let Some(p) = made.get(&k) {
            return p.clone();
        }
        made.insert(k, None);
        drop(made);
        let (d, m, l, c, made) = (self.device.clone(), self.module.clone(), self.layout.clone(), self.cache.clone(), self.made.clone());
        let _ = std::thread::Builder::new().name("copies gx".into()).spawn(move || {
            let consts = [("FORMAT", k[0] as f64), ("FLAGS", k[1] as f64), ("SHOW", k[2] as f64)];
            let fs = if k[2] != 0 { "fs_xfb" } else { "fs_copy" };
            let p = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&l),
                vertex: wgpu::VertexState { module: &m, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &m, entry_point: Some(fs), compilation_options: wgpu::PipelineCompilationOptions { constants: &consts, ..Default::default() }, targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: crate::gpu_cache::of(&c),
            });
            made.lock().unwrap().insert(k, Some(p));
        });
        None
    }
}

impl Util {
    fn new(d: &wgpu::Device, fixed: &crate::gpu_cache::Shared) -> Util {
        let m = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gx copies"), source: wgpu::ShaderSource::Wgsl(include_str!("util.wgsl").into()) });
        let c = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gx affichage"), source: wgpu::ShaderSource::Wgsl(include_str!("calcul.wgsl").into()) });
        let vis = wgpu::ShaderStages::FRAGMENT;
        let uni = |visibility| wgpu::BindGroupLayoutEntry { binding: 0, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(64) }, count: None };
        let tex = |binding, visibility, sample_type| wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx copies"), entries: &[uni(vis), tex(1, vis, float), tex(2, vis, wgpu::TextureSampleType::Depth)] });
        let cs = wgpu::ShaderStages::COMPUTE;
        let cbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gx affichage"),
            entries: &[
                uni(cs),
                tex(1, cs, float),
                tex(2, cs, float),
                tex(3, cs, wgpu::TextureSampleType::Depth),
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], ..Default::default() });
        let cpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&cbgl)], ..Default::default() });
        let ds = |write: bool| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() };
        let at = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 }, wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 12, shader_location: 1 }];
        let vb = [Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &at })];
        let pipe = |vs: &str, fs: &str, depth: Option<wgpu::DepthStencilState>, mask: wgpu::ColorWrites, quad: bool| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &m, entry_point: Some(vs), compilation_options: Default::default(), buffers: if quad { &vb } else { &[] } },
                primitive: Default::default(),
                depth_stencil: depth,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &m, entry_point: Some(fs), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: mask })] }),
                multiview_mask: None,
                cache: crate::gpu_cache::of(fixed),
            })
        };
        let quads = (0..8)
            .map(|i| {
                let mut mask = wgpu::ColorWrites::empty();
                if i & 1 != 0 {
                    mask |= wgpu::ColorWrites::COLOR;
                }
                if i & 2 != 0 {
                    mask |= wgpu::ColorWrites::ALPHA;
                }
                pipe("vs_quad", "fs_quad", Some(ds(i & 4 != 0)), mask, true)
            })
            .collect();
        let comp = |e: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&cpl), module: &c, entry_point: Some(e), compilation_options: Default::default(), cache: crate::gpu_cache::of(fixed) });
        let lean = Lean { device: d.clone(), module: m.clone(), layout: pl.clone(), cache: fixed.clone(), made: Default::default() };
        Util { lean, copy: pipe("vs_full", "fs_copy", None, wgpu::ColorWrites::ALL, false), xfb: pipe("vs_full", "fs_xfb", None, wgpu::ColorWrites::ALL, false), blit: pipe("vs_full", "fs_blit", Some(ds(true)), wgpu::ColorWrites::ALL, false), quads, zdummy: texture(d, 1, 1, 1, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()), present: comp("present"), read: comp("read"), bgl, cbgl }
    }
}

fn make_efb(d: &wgpu::Device, w: u32, h: u32, k: u32) -> Efb {
    let u = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let color = texture(d, w * k, h * k, 1, COLOR, u | wgpu::TextureUsages::COPY_SRC);
    let depth = texture(d, w * k, h * k, 1, DEPTH, u);
    Efb { cview: color.create_view(&Default::default()), dview: depth.create_view(&Default::default()), color, w, h }
}

fn color4(c: u32) -> wgpu::Color {
    let f = |i: u32| (c >> (8 * i) & 255) as f64 / 255.0;
    wgpu::Color { r: f(0), g: f(1), b: f(2), a: f(3) }
}

impl Core {
    pub fn new(g: Arc<Gpu>, k: u32, opts: &super::Opts, dir: Option<&std::path::Path>) -> Core {
        let d = &g.device;
        let buf = |size: usize, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some("gx"), size: size as u64, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let vbuf = buf(VCAP, wgpu::BufferUsages::VERTEX);
        let ibuf = buf(ICAP, wgpu::BufferUsages::INDEX);
        let ubuf = buf(UCAP, wgpu::BufferUsages::UNIFORM);
        let bbox = g.caps.bbox.then(|| buf(16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC));
        let uni = |binding, size| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) }, count: None };
        let mut e0 = vec![uni(0, UW as u64 * 4), uni(1, KW as u64 * 4)];
        if bbox.is_some() {
            e0.push(wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None });
        }
        let bgl0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx constantes"), entries: &e0 });
        let e1: Vec<_> = (0..17)
            .map(|b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: if (8..16).contains(&b) { wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering) } else { wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false } },
                count: None,
            })
            .collect();
        let bgl1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx textures"), entries: &e1 });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gx"), bind_group_layouts: &[Some(&bgl0), Some(&bgl1)], ..Default::default() });
        let part = |size: u64| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ubuf, offset: 0, size: wgpu::BufferSize::new(size) });
        let mut b0 = vec![wgpu::BindGroupEntry { binding: 0, resource: part(UW as u64 * 4) }, wgpu::BindGroupEntry { binding: 1, resource: part(KW as u64 * 4) }];
        if let Some(b) = &bbox {
            b0.push(wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() });
        }
        let bg0 = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl0, entries: &b0 });
        let am = |m: usize| [wgpu::AddressMode::ClampToEdge, wgpu::AddressMode::Repeat, wgpu::AddressMode::MirrorRepeat, wgpu::AddressMode::ClampToEdge][m];
        let samplers = (0..16).map(|i| d.create_sampler(&wgpu::SamplerDescriptor { address_mode_u: am(i & 3), address_mode_v: am(i >> 2), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() })).collect();
        let dummy = texture(d, 1, 1, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        let pipes = Pipes::new(d, &g.adapter.get_info(), pl, g.cache_ok, dir, g.caps.clamp, super::caps_tag(&g.caps));
        let readback = (d.create_buffer(&wgpu::BufferDescriptor { label: Some("lecture"), size: 4 << 20, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), 4 << 20);
        let zero = Scr { x: 0.0, y: 0.0, z: 0.0, iw: 1.0, p: [0; 2] };
        let efb = make_efb(d, 16, 16, k);
        let util = Util::new(d, &g.fixed);
        crate::gpu_cache::save(&g.fixed);
        let quad_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &util.bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: part(64) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dummy) }, wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&util.zdummy) }],
        });
        let track = pipes.bbox_seen && bbox.is_some();
        Core {
            pipes,
            k,
            mode: opts.mode,
            efb,
            bg_val: (0xFF00_0000, 0xFF_FFFF),
            clear: (Some(0xFF00_0000), Some(0xFF_FFFF)),
            need: (16, 16),
            v: Vec::with_capacity(1 << 20),
            i: Vec::with_capacity(1 << 18),
            ub: vec![0; 2 * ALIGN],
            runs: Vec::new(),
            vbuf,
            ibuf,
            ubuf,
            bg0,
            quad_bg,
            bgl1,
            bgs: HashMap::new(),
            samplers,
            dummy,
            snap: None,
            tex: HashMap::new(),
            images: HashMap::new(),
            serial: 1 << 48,
            frame: 0,
            cur: None,
            last_z: [zero; 3],
            enc: None,
            sent: (0, 0, 0),
            util,
            bbox,
            armed: false,
            always: false,
            following: false,
            age: 0,
            tracked: false,
            track,
            rect: NO_BOUNDS,
            readback,
            t: Times::default(),
            scr: Vec::new(),
            map: Vec::new(),
            poly: Default::default(),
            over: Vec::new(),
            g,
        }
    }

    fn uniform(&mut self, d: &[u8]) -> u32 {
        let at = self.ub.len();
        self.ub.extend_from_slice(d);
        let n = self.ub.len().next_multiple_of(ALIGN);
        self.ub.resize(n, 0);
        at as u32
    }
    fn params(&mut self, p: &[u32; 16]) -> u32 {
        if self.ub.len() + 4096 > UCAP && self.runs.is_empty() {
            self.send();
        }
        self.uniform(bytemuck::cast_slice(p))
    }
    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.enc.is_none() {
            self.enc = Some(self.g.device.create_command_encoder(&Default::default()));
        }
        self.enc.as_mut().unwrap()
    }

    pub fn set_state(&mut self, s: Arc<GState>) {
        self.cur = Some((s, None));
    }

    /// Programme, constantes et textures de l'état courant.
    fn prepare(&mut self) {
        let Some((st, None)) = &self.cur else { return };
        let st = st.clone();
        if self.ub.len() + (64 << 10) > UCAP {
            self.submit();
        }
        let mut key = st.key;
        if self.bbox.is_some() && self.track && (self.armed || self.always) {
            self.tracked = true;
            key[G_DEPTH] |= D_BBOX | if st.zbefore { D_EARLY } else { 0 };
        }
        let mut u = st.u;
        u[U_FOGF + 2] = (1.0 / self.k as f32).to_bits();
        u[U_FOGF + 3] = (self.k as f32).to_bits();
        let mut ids = [0u64; 8];
        let mut wraps = 0u64;
        for i in 0..8 {
            let Some(r) = &st.units[i] else { continue };
            wraps |= (st.wraps[i] as u64) << (4 * i);
            let mut k = 1.0f32;
            match r {
                TexRef::Cpu(t) => {
                    ids[i] = t.id;
                    self.upload(t);
                }
                TexRef::Copy(id, ..) => {
                    if let Some(im) = self.images.get(id) {
                        ids[i] = im.serial;
                        k = im.k as f32;
                    }
                }
            }
            u[U_TEXI + 4 * i + 2] = k.to_bits();
        }
        let dst = key[G_OUT] & O_DST != 0;
        let bk = (ids, wraps | (dst as u64) << 63);
        if !self.bgs.contains_key(&bk) {
            if dst && self.snap.is_none() {
                let t = texture(&self.g.device, EFB_W as u32 * self.k, EFB_H as u32 * self.k, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
                let v = t.create_view(&Default::default());
                self.snap = Some((t, v));
            }
            let mut e = Vec::with_capacity(17);
            for i in 0..8 {
                let v = match &st.units[i] {
                    Some(TexRef::Cpu(t)) => &self.tex[&t.id].0,
                    Some(TexRef::Copy(id, ..)) => self.images.get(id).map_or(&self.dummy, |m| &m.view),
                    None => &self.dummy,
                };
                e.push(wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(v) });
                e.push(wgpu::BindGroupEntry { binding: 8 + i as u32, resource: wgpu::BindingResource::Sampler(&self.samplers[st.wraps[i] as usize & 15]) });
            }
            e.push(wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(match &self.snap { Some(s) if dst => &s.1, _ => &self.dummy }) });
            let g = self.g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl1, entries: &e });
            self.bgs.insert(bk, (g, 0));
        }
        let frame = self.frame;
        let e = self.bgs.get_mut(&bk).unwrap();
        e.1 = frame;
        let bg = e.0.clone();
        let (pipe, uber) = self.pipes.get(&key, self.mode);
        let uo = self.uniform(bytemuck::cast_slice(&u));
        let ko = if uber { self.uniform(bytemuck::cast_slice(&key)) } else { 0 };
        self.cur.as_mut().unwrap().1 = Some(Ready { pipe, bg, u: uo, k: ko });
    }

    fn upload(&mut self, t: &Arc<super::super::tex::Texture>) {
        let frame = self.frame;
        if let Some(e) = self.tex.get_mut(&t.id) {
            e.1 = frame;
            return;
        }
        let l0 = &t.levels[0];
        let x = texture(&self.g.device, l0.w as u32, l0.h as u32, t.levels.len() as u32, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        for (n, l) in t.levels.iter().enumerate() {
            self.g.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &x, mip_level: n as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&l.px),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(l.w as u32 * 4), rows_per_image: None },
                wgpu::Extent3d { width: l.w as u32, height: l.h as u32, depth_or_array_layers: 1 },
            );
        }
        self.tex.insert(t.id, (x.create_view(&Default::default()), frame));
    }

    // --- Géométrie -------------------------------------------------------------------------------------------------

    pub fn draw(&mut self, prim: u8, v: &[OutVertex], xf: &Xf) {
        // Grands dessins en morceaux (place bornée dans les tampons, même si tout est découpé).
        const N: usize = 1200;
        if v.len() > N + 2 {
            match prim {
                3 | 6 => {
                    let mut a = 0;
                    while a + (if prim == 3 { 2 } else { 1 }) < v.len() {
                        self.draw(prim, &v[a..(a + N + if prim == 3 { 2 } else { 1 }).min(v.len())], xf);
                        a += N;
                    }
                }
                4 => {
                    for c in 0..(v.len() - 2).div_ceil(N) {
                        let mut t = vec![v[0]];
                        t.extend_from_slice(&v[1 + c * N..(2 + (c + 1) * N).min(v.len())]);
                        self.draw(4, &t, xf);
                    }
                }
                _ => v.chunks(N).for_each(|c| self.draw(prim, c, xf)),
            }
            return;
        }
        let Some((st, _)) = &self.cur else { return };
        let st = st.clone();
        let s = &st.scissor;
        if s[0] >= s[2] || s[1] >= s[3] {
            return;
        }
        let stride = stride(&st.key);
        if (self.v.len() + (v.len() * 44 + 64) * stride) * 4 > VCAP || (self.i.len() + v.len() * 44 + 64) * 4 > ICAP {
            self.submit();
        }
        self.prepare();
        // Les sommets de chaque description commencent à un multiple de leur taille : un seul tampon, jamais relié.
        let n = self.v.len().next_multiple_of(stride);
        self.v.resize(n, 0);
        let vp: [f32; 6] = std::array::from_fn(|i| xf.f[0x101A + i]);
        let first = self.i.len();
        let dst = st.key[G_OUT] & O_DST != 0;
        // Mélange sur copie : suite du précédent si les réglages sont les mêmes (la copie sert encore, tant qu'aucun
        // triangle n'en recouvre un autre).
        let scissor = st.scissor.map(|x| x as u32);
        let follow = dst && matches!((self.runs.last(), &self.cur), (Some(Run { kind: Kind::Draw(r), first: f, count, scissor: sc, dst: Some(_) }), Some((_, Some(now)))) if r.u == now.u && *sc == scissor && *f + *count == first as u32);
        let mut over = std::mem::take(&mut self.over);
        if !follow {
            over.clear();
        }
        let boxed = if follow { self.runs.last().and_then(|r| r.dst) } else { None };
        let mut d = Emit { st: &st, vp, k: self.k, clamp: self.g.caps.clamp, stride, first, rect: NO_BOUNDS, dst, boxed, over, splits: Vec::new() };
        match prim {
            5..=7 => self.wide(&mut d, prim, v),
            _ => {
                let mut scr = std::mem::take(&mut self.scr);
                let mut map = std::mem::take(&mut self.map);
                scr.clear();
                scr.extend(v.iter().map(|p| d.vertex(p)));
                map.clear();
                map.resize(v.len(), NONE);
                let n = v.len();
                let mut t = |a: usize, b: usize, c: usize| self.tri(&mut d, [&v[a], &v[b], &v[c]], [scr[a], scr[b], scr[c]], false, Some((&mut map, [a, b, c])));
                match prim {
                    0 | 1 => (0..n / 4).for_each(|q| {
                        t(4 * q, 4 * q + 1, 4 * q + 2);
                        t(4 * q, 4 * q + 2, 4 * q + 3);
                    }),
                    2 => (0..n / 3).for_each(|q| t(3 * q, 3 * q + 1, 3 * q + 2)),
                    3 => (2..n).for_each(|i| if i & 1 == 0 { t(i - 2, i - 1, i) } else { t(i - 1, i - 2, i) }),
                    _ => (2..n).for_each(|i| t(0, i - 1, i)),
                }
                self.scr = scr;
                self.map = map;
            }
        }
        let (rect, splits, boxed) = (d.rect, std::mem::take(&mut d.splits), d.boxed);
        self.over = d.over;
        if self.i.len() == first {
            return;
        }
        for i in [0, 2] {
            self.rect[i] = self.rect[i].min(rect[i]);
            self.rect[i + 1] = self.rect[i + 1].max(rect[i + 1]);
        }
        self.need.0 = self.need.0.max(rect[1] as u32 + 1);
        self.need.1 = self.need.1.max(rect[3] as u32 + 1);
        let ready = self.cur.as_ref().unwrap().1.clone().unwrap();
        if boxed.is_some() {
            let mut a = first;
            if follow {
                a = self.runs.pop().unwrap().first as usize;
            }
            for (end, b) in splits {
                self.runs.push(Run { kind: Kind::Draw(ready.clone()), scissor, first: a as u32, count: (end - a) as u32, dst: Some(b) });
                a = end;
            }
            let count = (self.i.len() - a) as u32;
            self.runs.push(Run { kind: Kind::Draw(ready), scissor, first: a as u32, count, dst: boxed });
            return;
        }
        // Suite du dessin précédent.
        if let Some(Run { kind: Kind::Draw(r), first: f, count, scissor: sc, dst: None }) = self.runs.last_mut() {
            if r.u == ready.u && *sc == scissor && *f + *count == first as u32 {
                *count += (self.i.len() - first) as u32;
                return;
            }
        }
        let count = (self.i.len() - first) as u32;
        self.runs.push(Run { kind: Kind::Draw(ready), scissor, first: first as u32, count, dst: None });
    }

    /// Lignes et points : rectangles de la largeur demandée.
    fn wide(&mut self, d: &mut Emit, prim: u8, v: &[OutVertex]) {
        let vp = d.vp;
        let quad = |s: &mut Core, d: &mut Emit, q: [OutVertex; 4]| {
            let k = q.map(|p| d.vertex(&p));
            s.tri(d, [&q[0], &q[1], &q[2]], [k[0], k[1], k[2]], true, None);
            s.tri(d, [&q[0], &q[2], &q[3]], [k[0], k[2], k[3]], true, None);
        };
        if prim == 7 {
            let h = d.st.point / 2.0;
            for a in v {
                if a.clip[3] > 0.0 {
                    let c = |x: f32, y: f32| {
                        let mut o = *a;
                        o.clip[0] += x * h / vp[0] * a.clip[3];
                        o.clip[1] += y * h / vp[1] * a.clip[3];
                        o
                    };
                    quad(self, d, [c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)]);
                }
            }
            return;
        }
        let h = d.st.line / 2.0;
        let line = |s: &mut Core, d: &mut Emit, a: &OutVertex, b: &OutVertex| {
            if a.clip[3] <= 0.0 || b.clip[3] <= 0.0 {
                return;
            }
            let p = |v: &OutVertex| [v.clip[0] / v.clip[3] * vp[0], v.clip[1] / v.clip[3] * vp[1]];
            let (x, y) = (p(a), p(b));
            let horizontal = (y[0] - x[0]).abs() > (y[1] - x[1]).abs();
            let shift = |v: &OutVertex, k: f32| {
                let mut o = *v;
                let j = horizontal as usize;
                o.clip[j] += k * h / vp[j] * v.clip[3];
                o
            };
            quad(s, d, [shift(a, -1.0), shift(a, 1.0), shift(b, 1.0), shift(b, -1.0)]);
        };
        if prim == 5 {
            v.chunks_exact(2).for_each(|l| line(self, d, &l[0], &l[1]));
        } else {
            v.windows(2).for_each(|l| line(self, d, &l[0], &l[1]));
        }
    }

    /// Triangle : rejet, découpage, puis sommets et indices. `share` : indices déjà donnés aux sommets.
    fn tri(&mut self, d: &mut Emit, v: [&OutVertex; 3], s: [(Scr, u8); 3], both: bool, share: Option<(&mut Vec<u32>, [usize; 3])>) {
        if s[0].1 & s[1].1 & s[2].1 != 0 {
            return;
        }
        let all = s[0].1 | s[1].1 | s[2].1;
        if all == 0 {
            if !d.accept(&s.map(|x| x.0), both) {
                return;
            }
            let z = self.freeze(d, s.map(|x| x.0));
            match share {
                Some((map, ix)) if z.is_none() => {
                    for j in 0..3 {
                        if map[ix[j]] == NONE {
                            map[ix[j]] = d.emit(&mut self.v, v[j], &s[j].0, None);
                        }
                        self.i.push(map[ix[j]]);
                    }
                }
                _ => {
                    for j in 0..3 {
                        let i = d.emit(&mut self.v, v[j], &s[j].0, z.map(|z| z[j]));
                        self.i.push(i);
                    }
                }
            }
            d.split(self.i.len());
            return;
        }
        let (mut poly, mut out) = std::mem::take(&mut self.poly);
        poly.clear();
        poly.extend(v.iter().map(|v| **v));
        for k in 0..7 {
            if all >> k & 1 == 0 && k < 2 {
                continue;
            }
            out.clear();
            for i in 0..poly.len() {
                let (p, q) = (&poly[i], &poly[(i + 1) % poly.len()]);
                let (dp, dq) = (d.dist(&p.clip, k), d.dist(&q.clip, k));
                if dp >= 0.0 {
                    out.push(*p);
                }
                if (dp >= 0.0) != (dq >= 0.0) {
                    let t = dp / (dp - dq);
                    let l = |x: f32, y: f32| x + (y - x) * t;
                    let mut n = OutVertex::default();
                    for j in 0..4 {
                        n.clip[j] = l(p.clip[j], q.clip[j]);
                        n.col[0][j] = l(p.col[0][j], q.col[0][j]);
                        n.col[1][j] = l(p.col[1][j], q.col[1][j]);
                    }
                    for j in 0..8 {
                        for m in 0..3 {
                            n.tex[j][m] = l(p.tex[j][m], q.tex[j][m]);
                        }
                    }
                    out.push(n);
                }
            }
            std::mem::swap(&mut poly, &mut out);
            if poly.len() < 3 {
                break;
            }
        }
        let s: Vec<Scr> = poly.iter().map(|p| d.vertex(p).0).collect();
        for i in 2..poly.len() {
            let t = [s[0], s[i - 1], s[i]];
            if !d.accept(&t, both) {
                continue;
            }
            let z = self.freeze(d, t);
            for (j, p) in [0, i - 1, i].into_iter().enumerate() {
                let n = d.emit(&mut self.v, &poly[p], &s[p], z.map(|z| z[j]));
                self.i.push(n);
            }
            d.split(self.i.len());
        }
        self.poly = (poly, out);
    }

    /// Plan de profondeur gelé : profondeurs des sommets sur le plan du dernier triangle dessiné sans gel.
    fn freeze(&mut self, d: &Emit, s: [Scr; 3]) -> Option<[f32; 3]> {
        if !d.st.zfreeze {
            self.last_z = s;
            return None;
        }
        let l = &self.last_z;
        let (dx1, dy1, dx2, dy2) = (l[1].x - l[0].x, l[1].y - l[0].y, l[2].x - l[0].x, l[2].y - l[0].y);
        let det = dx1 * dy2 - dx2 * dy1;
        let (p, q) = (l[1].z - l[0].z, l[2].z - l[0].z);
        let (a, b) = if det == 0.0 { (0.0, 0.0) } else { ((p * dy2 - q * dy1) / det, (q * dx1 - p * dx2) / det) };
        Some(s.map(|v| l[0].z + a * (v.x - l[0].x) + b * (v.y - l[0].y)))
    }

    // --- Passes ----------------------------------------------------------------------------------------------------

    /// Agrandit l'EFB alloué pour couvrir (w, h) pixels natifs ; garde le contenu.
    fn grow(&mut self, w: u32, h: u32, k: u32) {
        let w = w.max(self.efb.w).next_multiple_of(16).min(EFB_W as u32);
        let h = h.max(self.efb.h).next_multiple_of(16).min(EFB_H as u32);
        if (w, h, k) == (self.efb.w, self.efb.h, self.k) {
            return;
        }
        let old = std::mem::replace(&mut self.efb, make_efb(&self.g.device, w, h, k));
        // Effacement en attente : le contenu d'avant ne compte plus, le reste vaut la valeur d'effacement.
        if let (Some(_), Some(_)) = self.clear {
            self.k = k;
            return;
        }
        let ok = self.k;
        self.k = k;
        let b = self.bg_val;
        let p = self.params(&[EFB_W as u32 * ok, EFB_H as u32 * ok, EFB_W as u32 * k, EFB_H as u32 * k, b.0, b.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let bg = self.util_group(&old.cview, &old.dview);
        let (c, z) = (self.efb.cview.clone(), self.efb.dview.clone());
        let pipe = self.util.blit.clone();
        let mut pass = pass(self.encoder(), &c, Some((&z, wgpu::LoadOp::Clear(0.0), wgpu::StoreOp::Store)), wgpu::LoadOp::Clear(wgpu::Color::BLACK));
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[p]);
        pass.draw(0..3, 0..1);
    }

    fn util_group(&self, c: &wgpu::TextureView, z: &wgpu::TextureView) -> wgpu::BindGroup {
        self.g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.util.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(c) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(z) },
            ],
        })
    }

    /// Dessins en attente mis en passe. `drop_z` : la profondeur ne servira plus (effacement complet à suivre).
    pub fn end_pass(&mut self, drop_z: bool) {
        let t0 = std::time::Instant::now();
        let (w, h) = self.need;
        if w > self.efb.w || h > self.efb.h {
            self.grow(w, h, self.k);
        }
        if self.runs.is_empty() && self.clear == (None, None) {
            return;
        }
        let runs = std::mem::take(&mut self.runs);
        let (cl, zl) = std::mem::replace(&mut self.clear, (None, None));
        let mut cload = cl.map_or(wgpu::LoadOp::Load, |c| wgpu::LoadOp::Clear(color4(c)));
        let mut zload = zl.map_or(wgpu::LoadOp::Load, |z| wgpu::LoadOp::Clear(z as f32 / 16777216.0));
        let k = self.k;
        let (ew, eh) = (self.efb.w, self.efb.h);
        let enc = {
            self.encoder();
            self.enc.as_mut().unwrap()
        };
        let mut at = 0;
        loop {
            // Jusqu'au prochain mélange sur copie.
            let mut end = at;
            while end < runs.len() && (runs[end].dst.is_none() || end == at) {
                end += 1;
            }
            if at < runs.len() {
                if let Some(b) = runs[at].dst {
                    // La copie suit les dessins d'avant.
                    if !matches!((&cload, &zload), (wgpu::LoadOp::Load, wgpu::LoadOp::Load)) {
                        drop(pass(enc, &self.efb.cview, Some((&self.efb.dview, zload, wgpu::StoreOp::Store)), cload));
                        cload = wgpu::LoadOp::Load;
                        zload = wgpu::LoadOp::Load;
                        self.t.passes += 1;
                    }
                    let (x0, y0) = (b[0].max(0) as u32 * k, b[1].max(0) as u32 * k);
                    let (x1, y1) = ((b[2] as u32).min(ew) * k, (b[3] as u32).min(eh) * k);
                    if let (Some(s), true) = (&self.snap, x1 > x0 && y1 > y0) {
                        let o = wgpu::Origin3d { x: x0, y: y0, z: 0 };
                        let info = |t| wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: o, aspect: wgpu::TextureAspect::All };
                        enc.copy_texture_to_texture(info(&self.efb.color), info(&s.0), wgpu::Extent3d { width: x1 - x0, height: y1 - y0, depth_or_array_layers: 1 });
                    }
                }
            }
            let last = end >= runs.len();
            let store = if last && drop_z { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store };
            let mut p = pass(enc, &self.efb.cview, Some((&self.efb.dview, zload, store)), cload);
            cload = wgpu::LoadOp::Load;
            zload = wgpu::LoadOp::Load;
            self.t.passes += 1;
            p.set_viewport(0.0, 0.0, (EFB_W as u32 * k) as f32, (EFB_H as u32 * k) as f32, 0.0, 1.0);
            if at < runs.len() {
                p.set_vertex_buffer(0, self.vbuf.slice(..));
                p.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            }
            let mut last_pipe: Option<&wgpu::RenderPipeline> = None;
            let mut last_bg: Option<&wgpu::BindGroup> = None;
            let mut last_u = (NONE, NONE);
            let mut last_sc = [NONE; 4];
            for r in &runs[at..end] {
                let s = [r.scissor[0].min(ew), r.scissor[1].min(eh), r.scissor[2].min(ew), r.scissor[3].min(eh)];
                if s[0] >= s[2] || s[1] >= s[3] {
                    continue;
                }
                if s != last_sc {
                    p.set_scissor_rect(s[0] * k, s[1] * k, (s[2] - s[0]) * k, (s[3] - s[1]) * k);
                    last_sc = s;
                }
                match &r.kind {
                    Kind::Draw(d) => {
                        if last_pipe != Some(&d.pipe) {
                            p.set_pipeline(&d.pipe);
                            last_pipe = Some(&d.pipe);
                        }
                        if last_u != (d.u, d.k) {
                            p.set_bind_group(0, &self.bg0, &[d.u, d.k]);
                            last_u = (d.u, d.k);
                        }
                        if last_bg != Some(&d.bg) {
                            p.set_bind_group(1, &d.bg, &[]);
                            last_bg = Some(&d.bg);
                        }
                    }
                    Kind::Quad(q) => {
                        p.set_pipeline(&self.util.quads[*q]);
                        p.set_bind_group(0, &self.quad_bg, &[0]);
                        last_pipe = None;
                        last_bg = None;
                        last_u = (NONE, NONE);
                    }
                }
                p.draw_indexed(r.first..r.first + r.count, 0, 0..1);
            }
            self.t.runs += (end - at) as u64;
            at = end;
            if last {
                break;
            }
        }
        self.t.encode += t0.elapsed().as_secs_f64();
    }

    /// Envoie tout ce qui est enregistré.
    pub fn submit(&mut self) {
        self.end_pass(false);
        self.send();
    }
    /// Envoie les passes enregistrées. Des dessins peuvent attendre encore la leur (image montrée pendant que le jeu
    /// dessine la suivante) : leurs données restent alors en place, déjà envoyées.
    fn send(&mut self) {
        let Some(enc) = self.enc.take() else { return };
        let q = &self.g.queue;
        let (v, i, u) = self.sent;
        if self.v.len() > v {
            q.write_buffer(&self.vbuf, v as u64 * 4, bytemuck::cast_slice(&self.v[v..]));
        }
        if self.i.len() > i {
            q.write_buffer(&self.ibuf, i as u64 * 4, bytemuck::cast_slice(&self.i[i..]));
        }
        q.write_buffer(&self.ubuf, u as u64, &self.ub[u..]);
        q.submit([enc.finish()]);
        self.t.submits += 1;
        if !self.runs.is_empty() {
            self.sent = (self.v.len(), self.i.len(), self.ub.len());
            return;
        }
        self.sent = (0, 0, 0);
        self.v.clear();
        self.i.clear();
        self.ub.truncate(2 * ALIGN);
        if let Some(c) = &mut self.cur {
            c.1 = None;
        }
    }

    // --- Copies, effacements, écritures ------------------------------------------------------------------------------

    pub fn clear(&mut self, c: &ClearParams) {
        let (x1, y1) = ((c.x0 + c.w).min(EFB_W as u32), (c.y0 + c.h).min(EFB_H as u32));
        if c.x0 >= x1 || c.y0 >= y1 || !(c.cw || c.aw || c.zw) {
            return;
        }
        // Toute la partie allouée : effacement au début de la passe suivante.
        let full = c.x0 == 0 && c.y0 == 0 && x1 >= self.efb.w.max(self.need.0) && y1 >= self.efb.h.max(self.need.1) && (c.cw == c.aw);
        if full {
            if !self.runs.is_empty() {
                self.end_pass(c.zw);
            }
            if c.cw {
                self.clear.0 = Some(c.color);
                self.bg_val.0 = c.color;
            }
            if c.zw {
                self.clear.1 = Some(c.z);
                self.bg_val.1 = c.z;
            }
            return;
        }
        self.need.0 = self.need.0.max(x1);
        self.need.1 = self.need.1.max(y1);
        let m = c.cw as usize | (c.aw as usize) << 1 | (c.zw as usize) << 2;
        self.quad(m, c.x0 as f32, c.y0 as f32, x1 as f32, y1 as f32, c.z, c.color);
    }

    fn quad(&mut self, m: usize, x0: f32, y0: f32, x1: f32, y1: f32, z: u32, color: u32) {
        if (self.v.len() + 64) * 4 > VCAP || (self.i.len() + 64) * 4 > ICAP {
            self.submit();
        }
        let n = self.v.len().next_multiple_of(4);
        self.v.resize(n, 0);
        let b = (n / 4) as u32;
        let zf = (z as f32 / 16777216.0).to_bits();
        for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            self.v.extend_from_slice(&[x.to_bits(), y.to_bits(), zf, color]);
        }
        let first = self.i.len() as u32;
        self.i.extend([0, 1, 2, 0, 2, 3].map(|i| b + i));
        if let Some(Run { kind: Kind::Quad(q), first: f, count, .. }) = self.runs.last_mut() {
            if *q == m && *f + *count == first {
                *count += 6;
                return;
            }
        }
        self.runs.push(Run { kind: Kind::Quad(m), scissor: [0, 0, EFB_W as u32, EFB_H as u32], first, count: 6, dst: None });
    }

    /// Écriture du processeur dans l'EFB.
    pub fn poke(&mut self, x: u32, y: u32, z: bool, v: u32) {
        self.need.0 = self.need.0.max(x + 1);
        self.need.1 = self.need.1.max(y + 1);
        self.quad(if z { 4 } else { 3 }, x as f32, y as f32, x as f32 + 1.0, y as f32 + 1.0, if z { v } else { 0 }, v);
    }

    fn image(&mut self, id: u64, w: u32, h: u32) -> wgpu::TextureView {
        let k = self.k;
        if let Some(m) = self.images.get(&id) {
            if (m.w, m.h, m.k) == (w, h, k) {
                return m.view.clone();
            }
        }
        self.serial += 1;
        let view = texture(&self.g.device, w * k, h * k, 1, COLOR, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
        self.images.insert(id, Image { view: view.clone(), w, h, k, serial: self.serial });
        // L'état courant peut désigner l'ancienne texture.
        if let Some(c) = &mut self.cur {
            c.1 = None;
        }
        view
    }

    fn full_pass(&mut self, pipe: wgpu::RenderPipeline, view: &wgpu::TextureView, p: [u32; 16]) {
        let off = self.params(&p);
        let bg = self.util_group(&self.efb.cview.clone(), &self.efb.dview.clone());
        let mut q = pass(self.encoder(), view, None, wgpu::LoadOp::Clear(wgpu::Color::BLACK));
        q.set_pipeline(&pipe);
        q.set_bind_group(0, &bg, &[off]);
        q.draw(0..3, 0..1);
        drop(q);
        self.t.passes += 1;
    }

    /// La profondeur est-elle entièrement effacée ensuite ?
    fn wipes(&self, c: Option<&ClearParams>) -> bool {
        c.is_some_and(|c| c.zw && c.x0 == 0 && c.y0 == 0 && c.w >= self.efb.w.max(self.need.0) && c.h >= self.efb.h.max(self.need.1))
    }

    /// Copie vers une texture ; `next` : effacement qui suit.
    pub fn copy(&mut self, id: u64, c: &CopyParams, next: Option<&ClearParams>) {
        let wipe = self.wipes(next) && !c.depth;
        self.end_pass(wipe);
        let k = self.k;
        let (w, h) = if c.half { (c.w / 2, c.h / 2) } else { (c.w, c.h) };
        let view = self.image(id, w, h);
        let flags = c.half as u32 | (c.lum as u32) << 1 | (c.depth as u32) << 2 | ((c.pf == 1) as u32) << 3 | if c.pf < 3 { c.pf << 4 } else { 0 };
        let p = [c.x0 * k, c.y0 * k, EFB_W as u32 * k - 1, EFB_H as u32 * k - 1, c.fmt, flags, self.bg_val.0, self.bg_val.1, 0, 0, 0, 0, 0, 0, 0, 0];
        let pipe = self.util.lean.get([c.fmt, flags, 0]).unwrap_or_else(|| self.util.copy.clone());
        self.full_pass(pipe, &view, p);
    }

    /// Copie vers l'image affichée.
    pub fn xfb(&mut self, id: u64, c: &XfbParams, next: Option<&ClearParams>) {
        if self.armed {
            self.age += 1;
            if self.age > 2 {
                self.armed = false;
                if let Some(c) = &mut self.cur {
                    c.1 = None;
                }
            }
        }
        let wipe = self.wipes(next);
        self.end_pass(wipe);
        let k = self.k;
        let view = self.image(id, c.w, c.lines);
        let lo = if c.top { c.y0 } else { 0 };
        let hi = if c.bottom { (c.y0 + c.h).min(EFB_H as u32) } else { EFB_H as u32 };
        let scale = if c.lines == c.h { 256 } else { c.ys };
        let p = [c.x0 * k, c.y0 * k, EFB_W as u32 * k - 1, EFB_H as u32 * k - 1, 0, 0, self.bg_val.0, self.bg_val.1, scale, lo * k, hi.max(lo + 1) * k - 1, 1, c.filter[0], c.filter[1], c.filter[2], c.gamma];
        let plain = c.filter[0] == 0 && c.filter[2] == 0 && c.filter[1] == 64;
        let lean = if c.gamma == 0 { self.util.lean.get([0, 0, if plain { 1 } else { 2 }]) } else { None };
        self.full_pass(lean.unwrap_or_else(|| self.util.xfb.clone()), &view, p);
        self.send();
        self.trim();
    }

    /// Une image de plus : textures et groupes plus employés rendus.
    fn trim(&mut self) {
        self.frame += 1;
        let f = self.frame;
        // Programmes nouveaux gardés en cours de partie (un arrêt brutal de l'application les perdrait).
        if f % 600 == 0 {
            let tag = super::caps_tag(&self.g.caps);
            self.pipes.save(tag, self.track, true);
        }
        if f % 64 == 0 {
            let n = self.bgs.len();
            self.bgs.retain(|_, b| f - b.1 < 120);
            if n != self.bgs.len() {
                self.tex.retain(|_, t| f - t.1 < 600);
            }
            if let Some(c) = &mut self.cur {
                c.1 = None;
            }
        }
    }

    pub fn drop_image(&mut self, id: u64) {
        self.images.remove(&id);
    }

    pub fn set_scale(&mut self, k: u32) {
        if k == self.k {
            return;
        }
        self.submit();
        let (w, h) = (self.efb.w, self.efb.h);
        self.grow(w, h, k);
        self.snap = None;
        self.bgs.clear();
        self.send();
        if let Some(c) = &mut self.cur {
            c.1 = None;
        }
    }

    // --- Affichage et relectures --------------------------------------------------------------------------------------

    fn compute(&mut self, pipe: wgpu::ComputePipeline, p: [u32; 16], a: &wgpu::TextureView, b: &wgpu::TextureView, z: &wgpu::TextureView, out: &wgpu::Buffer, w: u32, h: u32) {
        let off = self.params(&p);
        let bg = self.g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.util.cbgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(64) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(z) },
                wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
            ],
        });
        let mut q = self.encoder().begin_compute_pass(&Default::default());
        q.set_pipeline(&pipe);
        q.set_bind_group(0, &bg, &[off]);
        q.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    /// Image composée dans `out` (w × h pixels fins) ; envoyée.
    pub fn present(&mut self, s: &Show, out: &wgpu::Buffer) {
        let k = self.k;
        let Some(a) = self.images.get(&s.a.id) else { return };
        let (va, ka) = (a.view.clone(), a.k);
        let fb = s.b.unwrap_or(s.a);
        let (vb, kb) = self.images.get(&fb.id).map_or((va.clone(), ka), |m| (m.view.clone(), m.k));
        let p = [
            s.w * k, s.h * k, k, s.double as u32 | (s.b.is_some() as u32) << 1,
            s.x0, s.y0, s.vw, s.vh,
            s.a.x, s.a.line, s.a.step, ka,
            fb.x, fb.line, fb.step, kb,
        ];
        let z = self.util.zdummy.clone();
        self.compute(self.util.present.clone(), p, &va, &vb, &z, out, s.w * k, s.h * k);
        self.send();
    }

    fn map(&mut self, src: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
        if self.readback.1 < bytes {
            let n = bytes.next_power_of_two();
            self.readback = (self.g.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lecture"), size: n, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), n);
        }
        let rb = self.readback.0.clone();
        self.encoder().copy_buffer_to_buffer(src, 0, &rb, 0, bytes);
        self.send();
        self.t.reads += 1;
        let s = rb.slice(..bytes);
        s.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.g.device.poll(wgpu::PollType::wait_indefinitely());
        let o = match s.get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; bytes as usize / 4],
        };
        rb.unmap();
        o
    }
    fn storage(&self, bytes: u64) -> wgpu::Buffer {
        self.g.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gx lecture"), size: bytes.max(16), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
    }

    /// Image composée, relue (application sans affichage sur le processeur graphique).
    pub fn present_read(&mut self, s: &Show) -> Vec<u32> {
        let n = (s.w * s.h * self.k * self.k) as u64 * 4;
        let b = self.storage(n);
        self.present(s, &b);
        self.map(&b, n)
    }

    /// Pixels natifs de l'EFB (couleur ou profondeur).
    pub fn read_efb(&mut self, x: u32, y: u32, w: u32, h: u32, depth: bool) -> Vec<u32> {
        self.end_pass(false);
        let n = (w * h) as u64 * 4;
        let b = self.storage(n);
        let p = [x, y, w, h, self.k, depth as u32, self.bg_val.0, self.bg_val.1, 0, 0, 0, 0, 0, 0, 0, 0];
        let (c, z) = (self.efb.cview.clone(), self.efb.dview.clone());
        self.compute(self.util.read.clone(), p, &c, &c, &z, &b, w, h);
        self.map(&b, n)
    }

    /// Pixels natifs d'une copie.
    pub fn read_image(&mut self, id: u64) -> (u32, u32, Vec<u32>) {
        self.end_pass(false);
        let Some(m) = self.images.get(&id) else { return (0, 0, Vec::new()) };
        let (w, h, k, v) = (m.w, m.h, m.k, m.view.clone());
        let n = (w * h) as u64 * 4;
        let b = self.storage(n);
        let z = self.util.zdummy.clone();
        self.compute(self.util.read.clone(), [0, 0, w, h, k, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &v, &v, &z, &b, w, h);
        (w, h, self.map(&b, n))
    }

    /// Boîte englobante des pixels écrits depuis l'appel précédent.
    pub fn bounds(&mut self) -> [u16; 4] {
        let r = std::mem::replace(&mut self.rect, NO_BOUNDS);
        let Some(b) = self.bbox.clone() else { return r };
        // Lue sans remise à zéro depuis la lecture précédente : ce jeu demande un suivi continu.
        let armed = std::mem::replace(&mut self.armed, false);
        self.always |= self.track && !armed;
        if !self.track || !armed && !self.following {
            self.following = self.always;
            // Prochains dessins suivis ; ceux-ci : rectangle des triangles.
            self.track = true;
            self.end_pass(false);
            self.send();
            self.reset_bbox(&b);
            if let Some(c) = &mut self.cur {
                c.1 = None;
            }
            return r;
        }
        self.following = self.always;
        self.end_pass(false);
        let v = self.map(&b, 16);
        self.reset_bbox(&b);
        if let Some(c) = &mut self.cur {
            c.1 = None;
        }
        let c = |x: u32| (x as i32).clamp(0, 0x3FF) as u16;
        [c(v[0]), c(v[1]), c(v[2]), c(v[3])]
    }
    fn reset_bbox(&mut self, b: &wgpu::Buffer) {
        self.g.queue.write_buffer(b, 0, bytemuck::cast_slice(&[0x3FFu32, 0, 0x3FF, 0]));
    }
    /// Le jeu remet les bornes à zéro.
    pub fn reset_bounds(&mut self) {
        self.rect = NO_BOUNDS;
        self.age = 0;
        // Réglage du dessin en cours à refaire avec le suivi.
        self.armed = true;
        if let Some(c) = &mut self.cur {
            c.1 = None;
        }
        if !std::mem::replace(&mut self.tracked, self.always) {
            return;
        }
        if let (Some(b), true) = (self.bbox.clone(), self.track) {
            self.submit();
            self.reset_bbox(&b);
        }
    }
    pub fn init_bbox(&mut self) {
        if let Some(b) = self.bbox.clone() {
            self.reset_bbox(&b);
        }
    }
}

fn pass<'a>(enc: &'a mut wgpu::CommandEncoder, c: &wgpu::TextureView, z: Option<(&wgpu::TextureView, wgpu::LoadOp<f32>, wgpu::StoreOp)>, load: wgpu::LoadOp<wgpu::Color>) -> wgpu::RenderPass<'a> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: c, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: z.map(|(view, load, store)| wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load, store }), stencil_ops: None }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Deux triangles ont-ils une partie commune (plus qu'une arête) ? Axes séparateurs.
fn overlap(a: &[[i32; 2]; 3], b: &[[i32; 2]; 3]) -> bool {
    let cross = |p: [i32; 2], q: [i32; 2], r: [i32; 2]| (q[0] - p[0]) as i64 * (r[1] - p[1]) as i64 - (q[1] - p[1]) as i64 * (r[0] - p[0]) as i64;
    let split = |a: &[[i32; 2]; 3], b: &[[i32; 2]; 3]| {
        (0..3).any(|i| {
            let (p, q) = (a[i], a[(i + 1) % 3]);
            let s = cross(p, q, a[(i + 2) % 3]).signum();
            b.iter().all(|&r| cross(p, q, r) * s <= 0)
        })
    };
    !split(a, b) && !split(b, a)
}

/// Triangles d'un dessin.
struct Emit<'a> {
    st: &'a GState,
    clamp: bool,
    vp: [f32; 6],
    k: u32,
    stride: usize,
    first: usize,
    rect: [u16; 4],
    dst: bool,
    /// Mélange sur copie : rectangle des triangles depuis la dernière copie.
    boxed: Option<[i32; 4]>,
    over: Vec<[[i32; 2]; 3]>,
    splits: Vec<(usize, [i32; 4])>,
}

impl Emit<'_> {
    fn dist(&self, p: &[f32; 4], k: usize) -> f32 {
        let vp = &self.vp;
        let x = p[0] * vp[0] + (vp[3] - self.st.off[0]) * p[3];
        let y = p[1] * vp[1] + (vp[4] - self.st.off[1]) * p[3];
        match k {
            0 => p[3] + p[2],
            1 => -p[2],
            2 => 1150.0 * p[3] - x,
            3 => 500.0 * p[3] + x,
            4 => 1100.0 * p[3] - y,
            5 => 500.0 * p[3] + y,
            _ => p[3] - 1e-6,
        }
    }
    fn vertex(&self, v: &OutVertex) -> (Scr, u8) {
        let mut code = 0u8;
        for k in 0..7 {
            let d = self.dist(&v.clip, k);
            code |= ((d < 0.0 || d.is_nan()) as u8) << k;
        }
        let vp = &self.vp;
        let iw = 1.0 / v.clip[3];
        let x = v.clip[0] * iw * vp[0] + vp[3] - self.st.off[0];
        let y = v.clip[1] * iw * vp[1] + vp[4] - self.st.off[1];
        let fx = |v: f32| (v * 16.0).round_ties_even() as i32;
        (Scr { x, y, z: v.clip[2] * iw * vp[2] + vp[5], iw, p: [fx(x), fx(y)] }, code)
    }
    /// Face, taille, découpe : le triangle touche-t-il un pixel ? Note son rectangle.
    fn accept(&mut self, s: &[Scr; 3], both: bool) -> bool {
        let p = [s[0].p, s[1].p, s[2].p];
        if p.iter().any(|q| q[0] < -9000 || q[0] > 19000 || q[1] < -9000 || q[1] > 19000) {
            return false;
        }
        let st = self.st;
        let min = |k: usize| p[0][k].min(p[1][k]).min(p[2][k]);
        let max = |k: usize| p[0][k].max(p[1][k]).max(p[2][k]);
        let area;
        let (x0, x1, y0, y1);
        if self.k == 1 {
            let a = (p[1][0] - p[0][0]) as i64 * (p[2][1] - p[0][1]) as i64 - (p[2][0] - p[0][0]) as i64 * (p[1][1] - p[0][1]) as i64;
            area = a.signum();
            // Pixels dont le centre (9/16) est dans le rectangle.
            (x0, x1) = ((min(0) + 6) >> 4, ((max(0) - 9) >> 4) + 1);
            (y0, y1) = ((min(1) + 6) >> 4, ((max(1) - 9) >> 4) + 1);
        } else {
            let a = (s[1].x - s[0].x) * (s[2].y - s[0].y) - (s[2].x - s[0].x) * (s[1].y - s[0].y);
            area = if a > 0.0 { 1 } else if a < 0.0 { -1 } else { 0 };
            (x0, x1) = ((min(0) - 1) >> 4, ((max(0) + 1) >> 4) + 1);
            (y0, y1) = ((min(1) - 1) >> 4, ((max(1) + 1) >> 4) + 1);
        }
        if area == 0 {
            return false;
        }
        let front = area > 0;
        if !both && ((st.cull & 1 != 0 && !front) || (st.cull & 2 != 0 && front)) {
            return false;
        }
        let b = [x0.max(st.scissor[0]), y0.max(st.scissor[1]), x1.min(st.scissor[2]), y1.min(st.scissor[3])];
        if b[0] >= b[2] || b[1] >= b[3] {
            return false;
        }
        let r = &mut self.rect;
        *r = [r[0].min(b[0] as u16), r[1].max(b[2] as u16 - 1), r[2].min(b[1] as u16), r[3].max(b[3] as u16 - 1)];
        if self.dst {
            // Un triangle qui recouvre un précédent demande une nouvelle copie de l'image.
            match &mut self.boxed {
                Some(o) if b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3] && (self.over.len() >= 200 || self.over.iter().any(|q| overlap(q, &p))) => {
                    let o = *o;
                    self.splits.push((self.first, o));
                    self.boxed = Some(b);
                    self.over.clear();
                }
                Some(o) => *o = [o[0].min(b[0]), o[1].min(b[1]), o[2].max(b[2]), o[3].max(b[3])],
                None => self.boxed = Some(b),
            }
            self.over.push(p);
        }
        true
    }
    /// Fin des indices d'un triangle (début du suivant).
    fn split(&mut self, end: usize) {
        self.first = end;
    }
    fn emit(&self, out: &mut Vec<u32>, v: &OutVertex, s: &Scr, z: Option<f32>) -> u32 {
        let i = out.len() / self.stride;
        let (x, y) = (s.x, s.y);
        let z = match z {
            Some(z) if self.clamp => z,
            z => z.unwrap_or(s.z).clamp(0.0, 16777215.0),
        } / 16777216.0;
        out.extend_from_slice(&[x.to_bits(), y.to_bits(), z.to_bits()]);
        for c in 0..nchan(&self.st.key) {
            let b = |j: usize| ((v.col[c][j].clamp(0.0, 255.0) + 0.5) as u32) << (8 * j);
            out.push(b(0) | b(1) | b(2) | b(3));
        }
        for g in 0..ngen(&self.st.key) {
            let t = &v.tex[g];
            let k = &self.st.ssize[g];
            out.extend_from_slice(&[(t[0] * s.iw * (k[0] * 128.0)).to_bits(), (t[1] * s.iw * (k[1] * 128.0)).to_bits(), (t[2] * s.iw).to_bits()]);
        }
        i as u32
    }
}
