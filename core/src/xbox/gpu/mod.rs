//! NV2A sur le processeur graphique (wgpu) : mêmes triangles à l'écran que le dessin logiciel (`raster`), qui
//! reste la référence et le repli (réglages rares, appareil sans processeur graphique utilisable, XBOX_GPU=0).
//!
//! - `shader` : programmes (un par réglage des combineurs et des étages de texture) ; `pipes` : leur compilation
//!   par des fils à part et leur garde ; ici : surfaces, passes, envoi, relecture, affichage.
//!
//! Les sommets restent calculés par le processeur (programmes de sommets traduits, chaîne fixe, découpe, faces
//! cachées, points, lignes et quadrilatères en triangles) : ce module reçoit les triangles déjà à l'écran.
//!
//! Mémoire : chaque image ou profondeur dessinée ici est une surface, tenue à jour sur le processeur graphique
//! seulement (`gpu_new`). Ses octets ne reviennent en mémoire que si quelqu'un les lit : le programme ou le noyau
//! (pages gardées, voir `x86::mem::Mem::guard`), une texture décodée, une copie de blocs, le dessin logiciel de
//! repli, l'affichage sans vue. Une surface dont la mémoire a changé depuis (somme de contrôle) est renvoyée ici
//! avant de resservir. Deux surfaces qui se recouvrent en mémoire passent par elle.
mod pipes;
pub mod shader;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use self::pipes::{Pipes, COLOR, Z16};
use self::shader::*;
use super::raster::{swizzle, Draw, Surface, Tex, Vertex};
use crate::gpu_view::GpuView;
pub use crate::psp::gpu::log;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Sans profondeur bornée par le matériel (essai du repli : profondeur écrite par le programme).
    pub no_clamp: bool,
    /// Sans profondeur en flottants avec stencil (essai du repli : 24 bits du matériel).
    pub no_float: bool,
    /// Attendre les programmes en cours de compilation.
    pub wait: bool,
}

impl Opts {
    /// XBOX_GPU_API (vulkan, dx12), XBOX_GPU_OPTS (noclamp, nofloat, wait).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("XBOX_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        let has = |n: &str| std::env::var("XBOX_GPU_OPTS").is_ok_and(|v| v.split(',').any(|w| w == n));
        o.no_clamp = has("noclamp");
        o.no_float = has("nofloat");
        o.wait = has("wait");
        o
    }
}

/// Image ou profondeur tenue sur le processeur graphique.
struct Surf {
    depth: bool,
    addr: usize,
    pitch: usize,
    /// Couleur : format du NV2A (1 à 8) ; profondeur : 1 (16 bits) ou 2 (24 bits et stencil).
    fmt: u32,
    w: u32,
    h: u32,
    swizzled: bool,
    log_w: u32,
    log_h: u32,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    /// Profondeur seule et stencil seul (relecture).
    zview: Option<wgpu::TextureView>,
    sview: Option<wgpu::TextureView>,
    /// La texture est plus récente que la mémoire (pages gardées).
    gpu_new: bool,
    /// Le contenu de la texture est défini.
    valid: bool,
    /// Somme de la zone en mémoire quand elle égalait la texture.
    mem_hash: u64,
    used: u64,
}

impl Surf {
    fn bpp(&self) -> usize {
        if self.depth {
            if self.fmt == 1 {
                2
            } else {
                4
            }
        } else {
            Surface::bpp(self.fmt)
        }
    }
    fn at(&self, x: u32, y: u32) -> usize {
        if self.swizzled {
            self.addr + swizzle(x, y, self.log_w, self.log_h) as usize * self.bpp()
        } else {
            self.addr + y as usize * self.pitch + x as usize * self.bpp()
        }
    }
    /// Octets occupés en mémoire.
    fn range(&self) -> (usize, usize) {
        (self.addr, self.at(self.w - 1, self.h - 1) + self.bpp())
    }
}

fn hit(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Étendue en mémoire de l'image (ou de la profondeur) d'une surface du NV2A.
fn mem_range(s: &Surface, depth: bool) -> (usize, usize) {
    let b = if depth {
        if s.zeta_fmt == 1 {
            2
        } else {
            4
        }
    } else {
        Surface::bpp(s.color_fmt)
    };
    let (addr, pitch) = if depth { (s.zeta, s.zeta_pitch) } else { (s.color, s.color_pitch) };
    let last = if s.swizzled { swizzle(s.w as u32 - 1, s.h as u32 - 1, s.log_w, s.log_h) as usize * b } else { (s.h as usize - 1) * pitch + (s.w as usize - 1) * b };
    (addr, addr + last + b)
}

enum Cmd {
    Draw { pipe: wgpu::RenderPipeline, uni: u32, bg: wgpu::BindGroup, sc: [u32; 4], sref: u32, bc: [f32; 4], v0: u32, n: u32 },
    Clear { pipe: wgpu::RenderPipeline, uni: u32, sc: [u32; 4], sref: u32 },
}

struct Pass {
    c: usize,
    z: Option<usize>,
    cmds: Vec<Cmd>,
    /// Effacement de toute la surface en tête de passe (couleur, profondeur, stencil).
    load_c: Option<[f64; 4]>,
    load_z: Option<f32>,
    load_s: Option<u32>,
}

struct TexEntry {
    _tex: Arc<Tex>,
    view: wgpu::TextureView,
    used: u64,
}

#[derive(Default)]
pub struct Stats {
    pub draws: u64,
    pub clears: u64,
    pub soft: u64,
    pub passes: u64,
    pub submits: u64,
    pub downloads: u64,
    pub uploads: u64,
    pub hooks: u64,
    /// Tracés laissés au dessin logiciel pendant la compilation de leur programme.
    pub pending: u64,
    pub textures: u64,
    pub time: f64,
}

pub struct Gpu {
    pub name: String,
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    ram: usize,
    ram_len: usize,
    k: u32,
    max_dim: u32,
    clamp_ok: bool,
    /// Format de la profondeur sur 24 bits avec stencil.
    z24: wgpu::TextureFormat,
    ualign: usize,
    salign: usize,
    enc: Option<wgpu::CommandEncoder>,
    verts: Vec<u8>,
    ibuf: wgpu::Buffer,
    inds: Vec<u32>,
    unis: Vec<u8>,
    vbuf: wgpu::Buffer,
    ubuf: wgpu::Buffer,
    /// Réglages d'un tracé, et petit bloc (effacement, utilitaires), dans `ubuf`.
    ubg: wgpu::BindGroup,
    ubg_small: wgpu::BindGroup,
    bgl_tex: wgpu::BindGroupLayout,
    bgl_util: wgpu::BindGroupLayout,
    pipes: Pipes,
    surfs: Vec<Surf>,
    pass: Option<Pass>,
    texs: HashMap<usize, TexEntry>,
    tex_bgs: HashMap<[usize; 4], wgpu::BindGroup>,
    dummy_tex: wgpu::TextureView,
    dummy_c: wgpu::TextureView,
    dummy_z: wgpu::TextureView,
    dummy_u: wgpu::TextureView,
    clear_mod: wgpu::ShaderModule,
    clear_layout: wgpu::PipelineLayout,
    util_mod: wgpu::ShaderModule,
    util_layout: wgpu::PipelineLayout,
    util_pipes: HashMap<u32, wgpu::RenderPipeline>,
    show_pipe: wgpu::ComputePipeline,
    show_bgl: wgpu::BindGroupLayout,
    show_uni: wgpu::Buffer,
    lut_buf: wgpu::Buffer,
    readback: Option<(wgpu::Buffer, u64)>,
    /// Changements de garde à reporter sur la mémoire du processeur : (page, nombre, gardée).
    guards: Vec<(u32, u32, bool)>,
    view: Option<Arc<GpuView>>,
    frame_no: u64,
    last_uni: Option<u32>,
    pub stats: Stats,
    /// Attendre un programme en cours de compilation (essais, images reproductibles) au lieu de laisser le tracé
    /// au dessin logiciel.
    pub wait: bool,
    /// Essais : faute volontaire (0 : aucune).
    pub fault: u32,
}

fn tex2d(d: &wgpu::Device, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor { label: Some("nv2a"), size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: layers.max(1) }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[], texture_binding_view_dimension: None })
}

/// Octets r, v, b, a de la texture pour un pixel de la console (voir `pixel_from`).
fn pixel_to(fmt: u32, v: u32) -> [u8; 4] {
    let e = |c: u32, n: u32| ((c * 255 + n / 2) / n) as u8;
    match fmt {
        1 | 2 => {
            let a = (v >> 15 & 1) * 255;
            [e(v >> 10 & 31, 31), e(v >> 5 & 31, 31), e(v & 31, 31), if fmt == 2 { 255 - a as u8 } else { a as u8 }]
        }
        3 => [e(v >> 11 & 31, 31), e(v >> 5 & 63, 63), e(v & 31, 31), 0],
        5 => [(v >> 16) as u8, (v >> 8) as u8, v as u8, !(v >> 24) as u8],
        _ => [(v >> 16) as u8, (v >> 8) as u8, v as u8, (v >> 24) as u8],
    }
}
/// Pixel de la console pour les octets de la texture. La voie alpha des formats sans alpha garde le bit (ou
/// l'octet) libre : tel quel si un tracé y écrit 0, inversé s'il y écrit 1 (un tracé met toujours 0 ici).
fn pixel_from(fmt: u32, p: [u8; 4]) -> u32 {
    let q = |c: u8, n: u32| (c as u32 * n + 127) / 255;
    match fmt {
        1 => (p[3] as u32 >> 7) << 15 | q(p[0], 31) << 10 | q(p[1], 31) << 5 | q(p[2], 31),
        2 => (!p[3] as u32 >> 7 & 1) << 15 | q(p[0], 31) << 10 | q(p[1], 31) << 5 | q(p[2], 31),
        3 => q(p[0], 31) << 11 | q(p[1], 63) << 5 | q(p[2], 31),
        5 => (!p[3] as u32 & 0xFF) << 24 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32,
        _ => (p[3] as u32) << 24 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32,
    }
}
/// Le format garde un alpha que le mélange voit.
fn has_alpha(fmt: u32) -> bool {
    fmt >= 6
}

impl Gpu {
    pub fn new(ram: usize, ram_len: usize, dir: Option<&std::path::Path>, o: &Opts) -> Result<Box<Gpu>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match o.api {
            1 => wgpu::Backends::VULKAN,
            2 => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        if std::env::var_os("XBOX_GPU_CHECK").is_some() {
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
        let features = want(wgpu::Features::PIPELINE_CACHE) | if o.no_float { wgpu::Features::empty() } else { want(wgpu::Features::DEPTH32FLOAT_STENCIL8) } | if o.no_clamp { wgpu::Features::empty() } else { want(wgpu::Features::DEPTH_CLIP_CONTROL) };
        let limits = adapter.limits();
        if limits.max_texture_dimension_2d < 2048 {
            return Err("processeur graphique trop limité".into());
        }
        let ualign = UNI.next_multiple_of(limits.min_uniform_buffer_offset_alignment.max(16) as usize);
        let salign = limits.min_uniform_buffer_offset_alignment.max(32) as usize;
        let max_dim = limits.max_texture_dimension_2d;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("nv2a"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("nv2a, processeur graphique : {e}"))));
        let fixed = crate::gpu_cache::open(&device, &info, dir, "nv2a");
        let d = &device;
        let uni = |visibility, size: u64| wgpu::BindGroupLayoutEntry { binding: 0, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) }, count: None };
        let tex = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, count: None };
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let bgl0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("nv2a réglages"), entries: &[uni(vf, UNI as u64)] });
        let bgl_small = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("nv2a petit"), entries: &[uni(vf, 32)] });
        let a2 = wgpu::TextureViewDimension::D2Array;
        let bgl_tex = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("nv2a textures"), entries: &[tex(0, float, a2), tex(1, float, a2), tex(2, float, a2), tex(3, float, a2)] });
        let d2 = wgpu::TextureViewDimension::D2;
        let bgl_util = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("nv2a utilitaires"), entries: &[uni(vf, 32), tex(1, float, d2), tex(2, wgpu::TextureSampleType::Depth, d2), tex(3, wgpu::TextureSampleType::Uint, d2), tex(4, wgpu::TextureSampleType::Uint, d2)] });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nv2a"), bind_group_layouts: &[Some(&bgl0), Some(&bgl_tex)], ..Default::default() });
        let clear_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nv2a effacement"), bind_group_layouts: &[Some(&bgl_small)], ..Default::default() });
        let util_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nv2a utilitaires"), bind_group_layouts: &[Some(&bgl_util)], ..Default::default() });
        let clear_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("nv2a effacement"), source: wgpu::ShaderSource::Wgsl(CLEAR.into()) });
        let util_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("nv2a utilitaires"), source: wgpu::ShaderSource::Wgsl(UTIL.into()) });
        let show_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("nv2a affichage"), source: wgpu::ShaderSource::Wgsl(SHOW.into()) });
        let buf = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let show_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nv2a affichage"),
            entries: &[
                buf(0, wgpu::BufferBindingType::Uniform),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: float, view_dimension: d2, multisampled: false }, count: None },
                buf(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buf(3, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let show_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nv2a affichage"), bind_group_layouts: &[Some(&show_bgl)], ..Default::default() });
        let show_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("nv2a affichage"), layout: Some(&show_layout), module: &show_mod, entry_point: Some("show"), compilation_options: Default::default(), cache: crate::gpu_cache::of(&fixed) });
        let show_uni = d.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a affichage"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let lut_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a table"), size: 1024, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let vbuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a sommets"), size: 4 << 20, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ibuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a numéros"), size: 1 << 20, usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ubuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a réglages"), size: 1 << 20, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (ubg, ubg_small) = Self::uni_groups(d, &bgl0, &bgl_small, &ubuf);
        let tb = wgpu::TextureUsages::TEXTURE_BINDING;
        let dummy_tex = tex2d(d, 1, 1, 1, COLOR, tb).create_view(&wgpu::TextureViewDescriptor { dimension: Some(a2), ..Default::default() });
        let dummy_c = tex2d(d, 1, 1, 1, COLOR, tb).create_view(&Default::default());
        let dummy_z = tex2d(d, 1, 1, 1, Z16, tb).create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
        let dummy_u = tex2d(d, 1, 1, 1, wgpu::TextureFormat::R32Uint, tb).create_view(&Default::default());
        let clamp_ok = features.contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        let z24 = if features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) { wgpu::TextureFormat::Depth32FloatStencil8 } else { wgpu::TextureFormat::Depth24PlusStencil8 };
        let pipes = Pipes::new(d, &info, layout, features.contains(wgpu::Features::PIPELINE_CACHE), dir, clamp_ok as u32 | (o.no_float as u32) << 1, z24);
        Ok(Box::new(Gpu {
            name: format!("{} ({:?})", info.name, info.backend),
            instance,
            fixed,
            adapter,
            ram,
            ram_len,
            k: 1,
            max_dim,
            clamp_ok,
            z24,
            ualign,
            salign,
            enc: None,
            verts: Vec::new(),
            ibuf,
            inds: Vec::new(),
            unis: Vec::new(),
            vbuf,
            ubuf,
            ubg,
            ubg_small,
            bgl_tex,
            bgl_util,
            pipes,
            surfs: Vec::new(),
            pass: None,
            texs: HashMap::new(),
            tex_bgs: HashMap::new(),
            dummy_tex,
            dummy_c,
            dummy_z,
            dummy_u,
            clear_mod,
            clear_layout,
            util_mod,
            util_layout,
            util_pipes: HashMap::new(),
            show_pipe,
            show_bgl,
            show_uni,
            lut_buf,
            readback: None,
            guards: Vec::new(),
            view: None,
            frame_no: 0,
            last_uni: None,
            stats: Stats::default(),
            wait: o.wait || cfg!(test),
            fault: 0,
            device,
            queue,
        }))
    }

    fn uni_groups(d: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, bgl_small: &wgpu::BindGroupLayout, ubuf: &wgpu::Buffer) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let g = |l: &wgpu::BindGroupLayout, size: u64| d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: ubuf, offset: 0, size: wgpu::BufferSize::new(size) }) }] });
        (g(bgl0, UNI as u64), g(bgl_small, 32))
    }

    // --- Envoi ---

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        if self.enc.is_none() {
            self.enc = Some(self.device.create_command_encoder(&Default::default()));
        }
        self.enc.as_mut().unwrap()
    }
    /// Bloc de réglages ajouté ; rend son décalage. Un bloc égal au précédent n'est pas répété.
    fn uniform(&mut self, d: &[u8]) -> u32 {
        if d.len() == UNI {
            if let Some(at) = self.last_uni {
                if &self.unis[at as usize..at as usize + UNI] == d {
                    return at;
                }
            }
        }
        let at = self.unis.len();
        self.unis.extend_from_slice(d);
        // Petit bloc : à l'alignement du matériel seulement (les effacements sont nombreux).
        let n = self.unis.len().next_multiple_of(if d.len() == UNI { self.ualign } else { self.salign });
        self.unis.resize(n, 0);
        if d.len() == UNI {
            self.last_uni = Some(at as u32);
        }
        at as u32
    }
    /// Place pour `v` octets de sommets et un bloc de réglages dans l'envoi en cours (sinon : envoi d'abord, la
    /// passe en cours reprend ensuite).
    fn room(&mut self, v: usize, i: usize) {
        if self.verts.len() + v <= self.vbuf.size() as usize && 4 * (self.inds.len() + i) <= self.ibuf.size() as usize && self.unis.len() + 2 * self.ualign + 4096 <= self.ubuf.size() as usize {
            return;
        }
        let again = self.pass.as_ref().map(|p| (p.c, p.z));
        self.flush();
        if v > self.vbuf.size() as usize {
            self.vbuf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a sommets"), size: (v as u64).next_power_of_two(), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if 4 * i > self.ibuf.size() as usize {
            self.ibuf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a numéros"), size: (4 * i as u64).next_power_of_two(), usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if let Some((c, z)) = again {
            self.pass = Some(Pass { c, z, cmds: Vec::new(), load_c: None, load_z: None, load_s: None });
        }
    }
    /// Passe en cours encodée.
    fn end_pass(&mut self) {
        let Some(p) = self.pass.take() else { return };
        if p.cmds.is_empty() && p.load_c.is_none() && p.load_z.is_none() && p.load_s.is_none() {
            return;
        }
        self.stats.passes += 1;
        let cview = self.surfs[p.c].view.clone();
        let zv = p.z.map(|z| (self.surfs[z].view.clone(), self.surfs[z].fmt != 1));
        let (vbuf, ibuf, ubg, ubg_small) = (self.vbuf.clone(), self.ibuf.clone(), self.ubg.clone(), self.ubg_small.clone());
        let k = self.k;
        let (tw, th) = (self.surfs[p.c].w * k, self.surfs[p.c].h * k);
        let load_c = match p.load_c {
            Some(c) => wgpu::LoadOp::Clear(wgpu::Color { r: c[0], g: c[1], b: c[2], a: c[3] }),
            None => wgpu::LoadOp::Load,
        };
        let store = wgpu::StoreOp::Store;
        let mut rp = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cview, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: load_c, store } })],
            depth_stencil_attachment: zv.as_ref().map(|(v, stencil)| wgpu::RenderPassDepthStencilAttachment {
                view: v,
                depth_ops: Some(wgpu::Operations { load: p.load_z.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store }),
                stencil_ops: stencil.then_some(wgpu::Operations { load: p.load_s.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_vertex_buffer(0, vbuf.slice(..));
        rp.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
        // Seuls les réglages qui changent d'une commande à l'autre sont redonnés.
        let mut lsc = None;
        let mut lsref = None;
        let mut last: Option<&Cmd> = None;
        for c in &p.cmds {
            let (sc, sref) = match c {
                Cmd::Draw { sc, sref, .. } | Cmd::Clear { sc, sref, .. } => (*sc, *sref),
            };
            let (x0, y0) = ((sc[0] * k).min(tw), (sc[1] * k).min(th));
            let (x1, y1) = ((sc[2] * k).min(tw), (sc[3] * k).min(th));
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            if lsc.replace((x0, y0, x1, y1)) != Some((x0, y0, x1, y1)) {
                rp.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
            }
            if lsref.replace(sref) != Some(sref) {
                rp.set_stencil_reference(sref);
            }
            let before = last.replace(c);
            match c {
                Cmd::Draw { pipe, uni, bg, bc, v0, n, .. } => {
                    // Après un effacement (autres dispositions), tout est redonné.
                    let l = match before {
                        Some(Cmd::Draw { pipe, uni, bg, bc, .. }) => Some((pipe, uni, bg, bc)),
                        _ => None,
                    };
                    if l.is_none_or(|l| l.0 != pipe) {
                        rp.set_pipeline(pipe);
                    }
                    if l.is_none_or(|l| l.1 != uni) {
                        rp.set_bind_group(0, &ubg, &[*uni]);
                    }
                    if l.is_none_or(|l| l.2 != bg) {
                        rp.set_bind_group(1, bg, &[]);
                    }
                    if l.is_none_or(|l| l.3.map(f32::to_bits) != bc.map(f32::to_bits)) {
                        rp.set_blend_constant(wgpu::Color { r: bc[0] as f64, g: bc[1] as f64, b: bc[2] as f64, a: bc[3] as f64 });
                    }
                    rp.draw_indexed(*v0..*v0 + *n, 0, 0..1);
                }
                Cmd::Clear { pipe, uni, .. } => {
                    rp.set_pipeline(pipe);
                    rp.set_bind_group(0, &ubg_small, &[*uni]);
                    rp.draw(0..3, 0..1);
                }
            }
        }
    }
    /// Commandes encodées envoyées, avec leurs sommets et leurs réglages (une seule écriture de chaque).
    fn submit(&mut self) {
        let Some(enc) = self.enc.take() else { return };
        if !self.verts.is_empty() {
            let n = self.verts.len().next_multiple_of(4);
            self.verts.resize(n, 0);
            self.queue.write_buffer(&self.vbuf, 0, &self.verts);
        }
        if !self.inds.is_empty() {
            self.queue.write_buffer(&self.ibuf, 0, bytemuck::cast_slice(&self.inds));
        }
        if !self.unis.is_empty() {
            self.queue.write_buffer(&self.ubuf, 0, &self.unis);
        }
        self.queue.submit([enc.finish()]);
        self.verts.clear();
        self.inds.clear();
        self.unis.clear();
        self.last_uni = None;
        self.stats.submits += 1;
    }
    /// Tout ce qui est enregistré part.
    pub fn flush(&mut self) {
        self.end_pass();
        self.submit();
    }

    // --- Surfaces ---

    fn surf_index(&mut self, depth: bool, s: &Surface) -> usize {
        let (addr, pitch, fmt) = if depth { (s.zeta, s.zeta_pitch, if s.zeta_fmt == 1 { 1 } else { 2 }) } else { (s.color, s.color_pitch, s.color_fmt) };
        let (w, h) = (s.w as u32, s.h as u32);
        if let Some(i) = self.surfs.iter().position(|q| q.depth == depth && q.addr == addr && q.pitch == pitch && q.fmt == fmt && q.w == w && q.h == h && q.swizzled == s.swizzled && (!s.swizzled || (q.log_w == s.log_w && q.log_h == s.log_h))) {
            return i;
        }
        let k = self.k;
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let format = if !depth {
            COLOR
        } else if fmt == 1 {
            Z16
        } else {
            self.z24
        };
        let tex = tex2d(&self.device, w * k, h * k, 1, format, if depth { wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING } else { usage });
        let view = tex.create_view(&Default::default());
        let zview = depth.then(|| tex.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() }));
        let sview = (depth && fmt != 1).then(|| tex.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::StencilOnly, ..Default::default() }));
        self.surfs.push(Surf { depth, addr, pitch, fmt, w, h, swizzled: s.swizzled, log_w: s.log_w, log_h: s.log_h, tex, view, zview, sview, gpu_new: false, valid: false, mem_hash: 0, used: self.frame_no });
        self.surfs.len() - 1
    }
    /// Surface oubliée (ramenée en mémoire d'abord) ; les numéros de la passe en cours suivent.
    fn drop_surf(&mut self, i: usize) {
        if self.surfs[i].gpu_new {
            let cur = self.pass.as_ref().map(|p| (p.c, p.z));
            self.download(i);
            if let Some((c, z)) = cur {
                self.pass = Some(Pass { c, z, cmds: Vec::new(), load_c: None, load_z: None, load_s: None });
            }
        }
        self.surfs.remove(i);
        if let Some(p) = self.pass.as_mut() {
            let fix = |j: usize| if j > i { j - 1 } else { j };
            p.c = fix(p.c);
            p.z = p.z.map(fix);
        }
    }
    fn mem(&self, a: usize, n: usize) -> &[u8] {
        let a = a.min(self.ram_len);
        let n = n.min(self.ram_len - a);
        // SAFETY : borne vérifiée ; mémoire de la console, vivante autant que la machine.
        unsafe { std::slice::from_raw_parts((self.ram + a) as *const u8, n) }
    }
    fn zone_hash(&self, i: usize) -> u64 {
        let r = self.surfs[i].range();
        crate::jit::hash_mem(self.mem(r.0, r.1 - r.0))
    }
    fn guard(&mut self, i: usize, on: bool) {
        let r = self.surfs[i].range();
        let (a, b) = ((r.0 >> 12) as u32, ((r.1 - 1) >> 12) as u32);
        self.guards.push((a, b - a + 1, on));
    }
    /// Changements de garde depuis le dernier appel.
    pub fn take_guards(&mut self, out: &mut Vec<(u32, u32, bool)>) {
        out.append(&mut self.guards);
    }

    /// La surface `i` va être dessinée : elle devient plus récente que la mémoire. `overwrite` : tout son contenu
    /// est remplacé (rien à renvoyer d'abord).
    fn claim(&mut self, i: usize, overwrite: bool) {
        self.surfs[i].used = self.frame_no;
        if self.surfs[i].gpu_new {
            return;
        }
        // Autres surfaces au même endroit, plus récentes que la mémoire : ramenées d'abord.
        let r = self.surfs[i].range();
        for j in 0..self.surfs.len() {
            if j != i && self.surfs[j].gpu_new && hit(self.surfs[j].range(), r) {
                self.download(j);
            }
        }
        if !overwrite && (!self.surfs[i].valid || self.zone_hash(i) != self.surfs[i].mem_hash) && self.fault != 4 {
            self.upload(i);
        }
        self.surfs[i].gpu_new = true;
        self.surfs[i].valid = true;
        self.guard(i, true);
    }

    fn util_pipe(&mut self, id: u32) -> wgpu::RenderPipeline {
        if let Some(p) = self.util_pipes.get(&id) {
            return p.clone();
        }
        use wgpu::{CompareFunction as C, StencilOperation as S};
        let none = wgpu::StencilFaceState::IGNORE;
        let ds = |format, write: bool, stencil: wgpu::StencilState| Some(wgpu::DepthStencilState { format, depth_write_enabled: Some(write), depth_compare: Some(C::Always), stencil, bias: Default::default() });
        let z24 = self.z24;
        let zf = move |kind: u32| if kind == 1 { Z16 } else { z24 };
        // 0 relecture de l'image, 1 de la profondeur, 2 renvoi de l'image, 3-4 de la profondeur (16, 24 bits),
        // 8-15 d'un bit du stencil ; 0x100 | masque | profondeur << 4 | écritures << 6 : effacement.
        let (module, layout, fs, color, depth): (_, _, &str, Option<wgpu::ColorWrites>, Option<wgpu::DepthStencilState>) = match id {
            0 => (&self.util_mod, &self.util_layout, "read_c", Some(wgpu::ColorWrites::ALL), None),
            1 => (&self.util_mod, &self.util_layout, "read_z", Some(wgpu::ColorWrites::ALL), None),
            2 => (&self.util_mod, &self.util_layout, "up_c", Some(wgpu::ColorWrites::ALL), None),
            3 | 4 => (&self.util_mod, &self.util_layout, "up_z", None, ds(zf(id - 2), true, Default::default())),
            8..=15 => {
                let face = wgpu::StencilFaceState { compare: C::Always, fail_op: S::Keep, depth_fail_op: S::Keep, pass_op: S::Replace };
                (&self.util_mod, &self.util_layout, "up_s", None, ds(self.z24, false, wgpu::StencilState { front: face, back: face, read_mask: 0xFF, write_mask: 1 << (id - 8) }))
            }
            _ => {
                let mut w = wgpu::ColorWrites::empty();
                for (b, c) in [wgpu::ColorWrites::RED, wgpu::ColorWrites::GREEN, wgpu::ColorWrites::BLUE, wgpu::ColorWrites::ALPHA].into_iter().enumerate() {
                    if id >> b & 1 != 0 {
                        w |= c;
                    }
                }
                let zkind = id >> 4 & 3;
                let face = if id >> 7 & 1 != 0 { wgpu::StencilFaceState { compare: C::Always, fail_op: S::Keep, depth_fail_op: S::Keep, pass_op: S::Replace } } else { none };
                let depth = if zkind == 0 { None } else { ds(zf(zkind), id >> 6 & 1 != 0, if zkind == 2 { wgpu::StencilState { front: face, back: face, read_mask: 0xFF, write_mask: 0xFF } } else { Default::default() }) };
                (&self.clear_mod, &self.clear_layout, "clear_c", Some(w), depth)
            }
        };
        let targets = [color.map(|write_mask| wgpu::ColorTargetState { format: COLOR, blend: None, write_mask })];
        let p = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("nv2a utilitaire"),
            layout: Some(layout),
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: depth,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs), compilation_options: Default::default(), targets: if color.is_some() { &targets } else { &[] } }),
            multiview_mask: None,
            cache: crate::gpu_cache::of(&self.fixed),
        });
        self.util_pipes.insert(id, p.clone());
        p
    }
    fn util_group(&self, c: &wgpu::TextureView, z: &wgpu::TextureView, s: &wgpu::TextureView, u: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_util,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.ubuf, offset: 0, size: wgpu::BufferSize::new(32) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(c) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(z) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(s) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(u) },
            ],
        })
    }
    /// Bloc de 32 octets des utilitaires.
    fn small(&mut self, a: [f32; 4], b: [u32; 4]) -> u32 {
        let mut d = [0u8; 32];
        d[..16].copy_from_slice(bytemuck::cast_slice(&a));
        d[16..].copy_from_slice(bytemuck::cast_slice(&b));
        self.uniform(&d)
    }

    /// Texture de la surface `i` ramenée en mémoire, dans le format de la console.
    fn download(&mut self, i: usize) {
        let t0 = std::time::Instant::now();
        self.end_pass();
        self.stats.downloads += 1;
        let (w, h, depth, fmt) = (self.surfs[i].w, self.surfs[i].h, self.surfs[i].depth, self.surfs[i].fmt);
        // Image à l'échelle 1 : copie directe ; sinon une passe la ramène (ou range la profondeur en octets).
        let src = if !depth && self.k == 1 {
            self.surfs[i].tex.clone()
        } else {
            self.room(0, 0);
            let t = tex2d(&self.device, w, h, 1, COLOR, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
            let tv = t.create_view(&Default::default());
            let s = &self.surfs[i];
            let bg = if depth { self.util_group(&self.dummy_c, s.zview.as_ref().unwrap(), s.sview.as_ref().unwrap_or(&self.dummy_u), &self.dummy_u) } else { self.util_group(&s.view, &self.dummy_z, &self.dummy_u, &self.dummy_u) };
            let pipe = self.util_pipe(depth as u32);
            let off = self.small([0.0; 4], [self.k, (depth && fmt == 1) as u32, 0, 0]);
            let mut rp = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &tv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&pipe);
            rp.set_bind_group(0, &bg, &[off]);
            rp.draw(0..3, 0..1);
            drop(rp);
            t
        };
        let row = (w as u64 * 4).next_multiple_of(256);
        let bytes = row * h as u64;
        if self.readback.as_ref().is_none_or(|b| b.1 < bytes) {
            let n = bytes.next_power_of_two().max(1 << 20);
            self.readback = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("nv2a lecture"), size: n, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), n));
        }
        let rb = self.readback.as_ref().unwrap().0.clone();
        self.encoder().copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &src, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: None } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.submit();
        let sl = rb.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(data) = sl.get_mapped_range() {
            let s = &self.surfs[i];
            let b = s.bpp();
            let ram = self.ram as *mut u8;
            for y in 0..h {
                let line = &data[(y as u64 * row) as usize..][..w as usize * 4];
                // Ligne entière d'un coup quand la disposition est celle de la texture.
                if !s.swizzled && b == 4 && (depth || fmt == 4 || fmt >= 6) {
                    let a = s.at(0, y);
                    if a + line.len() <= self.ram_len {
                        // SAFETY : borne vérifiée.
                        let out = unsafe { std::slice::from_raw_parts_mut(ram.add(a), line.len()) };
                        if depth {
                            out.copy_from_slice(line);
                        } else {
                            for (o, p) in out.chunks_exact_mut(4).zip(line.chunks_exact(4)) {
                                o.copy_from_slice(&[p[2], p[1], p[0], p[3]]);
                            }
                        }
                        continue;
                    }
                }
                for x in 0..w {
                    let p: [u8; 4] = line[x as usize * 4..][..4].try_into().unwrap();
                    let v = if depth { u32::from_le_bytes(p) } else { pixel_from(fmt, p) };
                    let a = s.at(x, y);
                    if a + b > self.ram_len {
                        continue;
                    }
                    // SAFETY : borne vérifiée.
                    unsafe {
                        match b {
                            4 => (ram.add(a) as *mut u32).write_unaligned(v),
                            2 => (ram.add(a) as *mut u16).write_unaligned(v as u16),
                            _ => *ram.add(a) = v as u8,
                        }
                    }
                }
            }
        }
        rb.unmap();
        self.surfs[i].gpu_new = false;
        self.surfs[i].mem_hash = self.zone_hash(i);
        self.guard(i, false);
        self.stats.time += t0.elapsed().as_secs_f64();
    }

    /// Mémoire de la surface `i` renvoyée dans sa texture.
    fn upload(&mut self, i: usize) {
        self.stats.uploads += 1;
        let (w, h, depth, fmt) = (self.surfs[i].w, self.surfs[i].h, self.surfs[i].depth, self.surfs[i].fmt);
        let s = &self.surfs[i];
        let b = s.bpp();
        let mut px = vec![0u8; (w * h) as usize * 4];
        let ram = self.ram as *const u8;
        let mut stencil = false;
        for y in 0..h {
            for x in 0..w {
                let a = s.at(x, y);
                if a + b > self.ram_len {
                    continue;
                }
                // SAFETY : borne vérifiée.
                let v = unsafe {
                    match b {
                        4 => (ram.add(a) as *const u32).read_unaligned(),
                        2 => (ram.add(a) as *const u16).read_unaligned() as u32,
                        _ => *ram.add(a) as u32,
                    }
                };
                stencil |= v & 0xFF != 0;
                let o = if depth { v.to_le_bytes() } else { pixel_to(fmt, v) };
                px[(y * w + x) as usize * 4..][..4].copy_from_slice(&o);
            }
        }
        let k = self.k;
        let put = |q: &wgpu::Queue, t: &wgpu::Texture| {
            q.write_texture(wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, &px, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        };
        if !depth && k == 1 {
            // Les écritures de la file précèdent les commandes en attente : celles-ci partent d'abord.
            self.flush_keep();
            put(&self.queue, &self.surfs[i].tex);
            return;
        }
        self.room(0, 0);
        let st = tex2d(&self.device, w, h, 1, if depth { wgpu::TextureFormat::R32Uint } else { COLOR }, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        put(&self.queue, &st);
        let sv = st.create_view(&Default::default());
        let view = self.surfs[i].view.clone();
        let bg = if depth { self.util_group(&self.dummy_c, &self.dummy_z, &self.dummy_u, &sv) } else { self.util_group(&sv, &self.dummy_z, &self.dummy_u, &self.dummy_u) };
        if !depth {
            let pipe = self.util_pipe(2);
            let off = self.small([0.0; 4], [k, 0, 0, 0]);
            let mut rp = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&pipe);
            rp.set_bind_group(0, &bg, &[off]);
            rp.draw(0..3, 0..1);
            return;
        }
        let z16 = fmt == 1;
        let pipe = self.util_pipe(if z16 { 3 } else { 4 });
        let off = self.small([0.0; 4], [k, z16 as u32, 0, 0]);
        // Stencil : un bit par tracé (seule la référence et le masque d'écriture le posent).
        let bits: Vec<(wgpu::RenderPipeline, u32)> = if !z16 && stencil { (0..8).map(|b| (self.util_pipe(8 + b), self.small([0.0; 4], [k, 0, 1 << b, 0]))).collect() } else { Vec::new() };
        let mut rp = self.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: (!z16).then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&pipe);
        rp.set_bind_group(0, &bg, &[off]);
        rp.draw(0..3, 0..1);
        rp.set_stencil_reference(0xFF);
        for (p, off) in &bits {
            rp.set_pipeline(p);
            rp.set_bind_group(0, &bg, &[*off]);
            rp.draw(0..3, 0..1);
        }
    }
    /// Envoi de ce qui est enregistré ; la passe en cours (vide) reste ouverte.
    fn flush_keep(&mut self) {
        let again = self.pass.as_ref().map(|p| (p.c, p.z));
        self.flush();
        if let Some((c, z)) = again {
            self.pass = Some(Pass { c, z, cmds: Vec::new(), load_c: None, load_z: None, load_s: None });
        }
    }

    /// Quelqu'un va lire (ou écrire) ces octets : les surfaces plus récentes que la mémoire y reviennent.
    pub fn need_mem(&mut self, addr: usize, n: usize) {
        let r = (addr, addr + n);
        for i in 0..self.surfs.len() {
            if self.surfs[i].gpu_new && hit(self.surfs[i].range(), r) {
                self.download(i);
            }
        }
    }
    /// Accès du programme à une page gardée.
    pub fn page_hit(&mut self, page: u32) {
        self.stats.hooks += 1;
        self.need_mem((page as usize) << 12, 4096);
    }
    /// Le dessin logiciel va servir sur cette surface : tout ce qui la touche revient en mémoire.
    pub fn soft(&mut self, s: &Surface) {
        self.stats.soft += 1;
        self.end_pass();
        if s.color_fmt != 0 && s.w > 0 && s.h > 0 {
            let r = mem_range(s, false);
            self.need_mem(r.0, r.1.saturating_sub(r.0));
            if s.zeta_pitch != 0 || s.swizzled {
                let r = mem_range(s, true);
                self.need_mem(r.0, r.1.saturating_sub(r.0));
            }
        }
    }
    /// Tout revient en mémoire (changement d'échelle, fin).
    pub fn sync_all(&mut self) {
        for i in 0..self.surfs.len() {
            if self.surfs[i].gpu_new {
                self.download(i);
            }
        }
        self.flush();
    }

    // --- Dessin ---

    /// La surface peut-elle être tenue ici ? Rend (image seule ou avec profondeur).
    fn surface_ok(&self, s: &Surface) -> Option<bool> {
        if !(1..=8).contains(&s.color_fmt) || s.w <= 0 || s.h <= 0 || (s.color_pitch == 0 && !s.swizzled) {
            return None;
        }
        if s.w as u32 * self.k > self.max_dim || s.h as u32 * self.k > self.max_dim {
            return None;
        }
        let c = mem_range(s, false);
        if c.1 > self.ram_len {
            return None;
        }
        if s.zeta_pitch == 0 {
            return Some(false);
        }
        let z = mem_range(s, true);
        Some(z.1 <= self.ram_len && !hit(c, z))
    }

    /// Passe sur cette surface (la passe en cours si c'est la même).
    fn target(&mut self, s: &Surface, zeta: bool, use_z: bool, over_c: bool, over_z: bool) {
        // Mémoire bornée : les surfaces les plus anciennes repartent en mémoire.
        while self.surfs.len() >= 12 {
            let cur = self.pass.as_ref().map(|p| (p.c, p.z));
            let Some(old) = (0..self.surfs.len()).filter(|&i| cur.is_none_or(|(c, z)| i != c && Some(i) != z)).min_by_key(|&i| self.surfs[i].used) else { break };
            self.drop_surf(old);
        }
        let c = self.surf_index(false, s);
        let z = zeta.then(|| self.surf_index(true, s));
        if !self.pass.as_ref().is_some_and(|p| p.c == c && p.z == z) {
            self.end_pass();
        }
        self.claim(c, over_c);
        if let (Some(z), true) = (z, use_z) {
            self.claim(z, over_z);
        }
        if self.pass.is_none() {
            self.pass = Some(Pass { c, z, cmds: Vec::new(), load_c: None, load_z: None, load_s: None });
        }
    }

    fn tex_view(&mut self, t: &Arc<Tex>) -> usize {
        let id = Arc::as_ptr(t) as usize;
        let frame = self.frame_no;
        if let Some(e) = self.texs.get_mut(&id) {
            e.used = frame;
            return id;
        }
        self.stats.textures += 1;
        let tex = tex2d(&self.device, t.w, t.h, t.faces, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let n = (t.w * t.h * t.faces) as usize;
        if t.px.len() >= n {
            self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, bytemuck::cast_slice(&t.px[..n]), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(t.w * 4), rows_per_image: Some(t.h) }, wgpu::Extent3d { width: t.w, height: t.h, depth_or_array_layers: t.faces });
        }
        let view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        self.texs.insert(id, TexEntry { _tex: t.clone(), view, used: frame });
        id
    }

    /// Réglage de la chaîne pour ce tracé ; None : le dessin logiciel s'en charge.
    fn key(&self, d: &Draw, zeta: bool) -> Option<(Key, bool, [f32; 4])> {
        let s = &d.surf;
        let mut k: Key = [0; KEY];
        k[..8].copy_from_slice(&d.cfg.color_i);
        k[8..16].copy_from_slice(&d.cfg.color_o);
        k[16..24].copy_from_slice(&d.cfg.alpha_i);
        k[24..32].copy_from_slice(&d.cfg.alpha_o);
        k[32] = d.cfg.control;
        k[33] = d.cfg.fin0;
        k[34] = d.cfg.fin1;
        let mut discard = d.alpha_test;
        for st in 0..4 {
            k[K_STAGES] |= (d.stages[st] & 31) << (5 * st);
            if let Some(t) = &d.samplers[st] {
                if t.tex.w > self.max_dim || t.tex.h > self.max_dim || t.tex.w == 0 || t.tex.h == 0 {
                    return None;
                }
                k[K_STAGES] |= 1 << (20 + st);
                let side = |w: u32| if matches!(w, 1 | 2 | 4) { w } else { 3 };
                let mut x = side(if self.fault == 2 { t.wrap[1] } else { t.wrap[0] }) | side(t.wrap[1]) << 3;
                let pow2 = |n: u32, b: u32| if n.is_power_of_two() { b } else { 0 };
                x |= pow2(t.tex.w, T_POW2X) | pow2(t.tex.h, T_POW2Y);
                x |= if t.smooth { T_LINEAR } else { 0 };
                // Seulement ce dont le programme se sert : moins de programmes différents.
                x &= match d.stages[st] & 31 {
                    0 | 4 | 5 => 0,
                    3 => T_LINEAR,
                    _ => !0,
                };
                if d.stages[st] & 31 == 3 {
                    x |= t.tex.faces.min(7) << T_FACES_SHIFT;
                }
                k[K_TEX + st] = x | if t.alpha_kill { T_KILL } else { 0 };
                discard |= t.alpha_kill;
            }
            discard |= d.stages[st] == 5;
            if matches!(d.stages[st], 6 | 7) {
                k[K_INPUT] = d.input & 0x31_0000;
            }
        }
        let z24 = s.zeta_fmt != 1;
        let has_zeta = s.zeta_pitch > 0 && (d.depth_test || d.stencil);
        if has_zeta && !zeta {
            return None;
        }
        let no_alpha = !has_alpha(s.color_fmt);
        let mut flags = 0;
        let mut bc = d.blend_color;
        let mut b = 0;
        if d.blend {
            let (sf, df) = (pipes::factor_code(d.sfactor), pipes::factor_code(d.dfactor));
            // Facteur absent du matériel, ou constante vue comme couleur et comme alpha à la fois.
            let (ca, cc) = ([sf, df].iter().any(|f| *f >= 13), [sf, df].iter().any(|f| matches!(*f, 11 | 12)));
            if (df == 10 && !no_alpha) || (ca && cc) {
                return None;
            }
            if ca {
                bc = [bc[3]; 4];
            }
            let eq = match d.equation {
                0x8007 => 1,
                0x8008 => 2,
                0x800A => 3,
                0x800B | 0xF005 => 4,
                _ => 0,
            };
            let (sf, df) = if self.fault == 3 && sf == 4 { (5, df) } else { (sf, df) };
            b |= B_ON | sf << B_SF_SHIFT | df << B_DF_SHIFT | eq << B_EQ_SHIFT;
            flags |= 3 << F_QUANT_SHIFT;
        } else {
            flags |= match s.color_fmt {
                1 | 2 => 1,
                3 => 2,
                _ => 0,
            } << F_QUANT_SHIFT;
            if no_alpha {
                flags |= F_ALPHA0;
            }
        }
        if no_alpha {
            b |= B_NO_ALPHA;
        }
        // Masque d'écriture (A R V B) vers les voies de la texture.
        let m = d.color_mask;
        let alpha_bit = m >> 24 & 1 != 0 && s.color_fmt != 3;
        b |= ((m >> 16 & 1) | (m >> 8 & 1) << 1 | (m & 1) << 2 | (alpha_bit as u32) << 3) << B_MASK_SHIFT;
        let zkind = if !zeta {
            0
        } else if z24 {
            2
        } else {
            1
        };
        b |= zkind << B_ZKIND_SHIFT;
        let mut dk = 7;
        if has_zeta {
            if d.depth_test {
                dk = d.depth_func & 7;
                if self.fault == 1 && dk == 1 {
                    dk = 3;
                }
                if d.depth_write {
                    dk |= D_WRITE;
                }
                if !d.z_clip {
                    if self.clamp_ok {
                        b |= B_UNCLIPPED;
                    } else {
                        flags |= F_ZFRAG;
                    }
                }
            }
            if d.stencil && z24 {
                let ops = d.st_ops.map(pipes::stencil_code);
                // Un pixel écarté par le programme ne touche pas au stencil du matériel, alors que le dessin
                // logiciel applique d'abord les opérations d'échec ; référence hors de 8 bits : de même.
                if (discard && (ops[0] != 0 || ops[1] != 0)) || d.st_ref & d.st_mask & !0xFF != 0 {
                    return None;
                }
                let ops = if self.fault == 5 { [ops[0], ops[2], ops[1]] } else { ops };
                dk |= D_STENCIL | (d.st_func & 7) << D_SFUNC_SHIFT | ops[0] << D_OPS_SHIFT | ops[1] << (D_OPS_SHIFT + 3) | ops[2] << (D_OPS_SHIFT + 6);
                k[K_SMASK] = d.st_mask & 0xFF | (d.st_wmask & 0xFF) << 8;
            }
        }
        if !d.clips.is_empty() && (d.clips.len() > 1 || d.clip_exclude) {
            if d.clips.len() > 8 {
                return None;
            }
            flags |= F_CLIPS;
        }
        let func = if d.alpha_test { d.alpha_func & 7 } else { 7 };
        k[K_TEST] = if self.fault == 6 && func == 4 { 1 } else { func } | if d.fog { A_FOG } else { 0 };
        k[K_FLAGS] = flags;
        k[K_BLEND] = b;
        k[K_DEPTH] = dk;
        Some((k, has_zeta, bc))
    }

    /// Triangles dessinés ici (faux : réglage que seul le dessin logiciel sait faire ; rien n'est changé).
    pub fn draw(&mut self, d: &Draw, verts: &[Vertex], tris: &[[u32; 3]], flat: Option<usize>) -> bool {
        let t0 = std::time::Instant::now();
        let s = &d.surf;
        let Some(zeta) = self.surface_ok(s) else { return false };
        let Some((key, use_z, bc)) = self.key(d, zeta) else { return false };
        // Programme pas encore compilé : le dessin logiciel fait ce tracé (même image), sans attendre.
        let pipe = if self.wait {
            self.pipes.get(&key)
        } else {
            match self.pipes.try_get(&key) {
                Some(p) => p,
                None => {
                    self.stats.pending += 1;
                    return false;
                }
            }
        };
        let flat = flat.filter(|_| d.flat);
        self.room(if flat.is_some() { tris.len() * 3 } else { verts.len() } * VSIZE as usize, tris.len() * 3);
        self.target(s, zeta, use_z, false, false);
        // Réglages.
        let mut u = [0u8; UNI];
        let f = |u: &mut [u8; UNI], at: usize, v: &[f32]| u[at..at + 4 * v.len()].copy_from_slice(bytemuck::cast_slice(v));
        let w = |u: &mut [u8; UNI], at: usize, v: &[u32]| u[at..at + 4 * v.len()].copy_from_slice(bytemuck::cast_slice(v));
        // Profondeur divisée par une puissance de deux : exacte en flottants, relue de même.
        let zmax: f32 = if s.zeta_fmt == 1 { 1.0 / 65536.0 } else { 1.0 / 16_777_216.0 };
        let zmode = if !(use_z && d.depth_test) {
            1.0
        } else if key[K_FLAGS] & F_ZFRAG != 0 {
            2.0
        } else {
            0.0
        };
        f(&mut u, 0, &[2.0 / s.w as f32, 2.0 / s.h as f32, zmax, zmode]);
        for j in 0..8 {
            f(&mut u, 16 + 16 * j, &d.base.c0[j]);
            f(&mut u, 144 + 16 * j, &d.base.c1[j]);
        }
        f(&mut u, 272, &d.base.f0);
        f(&mut u, 288, &d.base.f1);
        f(&mut u, 304, &d.base.r[3]);
        let mut ids = [0usize; 4];
        for st in 0..4 {
            f(&mut u, 384 + 16 * st, &d.bump[st][..4]);
            f(&mut u, 448 + 16 * st, &d.bump[st][4..6]);
            let Some(t) = &d.samplers[st] else { continue };
            f(&mut u, 320 + 16 * st, &t.border);
            let (tw, th) = (t.tex.w as f32, t.tex.h as f32);
            f(&mut u, 512 + 16 * st, &if t.tex.linear_coord { [1.0, 1.0, tw, th] } else { [tw, th, tw, th] });
            ids[st] = self.tex_view(&t.tex);
        }
        w(&mut u, 640, &[0, if d.alpha_test { (d.alpha_ref * 255.0 + 0.5) as u32 } else { 0 }, 0, d.clips.len() as u32 | (d.clip_exclude as u32) << 8]);
        w(&mut u, 656, &[self.k, 0, 0, 0]);
        let mut sc = [0, 0, s.w as u32, s.h as u32];
        if key[K_FLAGS] & F_CLIPS != 0 {
            for (j, c) in d.clips.iter().enumerate() {
                u[672 + 16 * j..688 + 16 * j].copy_from_slice(bytemuck::cast_slice(c));
            }
        } else if let Some(c) = d.clips.first() {
            sc = [c[0].clamp(0, s.w) as u32, c[1].clamp(0, s.h) as u32, c[2].clamp(0, s.w) as u32, c[3].clamp(0, s.h) as u32];
        }
        let uni = self.uniform(&u);
        let bg = match self.tex_bgs.get(&ids) {
            Some(b) => b.clone(),
            None => {
                let v = |id: usize| wgpu::BindingResource::TextureView(self.texs.get(&id).map_or(&self.dummy_tex, |e| &e.view));
                let b = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl_tex, entries: &[0, 1, 2, 3].map(|j| wgpu::BindGroupEntry { binding: j as u32, resource: v(ids[j]) }) });
                self.tex_bgs.insert(ids, b.clone());
                b
            }
        };
        // Sommets : triangles dont un sommet n'est pas un nombre écartés ; couleur du sommet de référence
        // recopiée sur les trois quand l'ombrage est plat.
        let base = (self.verts.len() / VSIZE as usize) as u32;
        let v0 = self.inds.len() as u32;
        // SAFETY : `Vertex` est fait de 29 flottants à la suite (repr(C)).
        let raw = |v: &[Vertex]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * VSIZE as usize) };
        let good = |v: &Vertex| v.x.is_finite() && v.y.is_finite();
        if let Some(p) = flat {
            for t in tris {
                let mut t = t.map(|i| verts[i as usize]);
                if !t.iter().all(good) {
                    continue;
                }
                let c: [f32; 8] = t[p].var[..8].try_into().unwrap();
                for v in t.iter_mut() {
                    v.var[..8].copy_from_slice(&c);
                }
                let at = (self.verts.len() / VSIZE as usize) as u32;
                self.inds.extend([at, at + 1, at + 2]);
                self.verts.extend_from_slice(raw(&t));
            }
        } else {
            let all = verts.iter().all(good);
            self.inds.extend(tris.iter().filter(|t| all || t.iter().all(|&i| good(&verts[i as usize]))).flat_map(|t| t.map(|i| base + i)));
            if self.inds.len() as u32 > v0 {
                self.verts.extend_from_slice(raw(verts));
            }
        }
        let n = self.inds.len() as u32 - v0;
        if n > 0 {
            let sref = d.st_ref & 0xFF;
            let cmds = &mut self.pass.as_mut().unwrap().cmds;
            match cmds.last_mut() {
                // Mêmes réglages, sommets à la suite : un seul dessin (les triangles gardent leur ordre).
                Some(Cmd::Draw { pipe: p, uni: u, bg: g, sc: s, sref: r, bc: b, v0: v, n: m }) if *v + *m == v0 && *u == uni && *s == sc && *r == sref && b.map(f32::to_bits) == bc.map(f32::to_bits) && *p == pipe && *g == bg => *m += n,
                _ => cmds.push(Cmd::Draw { pipe, uni, bg, sc, sref, bc, v0, n }),
            }
        }
        self.stats.draws += 1;
        self.stats.time += t0.elapsed().as_secs_f64();
        true
    }

    /// Effacement d'un rectangle (bits de `v` : profondeur, stencil, rouge, vert, bleu, alpha) ; faux : au
    /// dessin logiciel de le faire.
    pub fn clear(&mut self, s: &Surface, v: u32, rect: [u32; 4], color: u32, zeta: u32) -> bool {
        let t0 = std::time::Instant::now();
        let Some(zok) = self.surface_ok(s) else { return false };
        let (w, h) = (s.w as u32, s.h as u32);
        let full = rect == [0, 0, w, h];
        // Surface entrelacée : le dessin logiciel efface en lignes ; seul l'effacement complet revient au même.
        if s.swizzled && !(full && w == 1 << s.log_w && h == 1 << s.log_h) {
            return false;
        }
        let do_z = v & 3 != 0 && s.zeta_fmt != 0 && s.zeta_pitch != 0 && (s.zeta_fmt != 1 || v & 1 != 0);
        if do_z && !zok {
            return false;
        }
        let z16 = s.zeta_fmt == 1;
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return true;
        }
        let bpp = Surface::bpp(s.color_fmt);
        // Masque : en 32 bits, les quatre bits ou rien de particulier ; en 16 bits, par voie.
        let mut cmask = 0;
        if v & 0xF0 != 0 {
            let (a, r, g, b) = (v >> 7 & 1, v >> 4 & 1, v >> 5 & 1, v >> 6 & 1);
            cmask = r | g << 1 | b << 2 | (if s.color_fmt == 3 { 0 } else { a }) << 3;
            if bpp == 4 && v & 0xF0 == 0xF0 {
                cmask = 15;
            }
        }
        let over_c = full && cmask == 15;
        let over_z = full && do_z && (z16 || v & 3 == 3);
        self.room(0, 0);
        self.target(s, zok, do_z, over_c, over_z);
        let px = pixel_to(s.color_fmt, color);
        let zf = if z16 { (zeta & 0xFFFF) as f32 / 65536.0 } else { (zeta >> 8) as f32 / 16_777_216.0 };
        let (zw, sw) = (do_z && v & 1 != 0, do_z && !z16 && v & 2 != 0);
        let p = self.pass.as_mut().unwrap();
        if full && p.cmds.is_empty() && (cmask == 15 || cmask == 0) {
            if cmask == 15 {
                p.load_c = Some(px.map(|c| c as f64 / 255.0));
            }
            if zw {
                p.load_z = Some(zf);
            }
            if sw {
                p.load_s = Some(zeta & 0xFF);
            }
        } else {
            let zkind = match p.z {
                None => 0,
                Some(_) if z16 => 1,
                Some(_) => 2,
            };
            let pipe = self.util_pipe(0x100 | cmask | zkind << 4 | (zw as u32) << 6 | (sw as u32) << 7);
            let uni = self.small([zf, 0.0, 0.0, 0.0], [u32::from_le_bytes(px), 0, 0, 0]);
            self.pass.as_mut().unwrap().cmds.push(Cmd::Clear { pipe, uni, sc: rect, sref: zeta & 0xFF });
        }
        self.stats.clears += 1;
        self.stats.time += t0.elapsed().as_secs_f64();
        true
    }

    // --- Affichage ---

    pub fn view(&mut self) -> Arc<GpuView> {
        if self.view.is_none() {
            self.view = Some(Arc::new(GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone())));
        }
        self.view.clone().unwrap()
    }
    pub fn has_view(&self) -> Option<&Arc<GpuView>> {
        self.view.as_ref()
    }

    /// Fin d'image : tout est envoyé. Avec une vue, l'image affichée (à l'adresse `addr`, `w` × `h` pixels de
    /// `bpp` octets, `pitch` octets par ligne) y est copiée (vrai) ; faux si elle n'est pas ici ou s'il n'y a pas de
    /// vue : l'appelant la lit en mémoire.
    pub fn present(&mut self, addr: usize, w: u32, h: u32, pitch: usize, bpp: usize, fmt555: bool, lut: Option<&[[u8; 3]]>) -> bool {
        let t0 = std::time::Instant::now();
        self.end_pass();
        self.frame_no += 1;
        let surf = self.surfs.iter().position(|s| !s.depth && s.gpu_new && !s.swizzled && s.addr == addr && s.pitch == pitch && s.bpp() == bpp && (bpp == 4 || (s.fmt == 3) != fmt555));
        let mut done = false;
        if let (Some(c), Some(v)) = (surf, self.view.clone()) {
            let k = self.k;
            let out = v.target(w * k, h * k);
            let s = &self.surfs[c];
            let bits = match s.fmt {
                1 | 2 => 1,
                3 => 2,
                _ => 0,
            };
            self.queue.write_buffer(&self.show_uni, 0, bytemuck::cast_slice(&[w * k, h * k, lut.is_some() as u32, bits, s.w * k, s.h * k, 0, 0]));
            if let Some(l) = lut {
                let t: Vec<u32> = l.iter().map(|c| c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16).collect();
                self.queue.write_buffer(&self.lut_buf, 0, bytemuck::cast_slice(&t));
            }
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.show_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.show_uni.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&s.view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &out, offset: 0, size: wgpu::BufferSize::new((w * k * h * k) as u64 * 4) }) },
                    wgpu::BindGroupEntry { binding: 3, resource: self.lut_buf.as_entire_binding() },
                ],
            });
            let pipe = self.show_pipe.clone();
            let mut q = self.encoder().begin_compute_pass(&Default::default());
            q.set_pipeline(&pipe);
            q.set_bind_group(0, &bg, &[]);
            q.dispatch_workgroups((w * k).div_ceil(8), (h * k).div_ceil(8), 1);
            drop(q);
            done = true;
        }
        self.submit();
        if self.frame_no % 64 == 0 {
            let frame = self.frame_no;
            let before = self.texs.len();
            self.texs.retain(|_, t| t.used + 120 >= frame);
            if self.texs.len() != before {
                self.tex_bgs.clear();
            }
        }
        if self.frame_no % 1024 == 0 {
            self.pipes.save(true);
        }
        self.stats.time += t0.elapsed().as_secs_f64();
        done
    }

    /// Résolution interne : k fois celle de la console. Les surfaces en cours passent par la mémoire.
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, 4);
        if k == self.k {
            return;
        }
        self.sync_all();
        self.pass = None;
        self.surfs.clear();
        self.k = k;
    }
    /// Essais : surfaces et textures oubliées sans revenir en mémoire.
    pub fn forget(&mut self) {
        self.flush();
        self.surfs.clear();
        self.texs.clear();
        self.tex_bgs.clear();
        self.guards.clear();
    }
    pub fn scale(&self) -> u32 {
        self.k
    }

    /// Réglages et code compilé gardés pour la prochaine fois.
    pub fn save(&mut self) {
        self.pipes.save(false);
        crate::gpu_cache::save(&self.fixed);
    }

    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        format!("processeur graphique {} ×{} : {} tracés, {} effacements, {} replis logiciels, {} passes, {} envois, {} relectures, {} renvois, {} accès gardés, {} textures, {:.2} s ; {}", self.name, self.k, s.draws, s.clears, format!("{} (dont {} en attente d'un programme)", s.soft, s.pending), s.passes, s.submits, s.downloads, s.uploads, s.hooks, s.textures, s.time, self.pipes.stats())
    }
}
