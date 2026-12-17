//! GXM sur le processeur graphique (wgpu) : mêmes triangles à l'écran que le dessin logiciel (`raster`), qui reste
//! la référence et le repli (formats d'image rares, programmes sans traduction, appareil sans processeur
//! graphique utilisable, VITA_GPU=0).
//!
//! - `shader` : programmes de pixels de la console traduits en WGSL ; `pipes` : leur compilation à part.
//! - Les programmes de sommets restent exécutés par le processeur (code traduit par Cranelift) : les triangles
//!   arrivent ici déjà à l'écran, avec leurs valeurs à interpoler.
//!
//! Mémoire : l'image d'une scène est une surface tenue à jour ici seulement. Ses octets ne reviennent en mémoire
//! que si quelqu'un les demande (`need` : texture décodée, affichage sans vue, dessin logiciel de repli, appels du
//! noyau). La mémoire du programme n'est pas surveillée (le traducteur ARM y accède directement) : une écriture du
//! programme est vue à l'emploi suivant de la surface (somme de contrôle ; ses pixels priment sur ceux d'ici,
//! grâce à la copie de la mémoire prise au premier dessin) ; une lecture directe par le programme d'une image
//! dessinée ici n'est pas vue (VITA_GPU_OPTS=sync : tout revient en mémoire après chaque scène).
pub mod pipes;
pub mod shader;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use self::pipes::{Pipes, Ready, COLOR};
use super::raster::{Draw, Target, Vert};
use super::tex::{Image, Sampler, TexWords, Texels};
use crate::arm7::Mem;
use crate::gpu_view::GpuView;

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

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Chaque scène revient en mémoire aussitôt dessinée.
    pub sync: bool,
    /// Textures prises d'une image dessinée ici : toujours par la mémoire.
    pub no_direct: bool,
    /// sceGxmFinish ne ramène pas les images en mémoire (le programme ne les lit pas lui-même).
    pub no_finish: bool,
    /// Essais : faute volontaire.
    pub fault: u32,
}

impl Opts {
    /// VITA_GPU_API (vulkan, dx12), VITA_GPU_OPTS (sync, nodirect, nofinish).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("VITA_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        for w in std::env::var("VITA_GPU_OPTS").unwrap_or_default().split(',') {
            match w {
                "sync" => o.sync = true,
                "nodirect" => o.no_direct = true,
                "nofinish" => o.no_finish = true,
                _ => {}
            }
        }
        o
    }
}

/// Image de couleur tenue sur le processeur graphique.
struct Surf {
    id: u32,
    addr: u32,
    fmt: u32,
    layout: u32,
    stride: u32,
    w: u32,
    h: u32,
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    /// Copie de l'image : lue par un programme pendant qu'on y dessine.
    copy: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// Le contenu de la texture est défini.
    valid: bool,
    /// Plus récente ici qu'en mémoire.
    newer: bool,
    /// Somme de la mémoire quand elle égalait la texture.
    hash: u64,
    /// Mémoire à ce moment (prise quand la surface devient plus récente) : ce que le programme écrit depuis s'y voit.
    shadow: Vec<u8>,
    version: u64,
    used: u64,
    /// Dernier vidage où la mémoire a été comparée.
    seen: u64,
}

/// Octets occupés par une image (voir `raster::Target::addr`).
fn span(layout: u32, stride: u32, w: u32, h: u32) -> u32 {
    match layout {
        0 => ((h - 1) * stride + w) * 4,
        1 => stride.div_ceil(32) * h.div_ceil(32) * 1024 * 4,
        _ => {
            let n = w.max(h).next_power_of_two();
            n * n * 4
        }
    }
}

fn index(layout: u32, stride: u32, x: u32, y: u32) -> u32 {
    match layout {
        0 => y * stride + x,
        1 => (y / 32 * stride.div_ceil(32) + x / 32) * 1024 + (y % 32) * 32 + x % 32,
        _ => {
            let mut r = 0;
            for k in 0..12 {
                r |= (y >> k & 1) << (2 * k) | (x >> k & 1) << (2 * k + 1);
            }
            r
        }
    }
}

/// Mot de la mémoire d'après la couleur (octet faible : rouge), selon l'ordre des composantes du format.
fn to_mem(sw: u32, c: u32) -> u32 {
    match sw & 3 {
        0 => c,
        1 => c & 0xFF00_FF00 | (c & 0xFF) << 16 | c >> 16 & 0xFF,
        2 => c.swap_bytes(),
        _ => c.rotate_left(8),
    }
}
fn from_mem(sw: u32, v: u32) -> u32 {
    match sw & 3 {
        0 => v,
        1 => v & 0xFF00_FF00 | (v & 0xFF) << 16 | v >> 16 & 0xFF,
        2 => v.swap_bytes(),
        _ => v.rotate_right(8),
    }
}

pub use crate::jit::hash_mem as hash;

/// Texture décodée envoyée.
struct GTex {
    _img: Arc<Image>,
    view: wgpu::TextureView,
    /// Vue en sRGB (textures de 8 bits lues avec correction).
    srgb: Option<wgpu::TextureView>,
    used: u64,
    bytes: u64,
}

struct DTex {
    w: u32,
    h: u32,
    view: wgpu::TextureView,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub flushes: u64,
    pub soft: u64,
    pub draws: u64,
    pub tris: u64,
    pub downloads: u64,
    pub uploads: u64,
    pub merges: u64,
    pub patches: u64,
    pub copies: u64,
    /// Passes sans reprise de l'image (un premier dessin la recouvre) et sans garder la profondeur.
    pub fresh: u64,
    pub dropped: u64,
    pub textures: u64,
    pub groups: u64,
    pub direct: u64,
    pub shows: u64,
    /// Parts du temps des vidages : programmes, préparation, tracés, envoi.
    pub t_parts: [f64; 4],
    pub time: f64,
    pub t_wait: f64,
}

/// Profondeur d'une scène : clé de la surface, reprise du contenu gardé, valeurs de fond, premier vidage.
pub struct DepthSpec {
    pub key: u32,
    pub load: bool,
    pub z: f32,
    pub s: u8,
    pub first: bool,
    /// Derniers dessins de la scène, dont la profondeur ne resservira pas.
    pub drop: bool,
}

/// Le dessin remplace-t-il tous les pixels de l'image ? Sans mélange ni rejet, par un triangle ou un rectangle, la
/// profondeur passant partout (`z` : celle de toute l'image avant ce dessin, si elle est connue).
fn covers(d: &Draw, t: &Target, k: u32, z: Option<f32>) -> bool {
    let Some(f) = &d.frag else { return false };
    let s = &d.stencil;
    let plain = !f.blend.on && f.blend.mask == 15 && s.func == 7 && !f.gxp.primary.kills;
    let (w, h) = (t.w as f32, t.h as f32);
    if !plain || d.clip[0] > 0 || d.clip[1] > 0 || d.clip[2] < t.w || d.clip[3] < t.h {
        return false;
    }
    let p = |v: &Vert| [v.pos[0], v.pos[1]];
    // Passe partout : assez loin de la profondeur connue, ou aux bornes (valeurs exactes).
    let pass = |v: &Vert| {
        let (a, Some(b)) = ((v.pos[2] + d.bias).clamp(0.0, 1.0), z) else { return false };
        let same = a == b && (a == 0.0 || a == 1.0);
        match d.depth_func & 7 {
            1 => a < b - 1e-3,
            3 => a < b - 1e-3 || same,
            4 => a > b + 1e-3,
            6 => a > b + 1e-3 || same,
            _ => false,
        }
    };
    let ok = |q: &[Vert; 3]| q.iter().all(|v| v.pos.iter().all(|x| x.is_finite()) && v.pos[3] > 0.0 && (d.depth_func & 7 == 7 || pass(v)));
    let one = |q: &[Vert; 3]| {
        let q = q.each_ref().map(p);
        let side = |i: usize, c: [f32; 2]| {
            let (a, b) = (q[i], q[(i + 1) % 3]);
            let (x, y) = (b[0] - a[0], b[1] - a[1]);
            (x * (c[1] - a[1]) - y * (c[0] - a[0])) / x.hypot(y)
        };
        // Centres des pixels des quatre coins, à distance sûre des arêtes.
        let (area, e) = (side(0, q[2]).signum(), 0.5 / k as f32);
        [[e, e], [w - e, e], [e, h - e], [w - e, h - e]].iter().all(|&c| (0..3).all(|i| side(i, c) * area >= 0.05))
    };
    if d.tris.iter().take(2).any(|q| ok(q) && one(q)) {
        return true;
    }
    // Rectangle : deux triangles posés sur ses quatre coins, chacun sans un coin, opposé à celui de l'autre.
    let [a, b, ..] = &d.tris[..] else { return false };
    if !ok(a) || !ok(b) {
        return false;
    }
    let all = || a.iter().chain(b).map(p);
    let lo = all().fold([f32::MAX; 2], |m, v| [m[0].min(v[0]), m[1].min(v[1])]);
    let hi = all().fold([f32::MIN; 2], |m, v| [m[0].max(v[0]), m[1].max(v[1])]);
    if lo[0] > 0.0 || lo[1] > 0.0 || hi[0] < w || hi[1] < h {
        return false;
    }
    let corners = |q: &[Vert; 3]| {
        q.iter().map(p).try_fold(0u32, |m, v| {
            let x = if v[0] == lo[0] { 0 } else if v[0] == hi[0] { 1 } else { return None };
            let y = if v[1] == lo[1] { 0 } else if v[1] == hi[1] { 1 } else { return None };
            Some(m | 1 << (x | y << 1))
        })
    };
    let (Some(ca), Some(cb)) = (corners(a), corners(b)) else { return false };
    ca.count_ones() == 3 && cb.count_ones() == 3 && matches!((15 ^ ca) | (15 ^ cb), 0b1001 | 0b0110)
}

type BgKey = (wgpu::BindGroupLayout, Vec<(wgpu::TextureView, wgpu::Sampler)>, Option<wgpu::TextureView>);

pub struct Gpu {
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    pub o: Opts,
    pub k: u32,
    pub max_k: u32,
    mem: Mem,
    depth_fmt: wgpu::TextureFormat,
    clamp: bool,
    surfs: Vec<Surf>,
    next_id: u32,
    /// Profondeurs gardées (clé de la surface de la console), celle de la scène en cours, libres.
    depths: HashMap<u32, DTex>,
    scene_depth: Option<DTex>,
    free_depths: Vec<DTex>,
    scratch: Option<(u32, u32, wgpu::TextureView)>,
    texs: HashMap<usize, GTex>,
    /// Groupes de liaison des dessins, et image de leur dernier emploi : les mêmes reviennent d'une image à l'autre.
    bgs: crate::jit::MixMap<BgKey, (wgpu::BindGroup, u64)>,
    samplers: HashMap<u32, wgpu::Sampler>,
    pub pipes: Pipes,
    vbuf: wgpu::Buffer,
    ubuf: wgpu::Buffer,
    ubg: wgpu::BindGroup,
    bgl0: wgpu::BindGroupLayout,
    ualign: usize,
    dummy: wgpu::TextureView,
    blit: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    nearest: wgpu::Sampler,
    cbgl: wgpu::BindGroupLayout,
    cbuf: wgpu::Buffer,
    read_pipe: wgpu::ComputePipeline,
    show_pipe: wgpu::ComputePipeline,
    storage: Option<(wgpu::Buffer, u64)>,
    readback: Option<(wgpu::Buffer, u64)>,
    view: Option<Arc<GpuView>>,
    /// Dessins enregistrés pas encore envoyés : partent avec l'image montrée (un envoi au lieu de deux), ou
    /// avant toute autre écriture dans les tampons et les textures (`send`).
    held: Option<wgpu::CommandEncoder>,
    /// Sommets et réglages d'un vidage : place reprise d'un vidage à l'autre.
    room: (Vec<f32>, Vec<u8>),
    shown: Option<(u32, u64)>,
    frame_no: u64,
    /// Numéro du vidage (ou de l'affichage) en cours : la mémoire ne change pas pendant ce temps.
    tick: u64,
    pub stats: Stats,
    /// Raisons des replis logiciels (une fois chacune).
    pub notes: Vec<String>,
}

/// Octets liés des réglages d'un dessin (le plus grand programme).
const UMAX: usize = 16 + 16 * 16 + 4 * 256;

const UTIL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex
fn vs(@builtin(vertex_index) i: u32) -> V {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: V;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.5, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
@fragment
fn fs(a: V) -> @location(0) vec4<f32> {
    return textureSampleLevel(src, smp, a.uv, 0.0);
}
"#;

/// Relectures et affichage (image rangée dans le tampon de `gpu_view`).
const CALC: &str = r#"
struct P { a: vec4<u32>, b: vec4<u32> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var ta: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

// a = largeur, hauteur (pixels de la console), k.
@compute @workgroup_size(8, 8)
fn read(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.x || g.y >= p.a.y { return; }
    let q = g.xy * p.a.z + p.a.z / 2u;
    out[g.y * p.a.x + g.x] = pack4x8unorm(textureLoad(ta, q, 0));
}
// a = largeur, hauteur de l'image montrée (pixels fins), ordre des composantes en mémoire.
@compute @workgroup_size(8, 8)
fn show(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= p.a.x || g.y >= p.a.y { return; }
    let d = textureDimensions(ta);
    var v = 0u;
    if g.x < d.x && g.y < d.y {
        var c = textureLoad(ta, g.xy, 0);
        if p.a.z == 1u { c = c.bgra; }
        if p.a.z == 2u { c = c.abgr; }
        if p.a.z == 3u { c = c.argb; }
        v = pack4x8unorm(c);
    }
    out[g.y * p.a.x + g.x] = v | 0xFF000000u;
}
"#;

fn texture(d: &wgpu::Device, w: u32, h: u32, mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages, view_formats: &[wgpu::TextureFormat]) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor { label: Some("gxm"), size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 }, mip_level_count: mips, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats, texture_binding_view_dimension: None })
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
        if std::env::var_os("VITA_GPU_CHECK").is_some() {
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
        let without = std::env::var("VITA_GPU_WITHOUT").unwrap_or_default();
        let opt = |n: &str, x: wgpu::Features| if without.split(',').any(|w| w == n) { wgpu::Features::empty() } else { want(x) };
        let features = want(wgpu::Features::PIPELINE_CACHE) | opt("stencil32", wgpu::Features::DEPTH32FLOAT_STENCIL8) | opt("clamp", wgpu::Features::DEPTH_CLIP_CONTROL);
        let limits = adapter.limits();
        if limits.max_texture_dimension_2d < 2048 || limits.max_sampled_textures_per_shader_stage < 16 || limits.max_vertex_attributes < 16 {
            return Err("processeur graphique trop limité".into());
        }
        let ualign = limits.min_uniform_buffer_offset_alignment.max(16) as usize;
        let max_k = (limits.max_texture_dimension_2d / 1024).clamp(1, 4);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("gxm"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("gxm, processeur graphique : {e}"))));
        let depth_fmt = if features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) { wgpu::TextureFormat::Depth32FloatStencil8 } else { wgpu::TextureFormat::Depth24PlusStencil8 };
        let clamp = features.contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        let fixed = crate::gpu_cache::open(&device, &info, dir, "gxm");
        let d = &device;
        let tex = |binding, visibility| wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let (fr, cs) = (wgpu::ShaderStages::FRAGMENT, wgpu::ShaderStages::COMPUTE);
        let bgl0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gxm réglage"), entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }, count: None }] });
        let blit_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gxm envoi"), entries: &[tex(0, fr), wgpu::BindGroupLayoutEntry { binding: 1, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }] });
        let cbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gxm calcul"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                tex(1, cs),
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let um = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gxm envoi"), source: wgpu::ShaderSource::Wgsl(UTIL.into()) });
        let upl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&blit_bgl)], ..Default::default() });
        let blit = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gxm envoi"),
            layout: Some(&upl),
            vertex: wgpu::VertexState { module: &um, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &um, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: COLOR, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
            multiview_mask: None,
            cache: crate::gpu_cache::of(&fixed),
        });
        let cm = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gxm calcul"), source: wgpu::ShaderSource::Wgsl(CALC.into()) });
        let cpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&cbgl)], ..Default::default() });
        let comp = |e: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&cpl), module: &cm, entry_point: Some(e), compilation_options: Default::default(), cache: crate::gpu_cache::of(&fixed) });
        let (read_pipe, show_pipe) = (comp("read"), comp("show"));
        crate::gpu_cache::save(&fixed);
        let cbuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gxm calcul"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let nearest = d.create_sampler(&wgpu::SamplerDescriptor::default());
        let dt = texture(d, 1, 1, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, &[]);
        queue.write_texture(dt.as_image_copy(), &[0, 0, 0, 255], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: None }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        let dummy = dt.create_view(&Default::default());
        let (vbuf, ubuf, ubg) = Self::buffers(d, &bgl0, 1 << 20, 1 << 18);
        let pipes = Pipes::new(d, &info, bgl0.clone(), features.contains(wgpu::Features::PIPELINE_CACHE), dir, depth_fmt, clamp);
        let name = format!("{} ({:?}{}{})", info.name, info.backend, if clamp { "" } else { ", sans profondeur bornée" }, if depth_fmt == wgpu::TextureFormat::Depth32FloatStencil8 { "" } else { ", profondeur de 24 bits" });
        Ok(Box::new(Gpu {
            instance,
            fixed,
            adapter,
            device,
            queue,
            name,
            o: *o,
            k: 1,
            max_k,
            mem,
            depth_fmt,
            clamp,
            surfs: Vec::new(),
            next_id: 1,
            depths: HashMap::new(),
            scene_depth: None,
            free_depths: Vec::new(),
            scratch: None,
            texs: HashMap::new(),
            bgs: Default::default(),
            samplers: HashMap::new(),
            pipes,
            vbuf,
            ubuf,
            ubg,
            bgl0,
            ualign,
            dummy,
            blit,
            blit_bgl,
            nearest,
            cbgl,
            cbuf,
            read_pipe,
            show_pipe,
            storage: None,
            readback: None,
            view: None,
            held: None,
            room: Default::default(),
            shown: None,
            frame_no: 0,
            tick: 0,
            stats: Stats::default(),
            notes: Vec::new(),
        }))
    }

    fn buffers(d: &wgpu::Device, bgl0: &wgpu::BindGroupLayout, vsize: u64, usize_: u64) -> (wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup) {
        let vbuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gxm sommets"), size: vsize, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ubuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gxm réglages"), size: usize_, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let ubg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bgl0, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ubuf, offset: 0, size: wgpu::BufferSize::new(UMAX as u64) }) }] });
        (vbuf, ubuf, ubg)
    }

    fn fault(&self, n: u32) -> bool {
        self.o.fault == n
    }

    fn note(&mut self, s: String) {
        if !self.notes.contains(&s) && self.notes.len() < 32 {
            log(&format!("[vita] dessin logiciel : {s}"));
            self.notes.push(s);
        }
    }

    // --- Surfaces et mémoire ---

    fn surf_span(s: &Surf) -> (u32, u32) {
        (s.addr, span(s.layout, s.stride, s.w, s.h))
    }

    fn alloc(&self, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let t = texture(&self.device, w * self.k, h * self.k, 1, COLOR, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST, &[]);
        let v = t.create_view(&Default::default());
        (t, v)
    }

    /// Surface de l'image d'une scène (créée au besoin) ; les autres surfaces sur les mêmes octets reviennent en
    /// mémoire et sont oubliées.
    fn surface(&mut self, t: &Target) -> usize {
        let (w, h) = (t.w as u32, t.h as u32);
        if let Some(i) = self.surfs.iter().position(|s| s.addr == t.color && s.fmt == t.format && s.layout == t.layout && s.stride == t.stride && s.w == w && s.h == h) {
            self.surfs[i].used = self.frame_no;
            return i;
        }
        let r = (t.color, span(t.layout, t.stride, w, h));
        self.drop_over(r.0, r.1);
        if self.surfs.len() >= 32 {
            let old = (0..self.surfs.len()).min_by_key(|&i| self.surfs[i].used).unwrap();
            self.materialize(old);
            self.surfs.remove(old);
        }
        let (tex, view) = self.alloc(w, h);
        let id = self.next_id;
        self.next_id += 1;
        self.surfs.push(Surf { id, addr: t.color, fmt: t.format, layout: t.layout, stride: t.stride, w, h, tex, view, copy: None, valid: false, newer: false, hash: 0, shadow: Vec::new(), version: 0, used: self.frame_no, seen: 0 });
        self.surfs.len() - 1
    }

    /// Surfaces qui touchent [addr, addr + n) ramenées en mémoire et oubliées.
    fn drop_over(&mut self, addr: u32, n: u32) {
        let mut i = 0;
        while i < self.surfs.len() {
            let (a, l) = Self::surf_span(&self.surfs[i]);
            if a < addr.wrapping_add(n) && addr < a + l {
                self.materialize(i);
                self.surfs.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Octets de [addr, addr + n) à jour en mémoire : quelqu'un va les lire (ou y écrire par le dessin logiciel).
    pub fn need(&mut self, addr: u32, n: u32) {
        if n == 0 {
            return;
        }
        for i in 0..self.surfs.len() {
            let (a, l) = Self::surf_span(&self.surfs[i]);
            if self.surfs[i].newer && a < addr.saturating_add(n) && addr < a + l {
                self.materialize(i);
            }
        }
    }

    /// Mémoire de l'image d'une scène à jour : le dessin logiciel va y dessiner.
    pub fn need_target(&mut self, t: &Target) {
        if t.color != 0 && t.w > 0 && t.h > 0 {
            self.need(t.color, span(t.layout.min(2), t.stride.max(t.w as u32), t.w as u32, t.h as u32));
        }
    }

    /// Mémoire d'une image vers ses pixels (octets rouge, vert, bleu, alpha), ligne par ligne.
    fn pixels_of(&self, i: usize) -> Vec<u8> {
        let s = &self.surfs[i];
        let (a, n) = Self::surf_span(s);
        let m = self.mem.slice(a, n);
        let mut out = vec![0u8; (s.w * s.h * 4) as usize];
        let sw = s.fmt >> 20 & 3;
        if s.layout == 0 && sw == 0 {
            for y in 0..s.h as usize {
                let o = y * s.stride as usize * 4;
                out[y * s.w as usize * 4..(y + 1) * s.w as usize * 4].copy_from_slice(&m[o..o + s.w as usize * 4]);
            }
        } else {
            for y in 0..s.h {
                for x in 0..s.w {
                    let o = index(s.layout, s.stride, x, y) as usize * 4;
                    let v = from_mem(sw, u32::from_le_bytes(m[o..o + 4].try_into().unwrap()));
                    let d = ((y * s.w + x) * 4) as usize;
                    out[d..d + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    /// Dessins gardés envoyés.
    fn send(&mut self) {
        if let Some(enc) = self.held.take() {
            self.queue.submit([enc.finish()]);
        }
    }

    /// Mémoire envoyée à la texture de la surface.
    fn upload(&mut self, i: usize, rects: Option<&[[u32; 4]]>) {
        self.send();
        self.stats.uploads += 1;
        let px = self.pixels_of(i);
        let s = &self.surfs[i];
        let size = wgpu::Extent3d { width: s.w, height: s.h, depth_or_array_layers: 1 };
        let lay = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * s.w), rows_per_image: None };
        if self.k == 1 {
            match rects {
                None => self.queue.write_texture(s.tex.as_image_copy(), &px, lay, size),
                Some(l) => {
                    for r in l {
                        let dst = wgpu::TexelCopyTextureInfo { texture: &s.tex, mip_level: 0, origin: wgpu::Origin3d { x: r[0], y: r[1], z: 0 }, aspect: wgpu::TextureAspect::All };
                        let lay = wgpu::TexelCopyBufferLayout { offset: (r[1] * s.w + r[0]) as u64 * 4, ..lay };
                        self.queue.write_texture(dst, &px, lay, wgpu::Extent3d { width: r[2], height: r[3], depth_or_array_layers: 1 });
                    }
                }
            }
        } else {
            // Agrandie au plus proche voisin.
            let t = texture(&self.device, s.w, s.h, 1, COLOR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, &[]);
            self.queue.write_texture(t.as_image_copy(), &px, lay, size);
            let tv = t.create_view(&Default::default());
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.blit_bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&tv) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.nearest) }] });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &s.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: if rects.is_some() { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::BLACK) }, store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                p.set_pipeline(&self.blit);
                p.set_bind_group(0, &bg, &[]);
                let k = self.k;
                match rects {
                    None => p.draw(0..3, 0..1),
                    Some(l) => {
                        for r in l {
                            p.set_scissor_rect(r[0] * k, r[1] * k, r[2] * k, r[3] * k);
                            p.draw(0..3, 0..1);
                        }
                    }
                }
            }
            self.queue.submit([enc.finish()]);
        }
        let s = &mut self.surfs[i];
        s.valid = true;
        s.version += 1;
    }

    fn calc(&mut self, pipe: wgpu::ComputePipeline, p: [u32; 8], a: &wgpu::TextureView, out: &wgpu::Buffer, w: u32, h: u32, copy: Option<(&wgpu::Buffer, u64)>) -> Option<wgpu::SubmissionIndex> {
        self.queue.write_buffer(&self.cbuf, 0, bytemuck::cast_slice(&p));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.cbgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: self.cbuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(a) }, wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() }],
        });
        let mut enc = self.held.take().unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
        {
            let mut q = enc.begin_compute_pass(&Default::default());
            q.set_pipeline(&pipe);
            q.set_bind_group(0, &bg, &[]);
            q.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        if let Some((dst, bytes)) = copy {
            enc.copy_buffer_to_buffer(out, 0, dst, 0, bytes);
        }
        self.queue.submit([enc.finish()])
    }

    /// Pixels (de la console) d'une surface, relus : couleurs, octet faible rouge.
    fn read(&mut self, i: usize) -> Vec<u32> {
        let t0 = std::time::Instant::now();
        self.stats.downloads += 1;
        let (w, h) = (self.surfs[i].w, self.surfs[i].h);
        let bytes = (w * h) as u64 * 4;
        if self.storage.as_ref().is_none_or(|b| b.1 < bytes) {
            let n = bytes.next_power_of_two().max(1 << 20);
            self.storage = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gxm lecture"), size: n, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }), n));
            self.readback = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("gxm lecture"), size: n, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), n));
        }
        let (st, rb) = (self.storage.as_ref().unwrap().0.clone(), self.readback.as_ref().unwrap().0.clone());
        let v = self.surfs[i].view.clone();
        self.calc(self.read_pipe.clone(), [w, h, self.k, 0, 0, 0, 0, 0], &v, &st, w, h, Some((&rb, bytes)));
        let sl = rb.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = match sl.get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; (w * h) as usize],
        };
        rb.unmap();
        self.stats.t_wait += t0.elapsed().as_secs_f64();
        out
    }

    /// Surface ramenée en mémoire si elle est plus récente ici. Ce que le programme a écrit depuis qu'elle l'est
    /// reste (ses pixels priment) : la texture est alors à refaire.
    fn materialize(&mut self, i: usize) {
        if !self.surfs[i].newer || !self.surfs[i].valid {
            return;
        }
        let px = self.read(i);
        let s = &mut self.surfs[i];
        let (a, n) = Self::surf_span(s);
        let m = self.mem.slice_mut(a, n);
        let sw = s.fmt >> 20 & 3;
        let merge = s.shadow.len() == m.len() && hash(m) != s.hash && self.o.fault != 6;
        if merge {
            self.stats.merges += 1;
            s.valid = false;
        }
        if s.layout == 0 && sw == 0 && !merge {
            for y in 0..s.h as usize {
                let o = y * s.stride as usize * 4;
                m[o..o + s.w as usize * 4].copy_from_slice(bytemuck::cast_slice(&px[y * s.w as usize..(y + 1) * s.w as usize]));
            }
        } else {
            for y in 0..s.h {
                for x in 0..s.w {
                    let o = index(s.layout, s.stride, x, y) as usize * 4;
                    if !merge || m[o..o + 4] == s.shadow[o..o + 4] {
                        m[o..o + 4].copy_from_slice(&to_mem(sw, px[(y * s.w + x) as usize]).to_le_bytes());
                    }
                }
            }
        }
        s.hash = hash(m);
        s.newer = false;
        s.shadow = Vec::new();
    }

    /// Avant de se servir de la surface : texture mise d'accord avec la mémoire si le programme y a écrit.
    fn sync_in(&mut self, i: usize) {
        if self.surfs[i].seen == self.tick && self.surfs[i].valid {
            return;
        }
        self.surfs[i].seen = self.tick;
        let (a, n) = Self::surf_span(&self.surfs[i]);
        let h = hash(self.mem.slice(a, n));
        let s = &self.surfs[i];
        if s.valid && (h == s.hash || self.fault(9)) {
            return;
        }
        if s.valid && s.newer {
            if self.patch(i) {
                return;
            }
            self.materialize(i);
        }
        self.upload(i, None);
        let s = &mut self.surfs[i];
        s.hash = hash(self.mem.slice(a, n));
        s.newer = false;
        s.shadow = Vec::new();
    }

    /// Le programme a écrit dans une image plus récente ici : ses pixels seuls (ceux qui ont changé depuis qu'elle
    /// l'est) sont envoyés à la texture, sans rien relire. Faux : trop de morceaux, à faire par la mémoire.
    fn patch(&mut self, i: usize) -> bool {
        let s = &self.surfs[i];
        let (a, n) = Self::surf_span(s);
        let m = self.mem.slice(a, n);
        if s.shadow.len() != m.len() || self.fault(6) {
            return false;
        }
        // Morceaux de lignes changés, réunis en rectangles quand ils se suivent d'une ligne à l'autre.
        let mut rects: Vec<[u32; 4]> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        for y in 0..s.h {
            let mut now: Vec<usize> = Vec::new();
            if s.layout != 0 || m[(y * s.stride * 4) as usize..][..s.w as usize * 4] != s.shadow[(y * s.stride * 4) as usize..][..s.w as usize * 4] {
                let mut x = 0;
                while x < s.w {
                    let diff = |x: u32| {
                        let o = index(s.layout, s.stride, x, y) as usize * 4;
                        m[o..o + 4] != s.shadow[o..o + 4]
                    };
                    if !diff(x) {
                        x += 1;
                        continue;
                    }
                    let x0 = x;
                    while x < s.w && diff(x) {
                        x += 1;
                    }
                    match open.iter().find(|&&r| rects[r][0] == x0 && rects[r][2] == x - x0) {
                        Some(&r) => {
                            rects[r][3] += 1;
                            now.push(r);
                        }
                        None => {
                            now.push(rects.len());
                            rects.push([x0, y, x - x0, 1]);
                        }
                    }
                }
            }
            open = now;
            if rects.len() > 2048 {
                return false;
            }
        }
        self.stats.patches += 1;
        if !rects.is_empty() {
            self.upload(i, Some(&rects));
        }
        let s = &mut self.surfs[i];
        s.shadow = m.to_vec();
        s.hash = hash(m);
        true
    }

    /// On vient d'y dessiner.
    fn drawn(&mut self, i: usize) {
        let s = &mut self.surfs[i];
        if !s.newer {
            let (a, n) = Self::surf_span(s);
            s.shadow = self.mem.slice(a, n).to_vec();
            s.newer = true;
        }
        s.version += 1;
        s.used = self.frame_no;
        if self.o.sync {
            self.materialize(i);
        }
    }

    /// Le programme attend la fin des dessins : il peut ensuite lire lui-même les images.
    pub fn finish(&mut self) {
        if !self.o.no_finish {
            self.sync_all();
        }
    }

    /// Tout revient en mémoire (essais, changement de résolution).
    pub fn sync_all(&mut self) {
        for i in 0..self.surfs.len() {
            self.materialize(i);
        }
    }

    // --- Textures ---

    /// Texture du programme prise telle quelle dans une image dessinée ici ? Rend le numéro de la surface.
    pub fn direct(&mut self, t: &TexWords) -> Option<u32> {
        use super::tex::{T_LINEAR, T_STRIDED};
        if self.o.no_direct {
            return None;
        }
        let f = t.format();
        if f & 0xFF00_0000 != 0x0C00_0000 || t.mips() != 1 {
            return None;
        }
        let pitch = match t.kind() {
            T_LINEAR => t.width().next_multiple_of(8) * 4,
            T_STRIDED => t.stride(),
            _ => return None,
        };
        let s = self.surfs.iter().find(|s| s.newer && s.valid && s.addr == t.data() && s.layout == 0 && s.stride * 4 == pitch && s.w == t.width() && s.h == t.height() && (f >> 12 & 3) == (s.fmt >> 20 & 3))?;
        self.stats.direct += 1;
        Some(s.id)
    }

    fn gtex(&mut self, img: &Arc<Image>, gamma: bool) -> wgpu::TextureView {
        let key = Arc::as_ptr(img) as usize;
        let frame = self.frame_no;
        if let Some(t) = self.texs.get_mut(&key) {
            t.used = frame;
            return if gamma { t.srgb.clone().unwrap_or_else(|| t.view.clone()) } else { t.view.clone() };
        }
        self.stats.textures += 1;
        let levels = &img.faces[0];
        let (w, h) = (levels[0].w, levels[0].h);
        let float = matches!(levels[0].t, Texels::F(_));
        let (fmt, vf): (_, &[wgpu::TextureFormat]) = if float { (wgpu::TextureFormat::Rgba16Float, &[]) } else { (COLOR, &[wgpu::TextureFormat::Rgba8UnormSrgb]) };
        let t = texture(&self.device, w, h, levels.len() as u32, fmt, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, vf);
        for (l, lv) in levels.iter().enumerate() {
            let size = wgpu::Extent3d { width: lv.w, height: lv.h, depth_or_array_layers: 1 };
            let dst = wgpu::TexelCopyTextureInfo { texture: &t, mip_level: l as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All };
            match &lv.t {
                Texels::U8(v) => self.queue.write_texture(dst, bytemuck::cast_slice(v), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * lv.w), rows_per_image: None }, size),
                Texels::F(v) => {
                    let h: Vec<u16> = v.iter().flat_map(|c| c.map(|x| super::raster::to_half(x) as u16)).collect();
                    self.queue.write_texture(dst, bytemuck::cast_slice(&h), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * lv.w), rows_per_image: None }, size)
                }
            }
        }
        let view = t.create_view(&Default::default());
        let srgb = (!float).then(|| t.create_view(&wgpu::TextureViewDescriptor { format: Some(wgpu::TextureFormat::Rgba8UnormSrgb), ..Default::default() }));
        let out = if gamma { srgb.clone().unwrap() } else { view.clone() };
        let bytes = levels.iter().map(|l| (l.w * l.h) as u64 * if float { 8 } else { 4 }).sum();
        self.texs.insert(key, GTex { _img: img.clone(), view, srgb, used: frame, bytes });
        out
    }

    fn sampler(&mut self, s: &Sampler) -> wgpu::Sampler {
        let (u, v) = if self.fault(8) { (2, 2) } else { (s.u_mode, s.v_mode) };
        let key = u | v << 4 | (s.mag as u32) << 8 | (s.min as u32) << 9 | (s.mip_linear as u32) << 10;
        let d = &self.device;
        self.samplers
            .entry(key)
            .or_insert_with(|| {
                let a = |m: u32| match m {
                    0 | 4 => wgpu::AddressMode::Repeat,
                    1 => wgpu::AddressMode::MirrorRepeat,
                    _ => wgpu::AddressMode::ClampToEdge,
                };
                let f = |l: bool| if l { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
                d.create_sampler(&wgpu::SamplerDescriptor { label: None, address_mode_u: a(u), address_mode_v: a(v), mag_filter: f(s.mag), min_filter: f(s.min), mipmap_filter: if s.mip_linear { wgpu::MipmapFilterMode::Linear } else { wgpu::MipmapFilterMode::Nearest }, ..Default::default() })
            })
            .clone()
    }

    // --- Scènes ---

    fn depth_tex(&mut self, w: u32, h: u32) -> DTex {
        if let Some(i) = self.free_depths.iter().position(|d| d.w == w && d.h == h) {
            return self.free_depths.swap_remove(i);
        }
        let t = texture(&self.device, w * self.k, h * self.k, 1, self.depth_fmt, wgpu::TextureUsages::RENDER_ATTACHMENT, &[]);
        DTex { w, h, view: t.create_view(&Default::default()) }
    }

    /// Fin de la scène : profondeur gardée pour une scène suivante, ou rendue.
    pub fn end_scene(&mut self, key: u32, store: bool) {
        let Some(d) = self.scene_depth.take() else { return };
        if store && key != 0 {
            if self.depths.len() >= 16 {
                self.depths.clear();
            }
            if let Some(o) = self.depths.insert(key, d) {
                self.free_depths.push(o);
            }
        } else {
            self.free_depths.push(d);
        }
        self.free_depths.truncate(4);
    }

    /// Dessins d'une scène exécutés ici. Faux : rien n'est fait, au dessin logiciel de s'en charger (la mémoire
    /// de l'image est alors à demander par `need`).
    pub fn flush(&mut self, t: &Target, draws: &[Draw], ds: &DepthSpec) -> bool {
        let t0 = std::time::Instant::now();
        self.tick += 1;
        let (w, h) = (t.w as u32, t.h as u32);
        let color = t.color != 0;
        if color && (t.format & 0xFF80_0000 != 0 || t.layout > 2 || t.stride < w || !self.mem.ok(t.color, span(t.layout, t.stride, w, h))) {
            self.note(format!("image de format {:08x}", t.format));
            return false;
        }
        if w.max(h) * self.k > self.device.limits().max_texture_dimension_2d {
            return false;
        }
        // Programmes : tous traduits, ou rien.
        let mut items: Vec<(&Draw, Ready)> = Vec::with_capacity(draws.len());
        for d in draws {
            if d.tris.is_empty() {
                continue;
            }
            let Some(key) = pipes::key(d, color, self.o.fault) else {
                self.note("mélange sans équivalent".into());
                return false;
            };
            if d.samplers.iter().flatten().any(|s| s.img.faces.len() != 1) {
                self.note("texture en cube".into());
                return false;
            }
            match self.pipes.get(&key, d.frag.as_ref().map(|f| &f.gxp)) {
                Ok(r) => items.push((d, r)),
                Err(e) => {
                    self.note(format!("programme {:016x} : {e}", key.prog));
                    return false;
                }
            }
        }
        let t1 = std::time::Instant::now();
        self.stats.t_parts[0] += (t1 - t0).as_secs_f64();
        let si = color.then(|| self.surface(t));
        if let Some(i) = si {
            self.sync_in(i);
        }
        let k = self.k;
        // Profondeur : reprise, gardée d'une scène d'avant, ou effacée.
        let mut clear = None;
        if ds.first || self.scene_depth.as_ref().is_none_or(|d| d.w != w || d.h != h) {
            if let Some(o) = self.scene_depth.take() {
                self.free_depths.push(o);
            }
            let kept = if ds.load { self.depths.remove(&ds.key) } else { None };
            let d = match kept {
                Some(d) if d.w == w && d.h == h => d,
                o => {
                    self.free_depths.extend(o);
                    clear = Some((ds.z, ds.s));
                    self.depth_tex(w, h)
                }
            };
            self.scene_depth = Some(d);
        }
        let zview = self.scene_depth.as_ref().unwrap().view.clone();
        let cview = match si {
            Some(i) => self.surfs[i].view.clone(),
            None => {
                if self.scratch.as_ref().is_none_or(|s| s.0 != w || s.1 != h) {
                    self.scratch = Some((w, h, self.alloc(w, h).1));
                }
                self.scratch.as_ref().unwrap().2.clone()
            }
        };
        // Tampons et textures bientôt réécrits : les dessins d'avant partent.
        self.send();
        // Données : sommets, réglages, liaisons.
        struct Item {
            pipe: wgpu::RenderPipeline,
            bg: Option<wgpu::BindGroup>,
            uoff: u32,
            voff: u64,
            n: u32,
            sc: [u32; 4],
            sref: u32,
            native: bool,
        }
        let (mut verts, mut unis) = std::mem::take(&mut self.room);
        verts.clear();
        unis.clear();
        let mut ents: Vec<(wgpu::TextureView, wgpu::Sampler)> = Vec::new();
        let mut list: Vec<Item> = Vec::with_capacity(items.len());
        let mut need_copy = false;
        let mut last_bg: Option<(Vec<(usize, u32, u64)>, wgpu::BindGroup)> = None;
        let mut prev_uni: Option<usize> = None;
        // Image entièrement recouverte par le premier dessin : inutile de la reprendre.
        let mut fresh = None;
        for (d, r) in &items {
            let b = &r.prog.built;
            let (cx0, cy0) = (d.clip[0].clamp(0, t.w) as u32, d.clip[1].clamp(0, t.h) as u32);
            let (cx1, cy1) = (d.clip[2].clamp(0, t.w) as u32, d.clip[3].clamp(0, t.h) as u32);
            if cx0 >= cx1 || cy0 >= cy1 {
                continue;
            }
            let sc = if self.fault(1) { [0, 0, w * k, h * k] } else { [cx0 * k, cy0 * k, (cx1 - cx0) * k, (cy1 - cy0) * k] };
            let voff = verts.len() as u64 * 4;
            let mut n = 0;
            for tri in &d.tris {
                if tri.iter().any(|v| !v.pos.iter().all(|x| x.is_finite()) || v.pos[3] <= 0.0) {
                    continue;
                }
                for v in tri {
                    let z = v.pos[2] + d.bias;
                    verts.extend_from_slice(&[v.pos[0], v.pos[1], if self.clamp { z } else { z.clamp(0.0, 1.0) }, v.pos[3]]);
                    for &s in &b.vars {
                        let s = if self.fault(10) && s == 1 { 2 } else { s };
                        verts.extend_from_slice(&v.v[s as usize]);
                    }
                }
                n += 3;
            }
            if n == 0 {
                continue;
            }
            self.stats.tris += n as u64 / 3;
            if fresh.is_none() {
                fresh = Some(!b.native && covers(d, t, k, clear.map(|c| c.0)) && !self.fault(1));
            }
            // Réglages : taille, textures, registres secondaires.
            let uoff = unis.len();
            unis.extend_from_slice(bytemuck::cast_slice(&[2.0 / t.w as f32, 2.0 / t.h as f32, k as f32, 0.0]));
            ents.clear();
            let mut ids: Vec<(usize, u32, u64)> = Vec::new();
            for j in 0..b.units.len().max(1) {
                let s = b.units.get(j).and_then(|&u| d.samplers.get(u as usize)).and_then(|s| s.as_ref());
                let mut tx = [0f32; 4];
                if let Some(s) = s {
                    tx = [s.bias, (s.u_mode == 3) as u32 as f32, (s.v_mode == 3) as u32 as f32, 0.0];
                }
                unis.extend_from_slice(bytemuck::cast_slice(&tx));
                if j >= b.units.len() {
                    break;
                }
                match s {
                    Some(s) => {
                        let smp = self.sampler(s);
                        // Image dessinée ici : sa texture même (ou sa copie si l'on y dessine).
                        let fb = if s.fb != 0 { self.surfs.iter().position(|x| x.id == s.fb && x.valid) } else { None };
                        if let Some(x) = fb.filter(|&x| Some(x) != si) {
                            self.sync_in(x);
                        }
                        let view = match fb {
                            Some(x) if Some(x) == si => {
                                need_copy = true;
                                ids.push((usize::MAX, 0, 0));
                                None
                            }
                            Some(x) => {
                                ids.push((x, self.surfs[x].id, 0));
                                Some(self.surfs[x].view.clone())
                            }
                            None => {
                                let img = if s.fb != 0 {
                                    // La surface n'est plus : la mémoire fait foi.
                                    Arc::new(super::tex::decode(&self.mem, &s.words))
                                } else {
                                    s.img.clone()
                                };
                                ids.push((Arc::as_ptr(&img) as usize, s.gamma as u32, 1));
                                Some(self.gtex(&img, s.gamma))
                            }
                        };
                        ents.push((view.unwrap_or_else(|| self.dummy.clone()), smp));
                        let l = ids.last_mut().unwrap();
                        l.2 |= (s.u_mode as u64) << 8 | (s.v_mode as u64) << 12 | (s.mag as u64) << 16 | (s.min as u64) << 17 | (s.mip_linear as u64) << 18;
                    }
                    None => {
                        ids.push((0, 0, 0));
                        ents.push((self.dummy.clone(), self.nearest.clone()));
                    }
                }
            }
            let sa0 = unis.len();
            unis.resize(sa0 + 4 * b.nsa as usize, 0);
            let shift = self.fault(5) as usize;
            for (i, x) in d.sa.iter().skip(shift).take(b.nsa as usize).enumerate() {
                unis[sa0 + 4 * i..sa0 + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
            }
            unis.resize(unis.len().next_multiple_of(self.ualign), 0);
            need_copy |= b.native && color;
            // Liaisons des textures (reprises du dessin précédent si ce sont les mêmes).
            let mut same_bg = r.prog.bgl.is_none();
            let bg = match &r.prog.bgl {
                None => None,
                Some(bgl) => {
                    let copy_use = ids.iter().any(|x| x.0 == usize::MAX) || b.native;
                    ids.push((Arc::as_ptr(&r.prog) as usize, 0, 0));
                    match &last_bg {
                        Some((l, g)) if *l == ids && !copy_use => {
                            same_bg = true;
                            Some(g.clone())
                        }
                        _ => {
                            if copy_use {
                                if let Some(i) = si {
                                    if self.surfs[i].copy.is_none() {
                                        let c = self.alloc(w, h);
                                        self.surfs[i].copy = Some(c);
                                    }
                                }
                            }
                            let cv = si.and_then(|i| self.surfs[i].copy.as_ref().map(|c| c.1.clone())).unwrap_or_else(|| self.dummy.clone());
                            let views: Vec<_> = ents.iter().enumerate().map(|(j, (v, s))| (if ids[j].0 == usize::MAX { cv.clone() } else { v.clone() }, s.clone())).collect();
                            let key = (bgl.clone(), views, b.native.then_some(cv));
                            let (d, now, stats) = (&self.device, self.frame_no, &mut self.stats);
                            let g = match self.bgs.get_mut(&key) {
                                Some(g) => {
                                    g.1 = now;
                                    g.0.clone()
                                }
                                None => {
                                    stats.groups += 1;
                                    let mut e = Vec::new();
                                    for (j, (v, s)) in key.1.iter().enumerate() {
                                        e.push(wgpu::BindGroupEntry { binding: 2 * j as u32, resource: wgpu::BindingResource::TextureView(v) });
                                        e.push(wgpu::BindGroupEntry { binding: 2 * j as u32 + 1, resource: wgpu::BindingResource::Sampler(s) });
                                    }
                                    if let Some(v) = &key.2 {
                                        e.push(wgpu::BindGroupEntry { binding: 2 * key.1.len() as u32, resource: wgpu::BindingResource::TextureView(v) });
                                    }
                                    let g = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: bgl, entries: &e });
                                    self.bgs.insert(key, (g.clone(), now));
                                    g
                                }
                            };
                            last_bg = Some((ids, g.clone()));
                            Some(g)
                        }
                    }
                }
            };
            // Mêmes réglages que le dessin d'avant : mêmes octets, et un seul tracé si tout le reste est pareil.
            let mut uoff = uoff;
            if let Some(p) = prev_uni {
                if unis[p..uoff] == unis[uoff..] {
                    unis.truncate(uoff);
                    uoff = p;
                }
            }
            prev_uni = Some(uoff);
            let (sref, native) = (d.stencil.reference as u32, b.native && color);
            match list.last_mut() {
                Some(l) if same_bg && !native && l.pipe == r.pipe && l.uoff == uoff as u32 && l.sc == sc && l.sref == sref => l.n += n,
                _ => list.push(Item { pipe: r.pipe.clone(), bg, uoff: uoff as u32, voff, n, sc, sref, native }),
            }
        }
        self.stats.draws += list.len() as u64;
        // Tampons assez grands (les réglages liés débordent du dernier dessin).
        let (vn, un) = (verts.len() as u64 * 4, (unis.len() + UMAX) as u64);
        if vn > self.vbuf.size() || un > self.ubuf.size() {
            let (v, u, g) = Self::buffers(&self.device, &self.bgl0, vn.next_power_of_two().max(self.vbuf.size()), un.next_power_of_two().max(self.ubuf.size()));
            self.vbuf = v;
            self.ubuf = u;
            self.ubg = g;
        }
        if !verts.is_empty() {
            self.queue.write_buffer(&self.vbuf, 0, bytemuck::cast_slice(&verts));
            self.queue.write_buffer(&self.ubuf, 0, &unis);
        }
        self.room = (verts, unis);
        let t2 = std::time::Instant::now();
        self.stats.t_parts[1] += (t2 - t1).as_secs_f64();
        let mut enc = self.device.create_command_encoder(&Default::default());
        let copy = |enc: &mut wgpu::CommandEncoder, s: &Surf, st: &mut Stats| {
            if let Some(c) = &s.copy {
                st.copies += 1;
                enc.copy_texture_to_texture(s.tex.as_image_copy(), c.0.as_image_copy(), wgpu::Extent3d { width: s.w * k, height: s.h * k, depth_or_array_layers: 1 });
            }
        };
        if let (true, Some(i)) = (need_copy, si) {
            copy(&mut enc, &self.surfs[i], &mut self.stats);
        }
        let mut at = 0;
        let mut first = true;
        while first || at < list.len() {
            // Mélange programmé : l'image lue est celle d'avant ce dessin.
            if !first && list[at].native {
                if let Some(i) = si {
                    copy(&mut enc, &self.surfs[i], &mut self.stats);
                }
            }
            let zl = match (first, clear) {
                (true, Some((z, s))) => (wgpu::LoadOp::Clear(z), wgpu::LoadOp::Clear(s as u32)),
                _ => (wgpu::LoadOp::Load, wgpu::LoadOp::Load),
            };
            let mut next = at;
            while next < list.len() && (next == at || !list[next].native) {
                next += 1;
            }
            let cl = if first && fresh == Some(true) {
                self.stats.fresh += 1;
                wgpu::LoadOp::Clear(wgpu::Color::BLACK)
            } else {
                wgpu::LoadOp::Load
            };
            let zs = if ds.drop && next == list.len() {
                self.stats.dropped += 1;
                wgpu::StoreOp::Discard
            } else {
                wgpu::StoreOp::Store
            };
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cview, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: cl, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &zview, depth_ops: Some(wgpu::Operations { load: zl.0, store: zs }), stencil_ops: Some(wgpu::Operations { load: zl.1, store: zs }) }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let start = at;
            while at < next {
                let it = &list[at];
                // Seuls les réglages qui changent d'un dessin à l'autre sont redonnés (les groupes avec le programme,
                // dont la disposition peut différer).
                let l = (at > start).then(|| &list[at - 1]);
                let pipe = l.is_none_or(|l| l.pipe != it.pipe);
                if pipe {
                    p.set_pipeline(&it.pipe);
                }
                if pipe || l.is_none_or(|l| l.uoff != it.uoff) {
                    p.set_bind_group(0, &self.ubg, &[it.uoff]);
                }
                if let Some(g) = &it.bg {
                    if pipe || l.is_none_or(|l| l.bg.as_ref() != Some(g)) {
                        p.set_bind_group(1, g, &[]);
                    }
                }
                p.set_vertex_buffer(0, self.vbuf.slice(it.voff..));
                if l.is_none_or(|l| l.sc != it.sc) {
                    p.set_scissor_rect(it.sc[0], it.sc[1], it.sc[2], it.sc[3]);
                }
                if l.is_none_or(|l| l.sref != it.sref) {
                    p.set_stencil_reference(it.sref);
                }
                p.draw(0..it.n, 0..1);
                at += 1;
            }
            first = false;
        }
        let t3 = std::time::Instant::now();
        self.held = Some(enc);
        self.stats.t_parts[3] += t3.elapsed().as_secs_f64();
        self.stats.t_parts[2] += (t3 - t2).as_secs_f64();
        if let Some(i) = si {
            if !list.is_empty() {
                self.drawn(i);
            }
        }
        self.stats.flushes += 1;
        self.stats.time += t0.elapsed().as_secs_f64();
        true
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

    /// Fin d'image. Avec une vue, l'image affichée (tampon `base`, `pitch` pixels par ligne) y est copiée si elle
    /// est ici (vrai) ; sinon elle est mise à jour en mémoire, où l'appelant la lit (faux).
    pub fn present(&mut self, base: u32, pitch: u32, w: u32, h: u32) -> bool {
        self.frame_no += 1;
        self.tick += 1;
        if self.frame_no % 16 == 0 {
            // Textures : celles que le programme a remplacées (plus personne ne tient l'image décodée) partent
            // aussitôt, les autres après un temps sans emploi ; au-delà de 256 Mo, tout ce qui ne sert pas.
            let frame = self.frame_no;
            self.texs.retain(|_, t| t.used + 300 >= frame && (Arc::strong_count(&t._img) > 1 || t.used + 2 >= frame));
            if self.texs.values().map(|t| t.bytes).sum::<u64>() > 256 << 20 {
                self.texs.retain(|_, t| t.used + 2 >= frame);
            }
            // Un groupe tient ses textures : il part dès qu'il ne sert plus.
            self.bgs.retain(|_, g| g.1 + 2 >= frame);
        }
        if self.frame_no % 64 == 0 {
            let frame = self.frame_no;
            // Surfaces sans emploi depuis longtemps : la mémoire reprend la main.
            let mut i = 0;
            while i < self.surfs.len() {
                if self.surfs[i].used + 600 < frame {
                    self.materialize(i);
                    self.surfs.remove(i);
                } else {
                    i += 1;
                }
            }
        }
        if self.frame_no % 1024 == 0 {
            self.pipes.save();
        }
        let surf = self.surfs.iter().position(|s| s.addr == base && s.layout == 0 && s.stride == pitch && s.w >= w && s.h >= h && s.valid);
        let (Some(i), Some(v)) = (surf, self.view.clone()) else {
            self.shown = None;
            if base != 0 {
                self.need(base, ((h.max(1) - 1) * pitch + w) * 4);
            }
            return false;
        };
        let t0 = std::time::Instant::now();
        self.surfs[i].used = self.frame_no;
        self.sync_in(i);
        let s = &self.surfs[i];
        if self.shown != Some((s.id, s.version)) || v.size() != (w * self.k, h * self.k) {
            let (ow, oh) = (w * self.k, h * self.k);
            let out = v.target(ow, oh);
            let (cv, sw) = (s.view.clone(), s.fmt >> 20 & 3);
            self.shown = Some((s.id, s.version));
            let idx = self.calc(self.show_pipe.clone(), [ow, oh, sw, 0, 0, 0, 0, 0], &cv, &out, ow, oh, None);
            v.submitted(idx);
            self.stats.shows += 1;
        }
        self.stats.time += t0.elapsed().as_secs_f64();
        true
    }

    /// Résolution interne : k fois celle de la console. Les images en cours passent par la mémoire.
    pub fn set_scale(&mut self, k: u32) {
        let k = k.clamp(1, self.max_k);
        if k == self.k {
            return;
        }
        self.sync_all();
        self.surfs.clear();
        self.depths.clear();
        self.free_depths.clear();
        self.scene_depth = None;
        self.scratch = None;
        self.shown = None;
        self.k = k;
    }

    /// Réglages et code compilé gardés pour la prochaine fois.
    pub fn save(&mut self) {
        self.pipes.save();
    }

    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        format!(
            "{} ×{} : {} vidages ({} en logiciel), {} tracés ({} triangles), {} relectures ({:.2} s d'attente), {} envois de mémoire, {} fusions, {} retouches, {} copies, {} images non reprises, {} profondeurs abandonnées, {} textures ({} prises d'une image), {} groupes, {} affichages, {:.2} s (programmes {:.2}, préparation {:.2}, tracés {:.2}, envoi {:.2}) ; {}",
            self.name, self.k, s.flushes, s.soft, s.draws, s.tris, s.downloads, s.t_wait, s.uploads, s.merges, s.patches, s.copies, s.fresh, s.dropped, s.textures, s.direct, s.groups, s.shows, s.time, s.t_parts[0], s.t_parts[1], s.t_parts[2], s.t_parts[3], self.pipes.stats()
        )
    }
}
