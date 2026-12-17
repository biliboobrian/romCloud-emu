//! GX2 sur le processeur graphique (wgpu). Le dessin logiciel (`raster`) reste la référence et le repli : réglages
//! que ce module ne rend pas, appareil sans processeur graphique utilisable, WIIU_GPU=0.
//!
//! Partage du travail : `gpu` exécute toujours les nuanceurs de sommets (traduits par Cranelift), découpe, projette
//! et oriente les triangles comme pour le dessin logiciel ; ici, les triangles déjà à l'écran sont remplis par le
//! nuanceur de pixels traduit en WGSL (`latte::wgsl`), avec la profondeur, le gabarit et le mélange du matériel.
//!
//! Surfaces : chaque cible a une copie chez l'hôte (`raster::Target`) et, dès qu'elle est dessinée ici, une texture.
//! Une seule des deux est à jour (`Surf::loc`) ; les octets ne reviennent que si quelqu'un les lit (programme,
//! texture d'un autre format, dessin logiciel de repli), et repartent au dessin suivant fait ici.
//! - `pipes` : programmes compilés à part ; `tests` : scènes au hasard comparées au dessin logiciel.
pub mod pipes;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use self::pipes::Pipes;
use super::raster::Target;
use super::tex::{self, Texels, Texture};
use crate::gpu_view::GpuView;

#[derive(Clone, Copy, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Essais : faute volontaire.
    pub fault: u32,
}
impl Opts {
    /// WIIU_GPU_API (vulkan, dx12).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("WIIU_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        o
    }
}

pub fn log(s: &str) {
    eprintln!("{s}");
}

/// Texture d'une surface de dessin.
pub struct SurfTex {
    pub id: u64,
    pub tex: wgpu::Texture,
    /// Vue de dessin.
    pub view: wgpu::TextureView,
    /// Vue en tableau pour l'échantillonnage (même format), et dans l'autre lecture (sRGB ou non).
    arr: wgpu::TextureView,
    arr_alt: Option<wgpu::TextureView>,
    /// Octets tels quels (jamais sRGB) : copies.
    raw: wgpu::TextureView,
    pub fmt: wgpu::TextureFormat,
    /// Taille de la console ; la texture est `k` fois plus fine.
    pub w: u32,
    pub h: u32,
    pub k: u32,
    pub depth: bool,
}

/// Texture liée à un dessin.
#[derive(Clone)]
pub struct TexRef {
    pub view: wgpu::TextureView,
    pub id: u64,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub levels: u32,
    pub k: u32,
    /// Surface dont elle vient.
    pub surf: Option<u64>,
}

/// Image copiée vers une sortie (TV, GamePad).
pub struct Shot {
    pub tex: wgpu::Texture,
    view: wgpu::TextureView,
    /// Taille réelle.
    pub w: u32,
    pub h: u32,
}

/// Format d'une cible de couleur, et arrondi sur 8 bits fait par le nuanceur (formats sans mélange du matériel
/// à craindre : l'arrondi du dessin logiciel, au demi supérieur).
pub fn color_format(f: u32, num: u32) -> Option<(wgpu::TextureFormat, bool)> {
    use wgpu::TextureFormat as T;
    let float = tex::comps(f).1;
    Some(match (f, num) {
        (26, tex::UNORM) => (T::Rgba8Unorm, true),
        (26, tex::SRGB) => (T::Rgba8UnormSrgb, false),
        (1, tex::UNORM) => (T::R8Unorm, true),
        (7, tex::UNORM) => (T::Rg8Unorm, true),
        (25, tex::UNORM) => (T::Rgb10a2Unorm, false),
        (6, _) if float => (T::R16Float, false),
        (16, _) if float => (T::Rg16Float, false),
        (32, _) if float => (T::Rgba16Float, false),
        (14, _) if float => (T::R32Float, false),
        (30, _) if float => (T::Rg32Float, false),
        (35, _) if float => (T::Rgba32Float, false),
        _ => return None,
    })
}
fn srgb_twin(f: wgpu::TextureFormat) -> Option<wgpu::TextureFormat> {
    match f {
        wgpu::TextureFormat::Rgba8Unorm => Some(wgpu::TextureFormat::Rgba8UnormSrgb),
        wgpu::TextureFormat::Rgba8UnormSrgb => Some(wgpu::TextureFormat::Rgba8Unorm),
        _ => None,
    }
}
fn is_srgb(f: wgpu::TextureFormat) -> bool {
    f == wgpu::TextureFormat::Rgba8UnormSrgb
}
/// Le mélange du matériel existe pour ce format.
pub fn blendable(f: wgpu::TextureFormat) -> bool {
    !matches!(f, wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Rg32Float | wgpu::TextureFormat::Rgba32Float)
}

#[derive(Clone, Copy)]
enum ClearV {
    Color(wgpu::Color),
    Depth(Option<f32>, Option<u32>),
}

struct Rec {
    pipe: wgpu::RenderPipeline,
    bg: Option<wgpu::BindGroup>,
    uni: u32,
    /// Octets dans le tampon des sommets.
    v0: u64,
    v1: u64,
    /// Numéros de sommets (comptés depuis v0) : premier et nombre.
    i0: u32,
    n: u32,
    scissor: [u32; 4],
    sref: u32,
    bconst: [f32; 4],
}
struct Pass {
    colors: Vec<Arc<SurfTex>>,
    depth: Option<Arc<SurfTex>>,
    clear_c: Vec<Option<wgpu::Color>>,
    clear_z: (Option<f32>, Option<u32>),
    draws: Vec<Rec>,
}

/// Dessin à enregistrer.
pub struct Cmd<'a> {
    pub colors: &'a [Arc<SurfTex>],
    pub depth: Option<&'a Arc<SurfTex>>,
    pub pipe: wgpu::RenderPipeline,
    pub texs: &'a [TexRef],
    pub uni: &'a [u32],
    pub verts: &'a [u32],
    /// Trois numéros de sommets par triangle.
    pub inds: &'a [u32],
    /// Mots par sommet.
    pub words: usize,
    /// x, y, largeur, hauteur à la taille de la console.
    pub scissor: [u32; 4],
    pub sref: u32,
    pub bconst: [f32; 4],
}

pub enum Src<'a> {
    Shot(&'a Arc<Shot>),
    Cpu(&'a [u32], u32, u32),
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub draws: u64,
    pub passes: u64,
    pub submits: u64,
    pub uploads: u64,
    pub downloads: u64,
    pub textures: u64,
    pub created: u64,
    /// Dessins ajoutés au précédent (mêmes réglages).
    pub merged: u64,
    pub uni_bytes: u64,
    pub vert_bytes: u64,
    /// Temps : envois, relectures, image montrée.
    pub t_submit: f64,
    pub t_read: f64,
    pub t_show: f64,
}

struct Util {
    module: wgpu::ShaderModule,
    cbgl: wgpu::BindGroupLayout,
    zbgl: wgpu::BindGroupLayout,
    cpl: wgpu::PipelineLayout,
    zpl: wgpu::PipelineLayout,
    blits: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    zwrites: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    zread: Option<wgpu::RenderPipeline>,
}

const UTIL: &str = r#"
struct P { src: vec2u, dst: vec2u, org: vec2u, mode: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
// a / b : quotient approché puis corrigé (les divisions entières sont longues sur les puces mobiles).
fn quot(a: vec2u, b: vec2u) -> vec2u {
    let e = vec2u(vec2f(a) / vec2f(b)); let m = e * b;
    return select(e + select(vec2u(0u), vec2u(1u), a - m >= b), e - vec2u(1u), m > a);
}
// Texel de la source pour ce pixel : mode 0 par les centres (changement d'échelle), 1 par les coins (comme `blit`).
fn at(pos: vec4f) -> vec2u {
    let q = vec2u(pos.xy) - p.org;
    let c = p.mode != 1u;
    return min(quot(select(q, 2u * q + vec2u(1u), c) * p.src, select(p.dst, 2u * p.dst, c)), p.src - vec2u(1u));
}
@group(0) @binding(1) var ct: texture_2d<f32>;
@fragment fn blit(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let c = textureLoad(ct, at(pos), 0);
    if (p.mode == 1u) { return vec4f(c.rgb, 1.0); }
    return c;
}
@fragment fn zwrite(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(ct, at(pos), 0).r;
}
"#;
const UTILZ: &str = r#"
struct P { src: vec2u, dst: vec2u, org: vec2u, mode: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: P;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@group(0) @binding(1) var zt: texture_depth_2d;
@group(0) @binding(2) var st: texture_2d<u32>;
@fragment fn zread(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let q = min((2u * vec2u(pos.xy) + vec2u(1u)) * p.src / (2u * p.dst), p.src - vec2u(1u));
    return vec4f(textureLoad(zt, q, 0), f32(textureLoad(st, q, 0).x), 0.0, 1.0);
}
"#;

/// Format, taille, tranches, niveaux.
type Shape = (wgpu::TextureFormat, [u32; 4]);
/// Texture envoyée par l'hôte.
struct Sent {
    tex: wgpu::Texture,
    shape: Shape,
    r: TexRef,
}

pub struct Hw {
    pub(crate) instance: wgpu::Instance,
    pub(crate) fixed: crate::gpu_cache::Shared,
    pub(crate) adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    pub o: Opts,
    /// Résolution interne.
    pub k: u32,
    pub max_k: u32,
    pub d32s8: bool,
    next_id: u64,
    pub pipes: Pipes,
    bgl0: wgpu::BindGroupLayout,
    tex_bgl: Vec<wgpu::BindGroupLayout>,
    ubuf: Option<(wgpu::Buffer, u64, wgpu::BindGroup)>,
    vbuf: Option<(wgpu::Buffer, u64)>,
    ibuf: Option<(wgpu::Buffer, u64)>,
    ualign: usize,
    passes: Vec<Pass>,
    pass: Option<Pass>,
    verts: Vec<u32>,
    inds: Vec<u32>,
    unis: Vec<u32>,
    last_uni: Option<(u32, usize)>,
    /// Travail encodé pas encore envoyé, et place de ses sommets et constantes dans les tampons (octets).
    held: Vec<wgpu::CommandBuffer>,
    base: (u64, u64, u32),
    clears: Vec<(Arc<SurfTex>, ClearV)>,
    texs: crate::jit::MixMap<usize, (Weak<Texture>, Sent)>,
    /// Textures que l'hôte a oubliées : `dead` sert peut-être encore à un dessin pas envoyé, `pool` peut resservir
    /// (même forme), avec ses groupes de liaison. Nombre : ménage où elle y est entrée.
    dead: Vec<Sent>,
    pool: HashMap<Shape, Vec<(u32, Sent)>>,
    tidies: u32,
    bgs: crate::jit::MixMap<Vec<u64>, wgpu::BindGroup>,
    dummy: TexRef,
    util: Util,
    utilz: wgpu::ShaderModule,
    view: Option<Arc<GpuView>>,
    frame: Option<Arc<Shot>>,
    shots: Vec<Arc<Shot>>,
    pub stats: Stats,
    /// Essais : faute volontaire (3 découpe décalée, 4 référence de gabarit, 5 constantes du dessin précédent).
    fault: u32,
}

const WINDOW: u64 = 65536;

fn tex2d(d: &wgpu::Device, w: u32, h: u32, layers: u32, mips: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages, views: &[wgpu::TextureFormat]) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor { label: Some("gx2"), size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: layers.max(1) }, mip_level_count: mips.max(1), sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: views, texture_binding_view_dimension: None })
}
fn array_view(t: &wgpu::Texture, format: Option<wgpu::TextureFormat>) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), format, ..Default::default() })
}

impl Hw {
    pub fn new(dir: Option<&std::path::Path>, o: &Opts) -> Result<Box<Hw>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match o.api {
            1 => wgpu::Backends::VULKAN,
            2 => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        if std::env::var_os("WIIU_GPU_CHECK").is_some() {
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
        let f = adapter.features();
        let want = |x: wgpu::Features| if f.contains(x) { x } else { wgpu::Features::empty() };
        let features = want(wgpu::Features::PIPELINE_CACHE) | want(wgpu::Features::DEPTH32FLOAT_STENCIL8);
        let limits = adapter.limits();
        if limits.max_texture_dimension_2d < 2048 || limits.max_uniform_buffer_binding_size < WINDOW || limits.max_sampled_textures_per_shader_stage < 16 || limits.max_color_attachments < 4 {
            return Err("processeur graphique trop limité".into());
        }
        let ualign = limits.min_uniform_buffer_offset_alignment.max(16) as usize;
        let max_k = (limits.max_texture_dimension_2d / 2048).clamp(1, 4);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("gx2"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("gx2, processeur graphique : {e}"))));
        let fixed = crate::gpu_cache::open(&device, &info, dir, "gx2");
        let d = &device;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let uni = |dynamic| wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: None }, count: None };
        let tex = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, count: None };
        let float = wgpu::TextureSampleType::Float { filterable: false };
        let bgl0 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx2 constantes"), entries: &[uni(true)] });
        let tex_bgl: Vec<wgpu::BindGroupLayout> = (0..=16u32).map(|n| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx2 textures"), entries: &(0..n).map(|i| tex(i, float, wgpu::TextureViewDimension::D2Array)).collect::<Vec<_>>() })).collect();
        let layouts = tex_bgl.iter().map(|t| d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl0), Some(t)], ..Default::default() })).collect();
        let cbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx2 copies"), entries: &[uni(false), tex(1, float, wgpu::TextureViewDimension::D2)] });
        let zbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gx2 profondeur"), entries: &[uni(false), tex(1, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2), tex(2, wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2)] });
        let cpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&cbgl)], ..Default::default() });
        let zpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&zbgl)], ..Default::default() });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gx2 copies"), source: wgpu::ShaderSource::Wgsl(UTIL.into()) });
        let utilz = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gx2 profondeur"), source: wgpu::ShaderSource::Wgsl(UTILZ.into()) });
        let util = Util { module, cbgl, zbgl, cpl, zpl, blits: HashMap::new(), zwrites: HashMap::new(), zread: None };
        let dt = tex2d(d, 1, 1, 1, 1, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::TEXTURE_BINDING, &[]);
        let dummy = TexRef { view: array_view(&dt, None), id: 0, w: 1, h: 1, d: 1, levels: 0, k: 1, surf: None };
        let pipes = Pipes::new(d, &info, layouts, features.contains(wgpu::Features::PIPELINE_CACHE), dir, o.fault);
        let name = format!("{} ({:?}, {} {})", info.name, info.backend, info.driver, info.driver_info);
        Ok(Box::new(Hw {
            instance,
            fixed,
            adapter,
            d32s8: features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8),
            device,
            queue,
            name,
            o: *o,
            k: 1,
            max_k,
            next_id: 1,
            pipes,
            bgl0,
            tex_bgl,
            ubuf: None,
            vbuf: None,
            ibuf: None,
            ualign,
            passes: Vec::new(),
            pass: None,
            verts: Vec::new(),
            inds: Vec::new(),
            unis: Vec::new(),
            last_uni: None,
            held: Vec::new(),
            base: (0, 0, 0),
            clears: Vec::new(),
            texs: Default::default(),
            dead: Vec::new(),
            pool: HashMap::new(),
            tidies: 0,
            bgs: Default::default(),
            dummy,
            util,
            utilz,
            view: None,
            frame: None,
            shots: Vec::new(),
            stats: Stats::default(),
            fault: o.fault,
        }))
    }

    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    // --- Surfaces ---

    pub fn depth_format(&self, f: u32) -> wgpu::TextureFormat {
        if matches!(f, 14 | 28) && self.d32s8 {
            wgpu::TextureFormat::Depth32FloatStencil8
        } else {
            wgpu::TextureFormat::Depth24PlusStencil8
        }
    }

    /// Texture d'une surface (contenu indéfini) ; None : format que ce module ne dessine pas.
    pub fn surf(&mut self, t: &Target) -> Option<Arc<SurfTex>> {
        let fmt = if t.depth { self.depth_format(t.format) } else { color_format(t.format, t.num)?.0 };
        let (w, h, k) = (t.w as u32, t.h as u32, self.k);
        let lim = self.device.limits().max_texture_dimension_2d;
        if w == 0 || h == 0 || w * k > lim || h * k > lim {
            return None;
        }
        let twin = srgb_twin(fmt);
        let views: Vec<wgpu::TextureFormat> = twin.into_iter().collect();
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let tex = tex2d(&self.device, w * k, h * k, 1, 1, fmt, usage, &views);
        let view = tex.create_view(&Default::default());
        let (arr, arr_alt, raw) = if t.depth {
            (view.clone(), None, view.clone())
        } else {
            let raw = if is_srgb(fmt) { tex.create_view(&wgpu::TextureViewDescriptor { format: twin, ..Default::default() }) } else { view.clone() };
            (array_view(&tex, None), twin.map(|f| array_view(&tex, Some(f))), raw)
        };
        Some(Arc::new(SurfTex { id: self.id(), tex, view, arr, arr_alt, raw, fmt, w, h, k, depth: t.depth }))
    }

    /// Surface lue comme texture ; `srgb` : lecture demandée. None : lecture impossible ici.
    pub fn surf_ref(&self, s: &SurfTex, w: u32, h: u32, srgb: bool) -> Option<TexRef> {
        if s.depth {
            return None;
        }
        let view = if is_srgb(s.fmt) == srgb { s.arr.clone() } else { s.arr_alt.clone()? };
        // L'identité distingue les deux lectures.
        Some(TexRef { view, id: s.id << 1 | srgb as u64, w, h, d: 1, levels: 1, k: s.k, surf: Some(s.id) })
    }

    fn in_pass(&self, id: u64) -> bool {
        self.pass.as_ref().is_some_and(|p| p.colors.iter().any(|c| c.id == id) || p.depth.as_ref().is_some_and(|d| d.id == id))
    }
    fn end_pass(&mut self) {
        if let Some(p) = self.pass.take() {
            self.stats.passes += 1;
            self.passes.push(p);
        }
    }
    /// Effacement en attente d'une surface : fait pour de bon (passe sans dessin).
    fn settle(&mut self, id: u64) {
        if let Some(i) = self.clears.iter().position(|c| c.0.id == id) {
            let (s, c) = self.clears.remove(i);
            let p = match c {
                ClearV::Color(c) => Pass { colors: vec![s], depth: None, clear_c: vec![Some(c)], clear_z: (None, None), draws: Vec::new() },
                ClearV::Depth(z, st) => Pass { colors: Vec::new(), depth: Some(s), clear_c: Vec::new(), clear_z: (z, st), draws: Vec::new() },
            };
            self.passes.push(p);
        }
    }
    /// Tout ce qui touche la surface est exécuté ; elle peut être lue ou écrite directement.
    fn ready(&mut self, id: u64) {
        self.settle(id);
        self.submit();
    }

    /// Effacement d'une cible de couleur : `e` est l'élément rangé par le dessin logiciel (octets du format).
    pub fn clear_color(&mut self, s: &Arc<SurfTex>, c: [f32; 4], e: &[u8]) {
        if self.in_pass(s.id) {
            self.end_pass();
        }
        // Valeur qui redonne exactement ces octets.
        let b = |i: usize| e.get(i).copied().unwrap_or(0) as f64 / 255.0;
        let v = match s.fmt {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::R8Unorm | wgpu::TextureFormat::Rg8Unorm => [b(0), b(1), b(2), b(3)],
            wgpu::TextureFormat::Rgba8UnormSrgb => [tex::srgb_to_linear(b(0) as f32) as f64, tex::srgb_to_linear(b(1) as f32) as f64, tex::srgb_to_linear(b(2) as f32) as f64, b(3)],
            wgpu::TextureFormat::Rgb10a2Unorm => {
                let w = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                [(w & 1023) as f64 / 1023.0, (w >> 10 & 1023) as f64 / 1023.0, (w >> 20 & 1023) as f64 / 1023.0, (w >> 30) as f64 / 3.0]
            }
            _ => c.map(|v| v as f64),
        };
        self.clears.retain(|x| x.0.id != s.id);
        self.clears.push((s.clone(), ClearV::Color(wgpu::Color { r: v[0], g: v[1], b: v[2], a: v[3] })));
    }
    pub fn clear_depth(&mut self, s: &Arc<SurfTex>, z: Option<f32>, st: Option<u32>) {
        if self.in_pass(s.id) {
            self.end_pass();
        }
        let (mut z, mut st) = (z, st);
        if let Some(i) = self.clears.iter().position(|x| x.0.id == s.id) {
            if let ClearV::Depth(oz, os) = self.clears.remove(i).1 {
                z = z.or(oz);
                st = st.or(os);
            }
        }
        self.clears.push((s.clone(), ClearV::Depth(z, st)));
    }

    fn uniform(&self, v: [u32; 8]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&v), usage: wgpu::BufferUsages::UNIFORM })
    }
    fn blit_pipe(&mut self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        let (d, u, fixed) = (&self.device, &mut self.util, &self.fixed);
        u.blits
            .entry(format)
            .or_insert_with(|| {
                d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("gx2 copie"),
                    layout: Some(&u.cpl),
                    vertex: wgpu::VertexState { module: &u.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState { module: &u.module, entry_point: Some("blit"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                    multiview_mask: None,
                    cache: crate::gpu_cache::of(fixed),
                })
            })
            .clone()
    }
    /// Copie d'une texture dans un rectangle d'une autre (x, y, largeur, hauteur), au plus proche.
    #[allow(clippy::too_many_arguments)]
    fn blit(&mut self, enc: &mut wgpu::CommandEncoder, src: &wgpu::TextureView, sw: u32, sh: u32, dst: &wgpu::TextureView, format: wgpu::TextureFormat, r: [u32; 4], mode: u32, clear: bool) {
        let pipe = self.blit_pipe(format);
        let ub = self.uniform([sw, sh, r[2], r[3], r[0], r[1], mode, 0]);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.util.cbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) }] });
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: dst, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        if r[2] == 0 || r[3] == 0 {
            return;
        }
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bg, &[]);
        p.set_viewport(r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32, 0.0, 1.0);
        p.set_scissor_rect(r[0], r[1], r[2], r[3]);
        p.draw(0..3, 0..1);
    }

    fn read(&self, tex: &wgpu::Texture, aspect: wgpu::TextureAspect, w: u32, h: u32, bpp: u32) -> Vec<u8> {
        let row = (w * bpp).next_multiple_of(256);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect }, wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        self.queue.submit([enc.finish()]);
        let sl = buf.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(d) = sl.get_mapped_range() else { return vec![0; (w * h * bpp) as usize] };
        let mut o = Vec::with_capacity((w * h * bpp) as usize);
        for y in 0..h as usize {
            o.extend_from_slice(&d[y * row as usize..][..(w * bpp) as usize]);
        }
        o
    }

    /// Surface → copie de l'hôte.
    pub fn download(&mut self, s: &Arc<SurfTex>, t: &Target) {
        let t0 = std::time::Instant::now();
        self.ready(s.id);
        self.download_now(s, t);
        self.stats.t_read += t0.elapsed().as_secs_f64();
    }
    fn download_now(&mut self, s: &Arc<SurfTex>, t: &Target) {
        self.stats.downloads += 1;
        let (w, h) = (s.w, s.h);
        if s.depth {
            let tmp = tex2d(&self.device, w, h, 1, 1, wgpu::TextureFormat::Rg32Float, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, &[]);
            let tv = tmp.create_view(&Default::default());
            let pipe = self.util.zread.get_or_insert_with(|| {
                self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("gx2 profondeur lue"),
                    layout: Some(&self.util.zpl),
                    vertex: wgpu::VertexState { module: &self.utilz, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState { module: &self.utilz, entry_point: Some("zread"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rg32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                    multiview_mask: None,
                    cache: crate::gpu_cache::of(&self.fixed),
                })
            }).clone();
            let zv = s.tex.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
            let sv = s.tex.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::StencilOnly, ..Default::default() });
            let ub = self.uniform([w * s.k, h * s.k, w, h, 0, 0, 0, 0]);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.util.zbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&zv) }, wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sv) }] });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &tv, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() });
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &bg, &[]);
                p.draw(0..3, 0..1);
            }
            self.queue.submit([enc.finish()]);
            let d = self.read(&tmp, wgpu::TextureAspect::All, w, h, 8);
            let (zs, ss) = t.zs();
            for ((p, z), st) in d.chunks_exact(8).zip(zs.iter_mut()).zip(ss.iter_mut()) {
                *z = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                *st = f32::from_le_bytes([p[4], p[5], p[6], p[7]]) as u8;
            }
            return;
        }
        let bpp = t.bpp as u32;
        let d = if s.k == 1 {
            self.read(&s.tex, wgpu::TextureAspect::All, w, h, bpp)
        } else {
            // Réduction au plus proche (centre de chaque pixel de la console).
            let fmt = srgb_twin(s.fmt).filter(|_| is_srgb(s.fmt)).unwrap_or(s.fmt);
            let tmp = tex2d(&self.device, w, h, 1, 1, fmt, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, &[]);
            let tv = tmp.create_view(&Default::default());
            let mut enc = self.device.create_command_encoder(&Default::default());
            self.blit(&mut enc, &s.raw.clone(), w * s.k, h * s.k, &tv, fmt, [0, 0, w, h], 0, false);
            self.queue.submit([enc.finish()]);
            self.read(&tmp, wgpu::TextureAspect::All, w, h, bpp)
        };
        let o = t.bytes();
        let n = o.len().min(d.len());
        o[..n].copy_from_slice(&d[..n]);
    }

    /// Copie de l'hôte → surface.
    pub fn upload(&mut self, s: &Arc<SurfTex>, t: &Target) {
        self.clears.retain(|x| x.0.id != s.id);
        if self.in_pass(s.id) {
            self.end_pass();
        }
        self.submit();
        self.stats.uploads += 1;
        let (w, h, k) = (s.w, s.h, s.k);
        let ext = |w, h| wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let lay = |row| wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None };
        let whole = |texture, aspect| wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect };
        if s.depth {
            let (zs, ss) = t.zs();
            let tmp = tex2d(&self.device, w, h, 1, 1, wgpu::TextureFormat::R32Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, &[]);
            self.queue.write_texture(whole(&tmp, wgpu::TextureAspect::All), bytemuck::cast_slice(&zs[..]), lay(w * 4), ext(w, h));
            // Gabarit : agrandi ici, écrit tel quel.
            let big: Vec<u8> = if k == 1 { ss.clone() } else { (0..h * k).flat_map(|y| (0..w * k).map(move |x| (x, y))).map(|(x, y)| ss[((y / k) * w + x / k) as usize]).collect() };
            self.queue.write_texture(whole(&s.tex, wgpu::TextureAspect::StencilOnly), &big, lay(w * k), ext(w * k, h * k));
            let fmt = s.fmt;
            let (d, u, fixed) = (&self.device, &mut self.util, &self.fixed);
            let pipe = u
                .zwrites
                .entry(fmt)
                .or_insert_with(|| {
                    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("gx2 profondeur écrite"),
                        layout: Some(&u.cpl),
                        vertex: wgpu::VertexState { module: &u.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                        primitive: Default::default(),
                        depth_stencil: Some(wgpu::DepthStencilState { format: fmt, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
                        multisample: Default::default(),
                        fragment: Some(wgpu::FragmentState { module: &u.module, entry_point: Some("zwrite"), compilation_options: Default::default(), targets: &[] }),
                        multiview_mask: None,
                        cache: crate::gpu_cache::of(fixed),
                    })
                })
                .clone();
            let ub = self.uniform([w, h, w * k, h * k, 0, 0, 0, 0]);
            let tv = tmp.create_view(&Default::default());
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.util.cbgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tv) }] });
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &s.view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }) }),
                    ..Default::default()
                });
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &bg, &[]);
                p.draw(0..3, 0..1);
            }
            self.queue.submit([enc.finish()]);
            return;
        }
        let bpp = t.bpp as u32;
        if k == 1 {
            self.queue.write_texture(whole(&s.tex, wgpu::TextureAspect::All), t.bytes(), lay(w * bpp), ext(w, h));
            return;
        }
        let fmt = srgb_twin(s.fmt).filter(|_| is_srgb(s.fmt)).unwrap_or(s.fmt);
        let tmp = tex2d(&self.device, w, h, 1, 1, fmt, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, &[]);
        self.queue.write_texture(whole(&tmp, wgpu::TextureAspect::All), t.bytes(), lay(w * bpp), ext(w, h));
        let tv = tmp.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.blit(&mut enc, &tv, w, h, &s.raw.clone(), fmt, [0, 0, w * k, h * k], 0, false);
        self.queue.submit([enc.finish()]);
    }

    // --- Textures ---

    /// Texture décodée par l'hôte, envoyée une fois. None : genre que ce module n'échantillonne pas.
    pub fn texture(&mut self, t: &Arc<Texture>) -> Option<TexRef> {
        let key = Arc::as_ptr(t) as usize;
        if let Some((w, r)) = self.texs.get(&key) {
            if w.upgrade().is_some_and(|x| Arc::ptr_eq(&x, t)) {
                return Some(r.r.clone());
            }
        }
        let l0 = t.levels.first()?;
        let lim = self.device.limits();
        if t.dim == 2 || t.int || l0.w == 0 || l0.h == 0 || l0.w > lim.max_texture_dimension_2d || l0.h > lim.max_texture_dimension_2d || l0.d > lim.max_texture_array_layers || l0.d == 0 {
            return None;
        }
        let format = match &l0.px {
            Texels::Rgba(_) if t.srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            Texels::Rgba(_) => wgpu::TextureFormat::Rgba8Unorm,
            Texels::Float(_) => wgpu::TextureFormat::Rgba32Float,
        };
        // Niveaux qui suivent la chaîne ordinaire, de même nombre de tranches.
        let mut n = 0;
        for (i, l) in t.levels.iter().enumerate() {
            if l.w != (l0.w >> i).max(1) || l.h != (l0.h >> i).max(1) || l.d != l0.d || (i > 0 && (l0.w.max(l0.h) >> i) == 0) {
                break;
            }
            n += 1;
        }
        let shape = (format, [l0.w, l0.h, l0.d, n]);
        let old = self.pool.get_mut(&shape).and_then(|v| v.pop()).map(|v| v.1);
        let tx = old.as_ref().map_or_else(|| tex2d(&self.device, l0.w, l0.h, l0.d, n, format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, &[]), |o| o.tex.clone());
        for (i, l) in t.levels.iter().enumerate().take(n as usize) {
            let (bytes, bpp): (&[u8], u32) = match &l.px {
                Texels::Rgba(v) => (bytemuck::cast_slice(&v[..]), 4),
                Texels::Float(v) => (bytemuck::cast_slice(&v[..]), 16),
            };
            if bytes.len() < (l.w * l.h * l.d * bpp) as usize {
                return None;
            }
            self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &tx, mip_level: i as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(l.w * bpp), rows_per_image: Some(l.h) }, wgpu::Extent3d { width: l.w, height: l.h, depth_or_array_layers: l.d });
        }
        self.stats.textures += 1;
        let r = match old {
            Some(o) => o.r,
            None => {
                self.stats.created += 1;
                TexRef { view: array_view(&tx, None), id: self.id() << 1, w: l0.w, h: l0.h, d: l0.d, levels: n, k: 1, surf: None }
            }
        };
        // Même adresse qu'une texture oubliée.
        if let Some((_, o)) = self.texs.insert(key, (Arc::downgrade(t), Sent { tex: tx, shape, r: r.clone() })) {
            self.dead.push(o);
        }
        Some(r)
    }
    pub fn dummy(&self) -> TexRef {
        self.dummy.clone()
    }

    /// Ménage : textures que l'hôte a oubliées, groupes de liaison.
    pub fn tidy(&mut self) {
        // Réserve : rendue si elle n'a pas servi depuis le ménage d'avant.
        self.tidies += 1;
        let now = self.tidies;
        self.pool.retain(|_, v| {
            v.retain(|e| now - e.0 < 2);
            !v.is_empty()
        });
        self.bgs.clear();
        self.shots.retain(|s| Arc::strong_count(s) > 1);
    }

    // --- Dessin ---

    pub fn draw(&mut self, c: Cmd) {
        if c.inds.is_empty() || c.scissor[2] == 0 || c.scissor[3] == 0 {
            return;
        }
        // Textures prises à des surfaces : leurs dessins d'abord.
        for t in c.texs {
            if let Some(id) = t.surf {
                if self.in_pass(id) {
                    self.end_pass();
                }
                self.settle(id);
            }
        }
        let same = self.pass.as_ref().is_some_and(|p| p.colors.len() == c.colors.len() && p.colors.iter().zip(c.colors).all(|(a, b)| a.id == b.id) && p.depth.as_ref().map(|d| d.id) == c.depth.map(|d| d.id));
        if !same {
            self.end_pass();
            let mut take = |id: u64| self.clears.iter().position(|x| x.0.id == id).map(|i| self.clears.remove(i).1);
            let clear_c = c.colors.iter().map(|s| match take(s.id) { Some(ClearV::Color(c)) => Some(c), _ => None }).collect();
            let clear_z = match c.depth.and_then(|d| take(d.id)) {
                Some(ClearV::Depth(z, s)) => (z, s),
                _ => (None, None),
            };
            self.pass = Some(Pass { colors: c.colors.to_vec(), depth: c.depth.cloned(), clear_c, clear_z, draws: Vec::new() });
        }
        // Constantes : reprises si elles n'ont pas changé.
        let uni = match self.last_uni {
            Some((at, n)) if self.fault == 5 || self.unis[at as usize / 4..][..n] == *c.uni => at,
            _ => {
                let at = (self.unis.len() * 4).next_multiple_of(self.ualign);
                self.unis.resize(at / 4, 0);
                self.unis.extend_from_slice(c.uni);
                self.last_uni = Some((at as u32, c.uni.len()));
                at as u32
            }
        };
        let bg = if c.texs.is_empty() {
            None
        } else {
            let key: Vec<u64> = c.texs.iter().map(|t| t.id).collect();
            let (d, l) = (&self.device, &self.tex_bgl[c.texs.len().min(16)]);
            Some(self.bgs.entry(key).or_insert_with(|| d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &c.texs.iter().enumerate().map(|(i, t)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(&t.view) }).collect::<Vec<_>>() })).clone())
        };
        let v0 = self.verts.len() as u64 * 4;
        self.verts.extend_from_slice(c.verts);
        let i0 = self.inds.len();
        self.inds.extend_from_slice(c.inds);
        let k = self.k;
        self.stats.draws += 1;
        let r = Rec { pipe: c.pipe, bg, uni, v0, v1: v0 + c.verts.len() as u64 * 4, i0: i0 as u32, n: c.inds.len() as u32, scissor: [(c.scissor[0] + (self.fault == 3) as u32) * k, c.scissor[1] * k, (c.scissor[2] - (self.fault == 3) as u32) * k, c.scissor[3] * k], sref: c.sref ^ (self.fault == 4) as u32, bconst: c.bconst };
        let draws = &mut self.pass.as_mut().unwrap().draws;
        match draws.last_mut() {
            // Mêmes réglages, sommets à la suite : un seul dessin (les triangles gardent leur ordre).
            Some(l) if l.v1 == r.v0 && l.uni == r.uni && l.scissor == r.scissor && l.sref == r.sref && l.bconst.map(f32::to_bits) == r.bconst.map(f32::to_bits) && l.pipe == r.pipe && l.bg == r.bg => {
                // Numéros comptés depuis le premier sommet du dessin gardé.
                let d = ((r.v0 - l.v0) / 4 / c.words as u64) as u32;
                self.inds[i0..].iter_mut().for_each(|i| *i += d);
                l.v1 = r.v1;
                l.n += r.n;
                self.stats.merged += 1;
            }
            _ => draws.push(r),
        }
        if self.verts.len() > 4 << 20 || self.inds.len() > 4 << 20 || self.unis.len() > 2 << 20 {
            self.submit();
        }
    }

    /// Envoie tout ce qui est enregistré.
    pub fn submit(&mut self) {
        self.record();
        self.send();
    }
    /// Travail encodé envoyé, en une fois.
    fn send(&mut self) {
        self.base = (0, 0, 0);
        if !self.held.is_empty() {
            self.stats.submits += 1;
            self.queue.submit(self.held.drain(..));
        }
        // Plus rien en attente : les textures oubliées peuvent être réécrites (la file garde l'ordre).
        if self.passes.is_empty() && self.pass.is_none() {
            let (dead, now) = (&mut self.dead, self.tidies);
            dead.extend(self.texs.extract_if(|_, (w, _)| w.strong_count() == 0).map(|(_, (_, o))| o));
            for o in dead.drain(..) {
                self.pool.entry(o.shape).or_default().push((now, o));
            }
        }
    }
    /// Passes enregistrées encodées, gardées pour le prochain envoi. Leurs sommets et constantes suivent ceux des
    /// passes déjà gardées (les écritures de tampons sont faites avant tout le travail d'un envoi).
    fn record(&mut self) {
        self.end_pass();
        if self.passes.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        if self.base != (0, 0, 0) && (self.vbuf.as_ref().is_none_or(|b| b.1 < self.base.0 + self.verts.len() as u64 * 4) || self.ibuf.as_ref().is_none_or(|b| b.1 < (self.base.2 as u64 + self.inds.len() as u64) * 4) || self.ubuf.as_ref().is_none_or(|b| b.1 < self.base.1 + self.unis.len() as u64 * 4)) {
            self.send();
        }
        let (v0, u0, i0) = self.base;
        self.stats.uni_bytes += self.unis.len() as u64 * 4;
        self.stats.vert_bytes += (self.verts.len() + self.inds.len()) as u64 * 4;
        let d = &self.device;
        let need = (self.verts.len() as u64 * 4).max(4);
        if self.vbuf.as_ref().is_none_or(|b| b.1 < need) {
            let cap = need.next_power_of_two().max(1 << 18);
            self.vbuf = Some((d.create_buffer(&wgpu::BufferDescriptor { label: Some("gx2 sommets"), size: cap, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
        }
        let need = (self.inds.len() as u64 * 4).max(4);
        if self.ibuf.as_ref().is_none_or(|b| b.1 < need) {
            let cap = need.next_power_of_two().max(1 << 16);
            self.ibuf = Some((d.create_buffer(&wgpu::BufferDescriptor { label: Some("gx2 numéros"), size: cap, usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
        }
        let need = (self.unis.len() as u64 * 4).max(4);
        if self.ubuf.as_ref().is_none_or(|b| b.1 < need) {
            let cap = need.next_power_of_two().max(1 << 16);
            // La fenêtre liée dépasse le dernier bloc : marge à la fin.
            let b = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gx2 constantes"), size: cap + WINDOW, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.bgl0, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &b, offset: 0, size: wgpu::BufferSize::new(WINDOW) }) }] });
            self.ubuf = Some((b, cap, bg));
        }
        let (vb, _) = self.vbuf.as_ref().unwrap();
        let (ib, _) = self.ibuf.as_ref().unwrap();
        let (ub, _, ubg) = self.ubuf.as_ref().unwrap();
        if !self.verts.is_empty() {
            self.queue.write_buffer(vb, v0, bytemuck::cast_slice(&self.verts));
        }
        if !self.inds.is_empty() {
            self.queue.write_buffer(ib, i0 as u64 * 4, bytemuck::cast_slice(&self.inds));
        }
        if !self.unis.is_empty() {
            self.queue.write_buffer(ub, u0, bytemuck::cast_slice(&self.unis));
        }
        let mut enc = d.create_command_encoder(&Default::default());
        for p in self.passes.drain(..) {
            let ca: Vec<Option<wgpu::RenderPassColorAttachment>> = p.colors.iter().zip(&p.clear_c).map(|(s, c)| Some(wgpu::RenderPassColorAttachment { view: &s.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: c.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store: wgpu::StoreOp::Store } })).collect();
            let da = p.depth.as_ref().map(|s| wgpu::RenderPassDepthStencilAttachment {
                view: &s.view,
                depth_ops: Some(wgpu::Operations { load: p.clear_z.0.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store: wgpu::StoreOp::Store }),
                stencil_ops: Some(wgpu::Operations { load: p.clear_z.1.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear), store: wgpu::StoreOp::Store }),
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &ca, depth_stencil_attachment: da, ..Default::default() });
            // Seuls les réglages qui changent d'un dessin à l'autre sont redonnés.
            let mut last: Option<&Rec> = None;
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            for r in &p.draws {
                let l = last.replace(r);
                // Programme d'une autre disposition : les groupes sont redonnés avec lui.
                let pipe = l.is_none_or(|l| l.pipe != r.pipe);
                if pipe {
                    rp.set_pipeline(&r.pipe);
                }
                if pipe || l.is_none_or(|l| l.uni != r.uni) {
                    rp.set_bind_group(0, ubg, &[u0 as u32 + r.uni]);
                }
                if let Some(bg) = &r.bg {
                    if pipe || l.is_none_or(|l| l.bg != r.bg) {
                        rp.set_bind_group(1, bg, &[]);
                    }
                }
                rp.set_vertex_buffer(0, vb.slice(v0 + r.v0..v0 + r.v1));
                if l.is_none_or(|l| l.scissor != r.scissor) {
                    rp.set_scissor_rect(r.scissor[0], r.scissor[1], r.scissor[2], r.scissor[3]);
                }
                if l.is_none_or(|l| l.sref != r.sref) {
                    rp.set_stencil_reference(r.sref);
                }
                if l.is_none_or(|l| l.bconst.map(f32::to_bits) != r.bconst.map(f32::to_bits)) {
                    rp.set_blend_constant(wgpu::Color { r: r.bconst[0] as f64, g: r.bconst[1] as f64, b: r.bconst[2] as f64, a: r.bconst[3] as f64 });
                }
                rp.draw_indexed(i0 + r.i0..i0 + r.i0 + r.n, 0, 0..1);
            }
        }
        self.held.push(enc.finish());
        self.base = (v0 + self.verts.len() as u64 * 4, (u0 + self.unis.len() as u64 * 4).next_multiple_of(self.ualign as u64), i0 + self.inds.len() as u32);
        self.verts.clear();
        self.inds.clear();
        self.unis.clear();
        self.last_uni = None;
        self.stats.t_submit += t0.elapsed().as_secs_f64();
    }

    // --- Sorties ---

    /// Copie d'une surface (largeur et hauteur visibles, à la taille de la console) pour une sortie.
    pub fn shot(&mut self, s: &Arc<SurfTex>, w: u32, h: u32) -> Arc<Shot> {
        self.settle(s.id);
        self.record();
        let (aw, ah) = (w.min(s.w) * s.k, h.min(s.h) * s.k);
        let o = self.shot_tex(aw, ah);
        let mut enc = self.device.create_command_encoder(&Default::default());
        if srgb_twin(s.fmt).is_some() {
            // Octets tels quels (une cible sRGB est montrée sans conversion, comme par le dessin logiciel).
            enc.copy_texture_to_texture(wgpu::TexelCopyTextureInfo { texture: &s.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, wgpu::TexelCopyTextureInfo { texture: &o.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, wgpu::Extent3d { width: aw, height: ah, depth_or_array_layers: 1 });
        } else {
            self.blit(&mut enc, &s.raw.clone(), aw, ah, &o.view.clone(), wgpu::TextureFormat::Rgba8Unorm, [0, 0, aw, ah], 0, false);
        }
        self.held.push(enc.finish());
        o
    }
    fn shot_tex(&mut self, w: u32, h: u32) -> Arc<Shot> {
        if let Some(s) = self.shots.iter().find(|s| s.w == w && s.h == h && Arc::strong_count(s) == 1) {
            return s.clone();
        }
        let tex = tex2d(&self.device, w, h, 1, 1, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST, &[]);
        let s = Arc::new(Shot { view: tex.create_view(&Default::default()), tex, w, h });
        if self.shots.len() > 12 {
            self.shots.retain(|s| Arc::strong_count(s) > 1);
        }
        self.shots.push(s.clone());
        s
    }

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

    /// Image montrée : chaque source dans son rectangle (x, y, largeur, hauteur) d'une image de `w × h`, au plus
    /// proche. Avec une vue elle y reste, à la résolution interne ; sinon elle est rendue dans `out`.
    pub fn compose(&mut self, items: &[(Src, [u32; 4])], w: u32, h: u32, out: &mut [u32]) {
        self.record();
        let t0 = std::time::Instant::now();
        self.compose_now(items, w, h, out);
        self.stats.t_show += t0.elapsed().as_secs_f64();
    }
    fn compose_now(&mut self, items: &[(Src, [u32; 4])], w: u32, h: u32, out: &mut [u32]) {
        let k = if self.view.is_some() { self.k } else { 1 };
        let (fw, fh) = (w * k, h * k);
        if self.frame.as_ref().is_none_or(|f| f.w != fw || f.h != fh) {
            let tex = tex2d(&self.device, fw, fh, 1, 1, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, &[]);
            self.frame = Some(Arc::new(Shot { view: tex.create_view(&Default::default()), tex, w: fw, h: fh }));
        }
        let f = self.frame.clone().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut first = true;
        let mut keep = Vec::new();
        for (s, r) in items {
            let r = r.map(|v| v * k);
            match s {
                Src::Shot(s) => self.blit(&mut enc, &s.view.clone(), s.w, s.h, &f.view, wgpu::TextureFormat::Rgba8Unorm, r, 1, first),
                Src::Cpu(px, sw, sh) => {
                    // La texture reprise peut être écrite par du travail gardé.
                    self.send();
                    let t = self.shot_tex(*sw, *sh);
                    self.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: &t.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, bytemuck::cast_slice(px), wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(sw * 4), rows_per_image: None }, wgpu::Extent3d { width: *sw, height: *sh, depth_or_array_layers: 1 });
                    self.blit(&mut enc, &t.view.clone(), *sw, *sh, &f.view, wgpu::TextureFormat::Rgba8Unorm, r, 1, first);
                    keep.push(t);
                }
            }
            first = false;
        }
        if first {
            self.blit(&mut enc, &self.dummy.view.clone(), 1, 1, &f.view, wgpu::TextureFormat::Rgba8Unorm, [0, 0, 0, 0], 1, true);
        }
        if let Some(v) = self.view.clone() {
            let b = v.target(fw, fh);
            enc.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo { texture: &f.tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(fw * 4), rows_per_image: None } }, wgpu::Extent3d { width: fw, height: fh, depth_or_array_layers: 1 });
            self.held.push(enc.finish());
            self.send();
            return;
        }
        self.held.push(enc.finish());
        self.send();
        let d = self.read(&f.tex, wgpu::TextureAspect::All, fw, fh, 4);
        let n = out.len().min(d.len() / 4);
        out[..n].copy_from_slice(&bytemuck::pod_collect_to_vec::<u8, u32>(&d)[..n]);
    }

    pub fn describe(&self) -> String {
        let s = &self.stats;
        format!("{} : {} dessins ({} regroupés) en {} passes, {} envois ({} Mo de sommets, {} Mo de constantes), {} textures ({} créées), {} surfaces envoyées, {} relues ; envois {:.2} s, relectures {:.2} s, image montrée {:.2} s ; {}", self.name, s.draws, s.merged, s.passes, s.submits, s.vert_bytes >> 20, s.uni_bytes >> 20, s.textures, s.created, s.uploads, s.downloads, s.t_submit, s.t_read, s.t_show, self.pipes.stats())
    }
}
