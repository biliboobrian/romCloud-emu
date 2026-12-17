//! VDP1 et VDP2 sur le processeur graphique (wgpu : Vulkan sur Android, DirectX 12 ou Vulkan sous Windows).
//!
//! Le dessin logiciel (vdp1.rs, vdp2.rs) reste la référence et le repli (SATURN_GPU=0, pas de processeur
//! graphique utilisable, essais). Ici :
//! - VDP1 : le processeur lit la liste de commandes comme avant (durée du dessin comprise, identique), mais au
//!   lieu de tracer il note pour chaque quadrilatère les extrémités de ses lignes ; le nuanceur (vdp1.wgsl)
//!   donne un fil à chaque point de l'image, qui rejoue dans l'ordre les commandes de sa tuile. Même tracé que
//!   le matériel (lignes de AD à BC, points doublés aux changements de rang), donc mêmes points qu'en logiciel
//!   à l'échelle 1 ; à l'échelle k, les sommets sont multipliés par k et le même tracé donne une image k fois
//!   plus fine. Effacements et écritures du programme sont des commandes de la même file.
//! - Les deux images du VDP1 vivent sur le processeur graphique ; la copie en mémoire n'est refaite que si le
//!   programme lit ou écrit l'image (`cpu`).
//! - VDP2 : un fil par point de la console (vdp2.wgsl, calque de vdp2.rs) ; il compose k × k points de sortie,
//!   seule la couche des sprites (image du VDP1) étant plus fine que la console.
//!   Sur les puces intégrées (téléphones), relire tous les registres et la mémoire à chaque point coûte trop :
//!   les plans y sont calculés par le processeur et seules les couches des sprites et la composition restent
//!   ici (`mixed`, mix.wgsl), en une passe par image.
//! - L'image finale reste sur le processeur graphique (`GpuView`) ou est relue (`present`).
//!
//! Tout part dans une file de travaux envoyée d'un coup (fin d'image, lecture, mémoire vidéo changée).

use std::sync::Arc;

use crate::gpu_view::GpuView;
pub use crate::psp::gpu::log;

#[cfg(test)]
mod tests;

const TILE: i32 = 8;
/// Mots d'une commande du VDP1 et d'une ligne du VDP2 (voir les nuanceurs).
pub const CW: usize = 16;
pub const LW: usize = 116;
const FB_WORDS: usize = 0x2_0000;
const UNI_BYTES: usize = 1 << 16;
const SKIP: u32 = 0x8000;

pub type Pt = (i32, i32);
pub type Rgb = [i32; 3];

#[derive(Clone, Default)]
pub struct Opts {
    /// 0 les deux, 1 Vulkan, 2 DX12.
    pub api: u8,
    /// Essais : nuanceurs modifiés (fautes volontaires).
    pub v1: Option<String>,
    pub v2: Option<String>,
    /// Plans du VDP2 calculés par le processeur (None : selon la puce).
    pub mixed: Option<bool>,
}

impl Opts {
    /// SATURN_GPU_API (vulkan, dx12) ; SATURN_GPU_PLANES (1 : plans du VDP2 par le processeur graphique, 0 : non).
    pub fn from_env() -> Opts {
        let mut o = Opts::default();
        match std::env::var("SATURN_GPU_API").as_deref() {
            Ok("vulkan") => o.api = 1,
            Ok("dx12") => o.api = 2,
            _ => {}
        }
        o.mixed = match std::env::var("SATURN_GPU_PLANES").as_deref() {
            Ok("1") => Some(false),
            Ok("0") => Some(true),
            _ => None,
        };
        o
    }
}

/// Quadrilatère à dessiner (valeurs de la commande, sans les sommets).
#[derive(Clone, Copy, Default)]
pub struct Quad {
    pub flags: u32,
    pub colr: u32,
    pub w: u32,
    pub h: u32,
    pub src: u32,
    pub sys: Pt,
    pub user: (i32, i32, i32, i32),
    pub gouraud: bool,
    pub aa: bool,
    /// Ligne ou côté de polygone : épaissie à l'échelle k.
    pub line: bool,
    pub die: bool,
}

pub const F_CALC: u32 = 2;
pub const F_GOURAUD: u32 = 0x10;
pub const F_MESH: u32 = 0x20;
pub const F_MON: u32 = 0x40;
pub const F_DIE: u32 = 0x80;
pub const F_DIL: u32 = 8;
pub const F_AA: u32 = 0x200;
pub const F_USER: u32 = 10;
pub const F_TEX: u32 = 0x1000;
pub const F_MODE: u32 = 13;
pub const F_SPD: u32 = 0x1_0000;
pub const F_ECD: u32 = 0x2_0000;
pub const F_FLIPX: u32 = 0x4_0000;
pub const F_FLIPY: u32 = 0x8_0000;
pub const F_ENDS: u32 = 0x10_0000;
pub const F_ROWS: u32 = 0x20_0000;
pub const F_COLS: u32 = 0x40_0000;

enum Job {
    Draw { fb: usize, uoff: u32, nx: u32, ny: u32 },
    Pack { fb: usize, uoff: u32 },
    Vdp2 { uoff: u32, nx: u32, ny: u32 },
    Copy { src: wgpu::Buffer, dst: wgpu::Buffer, bytes: u64 },
    /// Morceau de mémoire vidéo (0 VDP1, 1 VDP2, 2 couleurs) pris dans les mots du travail.
    Page { which: usize, src: u64, dst: u64, bytes: u64 },
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub submits: u64,
    pub draws: u64,
    pub quads: u64,
    pub lines: u64,
    pub erases: u64,
    pub uploads: u64,
    pub downloads: u64,
    pub flushes: u64,
    pub pages1: u64,
    pub pages2: u64,
    /// Durées (s) : lecture des listes du VDP1, préparation des lignes du VDP2, envois, fin d'image.
    pub t_draw: f64,
    pub t_vdp2: f64,
    pub t_submit: f64,
    pub t_present: f64,
    pub words: u64,
}

struct Maker {
    device: wgpu::Device,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
}

impl Maker {
    fn make(&self, k: u32, fixed: &crate::gpu_cache::Shared) -> wgpu::ComputePipeline {
        let compilation_options = wgpu::PipelineCompilationOptions { constants: &[("K", k as f64)], ..Default::default() };
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("draw"), layout: Some(&self.layout), module: &self.module, entry_point: Some("draw"), compilation_options, cache: crate::gpu_cache::of(fixed) });
        crate::gpu_cache::save(fixed);
        p
    }
}

pub struct Gpu {
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    pub k: u32,
    pub max_k: u32,
    ualign: usize,
    /// Programme du VDP1 de chaque résolution interne, fait au premier emploi.
    draw_pipe: [Option<wgpu::ComputePipeline>; 5],
    draw_of: Maker,
    pack_pipe: wgpu::ComputePipeline,
    vdp2_pipe: wgpu::ComputePipeline,
    bgl1: wgpu::BindGroupLayout,
    bgl2: wgpu::BindGroupLayout,
    uni: wgpu::Buffer,
    data: wgpu::Buffer,
    data_cap: usize,
    vram1: wgpu::Buffer,
    vram2: wgpu::Buffer,
    pal: wgpu::Buffer,
    fb: [wgpu::Buffer; 2],
    rb: wgpu::Buffer,
    rb_map: wgpu::Buffer,
    out: wgpu::Buffer,
    out_cap: u64,
    out_map: Option<(wgpu::Buffer, u64)>,
    bg1: [wgpu::BindGroup; 2],
    bg2: wgpu::BindGroup,
    // File en attente.
    ubytes: Vec<u8>,
    words: Vec<u32>,
    jobs: Vec<Job>,
    /// Entre `begin_draw` et `end_draw` : des lignes sont notées dans `words`.
    in_draw: bool,
    // VDP1.
    shadow1: Vec<u8>,
    first1: bool,
    /// La copie en mémoire de chaque image est exacte.
    pub cpu_valid: [bool; 2],
    layout: [u32; 2],
    /// Mots écrits par le programme, pas encore envoyés (et rangs concernés).
    dirty: [Vec<u8>; 2],
    dirty_rows: [Option<(usize, usize)>; 2],
    cmds: Vec<u32>,
    boxes: Vec<[i32; 4]>,
    /// Sommets des quadrilatères (None : toute la zone), pour un rangement par tuiles plus serré.
    polys: Vec<Option<[Pt; 4]>>,
    /// Numéro du dessin, dessin du dernier changement de chaque page, pages changées au dessin courant.
    draw_no: u64,
    stamp: [u64; 128],
    changed: [bool; 128],
    tex: std::collections::HashMap<(u32, u32, u32, u32), std::sync::Arc<Tex>>,
    // VDP2.
    first2: bool,
    /// Plans calculés par le processeur : lignes et points en attente d'une passe, et leur (taille, image, forme).
    pub mixed: bool,
    pub mix_lines: Vec<u32>,
    pub mix_px: Vec<u32>,
    mix_of: ((usize, usize), usize, u32),
    /// Taille de l'image de sortie (points de la console) et rang de son tampon.
    pub size: (usize, usize),
    view: Option<Arc<GpuView>>,
    pub stats: Stats,
}

/// Motif examiné une fois (tant que ses pages ne changent pas) : suites de points visibles de chaque rang
/// (début, fin exclue) et, si des rangs sont coupés par un deuxième code de fin, position de ce code.
pub struct Tex {
    built: u64,
    pages: (usize, usize),
    rows: Vec<(u32, u32)>,
    runs: Vec<(u16, u16)>,
    pub ends: Vec<u32>,
}

impl Tex {
    pub fn row(&self, v: usize) -> &[(u16, u16)] {
        let (a, n) = self.rows[v];
        &self.runs[a as usize..(a + n) as usize]
    }
}

fn grid(layout: u32) -> (u32, u32) {
    match layout {
        0 => (512, 256),
        1 => (1024, 256),
        _ => (512, 512),
    }
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

impl Gpu {
    /// Err (avec la raison) si aucun processeur graphique utilisable.
    pub fn new(dir: Option<&std::path::Path>, o: &Opts) -> Result<Box<Gpu>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match o.api {
            1 => wgpu::Backends::VULKAN,
            2 => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        if std::env::var_os("SATURN_GPU_CHECK").is_some() {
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
        let bind = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        if limits.max_storage_buffers_per_shader_stage < 6 || bind < 4 << 20 {
            return Err("processeur graphique trop limité".into());
        }
        // Le plus grand tampon : l'image de sortie (704 × 512 points de la console).
        let max_k = (1..=4u32).rev().find(|k| 704 * 512 * 4 * (k * k) as u64 <= bind).unwrap_or(1);
        let ualign = (limits.min_uniform_buffer_offset_alignment as usize).max(64);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("saturn"), required_limits: limits, required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| log(&format!("saturn, processeur graphique : {e}"))));
        let fixed = crate::gpu_cache::open(&device, &info, dir, "saturn");
        let d = &device;
        let cs = wgpu::ShaderStages::COMPUTE;
        let uni_entry = |size: u64| wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size) }, count: None };
        let bgl1 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("vdp1"), entries: &[uni_entry(48), storage(1, true), storage(2, true), storage(3, false), storage(4, false)] });
        let bgl2 = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("vdp2"), entries: &[uni_entry(48), storage(1, true), storage(2, true), storage(3, true), storage(4, true), storage(5, true), storage(6, false)] });
        let pl1 = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl1)], ..Default::default() });
        let pl2 = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl2)], ..Default::default() });
        let m1 = crate::gpu_cache::module(d, wgpu::ShaderModuleDescriptor { label: Some("vdp1"), source: wgpu::ShaderSource::Wgsl(o.v1.clone().unwrap_or_else(|| include_str!("vdp1.wgsl").to_string()).into()) });
        let mixed = o.mixed.unwrap_or(info.device_type != wgpu::DeviceType::DiscreteGpu);
        let m2 = crate::gpu_cache::module(d, wgpu::ShaderModuleDescriptor { label: Some("vdp2"), source: wgpu::ShaderSource::Wgsl(o.v2.clone().unwrap_or_else(|| if mixed { include_str!("mix.wgsl") } else { include_str!("vdp2.wgsl") }.to_string()).into()) });
        for (n, m) in [("vdp1", &m1), ("vdp2", &m2)] {
            for msg in pollster::block_on(m.get_compilation_info()).messages {
                log(&format!("saturn, nuanceur {n} : {} ({:?})", msg.message, msg.location.map(|l| (l.line_number, l.line_position))));
            }
        }
        let draw_of = Maker { device: d.clone(), layout: pl1.clone(), module: m1.clone() };
        let comp = |e: &str, l: &wgpu::PipelineLayout, m: &wgpu::ShaderModule| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(l), module: m, entry_point: Some(e), compilation_options: Default::default(), cache: crate::gpu_cache::of(&fixed) });
        let (pack_pipe, vdp2_pipe) = (comp("pack", &pl1, &m1), comp(if mixed { "mixed" } else { "compose" }, &pl2, &m2));
        crate::gpu_cache::save(&fixed);
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let buf = |label: &str, size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let uni = buf("réglages", UNI_BYTES as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let data_cap = 1 << 20;
        let data = buf("travaux", data_cap as u64 * 4, st);
        let vram1 = buf("vdp1 mémoire", 0x8_0000, st);
        let vram2 = buf("vdp2 mémoire", 0x8_0000, st);
        let pal = buf("couleurs", (2048 + 1024) * 4, st);
        let fb = [buf("vdp1 image", 0x4_0000 * 4, st), buf("vdp1 image", 0x4_0000 * 4, st)];
        let rb = buf("vdp1 relu", FB_WORDS as u64 * 4, st);
        let rb_map = buf("vdp1 lu", FB_WORDS as u64 * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let out_cap = 352 * 256 * 4;
        let out = buf("sortie", out_cap, st);
        let bg1 = [Self::group1(d, &bgl1, &uni, &data, &vram1, &fb[0], &rb), Self::group1(d, &bgl1, &uni, &data, &vram1, &fb[1], &rb)];
        let bg2 = Self::group2(d, &bgl2, &uni, &data, &vram2, &pal, &fb, &out);
        let name = format!("{} ({:?}, {} {})", info.name, info.backend, info.driver, info.driver_info);
        Ok(Box::new(Gpu {
            instance,
            fixed,
            adapter,
            device,
            queue,
            name,
            k: 1,
            max_k,
            ualign,
            draw_pipe: Default::default(),
            draw_of,
            pack_pipe,
            vdp2_pipe,
            bgl1,
            bgl2,
            uni,
            data,
            data_cap,
            vram1,
            vram2,
            pal,
            fb,
            rb,
            rb_map,
            out,
            out_cap,
            out_map: None,
            bg1,
            bg2,
            ubytes: Vec::new(),
            words: Vec::new(),
            jobs: Vec::new(),
            in_draw: false,
            shadow1: vec![0; 0x8_0000],
            first1: true,
            cpu_valid: [true; 2],
            layout: [0; 2],
            dirty: [vec![0; FB_WORDS], vec![0; FB_WORDS]],
            dirty_rows: [None; 2],
            cmds: Vec::new(),
            boxes: Vec::new(),
            polys: Vec::new(),
            draw_no: 0,
            stamp: [0; 128],
            changed: [false; 128],
            tex: Default::default(),
            first2: true,
            mixed,
            mix_lines: Vec::new(),
            mix_px: Vec::new(),
            mix_of: ((0, 0), 0, 0),
            size: (320, 224),
            view: None,
            stats: Stats::default(),
        }))
    }

    fn group1(d: &wgpu::Device, l: &wgpu::BindGroupLayout, uni: &wgpu::Buffer, data: &wgpu::Buffer, vram: &wgpu::Buffer, fb: &wgpu::Buffer, rb: &wgpu::Buffer) -> wgpu::BindGroup {
        let u = wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: uni, offset: 0, size: wgpu::BufferSize::new(48) }) };
        d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &[u, entry(1, data), entry(2, vram), entry(3, fb), entry(4, rb)] })
    }
    fn group2(d: &wgpu::Device, l: &wgpu::BindGroupLayout, uni: &wgpu::Buffer, data: &wgpu::Buffer, vram: &wgpu::Buffer, pal: &wgpu::Buffer, fb: &[wgpu::Buffer; 2], out: &wgpu::Buffer) -> wgpu::BindGroup {
        let u = wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: uni, offset: 0, size: wgpu::BufferSize::new(48) }) };
        d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &[u, entry(1, data), entry(2, vram), entry(3, pal), entry(4, &fb[0]), entry(5, &fb[1]), entry(6, out)] })
    }
    fn regroup(&mut self) {
        let d = &self.device;
        self.bg1 = [Self::group1(d, &self.bgl1, &self.uni, &self.data, &self.vram1, &self.fb[0], &self.rb), Self::group1(d, &self.bgl1, &self.uni, &self.data, &self.vram1, &self.fb[1], &self.rb)];
        self.bg2 = Self::group2(d, &self.bgl2, &self.uni, &self.data, &self.vram2, &self.pal, &self.fb, &self.out);
    }
    fn buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
    }

    // --- File de travaux ---

    /// Place pour les réglages d'un travail de plus (à appeler avant d'en noter les mots).
    fn room(&mut self) {
        if self.ubytes.len() + 2 * self.ualign > UNI_BYTES || self.words.len() > 8 << 20 {
            self.submit();
        }
    }
    fn uniform(&mut self, v: [u32; 12]) -> u32 {
        let at = self.ubytes.len();
        self.ubytes.extend_from_slice(bytemuck::cast_slice(&v));
        self.ubytes.resize(at + self.ualign, 0);
        at as u32
    }

    /// Envoie les travaux en attente.
    pub fn submit(&mut self) {
        self.mix_flush();
        if self.jobs.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        self.stats.words += self.words.len() as u64;
        if self.words.len() > self.data_cap {
            self.data_cap = self.words.len().next_power_of_two();
            self.data = self.buffer("travaux", self.data_cap as u64 * 4);
            self.regroup();
        }
        self.queue.write_buffer(&self.uni, 0, &self.ubytes);
        if !self.words.is_empty() {
            self.queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.words));
        }
        if self.draw_pipe[self.k as usize].is_none() {
            self.draw_pipe[self.k as usize] = Some(self.draw_of.make(self.k, &self.fixed));
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        for j in &self.jobs {
            match j {
                Job::Draw { fb, uoff, nx, ny } => {
                    let mut p = enc.begin_compute_pass(&Default::default());
                    p.set_pipeline(self.draw_pipe[self.k as usize].as_ref().unwrap());
                    p.set_bind_group(0, &self.bg1[*fb], &[*uoff]);
                    p.dispatch_workgroups(*nx, *ny, 1);
                }
                Job::Pack { fb, uoff } => {
                    let mut p = enc.begin_compute_pass(&Default::default());
                    p.set_pipeline(&self.pack_pipe);
                    p.set_bind_group(0, &self.bg1[*fb], &[*uoff]);
                    p.dispatch_workgroups(64, 32, 1);
                }
                Job::Vdp2 { uoff, nx, ny } => {
                    let mut p = enc.begin_compute_pass(&Default::default());
                    p.set_pipeline(&self.vdp2_pipe);
                    p.set_bind_group(0, &self.bg2, &[*uoff]);
                    p.dispatch_workgroups(*nx, *ny, 1);
                }
                Job::Copy { src, dst, bytes } => enc.copy_buffer_to_buffer(src, 0, dst, 0, *bytes),
                Job::Page { which, src, dst, bytes } => enc.copy_buffer_to_buffer(&self.data, *src, [&self.vram1, &self.vram2, &self.pal][*which], *dst, *bytes),
            }
        }
        self.queue.submit([enc.finish()]);
        self.stats.submits += 1;
        self.stats.t_submit += t0.elapsed().as_secs_f64();
        self.jobs.clear();
        self.ubytes.clear();
        // Les lignes du dessin en cours restent à leur place.
        if !self.in_draw {
            self.words.clear();
        }
    }

    /// Pages changées d'une mémoire vidéo : copiées à leur place dans l'ordre des travaux.
    fn pages(&mut self, which: usize, list: &[(usize, usize)], mem: &[u8]) {
        for &(a, b) in list {
            let src = self.words.len() as u64 * 4;
            self.words.extend(mem[a * 4096..b * 4096].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            self.jobs.push(Job::Page { which, src, dst: a as u64 * 4096, bytes: (b - a) as u64 * 4096 });
            if which == 0 {
                self.stats.pages1 += (b - a) as u64;
            } else {
                self.stats.pages2 += (b - a) as u64;
            }
        }
    }

    // --- VDP1 ---

    pub fn begin_draw(&mut self, vram: &[u8]) {
        self.room();
        self.in_draw = true;
        // Pages de la mémoire du VDP1 changées depuis le dessin précédent (envoyées à la fin du dessin).
        self.draw_no += 1;
        for p in 0..128 {
            let r = p * 4096..(p + 1) * 4096;
            if self.first1 || self.shadow1[r.clone()] != vram[r.clone()] {
                self.shadow1[r.clone()].copy_from_slice(&vram[r]);
                self.stamp[p] = self.draw_no;
                // Gardée jusqu'au prochain dessin qui trace quelque chose.
                self.changed[p] = true;
            }
        }
        self.first1 = false;
        self.cmds.clear();
        self.boxes.clear();
        self.polys.clear();
    }

    /// Motif d'une commande : `mode` de 0 à 7, points nuls visibles (`spd`), codes de fin ignorés (`ecd`).
    pub fn texture(&mut self, vram: &[u8], src: usize, w: usize, h: usize, mode: u32, spd: bool, ecd: bool) -> std::sync::Arc<Tex> {
        let key = (src as u32, (w | h << 16) as u32, mode, spd as u32 | (ecd as u32) << 1);
        if let Some(t) = self.tex.get(&key) {
            if self.stamp[t.pages.0..=t.pages.1].iter().all(|s| *s <= t.built) {
                return t.clone();
            }
        }
        let bytes = w * h * if mode < 2 { 1 } else if mode < 5 { 2 } else { 4 } / 2;
        let pages = if src + bytes + 2 > 0x8_0000 { (0, 127) } else { (src >> 12, (src + bytes + 1) >> 12) };
        let mut t = Tex { built: self.draw_no, pages, rows: Vec::with_capacity(h), runs: Vec::new(), ends: Vec::new() };
        let mut any_cut = false;
        for v in 0..h {
            let off = w * v;
            let first = t.runs.len();
            let (mut seen, mut cut, mut start) = (0, w, None);
            for x in 0..w {
                let (zero, end) = match mode {
                    0 | 1 => {
                        let b = vram[src + off / 2 + x / 2 & 0x7FFFF];
                        let t = if x & 1 == 0 { b >> 4 } else { b & 15 };
                        (t == 0, t == 15)
                    }
                    2..=4 => {
                        let b = vram[src + off + x & 0x7FFFF];
                        (b == 0, b == 0xFF)
                    }
                    _ => {
                        let a = src + off * 2 + x * 2 & 0x7FFFE;
                        let b = (vram[a] as u32) << 8 | vram[a + 1] as u32;
                        (b == 0, b == 0x7FFF)
                    }
                };
                let mut on = !(zero && !spd);
                if end && !ecd {
                    on = false;
                    seen += 1;
                    if seen == 2 {
                        cut = x;
                    }
                }
                match (on, start) {
                    (true, None) => start = Some(x),
                    (false, Some(a)) => {
                        t.runs.push((a as u16, x as u16));
                        start = None;
                    }
                    _ => {}
                }
                if cut < w {
                    break;
                }
            }
            if let Some(a) = start {
                t.runs.push((a as u16, w as u16));
            }
            t.rows.push((first as u32, (t.runs.len() - first) as u32));
            if cut < w && !any_cut {
                any_cut = true;
                t.ends.resize(v, w as u32);
            }
            if any_cut {
                t.ends.push(cut as u32);
            }
        }
        if self.tex.len() > 4096 {
            self.tex.clear();
        }
        let t = std::sync::Arc::new(t);
        self.tex.insert(key, t.clone());
        t
    }

    /// Quadrilatère A, B, C, D (sommets de la console) : lignes notées à l'échelle k.
    pub fn quad(&mut self, d: &Quad, q: [Pt; 4], g: [Rgb; 4], ends: Option<&[u32]>) {
        let k = self.k as i32;
        let [a, b, c, e] = if k == 1 {
            q
        } else if d.line {
            // Trait épais de k points : A-B et sa copie décalée dans l'autre sens que la pente.
            let (dx, dy) = ((q[1].0 - q[0].0).abs(), (q[1].1 - q[0].1).abs());
            let s = |p: Pt, far: bool, off: bool| -> Pt {
                let (mut x, mut y) = (p.0 * k, p.1 * k);
                if dx >= dy {
                    x += if far == (q[1].0 >= q[0].0) { k - 1 } else { 0 };
                    y += if off { k - 1 } else { 0 };
                } else {
                    y += if far == (q[1].1 >= q[0].1) { k - 1 } else { 0 };
                    x += if off { k - 1 } else { 0 };
                }
                (x, y)
            };
            [s(q[0], false, false), s(q[1], true, false), s(q[1], true, true), s(q[0], false, true)]
        } else {
            // Chaque sommet couvre son point entier : ceux du côté droit ou bas vont au bord de leur point.
            let (sx, sy) = (q.iter().map(|p| p.0).sum::<i32>(), q.iter().map(|p| p.1).sum::<i32>());
            let (fx, fy) = (q.iter().all(|p| p.0 == q[0].0), q.iter().all(|p| p.1 == q[0].1));
            std::array::from_fn(|i| {
                let p = q[i];
                let ox = if fx { i == 1 || i == 2 } else { 4 * p.0 > sx };
                let oy = if fy { i >= 2 } else { 4 * p.1 > sy };
                (p.0 * k + if ox { k - 1 } else { 0 }, p.1 * k + if oy { k - 1 } else { 0 })
            })
        };
        let aa = d.aa && !(d.line && k > 1);
        // Zone touchée, à l'écran puis dans l'image.
        let m = if aa { 1 } else { 0 };
        let (cx, cy) = ((d.sys.0 + 1) * k - 1, (d.sys.1 + 1) * k - 1);
        let mut x0 = (a.0.min(b.0).min(c.0).min(e.0) - m).max(0);
        let mut y0 = (a.1.min(b.1).min(c.1).min(e.1) - m).max(0);
        let mut x1 = (a.0.max(b.0).max(c.0).max(e.0) + m).min(cx);
        let mut y1 = (a.1.max(b.1).max(c.1).max(e.1) + m).min(cy);
        if d.flags >> F_USER & 3 == 1 {
            x0 = x0.max(d.user.0 * k);
            y0 = y0.max(d.user.1 * k);
            x1 = x1.min((d.user.2 + 1) * k - 1);
            y1 = y1.min((d.user.3 + 1) * k - 1);
        }
        if x0 > x1 || y0 > y1 {
            return;
        }
        let (fy0, fy1) = if d.die { ((y0 / k >> 1) * k, (y1 / k >> 1) * k + k - 1) } else { (y0, y1) };
        let side = |p: Pt, q: Pt| (q.0 - p.0).abs().max((q.1 - p.1).abs());
        let lim = 4096 * k + k - 1;
        let n = side(a, e).max(side(b, c)).min(lim);
        let at = |p: i32, q: i32, i: i32| if n == 0 { p } else { p + (2 * (q - p) as i64 * i as i64 + n as i64).div_euclid(2 * n as i64) as i32 };
        let mix = |p: Rgb, q: Rgb, i: i32| -> Rgb { std::array::from_fn(|j| if n == 0 { p[j] } else { p[j] + ((q[j] - p[j]) as i64 * i as i64 / n as i64) as i32 }) };
        let lines = self.words.len() as u32;
        let pack = |p: Pt| (p.0 as u32 & 0xFFFF) | (p.1 as u32 & 0xFFFF) << 16;
        let pack3 = |g: Rgb| [g[0] as u32 & 0x1F_FFFF | (g[1] as u32) << 21, (g[1] as u32 & 0x1F_FFFF) >> 11 | (g[2] as u32 & 0x1F_FFFF) << 10];
        let mut any = false;
        for i in 0..=n {
            let l = (at(a.0, e.0, i), at(a.1, e.1, i));
            let r = (at(b.0, c.0, i), at(b.1, c.1, i));
            let out = l.1 < 0 && r.1 < 0 || l.1 > cy && r.1 > cy || l.0 < 0 && r.0 < 0 || l.0 > cx && r.0 > cx;
            if out || side(l, r) > lim {
                self.words.extend_from_slice(&[SKIP, 0]);
            } else {
                self.words.extend_from_slice(&[pack(l), pack(r)]);
                any = true;
            }
            if d.gouraud {
                let (gl, gr) = (mix(g[0], g[3], i), mix(g[1], g[2], i));
                let (p, q) = (pack3(gl), pack3(gr));
                self.words.extend_from_slice(&[p[0], p[1], q[0], q[1]]);
            }
        }
        if !any {
            self.words.truncate(lines as usize);
            return;
        }
        self.stats.lines += n as u64 + 1;
        let mut flags = d.flags;
        if !aa {
            flags &= !F_AA;
        }
        let mut endbase = 0;
        if let Some(t) = ends {
            endbase = self.words.len() as u32;
            self.words.extend_from_slice(t);
            flags |= F_ENDS;
        }
        // Lignes horizontales une par rang (rectangle droit, trapèze), ou verticales une par colonne :
        // trouvées sans recherche par le programme.
        if n == 0 || a.1 == b.1 && e.1 == c.1 && n == (e.1 - a.1).abs() {
            flags |= F_ROWS;
        } else if a.0 == b.0 && e.0 == c.0 && n == (e.0 - a.0).abs() {
            flags |= F_COLS;
        }
        let user = [pack((d.user.0, d.user.1)), pack((d.user.2, d.user.3))];
        self.cmds.extend_from_slice(&[flags, d.colr | d.w << 16, d.src | d.h << 20, n as u32, lines, endbase, d.sys.0 as u32 | (d.sys.1 as u32) << 16, user[0], user[1], pack(a), pack(b), pack(c), pack(e), pack((x0, y0)), pack((x1, y1)), 0]);
        self.boxes.push([x0, fy0, x1, fy1]);
        self.polys.push(if d.die { None } else { Some([a, b, c, e]) });
        self.stats.quads += 1;
    }

    /// Travail de dessin : commandes de `cmds` (zones `boxes`, en points de l'image) rangées par tuiles.
    fn job(&mut self, fb: usize) {
        self.mix_flush();
        let k = self.k as i32;
        let (gw, gh) = grid(self.layout[fb]);
        let (w, h) = (gw as i32 * k, gh as i32 * k);
        let mut r = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        for b in &mut self.boxes {
            *b = [b[0].max(0) / TILE, b[1].max(0) / TILE, b[2].min(w - 1) / TILE, b[3].min(h - 1) / TILE];
            if b[0] <= b[2] && b[1] <= b[3] {
                r = [r[0].min(b[0]), r[1].min(b[1]), r[2].max(b[2]), r[3].max(b[3])];
            }
        }
        if r[0] > r[2] {
            return;
        }
        let (ntx, nty) = ((r[2] - r[0] + 1) as usize, (r[3] - r[1] + 1) as usize);
        let mut count = vec![0u32; ntx * nty];
        // Tuiles d'un quadrilatère : pour chaque rang de tuiles, l'étendue de son enveloppe (ses six
        // segments) dans ce rang, à deux points près (arrondi des extrémités, point doublé).
        let polys = &self.polys;
        let each = |i: usize, b: &[i32; 4], f: &mut dyn FnMut(usize)| {
            for ty in b[1]..=b[3] {
                let (mut tx0, mut tx1) = (b[0], b[2]);
                if let Some(q) = polys.get(i).and_then(|p| p.as_ref()) {
                    let (ya, yb) = ((ty * TILE - 2) as f64, (ty * TILE + TILE + 1) as f64);
                    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                    for (m, n) in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)] {
                        let (p, q) = (q[m], q[n]);
                        let (p, q) = if p.1 <= q.1 { (p, q) } else { (q, p) };
                        let (y0, y1) = ((p.1 as f64).max(ya), (q.1 as f64).min(yb));
                        if y0 > y1 {
                            continue;
                        }
                        for y in [y0, y1] {
                            let x = if q.1 == p.1 { p.0 as f64 } else { p.0 as f64 + (q.0 - p.0) as f64 * (y - p.1 as f64) / (q.1 - p.1) as f64 };
                            lo = lo.min(x);
                            hi = hi.max(x);
                        }
                        if q.1 == p.1 {
                            lo = lo.min(q.0 as f64);
                            hi = hi.max(q.0 as f64);
                        }
                    }
                    if lo > hi {
                        continue;
                    }
                    tx0 = tx0.max((lo.floor() as i32 - 2).div_euclid(TILE));
                    tx1 = tx1.min((hi.ceil() as i32 + 2).div_euclid(TILE));
                }
                for tx in tx0..=tx1 {
                    f((ty - r[1]) as usize * ntx + (tx - r[0]) as usize);
                }
            }
        };
        for (i, b) in self.boxes.iter().enumerate() {
            each(i, b, &mut |t| count[t] += 1);
        }
        let tile_base = self.words.len();
        let mut at = (tile_base + 2 * ntx * nty) as u32;
        for &c in &count {
            self.words.extend_from_slice(&[at, c]);
            at += c;
        }
        let total = at as usize;
        self.words.resize(total, 0);
        let mut next: Vec<u32> = (0..ntx * nty).map(|t| self.words[tile_base + 2 * t]).collect();
        let words = &mut self.words;
        for (i, b) in self.boxes.iter().enumerate() {
            each(i, b, &mut |t| {
                words[next[t] as usize] = i as u32;
                next[t] += 1;
            });
        }
        let cmd_base = self.words.len() as u32;
        self.words.extend_from_slice(&self.cmds);
        let uoff = self.uniform([self.k, gw, gh, self.layout[fb], (r[0] * TILE) as u32, (r[1] * TILE) as u32, ntx as u32, tile_base as u32, cmd_base, 0, 0, 0]);
        self.jobs.push(Job::Draw { fb, uoff, nx: ntx as u32, ny: nty as u32 });
        self.cmds.clear();
        self.boxes.clear();
        self.polys.clear();
    }

    /// Fin d'une liste de commandes dessinée dans l'image `fb`.
    pub fn end_draw(&mut self, fb: usize, layout: u32, vram: &[u8], mem: &mut [Vec<u16>; 2]) {
        if self.cmds.is_empty() {
            self.in_draw = false;
            if self.jobs.is_empty() {
                self.words.clear();
            }
            return;
        }
        let (cmds, boxes, polys) = (std::mem::take(&mut self.cmds), std::mem::take(&mut self.boxes), std::mem::take(&mut self.polys));
        self.set_layout(fb, layout, mem);
        self.sync_fb(fb, mem);
        let mut list: Vec<(usize, usize)> = Vec::new();
        for p in 0..128 {
            if std::mem::take(&mut self.changed[p]) {
                match list.last_mut() {
                    Some((_, b)) if *b == p => *b = p + 1,
                    _ => list.push((p, p + 1)),
                }
            }
        }
        self.pages(0, &list, vram);
        self.cmds = cmds;
        self.boxes = boxes;
        self.polys = polys;
        self.job(fb);
        self.in_draw = false;
        self.cpu_valid[fb] = false;
        self.stats.draws += 1;
    }

    /// Effacement de l'image `fb` : mots `x1..x3` des rangs `y1..=y3` (rangs de `rw` mots).
    pub fn erase(&mut self, fb: usize, v: u16, x1: usize, x3: usize, y1: usize, y3: usize, rw: usize, mem: &mut [Vec<u16>; 2]) {
        if x1 >= x3 {
            return;
        }
        self.sync_fb(fb, mem);
        self.room();
        let k = self.k as i32;
        let layout = self.layout[fb];
        let (gw, gh) = grid(layout);
        let e = if layout == 0 { 1 } else { 2 };
        let b = if layout == 2 || rw != 512 { [0, 0, gw as i32 * k - 1, gh as i32 * k - 1] } else { [(x1 * e) as i32 * k, y1 as i32 * k, (x3 * e) as i32 * k - 1, (y3.min(255) as i32 + 1) * k - 1] };
        self.cmds.clear();
        self.boxes.clear();
        self.polys.clear();
        self.cmds.extend_from_slice(&[1, v as u32, x1 as u32 | (x3 as u32) << 16, y1 as u32 | (y3 as u32) << 16, rw as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        self.boxes.push(b);
        self.job(fb);
        self.stats.erases += 1;
    }

    /// Le programme a écrit le mot `w` de l'image `fb` (copie en mémoire exacte, voir `cpu`).
    pub fn wrote(&mut self, fb: usize, w: usize) {
        self.dirty[fb][w] = 1;
        let row = w >> 9;
        self.dirty_rows[fb] = Some(match self.dirty_rows[fb] {
            Some((a, b)) => (a.min(row), b.max(row)),
            None => (row, row),
        });
    }

    /// Mots écrits par le programme reportés dans l'image du processeur graphique.
    fn sync_fb(&mut self, fb: usize, mem: &[Vec<u16>; 2]) {
        let Some((a, b)) = self.dirty_rows[fb].take() else { return };
        self.room();
        let saved = (std::mem::take(&mut self.cmds), std::mem::take(&mut self.boxes), std::mem::take(&mut self.polys));
        let base = self.words.len() as u32;
        for w in a * 512..(b + 1) * 512 {
            self.words.push(mem[fb][w] as u32 | (self.dirty[fb][w] as u32) << 16);
            self.dirty[fb][w] = 0;
        }
        let k = self.k as i32;
        let layout = self.layout[fb];
        let (gw, _) = grid(layout);
        let rows = if layout == 2 { 2 } else { 1 };
        self.cmds.extend_from_slice(&[2, base, a as u32, (b - a + 1) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        self.boxes.push([0, a as i32 * rows * k, gw as i32 * k - 1, (b as i32 + 1) * rows * k - 1]);
        self.job(fb);
        (self.cmds, self.boxes, self.polys) = saved;
        self.stats.uploads += 1;
    }

    /// Change la forme de l'image `fb` (points de 16 ou de 8 bits) : par la copie en mémoire.
    fn set_layout(&mut self, fb: usize, layout: u32, mem: &mut [Vec<u16>; 2]) {
        if self.layout[fb] == layout {
            return;
        }
        self.cpu(fb, mem);
        self.dirty_rows[fb] = None;
        self.layout[fb] = layout;
        self.all_dirty(fb);
    }
    fn all_dirty(&mut self, fb: usize) {
        self.dirty[fb].fill(1);
        self.dirty_rows[fb] = Some((0, 255));
    }

    /// Rend exacte la copie en mémoire de l'image `fb` (lecture ou écriture par le programme).
    pub fn cpu(&mut self, fb: usize, mem: &mut [Vec<u16>; 2]) {
        if self.cpu_valid[fb] {
            return;
        }
        self.room();
        let (gw, gh) = grid(self.layout[fb]);
        let uoff = self.uniform([self.k, gw, gh, self.layout[fb], 0, 0, 0, 0, 0, 0, 0, 0]);
        self.jobs.push(Job::Pack { fb, uoff });
        self.jobs.push(Job::Copy { src: self.rb.clone(), dst: self.rb_map.clone(), bytes: FB_WORDS as u64 * 4 });
        self.submit();
        let sl = self.rb_map.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(m) = sl.get_mapped_range() {
            for (o, v) in mem[fb].iter_mut().zip(bytemuck::cast_slice::<u8, u32>(&m)) {
                *o = *v as u16;
            }
        }
        self.rb_map.unmap();
        self.cpu_valid[fb] = true;
        self.stats.downloads += 1;
    }

    /// Résolution interne : images refaites à la nouvelle échelle à partir de leur copie en mémoire.
    pub fn set_scale(&mut self, k: u32, mem: &mut [Vec<u16>; 2]) {
        let k = k.clamp(1, self.max_k);
        if k == self.k {
            return;
        }
        self.cpu(0, mem);
        self.cpu(1, mem);
        self.submit();
        self.k = k;
        let size = 0x4_0000 * 4 * (k * k) as u64;
        self.fb = [self.buffer("vdp1 image", size), self.buffer("vdp1 image", size)];
        self.regroup();
        self.all_dirty(0);
        self.all_dirty(1);
    }

    // --- VDP2 ---

    /// Lignes en attente du VDP2 (`n` lignes de `LW` mots) composées dans l'image de sortie.
    #[allow(clippy::too_many_arguments)]
    pub fn vdp2(&mut self, lines: &[u32], n: usize, size: (usize, usize), vram: &[u8], vdirty: &mut [u64; 2], pal: Option<(&[u32; 2048], &[u8])>, fb: usize, layout: u32, mem: &mut [Vec<u16>; 2]) {
        let t0 = std::time::Instant::now();
        self.vdp2_inner(lines, n, size, vram, vdirty, pal, fb, layout, mem);
        self.stats.t_vdp2 += t0.elapsed().as_secs_f64();
    }
    #[allow(clippy::too_many_arguments)]
    fn vdp2_inner(&mut self, lines: &[u32], n: usize, size: (usize, usize), vram: &[u8], vdirty: &mut [u64; 2], pal: Option<(&[u32; 2048], &[u8])>, fb: usize, layout: u32, mem: &mut [Vec<u16>; 2]) {
        self.set_layout(fb, layout, mem);
        self.sync_fb(fb, mem);
        let mut list: Vec<(usize, usize)> = Vec::new();
        for p in 0..128 {
            if self.first2 || vdirty[p >> 6] >> (p & 63) & 1 != 0 {
                match list.last_mut() {
                    Some((_, b)) if *b == p => *b = p + 1,
                    _ => list.push((p, p + 1)),
                }
            }
        }
        *vdirty = [0; 2];
        self.room();
        self.pages(1, &list, vram);
        if let Some((colors, cram)) = pal {
            let src = self.words.len() as u64 * 4;
            self.words.extend_from_slice(&colors[..]);
            self.words.extend(cram[..0x1000].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            self.jobs.push(Job::Page { which: 2, src, dst: 0, bytes: (2048 + 1024) * 4 });
        }
        self.first2 = false;
        let k = self.k as usize;
        let need = (size.0 * k * size.1 * k * 4) as u64;
        if need > self.out_cap {
            self.submit();
            self.out_cap = need.next_power_of_two();
            self.out = self.buffer("sortie", self.out_cap);
            self.regroup();
        }
        self.room();
        self.size = size;
        let base = self.words.len() as u32;
        self.words.extend_from_slice(lines);
        let (gw, _) = grid(layout);
        let uoff = self.uniform([base, n as u32, size.0 as u32, self.k, (size.0 * k) as u32, (size.1 * k) as u32, gw, 0, 0, 0, 0, 0]);
        self.jobs.push(Job::Vdp2 { uoff, nx: (size.0 as u32).div_ceil(8), ny: (n as u32).div_ceil(8) });
        self.stats.flushes += 1;
    }

    /// Avant d'ajouter des lignes à `mix_lines` et `mix_px` : celles d'avant partent si l'état partagé change.
    pub fn mix_begin(&mut self, size: (usize, usize), pal: Option<&[u32; 2048]>, fb: usize, layout: u32, mem: &mut [Vec<u16>; 2]) {
        if pal.is_some() || self.mix_of != (size, fb, layout) || self.layout[fb] != layout || self.dirty_rows[fb].is_some() || self.mix_px.len() > 4 << 20 {
            self.mix_flush();
        }
        self.set_layout(fb, layout, mem);
        self.sync_fb(fb, mem);
        self.mix_of = (size, fb, layout);
        if let Some(colors) = pal {
            self.room();
            let src = self.words.len() as u64 * 4;
            self.words.extend_from_slice(&colors[..]);
            self.jobs.push(Job::Page { which: 2, src, dst: 0, bytes: 2048 * 4 });
        }
    }
    /// Passe de composition des lignes en attente.
    fn mix_flush(&mut self) {
        if self.mix_lines.is_empty() {
            return;
        }
        let (lines, px) = (std::mem::take(&mut self.mix_lines), std::mem::take(&mut self.mix_px));
        let (size, _, layout) = self.mix_of;
        let k = self.k as usize;
        let need = (size.0 * k * size.1 * k * 4) as u64;
        if need > self.out_cap {
            self.submit();
            self.out_cap = need.next_power_of_two();
            self.out = self.buffer("sortie", self.out_cap);
            self.regroup();
        }
        self.room();
        self.size = size;
        let n = lines.len() / super::vdp2::MIX_LINE;
        let base = self.words.len() as u32;
        self.words.extend_from_slice(&lines);
        let at = self.words.len() as u32;
        self.words.extend_from_slice(&px);
        let uoff = self.uniform([base, n as u32, size.0 as u32, self.k, (size.0 * k) as u32, (size.1 * k) as u32, grid(layout).0, at, 0, 0, 0, 0]);
        self.jobs.push(Job::Vdp2 { uoff, nx: (size.0 as u32).div_ceil(8), ny: (n as u32).div_ceil(8) });
        self.stats.flushes += 1;
        (self.mix_lines, self.mix_px) = (lines, px);
        self.mix_lines.clear();
        self.mix_px.clear();
    }

    // --- Affichage ---

    /// Vue pour montrer les images sans les relire (créée à la première demande).
    pub fn view(&mut self) -> Arc<GpuView> {
        if self.view.is_none() {
            self.view = Some(Arc::new(GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone())));
        }
        self.view.clone().unwrap()
    }

    /// Taille de l'image de sortie (points fins).
    pub fn out_size(&self) -> (usize, usize) {
        (self.size.0 * self.k as usize, self.size.1 * self.k as usize)
    }

    /// Fin d'image : tout est envoyé. Avec une vue, l'image y est copiée (vrai) ; sinon elle est relue dans `shot`.
    pub fn present(&mut self, shot: &mut Vec<u32>) -> bool {
        let t0 = std::time::Instant::now();
        let r = self.present_inner(shot);
        self.stats.t_present += t0.elapsed().as_secs_f64();
        r
    }
    fn present_inner(&mut self, shot: &mut Vec<u32>) -> bool {
        self.mix_flush();
        let (w, h) = self.out_size();
        let bytes = (w * h * 4) as u64;
        if bytes > self.out_cap {
            self.submit();
            return self.view.is_some();
        }
        if let Some(v) = &self.view {
            let dst = v.target(w as u32, h as u32);
            self.jobs.push(Job::Copy { src: self.out.clone(), dst, bytes });
            self.submit();
            return true;
        }
        if self.out_map.as_ref().is_none_or(|m| m.1 < bytes) {
            let cap = bytes.next_power_of_two();
            self.out_map = Some((self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("sortie lue"), size: cap, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
        }
        let dst = self.out_map.as_ref().unwrap().0.clone();
        self.jobs.push(Job::Copy { src: self.out.clone(), dst: dst.clone(), bytes });
        self.submit();
        let sl = dst.slice(..bytes);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(m) = sl.get_mapped_range() {
            shot.clear();
            shot.extend_from_slice(bytemuck::cast_slice::<u8, u32>(&m));
        }
        dst.unmap();
        false
    }

    pub fn stats_line(&self) -> String {
        let s = &self.stats;
        format!(
            "{} ×{} : {} envois ({} Mmots), VDP1 {} dessins {} quadrilatères {} lignes {} effacements, image relue {} fois, écrite {} fois, VDP2 {} passes, pages {} et {} ; processeur : listes {:.2} s, lignes du VDP2 {:.2} s, envois {:.2} s, fin d'image {:.2} s",
            self.name, self.k, s.submits, s.words >> 20, s.draws, s.quads, s.lines, s.erases, s.downloads, s.uploads, s.flushes, s.pages1, s.pages2, s.t_draw, s.t_vdp2, s.t_submit, s.t_present
        )
    }
}
