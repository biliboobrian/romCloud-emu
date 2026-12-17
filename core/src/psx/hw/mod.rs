//! Dessin de la PlayStation sur le processeur graphique (wgpu : Vulkan sur Android, DirectX 12 ou Vulkan
//! sous Windows).
//!
//! La VRAM vit sur le processeur graphique, k fois plus fine dans chaque sens (résolution interne) ; elle
//! reste à la fois image, source des textures et des palettes. Les commandes du GP0 deviennent des
//! primitives (draw.rs) envoyées par suites ; un nuanceur de calcul (shader.wgsl) donne un fil à chaque
//! pixel fin, qui applique dans l'ordre les primitives de sa tuile, en entiers : à la résolution 1 l'image
//! est celle de raster.rs au bit près, et à toute résolution le pixel fin (0, 0) de chaque pixel la porte
//! encore (c'est lui que lisent les textures, les palettes et le programme). raster.rs garde l'état (page,
//! fenêtre, découpe, masques) et dessine les rares primitives qui lisent ce qu'elles écrivent.
//! L'image affichée est faite sur le processeur graphique et y reste (`GpuView`) quand l'application le
//! demande ; rien ne revient en mémoire sans lecture (GP0 C0, image demandée sans `GpuView`).

use std::sync::Arc;

use super::raster::Raster;
use crate::gpu_view::GpuView;

mod draw;
#[cfg(test)]
mod tests;

/// Compteurs (essais et `stats`).
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub prims: u64,
    pub uploads: u64,
    pub flushes: u64,
    pub entries: u64,
    pub tiles: u64,
    pub fallbacks: u64,
    pub reads: u64,
}

pub struct GpuRaster {
    instance: wgpu::Instance,
    fixed: crate::gpu_cache::Shared,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    /// Résolution interne et son maximum (taille des tampons permise).
    pub k: u32,
    max_k: u32,
    vram: wgpu::Buffer,
    draw_bgl: wgpu::BindGroupLayout,
    io_bgl: wgpu::BindGroupLayout,
    /// Programme de dessin de chaque résolution interne, fait au premier emploi.
    draw_pipe: [Option<wgpu::ComputePipeline>; 5],
    m_draw: wgpu::ShaderModule,
    present_pipe: wgpu::ComputePipeline,
    pack_pipe: wgpu::ComputePipeline,
    /// Tampons gardés : primitives, listes, données ; leur groupe de liaisons.
    bufs: [Option<(wgpu::Buffer, u64)>; 3],
    bg: Option<wgpu::BindGroup>,
    uni: wgpu::Buffer,
    uni_io: wgpu::Buffer,
    /// Sortie des relectures (image, rectangle de VRAM) et tampon lu par le processeur.
    out: Option<(wgpu::Buffer, u64)>,
    rb: Option<(wgpu::Buffer, u64)>,
    pub view: Option<Arc<GpuView>>,
    seg: draw::Seg,
    lists: Vec<u32>,
    /// Transfert en cours pas encore rangé : premier pixel et place de ses données (en pixels).
    pend: Option<(u32, u32)>,
    pub st: Stats,
    /// Essais (PSX_GPU_LOG) : commandes dessinées en logiciel.
    verbose: bool,
    cache: Option<(wgpu::PipelineCache, std::path::PathBuf)>,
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

fn grow(device: &wgpu::Device, b: &mut Option<(wgpu::Buffer, u64)>, bytes: u64, usage: wgpu::BufferUsages) -> bool {
    if b.as_ref().is_some_and(|(_, cap)| *cap >= bytes) {
        return false;
    }
    let cap = bytes.next_power_of_two().max(1 << 16);
    *b = Some((device.create_buffer(&wgpu::BufferDescriptor { label: Some("psx"), size: cap, usage, mapped_at_creation: false }), cap));
    true
}

fn bind(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
}

impl GpuRaster {
    /// Err (avec la raison) si aucun processeur graphique ne convient. `dir` : dossier du jeu (programmes
    /// compilés gardés d'une partie à l'autre).
    pub fn new(dir: Option<&std::path::Path>) -> Result<Box<GpuRaster>, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match std::env::var("PSX_GPU").as_deref() {
            Ok("dx12") => wgpu::Backends::DX12,
            Ok("vulkan") => wgpu::Backends::VULKAN,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        // Pilote Vulkan fourni (Turnip), comme les autres consoles.
        let instance = match std::env::var("RCE_VULKAN_DRIVER") {
            Ok(p) if !p.is_empty() => crate::vk_driver::instance(&p).unwrap_or_else(|_| wgpu::Instance::new(desc)),
            _ => wgpu::Instance::new(desc),
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false, ..Default::default() })).map_err(|e| format!("aucun processeur graphique : {e}"))?;
        if !adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            return Err("nuanceurs de calcul absents".into());
        }
        let limits = adapter.limits();
        let max_bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        if limits.max_storage_buffers_per_shader_stage < 4 || max_bytes < 2 << 20 {
            return Err("tampons trop petits ou trop peu nombreux".into());
        }
        let max_k = (1..=4).rev().find(|k| (2u64 << 20) * k * k <= max_bytes).unwrap_or(1) as u32;
        let features = wgpu::Features::PIPELINE_CACHE & adapter.features();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("psx"), required_limits: limits, required_features: features, ..Default::default() })).map_err(|e| format!("processeur graphique refusé : {e}"))?;
        device.set_device_lost_callback(|r, m| log(&format!("[psx] processeur graphique perdu ({r:?} : {m})")));
        let info = adapter.get_info();
        let fixed = crate::gpu_cache::open(&device, &info, dir, "psx");
        let name = format!("{} ({:?})", info.name, info.backend);
        let cache = match (features.contains(wgpu::Features::PIPELINE_CACHE), dir, wgpu::util::pipeline_cache_key(&info)) {
            (true, Some(d), Some(key)) => {
                let path = d.join(format!("psx_{key}_{:08x}", crate::jit::hash_fast(format!("{}|{}", info.driver, info.driver_info).as_bytes()) as u32));
                let data = std::fs::read(&path).ok();
                // SAFETY : données écrites par `get_data` d'un cache précédent (ou rien) ; cache vide si elles
                // ne conviennent pas.
                let c = unsafe { device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: Some("psx"), data: data.as_deref(), fallback: true }) };
                Some((c, path, data.is_none()))
            }
            _ => None,
        };
        let src = include_str!("shader.wgsl");
        let (a, b) = src.split_at(src.find("// --- sortie").expect("marque du nuanceur"));
        let params = &a[a.find("struct Params").unwrap()..a.find("@group").unwrap()];
        let m_draw = crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor { label: Some("psx dessin"), source: wgpu::ShaderSource::Wgsl(a.into()) });
        let m_io = crate::gpu_cache::module(&device, wgpu::ShaderModuleDescriptor { label: Some("psx sortie"), source: wgpu::ShaderSource::Wgsl(format!("{params}{b}").into()) });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("psx dessin"), entries: &[entry(0, rw), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, wgpu::BufferBindingType::Uniform)] });
        let io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("psx sortie"), entries: &[entry(0, ro), entry(1, rw), entry(2, wgpu::BufferBindingType::Uniform)] });
        let pipe = |name: &str, module: &wgpu::ShaderModule, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &[Some(bgl)], ..Default::default() });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&layout), module, entry_point: Some(name), compilation_options: Default::default(), cache: cache.as_ref().map(|c| &c.0) })
        };
        let (present_pipe, pack_pipe) = (pipe("present", &m_io, &io_bgl), pipe("pack", &m_io, &io_bgl));
        // Cache neuf : écrit tout de suite (programmes de sortie ; celui de dessin au premier emploi).
        if let Some((c, path, true)) = &cache {
            if let Some(data) = c.get_data() {
                let _ = std::fs::write(path, data);
            }
        }
        let uniform = |label| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (uni, uni_io) = (uniform("psx dessin"), uniform("psx sortie"));
        let vram = Self::vram_buffer(&device, 1);
        Ok(Box::new(GpuRaster {
            instance,
            fixed,
            adapter,
            name,
            k: 1,
            max_k,
            vram,
            draw_bgl,
            io_bgl,
            draw_pipe: Default::default(),
            m_draw,
            present_pipe,
            pack_pipe,
            bufs: [None, None, None],
            bg: None,
            uni,
            uni_io,
            out: None,
            rb: None,
            view: None,
            seg: draw::Seg::new(),
            lists: Vec::new(),
            pend: None,
            st: Stats::default(),
            verbose: std::env::var_os("PSX_GPU_LOG").is_some(),
            cache: cache.map(|c| (c.0, c.1)),
            device,
            queue,
        }))
    }

    fn make_draw(&self, k: u32) -> wgpu::ComputePipeline {
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("draw"), bind_group_layouts: &[Some(&self.draw_bgl)], ..Default::default() });
        let opts = wgpu::PipelineCompilationOptions { constants: &[("K", k as f64)], ..Default::default() };
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("draw"), layout: Some(&layout), module: &self.m_draw, entry_point: Some("draw"), compilation_options: opts, cache: self.cache.as_ref().map(|c| &c.0) });
        if let Some((c, path)) = &self.cache {
            if let Some(data) = c.get_data() {
                if std::fs::metadata(path).map_or(true, |m| m.len() != data.len() as u64) {
                    let _ = std::fs::write(path, data);
                }
            }
        }
        p
    }

    fn vram_buffer(device: &wgpu::Device, k: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some("vram"), size: (2u64 << 20) * (k * k) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })
    }

    /// Affichage sur le processeur graphique (même appareil : l'image n'est pas relue).
    pub fn view(&mut self) -> Arc<GpuView> {
        self.view.get_or_insert_with(|| Arc::new(GpuView::new(self.instance.clone(), self.adapter.clone(), self.device.clone(), self.queue.clone(), self.fixed.clone()))).clone()
    }

    /// Programmes compilés gardés dans le dossier du jeu.
    pub fn save(&self) {
        if let Some((c, path)) = &self.cache {
            if !path.exists() {
                if let Some(data) = c.get_data() {
                    let _ = std::fs::write(path, data);
                }
            }
        }
    }

    /// Suite en attente envoyée au processeur graphique (sans attendre qu'il la dessine).
    pub fn flush(&mut self, r: &Raster) {
        if let Some(enc) = self.record(r) {
            self.queue.submit([enc.finish()]);
        }
    }

    /// Suite en attente mise dans un encodeur (rien : pas de suite) ; à envoyer avant la suivante.
    fn record(&mut self, r: &Raster) -> Option<wgpu::CommandEncoder> {
        self.close_upload(r);
        let n = self.seg.active.len();
        if n == 0 {
            self.seg.clear();
            return None;
        }
        let l = &mut self.lists;
        l.clear();
        l.resize(n * 3, 0);
        for (i, &t) in self.seg.active.iter().enumerate() {
            let list = &self.seg.tiles[t as usize];
            (l[i * 3], l[i * 3 + 1], l[i * 3 + 2]) = (t as u32, l.len() as u32, list.len() as u32);
            l.extend_from_slice(list);
        }
        if self.draw_pipe[self.k as usize].is_none() {
            let p = self.make_draw(self.k);
            self.draw_pipe[self.k as usize] = Some(p);
        }
        let l = &mut self.lists;
        self.st.flushes += 1;
        self.st.tiles += n as u64;
        self.st.entries += (l.len() - n * 3) as u64;
        if self.seg.data.is_empty() {
            self.seg.data.push(0);
        }
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let srcs: [&[u32]; 3] = [&self.seg.prims, &self.lists, &self.seg.data];
        for (b, s) in self.bufs.iter_mut().zip(srcs) {
            if grow(&self.device, b, s.len() as u64 * 4, usage) {
                self.bg = None;
            }
            self.queue.write_buffer(&b.as_ref().unwrap().0, 0, bytemuck::cast_slice(s));
        }
        self.queue.write_buffer(&self.uni, 0, bytemuck::cast_slice(&[self.k, 0, 0, 0, 0, 0, 0, 0]));
        if self.bg.is_none() {
            let b = |i: usize| &self.bufs[i].as_ref().unwrap().0;
            self.bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("psx dessin"), layout: &self.draw_bgl, entries: &[bind(0, &self.vram), bind(1, b(0)), bind(2, b(1)), bind(3, b(2)), bind(4, &self.uni)] }));
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.draw_pipe[self.k as usize].as_ref().unwrap());
            pass.set_bind_group(0, self.bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(n as u32, self.k * self.k, 1);
        }
        self.seg.clear();
        Some(enc)
    }

    /// Passe de sortie (`present` ou `pack`) vers `dst`.
    fn io_pass(&self, pipe: &wgpu::ComputePipeline, dst: &wgpu::Buffer, p: [u32; 8], enc: &mut wgpu::CommandEncoder) {
        self.queue.write_buffer(&self.uni_io, 0, bytemuck::cast_slice(&p));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("psx sortie"), layout: &self.io_bgl, entries: &[bind(0, &self.vram), bind(1, dst), bind(2, &self.uni_io)] });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(p[3].div_ceil(8), p[4].div_ceil(8), 1);
    }

    /// Sortie d'une passe ramenée en mémoire (attend le processeur graphique).
    fn fetch(&mut self, pipe: usize, p: [u32; 8], f: impl FnOnce(&[u32])) {
        let bytes = (p[3] * p[4]) as u64 * 4;
        grow(&self.device, &mut self.out, bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        grow(&self.device, &mut self.rb, bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let (out, rb) = (&self.out.as_ref().unwrap().0, &self.rb.as_ref().unwrap().0);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.io_pass(if pipe == 0 { &self.present_pipe } else { &self.pack_pipe }, out, p, &mut enc);
        enc.copy_buffer_to_buffer(out, 0, rb, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = rb.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(v) = slice.get_mapped_range() {
            f(bytemuck::cast_slice(&v));
        }
        rb.unmap();
        self.st.reads += 1;
    }

    /// Rectangle de la VRAM (résolution 1) ramené dans `r.vram` ; s'il boucle, toute la VRAM.
    pub fn download(&mut self, r: &mut Raster, x: u32, y: u32, w: u32, h: u32) {
        self.flush(r);
        let (x, y, w, h) = if x + w > 1024 || y + h > 512 { (0, 0, 1024, 512) } else { (x, y, w, h) };
        if w == 0 || h == 0 {
            return;
        }
        let vram = &mut r.vram;
        self.fetch(1, [self.k, x, y, w, h, 0, 1, 0], |d| {
            for (j, row) in d.chunks_exact(w as usize).enumerate() {
                let o = ((y as usize + j) << 10) | x as usize;
                for (a, b) in vram[o..o + w as usize].iter_mut().zip(row) {
                    *a = *b as u16;
                }
            }
        });
    }

    /// Image affichée : `mode` 0 quinze bits, 1 vingt-quatre bits, 2 écran éteint ; origine et taille en
    /// pixels de la console. Avec `seq` elle devient l'image courante de l'affichage (numéro donné par
    /// `GpuView::request`) ; sinon elle est ramenée dans `frame`. Rend la taille de l'image faite.
    pub fn present(&mut self, r: &Raster, mode: u32, sx: u32, sy: u32, w: u32, h: u32, seq: Option<u64>, frame: Option<&mut Vec<u32>>) -> (u32, u32) {
        // Dessin et sortie dans un même envoi quand l'image reste sur le processeur graphique.
        let drawn = self.record(r);
        // Vingt-quatre bits (films) : données du processeur, résolution de la console.
        let ko = if mode == 0 { self.k } else { 1 };
        let (ow, oh) = (w * ko, h * ko);
        let p = [self.k, sx, sy, ow, oh, mode, ko, 0];
        if let (Some(seq), Some(v)) = (seq, self.view.clone()) {
            let dst = v.target(ow, oh);
            let mut enc = drawn.unwrap_or_else(|| self.device.create_command_encoder(&Default::default()));
            self.io_pass(&self.present_pipe, &dst, p, &mut enc);
            v.submitted(self.queue.submit([enc.finish()]));
            v.presented(seq);
        } else {
            if let Some(enc) = drawn {
                self.queue.submit([enc.finish()]);
            }
            if let Some(f) = frame {
                f.clear();
                self.fetch(0, p, |d| f.extend_from_slice(d));
            }
        }
        (ow, oh)
    }

    /// Résolution interne : la VRAM est refaite k fois plus fine à partir de l'image de résolution 1.
    pub fn set_scale(&mut self, r: &mut Raster, k: u32) {
        let k = k.clamp(1, self.max_k);
        if k == self.k {
            return;
        }
        self.download(r, 0, 0, 1024, 512);
        self.k = k;
        self.vram = Self::vram_buffer(&self.device, k);
        self.bg = None;
        let v = std::mem::take(&mut r.vram);
        self.load(&v);
        r.vram = v;
    }

    /// VRAM entière remplacée (résolution 1 → pixels fins identiques).
    pub fn load(&mut self, vram: &[u16]) {
        self.seg.clear();
        self.pend = None;
        let (k, wide) = (self.k as usize, 1024 * self.k as usize);
        let mut fine = vec![0u32; wide * 512 * k];
        for (y, row) in fine.chunks_exact_mut(wide).enumerate() {
            let src = &vram[(y / k) << 10..][..1024];
            for (x, v) in row.iter_mut().enumerate() {
                *v = src[x / k] as u32;
            }
        }
        self.queue.write_buffer(&self.vram, 0, bytemuck::cast_slice(&fine));
        self.queue.submit([]);
    }
}
