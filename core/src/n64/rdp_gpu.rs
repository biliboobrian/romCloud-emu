//! RDP sur le processeur graphique (wgpu : Vulkan sur Android, DirectX 12 ou Vulkan sous Windows).
//!
//! Le RDP en logiciel (rdp.rs) garde l'état, la TMEM et les chargements ; au lieu de dessiner, il note
//! chaque primitive avec l'état et l'instantané de la TMEM qui la concernent. Les primitives d'une même
//! image sont envoyées ensemble (« segment ») : le nuanceur (rdp_gpu.wgsl) donne un fil à chaque pixel,
//! qui parcourt dans l'ordre les primitives de sa tuile. Les images vivent sur le processeur graphique
//! (en résolution interne k) ; la RDRAM reçoit les pixels dessinés aux mêmes moments que le dessin en
//! logiciel (fin de liste, texture prise dans une image), et ce que le processeur y écrit est reporté.

use std::collections::HashMap;

/// Mots d'une primitive et d'un état (voir le nuanceur).
pub const PW: usize = 48;
pub const SW: usize = 180;
const TILE: u32 = 8;
const NONE: u32 = 0xFFFF_FFFF;
/// Lignes natives couvertes par une image.
const ROWS: u32 = 480;

struct GImg {
    /// Début dans l'arène (en pixels), largeur native, octets par pixel.
    off: u32,
    width: u32,
    bpp: u32,
    /// Dernière copie native connue (détecte ce que le processeur écrit en RDRAM).
    shadow: Vec<u8>,
    /// Dessinée depuis la dernière recopie en RDRAM.
    dirty: bool,
}

pub struct GpuRdp {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    raster: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    upload: wgpu::ComputePipeline,
    present: wgpu::ComputePipeline,
    arena: wgpu::Buffer,
    touched: wgpu::Buffer,
    arena_px: u32,
    pub k: u32,
    images: HashMap<u32, GImg>,
    next_off: u32,
    // Segment en cours.
    prims: Vec<u32>,
    states: Vec<u32>,
    tmems: Vec<u32>,
    boxes: Vec<(i32, i32, i32, i32)>,
    seg: Option<(u32, Option<u32>)>,
    /// Derniers état et TMEM notés (générations du RDP) → indices dans le segment.
    last_state: Option<(u64, u32)>,
    last_tmem: Option<(u64, u32)>,
    pub name: String,
    /// Profil (N64_PROF_GPU) : temps (préparation, attente du travail, recopies, affichage), nombres.
    prof: [std::time::Duration; 4],
    prof_n: [u64; 4],
    t_wait: std::cell::Cell<std::time::Duration>,
    st_prims: u64,
    st_entries: u64,
    st_tiles: u64,
    st_maxlist: u64,
    t_copy: std::cell::Cell<std::time::Duration>,
}

fn u32s(b: &[u8]) -> u32 {
    match b.len() {
        4 => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        _ => u16::from_be_bytes([b[0], b[1]]) as u32,
    }
}

impl GpuRdp {
    /// Processeur graphique et nuanceurs ; None (avec la raison) si l'appareil n'en a pas d'utilisable.
    pub fn new(k: u32) -> Result<GpuRdp, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("aucun processeur graphique : {e}"))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rdp"),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| format!("processeur graphique refusé : {e}"))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rdp"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rdp_gpu.wgsl").into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rdp"),
            entries: &[entry(0, ro), entry(1, ro), entry(2, ro), entry(3, ro), entry(4, rw), entry(5, rw), entry(6, wgpu::BufferBindingType::Uniform), entry(7, rw)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rdp"), bind_group_layouts: &[Some(&layout)], ..Default::default() });
        let pipe = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (raster, resolve, upload, present) = (pipe("raster"), pipe("resolve"), pipe("upload"), pipe("present"));
        // Arène des images : autant que le processeur graphique le permet (256 Mo au plus).
        let max = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size).min(256 << 20);
        let arena_px = (max / 4) as u32 & !31;
        let arena = device.create_buffer(&wgpu::BufferDescriptor { label: Some("arène"), size: arena_px as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let touched = device.create_buffer(&wgpu::BufferDescriptor { label: Some("dessinés"), size: (arena_px as u64 / 32) * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Ok(GpuRdp {
            device,
            queue,
            layout,
            raster,
            resolve,
            upload,
            present,
            arena,
            touched,
            arena_px,
            k: k.max(1),
            images: HashMap::new(),
            next_off: 0,
            prims: Vec::new(),
            states: Vec::new(),
            tmems: Vec::new(),
            boxes: Vec::new(),
            seg: None,
            last_state: None,
            last_tmem: None,
            name: format!("{} ({:?})", info.name, info.backend),
            prof: Default::default(),
            prof_n: [0; 4],
            t_wait: Default::default(),
            st_prims: 0,
            st_entries: 0,
            st_tiles: 0,
            st_maxlist: 0,
            t_copy: Default::default(),
        })
    }

    /// Résolution interne changée : les images sont refaites (reprises de la RDRAM).
    pub fn set_scale(&mut self, k: u32) {
        if k.max(1) != self.k {
            self.k = k.max(1);
            self.images.clear();
            self.next_off = 0;
        }
    }

    fn buf(&self, data: &[u32], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let data: &[u32] = if data.is_empty() { &[0] } else { data };
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(data), usage })
    }

    fn bind(&self, bufs: [&wgpu::Buffer; 5], params: &wgpu::Buffer, io: &wgpu::Buffer) -> wgpu::BindGroup {
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[e(0, bufs[0]), e(1, bufs[1]), e(2, bufs[2]), e(3, bufs[3]), e(4, &self.arena), e(5, &self.touched), e(6, params), e(7, io)],
        })
    }

    fn params(&self, v: [u32; 16]) -> wgpu::Buffer {
        self.buf(&v, wgpu::BufferUsages::UNIFORM)
    }

    /// Groupes de 64 fils pour `n` éléments, en deux dimensions (65535 groupes au plus par dimension) ;
    /// rend aussi le nombre de fils par ligne de groupes (paramètre 12 du nuanceur).
    fn groups(n: u32) -> (u32, u32, u32) {
        let g = n.div_ceil(64).max(1);
        let gx = g.min(65535);
        (gx, g.div_ceil(gx), gx * 64)
    }

    /// Image de l'arène pour cette adresse (créée au besoin ; arène pleine : tout est repris).
    fn image(&mut self, addr: u32, width: u32, bpp: u32) -> u32 {
        if let Some(i) = self.images.get(&addr) {
            if i.width == width && i.bpp == bpp {
                return i.off;
            }
        }
        let k = self.k;
        let size = (width * k) * (ROWS * k);
        let size = (size + 31) & !31;
        if self.next_off + size > self.arena_px {
            self.images.clear();
            self.next_off = 0;
        }
        let off = self.next_off;
        self.next_off += size;
        self.images.insert(addr, GImg { off, width, bpp, shadow: vec![0xA5; (width * ROWS * bpp) as usize], dirty: false });
        off
    }

    /// Pixels de l'image que le processeur a changés en RDRAM depuis la dernière recopie : reportés.
    fn sync_in(&mut self, addr: u32, rdram: &[u8]) {
        let (off, width, bpp) = {
            let i = &self.images[&addr];
            (i.off, i.width, i.bpp)
        };
        let mask = rdram.len() - 1;
        let row_bytes = (width * bpp) as usize;
        let img = self.images.get_mut(&addr).unwrap();
        let mut io: Vec<u32> = Vec::new();
        for r in 0..ROWS as usize {
            let src = addr as usize + r * row_bytes;
            let sh = &mut img.shadow[r * row_bytes..(r + 1) * row_bytes];
            let same = if src + row_bytes <= rdram.len() { rdram[src..src + row_bytes] == *sh } else { false };
            if same {
                continue;
            }
            if io.is_empty() {
                io = vec![0; (width * ROWS * 2) as usize];
            }
            for x in 0..width as usize {
                let b = bpp as usize;
                let mut px = [0u8; 4];
                for (j, v) in px.iter_mut().enumerate().take(b) {
                    *v = rdram[(src + x * b + j) & mask];
                }
                if sh[x * b..x * b + b] != px[..b] {
                    sh[x * b..x * b + b].copy_from_slice(&px[..b]);
                    let i = r * width as usize + x;
                    io[2 * i] = u32s(&px[..b]);
                    io[2 * i + 1] = 1;
                }
            }
        }
        if io.is_empty() {
            return;
        }
        let k = self.k;
        let (gx, gy, line) = Self::groups(width * ROWS);
        let params = self.params([off, width * k, (bpp == 4) as u32, NONE, k, width, ROWS, 0, 0, 0, 0, 0, line, 0, 0, 0]);
        let iob = self.buf(&io, wgpu::BufferUsages::STORAGE);
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let bg = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &iob);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.upload);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Début d'une primitive sur l'image `color` (adresse, largeur, octets) et la profondeur `z` ; le
    /// segment change si les images changent.
    pub fn target(&mut self, color: (u32, u32, u32), z: Option<u32>, rdram: &[u8]) {
        if self.seg != Some((color.0, z)) {
            self.flush();
            self.image(color.0, color.1, color.2);
            self.sync_in(color.0, rdram);
            if let Some(za) = z {
                self.image(za, color.1, 2);
                self.sync_in(za, rdram);
            }
            self.seg = Some((color.0, z));
        }
        if let Some(i) = self.images.get_mut(&color.0) {
            i.dirty = true;
        }
        if let Some(za) = z {
            if let Some(i) = self.images.get_mut(&za) {
                i.dirty = true;
            }
        }
    }

    /// Indice de l'état (noté s'il a changé depuis : génération `gen`).
    pub fn state(&mut self, gen: u64, words: &[u32]) -> u32 {
        if let Some((g, i)) = self.last_state {
            if g == gen {
                return i;
            }
        }
        let i = (self.states.len() / SW) as u32;
        self.states.extend_from_slice(words);
        self.last_state = Some((gen, i));
        i
    }

    /// Indice de l'instantané de la TMEM (noté s'il a changé : génération `gen`).
    pub fn tmem(&mut self, gen: u64, tmem: &[u8]) -> u32 {
        if let Some((g, i)) = self.last_tmem {
            if g == gen {
                return i;
            }
        }
        let i = (self.tmems.len() / 1024) as u32;
        self.tmems.extend(tmem.chunks_exact(4).map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]])));
        self.last_tmem = Some((gen, i));
        i
    }

    /// Primitive (PW mots) et son rectangle englobant en pixels natifs [x0, x1) × [y0, y1).
    pub fn prim(&mut self, words: &[u32], bbox: (i32, i32, i32, i32)) {
        if bbox.0 >= bbox.2 || bbox.1 >= bbox.3 {
            return;
        }
        self.prims.extend_from_slice(words);
        self.boxes.push(bbox);
    }

    /// Segment en cours envoyé au processeur graphique.
    pub fn flush(&mut self) {
        let t0 = std::time::Instant::now();
        self.flush_inner();
        self.prof[0] += t0.elapsed();
        self.prof_n[0] += 1;
    }

    fn flush_inner(&mut self) {
        let Some((caddr, z)) = self.seg.take() else { return };
        self.last_state = None;
        self.last_tmem = None;
        if self.boxes.is_empty() {
            self.prims.clear();
            self.states.clear();
            self.tmems.clear();
            return;
        }
        let img = &self.images[&caddr];
        let (coff, width, bpp) = (img.off, img.width, img.bpp);
        let zoff = z.and_then(|za| self.images.get(&za)).map(|i| i.off).unwrap_or(NONE);
        // Listes des tuiles (16 × 16 pixels natifs), primitives dans l'ordre.
        let tw = width.div_ceil(TILE);
        let th = ROWS.div_ceil(TILE);
        let mut counts = vec![0u32; (tw * th) as usize];
        let clampb = |b: &(i32, i32, i32, i32)| {
            let x0 = (b.0.max(0) as u32) / TILE;
            let y0 = (b.1.max(0) as u32) / TILE;
            let x1 = ((b.2.max(0) as u32).min(width) + TILE - 1) / TILE;
            let y1 = ((b.3.max(0) as u32).min(ROWS) + TILE - 1) / TILE;
            (x0, y0, x1.min(tw), y1.min(th))
        };
        for b in &self.boxes {
            let (x0, y0, x1, y1) = clampb(b);
            for ty in y0..y1 {
                for tx in x0..x1 {
                    counts[(ty * tw + tx) as usize] += 1;
                }
            }
        }
        let n = (tw * th) as usize;
        let mut bins = vec![0u32; n + 1];
        let mut acc = (n + 1) as u32;
        for i in 0..n {
            bins[i] = acc;
            acc += counts[i];
        }
        bins[n] = acc;
        bins.resize(acc as usize, 0);
        self.st_prims += self.boxes.len() as u64;
        self.st_entries += (acc as usize - (n + 1)) as u64;
        self.st_tiles += counts.iter().filter(|&&c| c > 0).count() as u64;
        self.st_maxlist = self.st_maxlist.max(*counts.iter().max().unwrap_or(&0) as u64);
        let mut fill: Vec<u32> = bins[..n].to_vec();
        for (pi, b) in self.boxes.iter().enumerate() {
            let (x0, y0, x1, y1) = clampb(b);
            for ty in y0..y1 {
                for tx in x0..x1 {
                    let t = (ty * tw + tx) as usize;
                    bins[fill[t] as usize] = pi as u32;
                    fill[t] += 1;
                }
            }
        }
        let k = self.k;
        let params = self.params([coff, width * k, (bpp == 4) as u32, zoff, k, width, ROWS, tw, 0, 0, 0, 0, 0, 0, 0, 0]);
        let st = wgpu::BufferUsages::STORAGE;
        let (pb, sb, tb, bb) = (self.buf(&self.prims, st), self.buf(&self.states, st), self.buf(&self.tmems, st), self.buf(&bins, st));
        let iob = self.buf(&[], st);
        let bg = self.bind([&pb, &sb, &tb, &bb, &iob], &params, &iob);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.raster);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(tw, th, 1);
        }
        self.queue.submit([enc.finish()]);
        self.prims.clear();
        self.states.clear();
        self.tmems.clear();
        self.boxes.clear();
    }

    /// Lecture d'un tampon du processeur graphique (attend la fin du travail en cours).
    fn read(&self, src: &wgpu::Buffer, bytes: u64, enc: wgpu::CommandEncoder) -> Vec<u32> {
        let mut enc = enc;
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.copy_buffer_to_buffer(src, 0, &dst, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = dst.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let t0 = std::time::Instant::now();
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.t_wait.set(self.t_wait.get() + t0.elapsed());
        let t1 = std::time::Instant::now();
        let out = match slice.get_mapped_range() {
            Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
            Err(_) => vec![0; (bytes / 4) as usize],
        };
        dst.unmap();
        self.t_copy.set(self.t_copy.get() + t1.elapsed());
        out
    }

    /// Images dessinées recopiées en RDRAM : seuls leurs pixels dessinés (un pixel fin sur k × k).
    pub fn resolve(&mut self, rdram: &mut [u8]) {
        self.flush();
        let t0 = std::time::Instant::now();
        self.prof_n[2] += 1;
        self.resolve_inner(rdram);
        self.prof[2] += t0.elapsed();
        if self.prof_n[2] % 500 == 0 && std::env::var_os("N64_PROF_GPU").is_some() {
            eprintln!(
                "primitives {} ; entrées {} ; tuiles non vides {} (moyenne {:.1}, plus longue {}) ; GPU : envois {} en {:.2} s, attente {:.2} s, lecture {:.2} s, recopies {} en {:.2} s, affichages {} en {:.2} s",
                self.st_prims, self.st_entries, self.st_tiles, self.st_entries as f64 / self.st_tiles.max(1) as f64, self.st_maxlist,
                self.prof_n[0], self.prof[0].as_secs_f64(), self.t_wait.get().as_secs_f64(), self.t_copy.get().as_secs_f64(), self.prof_n[2], self.prof[2].as_secs_f64(), self.prof_n[3], self.prof[3].as_secs_f64()
            );
        }
    }

    fn resolve_inner(&mut self, rdram: &mut [u8]) {
        let dirty: Vec<u32> = self.images.iter().filter(|(_, i)| i.dirty).map(|(a, _)| *a).collect();
        let mask = rdram.len() - 1;
        let k = self.k;
        for addr in dirty {
            let (off, width, bpp) = {
                let i = self.images.get_mut(&addr).unwrap();
                i.dirty = false;
                (i.off, i.width, i.bpp)
            };
            let n = (width * ROWS) as u64;
            let (gx, gy, line) = Self::groups(n as u32);
            let params = self.params([off, width * k, (bpp == 4) as u32, NONE, k, width, ROWS, 0, 0, 0, 0, 0, line, 0, 0, 0]);
            let iob = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 8, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
            let bg = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &iob);
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.resolve);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            let out = self.read(&iob, n * 8, enc);
            let img = self.images.get_mut(&addr).unwrap();
            let b = bpp as usize;
            for i in 0..n as usize {
                if out[2 * i + 1] == 0 {
                    continue;
                }
                let v = out[2 * i];
                let bytes = v.to_be_bytes();
                let px = if b == 4 { &bytes[..] } else { &bytes[2..] };
                let a = addr as usize + i * b;
                for j in 0..b {
                    rdram[(a + j) & mask] = px[j];
                    img.shadow[i * b + j] = px[j];
                }
            }
        }
    }

    /// Image affichée par le VI (origine, octets par pixel, largeur de l'image, taille montrée) ; None si
    /// aucune image dessinée ne la contient.
    pub fn present(&mut self, origin: u32, bpp: u32, fb_w: u32, w: u32, h: u32) -> Option<(Vec<u32>, u32, u32)> {
        self.flush();
        let t0 = std::time::Instant::now();
        let r = self.present_inner(origin, bpp, fb_w, w, h);
        self.prof[3] += t0.elapsed();
        self.prof_n[3] += 1;
        r
    }

    fn present_inner(&mut self, origin: u32, bpp: u32, fb_w: u32, w: u32, h: u32) -> Option<(Vec<u32>, u32, u32)> {
        let (&addr, img) = self.images.iter().filter(|(a, i)| i.bpp == bpp && i.width == fb_w && origin >= **a && origin < **a + i.width * ROWS * i.bpp).max_by_key(|(a, _)| **a)?;
        let off_px = (origin - addr) / bpp;
        let (row, colm) = (off_px / img.width, off_px % img.width);
        let k = self.k;
        let (ow, oh) = (w * k, h * k);
        let n = (ow * oh) as u64;
        let (gx, gy, line) = Self::groups(n as u32);
        let params = self.params([img.off, img.width * k, (bpp == 4) as u32, NONE, k, img.width, ROWS, 0, ow, oh, row, colm, line, 0, 0, 0]);
        let iob = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let empty = self.buf(&[], wgpu::BufferUsages::STORAGE);
        let bg = self.bind([&empty, &empty, &empty, &empty, &empty], &params, &iob);
        let _ = addr;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.present);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        Some((self.read(&iob, n * 4, enc), ow, oh))
    }
}
