//! Affichage sur le processeur graphique : l'image du jeu ne revient pas au processeur.
//!
//! Le moteur écrit chaque image dans `cur` (le RDP de la Nintendo 64 y dessine directement ; une image
//! faite par le processeur y est copiée). L'application la range dans un emplacement (`capture` : les deux
//! tampons sont échangés, sans copie ; une image déjà rangée et redemandée est copiée), puis
//! la montre à son heure (`show`) : rendu dans la surface de la fenêtre (Android : SurfaceView ; PC :
//! fenêtre), filtre compris (plus proche voisin, bilinéaire, ou plus proche voisin ×k suivi du bilinéaire).
//! Les fils de l'émulation et de l'affichage s'en servent en même temps : tout passe par un verrou, et la
//! file unique du processeur graphique garde l'ordre (une image rangée est montrée après avoir été faite).

use std::sync::Mutex;

/// Nombre d'emplacements d'images (ceux de l'application).
pub const SLOTS: usize = 6;

const SHADER: &str = r#"
struct U { w: u32, h: u32, mode: u32, k: u32, vx: f32, vy: f32, vw: f32, vh: f32 }
@group(0) @binding(0) var<storage, read> img: array<u32>;
@group(0) @binding(1) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn px(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, i32(u.w) - 1);
    let cy = clamp(y, 0, i32(u.h) - 1);
    let v = img[u32(cy) * u.w + u32(cx)];
    return vec4<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), 255.0) / 255.0;
}

@fragment
fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (p.xy - vec2<f32>(u.vx, u.vy)) / vec2<f32>(u.vw, u.vh);
    if uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0 || u.w == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let size = vec2<f32>(f32(u.w), f32(u.h));
    if u.mode == 0u {
        let t = vec2<i32>(floor(uv * size));
        return px(t.x, t.y);
    }
    // Bilinéaire sur l'image agrandie k fois au plus proche voisin (k = 1 : bilinéaire simple).
    let kf = f32(max(u.k, 1u));
    let q = uv * size * kf - 0.5;
    let f0 = floor(q);
    let fr = q - f0;
    let a = vec2<i32>(floor(f0 / kf));
    let b = vec2<i32>(floor((f0 + 1.0) / kf));
    return mix(mix(px(a.x, a.y), px(b.x, a.y), fr.x), mix(px(a.x, b.y), px(b.x, b.y), fr.x), fr.y);
}
"#;

/// Fenêtre où l'on montre les images.
pub enum Window {
    /// ANativeWindow d'Android (référence prise par l'appelant, rendue par `release` à la fin).
    Android(*mut std::ffi::c_void),
    /// HWND de Windows.
    Win32(isize),
}

struct Surf {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    pipe: wgpu::RenderPipeline,
    uni: wgpu::Buffer,
    release: Option<Box<dyn FnOnce() + Send>>,
}

struct Inner {
    /// Image courante (0xAABBGGRR) et sa taille ; emplacements (tampon, capacité, taille).
    cur: Option<(wgpu::Buffer, u64)>,
    cur_wh: (u32, u32),
    /// `cur` écrit depuis le dernier rangement ; sinon l'image courante est dans l'emplacement `last`.
    fresh: bool,
    last: Option<usize>,
    /// Envoi qui a fait l'image courante, si le moteur l'a dit (`submitted`).
    idx: Option<wgpu::SubmissionIndex>,
    slots: Vec<(Option<(wgpu::Buffer, u64)>, u32, u32)>,
    /// Images rangées pas encore finies par le processeur graphique (au plus `IN_FLIGHT`).
    flight: std::collections::VecDeque<wgpu::SubmissionIndex>,
    /// Présentation par un autre fil (RDP de la Nintendo 64) : images demandées et faites ; captures
    /// demandées avant que leur image soit faite (image, emplacement), faites à sa présentation.
    seq_req: u64,
    seq_done: u64,
    deferred: Vec<(u64, usize)>,
}

/// Images d'avance permises au processeur sur le processeur graphique : au-delà, il attend (sinon le
/// travail en file grossirait sans fin quand le dessin est plus lent que l'émulation). 3 plutôt que 2 :
/// avec 2, le processeur graphique restait parfois sans travail (OoT ×4 sur le téléphone : 11,0 → 9,9 s ;
/// au-delà de 3, rien de plus) ; le délai d'affichage ne change pas quand le dessin suit.
const IN_FLIGHT: usize = 3;

pub struct GpuView {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    fixed: crate::gpu_cache::Shared,
    inner: Mutex<Inner>,
    /// RCE_GPU_COPY=1 : images rangées par copie (comparaison).
    copy: bool,
    /// Surface à part : une présentation qui attend l'écran ne bloque pas l'émulation.
    surf: Mutex<Option<Surf>>,
}

// SAFETY : les objets de wgpu sont partageables entre fils ; `release` est Send.
unsafe impl Send for GpuView {}
unsafe impl Sync for GpuView {}

impl GpuView {
    pub fn new(instance: wgpu::Instance, adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue, fixed: crate::gpu_cache::Shared) -> GpuView {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("affichage"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("affichage"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("affichage"), bind_group_layouts: &[Some(&bgl)], ..Default::default() });
        GpuView {
            instance,
            adapter,
            device,
            queue,
            module,
            bgl,
            layout,
            fixed,
            inner: Mutex::new(Inner { cur: None, cur_wh: (0, 0), fresh: false, last: None, idx: None, slots: (0..SLOTS).map(|_| (None, 0, 0)).collect(), flight: Default::default(), seq_req: 0, seq_done: 0, deferred: Vec::new() }),
            copy: std::env::var("RCE_GPU_COPY").as_deref() == Ok("1"),
            surf: Mutex::new(None),
        }
    }

    fn grow(device: &wgpu::Device, b: &mut Option<(wgpu::Buffer, u64)>, bytes: u64, usage: wgpu::BufferUsages) {
        if b.as_ref().is_none_or(|(_, cap)| *cap < bytes) {
            let cap = bytes.next_power_of_two().max(1 << 16);
            *b = Some((device.create_buffer(&wgpu::BufferDescriptor { label: Some("image"), size: cap, usage, mapped_at_creation: false }), cap));
        }
    }

    /// Tampon de l'image courante, d'au moins `w × h` pixels (le moteur y écrit) ; taille notée.
    pub fn target(&self, w: u32, h: u32) -> wgpu::Buffer {
        let mut i = self.inner.lock().unwrap();
        Self::grow(&self.device, &mut i.cur, (w * h).max(1) as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        i.cur_wh = (w, h);
        i.fresh = true;
        i.idx = None;
        i.cur.as_ref().unwrap().0.clone()
    }

    /// L'image courante (`target`) est faite par l'envoi `idx` (évite un envoi vide pour le savoir).
    pub fn submitted(&self, idx: Option<wgpu::SubmissionIndex>) {
        self.inner.lock().unwrap().idx = idx;
    }

    /// Image faite par le processeur (0xAABBGGRR) : devient l'image courante.
    pub fn upload(&self, px: &[u32], w: u32, h: u32) {
        let b = self.target(w, h);
        let n = ((w * h) as usize).min(px.len());
        if n > 0 {
            self.queue.write_buffer(&b, 0, bytemuck::cast_slice(&px[..n]));
        }
    }

    /// Taille de l'image courante.
    pub fn size(&self) -> (u32, u32) {
        self.inner.lock().unwrap().cur_wh
    }

    /// Image courante rangée dans l'emplacement `slot` (copie sur le processeur graphique) ; si l'image
    /// demandée n'est pas encore faite (présentation par un autre fil), la copie se fera à sa présentation.
    pub fn capture(&self, slot: usize) {
        let mut g = self.inner.lock().unwrap();
        if g.seq_done < g.seq_req {
            let seq = g.seq_req;
            g.deferred.push((seq, slot));
            return;
        }
        let old = self.capture_now(&mut g, slot);
        drop(g);
        if let Some(idx) = old {
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });
        }
    }

    fn capture_now(&self, i: &mut Inner, slot: usize) -> Option<wgpu::SubmissionIndex> {
        let slot = slot % SLOTS;
        let (w, h) = i.cur_wh;
        let bytes = (w * h) as u64 * 4;
        let mut done = None;
        if i.fresh && !self.copy {
            // Échange : l'ancien tampon de l'emplacement servira à l'image suivante.
            let old = i.slots[slot].0.take();
            i.slots[slot] = (std::mem::replace(&mut i.cur, old), w, h);
            i.fresh = false;
            done = i.idx.take().or_else(|| self.queue.submit([]));
        } else {
            let src = if self.copy { i.cur.as_ref()?.0.clone() } else { i.slots[i.last?].0.as_ref()?.0.clone() };
            if self.copy || i.last != Some(slot) {
                let s = &mut i.slots[slot];
                Self::grow(&self.device, &mut s.0, bytes.max(4), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
                (s.1, s.2) = (w, h);
                if bytes > 0 {
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    enc.copy_buffer_to_buffer(&src, 0, &s.0.as_ref().unwrap().0, 0, bytes);
                    done = self.queue.submit([enc.finish()]);
                }
            }
        }
        i.last = Some(slot);
        if let Some(idx) = done {
            i.flight.push_back(idx);
        }
        if i.flight.len() > IN_FLIGHT {
            i.flight.pop_front()
        } else {
            None
        }
    }

    /// Une image de plus sera présentée par un autre fil (voir `presented`) : rend son numéro.
    pub fn request(&self) -> u64 {
        let mut g = self.inner.lock().unwrap();
        g.seq_req += 1;
        g.seq_req
    }

    /// L'image `seq` est l'image courante : captures qui l'attendaient faites.
    pub fn presented(&self, seq: u64) {
        let mut g = self.inner.lock().unwrap();
        g.seq_done = g.seq_done.max(seq);
        let ready: Vec<usize> = {
            let done = g.seq_done;
            let (now, later): (Vec<_>, Vec<_>) = g.deferred.drain(..).partition(|d| d.0 <= done);
            g.deferred = later;
            now.into_iter().map(|d| d.1).collect()
        };
        let mut waits = Vec::new();
        for slot in ready {
            if let Some(idx) = self.capture_now(&mut g, slot) {
                waits.push(idx);
            }
        }
        drop(g);
        for idx in waits {
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });
        }
    }

    /// Surface de la fenêtre (remplace la précédente) ; faux si le processeur graphique ne peut pas y montrer.
    ///
    /// # Safety
    /// La fenêtre doit rester valable jusqu'à `detach` (ou un autre `attach`).
    pub unsafe fn attach(&self, win: Window, w: u32, h: u32, release: Option<Box<dyn FnOnce() + Send>>) -> Result<(), String> {
        self.detach();
        use wgpu::rwh;
        let (display, window) = match win {
            Window::Android(p) => {
                let nn = std::ptr::NonNull::new(p).ok_or("fenêtre nulle")?;
                (rwh::RawDisplayHandle::Android(rwh::AndroidDisplayHandle::new()), rwh::RawWindowHandle::AndroidNdk(rwh::AndroidNdkWindowHandle::new(nn)))
            }
            Window::Win32(hwnd) => {
                let nz = std::num::NonZeroIsize::new(hwnd).ok_or("fenêtre nulle")?;
                #[cfg_attr(not(windows), allow(unused_mut))]
                let mut h = rwh::Win32WindowHandle::new(nz);
                // Module de la fenêtre : sans lui, pas de surface Vulkan (elle n'était faite que pour Direct3D 12,
                // et l'adaptateur Vulkan ne pouvait pas y montrer : images relues, saccades en haute résolution).
                #[cfg(windows)]
                {
                    #[link(name = "user32")]
                    extern "system" {
                        fn GetWindowLongPtrW(hwnd: isize, index: i32) -> isize;
                    }
                    // SAFETY : fenêtre valable (contrat de `attach`) ; GWLP_HINSTANCE = -6.
                    h.hinstance = std::num::NonZeroIsize::new(GetWindowLongPtrW(hwnd, -6));
                }
                (rwh::RawDisplayHandle::Windows(rwh::WindowsDisplayHandle::new()), rwh::RawWindowHandle::Win32(h))
            }
        };
        let surface = match self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(display), raw_window_handle: window }) {
            Ok(s) => s,
            Err(e) => {
                if let Some(r) = release {
                    r();
                }
                return Err(format!("surface : {e}"));
            }
        };
        let caps = surface.get_capabilities(&self.adapter);
        if caps.formats.is_empty() {
            drop(surface);
            if let Some(r) = release {
                r();
            }
            return Err("le processeur graphique ne peut pas montrer dans cette fenêtre".into());
        }
        let format = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Bgra8Unorm]
            .into_iter()
            .find(|f| caps.formats.contains(f))
            .unwrap_or_else(|| caps.formats.iter().copied().find(|f| !f.has_srgb_suffix()).unwrap_or(caps.formats[0]));
        let mut config = surface.get_default_config(&self.adapter, w.max(1), h.max(1)).ok_or("surface sans réglage")?;
        config.format = format;
        config.view_formats = vec![];
        // Sans attente de l'écran quand c'est possible (l'application choisit déjà l'heure de chaque image).
        config.present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::Fifo };
        config.desired_maximum_frame_latency = 2;
        config.alpha_mode = caps.alpha_modes[0];
        surface.configure(&self.device, &config);
        let pipe = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("affichage"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: crate::gpu_cache::of(&self.fixed),
        });
        crate::gpu_cache::save(&self.fixed);
        let uni = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("affichage"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // SAFETY : la surface ne vit pas plus longtemps que la fenêtre (voir plus haut).
        let surface: wgpu::Surface<'static> = std::mem::transmute(surface);
        *self.surf.lock().unwrap() = Some(Surf { surface, config, pipe, uni, release });
        Ok(())
    }

    /// Nouvelle taille de la fenêtre.
    pub fn resize(&self, w: u32, h: u32) {
        let mut i = self.surf.lock().unwrap();
        if let Some(s) = &mut *i {
            if (s.config.width, s.config.height) != (w.max(1), h.max(1)) {
                s.config.width = w.max(1);
                s.config.height = h.max(1);
                s.surface.configure(&self.device, &s.config);
            }
        }
    }

    /// Plus de fenêtre (elle va disparaître).
    pub fn detach(&self) {
        let s = self.surf.lock().unwrap().take();
        if let Some(mut s) = s {
            let r = s.release.take();
            drop(s);
            if let Some(r) = r {
                r();
            }
        }
    }

    pub fn attached(&self) -> bool {
        self.surf.lock().unwrap().is_some()
    }

    /// Emplacement `slot` montré dans le rectangle (x, y, largeur, hauteur) de la fenêtre, noir autour.
    /// `filter` : 0 plus proche voisin, 1 bilinéaire, k ≥ 2 plus proche voisin ×k + bilinéaire.
    /// Faux si rien n'a été montré (pas de fenêtre, fenêtre cachée).
    pub fn show(&self, slot: usize, filter: u32, rect: [f32; 4]) -> bool {
        let mut g = self.surf.lock().unwrap();
        let Some(s) = &mut *g else { return false };
        let frame = match s.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                s.surface.configure(&self.device, &s.config);
                return false;
            }
            _ => return false,
        };
        let (buf, w, h) = {
            let i = self.inner.lock().unwrap();
            let sl = &i.slots[slot % SLOTS];
            match &sl.0 {
                Some((b, _)) if sl.1 > 0 => (Some(b.clone()), sl.1, sl.2),
                _ => (None, 0, 0),
            }
        };
        let (mode, k) = match filter {
            0 => (0u32, 1u32),
            1 => (1, 1),
            k => (1, k),
        };
        let mut u = [0u32; 8];
        u[0] = w;
        u[1] = h;
        u[2] = mode;
        u[3] = k;
        for j in 0..4 {
            u[4 + j] = rect[j].to_bits();
        }
        self.queue.write_buffer(&s.uni, 0, bytemuck::cast_slice(&u));
        let dummy;
        let img = match &buf {
            Some(b) => b,
            None => {
                dummy = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
                &dummy
            }
        };
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: img.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: s.uni.as_entire_binding() }],
        });
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&s.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
        self.queue.present(frame);
        true
    }

    /// Pixels d'un emplacement relus (rare : image figée sous un texte, capture d'écran).
    pub fn read(&self, slot: usize) -> Option<(Vec<u32>, u32, u32)> {
        // Capture de cet emplacement encore attendue (présentation par un autre fil) : faite d'abord.
        for _ in 0..2000 {
            if !self.inner.lock().unwrap().deferred.iter().any(|d| d.1 % SLOTS == slot % SLOTS) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let (b, w, h) = {
            let i = self.inner.lock().unwrap();
            let s = &i.slots[slot % SLOTS];
            (s.0.as_ref()?.0.clone(), s.1, s.2)
        };
        let bytes = (w * h) as u64 * 4;
        if bytes == 0 {
            return None;
        }
        let dst = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&b, 0, &dst, 0, bytes);
        self.queue.submit([enc.finish()]);
        dst.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let out = bytemuck::cast_slice::<u8, u32>(&dst.slice(..).get_mapped_range().ok()?).to_vec();
        Some((out, w, h))
    }
}

impl Drop for GpuView {
    fn drop(&mut self) {
        self.detach();
    }
}
